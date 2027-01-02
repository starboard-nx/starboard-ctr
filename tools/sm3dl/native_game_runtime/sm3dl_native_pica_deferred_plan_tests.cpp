// Deferred PICA planning must produce exactly the plans of the serial build,
// whoever builds them (plan worker, render thread, dependency flush).
#include "sm3dl_native_pica_deferred_plan.h"
#include "sm3dl_native_pica_tev_expressions.h"
#include "ctr_widescreen_measure.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "fast/backends/gfx_deko3d_shader_pack.h"
#include "fast/backends/pica_ab_cycle.h"
#include "fast/sm3dl/pica_etc1_transcode.h"
#include "fast/sm3dl/pica_texture_predecode.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <new>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

// Heap allocations of this process: the console's malloc has one lock for
// every thread, so a plan build that allocates stalls the game and the
// renderer behind the low-priority plan worker (hang watchdog, 2026-10-22).
std::atomic<uint64_t> gAllocations{0};

#if defined(__has_feature)
#define SM3DL_DEFERRED_PLAN_TEST_SANITIZER (__has_feature(address_sanitizer) || __has_feature(thread_sanitizer))
#elif defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define SM3DL_DEFERRED_PLAN_TEST_SANITIZER 1
#else
#define SM3DL_DEFERRED_PLAN_TEST_SANITIZER 0
#endif

#if !SM3DL_DEFERRED_PLAN_TEST_SANITIZER
void* operator new(std::size_t size) {
    gAllocations.fetch_add(1U, std::memory_order_relaxed);
    if (void* pointer = std::malloc(size != 0U ? size : 1U)) return pointer;
    throw std::bad_alloc();
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
#endif

namespace {

using namespace Sm3dlNativeGame;

[[noreturn]] void Fail(std::string_view message) {
    std::cerr << "sm3dl_native_pica_deferred_plan_tests: " << message << '\n';
    std::exit(1);
}

void Require(bool condition, std::string_view message) {
    if (!condition) Fail(message);
}

// Indexed draw into one of two color targets, one vertex loader, an optional
// texture carrying one GPU copy producer. `variant` changes uniforms and bytes.
Sm3dlPicaDrawSubmission MakeSubmission(uint64_t id, uint32_t variant,
                                       uint32_t colorAddress, bool textured) {
    Sm3dlPicaDrawSubmission submission;
    submission.Id = id;
    submission.MinimumVertexIndex = 2U;
    submission.MaximumVertexIndex = 5U;
    submission.Packet.Indexed = true;
    submission.Packet.CommandListAddress = 0x14001200U + variant * 4U;
    submission.Packet.CommandListOffsetWords = 0x34U + variant;
    submission.Packet.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
    submission.Packet.VertexShader.Program[0] = 0x88000000U;
    submission.Packet.VertexShader.ProgramWordCount = 1U;
    submission.Packet.VertexShader.SwizzleWordCount = 1U;
    submission.Packet.VertexShader.FloatUniforms[3] = {
        static_cast<float>(variant), 0.5F, 0.25F, 1.0F};
    submission.Packet.Registers[0x04F] = 1U;
    submission.Packet.Registers[0x050] = 0x03020100U;
    submission.Packet.Registers[0x2BD] = 1U;
    submission.Packet.Registers[0x0C3U] = 0x44332211U + variant;
    submission.Packet.DefaultAttributes[1] = {1.0F, 2.0F, 3.0F,
                                              static_cast<float>(variant)};

    auto& state = submission.State;
    state.Framebuffer.ColorPhysicalAddress = colorAddress;
    state.Viewport.HalfWidth = 200.0F;
    state.Viewport.HalfHeight = 120.0F;
    state.VertexInput.Indexed = true;
    state.VertexInput.VertexCount = 3U;
    state.VertexInput.AttributeCount = 2U;
    state.VertexInput.Attributes[0] = {Sm3dlPicaVertexFormat::Float, 3U, false};
    state.VertexInput.Attributes[1] = {Sm3dlPicaVertexFormat::Float, 4U, true};
    state.VertexInput.Loaders[0].ByteStride = 12U;
    state.VertexInput.Loaders[0].ComponentCount = 1U;
    state.VertexInput.Loaders[0].Components[0] = 0U;
    state.ShaderInterface.OutputMask = 1U;
    state.ShaderInterface.InputRegisterByAttribute[0] = 0U;
    state.ShaderInterface.InputRegisterByAttribute[1] = 2U;

    Sm3dlPicaResourceSnapshot indices;
    indices.Kind = Sm3dlPicaResourceKind::IndexBuffer;
    indices.Bytes = {2U, 5U, static_cast<uint8_t>(3U + variant % 3U)};
    indices.ContentVersion = 11U + variant;
    indices.ContentVersionAvailable = true;
    submission.Resources.push_back(indices);
    Sm3dlPicaResourceSnapshot vertices;
    vertices.Kind = Sm3dlPicaResourceKind::VertexLoader;
    vertices.FirstElement = 2U;
    vertices.Bytes.assign(48U, static_cast<uint8_t>(variant));
    vertices.ContentVersion = 100U + variant;
    vertices.ContentVersionAvailable = true;
    submission.Resources.push_back(vertices);
    if (textured) {
        state.Textures[0].Enabled = true;
        state.Textures[0].Width = 16U;
        state.Textures[0].Height = 16U;
        state.Textures[0].PhysicalAddress = 0x18000000U + variant * 0x400U;
        Sm3dlPicaResourceSnapshot texture;
        texture.Kind = Sm3dlPicaResourceKind::Texture;
        texture.Slot = 0U;
        texture.Bytes.assign(1024U, static_cast<uint8_t>(0x10U + variant));
        texture.CopyReferences.push_back(
            {7U + variant, id - 1U, state.Textures[0].PhysicalAddress, 1024U});
        submission.Resources.push_back(texture);
    }
    return submission;
}

std::vector<Sm3dlPicaDrawSubmission> MakeSubmissions(uint64_t firstId,
                                                     size_t count) {
    std::vector<Sm3dlPicaDrawSubmission> result;
    for (size_t index = 0; index < count; ++index) {
        result.push_back(MakeSubmission(
            firstId + index, static_cast<uint32_t>(index % 5U),
            index % 4U == 3U ? 0x1F200000U : 0x1F000000U, index % 2U == 0U));
    }
    return result;
}

void RequireSamePlan(const Sm3dlPicaVulkanDrawPlan& expected,
                     const Sm3dlPicaVulkanDrawPlan& actual,
                     std::string_view what) {
    const auto fail = [&](std::string_view field) {
        Fail(std::string(what) + ": " + std::string(field) + " differs");
    };
    if (actual.Deferred != nullptr) fail("resolution");
    if (expected.SubmissionId != actual.SubmissionId) fail("submission id");
    if (expected.CommandListAddress != actual.CommandListAddress ||
        expected.CommandListOffsetWords != actual.CommandListOffsetWords)
        fail("command list");
    if (expected.VertexShader.StateKey != actual.VertexShader.StateKey ||
        expected.FragmentShader.StateKey != actual.FragmentShader.StateKey)
        fail("shader keys");
    if (expected.ResolvedVertexShaderSource() !=
            actual.ResolvedVertexShaderSource() ||
        expected.ResolvedFragmentShaderSource() !=
            actual.ResolvedFragmentShaderSource())
        fail("shader sources");
    if (expected.VertexShader.Uniforms.Floats !=
            actual.VertexShader.Uniforms.Floats ||
        expected.VertexShader.Uniforms.Integers !=
            actual.VertexShader.Uniforms.Integers ||
        expected.VertexShader.Uniforms.BooleanMask !=
            actual.VertexShader.Uniforms.BooleanMask)
        fail("vertex uniforms");
    if (expected.FragmentShader.Uniforms.TevConstants !=
        actual.FragmentShader.Uniforms.TevConstants)
        fail("fragment uniforms");
    if (expected.UberFragmentShader.StateKey !=
            actual.UberFragmentShader.StateKey ||
        expected.UberFragmentShader.SourceIdentity.Id !=
            actual.UberFragmentShader.SourceIdentity.Id ||
        (expected.SharedUberFragmentShaderSource == nullptr) !=
            (actual.SharedUberFragmentShaderSource == nullptr) ||
        (expected.SharedUberFragmentShaderSource != nullptr &&
         *expected.SharedUberFragmentShaderSource !=
             *actual.SharedUberFragmentShaderSource))
        fail("uber fragment program");
    if (expected.FragmentShader.Uniforms.FogLut !=
            actual.FragmentShader.Uniforms.FogLut ||
        expected.FragmentShader.Uniforms.FragmentControl !=
            actual.FragmentShader.Uniforms.FragmentControl ||
        expected.FragmentShader.Uniforms.AlphaReference !=
            actual.FragmentShader.Uniforms.AlphaReference)
        fail("fragment uniform state");
    if (expected.GeometryIdentity != actual.GeometryIdentity ||
        expected.GeometryContentVersion != actual.GeometryContentVersion ||
        expected.GeometryIdentityAvailable != actual.GeometryIdentityAvailable)
        fail("geometry contract");
    if (expected.BaseVertex != actual.BaseVertex ||
        expected.VertexCount != actual.VertexCount ||
        expected.Indexed != actual.Indexed)
        fail("draw range");
    if (!std::ranges::equal(expected.ResolvedIndexBytes(),
                            actual.ResolvedIndexBytes()))
        fail("index bytes");
    if (expected.VertexBindings.size() != actual.VertexBindings.size())
        fail("vertex binding count");
    for (size_t index = 0; index < expected.VertexBindings.size(); ++index) {
        const auto& a = expected.VertexBindings[index];
        const auto& b = actual.VertexBindings[index];
        if (a.ByteStride != b.ByteStride || a.InputRate != b.InputRate ||
            a.ContentVersion != b.ContentVersion ||
            !std::ranges::equal(a.ResolvedBytes(), b.ResolvedBytes()))
            fail("vertex binding");
    }
    if (expected.VertexAttributes.size() != actual.VertexAttributes.size())
        fail("vertex attribute count");
    if (expected.Textures.size() != actual.Textures.size())
        fail("texture count");
    for (size_t index = 0; index < expected.Textures.size(); ++index) {
        const auto& a = expected.Textures[index];
        const auto& b = actual.Textures[index];
        if (a.Slot != b.Slot ||
            !std::ranges::equal(a.ResolvedNativeBytes(),
                                b.ResolvedNativeBytes()) ||
            a.NativeContentHash != b.NativeContentHash ||
            a.NativeContentHashAvailable != b.NativeContentHashAvailable ||
            a.CopyReferences.size() != b.CopyReferences.size())
            fail("texture");
    }
    if (ComputeSm3dlPicaVisualDrawIdentity(expected) !=
        ComputeSm3dlPicaVisualDrawIdentity(actual))
        fail("visual identity");
}

std::shared_ptr<Sm3dlPicaDeferredPlanBatch> BeginOwned(
    Sm3dlPicaDeferredPlanBuilder& builder,
    std::vector<Sm3dlPicaDrawSubmission> submissions) {
    return builder.BeginBatch(submissions);
}

std::vector<Sm3dlPicaVulkanDrawPlan> SerialPlans(
    std::vector<Sm3dlPicaDrawSubmission> submissions, bool uber = false) {
    Sm3dlPicaVulkanShaderSourceCache cache;
    cache.UberFragments = uber;
    Sm3dlPicaDeferredPlanBuilder builder(cache);
    std::vector<Sm3dlPicaVulkanDrawPlan> plans(submissions.size());
    std::string error;
    for (size_t index = 0; index < submissions.size(); ++index) {
        Require(builder.Build(submissions[index], plans[index], &error), error);
    }
    Require(builder.Stats().SerialBuilds == submissions.size(),
            "serial builds were not counted");
    return plans;
}

// The guest-side sequence of the drain loop: placeholders into the
// accumulator, publish, close a frame, resolve it where the renderer would.
void TestDeferredMatchesSerial(bool worker) {
    constexpr size_t kDraws = 24U;
    const auto expected = SerialPlans(MakeSubmissions(1U, kDraws));
    Sm3dlPicaVulkanShaderSourceCache cache;
    Sm3dlPicaDeferredPlanBuilder builder(cache);
    builder.Configure(true, worker);
    Require(builder.Deferred() && builder.WorkerEnabled() == worker,
            "builder configuration");
    auto batch = BeginOwned(builder, MakeSubmissions(1U, kDraws));
    Sm3dlPicaVisualFrameAccumulator accumulator;
    std::vector<Fast::Renderer3ds::PicaTextureCopyReference> copies;
    for (size_t index = 0; index < kDraws; ++index) {
        auto placeholder = builder.MakeDeferredPlan(batch, index);
        Require(placeholder.Deferred != nullptr &&
                    placeholder.SubmissionId == expected[index].SubmissionId &&
                    placeholder.State.Framebuffer.ColorPhysicalAddress ==
                        expected[index].State.Framebuffer.ColorPhysicalAddress &&
                    placeholder.State.Viewport.HalfWidth ==
                        expected[index].State.Viewport.HalfWidth,
                "placeholder does not carry the guest-side frame fields");
        copies.clear();
        CollectSm3dlPicaPlanCopyReferences(placeholder, copies);
        std::vector<Fast::Renderer3ds::PicaTextureCopyReference> expectedCopies;
        CollectSm3dlPicaPlanCopyReferences(expected[index], expectedCopies);
        Require(copies.size() == expectedCopies.size() &&
                    std::equal(copies.begin(), copies.end(),
                               expectedCopies.begin(),
                               [](const auto& a, const auto& b) {
                                   return a.CompletionId == b.CompletionId &&
                                          a.PhysicalAddress == b.PhysicalAddress &&
                                          a.ByteCount == b.ByteCount;
                               }),
                "placeholder does not pin the copies its plan will reference");
        accumulator.Append(std::move(placeholder));
    }
    builder.Publish(std::move(batch));

    // A dependency flush resolves a prefix in place.
    const auto* firstPending = accumulator.PendingDraws().data();
    std::string error;
    Require(accumulator.ResolveDeferredDraws(
                5U,
                [&](Sm3dlPicaVulkanDrawPlan& plan) {
                    return ResolveSm3dlPicaDeferredDrawPlan(plan, &error);
                }),
            error);
    Require(accumulator.PendingDraws().data() == firstPending,
            "prefix resolution moved the pending draws");
    for (const auto& draw : accumulator.PendingDraws()) {
        Require((draw.SubmissionId <= 5U) == (draw.Deferred == nullptr),
                "prefix resolution resolved the wrong draws");
    }

    Sm3dlPicaDisplayTransferSubmission top;
    top.CompletionId = 1U;
    top.AfterDrawSubmissionId = kDraws;
    top.InputPhysicalAddress = 0x1F000000U;
    top.OutputPhysicalAddress = 0x1E000000U;
    auto frames = accumulator.FinishFrames(top, {});
    Require(frames.size() == 1U && frames[0].Draws.size() == kDraws,
            "frame accounting changed with placeholders");
    Require(frames[0].StrictDrawIdentities.empty(),
            "a frame with placeholders must leave identities to resolution");
    // Resolution may run while the worker is still building.
    Require(ResolveSm3dlPicaDeferredVisualFrame(frames[0], &error), error);
    Require(frames[0].StrictDrawIdentities.size() == kDraws,
            "resolution did not complete the strict identities");
    for (size_t index = 0; index < kDraws; ++index) {
        RequireSamePlan(expected[index], frames[0].Draws[index],
                        worker ? "worker" : "render thread");
        Require(frames[0].StrictDrawIdentities[index] ==
                    ComputeSm3dlPicaVisualDrawIdentity(expected[index]),
                "strict identity differs");
    }
    // Resolving again is a no-op for built plans.
    Require(ResolveSm3dlPicaDeferredVisualFrame(frames[0], &error), error);
    // The worker publishes its build count once per batch (no per-draw
    // atomics on the A57): give it until the batch's end to do so.
    auto stats = builder.Stats();
    for (int wait = 0; wait < 2000 && stats.WorkerBuilds + stats.ConsumerBuilds != kDraws; ++wait) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        stats = builder.Stats();
    }
    Require(stats.DeferredDraws == kDraws &&
                stats.WorkerBuilds + stats.ConsumerBuilds == kDraws &&
                (worker || stats.WorkerBuilds == 0U),
            "deferred builds were not counted once each");
}

void TestSkippedAndFailedSlots() {
    Sm3dlPicaVulkanShaderSourceCache cache;
    Sm3dlPicaDeferredPlanBuilder builder(cache);
    builder.Configure(true, true);
    auto submissions = MakeSubmissions(40U, 3U);
    // No vertex snapshot: the serial build fails, so must the deferred one.
    submissions[2].Resources.erase(submissions[2].Resources.begin() + 1);
    auto batch = builder.BeginBatch(submissions);
    auto first = builder.MakeDeferredPlan(batch, 0U);
    // Slot 1 is never planned (a suppressed draw): the worker skips it.
    auto broken = builder.MakeDeferredPlan(batch, 2U);
    builder.Publish(std::move(batch));
    std::string error;
    Require(ResolveSm3dlPicaDeferredDrawPlan(first, &error), error);
    Require(!ResolveSm3dlPicaDeferredDrawPlan(broken, &error) &&
                error.find("no vertex snapshot") != std::string::npos,
            "a failed deferred build must report the serial error");
    builder.StopWorker();
    Require(builder.Stats().DeferredDraws == 2U &&
                builder.Stats().WorkerBuilds + builder.Stats().ConsumerBuilds <= 2U,
            "a skipped slot was built");
}

void TestUnpublishedAndStoppedWorker() {
    Sm3dlPicaVulkanShaderSourceCache cache;
    Sm3dlPicaDeferredPlanBuilder builder(cache);
    builder.Configure(true, true);
    auto batch = BeginOwned(builder, MakeSubmissions(60U, 2U));
    auto early = builder.MakeDeferredPlan(batch, 0U);
    std::string error;
    Require(!ResolveSm3dlPicaDeferredDrawPlan(early, &error),
            "an unpublished placeholder must not resolve");
    auto batch2 = BeginOwned(builder, MakeSubmissions(70U, 64U));
    std::vector<Sm3dlPicaVulkanDrawPlan> plans;
    for (size_t index = 0; index < 64U; ++index)
        plans.push_back(builder.MakeDeferredPlan(batch2, index));
    builder.Publish(std::move(batch2));
    // Stopping the worker mid-batch leaves the rest to the consumer.
    builder.StopWorker();
    Require(!builder.WorkerEnabled(), "worker still enabled after stop");
    for (auto& plan : plans) {
        Require(ResolveSm3dlPicaDeferredDrawPlan(plan, &error), error);
        Require(plan.Deferred == nullptr && !plan.VertexBindings.empty(),
                "plan after a stopped worker");
    }
}

void TestConcurrentBatches() {
    // Many drain passes: the worker builds ahead while the consumer resolves
    // newest-first, sharing one shader cache.
    Sm3dlPicaVulkanShaderSourceCache cache;
    Sm3dlPicaDeferredPlanBuilder builder(cache);
    builder.Configure(true, true);
    const auto expected = SerialPlans(MakeSubmissions(1000U, 16U));
    std::vector<std::vector<Sm3dlPicaVulkanDrawPlan>> passes;
    for (size_t pass = 0; pass < 40U; ++pass) {
        auto batch = BeginOwned(builder, MakeSubmissions(1000U, 16U));
        std::vector<Sm3dlPicaVulkanDrawPlan> plans;
        for (size_t index = 0; index < 16U; ++index)
            plans.push_back(builder.MakeDeferredPlan(batch, index));
        builder.Publish(std::move(batch));
        passes.push_back(std::move(plans));
    }
    std::string error;
    for (auto pass = passes.rbegin(); pass != passes.rend(); ++pass) {
        for (size_t index = 0; index < pass->size(); ++index) {
            Require(ResolveSm3dlPicaDeferredDrawPlan((*pass)[index], &error), error);
            RequireSamePlan(expected[index], (*pass)[index], "concurrent");
        }
    }
}

} // namespace

constexpr uint64_t kMaxPlanAllocations = 2U;  // medido em 2026-10-22
constexpr uint64_t kMaxPlanAllocationsTextured = 3U;

// Allocations of one plan build once the shader cache is warm. The
// submission's payloads move into the plan; what is left is the plan's own
// vectors. A rise here is heap traffic on every draw of every frame.
void TestPlanBuildAllocations() {
    Sm3dlPicaVulkanShaderSourceCache cache;
    Sm3dlPicaDeferredPlanBuilder builder(cache);
    std::string error;
    Sm3dlPicaVulkanDrawPlan plan;
    for (bool textured : {false, true}) {
        // The game's draws share their shader stores: copies of one packet.
        const auto source = MakeSubmission(1U, 1U, 0x1F000000U, textured);
        auto warm = source;
        Require(builder.Build(warm, plan, &error), error);
        auto submission = source;
        const uint64_t before = gAllocations.load();
        Require(builder.Build(submission, plan, &error), error);
        const uint64_t spent = gAllocations.load() - before;
        std::cout << "plan build allocations (textured=" << textured << "): " << spent << '\n';
        Require(spent <= (textured ? kMaxPlanAllocationsTextured : kMaxPlanAllocations),
                "plan build allocates more than before");
    }
}

// guia 4.8: the plan is moved once per draw (worker lot -> frame) and its
// fixed-size arrays are copied by that move. The uber program keeps only its
// key, identity and hooks; the plan must not grow back toward 15.7 KB.
static_assert(sizeof(Sm3dlPicaVulkanDrawPlan) <= 10U * 1024U,
              "draw plan grew back: every draw copies it (guia 4.8)");

// A resolved frame kept as the previous frame of the intermediate
// (interpolation) and of a repeat must not depend on its batch: the batch is
// recycled and refilled by later frames while the old frame is still read.
void TestResolvedFrameOutlivesItsBatch(bool worker) {
    constexpr size_t kDraws = 12U;
    // Uber preparation on (window setup: alwaysAvailablePrograms).
    const auto expectedOld = SerialPlans(MakeSubmissions(1U, kDraws), true);
    const auto expectedNew = SerialPlans(MakeSubmissions(101U, kDraws), true);
    Sm3dlPicaVulkanShaderSourceCache cache;
    cache.UberFragments = true;
    Sm3dlPicaDeferredPlanBuilder builder(cache);
    builder.Configure(true, worker);
    const auto closeFrame = [&](uint64_t firstId) {
        auto batch = BeginOwned(builder, MakeSubmissions(firstId, kDraws));
        Sm3dlPicaVisualFrameAccumulator accumulator;
        for (size_t index = 0; index < kDraws; ++index)
            accumulator.Append(builder.MakeDeferredPlan(batch, index));
        builder.Publish(std::move(batch));
        Sm3dlPicaDisplayTransferSubmission top;
        top.CompletionId = firstId;
        top.AfterDrawSubmissionId = firstId + kDraws;
        top.InputPhysicalAddress = 0x1F000000U;
        top.OutputPhysicalAddress = 0x1E000000U;
        auto frames = accumulator.FinishFrames(top, {});
        Require(frames.size() == 1U, "frame close");
        std::string error;
        Require(ResolveSm3dlPicaDeferredVisualFrame(frames[0], &error), error);
        return std::move(frames[0]);
    };
    // The parametric program is part of what the frame must keep.
    Require(std::ranges::any_of(expectedOld,
                                [](const auto& plan) {
                                    return plan.SharedUberFragmentShaderSource != nullptr &&
                                           plan.UberFragmentShader.StateKey != 0U;
                                }),
            "fixture draws carry no uber program");
    auto previous = closeFrame(1U);
    // Every placeholder is gone: the batch went back to the pool...
    for (int wait = 0; wait < 2000 && builder.Stats().LiveBatches != 0U; ++wait)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    Require(builder.Stats().LiveBatches == 0U,
            "a resolved frame still holds its batch");
    // ...and the next frame reuses (and overwrites) its storage.
    auto current = closeFrame(101U);
    Require(builder.Stats().AllocatedBatches == 1U,
            "the second frame did not reuse the recycled batch");
    for (size_t index = 0; index < kDraws; ++index) {
        RequireSamePlan(expectedOld[index], previous.Draws[index],
                        "previous frame after its batch was reused");
        RequireSamePlan(expectedNew[index], current.Draws[index],
                        "current frame");
    }
    // The intermediate reads both frames through views of their plans.
    Sm3dlPicaVisualFrameViewSample view;
    Require(ViewSm3dlPicaVisualFrame(previous, view, false) &&
                view.Draws.size() == kDraws &&
                view.Draws[0].BasePlan == &previous.Draws[0],
            "view of the previous frame");
    RequireSamePlan(expectedOld[kDraws - 1U], *view.Draws[kDraws - 1U].BasePlan,
                    "view after reuse");
}

void TestPrecomputedAndMixedStrictIdentities() {
    constexpr size_t kDraws = 16U;
    const auto expected = SerialPlans(MakeSubmissions(300U, kDraws));

    // 1. All worker-built: wait for worker before resolving so every strict
    // identity comes from batch.StrictIdentities[index] (and Submissions are
    // cleared off-thread by the worker before BatchRecycler runs).
    {
        Sm3dlPicaVulkanShaderSourceCache cache;
        Sm3dlPicaDeferredPlanBuilder builder(cache);
        builder.Configure(true, true);
        auto batch = BeginOwned(builder, MakeSubmissions(300U, kDraws));
        Sm3dlPicaVisualFrameAccumulator accumulator;
        for (size_t i = 0; i < kDraws; ++i) {
            accumulator.Append(builder.MakeDeferredPlan(batch, i));
        }
        builder.Publish(std::move(batch));
        for (int wait = 0; wait < 2000 && builder.Stats().WorkerBuilds < kDraws; ++wait) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        Require(builder.Stats().WorkerBuilds == kDraws,
                "worker did not build all slots before resolution");
        Sm3dlPicaDisplayTransferSubmission top;
        top.CompletionId = 301U;
        top.AfterDrawSubmissionId = 300U + kDraws;
        top.InputPhysicalAddress = 0x1F000000U;
        top.OutputPhysicalAddress = 0x1E000000U;
        auto frames = accumulator.FinishFrames(top, {});
        Require(frames.size() == 1U && frames[0].StrictDrawIdentities.empty(),
                "worker-built frame expected deferred identities");
        std::string error;
        Require(ResolveSm3dlPicaDeferredVisualFrame(frames[0], &error), error);
        Require(builder.Stats().ConsumerBuilds == 0U,
                "worker-built resolution unexpectedly ran consumer builds");
        Require(frames[0].StrictDrawIdentities.size() == kDraws,
                "worker-built strict identity count");
        for (size_t i = 0; i < kDraws; ++i) {
            Require(frames[0].StrictDrawIdentities[i] ==
                        ComputeSm3dlPicaVisualDrawIdentity(expected[i]),
                    "worker-precomputed strict identity differed from direct computation");
            Require(frames[0].StrictDrawIdentities[i] ==
                        ComputeSm3dlPicaVisualDrawIdentity(frames[0].Draws[i]),
                    "worker-precomputed strict identity differed from resolved draw");
        }
    }

    // 2. Mixed frame: non-deferred prefix + worker-built deferred middle +
    // consumer-built deferred + non-deferred suffix.
    {
        Sm3dlPicaVulkanShaderSourceCache workerCache;
        Sm3dlPicaDeferredPlanBuilder workerBuilder(workerCache);
        workerBuilder.Configure(true, true);
        Sm3dlPicaVulkanShaderSourceCache consumerCache;
        Sm3dlPicaDeferredPlanBuilder consumerBuilder(consumerCache);
        consumerBuilder.Configure(true, false);

        auto allSubs = MakeSubmissions(300U, kDraws);
        std::vector<Sm3dlPicaDrawSubmission> workerSubs(
            std::make_move_iterator(allSubs.begin() + 2),
            std::make_move_iterator(allSubs.begin() + 6));
        std::vector<Sm3dlPicaDrawSubmission> consumerSubs(
            std::make_move_iterator(allSubs.begin() + 6),
            std::make_move_iterator(allSubs.begin() + 10));
        auto workerBatch = BeginOwned(workerBuilder, std::move(workerSubs));
        auto consumerBatch = BeginOwned(consumerBuilder, std::move(consumerSubs));

        Sm3dlPicaVisualFrame frame;
        frame.Draws.push_back(expected[0]);
        frame.Draws.push_back(expected[1]);
        for (size_t i = 0; i < 4U; ++i) {
            frame.Draws.push_back(workerBuilder.MakeDeferredPlan(workerBatch, i));
        }
        for (size_t i = 0; i < 4U; ++i) {
            frame.Draws.push_back(consumerBuilder.MakeDeferredPlan(consumerBatch, i));
        }
        frame.Draws.push_back(expected[10]);
        frame.Draws.push_back(expected[11]);

        workerBuilder.Publish(std::move(workerBatch));
        consumerBuilder.Publish(std::move(consumerBatch));
        for (int wait = 0; wait < 2000 && workerBuilder.Stats().WorkerBuilds < 4U; ++wait) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::string error;
        Require(ResolveSm3dlPicaDeferredVisualFrame(frame, &error), error);
        Require(frame.StrictDrawIdentities.size() == frame.Draws.size(),
                "mixed frame strict identity count");
        for (size_t i = 0; i < frame.Draws.size(); ++i) {
            Require(frame.StrictDrawIdentities[i] ==
                        ComputeSm3dlPicaVisualDrawIdentity(expected[i]),
                    "mixed frame strict identity mismatch");
        }
    }

    // 3. Error mid-frame clears StrictDrawIdentities instead of leaving partial data.
    {
        Sm3dlPicaVulkanShaderSourceCache cache;
        Sm3dlPicaDeferredPlanBuilder builder(cache);
        builder.Configure(true, false);
        auto subs = MakeSubmissions(400U, 3U);
        subs[2].Resources.erase(subs[2].Resources.begin() + 1);
        auto batch = BeginOwned(builder, std::move(subs));
        Sm3dlPicaVisualFrame frame;
        for (size_t i = 0; i < 3U; ++i) {
            frame.Draws.push_back(builder.MakeDeferredPlan(batch, i));
        }
        builder.Publish(std::move(batch));
        std::string error;
        Require(!ResolveSm3dlPicaDeferredVisualFrame(frame, &error),
                "broken frame unexpectedly succeeded");
        Require(frame.StrictDrawIdentities.empty(),
                "failed resolution left partial StrictDrawIdentities");
    }
}

void TestWholeBatchSwapAndFallback() {
    Sm3dlPicaVulkanShaderSourceCache serialCache;
    Sm3dlPicaVulkanShaderSourceCache deferredCache;
    Sm3dlPicaDeferredPlanBuilder builder(deferredCache);
    builder.Configure(true, true);

    const auto waitForWorker = [&](uint64_t expectedBuilds) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (builder.Stats().WorkerBuilds < expectedBuilds &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        Require(builder.Stats().WorkerBuilds >= expectedBuilds,
                "worker did not finish batch before whole-batch resolve");
        // Let WorkerLoop store WorkerCompleted before returning.
        while (builder.Stats().QueuedBatches != 0U &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    };

    Sm3dlPicaDisplayTransferSubmission top{};
    top.InputPhysicalAddress = 0x1F000000U;
    top.OutputPhysicalAddress = 0x1E000000U;

    // 1. Large batch (12 draws) followed by smaller batch (5 draws) reusing
    // the recycled batch: both must take the single-lock whole-batch swap,
    // produce exact plans + strict identities, and recycle without cycles.
    uint64_t totalWorkerBuilds = 0U;
    for (const size_t drawCount : {size_t{12}, size_t{5}}) {
        auto serialSubmissions = MakeSubmissions(600U + drawCount * 10U, drawCount);
        auto deferredSubmissions = serialSubmissions;
        Sm3dlPicaVisualFrameAccumulator serialAcc;
        for (auto& s : serialSubmissions) {
            Sm3dlPicaVulkanDrawPlan plan;
            std::string error;
            Require(BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
                        s, plan, &error, &serialCache),
                    error);
            serialAcc.Append(std::move(plan));
        }
        auto serialFrames = serialAcc.FinishFrames(top, {});
        Require(serialFrames.size() == 1U, "expected one serial frame");

        Sm3dlPicaVisualFrameAccumulator deferredAcc;
        auto batch = builder.BeginBatch(deferredSubmissions);
        for (size_t i = 0; i < drawCount; ++i) {
            deferredAcc.Append(builder.MakeDeferredPlan(batch, i));
        }
        builder.Publish(std::move(batch));
        totalWorkerBuilds += drawCount;
        waitForWorker(totalWorkerBuilds);

        auto deferredFrames = deferredAcc.FinishFrames(top, {});
        Require(deferredFrames.size() == 1U, "expected one deferred frame");
        const auto* const placeholderBuf = deferredFrames[0].Draws.data();
        const uint64_t locksBefore = builder.Stats().ConsumerLocks;
        std::string error;
        Require(ResolveSm3dlPicaDeferredVisualFrame(deferredFrames[0], &error),
                error);
        Require(deferredFrames[0].Draws.data() != placeholderBuf,
                "whole-batch swap did not exchange backing vector");
        // One lock while the worker has not yet marked the batch completed, none
        // after (the lockless completed-batch resolve): never more than one.
        std::printf("whole-batch swap build locks: %llu\n",
                    static_cast<unsigned long long>(builder.Stats().ConsumerLocks - locksBefore));
        Require(builder.Stats().ConsumerLocks <= locksBefore + 1U,
                "whole-batch swap took more than one build lock");
        Require(deferredFrames[0].Draws.size() == drawCount,
                "whole-batch swap left wrong draw count after shrink");
        Require(deferredFrames[0].StrictDrawIdentities.size() == drawCount,
                "whole-batch swap left wrong StrictDrawIdentities count");
        for (size_t i = 0; i < drawCount; ++i) {
            RequireSamePlan(serialFrames[0].Draws[i], deferredFrames[0].Draws[i],
                            "whole-batch swap");
            Require(deferredFrames[0].StrictDrawIdentities[i] ==
                        ComputeSm3dlPicaVisualDrawIdentity(
                            deferredFrames[0].Draws[i]),
                    "whole-batch swap StrictDrawIdentity mismatch");
        }
        deferredFrames.clear();
        Require(builder.Stats().LiveBatches == 0U,
                "whole-batch swap leaked batch reference (self-cycle)");
    }

    // 2. Single batch with trailing Unused slots (e.g. skipped backdrop draws)
    // still swaps cleanly and recycles back to zero live batches.
    {
        auto submissions = MakeSubmissions(800U, 8U);
        Sm3dlPicaVisualFrameAccumulator acc;
        auto batch = builder.BeginBatch(submissions);
        for (size_t i = 0; i < 5U; ++i) {
            acc.Append(builder.MakeDeferredPlan(batch, i));
        }
        builder.Publish(std::move(batch));
        totalWorkerBuilds += 5U;
        waitForWorker(totalWorkerBuilds);
        auto frames = acc.FinishFrames(top, {});
        Require(frames.size() == 1U, "expected one frame with unused tail");
        std::string error;
        Require(ResolveSm3dlPicaDeferredVisualFrame(frames[0], &error), error);
        Require(frames[0].Draws.size() == 5U &&
                    frames[0].StrictDrawIdentities.size() == 5U,
                "unused-tail whole-batch swap left wrong size");
        frames.clear();
        Require(builder.Stats().LiveBatches == 0U,
                "unused-tail batch leaked");
    }

    // 3. One batch split across two frames must fall back to per-slot resolve
    // without stealing the second frame's slots.
    {
        std::vector<Sm3dlPicaDrawSubmission> submissions;
        for (size_t i = 0; i < 6U; ++i) {
            submissions.push_back(MakeSubmission(
                900U + i, static_cast<uint32_t>(i), 0x1F000000U, i % 2U == 0U));
        }
        Sm3dlPicaVisualFrameAccumulator accA;
        Sm3dlPicaVisualFrameAccumulator accB;
        auto batch = builder.BeginBatch(submissions);
        for (size_t i = 0; i < 3U; ++i) {
            accA.Append(builder.MakeDeferredPlan(batch, i));
        }
        for (size_t i = 3U; i < 6U; ++i) {
            accB.Append(builder.MakeDeferredPlan(batch, i));
        }
        builder.Publish(std::move(batch));
        totalWorkerBuilds += 6U;
        waitForWorker(totalWorkerBuilds);
        auto framesA = accA.FinishFrames(top, {});
        auto framesB = accB.FinishFrames(top, {});
        std::string error;
        Require(ResolveSm3dlPicaDeferredVisualFrame(framesA[0], &error), error);
        Require(ResolveSm3dlPicaDeferredVisualFrame(framesB[0], &error), error);
        Require(framesA[0].Draws.size() == 3U && framesB[0].Draws.size() == 3U,
                "split batch lost draws");
        Require(framesA[0].Draws[0].SubmissionId == 900U &&
                    framesB[0].Draws[0].SubmissionId == 903U,
                "split batch resolved wrong slots");
        framesA.clear();
        framesB.clear();
        Require(builder.Stats().LiveBatches == 0U,
                "split batch leaked");
    }

    // 4. Multi-batch frame where all batches are WorkerCompleted resolves
    // locklessly (zero ConsumerLocks) with identical plans and StrictDrawIdentities.
    {
        auto subsA = MakeSubmissions(1100U, 4U);
        auto subsB = MakeSubmissions(1200U, 5U);
        Sm3dlPicaVisualFrameAccumulator serialAcc;
        Sm3dlPicaVulkanShaderSourceCache serialCache;
        for (const auto& sub : subsA) {
            Sm3dlPicaVulkanDrawPlan plan;
            std::string error;
            Require(BuildSm3dlPicaVulkanDrawPlan(sub, plan, &error, &serialCache), error);
            serialAcc.Append(std::move(plan));
        }
        for (const auto& sub : subsB) {
            Sm3dlPicaVulkanDrawPlan plan;
            std::string error;
            Require(BuildSm3dlPicaVulkanDrawPlan(sub, plan, &error, &serialCache), error);
            serialAcc.Append(std::move(plan));
        }
        auto serialFrames = serialAcc.FinishFrames(top, {});
        Require(serialFrames.size() == 1U, "expected one serial multi-batch frame");

        Sm3dlPicaVisualFrameAccumulator deferredAcc;
        auto batchA = builder.BeginBatch(subsA);
        for (size_t i = 0; i < 4U; ++i) {
            deferredAcc.Append(builder.MakeDeferredPlan(batchA, i));
        }
        builder.Publish(std::move(batchA));
        auto batchB = builder.BeginBatch(subsB);
        for (size_t i = 0; i < 5U; ++i) {
            deferredAcc.Append(builder.MakeDeferredPlan(batchB, i));
        }
        builder.Publish(std::move(batchB));
        totalWorkerBuilds += 9U;
        waitForWorker(totalWorkerBuilds);
        // Wait briefly for WorkerCompleted release store on the final batch.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (builder.Stats().QueuedBatches != 0U &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        auto deferredFrames = deferredAcc.FinishFrames(top, {});
        Require(deferredFrames.size() == 1U, "expected one deferred multi-batch frame");
        const uint64_t locksBefore = builder.Stats().ConsumerLocks;
        std::string error;
        Require(ResolveSm3dlPicaDeferredVisualFrame(deferredFrames[0], &error), error);
        Require(builder.Stats().ConsumerLocks == locksBefore,
                "multi-batch WorkerCompleted frame should resolve locklessly");
        Require(deferredFrames[0].Draws.size() == 9U &&
                    deferredFrames[0].StrictDrawIdentities.size() == 9U,
                "multi-batch lockless resolve left wrong draw count");
        for (size_t i = 0; i < 9U; ++i) {
            RequireSamePlan(serialFrames[0].Draws[i], deferredFrames[0].Draws[i],
                            "multi-batch lockless resolve");
            Require(deferredFrames[0].StrictDrawIdentities[i] ==
                        ComputeSm3dlPicaVisualDrawIdentity(deferredFrames[0].Draws[i]),
                    "multi-batch lockless StrictDrawIdentity mismatch");
        }
        deferredFrames.clear();
        Require(builder.Stats().LiveBatches == 0U,
                "multi-batch lockless resolve leaked batch");
    }

    builder.StopWorker();
}

void TestDeferredMetaTrackingAndCopyInvalidation() {
    Sm3dlPicaVulkanShaderSourceCache cache;
    std::string error;

    // 1. Direct BuildSm3dlPicaVulkanDrawPlan leaves DeferredMetaValid false
    // (safe for callers that mutate Floats/Loaders afterward), while
    // BuildSm3dlPicaVulkanDrawPlanAndConsumeResources sets exact masks.
    {
        auto sub = MakeSubmission(1000U, 1U, 0x1F000000U, false);
        sub.Packet.VertexShader.FloatUniforms[21] = {2.0F, 3.0F, 4.0F, 5.0F}; // page 5
        sub.Packet.VertexShader.FloatUniforms[88] = {6.0F, 7.0F, 8.0F, 9.0F}; // page 22
        Sm3dlPicaVulkanDrawPlan directPlan;
        Require(BuildSm3dlPicaVulkanDrawPlan(sub, directPlan, &error, &cache), error);
        Require(!directPlan.DeferredMetaValid.Value,
                "direct plan build should not enable deferred metadata");
        Require(directPlan.NonZeroLoaderMask == 0x0FFFU &&
                    directPlan.VertexFloatUniformNonZeroPageMask == 0x00FFFFFFU,
                "direct plan build should keep conservative full masks");

        Sm3dlPicaVulkanDrawPlan consumedPlan;
        Require(BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
                    sub, consumedPlan, &error, &cache),
                error);
        Require(consumedPlan.DeferredMetaValid.Value,
                "consumed plan build should enable deferred metadata");
        const uint32_t expectedFloatMask =
            (uint32_t{1U} << 0U) | (uint32_t{1U} << 5U) | (uint32_t{1U} << 22U);
        Require(consumedPlan.VertexFloatUniformNonZeroPageMask == expectedFloatMask,
                "unexpected vertex float uniform non-zero page mask");
        Require(consumedPlan.NonZeroLoaderMask == 0x0001U,
                "unexpected non-zero loader mask");
        Require(ComputeSm3dlPicaVisualDrawIdentity(consumedPlan) ==
                    ComputeSm3dlPicaVisualDrawIdentity(directPlan),
                "deferred-meta draw identity diverged from untracked identity");

        // 2. Warm-plan recycling: page 5 and page 22 transition back to zero,
        // while page 10 becomes non-zero. Zeroed pages must be cleared to +0.0f.
        consumedPlan.ReleasePayloads();
        Require(consumedPlan.DeferredMetaValid.Value,
                "ReleasePayloads should preserve warm float-page tracking");
        auto sub2 = MakeSubmission(1001U, 2U, 0x1F000000U, false);
        sub2.Packet.VertexShader.FloatUniforms[41] = {10.0F, 11.0F, 12.0F, 13.0F}; // page 10
        Require(BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
                    sub2, consumedPlan, &error, &cache),
                error);
        const uint32_t expectedFloatMask2 =
            (uint32_t{1U} << 0U) | (uint32_t{1U} << 10U);
        Require(consumedPlan.DeferredMetaValid.Value &&
                    consumedPlan.VertexFloatUniformNonZeroPageMask == expectedFloatMask2,
                "warm-plan recycle did not update float page mask");
        const std::array<float, 4> zeroRow{0.0F, 0.0F, 0.0F, 0.0F};
        Require(consumedPlan.VertexShader.Uniforms.Floats[21] == zeroRow &&
                    consumedPlan.VertexShader.Uniforms.Floats[88] == zeroRow,
                "warm-plan recycle failed to zero pages that became inactive");
        Require(consumedPlan.VertexShader.Uniforms.Floats[41][0] == 10.0F,
                "warm-plan recycle lost newly active float uniform page");

        // 3. Copy invalidation: copying a tracked plan clears DeferredMetaValid
        // so direct mutation of previously-zero pages/loaders is still detected.
        Sm3dlPicaVulkanDrawPlan copied = consumedPlan;
        Require(consumedPlan.DeferredMetaValid.Value && !copied.DeferredMetaValid.Value,
                "plan copy did not invalidate DeferredMetaValid");
        copied.VertexShader.Uniforms.Floats[60] = {9.0F, 8.0F, 7.0F, 6.0F};
        Sm3dlPicaVisualFrame frameA;
        frameA.Sequence = 1U;
        frameA.Draws.push_back(std::move(consumedPlan));
        Sm3dlPicaVisualFrame frameB;
        frameB.Sequence = 2U;
        frameB.Draws.push_back(copied);
        const auto diffTrans = AnalyzeSm3dlPicaVisualTransition(frameA, frameB);
        Require(diffTrans.MatchedDraws == 1U &&
                    diffTrans.ChangedContinuousDraws == 1U,
                "copied plan mutation in previously-zero float page was missed");

        Sm3dlPicaVulkanDrawPlan loaderMutated = copied;
        loaderMutated.State.VertexInput.Loaders[7].ByteStride = 16U;
        Require(ComputeSm3dlPicaVisualDrawIdentity(loaderMutated) !=
                    ComputeSm3dlPicaVisualDrawIdentity(copied),
                "copied plan mutation in previously-zero loader missed by identity");
    }

    // 4. Bit-exact equivalence between tracked (DeferredMetaValid=true) and
    // untracked (copied, DeferredMetaValid=false) frames across transition
    // analysis and sampling, including shared clean-finite FogLut + NaN check.
    {
        Sm3dlPicaZeroDefaultArray<uint32_t, 128> sharedRawFogLut;
        sharedRawFogLut.Mutable()[0] = 0x00080100U;
        sharedRawFogLut.Mutable()[1] = 0x00100200U;
        auto makeFrameSub = [&](uint64_t id, uint32_t variant, float tx) {
            auto sub = MakeSubmission(id, variant, 0x1F000000U, false);
            sub.Packet.VertexShader.FloatUniforms[0] = {1.0F, 0.0F, 0.0F, tx};
            sub.Packet.VertexShader.FloatUniforms[36] = {0.0F, 1.0F, 0.0F, tx * 0.5F};
            // Populate valid PICA fog mode (5) and shared Fog LUT so decoded
            // FogLut shares clean-finite Storage via fogMemo.
            sub.Packet.Registers[0x0E0U] = 0x00000005U;
            sub.Packet.FogLut = sharedRawFogLut;
            sub.State.VertexInput.Loaders[3].DataOffset = 64U;
            return sub;
        };

        Sm3dlPicaVisualFrame trackedPrev;
        Sm3dlPicaVisualFrame trackedCur;
        trackedPrev.Sequence = 10U;
        trackedCur.Sequence = 11U;
        for (size_t i = 0; i < 4U; ++i) {
            auto sPrev = makeFrameSub(2000U + i, static_cast<uint32_t>(i), 1.0F + static_cast<float>(i));
            auto sCur = makeFrameSub(2100U + i, static_cast<uint32_t>(i), 1.5F + static_cast<float>(i));
            Sm3dlPicaVulkanDrawPlan pPrev;
            Sm3dlPicaVulkanDrawPlan pCur;
            const bool okPrev = BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(sPrev, pPrev, &error, &cache);
            Require(okPrev, error);
            const bool okCur = BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(sCur, pCur, &error, &cache);
            Require(okCur, error);
            Require(pPrev.DeferredMetaValid.Value && pCur.DeferredMetaValid.Value,
                    "expected tracked plans");
            Require(pPrev.FragmentShader.Uniforms.FogLut.SameStorage(
                        pCur.FragmentShader.Uniforms.FogLut) &&
                        pPrev.FragmentShader.Uniforms.FogLut.IsCleanFinite(),
                    "expected shared clean-finite FogLut storage");
            trackedPrev.Draws.push_back(std::move(pPrev));
            trackedCur.Draws.push_back(std::move(pCur));
        }

        // Untracked copy (copy ctor resets DeferredMetaValid to false on every draw).
        Sm3dlPicaVisualFrame untrackedPrev = trackedPrev;
        Sm3dlPicaVisualFrame untrackedCur = trackedCur;
        for (size_t i = 0; i < trackedPrev.Draws.size(); ++i) {
            Require(!untrackedPrev.Draws[i].DeferredMetaValid.Value &&
                        !untrackedCur.Draws[i].DeferredMetaValid.Value,
                    "frame copy should clear DeferredMetaValid");
            Require(ComputeSm3dlPicaVisualDrawIdentity(trackedPrev.Draws[i]) ==
                        ComputeSm3dlPicaVisualDrawIdentity(untrackedPrev.Draws[i]),
                    "tracked vs untracked prev draw identity mismatch");
            Require(ComputeSm3dlPicaVisualDrawIdentity(trackedCur.Draws[i]) ==
                        ComputeSm3dlPicaVisualDrawIdentity(untrackedCur.Draws[i]),
                    "tracked vs untracked cur draw identity mismatch");
        }

        const auto trackedTrans = AnalyzeSm3dlPicaVisualTransition(trackedPrev, trackedCur);
        const auto untrackedTrans = AnalyzeSm3dlPicaVisualTransition(untrackedPrev, untrackedCur);
        Require(trackedTrans.MatchedDraws == untrackedTrans.MatchedDraws &&
                    trackedTrans.ChangedContinuousDraws == untrackedTrans.ChangedContinuousDraws &&
                    trackedTrans.StrictUniqueMatchedDraws == untrackedTrans.StrictUniqueMatchedDraws &&
                    trackedTrans.MedianNormalizedContinuousDelta ==
                        untrackedTrans.MedianNormalizedContinuousDelta &&
                    trackedTrans.P90NormalizedContinuousDelta ==
                        untrackedTrans.P90NormalizedContinuousDelta,
                "tracked vs untracked transition analysis mismatch");

        Sm3dlPicaVisualFrameSample trackedSample;
        Sm3dlPicaVisualFrameSample untrackedSample;
        Require(SampleSm3dlPicaVisualFrame(trackedPrev, trackedCur, 0.5F, trackedSample),
                "tracked sample failed");
        Require(SampleSm3dlPicaVisualFrame(untrackedPrev, untrackedCur, 0.5F, untrackedSample),
                "untracked sample failed");
        Require(trackedSample.Draws.size() == untrackedSample.Draws.size() &&
                    trackedSample.InterpolatedDraws == untrackedSample.InterpolatedDraws,
                "tracked vs untracked sample size mismatch");
        for (size_t i = 0; i < trackedSample.Draws.size(); ++i) {
            Require(trackedSample.Draws[i].VertexShader.Uniforms.Floats ==
                        untrackedSample.Draws[i].VertexShader.Uniforms.Floats &&
                        trackedSample.Draws[i].FragmentShader.Uniforms.FogLut.Values() ==
                            untrackedSample.Draws[i].FragmentShader.Uniforms.FogLut.Values(),
                    "tracked vs untracked sampled uniforms mismatch");
        }

        // 5. FogLut Mutable() must clear CleanFinite so shared storage with NaN
        // is NOT falsely treated as equal.
        Sm3dlPicaVisualFrame nanPrev;
        Sm3dlPicaVisualFrame nanCur;
        nanPrev.Sequence = 20U;
        nanCur.Sequence = 21U;
        Sm3dlPicaVulkanDrawPlan nanPlan = untrackedPrev.Draws[0];
        nanPlan.FragmentShader.Uniforms.FogLut.Mutable()[0][0] =
            std::numeric_limits<float>::quiet_NaN();
        Require(!nanPlan.FragmentShader.Uniforms.FogLut.IsCleanFinite(),
                "FogLut::Mutable() failed to clear CleanFinite");
        Sm3dlPicaVulkanDrawPlan nanPlanCopy = nanPlan;
        Require(nanPlan.FragmentShader.Uniforms.FogLut.SameStorage(
                    nanPlanCopy.FragmentShader.Uniforms.FogLut),
                "expected shared FogLut storage across copy");
        nanPrev.Draws.push_back(std::move(nanPlan));
        nanCur.Draws.push_back(std::move(nanPlanCopy));
        const auto nanTrans = AnalyzeSm3dlPicaVisualTransition(nanPrev, nanCur);
        Require(nanTrans.MatchedDraws == 1U &&
                    nanTrans.ChangedContinuousDraws == 1U,
                "shared NaN FogLut should still register as differing");
    }

    // 6. Toggling ab_cycle kCaches OFF (v68 cache sizes) must produce identical
    // canonical identities, geometry identities, and draw identities.
    {
        auto subBase = MakeSubmission(3000U, 3U, 0x1F000000U, true);
        auto subLegacy = MakeSubmission(3000U, 3U, 0x1F000000U, true);
        Sm3dlPicaVulkanDrawPlan planBase;
        Sm3dlPicaVulkanDrawPlan planLegacy;
        Fast::PicaAbCycle::gState.Bits.store(0U);
        const bool okBase = BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
            subBase, planBase, &error, &cache);
        Require(okBase, error);
        Fast::PicaAbCycle::gState.Bits.store(Fast::PicaAbCycle::kCaches);
        const bool okLegacy = BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
            subLegacy, planLegacy, &error, &cache);
        Fast::PicaAbCycle::gState.Bits.store(0U);
        Require(okLegacy, error);
        Require(planBase.CanonicalIdentity == planLegacy.CanonicalIdentity &&
                    planBase.GeometryIdentity == planLegacy.GeometryIdentity &&
                    ComputeSm3dlPicaVisualDrawIdentity(planBase) ==
                        ComputeSm3dlPicaVisualDrawIdentity(planLegacy),
                "kCaches toggle changed plan canonical/geometry/draw identity");
    }

    // 7. Known default LightBinding tracking: true for default-light consumed
    // plans, false for custom-light plans, preserved across move, and cleared
    // on copy so mutating copy.LightBinding is still detected in transitions.
    {
        auto subDefault = MakeSubmission(3100U, 1U, 0x1F000000U, false);
        Sm3dlPicaVulkanDrawPlan planDefault;
        const bool okDefault = BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
            subDefault, planDefault, &error, &cache);
        Require(okDefault, error);
        Require(planDefault.HasKnownDefaultLightBinding() &&
                    !planDefault.HasUninitializedLightBinding(),
                "default-light consumed plan should set HasKnownDefaultLightBinding");

        Sm3dlPicaVulkanDrawPlan movedDefault(std::move(planDefault));
        Require(movedDefault.HasKnownDefaultLightBinding(),
                "move should preserve HasKnownDefaultLightBinding");

        auto subCustom = MakeSubmission(3101U, 1U, 0x1F000000U, false);
        subCustom.Packet.LightBinding.Mutable().Sources[0].Kind =
            Fast::Renderer3ds::PicaNativeLightSource::Type::Directional;
        subCustom.Packet.LightBinding.Mutable().Sources[0].SourceIdentity = 42U;
        Sm3dlPicaVulkanDrawPlan planCustom;
        const bool okCustom = BuildSm3dlPicaVulkanDrawPlanAndConsumeResources(
            subCustom, planCustom, &error, &cache);
        Require(okCustom, error);
        Require(!planCustom.HasKnownDefaultLightBinding() &&
                    !planCustom.HasUninitializedLightBinding(),
                "custom-light consumed plan must not set HasKnownDefaultLightBinding");

        // Mutating a copied default-light plan must still show up as a
        // LightBinding transition delta because copy clears DeferredMetaValid.
        Sm3dlPicaVulkanDrawPlan mutatedCopy = movedDefault;
        Require(!mutatedCopy.HasKnownDefaultLightBinding(),
                "copy must clear HasKnownDefaultLightBinding");
        mutatedCopy.LightBinding.Sources[0].Kind =
            Fast::Renderer3ds::PicaNativeLightSource::Type::Point;
        mutatedCopy.LightBinding.Sources[0].SourceIdentity = 99U;

        Sm3dlPicaVisualFrame fPrev;
        Sm3dlPicaVisualFrame fCur;
        fPrev.Sequence = 30U;
        fCur.Sequence = 31U;
        fPrev.Draws.push_back(std::move(movedDefault));
        fCur.Draws.push_back(std::move(mutatedCopy));
        const auto trans = AnalyzeSm3dlPicaVisualTransition(fPrev, fCur);
        Require(trans.MatchedDraws == 1U && trans.ChangedContinuousDraws == 1U,
                "copied plan LightBinding mutation missed by transition analysis");
    }

    // 8. UninitializedTag plans and deferred placeholders must support copy,
    // copy-assign, move, and move-assign without touching uninitialized fields
    // (verified under UBSan/ASan), and building into an uninitialized slot must
    // leave a fully valid plan.
    {
        Sm3dlPicaVulkanDrawPlan bareA(Sm3dlPicaUninitializedTag{});
        Require(bareA.HasUninitializedLightBinding() &&
                    !bareA.HasKnownDefaultLightBinding(),
                "bare UninitializedTag plan should mark uninitialized light binding");
        Sm3dlPicaVulkanDrawPlan bareCopy(bareA);
        Require(bareCopy.HasUninitializedLightBinding(),
                "copy of bare UninitializedTag plan should stay uninitialized");
        Sm3dlPicaVulkanDrawPlan bareMoved(std::move(bareCopy));
        Require(bareMoved.HasUninitializedLightBinding(),
                "move of bare UninitializedTag plan should stay uninitialized");
        Sm3dlPicaVulkanDrawPlan bareAssigned;
        bareAssigned = bareA;
        Require(bareAssigned.HasUninitializedLightBinding(),
                "copy-assign from bare UninitializedTag plan should mark uninitialized");
        Sm3dlPicaVulkanDrawPlan bareMoveAssigned;
        bareMoveAssigned = std::move(bareMoved);
        Require(bareMoveAssigned.HasUninitializedLightBinding(),
                "move-assign from bare UninitializedTag plan should mark uninitialized");

        Sm3dlPicaDeferredPlanBuilder deferredBuilder(cache);
        deferredBuilder.Configure(true, false);
        std::vector<Sm3dlPicaDrawSubmission> subs;
        subs.push_back(MakeSubmission(3200U, 2U, 0x1F000000U, false));
        auto batch = BeginOwned(deferredBuilder, std::move(subs));
        Sm3dlPicaVulkanDrawPlan placeholder =
            deferredBuilder.MakeDeferredPlan(batch, 0U);
        Require(placeholder.Deferred != nullptr &&
                    placeholder.HasUninitializedLightBinding(),
                "deferred placeholder should keep uninitialized light flag");
        Sm3dlPicaVulkanDrawPlan placeholderCopy(placeholder);
        Require(placeholderCopy.Deferred != nullptr &&
                    placeholderCopy.HasUninitializedLightBinding() &&
                    placeholderCopy.SubmissionId == 3200U,
                "copy of deferred placeholder should preserve header and deferred slot");
        Sm3dlPicaVulkanDrawPlan placeholderMoved(std::move(placeholderCopy));
        Require(placeholderMoved.Deferred != nullptr &&
                    placeholderMoved.HasUninitializedLightBinding() &&
                    placeholderMoved.SubmissionId == 3200U,
                "move of deferred placeholder should preserve header and deferred slot");
        deferredBuilder.Publish(batch);
        const bool resolved =
            ResolveSm3dlPicaDeferredDrawPlan(placeholderMoved, &error);
        Require(resolved, error);
        Require(placeholderMoved.Deferred == nullptr &&
                    !placeholderMoved.HasUninitializedLightBinding() &&
                    placeholderMoved.HasKnownDefaultLightBinding(),
                "resolved default-light placeholder should become known-default");
    }
}

void TestSmallVectorSpillAndFreshPlanAllocations() {
    Sm3dlPicaVulkanShaderSourceCache cache;
    Sm3dlPicaDeferredPlanBuilder builder(cache);
    std::string error;

    // Warm shader cache, then build into a brand-new plan: neither
    // VertexBindings nor Textures should allocate on the heap for <=2 entries.
    for (bool textured : {false, true}) {
        const auto source = MakeSubmission(4100U, 1U, 0x1F000000U, textured);
        auto warm = source;
        Sm3dlPicaVulkanDrawPlan warmPlan;
        Require(builder.Build(warm, warmPlan, &error), error);

        auto sub = source;
        Sm3dlPicaVulkanDrawPlan freshPlan;
        const uint64_t before = gAllocations.load();
        Require(builder.Build(sub, freshPlan, &error), error);
        const uint64_t spent = gAllocations.load() - before;
        Require(spent == 0U,
                "warm fresh plan build should not heap-allocate bindings or textures");
    }

    // Spill VertexBindings and Textures past inline capacity (2), verify copy,
    // move, resize(), and ReleasePayloads() shrink_to_fit() back to inline.
    Sm3dlPicaVulkanDrawPlan plan;
    for (uint8_t i = 0; i < 4U; ++i) {
        Sm3dlPicaVulkanVertexBinding vb;
        vb.Binding = i;
        vb.ByteStride = static_cast<uint16_t>(16U + i * 4U);
        vb.Bytes = {i, static_cast<uint8_t>(i + 1U)};
        plan.VertexBindings.push_back(std::move(vb));
    }
    for (uint8_t i = 0; i < 3U; ++i) {
        Sm3dlPicaVulkanTextureBinding tb;
        tb.Slot = i;
        tb.State.Enabled = true;
        tb.State.Width = static_cast<uint16_t>(8U << i);
        tb.NativeBytes = {i, static_cast<uint8_t>(i + 10U)};
        plan.Textures.push_back(std::move(tb));
    }
    Require(plan.VertexBindings.size() == 4U && plan.VertexBindings.capacity() >= 4U &&
                plan.Textures.size() == 3U && plan.Textures.capacity() >= 3U,
            "SmallVector failed to spill beyond inline capacity");

    Sm3dlPicaVulkanDrawPlan copied = plan;
    Require(copied.VertexBindings.size() == 4U && copied.VertexBindings[3].Binding == 3U &&
                copied.VertexBindings[3].Bytes[1] == 4U &&
                copied.Textures.size() == 3U && copied.Textures[2].Slot == 2U &&
                copied.Textures[2].State.Width == 32U,
            "SmallVector spill copy corrupted elements");

    Sm3dlPicaVulkanDrawPlan moved = std::move(copied);
    Require(moved.VertexBindings.size() == 4U && moved.VertexBindings[2].Binding == 2U &&
                moved.Textures.size() == 3U && moved.Textures[1].Slot == 1U,
            "SmallVector spill move corrupted elements");

    moved.VertexBindings.resize(2U);
    Require(moved.VertexBindings.size() == 2U && moved.VertexBindings[1].Binding == 1U,
            "SmallVector shrink resize failed");
    moved.VertexBindings.resize(5U);
    Require(moved.VertexBindings.size() == 5U && moved.VertexBindings[4].Binding == 0U,
            "SmallVector grow resize failed");

    moved.ReleasePayloads();
    Require(moved.VertexBindings.empty() && moved.VertexBindings.capacity() == 2U &&
                moved.Textures.empty() && moved.Textures.capacity() == 2U,
            "ReleasePayloads should shrink spilled SmallVectors back to inline storage");
}

void TestPredecodeBurstAndIncrementalPromptness() {
    auto& cache = Fast::Sm3dl::SharedPicaPredecodeCache();
    const auto makeTexturedSub = [](uint64_t id, uint64_t textureHash, uint8_t fillByte) {
        auto sub = MakeSubmission(id, static_cast<uint32_t>(id % 5U), 0x1F000000U, false);
        sub.State.Textures[0].Enabled = true;
        sub.State.Textures[0].Width = 16U;
        sub.State.Textures[0].Height = 16U;
        sub.State.Textures[0].Format = 0U; // RGBA8
        sub.State.Textures[0].Type = 0U;
        sub.State.Textures[0].MaxMipLevel = 0U;
        sub.State.Textures[0].PhysicalAddress =
            0x18100000U + static_cast<uint32_t>((id & 0xFFU) * 0x400U);
        auto bytes = std::make_shared<std::vector<uint8_t>>(1024U, fillByte);
        Sm3dlPicaResourceSnapshot texture(
            Sm3dlPicaResourceKind::Texture, 0U,
            sub.State.Textures[0].PhysicalAddress, bytes, textureHash, textureHash);
        sub.Resources.push_back(std::move(texture));
        return sub;
    };

    // 1. 48-texture scene burst with incremental predecode enabled: every unique
    // non-copy texture must be predecoded promptly into SharedPicaPredecodeCache.
    {
        constexpr size_t kBurst = 48U;
        constexpr uint64_t kHashBase = 0x9100000000000000ULL;
        Sm3dlPicaVulkanShaderSourceCache shaderCache;
        Sm3dlPicaDeferredPlanBuilder builder(shaderCache);
        builder.SetPredecodeTextures(true);
        builder.Configure(true, true);

        const size_t beforeEntries = cache.Snapshot().Entries;
        std::vector<Sm3dlPicaDrawSubmission> subs;
        subs.reserve(kBurst);
        for (size_t i = 0; i < kBurst; ++i) {
            subs.push_back(makeTexturedSub(5000U + i, kHashBase + i,
                                           static_cast<uint8_t>(0x20U + i)));
        }
        auto batch = builder.BeginBatch(subs);
        Sm3dlPicaVisualFrameAccumulator acc;
        for (size_t i = 0; i < kBurst; ++i) {
            acc.Append(builder.MakeDeferredPlan(batch, i));
        }
        builder.Publish(std::move(batch));

        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (cache.Snapshot().Entries < beforeEntries + kBurst &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        Require(cache.Snapshot().Entries >= beforeEntries + kBurst,
                "incremental predecode worker did not decode all 48 burst textures");

        for (size_t i = 0; i < kBurst; ++i) {
            const Fast::Sm3dl::PicaPredecodeKey key{
                kHashBase + i, 16U, 16U, 0U, 1U};
            auto decoded = cache.Take(key);
            Require(decoded != nullptr && decoded->Mips.size() == 1U &&
                        decoded->Mips[0].size() == 1024U,
                    "missing or invalid predecoded texture in 48-texture burst");
        }

        Sm3dlPicaDisplayTransferSubmission top{};
        top.CompletionId = 5001U;
        top.AfterDrawSubmissionId = 5000U + kBurst;
        top.InputPhysicalAddress = 0x1F000000U;
        top.OutputPhysicalAddress = 0x1E000000U;
        auto frames = acc.FinishFrames(top, {});
        Require(frames.size() == 1U, "expected one frame for predecode burst");
        std::string error;
        Require(ResolveSm3dlPicaDeferredVisualFrame(frames[0], &error), error);
        Require(frames[0].Draws.size() == kBurst, "burst frame draw count mismatch");
        builder.StopWorker();
    }

    // 2. Immediate resolution after WorkerCompleted must not drop predecode jobs
    // even when placeholders release their batch references immediately.
    {
        constexpr size_t kDraws = 16U;
        constexpr uint64_t kHashBase = 0x9200000000000000ULL;
        Sm3dlPicaVulkanShaderSourceCache shaderCache;
        Sm3dlPicaDeferredPlanBuilder builder(shaderCache);
        builder.SetPredecodeTextures(true);
        builder.Configure(true, true);

        const size_t beforeEntries = cache.Snapshot().Entries;
        std::vector<Sm3dlPicaDrawSubmission> subs;
        subs.reserve(kDraws);
        for (size_t i = 0; i < kDraws; ++i) {
            subs.push_back(makeTexturedSub(5200U + i, kHashBase + i,
                                           static_cast<uint8_t>(0x60U + i)));
        }
        auto batch = builder.BeginBatch(subs);
        Sm3dlPicaVisualFrameAccumulator acc;
        for (size_t i = 0; i < kDraws; ++i) {
            acc.Append(builder.MakeDeferredPlan(batch, i));
        }
        builder.Publish(std::move(batch));

        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (builder.Stats().WorkerBuilds < kDraws &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        Sm3dlPicaDisplayTransferSubmission top{};
        top.CompletionId = 5201U;
        top.AfterDrawSubmissionId = 5200U + kDraws;
        top.InputPhysicalAddress = 0x1F000000U;
        top.OutputPhysicalAddress = 0x1E000000U;
        auto frames = acc.FinishFrames(top, {});
        std::string error;
        Require(ResolveSm3dlPicaDeferredVisualFrame(frames[0], &error), error);
        frames.clear();

        while (cache.Snapshot().Entries < beforeEntries + kDraws &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        Require(cache.Snapshot().Entries >= beforeEntries + kDraws,
                "completed batch dropped predecode jobs after immediate resolution");
        for (size_t i = 0; i < kDraws; ++i) {
            const Fast::Sm3dl::PicaPredecodeKey key{
                kHashBase + i, 16U, 16U, 0U, 1U};
            Require(cache.Take(key) != nullptr,
                    "completed batch texture missing from predecode cache");
        }
        builder.StopWorker();
    }

    // 3. With predecode disabled, worker builds plans without predecoding textures.
    {
        constexpr size_t kDraws = 8U;
        constexpr uint64_t kHashBase = 0x9300000000000000ULL;
        Sm3dlPicaVulkanShaderSourceCache shaderCache;
        Sm3dlPicaDeferredPlanBuilder builder(shaderCache);
        builder.SetPredecodeTextures(false);
        builder.Configure(true, true);

        std::vector<Sm3dlPicaDrawSubmission> subs;
        for (size_t i = 0; i < kDraws; ++i) {
            subs.push_back(makeTexturedSub(5400U + i, kHashBase + i,
                                           static_cast<uint8_t>(0x80U + i)));
        }
        auto batch = builder.BeginBatch(subs);
        std::vector<Sm3dlPicaVulkanDrawPlan> plans;
        for (size_t i = 0; i < kDraws; ++i) {
            plans.push_back(builder.MakeDeferredPlan(batch, i));
        }
        builder.Publish(std::move(batch));
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (builder.Stats().WorkerBuilds < kDraws &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        builder.StopWorker();
        for (size_t i = 0; i < kDraws; ++i) {
            const Fast::Sm3dl::PicaPredecodeKey key{
                kHashBase + i, 16U, 16U, 0U, 1U};
            Require(cache.Take(key) == nullptr,
                    "predecode disabled unexpectedly populated cache");
        }
    }

    // 4. Stopping the worker mid-burst joins cleanly without deadlock and lets
    // remaining placeholders resolve on the consumer thread.
    {
        constexpr size_t kBurst = 64U;
        constexpr uint64_t kHashBase = 0x9400000000000000ULL;
        Sm3dlPicaVulkanShaderSourceCache shaderCache;
        Sm3dlPicaDeferredPlanBuilder builder(shaderCache);
        builder.SetPredecodeTextures(true);
        builder.Configure(true, true);

        std::vector<Sm3dlPicaDrawSubmission> subs;
        subs.reserve(kBurst);
        for (size_t i = 0; i < kBurst; ++i) {
            subs.push_back(makeTexturedSub(5600U + i, kHashBase + i,
                                           static_cast<uint8_t>(0xA0U + (i & 0x3FU))));
        }
        auto batch = builder.BeginBatch(subs);
        std::vector<Sm3dlPicaVulkanDrawPlan> plans;
        plans.reserve(kBurst);
        for (size_t i = 0; i < kBurst; ++i) {
            plans.push_back(builder.MakeDeferredPlan(batch, i));
        }
        builder.Publish(std::move(batch));
        builder.StopWorker();
        std::string error;
        for (auto& plan : plans) {
            Require(ResolveSm3dlPicaDeferredDrawPlan(plan, &error), error);
            Require(plan.Deferred == nullptr && plan.Textures.size() == 1U,
                    "mid-burst stopped plan failed consumer resolution");
        }
        for (size_t i = 0; i < kBurst; ++i) {
            const Fast::Sm3dl::PicaPredecodeKey key{
                kHashBase + i, 16U, 16U, 0U, 1U};
            (void)cache.Take(key);
            cache.Forget(key);
        }
    }

    // 5. Consumer-built deferred draws (when the render thread resolves Pending
    // slots before the plan worker builds them, e.g. cold 3D first frame) must
    // enqueue textures to the builder's PredecodeRunner so native textures
    // decode concurrently off the render thread with zero predecode_miss.
    {
        constexpr size_t kDraws = 16U;
        constexpr uint64_t kHashBase = 0x9500000000000000ULL;
        Sm3dlPicaVulkanShaderSourceCache shaderCache;
        Sm3dlPicaDeferredPlanBuilder builder(shaderCache);
        builder.SetPredecodeTextures(true);
        // Deferred enabled, plan worker disabled: every slot builds on consumer Resolve().
        builder.Configure(true, false);

        const size_t beforeEntries = cache.Snapshot().Entries;
        std::vector<Sm3dlPicaDrawSubmission> subs;
        subs.reserve(kDraws);
        for (size_t i = 0; i < kDraws; ++i) {
            subs.push_back(makeTexturedSub(5800U + i, kHashBase + i,
                                           static_cast<uint8_t>(0x30U + i)));
        }
        auto batch = builder.BeginBatch(subs);
        Sm3dlPicaVisualFrameAccumulator acc;
        for (size_t i = 0; i < kDraws; ++i) {
            acc.Append(builder.MakeDeferredPlan(batch, i));
        }
        builder.Publish(std::move(batch));

        Sm3dlPicaDisplayTransferSubmission top{};
        top.CompletionId = 5801U;
        top.AfterDrawSubmissionId = 5800U + kDraws;
        top.InputPhysicalAddress = 0x1F000000U;
        top.OutputPhysicalAddress = 0x1E000000U;
        auto frames = acc.FinishFrames(top, {});
        Require(frames.size() == 1U, "consumer predecode expected one frame");
        std::string error;
        Require(ResolveSm3dlPicaDeferredVisualFrame(frames[0], &error), error);
        Require(builder.Stats().ConsumerBuilds == kDraws &&
                    builder.Stats().WorkerBuilds == 0U,
                "consumer predecode test expected all draws built on consumer");

        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (cache.Snapshot().Entries < beforeEntries + kDraws &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        Require(cache.Snapshot().Entries >= beforeEntries + kDraws,
                "consumer Resolve() did not populate SharedPicaPredecodeCache via PredecodeRunner");
        for (size_t i = 0; i < kDraws; ++i) {
            const Fast::Sm3dl::PicaPredecodeKey key{
                kHashBase + i, 16U, 16U, 0U, 1U};
            Require(cache.Take(key) != nullptr,
                    "consumer-resolved texture missing from SharedPicaPredecodeCache");
        }
        builder.StopWorker();
    }

    // 6. Hardware ETC2 predecode bypass: when HardwareEtc2PredecodeBypassActive()
    // is enabled, pure ETC1 (12U) and fully-opaque ETC1A4 (13U) textures with
    // multiple-of-8 mip dimensions are skipped by PredecodeRunner, while
    // translucent ETC1A4, ETC1 with a 4x4 mip level, and RGBA8 textures are still
    // predecoded promptly.
    {
        const auto makeFmtSub = [](uint64_t id, uint64_t textureHash, uint8_t format,
                                   uint16_t width, uint16_t height, uint8_t maxMip,
                                   std::vector<uint8_t> raw) {
            auto sub = MakeSubmission(id, static_cast<uint32_t>(id % 5U), 0x1F000000U, false);
            sub.State.Textures[0].Enabled = true;
            sub.State.Textures[0].Width = width;
            sub.State.Textures[0].Height = height;
            sub.State.Textures[0].Format = format;
            sub.State.Textures[0].Type = 0U;
            sub.State.Textures[0].MaxMipLevel = maxMip;
            sub.State.Textures[0].PhysicalAddress =
                0x18200000U + static_cast<uint32_t>((id & 0xFFU) * 0x400U);
            auto bytes = std::make_shared<std::vector<uint8_t>>(std::move(raw));
            Sm3dlPicaResourceSnapshot texture(
                Sm3dlPicaResourceKind::Texture, 0U,
                sub.State.Textures[0].PhysicalAddress, bytes, textureHash, textureHash);
            sub.Resources.push_back(std::move(texture));
            return sub;
        };

        // 16x16 ETC1 = 16 blocks * 8 bytes = 128 bytes (all-zero individual blocks: valid ETC2).
        std::vector<uint8_t> etc1Valid(128U, 0x00U);
        // 16x16 opaque ETC1A4 = 16 blocks * 16 bytes (8 alpha 0xFF + 8 color 0x00).
        std::vector<uint8_t> etc1a4Opaque(256U, 0x00U);
        for (size_t b = 0U; b < 16U; ++b) {
            for (size_t i = 0U; i < 8U; ++i) {
                etc1a4Opaque[b * 16U + i] = 0xFFU;
            }
        }
        // 16x16 translucent ETC1A4 (alpha byte 0 = 0x88 -> hardware RGB_ETC2 refuses -> must predecode).
        std::vector<uint8_t> etc1a4Alpha = etc1a4Opaque;
        etc1a4Alpha[0] = 0x88U;
        // 16x16 ETC1 with an undefined differential overflow block (base=0, delta=-4 ->
        // hardware RGB_ETC2 refuses -> must predecode).
        std::vector<uint8_t> etc1DiffOverflow = etc1Valid;
        etc1DiffOverflow[4] = 0x02U;
        etc1DiffOverflow[7] = 0x04U;
        // 8x8 ETC1 with 2 mip levels (8x8 + 4x4 -> 4x4 mip is not mult of 8).
        std::vector<uint8_t> etc1SmallMip(32U + 8U, 0x00U);
        // 16x16 RGBA8 = 1024 bytes -> must predecode.
        std::vector<uint8_t> rgba8Raw(1024U, 0x42U);

        Require(Fast::Sm3dl::CanPredecodeSkipForHardwareEtc2(12U, 16U, 16U, 1U, etc1Valid) &&
                    Fast::Sm3dl::CanPredecodeSkipForHardwareEtc2(13U, 16U, 16U, 1U, etc1a4Opaque) &&
                    !Fast::Sm3dl::CanPredecodeSkipForHardwareEtc2(13U, 16U, 16U, 1U, etc1a4Alpha) &&
                    !Fast::Sm3dl::CanPredecodeSkipForHardwareEtc2(12U, 16U, 16U, 1U, etc1DiffOverflow) &&
                    !Fast::Sm3dl::CanPredecodeSkipForHardwareEtc2(12U, 8U, 8U, 2U, etc1SmallMip) &&
                    !Fast::Sm3dl::CanPredecodeSkipForHardwareEtc2(0U, 16U, 16U, 1U, rgba8Raw),
                "CanPredecodeSkipForHardwareEtc2 classification mismatch");

        Fast::Deko3d::SetHardwareEtc2PredecodeBypassActive(true);
        constexpr uint64_t kEtcHashBase = 0x9600000000000000ULL;
        Sm3dlPicaVulkanShaderSourceCache shaderCache;
        Sm3dlPicaDeferredPlanBuilder builder(shaderCache);
        builder.SetPredecodeTextures(true);
        builder.Configure(true, true);

        const size_t beforeEntries = cache.Snapshot().Entries;
        std::vector<Sm3dlPicaDrawSubmission> subs;
        subs.push_back(makeFmtSub(5900U, kEtcHashBase + 0U, 12U, 16U, 16U, 0U, etc1Valid));
        subs.push_back(makeFmtSub(5901U, kEtcHashBase + 1U, 13U, 16U, 16U, 0U, etc1a4Opaque));
        subs.push_back(makeFmtSub(5902U, kEtcHashBase + 2U, 13U, 16U, 16U, 0U, etc1a4Alpha));
        subs.push_back(makeFmtSub(5903U, kEtcHashBase + 3U, 12U, 16U, 16U, 0U, etc1DiffOverflow));
        subs.push_back(makeFmtSub(5904U, kEtcHashBase + 4U, 0U, 16U, 16U, 0U, rgba8Raw));

        const size_t subCount = subs.size();
        auto batch = builder.BeginBatch(subs);
        std::vector<Sm3dlPicaVulkanDrawPlan> plans;
        plans.reserve(subCount);
        for (size_t i = 0; i < subCount; ++i) {
            plans.push_back(builder.MakeDeferredPlan(batch, i));
        }
        builder.Publish(std::move(batch));

        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (cache.Snapshot().Entries < beforeEntries + 5U &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        builder.StopWorker();
        Fast::Deko3d::SetHardwareEtc2PredecodeBypassActive(false);

        const Fast::Sm3dl::PicaPredecodeKey kEtc1Key{kEtcHashBase + 0U, 16U, 16U, 12U, 1U};
        const Fast::Sm3dl::PicaPredecodeKey kOpaqueA4Key{kEtcHashBase + 1U, 16U, 16U, 13U, 1U};
        const Fast::Sm3dl::PicaPredecodeKey kAlphaA4Key{kEtcHashBase + 2U, 16U, 16U, 13U, 1U};
        const Fast::Sm3dl::PicaPredecodeKey kDiffOverflowKey{kEtcHashBase + 3U, 16U, 16U, 12U, 1U};
        const Fast::Sm3dl::PicaPredecodeKey kRgbaKey{kEtcHashBase + 4U, 16U, 16U, 0U, 1U};

        std::vector<uint8_t> expectedEtc1Blocks;
        std::vector<uint8_t> expectedOpaqueA4Blocks;
        Require(Fast::Sm3dl::TranscodePicaEtc1ToEtc2(etc1Valid, 16U, 16U, false, expectedEtc1Blocks) &&
                    Fast::Sm3dl::TranscodePicaEtc1ToEtc2(etc1a4Opaque, 16U, 16U, true, expectedOpaqueA4Blocks),
                "reference ETC2 transcode must succeed");

        const auto preEtc1 = cache.Take(kEtc1Key);
        Require(preEtc1 != nullptr && preEtc1->IsEtc2 && !preEtc1->Etc2Refused &&
                    preEtc1->OpaqueAlphaKnown && preEtc1->OpaqueAlpha &&
                    preEtc1->Mips.size() == 1U && preEtc1->Mips[0] == expectedEtc1Blocks,
                "valid ETC1 texture should be pre-transcoded to exact ETC2 blocks off render thread");
        const auto preOpaqueA4 = cache.Take(kOpaqueA4Key);
        Require(preOpaqueA4 != nullptr && preOpaqueA4->IsEtc2 && !preOpaqueA4->Etc2Refused &&
                    preOpaqueA4->OpaqueAlphaKnown && preOpaqueA4->OpaqueAlpha &&
                    preOpaqueA4->Mips.size() == 1U && preOpaqueA4->Mips[0] == expectedOpaqueA4Blocks,
                "opaque ETC1A4 texture should be pre-transcoded to exact ETC2 blocks off render thread");
        const auto preAlphaA4 = cache.Take(kAlphaA4Key);
        Require(preAlphaA4 != nullptr && !preAlphaA4->IsEtc2 && preAlphaA4->Etc2Refused &&
                    preAlphaA4->OpaqueAlphaKnown && !preAlphaA4->OpaqueAlpha,
                "translucent ETC1A4 texture must fall back to RGBA8 predecode with Etc2Refused=true");
        const auto preDiffOverflow = cache.Take(kDiffOverflowKey);
        Require(preDiffOverflow != nullptr && !preDiffOverflow->IsEtc2 && preDiffOverflow->Etc2Refused &&
                    preDiffOverflow->OpaqueAlphaKnown && preDiffOverflow->OpaqueAlpha,
                "ETC1 texture with differential overflow must fall back to RGBA8 with Etc2Refused=true");
        const auto preRgba = cache.Take(kRgbaKey);
        Require(preRgba != nullptr && !preRgba->IsEtc2 && !preRgba->Etc2Refused,
                "RGBA8 texture must still be predecoded as RGBA8");
    }

    // 7. L1 predecode-seen table invalidation: Forget() bumps SeenGeneration() so
    //    forgotten keys are re-predecoded on the same builder, and toggling
    //    HardwareEtc2PredecodeBypassActive(true -> false) switches newly claimed
    //    ETC1 textures from ETC2 blocks to RGBA8 predecode.
    {
        const auto makeFmtSub = [](uint64_t id, uint64_t textureHash, uint8_t format,
                                   uint16_t width, uint16_t height, std::vector<uint8_t> raw) {
            auto sub = MakeSubmission(id, static_cast<uint32_t>(id % 5U), 0x1F000000U, false);
            sub.State.Textures[0].Enabled = true;
            sub.State.Textures[0].Width = width;
            sub.State.Textures[0].Height = height;
            sub.State.Textures[0].Format = format;
            sub.State.Textures[0].Type = 0U;
            sub.State.Textures[0].MaxMipLevel = 0U;
            sub.State.Textures[0].PhysicalAddress =
                0x18300000U + static_cast<uint32_t>((id & 0xFFU) * 0x400U);
            auto bytes = std::make_shared<std::vector<uint8_t>>(std::move(raw));
            Sm3dlPicaResourceSnapshot texture(
                Sm3dlPicaResourceKind::Texture, 0U,
                sub.State.Textures[0].PhysicalAddress, bytes, textureHash, textureHash);
            sub.Resources.push_back(std::move(texture));
            return sub;
        };

        std::vector<uint8_t> etc1Valid(128U, 0x00U);
        std::vector<uint8_t> rgba8Raw(1024U, 0x55U);
        constexpr uint64_t kL1HashBase = 0x9700000000000000ULL;
        const Fast::Sm3dl::PicaPredecodeKey kL1Etc1Key{kL1HashBase + 0U, 16U, 16U, 12U, 1U};
        const Fast::Sm3dl::PicaPredecodeKey kL1RgbaKey{kL1HashBase + 1U, 16U, 16U, 0U, 1U};

        Fast::Deko3d::SetHardwareEtc2PredecodeBypassActive(true);
        Sm3dlPicaVulkanShaderSourceCache shaderCache;
        Sm3dlPicaDeferredPlanBuilder builder(shaderCache);
        builder.SetPredecodeTextures(true);
        builder.Configure(true, true);

        auto submitAndWaitCount = [&](std::vector<Sm3dlPicaDrawSubmission> subs,
                                      size_t expectedNewEntries) {
            const size_t beforeEntries = cache.Snapshot().Entries;
            const size_t n = subs.size();
            auto batch = builder.BeginBatch(subs);
            std::vector<Sm3dlPicaVulkanDrawPlan> plans;
            plans.reserve(n);
            for (size_t i = 0U; i < n; ++i) {
                plans.push_back(builder.MakeDeferredPlan(batch, i));
            }
            builder.Publish(std::move(batch));
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (cache.Snapshot().Entries < beforeEntries + expectedNewEntries &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        };

        // Pass 1 (hardware ETC2 mode ON): RGBA8 predecodes as RGBA8, ETC1 pre-transcodes as ETC2.
        std::vector<Sm3dlPicaDrawSubmission> subs1;
        subs1.push_back(makeFmtSub(6000U, kL1HashBase + 0U, 12U, 16U, 16U, etc1Valid));
        subs1.push_back(makeFmtSub(6001U, kL1HashBase + 1U, 0U, 16U, 16U, rgba8Raw));
        submitAndWaitCount(std::move(subs1), 2U);
        const auto pass1Rgba = cache.Take(kL1RgbaKey);
        const auto pass1Etc1 = cache.Take(kL1Etc1Key);
        Require(pass1Rgba != nullptr && !pass1Rgba->IsEtc2,
                "L1 pass 1 should predecode RGBA8 texture");
        Require(pass1Etc1 != nullptr && pass1Etc1->IsEtc2 && pass1Etc1->OpaqueAlpha,
                "L1 pass 1 should pre-transcode valid ETC1 as ETC2 while hardware ETC2 mode is active");

        // Negative test 1: Forget() bumps SeenGeneration() and invalidates L1 so the
        // same builder re-predecodes kL1RgbaKey on the very next batch.
        const uint64_t genBeforeForget = cache.SeenGeneration();
        cache.Forget(kL1RgbaKey);
        Require(cache.SeenGeneration() != genBeforeForget,
                "SharedPicaPredecodeCache::Forget must increment SeenGeneration");
        std::vector<Sm3dlPicaDrawSubmission> subs2;
        subs2.push_back(makeFmtSub(6002U, kL1HashBase + 1U, 0U, 16U, 16U, rgba8Raw));
        submitAndWaitCount(std::move(subs2), 1U);
        Require(cache.Take(kL1RgbaKey) != nullptr,
                "Forgotten RGBA8 key must invalidate L1 seen table and re-predecode");

        // Negative test 2: disabling hardware ETC2 mode + forgetting ETC1 key invalidates
        // L1 epoch so the ETC1 texture now predecodes as RGBA8 instead of ETC2.
        Fast::Deko3d::SetHardwareEtc2PredecodeBypassActive(false);
        cache.Forget(kL1Etc1Key);
        std::vector<Sm3dlPicaDrawSubmission> subs3;
        subs3.push_back(makeFmtSub(6003U, kL1HashBase + 0U, 12U, 16U, 16U, etc1Valid));
        submitAndWaitCount(std::move(subs3), 1U);
        const auto pass3Etc1 = cache.Take(kL1Etc1Key);
        Require(pass3Etc1 != nullptr && !pass3Etc1->IsEtc2,
                "disabling hardware ETC2 mode must predecode ETC1 texture as RGBA8");

        builder.StopWorker();
    }
}

void TestMultiBatchLeadingSwapAndHudLinearPreservation() {
    Sm3dlPicaVulkanShaderSourceCache shaderCache;
    Sm3dlPicaDeferredPlanBuilder builder(shaderCache);
    builder.Configure(true, true);

    constexpr size_t kLeadDraws = 12U;
    constexpr size_t kTailDraws = 3U;
    std::vector<Sm3dlPicaDrawSubmission> leadSubs;
    leadSubs.reserve(kLeadDraws);
    for (size_t i = 0; i < kLeadDraws; ++i) {
        leadSubs.push_back(MakeSubmission(6000U + i, static_cast<uint32_t>(i + 1U),
                                          0x1F000000U, false));
    }
    std::vector<Sm3dlPicaDrawSubmission> tailSubs;
    tailSubs.reserve(kTailDraws);
    for (size_t i = 0; i < kTailDraws; ++i) {
        tailSubs.push_back(MakeSubmission(6100U + i, static_cast<uint32_t>(100U + i),
                                          0x1F000000U, false));
    }

    auto leadBatch = builder.BeginBatch(leadSubs);
    auto tailBatch = builder.BeginBatch(tailSubs);
    Sm3dlPicaVisualFrameAccumulator acc;
    for (size_t i = 0; i < kLeadDraws; ++i) {
        auto plan = builder.MakeDeferredPlan(leadBatch, i);
        if (i == 3U) {
            plan.HudViewportLinear.Active = true;
            plan.HudViewportLinear.MaxScale = 1.75F;
            plan.HudViewportLinear.RefHalfWidth = 120.0F;
        }
        acc.Append(std::move(plan));
    }
    for (size_t i = 0; i < kTailDraws; ++i) {
        auto plan = builder.MakeDeferredPlan(tailBatch, i);
        if (i == 1U) {
            plan.HudViewportLinear.Active = true;
            plan.HudViewportLinear.MaxScale = 2.0F;
        }
        acc.Append(std::move(plan));
    }
    builder.Publish(std::move(leadBatch));
    builder.Publish(std::move(tailBatch));

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (builder.Stats().WorkerBuilds < kLeadDraws + kTailDraws &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    Sm3dlPicaDisplayTransferSubmission top{};
    top.CompletionId = 6200U;
    top.AfterDrawSubmissionId = 6100U + kTailDraws;
    top.InputPhysicalAddress = 0x1F000000U;
    top.OutputPhysicalAddress = 0x1E000000U;
    auto frames = acc.FinishFrames(top, {});
    Require(frames.size() == 1U, "expected one multi-batch frame");
    std::string error;
    Require(ResolveSm3dlPicaDeferredVisualFrame(frames[0], &error), error);
    Require(frames[0].Draws.size() == kLeadDraws + kTailDraws, "multi-batch draw count");
    Require(frames[0].StrictDrawIdentities.size() == kLeadDraws + kTailDraws,
            "multi-batch strict identities count");
    for (size_t i = 0; i < frames[0].Draws.size(); ++i) {
        const auto& d = frames[0].Draws[i];
        Require(d.Deferred == nullptr, "multi-batch draw still deferred");
        Require(frames[0].StrictDrawIdentities[i] == ComputeSm3dlPicaVisualDrawIdentity(d),
                "multi-batch strict identity mismatch");
    }
    Require(frames[0].Draws[3].HudViewportLinear.Active &&
                frames[0].Draws[3].HudViewportLinear.MaxScale == 1.75F &&
                frames[0].Draws[3].HudViewportLinear.RefHalfWidth == 120.0F,
            "leading-batch swap lost HudViewportLinear");
    Require(!frames[0].Draws[0].HudViewportLinear.Active,
            "leading-batch swap leaked HudViewportLinear");
    Require(frames[0].Draws[kLeadDraws + 1U].HudViewportLinear.Active &&
                frames[0].Draws[kLeadDraws + 1U].HudViewportLinear.MaxScale == 2.0F,
            "tail-batch resolve lost HudViewportLinear");
    builder.StopWorker();
}

void TestSkipStrictIdentitiesAndBoundedVertexFloatCopy() {
    // 1. SetComputeStrictIdentities(false) skips StrictIdentities allocation
    //    and hashing across both worker-built leading-batch swap and
    //    consumer-built resolution, and cleanly restores when re-enabled.
    for (const bool useWorker : {true, false}) {
        Sm3dlPicaVulkanShaderSourceCache shaderCache;
        Sm3dlPicaDeferredPlanBuilder builder(shaderCache);
        builder.SetComputeStrictIdentities(false);
        Require(!builder.ComputeStrictIdentities(),
                "SetComputeStrictIdentities(false) did not stick");
        builder.Configure(true, useWorker);

        constexpr size_t kDraws = 10U;
        std::vector<Sm3dlPicaDrawSubmission> subs;
        subs.reserve(kDraws);
        for (size_t i = 0U; i < kDraws; ++i) {
            subs.push_back(MakeSubmission(7000U + i, static_cast<uint32_t>(i + 1U),
                                          0x1F000000U, false));
        }
        auto batch = builder.BeginBatch(subs);
        Require(!batch->ComputeStrictIdentities,
                "batch should snapshot ComputeStrictIdentities == false");
        Sm3dlPicaVisualFrameAccumulator acc;
        for (size_t i = 0U; i < kDraws; ++i) {
            acc.Append(builder.MakeDeferredPlan(batch, i));
        }
        builder.Publish(std::move(batch));
        if (useWorker) {
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (builder.Stats().WorkerBuilds < kDraws &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        Sm3dlPicaDisplayTransferSubmission top{};
        top.CompletionId = 7100U;
        top.AfterDrawSubmissionId = 7000U + kDraws;
        top.InputPhysicalAddress = 0x1F000000U;
        top.OutputPhysicalAddress = 0x1E000000U;
        auto frames = acc.FinishFrames(top, {});
        Require(frames.size() == 1U, "skip-identities test expected one frame");
        std::string error;
        Require(ResolveSm3dlPicaDeferredVisualFrame(frames[0], &error), error);
        Require(frames[0].Draws.size() == kDraws &&
                    frames[0].StrictDrawIdentities.empty(),
                "SetComputeStrictIdentities(false) must leave StrictDrawIdentities empty");
        for (size_t i = 0U; i < kDraws; ++i) {
            Require(frames[0].Draws[i].Deferred == nullptr,
                    "resolved draw still deferred when StrictIdentities skipped");
        }

        // Mixed frame right after toggling SetComputeStrictIdentities(true)
        // must safely compute identities for both old and new batches without OOB.
        std::vector<Sm3dlPicaDrawSubmission> oldSubs;
        oldSubs.push_back(MakeSubmission(7200U, 1U, 0x1F000000U, false));
        auto oldBatch = builder.BeginBatch(oldSubs);
        builder.SetComputeStrictIdentities(true);
        std::vector<Sm3dlPicaDrawSubmission> newSubs;
        newSubs.push_back(MakeSubmission(7201U, 2U, 0x1F000000U, false));
        auto newBatch = builder.BeginBatch(newSubs);
        Sm3dlPicaVisualFrame mixedFrame;
        mixedFrame.Draws.push_back(builder.MakeDeferredPlan(oldBatch, 0U));
        mixedFrame.Draws.push_back(builder.MakeDeferredPlan(newBatch, 0U));
        builder.Publish(std::move(oldBatch));
        builder.Publish(std::move(newBatch));
        if (useWorker) {
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (builder.Stats().WorkerBuilds < kDraws + 2U &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        Require(ResolveSm3dlPicaDeferredVisualFrame(mixedFrame, &error), error);
        Require(mixedFrame.StrictDrawIdentities.size() == 2U &&
                    mixedFrame.StrictDrawIdentities[0] ==
                        ComputeSm3dlPicaVisualDrawIdentity(mixedFrame.Draws[0]) &&
                    mixedFrame.StrictDrawIdentities[1] ==
                        ComputeSm3dlPicaVisualDrawIdentity(mixedFrame.Draws[1]),
                "mixed toggle frame must populate exact StrictDrawIdentities");
        builder.StopWorker();
    }

    // 2. PopulateSm3dlPicaVertexUniformState active float-uniform page bound:
    //    only copies pages overlapping [80 .. usedUniformBytes), while
    //    preserving untouched high bits in nonZeroFloatPageMask so a later
    //    full-range draw clears stale high pages on recycled plans.
    {
        Sm3dlPicaDrawPacket pktFull;
        pktFull.VertexShader.FloatUniforms[0] = {1.0F, 2.0F, 3.0F, 4.0F};   // page 0
        pktFull.VertexShader.FloatUniforms[4] = {5.0F, 6.0F, 7.0F, 8.0F};   // page 1
        pktFull.VertexShader.FloatUniforms[80] = {9.0F, 10.0F, 11.0F, 12.0F}; // page 20

        Sm3dlPicaVertexUniformState ubo{};
        uint32_t mask = 0U;
        // Draw 1: full 24 pages (usedUniformBytes = 0).
        PopulateSm3dlPicaVertexUniformState(pktFull, ubo, 1, &mask, false, 0U);
        const std::array<float, 4> zeroRow{0.0F, 0.0F, 0.0F, 0.0F};
        Require(ubo.Floats[0][0] == 1.0F && ubo.Floats[4][0] == 5.0F &&
                    ubo.Floats[80][0] == 9.0F &&
                    mask == ((1U << 0U) | (1U << 1U) | (1U << 20U)),
                "full vertex uniform copy did not populate all non-zero pages");

        // Draw 2: bounded to 144 B (80 B header + 64 B = 1 float page, f[0..3]).
        Sm3dlPicaDrawPacket pktShort;
        pktShort.VertexShader.FloatUniforms[0] = {2.0F, 3.0F, 4.0F, 5.0F}; // page 0
        pktShort.VertexShader.FloatUniforms[4] = {99.0F, 0.0F, 0.0F, 0.0F}; // page 1 (beyond 144 B)
        PopulateSm3dlPicaVertexUniformState(pktShort, ubo, 1, &mask, true, 144U);
        Require(ubo.Floats[0][0] == 2.0F &&
                    ubo.Floats[4][0] == 5.0F &&
                    ubo.Floats[80][0] == 9.0F &&
                    (mask & (1U << 20U)) != 0U &&
                    (mask & (1U << 1U)) != 0U,
                "144 B bound must update page 0 only and preserve high dirty mask bits");

        // Draw 2b: bounded to 80 B (header only -> 0 float pages copied).
        Sm3dlPicaDrawPacket pktZeroFloats;
        PopulateSm3dlPicaVertexUniformState(pktZeroFloats, ubo, 0, &mask, true, 80U);
        Require(ubo.FlipViewport == 0 && ubo.Floats[0][0] == 2.0F &&
                    (mask & (1U << 0U)) != 0U,
                "80 B bound must copy 0 float pages and preserve all dirty mask bits");

        // Draw 3: back to full 24 pages with page 20 now zero -> MUST clear stale {9,10,11,12}!
        Sm3dlPicaDrawPacket pktClearedHigh;
        pktClearedHigh.VertexShader.FloatUniforms[0] = {7.0F, 0.0F, 0.0F, 0.0F};
        PopulateSm3dlPicaVertexUniformState(pktClearedHigh, ubo, 1, &mask, true, 1616U);
        Require(ubo.Floats[0][0] == 7.0F &&
                    ubo.Floats[4] == zeroRow &&
                    ubo.Floats[80] == zeroRow &&
                    mask == (1U << 0U),
                "subsequent full copy must zero previously preserved high pages cleanly");
    }
}

void TestWave37PrimaryAlphaCacheClearQuadAndEarlyConstWProbe() {
    // 1. Multi-entry inline PrimaryAlphaCache: alternating 6 distinct bool masks
    //    on one bool-dependent vertex shader must return exact per-mask UniformRow
    //    without thrashing or stale provenance across draws.
    {
        Sm3dlPicaDrawSubmission sub = MakeSubmission(9001U, 0U, 0x18100000U, false);
        sub.State.ShaderInterface.OutputMask = 0x3U;
        sub.State.ShaderInterface.VertexMainOffset = 0U;
        sub.Packet.Registers[0x04FU] = 1U;
        sub.Packet.Registers[0x050U] = 0x03020100U;
        sub.Packet.Registers[0x051U] = 0x0B0A0908U; // o1 = primary color RGBA
        sub.Packet.Registers[0x104U] = 0x00008061U; // Dynamic alpha test (GreaterThan, ref 0x80)
        sub.Packet.Registers[0x2BDU] = 0x3U;
        const uint32_t kIdSwiz = 0xFU | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
        const auto encMov = [](uint32_t dst, uint32_t src) {
            return (0x13U << 26U) | (dst << 21U) | (src << 12U) | 0U;
        };
        const auto encIfu = [](uint32_t bId, uint32_t dest, uint32_t num) {
            return (0x27U << 26U) | (bId << 22U) | (dest << 10U) | num;
        };
        sub.Packet.VertexShader.Swizzles[0] = kIdSwiz;
        sub.Packet.VertexShader.SwizzleWordCount = 1U;
        // o0 = v0; o1 = c4; if (b0) o1 = c5; if (b1) o1 = c6; if (b2) o1 = c7; END
        sub.Packet.VertexShader.Program[0] = encMov(0U, 0U);
        sub.Packet.VertexShader.Program[1] = encMov(1U, 0x20U + 4U);
        sub.Packet.VertexShader.Program[2] = encIfu(0U, 4U, 0U);
        sub.Packet.VertexShader.Program[3] = encMov(1U, 0x20U + 5U);
        sub.Packet.VertexShader.Program[4] = encIfu(1U, 6U, 0U);
        sub.Packet.VertexShader.Program[5] = encMov(1U, 0x20U + 6U);
        sub.Packet.VertexShader.Program[6] = encIfu(2U, 8U, 0U);
        sub.Packet.VertexShader.Program[7] = encMov(1U, 0x20U + 7U);
        sub.Packet.VertexShader.Program[8] = 0x22U << 26U;
        sub.Packet.VertexShader.ProgramWordCount = 9U;

        Sm3dlPicaVulkanShaderSourceCache cache;
        cache.MinimalPlan = true;
        cache.SkipTemporalProgram = true;
        const std::array<std::pair<uint32_t, uint8_t>, 6> cases{{
            {0x0U, 4U}, {0x1U, 5U}, {0x2U, 6U}, {0x3U, 6U}, {0x4U, 7U}, {0x7U, 7U},
        }};
        std::string err;
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& [bMask, expectedRow] : cases) {
                for (size_t b = 0U; b < 16U; ++b) {
                    sub.Packet.VertexShader.BooleanUniforms[b] = ((bMask >> b) & 1U) != 0U;
                }
                Sm3dlPicaVulkanDrawPlan plan;
                Require(BuildSm3dlPicaVulkanDrawPlan(sub, plan, &err, &cache), err);
                const auto& prov = plan.VertexShader.PrimaryColorAlphaProvenance;
                Require(prov.Kind == Fast::Renderer3ds::PicaPrimaryColorAlphaKind::Uniform &&
                            prov.UniformRow == expectedRow && prov.UniformComp == 3U,
                        "Wave 37: multi-entry PrimaryAlphaCache returned wrong provenance for bool mask");
            }
        }
    }

    // 2. Clear-quad pre-evaluation via PicaVertexProgramOutputSession produces exact
    //    clip positions for all 4 vertices of a fullscreen DepthCompare=Always strip.
    {
        Sm3dlPicaDrawSubmission sub = MakeSubmission(9002U, 0U, 0x18100000U, false);
        sub.State.Topology = Sm3dlPicaPrimitiveTopology::TriangleStrip;
        sub.State.VertexInput.Indexed = false;
        sub.State.VertexInput.VertexCount = 4U;
        sub.State.OutputMerger.FragmentOperationMode = 0U;
        sub.State.OutputMerger.Depth.TestEnabled = true;
        sub.State.OutputMerger.Depth.WriteEnabled = true;
        sub.State.OutputMerger.Depth.Compare = Sm3dlPicaCompareFunction::Always;
        sub.State.OutputMerger.Blend.Enabled = false;
        sub.State.ShaderInterface.OutputMask = 0x1U;
        sub.State.ShaderInterface.VertexMainOffset = 0U;
        sub.Packet.Registers[0x04FU] = 0U;
        sub.Packet.Registers[0x050U] = 0x03020100U;
        sub.Packet.Registers[0x2BDU] = 0x1U;
        const uint32_t kIdSwiz = 0xFU | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
        sub.Packet.VertexShader.Swizzles[0] = kIdSwiz;
        sub.Packet.VertexShader.SwizzleWordCount = 1U;
        sub.Packet.VertexShader.Program[0] = (0x13U << 26U) | (0U << 21U) | (0U << 12U) | 0U; // MOV o0, v0
        sub.Packet.VertexShader.Program[1] = 0x22U << 26U; // END
        sub.Packet.VertexShader.ProgramWordCount = 2U;

        const std::array<std::array<float, 4>, 4> corners{{
            {-1.0F, -1.0F, 0.5F, 1.0F},
            { 1.0F, -1.0F, 0.5F, 1.0F},
            {-1.0F,  1.0F, 0.5F, 1.0F},
            { 1.0F,  1.0F, 0.5F, 1.0F},
        }};
        for (auto& res : sub.Resources) {
            if (res.Kind == Sm3dlPicaResourceKind::VertexLoader && res.Slot == 0U) {
                auto vb = std::make_shared<std::vector<uint8_t>>(sizeof(corners));
                std::memcpy(vb->data(), corners.data(), sizeof(corners));
                res.SharedBytes = std::move(vb);
                res.SharedByteOffset = 0U;
                res.SharedByteSize = sizeof(corners);
                res.Bytes.clear();
            }
        }
        sub.State.VertexInput.Loaders[0].ByteStride = 16U;
        sub.State.VertexInput.Attributes[0].Format = Sm3dlPicaVertexFormat::Float;
        sub.State.VertexInput.Attributes[0].ComponentCount = 4U;

        Sm3dlPicaVulkanShaderSourceCache cache;
        Sm3dlPicaVulkanDrawPlan plan;
        std::string err;
        Require(BuildSm3dlPicaVulkanDrawPlan(sub, plan, &err, &cache), err);
        Require(plan.PreEvaluatedClipPositionCount == 4U,
                "Wave 37: clear-quad session must pre-evaluate all 4 strip clip positions");
        for (size_t i = 0U; i < 4U; ++i) {
            for (size_t c = 0U; c < 4U; ++c) {
                Require(plan.PreEvaluatedClipPositions[i][c] == corners[i][c],
                        "Wave 37: clear-quad pre-evaluated clip position mismatch");
            }
        }
    }

    // 2b. Wave H6A-2: Clear-quad pre-evaluation proves exact constant PrimaryColor
    //     (TEV src == 0) across all vertices and rejects per-vertex gradients cleanly.
    {
        auto makeColorClearSub = [](uint64_t id,
                                    const std::array<std::array<float, 4>, 4>& colors) {
            Sm3dlPicaDrawSubmission sub = MakeSubmission(id, 0U, 0x18100000U, false);
            sub.State.Topology = Sm3dlPicaPrimitiveTopology::TriangleStrip;
            sub.State.VertexInput.Indexed = false;
            sub.State.VertexInput.VertexCount = 4U;
            sub.State.OutputMerger.FragmentOperationMode = 0U;
            sub.State.OutputMerger.ColorWriteMask = 0xFU;
            sub.State.OutputMerger.Depth.TestEnabled = true;
            sub.State.OutputMerger.Depth.WriteEnabled = true;
            sub.State.OutputMerger.Depth.Compare = Sm3dlPicaCompareFunction::Always;
            sub.State.OutputMerger.Blend.Enabled = false;
            sub.State.ShaderInterface.OutputMask = 0x3U;
            sub.State.ShaderInterface.VertexMainOffset = 0U;
            sub.State.ShaderInterface.InputRegisterByAttribute[0] = 0U;
            sub.State.ShaderInterface.InputRegisterByAttribute[1] = 1U;
            sub.Packet.Registers[0x04FU] = 1U;
            sub.Packet.Registers[0x050U] = 0x03020100U;
            sub.Packet.Registers[0x051U] = 0x0B0A0908U; // o1 = PrimaryColor RGBA
            sub.Packet.Registers[0x2BDU] = 0x3U;
            // TEV stage 0 reads src 0 (PrimaryColor) for RGB and A.
            sub.Packet.Registers[0x0C0U] = 0U;
            const uint32_t kIdSwiz = 0xFU | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
            sub.Packet.VertexShader.Swizzles[0] = kIdSwiz;
            sub.Packet.VertexShader.SwizzleWordCount = 1U;
            sub.Packet.VertexShader.Program[0] = (0x13U << 26U) | (0U << 21U) | (0U << 12U) | 0U; // MOV o0, v0
            sub.Packet.VertexShader.Program[1] = (0x13U << 26U) | (1U << 21U) | (1U << 12U) | 0U; // MOV o1, v1
            sub.Packet.VertexShader.Program[2] = 0x22U << 26U; // END
            sub.Packet.VertexShader.ProgramWordCount = 3U;

            struct PosColorVert {
                std::array<float, 4> Pos;
                std::array<float, 4> Color;
            };
            const std::array<std::array<float, 4>, 4> corners{{
                {-1.0F, -1.0F, 0.5F, 1.0F},
                { 1.0F, -1.0F, 0.5F, 1.0F},
                {-1.0F,  1.0F, 0.5F, 1.0F},
                { 1.0F,  1.0F, 0.5F, 1.0F},
            }};
            std::array<PosColorVert, 4> verts{};
            for (size_t i = 0U; i < 4U; ++i) {
                verts[i] = {corners[i], colors[i]};
            }
            for (auto& res : sub.Resources) {
                if (res.Kind == Sm3dlPicaResourceKind::VertexLoader && res.Slot == 0U) {
                    auto vb = std::make_shared<std::vector<uint8_t>>(sizeof(verts));
                    std::memcpy(vb->data(), verts.data(), sizeof(verts));
                    res.SharedBytes = std::move(vb);
                    res.SharedByteOffset = 0U;
                    res.SharedByteSize = sizeof(verts);
                    res.Bytes.clear();
                }
            }
            sub.State.VertexInput.AttributeCount = 2U;
            sub.State.VertexInput.Attributes[0] = {Sm3dlPicaVertexFormat::Float, 4U, false};
            sub.State.VertexInput.Attributes[1] = {Sm3dlPicaVertexFormat::Float, 4U, false};
            sub.State.VertexInput.Loaders[0].ByteStride = sizeof(PosColorVert);
            sub.State.VertexInput.Loaders[0].ComponentCount = 2U;
            sub.State.VertexInput.Loaders[0].Components[0] = 0U;
            sub.State.VertexInput.Loaders[0].Components[1] = 1U;
            return sub;
        };

        const std::array<float, 4> kConstRgba{0.25F, 0.50F, 0.75F, 1.00F};
        const std::array<std::array<float, 4>, 4> constColors{
            kConstRgba, kConstRgba, kConstRgba, kConstRgba};
        Sm3dlPicaVulkanShaderSourceCache cache;
        std::string err;

        // Constant per-vertex RGBA proves all 4 channels constant.
        {
            Sm3dlPicaDrawSubmission sub = makeColorClearSub(9003U, constColors);
            Sm3dlPicaVulkanDrawPlan plan;
            Require(BuildSm3dlPicaVulkanDrawPlan(sub, plan, &err, &cache), err);
            Require(plan.PreEvaluatedClipPositionCount == 4U &&
                        plan.PreEvaluatedPrimaryColorMask == 0xFU &&
                        std::fabs(plan.PreEvaluatedPrimaryColor[0] - 0.25F) < 1.0e-5F &&
                        std::fabs(plan.PreEvaluatedPrimaryColor[1] - 0.50F) < 1.0e-5F &&
                        std::fabs(plan.PreEvaluatedPrimaryColor[2] - 0.75F) < 1.0e-5F &&
                        std::fabs(plan.PreEvaluatedPrimaryColor[3] - 1.00F) < 1.0e-5F,
                    "Wave H6A-2: constant PrimaryColor clear quad must prove mask 0xF and exact RGBA");
        }

        // Varying vertex 3 R channel (0.25 -> 0.50) clears R bit while preserving GBA bits.
        {
            auto gradColors = constColors;
            gradColors[3][0] = 0.50F;
            Sm3dlPicaDrawSubmission sub = makeColorClearSub(9004U, gradColors);
            Sm3dlPicaVulkanDrawPlan plan;
            Require(BuildSm3dlPicaVulkanDrawPlan(sub, plan, &err, &cache), err);
            Require(plan.PreEvaluatedClipPositionCount == 4U &&
                        (plan.PreEvaluatedPrimaryColorMask & 0x1U) == 0U &&
                        (plan.PreEvaluatedPrimaryColorMask & 0xEU) == 0xEU,
                    "Wave H6A-2: gradient vertex color must clear varying R bit without false positive");
        }
    }

    // 3. CtrWidescreenMeasureDetail::MeasureNdcFastUncached early 5-vertex streaming
    //    requireConstantW probe for large (>16 vertex) draws.
    {
        struct FlatMem {
            uint32_t Base = 0x18000000U;
            std::vector<uint8_t> Data;
            [[nodiscard]] std::optional<std::span<const uint8_t>> View(
                uint32_t phys, size_t size) const noexcept {
                if (phys < Base) return std::nullopt;
                const size_t off = static_cast<size_t>(phys - Base);
                if (off > Data.size() || size > Data.size() - off) return std::nullopt;
                return std::span<const uint8_t>(Data.data() + off, size);
            }
        };

        constexpr uint32_t kVerts = 200U;
        // Shader: o0 = v0 * c0 (straight-line, reads c0).
        const uint32_t kIdSwiz = 0xFU | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
        const std::array<uint32_t, 2> progWords{
            (0x08U << 26U) | (0U << 21U) | ((0x20U + 0U) << 12U) | (0U << 7U) | 0U, // MUL o0, c0, v0
            0x22U << 26U, // END
        };
        const std::array<uint32_t, 1> swizWords{kIdSwiz};
        std::array<std::array<float, 4>, 96> floats{};
        floats[0] = {1.0F, 1.0F, 1.0F, 1.0F};
        std::array<std::array<uint8_t, 4>, 4> ints{};
        std::array<bool, 16> bools{};
        std::array<std::array<float, 4>, 16> defAttrs{};
        for (auto& a : defAttrs) a = {0.0F, 0.0F, 0.0F, 1.0F};

        CtrWidescreenMeasureDetail::ShaderProgramView sh{};
        sh.Program = progWords;
        sh.Swizzles = swizWords;
        sh.ProgramIdentity = 0x37C05701ULL;
        sh.SwizzleIdentity = 0x37C05701ULL;
        sh.FloatUniforms = &floats;
        sh.IntegerUniforms = &ints;
        sh.BooleanUniforms = &bools;

        Sm3dlPicaDecodedDrawState st{};
        st.ShaderInterface.VertexMainOffset = 0U;
        st.ShaderInterface.InputRegisterByAttribute[0] = 0U;
        st.VertexInput.Indexed = false;
        st.VertexInput.VertexCount = kVerts;
        st.VertexInput.VertexOffset = 0U;
        st.VertexInput.AttributeCount = 1U;
        st.VertexInput.Attributes[0].Format = Sm3dlPicaVertexFormat::Float;
        st.VertexInput.Attributes[0].ComponentCount = 4U;
        st.VertexInput.Loaders[0].PhysicalAddress = 0x18000000U;
        st.VertexInput.Loaders[0].ByteStride = 16U;
        st.VertexInput.Loaders[0].ComponentCount = 1U;
        st.VertexInput.Loaders[0].Components[0] = 0U;

        CtrWidescreenMeasureDetail::PositionRegInfo posInfo{};
        posInfo.Found = true;
        posInfo.Register = 0U;
        posInfo.Component = {0U, 1U, 2U, 3U};

        // 3a. Varying-W large 3D draw: exits early in <= 5 evals with NonConstantW=true + uniformReads.
        {
            FlatMem mem;
            mem.Data.resize(kVerts * 16U);
            for (uint32_t i = 0U; i < kVerts; ++i) {
                const float w = 1.0F + 0.5F * static_cast<float>(i);
                const float v[4] = {0.2F * w, -0.3F * w, 0.5F * w, w};
                std::memcpy(mem.Data.data() + i * 16U, v, 16U);
            }
            std::array<uint64_t, 2> uReads{};
            uint32_t evals = 0U;
            const auto res = CtrWidescreenMeasureDetail::MeasureNdcFastUncached(
                st, mem, sh, defAttrs, posInfo, &uReads, nullptr, nullptr, nullptr, &evals,
                nullptr, /*requireConstantW=*/true);
            Require(!res.Valid && !res.ConstantW && res.NonConstantW && evals <= 5U &&
                        (uReads[0] & 1ULL) != 0ULL,
                    "Wave 37: large varying-W requireConstantW draw must exit early in <=5 evals with NonConstantW");
        }

        // 3b. Negative: behind-camera w <= 0 on probe vertex 0 -> Valid=false, NonConstantW=false.
        {
            FlatMem mem;
            mem.Data.resize(kVerts * 16U);
            for (uint32_t i = 0U; i < kVerts; ++i) {
                const float w = (i == 0U) ? -2.0F : (1.0F + static_cast<float>(i));
                const float v[4] = {0.0F, 0.0F, 0.5F, w};
                std::memcpy(mem.Data.data() + i * 16U, v, 16U);
            }
            uint32_t evals = 0U;
            const auto res = CtrWidescreenMeasureDetail::MeasureNdcFastUncached(
                st, mem, sh, defAttrs, posInfo, nullptr, nullptr, nullptr, nullptr, &evals,
                nullptr, /*requireConstantW=*/true);
            Require(!res.Valid && !res.NonConstantW && evals == 1U,
                    "Wave 37 negative: behind-camera w<=0 vertex must fail immediately without NonConstantW");
        }

        // 3c. Positive: large 200-vertex constant-W 2D batch falls through and measures exact full bounds!
        {
            FlatMem mem;
            mem.Data.resize(kVerts * 16U);
            for (uint32_t i = 0U; i < kVerts; ++i) {
                // Place true min/max at interior vertices 73 and 137 (NOT in the 5-vertex probe!)
                float x = 0.0F;
                float y = 0.0F;
                if (i == 73U) { x = -0.85F; y = -0.60F; }
                if (i == 137U) { x = 0.90F; y = 0.75F; }
                const float v[4] = {x, y, 0.0F, 2.0F};
                std::memcpy(mem.Data.data() + i * 16U, v, 16U);
            }
            const auto res = CtrWidescreenMeasureDetail::MeasureNdcFastUncached(
                st, mem, sh, defAttrs, posInfo, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, /*requireConstantW=*/true);
            Require(res.Valid && res.ConstantW && !res.NonConstantW &&
                        std::fabs(res.MinX - (-0.425F)) < 1.0e-5F &&
                        std::fabs(res.MaxX - 0.45F) < 1.0e-5F &&
                        std::fabs(res.MinY - (-0.30F)) < 1.0e-5F &&
                        std::fabs(res.MaxY - 0.375F) < 1.0e-5F,
                    "Wave 37: large constant-W 2D batch must fall through and compute exact full bounds");
        }
    }
}

void TestWave38GuardedPrimaryAlphaCache() {
    // End-to-end test of BuildSm3dlPicaVulkanDrawPlan + PrimaryAlphaCache on a
    // 3-way float-uniform-dispatched shader (c89.w == c93.x / c93.y / else).
    // Static float-agnostic CFG cannot merge 3 distinct terms; the guarded
    // fallback resolves each branch and caches its guards so switching c89.w
    // across draws returns the exact branch provenance on every pass.
    Sm3dlPicaDrawSubmission sub = MakeSubmission(9038U, 0U, 0x18100000U, false);
    sub.State.ShaderInterface.OutputMask = 0x3U;
    sub.State.ShaderInterface.VertexMainOffset = 0U;
    sub.Packet.Registers[0x04FU] = 1U;
    sub.Packet.Registers[0x050U] = 0x03020100U;
    sub.Packet.Registers[0x051U] = 0x0B0A0908U; // o1 = PrimaryColor (a = semantic 11)
    sub.Packet.Registers[0x104U] = 0x00008061U; // Dynamic alpha test (GreaterThan, ref 0x80)
    sub.Packet.Registers[0x2BDU] = 0x3U;

    const auto makeDesc = [](uint32_t mask, uint32_t s1, uint32_t s2) {
        return (mask & 0xFU) | ((s1 & 0xFFU) << 5U) | ((s2 & 0xFFU) << 14U) | (0x1BU << 23U);
    };
    const auto swz4 = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        return (a << 6U) | (b << 4U) | (c << 2U) | d;
    };
    const uint32_t dAll = makeDesc(0xFU, swz4(0, 1, 2, 3), swz4(0, 1, 2, 3));
    const uint32_t dXY_W = makeDesc(0xCU, swz4(3, 3, 3, 3), swz4(0, 0, 0, 0));
    const uint32_t dCmpMode = makeDesc(0xFU, swz4(0, 1, 1, 1), swz4(0, 1, 1, 1));
    const uint32_t dY = makeDesc(0xFU, swz4(1, 1, 1, 1), swz4(0, 1, 2, 3));
    const uint32_t dZ_V = makeDesc(0xFU, swz4(2, 2, 2, 2), swz4(0, 1, 2, 3));
    sub.Packet.VertexShader.Swizzles[0] = dAll;
    sub.Packet.VertexShader.Swizzles[1] = dXY_W;
    sub.Packet.VertexShader.Swizzles[2] = dCmpMode;
    sub.Packet.VertexShader.Swizzles[3] = dY;
    sub.Packet.VertexShader.Swizzles[4] = dZ_V;
    sub.Packet.VertexShader.SwizzleWordCount = 5U;

    const auto encF1 = [](uint32_t op, uint32_t dst, uint32_t s1, uint32_t s2, uint32_t desc) {
        return (op << 26U) | ((dst & 0x1FU) << 21U) | ((s1 & 0x7FU) << 12U) | ((s2 & 0x1FU) << 7U) | (desc & 0x7FU);
    };
    const auto encCmp = [](uint32_t s1, uint32_t s2, uint32_t ox, uint32_t oy, uint32_t desc) {
        return (0x2EU << 26U) | ((ox & 7U) << 24U) | ((oy & 7U) << 21U) | ((s1 & 0x7FU) << 12U) | ((s2 & 0x1FU) << 7U) | (desc & 0x7FU);
    };
    const auto encIfc = [](uint32_t dest, uint32_t num, uint32_t cond, bool refX, bool refY) {
        return (0x28U << 26U) | (static_cast<uint32_t>(refX) << 25U) | (static_cast<uint32_t>(refY) << 24U) |
               ((cond & 3U) << 22U) | ((dest & 0xFFFU) << 10U) | (num & 0xFFU);
    };
    // PC 0: MOV r0.xy, c89.wwww
    // PC 1: CMP c93.xyyy (EQ,EQ) r0.xyyy
    // PC 2: IFC condX==1 dest=5 num=6 (end=11)
    // PC 3: MUL o1, c90.zzzz, v3         (Mode 0: InputTimesUniform)
    // PC 4: NOP
    // PC 5: IFC condY==1 dest=8 num=3 (end=11)
    // PC 6: MOV o1, c93.yyyy             (Mode 1: Uniform)
    // PC 7: NOP
    // PC 8: MUL r9, c90.zzzz, v3         (Mode 2: InputTimesTwoUniforms)
    // PC 9: MUL o1, c8, r9
    // PC 10: NOP
    // PC 11: END
    sub.Packet.VertexShader.Program[0] = encF1(0x13U, 0x10U, 0x20U + 89U, 0U, 1U);
    sub.Packet.VertexShader.Program[1] = encCmp(0x20U + 93U, 0x10U, 0U, 0U, 2U);
    sub.Packet.VertexShader.Program[2] = encIfc(5U, 6U, 2U, true, false);
    sub.Packet.VertexShader.Program[3] = encF1(0x08U, 1U, 0x20U + 90U, 3U, 4U);
    sub.Packet.VertexShader.Program[4] = 0x21U << 26U;
    sub.Packet.VertexShader.Program[5] = encIfc(8U, 3U, 3U, false, true);
    sub.Packet.VertexShader.Program[6] = encF1(0x13U, 1U, 0x20U + 93U, 0U, 3U);
    sub.Packet.VertexShader.Program[7] = 0x21U << 26U;
    sub.Packet.VertexShader.Program[8] = encF1(0x08U, 0x19U, 0x20U + 90U, 3U, 4U);
    sub.Packet.VertexShader.Program[9] = encF1(0x08U, 1U, 0x20U + 8U, 0x19U, 0U);
    sub.Packet.VertexShader.Program[10] = 0x21U << 26U;
    sub.Packet.VertexShader.Program[11] = 0x22U << 26U;
    sub.Packet.VertexShader.ProgramWordCount = 12U;

    sub.Packet.VertexShader.FloatUniforms[93] = {0.0F, 1.0F, 2.0F, 3.0F};
    sub.Packet.VertexShader.FloatUniforms[8] = {1.0F, 1.0F, 1.0F, 1.0F};
    sub.Packet.VertexShader.FloatUniforms[90] = {1.0F, 1.0F, 1.0F, 1.0F};

    Sm3dlPicaVulkanShaderSourceCache cache;
    cache.MinimalPlan = true;
    cache.SkipTemporalProgram = true;
    std::string err;

    using Kind = Fast::Renderer3ds::PicaPrimaryColorAlphaKind;
    const std::array<std::pair<float, Kind>, 3> modes{{
        {0.0F, Kind::InputTimesUniform},
        {1.0F, Kind::Uniform},
        {2.0F, Kind::InputTimesTwoUniforms},
    }};
    for (int pass = 0; pass < 3; ++pass) {
        for (const auto& [modeVal, expectedKind] : modes) {
            sub.Packet.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, 0.0F, modeVal};
            Sm3dlPicaVulkanDrawPlan plan;
            Require(BuildSm3dlPicaVulkanDrawPlan(sub, plan, &err, &cache), err);
            const auto& prov = plan.VertexShader.PrimaryColorAlphaProvenance;
            Require(prov.Kind == expectedKind && prov.GuardCount >= 1U,
                    "Wave 38: guarded PrimaryAlphaCache must return exact branch provenance across mode switches");
        }
    }
    // Negative: NaN in mode uniform must never hit a cached branch and must fail closed to Unknown.
    sub.Packet.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, 0.0F, std::numeric_limits<float>::quiet_NaN()};
    {
        Sm3dlPicaVulkanDrawPlan plan;
        Require(BuildSm3dlPicaVulkanDrawPlan(sub, plan, &err, &cache), err);
        Require(plan.VertexShader.PrimaryColorAlphaProvenance.Kind == Kind::Unknown,
                "Wave 38 negative: NaN float uniform must miss cached guards and fail closed to Unknown");
    }
}

void TestWave40OutOfLineShaderSourceCacheLifecycle() {
    Sm3dlPicaDrawSubmission sub = MakeSubmission(700U, 0U, 0x18000000U, false);
    Sm3dlPicaVulkanShaderSourceCache cache;
    Sm3dlPicaVulkanDrawPlan plan;
    std::string err;
    Require(BuildSm3dlPicaVulkanDrawPlan(sub, plan, &err, &cache), err);
    Require(!cache.VertexStructuralStates.empty(),
            "Wave 40: populated shader cache must hold VertexStructuralStates");

    // Copy construct, copy assign, move construct, and move assign must all invoke
    // out-of-line special members cleanly with valid shared_ptr reference counts.
    Sm3dlPicaVulkanShaderSourceCache copied(cache);
    Require(copied.VertexStructuralStates.size() == cache.VertexStructuralStates.size(),
            "Wave 40: copy-constructed cache preserves VertexStructuralStates");
    Sm3dlPicaVulkanShaderSourceCache assigned;
    assigned = copied;
    Require(assigned.VertexStructuralStates.size() == cache.VertexStructuralStates.size(),
            "Wave 40: copy-assigned cache preserves VertexStructuralStates");
    Sm3dlPicaVulkanShaderSourceCache moved(std::move(assigned));
    Require(moved.VertexStructuralStates.size() == cache.VertexStructuralStates.size(),
            "Wave 40: move-constructed cache preserves VertexStructuralStates");
    Sm3dlPicaVulkanShaderSourceCache moveAssigned;
    moveAssigned = std::move(moved);
    Require(moveAssigned.VertexStructuralStates.size() == cache.VertexStructuralStates.size(),
            "Wave 40: move-assigned cache preserves VertexStructuralStates");

    Sm3dlPicaVulkanDrawPlan plan2;
    Require(BuildSm3dlPicaVulkanDrawPlan(sub, plan2, &err, &moveAssigned), err);
    Require(moveAssigned.VertexHits >= 1U,
            "Wave 40: moved cache continues serving hits cleanly");
}

void TestWave47CutoutPrepassWarmPackSources() {
    TevExpressions::ScopedThreadLocalFastMathDialect dialectGuard(true, true, true, true, true);
    struct ScopedState {
        bool PrevDeko3dHw;
        bool PrevCutout;
        ScopedState()
            : PrevDeko3dHw(TevExpressions::FragmentDeko3dHwFeaturesEnabled()),
              PrevCutout(Fast::Deko3dCutoutPrepassActive()) {
            TevExpressions::SetFragmentDeko3dHwFeaturesEnabled(true);
        }
        ~ScopedState() {
            TevExpressions::SetFragmentDeko3dHwFeaturesEnabled(PrevDeko3dHw);
            Fast::SetDeko3dCutoutPrepassActive(PrevCutout);
        }
    } guard;

    // Cutout-eligible lit draw: fragment lighting enabled (reg 0x08F=1, 0x1C6=0, 1 light in 0x1C2/0x1D9),
    // alpha test GreaterThan (fn=6, ref=0x80), depth test+write on, blend off, stencil off,
    // sampling texture 0 in TEV stage 0 (RGB uses FragPrimary + Tex0, Alpha uses Tex0 only)
    // so early alpha kill is hoisted ahead of lighting.
    Sm3dlPicaDrawSubmission cutoutSub = MakeSubmission(710U, 0U, 0x18000000U, true);
    cutoutSub.Packet.Registers[0x080U] = 1U;         // texture 0 enabled
    cutoutSub.Packet.Registers[0x08FU] = 1U;         // fragment lighting enabled
    cutoutSub.Packet.Registers[0x1C6U] = 0U;         // lighting disable bit = 0
    cutoutSub.Packet.Registers[0x1C2U] = 0U;         // 1 light (num_lights = reg + 1)
    cutoutSub.Packet.Registers[0x1C3U] = 0U;         // config0
    cutoutSub.Packet.Registers[0x1D9U] = 0U;         // light permutation index 0
    auto luts = std::make_shared<Sm3dlPicaLightingLutState>();
    luts->ContentHashAvailable = true;
    luts->ContentHash = 0x123456789ABCDEF0ULL;
    cutoutSub.Packet.LightingLuts = std::move(luts);
    cutoutSub.Packet.Registers[0x0C0U] = 0x00030013U; // Stage 0 RGB: src0=Tex0(3), src1=FragPrimary(1); Alpha: src0=Tex0(3)
    cutoutSub.Packet.Registers[0x0C1U] = 0x00000000U;
    cutoutSub.Packet.Registers[0x0C2U] = 0x00000001U; // Stage 0 RGB=Modulate(1), Alpha=Replace(0)
    for (uint32_t stageReg : {0x0C8U, 0x0D0U, 0x0D8U, 0x0F0U, 0x0F8U}) {
        cutoutSub.Packet.Registers[stageReg] = 0x000F000FU; // Pass-through Previous(0xF)
    }
    cutoutSub.Packet.Registers[0x104U] = 0x00008061U; // enable=1, func=6 (GreaterThan), ref=0x80
    cutoutSub.Packet.Registers[0x107U] = 0x00001F21U; // depth test+write, Less (2), RGBA write
    cutoutSub.State.Viewport.DepthRange = -1.0F;
    cutoutSub.State.Viewport.NearPlane = 0.0F;
    cutoutSub.State.Viewport.ZBuffering = true;
    cutoutSub.State.OutputMerger.ColorWriteMask = 0xFU;
    cutoutSub.State.OutputMerger.Depth.TestEnabled = true;
    cutoutSub.State.OutputMerger.Depth.WriteEnabled = true;
    cutoutSub.State.OutputMerger.Depth.Compare = Sm3dlPicaCompareFunction::Less;
    cutoutSub.State.OutputMerger.Blend.Enabled = false;
    cutoutSub.State.OutputMerger.Stencil.Enabled = false;
    cutoutSub.State.OutputMerger.FragmentOperationMode = 0U;

    auto warmLookup = [](Fast::Deko3d::ShaderStage stage, uint64_t stateKey, uint16_t /*dialectFlags*/,
                         Sm3dlPicaVulkanShaderSourceCache::WarmDkshLookupResult& out,
                         void* /*userData*/) noexcept -> bool {
        if (stage != Fast::Deko3d::ShaderStage::Fragment || stateKey == 0U) {
            return false;
        }
        out.DkshKey = stateKey ^ 0x55AA123456789ABFULL;
        out.UsedUniformBytes = 512U;
        out.StageFlags = Fast::Deko3d::kShaderStageFlagNoFragDepth |
                         Fast::Deko3d::kShaderStageFlagNoImageStore;
        return true;
    };

    Sm3dlPicaVulkanShaderSourceCache cache;
    cache.MinimalPlan = true;
    cache.SkipTemporalProgram = true;
    cache.WarmDkshLookup = warmLookup;

    std::string err;

    // 1. cutout_prepass=off: warm pack hit keeps BOTH canonical sources empty (zero overhead).
    Fast::SetDeko3dCutoutPrepassActive(false);
    {
        Sm3dlPicaVulkanDrawPlan plan;
        Require(BuildSm3dlPicaVulkanDrawPlan(cutoutSub, plan, &err, &cache), err);
        Require(plan.FragmentShader.PrewarmedDkshKey != 0U &&
                    plan.NoDiscardFragmentShader.PrewarmedDkshKey != 0U,
                "Wave 47: cutout_prepass=off must still hit warm DKSH keys");
        Require(plan.ResolvedFragmentShaderSource().empty() &&
                    plan.ResolvedNoDiscardFragmentShaderSource().empty(),
                "Wave 47: cutout_prepass=off must keep warm pack sources empty");
    }

    // 2. cutout_prepass=on (same cache): upgrades warm pack hit once to retain BOTH
    // canonical sources alongside the PrewarmedDkshKeys so ResolvePicaCutoutStages can
    // derive AlphaOnlyDiscard and verify NoDiscard alpha preservation.
    Fast::SetDeko3dCutoutPrepassActive(true);
    {
        Sm3dlPicaVulkanDrawPlan plan;
        Require(BuildSm3dlPicaVulkanDrawPlan(cutoutSub, plan, &err, &cache), err);
        Require(plan.FragmentShader.PrewarmedDkshKey != 0U &&
                    plan.NoDiscardFragmentShader.PrewarmedDkshKey != 0U,
                "Wave 47: cutout_prepass=on must preserve warm DKSH keys");
        const std::string_view fragSrc = plan.ResolvedFragmentShaderSource();
        const std::string_view noDiscardSrc = plan.ResolvedNoDiscardFragmentShaderSource();
        Require(!fragSrc.empty() && !noDiscardSrc.empty(),
                "Wave 47: cutout_prepass=on must populate both fragment and no-discard canonical sources on warm pack hits");
        std::string alphaOnly;
        Require(Fast::Deko3d::BuildPicaAlphaOnlyDiscardFragmentSource(fragSrc, alphaOnly) &&
                    !alphaOnly.empty(),
                "Wave 47: retained cutout fragment source must derive valid AlphaOnlyDiscard stage");
        Require(Fast::Deko3d::PicaNoDiscardFragmentKeepsTestAlpha(noDiscardSrc),
                "Wave 47: retained no-discard companion source must pass PicaNoDiscardFragmentKeepsTestAlpha");

        // Second draw hits structural cache and still exposes both PrewarmedDkshKey + canonical sources.
        Sm3dlPicaVulkanDrawPlan planHit;
        Require(BuildSm3dlPicaVulkanDrawPlan(cutoutSub, planHit, &err, &cache), err);
        Require(planHit.FragmentShader.PrewarmedDkshKey == plan.FragmentShader.PrewarmedDkshKey &&
                    planHit.NoDiscardFragmentShader.PrewarmedDkshKey ==
                        plan.NoDiscardFragmentShader.PrewarmedDkshKey &&
                    !planHit.ResolvedFragmentShaderSource().empty() &&
                    !planHit.ResolvedNoDiscardFragmentShaderSource().empty(),
                "Wave 47: structural cache hit must keep warm DKSH keys and canonical sources for cutout draws");
    }

    // 3. Positive: identity blend (Blend.Enabled=true with Add(One, Zero, One, Zero),
    // which PlanPicaOutputMerger folds to BlendEnable=false) MUST ALSO retain both
    // canonical cutout sources alongside warm DKSH keys.
    {
        Sm3dlPicaDrawSubmission identityBlendSub = cutoutSub;
        identityBlendSub.Packet.Registers[0x100U] = 0x00E40100U; // blend mode bit set
        identityBlendSub.Packet.Registers[0x101U] = 0x00100010U; // Add(One, Zero, One, Zero)
        identityBlendSub.State.OutputMerger.Blend.Enabled = true;
        identityBlendSub.State.OutputMerger.Blend.ColorEquation = Sm3dlPicaBlendEquation::Add;
        identityBlendSub.State.OutputMerger.Blend.AlphaEquation = Sm3dlPicaBlendEquation::Add;
        identityBlendSub.State.OutputMerger.Blend.SourceColor = Sm3dlPicaBlendFactor::One;
        identityBlendSub.State.OutputMerger.Blend.DestinationColor = Sm3dlPicaBlendFactor::Zero;
        identityBlendSub.State.OutputMerger.Blend.SourceAlpha = Sm3dlPicaBlendFactor::One;
        identityBlendSub.State.OutputMerger.Blend.DestinationAlpha = Sm3dlPicaBlendFactor::Zero;

        Sm3dlPicaVulkanShaderSourceCache idCache;
        idCache.MinimalPlan = true;
        idCache.SkipTemporalProgram = true;
        idCache.WarmDkshLookup = warmLookup;

        Sm3dlPicaVulkanDrawPlan idPlan;
        Require(BuildSm3dlPicaVulkanDrawPlan(identityBlendSub, idPlan, &err, &idCache), err);
        Require(idPlan.FragmentShader.PrewarmedDkshKey != 0U &&
                    idPlan.NoDiscardFragmentShader.PrewarmedDkshKey != 0U,
                "Wave 50: identity-blend cutout draw must preserve warm DKSH keys");
        const std::string_view idFragSrc = idPlan.ResolvedFragmentShaderSource();
        const std::string_view idNoDiscardSrc = idPlan.ResolvedNoDiscardFragmentShaderSource();
        Require(!idFragSrc.empty() && !idNoDiscardSrc.empty(),
                "Wave 50: identity-blend cutout draw must retain both canonical sources on warm pack hit");
        std::string idAlphaOnly;
        Require(Fast::Deko3d::BuildPicaAlphaOnlyDiscardFragmentSource(idFragSrc, idAlphaOnly) &&
                    !idAlphaOnly.empty() &&
                    Fast::Deko3d::PicaNoDiscardFragmentKeepsTestAlpha(idNoDiscardSrc),
                "Wave 50: identity-blend cutout sources must derive valid AlphaOnlyDiscard + NoDiscard");

        Sm3dlPicaVulkanDrawPlan idPlanHit;
        Require(BuildSm3dlPicaVulkanDrawPlan(identityBlendSub, idPlanHit, &err, &idCache), err);
        Require(idPlanHit.FragmentShader.PrewarmedDkshKey == idPlan.FragmentShader.PrewarmedDkshKey &&
                    !idPlanHit.ResolvedFragmentShaderSource().empty() &&
                    !idPlanHit.ResolvedNoDiscardFragmentShaderSource().empty(),
                "Wave 50: identity-blend cutout structural cache hit must keep warm keys and sources");
    }

    // 4. Negative: non-cutout draws (real non-identity blend, non-Copy logic op,
    // unsupported DepthCompare=Always, or unlit) while cutout_prepass=on must NOT
    // generate GLSL source on warm pack hits.
    {
        Sm3dlPicaDrawSubmission realBlendSub = cutoutSub;
        realBlendSub.Packet.Registers[0x100U] = 0x00E40100U;
        realBlendSub.Packet.Registers[0x101U] = 0x76760000U;
        realBlendSub.State.OutputMerger.Blend.Enabled = true;
        realBlendSub.State.OutputMerger.Blend.ColorEquation = Sm3dlPicaBlendEquation::Add;
        realBlendSub.State.OutputMerger.Blend.AlphaEquation = Sm3dlPicaBlendEquation::Add;
        realBlendSub.State.OutputMerger.Blend.SourceColor = Sm3dlPicaBlendFactor::SourceAlpha;
        realBlendSub.State.OutputMerger.Blend.DestinationColor = Sm3dlPicaBlendFactor::OneMinusSourceAlpha;
        realBlendSub.State.OutputMerger.Blend.SourceAlpha = Sm3dlPicaBlendFactor::SourceAlpha;
        realBlendSub.State.OutputMerger.Blend.DestinationAlpha = Sm3dlPicaBlendFactor::OneMinusSourceAlpha;

        Sm3dlPicaVulkanShaderSourceCache freshCache;
        freshCache.MinimalPlan = true;
        freshCache.SkipTemporalProgram = true;
        freshCache.WarmDkshLookup = warmLookup;
        Sm3dlPicaVulkanDrawPlan plan;
        Require(BuildSm3dlPicaVulkanDrawPlan(realBlendSub, plan, &err, &freshCache), err);
        Require(plan.FragmentShader.PrewarmedDkshKey != 0U &&
                    plan.ResolvedFragmentShaderSource().empty(),
                "Wave 50 negative: non-identity blended depth-writing cutout draw must stay source-free");

        Sm3dlPicaDrawSubmission logicOpSub = cutoutSub;
        logicOpSub.State.OutputMerger.Blend.Enabled = false;
        logicOpSub.State.OutputMerger.LogicOperation = Sm3dlPicaLogicOperation::Xor;
        Sm3dlPicaVulkanDrawPlan logicPlan;
        Require(BuildSm3dlPicaVulkanDrawPlan(logicOpSub, logicPlan, &err, &freshCache), err);
        Require(logicPlan.FragmentShader.PrewarmedDkshKey != 0U &&
                    logicPlan.ResolvedFragmentShaderSource().empty(),
                "Wave 50 negative: non-Copy logic-op draw must stay source-free");

        Sm3dlPicaDrawSubmission depthAlwaysSub = cutoutSub;
        depthAlwaysSub.State.OutputMerger.Depth.Compare = Sm3dlPicaCompareFunction::Always;
        Sm3dlPicaVulkanDrawPlan depthAlwaysPlan;
        Require(BuildSm3dlPicaVulkanDrawPlan(depthAlwaysSub, depthAlwaysPlan, &err, &freshCache), err);
        Require(depthAlwaysPlan.FragmentShader.PrewarmedDkshKey != 0U &&
                    depthAlwaysPlan.ResolvedFragmentShaderSource().empty(),
                "Wave 50 negative: DepthCompare=Always draw must stay source-free");

        Sm3dlPicaDrawSubmission unlitSub = cutoutSub;
        unlitSub.Packet.Registers[0x08FU] = 0U; // fragment lighting disabled
        unlitSub.Packet.Registers[0x0C0U] = 0x00030003U;
        unlitSub.Packet.Registers[0x0C2U] = 0x00000000U;
        Sm3dlPicaVulkanDrawPlan unlitPlan;
        Require(BuildSm3dlPicaVulkanDrawPlan(unlitSub, unlitPlan, &err, &freshCache), err);
        Require(unlitPlan.FragmentShader.PrewarmedDkshKey != 0U &&
                    unlitPlan.ResolvedFragmentShaderSource().empty(),
                "Wave 47 negative: unlit cutout draw must stay source-free on warm pack hit");
    }
}

void TestPhase54BPrimaryAlphaCacheUnsolvableAndUsedBoolMask() {
    auto encF1 = [](uint32_t op, uint32_t dst, uint32_t s1, uint32_t s2, uint32_t desc) -> uint32_t {
        return (op << 26U) | ((dst & 0x1FU) << 21U) | ((s1 & 0x7FU) << 12U) |
               ((s2 & 0x1FU) << 7U) | (desc & 0x7FU);
    };
    auto encCmp = [](uint32_t s1, uint32_t s2, uint32_t opX, uint32_t opY, uint32_t desc) -> uint32_t {
        return (0x2EU << 26U) | ((opX & 7U) << 24U) | ((opY & 7U) << 21U) |
               ((s1 & 0x7FU) << 12U) | ((s2 & 0x1FU) << 7U) | (desc & 0x7FU);
    };
    auto encIfc = [](uint32_t dstPc, uint32_t num, uint32_t op, bool rx, bool ry) -> uint32_t {
        return (0x28U << 26U) | ((rx ? 1U : 0U) << 25U) | ((ry ? 1U : 0U) << 24U) |
               ((op & 3U) << 22U) | ((dstPc & 0xFFFU) << 10U) | (num & 0xFFU);
    };
    auto encIfu = [](uint32_t boolId, uint32_t dstPc, uint32_t num) -> uint32_t {
        return (0x27U << 26U) | ((boolId & 0xFU) << 22U) |
               ((dstPc & 0xFFFU) << 10U) | (num & 0xFFU);
    };

    Sm3dlPicaDrawSubmission sub = MakeSubmission(770U, 0U, 0x18000000U, false);
    sub.State.ShaderInterface.OutputMask = 0x3U;
    sub.Packet.Registers[0x04FU] = 1U;
    sub.Packet.Registers[0x050U] = 0x03020100U;
    sub.Packet.Registers[0x051U] = 0x0B0A0908U;
    sub.Packet.Registers[0x104U] = 0x00008061U; // Dynamic alpha test (GreaterThan, ref 0x80)
    sub.Packet.Registers[0x2BDU] = 0x3U;
    sub.Packet.VertexShader.Swizzles[0] = 0xFU | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
    sub.Packet.VertexShader.SwizzleWordCount = 1U;

    // Shader using only b0 (IFU b0) + unrelated uniform guard (c10.x == c93.x) +
    // unsolvable RCP/RSQ writing o1.w: irrelevant bool bits b1..b15 must be masked
    // out, and 60 distinct c10.x draw variations must latch Unknown cleanly with
    // zero unbounded PrimaryAlphaCache thrashing.
    sub.Packet.VertexShader.Program[0] = encF1(0x13U, 0U, 0U, 0U, 0U);            // MOV o0, v0
    sub.Packet.VertexShader.Program[1] = encIfu(0U, 3U, 0U);                      // IFU b0 (only b0 used)
    sub.Packet.VertexShader.Program[2] = 0x21U << 26U;                            // NOP
    sub.Packet.VertexShader.Program[3] = encF1(0x13U, 0x12U, 0x20U + 93U, 0U, 0U);// MOV r2, c93
    sub.Packet.VertexShader.Program[4] = encCmp(0x20U + 10U, 0x12U, 0U, 0U, 0U);  // CMP c10, r2 (EQ)
    sub.Packet.VertexShader.Program[5] = encIfc(8U, 2U, 2U, true, false);         // IFC cond.x
    sub.Packet.VertexShader.Program[6] = encF1(0x0EU, 0x10U, 0U, 0U, 0U);         // RCP r0, v0
    sub.Packet.VertexShader.Program[7] = encF1(0x13U, 1U, 0x10U, 0U, 0U);         // MOV o1, r0
    sub.Packet.VertexShader.Program[8] = encF1(0x0FU, 0x10U, 0U, 0U, 0U);         // RSQ r0, v0
    sub.Packet.VertexShader.Program[9] = encF1(0x13U, 1U, 0x10U, 0U, 0U);         // MOV o1, r0
    sub.Packet.VertexShader.Program[10] = 0x22U << 26U;                           // END
    sub.Packet.VertexShader.ProgramWordCount = 11U;
    sub.Packet.VertexShader.FloatUniforms[93] = {0.0F, 1.0F, 2.0F, 3.0F};

    Sm3dlPicaVulkanShaderSourceCache cache;
    cache.MinimalPlan = true;
    cache.SkipTemporalProgram = true;
    std::string err;

    using Kind = Fast::Renderer3ds::PicaPrimaryColorAlphaKind;
    for (uint32_t i = 0U; i < 64U; ++i) {
        // Flip unused upper bool bits (b1..b15) AND vary c10.x on every draw!
        sub.Packet.Registers[0x2B0U] = (i << 1U) & 0xFFFEU;
        sub.Packet.VertexShader.FloatUniforms[10] = {static_cast<float>(i), 0.0F, 0.0F, 0.0F};
        Sm3dlPicaVulkanDrawPlan plan;
        Require(BuildSm3dlPicaVulkanDrawPlan(sub, plan, &err, &cache), err);
        Require(plan.VertexShader.PrimaryColorAlphaProvenance.Kind == Kind::Unknown,
                "Phase 54B: unsolvable guarded shader must consistently return Unknown");
    }
    Require(cache.VertexStructuralStates.size() == 1U, "expected single structural entry");
    Require(cache.PrimaryAlphaStates.size() == 1U, "expected single content-keyed primary alpha entry");
    const auto& alphaEntry = cache.PrimaryAlphaStates.begin()->second;
    Require(alphaEntry.UsedBoolMask == 0x0001U,
            "Phase 54B: PrimaryAlphaState UsedBoolMask must isolate only b0 (ignoring fluctuating b1..b15)");
    Require(!alphaEntry.EverSolved && alphaEntry.UnknownMisses <= 4U,
            "Phase 54B: unsolvable guarded shader must stop missing PrimaryAlphaStates (<= 4 misses across 64 draws)");
}

void TestPhase54CPrimaryAlphaGatingAndReloadPersistence() {
    auto encF1 = [](uint32_t op, uint32_t dst, uint32_t s1, uint32_t s2, uint32_t desc) -> uint32_t {
        return (op << 26U) | ((dst & 0x1FU) << 21U) | ((s1 & 0x7FU) << 12U) |
               ((s2 & 0x1FU) << 7U) | (desc & 0x7FU);
    };
    auto encCmp = [](uint32_t s1, uint32_t s2, uint32_t opX, uint32_t opY, uint32_t desc) -> uint32_t {
        return (0x2EU << 26U) | ((opX & 7U) << 24U) | ((opY & 7U) << 21U) |
               ((s1 & 0x7FU) << 12U) | ((s2 & 0x1FU) << 7U) | (desc & 0x7FU);
    };
    auto encIfc = [](uint32_t dstPc, uint32_t num, uint32_t op, bool rx, bool ry) -> uint32_t {
        return (0x28U << 26U) | ((rx ? 1U : 0U) << 25U) | ((ry ? 1U : 0U) << 24U) |
               ((op & 3U) << 22U) | ((dstPc & 0xFFFU) << 10U) | (num & 0xFFU);
    };

    using Kind = Fast::Renderer3ds::PicaPrimaryColorAlphaKind;
    std::string err;

    // 1. Cause A: non-dynamic alpha test (disabled, Never, Always) must skip
    //    PrimaryColor.a classification in O(1) without populating PrimaryAlphaStates.
    {
        Sm3dlPicaDrawSubmission sub = MakeSubmission(771U, 0U, 0x18000000U, false);
        sub.State.ShaderInterface.OutputMask = 0x3U;
        sub.Packet.Registers[0x04FU] = 1U;
        sub.Packet.Registers[0x050U] = 0x03020100U;
        sub.Packet.Registers[0x051U] = 0x0B0A0908U;
        sub.Packet.Registers[0x2BDU] = 0x3U;
        sub.Packet.VertexShader.Swizzles[0] = 0xFU | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
        sub.Packet.VertexShader.SwizzleWordCount = 1U;
        sub.Packet.VertexShader.Program[0] = encF1(0x13U, 0U, 0U, 0U, 0U);       // MOV o0, v0
        sub.Packet.VertexShader.Program[1] = encF1(0x13U, 1U, 0x20U + 4U, 0U, 0U); // MOV o1, c4
        sub.Packet.VertexShader.Program[2] = 0x22U << 26U;                         // END
        sub.Packet.VertexShader.ProgramWordCount = 3U;

        Sm3dlPicaVulkanShaderSourceCache cache;
        cache.MinimalPlan = true;
        cache.SkipTemporalProgram = true;

        for (const uint32_t reg104 : {0x00000000U, 0x00008001U, 0x00008011U}) {
            sub.Packet.Registers[0x104U] = reg104;
            Sm3dlPicaVulkanDrawPlan plan;
            Require(BuildSm3dlPicaVulkanDrawPlan(sub, plan, &err, &cache), err);
            Require(plan.VertexShader.PrimaryColorAlphaProvenance.Kind == Kind::Unknown,
                    "Cause A: non-dynamic alpha test must skip PrimaryColor.a provenance");
            Require(cache.PrimaryAlphaStates.empty(),
                    "Cause A: non-dynamic alpha test must not populate PrimaryAlphaStates");
        }

        // Enabling a dynamic alpha test (func >= 2) immediately classifies provenance.
        sub.Packet.Registers[0x104U] = 0x00008061U;
        Sm3dlPicaVulkanDrawPlan dynPlan;
        Require(BuildSm3dlPicaVulkanDrawPlan(sub, dynPlan, &err, &cache), err);
        Require(dynPlan.VertexShader.PrimaryColorAlphaProvenance.Kind == Kind::Uniform &&
                    dynPlan.VertexShader.PrimaryColorAlphaProvenance.UniformRow == 4U &&
                    cache.PrimaryAlphaStates.size() == 1U,
                "Cause A: dynamic alpha test must classify PrimaryColor.a provenance cleanly");
    }

    // 2. Cause B: repeated PICA vertex shader code-RAM reloads (mutation-identity
    //    bumps + unrelated unreachable tail writes) must reuse the content-keyed
    //    PrimaryAlphaStates entry across both solvable and unsolvable shaders,
    //    never resetting UnknownMisses, and remain copy/move safe under ASan.
    {
        Sm3dlPicaDrawSubmission solvSub = MakeSubmission(772U, 0U, 0x18000000U, false);
        solvSub.State.ShaderInterface.OutputMask = 0x3U;
        solvSub.Packet.Registers[0x04FU] = 1U;
        solvSub.Packet.Registers[0x050U] = 0x03020100U;
        solvSub.Packet.Registers[0x051U] = 0x0B0A0908U;
        solvSub.Packet.Registers[0x104U] = 0x00008061U;
        solvSub.Packet.Registers[0x2BDU] = 0x3U;
        solvSub.Packet.VertexShader.Swizzles[0] = 0xFU | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
        solvSub.Packet.VertexShader.SwizzleWordCount = 1U;
        solvSub.Packet.VertexShader.Program[0] = encF1(0x13U, 0U, 0U, 0U, 0U);
        solvSub.Packet.VertexShader.Program[1] = encF1(0x13U, 1U, 0x20U + 9U, 0U, 0U);
        solvSub.Packet.VertexShader.Program[2] = 0x22U << 26U;
        solvSub.Packet.VertexShader.Program[3] = 0x21U << 26U; // unreachable tail slot
        solvSub.Packet.VertexShader.ProgramWordCount = 4U;

        Sm3dlPicaVulkanShaderSourceCache cache;
        cache.MinimalPlan = true;
        cache.SkipTemporalProgram = true;
        for (uint32_t reload = 0U; reload < 20U; ++reload) {
            // Mutate unreachable trailing word to bump Program MutationIdentity
            // (mirrors uploading an unrelated effect shader into PICA code RAM).
            solvSub.Packet.VertexShader.Program[3] = (0x21U << 26U) | (reload + 1U);
            solvSub.Packet.VertexShader.Swizzles[1] = reload + 1U;
            solvSub.Packet.VertexShader.SwizzleWordCount = 2U;
            Sm3dlPicaVulkanDrawPlan plan;
            Require(BuildSm3dlPicaVulkanDrawPlan(solvSub, plan, &err, &cache), err);
            Require(plan.VertexShader.PrimaryColorAlphaProvenance.Kind == Kind::Uniform &&
                        plan.VertexShader.PrimaryColorAlphaProvenance.UniformRow == 9U,
                    "Cause B: solvable shader must serve cached provenance across reloads");
        }
        Require(cache.VertexStructuralStates.size() == 20U &&
                    cache.PrimaryAlphaStates.size() == 1U,
                "Cause B: 20 VS code-RAM reloads must reuse 1 content-keyed PrimaryAlphaStates entry");

        // Unsolvable guarded shader across 20 reloads with changing float uniform:
        // UnknownMisses must persist across reloads and stay capped at <= 4 total.
        Sm3dlPicaDrawSubmission unsolvSub = MakeSubmission(773U, 0U, 0x18000000U, false);
        unsolvSub.State.ShaderInterface.OutputMask = 0x3U;
        unsolvSub.Packet.Registers[0x04FU] = 1U;
        unsolvSub.Packet.Registers[0x050U] = 0x03020100U;
        unsolvSub.Packet.Registers[0x051U] = 0x0B0A0908U;
        unsolvSub.Packet.Registers[0x104U] = 0x00008061U;
        unsolvSub.Packet.Registers[0x2BDU] = 0x3U;
        unsolvSub.Packet.VertexShader.Swizzles[0] = 0xFU | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
        unsolvSub.Packet.VertexShader.SwizzleWordCount = 1U;
        unsolvSub.Packet.VertexShader.Program[0] = encF1(0x13U, 0U, 0U, 0U, 0U);
        unsolvSub.Packet.VertexShader.Program[1] = encF1(0x13U, 0x12U, 0x20U + 93U, 0U, 0U);
        unsolvSub.Packet.VertexShader.Program[2] = encCmp(0x20U + 10U, 0x12U, 0U, 0U, 0U);
        unsolvSub.Packet.VertexShader.Program[3] = encIfc(6U, 2U, 2U, true, false);
        unsolvSub.Packet.VertexShader.Program[4] = encF1(0x0EU, 0x10U, 0U, 0U, 0U);
        unsolvSub.Packet.VertexShader.Program[5] = encF1(0x13U, 1U, 0x10U, 0U, 0U);
        unsolvSub.Packet.VertexShader.Program[6] = encF1(0x0FU, 0x10U, 0U, 0U, 0U);
        unsolvSub.Packet.VertexShader.Program[7] = encF1(0x13U, 1U, 0x10U, 0U, 0U);
        unsolvSub.Packet.VertexShader.Program[8] = 0x22U << 26U;
        unsolvSub.Packet.VertexShader.Program[9] = 0x21U << 26U; // unreachable tail slot
        unsolvSub.Packet.VertexShader.ProgramWordCount = 10U;
        unsolvSub.Packet.VertexShader.FloatUniforms[93] = {0.0F, 1.0F, 2.0F, 3.0F};

        Sm3dlPicaVulkanShaderSourceCache unsolvCache;
        unsolvCache.MinimalPlan = true;
        unsolvCache.SkipTemporalProgram = true;
        for (uint32_t reload = 0U; reload < 20U; ++reload) {
            unsolvSub.Packet.VertexShader.Program[9] = (0x21U << 26U) | (reload + 1U);
            unsolvSub.Packet.VertexShader.FloatUniforms[10] = {static_cast<float>(reload), 0.0F, 0.0F, 0.0F};
            Sm3dlPicaVulkanDrawPlan plan;
            Require(BuildSm3dlPicaVulkanDrawPlan(unsolvSub, plan, &err, &unsolvCache), err);
            Require(plan.VertexShader.PrimaryColorAlphaProvenance.Kind == Kind::Unknown,
                    "Cause B: unsolvable shader must return Unknown across reloads");
        }
        Require(unsolvCache.VertexStructuralStates.size() == 20U &&
                    unsolvCache.PrimaryAlphaStates.size() == 1U,
                "Cause B: 20 unsolvable VS reloads must share 1 PrimaryAlphaStates entry");
        const auto& unsolvEntry = unsolvCache.PrimaryAlphaStates.begin()->second;
        Require(!unsolvEntry.EverSolved && unsolvEntry.UnknownMisses <= 4U,
                "Cause B: unsolvable shader must latch at <= 4 misses across all 20 reloads");

        // Copy/move lifecycle safety with populated PrimaryAlphaStates +
        // bound PrimaryAlphaState pointers (source destroyed before copy used).
        std::unique_ptr<Sm3dlPicaVulkanShaderSourceCache> copyOwner;
        {
            Sm3dlPicaVulkanShaderSourceCache src = cache;
            copyOwner = std::make_unique<Sm3dlPicaVulkanShaderSourceCache>(src);
            Sm3dlPicaVulkanShaderSourceCache assigned;
            assigned = *copyOwner;
            *copyOwner = std::move(assigned);
        }
        Sm3dlPicaVulkanDrawPlan postCopyPlan;
        Require(BuildSm3dlPicaVulkanDrawPlan(solvSub, postCopyPlan, &err, copyOwner.get()), err);
        Require(postCopyPlan.VertexShader.PrimaryColorAlphaProvenance.Kind == Kind::Uniform &&
                    postCopyPlan.VertexShader.PrimaryColorAlphaProvenance.UniformRow == 9U &&
                    copyOwner->PrimaryAlphaStates.size() == 1U,
                "Cause B: copied/moved cache must re-bind PrimaryAlphaState safely after source destruction");
    }
}

int main() {
    TestPlanBuildAllocations();
    TestResolvedFrameOutlivesItsBatch(true);
    TestResolvedFrameOutlivesItsBatch(false);
    TestDeferredMatchesSerial(true);
    TestDeferredMatchesSerial(false);
    TestSkippedAndFailedSlots();
    TestUnpublishedAndStoppedWorker();
    TestConcurrentBatches();
    TestPrecomputedAndMixedStrictIdentities();
    TestWholeBatchSwapAndFallback();
    TestMultiBatchLeadingSwapAndHudLinearPreservation();
    TestSkipStrictIdentitiesAndBoundedVertexFloatCopy();
    TestDeferredMetaTrackingAndCopyInvalidation();
    TestSmallVectorSpillAndFreshPlanAllocations();
    TestPredecodeBurstAndIncrementalPromptness();
    TestWave37PrimaryAlphaCacheClearQuadAndEarlyConstWProbe();
    TestWave38GuardedPrimaryAlphaCache();
    TestWave40OutOfLineShaderSourceCacheLifecycle();
    TestWave47CutoutPrepassWarmPackSources();
    TestPhase54BPrimaryAlphaCacheUnsolvableAndUsedBoolMask();
    TestPhase54CPrimaryAlphaGatingAndReloadPersistence();
    std::cout << "sm3dl_native_pica_deferred_plan_tests: ok\n";
    return 0;
}
