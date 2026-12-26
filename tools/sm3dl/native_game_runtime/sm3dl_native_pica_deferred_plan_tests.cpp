// Deferred PICA planning must produce exactly the plans of the serial build,
// whoever builds them (plan worker, render thread, dependency flush).
#include "sm3dl_native_pica_deferred_plan.h"
#include "fast/backends/pica_ab_cycle.h"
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
    TestDeferredMetaTrackingAndCopyInvalidation();
    TestSmallVectorSpillAndFreshPlanAllocations();
    TestPredecodeBurstAndIncrementalPromptness();
    std::cout << "sm3dl_native_pica_deferred_plan_tests: ok\n";
    return 0;
}
