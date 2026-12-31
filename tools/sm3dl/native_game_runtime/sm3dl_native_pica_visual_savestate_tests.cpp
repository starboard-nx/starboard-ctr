#include "sm3dl_native_pica_visual_savestate.h"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <string_view>

namespace {

[[noreturn]] void Fail(std::string_view message) {
    std::cerr << "sm3dl_native_pica_visual_savestate_tests: "
              << message << '\n';
    std::exit(1);
}

void Require(bool condition, std::string_view message) {
    if (!condition) Fail(message);
}

} // namespace

int main() {
    using namespace Sm3dlNativeGame;
    std::string error;
    Sm3dlPicaVulkanDrawPlan draw;
    draw.SubmissionId = 7U;
    draw.CommandListAddress = 0x20001000U;
    draw.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
    draw.Composition = {
        Sm3dlPicaCompositionLayer::TransparentWorld,
        Sm3dlPicaCompositionProvenance::NativeCmbDrawPass,
        0x0030F4D0U,
        1U,
    };
    draw.Composition.NativeProjectedShadow = true;
    draw.Composition.NativeActorGeometry = true;
    draw.Composition.NativeActorIdentity = 0x1409001234ULL;
    auto scenePoints = std::make_shared<Fast::Renderer3ds::PicaScenePointLights>();
    scenePoints->Count = 2;
    scenePoints->Lights[0] = {42, {3,5,7}, {1,.5F,.25F}, 0, 0};
    scenePoints->Lights[1] = {43, {-3,6,8}, {.25F,.5F,1}, 80, 1};
    draw.LightBinding.ScenePoints = scenePoints;
    auto sceneDirectionals = std::make_shared<Fast::Renderer3ds::PicaSceneDirectionalLights>();
    sceneDirectionals->Count = 2;
    sceneDirectionals->Lights[0] = {51, {0,1,0}, {.6F,.4F,.2F}, true};
    sceneDirectionals->Lights[1] = {52, {0,-1,0}, {.2F,.4F,.6F}, true};
    sceneDirectionals->WorldUp = {0, 0, 1};
    sceneDirectionals->ContinuityEpoch = 7;
    sceneDirectionals->ShadowCasterIdentity = 51;
    sceneDirectionals->ShadowStrength = 0.375F;
    draw.LightBinding.SceneDirectionals = sceneDirectionals;
    auto& pointLight = draw.LightBinding.Sources[2];
    pointLight.Kind = Fast::Renderer3ds::PicaNativeLightSource::Type::Point;
    pointLight.SourceIdentity = 42U;
    pointLight.PositionWorld = {3.0F, 5.0F, 7.0F};
    pointLight.UnattenuatedColor = {1.0F, 0.5F, 0.25F};
    pointLight.ReferenceColor = {0.5F, 0.25F, 0.125F};
    pointLight.Radius = 80.0F;
    draw.LightBinding.WorldToView = std::array<float, 16>{
        0,0,-1,0, 0,1,0,0, 1,0,0,0, -11,5,7,1};
    draw.VertexShader.StateKey = 11U;
    draw.VertexShader.Source = "vertex";
    draw.FragmentShader.StateKey = 13U;
    draw.FragmentShader.Source = "fragment";
    draw.FragmentFeatures.FogEnabled = true;
    draw.FragmentFeatures.FogFlip = true;
    draw.FragmentFeatures.FogMode = 5U;
    draw.FragmentFeatures.FragmentLightingEnabled = true;
    draw.FragmentFeatures.FragmentLighting.SchemaVersion =
        Sm3dl::Renderer::kPicaFragmentLightingLayoutSchemaVersion;
    draw.FragmentFeatures.FragmentLighting.ActiveLightCount = 2U;
    draw.FragmentFeatures.FragmentLighting.LightPermutation[0] = 3U;
    draw.FragmentFeatures.FragmentLighting.LightPermutation[1] = 5U;
    draw.FragmentFeatures.FragmentLighting.Lights[3].Directional = true;
    draw.FragmentFeatures.FragmentLighting.Lights[5]
        .SpotAttenuationEnabled = true;
    draw.FragmentFeatures.FragmentLighting.EnvironmentConfiguration = 5U;
    draw.FragmentFeatures.FragmentLighting.FresnelSelector = 2U;
    draw.FragmentFeatures.FragmentLighting.ShadowFactorEnabled = true;
    draw.FragmentFeatures.FragmentLighting.ShadowPrimary = true;
    draw.FragmentFeatures.FragmentLighting.LutSamplers[0].Input =
        Sm3dl::Renderer::PicaFragmentLightingLutInput::LightNormal;
    draw.FragmentFeatures.FragmentLighting.LutSamplers[0].Scale = 4.0F;
    draw.FragmentFeatures.FragmentLighting.LutSamplers[0].AbsoluteInput =
        false;
    draw.VertexCount = 3U;
    draw.GeometryIdentity = 17U;
    draw.GeometryContentVersion = 19U;
    draw.GeometryIdentityAvailable = true;
    draw.FragmentShader.Uniforms.TextureLodBias =
        {-1.0F, 0.5F, 1.25F, 0.0F};
    draw.FragmentShader.Uniforms.Lighting.Diffuse[3][2] = 0.75F;
    draw.FragmentShader.Uniforms.Lighting.Position[5][1] = -12.5F;
    draw.FragmentShader.Uniforms.Lighting.GlobalAmbient =
        {0.125F, 0.25F, 0.5F, 0.0F};
    draw.FragmentShader.Uniforms.ShadowTextureBias = 0x23456;
    draw.FragmentShader.Uniforms.ShadowOrthographic = 1;
    draw.FragmentShader.Uniforms.ShadowBiasConstant = 0.75F;
    draw.FragmentShader.Uniforms.ShadowBiasLinear = 0.125F;
    draw.FragmentShader.Uniforms.TevProgram.Stages[5] = {0x000E000E, 0x1001, 0x40004, 0x20002};
    draw.FragmentShader.Uniforms.TevProgram.Control[0] = 0xAB00;
    draw.FragmentShader.Uniforms.LightingProgram.Control = {8,4,3,15};
    draw.FragmentShader.Uniforms.LightingProgram.Luts[6] = {5,1,0.25F,1};
    draw.FragmentShader.Uniforms.FragmentControl = {0x10005,0x31,0,0};
    draw.FragmentShader.Uniforms.ProcTexProgram.Registers[1] = {1,2,3,4};
    draw.FragmentShader.Uniforms.ProcTexProgram.Lut[223] = {0x12345678,0x87654321,0xFEDCBA98,0x89ABCDEF};
    auto lightingLuts = std::make_shared<Sm3dlPicaLightingLutState>();
    lightingLuts->Entry(0U, 0U) = 0x00123ABCU;
    lightingLuts->Entry(23U, 255U) = 0x00FEDCBAU;
    lightingLuts->ContentHash =
        ComputeSm3dlPicaLightingLutContentHash(*lightingLuts);
    lightingLuts->ContentHashAvailable = true;
    draw.LightingLuts = lightingLuts;
    Sm3dlPicaVulkanTextureBinding texture;
    texture.Slot = 0U;
    texture.State.Enabled = true;
    texture.State.Width = 16U;
    texture.State.Height = 16U;
    texture.State.MipLinear = true;
    texture.State.LodBiasRaw = -256;
    texture.State.MinMipLevel = 1U;
    texture.State.MaxMipLevel = 1U;
    texture.NativeBytes.resize(1280U, 0x5AU);
    texture.CopyReferences = {
        {24U, 21U, 0x20005000U, 768U},
        {24U, 21U, 0x20005400U, 256U},
    };
    Require(ResolveSm3dlPicaTextureContentIdentity(texture, &error), error);
    draw.Textures.push_back(std::move(texture));
    Sm3dlPicaVisualFrame frame;
    frame.Sequence = 5U;
    frame.TopTransfer.CompletionId = 23U;
    frame.TopTransfer.OutputPhysicalAddress = 0x20002000U;
    frame.TopTransfer.Transfer.OutputAddress = 0x20002000U;
    frame.Draws.push_back(draw);
    frame.StrictDrawIdentities.push_back(29U);
    Sm3dlPicaDisplayTransferSubmission rawCopy;
    rawCopy.CompletionId = 24U;
    rawCopy.Transfer = {0x20003000U, 0x20004000U, 0x3C0U, 0x4003C0U, 12U, 768000U};
    frame.DisplayTransfers.push_back(rawCopy);

    Sm3dlPicaVisualReplayState state;
    state.Scheduler.Accumulator.NextSequence = 6U;
    state.Scheduler.Accumulator.PendingDraws.push_back(draw);
    state.Scheduler.SnapshotCompletions[{31U, 0x20002000U}] = 23U;
    state.Continuity.AcceptedDeltas = {0.125, 0.25};
    state.PreviousFrame = frame;
    state.LatestFrame = frame;
    state.LatestFrame->Sequence = 6U;
    state.LatestTransitionContinuous = true;
    state.DisplayTransfersByOutput[0x20002000U] = frame.TopTransfer;
    state.LastSelectedTopTransferCompletionId = 23U;
    state.LastSubmittedDrawId = 7U;

    std::vector<uint8_t> encoded;
    Require(EncodeSm3dlPicaVisualReplayState(state, encoded, &error), error);
    Sm3dlPicaVisualReplayState decoded;
    Require(DecodeSm3dlPicaVisualReplayState(encoded, decoded, &error), error);
    Require(decoded.Scheduler.Accumulator.PendingDraws[0].FragmentShader.Uniforms.TevProgram.Stages ==
                draw.FragmentShader.Uniforms.TevProgram.Stages &&
            decoded.Scheduler.Accumulator.PendingDraws[0].FragmentShader.Uniforms.TevProgram.Control ==
                draw.FragmentShader.Uniforms.TevProgram.Control, "TEV program lost in savestate round-trip");
    Require(decoded.Scheduler.Accumulator.PendingDraws[0].FragmentShader.Uniforms.LightingProgram ==
                draw.FragmentShader.Uniforms.LightingProgram &&
            decoded.Scheduler.Accumulator.PendingDraws[0].FragmentShader.Uniforms.FragmentControl ==
                draw.FragmentShader.Uniforms.FragmentControl, "lighting/fog/alpha program lost in savestate round-trip");
    Require(decoded.Scheduler.Accumulator.NextSequence == 6U &&
                decoded.Scheduler.Accumulator.PendingDraws[0].FragmentShader.Uniforms.ProcTexProgram.Registers ==
                    draw.FragmentShader.Uniforms.ProcTexProgram.Registers &&
                decoded.Scheduler.Accumulator.PendingDraws[0].FragmentShader.Uniforms.ProcTexProgram.Lut ==
                    draw.FragmentShader.Uniforms.ProcTexProgram.Lut &&
                decoded.Scheduler.Accumulator.PendingDraws.size() == 1U &&
                decoded.Scheduler.Accumulator.PendingDraws[0].SubmissionId ==
                    7U &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .CompositionDomain ==
                    Sm3dlPicaCompositionDomain::Scene &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .Composition.Layer ==
                    Sm3dlPicaCompositionLayer::TransparentWorld &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .Composition.Provenance ==
                    Sm3dlPicaCompositionProvenance::NativeCmbDrawPass &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .Composition.SourcePc == 0x0030F4D0U &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .Composition.NativeValue == 1U &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .Textures[0].State.MipLinear &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .Textures[0].State.LodBiasRaw == -256 &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .Textures[0].ResolvedNativeBytes().size() == 1280U &&
                !decoded.Scheduler.Accumulator.PendingDraws[0]
                        .Textures[0].NativeContentHashAvailable &&
                !decoded.Scheduler.Accumulator.PendingDraws[0]
                        .Textures[0].NativeBaseLevelContentHashAvailable &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .Textures[0].CopyReferences.size() == 2U &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .Textures[0].CopyReferences[0].CompletionId == 24U &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .Textures[0].CopyReferences[0]
                        .AfterDrawSubmissionId == 21U &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .Textures[0].CopyReferences[0].PhysicalAddress ==
                    0x20005000U &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .Textures[0].CopyReferences[0].ByteCount == 768U &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .Textures[0].CopyReferences[1].PhysicalAddress ==
                    0x20005400U &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .Textures[0].CopyReferences[1].ByteCount == 256U &&
                decoded.Scheduler.Accumulator.PendingDraws[0].LightBinding.Sources == draw.LightBinding.Sources &&
                decoded.Scheduler.Accumulator.PendingDraws[0].LightBinding.WorldToView == draw.LightBinding.WorldToView &&
                decoded.Scheduler.Accumulator.PendingDraws[0].Composition.NativeProjectedShadow &&
                decoded.Scheduler.Accumulator.PendingDraws[0].Composition.NativeActorGeometry &&
                decoded.Scheduler.Accumulator.PendingDraws[0].Composition.NativeActorIdentity ==
                    draw.Composition.NativeActorIdentity &&
                decoded.Scheduler.Accumulator.PendingDraws[0].LightBinding.ScenePoints &&
                *decoded.Scheduler.Accumulator.PendingDraws[0].LightBinding.ScenePoints == *scenePoints &&
                decoded.Scheduler.Accumulator.PendingDraws[0].LightBinding.SceneDirectionals &&
                *decoded.Scheduler.Accumulator.PendingDraws[0].LightBinding.SceneDirectionals == *sceneDirectionals &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .FragmentShader.Uniforms.TextureLodBias[2] == 1.25F &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .FragmentShader.Uniforms.Lighting.Diffuse[3][2] ==
                    0.75F &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .FragmentShader.Uniforms.Lighting.Position[5][1] ==
                    -12.5F &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .FragmentShader.Uniforms.Lighting.GlobalAmbient[2] ==
                    0.5F &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .FragmentShader.Uniforms.ShadowTextureBias ==
                    0x23456 &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .FragmentShader.Uniforms.ShadowOrthographic == 1 &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .FragmentShader.Uniforms.ShadowBiasConstant == 0.75F &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .FragmentShader.Uniforms.ShadowBiasLinear == 0.125F &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .FragmentFeatures.FogEnabled &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .FragmentFeatures.FogFlip &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .FragmentFeatures.FogMode == 5U &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .FragmentFeatures.FragmentLighting ==
                    draw.FragmentFeatures.FragmentLighting &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                    .FragmentFeatures.FragmentLighting.Valid() &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .LightingLuts != nullptr &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .LightingLuts->Entry(0U, 0U) == 0x00123ABCU &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .LightingLuts->Entry(23U, 255U) == 0x00FEDCBAU &&
                decoded.Scheduler.Accumulator.PendingDraws[0]
                        .LightingLuts->ContentHash ==
                    lightingLuts->ContentHash &&
                decoded.Scheduler.SnapshotCompletions.size() == 1U &&
                decoded.Continuity.AcceptedDeltas ==
                    std::vector<double>({0.125, 0.25}) &&
                decoded.PreviousFrame.has_value() &&
                decoded.LatestFrame.has_value() &&
                decoded.PreviousFrame->Sequence == 5U &&
                decoded.LatestFrame->Sequence == 6U &&
                decoded.LatestTransitionContinuous &&
                decoded.DisplayTransfersByOutput.size() == 1U &&
                decoded.LastSelectedTopTransferCompletionId == 23U &&
                decoded.LastSubmittedDrawId == 7U,
            "visual replay state did not round-trip");
    Require(decoded.LatestFrame->DisplayTransfers.size() == 1 &&
                decoded.LatestFrame->DisplayTransfers[0].Transfer.TextureCopyBytes == 768000U &&
                decoded.LatestFrame->DisplayTransfers[0].Transfer.OutputSize == 0x4003C0U,
            "raw copy operation lost its fields on savestate round-trip");
    {
        // A raw copy still pending in the ordered replay state owes the guest
        // one PPF completion. That obligation must survive save and restore and
        // be discharged by the dependency boundary, never by host-local state
        // (issue 49: the guest otherwise waits forever on a frozen frame).
        Sm3dlPicaVisualReplayState pending = state;
        pending.Scheduler.Accumulator.PendingDisplayTransfers = {rawCopy};
        std::vector<uint8_t> pendingEncoded;
        Require(EncodeSm3dlPicaVisualReplayState(pending, pendingEncoded, &error), error);
        Sm3dlPicaVisualReplayState pendingDecoded;
        Require(DecodeSm3dlPicaVisualReplayState(pendingEncoded, pendingDecoded, &error), error);
        Require(pendingDecoded.Scheduler.Accumulator.PendingDisplayTransfers.size() == 1U,
                "a pending raw copy was dropped by the savestate round-trip");
        Sm3dlPicaPresentationScheduler scheduler;
        Require(scheduler.RestoreState(std::move(pendingDecoded.Scheduler)),
                "the restored scheduler rejected a pending raw copy");
        Require(scheduler.HasPendingRawCopyCompletion(),
                "a restored pending raw copy stopped owing its guest completion");
        Sm3dlPicaVisualFrameViewSample dependencyWork;
        Require(scheduler.ViewDependencyWork(dependencyWork) &&
                    dependencyWork.DisplayTransfers.size() == 1U &&
                    dependencyWork.DisplayTransfers[0].CompletionId == rawCopy.CompletionId &&
                    dependencyWork.DisplayTransfers[0].SignalInterrupt &&
                    dependencyWork.DisplayTransfers[0].Transfer.TextureCopyBytes ==
                        rawCopy.Transfer.TextureCopyBytes,
                "the restored dependency boundary lost its native copy");
        Require(scheduler.HasPendingRawCopyCompletion(),
                "viewing a dependency discharged an unexecuted guest completion");
    }
    Require(decoded.Scheduler.Accumulator.PendingDraws[0].LightingLuts ==
                decoded.PreviousFrame->Draws[0].LightingLuts &&
                decoded.PreviousFrame->Draws[0].LightingLuts ==
                    decoded.LatestFrame->Draws[0].LightingLuts,
            "visual replay duplicated shared lighting LUT state");
    const auto restoredPoints = decoded.PreviousFrame->Draws[0].LightBinding.ScenePoints;
    Require(restoredPoints && restoredPoints == decoded.LatestFrame->Draws[0].LightBinding.ScenePoints &&
                restoredPoints == decoded.Scheduler.Accumulator.PendingDraws[0].LightBinding.ScenePoints,
            "restoring shared scene lighting duplicated its immutable native-frame snapshot");
    const auto restoredDirectionals = decoded.PreviousFrame->Draws[0].LightBinding.SceneDirectionals;
    Require(restoredDirectionals && restoredDirectionals == decoded.LatestFrame->Draws[0].LightBinding.SceneDirectionals &&
                restoredDirectionals == decoded.Scheduler.Accumulator.PendingDraws[0].LightBinding.SceneDirectionals,
            "restored native environment lost its shared geometry-synchronous snapshot");
    encoded.pop_back();
    Require(!DecodeSm3dlPicaVisualReplayState(encoded, decoded, &error),
            "truncated visual replay state was accepted");
    {
        // Verify BottomDisplayTransferNeeded=false skips unused secondary
        // display transfers (clearing stale snapshot entries) and present=true
        // notifies the backend to discard superseded post-present snapshots.
        struct MinimalBackend final : Sm3dl::Renderer::PicaRenderBackend {
            bool SubmitPicaDraw(const Sm3dl::Renderer::PicaDrawView&, std::string*) override {
                ++Draws;
                return true;
            }
            bool SubmitPicaDisplayTransfer(
                const Sm3dl::Renderer::PicaDisplayTransferView& transfer, std::string*) override {
                Transfers.push_back(
                    (transfer.Present ? "present:" : "transfer:") +
                    std::to_string(transfer.CompletionId));
                return true;
            }
            bool ClearPicaRenderTarget(uint64_t, uint32_t, std::string*) override { return true; }
            void DiscardSupersededPrimarySnapshot(uint64_t ns, uint32_t addr) noexcept override {
                ++DiscardCalls;
                LastDiscardNs = ns;
                LastDiscardAddr = addr;
            }
            bool SubmitPicaMemoryFill(const Sm3dl::Renderer::PicaMemoryFillView&, std::string*) override {
                return true;
            }
            uint64_t Draws = 0;
            uint64_t DiscardCalls = 0;
            uint64_t LastDiscardNs = 0;
            uint32_t LastDiscardAddr = 0;
            std::vector<std::string> Transfers;
        } backend;

        Sm3dlPicaPresentationScheduler sched;
        auto drawA = draw;
        drawA.SubmissionId = 101U;
        drawA.State.Framebuffer.ColorPhysicalAddress = 0x18000000U;
        drawA.State.Framebuffer.Width = 240U;
        drawA.State.Framebuffer.Height = 400U;
        auto drawB = drawA;
        drawB.SubmissionId = 102U;
        Sm3dlPicaDisplayTransferSubmission bottomXfer;
        bottomXfer.CompletionId = 201U;
        bottomXfer.AfterDrawSubmissionId = drawA.SubmissionId;
        bottomXfer.InputPhysicalAddress = 0x18000000U;
        bottomXfer.OutputPhysicalAddress = 0x1835DC00U;
        bottomXfer.Transfer.InputSize = 240U | (320U << 16U);
        bottomXfer.Transfer.OutputSize = 240U | (320U << 16U);
        bottomXfer.SignalInterrupt = true;
        auto topXfer = bottomXfer;
        topXfer.CompletionId = 202U;
        topXfer.AfterDrawSubmissionId = drawB.SubmissionId;
        topXfer.OutputPhysicalAddress = 0x1802EE00U;
        topXfer.Transfer.InputSize = 240U | (400U << 16U);
        topXfer.Transfer.OutputSize = 240U | (400U << 16U);
        sched.Capture(drawA);
        sched.Capture(bottomXfer);
        sched.Capture(drawB);
        sched.Capture(topXfer);
        auto frame = sched.FinishFrame(topXfer);
        Require(frame.has_value(), "secondary transfer skip fixture failed to close frame");
        Sm3dlPicaVisualFrameViewSample sample;
        Require(ViewSm3dlPicaVisualFrame(*frame, sample), "secondary transfer skip sample missing");

        sched.SetBottomDisplayTransferNeeded(true);
        sched.BeginPresentation(1U);
        Require(sched.Execute(backend, sample, 2U, Sm3dlPicaPresentationExecutionKind::CurrentFrame, true, &error),
                error);
        Require(sched.HasSnapshot(bottomXfer, 2U) && sched.HasSnapshot(topXfer, 2U) &&
                    sched.HasFreshNonPrimaryOutput(bottomXfer.OutputPhysicalAddress) &&
                    sched.FreshNonPrimaryTransferCount() == 1U &&
                    backend.Transfers == std::vector<std::string>({"transfer:201", "transfer:202", "present:202"}) &&
                    backend.DiscardCalls == 1U && backend.LastDiscardNs == 2U &&
                    backend.LastDiscardAddr == 0x18000000U,
                "needed bottom transfer must execute and present=true must discard superseded primary snapshot");

        backend.Transfers.clear();
        sched.SetBottomDisplayTransferNeeded(false);
        sched.BeginPresentation(2U);
        Require(sched.Execute(backend, sample, 2U, Sm3dlPicaPresentationExecutionKind::CurrentFrame, true, &error),
                error);
        Require(!sched.HasSnapshot(bottomXfer, 2U) && !sched.LatestSnapshotCompletion(bottomXfer, 2U).has_value() &&
                    !sched.HasFreshNonPrimaryOutput(bottomXfer.OutputPhysicalAddress) &&
                    sched.FreshNonPrimaryTransferCount() == 0U &&
                    sched.HasSnapshot(topXfer, 2U) &&
                    backend.Transfers == std::vector<std::string>({"transfer:202", "present:202"}) &&
                    backend.DiscardCalls == 2U,
                "unneeded secondary transfer must be skipped and stale snapshot cleared");

        backend.Transfers.clear();
        sched.BeginPresentation(3U);
        Require(sched.Execute(backend, sample, 2U, Sm3dlPicaPresentationExecutionKind::DependencyFlush, false, &error),
                error);
        Require(sched.HasSnapshot(bottomXfer, 2U) &&
                    !sched.HasFreshNonPrimaryOutput(bottomXfer.OutputPhysicalAddress) &&
                    sched.FreshNonPrimaryTransferCount() == 0U &&
                    backend.DiscardCalls == 2U,
                "DependencyFlush must still run secondary transfers without marking presentation freshness or discarding primary snapshots");

        // Held (SetBottomDisplayHeld): the secondary transfer is left out and
        // the snapshot it already has stays; with none yet it runs once.
        const auto heldCompletion = sched.LatestSnapshotCompletion(bottomXfer, 2U);
        backend.Transfers.clear();
        sched.SetBottomDisplayTransferNeeded(true);
        sched.SetBottomDisplayHeld(true);
        sched.BeginPresentation(4U);
        Require(sched.Execute(backend, sample, 2U, Sm3dlPicaPresentationExecutionKind::CurrentFrame, true, &error),
                error);
        Require(heldCompletion.has_value() && sched.LatestSnapshotCompletion(bottomXfer, 2U) == heldCompletion &&
                    backend.Transfers == std::vector<std::string>({"transfer:202", "present:202"}),
                "a held secondary transfer must be left out and keep its snapshot");
        sched.SetBottomDisplayTransferNeeded(false);
        sched.BeginPresentation(5U);
        Require(sched.Execute(backend, sample, 2U, Sm3dlPicaPresentationExecutionKind::CurrentFrame, true, &error),
                error);
        Require(!sched.HasSnapshot(bottomXfer, 2U), "an unneeded lower display drops its snapshot even while held");
        backend.Transfers.clear();
        sched.SetBottomDisplayTransferNeeded(true);
        sched.BeginPresentation(6U);
        Require(sched.Execute(backend, sample, 2U, Sm3dlPicaPresentationExecutionKind::CurrentFrame, true, &error),
                error);
        Require(sched.HasSnapshot(bottomXfer, 2U) &&
                    sched.HasFreshNonPrimaryOutput(bottomXfer.OutputPhysicalAddress) &&
                    sched.FreshNonPrimaryTransferCount() == 1U &&
                    sched.LatestNonPrimaryTransfer(2U).has_value() &&
                    sched.LatestNonPrimaryTransfer(2U)->CompletionId == 201U &&
                    backend.Transfers == std::vector<std::string>({"transfer:201", "transfer:202", "present:202"}),
                "a held lower display with no snapshot still gets its first one");
        sched.SetBottomDisplayHeld(false);

        // Triple-buffered lower display monotonicity: after executing B0 (201),
        // B1 (203), and B2 (205), LatestNonPrimaryTransfer must track the newest
        // executed lower output (B2 = 205) so presenting an older slot (B0 = 201)
        // never steps backwards in time, and purging non-primary snapshots clears it.
        {
            auto b1 = bottomXfer;
            b1.OutputPhysicalAddress = 0x18383400U;
            b1.CompletionId = 203U;
            auto top2 = topXfer;
            top2.CompletionId = 204U;
            Sm3dlPicaVisualFrame f2{};
            f2.Sequence = 2U;
            f2.Draws.push_back(drawA);
            f2.Draws.push_back(drawB);
            f2.DisplayTransfers.push_back(b1);
            f2.DisplayTransfers.push_back(top2);
            f2.TopTransfer = top2;
            Sm3dlPicaVisualFrameViewSample s2;
            Require(ViewSm3dlPicaVisualFrame(f2, s2), "view f2");
            sched.BeginPresentation(7U);
            Require(sched.Execute(backend, s2, 2U, Sm3dlPicaPresentationExecutionKind::CurrentFrame, true, &error),
                    error);
            const auto latest = sched.LatestNonPrimaryTransfer(2U);
            const auto b0Cid = sched.LatestSnapshotCompletion(bottomXfer, 2U);
            Require(latest.has_value() && latest->OutputPhysicalAddress == 0x18383400U &&
                        latest->CompletionId == 203U && b0Cid.has_value() && *b0Cid == 201U &&
                        latest->CompletionId > *b0Cid,
                    "LatestNonPrimaryTransfer must stay ahead of older triple-buffered lower slot");
            sched.SetBottomDisplayTransferNeeded(false);
            sched.BeginPresentation(8U);
            Require(sched.Execute(backend, s2, 2U, Sm3dlPicaPresentationExecutionKind::CurrentFrame, true, &error),
                    error);
            Require(!sched.LatestNonPrimaryTransfer(2U).has_value(),
                    "purging non-primary snapshots must clear LatestNonPrimaryTransfer");
            sched.SetBottomDisplayTransferNeeded(true);

            // Non-primary 240x400 linear upper LCD transfers (e.g. auxiliary/other-buffer
            // SM3DL top transfers not read by any draw) must be skipped during presentation
            // so they never allocate rogue DisplayImages that shadow 60 FPS direct scanout,
            // whereas tiled dontSwizzle copies must still execute.
            auto auxUpper = topXfer;
            auxUpper.CompletionId = 220U;
            auxUpper.OutputPhysicalAddress = 0x20803D90U;
            auxUpper.Transfer.Flags = 0x00002000U;
            auto tiledCopy = topXfer;
            tiledCopy.CompletionId = 221U;
            tiledCopy.OutputPhysicalAddress = 0x20904000U;
            tiledCopy.Transfer.Flags = 0x00002020U; // dontSwizzle
            auto mainUpper = topXfer;
            mainUpper.CompletionId = 222U;
            mainUpper.OutputPhysicalAddress = 0x20832BA0U;
            mainUpper.Transfer.Flags = 0x00002000U;
            Sm3dlPicaVisualFrame fAux{};
            fAux.Sequence = 3U;
            fAux.Draws.push_back(drawA);
            fAux.DisplayTransfers.push_back(auxUpper);
            fAux.DisplayTransfers.push_back(tiledCopy);
            fAux.DisplayTransfers.push_back(mainUpper);
            fAux.TopTransfer = mainUpper;
            Sm3dlPicaVisualFrameViewSample sAux;
            Require(ViewSm3dlPicaVisualFrame(fAux, sAux), "view fAux");
            sched.SetBottomDisplayTransferNeeded(false);
            sched.BeginPresentation(9U);
            Require(sched.Execute(backend, sAux, 2U, Sm3dlPicaPresentationExecutionKind::CurrentFrame, true, &error),
                    error);
            Require(!sched.HasSnapshot(auxUpper, 2U) &&
                        sched.HasSnapshot(tiledCopy, 2U) &&
                        sched.HasSnapshot(mainUpper, 2U),
                    "non-primary linear upper LCD transfer must be skipped while tiled copy and primary upper run");
            sched.SetBottomDisplayTransferNeeded(true);
        }

        // Verify CompleteDeferredDependencyWork discharges PPF obligations
        // without marking DependencyExecutedThroughDraw so single-pass deko3d
        // presentation executes the entire frame + raw copy once in ns 2.
        Sm3dlPicaPresentationScheduler deferredSched;
        auto rawCopyXfer = bottomXfer;
        rawCopyXfer.CompletionId = 301U;
        rawCopyXfer.AfterDrawSubmissionId = drawA.SubmissionId;
        rawCopyXfer.Transfer.TextureCopyBytes = 768000U;
        rawCopyXfer.SignalInterrupt = true;
        deferredSched.Capture(drawA);
        deferredSched.Capture(rawCopyXfer);
        Sm3dlPicaVisualFrameViewSample depSample;
        Require(deferredSched.HasPendingRawCopyCompletion() &&
                    deferredSched.ViewDependencyWork(depSample) &&
                    depSample.DisplayTransfers.size() == 1U,
                "deferred raw copy must surface pending dependency work");
        deferredSched.CompleteDeferredDependencyWork();
        Require(!deferredSched.HasPendingRawCopyCompletion() &&
                    !deferredSched.ViewDependencyWork(depSample),
                "CompleteDeferredDependencyWork must discharge PPF obligation");
        deferredSched.Capture(drawB);
        auto topAfterCopy = topXfer;
        topAfterCopy.CompletionId = 302U;
        deferredSched.Capture(topAfterCopy);
        auto deferredFrame = deferredSched.FinishFrame(topAfterCopy);
        Require(deferredFrame.has_value() &&
                    !deferredFrame->DependencyExecutedThroughDraw.has_value() &&
                    deferredFrame->DependencyExecutedTransfers == 0U &&
                    deferredFrame->Draws.size() == 2U,
                "CompleteDeferredDependencyWork must leave full frame unskipped");
        Sm3dlPicaVisualFrameViewSample presSample;
        Require(ViewSm3dlPicaVisualFrame(*deferredFrame, presSample, true) &&
                    presSample.Draws.size() == 2U &&
                    presSample.DisplayTransfers.size() == 2U,
                "skipCompletedDependencies view must retain full frame after deferred completion");
        backend.Transfers.clear();
        deferredSched.BeginPresentation(10U);
        Require(deferredSched.Execute(backend, presSample, 2U,
                    Sm3dlPicaPresentationExecutionKind::CurrentFrame, true, &error),
                error);
        Require(deferredSched.HasSnapshot(rawCopyXfer, 2U) &&
                    deferredSched.HasSnapshot(topAfterCopy, 2U) &&
                    backend.Transfers == std::vector<std::string>({"transfer:301", "transfer:302", "present:302"}),
                "single-pass presentation must capture raw copy once in ns 2");

        // Verify ViewUnexecutedDisplayTransferWork exposes plain LCD transfers
        // for lazy CPU readback without discharging later raw copy producers.
        {
            Sm3dlPicaPresentationScheduler plainSched;
            plainSched.BeginPresentation(11U);
            auto plainDraw1 = drawA;
            plainDraw1.SubmissionId = 41U;
            auto plainDraw2 = drawB;
            plainDraw2.SubmissionId = 42U;
            auto plainLcd = topXfer;
            plainLcd.CompletionId = 401U;
            plainLcd.AfterDrawSubmissionId = plainDraw1.SubmissionId;
            plainLcd.SignalInterrupt = false;
            auto laterRaw = rawCopyXfer;
            laterRaw.CompletionId = 402U;
            laterRaw.AfterDrawSubmissionId = plainDraw2.SubmissionId;
            laterRaw.SignalInterrupt = true;
            plainSched.Capture(plainDraw1);
            plainSched.Capture(plainLcd);
            plainSched.Capture(plainDraw2);
            plainSched.Capture(laterRaw);

            Sm3dlPicaVisualFrameViewSample plainSample;
            Require(!plainSched.ViewUnexecutedRawCopyWork(plainLcd.CompletionId, plainSample),
                    "ViewUnexecutedRawCopyWork must not match plain LCD transfers");
            Require(plainSched.ViewUnexecutedDisplayTransferWork(plainLcd.CompletionId, plainSample) &&
                        plainSample.Draws.size() == 1U &&
                        plainSample.Draws[0].BasePlan->SubmissionId == plainDraw1.SubmissionId &&
                        plainSample.DisplayTransfers.size() == 1U &&
                        plainSample.DisplayTransfers[0].CompletionId == plainLcd.CompletionId,
                    "ViewUnexecutedDisplayTransferWork must expose plain LCD transfer prefix");
            backend.Transfers.clear();
            Require(plainSched.Execute(backend, plainSample, 1U,
                        Sm3dlPicaPresentationExecutionKind::DependencyFlush,
                        false, &error),
                    error);
            Require(plainSched.HasSnapshot(plainLcd, 1U) &&
                        plainSched.ViewUnexecutedRawCopyWork(laterRaw.CompletionId, plainSample) &&
                        plainSample.Draws.size() == 2U,
                    "plain LCD DependencyFlush with zero raw copies must preserve later raw copy work");
        }
    }
    std::cout << "sm3dl_native_pica_visual_savestate_tests: ok\n";
    return 0;
}
