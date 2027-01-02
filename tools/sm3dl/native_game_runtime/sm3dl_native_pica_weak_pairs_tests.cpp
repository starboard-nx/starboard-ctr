// In-between pictures of the NW4C titles (Super Mario 3D Land): which draws
// blend their uniforms between two game steps (sm3dl_native_pica_visual_frame.cpp,
// WeakPairPolicy and its predicates), and the lead mode (config/fps60_lead).
//
// Two guest frames with one draw of each kind; uniform row 10 stands for a
// draw's own data (a model matrix, a particle's position) and row 0x5A for a
// camera row. Policy 1 (the default):
//   - a model draw of the 3D scene blends both;
//   - the effect system's particle program (3D, at most 3 inputs, MOVA)
//     takes the newer step's own rows and blends only the camera rows;
//   - a draw that tests stencil (shadows) blends both when it is paired by
//     identity (config/interp_stencil, on by default); with the cycle's bit
//     kStencil it is treated like a particle draw;
//   - a draw of the 2D layer (no projection rows) takes the newer step's
//     values unchanged.
// Shadow volumes (equal stencil draws) pair by their place in the world
// (config/interp_stencil_place), not by their order.
// Particle blend (bit kParticles): a particle draw paired by identity whose
// rows changed by less than a quarter of their size blends them; one whose
// rows changed more (a particle started or ended) keeps the weak rule.
// Lead mode (the comparison cycle's bit kLead turned on here): the step
// picture is the newer step itself, and the in-between picture extrapolates
// the model-view rows half a step beyond it while other rows keep the newer
// step's values.
#include "sm3dl_native_pica_visual_frame.h"
#include "fast/renderer3ds/pica_vertex_temporal_policy.h"
#include "fast/backends/pica_ab_cycle.h"

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace Sm3dlNativeGame;

constexpr uint32_t kTopColor = 0x18000000U;
constexpr size_t kOwnRow = 10U;
constexpr size_t kCameraRow = 0x5AU;
constexpr size_t kModelViewRow = 4U; // first row of the model-view group in the lead test

int gFailures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("%s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    if (!condition) ++gFailures;
}

bool Near(float a, float b, float tol = 1.0e-4F) {
    return std::fabs(a - b) < tol;
}

std::shared_ptr<Sm3dlPicaTemporalVertexProgram> Program(bool worldProjection, bool addressRegister) {
    auto program = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
    program->UsesWorldProjectionRows = worldProjection;
    program->UsesAddressRegister = addressRegister;
    program->AffineLayout.ModelView.FirstUniform = static_cast<uint8_t>(kModelViewRow);
    program->AffineLayout.ModelView.MatrixCount = 1U;
    return program;
}

struct Kind {
    const char* Name;
    std::shared_ptr<Sm3dlPicaTemporalVertexProgram> TemporalProgram;
    uint8_t Attributes;
    bool Stencil;
};

Sm3dlPicaVulkanDrawPlan Draw(uint64_t submission, uint64_t key, const Kind& kind, float own, float camera,
                             float modelView) {
    Sm3dlPicaVulkanDrawPlan plan;
    plan.SubmissionId = submission;
    plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
    plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
    plan.VertexShader.StateKey = key;
    plan.FragmentShader.StateKey = key + 1000U;
    plan.VertexShader.TemporalProgram = kind.TemporalProgram;
    plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
    plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
    plan.State.Framebuffer.Width = 240U;
    plan.State.Framebuffer.Height = 400U;
    plan.State.Viewport.HalfWidth = 120.0F;
    plan.State.Viewport.HalfHeight = 200.0F;
    plan.State.Viewport.DepthRange = 1.0F;
    plan.State.VertexInput.AttributeCount = kind.Attributes;
    plan.State.OutputMerger.Stencil.Enabled = kind.Stencil;
    plan.VertexCount = static_cast<uint32_t>(30U + key);
    auto& u = plan.VertexShader.Uniforms;
    u.Floats[kOwnRow] = {own, 0.0F, 0.0F, 1.0F};
    u.Floats[kCameraRow] = {camera, 0.0F, 0.0F, 1.0F};
    u.Floats[kModelViewRow] = {modelView, 0.0F, 0.0F, 0.0F};
    u.Floats[kModelViewRow + 1U] = {0.0F, 1.0F, 0.0F, 0.0F};
    u.Floats[kModelViewRow + 2U] = {0.0F, 0.0F, 1.0F, 0.0F};
    return plan;
}

// The sampled value of a row of draw `index` (the plan's own value when the
// sample did not override the uniforms).
float Row(const Sm3dlPicaVisualFrameViewSample& sample, size_t index, size_t row) {
    const auto& view = sample.Draws[index];
    const auto& floats = view.VertexUniforms ? view.VertexUniforms->Floats : view.BasePlan->VertexShader.Uniforms.Floats;
    return floats[row][0];
}


// Wave H6A-3: Bug A (NW4C c3..c5 stencil shadow volume stale foreign c90..c92
// teleport & front/back delta synchronization), Bug B-4 (NW4C CameraMatchedDraws),
// and Bug D (narrow unique untiled 8x64 gradient quad UV & tex-row interpolation).
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void TestWaveH6A3StencilCameraAndGradient() {
    SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
    SetSm3dlPicaVisualWeakPairPolicy(1);

    const auto f1Enc = [](uint32_t op, uint32_t dst, uint32_t addrReg,
                          uint32_t src1, uint32_t src2, uint32_t swiz) -> uint32_t {
        return (op << 26U) | (dst << 21U) | ((addrReg & 3U) << 19U) |
               (src1 << 12U) | (src2 << 7U) | swiz;
    };
    const auto swizEnc = [](uint32_t mask) -> uint32_t {
        return (mask & 0xFU) | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
    };
    constexpr uint32_t kOpDp4 = 0x02U;
    constexpr uint32_t kOpEnd = 0x22U;

    auto swiz = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
        swizEnc(0xFU), swizEnc(0x8U), swizEnc(0x4U), swizEnc(0x2U), swizEnc(0x1U),
    });
    auto worldCamWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
        f1Enc(kOpDp4, 16U, 0U, 32U + 25U, 0U, 1U),
        f1Enc(kOpDp4, 16U, 0U, 32U + 26U, 0U, 2U),
        f1Enc(kOpDp4, 16U, 0U, 32U + 27U, 0U, 3U),
        f1Enc(kOpDp4, 17U, 0U, 32U + 0x5AU, 16U, 1U),
        f1Enc(kOpDp4, 17U, 0U, 32U + 0x5BU, 16U, 2U),
        f1Enc(kOpDp4, 17U, 0U, 32U + 0x5CU, 16U, 3U),
        f1Enc(kOpDp4, 0U, 0U, 32U + 0x56U, 17U, 1U),
        f1Enc(kOpDp4, 0U, 0U, 32U + 0x57U, 17U, 2U),
        f1Enc(kOpDp4, 0U, 0U, 32U + 0x58U, 17U, 3U),
        f1Enc(kOpDp4, 0U, 0U, 32U + 0x59U, 17U, 4U),
        kOpEnd << 26U,
    });
    auto worldCamProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
    worldCamProg->InstanceId = 0x6A3A0001ULL;
    worldCamProg->UsesWorldProjectionRows = true;
    worldCamProg->ProgramWords = worldCamWords;
    worldCamProg->SwizzleWords = swiz;

    auto shadowC3C5Words = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
        f1Enc(kOpDp4, 16U, 0U, 32U + 3U, 0U, 1U),
        f1Enc(kOpDp4, 16U, 0U, 32U + 4U, 0U, 2U),
        f1Enc(kOpDp4, 16U, 0U, 32U + 5U, 0U, 3U),
        f1Enc(kOpDp4, 0U, 0U, 32U + 0x56U, 16U, 1U),
        f1Enc(kOpDp4, 0U, 0U, 32U + 0x57U, 16U, 2U),
        f1Enc(kOpDp4, 0U, 0U, 32U + 0x58U, 16U, 3U),
        f1Enc(kOpDp4, 0U, 0U, 32U + 0x59U, 16U, 4U),
        kOpEnd << 26U,
    });
    auto shadowC3C5Prog = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
    shadowC3C5Prog->InstanceId = 0x6A3A0002ULL;
    shadowC3C5Prog->UsesWorldProjectionRows = true;
    shadowC3C5Prog->ProgramWords = shadowC3C5Words;
    shadowC3C5Prog->SwizzleWords = swiz;

    const std::array<std::array<float, 4>, 4> perspProj{{
        {0.0F, 2.4F, 0.0F, 0.0F},
        {-1.44F, 0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, -1.001001F, -10.01001F},
        {0.0F, 0.0F, -1.0F, 0.0F},
    }};

    const auto makeWorldCamDraw = [&](uint64_t subId, uint32_t idx, float camTx, float camYawDeg,
                                      uint8_t widePlacement, bool blended, bool stencil) {
        Sm3dlPicaVulkanDrawPlan plan;
        plan.SubmissionId = subId;
        plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
        plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
        plan.Composition.TemporalIdentity = {710U + idx, 0x7100U + idx, 0x7200U, 1U, 1U};
        plan.VertexShader.StateKey = 0x6A3A1001ULL;
        plan.FragmentShader.StateKey = 0x6A3A1002ULL;
        plan.VertexShader.TemporalProgram = worldCamProg;
        plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
        plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
        plan.State.Framebuffer.Width = 240U;
        plan.State.Framebuffer.Height = 400U;
        plan.State.Viewport.HalfWidth = 120.0F;
        plan.State.Viewport.HalfHeight = 200.0F;
        plan.State.Viewport.DepthRange = 1.0F;
        plan.State.Viewport.WidePlacement = widePlacement;
        plan.State.OutputMerger.ColorWriteMask = 0xFU;
        plan.State.OutputMerger.Blend.Enabled = blended;
        plan.State.OutputMerger.Depth.TestEnabled = true;
        plan.State.OutputMerger.Depth.WriteEnabled = !blended;
        plan.State.OutputMerger.Depth.Compare = Sm3dlPicaCompareFunction::Less;
        plan.State.OutputMerger.Stencil.Enabled = stencil;
        plan.VertexCount = 30U + idx;
        const float rad = camYawDeg * 3.14159265358979323846F / 180.0F;
        const float c = std::cos(rad);
        const float s = std::sin(rad);
        auto& f = plan.VertexShader.Uniforms.Floats;
        f[25] = {1.0F, 0.0F, 0.0F, 0.0F};
        f[26] = {0.0F, 1.0F, 0.0F, 0.0F};
        f[27] = {0.0F, 0.0F, 1.0F, 0.0F};
        for (size_t r = 0U; r < 4U; ++r) f[0x56U + r] = perspProj[r];
        f[0x5AU] = {c, 0.0F, s, camTx};
        f[0x5BU] = {0.0F, 1.0F, 0.0F, 0.0F};
        f[0x5CU] = {-s, 0.0F, c, -20.0F};
        return plan;
    };

    const auto makeStencilC3C5Draw = [&](uint64_t subId, bool frontFace, float vmTx, float vmTy,
                                         float staleCamTx, float staleCamTy, size_t vbBytes) {
        Sm3dlPicaVulkanDrawPlan plan;
        plan.SubmissionId = subId;
        plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
        plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
        plan.VertexShader.StateKey = 0x6A3A2001ULL;
        plan.FragmentShader.StateKey = 0x6A3A2002ULL;
        plan.VertexShader.TemporalProgram = shadowC3C5Prog;
        plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
        plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
        plan.State.Framebuffer.Width = 240U;
        plan.State.Framebuffer.Height = 400U;
        plan.State.Viewport.HalfWidth = 120.0F;
        plan.State.Viewport.HalfHeight = 200.0F;
        plan.State.Viewport.DepthRange = 1.0F;
        plan.State.CullMode = frontFace ? Sm3dlPicaCullMode::KeepClockwise
                                        : Sm3dlPicaCullMode::KeepCounterClockwise;
        plan.State.OutputMerger.ColorWriteMask = 0U;
        plan.State.OutputMerger.Depth.TestEnabled = true;
        plan.State.OutputMerger.Depth.WriteEnabled = false;
        plan.State.OutputMerger.Stencil.Enabled = true;
        plan.State.OutputMerger.Stencil.WriteMask = 0xFFU;
        plan.State.OutputMerger.Stencil.Pass = frontFace ? Sm3dlPicaStencilAction::IncrementWrap
                                                         : Sm3dlPicaStencilAction::DecrementWrap;
        Sm3dlPicaVulkanVertexBinding vb;
        vb.Binding = 0U;
        vb.ByteStride = 12U;
        vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
        vb.SourcePhysicalAddress = 0x18600000U;
        vb.Bytes.assign(vbBytes, 0x11U);
        plan.VertexBindings.push_back(std::move(vb));
        plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 0U});
        plan.VertexCount = 36U;
        auto& f = plan.VertexShader.Uniforms.Floats;
        f[3] = {1.0F, 0.0F, 0.0F, vmTx};
        f[4] = {0.0F, 1.0F, 0.0F, vmTy};
        f[5] = {0.0F, 0.0F, 1.0F, -20.0F};
        for (size_t r = 0U; r < 4U; ++r) f[0x56U + r] = perspProj[r];
        f[0x5AU] = {1.0F, 0.0F, 0.0F, staleCamTx};
        f[0x5BU] = {0.0F, 1.0F, 0.0F, staleCamTy};
        f[0x5CU] = {0.0F, 0.0F, 1.0F, -20.0F};
        return plan;
    };

    // Bug A Test A1: stale foreign c90..c92 teleport & front/back divergence fixed
    // via authoritative frame camera V0/V1 (plus sub-case A1b without camera donor).
    {
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 91800U;
        f1.Sequence = 91801U;
        f0.TopTransfer.InputPhysicalAddress = kTopColor;
        f1.TopTransfer.InputPhysicalAddress = kTopColor;
        f0.Draws.push_back(makeWorldCamDraw(1U, 0U, 0.0F, 0.0F, 0U, false, false));
        f1.Draws.push_back(makeWorldCamDraw(11U, 0U, 10.0F, 0.0F, 0U, false, false));
        // Differing VB byte sizes force PipelineOrdinal -> cameraRowsOnly.
        f0.Draws.push_back(makeStencilC3C5Draw(2U, true, 500.0F, 0.0F, 0.0F, 0.0F, 432U));
        f0.Draws.push_back(makeStencilC3C5Draw(3U, false, 500.0F, 0.0F, -40.0F, 25.0F, 432U));
        f1.Draws.push_back(makeStencilC3C5Draw(12U, true, 60.0F, 0.0F, 300.0F, -180.0F, 444U));
        f1.Draws.push_back(makeStencilC3C5Draw(13U, false, 60.0F, 0.0F, 120.0F, -90.0F, 444U));

        Sm3dlPicaPreparedVisualTransition tr;
        Sm3dlPicaVisualFrameViewSample sample;
        Check(tr.Prepare(f0, f1) && tr.Sample(f0, f1, 0.5F, sample) && sample.Draws.size() == 3U,
              "Wave H6A-3 A1: NW4C c3..c5 stencil shadow transition samples");
        if (sample.Draws.size() == 3U) {
            const auto& front = sample.Draws[1].VertexUniforms
                                    ? sample.Draws[1].VertexUniforms->Floats
                                    : sample.Draws[1].BasePlan->VertexShader.Uniforms.Floats;
            const auto& back = sample.Draws[2].VertexUniforms
                                   ? sample.Draws[2].VertexUniforms->Floats
                                   : sample.Draws[2].BasePlan->VertexShader.Uniforms.Floats;
            Check(Near(front[3][3], 55.0F, 1.0e-3F) && Near(front[4][3], 0.0F, 1.0e-3F),
                  "Wave H6A-3 A1: front stencil volume uses authoritative camera V0/V1 (tx=55, zero teleport)");
            Check(Near(back[3][3], 55.0F, 1.0e-3F) && Near(back[4][3], 0.0F, 1.0e-3F) &&
                      std::memcmp(&front[3], &back[3], 48U) == 0,
                  "Wave H6A-3 A1: back stencil volume matches front bit-for-bit (zero front/back doubling)");
        }

        // Sub-case A1b: no ReadsCameraRows donor in frame -> stale c90..c92 must NOT teleport.
        Sm3dlPicaVisualFrame g0, g1;
        g0.Sequence = 91802U;
        g1.Sequence = 91803U;
        g0.TopTransfer.InputPhysicalAddress = kTopColor;
        g1.TopTransfer.InputPhysicalAddress = kTopColor;
        g0.Draws.push_back(makeStencilC3C5Draw(22U, true, 500.0F, 0.0F, 0.0F, 0.0F, 432U));
        g0.Draws.push_back(makeStencilC3C5Draw(23U, false, 500.0F, 0.0F, -40.0F, 25.0F, 432U));
        g1.Draws.push_back(makeStencilC3C5Draw(32U, true, 60.0F, 0.0F, 300.0F, -180.0F, 444U));
        g1.Draws.push_back(makeStencilC3C5Draw(33U, false, 60.0F, 0.0F, 120.0F, -90.0F, 444U));
        Sm3dlPicaPreparedVisualTransition trNoDonor;
        Sm3dlPicaVisualFrameViewSample sampleNoDonor;
        Check(trNoDonor.Prepare(g0, g1) && trNoDonor.Sample(g0, g1, 0.5F, sampleNoDonor) &&
                  sampleNoDonor.Draws.size() == 2U,
              "Wave H6A-3 A1b: stencil shadow without camera donor samples");
        if (sampleNoDonor.Draws.size() == 2U) {
            const auto& front = sampleNoDonor.Draws[0].VertexUniforms
                                    ? sampleNoDonor.Draws[0].VertexUniforms->Floats
                                    : sampleNoDonor.Draws[0].BasePlan->VertexShader.Uniforms.Floats;
            const auto& back = sampleNoDonor.Draws[1].VertexUniforms
                                   ? sampleNoDonor.Draws[1].VertexUniforms->Floats
                                   : sampleNoDonor.Draws[1].BasePlan->VertexShader.Uniforms.Floats;
            Check(Near(front[3][3], 60.0F, 1.0e-3F) && Near(front[4][3], 0.0F, 1.0e-3F) &&
                      Near(back[3][3], 60.0F, 1.0e-3F) && Near(back[4][3], 0.0F, 1.0e-3F) &&
                      std::memcmp(&front[3], &back[3], 48U) == 0,
                  "Wave H6A-3 A1b: without camera donor, both faces hold after[3..5] with zero teleport");
        }
    }

    // Bug A Test A2: coupled front/back stencil delta synchronization when stale
    // unread c90..c92 differs on only one face.
    {
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 91804U;
        f1.Sequence = 91805U;
        f0.TopTransfer.InputPhysicalAddress = kTopColor;
        f1.TopTransfer.InputPhysicalAddress = kTopColor;
        f0.Draws.push_back(makeWorldCamDraw(41U, 0U, 0.0F, 0.0F, 0U, false, false));
        f1.Draws.push_back(makeWorldCamDraw(51U, 0U, 10.0F, 0.0F, 0U, false, false));
        // Active c3..c5 identical (tx=50); only front face has differing stale c90..c92.
        f0.Draws.push_back(makeStencilC3C5Draw(42U, true, 50.0F, 0.0F, 0.0F, 0.0F, 432U));
        f0.Draws.push_back(makeStencilC3C5Draw(43U, false, 50.0F, 0.0F, 77.0F, -12.0F, 432U));
        f1.Draws.push_back(makeStencilC3C5Draw(52U, true, 50.0F, 0.0F, 250.0F, -100.0F, 444U));
        f1.Draws.push_back(makeStencilC3C5Draw(53U, false, 50.0F, 0.0F, 77.0F, -12.0F, 444U));
        Sm3dlPicaPreparedVisualTransition tr;
        Sm3dlPicaVisualFrameViewSample sample;
        Check(tr.Prepare(f0, f1) && tr.Sample(f0, f1, 0.5F, sample) && sample.Draws.size() == 3U,
              "Wave H6A-3 A2: coupled stencil delta sync transition samples");
        if (sample.Draws.size() == 3U) {
            const auto& front = sample.Draws[1].VertexUniforms
                                    ? sample.Draws[1].VertexUniforms->Floats
                                    : sample.Draws[1].BasePlan->VertexShader.Uniforms.Floats;
            const auto& back = sample.Draws[2].VertexUniforms
                                   ? sample.Draws[2].VertexUniforms->Floats
                                   : sample.Draws[2].BasePlan->VertexShader.Uniforms.Floats;
            Check(std::memcmp(&front[3], &back[3], 48U) == 0 && Near(front[3][3], 45.0F, 1.0e-3F),
                  "Wave H6A-3 A2: coupled front/back stencil faces stay bit-identical when stale rows differ on one face");
        }
    }

    // Bug B-4: NW4C CameraMatchedDraws population (c86..c92) & discontinuity detection.
    {
        Sm3dlPicaVisualFrame s0, s1;
        s0.Sequence = 91810U;
        s1.Sequence = 91811U;
        s0.TopTransfer.InputPhysicalAddress = kTopColor;
        s1.TopTransfer.InputPhysicalAddress = kTopColor;
        for (uint32_t i = 0U; i < 4U; ++i) {
            s0.Draws.push_back(makeWorldCamDraw(100U + i, i, 0.0F, 0.0F, 0U, false, false));
            s1.Draws.push_back(makeWorldCamDraw(200U + i, i, 1.0F, 1.0F, 0U, false, false));
        }
        // Excluded: WidePlacement==2 HUD widget, blended draw, stencil draw.
        s0.Draws.push_back(makeWorldCamDraw(110U, 10U, 0.0F, 0.0F, 2U, false, false));
        s1.Draws.push_back(makeWorldCamDraw(210U, 10U, 1.0F, 1.0F, 2U, false, false));
        s0.Draws.push_back(makeWorldCamDraw(111U, 11U, 0.0F, 0.0F, 0U, true, false));
        s1.Draws.push_back(makeWorldCamDraw(211U, 11U, 1.0F, 1.0F, 0U, true, false));
        s0.Draws.push_back(makeWorldCamDraw(112U, 12U, 0.0F, 0.0F, 0U, false, true));
        s1.Draws.push_back(makeWorldCamDraw(212U, 12U, 1.0F, 1.0F, 0U, false, true));
        const auto smoothStats = AnalyzeSm3dlPicaVisualTransition(s0, s1);
        Check(smoothStats.CameraMatchedDraws == 4U && smoothStats.CameraDiscontinuousDraws == 0U,
              "Wave H6A-3 B-4: NW4C smooth camera populates CameraMatchedDraws=4 (excluding HUD/blended/stencil)");

        Sm3dlPicaVisualFrame cut1 = s1;
        cut1.Sequence = 91812U;
        for (uint32_t i = 0U; i < 4U; ++i) {
            cut1.Draws[i] = makeWorldCamDraw(300U + i, i, 0.0F, 90.0F, 0U, false, false);
        }
        const auto cutStats = AnalyzeSm3dlPicaVisualTransition(s0, cut1);
        Check(cutStats.CameraMatchedDraws == 4U && cutStats.CameraDiscontinuousDraws == 4U,
              "Wave H6A-3 B-4: NW4C 90-degree camera cut flags CameraDiscontinuousDraws=4");
    }

    // Bug D: narrow unique untiled 8x64 gradient quad per-vertex UV & uniform tex-row interpolation.
    {
        auto flatGradProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        flatGradProg->InstanceId = 0x6A3D0001ULL;
        flatGradProg->UsesWorldProjectionRows = false;
        // Mark location 1 (UV) as non-continuous in Hooks so only the narrow 8x64 path permits it.
        flatGradProg->Hooks.TextureCoordinates[0].Operation =
            Fast::Renderer3ds::PicaVertexTextureCoordinateOperation::CmbAffine;
        flatGradProg->Hooks.TextureCoordinates[0].SourceCount = 1U;
        flatGradProg->Hooks.TextureCoordinates[0].Sources[0].InputRegister = 1U;

        const auto makeGradQuad = [&](uint64_t subId, uint32_t texW, uint32_t texH,
                                      uint8_t wrapT, uint32_t vertCount,
                                      float uvV, float texRowTx) {
            Sm3dlPicaVulkanDrawPlan plan;
            plan.SubmissionId = subId;
            plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
            plan.VertexShader.StateKey = 0x6A3D1001ULL;
            plan.FragmentShader.StateKey = 0x6A3D1002ULL;
            plan.VertexShader.TemporalProgram = flatGradProg;
            plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            plan.State.Framebuffer.Width = 240U;
            plan.State.Framebuffer.Height = 400U;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = 200.0F;
            plan.State.Viewport.DepthRange = 1.0F;
            plan.State.Viewport.WidePlacement = 1U;
            plan.State.FlatRows.Known = true;
            plan.State.FlatRows.Read = {(uint64_t{1} << 4U) | (uint64_t{1} << 12U), 0ULL};
            plan.State.FlatRows.PositionOnly = {(uint64_t{1} << 4U), 0ULL};
            plan.State.Textures[0].Enabled = true;
            plan.State.Textures[0].PhysicalAddress = 0x18770000U;
            plan.State.Textures[0].Width = texW;
            plan.State.Textures[0].Height = texH;
            plan.State.Textures[0].WrapS = 0U;
            plan.State.Textures[0].WrapT = wrapT;
            plan.Textures.push_back({.Slot = 0U, .State = plan.State.Textures[0]});
            struct FlatVert {
                float pos[2];
                float uv[2];
            };
            Sm3dlPicaVulkanVertexBinding vb;
            vb.Binding = 0U;
            vb.ByteStride = sizeof(FlatVert);
            vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
            vb.Bytes.resize(vertCount * sizeof(FlatVert));
            for (uint32_t i = 0U; i < vertCount; ++i) {
                FlatVert v{{(i & 1U) ? 1.0F : -1.0F, (i & 2U) ? 1.0F : -1.0F}, {0.5F, uvV}};
                std::memcpy(vb.Bytes.data() + i * sizeof(FlatVert), &v, sizeof(FlatVert));
            }
            plan.VertexBindings.push_back(std::move(vb));
            plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 2U, 0U});
            plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 2U, 8U});
            plan.VertexCount = vertCount;
            plan.VertexShader.Uniforms.Floats[4] = {1.0F, 0.0F, 0.0F, 0.0F};
            plan.VertexShader.Uniforms.Floats[12] = {1.0F, 0.0F, 0.0F, texRowTx};
            return plan;
        };
        const auto readVertV = [](const Sm3dlPicaVisualFrameViewSample& s, size_t idx) -> float {
            const auto& d = s.Draws[idx];
            const auto& vb = d.HasVertexBindingOverrides ? d.VertexBindings[0]
                                                         : d.BasePlan->VertexBindings[0];
            float uv[2]{};
            std::memcpy(uv, vb.ResolvedBytes().data() + 8U, sizeof(uv));
            return uv[1];
        };
        const auto readTexRowTx = [](const Sm3dlPicaVisualFrameViewSample& s, size_t idx) -> float {
            const auto& d = s.Draws[idx];
            return d.VertexUniforms ? d.VertexUniforms->Floats[12][3]
                                    : d.BasePlan->VertexShader.Uniforms.Floats[12][3];
        };

        // Positive: unique 4-vertex clamped 8x64 gradient quad blends both per-vertex UV and tex row c12.
        {
            Sm3dlPicaVisualFrame g0, g1;
            g0.Sequence = 91820U;
            g1.Sequence = 91821U;
            g0.TopTransfer.InputPhysicalAddress = kTopColor;
            g1.TopTransfer.InputPhysicalAddress = kTopColor;
            g0.Draws.push_back(makeGradQuad(1U, 8U, 64U, 0U, 4U, 0.0F, 0.0F));
            g1.Draws.push_back(makeGradQuad(2U, 8U, 64U, 0U, 4U, 0.5F, 1.0F));
            Sm3dlPicaVisualTransitionStats st;
            Sm3dlPicaVisualFrameViewSample sm;
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(g0, g1, 0.5F, st, sm) &&
                      sm.Draws.size() == 1U &&
                      Near(readVertV(sm, 0U), 0.25F) && Near(readTexRowTx(sm, 0U), 0.5F),
                  "Wave H6A-3 D: unique clamped 8x64 gradient quad interpolates UV (0.25) and tex-row (0.5)");
        }

        // Negative guards: repeated WrapT=2, non-unique (2 quads), VertexCount=12, 8x8, 64x64 must NOT blend.
        const auto checkBlocked = [&](uint64_t seq, uint32_t w, uint32_t h, uint8_t wrapT,
                                      uint32_t vtxCount, uint32_t copies, const char* label) {
            Sm3dlPicaVisualFrame n0, n1;
            n0.Sequence = seq;
            n1.Sequence = seq + 1U;
            n0.TopTransfer.InputPhysicalAddress = kTopColor;
            n1.TopTransfer.InputPhysicalAddress = kTopColor;
            for (uint32_t i = 0U; i < copies; ++i) {
                n0.Draws.push_back(makeGradQuad(seq + i, w, h, wrapT, vtxCount, 0.0F, 0.0F));
                n1.Draws.push_back(makeGradQuad(seq + 10U + i, w, h, wrapT, vtxCount, 0.5F, 1.0F));
            }
            Sm3dlPicaVisualTransitionStats st;
            Sm3dlPicaVisualFrameViewSample sm;
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(n0, n1, 0.5F, st, sm) &&
                      sm.Draws.size() == copies &&
                      Near(readVertV(sm, 0U), 0.5F) && Near(readTexRowTx(sm, 0U), 1.0F),
                  label);
        };
        checkBlocked(91830U, 8U, 64U, 2U, 4U, 1U, "Wave H6A-3 D negative: repeated WrapT=2 8x64 stays unblended");
        checkBlocked(91832U, 8U, 64U, 0U, 4U, 2U, "Wave H6A-3 D negative: non-unique 8x64 pair stays unblended");
        checkBlocked(91834U, 8U, 64U, 0U, 12U, 1U, "Wave H6A-3 D negative: 12-vertex 8x64 mesh stays unblended");
        checkBlocked(91836U, 8U, 8U, 0U, 4U, 1U, "Wave H6A-3 D negative: 8x8 texture UV/tex-row stays unblended");
        checkBlocked(91838U, 64U, 64U, 0U, 4U, 1U, "Wave H6A-3 D negative: 64x64 texture UV/tex-row stays unblended");
    }

    SetSm3dlPicaVisualWeakPairPolicy(-1);
    SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
}

// Wave H6A-3 Lava & Circling Stars Addendum:
//  (a) 3-row orthogonal NW4C scrolling texture matrix wrapping 0.98 -> 0.02
//      unwraps to 1.00 (not clobbered to 0.50 by ApplyRigidUniformMatrixGroups),
//      adjacent 3D rigid model matrix still SLERPs, and 2D-rotated texture
//      matrix preserves SLERP on non-wrapping frames while unwrapping on wrap.
//  (b) ProcTex enabled on coordSet 2 does NOT block B42 unwrapping on 2D
//      scrolling coordSet 0, while coordSet 2 (and coordSet 0 when ProcTex
//      selects coord 0 or hardware-reserved coord 3) stays excluded.
//  (c) Perspective SPBD particle draw with differing Z near/far row 2 and
//      color-writing stencil test matches & interpolates smoothly at
//      alpha = 0.5F (both matched and unmatched), preserves custom Z row 2
//      across scene FOV changes, and keeps stencil shadow-volume writes,
//      HUD fixed/alt-FOV cameras, and ortho draws excluded.
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void TestWaveH6A3LavaAndCirclingStars() {
    SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
    SetSm3dlPicaVisualWeakPairPolicy(1);
    SetSm3dlPicaVisualRigidMatrixBlendOverride(1);
    SetSm3dlPicaVisualCarryCameraRowsOverride(0);
    SetSm3dlPicaVisualCarryParticlesOverride(1);

    const auto f1Addr = [](uint32_t op, uint32_t dst, uint32_t addrReg,
                           uint32_t src1, uint32_t src2, uint32_t swiz) -> uint32_t {
        return (op << 26U) | (dst << 21U) | ((addrReg & 3U) << 19U) |
               (src1 << 12U) | (src2 << 7U) | swiz;
    };
    const auto swizDesc = [](uint32_t mask) -> uint32_t {
        return (mask & 0xFU) | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
    };
    const auto swizDescWzyxSrc2 = [](uint32_t mask) -> uint32_t {
        return (mask & 0xFU) | (0x1BU << 5U) | (0xE4U << 14U) | (0x1BU << 23U);
    };
    constexpr uint32_t kOpDp4 = 0x02U;
    constexpr uint32_t kOpMova = 0x12U;
    constexpr uint32_t kOpMov = 0x13U;
    constexpr uint32_t kOpEnd = 0x22U;

    // --- (a) & (b): 3-row NW4C texture matrix + adjacent rigid model + ProcTex ---
    {
        auto lavaWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            // 3-row rigid model matrix in c15..c17 -> Position (o0) via c86..c89
            f1Addr(kOpDp4, 16U, 0U, 32U + 15U, 0U, 1U), // r0.x = dot(c15, v0)
            f1Addr(kOpDp4, 16U, 0U, 32U + 16U, 0U, 2U), // r0.y = dot(c16, v0)
            f1Addr(kOpDp4, 16U, 0U, 32U + 17U, 0U, 3U), // r0.z = dot(c17, v0)
            f1Addr(kOpMov, 16U, 0U, 32U + 18U, 0U, 4U), // r0.w = c18.w (= 1.0)
            f1Addr(kOpDp4, 0U, 0U, 32U + 86U, 16U, 1U), // o0.x = dot(c86, r0)
            f1Addr(kOpDp4, 0U, 0U, 32U + 87U, 16U, 2U), // o0.y = dot(c87, r0)
            f1Addr(kOpDp4, 0U, 0U, 32U + 88U, 16U, 3U), // o0.z = dot(c88, r0)
            f1Addr(kOpDp4, 0U, 0U, 32U + 89U, 16U, 4U), // o0.w = dot(c89, r0)
            // 3-row orthogonal texture matrix in c12..c14 -> TexCoord0 (o2.xy)
            // (row c14 read directly into unmapped o2.z so directOnly covers c12..c14)
            f1Addr(kOpDp4, 2U, 0U, 32U + 12U, 1U, 1U),  // o2.x = dot(c12, v1)
            f1Addr(kOpDp4, 2U, 0U, 32U + 13U, 1U, 2U),  // o2.y = dot(c13, v1)
            f1Addr(kOpDp4, 2U, 0U, 32U + 14U, 1U, 3U),  // o2.z = dot(c14, v1)
            // 2-row texture matrix in c20..c21 -> TexCoord2 (o3.xy)
            f1Addr(kOpDp4, 3U, 0U, 32U + 20U, 1U, 1U),  // o3.x = dot(c20, v1)
            f1Addr(kOpDp4, 3U, 0U, 32U + 21U, 1U, 2U),  // o3.y = dot(c21, v1)
            kOpEnd << 26U,
        });
        auto lavaSwiz = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            swizDesc(0xFU), swizDesc(0x8U), swizDesc(0x4U), swizDesc(0x2U), swizDesc(0x1U),
        });
        auto lavaProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        lavaProg->InstanceId = 0x6A300001ULL;
        lavaProg->UsesWorldProjectionRows = true;
        lavaProg->ProgramWords = lavaWords;
        lavaProg->SwizzleWords = lavaSwiz;
        lavaProg->OutputSemantics.fill({0xFFU, 0xFFU});
        lavaProg->OutputSemantics[0] = {0U, 0U};
        lavaProg->OutputSemantics[1] = {0U, 1U};
        lavaProg->OutputSemantics[2] = {0U, 2U};
        lavaProg->OutputSemantics[3] = {0U, 3U};
        lavaProg->OutputSemantics[12] = {2U, 0U}; // TexCoord0.s
        lavaProg->OutputSemantics[13] = {2U, 1U}; // TexCoord0.t
        lavaProg->OutputSemantics[22] = {3U, 0U}; // TexCoord2.s
        lavaProg->OutputSemantics[23] = {3U, 1U}; // TexCoord2.t

        const auto makeLavaDraw = [&](uint64_t subId, float tex0AngleDeg, float tex0Tx,
                                      float tex2Tx, float modelAngleDeg, uint32_t reg080) {
            Sm3dlPicaVulkanDrawPlan plan;
            plan.SubmissionId = subId;
            plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
            plan.Composition.TemporalIdentity = {630U, 631U, 632U, 1U, 1U};
            plan.VertexShader.StateKey = 0x6A301001ULL;
            plan.FragmentShader.StateKey = 0x6A302001ULL;
            plan.VertexShader.TemporalProgram = lavaProg;
            plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            plan.State.Framebuffer.Width = 240U;
            plan.State.Framebuffer.Height = 400U;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = 200.0F;
            plan.State.Viewport.DepthRange = 1.0F;
            plan.State.Textures[0].Enabled = true;
            plan.State.Textures[0].Type = 0U;
            plan.State.Textures[0].WrapS = 2U; // Repeat
            plan.State.Textures[0].WrapT = 2U; // Repeat
            plan.State.Textures[2].Enabled = true;
            plan.State.Textures[2].Type = 0U;
            plan.State.Textures[2].WrapS = 2U; // Repeat
            plan.State.Textures[2].WrapT = 2U; // Repeat
            plan.State.Texture2UsesCoordinate1 = false;
            plan.Textures.push_back({.Slot = 0U, .State = plan.State.Textures[0]});
            plan.Textures.push_back({.Slot = 2U, .State = plan.State.Textures[2]});
            plan.FragmentShader.Uniforms.FragmentControl[2] = reg080;
            plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 0U});
            plan.VertexAttributes.push_back({1U, 1U, Sm3dlPicaVertexFormat::Float, 2U, 0U});
            plan.VertexCount = 24U;

            const float tRad = tex0AngleDeg * 3.14159265358979323846F / 180.0F;
            const float tc = std::cos(tRad);
            const float ts = std::sin(tRad);
            const float mRad = modelAngleDeg * 3.14159265358979323846F / 180.0F;
            const float mc = std::cos(mRad);
            const float ms = std::sin(mRad);

            auto& f = plan.VertexShader.Uniforms.Floats;
            f[12] = {tc, -ts, 0.0F, tex0Tx};
            f[13] = {ts, tc, 0.0F, 0.25F};
            f[14] = {0.0F, 0.0F, 1.0F, 0.0F};
            f[15] = {mc, -ms, 0.0F, 0.0F};
            f[16] = {ms, mc, 0.0F, 0.0F};
            f[17] = {0.0F, 0.0F, 1.0F, 0.0F};
            f[18] = {0.0F, 0.0F, 0.0F, 1.0F};
            f[20] = {1.0F, 0.0F, 0.0F, tex2Tx};
            f[21] = {0.0F, 1.0F, 0.0F, 0.25F};
            f[86] = {0.0F, 2.4F, 0.0F, 0.0F};
            f[87] = {-1.44F, 0.0F, 0.0F, 0.0F};
            f[88] = {0.0F, 0.0F, -1.001001F, -10.01001F};
            f[89] = {0.0F, 0.0F, -1.0F, 0.0F};
            return plan;
        };

        // (a1) Pure-translation 3-row orthogonal texture matrix wrapping 0.98 -> 0.02
        //      while adjacent 3D model matrix c15..c17 rotates 0 -> 90 deg.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 92000U;
            f1.Sequence = 92001U;
            f0.TopTransfer.InputPhysicalAddress = kTopColor;
            f1.TopTransfer.InputPhysicalAddress = kTopColor;
            f0.Draws.push_back(makeLavaDraw(1U, 0.0F, 0.98F, 0.20F, 0.0F, 0U));
            f1.Draws.push_back(makeLavaDraw(2U, 0.0F, 0.02F, 0.24F, 90.0F, 0U));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                      sample.Draws.size() == 1U && sample.Draws[0].VertexUniforms.has_value(),
                  "Wave H6A-3 (a1): 3-row orthogonal scrolling texture + rigid model samples");
            if (sample.Draws.size() == 1U && sample.Draws[0].VertexUniforms.has_value()) {
                const auto& uMid = sample.Draws[0].VertexUniforms->Floats;
                const float cos45 = 0.70710678F;
                Check(Near(uMid[12][3], 1.00F),
                      "Wave H6A-3 (a1): 3-row orthogonal texture wrap 0.98 -> 0.02 unwraps to 1.00 (not clobbered to 0.50)");
                Check(Near(uMid[15][0], cos45, 1.0e-3F) && Near(uMid[15][1], -cos45, 1.0e-3F),
                      "Wave H6A-3 (a1): adjacent 3D rigid model matrix c15..c17 still SLERPs cleanly");
            }
        }

        // (a2) 2D-rotated 3-row texture matrix: non-wrapping frame keeps SLERP,
        //      wrapping frame keeps B42 unwrapped translation without clobber.
        {
            Sm3dlPicaVisualFrame nw0, nw1;
            nw0.Sequence = 92002U;
            nw1.Sequence = 92003U;
            nw0.TopTransfer.InputPhysicalAddress = kTopColor;
            nw1.TopTransfer.InputPhysicalAddress = kTopColor;
            nw0.Draws.push_back(makeLavaDraw(3U, 0.0F, 0.10F, 0.20F, 0.0F, 0U));
            nw1.Draws.push_back(makeLavaDraw(4U, 90.0F, 0.14F, 0.20F, 0.0F, 0U));
            Sm3dlPicaVisualTransitionStats statsNw;
            Sm3dlPicaVisualFrameViewSample sampleNw;
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(nw0, nw1, 0.5F, statsNw, sampleNw) &&
                      sampleNw.Draws.size() == 1U && sampleNw.Draws[0].VertexUniforms.has_value(),
                  "Wave H6A-3 (a2): non-wrapping 2D-rotated 3-row texture samples");
            if (sampleNw.Draws.size() == 1U && sampleNw.Draws[0].VertexUniforms.has_value()) {
                const auto& uMid = sampleNw.Draws[0].VertexUniforms->Floats;
                Check(Near(uMid[12][0], 0.70710678F, 1.0e-3F) && Near(uMid[12][3], 0.12F),
                      "Wave H6A-3 (a2): non-wrapping 2D-rotated 3-row texture preserves rigid SLERP");
            }

            Sm3dlPicaVisualFrame wr0, wr1;
            wr0.Sequence = 92004U;
            wr1.Sequence = 92005U;
            wr0.TopTransfer.InputPhysicalAddress = kTopColor;
            wr1.TopTransfer.InputPhysicalAddress = kTopColor;
            wr0.Draws.push_back(makeLavaDraw(5U, 0.0F, 0.98F, 0.20F, 0.0F, 0U));
            wr1.Draws.push_back(makeLavaDraw(6U, 4.0F, 0.02F, 0.20F, 0.0F, 0U));
            Sm3dlPicaVisualTransitionStats statsWr;
            Sm3dlPicaVisualFrameViewSample sampleWr;
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(wr0, wr1, 0.5F, statsWr, sampleWr) &&
                      sampleWr.Draws.size() == 1U && sampleWr.Draws[0].VertexUniforms.has_value(),
                  "Wave H6A-3 (a2): wrapping 2D-rotated 3-row texture samples");
            if (sampleWr.Draws.size() == 1U && sampleWr.Draws[0].VertexUniforms.has_value()) {
                const auto& uMid = sampleWr.Draws[0].VertexUniforms->Floats;
                Check(Near(uMid[12][3], 1.00F),
                      "Wave H6A-3 (a2): wrapping 2D-rotated 3-row texture keeps B42 unwrapped translation");
            }
        }

        // (b) Per-coordSet ProcTex exclusion in B42:
        //     b1: ProcTex on coordSet 2 -> coordSet 0 unwraps (1.00), coordSet 2 stays linear (0.50).
        //     b2: ProcTex on coordSet 0 -> coordSet 0 stays linear (0.50), coordSet 2 unwraps (1.00).
        //     b3: ProcTex on reserved coord 3 (maps to texcoord0) -> coordSet 0 stays linear (0.50).
        {
            const auto runProcTexCase = [&](uint64_t seq, uint32_t reg080,
                                            float expectC12W, float expectC20W,
                                            const char* label) {
                Sm3dlPicaVisualFrame p0, p1;
                p0.Sequence = seq;
                p1.Sequence = seq + 1U;
                p0.TopTransfer.InputPhysicalAddress = kTopColor;
                p1.TopTransfer.InputPhysicalAddress = kTopColor;
                p0.Draws.push_back(makeLavaDraw(seq, 0.0F, 0.98F, 0.98F, 0.0F, reg080));
                p1.Draws.push_back(makeLavaDraw(seq + 1U, 0.0F, 0.02F, 0.02F, 0.0F, reg080));
                Sm3dlPicaVisualTransitionStats st;
                Sm3dlPicaVisualFrameViewSample sm;
                Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(p0, p1, 0.5F, st, sm) &&
                          sm.Draws.size() == 1U && sm.Draws[0].VertexUniforms.has_value(),
                      std::string(label) + ": samples");
                if (sm.Draws.size() == 1U && sm.Draws[0].VertexUniforms.has_value()) {
                    const auto& uMid = sm.Draws[0].VertexUniforms->Floats;
                    Check(Near(uMid[12][3], expectC12W) && Near(uMid[20][3], expectC20W), label);
                }
            };
            runProcTexCase(92010U, (1U << 10U) | (2U << 8U), 1.00F, 0.50F,
                           "Wave H6A-3 (b1): ProcTex on coordSet 2 allows B42 unwrap on coordSet 0 while blocking coordSet 2");
            runProcTexCase(92012U, (1U << 10U) | (0U << 8U), 0.50F, 1.00F,
                           "Wave H6A-3 (b2): ProcTex on coordSet 0 blocks coordSet 0 while allowing coordSet 2");
            runProcTexCase(92014U, (1U << 10U) | (3U << 8U), 0.50F, 1.00F,
                           "Wave H6A-3 (b3): ProcTex reserved coord 3 maps to coordSet 0 and blocks coordSet 0");
        }
    }

    // --- (c): SPBD perspective particle with differing Z row 2 & color-writing stencil test ---
    {
        using Rows3 = std::array<std::array<float, 4>, 3>;
        using Proj4 = std::array<std::array<float, 4>, 4>;
        const auto mulAffine = [](const Rows3& a, const Rows3& b) -> Rows3 {
            Rows3 out{};
            for (size_t r = 0; r < 3U; ++r) {
                for (size_t c = 0; c < 4U; ++c) {
                    double v = (c == 3U) ? static_cast<double>(a[r][3]) : 0.0;
                    for (size_t k = 0; k < 3U; ++k) {
                        v += static_cast<double>(a[r][k]) * static_cast<double>(b[k][c]);
                    }
                    out[r][c] = static_cast<float>(v);
                }
            }
            return out;
        };
        const auto rowsNear = [](const Rows3& a, const Rows3& b, float tol = 1.0e-3F) -> bool {
            for (size_t r = 0; r < 3U; ++r)
                for (size_t c = 0; c < 4U; ++c)
                    if (std::abs(a[r][c] - b[r][c]) > tol) return false;
            return true;
        };
        const auto readRows3 = [](const std::array<std::array<float, 4>, 96>& f, size_t base) -> Rows3 {
            return {f[base], f[base + 1U], f[base + 2U]};
        };
        const auto writeRows3 = [](std::array<std::array<float, 4>, 96>& f, size_t base, const Rows3& rows) {
            for (size_t r = 0; r < 3U; ++r) f[base + r] = rows[r];
        };
        const auto permuteWzyx = [](const Proj4& p) -> Proj4 {
            Proj4 out{};
            for (size_t r = 0; r < 4U; ++r) out[r] = {p[r][3], p[r][2], p[r][1], p[r][0]};
            return out;
        };

        auto donorWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            f1Addr(kOpDp4, 16U, 0U, 32U + 0x5AU, 0U, 1U),
            f1Addr(kOpDp4, 16U, 0U, 32U + 0x5BU, 0U, 2U),
            f1Addr(kOpDp4, 16U, 0U, 32U + 0x5CU, 0U, 3U),
            f1Addr(kOpDp4, 0U, 0U, 32U + 0x56U, 16U, 1U),
            f1Addr(kOpDp4, 0U, 0U, 32U + 0x57U, 16U, 2U),
            f1Addr(kOpDp4, 0U, 0U, 32U + 0x58U, 16U, 3U),
            f1Addr(kOpDp4, 0U, 0U, 32U + 0x59U, 16U, 4U),
            kOpEnd << 26U,
        });
        auto spbdWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            f1Addr(kOpMova, 0U, 0U, 0U, 0U, 1U),
            f1Addr(kOpDp4, 16U, 1U, 32U + 32U, 1U, 1U),
            f1Addr(kOpDp4, 16U, 1U, 32U + 33U, 1U, 2U),
            f1Addr(kOpDp4, 16U, 1U, 32U + 34U, 1U, 3U),
            f1Addr(kOpMov, 16U, 0U, 32U + 4U, 0U, 4U),
            f1Addr(kOpDp4, 0U, 0U, 32U + 0U, 16U, 5U),
            f1Addr(kOpDp4, 0U, 0U, 32U + 1U, 16U, 6U),
            f1Addr(kOpDp4, 0U, 0U, 32U + 2U, 16U, 7U),
            f1Addr(kOpDp4, 0U, 0U, 32U + 3U, 16U, 8U),
            kOpEnd << 26U,
        });
        auto spbdSwiz = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            swizDesc(0xFU),
            swizDesc(0x8U),
            swizDesc(0x4U),
            swizDesc(0x2U),
            swizDesc(0x1U),
            swizDescWzyxSrc2(0x8U),
            swizDescWzyxSrc2(0x4U),
            swizDescWzyxSrc2(0x2U),
            swizDescWzyxSrc2(0x1U),
        });
        auto donorProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        donorProg->InstanceId = 0x6A300010ULL;
        donorProg->UsesWorldProjectionRows = true;
        donorProg->ProgramWords = donorWords;
        donorProg->SwizzleWords = spbdSwiz;

        auto spbdProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        spbdProg->InstanceId = 0x6A300011ULL;
        spbdProg->UsesWorldProjectionRows = false;
        spbdProg->UsesAddressRegister = true;
        spbdProg->ProgramWords = spbdWords;
        spbdProg->SwizzleWords = spbdSwiz;
        spbdProg->OutputSemantics.fill({0xFFU, 0xFFU});
        spbdProg->OutputSemantics[0] = {0U, 0U};
        spbdProg->OutputSemantics[1] = {0U, 1U};
        spbdProg->OutputSemantics[2] = {0U, 2U};
        spbdProg->OutputSemantics[3] = {0U, 3U};

        const Rows3 viewPrev{{{1.0F, 0.0F, 0.0F, 0.0F},
                              {0.0F, 1.0F, 0.0F, 0.0F},
                              {0.0F, 0.0F, 1.0F, -5.0F}}};
        const Rows3 viewCur{{{1.0F, 0.0F, 0.0F, 2.0F},
                             {0.0F, 1.0F, 0.0F, 0.0F},
                             {0.0F, 0.0F, 1.0F, -5.0F}}};
        const Rows3 viewMid{{{1.0F, 0.0F, 0.0F, 1.0F},
                             {0.0F, 1.0F, 0.0F, 0.0F},
                             {0.0F, 0.0F, 1.0F, -5.0F}}};
        const Proj4 sceneProjPrev{{{0.0F, 2.200000F, 0.0F, 0.0F},
                                   {-1.320000F, 0.0F, 0.0F, 0.0F},
                                   {0.0F, 0.0F, -1.001001F, -10.01001F},
                                   {0.0F, 0.0F, -1.0F, 0.0F}}};
        const Proj4 sceneProjCur{{{0.0F, 2.400000F, 0.0F, 0.0F},
                                  {-1.440000F, 0.0F, 0.0F, 0.0F},
                                  {0.0F, 0.0F, -1.001001F, -10.01001F},
                                  {0.0F, 0.0F, -1.0F, 0.0F}}};
        // Foreground depth-biased particles: same FOV & perspective W as scene camera,
        // but custom pushed-forward near/far Z row 2.
        Proj4 starProjPrev = permuteWzyx(sceneProjPrev);
        Proj4 starProjCur = permuteWzyx(sceneProjCur);
        const std::array<float, 4> kCustomStarRow2{-2.5F, -1.05F, 0.0F, 0.0F};
        starProjPrev[2] = kCustomStarRow2;
        starProjCur[2] = kCustomStarRow2;

        const Proj4 hudFixedProj{{{0.0F, 0.0F, 2.41421F, 0.0F},
                                  {0.0F, 0.0F, 0.0F, -1.44853F},
                                  {-144.853F, 2.44853F, 0.0F, 0.0F},
                                  {289.706F, -1.0F, 0.0F, 0.0F}}};
        const Proj4 screenOrthoProj{{{0.0F, 0.0F, 0.0F, 1.0F / 120.0F},
                                     {0.0F, 0.0F, 1.0F / 200.0F, 0.0F},
                                     {0.0F, -1.0F, 0.0F, 0.0F},
                                     {1.0F, 0.0F, 0.0F, 0.0F}}};

        const auto makeDonor = [&](uint64_t subId, uint32_t idx, const Rows3& v, const Proj4& p) {
            Sm3dlPicaVulkanDrawPlan plan;
            plan.SubmissionId = subId;
            plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
            plan.Composition.TemporalIdentity = {640U + idx, 0x6400U + idx, 0x6500U, 1U, 1U};
            plan.VertexShader.StateKey = 0x6A30D001ULL;
            plan.FragmentShader.StateKey = 0x6A30D002ULL;
            plan.VertexShader.TemporalProgram = donorProg;
            plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            plan.State.Framebuffer.Width = 240U;
            plan.State.Framebuffer.Height = 400U;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = 200.0F;
            plan.State.Viewport.DepthRange = 1.0F;
            plan.VertexCount = 24U + idx;
            auto& f = plan.VertexShader.Uniforms.Floats;
            for (size_t r = 0; r < 4U; ++r) f[0x56U + r] = p[r];
            writeRows3(f, 0x5AU, v);
            return plan;
        };

        const auto makeStarDraw = [&](uint64_t subId, uint64_t vkey, const Proj4& c0c3,
                                      const std::vector<Rows3>& vmMats,
                                      bool stencilMaskTest, bool stencilShadowWrite) {
            Sm3dlPicaVulkanDrawPlan plan;
            plan.SubmissionId = subId;
            plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
            plan.VertexShader.StateKey = vkey;
            plan.FragmentShader.StateKey = 0x6A30F001ULL;
            plan.VertexShader.TemporalProgram = spbdProg;
            plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            plan.State.Framebuffer.Width = 240U;
            plan.State.Framebuffer.Height = 400U;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = 200.0F;
            plan.State.Viewport.DepthRange = 1.0F;
            plan.State.OutputMerger.ColorWriteMask = stencilShadowWrite ? 0U : 0xFU;
            plan.State.OutputMerger.Depth.TestEnabled = true;
            plan.State.OutputMerger.Depth.WriteEnabled = false;
            if (stencilMaskTest) {
                plan.State.OutputMerger.Blend.Enabled = true;
                plan.State.OutputMerger.Blend.SourceColor = Sm3dlPicaBlendFactor::SourceAlpha;
                plan.State.OutputMerger.Blend.DestinationColor =
                    Sm3dlPicaBlendFactor::OneMinusSourceAlpha;
                plan.State.OutputMerger.Stencil.Enabled = true;
                plan.State.OutputMerger.Stencil.Compare = Sm3dlPicaCompareFunction::Equal;
                plan.State.OutputMerger.Stencil.WriteMask = 0U;
            } else if (stencilShadowWrite) {
                plan.State.OutputMerger.Stencil.Enabled = true;
                plan.State.OutputMerger.Stencil.WriteMask = 0xFFU;
                plan.State.OutputMerger.Stencil.Pass = Sm3dlPicaStencilAction::Increment;
            }

            struct QuadVert {
                float a0Idx;
                float pos[3];
            };
            const size_t totalVerts = vmMats.size() * 6U;
            Sm3dlPicaVulkanVertexBinding vb;
            vb.Binding = 0U;
            vb.ByteStride = sizeof(QuadVert);
            vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
            vb.Bytes.resize(totalVerts * sizeof(QuadVert));
            for (size_t m = 0; m < vmMats.size(); ++m) {
                for (size_t i = 0; i < 6U; ++i) {
                    QuadVert v{};
                    v.a0Idx = static_cast<float>(m * 4U);
                    v.pos[0] = (i % 2U == 0U) ? -0.5F : 0.5F;
                    v.pos[1] = (i % 3U == 0U) ? -0.5F : 0.5F;
                    v.pos[2] = 0.0F;
                    std::memcpy(vb.Bytes.data() + (m * 6U + i) * sizeof(QuadVert),
                                &v, sizeof(QuadVert));
                }
            }
            plan.VertexBindings.push_back(std::move(vb));
            plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 1U, 0U});
            plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 4U});
            plan.VertexCount = static_cast<uint32_t>(totalVerts);

            auto& f = plan.VertexShader.Uniforms.Floats;
            for (size_t r = 0; r < 4U; ++r) f[r] = c0c3[r];
            f[4] = {0.0F, 0.0F, 0.0F, 1.0F};
            for (size_t m = 0; m < vmMats.size(); ++m) {
                writeRows3(f, 32U + m * 4U, vmMats[m]);
            }
            return plan;
        };

        const Rows3 starWPrev{{{1.0F, 0.0F, 0.0F, 1.0F},
                               {0.0F, 1.0F, 0.0F, 0.5F},
                               {0.0F, 0.0F, 1.0F, -9.0F}}};
        const Rows3 starWCur{{{1.0F, 0.0F, 0.0F, 2.0F},
                              {0.0F, 1.0F, 0.0F, 0.5F},
                              {0.0F, 0.0F, 1.0F, -9.0F}}};
        const Rows3 starWMid{{{1.0F, 0.0F, 0.0F, 1.5F},
                              {0.0F, 1.0F, 0.0F, 0.5F},
                              {0.0F, 0.0F, 1.0F, -9.0F}}};
        const Rows3 star2WCur{{{1.0F, 0.0F, 0.0F, -2.0F},
                               {0.0F, 1.0F, 0.0F, 1.0F},
                               {0.0F, 0.0F, 1.0F, -9.0F}}};
        const Rows3 expectMatchedVm = mulAffine(viewMid, starWMid);

        // (c1) Matched stencil-tested color-writing circling star with custom Z row 2
        //      vs excluded matched stencil shadow-volume write, HUD fixed, and ortho.
        {
            Sm3dlPicaVisualFrame p, c;
            p.Sequence = 92020U;
            c.Sequence = 92021U;
            p.TopTransfer.InputPhysicalAddress = kTopColor;
            c.TopTransfer.InputPhysicalAddress = kTopColor;
            for (uint32_t i = 0; i < 3U; ++i) {
                p.Draws.push_back(makeDonor(10U + i, i, viewPrev, sceneProjPrev));
                c.Draws.push_back(makeDonor(20U + i, i, viewCur, sceneProjCur));
            }
            p.Draws.push_back(makeStarDraw(100U, 0x6A305001ULL, starProjPrev,
                                           {mulAffine(viewPrev, starWPrev)}, true, false));
            c.Draws.push_back(makeStarDraw(100U, 0x6A305001ULL, starProjCur,
                                           {mulAffine(viewCur, starWCur)}, true, false));
            // Stencil shadow-volume write sharing SPBD shader -> MUST stay excluded.
            p.Draws.push_back(makeStarDraw(101U, 0x6A305002ULL, starProjPrev,
                                           {mulAffine(viewPrev, starWPrev)}, false, true));
            c.Draws.push_back(makeStarDraw(101U, 0x6A305002ULL, starProjCur,
                                           {mulAffine(viewCur, starWCur)}, false, true));
            // HUD fixed camera & ortho -> MUST stay excluded.
            p.Draws.push_back(makeStarDraw(102U, 0x6A305003ULL, hudFixedProj,
                                           {mulAffine(viewPrev, starWPrev)}, false, false));
            c.Draws.push_back(makeStarDraw(102U, 0x6A305003ULL, hudFixedProj,
                                           {mulAffine(viewCur, starWCur)}, false, false));
            p.Draws.push_back(makeStarDraw(103U, 0x6A305004ULL, screenOrthoProj,
                                           {mulAffine(viewPrev, starWPrev)}, false, false));
            c.Draws.push_back(makeStarDraw(103U, 0x6A305004ULL, screenOrthoProj,
                                           {mulAffine(viewCur, starWCur)}, false, false));

            const Sm3dlPicaVisualTransitionOptions opts{.ExactStep = true, .CarryUnmatched = true};
            Sm3dlPicaPreparedVisualTransition tr;
            tr.SetOptions(opts);
            Sm3dlPicaVisualFrameViewSample sample;
            Check(tr.Prepare(p, c) && tr.Sample(p, c, 0.5F, sample),
                  "Wave H6A-3 (c1): matched stencil-masked SPBD star transition samples");
            bool okStar = false, okShadowExcluded = false, okHudExcluded = false, okOrthoExcluded = false;
            for (const auto& d : sample.Draws) {
                if (d.BasePlan->SubmissionId == 100U && d.VertexUniforms.has_value()) {
                    const auto& fl = d.VertexUniforms->Floats;
                    okStar = rowsNear(readRows3(fl, 32U), expectMatchedVm) &&
                             Near(fl[0][2], 2.300000F, 1.0e-3F) &&
                             Near(fl[1][3], -1.380000F, 1.0e-3F) &&
                             fl[2] == kCustomStarRow2;
                } else if (d.BasePlan->SubmissionId == 101U) {
                    okShadowExcluded = !d.VertexUniforms.has_value();
                } else if (d.BasePlan->SubmissionId == 102U) {
                    okHudExcluded = !d.VertexUniforms.has_value();
                } else if (d.BasePlan->SubmissionId == 103U) {
                    okOrthoExcluded = !d.VertexUniforms.has_value();
                }
            }
            Check(okStar,
                  "Wave H6A-3 (c1): matched stencil-tested SPBD star with differing Z row 2 interpolates smoothly and preserves custom Z row 2");
            Check(okShadowExcluded,
                  "Wave H6A-3 (c1): stencil shadow-volume write stays excluded from SPBD particle carry");
            Check(okHudExcluded && okOrthoExcluded,
                  "Wave H6A-3 (c1): fixed HUD camera and ortho draws stay excluded");
        }

        // (c2) Unmatched fluctuating-count stencil-tested color-writing SPBD star
        //      (1 star -> 2 stars) bypasses SkippedStencilTest and interpolates smoothly.
        {
            Sm3dlPicaVisualFrame p, c;
            p.Sequence = 92022U;
            c.Sequence = 92023U;
            p.TopTransfer.InputPhysicalAddress = kTopColor;
            c.TopTransfer.InputPhysicalAddress = kTopColor;
            for (uint32_t i = 0; i < 3U; ++i) {
                p.Draws.push_back(makeDonor(30U + i, i, viewPrev, sceneProjPrev));
                c.Draws.push_back(makeDonor(40U + i, i, viewCur, sceneProjCur));
            }
            p.Draws.push_back(makeStarDraw(200U, 0x6A306001ULL, starProjPrev,
                                           {mulAffine(viewPrev, starWPrev)}, true, false));
            c.Draws.push_back(makeStarDraw(201U, 0x6A306001ULL, starProjCur,
                                           {mulAffine(viewCur, starWCur),
                                            mulAffine(viewCur, star2WCur)}, true, false));
            // Unmatched shadow-volume write -> must stay excluded.
            c.Draws.push_back(makeStarDraw(202U, 0x6A306002ULL, starProjCur,
                                           {mulAffine(viewCur, starWCur)}, false, true));

            const Sm3dlPicaVisualTransitionOptions opts{.ExactStep = true, .CarryUnmatched = true};
            Sm3dlPicaPreparedVisualTransition tr;
            tr.SetOptions(opts);
            Sm3dlPicaVisualFrameViewSample sample;
            Check(tr.Prepare(p, c) && tr.Sample(p, c, 0.5F, sample),
                  "Wave H6A-3 (c2): unmatched stencil-masked SPBD star transition samples");
            Check(tr.UnmatchedStats().SkippedStencilTest == 0U &&
                      tr.UnmatchedStats().CarriedCurrent == 1U,
                  "Wave H6A-3 (c2): unmatched stencil-tested SPBD star carried (not dropped by SkippedStencilTest)");
            bool okUnmatchedStar = false, okUnmatchedShadowExcluded = false;
            for (const auto& d : sample.Draws) {
                if (d.BasePlan->SubmissionId == 201U && d.VertexUniforms.has_value()) {
                    const auto& fl = d.VertexUniforms->Floats;
                    okUnmatchedStar = rowsNear(readRows3(fl, 32U), expectMatchedVm) &&
                                      fl[2] == kCustomStarRow2;
                } else if (d.BasePlan->SubmissionId == 202U) {
                    okUnmatchedShadowExcluded = !d.VertexUniforms.has_value();
                }
            }
            Check(okUnmatchedStar && okUnmatchedShadowExcluded,
                  "Wave H6A-3 (c2): unmatched stencil-masked SPBD star interpolates slot 0 at V(0.5)*W(0.5) while unmatched shadow volume stays excluded");
        }
    }

    SetSm3dlPicaVisualCarryCameraRowsOverride(-1);
    SetSm3dlPicaVisualCarryParticlesOverride(-1);
    SetSm3dlPicaVisualRigidMatrixBlendOverride(-1);
    SetSm3dlPicaVisualWeakPairPolicy(-1);
    SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
}


#if defined(__GNUC__)
__attribute__((noinline))
#endif
void RunWeakPairsSectionA(const Kind& model, const Kind& particle, const Kind& stencil, const Kind& flat) {
    (void)model; (void)particle; (void)stencil; (void)flat;
    // Animated-texture static 3D mesh (e.g. blinking eyes swapping diffuse
    // texture address while keeping identical static VRAM vertex/index buffers)
    // must blend smoothly rather than snapping a full half-step ahead under
    // WeakPairPolicy == 1, while a 2D flat draw or non-static mesh swapping
    // texture stays governed by WeakPairPolicy.
    {
        auto makeTexDraw = [&](uint64_t sub, const Kind& kind, uint32_t vbAddr, uint32_t ibAddr,
                               uint32_t texAddr, float ownX, float camX) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 50U, kind, ownX, camX, 1.0F);
            plan.State.VertexInput.PhysicalBaseAddress = vbAddr;
            plan.State.VertexInput.IndexPhysicalAddress = ibAddr;
            plan.Indexed = (ibAddr != 0U);
            if (plan.Indexed) {
                plan.IndexBytes = {0, 0, 1, 0, 2, 0};
                plan.IndicesAre16Bit = true;
            }
            Sm3dlPicaVulkanTextureBinding tex;
            tex.Slot = 0U;
            tex.State.Enabled = true;
            tex.State.Width = 64U;
            tex.State.Height = 64U;
            tex.State.PhysicalAddress = texAddr;
            plan.Textures.push_back(tex);
            return plan;
        };
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 800U;
        f1.Sequence = 801U;
        // 0: static 3D face/eye mesh swapping blink texture 0x18100000 -> 0x18102000.
        f0.Draws.push_back(makeTexDraw(1U, model, 0x14001000U, 0x14002000U, 0x18100000U, 1.0F, 1.0F));
        f1.Draws.push_back(makeTexDraw(11U, model, 0x14001000U, 0x14002000U, 0x18102000U, 3.0F, 3.0F));
        // 1: dynamic 3D mesh (different vertex buffer addresses) swapping texture stays weak.
        f0.Draws.push_back(makeTexDraw(2U, model, 0x14010000U, 0x14011000U, 0x18200000U, 1.0F, 1.0F));
        f1.Draws.push_back(makeTexDraw(12U, model, 0x14012000U, 0x14013000U, 0x18202000U, 3.0F, 3.0F));
        // 2: 2D flat draw with identical VRAM buffers swapping texture stays non-blended.
        f0.Draws.push_back(makeTexDraw(3U, flat, 0x14020000U, 0x14021000U, 0x18300000U, 1.0F, 1.0F));
        f1.Draws.push_back(makeTexDraw(13U, flat, 0x14020000U, 0x14021000U, 0x18302000U, 3.0F, 3.0F));

        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                        sample.Draws.size() == 3U;
        Check(ok && stats.StructuralOrdinalMatchedDraws == 3U,
              "texture-swap test: all 3 draws pair structurally");
        Check(ok && Near(Row(sample, 0, kOwnRow), 2.0F) && Near(Row(sample, 0, kCameraRow), 2.0F),
              "texture-swap test: static 3D mesh swapping blink texture interpolates smoothly");
        Check(ok && Near(Row(sample, 1, kOwnRow), 3.0F) && Near(Row(sample, 1, kCameraRow), 2.0F),
              "texture-swap test: dynamic 3D mesh with different VRAM addresses remains camera-only");
        Check(ok && Near(Row(sample, 2, kOwnRow), 3.0F) && Near(Row(sample, 2, kCameraRow), 3.0F),
              "texture-swap test: 2D flat draw swapping texture stays unblended");
    }

    // 2D flat HUD position interpolation (FlatPositionRows) must blend smooth
    // UI slides at 60 FPS, but refuse blending when a cross-paired digit jumps
    // across HUD elements (>48 layout units in one step) or across opposite
    // widescreen edge anchors.
    {
        auto makeFlatHudDraw = [&](uint64_t sub, uint64_t key, float tx, float ty, float wideShift) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 6U, flat, 0.0F, 0.0F, 1.0F);
            plan.VertexShader.StateKey = key;
            plan.FragmentShader.StateKey = key + 500U;
            plan.State.Viewport.WidePlacement = 2U;
            plan.State.Viewport.WideCanvasShift = wideShift;
            plan.State.FlatRows.Known = true;
            plan.State.FlatRows.Read = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.State.FlatRows.PositionOnly = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.VertexShader.Uniforms.Floats[4] = {1.0F, 0.0F, 0.0F, tx};
            plan.VertexShader.Uniforms.Floats[5] = {0.0F, 1.0F, 0.0F, ty};
            return plan;
        };
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 810U;
        f1.Sequence = 811U;
        // 0: smooth 16-pixel slide -> interpolates cleanly to midpoint (18, 14).
        f0.Draws.push_back(makeFlatHudDraw(1U, 9100U, 10.0F, 10.0F, 0.0F));
        f1.Draws.push_back(makeFlatHudDraw(11U, 9100U, 26.0F, 18.0F, 0.0F));
        // 1: cross-paired tally digits jumping 70px horizontally + 36px vertically -> must snap to current.
        f0.Draws.push_back(makeFlatHudDraw(2U, 9101U, 10.0F, 10.0F, 0.0F));
        f1.Draws.push_back(makeFlatHudDraw(12U, 9101U, 80.0F, 46.0F, 0.0F));
        // 2: cross-paired HUD digits with opposite widescreen anchors (+1 vs -1) -> must snap to current.
        f0.Draws.push_back(makeFlatHudDraw(3U, 9102U, 10.0F, 10.0F, 1.0F));
        f1.Draws.push_back(makeFlatHudDraw(13U, 9102U, 22.0F, 10.0F, -1.0F));

        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                        sample.Draws.size() == 3U;
        const auto rowW = [](const Sm3dlPicaVisualFrameViewSample& s, size_t idx, size_t r) {
            return s.Draws[idx].VertexUniforms.has_value()
                       ? s.Draws[idx].VertexUniforms->Floats[r][3]
                       : s.Draws[idx].BasePlan->VertexShader.Uniforms.Floats[r][3];
        };
        Check(ok && Near(rowW(sample, 0, 4U), 18.0F) && Near(rowW(sample, 0, 5U), 14.0F),
              "flat jump guard: smooth 2D HUD slide interpolates at midpoint");
        Check(ok && Near(rowW(sample, 1, 4U), 80.0F) && Near(rowW(sample, 1, 5U), 46.0F),
              "flat jump guard: large cross-widget jump snaps to current instead of flying mid-screen");
        Check(ok && Near(rowW(sample, 2, 4U), 22.0F) && Near(rowW(sample, 2, 5U), 10.0F),
              "flat jump guard: opposite widescreen edge anchors refuse position blend");
    }

    // PairGroupByPlace regression tests:
    //  1) Two identical draws (e.g. adjacent ?-block shadow volumes or Goombas)
    //     that swap draw order within threshold must re-pair by closest place
    //     instead of keeping ordinal order and cross-blending to their midpoint.
    //  2) A vertical stack differing only in Y (c26) with a second bone at c28-c30
    //     must select canonical matrix start c25 rather than misaligned c26-c28.
    {
        auto makeStackDraw = [&](uint64_t sub, float x, float y, float z, bool stencil) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 36U, model, 0.0F, 0.0F, 1.0F);
            plan.VertexShader.StateKey = stencil ? 9501U : 9502U;
            plan.FragmentShader.StateKey = stencil ? 9601U : 9602U;
            plan.State.OutputMerger.Stencil.Enabled = stencil;
            // Camera view rows c90-c92 (identity).
            plan.VertexShader.Uniforms.Floats[90] = {1.0F, 0.0F, 0.0F, 0.0F};
            plan.VertexShader.Uniforms.Floats[91] = {0.0F, 1.0F, 0.0F, 0.0F};
            plan.VertexShader.Uniforms.Floats[92] = {0.0F, 0.0F, 1.0F, 0.0F};
            // Bone 0 (root world matrix) at c25-c27.
            plan.VertexShader.Uniforms.Floats[25] = {1.0F, 0.0F, 0.0F, x};
            plan.VertexShader.Uniforms.Floats[26] = {0.0F, 1.0F, 0.0F, y};
            plan.VertexShader.Uniforms.Floats[27] = {0.0F, 0.0F, 1.0F, z};
            // Bone 1 (valid invertible matrix) at c28-c30.
            plan.VertexShader.Uniforms.Floats[28] = {1.0F, 0.0F, 0.0F, 0.0F};
            plan.VertexShader.Uniforms.Floats[29] = {0.0F, 1.0F, 0.0F, 10.0F};
            plan.VertexShader.Uniforms.Floats[30] = {0.0F, 0.0F, 1.0F, 0.0F};
            return plan;
        };
        const auto tx = [](const Sm3dlPicaVisualFrameViewSample& s, size_t idx, size_t row) {
            return s.Draws[idx].VertexUniforms.has_value()
                       ? s.Draws[idx].VertexUniforms->Floats[row][3]
                       : s.Draws[idx].BasePlan->VertexShader.Uniforms.Floats[row][3];
        };

        // 1) Adjacent stencil volumes (100 units apart) swapping order while all
        //    volumes move by 30 units (median=30 -> threshold=120 > 100): must re-pair.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 820U;
            f1.Sequence = 821U;
            f0.Draws.push_back(makeStackDraw(1U, 100.0F, 0.0F, 0.0F, true));
            f0.Draws.push_back(makeStackDraw(2U, 200.0F, 0.0F, 0.0F, true));
            f0.Draws.push_back(makeStackDraw(3U, 300.0F, 0.0F, 0.0F, true));
            // Frame 1: each moved +30 in X, and draws 0 and 1 swapped order!
            f1.Draws.push_back(makeStackDraw(11U, 230.0F, 0.0F, 0.0F, true));
            f1.Draws.push_back(makeStackDraw(12U, 130.0F, 0.0F, 0.0F, true));
            f1.Draws.push_back(makeStackDraw(13U, 330.0F, 0.0F, 0.0F, true));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 3U;
            Check(ok && Near(tx(sample, 0, 25U), 215.0F) && Near(tx(sample, 1, 25U), 115.0F) &&
                      Near(tx(sample, 2, 25U), 315.0F),
                  "place pairing: swapped stencil volumes within threshold re-pair instead of cross-blending");
        }

        // 2) Vertical 3-Goomba stack differing ONLY in Y (c26), swapped order ->
        //    picks canonical c25..c27 and interpolates cleanly without collapsing.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 822U;
            f1.Sequence = 823U;
            f0.Draws.push_back(makeStackDraw(1U, 500.0F, 0.0F, 200.0F, false));
            f0.Draws.push_back(makeStackDraw(2U, 500.0F, 70.0F, 200.0F, false));
            f0.Draws.push_back(makeStackDraw(3U, 500.0F, 140.0F, 200.0F, false));
            f1.Draws.push_back(makeStackDraw(11U, 500.0F, 76.0F, 200.0F, false));
            f1.Draws.push_back(makeStackDraw(12U, 500.0F, 6.0F, 200.0F, false));
            f1.Draws.push_back(makeStackDraw(13U, 500.0F, 146.0F, 200.0F, false));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 3U;
            Check(ok && Near(tx(sample, 0, 26U), 73.0F) && Near(tx(sample, 1, 26U), 3.0F) &&
                      Near(tx(sample, 2, 26U), 143.0F),
                  "place pairing: vertical Y-only stack selects canonical c25..c27 and re-pairs cleanly");
        }

        // 3) Static-mesh texture swap guard: a bumped ? block turning into an
        //    empty block (new texture) must NOT cross-blend with a leftover
        //    neighbouring ? block 100 units away in a 3-block row.
        {
            auto makeBlock = [&](uint32_t id, float x, float y, uint32_t texAddr) {
                auto plan = makeStackDraw(id, x, y, 0.0F, false);
                plan.State.VertexInput.PhysicalBaseAddress = 0x18100000U;
                plan.State.VertexInput.IndexPhysicalAddress = 0x18110000U;
                plan.State.VertexInput.VertexOffset = 0U;
                plan.Indexed = true;
                plan.Textures.resize(1U);
                plan.Textures[0].Slot = 0U;
                plan.Textures[0].State.Enabled = true;
                plan.Textures[0].State.PhysicalAddress = texAddr;
                plan.Textures[0].State.Width = 64U;
                plan.Textures[0].State.Height = 64U;
                return plan;
            };
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 824U;
            f1.Sequence = 825U;
            f0.Draws.push_back(makeBlock(1U, 100.0F, 50.0F, 0x18200000U)); // ? block A
            f0.Draws.push_back(makeBlock(2U, 200.0F, 50.0F, 0x18200000U)); // ? block B (will be hit)
            f0.Draws.push_back(makeBlock(3U, 300.0F, 50.0F, 0x18200000U)); // ? block C
            // Next step: A and C remain ? blocks; B swaps to empty-block texture at x=200, y=68.
            f1.Draws.push_back(makeBlock(11U, 100.0F, 50.0F, 0x18200000U));
            f1.Draws.push_back(makeBlock(12U, 300.0F, 50.0F, 0x18200000U));
            f1.Draws.push_back(makeBlock(13U, 200.0F, 68.0F, 0x18208000U));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 3U;
            // B must stay at x=200 (not dragged to x=250 halfway from C at x=300!).
            Check(ok && Near(tx(sample, 2, 25U), 200.0F),
                  "texture-swap guard: bumped ? block does not cross-blend with neighbour 100 units away");
        }
    }

    // RC5 regression 1: consensus root selection in runPaletteScan.
    // On rigs where Slot 0 (c25..c27) is a swinging limb (thigh/arm) rather
    // than the character root, swinging Slot 0 by 30 deg while Spine/Head stay
    // level must keep rootRelativeActive OFF so Head stays in clean world space
    // without dropping or twisting; a genuine 90 deg whole-character turn must
    // still activate rootRelativeActive and preserve the circular arc.
    {
        const auto makeTrs = [](std::array<float, 3> axis, float angleDeg,
                                std::array<float, 3> scale,
                                std::array<float, 3> trans) {
            const double len = std::sqrt(double{axis[0]} * axis[0] +
                                         double{axis[1]} * axis[1] +
                                         double{axis[2]} * axis[2]);
            const double ux = axis[0] / len;
            const double uy = axis[1] / len;
            const double uz = axis[2] / len;
            const double rad = static_cast<double>(angleDeg) * 3.14159265358979323846 / 180.0;
            const double c = std::cos(rad);
            const double s = std::sin(rad);
            const double ic = 1.0 - c;
            const double r[3][3] = {
                {c + ux * ux * ic, ux * uy * ic - uz * s, ux * uz * ic + uy * s},
                {uy * ux * ic + uz * s, c + uy * uy * ic, uy * uz * ic - ux * s},
                {uz * ux * ic - uy * s, uz * uy * ic + ux * s, c + uz * uz * ic},
            };
            std::array<std::array<float, 4>, 3> out{};
            for (size_t row = 0; row < 3U; ++row) {
                for (size_t col = 0; col < 3U; ++col) {
                    out[row][col] = static_cast<float>(r[row][col] * scale[col]);
                }
                out[row][3] = trans[row];
            }
            return out;
        };
        const auto mulAffine = [](const std::array<std::array<float, 4>, 3>& a,
                                  const std::array<std::array<float, 4>, 3>& b) {
            std::array<std::array<float, 4>, 3> out{};
            for (size_t r = 0; r < 3U; ++r) {
                for (size_t c = 0; c < 4U; ++c) {
                    double v = double(a[r][0]) * b[0][c] +
                               double(a[r][1]) * b[1][c] +
                               double(a[r][2]) * b[2][c];
                    if (c == 3U) v += a[r][3];
                    out[r][c] = static_cast<float>(v);
                }
            }
            return out;
        };
        const auto putMatrix = [](Sm3dlPicaVulkanDrawPlan& plan, size_t baseRow,
                                  const std::array<std::array<float, 4>, 3>& m) {
            for (size_t r = 0; r < 3U; ++r) plan.VertexShader.Uniforms.Floats[baseRow + r] = m[r];
        };
        auto skinProg = Program(true, true);
        skinProg->AffineLayout = {};
        skinProg->ProgramWords = std::make_shared<const std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            (0x02U << 26U) | (1U << 19U) | ((0x20U + 25U) << 12U),
            (0x02U << 26U) | (1U << 19U) | ((0x20U + 26U) << 12U),
            (0x02U << 26U) | (1U << 19U) | ((0x20U + 27U) << 12U),
            (0x02U << 26U) | ((0x20U + 86U) << 12U),
            0x22U << 26U,
        });
        const Kind skinned{"rc5 skinned", skinProg, 8U, false};

        // 1A: Slot 0 swings 30 deg while Hip/Spine/Head stay level -> Head must stay level at (5, 30, 0).
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 960U;
            f1.Sequence = 961U;
            auto d0 = Draw(1U, 9601U, skinned, 0.0F, 1.0F, 0.0F);
            auto d1 = Draw(2U, 9601U, skinned, 0.0F, 1.0F, 0.0F);
            for (size_t r = 0; r < 0x56U; ++r) {
                d0.VertexShader.Uniforms.Floats[r] = {};
                d1.VertexShader.Uniforms.Floats[r] = {};
            }
            // Slot 0 (LegL1 / ArmL): swings +30 deg around X.
            putMatrix(d0, 25U, makeTrs({1.0F, 0.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
            putMatrix(d1, 25U, makeTrs({1.0F, 0.0F, 0.0F}, 30.0F, {1.0F, 1.0F, 1.0F}, {10.0F, 0.0F, 0.0F}));
            // Slot 1 (LegR1 / ArmR): swings -30 deg around X.
            putMatrix(d0, 28U, makeTrs({1.0F, 0.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
            putMatrix(d1, 28U, makeTrs({1.0F, 0.0F, 0.0F}, -30.0F, {1.0F, 1.0F, 1.0F}, {10.0F, 0.0F, 0.0F}));
            // Slot 2 (Hip / JointRoot): slight 2 deg yaw.
            putMatrix(d0, 31U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 10.0F, 0.0F}));
            putMatrix(d1, 31U, makeTrs({0.0F, 1.0F, 0.0F}, 2.0F, {1.0F, 1.0F, 1.0F}, {10.0F, 10.0F, 0.0F}));
            // Slot 3 (Spine): slight 1 deg yaw.
            putMatrix(d0, 34U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 20.0F, 0.0F}));
            putMatrix(d1, 34U, makeTrs({0.0F, 1.0F, 0.0F}, 1.0F, {1.0F, 1.0F, 1.0F}, {10.0F, 20.0F, 0.0F}));
            // Slot 4 (Head): stays completely level at y=30, translating x=0->10.
            putMatrix(d0, 37U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 30.0F, 0.0F}));
            putMatrix(d1, 37U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {10.0F, 30.0F, 0.0F}));
            f0.Draws.push_back(std::move(d0));
            f1.Draws.push_back(std::move(d1));

            SetSm3dlPicaVisualRigidMatrixBlendOverride(1);
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 1U && sample.Draws[0].VertexUniforms.has_value();
            const auto& u = sample.Draws[0].VertexUniforms->Floats;
            Check(ok && Near(u[37][3], 5.0F) && Near(u[38][3], 30.0F) && Near(u[39][3], 0.0F) &&
                      Near(u[37][0], 1.0F) && Near(u[38][1], 1.0F) && Near(u[39][2], 1.0F),
                  "RC5 palette root: swinging Slot-0 limb keeps root-relative OFF so Head does not drop or twist");
        }

        // 1B: Whole-body 90 deg turn WITH swinging Slot-0 limb -> root-relative stays ON.
        {
            constexpr float kHeadOffset = 10.0F;
            const auto body0 = makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {10.0F, 0.0F, 0.0F});
            const auto body1 = makeTrs({0.0F, 1.0F, 0.0F}, 90.0F, {1.0F, 1.0F, 1.0F}, {20.0F, 0.0F, 0.0F});
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 962U;
            f1.Sequence = 963U;
            auto d0 = Draw(1U, 9602U, skinned, 0.0F, 1.0F, 0.0F);
            auto d1 = Draw(2U, 9602U, skinned, 0.0F, 1.0F, 0.0F);
            for (size_t r = 0; r < 0x56U; ++r) {
                d0.VertexShader.Uniforms.Floats[r] = {};
                d1.VertexShader.Uniforms.Floats[r] = {};
            }
            // Slot 0 (LegL1) swings +20 deg locally while whole body turns 90 deg.
            putMatrix(d0, 25U, mulAffine(body0, makeTrs({1.0F, 0.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F})));
            putMatrix(d1, 25U, mulAffine(body1, makeTrs({1.0F, 0.0F, 0.0F}, 20.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F})));
            // Slot 1 (LegR1) swings -20 deg locally.
            putMatrix(d0, 28U, mulAffine(body0, makeTrs({1.0F, 0.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F})));
            putMatrix(d1, 28U, mulAffine(body1, makeTrs({1.0F, 0.0F, 0.0F}, -20.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F})));
            // Slot 2 (Hip): pure body turn.
            putMatrix(d0, 31U, body0);
            putMatrix(d1, 31U, body1);
            // Slot 3 (Spine): pure body turn at +10 Y.
            putMatrix(d0, 34U, mulAffine(body0, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 10.0F, 0.0F})));
            putMatrix(d1, 34U, mulAffine(body1, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 10.0F, 0.0F})));
            // Slot 4 (Head): offset +10 along body X so chord is 7.07 vs arc 10.0.
            putMatrix(d0, 37U, mulAffine(body0, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {kHeadOffset, 20.0F, 0.0F})));
            putMatrix(d1, 37U, mulAffine(body1, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {kHeadOffset, 20.0F, 0.0F})));
            f0.Draws.push_back(std::move(d0));
            f1.Draws.push_back(std::move(d1));

            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 1U && sample.Draws[0].VertexUniforms.has_value();
            const auto& u = sample.Draws[0].VertexUniforms->Floats;
            const float dx = u[37][3] - u[31][3];
            const float dz = u[39][3] - u[33][3];
            const float headRadius = std::sqrt(dx * dx + dz * dz);
            Check(ok && std::fabs(headRadius - kHeadOffset) < 1.0e-2F,
                  "RC5 palette root: whole-body 90 deg turn keeps root-relative ON and follows full arc");
        }
        SetSm3dlPicaVisualRigidMatrixBlendOverride(-1);
    }

    // RC5 regression 2: 2 -> 1 shrink with frame-global c0..c2 drift and world
    // positions in c25..c27 must diff strictly within Frame 0 so c0..c2 never
    // masks c25..c27 and the surviving draw pairs with itself (no midpoint teleport).
    {
        auto shrinkProg = Program(true, true);
        shrinkProg->ProgramWords = std::make_shared<const std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            (0x02U << 26U) | ((0x20U + 0U) << 12U),
            (0x02U << 26U) | ((0x20U + 1U) << 12U),
            (0x02U << 26U) | ((0x20U + 2U) << 12U),
            (0x02U << 26U) | (1U << 19U) | ((0x20U + 25U) << 12U),
            (0x02U << 26U) | (1U << 19U) | ((0x20U + 26U) << 12U),
            (0x02U << 26U) | (1U << 19U) | ((0x20U + 27U) << 12U),
            (0x02U << 26U) | ((0x20U + 86U) << 12U),
            0x22U << 26U,
        });
        const Kind actorKind{"rc5 2-to-1 actor", shrinkProg, 8U, false};
        const auto makeActor = [&](uint64_t sub, float envDriftX, float worldX, float staleRow) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 9701U, actorKind, 0.0F, 0.0F, 0.0F);
            auto& f = plan.VertexShader.Uniforms.Floats;
            f[90] = {1.0F, 0.0F, 0.0F, 0.0F};
            f[91] = {0.0F, 1.0F, 0.0F, 0.0F};
            f[92] = {0.0F, 0.0F, 1.0F, 0.0F};
            // Frame-global invertible matrix at c0..c2 (identical within each frame, drifts across frames).
            f[0] = {1.0F, 0.0F, 0.0F, envDriftX};
            f[1] = {0.0F, 1.0F, 0.0F, 0.0F};
            f[2] = {0.0F, 0.0F, 1.0F, 0.0F};
            // Per-instance world matrix at c25..c27.
            f[25] = {1.0F, 0.0F, 0.0F, worldX};
            f[26] = {0.0F, 1.0F, 0.0F, 0.0F};
            f[27] = {0.0F, 0.0F, 1.0F, 0.0F};
            // Stale unread distractor row to ensure fallback uniform delta would mis-pair.
            f[20] = {staleRow, staleRow, staleRow, 1.0F};
            return plan;
        };
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 964U;
        f1.Sequence = 965U;
        f0.Draws.push_back(makeActor(1U, 5.0F, 100.0F, 9.0F));  // disappearing
        f0.Draws.push_back(makeActor(2U, 5.0F, 200.0F, -9.0F)); // surviving
        f1.Draws.push_back(makeActor(11U, 15.0F, 202.0F, 9.0F));
        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                        sample.Draws.size() == 1U;
        const float gotX = sample.Draws[0].VertexUniforms.has_value()
                               ? sample.Draws[0].VertexUniforms->Floats[25][3]
                               : sample.Draws[0].BasePlan->VertexShader.Uniforms.Floats[25][3];
        Check(ok && stats.StrictOrdinalMatchedDraws == 1U && Near(gotX, 201.0F),
              "RC5 2->1 shrink: frame-global c0..c2 drift does not mask c25..c27 world position");
    }

    // RC5 regression 3: swapped extruded 300x Y-scale stencil shadows [L, R] -> [R, L]
    // with differing zero-translation NormMtx in c3..c5 and world positions in c25..c27,
    // plus MeasurePairMove jump detection on MOVA-read 300x extruded stencil volumes.
    {
        auto shadowProg = Program(true, true);
        shadowProg->ProgramWords = std::make_shared<const std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            (0x02U << 26U) | ((0x20U + 3U) << 12U),
            (0x02U << 26U) | ((0x20U + 4U) << 12U),
            (0x02U << 26U) | ((0x20U + 5U) << 12U),
            (0x02U << 26U) | (1U << 19U) | ((0x20U + 25U) << 12U),
            (0x02U << 26U) | (1U << 19U) | ((0x20U + 26U) << 12U),
            (0x02U << 26U) | (1U << 19U) | ((0x20U + 27U) << 12U),
            (0x02U << 26U) | ((0x20U + 86U) << 12U),
            0x22U << 26U,
        });
        const Kind shadowKind{"rc5 extruded shadow", shadowProg, 8U, true};
        const auto makeShadow = [&](uint64_t sub, uint64_t key, float worldX, float normDeg) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, key, shadowKind, 0.0F, 0.0F, 0.0F);
            auto& f = plan.VertexShader.Uniforms.Floats;
            f[90] = {1.0F, 0.0F, 0.0F, 0.0F};
            f[91] = {0.0F, 1.0F, 0.0F, 0.0F};
            f[92] = {0.0F, 0.0F, 1.0F, 0.0F};
            // Differing invertible zero-translation NormMtx at c3..c5.
            const float rad = normDeg * 3.14159265F / 180.0F;
            const float cs = std::cos(rad);
            const float sn = std::sin(rad);
            f[3] = {cs, 0.0F, sn, 0.0F};
            f[4] = {0.0F, 1.0F, 0.0F, 0.0F};
            f[5] = {-sn, 0.0F, cs, 0.0F};
            // Extruded 300x Y-scale world matrix at c25..c27 (read via MOVA).
            f[25] = {1.0F, 0.0F, 0.0F, worldX};
            f[26] = {0.0F, 300.0F, 0.0F, 0.0F};
            f[27] = {0.0F, 0.0F, 1.0F, 0.0F};
            return plan;
        };
        // 3A: Swapped [L, R] -> [R, L] shadow volumes pair L<->L and R<->R.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 966U;
            f1.Sequence = 967U;
            f0.Draws.push_back(makeShadow(1U, 9710U, 100.0F, 5.0F));
            f0.Draws.push_back(makeShadow(2U, 9710U, 200.0F, 25.0F));
            f1.Draws.push_back(makeShadow(11U, 9710U, 202.0F, 25.0F));
            f1.Draws.push_back(makeShadow(12U, 9710U, 102.0F, 5.0F));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 2U;
            const auto posX = [&](size_t idx) {
                return sample.Draws[idx].VertexUniforms.has_value()
                           ? sample.Draws[idx].VertexUniforms->Floats[25][3]
                           : sample.Draws[idx].BasePlan->VertexShader.Uniforms.Floats[25][3];
            };
            Check(ok && Near(posX(0), 201.0F) && Near(posX(1), 101.0F),
                  "RC5 swapped shadows: ignores zero-translation NormMtx and re-pairs L<->L and R<->R via c25..c27");
        }
        // 3B: MeasurePairMove sees a 900-unit jump on an extruded 300x Y-scale MOVA-read stencil draw.
        {
            const auto makeFrame = [&](uint64_t seq, float shadowX) {
                Sm3dlPicaVisualFrame fr;
                fr.Sequence = seq;
                fr.Draws.push_back(makeShadow(seq * 10U + 1U, 9711U, 50.0F, 0.0F));
                fr.Draws.push_back(makeShadow(seq * 10U + 2U, 9712U, shadowX, 10.0F));
                return fr;
            };
            const auto fr0 = makeFrame(970U, 250.0F);
            const auto fr1 = makeFrame(971U, 250.0F);
            const auto fr2 = makeFrame(972U, 1150.0F);
            Sm3dlPicaVisualTransitionStats st0, st1;
            Sm3dlPicaVisualFrameViewSample sp0, sp1;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(fr0, fr1, 0.5F, st0, sp0) &&
                            AnalyzeAndSampleSm3dlPicaVisualFrameView(fr1, fr2, 0.5F, st1, sp1) &&
                            sp1.Draws.size() == 2U;
            const float jumpedX = sp1.Draws[1].VertexUniforms.has_value()
                                      ? sp1.Draws[1].VertexUniforms->Floats[25][3]
                                      : sp1.Draws[1].BasePlan->VertexShader.Uniforms.Floats[25][3];
            Check(ok && Near(jumpedX, 1150.0F),
                  "RC5 MeasurePairMove: detects 900-unit jump on MOVA-read 300x extruded stencil volume");
        }
    }

    // RC5 regression 4: dynamic-VBO ring-buffer WipeRing flat wipe with rotating
    // DataOffset/VertexOffset/PhysicalBaseAddress promotes out of PipelineOrdinal
    // and interpolates at alpha=0.5, while PictureFont20 and MessageFont sheets stay excluded.
    {
        struct WipeVert {
            float Pos[3];
            float Uv[2];
        };
        const auto makeDynamicFlat = [&](uint64_t sub, uint64_t key, uint32_t vtxOffset,
                                         uint32_t dataOffset, uint32_t physBase,
                                         uint32_t texW, uint32_t texH, uint32_t texAddr,
                                         float posX, float scaleX, float uniformTx) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 6U, flat, 0.0F, 0.0F, 1.0F);
            plan.VertexShader.StateKey = key;
            plan.FragmentShader.StateKey = key + 500U;
            plan.VertexCount = 24U;
            plan.BaseVertex = 0U;
            plan.Indexed = false;
            plan.State.Viewport.WidePlacement = 2U;
            plan.State.Viewport.WideCanvasShift = 0.0F;
            plan.State.VertexInput.PhysicalBaseAddress = physBase;
            plan.State.VertexInput.VertexOffset = vtxOffset;
            plan.State.VertexInput.AttributeCount = 2U;
            plan.State.VertexInput.Loaders[0].PhysicalAddress = physBase + dataOffset;
            plan.State.VertexInput.Loaders[0].DataOffset = dataOffset;
            plan.State.VertexInput.Loaders[0].ByteStride = sizeof(WipeVert);
            plan.State.VertexInput.Loaders[0].ComponentCount = 2U;
            Sm3dlPicaVulkanVertexBinding vb;
            vb.Binding = 0U;
            vb.ByteStride = sizeof(WipeVert);
            vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
            vb.Bytes.resize(24U * sizeof(WipeVert));
            for (size_t i = 0; i < 24U; ++i) {
                WipeVert v{};
                v.Pos[0] = posX + static_cast<float>(i);
                v.Pos[1] = static_cast<float>(i) * 2.0F;
                v.Pos[2] = 0.0F;
                v.Uv[0] = static_cast<float>(i) / 24.0F;
                v.Uv[1] = 0.5F;
                std::memcpy(vb.Bytes.data() + i * sizeof(WipeVert), &v, sizeof(WipeVert));
            }
            plan.VertexBindings.push_back(std::move(vb));
            plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 0U});
            plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 2U, 12U});
            if (texAddr != 0U) {
                Sm3dlPicaVulkanTextureBinding tex;
                tex.Slot = 0U;
                tex.State.Enabled = true;
                tex.State.Width = texW;
                tex.State.Height = texH;
                tex.State.PhysicalAddress = texAddr;
                plan.Textures.push_back(tex);
            }
            plan.State.FlatRows.Known = true;
            plan.State.FlatRows.Read = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.State.FlatRows.PositionOnly = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.VertexShader.Uniforms.Floats[4] = {scaleX, 0.0F, 0.0F, uniformTx};
            plan.VertexShader.Uniforms.Floats[5] = {0.0F, scaleX, 0.0F, 0.0F};
            return plan;
        };

        // 4A: 128x128 MyWipeRing per-vertex animated dynamic VBO -> interpolates at alpha=0.5.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 974U;
            f1.Sequence = 975U;
            f0.Draws.push_back(makeDynamicFlat(1U, 9801U, 0U, 0x100U, 0x14000000U,
                                               128U, 128U, 0x18600000U, 100.0F, 1.0F, 0.0F));
            f1.Draws.push_back(makeDynamicFlat(11U, 9801U, 24U, 0x480U, 0x14004000U,
                                               128U, 128U, 0x18600000U, 200.0F, 1.0F, 0.0F));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 1U;
            float midPosX = -1.0F;
            if (ok && sample.Draws[0].HasVertexBindingOverrides && !sample.Draws[0].VertexBindings.empty()) {
                const auto bytes = sample.Draws[0].VertexBindings[0].ResolvedBytes();
                if (bytes.size() >= sizeof(WipeVert)) {
                    WipeVert v{};
                    std::memcpy(&v, bytes.data(), sizeof(WipeVert));
                    midPosX = v.Pos[0];
                }
            }
            Check(ok && stats.PipelineOrdinalMatchedDraws == 0U && stats.StructuralOrdinalMatchedDraws == 1U &&
                      Near(midPosX, 150.0F),
                  "RC5 dynamic WipeRing: ring-buffer DataOffset/VertexOffset change still interpolates at alpha=0.5");
        }

        // 4B: 8x8 MyBase uniform-row animated dynamic VBO -> interpolates at alpha=0.5.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 976U;
            f1.Sequence = 977U;
            f0.Draws.push_back(makeDynamicFlat(1U, 9802U, 0U, 0x100U, 0x14000000U,
                                               8U, 8U, 0x18610000U, 0.0F, 1.0F, 10.0F));
            f1.Draws.push_back(makeDynamicFlat(11U, 9802U, 48U, 0x600U, 0x14008000U,
                                               8U, 8U, 0x18610000U, 0.0F, 1.2F, 110.0F));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 1U;
            const float midTx = sample.Draws[0].VertexUniforms.has_value()
                                    ? sample.Draws[0].VertexUniforms->Floats[4][3]
                                    : sample.Draws[0].BasePlan->VertexShader.Uniforms.Floats[4][3];
            Check(ok && stats.PipelineOrdinalMatchedDraws == 0U && Near(midTx, 60.0F),
                  "RC5 dynamic 8x8 wipe: ring-buffer offsets rotate and uniform rows still interpolate at alpha=0.5");
        }

        // 4C: PictureFont20 (32x256) and MessageFont (64x128, non-per-vertex 128x128) stay excluded.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 978U;
            f1.Sequence = 979U;
            f0.Draws.push_back(makeDynamicFlat(1U, 9803U, 0U, 0x100U, 0x14000000U,
                                               32U, 256U, 0x18620000U, 0.0F, 1.0F, 10.0F));
            f1.Draws.push_back(makeDynamicFlat(11U, 9803U, 24U, 0x300U, 0x14001000U,
                                               32U, 256U, 0x18620000U, 0.0F, 1.0F, 26.0F));
            f0.Draws.push_back(makeDynamicFlat(2U, 9804U, 0U, 0x200U, 0x14000000U,
                                               64U, 128U, 0x18630000U, 0.0F, 1.0F, 10.0F));
            f1.Draws.push_back(makeDynamicFlat(12U, 9804U, 24U, 0x400U, 0x14001000U,
                                               64U, 128U, 0x18630000U, 0.0F, 1.0F, 26.0F));
            f0.Draws.push_back(makeDynamicFlat(3U, 9805U, 0U, 0x300U, 0x14000000U,
                                               128U, 128U, 0x18640000U, 0.0F, 1.0F, 10.0F));
            f1.Draws.push_back(makeDynamicFlat(13U, 9805U, 24U, 0x500U, 0x14001000U,
                                               128U, 128U, 0x18640000U, 0.0F, 1.0F, 26.0F));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 3U;
            const auto gotTx = [&](size_t idx) {
                return sample.Draws[idx].VertexUniforms.has_value()
                           ? sample.Draws[idx].VertexUniforms->Floats[4][3]
                           : sample.Draws[idx].BasePlan->VertexShader.Uniforms.Floats[4][3];
            };
            Check(ok && stats.PipelineOrdinalMatchedDraws == 3U &&
                      Near(gotTx(0), 26.0F) && Near(gotTx(1), 26.0F) && Near(gotTx(2), 26.0F),
                  "RC5 dynamic flat wipe: PictureFont20 and MessageFont sheets stay excluded from promotion");
        }

        // 4D: Centered 128x128 uniform-scaled iris ring quad (<=12 verts, basis
        // scales 1.0 -> 2.0, WideCanvasShift == 0) promotes and interpolates at 60 FPS.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 9791U;
            f1.Sequence = 9792U;
            auto q0 = makeDynamicFlat(1U, 9806U, 0U, 0x100U, 0x14000000U,
                                      128U, 128U, 0x18650000U, 0.0F, 1.0F, 20.0F);
            auto q1 = makeDynamicFlat(11U, 9806U, 24U, 0x300U, 0x14001000U,
                                      128U, 128U, 0x18650000U, 0.0F, 2.0F, 140.0F);
            q0.VertexCount = 6U;
            q0.VertexBindings[0].Bytes.resize(6U * sizeof(WipeVert));
            q1.VertexCount = 6U;
            q1.VertexBindings[0].Bytes.resize(6U * sizeof(WipeVert));
            f0.Draws.push_back(std::move(q0));
            f1.Draws.push_back(std::move(q1));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 1U;
            const float midScale = sample.Draws[0].VertexUniforms.has_value()
                                       ? sample.Draws[0].VertexUniforms->Floats[4][0]
                                       : sample.Draws[0].BasePlan->VertexShader.Uniforms.Floats[4][0];
            const float midTx = sample.Draws[0].VertexUniforms.has_value()
                                    ? sample.Draws[0].VertexUniforms->Floats[4][3]
                                    : sample.Draws[0].BasePlan->VertexShader.Uniforms.Floats[4][3];
            Check(ok && stats.PipelineOrdinalMatchedDraws == 0U &&
                      Near(midScale, 1.5F) && Near(midTx, 80.0F),
                  "Centered 128x128 uniform-scaled iris ring promotes and interpolates at 60 FPS");
        }
    }

    // RC5 regression 5: Course Clear PictureFont20 (32x256) CounterCoin <->
    // CounterTimeLimit teleport guard. Even with WideCanvasShift == 0 and a
    // 1.05x scale delta, a (-72, +32) jump must snap to current; UV-row digit
    // swaps with > 8 px shift also snap; smooth slides without UV change still blend.
    {
        const auto makePicFont20 = [&](uint64_t sub, uint64_t key, float scale,
                                       float tx, float ty, float uvRowVal) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 6U, flat, 0.0F, 0.0F, 1.0F);
            plan.VertexShader.StateKey = key;
            plan.FragmentShader.StateKey = key + 500U;
            plan.State.Viewport.WidePlacement = 2U;
            plan.State.Viewport.WideCanvasShift = 0.0F;
            Sm3dlPicaVulkanTextureBinding tex;
            tex.Slot = 0U;
            tex.State.Enabled = true;
            tex.State.Width = 32U;
            tex.State.Height = 256U;
            tex.State.PhysicalAddress = 0x18700000U;
            plan.Textures.push_back(tex);
            plan.State.FlatRows.Known = true;
            plan.State.FlatRows.Read = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U) | (uint64_t{1} << 7U), 0ULL};
            plan.State.FlatRows.PositionOnly = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.VertexShader.Uniforms.Floats[4] = {scale, 0.0F, 0.0F, tx};
            plan.VertexShader.Uniforms.Floats[5] = {0.0F, scale, 0.0F, ty};
            plan.VertexShader.Uniforms.Floats[7] = {uvRowVal, 0.0F, 0.0F, 0.0F};
            return plan;
        };
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 980U;
        f1.Sequence = 981U;
        // 0: CounterTimeLimit -> CounterCoin (1.05x scale, (-72, +32) jump, WideCanvasShift == 0) -> SNAP.
        f0.Draws.push_back(makePicFont20(1U, 9901U, 1.0F, 200.0F, 40.0F, 0.25F));
        f1.Draws.push_back(makePicFont20(11U, 9901U, 1.05F, 128.0F, 72.0F, 0.25F));
        // 1: PictureFont20 UV-table digit swap with 20 px shift (> 8 px, < 48 px) -> SNAP.
        f0.Draws.push_back(makePicFont20(2U, 9902U, 1.0F, 100.0F, 40.0F, 0.25F));
        f1.Draws.push_back(makePicFont20(12U, 9902U, 1.0F, 120.0F, 40.0F, 0.50F));
        // 2: PictureFont20 smooth 16 px slide without UV swap -> INTERPOLATE.
        f0.Draws.push_back(makePicFont20(3U, 9903U, 1.0F, 100.0F, 40.0F, 0.25F));
        f1.Draws.push_back(makePicFont20(13U, 9903U, 1.0F, 116.0F, 40.0F, 0.25F));

        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                        sample.Draws.size() == 3U;
        const auto rowW = [&](size_t idx, size_t r) {
            return sample.Draws[idx].VertexUniforms.has_value()
                       ? sample.Draws[idx].VertexUniforms->Floats[r][3]
                       : sample.Draws[idx].BasePlan->VertexShader.Uniforms.Floats[r][3];
        };
        Check(ok && Near(rowW(0, 4U), 128.0F) && Near(rowW(0, 5U), 72.0F),
              "RC5 Course Clear: PictureFont20 1.05x scale (-72, +32) jump snaps to current");
        Check(ok && Near(rowW(1, 4U), 120.0F),
              "RC5 Course Clear: PictureFont20 UV digit swap with >8px shift snaps to current");
        Check(ok && Near(rowW(2, 4U), 108.0F),
              "RC5 Course Clear: PictureFont20 smooth 16px slide without UV swap still interpolates");
    }

    // RC14 Course Clear tally guard: non-unique 256x128 HUD font sheet digits
    // re-paired across digit slots (14 px shift + UV change) must snap instead of
    // drifting sideways mid-tally.
    {
        auto makeFont256x128 = [&](uint64_t sub, float tx, float ty, float uvRowVal) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 6U, flat, 0.0F, 0.0F, 1.0F);
            plan.VertexShader.StateKey = 9950U;
            plan.FragmentShader.StateKey = 10450U;
            plan.State.Viewport.WidePlacement = 2U;
            plan.State.Viewport.WideCanvasShift = 0.0F;
            Sm3dlPicaVulkanTextureBinding tex;
            tex.Slot = 0U;
            tex.State.Enabled = true;
            tex.State.Width = 256U;
            tex.State.Height = 128U;
            tex.State.PhysicalAddress = 0x18710000U;
            plan.Textures.push_back(tex);
            plan.State.FlatRows.Known = true;
            plan.State.FlatRows.Read = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U) | (uint64_t{1} << 7U), 0ULL};
            plan.State.FlatRows.PositionOnly = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.VertexShader.Uniforms.Floats[4] = {1.0F, 0.0F, 0.0F, tx};
            plan.VertexShader.Uniforms.Floats[5] = {0.0F, 1.0F, 0.0F, ty};
            plan.VertexShader.Uniforms.Floats[7] = {uvRowVal, 0.0F, 0.0F, 0.0F};
            return plan;
        };
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 982U;
        f1.Sequence = 983U;
        // Two draws sharing the exact same texture/program key so pairing is !strictUnique.
        f0.Draws.push_back(makeFont256x128(1U, 100.0F, 40.0F, 0.25F));
        f0.Draws.push_back(makeFont256x128(2U, 114.0F, 40.0F, 0.50F));
        // Digit slot 0 disappears (e.g. timer drops from 100 -> 99), slot 1 shifts onto slot 0.
        f1.Draws.push_back(makeFont256x128(11U, 114.0F, 40.0F, 0.75F));
        f1.Draws.push_back(makeFont256x128(12U, 128.0F, 40.0F, 0.125F));
        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                        sample.Draws.size() == 2U;
        const auto rowW = [&](size_t idx, size_t r) {
            return sample.Draws[idx].VertexUniforms.has_value()
                       ? sample.Draws[idx].VertexUniforms->Floats[r][3]
                       : sample.Draws[idx].BasePlan->VertexShader.Uniforms.Floats[r][3];
        };
        Check(ok && Near(rowW(0, 4U), 114.0F) && Near(rowW(1, 4U), 128.0F),
              "RC14 Course Clear: non-unique 256x128 HUD font digit slot shift snaps to current");
    }

    // RC7 HUD digit split guard:
    //  0: PictureFont20 draws with identical WideCanvasShift (-1.0) but disjoint
    //     viewports (e.g. unmoved full-screen vs compact relocated timer) -> SNAP.
    //  1: Smooth per-step HUD viewport glide (e.g. Course Clear tally) -> INTERPOLATE.
    //  2: NDC unit-quad digit (basis=0.08, dTrans=1.5 NDC = 300px) -> SNAP.
    //  3: NDC unit-quad smooth 16px slide (basis=0.08, dTrans=0.08 NDC) -> INTERPOLATE.
    {
        const auto makeHudDigit = [&](uint64_t sub, uint64_t key, float basis, float tx,
                                      int16_t cornerY, float halfH, float wideShift) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 6U, flat, 0.0F, 0.0F, 1.0F);
            plan.VertexShader.StateKey = key;
            plan.FragmentShader.StateKey = key + 500U;
            plan.State.Viewport.CornerX = 0;
            plan.State.Viewport.CornerY = cornerY;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = halfH;
            plan.State.Viewport.WidePlacement = 2U;
            plan.State.Viewport.WideCanvasShift = wideShift;
            Sm3dlPicaVulkanTextureBinding tex;
            tex.Slot = 0U;
            tex.State.Enabled = true;
            tex.State.Width = 32U;
            tex.State.Height = 256U;
            tex.State.PhysicalAddress = 0x18700000U;
            plan.Textures.push_back(tex);
            plan.State.FlatRows.Known = true;
            plan.State.FlatRows.Read = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.State.FlatRows.PositionOnly = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.VertexShader.Uniforms.Floats[4] = {basis, 0.0F, 0.0F, tx};
            plan.VertexShader.Uniforms.Floats[5] = {0.0F, basis, 0.0F, 0.0F};
            return plan;
        };
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 990U;
        f1.Sequence = 991U;
        f0.Draws.push_back(makeHudDigit(1U, 9951U, 1.0F, 340.0F, 0, 200.0F, -1.0F));
        f1.Draws.push_back(makeHudDigit(11U, 9951U, 1.0F, 356.0F, 6, 124.0F, -1.0F));
        f0.Draws.push_back(makeHudDigit(2U, 9952U, 1.0F, 340.0F, 10, 124.0F, -1.0F));
        f1.Draws.push_back(makeHudDigit(12U, 9952U, 1.0F, 356.0F, 16, 128.0F, -1.0F));
        f0.Draws.push_back(makeHudDigit(3U, 9953U, 0.08F, -0.75F, 6, 124.0F, -1.0F));
        f1.Draws.push_back(makeHudDigit(13U, 9953U, 0.08F, 0.75F, 6, 124.0F, -1.0F));
        f0.Draws.push_back(makeHudDigit(4U, 9954U, 0.08F, 0.50F, 6, 124.0F, -1.0F));
        f1.Draws.push_back(makeHudDigit(14U, 9954U, 0.08F, 0.58F, 6, 124.0F, -1.0F));

        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                        sample.Draws.size() == 4U;
        const auto rowW = [&](size_t idx, size_t r) {
            return sample.Draws[idx].VertexUniforms.has_value()
                       ? sample.Draws[idx].VertexUniforms->Floats[r][3]
                       : sample.Draws[idx].BasePlan->VertexShader.Uniforms.Floats[r][3];
        };
        Check(ok && Near(rowW(0, 4U), 356.0F),
              "RC7 HUD guard: disjoint flat viewports snap even with matching WideCanvasShift");
        Check(ok && Near(rowW(1, 4U), 348.0F),
              "RC7 HUD guard: smooth per-step viewport glide still interpolates");
        Check(ok && Near(rowW(2, 4U), 0.75F),
              "RC7 HUD guard: NDC unit-quad cross-screen jump snaps to current");
        Check(ok && Near(rowW(3, 4U), 0.54F),
              "RC7 HUD guard: NDC unit-quad smooth 16px slide still interpolates");
        // The glide moved the corner by 6 px with the size: the in-between
        // frame sits between the two, not at the current step's corner.
        Check(ok && sample.Draws[1].Viewport.has_value() && sample.Draws[1].Viewport->CornerY == 13 &&
                  Near(sample.Draws[1].Viewport->HalfHeight, 126.0F) &&
                  Near(sample.Draws[1].Viewport->WideCanvasShift, -1.0F),
              "v0.3.1 HUD glide: the in-between frame blends the viewport corner with its size");
        // The two disjoint viewports keep the current step's placement.
        Check(ok && (!sample.Draws[0].Viewport.has_value() ||
                     (sample.Draws[0].Viewport->CornerY == 6 &&
                      Near(sample.Draws[0].Viewport->WideCanvasShift, -1.0F))),
              "v0.3.1 HUD glide: disjoint viewports keep the current corner");
    }

    // v0.3.1 Course Clear tally: the timer and the coin counter leave their
    // corners for the centre, so every step changes the canvas shift, the
    // corner and the size of their digits together with the guest's own rows.
    //  0: eased glide (shift -1.0 -> -0.875, corner +4/+6, size -4) -> all of
    //     it lands half way in the in-between frame.
    //  1: a draw paired across two anchors (shift -1 -> 0) -> current.
    //  2: a glide faster than one element moves (shift step 0.55) -> current.
    //  3: peak Normal-HUD coin counter ease step (shift -1.0 -> -0.72,
    //     dCornerY=-44, dHalfH=+26) -> lands half way.
    //  4: peak Small-HUD coin counter ease step (shift -1.0 -> -0.68,
    //     dCornerY=-62, dHalfH=+34) -> lands half way.
    //  5: opposite-sign shift within 0.45 (-0.2 -> +0.2, step 0.4) -> current.
    {
        const auto makeTallyDigit = [&](uint64_t sub, uint64_t key, float tx, int16_t cornerX, int16_t cornerY,
                                        float halfW, float halfH, float wideShift) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 6U, flat, 0.0F, 0.0F, 1.0F);
            plan.VertexShader.StateKey = key;
            plan.FragmentShader.StateKey = key + 500U;
            plan.State.Viewport.CornerX = cornerX;
            plan.State.Viewport.CornerY = cornerY;
            plan.State.Viewport.HalfWidth = halfW;
            plan.State.Viewport.HalfHeight = halfH;
            plan.State.Viewport.WidePlacement = 2U;
            plan.State.Viewport.WideCanvasShift = wideShift;
            Sm3dlPicaVulkanTextureBinding tex;
            tex.Slot = 0U;
            tex.State.Enabled = true;
            tex.State.Width = 32U;
            tex.State.Height = 256U;
            tex.State.PhysicalAddress = 0x18720000U;
            plan.Textures.push_back(tex);
            plan.State.FlatRows.Known = true;
            plan.State.FlatRows.Read = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.State.FlatRows.PositionOnly = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.VertexShader.Uniforms.Floats[4] = {1.0F, 0.0F, 0.0F, tx};
            plan.VertexShader.Uniforms.Floats[5] = {0.0F, 1.0F, 0.0F, 0.0F};
            return plan;
        };
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 994U;
        f1.Sequence = 995U;
        f0.Draws.push_back(makeTallyDigit(1U, 9961U, 340.0F, 10, 20, 120.0F, 124.0F, -1.0F));
        f1.Draws.push_back(makeTallyDigit(11U, 9961U, 344.0F, 14, 26, 116.0F, 120.0F, -0.875F));
        f0.Draws.push_back(makeTallyDigit(2U, 9962U, 340.0F, 10, 20, 120.0F, 124.0F, -1.0F));
        f1.Draws.push_back(makeTallyDigit(12U, 9962U, 344.0F, 14, 26, 116.0F, 120.0F, 0.0F));
        f0.Draws.push_back(makeTallyDigit(3U, 9963U, 340.0F, 10, 20, 120.0F, 124.0F, -1.0F));
        f1.Draws.push_back(makeTallyDigit(13U, 9963U, 344.0F, 14, 26, 116.0F, 120.0F, -0.45F));
        f0.Draws.push_back(makeTallyDigit(4U, 9964U, 340.0F, 120, 160, 72.0F, 116.0F, -1.0F));
        f1.Draws.push_back(makeTallyDigit(14U, 9964U, 344.0F, 100, 116, 86.0F, 142.0F, -0.72F));
        f0.Draws.push_back(makeTallyDigit(5U, 9965U, 340.0F, 140, 190, 56.0F, 88.0F, -1.0F));
        f1.Draws.push_back(makeTallyDigit(15U, 9965U, 344.0F, 112, 128, 76.0F, 122.0F, -0.68F));
        f0.Draws.push_back(makeTallyDigit(6U, 9966U, 340.0F, 10, 20, 120.0F, 124.0F, -0.2F));
        f1.Draws.push_back(makeTallyDigit(16U, 9966U, 344.0F, 14, 26, 116.0F, 120.0F, 0.2F));

        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                        sample.Draws.size() == 6U;
        const auto rowW = [&](size_t idx) {
            return sample.Draws[idx].VertexUniforms.has_value()
                       ? sample.Draws[idx].VertexUniforms->Floats[4][3]
                       : sample.Draws[idx].BasePlan->VertexShader.Uniforms.Floats[4][3];
        };
        const auto placedAtCurrent = [&](size_t idx, float shift) {
            const Sm3dlPicaViewportState& viewport = sample.Draws[idx].Viewport.has_value()
                                                         ? *sample.Draws[idx].Viewport
                                                         : sample.Draws[idx].BasePlan->State.Viewport;
            return viewport.CornerX == 14 && viewport.CornerY == 26 && Near(viewport.WideCanvasShift, shift);
        };
        Check(ok && Near(rowW(0), 342.0F),
              "v0.3.1 Course Clear tally: the guest's own rows blend during the eased glide");
        Check(ok && sample.Draws[0].Viewport.has_value() && sample.Draws[0].Viewport->CornerX == 12 &&
                  sample.Draws[0].Viewport->CornerY == 23 &&
                  Near(sample.Draws[0].Viewport->HalfWidth, 118.0F) &&
                  Near(sample.Draws[0].Viewport->HalfHeight, 122.0F) &&
                  Near(sample.Draws[0].Viewport->WideCanvasShift, -0.9375F),
              "v0.3.1 Course Clear tally: corner, size and canvas shift land half way");
        Check(ok && Near(rowW(1), 344.0F) && placedAtCurrent(1, 0.0F),
              "v0.3.1 Course Clear tally: a pair across two anchors snaps to current");
        Check(ok && Near(rowW(2), 344.0F) && placedAtCurrent(2, -0.45F),
              "v0.3.1 Course Clear tally: a canvas shift step past one element's glide snaps to current");
        Check(ok && Near(rowW(3), 342.0F) && sample.Draws[3].Viewport.has_value() &&
                  sample.Draws[3].Viewport->CornerX == 110 &&
                  sample.Draws[3].Viewport->CornerY == 138 &&
                  Near(sample.Draws[3].Viewport->HalfWidth, 79.0F) &&
                  Near(sample.Draws[3].Viewport->HalfHeight, 129.0F) &&
                  Near(sample.Draws[3].Viewport->WideCanvasShift, -0.86F),
              "v0.3.1 Course Clear tally: Normal-HUD peak coin counter glide lands half way");
        Check(ok && Near(rowW(4), 342.0F) && sample.Draws[4].Viewport.has_value() &&
                  sample.Draws[4].Viewport->CornerX == 126 &&
                  sample.Draws[4].Viewport->CornerY == 159 &&
                  Near(sample.Draws[4].Viewport->HalfWidth, 66.0F) &&
                  Near(sample.Draws[4].Viewport->HalfHeight, 105.0F) &&
                  Near(sample.Draws[4].Viewport->WideCanvasShift, -0.84F),
              "v0.3.1 Course Clear tally: Small-HUD peak coin counter glide lands half way");
        Check(ok && Near(rowW(5), 344.0F) && placedAtCurrent(5, 0.2F),
              "v0.3.1 Course Clear tally: opposite-sign shift across centre snaps to current");
    }

    // NoPlacementGlide atomic vertical repositioning (bottom-aligned subtitles):
    // When WidePlacement == 2 with NoPlacementGlide == true shifts CornerX
    // (e.g. a new subtitle line wraps in), the matched line snaps to current
    // CornerX at alpha = 0.5 instead of half-stepping into the newly added line.
    {
        const auto makeAlignedLine = [&](uint64_t sub, uint64_t key, int16_t cornerX, bool noGlide) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 6U, flat, 0.0F, 0.0F, 1.0F);
            plan.VertexShader.StateKey = key;
            plan.FragmentShader.StateKey = key + 500U;
            plan.State.Viewport.CornerX = cornerX;
            plan.State.Viewport.CornerY = 40;
            plan.State.Viewport.HalfWidth = 100.0F;
            plan.State.Viewport.HalfHeight = 132.0F;
            plan.State.Viewport.WidePlacement = 2U;
            plan.State.Viewport.NoPlacementGlide = noGlide;
            plan.State.Viewport.WideCanvasShift = 0.0F;
            Sm3dlPicaVulkanTextureBinding tex;
            tex.Slot = 0U;
            tex.State.Enabled = true;
            tex.State.Width = 256U;
            tex.State.Height = 256U;
            tex.State.PhysicalAddress = 0x18740000U;
            plan.Textures.push_back(tex);
            return plan;
        };
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 996U;
        f1.Sequence = 997U;
        // 0: NoPlacementGlide == true -> snaps to current CornerX = -22.
        f0.Draws.push_back(makeAlignedLine(1U, 9971U, -8, true));
        f1.Draws.push_back(makeAlignedLine(11U, 9971U, -22, true));
        // 1: NoPlacementGlide == false -> glides halfway to CornerX = -15.
        f0.Draws.push_back(makeAlignedLine(2U, 9972U, -8, false));
        f1.Draws.push_back(makeAlignedLine(12U, 9972U, -22, false));

        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                        sample.Draws.size() == 2U;
        const auto cornerXOf = [&](size_t idx) {
            return sample.Draws[idx].Viewport.has_value()
                       ? sample.Draws[idx].Viewport->CornerX
                       : sample.Draws[idx].BasePlan->State.Viewport.CornerX;
        };
        Check(ok && cornerXOf(0U) == -22,
              "NoPlacementGlide=true must snap CornerX atomically to current on in-between frames");
        Check(ok && cornerXOf(1U) == -15,
              "NoPlacementGlide=false must continue gliding CornerX halfway on in-between frames");
    }

    // RC7 stencil raycast-height snap guard:
    //  0: StrictUnique stencil shadow volume gliding over flat ground (constant
    //     Y extrusion) still interpolates smoothly at 60 FPS.
    //  1: StrictUnique stencil shadow volume whose vertical extrusion jumps
    //     sharply (ledge/cliff raycast snap, ScaleCost > 12) snaps its own rows
    //     to current (camera-only) instead of holding a retracted wall streak.
    {
        auto snapProg = Program(true, true);
        snapProg->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::vector<uint32_t>{
            (0x02U << 26U) | (1U << 19U) | ((0x20U + 25U) << 12U),
            (0x02U << 26U) | (1U << 19U) | ((0x20U + 26U) << 12U),
            (0x02U << 26U) | (1U << 19U) | ((0x20U + 27U) << 12U),
            (0x02U << 26U) | ((0x20U + 86U) << 12U),
            0x22U << 26U,
        });
        const Kind snapKind{"rc7 stencil snap", snapProg, 8U, true};
        auto makeStencilVolume = [&](uint64_t sub, uint64_t key, float x, float yScale, float camX) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, key, snapKind, 0.0F, 0.0F, 0.0F);
            plan.VertexShader.Uniforms.Floats[90] = {1.0F, 0.0F, 0.0F, camX};
            plan.VertexShader.Uniforms.Floats[91] = {0.0F, 1.0F, 0.0F, 0.0F};
            plan.VertexShader.Uniforms.Floats[92] = {0.0F, 0.0F, 1.0F, 0.0F};
            plan.VertexShader.Uniforms.Floats[25] = {25.0F, 0.0F, 0.0F, x};
            plan.VertexShader.Uniforms.Floats[26] = {0.0F, yScale, 0.0F, 0.0F};
            plan.VertexShader.Uniforms.Floats[27] = {0.0F, 0.0F, 25.0F, 0.0F};
            return plan;
        };
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 995U;
        f1.Sequence = 996U;
        f0.Draws.push_back(makeStencilVolume(1U, 9971U, 10.0F, 100.0F, 0.0F));
        f1.Draws.push_back(makeStencilVolume(11U, 9971U, 20.0F, 100.0F, 4.0F));
        f0.Draws.push_back(makeStencilVolume(2U, 9972U, 50.0F, 300.0F, 0.0F));
        f1.Draws.push_back(makeStencilVolume(12U, 9972U, 56.0F, 60.0F, 4.0F));

        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                        sample.Draws.size() == 2U;
        const auto rowComp = [&](size_t idx, size_t r, size_t c) {
            return sample.Draws[idx].VertexUniforms.has_value()
                       ? sample.Draws[idx].VertexUniforms->Floats[r][c]
                       : sample.Draws[idx].BasePlan->VertexShader.Uniforms.Floats[r][c];
        };
        Check(ok && Near(rowComp(0, 25U, 3U), 15.0F) && Near(rowComp(0, 90U, 3U), 2.0F),
              "RC7 stencil snap: flat-ground gliding shadow volume still interpolates at 60 FPS");
        Check(ok && Near(rowComp(1, 26U, 1U), 60.0F) && Near(rowComp(1, 25U, 3U), 56.0F) &&
                  Near(rowComp(1, 90U, 3U), 2.0F),
              "RC7 stencil snap: raycast height snap on StrictUnique shadow volume uses camera-only");
    }

    // Zero-drop sprint: verify bit-exact caching in ResolveConstantIndexedUniformReads
    // (1A: discrete attribute and discrete float uniform taint), runPaletteScan
    // Pass-1-to-Pass-2 decomposition reuse (1B: normal + translation-only + root-rel
    // rejection retry), and DirectRigidMemoTable (1C: repeated 3x4 matrices + alpha).
    {
        // 1A: MOVA from PerInstance attribute v1 vs from discrete float uniform c0.
        // Swizzle descriptor 0: identity xyzw, write mask 0xF (0x1B << 5 | 0xF = 0x36F ->
        // in PICA operand descriptor: mask=bits[0..3]=0xF, src1 neg=bit4=0, swz=bits[5..12]=0x1B).
        // Wait: MOVA write mask 0xC writes a0.x and a0.y; desc=0x0000036F has mask=0xF,
        // src1 identity pos (selectors=0x1B, neg=0), src2 identity pos (selectors=0x1B, neg=0).
        const uint32_t kDescIdentity = 0x0000036FU | (0x1BU << 14U);
        auto makeMovaProg = [&](uint32_t movaSrcReg) {
            auto prog = Program(true, true);
            prog->InstanceId = 0U;
            // MOVA a0.xy, srcReg ; DP4 o0, c25[a0.x], v0 ; DP4 o0, c26[a0.x], v0 ;
            // DP4 o0, c27[a0.x], v0 ; DP4 o0, c86, v0 ; END
            prog->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::vector<uint32_t>{
                (0x12U << 26U) | (movaSrcReg << 12U) | 0U,
                (0x02U << 26U) | (1U << 19U) | ((0x20U + 25U) << 12U) | 0U,
                (0x02U << 26U) | (1U << 19U) | ((0x20U + 26U) << 12U) | 0U,
                (0x02U << 26U) | (1U << 19U) | ((0x20U + 27U) << 12U) | 0U,
                (0x02U << 26U) | ((0x20U + 86U) << 12U) | 0U,
                0x22U << 26U,
            });
            prog->SwizzleWords = std::make_shared<std::vector<uint32_t>>(std::vector<uint32_t>{kDescIdentity});
            return prog;
        };
        auto setRotZ = [](Sm3dlPicaVertexUniformState& u, size_t row, float deg, float tx) {
            const float rad = deg * 3.14159265358979323846F / 180.0F;
            const float c = std::cos(rad);
            const float s = std::sin(rad);
            u.Floats[row + 0U] = {c, -s, 0.0F, tx};
            u.Floats[row + 1U] = {s, c, 0.0F, 0.0F};
            u.Floats[row + 2U] = {0.0F, 0.0F, 1.0F, 0.0F};
        };
        auto makeIndexedDraw = [&](uint64_t sub, uint64_t key, const Kind& k,
                                   float fixedBoneIdx, float c0Index,
                                   bool activeSlot28, float deg, float tx,
                                   float poisonW) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, key, k, 0.0F, 0.0F, 0.0F);
            // Binding 0: PerVertex v0; Binding 1: PerInstance v1 (float bone index).
            Sm3dlPicaVulkanVertexBinding b0;
            b0.Binding = 0U;
            b0.ByteStride = 16U;
            b0.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
            b0.Bytes.assign(16U, 0U);
            Sm3dlPicaVulkanVertexBinding b1;
            b1.Binding = 1U;
            b1.ByteStride = 16U;
            b1.InputRate = Sm3dlPicaVertexInputRate::PerInstance;
            b1.Bytes.resize(16U, 0U);
            std::memcpy(b1.Bytes.data(), &fixedBoneIdx, sizeof(float));
            plan.VertexBindings.push_back(std::move(b0));
            plan.VertexBindings.push_back(std::move(b1));
            Sm3dlPicaVulkanVertexAttribute a0;
            a0.Location = 0U;
            a0.Binding = 0U;
            a0.Format = Sm3dlPicaVertexFormat::Float;
            a0.ComponentCount = 4U;
            Sm3dlPicaVulkanVertexAttribute a1;
            a1.Location = 1U;
            a1.Binding = 1U;
            a1.Format = Sm3dlPicaVertexFormat::Float;
            a1.ComponentCount = 4U;
            plan.VertexAttributes.push_back(a0);
            plan.VertexAttributes.push_back(a1);
            plan.VertexShader.Uniforms.Floats[0] = {c0Index, 0.0F, 0.0F, 1.0F};
            const size_t activeRow = activeSlot28 ? 28U : 25U;
            const size_t poisonRow = activeSlot28 ? 25U : 28U;
            setRotZ(plan.VertexShader.Uniforms, activeRow, deg, tx);
            // Put a changing singular matrix in the unread neighbour slot so any
            // cache collision or fallback to unpruned palette scan fails slerp
            // (falling back to linear 0.5 instead of cos(45 deg) = 0.7071).
            plan.VertexShader.Uniforms.Floats[poisonRow + 0U] = {1.0F, 0.0F, 0.0F, 0.0F};
            plan.VertexShader.Uniforms.Floats[poisonRow + 1U] = {0.0F, 0.0F, 0.0F, poisonW};
            plan.VertexShader.Uniforms.Floats[poisonRow + 2U] = {0.0F, 0.0F, 1.0F, 0.0F};
            return plan;
        };

        // 1A-i: PerInstance attribute controls MOVA (draws 0 & 1 share v1=0 -> cache hit;
        // draw 2 uses v1=3 -> distinct cached entry targeting c28..c30).
        const Kind attrMovaKind{"1A attr mova", makeMovaProg(1U), 8U, false};
        // 1A-ii: Discrete float uniform c0 controls MOVA (draw 3 uses c0=0, draw 4 uses c0=3).
        const Kind uniMovaKind{"1A uni mova", makeMovaProg(0x20U + 0U), 8U, false};
        Sm3dlPicaVisualFrame fA0, fA1;
        fA0.Sequence = 1001U;
        fA1.Sequence = 1002U;
        fA0.Draws.push_back(makeIndexedDraw(1U, 10001U, attrMovaKind, 0.0F, 0.0F, false, 0.0F, 10.0F, 0.0F));
        fA1.Draws.push_back(makeIndexedDraw(11U, 10001U, attrMovaKind, 0.0F, 0.0F, false, 90.0F, 20.0F, 5.0F));
        fA0.Draws.push_back(makeIndexedDraw(2U, 10002U, attrMovaKind, 0.0F, 0.0F, false, 0.0F, 10.0F, 0.0F));
        fA1.Draws.push_back(makeIndexedDraw(12U, 10002U, attrMovaKind, 0.0F, 0.0F, false, 90.0F, 20.0F, 5.0F));
        fA0.Draws.push_back(makeIndexedDraw(3U, 10003U, attrMovaKind, 3.0F, 0.0F, true, 0.0F, 30.0F, 0.0F));
        fA1.Draws.push_back(makeIndexedDraw(13U, 10003U, attrMovaKind, 3.0F, 0.0F, true, 90.0F, 40.0F, 5.0F));
        fA0.Draws.push_back(makeIndexedDraw(4U, 10004U, uniMovaKind, 0.0F, 0.0F, false, 0.0F, 50.0F, 0.0F));
        fA1.Draws.push_back(makeIndexedDraw(14U, 10004U, uniMovaKind, 0.0F, 0.0F, false, 90.0F, 60.0F, 5.0F));
        fA0.Draws.push_back(makeIndexedDraw(5U, 10005U, uniMovaKind, 0.0F, 3.0F, true, 0.0F, 70.0F, 0.0F));
        fA1.Draws.push_back(makeIndexedDraw(15U, 10005U, uniMovaKind, 0.0F, 3.0F, true, 90.0F, 80.0F, 5.0F));

        Sm3dlPicaVisualTransitionStats stats1A;
        Sm3dlPicaVisualFrameViewSample sample1A;
        const bool ok1A =
            AnalyzeAndSampleSm3dlPicaVisualFrameView(fA0, fA1, 0.5F, stats1A, sample1A) &&
            sample1A.Draws.size() == 5U;
        const float kCos45 = std::sqrt(0.5F);
        const auto getRow = [](const Sm3dlPicaVisualFrameViewSample& s, size_t idx, size_t r) {
            return s.Draws[idx].VertexUniforms.has_value()
                       ? s.Draws[idx].VertexUniforms->Floats[r]
                       : s.Draws[idx].BasePlan->VertexShader.Uniforms.Floats[r];
        };
        Check(ok1A && Near(getRow(sample1A, 0, 25U)[0], kCos45) && Near(getRow(sample1A, 0, 25U)[3], 15.0F) &&
                  Near(getRow(sample1A, 1, 25U)[0], kCos45) && Near(getRow(sample1A, 1, 25U)[3], 15.0F),
              "1A/1C cache: repeated constant-indexed rigid draws slerp identically");
        Check(ok1A && Near(getRow(sample1A, 2, 28U)[0], kCos45) && Near(getRow(sample1A, 2, 28U)[3], 35.0F),
              "1A cache: distinct PerInstance MOVA attribute resolves distinct uniform rows");
        Check(ok1A && Near(getRow(sample1A, 3, 25U)[0], kCos45) && Near(getRow(sample1A, 3, 25U)[3], 55.0F) &&
                  Near(getRow(sample1A, 4, 28U)[0], kCos45) && Near(getRow(sample1A, 4, 28U)[3], 75.0F),
              "1A cache: discrete float uniform taint distinguishes c0=0 vs c0=3");

        // 1B: Multi-bone palette Pass-1-to-Pass-2 reuse (small rotation < 12 deg ->
        // direct Pass 2 reuse with translation-only bone + unchanged bone, and large
        // rotation with incoherent child -> root-relative rejection retry reusing preSlots).
        auto palProg = Program(true, true);
        palProg->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::vector<uint32_t>{
            (0x02U << 26U) | (1U << 19U) | ((0x20U + 25U) << 12U),
            (0x02U << 26U) | (1U << 19U) | ((0x20U + 26U) << 12U),
            (0x02U << 26U) | (1U << 19U) | ((0x20U + 27U) << 12U),
            (0x02U << 26U) | ((0x20U + 86U) << 12U),
            0x22U << 26U,
        });
        const Kind palKind{"1B palette", palProg, 12U, false};
        Sm3dlPicaVisualFrame fB0, fB1;
        fB0.Sequence = 1011U;
        fB1.Sequence = 1012U;
        // Draw 0: small-angle multi-bone palette (bone 0 rotates 8 deg, bone 1 translates only,
        // bone 2 unchanged rigid).
        auto b0Prev = Draw(1U, 10011U, palKind, 0.0F, 0.0F, 0.0F);
        auto b0Cur = Draw(11U, 10011U, palKind, 0.0F, 0.0F, 0.0F);
        setRotZ(b0Prev.VertexShader.Uniforms, 25U, 0.0F, 0.0F);
        setRotZ(b0Cur.VertexShader.Uniforms, 25U, 8.0F, 4.0F);
        setRotZ(b0Prev.VertexShader.Uniforms, 28U, 30.0F, 10.0F);
        setRotZ(b0Cur.VertexShader.Uniforms, 28U, 30.0F, 22.0F);
        setRotZ(b0Prev.VertexShader.Uniforms, 31U, 45.0F, 5.0F);
        setRotZ(b0Cur.VertexShader.Uniforms, 31U, 45.0F, 5.0F);
        fB0.Draws.push_back(std::move(b0Prev));
        fB1.Draws.push_back(std::move(b0Cur));
        // Draw 1: root turns 20 deg, two children follow root (activating root-relative),
        // third child jumps 200 units relative to root (forcing rootRelativeRejected retry
        // that reuses Pass 1 cached decompositions).
        auto b1Prev = Draw(2U, 10012U, palKind, 0.0F, 0.0F, 0.0F);
        auto b1Cur = Draw(12U, 10012U, palKind, 0.0F, 0.0F, 0.0F);
        setRotZ(b1Prev.VertexShader.Uniforms, 25U, 0.0F, 0.0F);
        setRotZ(b1Cur.VertexShader.Uniforms, 25U, 20.0F, 0.0F);
        setRotZ(b1Prev.VertexShader.Uniforms, 28U, 0.0F, 10.0F);
        setRotZ(b1Cur.VertexShader.Uniforms, 28U, 22.0F, 10.0F);
        setRotZ(b1Prev.VertexShader.Uniforms, 31U, 0.0F, 20.0F);
        setRotZ(b1Cur.VertexShader.Uniforms, 31U, 24.0F, 20.0F);
        setRotZ(b1Prev.VertexShader.Uniforms, 34U, 0.0F, 0.0F);
        setRotZ(b1Cur.VertexShader.Uniforms, 34U, 20.0F, 200.0F);
        fB0.Draws.push_back(std::move(b1Prev));
        fB1.Draws.push_back(std::move(b1Cur));

        Sm3dlPicaVisualTransitionStats stats1B;
        Sm3dlPicaVisualFrameViewSample sample1B;
        const bool ok1B =
            AnalyzeAndSampleSm3dlPicaVisualFrameView(fB0, fB1, 0.5F, stats1B, sample1B) &&
            sample1B.Draws.size() == 2U;
        const float kCos4 = std::cos(4.0F * 3.14159265358979323846F / 180.0F);
        const float kCos10 = std::cos(10.0F * 3.14159265358979323846F / 180.0F);
        Check(ok1B && Near(getRow(sample1B, 0, 25U)[0], kCos4) && Near(getRow(sample1B, 0, 25U)[3], 2.0F) &&
                  Near(getRow(sample1B, 0, 28U)[3], 16.0F) && Near(getRow(sample1B, 0, 31U)[3], 5.0F),
              "1B cache: Pass-1-to-Pass-2 palette reuse blends rigid + translation-only + unchanged bones");
        Check(ok1B && Near(getRow(sample1B, 1, 25U)[0], kCos10) && Near(getRow(sample1B, 1, 34U)[3], 100.0F),
              "1B cache: root-relative rejection retry reuses Pass 1 cached bone decompositions");

        // 1C: Direct rigid uniform matrix memo distinguishes alpha (0.25 vs 0.50).
        auto dirProg = Program(true, false);
        dirProg->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::vector<uint32_t>{
            (0x02U << 26U) | ((0x20U + 25U) << 12U),
            (0x02U << 26U) | ((0x20U + 26U) << 12U),
            (0x02U << 26U) | ((0x20U + 27U) << 12U),
            (0x02U << 26U) | ((0x20U + 86U) << 12U),
            0x22U << 26U,
        });
        const Kind dirKind{"1C direct", dirProg, 12U, false};
        Sm3dlPicaVisualFrame fC0, fC1;
        fC0.Sequence = 1021U;
        fC1.Sequence = 1022U;
        for (uint64_t i = 0; i < 3U; ++i) {
            auto dp = Draw(1U + i, 10021U + i, dirKind, 0.0F, 0.0F, 0.0F);
            auto dc = Draw(11U + i, 10021U + i, dirKind, 0.0F, 0.0F, 0.0F);
            setRotZ(dp.VertexShader.Uniforms, 25U, 0.0F, 10.0F);
            setRotZ(dc.VertexShader.Uniforms, 25U, 90.0F, 50.0F);
            fC0.Draws.push_back(std::move(dp));
            fC1.Draws.push_back(std::move(dc));
        }
        Sm3dlPicaVisualTransitionStats stats1C;
        Sm3dlPicaVisualFrameViewSample sample1C50, sample1C25;
        const bool ok1C50 =
            AnalyzeAndSampleSm3dlPicaVisualFrameView(fC0, fC1, 0.5F, stats1C, sample1C50) &&
            sample1C50.Draws.size() == 3U;
        const bool ok1C25 =
            AnalyzeAndSampleSm3dlPicaVisualFrameView(fC0, fC1, 0.25F, stats1C, sample1C25) &&
            sample1C25.Draws.size() == 3U;
        const float kCos225 = std::cos(22.5F * 3.14159265358979323846F / 180.0F);
        Check(ok1C50 && ok1C25 &&
                  Near(getRow(sample1C50, 0, 25U)[0], kCos45) && Near(getRow(sample1C50, 2, 25U)[3], 30.0F) &&
                  Near(getRow(sample1C25, 0, 25U)[0], kCos225) && Near(getRow(sample1C25, 2, 25U)[3], 20.0F),
              "1C memo: repeated direct 3x4 rigid matrices hit memo and stay exact across alpha values");
    }

    // v0.3.1-rc.4 Course Clear stationary countdown 184 -> 177 regression:
    // A 1.5x-scaled clip-space HUD font digit (basis=0.0075, strictUnique=true)
    // cross-pairing from the timer row down-left to the coin row (~52 px = 0.26 NDC)
    // previously gave dTrans/basis = 34.7 < 48 and blended to half-way down-left.
    // It must snap to current (both VertexUniforms and Viewport), while a smooth
    // 10 px (0.05 NDC) 1.5x-scaled glide still interpolates cleanly.
    {
        const auto makeScaledDigit = [&](uint64_t sub, uint64_t key, float tx, float ty, int16_t cornerY) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 6U, flat, 0.0F, 0.0F, 1.0F);
            plan.VertexShader.StateKey = key;
            plan.FragmentShader.StateKey = key + 500U;
            plan.State.Viewport.CornerX = 0;
            plan.State.Viewport.CornerY = cornerY;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = 200.0F;
            plan.State.Viewport.WidePlacement = 2U;
            plan.State.Viewport.WideCanvasShift = 0.0F;
            Sm3dlPicaVulkanTextureBinding tex;
            tex.Slot = 0U;
            tex.State.Enabled = true;
            tex.State.Width = 32U;
            tex.State.Height = 256U;
            tex.State.PhysicalAddress = 0x18740000U;
            plan.Textures.push_back(tex);
            plan.State.FlatRows.Known = true;
            plan.State.FlatRows.Read = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.State.FlatRows.PositionOnly = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.VertexShader.Uniforms.Floats[4] = {0.0075F, 0.0F, 0.0F, tx};
            plan.VertexShader.Uniforms.Floats[5] = {0.0F, 0.0075F, 0.0F, ty};
            return plan;
        };
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 1030U;
        f1.Sequence = 1031U;
        // Draw 0: 1.5x-scaled 52 px cross-row jump (dTrans=(-0.223, +0.133)) + viewport shift -> SNAP BOTH.
        f0.Draws.push_back(makeScaledDigit(1U, 10041U, 0.100F, 0.050F, 10));
        f1.Draws.push_back(makeScaledDigit(11U, 10041U, -0.123F, 0.183F, 16));
        // Draw 1: 1.5x-scaled smooth 10 px slide (dTrans=0.050) -> INTERPOLATE.
        f0.Draws.push_back(makeScaledDigit(2U, 10042U, 0.100F, 0.050F, 10));
        f1.Draws.push_back(makeScaledDigit(12U, 10042U, 0.150F, 0.050F, 14));

        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                        sample.Draws.size() == 2U;
        const auto rowW = [&](size_t idx, size_t r) {
            return sample.Draws[idx].VertexUniforms.has_value()
                       ? sample.Draws[idx].VertexUniforms->Floats[r][3]
                       : sample.Draws[idx].BasePlan->VertexShader.Uniforms.Floats[r][3];
        };
        const int16_t vp0Y = sample.Draws[0].Viewport.has_value()
                                 ? sample.Draws[0].Viewport->CornerY
                                 : sample.Draws[0].BasePlan->State.Viewport.CornerY;
        Check(ok && Near(rowW(0, 4U), -0.123F) && Near(rowW(0, 5U), 0.183F) && vp0Y == 16,
              "v0.3.1-rc.4 Course Clear: 1.5x-scaled 52px digit jump snaps both uniforms and viewport");
        Check(ok && Near(rowW(1, 4U), 0.125F) && sample.Draws[1].Viewport.has_value() &&
                  sample.Draws[1].Viewport->CornerY == 12,
              "v0.3.1-rc.4 Course Clear: 1.5x-scaled smooth 10px digit slide still interpolates");
    }

    // v0.3.1 Course Clear countdown basis-rotation, fragment-uniform, and
    // per-vertex HUD font guards:
    //  0: PictureFont20 digit cross-pair with 15-deg rotation + 0.75x scale jump
    //     and dark->white FragmentUniforms + BlendConstantColor change must snap
    //     vertex uniforms, viewport, fragment uniforms, and blend color together.
    //  1: PictureFont20 digit with glyph UV swap (otherRowsChanged) + 3% scale
    //     change must snap instead of blending mid-swap.
    //  2: PictureFont20 digit with per-vertex position shift and identical UVs
    //     must be rejected by FlatPerVertexPositionOnly and snap to current.
    {
        struct HudVert {
            float Pos[3];
            float Uv[2];
        };
        const auto makePicDigit = [&](uint64_t sub, uint64_t key, float r00, float r01,
                                      float r10, float r11, float tx, float ty, float uvRow,
                                      int16_t cornerY, std::array<float, 4> fragColor,
                                      std::array<float, 4> blendColor, float vertShiftX) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 6U, flat, 0.0F, 0.0F, 1.0F);
            plan.VertexShader.StateKey = key;
            plan.FragmentShader.StateKey = key + 500U;
            plan.State.Viewport.CornerX = 0;
            plan.State.Viewport.CornerY = cornerY;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = 200.0F;
            plan.State.Viewport.WidePlacement = 2U;
            plan.State.Viewport.WideCanvasShift = 0.0F;
            Sm3dlPicaVulkanTextureBinding tex;
            tex.Slot = 0U;
            tex.State.Enabled = true;
            tex.State.Width = 32U;
            tex.State.Height = 256U;
            tex.State.PhysicalAddress = 0x18740000U;
            plan.Textures.push_back(tex);
            plan.State.FlatRows.Known = true;
            plan.State.FlatRows.Read = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U) | (uint64_t{1} << 7U), 0ULL};
            plan.State.FlatRows.PositionOnly = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.VertexShader.Uniforms.Floats[4] = {r00, r01, 0.0F, tx};
            plan.VertexShader.Uniforms.Floats[5] = {r10, r11, 0.0F, ty};
            plan.VertexShader.Uniforms.Floats[7] = {uvRow, 0.0F, 0.0F, 0.0F};
            plan.FragmentShader.Uniforms.TevConstants[0] = fragColor;
            plan.State.OutputMerger.Blend.ConstantColor = blendColor;
            const std::array<HudVert, 6> verts{{
                {{0.0F + vertShiftX, 0.0F, 0.0F}, {0.0F, 0.0F}},
                {{16.0F + vertShiftX, 0.0F, 0.0F}, {1.0F, 0.0F}},
                {{16.0F + vertShiftX, 16.0F, 0.0F}, {1.0F, 1.0F}},
                {{0.0F + vertShiftX, 0.0F, 0.0F}, {0.0F, 0.0F}},
                {{16.0F + vertShiftX, 16.0F, 0.0F}, {1.0F, 1.0F}},
                {{0.0F + vertShiftX, 16.0F, 0.0F}, {0.0F, 1.0F}},
            }};
            Sm3dlPicaVulkanVertexBinding vb;
            vb.Binding = 0U;
            vb.ByteStride = sizeof(HudVert);
            vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
            vb.Bytes.resize(sizeof(verts));
            std::memcpy(vb.Bytes.data(), verts.data(), sizeof(verts));
            plan.VertexBindings.clear();
            plan.VertexBindings.push_back(std::move(vb));
            plan.VertexAttributes.clear();
            plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 0U});
            plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 2U, 12U});
            return plan;
        };

        const float rad15 = 15.0F * 3.14159265358979323846F / 180.0F;
        const float c15 = 0.75F * std::cos(rad15);
        const float s15 = 0.75F * std::sin(rad15);
        const std::array<float, 4> kDarkGold{0.25F, 0.12F, 0.0F, 1.0F};
        const std::array<float, 4> kDimBlend{0.12F, 0.12F, 0.12F, 0.5F};
        const std::array<float, 4> kWhite{1.0F, 1.0F, 1.0F, 1.0F};
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 1032U;
        f1.Sequence = 1033U;
        // 0: 15-deg rotated + 0.75x shrunk -> upright 1.0x + dark->white color -> SNAP ALL.
        f0.Draws.push_back(makePicDigit(1U, 10051U, c15, -s15, s15, c15, 100.0F, 40.0F, 0.25F, 10,
                                        kDarkGold, kDimBlend, 0.0F));
        f1.Draws.push_back(makePicDigit(11U, 10051U, 1.0F, 0.0F, 0.0F, 1.0F, 106.0F, 42.0F, 0.25F, 14,
                                        kWhite, kWhite, 0.0F));
        // 1: UV swap + 3% basis change -> SNAP ALL.
        f0.Draws.push_back(makePicDigit(2U, 10052U, 1.0F, 0.0F, 0.0F, 1.0F, 100.0F, 40.0F, 0.25F, 10,
                                        kDarkGold, kDimBlend, 0.0F));
        f1.Draws.push_back(makePicDigit(12U, 10052U, 1.03F, 0.0F, 0.0F, 1.03F, 101.0F, 40.0F, 0.50F, 12,
                                        kWhite, kWhite, 0.0F));
        // 2: Per-vertex position shift with identical UVs -> rejected, snaps vertex bytes to current.
        f0.Draws.push_back(makePicDigit(3U, 10053U, 1.0F, 0.0F, 0.0F, 1.0F, 100.0F, 40.0F, 0.25F, 10,
                                        kWhite, kWhite, 0.0F));
        f1.Draws.push_back(makePicDigit(13U, 10053U, 1.0F, 0.0F, 0.0F, 1.0F, 100.0F, 40.0F, 0.25F, 10,
                                        kWhite, kWhite, 12.0F));

        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                        sample.Draws.size() == 3U;
        const auto rowComp = [&](size_t idx, size_t r, size_t c) {
            return sample.Draws[idx].VertexUniforms.has_value()
                       ? sample.Draws[idx].VertexUniforms->Floats[r][c]
                       : sample.Draws[idx].BasePlan->VertexShader.Uniforms.Floats[r][c];
        };
        const auto fragR = [&](size_t idx) {
            return sample.Draws[idx].FragmentUniforms.has_value()
                       ? sample.Draws[idx].FragmentUniforms->TevConstants[0][0]
                       : sample.Draws[idx].BasePlan->FragmentShader.Uniforms.TevConstants[0][0];
        };
        const auto blendR = [&](size_t idx) {
            return sample.Draws[idx].BlendConstantColor.has_value()
                       ? (*sample.Draws[idx].BlendConstantColor)[0]
                       : sample.Draws[idx].BasePlan->State.OutputMerger.Blend.ConstantColor[0];
        };
        const auto vpY = [&](size_t idx) {
            return sample.Draws[idx].Viewport.has_value()
                       ? sample.Draws[idx].Viewport->CornerY
                       : sample.Draws[idx].BasePlan->State.Viewport.CornerY;
        };
        Check(ok && Near(rowComp(0, 4U, 0U), 1.0F) && Near(rowComp(0, 4U, 1U), 0.0F) &&
                  Near(rowComp(0, 4U, 3U), 106.0F) && vpY(0) == 14 &&
                  Near(fragR(0), 1.0F) && Near(blendR(0), 1.0F),
              "v0.3.1 Course Clear: PictureFont20 15-deg rotation + 0.75x scale jump snaps uniforms, viewport, and colors");
        Check(ok && Near(rowComp(1, 4U, 0U), 1.03F) && Near(rowComp(1, 4U, 3U), 101.0F) &&
                  vpY(1) == 12 && Near(fragR(1), 1.0F) && Near(blendR(1), 1.0F),
              "v0.3.1 Course Clear: PictureFont20 UV swap + 3% basis change snaps uniforms, viewport, and colors");
        Check(ok && !sample.Draws[2].HasVertexBindingOverrides,
              "v0.3.1 Course Clear: PictureFont20 per-vertex position shift is rejected and snaps");
    }

    // Velocity-predicted Pass 2 outlier pairing:
    // 1. Multi-step cubic ramp (5 -> 33 -> 63 -> 69 -> 95 -> 112.5 units/tick)
    //    alongside 3+ stationary siblings for BOTH model draws and stencil
    //    shadow draws, including async StepPrePrepare <-> Render transition
    //    handoffs via SyncTemporalHistoryFrom.
    // 2. Cold-start frustum pop-in confirmation: frame k+1 does NOT blend
    //    (zero 1-frame cross-pair risk), while frame k+2 collinear continuation
    //    locks on and blends smoothly at alpha = 0.5.
    {
        const auto makePlacedDraw = [&](const Kind& kind, uint64_t submission, float x, float y, float z) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(submission, 31U, kind, 0.0F, 0.0F, 0.0F);
            auto& u = plan.VertexShader.Uniforms;
            u.Floats[kOwnRow] = {0.0F, 0.0F, 0.0F, 1.0F};
            u.Floats[3] = {1.0F, 0.0F, 0.0F, x};
            u.Floats[4] = {0.0F, 1.0F, 0.0F, y};
            u.Floats[5] = {0.0F, 0.0F, 1.0F, z};
            u.Floats[0x5A] = {1.0F, 0.0F, 0.0F, 0.0F};
            u.Floats[0x5B] = {0.0F, 1.0F, 0.0F, 0.0F};
            u.Floats[0x5C] = {0.0F, 0.0F, 1.0F, 0.0F};
            return plan;
        };
        const auto drawX = [](const Sm3dlPicaVisualFrameViewSample& sample, size_t index) {
            const auto& view = sample.Draws[index];
            const auto& floats =
                view.VertexUniforms ? view.VertexUniforms->Floats : view.BasePlan->VertexShader.Uniforms.Floats;
            return floats[3][3];
        };

        // 1. Cubic ramp for both model and stencil shadow draws, alternating
        //    two Sm3dlPicaPreparedVisualTransition instances across threads
        //    to simulate StepPrePrepare <-> Render handoffs.
        const std::array<float, 6> rampDeltas{{5.0F, 33.0F, 63.0F, 69.0F, 95.0F, 112.5F}};
        for (const bool testStencil : {false, true}) {
            const Kind& activeKind = testStencil ? stencil : model;
            const std::string label = testStencil ? "stencil shadow" : "model";
            Sm3dlPicaPreparedVisualTransition renderTr;
            Sm3dlPicaPreparedVisualTransition asyncTr;
            std::vector<Sm3dlPicaVisualFrame> frames;
            float actorX = 50.0F;
            uint64_t seq = testStencil ? 12000U : 11000U;
            auto pushFrame = [&](float x) {
                Sm3dlPicaVisualFrame frame;
                frame.Sequence = seq++;
                for (int s = 0; s < 4; ++s) {
                    const float sx = 1000.0F + 200.0F * static_cast<float>(s);
                    frame.Draws.push_back(makePlacedDraw(
                        activeKind, frame.Sequence * 100U + static_cast<uint64_t>(s + 1), sx, 0.0F, 0.0F));
                }
                frame.Draws.push_back(makePlacedDraw(activeKind, frame.Sequence * 100U + 9U, x, 0.0F, 0.0F));
                frames.push_back(std::move(frame));
            };
            pushFrame(actorX);
            for (const float delta : rampDeltas) {
                actorX += delta;
                pushFrame(actorX);
            }
            for (size_t step = 0; step < rampDeltas.size(); ++step) {
                const auto& prev = frames[step];
                const auto& cur = frames[step + 1U];
                bool prepared = false;
                if (step % 2U == 0U) {
                    // Simulate async worker thread preparing the transition, then handoff swap.
                    std::thread worker([&] { prepared = asyncTr.Prepare(prev, cur); });
                    worker.join();
                    std::swap(renderTr, asyncTr);
                    asyncTr.SyncTemporalHistoryFrom(renderTr);
                } else {
                    // Simulate synchronous Render-thread fallback preparing the transition.
                    prepared = renderTr.Prepare(prev, cur);
                    asyncTr.SyncTemporalHistoryFrom(renderTr);
                }
                Sm3dlPicaVisualFrameViewSample sample;
                const bool sampled = prepared && renderTr.Sample(prev, cur, 0.5F, sample) &&
                                     sample.Draws.size() == 5U;
                uint8_t matchKind = 255U;
                const int64_t prevIdx = renderTr.PreviousIndexOf(4U, &matchKind);
                const float prevX = prev.Draws[4].VertexShader.Uniforms.Floats[3][3];
                const float curX = cur.Draws[4].VertexShader.Uniforms.Floats[3][3];
                const float expectedMid = 0.5F * (prevX + curX);
                Check(sampled && prevIdx == 4 && matchKind == 1U && Near(drawX(sample, 4U), expectedMid),
                      "velocity-predicted Pass 2 (" + label + " step " + std::to_string(step) +
                          ", delta=" + std::to_string(rampDeltas[step]) +
                          ") pairs strictly and blends to midpoint across thread handoff");
            }
        }

        // 2. Cold-start frustum pop-in bootstrap (1-frame confirmation):
        //    Fast actor enters already moving +100 units/tick alongside 4
        //    stationary siblings. Frame k+1 must NOT blend (zero 1-frame
        //    cross-pair risk), while frame k+2 collinear continuation locks on
        //    and blends cleanly at alpha = 0.5.
        for (const bool testStencil : {false, true}) {
            const Kind& activeKind = testStencil ? stencil : model;
            const std::string label = testStencil ? "stencil shadow" : "model";
            Sm3dlPicaPreparedVisualTransition tr;
            const auto buildFrame = [&](uint64_t seq, float actorX) {
                Sm3dlPicaVisualFrame frame;
                frame.Sequence = seq;
                for (int s = 0; s < 4; ++s) {
                    const float sx = 1000.0F + 200.0F * static_cast<float>(s);
                    frame.Draws.push_back(makePlacedDraw(
                        activeKind, seq * 100U + static_cast<uint64_t>(s + 1), sx, 0.0F, 0.0F));
                }
                frame.Draws.push_back(makePlacedDraw(activeKind, seq * 100U + 9U, actorX, 0.0F, 0.0F));
                return frame;
            };
            const uint64_t baseSeq = testStencil ? 14000U : 13000U;
            const Sm3dlPicaVisualFrame f0 = buildFrame(baseSeq, 100.0F);
            const Sm3dlPicaVisualFrame f1 = buildFrame(baseSeq + 1U, 200.0F);
            const Sm3dlPicaVisualFrame f2 = buildFrame(baseSeq + 2U, 300.0F);

            Sm3dlPicaVisualFrameViewSample s1;
            const bool ok1 = tr.Prepare(f0, f1) && tr.Sample(f0, f1, 0.5F, s1) && s1.Draws.size() == 5U;
            Check(ok1 && tr.PreviousIndexOf(4U) < 0 && Near(drawX(s1, 4U), 200.0F),
                  "cold-start pop-in (" + label + ") does NOT cross-pair or blend frame k+1");

            Sm3dlPicaVisualFrameViewSample s2;
            const bool ok2 = tr.Prepare(f1, f2) && tr.Sample(f1, f2, 0.5F, s2) && s2.Draws.size() == 5U;
            uint8_t kind2 = 255U;
            const int64_t prev2 = tr.PreviousIndexOf(4U, &kind2);
            Check(ok2 && prev2 == 4 && kind2 == 1U && Near(drawX(s2, 4U), 250.0F),
                  "cold-start pop-in (" + label + ") locks on frame k+2 collinear continuation and blends to midpoint");
        }
    }

    // Equal-cardinality sliding 2D UI panes (StageStartInfo / FileSelect / Pause /
    // PhotoAlbum): both uniform-moved and per-vertex-moved dynamic-VBO quads
    // interpolate at alpha = 0.5 while UV swaps remain rejected.
    {
        struct UiVert {
            float Pos[3];
            float Uv[2];
        };
        const auto makeUiQuad = [&](uint64_t sub, uint64_t key, uint32_t vtxOffset,
                                    uint32_t dataOffset, uint32_t physBase,
                                    uint32_t texW, uint32_t texH, uint32_t texAddr,
                                    float vertPosX, float uvShift, float uniformTx) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 6U, flat, 0.0F, 0.0F, 1.0F);
            plan.VertexShader.StateKey = key;
            plan.FragmentShader.StateKey = key + 700U;
            plan.VertexCount = 6U;
            plan.BaseVertex = 0U;
            plan.Indexed = false;
            plan.State.Viewport.WidePlacement = 2U;
            plan.State.Viewport.WideCanvasShift = 0.0F;
            plan.State.VertexInput.PhysicalBaseAddress = physBase;
            plan.State.VertexInput.VertexOffset = vtxOffset;
            plan.State.VertexInput.AttributeCount = 2U;
            plan.State.VertexInput.Loaders[0].PhysicalAddress = physBase + dataOffset;
            plan.State.VertexInput.Loaders[0].DataOffset = dataOffset;
            plan.State.VertexInput.Loaders[0].ByteStride = sizeof(UiVert);
            plan.State.VertexInput.Loaders[0].ComponentCount = 2U;
            Sm3dlPicaVulkanVertexBinding vb;
            vb.Binding = 0U;
            vb.ByteStride = sizeof(UiVert);
            vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
            vb.Bytes.resize(6U * sizeof(UiVert));
            for (size_t i = 0U; i < 6U; ++i) {
                UiVert v{};
                v.Pos[0] = vertPosX + static_cast<float>(i % 2U) * 16.0F;
                v.Pos[1] = static_cast<float>(i / 2U) * 16.0F;
                v.Pos[2] = 0.0F;
                v.Uv[0] = uvShift + static_cast<float>(i % 2U);
                v.Uv[1] = static_cast<float>(i / 2U) * 0.5F;
                std::memcpy(vb.Bytes.data() + i * sizeof(UiVert), &v, sizeof(UiVert));
            }
            plan.VertexBindings.push_back(std::move(vb));
            plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 0U});
            plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 2U, 12U});
            Sm3dlPicaVulkanTextureBinding tex;
            tex.Slot = 0U;
            tex.State.Enabled = true;
            tex.State.Width = texW;
            tex.State.Height = texH;
            tex.State.PhysicalAddress = texAddr;
            plan.Textures.push_back(tex);
            plan.State.FlatRows.Known = true;
            plan.State.FlatRows.Read = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.State.FlatRows.PositionOnly = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.VertexShader.Uniforms.Floats[4] = {1.0F, 0.0F, 0.0F, uniformTx};
            plan.VertexShader.Uniforms.Floats[5] = {0.0F, 1.0F, 0.0F, 0.0F};
            return plan;
        };

        // Two equal-cardinality uniform-moved panes (same geometry, dynamic VBO).
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 15000U;
            f1.Sequence = 15001U;
            for (uint32_t i = 0U; i < 2U; ++i) {
                f0.Draws.push_back(makeUiQuad(1U + i, 12001U, i * 6U, i * 0x100U, 0x14100000U,
                                              256U, 128U, 0x18900000U, 0.0F, 0.0F, 20.0F + 10.0F * float(i)));
                f1.Draws.push_back(makeUiQuad(11U + i, 12001U, 24U + i * 6U, 0x400U + i * 0x100U, 0x14104000U,
                                              256U, 128U, 0x18900000U, 0.0F, 0.0F, 70.0F + 10.0F * float(i)));
            }
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 2U;
            const auto txAt = [&](size_t idx) {
                return sample.Draws[idx].VertexUniforms.has_value()
                           ? sample.Draws[idx].VertexUniforms->Floats[4][3]
                           : sample.Draws[idx].BasePlan->VertexShader.Uniforms.Floats[4][3];
            };
            Check(ok && stats.StructuralOrdinalMatchedDraws == 2U && stats.PipelineOrdinalMatchedDraws == 0U &&
                      Near(txAt(0U), 45.0F) && Near(txAt(1U), 55.0F),
                  "equal-cardinality dynamic-VBO uniform-moved 2D UI panes interpolate at alpha=0.5");
        }

        // Two equal-cardinality per-vertex-moved panes (Location 0 moves, UVs identical, dynamic VBO).
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 15002U;
            f1.Sequence = 15003U;
            for (uint32_t i = 0U; i < 2U; ++i) {
                f0.Draws.push_back(makeUiQuad(1U + i, 12002U, i * 6U, i * 0x100U, 0x14110000U,
                                              256U, 128U, 0x18910000U, 10.0F + 40.0F * float(i), 0.0F, 0.0F));
                f1.Draws.push_back(makeUiQuad(11U + i, 12002U, 24U + i * 6U, 0x400U + i * 0x100U, 0x14114000U,
                                              256U, 128U, 0x18910000U, 30.0F + 40.0F * float(i), 0.0F, 0.0F));
            }
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 2U;
            const auto posXAt = [&](size_t idx) -> float {
                if (!sample.Draws[idx].HasVertexBindingOverrides || sample.Draws[idx].VertexBindings.empty()) {
                    return -1.0F;
                }
                const auto bytes = sample.Draws[idx].VertexBindings[0].ResolvedBytes();
                UiVert v{};
                if (bytes.size() < sizeof(v)) return -1.0F;
                std::memcpy(&v, bytes.data(), sizeof(v));
                return v.Pos[0];
            };
            Check(ok && stats.StructuralOrdinalMatchedDraws == 2U && stats.PipelineOrdinalMatchedDraws == 0U &&
                      Near(posXAt(0U), 20.0F) && Near(posXAt(1U), 60.0F),
                  "equal-cardinality dynamic-VBO per-vertex-moved 2D UI panes interpolate at alpha=0.5");
        }

        // Two equal-cardinality panes whose UVs changed (glyph swap) stay excluded.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 15004U;
            f1.Sequence = 15005U;
            for (uint32_t i = 0U; i < 2U; ++i) {
                f0.Draws.push_back(makeUiQuad(1U + i, 12003U, i * 6U, i * 0x100U, 0x14120000U,
                                              256U, 128U, 0x18920000U, 10.0F, 0.0F, 0.0F));
                f1.Draws.push_back(makeUiQuad(11U + i, 12003U, 24U + i * 6U, 0x400U + i * 0x100U, 0x14124000U,
                                              256U, 128U, 0x18920000U, 30.0F, 0.25F, 0.0F));
            }
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 2U;
            Check(ok && stats.PipelineOrdinalMatchedDraws == 2U &&
                      !sample.Draws[0].HasVertexBindingOverrides &&
                      !sample.Draws[1].HasVertexBindingOverrides,
                  "equal-cardinality dynamic-VBO 2D UI panes with UV swaps stay excluded");
        }
    }

}

#if defined(__GNUC__)
__attribute__((noinline))
#endif
void RunWeakPairsSectionB(const Kind& model, const Kind& particle, const Kind& stencil, const Kind& flat) {
    (void)model; (void)particle; (void)stencil; (void)flat;
    // nw::lyt WZYX MOVA-indexed layout rows (c32..c95) and mixed alpha+MOVA
    // discrete rows (c6..c9):
    //  1. PictureFont20 StageStartInfo slide (r32 = [610,0,0,1] -> [503.4,0,0,1])
    //     on WidePlacement=1 interpolates smoothly to 556.7 without being falsely
    //     rejected as a basis jump, while a >12% basis jump on [1..3] still snaps.
    //  2. Mixed alpha+MOVA row r6 ([0.2, 0, 1, 0] -> [0.4, 0, 1, 0], dm=0xe, cm=0x1)
    //     interpolates alpha to 0.3 while keeping MOVA indices exact and allowing
    //     r33 to slide; changing a MOVA index component or exceeding [0,1] snaps.
    {
        const auto makeLytDraw = [&](uint64_t sub, uint64_t key, uint32_t texW, uint32_t texH,
                                     std::array<float, 4> r6, std::array<float, 4> r32,
                                     std::array<float, 4> r33) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 6U, flat, 0.0F, 0.0F, 1.0F);
            plan.VertexShader.StateKey = key;
            plan.FragmentShader.StateKey = key + 900U;
            plan.State.Viewport.WidePlacement = 1U;
            plan.State.Viewport.WideCanvasShift = 0.0F;
            Sm3dlPicaVulkanTextureBinding tex;
            tex.Slot = 0U;
            tex.State.Enabled = true;
            tex.State.Width = texW;
            tex.State.Height = texH;
            tex.State.PhysicalAddress = 0x21908c80U;
            plan.Textures.push_back(tex);
            const uint64_t bit6 = uint64_t{1} << 6U;
            const uint64_t bit32 = uint64_t{1} << 32U;
            const uint64_t bit33 = uint64_t{1} << 33U;
            plan.State.FlatRows.Known = true;
            plan.State.FlatRows.Read = {bit6 | bit32 | bit33, 0ULL};
            plan.State.FlatRows.PositionOnly = {bit32 | bit33, 0ULL};
            plan.State.FlatRows.Discrete = {bit6, 0ULL};
            plan.State.FlatRows.IndexedRead = {bit32 | bit33, 0ULL};
            plan.State.FlatRows.ComponentMasksKnown = true;
            plan.State.FlatRows.DiscreteComponentMasks[6] = 0x1EU; // dm=0xE (.yzw MOVA), cm=0x1 (.x alpha)
            plan.VertexShader.Uniforms.Floats[6] = r6;
            plan.VertexShader.Uniforms.Floats[32] = r32;
            plan.VertexShader.Uniforms.Floats[33] = r33;
            return plan;
        };

        const auto rowAt = [](const Sm3dlPicaVisualFrameViewSample& s, size_t idx, size_t r, size_t c) {
            return s.Draws[idx].VertexUniforms.has_value()
                       ? s.Draws[idx].VertexUniforms->Floats[r][c]
                       : s.Draws[idx].BasePlan->VertexShader.Uniforms.Floats[r][c];
        };

        // 1A: PictureFont20 StageStartInfo 106.6px WZYX slide -> interpolates cleanly.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 16000U;
            f1.Sequence = 16001U;
            for (uint32_t i = 0U; i < 2U; ++i) {
                f0.Draws.push_back(makeLytDraw(1U + i, 13001U, 32U, 256U,
                                               {1.0F, 0.0F, 1.0F, 0.0F},
                                               {610.0F, 0.0F, 0.0F, 1.0F},
                                               {0.0F, 0.0F, 1.0F, 0.0F}));
                f1.Draws.push_back(makeLytDraw(11U + i, 13001U, 32U, 256U,
                                               {1.0F, 0.0F, 1.0F, 0.0F},
                                               {503.4F, 0.0F, 0.0F, 1.0F},
                                               {0.0F, 0.0F, 1.0F, 0.0F}));
            }
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 2U;
            Check(ok && Near(rowAt(sample, 0U, 32U, 0U), 556.7F) && Near(rowAt(sample, 1U, 32U, 0U), 556.7F),
                  "nw::lyt WZYX PictureFont20 full-screen slide interpolates at alpha=0.5");
        }

        // 1B: PictureFont20 WZYX >12% scale/basis jump on [1..3] still snaps.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 16002U;
            f1.Sequence = 16003U;
            f0.Draws.push_back(makeLytDraw(1U, 13002U, 32U, 256U,
                                           {1.0F, 0.0F, 1.0F, 0.0F},
                                           {100.0F, 0.0F, 0.0F, 0.75F},
                                           {0.0F, 0.0F, 0.75F, 0.0F}));
            f1.Draws.push_back(makeLytDraw(11U, 13002U, 32U, 256U,
                                           {1.0F, 0.0F, 1.0F, 0.0F},
                                           {110.0F, 0.0F, 0.0F, 1.0F},
                                           {0.0F, 0.0F, 1.0F, 0.0F}));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 1U;
            Check(ok && Near(rowAt(sample, 0U, 32U, 0U), 110.0F) && Near(rowAt(sample, 0U, 32U, 3U), 1.0F),
                  "nw::lyt WZYX PictureFont20 >12% basis jump on [1..3] still snaps");
        }

        // 2A: Mixed alpha+MOVA row r6 fades smoothly while sliding r33; MOVA indices stay exact.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 16004U;
            f1.Sequence = 16005U;
            f0.Draws.push_back(makeLytDraw(1U, 13003U, 32U, 32U,
                                           {0.20F, 0.0F, 1.0F, 0.0F},
                                           {0.0F, 0.0F, 0.0F, 1.0F},
                                           {-56.0F, 0.0F, 1.0F, 0.0F}));
            f1.Draws.push_back(makeLytDraw(11U, 13003U, 32U, 32U,
                                           {0.40F, 0.0F, 1.0F, 0.0F},
                                           {0.0F, 0.0F, 0.0F, 1.0F},
                                           {-50.0F, 0.0F, 1.0F, 0.0F}));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 1U;
            Check(ok && Near(rowAt(sample, 0U, 6U, 0U), 0.30F) &&
                      Near(rowAt(sample, 0U, 6U, 2U), 1.0F) &&
                      Near(rowAt(sample, 0U, 33U, 0U), -53.0F),
                  "nw::lyt mixed alpha+MOVA row fades and slides smoothly at alpha=0.5");
        }

        // 2B: Changing a MOVA index component (.z) on r6 snaps the entire draw.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 16006U;
            f1.Sequence = 16007U;
            f0.Draws.push_back(makeLytDraw(1U, 13004U, 32U, 32U,
                                           {0.20F, 0.0F, 1.0F, 0.0F},
                                           {0.0F, 0.0F, 0.0F, 1.0F},
                                           {-56.0F, 0.0F, 1.0F, 0.0F}));
            f1.Draws.push_back(makeLytDraw(11U, 13004U, 32U, 32U,
                                           {0.40F, 0.0F, 2.0F, 0.0F},
                                           {0.0F, 0.0F, 0.0F, 1.0F},
                                           {-50.0F, 0.0F, 1.0F, 0.0F}));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 1U;
            Check(ok && Near(rowAt(sample, 0U, 6U, 0U), 0.40F) && Near(rowAt(sample, 0U, 33U, 0U), -50.0F),
                  "nw::lyt MOVA index component change on r6 still snaps");
        }
    }

    // 1. S3-2 stacked Paragoombas simultaneous opposite eye-blink swap:
    //    Three identical textured bodies stacked 130 units apart (Top=260, Mid=130, Bot=0).
    //    On step 2, Middle opens its eyes while Bottom closes its eyes on the exact same
    //    step: open group goes 2->2 {Top, Bottom} -> {Top, Middle} and closed group goes
    //    1->1 {Middle} -> {Bottom}. Neither Middle nor Bottom may blend to the ~65u midpoint.
    {
        auto f1 = [](uint32_t op, uint32_t dst, uint32_t addr, uint32_t src1, uint32_t src2, uint32_t desc) {
            return (op << 26U) | (dst << 21U) | (addr << 19U) | (src1 << 12U) | (src2 << 7U) | desc;
        };
        auto swiz = [](uint32_t mask) { return (mask & 0xFU) | (0x1BU << 4U) | (0x1BU << 13U) | (0x1BU << 22U); };
        auto progWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            f1(0x01U, 16U, 0U, 32U + 25U, 0U, 1U),    // dp4 r0.x, c25, v0
            f1(0x01U, 16U, 0U, 32U + 26U, 0U, 2U),    // dp4 r0.y, c26, v0
            f1(0x01U, 16U, 0U, 32U + 27U, 0U, 3U),    // dp4 r0.z, c27, v0
            f1(0x01U, 17U, 0U, 32U + 0x5AU, 16U, 1U), // dp4 r1.x, c90, r0
            f1(0x01U, 17U, 0U, 32U + 0x5BU, 16U, 2U), // dp4 r1.y, c91, r0
            f1(0x01U, 17U, 0U, 32U + 0x5CU, 16U, 3U), // dp4 r1.z, c92, r0
            f1(0x01U, 0U, 0U, 32U + 0x56U, 17U, 1U),  // dp4 o0.x, c86, r1
            f1(0x01U, 0U, 0U, 32U + 0x57U, 17U, 2U),  // dp4 o0.y, c87, r1
            f1(0x01U, 0U, 0U, 32U + 0x58U, 17U, 3U),  // dp4 o0.z, c88, r1
            f1(0x01U, 0U, 0U, 32U + 0x59U, 17U, 4U),  // dp4 o0.w, c89, r1
            0x22U << 26U,
        });
        auto progSwiz = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            swiz(0xFU), swiz(0x8U), swiz(0x4U), swiz(0x2U), swiz(0x1U),
        });
        auto goombaProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        goombaProg->UsesWorldProjectionRows = true;
        goombaProg->UsesViewRows = true;
        goombaProg->ProgramWords = progWords;
        goombaProg->SwizzleWords = progSwiz;

        const auto makeBody = [&](uint64_t sub, float posY, uint32_t eyeTexAddr) {
            Sm3dlPicaVulkanDrawPlan plan;
            plan.SubmissionId = sub;
            plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
            plan.VertexShader.StateKey = 0x53200001ULL;
            plan.FragmentShader.StateKey = 0x53200002ULL;
            plan.VertexShader.TemporalProgram = goombaProg;
            plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            plan.State.Framebuffer.Width = 240U;
            plan.State.Framebuffer.Height = 400U;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = 200.0F;
            plan.State.Viewport.DepthRange = 1.0F;
            plan.State.VertexInput.AttributeCount = 12U;
            plan.State.VertexInput.PhysicalBaseAddress = 0x20100000U;
            plan.VertexCount = 120U;
            Sm3dlPicaVulkanTextureBinding tex;
            tex.Slot = 0U;
            tex.State.Enabled = true;
            tex.State.Width = 64U;
            tex.State.Height = 64U;
            tex.State.PhysicalAddress = eyeTexAddr;
            plan.Textures.push_back(tex);
            auto& u = plan.VertexShader.Uniforms.Floats;
            u[25] = {1.0F, 0.0F, 0.0F, 0.0F};
            u[26] = {0.0F, 1.0F, 0.0F, posY};
            u[27] = {0.0F, 0.0F, 1.0F, 0.0F};
            u[0x56] = {1.0F, 0.0F, 0.0F, 0.0F};
            u[0x57] = {0.0F, 1.0F, 0.0F, 0.0F};
            u[0x58] = {0.0F, 0.0F, -1.0F, -2.0F};
            u[0x59] = {0.0F, 0.0F, -1.0F, 0.0F};
            u[0x5A] = {1.0F, 0.0F, 0.0F, 0.0F};
            u[0x5B] = {0.0F, 1.0F, 0.0F, 0.0F};
            u[0x5C] = {0.0F, 0.0F, 1.0F, -400.0F};
            return plan;
        };

        constexpr uint32_t kEyeOpen = 0x22100000U;
        constexpr uint32_t kEyeClosed = 0x22200000U;
        Sm3dlPicaVisualFrame f0, f1Frame, f2;
        f0.Sequence = 17000U;
        f1Frame.Sequence = 17001U;
        f2.Sequence = 17002U;
        f0.TopTransfer.InputPhysicalAddress = kTopColor;
        f1Frame.TopTransfer.InputPhysicalAddress = kTopColor;
        f2.TopTransfer.InputPhysicalAddress = kTopColor;

        // Warmup f0 -> f1Frame (hovering +0.5u): Top=open, Mid=closed, Bot=open.
        f0.Draws.push_back(makeBody(1U, 260.0F, kEyeOpen));
        f0.Draws.push_back(makeBody(2U, 130.0F, kEyeClosed));
        f0.Draws.push_back(makeBody(3U, 0.0F, kEyeOpen));

        f1Frame.Draws.push_back(makeBody(11U, 260.5F, kEyeOpen));
        f1Frame.Draws.push_back(makeBody(12U, 130.5F, kEyeClosed));
        f1Frame.Draws.push_back(makeBody(13U, 0.5F, kEyeOpen));

        // Simultaneous blink swap on f2: Mid opens while Bot closes.
        f2.Draws.push_back(makeBody(21U, 261.0F, kEyeOpen));
        f2.Draws.push_back(makeBody(22U, 131.0F, kEyeOpen));
        f2.Draws.push_back(makeBody(23U, 1.0F, kEyeClosed));

        Sm3dlPicaVisualTransitionStats warmStats, swapStats;
        Sm3dlPicaVisualFrameViewSample warmSample, swapSample;
        Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1Frame, 0.5F, warmStats, warmSample),
              "stacked Paragoomba warmup transition prepares");
        Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f1Frame, f2, 0.5F, swapStats, swapSample) &&
                  swapSample.Draws.size() == 3U,
              "stacked Paragoomba simultaneous blink swap prepares");
        const auto posYOf = [&](size_t idx) {
            return swapSample.Draws[idx].VertexUniforms.has_value()
                       ? swapSample.Draws[idx].VertexUniforms->Floats[26][3]
                       : swapSample.Draws[idx].BasePlan->VertexShader.Uniforms.Floats[26][3];
        };
        Check(Near(posYOf(0U), 260.75F, 0.1F),
              "Top Paragoomba stays smoothly interpolated during lower stack blink swap");
        Check(std::abs(posYOf(1U) - 131.0F) <= 1.0F,
              "Middle Paragoomba does not teleport to midpoint on simultaneous eye-blink swap");
        Check(std::abs(posYOf(2U) - 1.0F) <= 1.0F,
              "Bottom Paragoomba does not teleport to midpoint on simultaneous eye-blink swap");
    }

    // 2. RecordArrayDraw uber-shader narrowing:
    //    An untextured/flat rigid model (<=3 attributes) sharing an NW4C uber-shader
    //    whose dead skinned branch contains MOVA (BooleanMask bit 0 = 0) must blend
    //    its own rows at 60 FPS, while a draw executing the indexed branch (bit 0 = 1)
    //    keeps the weak particle camera-only rule.
    {
        auto f1 = [](uint32_t op, uint32_t dst, uint32_t addr, uint32_t src1, uint32_t src2, uint32_t desc) {
            return (op << 26U) | (dst << 21U) | (addr << 19U) | (src1 << 12U) | (src2 << 7U) | desc;
        };
        auto swiz = [](uint32_t mask) { return (mask & 0xFU) | (0x1BU << 4U) | (0x1BU << 13U) | (0x1BU << 22U); };
        // IFU b0 (opcode 0x27): if b0==1 run [1..4) (MOVA + indexed c25[a0.x]);
        // else run [4..7) (direct c25..c27). Then transform by camera c86..c92.
        const uint32_t ifuB0 = (0x27U << 26U) | (0U << 22U) | (4U << 10U) | 3U;
        auto uberWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            ifuB0,                                    // 0: ifu b0 -> else=4, else_len=3
            f1(0x12U, 0U, 0U, 0U, 0U, 0U),            // 1: mova a0, v0
            f1(0x01U, 16U, 1U, 32U + 25U, 0U, 1U),    // 2: dp4 r0.x, c25[a0.x], v0
            f1(0x01U, 16U, 1U, 32U + 26U, 0U, 2U),    // 3: dp4 r0.y, c26[a0.x], v0
            f1(0x01U, 16U, 0U, 32U + 25U, 0U, 1U),    // 4: dp4 r0.x, c25, v0 (rigid)
            f1(0x01U, 16U, 0U, 32U + 26U, 0U, 2U),    // 5: dp4 r0.y, c26, v0 (rigid)
            f1(0x01U, 16U, 0U, 32U + 27U, 0U, 3U),    // 6: dp4 r0.z, c27, v0 (rigid)
            f1(0x01U, 0U, 0U, 32U + 0x56U, 16U, 1U),  // 7: dp4 o0.x, c86, r0
            0x22U << 26U,                             // 8: end
        });
        auto uberSwiz = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            swiz(0xFU), swiz(0x8U), swiz(0x4U), swiz(0x2U), swiz(0x1U),
        });
        auto uberProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        uberProg->UsesWorldProjectionRows = true;
        uberProg->UsesAddressRegister = true;
        uberProg->ProgramWords = uberWords;
        uberProg->SwizzleWords = uberSwiz;

        const Kind rigid3Attr{"rigid3Attr", uberProg, 3U, false};
        Sm3dlPicaVisualFrame f0, f1Frame;
        f0.Sequence = 17100U;
        f1Frame.Sequence = 17101U;
        // Draw 0: rigid model with <=3 attributes and b0=0 (no reachable MOVA/indexed read).
        auto d0Prev = Draw(1U, 14001U, rigid3Attr, 1.0F, 1.0F, 1.0F);
        auto d0Cur = Draw(11U, 14001U, rigid3Attr, 3.0F, 3.0F, 3.0F);
        d0Prev.VertexShader.Uniforms.BooleanMask = 0U;
        d0Cur.VertexShader.Uniforms.BooleanMask = 0U;
        // Draw 1: indexed particle batch with <=3 attributes and b0=1 (executes MOVA/indexed read).
        auto d1Prev = Draw(2U, 14002U, rigid3Attr, 1.0F, 1.0F, 1.0F);
        auto d1Cur = Draw(12U, 14002U, rigid3Attr, 3.0F, 3.0F, 3.0F);
        d1Prev.VertexShader.Uniforms.BooleanMask = 1U;
        d1Cur.VertexShader.Uniforms.BooleanMask = 1U;
        f0.Draws.push_back(d0Prev);
        f0.Draws.push_back(d1Prev);
        f1Frame.Draws.push_back(d0Cur);
        f1Frame.Draws.push_back(d1Cur);

        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1Frame, 0.5F, stats, sample) &&
                  sample.Draws.size() == 2U,
              "uber-shader 3-attr rigid vs indexed particle test prepares");
        Check(Near(Row(sample, 0U, kOwnRow), 2.0F) && Near(Row(sample, 0U, kCameraRow), 2.0F),
              "rigid 3-attr model on NW4C uber-shader (b0=0, no indexed reads) interpolates at 60 FPS");
        Check(Near(Row(sample, 1U, kOwnRow), 3.0F) && Near(Row(sample, 1U, kCameraRow), 2.0F),
              "indexed 3-attr particle batch (b0=1, executes MOVA) keeps camera-only weak rule");
    }

    // 3. MeasurePairMove stale bone-palette guard:
    //    An NW4C rigid 1-bone model (MOVA indexed c25[a0.x]) whose bone 0
    //    (c25..c27) spins around X (leaving c25 unchanged) or translates
    //    smoothly while stale trailing palette slots (c28..c30, c50..c52)
    //    jump by >1000 units from prior skinned draws must NOT trigger a false
    //    jump / camera-only demotion to 30 FPS.
    {
        auto f1 = [](uint32_t op, uint32_t dst, uint32_t addr, uint32_t src1, uint32_t src2, uint32_t desc) {
            return (op << 26U) | (dst << 21U) | (addr << 19U) | (src1 << 12U) | (src2 << 7U) | desc;
        };
        auto swiz = [](uint32_t mask) { return (mask & 0xFU) | (0x1BU << 4U) | (0x1BU << 13U) | (0x1BU << 22U); };
        auto paletteProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        paletteProg->UsesWorldProjectionRows = true;
        paletteProg->UsesAddressRegister = true;
        paletteProg->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            f1(0x12U, 0U, 0U, 0U, 0U, 0U),
            f1(0x01U, 16U, 1U, 32U + 25U, 0U, 1U),
            f1(0x01U, 16U, 1U, 32U + 26U, 0U, 2U),
            f1(0x01U, 16U, 1U, 32U + 27U, 0U, 3U),
            f1(0x01U, 0U, 0U, 32U + 0x56U, 16U, 1U),
            0x22U << 26U,
        });
        paletteProg->SwizzleWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            swiz(0xFU), swiz(0x8U), swiz(0x4U), swiz(0x2U), swiz(0x1U),
        });

        auto makeRoller = [&](uint64_t subId, float rotDeg, float tx, float ty, float staleX) {
            Sm3dlPicaVulkanDrawPlan plan;
            plan.SubmissionId = subId;
            plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
            plan.VertexShader.StateKey = 0x51C001ULL;
            plan.FragmentShader.StateKey = 0x51C002ULL;
            plan.VertexShader.TemporalProgram = paletteProg;
            plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            plan.State.Framebuffer.Width = 240U;
            plan.State.Framebuffer.Height = 400U;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = 200.0F;
            plan.State.Viewport.DepthRange = 1.0F;
            plan.State.VertexInput.AttributeCount = 12U;
            plan.VertexCount = 240U;
            auto& u = plan.VertexShader.Uniforms.Floats;
            const float rad = rotDeg * 3.14159265358979323846F / 180.0F;
            const float c = std::cos(rad);
            const float s = std::sin(rad);
            // Bone 0 (c25..c27): pure X-axis rotation (c25 unchanged!) + smooth translation in ty.
            u[25] = {1.0F, 0.0F, 0.0F, tx};
            u[26] = {0.0F, c, -s, ty};
            u[27] = {0.0F, s, c, 0.0F};
            // Stale trailing bone slots (c28..c30 and c50..c52) left by unrelated skinned actors.
            u[28] = {1.0F, 0.0F, 0.0F, staleX};
            u[29] = {0.0F, 1.0F, 0.0F, 10.0F};
            u[30] = {0.0F, 0.0F, 1.0F, 0.0F};
            u[50] = {1.0F, 0.0F, 0.0F, staleX * 2.0F};
            u[51] = {0.0F, 1.0F, 0.0F, 20.0F};
            u[52] = {0.0F, 0.0F, 1.0F, 0.0F};
            // Camera rows c86..c92.
            u[86] = {1.0F, 0.0F, 0.0F, 0.0F};
            u[87] = {0.0F, 1.0F, 0.0F, 0.0F};
            u[88] = {0.0F, 0.0F, 1.0F, 0.0F};
            u[89] = {0.0F, 0.0F, 0.0F, 1.0F};
            u[90] = {1.0F, 0.0F, 0.0F, 0.0F};
            u[91] = {0.0F, 1.0F, 0.0F, 0.0F};
            u[92] = {0.0F, 0.0F, 1.0F, 0.0F};
            return plan;
        };

        Sm3dlPicaVisualFrame f0, f1Frame, f2Frame;
        f0.Sequence = 17200U;
        f1Frame.Sequence = 17201U;
        f2Frame.Sequence = 17202U;
        f0.TopTransfer.InputPhysicalAddress = kTopColor;
        f1Frame.TopTransfer.InputPhysicalAddress = kTopColor;
        f2Frame.TopTransfer.InputPhysicalAddress = kTopColor;
        f0.Draws.push_back(makeRoller(1U, 0.0F, 100.0F, 10.0F, 0.0F));
        f1Frame.Draws.push_back(makeRoller(2U, 10.0F, 100.0F, 14.0F, 5.0F));
        // On f2, bone 0 advances smoothly (+10 deg, +4u in ty, c25 unchanged!) while stale c28/c50 jump 5000u.
        f2Frame.Draws.push_back(makeRoller(3U, 20.0F, 100.0F, 18.0F, 5000.0F));

        Sm3dlPicaVisualTransitionStats warmStats, staleStats;
        Sm3dlPicaVisualFrameViewSample warmSample, staleSample;
        Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1Frame, 0.5F, warmStats, warmSample),
              "stale palette warmup prepares");
        Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f1Frame, f2Frame, 0.5F, staleStats, staleSample) &&
                  staleSample.Draws.size() == 1U && staleSample.Draws[0].VertexUniforms.has_value(),
              "stale palette jump transition prepares");
        // If falsely demoted to camera_only, ty would snap to 18.0 instead of interpolating to 16.0.
        Check(Near(staleSample.Draws[0].VertexUniforms->Floats[26][3], 16.0F, 0.05F),
              "rigid NW4C model spinning around X stays 60 FPS interpolated despite 5000u stale c28/c50 jump");
    }

    // 4. FlatPositionRows basis sign-flip guard (WipeCurtain horizontal flip):
    //    Flipping a 2D flat quad's X scale from +0.005 to -0.005 in one guest
    //    step must snap cleanly to current instead of linearly interpolating
    //    through 0.0 at alpha=0.5 (which caused a 1-frame black flash before
    //    level start).
    {
        auto makeWipeDraw = [&](uint64_t sub, float scaleX, float tx) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 6U, flat, 0.0F, 0.0F, 1.0F);
            plan.VertexShader.StateKey = 0x77001ULL;
            plan.FragmentShader.StateKey = 0x77002ULL;
            plan.State.FlatRows.Known = true;
            plan.State.FlatRows.Read = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.State.FlatRows.PositionOnly = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.VertexShader.Uniforms.Floats[4] = {scaleX, 0.0F, 0.0F, tx};
            plan.VertexShader.Uniforms.Floats[5] = {0.0F, 0.008F, 0.0F, 0.0F};
            return plan;
        };
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 17300U;
        f1.Sequence = 17301U;
        f0.Draws.push_back(makeWipeDraw(1U, 0.005F, 0.0F));
        f1.Draws.push_back(makeWipeDraw(2U, -0.005F, 0.0F));
        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                  sample.Draws.size() == 1U,
              "flat basis flip transition prepares");
        const float sampledScaleX = sample.Draws[0].VertexUniforms.has_value()
                                        ? sample.Draws[0].VertexUniforms->Floats[4][0]
                                        : sample.Draws[0].BasePlan->VertexShader.Uniforms.Floats[4][0];
        Check(Near(sampledScaleX, -0.005F),
              "flat basis sign-flip (+scale -> -scale) snaps to current instead of collapsing to 0 at alpha=0.5");
    }

    // 5. FlatPerVertexPositionOnly mirror-flip midpoint collapse guard:
    //    Reversing vertex X order [0..800] -> [800..0] in one step must not
    //    per-vertex interpolate through a zero-width degenerate quad at 0.5,
    //    while a normal non-inverting shrink [0..800] -> [100..700] still blends.
    {
        auto makePerVertQuad = [&](uint64_t sub, uint64_t key, float x0, float x1) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 4U, flat, 0.0F, 0.0F, 1.0F);
            plan.VertexShader.StateKey = key;
            plan.FragmentShader.StateKey = key + 100U;
            plan.VertexBindings.clear();
            plan.VertexAttributes.clear();
            Sm3dlPicaVulkanVertexBinding vb;
            vb.Binding = 0U;
            vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
            vb.ByteStride = 8U;
            vb.Bytes.resize(4U * 8U);
            const float verts[4][2] = {{x0, 0.0F}, {x1, 0.0F}, {x0, 240.0F}, {x1, 240.0F}};
            std::memcpy(vb.Bytes.data(), verts, sizeof(verts));
            plan.VertexBindings.push_back(std::move(vb));
            Sm3dlPicaVulkanVertexAttribute attr;
            attr.Location = 0U;
            attr.Binding = 0U;
            attr.ByteOffset = 0U;
            attr.ComponentCount = 2U;
            attr.Format = Sm3dlPicaVertexFormat::Float;
            plan.VertexAttributes.push_back(attr);
            return plan;
        };
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 17310U;
        f1.Sequence = 17311U;
        // Draw 0: mirror flip [0..800] -> [800..0] -> midpoint collapses to width 0 -> must snap.
        f0.Draws.push_back(makePerVertQuad(1U, 0x77100ULL, 0.0F, 800.0F));
        f1.Draws.push_back(makePerVertQuad(11U, 0x77100ULL, 800.0F, 0.0F));
        // Draw 1: smooth shrink [0..800] -> [100..700] -> midpoint width 700 -> blends cleanly.
        f0.Draws.push_back(makePerVertQuad(2U, 0x77200ULL, 0.0F, 800.0F));
        f1.Draws.push_back(makePerVertQuad(12U, 0x77200ULL, 100.0F, 700.0F));
        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                  sample.Draws.size() == 2U,
              "flat per-vertex mirror vs shrink transition prepares");
        const auto readVert0X = [](const Sm3dlPicaVisualFrameViewSample& s, size_t drawIdx) {
            const auto& bytes = !s.Draws[drawIdx].VertexBindings.empty()
                                    ? s.Draws[drawIdx].VertexBindings[0].ResolvedBytes()
                                    : s.Draws[drawIdx].BasePlan->VertexBindings[0].ResolvedBytes();
            float x = 0.0F;
            std::memcpy(&x, bytes.data(), sizeof(x));
            return x;
        };
        Check(Near(readVert0X(sample, 0U), 800.0F),
              "flat per-vertex mirror flip snaps to current instead of collapsing to zero width");
        Check(Near(readVert0X(sample, 1U), 50.0F),
              "flat per-vertex smooth shrink still interpolates to midpoint");
    }

    // 6. Coupled stencil shadow-volume pair enforcement:
    //    Complementary Front (KeepClockwise, Incr) and Back (KeepCounterClockwise,
    //    Decr) shadow-volume write passes sharing identical mesh + uniforms must
    //    never diverge at alpha=0.5 when only one pass matches previous or when
    //    the two passes match mismatched previous volumes.
    {
        auto makeShadowPass = [&](uint64_t sub, Sm3dlPicaCullMode cull,
                                  Sm3dlPicaStencilAction passOp, float tx, float camX) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 48U, model, tx, camX, 1.0F);
            plan.VertexShader.StateKey = 0x77300ULL;
            plan.FragmentShader.StateKey = 0x77301ULL;
            plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            plan.State.CullMode = cull;
            plan.State.OutputMerger.ColorWriteMask = 0U;
            plan.State.OutputMerger.Depth.TestEnabled = true;
            plan.State.OutputMerger.Depth.WriteEnabled = false;
            plan.State.OutputMerger.Stencil.Enabled = true;
            plan.State.OutputMerger.Stencil.WriteMask = 0xFFU;
            plan.State.OutputMerger.Stencil.Pass = passOp;
            plan.VertexShader.Uniforms.Floats[25] = {1.0F, 0.0F, 0.0F, tx};
            plan.VertexShader.Uniforms.Floats[26] = {0.0F, 1.0F, 0.0F, 0.0F};
            plan.VertexShader.Uniforms.Floats[27] = {0.0F, 0.0F, 1.0F, 0.0F};
            plan.VertexShader.Uniforms.Floats[90] = {1.0F, 0.0F, 0.0F, camX};
            plan.VertexShader.Uniforms.Floats[91] = {0.0F, 1.0F, 0.0F, 0.0F};
            plan.VertexShader.Uniforms.Floats[92] = {0.0F, 0.0F, 1.0F, 0.0F};
            return plan;
        };
        // Subcase A: previous only has Front pass (tx=10), current has Front+Back pair (tx=30).
        // Half-matching Front while Back is unmatched would create a stencil ribbon;
        // both passes MUST stay coupled with identical sampled transforms!
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 17320U;
        f1.Sequence = 17321U;
        f0.TopTransfer.InputPhysicalAddress = kTopColor;
        f1.TopTransfer.InputPhysicalAddress = kTopColor;
        f0.Draws.push_back(makeShadowPass(1U, Sm3dlPicaCullMode::KeepClockwise,
                                          Sm3dlPicaStencilAction::Increment, 10.0F, 0.0F));
        f1.Draws.push_back(makeShadowPass(11U, Sm3dlPicaCullMode::KeepClockwise,
                                          Sm3dlPicaStencilAction::Increment, 30.0F, 2.0F));
        f1.Draws.push_back(makeShadowPass(12U, Sm3dlPicaCullMode::KeepCounterClockwise,
                                          Sm3dlPicaStencilAction::Decrement, 30.0F, 2.0F));
        Sm3dlPicaVisualTransitionStats statsA;
        Sm3dlPicaVisualFrameViewSample sampleA;
        Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, statsA, sampleA) &&
                  sampleA.Draws.size() == 2U,
              "half-matched stencil shadow-volume transition prepares");
        const auto& uFrontA = sampleA.Draws[0].VertexUniforms.has_value()
                                  ? sampleA.Draws[0].VertexUniforms->Floats
                                  : sampleA.Draws[0].BasePlan->VertexShader.Uniforms.Floats;
        const auto& uBackA = sampleA.Draws[1].VertexUniforms.has_value()
                                 ? sampleA.Draws[1].VertexUniforms->Floats
                                 : sampleA.Draws[1].BasePlan->VertexShader.Uniforms.Floats;
        Check(std::memcmp(uFrontA.data(), uBackA.data(), sizeof(uFrontA)) == 0,
              "half-matched stencil shadow-volume front and back passes must share identical uniforms at alpha=0.5");

        // Subcase B: previous has Front at tx=10 and Back at tx=80 (mismatched volumes);
        // current has coupled Front+Back pair at tx=30. Both must reset together!
        Sm3dlPicaVisualFrame f2, f3;
        f2.Sequence = 17322U;
        f3.Sequence = 17323U;
        f2.TopTransfer.InputPhysicalAddress = kTopColor;
        f3.TopTransfer.InputPhysicalAddress = kTopColor;
        f2.Draws.push_back(makeShadowPass(21U, Sm3dlPicaCullMode::KeepClockwise,
                                          Sm3dlPicaStencilAction::Increment, 10.0F, 0.0F));
        f2.Draws.push_back(makeShadowPass(22U, Sm3dlPicaCullMode::KeepCounterClockwise,
                                          Sm3dlPicaStencilAction::Decrement, 80.0F, 0.0F));
        f3.Draws.push_back(makeShadowPass(31U, Sm3dlPicaCullMode::KeepClockwise,
                                          Sm3dlPicaStencilAction::Increment, 30.0F, 2.0F));
        f3.Draws.push_back(makeShadowPass(32U, Sm3dlPicaCullMode::KeepCounterClockwise,
                                          Sm3dlPicaStencilAction::Decrement, 30.0F, 2.0F));
        Sm3dlPicaVisualTransitionStats statsB;
        Sm3dlPicaVisualFrameViewSample sampleB;
        Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f2, f3, 0.5F, statsB, sampleB) &&
                  sampleB.Draws.size() == 2U,
              "mismatched-previous stencil shadow-volume transition prepares");
        const auto& uFrontB = sampleB.Draws[0].VertexUniforms.has_value()
                                  ? sampleB.Draws[0].VertexUniforms->Floats
                                  : sampleB.Draws[0].BasePlan->VertexShader.Uniforms.Floats;
        const auto& uBackB = sampleB.Draws[1].VertexUniforms.has_value()
                                 ? sampleB.Draws[1].VertexUniforms->Floats
                                 : sampleB.Draws[1].BasePlan->VertexShader.Uniforms.Floats;
        Check(std::memcmp(uFrontB.data(), uBackB.data(), sizeof(uFrontB)) == 0,
              "cross-matched stencil shadow-volume front and back passes must stay coupled with identical uniforms");
    }

    // Non-NW4C 3D jump rejection + cameraRowsOnly: when a single StrictUnique
    // rock/floor slab cross-pairs across a large NDC jump (e.g. Slab A at x=-12
    // paired with Slab B at x=+12 while camera shifts slightly), it must be
    // demoted to VertexUniformsCameraOnly, blending ONLY uProjection(c0..c3) +
    // uView(c4..c6) and leaving uWorld(c8..c10) snapped to current (+12) and
    // light uniforms (c86..c92) untouched!
    {
        SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
        const auto dp4Instr = [](uint32_t dest, uint32_t src1Row, uint32_t src2) noexcept -> uint32_t {
            return (0x02U << 26U) | ((dest & 0x1FU) << 21U) | (((0x20U + src1Row) & 0x7FU) << 12U) |
                   ((src2 & 0x1FU) << 7U);
        };
        auto msrProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        msrProg->UsesWorldProjectionRows = false;
        msrProg->OutputSemantics[0] = {0U, 0U};
        msrProg->OutputSemantics[1] = {0U, 1U};
        msrProg->OutputSemantics[2] = {0U, 2U};
        msrProg->OutputSemantics[3] = {0U, 3U};
        msrProg->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            dp4Instr(17U, 8U, 16U), dp4Instr(17U, 9U, 16U), dp4Instr(17U, 10U, 16U),
            dp4Instr(18U, 4U, 17U), dp4Instr(18U, 5U, 17U), dp4Instr(18U, 6U, 17U),
            dp4Instr(0U, 0U, 18U), dp4Instr(0U, 1U, 18U), dp4Instr(0U, 3U, 18U), dp4Instr(0U, 2U, 18U),
            0x21U << 26U,
        });
        const auto makeSlab = [&](uint64_t subId, float camX, float worldX, float lightR) {
            Sm3dlPicaVulkanDrawPlan p;
            p.SubmissionId = subId;
            p.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            p.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
            p.VertexShader.StateKey = 0x99887766ULL;
            p.FragmentShader.StateKey = 0x11223344ULL;
            p.VertexShader.TemporalProgram = msrProg;
            p.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            p.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            p.State.Framebuffer.Width = 240U;
            p.State.Framebuffer.Height = 400U;
            p.State.Viewport.HalfWidth = 120.0F;
            p.State.Viewport.HalfHeight = 200.0F;
            p.State.Viewport.DepthRange = 1.0F;
            p.State.OutputMerger.ColorWriteMask = 0x0FU;
            p.State.OutputMerger.Depth.TestEnabled = true;
            p.State.OutputMerger.Depth.WriteEnabled = true;
            p.State.OutputMerger.Depth.Compare = Sm3dlPicaCompareFunction::Less;
            p.VertexCount = 36U;
            auto& fl = p.VertexShader.Uniforms.Floats;
            fl[0U] = {1.2F, 0.0F, 0.0F, 0.0F};
            fl[1U] = {0.0F, 2.0F, 0.0F, 0.0F};
            fl[2U] = {0.0F, 0.0F, -1.002F, -2.002F};
            fl[3U] = {0.0F, 0.0F, -1.0F, 0.0F};
            fl[4U] = {1.0F, 0.0F, 0.0F, -camX};
            fl[5U] = {0.0F, 1.0F, 0.0F, 0.0F};
            fl[6U] = {0.0F, 0.0F, 1.0F, -20.0F};
            fl[8U] = {1.0F, 0.0F, 0.0F, worldX};
            fl[9U] = {0.0F, 1.0F, 0.0F, 0.0F};
            fl[10U] = {0.0F, 0.0F, 1.0F, 0.0F};
            fl[0x56U] = {lightR, 0.0F, 0.0F, 1.0F};
            return p;
        };
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 17400U;
        f1.Sequence = 17401U;
        f0.TopTransfer.InputPhysicalAddress = kTopColor;
        f1.TopTransfer.InputPhysicalAddress = kTopColor;
        f0.Draws.push_back(makeSlab(1U, 0.0F, -12.0F, 0.1F));
        f1.Draws.push_back(makeSlab(2U, 2.0F, +12.0F, 0.9F));
        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                  sample.Draws.size() == 1U,
              "non-NW4C jumped slab transition prepares");
        const auto& u = sample.Draws[0].VertexUniforms.has_value()
                            ? sample.Draws[0].VertexUniforms->Floats
                            : sample.Draws[0].BasePlan->VertexShader.Uniforms.Floats;
        Check(std::fabs(u[4U][3] - (-1.0F)) < 1.0e-3F,
              "non-NW4C jumped draw must still blend detected uView row c4 smoothly");
        Check(std::fabs(u[8U][3] - 12.0F) < 1.0e-3F,
              "non-NW4C jumped draw must NOT blend uWorld across mismatched slabs");
        Check(std::fabs(u[0x56U][0] - 0.9F) < 1.0e-3F,
              "non-NW4C cameraRowsOnly must NOT touch non-camera light uniforms at c86..c92");
        SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
    }

    // 5. Giant skinned-mesh vertex anchor (Utsubo / Maw-Ray distal bone 0 with
    //    |ibm_t| = 840u, 12 deg/step jaw chomp, 20u/step swim):
    //    Verifies that transforming the cached model-space vertex anchor through
    //    M_skin[25] cancels the ~177u/step phantom lever-arm translation in BOTH
    //    PairGroupByPlace (2-instance) and MeasurePairMove (1-instance & 2-instance),
    //    keeps VertexUniformsCameraOnly == false, handles synthetic draws without
    //    vertex bytes, and still catches a real 900u teleport as jumps = true.
    {
        SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
        auto f1 = [](uint32_t op, uint32_t dst, uint32_t addr, uint32_t src1, uint32_t src2, uint32_t desc) {
            return (op << 26U) | (dst << 21U) | (addr << 19U) | (src1 << 12U) | (src2 << 7U) | desc;
        };
        auto swiz = [](uint32_t mask) { return (mask & 0xFU) | (0x1BU << 4U) | (0x1BU << 13U) | (0x1BU << 22U); };
        // MOVA a0.xy, v1 (bone index attr at loc 1); DP4 r0, c25[a0.x]..c27[a0.x], v0 (pos at loc 0).
        auto skinnedProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        skinnedProg->UsesWorldProjectionRows = true;
        skinnedProg->UsesAddressRegister = true;
        skinnedProg->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            f1(0x12U, 0U, 0U, 1U, 0U, 0U),
            f1(0x01U, 16U, 1U, 32U + 25U, 0U, 1U),
            f1(0x01U, 16U, 1U, 32U + 26U, 0U, 2U),
            f1(0x01U, 16U, 1U, 32U + 27U, 0U, 3U),
            f1(0x01U, 0U, 0U, 32U + 0x56U, 16U, 1U),
            0x22U << 26U,
        });
        skinnedProg->SwizzleWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            swiz(0xFU), swiz(0x8U), swiz(0x4U), swiz(0x2U), swiz(0x1U),
        });

        struct SkinnedVertex {
            float Pos[3];
            uint8_t BoneIdx[4];
        };
        static_assert(sizeof(SkinnedVertex) == 16U);
        // 3 jaw vertices at z = 840 driven by bone 0 (primary component 0 == 0),
        // plus 9 body vertices near z = 0 driven by bone 1 with zero-padded
        // trailing bone indices (1, 0, 0, 0). Zero-padded slots must NOT pull
        // bone 0's anchor away from z = 840.
        std::vector<SkinnedVertex> verts = {
            {{-4.0F, 0.0F, 840.0F}, {0U, 1U, 0U, 0U}},
            {{4.0F, 0.0F, 840.0F}, {0U, 1U, 0U, 0U}},
            {{0.0F, 2.0F, 840.0F}, {0U, 0U, 0U, 0U}},
        };
        for (int k = 0; k < 9; ++k) {
            verts.push_back({{float(k - 4), 0.0F, 0.0F}, {1U, 0U, 0U, 0U}});
        }
        auto sharedVbo = std::make_shared<std::vector<uint8_t>>(verts.size() * sizeof(SkinnedVertex));
        std::memcpy(sharedVbo->data(), verts.data(), sharedVbo->size());

        auto makeMawRay = [&](uint64_t subId, float actorX, float jawDeg, float camX, bool withVertexBytes) {
            Sm3dlPicaVulkanDrawPlan plan;
            plan.SubmissionId = subId;
            plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
            plan.VertexShader.StateKey = 0x51D001ULL;
            plan.FragmentShader.StateKey = 0x51D002ULL;
            plan.VertexShader.TemporalProgram = skinnedProg;
            plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            plan.State.Framebuffer.Width = 240U;
            plan.State.Framebuffer.Height = 400U;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = 200.0F;
            plan.State.Viewport.DepthRange = 1.0F;
            plan.State.VertexInput.AttributeCount = 6U;
            plan.VertexCount = static_cast<uint32_t>(verts.size());
            Sm3dlPicaVulkanTextureBinding tex;
            tex.Slot = 0U;
            tex.State.Enabled = true;
            tex.State.PhysicalAddress = 0x08200000U;
            tex.State.Width = 128U;
            tex.State.Height = 128U;
            plan.Textures.push_back(tex);
            if (withVertexBytes) {
                Sm3dlPicaVulkanVertexBinding vb;
                vb.Binding = 0U;
                vb.ByteStride = sizeof(SkinnedVertex);
                vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
                vb.SharedBytes = sharedVbo;
                vb.SharedByteOffset = 0U;
                vb.SharedByteSize = static_cast<uint32_t>(sharedVbo->size());
                plan.VertexBindings.push_back(vb);

                Sm3dlPicaVulkanVertexAttribute posAttr;
                posAttr.Location = 0U;
                posAttr.Binding = 0U;
                posAttr.Format = Sm3dlPicaVertexFormat::Float;
                posAttr.ComponentCount = 3U;
                posAttr.ByteOffset = 0U;
                plan.VertexAttributes.push_back(posAttr);

                Sm3dlPicaVulkanVertexAttribute idxAttr;
                idxAttr.Location = 1U;
                idxAttr.Binding = 0U;
                idxAttr.Format = Sm3dlPicaVertexFormat::UnsignedByte;
                idxAttr.ComponentCount = 4U;
                idxAttr.ByteOffset = 12U;
                plan.VertexAttributes.push_back(idxAttr);
            }
            auto& u = plan.VertexShader.Uniforms.Floats;
            constexpr float kBindZ = 840.0F;
            const float rad = jawDeg * 3.14159265358979323846F / 180.0F;
            const float c = std::cos(rad);
            const float s = std::sin(rad);
            // Bone 0 (JawUnder1 at c25..c27): M_skin = T(actorX, 0, kBindZ) * R_x(jawDeg) * T(0, 0, -kBindZ).
            // Raw M_skin[:,3] = (actorX, +s * kBindZ, kBindZ * (1 - c)) swings ~176u on a 12-degree chomp!
            u[25] = {1.0F, 0.0F, 0.0F, actorX};
            u[26] = {0.0F, c, -s, s * kBindZ};
            u[27] = {0.0F, s, c, kBindZ * (1.0F - c)};
            // Bone 1 (body root at c28..c30): pure translation (actorX, 0, 0).
            u[28] = {1.0F, 0.0F, 0.0F, actorX};
            u[29] = {0.0F, 1.0F, 0.0F, 0.0F};
            u[30] = {0.0F, 0.0F, 1.0F, 0.0F};
            // Camera rows c86..c92.
            u[86] = {1.0F, 0.0F, 0.0F, 0.0F};
            u[87] = {0.0F, 1.0F, 0.0F, 0.0F};
            u[88] = {0.0F, 0.0F, 1.0F, 0.0F};
            u[89] = {0.0F, 0.0F, 0.0F, 1.0F};
            u[90] = {1.0F, 0.0F, 0.0F, -camX};
            u[91] = {0.0F, 1.0F, 0.0F, 0.0F};
            u[92] = {0.0F, 0.0F, 1.0F, 0.0F};
            return plan;
        };

        // Subtest A: 1-instance smooth-skinned draw (StrictUnique) + real 900u teleport.
        Sm3dlPicaVisualFrame f0, f1Frame, f2Frame, f3Teleport;
        f0.Sequence = 17500U;
        f1Frame.Sequence = 17501U;
        f2Frame.Sequence = 17502U;
        f3Teleport.Sequence = 17503U;
        f0.TopTransfer.InputPhysicalAddress = kTopColor;
        f1Frame.TopTransfer.InputPhysicalAddress = kTopColor;
        f2Frame.TopTransfer.InputPhysicalAddress = kTopColor;
        f3Teleport.TopTransfer.InputPhysicalAddress = kTopColor;
        f0.Draws.push_back(makeMawRay(1U, 0.0F, 0.0F, 0.0F, true));
        f1Frame.Draws.push_back(makeMawRay(2U, 20.0F, 12.0F, 2.0F, true));
        f2Frame.Draws.push_back(makeMawRay(3U, 40.0F, 24.0F, 4.0F, true));
        f3Teleport.Draws.push_back(makeMawRay(4U, 940.0F, 36.0F, 6.0F, true));

        float chompCost = 0.0F, chompDist = 0.0F;
        Check(MeasureSm3dlPicaVisualPairMoveForTest(f1Frame, f2Frame, 0U, 0U, &chompCost, &chompDist) &&
                  chompCost < 35.0F && chompDist < 35.0F,
              "1-instance giant skinned jaw chomp (|ibm_t|=840u, 12 deg, 20u) MeasurePairMove < 35u");

        Sm3dlPicaPreparedVisualTransition singleTrans;
        Sm3dlPicaVisualFrameViewSample sampleSingle;
        Check(singleTrans.Prepare(f0, f1Frame) &&
                  singleTrans.Prepare(f1Frame, f2Frame) &&
                  singleTrans.Sample(f1Frame, f2Frame, 0.5F, sampleSingle) &&
                  sampleSingle.Draws.size() == 1U && sampleSingle.Draws[0].VertexUniforms.has_value(),
              "1-instance giant skinned jaw chomp transition prepares and samples");
        // Must stay smoothly interpolated (VertexUniformsCameraOnly == false): bone 1 tx blends 20 -> 40 to 30.
        Check(Near(sampleSingle.Draws[0].VertexUniforms->Floats[28][3], 30.0F, 0.25F),
              "1-instance giant skinned jaw chomp stays 60 FPS interpolated (VertexUniformsCameraOnly == false)");

        float tpCost = 0.0F, tpDist = 0.0F;
        Check(MeasureSm3dlPicaVisualPairMoveForTest(f2Frame, f3Teleport, 0U, 0U, &tpCost, &tpDist) &&
                  tpCost > 800.0F && tpDist > 800.0F,
              "1-instance giant skinned 900u teleport still measures > 800u");
        Sm3dlPicaVisualFrameViewSample sampleTp;
        Check(singleTrans.Prepare(f2Frame, f3Teleport) &&
                  singleTrans.Sample(f2Frame, f3Teleport, 0.5F, sampleTp) &&
                  sampleTp.Draws.size() == 1U && sampleTp.Draws[0].VertexUniforms.has_value(),
              "1-instance giant skinned 900u teleport transition prepares and samples");
        // Real 900u teleport must trigger jumps = true (VertexUniformsCameraOnly == true):
        // camera c90[3] blends (-4 -> -6 => -5), while bone 1 tx snaps to 940 (not 490).
        Check(Near(sampleTp.Draws[0].VertexUniforms->Floats[90][3], -5.0F, 0.05F) &&
                  Near(sampleTp.Draws[0].VertexUniforms->Floats[28][3], 940.0F, 0.25F),
              "1-instance giant skinned 900u teleport still triggers jumps = true (camera-only)");

        // Subtest B: 2-instance smooth-skinned draw (StrictOrdinal / PairGroupByPlace).
        // Two Maw-Rays 980u apart; on f1->f2, instance A chomps 12 deg + swims 20u while
        // instance B stays quiet, and their draw order swaps ([A, B] -> [B, A]).
        Sm3dlPicaVisualFrame twoF0, twoF1, twoF2;
        twoF0.Sequence = 17510U;
        twoF1.Sequence = 17511U;
        twoF2.Sequence = 17512U;
        twoF0.TopTransfer.InputPhysicalAddress = kTopColor;
        twoF1.TopTransfer.InputPhysicalAddress = kTopColor;
        twoF2.TopTransfer.InputPhysicalAddress = kTopColor;
        twoF0.Draws.push_back(makeMawRay(10U, 0.0F, 0.0F, 0.0F, true));
        twoF0.Draws.push_back(makeMawRay(11U, 980.0F, 0.0F, 0.0F, true));
        twoF1.Draws.push_back(makeMawRay(12U, 20.0F, 12.0F, 1.0F, true));
        twoF1.Draws.push_back(makeMawRay(13U, 980.0F, 0.0F, 1.0F, true));
        // Swapped order on twoF2: draw 0 is B (980u, quiet), draw 1 is A (40u, 24 deg chomp).
        twoF2.Draws.push_back(makeMawRay(14U, 980.0F, 0.0F, 2.0F, true));
        twoF2.Draws.push_back(makeMawRay(15U, 40.0F, 24.0F, 2.0F, true));

        float twoChompCost = 0.0F, twoChompDist = 0.0F;
        Check(MeasureSm3dlPicaVisualPairMoveForTest(twoF1, twoF2, 0U, 1U, &twoChompCost, &twoChompDist) &&
                  twoChompCost < 35.0F && twoChompDist < 35.0F,
              "2-instance giant skinned chomping instance MeasurePairMove < 35u");

        Sm3dlPicaPreparedVisualTransition twoTrans;
        Sm3dlPicaVisualFrameViewSample sampleTwo;
        Check(twoTrans.Prepare(twoF0, twoF1) &&
                  twoTrans.Prepare(twoF1, twoF2) &&
                  twoTrans.Stats().UnmatchedCurrentDraws == 0U &&
                  twoTrans.PreviousIndexOf(0U) == 1 &&
                  twoTrans.PreviousIndexOf(1U) == 0 &&
                  twoTrans.Sample(twoF1, twoF2, 0.5F, sampleTwo) &&
                  sampleTwo.Draws.size() == 2U &&
                  sampleTwo.Draws[1].VertexUniforms.has_value(),
              "2-instance giant skinned PairGroupByPlace pairs both swapped instances (UnmatchedCurrent == 0)");
        Check(Near(sampleTwo.Draws[1].VertexUniforms->Floats[28][3], 30.0F, 0.25F),
              "2-instance giant skinned chomping instance stays 60 FPS interpolated (VertexUniformsCameraOnly == false)");

        // Subtest C: synthetic smooth-skinned draw WITHOUT vertex bytes falls back safely.
        Sm3dlPicaVisualFrame synF1, synF2, synF3;
        synF1.Sequence = 17520U;
        synF2.Sequence = 17521U;
        synF3.Sequence = 17522U;
        synF1.TopTransfer.InputPhysicalAddress = kTopColor;
        synF2.TopTransfer.InputPhysicalAddress = kTopColor;
        synF3.TopTransfer.InputPhysicalAddress = kTopColor;
        synF1.Draws.push_back(makeMawRay(20U, 20.0F, 12.0F, 0.0F, false));
        synF2.Draws.push_back(makeMawRay(21U, 40.0F, 24.0F, 0.0F, false));
        synF3.Draws.push_back(makeMawRay(22U, 940.0F, 36.0F, 0.0F, false));
        float synCost = 0.0F, synTpCost = 0.0F;
        Check(MeasureSm3dlPicaVisualPairMoveForTest(synF1, synF2, 0U, 0U, &synCost) && synCost < 35.0F,
              "synthetic giant skinned draw without vertex bytes falls back cleanly (< 35u)");
        Check(MeasureSm3dlPicaVisualPairMoveForTest(synF2, synF3, 0U, 0U, &synTpCost) && synTpCost > 800.0F,
              "synthetic giant skinned draw without vertex bytes still detects 900u teleport");
    }

    // Non-NW4C gapped DP4 projection/view/model detection (Mercury Engine
    // c0,c1,c3,[intervening ops],c2 shader) + non-NW4C camera-motion measurement
    // and unpaired draw camera carry.
    {
        SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
        auto makeDp4 = [](uint32_t dest, uint32_t cRow, uint32_t src2) noexcept -> uint32_t {
            return (0x02U << 26U) | ((dest & 0x1FU) << 21U) | (((0x20U + cRow) & 0x7FU) << 12U) |
                   ((src2 & 0x1FU) << 7U);
        };
        auto makeMov = [](uint32_t dest, uint32_t src1) noexcept -> uint32_t {
            return (0x13U << 26U) | ((dest & 0x1FU) << 21U) | ((src1 & 0x7FU) << 12U);
        };
        auto makeAdd = [](uint32_t dest, uint32_t src1, uint32_t src2) noexcept -> uint32_t {
            return (0x00U << 26U) | ((dest & 0x1FU) << 21U) | ((src1 & 0x7FU) << 12U) |
                   ((src2 & 0x1FU) << 7U);
        };
        auto prog = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        prog->UsesWorldProjectionRows = false;
        prog->UsesAddressRegister = true;
        prog->OutputSemantics[0] = {0U, 0U};
        prog->OutputSemantics[1] = {0U, 1U};
        prog->OutputSemantics[2] = {0U, 2U};
        prog->OutputSemantics[3] = {0U, 3U};
        auto words = std::make_shared<std::vector<uint32_t>>();
        // Model (c8..c10) -> r8 (24)
        words->push_back(makeDp4(24U, 8U, 26U));
        words->push_back(makeDp4(24U, 9U, 26U));
        words->push_back(makeDp4(24U, 10U, 26U));
        // View (c4..c6) -> r12 (28) from r8 (24)
        words->push_back(makeDp4(28U, 4U, 24U));
        words->push_back(makeDp4(28U, 5U, 24U));
        words->push_back(makeDp4(28U, 6U, 24U));
        // Gapped Projection (c0, c1, c3, [2 unrelated ADDs to r3], c2) -> r10 (26) from r12 (28), then mov o0, r10
        words->push_back(makeDp4(26U, 0U, 28U));
        words->push_back(makeDp4(26U, 1U, 28U));
        words->push_back(makeDp4(26U, 3U, 28U));
        words->push_back(makeAdd(19U, 16U, 17U));
        words->push_back(makeAdd(20U, 16U, 18U));
        words->push_back(makeDp4(26U, 2U, 28U));
        words->push_back(makeMov(0U, 26U));
        prog->ProgramWords = words;

        auto makeMsrDraw = [&](uint64_t sub, uint32_t verts, float camY, float objX) {
            Sm3dlPicaVulkanDrawPlan d{};
            d.SubmissionId = sub;
            d.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            d.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
            d.VertexShader.StateKey = 0xa7dbfba7efba7da0ULL;
            d.FragmentShader.StateKey = 0x542e882eead00463ULL;
            d.VertexShader.TemporalProgram = prog;
            d.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            d.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            d.State.Framebuffer.Width = 240U;
            d.State.Framebuffer.Height = 400U;
            d.State.Viewport.HalfWidth = 120.0F;
            d.State.Viewport.HalfHeight = 200.0F;
            d.State.Viewport.DepthRange = 1.0F;
            d.State.OutputMerger.Depth.TestEnabled = true;
            d.State.OutputMerger.Depth.WriteEnabled = true;
            d.State.VertexInput.AttributeCount = 8U;
            d.VertexCount = verts;
            auto& f = d.VertexShader.Uniforms.Floats;
            // Rotated 3DS perspective projection in c0..c3.
            f[0] = {0.0F, 4.02F, 0.0F, 0.0F};
            f[1] = {-2.41F, 0.0F, 0.0F, 0.0F};
            f[2] = {0.0F, 0.0F, 1.0006F, 10.006F};
            f[3] = {0.0F, 0.0F, -1.0F, 0.0F};
            // View matrix in c4..c6.
            f[4] = {1.0F, 0.0F, 0.0F, -800.0F};
            f[5] = {0.0F, 1.0F, 0.0F, camY};
            f[6] = {0.0F, 0.0F, 1.0F, -500.0F};
            // Model matrix in c8..c10.
            f[8] = {1.0F, 0.0F, 0.0F, objX};
            f[9] = {0.0F, 1.0F, 0.0F, 100.0F};
            f[10] = {0.0F, 0.0F, 1.0F, 0.0F};
            return d;
        };

        Sm3dlPicaVisualFrame prevF, curF;
        prevF.Sequence = 18000U;
        curF.Sequence = 18001U;
        prevF.TopTransfer.InputPhysicalAddress = kTopColor;
        curF.TopTransfer.InputPhysicalAddress = kTopColor;
        // Two matched world draws + one newly-appeared unmatched world draw in curF.
        prevF.Draws.push_back(makeMsrDraw(1U, 60U, -2500.0F, 10.0F));
        prevF.Draws.push_back(makeMsrDraw(2U, 72U, -2500.0F, 20.0F));
        curF.Draws.push_back(makeMsrDraw(101U, 60U, -2520.0F, 10.0F));
        curF.Draws.push_back(makeMsrDraw(102U, 72U, -2520.0F, 20.0F));
        curF.Draws.push_back(makeMsrDraw(103U, 84U, -2520.0F, 30.0F));

        Sm3dlPicaPreparedVisualTransition msrTrans;
        Sm3dlPicaVisualTransitionOptions msrOpts;
        msrOpts.CarryUnmatched = true;
        msrTrans.SetOptions(msrOpts);
        Sm3dlPicaVisualFrameViewSample msrSample;
        Check(msrTrans.Prepare(prevF, curF) &&
                  msrTrans.UnmatchedStats().CameraMeasured &&
                  msrTrans.UnmatchedStats().CarriedCurrent == 1U &&
                  msrTrans.Sample(prevF, curF, 0.5F, msrSample) &&
                  msrSample.Draws.size() == 3U &&
                  msrSample.Draws[2].VertexUniforms.has_value(),
              "non-NW4C gapped DP4 shader measures camera motion and carries unpaired draw");
        if (msrSample.Draws.size() == 3U && msrSample.Draws[2].VertexUniforms.has_value()) {
            // Unmatched draw 2 must carry c5.w halfway from -2500 to -2520 => -2510!
            Check(Near(msrSample.Draws[2].VertexUniforms->Floats[5][3], -2510.0F, 0.1F),
                  "non-NW4C unpaired draw view c5.w carried smoothly to -2510.0 at alpha=0.5");
        }
        SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
    }

    // Wave 13B-1 (Module 2A, 2B, 2C):
    // 2A: Non-NW4C 3D rigid/bone SLERP (View, Model, indexed bones; excludes Projection)
    //     + CMB per-bone rigid/polar SLERP fallback when factored motion fails (MotionIndex == -2).
    // 2B: Skybox jitter fix (CarryRowsProjectionAccepts ignores near/far row 2 for perspective
    //     draws while rejecting ortho; CarryVisualUniforms zeroes translation on rotation-only
    //     skybox view and SLERPs rotation; cameraRowsOnly && !nw4cView uses rigid SLERP).
    // 2C: 2D flat-ortho UI 60 FPS (position + RGBA8 color fade with identical UVs; UV change
    //     rejected; FlatPositionRows 96/140 relaxation + otherRowsChanged exemption with
    //     identical UVs; IsDynamicFlatUiPair 54-vertex 9-slice box).
    {
        auto makeDp4 = [](uint32_t dest, uint32_t cRow, uint32_t src2, uint32_t addrReg = 0U) noexcept -> uint32_t {
            // PICA DP4 (opcode 0x02): dest[25:21], addr[20:19], src1[18:12], src2[11:7]
            return (0x02U << 26U) | ((dest & 0x1FU) << 21U) | ((addrReg & 0x3U) << 19U) |
                   (((32U + cRow) & 0x7FU) << 12U) | ((src2 & 0x1FU) << 7U);
        };
        auto makeMov = [](uint32_t dest, uint32_t src1) noexcept -> uint32_t {
            return (0x13U << 26U) | ((dest & 0x1FU) << 21U) | ((src1 & 0x7FU) << 12U);
        };
        auto rotZ3x4 = [](float rad, float tx, float ty, float tz) noexcept
            -> std::array<std::array<float, 4>, 3> {
            const float c = std::cos(rad);
            const float s = std::sin(rad);
            return {{
                {c, -s, 0.0F, tx},
                {s,  c, 0.0F, ty},
                {0.0F, 0.0F, 1.0F, tz},
            }};
        };
        auto rowNorm3 = [](const std::array<float, 4>& r) noexcept -> float {
            return std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        };
        constexpr float kHalfPi = 1.57079632679F;
        constexpr float kCos45 = 0.70710678118F;
        constexpr float kQuarterPi = 0.78539816339F;
        constexpr float kCos225 = 0.92387953251F;
        constexpr float kSin225 = 0.38268343236F;

        SetSm3dlPicaVisualRigidMatrixBlendOverride(1);

        // --- 2A-1: Non-NW4C 3D rigid/bone SLERP (excludes Projection, SLERPs View/Model/Indexed bones) ---
        {
            SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
            auto skinnedProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            skinnedProg->UsesWorldProjectionRows = false;
            skinnedProg->UsesAddressRegister = true;
            skinnedProg->OutputSemantics[0] = {0U, 0U};
            skinnedProg->OutputSemantics[1] = {0U, 1U};
            skinnedProg->OutputSemantics[2] = {0U, 2U};
            skinnedProg->OutputSemantics[3] = {0U, 3U};
            auto words = std::make_shared<std::vector<uint32_t>>();
            // Indexed bone read at c20..c22 (addrReg=1 -> a0.x)
            words->push_back(makeDp4(17U, 20U, 0U, 1U));
            words->push_back(makeDp4(17U, 21U, 0U, 1U));
            words->push_back(makeDp4(17U, 22U, 0U, 1U));
            // Model c8..c10 -> r18
            words->push_back(makeDp4(18U, 8U, 17U));
            words->push_back(makeDp4(18U, 9U, 17U));
            words->push_back(makeDp4(18U, 10U, 17U));
            // View c4..c6 -> r19
            words->push_back(makeDp4(19U, 4U, 18U));
            words->push_back(makeDp4(19U, 5U, 18U));
            words->push_back(makeDp4(19U, 6U, 18U));
            // Projection c0..c3 -> o0
            words->push_back(makeDp4(0U, 0U, 19U));
            words->push_back(makeDp4(0U, 1U, 19U));
            words->push_back(makeDp4(0U, 2U, 19U));
            words->push_back(makeDp4(0U, 3U, 19U));
            words->push_back(0x21U << 26U); // END
            skinnedProg->ProgramWords = words;

            auto makeNonNw4c3d = [&](uint64_t subId, float angle, float projNear) {
                Sm3dlPicaVulkanDrawPlan d{};
                d.SubmissionId = subId;
                d.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                d.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
                d.VertexShader.StateKey = 0x13B12A01ULL;
                d.FragmentShader.StateKey = 0x13B12A02ULL;
                d.VertexShader.TemporalProgram = skinnedProg;
                d.State.Framebuffer.ColorPhysicalAddress = kTopColor;
                d.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
                d.State.Framebuffer.Width = 240U;
                d.State.Framebuffer.Height = 400U;
                d.State.Viewport.HalfWidth = 120.0F;
                d.State.Viewport.HalfHeight = 200.0F;
                d.State.Viewport.DepthRange = 1.0F;
                d.State.OutputMerger.Depth.TestEnabled = true;
                d.State.OutputMerger.Depth.WriteEnabled = true;
                d.State.VertexInput.AttributeCount = 4U;
                d.VertexCount = 36U;
                auto& f = d.VertexShader.Uniforms.Floats;
                f[0] = {0.0F, 2.4142F, 0.0F, 0.0F};
                f[1] = {-1.4485F, 0.0F, 0.0F, 0.0F};
                f[2] = {0.0F, 0.0F, -1.001F, projNear};
                f[3] = {0.0F, 0.0F, -1.0F, 0.0F};
                const auto viewM = rotZ3x4(angle, 0.0F, 0.0F, -50.0F);
                const auto modelM = rotZ3x4(angle, 10.0F, 0.0F, 0.0F);
                const auto bone0M = rotZ3x4(angle, 1.0F, 2.0F, 3.0F);
                const auto bone1M = rotZ3x4(angle, -1.0F, 4.0F, 0.0F);
                for (size_t r = 0; r < 3U; ++r) {
                    f[4U + r] = viewM[r];
                    f[8U + r] = modelM[r];
                    f[20U + r] = bone0M[r];
                    f[23U + r] = bone1M[r];
                }
                return d;
            };

            // Smooth 45-deg step: full rigid/bone SLERP (linear chord norm would be 0.9239, SLERP is 1.0).
            Sm3dlPicaVisualFrame prevF, curF;
            prevF.Sequence = 19001U;
            curF.Sequence = 19002U;
            prevF.TopTransfer.InputPhysicalAddress = kTopColor;
            curF.TopTransfer.InputPhysicalAddress = kTopColor;
            prevF.Draws.push_back(makeNonNw4c3d(1U, 0.0F, -0.2F));
            curF.Draws.push_back(makeNonNw4c3d(2U, kQuarterPi, -0.4F));

            Sm3dlPicaPreparedVisualTransition tr;
            Sm3dlPicaVisualTransitionOptions opts;
            opts.ExactStep = true;
            tr.SetOptions(opts);
            Sm3dlPicaVisualFrameViewSample sample;
            Check(tr.Prepare(prevF, curF) && tr.Sample(prevF, curF, 0.5F, sample) &&
                      sample.Draws.size() == 1U && sample.Draws[0].VertexUniforms.has_value(),
                  "2A-1: non-NW4C 3D skinned draw prepares and samples");
            if (sample.Draws.size() == 1U && sample.Draws[0].VertexUniforms.has_value()) {
                const auto& sf = sample.Draws[0].VertexUniforms->Floats;
                // Projection stays linearly interpolated (excluded from rigid SLERP).
                Check(Near(sf[2][3], -0.3F, 1e-4F),
                      "2A-1: projection row c2 excluded from rigid SLERP");
                // View, Model, and indexed bones 0 & 1 must be SLERPed (unit row norm ~1.0, cos/sin 22.5 deg).
                for (const size_t baseRow : {size_t{4U}, size_t{8U}, size_t{20U}, size_t{23U}}) {
                    Check(Near(rowNorm3(sf[baseRow]), 1.0F, 2e-3F) &&
                              Near(sf[baseRow][0], kCos225, 2e-3F) &&
                              Near(sf[baseRow][1], -kSin225, 2e-3F),
                          "2A-1: non-NW4C rigid/bone matrix SLERPs without chord shrinkage at row " +
                              std::to_string(baseRow));
                }
            }

            // 2B-2: cameraRowsOnly && !nw4cView (forced by 90-deg Model jump) still SLERPs View row c4..c6!
            {
                Sm3dlPicaVisualFrame jp, jc;
                jp.Sequence = 19002U;
                jc.Sequence = 19003U;
                jp.TopTransfer.InputPhysicalAddress = kTopColor;
                jc.TopTransfer.InputPhysicalAddress = kTopColor;
                jp.Draws.push_back(makeNonNw4c3d(1U, 0.0F, -0.2F));
                jc.Draws.push_back(makeNonNw4c3d(2U, kHalfPi, -0.4F));
                Sm3dlPicaPreparedVisualTransition jtr;
                jtr.SetOptions(opts);
                Sm3dlPicaVisualFrameViewSample jsample;
                Check(jtr.Prepare(jp, jc) && jtr.Sample(jp, jc, 0.5F, jsample) &&
                          jsample.Draws.size() == 1U && jsample.Draws[0].VertexUniforms.has_value(),
                      "2B-2: non-NW4C cameraRowsOnly draw prepares and samples");
                if (jsample.Draws.size() == 1U && jsample.Draws[0].VertexUniforms.has_value()) {
                    const auto& jsf = jsample.Draws[0].VertexUniforms->Floats;
                    Check(Near(rowNorm3(jsf[4U]), 1.0F, 2e-3F) &&
                              Near(jsf[4U][0], kCos45, 2e-3F) &&
                              Near(jsf[4U][1], -kCos45, 2e-3F),
                          "2B-2: cameraRowsOnly && !nw4cView SLERPs dp4Rows.ViewFirstRow without chord shrinkage");
                }
            }
            SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
        }

        // --- 2A-2: CMB per-bone rigid/polar SLERP fallback when factored motion fails (MotionIndex == -2) ---
        {
            SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
            auto cmbProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            cmbProg->UsesWorldProjectionRows = false;
            cmbProg->AffineLayout.ModelView = {4U, 1U};
            cmbProg->AffineLayout.Palette = {20U, 10U};

            auto boneBuf = std::make_shared<std::vector<uint8_t>>(12U * 4U, 0U);
            for (size_t v = 0; v < 12U; ++v) {
                (*boneBuf)[v * 4U + 0U] = (v < 6U) ? 0U : 1U; // touches slots 0 and 1
            }

            auto makeCmbFallback = [&](uint64_t subId, float angle) {
                Sm3dlPicaVulkanDrawPlan d{};
                d.SubmissionId = subId;
                d.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                d.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
                d.VertexShader.StateKey = 0x13B12A10ULL;
                d.FragmentShader.StateKey = 0x13B12A11ULL;
                d.VertexShader.TemporalProgram = cmbProg;
                d.State.Framebuffer.ColorPhysicalAddress = kTopColor;
                d.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
                d.State.Framebuffer.Width = 240U;
                d.State.Framebuffer.Height = 400U;
                d.State.Viewport.HalfWidth = 120.0F;
                d.State.Viewport.HalfHeight = 200.0F;
                d.State.Viewport.DepthRange = 1.0F;
                d.State.OutputMerger.Depth.TestEnabled = true;
                d.VertexCount = 12U;
                Sm3dlPicaVulkanVertexBinding bBinding;
                bBinding.Binding = 1U;
                bBinding.ByteStride = 4U;
                bBinding.SharedBytes = boneBuf;
                d.VertexBindings.push_back(bBinding);
                d.VertexAttributes.push_back({6U, 1U, Sm3dlPicaVertexFormat::UnsignedByte, 1U, 0U});
                auto& u = d.VertexShader.Uniforms;
                u.BooleanMask = 4U; // 1-influence skinned CMB
                u.Floats[0] = {1.2F, 0.0F, 0.0F, 0.0F};
                u.Floats[1] = {0.0F, 2.1F, 0.0F, 0.0F};
                u.Floats[2] = {0.0F, 0.0F, -1.0F, -2.0F};
                u.Floats[3] = {0.0F, 0.0F, -1.0F, 0.0F};
                u.Floats[89] = {0.0F, 0.0F, 0.0F, 1.0F};
                u.Floats[93] = {0.0F, 1.0F, 2.0F, 3.0F};
                u.Floats[95] = {3.0F, 4.0F, 5.0F, 32.0F};
                const auto mv = rotZ3x4(angle, 0.0F, 0.0F, -100.0F);
                const auto b0 = rotZ3x4(angle, 3.0F, 0.0F, 0.0F);
                for (size_t r = 0; r < 3U; ++r) {
                    u.Floats[4U + r] = mv[r];
                    u.Floats[20U + r] = b0[r];
                    // Slot 1 (c23..c25) intentionally degenerate/zero so factored palette motion fails (-2).
                    u.Floats[23U + r] = {0.0F, 0.0F, 0.0F, 0.0F};
                }
                return d;
            };

            Sm3dlPicaVisualFrame prevF, curF;
            prevF.Sequence = 19003U;
            curF.Sequence = 19004U;
            prevF.TopTransfer.InputPhysicalAddress = kTopColor;
            curF.TopTransfer.InputPhysicalAddress = kTopColor;
            prevF.Draws.push_back(makeCmbFallback(1U, 0.0F));
            curF.Draws.push_back(makeCmbFallback(2U, kHalfPi));

            Sm3dlPicaPreparedVisualTransition tr;
            Sm3dlPicaVisualTransitionOptions opts;
            opts.ExactStep = true;
            tr.SetOptions(opts);
            Sm3dlPicaVisualFrameViewSample sample;
            Check(tr.Prepare(prevF, curF) && tr.Sample(prevF, curF, 0.5F, sample) &&
                      sample.Draws.size() == 1U && sample.Draws[0].VertexUniforms.has_value(),
                  "2A-2: CMB fallback draw prepares and samples");
            if (sample.Draws.size() == 1U && sample.Draws[0].VertexUniforms.has_value()) {
                const auto& sf = sample.Draws[0].VertexUniforms->Floats;
                Check(Near(rowNorm3(sf[4U]), 1.0F, 2e-3F) && Near(sf[4U][0], kCos45, 2e-3F) &&
                          Near(rowNorm3(sf[20U]), 1.0F, 2e-3F) && Near(sf[20U][0], kCos45, 2e-3F),
                      "2A-2: CMB per-bone SLERP fallback preserves unit length on ModelView and active bone 0");
            }
            SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
        }

        // --- 2B: Skybox jitter fix (CarryRowsProjectionAccepts near/far row 2 + rotation-only translation zero + SLERP) ---
        {
            SetSm3dlPicaVisualCarryCameraRowsOverride(1);
            SetSm3dlPicaVisualCarryRowsProjectionOverride(1);
            auto camWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                makeDp4(16U, 0x5AU, 0U), makeDp4(16U, 0x5BU, 0U), makeDp4(16U, 0x5CU, 0U),
                makeDp4(0U, 0x56U, 16U), makeDp4(0U, 0x57U, 16U), makeDp4(0U, 0x58U, 16U), makeDp4(0U, 0x59U, 16U),
                0x21U << 26U,
            });
            auto camProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            camProg->UsesWorldProjectionRows = true;
            camProg->ProgramWords = camWords;

            auto makeSkySceneDraw = [&](uint64_t subId, uint64_t vkey, uint32_t verts,
                                        float angle, float tx, float ty, float tz,
                                        std::array<float, 4> projRow2, bool ortho) {
                Sm3dlPicaVulkanDrawPlan d{};
                d.SubmissionId = subId;
                d.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                d.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
                d.VertexShader.StateKey = vkey;
                d.FragmentShader.StateKey = 0x13B12B01ULL;
                d.VertexShader.TemporalProgram = camProg;
                d.State.Framebuffer.ColorPhysicalAddress = kTopColor;
                d.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
                d.State.Framebuffer.Width = 240U;
                d.State.Framebuffer.Height = 400U;
                d.State.Viewport.HalfWidth = 120.0F;
                d.State.Viewport.HalfHeight = 200.0F;
                d.State.Viewport.DepthRange = 1.0F;
                d.State.OutputMerger.Depth.TestEnabled = true;
                d.VertexCount = verts;
                auto& f = d.VertexShader.Uniforms.Floats;
                if (ortho) {
                    f[0x56] = {0.0F, 0.005F, 0.0F, 0.0F};
                    f[0x57] = {-0.008F, 0.0F, 0.0F, 0.0F};
                    f[0x58] = {0.0F, 0.0F, -0.001F, -1.0F};
                    f[0x59] = {0.0F, 0.0F, 0.0F, 1.0F};
                } else {
                    f[0x56] = {0.0F, 2.4142136F, 0.0F, 0.0F};
                    f[0x57] = {-1.4485281F, 0.0F, 0.0F, 0.0F};
                    f[0x58] = projRow2;
                    f[0x59] = {0.0F, 0.0F, -1.0F, 0.0F};
                }
                const auto vm = rotZ3x4(angle, tx, ty, tz);
                for (size_t r = 0; r < 3U; ++r) f[0x5AU + r] = vm[r];
                return d;
            };

            const std::array<float, 4> worldNearFar{0.0F, 0.0F, -1.001F, -0.2F};
            const std::array<float, 4> skyNearFar{0.0F, 0.0F, -1.0001F, -20.0F};
            Sm3dlPicaVisualFrame prevF, curF;
            prevF.Sequence = 19005U;
            curF.Sequence = 19006U;
            prevF.TopTransfer.InputPhysicalAddress = kTopColor;
            curF.TopTransfer.InputPhysicalAddress = kTopColor;
            // Two matched world donors rotating 60 deg + translating (+50, 0, -20).
            for (uint32_t i = 0; i < 2U; ++i) {
                prevF.Draws.push_back(makeSkySceneDraw(10U + i, 0x13B12B10ULL, 30U + i * 6U,
                                                       0.0F, 0.0F, 0.0F, -10.0F, worldNearFar, false));
                curF.Draws.push_back(makeSkySceneDraw(20U + i, 0x13B12B10ULL, 30U + i * 6U,
                                                      1.0471975F, 50.0F, 0.0F, -30.0F, worldNearFar, false));
            }
            // Unpaired skybox draw: different near/far row 2, rotation-only view (translation == 0).
            curF.Draws.push_back(makeSkySceneDraw(30U, 0x13B12B20ULL, 96U,
                                                  1.0471975F, 0.0F, 0.0F, 0.0F, skyNearFar, false));
            // Unpaired ortho HUD draw: must still be rejected by CarryRowsProjectionAccepts!
            curF.Draws.push_back(makeSkySceneDraw(31U, 0x13B12B30ULL, 6U,
                                                  0.0F, 0.0F, 0.0F, 0.0F, worldNearFar, true));

            Sm3dlPicaPreparedVisualTransition tr;
            Sm3dlPicaVisualTransitionOptions opts;
            opts.ExactStep = true;
            opts.CarryUnmatched = true;
            tr.SetOptions(opts);
            Sm3dlPicaVisualFrameViewSample sample;
            Check(tr.Prepare(prevF, curF) &&
                      tr.UnmatchedStats().CameraMeasured &&
                      tr.UnmatchedStats().CarriedCurrent == 1U &&
                      tr.UnmatchedStats().RowsProjectionRejected == 1U &&
                      tr.Sample(prevF, curF, 0.5F, sample) &&
                      sample.Draws.size() == 4U,
                  "2B: CarryRowsProjectionAccepts accepts skybox near/far row 2 difference and rejects ortho HUD");
            if (sample.Draws.size() == 4U && sample.Draws[2].VertexUniforms.has_value()) {
                const auto& sf = sample.Draws[2].VertexUniforms->Floats;
                Check(std::fabs(sf[0x5AU][3]) < 1e-3F &&
                          std::fabs(sf[0x5BU][3]) < 1e-3F &&
                          std::fabs(sf[0x5CU][3]) < 1e-3F,
                      "2B: rotation-only skybox carry zeroes camera translation");
                Check(Near(rowNorm3(sf[0x5AU]), 1.0F, 2e-3F) &&
                          Near(sf[0x5AU][0], std::cos(0.5235987F), 2e-3F),
                      "2B: skybox carry uses rigid SLERP (unit row norm at 30 deg midpoint)");
            }
            SetSm3dlPicaVisualCarryCameraRowsOverride(-1);
            SetSm3dlPicaVisualCarryRowsProjectionOverride(-1);
        }

        // --- 2C: Non-NW4C 2D flat-ortho UI 60 FPS (position + RGBA8 color fade, UV guard, 96/140 slide, 9-slice) ---
        {
            SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
            auto flatProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            flatProg->UsesWorldProjectionRows = false;
            flatProg->OutputSemantics[0] = {0U, 0U};
            flatProg->OutputSemantics[1] = {0U, 1U};
            flatProg->OutputSemantics[2] = {0U, 2U};
            flatProg->OutputSemantics[3] = {0U, 3U};
            flatProg->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                makeDp4(0U, 0U, 0U), makeDp4(0U, 1U, 0U), makeDp4(0U, 2U, 0U), makeDp4(0U, 3U, 0U),
                makeMov(1U, 32U + 10U),
                0x21U << 26U,
            });

            struct UiVert {
                float X, Y, Z;
                float U, V;
                uint8_t R, G, B, A;
            };
            auto makeUiVb = [&](float dx, float uvShift, uint8_t r, uint8_t g, uint8_t b, uint8_t a,
                                uint32_t vertCount) {
                std::vector<uint8_t> bytes(vertCount * sizeof(UiVert));
                for (uint32_t i = 0; i < vertCount; ++i) {
                    UiVert v{};
                    v.X = static_cast<float>(i % 3U) * 20.0F + dx;
                    v.Y = static_cast<float>((i / 3U) % 3U) * 16.0F;
                    v.Z = 0.0F;
                    v.U = static_cast<float>(i & 1U) + uvShift;
                    v.V = static_cast<float>((i >> 1U) & 1U);
                    v.R = r;
                    v.G = g;
                    v.B = b;
                    v.A = a;
                    std::memcpy(bytes.data() + i * sizeof(UiVert), &v, sizeof(UiVert));
                }
                return std::make_shared<const std::vector<uint8_t>>(std::move(bytes));
            };
            auto makeFlatUiDraw = [&](uint64_t subId, uint64_t vkey,
                                      std::shared_ptr<const std::vector<uint8_t>> vb,
                                      uint32_t vertCount, float uniformTx, float colorRow) {
                Sm3dlPicaVulkanDrawPlan d{};
                d.SubmissionId = subId;
                d.CompositionDomain = Sm3dlPicaCompositionDomain::Ui;
                d.Composition.Layer = Sm3dlPicaCompositionLayer::Ui;
                d.VertexShader.StateKey = vkey;
                d.FragmentShader.StateKey = 0x13B12C01ULL;
                d.VertexShader.TemporalProgram = flatProg;
                d.State.Framebuffer.ColorPhysicalAddress = kTopColor;
                d.State.Framebuffer.Width = 240U;
                d.State.Framebuffer.Height = 400U;
                d.State.Viewport.HalfWidth = 120.0F;
                d.State.Viewport.HalfHeight = 200.0F;
                d.State.Viewport.DepthRange = 1.0F;
                d.State.OutputMerger.Depth.TestEnabled = false;
                d.State.OutputMerger.Depth.WriteEnabled = false;
                d.State.FlatRows.Known = true;
                d.State.FlatRows.Read = {uint64_t{0xFU} | (uint64_t{1} << 10U), 0ULL};
                d.State.FlatRows.PositionOnly = {uint64_t{0xFU}, 0ULL};
                d.VertexCount = vertCount;
                Sm3dlPicaVulkanVertexBinding bind{};
                bind.Binding = 0U;
                bind.ByteStride = sizeof(UiVert);
                bind.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
                bind.SharedBytes = std::move(vb);
                d.VertexBindings.push_back(std::move(bind));
                d.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 0U});
                d.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 2U, 12U});
                d.VertexAttributes.push_back({2U, 0U, Sm3dlPicaVertexFormat::UnsignedByte, 4U, 20U});
                Sm3dlPicaVulkanTextureBinding tb{};
                tb.Slot = 0U;
                tb.State.Enabled = true;
                tb.State.PhysicalAddress = 0x24000000U;
                tb.State.Width = 256U;
                tb.State.Height = 256U;
                d.Textures.push_back(tb);
                auto& f = d.VertexShader.Uniforms.Floats;
                f[0] = {1.0F, 0.0F, 0.0F, uniformTx};
                f[1] = {0.0F, 1.0F, 0.0F, 0.0F};
                f[2] = {0.0F, 0.0F, 1.0F, 0.0F};
                f[3] = {0.0F, 0.0F, 0.0F, 1.0F};
                f[10] = {colorRow, colorRow, colorRow, 1.0F};
                return d;
            };

            // 2C-1: Position slide + RGBA8 vertex color fade with identical UVs -> blends BOTH.
            {
                Sm3dlPicaVisualFrame prevF, curF;
                prevF.Sequence = 19010U;
                curF.Sequence = 19011U;
                prevF.TopTransfer.InputPhysicalAddress = kTopColor;
                curF.TopTransfer.InputPhysicalAddress = kTopColor;
                prevF.Draws.push_back(makeFlatUiDraw(1U, 0x13B12C10ULL,
                                                     makeUiVb(0.0F, 0.0F, 0U, 0U, 0U, 0U, 6U),
                                                     6U, 0.0F, 1.0F));
                curF.Draws.push_back(makeFlatUiDraw(2U, 0x13B12C10ULL,
                                                    makeUiVb(30.0F, 0.0F, 200U, 100U, 50U, 255U, 6U),
                                                    6U, 0.0F, 1.0F));
                Sm3dlPicaPreparedVisualTransition tr;
                Sm3dlPicaVisualFrameViewSample sample;
                Check(tr.Prepare(prevF, curF) && tr.Sample(prevF, curF, 0.5F, sample) &&
                          sample.Draws.size() == 1U && sample.Draws[0].HasVertexBindingOverrides &&
                          !sample.Draws[0].VertexBindings.empty(),
                      "2C-1: flat-ortho quad sliding + RGBA8 color fading blends per-vertex");
                if (sample.Draws.size() == 1U && sample.Draws[0].HasVertexBindingOverrides &&
                    !sample.Draws[0].VertexBindings.empty()) {
                    const auto bytes = sample.Draws[0].VertexBindings[0].ResolvedBytes();
                    if (bytes.size() >= sizeof(UiVert)) {
                        UiVert mid{};
                        std::memcpy(&mid, bytes.data(), sizeof(UiVert));
                        Check(Near(mid.X, 15.0F, 1e-3F) &&
                                  mid.R == 100U && mid.G == 50U && mid.B == 25U && mid.A == 128U,
                              "2C-1: blended vertex has exact midpoint X=15 and RGBA8={100,50,25,128}");
                    }
                }
            }

            // 2C-2: Changed 2-component UVs must reject per-vertex blend (no glyph/sprite smearing).
            {
                Sm3dlPicaVisualFrame prevF, curF;
                prevF.Sequence = 19012U;
                curF.Sequence = 19013U;
                prevF.TopTransfer.InputPhysicalAddress = kTopColor;
                curF.TopTransfer.InputPhysicalAddress = kTopColor;
                prevF.Draws.push_back(makeFlatUiDraw(1U, 0x13B12C20ULL,
                                                     makeUiVb(0.0F, 0.0F, 0U, 0U, 0U, 0U, 6U),
                                                     6U, 0.0F, 1.0F));
                curF.Draws.push_back(makeFlatUiDraw(2U, 0x13B12C20ULL,
                                                    makeUiVb(30.0F, 0.25F, 200U, 100U, 50U, 255U, 6U),
                                                    6U, 0.0F, 1.0F));
                Sm3dlPicaPreparedVisualTransition tr;
                Sm3dlPicaVisualFrameViewSample sample;
                Check(tr.Prepare(prevF, curF) && tr.Sample(prevF, curF, 0.5F, sample) &&
                          sample.Draws.size() == 1U && !sample.Draws[0].HasVertexBindingOverrides,
                      "2C-2: differing 2-component UVs reject per-vertex flat UI blend");
            }

            // 2C-3: FlatPositionRows 96/140 relaxation + otherRowsChanged exemption + 54-vert 9-slice box.
            {
                Sm3dlPicaVisualFrame prevF, curF;
                prevF.Sequence = 19014U;
                curF.Sequence = 19015U;
                prevF.TopTransfer.InputPhysicalAddress = kTopColor;
                curF.TopTransfer.InputPhysicalAddress = kTopColor;
                auto vb54 = makeUiVb(0.0F, 0.0F, 255U, 255U, 255U, 255U, 54U);
                prevF.Draws.push_back(makeFlatUiDraw(1U, 0x13B12C30ULL, vb54, 54U, 0.0F, 0.2F));
                curF.Draws.push_back(makeFlatUiDraw(2U, 0x13B12C30ULL, vb54, 54U, 110.0F, 0.8F));
                Sm3dlPicaPreparedVisualTransition tr;
                Sm3dlPicaVisualFrameViewSample sample;
                Check(tr.Prepare(prevF, curF) && tr.Sample(prevF, curF, 0.5F, sample) &&
                          sample.Draws.size() == 1U && sample.Draws[0].VertexUniforms.has_value(),
                      "2C-3: 54-vertex 9-slice box with byte-identical UVs slides 110px while color uniform changes");
                if (sample.Draws.size() == 1U && sample.Draws[0].VertexUniforms.has_value()) {
                    Check(Near(sample.Draws[0].VertexUniforms->Floats[0][3], 55.0F, 1e-3F),
                          "2C-3: 54-vertex 9-slice translation interpolates cleanly to 55.0 at alpha=0.5");
                }
            }

            // 2C-4: Multi-quad two-half area-title banner (!strictUnique):
            //   (a) Shared unit-quad VBO positioned via uniforms with changing tint/alpha uniform
            //       must NOT cross-pair left half (x=0, faded) with right half (x=100, opaque).
            //   (b) Per-vertex positioned two-half banner with identical UVs and RGBA8 color
            //       must NOT cross-pair across 100px when left half disappears (no 1-frame right-half alpha drop).
            {
                // (a) Uniform-positioned shared VBO: prev has left (x=0, color=0.0) & right (x=100, color=1.0);
                //     cur has only right (x=100, color=1.0) plus a different far quad (x=210, color=1.0),
                //     or prev has left (x=0, color=0.0) & cur has right (x=100, color=1.0) in a 2->1 group.
                auto sharedUnitVb = makeUiVb(0.0F, 0.0F, 255U, 255U, 255U, 255U, 6U);
                Sm3dlPicaVisualFrame prevF, curF;
                prevF.Sequence = 19016U;
                curF.Sequence = 19017U;
                prevF.TopTransfer.InputPhysicalAddress = kTopColor;
                curF.TopTransfer.InputPhysicalAddress = kTopColor;
                prevF.Draws.push_back(makeFlatUiDraw(1U, 0x13B12C40ULL, sharedUnitVb, 6U, 0.0F, 0.0F));
                prevF.Draws.push_back(makeFlatUiDraw(2U, 0x13B12C40ULL, sharedUnitVb, 6U, -120.0F, 0.0F));
                curF.Draws.push_back(makeFlatUiDraw(3U, 0x13B12C40ULL, sharedUnitVb, 6U, 100.0F, 1.0F));
                Sm3dlPicaPreparedVisualTransition tr;
                Sm3dlPicaVisualFrameViewSample sample;
                Check(tr.Prepare(prevF, curF) && tr.Sample(prevF, curF, 0.5F, sample) &&
                          sample.Draws.size() == 1U,
                      "2C-4a: non-unique two-half uniform banner prepares and samples");
                if (sample.Draws.size() == 1U) {
                    const auto& floats = sample.Draws[0].VertexUniforms
                                             ? sample.Draws[0].VertexUniforms->Floats
                                             : sample.Draws[0].BasePlan->VertexShader.Uniforms.Floats;
                    Check(Near(floats[0][3], 100.0F, 1e-3F) && Near(floats[10][0], 1.0F, 1e-3F),
                          "2C-4a: non-unique shared-VBO banner half does not cross-pair 100px with faded sibling");
                }
            }
            {
                // (b) Per-vertex positioned two-half banner with identical UVs and RGBA8 vertex alpha:
                //     prev has left half (x=0, A=0) and far sibling (x=-120, A=0); cur has right half (x=100, A=255).
                //     Bounding-box step guard in FlatPerVertexPositionOnly must reject 100px cross-pair so
                //     right half keeps A=255 (no 1-frame drop to A=128).
                Sm3dlPicaVisualFrame prevF, curF;
                prevF.Sequence = 19018U;
                curF.Sequence = 19019U;
                prevF.TopTransfer.InputPhysicalAddress = kTopColor;
                curF.TopTransfer.InputPhysicalAddress = kTopColor;
                prevF.Draws.push_back(makeFlatUiDraw(1U, 0x13B12C41ULL,
                                                     makeUiVb(0.0F, 0.0F, 255U, 255U, 255U, 0U, 6U),
                                                     6U, 0.0F, 1.0F));
                prevF.Draws.push_back(makeFlatUiDraw(2U, 0x13B12C41ULL,
                                                     makeUiVb(-120.0F, 0.0F, 255U, 255U, 255U, 0U, 6U),
                                                     6U, 0.0F, 1.0F));
                curF.Draws.push_back(makeFlatUiDraw(3U, 0x13B12C41ULL,
                                                    makeUiVb(100.0F, 0.0F, 255U, 255U, 255U, 255U, 6U),
                                                    6U, 0.0F, 1.0F));
                Sm3dlPicaPreparedVisualTransition tr;
                Sm3dlPicaVisualFrameViewSample sample;
                Check(tr.Prepare(prevF, curF) && tr.Sample(prevF, curF, 0.5F, sample) &&
                          sample.Draws.size() == 1U && !sample.Draws[0].HasVertexBindingOverrides,
                      "2C-4b: per-vertex two-half banner rejects 100px sibling cross-pair and preserves full right-half alpha");
            }

            // 2C-5: Stationary per-vertex RGBA8 color-fading non-NW4C flat-ortho banner (FlatColorOnlyVertexDiff)
            //       blends cleanly in SampleVisualFrameViewWithMatching (parity with SampleVisualFrameWithMatching,
            //       eliminating 30Hz/60Hz split between stationary and moving banner halves).
            {
                Sm3dlPicaVisualFrame prevF, curF;
                prevF.Sequence = 19020U;
                curF.Sequence = 19021U;
                prevF.TopTransfer.InputPhysicalAddress = kTopColor;
                curF.TopTransfer.InputPhysicalAddress = kTopColor;
                prevF.Draws.push_back(makeFlatUiDraw(1U, 0x13B12C50ULL,
                                                     makeUiVb(100.0F, 0.0F, 200U, 100U, 50U, 0U, 6U),
                                                     6U, 0.0F, 1.0F));
                curF.Draws.push_back(makeFlatUiDraw(2U, 0x13B12C50ULL,
                                                    makeUiVb(100.0F, 0.0F, 200U, 100U, 50U, 255U, 6U),
                                                    6U, 0.0F, 1.0F));
                Sm3dlPicaPreparedVisualTransition tr;
                Sm3dlPicaVisualFrameViewSample sample;
                Check(tr.Prepare(prevF, curF) && tr.Sample(prevF, curF, 0.5F, sample) &&
                          sample.Draws.size() == 1U && sample.Draws[0].HasVertexBindingOverrides &&
                          !sample.Draws[0].VertexBindings.empty(),
                      "2C-5: stationary non-NW4C flat-ortho RGBA8 color fade blends via view sampler");
                if (sample.Draws.size() == 1U && sample.Draws[0].HasVertexBindingOverrides &&
                    !sample.Draws[0].VertexBindings.empty()) {
                    const auto bytes = sample.Draws[0].VertexBindings[0].ResolvedBytes();
                    if (bytes.size() >= sizeof(UiVert)) {
                        UiVert mid{};
                        std::memcpy(&mid, bytes.data(), sizeof(UiVert));
                        Check(Near(mid.X, 100.0F, 1e-3F) &&
                                  mid.R == 200U && mid.G == 100U && mid.B == 50U && mid.A == 128U,
                              "2C-5: stationary flat-ortho RGBA8 color fade lands at exact midpoint A=128");
                    }
                }
            }
            SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
        }
        SetSm3dlPicaVisualRigidMatrixBlendOverride(-1);
    }

    // Wave 20 regression A: PictureFont20 in-place uniform scale pop-in
    // (GameCountUp +10 timer pickup: 0.4 -> 1.2 scale, zero UV change,
    // stationary in place) interpolates smoothly at alpha=0.5, while a
    // cross-screen PictureFont20 jump with large scale change stays rejected.
    {
        auto makePopFont = [&](uint64_t sub, float scale, float tx) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 10201U, flat, 0.0F, 0.0F, 1.0F);
            plan.VertexCount = 6U;
            Sm3dlPicaVulkanTextureBinding tex;
            tex.Slot = 0U;
            tex.State.Enabled = true;
            tex.State.Width = 32U;
            tex.State.Height = 256U;
            tex.State.PhysicalAddress = 0x18800000U;
            plan.Textures.push_back(tex);
            plan.State.FlatRows.Known = true;
            plan.State.FlatRows.Read = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.State.FlatRows.PositionOnly = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.VertexShader.Uniforms.Floats[4] = {scale, 0.0F, 0.0F, tx};
            plan.VertexShader.Uniforms.Floats[5] = {0.0F, scale, 0.0F, 100.0F};
            return plan;
        };
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 19100U;
        f1.Sequence = 19101U;
        f0.TopTransfer.InputPhysicalAddress = kTopColor;
        f1.TopTransfer.InputPhysicalAddress = kTopColor;
        f0.Draws.push_back(makePopFont(1U, 0.4F, 200.0F));
        f1.Draws.push_back(makePopFont(2U, 1.2F, 200.0F));
        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                  sample.Draws.size() == 1U && sample.Draws[0].VertexUniforms.has_value() &&
                  Near(sample.Draws[0].VertexUniforms->Floats[4][0], 0.8F, 1e-3F),
              "Wave 20: PictureFont20 in-place scale pop-in (+10 popup) interpolates at alpha=0.5");

        Sm3dlPicaVisualFrame j0, j1;
        j0.Sequence = 19102U;
        j1.Sequence = 19103U;
        j0.TopTransfer.InputPhysicalAddress = kTopColor;
        j1.TopTransfer.InputPhysicalAddress = kTopColor;
        j0.Draws.push_back(makePopFont(1U, 0.4F, 100.0F));
        j1.Draws.push_back(makePopFont(2U, 1.2F, 260.0F));
        Sm3dlPicaVisualTransitionStats jStats;
        Sm3dlPicaVisualFrameViewSample jSample;
        Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(j0, j1, 0.5F, jStats, jSample) &&
                  jSample.Draws.size() == 1U && !jSample.Draws[0].VertexUniforms.has_value(),
              "Wave 20: PictureFont20 large scale + cross-screen jump stays rejected");
    }

    // Wave 20 regression B: tight cluster of 4 bursting coins popping out of a
    // ground-pounded enemy (35-45 units/step with pop-in scaling alongside 6
    // stationary level coins) pairs all 4 bursting coins via Pass 2b instead of
    // dropping to 30 FPS under kOutlierClearRatio.
    {
        auto makeCoin = [&](uint64_t sub, float x, float y, float z, float scale) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 10202U, model, 0.0F, 0.0F, 1.0F);
            plan.VertexShader.Uniforms.Floats[3] = {scale, 0.0F, 0.0F, x};
            plan.VertexShader.Uniforms.Floats[4] = {0.0F, scale, 0.0F, y};
            plan.VertexShader.Uniforms.Floats[5] = {0.0F, 0.0F, scale, z};
            plan.VertexShader.Uniforms.Floats[90] = {1.0F, 0.0F, 0.0F, 0.0F};
            plan.VertexShader.Uniforms.Floats[91] = {0.0F, 1.0F, 0.0F, 0.0F};
            plan.VertexShader.Uniforms.Floats[92] = {0.0F, 0.0F, 1.0F, 0.0F};
            return plan;
        };
        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 19110U;
        f1.Sequence = 19111U;
        f0.TopTransfer.InputPhysicalAddress = kTopColor;
        f1.TopTransfer.InputPhysicalAddress = kTopColor;
        // 6 stationary coins clamp Pass 1 threshold to kPlaceMinThreshold (24).
        for (int i = 0; i < 6; ++i) {
            const float sx = 500.0F + static_cast<float>(i) * 100.0F;
            f0.Draws.push_back(makeCoin(static_cast<uint64_t>(i + 1), sx, 0.0F, 0.0F, 1.0F));
            f1.Draws.push_back(makeCoin(static_cast<uint64_t>(i + 20), sx, 0.0F, 0.0F, 1.0F));
        }
        // 4 tightly clustered coins launching upward/outward ~40 units/step from origin with pop-in scale.
        const float p0[4][3] = {{-12.0F, 10.0F, 0.0F}, {12.0F, 10.0F, 0.0F}, {0.0F, 10.0F, -12.0F}, {0.0F, 10.0F, 12.0F}};
        const float p1[4][3] = {{-34.0F, 44.0F, 0.0F}, {34.0F, 44.0F, 0.0F}, {0.0F, 44.0F, -34.0F}, {0.0F, 44.0F, 34.0F}};
        for (int i = 0; i < 4; ++i) {
            f0.Draws.push_back(makeCoin(static_cast<uint64_t>(10 + i), p0[i][0], p0[i][1], p0[i][2], 0.45F));
            f1.Draws.push_back(makeCoin(static_cast<uint64_t>(30 + i), p1[i][0], p1[i][1], p1[i][2], 0.90F));
        }
        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                  stats.UnmatchedCurrentDraws == 0U && stats.UnmatchedPreviousDraws == 0U &&
                  sample.Draws.size() == 10U &&
                  sample.Draws[6].VertexUniforms.has_value() &&
                  Near(sample.Draws[6].VertexUniforms->Floats[4][3], 27.0F, 1.0F),
              "Wave 20: tightly clustered bursting ground-pound coins pair and interpolate at 60 FPS");
    }

}

#if defined(__GNUC__)
__attribute__((noinline))
#endif
void RunWeakPairsSectionC(const Kind& model, const Kind& particle, const Kind& stencil, const Kind& flat) {
    (void)model; (void)particle; (void)stencil; (void)flat;
    // Wave 20 regression C: after a hit-stop freeze fills continuity history with
    // zeros, character invincibility blinking drops draw coverage below 0.85 while
    // movement resumes, yet the 3D camera stays continuous -> must NOT cut.
    {
        Sm3dlPicaVisualContinuityTracker blinkTracker;
        Sm3dlPicaVisualTransitionStats frozen{};
        frozen.TopTargetMatchedDraws = 40;
        frozen.MatchedDrawCoverage = 1.0;
        frozen.MedianNormalizedContinuousDelta = 0.0;
        frozen.CameraMatchedDraws = 20;
        frozen.CameraDiscontinuousDraws = 0;
        bool allFrozenOk = true;
        for (int i = 0; i < 20; ++i) {
            allFrozenOk = allFrozenOk && blinkTracker.Accept(frozen);
        }
        Sm3dlPicaVisualTransitionStats blinkResume = frozen;
        blinkResume.MatchedDrawCoverage = 0.72;
        blinkResume.MedianNormalizedContinuousDelta = 1.5;
        Sm3dlPicaVisualTransitionStats particleBurst = frozen;
        particleBurst.MatchedDrawCoverage = 0.42;
        particleBurst.OpaqueMatchedDrawCoverage = 0.92;
        particleBurst.MedianNormalizedContinuousDelta = 2.0;
        Sm3dlPicaVisualTransitionStats trueSwap = frozen;
        trueSwap.MatchedDrawCoverage = 0.30;
        trueSwap.MedianNormalizedContinuousDelta = 2.0;
        Sm3dlPicaVisualTransitionStats opaqueSwap = frozen;
        opaqueSwap.MatchedDrawCoverage = 0.30;
        opaqueSwap.OpaqueMatchedDrawCoverage = 0.25;
        opaqueSwap.MedianNormalizedContinuousDelta = 2.0;
        Check(allFrozenOk && blinkTracker.Accept(blinkResume) &&
                  blinkTracker.Accept(particleBurst) &&
                  !blinkTracker.Accept(trueSwap) &&
                  !blinkTracker.Accept(opaqueSwap),
              "Wave 20/22: blink and boss-stomp particle burst keep 60 FPS while full scene swaps still cut");
    }

    // Wave 21A Task 1: Stencil shadow-volume write coupling when color writes are
    // suppressed via LogicOperation::NoOp or Blend(Zero, One) with ColorWriteMask=0xF.
    {
        auto makeSuppressedShadowPass = [&](uint64_t sub, Sm3dlPicaCullMode cull,
                                            Sm3dlPicaStencilAction passOp, bool useBlendZeroOne,
                                            float tx, float camX) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 48U, model, tx, camX, 1.0F);
            plan.VertexShader.StateKey = 0x77320ULL;
            plan.FragmentShader.StateKey = 0x77321ULL;
            plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            plan.State.CullMode = cull;
            plan.State.OutputMerger.ColorWriteMask = 0xFU;
            plan.State.OutputMerger.Depth.TestEnabled = true;
            plan.State.OutputMerger.Depth.WriteEnabled = false;
            plan.State.OutputMerger.Stencil.Enabled = true;
            plan.State.OutputMerger.Stencil.WriteMask = 0xFFU;
            plan.State.OutputMerger.Stencil.Pass = passOp;
            if (useBlendZeroOne) {
                plan.State.OutputMerger.Blend.Enabled = true;
                plan.State.OutputMerger.Blend.ColorEquation = Sm3dlPicaBlendEquation::Add;
                plan.State.OutputMerger.Blend.AlphaEquation = Sm3dlPicaBlendEquation::Add;
                plan.State.OutputMerger.Blend.SourceColor = Sm3dlPicaBlendFactor::Zero;
                plan.State.OutputMerger.Blend.DestinationColor = Sm3dlPicaBlendFactor::One;
                plan.State.OutputMerger.Blend.SourceAlpha = Sm3dlPicaBlendFactor::Zero;
                plan.State.OutputMerger.Blend.DestinationAlpha = Sm3dlPicaBlendFactor::One;
                plan.State.OutputMerger.LogicOperation = Sm3dlPicaLogicOperation::Copy;
            } else {
                plan.State.OutputMerger.Blend.Enabled = false;
                plan.State.OutputMerger.LogicOperation = Sm3dlPicaLogicOperation::NoOp;
            }
            plan.VertexShader.Uniforms.Floats[25] = {1.0F, 0.0F, 0.0F, tx};
            plan.VertexShader.Uniforms.Floats[26] = {0.0F, 1.0F, 0.0F, 0.0F};
            plan.VertexShader.Uniforms.Floats[27] = {0.0F, 0.0F, 1.0F, 0.0F};
            plan.VertexShader.Uniforms.Floats[90] = {1.0F, 0.0F, 0.0F, camX};
            plan.VertexShader.Uniforms.Floats[91] = {0.0F, 1.0F, 0.0F, 0.0F};
            plan.VertexShader.Uniforms.Floats[92] = {0.0F, 0.0F, 1.0F, 0.0F};
            return plan;
        };

        // 1A: LogicOperation::NoOp with ColorWriteMask == 0xF: matched pair stays coupled
        // and interpolates; half-matched or divergent previous drops both cleanly together.
        for (const bool useBlendZeroOne : {false, true}) {
            // Coupled match: both halves present in prev (tx=10) and cur (tx=30) -> both interpolate to 20.
            {
                Sm3dlPicaVisualFrame f0, f1;
                f0.Sequence = useBlendZeroOne ? 19200U : 19210U;
                f1.Sequence = useBlendZeroOne ? 19201U : 19211U;
                f0.TopTransfer.InputPhysicalAddress = kTopColor;
                f1.TopTransfer.InputPhysicalAddress = kTopColor;
                f0.Draws.push_back(makeSuppressedShadowPass(1U, Sm3dlPicaCullMode::KeepClockwise,
                                                            Sm3dlPicaStencilAction::IncrementWrap,
                                                            useBlendZeroOne, 10.0F, 0.0F));
                f0.Draws.push_back(makeSuppressedShadowPass(2U, Sm3dlPicaCullMode::KeepCounterClockwise,
                                                            Sm3dlPicaStencilAction::DecrementWrap,
                                                            useBlendZeroOne, 10.0F, 0.0F));
                f1.Draws.push_back(makeSuppressedShadowPass(11U, Sm3dlPicaCullMode::KeepClockwise,
                                                            Sm3dlPicaStencilAction::IncrementWrap,
                                                            useBlendZeroOne, 30.0F, 2.0F));
                f1.Draws.push_back(makeSuppressedShadowPass(12U, Sm3dlPicaCullMode::KeepCounterClockwise,
                                                            Sm3dlPicaStencilAction::DecrementWrap,
                                                            useBlendZeroOne, 30.0F, 2.0F));
                Sm3dlPicaVisualTransitionStats stats;
                Sm3dlPicaVisualFrameViewSample sample;
                const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                                sample.Draws.size() == 2U;
                const auto& u0 = sample.Draws[0].VertexUniforms.has_value()
                                     ? sample.Draws[0].VertexUniforms->Floats
                                     : sample.Draws[0].BasePlan->VertexShader.Uniforms.Floats;
                const auto& u1 = sample.Draws[1].VertexUniforms.has_value()
                                     ? sample.Draws[1].VertexUniforms->Floats
                                     : sample.Draws[1].BasePlan->VertexShader.Uniforms.Floats;
                Check(ok && stats.MatchedDraws == 2U &&
                          Near(u0[25][3], 20.0F) && Near(u1[25][3], 20.0F) &&
                          std::memcmp(u0.data(), u1.data(), sizeof(u0)) == 0,
                      useBlendZeroOne
                          ? "Wave 21A: Blend(Zero,One) ColorWriteMask=0xF coupled shadow pair interpolates cleanly"
                          : "Wave 21A: LogicOp::NoOp ColorWriteMask=0xF coupled shadow pair interpolates cleanly");
            }
            // Half-matched: only Front in prev -> BOTH halves drop together (0 matches, identical uniforms at tx=30).
            {
                Sm3dlPicaVisualFrame f0, f1;
                f0.Sequence = useBlendZeroOne ? 19202U : 19212U;
                f1.Sequence = useBlendZeroOne ? 19203U : 19213U;
                f0.TopTransfer.InputPhysicalAddress = kTopColor;
                f1.TopTransfer.InputPhysicalAddress = kTopColor;
                f0.Draws.push_back(makeSuppressedShadowPass(1U, Sm3dlPicaCullMode::KeepClockwise,
                                                            Sm3dlPicaStencilAction::IncrementWrap,
                                                            useBlendZeroOne, 10.0F, 0.0F));
                f1.Draws.push_back(makeSuppressedShadowPass(11U, Sm3dlPicaCullMode::KeepClockwise,
                                                            Sm3dlPicaStencilAction::IncrementWrap,
                                                            useBlendZeroOne, 30.0F, 2.0F));
                f1.Draws.push_back(makeSuppressedShadowPass(12U, Sm3dlPicaCullMode::KeepCounterClockwise,
                                                            Sm3dlPicaStencilAction::DecrementWrap,
                                                            useBlendZeroOne, 30.0F, 2.0F));
                Sm3dlPicaVisualTransitionStats stats;
                Sm3dlPicaVisualFrameViewSample sample;
                const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                                sample.Draws.size() == 2U;
                const auto& u0 = sample.Draws[0].VertexUniforms.has_value()
                                     ? sample.Draws[0].VertexUniforms->Floats
                                     : sample.Draws[0].BasePlan->VertexShader.Uniforms.Floats;
                const auto& u1 = sample.Draws[1].VertexUniforms.has_value()
                                     ? sample.Draws[1].VertexUniforms->Floats
                                     : sample.Draws[1].BasePlan->VertexShader.Uniforms.Floats;
                Check(ok && stats.MatchedDraws == 0U &&
                          Near(u0[25][3], 30.0F) && Near(u1[25][3], 30.0F) &&
                          std::memcmp(u0.data(), u1.data(), sizeof(u0)) == 0,
                      useBlendZeroOne
                          ? "Wave 21A: half-matched Blend(Zero,One) ColorWriteMask=0xF shadow pair drops both halves"
                          : "Wave 21A: half-matched LogicOp::NoOp ColorWriteMask=0xF shadow pair drops both halves");
            }
            // Divergent previous volumes (Front at tx=10, Back at tx=80) -> BOTH halves drop cleanly together.
            {
                Sm3dlPicaVisualFrame f0, f1;
                f0.Sequence = useBlendZeroOne ? 19204U : 19214U;
                f1.Sequence = useBlendZeroOne ? 19205U : 19215U;
                f0.TopTransfer.InputPhysicalAddress = kTopColor;
                f1.TopTransfer.InputPhysicalAddress = kTopColor;
                f0.Draws.push_back(makeSuppressedShadowPass(1U, Sm3dlPicaCullMode::KeepClockwise,
                                                            Sm3dlPicaStencilAction::IncrementWrap,
                                                            useBlendZeroOne, 10.0F, 0.0F));
                f0.Draws.push_back(makeSuppressedShadowPass(2U, Sm3dlPicaCullMode::KeepCounterClockwise,
                                                            Sm3dlPicaStencilAction::DecrementWrap,
                                                            useBlendZeroOne, 80.0F, 0.0F));
                f1.Draws.push_back(makeSuppressedShadowPass(11U, Sm3dlPicaCullMode::KeepClockwise,
                                                            Sm3dlPicaStencilAction::IncrementWrap,
                                                            useBlendZeroOne, 30.0F, 2.0F));
                f1.Draws.push_back(makeSuppressedShadowPass(12U, Sm3dlPicaCullMode::KeepCounterClockwise,
                                                            Sm3dlPicaStencilAction::DecrementWrap,
                                                            useBlendZeroOne, 30.0F, 2.0F));
                Sm3dlPicaVisualTransitionStats stats;
                Sm3dlPicaVisualFrameViewSample sample;
                const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                                sample.Draws.size() == 2U;
                const auto& u0 = sample.Draws[0].VertexUniforms.has_value()
                                     ? sample.Draws[0].VertexUniforms->Floats
                                     : sample.Draws[0].BasePlan->VertexShader.Uniforms.Floats;
                const auto& u1 = sample.Draws[1].VertexUniforms.has_value()
                                     ? sample.Draws[1].VertexUniforms->Floats
                                     : sample.Draws[1].BasePlan->VertexShader.Uniforms.Floats;
                Check(ok && stats.MatchedDraws == 0U &&
                          Near(u0[25][3], 30.0F) && Near(u1[25][3], 30.0F) &&
                          std::memcmp(u0.data(), u1.data(), sizeof(u0)) == 0,
                      useBlendZeroOne
                          ? "Wave 21A: divergent Blend(Zero,One) ColorWriteMask=0xF shadow pair drops both halves"
                          : "Wave 21A: divergent LogicOp::NoOp ColorWriteMask=0xF shadow pair drops both halves");
            }
        }
    }

    // Wave 21A Task 2: Death circle wipe 60 FPS smooth interpolation:
    //  - Rotating-BaseVertex indexed WinWipeRingLT (24v 8x8 + border UV stretch)
    //  - Rotating-BaseVertex indexed WinWipeRingC (6v 128x128 + uniform scale + CLVC alpha fade)
    //  - Rotating-BaseVertex indexed WipeMario (6v 128x256 + uniform scale + CLVC alpha fade)
    //  - Stage 3 Structural must NOT swallow unique same-texture flat wipe draws
    //  - HUD font sheets (32x256, 64x128) remain excluded
    {
        struct WipeIndexedVert {
            float Pos[3];
            float Uv[2];
            uint8_t Color[4];
        };
        auto makeIndexedWipeDraw = [&](uint64_t sub, uint64_t key, uint32_t vertCount,
                                       uint16_t baseIndex, uint32_t dataOffset, uint32_t physBase,
                                       uint32_t texW, uint32_t texH, uint32_t texAddr,
                                       float posScale, float uvScale, uint8_t alphaByte,
                                       float uniformScale, float uniformTx) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, vertCount, flat, 0.0F, 0.0F, 1.0F);
            plan.VertexShader.StateKey = key;
            plan.FragmentShader.StateKey = key + 500U;
            plan.VertexCount = vertCount;
            plan.Indexed = true;
            plan.IndicesAre16Bit = true;
            plan.BaseVertex = -static_cast<int32_t>(baseIndex);
            plan.State.Viewport.WidePlacement = 1U;
            plan.State.Viewport.WideCanvasShift = 0.0F;
            plan.State.VertexInput.Indexed = true;
            plan.State.VertexInput.IndicesAre16Bit = true;
            plan.State.VertexInput.PhysicalBaseAddress = physBase;
            plan.State.VertexInput.IndexPhysicalAddress = physBase + 0x2000U + dataOffset;
            plan.State.VertexInput.VertexOffset = baseIndex;
            plan.State.VertexInput.AttributeCount = 3U;
            plan.State.VertexInput.Loaders[0].PhysicalAddress = physBase + dataOffset;
            plan.State.VertexInput.Loaders[0].DataOffset = dataOffset;
            plan.State.VertexInput.Loaders[0].ByteStride = sizeof(WipeIndexedVert);
            plan.State.VertexInput.Loaders[0].ComponentCount = 3U;

            const uint32_t uniqueVerts = (vertCount == 6U) ? 4U : vertCount;
            Sm3dlPicaVulkanVertexBinding vb;
            vb.Binding = 0U;
            vb.ByteStride = sizeof(WipeIndexedVert);
            vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
            vb.Bytes.resize(static_cast<size_t>(uniqueVerts) * sizeof(WipeIndexedVert));
            for (uint32_t i = 0U; i < uniqueVerts; ++i) {
                WipeIndexedVert v{};
                v.Pos[0] = ((i & 1U) ? 100.0F : -100.0F) * posScale;
                v.Pos[1] = (((i >> 1U) & 1U) ? 100.0F : -100.0F) * posScale + static_cast<float>(i / 4U) * 10.0F;
                v.Pos[2] = 0.0F;
                v.Uv[0] = ((i & 1U) ? 1.0F : 0.0F) * uvScale;
                v.Uv[1] = (((i >> 1U) & 1U) ? 1.0F : 0.0F) * uvScale;
                v.Color[0] = 0U;
                v.Color[1] = 0U;
                v.Color[2] = 0U;
                v.Color[3] = alphaByte;
                std::memcpy(vb.Bytes.data() + static_cast<size_t>(i) * sizeof(WipeIndexedVert), &v, sizeof(v));
            }
            plan.VertexBindings.push_back(std::move(vb));
            plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 0U});
            plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 2U, 12U});
            plan.VertexAttributes.push_back({2U, 0U, Sm3dlPicaVertexFormat::UnsignedByte, 4U, 20U});

            plan.IndexBytes.resize(static_cast<size_t>(vertCount) * sizeof(uint16_t));
            static constexpr uint16_t kQuadOrder[6] = {0U, 1U, 2U, 2U, 1U, 3U};
            for (uint32_t i = 0U; i < vertCount; ++i) {
                const uint16_t local = (vertCount == 6U) ? kQuadOrder[i] : static_cast<uint16_t>(i);
                const uint16_t raw = static_cast<uint16_t>(baseIndex + local);
                std::memcpy(plan.IndexBytes.data() + static_cast<size_t>(i) * sizeof(uint16_t), &raw, sizeof(raw));
            }

            Sm3dlPicaVulkanTextureBinding tex;
            tex.Slot = 0U;
            tex.State.Enabled = true;
            tex.State.Width = texW;
            tex.State.Height = texH;
            tex.State.PhysicalAddress = texAddr;
            plan.Textures.push_back(tex);

            plan.State.FlatRows.Known = true;
            plan.State.FlatRows.Read = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.State.FlatRows.PositionOnly = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
            plan.VertexShader.Uniforms.Floats[4] = {uniformScale, 0.0F, 0.0F, uniformTx};
            plan.VertexShader.Uniforms.Floats[5] = {0.0F, uniformScale, 0.0F, 0.0F};
            return plan;
        };

        // 2A: Rotating-BaseVertex indexed WinWipeRingLT (24v 8x8 + per-vertex pos shrink + UV stretch),
        // with a decoy different-texture 24v 8x8 draw sharing slot 0 in prev so Stage 3 cannot swallow it.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 19220U;
            f1.Sequence = 19221U;
            f0.TopTransfer.InputPhysicalAddress = kTopColor;
            f1.TopTransfer.InputPhysicalAddress = kTopColor;
            // Decoy draw at baseIndex=148, dataOffset=0x200 with a different texture disappears in f1.
            f0.Draws.push_back(makeIndexedWipeDraw(1U, 19301U, 24U, 148U, 0x200U, 0x14000000U,
                                                   8U, 8U, 0x18990000U, 1.0F, 1.0F, 255U, 1.0F, 0.0F));
            // Real WinWipeRingLT rotates from baseIndex=100 -> 148 (colliding with decoy's structural slot!)
            // while shrinking positions 2.0 -> 1.0 and stretching 8x8 border UVs 8.0 -> 4.0.
            f0.Draws.push_back(makeIndexedWipeDraw(2U, 19301U, 24U, 100U, 0x100U, 0x14000000U,
                                                   8U, 8U, 0x18610000U, 2.0F, 8.0F, 255U, 1.0F, 0.0F));
            f1.Draws.push_back(makeIndexedWipeDraw(12U, 19301U, 24U, 148U, 0x200U, 0x14004000U,
                                                   8U, 8U, 0x18610000U, 1.0F, 4.0F, 255U, 1.0F, 0.0F));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 1U;
            WipeIndexedVert mid0{};
            bool hasVerts = false;
            if (ok && sample.Draws[0].HasVertexBindingOverrides && !sample.Draws[0].VertexBindings.empty()) {
                const auto bytes = sample.Draws[0].VertexBindings[0].ResolvedBytes();
                if (bytes.size() >= sizeof(WipeIndexedVert)) {
                    std::memcpy(&mid0, bytes.data(), sizeof(WipeIndexedVert));
                    hasVerts = true;
                }
            }
            Check(ok && stats.PipelineOrdinalMatchedDraws == 0U && stats.StructuralOrdinalMatchedDraws == 1U &&
                      hasVerts && Near(mid0.Pos[0], -150.0F, 1e-2F),
                  "Wave 21A: rotating-BaseVertex indexed WinWipeRingLT (24v 8x8 + UV stretch) interpolates at alpha=0.5");
        }

        // 2B: Rotating-BaseVertex indexed WinWipeRingC (6v 128x128 + uniform scale + CLVC alpha 0->255),
        // with a different-texture 6v 128x128 decoy sharing structural slot in prev.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 19222U;
            f1.Sequence = 19223U;
            f0.TopTransfer.InputPhysicalAddress = kTopColor;
            f1.TopTransfer.InputPhysicalAddress = kTopColor;
            f0.Draws.push_back(makeIndexedWipeDraw(1U, 19302U, 6U, 44U, 0x300U, 0x14000000U,
                                                   128U, 128U, 0x18991000U, 1.0F, 1.0F, 255U, 1.0F, 0.0F));
            f0.Draws.push_back(makeIndexedWipeDraw(2U, 19302U, 6U, 20U, 0x100U, 0x14000000U,
                                                   128U, 128U, 0x18620000U, 1.0F, 1.0F, 0U, 1.0F, 20.0F));
            f1.Draws.push_back(makeIndexedWipeDraw(12U, 19302U, 6U, 44U, 0x300U, 0x14004000U,
                                                   128U, 128U, 0x18620000U, 1.0F, 1.0F, 255U, 2.0F, 140.0F));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 1U;
            const float midScale = sample.Draws[0].VertexUniforms.has_value()
                                       ? sample.Draws[0].VertexUniforms->Floats[4][0]
                                       : sample.Draws[0].BasePlan->VertexShader.Uniforms.Floats[4][0];
            const float midTx = sample.Draws[0].VertexUniforms.has_value()
                                    ? sample.Draws[0].VertexUniforms->Floats[4][3]
                                    : sample.Draws[0].BasePlan->VertexShader.Uniforms.Floats[4][3];
            uint8_t midAlpha = 0U;
            if (ok && sample.Draws[0].HasVertexBindingOverrides && !sample.Draws[0].VertexBindings.empty()) {
                const auto bytes = sample.Draws[0].VertexBindings[0].ResolvedBytes();
                if (bytes.size() >= sizeof(WipeIndexedVert)) {
                    WipeIndexedVert v{};
                    std::memcpy(&v, bytes.data(), sizeof(v));
                    midAlpha = v.Color[3];
                }
            }
            Check(ok && stats.PipelineOrdinalMatchedDraws == 0U && stats.StructuralOrdinalMatchedDraws == 1U &&
                      Near(midScale, 1.5F) && Near(midTx, 80.0F) && midAlpha == 128U,
                  "Wave 21A: rotating-BaseVertex indexed WinWipeRingC (6v 128x128 + CLVC alpha fade) interpolates at alpha=0.5");
        }

        // 2C: Rotating-BaseVertex indexed WipeMario (6v 128x256 + uniform scale + CLVC alpha fade).
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 19224U;
            f1.Sequence = 19225U;
            f0.TopTransfer.InputPhysicalAddress = kTopColor;
            f1.TopTransfer.InputPhysicalAddress = kTopColor;
            f0.Draws.push_back(makeIndexedWipeDraw(1U, 19303U, 6U, 32U, 0x100U, 0x14000000U,
                                                   128U, 256U, 0x18630000U, 1.0F, 1.0F, 0U, 1.0F, 20.0F));
            f1.Draws.push_back(makeIndexedWipeDraw(11U, 19303U, 6U, 64U, 0x380U, 0x14004000U,
                                                   128U, 256U, 0x18630000U, 1.0F, 1.0F, 255U, 2.0F, 140.0F));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 1U;
            const float midScale = sample.Draws[0].VertexUniforms.has_value()
                                       ? sample.Draws[0].VertexUniforms->Floats[4][0]
                                       : sample.Draws[0].BasePlan->VertexShader.Uniforms.Floats[4][0];
            const float midTx = sample.Draws[0].VertexUniforms.has_value()
                                    ? sample.Draws[0].VertexUniforms->Floats[4][3]
                                    : sample.Draws[0].BasePlan->VertexShader.Uniforms.Floats[4][3];
            uint8_t midAlpha = 0U;
            if (ok && sample.Draws[0].HasVertexBindingOverrides && !sample.Draws[0].VertexBindings.empty()) {
                const auto bytes = sample.Draws[0].VertexBindings[0].ResolvedBytes();
                if (bytes.size() >= sizeof(WipeIndexedVert)) {
                    WipeIndexedVert v{};
                    std::memcpy(&v, bytes.data(), sizeof(v));
                    midAlpha = v.Color[3];
                }
            }
            Check(ok && stats.PipelineOrdinalMatchedDraws == 0U && stats.StructuralOrdinalMatchedDraws == 1U &&
                      Near(midScale, 1.5F) && Near(midTx, 80.0F) && midAlpha == 128U,
                  "Wave 21A: rotating-BaseVertex indexed WipeMario (6v 128x256 + CLVC alpha fade) interpolates at alpha=0.5");
        }

        // 2C-Wave22: Rotating-BaseVertex indexed WipeLuigi (6v 256x256 + uniform scale + CLVC alpha fade)
        // plus solid8x8Uv with non-null TemporalProgram (UV location non-continuous).
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 19228U;
            f1.Sequence = 19229U;
            f0.TopTransfer.InputPhysicalAddress = kTopColor;
            f1.TopTransfer.InputPhysicalAddress = kTopColor;
            f0.Draws.push_back(makeIndexedWipeDraw(1U, 19308U, 6U, 32U, 0x100U, 0x14000000U,
                                                   256U, 256U, 0x18638000U, 1.0F, 1.0F, 0U, 1.0F, 20.0F));
            f1.Draws.push_back(makeIndexedWipeDraw(11U, 19308U, 6U, 64U, 0x380U, 0x14004000U,
                                                   256U, 256U, 0x18638000U, 1.0F, 1.0F, 255U, 2.0F, 140.0F));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 1U;
            const float midScale = sample.Draws[0].VertexUniforms.has_value()
                                       ? sample.Draws[0].VertexUniforms->Floats[4][0]
                                       : sample.Draws[0].BasePlan->VertexShader.Uniforms.Floats[4][0];
            const float midTx = sample.Draws[0].VertexUniforms.has_value()
                                    ? sample.Draws[0].VertexUniforms->Floats[4][3]
                                    : sample.Draws[0].BasePlan->VertexShader.Uniforms.Floats[4][3];
            uint8_t midAlpha = 0U;
            if (ok && sample.Draws[0].HasVertexBindingOverrides && !sample.Draws[0].VertexBindings.empty()) {
                const auto bytes = sample.Draws[0].VertexBindings[0].ResolvedBytes();
                if (bytes.size() >= sizeof(WipeIndexedVert)) {
                    WipeIndexedVert v{};
                    std::memcpy(&v, bytes.data(), sizeof(v));
                    midAlpha = v.Color[3];
                }
            }
            Check(ok && stats.PipelineOrdinalMatchedDraws == 0U && stats.StructuralOrdinalMatchedDraws == 1U &&
                      Near(midScale, 1.5F) && Near(midTx, 80.0F) && midAlpha == 128U,
                  "Wave 22: rotating-BaseVertex indexed WipeLuigi (6v 256x256 + CLVC alpha fade) interpolates at alpha=0.5");

            // Multi-texture 256x256 (Texture 0 + Texture 1 enabled) must NOT be treated as a single-tex WipeLuigi mask.
            Sm3dlPicaVisualFrame mt0, mt1;
            mt0.Sequence = 19230U;
            mt1.Sequence = 19231U;
            mt0.TopTransfer.InputPhysicalAddress = kTopColor;
            mt1.TopTransfer.InputPhysicalAddress = kTopColor;
            auto addTex1 = [](Sm3dlPicaVulkanDrawPlan plan) {
                Sm3dlPicaVulkanTextureBinding tex1;
                tex1.Slot = 1U;
                tex1.State.Enabled = true;
                tex1.State.Width = 256U;
                tex1.State.Height = 256U;
                tex1.State.PhysicalAddress = 0x18639000U;
                plan.Textures.push_back(tex1);
                return plan;
            };
            mt0.Draws.push_back(addTex1(makeIndexedWipeDraw(1U, 19309U, 6U, 32U, 0x100U, 0x14000000U,
                                                            256U, 256U, 0x18638000U, 1.0F, 1.0F, 255U, 1.0F, 20.0F)));
            mt1.Draws.push_back(addTex1(makeIndexedWipeDraw(11U, 19309U, 6U, 64U, 0x380U, 0x14004000U,
                                                            256U, 256U, 0x18638000U, 1.0F, 1.0F, 255U, 2.0F, 140.0F)));
            Sm3dlPicaVisualTransitionStats mtStats;
            Sm3dlPicaVisualFrameViewSample mtSample;
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(mt0, mt1, 0.5F, mtStats, mtSample) &&
                      mtSample.Draws.size() == 1U &&
                      !mtSample.Draws[0].VertexUniforms.has_value(),
                  "Wave 22: multi-texture 256x256 draw stays excluded from single-texture WipeLuigi relaxation");

            // Latent solid8x8Uv bug fix: WinWipeRingLT (24v 8x8 + per-vertex UV stretch) with a non-null
            // TemporalProgram where UV input Location 1 is non-continuous must still interpolate Location 0!
            auto temporalProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            temporalProg->Hooks.TextureCoordinates[0].Operation =
                Fast::Renderer3ds::PicaVertexTextureCoordinateOperation::CmbAffine;
            temporalProg->Hooks.TextureCoordinates[0].SourceCount = 1U;
            temporalProg->Hooks.TextureCoordinates[0].Sources[0].InputRegister = 1U;
            Check(!Fast::Renderer3ds::IsPicaVertexInputContinuousForPresentation(temporalProg->Hooks, 1U),
                  "Wave 22: TemporalProgram marks UV attribute Location 1 non-continuous");
            Sm3dlPicaVisualFrame lt0, lt1;
            lt0.Sequence = 19232U;
            lt1.Sequence = 19233U;
            lt0.TopTransfer.InputPhysicalAddress = kTopColor;
            lt1.TopTransfer.InputPhysicalAddress = kTopColor;
            auto d0 = makeIndexedWipeDraw(2U, 19310U, 24U, 100U, 0x100U, 0x14000000U,
                                          8U, 8U, 0x18610000U, 2.0F, 8.0F, 255U, 1.0F, 0.0F);
            auto d1 = makeIndexedWipeDraw(12U, 19310U, 24U, 148U, 0x200U, 0x14004000U,
                                          8U, 8U, 0x18610000U, 1.0F, 4.0F, 255U, 1.0F, 0.0F);
            d0.VertexShader.TemporalProgram = temporalProg;
            d1.VertexShader.TemporalProgram = temporalProg;
            lt0.Draws.push_back(std::move(d0));
            lt1.Draws.push_back(std::move(d1));
            Sm3dlPicaVisualTransitionStats ltStats;
            Sm3dlPicaVisualFrameViewSample ltSample;
            const bool ltOk = AnalyzeAndSampleSm3dlPicaVisualFrameView(lt0, lt1, 0.5F, ltStats, ltSample) &&
                              ltSample.Draws.size() == 1U;
            WipeIndexedVert ltMid{};
            bool ltHasVerts = false;
            if (ltOk && ltSample.Draws[0].HasVertexBindingOverrides && !ltSample.Draws[0].VertexBindings.empty()) {
                const auto bytes = ltSample.Draws[0].VertexBindings[0].ResolvedBytes();
                if (bytes.size() >= sizeof(WipeIndexedVert)) {
                    std::memcpy(&ltMid, bytes.data(), sizeof(ltMid));
                    ltHasVerts = true;
                }
            }
            Check(ltOk && ltHasVerts && Near(ltMid.Pos[0], -150.0F, 1e-2F),
                  "Wave 22: solid8x8Uv with non-null TemporalProgram interpolates WinWipeRingLT position at alpha=0.5");
        }

        // 2D: HUD font sheets (32x256 PictureFont20 and 64x128 MessageFont) stay excluded even
        // with rotating BaseVertex and centered uniform scaling.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 19226U;
            f1.Sequence = 19227U;
            f0.TopTransfer.InputPhysicalAddress = kTopColor;
            f1.TopTransfer.InputPhysicalAddress = kTopColor;
            // 32x256 PictureFont20 (6v): always excluded from dynamic flat promotion.
            f0.Draws.push_back(makeIndexedWipeDraw(1U, 19304U, 6U, 12U, 0x100U, 0x14000000U,
                                                   32U, 256U, 0x18640000U, 1.0F, 1.0F, 255U, 1.0F, 20.0F));
            f1.Draws.push_back(makeIndexedWipeDraw(11U, 19304U, 6U, 24U, 0x300U, 0x14004000U,
                                                   32U, 256U, 0x18640000U, 1.0F, 1.0F, 255U, 2.0F, 140.0F));
            // 64x128 MessageFont (12v): excluded from dynamic flat wipe/UI promotion.
            f0.Draws.push_back(makeIndexedWipeDraw(2U, 19305U, 12U, 12U, 0x200U, 0x14000000U,
                                                   64U, 128U, 0x18650000U, 1.0F, 1.0F, 255U, 1.0F, 20.0F));
            f1.Draws.push_back(makeIndexedWipeDraw(12U, 19305U, 12U, 36U, 0x400U, 0x14004000U,
                                                   64U, 128U, 0x18650000U, 1.0F, 1.0F, 255U, 2.0F, 140.0F));
            // 64x128 MessageFont (6v, wide 120px jump): does not receive 260-unit wipe relaxation.
            f0.Draws.push_back(makeIndexedWipeDraw(3U, 19306U, 6U, 12U, 0x280U, 0x14000000U,
                                                   64U, 128U, 0x18660000U, 1.0F, 1.0F, 255U, 1.0F, 20.0F));
            f1.Draws.push_back(makeIndexedWipeDraw(13U, 19306U, 6U, 36U, 0x480U, 0x14004000U,
                                                   64U, 128U, 0x18660000U, 1.0F, 1.0F, 255U, 2.0F, 140.0F));
            Sm3dlPicaVisualTransitionStats stats;
            Sm3dlPicaVisualFrameViewSample sample;
            const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, sample) &&
                            sample.Draws.size() == 3U;
            const auto txAt = [&](size_t idx) {
                return sample.Draws[idx].VertexUniforms.has_value()
                           ? sample.Draws[idx].VertexUniforms->Floats[4][3]
                           : sample.Draws[idx].BasePlan->VertexShader.Uniforms.Floats[4][3];
            };
            Check(ok && Near(txAt(0U), 140.0F) && Near(txAt(1U), 140.0F) && Near(txAt(2U), 140.0F),
                  "Wave 21A: 32x256 and 64x128 HUD font sheets remain excluded from wipe interpolation");
        }
    }

    // Wave 22-GlassLightTree Fix 1A: FragmentControl must always be copied on
    // odd-frame samples even when ProgramRevision == kSm3dlPicaProgramUnusedRevision
    // (all prewarmed specialized shaders), and Sm3dlPicaFragmentUniformState's
    // uninitialized constructor must zero-initialize FragmentControl.
    {
        const Sm3dlPicaFragmentUniformState uninitFrag(Sm3dlPicaUninitializedTag{});
        const std::array<uint32_t, 4> kZeroControl{0U, 0U, 0U, 0U};
        Check(uninitFrag.FragmentControl == kZeroControl,
              "Wave 22-1A: Sm3dlPicaFragmentUniformState(UninitializedTag) zero-initializes FragmentControl");

        const std::array<uint32_t, 4> kExpectedControl{
            0x00000102U, 0x00000000U, 0x00000405U, 0x00000607U};
        auto makeSpecializedGlassDraw = [&](uint64_t sub, float tevAlpha, float camX) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(sub, 19401U, model, 10.0F, camX, 1.0F);
            plan.Composition.Layer = Sm3dlPicaCompositionLayer::TransparentWorld;
            plan.State.OutputMerger.Depth.TestEnabled = true;
            plan.State.OutputMerger.Depth.WriteEnabled = false;
            plan.State.OutputMerger.Blend.Enabled = true;
            plan.FragmentShader.Uniforms.ProgramRevision = kSm3dlPicaProgramUnusedRevision;
            plan.FragmentShader.Uniforms.FragmentControl = kExpectedControl;
            plan.FragmentShader.Uniforms.TevConstants[0] = {0.5F, 0.5F, 0.5F, tevAlpha};
            return plan;
        };

        Sm3dlPicaVisualFrame f0, f1;
        f0.Sequence = 19400U;
        f1.Sequence = 19401U;
        f0.TopTransfer.InputPhysicalAddress = kTopColor;
        f1.TopTransfer.InputPhysicalAddress = kTopColor;
        f0.Draws.push_back(makeSpecializedGlassDraw(1U, 0.25F, 0.0F));
        f1.Draws.push_back(makeSpecializedGlassDraw(2U, 0.75F, 2.0F));

        // Pre-poison reused sample.Draws[0].FragmentUniforms->FragmentControl with 0xFFFFFFFFU
        // (simulating stale alpha-test bits from a prior draw slot reuse on alpha == 0.5F).
        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample poisonedSample;
        poisonedSample.Draws.resize(1U);
        poisonedSample.Draws[0].FragmentUniforms.emplace();
        poisonedSample.Draws[0].FragmentUniforms->FragmentControl = {
            0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU};
        const bool okPoisoned =
            AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, poisonedSample) &&
            poisonedSample.Draws.size() == 1U &&
            poisonedSample.Draws[0].FragmentUniforms.has_value();
        Check(okPoisoned &&
                  poisonedSample.Draws[0].FragmentUniforms->ProgramRevision ==
                      kSm3dlPicaProgramUnusedRevision &&
                  poisonedSample.Draws[0].FragmentUniforms->FragmentControl == kExpectedControl &&
                  Near(poisonedSample.Draws[0].FragmentUniforms->TevConstants[0][3], 0.5F),
              "Wave 22-1A: reused pre-poisoned FragmentControl overwritten verbatim for kSm3dlPicaProgramUnusedRevision");

        // Fresh empty sample must also populate FragmentControl verbatim.
        Sm3dlPicaVisualFrameViewSample freshSample;
        const bool okFresh =
            AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, stats, freshSample) &&
            freshSample.Draws.size() == 1U &&
            freshSample.Draws[0].FragmentUniforms.has_value();
        Check(okFresh &&
                  freshSample.Draws[0].FragmentUniforms->ProgramRevision ==
                      kSm3dlPicaProgramUnusedRevision &&
                  freshSample.Draws[0].FragmentUniforms->FragmentControl == kExpectedControl,
              "Wave 22-1A: fresh sample populates FragmentControl verbatim for kSm3dlPicaProgramUnusedRevision");
    }

    // Wave 22-GlassLightTree Fix 1B: Elongated (20:1) untextured translucent light-shaft
    // quad jumping >95 units across the screen (1 -> 1 StrictUnique) must register a
    // measurable move and be marked as a jump (camera-only, NOT interpolated halfway).
    {
        auto f1Inst = [](uint32_t op, uint32_t dst, uint32_t addr, uint32_t src1, uint32_t src2, uint32_t desc) {
            return (op << 26U) | (dst << 21U) | (addr << 19U) | (src1 << 12U) | (src2 << 7U) | desc;
        };
        auto swiz = [](uint32_t mask) { return (mask & 0xFU) | (0x1BU << 4U) | (0x1BU << 13U) | (0x1BU << 22U); };
        auto shaftWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            f1Inst(0x01U, 16U, 0U, 32U + 25U, 0U, 1U),    // dp4 r0.x, c25, v0
            f1Inst(0x01U, 16U, 0U, 32U + 26U, 0U, 2U),    // dp4 r0.y, c26, v0
            f1Inst(0x01U, 16U, 0U, 32U + 27U, 0U, 3U),    // dp4 r0.z, c27, v0
            f1Inst(0x01U, 17U, 0U, 32U + 0x5AU, 16U, 1U), // dp4 r1.x, c90, r0
            f1Inst(0x01U, 17U, 0U, 32U + 0x5BU, 16U, 2U), // dp4 r1.y, c91, r0
            f1Inst(0x01U, 17U, 0U, 32U + 0x5CU, 16U, 3U), // dp4 r1.z, c92, r0
            f1Inst(0x01U, 0U, 0U, 32U + 0x56U, 17U, 1U),  // dp4 o0.x, c86, r1
            f1Inst(0x01U, 0U, 0U, 32U + 0x57U, 17U, 2U),  // dp4 o0.y, c87, r1
            f1Inst(0x01U, 0U, 0U, 32U + 0x58U, 17U, 3U),  // dp4 o0.z, c88, r1
            f1Inst(0x01U, 0U, 0U, 32U + 0x59U, 17U, 4U),  // dp4 o0.w, c89, r1
            0x22U << 26U,
        });
        auto shaftSwiz = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            swiz(0xFU), swiz(0x8U), swiz(0x4U), swiz(0x2U), swiz(0x1U),
        });
        auto shaftProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        shaftProg->UsesWorldProjectionRows = true;
        shaftProg->UsesViewRows = true;
        shaftProg->ProgramWords = shaftWords;
        shaftProg->SwizzleWords = shaftSwiz;

        const auto makeLightShaft = [&](uint64_t sub, float posX, float camX) {
            Sm3dlPicaVulkanDrawPlan plan;
            plan.SubmissionId = sub;
            plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            plan.Composition.Layer = Sm3dlPicaCompositionLayer::TransparentWorld;
            plan.VertexShader.StateKey = 0x221B0001ULL;
            plan.FragmentShader.StateKey = 0x221B0002ULL;
            plan.VertexShader.TemporalProgram = shaftProg;
            plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            plan.State.Framebuffer.Width = 240U;
            plan.State.Framebuffer.Height = 400U;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = 200.0F;
            plan.State.Viewport.DepthRange = 1.0F;
            plan.State.OutputMerger.Depth.TestEnabled = true;
            plan.State.OutputMerger.Depth.WriteEnabled = false;
            plan.State.OutputMerger.Blend.Enabled = true;
            plan.State.VertexInput.AttributeCount = 4U;
            plan.State.VertexInput.PhysicalBaseAddress = 0x20200000U;
            plan.VertexCount = 6U;
            // Untextured vertex-color beam: no enabled textures.
            auto& u = plan.VertexShader.Uniforms.Floats;
            // 20:1 elongated light shaft scale (axis ratio squared = 400 > old 16 limit).
            u[25] = {1.0F, 0.0F, 0.0F, posX};
            u[26] = {0.0F, 20.0F, 0.0F, 50.0F};
            u[27] = {0.0F, 0.0F, 1.0F, 0.0F};
            u[0x56] = {1.0F, 0.0F, 0.0F, 0.0F};
            u[0x57] = {0.0F, 1.0F, 0.0F, 0.0F};
            u[0x58] = {0.0F, 0.0F, -1.0F, -2.0F};
            u[0x59] = {0.0F, 0.0F, -1.0F, 0.0F};
            u[0x5A] = {1.0F, 0.0F, 0.0F, camX};
            u[0x5B] = {0.0F, 1.0F, 0.0F, 0.0F};
            u[0x5C] = {0.0F, 0.0F, 1.0F, -400.0F};
            return plan;
        };

        Sm3dlPicaVisualFrame f0, f1Frame, f2;
        f0.Sequence = 19410U;
        f1Frame.Sequence = 19411U;
        f2.Sequence = 19412U;
        f0.TopTransfer.InputPhysicalAddress = kTopColor;
        f1Frame.TopTransfer.InputPhysicalAddress = kTopColor;
        f2.TopTransfer.InputPhysicalAddress = kTopColor;
        f0.Draws.push_back(makeLightShaft(1U, 10.0F, 0.0F));
        f1Frame.Draws.push_back(makeLightShaft(11U, 11.0F, 2.0F));
        // Jump +140 units across the room on f2 (1 -> 1 StrictUnique untextured elongated quad).
        f2.Draws.push_back(makeLightShaft(21U, 151.0F, 4.0F));

        float jumpCost = 0.0F;
        float jumpDist = 0.0F;
        Check(MeasureSm3dlPicaVisualPairMoveForTest(f1Frame, f2, 0U, 0U, &jumpCost, &jumpDist) &&
                  jumpDist > 135.0F && jumpDist < 145.0F,
              "Wave 22-1B: 20:1 elongated light shaft produces move.Known=true with ~140u distance");

        Sm3dlPicaVisualTransitionStats warmStats, jumpStats;
        Sm3dlPicaVisualFrameViewSample warmSample, jumpSample;
        Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1Frame, 0.5F, warmStats, warmSample),
              "Wave 22-1B: elongated untextured light-shaft warmup transition prepares");
        Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f1Frame, f2, 0.5F, jumpStats, jumpSample) &&
                  jumpSample.Draws.size() == 1U &&
                  jumpStats.StrictUniqueMatchedDraws == 1U,
              "Wave 22-1B: elongated untextured light-shaft jump transition prepares as 1->1 StrictUnique");
        const auto& sampledFloats =
            jumpSample.Draws[0].VertexUniforms.has_value()
                ? jumpSample.Draws[0].VertexUniforms->Floats
                : jumpSample.Draws[0].BasePlan->VertexShader.Uniforms.Floats;
        Check(Near(sampledFloats[25][3], 151.0F, 0.5F) &&
                  Near(sampledFloats[0x5A][3], 3.0F, 0.1F),
              "Wave 22-1B: >95u jump on 20:1 untextured light shaft snaps object to target (camera-only, no midpoint ghost)");
    }

    // Wave 23: 60fps per-particle world-space interpolation for SPBD c32..c95
    // particle batches + BlinkHistory exclusion + dynamic State.Scissor interpolation.
    {
        SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
        SetSm3dlPicaVisualWeakPairPolicy(1);
        SetSm3dlPicaVisualCarryCameraRowsOverride(0);
        SetSm3dlPicaVisualCarryParticlesOverride(1);
        SetSm3dlPicaVisualRigidMatrixBlendOverride(1);

        constexpr uint32_t kTopColor = 0x18650000U;
        using Rows3 = std::array<std::array<float, 4>, 3>;
        using Proj4 = std::array<std::array<float, 4>, 4>;
        const auto f1Addr = [](uint32_t op, uint32_t dst, uint32_t idx, uint32_t src1, uint32_t src2,
                               uint32_t desc) -> uint32_t {
            return (op << 26U) | ((dst & 0x1FU) << 21U) | ((idx & 0x3U) << 19U) |
                   ((src1 & 0x7FU) << 12U) | ((src2 & 0x1FU) << 7U) | (desc & 0x7FU);
        };
        const auto swizDesc = [](uint32_t mask) -> uint32_t {
            return (mask & 0xFU) | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
        };
        const auto swizDescWzyxSrc2 = [](uint32_t mask) -> uint32_t {
            return (mask & 0xFU) | (0x1BU << 5U) | (0xE4U << 14U) | (0x1BU << 23U);
        };
        const auto writeRows3 = [](std::array<std::array<float, 4>, 96>& f, size_t base, const Rows3& rows) {
            for (size_t r = 0U; r < 3U; ++r) f[base + r] = rows[r];
        };
        const auto readRows3 = [](const std::array<std::array<float, 4>, 96>& f, size_t base) -> Rows3 {
            return {f[base], f[base + 1U], f[base + 2U]};
        };
        const auto mulAffine = [](const Rows3& a, const Rows3& b) -> Rows3 {
            Rows3 out{};
            for (size_t r = 0U; r < 3U; ++r) {
                for (size_t c = 0U; c < 4U; ++c) {
                    float val = (c == 3U) ? a[r][3] : 0.0F;
                    for (size_t k = 0U; k < 3U; ++k) val += a[r][k] * b[k][c];
                    out[r][c] = val;
                }
            }
            return out;
        };
        const auto invertRigid = [](const Rows3& m) -> Rows3 {
            Rows3 inv{};
            for (size_t r = 0U; r < 3U; ++r)
                for (size_t c = 0U; c < 3U; ++c) inv[r][c] = m[c][r];
            for (size_t r = 0U; r < 3U; ++r) {
                inv[r][3] = -(inv[r][0] * m[0][3] + inv[r][1] * m[1][3] + inv[r][2] * m[2][3]);
            }
            return inv;
        };
        const auto rowsNear = [](const Rows3& a, const Rows3& b, float tol = 2.0e-2F) -> bool {
            for (size_t r = 0U; r < 3U; ++r)
                for (size_t c = 0U; c < 4U; ++c)
                    if (std::abs(a[r][c] - b[r][c]) > tol) return false;
            return true;
        };
        const auto makeYawView = [](float yawDeg, float tx, float ty, float tz) -> Rows3 {
            const float rad = yawDeg * 3.14159265358979323846F / 180.0F;
            const float c = std::cos(rad);
            const float s = std::sin(rad);
            return {{{c, 0.0F, -s, tx}, {0.0F, 1.0F, 0.0F, ty}, {s, 0.0F, c, tz}}};
        };
        const auto makeRotZScalePos = [](float deg, float scale, float tx, float ty, float tz) -> Rows3 {
            const float rad = deg * 3.14159265358979323846F / 180.0F;
            const float c = std::cos(rad) * scale;
            const float s = std::sin(rad) * scale;
            return {{{c, -s, 0.0F, tx}, {s, c, 0.0F, ty}, {0.0F, 0.0F, scale, tz}}};
        };
        const Proj4 sceneProj{{{0.0F, 2.4142136F, 0.0F, 0.0F},
                               {-1.4485281F, 0.0F, 0.0F, 0.0F},
                               {0.0F, 0.0F, -1.001001F, -10.01001F},
                               {0.0F, 0.0F, -1.0F, 0.0F}}};
        const auto permuteWzyx = [](const Proj4& p) -> Proj4 {
            Proj4 out{};
            for (size_t r = 0U; r < 4U; ++r) out[r] = {p[r][3], p[r][2], p[r][1], p[r][0]};
            return out;
        };

        auto rowDonorWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            f1Addr(0x01U, 16U, 0U, 32U + 0x5AU, 0U, 1U),
            f1Addr(0x01U, 16U, 0U, 32U + 0x5BU, 0U, 2U),
            f1Addr(0x01U, 16U, 0U, 32U + 0x5CU, 0U, 3U),
            f1Addr(0x01U, 0U, 0U, 32U + 0x56U, 16U, 1U),
            f1Addr(0x01U, 0U, 0U, 32U + 0x57U, 16U, 2U),
            f1Addr(0x01U, 0U, 0U, 32U + 0x58U, 16U, 3U),
            f1Addr(0x01U, 0U, 0U, 32U + 0x59U, 16U, 4U),
            0x22U << 26U,
        });
        auto rowDonorSwiz = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            swizDesc(0xFU), swizDesc(0x8U), swizDesc(0x4U), swizDesc(0x2U), swizDesc(0x1U),
        });
        auto rowDonorProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        rowDonorProg->UsesWorldProjectionRows = true;
        rowDonorProg->ProgramWords = rowDonorWords;
        rowDonorProg->SwizzleWords = rowDonorSwiz;

        auto spbdWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            f1Addr(0x12U, 0U, 0U, 0U, 0U, 1U),          // mova a0.x, v0.x
            f1Addr(0x01U, 16U, 1U, 32U + 32U, 1U, 1U),  // r0.x = dot(c32[a0.x], v1)
            f1Addr(0x01U, 16U, 1U, 32U + 33U, 1U, 2U),  // r0.y = dot(c33[a0.x], v1)
            f1Addr(0x01U, 16U, 1U, 32U + 34U, 1U, 3U),  // r0.z = dot(c34[a0.x], v1)
            f1Addr(0x13U, 16U, 0U, 32U + 4U, 0U, 4U),   // r0.w = c4.w
            f1Addr(0x01U, 0U, 0U, 32U + 0U, 16U, 5U),   // o0.x = dot(c0, r0.wzyx)
            f1Addr(0x01U, 0U, 0U, 32U + 1U, 16U, 6U),   // o0.y = dot(c1, r0.wzyx)
            f1Addr(0x01U, 0U, 0U, 32U + 2U, 16U, 7U),   // o0.z = dot(c2, r0.wzyx)
            f1Addr(0x01U, 0U, 0U, 32U + 3U, 16U, 8U),   // o0.w = dot(c3, r0.wzyx)
            f1Addr(0x13U, 1U, 1U, 32U + 36U, 0U, 0U),   // o1 = c36[a0.x] (extra row, mask 0x17)
            0x22U << 26U,
        });
        auto spbdSwiz = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            swizDesc(0xFU), swizDesc(0x8U), swizDesc(0x4U), swizDesc(0x2U), swizDesc(0x1U),
            swizDescWzyxSrc2(0x8U), swizDescWzyxSrc2(0x4U), swizDescWzyxSrc2(0x2U), swizDescWzyxSrc2(0x1U),
        });
        auto spbdProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        spbdProg->UsesWorldProjectionRows = false;
        spbdProg->UsesAddressRegister = true;
        spbdProg->ProgramWords = spbdWords;
        spbdProg->SwizzleWords = spbdSwiz;
        spbdProg->OutputSemantics[0] = {0U, 0U};
        spbdProg->OutputSemantics[1] = {0U, 1U};
        spbdProg->OutputSemantics[2] = {0U, 2U};
        spbdProg->OutputSemantics[3] = {0U, 3U};

        const auto makeDonor = [&](uint64_t subId, uint32_t idx, const Rows3& viewRows) {
            Sm3dlPicaVulkanDrawPlan plan;
            plan.SubmissionId = subId;
            plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
            plan.Composition.TemporalIdentity = {700U + idx, 0x7000U + idx, 0x7100U, 1U, 1U};
            plan.VertexShader.StateKey = 0x230D0001ULL;
            plan.FragmentShader.StateKey = 0x230D0002ULL;
            plan.VertexShader.TemporalProgram = rowDonorProg;
            plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            plan.State.Framebuffer.Width = 240U;
            plan.State.Framebuffer.Height = 400U;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = 200.0F;
            plan.State.Viewport.DepthRange = 1.0F;
            plan.VertexCount = 24U + idx;
            auto& f = plan.VertexShader.Uniforms.Floats;
            for (size_t r = 0U; r < 4U; ++r) f[0x56U + r] = sceneProj[r];
            writeRows3(f, 0x5AU, viewRows);
            return plan;
        };

        const auto makeSpbdBatch = [&](uint64_t subId, uint32_t texAddr, const std::vector<Rows3>& vmMats) {
            Sm3dlPicaVulkanDrawPlan plan;
            plan.SubmissionId = subId;
            plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
            plan.VertexShader.StateKey = 0x4F04573823000001ULL;
            plan.FragmentShader.StateKey = 0x4F04573823000002ULL;
            plan.VertexShader.TemporalProgram = spbdProg;
            plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            plan.State.Framebuffer.Width = 240U;
            plan.State.Framebuffer.Height = 400U;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = 200.0F;
            plan.State.Viewport.DepthRange = 1.0F;
            plan.State.Textures[0].Enabled = true;
            plan.State.Textures[0].PhysicalAddress = texAddr;
            plan.State.Textures[0].Width = 64U;
            plan.State.Textures[0].Height = 64U;

            struct PVert {
                float a0Idx;
                float pos[3];
            };
            const size_t count = vmMats.size();
            Sm3dlPicaVulkanVertexBinding vb;
            vb.Binding = 0U;
            vb.ByteStride = sizeof(PVert);
            vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
            vb.Bytes.resize(count * 6U * sizeof(PVert));
            for (size_t p = 0U; p < count; ++p) {
                for (size_t q = 0U; q < 6U; ++q) {
                    PVert v{};
                    v.a0Idx = static_cast<float>(p * 5U);
                    v.pos[0] = (q % 2U == 0U) ? -0.5F : 0.5F;
                    v.pos[1] = (q % 3U == 0U) ? -0.5F : 0.5F;
                    v.pos[2] = 0.0F;
                    std::memcpy(vb.Bytes.data() + (p * 6U + q) * sizeof(PVert), &v, sizeof(PVert));
                }
            }
            plan.VertexBindings.push_back(std::move(vb));
            plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 1U, 0U});
            plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 4U});
            plan.VertexCount = static_cast<uint32_t>(count * 6U);

            auto& f = plan.VertexShader.Uniforms.Floats;
            const Proj4 projPerm = permuteWzyx(sceneProj);
            for (size_t r = 0U; r < 4U; ++r) f[r] = projPerm[r];
            f[4] = {0.0F, 0.0F, 0.0F, 1.0F};
            for (size_t p = 0U; p < count; ++p) {
                writeRows3(f, 32U + p * 5U, vmMats[p]);
                f[32U + p * 5U + 4U] = {0.25F, 0.5F, 0.75F, 1.0F};
            }
            return plan;
        };

        // Test 1: Stationary camera + matched SPBD FireBar rotating 6 fireballs (c32..c95).
        {
            const Rows3 staticView = makeYawView(0.0F, 0.0F, -100.0F, -900.0F);
            std::vector<Rows3> prevVm, curVm, expectMidVm;
            constexpr float kAnglePrev = 0.0F;
            constexpr float kAngleCur = 8.0F;
            for (size_t k = 0U; k < 6U; ++k) {
                const float r = 60.0F * static_cast<float>(k + 1U);
                const float radPrev = kAnglePrev * 3.14159265358979323846F / 180.0F;
                const float radCur = kAngleCur * 3.14159265358979323846F / 180.0F;
                const float xPrev = r * std::cos(radPrev);
                const float yPrev = r * std::sin(radPrev);
                const float xCur = r * std::cos(radCur);
                const float yCur = r * std::sin(radCur);
                const Rows3 wPrev = makeRotZScalePos(10.0F * static_cast<float>(k), 32.0F, xPrev, yPrev, 0.0F);
                const Rows3 wCur = makeRotZScalePos(10.0F * static_cast<float>(k) + 20.0F, 32.0F, xCur, yCur, 0.0F);
                const Rows3 wMid = makeRotZScalePos(10.0F * static_cast<float>(k) + 10.0F, 32.0F,
                                                    0.5F * (xPrev + xCur), 0.5F * (yPrev + yCur), 0.0F);
                prevVm.push_back(mulAffine(staticView, wPrev));
                curVm.push_back(mulAffine(staticView, wCur));
                expectMidVm.push_back(mulAffine(staticView, wMid));
            }
            // Also include a stationary matched batch (W_prev == W_cur) on the same stationary camera
            // to verify it skips unnecessary VertexUniforms allocation.
            const std::vector<Rows3> staticFlameVm = {
                mulAffine(staticView, makeRotZScalePos(0.0F, 24.0F, -200.0F, 40.0F, 0.0F)),
            };

            Sm3dlPicaVisualFrame prev, cur;
            prev.Sequence = 23001U;
            cur.Sequence = 23002U;
            prev.TopTransfer.InputPhysicalAddress = kTopColor;
            cur.TopTransfer.InputPhysicalAddress = kTopColor;
            for (uint32_t i = 0U; i < 3U; ++i) {
                prev.Draws.push_back(makeDonor(10U + i, i, staticView));
                cur.Draws.push_back(makeDonor(20U + i, i, staticView));
            }
            prev.Draws.push_back(makeSpbdBatch(100U, 0x24001000U, prevVm));
            cur.Draws.push_back(makeSpbdBatch(100U, 0x24001000U, curVm));
            prev.Draws.push_back(makeSpbdBatch(101U, 0x24002000U, staticFlameVm));
            cur.Draws.push_back(makeSpbdBatch(101U, 0x24002000U, staticFlameVm));

            const Sm3dlPicaVisualTransitionOptions opts{.ExactStep = true, .CarryUnmatched = true};
            Sm3dlPicaPreparedVisualTransition tr;
            tr.SetOptions(opts);
            Check(tr.Prepare(prev, cur) && tr.UnmatchedStats().UnmatchedCurrent == 0U &&
                      tr.UnmatchedStats().CarriedCurrent == 0U,
                  "Wave 23-1: stationary-camera matched FireBar transition prepares with 0 unmatched draws");
            Sm3dlPicaVisualFrameViewSample sample;
            Check(tr.Sample(prev, cur, 0.5F, sample) && sample.Draws.size() == cur.Draws.size(),
                  "Wave 23-1: stationary-camera FireBar sample succeeds");
            bool fireBarOk = false;
            bool staticFlameSkipped = false;
            for (const auto& d : sample.Draws) {
                if (d.BasePlan->SubmissionId == 100U && d.VertexUniforms.has_value()) {
                    const auto& fl = d.VertexUniforms->Floats;
                    fireBarOk = true;
                    for (size_t k = 0U; k < 6U; ++k) {
                        if (!rowsNear(readRows3(fl, 32U + k * 5U), expectMidVm[k], 2.0e-2F) ||
                            fl[32U + k * 5U + 4U] != std::array<float, 4>{0.25F, 0.5F, 0.75F, 1.0F}) {
                            fireBarOk = false;
                            break;
                        }
                    }
                } else if (d.BasePlan->SubmissionId == 101U) {
                    staticFlameSkipped = !d.VertexUniforms.has_value();
                }
            }
            Check(fireBarOk, "Wave 23-1: stationary-camera FireBar 6 fireballs interpolate smoothly to midpoint at alpha=0.5");
            Check(staticFlameSkipped, "Wave 23-1: stationary non-moving SPBD batch on stationary camera skips override");
        }

        const auto midCameraView = [&](const Rows3& a, const Rows3& b, float midYawDeg) -> Rows3 {
            const Rows3 invA = invertRigid(a);
            const Rows3 invB = invertRigid(b);
            const double cx = 0.5 * (double(invA[0][3]) + double(invB[0][3]));
            const double cy = 0.5 * (double(invA[1][3]) + double(invB[1][3]));
            const double cz = 0.5 * (double(invA[2][3]) + double(invB[2][3]));
            Rows3 m = makeYawView(midYawDeg, 0.0F, 0.0F, 0.0F);
            for (size_t r = 0; r < 3U; ++r) {
                m[r][3] = static_cast<float>(-(double(m[r][0]) * cx + double(m[r][1]) * cy + double(m[r][2]) * cz));
            }
            return m;
        };

        // Test 2: Moving camera + SPBD particle expiration/spawn (slot shift & VertexCount change)
        // + rank-2 flat billboard + negative-determinant safety fallback.
        {
            const Rows3 viewPrev = makeYawView(0.0F, 0.0F, -100.0F, -800.0F);
            const Rows3 viewCur = makeYawView(10.0F, 40.0F, -100.0F, -780.0F);
            const Rows3 viewMid = midCameraView(viewPrev, viewCur, 5.0F);
            const Rows3 deltaForward = mulAffine(viewPrev, invertRigid(viewCur));

            // Prev batch (3 particles = 18 verts):
            //   slot 0: expiring ember high up (y=600)
            //   slot 1: surviving 40:1 aspect-ratio billboard A (sx=40, sy=40, sz=1, y=100 -> 130, spins 0 -> 30 deg)
            //   slot 2: surviving flat rank-2 billboard B (col2 == 0, y=180 -> 210, spins 10 -> 40 deg)
            const Rows3 wExp = makeRotZScalePos(0.0F, 20.0F, 0.0F, 600.0F, 0.0F);
            Rows3 wAPrev = makeRotZScalePos(0.0F, 40.0F, -40.0F, 100.0F, 0.0F);
            Rows3 wACur = makeRotZScalePos(30.0F, 40.0F, -30.0F, 130.0F, 0.0F);
            Rows3 wAMid = makeRotZScalePos(15.0F, 40.0F, -35.0F, 115.0F, 0.0F);
            wAPrev[2][2] = 1.0F;
            wACur[2][2] = 1.0F;
            wAMid[2][2] = 1.0F;
            Rows3 wBPrev = makeRotZScalePos(10.0F, 20.0F, 50.0F, 180.0F, 0.0F);
            Rows3 wBCur = makeRotZScalePos(40.0F, 20.0F, 60.0F, 210.0F, 0.0F);
            Rows3 wBMid = makeRotZScalePos(25.0F, 20.0F, 55.0F, 195.0F, 0.0F);
            wBPrev[2][2] = 0.0F;
            wBCur[2][2] = 0.0F;
            wBMid[2][2] = 0.0F;
            // Newly spawned ember C far from expiring ember (y=-20), plus reflected negative-det slot D.
            const Rows3 wNewC = makeRotZScalePos(0.0F, 18.0F, 120.0F, -20.0F, 0.0F);
            Rows3 wReflD = makeRotZScalePos(0.0F, 20.0F, -120.0F, 10.0F, 0.0F);
            wReflD[0][0] = -wReflD[0][0];  // det < 0 -> must fall back cleanly to camera carry

            const Rows3 vmNewCCur = mulAffine(viewCur, wNewC);
            const Rows3 vmReflDCur = mulAffine(viewCur, wReflD);

            Sm3dlPicaVisualFrame prev, cur;
            prev.Sequence = 23010U;
            cur.Sequence = 23011U;
            prev.TopTransfer.InputPhysicalAddress = kTopColor;
            cur.TopTransfer.InputPhysicalAddress = kTopColor;
            for (uint32_t i = 0U; i < 3U; ++i) {
                prev.Draws.push_back(makeDonor(30U + i, i, viewPrev));
                cur.Draws.push_back(makeDonor(40U + i, i, viewCur));
            }
            prev.Draws.push_back(makeSpbdBatch(200U, 0x24003000U, {
                mulAffine(viewPrev, wExp),
                mulAffine(viewPrev, wAPrev),
                mulAffine(viewPrev, wBPrev),
            }));
            // Current batch has 4 particles (24 verts -> unmatched) with surviving slots shifted left by 1.
            cur.Draws.push_back(makeSpbdBatch(201U, 0x24003000U, {
                mulAffine(viewCur, wACur),
                mulAffine(viewCur, wBCur),
                vmNewCCur,
                vmReflDCur,
            }));

            const Sm3dlPicaVisualTransitionOptions opts{.ExactStep = true, .CarryUnmatched = true};
            Sm3dlPicaPreparedVisualTransition tr;
            tr.SetOptions(opts);
            Check(tr.Prepare(prev, cur) && tr.UnmatchedStats().CarriedCurrent == 1U &&
                      tr.UnmatchedStats().InsertedPrevious == 0U,
                  "Wave 23-2: moving-camera shifted SPBD batch carries without doubling previous batch");
            Sm3dlPicaVisualFrameViewSample sample;
            Check(tr.Sample(prev, cur, 0.5F, sample) && sample.Draws.size() == cur.Draws.size(),
                  "Wave 23-2: moving-camera shifted SPBD sample succeeds");

            const auto midOf = [](const Rows3& a, const Rows3& b) -> Rows3 {
                Rows3 out{};
                for (size_t r = 0U; r < 3U; ++r)
                    for (size_t c = 0U; c < 4U; ++c) out[r][c] = 0.5F * (a[r][c] + b[r][c]);
                return out;
            };
            const Rows3 expectA = mulAffine(viewMid, wAMid);
            const Rows3 expectB = mulAffine(viewMid, wBMid);
            const Rows3 expectNewC = midOf(mulAffine(deltaForward, vmNewCCur), vmNewCCur);
            const Rows3 expectReflD = midOf(mulAffine(deltaForward, vmReflDCur), vmReflDCur);

            bool okA = false, okB = false, okNewC = false, okReflD = false;
            for (const auto& d : sample.Draws) {
                if (d.BasePlan->SubmissionId == 201U && d.VertexUniforms.has_value()) {
                    const auto& fl = d.VertexUniforms->Floats;
                    okA = rowsNear(readRows3(fl, 32U + 0U), expectA, 2.0e-2F);
                    okB = rowsNear(readRows3(fl, 32U + 5U), expectB, 2.0e-2F);
                    okNewC = rowsNear(readRows3(fl, 32U + 10U), expectNewC, 2.0e-2F);
                    okReflD = rowsNear(readRows3(fl, 32U + 15U), expectReflD, 2.0e-2F);
                }
            }
            Check(okA, "Wave 23-2: surviving shifted particle A interpolates V(0.5)*W(0.5) cleanly");
            Check(okB, "Wave 23-2: surviving shifted rank-2 billboard B rotates without shrinkage and preserves col2=0");
            Check(okNewC, "Wave 23-2: newly spawned particle C falls back cleanly to camera carry");
            Check(okReflD, "Wave 23-2: negative-determinant particle D falls back safely to camera carry");
        }

        // Test 3: Fluctuating SPBD particle batch (36 -> 42 -> 36 verts) is NOT dropped by BlinkHistory.
        {
            const Rows3 v0 = makeYawView(0.0F, 0.0F, -100.0F, -800.0F);
            const Rows3 v1 = makeYawView(2.0F, 10.0F, -100.0F, -800.0F);
            const Rows3 v2 = makeYawView(4.0F, 20.0F, -100.0F, -800.0F);
            const Rows3 vMid12 = midCameraView(v1, v2, 3.0F);

            const auto makeEmbers = [&](size_t count, float yOffset, const Rows3& viewRows) {
                std::vector<Rows3> mats;
                mats.reserve(count);
                for (size_t i = 0U; i < count; ++i) {
                    mats.push_back(mulAffine(
                        viewRows,
                        makeRotZScalePos(0.0F, 20.0F, -150.0F + 60.0F * static_cast<float>(i),
                                         yOffset + 10.0F * static_cast<float>(i), 0.0F)));
                }
                return mats;
            };
            const auto makeFrame = [&](uint64_t seq, const Rows3& viewRows, size_t particleCount, float yOffset) {
                Sm3dlPicaVisualFrame f;
                f.Sequence = seq;
                f.TopTransfer.InputPhysicalAddress = kTopColor;
                for (uint32_t i = 0U; i < 3U; ++i) {
                    f.Draws.push_back(makeDonor(50U + i, i, viewRows));
                }
                f.Draws.push_back(makeSpbdBatch(300U + seq, 0x24004000U, makeEmbers(particleCount, yOffset, viewRows)));
                return f;
            };

            const Sm3dlPicaVisualFrame f0 = makeFrame(23020U, v0, 6U, 0.0F);    // 36 verts
            const Sm3dlPicaVisualFrame f1 = makeFrame(23021U, v1, 7U, 20.0F);   // 42 verts (36 vanishes!)
            const Sm3dlPicaVisualFrame f2 = makeFrame(23022U, v2, 6U, 40.0F);   // 36 verts returns!

            const Sm3dlPicaVisualTransitionOptions opts{.ExactStep = true, .CarryUnmatched = true};
            Sm3dlPicaPreparedVisualTransition tr;
            tr.SetOptions(opts);
            Check(tr.Prepare(f0, f1) && tr.UnmatchedStats().CarriedCurrent == 1U,
                  "Wave 23-3: transition 36->42 verts records 36-vert signature in BlinkHistory");
            Check(tr.Prepare(f1, f2) && tr.UnmatchedStats().CarriedCurrent == 1U,
                  "Wave 23-3: returning 36-vert SPBD batch is NOT dropped by BlinkHistory");
            Sm3dlPicaVisualFrameViewSample sample;
            Check(tr.Sample(f1, f2, 0.5F, sample), "Wave 23-3: 42->36 SPBD sample succeeds");
            const Rows3 expectP0 = mulAffine(vMid12, makeRotZScalePos(0.0F, 20.0F, -150.0F, 30.0F, 0.0F));
            bool okReturning = false;
            for (const auto& d : sample.Draws) {
                if (d.BasePlan->SubmissionId == 300U + 23022U && d.VertexUniforms.has_value()) {
                    okReturning = rowsNear(readRows3(d.VertexUniforms->Floats, 32U), expectP0, 2.0e-2F);
                }
            }
            Check(okReturning, "Wave 23-3: returning 36-vert SPBD batch interpolates smoothly at alpha=0.5");
        }

        // Test 4: Dynamic State.Scissor interpolation (matched 3D draw + pulsing Star Medal flat draw).
        {
            const Rows3 viewRows = makeYawView(0.0F, 0.0F, 0.0F, -500.0F);
            // 4A: Regular matched draw with Include scissor + Disabled->Include guard + direct InterpolateSm3dlPicaVisualDraw.
            {
                Sm3dlPicaVisualFrame prev, cur;
                prev.Sequence = 23030U;
                cur.Sequence = 23031U;
                prev.TopTransfer.InputPhysicalAddress = kTopColor;
                cur.TopTransfer.InputPhysicalAddress = kTopColor;

                auto dPrev = makeDonor(400U, 0U, viewRows);
                auto dCur = makeDonor(400U, 0U, viewRows);
                dPrev.State.Scissor.Mode = Sm3dlPicaScissorMode::Include;
                dPrev.State.Scissor.X1 = 20U;
                dPrev.State.Scissor.Y1 = 40U;
                dPrev.State.Scissor.X2 = 120U;
                dPrev.State.Scissor.Y2 = 200U;
                dCur.State.Scissor.Mode = Sm3dlPicaScissorMode::Include;
                dCur.State.Scissor.X1 = 40U;
                dCur.State.Scissor.Y1 = 80U;
                dCur.State.Scissor.X2 = 160U;
                dCur.State.Scissor.Y2 = 280U;

                auto mPrev = makeDonor(401U, 1U, viewRows);
                auto mCur = makeDonor(401U, 1U, viewRows);
                mPrev.State.Scissor.Mode = Sm3dlPicaScissorMode::Disabled;
                mCur.State.Scissor.Mode = Sm3dlPicaScissorMode::Include;
                mCur.State.Scissor.X1 = 10U;
                mCur.State.Scissor.Y1 = 10U;
                mCur.State.Scissor.X2 = 50U;
                mCur.State.Scissor.Y2 = 50U;

                prev.Draws.push_back(dPrev);
                cur.Draws.push_back(dCur);
                prev.Draws.push_back(mPrev);
                cur.Draws.push_back(mCur);

                Sm3dlPicaPreparedVisualTransition tr;
                Check(tr.Prepare(prev, cur), "Wave 23-4A: scissor transition prepares");
                Sm3dlPicaVisualFrameViewSample sample;
                Check(tr.Sample(prev, cur, 0.5F, sample) && sample.Draws.size() == 2U,
                      "Wave 23-4A: scissor sample succeeds");
                const auto& scView = sample.Draws[0];
                Check(scView.Scissor.has_value() && scView.Overrides().Scissor == &*scView.Scissor &&
                          scView.Scissor->Mode == Sm3dlPicaScissorMode::Include &&
                          scView.Scissor->X1 == 30U && scView.Scissor->Y1 == 60U &&
                          scView.Scissor->X2 == 140U && scView.Scissor->Y2 == 240U,
                      "Wave 23-4A: Include scissor interpolates to midpoint (30,60)-(140,240) and wires Overrides().Scissor");
                Check(!sample.Draws[1].Scissor.has_value() && sample.Draws[1].Overrides().Scissor == nullptr,
                      "Wave 23-4A: Disabled->Include scissor mode mismatch does not interpolate");

                Sm3dlPicaVulkanDrawPlan directOut;
                Check(InterpolateSm3dlPicaVisualDraw(dPrev, dCur, 0.5F, directOut) &&
                          directOut.State.Scissor.Mode == Sm3dlPicaScissorMode::Include &&
                          directOut.State.Scissor.X1 == 30U && directOut.State.Scissor.Y1 == 60U &&
                          directOut.State.Scissor.X2 == 140U && directOut.State.Scissor.Y2 == 240U,
                      "Wave 23-4A: InterpolateSm3dlPicaVisualDraw interpolates State.Scissor cleanly");
            }

            // 4B: Pulsing Star Medal flat 2D draw (equal-cardinality 3-slot group with projection-row
            // pulse on FloatUniforms[4..5] + dynamic Include scissor + WeakPairPolicy=1).
            {
                auto flatProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
                flatProg->UsesWorldProjectionRows = false;
                const auto makeStarMedalSlot = [&](uint64_t subId, float pulseScale,
                                                   uint16_t sx1, uint16_t sy1, uint16_t sx2, uint16_t sy2,
                                                   bool pictureFontJump = false) {
                    Sm3dlPicaVulkanDrawPlan plan;
                    plan.SubmissionId = subId;
                    plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                    plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
                    plan.VertexShader.StateKey = 0x230F0001ULL;
                    plan.FragmentShader.StateKey = 0x230F0002ULL;
                    plan.VertexShader.TemporalProgram = flatProg;
                    plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
                    plan.State.Framebuffer.Width = 240U;
                    plan.State.Framebuffer.Height = 400U;
                    plan.State.Viewport.CornerX = 180;
                    plan.State.Viewport.CornerY = 100;
                    plan.State.Viewport.HalfWidth = 60.0F;
                    plan.State.Viewport.HalfHeight = 80.0F;
                    plan.State.Viewport.DepthRange = 1.0F;
                    plan.State.Viewport.WidePlacement = 2U;
                    plan.State.FlatRows.Known = true;
                    plan.State.FlatRows.Read = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
                    plan.State.FlatRows.PositionOnly = {(uint64_t{1} << 4U) | (uint64_t{1} << 5U), 0ULL};
                    plan.State.Scissor.Mode = Sm3dlPicaScissorMode::Include;
                    plan.State.Scissor.X1 = sx1;
                    plan.State.Scissor.Y1 = sy1;
                    plan.State.Scissor.X2 = sx2;
                    plan.State.Scissor.Y2 = sy2;
                    Sm3dlPicaVulkanTextureBinding tex;
                    tex.Slot = 0U;
                    tex.State.Enabled = true;
                    tex.State.PhysicalAddress = 0x25000000U;
                    tex.State.Width = pictureFontJump ? 32U : 128U;
                    tex.State.Height = pictureFontJump ? 256U : 128U;
                    plan.Textures.push_back(tex);
                    plan.State.Textures[0] = tex.State;

                    Sm3dlPicaVulkanVertexBinding vb;
                    vb.Binding = 0U;
                    vb.ByteStride = 16U;
                    vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
                    vb.Bytes.assign(6U * 16U, 0x11U);
                    plan.VertexBindings.push_back(std::move(vb));
                    plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 2U, 0U});
                    plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 2U, 8U});
                    plan.VertexCount = 6U;

                    // Projection rows modified by ctr_single_screen::emitSlot (p scaling around medal center).
                    const float ndcX = 0.80F;
                    const float ndcY = 0.0F;
                    auto& fl = plan.VertexShader.Uniforms.Floats;
                    fl[4] = {0.0F, -pulseScale / 120.0F, 0.0F, pulseScale + (1.0F - pulseScale) * ndcX};
                    fl[5] = {pulseScale / 160.0F, 0.0F, 0.0F, -pulseScale + (1.0F - pulseScale) * ndcY};
                    return plan;
                };

                Sm3dlPicaVisualFrame prev, cur;
                prev.Sequence = 23040U;
                cur.Sequence = 23041U;
                prev.TopTransfer.InputPhysicalAddress = kTopColor;
                cur.TopTransfer.InputPhysicalAddress = kTopColor;
                // Slots 0 & 1 steady, slot 2 pulsing 1.00 -> 1.20 with expanding scissor.
                prev.Draws.push_back(makeStarMedalSlot(500U, 1.00F, 200U, 150U, 224U, 174U));
                prev.Draws.push_back(makeStarMedalSlot(501U, 1.00F, 200U, 180U, 224U, 204U));
                prev.Draws.push_back(makeStarMedalSlot(502U, 1.00F, 200U, 210U, 224U, 234U));
                cur.Draws.push_back(makeStarMedalSlot(510U, 1.00F, 200U, 150U, 224U, 174U));
                cur.Draws.push_back(makeStarMedalSlot(511U, 1.00F, 200U, 180U, 224U, 204U));
                cur.Draws.push_back(makeStarMedalSlot(512U, 1.20F, 196U, 206U, 228U, 238U));

                Sm3dlPicaPreparedVisualTransition tr;
                Check(tr.Prepare(prev, cur), "Wave 23-4B: pulsing Star Medal transition prepares");
                Sm3dlPicaVisualFrameViewSample sample;
                Check(tr.Sample(prev, cur, 0.5F, sample) && sample.Draws.size() == 3U,
                      "Wave 23-4B: pulsing Star Medal sample succeeds");
                const auto& medalView = sample.Draws[2];
                Check(medalView.VertexUniforms.has_value() &&
                          Near(medalView.VertexUniforms->Floats[4][1], -1.10F / 120.0F, 1.0e-4F) &&
                          Near(medalView.VertexUniforms->Floats[5][0], 1.10F / 160.0F, 1.0e-4F),
                      "Wave 23-4B: pulsing Star Medal projection rows interpolate to 1.10x at alpha=0.5");
                Check(medalView.Scissor.has_value() &&
                          medalView.Scissor->Mode == Sm3dlPicaScissorMode::Include &&
                          medalView.Scissor->X1 == 198U && medalView.Scissor->Y1 == 208U &&
                          medalView.Scissor->X2 == 226U && medalView.Scissor->Y2 == 236U,
                      "Wave 23-4B: pulsing Star Medal State.Scissor interpolates to midpoint (198,208)-(226,236)");
                Check(!sample.Draws[0].Scissor.has_value() && !sample.Draws[1].Scissor.has_value(),
                      "Wave 23-4B: non-pulsing Star Medal slots leave Scissor override unset");

                // Rejected flat draw (PictureFont20 large jump): Scissor must snap with rejected position!
                Sm3dlPicaVisualFrame rejPrev, rejCur;
                rejPrev.Sequence = 23050U;
                rejCur.Sequence = 23051U;
                rejPrev.TopTransfer.InputPhysicalAddress = kTopColor;
                rejCur.TopTransfer.InputPhysicalAddress = kTopColor;
                auto rp = makeStarMedalSlot(600U, 1.00F, 100U, 100U, 120U, 120U, true);
                auto rc = makeStarMedalSlot(601U, 1.50F, 10U, 10U, 40U, 40U, true);
                rc.VertexShader.Uniforms.Floats[4][3] += 0.8F;  // large cross-screen jump
                rejPrev.Draws.push_back(rp);
                rejCur.Draws.push_back(rc);
                Sm3dlPicaPreparedVisualTransition rejTr;
                Sm3dlPicaVisualFrameViewSample rejSample;
                Check(rejTr.Prepare(rejPrev, rejCur) && rejTr.Sample(rejPrev, rejCur, 0.5F, rejSample),
                      "Wave 23-4B: rejected PictureFont20 flat draw transition prepares");
                Check(!rejSample.Draws[0].VertexUniforms.has_value() && !rejSample.Draws[0].Scissor.has_value(),
                      "Wave 23-4B: rejected flat draw snaps Scissor alongside rejected VertexUniforms");
            }
        }

        SetSm3dlPicaVisualCarryCameraRowsOverride(-1);
        SetSm3dlPicaVisualCarryParticlesOverride(-1);
        SetSm3dlPicaVisualRigidMatrixBlendOverride(-1);
        SetSm3dlPicaVisualWeakPairPolicy(-1);
        SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
    }

    // Tier 1 CPU optimization verification:
    // (1) Stale unread PICA uniform register changes in c0..c85 do not defeat
    //     Analysis Quiet or the Sample static-world fast-out, while genuine
    //     PerVertex skinned bone motion with a stationary root still SLERPs.
    // (2) Deduplicated & cached CollectParticleMatrixBases produces bit-identical
    //     60fps interpolated SPBD matrices across consecutive steps and handoffs
    //     (both non-indexed 6-vert quads and indexed 4-vert quads, plus delayed
    //     clipW != 1 discovery and mode-flag cache invalidation).
    {
        SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
        SetSm3dlPicaVisualWeakPairPolicy(1);
        SetSm3dlPicaVisualCarryCameraRowsOverride(0);
        SetSm3dlPicaVisualCarryParticlesOverride(1);
        SetSm3dlPicaVisualRigidMatrixBlendOverride(1);

        constexpr uint32_t kTier1TopColor = 0x18660000U;
        using Rows3 = std::array<std::array<float, 4>, 3>;
        using Proj4 = std::array<std::array<float, 4>, 4>;
        const auto f1Addr = [](uint32_t op, uint32_t dst, uint32_t idx, uint32_t src1, uint32_t src2,
                               uint32_t desc) -> uint32_t {
            return (op << 26U) | ((dst & 0x1FU) << 21U) | ((idx & 0x3U) << 19U) |
                   ((src1 & 0x7FU) << 12U) | ((src2 & 0x1FU) << 7U) | (desc & 0x7FU);
        };
        const auto swizDesc = [](uint32_t mask) -> uint32_t {
            return (mask & 0xFU) | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
        };
        const auto swizDescWzyxSrc2 = [](uint32_t mask) -> uint32_t {
            return (mask & 0xFU) | (0x1BU << 5U) | (0xE4U << 14U) | (0x1BU << 23U);
        };
        const auto writeRows3 = [](std::array<std::array<float, 4>, 96>& f, size_t base, const Rows3& rows) {
            for (size_t r = 0U; r < 3U; ++r) f[base + r] = rows[r];
        };
        const auto readRows3 = [](const std::array<std::array<float, 4>, 96>& f, size_t base) -> Rows3 {
            return {f[base], f[base + 1U], f[base + 2U]};
        };
        const auto mulAffine = [](const Rows3& a, const Rows3& b) -> Rows3 {
            Rows3 out{};
            for (size_t r = 0U; r < 3U; ++r) {
                for (size_t c = 0U; c < 4U; ++c) {
                    float val = (c == 3U) ? a[r][3] : 0.0F;
                    for (size_t k = 0U; k < 3U; ++k) val += a[r][k] * b[k][c];
                    out[r][c] = val;
                }
            }
            return out;
        };
        const auto rowsNear = [](const Rows3& a, const Rows3& b, float tol = 2.0e-2F) -> bool {
            for (size_t r = 0U; r < 3U; ++r)
                for (size_t c = 0U; c < 4U; ++c)
                    if (std::abs(a[r][c] - b[r][c]) > tol) return false;
            return true;
        };
        const auto makeYawView = [](float yawDeg, float tx, float ty, float tz) -> Rows3 {
            const float rad = yawDeg * 3.14159265358979323846F / 180.0F;
            const float c = std::cos(rad);
            const float s = std::sin(rad);
            return {{{c, 0.0F, -s, tx}, {0.0F, 1.0F, 0.0F, ty}, {s, 0.0F, c, tz}}};
        };
        const auto makeRotZScalePos = [](float deg, float scale, float tx, float ty, float tz) -> Rows3 {
            const float rad = deg * 3.14159265358979323846F / 180.0F;
            const float c = std::cos(rad) * scale;
            const float s = std::sin(rad) * scale;
            return {{{c, -s, 0.0F, tx}, {s, c, 0.0F, ty}, {0.0F, 0.0F, scale, tz}}};
        };
        const Proj4 sceneProj{{{0.0F, 2.4142136F, 0.0F, 0.0F},
                               {-1.4485281F, 0.0F, 0.0F, 0.0F},
                               {0.0F, 0.0F, -1.001001F, -10.01001F},
                               {0.0F, 0.0F, -1.0F, 0.0F}}};
        const auto permuteWzyx = [](const Proj4& p) -> Proj4 {
            Proj4 out{};
            for (size_t r = 0U; r < 4U; ++r) out[r] = {p[r][3], p[r][2], p[r][1], p[r][0]};
            return out;
        };

        auto commonSwiz = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            swizDesc(0xFU), swizDesc(0x8U), swizDesc(0x4U), swizDesc(0x2U), swizDesc(0x1U),
            swizDescWzyxSrc2(0x8U), swizDescWzyxSrc2(0x4U), swizDescWzyxSrc2(0x2U), swizDescWzyxSrc2(0x1U),
        });

        // (1) Stale unread c0..c85 uniform changes vs static-world fast-out & Quiet.
        {
            // Direct rigid shader reading ONLY c25..c27 + c86..c92 (c0..c24 & c28..c85 unread).
            auto rigidWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                f1Addr(0x02U, 16U, 0U, 32U + 25U, 1U, 1U),
                f1Addr(0x02U, 16U, 0U, 32U + 26U, 1U, 2U),
                f1Addr(0x02U, 16U, 0U, 32U + 27U, 1U, 3U),
                f1Addr(0x02U, 17U, 0U, 32U + 0x5AU, 16U, 1U),
                f1Addr(0x02U, 17U, 0U, 32U + 0x5BU, 16U, 2U),
                f1Addr(0x02U, 17U, 0U, 32U + 0x5CU, 16U, 3U),
                f1Addr(0x02U, 0U, 0U, 32U + 0x56U, 17U, 1U),
                f1Addr(0x02U, 0U, 0U, 32U + 0x57U, 17U, 2U),
                f1Addr(0x02U, 0U, 0U, 32U + 0x58U, 17U, 3U),
                f1Addr(0x02U, 0U, 0U, 32U + 0x59U, 17U, 4U),
                0x22U << 26U,
            });
            auto rigidProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            rigidProg->UsesWorldProjectionRows = true;
            rigidProg->UsesAddressRegister = false;
            rigidProg->ProgramWords = rigidWords;
            rigidProg->SwizzleWords = commonSwiz;

            // Shared NW4C skinned shader reading c25[a0.x]..c27[a0.x] + c86..c92.
            auto skinWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                f1Addr(0x12U, 0U, 0U, 0U, 0U, 1U),            // mova a0.x, v0.x
                f1Addr(0x02U, 16U, 1U, 32U + 25U, 1U, 1U),    // dp4 r0.x, c25[a0.x], v1
                f1Addr(0x02U, 16U, 1U, 32U + 26U, 1U, 2U),    // dp4 r0.y, c26[a0.x], v1
                f1Addr(0x02U, 16U, 1U, 32U + 27U, 1U, 3U),    // dp4 r0.z, c27[a0.x], v1
                f1Addr(0x02U, 17U, 0U, 32U + 0x5AU, 16U, 1U),
                f1Addr(0x02U, 17U, 0U, 32U + 0x5BU, 16U, 2U),
                f1Addr(0x02U, 17U, 0U, 32U + 0x5CU, 16U, 3U),
                f1Addr(0x02U, 0U, 0U, 32U + 0x56U, 17U, 1U),
                f1Addr(0x02U, 0U, 0U, 32U + 0x57U, 17U, 2U),
                f1Addr(0x02U, 0U, 0U, 32U + 0x58U, 17U, 3U),
                f1Addr(0x02U, 0U, 0U, 32U + 0x59U, 17U, 4U),
                0x22U << 26U,
            });
            auto skinProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            skinProg->UsesWorldProjectionRows = true;
            skinProg->UsesAddressRegister = true;
            skinProg->ProgramWords = skinWords;
            skinProg->SwizzleWords = commonSwiz;

            const auto makeWorldDraw = [&](uint64_t subId, uint64_t vkey,
                                           std::shared_ptr<Sm3dlPicaTemporalVertexProgram> prog,
                                           bool perInstanceBone0, bool perVertexTwoBones,
                                           const Rows3& viewRows, const Rows3& m25, const Rows3& m28) {
                Sm3dlPicaVulkanDrawPlan plan;
                plan.SubmissionId = subId;
                plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
                plan.VertexShader.StateKey = vkey;
                plan.FragmentShader.StateKey = vkey + 0x100U;
                plan.VertexShader.TemporalProgram = std::move(prog);
                plan.State.Framebuffer.ColorPhysicalAddress = kTier1TopColor;
                plan.State.Framebuffer.DepthPhysicalAddress = kTier1TopColor + 0x100000U;
                plan.State.Framebuffer.Width = 240U;
                plan.State.Framebuffer.Height = 400U;
                plan.State.Viewport.HalfWidth = 120.0F;
                plan.State.Viewport.HalfHeight = 200.0F;
                plan.State.Viewport.DepthRange = 1.0F;
                plan.State.VertexInput.AttributeCount = 6U;
                plan.VertexCount = 6U;

                Sm3dlPicaVulkanVertexBinding vbPos;
                vbPos.Binding = 1U;
                vbPos.ByteStride = 12U;
                vbPos.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
                vbPos.Bytes.resize(6U * 12U, 0U);
                plan.VertexBindings.push_back(std::move(vbPos));
                plan.VertexAttributes.push_back({1U, 1U, Sm3dlPicaVertexFormat::Float, 3U, 0U});

                if (perInstanceBone0) {
                    Sm3dlPicaVulkanVertexBinding vbBone;
                    vbBone.Binding = 0U;
                    vbBone.ByteStride = 4U;
                    vbBone.InputRate = Sm3dlPicaVertexInputRate::PerInstance;
                    vbBone.Bytes.resize(4U, 0U);  // float 0.0F -> bone 0 (c25..c27)
                    plan.VertexBindings.push_back(std::move(vbBone));
                    plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 1U, 0U});
                } else if (perVertexTwoBones) {
                    Sm3dlPicaVulkanVertexBinding vbBone;
                    vbBone.Binding = 0U;
                    vbBone.ByteStride = 4U;
                    vbBone.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
                    vbBone.Bytes.resize(6U * 4U, 0U);
                    for (size_t v = 0U; v < 6U; ++v) {
                        const float bIdx = (v < 3U) ? 0.0F : 3.0F;
                        std::memcpy(vbBone.Bytes.data() + v * 4U, &bIdx, sizeof(bIdx));
                    }
                    plan.VertexBindings.push_back(std::move(vbBone));
                    plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 1U, 0U});
                }

                auto& fl = plan.VertexShader.Uniforms.Floats;
                for (size_t r = 0U; r < 4U; ++r) fl[0x56U + r] = sceneProj[r];
                writeRows3(fl, 0x5AU, viewRows);
                writeRows3(fl, 25U, m25);
                writeRows3(fl, 28U, m28);
                return plan;
            };

            const Rows3 ident = makeRotZScalePos(0.0F, 1.0F, 0.0F, 0.0F, 0.0F);
            const Rows3 stalePrev = makeRotZScalePos(0.0F, 1.0F, 100.0F, 0.0F, 0.0F);
            const Rows3 staleJump = makeRotZScalePos(90.0F, 1.0F, 1000.0F, 0.0F, 0.0F);
            const Rows3 rot60 = makeRotZScalePos(60.0F, 1.0F, 10.0F, 0.0F, 0.0F);
            const Rows3 transPrev = makeRotZScalePos(0.0F, 1.0F, 20.0F, 5.0F, -10.0F);
            const Rows3 transCur = makeRotZScalePos(0.0F, 1.0F, 40.0F, 15.0F, -30.0F);

            const auto buildFrame = [&](uint64_t seq, const Rows3& viewRows, const Rows3& staleM28,
                                        const Rows3& skinBone1, const Rows3& transM25) {
                Sm3dlPicaVisualFrame f;
                f.Sequence = seq;
                f.TopTransfer.InputPhysicalAddress = kTier1TopColor;
                // Draw 0: static rigid world chunk with huge unread stale jump in c28..c30.
                f.Draws.push_back(makeWorldDraw(seq * 10U + 0U, 0x24010001ULL, rigidProg, false, false,
                                                viewRows, ident, staleM28));
                // Draw 1: single-bone rigid draw on shared skinned shader (PerInstance v0=0)
                // with huge unread stale jump in c28..c30.
                f.Draws.push_back(makeWorldDraw(seq * 10U + 1U, 0x24010002ULL, skinProg, true, false,
                                                viewRows, ident, staleM28));
                // Draw 2: genuine PerVertex 2-bone skinned draw with stationary root c25..c27
                // and 60-deg rotating bone 1 c28..c30 (must still rigid-SLERP!).
                f.Draws.push_back(makeWorldDraw(seq * 10U + 2U, 0x24010003ULL, skinProg, false, true,
                                                viewRows, ident, skinBone1));
                // Draw 3: pure-translation rigid draw (exercises DirectRigidMemoTable fast path).
                f.Draws.push_back(makeWorldDraw(seq * 10U + 3U, 0x24010004ULL, rigidProg, false, false,
                                                viewRows, transM25, ident));
                return f;
            };

            const Rows3 v0 = makeYawView(0.0F, 0.0F, 0.0F, -600.0F);
            const Rows3 v1 = makeYawView(2.0F, 10.0F, 0.0F, -600.0F);
            const Rows3 v2 = makeYawView(4.0F, 20.0F, 0.0F, -600.0F);
            const Sm3dlPicaVisualFrame f0 = buildFrame(24001U, v0, stalePrev, ident, transPrev);
            const Sm3dlPicaVisualFrame f1 = buildFrame(24002U, v1, stalePrev, ident, transPrev);
            const Sm3dlPicaVisualFrame f2 = buildFrame(24003U, v2, staleJump, rot60, transCur);

            Sm3dlPicaPreparedVisualTransition tr;
            Check(tr.Prepare(f0, f1), "Tier1-1: f0->f1 prepares");
            Check(tr.Prepare(f1, f2), "Tier1-1: f1->f2 prepares");
            Sm3dlPicaVisualFrameViewSample sample;
            Check(tr.Sample(f1, f2, 0.5F, sample) && sample.Draws.size() == 4U,
                  "Tier1-1: f1->f2 sample succeeds");
            if (sample.Draws.size() == 4U) {
                // Draw 0: static rigid world draw with unread stale jump in c28..c30.
                const auto& d0 = sample.Draws[0];
                Check(d0.VertexUniforms.has_value() &&
                          Near(d0.VertexUniforms->Floats[0x5AU][3], 15.0F, 1.0e-3F) &&
                          Near(d0.VertexUniforms->Floats[25U][0], 1.0F, 1.0e-4F) &&
                          Near(d0.VertexUniforms->Floats[28U][3], 550.0F, 1.0e-3F) &&
                          Near(d0.VertexUniforms->Floats[28U][0], 0.5F, 1.0e-4F),
                      "Tier1-1: unread stale c28..c30 jump does not reject static rigid draw or run rigid SLERP");

                // Draw 1: single-bone rigid draw on shared skinned shader with unread stale c28..c30 jump.
                const auto& d1 = sample.Draws[1];
                Check(d1.VertexUniforms.has_value() &&
                          Near(d1.VertexUniforms->Floats[0x5AU][3], 15.0F, 1.0e-3F) &&
                          Near(d1.VertexUniforms->Floats[25U][0], 1.0F, 1.0e-4F) &&
                          Near(d1.VertexUniforms->Floats[28U][3], 550.0F, 1.0e-3F) &&
                          Near(d1.VertexUniforms->Floats[28U][0], 0.5F, 1.0e-4F),
                      "Tier1-1: single-bone PerInstance rigid draw on skinned shader skips unread stale c28..c30");

                // Draw 2: genuine PerVertex 2-bone skinned draw with stationary root c25..c27
                // and rotating bone 1 c28..c30 (cos 30 deg ~= 0.866025, not linear 0.75).
                const auto& d2 = sample.Draws[2];
                Check(d2.VertexUniforms.has_value() &&
                          Near(d2.VertexUniforms->Floats[28U][0], 0.8660254F, 1.0e-3F) &&
                          Near(d2.VertexUniforms->Floats[28U][1], -0.5F, 1.0e-3F) &&
                          Near(d2.VertexUniforms->Floats[28U][3], 5.0F, 1.0e-3F),
                      "Tier1-1: genuine PerVertex skinned draw with static root still rigid-SLERPs bone 1");

                // Draw 3: pure-translation rigid draw takes fast path cleanly.
                const auto& d3 = sample.Draws[3];
                Check(d3.VertexUniforms.has_value() &&
                          Near(d3.VertexUniforms->Floats[25U][0], 1.0F, 1.0e-5F) &&
                          Near(d3.VertexUniforms->Floats[25U][3], 30.0F, 1.0e-4F) &&
                          Near(d3.VertexUniforms->Floats[26U][3], 10.0F, 1.0e-4F) &&
                          Near(d3.VertexUniforms->Floats[27U][3], -20.0F, 1.0e-4F),
                      "Tier1-1: pure-translation rigid draw interpolates translation cleanly via fast path");
            }
        }

        // (2) Deduplicated & cached CollectParticleMatrixBases across consecutive SPBD steps.
        {
            auto donorWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                f1Addr(0x01U, 16U, 0U, 32U + 0x5AU, 0U, 1U),
                f1Addr(0x01U, 16U, 0U, 32U + 0x5BU, 0U, 2U),
                f1Addr(0x01U, 16U, 0U, 32U + 0x5CU, 0U, 3U),
                f1Addr(0x01U, 0U, 0U, 32U + 0x56U, 16U, 1U),
                f1Addr(0x01U, 0U, 0U, 32U + 0x57U, 16U, 2U),
                f1Addr(0x01U, 0U, 0U, 32U + 0x58U, 16U, 3U),
                f1Addr(0x01U, 0U, 0U, 32U + 0x59U, 16U, 4U),
                0x22U << 26U,
            });
            auto donorProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            donorProg->UsesWorldProjectionRows = true;
            donorProg->ProgramWords = donorWords;
            donorProg->SwizzleWords = commonSwiz;

            auto spbdWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                f1Addr(0x12U, 0U, 0U, 0U, 0U, 1U),          // mova a0.x, v0.x
                f1Addr(0x02U, 16U, 1U, 32U + 32U, 1U, 1U),  // dp4 r0.x, c32[a0.x], v1
                f1Addr(0x02U, 16U, 1U, 32U + 33U, 1U, 2U),  // dp4 r0.y, c33[a0.x], v1
                f1Addr(0x02U, 16U, 1U, 32U + 34U, 1U, 3U),  // dp4 r0.z, c34[a0.x], v1
                f1Addr(0x13U, 16U, 0U, 32U + 4U, 0U, 4U),   // r0.w = c4.w
                f1Addr(0x02U, 0U, 0U, 32U + 0U, 16U, 5U),   // o0.x = dot(c0, r0.wzyx)
                f1Addr(0x02U, 0U, 0U, 32U + 1U, 16U, 6U),   // o0.y = dot(c1, r0.wzyx)
                f1Addr(0x02U, 0U, 0U, 32U + 2U, 16U, 7U),   // o0.z = dot(c2, r0.wzyx)
                f1Addr(0x02U, 0U, 0U, 32U + 3U, 16U, 8U),   // o0.w = dot(c3, r0.wzyx)
                f1Addr(0x13U, 1U, 1U, 32U + 36U, 0U, 0U),   // o1 = c36[a0.x]
                0x22U << 26U,
            });
            auto spbdProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            spbdProg->UsesWorldProjectionRows = false;
            spbdProg->UsesAddressRegister = true;
            spbdProg->ProgramWords = spbdWords;
            spbdProg->SwizzleWords = commonSwiz;
            spbdProg->OutputSemantics[0] = {0U, 0U};
            spbdProg->OutputSemantics[1] = {0U, 1U};
            spbdProg->OutputSemantics[2] = {0U, 2U};
            spbdProg->OutputSemantics[3] = {0U, 3U};

            const auto makeDonor = [&](uint64_t subId, uint32_t idx, const Rows3& viewRows) {
                Sm3dlPicaVulkanDrawPlan plan;
                plan.SubmissionId = subId;
                plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
                plan.Composition.TemporalIdentity = {800U + idx, 0x8000U + idx, 0x8100U, 1U, 1U};
                plan.VertexShader.StateKey = 0x240D0001ULL;
                plan.FragmentShader.StateKey = 0x240D0002ULL;
                plan.VertexShader.TemporalProgram = donorProg;
                plan.State.Framebuffer.ColorPhysicalAddress = kTier1TopColor;
                plan.State.Framebuffer.DepthPhysicalAddress = kTier1TopColor + 0x100000U;
                plan.State.Framebuffer.Width = 240U;
                plan.State.Framebuffer.Height = 400U;
                plan.State.Viewport.HalfWidth = 120.0F;
                plan.State.Viewport.HalfHeight = 200.0F;
                plan.State.Viewport.DepthRange = 1.0F;
                plan.VertexCount = 24U + idx;
                auto& f = plan.VertexShader.Uniforms.Floats;
                for (size_t r = 0U; r < 4U; ++r) f[0x56U + r] = sceneProj[r];
                writeRows3(f, 0x5AU, viewRows);
                return plan;
            };

            const auto makeSpbd = [&](uint64_t subId, uint32_t texAddr, const std::vector<Rows3>& vmMats,
                                      bool indexedQuads, bool delayedPerspectiveFirstVert) {
                Sm3dlPicaVulkanDrawPlan plan;
                plan.SubmissionId = subId;
                plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
                plan.VertexShader.StateKey = 0x4F04573824000001ULL;
                plan.FragmentShader.StateKey = 0x4F04573824000002ULL;
                plan.VertexShader.TemporalProgram = spbdProg;
                plan.State.Framebuffer.ColorPhysicalAddress = kTier1TopColor;
                plan.State.Framebuffer.DepthPhysicalAddress = kTier1TopColor + 0x100000U;
                plan.State.Framebuffer.Width = 240U;
                plan.State.Framebuffer.Height = 400U;
                plan.State.Viewport.HalfWidth = 120.0F;
                plan.State.Viewport.HalfHeight = 200.0F;
                plan.State.Viewport.DepthRange = 1.0F;
                plan.State.Textures[0].Enabled = true;
                plan.State.Textures[0].PhysicalAddress = texAddr;
                plan.State.Textures[0].Width = 64U;
                plan.State.Textures[0].Height = 64U;

                struct PVert {
                    float a0Idx;
                    float pos[3];
                };
                const size_t count = vmMats.size();
                const size_t vertsPerParticle = indexedQuads ? 4U : 6U;
                Sm3dlPicaVulkanVertexBinding vb;
                vb.Binding = 0U;
                vb.ByteStride = sizeof(PVert);
                vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
                vb.Bytes.resize(count * vertsPerParticle * sizeof(PVert));
                for (size_t p = 0U; p < count; ++p) {
                    for (size_t q = 0U; q < vertsPerParticle; ++q) {
                        PVert v{};
                        v.a0Idx = static_cast<float>(p * 5U);
                        v.pos[0] = (q % 2U == 0U) ? -0.5F : 0.5F;
                        v.pos[1] = (q < 2U) ? -0.5F : 0.5F;
                        // When delayedPerspectiveFirstVert is true and vmMats[0] has tz=-1,
                        // q==0 yields clipW==1.0F while q==1 yields clipW==51.0F with the same a0Idx.
                        v.pos[2] = (delayedPerspectiveFirstVert && p == 0U && q == 1U) ? -50.0F : 0.0F;
                        std::memcpy(vb.Bytes.data() + (p * vertsPerParticle + q) * sizeof(PVert), &v, sizeof(PVert));
                    }
                }
                plan.VertexBindings.push_back(std::move(vb));
                plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 1U, 0U});
                plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 4U});
                if (indexedQuads) {
                    plan.Indexed = true;
                    plan.IndicesAre16Bit = true;
                    plan.IndexBytes.resize(count * 6U * 2U);
                    constexpr uint16_t kQuadIdx[6] = {0U, 1U, 2U, 2U, 1U, 3U};
                    for (size_t p = 0U; p < count; ++p) {
                        for (size_t q = 0U; q < 6U; ++q) {
                            const uint16_t idx16 = static_cast<uint16_t>(p * 4U + kQuadIdx[q]);
                            std::memcpy(plan.IndexBytes.data() + (p * 6U + q) * 2U, &idx16, 2U);
                        }
                    }
                }
                plan.VertexCount = static_cast<uint32_t>(count * 6U);

                auto& f = plan.VertexShader.Uniforms.Floats;
                const Proj4 projPerm = permuteWzyx(sceneProj);
                for (size_t r = 0U; r < 4U; ++r) f[r] = projPerm[r];
                f[4] = {0.0F, 0.0F, 0.0F, 1.0F};
                for (size_t p = 0U; p < count; ++p) {
                    writeRows3(f, 32U + p * 5U, vmMats[p]);
                    f[32U + p * 5U + 4U] = {0.25F, 0.5F, 0.75F, 1.0F};
                }
                return plan;
            };

            const Rows3 views[4] = {
                makeYawView(0.0F, 0.0F, -100.0F, -800.0F),
                makeYawView(2.0F, 12.0F, -100.0F, -800.0F),
                makeYawView(4.0F, 24.0F, -100.0F, -800.0F),
                makeYawView(6.0F, 36.0F, -100.0F, -800.0F),
            };
            const auto makeSeqFrame = [&](size_t stepIdx) {
                Sm3dlPicaVisualFrame f;
                f.Sequence = 24100U + stepIdx;
                f.TopTransfer.InputPhysicalAddress = kTier1TopColor;
                for (uint32_t i = 0U; i < 3U; ++i) {
                    f.Draws.push_back(makeDonor(500U + stepIdx * 10U + i, i, views[stepIdx]));
                }
                // Non-indexed 5-particle batch (30 verts -> 5 distinct discrete keys) with slot shift on step 2.
                std::vector<Rows3> batchA;
                const size_t startP = (stepIdx >= 2U) ? 1U : 0U;
                const size_t countA = (stepIdx >= 2U) ? 4U : 5U;
                for (size_t k = 0U; k < countA; ++k) {
                    const size_t id = startP + k;
                    const Rows3 world = makeRotZScalePos(
                        12.0F * static_cast<float>(stepIdx) + 15.0F * static_cast<float>(id),
                        24.0F, -120.0F + 65.0F * static_cast<float>(id),
                        15.0F * static_cast<float>(stepIdx), 0.0F);
                    batchA.push_back(mulAffine(views[stepIdx], world));
                }
                f.Draws.push_back(makeSpbd(600U + stepIdx, 0x24100000U, batchA, false, false));

                // Indexed 3-particle batch (12 unique verts, 18 indices -> 3 distinct discrete keys).
                std::vector<Rows3> batchB;
                for (size_t k = 0U; k < 3U; ++k) {
                    const Rows3 world = makeRotZScalePos(
                        -10.0F * static_cast<float>(stepIdx) + 20.0F * static_cast<float>(k),
                        18.0F, 140.0F + 50.0F * static_cast<float>(k),
                        -10.0F * static_cast<float>(stepIdx), 20.0F);
                    batchB.push_back(mulAffine(views[stepIdx], world));
                }
                f.Draws.push_back(makeSpbd(700U + stepIdx, 0x24200000U, batchB, true, false));
                return f;
            };

            const Sm3dlPicaVisualFrame frames[4] = {
                makeSeqFrame(0U), makeSeqFrame(1U), makeSeqFrame(2U), makeSeqFrame(3U),
            };
            const Sm3dlPicaVisualTransitionOptions opts{.ExactStep = true, .CarryUnmatched = true};

            Sm3dlPicaPreparedVisualTransition cachedTr;
            cachedTr.SetOptions(opts);
            bool allStepsIdentical = true;
            for (size_t s = 0U; s < 3U; ++s) {
                Sm3dlPicaPreparedVisualTransition freshTr;
                freshTr.SetOptions(opts);
                Sm3dlPicaVisualFrameViewSample cachedSample, freshSample;
                if (!cachedTr.Prepare(frames[s], frames[s + 1U]) ||
                    !freshTr.Prepare(frames[s], frames[s + 1U]) ||
                    !cachedTr.Sample(frames[s], frames[s + 1U], 0.5F, cachedSample) ||
                    !freshTr.Sample(frames[s], frames[s + 1U], 0.5F, freshSample) ||
                    cachedSample.Draws.size() != freshSample.Draws.size()) {
                    allStepsIdentical = false;
                    break;
                }
                for (size_t d = 0U; d < cachedSample.Draws.size(); ++d) {
                    const auto& a = cachedSample.Draws[d];
                    const auto& b = freshSample.Draws[d];
                    if (a.VertexUniforms.has_value() != b.VertexUniforms.has_value()) {
                        allStepsIdentical = false;
                        break;
                    }
                    if (a.VertexUniforms.has_value() &&
                        std::memcmp(a.VertexUniforms->Floats.data(), b.VertexUniforms->Floats.data(),
                                    sizeof(a.VertexUniforms->Floats)) != 0) {
                        allStepsIdentical = false;
                        break;
                    }
                }
                // Verify interpolated particle matrices are actually engaged and match V(0.5)*W(0.5) on step 2->3.
                if (s == 2U && cachedSample.Draws.size() >= 5U) {
                    const Rows3 vMid23 = makeYawView(5.0F, 30.0F, -100.0F, -800.0F);
                    const Rows3 wMidA0 = makeRotZScalePos(30.0F + 15.0F, 24.0F, -120.0F + 65.0F, 37.5F, 0.0F);
                    const Rows3 wMidB0 = makeRotZScalePos(-25.0F, 18.0F, 140.0F, -25.0F, 20.0F);
                    const auto& drawA = cachedSample.Draws[3U];
                    const auto& drawB = cachedSample.Draws[4U];
                    Check(drawA.VertexUniforms.has_value() &&
                              rowsNear(readRows3(drawA.VertexUniforms->Floats, 32U), mulAffine(vMid23, wMidA0), 2.0e-2F),
                          "Tier1-2: cached non-indexed 6-vert SPBD batch interpolates V(0.5)*W(0.5) on step 2->3");
                    Check(drawB.VertexUniforms.has_value() &&
                              rowsNear(readRows3(drawB.VertexUniforms->Floats, 32U), mulAffine(vMid23, wMidB0), 2.0e-2F),
                          "Tier1-2: cached indexed 4-vert SPBD batch interpolates V(0.5)*W(0.5) on step 2->3");
                }
            }
            Check(allStepsIdentical,
                  "Tier1-2: consecutive cached SPBD transitions match cold transitions bit-for-bit across 4 steps");

            // SyncTemporalHistoryFrom handoff preserves identical SPBD interpolation.
            {
                Sm3dlPicaPreparedVisualTransition asyncTr, renderTr;
                asyncTr.SetOptions(opts);
                renderTr.SetOptions(opts);
                Sm3dlPicaVisualFrameViewSample handoffSample, coldSample;
                Check(asyncTr.Prepare(frames[0], frames[1]), "Tier1-2: async Prepare(f0, f1) succeeds");
                renderTr.SyncTemporalHistoryFrom(asyncTr);
                Check(renderTr.Prepare(frames[1], frames[2]) &&
                          renderTr.Sample(frames[1], frames[2], 0.5F, handoffSample),
                      "Tier1-2: render Prepare/Sample(f1, f2) after SyncTemporalHistoryFrom succeeds");
                Sm3dlPicaPreparedVisualTransition coldTr;
                coldTr.SetOptions(opts);
                Check(coldTr.Prepare(frames[1], frames[2]) &&
                          coldTr.Sample(frames[1], frames[2], 0.5F, coldSample),
                      "Tier1-2: cold Prepare/Sample(f1, f2) succeeds");
                bool handoffExact = handoffSample.Draws.size() == coldSample.Draws.size();
                for (size_t d = 0U; handoffExact && d < handoffSample.Draws.size(); ++d) {
                    const auto& a = handoffSample.Draws[d];
                    const auto& b = coldSample.Draws[d];
                    handoffExact = a.VertexUniforms.has_value() == b.VertexUniforms.has_value() &&
                                   (!a.VertexUniforms.has_value() ||
                                    std::memcmp(a.VertexUniforms->Floats.data(), b.VertexUniforms->Floats.data(),
                                                sizeof(a.VertexUniforms->Floats)) == 0);
                }
                Check(handoffExact,
                      "Tier1-2: SyncTemporalHistoryFrom particle/structural cache handoff is bit-identical");
            }

            // Delayed perspective discovery (vert 0 has clipW == 1.0, vert 1 has clipW != 1.0 with same a0Idx)
            // and ModeFlags invalidation on carry_particles toggle.
            {
                Sm3dlPicaVisualFrame dPrev, dCur;
                dPrev.Sequence = 24200U;
                dCur.Sequence = 24201U;
                dPrev.TopTransfer.InputPhysicalAddress = kTier1TopColor;
                dCur.TopTransfer.InputPhysicalAddress = kTier1TopColor;
                for (uint32_t i = 0U; i < 3U; ++i) {
                    dPrev.Draws.push_back(makeDonor(800U + i, i, views[0]));
                    dCur.Draws.push_back(makeDonor(810U + i, i, views[1]));
                }
                // Particle 0 has tz = -1.0 in view space so vert 0 (z=0) gives clipW = +1.0,
                // while vert 1 (z=-50) gives clipW = +51.0 (same a0Idx = 0).
                const Rows3 nearPlaneMat{{{1.0F, 0.0F, 0.0F, 0.0F},
                                          {0.0F, 1.0F, 0.0F, 0.0F},
                                          {0.0F, 0.0F, 1.0F, -1.0F}}};
                dCur.Draws.push_back(makeSpbd(820U, 0x24300000U, {nearPlaneMat}, false, true));

                Sm3dlPicaPreparedVisualTransition modeTr;
                modeTr.SetOptions(opts);
                SetSm3dlPicaVisualCarryParticlesOverride(0);
                Check(modeTr.Prepare(dPrev, dCur) && modeTr.UnmatchedStats().CarriedCurrent == 0U,
                      "Tier1-2: carry_particles=0 leaves delayed-perspective SPBD batch uncarried");
                SetSm3dlPicaVisualCarryParticlesOverride(1);
                Check(modeTr.Prepare(dPrev, dCur) && modeTr.UnmatchedStats().CarriedCurrent == 1U,
                      "Tier1-2: toggling carry_particles=1 invalidates cache and detects delayed clipW!=1");
            }
        }

        SetSm3dlPicaVisualCarryCameraRowsOverride(-1);
        SetSm3dlPicaVisualCarryParticlesOverride(-1);
        SetSm3dlPicaVisualRigidMatrixBlendOverride(-1);
        SetSm3dlPicaVisualWeakPairPolicy(-1);
        SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
    }

}

#if defined(__GNUC__)
__attribute__((noinline))
#endif
void RunWeakPairsSectionD(const Kind& model, const Kind& particle, const Kind& stencil, const Kind& flat) {
    (void)model; (void)particle; (void)stencil; (void)flat;
    // Wave 24B: Zero-visual-compromise CPU optimization tests:
    //  1) Full, partial, negative (provenCount==0), and nonlinear tex-scroll memoization.
    //  2) Non-top-target (offscreen / shadow map) exact vertex float delta masks & cached indexed reads.
    //  3) Particle world-slot carry cache reuse & ViewInv invalidation & MatchParticleSceneProjection HUD rejection.
    //  4) 6-bit fragment uniform diff mask + NEON FogLut/Lighting exactness + -0.0f endpoint preservation.
    //  5) PairGroupByPlace compensated rigid diagonal fast-path vs swapped pair & shifted sequence.
    //  6) TemporalHistoryEpoch monotonic advance & SyncTemporalHistoryFrom dedup idempotency.
    {
        SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
        SetSm3dlPicaVisualWeakPairPolicy(1);
        SetSm3dlPicaVisualRigidMatrixBlendOverride(1);
        SetSm3dlPicaVisualCarryCameraRowsOverride(1);
        SetSm3dlPicaVisualCarryParticlesOverride(1);

        const auto f1 = [](uint32_t op, uint32_t dst, uint32_t src1, uint32_t src2, uint32_t swiz) -> uint32_t {
            return (op << 26U) | (dst << 21U) | (src1 << 12U) | (src2 << 7U) | swiz;
        };
        const auto swizDesc = [](uint32_t mask) -> uint32_t {
            return (mask & 0xFU) | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
        };
        constexpr uint32_t kOpAdd = 0x00U;
        constexpr uint32_t kOpDp4 = 0x02U;
        constexpr uint32_t kOpMax = 0x06U;
        constexpr uint32_t kOpMul = 0x08U;
        constexpr uint32_t kOpEnd = 0x22U;
        constexpr uint32_t kTopAddr = 0x14100000U;
        constexpr uint32_t kOffscreenAddr = 0x14280000U;

        const auto makeTexProgram = [&](std::vector<uint32_t> words, uint64_t instanceId) {
            auto prog = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            prog->InstanceId = instanceId;
            prog->UsesWorldProjectionRows = true;
            prog->ProgramWords = std::make_shared<std::vector<uint32_t>>(std::move(words));
            prog->SwizzleWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                swizDesc(0xFU), swizDesc(0x8U), swizDesc(0x4U), swizDesc(0x2U), swizDesc(0x1U),
            });
            prog->OutputSemantics.fill({0xFFU, 0xFFU});
            prog->OutputSemantics[0] = {0U, 0U};
            prog->OutputSemantics[1] = {0U, 1U};
            prog->OutputSemantics[2] = {0U, 2U};
            prog->OutputSemantics[3] = {0U, 3U};
            prog->OutputSemantics[12] = {2U, 0U}; // TexCoord0.s
            prog->OutputSemantics[13] = {2U, 1U}; // TexCoord0.t
            return prog;
        };

        const auto makeTexDraw = [&](const std::shared_ptr<Sm3dlPicaTemporalVertexProgram>& prog,
                                     uint64_t vkey, uint32_t fbAddr,
                                     std::array<float, 4> c12, std::array<float, 4> c13) {
            Sm3dlPicaVulkanDrawPlan plan;
            plan.SubmissionId = 24001U;
            plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
            plan.Composition.TemporalIdentity = {241U, 242U, 243U, 1U, 1U};
            plan.VertexShader.StateKey = vkey;
            plan.FragmentShader.StateKey = 0x24B00001ULL;
            plan.VertexShader.TemporalProgram = prog;
            plan.State.Framebuffer.ColorPhysicalAddress = fbAddr;
            plan.State.Framebuffer.DepthPhysicalAddress = fbAddr + 0x100000U;
            plan.State.Framebuffer.Width = 240U;
            plan.State.Framebuffer.Height = 400U;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = 200.0F;
            plan.State.Viewport.DepthRange = 1.0F;
            plan.VertexCount = 6U;
            plan.State.Textures[0].Enabled = true;
            plan.State.Textures[0].Type = 0U;
            plan.State.Textures[0].WrapS = 2U; // Repeat
            plan.State.Textures[0].WrapT = 2U; // Repeat
            plan.State.Textures[0].PhysicalAddress = 0x18100000U;
            plan.State.Textures[0].Width = 64U;
            plan.State.Textures[0].Height = 64U;
            auto& f = plan.VertexShader.Uniforms.Floats;
            f[0x56U] = {1.0F, 0.0F, 0.0F, 0.0F};
            f[0x57U] = {0.0F, 1.0F, 0.0F, 0.0F};
            f[0x58U] = {0.0F, 0.0F, -1.0F, 0.0F};
            f[0x59U] = {0.0F, 0.0F, -1.0F, 0.0F};
            f[0x5AU] = {1.0F, 0.0F, 0.0F, 0.0F};
            f[0x5BU] = {0.0F, 1.0F, 0.0F, 0.0F};
            f[0x5CU] = {0.0F, 0.0F, 1.0F, -10.0F};
            f[12U] = c12;
            f[13U] = c13;
            return plan;
        };

        // 24B-1a: Full PureAffineFastHit across consecutive wrapping steps.
        {
            auto prog = makeTexProgram({
                f1(kOpDp4, 0U, 32U + 86U, 0U, 1U),
                f1(kOpDp4, 0U, 32U + 87U, 0U, 2U),
                f1(kOpDp4, 0U, 32U + 88U, 0U, 3U),
                f1(kOpDp4, 0U, 32U + 89U, 0U, 4U),
                f1(kOpAdd, 16U, 32U + 12U, 2U, 0U), // r0 = c12 + v2
                f1(kOpMul, 2U, 32U + 13U, 16U, 0U), // o2 = c13 * r0
                kOpEnd << 26U,
            }, 0x24B01001ULL);
            Sm3dlPicaVisualFrame f0, f1Frame, f2Frame;
            f0.Sequence = 24500U; f1Frame.Sequence = 24501U; f2Frame.Sequence = 24502U;
            f0.TopTransfer.InputPhysicalAddress = kTopAddr;
            f1Frame.TopTransfer.InputPhysicalAddress = kTopAddr;
            f2Frame.TopTransfer.InputPhysicalAddress = kTopAddr;
            f0.Draws.push_back(makeTexDraw(prog, 0x24B10001ULL, kTopAddr, {0.90F, 0.0F, 0.0F, 0.0F}, {1.0F, 1.0F, 1.0F, 1.0F}));
            f1Frame.Draws.push_back(makeTexDraw(prog, 0x24B10001ULL, kTopAddr, {0.10F, 0.0F, 0.0F, 0.0F}, {1.0F, 1.0F, 1.0F, 1.0F}));
            f2Frame.Draws.push_back(makeTexDraw(prog, 0x24B10001ULL, kTopAddr, {0.95F, 0.0F, 0.0F, 0.0F}, {1.0F, 1.0F, 1.0F, 1.0F}));
            // Step 3 wraps 0.95 -> 0.05 on a guaranteed cache HIT.
            Sm3dlPicaVisualFrame f3Frame = f2Frame;
            f3Frame.Sequence = 24503U;
            f3Frame.Draws[0].VertexShader.Uniforms.Floats[12U] = {0.05F, 0.0F, 0.0F, 0.0F};

            Sm3dlPicaPreparedVisualTransition tr;
            Sm3dlPicaVisualFrameViewSample s1, s2;
            Check(tr.Prepare(f0, f1Frame) && tr.Sample(f0, f1Frame, 0.5F, s1),
                  "Wave 24B-1a: miss transition prepares and samples");
            Check(s1.Draws[0].VertexUniforms.has_value() &&
                      Near(s1.Draws[0].VertexUniforms->Floats[12U][0], 1.00F, 1.0e-3F),
                  "Wave 24B-1a: miss step unwraps 0.90->0.10 to 1.00");
            Check(tr.Prepare(f2Frame, f3Frame) && tr.Sample(f2Frame, f3Frame, 0.5F, s2),
                  "Wave 24B-1a: PureAffineFastHit step prepares and samples");
            Check(s2.Draws[0].VertexUniforms.has_value() &&
                      Near(s2.Draws[0].VertexUniforms->Floats[12U][0], 1.00F, 1.0e-3F),
                  "Wave 24B-1a: PureAffineFastHit step unwraps 0.95->0.05 to 1.00 without CPU shader eval");
        }

        // 24B-1b: Negative (provenCount==0) and Partial (provenCount < changedCount) memoization.
        {
            // o2.x = c12.x * v2.x (vertex-dependent -> NOT proven);
            // o2.y = v2.y + c12.y (additive scroll -> proven!).
            auto partialProg = makeTexProgram({
                f1(kOpDp4, 0U, 32U + 86U, 0U, 1U),
                f1(kOpDp4, 0U, 32U + 87U, 0U, 2U),
                f1(kOpDp4, 0U, 32U + 88U, 0U, 3U),
                f1(kOpDp4, 0U, 32U + 89U, 0U, 4U),
                f1(kOpMul, 2U, 32U + 12U, 2U, 1U), // o2.x = c12.x * v2.x
                f1(kOpAdd, 2U, 32U + 12U, 2U, 2U), // o2.y = c12.y + v2.y
                kOpEnd << 26U,
            }, 0x24B01002ULL);

            // Negative case: ONLY c12.x changes (provenCount == 0).
            Sm3dlPicaVisualFrame n0, n1, n2;
            n0.Sequence = 24510U; n1.Sequence = 24511U; n2.Sequence = 24512U;
            n0.TopTransfer.InputPhysicalAddress = kTopAddr;
            n1.TopTransfer.InputPhysicalAddress = kTopAddr;
            n2.TopTransfer.InputPhysicalAddress = kTopAddr;
            n0.Draws.push_back(makeTexDraw(partialProg, 0x24B10002ULL, kTopAddr, {0.90F, 0.25F, 0.0F, 0.0F}, {}));
            n1.Draws.push_back(makeTexDraw(partialProg, 0x24B10002ULL, kTopAddr, {0.10F, 0.25F, 0.0F, 0.0F}, {}));
            n2.Draws.push_back(makeTexDraw(partialProg, 0x24B10002ULL, kTopAddr, {0.95F, 0.25F, 0.0F, 0.0F}, {}));
            Sm3dlPicaVisualFrame n3 = n2;
            n3.Sequence = 24513U;
            n3.Draws[0].VertexShader.Uniforms.Floats[12U][0] = 0.05F;
            Sm3dlPicaPreparedVisualTransition tr;
            Sm3dlPicaVisualFrameViewSample sNeg1, sNeg2;
            Check(tr.Prepare(n0, n1) && tr.Sample(n0, n1, 0.5F, sNeg1) &&
                      tr.Prepare(n2, n3) && tr.Sample(n2, n3, 0.5F, sNeg2),
                  "Wave 24B-1b: negative tex-scroll memo miss & hit sample cleanly");
            Check(sNeg1.Draws[0].VertexUniforms.has_value() &&
                      Near(sNeg1.Draws[0].VertexUniforms->Floats[12U][0], 0.50F, 1.0e-3F) &&
                      sNeg2.Draws[0].VertexUniforms.has_value() &&
                      Near(sNeg2.Draws[0].VertexUniforms->Floats[12U][0], 0.50F, 1.0e-3F),
                  "Wave 24B-1b: negative provenCount==0 memo keeps linear midpoint (no wrap) on both miss and hit");

            // Partial case: BOTH c12.x (vertex-dependent) and c12.y (additive scroll) change.
            Sm3dlPicaVisualFrame p0, p1, p2, p3;
            p0.Sequence = 24520U; p1.Sequence = 24521U; p2.Sequence = 24522U; p3.Sequence = 24523U;
            p0.TopTransfer.InputPhysicalAddress = kTopAddr;
            p1.TopTransfer.InputPhysicalAddress = kTopAddr;
            p2.TopTransfer.InputPhysicalAddress = kTopAddr;
            p3.TopTransfer.InputPhysicalAddress = kTopAddr;
            p0.Draws.push_back(makeTexDraw(partialProg, 0x24B10002ULL, kTopAddr, {0.90F, 0.90F, 0.0F, 0.0F}, {}));
            p1.Draws.push_back(makeTexDraw(partialProg, 0x24B10002ULL, kTopAddr, {0.10F, 0.10F, 0.0F, 0.0F}, {}));
            p2.Draws.push_back(makeTexDraw(partialProg, 0x24B10002ULL, kTopAddr, {0.95F, 0.95F, 0.0F, 0.0F}, {}));
            p3.Draws.push_back(makeTexDraw(partialProg, 0x24B10002ULL, kTopAddr, {0.05F, 0.05F, 0.0F, 0.0F}, {}));
            Sm3dlPicaVisualFrameViewSample sPart1, sPart2;
            Check(tr.Prepare(p0, p1) && tr.Sample(p0, p1, 0.5F, sPart1) &&
                      tr.Prepare(p2, p3) && tr.Sample(p2, p3, 0.5F, sPart2),
                  "Wave 24B-1b: partial tex-scroll memo miss & hit sample cleanly");
            Check(sPart1.Draws[0].VertexUniforms.has_value() &&
                      Near(sPart1.Draws[0].VertexUniforms->Floats[12U][0], 0.50F, 1.0e-3F) &&
                      Near(sPart1.Draws[0].VertexUniforms->Floats[12U][1], 1.00F, 1.0e-3F) &&
                      sPart2.Draws[0].VertexUniforms.has_value() &&
                      Near(sPart2.Draws[0].VertexUniforms->Floats[12U][0], 0.50F, 1.0e-3F) &&
                      Near(sPart2.Draws[0].VertexUniforms->Floats[12U][1], 1.00F, 1.0e-3F),
                  "Wave 24B-1b: partial memo keeps c12.x linear (0.50) while unwrapping c12.y (1.00) on miss & hit");
        }

        // 24B-1c: Nonlinear op (MAX) refuses PureAffineFastHit so slope changes across clamp are caught.
        {
            // o2.x = max(c12.x, c13.x) where c13.x = 0.5: linear slope=1 for x>0.5, non-constant across 0.5!
            auto nlProg = makeTexProgram({
                f1(kOpDp4, 0U, 32U + 86U, 0U, 1U),
                f1(kOpDp4, 0U, 32U + 87U, 0U, 2U),
                f1(kOpDp4, 0U, 32U + 88U, 0U, 3U),
                f1(kOpDp4, 0U, 32U + 89U, 0U, 4U),
                f1(kOpMax, 2U, 32U + 12U, 32U + 13U, 0U), // o2 = max(c12, c13)
                kOpEnd << 26U,
            }, 0x24B01003ULL);
            Sm3dlPicaVisualFrame m0, m1, m2, m3;
            m0.Sequence = 24530U; m1.Sequence = 24531U; m2.Sequence = 24532U; m3.Sequence = 24533U;
            m0.TopTransfer.InputPhysicalAddress = kTopAddr;
            m1.TopTransfer.InputPhysicalAddress = kTopAddr;
            m2.TopTransfer.InputPhysicalAddress = kTopAddr;
            m3.TopTransfer.InputPhysicalAddress = kTopAddr;
            // Step 1: 0.8 -> 1.6 (both > 0.5, +/-0.25 stays > 0.5 so slope=1 is observed on step 1!).
            m0.Draws.push_back(makeTexDraw(nlProg, 0x24B10003ULL, kTopAddr, {0.80F, 0.0F, 0.0F, 0.0F}, {0.50F, 0.0F, 0.0F, 0.0F}));
            m1.Draws.push_back(makeTexDraw(nlProg, 0x24B10003ULL, kTopAddr, {1.60F, 0.0F, 0.0F, 0.0F}, {0.50F, 0.0F, 0.0F, 0.0F}));
            // Step 2: 0.90 -> 0.10 crosses the 0.5 clamp (actual output delta = 0.50 - 0.90 = -0.40 != -0.80!).
            m2.Draws.push_back(makeTexDraw(nlProg, 0x24B10003ULL, kTopAddr, {0.90F, 0.0F, 0.0F, 0.0F}, {0.50F, 0.0F, 0.0F, 0.0F}));
            m3.Draws.push_back(makeTexDraw(nlProg, 0x24B10003ULL, kTopAddr, {0.10F, 0.0F, 0.0F, 0.0F}, {0.50F, 0.0F, 0.0F, 0.0F}));
            Sm3dlPicaPreparedVisualTransition tr;
            Sm3dlPicaVisualFrameViewSample sNl1, sNl2;
            Check(tr.Prepare(m0, m1) && tr.Sample(m0, m1, 0.5F, sNl1) &&
                      tr.Prepare(m2, m3) && tr.Sample(m2, m3, 0.5F, sNl2),
                  "Wave 24B-1c: nonlinear MAX shader prepares and samples");
            Check(sNl2.Draws[0].VertexUniforms.has_value() &&
                      Near(sNl2.Draws[0].VertexUniforms->Floats[12U][0], 0.50F, 1.0e-3F),
                  "Wave 24B-1c: nonlinear MAX shader refuses PureAffineFastHit and does not false-unwrap across clamp");
        }

        // 24B-2: Non-top-target (offscreen shadow map) exact delta mask & interpolation equivalence.
        {
            auto offProg = makeTexProgram({
                f1(kOpDp4, 0U, 32U + 86U, 0U, 1U),
                f1(kOpDp4, 0U, 32U + 87U, 0U, 2U),
                f1(kOpDp4, 0U, 32U + 88U, 0U, 3U),
                f1(kOpDp4, 0U, 32U + 89U, 0U, 4U),
                kOpEnd << 26U,
            }, 0x24B01004ULL);
            Sm3dlPicaVisualFrame o0, o1;
            o0.Sequence = 24540U; o1.Sequence = 24541U;
            o0.TopTransfer.InputPhysicalAddress = kTopAddr;
            o1.TopTransfer.InputPhysicalAddress = kTopAddr;
            auto d0 = makeTexDraw(offProg, 0x24B10004ULL, kOffscreenAddr, {0.0F, 0.0F, 0.0F, 0.0F}, {});
            auto d1 = d0;
            d0.VertexShader.Uniforms.Floats[0x5AU][3] = 10.0F;
            d1.VertexShader.Uniforms.Floats[0x5AU][3] = 30.0F;
            d0.VertexShader.Uniforms.Floats[20U] = {1.0F, 2.0F, 3.0F, 4.0F};
            d1.VertexShader.Uniforms.Floats[20U] = {1.0F, 2.0F, 3.0F, 4.0F};
            o0.Draws.push_back(d0);
            o1.Draws.push_back(d1);
            Sm3dlPicaPreparedVisualTransition tr;
            Sm3dlPicaVisualFrameViewSample sOff;
            Check(tr.Prepare(o0, o1) && tr.Sample(o0, o1, 0.5F, sOff),
                  "Wave 24B-2: offscreen target transition prepares and samples");
            Check(sOff.Draws[0].VertexUniforms.has_value() &&
                      Near(sOff.Draws[0].VertexUniforms->Floats[0x5AU][3], 20.0F, 1.0e-3F) &&
                      Near(sOff.Draws[0].VertexUniforms->Floats[20U][2], 3.0F, 1.0e-3F),
                  "Wave 24B-2: non-top-target draw computes exact delta mask and interpolates cleanly");
        }

        // 24B-3: Particle carry canonical {0,1,2,3} projection fast-path, HUD 3D icon row-3 rejection,
        // and PrevWorldSlotCache ViewInv invalidation.
        {
            using Rows3 = std::array<std::array<float, 4>, 3>;
            const auto f1Addr = [](uint32_t op, uint32_t dst, uint32_t idx, uint32_t src1, uint32_t src2,
                                   uint32_t desc) -> uint32_t {
                return (op << 26U) | ((dst & 0x1FU) << 21U) | ((idx & 0x3U) << 19U) |
                       ((src1 & 0x7FU) << 12U) | ((src2 & 0x1FU) << 7U) | (desc & 0x7FU);
            };
            const auto mulAffine = [](const Rows3& a, const Rows3& b) -> Rows3 {
                Rows3 out{};
                for (size_t r = 0U; r < 3U; ++r) {
                    for (size_t c = 0U; c < 4U; ++c) {
                        float v = (c == 3U) ? a[r][3] : 0.0F;
                        for (size_t k = 0U; k < 3U; ++k) v += a[r][k] * b[k][c];
                        out[r][c] = v;
                    }
                }
                return out;
            };
            const auto writeRows3 = [](std::array<std::array<float, 4>, 96>& f, size_t base, const Rows3& rows) {
                for (size_t r = 0U; r < 3U; ++r) f[base + r] = rows[r];
            };
            const std::array<std::array<float, 4>, 4> sceneProj{{{0.0F, 2.4142136F, 0.0F, 0.0F},
                                                                 {-1.4485281F, 0.0F, 0.0F, 0.0F},
                                                                 {0.0F, 0.0F, -1.001001F, -10.01001F},
                                                                 {0.0F, 0.0F, -1.0F, 0.0F}}};
            auto donorProg = makeTexProgram({
                f1Addr(0x01U, 16U, 0U, 32U + 0x5AU, 0U, 1U),
                f1Addr(0x01U, 16U, 0U, 32U + 0x5BU, 0U, 2U),
                f1Addr(0x01U, 16U, 0U, 32U + 0x5CU, 0U, 3U),
                f1Addr(0x01U, 0U, 0U, 32U + 0x56U, 16U, 1U),
                f1Addr(0x01U, 0U, 0U, 32U + 0x57U, 16U, 2U),
                f1Addr(0x01U, 0U, 0U, 32U + 0x58U, 16U, 3U),
                f1Addr(0x01U, 0U, 0U, 32U + 0x59U, 16U, 4U),
                kOpEnd << 26U,
            }, 0x24B01008ULL);
            auto canonSpbdProg = makeTexProgram({
                f1Addr(0x12U, 0U, 0U, 0U, 0U, 1U),          // mova a0.x, v0.x
                f1Addr(0x02U, 16U, 1U, 32U + 32U, 1U, 1U),  // dp4 r0.x, c32[a0.x], v1
                f1Addr(0x02U, 16U, 1U, 32U + 33U, 1U, 2U),  // dp4 r0.y, c33[a0.x], v1
                f1Addr(0x02U, 16U, 1U, 32U + 34U, 1U, 3U),  // dp4 r0.z, c34[a0.x], v1
                f1Addr(0x13U, 16U, 0U, 32U + 4U, 0U, 4U),   // r0.w = c4.w
                f1Addr(0x02U, 0U, 0U, 32U + 0U, 16U, 1U),   // o0.x = dot(c0, r0.xyzw)
                f1Addr(0x02U, 0U, 0U, 32U + 1U, 16U, 2U),   // o0.y = dot(c1, r0.xyzw)
                f1Addr(0x02U, 0U, 0U, 32U + 2U, 16U, 3U),   // o0.z = dot(c2, r0.xyzw)
                f1Addr(0x02U, 0U, 0U, 32U + 3U, 16U, 4U),   // o0.w = dot(c3, r0.xyzw)
                kOpEnd << 26U,
            }, 0x24B01009ULL);
            canonSpbdProg->UsesWorldProjectionRows = false;
            canonSpbdProg->UsesAddressRegister = true;

            const auto makeDonor = [&](uint64_t subId, uint32_t idx, const Rows3& viewRows) {
                auto plan = makeTexDraw(donorProg, 0x24B30001ULL, kTopAddr, {}, {});
                plan.SubmissionId = subId;
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
                plan.Composition.TemporalIdentity = {246U + idx, 0x2460U + idx, 0x2470U, 1U, 1U};
                plan.VertexCount = 24U + idx;
                auto& f = plan.VertexShader.Uniforms.Floats;
                for (size_t r = 0U; r < 4U; ++r) f[0x56U + r] = sceneProj[r];
                writeRows3(f, 0x5AU, viewRows);
                return plan;
            };
            const auto makeCanonParticle = [&](uint64_t subId, const std::vector<Rows3>& vms, bool hudIconProj) {
                auto plan = makeTexDraw(canonSpbdProg, 0x24B30002ULL, kTopAddr, {}, {});
                plan.SubmissionId = subId;
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
                plan.Composition.TemporalIdentity = {};
                struct PVert {
                    float a0Idx;
                    float pos[3];
                };
                const size_t count = vms.size();
                Sm3dlPicaVulkanVertexBinding vb;
                vb.Binding = 0U;
                vb.ByteStride = sizeof(PVert);
                vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
                vb.Bytes.resize(count * 6U * sizeof(PVert));
                for (size_t p = 0U; p < count; ++p) {
                    for (size_t q = 0U; q < 6U; ++q) {
                        PVert v{static_cast<float>(p * 5U),
                                {(q % 2U == 0U) ? -0.5F : 0.5F, (q < 2U) ? -0.5F : 0.5F, 0.0F}};
                        std::memcpy(vb.Bytes.data() + (p * 6U + q) * sizeof(PVert), &v, sizeof(PVert));
                    }
                }
                plan.VertexBindings.push_back(std::move(vb));
                plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 1U, 0U});
                plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 4U});
                plan.VertexCount = static_cast<uint32_t>(count * 6U);
                auto& f = plan.VertexShader.Uniforms.Floats;
                for (size_t r = 0U; r < 4U; ++r) f[r] = sceneProj[r];
                if (hudIconProj) {
                    // HUD 3D icon projection: row 3 has two nonzero entries -> rejected immediately.
                    f[3] = {289.706F, -1.0F, 0.0F, 0.0F};
                }
                f[4] = {0.0F, 0.0F, 0.0F, 1.0F};
                for (size_t p = 0U; p < count; ++p) writeRows3(f, 32U + p * 5U, vms[p]);
                return plan;
            };

            const Rows3 v0{{{1.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 1.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 1.0F, -600.0F}}};
            const Rows3 v1{{{1.0F, 0.0F, 0.0F, 20.0F}, {0.0F, 1.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 1.0F, -600.0F}}};
            const Rows3 v1Alt{{{1.0F, 0.0F, 0.0F, 80.0F}, {0.0F, 1.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 1.0F, -600.0F}}};
            const Rows3 v2{{{1.0F, 0.0F, 0.0F, 40.0F}, {0.0F, 1.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 1.0F, -600.0F}}};
            const Rows3 w0{{{10.0F, 0.0F, 0.0F, 10.0F}, {0.0F, 10.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 10.0F, 0.0F}}};
            const Rows3 w0b{{{10.0F, 0.0F, 0.0F, 200.0F}, {0.0F, 10.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 10.0F, 0.0F}}};
            const Rows3 w1{{{10.0F, 0.0F, 0.0F, 30.0F}, {0.0F, 10.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 10.0F, 0.0F}}};
            const Rows3 w2{{{10.0F, 0.0F, 0.0F, 50.0F}, {0.0F, 10.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 10.0F, 0.0F}}};
            const Rows3 w2b{{{10.0F, 0.0F, 0.0F, 220.0F}, {0.0F, 10.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 10.0F, 0.0F}}};

            const auto buildPFrame = [&](uint64_t seq, const Rows3& v, const std::vector<Rows3>& ws, bool hudProj) {
                Sm3dlPicaVisualFrame f;
                f.Sequence = seq;
                f.TopTransfer.InputPhysicalAddress = kTopAddr;
                for (uint32_t i = 0U; i < 3U; ++i) f.Draws.push_back(makeDonor(seq * 10U + i, i, v));
                if (!ws.empty()) {
                    std::vector<Rows3> vms;
                    vms.reserve(ws.size());
                    for (const auto& w : ws) vms.push_back(mulAffine(v, w));
                    f.Draws.push_back(makeCanonParticle(seq * 10U + 9U, vms, hudProj));
                }
                return f;
            };
            const Sm3dlPicaVisualTransitionOptions opts{.ExactStep = true, .CarryUnmatched = true};

            // (a) Unmatched HUD 3D icon projection rejected cleanly (CarriedCurrent == 0).
            {
                const auto h0 = buildPFrame(24600U, v0, {}, true);
                const auto h1 = buildPFrame(24601U, v1, {w1}, true);
                Sm3dlPicaPreparedVisualTransition tr;
                tr.SetOptions(opts);
                Check(tr.Prepare(h0, h1) && tr.UnmatchedStats().CarriedCurrent == 0U,
                      "Wave 24B-3a: unmatched HUD 3D icon projection with 2 nonzero row-3 entries is rejected");
            }

            // (b) Canonical {0,1,2,3} projection accepted + ViewInv invalidation matches cold bit-for-bit.
            {
                // Different particle counts (2 -> 1 -> 2) force unmatched carry & world-slot matching!
                const auto p0 = buildPFrame(24610U, v0, {w0, w0b}, false);
                const auto p1 = buildPFrame(24611U, v1, {w1}, false);
                // Same sequence 24611U as p1, but different camera view v1Alt -> MUST invalidate cached PrevWorldSlot!
                const auto p1AltView = buildPFrame(24611U, v1Alt, {w1}, false);
                const auto p2 = buildPFrame(24612U, v2, {w2, w2b}, false);

                Sm3dlPicaPreparedVisualTransition warmTr, coldTr;
                warmTr.SetOptions(opts);
                coldTr.SetOptions(opts);
                Sm3dlPicaVisualFrameViewSample sStep1, sWarmAlt, sColdAlt;
                Check(warmTr.Prepare(p0, p1) && warmTr.UnmatchedStats().CarriedCurrent == 1U &&
                          warmTr.Sample(p0, p1, 0.5F, sStep1),
                      "Wave 24B-3b: canonical {0,1,2,3} projection particle is carried and sampled");
                // Midpoint of v0(tx=0)->v1(tx=20) and w0(tx=10)->w1(tx=30) => vmMid.tx = 10 + 20 = 30.
                Check(sStep1.Draws.size() > 3U && sStep1.Draws[3U].VertexUniforms.has_value() &&
                          Near(sStep1.Draws[3U].VertexUniforms->Floats[32U][3], 30.0F, 5.0e-2F),
                      "Wave 24B-3b: canonical {0,1,2,3} particle carry interpolates exact V(0.5)*W(0.5)");

                Check(warmTr.Prepare(p1AltView, p2) && warmTr.UnmatchedStats().CarriedCurrent == 1U &&
                          warmTr.Sample(p1AltView, p2, 0.5F, sWarmAlt) &&
                          coldTr.Prepare(p1AltView, p2) && coldTr.Sample(p1AltView, p2, 0.5F, sColdAlt),
                      "Wave 24B-3b: ViewInv-changed step prepares and samples on both warm and cold transitions");
                const bool exactMatch =
                    sWarmAlt.Draws.size() > 3U &&
                    sWarmAlt.Draws.size() == sColdAlt.Draws.size() &&
                    sWarmAlt.Draws[3U].VertexUniforms.has_value() == sColdAlt.Draws[3U].VertexUniforms.has_value() &&
                    (!sWarmAlt.Draws[3U].VertexUniforms.has_value() ||
                     std::memcmp(sWarmAlt.Draws[3U].VertexUniforms->Floats.data(),
                                 sColdAlt.Draws[3U].VertexUniforms->Floats.data(),
                                 sizeof(sWarmAlt.Draws[3U].VertexUniforms->Floats)) == 0);
                Check(exactMatch,
                      "Wave 24B-3b: changing ViewInv on same Sequence invalidates PrevWorldSlotCache cleanly");
            }
        }

        // 24B-4: 6-bit fragment uniform diff mask + NEON FogLut/Lighting + -0.0f endpoint preservation.
        {
            auto fragProg = makeTexProgram({
                f1(kOpDp4, 0U, 32U + 86U, 0U, 1U),
                f1(kOpDp4, 0U, 32U + 87U, 0U, 2U),
                f1(kOpDp4, 0U, 32U + 88U, 0U, 3U),
                f1(kOpDp4, 0U, 32U + 89U, 0U, 4U),
                kOpEnd << 26U,
            }, 0x24B01005ULL);
            Sm3dlPicaVisualFrame fg0, fg1;
            fg0.Sequence = 24550U; fg1.Sequence = 24551U;
            fg0.TopTransfer.InputPhysicalAddress = kTopAddr;
            fg1.TopTransfer.InputPhysicalAddress = kTopAddr;

            // Draw 0: FogLut-only change.
            auto fog0 = makeTexDraw(fragProg, 0x24B10005ULL, kTopAddr, {}, {});
            fog0.Composition.TemporalIdentity = {245U, 1U, 1U, 1U, 1U};
            auto fog1 = fog0;
            Sm3dlPicaFragmentUniformState::FogLutArray lutA{}, lutB{};
            for (size_t i = 0U; i < lutA.size(); ++i) {
                lutA[i] = {static_cast<float>(i) * 0.01F, 0.25F};
                lutB[i] = {static_cast<float>(i) * 0.01F + 0.20F, 0.75F};
            }
            fog0.FragmentShader.Uniforms.FogLut = lutA;
            fog1.FragmentShader.Uniforms.FogLut = lutB;

            // Draw 1: Lighting-only change (plus a NaN lane on light 7 to verify non-finite fallback).
            auto lit0 = makeTexDraw(fragProg, 0x24B10005ULL, kTopAddr, {}, {});
            lit0.Composition.TemporalIdentity = {245U, 2U, 1U, 1U, 1U};
            lit0.FragmentShader.Uniforms.LightingRevision = 10U;
            auto lit1 = lit0;
            lit1.FragmentShader.Uniforms.LightingRevision = 11U;
            for (size_t i = 0U; i < 8U; ++i) {
                lit0.FragmentShader.Uniforms.Lighting.Diffuse[i] = {0.2F, 0.4F, 0.6F, 1.0F};
                lit1.FragmentShader.Uniforms.Lighting.Diffuse[i] = {0.6F, 0.8F, 1.0F, 1.0F};
            }
            lit0.FragmentShader.Uniforms.Lighting.Specular0[7][0] = std::numeric_limits<float>::quiet_NaN();
            lit1.FragmentShader.Uniforms.Lighting.Specular0[7][0] = 0.75F;

            // Draw 2: TevConstants changes while FogColor has -0.0f on both endpoints.
            auto tev0 = makeTexDraw(fragProg, 0x24B10005ULL, kTopAddr, {}, {});
            tev0.Composition.TemporalIdentity = {245U, 3U, 1U, 1U, 1U};
            tev0.FragmentShader.Uniforms.TevConstants[0] = {0.0F, 0.0F, 0.0F, 1.0F};
            tev0.FragmentShader.Uniforms.FogColor = {-0.0F, 0.5F, 0.5F, 1.0F};
            auto tev1 = tev0;
            tev1.FragmentShader.Uniforms.TevConstants[0] = {1.0F, 0.0F, 0.0F, 1.0F};

            fg0.Draws = {fog0, lit0, tev0};
            fg1.Draws = {fog1, lit1, tev1};

            Sm3dlPicaPreparedVisualTransition tr;
            Sm3dlPicaVisualTransitionOptions opts;
            opts.ExactStep = false;
            tr.SetOptions(opts);
            Sm3dlPicaVisualFrameViewSample sMid, sEnd0, sEnd1;
            Check(tr.Prepare(fg0, fg1) &&
                      tr.Sample(fg0, fg1, 0.5F, sMid) &&
                      tr.Sample(fg0, fg1, 0.0F, sEnd0) &&
                      tr.Sample(fg0, fg1, 1.0F, sEnd1),
                  "Wave 24B-4: fragment diff mask transitions prepare and sample");
            bool fogOk = sMid.Draws[0].FragmentUniforms.has_value();
            if (fogOk) {
                const auto& lutMid = sMid.Draws[0].FragmentUniforms->FogLut.Values();
                for (size_t i = 0U; i < lutMid.size(); ++i) {
                    if (!Near(lutMid[i][0], static_cast<float>(i) * 0.01F + 0.10F, 1.0e-5F) ||
                        !Near(lutMid[i][1], 0.50F, 1.0e-5F)) {
                        fogOk = false;
                        break;
                    }
                }
            }
            Check(fogOk, "Wave 24B-4: NEON FogLut interpolation matches exact midpoint across all 128 entries");
            const bool litOk =
                sMid.Draws[1].FragmentUniforms.has_value() &&
                Near(sMid.Draws[1].FragmentUniforms->Lighting.Diffuse[3][0], 0.40F, 1.0e-5F) &&
                Near(sMid.Draws[1].FragmentUniforms->Lighting.Diffuse[3][1], 0.60F, 1.0e-5F) &&
                Near(sMid.Draws[1].FragmentUniforms->Lighting.Diffuse[3][2], 0.80F, 1.0e-5F) &&
                Near(sMid.Draws[1].FragmentUniforms->Lighting.Specular0[7][0], 0.75F, 1.0e-5F);
            Check(litOk, "Wave 24B-4: NEON Lighting interpolation hits exact midpoint and preserves NaN fallback");
            const uint32_t fogEnd0Bits = sEnd0.Draws[2].FragmentUniforms.has_value()
                                             ? std::bit_cast<uint32_t>(sEnd0.Draws[2].FragmentUniforms->FogColor[0])
                                             : 0U;
            const uint32_t fogEnd1Bits = sEnd1.Draws[2].FragmentUniforms.has_value()
                                             ? std::bit_cast<uint32_t>(sEnd1.Draws[2].FragmentUniforms->FogColor[0])
                                             : 0U;
            const uint32_t fogMidBits = sMid.Draws[2].FragmentUniforms.has_value()
                                            ? std::bit_cast<uint32_t>(sMid.Draws[2].FragmentUniforms->FogColor[0])
                                            : 1U;
            Check(fogEnd0Bits == 0x80000000U && fogEnd1Bits == 0x80000000U && fogMidBits == 0U,
                  "Wave 24B-4: 6-bit fragment diff mask preserves -0.0f at endpoints and +0.0f at alpha=0.5");
        }

        // 24B-5: PairGroupByPlace compensated rigid diagonal fast-path vs swap cycle & shifted sequence.
        {
            auto rigidProg = makeTexProgram({
                f1(kOpDp4, 0U, 32U + 25U, 0U, 1U),
                f1(kOpDp4, 0U, 32U + 26U, 0U, 2U),
                f1(kOpDp4, 0U, 32U + 27U, 0U, 3U),
                f1(kOpDp4, 0U, 32U + 86U, 0U, 1U),
                f1(kOpDp4, 0U, 32U + 87U, 0U, 2U),
                f1(kOpDp4, 0U, 32U + 88U, 0U, 3U),
                f1(kOpDp4, 0U, 32U + 89U, 0U, 4U),
                kOpEnd << 26U,
            }, 0x24B01006ULL);
            const auto makeRigidInstance = [&](uint64_t subId, float tx, float ty, float tz) {
                Sm3dlPicaVulkanDrawPlan plan;
                plan.SubmissionId = subId;
                plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
                plan.VertexShader.StateKey = 0x24B20001ULL;
                plan.FragmentShader.StateKey = 0x24B20002ULL;
                plan.VertexShader.TemporalProgram = rigidProg;
                plan.State.Framebuffer.ColorPhysicalAddress = kTopAddr;
                plan.State.Framebuffer.DepthPhysicalAddress = kTopAddr + 0x100000U;
                plan.State.Framebuffer.Width = 240U;
                plan.State.Framebuffer.Height = 400U;
                plan.State.Viewport.HalfWidth = 120.0F;
                plan.State.Viewport.HalfHeight = 200.0F;
                plan.State.Viewport.DepthRange = 1.0F;
                plan.VertexCount = 36U;
                auto& f = plan.VertexShader.Uniforms.Floats;
                f[25U] = {1.0F, 0.0F, 0.0F, tx};
                f[26U] = {0.0F, 1.0F, 0.0F, ty};
                f[27U] = {0.0F, 0.0F, 1.0F, tz};
                f[0x56U] = {0.0F, 2.4F, 0.0F, 0.0F};
                f[0x57U] = {-1.4F, 0.0F, 0.0F, 0.0F};
                f[0x58U] = {0.0F, 0.0F, -1.001F, -10.0F};
                f[0x59U] = {0.0F, 0.0F, -1.0F, 0.0F};
                f[0x5AU] = {1.0F, 0.0F, 0.0F, 0.0F};
                f[0x5BU] = {0.0F, 1.0F, 0.0F, 0.0F};
                f[0x5CU] = {0.0F, 0.0F, 1.0F, -500.0F};
                return plan;
            };

            // (a) 12-part rigid moving group (+18, 0, 0) per step (4 < diagCost <= 24, zero deviation).
            {
                Sm3dlPicaVisualFrame r0, r1;
                r0.Sequence = 24560U; r1.Sequence = 24561U;
                r0.TopTransfer.InputPhysicalAddress = kTopAddr;
                r1.TopTransfer.InputPhysicalAddress = kTopAddr;
                for (size_t i = 0U; i < 12U; ++i) {
                    const float baseX = static_cast<float>(i) * 40.0F;
                    r0.Draws.push_back(makeRigidInstance(10U + i, baseX, 0.0F, 0.0F));
                    r1.Draws.push_back(makeRigidInstance(30U + i, baseX + 18.0F, 0.0F, 0.0F));
                }
                Sm3dlPicaPreparedVisualTransition tr;
                Check(tr.Prepare(r0, r1), "Wave 24B-5a: 12-draw rigid moving group prepares");
                bool orderPreserved = true;
                for (size_t i = 0U; i < 12U; ++i) {
                    if (tr.PreviousIndexOf(i) != static_cast<int64_t>(i)) {
                        orderPreserved = false;
                        break;
                    }
                }
                Check(orderPreserved, "Wave 24B-5a: compensated rigid diagonal preserves exact ordinal order");
            }

            // (b) Swapped pair [0, 10] -> [10, 0] (diagCost=10 <= 24, deviation=40 > 1.99 -> MUST re-pair!).
            {
                Sm3dlPicaVisualFrame sw0, sw1;
                sw0.Sequence = 24570U; sw1.Sequence = 24571U;
                sw0.TopTransfer.InputPhysicalAddress = kTopAddr;
                sw1.TopTransfer.InputPhysicalAddress = kTopAddr;
                sw0.Draws.push_back(makeRigidInstance(1U, 0.0F, 0.0F, 0.0F));
                sw0.Draws.push_back(makeRigidInstance(2U, 10.0F, 0.0F, 0.0F));
                sw1.Draws.push_back(makeRigidInstance(3U, 10.0F, 0.0F, 0.0F));
                sw1.Draws.push_back(makeRigidInstance(4U, 0.0F, 0.0F, 0.0F));
                Sm3dlPicaPreparedVisualTransition tr;
                Check(tr.Prepare(sw0, sw1), "Wave 24B-5b: swapped pair prepares");
                Check(tr.PreviousIndexOf(0U) == 1 && tr.PreviousIndexOf(1U) == 0,
                      "Wave 24B-5b: swapped pair [0,10]->[10,0] rejects rigid fast-path and re-pairs");
            }

            // (c) Shifted sequence [0, 30, 60, 90] -> [30, 60, 90, 120] (diagCost=30 > 24 -> MUST re-pair!).
            {
                Sm3dlPicaVisualFrame sh0, sh1;
                sh0.Sequence = 24580U; sh1.Sequence = 24581U;
                sh0.TopTransfer.InputPhysicalAddress = kTopAddr;
                sh1.TopTransfer.InputPhysicalAddress = kTopAddr;
                for (size_t i = 0U; i < 4U; ++i) {
                    sh0.Draws.push_back(makeRigidInstance(10U + i, static_cast<float>(i) * 30.0F, 0.0F, 0.0F));
                    sh1.Draws.push_back(makeRigidInstance(20U + i, static_cast<float>(i + 1U) * 30.0F, 0.0F, 0.0F));
                }
                Sm3dlPicaPreparedVisualTransition tr;
                Check(tr.Prepare(sh0, sh1), "Wave 24B-5c: shifted sequence prepares");
                Check(tr.PreviousIndexOf(0U) == 1 && tr.PreviousIndexOf(1U) == 2 &&
                          tr.PreviousIndexOf(2U) == 3 && tr.PreviousIndexOf(3U) < 0,
                      "Wave 24B-5c: shifted sequence [0,30,60,90]->[30,60,90,120] re-pairs surviving draws");
            }
        }

        // 24B-6: TemporalHistoryEpoch monotonic advance & SyncTemporalHistoryFrom idempotent dedup.
        {
            auto epochProg = makeTexProgram({
                f1(kOpDp4, 0U, 32U + 86U, 0U, 1U),
                f1(kOpDp4, 0U, 32U + 87U, 0U, 2U),
                f1(kOpDp4, 0U, 32U + 88U, 0U, 3U),
                f1(kOpDp4, 0U, 32U + 89U, 0U, 4U),
                kOpEnd << 26U,
            }, 0x24B01007ULL);
            Sm3dlPicaVisualFrame e0, e1, e2;
            e0.Sequence = 24590U; e1.Sequence = 24591U; e2.Sequence = 24592U;
            e0.TopTransfer.InputPhysicalAddress = kTopAddr;
            e1.TopTransfer.InputPhysicalAddress = kTopAddr;
            e2.TopTransfer.InputPhysicalAddress = kTopAddr;
            e0.Draws.push_back(makeTexDraw(epochProg, 0x24B10007ULL, kTopAddr, {}, {}));
            e1.Draws.push_back(makeTexDraw(epochProg, 0x24B10007ULL, kTopAddr, {}, {}));
            e2.Draws.push_back(makeTexDraw(epochProg, 0x24B10007ULL, kTopAddr, {}, {}));
            e1.Draws[0].VertexShader.Uniforms.Floats[0x5AU][3] = 5.0F;
            e2.Draws[0].VertexShader.Uniforms.Floats[0x5AU][3] = 10.0F;

            Sm3dlPicaPreparedVisualTransition asyncTr, renderTr;
            Check(asyncTr.TemporalHistoryEpoch() == 0U && renderTr.TemporalHistoryEpoch() == 0U,
                  "Wave 24B-6: fresh transitions start at TemporalHistoryEpoch == 0");
            Check(asyncTr.Prepare(e0, e1), "Wave 24B-6: first Prepare succeeds");
            const uint64_t ep1 = asyncTr.TemporalHistoryEpoch();
            Check(ep1 > 0U, "Wave 24B-6: Prepare advances TemporalHistoryEpoch");
            renderTr.SyncTemporalHistoryFrom(asyncTr);
            Check(renderTr.TemporalHistoryEpoch() == ep1,
                  "Wave 24B-6: SyncTemporalHistoryFrom adopts source TemporalHistoryEpoch");
            // Second SyncTemporalHistoryFrom with matching epoch must be a fast idempotent no-op.
            renderTr.SyncTemporalHistoryFrom(asyncTr);
            Check(renderTr.TemporalHistoryEpoch() == ep1,
                  "Wave 24B-6: repeated SyncTemporalHistoryFrom preserves TemporalHistoryEpoch");
            Check(renderTr.Prepare(e1, e2), "Wave 24B-6: subsequent Prepare succeeds");
            Check(renderTr.TemporalHistoryEpoch() > ep1,
                  "Wave 24B-6: subsequent Prepare strictly advances TemporalHistoryEpoch");
        }

        // DP3-only normal-matrix col-3 skip: non-uniformly scaled models far from
        // world origin store View * [M^-1 * M^-T | -M^-1 * t] in c3..c5, which
        // the shader only reads via DP3 (ignoring .w). Rotating by 2-4 deg swings
        // c3..c5[:,3] by 230-470u/step and creates >12,000u spread between copies.
        // PairGroupByPlace, MeasurePairMove, and Quiet must skip DP3-only rows so
        // real DP4 transforms (c25..c27) pair and blend smoothly, while rigid DP4
        // view-space shadow volumes on c3..c5 still pair and detect jumps normally.
        {
            using Rows3 = std::array<std::array<float, 4>, 3>;
            constexpr uint32_t kOpDp3 = 0x01U;
            constexpr uint32_t kOpMova = 0x12U;
            const auto enc = [](uint32_t op, uint32_t dst, uint32_t idx, uint32_t src1, uint32_t src2,
                                uint32_t desc) -> uint32_t {
                return (op << 26U) | ((dst & 0x1FU) << 21U) | ((idx & 0x3U) << 19U) |
                       ((src1 & 0x7FU) << 12U) | ((src2 & 0x1FU) << 7U) | (desc & 0x7FU);
            };
            const auto mul3x4 = [](const Rows3& a, const Rows3& b) -> Rows3 {
                Rows3 out{};
                for (size_t r = 0U; r < 3U; ++r) {
                    for (size_t c = 0U; c < 4U; ++c) {
                        float v = (c == 3U) ? a[r][3] : 0.0F;
                        for (size_t k = 0U; k < 3U; ++k) v += a[r][k] * b[k][c];
                        out[r][c] = v;
                    }
                }
                return out;
            };
            const auto makeWorld = [](float tx, float ty, float tz, float yawDeg, float sy) -> Rows3 {
                const float rad = yawDeg * (3.14159265F / 180.0F);
                const float c = std::cos(rad);
                const float s = std::sin(rad);
                return Rows3{{{c, 0.0F, s, tx},
                              {0.0F, sy, 0.0F, ty},
                              {-s, 0.0F, c, tz}}};
            };
            const auto calcNonUniformNormMtx = [&](const Rows3& view, const Rows3& world) -> Rows3 {
                // Models NW4C CalcNormMtx non-uniform path:
                // invW = MTX34Inverse(world) (preserves col3 = -M^-1 * t),
                // trInvW = Transpose3x3(invW) (col3 = 0),
                // normMtx = view * (invW * trInvW).
                const float a00 = world[0][0], a01 = world[0][1], a02 = world[0][2];
                const float a10 = world[1][0], a11 = world[1][1], a12 = world[1][2];
                const float a20 = world[2][0], a21 = world[2][1], a22 = world[2][2];
                const float det = a00 * (a11 * a22 - a12 * a21) -
                                  a01 * (a10 * a22 - a12 * a20) +
                                  a02 * (a10 * a21 - a11 * a20);
                const float invDet = 1.0F / det;
                Rows3 invW{};
                invW[0][0] = (a11 * a22 - a12 * a21) * invDet;
                invW[0][1] = -(a01 * a22 - a02 * a21) * invDet;
                invW[0][2] = (a01 * a12 - a02 * a11) * invDet;
                invW[1][0] = -(a10 * a22 - a12 * a20) * invDet;
                invW[1][1] = (a00 * a22 - a02 * a20) * invDet;
                invW[1][2] = -(a00 * a12 - a02 * a10) * invDet;
                invW[2][0] = (a10 * a21 - a11 * a20) * invDet;
                invW[2][1] = -(a00 * a21 - a01 * a20) * invDet;
                invW[2][2] = (a00 * a11 - a01 * a10) * invDet;
                for (size_t r = 0U; r < 3U; ++r) {
                    invW[r][3] = -(invW[r][0] * world[0][3] +
                                   invW[r][1] * world[1][3] +
                                   invW[r][2] * world[2][3]);
                }
                Rows3 trInvW{};
                for (size_t r = 0U; r < 3U; ++r) {
                    for (size_t c = 0U; c < 3U; ++c) trInvW[r][c] = invW[c][r];
                    trInvW[r][3] = 0.0F;
                }
                return mul3x4(view, mul3x4(invW, trInvW));
            };
            const Rows3 kView{{{1.0F, 0.0F, 0.0F, 3500.0F},
                               {0.0F, 0.8F, 0.6F, -5000.0F},
                               {0.0F, -0.6F, 0.8F, -4000.0F}}};
            const Rows3 kIdentity{{{1.0F, 0.0F, 0.0F, 0.0F},
                                   {0.0F, 1.0F, 0.0F, 0.0F},
                                   {0.0F, 0.0F, 1.0F, 0.0F}}};

            auto skinnedNormProg = makeTexProgram({
                enc(kOpMova, 0U, 0U, 7U, 0U, 0U),
                enc(kOpDp4, 16U, 1U, 32U + 25U, 0U, 1U),
                enc(kOpDp4, 16U, 1U, 32U + 26U, 0U, 2U),
                enc(kOpDp4, 16U, 1U, 32U + 27U, 0U, 3U),
                enc(kOpDp4, 17U, 0U, 32U + 0U, 16U, 1U),
                enc(kOpDp4, 17U, 0U, 32U + 1U, 16U, 2U),
                enc(kOpDp4, 17U, 0U, 32U + 2U, 16U, 3U),
                enc(kOpDp3, 18U, 0U, 32U + 3U, 1U, 1U),
                enc(kOpDp3, 18U, 0U, 32U + 4U, 1U, 2U),
                enc(kOpDp3, 18U, 0U, 32U + 5U, 1U, 3U),
                enc(kOpDp4, 19U, 0U, 32U + 0x5AU, 17U, 1U),
                enc(kOpDp4, 19U, 0U, 32U + 0x5BU, 17U, 2U),
                enc(kOpDp4, 19U, 0U, 32U + 0x5CU, 17U, 3U),
                enc(kOpDp4, 0U, 0U, 32U + 0x56U, 19U, 1U),
                enc(kOpDp4, 0U, 0U, 32U + 0x57U, 19U, 2U),
                enc(kOpDp4, 0U, 0U, 32U + 0x58U, 19U, 3U),
                enc(kOpDp4, 0U, 0U, 32U + 0x59U, 19U, 4U),
                kOpEnd << 26U,
            }, 0x28A01001ULL);
            skinnedNormProg->UsesAddressRegister = true;
            skinnedNormProg->UsesViewRows = true;

            const auto makeSkinnedStencilDraw = [&](uint64_t subId, const Rows3& world, const Rows3& view) {
                Sm3dlPicaVulkanDrawPlan plan;
                plan.SubmissionId = subId;
                plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
                plan.VertexShader.StateKey = 0x28A20001ULL;
                plan.FragmentShader.StateKey = 0x28A20002ULL;
                plan.VertexShader.TemporalProgram = skinnedNormProg;
                plan.State.Framebuffer.ColorPhysicalAddress = kTopAddr;
                plan.State.Framebuffer.DepthPhysicalAddress = kTopAddr + 0x100000U;
                plan.State.Framebuffer.Width = 240U;
                plan.State.Framebuffer.Height = 400U;
                plan.State.Viewport.HalfWidth = 120.0F;
                plan.State.Viewport.HalfHeight = 200.0F;
                plan.State.Viewport.DepthRange = 1.0F;
                plan.State.OutputMerger.Stencil.Enabled = true;
                plan.State.OutputMerger.Stencil.WriteMask = 0xFFU;
                plan.State.OutputMerger.Stencil.DepthFail = Sm3dlPicaStencilAction::IncrementWrap;
                plan.State.VertexInput.AttributeCount = 4U;
                plan.VertexCount = 326U;
                auto& f = plan.VertexShader.Uniforms.Floats;
                const Rows3 normMtx = calcNonUniformNormMtx(view, world);
                for (size_t r = 0U; r < 3U; ++r) {
                    f[0U + r] = kIdentity[r];
                    f[3U + r] = normMtx[r];
                    f[25U + r] = world[r];
                    f[0x5AU + r] = view[r];
                }
                f[0x56U] = {0.0F, 2.4F, 0.0F, 0.0F};
                f[0x57U] = {-1.4F, 0.0F, 0.0F, 0.0F};
                f[0x58U] = {0.0F, 0.0F, -1.001F, -10.0F};
                f[0x59U] = {0.0F, 0.0F, -1.0F, 0.0F};
                return plan;
            };

            // (a) Two identical skinned non-uniform-scale stencil draws turning 4 deg/step
            //     far from origin (c3..c5 col3 swings >470u, spread >12,000u).
            {
                Sm3dlPicaVisualFrame f0, f1, f2;
                f0.Sequence = 28100U; f1.Sequence = 28101U; f2.Sequence = 28102U;
                f0.TopTransfer.InputPhysicalAddress = kTopAddr;
                f1.TopTransfer.InputPhysicalAddress = kTopAddr;
                f2.TopTransfer.InputPhysicalAddress = kTopAddr;
                f0.Draws.push_back(makeSkinnedStencilDraw(1U, makeWorld(-3350.0F, 2100.0F, 5900.0F, 20.0F, 0.4F), kView));
                f0.Draws.push_back(makeSkinnedStencilDraw(2U, makeWorld(-3750.0F, 2100.0F, 6500.0F, 140.0F, 0.4F), kView));
                f1.Draws.push_back(makeSkinnedStencilDraw(3U, makeWorld(-3342.0F, 2100.0F, 5904.0F, 24.0F, 0.4F), kView));
                f1.Draws.push_back(makeSkinnedStencilDraw(4U, makeWorld(-3756.0F, 2100.0F, 6508.0F, 144.0F, 0.4F), kView));
                f2.Draws.push_back(makeSkinnedStencilDraw(5U, makeWorld(-3334.0F, 2100.0F, 5908.0F, 28.0F, 0.4F), kView));
                f2.Draws.push_back(makeSkinnedStencilDraw(6U, makeWorld(-3762.0F, 2100.0F, 6516.0F, 148.0F, 0.4F), kView));

                Sm3dlPicaPreparedVisualTransition tr;
                Sm3dlPicaVisualFrameViewSample sMid;
                Check(tr.Prepare(f0, f1), "DP3-only NormMtx (a): warmup 2-instance transition prepares");
                Check(tr.Prepare(f1, f2) && tr.Sample(f1, f2, 0.5F, sMid),
                      "DP3-only NormMtx (a): turning 2-instance transition prepares and samples");
                Check(tr.PreviousIndexOf(0U) == 0 && tr.PreviousIndexOf(1U) == 1,
                      "DP3-only NormMtx (a): both non-uniform-scale turning instances pair cleanly via c25..c27");
                Check(sMid.Draws.size() == 2U &&
                          sMid.Draws[0].VertexUniforms.has_value() &&
                          sMid.Draws[1].VertexUniforms.has_value() &&
                          Near(sMid.Draws[0].VertexUniforms->Floats[25U][3], -3338.0F, 1.0F) &&
                          Near(sMid.Draws[1].VertexUniforms->Floats[25U][3], -3759.0F, 1.0F),
                      "DP3-only NormMtx (a): both turning instances blend c25..c27 at alpha=0.5 without jump snap");
            }

            // (b) Single solo non-uniform-scale skinned draw at (12550, 12400, 2600) turning
            //     2 deg/step (c3..c5 col3 swings ~447u > kPlaceMaxThreshold).
            {
                Sm3dlPicaVisualFrame s0, s1, s2;
                s0.Sequence = 28110U; s1.Sequence = 28111U; s2.Sequence = 28112U;
                s0.TopTransfer.InputPhysicalAddress = kTopAddr;
                s1.TopTransfer.InputPhysicalAddress = kTopAddr;
                s2.TopTransfer.InputPhysicalAddress = kTopAddr;
                s0.Draws.push_back(makeSkinnedStencilDraw(11U, makeWorld(12550.0F, 12400.0F, 2600.0F, 30.0F, 0.4F), kView));
                s1.Draws.push_back(makeSkinnedStencilDraw(12U, makeWorld(12560.0F, 12400.0F, 2600.0F, 30.0F, 0.4F), kView));
                s2.Draws.push_back(makeSkinnedStencilDraw(13U, makeWorld(12570.0F, 12400.0F, 2600.0F, 32.0F, 0.4F), kView));

                Sm3dlPicaPreparedVisualTransition tr;
                Sm3dlPicaVisualFrameViewSample sMid;
                Check(tr.Prepare(s0, s1), "DP3-only NormMtx (b): solo warmup transition prepares");
                Check(tr.Prepare(s1, s2) && tr.Sample(s1, s2, 0.5F, sMid),
                      "DP3-only NormMtx (b): solo turning transition prepares and samples");
                Check(tr.PreviousIndexOf(0U) == 0 &&
                          sMid.Draws.size() == 1U &&
                          sMid.Draws[0].VertexUniforms.has_value() &&
                          Near(sMid.Draws[0].VertexUniforms->Floats[25U][3], 12565.0F, 1.0F),
                      "DP3-only NormMtx (b): solo turning draw ignores DP3-only c3..c5 col3 swing and blends smoothly");
            }

            // (c) Positive guard: rigid view-space shadow volumes whose shader reads c3..c5
            //     via DP4 (never c25+) still pair by c3..c5 across order swaps and still
            //     detect genuine teleports on c3..c5.
            {
                auto dp4C3C5Prog = makeTexProgram({
                    enc(kOpDp4, 16U, 0U, 32U + 3U, 0U, 1U),
                    enc(kOpDp4, 16U, 0U, 32U + 4U, 0U, 2U),
                    enc(kOpDp4, 16U, 0U, 32U + 5U, 0U, 3U),
                    enc(kOpDp4, 0U, 0U, 32U + 0x56U, 16U, 1U),
                    enc(kOpDp4, 0U, 0U, 32U + 0x57U, 16U, 2U),
                    enc(kOpDp4, 0U, 0U, 32U + 0x58U, 16U, 3U),
                    enc(kOpDp4, 0U, 0U, 32U + 0x59U, 16U, 4U),
                    kOpEnd << 26U,
                }, 0x28A01002ULL);
                const auto makeRigidShadow = [&](uint64_t subId, float tx, float ty, float tz) {
                    Sm3dlPicaVulkanDrawPlan plan;
                    plan.SubmissionId = subId;
                    plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                    plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
                    plan.VertexShader.StateKey = 0x28A20003ULL;
                    plan.FragmentShader.StateKey = 0x28A20004ULL;
                    plan.VertexShader.TemporalProgram = dp4C3C5Prog;
                    plan.State.Framebuffer.ColorPhysicalAddress = kTopAddr;
                    plan.State.Framebuffer.DepthPhysicalAddress = kTopAddr + 0x100000U;
                    plan.State.Framebuffer.Width = 240U;
                    plan.State.Framebuffer.Height = 400U;
                    plan.State.Viewport.HalfWidth = 120.0F;
                    plan.State.Viewport.HalfHeight = 200.0F;
                    plan.State.Viewport.DepthRange = 1.0F;
                    plan.State.OutputMerger.Stencil.Enabled = true;
                    plan.State.OutputMerger.Stencil.WriteMask = 0xFFU;
                    plan.State.OutputMerger.Stencil.DepthFail = Sm3dlPicaStencilAction::IncrementWrap;
                    plan.VertexCount = 36U;
                    auto& f = plan.VertexShader.Uniforms.Floats;
                    const Rows3 vm = mul3x4(kView, makeWorld(tx, ty, tz, 0.0F, 1.0F));
                    for (size_t r = 0U; r < 3U; ++r) {
                        f[3U + r] = vm[r];
                        f[0x5AU + r] = kView[r];
                    }
                    f[0x56U] = {0.0F, 2.4F, 0.0F, 0.0F};
                    f[0x57U] = {-1.4F, 0.0F, 0.0F, 0.0F};
                    f[0x58U] = {0.0F, 0.0F, -1.001F, -10.0F};
                    f[0x59U] = {0.0F, 0.0F, -1.0F, 0.0F};
                    return plan;
                };

                Sm3dlPicaVisualFrame r0, r1;
                r0.Sequence = 28120U; r1.Sequence = 28121U;
                r0.TopTransfer.InputPhysicalAddress = kTopAddr;
                r1.TopTransfer.InputPhysicalAddress = kTopAddr;
                r0.Draws.push_back(makeRigidShadow(21U, 100.0F, 0.0F, 0.0F));
                r0.Draws.push_back(makeRigidShadow(22U, 300.0F, 0.0F, 0.0F));
                r1.Draws.push_back(makeRigidShadow(23U, 308.0F, 0.0F, 0.0F));
                r1.Draws.push_back(makeRigidShadow(24U, 106.0F, 0.0F, 0.0F));
                Sm3dlPicaPreparedVisualTransition trSwap;
                Check(trSwap.Prepare(r0, r1), "DP3-only NormMtx (c): DP4 c3..c5 swapped shadows prepare");
                Check(trSwap.PreviousIndexOf(0U) == 1 && trSwap.PreviousIndexOf(1U) == 0,
                      "DP3-only NormMtx (c): rigid DP4 c3..c5 shadow volumes still re-pair cleanly");

                // Real 400u teleport on DP4 c3..c5 must still be flagged as a jump (snapped to cur).
                Sm3dlPicaVisualFrame j0, j1, j2;
                j0.Sequence = 28130U; j1.Sequence = 28131U; j2.Sequence = 28132U;
                j0.TopTransfer.InputPhysicalAddress = kTopAddr;
                j1.TopTransfer.InputPhysicalAddress = kTopAddr;
                j2.TopTransfer.InputPhysicalAddress = kTopAddr;
                j0.Draws.push_back(makeRigidShadow(31U, 100.0F, 0.0F, 0.0F));
                j1.Draws.push_back(makeRigidShadow(32U, 104.0F, 0.0F, 0.0F));
                j2.Draws.push_back(makeRigidShadow(33U, 520.0F, 0.0F, 0.0F));
                Sm3dlPicaPreparedVisualTransition trJump;
                Sm3dlPicaVisualFrameViewSample sJump;
                Check(trJump.Prepare(j0, j1) && trJump.Prepare(j1, j2) && trJump.Sample(j1, j2, 0.5F, sJump),
                      "DP3-only NormMtx (c): DP4 c3..c5 teleport transition prepares and samples");
                const float curC3X = j2.Draws[0].VertexShader.Uniforms.Floats[3U][3];
                const float sampledC3X = sJump.Draws[0].VertexUniforms.has_value()
                                             ? sJump.Draws[0].VertexUniforms->Floats[3U][3]
                                             : curC3X;
                Check(Near(sampledC3X, curC3X, 1.0e-2F),
                      "DP3-only NormMtx (c): genuine DP4 c3..c5 teleport still triggers jump snap");
            }
        }

        // --- Wave 32A: Non-NW4C rigid texture-swap strong blending, bounded final-tier
        //     promotion, 60 Hz AlphaReference interpolation, and uncarried-skip breakdown ---
        {
            const auto makeDp4Inst = [](uint32_t dst, uint32_t cRow, uint32_t src2, uint32_t addr = 0U) -> uint32_t {
                return (0x02U << 26U) | ((dst & 0x1FU) << 21U) | ((addr & 3U) << 19U) |
                       (((32U + cRow) & 0x7FU) << 12U) | ((src2 & 0x1FU) << 7U);
            };
            constexpr uint32_t kTopW32 = 0x18100000U;
            auto makeNonNw4cRigidProg = [&](bool withModelDp4, bool withTransformHook, bool withSkeletonHook) {
                auto prog = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
                prog->UsesWorldProjectionRows = false;
                prog->UsesAddressRegister = withSkeletonHook;
                prog->OutputSemantics[0] = {0U, 0U};
                prog->OutputSemantics[1] = {0U, 1U};
                prog->OutputSemantics[2] = {0U, 2U};
                prog->OutputSemantics[3] = {0U, 3U};
                auto words = std::make_shared<std::vector<uint32_t>>();
                if (withModelDp4) {
                    words->push_back(makeDp4Inst(18U, 8U, 0U));
                    words->push_back(makeDp4Inst(18U, 9U, 0U));
                    words->push_back(makeDp4Inst(18U, 10U, 0U));
                    words->push_back(makeDp4Inst(19U, 4U, 18U));
                    words->push_back(makeDp4Inst(19U, 5U, 18U));
                    words->push_back(makeDp4Inst(19U, 6U, 18U));
                } else {
                    words->push_back(makeDp4Inst(19U, 4U, 0U));
                    words->push_back(makeDp4Inst(19U, 5U, 0U));
                    words->push_back(makeDp4Inst(19U, 6U, 0U));
                }
                words->push_back(makeDp4Inst(0U, 0U, 19U));
                words->push_back(makeDp4Inst(0U, 1U, 19U));
                words->push_back(makeDp4Inst(0U, 2U, 19U));
                words->push_back(makeDp4Inst(0U, 3U, 19U));
                words->push_back(0x21U << 26U);
                prog->ProgramWords = words;
                if (withTransformHook) {
                    prog->Hooks.Transform.Operation =
                        Sm3dl::Renderer::PicaVertexTransformOperation::ModelViewProjection3x4;
                    prog->Hooks.Transform.ProjectionFirstUniform = 0U;
                    prog->Hooks.Transform.ProjectionRowCount = 4U;
                    prog->Hooks.Transform.ViewFirstUniform = 4U;
                    prog->Hooks.Transform.ViewRowCount = 3U;
                    prog->Hooks.Transform.ModelFirstUniform = 8U;
                    prog->Hooks.Transform.ModelRowCount = 3U;
                    prog->Hooks.Transform.PositionInputRegister = 0U;
                    prog->Hooks.Transform.NormalInputRegister = 1U;
                }
                if (withSkeletonHook) {
                    prog->Hooks.Skeleton.Operation =
                        Sm3dl::Renderer::PicaVertexSkeletonOperation::MatrixPalette3x4;
                    prog->Hooks.Skeleton.EnableBooleanUniform = 1U;
                    prog->Hooks.Skeleton.MultipleInfluenceBooleanUniform = 2U;
                    prog->Hooks.Skeleton.PaletteFirstUniform = 20U;
                    prog->Hooks.Skeleton.RowsPerMatrix = 3U;
                    prog->Hooks.Skeleton.BoneIndexInputRegister = 2U;
                    prog->Hooks.Skeleton.BoneWeightInputRegister = 3U;
                    prog->Hooks.Skeleton.MaximumInfluences = 2U;
                }
                return prog;
            };
            auto makeNonNw4cRigidDraw = [&](const std::shared_ptr<Sm3dlPicaTemporalVertexProgram>& prog,
                                            uint64_t subId, uint64_t vkey, uint32_t vboAddr, uint32_t vtxOffset,
                                            uint32_t texAddr, float tx, float camX, uint16_t boolMask = 0U) {
                Sm3dlPicaVulkanDrawPlan d{};
                d.SubmissionId = subId;
                d.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                d.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
                d.VertexShader.StateKey = vkey;
                d.FragmentShader.StateKey = 0x32A0F001ULL;
                d.VertexShader.TemporalProgram = prog;
                d.VertexShader.Uniforms.BooleanMask = boolMask;
                d.State.Framebuffer.ColorPhysicalAddress = kTopW32;
                d.State.Framebuffer.DepthPhysicalAddress = kTopW32 + 0x100000U;
                d.State.Framebuffer.Width = 240U;
                d.State.Framebuffer.Height = 400U;
                d.State.Viewport.HalfWidth = 120.0F;
                d.State.Viewport.HalfHeight = 200.0F;
                d.State.Viewport.DepthRange = 1.0F;
                d.State.OutputMerger.Depth.TestEnabled = true;
                d.State.OutputMerger.Depth.WriteEnabled = true;
                d.State.VertexInput.AttributeCount = 4U;
                d.State.VertexInput.PhysicalBaseAddress = vboAddr;
                d.State.VertexInput.VertexOffset = vtxOffset;
                d.State.VertexInput.Loaders[0].PhysicalAddress = vboAddr;
                d.State.VertexInput.Loaders[0].ByteStride = 12U;
                d.State.VertexInput.Loaders[0].ComponentCount = 1U;
                d.State.Textures[0].Enabled = true;
                d.State.Textures[0].PhysicalAddress = texAddr;
                d.State.Textures[0].Width = 64U;
                d.State.Textures[0].Height = 64U;
                Sm3dlPicaVulkanTextureBinding tb{};
                tb.Slot = 0U;
                tb.State = d.State.Textures[0];
                d.Textures.push_back(tb);
                d.VertexCount = 48U;
                auto& f = d.VertexShader.Uniforms.Floats;
                f[0] = {0.0F, 2.4142F, 0.0F, 0.0F};
                f[1] = {-1.4485F, 0.0F, 0.0F, 0.0F};
                f[2] = {0.0F, 0.0F, -1.001F, -0.2F};
                f[3] = {0.0F, 0.0F, -1.0F, 0.0F};
                // View matrix at c4..c6 (camera at camX, looking down -Z from z=500 -> view translation -camX, 0, -500)
                f[4] = {1.0F, 0.0F, 0.0F, -camX};
                f[5] = {0.0F, 1.0F, 0.0F, 0.0F};
                f[6] = {0.0F, 0.0F, 1.0F, -500.0F};
                // Model matrix at c8..c10
                f[8] = {1.0F, 0.0F, 0.0F, tx};
                f[9] = {0.0F, 1.0F, 0.0F, 0.0F};
                f[10] = {0.0F, 0.0F, 1.0F, 0.0F};
                return d;
            };

            SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
            SetSm3dlPicaVisualWeakPairPolicy(1);

            // (a) Rigid non-NW4C texture-swap strong blend vs unequal-cardinality & active-skinning & jump vetoes.
            {
                auto rigidProg = makeNonNw4cRigidProg(true, true, false);
                auto skelProg = makeNonNw4cRigidProg(true, true, true);
                auto noModelProg = makeNonNw4cRigidProg(false, true, false);

                // (a1) Equal-cardinality rigid texture swap blends model tx smoothly (10 -> 30 => 20 at 0.5).
                Sm3dlPicaVisualFrame p, c;
                p.Sequence = 32001U; c.Sequence = 32002U;
                p.TopTransfer.InputPhysicalAddress = kTopW32;
                c.TopTransfer.InputPhysicalAddress = kTopW32;
                p.Draws.push_back(makeNonNw4cRigidDraw(rigidProg, 1U, 0x32A00101ULL, 0x16001000U, 0U, 0x17001000U, 10.0F, 0.0F));
                c.Draws.push_back(makeNonNw4cRigidDraw(rigidProg, 2U, 0x32A00101ULL, 0x16001000U, 0U, 0x17002000U, 30.0F, 4.0F));
                Sm3dlPicaPreparedVisualTransition tr;
                Sm3dlPicaVisualFrameViewSample sample;
                Check(tr.Prepare(p, c) && tr.Sample(p, c, 0.5F, sample), "Wave 32A (a1): rigid tex-swap prepares/samples");
                uint8_t kind = 0xFFU;
                Check(tr.PreviousIndexOf(0U, &kind) == 0 && kind == 2U, "Wave 32A (a1): matched as StructuralOrdinal");
                Check(sample.Draws[0].VertexUniforms.has_value() &&
                          Near(sample.Draws[0].VertexUniforms->Floats[8U][3], 20.0F, 0.1F),
                      "Wave 32A (a1): rigid non-NW4C texture-swap blends model row strongly");

                // (a2) Unequal cardinality (2 -> 1) stays weak (model row snaps to cur 30.0).
                Sm3dlPicaVisualFrame pUnequal = p;
                pUnequal.Draws.push_back(makeNonNw4cRigidDraw(rigidProg, 3U, 0x32A00101ULL, 0x16001000U, 0U, 0x17003000U, 12.0F, 0.0F));
                Sm3dlPicaPreparedVisualTransition trUnequal;
                Sm3dlPicaVisualFrameViewSample sUnequal;
                Check(trUnequal.Prepare(pUnequal, c) && trUnequal.Sample(pUnequal, c, 0.5F, sUnequal),
                      "Wave 32A (a2): unequal cardinality prepares/samples");
                const float unequalTx = sUnequal.Draws[0].VertexUniforms.has_value()
                                            ? sUnequal.Draws[0].VertexUniforms->Floats[8U][3]
                                            : 30.0F;
                Check(Near(unequalTx, 30.0F, 0.1F),
                      "Wave 32A (a2): unequal cardinality non-NW4C texture-swap stays weak");

                // (a3) Active skinned mesh (skeleton enable bool set) stays weak.
                Sm3dlPicaVisualFrame pSkel, cSkel;
                pSkel.Sequence = 32011U; cSkel.Sequence = 32012U;
                pSkel.TopTransfer.InputPhysicalAddress = kTopW32;
                cSkel.TopTransfer.InputPhysicalAddress = kTopW32;
                pSkel.Draws.push_back(makeNonNw4cRigidDraw(skelProg, 4U, 0x32A00102ULL, 0x16002000U, 0U, 0x17001000U, 10.0F, 0.0F, 1U << 1U));
                cSkel.Draws.push_back(makeNonNw4cRigidDraw(skelProg, 5U, 0x32A00102ULL, 0x16002000U, 0U, 0x17002000U, 30.0F, 4.0F, 1U << 1U));
                Sm3dlPicaPreparedVisualTransition trSkel;
                Sm3dlPicaVisualFrameViewSample sSkel;
                Check(trSkel.Prepare(pSkel, cSkel) && trSkel.Sample(pSkel, cSkel, 0.5F, sSkel),
                      "Wave 32A (a3): active skinned tex-swap prepares/samples");
                const float skelTx = sSkel.Draws[0].VertexUniforms.has_value()
                                         ? sSkel.Draws[0].VertexUniforms->Floats[8U][3]
                                         : 30.0F;
                Check(Near(skelTx, 30.0F, 0.1F),
                      "Wave 32A (a3): active skinned non-NW4C tex-swap stays weak");

                // (a4) Shader lacking a DP4 model row stays weak.
                Sm3dlPicaVisualFrame pNoModel, cNoModel;
                pNoModel.Sequence = 32021U; cNoModel.Sequence = 32022U;
                pNoModel.TopTransfer.InputPhysicalAddress = kTopW32;
                cNoModel.TopTransfer.InputPhysicalAddress = kTopW32;
                pNoModel.Draws.push_back(makeNonNw4cRigidDraw(noModelProg, 6U, 0x32A00103ULL, 0x16003000U, 0U, 0x17001000U, 10.0F, 0.0F));
                cNoModel.Draws.push_back(makeNonNw4cRigidDraw(noModelProg, 7U, 0x32A00103ULL, 0x16003000U, 0U, 0x17002000U, 30.0F, 4.0F));
                Sm3dlPicaPreparedVisualTransition trNoModel;
                Sm3dlPicaVisualFrameViewSample sNoModel;
                Check(trNoModel.Prepare(pNoModel, cNoModel) && trNoModel.Sample(pNoModel, cNoModel, 0.5F, sNoModel),
                      "Wave 32A (a4): no-model-DP4 tex-swap prepares/samples");
                const float noModelTx = sNoModel.Draws[0].VertexUniforms.has_value()
                                            ? sNoModel.Draws[0].VertexUniforms->Floats[8U][3]
                                            : 30.0F;
                Check(Near(noModelTx, 30.0F, 0.1F),
                      "Wave 32A (a4): non-NW4C program without DP4 model row stays weak");

                // (a5) Large jump on rigid texture swap is still vetoed by NonNw4cDrawTransformJumps.
                Sm3dlPicaVisualFrame pJump = p, cJump = c;
                pJump.Sequence = 32031U; cJump.Sequence = 32032U;
                cJump.Draws[0].VertexShader.Uniforms.Floats[8U][3] = 500.0F;
                Sm3dlPicaPreparedVisualTransition trJump;
                Sm3dlPicaVisualFrameViewSample sJump;
                Check(trJump.Prepare(pJump, cJump) && trJump.Sample(pJump, cJump, 0.5F, sJump),
                      "Wave 32A (a5): rigid tex-swap jump prepares/samples");
                const float jumpTx = sJump.Draws[0].VertexUniforms.has_value()
                                         ? sJump.Draws[0].VertexUniforms->Floats[8U][3]
                                         : 500.0F;
                Check(Near(jumpTx, 500.0F, 0.1F),
                      "Wave 32A (a5): rigid non-NW4C tex-swap large jump still vetoed");
            }

            // (b) Bounded final-tier promotion on non-NW4C (<= 55u promotes to StrictOrdinal, > 55u does not).
            {
                auto rigidProg = makeNonNw4cRigidProg(true, true, false);
                // Two draws sharing an ambiguous TemporalIdentity are settled out of
                // Strict/Structural/Pipeline tiers and matched exclusively by the final tier.
                Sm3dlPicaVisualFrame p, c;
                p.Sequence = 32101U; c.Sequence = 32102U;
                p.TopTransfer.InputPhysicalAddress = kTopW32;
                c.TopTransfer.InputPhysicalAddress = kTopW32;
                auto dPrevA = makeNonNw4cRigidDraw(rigidProg, 10U, 0x32A00201ULL, 0x16010000U, 0U, 0x17010000U, 500.0F, 500.0F);
                auto dPrevB = makeNonNw4cRigidDraw(rigidProg, 11U, 0x32A00201ULL, 0x16010000U, 0U, 0x17010000U, -500.0F, 500.0F);
                auto dCurA = makeNonNw4cRigidDraw(rigidProg, 12U, 0x32A00201ULL, 0x16010000U, 0U, 0x17010000U, 512.0F, 500.0F);
                auto dCurB = makeNonNw4cRigidDraw(rigidProg, 13U, 0x32A00201ULL, 0x16010000U, 0U, 0x17010000U, -500.0F, 500.0F);
                const Fast::Renderer3ds::PicaTemporalIdentity sharedId{1U, 1001U, 1U, 0U, 1U};
                dPrevA.Composition.TemporalIdentity = sharedId;
                dPrevB.Composition.TemporalIdentity = sharedId;
                dCurA.Composition.TemporalIdentity = sharedId;
                dCurB.Composition.TemporalIdentity = sharedId;
                p.Draws = {dPrevA, dPrevB};
                c.Draws = {dCurA, dCurB};
                Sm3dlPicaPreparedVisualTransition trProm;
                Sm3dlPicaVisualFrameViewSample sProm;
                Check(trProm.Prepare(p, c) && trProm.Sample(p, c, 0.5F, sProm),
                      "Wave 32A (b1): bounded non-NW4C final-tier prepares/samples");
                uint8_t k0 = 0xFFU;
                Check(trProm.PreviousIndexOf(0U, &k0) == 0 && k0 == 1U,
                      "Wave 32A (b1): bounded non-NW4C final-tier pair promotes to StrictOrdinal");
                Check(sProm.Draws[0].VertexUniforms.has_value() &&
                          Near(sProm.Draws[0].VertexUniforms->Floats[8U][3], 506.0F, 0.1F),
                      "Wave 32A (b1): promoted non-NW4C final-tier pair blends smoothly");

                // Unbounded (> 55u) step in final tier (delta still <= 0.2) must NOT promote.
                Sm3dlPicaVisualFrame pFar = p, cFar = c;
                pFar.Sequence = 32111U; cFar.Sequence = 32112U;
                cFar.Draws[0].VertexShader.Uniforms.Floats[8U][3] = 565.0F; // 65u > 55u
                Sm3dlPicaPreparedVisualTransition trFar;
                Check(trFar.Prepare(pFar, cFar), "Wave 32A (b2): unbounded non-NW4C final-tier prepares");
                uint8_t kFar = 0xFFU;
                const int64_t prevFar = trFar.PreviousIndexOf(0U, &kFar);
                Check(prevFar == 0 && kFar == 2U,
                      "Wave 32A (b2): >55u non-NW4C final-tier pair stays StructuralOrdinal (not promoted)");
            }

            // (c) 60 Hz AlphaReference interpolation on strong pairs (and no-op on control mismatch / weak pair).
            {
                auto rigidProg = makeNonNw4cRigidProg(true, true, false);
                Sm3dlPicaVisualFrame p, c;
                p.Sequence = 32201U; c.Sequence = 32202U;
                p.TopTransfer.InputPhysicalAddress = kTopW32;
                c.TopTransfer.InputPhysicalAddress = kTopW32;
                auto d0 = makeNonNw4cRigidDraw(rigidProg, 20U, 0x32A00301ULL, 0x16020000U, 0U, 0x17020000U, 0.0F, 0.0F);
                auto d1 = makeNonNw4cRigidDraw(rigidProg, 21U, 0x32A00301ULL, 0x16020000U, 0U, 0x17020000U, 0.0F, 0.0F);
                d0.FragmentShader.Uniforms.AlphaReference = 20;
                d0.FragmentShader.Uniforms.FragmentControl = {0U, (20U << 8U) | (6U << 4U) | 1U, 0U, 0U};
                d1.FragmentShader.Uniforms.AlphaReference = 61;
                d1.FragmentShader.Uniforms.FragmentControl = {0U, (61U << 8U) | (6U << 4U) | 1U, 0U, 0U};
                p.Draws.push_back(d0);
                c.Draws.push_back(d1);
                Sm3dlPicaPreparedVisualTransition tr;
                Sm3dlPicaVisualFrameViewSample s;
                Check(tr.Prepare(p, c) && tr.Sample(p, c, 0.5F, s), "Wave 32A (c1): AlphaReference strong pair prepares");
                Check(s.Draws[0].FragmentUniforms.has_value() &&
                          s.Draws[0].FragmentUniforms->AlphaReference == 41 &&
                          ((s.Draws[0].FragmentUniforms->FragmentControl[1] >> 8U) & 0xFFU) == 41U,
                      "Wave 32A (c1): AlphaReference and FragmentControl[1] interpolate rounded at 60 Hz");

                // Mismatched compare function in FragmentControl[1]: must NOT interpolate AlphaReference.
                c.Draws[0].FragmentShader.Uniforms.FragmentControl[1] = (61U << 8U) | (4U << 4U) | 1U;
                Sm3dlPicaPreparedVisualTransition trMis;
                Sm3dlPicaVisualFrameViewSample sMis;
                Check(trMis.Prepare(p, c) && trMis.Sample(p, c, 0.5F, sMis),
                      "Wave 32A (c2): FragmentControl mismatch prepares");
                Check(!sMis.Draws[0].FragmentUniforms.has_value(),
                      "Wave 32A (c2): FragmentControl compare mismatch does not interpolate AlphaReference");

                // Weak pair (different VertexCount -> PipelineOrdinal): must NOT interpolate AlphaReference.
                c.Draws[0].FragmentShader.Uniforms.FragmentControl[1] = (61U << 8U) | (6U << 4U) | 1U;
                c.Draws[0].VertexCount = 96U;
                Sm3dlPicaPreparedVisualTransition trWeak;
                Sm3dlPicaVisualFrameViewSample sWeak;
                Check(trWeak.Prepare(p, c) && trWeak.Sample(p, c, 0.5F, sWeak),
                      "Wave 32A (c3): weak pair AlphaReference prepares");
                Check(!sWeak.Draws[0].FragmentUniforms.has_value(),
                      "Wave 32A (c3): weak pair does not interpolate AlphaReference");
            }

            // (d) Split uncarried draw counters in Sm3dlPicaVisualUnmatchedStats.
            {
                SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
                auto worldProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
                worldProg->UsesWorldProjectionRows = true;
                worldProg->Hooks.Transform.Operation =
                    Sm3dl::Renderer::PicaVertexTransformOperation::ModelViewProjection3x4;
                worldProg->Hooks.Transform.ProjectionFirstUniform = 0x56U;
                worldProg->Hooks.Transform.ProjectionRowCount = 4U;
                worldProg->Hooks.Transform.ViewFirstUniform = 0x5AU;
                worldProg->Hooks.Transform.ViewRowCount = 3U;
                worldProg->Hooks.Transform.ModelFirstUniform = 0U;
                worldProg->Hooks.Transform.ModelRowCount = 3U;
                worldProg->Hooks.Transform.PositionInputRegister = 0U;
                worldProg->Hooks.Transform.NormalInputRegister = 1U;

                auto skinnedWorldProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>(*worldProg);
                skinnedWorldProg->UsesAddressRegister = true;

                auto noLayoutWorldProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
                noLayoutWorldProg->UsesWorldProjectionRows = false;

                auto makeNw4cBase = [&](const std::shared_ptr<Sm3dlPicaTemporalVertexProgram>& prog,
                                        uint64_t subId, uint64_t vkey, uint64_t fkey, float camX) {
                    Sm3dlPicaVulkanDrawPlan d{};
                    d.SubmissionId = subId;
                    d.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                    d.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
                    d.VertexShader.StateKey = vkey;
                    d.FragmentShader.StateKey = fkey;
                    d.VertexShader.TemporalProgram = prog;
                    d.State.Framebuffer.ColorPhysicalAddress = kTopW32;
                    d.State.Framebuffer.DepthPhysicalAddress = kTopW32 + 0x100000U;
                    d.State.Framebuffer.Width = 240U;
                    d.State.Framebuffer.Height = 400U;
                    d.State.Viewport.HalfWidth = 120.0F;
                    d.State.Viewport.HalfHeight = 200.0F;
                    d.State.Viewport.DepthRange = 1.0F;
                    d.State.OutputMerger.Depth.TestEnabled = true;
                    d.State.OutputMerger.Depth.WriteEnabled = true;
                    d.VertexCount = 36U;
                    auto& f = d.VertexShader.Uniforms.Floats;
                    f[0] = {1.0F, 0.0F, 0.0F, 0.0F};
                    f[1] = {0.0F, 1.0F, 0.0F, 0.0F};
                    f[2] = {0.0F, 0.0F, 1.0F, 0.0F};
                    f[0x56U] = {0.0F, 2.4142F, 0.0F, 0.0F};
                    f[0x57U] = {-1.4485F, 0.0F, 0.0F, 0.0F};
                    f[0x58U] = {0.0F, 0.0F, -1.001F, -0.2F};
                    f[0x59U] = {0.0F, 0.0F, -1.0F, 0.0F};
                    f[0x5AU] = {1.0F, 0.0F, 0.0F, -camX};
                    f[0x5BU] = {0.0F, 1.0F, 0.0F, 0.0F};
                    f[0x5CU] = {0.0F, 0.0F, 1.0F, -200.0F};
                    return d;
                };

                Sm3dlPicaVisualTransitionOptions opts{};
                opts.ExactStep = true;
                opts.CarryUnmatched = true;
                Sm3dlPicaPreparedVisualTransition tr;
                tr.SetOptions(opts);

                // Frame 0 -> Frame 1: donor + a blinking draw that vanishes on Frame 1 (records in BlinkHistory).
                Sm3dlPicaVisualFrame f0, f1, f2;
                f0.Sequence = 32300U; f1.Sequence = 32301U; f2.Sequence = 32302U;
                f0.TopTransfer.InputPhysicalAddress = kTopW32;
                f1.TopTransfer.InputPhysicalAddress = kTopW32;
                f2.TopTransfer.InputPhysicalAddress = kTopW32;
                f0.Draws.push_back(makeNw4cBase(worldProg, 1U, 0x32A00401ULL, 0x32A00401ULL, 0.0F));
                auto blinkDraw = makeNw4cBase(worldProg, 2U, 0x32A00402ULL, 0x32A00402ULL, 0.0F);
                blinkDraw.VertexCount = 60U;
                f0.Draws.push_back(blinkDraw);

                f1.Draws.push_back(makeNw4cBase(worldProg, 3U, 0x32A00401ULL, 0x32A00401ULL, 2.0F));

                // Frame 2: donor + 5 distinct unmatched current draws hitting all 5 skip counters.
                f2.Draws.push_back(makeNw4cBase(worldProg, 4U, 0x32A00401ULL, 0x32A00401ULL, 4.0F));
                // 1) SkippedSkinned
                auto skinUnmatched = makeNw4cBase(skinnedWorldProg, 5U, 0x32A00410ULL, 0x32A00410ULL, 4.0F);
                skinUnmatched.State.VertexInput.AttributeCount = 4U;
                skinUnmatched.VertexCount = 120U;
                f2.Draws.push_back(skinUnmatched);
                // 2) SkippedBlink (blinkDraw reappears)
                auto blinkReappear = makeNw4cBase(worldProg, 6U, 0x32A00402ULL, 0x32A00402ULL, 4.0F);
                blinkReappear.VertexCount = 60U;
                f2.Draws.push_back(blinkReappear);
                // 3) SkippedStencilTest (stencil enabled, WriteMask = 0 -> read-only test)
                auto stencilTest = makeNw4cBase(worldProg, 7U, 0x32A00411ULL, 0x32A00411ULL, 4.0F);
                stencilTest.State.OutputMerger.Stencil.Enabled = true;
                stencilTest.State.OutputMerger.Stencil.WriteMask = 0U;
                f2.Draws.push_back(stencilTest);
                // 4) SkippedNoLayout (world layer draw with no carry layout)
                auto noLayout = makeNw4cBase(noLayoutWorldProg, 8U, 0x32A00412ULL, 0x32A00412ULL, 4.0F);
                f2.Draws.push_back(noLayout);
                // 5) SkippedNonWorld (2D UI / off-top-target draw)
                auto nonWorld = makeNw4cBase(worldProg, 9U, 0x32A00413ULL, 0x32A00413ULL, 4.0F);
                nonWorld.Composition.Layer = Sm3dlPicaCompositionLayer::Ui;
                f2.Draws.push_back(nonWorld);

                Check(tr.Prepare(f0, f1) && tr.Prepare(f1, f2),
                      "Wave 32A (d): unmatched skip-reason sequence prepares");
                const auto& u = tr.UnmatchedStats();
                Check(u.SkippedSkinned >= 1U && u.SkippedBlink >= 1U &&
                          u.SkippedStencilTest >= 1U && u.SkippedNoLayout >= 1U &&
                          u.SkippedNonWorld >= 1U,
                      "Wave 32A (d): all 5 uncarried skip-reason counters populated");
            }

            // Wave 32D: (a) DP4 camera layout caching + !nw4cView 2-tier camera-delta memo +
            // camera-only sample fast-out bit-identicalness; (b) cached copy-references +
            // O(1) SwapTemporalHistoryWith; (c) carry.Inserts VerbatimSerial invalidation +
            // multi-threaded Half-Lead sampleScratchInUse handshake & VerbatimSerial retention.
            {
                // (a) DP4 layout cache + !nw4cView camera-delta memo + camera-only fast-out.
                SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
                SetSm3dlPicaVisualRigidMatrixBlendOverride(1);
                SetSm3dlPicaVisualWeakPairPolicy(1);

                const auto encDp4 = [](uint32_t dest, uint32_t cRow, uint32_t src2) -> uint32_t {
                    return (0x02U << 26U) | ((dest & 0x1FU) << 21U) |
                           (((0x20U + cRow) & 0x7FU) << 12U) | ((src2 & 0x1FU) << 7U);
                };
                auto progWords = std::make_shared<std::vector<uint32_t>>(std::vector<uint32_t>{
                    // Model c8..c10: r1 = M * v0
                    encDp4(0x11U, 8U, 0x00U), encDp4(0x11U, 9U, 0x00U), encDp4(0x11U, 10U, 0x00U),
                    // View c4..c6: r2 = V * r1
                    encDp4(0x12U, 4U, 0x11U), encDp4(0x12U, 5U, 0x11U), encDp4(0x12U, 6U, 0x11U),
                    // Proj c0..c3: o0 = P * r2
                    encDp4(0x00U, 0U, 0x12U), encDp4(0x00U, 1U, 0x12U),
                    encDp4(0x00U, 2U, 0x12U), encDp4(0x00U, 3U, 0x12U),
                    0x22000000U, // END
                });
                auto swizWords = std::make_shared<std::vector<uint32_t>>(16U, 0U);
                auto cachedProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
                cachedProg->ProgramWords = progWords;
                cachedProg->SwizzleWords = swizWords;
                for (uint8_t c = 0U; c < 4U; ++c) {
                    cachedProg->OutputSemantics[c] = {0U, c};
                }
                PopulateSm3dlPicaDp4CameraLayout(*cachedProg);
                Check(cachedProg->Dp4LayoutComputed &&
                          cachedProg->HasDp4Projection && cachedProg->HasDp4View &&
                          cachedProg->HasDp4Model && cachedProg->HasDp4CameraRows &&
                          cachedProg->Dp4CameraProjStart == 0U &&
                          cachedProg->Dp4CameraViewStart == 4U &&
                          cachedProg->Dp4CameraViewRowCount == 3U &&
                          cachedProg->Dp4CameraRowMask[0] == ((0xFULL << 0U) | (0x7ULL << 4U)) &&
                          cachedProg->Dp4CameraRowMask[1] == 0ULL,
                      "Wave 32D (a): PopulateSm3dlPicaDp4CameraLayout caches proj/view/model + bitmask");

                auto uncachedProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>(*cachedProg);
                uncachedProg->Dp4LayoutComputed = false;
                uncachedProg->HasDp4CameraRows = false;
                uncachedProg->Dp4CameraRowMask = {};

                const auto makeNonNw4cFrame = [&](uint64_t seq,
                                                  const std::shared_ptr<Sm3dlPicaTemporalVertexProgram>& prog,
                                                  float yawA, float txA, float yawB, float txB,
                                                  bool shearLast) {
                    Sm3dlPicaVisualFrame f;
                    f.Sequence = seq;
                    f.Serial = seq;
                    f.TopTransfer.InputPhysicalAddress = kTopW32;
                    for (uint32_t i = 0U; i < 20U; ++i) {
                        Sm3dlPicaVulkanDrawPlan d{};
                        d.SubmissionId = seq * 100U + i + 1U;
                        d.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                        d.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
                        d.VertexShader.StateKey = 0x32D00001ULL;
                        d.FragmentShader.StateKey = 0x32D00100ULL + i;
                        d.VertexShader.TemporalProgram = prog;
                        d.State.Framebuffer.ColorPhysicalAddress = kTopW32;
                        d.State.Framebuffer.DepthPhysicalAddress = kTopW32 + 0x100000U;
                        d.State.Framebuffer.Width = 240U;
                        d.State.Framebuffer.Height = 400U;
                        d.State.Viewport.HalfWidth = 120.0F;
                        d.State.Viewport.HalfHeight = 200.0F;
                        d.State.Viewport.DepthRange = 1.0F;
                        d.State.OutputMerger.ColorWriteMask = 0xFU;
                        d.State.OutputMerger.Depth.TestEnabled = true;
                        d.State.OutputMerger.Depth.WriteEnabled = true;
                        d.State.OutputMerger.Depth.Compare = Sm3dlPicaCompareFunction::LessOrEqual;
                        d.VertexCount = 36U + i * 3U;
                        auto& fl = d.VertexShader.Uniforms.Floats;
                        // Perspective projection in c0..c3.
                        fl[0] = {0.0F, 2.4142F, 0.0F, 0.0F};
                        fl[1] = {-1.4485F, 0.0F, 0.0F, 0.0F};
                        fl[2] = {0.0F, 0.0F, -1.001F, -0.2F};
                        fl[3] = {0.0F, 0.0F, -1.0F, 0.0F};
                        const bool useB = (i >= 10U && i < 18U);
                        const float yaw = useB ? yawB : yawA;
                        const float tx = useB ? txB : txA;
                        const float cs = std::cos(yaw);
                        const float sn = std::sin(yaw);
                        fl[4] = {cs, 0.0F, sn, tx};
                        fl[5] = {0.0F, 1.0F, 0.0F, 0.0F};
                        fl[6] = {-sn, 0.0F, cs, -100.0F};
                        if (shearLast && i == 19U) {
                            fl[4][1] = 0.65F; // non-rigid shear exercises fallback path cleanly
                        }
                        // Static model matrix in c8..c10.
                        fl[8] = {1.0F, 0.0F, 0.0F, static_cast<float>(i) * 4.0F};
                        fl[9] = {0.0F, 1.0F, 0.0F, 0.0F};
                        fl[10] = {0.0F, 0.0F, 1.0F, 0.0F};
                        d.DeferredMetaValid.Value = true;
                        d.VertexFloatUniformNonZeroPageMask = 0x7U; // pages 0, 1, 2
                        f.Draws.push_back(std::move(d));
                    }
                    CacheSm3dlPicaFrameCopyReferences(f);
                    return f;
                };

                const auto fPrevCached = makeNonNw4cFrame(32400U, cachedProg, 0.05F, 0.0F, 0.15F, 10.0F, true);
                const auto fCurCached = makeNonNw4cFrame(32401U, cachedProg, 0.25F, 2.0F, 0.35F, 12.0F, true);
                const auto fPrevUncached = makeNonNw4cFrame(32400U, uncachedProg, 0.05F, 0.0F, 0.15F, 10.0F, true);
                const auto fCurUncached = makeNonNw4cFrame(32401U, uncachedProg, 0.25F, 2.0F, 0.35F, 12.0F, true);

                Sm3dlPicaPreparedVisualTransition trCached, trUncached;
                Check(trCached.Prepare(fPrevCached, fCurCached) &&
                          trUncached.Prepare(fPrevUncached, fCurUncached),
                      "Wave 32D (a): cached and uncached !nw4cView transitions prepare");
                Check(trCached.Stats().CameraMatchedDraws == trUncached.Stats().CameraMatchedDraws &&
                          trCached.Stats().CameraMatchedDraws >= 18U &&
                          trCached.Stats().CameraDiscontinuousDraws == trUncached.Stats().CameraDiscontinuousDraws,
                      "Wave 32D (a): !nw4cView 2-tier camera-delta memo matches uncached stats exactly");

                Sm3dlPicaVisualFrameViewSample sCached, sUncached;
                for (float alpha : {0.0F, 0.5F, 1.0F}) {
                    Check(trCached.Sample(fPrevCached, fCurCached, alpha, sCached) &&
                              trUncached.Sample(fPrevUncached, fCurUncached, alpha, sUncached),
                          "Wave 32D (a): cached and uncached !nw4cView samples succeed");
                    Check(sCached.Draws.size() == sUncached.Draws.size() &&
                              !sCached.HasDrawCopyReferences,
                          "Wave 32D (a): sample draw count matches and HasDrawCopyReferences=false");
                    for (size_t i = 0U; i < sCached.Draws.size(); ++i) {
                        Check(sCached.Draws[i].VertexUniforms.has_value() ==
                                  sUncached.Draws[i].VertexUniforms.has_value(),
                              "Wave 32D (a): VertexUniforms presence matches bit-for-bit");
                        if (sCached.Draws[i].VertexUniforms.has_value()) {
                            Check(std::memcmp(sCached.Draws[i].VertexUniforms->Floats.data(),
                                              sUncached.Draws[i].VertexUniforms->Floats.data(),
                                              sizeof(sCached.Draws[i].VertexUniforms->Floats)) == 0,
                                  "Wave 32D (a): !nw4cView camera-only fast-out is bit-identical to full path");
                        }
                    }
                }

                // (b) CacheSm3dlPicaFrameCopyReferences + HasDrawCopyReferences + SwapTemporalHistoryWith.
                {
                    auto fWithCopy = fCurCached;
                    fWithCopy.CopyReferencesCached = false;
                    fWithCopy.HasDrawCopyReferences = false;
                    fWithCopy.CachedCopyReferences.clear();
                    Fast::Renderer3ds::PicaTextureCopyReference ref{};
                    ref.CompletionId = 99U;
                    fWithCopy.Draws[3].Textures.emplace_back();
                    fWithCopy.Draws[3].Textures[0].CopyReferences.push_back(ref);
                    CacheSm3dlPicaFrameCopyReferences(fWithCopy);
                    Check(fWithCopy.CopyReferencesCached && fWithCopy.HasDrawCopyReferences &&
                              fWithCopy.CachedCopyReferences.size() == 1U &&
                              fWithCopy.CachedCopyReferences[0].CompletionId == 99U,
                          "Wave 32D (b): CacheSm3dlPicaFrameCopyReferences caches draw copy refs");
                    Sm3dlPicaVisualFrameViewSample viewWithCopy;
                    Check(ViewSm3dlPicaVisualFrame(fWithCopy, viewWithCopy) &&
                              viewWithCopy.HasDrawCopyReferences,
                          "Wave 32D (b): ViewSm3dlPicaVisualFrame propagates HasDrawCopyReferences=true");
                    Sm3dlPicaVisualFrameViewSample viewNoCopy;
                    Check(ViewSm3dlPicaVisualFrame(fCurCached, viewNoCopy) &&
                              !viewNoCopy.HasDrawCopyReferences,
                          "Wave 32D (b): ViewSm3dlPicaVisualFrame propagates HasDrawCopyReferences=false");

                    const uint64_t epochBefore = trCached.TemporalHistoryEpoch();
                    Check(epochBefore > 0U, "Wave 32D (b): Prepare advances TemporalHistoryEpoch");
                    Sm3dlPicaPreparedVisualTransition trOther;
                    Check(trOther.TemporalHistoryEpoch() == 0U, "Wave 32D (b): fresh transition epoch starts at 0");
                    trOther.SwapTemporalHistoryWith(trCached);
                    Check(trOther.TemporalHistoryEpoch() == epochBefore &&
                              trCached.TemporalHistoryEpoch() == 0U,
                          "Wave 32D (b): SwapTemporalHistoryWith transfers epoch in O(1)");
                    const auto fNextCached = makeNonNw4cFrame(32402U, cachedProg, 0.45F, 4.0F, 0.55F, 14.0F, true);
                    Check(trOther.Prepare(fCurCached, fNextCached) &&
                              trOther.TemporalHistoryEpoch() > epochBefore,
                          "Wave 32D (b): swapped transition prepares next step cleanly");
                }

                // (c1) ApplyVisualUnmatchedCarry clears VerbatimSerial on inserted & shifted slots.
                {
                    SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
                    auto nwProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
                    nwProg->UsesWorldProjectionRows = true;
                    nwProg->Hooks.Transform.Operation =
                        Sm3dl::Renderer::PicaVertexTransformOperation::ModelViewProjection3x4;
                    nwProg->Hooks.Transform.ProjectionFirstUniform = 0x56U;
                    nwProg->Hooks.Transform.ProjectionRowCount = 4U;
                    nwProg->Hooks.Transform.ViewFirstUniform = 0x5AU;
                    nwProg->Hooks.Transform.ViewRowCount = 3U;
                    nwProg->Hooks.Transform.ModelFirstUniform = 0U;
                    nwProg->Hooks.Transform.ModelRowCount = 3U;
                    nwProg->Hooks.Transform.PositionInputRegister = 0U;
                    nwProg->Hooks.Transform.NormalInputRegister = 1U;

                    const auto makeCarryDraw = [&](uint64_t subId, uint64_t fkey, float camX, float objX) {
                        Sm3dlPicaVulkanDrawPlan d{};
                        d.SubmissionId = subId;
                        d.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                        d.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
                        d.VertexShader.StateKey = 0x32D10001ULL;
                        d.FragmentShader.StateKey = fkey;
                        d.VertexShader.TemporalProgram = nwProg;
                        d.State.Framebuffer.ColorPhysicalAddress = kTopW32;
                        d.State.Framebuffer.DepthPhysicalAddress = kTopW32 + 0x100000U;
                        d.State.Framebuffer.Width = 240U;
                        d.State.Framebuffer.Height = 400U;
                        d.State.Viewport.HalfWidth = 120.0F;
                        d.State.Viewport.HalfHeight = 200.0F;
                        d.State.Viewport.DepthRange = 1.0F;
                        d.State.OutputMerger.ColorWriteMask = 0xFU;
                        d.State.OutputMerger.Depth.TestEnabled = true;
                        d.State.OutputMerger.Depth.WriteEnabled = true;
                        d.VertexCount = 36U;
                        auto& fl = d.VertexShader.Uniforms.Floats;
                        fl[0] = {1.0F, 0.0F, 0.0F, objX};
                        fl[1] = {0.0F, 1.0F, 0.0F, 0.0F};
                        fl[2] = {0.0F, 0.0F, 1.0F, 0.0F};
                        fl[0x56U] = {0.0F, 2.4142F, 0.0F, 0.0F};
                        fl[0x57U] = {-1.4485F, 0.0F, 0.0F, 0.0F};
                        fl[0x58U] = {0.0F, 0.0F, -1.001F, -0.2F};
                        fl[0x59U] = {0.0F, 0.0F, -1.0F, 0.0F};
                        fl[0x5AU] = {1.0F, 0.0F, 0.0F, -camX};
                        fl[0x5BU] = {0.0F, 1.0F, 0.0F, 0.0F};
                        fl[0x5CU] = {0.0F, 0.0F, 1.0F, -200.0F};
                        return d;
                    };

                    Sm3dlPicaVisualFrame cf0, cf1;
                    cf0.Sequence = 32500U; cf0.Serial = 32500U; cf0.TopTransfer.InputPhysicalAddress = kTopW32;
                    cf1.Sequence = 32501U; cf1.Serial = 32501U; cf1.TopTransfer.InputPhysicalAddress = kTopW32;
                    cf0.Draws.push_back(makeCarryDraw(1U, 0x101U, 0.0F, 0.0F));
                    cf0.Draws.push_back(makeCarryDraw(2U, 0x102U, 0.0F, 5.0F)); // vanishes -> carry.Inserts after draw 0
                    cf0.Draws.push_back(makeCarryDraw(3U, 0x103U, 0.0F, 10.0F));

                    cf1.Draws.push_back(makeCarryDraw(4U, 0x101U, 2.0F, 0.0F));
                    cf1.Draws.push_back(makeCarryDraw(5U, 0x103U, 2.0F, 10.0F));

                    Sm3dlPicaVisualTransitionOptions opts{};
                    opts.ExactStep = true;
                    opts.CarryUnmatched = true;
                    Sm3dlPicaPreparedVisualTransition trCarry;
                    trCarry.SetOptions(opts);
                    Sm3dlPicaVisualFrameViewSample carrySample;
                    Check(trCarry.Prepare(cf0, cf1) && trCarry.Sample(cf0, cf1, 0.5F, carrySample),
                          "Wave 32D (c1): unmatched previous draw carry prepares and samples");
                    Check(carrySample.Draws.size() == 3U &&
                              carrySample.Draws[1].VerbatimSerial == 0U &&
                              carrySample.Draws[2].VerbatimSerial == 0U,
                          "Wave 32D (c1): inserted and shifted slots clear VerbatimSerial to 0");
                }

                // (c2) Multi-threaded Half-Lead sampleScratchInUse / asyncPrePrepareSampling
                // protocol: verifies zero deadlock on rapid step/in-between/teardown AND 100%
                // VerbatimSerial alignment across consecutive Half-Lead steps without swap.
                {
                    SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
                    std::vector<Sm3dlPicaVisualFrame> frames;
                    frames.reserve(24U);
                    for (uint64_t k = 0U; k < 24U; ++k) {
                        const float yaw = 0.05F + static_cast<float>(k) * 0.04F;
                        const float tx = static_cast<float>(k) * 1.5F;
                        frames.push_back(makeNonNw4cFrame(32600U + k, cachedProg, yaw, tx, yaw + 0.1F, tx + 5.0F, false));
                    }

                    std::mutex mtx;
                    std::condition_variable cvWork;
                    std::condition_variable cvDone;
                    bool closed = false;
                    bool running = false;
                    bool sampling = false;
                    bool scratchInUse = false;
                    size_t pendingIdx = 0U;
                    size_t completedIdx = 0U;
                    bool completedSampled = false;
                    Sm3dlPicaPreparedVisualTransition workerTr;
                    Sm3dlPicaPreparedVisualTransition renderTr;
                    Sm3dlPicaVisualFrameViewSample sharedScratch;

                    std::thread worker([&] {
                        for (;;) {
                            size_t idx = 0U;
                            {
                                std::unique_lock lock(mtx);
                                cvWork.wait(lock, [&] { return closed || pendingIdx > completedIdx; });
                                if (closed) break;
                                idx = pendingIdx;
                                running = true;
                            }
                            const bool prepOk = workerTr.Prepare(frames[idx - 1U], frames[idx]);
                            bool didSample = false;
                            if (prepOk) {
                                bool canSample = false;
                                {
                                    std::unique_lock lock(mtx);
                                    cvWork.wait(lock, [&] { return !scratchInUse || closed; });
                                    if (!closed) {
                                        sampling = true;
                                        canSample = true;
                                    }
                                }
                                if (canSample) {
                                    (void)workerTr.Sample(frames[idx - 1U], frames[idx], 0.0F, sharedScratch);
                                    didSample = true;
                                    {
                                        std::lock_guard lock(mtx);
                                        sampling = false;
                                    }
                                    cvDone.notify_all();
                                }
                            }
                            {
                                std::lock_guard lock(mtx);
                                running = false;
                                if (!closed && prepOk) {
                                    completedIdx = idx;
                                    completedSampled = didSample;
                                }
                            }
                            cvDone.notify_all();
                        }
                    });

                    uint64_t verbatimHits = 0U;
                    uint64_t verbatimChecks = 0U;
                    for (size_t step = 1U; step + 1U < frames.size(); ++step) {
                        // Queue step on worker if not already queued.
                        {
                            std::lock_guard lock(mtx);
                            if (pendingIdx < step) pendingIdx = step;
                        }
                        cvWork.notify_one();

                        // Wait for step completion, adopt sharedScratch, swap transitions + O(1) history.
                        {
                            std::unique_lock lock(mtx);
                            cvDone.wait(lock, [&] { return (!running && completedIdx >= step) || closed; });
                            Check(completedSampled, "Wave 32D (c2): Half-Lead Stage 2 sampled directly into shared scratch");
                            std::swap(renderTr, workerTr);
                            renderTr.SwapTemporalHistoryWith(workerTr);
                            scratchInUse = true;
                        }

                        // Verify VerbatimSerial alignment and bit-exactness on the step sample (alpha=0.0).
                        Sm3dlPicaPreparedVisualTransition refTr;
                        Sm3dlPicaVisualFrameViewSample refStep;
                        Check(refTr.Prepare(frames[step - 1U], frames[step]) &&
                                  refTr.Sample(frames[step - 1U], frames[step], 0.0F, refStep),
                              "Wave 32D (c2): reference step sample succeeds");
                        Check(sharedScratch.Draws.size() == refStep.Draws.size(),
                              "Wave 32D (c2): shared scratch draw count matches reference");
                        for (size_t i = 0U; i < sharedScratch.Draws.size(); ++i) {
                            ++verbatimChecks;
                            if (sharedScratch.Draws[i].VerbatimSerial == frames[step - 1U].Serial &&
                                sharedScratch.Draws[i].VerbatimIndex == i) {
                                ++verbatimHits;
                            }
                            if (sharedScratch.Draws[i].VertexUniforms.has_value()) {
                                Check(refStep.Draws[i].VertexUniforms.has_value() &&
                                          std::memcmp(sharedScratch.Draws[i].VertexUniforms->Floats.data(),
                                                      refStep.Draws[i].VertexUniforms->Floats.data(),
                                                      sizeof(refStep.Draws[i].VertexUniforms->Floats)) == 0,
                                      "Wave 32D (c2): Half-Lead step sample bit-identical to reference");
                            }
                        }

                        // Release step read, then acquire for in-between alpha=0.5 write while
                        // kicking the next step's Stage 1 (Prepare) in parallel on the worker!
                        {
                            std::lock_guard lock(mtx);
                            scratchInUse = false;
                        }
                        cvWork.notify_all();

                        {
                            std::unique_lock lock(mtx);
                            cvDone.wait(lock, [&] { return !sampling || closed; });
                            completedSampled = false;
                            scratchInUse = true;
                            // Kick next step Stage 1 while Core 2 holds scratchInUse for alpha=0.5:
                            // Stage 1 runs in parallel; Stage 2 waits on !scratchInUse until Release().
                            pendingIdx = step + 1U;
                        }
                        cvWork.notify_one();
                        Check(renderTr.Sample(frames[step - 1U], frames[step], 0.5F, sharedScratch),
                              "Wave 32D (c2): Half-Lead in-between sample succeeds");
                        Sm3dlPicaVisualFrameViewSample refMid;
                        Check(refTr.Sample(frames[step - 1U], frames[step], 0.5F, refMid),
                              "Wave 32D (c2): reference mid sample succeeds");
                        for (size_t i = 0U; i < sharedScratch.Draws.size(); ++i) {
                            Check(sharedScratch.Draws[i].VerbatimSerial == frames[step].Serial &&
                                      sharedScratch.Draws[i].VerbatimIndex == i,
                                  "Wave 32D (c2): in-between alpha=0.5 aligns VerbatimSerial to F_N");
                            if (sharedScratch.Draws[i].VertexUniforms.has_value()) {
                                Check(refMid.Draws[i].VertexUniforms.has_value() &&
                                          std::memcmp(sharedScratch.Draws[i].VertexUniforms->Floats.data(),
                                                      refMid.Draws[i].VertexUniforms->Floats.data(),
                                                      sizeof(refMid.Draws[i].VertexUniforms->Floats)) == 0,
                                      "Wave 32D (c2): Half-Lead in-between sample bit-identical to reference");
                            }
                        }
                        {
                            std::lock_guard lock(mtx);
                            scratchInUse = false;
                        }
                        cvWork.notify_all();
                    }
                    // Verify shutdown while worker is gated on sampleScratchInUse == true never deadlocks.
                    {
                        std::lock_guard lock(mtx);
                        scratchInUse = true;
                        pendingIdx = frames.size() - 1U;
                    }
                    cvWork.notify_one();
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    {
                        std::lock_guard lock(mtx);
                        closed = true;
                    }
                    cvWork.notify_all();
                    cvDone.notify_all();
                    worker.join();
                    Check(verbatimChecks > 0U && verbatimHits == verbatimChecks,
                          "Wave 32D (c2): 100% VerbatimSerial alignment across consecutive Half-Lead steps");
                }
            }
        }

        // Wave 37: (1) Non-NW4C pass-through 2D NDC UI draw tagged with FlatRows.Known
        // interpolates per-vertex RGBA8 color fades and dynamic-VBO positions at 60 Hz,
        // while perspective / depth-tested / OpaqueWorld draws stay rejected;
        // (2) Dynamically branched (IFC..ELSE) vertex shader with isolated straight-line
        // scrolling texcoord unwraps across wrap boundary cleanly, while leaking c30 into
        // non-texcoord o1 or CMP blocks unwrap.
        {
            SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
            SetSm3dlPicaVisualWeakPairPolicy(1);
            SetSm3dlPicaVisualRigidMatrixBlendOverride(1);

            // (1a) Pass-through 2D NDC lower-screen UI draw with FlatRows.Known == true:
            //      no uniform projection matrix, WidePlacement == 0, 240x320 lower target,
            //      dynamic-VBO StructuralOrdinal match + RGBA8 color fade.
            auto makeFlatPassthrough = [](uint64_t subId, float xOffset,
                                          std::array<uint8_t, 4> rgba,
                                          uint64_t geomVer, bool flatKnown,
                                          bool addPerspective, bool depthTest,
                                          Sm3dlPicaCompositionLayer layer) {
                Sm3dlPicaVulkanDrawPlan plan;
                plan.SubmissionId = subId;
                plan.CompositionDomain = Sm3dlPicaCompositionDomain::Unknown;
                plan.Composition.Layer = layer;
                plan.VertexShader.StateKey = 0x37F1A701ULL;
                plan.FragmentShader.StateKey = 0x37F1A702ULL;
                plan.State.Framebuffer.ColorPhysicalAddress = 0x18100000U;
                plan.State.Framebuffer.Width = 240U;
                plan.State.Framebuffer.Height = 320U;
                plan.State.Viewport.HalfWidth = 120.0F;
                plan.State.Viewport.HalfHeight = 160.0F;
                plan.State.Viewport.WidePlacement = 0U;
                plan.State.OutputMerger.ColorWriteMask = 0xFU;
                plan.State.OutputMerger.Depth.TestEnabled = depthTest;
                plan.State.OutputMerger.Depth.Compare =
                    depthTest ? Sm3dlPicaCompareFunction::Less : Sm3dlPicaCompareFunction::Always;
                plan.State.FlatRows.Known = flatKnown;
                if (addPerspective) {
                    plan.VertexShader.Uniforms.Floats[0] = {1.5F, 0.0F, 0.0F, 0.0F};
                    plan.VertexShader.Uniforms.Floats[1] = {0.0F, 2.0F, 0.0F, 0.0F};
                    plan.VertexShader.Uniforms.Floats[2] = {0.0F, 0.0F, -1.01F, -0.2F};
                    plan.VertexShader.Uniforms.Floats[3] = {0.0F, 0.0F, -1.0F, 0.0F};
                }
                plan.VertexCount = 4U;
                plan.GeometryIdentityAvailable = true;
                plan.GeometryIdentity = 0x37F1A710ULL;
                plan.GeometryContentVersion = geomVer;
                // Interleaved float2 pos + uint8x4 color (stride 12 bytes, 4 verts)
                auto vbBytes = std::make_shared<std::vector<uint8_t>>(4U * 12U, 0U);
                const float pts[4][2] = {
                    {xOffset + 0.0F, 0.0F},
                    {xOffset + 40.0F, 0.0F},
                    {xOffset + 0.0F, 20.0F},
                    {xOffset + 40.0F, 20.0F},
                };
                for (size_t v = 0U; v < 4U; ++v) {
                    std::memcpy(vbBytes->data() + v * 12U + 0U, &pts[v][0], 4U);
                    std::memcpy(vbBytes->data() + v * 12U + 4U, &pts[v][1], 4U);
                    std::memcpy(vbBytes->data() + v * 12U + 8U, rgba.data(), 4U);
                }
                Sm3dlPicaVulkanVertexBinding vb;
                vb.Binding = 0U;
                vb.ByteStride = 12U;
                vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
                vb.SourcePhysicalAddress = 0x18500000U;
                vb.ContentVersionAvailable = true;
                vb.ContentVersion = geomVer;
                vb.SharedByteOffset = 0U;
                vb.SharedByteSize = static_cast<uint32_t>(vbBytes->size());
                vb.SharedBytes = std::move(vbBytes);
                plan.VertexBindings.push_back(std::move(vb));
                plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 2U, 0U});
                plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::UnsignedByte, 4U, 8U});
                return plan;
            };
            {
                Sm3dlPicaVisualFrame f0, f1;
                f0.Sequence = 900U;
                f1.Sequence = 901U;
                f0.Draws.push_back(makeFlatPassthrough(
                    1U, 10.0F, {250U, 100U, 20U, 40U}, 100U, true, false, false,
                    Sm3dlPicaCompositionLayer::Unknown));
                f1.Draws.push_back(makeFlatPassthrough(
                    2U, 20.0F, {50U, 200U, 120U, 240U}, 101U, true, false, false,
                    Sm3dlPicaCompositionLayer::Unknown));
                Sm3dlPicaPreparedVisualTransition tr;
                Sm3dlPicaVisualFrameViewSample mid;
                Check(tr.Prepare(f0, f1) && tr.Sample(f0, f1, 0.5F, mid) &&
                          mid.Draws.size() == 1U && mid.Draws[0].HasVertexBindingOverrides,
                      "Wave 37: FlatRows.Known pass-through 2D UI draw interpolates at 60 Hz");
                const auto bytes = mid.Draws[0].VertexBindings[0].ResolvedBytes();
                float midX = 0.0F;
                std::memcpy(&midX, bytes.data(), 4U);
                const uint8_t midR = bytes[8U];
                const uint8_t midA = bytes[11U];
                Check(std::fabs(midX - 15.0F) < 0.01F &&
                          std::abs(static_cast<int>(midR) - 150) <= 1 &&
                          std::abs(static_cast<int>(midA) - 140) <= 1,
                      "Wave 37: FlatRows.Known pass-through 2D UI blends both position and RGBA8 color");
            }
            // (1b) Negative: perspective projection, active depth test, or OpaqueWorld layer
            //      must NOT be classified as flat 2D UI (no RGBA8 per-vertex blend on 3D).
            for (int negCase = 0; negCase < 3; ++negCase) {
                const bool persp = (negCase == 0);
                const bool depth = (negCase == 1);
                const auto layer = (negCase == 2) ? Sm3dlPicaCompositionLayer::OpaqueWorld
                                                  : Sm3dlPicaCompositionLayer::Unknown;
                Sm3dlPicaVisualFrame f0, f1;
                f0.Sequence = static_cast<uint64_t>(910U + negCase * 2);
                f1.Sequence = f0.Sequence + 1U;
                f0.Draws.push_back(makeFlatPassthrough(
                    10U, 10.0F, {250U, 100U, 20U, 40U}, 200U, true, persp, depth, layer));
                f1.Draws.push_back(makeFlatPassthrough(
                    11U, 10.0F, {50U, 200U, 120U, 240U}, 201U, true, persp, depth, layer));
                Sm3dlPicaPreparedVisualTransition tr;
                Sm3dlPicaVisualFrameViewSample mid;
                Check(tr.Prepare(f0, f1) && tr.Sample(f0, f1, 0.5F, mid) && mid.Draws.size() == 1U,
                      "Wave 37 negative: non-flat guard draw samples");
                const auto bytes = mid.Draws[0].HasVertexBindingOverrides
                                       ? mid.Draws[0].VertexBindings[0].ResolvedBytes()
                                       : mid.Draws[0].BasePlan->VertexBindings[0].ResolvedBytes();
                Check(bytes[8U] == 50U && bytes[11U] == 240U,
                      "Wave 37 negative: perspective/depth-tested/OpaqueWorld draw must not get flat RGBA8 blend");
            }

            // (2) Dynamically branched (IFC..ELSE) vertex shader B42 texcoord unwrap:
            //     isolated straight-line texcoord c30 unwraps cleanly (cold + warm PureAffineFastHit),
            //     whereas c30 leaking into o1 on the else arm or into CMP must NOT unwrap.
            {
                auto encodeF1 = [](uint32_t op, uint32_t dst, uint32_t s1, uint32_t s2, uint32_t desc) {
                    return (op << 26U) | (dst << 21U) | (s1 << 12U) | (s2 << 7U) | desc;
                };
                auto encodeCmp = [](uint32_t s1, uint32_t s2, uint32_t opX, uint32_t opY, uint32_t desc) {
                    return (0x17U << 27U) | (opX << 24U) | (opY << 21U) | (s1 << 12U) | (s2 << 7U) | desc;
                };
                auto encodeIfc = [](uint32_t dest, uint32_t num) {
                    // op=0x28 (IFC), condOp=2 (CondX), refX=1, refY=0
                    return (0x28U << 26U) | (1U << 25U) | (2U << 22U) | (dest << 10U) | num;
                };
                const uint32_t kIdentitySwiz =
                    0xFU | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);

                auto makeBranchedTexProgram = [&](int mode) {
                    auto prog = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
                    auto words = std::make_shared<std::vector<uint32_t>>();
                    // o0 = v0 (pos), CMP c10/c30 vs v0, IFC..ELSE writing o1 (color), o2 = v1 + c30 (tex0)
                    words->push_back(encodeF1(0x13U, 0U, 0U, 0U, 0U)); // MOV o0, v0
                    const uint32_t cmpSrc1 = (mode == 2) ? (0x20U + 30U) : (0x20U + 10U);
                    words->push_back(encodeCmp(cmpSrc1, 0U, 4U, 4U, 0U)); // CMP c10/c30, GT, v0
                    words->push_back(encodeIfc(/*dest=*/4U, /*num=*/1U));
                    words->push_back(encodeF1(0x00U, 1U, 0x20U + 20U, 0U, 0U)); // then: ADD o1, c20, v0
                    const uint32_t elseSrc1 = (mode == 1) ? (0x20U + 30U) : (0x20U + 21U);
                    words->push_back(encodeF1(0x00U, 1U, elseSrc1, 0U, 0U));    // else: ADD o1, c21/c30, v0
                    words->push_back(encodeF1(0x00U, 2U, 0x20U + 30U, 1U, 0U)); // ADD o2, c30, v1
                    words->push_back(0x22U << 26U); // END
                    prog->ProgramWords = std::move(words);
                    prog->SwizzleWords = std::make_shared<const std::vector<uint32_t>>(
                        std::initializer_list<uint32_t>{kIdentitySwiz});
                    prog->MainOffset = 0U;
                    prog->OutputSemantics.fill({0xFFU, 0xFFU});
                    prog->OutputSemantics[0] = {0U, 0U};
                    prog->OutputSemantics[1] = {0U, 1U};
                    prog->OutputSemantics[2] = {0U, 2U};
                    prog->OutputSemantics[3] = {0U, 3U};
                    prog->OutputSemantics[8] = {1U, 0U};
                    prog->OutputSemantics[9] = {1U, 1U};
                    prog->OutputSemantics[10] = {1U, 2U};
                    prog->OutputSemantics[11] = {1U, 3U};
                    prog->OutputSemantics[12] = {2U, 0U}; // texcoord0.u
                    prog->OutputSemantics[13] = {2U, 1U}; // texcoord0.v
                    return prog;
                };

                auto makeBranchedTexDraw = [&](const std::shared_ptr<const Sm3dlPicaTemporalVertexProgram>& prog,
                                               uint64_t subId, uint64_t vkey, float scrollU) {
                    Sm3dlPicaVulkanDrawPlan plan;
                    plan.SubmissionId = subId;
                    plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                    plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
                    plan.VertexShader.StateKey = vkey;
                    plan.VertexShader.TemporalProgram = prog;
                    plan.FragmentShader.StateKey = 0x37B42F01ULL;
                    plan.State.Framebuffer.ColorPhysicalAddress = 0x18000000U;
                    plan.State.Framebuffer.Width = 240U;
                    plan.State.Framebuffer.Height = 400U;
                    plan.State.OutputMerger.ColorWriteMask = 0xFU;
                    plan.State.OutputMerger.Depth.TestEnabled = true;
                    plan.State.OutputMerger.Depth.Compare = Sm3dlPicaCompareFunction::Less;
                    plan.State.Textures[0].Enabled = true;
                    plan.State.Textures[0].Type = 0U;
                    plan.State.Textures[0].WrapS = 2U; // Repeat
                    plan.State.Textures[0].WrapT = 2U; // Repeat
                    plan.VertexShader.Uniforms.Floats[10] = {0.5F, 0.5F, 0.5F, 0.5F};
                    plan.VertexShader.Uniforms.Floats[20] = {0.2F, 0.2F, 0.2F, 1.0F};
                    plan.VertexShader.Uniforms.Floats[21] = {0.8F, 0.8F, 0.8F, 1.0F};
                    plan.VertexShader.Uniforms.Floats[30] = {scrollU, 0.0F, 0.0F, 0.0F};
                    plan.VertexCount = 3U;
                    plan.GeometryIdentityAvailable = true;
                    plan.GeometryIdentity = vkey ^ 0x99U;
                    plan.GeometryContentVersion = 1U;
                    plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 4U, 0U});
                    plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 2U, 16U});
                    Sm3dlPicaVulkanVertexBinding vb;
                    vb.Binding = 0U;
                    vb.ByteStride = 24U;
                    vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
                    vb.SharedBytes = std::make_shared<std::vector<uint8_t>>(3U * 24U, 0U);
                    plan.VertexBindings.push_back(std::move(vb));
                    return plan;
                };

                // Positive (mode 0): isolated c30 unwraps 0.95 -> 0.05 through 1.00 on both cold and warm hits.
                {
                    auto prog = makeBranchedTexProgram(0);
                    for (int pass = 0; pass < 2; ++pass) {
                        Sm3dlPicaVisualFrame f0, f1;
                        f0.Sequence = static_cast<uint64_t>(930U + pass * 2);
                        f1.Sequence = f0.Sequence + 1U;
                        f0.Draws.push_back(makeBranchedTexDraw(prog, 1U, 0x37B42001ULL, 0.95F));
                        f1.Draws.push_back(makeBranchedTexDraw(prog, 2U, 0x37B42001ULL, 0.05F));
                        Sm3dlPicaPreparedVisualTransition tr;
                        Sm3dlPicaVisualFrameViewSample mid;
                        Check(tr.Prepare(f0, f1) && tr.Sample(f0, f1, 0.5F, mid) &&
                                  mid.Draws.size() == 1U && mid.Draws[0].VertexUniforms.has_value(),
                              "Wave 37: branched uber-shader isolated texcoord draw samples");
                        const float midU = mid.Draws[0].VertexUniforms->Floats[30][0];
                        Check(std::fabs(midU - 1.00F) < 0.01F,
                              "Wave 37: branched uber-shader isolated c30 must unwrap 0.95->0.05 to 1.00 (cold+warm)");
                    }
                }
                // Negative (mode 1: else leaks c30 into o1; mode 2: CMP reads c30): must stay linear 0.50!
                for (int negMode : {1, 2}) {
                    auto prog = makeBranchedTexProgram(negMode);
                    Sm3dlPicaVisualFrame f0, f1;
                    f0.Sequence = static_cast<uint64_t>(940U + negMode * 2);
                    f1.Sequence = f0.Sequence + 1U;
                    const uint64_t vkey = 0x37B42010ULL + static_cast<uint64_t>(negMode);
                    f0.Draws.push_back(makeBranchedTexDraw(prog, 1U, vkey, 0.95F));
                    f1.Draws.push_back(makeBranchedTexDraw(prog, 2U, vkey, 0.05F));
                    Sm3dlPicaPreparedVisualTransition tr;
                    Sm3dlPicaVisualFrameViewSample mid;
                    Check(tr.Prepare(f0, f1) && tr.Sample(f0, f1, 0.5F, mid) &&
                              mid.Draws.size() == 1U && mid.Draws[0].VertexUniforms.has_value(),
                          "Wave 37 negative: leaking branched shader draw samples");
                    const float midU = mid.Draws[0].VertexUniforms->Floats[30][0];
                    Check(std::fabs(midU - 0.50F) < 0.01F,
                          "Wave 37 negative: c30 leaking into else-arm o1 or CMP must NOT unwrap");
                }

                // (3) Wave 55: constant-uniform CMP+IFC mode-switched shader with MOVA in inactive else arm,
                //     pulsing unread constant vertex color v2, mode flip safety, and active-MOVA UV matrix.
                {
                    auto makeModeSwitchMovaProg = [&]() {
                        auto prog = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
                        auto words = std::make_shared<std::vector<uint32_t>>();
                        // PC 0: MOV r12, c93
                        words->push_back(encodeF1(0x13U, 0x10U + 12U, 0x20U + 93U, 0U, 0U));
                        // PC 1: CMP c89, r12, EQ, EQ
                        words->push_back(encodeCmp(0x20U + 89U, 0x10U + 12U, 0U, 0U, 0U));
                        // PC 2: IFC condX -> else=6, num=2 (end=8)
                        words->push_back(encodeIfc(/*dest=*/6U, /*num=*/2U));
                        // PC 3..5 (zero-MOVA active branch): o0 = v0, o1 = v2, o2 = c30 + v1
                        words->push_back(encodeF1(0x13U, 0U, 0U, 0U, 0U));
                        words->push_back(encodeF1(0x13U, 1U, 2U, 0U, 0U));
                        words->push_back(encodeF1(0x00U, 2U, 0x20U + 30U, 1U, 0U));
                        // PC 6..7 (MOVA else branch): MOVA a0, v0; ADD o0, c20[a0.x], v0
                        words->push_back(encodeF1(0x12U, 0U, 0U, 0U, 0U));
                        words->push_back(encodeF1(0x00U, 0U, 0x20U + 20U, 0U, 0U) | (1U << 19U));
                        // PC 8: END
                        words->push_back(0x22U << 26U);
                        prog->ProgramWords = std::move(words);
                        prog->SwizzleWords = std::make_shared<const std::vector<uint32_t>>(
                            std::initializer_list<uint32_t>{kIdentitySwiz});
                        prog->MainOffset = 0U;
                        prog->OutputSemantics.fill({0xFFU, 0xFFU});
                        prog->OutputSemantics[0] = {0U, 0U};
                        prog->OutputSemantics[1] = {0U, 1U};
                        prog->OutputSemantics[2] = {0U, 2U};
                        prog->OutputSemantics[3] = {0U, 3U};
                        prog->OutputSemantics[8] = {1U, 0U};
                        prog->OutputSemantics[9] = {1U, 1U};
                        prog->OutputSemantics[10] = {1U, 2U};
                        prog->OutputSemantics[11] = {1U, 3U};
                        prog->OutputSemantics[12] = {2U, 0U};
                        prog->OutputSemantics[13] = {2U, 1U};
                        return prog;
                    };

                    auto makeModeDraw = [&](const std::shared_ptr<const Sm3dlPicaTemporalVertexProgram>& prog,
                                            uint64_t subId, uint64_t vkey, float modeVal, float scrollU,
                                            float colorPulse) {
                        auto plan = makeBranchedTexDraw(prog, subId, vkey, scrollU);
                        plan.VertexShader.Uniforms.Floats[89] = {modeVal, 0.0F, 0.0F, 0.0F};
                        plan.VertexShader.Uniforms.Floats[93] = {0.0F, 1.0F, 2.0F, 3.0F};
                        // Constant attribute v2 via PerInstance binding (unread by texcoord slice o2): varies across draws/frames.
                        Sm3dlPicaVulkanVertexBinding constVb;
                        constVb.Binding = 1U;
                        constVb.ByteStride = 16U;
                        constVb.InputRate = Sm3dlPicaVertexInputRate::PerInstance;
                        const std::array<float, 4> pulseVec{colorPulse, colorPulse, colorPulse, 1.0F};
                        auto constBytes = std::make_shared<std::vector<uint8_t>>(16U, 0U);
                        std::memcpy(constBytes->data(), pulseVec.data(), 16U);
                        constVb.SharedBytes = std::move(constBytes);
                        plan.VertexBindings.push_back(std::move(constVb));
                        plan.VertexAttributes.push_back({2U, 1U, Sm3dlPicaVertexFormat::Float, 4U, 0U});
                        return plan;
                    };

                    auto prog = makeModeSwitchMovaProg();
                    // 3A: Cold + warm with varying unread v2 color must fold zero-MOVA branch and unwrap 0.95->0.05 to 1.00.
                    for (int pass = 0; pass < 3; ++pass) {
                        Sm3dlPicaVisualFrame f0, f1;
                        f0.Sequence = static_cast<uint64_t>(950U + pass * 2);
                        f1.Sequence = f0.Sequence + 1U;
                        const float pulseA = 0.2F + 0.15F * static_cast<float>(pass);
                        const float pulseB = 0.3F + 0.15F * static_cast<float>(pass);
                        f0.Draws.push_back(makeModeDraw(prog, 1U, 0x55B42001ULL, 0.0F, 0.95F, pulseA));
                        f1.Draws.push_back(makeModeDraw(prog, 2U, 0x55B42001ULL, 0.0F, 0.05F, pulseB));
                        Sm3dlPicaPreparedVisualTransition tr;
                        Sm3dlPicaVisualFrameViewSample mid;
                        Check(tr.Prepare(f0, f1) && tr.Sample(f0, f1, 0.5F, mid) &&
                                  mid.Draws.size() == 1U && mid.Draws[0].VertexUniforms.has_value(),
                              "Wave 55 3A: mode-switched zero-MOVA draw samples");
                        const float midU = mid.Draws[0].VertexUniforms->Floats[30][0];
                        Check(std::fabs(midU - 1.00F) < 0.01F,
                              "Wave 55 3A: mode-switched zero-MOVA c30 unwraps 0.95->0.05 cleanly with pulsing v2");
                    }

                    // 3B: Mode flip between f0 (mode 0) and f1 (mode 1) must not use folded unwrap -> stays safe.
                    {
                        Sm3dlPicaVisualFrame f0, f1;
                        f0.Sequence = 970U;
                        f1.Sequence = 971U;
                        f0.Draws.push_back(makeModeDraw(prog, 1U, 0x55B42002ULL, 0.0F, 0.95F, 0.5F));
                        f1.Draws.push_back(makeModeDraw(prog, 2U, 0x55B42002ULL, 1.0F, 0.05F, 0.5F));
                        Sm3dlPicaPreparedVisualTransition tr;
                        Sm3dlPicaVisualFrameViewSample mid;
                        Check(tr.Prepare(f0, f1) && tr.Sample(f0, f1, 0.5F, mid) &&
                                  mid.Draws.size() == 1U && mid.Draws[0].VertexUniforms.has_value(),
                              "Wave 55 3B: mode-flip draw samples without crash");
                        const float midU = mid.Draws[0].VertexUniforms->Floats[30][0];
                        Check(std::fabs(midU - 0.50F) < 0.01F,
                              "Wave 55 3B: mode flip between frames rejects folded unwrap and stays linear");
                    }

                    // 3C: Active MOVA for position + straight-line non-wrapping UV rotation matrix -> negative fast-hit safe.
                    {
                        auto movaRotProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
                        auto words = std::make_shared<std::vector<uint32_t>>();
                        words->push_back(encodeF1(0x12U, 0U, 0U, 0U, 0U)); // MOVA a0, v0
                        words->push_back(encodeF1(0x00U, 0U, 0x20U + 20U, 0U, 0U) | (1U << 19U)); // ADD o0, c20[a0.x], v0
                        words->push_back(encodeF1(0x01U, 2U, 0x20U + 30U, 1U, 0U)); // DP3 o2, c30, v1
                        words->push_back(0x22U << 26U); // END
                        movaRotProg->ProgramWords = std::move(words);
                        movaRotProg->SwizzleWords = std::make_shared<const std::vector<uint32_t>>(
                            std::initializer_list<uint32_t>{kIdentitySwiz});
                        movaRotProg->MainOffset = 0U;
                        movaRotProg->OutputSemantics.fill({0xFFU, 0xFFU});
                        movaRotProg->OutputSemantics[0] = {0U, 0U};
                        movaRotProg->OutputSemantics[1] = {0U, 1U};
                        movaRotProg->OutputSemantics[2] = {0U, 2U};
                        movaRotProg->OutputSemantics[3] = {0U, 3U};
                        movaRotProg->OutputSemantics[12] = {2U, 0U};
                        movaRotProg->OutputSemantics[13] = {2U, 1U};

                        for (int pass = 0; pass < 2; ++pass) {
                            Sm3dlPicaVisualFrame f0, f1;
                            f0.Sequence = static_cast<uint64_t>(980U + pass * 2);
                            f1.Sequence = f0.Sequence + 1U;
                            auto d0 = makeBranchedTexDraw(movaRotProg, 1U, 0x55B42003ULL, 1.0F);
                            d0.VertexShader.Uniforms.Floats[30] = {1.0F, 0.0F, 0.0F, 0.0F};
                            auto d1 = makeBranchedTexDraw(movaRotProg, 2U, 0x55B42003ULL, 0.0F);
                            d1.VertexShader.Uniforms.Floats[30] = {0.0F, 1.0F, 0.0F, 0.0F};
                            f0.Draws.push_back(std::move(d0));
                            f1.Draws.push_back(std::move(d1));
                            Sm3dlPicaPreparedVisualTransition tr;
                            Sm3dlPicaVisualFrameViewSample mid;
                            Check(tr.Prepare(f0, f1) && tr.Sample(f0, f1, 0.5F, mid) &&
                                      mid.Draws.size() == 1U && mid.Draws[0].VertexUniforms.has_value(),
                                  "Wave 55 3C: active-MOVA rotating UV matrix samples cleanly (cold+warm)");
                            const auto& midC30 = mid.Draws[0].VertexUniforms->Floats[30];
                            Check(std::fabs(midC30[0] - 0.5F) < 0.01F && std::fabs(midC30[1] - 0.5F) < 0.01F,
                                  "Wave 55 3C: active-MOVA rotating UV matrix stays linear (0.5, 0.5)");
                        }
                    }

                    // Wave 56 Item 5: World-origin-invariant camera/view interpolation
                    // eliminates +-3 px near-ground sag when orbiting at large world
                    // coordinates (|camPos| = 5000), while preserving exact linear
                    // translation for local spinning objects under !HasModel.
                    {
                        const auto encDp4 = [](uint32_t dst, uint32_t src1, uint32_t src2, uint32_t swz) -> uint32_t {
                            return (0x02U << 26U) | (dst << 21U) | (src1 << 12U) | (src2 << 7U) | swz;
                        };
                        const auto encSwz = [](uint32_t mask) -> uint32_t {
                            return (mask & 0xFU) | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
                        };
                        auto camSwz = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                            encSwz(0xFU), encSwz(0x8U), encSwz(0x4U), encSwz(0x2U), encSwz(0x1U),
                        });
                        // Non-NW4C DP4 shader: View at c4..c6 -> r0, Proj at c0..c3 -> o0.
                        auto camWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                            encDp4(16U, 32U + 4U, 0U, 1U),
                            encDp4(16U, 32U + 5U, 0U, 2U),
                            encDp4(16U, 32U + 6U, 0U, 3U),
                            encDp4(0U, 32U + 0U, 16U, 1U),
                            encDp4(0U, 32U + 1U, 16U, 2U),
                            encDp4(0U, 32U + 2U, 16U, 3U),
                            encDp4(0U, 32U + 3U, 16U, 4U),
                            0x22U << 26U,
                        });
                        auto camOnlyProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
                        camOnlyProg->ProgramWords = camWords;
                        camOnlyProg->SwizzleWords = camSwz;
                        camOnlyProg->OutputSemantics[0] = {0U, 0U};
                        camOnlyProg->OutputSemantics[1] = {0U, 1U};
                        camOnlyProg->OutputSemantics[2] = {0U, 2U};
                        camOnlyProg->OutputSemantics[3] = {0U, 3U};
                        camOnlyProg->UsesWorldProjectionRows = false;

                        // Non-NW4C DP4 shader with separate Model (c8..c10), View (c4..c6), Proj (c0..c3).
                        auto camModelWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                            encDp4(17U, 32U + 8U, 0U, 1U),
                            encDp4(17U, 32U + 9U, 0U, 2U),
                            encDp4(17U, 32U + 10U, 0U, 3U),
                            encDp4(16U, 32U + 4U, 17U, 1U),
                            encDp4(16U, 32U + 5U, 17U, 2U),
                            encDp4(16U, 32U + 6U, 17U, 3U),
                            encDp4(0U, 32U + 0U, 16U, 1U),
                            encDp4(0U, 32U + 1U, 16U, 2U),
                            encDp4(0U, 32U + 2U, 16U, 3U),
                            encDp4(0U, 32U + 3U, 16U, 4U),
                            0x22U << 26U,
                        });
                        auto camModelProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
                        camModelProg->ProgramWords = camModelWords;
                        camModelProg->SwizzleWords = camSwz;
                        camModelProg->OutputSemantics[0] = {0U, 0U};
                        camModelProg->OutputSemantics[1] = {0U, 1U};
                        camModelProg->OutputSemantics[2] = {0U, 2U};
                        camModelProg->OutputSemantics[3] = {0U, 3U};
                        camModelProg->UsesWorldProjectionRows = false;

                        auto makeOrbitView = [](float yawDeg, float cx, float cy, float cz) {
                            const float r = yawDeg * 3.14159265358979323846F / 180.0F;
                            const float c = std::cos(r);
                            const float s = std::sin(r);
                            // V = [R | -R*C]
                            const float tx = -(c * cx - s * cz);
                            const float ty = -cy;
                            const float tz = -(s * cx + c * cz);
                            return std::array<std::array<float, 4>, 3>{{
                                {c, 0.0F, -s, tx},
                                {0.0F, 1.0F, 0.0F, ty},
                                {s, 0.0F, c, tz},
                            }};
                        };
                        auto makeViewDraw = [&](uint64_t subId,
                                                std::shared_ptr<const Sm3dlPicaTemporalVertexProgram> prog,
                                                const std::array<std::array<float, 4>, 3>& viewRows,
                                                bool withIdentityModel = false,
                                                float extraShift = 0.0F) {
                            Sm3dlPicaVulkanDrawPlan d;
                            d.SubmissionId = subId;
                            d.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                            d.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
                            d.Composition.TemporalIdentity = {7701U, 0x5605U, 0x100U, 1U, 1U};
                            d.VertexShader.StateKey = withIdentityModel ? 0x56051011ULL : 0x56051001ULL;
                            d.FragmentShader.StateKey = 0x56051002ULL;
                            d.VertexShader.TemporalProgram = std::move(prog);
                            d.State.Framebuffer.ColorPhysicalAddress = kTopColor;
                            d.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
                            d.State.Framebuffer.Width = 240U;
                            d.State.Framebuffer.Height = 400U;
                            d.State.Viewport.HalfWidth = 120.0F;
                            d.State.Viewport.HalfHeight = 200.0F;
                            d.State.Viewport.DepthRange = 1.0F;
                            d.VertexCount = 24U;
                            auto& f = d.VertexShader.Uniforms.Floats;
                            f[0] = {0.0F, 2.4142136F, 0.0F, 0.0F};
                            f[1] = {-1.4485281F, 0.0F, 0.0F, 0.0F};
                            f[2] = {0.0F, 0.0F, -1.0F, -2.0F};
                            f[3] = {0.0F, 0.0F, -1.0F, 0.0F};
                            f[4] = viewRows[0];
                            f[5] = viewRows[1];
                            f[6] = viewRows[2];
                            if (withIdentityModel) {
                                f[8] = {1.0F, 0.0F, 0.0F, extraShift};
                                f[9] = {0.0F, 1.0F, 0.0F, 0.0F};
                                f[10] = {0.0F, 0.0F, 1.0F, 0.0F};
                            }
                            return d;
                        };

                        // (a) Camera orbiting 3 deg in place at |camPos| = 5000 (both !HasModel and HasModel).
                        const auto v0 = makeOrbitView(0.0F, 5000.0F, 100.0F, 0.0F);
                        const auto v1 = makeOrbitView(3.0F, 5000.0F, 100.0F, 0.0F);
                        const auto vExact = makeOrbitView(1.5F, 5000.0F, 100.0F, 0.0F);
                        for (int mode = 0; mode < 2; ++mode) {
                            const bool hasModel = (mode == 1);
                            Sm3dlPicaVisualFrame f0, f1;
                            f0.Sequence = static_cast<uint64_t>(990U + mode * 2);
                            f1.Sequence = f0.Sequence + 1U;
                            f0.TopTransfer.InputPhysicalAddress = kTopColor;
                            f0.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
                            f1.TopTransfer.InputPhysicalAddress = kTopColor;
                            f1.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
                            f0.Draws.push_back(makeViewDraw(1U, hasModel ? camModelProg : camOnlyProg, v0, hasModel, 0.0F));
                            f1.Draws.push_back(makeViewDraw(2U, hasModel ? camModelProg : camOnlyProg, v1, hasModel, hasModel ? 0.5F : 0.0F));
                            Sm3dlPicaPreparedVisualTransition tr;
                            Sm3dlPicaVisualFrameViewSample mid;
                            Check(tr.Prepare(f0, f1) && tr.Sample(f0, f1, 0.5F, mid) &&
                                      mid.Draws.size() == 1U && mid.Draws[0].VertexUniforms.has_value(),
                                  "Wave 56-5a: large-world orbiting camera view samples cleanly");
                            const auto& mf = mid.Draws[0].VertexUniforms->Floats;
                            // Evaluate ground point directly under camera (5000, 100, -50).
                            const float px = 5000.0F, py = 100.0F, pz = -50.0F;
                            const float vx = mf[4][0] * px + mf[4][1] * py + mf[4][2] * pz + mf[4][3];
                            const float vz = mf[6][0] * px + mf[6][1] * py + mf[6][2] * pz + mf[6][3];
                            const float ex = vExact[0][0] * px + vExact[0][1] * py + vExact[0][2] * pz + vExact[0][3];
                            const float ez = vExact[2][0] * px + vExact[2][1] * py + vExact[2][2] * pz + vExact[2][3];
                            Check(std::fabs(vx - ex) < 1e-2F && std::fabs(vz - ez) < 1e-2F,
                                  "Wave 56-5a: near-ground point under orbiting camera has zero radial sag");
                        }

                        // (b) Negative test: local spinning object at fixed view-space
                        //     translation (5000, 0, -20) under !HasModel must NOT orbit!
                        {
                            const float r1 = 3.0F * 3.14159265358979323846F / 180.0F;
                            const std::array<std::array<float, 4>, 3> spin0{{
                                {1.0F, 0.0F, 0.0F, 5000.0F},
                                {0.0F, 1.0F, 0.0F, 0.0F},
                                {0.0F, 0.0F, 1.0F, -20.0F},
                            }};
                            const std::array<std::array<float, 4>, 3> spin1{{
                                {std::cos(r1), 0.0F, -std::sin(r1), 5000.0F},
                                {0.0F, 1.0F, 0.0F, 0.0F},
                                {std::sin(r1), 0.0F, std::cos(r1), -20.0F},
                            }};
                            Sm3dlPicaVisualFrame f0, f1;
                            f0.Sequence = 994U;
                            f1.Sequence = 995U;
                            f0.TopTransfer.InputPhysicalAddress = kTopColor;
                            f0.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
                            f1.TopTransfer.InputPhysicalAddress = kTopColor;
                            f1.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
                            f0.Draws.push_back(makeViewDraw(1U, camOnlyProg, spin0));
                            f1.Draws.push_back(makeViewDraw(2U, camOnlyProg, spin1));
                            Sm3dlPicaPreparedVisualTransition tr;
                            Sm3dlPicaVisualFrameViewSample mid;
                            Check(tr.Prepare(f0, f1) && tr.Sample(f0, f1, 0.5F, mid) &&
                                      mid.Draws.size() == 1U && mid.Draws[0].VertexUniforms.has_value(),
                                  "Wave 56-5b: local spinning object under !HasModel samples cleanly");
                            const auto& mf = mid.Draws[0].VertexUniforms->Floats;
                            Check(std::fabs(mf[4][3] - 5000.0F) < 1e-3F &&
                                      std::fabs(mf[6][3] - (-20.0F)) < 1e-3F,
                                  "Wave 56-5b: local spinning object keeps exact fixed translation (zero orbit wobble)");
                        }

                        // Wave 56B-1: Scale = 0.01 view-space matrix under !HasModel
                        // (requireOriginDominance = true) with camera walk dc_view = 5.0
                        // and 3 deg orbit at |t| = 5000. Without view-space scaling of
                        // (cB - cA), |dc_obj|^2 = 500^2 = 250000 > |dt|^2 = 262^2,
                        // falsely rejecting origin dominance and causing ~1.71 units sag.
                        {
                            auto makeScaledOrbitView = [](float yawDeg, float scale, float cxView, float cyView,
                                                          float czView) {
                                const float r = yawDeg * 3.14159265358979323846F / 180.0F;
                                const float c = std::cos(r);
                                const float s = std::sin(r);
                                const float tx = -(c * cxView - s * czView);
                                const float ty = -cyView;
                                const float tz = -(s * cxView + c * czView);
                                return std::array<std::array<float, 4>, 3>{{
                                    {scale * c, 0.0F, -scale * s, tx},
                                    {0.0F, scale, 0.0F, ty},
                                    {scale * s, 0.0F, scale * c, tz},
                                }};
                            };
                            const float kScale = 0.01F;
                            const auto sv0 = makeScaledOrbitView(0.0F, kScale, 5000.0F, 100.0F, 0.0F);
                            const auto sv1 = makeScaledOrbitView(3.0F, kScale, 5005.0F, 100.0F, 0.0F);
                            const auto svExact = makeScaledOrbitView(1.5F, kScale, 5002.5F, 100.0F, 0.0F);
                            Sm3dlPicaVisualFrame f0, f1;
                            f0.Sequence = 996U;
                            f1.Sequence = 997U;
                            f0.TopTransfer.InputPhysicalAddress = kTopColor;
                            f0.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
                            f1.TopTransfer.InputPhysicalAddress = kTopColor;
                            f1.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
                            f0.Draws.push_back(makeViewDraw(1U, camOnlyProg, sv0));
                            f1.Draws.push_back(makeViewDraw(2U, camOnlyProg, sv1));
                            Sm3dlPicaPreparedVisualTransition tr;
                            Sm3dlPicaVisualFrameViewSample mid;
                            Check(tr.Prepare(f0, f1) && tr.Sample(f0, f1, 0.5F, mid) &&
                                      mid.Draws.size() == 1U && mid.Draws[0].VertexUniforms.has_value(),
                                  "Wave 56B-1a: 0.01-scaled orbiting view samples cleanly");
                            const auto& mf = mid.Draws[0].VertexUniforms->Floats;
                            // Object-space ground vertex at (500250, 10000, -5000) maps to view ~(0, 0, -50).
                            const float px = 500250.0F, py = 10000.0F, pz = -5000.0F;
                            const float vx = mf[4][0] * px + mf[4][1] * py + mf[4][2] * pz + mf[4][3];
                            const float vz = mf[6][0] * px + mf[6][1] * py + mf[6][2] * pz + mf[6][3];
                            const float ex = svExact[0][0] * px + svExact[0][1] * py + svExact[0][2] * pz + svExact[0][3];
                            const float ez = svExact[2][0] * px + svExact[2][1] * py + svExact[2][2] * pz + svExact[2][3];
                            Check(std::fabs(vx - ex) < 1e-2F && std::fabs(vz - ez) < 1e-2F,
                                  "Wave 56B-1a: 0.01-scaled orbiting view has zero radial sag");

                            // Negative: 0.01-scaled spinning local object at fixed view translation.
                            const float r1 = 3.0F * 3.14159265358979323846F / 180.0F;
                            const std::array<std::array<float, 4>, 3> sSpin0{{
                                {kScale, 0.0F, 0.0F, 5000.0F},
                                {0.0F, kScale, 0.0F, 0.0F},
                                {0.0F, 0.0F, kScale, -20.0F},
                            }};
                            const std::array<std::array<float, 4>, 3> sSpin1{{
                                {kScale * std::cos(r1), 0.0F, -kScale * std::sin(r1), 5000.0F},
                                {0.0F, kScale, 0.0F, 0.0F},
                                {kScale * std::sin(r1), 0.0F, kScale * std::cos(r1), -20.0F},
                            }};
                            Sm3dlPicaVisualFrame fs0, fs1;
                            fs0.Sequence = 998U;
                            fs1.Sequence = 999U;
                            fs0.TopTransfer.InputPhysicalAddress = kTopColor;
                            fs0.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
                            fs1.TopTransfer.InputPhysicalAddress = kTopColor;
                            fs1.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
                            fs0.Draws.push_back(makeViewDraw(1U, camOnlyProg, sSpin0));
                            fs1.Draws.push_back(makeViewDraw(2U, camOnlyProg, sSpin1));
                            Sm3dlPicaPreparedVisualTransition trSpin;
                            Sm3dlPicaVisualFrameViewSample midSpin;
                            Check(trSpin.Prepare(fs0, fs1) && trSpin.Sample(fs0, fs1, 0.5F, midSpin) &&
                                      midSpin.Draws.size() == 1U && midSpin.Draws[0].VertexUniforms.has_value(),
                                  "Wave 56B-1b: 0.01-scaled spinning local object samples cleanly");
                            const auto& ms = midSpin.Draws[0].VertexUniforms->Floats;
                            Check(std::fabs(ms[4][3] - 5000.0F) < 1e-3F &&
                                      std::fabs(ms[6][3] - (-20.0F)) < 1e-3F,
                                  "Wave 56B-1b: 0.01-scaled spinning local object keeps exact fixed translation");
                        }

                        // Wave 56B-2: ApplyRigidUniformMatrixGroups non-NW4C MOVA palette path
                        // with 0.01-scaled orbiting view-space bone slots (c20..c25) vs fixed
                        // spinning bone slots.
                        {
                            auto encDp4Idx = [](uint32_t dst, uint32_t src1, uint32_t idx, uint32_t src2, uint32_t swz) {
                                return (0x02U << 26U) | ((dst & 0x1FU) << 21U) | ((idx & 0x3U) << 19U) |
                                       ((src1 & 0x7FU) << 12U) | ((src2 & 0x1FU) << 7U) | (swz & 0x7FU);
                            };
                            auto palWords = std::make_shared<const std::vector<uint32_t>>(std::vector<uint32_t>{
                                encDp4Idx(16U, 32U + 20U, 1U, 0U, 1U),
                                encDp4Idx(16U, 32U + 21U, 1U, 0U, 2U),
                                encDp4Idx(16U, 32U + 22U, 1U, 0U, 3U),
                                encDp4(0U, 32U + 0U, 16U, 1U),
                                encDp4(0U, 32U + 1U, 16U, 2U),
                                encDp4(0U, 32U + 2U, 16U, 3U),
                                encDp4(0U, 32U + 3U, 16U, 4U),
                                0x22U << 26U,
                            });
                            auto palProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
                            palProg->ProgramWords = palWords;
                            palProg->SwizzleWords = camSwz;
                            palProg->UsesAddressRegister = true;
                            palProg->OutputSemantics[0] = {0U, 0U};
                            palProg->OutputSemantics[1] = {0U, 1U};
                            palProg->OutputSemantics[2] = {0U, 2U};
                            palProg->OutputSemantics[3] = {0U, 3U};
                            palProg->UsesWorldProjectionRows = false;

                            auto makeScaledOrbit = [](float yawDeg, float scale, float cxView, float cyView,
                                                      float czView) {
                                const float r = yawDeg * 3.14159265358979323846F / 180.0F;
                                const float c = std::cos(r);
                                const float s = std::sin(r);
                                return std::array<std::array<float, 4>, 3>{{
                                    {scale * c, 0.0F, -scale * s, -(c * cxView - s * czView)},
                                    {0.0F, scale, 0.0F, -cyView},
                                    {scale * s, 0.0F, scale * c, -(s * cxView + c * czView)},
                                }};
                            };
                            const float kScale = 0.01F;
                            const auto b0s0 = makeScaledOrbit(0.0F, kScale, 5000.0F, 100.0F, 0.0F);
                            const auto b1s0 = makeScaledOrbit(3.0F, kScale, 5005.0F, 100.0F, 0.0F);
                            const auto bEs0 = makeScaledOrbit(1.5F, kScale, 5002.5F, 100.0F, 0.0F);
                            const auto b0s1 = makeScaledOrbit(0.0F, kScale, 4800.0F, 120.0F, 30.0F);
                            const auto b1s1 = makeScaledOrbit(3.0F, kScale, 4805.0F, 120.0F, 30.0F);
                            const auto bEs1 = makeScaledOrbit(1.5F, kScale, 4802.5F, 120.0F, 30.0F);
                            const auto identityView = makeScaledOrbit(0.0F, 1.0F, 0.0F, 0.0F, 0.0F);

                            auto makePalDraw = [&](uint64_t subId,
                                                   const std::array<std::array<float, 4>, 3>& slot0,
                                                   const std::array<std::array<float, 4>, 3>& slot1) {
                                auto d = makeViewDraw(subId, palProg, identityView);
                                d.VertexShader.StateKey = 0x560B2001ULL;
                                auto& f = d.VertexShader.Uniforms.Floats;
                                f[20] = slot0[0]; f[21] = slot0[1]; f[22] = slot0[2];
                                f[23] = slot1[0]; f[24] = slot1[1]; f[25] = slot1[2];
                                return d;
                            };
                            Sm3dlPicaVisualFrame f0, f1;
                            f0.Sequence = 1000U;
                            f1.Sequence = 1001U;
                            f0.TopTransfer.InputPhysicalAddress = kTopColor;
                            f0.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
                            f1.TopTransfer.InputPhysicalAddress = kTopColor;
                            f1.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
                            f0.Draws.push_back(makePalDraw(1U, b0s0, b0s1));
                            f1.Draws.push_back(makePalDraw(2U, b1s0, b1s1));
                            Sm3dlPicaPreparedVisualTransition tr;
                            Sm3dlPicaVisualFrameViewSample mid;
                            Check(tr.Prepare(f0, f1) && tr.Sample(f0, f1, 0.5F, mid) &&
                                      mid.Draws.size() == 1U && mid.Draws[0].VertexUniforms.has_value(),
                                  "Wave 56B-2a: non-NW4C 0.01-scaled orbiting palette samples cleanly");
                            const auto& mf = mid.Draws[0].VertexUniforms->Floats;
                            Check(std::fabs(mf[20][3] - bEs0[0][3]) < 1e-2F &&
                                      std::fabs(mf[22][3] - bEs0[2][3]) < 1e-2F &&
                                      std::fabs(mf[23][3] - bEs1[0][3]) < 1e-2F &&
                                      std::fabs(mf[25][3] - bEs1[2][3]) < 1e-2F,
                                  "Wave 56B-2a: non-NW4C 0.01-scaled orbiting palette bones have zero radial sag");

                            // Negative: fixed-translation 0.01-scaled spinning bones keep exact translation.
                            const float r1 = 3.0F * 3.14159265358979323846F / 180.0F;
                            const std::array<std::array<float, 4>, 3> pSpin0{{
                                {kScale, 0.0F, 0.0F, 5000.0F},
                                {0.0F, kScale, 0.0F, 0.0F},
                                {0.0F, 0.0F, kScale, -20.0F},
                            }};
                            const std::array<std::array<float, 4>, 3> pSpin1{{
                                {kScale * std::cos(r1), 0.0F, -kScale * std::sin(r1), 5000.0F},
                                {0.0F, kScale, 0.0F, 0.0F},
                                {kScale * std::sin(r1), 0.0F, kScale * std::cos(r1), -20.0F},
                            }};
                            Sm3dlPicaVisualFrame fs0, fs1;
                            fs0.Sequence = 1002U;
                            fs1.Sequence = 1003U;
                            fs0.TopTransfer.InputPhysicalAddress = kTopColor;
                            fs0.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
                            fs1.TopTransfer.InputPhysicalAddress = kTopColor;
                            fs1.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
                            fs0.Draws.push_back(makePalDraw(1U, pSpin0, pSpin0));
                            fs1.Draws.push_back(makePalDraw(2U, pSpin1, pSpin1));
                            Sm3dlPicaPreparedVisualTransition trSpin;
                            Sm3dlPicaVisualFrameViewSample midSpin;
                            Check(trSpin.Prepare(fs0, fs1) && trSpin.Sample(fs0, fs1, 0.5F, midSpin) &&
                                      midSpin.Draws.size() == 1U && midSpin.Draws[0].VertexUniforms.has_value(),
                                  "Wave 56B-2b: 0.01-scaled spinning palette bones sample cleanly");
                            const auto& ms = midSpin.Draws[0].VertexUniforms->Floats;
                            Check(std::fabs(ms[20][3] - 5000.0F) < 1e-3F &&
                                      std::fabs(ms[22][3] - (-20.0F)) < 1e-3F,
                                  "Wave 56B-2b: 0.01-scaled spinning palette bones keep exact fixed translation");
                        }

                        // Wave 56B-3: Extended 507-word CMB shader (kSm3dlCmbExtendedAffineLayout):
                        // v7 bone indices (slots 0..15), c91.w influence count, SE(3) factored
                        // motion at Scale = 0.01 / |t| = 5000, and DescribeSm3dlTextureTranslations
                        // (v4/v5/v6 inputs, c92 == 0/2/3/4 and mode == 1 excluded, Repeat unwrap).
                        {
                            auto extCmbProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
                            extCmbProg->AffineLayout = kSm3dlCmbExtendedAffineLayout;
                            extCmbProg->CmbTextureCoordinates = {true, true, true};
                            extCmbProg->UsesAddressRegister = true;
                            extCmbProg->UsesWorldProjectionRows = false;

                            auto makeScaledOrbit = [](float yawDeg, float scale, float cxView, float cyView,
                                                      float czView) {
                                const float r = yawDeg * 3.14159265358979323846F / 180.0F;
                                const float c = std::cos(r);
                                const float s = std::sin(r);
                                return std::array<std::array<float, 4>, 3>{{
                                    {scale * c, 0.0F, -scale * s, -(c * cxView - s * czView)},
                                    {0.0F, scale, 0.0F, -cyView},
                                    {scale * s, 0.0F, scale * c, -(s * cxView + c * czView)},
                                }};
                            };
                            const float kScale = 0.01F;
                            const auto idView = makeScaledOrbit(0.0F, 1.0F, 0.0F, 0.0F, 0.0F);
                            const auto m0a = makeScaledOrbit(0.0F, kScale, 5000.0F, 100.0F, 0.0F);
                            const auto m0b = makeScaledOrbit(3.0F, kScale, 5000.0F, 100.0F, 0.0F);
                            const auto m0e = makeScaledOrbit(1.5F, kScale, 5000.0F, 100.0F, 0.0F);
                            const auto m15a = makeScaledOrbit(0.0F, kScale, 4900.0F, 110.0F, 20.0F);
                            const auto m15b = makeScaledOrbit(3.0F, kScale, 4900.0F, 110.0F, 20.0F);
                            const auto m15e = makeScaledOrbit(1.5F, kScale, 4900.0F, 110.0F, 20.0F);

                            auto boneBytes = std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{
                                0U, 7U, 15U, 0U,
                                15U, 0U, 7U, 0U,
                                7U, 15U, 0U, 0U,
                            });
                            auto makeExtCmbDraw = [&](uint64_t subId, float yawDeg, float scrollU,
                                                      std::shared_ptr<const std::vector<uint8_t>> bones) {
                                auto d = makeViewDraw(subId, extCmbProg, idView);
                                d.VertexShader.StateKey = 0x560B3001ULL;
                                d.VertexCount = 3U;
                                d.State.Textures[0].Enabled = true;
                                d.State.Textures[0].Type = 0U;
                                d.State.Textures[0].WrapS = 2U; // Repeat
                                d.State.Textures[0].WrapT = 2U;
                                Sm3dlPicaVulkanVertexBinding vb{};
                                vb.Binding = 0U;
                                vb.ByteStride = 4U;
                                vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
                                vb.SharedBytes = std::move(bones);
                                vb.SharedByteSize = 12U;
                                d.VertexBindings.push_back(std::move(vb));
                                Sm3dlPicaVulkanVertexAttribute attr{};
                                attr.Location = 7U; // v7 bone indices (extended CMB)
                                attr.Binding = 0U;
                                attr.Format = Sm3dlPicaVertexFormat::UnsignedByte;
                                attr.ComponentCount = 4U;
                                attr.ByteOffset = 0U;
                                d.VertexAttributes.push_back(attr);
                                auto& u = d.VertexShader.Uniforms;
                                u.BooleanMask = 2U | 4U | 8U | (1U << 6U); // b1 UV, b2 skin, b3 multi, b6 uv0 scale
                                auto& f = u.Floats;
                                f[10] = {1.0F, 0.0F, 0.0F, scrollU};
                                f[11] = {0.0F, 1.0F, 0.0F, 0.0F};
                                const auto s0 = (yawDeg == 0.0F) ? m0a : m0b;
                                const auto s15 = (yawDeg == 0.0F) ? m15a : m15b;
                                f[20] = s0[0]; f[21] = s0[1]; f[22] = s0[2];
                                f[20 + 7 * 3 + 0] = s0[0]; f[20 + 7 * 3 + 1] = s0[1]; f[20 + 7 * 3 + 2] = s0[2];
                                f[20 + 15 * 3 + 0] = s15[0]; f[20 + 15 * 3 + 1] = s15[1]; f[20 + 15 * 3 + 2] = s15[2];
                                f[89] = {0.0F, 0.0F, 0.0F, 0.0F};  // mode 0, uv0 source 0
                                f[91] = {1.0F, 1.0F, 1.0F, 3.0F};  // c91.w = 3 bone influences
                                f[92] = {1.0F, 2.0F, 0.0F, 99.0F}; // c92.w ignored for extended CMB
                                f[93] = {0.0F, 1.0F, 2.0F, 3.0F};
                                f[94] = {0.0F, 0.0F, 0.5F, 1.0F};
                                f[95] = {3.0F, 4.0F, 0.0F, 0.0F};
                                return d;
                            };
                            Sm3dlPicaVisualFrame f0, f1;
                            f0.Sequence = 1004U;
                            f1.Sequence = 1005U;
                            f0.TopTransfer.InputPhysicalAddress = kTopColor;
                            f0.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
                            f1.TopTransfer.InputPhysicalAddress = kTopColor;
                            f1.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
                            f0.Draws.push_back(makeExtCmbDraw(1U, 0.0F, 0.9F, boneBytes));
                            f1.Draws.push_back(makeExtCmbDraw(2U, 3.0F, 0.1F, boneBytes));
                            Sm3dlPicaPreparedVisualTransition tr;
                            Sm3dlPicaVisualFrameViewSample mid;
                            Check(tr.Prepare(f0, f1) && tr.Sample(f0, f1, 0.5F, mid) &&
                                      mid.Draws.size() == 1U && mid.Draws[0].VertexUniforms.has_value(),
                                  "Wave 56B-3a: extended 507-word CMB draw samples cleanly via factored SE(3)");
                            const auto& mf = mid.Draws[0].VertexUniforms->Floats;
                            Check(std::fabs(mf[20][3] - m0e[0][3]) < 1e-2F &&
                                      std::fabs(mf[22][3] - m0e[2][3]) < 1e-2F &&
                                      std::fabs(mf[20 + 15 * 3 + 0][3] - m15e[0][3]) < 1e-2F &&
                                      std::fabs(mf[20 + 15 * 3 + 2][3] - m15e[2][3]) < 1e-2F,
                                  "Wave 56B-3a: extended CMB slot 0 and slot 15 have zero radial camera sag");
                            Check(std::fabs(mf[10][3] - 1.0F) < 1e-3F,
                                  "Wave 56B-3a: extended CMB periodic Repeat scroll 0.9->0.1 unwraps to 1.0");

                            // Unit-level DescribeSm3dlTextureTranslations checks for extended CMB.
                            Sm3dlPicaDecodedDrawState texState{};
                            for (size_t uIdx = 0U; uIdx < 3U; ++uIdx) {
                                texState.Textures[uIdx].Enabled = true;
                                texState.Textures[uIdx].Type = 0U;
                                texState.Textures[uIdx].WrapS = 2U;
                                texState.Textures[uIdx].WrapT = 2U;
                            }
                            const Sm3dlCmbTextureCoordinates allCmb{true, true, true};
                            auto extFloats = f0.Draws[0].VertexShader.Uniforms.Floats;
                            extFloats[89] = {1.0F, 2.0F, 0.0F, 0.0F}; // mode 0, selectors {1, 2, 0}
                            extFloats[92] = {1.0F, 2.0F, 0.0F, 0.0F}; // coord0 UV, coord1 proj(2), coord2 off(0)
                            const uint32_t allBools = 2U | (1U << 6U) | (1U << 7U) | (1U << 8U);
                            const auto extModelDesc = DescribeSm3dlTextureTranslations(
                                allCmb, extFloats, allBools, texState, 0U, /*extendedVariant=*/true);
                            Check(extModelDesc[0].Available() && extModelDesc[0].UniformRow == 10U &&
                                      extModelDesc[0].InputRegister == 5U && // 4 + selector(1) = v5
                                      extModelDesc[1].Available() && extModelDesc[1].UniformRow == 11U &&
                                      !extModelDesc[2].Available() && !extModelDesc[3].Available() &&
                                      !extModelDesc[4].Available() && !extModelDesc[5].Available(),
                                  "Wave 56B-3b: extended CMB model mode maps v4..v6 and excludes c92==0 and c92==2");
                            extFloats[89][3] = 1.0F; // mode 1 excluded on extended CMB
                            const auto extMode1Desc = DescribeSm3dlTextureTranslations(
                                allCmb, extFloats, allBools, texState, 0U, /*extendedVariant=*/true);
                            Check(!extMode1Desc[0].Available() && !extMode1Desc[2].Available() && !extMode1Desc[4].Available(),
                                  "Wave 56B-3b: extended CMB mode 1 excludes canonical UV unwrapping");
                            extFloats[89][3] = 2.0F; // board mode ignores c92
                            extFloats[92] = {2.0F, 3.0F, 4.0F, 0.0F};
                            const auto extBoardDesc = DescribeSm3dlTextureTranslations(
                                allCmb, extFloats, allBools, texState, 0U, /*extendedVariant=*/true);
                            Check(extBoardDesc[0].Available() && extBoardDesc[0].InputRegister == 5U &&
                                      extBoardDesc[2].Available() && extBoardDesc[2].InputRegister == 6U &&
                                      extBoardDesc[4].Available() && extBoardDesc[4].InputRegister == 4U,
                                  "Wave 56B-3b: extended CMB board mode unwraps all 3 coords using v4..v6");
                        }
                    }
                }
            }
        }

        SetSm3dlPicaVisualCarryCameraRowsOverride(-1);
        SetSm3dlPicaVisualCarryParticlesOverride(-1);
        SetSm3dlPicaVisualRigidMatrixBlendOverride(-1);
        SetSm3dlPicaVisualWeakPairPolicy(-1);
        SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
    }

}

#if defined(__GNUC__)
__attribute__((noinline))
#endif
void RunWeakPairsSectionE() {
    // Paused-frame HideHud detection (`Sm3dlPicaVisualFrameHasHideableHud`) and
    // live-preview HUD stripping (`ViewSm3dlPicaVisualFrameForHudPreview`).
    {
        Sm3dlPicaVisualFrame frame;
        frame.Sequence = 90001U;
        frame.TopTransfer.InputPhysicalAddress = kTopColor;
        frame.TopTransfer.OutputPhysicalAddress = 0x1F000000U;

        Sm3dlPicaVulkanDrawPlan worldDraw{};
        worldDraw.SubmissionId = 1U;
        worldDraw.VertexCount = 6U;
        frame.Draws.push_back(worldDraw);
        Check(!Sm3dlPicaVisualFrameHasHideableHud(frame),
              "HideableHud: world-only frame reports false");

        Sm3dlPicaVulkanDrawPlan nonHideableHud{};
        nonHideableHud.SubmissionId = 2U;
        nonHideableHud.VertexCount = 6U;
        nonHideableHud.HudViewportLinear.Active = true;
        nonHideableHud.HudViewportLinear.Hideable = false;
        frame.Draws.push_back(nonHideableHud);

        Sm3dlPicaVulkanDrawPlan inactiveHideable{};
        inactiveHideable.SubmissionId = 3U;
        inactiveHideable.VertexCount = 6U;
        inactiveHideable.HudViewportLinear.Active = false;
        inactiveHideable.HudViewportLinear.Hideable = true;
        frame.Draws.push_back(inactiveHideable);
        Check(!Sm3dlPicaVisualFrameHasHideableHud(frame),
              "HideableHud: non-hideable or inactive HUD tags report false");

        Sm3dlPicaVulkanDrawPlan hideableHud{};
        hideableHud.SubmissionId = 4U;
        hideableHud.VertexCount = 6U;
        hideableHud.HudViewportLinear.Active = true;
        hideableHud.HudViewportLinear.Hideable = true;
        frame.Draws.push_back(hideableHud);
        Check(Sm3dlPicaVisualFrameHasHideableHud(frame),
              "HideableHud: active hideable HUD draw reports true");

        Sm3dlPicaVisualFrameViewSample previewHidden;
        std::vector<std::pair<Sm3dlPicaVulkanDrawPlan*, Sm3dlPicaScissorState>> savedScissors;
        Check(ViewSm3dlPicaVisualFrameForHudPreview(frame, 1.0F, /*hideHud=*/true,
                                                    previewHidden, savedScissors) &&
                  previewHidden.Draws.size() == 3U &&
                  previewHidden.Draws[0].BasePlan->SubmissionId == 1U &&
                  previewHidden.Draws[1].BasePlan->SubmissionId == 2U &&
                  previewHidden.Draws[2].BasePlan->SubmissionId == 3U,
              "HideableHud: live preview with hideHud=true strips active hideable HUD draw");

        Sm3dlPicaVisualFrameViewSample previewVisible;
        Check(ViewSm3dlPicaVisualFrameForHudPreview(frame, 1.0F, /*hideHud=*/false,
                                                    previewVisible, savedScissors) &&
                  previewVisible.Draws.size() == 4U,
              "HideableHud: live preview with hideHud=false keeps all draws");
    }

    // Dynamic ring-VBO 3D world projectile/trail matching and 60 FPS position-only
    // PerVertex interpolation on non-NW4C titles (rotating DataOffset/BaseVertex/
    // raw IndexBytes, multi-instance bipartite matching, spawn/despawn velocity
    // safety, bone-attached vs world-space disambiguation, and teleport rejection).
    {
        SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
        SetSm3dlPicaVisualWeakPairPolicy(1);

        const auto swizDesc = [](uint32_t mask) noexcept -> uint32_t {
            return (mask & 0xFU) | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
        };
        const auto encDp4 = [](uint32_t dest, uint32_t cRow, uint32_t src2, uint32_t swizIdx) noexcept -> uint32_t {
            return (0x02U << 26U) | ((dest & 0x1FU) << 21U) |
                   (((32U + cRow) & 0x7FU) << 12U) | ((src2 & 0x1FU) << 7U) | (swizIdx & 0x7FU);
        };
        const auto encMov = [](uint32_t dest, uint32_t src1, uint32_t swizIdx) noexcept -> uint32_t {
            return (0x13U << 26U) | ((dest & 0x1FU) << 21U) |
                   ((src1 & 0x7FU) << 12U) | (swizIdx & 0x7FU);
        };
        constexpr uint32_t kOpEnd = 0x22U;
        // Swizzle table: 0=xyzw, 1=x, 2=y, 3=z, 4=w
        auto swiz = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            swizDesc(0xFU), swizDesc(0x8U), swizDesc(0x4U), swizDesc(0x2U), swizDesc(0x1U),
        });
        // Shader: bone0 (c19..c21) * v0 -> r16; model (c8..c10) * r16 -> r17;
        // view (c4..c6) * r17 -> r18; proj (c0..c3) * r18 -> o0; END.
        // c11 holds {0, 0, 0, 1} for homogeneous w=1 between 3x4 stages.
        auto words = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
            encDp4(16U, 19U, 0U, 1U),
            encDp4(16U, 20U, 0U, 2U),
            encDp4(16U, 21U, 0U, 3U),
            encMov(16U, 32U + 11U, 4U),
            encDp4(17U, 8U, 16U, 1U),
            encDp4(17U, 9U, 16U, 2U),
            encDp4(17U, 10U, 16U, 3U),
            encMov(17U, 32U + 11U, 4U),
            encDp4(18U, 4U, 17U, 1U),
            encDp4(18U, 5U, 17U, 2U),
            encDp4(18U, 6U, 17U, 3U),
            encMov(18U, 32U + 11U, 4U),
            encDp4(0U, 0U, 18U, 1U),
            encDp4(0U, 1U, 18U, 2U),
            encDp4(0U, 2U, 18U, 3U),
            encDp4(0U, 3U, 18U, 4U),
            kOpEnd << 26U,
        });
        auto prog = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        prog->UsesWorldProjectionRows = false;
        prog->UsesAddressRegister = true;
        prog->ProgramWords = words;
        prog->SwizzleWords = swiz;
        prog->OutputSemantics[0] = {0U, 0U};
        prog->OutputSemantics[1] = {0U, 1U};
        prog->OutputSemantics[2] = {0U, 2U};
        prog->OutputSemantics[3] = {0U, 3U};

        auto makeDynamicBolt = [&](uint64_t subId,
                                   uint32_t vboAddr,
                                   int32_t baseVertex,
                                   float centerX,
                                   float centerY,
                                   float uvU,
                                   float camX,
                                   float boneTx = 0.0F,
                                   float boneTy = 0.0F,
                                   bool localQuad = false) {
            Sm3dlPicaVulkanDrawPlan d{};
            d.SubmissionId = subId;
            d.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            d.Composition.Layer = Sm3dlPicaCompositionLayer::TransparentWorld;
            d.VertexShader.StateKey = 0xD1AA0001ULL;
            d.FragmentShader.StateKey = 0xD1AA0002ULL;
            d.VertexShader.TemporalProgram = prog;
            d.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            d.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            d.State.Framebuffer.Width = 240U;
            d.State.Framebuffer.Height = 400U;
            d.State.Viewport.HalfWidth = 120.0F;
            d.State.Viewport.HalfHeight = 200.0F;
            d.State.Viewport.DepthRange = 1.0F;
            d.State.OutputMerger.Blend.Enabled = true;
            d.State.OutputMerger.Depth.TestEnabled = true;
            d.State.VertexInput.AttributeCount = 2U;
            d.Indexed = true;
            d.IndicesAre16Bit = true;
            d.BaseVertex = baseVertex;
            d.VertexCount = 6U;

            // Normalized indices [0, 1, 2, 2, 1, 3] shifted by -baseVertex.
            const std::array<uint16_t, 6> normIdx{0U, 1U, 2U, 2U, 1U, 3U};
            d.IndexBytes.resize(normIdx.size() * 2U);
            for (size_t i = 0U; i < normIdx.size(); ++i) {
                const uint16_t raw = static_cast<uint16_t>(
                    static_cast<int32_t>(normIdx[i]) - baseVertex);
                std::memcpy(d.IndexBytes.data() + i * 2U, &raw, 2U);
            }

            // Interleaved binding 0: float3 position (loc 0) + float2 uv (loc 1) = 20 bytes.
            const float qx = localQuad ? 0.0F : centerX;
            const float qy = localQuad ? 0.0F : centerY;
            const std::array<std::array<float, 5>, 4> verts{{
                {qx - 10.0F, qy - 5.0F, 0.0F, uvU, 0.0F},
                {qx + 10.0F, qy - 5.0F, 0.0F, uvU + 0.25F, 0.0F},
                {qx - 10.0F, qy + 5.0F, 0.0F, uvU, 0.5F},
                {qx + 10.0F, qy + 5.0F, 0.0F, uvU + 0.25F, 0.5F},
            }};
            Sm3dlPicaVulkanVertexBinding vb0{};
            vb0.Binding = 0U;
            vb0.ByteStride = 20U;
            vb0.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
            vb0.SourcePhysicalAddress = vboAddr;
            vb0.Bytes.resize(verts.size() * 20U);
            for (size_t v = 0U; v < verts.size(); ++v) {
                std::memcpy(vb0.Bytes.data() + v * 20U, verts[v].data(), 20U);
            }
            d.VertexBindings.push_back(std::move(vb0));

            Sm3dlPicaVulkanVertexAttribute posAttr{};
            posAttr.Location = 0U;
            posAttr.Binding = 0U;
            posAttr.Format = Sm3dlPicaVertexFormat::Float;
            posAttr.ComponentCount = 3U;
            posAttr.ByteOffset = 0U;
            d.VertexAttributes.push_back(posAttr);

            Sm3dlPicaVulkanVertexAttribute uvAttr{};
            uvAttr.Location = 1U;
            uvAttr.Binding = 0U;
            uvAttr.Format = Sm3dlPicaVertexFormat::Float;
            uvAttr.ComponentCount = 2U;
            uvAttr.ByteOffset = 12U;
            d.VertexAttributes.push_back(uvAttr);

            auto& f = d.VertexShader.Uniforms.Floats;
            // Perspective projection (camera looks down -Z, object at z=-200 => clipW=200).
            // ndcX = 2.0 * viewX / 200 = viewX / 100, so +20 world units = +0.20 NDC.
            f[0] = {2.0F, 0.0F, 0.0F, 0.0F};
            f[1] = {0.0F, 2.0F, 0.0F, 0.0F};
            f[2] = {0.0F, 0.0F, -1.01F, -2.0F};
            f[3] = {0.0F, 0.0F, -1.0F, 0.0F};
            // View matrix (c4..c6).
            f[4] = {1.0F, 0.0F, 0.0F, -camX};
            f[5] = {0.0F, 1.0F, 0.0F, 0.0F};
            f[6] = {0.0F, 0.0F, 1.0F, -200.0F};
            // Model matrix (c8..c10): identity.
            f[8] = {1.0F, 0.0F, 0.0F, 0.0F};
            f[9] = {0.0F, 1.0F, 0.0F, 0.0F};
            f[10] = {0.0F, 0.0F, 1.0F, 0.0F};
            // Homogeneous w=1 constant.
            f[11] = {0.0F, 0.0F, 0.0F, 1.0F};
            // Bone 0 (c19..c21): identity for world-space bolt, or translation for attached effect.
            f[19] = {1.0F, 0.0F, 0.0F, boneTx};
            f[20] = {0.0F, 1.0F, 0.0F, boneTy};
            f[21] = {0.0F, 0.0F, 1.0F, 0.0F};

            Sm3dlPicaVulkanTextureBinding tex{};
            tex.Slot = 0U;
            tex.State.Enabled = true;
            tex.State.Width = 64U;
            tex.State.Height = 64U;
            tex.State.PhysicalAddress = 0x1A000000U;
            d.Textures.push_back(tex);
            return d;
        };

        auto readVertFloat = [](const Sm3dlPicaVulkanVertexBinding& vb, size_t vIdx, size_t byteOff) noexcept -> float {
            const auto bytes = vb.ResolvedBytes();
            float out = 0.0F;
            std::memcpy(&out, bytes.data() + vIdx * vb.ByteStride + byteOff, sizeof(float));
            return out;
        };

        // Case (a): Rotating ring VBO + BaseVertex shift (-20 -> 0) + camera pan + flipbook UV change.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 91000U;
            f1.Sequence = 91001U;
            f0.TopTransfer.InputPhysicalAddress = kTopColor;
            f1.TopTransfer.InputPhysicalAddress = kTopColor;
            f0.Draws.push_back(makeDynamicBolt(1U, 0x18100000U, -20, 0.0F, 0.0F, 0.0F, 0.0F));
            f1.Draws.push_back(makeDynamicBolt(2U, 0x18104000U, 0, 20.0F, 0.0F, 0.5F, 4.0F));

            Sm3dlPicaPreparedVisualTransition tr;
            Sm3dlPicaVisualFrameViewSample midView;
            uint8_t kind = 255U;
            Check(tr.Prepare(f0, f1) &&
                      tr.PreviousIndexOf(0U, &kind) == 0 && kind == 2U &&
                      tr.Sample(f0, f1, 0.5F, midView) &&
                      midView.Draws.size() == 1U &&
                      midView.Draws[0].HasVertexBindingOverrides &&
                      midView.Draws[0].VertexUniforms.has_value(),
                  "DynamicWorld (a): rotating ring-VBO bolt promotes to verified StructuralOrdinal with PerVertex override");
            if (midView.Draws.size() == 1U && midView.Draws[0].HasVertexBindingOverrides) {
                const auto& vb = midView.Draws[0].VertexBindings[0];
                // Vertex 0 X moved -10 -> +10, midpoint must be 0.0; UV U changed 0.0 -> 0.5, must stay 0.5!
                const float midX0 = readVertFloat(vb, 0U, 0U);
                const float midU0 = readVertFloat(vb, 0U, 12U);
                Check(Near(midX0, 0.0F, 1e-3F) && Near(midU0, 0.5F, 1e-4F),
                      "DynamicWorld (a): view path interpolates Location 0 position to midpoint while keeping flipbook UV intact");
            }
            if (midView.Draws.size() == 1U && midView.Draws[0].VertexUniforms.has_value()) {
                Check(Near(midView.Draws[0].VertexUniforms->Floats[4][3], -2.0F, 1e-2F),
                      "DynamicWorld (a): view path blends camera c4.w smoothly alongside vertex position");
            }

            // Also verify copy path (`AnalyzeAndSampleSm3dlPicaVisualFrame`) matches view path.
            Sm3dlPicaVisualTransitionStats copyStats{};
            Sm3dlPicaVisualFrameSample midCopy;
            Check(AnalyzeAndSampleSm3dlPicaVisualFrame(f0, f1, 0.5F, copyStats, midCopy) &&
                      midCopy.Draws.size() == 1U &&
                      midCopy.InterpolatedPerVertexDraws == 1U,
                  "DynamicWorld (a): copy path interpolates PerVertex on rotating ring-VBO bolt");
            if (midCopy.Draws.size() == 1U) {
                const float copyX0 = readVertFloat(midCopy.Draws[0].VertexBindings[0], 0U, 0U);
                const float copyU0 = readVertFloat(midCopy.Draws[0].VertexBindings[0], 0U, 12U);
                Check(Near(copyX0, 0.0F, 1e-3F) && Near(copyU0, 0.5F, 1e-4F),
                      "DynamicWorld (a): copy path interpolates Location 0 to midpoint while preserving UV");
            }
        }

        // Case (b): Multi-bolt rapid fire (2->2 swapped, 2->3 spawn, 3->2 despawn + origin respawn safety).
        {
            Sm3dlPicaPreparedVisualTransition tr;
            Sm3dlPicaVisualFrame f0, f1, f2, f3;
            f0.Sequence = 91100U;
            f1.Sequence = 91101U;
            f2.Sequence = 91102U;
            f3.Sequence = 91103U;
            f0.TopTransfer.InputPhysicalAddress = kTopColor;
            f1.TopTransfer.InputPhysicalAddress = kTopColor;
            f2.TopTransfer.InputPhysicalAddress = kTopColor;
            f3.TopTransfer.InputPhysicalAddress = kTopColor;

            // Step 0 -> 1: Two bolts [x=0, x=20] advance +18 -> [x=38, x=18] in SWAPPED order!
            f0.Draws.push_back(makeDynamicBolt(1U, 0x18200000U, -10, 0.0F, 0.0F, 0.0F, 0.0F));
            f0.Draws.push_back(makeDynamicBolt(2U, 0x18200100U, -14, 20.0F, 0.0F, 0.0F, 0.0F));
            f1.Draws.push_back(makeDynamicBolt(11U, 0x18201000U, 0, 38.0F, 0.0F, 0.0F, 0.0F));
            f1.Draws.push_back(makeDynamicBolt(12U, 0x18201100U, -4, 18.0F, 0.0F, 0.0F, 0.0F));

            uint8_t k0 = 255U, k1 = 255U;
            Check(tr.Prepare(f0, f1) &&
                      tr.PreviousIndexOf(0U, &k0) == 1 && k0 == 2U &&
                      tr.PreviousIndexOf(1U, &k1) == 0 && k1 == 2U,
                  "DynamicWorld (b1): min-cost bipartite unswaps 2->2 bolts cleanly on cold start");

            // Step 1 -> 2: Continuing bolts move [38->56, 18->36] + NEW bolt spawns at x=0!
            f2.Draws.push_back(makeDynamicBolt(21U, 0x18202000U, -2, 0.0F, 0.0F, 0.0F, 0.0F));
            f2.Draws.push_back(makeDynamicBolt(22U, 0x18202100U, -6, 36.0F, 0.0F, 0.0F, 0.0F));
            f2.Draws.push_back(makeDynamicBolt(23U, 0x18202200U, -10, 56.0F, 0.0F, 0.0F, 0.0F));
            uint8_t kSpawn = 255U, kCont1 = 255U, kCont2 = 255U;
            Check(tr.Prepare(f1, f2) &&
                      tr.PreviousIndexOf(0U, &kSpawn) == -1 &&
                      tr.PreviousIndexOf(1U, &kCont1) == 1 && kCont1 == 2U &&
                      tr.PreviousIndexOf(2U, &kCont2) == 0 && kCont2 == 2U,
                  "DynamicWorld (b2): 2->3 spawn pairs both moving bolts and leaves newly spawned bolt unmatched");

            // Step 2 -> 3: Leading bolt at x=56 (v=+0.18 NDC) DESPAWNS; bolt at x=36 (v=+0.18 NDC)
            // advances to x=54; bolt at x=0 advances to x=18; plus a brand-new bolt spawns at x=22
            // (rawDist from x=56 is 0.34 <= 0.55 NDC, so ONLY velocity-reversal rejects x=56 -> x=22!).
            f3.Draws.push_back(makeDynamicBolt(31U, 0x18203000U, -1, 54.0F, 0.0F, 0.0F, 0.0F));
            f3.Draws.push_back(makeDynamicBolt(32U, 0x18203100U, -5, 18.0F, 0.0F, 0.0F, 0.0F));
            f3.Draws.push_back(makeDynamicBolt(33U, 0x18203200U, -9, 22.0F, 0.0F, 0.0F, 0.0F));
            uint8_t k30 = 255U, k31 = 255U, k32 = 255U;
            Check(tr.Prepare(f2, f3) &&
                      tr.PreviousIndexOf(0U, &k30) == 1 && k30 == 2U &&
                      tr.PreviousIndexOf(1U, &k31) == 0 && k31 == 2U &&
                      k32 != 2U,
                  "DynamicWorld (b3): despawned fast bolt never cross-pairs backward within 0.55 NDC onto new bolt");

            // Step (b4): Dead-stop rejection: a single fast-moving bolt (x=0 -> x=18, v=+0.18 NDC)
            // despawns and a replacement draw appears at the exact same spot x=18 (dx=0,
            // predErr=0.18 > max(0.12, 0.75*0.18)=0.135) -> must NOT pair!
            Sm3dlPicaPreparedVisualTransition trStop;
            Sm3dlPicaVisualFrame s0, s1, s2;
            s0.Sequence = 91150U;
            s1.Sequence = 91151U;
            s2.Sequence = 91152U;
            s0.TopTransfer.InputPhysicalAddress = kTopColor;
            s1.TopTransfer.InputPhysicalAddress = kTopColor;
            s2.TopTransfer.InputPhysicalAddress = kTopColor;
            s0.Draws.push_back(makeDynamicBolt(51U, 0x18205000U, -10, 0.0F, 0.0F, 0.0F, 0.0F));
            s1.Draws.push_back(makeDynamicBolt(52U, 0x18206000U, -6, 18.0F, 0.0F, 0.0F, 0.0F));
            s2.Draws.push_back(makeDynamicBolt(53U, 0x18207000U, -2, 18.0F, 0.0F, 0.0F, 0.0F));
            uint8_t kStop1 = 255U, kStop2 = 255U;
            Check(trStop.Prepare(s0, s1) &&
                      trStop.PreviousIndexOf(0U, &kStop1) == 0 && kStop1 == 2U &&
                      trStop.Prepare(s1, s2) &&
                      (trStop.PreviousIndexOf(0U, &kStop2) == -1 || kStop2 != 2U),
                  "DynamicWorld (b4): fast-moving bolt velocity rejects dead-stop replacement at same spot");
        }

        // Case (c): Bone-0 local-space effect vs world-space bolt sharing shader/texture/verts.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 91200U;
            f1.Sequence = 91201U;
            f0.TopTransfer.InputPhysicalAddress = kTopColor;
            f1.TopTransfer.InputPhysicalAddress = kTopColor;
            // Frame 0: [0]=world bolt at x=20 (boneTx=0), [1]=bone-0 cannon flash at boneTx=12 (local quad).
            f0.Draws.push_back(makeDynamicBolt(1U, 0x18300000U, -8, 20.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, false));
            f0.Draws.push_back(makeDynamicBolt(2U, 0x18300100U, -12, 0.0F, 0.0F, 0.0F, 0.0F, 12.0F, 0.0F, true));
            // Frame 1 (swapped!): [0]=bone-0 cannon flash at boneTx=14, [1]=world bolt at x=36.
            f1.Draws.push_back(makeDynamicBolt(11U, 0x18301000U, 0, 0.0F, 0.0F, 0.0F, 0.0F, 14.0F, 0.0F, true));
            f1.Draws.push_back(makeDynamicBolt(12U, 0x18301100U, -4, 36.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, false));

            Sm3dlPicaPreparedVisualTransition trSwap;
            uint8_t kBone = 255U, kWorld = 255U;
            Check(trSwap.Prepare(f0, f1) &&
                      trSwap.PreviousIndexOf(0U, &kBone) == 1 && kBone == 2U &&
                      trSwap.PreviousIndexOf(1U, &kWorld) == 0 && kWorld == 2U,
                  "DynamicWorld (c1): swapped bone-0 local effect and world-space bolt disambiguate cleanly");

            // Single mismatched pair: prev has ONLY bone-0 local effect at boneTx=60,
            // cur has ONLY world-space bolt at x=60 (same screen spot, incompatible spaces -> midpoint lands at 30+30?
            // Put boneTx=60 + local quad (0) vs boneTx=0 + world quad (60): midpoint is boneTx=30 + vert=30 = 60...
            // wait, when bone0 is pure translation those add! Use rotated bone0 (180 deg flip + boneTx=60)
            // vs world-space identity bone so midpoint matrix collapses to singular zero!).
            Sm3dlPicaVisualFrame m0, m1;
            m0.Sequence = 91210U;
            m1.Sequence = 91211U;
            m0.TopTransfer.InputPhysicalAddress = kTopColor;
            m1.TopTransfer.InputPhysicalAddress = kTopColor;
            auto dBoneFlip = makeDynamicBolt(1U, 0x18302000U, -8, 0.0F, 0.0F, 0.0F, 0.0F, 20.0F, 0.0F, true);
            dBoneFlip.VertexShader.Uniforms.Floats[19] = {-1.0F, 0.0F, 0.0F, 20.0F};
            dBoneFlip.VertexShader.Uniforms.Floats[20] = {0.0F, -1.0F, 0.0F, 0.0F};
            m0.Draws.push_back(std::move(dBoneFlip));
            m1.Draws.push_back(makeDynamicBolt(2U, 0x18303000U, 0, 22.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, false));
            Sm3dlPicaPreparedVisualTransition trBad;
            uint8_t kBad = 255U;
            Check(trBad.Prepare(m0, m1) &&
                      (trBad.PreviousIndexOf(0U, &kBad) == -1 || kBad == 3U),
                  "DynamicWorld (c2): midpoint verification rejects inverted/incompatible bone-vs-world cross-pair");
        }

        // Case (d): Far teleport (> 0.55 NDC) is rejected (zero smearing/ghosting).
        {
            Sm3dlPicaVisualFrame t0, t1;
            t0.Sequence = 91300U;
            t1.Sequence = 91301U;
            t0.TopTransfer.InputPhysicalAddress = kTopColor;
            t1.TopTransfer.InputPhysicalAddress = kTopColor;
            // x=-60 -> x=+60 => +1.20 NDC > 0.55 NDC cap!
            t0.Draws.push_back(makeDynamicBolt(1U, 0x18400000U, -8, -60.0F, 0.0F, 0.0F, 0.0F));
            t1.Draws.push_back(makeDynamicBolt(2U, 0x18401000U, 0, 60.0F, 0.0F, 0.0F, 0.0F));
            Sm3dlPicaPreparedVisualTransition trTel;
            Sm3dlPicaVisualFrameViewSample midTel;
            uint8_t kTel = 255U;
            Check(trTel.Prepare(t0, t1) &&
                      (trTel.PreviousIndexOf(0U, &kTel) == -1 || kTel == 3U) &&
                      trTel.Sample(t0, t1, 0.5F, midTel) &&
                      midTel.Draws.size() == 1U &&
                      !midTel.Draws[0].HasVertexBindingOverrides,
                  "DynamicWorld (d): >0.55 NDC teleport is rejected with zero PerVertex ghosting");
        }

        // Case (e): NW4C mode does NOT run non-NW4C dynamic-world vertex matcher.
        {
            SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
            Sm3dlPicaVisualFrame n0, n1;
            n0.Sequence = 91400U;
            n1.Sequence = 91401U;
            n0.TopTransfer.InputPhysicalAddress = kTopColor;
            n1.TopTransfer.InputPhysicalAddress = kTopColor;
            n0.Draws.push_back(makeDynamicBolt(1U, 0x18500000U, -20, 0.0F, 0.0F, 0.0F, 0.0F));
            n1.Draws.push_back(makeDynamicBolt(2U, 0x18504000U, 0, 20.0F, 0.0F, 0.5F, 4.0F));
            Sm3dlPicaPreparedVisualTransition trNw4c;
            Sm3dlPicaVisualFrameViewSample midNw4c;
            uint8_t kNw4c = 255U;
            Check(trNw4c.Prepare(n0, n1) &&
                      (trNw4c.PreviousIndexOf(0U, &kNw4c) == -1 || kNw4c == 3U) &&
                      trNw4c.Sample(n0, n1, 0.5F, midNw4c) &&
                      midNw4c.Draws.size() == 1U &&
                      !midNw4c.Draws[0].HasVertexBindingOverrides,
                  "DynamicWorld (e): NW4C mode keeps dynamic-world matcher disabled");
            SetSm3dlPicaVisualNw4cViewMatrixUniforms(false);
        }

        SetSm3dlPicaVisualWeakPairPolicy(-1);
    }

}
} // namespace

int main() {
    // The old order (half lead is the default since 2026-11-29); the half-lead
    // checks below turn it on through the cycle bit.
    setenv("SM3DL_FPS60_LEAD", "0", 1);
    SetSm3dlPicaVisualNw4cViewMatrixUniforms(true);
    const Kind model{"model", Program(true, false), 12U, false};
    const Kind particle{"particle", Program(true, true), 2U, false};
    const Kind stencil{"stencil", Program(true, false), 12U, true};
    const Kind flat{"2D layer", Program(false, false), 4U, false};
    const Kind kinds[] = {model, particle, stencil, flat};

    Sm3dlPicaVisualFrame previous;
    Sm3dlPicaVisualFrame current;
    previous.Sequence = 1U;
    current.Sequence = 2U;
    for (size_t index = 0; index < 4U; ++index) {
        previous.Draws.push_back(Draw(index + 1U, 10U * (index + 1U), kinds[index], 1.0F, 1.0F, 1.0F));
        current.Draws.push_back(Draw(index + 101U, 10U * (index + 1U), kinds[index], 3.0F, 3.0F, 3.0F));
    }

    // Policy 1, half way.
    {
        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        const bool sampled = AnalyzeAndSampleSm3dlPicaVisualFrameView(previous, current, 0.5F, stats, sample);
        Check(sampled && sample.Draws.size() == 4U, "the in-between picture is sampled");
        if (sampled && sample.Draws.size() == 4U) {
            Check(Near(Row(sample, 0, kOwnRow), 2.0F) && Near(Row(sample, 0, kCameraRow), 2.0F),
                  "a model draw blends its own rows and the camera rows");
            Check(Near(Row(sample, 1, kOwnRow), 3.0F) && Near(Row(sample, 1, kCameraRow), 2.0F),
                  "a particle draw keeps the newer step's own rows and blends the camera rows");
            Check(Near(Row(sample, 2, kOwnRow), 2.0F) && Near(Row(sample, 2, kCameraRow), 2.0F),
                  "a stencil draw paired by identity blends its own rows and the camera rows");
            Check(Near(Row(sample, 3, kOwnRow), 3.0F) && Near(Row(sample, 3, kCameraRow), 3.0F),
                  "a 2D layer draw is drawn as the newer step drew it");
        }
    }

    // Stencil blend turned off (bit kStencil): the weak rule.
    {
        Fast::PicaAbCycle::gState.MenuBits.store(Fast::PicaAbCycle::kStencil);
        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        const bool sampled = AnalyzeAndSampleSm3dlPicaVisualFrameView(previous, current, 0.5F, stats, sample) &&
                             sample.Draws.size() == 4U;
        Check(sampled && Near(Row(sample, 2, kOwnRow), 3.0F) && Near(Row(sample, 2, kCameraRow), 2.0F),
              "stencil blend off: a stencil draw keeps the newer step's own rows and blends the camera rows");
        Check(sampled && Near(Row(sample, 0, kOwnRow), 2.0F),
              "stencil blend off: a model draw still blends its own rows");
        Fast::PicaAbCycle::gState.MenuBits.store(0U);
    }

    // Particle blend: the same batch moved a little, and a batch whose rows
    // jumped.
    {
        Sm3dlPicaVisualFrame before;
        Sm3dlPicaVisualFrame after;
        before.Sequence = 1U;
        after.Sequence = 2U;
        before.Draws.push_back(Draw(1U, 20U, particle, 10.0F, 1.0F, 1.0F));
        after.Draws.push_back(Draw(101U, 20U, particle, 10.5F, 3.0F, 1.0F));
        before.Draws.push_back(Draw(2U, 30U, particle, 1.0F, 1.0F, 1.0F));
        after.Draws.push_back(Draw(102U, 30U, particle, 3.0F, 3.0F, 1.0F));
        const auto sampleBoth = [&](Sm3dlPicaVisualFrameViewSample& sample) {
            Sm3dlPicaVisualTransitionStats stats;
            return AnalyzeAndSampleSm3dlPicaVisualFrameView(before, after, 0.5F, stats, sample) &&
                   sample.Draws.size() == 2U;
        };
        Sm3dlPicaVisualFrameViewSample off;
        Check(sampleBoth(off) && Near(Row(off, 0, kOwnRow), 10.5F) && Near(Row(off, 0, kCameraRow), 2.0F),
              "particle blend off: a particle draw keeps the newer step's own rows");
        Fast::PicaAbCycle::gState.MenuBits.store(Fast::PicaAbCycle::kParticles);
        Sm3dlPicaVisualFrameViewSample on;
        const bool sampled = sampleBoth(on);
        Check(sampled && Near(Row(on, 0, kOwnRow), 10.25F) && Near(Row(on, 0, kCameraRow), 2.0F),
              "particle blend on: the same batch blends its own rows");
        Check(sampled && Near(Row(on, 1, kOwnRow), 3.0F) && Near(Row(on, 1, kCameraRow), 2.0F),
              "particle blend on: a batch whose rows jumped keeps the newer step's own rows");
        Fast::PicaAbCycle::gState.MenuBits.store(0U);
    }

    // Lead mode through the prepared transition (as the window uses it).
    {
        Sm3dlPicaPreparedVisualTransition transition;
        Sm3dlPicaVisualTransitionOptions options;
        options.ExactStep = true;
        transition.SetOptions(options);
        Check(transition.Prepare(previous, current), "the transition is prepared");

        Sm3dlPicaVisualFrameViewSample step;
        Check(transition.Sample(previous, current, 0.0F, step) && step.Draws.size() == 4U &&
                  step.Draws[0].BasePlan == &previous.Draws[0],
              "without lead the step picture is the older step");

        Fast::PicaAbCycle::gState.MenuBits.store(Fast::PicaAbCycle::kLead);
        Check(Sm3dlPicaVisualLeadEnabled(), "the lead bit turns lead on");
        Sm3dlPicaVisualFrameViewSample leadStep;
        Check(transition.Sample(previous, current, 0.0F, leadStep) && leadStep.Draws.size() == 4U &&
                  leadStep.Draws[0].BasePlan == &current.Draws[0],
              "with lead the step picture is the newer step");
        Sm3dlPicaVisualFrameViewSample ahead;
        const bool sampled = transition.Sample(previous, current, 0.5F, ahead);
        Check(sampled && ahead.Draws.size() == 4U, "the lead in-between picture is sampled");
        if (sampled && ahead.Draws.size() == 4U) {
            Check(Near(Row(ahead, 0, kModelViewRow), 4.0F) && Near(Row(ahead, 0, kCameraRow), 4.0F),
                  "lead: a model draw's model-view and camera rows are half a step beyond the newer step");
            Check(Near(Row(ahead, 0, kOwnRow), 3.0F),
                  "lead: a model draw's other rows keep the newer step's values");
            Check(Near(Row(ahead, 1, kOwnRow), 3.0F) && Near(Row(ahead, 1, kCameraRow), 4.0F),
                  "lead: a particle draw keeps its own rows and moves with the camera");
            Check(Near(Row(ahead, 3, kOwnRow), 3.0F) && Near(Row(ahead, 3, kCameraRow), 3.0F),
                  "lead: a 2D layer draw is drawn as the newer step drew it");
        }
        Fast::PicaAbCycle::gState.MenuBits.store(0U);

        // Half lead (bit kHalfLead): the step slot shows the picture half
        // way, the in-between slot the newer step itself.
        Fast::PicaAbCycle::gState.MenuBits.store(Fast::PicaAbCycle::kHalfLead);
        Check(Sm3dlPicaVisualLeadMode() == 1, "the half-lead bit turns half lead on");
        Sm3dlPicaVisualFrameViewSample halfStep;
        const bool halfSampled = transition.Sample(previous, current, 0.0F, halfStep);
        Check(halfSampled && halfStep.Draws.size() == 4U && Near(Row(halfStep, 0, kOwnRow), 2.0F) &&
                  Near(Row(halfStep, 0, kCameraRow), 2.0F),
              "half lead: the step slot is half way between the steps");
        Sm3dlPicaVisualFrameViewSample halfNext;
        Check(transition.Sample(previous, current, 0.5F, halfNext) && halfNext.Draws.size() == 4U &&
                  halfNext.Draws[0].BasePlan == &current.Draws[0] && Near(Row(halfNext, 0, kOwnRow), 3.0F),
              "half lead: the in-between slot is the newer step");
        Fast::PicaAbCycle::gState.MenuBits.store(0U);
        Check(Sm3dlPicaVisualLeadMode() == 0, "without bits no lead");
    }

    // SampleViewsWholeFrame (the window's choice of scratch: whole views must not
    // reset the in-between scratch's engaged uniform storage) agrees with what
    // Sample() does, in every lead mode, with and without ExactStep: a whole view
    // leaves the model draw's uniform override disengaged, an in-between picture
    // blends its rows (1 -> 3) into an engaged one.
    for (const bool exactStep : {false, true}) {
        Sm3dlPicaPreparedVisualTransition transition;
        Sm3dlPicaVisualTransitionOptions options;
        options.ExactStep = exactStep;
        transition.SetOptions(options);
        Check(transition.Prepare(previous, current), "the transition is prepared for the whole-frame check");
        const uint32_t modes[] = {0U, Fast::PicaAbCycle::kLead, Fast::PicaAbCycle::kHalfLead};
        for (const uint32_t bits : modes) {
            Fast::PicaAbCycle::gState.MenuBits.store(bits);
            for (const float alpha : {0.0F, 0.25F, 0.49F, 0.5F, 0.75F, 1.0F}) {
                Sm3dlPicaVisualFrameViewSample sample;
                const bool sampled = transition.Sample(previous, current, alpha, sample);
                const bool whole = sampled && !sample.Draws.empty() && !sample.Draws[0].VertexUniforms.has_value();
                Check(sampled && whole == transition.SampleViewsWholeFrame(alpha),
                      "SampleViewsWholeFrame matches Sample(): lead bits " + std::to_string(bits) + ", exact step " +
                          std::to_string(exactStep) + ", alpha " + std::to_string(alpha));
            }
        }
        Fast::PicaAbCycle::gState.MenuBits.store(0U);
    }

    // Shadow volumes paired by place (config/interp_stencil_place, on by
    // default): equal volumes of three blocks whose order changed between
    // the steps, the camera moved by 2 along x (view rows c90-c92). Each
    // volume blends with its own block's volume; a fourth block that took
    // the place of another in the order is not blended with it.
    {
        const auto placed = [&](const Kind& kind, uint64_t submission, float blockX, float cameraX) {
            Sm3dlPicaVulkanDrawPlan plan = Draw(submission, 30U, kind, 0.0F, 0.0F, 0.0F);
            auto& u = plan.VertexShader.Uniforms;
            u.Floats[kOwnRow] = {0.0F, 0.0F, 0.0F, 1.0F};
            u.Floats[kModelViewRow] = {0.0F, 0.0F, 0.0F, 0.0F};
            u.Floats[kModelViewRow + 1U] = {0.0F, 0.0F, 0.0F, 0.0F};
            u.Floats[kModelViewRow + 2U] = {0.0F, 0.0F, 0.0F, 0.0F};
            // camera x model in rows 3-5: [I | block + camera].
            u.Floats[3] = {1.0F, 0.0F, 0.0F, blockX + cameraX};
            u.Floats[4] = {0.0F, 1.0F, 0.0F, 0.0F};
            u.Floats[5] = {0.0F, 0.0F, 1.0F, 0.0F};
            u.Floats[0x5A] = {1.0F, 0.0F, 0.0F, cameraX};
            u.Floats[0x5B] = {0.0F, 1.0F, 0.0F, 0.0F};
            u.Floats[0x5C] = {0.0F, 0.0F, 1.0F, 0.0F};
            return plan;
        };
        const auto volume = [&](uint64_t submission, float blockX, float cameraX) {
            return placed(stencil, submission, blockX, cameraX);
        };
        Sm3dlPicaVisualFrame before;
        Sm3dlPicaVisualFrame after;
        before.Sequence = 1U;
        after.Sequence = 2U;
        for (const float x : {100.0F, 200.0F, 300.0F}) before.Draws.push_back(volume(before.Draws.size() + 1U, x, 0.0F));
        for (const float x : {300.0F, 100.0F, 200.0F}) after.Draws.push_back(volume(after.Draws.size() + 101U, x, 2.0F));
        Sm3dlPicaVisualTransitionStats stats;
        Sm3dlPicaVisualFrameViewSample sample;
        const bool sampled =
            AnalyzeAndSampleSm3dlPicaVisualFrameView(before, after, 0.5F, stats, sample) && sample.Draws.size() == 3U;
        const auto rowW = [&](size_t index) {
            const auto& view = sample.Draws[index];
            const auto& floats =
                view.VertexUniforms ? view.VertexUniforms->Floats : view.BasePlan->VertexShader.Uniforms.Floats;
            return floats[3][3];
        };
        Check(sampled && Near(rowW(0), 301.0F) && Near(rowW(1), 101.0F) && Near(rowW(2), 201.0F),
              "shadow volumes whose order changed blend with their own block's volume");

        Sm3dlPicaVisualFrame swapped;
        swapped.Sequence = 2U;
        for (const float x : {100.0F, 200.0F, 900.0F}) swapped.Draws.push_back(volume(swapped.Draws.size() + 201U, x, 2.0F));
        Sm3dlPicaVisualFrameViewSample second;
        const bool sampledSecond =
            AnalyzeAndSampleSm3dlPicaVisualFrameView(before, swapped, 0.5F, stats, second) && second.Draws.size() == 3U;
        const auto rowSecond = [&](size_t index) {
            const auto& view = second.Draws[index];
            const auto& floats =
                view.VertexUniforms ? view.VertexUniforms->Floats : view.BasePlan->VertexShader.Uniforms.Floats;
            return floats[3][3];
        };
        Check(sampledSecond && Near(rowSecond(0), 101.0F) && Near(rowSecond(1), 201.0F),
              "shadow volumes of blocks still in view blend with their own volume");
        Check(sampledSecond && Near(rowSecond(2), 902.0F),
              "a volume of a block that came into view is not blended with another block's volume");

        // Equal models that are not stencil draws (config/interp_place_models,
        // on by default): clouds the game sorts by distance, order changed.
        Sm3dlPicaVisualFrame cloudsBefore;
        Sm3dlPicaVisualFrame cloudsAfter;
        cloudsBefore.Sequence = 1U;
        cloudsAfter.Sequence = 2U;
        for (const float x : {100.0F, 200.0F, 300.0F})
            cloudsBefore.Draws.push_back(placed(model, cloudsBefore.Draws.size() + 1U, x, 0.0F));
        for (const float x : {200.0F, 300.0F, 100.0F})
            cloudsAfter.Draws.push_back(placed(model, cloudsAfter.Draws.size() + 101U, x, 2.0F));
        Sm3dlPicaVisualFrameViewSample clouds;
        const bool sampledClouds =
            AnalyzeAndSampleSm3dlPicaVisualFrameView(cloudsBefore, cloudsAfter, 0.5F, stats, clouds) &&
            clouds.Draws.size() == 3U;
        const auto cloudRow = [&](size_t index) {
            const auto& view = clouds.Draws[index];
            const auto& floats =
                view.VertexUniforms ? view.VertexUniforms->Floats : view.BasePlan->VertexShader.Uniforms.Floats;
            return floats[3][3];
        };
        Check(sampledClouds && Near(cloudRow(0), 201.0F) && Near(cloudRow(1), 301.0F) && Near(cloudRow(2), 101.0F),
              "equal models whose order changed blend with their own earlier draw");

        // The order rule stays for a group that moved together by more than
        // the smallest threshold (four models, each 30 further along x): the
        // threshold follows the group's median distance.
        Sm3dlPicaVisualFrame movedBefore;
        Sm3dlPicaVisualFrame movedAfter;
        movedBefore.Sequence = 1U;
        movedAfter.Sequence = 2U;
        for (const float x : {100.0F, 110.0F, 120.0F, 130.0F})
            movedBefore.Draws.push_back(placed(model, movedBefore.Draws.size() + 1U, x, 0.0F));
        for (const float x : {130.0F, 140.0F, 150.0F, 160.0F})
            movedAfter.Draws.push_back(placed(model, movedAfter.Draws.size() + 101U, x, 0.0F));
        Sm3dlPicaVisualFrameViewSample moved;
        const bool sampledMoved =
            AnalyzeAndSampleSm3dlPicaVisualFrameView(movedBefore, movedAfter, 0.5F, stats, moved) &&
            moved.Draws.size() == 4U;
        const auto movedRow = [&](size_t index) {
            const auto& view = moved.Draws[index];
            const auto& floats =
                view.VertexUniforms ? view.VertexUniforms->Floats : view.BasePlan->VertexShader.Uniforms.Floats;
            return floats[3][3];
        };
        Check(sampledMoved && Near(movedRow(0), 115.0F) && Near(movedRow(1), 125.0F) && Near(movedRow(2), 135.0F) &&
                  Near(movedRow(3), 145.0F),
              "a row of equal models that moved together keeps its order");

        // Outlier pass in PairGroupByPlace: a group dominated by stationary
        // coins (median cost near 0, threshold clamped to 24) still pairs a
        // fast-bouncing spinning coin (translation 45, 45 deg spin -> cost ~89)
        // as StrictOrdinal so it interpolates at 60 FPS, while refusing to
        // cross-pair a collected coin and a newly spawned coin 100 units away
        // or two shadow volumes 84 units apart.
        {
            const auto coinAt = [&](uint64_t submission, float x, float y, float angleRad) {
                Sm3dlPicaVulkanDrawPlan plan = placed(model, submission, x, 0.0F);
                const float c = std::cos(angleRad);
                const float s = std::sin(angleRad);
                auto& u = plan.VertexShader.Uniforms;
                u.Floats[3] = {c, 0.0F, s, x};
                u.Floats[4] = {0.0F, 1.0F, 0.0F, y};
                u.Floats[5] = {-s, 0.0F, c, 0.0F};
                return plan;
            };
            Sm3dlPicaVisualFrame coinsBefore;
            Sm3dlPicaVisualFrame coinsAfter;
            coinsBefore.Sequence = 1U;
            coinsAfter.Sequence = 2U;
            for (int i = 0; i < 6; ++i) {
                const float x = 100.0F * static_cast<float>(i + 1);
                coinsBefore.Draws.push_back(coinAt(static_cast<uint64_t>(i + 1), x, 0.0F, 0.0F));
                coinsAfter.Draws.push_back(coinAt(static_cast<uint64_t>(i + 101), x, 0.0F, 0.05F));
            }
            // Fast bouncing & spinning coin popping out of flowers: moves +15x, +42y, spins 45 deg.
            coinsBefore.Draws.push_back(coinAt(7U, 50.0F, 20.0F, 0.0F));
            coinsAfter.Draws.push_back(coinAt(107U, 65.0F, 62.0F, 0.785398F));
            Sm3dlPicaVisualTransitionStats coinStats;
            Sm3dlPicaVisualFrameViewSample coinSample;
            const bool sampledCoins =
                AnalyzeAndSampleSm3dlPicaVisualFrameView(coinsBefore, coinsAfter, 0.5F, coinStats, coinSample) &&
                coinSample.Draws.size() == 7U;
            const auto coinPos = [&](size_t index, size_t row) {
                const auto& view = coinSample.Draws[index];
                const auto& floats =
                    view.VertexUniforms ? view.VertexUniforms->Floats : view.BasePlan->VertexShader.Uniforms.Floats;
                return floats[row][3];
            };
            Check(sampledCoins && coinStats.StrictOrdinalMatchedDraws == 7U &&
                      Near(coinPos(6, 3), 57.5F) && Near(coinPos(6, 4), 41.0F),
                  "a fast-bouncing spinning coin among stationary coins pairs as StrictOrdinal and blends smoothly");

            // Adjacent 1-block (100-unit) collected/spawned coin must NOT cross-pair.
            Sm3dlPicaVisualFrame swapCoinsBefore;
            Sm3dlPicaVisualFrame swapCoinsAfter;
            swapCoinsBefore.Sequence = 1U;
            swapCoinsAfter.Sequence = 2U;
            for (int i = 0; i < 4; ++i) {
                const float x = 500.0F + 100.0F * static_cast<float>(i);
                swapCoinsBefore.Draws.push_back(coinAt(static_cast<uint64_t>(i + 1), x, 0.0F, 0.0F));
                swapCoinsAfter.Draws.push_back(coinAt(static_cast<uint64_t>(i + 101), x, 0.0F, 0.0F));
            }
            swapCoinsBefore.Draws.push_back(coinAt(5U, 100.0F, 0.0F, 0.0F));
            swapCoinsAfter.Draws.push_back(coinAt(105U, 200.0F, 0.0F, 0.0F));
            Sm3dlPicaVisualTransitionStats swapCoinStats;
            Sm3dlPicaVisualFrameViewSample swapCoinSample;
            const bool sampledSwapCoins =
                AnalyzeAndSampleSm3dlPicaVisualFrameView(swapCoinsBefore, swapCoinsAfter, 0.5F, swapCoinStats,
                                                         swapCoinSample) &&
                swapCoinSample.Draws.size() == 5U;
            const auto swapCoinX = [&](size_t index) {
                const auto& view = swapCoinSample.Draws[index];
                const auto& floats =
                    view.VertexUniforms ? view.VertexUniforms->Floats : view.BasePlan->VertexShader.Uniforms.Floats;
                return floats[3][3];
            };
            Check(sampledSwapCoins && Near(swapCoinX(4), 200.0F),
                  "a newly spawned coin 100 units from a collected coin is not cross-paired");

            // Large group (>64 coins, e.g. bonus cloud rooms) and growing groups
            // (new coins entering frustum while another is collected 125 units away):
            // threshold must stay grounded on pairable draws, and equal-count ordinal
            // shifts must never cross-pair stationary coins with neighbours.
            Sm3dlPicaVisualFrame growBefore;
            Sm3dlPicaVisualFrame growAfter;
            growBefore.Sequence = 1U;
            growAfter.Sequence = 2U;
            // 3 surviving coins at x=100, 225, 350 + 1 collected coin at x=475 ->
            // next frame has the 3 surviving coins + 3 new coins at x=600, 900, 1025.
            // Without pairable median clamping, the 3 new coins push threshold to 200
            // and wrongly cross-pair x=600 with the collected coin at x=475 (125 units).
            for (const float x : {100.0F, 225.0F, 350.0F, 475.0F}) {
                growBefore.Draws.push_back(coinAt(growBefore.Draws.size() + 1U, x, 0.0F, 0.0F));
            }
            for (const float x : {100.0F, 225.0F, 350.0F, 600.0F, 900.0F, 1025.0F}) {
                growAfter.Draws.push_back(coinAt(growAfter.Draws.size() + 101U, x, 0.0F, 0.05F));
            }
            Sm3dlPicaVisualTransitionStats growStats;
            Sm3dlPicaVisualFrameViewSample growSample;
            const bool sampledGrow =
                AnalyzeAndSampleSm3dlPicaVisualFrameView(growBefore, growAfter, 0.5F, growStats, growSample) &&
                growSample.Draws.size() == 6U;
            const auto growX = [&](size_t index) {
                const auto& view = growSample.Draws[index];
                const auto& floats =
                    view.VertexUniforms ? view.VertexUniforms->Floats : view.BasePlan->VertexShader.Uniforms.Floats;
                return floats[3][3];
            };
            Check(sampledGrow && Near(growX(0), 100.0F) && Near(growX(1), 225.0F) && Near(growX(2), 350.0F) &&
                      Near(growX(3), 600.0F),
                  "a newly visible coin 125 units from a collected coin does not cross-pair when a coin group grows");

            // Large 70-coin group shrinking by 1 must still pair by place without shifting.
            Sm3dlPicaVisualFrame manyBefore;
            Sm3dlPicaVisualFrame manyAfter;
            manyBefore.Sequence = 1U;
            manyAfter.Sequence = 2U;
            for (int i = 0; i < 70; ++i) {
                manyBefore.Draws.push_back(coinAt(static_cast<uint64_t>(i + 1), 125.0F * static_cast<float>(i), 0.0F, 0.0F));
                if (i > 0) {
                    manyAfter.Draws.push_back(coinAt(static_cast<uint64_t>(i + 101), 125.0F * static_cast<float>(i), 0.0F, 0.05F));
                }
            }
            Sm3dlPicaVisualTransitionStats manyStats;
            Sm3dlPicaVisualFrameViewSample manySample;
            const bool sampledMany =
                AnalyzeAndSampleSm3dlPicaVisualFrameView(manyBefore, manyAfter, 0.5F, manyStats, manySample) &&
                manySample.Draws.size() == 69U;
            const auto manyX = [&](size_t index) {
                const auto& view = manySample.Draws[index];
                const auto& floats =
                    view.VertexUniforms ? view.VertexUniforms->Floats : view.BasePlan->VertexShader.Uniforms.Floats;
                return floats[3][3];
            };
            Check(sampledMany && manyStats.StrictOrdinalMatchedDraws == 69U &&
                      Near(manyX(0), 125.0F) && Near(manyX(68), 125.0F * 69.0F),
                  "collecting a coin from a 70-coin group keeps every remaining coin stationary");

            // 2 -> 1 coin collection: collecting the second-to-last coin must
            // still pair by 3D world place instead of falling back to ordinal matching.
            {
                Sm3dlPicaVisualFrame twoToOneBefore;
                Sm3dlPicaVisualFrame twoToOneAfter;
                twoToOneBefore.Sequence = 1U;
                twoToOneAfter.Sequence = 2U;
                auto prevCollected = coinAt(1U, 120.0F, 0.0F, 0.0F);
                auto prevSurviving = coinAt(2U, 200.0F, 0.0F, 0.0F);
                auto curSurviving = coinAt(101U, 200.0F, 0.0F, 0.05F);
                // Put an identical unread uniform row on prevCollected & curSurviving
                // to mimic stale PICA register state that fools raw uniform cost.
                prevCollected.VertexShader.Uniforms.Floats[0x15U] = {9.0F, 8.0F, 7.0F, 6.0F};
                curSurviving.VertexShader.Uniforms.Floats[0x15U] = {9.0F, 8.0F, 7.0F, 6.0F};
                prevSurviving.VertexShader.Uniforms.Floats[0x15U] = {-9.0F, -8.0F, -7.0F, -6.0F};
                twoToOneBefore.Draws.push_back(prevCollected);
                twoToOneBefore.Draws.push_back(prevSurviving);
                twoToOneAfter.Draws.push_back(curSurviving);
                Sm3dlPicaVisualTransitionStats twoStats;
                Sm3dlPicaVisualFrameViewSample twoSample;
                const bool okTwo =
                    AnalyzeAndSampleSm3dlPicaVisualFrameView(twoToOneBefore, twoToOneAfter, 0.5F, twoStats, twoSample) &&
                    twoSample.Draws.size() == 1U;
                const auto& twoFloats = twoSample.Draws[0].VertexUniforms
                                            ? twoSample.Draws[0].VertexUniforms->Floats
                                            : twoSample.Draws[0].BasePlan->VertexShader.Uniforms.Floats;
                Check(okTwo && twoStats.StrictOrdinalMatchedDraws == 1U && Near(twoFloats[3][3], 200.0F),
                      "collecting the second-to-last coin keeps the last coin stationary at x=200");
            }

            // Flat-floor 2D coin square (constant Y so matrix row 4 is identical,
            // varying X in row 3 and Z in row 5): PairGroupByPlace must bridge the
            // constant Y row instead of bailing out and shifting coins on collection.
            {
                const auto coinAtXZ = [&](uint64_t submission, float x, float z, float angleRad) {
                    Sm3dlPicaVulkanDrawPlan plan = placed(model, submission, x, 0.0F);
                    const float c = std::cos(angleRad);
                    const float s = std::sin(angleRad);
                    auto& u = plan.VertexShader.Uniforms;
                    u.Floats[3] = {c, 0.0F, s, x};
                    u.Floats[4] = {0.0F, 1.0F, 0.0F, 10.0F}; // constant Y row across all coins
                    u.Floats[5] = {-s, 0.0F, c, z};
                    return plan;
                };
                Sm3dlPicaVisualFrame squareBefore;
                Sm3dlPicaVisualFrame squareAfter;
                squareBefore.Sequence = 1U;
                squareAfter.Sequence = 2U;
                const std::array<std::pair<float, float>, 6> coords{{
                    {100.0F, 100.0F}, {180.0F, 100.0F}, {260.0F, 100.0F},
                    {100.0F, 180.0F}, {180.0F, 180.0F}, {260.0F, 180.0F},
                }};
                for (size_t i = 0; i < coords.size(); ++i) {
                    squareBefore.Draws.push_back(
                        coinAtXZ(static_cast<uint64_t>(i + 1), coords[i].first, coords[i].second, 0.0F));
                    if (i != 0U) {
                        squareAfter.Draws.push_back(
                            coinAtXZ(static_cast<uint64_t>(i + 101), coords[i].first, coords[i].second, 0.05F));
                    }
                }
                Sm3dlPicaVisualTransitionStats sqStats;
                Sm3dlPicaVisualFrameViewSample sqSample;
                const bool okSq =
                    AnalyzeAndSampleSm3dlPicaVisualFrameView(squareBefore, squareAfter, 0.5F, sqStats, sqSample) &&
                    sqSample.Draws.size() == 5U;
                bool allStationary = okSq && sqStats.StrictOrdinalMatchedDraws == 5U;
                for (size_t i = 0; i < 5U && allStationary; ++i) {
                    const auto& fl = sqSample.Draws[i].VertexUniforms
                                         ? sqSample.Draws[i].VertexUniforms->Floats
                                         : sqSample.Draws[i].BasePlan->VertexShader.Uniforms.Floats;
                    allStationary = Near(fl[3][3], coords[i + 1U].first) && Near(fl[5][3], coords[i + 1U].second);
                }
                Check(allStationary,
                      "collecting a coin from a flat-floor 2D square (varying X and Z, constant Y) keeps all remaining coins stationary");
            }

            // Tightly spaced (75-unit) collected + newly visible coin must NOT cross-pair in Pass 2.
            {
                Sm3dlPicaVisualFrame tightBefore;
                Sm3dlPicaVisualFrame tightAfter;
                tightBefore.Sequence = 1U;
                tightAfter.Sequence = 2U;
                for (int i = 0; i < 4; ++i) {
                    const float x = 500.0F + 75.0F * static_cast<float>(i);
                    tightBefore.Draws.push_back(coinAt(static_cast<uint64_t>(i + 1), x, 0.0F, 0.0F));
                    tightAfter.Draws.push_back(coinAt(static_cast<uint64_t>(i + 101), x, 0.0F, 0.05F));
                }
                tightBefore.Draws.push_back(coinAt(5U, 100.0F, 0.0F, 0.0F));
                tightAfter.Draws.push_back(coinAt(105U, 175.0F, 0.0F, 0.05F));
                Sm3dlPicaVisualTransitionStats tightStats;
                Sm3dlPicaVisualFrameViewSample tightSample;
                const bool okTight =
                    AnalyzeAndSampleSm3dlPicaVisualFrameView(tightBefore, tightAfter, 0.5F, tightStats, tightSample) &&
                    tightSample.Draws.size() == 5U;
                const auto& tightFloats = tightSample.Draws[4].VertexUniforms
                                              ? tightSample.Draws[4].VertexUniforms->Floats
                                              : tightSample.Draws[4].BasePlan->VertexShader.Uniforms.Floats;
                Check(okTight && Near(tightFloats[3][3], 175.0F),
                      "a newly visible coin 75 units from a collected coin is not cross-paired");
            }

            // Adjacent shadow volumes 84 units apart (title-screen spacing) must NOT cross-pair.
            Sm3dlPicaVisualFrame stencilSwapBefore;
            Sm3dlPicaVisualFrame stencilSwapAfter;
            stencilSwapBefore.Sequence = 1U;
            stencilSwapAfter.Sequence = 2U;
            for (const float x : {500.0F, 600.0F, 700.0F}) {
                stencilSwapBefore.Draws.push_back(volume(stencilSwapBefore.Draws.size() + 1U, x, 0.0F));
                stencilSwapAfter.Draws.push_back(volume(stencilSwapAfter.Draws.size() + 101U, x, 0.0F));
            }
            stencilSwapBefore.Draws.push_back(volume(4U, 100.0F, 0.0F));
            stencilSwapAfter.Draws.push_back(volume(104U, 184.0F, 0.0F));
            Sm3dlPicaVisualTransitionStats stencilSwapStats;
            Sm3dlPicaVisualFrameViewSample stencilSwapSample;
            const bool sampledStencilSwap =
                AnalyzeAndSampleSm3dlPicaVisualFrameView(stencilSwapBefore, stencilSwapAfter, 0.5F, stencilSwapStats,
                                                         stencilSwapSample) &&
                stencilSwapSample.Draws.size() == 4U;
            const auto stencilSwapX = [&](size_t index) {
                const auto& view = stencilSwapSample.Draws[index];
                const auto& floats =
                    view.VertexUniforms ? view.VertexUniforms->Floats : view.BasePlan->VertexShader.Uniforms.Floats;
                return floats[3][3];
            };
            Check(sampledStencilSwap && Near(stencilSwapX(3), 184.0F),
                  "shadow volumes 84 units apart do not cross-pair when one leaves and another enters");
        }

        // config/interp_place_jump, first rule: equal models whose differing
        // rows are several matrices in a row (a world matrix in c25-c27 and a
        // palette matrix behind it: the moles of World 5-4). Their order
        // changed; each blends with its own earlier draw.
        const auto mole = [&](uint64_t submission, float x, float lean) {
            Sm3dlPicaVulkanDrawPlan plan = placed(model, submission, 0.0F, 0.0F);
            auto& u = plan.VertexShader.Uniforms;
            // Every row of both matrices differs between the two moles: one
            // run of six rows.
            u.Floats[0x19] = {1.0F, 0.0F, 0.0F, x};
            u.Floats[0x1A] = {0.0F, 1.0F, 0.0F, 50.0F + x * 0.5F};
            u.Floats[0x1B] = {0.0F, 0.0F, 1.0F, x * 0.25F};
            u.Floats[0x1C] = {1.0F, lean, 0.0F, x + 3.0F};
            u.Floats[0x1D] = {-lean, 1.0F, 0.0F, 60.0F + x * 0.5F};
            u.Floats[0x1E] = {0.0F, 0.0F, 1.0F, 5.0F + x * 0.25F};
            return plan;
        };
        Sm3dlPicaVisualFrame molesBefore;
        Sm3dlPicaVisualFrame molesAfter;
        molesBefore.Sequence = 1U;
        molesAfter.Sequence = 2U;
        molesBefore.Draws.push_back(mole(1U, 100.0F, 0.1F));
        molesBefore.Draws.push_back(mole(2U, 700.0F, 0.2F));
        molesAfter.Draws.push_back(mole(101U, 702.0F, 0.2F));
        molesAfter.Draws.push_back(mole(102U, 100.0F, 0.1F));
        Sm3dlPicaVisualFrameViewSample moles;
        const bool sampledMoles =
            AnalyzeAndSampleSm3dlPicaVisualFrameView(molesBefore, molesAfter, 0.5F, stats, moles) &&
            moles.Draws.size() == 2U;
        const auto rowOf = [](const Sm3dlPicaVisualFrameViewSample& sample, size_t index, size_t row) {
            const auto& view = sample.Draws[index];
            const auto& floats =
                view.VertexUniforms ? view.VertexUniforms->Floats : view.BasePlan->VertexShader.Uniforms.Floats;
            return floats[row][3];
        };
        Check(sampledMoles && Near(rowOf(moles, 0, 0x19), 701.0F) && Near(rowOf(moles, 1, 0x19), 100.0F),
              "equal models with several matrices in a row pair by the place of the first one");

        // Second rule: a single draw whose world matrix (rows its program
        // reads) jumps 900 units in a step is not blended across the jump (a
        // flip panel of World 6-3); a move of 20 units is blended; a jump in
        // rows the program does not read (left by another draw) changes
        // nothing.
        const auto reading = [](std::initializer_list<uint32_t> rows) {
            auto program = Program(true, false);
            std::vector<uint32_t> words;
            for (const uint32_t row : rows) words.push_back((0x02U << 26U) | ((0x20U + row) << 12U));  // DP4 o0, c[row], v0
            words.push_back(0x22U << 26U);                                                              // END
            program->ProgramWords = std::make_shared<const std::vector<uint32_t>>(std::move(words));
            return program;
        };
        const Kind worldReader{"world rows read", reading({0x19U, 0x1AU, 0x1BU, 86U}), 12U, false};
        const Kind otherReader{"world rows not read", reading({3U, 4U, 5U, 86U}), 12U, false};
        const auto panel = [&](const Kind& kind, uint64_t submission, float x) {
            Sm3dlPicaVulkanDrawPlan plan = placed(kind, submission, 0.0F, 0.0F);
            plan.VertexShader.StateKey = 77U;
            plan.FragmentShader.StateKey = 1077U;
            auto& u = plan.VertexShader.Uniforms;
            u.Floats[0x19] = {1.0F, 0.0F, 0.0F, x};
            u.Floats[0x1A] = {0.0F, 1.0F, 0.0F, 400.0F};
            u.Floats[0x1B] = {0.0F, 0.0F, 1.0F, -400.0F};
            return plan;
        };
        // Three steps: the panel at `first`, `second`, `third`; the sampled
        // place half way from the second to the third.
        const auto panelAt = [&](const Kind& kind, float first, float second, float third) {
            const auto frame = [&](uint64_t sequence, float x) {
                Sm3dlPicaVisualFrame made;
                made.Sequence = sequence;
                made.Draws.push_back(placed(model, sequence * 100U + 1U, 10.0F, 0.0F));
                made.Draws.push_back(panel(kind, sequence * 100U + 2U, x));
                return made;
            };
            const Sm3dlPicaVisualFrame one = frame(11U, first);
            const Sm3dlPicaVisualFrame two = frame(12U, second);
            const Sm3dlPicaVisualFrame three = frame(13U, third);
            Sm3dlPicaVisualFrameViewSample sampleOne;
            if (!AnalyzeAndSampleSm3dlPicaVisualFrameView(one, two, 0.5F, stats, sampleOne) ||
                !AnalyzeAndSampleSm3dlPicaVisualFrameView(two, three, 0.5F, stats, sampleOne) ||
                sampleOne.Draws.size() != 2U) {
                return -1.0F;
            }
            return rowOf(sampleOne, 1, 0x19);
        };
        Check(Near(panelAt(worldReader, 250.0F, 250.0F, 1150.0F), 1150.0F),
              "a draw whose place jumps is not blended across the jump");
        Check(Near(panelAt(worldReader, 250.0F, 250.0F, 270.0F), 260.0F), "a draw that moves a little is blended");
        Check(Near(panelAt(worldReader, 250.0F, 500.0F, 750.0F), 625.0F),
              "a draw that moves fast and steadily (a fall) is blended");
        Check(Near(panelAt(otherReader, 250.0F, 250.0F, 1150.0F), 700.0F),
              "a jump in rows the program does not read changes nothing");
    }

    // B37: rigid interpolation of 3-row bone palette and model matrix groups
    // (config/interp_rigid / SM3DL_INTERP_RIGID, on by default since b1f28d9).
    {
        Check(Sm3dlPicaVisualRigidMatrixBlendEnabled(),
              "rigid matrix interpolation is on by default");

        // Build a 3x4 TRS matrix: M = R(axis, angleDeg) * diag(sx, sy, sz) + T.
        const auto makeTrs = [](std::array<float, 3> axis, float angleDeg,
                                std::array<float, 3> scale,
                                std::array<float, 3> trans) {
            const double len = std::sqrt(double{axis[0]} * axis[0] +
                                         double{axis[1]} * axis[1] +
                                         double{axis[2]} * axis[2]);
            const double ux = axis[0] / len, uy = axis[1] / len, uz = axis[2] / len;
            const double rad = static_cast<double>(angleDeg) * 3.14159265358979323846 / 180.0;
            const double c = std::cos(rad), s = std::sin(rad), ic = 1.0 - c;
            const double r[3][3] = {
                {c + ux * ux * ic, ux * uy * ic - uz * s, ux * uz * ic + uy * s},
                {uy * ux * ic + uz * s, c + uy * uy * ic, uy * uz * ic - ux * s},
                {uz * ux * ic - uy * s, uz * uy * ic + ux * s, c + uz * uz * ic},
            };
            std::array<std::array<float, 4>, 3> out{};
            for (size_t row = 0; row < 3U; ++row) {
                for (size_t col = 0; col < 3U; ++col) {
                    out[row][col] = static_cast<float>(r[row][col] * scale[col]);
                }
                out[row][3] = trans[row];
            }
            return out;
        };
        const auto putMatrix = [](Sm3dlPicaVulkanDrawPlan& plan, size_t baseRow,
                                  const std::array<std::array<float, 4>, 3>& m) {
            for (size_t r = 0; r < 3U; ++r) plan.VertexShader.Uniforms.Floats[baseRow + r] = m[r];
        };
        // Skinned vertex program reading c25[a0.x], c26[a0.x], c27[a0.x] (addr=1 in bits 19..20).
        auto skinnedProgram = Program(true, true);
        skinnedProgram->AffineLayout = {};
        {
            std::vector<uint32_t> words{
                (0x02U << 26U) | (1U << 19U) | ((0x20U + 25U) << 12U),
                (0x02U << 26U) | (1U << 19U) | ((0x20U + 26U) << 12U),
                (0x02U << 26U) | (1U << 19U) | ((0x20U + 27U) << 12U),
                (0x02U << 26U) | ((0x20U + 86U) << 12U),
                0x22U << 26U,
            };
            skinnedProgram->ProgramWords = std::make_shared<const std::vector<uint32_t>>(std::move(words));
        }
        const Kind skinned{"skinned palette", skinnedProgram, 8U, false};

        const auto checkOrthogonalAndLength = [](const std::array<std::array<float, 4>, 96>& u,
                                                 size_t base, std::array<float, 3> expectedLen,
                                                 bool checkRows) {
            for (size_t i = 0; i < 3U; ++i) {
                double normSq = 0.0;
                for (size_t k = 0; k < 3U; ++k) {
                    const double v = checkRows ? u[base + i][k] : u[base + k][i];
                    normSq += v * v;
                }
                const double len = std::sqrt(normSq);
                if (std::fabs(len - expectedLen[i]) > 0.01 * expectedLen[i]) return false;
                for (size_t j = i + 1U; j < 3U; ++j) {
                    double dot = 0.0, otherSq = 0.0;
                    for (size_t k = 0; k < 3U; ++k) {
                        const double a = checkRows ? u[base + i][k] : u[base + k][i];
                        const double b = checkRows ? u[base + j][k] : u[base + k][j];
                        dot += a * b;
                        otherSq += b * b;
                    }
                    if (std::fabs(dot) > 0.01 * std::sqrt(normSq * otherSq)) return false;
                }
            }
            return true;
        };

        auto makeSkinnedPair = [&](float angleDeg, bool varyScale) {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 100U;
            f1.Sequence = 101U;
            auto d0 = Draw(1U, 200U, skinned, 1.0F, 1.0F, 1.0F);
            auto d1 = Draw(2U, 200U, skinned, 3.0F, 1.0F, 1.0F);
            // Zero default model-view rows so only c25..c30 (palette) + c10 (non-matrix) move.
            for (size_t r = 0; r < 0x56U; ++r) {
                d0.VertexShader.Uniforms.Floats[r] = {};
                d1.VertexShader.Uniforms.Floats[r] = {};
            }
            // Non-matrix row c10 (must stay linearly blended).
            d0.VertexShader.Uniforms.Floats[10] = {1.0F, 2.0F, 3.0F, 4.0F};
            d1.VertexShader.Uniforms.Floats[10] = {5.0F, 6.0F, 7.0F, 8.0F};
            // Bone 0 at c25..c27: uniform scale 1.5, Y-axis turn (row 26 stays (0, 1.5, 0, ty)!).
            putMatrix(d0, 25U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.5F, 1.5F, 1.5F}, {10.0F, 20.0F, 30.0F}));
            putMatrix(d1, 25U, makeTrs({0.0F, 1.0F, 0.0F}, angleDeg, {1.5F, 1.5F, 1.5F}, {20.0F, 20.0F, 50.0F}));
            // Bone 1 at c28..c30: non-uniform scale, oblique axis turn.
            const std::array<float, 3> scale1 = varyScale ? std::array<float, 3>{1.4F, 2.0F, 1.2F}
                                                          : std::array<float, 3>{1.0F, 2.0F, 0.8F};
            putMatrix(d0, 28U, makeTrs({1.0F, 1.0F, 1.0F}, 15.0F, {1.0F, 2.0F, 0.8F}, {-4.0F, 6.0F, 2.0F}));
            putMatrix(d1, 28U, makeTrs({1.0F, 1.0F, 1.0F}, 15.0F + angleDeg, scale1, {8.0F, -2.0F, 10.0F}));
            f0.Draws.push_back(std::move(d0));
            f1.Draws.push_back(std::move(d1));
            return std::pair{std::move(f0), std::move(f1)};
        };

        // 1. 150-degree turn with switch OFF vs ON.
        {
            const auto [f0, f1] = makeSkinnedPair(150.0F, true);
            Sm3dlPicaVisualTransitionStats statsOff, statsOn;
            Sm3dlPicaVisualFrameViewSample sampleOff, sampleOn;
            SetSm3dlPicaVisualRigidMatrixBlendOverride(0);
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, statsOff, sampleOff) &&
                      sampleOff.Draws.size() == 1U,
                  "B37 off: 150-degree skinned pair samples");
            const auto& uOff = sampleOff.Draws[0].VertexUniforms->Floats;
            // Old row-by-row blend shrinks bone 0 row 25 length from 1.5 to 1.5*cos(75 deg) ~= 0.388.
            const float offRow25Len =
                std::sqrt(uOff[25][0] * uOff[25][0] + uOff[25][1] * uOff[25][1] + uOff[25][2] * uOff[25][2]);
            Check(offRow25Len < 0.5F, "B37 off: row-by-row blend still shrinks 150-degree turn as before");

            SetSm3dlPicaVisualRigidMatrixBlendOverride(1);
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, statsOn, sampleOn) &&
                      sampleOn.Draws.size() == 1U,
                  "B37 on: 150-degree skinned pair samples");
            const auto& uOn = sampleOn.Draws[0].VertexUniforms->Floats;
            Check(checkOrthogonalAndLength(uOn, 25U, {1.5F, 1.5F, 1.5F}, true) &&
                      checkOrthogonalAndLength(uOn, 25U, {1.5F, 1.5F, 1.5F}, false),
                  "B37 on: bone 0 (150 deg, unchanged middle row) stays orthogonal and length within 1%");
            Check(checkOrthogonalAndLength(uOn, 28U, {1.2F, 2.0F, 1.0F}, false),
                  "B37 on: bone 1 (150 deg, non-uniform scale) stays orthogonal and scale within 1%");
            Check(Near(uOn[25][3], 15.0F) && Near(uOn[26][3], 20.0F) && Near(uOn[27][3], 40.0F),
                  "B37 on: root bone 0 translation interpolates linearly");
            Check(Near(uOn[10][0], 3.0F) && Near(uOn[10][1], 4.0F) && Near(uOn[10][2], 5.0F),
                  "B37 on: non-matrix uniform rows keep linear blend");
        }

        // 2. 10-degree turn: rigid blend stays close to the old blend (bone 0
        //    within 0.5%, independent-axis bone 1 within 1% due to the small
        //    rotation commutator, and a root-attached two-bone arm within 0.5%
        //    across all 12 floats).
        {
            const auto [f0, f1] = makeSkinnedPair(10.0F, false);
            Sm3dlPicaVisualTransitionStats statsOff, statsOn;
            Sm3dlPicaVisualFrameViewSample sampleOff, sampleOn;
            SetSm3dlPicaVisualRigidMatrixBlendOverride(0);
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, statsOff, sampleOff),
                  "B37 off: 10-degree skinned pair samples");
            SetSm3dlPicaVisualRigidMatrixBlendOverride(1);
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, statsOn, sampleOn),
                  "B37 on: 10-degree skinned pair samples");
            const auto& uOff = sampleOff.Draws[0].VertexUniforms->Floats;
            const auto& uOn = sampleOn.Draws[0].VertexUniforms->Floats;
            bool withinTol = true;
            for (size_t r = 25U; r < 31U; ++r) {
                const float refScale =
                    std::sqrt(uOn[r][0] * uOn[r][0] + uOn[r][1] * uOn[r][1] + uOn[r][2] * uOn[r][2]);
                const float factor = (r < 28U) ? 0.005F : 0.01F;
                for (size_t c = 0; c < 3U; ++c) {
                    if (std::fabs(uOn[r][c] - uOff[r][c]) > factor * std::max(1.0F, refScale)) {
                        withinTol = false;
                    }
                }
                if (r < 28U && std::fabs(uOn[r][3] - uOff[r][3]) > 1.0e-4F) {
                    withinTol = false;
                }
            }
            Check(withinTol, "B37 on: 10-degree turn matches old blend within 0.5% (root) / 1% (independent child)");
        }

        // 3. Unchanged identity bone 0 + X-axis turn bone 1 (leaves bone 1's first row unchanged!)
        //    + mirrored (det < 0) bone 2 + sheared non-rigid rows after palette.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 110U;
            f1.Sequence = 111U;
            auto d0 = Draw(1U, 201U, skinned, 0.0F, 1.0F, 0.0F);
            auto d1 = Draw(2U, 201U, skinned, 0.0F, 1.0F, 0.0F);
            for (size_t r = 0; r < 0x56U; ++r) {
                d0.VertexShader.Uniforms.Floats[r] = {};
                d1.VertexShader.Uniforms.Floats[r] = {};
            }
            // Bone 0 (c25..c27): unchanged identity.
            putMatrix(d0, 25U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
            putMatrix(d1, 25U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
            // Bone 1 (c28..c30): pure X-axis 150-degree turn (row 28 unchanged!).
            putMatrix(d0, 28U, makeTrs({1.0F, 0.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {1.0F, 2.0F, 3.0F}));
            putMatrix(d1, 28U, makeTrs({1.0F, 0.0F, 0.0F}, 150.0F, {1.0F, 1.0F, 1.0F}, {1.0F, 4.0F, 5.0F}));
            // Bone 2 (c31..c33): mirrored scale (-1, 1, 1) turning 150 deg around Z.
            putMatrix(d0, 31U, makeTrs({0.0F, 0.0F, 1.0F}, 0.0F, {-1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
            putMatrix(d1, 31U, makeTrs({0.0F, 0.0F, 1.0F}, 150.0F, {-1.0F, 1.0F, 1.0F}, {2.0F, 4.0F, 6.0F}));
            // Slot 3 (c34..c36): strongly sheared matrix -> must keep linear blend.
            d0.VertexShader.Uniforms.Floats[34] = {1.0F, 0.6F, 0.0F, 0.0F};
            d0.VertexShader.Uniforms.Floats[35] = {0.0F, 1.0F, 0.0F, 0.0F};
            d0.VertexShader.Uniforms.Floats[36] = {0.0F, 0.0F, 1.0F, 0.0F};
            d1.VertexShader.Uniforms.Floats[34] = {1.0F, 0.8F, 0.0F, 2.0F};
            d1.VertexShader.Uniforms.Floats[35] = {0.0F, 1.0F, 0.0F, 0.0F};
            d1.VertexShader.Uniforms.Floats[36] = {0.0F, 0.0F, 1.0F, 0.0F};
            f0.Draws.push_back(std::move(d0));
            f1.Draws.push_back(std::move(d1));

            Sm3dlPicaVisualTransitionStats statsOn;
            Sm3dlPicaVisualFrameViewSample sampleOn;
            SetSm3dlPicaVisualRigidMatrixBlendOverride(1);
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, statsOn, sampleOn),
                  "B37 on: mixed unchanged/X-turn/mirrored/sheared palette samples");
            const auto& uOn = sampleOn.Draws[0].VertexUniforms->Floats;
            Check(Near(uOn[25][0], 1.0F) && Near(uOn[26][1], 1.0F) && Near(uOn[27][2], 1.0F),
                  "B37 on: unchanged identity bone 0 stays aligned and exact");
            Check(checkOrthogonalAndLength(uOn, 28U, {1.0F, 1.0F, 1.0F}, true),
                  "B37 on: X-axis 150-degree turn after unchanged bone stays aligned and orthogonal");
            Check(checkOrthogonalAndLength(uOn, 31U, {1.0F, 1.0F, 1.0F}, false) &&
                      Near(uOn[31][3], 1.0F) && Near(uOn[32][3], 2.0F) && Near(uOn[33][3], 3.0F),
                  "B37 on: mirrored (det < 0) bone stays orthogonal");
            // Non-singular sheared bone inside the indexed palette takes polar
            // decomposition (smoothly close to 0.7 shear, exact translation).
            Check(std::fabs(uOn[34][1] - 0.7F) < 2.0e-3F && Near(uOn[34][3], 1.0F),
                  "B37 on: non-singular sheared bone in palette blends smoothly via polar decomposition");
        }

        // 3b. B37 glove-pixel regression: turning palette with rigid bones 0, 1, 3
        //     and a sheared non-orthogonal bone 2 (c31: R_y * S_nonuniform * R_z)
        //     followed by an unchanged zero slot (c37) and stale non-matrix rows (c40).
        //     All four active bones must rotate together via slerp with zero separation
        //     at a vertex weighted between rigid bone 1 and sheared bone 2 (or 2 and 3).
        {
            const auto mul3 = [](const std::array<std::array<float, 4>, 3>& a,
                                 const std::array<std::array<float, 4>, 3>& b) {
                std::array<std::array<float, 4>, 3> out{};
                for (size_t i = 0; i < 3U; ++i) {
                    for (size_t j = 0; j < 3U; ++j) {
                        out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
                    }
                    out[i][3] = a[i][3] + b[i][3];
                }
                return out;
            };
            const auto applyMat = [](const std::array<std::array<float, 4>, 96>& u, size_t start,
                                     std::array<float, 3> p) -> std::array<float, 3> {
                return {
                    u[start][0] * p[0] + u[start][1] * p[1] + u[start][2] * p[2] + u[start][3],
                    u[start + 1U][0] * p[0] + u[start + 1U][1] * p[1] + u[start + 1U][2] * p[2] + u[start + 1U][3],
                    u[start + 2U][0] * p[0] + u[start + 2U][1] * p[1] + u[start + 2U][2] * p[2] + u[start + 2U][3],
                };
            };

            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 112U;
            f1.Sequence = 113U;
            auto d0 = Draw(1U, 203U, skinned, 0.0F, 1.0F, 0.0F);
            auto d1 = Draw(2U, 203U, skinned, 0.0F, 1.0F, 0.0F);
            for (size_t r = 0; r < 0x56U; ++r) {
                d0.VertexShader.Uniforms.Floats[r] = {};
                d1.VertexShader.Uniforms.Floats[r] = {};
            }
            const auto rot0 = makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F});
            const auto rot150 = makeTrs({0.0F, 1.0F, 0.0F}, 150.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F});
            const auto rot75 = makeTrs({0.0F, 1.0F, 0.0F}, 75.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F});
            // S * R_z(35 deg): non-orthogonal in BOTH columns and rows!
            const auto scaleOnly = makeTrs({0.0F, 0.0F, 1.0F}, 0.0F, {1.4F, 0.7F, 1.0F}, {0.0F, 0.0F, 0.0F});
            const auto childRot = makeTrs({0.0F, 0.0F, 1.0F}, 35.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F});
            const auto shearedLocal = mul3(scaleOnly, childRot);

            putMatrix(d0, 25U, rot0);
            putMatrix(d1, 25U, rot150);
            putMatrix(d0, 28U, rot0);
            putMatrix(d1, 28U, rot150);
            // Bone 2 (c31..c33): sheared non-rigid bone turning 150 degrees with the skeleton.
            putMatrix(d0, 31U, mul3(rot0, shearedLocal));
            putMatrix(d1, 31U, mul3(rot150, shearedLocal));
            // Bone 3 (c34..c36): rigid bone AFTER c31 (previously left row-blended!).
            putMatrix(d0, 34U, rot0);
            putMatrix(d1, 34U, rot150);
            // Slot 4 (c37..c39): unchanged zero slot (like c70).
            // Slot 5 (c40..c42): changed stale non-matrix data after the unchanged zero gap.
            d0.VertexShader.Uniforms.Floats[40] = {1.0F, 0.0F, 0.0F, 0.0F};
            d1.VertexShader.Uniforms.Floats[40] = {3.0F, 0.0F, 0.0F, 0.0F};
            f0.Draws.push_back(std::move(d0));
            f1.Draws.push_back(std::move(d1));

            Sm3dlPicaVisualTransitionStats statsOn;
            Sm3dlPicaVisualFrameViewSample sampleOn;
            SetSm3dlPicaVisualRigidMatrixBlendOverride(1);
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, statsOn, sampleOn) &&
                      sampleOn.Draws.size() == 1U,
                  "B37 on: palette with sheared bone at c31 samples");
            const auto& uOn = sampleOn.Draws[0].VertexUniforms->Floats;
            // Bone 3 (c34..c36) after c31 MUST be rigidly slerped (length 1.0, NOT ~0.259!).
            Check(checkOrthogonalAndLength(uOn, 34U, {1.0F, 1.0F, 1.0F}, true),
                  "B37 on: bone 3 after sheared bone c31 stays rigidly slerped");
            // Compare transformed point on sheared bone 2 against exact 75-degree turn * shearedLocal.
            const auto expectedBone2 = mul3(rot75, shearedLocal);
            std::array<std::array<float, 4>, 96> expectedU{};
            for (size_t i = 0; i < 3U; ++i) expectedU[31U + i] = expectedBone2[i];
            const std::array<float, 3> testPt{1.0F, 0.5F, -0.75F};
            const auto gotB2 = applyMat(uOn, 31U, testPt);
            const auto expB2 = applyMat(expectedU, 31U, testPt);
            const auto gotB1 = applyMat(uOn, 28U, testPt);
            const auto gotB3 = applyMat(uOn, 34U, testPt);
            const float errB2 = std::sqrt((gotB2[0] - expB2[0]) * (gotB2[0] - expB2[0]) +
                                          (gotB2[1] - expB2[1]) * (gotB2[1] - expB2[1]) +
                                          (gotB2[2] - expB2[2]) * (gotB2[2] - expB2[2]));
            const float sep13 = std::sqrt((gotB1[0] - gotB3[0]) * (gotB1[0] - gotB3[0]) +
                                          (gotB1[1] - gotB3[1]) * (gotB1[1] - gotB3[1]) +
                                          (gotB1[2] - gotB3[2]) * (gotB1[2] - gotB3[2]));
            Check(errB2 < 1.0e-3F && sep13 < 1.0e-4F,
                  "B37 on: sheared bone c31 and rigid neighbours turn together with zero separation");
            Check(Near(uOn[40][0], 2.0F),
                  "B37 on: stale non-matrix data after unchanged zero slot keeps linear blend");
        }

        // 3c. B37 atomic palette fallback: if an active changed bone genuinely fails
        //     even polar decomposition (singular det == 0, or reflection flip det > 0 -> det < 0),
        //     the ENTIRE palette must stay on linear row blend so bones never split apart.
        for (int failureKind = 0; failureKind < 2; ++failureKind) {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = static_cast<uint64_t>(114 + failureKind * 2);
            f1.Sequence = f0.Sequence + 1U;
            auto d0 = Draw(1U, 204U + static_cast<uint64_t>(failureKind), skinned, 0.0F, 1.0F, 0.0F);
            auto d1 = Draw(2U, 204U + static_cast<uint64_t>(failureKind), skinned, 0.0F, 1.0F, 0.0F);
            for (size_t r = 0; r < 0x56U; ++r) {
                d0.VertexShader.Uniforms.Floats[r] = {};
                d1.VertexShader.Uniforms.Floats[r] = {};
            }
            // Bone 0 (c25..c27): valid rigid 150-degree Y turn.
            putMatrix(d0, 25U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
            putMatrix(d1, 25U, makeTrs({0.0F, 1.0F, 0.0F}, 150.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
            if (failureKind == 0) {
                // Bone 1 (c28..c30): singular collapsed matrix (det == 0, changed).
                d0.VertexShader.Uniforms.Floats[28] = {1.0F, 0.0F, 0.0F, 0.0F};
                d0.VertexShader.Uniforms.Floats[29] = {0.0F, 1.0F, 0.0F, 0.0F};
                d0.VertexShader.Uniforms.Floats[30] = {0.0F, 0.0F, 0.0F, 0.0F};
                d1.VertexShader.Uniforms.Floats[28] = {0.5F, 0.5F, 0.0F, 1.0F};
                d1.VertexShader.Uniforms.Floats[29] = {-0.5F, 0.5F, 0.0F, 0.0F};
                d1.VertexShader.Uniforms.Floats[30] = {0.0F, 0.0F, 0.0F, 0.0F};
            } else {
                // Bone 1 (c28..c30): reflection flip (det +1 -> det -1).
                putMatrix(d0, 28U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
                putMatrix(d1, 28U, makeTrs({0.0F, 1.0F, 0.0F}, 150.0F, {-1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
            }
            f0.Draws.push_back(std::move(d0));
            f1.Draws.push_back(std::move(d1));

            Sm3dlPicaVisualTransitionStats statsOff, statsOn;
            Sm3dlPicaVisualFrameViewSample sampleOff, sampleOn;
            SetSm3dlPicaVisualRigidMatrixBlendOverride(0);
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, statsOff, sampleOff),
                  "B37 off: failing-bone palette samples");
            SetSm3dlPicaVisualRigidMatrixBlendOverride(1);
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, statsOn, sampleOn),
                  "B37 on: failing-bone palette samples");
            const auto& uOff = sampleOff.Draws[0].VertexUniforms->Floats;
            const auto& uOn = sampleOn.Draws[0].VertexUniforms->Floats;
            bool exactLinearMatch = true;
            for (size_t r = 25U; r < 31U; ++r) {
                if (uOn[r] != uOff[r]) exactLinearMatch = false;
            }
            Check(exactLinearMatch,
                  failureKind == 0
                      ? "B37 on: singular bone reverts entire two-bone palette atomically to row blend"
                      : "B37 on: reflection-flip bone reverts entire two-bone palette atomically to row blend");
        }

        // 3d. B37 root-relative palette blend: a two-bone arm turning 150 degrees
        //     about the body. With per-bone world-space translation blend the hand
        //     cuts across the chord to distance L*cos(75 deg) ~= 0.259*L inside the
        //     body; with root-relative blending the hand stays at full arm length L
        //     from the body at alpha = 0.5 while endpoints stay exact.
        {
            const auto mulAffine = [](const std::array<std::array<float, 4>, 3>& a,
                                      const std::array<std::array<float, 4>, 3>& b) {
                std::array<std::array<float, 4>, 3> out{};
                for (size_t r = 0; r < 3U; ++r) {
                    for (size_t c = 0; c < 4U; ++c) {
                        double v = double(a[r][0]) * b[0][c] +
                                   double(a[r][1]) * b[1][c] +
                                   double(a[r][2]) * b[2][c];
                        if (c == 3U) v += a[r][3];
                        out[r][c] = static_cast<float>(v);
                    }
                }
                return out;
            };
            constexpr float kArmLength = 10.0F;
            const auto body0 = makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {10.0F, 5.0F, -3.0F});
            const auto body1 = makeTrs({0.0F, 1.0F, 0.0F}, 150.0F, {1.0F, 1.0F, 1.0F}, {20.0F, 5.0F, 7.0F});
            const auto armLocal0 = makeTrs({0.0F, 0.0F, 1.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {kArmLength, 0.0F, 0.0F});
            const auto armLocal1 = makeTrs({0.0F, 0.0F, 1.0F}, 30.0F, {1.0F, 1.0F, 1.0F}, {kArmLength, 0.0F, 0.0F});
            const auto hand0 = mulAffine(body0, armLocal0);
            const auto hand1 = mulAffine(body1, armLocal1);

            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 118U;
            f1.Sequence = 119U;
            auto d0 = Draw(1U, 206U, skinned, 0.0F, 1.0F, 0.0F);
            auto d1 = Draw(2U, 206U, skinned, 0.0F, 1.0F, 0.0F);
            for (size_t r = 0; r < 0x56U; ++r) {
                d0.VertexShader.Uniforms.Floats[r] = {};
                d1.VertexShader.Uniforms.Floats[r] = {};
            }
            putMatrix(d0, 25U, body0);
            putMatrix(d1, 25U, body1);
            putMatrix(d0, 28U, hand0);
            putMatrix(d1, 28U, hand1);
            f0.Draws.push_back(std::move(d0));
            f1.Draws.push_back(std::move(d1));

            Sm3dlPicaVisualTransitionStats statsMid, statsStart, statsEnd;
            Sm3dlPicaVisualFrameViewSample sampleMid, sampleStart, sampleEnd;
            SetSm3dlPicaVisualRigidMatrixBlendOverride(1);
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, statsMid, sampleMid) &&
                      sampleMid.Draws.size() == 1U,
                  "B37 root-rel: two-bone 150-degree arm turn samples at alpha=0.5");
            const auto& uMid = sampleMid.Draws[0].VertexUniforms->Floats;
            const float dx = uMid[28][3] - uMid[25][3];
            const float dy = uMid[29][3] - uMid[26][3];
            const float dz = uMid[30][3] - uMid[27][3];
            const float handDist = std::sqrt(dx * dx + dy * dy + dz * dz);
            const auto bodyMidExp = makeTrs({0.0F, 1.0F, 0.0F}, 75.0F, {1.0F, 1.0F, 1.0F}, {15.0F, 5.0F, 2.0F});
            const auto armLocalMidExp = makeTrs({0.0F, 0.0F, 1.0F}, 15.0F, {1.0F, 1.0F, 1.0F}, {kArmLength, 0.0F, 0.0F});
            const auto handMidExp = mulAffine(bodyMidExp, armLocalMidExp);
            float maxHandErr = 0.0F;
            for (size_t r = 0; r < 3U; ++r) {
                for (size_t c = 0; c < 4U; ++c) {
                    maxHandErr = std::max(maxHandErr, std::fabs(uMid[28U + r][c] - handMidExp[r][c]));
                }
            }
            Check(std::fabs(handDist - kArmLength) < 1.0e-3F && maxHandErr < 2.0e-3F,
                  "B37 root-rel: hand stays at arm length L from turning body and matches blend(M_0)*blend(R_1)");

            // Endpoints (alpha=0 and alpha=1) remain exact.
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.0F, statsStart, sampleStart) &&
                      AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 1.0F, statsEnd, sampleEnd),
                  "B37 root-rel: endpoints sample");
            const auto& uStart = sampleStart.Draws[0].VertexUniforms->Floats;
            const auto& uEnd = sampleEnd.Draws[0].VertexUniforms->Floats;
            bool endpointsExact = true;
            for (size_t r = 0; r < 3U; ++r) {
                if (uStart[25U + r] != body0[r] || uStart[28U + r] != hand0[r] ||
                    uEnd[25U + r] != body1[r] || uEnd[28U + r] != hand1[r]) {
                    endpointsExact = false;
                }
            }
            Check(endpointsExact, "B37 root-rel: alpha=0 and alpha=1 endpoints stay exact");

            // 3e. B37 root-relative guards (laptop sweep sw67rr findings):
            //     (a) non-unit / scaling root (Bob-omb inflating several times
            //         its size via AM-HM (a+b)^2/(4ab) when root scales 0.15->1.0)
            //         and squashed/anisotropic root fall back to per-bone blend.
            {
                const auto samplePair = [&](const std::array<std::array<float, 4>, 3>& m0a,
                                            const std::array<std::array<float, 4>, 3>& m0b,
                                            const std::array<std::array<float, 4>, 3>& m1a,
                                            const std::array<std::array<float, 4>, 3>& m1b,
                                            const std::array<float, 3>* camShift = nullptr) {
                    Sm3dlPicaVisualFrame gf0, gf1;
                    gf0.Sequence = 130U;
                    gf1.Sequence = 131U;
                    auto gd0 = Draw(1U, 207U, skinned, 0.0F, 1.0F, 0.0F);
                    auto gd1 = Draw(2U, 207U, skinned, 0.0F, 1.0F, 0.0F);
                    for (size_t r = 0; r < 0x56U; ++r) {
                        gd0.VertexShader.Uniforms.Floats[r] = {};
                        gd1.VertexShader.Uniforms.Floats[r] = {};
                    }
                    if (camShift != nullptr) {
                        gd0.VertexShader.Uniforms.Floats[0x5AU] = {1.0F, 0.0F, 0.0F, 0.0F};
                        gd0.VertexShader.Uniforms.Floats[0x5BU] = {0.0F, 1.0F, 0.0F, 0.0F};
                        gd0.VertexShader.Uniforms.Floats[0x5CU] = {0.0F, 0.0F, 1.0F, 0.0F};
                        gd1.VertexShader.Uniforms.Floats[0x5AU] = {1.0F, 0.0F, 0.0F, (*camShift)[0]};
                        gd1.VertexShader.Uniforms.Floats[0x5BU] = {0.0F, 1.0F, 0.0F, (*camShift)[1]};
                        gd1.VertexShader.Uniforms.Floats[0x5CU] = {0.0F, 0.0F, 1.0F, (*camShift)[2]};
                    }
                    putMatrix(gd0, 25U, m0a);
                    putMatrix(gd1, 25U, m0b);
                    putMatrix(gd0, 28U, m1a);
                    putMatrix(gd1, 28U, m1b);
                    gf0.Draws.push_back(std::move(gd0));
                    gf1.Draws.push_back(std::move(gd1));
                    Sm3dlPicaVisualTransitionStats st;
                    Sm3dlPicaVisualFrameViewSample sp;
                    SetSm3dlPicaVisualRigidMatrixBlendOverride(1);
                    const bool ok = AnalyzeAndSampleSm3dlPicaVisualFrameView(gf0, gf1, 0.5F, st, sp) &&
                                    sp.Draws.size() == 1U && sp.Draws[0].VertexUniforms.has_value();
                    Check(ok, "B37 guard case samples");
                    return sp.Draws[0].VertexUniforms->Floats;
                };
                const auto colLen = [](const std::array<std::array<float, 4>, 96>& u, size_t base, size_t col) {
                    return std::sqrt(u[base][col] * u[base][col] +
                                     u[base + 1U][col] * u[base + 1U][col] +
                                     u[base + 2U][col] * u[base + 2U][col]);
                };

                // Guard 1a: scaling root (0.15 -> 1.0) must not inflate unit child bone.
                {
                    const auto r0 = makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {0.15F, 0.15F, 0.15F}, {0.0F, 0.0F, 0.0F});
                    const auto r1 = makeTrs({0.0F, 1.0F, 0.0F}, 90.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F});
                    const auto c0 = makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {5.0F, 0.0F, 0.0F});
                    const auto c1 = makeTrs({0.0F, 1.0F, 0.0F}, 90.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, -5.0F});
                    const auto u = samplePair(r0, r1, c0, c1);
                    const float cScale = colLen(u, 28U, 0U);
                    Check(std::fabs(cScale - 1.0F) < 1.0e-3F,
                          "B37 guard: scaling root (0.15->1.0) falls back to per-bone without inflating child");
                }
                // Guard 1b: squashed/anisotropic root falls back to per-bone blend.
                {
                    const auto r0 = makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.5F, 0.35F, 1.5F}, {0.0F, 0.0F, 0.0F});
                    const auto r1 = makeTrs({0.0F, 1.0F, 0.0F}, 150.0F, {1.5F, 0.35F, 1.5F}, {0.0F, 0.0F, 0.0F});
                    const auto c0 = makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {kArmLength, 0.0F, 0.0F});
                    const auto c1 = makeTrs({0.0F, 1.0F, 0.0F}, 150.0F, {1.0F, 1.0F, 1.0F},
                                            {-kArmLength * 0.8660254F, 0.0F, -kArmLength * 0.5F});
                    const auto u = samplePair(r0, r1, c0, c1);
                    // Per-bone linear translation lands on the chord (~0.259*L), not arc (L).
                    const float dist = std::sqrt(u[28][3] * u[28][3] + u[30][3] * u[30][3]);
                    Check(dist < 0.4F * kArmLength && std::fabs(colLen(u, 28U, 1U) - 1.0F) < 1.0e-3F,
                          "B37 guard: squashed anisotropic root falls back to per-bone blend");
                }
                // Guard 2a: jumping root (> kPlaceMaxThreshold) skips root-relative.
                {
                    const auto r0 = makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F});
                    const auto r1 = makeTrs({0.0F, 1.0F, 0.0F}, 150.0F, {1.0F, 1.0F, 1.0F}, {350.0F, 0.0F, 0.0F});
                    const auto c0 = mulAffine(r0, armLocal0);
                    const auto c1 = mulAffine(r1, armLocal1);
                    const auto u = samplePair(r0, r1, c0, c1);
                    const float dxJ = u[28][3] - u[25][3];
                    const float dzJ = u[30][3] - u[27][3];
                    const float distJ = std::sqrt(dxJ * dxJ + dzJ * dzJ);
                    Check(distJ < 0.4F * kArmLength,
                          "B37 guard: jumping root (> 200 units) falls back to per-bone blend");
                }
                // Guard 2b: moving camera with non-jumping world root still uses root-relative.
                {
                    const std::array<float, 3> camShift{350.0F, 0.0F, 0.0F};
                    const auto r0 = makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F});
                    const auto r1 = makeTrs({0.0F, 1.0F, 0.0F}, 150.0F, {1.0F, 1.0F, 1.0F}, {352.0F, 0.0F, 0.0F});
                    const auto c0 = mulAffine(r0, armLocal0);
                    const auto c1 = mulAffine(r1, armLocal1);
                    const auto u = samplePair(r0, r1, c0, c1, &camShift);
                    const float dxC = u[28][3] - u[25][3];
                    const float dzC = u[30][3] - u[27][3];
                    const float distC = std::sqrt(dxC * dxC + dzC * dzC);
                    Check(std::fabs(distC - kArmLength) < 1.0e-2F,
                          "B37 guard: camera shift without world root jump still uses root-relative");
                }
                // Guard 3: child turning > 90 deg relative to root (e.g. bone 1
                // staying fixed in world while bone 0 turns 150 deg) falls back
                // atomically to per-bone instead of collapsing bone 1 toward root.
                {
                    const auto r0 = makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F});
                    const auto r1 = makeTrs({0.0F, 1.0F, 0.0F}, 150.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F});
                    const auto c0 = makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {50.0F, 0.0F, 0.0F});
                    const auto c1 = makeTrs({0.0F, 1.0F, 0.0F}, 5.0F, {1.0F, 1.0F, 1.0F}, {51.0F, 0.0F, 0.0F});
                    const auto u = samplePair(r0, r1, c0, c1);
                    Check(std::fabs(u[28][3] - 50.5F) < 1.0e-3F && std::fabs(u[30][3]) < 1.0e-3F,
                          "B37 guard: >90 deg relative turn falls back atomically to per-bone");
                }
                // Guard 4: child jumping > 120 units relative to root falls back
                // atomically to per-bone.
                {
                    const auto r0 = makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F});
                    const auto r1 = makeTrs({0.0F, 1.0F, 0.0F}, 120.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F});
                    const auto far0 = makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {10.0F, 0.0F, 0.0F});
                    const auto far1 = makeTrs({0.0F, 1.0F, 0.0F}, 10.0F, {1.0F, 1.0F, 1.0F}, {200.0F, 0.0F, 0.0F});
                    const auto c0 = mulAffine(r0, far0);
                    const auto c1 = mulAffine(r1, far1);
                    const auto u = samplePair(r0, r1, c0, c1);
                    const float linX = 0.5F * (c0[0][3] + c1[0][3]);
                    const float linZ = 0.5F * (c0[2][3] + c1[2][3]);
                    Check(std::fabs(u[28][3] - linX) < 1.0e-3F && std::fabs(u[30][3] - linZ) < 1.0e-3F,
                          "B37 guard: >120 unit relative translation jump falls back to per-bone");
                }
            }

            // Comparison-cycle variant "rigid" (pica_ab_cycle.h): turns rigid
            // blend on and off inside one run without editing config/interp_rigid.
            const auto ab = Fast::PicaAbCycle::ParseConfig("8 rigid");
            Check(ab.Enabled && ab.Variants.size() == 1U &&
                      std::string(ab.Variants[0].Name) == "rigid" &&
                      ab.Variants[0].Bits == Fast::PicaAbCycle::kRigid &&
                      std::string(Fast::PicaAbCycle::NameOfIndex(ab, 0U)) == "base" &&
                      std::string(Fast::PicaAbCycle::NameOfIndex(ab, 1U)) == "rigid",
                  "B37 ab_cycle: ParseConfig(\"8 rigid\") resolves kRigid variant");

            SetSm3dlPicaVisualRigidMatrixBlendOverride(-1);
            Fast::PicaAbCycle::gState.Bits.store(0U);
            Fast::PicaAbCycle::gState.MenuBits.store(0U);
            Fast::PicaAbCycle::gState.MenuTouched.store(0U);
            Check(Sm3dlPicaVisualRigidMatrixBlendEnabled(),
                  "B37 ab_cycle: base interval leaves rigid blend on by default");

            Sm3dlPicaVisualTransitionStats statsCycleOn, statsCycleOff;
            Sm3dlPicaVisualFrameViewSample sampleCycleOn, sampleCycleOff;
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, statsCycleOn, sampleCycleOn),
                  "B37 ab_cycle: base interval samples");
            const auto& uCycleOn = sampleCycleOn.Draws[0].VertexUniforms->Floats;
            const float onDx = uCycleOn[28][3] - uCycleOn[25][3];
            const float onDy = uCycleOn[29][3] - uCycleOn[26][3];
            const float onDz = uCycleOn[30][3] - uCycleOn[27][3];
            const float onDist = std::sqrt(onDx * onDx + onDy * onDy + onDz * onDz);
            Check(std::fabs(onDist - kArmLength) < 1.0e-3F,
                  "B37 ab_cycle: base interval preserves arm length L");

            Fast::PicaAbCycle::gState.Bits.store(Fast::PicaAbCycle::kRigid);
            Check(!Sm3dlPicaVisualRigidMatrixBlendEnabled(),
                  "B37 ab_cycle: rigid variant interval flips rigid blend off");
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, statsCycleOff, sampleCycleOff),
                  "B37 ab_cycle: rigid variant interval samples");
            const auto& uCycleOff = sampleCycleOff.Draws[0].VertexUniforms->Floats;
            const float offDx = uCycleOff[28][3] - uCycleOff[25][3];
            const float offDy = uCycleOff[29][3] - uCycleOff[26][3];
            const float offDz = uCycleOff[30][3] - uCycleOff[27][3];
            const float offDist = std::sqrt(offDx * offDx + offDy * offDy + offDz * offDz);
            Check(offDist < 0.35F * kArmLength,
                  "B37 ab_cycle: rigid variant interval uses linear row blend (hand collapses to chord)");

            // Menu override masks out the cycle bit while touched.
            Fast::PicaAbCycle::gState.MenuTouched.store(Fast::PicaAbCycle::kRigid);
            Check(Sm3dlPicaVisualRigidMatrixBlendEnabled(),
                  "B37 ab_cycle: MenuTouched overrides cycle bit");
            Fast::PicaAbCycle::gState.MenuTouched.store(0U);
            Fast::PicaAbCycle::gState.Bits.store(0U);
            Check(Sm3dlPicaVisualRigidMatrixBlendEnabled(),
                  "B37 ab_cycle: clearing cycle bit returns rigid blend to on");
        }

        // 3f. Constant-indexed single-bone draw sharing a MOVA vertex shader:
        //     when the MOVA bone index comes solely from a PerInstance (fixed)
        //     attribute, only the actually-read 3-row slot (c25..c27) is SLERPed,
        //     never scanning stale leftover palette registers in c28..c85.
        //     Covers both standard anisotropic scale (120, 300, 120) and tall
        //     cylinders (120, 500, 120) exceeding the 4x rigid scale ratio.
        for (int scaleCase = 0; scaleCase < 2; ++scaleCase) {
            const float sy = scaleCase == 0 ? 300.0F : 500.0F;
            const float turnDeg = scaleCase == 0 ? 155.0F : 168.0F;
            const auto mkSwiz = [](uint32_t mask) -> uint32_t {
                // Identity swizzle (xyzw) for src1 and src2 with write mask.
                constexpr uint32_t kId = (0U << 6U) | (1U << 4U) | (2U << 2U) | 3U;
                return (mask & 0xFU) | (kId << 5U) | (kId << 14U);
            };
            auto fixedIndexProg = Program(true, true);
            fixedIndexProg->AffineLayout = {};
            fixedIndexProg->ProgramWords = std::make_shared<const std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                // MUL r1, c93, v7  (desc 0: full xyzw)
                (0x08U << 26U) | (17U << 21U) | ((0x20U + 93U) << 12U) | (7U << 7U) | 0U,
                // MOVA a0.x, r1    (desc 1: x mask)
                (0x12U << 26U) | (17U << 12U) | 1U,
                // DP4 r7.x/y/z, c25[a0.x]..c27[a0.x], v0
                (0x02U << 26U) | (23U << 21U) | (1U << 19U) | ((0x20U + 25U) << 12U) | (0U << 7U) | 1U,
                (0x02U << 26U) | (23U << 21U) | (1U << 19U) | ((0x20U + 26U) << 12U) | (0U << 7U) | 2U,
                (0x02U << 26U) | (23U << 21U) | (1U << 19U) | ((0x20U + 27U) << 12U) | (0U << 7U) | 3U,
                // DP4 o0.x, c86, r7
                (0x02U << 26U) | (0U << 21U) | ((0x20U + 86U) << 12U) | (23U << 7U) | 1U,
                // END
                0x22U << 26U,
            });
            fixedIndexProg->SwizzleWords = std::make_shared<const std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                mkSwiz(0xFU), mkSwiz(0x8U), mkSwiz(0x4U), mkSwiz(0x2U),
            });
            const Kind fixedIndexKind{"fixed-mova single bone", fixedIndexProg, static_cast<uint8_t>(9U + scaleCase), false};

            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 140U + static_cast<uint64_t>(scaleCase * 2);
            f1.Sequence = f0.Sequence + 1U;
            auto d0 = Draw(1U, 210U + static_cast<uint64_t>(scaleCase), fixedIndexKind, 0.0F, 1.0F, 0.0F);
            auto d1 = Draw(2U, 210U + static_cast<uint64_t>(scaleCase), fixedIndexKind, 0.0F, 1.0F, 0.0F);
            for (size_t r = 0; r < 0x56U; ++r) {
                d0.VertexShader.Uniforms.Floats[r] = {};
                d1.VertexShader.Uniforms.Floats[r] = {};
            }
            d0.VertexShader.Uniforms.Floats[93] = {3.0F, 3.0F, 3.0F, 3.0F};
            d1.VertexShader.Uniforms.Floats[93] = {3.0F, 3.0F, 3.0F, 3.0F};

            // Attach PerVertex v0 (position) and PerInstance fixed v7 = {0,0,0,0} (bone index 0).
            const auto attachAttrs = [](Sm3dlPicaVulkanDrawPlan& plan) {
                Sm3dlPicaVulkanVertexBinding vtxBind;
                vtxBind.Binding = 0U;
                vtxBind.ByteStride = 12U;
                vtxBind.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
                vtxBind.Bytes.assign(36U, 0U);
                Sm3dlPicaVulkanVertexBinding instBind;
                instBind.Binding = 1U;
                instBind.ByteStride = 16U;
                instBind.InputRate = Sm3dlPicaVertexInputRate::PerInstance;
                instBind.Bytes.assign(16U, 0U);
                plan.VertexBindings.push_back(std::move(vtxBind));
                plan.VertexBindings.push_back(std::move(instBind));
                plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 0U});
                plan.VertexAttributes.push_back({7U, 1U, Sm3dlPicaVertexFormat::Float, 4U, 0U});
            };
            attachAttrs(d0);
            attachAttrs(d1);

            // Active bone 0 at c25..c27: rotating Y-axis cylinder volume.
            putMatrix(d0, 25U, makeTrs({0.0F, 1.0F, 0.0F}, -17.0F, {120.0F, sy, 120.0F}, {298.0F, 10.0F, -231.0F}));
            putMatrix(d1, 25U, makeTrs({0.0F, 1.0F, 0.0F}, -17.0F + turnDeg, {120.0F, sy, 120.0F}, {300.0F, 14.0F, -233.0F}));
            // Stale leftover changed bone at c28..c30 from an unrelated earlier draw.
            putMatrix(d0, 28U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {548.0F, 9.0F, 66.0F}));
            putMatrix(d1, 28U, makeTrs({0.0F, 1.0F, 0.0F}, 150.0F, {1.0F, 1.0F, 1.0F}, {560.0F, 9.0F, 68.0F}));
            // Stale leftover singular garbage right at c31..c33 (previously caused atomic rollback!).
            d0.VertexShader.Uniforms.Floats[31] = {0.834F, -0.515F, -0.199F, 552.853F};
            d1.VertexShader.Uniforms.Floats[31] = {0.557F, -0.823F, -0.111F, 578.506F};
            d0.VertexShader.Uniforms.Floats[32] = {-152.0F, 0.0F, 0.0F, 1.0F};
            d1.VertexShader.Uniforms.Floats[32] = {-152.0F, 0.0F, 0.0F, 1.0F};
            d0.VertexShader.Uniforms.Floats[33] = {99.0F, 0.0F, -1.0F, 0.0F};
            d1.VertexShader.Uniforms.Floats[33] = {99.0F, 0.0F, -1.0F, 0.0F};

            f0.Draws.push_back(std::move(d0));
            f1.Draws.push_back(std::move(d1));

            Sm3dlPicaVisualTransitionStats statsOn;
            Sm3dlPicaVisualFrameViewSample sampleOn;
            SetSm3dlPicaVisualRigidMatrixBlendOverride(1);
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, statsOn, sampleOn) &&
                      sampleOn.Draws.size() == 1U,
                  "B37 fixed-mova: single-bone draw with stale c28..c33 samples");
            const auto& uOn = sampleOn.Draws[0].VertexUniforms->Floats;
            Check(checkOrthogonalAndLength(uOn, 25U, {120.0F, sy, 120.0F}, false) &&
                      Near(uOn[25][3], 299.0F) && Near(uOn[26][3], 12.0F) && Near(uOn[27][3], -232.0F),
                  scaleCase == 0
                      ? "B37 fixed-mova: 155-deg (120,300,120) volume SLERPs without radius collapse despite stale c28..c33"
                      : "B37 fixed-mova: 168-deg tall (120,500,120) volume SLERPs without radius collapse despite stale c28..c33");
            // Stale unused c28..c30 must stay linearly blended (radius collapses to cos(75 deg) ~= 0.259).
            const float staleCol0Len =
                std::sqrt(uOn[28][0] * uOn[28][0] + uOn[29][0] * uOn[29][0] + uOn[30][0] * uOn[30][0]);
            Check(staleCol0Len < 0.35F,
                  "B37 fixed-mova: unread stale registers c28..c30 are not touched");
        }

        // 3g. Multi-bone palette gap checkpointing: if an unchanged non-matrix gap
        //     (c31..c33) is followed by a changed stale triple that passes polar
        //     decomposition (c34..c36) and then a failing stale triple (c37..c39),
        //     only the incomplete post-gap tail is dropped; valid pre-gap bones
        //     (c25..c27) must remain SLERPed instead of rolling back to linear.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 146U;
            f1.Sequence = 147U;
            auto d0 = Draw(1U, 212U, skinned, 0.0F, 1.0F, 0.0F);
            auto d1 = Draw(2U, 212U, skinned, 0.0F, 1.0F, 0.0F);
            for (size_t r = 0; r < 0x56U; ++r) {
                d0.VertexShader.Uniforms.Floats[r] = {};
                d1.VertexShader.Uniforms.Floats[r] = {};
            }
            // Active bone 0 at c25..c27: 155-degree Y turn.
            putMatrix(d0, 25U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {10.0F, 20.0F, 30.0F}));
            putMatrix(d1, 25U, makeTrs({0.0F, 1.0F, 0.0F}, 155.0F, {1.0F, 1.0F, 1.0F}, {12.0F, 20.0F, 32.0F}));
            // Unchanged valid bone 1 at c28..c30.
            putMatrix(d0, 28U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
            putMatrix(d1, 28U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
            // Unchanged non-transform gap at c31..c33 (det == 0).
            d0.VertexShader.Uniforms.Floats[31] = {0.0F, 0.0F, 1.0F, 0.0F};
            d1.VertexShader.Uniforms.Floats[31] = {0.0F, 0.0F, 1.0F, 0.0F};
            d0.VertexShader.Uniforms.Floats[32] = {-152.0F, 0.0F, 0.0F, 1.0F};
            d1.VertexShader.Uniforms.Floats[32] = {-152.0F, 0.0F, 0.0F, 1.0F};
            d0.VertexShader.Uniforms.Floats[33] = {99.0F, 0.0F, -1.0F, 0.0F};
            d1.VertexShader.Uniforms.Floats[33] = {99.0F, 0.0F, -1.0F, 0.0F};
            // Post-gap changed stale triple at c34..c36 that passes rigid/polar.
            putMatrix(d0, 34U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
            putMatrix(d1, 34U, makeTrs({0.0F, 1.0F, 0.0F}, 150.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
            // Post-gap failing stale triple at c37..c39 (singular det == 0).
            d0.VertexShader.Uniforms.Floats[37] = {1.0F, 0.0F, 0.0F, 0.0F};
            d1.VertexShader.Uniforms.Floats[37] = {3.0F, 0.0F, 0.0F, 0.0F};
            f0.Draws.push_back(std::move(d0));
            f1.Draws.push_back(std::move(d1));

            Sm3dlPicaVisualTransitionStats statsOn;
            Sm3dlPicaVisualFrameViewSample sampleOn;
            SetSm3dlPicaVisualRigidMatrixBlendOverride(1);
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, statsOn, sampleOn) &&
                      sampleOn.Draws.size() == 1U,
                  "B37 gap checkpoint: palette with post-gap accidental matrix + failure samples");
            const auto& uOn = sampleOn.Draws[0].VertexUniforms->Floats;
            Check(checkOrthogonalAndLength(uOn, 25U, {1.0F, 1.0F, 1.0F}, false),
                  "B37 gap checkpoint: pre-gap bone c25..c27 remains SLERPed");
            const float postGapLen =
                std::sqrt(uOn[34][0] * uOn[34][0] + uOn[35][0] * uOn[35][0] + uOn[36][0] * uOn[36][0]);
            Check(postGapLen < 0.35F,
                  "B37 gap checkpoint: incomplete post-gap tail c34..c36 is rolled back to linear");
        }

        // 4. Lead mode (alpha = 1.5) extrapolates a turning model-view matrix rigidly.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 120U;
            f1.Sequence = 121U;
            auto d0 = Draw(1U, 202U, model, 0.0F, 1.0F, 0.0F);
            auto d1 = Draw(2U, 202U, model, 0.0F, 1.0F, 0.0F);
            putMatrix(d0, kModelViewRow, makeTrs({0.0F, 0.0F, 1.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
            putMatrix(d1, kModelViewRow, makeTrs({0.0F, 0.0F, 1.0F}, 90.0F, {1.0F, 1.0F, 1.0F}, {10.0F, 0.0F, 0.0F}));
            f0.Draws.push_back(std::move(d0));
            f1.Draws.push_back(std::move(d1));

            Sm3dlPicaPreparedVisualTransition transition;
            Sm3dlPicaVisualTransitionOptions options;
            options.ExactStep = true;
            transition.SetOptions(options);
            Check(transition.Prepare(f0, f1), "B37 lead: transition prepares");
            Fast::PicaAbCycle::gState.MenuBits.store(Fast::PicaAbCycle::kLead);
            SetSm3dlPicaVisualRigidMatrixBlendOverride(1);
            Sm3dlPicaVisualFrameViewSample leadSample;
            Check(transition.Sample(f0, f1, 0.5F, leadSample) && leadSample.Draws.size() == 1U,
                  "B37 lead: extrapolated sample succeeds");
            const auto& uLead = leadSample.Draws[0].VertexUniforms->Floats;
            const float expectedCos135 = static_cast<float>(std::cos(135.0 * 3.14159265358979323846 / 180.0));
            const float expectedSin135 = static_cast<float>(std::sin(135.0 * 3.14159265358979323846 / 180.0));
            Check(checkOrthogonalAndLength(uLead, kModelViewRow, {1.0F, 1.0F, 1.0F}, true) &&
                      Near(uLead[kModelViewRow][0], expectedCos135) &&
                      Near(uLead[kModelViewRow][1], -expectedSin135) &&
                      Near(uLead[kModelViewRow][3], 15.0F),
                  "B37 lead: 90-degree turn extrapolates orthogonally to 135 degrees");
            Fast::PicaAbCycle::gState.MenuBits.store(0U);
        }

        SetSm3dlPicaVisualRigidMatrixBlendOverride(-1);
    }

    // Visual draw identity: fast zero-skipping FNV-1a must match a verbatim
    // byte-by-byte FNV-1a across empty, sparse, and populated composition,
    // loader, and texture fields.
    {
        constexpr uint64_t kRefOffset = 1469598103934665603ULL;
        constexpr uint64_t kRefPrime = 1099511628211ULL;
        const auto refHash = [](uint64_t& hash, const auto& value) {
            const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
            for (size_t i = 0; i < sizeof(value); ++i) {
                hash = (hash ^ bytes[i]) * kRefPrime;
            }
        };
        const auto referenceIdentity = [&](const Sm3dlPicaVulkanDrawPlan& plan) {
            uint64_t h = kRefOffset;
            refHash(h, plan.CompositionDomain);
            refHash(h, plan.Composition.Layer);
            refHash(h, plan.Composition.Provenance);
            refHash(h, plan.Composition.SourcePc);
            refHash(h, plan.Composition.NativeValue);
            refHash(h, plan.Composition.NativeProjectedShadow);
            refHash(h, plan.Composition.NativeActorGeometry);
            refHash(h, plan.Composition.NativeActorIdentity);
            const auto& t = plan.Composition.TemporalIdentity;
            refHash(h, t.Owner);
            refHash(h, t.Instance);
            refHash(h, t.Part);
            refHash(h, t.Slot);
            refHash(h, t.Lifetime);
            refHash(h, plan.Composition.IsolatedLighting);
            refHash(h, plan.VertexShader.StateKey);
            refHash(h, plan.FragmentShader.StateKey);
            refHash(h, plan.Indexed);
            refHash(h, plan.IndicesAre16Bit);
            refHash(h, plan.VertexCount);
            refHash(h, plan.State.VertexInput.PhysicalBaseAddress);
            refHash(h, plan.State.VertexInput.IndexPhysicalAddress);
            refHash(h, plan.State.VertexInput.VertexOffset);
            for (const auto& loader : plan.State.VertexInput.Loaders) {
                refHash(h, loader.PhysicalAddress);
                refHash(h, loader.DataOffset);
                refHash(h, loader.ByteStride);
                refHash(h, loader.ComponentCount);
                for (const uint8_t c : loader.Components) {
                    refHash(h, c);
                }
            }
            for (const auto& tex : plan.Textures) {
                refHash(h, tex.Slot);
                refHash(h, tex.State.PhysicalAddress);
                refHash(h, tex.State.Width);
                refHash(h, tex.State.Height);
                refHash(h, tex.State.Format);
                refHash(h, tex.State.Type);
            }
            refHash(h, plan.State.Framebuffer.Width);
            refHash(h, plan.State.Framebuffer.Height);
            refHash(h, plan.State.Framebuffer.ColorFormat);
            refHash(h, plan.State.Framebuffer.DepthFormat);
            refHash(h, plan.State.Topology);
            return h;
        };

        uint64_t rng = 0x517cc1b727220a95ULL;
        const auto nextRng = [&]() {
            rng ^= rng >> 12U;
            rng ^= rng << 25U;
            rng ^= rng >> 27U;
            return rng * 2685821657736338717ULL;
        };
        bool allIdentityEqual = true;
        for (size_t trial = 0; trial < 200U; ++trial) {
            Sm3dlPicaVulkanDrawPlan plan;
            plan.CompositionDomain = static_cast<Sm3dlPicaCompositionDomain>(nextRng() % 3U);
            plan.Composition.Layer = static_cast<Sm3dlPicaCompositionLayer>(nextRng() % 5U);
            plan.Composition.Provenance = static_cast<Sm3dlPicaCompositionProvenance>(nextRng() % 4U);
            if ((trial % 3U) != 0U) {
                plan.Composition.SourcePc = static_cast<uint32_t>(nextRng());
                plan.Composition.NativeValue = static_cast<uint32_t>(nextRng());
                plan.Composition.NativeProjectedShadow = (nextRng() & 1U) != 0U;
                plan.Composition.NativeActorGeometry = (nextRng() & 1U) != 0U;
                plan.Composition.NativeActorIdentity = nextRng();
                plan.Composition.IsolatedLighting = (nextRng() & 1U) != 0U;
                if ((trial % 2U) == 0U) {
                    plan.Composition.TemporalIdentity.Owner = nextRng();
                    plan.Composition.TemporalIdentity.Instance = nextRng();
                    plan.Composition.TemporalIdentity.Part = nextRng();
                    plan.Composition.TemporalIdentity.Slot = nextRng();
                    plan.Composition.TemporalIdentity.Lifetime = nextRng();
                }
            }
            plan.VertexShader.StateKey = nextRng();
            plan.FragmentShader.StateKey = nextRng();
            plan.Indexed = (nextRng() & 1U) != 0U;
            plan.IndicesAre16Bit = (nextRng() & 1U) != 0U;
            plan.VertexCount = static_cast<uint32_t>(nextRng());
            plan.State.VertexInput.PhysicalBaseAddress = static_cast<uint32_t>(nextRng());
            plan.State.VertexInput.IndexPhysicalAddress = static_cast<uint32_t>(nextRng());
            plan.State.VertexInput.VertexOffset = static_cast<uint32_t>(nextRng());
            for (size_t i = 0; i < plan.State.VertexInput.Loaders.size(); ++i) {
                const uint64_t mode = nextRng() % 5U;
                if (mode == 0U) continue; // all-zero loader
                auto& loader = plan.State.VertexInput.Loaders[i];
                loader.PhysicalAddress = (mode == 1U) ? 0U : static_cast<uint32_t>(nextRng());
                loader.DataOffset = (mode == 2U) ? 0U : static_cast<uint32_t>(nextRng());
                loader.ByteStride = static_cast<uint8_t>(nextRng());
                loader.ComponentCount = static_cast<uint8_t>(nextRng() % 13U);
                if (mode >= 2U) {
                    const size_t fill = (mode == 2U) ? 4U : (mode == 3U ? 8U : 12U);
                    for (size_t c = 0; c < fill; ++c) {
                        loader.Components[c] = static_cast<uint8_t>(nextRng());
                    }
                }
            }
            const size_t texCount = static_cast<size_t>(nextRng() % 4U);
            for (size_t t = 0; t < texCount; ++t) {
                Sm3dlPicaVulkanTextureBinding binding;
                binding.Slot = static_cast<uint8_t>(t);
                binding.State.PhysicalAddress = static_cast<uint32_t>(nextRng());
                binding.State.Width = static_cast<uint16_t>(nextRng());
                binding.State.Height = static_cast<uint16_t>(nextRng());
                binding.State.Format = static_cast<uint8_t>(nextRng());
                binding.State.Type = static_cast<uint8_t>(nextRng());
                plan.Textures.push_back(binding);
            }
            plan.State.Framebuffer.Width = static_cast<uint16_t>(nextRng());
            plan.State.Framebuffer.Height = static_cast<uint16_t>(nextRng());
            plan.State.Framebuffer.ColorFormat = static_cast<uint8_t>(nextRng());
            plan.State.Framebuffer.DepthFormat = static_cast<uint8_t>(nextRng());
            plan.State.Topology = static_cast<Sm3dlPicaPrimitiveTopology>(nextRng() % 4U);
            if (ComputeSm3dlPicaVisualDrawIdentity(plan) != referenceIdentity(plan)) {
                allIdentityEqual = false;
                break;
            }
        }
        Check(allIdentityEqual,
              "ComputeSm3dlPicaVisualDrawIdentity matches byte-by-byte FNV-1a across 200 randomized draws");
    }

    // B42: Periodic texture scroll unwrap for NW4C / non-CMB vertex programs
    // (World 6-1 waterfall wrap: unit scale DP4, non-unit scale ADD+MUL, half-lead
    // transition sampling, Instance-rate default bindings, and safety gates).
    {
        const auto f1 = [](uint32_t op, uint32_t dst, uint32_t src1, uint32_t src2, uint32_t swiz) -> uint32_t {
            return (op << 26U) | (dst << 21U) | (src1 << 12U) | (src2 << 7U) | swiz;
        };
        const auto swizDesc = [](uint32_t mask) -> uint32_t {
            return (mask & 0xFU) | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
        };
        constexpr uint32_t kOpAdd = 0x00U;
        constexpr uint32_t kOpDp4 = 0x02U;
        constexpr uint32_t kOpMul = 0x08U;
        constexpr uint32_t kOpEnd = 0x22U;

        // 1. Direct InterpolatePicaTextureTranslations with non-unit scales and tie/mismatch guards.
        {
            using namespace Fast::Renderer3ds;
            std::array<std::array<float, 4>, 96> a{}, b{}, out{};
            PicaTextureTranslations before{}, after{};
            before[0].UniformRow = after[0].UniformRow = 11U;
            before[0].UniformComponent = after[0].UniformComponent = 3U;
            before[0].CoordinateSet = after[0].CoordinateSet = 0U;
            before[0].InputRegister = after[0].InputRegister = 0U;
            before[0].Wrap = after[0].Wrap = PicaTextureWrap::Repeat;

            a[11][3] = 0.45F; b[11][3] = 0.05F; out[11][3] = 0.25F;
            before[0].CoordinateScale = after[0].CoordinateScale = 2.0F;
            InterpolatePicaTextureTranslations(a, b, before, after, 0.5F, out);
            Check(Near(out[11][3], 0.50F), "B42 contract: scale-2 Repeat unwraps modulo 0.5");

            a[11][3] = 1.95F; b[11][3] = 0.05F; out[11][3] = 1.00F;
            before[0].CoordinateScale = after[0].CoordinateScale = 0.5F;
            InterpolatePicaTextureTranslations(a, b, before, after, 0.5F, out);
            Check(Near(out[11][3], 2.00F), "B42 contract: scale-0.5 Repeat unwraps modulo 2.0");

            before[0].Wrap = after[0].Wrap = PicaTextureWrap::MirroredRepeat;
            a[11][3] = 0.95F; b[11][3] = 0.05F; out[11][3] = 0.50F;
            before[0].CoordinateScale = after[0].CoordinateScale = -2.0F;
            InterpolatePicaTextureTranslations(a, b, before, after, 0.5F, out);
            Check(Near(out[11][3], 1.00F), "B42 contract: scale--2 MirroredRepeat unwraps modulo 1.0");

            // Mismatched scales must be refused.
            before[0].Wrap = after[0].Wrap = PicaTextureWrap::Repeat;
            a[11][3] = 0.45F; b[11][3] = 0.05F; out[11][3] = 0.25F;
            before[0].CoordinateScale = 2.0F; after[0].CoordinateScale = 3.0F;
            InterpolatePicaTextureTranslations(a, b, before, after, 0.5F, out);
            Check(Near(out[11][3], 0.25F), "B42 contract: mismatched endpoint CoordinateScale refused");
        }

        // 2. End-to-end NW4C DP4 + pre-scaled ADD+MUL shaders via GenerateSm3dlPicaVertexShader
        //    and Sm3dlPicaPreparedVisualTransition in half-lead mode (Switch 60 fps default).
        {
            Sm3dlPicaDrawPacket packet;
            packet.VertexShader.Program[0] = f1(kOpDp4, 0U, 32U + 86U, 0U, 1U);
            packet.VertexShader.Program[1] = f1(kOpDp4, 0U, 32U + 87U, 0U, 2U);
            packet.VertexShader.Program[2] = f1(kOpDp4, 0U, 32U + 88U, 0U, 3U);
            packet.VertexShader.Program[3] = f1(kOpDp4, 0U, 32U + 89U, 0U, 4U);
            packet.VertexShader.Program[4] = f1(kOpAdd, 16U, 32U + 12U, 2U, 0U); // r0 = c12 + v2
            packet.VertexShader.Program[5] = f1(kOpMul, 2U, 32U + 13U, 16U, 0U); // o2 = c13 * r0
            packet.VertexShader.Program[6] = kOpEnd << 26U;
            packet.VertexShader.ProgramWordCount = 7U;
            packet.VertexShader.Swizzles[0] = swizDesc(0xFU);
            packet.VertexShader.Swizzles[1] = swizDesc(0x8U);
            packet.VertexShader.Swizzles[2] = swizDesc(0x4U);
            packet.VertexShader.Swizzles[3] = swizDesc(0x2U);
            packet.VertexShader.Swizzles[4] = swizDesc(0x1U);
            packet.VertexShader.SwizzleWordCount = 5U;
            packet.Registers[0x2BD] = 0x5U;        // o0 + o2
            packet.Registers[0x050] = 0x03020100U; // o0.xyzw = Position
            packet.Registers[0x051] = 0x1F1F0D0CU; // o2.xy = TexCoord0

            Sm3dlPicaDecodedDrawState decoded;
            Sm3dlPicaGeneratedVertexShader generated;
            std::string genErr;
            Check(DecodeSm3dlPicaDrawState(packet, decoded) &&
                      GenerateSm3dlPicaVertexShader(packet, decoded, generated, &genErr) &&
                      generated.TemporalProgram != nullptr &&
                      generated.TemporalProgram->SwizzleWords != nullptr,
                  "B42 end-to-end: GenerateSm3dlPicaVertexShader populates SwizzleWords and OutputSemantics");

            auto makeWaterfallPlan = [&](uint64_t subId, float scrollS, float scrollT, uint8_t wrapT) {
                Sm3dlPicaVulkanDrawPlan plan;
                plan.SubmissionId = subId;
                plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
                plan.Composition.TemporalIdentity = {7, 8, 9, 10, 11};
                plan.VertexShader.StateKey = 0xB4201001ULL;
                plan.FragmentShader.StateKey = 0xB4202001ULL;
                plan.VertexShader.TemporalProgram = generated.TemporalProgram;
                plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
                plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
                plan.State.Framebuffer.Width = 240U;
                plan.State.Framebuffer.Height = 400U;
                plan.State.Viewport.HalfWidth = 120.0F;
                plan.State.Viewport.HalfHeight = 200.0F;
                plan.State.Viewport.DepthRange = 1.0F;
                plan.State.Textures[0].Enabled = true;
                plan.State.Textures[0].Type = 0U;
                plan.State.Textures[0].WrapS = 2U; // Repeat
                plan.State.Textures[0].WrapT = wrapT;
                plan.Textures.push_back({.Slot = 0U, .State = plan.State.Textures[0]});
                // Include a realistic Instance-rate fixed default binding alongside per-vertex UV.
                Sm3dlPicaVulkanVertexBinding fixedBinding;
                fixedBinding.Binding = 2U;
                fixedBinding.ByteStride = 16U;
                fixedBinding.InputRate = Sm3dlPicaVertexInputRate::PerInstance;
                const std::array<float, 4> defVec{0.0F, 0.0F, 0.0F, 1.0F};
                fixedBinding.Bytes.resize(16U);
                std::memcpy(fixedBinding.Bytes.data(), defVec.data(), 16U);
                plan.VertexBindings.push_back(std::move(fixedBinding));
                plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 0U});
                plan.VertexAttributes.push_back({2U, 1U, Sm3dlPicaVertexFormat::Float, 2U, 0U});
                plan.VertexAttributes.push_back({3U, 2U, Sm3dlPicaVertexFormat::Float, 4U, 0U});
                plan.VertexCount = 24U;
                auto& u = plan.VertexShader.Uniforms.Floats;
                u[86] = {1.0F, 0.0F, 0.0F, 0.0F};
                u[87] = {0.0F, 1.0F, 0.0F, 0.0F};
                u[88] = {0.0F, 0.0F, 1.0F, 0.0F};
                u[89] = {0.0F, 0.0F, 0.0F, 1.0F};
                u[12] = {scrollS, scrollT, 0.0F, 0.0F};
                u[13] = {2.0F, 1.0F, 1.0F, 1.0F}; // S tiled 2x (period 0.5), T unit scale (period 1.0)
                return plan;
            };

            Sm3dlPicaVisualFrame wf0, wf1;
            wf0.Sequence = 500U;
            wf1.Sequence = 501U;
            wf0.Draws.push_back(makeWaterfallPlan(1U, 0.483F, 0.983F, 2U));
            wf1.Draws.push_back(makeWaterfallPlan(2U, 0.000F, 0.000F, 2U));

            // Half-lead mode (Switch default): step slot (alpha=0) draws midpoint 0.5!
            Fast::PicaAbCycle::gState.MenuBits.store(Fast::PicaAbCycle::kHalfLead);
            Sm3dlPicaPreparedVisualTransition transition;
            Sm3dlPicaVisualTransitionOptions options;
            options.ExactStep = true;
            transition.SetOptions(options);
            Check(transition.Prepare(wf0, wf1), "B42 half-lead: waterfall transition prepares");
            Sm3dlPicaVisualFrameViewSample halfStep;
            Check(transition.Sample(wf0, wf1, 0.0F, halfStep) && halfStep.Draws.size() == 1U &&
                      halfStep.Draws[0].VertexUniforms.has_value(),
                  "B42 half-lead: step slot samples at midpoint");
            if (halfStep.Draws.size() == 1U && halfStep.Draws[0].VertexUniforms.has_value()) {
                const auto& uMid = halfStep.Draws[0].VertexUniforms->Floats;
                Check(Near(uMid[12][0], 0.4915F) && Near(uMid[12][1], 0.9915F),
                      "B42 half-lead: scale-2 S wrap and unit T wrap stay on path instead of jumping halfway");
            }
            Fast::PicaAbCycle::gState.MenuBits.store(0U);

            // ClampToEdge T-axis must NOT unwrap even when S-axis wraps.
            Sm3dlPicaVisualFrame clamp0, clamp1;
            clamp0.Sequence = 502U;
            clamp1.Sequence = 503U;
            clamp0.Draws.push_back(makeWaterfallPlan(3U, 0.483F, 0.983F, 0U));
            clamp1.Draws.push_back(makeWaterfallPlan(4U, 0.000F, 0.000F, 0U));
            Sm3dlPicaVisualTransitionStats clampStats;
            Sm3dlPicaVisualFrameViewSample clampSample;
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(clamp0, clamp1, 0.5F, clampStats, clampSample) &&
                      clampSample.Draws.size() == 1U && clampSample.Draws[0].VertexUniforms.has_value(),
                  "B42 clamp guard: mixed Repeat-S / Clamp-T samples");
            if (clampSample.Draws.size() == 1U && clampSample.Draws[0].VertexUniforms.has_value()) {
                const auto& uClamp = clampSample.Draws[0].VertexUniforms->Floats;
                Check(Near(uClamp[12][0], 0.4915F) && Near(uClamp[12][1], 0.4915F),
                      "B42 clamp guard: Repeat S unwraps while ClampToEdge T keeps linear blend");
            }
        }
    }

    // B37 fast-path, 2-stage palette memo, polar cache, and thread-safety tests.
    {
        auto makeTrs = [](std::array<float, 3> axis, float angleDeg,
                          std::array<float, 3> scale, std::array<float, 3> trans) {
            const float len = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
            const float ux = axis[0] / len, uy = axis[1] / len, uz = axis[2] / len;
            const float rad = angleDeg * 3.14159265358979323846F / 180.0F;
            const float c = std::cos(rad), s = std::sin(rad), t = 1.0F - c;
            const float r[3][3] = {
                {t * ux * ux + c,      t * ux * uy - s * uz, t * ux * uz + s * uy},
                {t * ux * uy + s * uz, t * uy * uy + c,      t * uy * uz - s * ux},
                {t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c},
            };
            std::array<std::array<float, 4>, 3> out{};
            for (size_t row = 0; row < 3U; ++row) {
                out[row] = {r[row][0] * scale[0], r[row][1] * scale[1], r[row][2] * scale[2], trans[row]};
            }
            return out;
        };
        auto makeSheared = [&](float angleDeg, std::array<float, 3> scale, float shearDeg,
                               std::array<float, 3> trans) {
            const auto r1 = makeTrs({0.0F, 1.0F, 0.0F}, angleDeg, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F});
            const auto r2 = makeTrs({0.0F, 0.0F, 1.0F}, shearDeg, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F});
            std::array<std::array<float, 4>, 3> out{};
            for (size_t r = 0; r < 3U; ++r) {
                for (size_t c = 0; c < 3U; ++c) {
                    float v = 0.0F;
                    for (size_t k = 0; k < 3U; ++k) v += r1[r][k] * scale[k] * r2[k][c];
                    out[r][c] = v;
                }
                out[r][3] = trans[r];
            }
            return out;
        };
        auto makeSkinnedProg = [](uint32_t baseRow) {
            auto prog = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            prog->UsesWorldProjectionRows = true;
            prog->UsesAddressRegister = true;
            prog->AffineLayout.Palette.FirstUniform = static_cast<uint8_t>(baseRow);
            prog->AffineLayout.Palette.MatrixCount = 16U;
            auto encDp4 = [](uint32_t dst, uint32_t src1, uint32_t idx, uint32_t src2) {
                return (0x02U << 26U) | ((dst & 0x1FU) << 21U) | ((idx & 0x3U) << 19U) |
                       ((src1 & 0x7FU) << 12U) | ((src2 & 0x1FU) << 7U);
            };
            prog->ProgramWords = std::make_shared<const std::vector<uint32_t>>(std::vector<uint32_t>{
                encDp4(16U, 32U + baseRow, 1U, 0U),
                encDp4(17U, 32U + baseRow + 1U, 1U, 0U),
                encDp4(18U, 32U + baseRow + 2U, 1U, 0U),
                encDp4(0U, 32U + 86U, 0U, 16U),
                encDp4(0U, 32U + 87U, 0U, 16U),
                encDp4(0U, 32U + 88U, 0U, 16U),
                encDp4(0U, 32U + 89U, 0U, 16U),
                0x21U << 26U,
            });
            return prog;
        };
        auto makeBasePlan = [&](const std::shared_ptr<Sm3dlPicaTemporalVertexProgram>& prog,
                                uint64_t subId, uint64_t key) {
            Sm3dlPicaVulkanDrawPlan plan;
            plan.SubmissionId = subId;
            plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
            plan.VertexShader.StateKey = key;
            plan.FragmentShader.StateKey = key + 10000U;
            plan.VertexShader.TemporalProgram = prog;
            plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            plan.State.Framebuffer.Width = 240U;
            plan.State.Framebuffer.Height = 400U;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = 200.0F;
            plan.State.Viewport.DepthRange = 1.0F;
            plan.State.VertexInput.AttributeCount = 8U;
            plan.VertexCount = 60U + static_cast<uint32_t>(key & 0x3FU);
            auto& u = plan.VertexShader.Uniforms.Floats;
            u[86] = {1.0F, 0.0F, 0.0F, 0.0F};
            u[87] = {0.0F, 1.0F, 0.0F, 0.0F};
            u[88] = {0.0F, 0.0F, 1.0F, 0.0F};
            u[89] = {0.0F, 0.0F, 0.0F, 1.0F};
            u[90] = {1.0F, 0.0F, 0.0F, 0.0F};
            u[91] = {0.0F, 1.0F, 0.0F, 0.0F};
            u[92] = {0.0F, 0.0F, 1.0F, 0.0F};
            return plan;
        };
        auto writeBone = [](Sm3dlPicaVulkanDrawPlan& plan, size_t row,
                            const std::array<std::array<float, 4>, 3>& mat) {
            plan.VertexShader.Uniforms.Floats[row] = mat[0];
            plan.VertexShader.Uniforms.Floats[row + 1U] = mat[1];
            plan.VertexShader.Uniforms.Floats[row + 2U] = mat[2];
        };

        const auto prog = makeSkinnedProg(25U);
        SetSm3dlPicaVisualRigidMatrixBlendOverride(1);

        // 1. Shared submeshes (cold -> admission -> memo replay) + distinct trailing c80 uniform.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 700U;
            f1.Sequence = 701U;
            for (size_t d = 0; d < 8U; ++d) {
                auto p0 = makeBasePlan(prog, 1U + d, 0xB37000ULL + d);
                auto p1 = makeBasePlan(prog, 101U + d, 0xB37000ULL + d);
                for (size_t m = 0; m < 8U; ++m) {
                    writeBone(p0, 25U + 3U * m, makeTrs({0.0F, 1.0F, 0.0F}, 10.0F + 5.0F * static_cast<float>(m),
                                                        {1.0F, 1.0F, 1.0F}, {static_cast<float>(m), 1.0F, -2.0F}));
                    writeBone(p1, 25U + 3U * m, makeTrs({0.0F, 1.0F, 0.0F}, 160.0F + 5.0F * static_cast<float>(m),
                                                        {1.0F, 1.0F, 1.0F}, {static_cast<float>(m) + 0.5F, 1.0F, -2.0F}));
                }
                p0.VertexShader.Uniforms.Floats[80] = {static_cast<float>(d), 0.0F, 0.0F, 1.0F};
                p1.VertexShader.Uniforms.Floats[80] = {static_cast<float>(d) + 2.0F, 0.0F, 0.0F, 1.0F};
                f0.Draws.push_back(std::move(p0));
                f1.Draws.push_back(std::move(p1));
            }
            Sm3dlPicaVisualTransitionStats st;
            Sm3dlPicaVisualFrameViewSample sample;
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, st, sample) &&
                      sample.Draws.size() == 8U,
                  "B37 memo: 8 shared submeshes sample");
            bool allBonesExact = true;
            bool allC80Distinct = true;
            const auto& ref = sample.Draws[0].VertexUniforms->Floats;
            for (size_t d = 1U; d < 8U; ++d) {
                const auto& cur = sample.Draws[d].VertexUniforms->Floats;
                if (std::memcmp(&ref[25], &cur[25], 24U * 16U) != 0) allBonesExact = false;
                if (!Near(cur[80][0], static_cast<float>(d) + 1.0F)) allC80Distinct = false;
            }
            Check(allBonesExact, "B37 memo: cold, admitted, and replayed submeshes match bit-for-bit on all bones");
            Check(allC80Distinct, "B37 memo: distinct per-submesh trailing c80 uniforms preserved");
        }

        // 2. Root-tag collision (identical root bone c25..c27, different child bone c28..c30) + alpha distinction.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 710U;
            f1.Sequence = 711U;
            // Draws 0..2 share palette A (trains and hits memo); draw 3 has same root but rotated child B.
            for (size_t d = 0; d < 4U; ++d) {
                auto p0 = makeBasePlan(prog, 1U + d, 0xB37100ULL + d);
                auto p1 = makeBasePlan(prog, 101U + d, 0xB37100ULL + d);
                writeBone(p0, 25U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
                writeBone(p1, 25U, makeTrs({0.0F, 1.0F, 0.0F}, 120.0F, {1.0F, 1.0F, 1.0F}, {1.0F, 0.0F, 0.0F}));
                const float childAng = (d == 3U) ? 75.0F : 15.0F;
                writeBone(p0, 28U, makeTrs({0.0F, 0.0F, 1.0F}, childAng, {1.0F, 1.0F, 1.0F}, {2.0F, 0.0F, 0.0F}));
                writeBone(p1, 28U, makeTrs({0.0F, 0.0F, 1.0F}, childAng + 30.0F, {1.0F, 1.0F, 1.0F}, {2.0F, 1.0F, 0.0F}));
                f0.Draws.push_back(std::move(p0));
                f1.Draws.push_back(std::move(p1));
            }
            Sm3dlPicaPreparedVisualTransition tr;
            Sm3dlPicaVisualTransitionOptions opts;
            opts.ExactStep = true;
            tr.SetOptions(opts);
            Check(tr.Prepare(f0, f1), "B37 memo collision: transition prepares");
            Sm3dlPicaVisualFrameViewSample sHalf, sQuarter;
            Check(tr.Sample(f0, f1, 0.5F, sHalf) && tr.Sample(f0, f1, 0.25F, sQuarter),
                  "B37 memo collision: samples at alpha=0.5 and 0.25");
            const bool sameChild02 =
                std::memcmp(&sHalf.Draws[0].VertexUniforms->Floats[28],
                            &sHalf.Draws[2].VertexUniforms->Floats[28], 48U) == 0;
            const bool diffChild3 =
                std::memcmp(&sHalf.Draws[0].VertexUniforms->Floats[28],
                            &sHalf.Draws[3].VertexUniforms->Floats[28], 48U) != 0;
            const bool diffAlpha =
                std::memcmp(&sHalf.Draws[2].VertexUniforms->Floats[25],
                            &sQuarter.Draws[2].VertexUniforms->Floats[25], 48U) != 0;
            Check(sameChild02 && diffChild3,
                  "B37 memo collision: identical root with distinct child bone does not replay stale entry");
            Check(diffAlpha, "B37 memo: distinct alpha values do not collide");
        }

        // 3. Camera-view guard in PaletteMemo when RootPlaceJumps exceeds 120 units in world space.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 720U;
            f1.Sequence = 721U;
            for (size_t d = 0; d < 4U; ++d) {
                auto p0 = makeBasePlan(prog, 1U + d, 0xB37200ULL + d);
                auto p1 = makeBasePlan(prog, 101U + d, 0xB37200ULL + d);
                // World root jumps 260 units (> 120); draws 0..2 also shift camera by 260 (view move = 0 -> root-rel on),
                // draw 3 keeps camera fixed (view move = 260 -> root-rel rejected -> falls back to per-bone).
                writeBone(p0, 25U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
                writeBone(p1, 25U, makeTrs({0.0F, 1.0F, 0.0F}, 150.0F, {1.0F, 1.0F, 1.0F}, {260.0F, 0.0F, 0.0F}));
                writeBone(p0, 28U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {4.0F, 0.0F, 0.0F}));
                writeBone(p1, 28U, makeTrs({0.0F, 1.0F, 0.0F}, 150.0F, {1.0F, 1.0F, 1.0F},
                                           {260.0F + 4.0F * std::cos(150.0F * 3.14159265F / 180.0F),
                                            0.0F, -4.0F * std::sin(150.0F * 3.14159265F / 180.0F)}));
                if (d < 3U) {
                    p1.VertexShader.Uniforms.Floats[90][3] = 260.0F;
                }
                f0.Draws.push_back(std::move(p0));
                f1.Draws.push_back(std::move(p1));
            }
            Sm3dlPicaVisualTransitionStats st;
            Sm3dlPicaVisualFrameViewSample sample;
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, st, sample) &&
                      sample.Draws.size() == 4U,
                  "B37 memo camera guard: samples");
            // Draws 0..2 use root-relative (arc arm length ~4); draw 3 rejects root-relative (chord length ~1.035).
            const auto armLen = [&](size_t idx) {
                const auto& u = sample.Draws[idx].VertexUniforms->Floats;
                const float dx = u[28][3] - u[25][3];
                const float dy = u[29][3] - u[26][3];
                const float dz = u[30][3] - u[27][3];
                return std::sqrt(dx * dx + dy * dy + dz * dz);
            };
            Check(std::fabs(armLen(2U) - 4.0F) < 0.05F && armLen(3U) < 2.0F,
                  "B37 memo camera guard: changing camera view invalidates memo entry when RootPlaceJumps read camera");
        }

        // 4. Pure-translation rigid & polar fast paths, row-scaled/loose fallback, and unchanged validity edge cases.
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 730U;
            f1.Sequence = 731U;
            auto p0 = makeBasePlan(prog, 1U, 0xB37300ULL);
            auto p1 = makeBasePlan(prog, 101U, 0xB37300ULL);
            // Slot 0 (c25): pure-translating rigid bone (same 3x3, different translation).
            writeBone(p0, 25U, makeTrs({0.0F, 1.0F, 0.0F}, 35.0F, {1.0F, 1.0F, 1.0F}, {1.0F, 2.0F, 3.0F}));
            writeBone(p1, 25U, makeTrs({0.0F, 1.0F, 0.0F}, 35.0F, {1.0F, 1.0F, 1.0F}, {5.0F, 6.0F, 7.0F}));
            // Slot 1 (c28): pure-translating sheared/polar bone (same 3x3).
            writeBone(p0, 28U, makeSheared(20.0F, {1.25F, 0.75F, 1.1F}, 28.0F, {0.0F, 1.0F, 0.0F}));
            writeBone(p1, 28U, makeSheared(20.0F, {1.25F, 0.75F, 1.1F}, 28.0F, {2.0F, 3.0F, 4.0F}));
            // Slot 2 (c31): unchanged well-conditioned sheared bone (IsValidTransform3x4 fast-path).
            const auto shFixed = makeSheared(45.0F, {1.3F, 0.7F, 1.0F}, 32.0F, {0.0F, 0.0F, 0.0F});
            writeBone(p0, 31U, shFixed);
            writeBone(p1, 31U, shFixed);
            // Slot 3 (c34): unchanged near-singular sliver (|det|/rms^3 ~ 4e-4, falls through to polar cache).
            const std::array<std::array<float, 4>, 3> sliver = {{
                {1.0F, 0.0F, 0.0F, 0.0F},
                {0.0F, 1.0F, 0.0F, 0.0F},
                {0.0F, 0.0F, 4.0e-4F, 0.0F},
            }};
            writeBone(p0, 34U, sliver);
            writeBone(p1, 34U, sliver);
            // Slot 4 (c37): row-scaled rigid bone (exercises non-escaping InterpolateRigidTransform3x4Fallback).
            const auto rA = makeTrs({0.0F, 0.0F, 1.0F}, 10.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F});
            const auto rB = makeTrs({0.0F, 0.0F, 1.0F}, 150.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F});
            std::array<std::array<float, 4>, 3> rowA{}, rowB{};
            const float rScale[3] = {2.0F, 0.8F, 1.0F};
            for (size_t r = 0; r < 3U; ++r) {
                for (size_t c = 0; c < 3U; ++c) {
                    rowA[r][c] = rScale[r] * rA[r][c];
                    rowB[r][c] = rScale[r] * rB[r][c];
                }
            }
            writeBone(p0, 37U, rowA);
            writeBone(p1, 37U, rowB);
            f0.Draws.push_back(std::move(p0));
            f1.Draws.push_back(std::move(p1));

            Sm3dlPicaVisualTransitionStats st;
            Sm3dlPicaVisualFrameViewSample sample;
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, st, sample) &&
                      sample.Draws.size() == 1U && sample.Draws[0].VertexUniforms.has_value(),
                  "B37 edge cases: pure-translation rigid/polar + sliver + row-scaled palette samples");
            const auto& u = sample.Draws[0].VertexUniforms->Floats;
            Check(Near(u[25][3], 3.0F) && Near(u[26][3], 4.0F) && Near(u[27][3], 5.0F),
                  "B37 edge cases: pure-translation rigid midpoint translation exact");
            Check(Near(u[28][3], 1.0F) && Near(u[29][3], 2.0F) && Near(u[30][3], 2.0F),
                  "B37 edge cases: pure-translation polar midpoint translation exact");
            const float row0Len = std::sqrt(u[37][0] * u[37][0] + u[37][1] * u[37][1] + u[37][2] * u[37][2]);
            Check(std::fabs(row0Len - 2.0F) < 0.02F,
                  "B37 edge cases: row-scaled rigid fallback preserves row length through 140-deg turn");
        }

        // 5. Multi-threaded concurrency test (thread-local Polar3x3Cache, PaletteMemo, InvertPlaceViewCached).
        {
            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 740U;
            f1.Sequence = 741U;
            for (size_t d = 0; d < 12U; ++d) {
                const size_t group = d / 3U;
                auto p0 = makeBasePlan(prog, 1U + d, 0xB37400ULL + d);
                auto p1 = makeBasePlan(prog, 101U + d, 0xB37400ULL + d);
                const float gOff = static_cast<float>(group) * 11.0F;
                for (size_t m = 0; m < 4U; ++m) {
                    writeBone(p0, 25U + 3U * m, makeTrs({0.0F, 1.0F, 0.0F}, gOff + 5.0F * static_cast<float>(m),
                                                        {1.0F, 1.0F, 1.0F}, {static_cast<float>(m), 0.0F, 0.0F}));
                    writeBone(p1, 25U + 3U * m, makeTrs({0.0F, 1.0F, 0.0F}, gOff + 140.0F + 5.0F * static_cast<float>(m),
                                                        {1.0F, 1.0F, 1.0F}, {static_cast<float>(m) + 0.5F, 0.0F, 0.0F}));
                }
                for (size_t m = 4U; m < 6U; ++m) {
                    writeBone(p0, 25U + 3U * m, makeSheared(gOff + 7.0F * static_cast<float>(m),
                                                            {1.2F, 0.7F, 1.1F}, 25.0F, {static_cast<float>(m), 1.0F, 0.0F}));
                    writeBone(p1, 25U + 3U * m, makeSheared(gOff + 15.0F + 7.0F * static_cast<float>(m),
                                                            {1.2F, 0.7F, 1.1F}, 25.0F, {static_cast<float>(m) + 0.2F, 1.0F, 0.0F}));
                }
                f0.Draws.push_back(std::move(p0));
                f1.Draws.push_back(std::move(p1));
            }
            Sm3dlPicaPreparedVisualTransition tr;
            Sm3dlPicaVisualTransitionOptions opts;
            opts.ExactStep = true;
            tr.SetOptions(opts);
            Check(tr.Prepare(f0, f1), "B37 concurrency: transition prepares");
            Sm3dlPicaVisualFrameViewSample refSample;
            Check(tr.Sample(f0, f1, 0.5F, refSample) && refSample.Draws.size() == 12U,
                  "B37 concurrency: reference sample succeeds");

            std::atomic<bool> allThreadsExact{true};
            std::vector<std::thread> workers;
            for (int t = 0; t < 4; ++t) {
                workers.emplace_back([&]() {
                    Sm3dlPicaVisualFrameViewSample local;
                    for (int iter = 0; iter < 40; ++iter) {
                        if (!tr.Sample(f0, f1, 0.5F, local) || local.Draws.size() != refSample.Draws.size()) {
                            allThreadsExact.store(false, std::memory_order_relaxed);
                            return;
                        }
                        for (size_t i = 0; i < local.Draws.size(); ++i) {
                            if (!local.Draws[i].VertexUniforms.has_value() ||
                                std::memcmp(local.Draws[i].VertexUniforms->Floats.data(),
                                            refSample.Draws[i].VertexUniforms->Floats.data(),
                                            86U * 16U) != 0) {
                                allThreadsExact.store(false, std::memory_order_relaxed);
                                return;
                            }
                        }
                    }
                });
            }
            for (auto& w : workers) w.join();
            Check(allThreadsExact.load(),
                  "B37 concurrency: 4 concurrent threads produce bit-identical results across all draws");
        }

        // 6. Vertex-referenced skeleton slot filtering: stale trailing bones from
        //    an earlier draw (e.g. stacked Paragoombas) must not poison consensus
        //    root selection or force a valid draw's referenced bones back to linear lerp.
        {
            auto skelProg = makeSkinnedProg(25U);
            skelProg->Hooks.Skeleton.Operation = Fast::Renderer3ds::PicaVertexSkeletonOperation::MatrixPalette3x4;
            skelProg->Hooks.Skeleton.EnableBooleanUniform = 0U;
            skelProg->Hooks.Skeleton.MultipleInfluenceBooleanUniform = 1U;
            skelProg->Hooks.Skeleton.PaletteFirstUniform = 25U;
            skelProg->Hooks.Skeleton.RowsPerMatrix = 3U;
            skelProg->Hooks.Skeleton.BoneIndexInputRegister = 4U;
            skelProg->Hooks.Skeleton.BoneWeightInputRegister = 5U;
            skelProg->Hooks.Skeleton.MaximumInfluences = 2U;
            skelProg->Hooks.Surface.BoneIndexScale = {93U, 0U};

            auto addBoneAttr = [](Sm3dlPicaVulkanDrawPlan& plan) {
                plan.VertexShader.Uniforms.BooleanMask = 1U; // skinned, single-influence
                plan.VertexShader.Uniforms.Floats[93][0] = 3.0F; // slot * 3 rows
                plan.VertexCount = 4U;
                Sm3dlPicaVulkanVertexBinding vb;
                vb.Binding = 0U;
                vb.ByteStride = 4U;
                vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
                // Only slots 0 and 1 are referenced by the mesh's vertices.
                vb.SharedBytes = std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{
                    0U, 0U, 0U, 0U,
                    0U, 0U, 0U, 0U,
                    1U, 0U, 0U, 0U,
                    1U, 0U, 0U, 0U,
                });
                plan.VertexBindings.push_back(std::move(vb));
                plan.VertexAttributes.push_back({4U, 0U, Sm3dlPicaVertexFormat::UnsignedByte, 4U, 0U});
            };

            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 750U;
            f1.Sequence = 751U;
            auto p0 = makeBasePlan(skelProg, 1U, 0xB37500ULL);
            auto p1 = makeBasePlan(skelProg, 101U, 0xB37500ULL);
            addBoneAttr(p0);
            addBoneAttr(p1);
            // Active bones 0 and 1 rotate cleanly by 150 deg around Y (arc length = 4.0).
            writeBone(p0, 25U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
            writeBone(p1, 25U, makeTrs({0.0F, 1.0F, 0.0F}, 150.0F, {1.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F}));
            writeBone(p0, 28U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {4.0F, 0.0F, 0.0F}));
            writeBone(p1, 28U, makeTrs({0.0F, 1.0F, 0.0F}, 150.0F, {1.0F, 1.0F, 1.0F},
                                       {4.0F * std::cos(150.0F * 3.14159265F / 180.0F),
                                        0.0F, -4.0F * std::sin(150.0F * 3.14159265F / 180.0F)}));
            // Stale unreferenced slot 2 (c31..c33) is a singular/reflected junk transform
            // that would have caused paletteFailed=true and forced slots 0..1 to linear lerp!
            writeBone(p0, 31U, {{{1.0F, 0.0F, 0.0F, 0.0F},
                                 {0.0F, 1.0F, 0.0F, 0.0F},
                                 {0.0F, 0.0F, 1.0F, 0.0F}}});
            writeBone(p1, 31U, {{{0.0F, 0.0F, 0.0F, 500.0F},
                                 {0.0F, 0.0F, 0.0F, 500.0F},
                                 {0.0F, 0.0F, 0.0F, 500.0F}}});
            f0.Draws.push_back(std::move(p0));
            f1.Draws.push_back(std::move(p1));

            Sm3dlPicaVisualTransitionStats st;
            Sm3dlPicaVisualFrameViewSample sample;
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, st, sample) &&
                      sample.Draws.size() == 1U && sample.Draws[0].VertexUniforms.has_value(),
                  "Skeleton slot filter: draw with stale trailing junk bone samples");
            const auto& u = sample.Draws[0].VertexUniforms->Floats;
            const float dx = u[28][3] - u[25][3];
            const float dy = u[29][3] - u[26][3];
            const float dz = u[30][3] - u[27][3];
            const float armLen = std::sqrt(dx * dx + dy * dy + dz * dz);
            // SLERP + root-relative keeps arm length ~4.0; linear fallback would collapse it to ~1.035!
            Check(std::fabs(armLen - 4.0F) < 0.05F,
                  "Skeleton slot filter: stale unreferenced trailing bone must not poison active bone rigid blend");
        }

        // 7. Large skinned boss mesh (512 vertices): strided Nw4cSkinnedVertexAnchor
        //    + per-plan SkinnedAnchorCache preserves accurate world anchor pairing
        //    and resets cleanly on copy/move/ReleasePayloads.
        {
            auto bossProg = makeSkinnedProg(25U);
            bossProg->Hooks.Transform.PositionInputRegister = 0U;
            bossProg->Hooks.Skeleton.Operation = Fast::Renderer3ds::PicaVertexSkeletonOperation::MatrixPalette3x4;
            bossProg->Hooks.Skeleton.EnableBooleanUniform = 0U;
            bossProg->Hooks.Skeleton.MultipleInfluenceBooleanUniform = 1U;
            bossProg->Hooks.Skeleton.PaletteFirstUniform = 25U;
            bossProg->Hooks.Skeleton.RowsPerMatrix = 3U;
            bossProg->Hooks.Skeleton.BoneIndexInputRegister = 4U;
            bossProg->Hooks.Skeleton.BoneWeightInputRegister = 5U;
            bossProg->Hooks.Skeleton.MaximumInfluences = 1U;
            bossProg->Hooks.Surface.BoneIndexScale = {93U, 0U};

            constexpr uint32_t kBossVerts = 512U;
            auto makeBossPlan = [&](uint64_t subId, float tx) {
                auto plan = makeBasePlan(bossProg, subId, 0xB37900ULL);
                plan.VertexShader.Uniforms.BooleanMask = 1U;
                plan.VertexShader.Uniforms.Floats[93][0] = 3.0F;
                plan.VertexCount = kBossVerts;
                auto bytes = std::make_shared<std::vector<uint8_t>>(kBossVerts * 16U, 0U);
                for (uint32_t v = 0U; v < kBossVerts; ++v) {
                    const float px = 10.0F;
                    const float py = 2.0F;
                    const float pz = -4.0F;
                    std::memcpy(bytes->data() + v * 16U + 0U, &px, sizeof(float));
                    std::memcpy(bytes->data() + v * 16U + 4U, &py, sizeof(float));
                    std::memcpy(bytes->data() + v * 16U + 8U, &pz, sizeof(float));
                    (*bytes)[v * 16U + 12U] = 0U;
                }
                Sm3dlPicaVulkanVertexBinding vb;
                vb.Binding = 0U;
                vb.ByteStride = 16U;
                vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
                vb.SharedByteOffset = 0U;
                vb.SharedByteSize = static_cast<uint32_t>(bytes->size());
                vb.SharedBytes = std::move(bytes);
                plan.VertexBindings.push_back(std::move(vb));
                plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 0U});
                plan.VertexAttributes.push_back({4U, 0U, Sm3dlPicaVertexFormat::UnsignedByte, 4U, 12U});
                writeBone(plan, 25U, makeTrs({0.0F, 1.0F, 0.0F}, 0.0F, {1.0F, 1.0F, 1.0F}, {tx, 0.0F, 0.0F}));
                return plan;
            };

            Sm3dlPicaVisualFrame f0, f1;
            f0.Sequence = 760U;
            f1.Sequence = 761U;
            f0.Draws.push_back(makeBossPlan(1U, 0.0F));
            f1.Draws.push_back(makeBossPlan(101U, 6.0F));
            // Copy-construction must reset SkinnedAnchorCache rather than leaking cached entries.
            f0.Draws[0].SkinnedAnchorCache.Computed = true;
            f0.Draws[0].SkinnedAnchorCache.HasValue = true;
            f0.Draws[0].SkinnedAnchorCache.Anchor = {999.0F, 999.0F, 999.0F};
            const Sm3dlPicaVulkanDrawPlan copied = f0.Draws[0];
            Check(!copied.SkinnedAnchorCache.Computed,
                  "SkinnedAnchorCache must reset on copy construction");
            f0.Draws[0].SkinnedAnchorCache.Reset();

            Sm3dlPicaVisualTransitionStats st;
            Sm3dlPicaVisualFrameViewSample sample;
            Check(AnalyzeAndSampleSm3dlPicaVisualFrameView(f0, f1, 0.5F, st, sample) &&
                      sample.Draws.size() == 1U && sample.Draws[0].VertexUniforms.has_value(),
                  "Strided large skinned boss mesh must pair and interpolate cleanly");
            const float midTx = sample.Draws[0].VertexUniforms->Floats[25][3];
            Check(std::fabs(midTx - 3.0F) < 0.05F,
                  "Strided large skinned boss mesh must interpolate translation accurately to midpoint");
            f0.Draws[0].ReleasePayloads();
            Check(!f0.Draws[0].SkinnedAnchorCache.Computed,
                  "SkinnedAnchorCache must reset on ReleasePayloads()");
        }

        SetSm3dlPicaVisualRigidMatrixBlendOverride(-1);
    }

    // B48 (Task 3 & Task 5): Unpaired camera-row carry (config/interp_carry_rows, off by default)
    // and particle per-particle matrix carry without camera rows (config/interp_carry_particles,
    // off by default).
    {
        const auto f1Addr = [](uint32_t op, uint32_t dst, uint32_t addrReg, uint32_t src1, uint32_t src2,
                               uint32_t swiz) -> uint32_t {
            return (op << 26U) | (dst << 21U) | ((addrReg & 3U) << 19U) | (src1 << 12U) | (src2 << 7U) | swiz;
        };
        const auto swizDesc = [](uint32_t mask) -> uint32_t {
            return (mask & 0xFU) | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U);
        };
        constexpr uint32_t kOpDp4 = 0x02U;
        constexpr uint32_t kOpMova = 0x12U;
        constexpr uint32_t kOpMov = 0x13U;
        constexpr uint32_t kOpEnd = 0x22U;

        using Rows3 = std::array<std::array<float, 4>, 3>;
        const auto mulAffine = [](const Rows3& a, const Rows3& b) -> Rows3 {
            Rows3 out{};
            for (size_t r = 0; r < 3U; ++r) {
                for (size_t c = 0; c < 4U; ++c) {
                    double v = (c == 3U) ? static_cast<double>(a[r][3]) : 0.0;
                    for (size_t k = 0; k < 3U; ++k) {
                        v += static_cast<double>(a[r][k]) * static_cast<double>(b[k][c]);
                    }
                    out[r][c] = static_cast<float>(v);
                }
            }
            return out;
        };
        const auto rowsNear = [](const Rows3& a, const Rows3& b, float tol = 1.0e-3F) -> bool {
            for (size_t r = 0; r < 3U; ++r)
                for (size_t c = 0; c < 4U; ++c)
                    if (std::abs(a[r][c] - b[r][c]) > tol) return false;
            return true;
        };
        const auto readRows3 = [](const std::array<std::array<float, 4>, 96>& f, size_t base) -> Rows3 {
            return {f[base], f[base + 1U], f[base + 2U]};
        };
        const auto writeRows3 = [](std::array<std::array<float, 4>, 96>& f, size_t base, const Rows3& rows) {
            for (size_t r = 0; r < 3U; ++r) f[base + r] = rows[r];
        };

        // Pure yaw + translation camera motion so Forward = V_prev * inv(V_cur) is exact and clear.
        const auto makeYawView = [](float yawDeg, float tx, float ty, float tz) -> Rows3 {
            const float rad = yawDeg * 3.14159265358979323846F / 180.0F;
            const float c = std::cos(rad);
            const float s = std::sin(rad);
            return {{{c, 0.0F, -s, tx}, {0.0F, 1.0F, 0.0F, ty}, {s, 0.0F, c, tz}}};
        };
        const Rows3 viewPrev = makeYawView(0.0F, 1.0F, -2.0F, -5.0F);
        const Rows3 viewCur = makeYawView(12.0F, 3.0F, -2.0F, -4.0F);
        // Forward * viewCur == viewPrev, Backward * viewPrev == viewCur.
        const auto invertRigid = [](const Rows3& m) -> Rows3 {
            Rows3 inv{};
            for (size_t r = 0; r < 3U; ++r)
                for (size_t c = 0; c < 3U; ++c) inv[r][c] = m[c][r];
            for (size_t r = 0; r < 3U; ++r) {
                inv[r][3] = -(inv[r][0] * m[0][3] + inv[r][1] * m[1][3] + inv[r][2] * m[2][3]);
            }
            return inv;
        };
        const auto midCameraView = [&](const Rows3& a, const Rows3& b, float midYawDeg) -> Rows3 {
            const Rows3 invA = invertRigid(a);
            const Rows3 invB = invertRigid(b);
            const double cx = 0.5 * (double(invA[0][3]) + double(invB[0][3]));
            const double cy = 0.5 * (double(invA[1][3]) + double(invB[1][3]));
            const double cz = 0.5 * (double(invA[2][3]) + double(invB[2][3]));
            Rows3 m = makeYawView(midYawDeg, 0.0F, 0.0F, 0.0F);
            for (size_t r = 0; r < 3U; ++r) {
                m[r][3] = static_cast<float>(-(double(m[r][0]) * cx + double(m[r][1]) * cy + double(m[r][2]) * cz));
            }
            return m;
        };
        const Rows3 deltaForward = mulAffine(viewPrev, invertRigid(viewCur));
        const Rows3 deltaBackward = mulAffine(viewCur, invertRigid(viewPrev));

        // 3 static paired world donors so BuildVisualUnmatchedCarry votes the exact camera motion.
        auto donorProgram = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        donorProgram->UsesWorldProjectionRows = true;
        donorProgram->Hooks.Transform.Operation = Fast::Renderer3ds::PicaVertexTransformOperation::ModelViewProjection3x4;
        donorProgram->Hooks.Transform.ProjectionFirstUniform = 0x56U;
        donorProgram->Hooks.Transform.ProjectionRowCount = 4U;
        donorProgram->Hooks.Transform.ViewFirstUniform = 0x5AU;
        donorProgram->Hooks.Transform.ViewRowCount = 3U;
        donorProgram->Hooks.Transform.ModelFirstUniform = 0x10U;
        donorProgram->Hooks.Transform.ModelRowCount = 3U;
        donorProgram->Hooks.Transform.PositionInputRegister = 0U;
        donorProgram->Hooks.Transform.NormalInputRegister = 1U;

        const auto makeDonor = [&](uint64_t subId, uint32_t pieceIdx, const Rows3& viewRows) {
            Sm3dlPicaVulkanDrawPlan plan;
            plan.SubmissionId = subId;
            plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
            plan.Composition.TemporalIdentity = {100U + pieceIdx, 0x1000U + pieceIdx, 0x2000U, 1U, 1U};
            plan.VertexShader.StateKey = 0xB48D0001ULL;
            plan.FragmentShader.StateKey = 0xB48D0002ULL;
            plan.VertexShader.TemporalProgram = donorProgram;
            plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            plan.State.Framebuffer.Width = 240U;
            plan.State.Framebuffer.Height = 400U;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = 200.0F;
            plan.State.Viewport.DepthRange = 1.0F;
            plan.VertexCount = 30U + pieceIdx;
            auto& f = plan.VertexShader.Uniforms.Floats;
            f[0x56] = {0.0F, 2.4142136F, 0.0F, 0.0F};
            f[0x57] = {-1.4485281F, 0.0F, 0.0F, 0.0F};
            f[0x58] = {0.0F, 0.0F, -1.0F, -2.0F};
            f[0x59] = {0.0F, 0.0F, -1.0F, 0.0F};
            writeRows3(f, 0x5AU, viewRows);
            const Rows3 model{{{1.0F, 0.0F, 0.0F, 4.0F * static_cast<float>(pieceIdx)},
                               {0.0F, 1.0F, 0.0F, 0.0F},
                               {0.0F, 0.0F, 1.0F, -10.0F}}};
            writeRows3(f, 0x10U, model);
            return plan;
        };

        const auto makeBaseFrames = [&](Sm3dlPicaVisualFrame& prev, Sm3dlPicaVisualFrame& cur) {
            prev = {};
            cur = {};
            prev.Sequence = 801U;
            cur.Sequence = 802U;
            prev.TopTransfer.InputPhysicalAddress = kTopColor;
            prev.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
            cur.TopTransfer.InputPhysicalAddress = kTopColor;
            cur.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
            for (uint32_t i = 0; i < 3U; ++i) {
                prev.Draws.push_back(makeDonor(10U + i, i, viewPrev));
                cur.Draws.push_back(makeDonor(20U + i, i, viewCur));
            }
        };

        // --- Task 3: config/interp_carry_rows (off by default) ---
        {
            // Program with NO Hooks.Transform layout that directly reads c86-c92 (0x56-0x5C).
            auto camRowWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                f1Addr(kOpDp4, 16U, 0U, 32U + 0x5AU, 0U, 1U),
                f1Addr(kOpDp4, 16U, 0U, 32U + 0x5BU, 0U, 2U),
                f1Addr(kOpDp4, 16U, 0U, 32U + 0x5CU, 0U, 3U),
                f1Addr(kOpDp4, 0U, 0U, 32U + 0x56U, 16U, 1U),
                f1Addr(kOpDp4, 0U, 0U, 32U + 0x57U, 16U, 2U),
                f1Addr(kOpDp4, 0U, 0U, 32U + 0x58U, 16U, 3U),
                f1Addr(kOpDp4, 0U, 0U, 32U + 0x59U, 16U, 4U),
                kOpEnd << 26U,
            });
            auto camSwiz = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                swizDesc(0xFU), swizDesc(0x8U), swizDesc(0x4U), swizDesc(0x2U), swizDesc(0x1U),
            });
            auto camRowProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            camRowProg->UsesWorldProjectionRows = true;
            camRowProg->ProgramWords = camRowWords;
            camRowProg->SwizzleWords = camSwiz;

            // Program with NO transform layout that does NOT read c86-c92.
            auto noCamWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                f1Addr(kOpDp4, 0U, 0U, 32U + 0U, 0U, 1U),
                f1Addr(kOpDp4, 0U, 0U, 32U + 1U, 0U, 2U),
                f1Addr(kOpDp4, 0U, 0U, 32U + 2U, 0U, 3U),
                f1Addr(kOpDp4, 0U, 0U, 32U + 3U, 0U, 4U),
                kOpEnd << 26U,
            });
            auto noCamProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            noCamProg->UsesWorldProjectionRows = false;
            noCamProg->ProgramWords = noCamWords;
            noCamProg->SwizzleWords = camSwiz;

            const auto makeUnpaired = [&](uint64_t subId, uint64_t vkey,
                                          std::shared_ptr<const Sm3dlPicaTemporalVertexProgram> prog,
                                          const Rows3& viewRows) {
                Sm3dlPicaVulkanDrawPlan plan;
                plan.SubmissionId = subId;
                plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::TransparentWorld;
                plan.VertexShader.StateKey = vkey;
                plan.FragmentShader.StateKey = 0xB48F0001ULL;
                plan.VertexShader.TemporalProgram = std::move(prog);
                plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
                plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
                plan.State.Framebuffer.Width = 240U;
                plan.State.Framebuffer.Height = 400U;
                plan.State.Viewport.HalfWidth = 120.0F;
                plan.State.Viewport.HalfHeight = 200.0F;
                plan.State.Viewport.DepthRange = 1.0F;
                plan.VertexCount = 12U;
                auto& f = plan.VertexShader.Uniforms.Floats;
                f[0x56] = {0.0F, 2.4142136F, 0.0F, 0.0F};
                f[0x57] = {-1.4485281F, 0.0F, 0.0F, 0.0F};
                f[0x58] = {0.0F, 0.0F, -1.0F, -2.0F};
                f[0x59] = {0.0F, 0.0F, -1.0F, 0.0F};
                writeRows3(f, 0x5AU, viewRows);
                return plan;
            };

            Sm3dlPicaVisualFrame prev, cur;
            makeBaseFrames(prev, cur);
            cur.Draws.push_back(makeUnpaired(100U, 0xB48C0001ULL, camRowProg, viewCur));
            cur.Draws.push_back(makeUnpaired(101U, 0xB48C0002ULL, noCamProg, viewCur));
            prev.Draws.push_back(makeUnpaired(102U, 0xB48C0003ULL, camRowProg, viewPrev));

            const Sm3dlPicaVisualTransitionOptions opts{.ExactStep = true, .CarryUnmatched = true};

            // Switch OFF: nothing carried for either unpaired draw.
            SetSm3dlPicaVisualCarryCameraRowsOverride(0);
            SetSm3dlPicaVisualCarryParticlesOverride(0);
            {
                Sm3dlPicaPreparedVisualTransition tr;
                tr.SetOptions(opts);
                Check(tr.Prepare(prev, cur), "B48 carry_rows off: transition prepares");
                Check(tr.UnmatchedStats().CarriedCurrent == 0U && tr.UnmatchedStats().InsertedPrevious == 0U,
                      "B48 carry_rows off: switch off leaves layout-less draws uncarried");
                Sm3dlPicaVisualFrameViewSample sample;
                Check(tr.Sample(prev, cur, 0.5F, sample) && sample.Draws.size() == cur.Draws.size(),
                      "B48 carry_rows off: sample keeps current draw count");
                Check(!sample.Draws[3].VertexUniforms.has_value() && !sample.Draws[4].VertexUniforms.has_value(),
                      "B48 carry_rows off: unpaired draws keep untouched uniforms");
            }

            // Switch ON: program reading c86-c92 is carried (current + previous); one not reading them is not.
            SetSm3dlPicaVisualCarryCameraRowsOverride(1);
            {
                Sm3dlPicaPreparedVisualTransition tr;
                tr.SetOptions(opts);
                Check(tr.Prepare(prev, cur), "B48 carry_rows on: transition prepares");
                Check(tr.UnmatchedStats().CameraMeasured && tr.UnmatchedStats().CarriedCurrent == 1U &&
                          tr.UnmatchedStats().InsertedPrevious == 1U,
                      "B48 carry_rows on: carries c86-c92 current and previous draws and skips non-camera draw");
                Sm3dlPicaVisualFrameViewSample sample;
                Check(tr.Sample(prev, cur, 0.5F, sample) && sample.Draws.size() == cur.Draws.size() + 1U,
                      "B48 carry_rows on: inserts previous-only c86-c92 draw");
                // CarryVisualUniforms uses world-origin-invariant camera SLERP (Wave 56):
                // 0->12 deg yaw lands at exact 6 deg with lerped world camera position C(0.5).
                const Rows3 midView = midCameraView(viewPrev, viewCur, 6.0F);
                bool sawCurrentCam = false;
                bool sawInsertedPrev = false;
                bool sawNonCamUntouched = false;
                for (const auto& d : sample.Draws) {
                    if (d.BasePlan->SubmissionId == 100U) {
                        sawCurrentCam = d.VertexUniforms.has_value() &&
                                        rowsNear(readRows3(d.VertexUniforms->Floats, 0x5AU), midView);
                    } else if (d.BasePlan->SubmissionId == 102U) {
                        sawInsertedPrev = d.VertexUniforms.has_value() &&
                                          rowsNear(readRows3(d.VertexUniforms->Floats, 0x5AU), midView);
                    } else if (d.BasePlan->SubmissionId == 101U) {
                        sawNonCamUntouched = !d.VertexUniforms.has_value();
                    }
                }
                Check(sawCurrentCam, "B48 carry_rows on: current unpaired c86-c92 draw moves with camera");
                Check(sawInsertedPrev, "B48 carry_rows on: previous unpaired c86-c92 draw inserted and carried");
                Check(sawNonCamUntouched, "B48 carry_rows on: draw not reading c86-c92 is left alone");
            }
            // A HUD piece drawn with the same camera-rows program and a fixed HUD camera (other projection
            // rows): with the projection gate it is neither carried nor inserted (B48, World 1-1 coin counter).
            {
                Sm3dlPicaVisualFrame hudPrev, hudCur;
                makeBaseFrames(hudPrev, hudCur);
                auto hudCurDraw = makeUnpaired(110U, 0xB48C0011ULL, camRowProg, viewCur);
                auto hudPrevDraw = makeUnpaired(112U, 0xB48C0013ULL, camRowProg, viewPrev);
                for (auto* d : {&hudCurDraw, &hudPrevDraw}) {
                    auto& f = d->VertexShader.Uniforms.Floats;
                    f[0x56] = {0.0F, 0.0F, 0.0F, 0.0F};
                    f[0x56][1] = 0.00345F;
                    f[0x57] = {-0.0058F, 0.0F, 0.0F, 0.0F};
                    f[0x58] = {0.0F, 0.0F, -0.001F, -1.0F};
                    f[0x59] = {289.706F, -1.0F, 0.0F, 0.0F};
                }
                hudCur.Draws.push_back(hudCurDraw);
                hudPrev.Draws.push_back(hudPrevDraw);
                SetSm3dlPicaVisualCarryRowsProjectionOverride(1);
                {
                    Sm3dlPicaPreparedVisualTransition tr;
                    tr.SetOptions(opts);
                    Check(tr.Prepare(hudPrev, hudCur), "B48 rows projection gate: transition prepares");
                    Check(tr.UnmatchedStats().CameraMeasured && tr.UnmatchedStats().CarriedCurrent == 0U &&
                              tr.UnmatchedStats().InsertedPrevious == 0U &&
                              tr.UnmatchedStats().RowsProjectionRejected == 2U,
                          "B48 rows projection gate: HUD-camera draws are neither carried nor inserted");
                }
                SetSm3dlPicaVisualCarryRowsProjectionOverride(0);
                {
                    Sm3dlPicaPreparedVisualTransition tr;
                    tr.SetOptions(opts);
                    Check(tr.Prepare(hudPrev, hudCur), "B48 rows projection gate off: transition prepares");
                    Check(tr.UnmatchedStats().CarriedCurrent == 1U && tr.UnmatchedStats().InsertedPrevious == 1U &&
                              tr.UnmatchedStats().RowsProjectionRejected == 0U,
                          "B48 rows projection gate off: the old behaviour carries them");
                }
                SetSm3dlPicaVisualCarryRowsProjectionOverride(-1);
            }
            SetSm3dlPicaVisualCarryCameraRowsOverride(-1);
        }

        // --- Task 5: config/interp_carry_particles (off by default) ---
        {
            // Synthetic particle program matching SM3DL's particle shaders:
            // reads c0-c4 directly, reads c32-c35 and c64 through a0.x (from v0.x), never c86-c92.
            auto particleWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                f1Addr(kOpMova, 0U, 0U, 0U, 0U, 1U),            // a0.x = int(v0.x)
                f1Addr(kOpDp4, 16U, 1U, 32U + 32U, 1U, 1U),     // r0.x = dot(c32[a0.x], v1)
                f1Addr(kOpDp4, 16U, 1U, 32U + 33U, 1U, 2U),     // r0.y = dot(c33[a0.x], v1)
                f1Addr(kOpDp4, 16U, 1U, 32U + 34U, 1U, 3U),     // r0.z = dot(c34[a0.x], v1)
                f1Addr(kOpMov, 16U, 0U, 32U + 4U, 0U, 4U),      // r0.w = c4.w
                f1Addr(kOpDp4, 0U, 0U, 32U + 0U, 16U, 1U),      // o0.x = dot(c0, r0)
                f1Addr(kOpDp4, 0U, 0U, 32U + 1U, 16U, 2U),      // o0.y = dot(c1, r0)
                f1Addr(kOpDp4, 0U, 0U, 32U + 2U, 16U, 3U),      // o0.z = dot(c2, r0)
                f1Addr(kOpDp4, 0U, 0U, 32U + 3U, 16U, 4U),      // o0.w = dot(c3, r0)
                f1Addr(kOpMov, 1U, 1U, 32U + 64U, 0U, 0U),      // o1 = c64[a0.x]
                f1Addr(kOpMov, 2U, 1U, 32U + 35U, 0U, 0U),      // o2 = c35[a0.x] (per-particle extra row)
                kOpEnd << 26U,
            });
            auto particleSwiz = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                swizDesc(0xFU), swizDesc(0x8U), swizDesc(0x4U), swizDesc(0x2U), swizDesc(0x1U),
            });
            auto particleProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            particleProg->UsesWorldProjectionRows = false;
            particleProg->ProgramWords = particleWords;
            particleProg->SwizzleWords = particleSwiz;

            const Rows3 p0World{{{1.0F, 0.0F, 0.0F, 2.0F}, {0.0F, 1.0F, 0.0F, 1.0F}, {0.0F, 0.0F, 1.0F, -8.0F}}};
            const Rows3 p1World{{{0.0F, -1.0F, 0.0F, -3.0F}, {1.0F, 0.0F, 0.0F, 2.5F}, {0.0F, 0.0F, 1.0F, -12.0F}}};
            const Rows3 unusedMat{{{1.0F, 0.0F, 0.0F, 99.0F}, {0.0F, 1.0F, 0.0F, -77.0F}, {0.0F, 0.0F, 1.0F, 55.0F}}};
            const Rows3 p0Cur = mulAffine(viewCur, p0World);
            const Rows3 p1Cur = mulAffine(viewCur, p1World);
            const Rows3 p0Prev = mulAffine(viewPrev, p0World);
            const Rows3 p1Prev = mulAffine(viewPrev, p1World);

            const auto makeParticleDraw = [&](uint64_t subId, uint64_t vkey, bool perspective, bool indexed,
                                              const Rows3& m0, const Rows3& m1) {
                Sm3dlPicaVulkanDrawPlan plan;
                plan.SubmissionId = subId;
                plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::TransparentWorld;
                plan.VertexShader.StateKey = vkey;
                plan.FragmentShader.StateKey = 0xB48F0010ULL;
                plan.VertexShader.TemporalProgram = particleProg;
                plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
                plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
                plan.State.Framebuffer.Width = 240U;
                plan.State.Framebuffer.Height = 400U;
                plan.State.Viewport.HalfWidth = 120.0F;
                plan.State.Viewport.HalfHeight = 200.0F;
                plan.State.Viewport.DepthRange = 1.0F;

                // 2 particles, 6 vertices each = 12 vertices: v0.x = 0 (c32..c34) and 4 (c36..c38).
                // Matrix at c40..c42 (a0.x = 8) is populated but never reached by any vertex.
                struct PVert {
                    float a0Idx;
                    float pos[3];
                };
                Sm3dlPicaVulkanVertexBinding vb;
                vb.Binding = 0U;
                vb.ByteStride = sizeof(PVert);
                vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
                vb.Bytes.resize(12U * sizeof(PVert));
                for (size_t i = 0; i < 12U; ++i) {
                    PVert v{};
                    v.a0Idx = (i < 6U) ? 0.0F : 4.0F;
                    v.pos[0] = (i % 2U == 0U) ? -0.5F : 0.5F;
                    v.pos[1] = (i % 3U == 0U) ? -0.5F : 0.5F;
                    v.pos[2] = 0.0F;
                    std::memcpy(vb.Bytes.data() + i * sizeof(PVert), &v, sizeof(PVert));
                }
                plan.VertexBindings.push_back(std::move(vb));
                plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 1U, 0U});
                plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 4U});
                plan.VertexCount = 12U;
                if (indexed) {
                    plan.Indexed = true;
                    plan.IndicesAre16Bit = true;
                    plan.BaseVertex = -10;
                    plan.IndexBytes.resize(12U * 2U);
                    for (uint16_t i = 0; i < 12U; ++i) {
                        const uint16_t idx = static_cast<uint16_t>(10U + i);
                        std::memcpy(plan.IndexBytes.data() + i * 2U, &idx, 2U);
                    }
                }

                auto& f = plan.VertexShader.Uniforms.Floats;
                if (perspective) {
                    // 3DS rotated perspective projection with 2.41421 focal factor.
                    f[0] = {0.0F, 2.4142136F, 0.0F, 0.0F};
                    f[1] = {-1.4485281F, 0.0F, 0.0F, 0.0F};
                    f[2] = {0.0F, 0.0F, -1.0F, -2.0F};
                    f[3] = {0.0F, 0.0F, -1.0F, 0.0F};
                } else {
                    // Screen-space orthographic projection (1/120).
                    f[0] = {1.0F / 120.0F, 0.0F, 0.0F, 0.0F};
                    f[1] = {0.0F, 1.0F / 200.0F, 0.0F, 0.0F};
                    f[2] = {0.0F, 0.0F, -1.0F, 0.0F};
                    f[3] = {0.0F, 0.0F, 0.0F, 1.0F};
                }
                f[4] = {0.0F, 0.0F, 0.0F, 1.0F};
                writeRows3(f, 32U, m0);
                f[35] = {0.25F, 0.5F, 0.75F, 1.0F};  // per-particle extra row (must not be modified)
                writeRows3(f, 36U, m1);
                f[39] = {0.1F, 0.2F, 0.3F, 0.4F};
                writeRows3(f, 40U, unusedMat);       // unused matrix slot (no vertex reaches a0.x = 8)
                f[64] = {1.0F, 2.0F, 3.0F, 4.0F};
                f[68] = {5.0F, 6.0F, 7.0F, 8.0F};
                return plan;
            };

            Sm3dlPicaVisualFrame prev, cur;
            makeBaseFrames(prev, cur);
            cur.Draws.push_back(makeParticleDraw(200U, 0x4F045738F1B3B5E0ULL, true, false, p0Cur, p1Cur));
            cur.Draws.push_back(makeParticleDraw(201U, 0xE610D159DC16CC79ULL, false, false, p0Cur, p1Cur));
            cur.Draws.push_back(makeParticleDraw(202U, 0x4F045738F1B3B5E1ULL, true, true, p0Cur, p1Cur));
            prev.Draws.push_back(makeParticleDraw(203U, 0x4F045738F1B3B5E2ULL, true, false, p0Prev, p1Prev));

            const Sm3dlPicaVisualTransitionOptions opts{.ExactStep = true, .CarryUnmatched = true};

            // Switch OFF: all particle draws untouched.
            SetSm3dlPicaVisualCarryCameraRowsOverride(0);
            SetSm3dlPicaVisualCarryParticlesOverride(0);
            {
                Sm3dlPicaPreparedVisualTransition tr;
                tr.SetOptions(opts);
                Check(tr.Prepare(prev, cur), "B48 carry_particles off: transition prepares");
                Check(tr.UnmatchedStats().CarriedCurrent == 0U && tr.UnmatchedStats().InsertedPrevious == 0U,
                      "B48 carry_particles off: switch off leaves particle batches uncarried");
            }

            // Switch ON: perspective batches carried (non-indexed, indexed with BaseVertex, and previous insert);
            // screen-space 1/120 batch untouched; unused c40-c42 matrix and c35/c64/c68 rows untouched.
            SetSm3dlPicaVisualCarryParticlesOverride(1);
            {
                Sm3dlPicaPreparedVisualTransition tr;
                tr.SetOptions(opts);
                Check(tr.Prepare(prev, cur), "B48 carry_particles on: transition prepares");
                Check(tr.UnmatchedStats().CameraMeasured && tr.UnmatchedStats().CarriedCurrent == 2U &&
                          tr.UnmatchedStats().InsertedPrevious == 1U,
                      "B48 carry_particles on: carries 2 perspective current batches + 1 previous batch, skips 1/120");
                Sm3dlPicaVisualFrameViewSample sample;
                Check(tr.Sample(prev, cur, 0.5F, sample) && sample.Draws.size() == cur.Draws.size() + 1U,
                      "B48 carry_particles on: sample succeeds with inserted previous particle batch");

                const auto midOf = [](const Rows3& a, const Rows3& b) -> Rows3 {
                    Rows3 out{};
                    for (size_t r = 0; r < 3U; ++r)
                        for (size_t c = 0; c < 4U; ++c) out[r][c] = 0.5F * (a[r][c] + b[r][c]);
                    return out;
                };
                const Rows3 expectP0 = midOf(mulAffine(deltaForward, p0Cur), p0Cur);
                const Rows3 expectP1 = midOf(mulAffine(deltaForward, p1Cur), p1Cur);
                const Rows3 expectPrevP0 = midOf(p0Prev, mulAffine(deltaBackward, p0Prev));
                const Rows3 expectPrevP1 = midOf(p1Prev, mulAffine(deltaBackward, p1Prev));

                bool okCurNonIdx = false, okScreenSpace = false, okCurIndexed = false, okPrevInsert = false;
                bool okUnusedUntouched = false, okExtraRowsUntouched = false;
                for (const auto& d : sample.Draws) {
                    if (d.BasePlan->SubmissionId == 200U && d.VertexUniforms.has_value()) {
                        const auto& fl = d.VertexUniforms->Floats;
                        okCurNonIdx = rowsNear(readRows3(fl, 32U), expectP0) &&
                                      rowsNear(readRows3(fl, 36U), expectP1);
                        okUnusedUntouched = std::memcmp(&fl[40], &unusedMat[0], 3U * 16U) == 0;
                        okExtraRowsUntouched =
                            fl[35] == std::array<float, 4>{0.25F, 0.5F, 0.75F, 1.0F} &&
                            fl[39] == std::array<float, 4>{0.1F, 0.2F, 0.3F, 0.4F} &&
                            fl[64] == std::array<float, 4>{1.0F, 2.0F, 3.0F, 4.0F} &&
                            fl[68] == std::array<float, 4>{5.0F, 6.0F, 7.0F, 8.0F};
                    } else if (d.BasePlan->SubmissionId == 201U) {
                        okScreenSpace = !d.VertexUniforms.has_value();
                    } else if (d.BasePlan->SubmissionId == 202U && d.VertexUniforms.has_value()) {
                        const auto& fl = d.VertexUniforms->Floats;
                        okCurIndexed = rowsNear(readRows3(fl, 32U), expectP0) &&
                                       rowsNear(readRows3(fl, 36U), expectP1) &&
                                       std::memcmp(&fl[40], &unusedMat[0], 3U * 16U) == 0;
                    } else if (d.BasePlan->SubmissionId == 203U && d.VertexUniforms.has_value()) {
                        const auto& fl = d.VertexUniforms->Floats;
                        okPrevInsert = rowsNear(readRows3(fl, 32U), expectPrevP0) &&
                                       rowsNear(readRows3(fl, 36U), expectPrevP1) &&
                                       std::memcmp(&fl[40], &unusedMat[0], 3U * 16U) == 0;
                    }
                }
                Check(okCurNonIdx, "B48 carry_particles on: both particles in batch carried with camera");
                Check(okUnusedUntouched, "B48 carry_particles on: unused matrix slot c40-c42 left alone");
                Check(okExtraRowsUntouched, "B48 carry_particles on: non-matrix rows c35/c39/c64/c68 left alone");
                Check(okScreenSpace, "B48 carry_particles on: screen-space 1/120 projection left alone");
                Check(okCurIndexed, "B48 carry_particles on: indexed batch with non-zero BaseVertex carried");
                Check(okPrevInsert, "B48 carry_particles on: previous-only particle batch inserted and carried");
            }
            SetSm3dlPicaVisualCarryCameraRowsOverride(-1);
            SetSm3dlPicaVisualCarryParticlesOverride(-1);
        }

        // --- B48 (00:07 UTC laptop task): Unknown-layer title world particles vs HUD 3D icons ---
        // Every draw on the title has Composition.Layer == Unknown and donors have NO Hooks.Transform
        // layout (camera measured strictly from c86-c92 camera-row donors). The same particle program
        // (feeding r0.wzyx to c0-c3, reading c6 via a0 and c32+0..2 plus c32+4) draws both world
        // particles and HUD 3D icons (clock, Star Medals). MatchParticleSceneProjection must carry
        // world particles whose c0-c3 equals the donor's c86-c89 up to component permutation, while
        // leaving HUD 3D icons (exact dumped c3 = {289.706, -1, 0, 0} or mismatched HUD perspective)
        // and screen-space 1/120 effects untouched.
        {
            const auto swizDescWzyxSrc2 = [](uint32_t mask) -> uint32_t {
                return (mask & 0xFU) | (0x1BU << 5U) | (0xE4U << 14U) | (0x1BU << 23U);
            };
            // Camera-row donor program with NO Hooks.Transform layout (reads c86-c92 directly).
            auto rowDonorWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                f1Addr(kOpDp4, 16U, 0U, 32U + 0x5AU, 0U, 1U),
                f1Addr(kOpDp4, 16U, 0U, 32U + 0x5BU, 0U, 2U),
                f1Addr(kOpDp4, 16U, 0U, 32U + 0x5CU, 0U, 3U),
                f1Addr(kOpDp4, 0U, 0U, 32U + 0x56U, 16U, 1U),
                f1Addr(kOpDp4, 0U, 0U, 32U + 0x57U, 16U, 2U),
                f1Addr(kOpDp4, 0U, 0U, 32U + 0x58U, 16U, 3U),
                f1Addr(kOpDp4, 0U, 0U, 32U + 0x59U, 16U, 4U),
                kOpEnd << 26U,
            });
            auto rowDonorSwiz = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                swizDesc(0xFU), swizDesc(0x8U), swizDesc(0x4U), swizDesc(0x2U), swizDesc(0x1U),
            });
            auto rowDonorProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            rowDonorProg->UsesWorldProjectionRows = true;
            rowDonorProg->ProgramWords = rowDonorWords;
            rowDonorProg->SwizzleWords = rowDonorSwiz;

            // Title-style particle/HUD program:
            //   - OutputSemantics[3] = {0, 3} (o0.w is clip w)
            //   - Reads c6[a0.x] (low indexed base 6 with index 0 for whole batch)
            //   - Reads c32[a0.x]..c34[a0.x] (matrix) and c36[a0.x] (extra row, mask 0x17)
            //   - Projects r0.wzyx against c0-c3 (reversed component permutation {3, 2, 1, 0})
            auto titleParticleWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                f1Addr(kOpMova, 0U, 0U, 0U, 0U, 1U),            // a0.x = v0.x (0 for batch)
                f1Addr(kOpMov, 17U, 1U, 32U + 6U, 0U, 0U),      // r1 = c6[a0.x] (constant low indexed read)
                f1Addr(kOpDp4, 16U, 1U, 32U + 32U, 1U, 1U),     // r0.x = dot(c32[a0.x], v1)
                f1Addr(kOpDp4, 16U, 1U, 32U + 33U, 1U, 2U),     // r0.y = dot(c33[a0.x], v1)
                f1Addr(kOpDp4, 16U, 1U, 32U + 34U, 1U, 3U),     // r0.z = dot(c34[a0.x], v1)
                f1Addr(kOpMov, 16U, 0U, 32U + 4U, 0U, 4U),      // r0.w = c4.w (= 1.0)
                f1Addr(kOpDp4, 0U, 0U, 32U + 0U, 16U, 5U),      // o0.x = dot(c0, r0.wzyx)
                f1Addr(kOpDp4, 0U, 0U, 32U + 1U, 16U, 6U),      // o0.y = dot(c1, r0.wzyx)
                f1Addr(kOpDp4, 0U, 0U, 32U + 2U, 16U, 7U),      // o0.z = dot(c2, r0.wzyx)
                f1Addr(kOpDp4, 0U, 0U, 32U + 3U, 16U, 8U),      // o0.w = dot(c3, r0.wzyx)
                f1Addr(kOpMov, 1U, 1U, 32U + 36U, 0U, 0U),      // o1 = c36[a0.x] (base+4 extra row -> mask 0x17)
                kOpEnd << 26U,
            });
            auto titleParticleSwiz = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                swizDesc(0xFU),
                swizDesc(0x8U),
                swizDesc(0x4U),
                swizDesc(0x2U),
                swizDesc(0x1U),
                swizDescWzyxSrc2(0x8U),
                swizDescWzyxSrc2(0x4U),
                swizDescWzyxSrc2(0x2U),
                swizDescWzyxSrc2(0x1U),
            });
            auto titleParticleProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            titleParticleProg->UsesWorldProjectionRows = false;
            titleParticleProg->UsesAddressRegister = true;
            titleParticleProg->ProgramWords = titleParticleWords;
            titleParticleProg->SwizzleWords = titleParticleSwiz;
            titleParticleProg->OutputSemantics[0] = {0U, 0U};
            titleParticleProg->OutputSemantics[1] = {0U, 1U};
            titleParticleProg->OutputSemantics[2] = {0U, 2U};
            titleParticleProg->OutputSemantics[3] = {0U, 3U};

            using Proj4 = std::array<std::array<float, 4>, 4>;
            // Scene camera projection in standard (x, y, z, w) order (slight FOV shift prev -> cur).
            const Proj4 sceneProjPrev{{{0.0F, 2.200000F, 0.0F, 0.0F},
                                       {-1.320000F, 0.0F, 0.0F, 0.0F},
                                       {0.0F, 0.0F, -1.001001F, -10.01001F},
                                       {0.0F, 0.0F, -1.0F, 0.0F}}};
            const Proj4 sceneProjCur{{{0.0F, 2.400000F, 0.0F, 0.0F},
                                      {-1.440000F, 0.0F, 0.0F, 0.0F},
                                      {0.0F, 0.0F, -1.001001F, -10.01001F},
                                      {0.0F, 0.0F, -1.0F, 0.0F}}};
            const auto permuteWzyx = [](const Proj4& p) -> Proj4 {
                Proj4 out{};
                for (size_t r = 0; r < 4U; ++r) {
                    out[r] = {p[r][3], p[r][2], p[r][1], p[r][0]};
                }
                return out;
            };
            // Exact HUD 3D icon projection dumped from World 6-1 (clock, Star Medals): fixed HUD
            // layout camera at z=+289.706 with fov=45 deg in (w, z, y, x) component order.
            const Proj4 hudFixedCameraProj{{{0.0F, 0.0F, 2.41421F, 0.0F},
                                            {0.0F, 0.0F, -0.0F, -1.44853F},
                                            {-144.853F, 2.44853F, 0.0F, 0.0F},
                                            {289.706F, -1.0F, 0.0F, 0.0F}}};
            // Alternate fixed HUD perspective camera with c3_w = 0 but different FOV/near-far than scene.
            const Proj4 hudOtherPerspProj{{{0.0F, 0.0F, 1.73205F, 0.0F},
                                           {0.0F, 0.0F, 0.0F, -1.03923F},
                                           {-1.0F, -1.01F, 0.0F, 0.0F},
                                           {0.0F, -1.0F, 0.0F, 0.0F}}};
            // Screen-space 2D orthographic (1/120).
            const Proj4 screenOrthoProj{{{0.0F, 0.0F, 0.0F, 1.0F / 120.0F},
                                         {0.0F, 0.0F, 1.0F / 200.0F, 0.0F},
                                         {0.0F, -1.0F, 0.0F, 0.0F},
                                         {1.0F, 0.0F, 0.0F, 0.0F}}};

            const auto makeUnknownRowDonor = [&](uint64_t subId, uint32_t pieceIdx, const Rows3& viewRows,
                                                 const Proj4& proj) {
                Sm3dlPicaVulkanDrawPlan plan;
                plan.SubmissionId = subId;
                plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
                plan.Composition.TemporalIdentity = {300U + pieceIdx, 0x3000U + pieceIdx, 0x4000U, 1U, 1U};
                plan.VertexShader.StateKey = 0xB48E0001ULL;
                plan.FragmentShader.StateKey = 0xB48E0002ULL;
                plan.VertexShader.TemporalProgram = rowDonorProg;
                plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
                plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
                plan.State.Framebuffer.Width = 240U;
                plan.State.Framebuffer.Height = 400U;
                plan.State.Viewport.HalfWidth = 120.0F;
                plan.State.Viewport.HalfHeight = 200.0F;
                plan.State.Viewport.DepthRange = 1.0F;
                plan.VertexCount = 24U + pieceIdx;
                auto& f = plan.VertexShader.Uniforms.Floats;
                for (size_t r = 0; r < 4U; ++r) f[0x56U + r] = proj[r];
                writeRows3(f, 0x5AU, viewRows);
                return plan;
            };

            const auto makeTitleParticleDraw = [&](uint64_t subId, uint64_t vkey, const Proj4& c0c3,
                                                   const Rows3& m0) {
                Sm3dlPicaVulkanDrawPlan plan;
                plan.SubmissionId = subId;
                plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
                plan.VertexShader.StateKey = vkey;
                plan.FragmentShader.StateKey = 0xB48F0099ULL;
                plan.VertexShader.TemporalProgram = titleParticleProg;
                plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
                plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
                plan.State.Framebuffer.Width = 240U;
                plan.State.Framebuffer.Height = 400U;
                plan.State.Viewport.HalfWidth = 120.0F;
                plan.State.Viewport.HalfHeight = 200.0F;
                plan.State.Viewport.DepthRange = 1.0F;

                struct QuadVert {
                    float a0Idx;
                    float pos[3];
                };
                Sm3dlPicaVulkanVertexBinding vb;
                vb.Binding = 0U;
                vb.ByteStride = sizeof(QuadVert);
                vb.InputRate = Sm3dlPicaVertexInputRate::PerVertex;
                vb.Bytes.resize(6U * sizeof(QuadVert));
                for (size_t i = 0; i < 6U; ++i) {
                    QuadVert v{};
                    v.a0Idx = 0.0F;
                    v.pos[0] = (i % 2U == 0U) ? -0.5F : 0.5F;
                    v.pos[1] = (i % 3U == 0U) ? -0.5F : 0.5F;
                    v.pos[2] = 0.0F;
                    std::memcpy(vb.Bytes.data() + i * sizeof(QuadVert), &v, sizeof(QuadVert));
                }
                plan.VertexBindings.push_back(std::move(vb));
                plan.VertexAttributes.push_back({0U, 0U, Sm3dlPicaVertexFormat::Float, 1U, 0U});
                plan.VertexAttributes.push_back({1U, 0U, Sm3dlPicaVertexFormat::Float, 3U, 4U});
                plan.VertexCount = 6U;

                auto& f = plan.VertexShader.Uniforms.Floats;
                for (size_t r = 0; r < 4U; ++r) f[r] = c0c3[r];
                f[4] = {0.0F, 0.0F, 0.0F, 1.0F};
                f[6] = {1.0F, 1.0F, 1.0F, 1.0F};
                writeRows3(f, 32U, m0);
                f[36] = {0.2F, 0.4F, 0.6F, 0.8F};  // extra row at base+4 (mask 0x17; untouched)
                return plan;
            };

            const Rows3 worldP{{{1.0F, 0.0F, 0.0F, 1.5F}, {0.0F, 1.0F, 0.0F, 0.5F}, {0.0F, 0.0F, 1.0F, -9.0F}}};
            const Rows3 hudIconMat{{{1.0F, 0.0F, 0.0F, -140.0F}, {0.0F, 1.0F, 0.0F, 90.0F}, {0.0F, 0.0F, 1.0F, 0.0F}}};
            const Rows3 worldPCur = mulAffine(viewCur, worldP);
            const Rows3 worldPPrev = mulAffine(viewPrev, worldP);

            Sm3dlPicaVisualFrame prev, cur;
            prev.Sequence = 901U;
            cur.Sequence = 902U;
            prev.TopTransfer.InputPhysicalAddress = kTopColor;
            prev.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
            cur.TopTransfer.InputPhysicalAddress = kTopColor;
            cur.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
            for (uint32_t i = 0; i < 3U; ++i) {
                prev.Draws.push_back(makeUnknownRowDonor(310U + i, i, viewPrev, sceneProjPrev));
                cur.Draws.push_back(makeUnknownRowDonor(320U + i, i, viewCur, sceneProjCur));
            }
            // Current unpaired draws on Unknown layer (distinct vkeys so all 4 are genuinely unpaired):
            //   400 = world particle (permuted scene projection) -> MUST BE CARRIED
            //   401 = HUD 3D icon (exact World 6-1 HUD camera c3={289.706,-1,0,0}) -> MUST BE SKIPPED
            //   402 = HUD 3D icon (different perspective FOV/frustum) -> MUST BE SKIPPED
            //   403 = screen-space 1/120 effect -> MUST BE SKIPPED
            cur.Draws.push_back(makeTitleParticleDraw(400U, 0x4F045738F1B3B5E0ULL, permuteWzyx(sceneProjCur), worldPCur));
            cur.Draws.push_back(makeTitleParticleDraw(401U, 0x4F045738F1B3B5E1ULL, hudFixedCameraProj, hudIconMat));
            cur.Draws.push_back(makeTitleParticleDraw(402U, 0xE610D159DC16CC79ULL, hudOtherPerspProj, hudIconMat));
            cur.Draws.push_back(makeTitleParticleDraw(403U, 0xE610D159DC16CC7AULL, screenOrthoProj, hudIconMat));
            // Previous unpaired draws on Unknown layer (distinct vkeys so both are genuinely unpaired):
            //   404 = world particle (permuted prev scene projection) -> MUST BE INSERTED & CARRIED
            //   405 = HUD 3D icon (exact World 6-1 HUD camera) -> MUST NOT BE INSERTED
            prev.Draws.push_back(makeTitleParticleDraw(404U, 0x4F045738F1B3B5E2ULL, permuteWzyx(sceneProjPrev), worldPPrev));
            prev.Draws.push_back(makeTitleParticleDraw(405U, 0x4F045738F1B3B5E3ULL, hudFixedCameraProj, hudIconMat));

            SetSm3dlPicaVisualCarryCameraRowsOverride(0);
            SetSm3dlPicaVisualCarryParticlesOverride(1);
            {
                const Sm3dlPicaVisualTransitionOptions opts{.ExactStep = true, .CarryUnmatched = true};
                Sm3dlPicaPreparedVisualTransition tr;
                tr.SetOptions(opts);
                Check(tr.Prepare(prev, cur), "B48 Unknown-layer particle vs HUD: transition prepares");
                Check(tr.UnmatchedStats().UnmatchedCurrent == 4U && tr.UnmatchedStats().UnmatchedPrevious == 2U,
                      "B48 Unknown-layer particle vs HUD: all 4 current and 2 previous particle/HUD draws are unpaired");
                Check(tr.UnmatchedStats().CameraMeasured && tr.UnmatchedStats().CarriedCurrent == 1U &&
                          tr.UnmatchedStats().InsertedPrevious == 1U,
                      "B48 Unknown-layer particle vs HUD: carries only world particles, rejects all HUD & ortho draws");
                Sm3dlPicaVisualFrameViewSample sample;
                Check(tr.Sample(prev, cur, 0.5F, sample) && sample.Draws.size() == cur.Draws.size() + 1U,
                      "B48 Unknown-layer particle vs HUD: sample inserts only previous world particle");

                const auto midOf = [](const Rows3& a, const Rows3& b) -> Rows3 {
                    Rows3 out{};
                    for (size_t r = 0; r < 3U; ++r)
                        for (size_t c = 0; c < 4U; ++c) out[r][c] = 0.5F * (a[r][c] + b[r][c]);
                    return out;
                };
                const Rows3 expectCur = midOf(mulAffine(deltaForward, worldPCur), worldPCur);
                const Rows3 expectPrev = midOf(worldPPrev, mulAffine(deltaBackward, worldPPrev));

                bool okWorldCur = false, okWorldPrev = false;
                bool okHudFixed = false, okHudOther = false, okOrtho = false, okNoHudInsert = true;
                for (const auto& d : sample.Draws) {
                    if (d.BasePlan->SubmissionId == 400U && d.VertexUniforms.has_value()) {
                        const auto& fl = d.VertexUniforms->Floats;
                        // Permuted c0[2] (scene y-focal) interpolates 2.2 -> 2.4 => 2.3 at alpha=0.5.
                        okWorldCur = rowsNear(readRows3(fl, 32U), expectCur) &&
                                     std::abs(fl[0][2] - 2.300000F) < 1.0e-3F &&
                                     std::abs(fl[1][3] - (-1.380000F)) < 1.0e-3F &&
                                     fl[36] == std::array<float, 4>{0.2F, 0.4F, 0.6F, 0.8F};
                    } else if (d.BasePlan->SubmissionId == 404U && d.VertexUniforms.has_value()) {
                        const auto& fl = d.VertexUniforms->Floats;
                        okWorldPrev = rowsNear(readRows3(fl, 32U), expectPrev) &&
                                      std::abs(fl[0][2] - 2.300000F) < 1.0e-3F &&
                                      std::abs(fl[1][3] - (-1.380000F)) < 1.0e-3F;
                    } else if (d.BasePlan->SubmissionId == 401U) {
                        okHudFixed = !d.VertexUniforms.has_value();
                    } else if (d.BasePlan->SubmissionId == 402U) {
                        okHudOther = !d.VertexUniforms.has_value();
                    } else if (d.BasePlan->SubmissionId == 403U) {
                        okOrtho = !d.VertexUniforms.has_value();
                    } else if (d.BasePlan->SubmissionId == 405U) {
                        okNoHudInsert = false;
                    }
                }
                Check(okWorldCur, "B48 Unknown-layer particle vs HUD: current permuted world particle carried + FOV blended");
                Check(okWorldPrev, "B48 Unknown-layer particle vs HUD: previous permuted world particle inserted + carried");
                Check(okHudFixed, "B48 Unknown-layer particle vs HUD: fixed HUD camera (c3={289.706,-1,0,0}) untouched");
                Check(okHudOther, "B48 Unknown-layer particle vs HUD: mismatched HUD perspective frustum untouched");
                Check(okOrtho, "B48 Unknown-layer particle vs HUD: screen-space 1/120 orthographic draw untouched");
                Check(okNoHudInsert, "B48 Unknown-layer particle vs HUD: previous HUD 3D icon not inserted");
            }
            // Matched steady-state NW4C particle batch (same vertex count on prev and cur,
            // zero unmatched draws in the whole frame!): must still be camera-carried on
            // moving cameras so torch flames never oscillate horizontally off braziers,
            // while matched HUD 3D icons stay completely untouched.
            {
                Sm3dlPicaVisualFrame prevMatched, curMatched;
                prevMatched.Sequence = 903U;
                curMatched.Sequence = 904U;
                prevMatched.TopTransfer.InputPhysicalAddress = kTopColor;
                prevMatched.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
                curMatched.TopTransfer.InputPhysicalAddress = kTopColor;
                curMatched.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
                for (uint32_t i = 0; i < 3U; ++i) {
                    prevMatched.Draws.push_back(makeUnknownRowDonor(330U + i, i, viewPrev, sceneProjPrev));
                    curMatched.Draws.push_back(makeUnknownRowDonor(340U + i, i, viewCur, sceneProjCur));
                }
                prevMatched.Draws.push_back(
                    makeTitleParticleDraw(410U, 0x4F045738F1B3B5F0ULL, permuteWzyx(sceneProjPrev), worldPPrev));
                curMatched.Draws.push_back(
                    makeTitleParticleDraw(410U, 0x4F045738F1B3B5F0ULL, permuteWzyx(sceneProjCur), worldPCur));
                prevMatched.Draws.push_back(
                    makeTitleParticleDraw(411U, 0x4F045738F1B3B5F1ULL, hudFixedCameraProj, hudIconMat));
                curMatched.Draws.push_back(
                    makeTitleParticleDraw(411U, 0x4F045738F1B3B5F1ULL, hudFixedCameraProj, hudIconMat));

                const Sm3dlPicaVisualTransitionOptions opts{.ExactStep = true, .CarryUnmatched = true};
                Sm3dlPicaPreparedVisualTransition tr;
                tr.SetOptions(opts);
                Check(tr.Prepare(prevMatched, curMatched),
                      "matched particle carry: transition prepares with 0 unmatched draws");
                Check(tr.UnmatchedStats().UnmatchedCurrent == 0U && tr.UnmatchedStats().UnmatchedPrevious == 0U &&
                          tr.UnmatchedStats().CameraMeasured && tr.UnmatchedStats().CarriedCurrent == 0U,
                      "matched particle carry: measures camera without perturbing unmatched CarriedCurrent count");
                Sm3dlPicaVisualFrameViewSample sample;
                Check(tr.Sample(prevMatched, curMatched, 0.5F, sample) &&
                          sample.Draws.size() == curMatched.Draws.size(),
                      "matched particle carry: sample succeeds");

                // Matched world-space particle slots interpolate via V(alpha) * W(alpha)
                // using world-origin-invariant camera SLERP (Wave 56).
                const Rows3 midView = midCameraView(viewPrev, viewCur, 6.0F);
                const Rows3 expectMatchedCur = mulAffine(midView, worldP);
                bool okMatchedFlame = false;
                bool okMatchedHud = false;
                for (const auto& d : sample.Draws) {
                    if (d.BasePlan->SubmissionId == 410U && d.VertexUniforms.has_value()) {
                        const auto& fl = d.VertexUniforms->Floats;
                        okMatchedFlame = rowsNear(readRows3(fl, 32U), expectMatchedCur) &&
                                         std::abs(fl[0][2] - 2.300000F) < 1.0e-3F;
                    } else if (d.BasePlan->SubmissionId == 411U) {
                        okMatchedHud = !d.VertexUniforms.has_value();
                    }
                }
                Check(okMatchedFlame,
                      "matched particle carry: steady-state torch flame batch stays locked to camera at alpha=0.5");
                Check(okMatchedHud,
                      "matched particle carry: matched HUD 3D icon with fixed HUD camera remains untouched");
            }
            SetSm3dlPicaVisualCarryCameraRowsOverride(-1);
            SetSm3dlPicaVisualCarryParticlesOverride(-1);
        }
        // B48 replaced-batch vs removed-object insert rule (08c66fc8):
        // A previous-only draw is inserted only when no current unpaired top-screen draw shares its
        // VertexShader.StateKey (so per-step replaced flame/smoke batches are not doubled, while
        // genuinely removed objects are still inserted and carried).
        {
            constexpr uint32_t kTopColor = 0x18500000U;
            constexpr uint32_t kBottomColor = 0x18600000U;
            using Rows3 = std::array<std::array<float, 4>, 3>;
            using Proj4 = std::array<std::array<float, 4>, 4>;
            const auto writeRows3 = [](std::array<std::array<float, 4>, 96>& f, uint32_t base, const Rows3& m) {
                for (size_t r = 0; r < 3U; ++r) f[base + r] = m[r];
            };
            const auto readRows3 = [](const std::array<std::array<float, 4>, 96>& f, uint32_t base) -> Rows3 {
                return {f[base], f[base + 1U], f[base + 2U]};
            };
            const auto mulAffine = [](const Rows3& a, const Rows3& b) -> Rows3 {
                Rows3 out{};
                for (size_t r = 0; r < 3U; ++r) {
                    for (size_t c = 0; c < 4U; ++c) {
                        float sum = c == 3U ? a[r][3] : 0.0F;
                        for (size_t k = 0; k < 3U; ++k) sum += a[r][k] * b[k][c];
                        out[r][c] = sum;
                    }
                }
                return out;
            };
            const auto rowsNear = [](const Rows3& a, const Rows3& b) -> bool {
                for (size_t r = 0; r < 3U; ++r)
                    for (size_t c = 0; c < 4U; ++c)
                        if (std::abs(a[r][c] - b[r][c]) > 1.0e-3F) return false;
                return true;
            };

            auto rowWords = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                f1Addr(kOpDp4, 16U, 0U, 32U + 0x5AU, 0U, 1U),
                f1Addr(kOpDp4, 16U, 0U, 32U + 0x5BU, 0U, 2U),
                f1Addr(kOpDp4, 16U, 0U, 32U + 0x5CU, 0U, 3U),
                f1Addr(kOpDp4, 0U, 0U, 32U + 0x56U, 16U, 1U),
                f1Addr(kOpDp4, 0U, 0U, 32U + 0x57U, 16U, 2U),
                f1Addr(kOpDp4, 0U, 0U, 32U + 0x58U, 16U, 3U),
                f1Addr(kOpDp4, 0U, 0U, 32U + 0x59U, 16U, 4U),
                kOpEnd << 26U,
            });
            auto rowSwiz = std::make_shared<std::vector<uint32_t>>(std::initializer_list<uint32_t>{
                swizDesc(0xFU), swizDesc(0x8U), swizDesc(0x4U), swizDesc(0x2U), swizDesc(0x1U),
            });
            auto cameraRowProg = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
            cameraRowProg->UsesWorldProjectionRows = true;
            cameraRowProg->ProgramWords = rowWords;
            cameraRowProg->SwizzleWords = rowSwiz;

            const Proj4 sceneProj{{{1.8F, 0.0F, 0.0F, 0.0F},
                                   {0.0F, 1.1F, 0.0F, 0.0F},
                                   {0.0F, 0.0F, -1.001F, -10.01F},
                                   {0.0F, 0.0F, -1.0F, 0.0F}}};
            const Rows3 viewPrev{{{1.0F, 0.0F, 0.0F, 1.0F}, {0.0F, 1.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 1.0F, -12.0F}}};
            const Rows3 viewCur{{{1.0F, 0.0F, 0.0F, 5.0F}, {0.0F, 1.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 1.0F, -12.0F}}};
            const Rows3 deltaForward{{{1.0F, 0.0F, 0.0F, -4.0F}, {0.0F, 1.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 1.0F, 0.0F}}};
            const Rows3 deltaBackward{{{1.0F, 0.0F, 0.0F, 4.0F}, {0.0F, 1.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 1.0F, 0.0F}}};

            const auto makeCameraRowDraw = [&](uint64_t subId, uint64_t vkey, uint64_t fkey, uint32_t vcount,
                                               uint32_t fbColor, const Rows3& viewRows, uint32_t tid) {
                Sm3dlPicaVulkanDrawPlan plan;
                plan.SubmissionId = subId;
                plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::Unknown;
                plan.Composition.TemporalIdentity = {tid, 0x5000U + tid, 0x6000U, 1U, 1U};
                plan.VertexShader.StateKey = vkey;
                plan.FragmentShader.StateKey = fkey;
                plan.VertexShader.TemporalProgram = cameraRowProg;
                plan.State.Framebuffer.ColorPhysicalAddress = fbColor;
                plan.State.Framebuffer.DepthPhysicalAddress = fbColor + 0x100000U;
                plan.State.Framebuffer.Width = 240U;
                plan.State.Framebuffer.Height = 400U;
                plan.State.Viewport.HalfWidth = 120.0F;
                plan.State.Viewport.HalfHeight = 200.0F;
                plan.State.Viewport.DepthRange = 1.0F;
                plan.VertexCount = vcount;
                auto& f = plan.VertexShader.Uniforms.Floats;
                for (size_t r = 0; r < 4U; ++r) f[0x56U + r] = sceneProj[r];
                writeRows3(f, 0x5AU, viewRows);
                return plan;
            };

            Sm3dlPicaVisualFrame prev, cur;
            prev.Sequence = 950U;
            cur.Sequence = 951U;
            prev.TopTransfer.InputPhysicalAddress = kTopColor;
            prev.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
            cur.TopTransfer.InputPhysicalAddress = kTopColor;
            cur.TopTransfer.OutputPhysicalAddress = 0x1F000000U;

            // 3 matched camera-row donors (vkey = 0xB48A0001ULL).
            for (uint32_t i = 0; i < 3U; ++i) {
                prev.Draws.push_back(makeCameraRowDraw(500U + i, 0xB48A0001ULL, 0xB48A0002ULL, 24U + i, kTopColor,
                                                       viewPrev, 400U + i));
                cur.Draws.push_back(makeCameraRowDraw(510U + i, 0xB48A0001ULL, 0xB48A0002ULL, 24U + i, kTopColor,
                                                      viewCur, 400U + i));
            }
            // Case 1 (replaced batch): same vkey (0xB48A1111ULL) unpaired in both prev and cur on top screen.
            // Previous batch (520) MUST NOT be inserted; current batch (521) MUST still be carried.
            prev.Draws.push_back(
                makeCameraRowDraw(520U, 0xB48A1111ULL, 0xB48A2001ULL, 12U, kTopColor, viewPrev, 410U));
            cur.Draws.push_back(
                makeCameraRowDraw(521U, 0xB48A1111ULL, 0xB48A2002ULL, 18U, kTopColor, viewCur, 411U));
            // Case 2 (removed object, program has ONLY matched draws in cur): vkey = 0xB48A0001ULL -> MUST insert.
            prev.Draws.push_back(
                makeCameraRowDraw(522U, 0xB48A0001ULL, 0xB48A3001ULL, 42U, kTopColor, viewPrev, 412U));
            // Case 3 (removed object, program absent from cur while cur has other unpaired programs) -> MUST insert.
            prev.Draws.push_back(
                makeCameraRowDraw(523U, 0xB48A2222ULL, 0xB48A3002ULL, 30U, kTopColor, viewPrev, 413U));
            // Case 4 (bottom-screen isolation): cur has an unpaired bottom-screen draw with vkey 0xB48A3333ULL;
            // it MUST NOT block inserting top-screen previous-only draw 524 with the same vkey.
            prev.Draws.push_back(
                makeCameraRowDraw(524U, 0xB48A3333ULL, 0xB48A3003ULL, 36U, kTopColor, viewPrev, 414U));
            cur.Draws.push_back(
                makeCameraRowDraw(525U, 0xB48A3333ULL, 0xB48A3004ULL, 48U, kBottomColor, viewCur, 415U));
            // Case 5 (texture rendered during the frame, laptop 2026-12-08): a previous-only draw whose texture
            // starts at a colour target a draw of the frame renders into (here the bottom target of 525) reads the
            // newer step's contents in the in-between picture -> MUST NOT be inserted.
            {
                auto plan = makeCameraRowDraw(526U, 0xB48A4444ULL, 0xB48A3005ULL, 6U, kTopColor, viewPrev, 416U);
                plan.State.Textures[0].Enabled = true;
                plan.State.Textures[0].PhysicalAddress = kBottomColor;
                prev.Draws.push_back(plan);
            }
            // Case 7: a texture that a display transfer (texture copy) of the current step writes -> MUST NOT insert.
            {
                auto plan = makeCameraRowDraw(529U, 0xB48A6666ULL, 0xB48A3007ULL, 6U, kTopColor, viewPrev, 418U);
                plan.State.Textures[1].Enabled = true;
                plan.State.Textures[1].PhysicalAddress = 0x18780000U;
                prev.Draws.push_back(plan);
                Sm3dlPicaDisplayTransferSubmission copy;
                copy.InputPhysicalAddress = kTopColor;
                copy.OutputPhysicalAddress = 0x18780000U;
                cur.DisplayTransfers.push_back(copy);
            }
            // Case 8: a texture at the depth buffer of a draw of the frame (525's depth, kBottomColor + 1 MiB, which
            // no draw uses as a colour target) -> MUST NOT insert.
            {
                auto plan = makeCameraRowDraw(530U, 0xB48A7777ULL, 0xB48A3008ULL, 6U, kTopColor, viewPrev, 419U);
                plan.State.Textures[2].Enabled = true;
                plan.State.Textures[2].PhysicalAddress = kBottomColor + 0x100000U;
                prev.Draws.push_back(plan);
            }
            // Case 9 (laptop 2026-12-08, sweep sw87rows 0x26/0x51/0x02): a previous-only stencil shadow volume (stencil
            // on, no texture) -> MUST NOT insert (it would mark the stencil for the current step's darkening pass).
            {
                auto plan = makeCameraRowDraw(531U, 0xB48A8888ULL, 0xB48A3009ULL, 60U, kTopColor, viewPrev, 420U);
                plan.State.OutputMerger.Stencil.Enabled = true;
                prev.Draws.push_back(plan);
            }
            // Case 6: the same with an ordinary texture (no draw renders into it) -> MUST insert.
            {
                auto plan = makeCameraRowDraw(528U, 0xB48A5555ULL, 0xB48A3006ULL, 6U, kTopColor, viewPrev, 417U);
                plan.State.Textures[0].Enabled = true;
                plan.State.Textures[0].PhysicalAddress = 0x20000000U;
                prev.Draws.push_back(plan);
            }

            SetSm3dlPicaVisualCarryCameraRowsOverride(1);
            SetSm3dlPicaVisualCarryParticlesOverride(0);
            {
                const Sm3dlPicaVisualTransitionOptions opts{.ExactStep = true, .CarryUnmatched = true};
                Sm3dlPicaPreparedVisualTransition tr;
                tr.SetOptions(opts);
                Check(tr.Prepare(prev, cur), "B48 replaced-batch rule: transition prepares");
                Check(tr.UnmatchedStats().CameraMeasured && tr.UnmatchedStats().UnmatchedCurrent == 2U &&
                          tr.UnmatchedStats().UnmatchedPrevious == 9U,
                      "B48 replaced-batch rule: expected unpaired draw counts");
                Check(tr.UnmatchedStats().CarriedCurrent == 1U && tr.UnmatchedStats().InsertedPrevious == 4U,
                      "B48 replaced-batch rule: carries current batch, skips replaced previous and the rendered-texture "
                      "draw, inserts 4 removed draws");
                Sm3dlPicaVisualFrameViewSample sample;
                Check(tr.Sample(prev, cur, 0.5F, sample) && sample.Draws.size() == cur.Draws.size() + 4U,
                      "B48 replaced-batch rule: sample size reflects 4 inserts (no doubled batch)");

                const auto midOf = [](const Rows3& a, const Rows3& b) -> Rows3 {
                    Rows3 out{};
                    for (size_t r = 0; r < 3U; ++r)
                        for (size_t c = 0; c < 4U; ++c) out[r][c] = 0.5F * (a[r][c] + b[r][c]);
                    return out;
                };
                const Rows3 expectCur = midOf(mulAffine(deltaForward, viewCur), viewCur);
                const Rows3 expectPrev = midOf(viewPrev, mulAffine(deltaBackward, viewPrev));

                bool sawReplacedPrev = false;
                bool okReplacedCur = false, okRemovedMatchedProg = false, okRemovedDistinctProg = false;
                bool okRemovedTopVsBottom = false, okBottomUntouched = false;
                bool sawRenderedTexture = false, okOrdinaryTexture = false, sawStencilVolume = false;
                for (const auto& d : sample.Draws) {
                    if (d.BasePlan->SubmissionId == 520U) {
                        sawReplacedPrev = true;
                    } else if (d.BasePlan->SubmissionId == 521U && d.VertexUniforms.has_value()) {
                        okReplacedCur = rowsNear(readRows3(d.VertexUniforms->Floats, 0x5AU), expectCur);
                    } else if (d.BasePlan->SubmissionId == 522U && d.VertexUniforms.has_value()) {
                        okRemovedMatchedProg = rowsNear(readRows3(d.VertexUniforms->Floats, 0x5AU), expectPrev);
                    } else if (d.BasePlan->SubmissionId == 523U && d.VertexUniforms.has_value()) {
                        okRemovedDistinctProg = rowsNear(readRows3(d.VertexUniforms->Floats, 0x5AU), expectPrev);
                    } else if (d.BasePlan->SubmissionId == 524U && d.VertexUniforms.has_value()) {
                        okRemovedTopVsBottom = rowsNear(readRows3(d.VertexUniforms->Floats, 0x5AU), expectPrev);
                    } else if (d.BasePlan->SubmissionId == 525U) {
                        okBottomUntouched = !d.VertexUniforms.has_value();
                    } else if (d.BasePlan->SubmissionId == 526U || d.BasePlan->SubmissionId == 529U ||
                               d.BasePlan->SubmissionId == 530U) {
                        sawRenderedTexture = true;
                    } else if (d.BasePlan->SubmissionId == 531U) {
                        sawStencilVolume = true;
                    } else if (d.BasePlan->SubmissionId == 528U && d.VertexUniforms.has_value()) {
                        okOrdinaryTexture = rowsNear(readRows3(d.VertexUniforms->Floats, 0x5AU), expectPrev);
                    }
                }
                Check(!sawReplacedPrev, "B48 replaced-batch rule: previous replaced batch is NOT inserted");
                Check(okReplacedCur, "B48 replaced-batch rule: current replaced batch IS still carried");
                Check(okRemovedMatchedProg,
                      "B48 replaced-batch rule: removed object of matched-only program IS inserted and carried");
                Check(okRemovedDistinctProg,
                      "B48 replaced-batch rule: removed object of absent program IS inserted and carried");
                Check(okRemovedTopVsBottom && okBottomUntouched,
                      "B48 replaced-batch rule: bottom-screen unpaired draw does not block top-screen insert");
                Check(!sawRenderedTexture,
                      "B48 insert rule: previous-only draws sampling a colour target, depth buffer or texture copy of the frame are NOT inserted");
                Check(okOrdinaryTexture,
                      "B48 insert rule: a previous-only draw with an ordinary texture IS inserted and carried");
                Check(!sawStencilVolume,
                      "B48 insert rule: a previous-only stencil shadow volume is NOT inserted");
            }
            SetSm3dlPicaVisualCarryCameraRowsOverride(-1);
            SetSm3dlPicaVisualCarryParticlesOverride(-1);
        }
    }

    RunWeakPairsSectionA(model, particle, stencil, flat);
    RunWeakPairsSectionB(model, particle, stencil, flat);
    RunWeakPairsSectionC(model, particle, stencil, flat);
    RunWeakPairsSectionD(model, particle, stencil, flat);
    RunWeakPairsSectionE();
    TestWaveH6A3StencilCameraAndGradient();
    TestWaveH6A3LavaAndCirclingStars();

    if (gFailures == 0) std::printf("sm3dl_native_pica_weak_pairs_tests: all passed\n");
    return gFailures == 0 ? 0 : 1;
}
