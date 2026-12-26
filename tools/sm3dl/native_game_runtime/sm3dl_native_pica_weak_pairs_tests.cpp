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
#include "fast/backends/pica_ab_cycle.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <memory>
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
            const Kind fixedIndexKind{"fixed-mova single bone", fixedIndexProg, 9U + static_cast<uint64_t>(scaleCase), false};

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
                Rows3 midView{};
                for (size_t r = 0; r < 3U; ++r)
                    for (size_t c = 0; c < 4U; ++c) midView[r][c] = 0.5F * (viewPrev[r][c] + viewCur[r][c]);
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

                const auto midOf = [](const Rows3& a, const Rows3& b) -> Rows3 {
                    Rows3 out{};
                    for (size_t r = 0; r < 3U; ++r)
                        for (size_t c = 0; c < 4U; ++c) out[r][c] = 0.5F * (a[r][c] + b[r][c]);
                    return out;
                };
                const Rows3 expectMatchedCur = midOf(mulAffine(deltaForward, worldPCur), worldPCur);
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

    if (gFailures == 0) std::printf("sm3dl_native_pica_weak_pairs_tests: all passed\n");
    return gFailures == 0 ? 0 : 1;
}
