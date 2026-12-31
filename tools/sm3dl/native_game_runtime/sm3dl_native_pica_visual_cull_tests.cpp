// "Flicker" when turning the camera fast with fps60 (native30_interpolated).
//
// The game culls its world pieces with the camera of each guest step. While
// the camera turns fast, every step adds pieces at one screen edge and drops
// pieces at the other. The delayed fps60 presentation shows, per guest step,
// a step frame (alpha 0, the previous step's time) and an in-between frame
// (alpha 1/2), both sampled over the CURRENT frame's draw list:
//   - a piece the game dropped in the current step was missing from both
//     (a hole at the trailing edge for two refreshes, ~33 ms);
//   - a piece the game added in the current step was drawn with the current
//     step's camera: a whole step away from the rest at alpha 0, half a step
//     at alpha 1/2.
// At a pure 30 FPS the guest frame is drawn as is, so nothing of this shows.
//
// This test spins a camera at 9 degrees per guest step over a ring of world
// pieces culled like the game (camera in the view rows, and a producer that
// precomposes the camera into the model rows), presents every transition the
// way the window loop does and checks each presented piece against where it
// should be at that instant. Legacy sampling must show the defect; with
// Sm3dlPicaVisualTransitionOptions (ExactStep + CarryUnmatched) there must
// be none when every piece has its own vertex program. When all pieces share
// one program, the B48 replaced-batch rule leaves out the pieces that leave
// the screen in the in-between picture, and only those.
#include "sm3dl_native_pica_visual_frame.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace Sm3dlNativeGame;

constexpr uint32_t kTopColor = 0x18000000U;
constexpr size_t kPieces = 72;
constexpr double kPi = 3.14159265358979323846;
constexpr double kStepDegrees = 9.0;    // ~270 degrees/s at 30 guest steps
constexpr double kVisibleDegrees = 34.0;  // half field of view + margin

int gFailures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("%s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    if (!condition) ++gFailures;
}

using Rows3 = std::array<std::array<double, 4>, 3>;

Rows3 Multiply(const Rows3& a, const Rows3& b) {
    Rows3 out{};
    for (size_t r = 0; r < 3; ++r)
        for (size_t c = 0; c < 4; ++c) {
            double v = c == 3 ? a[r][3] : 0.0;
            for (size_t j = 0; j < 3; ++j) v += a[r][j] * b[j][c];
            out[r][c] = v;
        }
    return out;
}

// World -> camera for a camera at the origin looking down -Z rotated by yaw.
Rows3 CameraRows(double yawDegrees) {
    const double y = yawDegrees * kPi / 180.0;
    const double c = std::cos(y), s = std::sin(y);
    // Inverse of a rotation about Y by yaw.
    return {{{c, 0, -s, 0}, {0, 1, 0, -1.5}, {s, 0, c, 0}}};
}

double PieceDegrees(size_t piece) { return 360.0 * static_cast<double>(piece) / kPieces; }

Rows3 PieceModel(size_t piece) {
    const double a = PieceDegrees(piece) * kPi / 180.0;
    // At yaw a the camera looks toward (sin a, 0, -cos a).
    return {{{1, 0, 0, 20.0 * std::sin(a)}, {0, 1, 0, 0}, {0, 0, 1, -20.0 * std::cos(a)}}};
}

bool Visible(size_t piece, double yawDegrees) {
    double d = std::fmod(PieceDegrees(piece) - yawDegrees, 360.0);
    if (d > 180.0) d -= 360.0;
    if (d < -180.0) d += 360.0;
    return std::abs(d) < kVisibleDegrees;
}

std::shared_ptr<const Sm3dlPicaTemporalVertexProgram> Program() {
    auto program = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
    auto& t = program->Hooks.Transform;
    t.Operation = Fast::Renderer3ds::PicaVertexTransformOperation::ModelViewProjection3x4;
    t.ProjectionFirstUniform = 0;
    t.ProjectionRowCount = 4;
    t.ViewFirstUniform = 4;
    t.ViewRowCount = 3;
    t.ModelFirstUniform = 8;
    t.ModelRowCount = 3;
    t.PositionInputRegister = 0;
    t.NormalInputRegister = 1;
    return program;
}

void Put(Sm3dlPicaVertexUniformState& u, size_t first, const Rows3& rows) {
    for (size_t r = 0; r < 3; ++r)
        for (size_t c = 0; c < 4; ++c) u.Floats[first + r][c] = static_cast<float>(rows[r][c]);
}

struct Scene {
    bool Precomposed = false;  // camera folded into the model rows
    bool SharedProgram = false;  // every piece drawn with one vertex program
    std::shared_ptr<const Sm3dlPicaTemporalVertexProgram> TemporalProgram = Program();
    uint64_t NextSubmission = 1;

    Rows3 ViewRows(double yaw) const {
        return Precomposed ? Rows3{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}} : CameraRows(yaw);
    }
    Rows3 ModelRows(size_t piece, double yaw) const {
        return Precomposed ? Multiply(CameraRows(yaw), PieceModel(piece)) : PieceModel(piece);
    }

    Sm3dlPicaVisualFrame Frame(uint64_t sequence, double yaw) {
        Sm3dlPicaVisualFrame frame;
        frame.Sequence = sequence;
        frame.TopTransfer.InputPhysicalAddress = kTopColor;
        frame.TopTransfer.OutputPhysicalAddress = 0x1F000000U;
        for (size_t piece = 0; piece < kPieces; ++piece) {
            if (!Visible(piece, yaw)) continue;
            Sm3dlPicaVulkanDrawPlan plan;
            plan.SubmissionId = NextSubmission++;
            plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
            plan.Composition.Layer = Sm3dlPicaCompositionLayer::OpaqueWorld;
            plan.VertexShader.StateKey = SharedProgram ? 11U : 1000U + piece;
            plan.FragmentShader.StateKey = 12;
            plan.VertexShader.TemporalProgram = TemporalProgram;
            plan.State.Framebuffer.ColorPhysicalAddress = kTopColor;
            plan.State.Framebuffer.DepthPhysicalAddress = kTopColor + 0x100000U;
            plan.State.Framebuffer.Width = 240U;
            plan.State.Framebuffer.Height = 400U;
            plan.State.Viewport.HalfWidth = 120.0F;
            plan.State.Viewport.HalfHeight = 200.0F;
            plan.State.Viewport.DepthRange = 1.0F;
            // Distinct meshes: no two pieces share an identity.
            plan.VertexCount = static_cast<uint32_t>(100U + piece);
            auto& u = plan.VertexShader.Uniforms;
            u.Floats[0] = {1.2F, 0, 0, 0};
            u.Floats[1] = {0, 2.1F, 0, 0};
            u.Floats[2] = {0, 0, -1.0F, -2.0F};
            u.Floats[3] = {0, 0, -1.0F, 0};
            Put(u, 4, ViewRows(yaw));
            Put(u, 8, ModelRows(piece, yaw));
            frame.Draws.push_back(std::move(plan));
        }
        return frame;
    }
};

// The piece's origin in camera space as the sample would draw it.
std::array<double, 3> DrawnOrigin(const Sm3dlPicaVisualDrawView& view) {
    const auto& floats =
        view.VertexUniforms ? view.VertexUniforms->Floats : view.BasePlan->VertexShader.Uniforms.Floats;
    Rows3 v{}, m{};
    for (size_t r = 0; r < 3; ++r)
        for (size_t c = 0; c < 4; ++c) {
            v[r][c] = floats[4 + r][c];
            m[r][c] = floats[8 + r][c];
        }
    const auto composed = Multiply(v, m);
    return {composed[0][3], composed[1][3], composed[2][3]};
}

// Where a piece must be at alpha between the two steps:
// - matched draws without PICA bytecode use linear row interpolation;
// - carried draws under rigid matrix blend (default SM3DL_INTERP_RIGID=1) use
//   rigid SLERP along the exact interpolated camera yaw (zero chord shrinkage).
std::array<double, 3> ExpectedOrigin(size_t piece, double yawBefore, double yawAfter, double alpha) {
    const auto before = Multiply(CameraRows(yawBefore), PieceModel(piece));
    const auto after = Multiply(CameraRows(yawAfter), PieceModel(piece));
    std::array<double, 3> out{};
    for (size_t r = 0; r < 3; ++r) out[r] = before[r][3] + (after[r][3] - before[r][3]) * alpha;
    return out;
}

std::array<double, 3> ExpectedRigidOrigin(size_t piece, double yawBefore, double yawAfter, double alpha) {
    const double yaw = yawBefore + (yawAfter - yawBefore) * alpha;
    const auto composed = Multiply(CameraRows(yaw), PieceModel(piece));
    return {composed[0][3], composed[1][3], composed[2][3]};
}

struct Defects {
    size_t Missing = 0;    // a piece the game drew at that time, absent
    size_t Displaced = 0;  // drawn, but not where the camera of that time sees it
    size_t Extra = 0;      // drawn although the game drew it in neither step
    size_t MissingLeaving = 0;  // of Missing: in-between, a piece the game dropped in the newer step
    size_t Samples = 0;
    size_t Draws = 0;
    [[nodiscard]] size_t Total() const { return Missing + Displaced + Extra; }
};

void Inspect(const Sm3dlPicaVisualFrameViewSample& sample, double yawBefore, double yawAfter, double alpha,
             Defects& defects) {
    ++defects.Samples;
    std::set<size_t> drawn;
    const bool rigidEnabled = Sm3dlPicaVisualRigidMatrixBlendEnabled();
    for (const auto& view : sample.Draws) {
        const size_t piece = view.BasePlan->VertexCount - 100U;
        ++defects.Draws;
        drawn.insert(piece);
        const bool visBefore = Visible(piece, yawBefore);
        const bool visAfter = Visible(piece, yawAfter);
        const bool expected = alpha <= 0.0 ? visBefore : (visBefore || visAfter);
        if (!expected) {
            ++defects.Extra;
            continue;
        }
        const auto at = DrawnOrigin(view);
        const bool carriedRigid = alpha > 0.0 && rigidEnabled && (visBefore != visAfter);
        const auto want = carriedRigid ? ExpectedRigidOrigin(piece, yawBefore, yawAfter, alpha)
                                       : ExpectedOrigin(piece, yawBefore, yawAfter, alpha);
        double error = 0;
        for (size_t i = 0; i < 3; ++i) error = std::max(error, std::abs(at[i] - want[i]));
        if (error > 1.0e-2) ++defects.Displaced;
    }
    for (size_t piece = 0; piece < kPieces; ++piece) {
        const bool must =
            alpha <= 0.0 ? Visible(piece, yawBefore) : (Visible(piece, yawBefore) || Visible(piece, yawAfter));
        if (must && !drawn.count(piece)) {
            ++defects.Missing;
            if (alpha > 0.0 && !Visible(piece, yawAfter)) ++defects.MissingLeaving;
        }
    }
}

Defects Spin(bool precomposed, bool sharedProgram, const Sm3dlPicaVisualTransitionOptions& options, size_t steps,
             Sm3dlPicaVisualUnmatchedStats* lastStats = nullptr) {
    Scene scene;
    scene.Precomposed = precomposed;
    scene.SharedProgram = sharedProgram;
    Sm3dlPicaPreparedVisualTransition transition;
    transition.SetOptions(options);
    Sm3dlPicaVisualContinuityTracker tracker;
    Defects defects;
    double yaw = 0;
    auto previous = scene.Frame(1, yaw);
    for (size_t step = 1; step <= steps; ++step) {
        const double before = yaw;
        yaw += kStepDegrees;
        auto current = scene.Frame(step + 1, yaw);
        if (!transition.Prepare(previous, current)) {
            Check(false, "transition prepared");
            break;
        }
        if (!tracker.Accept(transition.Stats())) {
            Check(false, "continuous transition at step " + std::to_string(step));
        }
        if (lastStats != nullptr) *lastStats = transition.UnmatchedStats();
        // As the window loop: the step frame at 0, then the in-between.
        for (const float alpha : {0.0F, 0.5F}) {
            Sm3dlPicaVisualFrameViewSample sample;
            if (!transition.Sample(previous, current, alpha, sample)) {
                Check(false, "sample");
                continue;
            }
            // The scheduler refuses a draw twice in one presentation.
            std::set<uint64_t> ids;
            for (const auto& view : sample.Draws) {
                if (!ids.insert(view.BasePlan->SubmissionId).second) Check(false, "draw repeated in a sample");
            }
            Inspect(sample, before, yaw, alpha, defects);
        }
        previous = std::move(current);
    }
    return defects;
}

void Report(const char* name, const Defects& d) {
    std::printf("     %-34s samples=%zu draws=%zu missing=%zu displaced=%zu extra=%zu\n", name, d.Samples, d.Draws,
                d.Missing, d.Displaced, d.Extra);
}

// A slow turn and a still camera: the fix must not change what the old
// sample already got right (no draw ever unmatched -> identical samples).
void TestStillCameraIsUnchanged() {
    Scene scene;
    auto previous = scene.Frame(1, 10.0);
    auto current = scene.Frame(2, 10.0);
    Sm3dlPicaPreparedVisualTransition legacy, fixed;
    fixed.SetOptions({.ExactStep = true, .CarryUnmatched = true});
    legacy.Prepare(previous, current);
    fixed.Prepare(previous, current);
    Sm3dlPicaVisualFrameViewSample a, b;
    legacy.Sample(previous, current, 0.5F, a);
    fixed.Sample(previous, current, 0.5F, b);
    bool same = a.Draws.size() == b.Draws.size();
    for (size_t i = 0; same && i < a.Draws.size(); ++i) {
        same = a.Draws[i].BasePlan == b.Draws[i].BasePlan &&
               a.Draws[i].VertexUniforms.has_value() == b.Draws[i].VertexUniforms.has_value();
    }
    Check(same, "still camera: in-between sample equal to the old one");
    Check(fixed.UnmatchedStats().UnmatchedCurrent == 0 && fixed.UnmatchedStats().InsertedPrevious == 0,
          "still camera: no unpaired draw");
}

// Damage invincibility blinking (1-on / 1-off at 30 Hz): must not re-insert
// the hidden actor on V -> H in-between refreshes (which would distort 50/50
// blinking into 75/25), both on a stationary camera and while turning.
void TestBlinkingActorPreservesCadence() {
    // 1. Stationary camera: draw 0 disappears on odd steps -> never re-inserted.
    {
        Scene scene;
        auto visible = scene.Frame(1, 10.0);
        auto hidden = scene.Frame(2, 10.0);
        Check(hidden.Draws.size() >= 2U, "blink test needs multiple draws");
        const uint64_t hiddenProgram = hidden.Draws[0].VertexShader.StateKey;
        hidden.Draws.erase(hidden.Draws.begin());
        Sm3dlPicaPreparedVisualTransition transition;
        transition.SetOptions({.ExactStep = true, .CarryUnmatched = true});
        transition.Prepare(visible, hidden);
        Sm3dlPicaVisualFrameViewSample mid;
        transition.Sample(visible, hidden, 0.5F, mid);
        bool foundHidden = false;
        for (const auto& d : mid.Draws) {
            if (d.BasePlan->VertexShader.StateKey == hiddenProgram) foundHidden = true;
        }
        Check(!foundHidden && transition.UnmatchedStats().InsertedPrevious == 0U,
              "still camera blink V->H must not re-insert hidden actor on mid refresh");
    }
    // 2. Moving camera: an actor that toggles visible/hidden repeatedly is
    //    suppressed by short-history blink detection once it re-appears.
    {
        Scene scene;
        Sm3dlPicaPreparedVisualTransition transition;
        transition.SetOptions({.ExactStep = true, .CarryUnmatched = true});
        auto makeStep = [&](uint64_t seq, double yaw, bool includeActor) {
            auto frame = scene.Frame(seq, yaw);
            if (!includeActor && !frame.Draws.empty()) {
                frame.Draws.erase(frame.Draws.begin());
            }
            return frame;
        };
        auto prev = makeStep(1, 0.0, true);
        uint64_t actorKey = prev.Draws[0].VertexShader.StateKey;
        // Sequence: V(1) -> H(2) -> V(3) -> H(4). On V(3) the actor appears as
        // UnmatchedCurrent, so on H(4) (V -> H while turning) blink history
        // suppresses re-inserting it.
        const bool vis[] = {false, true, false};
        for (int i = 0; i < 3; ++i) {
            auto cur = makeStep(static_cast<uint64_t>(i + 2), 2.0 * (i + 1), vis[i]);
            transition.Prepare(prev, cur);
            if (i == 2) {
                Sm3dlPicaVisualFrameViewSample mid;
                transition.Sample(prev, cur, 0.5F, mid);
                bool found = false;
                for (const auto& d : mid.Draws) {
                    if (d.BasePlan->VertexShader.StateKey == actorKey) found = true;
                }
                Check(!found, "moving camera blink V->H must not re-insert toggling actor");
            }
            prev = std::move(cur);
        }
    }
}

} // namespace

int main() {
    // These cases measure the sample between two guest frames without lead; the default
    // became half lead on 2026-11-29 (SM3DL_FPS60_LEAD, read once on first use).
    setenv("SM3DL_FPS60_LEAD", "0", 1);
    const Sm3dlPicaVisualTransitionOptions legacy{};
    const Sm3dlPicaVisualTransitionOptions exactOnly{.ExactStep = true, .CarryUnmatched = false};
    const Sm3dlPicaVisualTransitionOptions fixed{.ExactStep = true, .CarryUnmatched = true};
    for (const bool precomposed : {false, true}) {
        const char* mode = precomposed ? "camera in the model rows" : "camera in the view rows";
        std::printf("== %s, turn of %.0f degrees per step\n", mode, kStepDegrees);
        const auto before = Spin(precomposed, false, legacy, 80);
        const auto exact = Spin(precomposed, false, exactOnly, 80);
        Sm3dlPicaVisualUnmatchedStats stats;
        const auto after = Spin(precomposed, false, fixed, 80, &stats);
        const auto shared = Spin(precomposed, true, fixed, 80);
        Report("old (sample over the new frame)", before);
        Report("exact_step only", exact);
        Report("exact_step + carry_unmatched", after);
        Report("same, one program for all", shared);
        Check(before.Missing > 0 && before.Displaced > 0,
              std::string(mode) + ": the old path shows the defect (holes and displaced pieces)");
        Check(exact.Total() < before.Total(), std::string(mode) + ": exact_step alone reduces it");
        Check(after.Total() == 0, std::string(mode) + ": with the fix no piece is missing or out of place");
        Check(stats.CameraMeasured && stats.WithoutCamera == 0, std::string(mode) + ": camera measured in the paired draws");
        // B48 (2026-12-08): a previous-only draw whose program also has an unpaired draw in the newer step is
        // taken as a replaced effect batch and not inserted. Pieces leaving the screen that share a program with
        // pieces entering it are then absent from the in-between picture (one refresh); nothing else differs.
        Check(shared.MissingLeaving > 0 && shared.Missing == shared.MissingLeaving && shared.Displaced == 0 &&
                  shared.Extra == 0,
              std::string(mode) + ": one program: only leaving pieces are missing in the in-between frame (B48)");
    }
    TestStillCameraIsUnchanged();
    TestBlinkingActorPreservesCadence();
    std::printf("%s\n", gFailures == 0 ? "all ok" : "FAILED");
    return gFailures == 0 ? 0 : 1;
}
