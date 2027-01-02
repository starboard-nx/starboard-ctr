// Host test of the single-screen composer (ctr_single_screen.h) and of the
// queue additions it uses, over a real Sm3dlNativePicaSubmissionQueue and a
// synthetic memory image.
//
// The frame fed here has the shape measured on the real game (single-screen
// layout design): memory fill, upper draws, 240x400 transfer; the
// same again for the right eye; memory fill, lower draws, 240x320 transfer
// that reads 80 lines into the same target. The sprite rectangles follow the
// sizes measured on the game (button rows 288x64, reserve ring about 155
// square around (160, 131)); the vertex program and the addresses are made up.
// No game data.

#include "ctr_single_screen.h"
#include "ctr_widescreen_filter.h"
#include "ctr_widescreen_measure.h"

#include "ctr_title_profile.h"
#include "pica_vertex_program_cpu.h"
#include "sm3dl_native_a32_memory.h"
#include "sm3dl_native_pica_visual_frame.h"
#include "pica_vertex_program_test_assembler.h"
#include "starboard_guest_read.h"
#include "starboard_title_hooks.h"

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace Sm3dlNativeGame {

struct CtrSingleScreenMeasureTestHook {
    using Bounds = CtrSingleScreenComposer::NdcBounds;
    static CtrSingleScreenComposer::NdcBounds MeasureNdc(
        const CtrSingleScreenComposer& composer,
        const std::array<uint32_t, 0x300>& registers,
        const Sm3dlPicaShaderState& shader,
        const std::array<std::array<float, 4>, 96>& floatUniforms,
        const std::array<std::array<float, 4>, 16>& defaultAttrs,
        bool indexed,
        const Sm3dlPicaDecodedDrawState& state,
        bool cornersOnly,
        bool allowFarProbe = true) {
        const CtrSingleScreenComposer::DrawView view{
            registers, shader, floatUniforms, defaultAttrs, indexed, nullptr};
        return composer.MeasureNdc(view, state, cornersOnly, allowFarProbe);
    }
    static CtrSingleScreenComposer::NdcBounds MeasureNdcUncached(
        const CtrSingleScreenComposer& composer,
        const std::array<uint32_t, 0x300>& registers,
        const Sm3dlPicaShaderState& shader,
        const std::array<std::array<float, 4>, 96>& floatUniforms,
        const std::array<std::array<float, 4>, 16>& defaultAttrs,
        bool indexed,
        const Sm3dlPicaDecodedDrawState& state,
        bool cornersOnly,
        bool allowFarProbe = true) {
        const CtrSingleScreenComposer::DrawView view{
            registers, shader, floatUniforms, defaultAttrs, indexed, nullptr};
        return composer.MeasureNdcUncached(view, state, cornersOnly, nullptr, nullptr, false, nullptr,
                                           allowFarProbe);
    }
    static void NoteFlatRows(
        CtrSingleScreenComposer& composer,
        const std::array<uint32_t, 0x300>& registers,
        const Sm3dlPicaShaderState& shader,
        const std::array<std::array<float, 4>, 96>& floatUniforms,
        const std::array<std::array<float, 4>, 16>& defaultAttrs,
        bool indexed,
        const Sm3dlPicaDecodedDrawState& state) {
        const CtrSingleScreenComposer::DrawView view{
            registers, shader, floatUniforms, defaultAttrs, indexed, nullptr};
        composer.NoteFlatRows(view, state);
    }
    static void AdvanceFrame(CtrSingleScreenComposer& composer) noexcept {
        ++composer.mStats.Frames;
    }
    static uint64_t Hits(const CtrSingleScreenComposer& composer) noexcept {
        return composer.mMeasureMemoHits;
    }
    static uint64_t VersionHits(const CtrSingleScreenComposer& composer) noexcept {
        return composer.mMeasureVersionHits;
    }
    static uint64_t Misses(const CtrSingleScreenComposer& composer) noexcept {
        return composer.mMeasureMemoMisses;
    }
    static uint64_t MeasureEvaluations(const CtrSingleScreenComposer& composer) noexcept {
        return composer.mEvaluations[0];
    }
    static size_t ActiveInputPoolSize(const CtrSingleScreenComposer& composer) noexcept {
        return composer.mMeasureActiveInputPool.size();
    }
    static size_t ReadUniformPoolSize(const CtrSingleScreenComposer& composer) noexcept {
        return composer.mMeasureReadUniformPool.size();
    }
    static bool LastGatheredValid(const CtrSingleScreenComposer& composer) noexcept {
        return composer.mMeasureGatheredValid;
    }
};

} // namespace Sm3dlNativeGame

namespace {

using namespace Sm3dlNativeGame;
namespace Asm = PicaVertexProgramTestAssembler;

std::string gSection;

[[noreturn]] void Fail(std::string_view message) {
    std::cerr << "ctr_single_screen_tests: [" << gSection << "] " << message << '\n';
    std::exit(1);
}

void Require(bool condition, std::string_view message) {
    if (!condition) Fail(message);
}

bool Near(float a, float b, float tolerance = 0.02F) { return std::fabs(a - b) <= tolerance; }

// --- synthetic memory map -------------------------------------------------------
constexpr uint32_t kGuestBase = 0x14000000U;
constexpr uint32_t kPhysicalBase = 0x20000000U;
constexpr uint32_t kMemorySize = 0x00800000U;
constexpr uint32_t kVertexOffset = 0x00001000U;
constexpr uint32_t kTextureOffset = 0x00002000U;
constexpr uint32_t kColorOffset = 0x00100000U;
constexpr uint32_t kDepthOffset = 0x00180000U;
constexpr uint32_t kOtherColorOffset = 0x00300000U;
constexpr std::array<uint32_t, 2> kLeftFramebufferOffsets{0x00400000U, 0x00480000U};
constexpr std::array<uint32_t, 2> kRightFramebufferOffsets{0x00500000U, 0x00580000U};
constexpr uint32_t kLowerFramebufferOffset = 0x00600000U;
constexpr uint32_t kTargetBytes = 240U * 400U * 4U;
// The lower transfer reads the last 320 of the target's 400 lines.
constexpr uint32_t kLowerTransferInputOffset = kColorOffset + 80U * 240U * 4U;
constexpr uint32_t kUpperTransferSize = 240U | (400U << 16U);
constexpr uint32_t kLowerTransferSize = 240U | (320U << 16U);

// --- sprites ----------------------------------------------------------------------
struct Rect {
    float Left, Top, Right, Bottom;
};
enum Sprite : uint32_t {
    Backdrop, ButtonA, ButtonB,
    StripBackground, LevelLabel, StarMedals, Lives, ReserveBox, ReserveCaption, CameraLeft, CameraRight,
    PauseRow1, PauseRow2, PauseRow3,
    FileRowA, FileRowB, FileRowC, FileBackButton, DialogDimOverlay, DialogStrip,
    UpperQuad,
    PauseTitle,
    WindowFrame,
    // The four quads of the upper screen's closing circle (MakeIrisDraw sets
    // their rectangles).
    IrisLeft, IrisRight, IrisTop, IrisBottom,
    MapPanel, MapTab, MapStop, FrameCaptureCopy,
    // The two rows of the map's pause menu (inside the two-row panel region).
    TwoRowA, TwoRowB,
    // Twelve panes of a 72-vertex upper draw parked far outside the view.
    Far0, Far1, Far2, Far3, Far4, Far5, Far6, Far7, Far8, Far9, Far10, Far11,
    SpriteCount,
};
constexpr std::array<Rect, SpriteCount> kSprites{{
    {0.0F, 0.0F, 320.0F, 240.0F},
    {16.0F, 88.0F, 304.0F, 152.0F},
    {16.0F, 160.0F, 304.0F, 224.0F},
    {0.0F, 0.0F, 320.0F, 43.0F},
    {10.0F, 8.0F, 95.0F, 36.0F},
    {112.0F, 6.0F, 205.0F, 38.0F},
    {220.0F, 6.0F, 312.0F, 38.0F},
    {78.0F, 49.0F, 242.0F, 215.0F},
    {105.0F, 110.0F, 215.0F, 144.0F},
    {4.0F, 180.0F, 60.0F, 236.0F},
    {260.0F, 180.0F, 316.0F, 236.0F},
    {16.0F, 42.0F, 304.0F, 106.0F},
    {16.0F, 104.0F, 304.0F, 168.0F},
    {16.0F, 166.0F, 304.0F, 230.0F},
    {36.0F, 8.0F, 324.0F, 72.0F},
    {36.0F, 72.0F, 324.0F, 136.0F},
    {36.0F, 136.0F, 324.0F, 200.0F},
    {9.0F, 211.0F, 41.0F, 243.0F},
    {-40.0F, 0.0F, 360.0F, 240.0F},
    {-40.0F, 220.0F, 360.0F, 240.0F},
    {0.0F, 0.0F, 320.0F, 240.0F},
    // Drawn in the upper pass (400 pixels wide where the lower pass has 320):
    // upper (137.5, 105)-(265, 135), the game's PAUSE title.
    {110.0F, 105.0F, 212.0F, 135.0F},
    // A message window's frame (lower screen).
    {0.0F, 8.0F, 320.0F, 232.0F},
    {0.0F, 0.0F, 1.0F, 1.0F},
    {0.0F, 0.0F, 1.0F, 1.0F},
    {0.0F, 0.0F, 1.0F, 1.0F},
    {0.0F, 0.0F, 1.0F, 1.0F},
    // World map lower screen: green panel, one world tab and one track stop.
    {12.0F, 58.0F, 308.0F, 206.0F},
    {0.0F, 4.0F, 40.0F, 38.0F},
    {10.0F, 127.0F, 48.0F, 165.0F},
    // Lower-screen frame-capture quad (-80..400 x 0..240).
    {-80.0F, 0.0F, 400.0F, 240.0F},
    {16.0F, 58.0F, 304.0F, 118.0F},
    {16.0F, 122.0F, 304.0F, 182.0F},
    {20000.0F, 40.0F, 20100.0F, 80.0F},
    {20300.0F, 40.0F, 20400.0F, 80.0F},
    {20600.0F, 40.0F, 20700.0F, 80.0F},
    {20900.0F, 40.0F, 21000.0F, 80.0F},
    {21200.0F, 40.0F, 21300.0F, 80.0F},
    {21500.0F, 40.0F, 21600.0F, 80.0F},
    {21800.0F, 40.0F, 21900.0F, 80.0F},
    {22100.0F, 40.0F, 22200.0F, 80.0F},
    {22400.0F, 40.0F, 22500.0F, 80.0F},
    {22700.0F, 40.0F, 22800.0F, 80.0F},
    {23000.0F, 40.0F, 23100.0F, 80.0F},
    {23300.0F, 40.0F, 23400.0F, 80.0F},
}};
const std::vector<uint32_t> kMapSprites{Backdrop, MapPanel, MapTab, MapStop};
// File select: two button rows, no reserve ring.
const std::vector<uint32_t> kMenuSprites{Backdrop, ButtonA, ButtonB};
const std::vector<uint32_t> kCourseSprites{Backdrop, StripBackground, LevelLabel, StarMedals, Lives,
                                           ReserveBox,  ReserveCaption,  CameraLeft, CameraRight};
// Paused: the in-level screen, then the panel after a backdrop of its own.
const std::vector<uint32_t> kPauseSprites{Backdrop,   StripBackground, LevelLabel, StarMedals, Lives,
                                          ReserveBox, ReserveCaption,  CameraLeft, CameraRight,
                                          Backdrop,   PauseRow1,       PauseRow2,  PauseRow3};
// Notice over the file select: rows, dark layer (-40, 0)-(360, 240) and a strip after it.
const std::vector<uint32_t> kDialogSprites{Backdrop, FileRowA,       FileRowB,         FileRowC,
                                           Backdrop, FileBackButton, DialogDimOverlay, DialogStrip};
constexpr uint32_t kSpriteUniformBase = 8U;

uint32_t EncodeFloat24(float value) {
    if (value == 0.0F) return 0U;
    int exponent = 0;
    const float mantissa = std::frexp(std::fabs(value), &exponent);   // value = mantissa * 2^exponent, [0.5, 1)
    const auto fraction = static_cast<uint32_t>(std::lround((mantissa * 2.0F - 1.0F) * 65536.0F));
    const auto biased = static_cast<uint32_t>(exponent - 1 + 63);
    return (value < 0.0F ? 0x800000U : 0U) | (biased << 16U) | (fraction & 0xFFFFU);
}

enum class Pass { Upper, Lower };

// A sprite draw the way the lower screen of a title makes them: the vertex
// buffer holds corner selectors and the index of a rectangle, the rectangle
// itself is a uniform. Position = rectangle corner in lower-screen pixels,
// turned into clip space for the rotated target.
Sm3dlPicaDrawPacket MakeDraw(uint32_t sprite, Pass pass, uint32_t colorOffset = kColorOffset) {
    using namespace Asm;
    Sm3dlPicaDrawPacket packet;
    auto& shader = packet.VertexShader;
    const std::array<uint32_t, 5> descriptors{
        Descriptor("x", "zzzz"),
        Descriptor("xyzw"),
        Descriptor("xy", "xyzw", "zwzw", "xyzw"),
        Descriptor("xy", "yxyx", "xzxz", "ywyw"),
        Descriptor("zw"),
    };
    const std::array<uint32_t, 7> program{
        F1(MOVA, 0, V(0), 0, 0),                      // a0.x = rectangle index
        F1(MOV, R(1), C(kSpriteUniformBase), 0, 1, A0X),   // r1 = (left, top, width, height)
        Mad(R(0), V(0), R(1), R(1), 2),               // r0.xy = corner * size + origin (pixels)
        F1(MOV, R(3), C(1), 0, 1),
        Mad(O(0), R(0), C(1), R(3), 3),               // clip.xy = (1 - y / 120, 1 - x / 160)
        F1(MOV, O(0), C(2), 0, 4),                    // clip.zw
        F2(END, 0, 0),
    };
    for (size_t index = 0; index < program.size(); ++index) shader.Program[index] = program[index];
    for (size_t index = 0; index < descriptors.size(); ++index) shader.Swizzles[index] = descriptors[index];
    shader.ProgramWordCount = program.size();
    shader.SwizzleWordCount = descriptors.size();
    shader.FloatUniforms[1] = {-1.0F / 120.0F, 1.0F, -1.0F / 160.0F, 1.0F};
    shader.FloatUniforms[2] = {0.0F, 0.0F, 0.5F, 1.0F};
    for (uint32_t index = 0; index < SpriteCount; ++index) {
        const auto& rect = kSprites[index];
        shader.FloatUniforms[kSpriteUniformBase + index] = {rect.Left, rect.Top, rect.Right - rect.Left,
                                                            rect.Bottom - rect.Top};
    }

    auto& registers = packet.Registers;
    registers[0x200] = (kPhysicalBase / 16U) << 1U;              // vertex base
    registers[0x201] = 0x0000000BU;                              // attribute 0: three floats
    registers[0x202] = 0x00000000U;                              // one attribute, none fixed
    registers[0x203] = kVertexOffset;                            // loader 0
    registers[0x204] = 0x00000000U;                              // its component 0 is attribute 0
    registers[0x205] = (12U << 16U) | (1U << 28U);               // stride 12, one component
    registers[0x228] = 6U;                                       // vertex count
    registers[0x22A] = sprite * 6U;                              // first vertex
    registers[0x2B9] = 0U;
    registers[0x2BA] = 0U;                                       // program entry point
    registers[0x2BB] = 0U;                                       // attribute 0 -> v0
    registers[0x2BD] = 1U;                                       // o0 is written
    registers[0x050] = 0x03020100U;                              // o0 = position x, y, z, w
    registers[0x11D] = (kPhysicalBase + colorOffset) / 8U;
    registers[0x11C] = (kPhysicalBase + kDepthOffset) / 8U;
    registers[0x11E] = 240U | (399U << 12U) | (1U << 24U);
    registers[0x116] = 3U;                                       // D24S8
    registers[0x117] = 0U;                                       // RGBA8
    registers[0x113] = 0xFU;
    registers[0x115] = 3U;
    registers[0x041] = EncodeFloat24(120.0F);
    registers[0x043] = EncodeFloat24(pass == Pass::Upper ? 200.0F : 160.0F);
    registers[0x04D] = EncodeFloat24(-1.0F);
    registers[0x068] = 0U;                                       // viewport corner 0, 0
    registers[0x065] = 3U;                                       // scissor on, whole target
    registers[0x066] = 0U;
    registers[0x067] = 239U | (399U << 16U);
    registers[0x100] = 0x00000100U;                              // alpha blending
    registers[0x101] = (6U << 16U) | (7U << 20U) | (6U << 24U) | (7U << 28U);
    registers[0x107] = 0x00001F41U;                              // depth test, colour and depth writes
    registers[0x080] = 1U;                                       // texture 0
    registers[0x082] = (8U << 16U) | 8U;
    registers[0x085] = (kPhysicalBase + kTextureOffset) / 8U;
    registers[0x08E] = 0U;
    return packet;
}

// The upper screen's closing circle as the game draws it: one draw of 24
// vertices, four black quads around a square hole. The hole's middle is the
// screen's middle (200, 120), its half width holeHalf upper pixels; the quads
// reach 405.5 pixels further on every side, as the game's do (sweep sw61). A
// sprite's x unit is 1.25 upper pixels in the upper pass.
Sm3dlPicaDrawPacket MakeIrisDraw(float holeHalf, float margin = 405.5F) {
    Sm3dlPicaDrawPacket packet = MakeDraw(IrisLeft, Pass::Upper);
    packet.Registers[0x228] = 24U;
    const float outer = holeHalf + margin;
    const float x0 = 160.0F - outer / 1.25F, x1 = 160.0F - holeHalf / 1.25F;
    const float x2 = 160.0F + holeHalf / 1.25F, x3 = 160.0F + outer / 1.25F;
    const float y0 = 120.0F - outer, y1 = 120.0F - holeHalf, y2 = 120.0F + holeHalf, y3 = 120.0F + outer;
    auto& uniforms = packet.VertexShader.FloatUniforms;
    uniforms[kSpriteUniformBase + IrisLeft] = {x0, y0, x1 - x0, y3 - y0};
    uniforms[kSpriteUniformBase + IrisRight] = {x2, y0, x3 - x2, y3 - y0};
    uniforms[kSpriteUniformBase + IrisTop] = {x1, y0, x2 - x1, y1 - y0};
    uniforms[kSpriteUniformBase + IrisBottom] = {x1, y2, x2 - x1, y3 - y2};
    return packet;
}

// A sprite draw that also writes a vertex RGBA colour in o1 from c3, with a
// configurable texture0 size (8x64 for the map's gradient fade layer, 8x8 for
// a solid fade layer or HUD sprite).
Sm3dlPicaDrawPacket MakeColoredDraw(uint32_t sprite, Pass pass, std::array<float, 4> color,
                                    uint16_t texWidth = 8U, uint16_t texHeight = 8U) {
    using namespace Asm;
    Sm3dlPicaDrawPacket packet = MakeDraw(sprite, pass);
    auto& shader = packet.VertexShader;
    shader.FloatUniforms[3] = color;
    shader.Program[6] = F1(MOV, O(1), C(3), 0, 1);
    shader.Program[7] = F2(END, 0, 0);
    shader.ProgramWordCount = 8U;
    packet.Registers[0x2BD] = 3U;           // o0 (position) and o1 (RGBA)
    packet.Registers[0x051] = 0x0B0A0908U;  // semantics 8..11 = R, G, B, A
    packet.Registers[0x082] = (static_cast<uint32_t>(texWidth) << 16U) | static_cast<uint32_t>(texHeight);
    return packet;
}

// The lower screen's 256x512 frame-capture copy (-80..400 x 0..240), projected
// with DP4 rows c4-c7 so FindLowerClipYRow finds c5 as well.
Sm3dlPicaDrawPacket MakeFrameCaptureCopyDraw() {
    using namespace Asm;
    Sm3dlPicaDrawPacket packet = MakeDraw(FrameCaptureCopy, Pass::Lower);
    auto& shader = packet.VertexShader;
    const std::array<uint32_t, 8> descriptors{
        Descriptor("x", "zzzz"),
        Descriptor("xyzw"),
        Descriptor("xy", "xyzw", "zwzw", "xyzw"),
        Descriptor("zw"),
        Descriptor("x", "xyzw", "xyzw"),
        Descriptor("y", "xyzw", "xyzw"),
        Descriptor("z", "xyzw", "xyzw"),
        Descriptor("w", "xyzw", "xyzw"),
    };
    const std::array<uint32_t, 9> program{
        F1(MOVA, 0, V(0), 0, 0),
        F1(MOV, R(1), C(kSpriteUniformBase), 0, 1, A0X),
        Mad(R(0), V(0), R(1), R(1), 2),
        F1(MOV, R(0), C(2), 0, 3),
        F1(DP4, O(0), C(4), R(0), 4),
        F1(DP4, O(0), C(5), R(0), 5),
        F1(DP4, O(0), C(6), R(0), 6),
        F1(DP4, O(0), C(7), R(0), 7),
        F2(END, 0, 0),
    };
    for (size_t i = 0; i < program.size(); ++i) shader.Program[i] = program[i];
    for (size_t i = 0; i < descriptors.size(); ++i) shader.Swizzles[i] = descriptors[i];
    shader.ProgramWordCount = program.size();
    shader.SwizzleWordCount = descriptors.size();
    shader.FloatUniforms[2] = {0.0F, 0.0F, 0.5F, 1.0F};
    shader.FloatUniforms[4] = {0.0F, -1.0F / 120.0F, 0.0F, 1.0F};
    shader.FloatUniforms[5] = {-1.0F / 160.0F, 0.0F, 0.0F, 1.0F};
    shader.FloatUniforms[6] = {0.0F, 0.0F, 1.0F, 0.0F};
    shader.FloatUniforms[7] = {0.0F, 0.0F, 0.0F, 1.0F};
    packet.Registers[0x082] = (256U << 16U) | 512U;
    return packet;
}

// A 3D perspective draw in the upper pass whose projection matrix sits in
// c86-c89 with horizontal projection scale `projScale` and whose vertices land
// on `upperBounds` in upper-screen pixels.
Sm3dlPicaDrawPacket MakePerspectiveUpperDraw(Rect upperBounds, float projScale) {
    using namespace Asm;
    Sm3dlPicaDrawPacket packet = MakeDraw(UpperQuad, Pass::Upper);
    auto& shader = packet.VertexShader;
    const std::array<uint32_t, 6> descriptors{
        Descriptor("xyzw"),
        Descriptor("xy", "yxyx", "xyzw", "zwzw"),
        Descriptor("x", "xyzw", "xyzw"),
        Descriptor("y", "xyzw", "xyzw"),
        Descriptor("z", "xyzw", "xyzw"),
        Descriptor("w", "xyzw", "xyzw"),
    };
    const std::array<uint32_t, 8> program{
        F1(MOV, R(0), C(3), 0, 0),
        F1(MOV, R(1), C(4), 0, 0),
        Mad(R(0), V(0), C(4), R(1), 1),
        F1(DP4, O(0), C(86), R(0), 2),
        F1(DP4, O(0), C(87), R(0), 3),
        F1(DP4, O(0), C(88), R(0), 4),
        F1(DP4, O(0), C(89), R(0), 5),
        F2(END, 0, 0),
    };
    for (size_t i = 0; i < program.size(); ++i) shader.Program[i] = program[i];
    for (size_t i = 0; i < descriptors.size(); ++i) shader.Swizzles[i] = descriptors[i];
    shader.ProgramWordCount = program.size();
    shader.SwizzleWordCount = descriptors.size();
    const float ndcMaxX = 1.0F - upperBounds.Top / 120.0F;
    const float ndcMinX = 1.0F - upperBounds.Bottom / 120.0F;
    const float ndcMaxY = 1.0F - upperBounds.Left / 200.0F;
    const float ndcMinY = 1.0F - upperBounds.Right / 200.0F;
    const float spanX = ndcMaxX - ndcMinX;
    const float spanY = ndcMaxY - ndcMinY;
    const float centerX = 0.5F * (ndcMaxX + ndcMinX);
    const float centerY = 0.5F * (ndcMaxY + ndcMinY);
    // v0.xy in {0, 1}^2 -> r0.xy = (-span * v0.yx + 0.5 * span), r0.zw = (-projScale, 1).
    shader.FloatUniforms[3] = {0.0F, 0.0F, -projScale, 1.0F};
    shader.FloatUniforms[4] = {-spanX, -spanY, 0.5F * spanX, 0.5F * spanY};
    shader.FloatUniforms[86] = {projScale, 0.0F, -centerX, 0.0F};
    shader.FloatUniforms[87] = {0.0F, projScale, -centerY, 0.0F};
    shader.FloatUniforms[88] = {0.0F, 0.0F, -0.5F, 0.0F};
    shader.FloatUniforms[89] = {0.0F, 0.0F, -1.0F, 0.0F};
    return packet;
}

Sm3dlPicaDrawPacketSource SourceOf(const Sm3dlPicaDrawPacket& packet) {
    Sm3dlPicaDrawPacketSource source;
    source.Indexed = packet.Indexed;
    source.PagedRegisters = &packet.Registers;
    source.VertexShader = &packet.VertexShader;
    source.GeometryShader = &packet.GeometryShaderView();
    source.FogLut = &packet.FogLut;
    source.ProcTexLuts = &packet.ProcTexLuts;
    source.LightingLuts = packet.LightingLuts;
    source.DefaultAttributes = &packet.DefaultAttributes.Values();
    source.DefaultAttributesSnapshot = &packet.DefaultAttributes;
    return source;
}

struct Fixture {
    NativeA32Memory Memory;
    std::optional<Sm3dlPicaPhysicalMemoryView> View;
    std::optional<Sm3dlNativePicaSubmissionQueue> Queue;
    std::optional<CtrSingleScreenComposer> Composer;

    explicit Fixture(bool deferToGpu = true) {
        std::string error;
        Require(Memory.MapRegion({"linear", kGuestBase, kMemorySize, true, false, {}}, &error), error);
        std::vector<float> vertices;
        for (uint32_t sprite = 0; sprite < SpriteCount; ++sprite) {
            constexpr std::array<std::array<float, 2>, 6> corners{
                {{0.0F, 0.0F}, {1.0F, 0.0F}, {0.0F, 1.0F}, {0.0F, 1.0F}, {1.0F, 0.0F}, {1.0F, 1.0F}}};
            for (const auto& corner : corners) {
                vertices.push_back(corner[0]);
                vertices.push_back(corner[1]);
                vertices.push_back(static_cast<float>(sprite));
            }
        }
        const auto* bytes = reinterpret_cast<const uint8_t*>(vertices.data());
        Require(Memory.WriteBytes(kGuestBase + kVertexOffset, {bytes, vertices.size() * sizeof(float)}),
                "cannot write the synthetic vertex buffer");
        const std::array<uint8_t, 256> texture{};
        Require(Memory.WriteBytes(kGuestBase + kTextureOffset, texture), "cannot write the synthetic texture");
        View.emplace(Memory, std::vector<Sm3dlPicaPhysicalMemoryRegion>{{kPhysicalBase, kGuestBase, kMemorySize}});
        Queue.emplace(*View, deferToGpu);
        // The wiring turns sub-rectangle transfers off when the composer is on.
        Queue->SetSubRectDisplayTransfers(false);
        Composer.emplace(*Queue, *View);
    }
};

// Sends the guest's commands to a sink and remembers what each call answered.
class Stream {
  public:
    explicit Stream(Sm3dlPicaPacketSink& sink, bool drawsAsSources = false)
        : mSink(sink), mDrawsAsSources(drawsAsSources) {}

    void Fill(bool colorFirst = true, uint32_t colorOffset = kColorOffset) {
        Sm3dlPicaMemoryFillCommand command;
        const Sm3dlPicaMemoryFill color{kGuestBase + colorOffset, kGuestBase + colorOffset + kTargetBytes, 0x11223344U,
                                        0x0201U};
        const Sm3dlPicaMemoryFill depth{kGuestBase + kDepthOffset, kGuestBase + kDepthOffset + kTargetBytes,
                                        0x00FFFFFFU, 0x0201U};
        command.Fills[0] = colorFirst ? color : depth;
        command.Fills[1] = colorFirst ? depth : color;
        bool deferred = false;
        std::string error;
        Require(mSink.SubmitMemoryFill(command, &deferred, &error), "memory fill rejected: " + error);
        Answers.push_back(deferred ? 1 : 0);
    }

    void Draw(const Sm3dlPicaDrawPacket& packet) {
        std::string error;
        const bool submitted = mDrawsAsSources ? mSink.SubmitDrawPacketSource(SourceOf(packet), &error)
                                               : mSink.SubmitDrawPacket(packet, &error);
        Require(submitted, "draw rejected: " + error);
    }

    void Interrupt() {
        std::string error;
        Require(mSink.SubmitInterruptAfterGpuWork(Sm3dlPicaInterruptId::P3d, &error), "interrupt rejected: " + error);
    }

    bool Transfer(uint32_t inputOffset, uint32_t outputOffset, uint32_t size) {
        bool deferred = false;
        bool suppressed = false;
        std::string error;
        Require(mSink.SubmitDisplayTransfer({kGuestBase + inputOffset, kGuestBase + outputOffset, size, size, 0U},
                                            &deferred, &error, &suppressed),
                "display transfer rejected: " + error);
        Answers.push_back(deferred ? 1 : 0);
        return deferred;
    }

    std::vector<int> Answers;

  private:
    Sm3dlPicaPacketSink& mSink;
    bool mDrawsAsSources = false;
};

struct FrameSpec {
    std::vector<uint32_t> LowerSprites;
    // Drawn in each upper pass after its two full-screen draws.
    std::vector<uint32_t> UpperSprites;
    // The closing circle's draw at the end of each upper pass (MakeIrisDraw).
    std::optional<float> IrisHoleHalf;
    float IrisMargin = 405.5F;
    bool RightEye = true;
    bool LowerPass = true;
    bool ColorFirst = true;
    bool Fills = true;
};

// One game frame. frame selects the framebuffer of the double-buffered pair.
void FeedFrame(Stream& stream, const FrameSpec& spec, unsigned frame) {
    const auto upperPass = [&](uint32_t framebufferOffset) {
        if (spec.Fills) stream.Fill(spec.ColorFirst);
        stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        for (const uint32_t sprite : spec.UpperSprites) stream.Draw(MakeDraw(sprite, Pass::Upper));
        if (spec.IrisHoleHalf.has_value()) stream.Draw(MakeIrisDraw(*spec.IrisHoleHalf, spec.IrisMargin));
        stream.Interrupt();
        stream.Transfer(kColorOffset, framebufferOffset, kUpperTransferSize);
    };
    upperPass(kLeftFramebufferOffsets[frame & 1U]);
    if (spec.RightEye) upperPass(kRightFramebufferOffsets[frame & 1U]);
    if (spec.LowerPass) {
        if (spec.Fills) stream.Fill(spec.ColorFirst);
        for (const uint32_t sprite : spec.LowerSprites) stream.Draw(MakeDraw(sprite, Pass::Lower));
        stream.Interrupt();
        stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
    }
}

bool SameViewport(const Sm3dlPicaViewportState& a, const Sm3dlPicaViewportState& b) {
    return a.HalfWidth == b.HalfWidth && a.HalfHeight == b.HalfHeight && a.DepthRange == b.DepthRange &&
           a.NearPlane == b.NearPlane && a.CornerX == b.CornerX && a.CornerY == b.CornerY &&
           a.ZBuffering == b.ZBuffering;
}

void RequireSameBatch(const Sm3dlPicaSubmissionBatch& actual, const Sm3dlPicaSubmissionBatch& expected) {
    Require(actual.Draws.size() == expected.Draws.size(), "draw count differs");
    for (size_t index = 0; index < actual.Draws.size(); ++index) {
        Require(actual.Draws[index].Id == expected.Draws[index].Id &&
                    actual.Draws[index].Packet.Registers == expected.Draws[index].Packet.Registers &&
                    SameViewport(actual.Draws[index].State.Viewport, expected.Draws[index].State.Viewport),
                "draw " + std::to_string(index) + " differs");
    }
    Require(actual.Completions.size() == expected.Completions.size(), "completion count differs");
    for (size_t index = 0; index < actual.Completions.size(); ++index) {
        Require(actual.Completions[index].Id == expected.Completions[index].Id &&
                    actual.Completions[index].AfterDrawSubmissionId ==
                        expected.Completions[index].AfterDrawSubmissionId &&
                    actual.Completions[index].Interrupt == expected.Completions[index].Interrupt,
                "completion " + std::to_string(index) + " differs");
    }
    Require(actual.DisplayTransfers.size() == expected.DisplayTransfers.size(), "transfer count differs");
    for (size_t index = 0; index < actual.DisplayTransfers.size(); ++index) {
        const auto& a = actual.DisplayTransfers[index];
        const auto& e = expected.DisplayTransfers[index];
        Require(a.CompletionId == e.CompletionId && a.AfterDrawSubmissionId == e.AfterDrawSubmissionId &&
                    a.InputPhysicalAddress == e.InputPhysicalAddress &&
                    a.OutputPhysicalAddress == e.OutputPhysicalAddress &&
                    a.Transfer.OutputSize == e.Transfer.OutputSize && a.InputLineOffset == e.InputLineOffset,
                "transfer " + std::to_string(index) + " differs");
    }
    Require(actual.MemoryFills.size() == expected.MemoryFills.size(), "memory fill count differs");
    for (size_t index = 0; index < actual.MemoryFills.size(); ++index) {
        const auto& a = actual.MemoryFills[index];
        const auto& e = expected.MemoryFills[index];
        Require(a.CompletionId == e.CompletionId && a.BeforeDrawSubmissionId == e.BeforeDrawSubmissionId &&
                    a.StartPhysicalAddress == e.StartPhysicalAddress && a.EndPhysicalAddress == e.EndPhysicalAddress &&
                    a.Value == e.Value && a.Interrupt == e.Interrupt,
                "memory fill " + std::to_string(index) + " differs");
    }
}

size_t ColorFills(const Sm3dlPicaSubmissionBatch& batch) {
    size_t count = 0;
    for (const auto& fill : batch.MemoryFills) {
        if (fill.StartPhysicalAddress == kPhysicalBase + kColorOffset) ++count;
    }
    return count;
}

size_t Interrupts(const Sm3dlPicaSubmissionBatch& batch, Sm3dlPicaInterruptId interrupt) {
    size_t count = 0;
    for (const auto& completion : batch.Completions) {
        if (completion.Interrupt == interrupt) ++count;
    }
    for (const auto& fill : batch.MemoryFills) {
        if (fill.Interrupt == interrupt) ++count;
    }
    return count;
}

Sm3dlPicaViewportState ExpectedViewport(CtrSingleScreenScene scene, uint32_t sprite, uint8_t layer = 1,
                                        bool afterDimOverlay = false) {
    CtrLowerScreenElement element;
    const auto& rect = kSprites[sprite];
    element.Bounds = {rect.Left, rect.Top, rect.Right, rect.Bottom};
    element.BoundsKnown = true;
    element.Layer = layer;
    element.AfterDimOverlay = afterDimOverlay;
    const auto placement = PlaceCtrLowerScreenElement(scene, element);
    Require(!placement.Hidden, "test expects sprite " + std::to_string(sprite) + " to be shown");
    const auto placed = CtrSingleScreenViewportFor(placement);
    Sm3dlPicaDecodedDrawState decoded;
    Require(DecodeSm3dlPicaDrawState(MakeDraw(sprite, Pass::Lower), decoded), "synthetic draw does not decode");
    Sm3dlPicaViewportState viewport = decoded.Viewport;
    viewport.HalfWidth = placed.HalfWidth;
    viewport.HalfHeight = placed.HalfHeight;
    viewport.CornerX = placed.CornerX;
    viewport.CornerY = placed.CornerY;
    return viewport;
}

uint32_t SpriteOf(const Sm3dlPicaDrawSubmission& draw) { return draw.Packet.Registers[0x22A] / 6U; }
bool IsLowerDraw(const Sm3dlPicaDrawSubmission& draw) {
    return draw.Packet.Registers[0x043] == EncodeFloat24(160.0F);
}

// --- the queue additions on their own ------------------------------------------------
void TestQueueHoldAndViewport() {
    gSection = "queue additions";
    Fixture fixture;
    auto& queue = *fixture.Queue;
    Stream stream(queue);
    const uint32_t colorGuest = kGuestBase + kColorOffset;
    const uint32_t colorPhysical = kPhysicalBase + kColorOffset;

    // Nothing is held before the first draw: an interrupt could not be
    // ordered after anything.
    queue.HoldNextColorFill(colorGuest);
    stream.Fill();
    Require(!queue.HasHeldColorFill() && queue.PendingMemoryFills().size() == 2U,
            "a fill was held before any draw was submitted");
    (void)queue.TakePendingBatch();

    stream.Draw(MakeDraw(UpperQuad, Pass::Upper));   // id 1
    // Colour second: it carries the command's PSC0.
    queue.HoldNextColorFill(colorGuest);
    stream.Fill(false);
    Require(stream.Answers.back() == 1, "a command with a held fill must still be deferred to the GPU");
    Require(queue.HasHeldColorFill(), "the colour fill was not held");
    {
        const auto fills = queue.PendingMemoryFills();
        Require(fills.size() == 1U && fills[0].StartPhysicalAddress == kPhysicalBase + kDepthOffset &&
                    !fills[0].Interrupt.has_value(),
                "only the depth fill must be queued while the colour fill is held");
        const auto completions = queue.PendingCompletions();
        Require(completions.size() == 1U && completions[0].Interrupt == Sm3dlPicaInterruptId::Psc0 &&
                    completions[0].AfterDrawSubmissionId == 1U,
                "the held fill's interrupt was not queued after the last draw");
    }
    queue.RestoreHeldColorFill();
    Require(!queue.HasHeldColorFill(), "restore left the fill held");
    {
        const auto fills = queue.PendingMemoryFills();
        Require(fills.size() == 2U && fills[1].StartPhysicalAddress == colorPhysical &&
                    fills[1].EndPhysicalAddress == colorPhysical + kTargetBytes && fills[1].Value == 0x11223344U &&
                    fills[1].BeforeDrawSubmissionId == 2U && fills[1].CompletionId == 0U &&
                    !fills[1].Interrupt.has_value(),
                "the restored fill is not a clear before the next draw without a second interrupt");
        Require(queue.PendingCompletions().size() == 1U, "restore queued another interrupt");
    }
    (void)queue.TakePendingBatch();

    // Discard: the clear never happens. Colour first: no interrupt of its own.
    queue.HoldNextColorFill(colorGuest);
    stream.Fill(true);
    Require(queue.HasHeldColorFill(), "the colour fill was not held");
    queue.DiscardHeldColorFill();
    {
        const auto batch = queue.TakePendingBatch();
        Require(!queue.HasHeldColorFill() && ColorFills(batch) == 0U && batch.MemoryFills.size() == 1U &&
                    batch.MemoryFills[0].Interrupt == Sm3dlPicaInterruptId::Psc0 && batch.Completions.empty(),
                "discard did not drop the colour clear and keep the depth fill's interrupt");
    }
    // The hold covers one command.
    stream.Fill();
    Require(!queue.HasHeldColorFill() && ColorFills(queue.TakePendingBatch()) == 1U,
            "a hold request leaked into the next command");
    // A command that does not fill the address holds nothing.
    queue.HoldNextColorFill(kGuestBase + kOtherColorOffset);
    stream.Fill();
    Require(!queue.HasHeldColorFill() && ColorFills(queue.TakePendingBatch()) == 1U,
            "a hold for another address changed the command");
    // A hold nobody resolved becomes a normal clear when the next one is taken.
    queue.HoldNextColorFill(colorGuest);
    stream.Fill();
    queue.HoldNextColorFill(colorGuest);
    stream.Fill();
    Require(queue.HasHeldColorFill() && ColorFills(queue.TakePendingBatch()) == 1U,
            "an unresolved hold was lost instead of becoming a clear");
    queue.DiscardHeldColorFill();
    // Restore and discard with nothing held do nothing.
    queue.RestoreHeldColorFill();
    queue.DiscardHeldColorFill();
    Require(queue.PendingMemoryFills().empty(), "restore without a held fill queued something");

    // The viewport override covers exactly the next draw...
    Sm3dlPicaDecodedDrawState decoded;
    Require(DecodeSm3dlPicaDrawState(MakeDraw(ButtonA, Pass::Lower), decoded), "synthetic draw does not decode");
    Sm3dlPicaViewportState moved = decoded.Viewport;
    moved.HalfWidth = 60.0F;
    moved.HalfHeight = 80.0F;
    moved.CornerX = -7;
    moved.CornerY = 333;
    queue.SetNextDrawViewport(moved);
    stream.Draw(MakeDraw(ButtonA, Pass::Lower));
    stream.Draw(MakeDraw(ButtonA, Pass::Lower));
    {
        const auto draws = queue.TakePendingDraws();
        Require(draws.size() == 2U && SameViewport(draws[0].State.Viewport, moved) &&
                    SameViewport(draws[1].State.Viewport, decoded.Viewport),
                "the viewport override did not apply to exactly one draw");
        // The moved draw leaves the lower screen's scissor behind.
        Require(draws[0].State.Scissor.Mode == Sm3dlPicaScissorMode::Disabled &&
                    draws[1].State.Scissor.Mode == decoded.Scissor.Mode &&
                    decoded.Scissor.Mode == Sm3dlPicaScissorMode::Include,
                "the scissor was not turned off for exactly the moved draw");
        Require(draws[0].Packet.Registers == draws[1].Packet.Registers,
                "the viewport override changed the packet's registers");
    }
    // A silent transfer raises no guest interrupt when executed; the request
    // covers exactly one transfer.
    queue.SetNextDisplayTransferSilent();
    Require(stream.Transfer(kColorOffset, kLeftFramebufferOffsets[0], kUpperTransferSize),
            "a silent transfer was not deferred to the GPU");
    Require(stream.Transfer(kColorOffset, kLeftFramebufferOffsets[1], kUpperTransferSize),
            "the transfer after a silent one was not deferred to the GPU");
    {
        const auto transfers = queue.PendingDisplayTransfers();
        Require(transfers.size() == 2U && !transfers[0].SignalInterrupt && transfers[1].SignalInterrupt,
                "the silent request did not cover exactly one transfer");
        (void)queue.TakePendingBatch();
    }
    // ...also when that draw is rejected.
    queue.SetNextDrawViewport(moved);
    auto invalid = MakeDraw(ButtonA, Pass::Lower);
    invalid.Registers[0x040] = 3U;   // no such cull mode
    Require(!queue.SubmitDrawPacket(invalid), "an undecodable draw was accepted");
    stream.Draw(MakeDraw(ButtonA, Pass::Lower));
    {
        const auto draws = queue.TakePendingDraws();
        Require(draws.size() == 1U && SameViewport(draws[0].State.Viewport, decoded.Viewport),
                "a rejected draw left its viewport override for the next one");
    }
    // SetNextDrawTargetClip overrides the scissor on the next draw only,
    // including over a moved viewport, and is cleared when a draw is rejected.
    Sm3dlPicaScissorState targetClip;
    targetClip.Mode = Sm3dlPicaScissorMode::Include;
    targetClip.X1 = 12U;
    targetClip.Y1 = 34U;
    targetClip.X2 = 56U;
    targetClip.Y2 = 78U;
    queue.SetNextDrawViewport(moved);
    queue.SetNextDrawTargetClip(targetClip);
    stream.Draw(MakeDraw(ButtonA, Pass::Lower));
    stream.Draw(MakeDraw(ButtonA, Pass::Lower));
    {
        const auto draws = queue.TakePendingDraws();
        Require(draws.size() == 2U && SameViewport(draws[0].State.Viewport, moved) &&
                    draws[0].State.Scissor.Mode == Sm3dlPicaScissorMode::Include &&
                    draws[0].State.Scissor.X1 == 12U && draws[0].State.Scissor.Y1 == 34U &&
                    draws[0].State.Scissor.X2 == 56U && draws[0].State.Scissor.Y2 == 78U &&
                    draws[1].State.Scissor.Mode == decoded.Scissor.Mode &&
                    draws[1].State.Scissor.X1 == decoded.Scissor.X1 &&
                    draws[1].State.Scissor.Y2 == decoded.Scissor.Y2,
                "SetNextDrawTargetClip did not apply to exactly one draw");
    }
    queue.SetNextDrawTargetClip(targetClip);
    Require(!queue.SubmitDrawPacket(invalid), "an undecodable draw was accepted");
    stream.Draw(MakeDraw(ButtonA, Pass::Lower));
    {
        const auto draws = queue.TakePendingDraws();
        Require(draws.size() == 1U && draws[0].State.Scissor.X1 == decoded.Scissor.X1 &&
                    draws[0].State.Scissor.Y2 == decoded.Scissor.Y2,
                "a rejected draw left its target clip for the next one");
    }
}

// --- first frame: untouched; second frame: composed -------------------------------------
void TestMenuFrames(bool colorFirst, bool drawsAsSources) {
    gSection = std::string("menu frames, colour fill ") + (colorFirst ? "first" : "second") +
               (drawsAsSources ? ", draw sources" : ", draw packets");
    Fixture fixture;
    Fixture reference;
    auto& composer = *fixture.Composer;
    Stream stream(composer, drawsAsSources);
    Stream referenceStream(*reference.Queue, drawsAsSources);
    FrameSpec spec;
    spec.LowerSprites = kMenuSprites;
    spec.ColorFirst = colorFirst;

    // Frame 1: nothing is known yet, the stream goes through as it is.
    FeedFrame(stream, spec, 0);
    FeedFrame(referenceStream, spec, 0);
    Require(stream.Answers == referenceStream.Answers, "frame 1: the guest got different answers");
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        const auto expected = reference.Queue->TakePendingBatch();
        RequireSameBatch(batch, expected);
        Require(batch.Draws.size() == 7U && batch.MemoryFills.size() == 6U && batch.DisplayTransfers.size() == 2U,
                "frame 1 does not have the expected shape");
    }
    Require(composer.Stats().Frames == 1U && composer.Stats().ComposedFrames == 0U &&
                composer.Stats().RelocatedDraws == 0U && composer.Stats().HiddenDraws == 0U &&
                composer.Stats().DroppedRightEyeDraws == 0U,
            "frame 1 was not left alone");
    // The lower pass was still measured: the layout of frame 2 is known.
    Require(composer.Stats().Scene == CtrSingleScreenScene::Menu, "frame 1 was not classified as a menu");
    Require(!composer.MapTouch(200.0F, 120.0F).has_value(), "a touch mapped before any frame was composed");

    // Frame 2.
    stream.Answers.clear();
    FeedFrame(stream, spec, 1);
    const auto batch = fixture.Queue->TakePendingBatch();
    const auto& stats = composer.Stats();
    Require(stats.Frames == 2U && stats.ComposedFrames == 1U, "frame 2 was not composed");
    // Right-eye draws are dropped.
    Require(stats.DroppedRightEyeDraws == 2U, "the two right-eye draws were not dropped");
    // The backdrop is hidden, the two buttons are drawn.
    Require(stats.HiddenDraws == 1U && stats.RelocatedDraws == 2U && stats.UnknownBoundsDraws == 0U,
            "the lower pass was not one hidden backdrop and two relocated elements");
    Require(batch.Draws.size() == 4U && batch.Draws[0].Id == 8U && batch.Draws[3].Id == 11U,
            "frame 2 must queue the left-eye draws and the two buttons");
    Require(!IsLowerDraw(batch.Draws[0]) && !IsLowerDraw(batch.Draws[1]) && IsLowerDraw(batch.Draws[2]) &&
                IsLowerDraw(batch.Draws[3]) && SpriteOf(batch.Draws[2]) == ButtonA &&
                SpriteOf(batch.Draws[3]) == ButtonB,
            "frame 2's draws are not in the guest's order");
    // Lower draws get the viewport of their placement; nothing else changes.
    Require(SameViewport(batch.Draws[2].State.Viewport, ExpectedViewport(CtrSingleScreenScene::Menu, ButtonA)) &&
                SameViewport(batch.Draws[3].State.Viewport, ExpectedViewport(CtrSingleScreenScene::Menu, ButtonB)),
            "a lower draw does not have the viewport of its placement");
    Require(batch.Draws[2].State.Viewport.CornerX == 0 && batch.Draws[2].State.Viewport.CornerY == 40 &&
                batch.Draws[2].State.Viewport.HalfWidth == 120.0F && batch.Draws[2].State.Viewport.HalfHeight == 160.0F,
            "the menu overlay viewport is not the lower viewport moved 40 target lines");
    Require(batch.Draws[2].Packet.Registers == MakeDraw(ButtonA, Pass::Lower).Registers,
            "a relocated draw's registers were changed");
    {
        Sm3dlPicaDecodedDrawState upper;
        Require(DecodeSm3dlPicaDrawState(MakeDraw(UpperQuad, Pass::Upper), upper), "synthetic draw does not decode");
        Require(SameViewport(batch.Draws[0].State.Viewport, upper.Viewport), "an upper draw's viewport was changed");
    }
    // The colour buffer is cleared once, before the left-eye pass; the fills
    // in front of the right-eye and lower passes keep only their depth half.
    Require(batch.MemoryFills.size() == 4U && ColorFills(batch) == 1U &&
                batch.MemoryFills[colorFirst ? 0U : 1U].StartPhysicalAddress == kPhysicalBase + kColorOffset &&
                batch.MemoryFills[0].BeforeDrawSubmissionId == 8U && batch.MemoryFills[2].BeforeDrawSubmissionId == 10U &&
                batch.MemoryFills[3].BeforeDrawSubmissionId == 10U,
            "the colour clears before the right-eye and lower passes were not removed");
    Require(!fixture.Queue->HasHeldColorFill(), "a colour clear is still held after the frame");
    // Every fill command still raises its interrupt, every command list too.
    Require(Interrupts(batch, Sm3dlPicaInterruptId::Psc0) == 3U && Interrupts(batch, Sm3dlPicaInterruptId::P3d) == 3U,
            "the guest does not get one PSC0 per fill command and one P3D per command list");
    if (!colorFirst) {
        // The removed clears carried the interrupt: it is queued on its own,
        // after the last draw submitted before the fill.
        Require(batch.Completions.size() == 5U && batch.Completions[1].Interrupt == Sm3dlPicaInterruptId::Psc0 &&
                    batch.Completions[1].AfterDrawSubmissionId == 9U &&
                    batch.Completions[3].Interrupt == Sm3dlPicaInterruptId::Psc0 &&
                    batch.Completions[3].AfterDrawSubmissionId == 9U,
                "the interrupts of the removed clears are not ordered after the left-eye pass");
    }
    // Only one transfer presents a composed frame: the first upper transfer,
    // in place of the lower one, after the lower draws. The two upper
    // transfers are withheld (a transfer of the target with later draws into
    // it would end the frame in the renderer); the guest gets their
    // interrupts from the GSP service, the composed one raises the lower
    // transfer's.
    Require(batch.DisplayTransfers.size() == 1U, "frame 2 must queue one transfer");
    const auto& composed = batch.DisplayTransfers[0];
    Require(composed.InputPhysicalAddress == kPhysicalBase + kColorOffset &&
                composed.OutputPhysicalAddress == kPhysicalBase + kLeftFramebufferOffsets[1] &&
                composed.Transfer.InputAddress == kGuestBase + kColorOffset &&
                composed.Transfer.OutputSize == kUpperTransferSize && composed.InputLineOffset == 0U &&
                composed.AfterDrawSubmissionId == 11U && composed.SignalInterrupt,
            "the lower transfer was not replaced by the first upper transfer after the lower draws");
    Require(stats.WithheldUpperTransfers == 2U && stats.ReleasedUpperTransfers == 0U && stats.LostUpperImages == 0U,
            "the two upper transfers were not withheld");
    Require(stream.Answers.size() == 6U && stream.Answers[1] == 0 && stream.Answers[3] == 0 &&
                stream.Answers[5] == 1,
            "the guest was not told the upper transfers ran on the CPU path and the lower one on the GPU");

    // Placements and the touch mapping.
    const auto placed = composer.LastPlacedElements();
    Require(placed.size() == 2U && Near(placed[0].Bounds.Left, 16.0F) && Near(placed[0].Bounds.Top, 88.0F) &&
                Near(placed[0].Bounds.Right, 304.0F) && Near(placed[0].Bounds.Bottom, 152.0F) &&
                Near(placed[1].Bounds.Left, 16.0F) && Near(placed[1].Bounds.Bottom, 224.0F) && placed[0].Rule.empty(),
            "the measured rectangles of the buttons are wrong");
    // Button A's centre (160, 120) is at the centre of the upper screen.
    const auto touch = composer.MapTouch(200.0F, 120.0F);
    Require(touch.has_value() && touch->first == 160U && touch->second == 120U,
            "a touch on button A does not map to its lower-screen position");
    // Button B (16-304, 160-224) is drawn 40 pixels to the right.
    const auto touchB = composer.MapTouch(81.0F, 171.0F);
    Require(touchB.has_value() && touchB->first == 41U && touchB->second == 171U,
            "a touch on button B does not map to its lower-screen position");
    Require(!composer.MapTouch(5.0F, 5.0F).has_value(), "a touch outside the overlay mapped to something");
    Require(!composer.MapTouch(300.0F, 30.0F).has_value(),
            "a touch over the hidden backdrop only mapped to something");
}

// --- in a level, then paused -------------------------------------------------------------
void TestCourseAndPauseScenes() {
    gSection = "course and pause scenes";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);
    FrameSpec course;
    course.LowerSprites = kCourseSprites;
    FeedFrame(stream, course, 0);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Stats().Scene == CtrSingleScreenScene::Course && composer.Scene() == CtrSingleScreenScene::Course,
            "the in-level lower screen was not recognized");
    // The pad shortcut of the SM3DL title profile taps the point the layout names.
    {
        const auto profile = Sm3dlTitleProfile(std::nullopt);
        const auto touchPoint = CtrCourseReserveItemTouchPoint();
        Require(static_cast<float>(profile.ReserveItemShortcut.TouchX) == touchPoint.X &&
                    static_cast<float>(profile.ReserveItemShortcut.TouchY) == touchPoint.Y,
                "the profile's reserve item shortcut and the layout's touch point differ");
    }

    FeedFrame(stream, course, 1);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        // Shown: Star Medals, lives, reserve box (level label is hidden during
        // gameplay in the 3D World HUD and shown on Pause instead). Hidden:
        // backdrop, strip background, level label, the box's touch caption,
        // both camera buttons.
        Require(composer.Stats().HiddenDraws == 6U && composer.Stats().RelocatedDraws == 3U,
                "the in-level layout did not hide six draws and relocate three");
        Require(batch.Draws.size() == 5U, "frame 2 must queue two upper and three lower draws");
        const std::array<uint32_t, 3> shown{StarMedals, Lives, ReserveBox};
        for (size_t index = 0; index < shown.size(); ++index) {
            const auto& draw = batch.Draws[2U + index];
            Require(SpriteOf(draw) == shown[index], "the in-level draws are not in the guest's order");
            Require(SameViewport(draw.State.Viewport, ExpectedViewport(CtrSingleScreenScene::Course, shown[index])),
                    "in-level sprite " + std::to_string(shown[index]) + " does not have its rule's viewport");
        }
        // Different rules give different viewports.
        Require(!SameViewport(batch.Draws[2].State.Viewport, batch.Draws[3].State.Viewport) &&
                    !SameViewport(batch.Draws[3].State.Viewport, batch.Draws[4].State.Viewport) &&
                    batch.Draws[4].State.Viewport.HalfHeight < 160.0F,
                "the in-level rules were not applied per region");
        const auto placed = composer.LastPlacedElements();
        Require(placed.size() == 3U && placed[0].Rule == "star_medals" && placed[1].Rule == "lives" &&
                    placed[2].Rule == "reserve_item",
                "the placed elements do not carry their rule names");
        // A touch on the small reserve item reaches the game's touch point.
        const auto touchPoint = CtrCourseReserveItemTouchPoint();
        const auto upper = CtrLowerToUpper(placed[2].Viewport, touchPoint);
        const auto touch = composer.MapTouch(upper.X, upper.Y);
        Require(touch.has_value() && std::abs(static_cast<int>(touch->first) - 160) <= 1 &&
                    std::abs(static_cast<int>(touch->second) - 131) <= 1,
                "a touch on the relocated reserve item does not map to (160, 131)");
        // Where a camera button would have been in a 1:1 overlay: nothing.
        Require(!composer.MapTouch(60.0F, 200.0F).has_value(), "a hidden camera button can be touched");
        // Where no piece is drawn, a touch inside a rule's placed region
        // still reaches the lower screen: the Star Medals region (105-213 x 0-43)
        // outside its drawn medals (112-205 x 6-38).
        {
            const CtrSingleScreenRegionRule* medalsRule = nullptr;
            for (const auto& rule : CtrSingleScreenLayoutFor(CtrSingleScreenScene::Course).Regions)
                if (rule.Name == "star_medals") medalsRule = &rule;
            Require(medalsRule != nullptr && !medalsRule->Placement.Hidden, "the course scene has no star medals rule");
            const auto corner =
                CtrLowerToUpper(CtrSingleScreenViewportFor(medalsRule->Placement), CtrScreenPoint{210.0F, 40.0F});
            const auto touchCorner = composer.MapTouch(corner.X, corner.Y);
            Require(touchCorner.has_value() && std::abs(static_cast<int>(touchCorner->first) - 210) <= 1 &&
                        std::abs(static_cast<int>(touchCorner->second) - 40) <= 1,
                    "a touch in a rule's region outside its drawn piece does not reach the lower screen");
        }
    }

    // The pause menu opens. Its first frame is still laid out as a level (the
    // scene comes from the previous frame): the in-level part is shown as
    // before, the panel's second backdrop and its three rows are hidden.
    FrameSpec pause;
    pause.LowerSprites = kPauseSprites;
    const uint64_t hiddenBefore = composer.Stats().HiddenDraws;
    FeedFrame(stream, pause, 2);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 5U && composer.Stats().HiddenDraws == hiddenBefore + 10U,
                "the pause menu's first frame was not laid out with the previous scene");
        Require(composer.Stats().Scene == CtrSingleScreenScene::Pause && composer.Scene() == CtrSingleScreenScene::Pause,
                "the pause menu was not recognized");
    }
    FeedFrame(stream, pause, 3);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        // Shown: the three status elements (level label centred top, Star Medals
        // & dynamically left-aligned Lives on the left stack) and the three rows
        // (drawn after the panel's backdrop). The reserve item, its caption and
        // the camera buttons under the panel are hidden.
        Require(batch.Draws.size() == 8U, "the pause frame must show three status elements and three rows");
        const std::array<uint32_t, 6> shown{LevelLabel, StarMedals, Lives, PauseRow1, PauseRow2, PauseRow3};
        for (size_t index = 0; index < shown.size(); ++index) {
            const auto& draw = batch.Draws[2U + index];
            Require(SpriteOf(draw) == shown[index], "the pause draws are not in the guest's order");
            if (shown[index] == Lives) {
                // Lives dynamically left-aligned to kSprites[Lives].Left (220) -> lands flush at x = 16.
                const auto leftTop = CtrLowerToUpper(
                    CtrSingleScreenViewport{draw.State.Viewport.HalfWidth, draw.State.Viewport.HalfHeight,
                                            draw.State.Viewport.CornerX, draw.State.Viewport.CornerY,
                                            draw.State.Viewport.HalfHeight / kCtrLowerTargetHalfHeight},
                    CtrScreenPoint{kSprites[Lives].Left, kSprites[Lives].Top});
                Require(Near(leftTop.X, 16.0F, 1.5F),
                        "pause lives were not dynamically left-aligned to the left HUD margin");
                continue;
            }
            const bool row = index >= 3U;
            const auto expected = ExpectedViewport(CtrSingleScreenScene::Pause, shown[index], row ? 2 : 0);
            Require(SameViewport(draw.State.Viewport, expected),
                    "pause sprite " + std::to_string(shown[index]) + " does not have its rule's viewport");
        }
        Require(batch.Draws[5].State.Viewport.HalfHeight < 160.0F, "the pause rows were not made smaller");
        // Middle row, centre: lower (160, 136) lands on upper (200, 137.5).
        const auto touch = composer.MapTouch(200.0F, 137.5F);
        // The viewport corner is rounded to whole pixels: within 2 lower pixels.
        Require(touch.has_value() && std::abs(static_cast<int>(touch->first) - 160) <= 2 &&
                    std::abs(static_cast<int>(touch->second) - 136) <= 2,
                "a touch on a pause button does not map back");
        // Below the panel (it ends at upper y 191): nothing, the reserve item
        // under it is hidden.
        Require(!composer.MapTouch(200.0F, 228.0F).has_value(),
                "the hidden reserve item can be touched below the pause panel");
    }
}

// The upper screen's closing circle (a death, a level's start): a lower piece
// placed on the picture is left out while its middle is outside the circle.
void TestUpperIrisHidesLowerPieces() {
    gSection = "upper iris";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);
    FrameSpec course;
    course.LowerSprites = kCourseSprites;
    FeedFrame(stream, course, 0);
    (void)fixture.Queue->TakePendingBatch();
    FeedFrame(stream, course, 1);
    Require(fixture.Queue->TakePendingBatch().Draws.size() == 5U, "the level frame does not show three lower pieces");
    const auto lowerSprites = [](const Sm3dlPicaSubmissionBatch& batch) {
        std::vector<uint32_t> sprites;
        for (const auto& draw : batch.Draws) {
            const uint32_t sprite = SpriteOf(draw);
            if (sprite != UpperQuad && sprite != IrisLeft) sprites.push_back(sprite);
        }
        return sprites;
    };
    // A hole wider than the screen (the circle begins to close): all three visible pieces.
    FrameSpec iris = course;
    iris.IrisHoleHalf = 582.0F;
    uint64_t hidden = composer.Stats().HiddenDraws;
    FeedFrame(stream, iris, 2);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(lowerSprites(batch) == std::vector<uint32_t>{StarMedals, Lives, ReserveBox},
                "a circle wider than the screen left a lower piece out");
        Require(composer.Stats().HiddenDraws == hidden + 6U, "a circle wider than the screen changed the hidden count");
    }
    // Radius 185 about the middle: Star Medals (upper-right row 2, closer to
    // centre than top-left Lives and bottom-left ReserveBox) is inside;
    // top-left Lives and bottom-left ReserveBox are in the corners and left out.
    iris.IrisHoleHalf = 185.0F;
    hidden = composer.Stats().HiddenDraws;
    FeedFrame(stream, iris, 3);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(lowerSprites(batch) == std::vector<uint32_t>{StarMedals},
                "with a circle of radius 185 the corner pieces were not left out");
        Require(composer.Stats().HiddenDraws == hidden + 8U, "the pieces outside the circle were not counted as hidden");
    }
    // Radius 60: nothing of the lower screen is inside.
    iris.IrisHoleHalf = 60.0F;
    FeedFrame(stream, iris, 4);
    Require(lowerSprites(fixture.Queue->TakePendingBatch()).empty(), "a piece outside a small circle is drawn");
    // The same draw with quads 300 pixels wider than the hole on each side
    // is not the game's circle: nothing is left out.
    iris.IrisMargin = 300.0F;
    FeedFrame(stream, iris, 5);
    Require(lowerSprites(fixture.Queue->TakePendingBatch()) ==
                std::vector<uint32_t>{StarMedals, Lives, ReserveBox},
            "a 24-vertex draw without the circle's margin was taken for the circle");
    iris.IrisMargin = 405.5F;
    // The frame after the circle's last draw: every piece is back.
    FeedFrame(stream, course, 6);
    Require(lowerSprites(fixture.Queue->TakePendingBatch()) ==
                std::vector<uint32_t>{StarMedals, Lives, ReserveBox},
            "the pieces did not come back after the circle");
}

// A large 2D draw of the upper pass wholly far outside the view (the title's
// parked panes) is measured from one vertex in six; the same draw with one
// pane in the view is measured in full and keeps its flat rows.
void TestFarOutsideUpperDraws() {
    gSection = "far outside upper draws";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);
    uint32_t vertexCount = 72U;
    const auto farDraw = [&vertexCount](bool onePaneInView) {
        Sm3dlPicaDrawPacket packet = MakeDraw(Far0, Pass::Upper);
        packet.Registers[0x228] = vertexCount;
        if (onePaneInView) {
            // Pane 3 (vertices 18 to 23) in the view: its vertex 18 is one
            // of the samples, so the draw is measured in full.
            packet.VertexShader.FloatUniforms[kSpriteUniformBase + Far3] = {100.0F, 60.0F, 80.0F, 40.0F};
        }
        return packet;
    };
    FrameSpec menu;
    menu.LowerSprites = kMenuSprites;
    FeedFrame(stream, menu, 0);
    (void)fixture.Queue->TakePendingBatch();
    const auto feed = [&](bool onePaneInView, unsigned frame) {
        stream.Fill();
        stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        stream.Draw(farDraw(onePaneInView));
        stream.Interrupt();
        stream.Transfer(kColorOffset, kLeftFramebufferOffsets[frame & 1U], kUpperTransferSize);
        stream.Fill();
        for (const uint32_t sprite : kMenuSprites) stream.Draw(MakeDraw(sprite, Pass::Lower));
        stream.Interrupt();
        stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
        (void)fixture.Queue->TakePendingBatch();
    };
    const uint64_t sampledBefore = composer.FarSampledDraws();
    feed(false, 1);
    Require(composer.FarSampledDraws() == sampledBefore + 1U, "a 72-vertex draw far outside the view was measured in full");
    const uint64_t sampledAfterFar = composer.FarSampledDraws();
    feed(true, 2);
    Require(composer.FarSampledDraws() == sampledAfterFar,
            "a 72-vertex draw with one pane in the view was taken as far outside");
    // A smaller draw (36 vertices, through the measurement memo): the same
    // test on a memo miss, and the far result is not kept in the memo.
    vertexCount = 36U;
    feed(false, 3);
    Require(composer.FarSampledDraws() == sampledAfterFar + 1U, "a 36-vertex draw far outside the view was measured in full");
    feed(false, 4);
    Require(composer.FarSampledDraws() == sampledAfterFar + 2U, "a far 36-vertex draw was answered from the memo");
    feed(true, 5);
    Require(composer.FarSampledDraws() == sampledAfterFar + 2U,
            "a 36-vertex draw with one pane in the view was taken as far outside");

    // Non-TriangleList topology (TriangleStrip): must not take the far-outside
    // sample shortcut because vertices between sampled indices can form visible triangles.
    {
        Sm3dlPicaDrawPacket strip = MakeDraw(Far0, Pass::Upper);
        strip.Registers[0x228] = 72U;
        strip.Registers[0x25E] = 1U << 8U; // TriangleStrip
        const uint64_t before = composer.FarSampledDraws();
        stream.Fill();
        stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        stream.Draw(strip);
        stream.Interrupt();
        stream.Transfer(kColorOffset, kLeftFramebufferOffsets[0], kUpperTransferSize);
        stream.Fill();
        for (const uint32_t sprite : kMenuSprites) stream.Draw(MakeDraw(sprite, Pass::Lower));
        stream.Interrupt();
        stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.FarSampledDraws() == before,
                "a TriangleStrip draw was taken as far outside from strided samples");
    }

    // Perspective draw (w != 1): must not take the far-outside sample shortcut.
    {
        Sm3dlPicaDrawPacket persp = MakeDraw(Far0, Pass::Upper);
        persp.Registers[0x228] = 72U;
        persp.VertexShader.FloatUniforms[2][3] = 0.01F; // clip.w = 0.01 -> perspective
        const uint64_t before = composer.FarSampledDraws();
        stream.Fill();
        stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        stream.Draw(persp);
        stream.Interrupt();
        stream.Transfer(kColorOffset, kLeftFramebufferOffsets[1], kUpperTransferSize);
        stream.Fill();
        for (const uint32_t sprite : kMenuSprites) stream.Draw(MakeDraw(sprite, Pass::Lower));
        stream.Interrupt();
        stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.FarSampledDraws() == before,
                "a perspective draw (w != 1) was taken as far outside from strided samples");
    }

    // TriangleList whose vertex count is not a multiple of 6 (15 vertices = 5 triangles):
    // triangle 1 (indices 3..5) lies in view while indices 0..2, 6..14 lie far outside.
    // Stride 6 (0, 6, 12, 14) would miss triangle 1; stride 3 catches index 3.
    {
        constexpr uint32_t kIndexOffset = kTextureOffset + 256U;
        std::array<uint16_t, 15> indices{};
        for (size_t i = 0; i < indices.size(); ++i) {
            indices[i] = static_cast<uint16_t>(Far0 * 6U + (i % 6U));
        }
        indices[3] = static_cast<uint16_t>(UpperQuad * 6U + 0U);
        indices[4] = static_cast<uint16_t>(UpperQuad * 6U + 1U);
        indices[5] = static_cast<uint16_t>(UpperQuad * 6U + 2U);
        Require(fixture.Memory.WriteBytes(
                    kGuestBase + kIndexOffset,
                    {reinterpret_cast<const uint8_t*>(indices.data()), indices.size() * sizeof(uint16_t)}),
                "cannot write odd-triangle index buffer");
        Sm3dlPicaDrawPacket oddTri = MakeDraw(Far0, Pass::Upper);
        oddTri.Indexed = true;
        oddTri.Registers[0x227] = 0x80000000U | kIndexOffset;
        oddTri.Registers[0x228] = 15U;
        oddTri.Registers[0x22A] = 0U;
        const uint64_t before = composer.FarSampledDraws();
        stream.Fill();
        stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        stream.Draw(oddTri);
        stream.Interrupt();
        stream.Transfer(kColorOffset, kLeftFramebufferOffsets[0], kUpperTransferSize);
        stream.Fill();
        for (const uint32_t sprite : kMenuSprites) stream.Draw(MakeDraw(sprite, Pass::Lower));
        stream.Interrupt();
        stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.FarSampledDraws() == before,
                "a 15-vertex TriangleList with an in-view odd triangle (3..5) was taken as far outside");
    }

    // B09: Topology 3 (GeometryShader) with GeometryShaderEnabled == false
    // (register 0x229 != 2) is assembled as independent TRIANGLES by every
    // backend, so title layout panes parked far outside must take the fast path
    // (both 72-vertex and non-6-multiple 75-vertex draws, and memo-miss 36-vertex
    // draws), while an in-view pane or an active geometry shader (0x229 == 2)
    // must still measure in full.
    {
        const auto feedSingleUpper = [&](const Sm3dlPicaDrawPacket& upperDraw, unsigned frame) {
            stream.Fill();
            stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
            stream.Draw(upperDraw);
            stream.Interrupt();
            stream.Transfer(kColorOffset, kLeftFramebufferOffsets[frame & 1U], kUpperTransferSize);
            stream.Fill();
            for (const uint32_t sprite : kMenuSprites) stream.Draw(MakeDraw(sprite, Pass::Lower));
            stream.Interrupt();
            stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
            (void)fixture.Queue->TakePendingBatch();
        };

        for (const uint32_t count : {72U, 69U, 36U}) {
            Sm3dlPicaDrawPacket gsTopo = MakeDraw(Far0, Pass::Upper);
            gsTopo.Registers[0x228] = count;
            gsTopo.Registers[0x25E] = 3U << 8U; // GeometryShader topology
            gsTopo.Registers[0x229] = 0U;       // GeometryShaderEnabled == false
            const uint64_t before = composer.FarSampledDraws();
            feedSingleUpper(gsTopo, count & 1U);
            Require(composer.FarSampledDraws() == before + 1U,
                    "a far-outside topology-3 draw without a geometry shader did not take the fast path");
        }

        // Indexed 75-vertex (non-6-multiple) topology-3 draw far outside -> fast path.
        {
            constexpr uint32_t kIndexOffset = kTextureOffset + 512U;
            std::array<uint16_t, 75> indices{};
            for (size_t i = 0; i < indices.size(); ++i) {
                indices[i] = static_cast<uint16_t>(Far0 * 6U + (i % 6U));
            }
            Require(fixture.Memory.WriteBytes(
                        kGuestBase + kIndexOffset,
                        {reinterpret_cast<const uint8_t*>(indices.data()), indices.size() * sizeof(uint16_t)}),
                    "cannot write 75-vertex topology-3 index buffer");
            Sm3dlPicaDrawPacket gs75 = MakeDraw(Far0, Pass::Upper);
            gs75.Indexed = true;
            gs75.Registers[0x227] = 0x80000000U | kIndexOffset;
            gs75.Registers[0x228] = 75U;
            gs75.Registers[0x22A] = 0U;
            gs75.Registers[0x25E] = 3U << 8U;
            gs75.Registers[0x229] = 0U;
            const uint64_t before = composer.FarSampledDraws();
            feedSingleUpper(gs75, 0U);
            Require(composer.FarSampledDraws() == before + 1U,
                    "an indexed 75-vertex far-outside topology-3 draw did not take the fast path");
        }

        // Topology 3 with one pane in view: must fall back to full measuring.
        {
            Sm3dlPicaDrawPacket gsInView = MakeDraw(Far0, Pass::Upper);
            gsInView.Registers[0x228] = 72U;
            gsInView.Registers[0x25E] = 3U << 8U;
            gsInView.Registers[0x229] = 0U;
            gsInView.VertexShader.FloatUniforms[kSpriteUniformBase + Far3] = {100.0F, 60.0F, 80.0F, 40.0F};
            const uint64_t before = composer.FarSampledDraws();
            feedSingleUpper(gsInView, 0U);
            Require(composer.FarSampledDraws() == before,
                    "a topology-3 draw with an in-view pane was taken as far outside");
        }

        // Topology 3 with GeometryShaderEnabled == true (0x229 == 2): must fall back.
        {
            Sm3dlPicaDrawPacket gsActive = MakeDraw(Far0, Pass::Upper);
            gsActive.Registers[0x228] = 72U;
            gsActive.Registers[0x25E] = 3U << 8U;
            gsActive.Registers[0x229] = 2U; // GeometryShaderEnabled == true
            const uint64_t before = composer.FarSampledDraws();
            feedSingleUpper(gsActive, 1U);
            Require(composer.FarSampledDraws() == before,
                    "a draw with GeometryShaderEnabled == true took the far-outside sample shortcut");
        }
    }

    // Orthographic 3D-scene projection shader (c86+, >12 vertices, e.g. SM3DL
    // TitleStage warmup draws): must bypass MeasureNdc completely (0 CPU vertex
    // evaluations) and widen c87 directly when widescreen is active, while
    // <=12-vertex quads still take the normal 2D measurement path.
    {
        Fixture orthoFixture;
        auto& orthoComposer = *orthoFixture.Composer;
        orthoComposer.SetWidescreenFactor(16.0F / 15.0F);
        Stream orthoStream(orthoComposer);
        FrameSpec menuSpec;
        menuSpec.LowerSprites = kMenuSprites;
        FeedFrame(orthoStream, menuSpec, 0U);
        (void)orthoFixture.Queue->TakePendingBatch();

        const auto makeOrtho3dPacket = [](uint32_t vertexCount) {
            Sm3dlPicaDrawPacket pkt = MakePerspectiveUpperDraw({0.0F, 0.0F, 400.0F, 240.0F}, 2.0F);
            pkt.VertexShader.FloatUniforms[86U] = {1.0F, 0.0F, 0.0F, 1000.0F};
            pkt.VertexShader.FloatUniforms[87U] = {0.0F, 2.0F, 0.0F, 1000.0F};
            pkt.VertexShader.FloatUniforms[88U] = {0.0F, 0.0F, 1.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[89U] = {0.0F, 0.0F, 0.0F, 1.0F}; // orthographic (w = 1)
            pkt.Registers[0x228] = vertexCount;
            return pkt;
        };

        const uint64_t evalBefore = CtrSingleScreenMeasureTestHook::MeasureEvaluations(orthoComposer);
        const uint64_t farBefore = orthoComposer.FarSampledDraws();
        orthoStream.Fill();
        orthoStream.Draw(makeOrtho3dPacket(72U));
        orthoStream.Interrupt();
        orthoStream.Transfer(kColorOffset, kLeftFramebufferOffsets[1], kUpperTransferSize);
        orthoStream.Fill();
        for (const uint32_t sprite : kMenuSprites) orthoStream.Draw(MakeDraw(sprite, Pass::Lower));
        orthoStream.Interrupt();
        orthoStream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
        const auto batch = orthoFixture.Queue->TakePendingBatch();
        Require(CtrSingleScreenMeasureTestHook::MeasureEvaluations(orthoComposer) == evalBefore,
                "orthographic 3D-shader draw (>12 vertices) must not evaluate vertices on CPU");
        Require(orthoComposer.FarSampledDraws() == farBefore,
                "orthographic 3D-shader draw (>12 vertices) must not enter MeasureNdc far probe");
        Require(!batch.Draws.empty() && batch.Draws[0].State.Viewport.WidePlacement == 1U &&
                    std::fabs(batch.Draws[0].Packet.VertexShader.FloatUniforms[87U][1] - 2.0F * 15.0F / 16.0F) < 1e-4F,
                "orthographic 3D-shader draw (>12 vertices) must widen c87 by 1/wideFactor");

        // Small <=12-vertex orthographic c86 quad still goes through 2D measurement.
        const uint64_t evalBeforeSmall = CtrSingleScreenMeasureTestHook::MeasureEvaluations(orthoComposer);
        orthoStream.Fill();
        orthoStream.Draw(makeOrtho3dPacket(6U));
        orthoStream.Interrupt();
        orthoStream.Transfer(kColorOffset, kLeftFramebufferOffsets[0], kUpperTransferSize);
        orthoStream.Fill();
        for (const uint32_t sprite : kMenuSprites) orthoStream.Draw(MakeDraw(sprite, Pass::Lower));
        orthoStream.Interrupt();
        orthoStream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
        (void)orthoFixture.Queue->TakePendingBatch();
        Require(CtrSingleScreenMeasureTestHook::MeasureEvaluations(orthoComposer) > evalBeforeSmall,
                "small <=12-vertex orthographic c86 quad should still measure through the 2D path");
    }
}

// The upper screen's PAUSE title: moved up by the pause scene's rule once the
// scene is known, and only then.
void TestPauseTitleMoves() {
    gSection = "pause title";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);
    Sm3dlPicaDecodedDrawState original;
    Require(DecodeSm3dlPicaDrawState(MakeDraw(PauseTitle, Pass::Upper), original), "synthetic draw does not decode");
    const auto titleViewport = [&](const Sm3dlPicaSubmissionBatch& batch) {
        for (const auto& draw : batch.Draws) {
            if (SpriteOf(draw) == PauseTitle) return draw.State.Viewport;
        }
        Require(false, "the title draw is not in the batch");
        return Sm3dlPicaViewportState{};
    };
    FrameSpec course;
    course.LowerSprites = kCourseSprites;
    course.UpperSprites = {PauseTitle};
    FeedFrame(stream, course, 0);
    (void)fixture.Queue->TakePendingBatch();
    // In a level a piece in the middle of the upper screen stays.
    FeedFrame(stream, course, 1);
    Require(SameViewport(titleViewport(fixture.Queue->TakePendingBatch()), original.Viewport),
            "an upper piece moved in a level");
    Require(composer.Stats().MovedUpperDraws == 0U, "an upper draw was counted as moved in a level");
    FrameSpec pause;
    pause.LowerSprites = kPauseSprites;
    pause.UpperSprites = {PauseTitle};
    // The first paused frame is laid out as a level.
    FeedFrame(stream, pause, 2);
    Require(SameViewport(titleViewport(fixture.Queue->TakePendingBatch()), original.Viewport),
            "the title moved before the pause scene was known");
    const auto expectedPlacement = PlaceCtrUpperScreenElement(
        CtrSingleScreenScene::Pause, {137.0F, 105.0F, 265.0F, 135.0F});
    const auto expectedSpec = CtrUpperScreenViewportFor(expectedPlacement);
    Sm3dlPicaViewportState expectedPauseTitleViewport = original.Viewport;
    expectedPauseTitleViewport.HalfWidth = expectedSpec.HalfWidth;
    expectedPauseTitleViewport.HalfHeight = expectedSpec.HalfHeight;
    expectedPauseTitleViewport.CornerX = expectedSpec.CornerX;
    expectedPauseTitleViewport.CornerY = expectedSpec.CornerY;
    FeedFrame(stream, pause, 3);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        const auto moved = titleViewport(batch);
        Require(composer.Stats().MovedUpperDraws == 1U, "the title was not counted as moved (once: the left eye)");
        Require(SameViewport(moved, expectedPauseTitleViewport),
                "the PAUSE title did not take the scaled upper-screen placement");
        // The full-screen draws of the pass stay first, followed by the
        // hoisted dark dim scrim right before the PAUSE title.
        Sm3dlPicaDecodedDrawState quad;
        Require(DecodeSm3dlPicaDrawState(MakeDraw(UpperQuad, Pass::Upper), quad), "synthetic draw does not decode");
        Require(SpriteOf(batch.Draws[0]) == UpperQuad && SameViewport(batch.Draws[0].State.Viewport, quad.Viewport),
                "a full-screen upper draw moved with the title");
        Require(batch.Draws.size() >= 4U && SpriteOf(batch.Draws[2]) == Backdrop &&
                    SpriteOf(batch.Draws[3]) == PauseTitle &&
                    batch.Draws[2].State.OutputMerger.Blend.Enabled &&
                    batch.Draws[2].State.OutputMerger.Blend.SourceColor == Sm3dlPicaBlendFactor::Zero &&
                    batch.Draws[2].State.OutputMerger.Blend.DestinationColor == Sm3dlPicaBlendFactor::ConstantColor &&
                    !batch.Draws[2].State.OutputMerger.Depth.TestEnabled,
                "the Pause Layer-2 backdrop was not hoisted as a dim scrim before PAUSE");
    }
    // A message window opens over the pause menu (Quit / Select Course): the
    // lower screen is the window scene, and the PAUSE title is hidden so it
    // cannot bleed through while the modal fades in or out.
    FrameSpec window = pause;
    window.LowerSprites.push_back(Backdrop);
    window.LowerSprites.push_back(WindowFrame);
    FeedFrame(stream, window, 4);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Window, "a window over the pause menu was not recognized");
    FeedFrame(stream, window, 5);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        // Of the lower screen only the window's frame is drawn, PAUSE title is
        // hidden behind the modal, and the hoisted pause dim scrim stays steady
        // instead of dropping out and flashing when entering Select Course / Quit.
        size_t lowerDraws = 0;
        size_t scrimDraws = 0;
        for (const auto& draw : batch.Draws) {
            const uint32_t sprite = SpriteOf(draw);
            Require(sprite != PauseTitle, "the PAUSE title was not hidden behind a message window");
            if (sprite == Backdrop) {
                Require(draw.State.OutputMerger.Blend.Enabled &&
                            draw.State.OutputMerger.Blend.SourceColor == Sm3dlPicaBlendFactor::Zero &&
                            draw.State.OutputMerger.Blend.DestinationColor == Sm3dlPicaBlendFactor::ConstantColor &&
                            !draw.State.OutputMerger.Depth.TestEnabled,
                        "only the hoisted pause dim scrim backdrop should appear behind a message window");
                ++scrimDraws;
            } else if (sprite != UpperQuad) {
                Require(sprite == WindowFrame, "something under the message window is drawn");
                ++lowerDraws;
            }
        }
        Require(lowerDraws == 1U, "the message window's frame is not drawn once");
        Require(scrimDraws == 1U, "the pause dim scrim must stay steady across Pause -> Window transitions");
    }
    // Cancelling the window back to Pause restores the moved PAUSE title.
    FeedFrame(stream, pause, 6);
    (void)fixture.Queue->TakePendingBatch();
    FeedFrame(stream, pause, 7);
    Require(SameViewport(titleViewport(fixture.Queue->TakePendingBatch()), expectedPauseTitleViewport),
            "the PAUSE title did not return to its moved pause place after the window closed");
    // Back in the level: the frame after the scene changed, the title stays.
    FeedFrame(stream, course, 8);
    (void)fixture.Queue->TakePendingBatch();
    FeedFrame(stream, course, 9);
    Require(SameViewport(titleViewport(fixture.Queue->TakePendingBatch()), original.Viewport),
            "an upper piece still moves after the pause menu closed");
}

void TestForcedScene() {
    gSection = "forced scene";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    composer.SetForcedScene(CtrSingleScreenScene::Menu);
    Stream stream(composer);
    FrameSpec course;
    course.LowerSprites = kCourseSprites;
    FeedFrame(stream, course, 0);
    FeedFrame(stream, course, 1);
    const auto batch = fixture.Queue->TakePendingBatch();
    Require(composer.Stats().Scene == CtrSingleScreenScene::Menu, "the forced scene was not used");
    // The menu layout is the whole lower screen as an overlay: only the
    // backdrop is hidden.
    Require(composer.Stats().HiddenDraws == 1U && composer.Stats().RelocatedDraws == 8U,
            "the forced scene's layout was not applied");
    composer.SetForcedScene(std::nullopt);
    FeedFrame(stream, course, 2);
    Require(composer.Stats().Scene == CtrSingleScreenScene::Course, "clearing the forced scene did not restore classification");
    (void)batch;
}

void TestKeepRightEye() {
    gSection = "keep right eye";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    composer.SetDropRightEye(false);
    Stream stream(composer);
    FrameSpec spec;
    spec.LowerSprites = kMenuSprites;
    FeedFrame(stream, spec, 0);
    (void)fixture.Queue->TakePendingBatch();
    FeedFrame(stream, spec, 1);
    const auto batch = fixture.Queue->TakePendingBatch();
    Require(composer.Stats().DroppedRightEyeDraws == 0U && batch.Draws.size() == 6U,
            "right-eye draws were dropped although the option is off");
    // Both eye passes are cleared; only the lower pass keeps the image.
    Require(ColorFills(batch) == 2U && batch.MemoryFills.size() == 5U, "the right-eye pass was not cleared");
    Require(composer.Stats().ComposedFrames == 1U && batch.DisplayTransfers.size() == 1U &&
                batch.DisplayTransfers[0].OutputPhysicalAddress == kPhysicalBase + kLeftFramebufferOffsets[1] &&
                composer.Stats().WithheldUpperTransfers == 2U,
            "the frame was not composed onto the left-eye framebuffer");
}

void TestOneUpperPass() {
    gSection = "one upper pass per frame";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);
    FrameSpec spec;
    spec.LowerSprites = kMenuSprites;
    spec.RightEye = false;
    FeedFrame(stream, spec, 0);
    (void)fixture.Queue->TakePendingBatch();
    FeedFrame(stream, spec, 1);
    const auto batch = fixture.Queue->TakePendingBatch();
    Require(composer.Stats().ComposedFrames == 1U && composer.Stats().DroppedRightEyeDraws == 0U &&
                batch.Draws.size() == 4U && ColorFills(batch) == 1U && batch.MemoryFills.size() == 3U &&
                batch.DisplayTransfers.size() == 1U &&
                batch.DisplayTransfers[0].OutputPhysicalAddress == kPhysicalBase + kLeftFramebufferOffsets[1],
            "a frame with one upper pass was not composed");
}

void TestUpperPassCountChanges() {
    gSection = "two upper passes, then one";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);
    FrameSpec two;
    two.LowerSprites = kMenuSprites;
    FeedFrame(stream, two, 0);
    FeedFrame(stream, two, 1);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Stats().ComposedFrames == 1U && composer.Stats().DroppedRightEyeDraws == 2U, "setup failed");
    // The right eye was expected after the first transfer; the lower pass
    // came instead. Its draws show it, and the frame is composed at once.
    FrameSpec one = two;
    one.RightEye = false;
    FeedFrame(stream, one, 2);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(composer.Stats().ComposedFrames == 2U && composer.Stats().DroppedRightEyeDraws == 2U &&
                    composer.Stats().MissedLowerPasses == 0U,
                "the frame without a right-eye pass was not composed");
        Require(batch.Draws.size() == 4U && ColorFills(batch) == 1U && batch.DisplayTransfers.size() == 1U &&
                    batch.DisplayTransfers[0].OutputPhysicalAddress == kPhysicalBase + kLeftFramebufferOffsets[0],
                "the frame without a right-eye pass has the wrong shape");
    }
    FeedFrame(stream, one, 3);
    (void)fixture.Queue->TakePendingBatch();
    // Back to two passes. The second upper pass arrives where the lower one
    // was expected: it is cleared and drawn, it is not taken for a new frame
    // (it writes to the right-eye framebuffer), and the frame is not composed.
    // The first upper transfer had been withheld; it is submitted when the
    // second pass's first draw shows the mistake, before the clear that is put
    // back, so it still copies the first pass's image. It raises no interrupt:
    // the guest had that one when the transfer was withheld.
    FeedFrame(stream, two, 4);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(composer.Stats().ComposedFrames == 3U && composer.Stats().MissedLowerPasses == 1U &&
                    composer.Stats().Resets == 0U && composer.Stats().ReleasedUpperTransfers == 1U &&
                    composer.Stats().LostUpperImages == 0U,
                "the frame that grew a second upper pass was composed or taken for two frames");
        Require(batch.Draws.size() == 7U && ColorFills(batch) == 3U && batch.MemoryFills.size() == 6U &&
                    batch.DisplayTransfers.size() == 2U &&
                    batch.DisplayTransfers[0].OutputPhysicalAddress == kPhysicalBase + kLeftFramebufferOffsets[0] &&
                    batch.DisplayTransfers[1].OutputPhysicalAddress == kPhysicalBase + kRightFramebufferOffsets[0],
                "the frame that grew a second upper pass did not go through as the title sent it");
        Require(batch.DisplayTransfers[0].AfterDrawSubmissionId == batch.Draws[1].Id &&
                    !batch.DisplayTransfers[0].SignalInterrupt && batch.DisplayTransfers[1].SignalInterrupt,
                "the released transfer is not after the first pass, or raises a second interrupt");
        // Second fill command: its depth half was queued at once, its colour
        // half put back when the pass turned out to be an upper one.
        Require(batch.MemoryFills[2].StartPhysicalAddress == kPhysicalBase + kDepthOffset &&
                    batch.MemoryFills[3].StartPhysicalAddress == kPhysicalBase + kColorOffset &&
                    batch.MemoryFills[3].BeforeDrawSubmissionId == batch.Draws[2].Id &&
                    batch.MemoryFills[3].BeforeDrawSubmissionId == batch.DisplayTransfers[0].AfterDrawSubmissionId + 1U,
                "the put-back clear is not between the released transfer and the second pass");
    }
    FeedFrame(stream, two, 5);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(composer.Stats().ComposedFrames == 4U && composer.Stats().DroppedRightEyeDraws == 4U &&
                    composer.Stats().Resets == 0U && batch.DisplayTransfers.size() == 1U &&
                    batch.DisplayTransfers[0].OutputPhysicalAddress == kPhysicalBase + kLeftFramebufferOffsets[1],
                "the composer did not follow the upper pass count back to two");
    }
}

// --- lower passes stop arriving ---------------------------------------------------------
void TestLowerPassesStop() {
    gSection = "lower passes stop";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);
    FrameSpec full;
    full.LowerSprites = kMenuSprites;
    FeedFrame(stream, full, 0);
    FeedFrame(stream, full, 1);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.MapTouch(200.0F, 120.0F).has_value(), "setup failed");

    FrameSpec upperOnly;
    upperOnly.LowerPass = false;
    // Frame A: the frame before had a lower pass, so only the right eye is
    // predicted here. Both upper transfers are withheld for the lower pass.
    FeedFrame(stream, upperOnly, 2);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 2U && ColorFills(batch) == 1U && batch.MemoryFills.size() == 3U &&
                    batch.DisplayTransfers.empty() && composer.Stats().MissedLowerPasses == 0U,
                "the first frame without a lower pass has the wrong shape");
    }
    // Frames B and C: the clear in front of the left-eye pass was held for a
    // lower pass that did not come. It must be back in front of the first
    // draw, without a second interrupt; the previous frame's withheld transfer
    // is submitted before it (silent, after that frame's last draw).
    for (unsigned frame = 3; frame <= 4; ++frame) {
        FeedFrame(stream, upperOnly, frame);
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 2U && batch.MemoryFills.size() == 3U && ColorFills(batch) == 1U,
                "a frame without a lower pass lost or gained a clear");
        Require(batch.DisplayTransfers.size() == 1U &&
                    batch.DisplayTransfers[0].OutputPhysicalAddress ==
                        kPhysicalBase + kLeftFramebufferOffsets[(frame - 1U) & 1U] &&
                    batch.DisplayTransfers[0].AfterDrawSubmissionId + 1U == batch.Draws[0].Id &&
                    !batch.DisplayTransfers[0].SignalInterrupt,
                "the previous frame's image was not submitted when its lower pass did not come");
        const auto& restored = batch.MemoryFills[1];
        Require(restored.StartPhysicalAddress == kPhysicalBase + kColorOffset &&
                    restored.BeforeDrawSubmissionId == batch.Draws[0].Id && restored.CompletionId == 0U &&
                    !restored.Interrupt.has_value(),
                "the colour clear was not put back in front of the upper pass");
        Require(Interrupts(batch, Sm3dlPicaInterruptId::Psc0) == 2U, "a fill command lost or gained its interrupt");
        Require(composer.Stats().MissedLowerPasses == frame - 2U && composer.Stats().Resets == 0U,
                "the missed lower pass was not counted");
    }
    Require(composer.Stats().DroppedRightEyeDraws == 8U, "the right eye was not dropped while lower passes were missing");
    // Frame D: the third miss in a row drops the prediction. From its first
    // draw on, the stream is the title's own again.
    FeedFrame(stream, upperOnly, 5);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(composer.Stats().MissedLowerPasses == 3U && composer.Stats().Resets == 1U,
                "the prediction was not dropped after three missed lower passes");
        Require(batch.Draws.size() == 4U && batch.MemoryFills.size() == 4U && ColorFills(batch) == 2U,
                "the frame that dropped the prediction is not complete");
        // The previous frame's released image, then this frame's two.
        Require(batch.DisplayTransfers.size() == 3U && !batch.DisplayTransfers[0].SignalInterrupt &&
                    batch.DisplayTransfers[1].SignalInterrupt && batch.DisplayTransfers[2].SignalInterrupt,
                "the frame that dropped the prediction has the wrong transfers");
        Require(composer.Stats().ReleasedUpperTransfers == 3U && composer.Stats().LostUpperImages == 0U,
                "an image of a frame without a lower pass was lost");
    }
    Require(!composer.MapTouch(200.0F, 120.0F).has_value(), "touches still map to elements that are gone");
    Require(!fixture.Queue->HasHeldColorFill(), "a colour clear is still held after the reset");
    // Untouched: the same as a queue fed directly (ids aside, so compare shape).
    FeedFrame(stream, upperOnly, 6);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 4U && batch.MemoryFills.size() == 4U && ColorFills(batch) == 2U &&
                    batch.DisplayTransfers.size() == 2U && composer.Stats().DroppedRightEyeDraws == 8U,
                "the stream is not untouched after the reset");
    }
    // Lower passes return: one frame to learn, then composed again.
    const uint64_t composedBefore = composer.Stats().ComposedFrames;
    FeedFrame(stream, full, 7);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 7U && batch.MemoryFills.size() == 6U && batch.DisplayTransfers.size() == 2U &&
                    composer.Stats().ComposedFrames == composedBefore,
                "the first frame after the reset was not left alone");
    }
    FeedFrame(stream, full, 8);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 4U && batch.DisplayTransfers.size() == 1U &&
                    composer.Stats().ComposedFrames == composedBefore + 1U,
                "composition did not resume");
    }
}

void TestUpperTransfersWithoutFills() {
    gSection = "upper transfers without fills";
    // A stream with no memory fills gives the hold logic nothing to act on;
    // the count of upper transfers since the last lower one is the guard.
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);
    FrameSpec full;
    full.LowerSprites = kMenuSprites;
    FeedFrame(stream, full, 0);
    FrameSpec upperOnly;
    upperOnly.LowerPass = false;
    upperOnly.Fills = false;
    // Frame 1's upper transfers are withheld (frame 0's lower pass had a GPU
    // clear). Without clears nothing shows the mistake in time to release them:
    // at frame 2's first transfer the image is counted lost and the prediction
    // is dropped.
    FeedFrame(stream, upperOnly, 1);
    Require(composer.Stats().Resets == 0U && composer.Stats().WithheldUpperTransfers == 2U,
            "the first frame without fills was not predicted");
    FeedFrame(stream, upperOnly, 2);
    Require(composer.Stats().Resets == 1U && composer.Stats().LostUpperImages == 1U,
            "a withheld image was not given up at the next frame");
    FeedFrame(stream, upperOnly, 3);
    FeedFrame(stream, upperOnly, 4);
    Require(composer.Stats().Resets == 1U && composer.Stats().WithheldUpperTransfers == 2U,
            "the stream without fills was predicted again");
    (void)fixture.Queue->TakePendingBatch();
    FeedFrame(stream, upperOnly, 5);
    Require(fixture.Queue->TakePendingBatch().Draws.size() == 4U, "the stream is not untouched after the reset");
}

void TestLowerPassSpecialCases() {
    gSection = "lower pass special cases";
    {
        // No draws in the lower pass: the upper image is presented as it is.
        Fixture fixture;
        auto& composer = *fixture.Composer;
        Stream stream(composer);
        FrameSpec full;
        full.LowerSprites = kMenuSprites;
        FeedFrame(stream, full, 0);
        (void)fixture.Queue->TakePendingBatch();
        FrameSpec empty;
        FeedFrame(stream, empty, 1);
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(composer.Stats().ComposedFrames == 1U && batch.Draws.size() == 2U && ColorFills(batch) == 1U &&
                    batch.DisplayTransfers.size() == 1U &&
                    batch.DisplayTransfers[0].OutputPhysicalAddress == kPhysicalBase + kLeftFramebufferOffsets[1] &&
                    !fixture.Queue->HasHeldColorFill(),
                "an empty lower pass was not presented as the upper image");
        Require(composer.Stats().Scene == CtrSingleScreenScene::Unknown, "an empty lower pass has a scene");
    }
    {
        // A draw whose position cannot be computed is hidden and counted; a
        // lower-sized draw into another colour buffer is none of our business.
        Fixture fixture;
        auto& composer = *fixture.Composer;
        Stream stream(composer);
        FrameSpec full;
        full.LowerSprites = kMenuSprites;
        FeedFrame(stream, full, 0);
        (void)fixture.Queue->TakePendingBatch();

        const auto upperPass = [&](uint32_t framebufferOffset) {
            stream.Fill();
            stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
            stream.Interrupt();
            stream.Transfer(kColorOffset, framebufferOffset, kUpperTransferSize);
        };
        upperPass(kLeftFramebufferOffsets[1]);
        upperPass(kRightFramebufferOffsets[1]);
        stream.Fill();
        const auto elsewhere = MakeDraw(ButtonB, Pass::Lower, kOtherColorOffset);
        stream.Draw(elsewhere);
        Require(fixture.Queue->HasHeldColorFill(), "a draw into another colour buffer settled the held clear");
        auto unmeasurable = MakeDraw(ButtonB, Pass::Lower);
        unmeasurable.VertexShader.Program[6] = Asm::F2(Asm::NOP, 0, 0);   // no END
        stream.Draw(unmeasurable);
        stream.Draw(MakeDraw(ButtonA, Pass::Lower));
        stream.Interrupt();
        stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);

        const auto batch = fixture.Queue->TakePendingBatch();
        Require(composer.Stats().UnknownBoundsDraws == 1U && composer.Stats().HiddenDraws == 1U &&
                    composer.Stats().RelocatedDraws == 1U && composer.Stats().ComposedFrames == 1U,
                "the unmeasurable draw was not hidden and counted");
        Require(batch.Draws.size() == 3U, "expected the upper draw, the foreign draw and button A");
        Sm3dlPicaDecodedDrawState decoded;
        Require(DecodeSm3dlPicaDrawState(elsewhere, decoded), "synthetic draw does not decode");
        Require(batch.Draws[1].Packet.Registers == elsewhere.Registers &&
                    SameViewport(batch.Draws[1].State.Viewport, decoded.Viewport),
                "a draw into another colour buffer was changed");
        Require(SameViewport(batch.Draws[2].State.Viewport, ExpectedViewport(CtrSingleScreenScene::Menu, ButtonA)),
                "button A was not relocated");
        Require(composer.LastPlacedElements().size() == 1U, "only button A is a placed element");
    }
    {
        // The queue cannot hold the clear (transfers and fills stay on the CPU
        // path): no composition, and no draw is hidden or moved.
        Fixture fixture(false);
        auto& composer = *fixture.Composer;
        Stream stream(composer);
        FrameSpec full;
        full.LowerSprites = kMenuSprites;
        FeedFrame(stream, full, 0);
        (void)fixture.Queue->TakePendingBatch();
        FeedFrame(stream, full, 1);
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(composer.Stats().ComposedFrames == 0U && composer.Stats().RelocatedDraws == 0U &&
                    composer.Stats().HiddenDraws == 0U && composer.Stats().WithheldUpperTransfers == 0U,
                "a frame was composed or an upper transfer withheld although the colour clear could not be held");
        size_t lowerDraws = 0;
        for (const auto& draw : batch.Draws) {
            if (!IsLowerDraw(draw)) continue;
            ++lowerDraws;
            Require(draw.State.Viewport.CornerY == 0 && draw.State.Viewport.HalfHeight == 160.0F,
                    "a lower draw was moved without composition");
        }
        Require(lowerDraws == 3U, "the lower draws were not all forwarded");
    }
}

void TestDialogScene() {
    gSection = "dialog scene";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    composer.SetDebug(true);
    Stream stream(composer);
    FrameSpec dialog;
    dialog.LowerSprites = kDialogSprites;

    // Frame 1: learns the pass structure and classifies the dimmed file select as Dialog.
    FeedFrame(stream, dialog, 0);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Stats().Scene == CtrSingleScreenScene::Dialog && composer.Scene() == CtrSingleScreenScene::Dialog,
            "the dimmed file select was not classified as Dialog");

    // Frame 2: laid out as Dialog. Both backdrops, the three file-select rows,
    // the back button and the (-40, 0)-(360, 240) dark layer are hidden; only
    // the strip drawn after the dark layer is relocated 1:1.
    FeedFrame(stream, dialog, 1);
    const auto batch = fixture.Queue->TakePendingBatch();
    Require(composer.Stats().ComposedFrames == 1U, "the dialog frame was not composed");
    Require(composer.Stats().HiddenDraws == 7U && composer.Stats().RelocatedDraws == 1U,
            "the dialog layout did not hide seven draws and relocate the strip");
    Require(batch.Draws.size() == 3U && SpriteOf(batch.Draws[2]) == DialogStrip,
            "the dialog frame must queue the two upper draws and only the strip after the dark layer");
    Require(SameViewport(batch.Draws[2].State.Viewport,
                         ExpectedViewport(CtrSingleScreenScene::Dialog, DialogStrip, 3, true)),
            "the dialog strip does not have its rule's viewport");
    Require(batch.Draws[2].State.Viewport.HalfWidth == 120.0F && batch.Draws[2].State.Viewport.HalfHeight == 160.0F &&
                batch.Draws[2].State.Viewport.CornerX == 0 && batch.Draws[2].State.Viewport.CornerY == 40,
            "the dialog strip is not relocated 1:1 centred");

    const auto placed = composer.LastPlacedElements();
    Require(placed.size() == 1U && placed[0].Rule == "dialog_front" && Near(placed[0].Bounds.Left, -40.0F) &&
                Near(placed[0].Bounds.Top, 220.0F) && Near(placed[0].Bounds.Right, 360.0F) &&
                Near(placed[0].Bounds.Bottom, 240.0F),
            "the placed dialog strip does not carry its bounds and rule name");

    // Touches on the relocated strip (upper x 0..400, y 220..240) map back to lower-screen coordinates.
    const auto centerTouch = composer.MapTouch(200.0F, 230.0F);
    Require(centerTouch.has_value() && centerTouch->first == 160U && centerTouch->second == 230U,
            "a touch at the centre of the dialog strip does not map back");
    const auto sideTouch = composer.MapTouch(100.0F, 225.0F);
    Require(sideTouch.has_value() && sideTouch->first == 60U && sideTouch->second == 225U,
            "a touch on the dialog strip does not map back with the 40-pixel offset");
    // Touches over the hidden file-select rows do not map.
    Require(!composer.MapTouch(200.0F, 100.0F).has_value(), "a hidden file-select row can be touched in a dialog");
}

void TestWithheldRawCopyCapturesComposedFrame() {
    gSection = "withheld raw copy on composed frame";
    Fixture fixture;
    fixture.Queue->BindGuestWriteObservation([](uint32_t, size_t) { return true; });
    auto& composer = *fixture.Composer;
    Stream stream(composer, /*drawsAsSources=*/true);
    FrameSpec menu;
    menu.LowerSprites = kMenuSprites;

    // Frame 1: learn pass structure.
    FeedFrame(stream, menu, 0);
    (void)fixture.Queue->TakePendingBatch();

    // Frame 2: upper pass runs, upper transfer is withheld, then the title
    // issues a raw GSP TextureCopy out of the composed target BEFORE the lower
    // pass draws its buttons (as SM3DL does when starting a screen wipe out of
    // FileSelect). The raw copy must be withheld until after the relocated
    // lower draws so the captured wipe texture includes them.
    constexpr uint32_t kRawCopyDestOffset = 0x00680000U;
    constexpr uint32_t kRawCopyBytes = 256U * 8U * 4U;
    stream.Fill(true);
    stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
    stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
    stream.Interrupt();
    Require(!stream.Transfer(kColorOffset, kLeftFramebufferOffsets[1], kUpperTransferSize),
            "left-eye transfer should be withheld");

    bool rawDeferred = true;
    bool rawSuppressed = false;
    std::string error;
    Require(composer.SubmitDisplayTransfer(
                {kGuestBase + kColorOffset, kGuestBase + kRawCopyDestOffset, 0U, 0U, 0U, kRawCopyBytes},
                &rawDeferred, &error, &rawSuppressed),
            "raw copy rejected: " + error);
    Require(!rawDeferred && rawSuppressed && composer.Stats().WithheldRawCopies == 1U,
            "raw copy from composed target was not withheld");
    Require(fixture.Queue->PendingDisplayTransfers().empty(),
            "withheld raw copy was queued before lower draws");

    // Right eye (dropped) + lower pass (buttons relocated into composed target).
    stream.Fill(true);
    stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
    stream.Interrupt();
    (void)stream.Transfer(kColorOffset, kRightFramebufferOffsets[1], kUpperTransferSize);
    stream.Fill(true);
    for (const uint32_t sprite : kMenuSprites) stream.Draw(MakeDraw(sprite, Pass::Lower));
    stream.Interrupt();
    Require(stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize),
            "composed transfer should be deferred");

    const auto batch = fixture.Queue->TakePendingBatch();
    Require(batch.Draws.size() == 4U, "expected two upper draws and two relocated buttons");
    Require(batch.DisplayTransfers.size() == 2U, "expected replayed raw copy followed by composed display transfer");
    const auto& rawCopy = batch.DisplayTransfers[0];
    const auto& present = batch.DisplayTransfers[1];
    Require(rawCopy.Transfer.TextureCopyBytes == kRawCopyBytes && !rawCopy.SignalInterrupt &&
                rawCopy.AfterDrawSubmissionId == batch.Draws.back().Id,
            "replayed raw copy was not silent or not ordered after the relocated lower draws");
    Require(present.Transfer.TextureCopyBytes == 0U && present.SignalInterrupt &&
                present.AfterDrawSubmissionId == batch.Draws.back().Id,
            "composed display transfer has wrong ordering or interrupt flag");
}

void FeedCustomLowerFrame(Stream& stream, const std::vector<Sm3dlPicaDrawPacket>& lowerDraws, unsigned frame,
                          const std::vector<Sm3dlPicaDrawPacket>& extraUpperDraws = {}) {
    const auto upperPass = [&](uint32_t framebufferOffset) {
        stream.Fill();
        stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        for (const auto& draw : extraUpperDraws) stream.Draw(draw);
        stream.Interrupt();
        stream.Transfer(kColorOffset, framebufferOffset, kUpperTransferSize);
    };
    upperPass(kLeftFramebufferOffsets[frame & 1U]);
    upperPass(kRightFramebufferOffsets[frame & 1U]);
    stream.Fill();
    for (const auto& draw : lowerDraws) stream.Draw(draw);
    stream.Interrupt();
    stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
}

void TestWindowSavingTevBackdrop() {
    gSection = "WindowSaving TEV-tinted backdrop dim overlay";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);

    auto configureTevTint = [](Sm3dlPicaDrawPacket& pkt, uint32_t stage0ConstRgba) {
        // Stage 0: primary (0) * stage constant (14), RGB & Alpha multiply (1).
        pkt.Registers[0x0C0U] = 0x00E000E0U;
        pkt.Registers[0x0C1U] = 0x00000000U;
        pkt.Registers[0x0C2U] = 0x00010001U;
        pkt.Registers[0x0C3U] = stage0ConstRgba;
        pkt.Registers[0x0C4U] = 0x00000000U;
        // Stages 1..5: pass-through previous (15) with REPLACE (0).
        constexpr std::array<uint16_t, 5> kPassStages{0x0C8U, 0x0D0U, 0x0D8U, 0x0F0U, 0x0F8U};
        for (const uint16_t base : kPassStages) {
            pkt.Registers[base + 0U] = 0x000F000FU;
            pkt.Registers[base + 1U] = 0x00000000U;
            pkt.Registers[base + 2U] = 0x00000000U;
            pkt.Registers[base + 3U] = 0xFFFFFFFFU;
            pkt.Registers[base + 4U] = 0x00000000U;
        }
    };

    // Frame 1: FileSelect backdrop + rows + DialogDimOverlay with white vertex
    // color (1,1,1,1) and dark semi-transparent TEV constant (0x80000000, as
    // NW4C WindowSaving PicBG draws). EvaluateBackdropTevColor must evaluate
    // the TEV dark tint so IsCtrLowerScreenDimOverlay classifies Dialog.
    std::vector<Sm3dlPicaDrawPacket> darkTevDialog;
    for (const uint32_t sprite : {Backdrop, FileRowA, FileRowB, FileRowC, Backdrop, FileBackButton}) {
        darkTevDialog.push_back(MakeDraw(sprite, Pass::Lower));
    }
    auto darkScrim = MakeColoredDraw(DialogDimOverlay, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F});
    configureTevTint(darkScrim, 0x80000000U);
    darkTevDialog.push_back(darkScrim);
    darkTevDialog.push_back(MakeDraw(DialogStrip, Pass::Lower));

    FeedCustomLowerFrame(stream, darkTevDialog, 0U);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Dialog,
            "white-vertex backdrop with black TEV constant must classify as Dialog");

    // Frame 2: same pass with white TEV constant (0xFFFFFFFF, bright fade) must
    // NOT be treated as a dark dim overlay (falls back to FileSelect).
    std::vector<Sm3dlPicaDrawPacket> brightTevFade = darkTevDialog;
    configureTevTint(brightTevFade[6], 0xFFFFFFFFU);
    FeedCustomLowerFrame(stream, brightTevFade, 1U);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() != CtrSingleScreenScene::Dialog,
            "white-vertex backdrop with white TEV constant must not classify as Dialog");
}

void TestMapFadePatchesAndWorldWipe() {
    gSection = "map fade patches and non-map wipe";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);
    FrameSpec map;
    map.LowerSprites = kMapSprites;

    // Learn the map scene and step past the 10-step appear ramp so HintStrength
    // settles at 1.0 and both patches (strip + track) are armed.
    for (unsigned frame = 0; frame <= 11U; ++frame) {
        FeedFrame(stream, map, frame);
        (void)fixture.Queue->TakePendingBatch();
    }
    Require(composer.Scene() == CtrSingleScreenScene::Map && composer.PiecesPlaced() && !composer.MapFadeActive() &&
                Near(composer.HintStrength(), 1.0F, 1.0e-4F),
            "settled map frame did not arm map pieces at full strength");

    // (1) World change: frame-0 alpha-0 anchor + alpha-0.35 follow-up.
    // Two patches (strip and track) -> two copy draws + two layer draws = 4 patch draws,
    // each with an Include target scissor inside the 240x400 target and stable
    // PicaTemporalIdentity tuples matching 1:1 from frame 0 onward.
    const auto copyDraw = MakeFrameCaptureCopyDraw();
    const auto whiteFade0 = MakeColoredDraw(Backdrop, Pass::Lower, {1.0F, 1.0F, 1.0F, 0.0F}, 8U, 64U);
    const auto whiteFade35 = MakeColoredDraw(Backdrop, Pass::Lower, {1.0F, 1.0F, 1.0F, 0.35F}, 8U, 64U);
    std::array<Fast::Renderer3ds::PicaTemporalIdentity, 4> frame0Ids{};
    FeedCustomLowerFrame(stream, {copyDraw, whiteFade0}, 12U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 6U,
                "frame-0 alpha-0 map fade anchor must still emit all 4 patch draws (2 copy + 2 fade)");
        for (size_t i = 0U; i < 4U; ++i) {
            frame0Ids[i] = batch.Draws[2U + i].Packet.Composition.TemporalIdentity;
            Require(frame0Ids[i].Available(), "map-fade patch draw must carry available PicaTemporalIdentity");
        }
        Require(frame0Ids[0].Owner == 0x4D41504641444550ULL && frame0Ids[0].Part == 1ULL && frame0Ids[0].Slot == 0ULL &&
                    frame0Ids[1].Part == 1ULL && frame0Ids[1].Slot == 1ULL &&
                    frame0Ids[2].Part == 2ULL && frame0Ids[2].Slot == 0ULL &&
                    frame0Ids[3].Part == 2ULL && frame0Ids[3].Slot == 1ULL &&
                    frame0Ids[0].Lifetime == frame0Ids[1].Lifetime &&
                    frame0Ids[0].Lifetime == frame0Ids[2].Lifetime &&
                    frame0Ids[0].Lifetime == frame0Ids[3].Lifetime &&
                    frame0Ids[0].Lifetime >= 1ULL,
                "frame-0 map-fade patch temporal identities must distinguish copy/fade parts and slots with shared epoch");
        Require(composer.MapFadeActive() && composer.PiecesPlaced() &&
                    Near(composer.HintStrength(), 1.0F, 1.0e-4F),
                "frame-0 alpha-0 map fade did not keep MapFadeActive with full HintStrength");
    }
    FeedCustomLowerFrame(stream, {copyDraw, whiteFade35}, 13U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 6U, "expected two upper draws and two draws per map patch (four patch draws)");
        for (size_t i = 2U; i < 6U; ++i) {
            Require(batch.Draws[i].Packet.Composition.TemporalIdentity == frame0Ids[i - 2U],
                    "frame-1 map-fade patch draw must preserve exact PicaTemporalIdentity from frame-0 anchor");
            const auto& scissor = batch.Draws[i].State.Scissor;
            Require(scissor.Mode == Sm3dlPicaScissorMode::Include && scissor.X1 <= scissor.X2 &&
                        scissor.X2 < 240U && scissor.Y1 <= scissor.Y2 && scissor.Y2 < 400U &&
                        (scissor.X1 > 0U || scissor.X2 < 239U) && (scissor.Y1 > 0U || scissor.Y2 < 399U),
                    "a map-fade patch draw did not carry an interior target scissor");
        }
        // Strip and track have distinct target scissors, and copy vs layer share the same two scissors.
        Require(batch.Draws[2].State.Scissor.X1 != batch.Draws[3].State.Scissor.X1 &&
                    batch.Draws[2].State.Scissor.X1 == batch.Draws[4].State.Scissor.X1 &&
                    batch.Draws[3].State.Scissor.X1 == batch.Draws[5].State.Scissor.X1,
                "copy and white-layer draws did not pair onto the strip and track patches");
        // Copy draws have c5 scaled by 2/3 and HalfHeight widened to 240; layer draws stretch to 120x200.
        Require(Near(batch.Draws[2].State.Viewport.HalfHeight, 240.0F) &&
                    Near(batch.Draws[2].Packet.VertexShader.FloatUniforms[5][0],
                         copyDraw.VertexShader.FloatUniforms[5][0] * (2.0F / 3.0F), 1.0e-5F) &&
                    Near(batch.Draws[4].State.Viewport.HalfWidth, 120.0F) &&
                    Near(batch.Draws[4].State.Viewport.HalfHeight, 200.0F),
                "patch viewports or clip-y uniform scaling do not match copy vs layer rules");
        Require(composer.MapFadeActive() && composer.PiecesPlaced() &&
                    Near(composer.HintStrength(), 0.65F, 1.0e-4F),
                "map fade frame did not keep MapFadeActive/PiecesPlaced with HintStrength = 1 - alpha");
    }

    // Consecutive world-change fade frame keeps patches armed.
    const auto whiteFade80 = MakeColoredDraw(Backdrop, Pass::Lower, {1.0F, 1.0F, 1.0F, 0.80F}, 8U, 64U);
    FeedCustomLowerFrame(stream, {copyDraw, whiteFade80}, 14U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 6U && composer.MapFadeActive() && composer.PiecesPlaced() &&
                    Near(composer.HintStrength(), 0.20F, 1.0e-4F),
                "second map-fade frame did not stay armed at 1 - alpha");
    }

    // (2) Re-arm on the map, then feed the 256x512 copy followed by a black 8x8
    // layer (character switch or level wipe): disarms mMapFadeArmed so the
    // next frame draws NO patches.
    const std::vector<Sm3dlPicaDrawPacket> mapColoredLower{
        MakeDraw(Backdrop, Pass::Lower),
        MakeDraw(MapPanel, Pass::Lower),
        MakeColoredDraw(MapTab, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
        MakeColoredDraw(MapStop, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
    };
    FeedCustomLowerFrame(stream, mapColoredLower, 15U);
    (void)fixture.Queue->TakePendingBatch();
    FeedCustomLowerFrame(stream, mapColoredLower, 16U);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Map && composer.PiecesPlaced(), "map did not re-arm");

    const auto blackWipe = MakeColoredDraw(Backdrop, Pass::Lower, {0.0F, 0.0F, 0.0F, 0.50F}, 8U, 8U);
    FeedCustomLowerFrame(stream, {copyDraw, blackWipe}, 17U);
    {
        (void)fixture.Queue->TakePendingBatch();
        Require(!composer.MapFadeActive() && !composer.PiecesPlaced(),
                "a black 8x8 layer after the 256x512 copy left map fade active");
    }
    FeedCustomLowerFrame(stream, {copyDraw, whiteFade35}, 18U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 2U && !composer.MapFadeActive() && !composer.PiecesPlaced(),
                "patches were still drawn in the frame after a black 8x8 wipe");
    }

    // (3) Re-arming after disarming increments mMapFadeIdentityEpoch cleanly:
    // Frame 15-16 (post-fade return to map) bumped epoch once, and Frame 17-20
    // (post-black-wipe return to map) bumped it again; another disarm+rearm
    // cycle must advance Lifetime by exactly +1.
    FeedCustomLowerFrame(stream, mapColoredLower, 19U);
    (void)fixture.Queue->TakePendingBatch();
    FeedCustomLowerFrame(stream, mapColoredLower, 20U);
    (void)fixture.Queue->TakePendingBatch();
    uint64_t secondEpoch = 0U;
    FeedCustomLowerFrame(stream, {copyDraw, whiteFade0}, 21U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 6U,
                "re-armed map fade must emit all 4 patch draws");
        secondEpoch = batch.Draws[2].Packet.Composition.TemporalIdentity.Lifetime;
        Require(secondEpoch > frame0Ids[0].Lifetime &&
                    batch.Draws[4].Packet.Composition.TemporalIdentity.Lifetime == secondEpoch,
                "re-arming map fade after disarm must advance temporal identity epoch");
    }
    FeedCustomLowerFrame(stream, {copyDraw, blackWipe}, 22U);
    (void)fixture.Queue->TakePendingBatch();
    FeedCustomLowerFrame(stream, mapColoredLower, 23U);
    (void)fixture.Queue->TakePendingBatch();
    FeedCustomLowerFrame(stream, mapColoredLower, 24U);
    (void)fixture.Queue->TakePendingBatch();
    FeedCustomLowerFrame(stream, {copyDraw, whiteFade0}, 25U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 6U &&
                    batch.Draws[2].Packet.Composition.TemporalIdentity.Lifetime == secondEpoch + 1ULL &&
                    batch.Draws[4].Packet.Composition.TemporalIdentity.Lifetime == secondEpoch + 1ULL,
                "single disarm and re-arm cycle must increment temporal identity epoch by exactly 1");
    }
}

void TestMapCurtainWipeClippingAndHints() {
    gSection = "map level-entry curtain wipe clips patches and L hint";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);

    auto makeLowerRect = [](Rect r, uint32_t sprite = MapStop, uint32_t tev0 = 0U, uint32_t tev1 = 0U) {
        Sm3dlPicaDrawPacket p = MakeColoredDraw(sprite, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F});
        p.VertexShader.FloatUniforms[kSpriteUniformBase + sprite] = {r.Left, r.Top, r.Right - r.Left, r.Bottom - r.Top};
        p.Registers[0x0DBU] = tev0;
        p.Registers[0x0F3U] = tev1;
        return p;
    };
    // Layout-row (c4-c7) perspective 800x240 32x32 upper WipeCurtain positioned at [left, left + 800].
    auto makeLayoutCurtain = [](float left) {
        Sm3dlPicaDrawPacket pkt = MakeDraw(UpperQuad, Pass::Upper);
        using namespace Asm;
        auto& shader = pkt.VertexShader;
        const std::array<uint32_t, 6> descriptors{
            Descriptor("xyzw"),
            Descriptor("xy", "yxyx", "xyzw", "zwzw"),
            Descriptor("x", "xyzw", "xyzw"),
            Descriptor("y", "xyzw", "xyzw"),
            Descriptor("z", "xyzw", "xyzw"),
            Descriptor("w", "xyzw", "xyzw"),
        };
        const std::array<uint32_t, 8> program{
            F1(MOV, R(0), C(8), 0, 0),
            F1(MOV, R(1), C(9), 0, 0),
            Mad(R(0), V(0), C(9), R(1), 1),
            F1(DP4, O(0), C(4), R(0), 2),
            F1(DP4, O(0), C(5), R(0), 3),
            F1(DP4, O(0), C(6), R(0), 4),
            F1(DP4, O(0), C(7), R(0), 5),
            F2(END, 0, 0),
        };
        for (size_t i = 0U; i < program.size(); ++i) shader.Program[i] = program[i];
        for (size_t i = 0U; i < descriptors.size(); ++i) shader.Swizzles[i] = descriptors[i];
        shader.ProgramWordCount = program.size();
        shader.SwizzleWordCount = descriptors.size();
        const float right = left + 800.0F;
        const float ndcMaxX = 1.0F - 0.0F / 120.0F;
        const float ndcMinX = 1.0F - 240.0F / 120.0F;
        const float ndcMaxY = 1.0F - left / 200.0F;
        const float ndcMinY = 1.0F - right / 200.0F;
        const float spanX = ndcMaxX - ndcMinX;
        const float spanY = ndcMaxY - ndcMinY;
        const float centerX = 0.5F * (ndcMaxX + ndcMinX);
        const float centerY = 0.5F * (ndcMaxY + ndcMinY);
        shader.FloatUniforms[8] = {0.0F, 0.0F, -1.0F, 1.0F};
        shader.FloatUniforms[9] = {-spanX, -spanY, 0.5F * spanX, 0.5F * spanY};
        shader.FloatUniforms[4] = {1.0F, 0.0F, -centerX, 0.0F};
        shader.FloatUniforms[5] = {0.0F, 1.0F, -centerY, 0.0F};
        shader.FloatUniforms[6] = {0.0F, 0.0F, -0.5F, 0.0F};
        shader.FloatUniforms[7] = {0.0F, 0.0F, -1.0F, 0.0F};
        pkt.Registers[0x082U] = (32U << 16U) | 32U;
        return pkt;
    };

    auto makeUpperTexRect = [](Rect r, uint16_t tw, uint16_t th) {
        Sm3dlPicaDrawPacket p = MakeColoredDraw(UpperQuad, Pass::Upper, {1.0F, 1.0F, 1.0F, 1.0F}, tw, th);
        p.VertexShader.FloatUniforms[kSpriteUniformBase + UpperQuad] = {r.Left, r.Top, r.Right - r.Left, r.Bottom - r.Top};
        return p;
    };
    const auto upperMapWorldHud = makeUpperTexRect({9.0F, 5.0F, 87.0F, 33.0F}, 32U, 256U);

    // World 4 selected with Worlds 1..4 unlocked -> L hint sits left of W1-W8 (~x 121 in 4:3),
    // strip spans ~128..272, and track spans ~16..100.
    std::vector<Sm3dlPicaDrawPacket> mapLower{
        MakeDraw(Backdrop, Pass::Lower),
        MakeDraw(MapPanel, Pass::Lower),
        makeLowerRect({120.0F, 0.0F, 160.0F, 40.0F}, MapTab),
        MakeColoredDraw(MapStop, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
    };
    for (int t = 0; t < 8; ++t) {
        const float left = static_cast<float>(t) * 40.0F + 6.0F;
        mapLower.push_back(makeLowerRect({left, 16.0F, left + 26.0F, 36.0F}, MapStop,
                                         t <= 3 ? 0xFF140A00U : 0xFFC8C8C8U, 0x00FFFFFFU));
    }
    for (unsigned frame = 0; frame <= 11U; ++frame) {
        FeedCustomLowerFrame(stream, mapLower, frame, {upperMapWorldHud});
        (void)fixture.Queue->TakePendingBatch();
    }
    const auto baselineHints = CtrSingleScreenButtonHints(
        CtrSingleScreenScene::Map, composer.SelectedWorldTab(), composer.CharacterButtonShown(),
        composer.WidescreenFactor(), composer.UnlockedWorldTabMask(), composer.HudScale());
    Require(composer.Scene() == CtrSingleScreenScene::Map && composer.PiecesPlaced() &&
                baselineHints.size() == 1U && baselineHints[0].Kind == CtrButtonHintKind::L,
            "settled map did not produce a single L button hint");
    const float lHintX = baselineHints[0].Center.X;

    const auto copyDraw = MakeFrameCaptureCopyDraw();
    const auto yellowCurtainD = MakeColoredDraw(Backdrop, Pass::Lower, {1.0F, 0.90F, 0.0F, 1.0F}, 32U, 32U);
    auto makeLowerCurtainWipe = [](float left) {
        Sm3dlPicaDrawPacket p = MakeColoredDraw(Backdrop, Pass::Lower, {1.0F, 0.90F, 0.0F, 1.0F}, 32U, 32U);
        p.VertexShader.FloatUniforms[kSpriteUniformBase + Backdrop] = {left, 0.0F, 800.0F, 240.0F};
        return p;
    };

    // Frame 0 of course entry: upper Map HUD disappears (captured frame) while upper
    // WipeCurtain is still off-screen at x=410 and lower WipeCurtainD (800x240, 32x32)
    // is already drawn after frame capture. Patches AND L hint must stay alive with
    // full HintStrength (no 1-frame [L]/[R] blink and no premature map disappearance).
    FeedCustomLowerFrame(stream, {copyDraw, makeLowerCurtainWipe(340.0F)}, 12U, {makeLayoutCurtain(410.0F)});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 5U,
                "off-screen curtain wipe frame did not preserve both map patches");
        Require(composer.MapFadeActive() && composer.PiecesPlaced() &&
                    !composer.UpperCurtainActive() &&
                    Near(composer.HintStrength(), 1.0F, 1.0e-4F) &&
                    !composer.UpperCurtainCovers(lHintX),
                "off-screen curtain wipe frame dropped L hint or Strength on upper HUD capture drop");
    }

    // Frame 1 of course entry: WipeCurtain sweeps in from the right to x=220.
    // Both strip (horizontally clipped at x=220 -> Y1 >= 180) and track (uncovered)
    // remain drawn, yellow lower curtain is hidden, and L hint stays active.
    FeedCustomLowerFrame(stream, {copyDraw, yellowCurtainD}, 13U, {makeLayoutCurtain(220.0F)});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        // 2 base upper + 1 WipeCurtain + 2 clipped map patches (strip + track) = 5 draws.
        Require(batch.Draws.size() == 5U,
                "first curtain-wipe frame did not preserve both clipped strip and track patches");
        const auto& stripScissor = batch.Draws[3].State.Scissor;
        Require(stripScissor.Mode == Sm3dlPicaScissorMode::Include &&
                    stripScissor.Y1 >= 180U && stripScissor.Y1 <= stripScissor.Y2,
                "strip patch was not horizontally clipped to the uncovered left of the curtain");
        Require(composer.MapFadeActive() && composer.PiecesPlaced() &&
                    composer.UpperCurtainActive() &&
                    Near(composer.HintStrength(), 1.0F, 1.0e-4F) &&
                    !composer.UpperCurtainCovers(lHintX),
                "first curtain-wipe frame dropped L hint while still uncovered");
    }

    // Frame 2 (mScene is now Unknown!): WipeCurtain sweeps to x=75, covering the
    // entire W1-W8 strip AND the L hint, while leaving the left part of map_track
    // uncovered. Only 1 clipped patch (track) is drawn, and MapFadeActive drops false.
    FeedCustomLowerFrame(stream, {copyDraw, yellowCurtainD}, 14U, {makeLayoutCurtain(75.0F)});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        // 2 base upper + 1 WipeCurtain + 1 clipped track patch = 4 draws.
        Require(batch.Draws.size() == 4U,
                "mid curtain-wipe frame did not drop covered strip while keeping clipped track");
        const auto& trackScissor = batch.Draws[3].State.Scissor;
        Require(trackScissor.Mode == Sm3dlPicaScissorMode::Include &&
                    trackScissor.Y1 >= 325U && trackScissor.Y1 <= trackScissor.Y2,
                "track patch was not horizontally clipped to x=75");
        Require(!composer.MapFadeActive() && composer.PiecesPlaced() &&
                    composer.UpperCurtainActive() &&
                    composer.UpperCurtainCovers(lHintX),
                "L hint was not hidden once curtain swept past its X position");
    }

    // Frame 3: WipeCurtain covers the entire screen (x=-20..780). Both patches have
    // uncovered width <= 0.5, so 0 patches are drawn and mMapFadeArmed disarms.
    FeedCustomLowerFrame(stream, {copyDraw, yellowCurtainD}, 15U, {makeLayoutCurtain(-20.0F)});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 3U && !composer.MapFadeActive() && !composer.PiecesPlaced() &&
                    composer.UpperCurtainActive(),
                "full-coverage curtain did not hide all patches and disarm map fade");
    }

    // Frame 4: After full coverage disarmed mMapFadeArmed, a subsequent frame copy
    // without a new Map frame emits zero patches.
    FeedCustomLowerFrame(stream, {copyDraw, yellowCurtainD}, 16U, {makeLayoutCurtain(220.0F)});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 3U && !composer.MapFadeActive() && !composer.PiecesPlaced(),
                "disarmed map fade re-emitted patches after curtain completed");
    }

    // Issue #107a regression: while mUpperScene is still Map and WipeCurtain is
    // active with IntroCounter = 0.80, the Best Time pill halves (x=72..200,
    // 200..328) and Best Time text/digits (x=93..280, 278..306, all y=187.2..212.8)
    // must all receive the EXACT same curtain-scaled viewport; RefineUpperPlacement
    // must NOT hijack MsgTime/MsgTimeCounter into the Map Star Medal total column.
    {
        auto makeLayoutRect = [&](Rect r, uint16_t tw, uint16_t th) {
            Sm3dlPicaDrawPacket pkt = makeLayoutCurtain(0.0F);
            const float ndcMaxX = 1.0F - r.Top / 120.0F;
            const float ndcMinX = 1.0F - r.Bottom / 120.0F;
            const float ndcMaxY = 1.0F - r.Left / 200.0F;
            const float ndcMinY = 1.0F - r.Right / 200.0F;
            const float spanX = ndcMaxX - ndcMinX;
            const float spanY = ndcMaxY - ndcMinY;
            const float centerX = 0.5F * (ndcMaxX + ndcMinX);
            const float centerY = 0.5F * (ndcMaxY + ndcMinY);
            pkt.VertexShader.FloatUniforms[8] = {0.0F, 0.0F, -1.0F, 1.0F};
            pkt.VertexShader.FloatUniforms[9] = {-spanX, -spanY, 0.5F * spanX, 0.5F * spanY};
            pkt.VertexShader.FloatUniforms[4] = {1.0F, 0.0F, -centerX, 0.0F};
            pkt.VertexShader.FloatUniforms[5] = {0.0F, 1.0F, -centerY, 0.0F};
            pkt.Registers[0x082U] = (static_cast<uint32_t>(tw) << 16U) | static_cast<uint32_t>(th);
            return pkt;
        };
        CtrUpperPanelScaleConfig introCfg{};
        introCfg.IntroCounter = 0.80F;
        composer.SetUpperPanelScaleConfig(introCfg);
        // Re-settle Map scene with a real Map Star Medal total so Map refinement
        // state (mMapMedalTotal*, mMapLives*) is populated just like live play.
        const auto mapMedalTotal = makeLayoutRect({160.0F, 212.0F, 240.0F, 232.0F}, 128U, 128U);
        const auto mapLivesHud = makeLayoutRect({310.0F, 8.0F, 390.0F, 32.0F}, 32U, 256U);
        for (unsigned f = 17U; f <= 20U; ++f) {
            FeedCustomLowerFrame(stream, mapLower, f, {upperMapWorldHud, mapLivesHud, mapMedalTotal});
            (void)fixture.Queue->TakePendingBatch();
        }
        // Now WipeCurtain closes over the Map (centered at x=200 -> left=-200..600)
        // and draws PicTimeBaseL, PicTimeBaseR, MsgTime, MsgTimeCounter.
        const auto curtain = makeLayoutCurtain(-200.0F);
        const auto pillL = makeLayoutRect({72.0F, 187.2F, 200.0F, 212.8F}, 64U, 128U);
        const auto pillR = makeLayoutRect({200.0F, 187.2F, 328.0F, 212.8F}, 64U, 128U);
        const auto msgTime = makeLayoutRect({93.0F, 187.2F, 280.0F, 212.8F}, 128U, 128U);
        const auto msgDigits = makeLayoutRect({278.0F, 187.2F, 306.0F, 212.8F}, 128U, 128U);
        FeedCustomLowerFrame(stream, mapLower, 21U, {curtain, pillL, pillR, msgTime, msgDigits});
        const auto batch = fixture.Queue->TakePendingBatch();
        // Draws 0..1: base upper; Draw 2: curtain; Draws 3..6: pillL, pillR, msgTime, msgDigits.
        Require(composer.UpperCurtainActive() && batch.Draws.size() >= 7U,
                "Map-scene WipeCurtain Best Time frame did not emit expected draws");
        const auto& vpPillL = batch.Draws[3].State.Viewport;
        const auto& vpPillR = batch.Draws[4].State.Viewport;
        const auto& vpMsgTime = batch.Draws[5].State.Viewport;
        const auto& vpMsgDigits = batch.Draws[6].State.Viewport;
        const auto sameViewport = [](const Sm3dlPicaViewportState& a, const Sm3dlPicaViewportState& b) {
            return a.CornerX == b.CornerX && a.CornerY == b.CornerY &&
                   Near(a.HalfWidth, b.HalfWidth, 1e-3F) && Near(a.HalfHeight, b.HalfHeight, 1e-3F);
        };
        Require(sameViewport(vpPillL, vpPillR) &&
                    sameViewport(vpPillL, vpMsgTime) &&
                    sameViewport(vpPillL, vpMsgDigits),
                "Map-scene WipeCurtain Best Time text/digits must share exact viewport with pill halves");
        Require(Near(vpPillL.HalfWidth, 120.0F * 0.80F, 1e-2F) &&
                    Near(vpPillL.HalfHeight, 200.0F * 0.80F, 1e-2F),
                "Map-scene WipeCurtain Best Time viewport must scale cleanly by 0.80x");

        // Course result curtain regression (Unknown with mResultTransitionFromCourse):
        // when IntroCounter < 1.0 and the upper curtain is active, 128x128/256x128
        // font quads inside the y=187..213 time capsule must enter UpperRuleMayApply
        // and share the exact 0.80x viewport of the 16x16 capsule halves, while
        // header text above y=98 stays at 1.0x and non-curtain result frames leave
        // non-counter draws untouched.
        {
            std::vector<Sm3dlPicaDrawPacket> courseLower;
            for (const uint32_t sprite : kCourseSprites) courseLower.push_back(MakeDraw(sprite, Pass::Lower));
            FeedCustomLowerFrame(stream, courseLower, 22U, {});
            (void)fixture.Queue->TakePendingBatch();
            FeedCustomLowerFrame(stream, courseLower, 23U, {});
            (void)fixture.Queue->TakePendingBatch();
            Require(composer.Scene() == CtrSingleScreenScene::Course,
                    "course result curtain test did not settle Course scene");

            // Transition Course -> Unknown (sets mResultTransitionFromCourse = true)
            // without an active curtain: font quad at y=187..213 must NOT be scaled.
            const auto resultHeader = makeLayoutRect({80.0F, 55.0F, 320.0F, 92.0F}, 128U, 128U);
            const auto resultPillL = makeLayoutRect({72.0F, 187.2F, 200.0F, 212.8F}, 16U, 16U);
            const auto resultPillR = makeLayoutRect({200.0F, 187.2F, 328.0F, 212.8F}, 16U, 16U);
            const auto resultLabel = makeLayoutRect({93.0F, 187.2F, 250.0F, 212.8F}, 128U, 128U);
            const auto resultDigits = makeLayoutRect({268.0F, 187.2F, 306.0F, 212.8F}, 256U, 128U);
            FeedCustomLowerFrame(stream, {MakeDraw(Backdrop, Pass::Lower)}, 24U, {resultLabel});
            {
                const auto noCurtainBatch = fixture.Queue->TakePendingBatch();
                Require(composer.Scene() == CtrSingleScreenScene::Unknown &&
                            !composer.UpperCurtainActive() && noCurtainBatch.Draws.size() >= 3U,
                        "Course->Unknown transition without curtain failed");
                const auto& vpUnscaled = noCurtainBatch.Draws[2].State.Viewport;
                Require(Near(vpUnscaled.HalfWidth, 120.0F, 1e-2F) &&
                            Near(vpUnscaled.HalfHeight, 200.0F, 1e-2F),
                        "non-curtain result transition must leave font quads unscaled");
            }

            // Now draw the active result curtain + header + 16x16 capsule halves + font quads.
            FeedCustomLowerFrame(stream, {MakeDraw(Backdrop, Pass::Lower)}, 25U,
                                 {curtain, resultHeader, resultPillL, resultPillR, resultLabel, resultDigits});
            const auto resultBatch = fixture.Queue->TakePendingBatch();
            // Draws 0..1: base upper; 2: curtain; 3: header; 4..5: pillL/R; 6..7: label/digits.
            Require(composer.Scene() == CtrSingleScreenScene::Unknown &&
                        composer.UpperCurtainActive() && resultBatch.Draws.size() >= 8U,
                    "course result curtain frame did not emit expected draws");
            const auto& vpHeader = resultBatch.Draws[3].State.Viewport;
            const auto& vpResPillL = resultBatch.Draws[4].State.Viewport;
            const auto& vpResPillR = resultBatch.Draws[5].State.Viewport;
            const auto& vpResLabel = resultBatch.Draws[6].State.Viewport;
            const auto& vpResDigits = resultBatch.Draws[7].State.Viewport;
            Require(Near(vpHeader.HalfWidth, 120.0F, 1e-2F) &&
                        Near(vpHeader.HalfHeight, 200.0F, 1e-2F),
                    "course result curtain header above y=98 must stay at 1.0x");
            Require(sameViewport(vpResPillL, vpResPillR) &&
                        sameViewport(vpResPillL, vpResLabel) &&
                        sameViewport(vpResPillL, vpResDigits),
                    "course result curtain time label/digits must share exact viewport with 16x16 pill halves");
            Require(Near(vpResPillL.HalfWidth, 120.0F * 0.80F, 1e-2F) &&
                        Near(vpResPillL.HalfHeight, 200.0F * 0.80F, 1e-2F),
                    "course result curtain time pill and text must scale cleanly by 0.80x");
        }
        composer.SetUpperPanelScaleConfig(CtrUpperPanelScaleConfig{});
    }

    // Widescreen (16:9 -> wideFactor 16/15): a partial WipeCurtain at upper.Left=220
    // is centered (presentedLeft = 220 + centred = 233.333), NOT stretched by wideFactor
    // (220 * 16/15 = 234.667).
    {
        Fixture wideFixture;
        auto& wideComposer = *wideFixture.Composer;
        constexpr float kWide = 16.0F / 15.0F;
        wideComposer.SetWidescreenFactor(kWide);
        Stream wideStream(wideComposer);
        for (unsigned frame = 0; frame <= 11U; ++frame) {
            FeedCustomLowerFrame(wideStream, mapLower, frame, {upperMapWorldHud});
            (void)wideFixture.Queue->TakePendingBatch();
        }
        FeedCustomLowerFrame(wideStream, {copyDraw, makeLowerCurtainWipe(220.0F)}, 12U,
                             {makeLayoutCurtain(220.0F)});
        (void)wideFixture.Queue->TakePendingBatch();
        const float centred = (kWide - 1.0F) * kCtrUpperScreenWidth * 0.5F;
        const float expectedLeft = 220.0F + centred;
        Require(wideComposer.UpperCurtainActive() &&
                    !wideComposer.UpperCurtainCovers(expectedLeft - 0.5F) &&
                    wideComposer.UpperCurtainCovers(expectedLeft + 0.5F),
                "widescreen WipeCurtain presentedLeft did not use upper.Left + centred");
    }
}

void TestMapAppearRamp() {
    gSection = "map appear 10-step ramp";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);

    // Start on a non-map scene (Menu).
    FrameSpec menu;
    menu.LowerSprites = kMenuSprites;
    FeedFrame(stream, menu, 0U);
    (void)fixture.Queue->TakePendingBatch();
    FeedFrame(stream, menu, 1U);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Menu, "expected Menu before entering Map");

    const std::vector<Sm3dlPicaDrawPacket> mapLower{
        MakeDraw(Backdrop, Pass::Lower),
        MakeDraw(MapPanel, Pass::Lower),
        MakeColoredDraw(MapTab, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
        MakeColoredDraw(MapStop, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
    };

    // Frame 2: laid out with previous scene (Menu), classifies end-of-frame scene as Map with mMapFrames = 0.
    FeedCustomLowerFrame(stream, mapLower, 2U);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Map, "map pass was not classified as Map");

    // Frames 3..12: the 10-step appear ramp (kMapAppearFrames = 10 -> strengths 1/11 .. 10/11).
    float previousStrength = 0.0F;
    for (unsigned step = 0U; step < 10U; ++step) {
        FeedCustomLowerFrame(stream, mapLower, 3U + step);
        const auto batch = fixture.Queue->TakePendingBatch();
        const float expected = static_cast<float>(step + 1U) / 11.0F;
        Require(Near(composer.HintStrength(), expected, 1.0e-4F) && composer.HintStrength() > previousStrength,
                "HintStrength did not follow the 10-step map appear ramp");
        // LowerFadeFor scales c3.w on both placed map pieces by (1 - fade) = expected.
        Require(batch.Draws.size() == 4U && SpriteOf(batch.Draws[2]) == MapTab && SpriteOf(batch.Draws[3]) == MapStop,
                "expected two upper draws and two placed map pieces during ramp");
        Require(Near(batch.Draws[2].Packet.VertexShader.FloatUniforms[3][3], expected, 1.0e-4F) &&
                    Near(batch.Draws[3].Packet.VertexShader.FloatUniforms[3][3], expected, 1.0e-4F),
                "LowerFadeFor did not scale the map pieces' alpha along the 10-step ramp");
        previousStrength = composer.HintStrength();
    }

    // Frame 13 (after 10 map steps): full strength 1.0.
    FeedCustomLowerFrame(stream, mapLower, 13U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(Near(composer.HintStrength(), 1.0F, 1.0e-4F) &&
                    Near(batch.Draws[2].Packet.VertexShader.FloatUniforms[3][3], 1.0F, 1.0e-4F) &&
                    Near(batch.Draws[3].Packet.VertexShader.FloatUniforms[3][3], 1.0F, 1.0e-4F),
                "map pieces or hints did not reach 1.0 after the 10-step ramp");
    }

    // The map's pause menu (two button rows over the map's panel) keeps the
    // world list and the level track on screen; closing it does not restart
    // their ramp (it did before 2026-12-02 evening: a tenth, then ten steps).
    std::vector<Sm3dlPicaDrawPacket> mapPause = mapLower;
    mapPause.push_back(MakeDraw(TwoRowA, Pass::Lower));
    mapPause.push_back(MakeDraw(TwoRowB, Pass::Lower));
    for (unsigned frame = 14U; frame < 17U; ++frame) {
        FeedCustomLowerFrame(stream, mapPause, frame);
        (void)fixture.Queue->TakePendingBatch();
    }
    Require(composer.Scene() == CtrSingleScreenScene::MapPause, "the map's pause menu was not recognized");
    // Back on the map: the first frame is laid out as the pause scene, the
    // next as the map; both at full strength.
    for (unsigned frame = 17U; frame < 19U; ++frame) {
        FeedCustomLowerFrame(stream, mapLower, frame);
        (void)fixture.Queue->TakePendingBatch();
        Require(Near(composer.HintStrength(), 1.0F, 1.0e-4F),
                "closing the map's pause menu restarted the hints' ramp");
    }
    FeedCustomLowerFrame(stream, mapLower, 19U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Map && composer.MapSettled() && batch.Draws.size() == 4U &&
                    Near(batch.Draws[2].Packet.VertexShader.FloatUniforms[3][3], 1.0F, 1.0e-4F) &&
                    Near(batch.Draws[3].Packet.VertexShader.FloatUniforms[3][3], 1.0F, 1.0e-4F),
                "closing the map's pause menu restarted the map pieces' ramp");
    }

    // If composition resets (lower passes stop), MapSettled must clear to false.
    FrameSpec upperOnly;
    upperOnly.LowerPass = false;
    for (unsigned step = 0; step < 4U; ++step) {
        FeedFrame(stream, upperOnly, 20U + step);
        (void)fixture.Queue->TakePendingBatch();
    }
    Require(!composer.MapSettled(), "MapSettled stayed true after ResetPrediction");
}

// Projection rows of a program that multiplies the projection (c86-c89) by
// the view (c90-c92) itself, as particle shader programs can do:
// MUL/MAD rows into r6-r9, DP4 of the position against them into r10, and a
// MOV to o0 in a subroutine placed before the main code.
void TestProjectionTimesViewRows() {
    gSection = "projection times view rows";
    using namespace Asm;
    const std::vector<uint32_t> swizzles{
        Descriptor("xyzw"),
        Descriptor("xyzw", "xyzw", "yyyy", "xyzw"),
        Descriptor("xyzw", "xyzw", "zzzz", "xyzw"),
        Descriptor("xyzw", "xyzw", "wwww", "xyzw"),
        Descriptor("xyzw", "xxxx", "xyzw"),
        Descriptor("x", "xyzw", "xyzw"),
        Descriptor("y", "xyzw", "xyzw"),
        Descriptor("z", "xyzw", "xyzw"),
        Descriptor("w", "xyzw", "xyzw"),
    };
    const auto makeProgram = [](uint32_t yRow, bool movToOutput, uint32_t clipRegister) {
        std::vector<uint32_t> program{
            F1(MOV, O(0), R(10), 0, 0),
            F2(NOP, 0, 0),
            F1(MOV, R(0), V(0), 0, 0),
            F1(MOV, R(2), C(90), 0, 0),
            F1(MOV, R(3), C(91), 0, 0),
            F1(MOV, R(4), C(92), 0, 0),
            F1(MOV, R(5), C(0), 0, 0),
        };
        for (uint32_t row = 0; row < 4U; ++row) {
            const uint32_t uniform = C(row == 1U ? yRow : 86U + row);
            program.push_back(F1(MUL, R(6 + row), uniform, R(2), 4));
            program.push_back(Mad(R(6 + row), R(3), uniform, R(6 + row), 1));
            program.push_back(Mad(R(6 + row), R(4), uniform, R(6 + row), 2));
            program.push_back(Mad(R(6 + row), R(5), uniform, R(6 + row), 3));
        }
        for (uint32_t row = 0; row < 4U; ++row) program.push_back(F1(DP4, clipRegister, R(0), R(6 + row), 5 + row));
        if (movToOutput) program.push_back(F2(CALL, 0, 1));
        program.push_back(F2(END, 0, 0));
        if (!movToOutput) program[0] = F2(NOP, 0, 0);
        return program;
    };
    const auto viaMove = makeProgram(87U, true, R(10));
    const auto found = FindCtrProjectionRows(viaMove, swizzles, 0U);
    Require(found.Found && found.FirstRow == 86U && found.Selector == std::array<uint8_t, 4>{0, 1, 2, 3},
            "projection times view through a MOV in a subroutine was not found at c86");
    const auto direct = makeProgram(87U, false, O(0));
    const auto foundDirect = FindCtrProjectionRows(direct, swizzles, 0U);
    Require(foundDirect.Found && foundDirect.FirstRow == 86U,
            "projection times view written to the output was not found at c86");
    // Rows that do not follow each other, or a clip position that never
    // reaches the output, are not a projection.
    Require(!FindCtrProjectionRows(makeProgram(90U, true, R(10)), swizzles, 0U).Found,
            "product rows c86, c90, c88, c89 were taken as a projection");
    Require(!FindCtrProjectionRows(makeProgram(87U, false, R(10)), swizzles, 0U).Found,
            "a product that never reaches the output was taken as a projection");
    Require(!FindCtrProjectionRows(viaMove, swizzles, 1U).Found,
            "a product was taken for an output register it does not reach");
    // DP4 against uniform rows keeps its rows (the first search).
    const std::vector<uint32_t> uniformRows{
        F1(DP4, O(0), C(4), R(0), 5), F1(DP4, O(0), C(5), R(0), 6), F1(DP4, O(0), C(6), R(0), 7),
        F1(DP4, O(0), C(7), R(0), 8), F2(END, 0, 0)};
    const auto foundUniform = FindCtrProjectionRows(uniformRows, swizzles, 0U);
    Require(foundUniform.Found && foundUniform.FirstRow == 4U, "DP4 against uniform rows was not found at c4");
}

void TestMapStoredItemUpperRule() {
    gSection = "map stored item upper rule";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);

    constexpr Rect kSlotBounds{331.0F, 32.0F, 394.0F, 95.0F};
    const auto narrowItem = MakePerspectiveUpperDraw(kSlotBounds, 22.9F);
    const auto wideCameraModel = MakePerspectiveUpperDraw(kSlotBounds, 2.75F);
    Sm3dlPicaDecodedDrawState original;
    Require(DecodeSm3dlPicaDrawState(narrowItem, original), "perspective draw does not decode");
    const auto mapPlacement = PlaceCtrUpperScreenElement(
        CtrSingleScreenScene::Map, {kSlotBounds.Left, kSlotBounds.Top, kSlotBounds.Right, kSlotBounds.Bottom});
    Require(mapPlacement.Moves, "map reserve slot placement should move");
    const auto movedSpec = CtrUpperScreenViewportFor(mapPlacement);
    Sm3dlPicaViewportState expectedMoved = original.Viewport;
    expectedMoved.HalfWidth = movedSpec.HalfWidth;
    expectedMoved.HalfHeight = movedSpec.HalfHeight;
    expectedMoved.CornerX = movedSpec.CornerX;
    expectedMoved.CornerY = movedSpec.CornerY;

    // In a level (Course): a narrow-camera perspective model in the top-right
    // slot is NOT moved, and one in the left 3D-hint region (2, 154)-(66, 229)
    // is NOT dropped by the 2D hint rule.
    FrameSpec course;
    course.LowerSprites = kCourseSprites;
    FeedFrame(stream, course, 0U);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Course, "course scene not learned");

    const auto narrowHintCorner = MakePerspectiveUpperDraw({2.0F, 154.0F, 66.0F, 229.0F}, 22.9F);
    std::vector<Sm3dlPicaDrawPacket> courseLower;
    for (uint32_t s : kCourseSprites) courseLower.push_back(MakeDraw(s, Pass::Lower));
    FeedCustomLowerFrame(stream, courseLower, 1U, {narrowItem, narrowHintCorner});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(composer.Stats().MovedUpperDraws == 0U && composer.Stats().HiddenUpperDraws == 0U &&
                    batch.Draws.size() == 7U && SameViewport(batch.Draws[2].State.Viewport, original.Viewport),
                "stored-item camera rule moved or hid a perspective draw in a level");
    }

    // On the world map (Map): learn Map first, then check scale < 8 stays and scale >= 8 moves.
    FrameSpec map;
    map.LowerSprites = kMapSprites;
    FeedFrame(stream, map, 2U);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Map, "map scene not learned");

    std::vector<Sm3dlPicaDrawPacket> mapLower;
    for (uint32_t s : kMapSprites) mapLower.push_back(MakeDraw(s, Pass::Lower));
    FeedCustomLowerFrame(stream, mapLower, 3U, {wideCameraModel});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(composer.Stats().MovedUpperDraws == 0U && SameViewport(batch.Draws[2].State.Viewport, original.Viewport),
                "a perspective draw with projection scale < 8 moved on the map");
    }
    FeedCustomLowerFrame(stream, mapLower, 4U, {narrowItem});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(composer.Stats().MovedUpperDraws == 1U && SameViewport(batch.Draws[2].State.Viewport, expectedMoved),
                "the map's stored item (projection scale >= 8) did not take the upper-piece placement");
    }
}

void TestFadeMemoSwitch() {
    gSection = "fade memo switch (B09)";
    using namespace Asm;
    // A layout pane draw that selects its colour row (c60 + c5.x) via MOVA a0.x, c5.x.
    const auto makeIndexedColorPane = [](uint32_t sprite, int colorOffset, std::array<float, 4> color) {
        Sm3dlPicaDrawPacket packet = MakeDraw(sprite, Pass::Lower);
        auto& shader = packet.VertexShader;
        shader.Swizzles[5] = Descriptor("x", "xxxx");
        shader.Program[6] = F1(MOVA, 0, C(5), 0, 5);
        shader.Program[7] = F1(MOV, O(1), C(60), 0, 1, A0X);
        shader.Program[8] = F2(END, 0, 0);
        shader.ProgramWordCount = 9U;
        shader.SwizzleWordCount = 6U;
        shader.FloatUniforms[5] = {static_cast<float>(colorOffset), 0.0F, 0.0F, 0.0F};
        shader.FloatUniforms[60U + static_cast<size_t>(colorOffset)] = color;
        packet.Registers[0x2BD] = 3U;
        packet.Registers[0x051] = 0x0B0A0908U;
        return packet;
    };

    // Off by default: FadeMemo is untouched.
    {
        unsetenv("SM3DL_FADE_MEMO");
        Fixture fixture;
        auto& composer = *fixture.Composer;
        Stream stream(composer);
        FrameSpec menu;
        menu.LowerSprites = kMenuSprites;
        FeedFrame(stream, menu, 0U);
        (void)fixture.Queue->TakePendingBatch();
        const std::vector<Sm3dlPicaDrawPacket> mapLower{
            MakeDraw(Backdrop, Pass::Lower), MakeDraw(MapPanel, Pass::Lower),
            makeIndexedColorPane(MapTab, 0, {1.0F, 1.0F, 1.0F, 1.0F}),
            makeIndexedColorPane(MapStop, 1, {1.0F, 1.0F, 1.0F, 1.0F}),
        };
        FeedCustomLowerFrame(stream, mapLower, 1U);
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, mapLower, 2U);
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.FadeMemoHits() == 0U && composer.FadeMemoMisses() == 0U,
                "fade memo was used while SM3DL_FADE_MEMO was off");
    }

    // Enabled: hits on repeated fade frames and isolates panes with different c5 index uniforms,
    // including a zero-alpha pane (c62.w = 0) sharing the same program and vertices.
    setenv("SM3DL_FADE_MEMO", "1", 1);
    {
        Fixture fixture;
        auto& composer = *fixture.Composer;
        Stream stream(composer);
        FrameSpec menu;
        menu.LowerSprites = kMenuSprites;
        FeedFrame(stream, menu, 0U);
        (void)fixture.Queue->TakePendingBatch();

        // Same sprite (MapTab -> identical vertices and program), three different c5 index uniforms:
        // pane0 reads c60 (alpha 1.0), pane1 reads c61 (alpha 0.8), ringPane reads c62 (alpha 0.0 -> hidden while fade > 0.5).
        auto pane0 = makeIndexedColorPane(MapTab, 0, {1.0F, 1.0F, 1.0F, 1.0F});
        auto pane1 = makeIndexedColorPane(MapTab, 1, {1.0F, 1.0F, 1.0F, 0.8F});
        pane1.VertexShader.FloatUniforms[60] = {1.0F, 1.0F, 1.0F, 1.0F};
        auto ringPane = makeIndexedColorPane(MapStop, 2, {1.0F, 1.0F, 1.0F, 0.0F});
        ringPane.VertexShader.FloatUniforms[60] = {1.0F, 1.0F, 1.0F, 1.0F};

        const std::vector<Sm3dlPicaDrawPacket> mapLower{
            MakeDraw(Backdrop, Pass::Lower), MakeDraw(MapPanel, Pass::Lower), pane0, pane1, ringPane};
        FeedCustomLowerFrame(stream, mapLower, 1U);
        (void)fixture.Queue->TakePendingBatch();

        // First ramp step (fade = 10/11 > 0.5): 3 memo misses; pane0 scales c60.w, pane1 scales c61.w, ringPane is hidden!
        FeedCustomLowerFrame(stream, mapLower, 2U);
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(composer.FadeMemoMisses() == 3U && composer.FadeMemoHits() == 0U,
                    "first fade frame with three distinct index-uniform panes must record 3 misses");
            Require(batch.Draws.size() == 4U, "zero-alpha ringPane must stay hidden at fade = 10/11");
            Require(Near(batch.Draws[2].Packet.VertexShader.FloatUniforms[60][3], 1.0F / 11.0F, 1.0e-4F) &&
                        Near(batch.Draws[3].Packet.VertexShader.FloatUniforms[60][3], 1.0F, 1.0e-4F) &&
                        Near(batch.Draws[3].Packet.VertexShader.FloatUniforms[61][3], 0.8F / 11.0F, 1.0e-4F),
                    "index-uniform panes collided in FadeMemo or scaled the wrong uniform row");
        }
        // Second ramp step (fade = 9/11 > 0.5): all 3 panes hit FadeMemo (0 new misses)!
        FeedCustomLowerFrame(stream, mapLower, 3U);
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(composer.FadeMemoMisses() == 3U && composer.FadeMemoHits() == 3U,
                    "second fade frame did not hit FadeMemo on all 3 panes");
            Require(batch.Draws.size() == 4U &&
                        Near(batch.Draws[2].Packet.VertexShader.FloatUniforms[60][3], 2.0F / 11.0F, 1.0e-4F) &&
                        Near(batch.Draws[3].Packet.VertexShader.FloatUniforms[61][3], 1.6F / 11.0F, 1.0e-4F),
                    "memoized fade step did not scale c60.w and c61.w to 2/11");
        }
    }
    unsetenv("SM3DL_FADE_MEMO");
}

void TestBatchedVertexFetchAndCompactMemos() {
    gSection = "batched vertex fetch and compact memos";

    // 1. Exact Float24 bit-level decode vs std::ldexp across all 128 exponents,
    //    both signs, and boundary mantissas (including +/-0).
    {
        auto fastF24 = [](uint32_t raw) noexcept -> float {
            const uint32_t body = raw & 0x7FFFFFU;
            if (body == 0U) return 0.0F;
            const uint32_t sign = (raw & 0x800000U) << 8U;
            return std::bit_cast<float>(sign | ((body << 7U) + 0x20000000U));
        };
        auto refF24 = [](uint32_t raw) noexcept -> float {
            raw &= 0xFFFFFFU;
            if ((raw & 0x7FFFFFU) == 0U) return 0.0F;
            const int exponent = static_cast<int>((raw >> 16U) & 0x7FU) - 63;
            const float mantissa = 1.0F + static_cast<float>(raw & 0xFFFFU) / 65536.0F;
            const float value = std::ldexp(mantissa, exponent);
            return (raw & 0x800000U) != 0U ? -value : value;
        };
        const std::array<uint32_t, 5> mantissas{0x0000U, 0x0001U, 0x4000U, 0x8000U, 0xFFFFU};
        for (uint32_t sign = 0U; sign <= 1U; ++sign) {
            for (uint32_t exp = 0U; exp < 128U; ++exp) {
                for (const uint32_t mant : mantissas) {
                    const uint32_t raw = (sign << 23U) | (exp << 16U) | mant;
                    const float a = fastF24(raw);
                    const float b = refF24(raw);
                    Require(std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b),
                            "Float24 bit decode diverged from std::ldexp");
                }
            }
        }
    }

    // 2. Indexed 16-bit & 8-bit draws with SignedShort + UnsignedByte attributes,
    //    duplicate InputRegisterByAttribute fallback, and MeasureMemo invalidation
    //    when a read uniform row changes vs hit when an unread row changes.
    {
        Fixture fixture;
        auto& composer = *fixture.Composer;
        Stream stream(composer);

        // Build two indexed quads in memory using SignedShort positions (x, y)
        // at vertices [4..7] (non-zero minVertex!) and UnsignedByte selector in loader 1.
        constexpr uint32_t kShortVertOffset = 0x00003000U;
        constexpr uint32_t kByteLoaderOffset = 0x00003200U;
        constexpr uint32_t kIdx16Offset = 0x00003400U;
        constexpr uint32_t kIdx8Offset = 0x00003500U;

        // Loader 0 (stride 4): int16_t x, int16_t y for vertices 4..7 -> LevelLabel rect [10..95]x[8..36]
        const std::array<int16_t, 8> posShorts{
            10, 8,  // v4
            95, 8,  // v5
            10, 36, // v6
            95, 36, // v7
        };
        Require(fixture.Memory.WriteBytes(
                    kGuestBase + kShortVertOffset + 4U * 4U,
                    {reinterpret_cast<const uint8_t*>(posShorts.data()), sizeof(posShorts)}),
                "write short vertex buffer");
        // Loader 1 (stride 1): uint8_t tag for vertices 4..7
        const std::array<uint8_t, 4> byteTags{1U, 1U, 1U, 1U};
        Require(fixture.Memory.WriteBytes(
                    kGuestBase + kByteLoaderOffset + 4U, byteTags),
                "write byte loader buffer");
        const std::array<uint16_t, 6> idx16{4U, 5U, 6U, 6U, 5U, 7U};
        Require(fixture.Memory.WriteBytes(
                    kGuestBase + kIdx16Offset,
                    {reinterpret_cast<const uint8_t*>(idx16.data()), sizeof(idx16)}),
                "write 16-bit index buffer");
        const std::array<uint8_t, 6> idx8{4U, 5U, 6U, 6U, 5U, 7U};
        Require(fixture.Memory.WriteBytes(kGuestBase + kIdx8Offset, idx8),
                "write 8-bit index buffer");

        // Program: clip.xy = (1 - y / 120, 1 - x / 160 - biasX), clip.zw = c2.zw.
        // Reads c1 (scale/bias) and c2 (z/w). Leaves c50 unread.
        std::array<uint32_t, 4096> prog{};
        std::array<uint32_t, 4096> swiz{};
        swiz[0] = Asm::Descriptor("xyzw");
        swiz[1] = Asm::Descriptor("xy", "yxyx", "xzxz", "ywyw");
        swiz[2] = Asm::Descriptor("zw");
        prog[0] = Asm::F1(Asm::MOV, Asm::R(3), Asm::C(1), 0, 0);
        prog[1] = Asm::Mad(Asm::O(0), Asm::V(0), Asm::C(1), Asm::R(3), 1);
        prog[2] = Asm::F1(Asm::MOV, Asm::O(0), Asm::C(2), 0, 2);
        prog[3] = Asm::F2(Asm::END, 0, 0);

        auto makeIndexedDraw = [&](bool is16Bit, float biasX, float unreadVal, bool dupReg) {
            Sm3dlPicaDrawPacket draw = MakeDraw(LevelLabel, Pass::Lower);
            draw.Indexed = true;
            draw.Registers[0x201U] = 0x00000016U; // attr0: SignedShort(2) x 2 (0x6), attr1: UnsignedByte(1) x 1 (0x1)
            draw.Registers[0x202U] = (1U << 28U); // 2 attributes
            draw.Registers[0x203U] = kShortVertOffset;
            draw.Registers[0x204U] = 0x00000000U; // comp0 = attr0
            draw.Registers[0x205U] = (4U << 16U) | (1U << 28U);
            draw.Registers[0x206U] = kByteLoaderOffset;
            draw.Registers[0x207U] = 0x00000001U; // comp0 = attr1
            draw.Registers[0x208U] = (1U << 16U) | (1U << 28U);
            draw.Registers[0x227U] = (is16Bit ? 0x80000000U : 0U) | (is16Bit ? kIdx16Offset : kIdx8Offset);
            draw.Registers[0x228U] = 6U;
            draw.Registers[0x22AU] = 0U;
            draw.Registers[0x2B9U] = 1U;
            draw.Registers[0x2BBU] = dupReg ? 0x00000000U : 0x00000010U;
            draw.VertexShader.Program = prog;
            draw.VertexShader.Swizzles = swiz;
            draw.VertexShader.ProgramWordCount = 4U;
            draw.VertexShader.SwizzleWordCount = 3U;
            draw.VertexShader.FloatUniforms[1] = {-1.0F / 120.0F, 1.0F, -1.0F / 160.0F, 1.0F - biasX};
            draw.VertexShader.FloatUniforms[2] = {0.0F, 0.0F, 0.5F, 1.0F};
            draw.VertexShader.FloatUniforms[50] = {unreadVal, unreadVal, unreadVal, unreadVal};
            return draw;
        };

        // Feed Course lower frames using the indexed draw so MeasureNdc caches it.
        const auto runFrameWith = [&](const Sm3dlPicaDrawPacket& testDraw, unsigned frameIdx) {
            const std::vector<Sm3dlPicaDrawPacket> lower{
                MakeDraw(Backdrop, Pass::Lower),
                MakeDraw(StripBackground, Pass::Lower),
                testDraw,
                MakeDraw(StarMedals, Pass::Lower),
                MakeDraw(Lives, Pass::Lower),
                MakeDraw(ReserveBox, Pass::Lower),
                MakeDraw(CameraLeft, Pass::Lower),
                MakeDraw(CameraRight, Pass::Lower),
            };
            FeedCustomLowerFrame(stream, lower, frameIdx);
            return fixture.Queue->TakePendingBatch();
        };

        // Frame 0: warm up lower-pass prediction (start in StarMedals [122..207]x[8..36] via biasX=0.7).
        (void)runFrameWith(makeIndexedDraw(true, 0.7F, 1.0F, false), 0U);
        // Frame 1: miss (16-bit indexed SignedShort + UnsignedByte -> StarMedals slot [122..207]x[8..36]).
        const auto b1 = runFrameWith(makeIndexedDraw(true, 0.7F, 1.0F, false), 1U);
        const auto p1 = composer.LastPlacedElements();
        // Frame 2: unread uniform c50 changes -> must hit MeasureMemo identically!
        const auto b2 = runFrameWith(makeIndexedDraw(true, 0.7F, 99.0F, false), 2U);
        const auto p2 = composer.LastPlacedElements();
        // Frame 3: 8-bit indexed identical geometry -> same bounds & viewport!
        const auto b3 = runFrameWith(makeIndexedDraw(false, 0.7F, 1.0F, false), 3U);
        const auto p3 = composer.LastPlacedElements();
        // Frame 4: read uniform c1.w changes (shifts x into Lives [234..319]x[8..36]) -> must invalidate memo!
        const auto b4 = runFrameWith(makeIndexedDraw(true, 1.4F, 1.0F, false), 4U);
        const auto p4 = composer.LastPlacedElements();
        // Frame 5: duplicate InputRegisterByAttribute (fallback path) -> must not crash!
        const auto b5 = runFrameWith(makeIndexedDraw(true, 0.7F, 1.0F, true), 5U);

        Require(b1.Draws.size() == b2.Draws.size() && b1.Draws.size() == b3.Draws.size(),
                "indexed batched fetch / unread uniform change altered draw count");
        Require(!p1.empty() && !p2.empty() && !p3.empty() && !p4.empty() && b5.Draws.size() >= 2U,
                "expected placed lower elements in batched fetch test");
        Require(p1[0].Rule == "star_medals" && Near(p1[0].Bounds.Left, 122.0F, 0.5F) &&
                    Near(p1[0].Bounds.Right, 207.0F, 0.5F) && Near(p1[0].Bounds.Top, 8.0F, 0.5F) &&
                    Near(p1[0].Bounds.Bottom, 36.0F, 0.5F),
                "16-bit indexed SignedShort batched fetch produced wrong bounds");
        Require(p2[0].Rule == p1[0].Rule && SameViewport(b1.Draws[2].State.Viewport, b2.Draws[2].State.Viewport) &&
                    Near(p1[0].Bounds.Left, p2[0].Bounds.Left, 1.0e-3F) &&
                    Near(p1[0].Bounds.Right, p2[0].Bounds.Right, 1.0e-3F),
                "unread uniform change altered composed placement");
        Require(p3[0].Rule == p1[0].Rule && SameViewport(b1.Draws[2].State.Viewport, b3.Draws[2].State.Viewport) &&
                    Near(p1[0].Bounds.Left, p3[0].Bounds.Left, 1.0e-3F) &&
                    Near(p1[0].Bounds.Right, p3[0].Bounds.Right, 1.0e-3F),
                "8-bit indexed draw diverged from 16-bit indexed draw");
        // b4 moved the sprite from StarMedals into Lives: rule & viewport must differ!
        Require(p4[0].Rule == "lives" && Near(p4[0].Bounds.Left, 234.0F, 0.5F) &&
                    !SameViewport(b1.Draws[2].State.Viewport, b4.Draws[2].State.Viewport),
                "read uniform change did not invalidate MeasureMemo");

        // Exercise >256 MeasureMemo inserts (wraparound eviction + bucket Relink with
        // identical vertex-input key and distinct read float uniforms), then re-query
        // a recent entry and verify exact bounds and rule.
        for (unsigned i = 0U; i < 270U; ++i) {
            const float shift = (i == 269U) ? 1.4F : (0.65F + static_cast<float>(i % 40U) * 0.002F);
            (void)runFrameWith(makeIndexedDraw(true, shift, 1.0F, false), 10U + i);
        }
        const auto bWrap = runFrameWith(makeIndexedDraw(true, 1.4F, 1.0F, false), 290U);
        const auto pWrap = composer.LastPlacedElements();
        Require(!pWrap.empty() && pWrap[0].Rule == "lives" &&
                    Near(pWrap[0].Bounds.Left, 234.0F, 0.5F) &&
                    SameViewport(b4.Draws[2].State.Viewport, bWrap.Draws[2].State.Viewport),
                "MeasureMemo bucket wraparound returned wrong bounds");

        // Moving sprite sharing the same vertex-input key as static HUD icons
        // across 260 frames must overwrite its stale same-key slot in place
        // without evicting the static HUD entries or corrupting bounds.
        {
            const std::array<float, 10> staticShifts{
                0.660F, 0.665F, 0.670F, 0.675F, 0.680F,
                0.685F, 0.690F, 0.695F, 0.700F, 1.380F};
            auto buildMixedLower = [&](float movingShift, bool extraSameFrameMoves) {
                std::vector<Sm3dlPicaDrawPacket> lower{
                    MakeDraw(Backdrop, Pass::Lower),
                    MakeDraw(StripBackground, Pass::Lower),
                };
                for (const float s : staticShifts) {
                    lower.push_back(makeIndexedDraw(true, s, 1.0F, false));
                }
                lower.push_back(makeIndexedDraw(true, movingShift, 1.0F, false));
                if (extraSameFrameMoves) {
                    for (unsigned k = 0U; k < 20U; ++k) {
                        lower.push_back(makeIndexedDraw(true, 0.640F + static_cast<float>(k) * 0.002F, 1.0F, false));
                    }
                }
                lower.push_back(MakeDraw(StarMedals, Pass::Lower));
                lower.push_back(MakeDraw(Lives, Pass::Lower));
                lower.push_back(MakeDraw(ReserveBox, Pass::Lower));
                lower.push_back(MakeDraw(CameraLeft, Pass::Lower));
                lower.push_back(MakeDraw(CameraRight, Pass::Lower));
                return lower;
            };
            // Warm static icons for 2 frames so FrameState marks them hit.
            FeedCustomLowerFrame(stream, buildMixedLower(0.650F, false), 300U);
            (void)fixture.Queue->TakePendingBatch();
            FeedCustomLowerFrame(stream, buildMixedLower(0.655F, false), 301U);
            const auto baselineMixed = fixture.Queue->TakePendingBatch();
            const auto baselinePlaced = composer.LastPlacedElements();
            Require(baselinePlaced.size() >= staticShifts.size() + 1U,
                    "expected placed elements for static + moving sprites");
            for (unsigned f = 0U; f < 260U; ++f) {
                const float movingShift = 0.640F + static_cast<float>(f % 45U) * 0.001F;
                FeedCustomLowerFrame(stream, buildMixedLower(movingShift, f == 259U), 302U + f);
                (void)fixture.Queue->TakePendingBatch();
            }
            FeedCustomLowerFrame(stream, buildMixedLower(0.655F, false), 570U);
            const auto afterMixed = fixture.Queue->TakePendingBatch();
            const auto afterPlaced = composer.LastPlacedElements();
            Require(afterMixed.Draws.size() == baselineMixed.Draws.size() &&
                        afterPlaced.size() == baselinePlaced.size(),
                    "moving-sprite soak changed placed element count");
            for (size_t idx = 0U; idx <= staticShifts.size(); ++idx) {
                Require(Near(afterPlaced[idx].Bounds.Left, baselinePlaced[idx].Bounds.Left, 1.0e-3F) &&
                            Near(afterPlaced[idx].Bounds.Right, baselinePlaced[idx].Bounds.Right, 1.0e-3F) &&
                            SameViewport(afterMixed.Draws[2U + idx].State.Viewport,
                                         baselineMixed.Draws[2U + idx].State.Viewport),
                        "static HUD or moving sprite bounds drifted after 260-frame soak");
            }
        }

        // StaticFlatFactsCache in NoteFlatRows: positive hit, OutputMask
        // invalidation, BooleanUniforms invalidation, PositionRegister
        // invalidation, and negative MOVA shader fallback.
        {
            std::array<uint32_t, 4096> flatProg{};
            std::array<uint32_t, 4096> flatSwiz{};
            flatSwiz[0] = Asm::Descriptor("xyzw");
            flatSwiz[1] = Asm::Descriptor("xy", "yxyx", "xzxz", "ywyw");
            flatSwiz[2] = Asm::Descriptor("zw");
            flatProg[0] = Asm::F1(Asm::MOV, Asm::R(3), Asm::C(1), 0, 0);
            flatProg[1] = Asm::F3(Asm::IFU, 5U, 1U, 0U);
            flatProg[2] = Asm::F1(Asm::MOV, Asm::R(4), Asm::C(4), 0, 0);
            flatProg[3] = Asm::Mad(Asm::O(1), Asm::V(0), Asm::C(4), Asm::R(4), 1);
            flatProg[4] = Asm::F1(Asm::MOV, Asm::O(1), Asm::C(5), 0, 2);
            flatProg[5] = Asm::F1(Asm::MOV, Asm::O(1), Asm::C(6), 0, 0);
            flatProg[6] = Asm::Mad(Asm::O(0), Asm::V(0), Asm::C(1), Asm::R(3), 1);
            flatProg[7] = Asm::F1(Asm::MOV, Asm::O(0), Asm::C(2), 0, 2);
            flatProg[8] = Asm::F2(Asm::END, 0, 0);

            auto makeFlatDraw = [&](uint32_t outputMask, bool b0, bool posInO1) {
                Sm3dlPicaDrawPacket draw = makeIndexedDraw(true, 0.7F, 1.0F, false);
                draw.VertexShader.Program = flatProg;
                draw.VertexShader.Swizzles = flatSwiz;
                draw.VertexShader.ProgramWordCount = 9U;
                draw.VertexShader.SwizzleWordCount = 3U;
                draw.VertexShader.BooleanUniforms[0] = b0;
                draw.VertexShader.FloatUniforms[4] = draw.VertexShader.FloatUniforms[1];
                draw.VertexShader.FloatUniforms[5] = draw.VertexShader.FloatUniforms[2];
                draw.VertexShader.FloatUniforms[6] = {1.0F, 0.75F, 0.5F, 0.25F};
                draw.Registers[0x2BDU] = outputMask;
                if (posInO1) {
                    // Swap semantics so o0 carries RGBA (8..11) and o1 carries position (0..3).
                    draw.Registers[0x050U] = 0x0B0A0908U;
                    draw.Registers[0x051U] = 0x03020100U;
                } else {
                    draw.Registers[0x050U] = 0x03020100U;
                    draw.Registers[0x051U] = 0x0B0A0908U;
                }
                return draw;
            };

            const auto bf1 = runFrameWith(makeFlatDraw(0x1U, false, false), 600U);
            const auto bf2 = runFrameWith(makeFlatDraw(0x1U, false, false), 601U);
            const auto& f1 = bf1.Draws[2].State.FlatRows;
            const auto& f2 = bf2.Draws[2].State.FlatRows;
            Require(f1.Known && f2.Known &&
                        f1.PositionOnly == f2.PositionOnly && f1.Read == f2.Read &&
                        ((f1.PositionOnly[0] & ((uint64_t{1} << 1U) | (uint64_t{1} << 2U))) ==
                         ((uint64_t{1} << 1U) | (uint64_t{1} << 2U))),
                    "StaticFlatFactsCache failed positive static hit");

            // Enabling o1 (OutputMask 0x3) with b0=false adds c6 to other outputs (not PositionOnly).
            const auto bfMask = runFrameWith(makeFlatDraw(0x3U, false, false), 602U);
            const auto& fMask = bfMask.Draws[2].State.FlatRows;
            Require(fMask.Known &&
                        (fMask.Read[0] & (uint64_t{1} << 6U)) != 0U &&
                        (fMask.Read[0] & (uint64_t{1} << 4U)) == 0U &&
                        (fMask.PositionOnly[0] & (uint64_t{1} << 6U)) == 0U,
                    "StaticFlatFactsCache did not invalidate on OutputMask change");

            // Toggling BooleanUniforms[0] switches o1 from c6 to c4/c5.
            const auto bfBool = runFrameWith(makeFlatDraw(0x3U, true, false), 603U);
            const auto& fBool = bfBool.Draws[2].State.FlatRows;
            Require(fBool.Known &&
                        (fBool.Read[0] & (uint64_t{1} << 4U)) != 0U &&
                        (fBool.Read[0] & (uint64_t{1} << 6U)) == 0U &&
                        (fBool.PositionOnly[0] & (uint64_t{1} << 4U)) == 0U,
                    "StaticFlatFactsCache did not invalidate on BooleanUniforms change");

            // Swapping PositionRegister to o1 makes c4/c5 position-only instead of c1/c2.
            const auto bfPos = runFrameWith(makeFlatDraw(0x3U, true, true), 604U);
            const auto& fPos = bfPos.Draws[2].State.FlatRows;
            Require(fPos.Known &&
                        (fPos.PositionOnly[0] & ((uint64_t{1} << 4U) | (uint64_t{1} << 5U))) ==
                            ((uint64_t{1} << 4U) | (uint64_t{1} << 5U)) &&
                        (fPos.PositionOnly[0] & (uint64_t{1} << 1U)) == 0U,
                    "StaticFlatFactsCache did not invalidate on PositionRegister change");

            // Dynamic MOVA shader (MakeDraw uses MOVA a0.x) hits negative IsStatic=false
            // cache entry on repeated frames and still populates exact per-vertex FlatRows.
            const auto bfMova1 = runFrameWith(MakeDraw(LevelLabel, Pass::Lower), 605U);
            const auto bfMova2 = runFrameWith(MakeDraw(LevelLabel, Pass::Lower), 606U);
            Require(bfMova1.Draws[2].State.FlatRows.Known &&
                        bfMova2.Draws[2].State.FlatRows.Known &&
                        bfMova1.Draws[2].State.FlatRows.PositionOnly ==
                            bfMova2.Draws[2].State.FlatRows.PositionOnly &&
                        bfMova1.Draws[2].State.FlatRows.Read ==
                            bfMova2.Draws[2].State.FlatRows.Read,
                    "StaticFlatFactsCache negative MOVA fallback diverged");
        }
    }
}

void TestMeasureNdcMemoEquivalence() {
    gSection = "measure-ndc-equivalence";

    auto sameBoundsExact = [](const auto& a, const auto& b) -> bool {
        if (a.Known != b.Known || a.Any != b.Any ||
            a.Perspective != b.Perspective || a.FarOutside != b.FarOutside) {
            return false;
        }
        if (!a.Any) return true;
        return std::memcmp(&a.MinX, &b.MinX, sizeof(float)) == 0 &&
               std::memcmp(&a.MaxX, &b.MaxX, sizeof(float)) == 0 &&
               std::memcmp(&a.MinY, &b.MinY, sizeof(float)) == 0 &&
               std::memcmp(&a.MaxY, &b.MaxY, sizeof(float)) == 0;
    };

    uint64_t rng = 0x5EED1234C0FFEE11ULL;
    auto nextU64 = [&]() -> uint64_t {
        rng ^= rng >> 12U;
        rng ^= rng << 25U;
        rng ^= rng >> 27U;
        return rng * 0x2545F4914F6CDD1DULL;
    };
    auto nextRange = [&](uint32_t bound) -> uint32_t {
        return static_cast<uint32_t>(nextU64() % bound);
    };
    auto nextFloat = [&](float lo, float hi) -> float {
        const float t = static_cast<float>(nextU64() & 0xFFFFU) / 65535.0F;
        return lo + t * (hi - lo);
    };

    // Build 5 distinct vertex programs:
    //  0: linear blend reading 10 uniform rows + v0 + v1 + v2 -> o0
    //  1: IFU on b0 selecting between c10 and c11, reading 16 uniform rows -> o0
    //  2: LOOP on i0 adding c12 (i0.x + 1) times -> o0
    //  3: MOVA a0.x from c15 indexing c30..c33 + 24 uniform rows -> o0
    //  4: writes position into o1 (semantics swapped) and color into o0
    std::array<Sm3dlPicaShaderState, 5> basePrograms{};
    for (size_t p = 0; p < basePrograms.size(); ++p) {
        auto& sh = basePrograms[p];
        sh.Swizzles[0] = Asm::Descriptor("xyzw");
        sh.Swizzles[1] = Asm::Descriptor("xy", "yxyx", "xzxz", "ywyw");
        sh.Swizzles[2] = Asm::Descriptor("zw");
        sh.Swizzles[3] = Asm::Descriptor("x", "xxxx");
        sh.SwizzleWordCount = 4U;
        size_t pc = 0U;
        if (p == 0U) {
            sh.Program[pc++] = Asm::F1(Asm::MOV, Asm::R(2), Asm::C(20U), 0, 0);
            for (uint32_t r = 1U; r < 10U; ++r) {
                sh.Program[pc++] = Asm::F1(Asm::ADD, Asm::R(2), Asm::C(20U + r), Asm::R(2), 0);
            }
            sh.Program[pc++] = Asm::F1(Asm::ADD, Asm::R(2), Asm::R(2), Asm::V(1), 0);
            sh.Program[pc++] = Asm::F1(Asm::ADD, Asm::R(2), Asm::R(2), Asm::V(2), 0);
            sh.Program[pc++] = Asm::F1(Asm::MUL, Asm::R(2), Asm::C(3), Asm::R(2), 0);
            sh.Program[pc++] = Asm::F1(Asm::ADD, Asm::R(3), Asm::C(1), Asm::R(2), 0);
            sh.Program[pc++] = Asm::Mad(Asm::O(0), Asm::V(0), Asm::C(1), Asm::R(3), 1);
            sh.Program[pc++] = Asm::F1(Asm::MOV, Asm::O(0), Asm::C(2), 0, 2);
            sh.Program[pc++] = Asm::F2(Asm::END, 0, 0);
        } else if (p == 1U) {
            sh.Program[pc++] = Asm::F1(Asm::MOV, Asm::R(2), Asm::C(20U), 0, 0);
            for (uint32_t r = 1U; r < 16U; ++r) {
                sh.Program[pc++] = Asm::F1(Asm::ADD, Asm::R(2), Asm::C(20U + r), Asm::R(2), 0);
            }
            const uint32_t ifIdx = static_cast<uint32_t>(pc);
            sh.Program[pc++] = Asm::F3(Asm::IFU, ifIdx + 2U, 1U, 0U);
            sh.Program[pc++] = Asm::F1(Asm::ADD, Asm::R(2), Asm::C(10U), Asm::R(2), 0);
            sh.Program[pc++] = Asm::F1(Asm::ADD, Asm::R(2), Asm::C(11U), Asm::R(2), 0);
            sh.Program[pc++] = Asm::F1(Asm::ADD, Asm::R(2), Asm::R(2), Asm::V(1), 0);
            sh.Program[pc++] = Asm::F1(Asm::MUL, Asm::R(2), Asm::C(3), Asm::R(2), 0);
            sh.Program[pc++] = Asm::F1(Asm::ADD, Asm::R(3), Asm::C(1), Asm::R(2), 0);
            sh.Program[pc++] = Asm::Mad(Asm::O(0), Asm::V(0), Asm::C(1), Asm::R(3), 1);
            sh.Program[pc++] = Asm::F1(Asm::MOV, Asm::O(0), Asm::C(2), 0, 2);
            sh.Program[pc++] = Asm::F2(Asm::END, 0, 0);
        } else if (p == 2U) {
            sh.Program[pc++] = Asm::F1(Asm::MOV, Asm::R(2), Asm::C(20U), 0, 0);
            const uint32_t loopIdx = static_cast<uint32_t>(pc);
            sh.Program[pc++] = Asm::F3(Asm::LOOP, loopIdx + 1U, 0U, 0U);
            sh.Program[pc++] = Asm::F1(Asm::ADD, Asm::R(2), Asm::C(12U), Asm::R(2), 0);
            sh.Program[pc++] = Asm::F1(Asm::ADD, Asm::R(2), Asm::R(2), Asm::V(1), 0);
            sh.Program[pc++] = Asm::F1(Asm::MUL, Asm::R(2), Asm::C(3), Asm::R(2), 0);
            sh.Program[pc++] = Asm::F1(Asm::ADD, Asm::R(3), Asm::C(1), Asm::R(2), 0);
            sh.Program[pc++] = Asm::Mad(Asm::O(0), Asm::V(0), Asm::C(1), Asm::R(3), 1);
            sh.Program[pc++] = Asm::F1(Asm::MOV, Asm::O(0), Asm::C(2), 0, 2);
            sh.Program[pc++] = Asm::F2(Asm::END, 0, 0);
        } else if (p == 3U) {
            sh.Program[pc++] = Asm::F1(Asm::MOVA, 0, Asm::C(15U), 0, 3);
            sh.Program[pc++] = Asm::F1(Asm::MOV, Asm::R(2), Asm::C(30U), 0, 0, Asm::A0X);
            for (uint32_t r = 0U; r < 24U; ++r) {
                sh.Program[pc++] = Asm::F1(Asm::ADD, Asm::R(2), Asm::C(40U + r), Asm::R(2), 0);
            }
            sh.Program[pc++] = Asm::F1(Asm::ADD, Asm::R(2), Asm::R(2), Asm::V(1), 0);
            sh.Program[pc++] = Asm::F1(Asm::MUL, Asm::R(2), Asm::C(3), Asm::R(2), 0);
            sh.Program[pc++] = Asm::F1(Asm::ADD, Asm::R(3), Asm::C(1), Asm::R(2), 0);
            sh.Program[pc++] = Asm::Mad(Asm::O(0), Asm::V(0), Asm::C(1), Asm::R(3), 1);
            sh.Program[pc++] = Asm::F1(Asm::MOV, Asm::O(0), Asm::C(2), 0, 2);
            sh.Program[pc++] = Asm::F1(Asm::MOV, Asm::O(1), Asm::C(40U), 0, 0);
            sh.Program[pc++] = Asm::F2(Asm::END, 0, 0);
        } else {
            sh.Program[pc++] = Asm::F1(Asm::MOV, Asm::O(0), Asm::C(16U), 0, 0);
            sh.Program[pc++] = Asm::F1(Asm::MOV, Asm::R(3), Asm::C(1), 0, 0);
            sh.Program[pc++] = Asm::Mad(Asm::O(1), Asm::V(0), Asm::C(1), Asm::R(3), 1);
            sh.Program[pc++] = Asm::F1(Asm::MOV, Asm::O(1), Asm::C(2), 0, 2);
            sh.Program[pc++] = Asm::F2(Asm::END, 0, 0);
        }
        sh.ProgramWordCount = pc;
        sh.IntegerUniforms[0] = {1U, 0U, 1U, 0U};
        sh.FloatUniforms[1] = {-1.0F / 120.0F, 1.0F, -1.0F / 160.0F, 1.0F};
        sh.FloatUniforms[2] = {0.0F, 0.0F, 0.5F, 1.0F};
        sh.FloatUniforms[3] = {0.002F, 0.002F, 0.002F, 0.002F};
        sh.FloatUniforms[10] = {1.0F, 2.0F, 3.0F, 4.0F};
        sh.FloatUniforms[11] = {-2.0F, 1.5F, -1.0F, 0.5F};
        sh.FloatUniforms[12] = {0.25F, -0.5F, 0.75F, 0.1F};
        sh.FloatUniforms[15] = {0.0F, 0.0F, 0.0F, 0.0F};
        sh.FloatUniforms[16] = {1.0F, 0.5F, 0.25F, 1.0F};
        for (uint32_t r = 20U; r < 70U; ++r) {
            sh.FloatUniforms[r] = {
                static_cast<float>(r) * 0.01F,
                static_cast<float>(p + 1U) * 0.02F,
                -0.01F * static_cast<float>(r & 7U),
                0.5F,
            };
        }
    }

    auto runSuite = [&](bool withAliases) {
        NativeA32Memory memory;
        std::string error;
        Require(memory.MapRegion({"ram", kGuestBase, kMemorySize, true, false}, &error), error);
        std::vector<Sm3dlPicaPhysicalMemoryRegion> regions{
            Sm3dlPicaPhysicalMemoryRegion{kPhysicalBase, kGuestBase, kMemorySize}};
        if (withAliases) {
            // Add a second guest alias covering the same physical span so HasPhysicalAliases() == true.
            constexpr uint32_t kAliasGuestBase = 0x30000000U;
            Require(memory.MapRegion({"ram_alias", kAliasGuestBase, kMemorySize, true, false}, &error), error);
            regions.push_back(Sm3dlPicaPhysicalMemoryRegion{kPhysicalBase, kAliasGuestBase, kMemorySize});
        }
        Sm3dlPicaPhysicalMemoryView physView(memory, std::move(regions));
        Require(physView.HasPhysicalAliases() == withAliases, "unexpected alias state");
        Sm3dlNativePicaSubmissionQueue queue(physView, true);
        CtrSingleScreenComposer composer(queue, physView);

        struct RandSprite {
            std::array<uint32_t, 0x300> Registers{};
            Sm3dlPicaShaderState Shader;
            std::array<std::array<float, 4>, 96> Floats{};
            std::array<std::array<float, 4>, 16> Defaults{};
            bool Indexed = false;
            uint32_t VtxOff0 = 0;
            uint32_t VtxOff1 = 0;
            uint32_t IdxOff = 0;
            uint32_t VtxCount = 6;
            uint32_t LoaderMode = 0; // 0=1-loader, 1=2-loader, 2=0-loader(defaults), 3=5-loader, 4=dupReg
            bool UseShortPos = false;
        };

        auto writeSpriteVtx = [&](const RandSprite& s, float xBase, float yBase, float extra) {
            if (s.LoaderMode == 0U || s.LoaderMode == 4U) {
                const uint32_t stride = s.UseShortPos ? 20U : 28U;
                std::vector<uint8_t> vb(static_cast<size_t>(s.VtxCount + 8U) * stride, 0U);
                for (uint32_t v = 0; v < s.VtxCount + 8U; ++v) {
                    uint8_t* dst = vb.data() + static_cast<size_t>(v) * stride;
                    const float x = xBase + static_cast<float>(v & 3U) * 20.0F;
                    const float y = yBase + static_cast<float>((v >> 1U) & 3U) * 15.0F;
                    if (s.UseShortPos) {
                        const int16_t px = static_cast<int16_t>(x);
                        const int16_t py = static_cast<int16_t>(y);
                        std::memcpy(dst, &px, 2U);
                        std::memcpy(dst + 2U, &py, 2U);
                        const std::array<float, 4> uv{extra, static_cast<float>(v) * 0.05F, 0.25F, 1.0F};
                        std::memcpy(dst + 4U, uv.data(), 16U);
                    } else {
                        const std::array<float, 3> pos{x, y, 0.0F};
                        const std::array<float, 4> uv{extra, static_cast<float>(v) * 0.05F, 0.25F, 1.0F};
                        std::memcpy(dst, pos.data(), 12U);
                        std::memcpy(dst + 12U, uv.data(), 16U);
                    }
                }
                Require(memory.WriteBytes(kGuestBase + s.VtxOff0, vb), "write vb0");
                if (withAliases) {
                    Require(memory.WriteBytes(0x30000000U + s.VtxOff0, vb), "write vb0 alias");
                }
            } else if (s.LoaderMode == 1U) {
                std::vector<uint8_t> vb0(static_cast<size_t>(s.VtxCount + 8U) * 12U, 0U);
                std::vector<uint8_t> vb1(static_cast<size_t>(s.VtxCount + 8U) * 16U, 0U);
                for (uint32_t v = 0; v < s.VtxCount + 8U; ++v) {
                    const std::array<float, 3> pos{
                        xBase + static_cast<float>(v & 3U) * 25.0F,
                        yBase + static_cast<float>((v >> 1U) & 3U) * 18.0F,
                        0.0F};
                    const std::array<float, 4> uv{extra, static_cast<float>(v) * 0.1F, 0.5F, 1.0F};
                    std::memcpy(vb0.data() + static_cast<size_t>(v) * 12U, pos.data(), 12U);
                    std::memcpy(vb1.data() + static_cast<size_t>(v) * 16U, uv.data(), 16U);
                }
                Require(memory.WriteBytes(kGuestBase + s.VtxOff0, vb0), "write 2-loader vb0");
                Require(memory.WriteBytes(kGuestBase + s.VtxOff1, vb1), "write 2-loader vb1");
                if (withAliases) {
                    Require(memory.WriteBytes(0x30000000U + s.VtxOff0, vb0), "write alias vb0");
                    Require(memory.WriteBytes(0x30000000U + s.VtxOff1, vb1), "write alias vb1");
                }
            } else if (s.LoaderMode == 3U) {
                // 5 active loaders (forces > kMaxMeasureVersionLoaders content fallback!)
                for (uint32_t l = 0; l < 5U; ++l) {
                    std::vector<uint8_t> vb(static_cast<size_t>(s.VtxCount + 8U) * 16U, 0U);
                    for (uint32_t v = 0; v < s.VtxCount + 8U; ++v) {
                        const std::array<float, 4> val{
                            l == 0U ? (xBase + static_cast<float>(v & 3U) * 16.0F) : extra,
                            l == 0U ? (yBase + static_cast<float>((v >> 1U) & 3U) * 12.0F) : static_cast<float>(l),
                            0.0F, 1.0F};
                        std::memcpy(vb.data() + static_cast<size_t>(v) * 16U, val.data(), 16U);
                    }
                    const uint32_t off = s.VtxOff0 + l * 0x400U;
                    Require(memory.WriteBytes(kGuestBase + off, vb), "write 5-loader vb");
                    if (withAliases) {
                        Require(memory.WriteBytes(0x30000000U + off, vb), "write 5-loader alias");
                    }
                }
            }
        };

        auto writeSpriteIdx = [&](const RandSprite& s, bool is16Bit, uint32_t baseIdx) {
            if (is16Bit) {
                std::vector<uint16_t> ib(s.VtxCount);
                for (uint32_t i = 0; i < s.VtxCount; ++i) {
                    ib[i] = static_cast<uint16_t>(baseIdx + (i % 6U));
                }
                const std::span<const uint8_t> bytes{
                    reinterpret_cast<const uint8_t*>(ib.data()), ib.size() * sizeof(uint16_t)};
                Require(memory.WriteBytes(kGuestBase + s.IdxOff, bytes), "write ib16");
                if (withAliases) Require(memory.WriteBytes(0x30000000U + s.IdxOff, bytes), "write ib16 alias");
            } else {
                std::vector<uint8_t> ib(s.VtxCount);
                for (uint32_t i = 0; i < s.VtxCount; ++i) {
                    ib[i] = static_cast<uint8_t>(baseIdx + (i % 6U));
                }
                Require(memory.WriteBytes(kGuestBase + s.IdxOff, ib), "write ib8");
                if (withAliases) Require(memory.WriteBytes(0x30000000U + s.IdxOff, ib), "write ib8 alias");
            }
        };

        constexpr size_t kSpritePool = 36U;
        std::vector<RandSprite> sprites(kSpritePool);
        for (size_t i = 0; i < kSpritePool; ++i) {
            auto& s = sprites[i];
            const size_t progIdx = i % basePrograms.size();
            s.Shader = basePrograms[progIdx];
            s.Shader.FloatUniforms.CopyTo(s.Floats);
            for (auto& d : s.Defaults) d = {0.2F, 0.3F, 0.4F, 1.0F};
            s.Defaults[0] = {40.0F + static_cast<float>(i), 30.0F, 0.0F, 1.0F};
            s.Defaults[2] = {0.5F, -0.25F, 0.1F, 1.0F};
            s.VtxCount = 6U * (1U + static_cast<uint32_t>(i % 6U));
            s.Indexed = (i % 3U) != 0U;
            const bool is16Bit = (i & 1U) == 0U;
            s.VtxOff0 = 0x00020000U + static_cast<uint32_t>(i) * 0x2000U;
            s.VtxOff1 = s.VtxOff0 + 0x1000U;
            s.IdxOff = 0x00100000U + static_cast<uint32_t>(i) * 0x200U;
            if (i == 0U) s.LoaderMode = 2U;       // 0 active loaders (default-only)
            else if (i == 1U) s.LoaderMode = 3U;  // 5 active loaders (content fallback)
            else if (i == 2U) s.LoaderMode = 4U;  // duplicate InputRegisterByAttribute
            else s.LoaderMode = (i & 1U);         // 0 or 1 (1 or 2 active loaders)
            s.UseShortPos = (s.LoaderMode == 0U) && ((i % 4U) == 0U);

            auto& r = s.Registers;
            r[0x04FU] = 1U;
            if (progIdx == 4U) {
                r[0x050U] = 0x0B0A0908U;
                r[0x051U] = 0x03020100U;
                r[0x2BDU] = 0x3U;
            } else {
                r[0x050U] = 0x03020100U;
                r[0x051U] = 0x0B0A0908U;
                r[0x2BDU] = (progIdx == 3U) ? 0x3U : 0x1U;
            }
            r[0x200U] = kPhysicalBase >> 3U;
            if (s.LoaderMode == 2U) {
                r[0x201U] = 0x00000FFBU;
                r[0x202U] = (2U << 28U) | (0x7U << 16U); // all 3 default!
                r[0x2B9U] = 2U;
                r[0x2BBU] = 0x00000210U;
            } else if (s.LoaderMode == 3U) {
                r[0x201U] = 0x000FFFFFU; // 5 float4 attrs
                r[0x202U] = (4U << 28U);
                for (uint32_t l = 0; l < 5U; ++l) {
                    r[0x203U + l * 3U] = s.VtxOff0 + l * 0x400U;
                    r[0x204U + l * 3U] = l;
                    r[0x205U + l * 3U] = (16U << 16U) | (1U << 28U);
                }
                r[0x2B9U] = 4U;
                r[0x2BBU] = 0x00043210U;
            } else if (s.LoaderMode == 1U) {
                r[0x201U] = 0x00000FFBU;
                r[0x202U] = (2U << 28U) | (1U << 18U); // attr2 default
                r[0x203U] = s.VtxOff0;
                r[0x204U] = 0x00000000U;
                r[0x205U] = (12U << 16U) | (1U << 28U);
                r[0x206U] = s.VtxOff1;
                r[0x207U] = 0x00000001U;
                r[0x208U] = (16U << 16U) | (1U << 28U);
                r[0x2B9U] = 2U;
                r[0x2BBU] = 0x00000210U;
            } else {
                const uint32_t fmt0 = s.UseShortPos ? 0x6U : 0xBU;
                const uint32_t stride = s.UseShortPos ? 20U : 28U;
                r[0x201U] = 0x00000FF0U | fmt0;
                r[0x202U] = (2U << 28U) | (1U << 18U); // attr2 default
                r[0x203U] = s.VtxOff0;
                r[0x204U] = 0x00000010U;
                r[0x205U] = (stride << 16U) | (2U << 28U);
                r[0x2B9U] = 2U;
                r[0x2BBU] = (s.LoaderMode == 4U) ? 0x00000100U : 0x00000210U;
            }
            r[0x227U] = s.Indexed ? ((is16Bit ? 0x80000000U : 0U) | s.IdxOff) : 0U;
            r[0x228U] = s.VtxCount;
            r[0x22AU] = s.Indexed ? 0U : (i % 3U);
            r[0x2BAU] = 0U;

            writeSpriteVtx(s, 10.0F + static_cast<float>(i) * 4.0F, 12.0F + static_cast<float>(i & 7U) * 8.0F,
                           static_cast<float>(i) * 0.1F);
            if (s.Indexed) writeSpriteIdx(s, is16Bit, 0U);
        }

        // First verify same-byte rewrite + unrelated same-page write refreshes version hit cleanly.
        if (!withAliases) {
            auto& sp = sprites[4];
            Sm3dlPicaDecodedDrawState st;
            Require(DecodeSm3dlPicaDrawState(sp.Registers, sp.Indexed, st, &error), error);
            const auto b0 = CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, sp.Registers, sp.Shader, sp.Floats, sp.Defaults, sp.Indexed, st, false);
            const auto ref0 = CtrSingleScreenMeasureTestHook::MeasureNdcUncached(
                composer, sp.Registers, sp.Shader, sp.Floats, sp.Defaults, sp.Indexed, st, false);
            Require(sameBoundsExact(b0, ref0), "initial sprite bounds mismatch");
            const uint64_t vhBefore = CtrSingleScreenMeasureTestHook::VersionHits(composer);
            const auto b1 = CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, sp.Registers, sp.Shader, sp.Floats, sp.Defaults, sp.Indexed, st, false);
            Require(sameBoundsExact(b1, ref0), "second sprite bounds mismatch");
            Require(CtrSingleScreenMeasureTestHook::VersionHits(composer) == vhBefore + 1U,
                    "expected zero-gather version hit on unchanged sprite");
            Require(!CtrSingleScreenMeasureTestHook::LastGatheredValid(composer),
                    "version hit should not have gathered vertices");
            // Unrelated write in the same 4 KB page bumps page generation without changing vertex bytes.
            const std::array<uint8_t, 4> tag{0xAAU, 0xBBU, 0xCCU, 0xDDU};
            Require(memory.WriteBytes(kGuestBase + sp.VtxOff0 + 0xF00U, tag), "write same-page tag");
            const uint64_t missesBefore = CtrSingleScreenMeasureTestHook::Misses(composer);
            const auto b2 = CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, sp.Registers, sp.Shader, sp.Floats, sp.Defaults, sp.Indexed, st, false);
            Require(sameBoundsExact(b2, ref0), "same-page unrelated write bounds mismatch");
            Require(CtrSingleScreenMeasureTestHook::Misses(composer) == missesBefore,
                    "same-page unrelated write should content-hit without re-evaluating shader");
            // Following frame must return to zero-gather version hit after in-place gen refresh!
            const uint64_t vhAfterRefresh = CtrSingleScreenMeasureTestHook::VersionHits(composer);
            const auto b3 = CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, sp.Registers, sp.Shader, sp.Floats, sp.Defaults, sp.Indexed, st, false);
            Require(sameBoundsExact(b3, ref0), "post-refresh bounds mismatch");
            Require(CtrSingleScreenMeasureTestHook::VersionHits(composer) == vhAfterRefresh + 1U,
                    "expected version hit immediately after content-hit generation refresh");

            // Shared unit-quad vertex buffer drawn 24 times with 24 distinct float
            // uniform translations (well past kMaxVersionCandidates) must hit
            // Layer 1 VersionHits on every single sprite on the next frame!
            {
                auto shared = sp;
                Sm3dlPicaDecodedDrawState sharedSt;
                Require(DecodeSm3dlPicaDrawState(shared.Registers, shared.Indexed, sharedSt, &error), error);
                constexpr size_t kSharedQuads = 24U;
                std::vector<std::remove_const_t<decltype(b0)>> expected(kSharedQuads);
                for (size_t q = 0U; q < kSharedQuads; ++q) {
                    shared.Floats[0][3] = -0.8F + 0.06F * static_cast<float>(q);
                    shared.Floats[1][3] = -0.5F + 0.04F * static_cast<float>(q);
                    expected[q] = CtrSingleScreenMeasureTestHook::MeasureNdcUncached(
                        composer, shared.Registers, shared.Shader, shared.Floats, shared.Defaults, shared.Indexed,
                        sharedSt, false);
                    const auto bFirst = CtrSingleScreenMeasureTestHook::MeasureNdc(
                        composer, shared.Registers, shared.Shader, shared.Floats, shared.Defaults, shared.Indexed,
                        sharedSt, false);
                    Require(sameBoundsExact(bFirst, expected[q]), "shared quad first-frame bounds mismatch");
                }
                const uint64_t vhSharedBefore = CtrSingleScreenMeasureTestHook::VersionHits(composer);
                const uint64_t missSharedBefore = CtrSingleScreenMeasureTestHook::Misses(composer);
                for (size_t q = 0U; q < kSharedQuads; ++q) {
                    shared.Floats[0][3] = -0.8F + 0.06F * static_cast<float>(q);
                    shared.Floats[1][3] = -0.5F + 0.04F * static_cast<float>(q);
                    const auto bSecond = CtrSingleScreenMeasureTestHook::MeasureNdc(
                        composer, shared.Registers, shared.Shader, shared.Floats, shared.Defaults, shared.Indexed,
                        sharedSt, false);
                    Require(sameBoundsExact(bSecond, expected[q]), "shared quad second-frame bounds mismatch");
                    Require(!CtrSingleScreenMeasureTestHook::LastGatheredValid(composer),
                            "shared quad beyond kMaxVersionCandidates gathered vertices instead of version-hitting");
                }
                Require(CtrSingleScreenMeasureTestHook::VersionHits(composer) == vhSharedBefore + kSharedQuads &&
                            CtrSingleScreenMeasureTestHook::Misses(composer) == missSharedBefore,
                        "expected all 24 shared-quad sprites to hit Layer-1 VersionHits");
            }
        }

        // Run randomized frames with buffer writes, index changes, default-attribute
        // changes, attribute/loader register changes, uniform/bool/int changes,
        // and program/swizzle mutations, checking exact equality with MeasureNdcUncached.
        const size_t totalFrames = withAliases ? 40U : 160U;
        size_t totalChecks = 0U;
        for (size_t f = 0; f < totalFrames; ++f) {
            CtrSingleScreenMeasureTestHook::AdvanceFrame(composer);
            // Randomly mutate 4 sprites before drawing the frame.
            for (size_t m = 0; m < 4U; ++m) {
                const size_t idx = nextRange(static_cast<uint32_t>(kSpritePool));
                auto& s = sprites[idx];
                const uint32_t kind = nextRange(10U);
                if (kind == 0U) {
                    // Mutate vertex buffer bytes in guest memory.
                    writeSpriteVtx(s, nextFloat(5.0F, 220.0F), nextFloat(5.0F, 180.0F), nextFloat(-2.0F, 2.0F));
                } else if (kind == 1U && s.Indexed) {
                    // Mutate index buffer bytes (shifts vertex range min/max!).
                    const bool is16Bit = (s.Registers[0x227U] & 0x80000000U) != 0U;
                    writeSpriteIdx(s, is16Bit, nextRange(6U));
                } else if (kind == 2U) {
                    // Mutate active DefaultAttributes (attr 0 or attr 2).
                    s.Defaults[0][0] = nextFloat(10.0F, 200.0F);
                    s.Defaults[2][0] = nextFloat(-3.0F, 3.0F);
                } else if (kind == 3U) {
                    // Mutate read float uniform row (c1, c10, c11, c12, c15, c20, c30..33, c40).
                    const uint32_t pick = nextRange(5U);
                    if (pick == 0U) s.Floats[1][3] = nextFloat(0.2F, 1.4F);
                    else if (pick == 1U) s.Floats[20][0] = nextFloat(-5.0F, 5.0F);
                    else if (pick == 2U) s.Floats[10][1] = nextFloat(-4.0F, 4.0F);
                    else if (pick == 3U) s.Floats[15][0] = static_cast<float>(nextRange(4U));
                    else s.Floats[30U + nextRange(4U)][0] = nextFloat(-2.0F, 2.0F);
                } else if (kind == 4U) {
                    // Mutate unread float uniform row c80 (should still hit!).
                    s.Floats[80][0] = nextFloat(-100.0F, 100.0F);
                } else if (kind == 5U) {
                    // Toggle BooleanUniforms[0] or IntegerUniforms[0][0].
                    s.Shader.BooleanUniforms[0] = !s.Shader.BooleanUniforms[0];
                    s.Shader.IntegerUniforms[0][0] = static_cast<uint8_t>(nextRange(4U));
                } else if (kind == 6U) {
                    // Mutate VertexShader.Program in place (e.g. tweak c20 -> c21 in prog0/1/2).
                    const size_t newProg = nextRange(static_cast<uint32_t>(basePrograms.size()));
                    s.Shader = basePrograms[newProg];
                    if ((nextU64() & 1U) != 0U && newProg == 0U) {
                        // In-place mutation of tracked SharedArray changes MutationIdentity!
                        s.Shader.Program[0] = Asm::F1(Asm::MOV, Asm::R(2), Asm::C(21U), 0, 0);
                    }
                    if (newProg == 4U) {
                        s.Registers[0x050U] = 0x0B0A0908U;
                        s.Registers[0x051U] = 0x03020100U;
                        s.Registers[0x2BDU] = 0x3U;
                    } else {
                        s.Registers[0x050U] = 0x03020100U;
                        s.Registers[0x051U] = 0x0B0A0908U;
                        s.Registers[0x2BDU] = (newProg == 3U) ? 0x3U : 0x1U;
                    }
                } else if (kind == 7U && s.LoaderMode <= 1U) {
                    // Change non-indexed VertexOffset or swap InputRegisterByAttribute.
                    if (!s.Indexed) {
                        s.Registers[0x22AU] = nextRange(5U);
                    } else {
                        s.Registers[0x2BBU] = ((nextU64() & 1U) != 0U) ? 0x00000120U : 0x00000210U;
                    }
                } else if (kind == 8U && s.LoaderMode == 0U) {
                    // Toggle attr2 Default bit in 0x202!
                    s.Registers[0x202U] ^= (1U << 18U);
                } else {
                    // Mutate swizzle in place on a copy of Program 0.
                    s.Shader = basePrograms[0];
                    s.Shader.Swizzles[0] = ((nextU64() & 1U) != 0U)
                                               ? Asm::Descriptor("xyzw", "yxzw")
                                               : Asm::Descriptor("xyzw");
                    s.Registers[0x050U] = 0x03020100U;
                    s.Registers[0x2BDU] = 0x1U;
                }
            }

            // Draw ~28 sprites per frame and assert bit-exact equality with MeasureNdcUncached.
            for (size_t d = 0; d < 28U; ++d) {
                const size_t idx = (d < 24U) ? d : (24U + nextRange(static_cast<uint32_t>(kSpritePool - 24U)));
                const auto& s = sprites[idx];
                Sm3dlPicaDecodedDrawState state;
                Require(DecodeSm3dlPicaDrawState(s.Registers, s.Indexed, state, &error), error);
                const bool cornersOnly = (d == 27U) && ((f & 7U) == 0U);
                const auto got = CtrSingleScreenMeasureTestHook::MeasureNdc(
                    composer, s.Registers, s.Shader, s.Floats, s.Defaults, s.Indexed, state, cornersOnly);
                const auto ref = CtrSingleScreenMeasureTestHook::MeasureNdcUncached(
                    composer, s.Registers, s.Shader, s.Floats, s.Defaults, s.Indexed, state, cornersOnly);
                Require(sameBoundsExact(got, ref),
                        "MeasureNdc diverged from MeasureNdcUncached in randomized equivalence test");
                ++totalChecks;
            }
        }

        if (!withAliases) {
            Require(CtrSingleScreenMeasureTestHook::VersionHits(composer) > 1000U,
                    "expected >1000 zero-gather version hits during randomized equivalence suite");
            Require(totalChecks > 4000U, "expected >4000 randomized checks");

            // Stress pool compaction with >320 distinct unique draws (>256 slots)
            // and verify pools stay tightly bounded and results remain exact.
            for (uint32_t k = 0; k < 340U; ++k) {
                auto sp = sprites[5];
                sp.Floats[20][0] = 50.0F + static_cast<float>(k) * 0.125F;
                Sm3dlPicaDecodedDrawState st;
                Require(DecodeSm3dlPicaDrawState(sp.Registers, sp.Indexed, st, &error), error);
                const auto got = CtrSingleScreenMeasureTestHook::MeasureNdc(
                    composer, sp.Registers, sp.Shader, sp.Floats, sp.Defaults, sp.Indexed, st, false);
                const auto ref = CtrSingleScreenMeasureTestHook::MeasureNdcUncached(
                    composer, sp.Registers, sp.Shader, sp.Floats, sp.Defaults, sp.Indexed, st, false);
                Require(sameBoundsExact(got, ref), "pool compaction stress diverged");
            }
            Require(CtrSingleScreenMeasureTestHook::ActiveInputPoolSize(composer) <= 65536U,
                    "ActiveInputPool grew unbounded");
            Require(CtrSingleScreenMeasureTestHook::ReadUniformPoolSize(composer) <= 32768U,
                    "ReadUniformPool grew unbounded");

            // Verify NoteFlatRows attached cache on dynamic MOVA shader across
            // zero-gather MeasureNdc hits AND invalidation on OutputMask/Discrete changes.
            auto movaSprite = sprites[3];
            movaSprite.Shader = basePrograms[3];
            movaSprite.Shader.FloatUniforms.CopyTo(movaSprite.Floats);
            movaSprite.Floats[15][0] = 1.0F; // reads c31 via MOVA
            movaSprite.Registers[0x050U] = 0x03020100U;
            movaSprite.Registers[0x051U] = 0x0B0A0908U;
            movaSprite.Registers[0x2BDU] = 0x3U;
            Sm3dlPicaDecodedDrawState movaState;
            Require(DecodeSm3dlPicaDrawState(movaSprite.Registers, movaSprite.Indexed, movaState, &error), error);

            // Frame A: miss MeasureNdc + evaluate/attach NoteFlatRows
            (void)CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, movaSprite.Registers, movaSprite.Shader, movaSprite.Floats,
                movaSprite.Defaults, movaSprite.Indexed, movaState, false);
            CtrSingleScreenMeasureTestHook::NoteFlatRows(
                composer, movaSprite.Registers, movaSprite.Shader, movaSprite.Floats,
                movaSprite.Defaults, movaSprite.Indexed, movaState);
            Sm3dlPicaDrawPacketSource dummySrc{};
            dummySrc.Indexed = movaSprite.Indexed;
            dummySrc.Registers = &movaSprite.Registers;
            dummySrc.VertexShader = &movaSprite.Shader;
            dummySrc.VertexFloatUniforms = &movaSprite.Floats;
            dummySrc.GeometryShader = &movaSprite.Shader;
            Sm3dlPicaFogLutState fog;
            Sm3dlPicaProcTexLutState pt;
            auto luts = std::make_shared<Sm3dlPicaLightingLutState>();
            dummySrc.FogLut = &fog;
            dummySrc.ProcTexLuts = &pt;
            dummySrc.LightingLuts = luts;
            dummySrc.DefaultAttributes = &movaSprite.Defaults;
            Require(queue.SubmitDrawPacketSource(dummySrc, &error), error);
            const auto batchA = queue.TakePendingBatch();
            Require(batchA.Draws.size() == 1U && batchA.Draws[0].State.FlatRows.Known &&
                        (batchA.Draws[0].State.FlatRows.Read[0] & (uint64_t{1} << 31U)) != 0U &&
                        (batchA.Draws[0].State.FlatRows.PositionOnly[0] & (uint64_t{1} << 40U)) == 0U,
                    "MOVA NoteFlatRows initial facts wrong");

            // Frame B: zero-gather version hit in MeasureNdc -> NoteFlatRows must hit attached FlatFacts!
            const uint64_t vhMova = CtrSingleScreenMeasureTestHook::VersionHits(composer);
            (void)CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, movaSprite.Registers, movaSprite.Shader, movaSprite.Floats,
                movaSprite.Defaults, movaSprite.Indexed, movaState, false);
            Require(CtrSingleScreenMeasureTestHook::VersionHits(composer) == vhMova + 1U &&
                        !CtrSingleScreenMeasureTestHook::LastGatheredValid(composer),
                    "MOVA sprite did not take zero-gather version hit");
            CtrSingleScreenMeasureTestHook::NoteFlatRows(
                composer, movaSprite.Registers, movaSprite.Shader, movaSprite.Floats,
                movaSprite.Defaults, movaSprite.Indexed, movaState);
            Require(queue.SubmitDrawPacketSource(dummySrc, &error), error);
            const auto batchB = queue.TakePendingBatch();
            Require(batchB.Draws.size() == 1U &&
                        batchB.Draws[0].State.FlatRows.PositionOnly == batchA.Draws[0].State.FlatRows.PositionOnly &&
                        batchB.Draws[0].State.FlatRows.Read == batchA.Draws[0].State.FlatRows.Read &&
                        batchB.Draws[0].State.FlatRows.Discrete == batchA.Draws[0].State.FlatRows.Discrete,
                    "attached MOVA NoteFlatRows diverged across zero-gather MeasureNdc hit");

            // Frame C: change OutputMask to 0x1 (drop o1 which also read c40) -> c40 becomes PositionOnly!
            movaSprite.Registers[0x2BDU] = 0x1U;
            Require(DecodeSm3dlPicaDrawState(movaSprite.Registers, movaSprite.Indexed, movaState, &error), error);
            (void)CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, movaSprite.Registers, movaSprite.Shader, movaSprite.Floats,
                movaSprite.Defaults, movaSprite.Indexed, movaState, false);
            CtrSingleScreenMeasureTestHook::NoteFlatRows(
                composer, movaSprite.Registers, movaSprite.Shader, movaSprite.Floats,
                movaSprite.Defaults, movaSprite.Indexed, movaState);
            Require(queue.SubmitDrawPacketSource(dummySrc, &error), error);
            const auto batchC = queue.TakePendingBatch();
            Require(batchC.Draws.size() == 1U && batchC.Draws[0].State.FlatRows.Known &&
                        (batchC.Draws[0].State.FlatRows.Read[0] & (uint64_t{1} << 31U)) != 0U &&
                        (batchC.Draws[0].State.FlatRows.PositionOnly[0] & (uint64_t{1} << 40U)) != 0U,
                    "attached MOVA NoteFlatRows did not invalidate on OutputMask change");

            // Frame D: change discrete uniform c15 from 1.0 -> 2.0 (now reads c32 instead of c31)
            movaSprite.Floats[15][0] = 2.0F;
            (void)CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, movaSprite.Registers, movaSprite.Shader, movaSprite.Floats,
                movaSprite.Defaults, movaSprite.Indexed, movaState, false);
            CtrSingleScreenMeasureTestHook::NoteFlatRows(
                composer, movaSprite.Registers, movaSprite.Shader, movaSprite.Floats,
                movaSprite.Defaults, movaSprite.Indexed, movaState);
            Require(queue.SubmitDrawPacketSource(dummySrc, &error), error);
            const auto batchD = queue.TakePendingBatch();
            Require(batchD.Draws.size() == 1U && batchD.Draws[0].State.FlatRows.Known &&
                        (batchD.Draws[0].State.FlatRows.Read[0] & (uint64_t{1} << 32U)) != 0U &&
                        (batchD.Draws[0].State.FlatRows.Read[0] & (uint64_t{1} << 31U)) == 0U,
                    "attached MOVA NoteFlatRows did not invalidate on discrete uniform change");
        }
    };

    runSuite(false);
    runSuite(true);
}

void TestMovingSpriteMissEquivalence() {
    gSection = "moving-sprite-miss-equivalence";
    using namespace Asm;
    using NdcBounds = CtrSingleScreenMeasureTestHook::Bounds;

    auto sameBoundsExact = [](const NdcBounds& a, const NdcBounds& b) -> bool {
        if (a.Known != b.Known || a.Any != b.Any ||
            a.Perspective != b.Perspective || a.FarOutside != b.FarOutside) {
            return false;
        }
        if (!a.Any) return true;
        return std::memcmp(&a.MinX, &b.MinX, sizeof(float)) == 0 &&
               std::memcmp(&a.MaxX, &b.MaxX, sizeof(float)) == 0 &&
               std::memcmp(&a.MinY, &b.MinY, sizeof(float)) == 0 &&
               std::memcmp(&a.MaxY, &b.MaxY, sizeof(float)) == 0;
    };

    // Independent brute-force reference: reads every vertex directly from
    // memory and runs full EvaluatePicaVertexProgramOnCpu on every vertex with
    // no affine shortcut, no far probe, and no deduplication.
    auto bruteForceMeasure = [](const NativeA32Memory& mem, uint32_t vtxGuestAddr,
                                uint32_t strideBytes, uint32_t vtxCount, uint32_t firstVtx,
                                const Sm3dlPicaShaderState& shader,
                                const std::array<std::array<float, 4>, 96>& floats,
                                uint32_t entryPoint = 0U,
                                uint8_t posReg = 0U) -> NdcBounds {
        NdcBounds out;
        PicaVertexProgramCpuInput prog;
        prog.Program = {shader.Program.data(), shader.ProgramWordCount};
        prog.Swizzles = {shader.Swizzles.data(), shader.SwizzleWordCount};
        prog.FloatUniforms = &floats;
        prog.IntegerUniforms = &shader.IntegerUniforms;
        prog.BooleanUniforms = &shader.BooleanUniforms;
        prog.EntryPoint = entryPoint;
        bool any = false;
        for (uint32_t i = 0U; i < vtxCount; ++i) {
            std::array<std::array<float, 4>, 16> inputs;
            for (auto& r : inputs) r = {0.0F, 0.0F, 0.0F, 1.0F};
            std::vector<uint8_t> raw(strideBytes, 0U);
            Require(mem.ReadBytes(vtxGuestAddr + (firstVtx + i) * strideBytes, raw),
                    "brute force vertex read failed");
            const size_t floatsToCopy = std::min<size_t>(strideBytes / sizeof(float), 4U);
            for (size_t c = 0U; c < floatsToCopy; ++c) {
                std::memcpy(&inputs[0][c], raw.data() + c * sizeof(float), sizeof(float));
            }
            const auto res = EvaluatePicaVertexProgramOnCpu(prog, inputs);
            if (!res.Completed) return out;
            const auto& clip = res.Outputs[posReg];
            const float w = clip[3];
            // NaN by its bits: the Debug configuration builds this file with -ffast-math, where
            // `!(w > 0)` becomes `w <= 0` and a NaN w would pass.
            const uint32_t wBits = std::bit_cast<uint32_t>(w);
            const bool wNan = (wBits & 0x7F800000U) == 0x7F800000U && (wBits & 0x007FFFFFU) != 0U;
            if (wNan || !(w > 0.0F)) return out;
            if (std::fabs(w - 1.0F) > 1.0e-4F) out.Perspective = true;
            const float x = clip[0] / w;
            const float y = clip[1] / w;
            if (!any) {
                out.MinX = out.MaxX = x;
                out.MinY = out.MaxY = y;
                any = true;
            } else {
                out.MinX = std::min(out.MinX, x);
                out.MaxX = std::max(out.MaxX, x);
                out.MinY = std::min(out.MinY, y);
                out.MaxY = std::max(out.MaxY, y);
            }
            out.Any = true;
        }
        out.Known = any;
        out.FarOutside = any && (out.MinX > 4.0F || out.MaxX < -4.0F ||
                                 out.MinY > 4.0F || out.MaxY < -4.0F);
        return out;
    };

    Fixture fixture;
    auto& mem = fixture.Memory;
    auto& composer = *fixture.Composer;
    std::string error;

    // Helper to write float3/float4 vertex buffer and build base registers.
    auto makeBaseRegs = [](uint32_t vtxOffset, uint32_t stride, uint32_t fmt0,
                           uint32_t vtxCount, uint32_t firstVtx = 0U) {
        std::array<uint32_t, 0x300> r{};
        r[0x041U] = EncodeFloat24(120.0F);
        r[0x043U] = EncodeFloat24(160.0F);
        r[0x04FU] = 1U;
        r[0x050U] = 0x03020100U;
        r[0x200U] = (kPhysicalBase / 16U) << 1U;
        r[0x201U] = fmt0;
        r[0x202U] = 0U;
        r[0x203U] = vtxOffset;
        r[0x204U] = 0U;
        r[0x205U] = (stride << 16U) | (1U << 28U);
        r[0x228U] = vtxCount;
        r[0x22AU] = firstVtx;
        r[0x2B9U] = 0U;
        r[0x2BAU] = 0U;
        r[0x2BBU] = 0U;
        r[0x2BDU] = 1U;
        return r;
    };

    std::array<std::array<float, 4>, 16> defaults{};
    for (auto& d : defaults) d = {0.0F, 0.0F, 0.0F, 1.0F};

    // Case 1: 24-vertex (4-quad) MOVA corner-selector + quad-index moving lower sprite
    // (MakeIrisDraw shape: 16 distinct inputs across 4 quads, uniforms move every frame).
    {
        auto pkt = MakeIrisDraw(30.0F, 20.0F);
        pkt.Registers[0x043U] = EncodeFloat24(160.0F);
        std::array<uint32_t, 0x300> flatRegs{};
        pkt.Registers.CopyTo(flatRegs);
        std::array<std::array<float, 4>, 96> floats{};
        pkt.VertexShader.FloatUniforms.CopyTo(floats);
        Sm3dlPicaDecodedDrawState state;
        Require(DecodeSm3dlPicaDrawState(flatRegs, false, state, &error), error);
        for (int step = 0; step < 12; ++step) {
            CtrSingleScreenMeasureTestHook::AdvanceFrame(composer);
            const float dx = static_cast<float>(step) * 3.5F - 10.0F;
            const float dy = static_cast<float>(step) * 2.25F - 5.0F;
            floats[kSpriteUniformBase + IrisLeft] = {10.0F + dx, 20.0F + dy, 30.0F, 80.0F};
            floats[kSpriteUniformBase + IrisRight] = {90.0F + dx, 20.0F + dy, 30.0F, 80.0F};
            floats[kSpriteUniformBase + IrisTop] = {40.0F + dx, 20.0F + dy, 50.0F, 25.0F};
            floats[kSpriteUniformBase + IrisBottom] = {40.0F + dx, 75.0F + dy, 50.0F, 25.0F};
            const uint64_t evalsBefore = CtrSingleScreenMeasureTestHook::MeasureEvaluations(composer);
            const auto got = CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, flatRegs, pkt.VertexShader, floats, defaults, false, state, false, false);
            const uint64_t evalsUsed =
                CtrSingleScreenMeasureTestHook::MeasureEvaluations(composer) - evalsBefore;
            const auto ref = bruteForceMeasure(
                mem, kGuestBase + kVertexOffset, 12U, 24U, IrisLeft * 6U, pkt.VertexShader, floats);
            Require(sameBoundsExact(got, ref), "24v MOVA 4-quad moving sprite mismatch vs brute force");
            Require(evalsUsed <= 8U, "24v MOVA 4-quad moving sprite used too many evals");
        }
    }

    // Case 2: 6-vertex MOVA moving lower sprite (MakeDraw shape -> 2 evals/miss).
    {
        auto pkt = MakeDraw(ButtonA, Pass::Lower);
        std::array<uint32_t, 0x300> flatRegs{};
        pkt.Registers.CopyTo(flatRegs);
        std::array<std::array<float, 4>, 96> floats{};
        pkt.VertexShader.FloatUniforms.CopyTo(floats);
        Sm3dlPicaDecodedDrawState state;
        Require(DecodeSm3dlPicaDrawState(flatRegs, false, state, &error), error);
        for (int step = 0; step < 8; ++step) {
            CtrSingleScreenMeasureTestHook::AdvanceFrame(composer);
            floats[kSpriteUniformBase + ButtonA] = {
                16.0F + static_cast<float>(step) * 4.0F, 88.0F - static_cast<float>(step) * 2.0F,
                288.0F, 64.0F};
            const uint64_t evalsBefore = CtrSingleScreenMeasureTestHook::MeasureEvaluations(composer);
            const auto got = CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, flatRegs, pkt.VertexShader, floats, defaults, false, state, false, false);
            const uint64_t evalsUsed =
                CtrSingleScreenMeasureTestHook::MeasureEvaluations(composer) - evalsBefore;
            const auto ref = bruteForceMeasure(
                mem, kGuestBase + kVertexOffset, 12U, 6U, ButtonA * 6U, pkt.VertexShader, floats);
            Require(sameBoundsExact(got, ref), "6v MOVA moving sprite mismatch vs brute force");
            Require(evalsUsed == 2U, "6v MOVA moving sprite should evaluate only 2 opposite corners");
        }
    }

    // Case 3: 24-vertex 1-register 16-selector MOVA sprite (v0.x in 0..15 indexes c10..c25;
    // cannot group <= 8 -> exercises 64-entry live-reg dedup with allowFarProbe=false -> 16 evals).
    {
        constexpr uint32_t kSelVtxOff = 0x00020000U;
        std::vector<float> selVerts;
        for (uint32_t q = 0U; q < 4U; ++q) {
            const uint32_t base = q * 4U;
            const std::array<uint32_t, 6> idxs{base + 0U, base + 1U, base + 2U,
                                               base + 2U, base + 1U, base + 3U};
            for (const uint32_t idx : idxs) {
                selVerts.push_back(static_cast<float>(idx));
                selVerts.push_back(0.0F);
                selVerts.push_back(0.0F);
                selVerts.push_back(1.0F);
            }
        }
        Require(mem.WriteBytes(kGuestBase + kSelVtxOff,
                               {reinterpret_cast<const uint8_t*>(selVerts.data()),
                                selVerts.size() * sizeof(float)}),
                "write 16-selector vb");
        Sm3dlPicaShaderState sh;
        sh.Swizzles[0] = Descriptor("x", "xxxx");
        sh.Swizzles[1] = Descriptor("xyzw");
        sh.Swizzles[2] = Descriptor("zw");
        sh.SwizzleWordCount = 3U;
        sh.Program[0] = F1(MOVA, 0, V(0), 0, 0);
        sh.Program[1] = F1(MOV, R(0), C(10), 0, 1, A0X);
        sh.Program[2] = F1(ADD, O(0), C(1), R(0), 1);
        sh.Program[3] = F1(MOV, O(0), C(2), 0, 2);
        sh.Program[4] = F2(END, 0, 0);
        sh.ProgramWordCount = 5U;
        std::array<std::array<float, 4>, 96> floats{};
        floats[1] = {0.0F, 0.0F, 0.0F, 0.0F};
        floats[2] = {0.0F, 0.0F, 0.5F, 1.0F};
        for (uint32_t k = 0U; k < 16U; ++k) {
            floats[10U + k] = {-0.8F + static_cast<float>(k) * 0.1F,
                               -0.6F + static_cast<float>((k * 5U) & 15U) * 0.08F, 0.0F, 1.0F};
        }
        const auto regs = makeBaseRegs(kSelVtxOff, 16U, 0xFU, 24U);
        Sm3dlPicaDecodedDrawState state;
        Require(DecodeSm3dlPicaDrawState(regs, false, state, &error), error);
        for (int step = 0; step < 6; ++step) {
            CtrSingleScreenMeasureTestHook::AdvanceFrame(composer);
            floats[1][0] = static_cast<float>(step) * 0.03F;
            floats[1][1] = -static_cast<float>(step) * 0.02F;
            const uint64_t evalsBefore = CtrSingleScreenMeasureTestHook::MeasureEvaluations(composer);
            const auto got = CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, regs, sh, floats, defaults, false, state, false, false);
            const uint64_t evalsUsed =
                CtrSingleScreenMeasureTestHook::MeasureEvaluations(composer) - evalsBefore;
            const auto ref = bruteForceMeasure(mem, kGuestBase + kSelVtxOff, 16U, 24U, 0U, sh, floats);
            Require(sameBoundsExact(got, ref), "24v 16-selector MOVA mismatch vs brute force");
            Require(evalsUsed == 16U, "24v 16-selector MOVA lower sprite must do 16 evals (no far probe)");
        }
    }

    // Case 4: 24-vertex DP4 4x4 ortho (axis-aligned AND rotated 30 deg) + perspective +
    // LOOP + dead-IFC ubershader + quadratic MUL + NaN/w<=0/-0.0F edge cases.
    {
        constexpr uint32_t kQuadVtxOff = 0x00024000U;
        std::vector<float> quadVerts;
        for (uint32_t q = 0U; q < 4U; ++q) {
            const float x0 = 10.0F + static_cast<float>(q) * 50.0F;
            const float y0 = 15.0F + static_cast<float>(q) * 22.0F;
            const float x1 = x0 + 35.0F;
            const float y1 = y0 + 28.0F;
            const std::array<std::array<float, 2>, 6> pts{
                {{x0, y0}, {x1, y0}, {x0, y1}, {x0, y1}, {x1, y0}, {x1, y1}}};
            for (const auto& p : pts) {
                quadVerts.push_back(p[0]);
                quadVerts.push_back(p[1]);
                quadVerts.push_back(0.5F + static_cast<float>(q) * 0.1F);
                quadVerts.push_back(1.0F);
            }
        }
        Require(mem.WriteBytes(kGuestBase + kQuadVtxOff,
                               {reinterpret_cast<const uint8_t*>(quadVerts.data()),
                                quadVerts.size() * sizeof(float)}),
                "write dp4 24v vb");

        // 4a: DP4 4x4 ortho (axis-aligned & rotated) + perspective.
        Sm3dlPicaShaderState dp4;
        dp4.Swizzles[0] = Descriptor("x", "xyzw", "xyzw");
        dp4.Swizzles[1] = Descriptor("y", "xyzw", "xyzw");
        dp4.Swizzles[2] = Descriptor("z", "xyzw", "xyzw");
        dp4.Swizzles[3] = Descriptor("w", "xyzw", "xyzw");
        dp4.SwizzleWordCount = 4U;
        dp4.Program[0] = F1(DP4, O(0), C(4), V(0), 0);
        dp4.Program[1] = F1(DP4, O(0), C(5), V(0), 1);
        dp4.Program[2] = F1(DP4, O(0), C(6), V(0), 2);
        dp4.Program[3] = F1(DP4, O(0), C(7), V(0), 3);
        dp4.Program[4] = F2(END, 0, 0);
        dp4.ProgramWordCount = 5U;
        const auto regs = makeBaseRegs(kQuadVtxOff, 16U, 0xFU, 24U);
        Sm3dlPicaDecodedDrawState state;
        Require(DecodeSm3dlPicaDrawState(regs, false, state, &error), error);

        std::array<std::array<float, 4>, 96> floats{};
        floats[6] = {0.0F, 0.0F, 1.0F, 0.0F};
        floats[7] = {0.0F, 0.0F, 0.0F, 1.0F};
        // Axis-aligned ortho: should use <= 4 evals/miss.
        for (int step = 0; step < 6; ++step) {
            CtrSingleScreenMeasureTestHook::AdvanceFrame(composer);
            floats[4] = {0.0F, -1.0F / 120.0F, 0.0F, 1.0F - static_cast<float>(step) * 0.05F};
            floats[5] = {-1.0F / 160.0F, 0.0F, 0.0F, 1.0F + static_cast<float>(step) * 0.03F};
            const uint64_t before = CtrSingleScreenMeasureTestHook::MeasureEvaluations(composer);
            const auto got = CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, regs, dp4, floats, defaults, false, state, false, false);
            const uint64_t used = CtrSingleScreenMeasureTestHook::MeasureEvaluations(composer) - before;
            const auto ref = bruteForceMeasure(mem, kGuestBase + kQuadVtxOff, 16U, 24U, 0U, dp4, floats);
            Require(sameBoundsExact(got, ref), "24v DP4 axis-aligned ortho mismatch");
            Require(used <= 4U, "24v DP4 axis-aligned ortho used too many evals");
        }
        // Rotated ortho (both x and y depend on v0.x and v0.y): uses multi-axis affine gradient shortcut.
        for (int step = 0; step < 6; ++step) {
            CtrSingleScreenMeasureTestHook::AdvanceFrame(composer);
            const float ang = 0.5F + static_cast<float>(step) * 0.35F;
            const float c = std::cos(ang), s = std::sin(ang);
            floats[4] = {c / 160.0F, -s / 120.0F, 0.0F, 0.1F * static_cast<float>(step)};
            floats[5] = {s / 160.0F, c / 120.0F, 0.0F, -0.1F * static_cast<float>(step)};
            const uint64_t before = CtrSingleScreenMeasureTestHook::MeasureEvaluations(composer);
            const auto got = CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, regs, dp4, floats, defaults, false, state, false, false);
            const uint64_t used = CtrSingleScreenMeasureTestHook::MeasureEvaluations(composer) - before;
            const auto ref = bruteForceMeasure(mem, kGuestBase + kQuadVtxOff, 16U, 24U, 0U, dp4, floats);
            Require(sameBoundsExact(got, ref), "24v DP4 rotated ortho mismatch");
            Require(used <= 10U, "24v DP4 rotated ortho used too many evals");
        }
        // Perspective projection (c7 depends on v0.z): must bail out of affine shortcut and match brute force.
        floats[7] = {0.0F, 0.0F, 0.8F, 1.0F};
        {
            const auto got = CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, regs, dp4, floats, defaults, false, state, false, false);
            const auto ref = bruteForceMeasure(mem, kGuestBase + kQuadVtxOff, 16U, 24U, 0U, dp4, floats);
            Require(sameBoundsExact(got, ref) && got.Perspective, "24v DP4 perspective mismatch");
        }
        // Negative w on one vertex (c7 = (0, 0, -10, 1)): must return Known=false like brute force.
        floats[7] = {0.0F, 0.0F, -10.0F, 1.0F};
        {
            const auto got = CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, regs, dp4, floats, defaults, false, state, false, false);
            const auto ref = bruteForceMeasure(mem, kGuestBase + kQuadVtxOff, 16U, 24U, 0U, dp4, floats);
            Require(sameBoundsExact(got, ref) && !got.Known, "24v DP4 negative-w mismatch");
        }

        // 4b: 24-vertex LOOP + dead-IFC ubershader (ortho DP4 for o0, dead IFC writing o1).
        Sm3dlPicaShaderState uber;
        uber.Swizzles[0] = Descriptor("xyzw");
        uber.Swizzles[1] = Descriptor("x", "xyzw", "xyzw");
        uber.Swizzles[2] = Descriptor("y", "xyzw", "xyzw");
        uber.Swizzles[3] = Descriptor("z", "xyzw", "xyzw");
        uber.Swizzles[4] = Descriptor("w", "xyzw", "xyzw");
        uber.SwizzleWordCount = 5U;
        uber.IntegerUniforms[0] = {2U, 0U, 1U, 0U}; // 3 iterations: aL = 0, 1, 2
        size_t pc = 0U;
        uber.Program[pc++] = F1(MOV, R(0), V(0), 0, 0);
        uber.Program[pc++] = F3(LOOP, 3U, 0U, 0U);
        uber.Program[pc++] = F1(ADD, R(0), C(10), R(0), 0, 3); // c[10 + aL]
        uber.Program[pc++] = F2(NOP, 0, 0);
        uber.Program[pc++] = F1(DP4, O(0), C(4), R(0), 1);
        uber.Program[pc++] = F1(DP4, O(0), C(5), R(0), 2);
        uber.Program[pc++] = F1(DP4, O(0), C(6), R(0), 3);
        uber.Program[pc++] = F1(DP4, O(0), C(7), R(0), 4);
        uber.Program[pc++] = Cmp(C(10), V(0), LT, EQ, 0);
        uber.Program[pc++] = F2(IFC, 11U, 1U, CondX, true, false);
        uber.Program[pc++] = F1(MOV, O(1), C(10), 0, 0);
        uber.Program[pc++] = F1(MOV, O(1), C(11), 0, 0);
        uber.Program[pc++] = F2(END, 0, 0);
        uber.ProgramWordCount = pc;
        floats[4] = {0.0F, -1.0F / 120.0F, 0.0F, 1.0F};
        floats[5] = {-1.0F / 160.0F, 0.0F, 0.0F, 1.0F};
        floats[6] = {0.0F, 0.0F, 1.0F, 0.0F};
        floats[7] = {0.0F, 0.0F, 0.0F, 1.0F};
        floats[10] = {1.0F, 2.0F, 0.0F, 0.0F};
        floats[11] = {-0.5F, 1.5F, 0.0F, 0.0F};
        floats[12] = {0.25F, -0.75F, 0.0F, 0.0F};
        for (int step = 0; step < 5; ++step) {
            CtrSingleScreenMeasureTestHook::AdvanceFrame(composer);
            floats[10][0] = 1.0F + static_cast<float>(step) * 2.0F;
            const uint64_t before = CtrSingleScreenMeasureTestHook::MeasureEvaluations(composer);
            const auto got = CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, regs, uber, floats, defaults, false, state, false, false);
            const uint64_t used = CtrSingleScreenMeasureTestHook::MeasureEvaluations(composer) - before;
            const auto ref = bruteForceMeasure(mem, kGuestBase + kQuadVtxOff, 16U, 24U, 0U, uber, floats);
            Require(sameBoundsExact(got, ref), "24v LOOP+dead-IFC ubershader mismatch");
            Require(used <= 4U, "24v LOOP+dead-IFC ortho ubershader should take affine shortcut");
        }

        // 4c: Quadratic non-affine shader (v0.x * v0.x shifted negative -> interior min at 0).
        constexpr uint32_t kQuadNonAffOff = 0x00028000U;
        const std::array<std::array<float, 4>, 6> nonAffVerts{{
            {-2.0F, -1.0F, 0.0F, 1.0F},
            {0.0F, 0.0F, 0.0F, 1.0F},
            {2.0F, 1.0F, 0.0F, 1.0F},
            {-1.0F, 0.5F, 0.0F, 1.0F},
            {1.0F, -0.5F, 0.0F, 1.0F},
            {0.5F, 0.25F, 0.0F, 1.0F},
        }};
        Require(mem.WriteBytes(kGuestBase + kQuadNonAffOff,
                               {reinterpret_cast<const uint8_t*>(nonAffVerts.data()),
                                sizeof(nonAffVerts)}),
                "write quadratic vb");
        Sm3dlPicaShaderState quadSh;
        quadSh.Swizzles[0] = Descriptor("xyzw");
        quadSh.Swizzles[1] = Descriptor("zw");
        quadSh.SwizzleWordCount = 2U;
        quadSh.Program[0] = F1(MUL, O(0), V(0), V(0), 0);
        quadSh.Program[1] = F1(MOV, O(0), C(2), 0, 1);
        quadSh.Program[2] = F2(END, 0, 0);
        quadSh.ProgramWordCount = 3U;
        floats[2] = {0.0F, 0.0F, 0.5F, 1.0F};
        const auto nonAffRegs = makeBaseRegs(kQuadNonAffOff, 16U, 0xFU, 6U);
        Sm3dlPicaDecodedDrawState nonAffState;
        Require(DecodeSm3dlPicaDrawState(nonAffRegs, false, nonAffState, &error), error);
        {
            const auto got = CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, nonAffRegs, quadSh, floats, defaults, false, nonAffState, false, false);
            const auto ref = bruteForceMeasure(mem, kGuestBase + kQuadNonAffOff, 16U, 6U, 0U, quadSh, floats);
            Require(sameBoundsExact(got, ref) && Near(got.MinX, 0.0F, 1e-6F) && Near(got.MaxX, 4.0F, 1e-6F),
                    "quadratic non-affine shader bounds mismatch");
        }

        // 4d: NaN vertex in the middle of an affine draw must return Known=false like brute force.
        auto nanVerts = quadVerts;
        nanVerts[4U * 4U + 0U] = std::numeric_limits<float>::quiet_NaN();
        Require(mem.WriteBytes(kGuestBase + kQuadVtxOff,
                               {reinterpret_cast<const uint8_t*>(nanVerts.data()),
                                nanVerts.size() * sizeof(float)}),
                "write nan vb");
        floats[4] = {0.0F, -1.0F / 120.0F, 0.0F, 1.0F};
        floats[5] = {-1.0F / 160.0F, 0.0F, 0.0F, 1.0F};
        floats[7] = {0.0F, 0.0F, 0.0F, 1.0F};
        {
            const auto got = CtrSingleScreenMeasureTestHook::MeasureNdc(
                composer, regs, dp4, floats, defaults, false, state, false, false);
            const auto ref = bruteForceMeasure(mem, kGuestBase + kQuadVtxOff, 16U, 24U, 0U, dp4, floats);
            Require(sameBoundsExact(got, ref) && !got.Known,
                    "NaN vertex affine draw diverged from brute force");
        }
    }
}

void TestTitleParallaxConfigAndModes() {
    gSection = "title-parallax";
    // Default config must be steady 2D (Off), avoiding involuntary camera sway.
    Require(ParseCtrTitleParallaxConfig("").Mode == CtrTitleParallaxMode::Off, "empty must be Off");
    Require(ParseCtrTitleParallaxConfig("0").Mode == CtrTitleParallaxMode::Off, "0 must be Off");
    Require(ParseCtrTitleParallaxConfig("off\n").Mode == CtrTitleParallaxMode::Off, "off must be Off");
    const auto stick = ParseCtrTitleParallaxConfig("stick");
    Require(stick.Mode == CtrTitleParallaxMode::RightStick && std::fabs(stick.Amplitude - 0.65F) < 1e-4F,
            "stick mode expected 0.65x RightStick");
    Require(ParseCtrTitleParallaxConfig("PEEK").Mode == CtrTitleParallaxMode::RightStick,
            "peek alias expected RightStick");
    const auto sway = ParseCtrTitleParallaxConfig("sway");
    Require(sway.Mode == CtrTitleParallaxMode::Sway && std::fabs(sway.Amplitude - 0.35F) < 1e-4F,
            "sway mode expected gentle 0.35x");
    const auto clamped = ParseCtrTitleParallaxConfig("9.0");
    Require(clamped.Mode == CtrTitleParallaxMode::Sway && std::fabs(clamped.Amplitude - 1.5F) < 1e-4F,
            "numeric sway amplitude must clamp to 1.5");

    NativeA32Memory memory;
    Sm3dlPicaPhysicalMemoryView mem(memory, {});
    Sm3dlNativePicaSubmissionQueue queue(mem, true);
    CtrSingleScreenComposer composer(queue, mem);
    Require(!composer.TitleParallaxEnabled() && !composer.TitleParallaxActive(),
            "composer must default to parallax Off");

    composer.SetTitleParallaxConfig(stick);
    Require(composer.TitleParallaxEnabled(), "stick config must enable parallax");
    // Deadzone suppresses tiny stick drift
    composer.SetTitleParallaxStickX(0.05F);
    Require(std::fabs(composer.ComputeTitleParallaxWeight(0.0) - 0.5F) < 1e-4F,
            "stick deadzone must stay centered");
    // Sway weight is centered around 0.5 and bounded by +/-0.35
    composer.SetTitleParallaxConfig(sway);
    Require(std::fabs(composer.ComputeTitleParallaxWeight(0.0) - 0.5F) < 1e-4F,
            "sway at t=0 must be centered at 0.5");
    Require(std::fabs(composer.ComputeTitleParallaxWeight(2.0) - 0.85F) < 1e-3F,
            "sway at quarter period (2s/8s) must peak at 0.85");
}

void TestCtrWidescreenFilter() {
    gSection = "ctr-widescreen-filter";
    NativeA32Memory memory;
    std::string mapErr;
    Require(memory.MapRegion({"linear", kGuestBase, kMemorySize, true, false, {}}, &mapErr), mapErr);
    Sm3dlPicaPhysicalMemoryView mem(memory, std::vector<Sm3dlPicaPhysicalMemoryRegion>{{kPhysicalBase, kGuestBase, kMemorySize}});
    Sm3dlNativePicaSubmissionQueue queue(mem, true);
    constexpr float kWide = 16.0F / 15.0F;
    CtrWidescreenFilter filter(queue, mem, kWide);

    // Build a minimal PICA vertex program: o0 = dp4(c86..c89, v0), end.
    Sm3dlPicaShaderState shader;
    shader.Swizzles[0] = Asm::Descriptor("x");
    shader.Swizzles[1] = Asm::Descriptor("y");
    shader.Swizzles[2] = Asm::Descriptor("z");
    shader.Swizzles[3] = Asm::Descriptor("w");
    shader.SwizzleWordCount = 4U;
    shader.Program[0] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(86U), Asm::V(0), 0);
    shader.Program[1] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(87U), Asm::V(0), 1);
    shader.Program[2] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(88U), Asm::V(0), 2);
    shader.Program[3] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(89U), Asm::V(0), 3);
    shader.Program[4] = Asm::F2(Asm::END, 0, 0);
    shader.ProgramWordCount = 5U;

    auto encodeF24 = [](float v) -> uint32_t {
        const uint32_t bits = std::bit_cast<uint32_t>(v);
        if ((bits & 0x7FFFFFFFU) == 0U) return 0U;
        return ((bits >> 8U) & 0x800000U) | (((bits & 0x7FFFFFFFU) - 0x20000000U) >> 7U);
    };

    auto makePacket = [&](float x0, float y0, float x1, float y1, bool perspective, uint32_t vpHeight,
                          bool textured) {
        const float verts[12] = {
            x0, y0, 0.0F, 1.0F,
            x1, y0, 0.0F, 1.0F,
            x1, y1, 0.0F, 1.0F,
        };
        Require(memory.WriteBytes(
                    kGuestBase + kVertexOffset,
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts), sizeof(verts))),
                "write test verts");
        Sm3dlPicaDrawPacket pkt;
        pkt.VertexShader = shader;
        pkt.VertexShader.FloatUniforms[86] = {1.0F, 0.0F, 0.0F, 0.0F};
        pkt.VertexShader.FloatUniforms[87] = {0.0F, 1.0F, 0.0F, 0.0F};
        pkt.VertexShader.FloatUniforms[88] = {0.0F, 0.0F, 1.0F, 0.0F};
        pkt.VertexShader.FloatUniforms[89] = perspective ? std::array<float, 4>{0.0F, 0.0F, -1.0F, 0.0F}
                                                         : std::array<float, 4>{0.0F, 0.0F, 0.0F, 1.0F};
        pkt.Registers[0x11CU] = (kPhysicalBase + kDepthOffset) / 8U;
        pkt.Registers[0x11DU] = (kPhysicalBase + kColorOffset) / 8U;
        pkt.Registers[0x11EU] = 240U | (399U << 12U) | (1U << 24U); // 240x400 target
        pkt.Registers[0x041U] = encodeF24(120.0F);
        pkt.Registers[0x043U] = encodeF24(static_cast<float>(vpHeight) * 0.5F);
        pkt.Registers[0x2BDU] = 1U; // output reg 0 enabled
        pkt.Registers[0x050U] = 0x03020100U; // o0 = position.xyzw
        pkt.Registers[0x080U] = textured ? 1U : 0U;
        pkt.Registers[0x107U] = perspective ? 0x1F01U : 0x0F00U; // 3D depth-tested vs 2D depthless RGBA
        // 1 vertex attribute (v0 = float4 at physical kPhysicalBase + kVertexOffset)
        pkt.Registers[0x200U] = (kPhysicalBase / 16U) << 1U;
        pkt.Registers[0x201U] = 0x0000000FU; // 4 floats for attr 0
        pkt.Registers[0x202U] = 0U;
        pkt.Registers[0x203U] = kVertexOffset;
        pkt.Registers[0x204U] = 0U;
        pkt.Registers[0x205U] = (16U << 16U) | (1U << 28U); // stride 16, 1 component
        pkt.Registers[0x228U] = 3U; // 3 vertices
        pkt.Registers[0x22AU] = 0U;
        pkt.Registers[0x2B9U] = 0U;
        pkt.Registers[0x2BAU] = 0U;
        pkt.Registers[0x2BBU] = 0U;
        return pkt;
    };

    // 1. Upper 3D perspective draw: must widen row 87 by 1/kWide and use placement 1.
    Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "3d draw");
    // 2. Full-width 2D fade/wipe (NDC y in [-1, 1] -> presented [0, 400]): placement 1 stretch.
    Require(filter.SubmitDrawPacket(makePacket(-1.0F, -1.0F, 1.0F, 1.0F, false, 400U, false)), "fade draw");
    // 3. Left-corner HUD (presented [16, 100] -> NDC y in [0.5, 0.92]): placement 2, shift +1.
    Require(filter.SubmitDrawPacket(makePacket(-0.8F, 0.5F, -0.5F, 0.92F, false, 400U, true)), "left hud");
    // 4. Right-corner HUD (presented [300, 384] -> NDC y in [-0.92, -0.5]): placement 2, shift -1.
    Require(filter.SubmitDrawPacket(makePacket(-0.8F, -0.92F, -0.5F, -0.5F, false, 400U, true)), "right hud");
    // 5. Centered dialogue box (presented [60, 340] -> NDC y in [-0.7, 0.7]): placement 2, shift 0.
    Require(filter.SubmitDrawPacket(makePacket(-0.8F, -0.7F, -0.2F, 0.7F, false, 400U, true)), "center box");
    // 6. Lower-screen textured draw into shared 240x400 target (vpHeight = 320).
    Require(filter.SubmitDrawPacket(makePacket(-1.0F, -1.0F, 1.0F, 1.0F, false, 320U, true)), "lower draw");

    const auto& st = filter.Stats();
    Require(st.UpperPerspectiveDraws == 1U, "expected 1 upper perspective draw");
    Require(st.UpperOrthoStretchedDraws == 1U, "expected 1 stretched full-width ortho draw");
    Require(st.UpperOrthoLeftDraws == 1U, "expected 1 left-corner HUD draw");
    Require(st.UpperOrthoRightDraws == 1U, "expected 1 right-corner HUD draw");
    Require(st.UpperOrthoCenteredDraws == 1U, "expected 1 centered ortho draw");
    Require(st.LowerSharedTargetDraws == 1U, "expected 1 lower shared-target draw");

    // Verify lower-screen content & empty streak tracking across transfers.
    Sm3dlPicaDisplayTransfer lowerXfer{};
    lowerXfer.InputAddress = kPhysicalBase + kLowerTransferInputOffset;
    lowerXfer.OutputAddress = kPhysicalBase + kLowerFramebufferOffset;
    lowerXfer.InputSize = kLowerTransferSize;
    lowerXfer.OutputSize = kLowerTransferSize;
    bool deferred = false;
    Require(filter.SubmitDisplayTransfer(lowerXfer, &deferred), "non-empty lower transfer");
    Require(filter.SawNonEmptyLowerTransfer() && filter.LowerScreenHasContent() &&
                filter.EmptyLowerTransferStreak() == 0U &&
                filter.LastLowerTexturedDraws() == 1U,
            "non-empty lower transfer must mark content present and report draw count");
    // Multi-draw menu frame (e.g. File Select): 3 textured lower draws -> LastLowerTexturedDraws() == 3.
    Require(filter.SubmitDrawPacket(makePacket(-1.0F, -1.0F, 1.0F, 1.0F, false, 320U, true)), "menu draw 1");
    Require(filter.SubmitDrawPacket(makePacket(-1.0F, -1.0F, 1.0F, 1.0F, false, 320U, true)), "menu draw 2");
    Require(filter.SubmitDrawPacket(makePacket(-1.0F, -1.0F, 1.0F, 1.0F, false, 320U, true)), "menu draw 3");
    Require(filter.SubmitDisplayTransfer(lowerXfer, &deferred), "menu lower transfer");
    Require(filter.LowerScreenHasContent() && filter.LastLowerTexturedDraws() == 3U &&
                filter.EmptyLowerTransferStreak() == 0U,
            "multi-draw lower transfer must report exact textured draw count");
    Require(filter.SubmitDisplayTransfer(lowerXfer, &deferred), "empty lower transfer 1");
    Require(filter.SubmitDisplayTransfer(lowerXfer, &deferred), "empty lower transfer 2");
    Require(!filter.LowerScreenHasContent() && filter.LastLowerTexturedDraws() == 0U &&
                filter.EmptyLowerTransferStreak() == 2U,
            "consecutive empty lower transfers must reset draw count and increment empty streak");

    // Inspect queued draw packets to confirm exact widescreen placement, shift, and row scaling!
    const auto batch = queue.TakePendingBatch();
    Require(batch.Draws.size() == 9U, "expected 9 queued draw packets");
    Require(batch.Draws[0].State.Viewport.WidePlacement == 1U &&
                std::fabs(batch.Draws[0].Packet.VertexShader.FloatUniforms[87][1] - (1.0F / kWide)) < 1e-4F,
            "3D perspective draw must widen row FirstRow+1 by 1/kWide");
    Require(batch.Draws[1].State.Viewport.WidePlacement == 1U, "full-width fade must use WidePlacement 1");
    Require(batch.Draws[2].State.Viewport.WidePlacement == 2U &&
                Near(batch.Draws[2].State.Viewport.WideCanvasShift, 1.0F, 1e-3F),
            "left-corner HUD must anchor to +1.0");
    Require(batch.Draws[3].State.Viewport.WidePlacement == 2U &&
                Near(batch.Draws[3].State.Viewport.WideCanvasShift, -1.0F, 1e-3F),
            "right-corner HUD must anchor to -1.0");
    Require(batch.Draws[4].State.Viewport.WidePlacement == 2U &&
                Near(batch.Draws[4].State.Viewport.WideCanvasShift, 0.0F, 1e-3F),
            "centered dialogue box must anchor to 0.0");
    Require(batch.Draws[5].State.Viewport.WidePlacement == 1U, "shared-target lower draw must scale proportionally");

    // 6b. Depthless stereo-perspective 2D UI overlays (e.g. NW4F/FLYT with
    // depth_test=0, depth_write=1 leftover, color_write=RGBA -> 0x1F40):
    // full-screen dim scrims stretch edge-to-edge without 1/kWide shrink,
    // while partial-height dialogue boxes (even full-width) and small glyphs
    // stay uniformly centered via 1/kWide so 9-slice panels and punctuation
    // never split apart or overlap.
    {
        auto scrimPkt = makePacket(-1.0F, -1.0F, 1.0F, 1.0F, true, 400U, true);
        scrimPkt.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -0.001F, 1.0F};
        scrimPkt.Registers[0x107U] = 0x1F40U;
        Require(filter.SubmitDrawPacket(scrimPkt), "stereo 2D full-screen scrim");
        // Full-width bottom dialogue box (top ~ 156, bottom ~ 238 -> NDC x in [-0.98, -0.30]).
        auto dialogBoxPkt = makePacket(-0.98F, -0.99F, -0.30F, 0.99F, true, 400U, true);
        dialogBoxPkt.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -0.001F, 1.0F};
        dialogBoxPkt.Registers[0x107U] = 0x1F40U;
        Require(filter.SubmitDrawPacket(dialogBoxPkt), "stereo 2D dialogue box");
        // Small glyph/ornament on the left half of the dialogue box.
        auto glyphPkt = makePacket(-0.8F, 0.5F, -0.5F, 0.92F, true, 400U, true);
        glyphPkt.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -0.001F, 1.0F};
        glyphPkt.Registers[0x107U] = 0x1F40U;
        Require(filter.SubmitDrawPacket(glyphPkt), "stereo 2D dialogue glyph");
        const auto uiBatch = queue.TakePendingBatch();
        Require(uiBatch.Draws.size() == 3U, "expected 3 stereo 2D UI draws");
        Require(uiBatch.Draws[0].State.Viewport.WidePlacement == 1U &&
                    Near(uiBatch.Draws[0].Packet.VertexShader.FloatUniforms[87][1], 1.0F, 1e-4F),
                "depthless stereo full-screen scrim must stretch edge-to-edge without 1/kWide shrink");
        Require(uiBatch.Draws[1].State.Viewport.WidePlacement == 1U &&
                    Near(uiBatch.Draws[1].Packet.VertexShader.FloatUniforms[87][1], 1.0F / kWide, 1e-4F),
                "depthless stereo partial-height dialogue box must stay uniformly centered via 1/kWide");
        Require(uiBatch.Draws[2].State.Viewport.WidePlacement == 1U &&
                    Near(uiBatch.Draws[2].Packet.VertexShader.FloatUniforms[87][1], 1.0F / kWide, 1e-4F),
                "depthless stereo small sub-quad/glyph must stay uniformly centered via 1/kWide");
    }

    // 7. Lower-screen HUD composition with 2 upper passes (stereo left+right)
    // sharing the same physical color target as the lower pass:
    // - Frame 1 learns mUpperTransfersPerFrame = 2 and mSawLowerPassToSameTarget = true.
    // - Frame 2 withholds the left-eye upper transfer, skips the right-eye pass,
    //   lifts matching lower HUD draws onto the left-eye target, drops non-HUD
    //   lower draws, and releases the composed upper transfer on lower transfer.
    CtrTitleProfile::LowerHudRegion hudRegion{
        252.0F, 0.0F, 320.0F, 34.0F, 72.0F, 36.0F, 0.0F, 0.0F,
        320.0F, 2.0F, 394.0F, 6.0F, 1.0F, 1.0F, false};
    filter.SetLowerHudRegions(&hudRegion, 1U, 2U);
    filter.SetLowerHudComposeEnabled(true);

    Sm3dlPicaDisplayTransfer upperXfer{};
    upperXfer.InputAddress = kGuestBase + kColorOffset;
    upperXfer.OutputAddress = kGuestBase + kLeftFramebufferOffsets[0];
    upperXfer.InputSize = kUpperTransferSize;
    upperXfer.OutputSize = kUpperTransferSize;
    lowerXfer.InputAddress = kGuestBase + kColorOffset;
    lowerXfer.OutputAddress = kGuestBase + kLowerFramebufferOffset;

    Sm3dlPicaMemoryFillCommand colorClear{};
    colorClear.Fills[0].StartAddress = kGuestBase + kColorOffset;
    colorClear.Fills[0].EndAddress = kGuestBase + kColorOffset + 240U * 400U * 4U;
    colorClear.Fills[0].Value = 0U;
    colorClear.Fills[0].Control = 1U;

    // Helper: lower NDC for presented [left..right, top..bottom] on 320x240 lower screen:
    // top = 240 - (maxX + 1)*120 => maxX = (240 - top)/120 - 1; minX = (240 - bottom)/120 - 1
    // left = 320 - (maxY + 1)*160 => maxY = (320 - left)/160 - 1; minY = (320 - right)/160 - 1
    auto makeLowerRect = [&](float left, float top, float right, float bottom) {
        const float minX = (240.0F - bottom) / 120.0F - 1.0F;
        const float maxX = (240.0F - top) / 120.0F - 1.0F;
        const float minY = (320.0F - right) / 160.0F - 1.0F;
        const float maxY = (320.0F - left) / 160.0F - 1.0F;
        return makePacket(minX, minY, maxX, maxY, false, 320U, true);
    };

    // Frame A (calibration): left upper + right upper + lower pass with 2 draws.
    Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "cal left");
    Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "cal left xfer");
    Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "cal right");
    Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "cal right xfer");
    Require(filter.SubmitMemoryFill(colorClear, &deferred), "cal lower clear");
    Require(filter.SubmitDrawPacket(makeLowerRect(260.0F, 4.0F, 316.0F, 28.0F)), "cal lower hud");
    Require(filter.SubmitDrawPacket(makeLowerRect(20.0F, 20.0F, 220.0F, 180.0F)), "cal lower map");
    Require(filter.SubmitDisplayTransfer(lowerXfer, &deferred), "cal lower xfer");
    (void)queue.TakePendingBatch();

    // Frame B (active composition): left upper withheld, right eye dropped,
    // lower clear discarded, HUD lifted, map dropped, composed upper released.
    const auto beforeStats = filter.Stats();
    Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "comp left");
    Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "comp left xfer withheld");
    Require(filter.SubmitMemoryFill(colorClear, &deferred), "comp right clear held");
    Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "comp right dropped");
    Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "comp right xfer dropped");
    Require(filter.SubmitMemoryFill(colorClear, &deferred), "comp lower clear held");
    Require(filter.SubmitDrawPacket(makeLowerRect(260.0F, 4.0F, 316.0F, 28.0F)), "comp lower hud lifted");
    Require(filter.SubmitDrawPacket(makeLowerRect(20.0F, 20.0F, 220.0F, 180.0F)), "comp lower map dropped");
    Require(filter.SubmitDisplayTransfer(lowerXfer, &deferred), "comp lower xfer releases upper");

    const auto afterStats = filter.Stats();
    const auto compBatch = queue.TakePendingBatch();
    Require(afterStats.ComposedLowerHudFrames == beforeStats.ComposedLowerHudFrames + 1U,
            "expected 1 composed lower HUD frame");
    Require(afterStats.DroppedRightEyeDraws == beforeStats.DroppedRightEyeDraws + 1U,
            "expected 1 dropped right-eye draw");
    Require(afterStats.LiftedLowerHudDraws == beforeStats.LiftedLowerHudDraws + 1U,
            "expected 1 lifted lower HUD draw");
    Require(afterStats.DroppedLowerHudDraws == beforeStats.DroppedLowerHudDraws + 1U,
            "expected 1 dropped non-HUD lower draw");
    Require(compBatch.Draws.size() == 2U, "expected only left-eye 3D + lifted HUD draw in composed batch");
    Require(compBatch.Draws[1].State.Viewport.WidePlacement == 2U &&
                Near(compBatch.Draws[1].State.Viewport.WideCanvasShift, -1.0F, 1e-3F),
            "lifted HUD draw must anchor to right edge (-1.0)");
    Require(compBatch.DisplayTransfers.size() == 1U &&
                compBatch.DisplayTransfers[0].Transfer.OutputSize == kUpperTransferSize,
            "composed frame must release only the withheld upper transfer");

    // 7b. Mid-frame LowerHudCompose true -> false / SetLowerHudSuppressed(true)
    // transition on a shared upper/lower color buffer: once the upper transfer was
    // withheld and the lower clear fill held, disabling/suppressing compose before
    // the first lower draw MUST immediately release the withheld upper transfer and
    // restore the held lower clear fill strictly BEFORE any lower draw writes to
    // the shared color buffer.
    {
        Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                "c1 left upper");
        Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "c1 left xfer withheld");
        Require(filter.SubmitMemoryFill(colorClear, &deferred), "c1 right clear held");
        Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                "c1 right dropped");
        Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "c1 right xfer dropped");
        Require(filter.SubmitMemoryFill(colorClear, &deferred), "c1 lower clear held");
        Require(queue.HasHeldColorFill(), "c1 lower clear fill must be held while upper transfer is withheld");

        filter.SetLowerHudComposeEnabled(false);
        filter.SetLowerHudSuppressed(true);

        Require(filter.SubmitDrawPacket(makeLowerRect(20.0F, 20.0F, 220.0F, 180.0F)),
                "c1 lower draw after mid-frame compose exit");
        Require(filter.SubmitDisplayTransfer(lowerXfer, &deferred), "c1 lower xfer");
        const auto c1Batch = queue.TakePendingBatch();
        Require(!queue.HasHeldColorFill(), "c1 held lower clear fill must be restored on mid-frame compose exit");
        Require(c1Batch.Draws.size() == 2U && c1Batch.DisplayTransfers.size() == 2U &&
                    c1Batch.MemoryFills.size() == 1U,
                "c1 mid-frame compose exit must emit upper draw, released upper transfer, restored lower clear, lower draw, and lower transfer");
        const uint64_t upperSubId = c1Batch.Draws[0].Id;
        const uint64_t lowerSubId = c1Batch.Draws[1].Id;
        const auto& releasedUpper = c1Batch.DisplayTransfers[0];
        const auto& restoredClear = c1Batch.MemoryFills[0];
        Require(releasedUpper.AfterDrawSubmissionId == upperSubId &&
                    releasedUpper.OutputPhysicalAddress == kPhysicalBase + kLeftFramebufferOffsets[0] &&
                    restoredClear.BeforeDrawSubmissionId == lowerSubId &&
                    restoredClear.OrderCompletionId > releasedUpper.CompletionId,
                "c1 mid-frame compose exit must release withheld upper transfer strictly before restored lower clear and lower draw");

        filter.SetLowerHudSuppressed(false);
        filter.SetLowerHudComposeEnabled(true);
    }

    // Frame C (modal open -> compose disabled): lower draws pass through un-dropped.
    filter.SetLowerHudComposeEnabled(false);
    Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "modal left");
    Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "modal left xfer");
    Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "modal right");
    Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "modal right xfer");
    Require(filter.SubmitDrawPacket(makeLowerRect(20.0F, 20.0F, 220.0F, 180.0F)), "modal map visible");
    Require(filter.SubmitDisplayTransfer(lowerXfer, &deferred), "modal lower xfer");
    const auto modalBatch = queue.TakePendingBatch();
    Require(modalBatch.Draws.size() == 3U && modalBatch.DisplayTransfers.size() == 3U,
            "disabled HUD composition must forward full upper and lower passes for modals");

    // Frame D (non-lower draw into mComposedColorPhys without a held fill):
    // must still flush the withheld upper transfer before the non-lower draw
    // overwrites the shared colour target.
    filter.SetLowerHudComposeEnabled(true);
    // Calibration lower pass first so mLastLowerTexturedDraws >= 2.
    Require(filter.SubmitDrawPacket(makeLowerRect(260.0F, 4.0F, 316.0F, 28.0F)), "frame d cal lower 1");
    Require(filter.SubmitDrawPacket(makeLowerRect(20.0F, 20.0F, 220.0F, 180.0F)), "frame d cal lower 2");
    Require(filter.SubmitDisplayTransfer(lowerXfer, &deferred), "frame d cal lower xfer");
    (void)queue.TakePendingBatch();
    // Single-pass upper calibration so mSkippingRightEye is false when upper is withheld.
    Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "frame d 1pass upper");
    Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "frame d 1pass upper xfer");
    Require(filter.SubmitDrawPacket(makeLowerRect(260.0F, 4.0F, 316.0F, 28.0F)), "frame d 1pass lower 1");
    Require(filter.SubmitDrawPacket(makeLowerRect(20.0F, 20.0F, 220.0F, 180.0F)), "frame d 1pass lower 2");
    Require(filter.SubmitDisplayTransfer(lowerXfer, &deferred), "frame d 1pass lower xfer");
    (void)queue.TakePendingBatch();
    // Withhold upper transfer, then issue a non-lower draw targeting the same
    // colour physical address WITHOUT any memory fill first.
    Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "frame d upper");
    Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "frame d upper withheld");
    Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
            "frame d non-lower draw flushes withheld upper");
    const auto flushBatch = queue.TakePendingBatch();
    Require(flushBatch.Draws.size() == 2U && flushBatch.DisplayTransfers.size() == 1U &&
                flushBatch.DisplayTransfers[0].AfterDrawSubmissionId == flushBatch.Draws[0].Id,
            "non-lower draw targeting shared colour address must flush withheld upper transfer first");

    // Finish Frame D with a lower pass so Frame E begins at mUpperTransfersThisFrame == 0.
    Require(filter.SubmitDrawPacket(makeLowerRect(260.0F, 4.0F, 316.0F, 28.0F)), "frame d finish lower 1");
    Require(filter.SubmitDrawPacket(makeLowerRect(20.0F, 20.0F, 220.0F, 180.0F)), "frame d finish lower 2");
    Require(filter.SubmitDisplayTransfer(lowerXfer, &deferred), "frame d finish lower xfer");
    (void)queue.TakePendingBatch();

    // Frame E (Reset on savestate load): clears withheld transfer, held fill,
    // and calibration state cleanly while preserving widescreen factor.
    Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "frame e upper");
    Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "frame e upper withheld");
    Require(filter.SubmitMemoryFill(colorClear, &deferred), "frame e held clear");
    Require(queue.HasHeldColorFill(), "expected held colour fill before Reset()");
    filter.Reset();
    Require(!queue.HasHeldColorFill() && !filter.LowerScreenHasContent() &&
                !filter.SawNonEmptyLowerTransfer() && filter.LastLowerTexturedDraws() == 0U &&
                filter.EmptyLowerTransferStreak() == 0U,
            "Reset() must discard held colour fills and clear transient lower-screen state");
    (void)queue.TakePendingBatch();
    // After Reset(), the first upper transfer forwards immediately (re-calibrating).
    Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "post-reset upper");
    Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "post-reset upper xfer");
    const auto postResetBatch = queue.TakePendingBatch();
    Require(postResetBatch.Draws.size() == 1U && postResetBatch.DisplayTransfers.size() == 1U,
            "after Reset(), first upper transfer must forward cleanly while re-calibrating");

    // 8. LowerHudRegion::YieldToUpperUi: a transient upper-screen 2D banner in the
    // top-right corner suppresses only the overlapping yielding region for that frame,
    // while keeping non-overlapping regions lifted and automatically resuming on the next
    // frame once the banner clears. Full-screen fades must not suppress lifting.
    CtrTitleProfile::LowerHudRegion yieldRegions[2] = {
        {252.0F, 0.0F, 320.0F, 34.0F, 72.0F, 36.0F, 0.0F, 0.0F,
         320.0F, 2.0F, 394.0F, 6.0F, 1.0F, 1.0F, false, true},
        {270.0F, 168.0F, 320.0F, 215.0F, 52.0F, 52.0F, 0.0F, 0.0F,
         317.0F, 172.0F, 394.0F, 40.0F, 1.0F, 1.0F, false, false},
    };
    filter.Reset();
    filter.SetLowerHudRegions(yieldRegions, 2U, 2U);
    filter.SetLowerHudComposeEnabled(true);
    auto makeUpperOrthoRect = [&](float left, float top, float right, float bottom) {
        const float minX = 1.0F - bottom / 120.0F;
        const float maxX = 1.0F - top / 120.0F;
        const float minY = 1.0F - right / 200.0F;
        const float maxY = 1.0F - left / 200.0F;
        return makePacket(minX, minY, maxX, maxY, false, 400U, true);
    };
    // Calibrate 2 upper passes + shared lower target.
    Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "yield cal left");
    Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "yield cal left xfer");
    Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "yield cal right");
    Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "yield cal right xfer");
    Require(filter.SubmitMemoryFill(colorClear, &deferred), "yield cal lower clear");
    Require(filter.SubmitDrawPacket(makeLowerRect(260.0F, 4.0F, 316.0F, 28.0F)), "yield cal lower top");
    Require(filter.SubmitDrawPacket(makeLowerRect(275.0F, 174.0F, 315.0F, 210.0F)), "yield cal lower btn");
    Require(filter.SubmitDisplayTransfer(lowerXfer, &deferred), "yield cal lower xfer");
    (void)queue.TakePendingBatch();

    // Frame with transient top-right upper banner [310..396, 4..32]: region 0 yields, region 1 lifts.
    Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "yield overlap 3d");
    Require(filter.SubmitDrawPacket(makeUpperOrthoRect(310.0F, 4.0F, 396.0F, 32.0F)), "yield overlap banner");
    Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "yield overlap left xfer");
    Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "yield overlap right xfer");
    Require(filter.SubmitMemoryFill(colorClear, &deferred), "yield overlap lower clear");
    Require(filter.SubmitDrawPacket(makeLowerRect(260.0F, 4.0F, 316.0F, 28.0F)), "yield overlap lower r0 dropped");
    Require(filter.SubmitDrawPacket(makeLowerRect(275.0F, 174.0F, 315.0F, 210.0F)), "yield overlap lower r1 lifted");
    Require(filter.SubmitDisplayTransfer(lowerXfer, &deferred), "yield overlap lower xfer");
    const auto yieldOverlapBatch = queue.TakePendingBatch();
    Require(yieldOverlapBatch.Draws.size() == 3U,
            "overlapping upper banner must suppress YieldToUpperUi region while keeping non-overlapping HUD lifted");

    // Next frame with full-screen fade only (no corner banner): BOTH regions lift cleanly again.
    Require(filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "yield clear 3d");
    Require(filter.SubmitDrawPacket(makeUpperOrthoRect(0.0F, 0.0F, 400.0F, 240.0F)), "yield clear fullscreen fade");
    Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "yield clear left xfer");
    Require(filter.SubmitDisplayTransfer(upperXfer, &deferred), "yield clear right xfer");
    Require(filter.SubmitMemoryFill(colorClear, &deferred), "yield clear lower clear");
    Require(filter.SubmitDrawPacket(makeLowerRect(260.0F, 4.0F, 316.0F, 28.0F)), "yield clear lower r0 lifted");
    Require(filter.SubmitDrawPacket(makeLowerRect(275.0F, 174.0F, 315.0F, 210.0F)), "yield clear lower r1 lifted");
    Require(filter.SubmitDisplayTransfer(lowerXfer, &deferred), "yield clear lower xfer");
    const auto yieldClearBatch = queue.TakePendingBatch();
    Require(yieldClearBatch.Draws.size() == 4U,
            "full-screen fade must not suppress YieldToUpperUi, and region must resume once banner clears");

    // 8b. UpperHudRegion::MinRight: a bottom-right button cluster whose source
    // box [276..408, 144..244] overlaps a bottom-centre bar [74..326, 204..242]
    // (rules match first-come) must leave every piece that ends left of
    // MinRight to the later bar rule, and still take its own buttons.
    {
        CtrWidescreenFilter minRightFilter(queue, mem, kWide);
        minRightFilter.SetFilterSkipsRightEye(true);
        CtrTitleProfile::UpperHudRegion mr[2]{};
        mr[0].SrcLeft = 276.0F;
        mr[0].SrcTop = 144.0F;
        mr[0].SrcRight = 408.0F;
        mr[0].SrcBottom = 244.0F;
        mr[0].MaxDrawWidth = 136.0F;
        mr[0].MaxDrawHeight = 102.0F;
        mr[0].MinRight = 340.0F;
        mr[0].AnchorX = 387.0F;
        mr[0].AnchorY = 236.0F;
        mr[0].TargetX = 347.0F;
        mr[0].TargetY = 58.0F;
        mr[0].WideSide = 1.0F;
        mr[0].DepthlessOnly = false;
        mr[0].TexturedOnly = false;
        mr[0].SuppressDuringWideOverlay = false;
        mr[1] = mr[0];
        mr[1].SrcLeft = 74.0F;
        mr[1].SrcTop = 204.0F;
        mr[1].SrcRight = 326.0F;
        mr[1].SrcBottom = 242.0F;
        mr[1].MaxDrawWidth = 256.0F;
        mr[1].MaxDrawHeight = 38.0F;
        mr[1].MinRight = 0.0F;
        mr[1].AnchorX = 200.0F;
        mr[1].AnchorY = 238.0F;
        mr[1].TargetX = 200.0F;
        mr[1].TargetY = 231.5F;
        mr[1].WideSide = 0.0F;
        minRightFilter.SetUpperHudRegions(mr, 1U);
        // Cluster rule alone: a bar piece at the bar's right end (the time
        // marker late on the third day) is not taken by the cluster...
        Require(minRightFilter.SubmitDrawPacket(makeUpperOrthoRect(290.0F, 206.0F, 324.0F, 228.0F)),
                "MinRight bar piece");
        Require(minRightFilter.Stats().RelocatedUpperHudDraws == 0U,
                "UpperHudRegion MinRight must skip a draw whose right edge is left of MinRight");
        // ...while the A cluster [336..400] and the B cluster [289..353] still are.
        Require(minRightFilter.SubmitDrawPacket(makeUpperOrthoRect(336.0F, 159.0F, 400.0F, 236.0F)),
                "MinRight A cluster");
        Require(minRightFilter.SubmitDrawPacket(makeUpperOrthoRect(289.0F, 170.0F, 353.0F, 236.0F)),
                "MinRight B cluster");
        Require(minRightFilter.Stats().RelocatedUpperHudDraws == 2U,
                "UpperHudRegion MinRight must keep relocating draws that reach MinRight");
        // Both rules: the bar piece now falls through to the bar rule.
        minRightFilter.SetUpperHudRegions(mr, 2U);
        Require(minRightFilter.SubmitDrawPacket(makeUpperOrthoRect(290.0F, 206.0F, 324.0F, 228.0F)),
                "MinRight bar piece, both rules");
        Require(minRightFilter.Stats().RelocatedUpperHudDraws == 3U,
                "a bar piece skipped by the cluster's MinRight must be relocated by the later bar rule");
        (void)queue.TakePendingBatch();
    }

    // 9. UpperHudRegions relocation (both stereo perspective depthless overlays
    // and orthographic 2D overlays), wide dialogue suppression,
    // UpperBottomDialogActive() signalling, SetUpperHudRelocateEnabled(false),
    // and SetFilterSkipsRightEye(true) without LowerHudComposeEnabled.
    {
        CtrWidescreenFilter upperFilter(queue, mem, kWide);
        upperFilter.SetFilterSkipsRightEye(true);
        Require(!upperFilter.UpperBottomDialogActive(),
                "UpperBottomDialogActive starts false");

        CtrTitleProfile::UpperHudRegion regions[2]{};
        // Region 0: stereo depthless textured widget on upper-left [4..120, 4..64],
        // relocated toward left wide edge (-1), requires 128x64 texture, clips to source,
        // and suppresses during wide dialogue overlays.
        regions[0].SrcLeft = 4.0F;
        regions[0].SrcTop = 4.0F;
        regions[0].SrcRight = 120.0F;
        regions[0].SrcBottom = 64.0F;
        regions[0].MaxDrawWidth = 140.0F;
        regions[0].MaxDrawHeight = 80.0F;
        regions[0].AnchorX = 4.0F;
        regions[0].AnchorY = 4.0F;
        regions[0].TargetX = 4.0F;
        regions[0].TargetY = 4.0F;
        regions[0].Scale = 1.0F;
        regions[0].WideSide = -1.0F;
        regions[0].ClipToSourceRegion = true;
        regions[0].DepthlessOnly = true;
        regions[0].TexturedOnly = true;
        regions[0].SuppressDuringWideOverlay = true;
        regions[0].RequiredTextureWidth = 128U;
        regions[0].RequiredTextureHeight = 64U;

        // Region 1: upper-right orthographic widget [280..396, 4..64], anchored
        // to right edge (+1), allowing depth-tested/untextured draws and active
        // even during wide overlays.
        regions[1].SrcLeft = 280.0F;
        regions[1].SrcTop = 4.0F;
        regions[1].SrcRight = 396.0F;
        regions[1].SrcBottom = 64.0F;
        regions[1].MaxDrawWidth = 140.0F;
        regions[1].MaxDrawHeight = 80.0F;
        regions[1].AnchorX = 396.0F;
        regions[1].AnchorY = 4.0F;
        regions[1].TargetX = 396.0F;
        regions[1].TargetY = 4.0F;
        regions[1].Scale = 1.0F;
        regions[1].WideSide = 1.0F;
        regions[1].DepthlessOnly = false;
        regions[1].TexturedOnly = false;
        regions[1].SuppressDuringWideOverlay = false;

        upperFilter.SetUpperHudRegions(regions, 2U);

        auto makeUpperPerspRect = [&](float left, float top, float right, float bottom,
                                      bool textured, uint32_t colorMask,
                                      uint16_t texW, uint16_t texH) {
            const float minX = 1.0F - bottom / 120.0F;
            const float maxX = 1.0F - top / 120.0F;
            const float minY = 1.0F - right / 200.0F;
            const float maxY = 1.0F - left / 200.0F;
            auto pkt = makePacket(minX, minY, maxX, maxY, true, 400U, textured);
            pkt.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -0.001F, 1.0F};
            pkt.Registers[0x107U] = colorMask;
            pkt.Registers[0x082U] = (static_cast<uint32_t>(texW) << 16U) | texH;
            return pkt;
        };

        // Calibration pass 1: test filters on Region 0 (perspective depthless overlay):
        // (a) Depth-tested 3D scene draw inside box -> skipped by DepthlessOnly.
        {
            auto depthTested3d = makeUpperPerspRect(10.0F, 8.0F, 90.0F, 48.0F, true, 0x1F41U, 128U, 64U);
            depthTested3d.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -1.0F, 0.0F};
            Require(upperFilter.SubmitDrawPacket(depthTested3d), "depth-tested draw");
        }
        // (b) Untextured depthless overlay inside box -> skipped by TexturedOnly.
        Require(upperFilter.SubmitDrawPacket(
                    makeUpperPerspRect(10.0F, 8.0F, 90.0F, 48.0F, false, 0x1F40U, 128U, 64U)),
                "untextured depthless draw");
        // (c) Wrong texture dimensions -> skipped by RequiredTextureWidth/Height.
        Require(upperFilter.SubmitDrawPacket(
                    makeUpperPerspRect(10.0F, 8.0F, 90.0F, 48.0F, true, 0x1F40U, 64U, 64U)),
                "wrong texture size draw");
        Require(upperFilter.Stats().RelocatedUpperHudDraws == 0U,
                "filtered draws must not trigger upper HUD relocation");

        // (d) Matching stereo depthless textured widget -> relocated via WidePlacement 1 + 1/kWide.
        Require(upperFilter.SubmitDrawPacket(
                    makeUpperPerspRect(10.0F, 8.0F, 90.0F, 48.0F, true, 0x1F40U, 128U, 64U)),
                "matching stereo upper HUD");
        Require(upperFilter.Stats().RelocatedUpperHudDraws == 1U,
                "matching stereo depthless HUD must relocate");

        // (e) Matching ortho widget for Region 1 -> relocated via WidePlacement 2, shift -1.
        Require(upperFilter.SubmitDrawPacket(
                    makeUpperOrthoRect(300.0F, 8.0F, 390.0F, 48.0F)),
                "matching ortho upper HUD");
        Require(upperFilter.Stats().RelocatedUpperHudDraws == 2U,
                "matching ortho upper HUD must relocate");

        // (f) Wide dialogue overlay at bottom [60..340, 175..225]:
        // sets mUpperWideOverlaySeenThisPass and mUpperBottomDialogSeenThisPass.
        Require(upperFilter.SubmitDrawPacket(
                    makeUpperPerspRect(60.0F, 175.0F, 340.0F, 225.0F, true, 0x1F40U, 256U, 64U)),
                "bottom wide dialogue panel");

        // (g) Subsequent Region 0 draw in same pass is suppressed by SuppressDuringWideOverlay.
        Require(upperFilter.SubmitDrawPacket(
                    makeUpperPerspRect(10.0F, 8.0F, 90.0F, 48.0F, true, 0x1F40U, 128U, 64U)),
                "suppressed upper HUD during wide overlay");
        Require(upperFilter.Stats().RelocatedUpperHudDraws == 2U,
                "SuppressDuringWideOverlay must suppress subsequent Region 0 relocation in the same pass");

        // (h) Subsequent Region 1 draw (SuppressDuringWideOverlay=false) still relocates.
        Require(upperFilter.SubmitDrawPacket(
                    makeUpperOrthoRect(300.0F, 8.0F, 390.0F, 48.0F)),
                "non-suppressed upper HUD during wide overlay");
        Require(upperFilter.Stats().RelocatedUpperHudDraws == 3U,
                "Region 1 with SuppressDuringWideOverlay=false must still relocate");

        // Finish calibration frame: first upper xfer publishes UpperBottomDialogActive() == true,
        // plus second upper xfer + lower xfer calibrates mUpperTransfersPerFrame = 2.
        Require(upperFilter.SubmitDisplayTransfer(upperXfer, &deferred), "upper hud cal left xfer");
        Require(upperFilter.UpperBottomDialogActive(),
                "first upper transfer must publish UpperBottomDialogActive=true when bottom dialogue drawn");
        Require(upperFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                "upper hud cal right draw");
        Require(upperFilter.SubmitDisplayTransfer(upperXfer, &deferred), "upper hud cal right xfer");
        Require(upperFilter.SubmitMemoryFill(colorClear, &deferred), "upper hud cal lower clear");
        Require(upperFilter.SubmitDrawPacket(makeLowerRect(20.0F, 20.0F, 200.0F, 180.0F)),
                "upper hud cal lower draw");
        Require(upperFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "upper hud cal lower xfer");

        const auto upperCalBatch = queue.TakePendingBatch();
        // Draws: 3 skipped persp (0..2), 1 stereo relocated (3), 1 ortho relocated (4),
        // 1 wide dialogue (5), 1 suppressed persp (6), 1 ortho relocated (7),
        // 1 cal right 3D (8), 1 cal lower (9) => 10 draws.
        Require(upperCalBatch.Draws.size() == 10U, "expected 10 draws in upper HUD calibration batch");

        CtrUpperScreenPlacement expectedLeft{};
        expectedLeft.Moves = true;
        expectedLeft.AnchorX = 4.0F;
        expectedLeft.AnchorY = 4.0F;
        expectedLeft.TargetX = 4.0F;
        expectedLeft.TargetY = 4.0F;
        expectedLeft.Scale = 1.0F;
        expectedLeft.WideSide = -1.0F;
        const auto expectedStereoVp = CtrUpperScreenViewportFor(expectedLeft, kWide);
        Require(upperCalBatch.Draws[3].State.Viewport.WidePlacement == 1U &&
                    upperCalBatch.Draws[3].Packet.CompositionDomain == Sm3dlPicaCompositionDomain::Ui &&
                    upperCalBatch.Draws[3].State.Viewport.CornerX == expectedStereoVp.CornerX &&
                    upperCalBatch.Draws[3].State.Viewport.CornerY == expectedStereoVp.CornerY &&
                    Near(upperCalBatch.Draws[3].Packet.VertexShader.FloatUniforms[87][1], 1.0F / kWide, 1e-4F),
                "stereo relocated upper HUD must match CtrUpperScreenViewportFor(wide), tag Ui domain, and scale projection row by 1/kWide");
        Require(upperCalBatch.Draws[0].Packet.CompositionDomain != Sm3dlPicaCompositionDomain::Ui,
                "depth-tested 3D perspective world draw must not be tagged with Ui CompositionDomain");

        CtrUpperScreenPlacement expectedRight{};
        expectedRight.Moves = true;
        expectedRight.AnchorX = 396.0F;
        expectedRight.AnchorY = 4.0F;
        expectedRight.TargetX = 396.0F;
        expectedRight.TargetY = 4.0F;
        expectedRight.Scale = 1.0F;
        expectedRight.WideSide = 1.0F;
        const auto expectedOrthoVp = CtrUpperScreenViewportFor(expectedRight, 1.0F);
        Require(upperCalBatch.Draws[4].State.Viewport.WidePlacement == 2U &&
                    Near(upperCalBatch.Draws[4].State.Viewport.WideCanvasShift, -1.0F, 1e-4F) &&
                    upperCalBatch.Draws[4].State.Viewport.CornerX == expectedOrthoVp.CornerX &&
                    upperCalBatch.Draws[4].State.Viewport.CornerY == expectedOrthoVp.CornerY,
                "ortho relocated upper HUD must match CtrUpperScreenViewportFor(1.0) with WidePlacement 2 and -WideSide shift");

        // Frame 2: with SetFilterSkipsRightEye(true) and calibrated 2 upper passes
        // (LowerHudComposeEnabled == false):
        // - Upper left pass has NO dialogue -> first upper transfer clears UpperBottomDialogActive.
        // - SetUpperHudRelocateEnabled(false) prevents upper HUD relocation.
        // - Right-eye clear is discarded, right-eye draw and right-eye upper transfer are dropped!
        // - Lower clear and lower draw execute normally (not dropped!).
        upperFilter.SetUpperHudRelocateEnabled(false);
        const auto statsBeforeSkip = upperFilter.Stats();
        Require(upperFilter.SubmitDrawPacket(
                    makeUpperPerspRect(10.0F, 8.0F, 90.0F, 48.0F, true, 0x1F40U, 128U, 64U)),
                "frame 2 disabled relocate");
        Require(upperFilter.Stats().RelocatedUpperHudDraws == statsBeforeSkip.RelocatedUpperHudDraws,
                "SetUpperHudRelocateEnabled(false) must disable upper HUD relocation");
        Require(upperFilter.SubmitDisplayTransfer(upperXfer, &deferred), "frame 2 left xfer");
        Require(!upperFilter.UpperBottomDialogActive(),
                "UpperBottomDialogActive must clear once frame has no bottom dialogue");
        Require(upperFilter.SubmitMemoryFill(colorClear, &deferred), "frame 2 right fill held");
        Require(upperFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                "frame 2 right draw dropped");
        Require(upperFilter.SubmitDisplayTransfer(upperXfer, &deferred), "frame 2 right xfer dropped");
        Require(upperFilter.SubmitMemoryFill(colorClear, &deferred), "frame 2 lower clear runs");
        Require(upperFilter.SubmitDrawPacket(makeLowerRect(20.0F, 20.0F, 200.0F, 180.0F)),
                "frame 2 lower draw preserved");
        Require(upperFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "frame 2 lower xfer");

        const auto statsAfterSkip = upperFilter.Stats();
        const auto skipBatch = queue.TakePendingBatch();
        Require(statsAfterSkip.DroppedRightEyeDraws == statsBeforeSkip.DroppedRightEyeDraws + 1U,
                "SetFilterSkipsRightEye(true) must drop right-eye upper draw even with LowerHudComposeEnabled=false");
        Require(skipBatch.Draws.size() == 2U && skipBatch.DisplayTransfers.size() == 2U,
                "SetFilterSkipsRightEye(true) must emit only left upper + lower draws/transfers");

        // Frame 3: horizontally padded bottom dialogue banner ([-56..456, 117..245])
        // still counts as UpperBottomDialogActive even when width exceeds 400px,
        // while a fullscreen fade ([0..400, 0..240]) does not.
        Require(upperFilter.SubmitDrawPacket(
                    makeUpperPerspRect(-56.0F, 117.0F, 456.0F, 245.0F, true, 0x1F40U, 128U, 256U)),
                "frame 3 wide bottom dialogue draw");
        Require(upperFilter.SubmitDisplayTransfer(upperXfer, &deferred), "frame 3 left xfer");
        Require(upperFilter.UpperBottomDialogActive(),
                "horizontally padded bottom dialogue box must set UpperBottomDialogActive=true");
        Require(upperFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "frame 3 lower xfer");
        (void)queue.TakePendingBatch();
    }

    // 10. Generic HUD scaling (SetHudScale / HudScale) across lifted lower HUD
    // regions, relocated stereo/ortho upper HUD regions, tight-margin corner
    // preservation, and scaled YieldToUpperUi overlap detection.
    {
        CtrWidescreenFilter hudFilter(queue, mem, kWide);
        Require(Near(hudFilter.HudScale(), 1.0F, 1e-5F), "CtrWidescreenFilter default HudScale must be 1.0");
        hudFilter.SetHudScale(0.20F);
        Require(Near(hudFilter.HudScale(), kCtrHudMinScale, 1e-5F),
                "CtrWidescreenFilter SetHudScale must clamp below kCtrHudMinScale");
        hudFilter.SetHudScale(3.00F);
        Require(Near(hudFilter.HudScale(), kCtrHudMaxScale, 1e-5F),
                "CtrWidescreenFilter SetHudScale must clamp above kCtrHudMaxScale");
        hudFilter.SetHudScale(std::bit_cast<float>(0x7FC00000U));
        Require(Near(hudFilter.HudScale(), 1.0F, 1e-5F),
                "CtrWidescreenFilter SetHudScale(NaN) must fall back to 1.0");

        CtrTitleProfile::LowerHudRegion lowerRegions[2] = {
            // Region 0: inside safe margin (368, 24), right-anchored (+1), yields to upper UI.
            {240.0F, 0.0F, 320.0F, 40.0F, 90.0F, 50.0F, 0.0F, 0.0F,
             320.0F, 0.0F, 368.0F, 24.0F, 0.80F, 1.0F, false, true},
            // Region 1: tight-margin outside safe area (394 > 384, 236 > 231), stays pinned.
            {260.0F, 180.0F, 320.0F, 230.0F, 70.0F, 60.0F, 0.0F, 0.0F,
             320.0F, 230.0F, 394.0F, 236.0F, 0.60F, 1.0F, false, false},
        };
        CtrTitleProfile::UpperHudRegion upperRegions[2]{};
        // Upper Region 0: stereo depthless widget inside safe margin (24, 20), left-anchored (-1).
        upperRegions[0].SrcLeft = 8.0F;
        upperRegions[0].SrcTop = 8.0F;
        upperRegions[0].SrcRight = 108.0F;
        upperRegions[0].SrcBottom = 56.0F;
        upperRegions[0].MaxDrawWidth = 120.0F;
        upperRegions[0].MaxDrawHeight = 60.0F;
        upperRegions[0].AnchorX = 8.0F;
        upperRegions[0].AnchorY = 8.0F;
        upperRegions[0].TargetX = 24.0F;
        upperRegions[0].TargetY = 20.0F;
        upperRegions[0].Scale = 0.80F;
        upperRegions[0].WideSide = -1.0F;
        upperRegions[0].DepthlessOnly = true;
        upperRegions[0].TexturedOnly = true;
        upperRegions[0].SuppressDuringWideOverlay = false;
        // Upper Region 1: ortho widget outside safe margin (4 < 16, 236 > 231), stays pinned
        // and stays clear of top-right Lower Region 0's YieldToUpperUi footprint.
        upperRegions[1].SrcLeft = 4.0F;
        upperRegions[1].SrcTop = 192.0F;
        upperRegions[1].SrcRight = 104.0F;
        upperRegions[1].SrcBottom = 236.0F;
        upperRegions[1].MaxDrawWidth = 120.0F;
        upperRegions[1].MaxDrawHeight = 60.0F;
        upperRegions[1].AnchorX = 4.0F;
        upperRegions[1].AnchorY = 236.0F;
        upperRegions[1].TargetX = 4.0F;
        upperRegions[1].TargetY = 236.0F;
        upperRegions[1].Scale = 0.80F;
        upperRegions[1].WideSide = -1.0F;
        upperRegions[1].DepthlessOnly = false;
        upperRegions[1].TexturedOnly = false;
        upperRegions[1].SuppressDuringWideOverlay = false;

        hudFilter.SetLowerHudRegions(lowerRegions, 2U, 2U);
        hudFilter.SetUpperHudRegions(upperRegions, 2U);
        hudFilter.SetLowerHudComposeEnabled(true);

        auto makeUpperPerspHud = [&](float left, float top, float right, float bottom) {
            const float minX = 1.0F - bottom / 120.0F;
            const float maxX = 1.0F - top / 120.0F;
            const float minY = 1.0F - right / 200.0F;
            const float maxY = 1.0F - left / 200.0F;
            auto pkt = makePacket(minX, minY, maxX, maxY, true, 400U, true);
            pkt.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -0.001F, 1.0F};
            pkt.Registers[0x107U] = 0x1F40U;
            return pkt;
        };

        // Calibration frame (1 upper pass + shared lower target with 2 textured draws).
        Require(hudFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                "hud scale cal upper");
        Require(hudFilter.SubmitDisplayTransfer(upperXfer, &deferred), "hud scale cal upper xfer");
        Require(hudFilter.SubmitMemoryFill(colorClear, &deferred), "hud scale cal lower clear");
        Require(hudFilter.SubmitDrawPacket(makeLowerRect(250.0F, 4.0F, 316.0F, 36.0F)), "hud scale cal lower 0");
        Require(hudFilter.SubmitDrawPacket(makeLowerRect(268.0F, 188.0F, 316.0F, 224.0F)), "hud scale cal lower 1");
        Require(hudFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "hud scale cal lower xfer");
        (void)queue.TakePendingBatch();

        // Frame 1 at 1.25x: verify exact scaled upper & lower viewports and safe-margin behaviour.
        constexpr float kScaleLarge = 1.25F;
        hudFilter.SetHudScale(kScaleLarge);
        Require(hudFilter.SubmitDrawPacket(makeUpperPerspHud(12.0F, 12.0F, 96.0F, 48.0F)),
                "hud scale upper 0 stereo");
        Require(hudFilter.SubmitDrawPacket(makeUpperOrthoRect(8.0F, 198.0F, 96.0F, 232.0F)),
                "hud scale upper 1 ortho");
        Require(hudFilter.SubmitDisplayTransfer(upperXfer, &deferred), "hud scale f1 upper xfer");
        Require(hudFilter.SubmitMemoryFill(colorClear, &deferred), "hud scale f1 lower clear");
        Require(hudFilter.SubmitDrawPacket(makeLowerRect(250.0F, 4.0F, 316.0F, 36.0F)), "hud scale f1 lower 0");
        Require(hudFilter.SubmitDrawPacket(makeLowerRect(268.0F, 188.0F, 316.0F, 224.0F)), "hud scale f1 lower 1");
        Require(hudFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "hud scale f1 lower xfer");
        const auto f1Batch = queue.TakePendingBatch();
        Require(f1Batch.Draws.size() == 4U, "expected 2 relocated upper + 2 lifted lower HUD draws at 1.25x");

        const auto expUpper0Target = ScaleCtrHudCornerTarget(24.0F, 20.0F, -1.0F, kScaleLarge);
        CtrUpperScreenPlacement expUpper0{};
        expUpper0.Moves = true;
        expUpper0.Scale = 0.80F * kScaleLarge;
        expUpper0.AnchorX = 8.0F;
        expUpper0.AnchorY = 8.0F;
        expUpper0.TargetX = expUpper0Target.X;
        expUpper0.TargetY = expUpper0Target.Y;
        expUpper0.WideSide = -1.0F;
        const auto expUpper0Vp = CtrUpperScreenViewportFor(expUpper0, kWide);
        Require(f1Batch.Draws[0].State.Viewport.CornerX == expUpper0Vp.CornerX &&
                    f1Batch.Draws[0].State.Viewport.CornerY == expUpper0Vp.CornerY &&
                    Near(f1Batch.Draws[0].State.Viewport.HalfWidth, expUpper0Vp.HalfWidth, 1e-3F) &&
                    Near(f1Batch.Draws[0].State.Viewport.HalfHeight, expUpper0Vp.HalfHeight, 1e-3F),
                "stereo UpperHudRegion did not scale around safe-margin corner at 1.25x");

        CtrUpperScreenPlacement expUpper1{};
        expUpper1.Moves = true;
        expUpper1.Scale = 0.80F * kScaleLarge;
        expUpper1.AnchorX = 4.0F;
        expUpper1.AnchorY = 236.0F;
        expUpper1.TargetX = 4.0F;
        expUpper1.TargetY = 236.0F;
        expUpper1.WideSide = -1.0F;
        const auto expUpper1Vp = CtrUpperScreenViewportFor(expUpper1, 1.0F);
        Require(f1Batch.Draws[1].State.Viewport.CornerX == expUpper1Vp.CornerX &&
                    f1Batch.Draws[1].State.Viewport.CornerY == expUpper1Vp.CornerY &&
                    Near(f1Batch.Draws[1].State.Viewport.HalfWidth, expUpper1Vp.HalfWidth, 1e-3F) &&
                    Near(f1Batch.Draws[1].State.Viewport.HalfHeight, expUpper1Vp.HalfHeight, 1e-3F),
                "tight-margin ortho UpperHudRegion did not preserve (4, 236) while scaling at 1.25x");

        const auto expLower0Target = ScaleCtrHudCornerTarget(368.0F, 24.0F, 1.0F, kScaleLarge);
        CtrSingleScreenPlacement expLower0{};
        expLower0.Scale = 0.80F * kScaleLarge;
        expLower0.AnchorX = 320.0F;
        expLower0.AnchorY = 0.0F;
        expLower0.TargetX = expLower0Target.X;
        expLower0.TargetY = expLower0Target.Y;
        expLower0.WideSide = 1.0F;
        const auto expLower0Vp = CtrSingleScreenViewportFor(expLower0);
        Require(f1Batch.Draws[2].State.Viewport.CornerX == expLower0Vp.CornerX &&
                    f1Batch.Draws[2].State.Viewport.CornerY == expLower0Vp.CornerY &&
                    Near(f1Batch.Draws[2].State.Viewport.HalfWidth, expLower0Vp.HalfWidth, 1e-3F) &&
                    Near(f1Batch.Draws[2].State.Viewport.HalfHeight, expLower0Vp.HalfHeight, 1e-3F),
                "lifted LowerHudRegion inside safe margin did not scale cleanly at 1.25x");

        CtrSingleScreenPlacement expLower1{};
        expLower1.Scale = 0.60F * kScaleLarge;
        expLower1.AnchorX = 320.0F;
        expLower1.AnchorY = 230.0F;
        expLower1.TargetX = 394.0F;
        expLower1.TargetY = 236.0F;
        expLower1.WideSide = 1.0F;
        const auto expLower1Vp = CtrSingleScreenViewportFor(expLower1);
        Require(f1Batch.Draws[3].State.Viewport.CornerX == expLower1Vp.CornerX &&
                    f1Batch.Draws[3].State.Viewport.CornerY == expLower1Vp.CornerY &&
                    Near(f1Batch.Draws[3].State.Viewport.HalfWidth, expLower1Vp.HalfWidth, 1e-3F) &&
                    Near(f1Batch.Draws[3].State.Viewport.HalfHeight, expLower1Vp.HalfHeight, 1e-3F),
                "tight-margin lifted LowerHudRegion did not preserve (394, 236) while scaling at 1.25x");

        // Frame 2 (1.25x) vs Frame 3 (0.85x) with identical upper UI probe [286..308, 54..66]:
        // at 1.25x Region 0 expands to [284..364, 27.75..67.75] and yields;
        // at 0.85x Region 0 shrinks to [316..370.4, 21.75..48.95] and lifts cleanly.
        Require(hudFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                "hud scale f2 3d");
        Require(hudFilter.SubmitDrawPacket(makeUpperOrthoRect(286.0F, 54.0F, 308.0F, 66.0F)),
                "hud scale f2 probe banner");
        Require(hudFilter.SubmitDisplayTransfer(upperXfer, &deferred), "hud scale f2 upper xfer");
        Require(hudFilter.SubmitMemoryFill(colorClear, &deferred), "hud scale f2 lower clear");
        Require(hudFilter.SubmitDrawPacket(makeLowerRect(250.0F, 4.0F, 316.0F, 36.0F)), "hud scale f2 lower 0");
        Require(hudFilter.SubmitDrawPacket(makeLowerRect(268.0F, 188.0F, 316.0F, 224.0F)), "hud scale f2 lower 1");
        Require(hudFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "hud scale f2 lower xfer");
        const auto f2Batch = queue.TakePendingBatch();
        Require(f2Batch.Draws.size() == 3U,
                "NoteUpperUiBounds must detect overlap against scaled 1.25x LowerHudRegion footprint");

        hudFilter.SetHudScale(0.85F);
        Require(hudFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                "hud scale f3 3d");
        Require(hudFilter.SubmitDrawPacket(makeUpperOrthoRect(286.0F, 54.0F, 308.0F, 66.0F)),
                "hud scale f3 probe banner");
        Require(hudFilter.SubmitDisplayTransfer(upperXfer, &deferred), "hud scale f3 upper xfer");
        Require(hudFilter.SubmitMemoryFill(colorClear, &deferred), "hud scale f3 lower clear");
        Require(hudFilter.SubmitDrawPacket(makeLowerRect(250.0F, 4.0F, 316.0F, 36.0F)), "hud scale f3 lower 0");
        Require(hudFilter.SubmitDrawPacket(makeLowerRect(268.0F, 188.0F, 316.0F, 224.0F)), "hud scale f3 lower 1");
        Require(hudFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "hud scale f3 lower xfer");
        const auto f3Batch = queue.TakePendingBatch();
        Require(f3Batch.Draws.size() == 4U,
                "NoteUpperUiBounds must stop suppressing YieldToUpperUi once 0.85x footprint clears banner");
    }

    // 11. UpperHudAction::Suppress (RequiresLowerHudComposed gating and zero
    // false YieldToUpperUi overlap) and CtrWidescreenFilter::SetHideHud(bool).
    {
        CtrWidescreenFilter supFilter(queue, mem, kWide);
        auto makeUpperPerspBox = [&](float left, float top, float right, float bottom,
                                     uint16_t texW = 64U, uint16_t texH = 64U) {
            const float minX = 1.0F - bottom / 120.0F;
            const float maxX = 1.0F - top / 120.0F;
            const float minY = 1.0F - right / 200.0F;
            const float maxY = 1.0F - left / 200.0F;
            auto pkt = makePacket(minX, minY, maxX, maxY, true, 400U, true);
            pkt.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -0.001F, 1.0F};
            pkt.Registers[0x107U] = 0x1F40U;
            pkt.Registers[0x082U] = (static_cast<uint32_t>(texW) << 16U) | texH;
            return pkt;
        };

        // Upper region 0: Suppress counter at [310..396, 30..62] ONLY while lower HUD is composed.
        // Upper region 1: Relocate widget at [8..100, 8..48], HideWithHud = true.
        // Upper region 2: Relocate widget at [8..100, 180..220], HideWithHud = false.
        CtrTitleProfile::UpperHudRegion upperRegs[3]{};
        upperRegs[0].SrcLeft = 310.0F;
        upperRegs[0].SrcTop = 30.0F;
        upperRegs[0].SrcRight = 396.0F;
        upperRegs[0].SrcBottom = 62.0F;
        upperRegs[0].Action = UpperHudAction::Suppress;
        upperRegs[0].RequiresLowerHudComposed = true;
        upperRegs[0].HideWithHud = true;

        upperRegs[1].SrcLeft = 8.0F;
        upperRegs[1].SrcTop = 8.0F;
        upperRegs[1].SrcRight = 100.0F;
        upperRegs[1].SrcBottom = 48.0F;
        upperRegs[1].AnchorX = 8.0F;
        upperRegs[1].AnchorY = 8.0F;
        upperRegs[1].TargetX = 16.0F;
        upperRegs[1].TargetY = 9.0F;
        upperRegs[1].WideSide = -1.0F;
        upperRegs[1].SuppressDuringWideOverlay = false;
        upperRegs[1].HideWithHud = true;

        upperRegs[2].SrcLeft = 8.0F;
        upperRegs[2].SrcTop = 180.0F;
        upperRegs[2].SrcRight = 100.0F;
        upperRegs[2].SrcBottom = 220.0F;
        upperRegs[2].AnchorX = 8.0F;
        upperRegs[2].AnchorY = 220.0F;
        upperRegs[2].TargetX = 16.0F;
        upperRegs[2].TargetY = 231.0F;
        upperRegs[2].WideSide = -1.0F;
        upperRegs[2].SuppressDuringWideOverlay = false;
        upperRegs[2].HideWithHud = false;

        // Lower region 0 lifts to the exact same top-right slot [310..384, 34..62] with YieldToUpperUi = true.
        CtrTitleProfile::LowerHudRegion lowerReg{};
        lowerReg.SrcLeft = 250.0F;
        lowerReg.SrcTop = 0.0F;
        lowerReg.SrcRight = 320.0F;
        lowerReg.SrcBottom = 30.0F;
        lowerReg.AnchorX = 320.0F;
        lowerReg.AnchorY = 0.0F;
        lowerReg.TargetX = 384.0F;
        lowerReg.TargetY = 34.0F;
        lowerReg.Scale = 1.0F;
        lowerReg.WideSide = 1.0F;
        lowerReg.YieldToUpperUi = true;

        supFilter.SetUpperHudRegions(upperRegs, 3U);
        supFilter.SetLowerHudRegions(&lowerReg, 1U, 1U);
        supFilter.SetLowerHudComposeEnabled(true);

        // Calibrate 1 upper pass + shared lower target.
        Require(supFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "sup cal 3d");
        Require(supFilter.SubmitDisplayTransfer(upperXfer, &deferred), "sup cal upper xfer");
        Require(supFilter.SubmitMemoryFill(colorClear, &deferred), "sup cal lower clear");
        Require(supFilter.SubmitDrawPacket(makeLowerRect(260.0F, 4.0F, 316.0F, 26.0F)), "sup cal lower");
        Require(supFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "sup cal lower xfer");
        (void)queue.TakePendingBatch();

        // With LowerHudComposeEnabled == true: duplicate upper counter is dropped cleanly AND
        // does NOT trigger NoteUpperUiBounds, so lifted lower region still lifts!
        Require(supFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "sup f1 3d");
        Require(supFilter.SubmitDrawPacket(makeUpperPerspBox(320.0F, 36.0F, 390.0F, 56.0F)), "sup f1 dup counter");
        Require(supFilter.SubmitDisplayTransfer(upperXfer, &deferred), "sup f1 upper xfer");
        Require(supFilter.SubmitMemoryFill(colorClear, &deferred), "sup f1 lower clear");
        Require(supFilter.SubmitDrawPacket(makeLowerRect(260.0F, 4.0F, 316.0F, 26.0F)), "sup f1 lower lifted");
        Require(supFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "sup f1 lower xfer");
        const auto supBatch = queue.TakePendingBatch();
        Require(supFilter.Stats().SuppressedUpperHudDraws == 1U && supBatch.Draws.size() == 2U,
                "UpperHudAction::Suppress must drop duplicate upper counter without tripping YieldToUpperUi");

        // Turning LowerHudComposeEnabled off restores the native upper counter when RequiresLowerHudComposed=true.
        supFilter.SetLowerHudComposeEnabled(false);
        Require(supFilter.SubmitDrawPacket(makeUpperPerspBox(320.0F, 36.0F, 390.0F, 56.0F)), "sup f2 native counter");
        const auto nativeBatch = queue.TakePendingBatch();
        Require(nativeBatch.Draws.size() == 1U && supFilter.Stats().SuppressedUpperHudDraws == 1U,
                "RequiresLowerHudComposed=true must preserve native upper widget when lower HUD compose is off");

        // SetHideHud(true) drops HideWithHud=true regions (even when relocate is off), keeps HideWithHud=false,
        // and survives Reset().
        supFilter.SetUpperHudRelocateEnabled(false);
        supFilter.SetHideHud(true);
        Require(supFilter.HideHud(), "HideHud() must reflect SetHideHud(true)");
        Require(supFilter.SubmitDrawPacket(makeUpperPerspBox(16.0F, 12.0F, 92.0F, 40.0F)), "hide r1 dropped");
        Require(supFilter.SubmitDrawPacket(makeUpperPerspBox(16.0F, 186.0F, 92.0F, 214.0F)), "hide r2 kept");
        const auto hideBatch = queue.TakePendingBatch();
        Require(hideBatch.Draws.size() == 1U && supFilter.Stats().HiddenUpperHudDraws == 1U,
                "SetHideHud(true) must drop HideWithHud=true regions and preserve HideWithHud=false regions");
        supFilter.Reset();
        Require(supFilter.HideHud(), "Reset() must preserve HideHud()");
    }

    // 12. UpperTopDialogActive(), HudDialogReaction (HideOnTopDialog, NudgeOnTopDialog),
    // 16:9 WideSide offset in NoteUpperUiBounds, and atomic YieldGroup yielding.
    {
        CtrWidescreenFilter dlgFilter(queue, mem, kWide);
        auto makeUpperPerspBox = [&](float left, float top, float right, float bottom) {
            const float minX = 1.0F - bottom / 120.0F;
            const float maxX = 1.0F - top / 120.0F;
            const float minY = 1.0F - right / 200.0F;
            const float maxY = 1.0F - left / 200.0F;
            auto pkt = makePacket(minX, minY, maxX, maxY, true, 400U, true);
            pkt.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -0.001F, 1.0F};
            pkt.Registers[0x107U] = 0x1F40U;
            return pkt;
        };

        // Upper region 0: HideOnTopDialog. Upper region 1: NudgeOnTopDialog (+0, +160).
        CtrTitleProfile::UpperHudRegion uRegs[2]{};
        uRegs[0].SrcLeft = 8.0F;
        uRegs[0].SrcTop = 8.0F;
        uRegs[0].SrcRight = 96.0F;
        uRegs[0].SrcBottom = 44.0F;
        uRegs[0].AnchorX = 8.0F;
        uRegs[0].AnchorY = 8.0F;
        uRegs[0].TargetX = 16.0F;
        uRegs[0].TargetY = 9.0F;
        uRegs[0].WideSide = -1.0F;
        uRegs[0].SuppressDuringWideOverlay = false;
        uRegs[0].DialogReaction = HudDialogReaction::HideOnTopDialog;

        uRegs[1].SrcLeft = 8.0F;
        uRegs[1].SrcTop = 50.0F;
        uRegs[1].SrcRight = 96.0F;
        uRegs[1].SrcBottom = 86.0F;
        uRegs[1].AnchorX = 8.0F;
        uRegs[1].AnchorY = 50.0F;
        uRegs[1].TargetX = 16.0F;
        uRegs[1].TargetY = 50.0F;
        uRegs[1].WideSide = -1.0F;
        uRegs[1].SuppressDuringWideOverlay = false;
        uRegs[1].DialogReaction = HudDialogReaction::NudgeOnTopDialog;
        uRegs[1].DialogNudgeY = 150.0F;

        // Lower regions:
        //  0: right-edge widget target [350..384, 9..39], YieldGroup=1, HideOnTopDialog
        //  1: right-edge sibling target [350..384, 45..75], YieldGroup=1, HideOnTopDialog
        //  2: right-edge counter target [350..384, 85..110], YieldGroup=0, NudgeOnTopDialog (+0, +115)
        CtrTitleProfile::LowerHudRegion lRegs[3]{};
        lRegs[0].SrcLeft = 280.0F; lRegs[0].SrcTop = 10.0F; lRegs[0].SrcRight = 314.0F; lRegs[0].SrcBottom = 40.0F;
        lRegs[0].AnchorX = 314.0F; lRegs[0].AnchorY = 10.0F; lRegs[0].TargetX = 384.0F; lRegs[0].TargetY = 9.0F;
        lRegs[0].WideSide = 1.0F; lRegs[0].YieldToUpperUi = true; lRegs[0].YieldGroup = 1U;
        lRegs[0].DialogReaction = HudDialogReaction::HideOnTopDialog;

        lRegs[1].SrcLeft = 280.0F; lRegs[1].SrcTop = 60.0F; lRegs[1].SrcRight = 314.0F; lRegs[1].SrcBottom = 90.0F;
        lRegs[1].AnchorX = 314.0F; lRegs[1].AnchorY = 60.0F; lRegs[1].TargetX = 384.0F; lRegs[1].TargetY = 45.0F;
        lRegs[1].WideSide = 1.0F; lRegs[1].YieldToUpperUi = true; lRegs[1].YieldGroup = 1U;
        lRegs[1].DialogReaction = HudDialogReaction::HideOnTopDialog;

        lRegs[2].SrcLeft = 280.0F; lRegs[2].SrcTop = 120.0F; lRegs[2].SrcRight = 314.0F; lRegs[2].SrcBottom = 145.0F;
        lRegs[2].AnchorX = 314.0F; lRegs[2].AnchorY = 120.0F; lRegs[2].TargetX = 384.0F; lRegs[2].TargetY = 85.0F;
        lRegs[2].WideSide = 1.0F; lRegs[2].YieldToUpperUi = false; lRegs[2].YieldGroup = 0U;
        lRegs[2].DialogReaction = HudDialogReaction::NudgeOnTopDialog;
        lRegs[2].DialogNudgeY = 115.0F;

        dlgFilter.SetUpperHudRegions(uRegs, 2U);
        dlgFilter.SetLowerHudRegions(lRegs, 3U, 1U);
        dlgFilter.SetLowerHudComposeEnabled(true);

        // Calibrate 1 upper pass + shared lower target.
        Require(dlgFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "dlg cal 3d");
        Require(dlgFilter.SubmitDisplayTransfer(upperXfer, &deferred), "dlg cal upper xfer");
        Require(dlgFilter.SubmitMemoryFill(colorClear, &deferred), "dlg cal lower clear");
        Require(dlgFilter.SubmitDrawPacket(makeLowerRect(284.0F, 14.0F, 310.0F, 36.0F)), "dlg cal l0");
        Require(dlgFilter.SubmitDrawPacket(makeLowerRect(284.0F, 64.0F, 310.0F, 86.0F)), "dlg cal l1");
        Require(dlgFilter.SubmitDrawPacket(makeLowerRect(284.0F, 124.0F, 310.0F, 142.0F)), "dlg cal l2");
        Require(dlgFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "dlg cal lower xfer");
        (void)queue.TakePendingBatch();

        // 12a. WideSide offset check: centered stereo UI ending at x=358 does NOT hit WideSide=+1
        // region [350+13.33..384+13.33] = [363.33..397.33], so all 3 lower regions lift!
        Require(dlgFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "ws 3d");
        Require(dlgFilter.SubmitDrawPacket(makeUpperPerspBox(260.0F, 10.0F, 358.0F, 36.0F)), "ws near miss");
        Require(dlgFilter.SubmitDisplayTransfer(upperXfer, &deferred), "ws upper xfer");
        Require(dlgFilter.SubmitMemoryFill(colorClear, &deferred), "ws lower clear");
        Require(dlgFilter.SubmitDrawPacket(makeLowerRect(284.0F, 14.0F, 310.0F, 36.0F)), "ws l0");
        Require(dlgFilter.SubmitDrawPacket(makeLowerRect(284.0F, 64.0F, 310.0F, 86.0F)), "ws l1");
        Require(dlgFilter.SubmitDrawPacket(makeLowerRect(284.0F, 124.0F, 310.0F, 142.0F)), "ws l2");
        Require(dlgFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "ws lower xfer");
        const auto wsMissBatch = queue.TakePendingBatch();
        Require(wsMissBatch.Draws.size() == 5U,
                "16:9 WideSide offset must prevent centered upper UI at x<=358 from falsely colliding with right-edge lifted HUD");

        // 12b. Atomic YieldGroup: centered stereo UI reaching x=372 overlaps ONLY lRegs[0] (y 10..36),
        // yet BOTH lRegs[0] and lRegs[1] (YieldGroup=1) yield atomically while lRegs[2] (YieldGroup=0) lifts!
        Require(dlgFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "yg 3d");
        Require(dlgFilter.SubmitDrawPacket(makeUpperPerspBox(300.0F, 10.0F, 372.0F, 36.0F)), "yg hit r0");
        Require(dlgFilter.SubmitDisplayTransfer(upperXfer, &deferred), "yg upper xfer");
        Require(dlgFilter.SubmitMemoryFill(colorClear, &deferred), "yg lower clear");
        Require(dlgFilter.SubmitDrawPacket(makeLowerRect(284.0F, 14.0F, 310.0F, 36.0F)), "yg l0 dropped");
        Require(dlgFilter.SubmitDrawPacket(makeLowerRect(284.0F, 64.0F, 310.0F, 86.0F)), "yg l1 dropped via group");
        Require(dlgFilter.SubmitDrawPacket(makeLowerRect(284.0F, 124.0F, 310.0F, 142.0F)), "yg l2 kept");
        Require(dlgFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "yg lower xfer");
        const auto ygBatch = queue.TakePendingBatch();
        Require(ygBatch.Draws.size() == 3U,
                "YieldGroup must yield all sibling regions atomically while keeping unrelated regions lifted");

        // 12c. Top dialogue box [40..360, 12..96] latches UpperTopDialogActive()=true (BottomDialog=false).
        // On next frame: uRegs[0] hides, uRegs[1] nudges by +150Y; lRegs[0..1] hide, lRegs[2] nudges by +115Y!
        Require(dlgFilter.SubmitDrawPacket(makeUpperPerspBox(40.0F, 12.0F, 360.0F, 96.0F)), "top dialog box");
        Require(dlgFilter.SubmitDisplayTransfer(upperXfer, &deferred), "top dialog xfer");
        Require(dlgFilter.UpperTopDialogActive() && !dlgFilter.UpperBottomDialogActive(),
                "top dialogue box [40..360, 12..96] must latch UpperTopDialogActive without UpperBottomDialogActive");
        Require(dlgFilter.SubmitMemoryFill(colorClear, &deferred), "top dialog lower clear");
        Require(dlgFilter.SubmitDrawPacket(makeLowerRect(284.0F, 14.0F, 310.0F, 36.0F)), "top dialog l0 hidden");
        Require(dlgFilter.SubmitDrawPacket(makeLowerRect(284.0F, 64.0F, 310.0F, 86.0F)), "top dialog l1 hidden");
        Require(dlgFilter.SubmitDrawPacket(makeLowerRect(284.0F, 124.0F, 310.0F, 142.0F)), "top dialog l2 nudged");
        Require(dlgFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "top dialog lower xfer");
        const auto topDlgLowerBatch = queue.TakePendingBatch();
        // Draws: top dialog box (0) + nudged lRegs[2] (1) = 2 draws.
        Require(topDlgLowerBatch.Draws.size() == 2U,
                "HideOnTopDialog must drop lRegs[0..1] while NudgeOnTopDialog keeps lRegs[2] lifted");
        CtrSingleScreenPlacement expNudgedLower{};
        expNudgedLower.Scale = 1.0F;
        expNudgedLower.AnchorX = 314.0F;
        expNudgedLower.AnchorY = 120.0F;
        expNudgedLower.TargetX = 384.0F;
        expNudgedLower.TargetY = 200.0F;
        expNudgedLower.WideSide = 1.0F;
        const auto expNudgedLowerVp = CtrSingleScreenViewportFor(expNudgedLower);
        Require(topDlgLowerBatch.Draws[1].State.Viewport.CornerX == expNudgedLowerVp.CornerX,
                "NudgeOnTopDialog did not shift LowerHudRegion target vertically by DialogNudgeY");

        // Next upper pass while UpperTopDialogActive is latched: uRegs[0] drops, uRegs[1] relocates nudged to y=200.
        Require(dlgFilter.SubmitDrawPacket(makeUpperPerspBox(12.0F, 12.0F, 80.0F, 40.0F)), "u0 hidden on top dlg");
        Require(dlgFilter.SubmitDrawPacket(makeUpperPerspBox(12.0F, 54.0F, 80.0F, 80.0F)), "u1 nudged on top dlg");
        Require(dlgFilter.SubmitDisplayTransfer(upperXfer, &deferred), "u top dlg clear xfer");
        const auto topDlgUpperBatch = queue.TakePendingBatch();
        Require(topDlgUpperBatch.Draws.size() == 1U,
                "HideOnTopDialog must drop uRegs[0] while NudgeOnTopDialog relocates uRegs[1]");
        CtrUpperScreenPlacement expNudgedUpper{};
        expNudgedUpper.Moves = true;
        expNudgedUpper.Scale = 1.0F;
        expNudgedUpper.AnchorX = 8.0F;
        expNudgedUpper.AnchorY = 50.0F;
        expNudgedUpper.TargetX = 16.0F;
        expNudgedUpper.TargetY = 200.0F;
        expNudgedUpper.WideSide = -1.0F;
        const auto expNudgedUpperVp = CtrUpperScreenViewportFor(expNudgedUpper, kWide);
        Require(topDlgUpperBatch.Draws[0].State.Viewport.CornerX == expNudgedUpperVp.CornerX,
                "NudgeOnTopDialog did not shift UpperHudRegion target vertically by DialogNudgeY");
        Require(!dlgFilter.UpperTopDialogActive(),
                "UpperTopDialogActive must clear on frame without top dialogue");
        dlgFilter.Reset();
        (void)queue.TakePendingBatch();
    }

    // 13. LastLowerNonBackdropDraws(), LowerScreenAutoModeRule priority & hysteresis,
    // RequireNoLowerHudMatch gating, and LowerQuickTapRule hysteresis.
    {
        CtrWidescreenFilter clsFilter(queue, mem, kWide);
        CtrTitleProfile::LowerHudRegion gameplayHud{};
        gameplayHud.SrcLeft = 250.0F;
        gameplayHud.SrcTop = 0.0F;
        gameplayHud.SrcRight = 320.0F;
        gameplayHud.SrcBottom = 34.0F;
        clsFilter.SetLowerHudRegions(&gameplayHud, 1U, 1U);

        // Rule 0 (higher priority): AutoCornerCard requiring probe inside [10..110, 140..220], >= 2 draws.
        // Rule 1 (fallback): AutoModal catch-all requiring >= 3 draws, RequireNoLowerHudMatch = true.
        CtrTitleProfile::LowerScreenAutoModeRule autoRules[2]{};
        autoRules[0].Action = LowerScreenAutoAction::AutoCornerCard;
        autoRules[0].MinTexturedDraws = 2U;
        autoRules[0].RequireNoLowerHudMatch = true;
        autoRules[0].ProbeLeft = 10.0F;
        autoRules[0].ProbeTop = 140.0F;
        autoRules[0].ProbeRight = 110.0F;
        autoRules[0].ProbeBottom = 220.0F;
        autoRules[0].EnterStreak = 3U;
        autoRules[0].ExitStreak = 2U;

        autoRules[1].Action = LowerScreenAutoAction::AutoModal;
        autoRules[1].MinTexturedDraws = 3U;
        autoRules[1].RequireNoLowerHudMatch = true;
        autoRules[1].EnterStreak = 2U;
        autoRules[1].ExitStreak = 3U;
        clsFilter.SetLowerAutoModeRules(autoRules, 2U);

        // Quick-tap rule: 1..4 draws, probe inside [220..315, 190..238], EnterStreak=2, ExitStreak=2.
        CtrTitleProfile::LowerQuickTapRule qtRule{};
        qtRule.ProbeLeft = 220.0F;
        qtRule.ProbeTop = 190.0F;
        qtRule.ProbeRight = 315.0F;
        qtRule.ProbeBottom = 238.0F;
        qtRule.MinTotalDraws = 1U;
        qtRule.MaxTotalDraws = 4U;
        qtRule.RequireNoLowerHudMatch = true;
        qtRule.TriggerButtonMask = 1U;
        qtRule.TapX = 270U;
        qtRule.TapY = 216U;
        qtRule.EnterStreak = 2U;
        qtRule.ExitStreak = 2U;
        clsFilter.SetLowerQuickTapRules(&qtRule, 1U);

        // Fullscreen backdrop [0..320, 0..240] counts toward LastLowerTexturedDraws (1)
        // but NOT toward LastLowerNonBackdropDraws (0).
        Require(clsFilter.SubmitDrawPacket(makeLowerRect(0.0F, 0.0F, 320.0F, 240.0F)), "bg only");
        Require(clsFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "bg only xfer");
        Require(clsFilter.LastLowerTexturedDraws() == 1U && clsFilter.LastLowerNonBackdropDraws() == 0U &&
                    clsFilter.ActiveAutoModeIndex() == -1 && clsFilter.ActiveQuickTapIndex() == -1,
                "fullscreen backdrop draw must not count as non-backdrop draw");

        // Gameplay HUD draw present -> RequireNoLowerHudMatch blocks Rule 1 even with >= 3 draws.
        for (int f = 0; f < 4; ++f) {
            Require(clsFilter.SubmitDrawPacket(makeLowerRect(260.0F, 4.0F, 312.0F, 28.0F)), "hud draw");
            Require(clsFilter.SubmitDrawPacket(makeLowerRect(20.0F, 20.0F, 100.0F, 80.0F)), "elem 1");
            Require(clsFilter.SubmitDrawPacket(makeLowerRect(120.0F, 20.0F, 200.0F, 80.0F)), "elem 2");
            Require(clsFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "hud xfer");
        }
        Require(clsFilter.LastMatchedLowerHudMask() == 1U && clsFilter.LastLowerNonBackdropDraws() == 3U &&
                    clsFilter.ActiveAutoModeIndex() == -1,
                "RequireNoLowerHudMatch must block AutoModal while gameplay HUD matches");

        // Rule 0 priority over Rule 1: feed 3 frames with 3 draws including probe [20..90, 150..210].
        for (int f = 0; f < 3; ++f) {
            Require(clsFilter.SubmitDrawPacket(makeLowerRect(20.0F, 150.0F, 90.0F, 210.0F)), "r0 probe");
            Require(clsFilter.SubmitDrawPacket(makeLowerRect(120.0F, 20.0F, 200.0F, 80.0F)), "r0 d2");
            Require(clsFilter.SubmitDrawPacket(makeLowerRect(120.0F, 100.0F, 200.0F, 140.0F)), "r0 d3");
            Require(clsFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "r0 xfer");
            if (f < 2) {
                Require(clsFilter.ActiveAutoModeIndex() == -1,
                        "Rule 0 must not activate before EnterStreak=3");
            }
        }
        Require(clsFilter.ActiveAutoModeIndex() == 0,
                "Rule 0 must win priority over catch-all Rule 1 after EnterStreak=3");

        // Single empty blip (< ExitStreak=2) keeps Rule 0 active; 2 consecutive empty frames exit to -1.
        Require(clsFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "r0 exit 1");
        Require(clsFilter.ActiveAutoModeIndex() == 0, "Rule 0 must survive 1 miss below ExitStreak=2");
        Require(clsFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "r0 exit 2");
        Require(clsFilter.ActiveAutoModeIndex() == -1, "Rule 0 must exit after ExitStreak=2 misses");

        // Catch-all Rule 1 (no probe hit, 3 draws, 0 HUD matches) activates after EnterStreak=2.
        for (int f = 0; f < 2; ++f) {
            Require(clsFilter.SubmitDrawPacket(makeLowerRect(20.0F, 20.0F, 90.0F, 80.0F)), "r1 d1");
            Require(clsFilter.SubmitDrawPacket(makeLowerRect(120.0F, 20.0F, 190.0F, 80.0F)), "r1 d2");
            Require(clsFilter.SubmitDrawPacket(makeLowerRect(210.0F, 20.0F, 280.0F, 80.0F)), "r1 d3");
            Require(clsFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "r1 xfer");
        }
        Require(clsFilter.ActiveAutoModeIndex() == 1, "catch-all AutoModal rule must activate after EnterStreak=2");

        // Quick-tap rule activates after EnterStreak=2 when probe [240..308, 200..232] is drawn (with backdrop).
        for (int f = 0; f < 2; ++f) {
            Require(clsFilter.SubmitDrawPacket(makeLowerRect(0.0F, 0.0F, 320.0F, 240.0F)), "qt bg");
            Require(clsFilter.SubmitDrawPacket(makeLowerRect(240.0F, 200.0F, 308.0F, 232.0F)), "qt button");
            Require(clsFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "qt xfer");
        }
        Require(clsFilter.ActiveQuickTapIndex() == 0 && clsFilter.LastLowerNonBackdropDraws() == 1U,
                "LowerQuickTapRule must activate after EnterStreak=2");

        // Reset clears active auto-mode and quick-tap indices cleanly.
        clsFilter.Reset();
        Require(clsFilter.ActiveAutoModeIndex() == -1 && clsFilter.ActiveQuickTapIndex() == -1 &&
                    clsFilter.LastLowerNonBackdropDraws() == 0U && clsFilter.LastMatchedLowerHudMask() == 0U,
                "Reset() must clear classifier active indices and non-backdrop counters");
        (void)queue.TakePendingBatch();
    }

    // 14. Generic LowerScreenAutoAction::SubtitleStrip: lifts textured foreground
    // caption draws onto the upper screen centered on 16:9, rejects full-screen
    // backdrops/untextured fades/oversized quads, and tracks LowerSubtitleHasContent()
    // cleanly across spoken and blank frames between lines.
    {
        CtrWidescreenFilter subFilter(queue, mem, kWide);
        CtrTitleProfile::LowerScreenAutoModeRule subRule{};
        subRule.Action = LowerScreenAutoAction::SubtitleStrip;
        subRule.MinTexturedDraws = 1U;
        subRule.MaxTexturedDraws = 16U;
        subRule.RequireNoLowerHudMatch = true;
        subRule.EnterStreak = 2U;
        subRule.ExitStreak = 3U;
        subRule.SubtitleSpec.SrcLeft = 16.0F;
        subRule.SubtitleSpec.SrcTop = 160.0F;
        subRule.SubtitleSpec.SrcRight = 304.0F;
        subRule.SubtitleSpec.SrcBottom = 232.0F;
        subRule.SubtitleSpec.MaxDrawWidth = 280.0F;
        subRule.SubtitleSpec.MaxDrawHeight = 72.0F;
        subRule.SubtitleSpec.TargetCenterX = 200.0F;
        subRule.SubtitleSpec.TargetBottomY = 230.0F;
        subRule.SubtitleSpec.Scale = 0.85F;
        subRule.SubtitleSpec.DrawBackdropBar = true;
        subRule.SubtitleSpec.OutlinePixels = 1.5F;
        Require(subRule.Valid() && subRule.SubtitleSpec.Valid(), "SubtitleStrip rule must be valid");
        subFilter.SetLowerAutoModeRules(&subRule, 1U);

        // Calibrate 1 upper pass + shared lower target while satisfying EnterStreak=2.
        for (int f = 0; f < 2; ++f) {
            Require(subFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "sub cal 3d");
            Require(subFilter.SubmitDisplayTransfer(upperXfer, &deferred), "sub cal upper xfer");
            Require(subFilter.SubmitMemoryFill(colorClear, &deferred), "sub cal lower clear");
            Require(subFilter.SubmitDrawPacket(makeLowerRect(0.0F, 0.0F, 320.0F, 240.0F)), "sub cal bg");
            Require(subFilter.SubmitDrawPacket(makeLowerRect(48.0F, 184.0F, 272.0F, 216.0F)), "sub cal caption");
            Require(subFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "sub cal lower xfer");
        }
        (void)queue.TakePendingBatch();
        Require(subFilter.ActiveAutoModeIndex() == 0 &&
                    subFilter.LowerSubtitleStripActive() &&
                    subFilter.LowerSubtitleHasContent(),
                "SubtitleStrip rule must activate after EnterStreak=2 and report caption content");

        // Composed frame with captions: backdrop, untextured quad, and oversized panel
        // are rejected while textured foreground caption draw lifts onto the upper screen.
        auto makeUntexturedLowerRect = [&](float left, float top, float right, float bottom) {
            auto pkt = makeLowerRect(left, top, right, bottom);
            pkt.Registers[0x080U] = 0U;
            return pkt;
        };
        Require(subFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "sub f1 3d");
        Require(subFilter.SubmitDisplayTransfer(upperXfer, &deferred), "sub f1 upper xfer");
        Require(subFilter.SubmitMemoryFill(colorClear, &deferred), "sub f1 lower clear");
        Require(subFilter.SubmitDrawPacket(makeLowerRect(0.0F, 0.0F, 320.0F, 240.0F)), "sub f1 bg dropped");
        Require(subFilter.SubmitDrawPacket(makeUntexturedLowerRect(48.0F, 184.0F, 272.0F, 216.0F)),
                "sub f1 untextured dropped");
        Require(subFilter.SubmitDrawPacket(makeLowerRect(18.0F, 168.0F, 302.0F, 224.0F)),
                "sub f1 oversized (284 > 280) dropped");
        Require(subFilter.SubmitDrawPacket(makeLowerRect(48.0F, 184.0F, 272.0F, 216.0F)), "sub f1 caption lifted");
        Require(subFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "sub f1 lower xfer");
        const auto subBatch = queue.TakePendingBatch();
        Require(subBatch.Draws.size() == 2U && subFilter.Stats().LiftedSubtitleDraws == 1U &&
                    subFilter.LowerSubtitleStripActive() && subFilter.LowerSubtitleHasContent(),
                "SubtitleStrip must lift only matching textured foreground caption draws");
        CtrSingleScreenPlacement expSubPlace{};
        expSubPlace.Scale = 0.85F;
        expSubPlace.AnchorX = 160.0F;
        expSubPlace.AnchorY = 232.0F;
        expSubPlace.TargetX = 200.0F;
        expSubPlace.TargetY = 230.0F;
        expSubPlace.WideSide = 0.0F;
        const auto expSubVp = CtrSingleScreenViewportFor(expSubPlace);
        const auto& subVp = subBatch.Draws[1].State.Viewport;
        Require(subVp.CornerX == expSubVp.CornerX && subVp.CornerY == expSubVp.CornerY &&
                    Near(subVp.HalfWidth, expSubVp.HalfWidth, 1e-3F) &&
                    Near(subVp.HalfHeight, expSubVp.HalfHeight, 1e-3F) &&
                    subVp.WidePlacement == 2U && Near(subVp.WideCanvasShift, 0.0F, 1e-4F) &&
                    Near(subVp.BottomScrimAlpha, 0.0F, 1e-4F),
                "lifted subtitle draw on 3D scene must land centered without 2D-only cinema scrim");

        // 2D upper scene (e.g., story mural with no depth-tested 3D draws):
        // FIRST lifted caption draw attaches behind-text BottomScrimAlpha > 0,
        // while the SECOND caption draw on the same frame leaves BottomScrimAlpha == 0.
        Require(subFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, false, 400U, false)), "sub 2d mural");
        Require(subFilter.SubmitDisplayTransfer(upperXfer, &deferred), "sub 2d upper xfer");
        Require(subFilter.SubmitMemoryFill(colorClear, &deferred), "sub 2d lower clear");
        Require(subFilter.SubmitDrawPacket(makeLowerRect(48.0F, 184.0F, 272.0F, 200.0F)), "sub 2d line 1");
        Require(subFilter.SubmitDrawPacket(makeLowerRect(64.0F, 202.0F, 256.0F, 218.0F)), "sub 2d line 2");
        Require(subFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "sub 2d lower xfer");
        // First 2D pass updates mUpper3dSceneActive=false at lower transfer; run one
        // more 2D frame so the behind-text scrim activates cleanly on 2D scenes.
        (void)queue.TakePendingBatch();
        Require(subFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, false, 400U, false)), "sub 2d mural 2");
        Require(subFilter.SubmitDisplayTransfer(upperXfer, &deferred), "sub 2d upper xfer 2");
        Require(subFilter.SubmitMemoryFill(colorClear, &deferred), "sub 2d lower clear 2");
        Require(subFilter.SubmitDrawPacket(makeLowerRect(48.0F, 184.0F, 272.0F, 200.0F)), "sub 2d2 line 1");
        Require(subFilter.SubmitDrawPacket(makeLowerRect(64.0F, 202.0F, 256.0F, 218.0F)), "sub 2d2 line 2");
        Require(subFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "sub 2d lower xfer 2");
        const auto sub2dBatch = queue.TakePendingBatch();
        Require(sub2dBatch.Draws.size() == 3U &&
                    sub2dBatch.Draws[1].State.Viewport.BottomScrimAlpha > 0.20F &&
                    Near(sub2dBatch.Draws[1].State.Viewport.BottomScrimHeightFrac,
                         subRule.SubtitleSpec.BackdropHeightFrac, 1e-4F) &&
                    Near(sub2dBatch.Draws[2].State.Viewport.BottomScrimAlpha, 0.0F, 1e-4F),
                "2D SubtitleStrip must emit behind-text scrim strictly once on the first caption draw");
        // Every lifted caption draw carries the outline (scaled with the
        // caption); the picture under it does not.
        Require(Near(sub2dBatch.Draws[0].State.Viewport.GlyphOutline, 0.0F, 1e-6F) &&
                    Near(sub2dBatch.Draws[1].State.Viewport.GlyphOutline,
                         subRule.SubtitleSpec.OutlinePixels * subRule.SubtitleSpec.Scale, 1e-4F) &&
                    Near(sub2dBatch.Draws[2].State.Viewport.GlyphOutline,
                         subRule.SubtitleSpec.OutlinePixels * subRule.SubtitleSpec.Scale, 1e-4F),
                "lifted caption draws carry the glyph outline, other draws none");

        // Blank frame between caption lines (only full-screen backdrop drawn):
        // SubtitleStrip remains active, but LowerSubtitleHasContent() flips false!
        Require(subFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "sub blank 3d");
        Require(subFilter.SubmitDisplayTransfer(upperXfer, &deferred), "sub blank upper xfer");
        Require(subFilter.SubmitMemoryFill(colorClear, &deferred), "sub blank lower clear");
        Require(subFilter.SubmitDrawPacket(makeLowerRect(0.0F, 0.0F, 320.0F, 240.0F)), "sub blank bg dropped");
        Require(subFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "sub blank lower xfer");
        const auto blankBatch = queue.TakePendingBatch();
        Require(blankBatch.Draws.size() == 1U && subFilter.LowerSubtitleStripActive() &&
                    !subFilter.LowerSubtitleHasContent(),
                "blank frame between subtitle lines must keep SubtitleStrip active with LowerSubtitleHasContent=false");

        // Explicit SetLowerSubtitleComposeEnabled(false) must block SubtitleStrip
        // lifting even while LowerHudComposeEnabled is true during a 3D scene
        // (e.g. suppressing duplicate lower-screen "Skip" text while a native Skip
        // pill is shown).
        CtrTitleProfile::LowerHudRegion dummyHud{};
        dummyHud.SrcLeft = 250.0F; dummyHud.SrcTop = 0.0F;
        dummyHud.SrcRight = 320.0F; dummyHud.SrcBottom = 36.0F;
        dummyHud.MaxDrawWidth = 76.0F; dummyHud.MaxDrawHeight = 36.0F;
        dummyHud.AnchorX = 320.0F; dummyHud.AnchorY = 2.0F;
        dummyHud.TargetX = 384.0F; dummyHud.TargetY = 9.0F;
        dummyHud.Scale = 0.65F;
        subFilter.SetLowerHudRegions(&dummyHud, 1U, 1U);
        subFilter.SetLowerHudComposeEnabled(true);
        subFilter.SetLowerSubtitleComposeEnabled(false);
        Require(subFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "sub sup 3d");
        Require(subFilter.SubmitDisplayTransfer(upperXfer, &deferred), "sub sup upper xfer");
        Require(subFilter.SubmitMemoryFill(colorClear, &deferred), "sub sup lower clear");
        Require(subFilter.SubmitDrawPacket(makeLowerRect(92.0F, 184.0F, 228.0F, 200.0F)), "sub sup skip text");
        Require(subFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "sub sup lower xfer");
        const auto supBatch = queue.TakePendingBatch();
        Require(supBatch.Draws.size() == 1U && subFilter.LowerSubtitleStripActive(),
                "SetLowerSubtitleComposeEnabled(false) must suppress subtitle lift even when HUD compose is ready");
        subFilter.SetLowerSubtitleComposeEnabled(true);

        subFilter.Reset();
        Require(!subFilter.LowerSubtitleStripActive() && !subFilter.LowerSubtitleHasContent(),
                "Reset() must clear SubtitleStrip active and content flags");
        (void)queue.TakePendingBatch();

        // 14b. AlignBottomToContent same-pass alignment:
        //      - Frame 1 of a new caption block (rawAnchor == 0 after a blank gap)
        //        renders immediately at its exact measured bottom anchor (no 1-frame drop/jump).
        //      - Typewriter growth 1-line -> 2-line -> 3-line -> 4-line (both multi-draw
        //        per-line and single-draw growing AABB, including batched command lists)
        //        backpatches earlier draws in the SAME pass so Frame 0 of every new line
        //        aligns ALL draws to exact TargetBottomY with ZERO 1-frame overshoot!
        //      - Direct shrink 4-line -> 1-line without a blank gap also aligns on Frame 0.
        {
            CtrWidescreenFilter alignFilter(queue, mem, kWide);
            CtrTitleProfile::LowerScreenAutoModeRule alignRule = subRule;
            alignRule.SubtitleSpec.SrcTop = 60.0F;
            alignRule.SubtitleSpec.SrcBottom = 188.0F;
            alignRule.SubtitleSpec.MaxDrawHeight = 128.0F;
            alignRule.SubtitleSpec.AlignBottomToContent = true;
            alignFilter.SetLowerAutoModeRules(&alignRule, 1U);

            const auto expectedSubVp = [&](float rawAnchorY) {
                CtrSingleScreenPlacement p{};
                p.Scale = alignRule.SubtitleSpec.Scale;
                p.AnchorX = (alignRule.SubtitleSpec.SrcLeft + alignRule.SubtitleSpec.SrcRight) * 0.5F;
                p.AnchorY = rawAnchorY;
                p.TargetX = alignRule.SubtitleSpec.TargetCenterX;
                p.TargetY = alignRule.SubtitleSpec.TargetBottomY;
                return CtrSingleScreenViewportFor(p);
            };

            // Calibrate and activate SubtitleStrip over 2 frames, then run a blank frame
            // so mSubtitleLastRawBottomY resets to 0.
            for (int f = 0; f < 2; ++f) {
                Require(alignFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, false, 400U, false)), "align cal");
                Require(alignFilter.SubmitDisplayTransfer(upperXfer, &deferred), "align cal upper");
                Require(alignFilter.SubmitMemoryFill(colorClear, &deferred), "align cal clear");
                Require(alignFilter.SubmitDrawPacket(makeLowerRect(48.0F, 90.0F, 272.0F, 130.0F)), "align cal cap");
                Require(alignFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "align cal lower");
            }
            (void)queue.TakePendingBatch();
            Require(alignFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, false, 400U, false)), "align blank");
            Require(alignFilter.SubmitDisplayTransfer(upperXfer, &deferred), "align blank upper");
            Require(alignFilter.SubmitMemoryFill(colorClear, &deferred), "align blank clear");
            Require(alignFilter.SubmitDrawPacket(makeLowerRect(0.0F, 0.0F, 320.0F, 240.0F)), "align blank bg");
            Require(alignFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "align blank lower");
            (void)queue.TakePendingBatch();
            Require(alignFilter.LowerSubtitleStripActive() && !alignFilter.LowerSubtitleHasContent(),
                    "AlignBottomToContent blank gap must reset caption content");

            // Typewriter multi-draw growth across 4 frames:
            //   Frame 1 (new block, 1 line): bottom = 116
            //   Frame 2 (wrap to 2 lines):   lines [100..116], [116..132] -> final bottom = 132
            //   Frame 3 (wrap to 3 lines):   lines [100..116], [116..132], [132..148] -> final bottom = 148
            //   Frame 4 (wrap to 4 lines):   lines [100..116], [116..132], [132..148], [148..164] -> final bottom = 164
            //   Frame 5 (direct shrink to 1 line, no blank gap): line [100..116] -> final bottom = 116
            // Run with BeginCommandListBatch/EndCommandListBatch on even frames and unbatched on odd frames.
            const std::array<std::vector<std::pair<float, float>>, 5> typewriterPasses{{
                {{100.0F, 116.0F}},
                {{100.0F, 116.0F}, {116.0F, 132.0F}},
                {{100.0F, 116.0F}, {116.0F, 132.0F}, {132.0F, 148.0F}},
                {{100.0F, 116.0F}, {116.0F, 132.0F}, {132.0F, 148.0F}, {148.0F, 164.0F}},
                {{100.0F, 116.0F}},
            }};
            for (size_t passIdx = 0U; passIdx < typewriterPasses.size(); ++passIdx) {
                const auto& lines = typewriterPasses[passIdx];
                const float finalBottom = lines.back().second;
                const auto expVp = expectedSubVp(finalBottom);
                const bool batched = (passIdx & 1U) == 1U;
                Require(alignFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, false, 400U, false)),
                        "typewriter upper");
                Require(alignFilter.SubmitDisplayTransfer(upperXfer, &deferred), "typewriter upper xfer");
                Require(alignFilter.SubmitMemoryFill(colorClear, &deferred), "typewriter clear");
                if (batched) {
                    alignFilter.BeginCommandListBatch();
                }
                for (const auto& [lineTop, lineBot] : lines) {
                    Require(alignFilter.SubmitDrawPacket(makeLowerRect(48.0F, lineTop, 272.0F, lineBot)),
                            "typewriter line draw");
                }
                if (batched) {
                    alignFilter.EndCommandListBatch();
                }
                Require(alignFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "typewriter lower xfer");
                const auto batch = queue.TakePendingBatch();
                Require(batch.Draws.size() == 1U + lines.size() && alignFilter.LowerSubtitleHasContent(),
                        "typewriter pass must emit upper + every subtitle line draw on Frame 0");
                for (size_t i = 0U; i < lines.size(); ++i) {
                    const auto& vp = batch.Draws[1U + i].State.Viewport;
                    Require(vp.CornerX == expVp.CornerX && vp.CornerY == expVp.CornerY &&
                                vp.NoPlacementGlide,
                            "every subtitle draw on Frame 0 of typewriter wrap/shrink must align to exact same-pass TargetBottomY with NoPlacementGlide");
                }
                Require(std::fabs(alignFilter.LowerSubtitleBottomY() - alignRule.SubtitleSpec.TargetBottomY) < 0.05F,
                        "published LowerSubtitleBottomY must equal TargetBottomY with zero 1-frame overshoot");
            }

            // Atomic 60 Hz in-between repositioning for AlignBottomToContent:
            // When line 1 stays identical while line 2 wraps in (shifting CornerX),
            // ViewportPlacementGlides must NOT half-step line 1 at alpha=0.5 while
            // newly wrapped line 2 snaps to 1.0 (which caused a 1-frame overlap).
            {
                auto buildVisualFrame = [](uint64_t seq, const Sm3dlPicaSubmissionBatch& batch) {
                    Sm3dlPicaVisualFrame vf;
                    vf.Sequence = seq;
                    for (const auto& sub : batch.Draws) {
                        Sm3dlPicaVulkanDrawPlan plan;
                        std::string planErr;
                        Require(BuildSm3dlPicaVulkanDrawPlan(sub, plan, &planErr),
                                "AlignBottomToContent visual plan build failed: " + planErr);
                        vf.Draws.push_back(std::move(plan));
                    }
                    return vf;
                };
                // Frame A: 1 line [100..116]
                Require(alignFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, false, 400U, false)),
                        "atomic sub fA upper");
                Require(alignFilter.SubmitDisplayTransfer(upperXfer, &deferred), "atomic sub fA upper xfer");
                Require(alignFilter.SubmitMemoryFill(colorClear, &deferred), "atomic sub fA clear");
                Require(alignFilter.SubmitDrawPacket(makeLowerRect(48.0F, 100.0F, 272.0F, 116.0F)),
                        "atomic sub fA line1");
                Require(alignFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "atomic sub fA lower xfer");
                const auto batchA = queue.TakePendingBatch();
                // Frame B: same line 1 [100..116] + newly wrapped line 2 [116..132]
                Require(alignFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, false, 400U, false)),
                        "atomic sub fB upper");
                Require(alignFilter.SubmitDisplayTransfer(upperXfer, &deferred), "atomic sub fB upper xfer");
                Require(alignFilter.SubmitMemoryFill(colorClear, &deferred), "atomic sub fB clear");
                Require(alignFilter.SubmitDrawPacket(makeLowerRect(48.0F, 100.0F, 272.0F, 116.0F)),
                        "atomic sub fB line1");
                Require(alignFilter.SubmitDrawPacket(makeLowerRect(48.0F, 116.0F, 272.0F, 132.0F)),
                        "atomic sub fB line2");
                Require(alignFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "atomic sub fB lower xfer");
                const auto batchB = queue.TakePendingBatch();
                Require(batchA.Draws.size() == 2U && batchB.Draws.size() == 3U,
                        "atomic sub frames must contain upper + 1 line then upper + 2 lines");
                const int16_t cornerA = batchA.Draws[1].State.Viewport.CornerX;
                const int16_t cornerB = batchB.Draws[1].State.Viewport.CornerX;
                Require(cornerA != cornerB && batchB.Draws[2].State.Viewport.CornerX == cornerB,
                        "AlignBottomToContent line wrap must shift CornerX identically across both lines");
                const Sm3dlPicaVisualFrame vfA = buildVisualFrame(100U, batchA);
                const Sm3dlPicaVisualFrame vfB = buildVisualFrame(101U, batchB);
                Sm3dlPicaVisualTransitionStats interpStats{};
                Sm3dlPicaVisualFrameViewSample sample{};
                Require(AnalyzeAndSampleSm3dlPicaVisualFrameView(vfA, vfB, 0.5F, interpStats, sample) &&
                            sample.Draws.size() == 3U,
                        "AnalyzeAndSampleSm3dlPicaVisualFrameView failed on AlignBottomToContent transition");
                const auto sampledCornerX = [&](size_t idx) {
                    return sample.Draws[idx].Viewport.has_value()
                               ? sample.Draws[idx].Viewport->CornerX
                               : sample.Draws[idx].BasePlan->State.Viewport.CornerX;
                };
                Require(sampledCornerX(1U) == cornerB && sampledCornerX(2U) == cornerB,
                        "AlignBottomToContent line 1 and line 2 must reposition atomically at alpha=0.5 with zero 1-frame split");
            }

            // Single-draw growing AABB (100..116 -> 100..136): Frame 0 must also align immediately to 136.
            Require(alignFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, false, 400U, false)),
                    "single-draw grow upper");
            Require(alignFilter.SubmitDisplayTransfer(upperXfer, &deferred), "single-draw grow upper xfer");
            Require(alignFilter.SubmitMemoryFill(colorClear, &deferred), "single-draw grow clear");
            Require(alignFilter.SubmitDrawPacket(makeLowerRect(48.0F, 100.0F, 272.0F, 136.0F)),
                    "single-draw grow cap");
            Require(alignFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "single-draw grow lower xfer");
            const auto singleGrowBatch = queue.TakePendingBatch();
            const auto expSingleVp = expectedSubVp(136.0F);
            Require(singleGrowBatch.Draws.size() == 2U &&
                        singleGrowBatch.Draws[1].State.Viewport.CornerX == expSingleVp.CornerX &&
                        singleGrowBatch.Draws[1].State.Viewport.CornerY == expSingleVp.CornerY,
                    "single-draw subtitle wrap growth must align immediately to same-pass bottom anchor on Frame 0");
        }

        // 14a. BackdropSkipWhenUpperOverlay with Backdrop2dOnly=false (3D-layered
        // story scenes emit cinema scrim while title screens with an upper 2D
        // overlay/logo stay scrim-free) + AutoModal preemption guard (SubtitleStrip
        // cannot steal focus from an active AutoModal during brief transition dips).
        {
            CtrWidescreenFilter scrimFilter(queue, mem, kWide);
            std::array<CtrTitleProfile::LowerScreenAutoModeRule, 2> rules{};
            rules[0] = subRule;
            rules[0].MinTexturedDraws = 2U;
            rules[0].MaxTexturedDraws = 8U;
            rules[0].SubtitleSpec.Backdrop2dOnly = false;
            rules[0].SubtitleSpec.BackdropSkipWhenUpperOverlay = true;
            rules[0].EnterStreak = 2U;
            rules[0].ExitStreak = 4U;

            rules[1].Action = LowerScreenAutoAction::AutoModal;
            rules[1].MinTexturedDraws = 9U;
            rules[1].RequireNoLowerHudMatch = true;
            rules[1].EnterStreak = 2U;
            rules[1].ExitStreak = 12U;
            scrimFilter.SetLowerAutoModeRules(rules.data(), rules.size());

            auto makeUpperDepthlessOverlay = [&](float left, float top, float right, float bottom) {
                const float x0 = 1.0F - (bottom / 120.0F);
                const float x1 = 1.0F - (top / 120.0F);
                const float y0 = 1.0F - (right / 200.0F);
                const float y1 = 1.0F - (left / 200.0F);
                auto pkt = makePacket(x0, y0, x1, y1, false, 400U, true);
                pkt.Registers[0x107U] = 0x0F00U;
                return pkt;
            };

            // 1) 3D scene with NO upper overlay -> SubtitleStrip activates & emits behind-text scrim.
            for (int f = 0; f < 3; ++f) {
                Require(scrimFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                        "scrim 3d story");
                Require(scrimFilter.SubmitDisplayTransfer(upperXfer, &deferred), "scrim story upper");
                Require(scrimFilter.SubmitMemoryFill(colorClear, &deferred), "scrim story clear");
                Require(scrimFilter.SubmitDrawPacket(makeLowerRect(0.0F, 0.0F, 320.0F, 240.0F)), "scrim story bg");
                Require(scrimFilter.SubmitDrawPacket(makeLowerRect(48.0F, 184.0F, 272.0F, 216.0F)), "scrim story cap");
                Require(scrimFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "scrim story lower");
            }
            const auto storyBatch = queue.TakePendingBatch();
            Require(scrimFilter.ActiveAutoModeIndex() == 0 &&
                        storyBatch.Draws.size() >= 2U &&
                        storyBatch.Draws.back().State.Viewport.BottomScrimAlpha > 0.20F,
                    "BackdropSkipWhenUpperOverlay must emit cinema scrim on 3D scenes with no upper overlay");

            // 2) 3D scene WITH upper title/dialogue overlay -> same caption stays scrim-free.
            for (int f = 0; f < 2; ++f) {
                Require(scrimFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                        "scrim title 3d");
                Require(scrimFilter.SubmitDrawPacket(makeUpperDepthlessOverlay(60.0F, 30.0F, 340.0F, 150.0F)),
                        "scrim title logo");
                Require(scrimFilter.SubmitDisplayTransfer(upperXfer, &deferred), "scrim title upper");
                Require(scrimFilter.SubmitMemoryFill(colorClear, &deferred), "scrim title clear");
                Require(scrimFilter.SubmitDrawPacket(makeLowerRect(0.0F, 0.0F, 320.0F, 240.0F)), "scrim title bg");
                Require(scrimFilter.SubmitDrawPacket(makeLowerRect(120.0F, 184.0F, 200.0F, 210.0F)), "scrim title cap");
                Require(scrimFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "scrim title lower");
            }
            const auto titleBatch = queue.TakePendingBatch();
            Require(titleBatch.Draws.size() >= 3U &&
                        Near(titleBatch.Draws.back().State.Viewport.BottomScrimAlpha, 0.0F, 1e-4F),
                    "BackdropSkipWhenUpperOverlay must suppress cinema scrim when an upper overlay is active");

            // 3) Enter AutoModal (rule 1, >=9 draws), then dip for 6 frames into
            //    SubtitleStrip range (3 draws): AutoModal must stay active (ExitStreak=12)
            //    and SubtitleStrip (EnterStreak=2) must NOT preempt it.
            for (int f = 0; f < 2; ++f) {
                Require(scrimFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                        "modal enter upper");
                Require(scrimFilter.SubmitDisplayTransfer(upperXfer, &deferred), "modal enter upper xfer");
                Require(scrimFilter.SubmitMemoryFill(colorClear, &deferred), "modal enter clear");
                for (int d = 0; d < 10; ++d) {
                    Require(scrimFilter.SubmitDrawPacket(makeLowerRect(20.0F, 20.0F, 120.0F, 60.0F)), "modal draw");
                }
                Require(scrimFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "modal enter lower xfer");
            }
            (void)queue.TakePendingBatch();
            Require(scrimFilter.ActiveAutoModeIndex() == 1, "AutoModal must activate with >=9 lower draws");
            for (int f = 0; f < 6; ++f) {
                Require(scrimFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                        "modal dip upper");
                Require(scrimFilter.SubmitDisplayTransfer(upperXfer, &deferred), "modal dip upper xfer");
                Require(scrimFilter.SubmitMemoryFill(colorClear, &deferred), "modal dip clear");
                Require(scrimFilter.SubmitDrawPacket(makeLowerRect(0.0F, 0.0F, 320.0F, 240.0F)), "modal dip bg");
                Require(scrimFilter.SubmitDrawPacket(makeLowerRect(48.0F, 184.0F, 272.0F, 216.0F)), "modal dip sub");
                Require(scrimFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "modal dip lower xfer");
            }
            (void)queue.TakePendingBatch();
            Require(scrimFilter.ActiveAutoModeIndex() == 1,
                    "SubtitleStrip must not preempt active AutoModal during brief transition draw dips");

            // 4) A caption rule that holds off the modal: a lower screen that
            //    fits the modal for fewer frames than the caption rule's
            //    ExitStreak does not open it; one that stays does.
            CtrWidescreenFilter holdFilter(queue, mem, kWide);
            rules[0].HoldsOffAutoModal = true;
            holdFilter.SetLowerAutoModeRules(rules.data(), rules.size());
            const auto holdFrame = [&](int lowerDraws) {
                Require(holdFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                        "hold upper");
                Require(holdFilter.SubmitDisplayTransfer(upperXfer, &deferred), "hold upper xfer");
                Require(holdFilter.SubmitMemoryFill(colorClear, &deferred), "hold clear");
                if (lowerDraws <= 2) {
                    Require(holdFilter.SubmitDrawPacket(makeLowerRect(0.0F, 0.0F, 320.0F, 240.0F)), "hold bg");
                    Require(holdFilter.SubmitDrawPacket(makeLowerRect(48.0F, 184.0F, 272.0F, 216.0F)), "hold cap");
                } else {
                    for (int d = 0; d < lowerDraws; ++d) {
                        Require(holdFilter.SubmitDrawPacket(makeLowerRect(20.0F, 20.0F, 120.0F, 60.0F)), "hold draw");
                    }
                }
                Require(holdFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "hold lower xfer");
                (void)queue.TakePendingBatch();
            };
            for (int f = 0; f < 3; ++f) {
                holdFrame(2);
            }
            Require(holdFilter.ActiveAutoModeIndex() == 0, "the caption rule is active");
            for (int f = 0; f < 3; ++f) {
                holdFrame(10);
            }
            Require(holdFilter.ActiveAutoModeIndex() == 0,
                    "a caption rule that holds off the modal keeps it out for a few frames");
            holdFrame(2);
            Require(holdFilter.ActiveAutoModeIndex() == 0, "and carries on with the next caption");
            for (int f = 0; f < 6; ++f) {
                holdFrame(10);
            }
            Require(holdFilter.ActiveAutoModeIndex() == 1,
                    "the modal opens once the caption rule has run out");
        }

        // 14b. Generic UpperModalPanelTransform: relocates upper-screen detail
        // card cleanly to the right side ONLY while a matching modal tab is active,
        // publishes UpperModalPanelActive(), and does not touch draws when closed.
        CtrTitleProfile::UpperModalPanelTransform panelTx{};
        panelTx.Enabled = true;
        panelTx.ActiveTabMask = (1U << 1U) | (1U << 2U);
        panelTx.SrcLeft = 28.0F;
        panelTx.SrcTop = 0.0F;
        panelTx.SrcRight = 382.0F;
        panelTx.SrcBottom = 186.0F;
        panelTx.MinProbeWidth = 180.0F;
        panelTx.MinProbeHeight = 70.0F;
        panelTx.AnchorX = 375.6F;
        panelTx.AnchorY = 90.55F;
        panelTx.TargetX = 388.0F;
        panelTx.TargetY = 120.0F;
        panelTx.Scale = 0.57F;
        panelTx.WideSide = 1.0F;
        panelTx.CutoutX = 0.513F;
        panelTx.CutoutY = 0.285F;
        panelTx.CutoutWidth = 0.462F;
        panelTx.CutoutHeight = 0.430F;
        panelTx.SuppressLeft = -16.0F;
        panelTx.SuppressTop = 196.0F;
        panelTx.SuppressRight = 416.0F;
        panelTx.SuppressBottom = 292.0F;
        panelTx.SuppressExitGracePasses = 2U;
        Require(panelTx.Valid() && panelTx.HasCutout() && panelTx.HasSuppressRect(),
                "UpperModalPanelTransform must be valid with suppress rect");
        subFilter.SetUpperModalPanelTransform(panelTx);
        subFilter.SetActiveModalTab(2U);
        auto makeUpperRect = [&](float left, float top, float right, float bottom) {
            const float x0 = 1.0F - (bottom / 120.0F);
            const float x1 = 1.0F - (top / 120.0F);
            const float y0 = 1.0F - (right / 200.0F);
            const float y1 = 1.0F - (left / 200.0F);
            auto pkt = makePacket(x0, y0, x1, y1, false, 400U, true);
            pkt.Registers[0x107U] = 0x0F00U; // depthless color overlay (RGBA write, depth test off)
            return pkt;
        };
        Require(subFilter.SubmitDrawPacket(makeUpperRect(34.3F, 2.2F, 375.6F, 179.9F)), "panel frame");
        Require(subFilter.SubmitDrawPacket(makeUpperRect(74.7F, 74.6F, 333.2F, 154.4F)), "panel body text");
        // Dual-screen bottom footer instruction banner inside SuppressRect must be dropped while modal is open.
        Require(subFilter.SubmitDrawPacket(makeUpperRect(0.0F, 208.0F, 400.0F, 240.0F)), "panel footer drop");
        Require(subFilter.SubmitDisplayTransfer(upperXfer, &deferred), "panel upper xfer");
        Require(subFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "panel lower xfer");
        const auto panelBatch = queue.TakePendingBatch();
        Require(subFilter.UpperModalPanelActive() && panelBatch.Draws.size() == 2U &&
                    panelBatch.Draws[0].State.Viewport.WidePlacement == 2U &&
                    Near(panelBatch.Draws[0].State.Viewport.WideCanvasShift, -1.0F, 1e-4F) &&
                    panelBatch.Draws[1].State.Viewport.CornerX == panelBatch.Draws[0].State.Viewport.CornerX &&
                    panelBatch.Draws[1].State.Viewport.CornerY == panelBatch.Draws[0].State.Viewport.CornerY,
                "UpperModalPanelTransform must move card frame and body text together and drop footer banner");
        subFilter.SetActiveModalTab(0xFFU);
        Require(!subFilter.UpperModalPanelActive(),
                "UpperModalPanelActive must clear immediately when modal tab closes");
        // Pass 1 & 2 after close: footer banner slide-out stays suppressed during exit grace window,
        // while non-footer card draws pass through normally.
        Require(subFilter.SubmitDrawPacket(makeUpperRect(34.3F, 2.2F, 375.6F, 179.9F)), "panel closed 1");
        Require(subFilter.SubmitDrawPacket(makeUpperRect(0.0F, 224.0F, 400.0F, 256.0F)), "footer slide-out 1");
        Require(subFilter.SubmitDisplayTransfer(upperXfer, &deferred), "panel closed xfer 1");
        Require(subFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "panel closed lower xfer 1");
        const auto graceBatch1 = queue.TakePendingBatch();
        Require(graceBatch1.Draws.size() == 1U, "footer slide-out must stay suppressed during grace pass 1");
        Require(subFilter.SubmitDrawPacket(makeUpperRect(0.0F, 232.0F, 400.0F, 264.0F)), "footer slide-out 2");
        Require(subFilter.SubmitDisplayTransfer(upperXfer, &deferred), "panel closed xfer 2");
        Require(subFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "panel closed lower xfer 2");
        const auto graceBatch2 = queue.TakePendingBatch();
        Require(graceBatch2.Draws.size() == 0U, "footer slide-out must stay suppressed during grace pass 2");
        // Pass 3 after close: grace expired, normal bottom-edge draws pass through again.
        Require(subFilter.SubmitDrawPacket(makeUpperRect(0.0F, 208.0F, 400.0F, 240.0F)), "post-grace bottom draw");
        Require(subFilter.SubmitDisplayTransfer(upperXfer, &deferred), "panel closed xfer 3");
        Require(subFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "panel closed lower xfer 3");
        const auto postGraceBatch = queue.TakePendingBatch();
        Require(postGraceBatch.Draws.size() == 1U, "bottom draws must pass through once exit grace expires");
        Require(!subFilter.UpperModalPanelActive(),
                "UpperModalPanelActive must remain false once modal tab closes");
    }

    // 15. Generic UpperDialogTransform + Frame-1 HideOnBottomDialog/HideOnAnyDialog guard:
    // uniformly scales both dialogue backdrop and subsequent glyph draws on frame 1
    // (centered on 16:9), ignores depth-tested 3D and full-screen fades, and ensures
    // UpperHudRegion respects HideOnBottomDialog/HideOnAnyDialog on frame 1 without
    // stealing line-3 dialogue glyphs.
    {
        CtrTitleProfile defaultProfile{};
        Require(!defaultProfile.DialogTransform.Valid() && !defaultProfile.OverlayHideTouchCursorHint,
                "UpperDialogTransform and OverlayHideTouchCursorHint must default to off");

        CtrWidescreenFilter dlgTxFilter(queue, mem, kWide);
        auto makeUpperPerspDepthless = [&](float left, float top, float right, float bottom) {
            const float minX = 1.0F - bottom / 120.0F;
            const float maxX = 1.0F - top / 120.0F;
            const float minY = 1.0F - right / 200.0F;
            const float maxY = 1.0F - left / 200.0F;
            auto pkt = makePacket(minX, minY, maxX, maxY, true, 400U, true);
            pkt.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -0.001F, 1.0F};
            pkt.Registers[0x107U] = 0x1F40U; // depth test off, color write on
            return pkt;
        };
        auto makeUpperOrthoDepthless = [&](float left, float top, float right, float bottom) {
            const float minX = 1.0F - bottom / 120.0F;
            const float maxX = 1.0F - top / 120.0F;
            const float minY = 1.0F - right / 200.0F;
            const float maxY = 1.0F - left / 200.0F;
            auto pkt = makePacket(minX, minY, maxX, maxY, false, 400U, true);
            pkt.Registers[0x107U] = 0x1F40U;
            return pkt;
        };

        CtrTitleProfile::UpperDialogTransform tx{};
        tx.Enabled = true;
        tx.SrcLeft = 0.0F;
        tx.SrcTop = 140.0F;
        tx.SrcRight = 400.0F;
        tx.SrcBottom = 240.0F;
        tx.AnchorX = 200.0F;
        tx.AnchorY = 234.0F;
        tx.TargetX = 200.0F;
        tx.TargetY = 232.0F;
        tx.Scale = 0.78F;
        tx.ApplyToTopDialog = true;
        tx.TopSrcTop = 0.0F;
        tx.TopSrcBottom = 100.0F;
        tx.TopAnchorY = 8.0F;
        tx.TopTargetY = 10.0F;
        Require(tx.Valid(), "configured UpperDialogTransform must be valid");
        dlgTxFilter.SetUpperDialogTransform(tx);

        // Region 0: bottom-left HUD overlapping line-3 dialogue glyphs (default SuppressDuringWideOverlay=true,
        // HideOnBottomDialog). Region 1: top-left HUD (SuppressDuringWideOverlay=false, HideOnBottomDialog).
        // Region 2: top-right HUD (SuppressDuringWideOverlay=false, HideOnAnyDialog).
        CtrTitleProfile::UpperHudRegion hudRegs[3]{};
        hudRegs[0].SrcLeft = 0.0F; hudRegs[0].SrcTop = 188.0F; hudRegs[0].SrcRight = 130.0F; hudRegs[0].SrcBottom = 238.0F;
        hudRegs[0].AnchorX = 8.0F; hudRegs[0].AnchorY = 234.0F; hudRegs[0].TargetX = 16.0F; hudRegs[0].TargetY = 231.0F;
        hudRegs[0].WideSide = -1.0F; hudRegs[0].SuppressDuringWideOverlay = true;
        hudRegs[0].DialogReaction = HudDialogReaction::HideOnBottomDialog;

        hudRegs[1].SrcLeft = 8.0F; hudRegs[1].SrcTop = 8.0F; hudRegs[1].SrcRight = 96.0F; hudRegs[1].SrcBottom = 44.0F;
        hudRegs[1].AnchorX = 8.0F; hudRegs[1].AnchorY = 8.0F; hudRegs[1].TargetX = 16.0F; hudRegs[1].TargetY = 9.0F;
        hudRegs[1].WideSide = -1.0F; hudRegs[1].SuppressDuringWideOverlay = false;
        hudRegs[1].DialogReaction = HudDialogReaction::HideOnBottomDialog;

        hudRegs[2].SrcLeft = 304.0F; hudRegs[2].SrcTop = 8.0F; hudRegs[2].SrcRight = 392.0F; hudRegs[2].SrcBottom = 44.0F;
        hudRegs[2].AnchorX = 392.0F; hudRegs[2].AnchorY = 8.0F; hudRegs[2].TargetX = 384.0F; hudRegs[2].TargetY = 9.0F;
        hudRegs[2].WideSide = 1.0F; hudRegs[2].SuppressDuringWideOverlay = false;
        hudRegs[2].DialogReaction = HudDialogReaction::HideOnAnyDialog;
        dlgTxFilter.SetUpperHudRegions(hudRegs, 3U);

        // Frame 1 (UpperBottomDialogActive starts false!):
        //  0: depth-tested 3D draw inside bottom region (must NOT transform)
        //  1: full-screen depthless fade (must stretch, NOT transform)
        //  2: bottom dialogue box backdrop [30..370, 150..232] (transformed on Frame 1!)
        //  3: line-3 dialogue glyph [42..66, 206..226] overlapping hudRegs[0] (NOT stolen, transformed on Frame 1!)
        //  4: top-left HUD [12..88, 12..40] matching hudRegs[1] (dropped on Frame 1 via HideOnBottomDialog!)
        //  5: top-right HUD [312..388, 12..40] matching hudRegs[2] (dropped on Frame 1 via HideOnAnyDialog!)
        auto scene3d = makePacket(-0.9F, -0.8F, -0.2F, 0.8F, true, 400U, true);
        scene3d.Registers[0x107U] = 0x1F41U; // depth test ON
        Require(dlgTxFilter.SubmitDrawPacket(scene3d), "tx f1 3d");
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(0.0F, 0.0F, 400.0F, 240.0F)), "tx f1 fade");
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(30.0F, 150.0F, 370.0F, 232.0F)), "tx f1 backdrop");
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(42.0F, 206.0F, 66.0F, 226.0F)), "tx f1 line3 glyph");
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(12.0F, 12.0F, 88.0F, 40.0F)), "tx f1 hud1 drop");
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(312.0F, 12.0F, 388.0F, 40.0F)), "tx f1 hud2 drop");
        Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "tx f1 xfer");
        Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "tx f1 lower xfer");

        const auto txF1 = queue.TakePendingBatch();
        Require(dlgTxFilter.UpperBottomDialogActive() &&
                    txF1.Draws.size() == 4U &&
                    dlgTxFilter.Stats().TransformedUpperDialogDraws == 2U &&
                    dlgTxFilter.Stats().RelocatedUpperHudDraws == 0U &&
                    dlgTxFilter.Stats().SuppressedUpperHudDraws == 2U,
                "Frame 1 bottom dialogue must transform backdrop + line-3 glyph and drop HideOnBottomDialog/HideOnAnyDialog HUD");

        CtrUpperScreenPlacement expPerspPlace{};
        expPerspPlace.Moves = true;
        expPerspPlace.Scale = 0.78F;
        expPerspPlace.AnchorX = 200.0F;
        expPerspPlace.AnchorY = 234.0F;
        expPerspPlace.TargetX = 200.0F;
        expPerspPlace.TargetY = 232.0F;
        expPerspPlace.WideSide = 0.0F;
        const auto expPerspVp = CtrUpperScreenViewportFor(expPerspPlace, kWide);
        for (size_t idx : {size_t{2}, size_t{3}}) {
            const auto& vp = txF1.Draws[idx].State.Viewport;
            Require(vp.CornerX == expPerspVp.CornerX && vp.CornerY == expPerspVp.CornerY &&
                        Near(vp.HalfWidth, expPerspVp.HalfWidth, 1e-3F) &&
                        Near(vp.HalfHeight, expPerspVp.HalfHeight, 1e-3F) &&
                        vp.WidePlacement == 1U && Near(vp.WideCanvasShift, 0.0F, 1e-4F),
                    "dialogue backdrop and line-3 glyph did not receive identical UpperDialogTransform viewport");
        }

        // Frame 2: bottom-left HUD drawn BEFORE ortho dialogue backdrop is dropped by
        // HideOnBottomDialog (via latched UpperBottomDialogActive), while ortho backdrop
        // + ortho line-3 glyph transform uniformly with WidePlacement=2, Shift=0.
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperOrthoDepthless(12.0F, 198.0F, 88.0F, 230.0F)), "tx f2 hud0 drop");
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperOrthoDepthless(30.0F, 150.0F, 370.0F, 232.0F)), "tx f2 ortho bg");
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperOrthoDepthless(42.0F, 206.0F, 66.0F, 226.0F)), "tx f2 ortho glyph");
        Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "tx f2 xfer");
        Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "tx f2 lower xfer");
        const auto txF2 = queue.TakePendingBatch();
        Require(txF2.Draws.size() == 2U && dlgTxFilter.Stats().TransformedUpperDialogDraws == 4U &&
                    dlgTxFilter.Stats().RelocatedUpperHudDraws == 0U,
                "Frame 2 must hide pre-dialog bottom HUD and uniformly transform ortho dialogue backdrop + glyph");
        const auto expOrthoVp = CtrUpperScreenViewportFor(expPerspPlace, 1.0F);
        for (size_t idx : {size_t{0}, size_t{1}}) {
            const auto& vp = txF2.Draws[idx].State.Viewport;
            Require(vp.CornerX == expOrthoVp.CornerX && vp.CornerY == expOrthoVp.CornerY &&
                        Near(vp.HalfWidth, expOrthoVp.HalfWidth, 1e-3F) &&
                        Near(vp.HalfHeight, expOrthoVp.HalfHeight, 1e-3F) &&
                        vp.WidePlacement == 2U && Near(vp.WideCanvasShift, 0.0F, 1e-4F),
                    "ortho dialogue backdrop and glyph did not receive identical centered UpperDialogTransform");
        }

        // Clear bottom dialog, then verify symmetric ApplyToTopDialog transform.
        Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "tx clear bottom xfer");
        Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "tx clear bottom lower xfer");
        Require(!dlgTxFilter.UpperBottomDialogActive(), "bottom dialog must clear");
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(30.0F, 12.0F, 370.0F, 92.0F)), "tx top bg");
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(140.0F, 28.0F, 170.0F, 44.0F)), "tx top glyph");
        Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "tx top xfer");
        Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "tx top lower xfer");
        const auto txTop = queue.TakePendingBatch();
        CtrUpperScreenPlacement expTopPlace = expPerspPlace;
        expTopPlace.AnchorY = 8.0F;
        expTopPlace.TargetY = 10.0F;
        const auto expTopVp = CtrUpperScreenViewportFor(expTopPlace, kWide);
        Require(dlgTxFilter.UpperTopDialogActive() && txTop.Draws.size() == 2U &&
                    txTop.Draws[0].State.Viewport.CornerX == expTopVp.CornerX &&
                    txTop.Draws[1].State.Viewport.CornerX == expTopVp.CornerX,
                "ApplyToTopDialog must uniformly transform top dialogue backdrop and glyph");
        (void)queue.TakePendingBatch();

        // Centered confirmation modal over a full-screen alpha-blended dim scrim
        // (and spanning the middle gap y=42..165) must NOT be sheared into top/
        // middle/bottom bands by UpperDialogTransform.
        const uint64_t txCountBeforeModal = dlgTxFilter.Stats().TransformedUpperDialogDraws;
        Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "tx clear top xfer");
        Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "tx clear top lower xfer");
        (void)queue.TakePendingBatch();
        // A blended full-screen quad through a stereo (perspective)
        // projection, as layout fades and dims are drawn. A packet's
        // vertices are written when it is made: make it right before use.
        const auto makeDimScrim = [&]() {
            auto pkt = makePacket(-1.0F, -1.0F, 1.0F, 1.0F, true, 400U, true);
            pkt.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -0.001F, 1.0F};
            pkt.Registers[0x107U] = 0x1F40U;
            pkt.Registers[0x100U] = 0x100U; // blend enabled
            pkt.Registers[0x101U] = 0x00500000U; // non-zero dst RGB blend factor
            return pkt;
        };
        Require(dlgTxFilter.SubmitDrawPacket(makeDimScrim()), "modal dim scrim");
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(60.0F, 42.0F, 340.0F, 56.0F)), "modal top border");
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(50.0F, 56.0F, 350.0F, 148.0F)), "modal body");
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(60.0F, 148.0F, 340.0F, 162.0F)), "modal bottom border");
        Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "modal upper xfer");
        Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "modal lower xfer");
        Require(dlgTxFilter.Stats().TransformedUpperDialogDraws == txCountBeforeModal,
                "centered confirmation modal over dim scrim must not be sliced by UpperDialogTransform");
        (void)queue.TakePendingBatch();

        // A dialogue box as wide as the screen along its bottom is a dialogue
        // also over a blended full-screen quad: it and its text transform.
        Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "band clear xfer");
        Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "band clear lower xfer");
        (void)queue.TakePendingBatch();
        const uint64_t txCountBeforeBand = dlgTxFilter.Stats().TransformedUpperDialogDraws;
        for (int frame = 0; frame < 2; ++frame) {
            Require(dlgTxFilter.SubmitDrawPacket(makeDimScrim()), "band dim quad");
            Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(4.0F, 162.0F, 396.0F, 236.0F)), "band box");
            Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(40.0F, 170.0F, 360.0F, 230.0F)), "band inner");
            Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(42.0F, 206.0F, 66.0F, 226.0F)), "band glyph");
            Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "band upper xfer");
            Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "band lower xfer");
            (void)queue.TakePendingBatch();
        }
        Require(dlgTxFilter.Stats().TransformedUpperDialogDraws == txCountBeforeBand + 6U &&
                    !dlgTxFilter.UpperCenterModalActive(),
                "a screen-wide dialogue box over a blended full-screen quad must still transform");

        // Opening and closing fade animations narrow the band dialogue box
        // below full screen width; it must keep transforming without tripping
        // UpperCenterModalActive (which would hide composed lower HUD).
        const uint64_t txCountBeforeAnim = dlgTxFilter.Stats().TransformedUpperDialogDraws;
        for (const float halfSpan : {176.0F, 145.0F}) {
            Require(dlgTxFilter.SubmitDrawPacket(makeDimScrim()), "anim dim quad");
            Require(dlgTxFilter.SubmitDrawPacket(
                        makeUpperPerspDepthless(200.0F - halfSpan, 162.0F, 200.0F + halfSpan, 236.0F)),
                    "anim band box");
            Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(42.0F, 206.0F, 66.0F, 226.0F)),
                    "anim band glyph");
            Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "anim upper xfer");
            Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "anim lower xfer");
            (void)queue.TakePendingBatch();
            Require(!dlgTxFilter.UpperCenterModalActive(),
                    "shrinking closing band dialogue must not trip pause dim");
        }
        Require(dlgTxFilter.Stats().TransformedUpperDialogDraws == txCountBeforeAnim + 4U,
                "closing fade of band dialogue over dim quad must keep transforming");

        // Tall bottom-band signage panel (e.g. top=117, bottom=245, width>320)
        // over a blended full-screen dim scrim must stay classified as a bottom
        // band dialogue rather than a centered confirmation modal, so both the
        // plank and its text receive UpperDialogTransform when Src bounds cover it.
        {
            CtrWidescreenFilter signFilter(queue, mem, kWide);
            CtrTitleProfile::UpperDialogTransform signTx = tx;
            signTx.SrcLeft = -80.0F;
            signTx.SrcTop = 80.0F;
            signTx.SrcRight = 480.0F;
            signTx.SrcBottom = 264.0F;
            signFilter.SetUpperDialogTransform(signTx);
            const uint64_t txCountBeforeSign = signFilter.Stats().TransformedUpperDialogDraws;
            for (int frame = 0; frame < 2; ++frame) {
                Require(signFilter.SubmitDrawPacket(makeDimScrim()), "sign dim quad");
                Require(signFilter.SubmitDrawPacket(makeUpperPerspDepthless(-56.0F, 117.0F, 456.0F, 245.0F)),
                        "sign backdrop");
                Require(signFilter.SubmitDrawPacket(makeUpperPerspDepthless(60.0F, 148.0F, 340.0F, 212.0F)),
                        "sign inner text");
                Require(signFilter.SubmitDisplayTransfer(upperXfer, &deferred), "sign upper xfer");
                Require(signFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "sign lower xfer");
                (void)queue.TakePendingBatch();
            }
            Require(signFilter.Stats().TransformedUpperDialogDraws == txCountBeforeSign + 4U &&
                        !signFilter.UpperCenterModalActive(),
                    "tall bottom-band signage over dim scrim must transform without tripping center modal");
            // A centered modal straddling the middle gap (top=56 < 105, bottom=148 > 135)
            // must still NOT transform even with wide Src bounds.
            Require(signFilter.SubmitDisplayTransfer(upperXfer, &deferred), "sign modal clear upper");
            Require(signFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "sign modal clear lower");
            (void)queue.TakePendingBatch();
            const uint64_t txBeforeModal = signFilter.Stats().TransformedUpperDialogDraws;
            Require(signFilter.SubmitDrawPacket(makeDimScrim()), "sign modal dim");
            Require(signFilter.SubmitDrawPacket(makeUpperPerspDepthless(50.0F, 56.0F, 350.0F, 148.0F)),
                    "sign modal body");
            Require(signFilter.SubmitDisplayTransfer(upperXfer, &deferred), "sign modal upper");
            Require(signFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "sign modal lower");
            (void)queue.TakePendingBatch();
            Require(signFilter.Stats().TransformedUpperDialogDraws == txBeforeModal &&
                        signFilter.UpperCenterModalActive(),
                    "centered modal over dim scrim must remain untransformed even with wide Src bounds");

            // Frame-1 opening item-get / dialogue animation narrower than 320px
            // (e.g. width=270, top=123, bottom=251) during gameplay (lower HUD
            // active) over a blended full-screen quad must transform immediately
            // on Frame 1 without tripping pause-dim or center-modal (avoiding a
            // 1-frame full-size flash and lower-HUD drop), and a square/circular
            // upper starburst (190x150, top=25..175) must not falsely latch
            // UpperTopDialogActive.
            CtrTitleProfile::LowerHudRegion hudAnchor{};
            hudAnchor.SrcLeft = 250.0F;
            hudAnchor.SrcTop = 0.0F;
            hudAnchor.SrcRight = 320.0F;
            hudAnchor.SrcBottom = 36.0F;
            hudAnchor.MaxDrawWidth = 72.0F;
            hudAnchor.MaxDrawHeight = 38.0F;
            hudAnchor.AnchorX = 320.0F;
            hudAnchor.AnchorY = 2.0F;
            hudAnchor.TargetX = 384.0F;
            hudAnchor.TargetY = 9.0F;
            hudAnchor.Scale = 0.65F;
            hudAnchor.WideSide = 1.0F;
            signFilter.SetLowerHudRegions(&hudAnchor, 1U);
            signFilter.SetLowerHudComposeEnabled(true);
            Require(signFilter.SubmitDisplayTransfer(upperXfer, &deferred), "open clear upper");
            Require(signFilter.SubmitMemoryFill(colorClear, &deferred), "open lower clear");
            Require(signFilter.SubmitDrawPacket(makeLowerRect(256.0F, 4.0F, 316.0F, 28.0F)), "open lower hud anchor");
            Require(signFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "open clear lower");
            (void)queue.TakePendingBatch();
            Require(signFilter.LowerHudPresent(), "gameplay lower HUD anchor must latch LowerHudPresent");
            const uint64_t txBeforeOpen = signFilter.Stats().TransformedUpperDialogDraws;
            Require(signFilter.SubmitDrawPacket(makeDimScrim()), "open dim scrim");
            Require(signFilter.SubmitDrawPacket(makeUpperPerspDepthless(105.0F, 25.0F, 295.0F, 175.0F)),
                    "open item starburst");
            Require(signFilter.SubmitDrawPacket(makeUpperPerspDepthless(65.0F, 123.0F, 335.0F, 251.0F)),
                    "open chest box frame 1");
            Require(signFilter.SubmitDrawPacket(makeUpperPerspDepthless(80.0F, 150.0F, 320.0F, 210.0F)),
                    "open chest text frame 1");
            Require(signFilter.SubmitDisplayTransfer(upperXfer, &deferred), "open upper xfer");
            Require(signFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "open lower xfer");
            (void)queue.TakePendingBatch();
            Require(signFilter.Stats().TransformedUpperDialogDraws == txBeforeOpen + 2U &&
                        !signFilter.UpperCenterModalActive() && !signFilter.UpperTopDialogActive() &&
                        signFilter.UpperBottomDialogActive(),
                    "frame-1 opening chest box must transform without false center-modal or top-dialog trigger");
        }

        // UpperHudAction::Suppress with SuppressDuringWideOverlay=true drops
        // off-bottom sliding HUD draws during gameplay while yielding when a
        // wide dialogue overlay is present.
        {
            CtrWidescreenFilter supFilter(queue, mem, kWide);
            CtrTitleProfile::UpperHudRegion sup{};
            sup.SrcLeft = 0.0F; sup.SrcTop = 204.0F; sup.SrcRight = 205.0F; sup.SrcBottom = 320.0F;
            sup.MaxDrawWidth = 200.0F; sup.MaxDrawHeight = 46.0F;
            sup.Action = UpperHudAction::Suppress;
            sup.SuppressDuringWideOverlay = true;
            supFilter.SetUpperHudRegions(&sup, 1U);
            Require(supFilter.SubmitDrawPacket(makeUpperPerspDepthless(40.0F, 224.0F, 180.0F, 256.0F)),
                    "off-bottom sliding HUD draw");
            Require(supFilter.Stats().SuppressedUpperHudDraws == 1U,
                    "off-bottom sliding HUD draw must be suppressed during gameplay");
            Require(supFilter.SubmitDrawPacket(makeUpperPerspDepthless(10.0F, 160.0F, 390.0F, 234.0F)),
                    "wide dialogue box");
            Require(supFilter.SubmitDrawPacket(makeUpperPerspDepthless(40.0F, 206.0F, 180.0F, 228.0F)),
                    "dialogue text inside suppress region");
            Require(supFilter.Stats().SuppressedUpperHudDraws == 1U,
                    "SuppressDuringWideOverlay=true must not drop draws during a wide overlay");
            (void)queue.TakePendingBatch();
        }

        // A bar that was held in place under a scrim does not shrink what
        // is drawn in its area the frame after it goes (a loading icon).
        Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "held clear xfer");
        Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "held clear lower xfer");
        (void)queue.TakePendingBatch();
        const uint64_t txCountBeforeHeld = dlgTxFilter.Stats().TransformedUpperDialogDraws;
        Require(dlgTxFilter.SubmitDrawPacket(makeDimScrim()), "held dim quad");
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(50.0F, 170.0F, 350.0F, 236.0F)), "held bar");
        Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "held upper xfer");
        Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "held lower xfer");
        Require(dlgTxFilter.UpperBottomDialogActive(), "the bar counts as a box along the bottom");
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(340.0F, 190.0F, 390.0F, 235.0F)), "icon after bar");
        Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "icon upper xfer");
        Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "icon lower xfer");
        (void)queue.TakePendingBatch();
        Require(dlgTxFilter.Stats().TransformedUpperDialogDraws == txCountBeforeHeld,
                "what follows a bar that was held in place must not be transformed");
        // A box that was free to move still carries over to the next frame.
        Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "carry clear xfer");
        Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "carry clear lower xfer");
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(50.0F, 170.0F, 350.0F, 236.0F)), "free box");
        Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "free upper xfer");
        Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "free lower xfer");
        Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(340.0F, 190.0F, 390.0F, 235.0F)), "arrow after box");
        Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "arrow upper xfer");
        Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "arrow lower xfer");
        (void)queue.TakePendingBatch();
        Require(dlgTxFilter.Stats().TransformedUpperDialogDraws == txCountBeforeHeld + 2U,
                "a box that was free to move carries over to the frame after it");

        // While the lower screen is a menu of its own (it fits an AutoModal
        // rule), a screen-wide bar over the scrim belongs to that menu.
        std::array<CtrTitleProfile::LowerScreenAutoModeRule, 1> menuRules{};
        menuRules[0].Action = LowerScreenAutoAction::AutoModal;
        menuRules[0].MinTexturedDraws = 9U;
        menuRules[0].EnterStreak = 4U;
        menuRules[0].ExitStreak = 12U;
        dlgTxFilter.SetLowerAutoModeRules(menuRules.data(), menuRules.size());
        const auto menuFrame = [&](bool lowerMenu) {
            Require(dlgTxFilter.SubmitDrawPacket(makeDimScrim()), "menu dim quad");
            Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(4.0F, 162.0F, 396.0F, 236.0F)), "menu bar");
            Require(dlgTxFilter.SubmitDrawPacket(makeUpperPerspDepthless(42.0F, 206.0F, 66.0F, 226.0F)), "menu bar text");
            Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "menu upper xfer");
            for (int d = 0; lowerMenu && d < 10; ++d) {
                Require(dlgTxFilter.SubmitDrawPacket(makeLowerRect(20.0F, 20.0F, 120.0F, 60.0F)), "menu lower draw");
            }
            Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "menu lower xfer");
            (void)queue.TakePendingBatch();
        };
        Require(dlgTxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "menu clear xfer");
        Require(dlgTxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "menu clear lower xfer");
        menuFrame(true);
        const uint64_t txCountBeforeMenu = dlgTxFilter.Stats().TransformedUpperDialogDraws;
        for (int f = 0; f < 4; ++f) {
            menuFrame(true);
        }
        Require(dlgTxFilter.Stats().TransformedUpperDialogDraws == txCountBeforeMenu,
                "a bar along the bottom of a lower-screen menu is not a dialogue");
        // Back in play (the lower screen no longer a menu), it is one again.
        for (int f = 0; f < 14; ++f) {
            menuFrame(false);
        }
        const uint64_t txCountAfterMenu = dlgTxFilter.Stats().TransformedUpperDialogDraws;
        menuFrame(false);
        Require(dlgTxFilter.Stats().TransformedUpperDialogDraws == txCountAfterMenu + 2U,
                "once the lower-screen menu is gone the screen-wide box is a dialogue again");
        dlgTxFilter.SetLowerAutoModeRules(nullptr, 0U);

        // RC4 dialogue & modal fixes:
        // (1) Top dialogue choice pills (inChoiceBand) transform with TopAnchorY/TopTargetY.
        {
            CtrWidescreenFilter rc4Filter(queue, mem, kWide);
            CtrTitleProfile::UpperDialogTransform tx{};
            tx.Enabled = true;
            tx.SrcLeft = -96.0F;
            tx.SrcTop = 56.0F;
            tx.SrcRight = 496.0F;
            tx.SrcBottom = 312.0F;
            tx.AnchorX = 200.0F;
            tx.AnchorY = 236.0F;
            tx.TargetX = 200.0F;
            tx.TargetY = 228.0F;
            tx.Scale = 0.66F;
            tx.ApplyToTopDialog = true;
            tx.TopSrcTop = -64.0F;
            tx.TopSrcBottom = 136.0F;
            tx.TopAnchorY = 6.0F;
            tx.TopTargetY = 10.0F;
            tx.ChoiceSrcLeft = 185.0F;
            tx.ChoiceSrcTop = 24.0F;
            tx.ChoiceSrcRight = 420.0F;
            tx.ChoiceSrcBottom = 196.0F;
            tx.ChoiceMaxDrawHeight = 44.0F;
            rc4Filter.SetUpperDialogTransform(tx);
            rc4Filter.SetUpperDimModalScale(0.66F);

            // Top dialogue box (128px padded height, top=-6..122) + Yes/No choice pill below it (y=118..154)
            // over a dim scrim must both transform and must NOT trip UpperCenterModalActive.
            Require(rc4Filter.SubmitDrawPacket(makeDimScrim()), "rc4 top dim");
            Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(-56.0F, -6.0F, 456.0F, 122.0F)), "rc4 top box");
            Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(224.0F, 118.0F, 376.0F, 152.0F)), "rc4 top choice");
            Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "rc4 top xfer");
            Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "rc4 top lower");
            (void)queue.TakePendingBatch();
            Require(rc4Filter.Stats().TransformedUpperDialogDraws == 2U &&
                        rc4Filter.UpperTopDialogActive() && !rc4Filter.UpperCenterModalActive(),
                    "tall top cutscene dialogue and its choice pills must transform without tripping center modal");

            // (2) Dialogue close-animation grace: shrinking close frame (drawW=110 < 180)
            //     still transforms cleanly while UpperTopDialogActive clears immediately.
            const uint64_t txBeforeClose = rc4Filter.Stats().TransformedUpperDialogDraws;
            Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(145.0F, 20.0F, 255.0F, 72.0F)), "rc4 top shrink");
            Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "rc4 shrink xfer");
            Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "rc4 shrink lower");
            (void)queue.TakePendingBatch();
            Require(rc4Filter.Stats().TransformedUpperDialogDraws == txBeforeClose + 1U &&
                        !rc4Filter.UpperTopDialogActive(),
                    "shrinking dialogue close animation must stay transformed while Active clears immediately");

            // Drain grace passes, then test (3) Weather Vane coexistence: center map popup
            // (top=30..145) + bottom dialogue (top=158..236) -> center popup untouched, bottom box scales.
            for (int f = 0; f < 6; ++f) {
                Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "rc4 drain u");
                Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "rc4 drain l");
                (void)queue.TakePendingBatch();
            }
            const uint64_t txBeforeWv = rc4Filter.Stats().TransformedUpperDialogDraws;
            Require(rc4Filter.SubmitDrawPacket(makeDimScrim()), "rc4 wv dim");
            Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(10.0F, 158.0F, 390.0F, 236.0F)), "rc4 wv bottom");
            Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "rc4 wv f1 u");
            Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "rc4 wv f1 l");
            (void)queue.TakePendingBatch();
            Require(rc4Filter.SubmitDrawPacket(makeDimScrim()), "rc4 wv f2 dim");
            Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(50.0F, 30.0F, 350.0F, 145.0F)), "rc4 wv popup");
            Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(10.0F, 158.0F, 390.0F, 236.0F)), "rc4 wv bottom f2");
            Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "rc4 wv f2 u");
            Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "rc4 wv f2 l");
            (void)queue.TakePendingBatch();
            Require(rc4Filter.Stats().TransformedUpperDialogDraws == txBeforeWv + 2U,
                    "bottom dialogue must stay scaled when a center popup opens above it");

            // (4) Additive VFX quad (dstRgb == 1, e.g. pickup ring) must never set UpperBottomDialogActive.
            for (int f = 0; f < 8; ++f) {
                Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "rc4 drain2 u");
                Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "rc4 drain2 l");
                (void)queue.TakePendingBatch();
            }
            auto vfxPkt = makeUpperPerspDepthless(60.0F, 160.0F, 340.0F, 230.0F);
            vfxPkt.Registers[0x100U] = 0x00000100U;
            vfxPkt.Registers[0x101U] = (6U << 16U) | (1U << 20U) | (6U << 24U) | (1U << 28U); // additive dstRgb=1
            Require(rc4Filter.SubmitDrawPacket(vfxPkt), "rc4 additive vfx");
            Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "rc4 vfx u");
            Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "rc4 vfx l");
            (void)queue.TakePendingBatch();
            Require(!rc4Filter.UpperBottomDialogActive(),
                    "additive glow/ring VFX must never falsely trigger UpperBottomDialogActive");

            // (5) UpperDimModalScale scales center confirmation modals over a live 3D scene
            //     while skipping narrow top-edge minigame timers (bottom <= 58, drawW < 180).
            Require(rc4Filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "rc4 3d scene");
            Require(rc4Filter.SubmitDrawPacket(makeDimScrim()), "rc4 modal dim");
            Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(50.0F, 40.0F, 350.0F, 150.0F)), "rc4 modal card");
            Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(150.0F, 8.0F, 250.0F, 44.0F)), "rc4 top timer");
            Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "rc4 modal u");
            Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "rc4 modal l");
            const auto modalBatch = queue.TakePendingBatch();
            Require(modalBatch.Draws.size() == 4U &&
                        modalBatch.Draws[2].State.Viewport.HalfWidth < 100.0F &&
                        modalBatch.Draws[3].State.Viewport.HalfWidth > 110.0F,
                    "UpperDimModalScale must scale centered confirmation modal while leaving top-edge timer unscaled");

            // (6) UpperDimModalScale also matches the first 0.80x scale-in frame of a
            //     centered confirmation modal (~205x44 over a dim scrim) with zero unscaled pop.
            Require(rc4Filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "rc4 3d reset");
            Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "rc4 reset u");
            Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "rc4 reset l");
            (void)queue.TakePendingBatch();
            Require(rc4Filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), "rc4 3d fadein");
            Require(rc4Filter.SubmitDrawPacket(makeDimScrim()), "rc4 fadein dim");
            Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(98.0F, 98.0F, 302.0F, 142.0F)),
                    "rc4 fadein 0.8x modal");
            Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "rc4 fadein u");
            Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "rc4 fadein l");
            const auto fadeInBatch = queue.TakePendingBatch();
            Require(fadeInBatch.Draws.size() == 3U && fadeInBatch.Draws[2].State.Viewport.HalfWidth < 100.0F,
                    "UpperDimModalScale must scale 0.80x opening modal frame immediately");

            // (7) Pause-over-dialogue: when native Pause (dim scrim + Pause banner +
            //     Continue box + unselected Continue text + Quit box & text) draws ON TOP
            //     of an already-drawn dialogue box, the dialogue keeps DialogTransform while
            //     ALL Pause draws bypass DialogTransform and scale uniformly via
            //     UpperDimModalScale centered at (200, 120) on both frame 1 and steady-state
            //     frame 2 (and closing Pause resumes DialogTransform with zero pop).
            const auto sameViewport = [](const auto& a, const auto& b) {
                return a.CornerX == b.CornerX && a.CornerY == b.CornerY &&
                       std::fabs(a.HalfWidth - b.HalfWidth) < 0.01F &&
                       std::fabs(a.HalfHeight - b.HalfHeight) < 0.01F;
            };
            CtrUpperScreenPlacement expectedDialogPlace{};
            expectedDialogPlace.Moves = true;
            expectedDialogPlace.Scale = tx.Scale;
            expectedDialogPlace.AnchorX = tx.AnchorX;
            expectedDialogPlace.AnchorY = tx.AnchorY;
            expectedDialogPlace.TargetX = tx.TargetX;
            expectedDialogPlace.TargetY = tx.TargetY;
            const auto expectedDialogVp = CtrUpperScreenViewportFor(expectedDialogPlace, kWide);

            CtrUpperScreenPlacement expectedModalPlace{};
            expectedModalPlace.Moves = true;
            expectedModalPlace.Scale = 0.66F;
            expectedModalPlace.AnchorX = 200.0F;
            expectedModalPlace.AnchorY = 120.0F;
            expectedModalPlace.TargetX = 200.0F;
            expectedModalPlace.TargetY = 120.0F;
            const auto expectedModalVp = CtrUpperScreenViewportFor(expectedModalPlace, kWide);
            Require(!sameViewport(expectedDialogVp, expectedModalVp),
                    "test precondition: DialogTransform and UpperDimModalScale viewports must differ");

            // Prime a clean dialogue-active frame first (no dim scrim).
            for (int f = 0; f < 2; ++f) {
                Require(rc4Filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                        "rc4 pod prime 3d");
                Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(10.0F, 158.0F, 390.0F, 236.0F)),
                        "rc4 pod prime dlg");
                Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "rc4 pod prime u");
                Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "rc4 pod prime l");
                (void)queue.TakePendingBatch();
            }

            for (int pauseFrame = 0; pauseFrame < 2; ++pauseFrame) {
                const uint64_t txBeforePod = rc4Filter.Stats().TransformedUpperDialogDraws;
                // 0: 3D scene
                Require(rc4Filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                        "rc4 pod 3d");
                // 1: Dialogue box (sets mUpperBandDialogSeenThisPass + mUpperBottomDialogSeenThisPass)
                Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(10.0F, 158.0F, 390.0F, 236.0F)),
                        "rc4 pod dlg box");
                // 2: Dialogue text
                Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(40.0F, 175.0F, 340.0F, 215.0F)),
                        "rc4 pod dlg text");
                // 3: Fullscreen Pause dim scrim drawn AFTER dialogue
                Require(rc4Filter.SubmitDrawPacket(makeDimScrim()), "rc4 pod dim scrim");
                // 4: Pause banner (top < 108)
                Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(100.0F, 36.0F, 300.0F, 72.0F)),
                        "rc4 pod pause banner");
                // 5: Continue box (top < 108)
                Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(100.0F, 92.0F, 300.0F, 132.0F)),
                        "rc4 pod continue box");
                // 6: Unselected Continue text (top = 112 >= 108)
                Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(140.0F, 112.0F, 260.0F, 126.0F)),
                        "rc4 pod continue text");
                // 7: Quit box (top = 148 >= 108)
                Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(100.0F, 148.0F, 300.0F, 188.0F)),
                        "rc4 pod quit box");
                // 8: Quit text (top = 158 >= 108)
                Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(155.0F, 158.0F, 245.0F, 178.0F)),
                        "rc4 pod quit text");
                Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "rc4 pod u");
                Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "rc4 pod l");
                const auto podBatch = queue.TakePendingBatch();
                Require(podBatch.Draws.size() == 9U, "rc4 pod draw count");
                Require(rc4Filter.Stats().TransformedUpperDialogDraws == txBeforePod + 2U,
                        "only dialogue box and text must use DialogTransform during Pause-over-dialogue");
                Require(sameViewport(podBatch.Draws[1].State.Viewport, expectedDialogVp) &&
                            sameViewport(podBatch.Draws[2].State.Viewport, expectedDialogVp),
                        "dialogue box and text must stay on DialogTransform beneath Pause");
                for (size_t pi = 4U; pi <= 8U; ++pi) {
                    Require(sameViewport(podBatch.Draws[pi].State.Viewport, expectedModalVp),
                            "all Pause draws (banner, Continue box/text, Quit box/text) must share UpperDimModalScale");
                }
                Require(sameViewport(podBatch.Draws[5].State.Viewport, podBatch.Draws[6].State.Viewport),
                        "unselected Continue text must share exact viewport with Continue box");
                Require(rc4Filter.UpperCenterModalActive(),
                        "post-dialogue Pause dim modal must engage UpperCenterModalActive");
            }

            // Closing Pause returns immediately to normal dialogue with zero pop.
            {
                const uint64_t txBeforeResume = rc4Filter.Stats().TransformedUpperDialogDraws;
                Require(rc4Filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                        "rc4 pod resume 3d");
                Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(10.0F, 158.0F, 390.0F, 236.0F)),
                        "rc4 pod resume dlg box");
                Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(40.0F, 175.0F, 340.0F, 215.0F)),
                        "rc4 pod resume dlg text");
                Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "rc4 pod resume u");
                Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "rc4 pod resume l");
                const auto resumeBatch = queue.TakePendingBatch();
                Require(resumeBatch.Draws.size() == 3U &&
                            rc4Filter.Stats().TransformedUpperDialogDraws == txBeforeResume + 2U &&
                            sameViewport(resumeBatch.Draws[1].State.Viewport, expectedDialogVp) &&
                            sameViewport(resumeBatch.Draws[2].State.Viewport, expectedDialogVp) &&
                            !rc4Filter.UpperCenterModalActive(),
                        "closing Pause must immediately resume DialogTransform and clear UpperCenterModalActive");
            }

            // (8) Regression guard: a fullscreen dim scrim drawn BEFORE a dialogue box
            //     still lets the dialogue box and text transform cleanly via DialogTransform.
            {
                const uint64_t txBeforePreDim = rc4Filter.Stats().TransformedUpperDialogDraws;
                Require(rc4Filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                        "rc4 predim 3d");
                Require(rc4Filter.SubmitDrawPacket(makeDimScrim()), "rc4 predim scrim");
                Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(10.0F, 158.0F, 390.0F, 236.0F)),
                        "rc4 predim dlg box");
                Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(40.0F, 175.0F, 340.0F, 215.0F)),
                        "rc4 predim dlg text");
                Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "rc4 predim u");
                Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "rc4 predim l");
                const auto preDimBatch = queue.TakePendingBatch();
                Require(preDimBatch.Draws.size() == 4U &&
                            rc4Filter.Stats().TransformedUpperDialogDraws == txBeforePreDim + 2U &&
                            sameViewport(preDimBatch.Draws[2].State.Viewport, expectedDialogVp) &&
                            sameViewport(preDimBatch.Draws[3].State.Viewport, expectedDialogVp) &&
                            !rc4Filter.UpperCenterModalActive(),
                        "dim scrim drawn before dialogue must keep dialogue on DialogTransform without triggering modal");
            }

            // (9) Fix #5: Center-screen shout dialogue box (top=80.0, bottom=156.7)
            //     must scale consistently at 0.66x around (200, 120) both unpaused
            //     and when Pause opens over it (zero jump!), while normal 2D
            //     gameplay HUD widgets never falsely trigger center dialogue.
            {
                CtrUpperScreenPlacement expCenterPlace{};
                expCenterPlace.Moves = true;
                expCenterPlace.Scale = 0.66F;
                expCenterPlace.AnchorX = 200.0F;
                expCenterPlace.AnchorY = 120.0F;
                expCenterPlace.TargetX = 200.0F;
                expCenterPlace.TargetY = 120.0F;
                expCenterPlace.WideSide = 0.0F;
                const auto expectedCenterVp = CtrUpperScreenViewportFor(expCenterPlace, kWide);

                // Clear carried bottom-dialog state across an idle pass.
                for (int clearF = 0; clearF < 8; ++clearF) {
                    Require(rc4Filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                            "center clear 3d");
                    Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "center clear u");
                    Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "center clear l");
                    (void)queue.TakePendingBatch();
                }

                // Normal 2D gameplay HUD (top-left counter, top-right counter, small centered reticle)
                // must NEVER trigger UpperCenterDialogActive or DialogTransform.
                {
                    const uint64_t txBeforeHud = rc4Filter.Stats().TransformedUpperDialogDraws;
                    Require(rc4Filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                            "center hud 3d");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(8.0F, 8.0F, 92.0F, 34.0F)),
                            "center hud top-left");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(320.0F, 8.0F, 392.0F, 34.0F)),
                            "center hud top-right");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(160.0F, 95.0F, 240.0F, 145.0F)),
                            "center hud small reticle");
                    Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "center hud u");
                    Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "center hud l");
                    (void)queue.TakePendingBatch();
                    Require(rc4Filter.Stats().TransformedUpperDialogDraws == txBeforeHud &&
                                !rc4Filter.UpperCenterDialogActive() &&
                                !rc4Filter.UpperPauseDimActive(),
                            "normal 2D gameplay HUD must not trigger UpperCenterDialogActive or DialogTransform");
                }

                // Unpaused center shout dialogue box (60..340, 80.0..156.7) + text glyph (110..290, 102..134).
                {
                    const uint64_t txBeforeShout = rc4Filter.Stats().TransformedUpperDialogDraws;
                    Require(rc4Filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                            "shout 3d");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(60.0F, 80.0F, 340.0F, 156.7F)),
                            "shout box");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(110.0F, 102.0F, 290.0F, 134.0F)),
                            "shout glyph");
                    Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "shout u");
                    Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "shout l");
                    const auto shoutBatch = queue.TakePendingBatch();
                    Require(shoutBatch.Draws.size() == 3U &&
                                rc4Filter.UpperCenterDialogActive() &&
                                !rc4Filter.UpperPauseDimActive() &&
                                rc4Filter.Stats().TransformedUpperDialogDraws == txBeforeShout + 2U &&
                                sameViewport(shoutBatch.Draws[1].State.Viewport, expectedCenterVp) &&
                                sameViewport(shoutBatch.Draws[2].State.Viewport, expectedCenterVp),
                            "unpaused center shout dialogue box and glyph must scale at 0.66x around (200, 120)");
                }

                // Pause opened ON TOP of center shout dialogue: shout dialogue keeps the exact
                // same 0.66x center viewport (zero size jump) while Pause scales via UpperDimModalScale
                // and latches UpperPauseDimActive()=true.
                for (int pf = 0; pf < 2; ++pf) {
                    const uint64_t txBeforeShoutPause = rc4Filter.Stats().TransformedUpperDialogDraws;
                    Require(rc4Filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                            "shout pause 3d");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(60.0F, 80.0F, 340.0F, 156.7F)),
                            "shout pause box");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(110.0F, 102.0F, 290.0F, 134.0F)),
                            "shout pause glyph");
                    Require(rc4Filter.SubmitDrawPacket(makeDimScrim()), "shout pause dim");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(100.0F, 36.0F, 300.0F, 72.0F)),
                            "shout pause banner");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(100.0F, 92.0F, 300.0F, 132.0F)),
                            "shout pause continue");
                    Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "shout pause u");
                    Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "shout pause l");
                    const auto spBatch = queue.TakePendingBatch();
                    Require(spBatch.Draws.size() == 6U &&
                                rc4Filter.Stats().TransformedUpperDialogDraws == txBeforeShoutPause + 2U &&
                                sameViewport(spBatch.Draws[1].State.Viewport, expectedCenterVp) &&
                                sameViewport(spBatch.Draws[2].State.Viewport, expectedCenterVp) &&
                                sameViewport(spBatch.Draws[4].State.Viewport, expectedModalVp) &&
                                sameViewport(spBatch.Draws[5].State.Viewport, expectedModalVp) &&
                                rc4Filter.UpperPauseDimActive() &&
                                rc4Filter.UpperCenterModalActive(),
                            "Pause over center shout dialogue must keep shout at exact 0.66x with zero jump and engage UpperPauseDimActive");
                }
            }

            // (9b) Pause over a compact top area-name banner (narrower than the
            //      240/320px full-band dialogue threshold, matching custom
            //      TopDialogMinWidth/TopDialogMinHeight): the banner's backdrop,
            //      plate (>= 180px wide), and narrower text (< 180px wide, bottom <= 58)
            //      drawn BEFORE the Pause dim scrim must all remain uniformly on
            //      TopDialogTransform across frame 1 and steady-state Pause frames
            //      (never splitting plate onto UpperDimModalScale into the Pause plaque
            //      while leaving text unscaled), and shrinking grace frames frozen under
            //      Pause must stay unified too.
            {
                CtrTitleProfile::UpperDialogTransform topBannerTx = tx;
                topBannerTx.TopDialogMinWidth = 128.0F;
                topBannerTx.TopDialogMinHeight = 36.0F;
                rc4Filter.SetUpperDialogTransform(topBannerTx);

                CtrUpperScreenPlacement expTopPlace{};
                expTopPlace.Moves = true;
                expTopPlace.Scale = topBannerTx.Scale;
                expTopPlace.AnchorX = topBannerTx.AnchorX;
                expTopPlace.AnchorY = topBannerTx.TopAnchorY;
                expTopPlace.TargetX = topBannerTx.TargetX;
                expTopPlace.TargetY = topBannerTx.TopTargetY;
                expTopPlace.WideSide = 0.0F;
                const auto expectedTopDialogVp = CtrUpperScreenViewportFor(expTopPlace, kWide);
                Require(!sameViewport(expectedTopDialogVp, expectedModalVp),
                        "test precondition: TopDialogTransform and UpperDimModalScale viewports must differ");

                // Clear prior dialog/pause state cleanly.
                for (int clearF = 0; clearF < 8; ++clearF) {
                    Require(rc4Filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                            "top banner clear 3d");
                    Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "top banner clear u");
                    Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "top banner clear l");
                    (void)queue.TakePendingBatch();
                }

                // Frame 0 (unpaused): compact top banner shadow (227x51.2), plate (227x25.6),
                // and text (130x14.6) all share expectedTopDialogVp.
                {
                    const uint64_t txBefore = rc4Filter.Stats().TransformedUpperDialogDraws;
                    Require(rc4Filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                            "top banner unpaused 3d");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(86.5F, 5.2F, 313.5F, 56.4F)),
                            "top banner unpaused shadow");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(86.5F, 17.2F, 313.5F, 42.8F)),
                            "top banner unpaused plate");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(135.0F, 22.7F, 265.0F, 37.3F)),
                            "top banner unpaused text");
                    Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "top banner unpaused u");
                    Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "top banner unpaused l");
                    const auto unpausedBatch = queue.TakePendingBatch();
                    Require(unpausedBatch.Draws.size() == 4U &&
                                rc4Filter.UpperTopDialogActive() &&
                                !rc4Filter.UpperPauseDimActive() &&
                                rc4Filter.Stats().TransformedUpperDialogDraws == txBefore + 3U &&
                                sameViewport(unpausedBatch.Draws[1].State.Viewport, expectedTopDialogVp) &&
                                sameViewport(unpausedBatch.Draws[2].State.Viewport, expectedTopDialogVp) &&
                                sameViewport(unpausedBatch.Draws[3].State.Viewport, expectedTopDialogVp),
                            "unpaused compact top banner shadow, plate, and text must share TopDialogTransform");
                }

                // Pause frames 1..3 over compact top banner: banner draws BEFORE dim scrim stay
                // locked together on TopDialogTransform while Pause draws AFTER dim scrim scale
                // uniformly via UpperDimModalScale with zero plate/text split or plaque overlap.
                for (int pf = 0; pf < 3; ++pf) {
                    const uint64_t txBefore = rc4Filter.Stats().TransformedUpperDialogDraws;
                    Require(rc4Filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                            "top banner pause 3d");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(86.5F, 5.2F, 313.5F, 56.4F)),
                            "top banner pause shadow");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(86.5F, 17.2F, 313.5F, 42.8F)),
                            "top banner pause plate");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(135.0F, 22.7F, 265.0F, 37.3F)),
                            "top banner pause text");
                    Require(rc4Filter.SubmitDrawPacket(makeDimScrim()), "top banner pause dim");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(130.0F, 38.0F, 270.0F, 72.0F)),
                            "top banner pause plaque");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(130.0F, 42.0F, 270.0F, 66.0F)),
                            "top banner pause plaque text");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(107.6F, 97.8F, 292.4F, 158.2F)),
                            "top banner pause continue");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(107.6F, 149.8F, 292.4F, 210.2F)),
                            "top banner pause quit");
                    Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "top banner pause u");
                    Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "top banner pause l");
                    const auto tpBatch = queue.TakePendingBatch();
                    Require(tpBatch.Draws.size() == 9U &&
                                rc4Filter.Stats().TransformedUpperDialogDraws == txBefore + 3U &&
                                sameViewport(tpBatch.Draws[1].State.Viewport, expectedTopDialogVp) &&
                                sameViewport(tpBatch.Draws[2].State.Viewport, expectedTopDialogVp) &&
                                sameViewport(tpBatch.Draws[3].State.Viewport, expectedTopDialogVp) &&
                                sameViewport(tpBatch.Draws[5].State.Viewport, expectedModalVp) &&
                                sameViewport(tpBatch.Draws[6].State.Viewport, expectedModalVp) &&
                                sameViewport(tpBatch.Draws[7].State.Viewport, expectedModalVp) &&
                                sameViewport(tpBatch.Draws[8].State.Viewport, expectedModalVp) &&
                                rc4Filter.UpperPauseDimActive() &&
                                rc4Filter.UpperCenterModalActive(),
                            "Pause over compact top banner must keep shadow, plate, and text unified on TopDialogTransform while scaling Pause plaque/buttons on UpperDimModalScale");
                }

                // Shrinking top-banner close frame frozen under Pause for >6 grace frames must
                // hold its TopDialogTransform without expiring grace or splitting plate from text.
                for (int gf = 0; gf < 8; ++gf) {
                    const uint64_t txBefore = rc4Filter.Stats().TransformedUpperDialogDraws;
                    Require(rc4Filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                            "top banner shrink pause 3d");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(105.0F, 18.0F, 295.0F, 42.0F)),
                            "top banner shrink plate");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(140.0F, 23.0F, 260.0F, 37.0F)),
                            "top banner shrink text");
                    Require(rc4Filter.SubmitDrawPacket(makeDimScrim()), "top banner shrink pause dim");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(130.0F, 38.0F, 270.0F, 72.0F)),
                            "top banner shrink pause plaque");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(107.6F, 97.8F, 292.4F, 158.2F)),
                            "top banner shrink pause continue");
                    Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "top banner shrink pause u");
                    Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "top banner shrink pause l");
                    const auto gBatch = queue.TakePendingBatch();
                    Require(gBatch.Draws.size() == 6U &&
                                rc4Filter.Stats().TransformedUpperDialogDraws == txBefore + 2U &&
                                sameViewport(gBatch.Draws[1].State.Viewport, expectedTopDialogVp) &&
                                sameViewport(gBatch.Draws[2].State.Viewport, expectedTopDialogVp) &&
                                sameViewport(gBatch.Draws[4].State.Viewport, expectedModalVp) &&
                                sameViewport(gBatch.Draws[5].State.Viewport, expectedModalVp),
                            "shrinking top banner paused under dim scrim must hold TopDialogTransform grace without splitting");
                }

                // Closing Pause resumes unpaused TopDialogTransform with zero pop and clears modal flags.
                {
                    const uint64_t txBefore = rc4Filter.Stats().TransformedUpperDialogDraws;
                    Require(rc4Filter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                            "top banner resume 3d");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(86.5F, 5.2F, 313.5F, 56.4F)),
                            "top banner resume shadow");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(86.5F, 17.2F, 313.5F, 42.8F)),
                            "top banner resume plate");
                    Require(rc4Filter.SubmitDrawPacket(makeUpperPerspDepthless(135.0F, 22.7F, 265.0F, 37.3F)),
                            "top banner resume text");
                    Require(rc4Filter.SubmitDisplayTransfer(upperXfer, &deferred), "top banner resume u");
                    Require(rc4Filter.SubmitDisplayTransfer(lowerXfer, &deferred), "top banner resume l");
                    const auto resBatch = queue.TakePendingBatch();
                    Require(resBatch.Draws.size() == 4U &&
                                rc4Filter.Stats().TransformedUpperDialogDraws == txBefore + 3U &&
                                sameViewport(resBatch.Draws[1].State.Viewport, expectedTopDialogVp) &&
                                sameViewport(resBatch.Draws[2].State.Viewport, expectedTopDialogVp) &&
                                sameViewport(resBatch.Draws[3].State.Viewport, expectedTopDialogVp) &&
                                !rc4Filter.UpperPauseDimActive() &&
                                !rc4Filter.UpperCenterModalActive(),
                            "closing Pause over compact top banner must resume TopDialogTransform and clear modal flags");
                }
                rc4Filter.SetUpperDialogTransform(tx);
            }

            // (10) Fix #2: DRS & Auto Depth Prepass unfreeze guards:
            //      - Textured fullscreen bloom/composite quad when LowerHudSuppressOnFullscreenFade=false
            //        must NOT set UpperDimScrimActive() or UpperPauseDimActive().
            //      - Untextured atmospheric mist/fog fullscreen quad (without pause menu UI)
            //        must NOT set UpperPauseDimActive() or UpperCenterModalActive().
            //      - Actual Pause menu (dim scrim + pause box) MUST set UpperPauseDimActive().
            {
                CtrWidescreenFilter drsFilter(queue, mem, kWide);
                drsFilter.SetLowerHudSuppressOnFullscreenFade(false);

                // Textured 256x512 engine bloom composite (alpha-blended fullscreen quad).
                Require(drsFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                        "drs bloom 3d");
                auto bloomQuad = makeDimScrim();
                bloomQuad.Registers[0x080U] = 0x01U;
                bloomQuad.Registers[0x082U] = (256U << 16U) | 512U;
                Require(drsFilter.SubmitDrawPacket(bloomQuad), "drs textured bloom quad");
                Require(drsFilter.SubmitDisplayTransfer(upperXfer, &deferred), "drs bloom u");
                Require(drsFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "drs bloom l");
                (void)queue.TakePendingBatch();
                Require(!drsFilter.UpperDimScrimActive() &&
                            !drsFilter.UpperPauseDimActive() &&
                            !drsFilter.UpperCenterModalActive(),
                        "textured fullscreen bloom quad with LowerHudSuppressOnFullscreenFade=false must never latch dim scrim or pause dim");

                // Untextured atmospheric fog/mist fullscreen alpha-blended quad (no pause panel).
                Require(drsFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                        "drs fog 3d");
                auto fogQuad = makeDimScrim();
                fogQuad.Registers[0x080U] = 0x00U; // untextured
                Require(drsFilter.SubmitDrawPacket(fogQuad), "drs untextured fog quad");
                Require(drsFilter.SubmitDisplayTransfer(upperXfer, &deferred), "drs fog u");
                Require(drsFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "drs fog l");
                (void)queue.TakePendingBatch();
                Require(drsFilter.UpperDimScrimActive() &&
                            !drsFilter.UpperPauseDimActive() &&
                            !drsFilter.UpperCenterModalActive(),
                        "untextured atmospheric fog quad without pause UI must NOT trigger UpperPauseDimActive or UpperCenterModalActive");

                // Real Pause menu (untextured dim scrim + pause panel): MUST latch UpperPauseDimActive.
                Require(drsFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                        "drs pause 3d");
                auto pauseScrim = makeDimScrim();
                pauseScrim.Registers[0x080U] = 0x00U;
                Require(drsFilter.SubmitDrawPacket(pauseScrim), "drs pause dim scrim");
                Require(drsFilter.SubmitDrawPacket(makeUpperPerspDepthless(80.0F, 60.0F, 320.0F, 160.0F)),
                        "drs pause panel");
                Require(drsFilter.SubmitDisplayTransfer(upperXfer, &deferred), "drs pause u");
                Require(drsFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "drs pause l");
                (void)queue.TakePendingBatch();
                Require(drsFilter.UpperPauseDimActive() && drsFilter.UpperCenterModalActive(),
                        "actual Pause menu over dim scrim must still set UpperPauseDimActive to freeze DRS");

                // Zero-alpha fullscreen transition quad (<= 0.06 opacity) before a centered
                // title logo must NOT latch dim scrim, pause dim, or UpperBottomDialogActive,
                // whereas a tall bottom-anchored signpost box (top=58..bottom=228) MUST still
                // latch UpperBottomDialogActive.
                CtrWidescreenFilter titleLogoFilter(queue, mem, kWide);
                titleLogoFilter.SetUpperDimModalScale(0.66F);
                Require(titleLogoFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                        "title zero-alpha 3d");
                auto zeroAlphaQuad = makeDimScrim();
                zeroAlphaQuad.Registers[0x080U] = 0x00U;
                zeroAlphaQuad.Registers[0x101U] = (13U << 20U) | (12U << 16U); // ConstantAlpha blend
                zeroAlphaQuad.Registers[0x103U] = 0x00000000U;                 // alpha = 0.0
                Require(titleLogoFilter.SubmitDrawPacket(zeroAlphaQuad), "title zero-alpha quad");
                // Centered title logo [53..309, 51..179] (centerY=115, above bottom dialog band)
                Require(titleLogoFilter.SubmitDrawPacket(makeUpperPerspDepthless(53.0F, 51.0F, 309.0F, 179.0F)),
                        "title centered logo");
                Require(titleLogoFilter.SubmitDisplayTransfer(upperXfer, &deferred), "title zero-alpha u");
                Require(titleLogoFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "title zero-alpha l");
                (void)queue.TakePendingBatch();
                Require(!titleLogoFilter.UpperDimScrimActive() &&
                            !titleLogoFilter.UpperPauseDimActive() &&
                            !titleLogoFilter.UpperCenterModalActive() &&
                            !titleLogoFilter.UpperBottomDialogActive(),
                        "zero-alpha fullscreen quad + centered title logo must not latch dim scrim, modal, or bottom dialog");

                // Tall bottom-anchored dialog/signpost [40..360, 58..228] (centerY=143, bottom=228)
                // must still activate UpperBottomDialogActive.
                Require(titleLogoFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)),
                        "tall bottom dialog 3d");
                Require(titleLogoFilter.SubmitDrawPacket(makeUpperPerspDepthless(40.0F, 58.0F, 360.0F, 228.0F)),
                        "tall bottom dialog box");
                Require(titleLogoFilter.SubmitDisplayTransfer(upperXfer, &deferred), "tall bottom dialog u");
                Require(titleLogoFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "tall bottom dialog l");
                (void)queue.TakePendingBatch();
                Require(titleLogoFilter.UpperBottomDialogActive(),
                        "tall bottom-anchored dialog box must still latch UpperBottomDialogActive");

                // Perspective 3D character silhouette pass (DepthTest=1, Compare=Always,
                // DepthWrite=0) using the active 3D scene camera projection must be tagged
                // OpaqueWorld so Deko3D never classifies it as 2D UI or exits MSAA mid-scene.
                CtrWidescreenFilter silFilter(queue, mem, kWide);
                auto worldMesh = makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true);
                worldMesh.Registers[0x107U] = 0x1F41U; // DepthTest=1, Compare=LessEqual(4), DepthWrite=1
                Require(silFilter.SubmitDrawPacket(worldMesh), "silhouette test 3d room");
                auto silhouettePass = worldMesh;
                silhouettePass.Registers[0x107U] = 0x0F11U; // DepthTest=1, Compare=Always(1), DepthWrite=0
                silhouettePass.Registers[0x100U] = 0x0000U; // opaque
                Require(silFilter.SubmitDrawPacket(silhouettePass), "silhouette always-depth pass");
                const auto silBatch = queue.TakePendingBatch();
                Require(silBatch.Draws.size() == 2U &&
                            silBatch.Draws[1].Packet.Composition.Layer == Sm3dlPicaCompositionLayer::OpaqueWorld,
                        "perspective 3D silhouette pass with DepthCompare=Always must be tagged OpaqueWorld");
            }
        }
    }

    // Verify LowerHudRegion::CountsForHudPresence / RequireHudPresence,
    // UpperHudRegion::RequireLowerHudPresent, and LowerScreenAutoModeRule::RequireNoUpperOverlay.
    {
        CtrWidescreenFilter guardFilter(queue, mem, kWide);
        CtrTitleProfile::LowerHudRegion lowerRegs[2]{};
        // Region 0: secondary slot (does not establish HUD presence on its own, requires presence).
        lowerRegs[0].SrcLeft = 252.0F; lowerRegs[0].SrcTop = 104.0F;
        lowerRegs[0].SrcRight = 326.0F; lowerRegs[0].SrcBottom = 173.0F;
        lowerRegs[0].AnchorX = 317.5F; lowerRegs[0].AnchorY = 107.0F;
        lowerRegs[0].TargetX = 384.0F; lowerRegs[0].TargetY = 9.0F;
        lowerRegs[0].Scale = 0.48F; lowerRegs[0].WideSide = 1.0F;
        lowerRegs[0].CountsForHudPresence = false;
        lowerRegs[0].RequireHudPresence = true;
        // Region 1: anchor counter (establishes HUD presence).
        lowerRegs[1].SrcLeft = 252.0F; lowerRegs[1].SrcTop = 0.0F;
        lowerRegs[1].SrcRight = 320.0F; lowerRegs[1].SrcBottom = 34.0F;
        lowerRegs[1].AnchorX = 320.0F; lowerRegs[1].AnchorY = 2.0F;
        lowerRegs[1].TargetX = 384.0F; lowerRegs[1].TargetY = 40.5F;
        lowerRegs[1].Scale = 0.65F; lowerRegs[1].WideSide = 1.0F;
        lowerRegs[1].CountsForHudPresence = true;
        lowerRegs[1].RequireHudPresence = false;
        guardFilter.SetLowerHudRegions(lowerRegs, 2U, 0U);
        guardFilter.SetLowerHudComposeEnabled(true);

        CtrTitleProfile::UpperHudRegion upperReg{};
        upperReg.SrcLeft = 324.0F; upperReg.SrcTop = 180.0F;
        upperReg.SrcRight = 398.0F; upperReg.SrcBottom = 240.0F;
        upperReg.AnchorX = 387.0F; upperReg.AnchorY = 233.0F;
        upperReg.TargetX = 388.0F; upperReg.TargetY = 231.0F;
        upperReg.Scale = 0.66F; upperReg.WideSide = 1.0F;
        upperReg.SuppressDuringWideOverlay = true;
        upperReg.RequireLowerHudPresent = true;
        guardFilter.SetUpperHudRegions(&upperReg, 1U);

        CtrTitleProfile::LowerScreenAutoModeRule subRule{};
        subRule.Action = LowerScreenAutoAction::SubtitleStrip;
        subRule.MinTexturedDraws = 1U; subRule.MaxTexturedDraws = 12U;
        subRule.RequireNoLowerHudMatch = true;
        subRule.RequireNoUpperOverlay = true;
        subRule.ProbeLeft = 2.0F; subRule.ProbeTop = 48.0F;
        subRule.ProbeRight = 318.0F; subRule.ProbeBottom = 188.0F;
        subRule.MaxProbeDrawWidth = 316.0F; subRule.MaxProbeDrawHeight = 36.0F;
        subRule.SubtitleSpec.SrcLeft = 2.0F; subRule.SubtitleSpec.SrcTop = 48.0F;
        subRule.SubtitleSpec.SrcRight = 318.0F; subRule.SubtitleSpec.SrcBottom = 188.0F;
        subRule.SubtitleSpec.MaxDrawWidth = 316.0F; subRule.SubtitleSpec.MaxDrawHeight = 36.0F;
        subRule.SubtitleSpec.Scale = 0.62F;
        subRule.SubtitleSpec.DrawBackdropBar = false;
        subRule.EnterStreak = 2U; subRule.ExitStreak = 4U;
        guardFilter.SetLowerAutoModeRules(&subRule, 1U);

        const auto makeUpperPerspDepthless = [&](float l, float t, float r, float b) {
            const float minX = 1.0F - b / 120.0F;
            const float maxX = 1.0F - t / 120.0F;
            const float minY = 1.0F - r / 200.0F;
            const float maxY = 1.0F - l / 200.0F;
            auto pkt = makePacket(minX, minY, maxX, maxY, true, 400U, true);
            pkt.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -0.001F, 1.0F};
            pkt.Registers[0x107U] = 0x1F40U;
            return pkt;
        };

        // RequireMatchedRegionMask: a full-screen backdrop clip lifts only while
        // the layout-specific region it names matched on this or the previous pass
        // (1P collectible slots vs a same-sized mode backdrop).
        {
            CtrWidescreenFilter maskFilter(queue, mem, kWide);
            CtrTitleProfile::LowerHudRegion maskRegs[2]{};
            maskRegs[0].SrcLeft = 0.0F; maskRegs[0].SrcTop = 0.0F;
            maskRegs[0].SrcRight = 320.0F; maskRegs[0].SrcBottom = 240.0F;
            maskRegs[0].MinDrawWidth = 300.0F; maskRegs[0].MinDrawHeight = 220.0F;
            maskRegs[0].MaxDrawWidth = 330.0F; maskRegs[0].MaxDrawHeight = 250.0F;
            maskRegs[0].AnchorX = 172.0F; maskRegs[0].AnchorY = 99.0F;
            maskRegs[0].TargetX = 392.0F; maskRegs[0].TargetY = 24.0F;
            maskRegs[0].Scale = 0.30F; maskRegs[0].WideSide = 1.0F;
            maskRegs[0].CountsForHudPresence = false;
            maskRegs[0].RequireMatchedRegionMask = 0x02U;
            maskRegs[1].SrcLeft = 20.0F; maskRegs[1].SrcTop = 160.0F;
            maskRegs[1].SrcRight = 170.0F; maskRegs[1].SrcBottom = 200.0F;
            maskRegs[1].MaxDrawWidth = 160.0F; maskRegs[1].MaxDrawHeight = 40.0F;
            maskRegs[1].AnchorX = 20.0F; maskRegs[1].AnchorY = 160.0F;
            maskRegs[1].TargetX = 8.0F; maskRegs[1].TargetY = 23.0F;
            maskRegs[1].Scale = 0.40F; maskRegs[1].WideSide = -1.0F;
            maskRegs[1].CountsForHudPresence = true;
            maskFilter.SetLowerHudRegions(maskRegs, 2U, 0U);
            maskFilter.SetLowerHudComposeEnabled(true);
            const auto maskPass = [&](bool withScore, const char* label) {
                Require(maskFilter.SubmitDisplayTransfer(upperXfer, &deferred), label);
                Require(maskFilter.SubmitDrawPacket(makeLowerRect(0.0F, 0.0F, 320.0F, 240.0F)), label);
                if (withScore) {
                    Require(maskFilter.SubmitDrawPacket(makeLowerRect(31.0F, 169.0F, 165.0F, 197.0F)), label);
                }
                Require(maskFilter.SubmitDisplayTransfer(lowerXfer, &deferred), label);
                (void)queue.TakePendingBatch();
                return maskFilter.Stats().LiftedLowerHudDraws;
            };
            const uint64_t m0 = maskFilter.Stats().LiftedLowerHudDraws;
            const uint64_t m1 = maskPass(false, "mask backdrop only");
            Require(m1 == m0, "RequireMatchedRegionMask must block a backdrop without its layout region");
            const uint64_t m2 = maskPass(true, "mask first score pass");
            Require(m2 == m1 + 1U,
                    "backdrop drawn before the first Score pass must stay hidden; Score itself lifts");
            const uint64_t m3 = maskPass(true, "mask steady score pass");
            Require(m3 == m2 + 2U, "backdrop must lift once the masked region matched on the previous pass");
            const uint64_t m4 = maskPass(false, "mask lag pass");
            Require(m4 == m3 + 1U, "previous-pass match keeps the backdrop for exactly one pass");
            const uint64_t m5 = maskPass(false, "mask sibling layout");
            Require(m5 == m4, "sibling layout without the masked region must never lift the backdrop");
        }

        // Companion-draw gate (LowerHudRegion::RequireCompanionDraw): a slot
        // column's dark backing frame lifts only while an inner glyph is drawn
        // inside it (earlier this lower pass or in the previous one); empty or
        // locked slots keep their identical frame down (no black squares).
        {
            const auto makeSlotRegions = [](bool gated) {
                std::array<CtrTitleProfile::LowerHudRegion, 2> regs{};
                // Region 0: 40x40 backing frames of a right-hand slot column.
                regs[0].SrcLeft = 270.0F; regs[0].SrcTop = 40.0F;
                regs[0].SrcRight = 320.0F; regs[0].SrcBottom = 200.0F;
                regs[0].MinDrawWidth = 36.0F; regs[0].MinDrawHeight = 36.0F;
                regs[0].MaxDrawWidth = 44.0F; regs[0].MaxDrawHeight = 44.0F;
                regs[0].AnchorX = 320.0F; regs[0].AnchorY = 40.0F;
                regs[0].TargetX = 396.0F; regs[0].TargetY = 30.0F;
                regs[0].Scale = 0.5F; regs[0].WideSide = 1.0F;
                regs[0].CountsForHudPresence = true;
                regs[0].RequireCompanionDraw = gated;
                // Region 1: the slot glyphs (8..34 px) in the same column, never gated.
                regs[1] = regs[0];
                regs[1].MinDrawWidth = 8.0F; regs[1].MinDrawHeight = 8.0F;
                regs[1].MaxDrawWidth = 34.0F; regs[1].MaxDrawHeight = 34.0F;
                regs[1].RequireCompanionDraw = false;
                return regs;
            };
            struct SlotPass {
                bool Glyph0 = false;      // owned slot 0: 32x32 glyph inside its frame
                bool Dot1 = false;        // 6x6 sparkle inside slot 1 (matches no region)
                bool GlyphFirst = false;  // glyph submitted before its frame
            };
            const auto runSlots = [&](CtrWidescreenFilter& f, SlotPass p, const char* label) {
                const uint64_t before = f.Stats().LiftedLowerHudDraws;
                Require(f.SubmitDisplayTransfer(upperXfer, &deferred), label);
                if (p.Glyph0 && p.GlyphFirst) {
                    Require(f.SubmitDrawPacket(makeLowerRect(284.0F, 54.0F, 316.0F, 86.0F)), label);
                }
                Require(f.SubmitDrawPacket(makeLowerRect(280.0F, 50.0F, 320.0F, 90.0F)), label);
                Require(f.SubmitDrawPacket(makeLowerRect(280.0F, 100.0F, 320.0F, 140.0F)), label);
                if (p.Glyph0 && !p.GlyphFirst) {
                    Require(f.SubmitDrawPacket(makeLowerRect(284.0F, 54.0F, 316.0F, 86.0F)), label);
                }
                if (p.Dot1) {
                    Require(f.SubmitDrawPacket(makeLowerRect(297.0F, 117.0F, 303.0F, 123.0F)), label);
                }
                Require(f.SubmitDisplayTransfer(lowerXfer, &deferred), label);
                (void)queue.TakePendingBatch();
                return f.Stats().LiftedLowerHudDraws - before;
            };

            // Glyph drawn after its frame (the usual order).
            {
                CtrWidescreenFilter f(queue, mem, kWide);
                const auto regs = makeSlotRegions(true);
                f.SetLowerHudRegions(regs.data(), regs.size(), 0U);
                f.SetLowerHudComposeEnabled(true);
                (void)runSlots(f, {false, false, false}, "warm-up (a fresh filter lifts nothing)");
                Require(runSlots(f, {true, false, false}, "companion first pass") == 1U,
                        "companion gate: first pass lifts only the glyph (no evidence for the frame yet)");
                Require(runSlots(f, {true, false, false}, "companion steady") == 2U,
                        "companion gate: backing WITH inner glyph lifts; empty slot's backing stays down");
                Require(f.LastMatchedLowerHudMask() == 0x03U,
                        "companion gate: owned frame and glyph count as region matches");
                Require(runSlots(f, {false, false, false}, "companion slot empties") == 1U,
                        "companion gate: an emptied slot keeps its frame for exactly one more pass");
                Require(runSlots(f, {false, false, false}, "companion empty steady") == 0U,
                        "companion gate: backing WITHOUT inner glyph stays down (no black squares)");
                Require(f.LastMatchedLowerHudMask() == 0x00U,
                        "companion gate: a frame that fails the gate is not a region match");
            }
            // Glyph drawn before its frame: the frame lifts in the same pass.
            {
                CtrWidescreenFilter f(queue, mem, kWide);
                const auto regs = makeSlotRegions(true);
                f.SetLowerHudRegions(regs.data(), regs.size(), 0U);
                f.SetLowerHudComposeEnabled(true);
                (void)runSlots(f, {false, false, false}, "warm-up (a fresh filter lifts nothing)");
                Require(runSlots(f, {true, false, true}, "companion glyph first") == 2U,
                        "companion gate: a glyph drawn earlier in the pass lifts its frame at once");
            }
            // Without the gate every frame lifts, as before.
            {
                CtrWidescreenFilter f(queue, mem, kWide);
                const auto regs = makeSlotRegions(false);
                f.SetLowerHudRegions(regs.data(), regs.size(), 0U);
                f.SetLowerHudComposeEnabled(true);
                (void)runSlots(f, {false, false, false}, "warm-up (a fresh filter lifts nothing)");
                Require(runSlots(f, {true, false, false}, "ungated first") == 3U &&
                            runSlots(f, {false, false, false}, "ungated empty") == 2U,
                        "regions without companion gating lift every frame unchanged");
            }
            // Area rule: any smaller draw inside counts; CompanionRegionIndex
            // narrows it to draws matched to the named region.
            {
                CtrWidescreenFilter f(queue, mem, kWide);
                const auto regs = makeSlotRegions(true);
                f.SetLowerHudRegions(regs.data(), regs.size(), 0U);
                f.SetLowerHudComposeEnabled(true);
                (void)runSlots(f, {false, false, false}, "warm-up (a fresh filter lifts nothing)");
                (void)runSlots(f, {true, true, false}, "area rule warm-up");
                Require(runSlots(f, {true, true, false}, "area rule steady") == 3U,
                        "companion gate: a smaller unmatched draw inside counts without CompanionRegionIndex");
            }
            {
                CtrWidescreenFilter f(queue, mem, kWide);
                auto regs = makeSlotRegions(true);
                regs[0].CompanionRegionIndex = 1;
                f.SetLowerHudRegions(regs.data(), regs.size(), 0U);
                f.SetLowerHudComposeEnabled(true);
                (void)runSlots(f, {false, false, false}, "warm-up (a fresh filter lifts nothing)");
                (void)runSlots(f, {true, true, false}, "index rule warm-up");
                Require(runSlots(f, {true, true, false}, "index rule steady") == 2U,
                        "CompanionRegionIndex: only a glyph matched to region 1 lifts a frame");
            }
            // A glyph that also fits the gated region fails its gate and
            // falls through to the glyph region after it.
            {
                CtrWidescreenFilter f(queue, mem, kWide);
                auto regs = makeSlotRegions(true);
                regs[0].MinDrawWidth = 8.0F; regs[0].MinDrawHeight = 8.0F;
                f.SetLowerHudRegions(regs.data(), regs.size(), 0U);
                f.SetLowerHudComposeEnabled(true);
                (void)runSlots(f, {false, false, false}, "warm-up (a fresh filter lifts nothing)");
                Require(runSlots(f, {true, false, false}, "fall-through first") == 1U &&
                            runSlots(f, {true, false, false}, "fall-through steady") == 2U &&
                            (f.LastMatchedLowerHudMask() & 0x02U) != 0U,
                        "companion gate: a failed gate lets a later region match the draw");
            }
        }

        // Sixteen lower HUD regions: all are kept and region 15's bit reaches
        // the published match mask.
        {
            CtrTitleProfile prof16{};
            CtrTitleProfile::LowerHudRegion far{};
            far.SrcLeft = 0.0F; far.SrcTop = 0.0F; far.SrcRight = 4.0F; far.SrcBottom = 4.0F;
            far.MaxDrawWidth = 2.0F; far.MaxDrawHeight = 2.0F;
            far.AnchorX = 0.0F; far.AnchorY = 0.0F; far.TargetX = 8.0F; far.TargetY = 8.0F;
            far.Scale = 0.5F; far.WideSide = -1.0F;
            for (size_t i = 0U; i < 15U; ++i) {
                prof16.AddLowerHudRegion(far);
            }
            CtrTitleProfile::LowerHudRegion last{};
            last.SrcLeft = 20.0F; last.SrcTop = 160.0F; last.SrcRight = 170.0F; last.SrcBottom = 200.0F;
            last.MaxDrawWidth = 160.0F; last.MaxDrawHeight = 40.0F;
            last.AnchorX = 20.0F; last.AnchorY = 160.0F; last.TargetX = 8.0F; last.TargetY = 23.0F;
            last.Scale = 0.40F; last.WideSide = -1.0F;
            last.CountsForHudPresence = true;
            prof16.AddLowerHudRegion(last);
            prof16.AddLowerHudRegion(last); // a 17th is ignored
            Require(CtrTitleProfile::kMaxLowerHudRegions == 16U && prof16.LowerHudRegionCount == 16U,
                    "title profile keeps 16 lower HUD regions");
            CtrWidescreenFilter f(queue, mem, kWide);
            f.SetLowerHudRegions(prof16.LowerHudRegions.data(), prof16.LowerHudRegionCount, 0U);
            f.SetLowerHudComposeEnabled(true);
            for (int warm = 0; warm < 2; ++warm) {
                Require(f.SubmitDisplayTransfer(upperXfer, &deferred), "16 regions warm-up");
                Require(f.SubmitDrawPacket(makeLowerRect(0.0F, 0.0F, 320.0F, 240.0F)), "16 regions warm-up");
                Require(f.SubmitDisplayTransfer(lowerXfer, &deferred), "16 regions warm-up");
                (void)queue.TakePendingBatch();
            }
            const uint64_t before = f.Stats().LiftedLowerHudDraws;
            Require(f.SubmitDisplayTransfer(upperXfer, &deferred), "16 regions upper");
            Require(f.SubmitDrawPacket(makeLowerRect(31.0F, 169.0F, 165.0F, 197.0F)), "16 regions draw");
            Require(f.SubmitDisplayTransfer(lowerXfer, &deferred), "16 regions lower");
            (void)queue.TakePendingBatch();
            Require(f.Stats().LiftedLowerHudDraws == before + 1U && f.LastMatchedLowerHudMask() == 0x8000U,
                    "region 15 lifts and sets bit 15 of the match mask");
        }

        // 0. A rule with RequireUpperOverlay (a prompt that belongs to the
        //    title logo) is active only while the wide upper overlay is up.
        {
            CtrTitleProfile::LowerScreenAutoModeRule promptRule = subRule;
            promptRule.RequireNoUpperOverlay = false;
            promptRule.RequireUpperOverlay = true;
            guardFilter.SetLowerAutoModeRules(&promptRule, 1U);
            for (int f = 0; f < 4; ++f) {
                Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "prompt no-logo upper");
                Require(guardFilter.SubmitDrawPacket(makeLowerRect(80.0F, 110.0F, 260.0F, 128.0F)), "prompt no-logo text");
                Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "prompt no-logo lower");
                (void)queue.TakePendingBatch();
            }
            Require(!guardFilter.LowerSubtitleStripActive(),
                    "RequireUpperOverlay must block SubtitleStrip without a wide upper overlay");
            for (int f = 0; f < 4; ++f) {
                Require(guardFilter.SubmitDrawPacket(makeUpperPerspDepthless(40.0F, 30.0F, 360.0F, 150.0F)), "prompt logo");
                Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "prompt logo upper");
                Require(guardFilter.SubmitDrawPacket(makeLowerRect(80.0F, 110.0F, 260.0F, 128.0F)), "prompt logo text");
                Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "prompt logo lower");
                (void)queue.TakePendingBatch();
            }
            Require(guardFilter.LowerSubtitleStripActive(),
                    "RequireUpperOverlay must allow SubtitleStrip while the wide upper overlay is active");
            // Regression: if a stereo (2 upper transfers/frame) frame ends without a
            // lower transfer while SubtitleStrip holds mWithheldUpperTransfer, the next
            // frame must reset mUpperTransfersThisFrame on release so SubtitleStrip keeps
            // lifting on the very next frame and mUpperTransfersPerFrame never exceeds 2.
            {
                // Establish stereo 2-upper-pass cadence (left + right + lower).
                for (int f = 0; f < 2; ++f) {
                    Require(guardFilter.SubmitDrawPacket(makeUpperPerspDepthless(40.0F, 30.0F, 360.0F, 150.0F)), "stereo title logo");
                    Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "stereo left xfer");
                    Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "stereo right xfer");
                    Require(guardFilter.SubmitDrawPacket(makeLowerRect(80.0F, 110.0F, 260.0F, 128.0F)), "stereo prompt");
                    Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "stereo lower xfer");
                    (void)queue.TakePendingBatch();
                }
                const uint64_t liftedBefore = guardFilter.Stats().LiftedSubtitleDraws;
                // Frame A: submits left + right upper transfers, then skips its lower pass.
                Require(guardFilter.SubmitDrawPacket(makeUpperPerspDepthless(40.0F, 30.0F, 360.0F, 150.0F)), "orphan logo");
                Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "orphan left xfer");
                Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "orphan right xfer");
                // Frame B: immediately starts a new upper draw into the same colour buffer,
                // followed by left + right upper transfers and a normal lower prompt pass.
                Require(guardFilter.SubmitDrawPacket(makeUpperPerspDepthless(40.0F, 30.0F, 360.0F, 150.0F)), "recover logo");
                Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "recover left xfer");
                Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "recover right xfer");
                Require(guardFilter.SubmitDrawPacket(makeLowerRect(80.0F, 110.0F, 260.0F, 128.0F)), "recover prompt");
                Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "recover lower xfer");
                (void)queue.TakePendingBatch();
                Require(guardFilter.Stats().LiftedSubtitleDraws == liftedBefore + 1U,
                        "SubtitleStrip must recover on the very next frame after a skipped lower pass");
                // Frame C: verify mUpperTransfersPerFrame was not corrupted (>2) and still lifts.
                Require(guardFilter.SubmitDrawPacket(makeUpperPerspDepthless(40.0F, 30.0F, 360.0F, 150.0F)), "post logo");
                Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "post left xfer");
                Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "post right xfer");
                Require(guardFilter.SubmitDrawPacket(makeLowerRect(80.0F, 110.0F, 260.0F, 128.0F)), "post prompt");
                Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "post lower xfer");
                (void)queue.TakePendingBatch();
                Require(guardFilter.Stats().LiftedSubtitleDraws == liftedBefore + 2U,
                        "SubtitleStrip must continue lifting cleanly on subsequent stereo frames");
            }
            guardFilter.SetLowerAutoModeRules(&subRule, 1U);
            for (int f = 0; f < 8; ++f) {
                Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "prompt reset upper");
                Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "prompt reset lower");
                (void)queue.TakePendingBatch();
            }
            Require(!guardFilter.LowerSubtitleStripActive(), "SubtitleStrip must exit on empty lower frames");
            Require(!guardFilter.LowerSubtitleStripPending(), "SubtitleStripPending must clear on empty lower frames");
        }

        // 0b. LowerSubtitleStripPending must engage on frame 1 even when EnterStreak
        //     exceeds BottomScreenOverlayBootEnterFrames (e.g. EnterStreak=10 with 10+
        //     lower glyph draws), preventing the boot overlay from flashing during intro captions,
        //     and UpperDimScrimActive must reflect an upper full-screen fade/dim quad.
        {
            CtrTitleProfile::LowerScreenAutoModeRule longSub = subRule;
            longSub.MinTexturedDraws = 2U;
            longSub.MaxTexturedDraws = 16U;
            longSub.EnterStreak = 10U;
            guardFilter.SetLowerAutoModeRules(&longSub, 1U);
            for (int f = 0; f < 9; ++f) {
                Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "pending sub upper");
                for (int d = 0; d < 10; ++d) {
                    Require(guardFilter.SubmitDrawPacket(makeLowerRect(40.0F, 118.0F, 250.0F, 134.0F)), "pending sub draw");
                }
                Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "pending sub lower");
                (void)queue.TakePendingBatch();
                Require(!guardFilter.LowerSubtitleStripActive(),
                        "SubtitleStrip must stay inactive before EnterStreak=10");
                Require(guardFilter.LowerSubtitleStripPending(),
                        "LowerSubtitleStripPending must be true from frame 1 to hold off boot overlay");
            }
            Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "active sub upper");
            for (int d = 0; d < 10; ++d) {
                Require(guardFilter.SubmitDrawPacket(makeLowerRect(40.0F, 118.0F, 250.0F, 134.0F)), "active sub draw");
            }
            Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "active sub lower");
            (void)queue.TakePendingBatch();
            Require(guardFilter.LowerSubtitleStripActive(),
                    "SubtitleStrip must activate on frame 10");
            Require(guardFilter.LowerSubtitleStripPending(),
                    "LowerSubtitleStripPending remains true while matching");
            // Upper full-screen alpha-blended dim quad sets UpperDimScrimActive for that pass.
            auto titleFadeQuad = makeUpperPerspDepthless(0.0F, 0.0F, 400.0F, 240.0F);
            titleFadeQuad.Registers[0x100U] = 0x100U;
            titleFadeQuad.Registers[0x101U] = 0x00500000U;
            Require(guardFilter.SubmitDrawPacket(titleFadeQuad), "title fade quad");
            Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "title fade upper");
            Require(guardFilter.UpperDimScrimActive(),
                    "UpperDimScrimActive must be true after an upper full-screen fade/dim quad");
            Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "title fade lower");
            (void)queue.TakePendingBatch();
            Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "clear fade upper");
            Require(!guardFilter.UpperDimScrimActive(),
                    "UpperDimScrimActive must clear on a pass without a full-screen dim quad");
            Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "clear fade lower");
            (void)queue.TakePendingBatch();
            guardFilter.SetLowerAutoModeRules(&subRule, 1U);
        }

        // 1. Wide upper overlay active (e.g. title logo): SubtitleStrip with
        //    RequireNoUpperOverlay must NOT activate, and RequireLowerHudPresent
        //    must NOT relocate a bottom-right 2D loading icon when lower HUD is absent.
        for (int f = 0; f < 3; ++f) {
            Require(guardFilter.SubmitDrawPacket(makeUpperPerspDepthless(40.0F, 30.0F, 360.0F, 150.0F)), "guard title logo");
            Require(guardFilter.SubmitDrawPacket(makeUpperPerspDepthless(340.0F, 190.0F, 385.0F, 232.0F)), "guard load icon");
            Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "guard f upper");
            Require(guardFilter.SubmitDrawPacket(makeLowerRect(80.0F, 110.0F, 260.0F, 128.0F)), "guard lower text");
            Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "guard f lower");
            (void)queue.TakePendingBatch();
        }
        Require(!guardFilter.LowerSubtitleStripActive(),
                "RequireNoUpperOverlay must block SubtitleStrip while wide upper overlay is active");
        Require(guardFilter.Stats().RelocatedUpperHudDraws == 0U,
                "RequireLowerHudPresent must block bottom-right relocation when lower HUD is absent");

        // 2. No wide upper overlay (story scene): trailing glyph batch inside
        //    secondary slot [252..326, 104..173] must NOT satisfy HUD presence,
        //    must NOT break SubtitleStrip, and must NOT be lifted as HUD.
        for (int f = 0; f < 3; ++f) {
            Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "story upper");
            Require(guardFilter.SubmitDrawPacket(makeLowerRect(40.0F, 118.0F, 250.0F, 134.0F)), "story main text");
            Require(guardFilter.SubmitDrawPacket(makeLowerRect(254.0F, 118.0F, 276.0F, 134.0F)), "story trailing glyphs");
            Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "story lower");
            (void)queue.TakePendingBatch();
        }
        Require(guardFilter.LowerSubtitleStripActive(),
                "trailing subtitle glyphs inside secondary slot must not break SubtitleStrip");

        // 3. Gameplay HUD anchor counter arrives: SubtitleStrip exits cleanly,
        //    secondary slot starts lifting, and RequireLowerHudPresent unlocks.
        Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "play1 upper");
        Require(guardFilter.SubmitDrawPacket(makeLowerRect(260.0F, 4.0F, 316.0F, 28.0F)), "play1 anchor");
        Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "play1 lower");
        (void)queue.TakePendingBatch();
        Require(!guardFilter.LowerSubtitleStripActive(),
                "anchor HUD presence must immediately exit SubtitleStrip");
        Require(guardFilter.SubmitDrawPacket(makeUpperPerspDepthless(340.0F, 190.0F, 385.0F, 232.0F)), "play2 action");
        Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "play2 upper");
        Require(guardFilter.SubmitDrawPacket(makeLowerRect(260.0F, 110.0F, 318.0F, 168.0F)), "play2 secondary");
        Require(guardFilter.SubmitDrawPacket(makeLowerRect(260.0F, 4.0F, 316.0F, 28.0F)), "play2 anchor");
        Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "play2 lower");
        (void)queue.TakePendingBatch();
        Require(guardFilter.Stats().RelocatedUpperHudDraws == 1U,
                "RequireLowerHudPresent must relocate once lower HUD presence is active");

        // 4. OffscreenSlideMargin & LowerHudGraceFrames keep relocated widgets
        //    locked while sliding partly offscreen or across a brief lower HUD gap.
        upperReg.OffscreenSlideMargin = 64.0F;
        upperReg.LowerHudGraceFrames = 2U;
        guardFilter.SetUpperHudRegions(&upperReg, 1U);
        // Sliding up from bottom edge (bottom = 268 > 240) must still relocate.
        Require(guardFilter.SubmitDrawPacket(makeUpperPerspDepthless(340.0F, 224.0F, 385.0F, 268.0F)),
                "slide offscreen");
        Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "slide upper");
        // Drop lower HUD presence for 2 frames (within LowerHudGraceFrames=2).
        Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "grace lower 1");
        (void)queue.TakePendingBatch();
        Require(guardFilter.Stats().RelocatedUpperHudDraws == 2U,
                "OffscreenSlideMargin must keep sliding widget relocated past screen edge");
        Require(guardFilter.SubmitDrawPacket(makeUpperPerspDepthless(340.0F, 190.0F, 385.0F, 232.0F)),
                "grace draw 1");
        Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "grace upper 1");
        Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "grace lower 2");
        (void)queue.TakePendingBatch();
        Require(guardFilter.Stats().RelocatedUpperHudDraws == 3U,
                "LowerHudGraceFrames must keep widget relocated during brief lower HUD gap");
        // After 3 empty lower transfers (> LowerHudGraceFrames=2), RequireLowerHudPresent stops matching.
        Require(guardFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "grace lower 3");
        Require(guardFilter.SubmitDrawPacket(makeUpperPerspDepthless(340.0F, 190.0F, 385.0F, 232.0F)),
                "post-grace draw");
        Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "post-grace upper");
        (void)queue.TakePendingBatch();
        Require(guardFilter.Stats().RelocatedUpperHudDraws == 3U,
                "RequireLowerHudPresent must stop matching once LowerHudGraceFrames expires");

        // 4b. HideWithHud + RequireLowerHudPresent when mLowerHudSuppressed == true:
        //     - With SetHideHud(true) AND SetLowerHudSuppressed(true) (e.g. Pause, wipes,
        //       level-end while title overlay suppresses lower HUD), HideWithHud MUST still
        //       drop matching upper HUD regions instead of leaving raw counters stranded.
        //     - With SetHideHud(false) AND SetLowerHudSuppressed(true) (e.g. map/title),
        //       RequireLowerHudPresent must still block relocation/suppression.
        //     - With SetHideHud(true) AND SetLowerHudSuppressed(false) when lower HUD is
        //       genuinely absent past grace frames (e.g. title screen), RequireLowerHudPresent
        //       must NOT falsely drop non-gameplay elements.
        {
            CtrTitleProfile::UpperHudRegion hideReg = upperReg;
            hideReg.HideWithHud = true;
            hideReg.RequireLowerHudPresent = true;
            guardFilter.SetUpperHudRegions(&hideReg, 1U);

            // Case 1: genuinely absent lower HUD (not suppressed) + HideHud(true) -> keep!
            guardFilter.SetLowerHudSuppressed(false);
            guardFilter.SetHideHud(true);
            const uint64_t hiddenBefore = guardFilter.Stats().HiddenUpperHudDraws;
            Require(guardFilter.SubmitDrawPacket(makeUpperPerspDepthless(340.0F, 190.0F, 385.0F, 232.0F)),
                    "absent-lower hide-hud draw");
            Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "absent-lower upper");
            (void)queue.TakePendingBatch();
            Require(guardFilter.Stats().HiddenUpperHudDraws == hiddenBefore,
                    "RequireLowerHudPresent must NOT drop when lower HUD is genuinely absent (not suppressed)");

            // Case 2: overlay suppresses lower HUD + HideHud(false) -> keep (no relocate)!
            guardFilter.SetLowerHudSuppressed(true);
            guardFilter.SetHideHud(false);
            const uint64_t relocBefore = guardFilter.Stats().RelocatedUpperHudDraws;
            Require(guardFilter.SubmitDrawPacket(makeUpperPerspDepthless(340.0F, 190.0F, 385.0F, 232.0F)),
                    "suppressed-lower visible-hud draw");
            Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "suppressed-lower visible upper");
            (void)queue.TakePendingBatch();
            Require(guardFilter.Stats().RelocatedUpperHudDraws == relocBefore &&
                        guardFilter.Stats().HiddenUpperHudDraws == hiddenBefore,
                    "SetLowerHudSuppressed(true) without HideHud must neither relocate nor drop RequireLowerHudPresent");

            // Case 3: overlay suppresses lower HUD + HideHud(true) -> DROP cleanly!
            guardFilter.SetHideHud(true);
            Require(guardFilter.SubmitDrawPacket(makeUpperPerspDepthless(340.0F, 190.0F, 385.0F, 232.0F)),
                    "suppressed-lower hide-hud draw");
            Require(guardFilter.SubmitDisplayTransfer(upperXfer, &deferred), "suppressed-lower hide upper");
            (void)queue.TakePendingBatch();
            Require(guardFilter.Stats().HiddenUpperHudDraws == hiddenBefore + 1U,
                    "HideWithHud must drop matching upper HUD region even when mLowerHudSuppressed is true");

            guardFilter.SetHideHud(false);
            guardFilter.SetLowerHudSuppressed(false);
        }

        // 5. UpperDrawProbe gates RequireUpperProbeMask vs ExcludeUpperProbeMask.
        CtrWidescreenFilter probeFilter(queue, mem, kWide);
        CtrTitleProfile::UpperDrawProbe coinProbe{};
        coinProbe.SrcLeft = 270.0F; coinProbe.SrcTop = -64.0F;
        coinProbe.SrcRight = 404.0F; coinProbe.SrcBottom = 40.0F;
        coinProbe.RequiredTextureWidth = 16U; coinProbe.RequiredTextureHeight = 32U;
        probeFilter.SetUpperDrawProbes(&coinProbe, 1U);
        CtrTitleProfile::UpperHudRegion probeRegs[2]{};
        // Region 0: suppress when probe 0 (16x32 primary icon) is seen.
        probeRegs[0].SrcLeft = 270.0F; probeRegs[0].SrcTop = -64.0F;
        probeRegs[0].SrcRight = 404.0F; probeRegs[0].SrcBottom = 40.0F;
        probeRegs[0].Action = UpperHudAction::Suppress;
        probeRegs[0].RequireUpperProbeMask = 1U;
        // Region 1: relocate secondary currency when probe 0 is NOT seen.
        probeRegs[1].SrcLeft = 270.0F; probeRegs[1].SrcTop = -64.0F;
        probeRegs[1].SrcRight = 404.0F; probeRegs[1].SrcBottom = 40.0F;
        probeRegs[1].AnchorX = 394.0F; probeRegs[1].AnchorY = 8.0F;
        probeRegs[1].TargetX = 384.0F; probeRegs[1].TargetY = 62.0F;
        probeRegs[1].Scale = 0.68F; probeRegs[1].WideSide = 1.0F;
        probeRegs[1].ExcludeUpperProbeMask = 1U;
        probeFilter.SetUpperHudRegions(probeRegs, 2U);
        auto makeUpperTexBox = [&](float l, float t, float r, float b, uint16_t tw, uint16_t th) {
            auto pkt = makeUpperPerspDepthless(l, t, r, b);
            pkt.Registers[0x082U] = (static_cast<uint32_t>(tw) << 16U) | static_cast<uint32_t>(th);
            return pkt;
        };
        // Secondary currency (32x32 icon, probe 0 absent) -> relocated!
        Require(probeFilter.SubmitDrawPacket(makeUpperTexBox(300.0F, 6.0F, 332.0F, 38.0F, 32U, 32U)),
                "secondary icon");
        Require(probeFilter.SubmitDisplayTransfer(upperXfer, &deferred), "secondary xfer");
        Require(probeFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "secondary lower xfer");
        (void)queue.TakePendingBatch();
        Require(probeFilter.Stats().RelocatedUpperHudDraws == 1U &&
                    probeFilter.Stats().SuppressedUpperHudDraws == 0U,
                "ExcludeUpperProbeMask must relocate secondary counter when primary probe is absent");
        // Primary currency (16x32 icon, probe 0 hit) -> suppressed!
        Require(probeFilter.SubmitDrawPacket(makeUpperTexBox(300.0F, 6.0F, 316.0F, 38.0F, 16U, 32U)),
                "primary icon suppressed");
        Require(probeFilter.SubmitDisplayTransfer(upperXfer, &deferred), "primary xfer");
        Require(probeFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "primary lower xfer");
        (void)queue.TakePendingBatch();
        Require(probeFilter.Stats().SuppressedUpperHudDraws == 1U,
                "RequireUpperProbeMask must suppress primary counter when probe matches");

        // 5b. kMaxUpperDrawProbes supports up to 8 probes (indices 0..7, uint8_t bitmask),
        //     specifically verifying probe index 4 (bit 16U) and probe index 7 (bit 128U).
        {
            static_assert(CtrTitleProfile::kMaxUpperDrawProbes == 8U);
            CtrTitleProfile eightProfile{};
            for (uint8_t i = 0U; i < 9U; ++i) {
                CtrTitleProfile::UpperDrawProbe p{};
                p.SrcLeft = 0.0F; p.SrcTop = 0.0F;
                p.SrcRight = 400.0F; p.SrcBottom = 240.0F;
                p.RequiredTextureWidth = static_cast<uint16_t>(8U + i * 8U);
                p.RequiredTextureHeight = 16U;
                eightProfile.AddUpperDrawProbe(p);
            }
            Require(eightProfile.UpperDrawProbeCount == 8U &&
                        eightProfile.UpperDrawProbes[4].RequiredTextureWidth == 40U &&
                        eightProfile.UpperDrawProbes[7].RequiredTextureWidth == 64U,
                    "CtrTitleProfile::AddUpperDrawProbe must retain exactly 8 probes (indices 0..7)");

            CtrWidescreenFilter eightFilter(queue, mem, kWide);
            eightFilter.SetUpperDrawProbes(eightProfile.UpperDrawProbes.data(),
                                           eightProfile.UpperDrawProbeCount);
            CtrTitleProfile::UpperHudRegion gatedRegs[3]{};
            // Region 0: suppress when probe 4 (bit 16U, tex 40x16) is active.
            gatedRegs[0].SrcLeft = 0.0F; gatedRegs[0].SrcTop = 0.0F;
            gatedRegs[0].SrcRight = 400.0F; gatedRegs[0].SrcBottom = 240.0F;
            gatedRegs[0].Action = UpperHudAction::Suppress;
            gatedRegs[0].RequireUpperProbeMask = static_cast<uint8_t>(1U << 4U);
            // Region 1: suppress when probe 7 (bit 128U, tex 64x16) is active.
            gatedRegs[1].SrcLeft = 0.0F; gatedRegs[1].SrcTop = 0.0F;
            gatedRegs[1].SrcRight = 400.0F; gatedRegs[1].SrcBottom = 240.0F;
            gatedRegs[1].Action = UpperHudAction::Suppress;
            gatedRegs[1].RequireUpperProbeMask = static_cast<uint8_t>(1U << 7U);
            // Region 2: relocate when neither probe 4 nor probe 7 is active.
            gatedRegs[2].SrcLeft = 0.0F; gatedRegs[2].SrcTop = 0.0F;
            gatedRegs[2].SrcRight = 400.0F; gatedRegs[2].SrcBottom = 240.0F;
            gatedRegs[2].AnchorX = 390.0F; gatedRegs[2].AnchorY = 10.0F;
            gatedRegs[2].TargetX = 380.0F; gatedRegs[2].TargetY = 60.0F;
            gatedRegs[2].Scale = 0.70F; gatedRegs[2].WideSide = 1.0F;
            gatedRegs[2].ExcludeUpperProbeMask = static_cast<uint8_t>((1U << 4U) | (1U << 7U));
            eightFilter.SetUpperHudRegions(gatedRegs, 3U);

            // Probe 0 only (8x16, bit 1U) -> neither bit 4 nor bit 7 set -> relocated!
            Require(eightFilter.SubmitDrawPacket(makeUpperTexBox(300.0F, 6.0F, 332.0F, 22.0F, 8U, 16U)),
                    "probe 0 draw");
            Require(eightFilter.SubmitDisplayTransfer(upperXfer, &deferred), "probe 0 upper");
            Require(eightFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "probe 0 lower");
            (void)queue.TakePendingBatch();
            Require(eightFilter.Stats().RelocatedUpperHudDraws == 1U &&
                        eightFilter.Stats().SuppressedUpperHudDraws == 0U,
                    "ExcludeUpperProbeMask(bit4|bit7) must relocate when only probe 0 matches");

            // Probe 4 (40x16, bit 16U) -> Region 0 suppresses!
            Require(eightFilter.SubmitDrawPacket(makeUpperTexBox(300.0F, 6.0F, 340.0F, 22.0F, 40U, 16U)),
                    "probe 4 draw");
            Require(eightFilter.SubmitDisplayTransfer(upperXfer, &deferred), "probe 4 upper");
            Require(eightFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "probe 4 lower");
            (void)queue.TakePendingBatch();
            Require(eightFilter.Stats().SuppressedUpperHudDraws == 1U,
                    "RequireUpperProbeMask(16U) must trigger for probe index 4");

            // Clear previous-frame probe mask with an unrelated pass, then test probe 7 (64x16, bit 128U).
            Require(eightFilter.SubmitDisplayTransfer(upperXfer, &deferred), "clear probes upper");
            Require(eightFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "clear probes lower");
            (void)queue.TakePendingBatch();
            Require(eightFilter.SubmitDrawPacket(makeUpperTexBox(300.0F, 6.0F, 364.0F, 22.0F, 64U, 16U)),
                    "probe 7 draw");
            Require(eightFilter.SubmitDisplayTransfer(upperXfer, &deferred), "probe 7 upper");
            Require(eightFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "probe 7 lower");
            (void)queue.TakePendingBatch();
            Require(eightFilter.Stats().SuppressedUpperHudDraws == 2U,
                    "RequireUpperProbeMask(128U) must trigger for probe index 7");
        }

        // 6. LowerPopupTransform compacts oversized lower popup, clamps inside bounds,
        //    and reports exact Src/Dst rectangles for inverse touch mapping.
        CtrWidescreenFilter popFilter(queue, mem, kWide);
        CtrTitleProfile::LowerPopupTransform popCfg{};
        popCfg.Enabled = true;
        popCfg.ProbeMinWidth = 140.0F; popCfg.ProbeMaxWidth = 220.0F;
        popCfg.ProbeMinHeight = 36.0F; popCfg.ProbeMaxHeight = 70.0F;
        popCfg.Scale = 0.60F;
        popCfg.ClampLeft = 58.0F; popCfg.ClampTop = 10.0F;
        popCfg.ClampRight = 246.0F; popCfg.ClampBottom = 202.0F;
        popCfg.ActiveOnlyDuringCompose = false;
        popFilter.SetLowerPopupTransform(popCfg);
        Require(popFilter.SubmitDrawPacket(makeLowerRect(110.0F, 80.0F, 300.0F, 130.0F)), "popup bg");
        Require(popFilter.SubmitDrawPacket(makeLowerRect(120.0F, 90.0F, 150.0F, 120.0F)), "popup icon");
        Require(popFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "popup xfer");
        const auto popBatch = queue.TakePendingBatch();
        const auto popBounds = popFilter.LastLowerPopupBounds();
        Require(popBounds.Active && Near(popBounds.SrcLeft, 110.0F, 0.2F) &&
                    Near(popBounds.SrcRight, 300.0F, 0.2F) &&
                    Near(popBounds.DstRight - popBounds.DstLeft, 190.0F * 0.60F, 0.3F) &&
                    popBounds.DstRight <= 246.2F && popBounds.DstLeft >= 57.8F &&
                    popBatch.Draws.size() == 2U &&
                    Near(popBatch.Draws[0].State.Viewport.HalfWidth, 120.0F * 0.60F, 0.5F) &&
                    Near(popBatch.Draws[1].State.Viewport.HalfWidth, 120.0F * 0.60F, 0.5F),
                "LowerPopupTransform must scale container + child, clamp inside bounds, and export Src/Dst");

        // 6b. LowerPopupTransform with AnchorY = 0.0 keeps DstTop locked to SrcTop
        //     so a top-pointer popup stays directly beneath its pin instead of dropping away.
        CtrWidescreenFilter topPopFilter(queue, mem, kWide);
        popCfg.AnchorY = 0.0F;
        topPopFilter.SetLowerPopupTransform(popCfg);
        Require(topPopFilter.SubmitDrawPacket(makeLowerRect(110.0F, 80.0F, 300.0F, 130.0F)), "top popup bg");
        Require(topPopFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "top popup xfer");
        (void)queue.TakePendingBatch();
        const auto topPopBounds = topPopFilter.LastLowerPopupBounds();
        Require(topPopBounds.Active && Near(topPopBounds.DstTop, 80.0F, 0.2F) &&
                    Near(topPopBounds.DstBottom, 80.0F + 50.0F * 0.60F, 0.3F),
                "LowerPopupTransform with AnchorY=0 must anchor top edge to SrcTop");

        // 6c. AnchorProbeIndex locks horizontal tail fixed-point to marker X and auto-picks
        //     bottom-anchor when popup sits above marker, top-anchor when popup sits below marker.
        {
            auto makeLowerSprite = [&](float left, float top, float right, float bottom) {
                auto pkt = makeLowerRect(left, top, right, bottom);
                const float x0 = (240.0F - bottom) / 120.0F - 1.0F;
                const float x1 = (240.0F - top) / 120.0F - 1.0F;
                const float y0 = (320.0F - right) / 160.0F - 1.0F;
                const float y1 = (320.0F - left) / 160.0F - 1.0F;
                const float verts[24] = {
                    x0, y0, 0.0F, 1.0F, x1, y0, 0.0F, 1.0F, x1, y1, 0.0F, 1.0F,
                    x0, y0, 0.0F, 1.0F, x1, y1, 0.0F, 1.0F, x0, y1, 0.0F, 1.0F,
                };
                Require(memory.WriteBytes(
                            kGuestBase + kVertexOffset,
                            std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts), sizeof(verts))),
                        "write 6-vtx sprite");
                pkt.Registers[0x228U] = 6U;
                return pkt;
            };
            CtrWidescreenFilter pinFilter(queue, mem, kWide);
            CtrTitleProfile::LowerDrawProbe markerProbe{};
            markerProbe.MinWidth = 30.0F; markerProbe.MaxWidth = 42.0F;
            markerProbe.MinHeight = 60.0F; markerProbe.MaxHeight = 80.0F;
            pinFilter.SetLowerDrawProbes(&markerProbe, 1U);
            CtrTitleProfile::LowerPopupTransform pinPopCfg = popCfg;
            pinPopCfg.Scale = 0.56F;
            pinPopCfg.ClampLeft = 10.0F; pinPopCfg.ClampRight = 248.0F;
            pinPopCfg.AnchorProbeIndex = 0;
            pinFilter.SetLowerPopupTransform(pinPopCfg);
            // Popup ABOVE marker (marker at cx=192, cy=144; popup [69.5..242.5, 69..133]).
            Require(pinFilter.SubmitDrawPacket(makeLowerSprite(174.4F, 108.5F, 209.6F, 178.9F)), "marker bottom");
            Require(pinFilter.SubmitDrawPacket(makeLowerRect(69.5F, 69.0F, 242.5F, 133.0F)), "popup above");
            Require(pinFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "xfer above");
            (void)queue.TakePendingBatch();
            const auto aboveB = pinFilter.LastLowerPopupBounds();
            const float expectedLeft = 192.0F - (192.0F - 69.5F) * 0.56F;
            Require(aboveB.Active && Near(aboveB.DstLeft, expectedLeft, 0.4F) &&
                        Near(aboveB.DstBottom, 133.0F, 0.3F),
                    "AnchorProbeIndex must bottom-anchor and pin-lock X when popup is above marker");

            // Popup BELOW marker (marker at cx=192, cy=28; popup [69.5..242.5, 54..118]).
            Require(pinFilter.SubmitDrawPacket(makeLowerSprite(174.4F, -6.5F, 209.6F, 63.9F)), "marker top");
            Require(pinFilter.SubmitDrawPacket(makeLowerRect(69.5F, 54.0F, 242.5F, 118.0F)), "popup below");
            Require(pinFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "xfer below");
            (void)queue.TakePendingBatch();
            const auto belowB = pinFilter.LastLowerPopupBounds();
            Require(belowB.Active && Near(belowB.DstLeft, expectedLeft, 0.4F) &&
                        Near(belowB.DstTop, 54.0F, 0.3F),
                    "AnchorProbeIndex must top-anchor and pin-lock X when popup is below marker");
        }
    }

    // 14. Starboard-wide 3D depthless VFX rejection & AlignXWhenRegionMask:
    // Depthless perspective 3D world effects (matching the 3D scene camera
    // projection, using a pitched 3D camera wRow, having non-constant clip w,
    // or lying behind the camera with w < 0) and additive full-screen blooms
    // must NEVER trigger dim scrims, wide overlays, top/bottom dialogs, or
    // YieldToUpperUi suppression. Real stereo 2D UI overlays must still work.
    {
        CtrWidescreenFilter vfxFilter(queue, mem, kWide);
        CtrTitleProfile::UpperHudRegion upperHud{};
        upperHud.SrcLeft = 4.0F; upperHud.SrcTop = 180.0F;
        upperHud.SrcRight = 140.0F; upperHud.SrcBottom = 236.0F;
        upperHud.AnchorX = 8.0F; upperHud.AnchorY = 230.0F;
        upperHud.TargetX = 16.0F; upperHud.TargetY = 9.0F;
        upperHud.Scale = 0.75F; upperHud.WideSide = -1.0F;
        upperHud.SuppressDuringWideOverlay = true;
        upperHud.DialogReaction = HudDialogReaction::HideOnAnyDialog;
        vfxFilter.SetUpperHudRegions(&upperHud, 1U);

        CtrTitleProfile::LowerHudRegion lowerRegs[3]{};
        lowerRegs[0] = {250.0F, 0.0F, 326.0F, 35.0F, 76.0F, 36.0F, 0.0F, 0.0F,
                        320.0F, 2.0F, 384.0F, 40.5F, 0.65F, 1.0F, false, false, 0U, 0U,
                        HudDialogReaction::NudgeOnTopDialog, 0.0F, 168.0F, 1U, 9.0F};
        lowerRegs[1] = {252.0F, 36.0F, 326.0F, 107.0F, 74.0F, 72.0F, 0.0F, 0.0F,
                        317.5F, 42.0F, 384.0F, 9.0F, 0.48F, 1.0F, false, true, 1U, 0U,
                        HudDialogReaction::HideOnTopDialog};
        lowerRegs[1].CountsForHudPresence = false;
        lowerRegs[2] = {252.0F, 104.0F, 326.0F, 173.0F, 74.0F, 72.0F, 0.0F, 0.0F,
                        317.5F, 107.0F, 356.0F, 9.0F, 0.48F, 1.0F, false, true, 1U, 0U,
                        HudDialogReaction::HideOnTopDialog};
        lowerRegs[2].AlignXWhenRegionMask = static_cast<uint8_t>(1U << 1U);
        lowerRegs[2].AbsentTargetX = 384.0F;
        lowerRegs[2].CountsForHudPresence = false;
        vfxFilter.SetLowerHudRegions(lowerRegs, 3U, 1U);
        vfxFilter.SetLowerHudComposeEnabled(true);

        auto makeScene3d = [&](float left, float top, float right, float bottom, uint32_t depthColorMask) {
            const float minX = 1.0F - bottom / 120.0F;
            const float maxX = 1.0F - top / 120.0F;
            const float minY = 1.0F - right / 200.0F;
            const float maxY = 1.0F - left / 200.0F;
            auto pkt = makePacket(minX, minY, maxX, maxY, true, 400U, true);
            pkt.VertexShader.FloatUniforms[86] = {1.5F, 0.0F, 0.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[87] = {0.0F, 1.5F, 0.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[88] = {0.0F, 0.0F, -1.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -1.0F, 0.0F};
            const float verts[12] = {
                minX, minY, -1.5F, 1.0F,
                maxX, minY, -1.5F, 1.0F,
                maxX, maxY, -1.5F, 1.0F,
            };
            Require(memory.WriteBytes(kGuestBase + kVertexOffset,
                                      std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts), sizeof(verts))),
                    "write 3d scene verts");
            pkt.Registers[0x107U] = depthColorMask;
            pkt.Registers[0x100U] = 0x100U;
            pkt.Registers[0x101U] = 7U << 20U;
            return pkt;
        };

        Require(vfxFilter.SubmitDrawPacket(makeScene3d(80.0F, 80.0F, 320.0F, 180.0F, 0x1F01U)), "3d terrain");
        Require(vfxFilter.SubmitDrawPacket(makeScene3d(0.0F, 0.0F, 400.0F, 240.0F, 0x0F00U)), "3d depthless fullscreen barrier");
        Require(vfxFilter.SubmitDrawPacket(makeScene3d(30.0F, 10.0F, 370.0F, 110.0F, 0x0F00U)), "3d depthless top-band aura");
        {
            auto pitched = makeScene3d(30.0F, 10.0F, 370.0F, 110.0F, 0x0F00U);
            pitched.VertexShader.FloatUniforms[89] = {0.0F, 0.5F, -0.866F, 2.0F};
            Require(vfxFilter.SubmitDrawPacket(pitched), "3d pitched depthless particle");
        }
        {
            auto bloom = makeUpperOrthoRect(0.0F, 0.0F, 400.0F, 240.0F);
            bloom.Registers[0x100U] = 0x100U;
            bloom.Registers[0x101U] = 1U << 20U;
            Require(vfxFilter.SubmitDrawPacket(bloom), "additive fullscreen bloom");
        }
        {
            auto hud = makePacket(1.0F - 232.0F / 120.0F, 1.0F - 130.0F / 200.0F,
                                  1.0F - 190.0F / 120.0F, 1.0F - 10.0F / 200.0F, true, 400U, true);
            hud.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -0.001F, 1.0F};
            hud.Registers[0x107U] = 0x1F40U;
            Require(vfxFilter.SubmitDrawPacket(hud), "upper hud during 3d depthless vfx");
        }
        Require(vfxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "vfx upper1");
        Require(!vfxFilter.UpperTopDialogActive() && !vfxFilter.UpperBottomDialogActive() &&
                    !vfxFilter.UpperCenterModalActive(),
                "3D depthless VFX and additive blooms must never trip dialog/center-modal flags");
        Require(vfxFilter.Stats().RelocatedUpperHudDraws == 1U,
                "upper HUD must remain relocated when 3D depthless VFX cover the upper screen");
        Require(vfxFilter.SubmitDrawPacket(makeLowerRect(260.0F, 4.0F, 316.0F, 28.0F)), "lower currency");
        Require(vfxFilter.SubmitDrawPacket(makeLowerRect(258.0F, 108.0F, 316.0F, 168.0F)), "lower Y only");
        Require(vfxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "vfx lower1");
        (void)queue.TakePendingBatch();

        // Frame 2: composition active with X absent -> Y sits flush at AbsentTargetX=384.
        Require(vfxFilter.SubmitDrawPacket(makeScene3d(80.0F, 80.0F, 320.0F, 180.0F, 0x1F01U)), "vfx f2 3d");
        Require(vfxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "vfx f2 upper");
        Require(vfxFilter.SubmitMemoryFill(colorClear, &deferred), "vfx f2 lower clear");
        Require(vfxFilter.SubmitDrawPacket(makeLowerRect(260.0F, 4.0F, 316.0F, 28.0F)), "vfx f2 currency");
        Require(vfxFilter.SubmitDrawPacket(makeLowerRect(258.0F, 108.0F, 316.0F, 168.0F)), "vfx f2 Y absent-X");
        Require(vfxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "vfx f2 lower");
        const auto batchYOnly = queue.TakePendingBatch();
        Require(batchYOnly.Draws.size() == 3U, "vfx f2 composed draws");
        const int16_t yCornerWhenXAbsent = batchYOnly.Draws[2].State.Viewport.CornerY;

        // Frame 3: X present alongside Y -> Y shifts left to TargetX=356 while X sits at 384.
        Require(vfxFilter.SubmitDrawPacket(makeScene3d(80.0F, 80.0F, 320.0F, 180.0F, 0x1F01U)), "vfx f3 3d");
        Require(vfxFilter.SubmitDisplayTransfer(upperXfer, &deferred), "vfx f3 upper");
        Require(vfxFilter.SubmitMemoryFill(colorClear, &deferred), "vfx f3 lower clear");
        Require(vfxFilter.SubmitDrawPacket(makeLowerRect(260.0F, 4.0F, 316.0F, 28.0F)), "vfx f3 currency");
        Require(vfxFilter.SubmitDrawPacket(makeLowerRect(258.0F, 42.0F, 316.0F, 102.0F)), "vfx f3 X present");
        Require(vfxFilter.SubmitDrawPacket(makeLowerRect(258.0F, 108.0F, 316.0F, 168.0F)), "vfx f3 Y with X");
        Require(vfxFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "vfx f3 lower");
        const auto batchXY = queue.TakePendingBatch();
        Require(batchXY.Draws.size() == 4U, "vfx f3 composed draws");
        const int16_t xCorner = batchXY.Draws[2].State.Viewport.CornerY;
        const int16_t yCornerWhenXPresent = batchXY.Draws[3].State.Viewport.CornerY;
        Require(xCorner == yCornerWhenXAbsent && yCornerWhenXPresent > xCorner + 20,
                "Y slot must sit flush at 384 when X is absent and shift cleanly left of X (356) once X unlocks");

        // Fix 9: AlignXWhenUpperProbeMask shifts a lower HUD region to AbsentTargetX
        // whenever none of its upper probes matched on the current or previous pass
        // (e.g. flush top-right score when an upper-screen timer is absent).
        {
            CtrWidescreenFilter probeAlignFilter(queue, mem, kWide);
            CtrTitleProfile::UpperDrawProbe timerProbe{};
            timerProbe.SrcLeft = 320.0F; timerProbe.SrcTop = 0.0F;
            timerProbe.SrcRight = 400.0F; timerProbe.SrcBottom = 36.0F;
            timerProbe.MaxDrawWidth = 80.0F; timerProbe.MaxDrawHeight = 36.0F;
            timerProbe.DepthlessOnly = true;
            probeAlignFilter.SetUpperDrawProbes(&timerProbe, 1U);

            CtrTitleProfile::LowerHudRegion scoreReg{};
            scoreReg.SrcLeft = 220.0F; scoreReg.SrcTop = 0.0F;
            scoreReg.SrcRight = 320.0F; scoreReg.SrcBottom = 36.0F;
            scoreReg.MaxDrawWidth = 100.0F; scoreReg.MaxDrawHeight = 36.0F;
            scoreReg.AnchorX = 316.0F; scoreReg.AnchorY = 4.0F;
            scoreReg.TargetX = 330.0F; scoreReg.TargetY = 8.0F;
            scoreReg.AbsentTargetX = 388.0F;
            scoreReg.Scale = 0.75F; scoreReg.WideSide = 1.0F;
            scoreReg.AlignXWhenUpperProbeMask = 1U;
            probeAlignFilter.SetLowerHudRegions(&scoreReg, 1U, 1U);
            probeAlignFilter.SetLowerHudComposeEnabled(true);

            // Frame 1: learn shared lower pass, probe absent.
            Require(probeAlignFilter.SubmitDrawPacket(makeScene3d(80.0F, 80.0F, 320.0F, 180.0F, 0x1F01U)), "palign f1 3d");
            Require(probeAlignFilter.SubmitDisplayTransfer(upperXfer, &deferred), "palign f1 upper");
            Require(probeAlignFilter.SubmitDrawPacket(makeLowerRect(240.0F, 6.0F, 312.0F, 26.0F)), "palign f1 score");
            Require(probeAlignFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "palign f1 lower");
            (void)queue.TakePendingBatch();

            // Frame 2: timer probe absent -> score sits flush at AbsentTargetX=388.
            Require(probeAlignFilter.SubmitDrawPacket(makeScene3d(80.0F, 80.0F, 320.0F, 180.0F, 0x1F01U)), "palign f2 3d");
            Require(probeAlignFilter.SubmitDisplayTransfer(upperXfer, &deferred), "palign f2 upper");
            Require(probeAlignFilter.SubmitMemoryFill(colorClear, &deferred), "palign f2 clear");
            Require(probeAlignFilter.SubmitDrawPacket(makeLowerRect(240.0F, 6.0F, 312.0F, 26.0F)), "palign f2 score");
            Require(probeAlignFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "palign f2 lower");
            const auto absentBatch = queue.TakePendingBatch();
            Require(absentBatch.Draws.size() == 2U, "palign f2 draws");
            const int16_t scoreCornerAbsent = absentBatch.Draws[1].State.Viewport.CornerY;

            // Frame 3: upper timer probe matches -> score shifts left to TargetX=330.
            Require(probeAlignFilter.SubmitDrawPacket(makeScene3d(80.0F, 80.0F, 320.0F, 180.0F, 0x1F01U)), "palign f3 3d");
            Require(probeAlignFilter.SubmitDrawPacket(makeUpperOrthoRect(332.0F, 4.0F, 392.0F, 28.0F)), "palign f3 timer");
            Require(probeAlignFilter.SubmitDisplayTransfer(upperXfer, &deferred), "palign f3 upper");
            Require(probeAlignFilter.SubmitMemoryFill(colorClear, &deferred), "palign f3 clear");
            Require(probeAlignFilter.SubmitDrawPacket(makeLowerRect(240.0F, 6.0F, 312.0F, 26.0F)), "palign f3 score");
            Require(probeAlignFilter.SubmitDisplayTransfer(lowerXfer, &deferred), "palign f3 lower");
            const auto presentBatch = queue.TakePendingBatch();
            Require(presentBatch.Draws.size() == 3U, "palign f3 draws");
            const int16_t scoreCornerPresent = presentBatch.Draws[2].State.Viewport.CornerY;
            Require(scoreCornerPresent > scoreCornerAbsent + 40,
                    "AlignXWhenUpperProbeMask must place score flush right (388) when timer absent and shift left (330) when timer present");
        }
    }

    // 15. Title-gated depth-tested ortho widening (WidenDepthTestedOrthoDraws)
    //     and wideFactor == 1.0F filter operation (single-screen HUD without 16:9).
    {
        // (a) Default (WidenDepthTestedOrthoDraws=false): depth-tested fullscreen ortho
        //     quad takes the 2D stretch path and does not set SawUpper3dSceneDraw.
        CtrWidescreenFilter defaultFilter(queue, mem, kWide);
        auto depthOrthoFull = makeUpperOrthoRect(0.0F, 0.0F, 400.0F, 240.0F);
        depthOrthoFull.Registers[0x107U] = 0x1F01U; // depth test enabled + RGBA write
        Require(defaultFilter.SubmitDrawPacket(depthOrthoFull), "default depth-tested ortho");
        const auto defaultBatch = queue.TakePendingBatch();
        Require(defaultBatch.Draws.size() == 1U &&
                    defaultBatch.Draws[0].State.Viewport.WidePlacement == 1U &&
                    defaultFilter.Stats().UpperOrthoStretchedDraws == 1U &&
                    defaultFilter.Stats().UpperPerspectiveDraws == 0U &&
                    !defaultFilter.SawUpper3dSceneDraw(),
                "WidenDepthTestedOrthoDraws=false must keep depth-tested fullscreen ortho on 2D stretch path");

        // (b) Opt-in (WidenDepthTestedOrthoDraws=true, wideFactor > 1.0F): depth-tested
        //     ortho world draw widens projection row 1 by 1/wideFactor and sets SawUpper3dSceneDraw.
        CtrWidescreenFilter sideFilter(queue, mem, kWide);
        sideFilter.SetWidenDepthTestedOrthoDraws(true);
        auto depthOrthoWorld = makeUpperOrthoRect(40.0F, 20.0F, 360.0F, 220.0F);
        depthOrthoWorld.Registers[0x107U] = 0x1F01U;
        Require(sideFilter.SubmitDrawPacket(depthOrthoWorld), "side-scroller depth-tested ortho world");
        const auto sideBatch = queue.TakePendingBatch();
        Require(sideBatch.Draws.size() == 1U &&
                    sideBatch.Draws[0].State.Viewport.WidePlacement == 1U &&
                    Near(sideBatch.Draws[0].Packet.VertexShader.FloatUniforms[87][1], 1.0F / kWide, 1e-4F) &&
                    sideFilter.Stats().UpperPerspectiveDraws == 1U &&
                    sideFilter.SawUpper3dSceneDraw(),
                "WidenDepthTestedOrthoDraws=true must widen depth-tested ortho draws and mark 3D scene seen");

        // (c) wideFactor == 1.0F (config/widescreen=0): never emits widescreen placement
        //     override, while still setting SawUpper3dSceneDraw for depth-tested ortho world.
        CtrWidescreenFilter narrowFilter(queue, mem, 1.0F);
        narrowFilter.SetWidenDepthTestedOrthoDraws(true);
        Require(narrowFilter.SubmitDrawPacket(depthOrthoWorld), "wide=1.0 depth-tested ortho");
        const auto narrowBatch = queue.TakePendingBatch();
        Require(narrowBatch.Draws.size() == 1U &&
                    narrowBatch.Draws[0].State.Viewport.WidePlacement == 0U &&
                    Near(narrowBatch.Draws[0].Packet.VertexShader.FloatUniforms[87][1], 1.0F, 1e-4F) &&
                    narrowFilter.SawUpper3dSceneDraw(),
                "wideFactor=1.0 must skip widescreen overrides while tracking upper world draws");
    }

    // 16. LowerHudRegion::IgnoreLowerDimOverlay, LastMatchedLowerHudMask,
    //     LastLowerHudComposedActive, and TitleHooks::EnableRuntimeVertexBoolSpec default.
    {
        Require(!StarboardCtr::TitleHooks{}.EnableRuntimeVertexBoolSpec,
                "TitleHooks::EnableRuntimeVertexBoolSpec must default to false");

        auto makeLowerDimQuad = [&]() {
            auto pkt = makeLowerRect(0.0F, 0.0F, 320.0F, 240.0F);
            pkt.Registers[0x080U] = 0U; // untextured fullscreen dim scrim
            pkt.Registers[0x100U] = 0x0100U;
            pkt.Registers[0x101U] = (13U << 20U) | (12U << 16U); // dstRgb=OneMinusConstantAlpha
            pkt.Registers[0x103U] = 0x80000000U;                 // constA ~0.502
            return pkt;
        };

        // (a) Mixed regions: Region 0 (IgnoreLowerDimOverlay=false) + Region 1 (IgnoreLowerDimOverlay=true).
        CtrWidescreenFilter dimFilter(queue, mem, kWide);
        CtrTitleProfile::LowerHudRegion dimRegs[2]{};
        dimRegs[0].SrcLeft = 10.0F; dimRegs[0].SrcTop = 10.0F;
        dimRegs[0].SrcRight = 100.0F; dimRegs[0].SrcBottom = 50.0F;
        dimRegs[0].MaxDrawWidth = 100.0F; dimRegs[0].MaxDrawHeight = 50.0F;
        dimRegs[0].AnchorX = 10.0F; dimRegs[0].AnchorY = 10.0F;
        dimRegs[0].TargetX = 12.0F; dimRegs[0].TargetY = 12.0F;
        dimRegs[0].Scale = 0.5F; dimRegs[0].WideSide = -1.0F;
        dimRegs[0].IgnoreLowerDimOverlay = false;

        dimRegs[1].SrcLeft = 40.0F; dimRegs[1].SrcTop = 180.0F;
        dimRegs[1].SrcRight = 280.0F; dimRegs[1].SrcBottom = 236.0F;
        dimRegs[1].MaxDrawWidth = 250.0F; dimRegs[1].MaxDrawHeight = 64.0F;
        dimRegs[1].AnchorX = 160.0F; dimRegs[1].AnchorY = 236.0F;
        dimRegs[1].TargetX = 200.0F; dimRegs[1].TargetY = 236.0F;
        dimRegs[1].Scale = 0.5F; dimRegs[1].WideSide = 0.0F;
        dimRegs[1].IgnoreLowerDimOverlay = true;

        dimFilter.SetLowerHudRegions(dimRegs, 2U, 0U);
        dimFilter.SetLowerHudSuppressOnLowerDimOverlay(true);
        dimFilter.SetLowerHudComposeEnabled(true);

        const auto runDimFrame = [&](bool drawReg0, bool drawReg1, bool drawDim, const char* label) {
            Require(dimFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), label);
            Require(dimFilter.SubmitDisplayTransfer(upperXfer, &deferred), label);
            Require(dimFilter.SubmitMemoryFill(colorClear, &deferred), label);
            if (drawReg0) {
                Require(dimFilter.SubmitDrawPacket(makeLowerRect(16.0F, 14.0F, 92.0F, 44.0F)), label);
            }
            if (drawReg1) {
                Require(dimFilter.SubmitDrawPacket(makeLowerRect(60.0F, 190.0F, 260.0F, 230.0F)), label);
            }
            if (drawDim) {
                Require(dimFilter.SubmitDrawPacket(makeLowerDimQuad()), label);
            }
            Require(dimFilter.SubmitDisplayTransfer(lowerXfer, &deferred), label);
            (void)queue.TakePendingBatch();
        };

        // Calibrate + first composed normal frame: both regions lift.
        runDimFrame(true, true, false, "dim cal");
        const uint64_t beforeNormal = dimFilter.Stats().LiftedLowerHudDraws;
        runDimFrame(true, true, false, "dim normal");
        Require(dimFilter.LastLowerHudComposedActive() &&
                    dimFilter.LastMatchedLowerHudMask() == 0x03U &&
                    dimFilter.Stats().LiftedLowerHudDraws == beforeNormal + 2U,
                "normal frame must compose and lift both Region 0 and Region 1");

        // Dim overlay appears: latches mLastLowerDimOverlaySeen.
        runDimFrame(true, true, true, "dim latch");
        // Subsequent consecutive frames with dim overlay must keep composing ONLY Region 1
        // (IgnoreLowerDimOverlay=true) and suppress Region 0 (IgnoreLowerDimOverlay=false).
        for (int f = 0; f < 3; ++f) {
            const uint64_t before = dimFilter.Stats().LiftedLowerHudDraws;
            runDimFrame(true, true, true, "dim filtered");
            Require(dimFilter.LastLowerHudComposedActive() &&
                        dimFilter.LastMatchedLowerHudMask() == 0x02U &&
                        dimFilter.Stats().LiftedLowerHudDraws == before + 1U,
                    "IgnoreLowerDimOverlay=true region must stay lifted during lower dim overlay while non-ignored region is skipped");
        }

        // Consecutive frames with ONLY Region 0 + dim overlay must keep Region 0 suppressed
        // without alternating every other frame.
        for (int f = 0; f < 3; ++f) {
            const uint64_t before = dimFilter.Stats().LiftedLowerHudDraws;
            runDimFrame(true, false, true, "dim reg0 only");
            Require(dimFilter.LastLowerHudComposedActive() &&
                        dimFilter.LastMatchedLowerHudMask() == 0x00U &&
                        dimFilter.Stats().LiftedLowerHudDraws == before,
                    "dim overlay persistence must suppress non-ignored Region 0 across consecutive frames without flicker");
        }

        // Once dim overlay clears, next frame restores both Region 0 and Region 1.
        runDimFrame(true, true, false, "dim clear 1");
        const uint64_t beforeRestore = dimFilter.Stats().LiftedLowerHudDraws;
        runDimFrame(true, true, false, "dim clear 2");
        Require(dimFilter.LastLowerHudComposedActive() &&
                    dimFilter.LastMatchedLowerHudMask() == 0x03U &&
                    dimFilter.Stats().LiftedLowerHudDraws == beforeRestore + 2U,
                "clearing dim overlay must restore lifting for both Region 0 and Region 1");

        // SetLowerHudSuppressed(true) immediately clears LastLowerHudComposedActive.
        dimFilter.SetLowerHudSuppressed(true);
        Require(!dimFilter.LastLowerHudComposedActive(),
                "SetLowerHudSuppressed(true) must clear LastLowerHudComposedActive");
        dimFilter.SetLowerHudSuppressed(false);

        // SetLowerHudComposeEnabled(false) keeps LastLowerHudComposedActive false on subsequent pass.
        dimFilter.SetLowerHudComposeEnabled(false);
        runDimFrame(true, true, false, "dim compose off");
        Require(!dimFilter.LastLowerHudComposedActive(),
                "LastLowerHudComposedActive must be false when LowerHudComposeEnabled is false");

        // (b) Legacy behavior when NO region sets IgnoreLowerDimOverlay=true:
        //     lower dim overlay blocks compose completely (LastLowerHudComposedActive == false).
        CtrWidescreenFilter legacyDimFilter(queue, mem, kWide);
        legacyDimFilter.SetLowerHudRegions(&dimRegs[0], 1U, 0U);
        legacyDimFilter.SetLowerHudSuppressOnLowerDimOverlay(true);
        legacyDimFilter.SetLowerHudComposeEnabled(true);
        const auto runLegacyDim = [&](bool drawDim, const char* label) {
            Require(legacyDimFilter.SubmitDrawPacket(makePacket(-0.5F, -0.5F, 0.5F, 0.5F, true, 400U, true)), label);
            Require(legacyDimFilter.SubmitDisplayTransfer(upperXfer, &deferred), label);
            Require(legacyDimFilter.SubmitMemoryFill(colorClear, &deferred), label);
            Require(legacyDimFilter.SubmitDrawPacket(makeLowerRect(16.0F, 14.0F, 92.0F, 44.0F)), label);
            if (drawDim) {
                Require(legacyDimFilter.SubmitDrawPacket(makeLowerDimQuad()), label);
            }
            Require(legacyDimFilter.SubmitDisplayTransfer(lowerXfer, &deferred), label);
            (void)queue.TakePendingBatch();
        };
        runLegacyDim(false, "legacy dim cal");
        runLegacyDim(false, "legacy dim normal");
        Require(legacyDimFilter.LastLowerHudComposedActive() &&
                    legacyDimFilter.LastMatchedLowerHudMask() == 0x01U,
                "legacy filter must compose normally before lower dim overlay");
        runLegacyDim(true, "legacy dim latch");
        const uint64_t legacyBefore = legacyDimFilter.Stats().LiftedLowerHudDraws;
        runLegacyDim(true, "legacy dim active");
        Require(!legacyDimFilter.LastLowerHudComposedActive() &&
                    legacyDimFilter.Stats().LiftedLowerHudDraws == legacyBefore,
                "without IgnoreLowerDimOverlay, lower dim overlay must block compose completely");
    }
}

void TestMapRevealWipeAndFileSelectFade() {
    gSection = "map reveal 8x64 wipe and file select white fade";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);

    // 1. World map reveal wipe: while the 8x64 vertical white wipe layer is
    // present on the lower pass of a new world, relocated map pieces and hints
    // must stay hidden (not drawn on top of the white wipe), and once the
    // layer disappears the 10-step appear ramp starts cleanly from step 0.
    FrameSpec menu;
    menu.LowerSprites = kMenuSprites;
    FeedFrame(stream, menu, 0U);
    (void)fixture.Queue->TakePendingBatch();
    FeedFrame(stream, menu, 1U);
    (void)fixture.Queue->TakePendingBatch();

    const std::vector<Sm3dlPicaDrawPacket> mapLower{
        MakeDraw(Backdrop, Pass::Lower),
        MakeDraw(MapPanel, Pass::Lower),
        MakeColoredDraw(MapTab, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
        MakeColoredDraw(MapStop, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
    };
    std::vector<Sm3dlPicaDrawPacket> mapWithWipe = mapLower;
    mapWithWipe.push_back(MakeColoredDraw(Backdrop, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}, 8U, 64U));

    // Frame 2 transitions into Map with the 8x64 wipe present.
    FeedCustomLowerFrame(stream, mapWithWipe, 2U);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Map, "map pass with wipe was not classified as Map");

    // Frames 3..5: while the 8x64 wipe stays present, both map pieces stay
    // hidden (only the 2 upper draws are queued) and HintStrength stays 0.
    for (unsigned frame = 3U; frame <= 5U; ++frame) {
        FeedCustomLowerFrame(stream, mapWithWipe, frame);
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 2U, "map pieces leaked over the 8x64 vertical white reveal wipe");
        Require(Near(composer.HintStrength(), 0.0F, 1.0e-4F) && !composer.MapSettled(),
                "hints or MapSettled activated during the 8x64 reveal wipe");
    }

    // Frame 6: wipe disappears (applied flag still holds this frame clean).
    FeedCustomLowerFrame(stream, mapLower, 6U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 2U, "map pieces popped early on the wipe's exit frame");
    }
    // Frame 7: appear ramp starts smoothly at step 0 (1/11).
    FeedCustomLowerFrame(stream, mapLower, 7U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 4U && Near(composer.HintStrength(), 1.0F / 11.0F, 1.0e-4F) &&
                    Near(batch.Draws[2].Packet.VertexShader.FloatUniforms[3][3], 1.0F / 11.0F, 1.0e-4F),
                "map appear ramp did not start cleanly at 1/11 after reveal wipe cleared");
    }

    // 2. FileSelect white fade layer drawn before the back button and cursor
    // corner brackets: both pre-layer rows and post-layer back/cursor pieces
    // must inherit the white fade, and non-alpha-scalable pieces must stay
    // hidden while fade > 0.15 instead of snapping in at fade = 0.45.
    const auto makeFileSelectFrame = [&](float whiteFadeAlpha, bool includeUnfadedBracket) {
        std::vector<Sm3dlPicaDrawPacket> draws{
            MakeDraw(Backdrop, Pass::Lower),
            MakeColoredDraw(FileRowA, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
            MakeColoredDraw(FileRowB, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
            MakeColoredDraw(FileRowC, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
            MakeColoredDraw(Backdrop, Pass::Lower, {1.0F, 1.0F, 1.0F, whiteFadeAlpha}, 8U, 8U),
            MakeColoredDraw(FileBackButton, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
        };
        if (includeUnfadedBracket) {
            // MakeDraw emits no vertex alpha semantic -> AlphaColorComponents returns nullopt.
            draws.push_back(MakeDraw(FileRowC, Pass::Lower));
        }
        return draws;
    };
    FeedCustomLowerFrame(stream, makeFileSelectFrame(0.45F, true), 8U);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::FileSelect, "file select frame was not classified");

    // Frame 9 (applied white fade = 0.45): FileRowA/B/C and post-layer
    // FileBackButton all scale to 0.55; non-scalable bracket stays hidden.
    FeedCustomLowerFrame(stream, makeFileSelectFrame(0.45F, true), 9U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        // 2 upper draws + FileRowA + FileRowB + FileRowC + FileBackButton = 6 (bracket hidden).
        Require(batch.Draws.size() == 6U,
                "non-scalable FileSelect bracket popped in at fade=0.45 or post-layer back button was dropped");
        Require(Near(batch.Draws[2].Packet.VertexShader.FloatUniforms[3][3], 0.55F, 1.0e-4F) &&
                    Near(batch.Draws[5].Packet.VertexShader.FloatUniforms[3][3], 0.55F, 1.0e-4F),
                "FileSelect post-layer back button did not inherit the white fade alpha");
    }

    // Frame 10 -> 11 (applied white fade = 0.10 <= 0.15): non-scalable bracket now appears.
    FeedCustomLowerFrame(stream, makeFileSelectFrame(0.10F, true), 10U);
    (void)fixture.Queue->TakePendingBatch();
    FeedCustomLowerFrame(stream, makeFileSelectFrame(0.10F, true), 11U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 7U, "non-scalable FileSelect piece stayed hidden after fade dropped to 0.10");
    }
}

void TestCourseScopeOverlaySuppressesHud() {
    gSection = "course scope overlay smoothly hides, holds on exit, and restores lower HUD + 3D item";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);

    auto makeUpperSprite = [](Rect rect, uint16_t texW, uint16_t texH) {
        Sm3dlPicaDrawPacket packet = MakeDraw(UpperQuad, Pass::Upper);
        const float lx = rect.Left * (320.0F / 400.0F);
        const float rx = rect.Right * (320.0F / 400.0F);
        packet.VertexShader.FloatUniforms[kSpriteUniformBase + UpperQuad] = {
            lx, rect.Top, rx - lx, rect.Bottom - rect.Top};
        packet.Registers[0x082U] = (uint32_t{texW} << 16U) | uint32_t{texH};
        return packet;
    };
    auto feedCourseWith3dItem = [&](bool withScope, uint32_t frameIdx) {
        stream.Fill();
        stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        if (withScope) {
            stream.Draw(makeUpperSprite({12.0F, 12.0F, 68.0F, 68.0F}, 64U, 64U));   // GuideGyro PicDS (hidden)
            stream.Draw(makeUpperSprite({32.0F, 0.0F, 48.0F, 16.0F}, 8U, 16U));     // GuideGyro PicArrowT (hidden)
            stream.Draw(makeUpperSprite({-6.0F, -33.0F, 306.0F, 274.0F}, 64U, 64U)); // PicFilterL (kept, sets scope)
        } else {
            stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        }
        stream.Interrupt();
        stream.Transfer(kColorOffset, kLeftFramebufferOffsets[frameIdx & 1U], kUpperTransferSize);
        stream.Fill();
        stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        stream.Interrupt();
        stream.Transfer(kColorOffset, kRightFramebufferOffsets[frameIdx & 1U], kUpperTransferSize);
        stream.Fill();
        for (const uint32_t sprite : kCourseSprites) stream.Draw(MakeDraw(sprite, Pass::Lower));
        // Upper-sized lower draw representing the 3D stored reserve item model.
        stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        stream.Interrupt();
        stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
    };

    // Frames 0..1: learn Course scene and capture resting HUD viewport corners.
    feedCourseWith3dItem(false, 0U);
    (void)fixture.Queue->TakePendingBatch();
    feedCourseWith3dItem(false, 1U);
    const auto baselineBatch = fixture.Queue->TakePendingBatch();
    // 2 upper draws + 3 lower HUD draws (StarMedals, Lives, ReserveBox) + 1 3D stored item = 6 draws.
    Require(baselineBatch.Draws.size() == 6U && !composer.ScopeOverlayShown() &&
                Near(composer.ScopeHudHideProgress(), 0.0F, 1e-4F),
            "baseline course frame did not show lower HUD + 3D reserve item");
    const int16_t baseStarMedalsX = baselineBatch.Draws[2].State.Viewport.CornerX;
    const int16_t baseLivesX = baselineBatch.Draws[3].State.Viewport.CornerX;
    const int16_t baseReserveRingX = baselineBatch.Draws[4].State.Viewport.CornerX;
    const int16_t baseReserveModelX = baselineBatch.Draws[5].State.Viewport.CornerX;

    // Entry frames 2..6: GuideGyro is suppressed immediately on frame 2, while
    // relocated Course HUD (Lives, Star Medals, Reserve Ring, 3D Item) slides
    // smoothly off-edge over 5 guest frames before dropping at progress >= 0.99.
    int16_t prevStarMedalsX = baseStarMedalsX;
    int16_t prevLivesX = baseLivesX;
    int16_t prevReserveRingX = baseReserveRingX;
    int16_t prevReserveModelX = baseReserveModelX;
    uint32_t frameIdx = 2U;
    for (int step = 0; step < 4; ++step, ++frameIdx) {
        feedCourseWith3dItem(true, frameIdx);
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(composer.ScopeOverlayShown(), "ScopeOverlayShown did not stay true during telescope entry");
        // UpperQuad + PicFilterL (GuideGyro hidden immediately) + 4 sliding lower HUD draws = 6 draws.
        Require(batch.Draws.size() == 6U,
                "unexpected draw count during telescope entry slide (" + std::to_string(batch.Draws.size()) + ")");
        const int16_t starX = batch.Draws[2].State.Viewport.CornerX;
        const int16_t livesX = batch.Draws[3].State.Viewport.CornerX;
        const int16_t ringX = batch.Draws[4].State.Viewport.CornerX;
        const int16_t modelX = batch.Draws[5].State.Viewport.CornerX;
        // Smaller TargetY (sliding up) -> larger target CornerX; larger TargetY (sliding down) -> smaller CornerX.
        Require(starX > prevStarMedalsX && livesX > prevLivesX,
                "top Course HUD did not slide smoothly upward on telescope entry");
        Require(ringX < prevReserveRingX && modelX < prevReserveModelX,
                "Reserve Item (2D ring + 3D model) did not slide smoothly downward on telescope entry");
        prevStarMedalsX = starX;
        prevLivesX = livesX;
        prevReserveRingX = ringX;
        prevReserveModelX = modelX;
    }

    // 5th telescope frame: progress reaches 1.0 -> all Course lower HUD + 3D item draws drop cleanly.
    feedCourseWith3dItem(true, frameIdx++);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(composer.ScopeOverlayShown() && composer.ScopeHudHideProgress() >= 0.99F,
                "telescope HUD did not reach fully hidden progress on 5th entry frame");
        Require(batch.Draws.size() == 2U,
                "tucked telescope frame leaked GuideGyro or Course lower HUD (" +
                    std::to_string(batch.Draws.size()) + " draws)");
    }

    // Exit hold (3 guest frames): ScopeOverlayShown becomes false immediately,
    // yet Star Medals / Lives / Reserve Item stay tucked while the binocular
    // vignette finishes exiting so they never overlap the scope mask or pop in
    // ahead of SM3DL's native Timer!
    for (int hold = 0; hold < 3; ++hold, ++frameIdx) {
        feedCourseWith3dItem(false, frameIdx);
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(!composer.ScopeOverlayShown(), "ScopeOverlayShown stayed true after telescope closed");
        Require(batch.Draws.size() == 2U,
                "Course lower HUD popped in prematurely during telescope exit hold frame " +
                    std::to_string(hold));
    }

    // Exit slide (6 guest frames): relocated Course HUD reappears off-edge and
    // glides monotonically back to exact resting positions.
    prevStarMedalsX = 32767;
    prevLivesX = 32767;
    prevReserveRingX = -32768;
    prevReserveModelX = -32768;
    for (int exitStep = 0; exitStep < 6; ++exitStep, ++frameIdx) {
        feedCourseWith3dItem(false, frameIdx);
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 6U,
                "Course lower HUD + 3D item did not reappear on telescope exit slide step " +
                    std::to_string(exitStep));
        const int16_t starX = batch.Draws[2].State.Viewport.CornerX;
        const int16_t livesX = batch.Draws[3].State.Viewport.CornerX;
        const int16_t ringX = batch.Draws[4].State.Viewport.CornerX;
        const int16_t modelX = batch.Draws[5].State.Viewport.CornerX;
        Require(starX <= prevStarMedalsX && livesX <= prevLivesX &&
                    starX >= baseStarMedalsX && livesX >= baseLivesX,
                "top Course HUD did not slide monotonically back down on telescope exit");
        Require(ringX >= prevReserveRingX && modelX >= prevReserveModelX &&
                    ringX <= baseReserveRingX && modelX <= baseReserveModelX,
                "Reserve Item (2D + 3D) did not slide monotonically back up on telescope exit");
        prevStarMedalsX = starX;
        prevLivesX = livesX;
        prevReserveRingX = ringX;
        prevReserveModelX = modelX;
    }
    Require(Near(composer.ScopeHudHideProgress(), 0.0F, 1e-4F) &&
                prevStarMedalsX == baseStarMedalsX && prevLivesX == baseLivesX &&
                prevReserveRingX == baseReserveRingX && prevReserveModelX == baseReserveModelX,
            "Course HUD did not return to exact resting coordinates after telescope exit slide");

    // Leaving Course (e.g. Pause) while tucked must immediately reset scope hide progress.
    for (int i = 0; i < 5; ++i, ++frameIdx) {
        feedCourseWith3dItem(true, frameIdx);
        (void)fixture.Queue->TakePendingBatch();
    }
    Require(composer.ScopeHudHideProgress() >= 0.99F, "expected tucked scope state before Pause transition");
    FrameSpec pause;
    pause.LowerSprites = kPauseSprites;
    FeedFrame(stream, pause, frameIdx++);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Pause &&
                Near(composer.ScopeHudHideProgress(), 0.0F, 1e-4F),
            "leaving Course to Pause did not reset binocular HUD hide progress");
}

void TestFrameCaptureNeverArmsDialogOrCoversUpperWipes() {
    gSection = "frame capture never arms Dialog or covers StageStartInfo/CounterMarioInfo";
    setenv("SM3DL_FADE_CAPTURE", "1", 1);
    SetCtrSingleScreenFadeCapture(true);
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);

    // Warm up composer composition state (2 frames of Course).
    FrameSpec course;
    course.LowerSprites = kCourseSprites;
    FeedFrame(stream, course, 0U);
    (void)fixture.Queue->TakePendingBatch();
    FeedFrame(stream, course, 1U);
    (void)fixture.Queue->TakePendingBatch();

    // Frame 2: transition frame with 256x512 frame capture + a single stray
    // non-reserve HUD element (no ReserveRing). Previously IsCtrLowerScreenDimOverlay
    // matched frameCapture, classifying this frame as Dialog and latching
    // mFileSelectFade = true across Unknown!
    const std::vector<Sm3dlPicaDrawPacket> capturePlusStray{
        MakeFrameCaptureCopyDraw(),
        MakeDraw(Lives, Pass::Lower),
    };
    FeedCustomLowerFrame(stream, capturePlusStray, 2U);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() != CtrSingleScreenScene::Dialog,
            "transition frame with frameCapture + stray HUD was misclassified as Dialog");

    // Frame 3: Unknown yellow level-entry card (frameCapture + solid yellow
    // WipeCurtainD). Both lower draws must stay hidden so upper StageStartInfo
    // ("WORLD X-X / Mario xN") stays visible.
    const std::vector<Sm3dlPicaDrawPacket> yellowCardLower{
        MakeFrameCaptureCopyDraw(),
        MakeColoredDraw(Backdrop, Pass::Lower, {1.0F, 0.90F, 0.0F, 1.0F}, 8U, 8U),
    };
    FeedCustomLowerFrame(stream, yellowCardLower, 3U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 2U,
                "yellow level-entry lower wipe covered upper StageStartInfo card");
    }

    // Frame 4: Unknown black death lives screen (frameCapture + solid black
    // WipeFadeBlackD). Both lower draws must stay hidden so upper CounterMarioInfo
    // ("Mario xN") stays visible.
    const std::vector<Sm3dlPicaDrawPacket> blackDeathLower{
        MakeFrameCaptureCopyDraw(),
        MakeColoredDraw(Backdrop, Pass::Lower, {0.0F, 0.0F, 0.0F, 1.0F}, 8U, 8U),
    };
    FeedCustomLowerFrame(stream, blackDeathLower, 4U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 2U,
                "black death lower wipe covered upper CounterMarioInfo lives counter");
    }

    // Even if genuinely transitioning from FileSelect -> non-white black wipe,
    // the non-white AfterFrameCapture layer must disarm mFileSelectFade and hide.
    const std::vector<Sm3dlPicaDrawPacket> fileSelectLower{
        MakeDraw(Backdrop, Pass::Lower),
        MakeDraw(FileRowA, Pass::Lower),
        MakeDraw(FileRowB, Pass::Lower),
        MakeDraw(FileRowC, Pass::Lower),
        MakeDraw(Backdrop, Pass::Lower),
        MakeDraw(FileBackButton, Pass::Lower),
    };
    FeedCustomLowerFrame(stream, fileSelectLower, 5U);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::FileSelect, "file select scene not entered");

    // Frame 6: frameCapture during FileSelect followed by a black wipe (not white).
    FeedCustomLowerFrame(stream, blackDeathLower, 6U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        // frameCapture (element 0) may draw on the first FileSelect frame,
        // but the black WipeFadeBlackD (element 1) must disarm mFileSelectFade
        // and stay hidden.
        Require(batch.Draws.size() <= 3U, "black wipe layer leaked under mFileSelectFade");
    }
    // Frame 7: mFileSelectFade is now disarmed -> both lower draws stay hidden.
    FeedCustomLowerFrame(stream, blackDeathLower, 7U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 2U, "mFileSelectFade stayed armed after non-white wipe");
    }

    unsetenv("SM3DL_FADE_CAPTURE");
    SetCtrSingleScreenFadeCapture(false);
}

void TestHudScaleComposer() {
    gSection = "composer HUD scale (Course 3D reserve, MapTouch fallback, Map right rail)";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);

    // 1. SetHudScale / HudScale clamping.
    Require(Near(composer.HudScale(), 1.0F, 1e-5F), "composer default HudScale must be 1.0");
    composer.SetHudScale(0.20F);
    Require(Near(composer.HudScale(), kCtrHudMinScale, 1e-5F), "composer HudScale did not clamp low");
    composer.SetHudScale(2.50F);
    Require(Near(composer.HudScale(), kCtrHudMaxScale, 1e-5F), "composer HudScale did not clamp high");
    composer.SetHudScale(std::bit_cast<float>(0x7FC00000U));
    Require(Near(composer.HudScale(), 1.0F, 1e-5F), "composer HudScale(NaN) did not fall back to 1.0");

    // 2. Course scene: scaled lower HUD, 3D Reserve Item matching 2D ring,
    //    and MapTouch empty-space fallback across all four presets.
    FrameSpec course;
    course.LowerSprites = kCourseSprites;
    FeedFrame(stream, course, 0U);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Course, "Course scene not learned");

    const CtrSingleScreenRegionRule* medalsRule = nullptr;
    for (const auto& rule : CtrSingleScreenLayoutFor(CtrSingleScreenScene::Course).Regions) {
        if (rule.Name == "star_medals") medalsRule = &rule;
    }
    Require(medalsRule != nullptr, "missing Course star_medals rule");

    unsigned frameNum = 1U;
    for (const float scale : {0.85F, 1.00F, 1.15F, 1.25F}) {
        composer.SetHudScale(scale);
        std::vector<Sm3dlPicaDrawPacket> courseLower;
        for (const uint32_t sprite : kCourseSprites) courseLower.push_back(MakeDraw(sprite, Pass::Lower));
        // Upper-sized 3D stored-item draw inside the composed lower pass.
        courseLower.push_back(MakeDraw(ReserveBox, Pass::Upper));
        FeedCustomLowerFrame(stream, courseLower, frameNum++);
        const auto batch = fixture.Queue->TakePendingBatch();
        // 2 upper draws + StarMedals + Lives + 2D ReserveBox + 3D ReserveBox = 6 draws.
        Require(batch.Draws.size() == 6U, "expected 2 upper + 3 lower + 1 3D reserve draw");

        const auto reserveOpt = PlaceCtrReserveItem(CtrSingleScreenScene::Course, scale);
        Require(reserveOpt.has_value(), "Course must produce a scaled reserve item placement");
        const auto reserveVp = CtrSingleScreenViewportFor(*reserveOpt);
        const auto& ring2dVp = batch.Draws[4].State.Viewport;
        const auto& model3dVp = batch.Draws[5].State.Viewport;
        Require(ring2dVp.CornerX == reserveVp.CornerX && ring2dVp.CornerY == reserveVp.CornerY &&
                    Near(ring2dVp.HalfWidth, reserveVp.HalfWidth, 1e-3F) &&
                    Near(ring2dVp.HalfHeight, reserveVp.HalfHeight, 1e-3F),
                "2D Reserve Ring viewport did not match PlaceCtrReserveItem");
        Require(model3dVp.CornerX == ring2dVp.CornerX && model3dVp.CornerY == ring2dVp.CornerY &&
                    Near(model3dVp.HalfWidth, ring2dVp.HalfWidth, 1e-3F) &&
                    Near(model3dVp.HalfHeight, kCtrUpperTargetHalfHeight * reserveVp.Scale, 1e-3F),
                "3D Reserve Item viewport did not match 2D ring scale and corner");

        // MapTouch empty-space fallback on Star Medals region corner (210, 40)
        // outside the drawn sprite (112-205 x 6-38).
        const auto scaledMedals =
            ScaleCtrSingleScreenRegionPlacement(CtrSingleScreenScene::Course, *medalsRule, false, scale);
        const auto emptyCorner =
            CtrLowerToUpper(CtrSingleScreenViewportFor(scaledMedals), CtrScreenPoint{210.0F, 40.0F});
        const auto mapped = composer.MapTouch(emptyCorner.X, emptyCorner.Y);
        Require(mapped.has_value() && std::abs(static_cast<int>(mapped->first) - 210) <= 1 &&
                    std::abs(static_cast<int>(mapped->second) - 40) <= 1,
                "Course MapTouch empty-space fallback did not honour mLastPlacedHudScale");
    }

    // 3. World Map: right-rail alignment of Lives + 3-digit Total Star Medals in
    //    BOTH MoveUpperLayoutDraw (perspective 2D layout at c0-c3) and
    //    PlaceUpperDraw (orthographic 2D), plus MapTouch empty-space fallback on
    //    scaled world tabs.
    auto makeUpperOrtho = [](Rect rect) {
        Sm3dlPicaDrawPacket packet = MakeDraw(UpperQuad, Pass::Upper);
        const float lx = rect.Left * (320.0F / 400.0F);
        const float rx = rect.Right * (320.0F / 400.0F);
        packet.VertexShader.FloatUniforms[kSpriteUniformBase + UpperQuad] = {
            lx, rect.Top, rx - lx, rect.Bottom - rect.Top};
        return packet;
    };
    auto makeUpperPerspLayout = [](Rect rect) {
        using namespace Asm;
        Sm3dlPicaDrawPacket packet = MakeDraw(UpperQuad, Pass::Upper);
        auto& shader = packet.VertexShader;
        const std::array<uint32_t, 6> descriptors{
            Descriptor("xyzw"),
            Descriptor("xy", "xyzw"),
            Descriptor("x", "xyzw", "xyzw"),
            Descriptor("y", "xyzw", "xyzw"),
            Descriptor("z", "xyzw", "xyzw"),
            Descriptor("w", "xyzw", "xyzw"),
        };
        const std::array<uint32_t, 7> program{
            F1(MOV, R(0), C(4), 0, 0),
            F1(MOV, R(0), V(0), 0, 1),
            F1(DP4, O(0), C(0), R(0), 2),
            F1(DP4, O(0), C(1), R(0), 3),
            F1(DP4, O(0), C(2), R(0), 4),
            F1(DP4, O(0), C(3), R(0), 5),
            F2(END, 0, 0),
        };
        for (size_t i = 0U; i < program.size(); ++i) shader.Program[i] = program[i];
        for (size_t i = 0U; i < descriptors.size(); ++i) shader.Swizzles[i] = descriptors[i];
        shader.ProgramWordCount = program.size();
        shader.SwizzleWordCount = descriptors.size();
        const float ndcMaxX = 1.0F - rect.Top / 120.0F;
        const float ndcMinX = 1.0F - rect.Bottom / 120.0F;
        const float ndcMaxY = 1.0F - rect.Left / 200.0F;
        const float ndcMinY = 1.0F - rect.Right / 200.0F;
        shader.FloatUniforms[0] = {0.0F, -(ndcMaxX - ndcMinX), 0.0F, ndcMaxX};
        shader.FloatUniforms[1] = {-(ndcMaxY - ndcMinY), 0.0F, 0.0F, ndcMaxY};
        shader.FloatUniforms[2] = {0.0F, 0.0F, 0.0F, 0.5F};
        shader.FloatUniforms[3] = {0.0F, 0.0F, -1.0F, 1.0F};
        shader.FloatUniforms[4] = {0.0F, 0.0F, 0.0F, 1.0F};
        return packet;
    };
    auto movedUpperRectOf = [](const Sm3dlPicaViewportState& vpState, Rect rect) {
        CtrSingleScreenViewport vp{
            vpState.HalfWidth,
            vpState.HalfHeight,
            vpState.CornerX,
            vpState.CornerY,
            vpState.HalfHeight / kCtrUpperTargetHalfHeight,
        };
        const auto tl = CtrUpperToMovedUpper(vp, {rect.Left, rect.Top});
        const auto br = CtrUpperToMovedUpper(vp, {rect.Right, rect.Bottom});
        return Rect{tl.X, tl.Y, br.X, br.Y};
    };

    constexpr Rect kMapLivesRect{340.0F, 7.1F, 394.6F, 32.3F};
    constexpr Rect kMapMedals3DigitRect{167.8F, 220.6F, 232.2F, 240.2F};

    const std::vector<Sm3dlPicaDrawPacket> mapLower{
        MakeDraw(Backdrop, Pass::Lower),
        MakeDraw(MapPanel, Pass::Lower),
        MakeColoredDraw(MapTab, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
        MakeColoredDraw(MapStop, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
    };
    // Transition into Map scene.
    FeedCustomLowerFrame(stream, mapLower, frameNum++);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Map, "Map scene not learned");

    for (const bool usePerspLayout : {false, true}) {
        for (const float scale : {0.85F, 1.25F}) {
            composer.SetHudScale(scale);
            const auto livesDraw =
                usePerspLayout ? makeUpperPerspLayout(kMapLivesRect) : makeUpperOrtho(kMapLivesRect);
            const auto medalsDraw =
                usePerspLayout ? makeUpperPerspLayout(kMapMedals3DigitRect) : makeUpperOrtho(kMapMedals3DigitRect);
            // Frame A measures live edge bounds; Frame B places both counters on the shared right rail.
            FeedCustomLowerFrame(stream, mapLower, frameNum++, {livesDraw, medalsDraw});
            (void)fixture.Queue->TakePendingBatch();
            FeedCustomLowerFrame(stream, mapLower, frameNum++, {livesDraw, medalsDraw});
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(batch.Draws.size() == 6U, "expected 2 base upper + 2 map HUD upper + 2 map lower draws");

            const auto livesMoved = movedUpperRectOf(batch.Draws[2].State.Viewport, kMapLivesRect);
            const auto medalsMoved = movedUpperRectOf(batch.Draws[3].State.Viewport, kMapMedals3DigitRect);
            Require(Near(livesMoved.Left, medalsMoved.Left, 1.0F),
                    "Map Lives and Total Star Medals did not share a vertical left rail under HUD scale");
            Require(Near(medalsMoved.Right, 384.0F, 1.0F),
                    "wider Map Total Star Medals was not flush with the right safe margin (384.0)");
            Require(medalsMoved.Top > livesMoved.Bottom,
                    "Map Total Star Medals overlapped Map Lives under HUD scale");

            // MapTouch empty-space fallback on Tab 7 (only Tab 0 sprite is drawn).
            // At 1.25x tabs cap at 0.50F (x 120..280, Tab 7 = 260..280);
            // at 0.85x tabs shrink to 0.3825F (x 138.8..261.2, Tab 7 = 245.9..261.2).
            const auto tapAt272 = composer.MapTouch(272.0F, 230.0F);
            if (scale > 1.0F) {
                Require(tapAt272.has_value() && tapAt272->first >= 280U && tapAt272->first <= 319U,
                        "MapTouch empty-space fallback missed scaled Tab 7 at 1.25x");
            } else {
                Require(!tapAt272.has_value(),
                        "MapTouch empty-space fallback hit outside shrunk Tab 7 at 0.85x");
                const auto tapAt255 = composer.MapTouch(255.0F, 230.0F);
                Require(tapAt255.has_value() && tapAt255->first >= 280U && tapAt255->first <= 319U,
                        "MapTouch empty-space fallback missed shrunk Tab 7 at 0.85x");
            }
        }
    }
}

void TestHudViewportLinearPreview() {
    gSection = "live HUD size preview linear viewport tags match exact composer viewports across presets";
    constexpr std::array<float, 4> kPresets{0.85F, 1.00F, 1.15F, 1.25F};

    auto makeUpperHudSprite = [](Rect rect, uint16_t texW, uint16_t texH) {
        Sm3dlPicaDrawPacket packet = MakeDraw(UpperQuad, Pass::Upper);
        const float lx = rect.Left * (320.0F / 400.0F);
        const float rx = rect.Right * (320.0F / 400.0F);
        packet.VertexShader.FloatUniforms[kSpriteUniformBase + UpperQuad] = {
            lx, rect.Top, rx - lx, rect.Bottom - rect.Top};
        packet.Registers[0x082U] = (uint32_t{texW} << 16U) | uint32_t{texH};
        return packet;
    };

    // 1. Course scene: Coins + Timer (upper) and StarMedals + Lives + ReserveBox + 3D stored item (lower).
    {
        Fixture fixture;
        auto& composer = *fixture.Composer;
        composer.SetWidescreenFactor(16.0F / 15.0F);
        Stream stream(composer);

        const auto coinsDraw = makeUpperHudSprite({6.0F, 4.0F, 64.0F, 30.0F}, 32U, 256U);
        const auto timerDraw = makeUpperHudSprite({328.0F, 4.0F, 396.0F, 30.0F}, 32U, 256U);
        auto feedCourse = [&](uint32_t frameIdx) {
            stream.Fill();
            stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
            stream.Draw(coinsDraw);
            stream.Draw(timerDraw);
            stream.Interrupt();
            stream.Transfer(kColorOffset, kLeftFramebufferOffsets[frameIdx & 1U], kUpperTransferSize);
            stream.Fill();
            stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
            stream.Interrupt();
            stream.Transfer(kColorOffset, kRightFramebufferOffsets[frameIdx & 1U], kUpperTransferSize);
            stream.Fill();
            for (const uint32_t sprite : kCourseSprites) stream.Draw(MakeDraw(sprite, Pass::Lower));
            stream.Draw(MakeDraw(UpperQuad, Pass::Upper)); // 3D stored reserve item model
            stream.Interrupt();
            stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
        };

        uint64_t consumedOrdinal = 0U;
        std::deque<CtrHudViewportTag> tagQueue;
        auto drainMatchedLinears = [&](const Sm3dlPicaSubmissionBatch& batch) {
            composer.TakeHudViewportTags(tagQueue);
            std::vector<CtrHudViewportLinear> out(batch.Draws.size());
            const uint64_t epoch = composer.HudTagEpoch();
            for (size_t i = 0U; i < batch.Draws.size(); ++i) {
                const uint64_t ord = consumedOrdinal++;
                while (!tagQueue.empty() &&
                       (tagQueue.front().Epoch != epoch || tagQueue.front().DrawOrdinal < ord)) {
                    tagQueue.pop_front();
                }
                if (!tagQueue.empty() && tagQueue.front().Epoch == epoch && tagQueue.front().DrawOrdinal == ord) {
                    const auto& tag = tagQueue.front();
                    Require(tag.ExpectedViewport.CornerX == batch.Draws[i].State.Viewport.CornerX &&
                                tag.ExpectedViewport.CornerY == batch.Draws[i].State.Viewport.CornerY &&
                                Near(tag.ExpectedViewport.HalfWidth, batch.Draws[i].State.Viewport.HalfWidth, 1e-4F) &&
                                Near(tag.ExpectedViewport.HalfHeight, batch.Draws[i].State.Viewport.HalfHeight, 1e-4F),
                            "HUD viewport linear tag did not match captured draw viewport");
                    out[i] = tag.Linear;
                    tagQueue.pop_front();
                }
            }
            return out;
        };

        composer.SetHudScale(0.85F);
        feedCourse(0U);
        (void)drainMatchedLinears(fixture.Queue->TakePendingBatch());
        feedCourse(1U);
        const auto capturedBatch = fixture.Queue->TakePendingBatch();
        const auto capturedLinears = drainMatchedLinears(capturedBatch);
        // 0: base upper (untagged), 1: Coins, 2: Timer, 3: StarMedals, 4: Lives, 5: ReserveBox, 6: 3D item.
        Require(capturedBatch.Draws.size() == 7U, "expected 7 draws in Course linear preview fixture");
        Require(!capturedLinears[0].Active, "non-HUD base upper draw should not be tagged");
        for (size_t i = 1U; i < 7U; ++i) {
            Require(capturedLinears[i].Active && capturedLinears[i].Hideable,
                    "Course HUD draw " + std::to_string(i) + " missing active/hideable linear tag");
        }

        uint32_t frameIdx = 2U;
        for (const float targetScale : kPresets) {
            composer.SetHudScale(targetScale);
            feedCourse(frameIdx++);
            const auto truthBatch = fixture.Queue->TakePendingBatch();
            (void)drainMatchedLinears(truthBatch);
            Require(truthBatch.Draws.size() == 7U, "unexpected Course truth batch size");
            for (size_t i = 1U; i < 7U; ++i) {
                const auto evaluated =
                    capturedLinears[i].Evaluate(capturedBatch.Draws[i].State.Viewport, targetScale);
                const auto& truth = truthBatch.Draws[i].State.Viewport;
                Require(std::abs(static_cast<int>(evaluated.CornerX) - static_cast<int>(truth.CornerX)) <= 1 &&
                            std::abs(static_cast<int>(evaluated.CornerY) - static_cast<int>(truth.CornerY)) <= 1 &&
                            Near(evaluated.HalfWidth, truth.HalfWidth, 1e-3F) &&
                            Near(evaluated.HalfHeight, truth.HalfHeight, 1e-3F),
                        "live HUD linear preview drifted from exact Course composer viewport on draw " +
                            std::to_string(i) + " at scale " + std::to_string(targetScale));
            }
        }

        const uint64_t epochBeforeReset = composer.HudTagEpoch();
        composer.Reset();
        Require(composer.HudTagEpoch() == epochBeforeReset + 1U, "Reset() did not advance HudTagEpoch");
    }

    // 2. World Map scene: map_tabs (capped at 0.50F for Large / Extra large) + map_track + upper HUD.
    {
        Fixture fixture;
        auto& composer = *fixture.Composer;
        Stream stream(composer);

        const std::vector<Sm3dlPicaDrawPacket> mapLower{
            MakeDraw(Backdrop, Pass::Lower),
            MakeDraw(MapPanel, Pass::Lower),
            MakeColoredDraw(MapTab, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
            MakeColoredDraw(MapStop, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
        };
        const auto mapLivesUpper = makeUpperHudSprite({340.0F, 7.1F, 394.6F, 32.3F}, 32U, 256U);
        uint64_t consumedOrdinal = 0U;
        std::deque<CtrHudViewportTag> tagQueue;
        auto drainMatchedLinears = [&](const Sm3dlPicaSubmissionBatch& batch) {
            composer.TakeHudViewportTags(tagQueue);
            std::vector<CtrHudViewportLinear> out(batch.Draws.size());
            const uint64_t epoch = composer.HudTagEpoch();
            for (size_t i = 0U; i < batch.Draws.size(); ++i) {
                const uint64_t ord = consumedOrdinal++;
                while (!tagQueue.empty() &&
                       (tagQueue.front().Epoch != epoch || tagQueue.front().DrawOrdinal < ord)) {
                    tagQueue.pop_front();
                }
                if (!tagQueue.empty() && tagQueue.front().Epoch == epoch && tagQueue.front().DrawOrdinal == ord) {
                    out[i] = tagQueue.front().Linear;
                    tagQueue.pop_front();
                }
            }
            return out;
        };

        composer.SetHudScale(0.85F);
        FeedCustomLowerFrame(stream, mapLower, 0U, {mapLivesUpper});
        (void)drainMatchedLinears(fixture.Queue->TakePendingBatch());
        FeedCustomLowerFrame(stream, mapLower, 1U, {mapLivesUpper});
        (void)drainMatchedLinears(fixture.Queue->TakePendingBatch());
        FeedCustomLowerFrame(stream, mapLower, 2U, {mapLivesUpper});
        const auto capturedBatch = fixture.Queue->TakePendingBatch();
        const auto capturedLinears = drainMatchedLinears(capturedBatch);
        // 0..1: base upper, 2: mapLivesUpper, 3: map_tabs, 4: map_track.
        Require(capturedBatch.Draws.size() == 5U && capturedLinears[2].Active &&
                    capturedLinears[3].Active && capturedLinears[4].Active,
                "Map HUD draws missing active linear preview tags");

        uint32_t frameIdx = 3U;
        for (const float targetScale : kPresets) {
            composer.SetHudScale(targetScale);
            FeedCustomLowerFrame(stream, mapLower, frameIdx++, {mapLivesUpper});
            const auto truthBatch = fixture.Queue->TakePendingBatch();
            (void)drainMatchedLinears(truthBatch);
            Require(truthBatch.Draws.size() == 5U, "unexpected Map truth batch size");
            for (size_t i = 2U; i < 5U; ++i) {
                const auto evaluated =
                    capturedLinears[i].Evaluate(capturedBatch.Draws[i].State.Viewport, targetScale);
                const auto& truth = truthBatch.Draws[i].State.Viewport;
                Require(std::abs(static_cast<int>(evaluated.CornerX) - static_cast<int>(truth.CornerX)) <= 1 &&
                            std::abs(static_cast<int>(evaluated.CornerY) - static_cast<int>(truth.CornerY)) <= 1 &&
                            Near(evaluated.HalfWidth, truth.HalfWidth, 1e-3F) &&
                            Near(evaluated.HalfHeight, truth.HalfHeight, 1e-3F),
                        "live HUD linear preview drifted from exact Map composer viewport on draw " +
                            std::to_string(i) + " at scale " + std::to_string(targetScale));
            }
        }
    }
}

void TestComposerReset() {
    gSection = "composer Reset() for savestate restore";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);

    // Configure persistent settings that Reset() must preserve.
    composer.SetWidescreenFactor(16.0F / 15.0F);
    composer.SetHudScale(1.15F);
    composer.SetHideHud(true);
    composer.SetCourseCameraZoom(0.85F);
    composer.SetCourseCameraPitch(0.12F);

    // Build transient Map state: selected world tab, unlocked tab mask, character button,
    // preview tab, placed elements, and a held color fill mid-frame.
    auto makeLowerRect = [](Rect r, uint32_t tev0 = 0U, uint32_t tev1 = 0U) {
        Sm3dlPicaDrawPacket p = MakeColoredDraw(MapStop, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F});
        p.VertexShader.FloatUniforms[kSpriteUniformBase + MapStop] = {r.Left, r.Top, r.Right - r.Left, r.Bottom - r.Top};
        p.Registers[0x0DBU] = tev0;
        p.Registers[0x0F3U] = tev1;
        return p;
    };
    std::vector<Sm3dlPicaDrawPacket> mapLower{
        MakeDraw(Backdrop, Pass::Lower),
        MakeDraw(MapPanel, Pass::Lower),
        makeLowerRect({80.0F, 0.0F, 120.0F, 40.0F}),       // selected world tab 2
        makeLowerRect({266.0F, 169.0F, 318.0F, 215.0F}),   // character switch button
        MakeColoredDraw(MapStop, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
    };
    for (int t = 0; t < 8; ++t) {
        const float left = static_cast<float>(t) * 40.0F + 6.0F;
        mapLower.push_back(makeLowerRect({left, 16.0F, left + 26.0F, 36.0F},
                                         t <= 2 ? 0xFF140A00U : 0xFFC8C8C8U, 0x00FFFFFFU));
    }

    composer.SetHideHud(false);
    FeedCustomLowerFrame(stream, mapLower, 0U);
    (void)fixture.Queue->TakePendingBatch();
    FeedCustomLowerFrame(stream, mapLower, 1U);
    (void)fixture.Queue->TakePendingBatch();
    composer.SetMapTabPreview(4);
    composer.SetHideHud(true);
    Require(composer.Scene() == CtrSingleScreenScene::Map && composer.SelectedWorldTab() == 2 &&
                composer.UnlockedWorldTabMask() == 0x07U && composer.CharacterButtonShown() &&
                !composer.LastPlacedElements().empty(),
            "expected populated Map transient state before Reset()");

    // Start a mid-frame held color fill (upper pass + transfer + right-eye color fill).
    stream.Fill();
    stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
    stream.Interrupt();
    stream.Transfer(kColorOffset, kLeftFramebufferOffsets[0], kUpperTransferSize);
    stream.Fill();
    Require(fixture.Queue->HasHeldColorFill(), "expected held color fill before Reset()");

    // Call Reset(): transient state must clear cleanly, configuration must stay intact.
    composer.Reset();
    Require(Near(composer.WidescreenFactor(), 16.0F / 15.0F, 1e-5F) &&
                Near(composer.HudScale(), 1.15F, 1e-5F) && composer.HideHud() &&
                Near(composer.CourseCameraZoom(), 0.85F, 1e-5F) &&
                Near(composer.CourseCameraPitch(), 0.12F, 1e-5F),
            "Reset() did not preserve configuration atomics");
    Require(composer.Scene() == CtrSingleScreenScene::Unknown && composer.LastPlacedElements().empty() &&
                composer.SelectedWorldTab() == -1 && composer.UnlockedWorldTabMask() == 0U &&
                !composer.CharacterButtonShown() && !composer.MapSettled() && !composer.PiecesPlaced() &&
                !composer.LowerScreenFadedOut() && !fixture.Queue->HasHeldColorFill(),
            "Reset() left stale transient composer or held-fill state behind");

    // Re-learning a Course scene after Reset() works cleanly from scratch.
    (void)fixture.Queue->TakePendingBatch();
    composer.SetHideHud(false);
    FrameSpec course;
    course.LowerSprites = kCourseSprites;
    FeedFrame(stream, course, 0U);
    (void)fixture.Queue->TakePendingBatch();
    FeedFrame(stream, course, 1U);
    const auto batch = fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Course && !composer.LastPlacedElements().empty() &&
                batch.Draws.size() == 5U,
            "composer did not re-learn Course cleanly after Reset()");

    // ResetForStateLoad() preserves Course scene and stereo cadence calibration so
    // the VERY FIRST rendered frame after savestate Load composes cleanly without
    // a 1-frame unrelocated raw-HUD flash.
    composer.ResetForStateLoad();
    Require(composer.Scene() == CtrSingleScreenScene::Course && composer.LastPlacedElements().empty(),
            "ResetForStateLoad() must preserve Course scene while clearing stale elements");
    FeedFrame(stream, course, 2U);
    const auto postLoadBatch = fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Course && !composer.LastPlacedElements().empty() &&
                postLoadBatch.Draws.size() == 5U,
            "first frame after ResetForStateLoad() must compose Course HUD immediately without 1-frame flash");
}

void TestHideHudComposer() {
    gSection = "composer HideHud (Course/Map hidden, Pause/CourseClear visible, metadata intact)";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);

    auto makeUpperOrthoTex = [](Rect rect, uint16_t texW, uint16_t texH) {
        Sm3dlPicaDrawPacket packet = MakeDraw(UpperQuad, Pass::Upper);
        const float lx = rect.Left * (320.0F / 400.0F);
        const float rx = rect.Right * (320.0F / 400.0F);
        packet.VertexShader.FloatUniforms[kSpriteUniformBase + UpperQuad] = {
            lx, rect.Top, rx - lx, rect.Bottom - rect.Top};
        packet.Registers[0x082U] = (static_cast<uint32_t>(texW) << 16U) | static_cast<uint32_t>(texH);
        return packet;
    };

    const auto upperCoins = makeUpperOrthoTex({5.5F, 2.0F, 66.0F, 31.0F}, 32U, 256U);
    const auto upperTimer = makeUpperOrthoTex({315.0F, 2.0F, 397.2F, 31.0F}, 32U, 256U);
    const auto upperMapWorld = makeUpperOrthoTex({9.3F, 4.8F, 87.3F, 33.1F}, 32U, 256U);
    const auto upperMapLives = makeUpperOrthoTex({340.0F, 7.1F, 394.6F, 32.3F}, 32U, 256U);
    const auto upperMapSlot = makeUpperOrthoTex({330.8F, 31.7F, 394.3F, 94.6F}, 64U, 64U);
    const auto upperMapMedals = makeUpperOrthoTex({179.8F, 220.6F, 222.2F, 240.2F}, 32U, 256U);
    const auto upperMapStrip = makeUpperOrthoTex({-8.0F, 220.0F, 408.0F, 244.0F}, 8U, 8U);

    // 1. Course with HideHud=true hides lower HUD, 3D reserve item, upper Coins & Timer,
    //    and suppresses MapTouch, while still classifying Course.
    std::vector<Sm3dlPicaDrawPacket> courseLower;
    for (const uint32_t sprite : kCourseSprites) courseLower.push_back(MakeDraw(sprite, Pass::Lower));
    courseLower.push_back(MakeDraw(ReserveBox, Pass::Upper)); // 3D reserve item model
    FeedCustomLowerFrame(stream, courseLower, 0U, {upperCoins, upperTimer});
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Course, "Course scene not learned");

    composer.SetHideHud(true);
    FeedCustomLowerFrame(stream, courseLower, 1U, {upperCoins, upperTimer});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        // Only the 2 base UpperQuad scene draws survive (Coins, Timer, lower HUD, 3D reserve all hidden).
        Require(batch.Draws.size() == 2U, "HideHud on Course did not hide upper/lower HUD and 3D reserve model");
        Require(composer.Scene() == CtrSingleScreenScene::Course && composer.LastPlacedElements().empty() &&
                    !composer.PiecesPlaced(),
                "Course scene classification failed or placed elements leaked under HideHud");
        const auto reservePlace = PlaceCtrReserveItem(CtrSingleScreenScene::Course, 1.0F);
        Require(reservePlace.has_value(), "missing Course reserve item placement");
        const auto reservePt =
            CtrLowerToUpper(CtrSingleScreenViewportFor(*reservePlace), CtrCourseReserveItemTouchPoint());
        Require(!composer.MapTouch(reservePt.X, reservePt.Y).has_value(),
                "MapTouch must return nullopt on Course when HideHud is enabled");
    }

    // 2. Course -> Course Clear (Unknown with mResultTransitionFromCourse) keeps Coins & Timer visible.
    FeedCustomLowerFrame(stream, {MakeDraw(Backdrop, Pass::Lower)}, 2U, {upperCoins, upperTimer});
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Unknown, "expected Unknown after leaving Course");
    FeedCustomLowerFrame(stream, {MakeDraw(Backdrop, Pass::Lower)}, 3U, {upperCoins, upperTimer});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 4U,
                "HideHud must not hide Course Clear Coins and Timer during result transition");
    }

    // 3. Pause keeps PAUSE title, buttons, Coins, Timer, and MapTouch active even while HideHud=true.
    std::vector<Sm3dlPicaDrawPacket> pauseLower;
    for (const uint32_t sprite : kPauseSprites) pauseLower.push_back(MakeDraw(sprite, Pass::Lower));
    FeedCustomLowerFrame(stream, pauseLower, 4U, {MakeDraw(PauseTitle, Pass::Upper), upperCoins, upperTimer});
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Pause, "Pause scene not learned");
    FeedCustomLowerFrame(stream, pauseLower, 5U, {MakeDraw(PauseTitle, Pass::Upper), upperCoins, upperTimer});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        bool sawPauseTitle = false;
        size_t pauseRows = 0U;
        for (const auto& draw : batch.Draws) {
            const uint32_t sprite = SpriteOf(draw);
            if (!IsLowerDraw(draw) && sprite == PauseTitle) sawPauseTitle = true;
            if (IsLowerDraw(draw) && (sprite == PauseRow1 || sprite == PauseRow2 || sprite == PauseRow3)) {
                ++pauseRows;
            }
        }
        Require(sawPauseTitle && pauseRows == 3U && batch.Draws.size() >= 11U &&
                    !composer.LastPlacedElements().empty(),
                "HideHud must never hide Pause UI or Pause HUD");
        const auto rowPt = CtrLowerToUpper(
            CtrSingleScreenViewportFor(PlaceCtrLowerScreenElement(CtrSingleScreenScene::Pause,
                                                                  [] {
                                                                      CtrLowerScreenElement e;
                                                                      e.Bounds = {16.0F, 42.0F, 304.0F, 106.0F};
                                                                      e.BoundsKnown = true;
                                                                      e.Layer = 2U;
                                                                      return e;
                                                                  }())),
            CtrScreenPoint{160.0F, 74.0F});
        Require(composer.MapTouch(rowPt.X, rowPt.Y).has_value(),
                "Pause MapTouch must remain active while HideHud is enabled");
    }

    // 4. Map with HideHud=true hides lower tabs/track AND upper HUD + stretched bottom white strip,
    //    yet preserves SelectedWorldTab, UnlockedWorldTabMask, and CharacterButtonShown!
    auto makeLowerRect = [](Rect r, uint32_t tev0 = 0U, uint32_t tev1 = 0U) {
        Sm3dlPicaDrawPacket p = MakeDraw(MapStop, Pass::Lower);
        p.VertexShader.FloatUniforms[kSpriteUniformBase + MapStop] = {r.Left, r.Top, r.Right - r.Left, r.Bottom - r.Top};
        p.Registers[0x0DBU] = tev0;
        p.Registers[0x0F3U] = tev1;
        return p;
    };
    std::vector<Sm3dlPicaDrawPacket> mapLower{
        MakeDraw(Backdrop, Pass::Lower),
        MakeDraw(MapPanel, Pass::Lower),
        makeLowerRect({120.0F, 0.0F, 160.0F, 40.0F}),      // selected world tab 3
        makeLowerRect({266.0F, 169.0F, 318.0F, 215.0F}),   // character switch button
        MakeDraw(MapStop, Pass::Lower),
    };
    for (int t = 0; t < 8; ++t) {
        const float left = static_cast<float>(t) * 40.0F + 6.0F;
        mapLower.push_back(makeLowerRect({left, 16.0F, left + 26.0F, 36.0F},
                                         t <= 3 ? 0xFF140A00U : 0xFFC8C8C8U, 0x00FFFFFFU));
    }
    const std::vector<Sm3dlPicaDrawPacket> mapUpperHud{
        upperMapWorld, upperMapLives, upperMapSlot, upperMapMedals, upperMapStrip};
    FeedCustomLowerFrame(stream, mapLower, 6U, mapUpperHud);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Map, "Map scene not learned");
    FeedCustomLowerFrame(stream, mapLower, 7U, mapUpperHud);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        // Only the 2 base UpperQuad scene draws survive (all 5 Map upper HUD pieces including
        // stretched bottom white strip, and all Map lower draws, are hidden).
        Require(batch.Draws.size() == 2U,
                "HideHud on Map did not hide all upper HUD pieces (including stretched white strip) and lower pieces");
        Require(composer.Scene() == CtrSingleScreenScene::Map && composer.LastPlacedElements().empty(),
                "Map scene classification failed or placed elements leaked under HideHud");
        Require(composer.SelectedWorldTab() == 3 && composer.UnlockedWorldTabMask() == 0x0FU &&
                    composer.CharacterButtonShown(),
                "HideHud on Map must preserve SelectedWorldTab, UnlockedWorldTabMask, and CharacterButtonShown");
    }
    // Regression: switching worlds on the World Map passes through a solid-white
    // wipe frame where the lower screen has no countable elements (Unknown), then
    // the first reveal frame draws top-corner Map HUD (W2-arrow, Lives) on the
    // upper pass BEFORE the lower pass restores Map. Keeping Map HUD placement
    // across Map -> Unknown eliminates the 1-frame unscaled big-text flicker,
    // while leaving centered Course Start banners unmoved.
    composer.SetHideHud(false);
    FeedCustomLowerFrame(stream, mapLower, 8U, {upperMapWorld, upperMapLives});
    const auto steadyMapBatch = fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Map && steadyMapBatch.Draws.size() == 4U,
            "Map steady baseline before world-change wipe");
    const auto steadyWorldVp = steadyMapBatch.Draws[2].Packet.Registers[0x041U];
    const auto steadyLivesVp = steadyMapBatch.Draws[3].Packet.Registers[0x041U];
    // Solid white wipe frame: lower screen only draws backdrop -> scene drops to Unknown.
    FeedCustomLowerFrame(stream, {MakeDraw(Backdrop, Pass::Lower)}, 9U, {});
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Unknown,
            "solid white world-change wipe classifies lower pass as Unknown");
    // First reveal frame out of white wipe: upper draws W2-arrow & Lives while
    // mUpperScene is still Unknown, and lower restores Map at end of frame.
    FeedCustomLowerFrame(stream, mapLower, 10U, {upperMapWorld, upperMapLives});
    {
        const auto revealBatch = fixture.Queue->TakePendingBatch();
        Require(revealBatch.Draws.size() == 4U &&
                    revealBatch.Draws[2].Packet.Registers[0x041U] == steadyWorldVp &&
                    revealBatch.Draws[3].Packet.Registers[0x041U] == steadyLivesVp,
                "first reveal frame after Map world-change white wipe keeps exact Map HUD scale/position");
    }
    composer.SetHideHud(true);
    {
        Require(!composer.MapTouch(200.0F, 230.0F).has_value(),
                "MapTouch must return nullopt on Map when HideHud is enabled");
    }

    // 5. MapPause stays visible even while HideHud=true.
    std::vector<Sm3dlPicaDrawPacket> mapPauseLower{
        MakeDraw(Backdrop, Pass::Lower), MakeDraw(MapPanel, Pass::Lower), MakeDraw(Backdrop, Pass::Lower),
        MakeDraw(TwoRowA, Pass::Lower),  MakeDraw(TwoRowB, Pass::Lower),
    };
    FeedCustomLowerFrame(stream, mapPauseLower, 8U, {MakeDraw(PauseTitle, Pass::Upper), upperMapStrip});
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::MapPause, "MapPause scene not learned");
    FeedCustomLowerFrame(stream, mapPauseLower, 9U, {MakeDraw(PauseTitle, Pass::Upper), upperMapStrip});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        bool sawPauseTitle = false;
        size_t mapPauseRows = 0U;
        for (const auto& draw : batch.Draws) {
            const uint32_t sprite = SpriteOf(draw);
            if (!IsLowerDraw(draw) && sprite == PauseTitle) sawPauseTitle = true;
            if (IsLowerDraw(draw) && (sprite == TwoRowA || sprite == TwoRowB)) ++mapPauseRows;
        }
        Require(sawPauseTitle && mapPauseRows == 2U && batch.Draws.size() >= 6U &&
                    !composer.LastPlacedElements().empty(),
                "HideHud must never hide MapPause buttons, PAUSE title, or strip");
    }
}

void TestWorldMapBlueClearRemap() {
    gSection = "World Map 0x0000FFFF -> 0xD1FBFFFF clear remap";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);

    auto submitBlueAndDepthFill = [&](uint32_t colorValue) {
        Sm3dlPicaMemoryFillCommand cmd;
        cmd.Fills[0] = {kGuestBase + kColorOffset, kGuestBase + kColorOffset + kTargetBytes, colorValue,
                        0x0201U}; // 32-bit active fill
        cmd.Fills[1] = {kGuestBase + kDepthOffset, kGuestBase + kDepthOffset + kTargetBytes, 0x0000FFFFU,
                        0x0001U}; // 16-bit D16 active depth fill
        bool deferred = false;
        std::string error;
        Require(composer.SubmitMemoryFill(cmd, &deferred, &error), "memory fill rejected: " + error);
    };

    // 1. On Map: 32-bit 0x0000FFFF -> 0xD1FBFFFF, while 16-bit D16 0x0000FFFF stays untouched!
    FrameSpec map;
    map.LowerSprites = kMapSprites;
    FeedFrame(stream, map, 0U);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Map, "Map scene not learned");

    submitBlueAndDepthFill(0x0000FFFFU);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.MemoryFills.size() == 2U, "expected 2 memory fills on Map");
        Require(batch.MemoryFills[0].Value == 0xD1FBFFFFU,
                "32-bit pure-blue clear 0x0000FFFF on Map was not remapped to 0xD1FBFFFF");
        Require(batch.MemoryFills[1].Value == 0x0000FFFFU,
                "16-bit D16 depth clear 0x0000FFFF on Map must stay untouched");
    }

    // Non-blue 32-bit clear on Map stays untouched.
    submitBlueAndDepthFill(0x11223344U);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.MemoryFills.size() == 2U && batch.MemoryFills[0].Value == 0x11223344U,
                "non-blue 32-bit clear on Map was unexpectedly altered");
    }

    // 2. On MapPause: 32-bit 0x0000FFFF is ALSO remapped, 16-bit stays untouched.
    FrameSpec mapPause;
    mapPause.LowerSprites = {Backdrop, MapPanel, Backdrop, TwoRowA, TwoRowB};
    FeedFrame(stream, mapPause, 1U);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::MapPause, "MapPause scene not learned");

    submitBlueAndDepthFill(0x0000FFFFU);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.MemoryFills.size() == 2U && batch.MemoryFills[0].Value == 0xD1FBFFFFU &&
                    batch.MemoryFills[1].Value == 0x0000FFFFU,
                "MapPause 32-bit blue clear remap or 16-bit D16 preservation failed");
    }

    // 3. On Course: 32-bit 0x0000FFFF must stay completely untouched!
    FrameSpec course;
    course.LowerSprites = kCourseSprites;
    FeedFrame(stream, course, 2U);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Course, "Course scene not learned");

    submitBlueAndDepthFill(0x0000FFFFU);
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.MemoryFills.size() == 2U && batch.MemoryFills[0].Value == 0x0000FFFFU &&
                    batch.MemoryFills[1].Value == 0x0000FFFFU,
                "Course 32-bit clear must not be remapped");
    }
}

void TestHardwarePolishComposer() {
    gSection = "hardware polish composer (flagpole, scope, Saving..., locked medals, map gate, pause scrim, FileInfo sync)";

    auto makeUpperOrthoTex = [](Rect rect, uint16_t texW, uint16_t texH, bool texEnabled = true) {
        Sm3dlPicaDrawPacket packet = MakeDraw(UpperQuad, Pass::Upper);
        const float lx = rect.Left * (320.0F / 400.0F);
        const float rx = rect.Right * (320.0F / 400.0F);
        packet.VertexShader.FloatUniforms[kSpriteUniformBase + UpperQuad] = {
            lx, rect.Top, rx - lx, rect.Bottom - rect.Top};
        packet.Registers[0x080U] = texEnabled ? 1U : 0U;
        packet.Registers[0x082U] = (static_cast<uint32_t>(texW) << 16U) | static_cast<uint32_t>(texH);
        return packet;
    };
    auto makeLowerRect = [](Rect r, uint32_t sprite = MapStop, uint32_t tev0 = 0U, uint32_t tev1 = 0U) {
        Sm3dlPicaDrawPacket p = MakeColoredDraw(sprite, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F});
        p.VertexShader.FloatUniforms[kSpriteUniformBase + sprite] = {r.Left, r.Top, r.Right - r.Left, r.Bottom - r.Top};
        p.Registers[0x0DBU] = tev0;
        p.Registers[0x0F3U] = tev1;
        return p;
    };
    auto movedUpperRectOf = [](const Sm3dlPicaViewportState& vpState, Rect rect) {
        CtrSingleScreenViewport vp{
            vpState.HalfWidth,
            vpState.HalfHeight,
            vpState.CornerX,
            vpState.CornerY,
            vpState.HalfHeight / kCtrUpperTargetHalfHeight,
        };
        const auto tl = CtrUpperToMovedUpper(vp, {rect.Left, rect.Top});
        const auto br = CtrUpperToMovedUpper(vp, {rect.Right, rect.Bottom});
        return Rect{tl.X, tl.Y, br.X, br.Y};
    };

    // 1. #16 Flagpole ringless Course continuation & Reserve Item 0.50F fade cutoff,
    //    plus #19 untextured / exact-screen 64x64 draws never trip ScopeOverlay.
    {
        Fixture fixture;
        auto& composer = *fixture.Composer;
        Stream stream(composer);

        auto buildCourseLower = [&](bool includeRing, float fadeAlpha) {
            std::vector<Sm3dlPicaDrawPacket> draws{
                MakeDraw(Backdrop, Pass::Lower),
                MakeDraw(StripBackground, Pass::Lower),
                MakeColoredDraw(LevelLabel, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
                MakeColoredDraw(StarMedals, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
                MakeColoredDraw(Lives, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
            };
            if (includeRing) {
                // Non-alpha-scalable 2D ReserveBox ring + 3D ReserveBox model.
                draws.push_back(MakeDraw(ReserveBox, Pass::Lower));
                draws.push_back(MakeDraw(ReserveBox, Pass::Upper));
            }
            if (fadeAlpha > 0.0F) {
                draws.push_back(MakeColoredDraw(Backdrop, Pass::Lower, {0.0F, 0.0F, 0.0F, fadeAlpha}, 8U, 8U));
            }
            return draws;
        };

        FeedCustomLowerFrame(stream, buildCourseLower(true, 0.0F), 0U);
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Course, "Course not learned");

        // At fade = 0.35 (between 0.15 and 0.50), both 2D ring and 3D reserve item stay visible.
        FeedCustomLowerFrame(stream, buildCourseLower(true, 0.35F), 1U);
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, buildCourseLower(true, 0.35F), 2U);
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            // 2 upper + StarMedals + Lives + 2D ReserveBox + 3D ReserveBox = 6 draws.
            Require(batch.Draws.size() == 6U,
                    "Reserve Item 2D ring or 3D model popped out prematurely at fade=0.35");
        }

        // At fade = 0.60 (> 0.50), both 2D ring and 3D reserve item hide while alpha-scaled HUD fades.
        FeedCustomLowerFrame(stream, buildCourseLower(true, 0.60F), 3U);
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, buildCourseLower(true, 0.60F), 4U);
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            // 2 upper + StarMedals + Lives = 4 draws (both ReserveBox draws hidden).
            Require(batch.Draws.size() == 4U,
                    "Reserve Item 2D ring or 3D model stayed visible above fade=0.50 cutoff");
        }

        // Clear fade, then drop the Reserve Item ring (flagpole grab): scene stays Course and HUD stays up.
        FeedCustomLowerFrame(stream, buildCourseLower(true, 0.0F), 5U);
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, buildCourseLower(false, 0.0F), 6U);
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Course,
                "Course dropped to Unknown when reserve ring hid on flagpole grab");
        FeedCustomLowerFrame(stream, buildCourseLower(false, 0.0F), 7U);
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(composer.Scene() == CtrSingleScreenScene::Course && batch.Draws.size() == 4U,
                    "Lives / Star Medals disappeared during ringless flagpole continuation");
        }

        // #19 Untextured 64x64 oversized draw AND exact 400x240 64x64 draw must NOT trip ScopeOverlayShown.
        const auto untexturedScopeSized =
            makeUpperOrthoTex({-6.0F, -33.0F, 306.0F, 274.0F}, 64U, 64U, /*texEnabled=*/false);
        const auto exactScreen64 =
            makeUpperOrthoTex({0.0F, 0.0F, 400.0F, 240.0F}, 64U, 64U, /*texEnabled=*/true);
        FeedCustomLowerFrame(stream, buildCourseLower(true, 0.0F), 8U, {untexturedScopeSized, exactScreen64});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(!composer.ScopeOverlayShown() && batch.Draws.size() == 8U,
                    "untextured or exact-400x240 64x64 draw falsely tripped ScopeOverlayShown");
        }

        // Empty wipe backdrop exits Course cleanly to Unknown.
        FeedCustomLowerFrame(stream, {MakeDraw(Backdrop, Pass::Lower)}, 9U);
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Unknown,
                "ringless Course continuation stayed stuck on empty wipe backdrop");
    }

    // 2. #10 Saving... notice, #21 locked-stage enlarged Medal Total, and #20 premature Map HUD gating.
    {
        Fixture fixture;
        auto& composer = *fixture.Composer;
        Stream stream(composer);

        std::vector<Sm3dlPicaDrawPacket> mapLowerFull{
            MakeDraw(Backdrop, Pass::Lower),
            MakeDraw(MapPanel, Pass::Lower),
            makeLowerRect({0.0F, 0.0F, 40.0F, 40.0F}), // selected W1 tab
            MakeColoredDraw(MapStop, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
        };
        for (int t = 0; t < 8; ++t) {
            const float left = static_cast<float>(t) * 40.0F + 6.0F;
            mapLowerFull.push_back(makeLowerRect({left, 16.0F, left + 26.0F, 36.0F}, MapStop,
                                                 t <= 2 ? 0xFF140A00U : 0xFFC8C8C8U, 0x00FFFFFFU));
        }
        const auto upperWorld = makeUpperOrthoTex({9.3F, 4.8F, 87.3F, 33.1F}, 32U, 256U);
        const auto upperLives = makeUpperOrthoTex({340.0F, 7.1F, 394.6F, 32.3F}, 32U, 256U);
        const auto upperMedalsNormal = makeUpperOrthoTex({179.8F, 220.6F, 222.2F, 240.2F}, 32U, 256U);
        const auto upperMedalsLocked = makeUpperOrthoTex({160.0F, 182.0F, 240.0F, 211.4F}, 32U, 256U);
        const auto savingNotice = makeUpperOrthoTex({148.0F, 220.0F, 252.0F, 238.0F}, 256U, 256U);

        // Learn Map and measure normal HUD bounds.
        FeedCustomLowerFrame(stream, mapLowerFull, 0U, {upperWorld, upperLives, upperMedalsNormal});
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, mapLowerFull, 1U, {upperWorld, upperLives, upperMedalsNormal});
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, mapLowerFull, 2U, {upperWorld, upperLives, upperMedalsNormal});
        Rect normalMedalsMoved{};
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(composer.Scene() == CtrSingleScreenScene::Map && composer.UnlockedWorldTabMask() == 0x07U,
                    "baseline Map state did not establish unlocked world mask");
            normalMedalsMoved = movedUpperRectOf(batch.Draws[4].State.Viewport, {179.8F, 220.6F, 222.2F, 240.2F});
        }

        // #10 Saving... notice (MessageFont 256x256): stays unmoved at bottom-centre, suppresses map_tabs & L/R mask.
        FeedCustomLowerFrame(stream, mapLowerFull, 3U, {upperWorld, upperLives, savingNotice});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            // 2 base upper + upperWorld + upperLives + savingNotice + MapStop (all 9 map_tabs suppressed) = 6 draws.
            Require(batch.Draws.size() == 6U,
                    "Saving... notice failed to suppress map_tabs or dropped MapStop");
            const auto& noticeVp = batch.Draws[4].State.Viewport;
            Require(Near(noticeVp.HalfWidth, 120.0F) && Near(noticeVp.HalfHeight, 200.0F) &&
                        noticeVp.CornerX == 0 && noticeVp.CornerY == 0,
                    "MessageFont Saving... notice was wrongly relocated away from bottom-centre");
            Require(composer.UnlockedWorldTabMask() == 0U,
                    "UnlockedWorldTabMask must clear while Saving... notice occupies bottom strip");
        }

        // Next frame without Saving...: tabs and unlocked mask restore cleanly.
        FeedCustomLowerFrame(stream, mapLowerFull, 4U, {upperWorld, upperLives, upperMedalsNormal});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(batch.Draws.size() > 6U && composer.UnlockedWorldTabMask() == 0x07U,
                    "map_tabs or UnlockedWorldTabMask did not restore after Saving... cleared");
        }

        // #21 Enlarged & lifted Total Star Medals on locked stage stays normalized on top-right Row 2.
        FeedCustomLowerFrame(stream, mapLowerFull, 5U, {upperWorld, upperLives, upperMedalsLocked});
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, mapLowerFull, 6U, {upperWorld, upperLives, upperMedalsLocked});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            const auto lockedMoved =
                movedUpperRectOf(batch.Draws[4].State.Viewport, {160.0F, 182.0F, 240.0F, 211.4F});
            Require(Near(lockedMoved.Top, normalMedalsMoved.Top, 1.5F) &&
                        Near(lockedMoved.Bottom, normalMedalsMoved.Bottom, 1.5F) &&
                        Near(lockedMoved.Right, 384.0F, 1.5F),
                    "enlarged locked-stage Total Star Medals was not normalized into top-right Row 2");
        }

        // #20 Transition Window -> premature Map (no tabs, no upper Map HUD): map_track stays gated until ready.
        const std::vector<Sm3dlPicaDrawPacket> mapWindow{
            MakeDraw(Backdrop, Pass::Lower), MakeDraw(MapPanel, Pass::Lower),
            MakeDraw(Backdrop, Pass::Lower), MakeDraw(WindowFrame, Pass::Lower),
        };
        FeedCustomLowerFrame(stream, mapWindow, 7U);
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Window, "Break modal Window not classified");

        const std::vector<Sm3dlPicaDrawPacket> prematureNoTabs{
            MakeDraw(Backdrop, Pass::Lower), MakeDraw(MapPanel, Pass::Lower),
            MakeColoredDraw(MapStop, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
        };
        const std::vector<Sm3dlPicaDrawPacket> tabsNoUpperHud{
            MakeDraw(Backdrop, Pass::Lower), MakeDraw(MapPanel, Pass::Lower),
            MakeColoredDraw(MapTab, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
            MakeColoredDraw(MapStop, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
        };
        FeedCustomLowerFrame(stream, prematureNoTabs, 8U);
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Map, "expected Map after Window closed");

        // Still no tabs and no upper Map HUD: map_track stays hidden and ramp stays at 0.
        FeedCustomLowerFrame(stream, prematureNoTabs, 9U);
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(batch.Draws.size() == 2U && Near(composer.HintStrength(), 0.0F, 1e-4F) && !composer.MapSettled(),
                    "map_track appeared prematurely before W1..W8 tabs were visible");
        }

        // Tabs appear on Frame 10, still NO upper Map HUD on Frame 11: still gated cleanly.
        FeedCustomLowerFrame(stream, tabsNoUpperHud, 10U);
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, tabsNoUpperHud, 11U);
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(batch.Draws.size() == 2U && Near(composer.HintStrength(), 0.0F, 1e-4F),
                    "map_track appeared prematurely before upper Map HUD faded in");
        }

        // Upper Map HUD appears on Frame 12: map_tabs and map_track now enter cleanly at ramp step 1/11.
        FeedCustomLowerFrame(stream, tabsNoUpperHud, 12U, {upperWorld, upperLives});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(batch.Draws.size() == 6U && Near(composer.HintStrength(), 1.0F / 11.0F, 1e-4F),
                    "Map lower HUD did not start its appear ramp once tabs and upper Map HUD arrived");
        }
    }

    // 3. #14 2-button Pause keeps camera pitch locked; #27 Porter-Duff over scrim,
    //    Window scrim emission, and 3-frame transition hold across Pause <-> Window gaps.
    {
        Fixture fixture;
        auto& composer = *fixture.Composer;
        Stream stream(composer);
        composer.SetCourseCameraZoom(0.90F);
        composer.SetCourseCameraPitch(0.15F);

        auto make3dPerspDraw = [] {
            using namespace Asm;
            Sm3dlPicaDrawPacket packet = MakeDraw(UpperQuad, Pass::Upper);
            auto& shader = packet.VertexShader;
            const std::array<uint32_t, 4> descriptors{
                Descriptor("x", "xyzw", "xyzw"),
                Descriptor("y", "xyzw", "xyzw"),
                Descriptor("z", "xyzw", "xyzw"),
                Descriptor("w", "xyzw", "xyzw"),
            };
            const std::array<uint32_t, 5> program{
                F1(DP4, O(0), C(86), V(0), 0),
                F1(DP4, O(0), C(87), V(0), 1),
                F1(DP4, O(0), C(88), V(0), 2),
                F1(DP4, O(0), C(89), V(0), 3),
                F2(END, 0, 0),
            };
            for (size_t i = 0U; i < program.size(); ++i) shader.Program[i] = program[i];
            for (size_t i = 0U; i < descriptors.size(); ++i) shader.Swizzles[i] = descriptors[i];
            shader.ProgramWordCount = program.size();
            shader.SwizzleWordCount = descriptors.size();
            shader.FloatUniforms[86] = {1.0F, 0.0F, 0.0F, 0.0F};
            shader.FloatUniforms[87] = {0.0F, 1.0F, 0.0F, 0.0F};
            shader.FloatUniforms[88] = {0.0F, 0.0F, 1.0F, 0.0F};
            shader.FloatUniforms[89] = {0.0F, 0.0F, -1.0F, 1.0F};
            // Keep vertex count > 12 so fillsView shortcut is not taken.
            packet.Registers[0x228U] = 18U;
            return packet;
        };
        auto findHoistedScrim = [](const Sm3dlPicaSubmissionBatch& batch) -> const Sm3dlPicaDrawSubmission* {
            for (const auto& draw : batch.Draws) {
                if (SpriteOf(draw) == Backdrop && draw.State.OutputMerger.Blend.Enabled &&
                    draw.State.OutputMerger.Blend.SourceColor == Sm3dlPicaBlendFactor::Zero &&
                    draw.State.OutputMerger.Blend.DestinationColor == Sm3dlPicaBlendFactor::ConstantColor &&
                    !draw.State.OutputMerger.Depth.TestEnabled) {
                    return &draw;
                }
            }
            return nullptr;
        };

        std::vector<Sm3dlPicaDrawPacket> courseLower;
        for (const uint32_t sprite : kCourseSprites) courseLower.push_back(MakeDraw(sprite, Pass::Lower));

        // Frame 0: learn Course.
        FeedCustomLowerFrame(stream, courseLower, 0U);
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Course, "Course not learned");

        // Frame 1: 2-button in-level Pause (Layer 2 over Course) -> classifies as Pause, NOT TitleMenu.
        std::vector<Sm3dlPicaDrawPacket> twoButtonPauseLower = courseLower;
        twoButtonPauseLower.push_back(MakeColoredDraw(Backdrop, Pass::Lower, {0.0F, 0.0F, 0.0F, 0.50F}));
        twoButtonPauseLower.push_back(MakeDraw(TwoRowA, Pass::Lower));
        twoButtonPauseLower.push_back(MakeDraw(TwoRowB, Pass::Lower));
        FeedCustomLowerFrame(stream, twoButtonPauseLower, 1U);
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Pause,
                "2-button in-level Pause was misclassified instead of Pause");

        // Frame 2: on Pause, 3D perspective draw keeps BOTH camZoom (0.90) AND camPitch (0.15) locked!
        const auto upperCoins = makeUpperOrthoTex({5.5F, 2.0F, 66.0F, 31.0F}, 32U, 256U);
        FeedCustomLowerFrame(stream, twoButtonPauseLower, 2U, {make3dPerspDraw(), upperCoins});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            const auto& draw3d = batch.Draws[2];
            Require(Near(draw3d.Packet.VertexShader.FloatUniforms[86][0], 0.90F, 1e-4F) &&
                        Near(draw3d.Packet.VertexShader.FloatUniforms[86][3], 0.15F, 1e-4F),
                    "camera zoom or pitch snapped/zeroed while paused");
        }

        // Frame 3: two overlapping 0.50 scrim backdrops composite via Porter-Duff over -> alpha = 0.75.
        std::vector<Sm3dlPicaDrawPacket> doubleScrimPause = courseLower;
        doubleScrimPause.push_back(MakeColoredDraw(Backdrop, Pass::Lower, {0.0F, 0.0F, 0.0F, 0.50F}));
        doubleScrimPause.push_back(MakeColoredDraw(Backdrop, Pass::Lower, {0.0F, 0.0F, 0.0F, 0.50F}));
        doubleScrimPause.push_back(MakeDraw(PauseRow1, Pass::Lower));
        doubleScrimPause.push_back(MakeDraw(PauseRow2, Pass::Lower));
        doubleScrimPause.push_back(MakeDraw(PauseRow3, Pass::Lower));
        FeedCustomLowerFrame(stream, doubleScrimPause, 3U, {upperCoins});
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, doubleScrimPause, 4U, {upperCoins});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            const auto* scrim = findHoistedScrim(batch);
            Require(scrim != nullptr &&
                        Near(scrim->State.OutputMerger.Blend.ConstantColor[1], 1.0F - 0.44F * 0.75F, 0.01F),
                    "overlapping scrims did not composite via Porter-Duff over (0.50 over 0.50 = 0.75)");
        }

        // Frames 5 & 6: 2-frame transition gap (Unknown with no scrim backdrop) holds scrim without flashing!
        const std::vector<Sm3dlPicaDrawPacket> unknownGapLower{MakeDraw(Backdrop, Pass::Lower)};
        for (unsigned f = 5U; f <= 6U; ++f) {
            FeedCustomLowerFrame(stream, unknownGapLower, f, {upperCoins});
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(findHoistedScrim(batch) != nullptr,
                    "pause scrim dropped during 1-2 frame Pause/Window Unknown transition gap");
        }

        // Returning to Course with no scrim clears hold immediately so the first Course frame has ZERO scrim!
        FeedCustomLowerFrame(stream, courseLower, 7U, {upperCoins});
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Course, "Course not restored after transition");

        // GH #107c: letterboxed cutscene bars suppress Far/Very Far course camera zoom & pitch
        // to Normal (1.0 / 0.0) and smoothly restore them once gameplay resumes.
        {
            const auto cinemaBars = makeUpperOrthoTex({0.0F, 0.0F, 400.0F, 240.0F}, 8U, 8U);
            auto cinemaBars12 = cinemaBars;
            cinemaBars12.Registers[0x228U] = 12U;
            // Baseline gameplay frame: 3D draw gets configured zoom (0.90) & pitch (0.15).
            FeedCustomLowerFrame(stream, courseLower, 8U, {make3dPerspDraw(), upperCoins});
            {
                const auto batch = fixture.Queue->TakePendingBatch();
                const auto& draw3d = batch.Draws[2];
                Require(Near(draw3d.Packet.VertexShader.FloatUniforms[86][0], 0.90F, 1e-4F) &&
                            Near(draw3d.Packet.VertexShader.FloatUniforms[86][3], 0.15F, 1e-4F),
                        "GH #107c baseline Course 3D draw did not apply camera zoom/pitch");
            }
            // Cutscene starts (frame 9 draws 3D then 12-vertex CinemaFrame bars); frame 10 continues
            // the letterboxed cutscene: 3D draw on frame 10 MUST suppress zoom to 1.0 and pitch to 0.0!
            FeedCustomLowerFrame(stream, courseLower, 9U, {make3dPerspDraw(), cinemaBars12});
            (void)fixture.Queue->TakePendingBatch();
            Require(composer.CutsceneBarsShown(), "GH #107c letterbox bars were not detected");
            FeedCustomLowerFrame(stream, courseLower, 10U, {make3dPerspDraw(), cinemaBars12});
            {
                const auto batch = fixture.Queue->TakePendingBatch();
                const auto& draw3d = batch.Draws[2];
                Require(Near(draw3d.Packet.VertexShader.FloatUniforms[86][0], 1.00F, 1e-4F) &&
                            Near(draw3d.Packet.VertexShader.FloatUniforms[86][3], 0.00F, 1e-4F),
                        "GH #107c letterbox cutscene did not suppress camera zoom/pitch to 1.0/0.0");
            }
            // Cutscene ends on frame 11: frame 11 finishes at 1.0, frame 12 begins smooth restore
            // (strictly between 0.90 and 1.00), and by frame 19 zoom/pitch fully restore to 0.90/0.15.
            FeedCustomLowerFrame(stream, courseLower, 11U, {make3dPerspDraw(), upperCoins});
            (void)fixture.Queue->TakePendingBatch();
            FeedCustomLowerFrame(stream, courseLower, 12U, {make3dPerspDraw(), upperCoins});
            {
                const auto batch = fixture.Queue->TakePendingBatch();
                const float z = batch.Draws[2].Packet.VertexShader.FloatUniforms[86][0];
                const float p = batch.Draws[2].Packet.VertexShader.FloatUniforms[86][3];
                Require(z > 0.905F && z < 0.995F && p > 0.005F && p < 0.145F,
                        "GH #107c camera zoom/pitch did not ramp smoothly after cutscene bars cleared");
            }
            for (unsigned f = 13U; f <= 18U; ++f) {
                FeedCustomLowerFrame(stream, courseLower, f, {make3dPerspDraw(), upperCoins});
                (void)fixture.Queue->TakePendingBatch();
            }
            FeedCustomLowerFrame(stream, courseLower, 19U, {make3dPerspDraw(), upperCoins});
            {
                const auto batch = fixture.Queue->TakePendingBatch();
                const auto& draw3d = batch.Draws[2];
                Require(Near(draw3d.Packet.VertexShader.FloatUniforms[86][0], 0.90F, 1e-4F) &&
                            Near(draw3d.Packet.VertexShader.FloatUniforms[86][3], 0.15F, 1e-4F),
                        "GH #107c camera zoom/pitch did not fully restore after cutscene exit");
            }
        }
        FeedCustomLowerFrame(stream, courseLower, 8U, {upperCoins});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(findHoistedScrim(batch) == nullptr,
                    "pause scrim flashed on first Course frame after returning from Pause");
        }

        // Frame 9: Window opens over Course (mUpperScene is Course, mScene becomes Window).
        std::vector<Sm3dlPicaDrawPacket> windowLower = courseLower;
        windowLower.push_back(MakeColoredDraw(Backdrop, Pass::Lower, {0.0F, 0.0F, 0.0F, 0.80F}));
        windowLower.push_back(MakeDraw(WindowFrame, Pass::Lower));
        FeedCustomLowerFrame(stream, windowLower, 9U, {upperCoins});
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Window, "Window scene not classified");

        // Frame 10: Window with mUpperScene == Course STILL emits scrim!
        FeedCustomLowerFrame(stream, windowLower, 10U, {upperCoins});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            const auto* scrim = findHoistedScrim(batch);
            Require(scrim != nullptr &&
                        Near(scrim->State.OutputMerger.Blend.ConstantColor[1], 1.0F - 0.44F * 0.80F, 0.01F),
                    "Window scene did not emit dim scrim when mUpperScene was not Pause");
        }

        // Pause -> Window -> Course regression: as soon as Window closes to Course (no scrim backdrop),
        // the very first Course frame emits ZERO pause scrim (no 1-frame 0.56x dark flash)!
        FeedCustomLowerFrame(stream, doubleScrimPause, 11U, {upperCoins});
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, windowLower, 12U, {upperCoins});
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Window, "Pause -> Window not classified");
        FeedCustomLowerFrame(stream, windowLower, 13U, {upperCoins});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(findHoistedScrim(batch) != nullptr, "Pause -> Window must keep dim scrim active");
        }
        FeedCustomLowerFrame(stream, courseLower, 14U, {upperCoins});
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Course, "Window -> Course not classified");
        FeedCustomLowerFrame(stream, courseLower, 15U, {upperCoins});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(findHoistedScrim(batch) == nullptr,
                    "Pause -> Window -> Course emitted a dark pause scrim flash on the first Course frame");
        }

        // MapPause -> Window -> Map regression: closing the quit/title modal back to Map
        // emits ZERO pause scrim on the very first Map frame!
        const std::vector<Sm3dlPicaDrawPacket> mapLower{
            MakeDraw(Backdrop, Pass::Lower),
            MakeDraw(MapPanel, Pass::Lower),
            MakeColoredDraw(MapTab, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
            MakeColoredDraw(MapStop, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
        };
        std::vector<Sm3dlPicaDrawPacket> mapPauseLower = mapLower;
        mapPauseLower.push_back(MakeColoredDraw(Backdrop, Pass::Lower, {0.0F, 0.0F, 0.0F, 1.0F}));
        mapPauseLower.push_back(MakeDraw(TwoRowA, Pass::Lower));
        mapPauseLower.push_back(MakeDraw(TwoRowB, Pass::Lower));
        std::vector<Sm3dlPicaDrawPacket> mapWindowLower = mapLower;
        mapWindowLower.push_back(MakeColoredDraw(Backdrop, Pass::Lower, {0.0F, 0.0F, 0.0F, 1.0F}));
        mapWindowLower.push_back(MakeDraw(WindowFrame, Pass::Lower));

        FeedCustomLowerFrame(stream, mapLower, 16U, {upperCoins});
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Map, "Map scene not classified");
        FeedCustomLowerFrame(stream, mapPauseLower, 17U, {upperCoins});
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::MapPause, "MapPause scene not classified");
        FeedCustomLowerFrame(stream, mapPauseLower, 18U, {upperCoins});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(findHoistedScrim(batch) != nullptr, "MapPause must emit dim scrim");
        }
        FeedCustomLowerFrame(stream, mapWindowLower, 19U, {upperCoins});
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Window, "MapPause -> Window not classified");
        FeedCustomLowerFrame(stream, mapWindowLower, 20U, {upperCoins});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(findHoistedScrim(batch) != nullptr, "MapPause -> Window must keep dim scrim steady");
        }
        FeedCustomLowerFrame(stream, mapLower, 21U, {upperCoins});
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Map, "Window -> Map not classified");
        FeedCustomLowerFrame(stream, mapLower, 22U, {upperCoins});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(findHoistedScrim(batch) == nullptr,
                    "MapPause -> Window -> Map emitted a dark pause scrim flash on the first Map frame");
        }

        // Pause -> Unknown -> RawCopy exit wipe regression (Select Course / Exit Stage):
        // once a captured framebuffer wipe (SamplesRawCopy) starts on an Unknown hold frame,
        // the hoisted pause scrim MUST NOT re-apply on top of the already-dimmed capture.
        FeedCustomLowerFrame(stream, doubleScrimPause, 23U, {upperCoins});
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, doubleScrimPause, 24U, {upperCoins});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(findHoistedScrim(batch) != nullptr, "Pause before exit wipe must emit dim scrim");
        }
        // Record a raw-copy texture capture of the upper target (as WipeFadeWhite does).
        fixture.Queue->BindGuestWriteObservation([](uint32_t, size_t) { return true; });
        constexpr uint32_t kWipeCopyOffset = 0x00680000U;
        constexpr uint32_t kWipeCopyBytes = 256U * 8U * 4U;
        {
            bool rawDeferred = false;
            bool rawSuppressed = false;
            std::string err;
            Require(composer.SubmitDisplayTransfer(
                        {kGuestBase + kColorOffset, kGuestBase + kWipeCopyOffset, 0U, 0U, 0U, kWipeCopyBytes},
                        &rawDeferred, &err, &rawSuppressed),
                    "exit wipe raw copy rejected: " + err);
        }
        Sm3dlPicaDrawPacket wipeRawCopyDraw = MakeDraw(UpperQuad, Pass::Upper);
        wipeRawCopyDraw.Registers[0x085U] = (kPhysicalBase + kWipeCopyOffset) >> 3U;
        const std::vector<Sm3dlPicaDrawPacket> unknownLower{MakeDraw(Backdrop, Pass::Lower)};
        FeedCustomLowerFrame(stream, unknownLower, 25U, {wipeRawCopyDraw, upperCoins});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(findHoistedScrim(batch) == nullptr,
                    "Pause -> Unknown raw-copy exit wipe double-dimmed the captured frame");
        }
    }

    // 4. #6 Atomic FileSelect -> FileInfo publication clears stale FileSelect mLastPlaced on scene flip.
    {
        Fixture fixture;
        auto& composer = *fixture.Composer;
        Stream stream(composer);

        const std::vector<Sm3dlPicaDrawPacket> fileSelectLower{
            MakeDraw(Backdrop, Pass::Lower),
            MakeDraw(FileRowA, Pass::Lower),
            MakeDraw(FileRowB, Pass::Lower),
            MakeDraw(FileRowC, Pass::Lower),
            MakeDraw(Backdrop, Pass::Lower),
            MakeDraw(FileBackButton, Pass::Lower),
        };
        const std::vector<Sm3dlPicaDrawPacket> fileInfoLower{
            MakeDraw(Backdrop, Pass::Lower),
            makeLowerRect({11.0F, 49.0F, 309.0F, 231.0F}),  // paper card
            makeLowerRect({10.0F, 30.0F, 138.0F, 158.0F}),  // Mii portrait
            makeLowerRect({-8.6F, 2.6F, 170.6F, 47.4F}),    // Copy button
            makeLowerRect({149.4F, 2.6F, 328.6F, 47.4F}),   // Erase button
            MakeDraw(Backdrop, Pass::Lower),
            MakeDraw(FileBackButton, Pass::Lower),
        };

        FeedCustomLowerFrame(stream, fileSelectLower, 0U);
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, fileSelectLower, 1U);
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::FileSelect && !composer.LastPlacedElements().empty(),
                "FileSelect baseline did not populate LastPlacedElements");

        // Transition frame (laid out as FileSelect, classified as FileInfo at FinishFrame):
        // stale FileSelect elements (including file_back) MUST be cleared atomically!
        FeedCustomLowerFrame(stream, fileInfoLower, 2U);
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::FileInfo && composer.LastPlacedElements().empty(),
                "stale FileSelect LastPlacedElements leaked under newly published FileInfo scene");

        // Next frame (composed as FileInfo): file_info_card and file_back are published together.
        FeedCustomLowerFrame(stream, fileInfoLower, 3U);
        (void)fixture.Queue->TakePendingBatch();
        const auto placed = composer.LastPlacedElements();
        bool hasCard = false;
        bool hasBack = false;
        for (const auto& elem : placed) {
            if (elem.Rule == "file_info_card") hasCard = true;
            if (elem.Rule == "file_back") hasBack = true;
        }
        Require(composer.Scene() == CtrSingleScreenScene::FileInfo && hasCard && hasBack,
                "composed FileInfo frame did not publish file_info_card and file_back together");
    }
}

void TestRc5Worker2ComposerFixes() {
    gSection = "RC5 worker 2 composer fixes (curtain gate, 3-digit HUD, 64x64/64x128 notice, scope top-bar slide, FileSelect cursor, iris gates B&C)";

    auto makeUpperTexRect = [](Rect rect, uint16_t texW, uint16_t texH, uint32_t vtxCount = 6U,
                               float clipW = 1.0F) {
        Sm3dlPicaDrawPacket packet = MakeDraw(UpperQuad, Pass::Upper);
        const float lx = rect.Left * (320.0F / 400.0F);
        const float rx = rect.Right * (320.0F / 400.0F);
        const std::array<float, 4> spriteRect{lx, rect.Top, rx - lx, rect.Bottom - rect.Top};
        packet.VertexShader.FloatUniforms[kSpriteUniformBase + UpperQuad] = spriteRect;
        if (vtxCount > 6U) {
            packet.VertexShader.FloatUniforms[kSpriteUniformBase + PauseTitle] = spriteRect;
            packet.VertexShader.FloatUniforms[kSpriteUniformBase + WindowFrame] = spriteRect;
        }
        packet.VertexShader.FloatUniforms[1] = {
            -clipW / 120.0F, clipW, -clipW / 160.0F, clipW};
        packet.VertexShader.FloatUniforms[2][3] = clipW;
        packet.Registers[0x080U] = 1U;
        packet.Registers[0x082U] = (static_cast<uint32_t>(texW) << 16U) | static_cast<uint32_t>(texH);
        packet.Registers[0x228U] = vtxCount;
        return packet;
    };
    auto makeLowerRect = [](Rect r, uint32_t sprite = MapStop, uint32_t tev0 = 0U, uint32_t tev1 = 0U) {
        Sm3dlPicaDrawPacket p = MakeColoredDraw(sprite, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F});
        p.VertexShader.FloatUniforms[kSpriteUniformBase + sprite] = {r.Left, r.Top, r.Right - r.Left, r.Bottom - r.Top};
        p.Registers[0x0DBU] = tev0;
        p.Registers[0x0F3U] = tev1;
        return p;
    };
    auto movedUpperRectOf = [](const Sm3dlPicaViewportState& vpState, Rect rect) {
        CtrSingleScreenViewport vp{
            vpState.HalfWidth,
            vpState.HalfHeight,
            vpState.CornerX,
            vpState.CornerY,
            vpState.HalfHeight / kCtrUpperTargetHalfHeight,
        };
        const auto tl = CtrUpperToMovedUpper(vp, {rect.Left, rect.Top});
        const auto br = CtrUpperToMovedUpper(vp, {rect.Right, rect.Bottom});
        return Rect{tl.X, tl.Y, br.X, br.Y};
    };

    // 1. Curtain gating & tightening: 3D perspective 32x32 particles, coinShinePiece,
    //    and non-curtain 2D quads NEVER trigger NoteUpperCurtain, while real 2D 800x240
    //    WipeCurtain (both ortho and layout-row perspective) DOES hide covered Course HUD.
    {
        Fixture fixture;
        auto& composer = *fixture.Composer;
        Stream stream(composer);

        std::vector<Sm3dlPicaDrawPacket> courseLower;
        for (const uint32_t sprite : kCourseSprites) courseLower.push_back(MakeDraw(sprite, Pass::Lower));

        FeedCustomLowerFrame(stream, courseLower, 0U);
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, courseLower, 1U);
        Require(composer.Scene() == CtrSingleScreenScene::Course &&
                    fixture.Queue->TakePendingBatch().Draws.size() == 5U,
                "Course baseline failed for curtain test");

        // (a) 3D perspective 32x32 particle spanning 800x240 (clip.w = 2.0) -> HUD stays visible!
        const auto perspParticle = makeUpperTexRect({-200.0F, 0.0F, 600.0F, 240.0F}, 32U, 32U, 6U, 2.0F);
        FeedCustomLowerFrame(stream, courseLower, 2U, {perspParticle});
        Require(fixture.Queue->TakePendingBatch().Draws.size() == 6U,
                "3D perspective 32x32 particle falsely triggered NoteUpperCurtain and hid Course HUD");

        // (b) coinShinePiece (preceding CounterCoin layout draw + full LayoutCamera c86..c92,
        //     0x107 = 0x00000F41, 2 attrs, 32x32, 800x240) -> exercises live coinShinePiece path
        //     and must NOT trigger NoteUpperCurtain or hide Course HUD!
        Sm3dlPicaDrawPacket counterCoinLayout = MakeDraw(UpperQuad, Pass::Upper);
        {
            using namespace Asm;
            auto& shader = counterCoinLayout.VertexShader;
            const std::array<uint32_t, 6> descriptors{
                Descriptor("xyzw"),
                Descriptor("xy", "yxyx", "xyzw", "zwzw"),
                Descriptor("x", "xyzw", "xyzw"),
                Descriptor("y", "xyzw", "xyzw"),
                Descriptor("z", "xyzw", "xyzw"),
                Descriptor("w", "xyzw", "xyzw"),
            };
            const std::array<uint32_t, 8> program{
                F1(MOV, R(0), C(8), 0, 0),
                F1(MOV, R(1), C(9), 0, 0),
                Mad(R(0), V(0), C(9), R(1), 1),
                F1(DP4, O(0), C(4), R(0), 2),
                F1(DP4, O(0), C(5), R(0), 3),
                F1(DP4, O(0), C(6), R(0), 4),
                F1(DP4, O(0), C(7), R(0), 5),
                F2(END, 0, 0),
            };
            for (size_t i = 0U; i < program.size(); ++i) shader.Program[i] = program[i];
            for (size_t i = 0U; i < descriptors.size(); ++i) shader.Swizzles[i] = descriptors[i];
            shader.ProgramWordCount = program.size();
            shader.SwizzleWordCount = descriptors.size();
            const float ndcMaxX = 1.0F - 2.0F / 120.0F;
            const float ndcMinX = 1.0F - 31.0F / 120.0F;
            const float ndcMaxY = 1.0F - 5.5F / 200.0F;
            const float ndcMinY = 1.0F - 66.0F / 200.0F;
            const float spanX = ndcMaxX - ndcMinX;
            const float spanY = ndcMaxY - ndcMinY;
            const float centerX = 0.5F * (ndcMaxX + ndcMinX);
            const float centerY = 0.5F * (ndcMaxY + ndcMinY);
            shader.FloatUniforms[8] = {0.0F, 0.0F, -1.0F, 1.0F};
            shader.FloatUniforms[9] = {-spanX, -spanY, 0.5F * spanX, 0.5F * spanY};
            shader.FloatUniforms[4] = {1.0F, 0.0F, -centerX, 0.0F};
            shader.FloatUniforms[5] = {0.0F, 1.0F, -centerY, 0.0F};
            shader.FloatUniforms[6] = {0.0F, 0.0F, -0.5F, 0.0F};
            shader.FloatUniforms[7] = {0.0F, 0.0F, -1.0F, 0.0F};
            counterCoinLayout.Registers[0x082U] = (32U << 16U) | 256U;
            counterCoinLayout.Registers[0x107U] = 0x00000F40U;
        }
        Sm3dlPicaDrawPacket coinShine = MakeDraw(UpperQuad, Pass::Upper);
        {
            using namespace Asm;
            auto& shader = coinShine.VertexShader;
            const std::array<uint32_t, 6> descriptors{
                Descriptor("xyzw"),
                Descriptor("xy", "xyzw", "xyzw", "zwzw"),
                Descriptor("x", "xyzw", "xyzw"),
                Descriptor("y", "xyzw", "xyzw"),
                Descriptor("z", "xyzw", "xyzw"),
                Descriptor("w", "xyzw", "xyzw"),
            };
            const std::array<uint32_t, 12> program{
                F1(MOV, R(0), C(3), 0, 0),
                F1(MOV, R(1), C(4), 0, 0),
                Mad(R(0), V(0), C(4), R(1), 1),
                F1(MOV, R(2), C(3), 0, 0),
                F1(DP4, R(2), C(90), R(0), 2),
                F1(DP4, R(2), C(91), R(0), 3),
                F1(DP4, R(2), C(92), R(0), 4),
                F1(DP4, O(0), C(86), R(2), 2),
                F1(DP4, O(0), C(87), R(2), 3),
                F1(DP4, O(0), C(88), R(2), 4),
                F1(DP4, O(0), C(89), R(2), 5),
                F2(END, 0, 0),
            };
            for (size_t i = 0U; i < program.size(); ++i) shader.Program[i] = program[i];
            for (size_t i = 0U; i < descriptors.size(); ++i) shader.Swizzles[i] = descriptors[i];
            shader.ProgramWordCount = program.size();
            shader.SwizzleWordCount = descriptors.size();
            shader.FloatUniforms[3] = {0.0F, 0.0F, 0.0F, 1.0F};
            // upperBounds {-200, 0, 600, 240} -> x_w in [-400, 400], y_w in [120, -120].
            shader.FloatUniforms[4] = {800.0F, -240.0F, -400.0F, 120.0F};
            shader.FloatUniforms[86] = {0.0F, 2.4142136F, 0.0F, 0.0F};
            shader.FloatUniforms[87] = {-1.4485281F, 0.0F, 0.0F, 0.0F};
            shader.FloatUniforms[88] = {0.0F, 0.0F, 2.4485281F, 564.4996F};
            shader.FloatUniforms[89] = {0.0F, 0.0F, -1.0F, 0.0F};
            shader.FloatUniforms[90] = {1.0F, 0.0F, 0.0F, 0.0F};
            shader.FloatUniforms[91] = {0.0F, 1.0F, 0.0F, 0.0F};
            shader.FloatUniforms[92] = {0.0F, 0.0F, 1.0F, -289.70563F};
            coinShine.Registers[0x107U] = 0x00000F41U;
            coinShine.Registers[0x202U] = (1U << 28U) | (1U << 17U); // 2 attributes, attr 1 fixed
            coinShine.Registers[0x2B9U] = 1U;
            coinShine.Registers[0x2BBU] = 0x10U;
            coinShine.Registers[0x082U] = (32U << 16U) | 32U;
        }
        FeedCustomLowerFrame(stream, courseLower, 3U, {counterCoinLayout, coinShine});
        Require(fixture.Queue->TakePendingBatch().Draws.size() == 7U && !composer.UpperCurtainActive(),
                "coinShinePiece falsely triggered NoteUpperCurtain and hid Course HUD");

        // (c) 2D ortho 32x32 draws violating vertex count / width / height / top-bottom gates -> HUD stays visible!
        const std::array<Sm3dlPicaDrawPacket, 4> nonCurtains{
            makeUpperTexRect({-200.0F, 0.0F, 600.0F, 240.0F}, 32U, 32U, 18U, 1.0F), // vtx > 12
            makeUpperTexRect({-125.0F, 0.0F, 525.0F, 240.0F}, 32U, 32U, 6U, 1.0F),  // width 650 < 740
            makeUpperTexRect({-200.0F, -30.0F, 600.0F, 210.0F}, 32U, 32U, 6U, 1.0F), // top -30 < -24
            makeUpperTexRect({-200.0F, 0.0F, 600.0F, 292.0F}, 32U, 32U, 6U, 1.0F),   // height 292 > 284, bottom 292 > 276
        };
        for (size_t i = 0; i < nonCurtains.size(); ++i) {
            FeedCustomLowerFrame(stream, courseLower, 4U + static_cast<unsigned>(i), {nonCurtains[i]});
            Require(fixture.Queue->TakePendingBatch().Draws.size() == 6U,
                    "non-curtain 32x32 2D draw falsely triggered NoteUpperCurtain");
        }

        // (d) Real 2D ortho 800x240 WipeCurtain (6v, 32x32) DOES hide covered Course HUD!
        const auto orthoCurtain = makeUpperTexRect({-200.0F, 0.0F, 600.0F, 240.0F}, 32U, 32U, 6U, 1.0F);
        FeedCustomLowerFrame(stream, courseLower, 8U, {orthoCurtain});
        Require(fixture.Queue->TakePendingBatch().Draws.size() == 3U,
                "real 2D ortho 800x240 WipeCurtain failed to hide Course lower HUD");

        // (e) Real 2D layout-row (c4-c7) perspective 800x240 WipeCurtain (6v, 32x32) ALSO hides Course HUD!
        Sm3dlPicaDrawPacket layoutCurtain = MakeDraw(UpperQuad, Pass::Upper);
        {
            using namespace Asm;
            auto& shader = layoutCurtain.VertexShader;
            const std::array<uint32_t, 6> descriptors{
                Descriptor("xyzw"),
                Descriptor("xy", "yxyx", "xyzw", "zwzw"),
                Descriptor("x", "xyzw", "xyzw"),
                Descriptor("y", "xyzw", "xyzw"),
                Descriptor("z", "xyzw", "xyzw"),
                Descriptor("w", "xyzw", "xyzw"),
            };
            const std::array<uint32_t, 8> program{
                F1(MOV, R(0), C(8), 0, 0),
                F1(MOV, R(1), C(9), 0, 0),
                Mad(R(0), V(0), C(9), R(1), 1),
                F1(DP4, O(0), C(4), R(0), 2),
                F1(DP4, O(0), C(5), R(0), 3),
                F1(DP4, O(0), C(6), R(0), 4),
                F1(DP4, O(0), C(7), R(0), 5),
                F2(END, 0, 0),
            };
            for (size_t i = 0U; i < program.size(); ++i) shader.Program[i] = program[i];
            for (size_t i = 0U; i < descriptors.size(); ++i) shader.Swizzles[i] = descriptors[i];
            shader.ProgramWordCount = program.size();
            shader.SwizzleWordCount = descriptors.size();
            const float ndcMaxX = 1.0F - 0.0F / 120.0F;
            const float ndcMinX = 1.0F - 240.0F / 120.0F;
            const float ndcMaxY = 1.0F - (-200.0F) / 200.0F;
            const float ndcMinY = 1.0F - 600.0F / 200.0F;
            const float spanX = ndcMaxX - ndcMinX;
            const float spanY = ndcMaxY - ndcMinY;
            const float centerX = 0.5F * (ndcMaxX + ndcMinX);
            const float centerY = 0.5F * (ndcMaxY + ndcMinY);
            shader.FloatUniforms[8] = {0.0F, 0.0F, -1.0F, 1.0F};
            shader.FloatUniforms[9] = {-spanX, -spanY, 0.5F * spanX, 0.5F * spanY};
            shader.FloatUniforms[4] = {1.0F, 0.0F, -centerX, 0.0F};
            shader.FloatUniforms[5] = {0.0F, 1.0F, -centerY, 0.0F};
            shader.FloatUniforms[6] = {0.0F, 0.0F, -0.5F, 0.0F};
            shader.FloatUniforms[7] = {0.0F, 0.0F, -1.0F, 0.0F};
            layoutCurtain.Registers[0x082U] = (32U << 16U) | 32U;
        }
        FeedCustomLowerFrame(stream, courseLower, 9U, {layoutCurtain});
        Require(fixture.Queue->TakePendingBatch().Draws.size() == 3U,
                "real 2D layout-row 800x240 WipeCurtain failed to hide Course lower HUD");

        // Next frame without curtain: all 3 Course HUD pieces return immediately.
        FeedCustomLowerFrame(stream, courseLower, 10U);
        Require(fixture.Queue->TakePendingBatch().Draws.size() == 5U,
                "Course lower HUD did not return after WipeCurtain cleared");

        // (f) Level-start yellow wipe (Map -> Unknown with mMapUpperHudTransition == true):
        //     upper-screen "WORLD 1-3" letters (128x128 MarioFont) sliding through
        //     kMapReserveSlotUpperRegion [318..404, 26..108] while WipeCurtain is active
        //     must NOT be shrunk/teleported to the bottom-left map reserve slot!
        {
            Fixture wipeFix;
            auto& wipeComposer = *wipeFix.Composer;
            Stream wipeStream(wipeComposer);
            std::vector<Sm3dlPicaDrawPacket> mapLower;
            for (uint32_t s : kMapSprites) mapLower.push_back(MakeDraw(s, Pass::Lower));
            FeedCustomLowerFrame(wipeStream, mapLower, 0U);
            (void)wipeFix.Queue->TakePendingBatch();
            Require(wipeComposer.Scene() == CtrSingleScreenScene::Map,
                    "yellow wipe letter test: failed to learn Map scene");

            // Drop lower screen to Unknown (empty/backdrop only) -> arms mMapUpperHudTransition.
            const std::vector<Sm3dlPicaDrawPacket> emptyLower{MakeDraw(Backdrop, Pass::Lower)};
            FeedCustomLowerFrame(wipeStream, emptyLower, 1U);
            (void)wipeFix.Queue->TakePendingBatch();
            Require(wipeComposer.Scene() == CtrSingleScreenScene::Unknown,
                    "yellow wipe letter test: failed to transition Map -> Unknown");

            // Now submit fullscreen 800x240 yellow WipeCurtain + ortho letter inside [318..404, 26..108].
            const auto yellowCurtain = makeUpperTexRect({-200.0F, 0.0F, 600.0F, 240.0F}, 32U, 32U, 6U, 1.0F);
            const auto worldLetter = makeUpperTexRect({330.0F, 55.0F, 372.0F, 107.0F}, 128U, 128U, 6U, 1.0F);
            Sm3dlPicaDecodedDrawState expectedLetterState{};
            Require(DecodeSm3dlPicaDrawState(worldLetter, expectedLetterState), "decode worldLetter");
            FeedCustomLowerFrame(wipeStream, emptyLower, 2U, {yellowCurtain, worldLetter});
            const auto wipeBatch = wipeFix.Queue->TakePendingBatch();
            Require(wipeBatch.Draws.size() == 4U &&
                        SameViewport(wipeBatch.Draws[3].State.Viewport, expectedLetterState.Viewport),
                    "WipeCurtain WORLD 1-3 letter inside [318..404, 26..108] was relocated/shrunk to bottom-left");
        }

        // (g) Course 16:9 boss letterbox cutscene (12-vertex CinemaFrame bars at y=0..20 & y=220..240):
        //     both 2D Course lower HUD (including 2D ReserveBox ring) AND 3D ReserveBox item model
        //     (Fire Flower via HandleUpperSizedLowerDraw) must hide cleanly over the black bars!
        {
            Fixture bossFix;
            auto& bossComposer = *bossFix.Composer;
            Stream bossStream(bossComposer);
            std::vector<Sm3dlPicaDrawPacket> bossLower{
                MakeDraw(Backdrop, Pass::Lower),
                MakeDraw(StripBackground, Pass::Lower),
                MakeDraw(LevelLabel, Pass::Lower),
                MakeDraw(StarMedals, Pass::Lower),
                MakeDraw(Lives, Pass::Lower),
                MakeDraw(ReserveBox, Pass::Lower),
                MakeDraw(ReserveBox, Pass::Upper), // 3D Fire Flower reserve item model
            };
            FeedCustomLowerFrame(bossStream, bossLower, 0U);
            (void)bossFix.Queue->TakePendingBatch();
            Require(bossComposer.Scene() == CtrSingleScreenScene::Course,
                    "boss letterbox test: failed to learn Course scene");
            // Baseline without letterbox bars: 2 base upper + StarMedals + Lives + 2D ring + 3D item = 6 draws.
            FeedCustomLowerFrame(bossStream, bossLower, 1U);
            Require(bossFix.Queue->TakePendingBatch().Draws.size() == 6U,
                    "boss letterbox test: Course baseline should draw HUD + 2D ring + 3D reserve item");

            // Frame with 12-vertex CinemaFrame letterbox bars on upper screen:
            // ONLY 2 base upper + 1 CinemaFrame = 3 draws survive (0 lower HUD, 0 2D ring, 0 3D reserve item!).
            const auto cinemaBars = makeUpperTexRect({0.0F, 0.0F, 400.0F, 240.0F}, 8U, 8U, 12U, 1.0F);
            FeedCustomLowerFrame(bossStream, bossLower, 2U, {cinemaBars});
            const auto bossBatch = bossFix.Queue->TakePendingBatch();
            Require(bossBatch.Draws.size() == 3U && bossComposer.CutsceneBarsShown(),
                    "Course boss letterbox cutscene failed to hide 2D HUD and 3D Fire Flower reserve item");
        }

        // (h) Notice dismissal -> Title transition under solid yellow curtain:
        //     Both 800x240 32x32 WipeCurtain (at TitleLogo=1.0 and 0.75) and a
        //     400x240 opaque yellow cover quad must hide the Title start prompt
        //     while covering it, then reveal Press (A) cleanly once the curtain
        //     slides clear or parks offscreen.
        {
            Fixture titleFix;
            auto& titleComposer = *titleFix.Composer;
            Stream titleStream(titleComposer);

            const std::vector<Sm3dlPicaDrawPacket> titleLower{
                MakeDraw(Backdrop, Pass::Lower),
                makeLowerRect({27.2F, 55.2F, 100.8F, 128.8F}),
                makeLowerRect({229.2F, 73.2F, 302.8F, 146.8F}),
                makeLowerRect({149.2F, 27.2F, 222.8F, 100.8F}),
                MakeDraw(Backdrop, Pass::Lower),
                makeLowerRect({89.0F, 102.0F, 230.0F, 138.0F}),
            };

            // Learn Title scene while solid yellow 800x240 WipeCurtain covers upper screen.
            const auto closedCurtain = makeUpperTexRect({-200.0F, 0.0F, 600.0F, 240.0F}, 32U, 32U, 6U, 1.0F);
            FeedCustomLowerFrame(titleStream, titleLower, 0U, {closedCurtain});
            (void)titleFix.Queue->TakePendingBatch();
            Require(titleComposer.Scene() == CtrSingleScreenScene::Title,
                    "Title curtain test: failed to learn Title scene");

            // Closed 800x240 32x32 WipeCurtain on composed Title frame: 2 base upper + 1 curtain = 3 draws (prompt hidden!).
            FeedCustomLowerFrame(titleStream, titleLower, 1U, {closedCurtain});
            const auto closedBatch = titleFix.Queue->TakePendingBatch();
            Require(closedBatch.Draws.size() == 3U && titleComposer.UpperCurtainActive(),
                    "closed 800x240 yellow WipeCurtain must hide Title start prompt");

            // Solid opaque yellow 400x240 fullscreen cover quad before WipeCurtain slides: prompt also hidden!
            Sm3dlPicaDrawPacket yellowFull = MakeColoredDraw(UpperQuad, Pass::Upper, {1.0F, 0.88F, 0.05F, 1.0F}, 8U, 8U);
            yellowFull.VertexShader.FloatUniforms[kSpriteUniformBase + UpperQuad] = {0.0F, 0.0F, 320.0F, 240.0F};
            FeedCustomLowerFrame(titleStream, titleLower, 2U, {yellowFull});
            const auto solidYellowBatch = titleFix.Queue->TakePendingBatch();
            Require(solidYellowBatch.Draws.size() == 3U && titleComposer.UpperCurtainActive(),
                    "solid opaque yellow 400x240 curtain cover must hide Title start prompt");

            // Sliding WipeCurtain still covering bottom-left Press (A) (Left = 100..900): prompt stays hidden.
            const auto coveringCurtain = makeUpperTexRect({100.0F, 0.0F, 900.0F, 240.0F}, 32U, 32U, 6U, 1.0F);
            FeedCustomLowerFrame(titleStream, titleLower, 3U, {coveringCurtain});
            Require(titleFix.Queue->TakePendingBatch().Draws.size() == 3U && titleComposer.UpperCurtainActive(),
                    "sliding WipeCurtain still covering Title prompt X must keep prompt hidden");

            // Sliding WipeCurtain past Press (A) (Left = 240..1040): prompt appears cleanly (2 upper + 1 curtain + 1 prompt = 4).
            const auto clearedCurtain = makeUpperTexRect({240.0F, 0.0F, 1040.0F, 240.0F}, 32U, 32U, 6U, 1.0F);
            FeedCustomLowerFrame(titleStream, titleLower, 4U, {clearedCurtain});
            Require(titleFix.Queue->TakePendingBatch().Draws.size() == 4U,
                    "Title start prompt must appear once sliding WipeCurtain clears its span");

            // Parked offscreen WipeCurtain (Left = 410..1210) on normal Title screen: curtain inactive, prompt visible!
            const auto parkedCurtain = makeUpperTexRect({410.0F, 0.0F, 1210.0F, 240.0F}, 32U, 32U, 6U, 1.0F);
            FeedCustomLowerFrame(titleStream, titleLower, 5U, {parkedCurtain});
            Require(titleFix.Queue->TakePendingBatch().Draws.size() == 4U && !titleComposer.UpperCurtainActive(),
                    "parked offscreen WipeCurtain on normal Title screen must leave start prompt visible");

            // Vertically oversized 32x32 WipeCurtain variants observed in live UI draw dumps:
            // [-194.6, -8.2, 594.5, 260.1] (789.1 x 268.3) and [-197.3, -15.1, 597.3, 255.1] (794.6 x 270.2).
            const auto bleedCurtainA = makeUpperTexRect({-194.6F, -8.2F, 594.5F, 260.1F}, 32U, 32U, 6U, 1.0F);
            FeedCustomLowerFrame(titleStream, titleLower, 6U, {bleedCurtainA});
            Require(titleFix.Queue->TakePendingBatch().Draws.size() == 3U && titleComposer.UpperCurtainActive(),
                    "32x32 WipeCurtain [-194.6, -8.2, 594.5, 260.1] must arm UpperCurtainActive and hide prompt");

            const auto bleedCurtainB = makeUpperTexRect({-197.3F, -15.1F, 597.3F, 255.1F}, 32U, 32U, 6U, 1.0F);
            FeedCustomLowerFrame(titleStream, titleLower, 7U, {bleedCurtainB});
            Require(titleFix.Queue->TakePendingBatch().Draws.size() == 3U && titleComposer.UpperCurtainActive(),
                    "32x32 WipeCurtain [-197.3, -15.1, 597.3, 255.1] must arm UpperCurtainActive and hide prompt");

            // Out-of-range vertical quad (height 296 > 284, Top -30 < -24) must NOT trigger WipeCurtain.
            const auto tooTallQuad = makeUpperTexRect({-197.3F, -30.0F, 597.3F, 266.0F}, 32U, 32U, 6U, 1.0F);
            FeedCustomLowerFrame(titleStream, titleLower, 8U, {tooTallQuad});
            Require(titleFix.Queue->TakePendingBatch().Draws.size() == 4U && !titleComposer.UpperCurtainActive(),
                    "out-of-range tall 32x32 quad must not falsely trigger WipeCurtain");
        }
    }

    // 2. 3-digit Lives (Left = 204.0) updates mCourseLivesAnchorX, 3-digit enlarged Map Medal
    //    Total (95..305) stays inside kMapMedalTotalUpperRegion, and 64x64 / 64x128 MessageFont
    //    notices stay bottom-centre and set mMapBottomNoticeThisFrame.
    {
        Fixture fixture;
        auto& composer = *fixture.Composer;
        Stream stream(composer);

        std::vector<Sm3dlPicaDrawPacket> courseThreeDigit{
            MakeDraw(Backdrop, Pass::Lower),
            MakeDraw(StripBackground, Pass::Lower),
            MakeDraw(LevelLabel, Pass::Lower),
            MakeDraw(StarMedals, Pass::Lower),
            makeLowerRect({204.0F, 6.0F, 315.0F, 38.0F}, Lives),
            MakeDraw(ReserveBox, Pass::Lower),
        };
        FeedCustomLowerFrame(stream, courseThreeDigit, 0U);
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, courseThreeDigit, 1U);
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, courseThreeDigit, 2U);
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(batch.Draws.size() == 5U, "expected 3-digit Lives to render in Course");
            const auto& vpState = batch.Draws[3].State.Viewport;
            const CtrSingleScreenViewport vp{
                vpState.HalfWidth, vpState.HalfHeight, vpState.CornerX, vpState.CornerY,
                vpState.HalfHeight / kCtrLowerTargetHalfHeight};
            const auto upperLives = CtrLowerToUpper(vp, CtrLowerScreenRect{204.0F, 6.0F, 315.0F, 38.0F});
            Require(Near(upperLives.Left, 16.0F, 0.75F),
                    "3-digit Lives (Left=204) did not update mCourseLivesAnchorX to align flush at x=16");
        }

        // 2b. SetLivesSecondaryIconShift shifts ONLY the value glyphs ('x' + digits)
        //     right by shift * hudScale while keeping the primary face icon pinned at x=16.
        {
            composer.SetLivesSecondaryIconShift(15.0F);
            composer.SetHudScale(1.0F);
            std::vector<Sm3dlPicaDrawPacket> splitLives{
                MakeDraw(Backdrop, Pass::Lower),
                MakeDraw(StripBackground, Pass::Lower),
                MakeDraw(LevelLabel, Pass::Lower),
                MakeDraw(StarMedals, Pass::Lower),
                makeLowerRect({204.0F, 6.5F, 232.0F, 35.5F}, Lives),
                makeLowerRect({230.0F, 6.5F, 254.0F, 35.5F}, Lives),
                makeLowerRect({252.0F, 6.5F, 310.0F, 35.5F}, Lives),
                MakeDraw(ReserveBox, Pass::Lower),
            };
            FeedCustomLowerFrame(stream, splitLives, 3U);
            const auto shiftedBatch = fixture.Queue->TakePendingBatch();
            Require(shiftedBatch.Draws.size() == 7U, "expected split Lives draws in Course");
            const auto toUpperRect = [](const Sm3dlPicaViewportState& vpState, CtrLowerScreenRect r) {
                const CtrSingleScreenViewport vp{
                    vpState.HalfWidth, vpState.HalfHeight, vpState.CornerX, vpState.CornerY,
                    vpState.HalfHeight / kCtrLowerTargetHalfHeight};
                return CtrLowerToUpper(vp, r);
            };
            const auto faceRect = toUpperRect(shiftedBatch.Draws[3].State.Viewport, {204.0F, 6.5F, 232.0F, 35.5F});
            const auto xRect = toUpperRect(shiftedBatch.Draws[4].State.Viewport, {230.0F, 6.5F, 254.0F, 35.5F});
            const auto digitRect = toUpperRect(shiftedBatch.Draws[5].State.Viewport, {252.0F, 6.5F, 310.0F, 35.5F});
            const float livesScale = shiftedBatch.Draws[3].State.Viewport.HalfHeight / kCtrLowerTargetHalfHeight;
            Require(Near(faceRect.Left, 16.0F, 0.75F) &&
                        Near(xRect.Left, 16.0F + 15.0F + (230.0F - 204.0F) * livesScale, 0.75F) &&
                        Near(digitRect.Left, 16.0F + 15.0F + (252.0F - 204.0F) * livesScale, 0.75F),
                    "SetLivesSecondaryIconShift did not pin primary icon while shifting value glyphs");
            composer.SetLivesSecondaryIconShift(0.0F);
        }

        // Map: 3-digit enlarged Medal Total (95..305) + 64x64 ("Save complete!") and 64x128 ("Saving...") notices.
        std::vector<Sm3dlPicaDrawPacket> mapLowerFull{
            MakeDraw(Backdrop, Pass::Lower),
            MakeDraw(MapPanel, Pass::Lower),
            makeLowerRect({0.0F, 0.0F, 40.0F, 40.0F}),
            MakeColoredDraw(MapStop, Pass::Lower, {1.0F, 1.0F, 1.0F, 1.0F}),
        };
        for (int t = 0; t < 8; ++t) {
            const float left = static_cast<float>(t) * 40.0F + 6.0F;
            mapLowerFull.push_back(makeLowerRect({left, 16.0F, left + 26.0F, 36.0F}, MapStop,
                                                 t <= 2 ? 0xFF140A00U : 0xFFC8C8C8U, 0x00FFFFFFU));
        }
        const auto upperWorld = makeUpperTexRect({9.3F, 4.8F, 87.3F, 33.1F}, 32U, 256U);
        const auto upperLives = makeUpperTexRect({340.0F, 7.1F, 394.6F, 32.3F}, 32U, 256U);
        const auto wide3DigitMedals = makeUpperTexRect({95.0F, 180.0F, 305.0F, 218.0F}, 32U, 256U);
        const auto saveComplete64 = makeUpperTexRect({148.0F, 220.0F, 252.0F, 238.0F}, 64U, 64U);
        const auto saving64x128 = makeUpperTexRect({148.0F, 220.0F, 252.0F, 238.0F}, 64U, 128U);

        FeedCustomLowerFrame(stream, mapLowerFull, 3U, {upperWorld, upperLives, wide3DigitMedals});
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, mapLowerFull, 4U, {upperWorld, upperLives, wide3DigitMedals});
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, mapLowerFull, 5U, {upperWorld, upperLives, wide3DigitMedals});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            const auto moved = movedUpperRectOf(batch.Draws[4].State.Viewport, {95.0F, 180.0F, 305.0F, 218.0F});
            Require(composer.Scene() == CtrSingleScreenScene::Map && Near(moved.Right, 384.0F, 2.0F) &&
                        moved.Top > 22.0F && moved.Bottom < 56.0F,
                    "3-digit enlarged Map Medal Total (95..305) did not align cleanly in top-right Row 2");
        }

        for (unsigned idx = 0U; idx < 2U; ++idx) {
            const auto& notice = idx == 0U ? saveComplete64 : saving64x128;
            FeedCustomLowerFrame(stream, mapLowerFull, 6U + idx, {upperWorld, upperLives, notice});
            const auto batch = fixture.Queue->TakePendingBatch();
            // 2 base upper + upperWorld + upperLives + notice + MapStop (all 9 map_tabs suppressed) = 6 draws.
            Require(batch.Draws.size() == 6U,
                    "64x64 or 64x128 MessageFont save notice failed to suppress map_tabs");
            const auto& vp = batch.Draws[4].State.Viewport;
            Require(Near(vp.HalfWidth, 120.0F) && Near(vp.HalfHeight, 200.0F) &&
                        vp.CornerX == 0 && vp.CornerY == 0,
                    "64x64 or 64x128 MessageFont save notice flashed/relocated away from bottom-centre");
            Require(composer.UnlockedWorldTabMask() == 0U,
                    "64x64 or 64x128 MessageFont save notice did not clear UnlockedWorldTabMask");
        }
    }

    // 3. Binocular exit unified top-bar slide: upper-screen Timer & Coins hide during
    //    scope + kScopeExitHoldFrames and glide monotonically down in unison with Lives & Star Medals.
    {
        Fixture fixture;
        auto& composer = *fixture.Composer;
        Stream stream(composer);

        std::vector<Sm3dlPicaDrawPacket> courseLower;
        for (const uint32_t sprite : kCourseSprites) courseLower.push_back(MakeDraw(sprite, Pass::Lower));
        const auto upperCoins = makeUpperTexRect({5.5F, 2.0F, 66.0F, 31.0F}, 32U, 256U);
        const auto upperTimer = makeUpperTexRect({315.0F, 2.0F, 397.2F, 31.0F}, 32U, 256U);
        const auto scopeMask = makeUpperTexRect({-6.0F, -33.0F, 306.0F, 274.0F}, 64U, 64U);

        FeedCustomLowerFrame(stream, courseLower, 0U, {upperCoins, upperTimer});
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, courseLower, 1U, {upperCoins, upperTimer});
        const auto baseBatch = fixture.Queue->TakePendingBatch();
        Require(baseBatch.Draws.size() == 7U, "expected 2 base + Coins + Timer + 3 lower Course HUD draws");
        const int16_t baseCoinsX = baseBatch.Draws[2].State.Viewport.CornerX;
        const int16_t baseTimerX = baseBatch.Draws[3].State.Viewport.CornerX;
        const int16_t baseStarX = baseBatch.Draws[4].State.Viewport.CornerX;
        const int16_t baseLivesX = baseBatch.Draws[5].State.Viewport.CornerX;

        // 5 scope entry frames (PicFilterL precedes Coins & Timer): slide up on 0..3, hide on 4.
        int16_t prevCoinsX = baseCoinsX;
        int16_t prevTimerX = baseTimerX;
        uint32_t frame = 2U;
        for (int step = 0; step < 4; ++step, ++frame) {
            FeedCustomLowerFrame(stream, courseLower, frame, {scopeMask, upperCoins, upperTimer});
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(batch.Draws.size() == 8U, "expected sliding Coins/Timer/lower HUD during scope entry");
            const int16_t coinsX = batch.Draws[3].State.Viewport.CornerX;
            const int16_t timerX = batch.Draws[4].State.Viewport.CornerX;
            Require(coinsX > prevCoinsX && timerX > prevTimerX,
                    "upper-screen Coins and Timer did not slide upward during binocular entry");
            prevCoinsX = coinsX;
            prevTimerX = timerX;
        }
        FeedCustomLowerFrame(stream, courseLower, frame++, {scopeMask, upperCoins, upperTimer});
        Require(fixture.Queue->TakePendingBatch().Draws.size() == 3U && composer.ScopeOverlayShown(),
                "Timer/Coins or lower HUD leaked while binocular scope was settled");

        // 3 exit hold frames (no scopeMask): Timer, Coins, and lower HUD ALL stay hidden.
        for (int hold = 0; hold < 3; ++hold, ++frame) {
            FeedCustomLowerFrame(stream, courseLower, frame, {upperCoins, upperTimer});
            Require(fixture.Queue->TakePendingBatch().Draws.size() == 2U,
                    "upper-screen Timer/Coins popped prematurely during kScopeExitHoldFrames");
        }

        // 6 exit slide frames: Timer & Coins glide smoothly down in unison with Lives & Star Medals.
        prevCoinsX = 32767;
        prevTimerX = 32767;
        int16_t prevStarX = 32767;
        int16_t prevLivesX = 32767;
        for (int exitStep = 0; exitStep < 6; ++exitStep, ++frame) {
            FeedCustomLowerFrame(stream, courseLower, frame, {upperCoins, upperTimer});
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(batch.Draws.size() == 7U, "top-bar HUD did not reappear together on binocular exit slide");
            const int16_t coinsX = batch.Draws[2].State.Viewport.CornerX;
            const int16_t timerX = batch.Draws[3].State.Viewport.CornerX;
            const int16_t starX = batch.Draws[4].State.Viewport.CornerX;
            const int16_t livesX = batch.Draws[5].State.Viewport.CornerX;
            Require(coinsX <= prevCoinsX && coinsX >= baseCoinsX &&
                        timerX <= prevTimerX && timerX >= baseTimerX &&
                        starX <= prevStarX && starX >= baseStarX &&
                        livesX <= prevLivesX && livesX >= baseLivesX,
                    "Timer/Coins did not slide monotonically downward with Lives/Star Medals on binocular exit");
            if (exitStep == 0) {
                Require(coinsX > baseCoinsX + 20 && timerX > baseTimerX + 15,
                        "Timer/Coins did not start off-edge on first binocular exit slide frame");
            }
            prevCoinsX = coinsX;
            prevTimerX = timerX;
            prevStarX = starX;
            prevLivesX = livesX;
        }
        Require(prevCoinsX == baseCoinsX && prevTimerX == baseTimerX &&
                    prevStarX == baseStarX && prevLivesX == baseLivesX,
                "unified top-bar HUD did not return to exact resting coordinates after binocular exit");
    }

    // 4. SetSuppressFileSelectCursor(true) hides Layer-2 World 1 cursor brackets on FileSelect,
    //    keeps them recorded when false, and always hides them on FileInfo.
    {
        Fixture fixture;
        auto& composer = *fixture.Composer;
        Stream stream(composer);

        const auto infoBtn = makeLowerRect({7.4F, 22.2F, 40.6F, 55.5F});
        const auto leftBracket = makeLowerRect({36.0F, 13.0F, 52.0F, 29.0F});
        const auto rightBracket = makeLowerRect({297.0F, 51.0F, 313.0F, 67.0F});
        const std::vector<Sm3dlPicaDrawPacket> fileSelectWithBrackets{
            MakeDraw(Backdrop, Pass::Lower),
            MakeDraw(FileRowA, Pass::Lower),
            MakeDraw(FileRowB, Pass::Lower),
            MakeDraw(FileRowC, Pass::Lower),
            infoBtn,
            MakeDraw(Backdrop, Pass::Lower),
            MakeDraw(FileBackButton, Pass::Lower),
            leftBracket,
            rightBracket,
        };

        FeedCustomLowerFrame(stream, fileSelectWithBrackets, 0U);
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, fileSelectWithBrackets, 1U);
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            // 2 upper + 3 rows + infoBtn + back + 2 brackets = 9 draws; 7 placed elements.
            Require(composer.Scene() == CtrSingleScreenScene::FileSelect &&
                        batch.Draws.size() == 9U && composer.LastPlacedElements().size() == 7U,
                    "FileSelect cursor brackets must remain drawn and recorded when suppression is off");
        }

        composer.SetSuppressFileSelectCursor(true);
        FeedCustomLowerFrame(stream, fileSelectWithBrackets, 2U);
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            // 2 upper + 3 rows + infoBtn + back = 7 draws (both brackets suppressed!).
            Require(batch.Draws.size() == 7U && composer.LastPlacedElements().size() == 5U,
                    "SetSuppressFileSelectCursor(true) did not hide FileSelect Layer-2 cursor brackets");
        }

        composer.SetSuppressFileSelectCursor(false);
        FeedCustomLowerFrame(stream, fileSelectWithBrackets, 3U);
        Require(fixture.Queue->TakePendingBatch().Draws.size() == 9U,
                "SetSuppressFileSelectCursor(false) did not restore FileSelect cursor brackets");

        // FileInfo hides leftover Layer-2 cursor brackets even with SetSuppressFileSelectCursor(false).
        const std::vector<Sm3dlPicaDrawPacket> fileInfoWithBrackets{
            MakeDraw(Backdrop, Pass::Lower),
            makeLowerRect({11.0F, 49.0F, 309.0F, 231.0F}),
            makeLowerRect({10.0F, 30.0F, 138.0F, 158.0F}),
            makeLowerRect({-8.6F, 2.6F, 170.6F, 47.4F}),
            makeLowerRect({149.4F, 2.6F, 328.6F, 47.4F}),
            MakeDraw(Backdrop, Pass::Lower),
            MakeDraw(FileBackButton, Pass::Lower),
            leftBracket,
            rightBracket,
        };
        FeedCustomLowerFrame(stream, fileInfoWithBrackets, 4U);
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, fileInfoWithBrackets, 5U);
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            // 2 upper + paper + Mii + Copy + Erase + back = 7 draws (2 brackets hidden).
            Require(composer.Scene() == CtrSingleScreenScene::FileInfo && batch.Draws.size() == 7U,
                    "FileInfo did not hide leftover Layer-2 FileSelect cursor brackets");
        }
    }

    // 5. Iris Wipe Gates B & C:
    //    Gate B: NoteFlatRows preserves bit 7 (c7) in PositionOnly for 8x8 window-border draws
    //            (both static taint and dynamic MOVA paths) without polluting 64x64 draws.
    //    Gate C: WinWipeRingC (128x128 off-center square quad during iris) stays pinned to
    //            WidePlacement = 1, WideCanvasShift = 0.0 instead of flipping 0 -> +/-1.
    {
        Fixture fixture;
        auto& composer = *fixture.Composer;
        composer.SetWidescreenFactor(16.0F / 15.0F);
        Stream stream(composer);

        auto makeC7BorderDraw = [](bool useMova, uint16_t texW, uint16_t texH) {
            using namespace Asm;
            Sm3dlPicaDrawPacket packet = MakeDraw(UpperQuad, Pass::Upper);
            auto& shader = packet.VertexShader;
            if (!useMova) {
                shader.Swizzles[0] = Descriptor("xyzw");
                shader.Swizzles[1] = Descriptor("zw");
                shader.Program[0] = F1(MUL, R(0), C(7), V(0), 0);
                shader.Program[1] = F1(ADD, O(0), C(1), R(0), 0);
                shader.Program[2] = F1(MOV, O(0), C(2), 0, 1);
                shader.Program[3] = F1(MOV, O(1), R(0), 0, 0);
                shader.Program[4] = F2(END, 0, 0);
                shader.ProgramWordCount = 5U;
                shader.SwizzleWordCount = 2U;
                shader.FloatUniforms[1] = {0.0F, 0.0F, 0.0F, 0.0F};
                shader.FloatUniforms[7] = {0.5F, 0.5F, 0.0F, 0.0F};
            } else {
                shader.Program[3] = F1(MUL, R(0), C(7), R(0), 1);
                shader.Program[4] = F1(MOV, R(3), C(1), 0, 1);
                shader.Program[5] = Mad(O(0), R(0), C(1), R(3), 3);
                shader.Program[6] = F1(MOV, O(0), C(2), 0, 4);
                shader.Program[7] = F1(MOV, O(1), R(0), 0, 1);
                shader.Program[8] = F2(END, 0, 0);
                shader.ProgramWordCount = 9U;
                shader.FloatUniforms[7] = {1.0F, 1.0F, 1.0F, 1.0F};
            }
            packet.Registers[0x2BD] = 3U;          // o0 (position) + o1 (texcoord0 -> otherRows)
            packet.Registers[0x051] = 0x1F1F0D0CU; // semantics 12, 13 = TexCoord0 (non-color)
            packet.Registers[0x080] = 1U;
            packet.Registers[0x082] = (static_cast<uint32_t>(texW) << 16U) | static_cast<uint32_t>(texH);
            return packet;
        };

        std::vector<Sm3dlPicaDrawPacket> courseLower;
        for (const uint32_t sprite : kCourseSprites) courseLower.push_back(MakeDraw(sprite, Pass::Lower));

        FeedCustomLowerFrame(stream, courseLower, 0U);
        (void)fixture.Queue->TakePendingBatch();

        // Gate B: run 64x64 BEFORE 8x8 and AFTER 8x8 for both static and MOVA shaders.
        const auto static64 = makeC7BorderDraw(false, 64U, 64U);
        const auto static8 = makeC7BorderDraw(false, 8U, 8U);
        const auto mova64 = makeC7BorderDraw(true, 64U, 64U);
        const auto mova8 = makeC7BorderDraw(true, 8U, 8U);
        FeedCustomLowerFrame(stream, courseLower, 1U, {static64, static8, static64, mova64, mova8, mova64});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            constexpr uint64_t kBit7 = uint64_t{1} << 7U;
            Require(batch.Draws[2].State.FlatRows.Known && (batch.Draws[2].State.FlatRows.PositionOnly[0] & kBit7) == 0U &&
                        batch.Draws[3].State.FlatRows.Known && (batch.Draws[3].State.FlatRows.PositionOnly[0] & kBit7) != 0U &&
                        batch.Draws[4].State.FlatRows.Known && (batch.Draws[4].State.FlatRows.PositionOnly[0] & kBit7) == 0U,
                    "Gate B static-taint NoteFlatRows failed to preserve c7 exclusively for 8x8 border draws");
            Require(batch.Draws[5].State.FlatRows.Known && (batch.Draws[5].State.FlatRows.PositionOnly[0] & kBit7) == 0U &&
                        batch.Draws[6].State.FlatRows.Known && (batch.Draws[6].State.FlatRows.PositionOnly[0] & kBit7) != 0U &&
                        batch.Draws[7].State.FlatRows.Known && (batch.Draws[7].State.FlatRows.PositionOnly[0] & kBit7) == 0U,
                    "Gate B MOVA NoteFlatRows failed to preserve c7 exclusively for 8x8 border draws");
        }

        // Gate C: off-center 128x128 WinWipeRingC square quad (A4 format=11, center x = 60 < 133.33).
        auto ringCenter = makeUpperTexRect({20.0F, 80.0F, 100.0F, 160.0F}, 128U, 128U, 6U, 1.0F);
        ringCenter.Registers[0x08EU] = 11U; // A4 iris mask format
        // Without iris: gets canvas placement anchored to left side (WidePlacement = 2, WideCanvasShift = +1.0).
        FeedCustomLowerFrame(stream, courseLower, 2U, {ringCenter});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(batch.Draws[2].State.Viewport.WidePlacement == 2U &&
                        Near(batch.Draws[2].State.Viewport.WideCanvasShift, 1.0F, 1e-3F),
                    "expected off-center 128x128 quad without iris to anchor to left canvas side");
        }
        // With iris (WinWipeRingLT before WinWipeRingC): pinned to WidePlacement = 1, Shift = 0.0!
        FeedCustomLowerFrame(stream, courseLower, 3U, {MakeIrisDraw(60.0F), ringCenter});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(batch.Draws[3].State.Viewport.WidePlacement == 1U &&
                        Near(batch.Draws[3].State.Viewport.WideCanvasShift, 0.0F, 1e-3F),
                    "Gate C failed to pin WinWipeRingC (after WinWipeRingLT) to WidePlacement=1, Shift=0");
        }
        // Next frame (WinWipeRingC BEFORE WinWipeRingLT, using mPrevUpperIris): STILL pinned to 1 / 0.0!
        FeedCustomLowerFrame(stream, courseLower, 4U, {ringCenter, MakeIrisDraw(40.0F)});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(batch.Draws[2].State.Viewport.WidePlacement == 1U &&
                        Near(batch.Draws[2].State.Viewport.WideCanvasShift, 0.0F, 1e-3F),
                    "Gate C failed to pin WinWipeRingC (before WinWipeRingLT) to WidePlacement=1, Shift=0");
        }
        // Wave 21A: Large starting iris (RadiusY=568 > 260) keeps both WinWipeRingC (128x128)
        // and WipeMario (128x256) pinned to WidePlacement=1, Shift=0 even when drawn BEFORE WinWipeRingLT.
        auto wipeMarioOrtho = makeUpperTexRect({20.0F, 80.0F, 100.0F, 160.0F}, 128U, 256U, 6U, 1.0F);
        wipeMarioOrtho.Registers[0x08EU] = 11U; // A4 iris mask format
        FeedCustomLowerFrame(stream, courseLower, 5U, {MakeIrisDraw(568.0F), ringCenter, wipeMarioOrtho});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(batch.Draws[3].State.Viewport.WidePlacement == 1U &&
                        Near(batch.Draws[3].State.Viewport.WideCanvasShift, 0.0F, 1e-3F) &&
                        batch.Draws[4].State.Viewport.WidePlacement == 1U &&
                        Near(batch.Draws[4].State.Viewport.WideCanvasShift, 0.0F, 1e-3F),
                    "Wave 21A: large starting iris (RadiusY=568) failed to pin 128x128/128x256 after WinWipeRingLT");
        }
        FeedCustomLowerFrame(stream, courseLower, 6U, {ringCenter, wipeMarioOrtho, MakeIrisDraw(540.0F)});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(batch.Draws[2].State.Viewport.WidePlacement == 1U &&
                        Near(batch.Draws[2].State.Viewport.WideCanvasShift, 0.0F, 1e-3F) &&
                        batch.Draws[3].State.Viewport.WidePlacement == 1U &&
                        Near(batch.Draws[3].State.Viewport.WideCanvasShift, 0.0F, 1e-3F),
                    "Wave 21A: large starting iris (RadiusY=568) failed to pin 128x128/128x256 BEFORE WinWipeRingLT");
        }

        // Wave 22: WipeLuigi (256x256) also stays pinned to WidePlacement=1, Shift=0 during active iris.
        auto wipeLuigiOrtho = makeUpperTexRect({20.0F, 80.0F, 100.0F, 160.0F}, 256U, 256U, 6U, 1.0F);
        wipeLuigiOrtho.Registers[0x08EU] = 8U; // A8 iris mask format
        FeedCustomLowerFrame(stream, courseLower, 7U, {MakeIrisDraw(568.0F), wipeLuigiOrtho});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(batch.Draws[3].State.Viewport.WidePlacement == 1U &&
                        Near(batch.Draws[3].State.Viewport.WideCanvasShift, 0.0F, 1e-3F),
                    "Wave 22: WipeLuigi (256x256) after WinWipeRingLT must pin to WidePlacement=1, Shift=0");
        }
        FeedCustomLowerFrame(stream, courseLower, 8U, {wipeLuigiOrtho, MakeIrisDraw(540.0F)});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            Require(batch.Draws[2].State.Viewport.WidePlacement == 1U &&
                        Near(batch.Draws[2].State.Viewport.WideCanvasShift, 0.0F, 1e-3F),
                    "Wave 22: WipeLuigi (256x256) BEFORE WinWipeRingLT must pin to WidePlacement=1, Shift=0");
        }

        // Wave 21A: Non-MOVA discrete taint on c7 (from CMP/IFC, NOT MOVA) is stripped for 8x8
        // window-border draws (preserving border UV scaling) and for pure-position 128x128 draws,
        // while 64x64 UV-tainted draws remain excluded.
        {
            auto makeCmpC7Draw = [](uint16_t texW, uint16_t texH, bool feedUvFromC7) {
                using namespace Asm;
                Sm3dlPicaDrawPacket packet = MakeDraw(UpperQuad, Pass::Upper);
                auto& shader = packet.VertexShader;
                shader.Swizzles[0] = Descriptor("xyzw");
                shader.Swizzles[1] = Descriptor("zw");
                shader.Program[0] = F1(MUL, R(0), C(7), V(0), 0);
                shader.Program[1] = Cmp(C(7), V(0), LT, EQ, 0);
                shader.Program[2] = F2(IFC, 4U, 1U, CondX, true, false);
                shader.Program[3] = F2(NOP, 0, 0);
                shader.Program[4] = F1(ADD, O(0), C(1), R(0), 0);
                shader.Program[5] = F1(MOV, O(0), C(2), 0, 1);
                shader.Program[6] = feedUvFromC7 ? F1(MOV, O(1), R(0), 0, 0) : F1(MOV, O(1), V(0), 0, 0);
                shader.Program[7] = F2(END, 0, 0);
                shader.ProgramWordCount = 8U;
                shader.SwizzleWordCount = 2U;
                shader.FloatUniforms[1] = {0.0F, 0.0F, 0.0F, 0.0F};
                shader.FloatUniforms[7] = {0.5F, 0.5F, 0.0F, 0.0F};
                packet.Registers[0x2BD] = 3U;          // o0 (position) + o1 (texcoord0)
                packet.Registers[0x051] = 0x1F1F0D0CU; // semantics 12, 13 = TexCoord0
                packet.Registers[0x080] = 1U;
                packet.Registers[0x082] = (static_cast<uint32_t>(texW) << 16U) | static_cast<uint32_t>(texH);
                return packet;
            };
            const auto cmp64Uv = makeCmpC7Draw(64U, 64U, true);
            const auto cmp8Uv = makeCmpC7Draw(8U, 8U, true);
            const auto cmp128Pos = makeCmpC7Draw(128U, 128U, false);
            FeedCustomLowerFrame(stream, courseLower, 7U, {cmp64Uv, cmp8Uv, cmp128Pos});
            const auto batch = fixture.Queue->TakePendingBatch();
            constexpr uint64_t kBit7 = uint64_t{1} << 7U;
            Require(batch.Draws[2].State.FlatRows.Known &&
                        (batch.Draws[2].State.FlatRows.PositionOnly[0] & kBit7) == 0U &&
                        (batch.Draws[2].State.FlatRows.Discrete[0] & kBit7) != 0U,
                    "Wave 21A: 64x64 draw with UV-tainted CMP c7 must NOT strip c7 into PositionOnly");
            Require(batch.Draws[3].State.FlatRows.Known &&
                        (batch.Draws[3].State.FlatRows.PositionOnly[0] & kBit7) != 0U &&
                        (batch.Draws[3].State.FlatRows.Discrete[0] & kBit7) == 0U,
                    "Wave 21A: 8x8 border draw with non-MOVA CMP c7 must strip discrete and preserve c7 in PositionOnly");
            Require(batch.Draws[4].State.FlatRows.Known &&
                        (batch.Draws[4].State.FlatRows.PositionOnly[0] & kBit7) != 0U &&
                        (batch.Draws[4].State.FlatRows.Discrete[0] & kBit7) == 0U,
                    "Wave 21A: 128x128 pure-position draw with non-MOVA CMP c7 must strip discrete and preserve c7");
        }
    }
}

std::atomic<uint64_t> gTestRepeatStarMedalEvent{0U};

uint64_t PollTestRepeatStarMedalEvent() noexcept {
    return gTestRepeatStarMedalEvent.load(std::memory_order_relaxed);
}

void TestStarMedalPulseAndSlots() {
    gSection = "repeat star medal 60 FPS pulse curve, slot geometry, and projection transform";

    // 1. Pulse scale curve edge cases (0 ms, fast 75 ms pop-up to 1.30x, smooth 205 ms settle to 280 ms,
    //    negative, NaN/Inf).
    Require(Near(kStarMedalPulseDurationMs, 280.0F, 1e-6F) &&
                Near(kStarMedalPulseAttackMs, 75.0F, 1e-6F),
            "pulse timing constants must be 75 ms attack / 280 ms total");
    Require(Near(ComputeStarMedalPulseScale(0.0F), 1.0F, 1e-6F), "pulse at 0 ms must be 1.0");
    Require(Near(ComputeStarMedalPulseScale(-5.0F), 1.0F, 1e-6F), "pulse at negative ms must be 1.0");
    Require(Near(ComputeStarMedalPulseScale(280.0F), 1.0F, 1e-6F), "pulse at 280 ms must be 1.0");
    Require(Near(ComputeStarMedalPulseScale(500.0F), 1.0F, 1e-6F), "pulse past 280 ms must be 1.0");
    const auto bitFloat = [](uint32_t raw) noexcept {
        const volatile uint32_t bits = raw;
        return std::bit_cast<float>(static_cast<uint32_t>(bits));
    };
    Require(Near(ComputeStarMedalPulseScale(bitFloat(0x7FC00000U)), 1.0F, 1e-6F),
            "pulse on NaN must clamp to 1.0");
    Require(Near(ComputeStarMedalPulseScale(bitFloat(0x7F800000U)), 1.0F, 1e-6F),
            "pulse on +Inf must clamp to 1.0");
    Require(Near(ComputeStarMedalPulseScale(bitFloat(0xFF800000U)), 1.0F, 1e-6F),
            "pulse on -Inf must clamp to 1.0");
    Require(Near(ComputeStarMedalPulseScale(75.0F), 1.30F, 1e-4F), "pulse peak at 75 ms must reach 1.30");
    Require(ComputeStarMedalPulseScale(30.0F) > 1.12F &&
                ComputeStarMedalPulseScale(30.0F) < ComputeStarMedalPulseScale(75.0F) &&
                ComputeStarMedalPulseScale(200.0F) > 1.03F &&
                ComputeStarMedalPulseScale(200.0F) < ComputeStarMedalPulseScale(75.0F) &&
                ComputeStarMedalPulseScale(260.0F) > 1.005F &&
                ComputeStarMedalPulseScale(260.0F) < ComputeStarMedalPulseScale(200.0F),
            "pulse curve must pop up rapidly to 75 ms and ease out smoothly over 205 ms to 280 ms");

    // 2. 1-, 2-, and 3-medal slot geometry bounds and centers.
    {
        const auto s3 = ComputeCtrStarMedalSlots(90.0F);
        Require(s3.Count == 3U &&
                    Near(s3.Slots[0].ClipLeft, 105.0F) && Near(s3.Slots[0].ClipRight, 145.0F) &&
                    Near(s3.Slots[0].CenterX, 130.0F) && Near(s3.Slots[0].CenterY, 21.5F) &&
                    Near(s3.Slots[1].ClipLeft, 145.0F) && Near(s3.Slots[1].ClipRight, 175.0F) &&
                    Near(s3.Slots[1].CenterX, 160.0F) && Near(s3.Slots[1].CenterY, 21.5F) &&
                    Near(s3.Slots[2].ClipLeft, 175.0F) && Near(s3.Slots[2].ClipRight, 213.0F) &&
                    Near(s3.Slots[2].CenterX, 190.0F) && Near(s3.Slots[2].CenterY, 21.5F),
                "3-medal slot geometry mismatch");
        const auto s2 = ComputeCtrStarMedalSlots(60.0F);
        Require(s2.Count == 2U &&
                    Near(s2.Slots[0].ClipLeft, 105.0F) && Near(s2.Slots[0].ClipRight, 160.0F) &&
                    Near(s2.Slots[0].CenterX, 145.0F) && Near(s2.Slots[0].CenterY, 21.5F) &&
                    Near(s2.Slots[1].ClipLeft, 160.0F) && Near(s2.Slots[1].ClipRight, 213.0F) &&
                    Near(s2.Slots[1].CenterX, 175.0F) && Near(s2.Slots[1].CenterY, 21.5F),
                "2-medal slot geometry mismatch");
        const auto s1 = ComputeCtrStarMedalSlots(30.0F);
        Require(s1.Count == 1U &&
                    Near(s1.Slots[0].ClipLeft, 105.0F) && Near(s1.Slots[0].ClipRight, 213.0F) &&
                    Near(s1.Slots[0].CenterX, 160.0F) && Near(s1.Slots[0].CenterY, 21.5F),
                "1-medal slot geometry mismatch");
        Require(ComputeCtrStarMedalSlots(74.0F).Count == 3U &&
                    ComputeCtrStarMedalSlots(38.1F).Count == 2U &&
                    ComputeCtrStarMedalSlots(38.0F).Count == 1U,
                "medal count width thresholds mismatch");
        // Split filled/empty draws must resolve the full course slot count via
        // union bounds and CounterCollectCoinD symmetry invariants.
        Require(ComputeCtrStarMedalSlotsForBounds(115.0F, 205.0F, 145.0F, 175.0F).Count == 3U &&
                    ComputeCtrStarMedalSlotsForBounds(320.0F, 0.0F, 115.0F, 145.0F).Count == 3U &&
                    ComputeCtrStarMedalSlotsForBounds(320.0F, 0.0F, 175.0F, 205.0F).Count == 3U &&
                    ComputeCtrStarMedalSlotsForBounds(320.0F, 0.0F, 130.0F, 160.0F).Count == 2U &&
                    ComputeCtrStarMedalSlotsForBounds(320.0F, 0.0F, 160.0F, 190.0F).Count == 2U &&
                    ComputeCtrStarMedalSlotsForBounds(320.0F, 0.0F, 145.0F, 175.0F).Count == 1U,
                "ComputeCtrStarMedalSlotsForBounds split-draw slot counts mismatch");
    }

    // 3. End-to-end composer test: DP4 Star Medals draw stays single-submit when idle,
    //    splits into non-pulsing slots first + pulsing slot last with transformed row0/row1
    //    uniforms when RepeatStarMedalEvent advances, and does not re-trigger across Reset().
    {
        const StarboardCtr::TitleHooks savedHooks = StarboardCtr::GetTitleHooks();
        struct RestoreHooks {
            StarboardCtr::TitleHooks Prev;
            ~RestoreHooks() {
                gTestRepeatStarMedalEvent.store(0U, std::memory_order_relaxed);
                StarboardCtr::SetTitleHooks(Prev);
            }
        } restoreHooks{savedHooks};
        gTestRepeatStarMedalEvent.store(0U, std::memory_order_relaxed);
        StarboardCtr::TitleHooks testHooks = savedHooks;
        testHooks.Cheats.RepeatStarMedalEvent = &PollTestRepeatStarMedalEvent;
        StarboardCtr::SetTitleHooks(testHooks);

        Fixture fixture;
        auto& composer = *fixture.Composer;
        Stream stream(composer);

        // Project kSprites[StarMedals] ([112..205, 6..38], 3-medal width=93) with
        // DP4 rows c4-c7 (same pattern as MakeFrameCaptureCopyDraw) so
        // FindLowerProjectionFirstRow finds firstRow=4.
        Sm3dlPicaDrawPacket medalDraw = MakeDraw(StarMedals, Pass::Lower);
        {
            using namespace Asm;
            auto& sh = medalDraw.VertexShader;
            const std::array<uint32_t, 8> descriptors{
                Descriptor("x", "zzzz"),
                Descriptor("xyzw"),
                Descriptor("xy", "xyzw", "zwzw", "xyzw"),
                Descriptor("zw"),
                Descriptor("x", "xyzw", "xyzw"),
                Descriptor("y", "xyzw", "xyzw"),
                Descriptor("z", "xyzw", "xyzw"),
                Descriptor("w", "xyzw", "xyzw"),
            };
            const std::array<uint32_t, 9> program{
                F1(MOVA, 0, V(0), 0, 0),
                F1(MOV, R(1), C(kSpriteUniformBase), 0, 1, A0X),
                Mad(R(0), V(0), R(1), R(1), 2),
                F1(MOV, R(0), C(2), 0, 3),
                F1(DP4, O(0), C(4), R(0), 4),
                F1(DP4, O(0), C(5), R(0), 5),
                F1(DP4, O(0), C(6), R(0), 6),
                F1(DP4, O(0), C(7), R(0), 7),
                F2(END, 0, 0),
            };
            for (size_t i = 0U; i < program.size(); ++i) sh.Program[i] = program[i];
            for (size_t i = 0U; i < descriptors.size(); ++i) sh.Swizzles[i] = descriptors[i];
            sh.ProgramWordCount = program.size();
            sh.SwizzleWordCount = descriptors.size();
            sh.FloatUniforms[2] = {0.0F, 0.0F, 0.5F, 1.0F};
            sh.FloatUniforms[4] = {0.0F, -1.0F / 120.0F, 0.0F, 1.0F};
            sh.FloatUniforms[5] = {-1.0F / 160.0F, 0.0F, 0.0F, 1.0F};
            sh.FloatUniforms[6] = {0.0F, 0.0F, 1.0F, 0.0F};
            sh.FloatUniforms[7] = {0.0F, 0.0F, 0.0F, 1.0F};
        }

        std::vector<Sm3dlPicaDrawPacket> courseLower;
        for (const uint32_t sprite : kCourseSprites) {
            courseLower.push_back(sprite == StarMedals ? medalDraw : MakeDraw(sprite, Pass::Lower));
        }

        // Calibrate into Course scene; no pulse active -> single submit (2 upper + 3 lower = 5 draws).
        FeedCustomLowerFrame(stream, courseLower, 0U);
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, courseLower, 1U);
        {
            const auto idleBatch = fixture.Queue->TakePendingBatch();
            Require(composer.Scene() == CtrSingleScreenScene::Course && idleBatch.Draws.size() == 5U,
                    "idle Course star_medals must remain a single draw submit");
            Require(Near(idleBatch.Draws[2].Packet.VertexShader.FloatUniforms[4][1], -1.0F / 120.0F, 1e-5F) &&
                        Near(idleBatch.Draws[2].Packet.VertexShader.FloatUniforms[5][0], -1.0F / 160.0F, 1e-5F),
                    "idle star_medals projection rows must stay untouched");
        }

        // Trigger repeat Star Medal on slot 0 (leftmost medal, seq=1) near peak
        // and verify unclipped top headroom above lower-screen y=0!
        gTestRepeatStarMedalEvent.store((1ULL << 2U) | 0U, std::memory_order_relaxed);
        FeedCustomLowerFrame(stream, courseLower, 2U);
        (void)fixture.Queue->TakePendingBatch();
        std::this_thread::sleep_for(std::chrono::milliseconds(65));
        FeedCustomLowerFrame(stream, courseLower, 3U);
        {
            const auto pulseBatch = fixture.Queue->TakePendingBatch();
            // 2 upper + 3 split star_medals draws (slots 1, 2, then pulsing slot 0 last) + lives + reserve = 7 draws.
            Require(pulseBatch.Draws.size() == 7U,
                    "pulsing 3-medal Course draw must emit 2 non-pulsing slots + 1 pulsing slot");
            // Draws[2] and Draws[3]: non-pulsing slots 1 and 2 keep unmodified projection rows.
            for (size_t idx : {size_t{2}, size_t{3}}) {
                const auto& u = pulseBatch.Draws[idx].Packet.VertexShader.FloatUniforms;
                Require(Near(u[4][1], -1.0F / 120.0F, 1e-5F) && Near(u[4][3], 1.0F, 1e-5F) &&
                            Near(u[5][0], -1.0F / 160.0F, 1e-5F) && Near(u[5][3], 1.0F, 1e-5F) &&
                            pulseBatch.Draws[idx].State.Scissor.Mode == Sm3dlPicaScissorMode::Include,
                        "non-pulsing medal slots must emit first with normal projection uniforms and target clip");
            }
            // Draws[4]: pulsing slot 0 emitted LAST with scaled row0/row1 around (130, 21.5)
            // and unclipped upper-screen target scissor extending past lower-screen y=0!
            const auto& pDraw = pulseBatch.Draws[4];
            const auto& pu = pDraw.Packet.VertexShader.FloatUniforms;
            const float pRow0 = pu[4][1] / (-1.0F / 120.0F);
            const float pRow1 = pu[5][0] / (-1.0F / 160.0F);
            const float ndcX = 1.0F - 21.5F / 120.0F;
            const float ndcY = 1.0F - 130.0F / 160.0F;
            const float lowerYZeroTargetX =
                static_cast<float>(pDraw.State.Viewport.CornerX) +
                kCtrLowerScreenHeight * (pDraw.State.Viewport.HalfWidth / kCtrTargetHalfWidth);
            const uint16_t clampedTopX2 = static_cast<uint16_t>(
                std::clamp(std::ceil(lowerYZeroTargetX) - 1.0F, 0.0F, kCtrUpperScreenHeight - 1.0F));
            Require(pRow0 > 1.22F && pRow0 <= 1.301F && Near(pRow0, pRow1, 1e-4F) &&
                        Near(pu[4][3], pRow0 + (1.0F - pRow0) * ndcX, 1e-4F) &&
                        Near(pu[5][3], pRow1 + (1.0F - pRow1) * ndcY, 1e-4F) &&
                        pDraw.State.Scissor.Mode == Sm3dlPicaScissorMode::Include &&
                        pDraw.State.Scissor.X2 > clampedTopX2 &&
                        pDraw.State.Scissor.X2 <= static_cast<uint16_t>(kCtrUpperScreenHeight - 1.0F),
                    "pulsing slot 0 must expand above lower-screen y=0 with unclipped upper-screen headroom");
        }

        // Trigger repeat Star Medal on slot 1 (center medal, seq=2) as well.
        gTestRepeatStarMedalEvent.store((2ULL << 2U) | 1U, std::memory_order_relaxed);
        FeedCustomLowerFrame(stream, courseLower, 4U);
        (void)fixture.Queue->TakePendingBatch();
        std::this_thread::sleep_for(std::chrono::milliseconds(55));
        FeedCustomLowerFrame(stream, courseLower, 5U);
        {
            const auto pulseBatch = fixture.Queue->TakePendingBatch();
            // Slot 0 may still be settling alongside slot 1; find slot 1's pulsing draw (emitted last).
            const auto& pu = pulseBatch.Draws[4].Packet.VertexShader.FloatUniforms;
            const float pRow0 = pu[4][1] / (-1.0F / 120.0F);
            const float pRow1 = pu[5][0] / (-1.0F / 160.0F);
            const float ndcX = 1.0F - 21.5F / 120.0F;
            const float ndcY = 1.0F - 160.0F / 160.0F;
            Require(pulseBatch.Draws.size() == 7U &&
                        pRow0 > 1.15F && pRow0 <= 1.301F && Near(pRow0, pRow1, 1e-4F) &&
                        Near(pu[4][3], pRow0 + (1.0F - pRow0) * ndcX, 1e-4F) &&
                        Near(pu[5][3], pRow1 + (1.0F - pRow1) * ndcY, 1e-4F) &&
                        pulseBatch.Draws[4].State.Scissor.Mode == Sm3dlPicaScissorMode::Include,
                    "pulsing slot 1 must emit last with exact sub-pixel TransformNextDrawProjectionRows scaling");
        }

        // Trigger repeat Star Medal on slot 2 (rightmost medal, seq=3) and verify the
        // inner left scissor boundary strictly contains Medal 3's own rim (radius 13.0)
        // while strictly excluding Medal 2's scaled right outline (radius 16.09 from 190).
        composer.Reset();
        FeedCustomLowerFrame(stream, courseLower, 20U);
        (void)fixture.Queue->TakePendingBatch();
        gTestRepeatStarMedalEvent.store((3ULL << 2U) | 2U, std::memory_order_relaxed);
        FeedCustomLowerFrame(stream, courseLower, 21U);
        (void)fixture.Queue->TakePendingBatch();
        for (int step = 0; step < 5; ++step) {
            std::this_thread::sleep_for(std::chrono::milliseconds(35));
            FeedCustomLowerFrame(stream, courseLower, static_cast<uint32_t>(22 + step));
            const auto pulseBatch = fixture.Queue->TakePendingBatch();
            if (pulseBatch.Draws.size() != 7U) {
                continue;
            }
            const auto& pDraw = pulseBatch.Draws[4];
            const float p = pDraw.Packet.VertexShader.FloatUniforms[4][1] / (-1.0F / 120.0F);
            const float scaleY = pDraw.State.Viewport.HalfHeight / kCtrLowerTargetHalfHeight;
            const float ownRimY = static_cast<float>(pDraw.State.Viewport.CornerY) +
                                  (kCtrLowerScreenWidth - (190.0F - 13.0F * p)) * scaleY;
            const float neighborOutlineY = static_cast<float>(pDraw.State.Viewport.CornerY) +
                                           (kCtrLowerScreenWidth - (190.0F - 16.09F * p)) * scaleY;
            const float scissorLeftEdgeY = static_cast<float>(pDraw.State.Scissor.Y2) + 1.0F;
            Require(pDraw.State.Scissor.Mode == Sm3dlPicaScissorMode::Include &&
                        scissorLeftEdgeY > ownRimY && scissorLeftEdgeY < neighborOutlineY,
                    "pulsing slot 2 inner scissor must contain Medal 3 and strictly exclude Medal 2 outline");
        }

        // Savestate restore (Reset) with same event seq=2 must NOT re-trigger the pulse!
        composer.Reset();
        FeedCustomLowerFrame(stream, courseLower, 6U);
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, courseLower, 7U);
        {
            const auto restoredBatch = fixture.Queue->TakePendingBatch();
            Require(restoredBatch.Draws.size() == 5U,
                    "Reset() must sync mLastStarMedalEvent so unchanged seq does not re-trigger pulse");
        }

        // Split filled/empty draw regression ([FILLED(0), EMPTY(1), FILLED(2)]):
        // Draw A covers [115..205] (filled slots 0 & 2) and Draw B covers [145..175]
        // (empty slot 1 only). Picking up repeat Star Medal 0 must pulse slot 0 on
        // Draw A and leave Draw B (empty slot 1) unsplit and unscaled at 1.0x!
        {
            Sm3dlPicaDrawPacket emptySlot1Draw = medalDraw;
            emptySlot1Draw.VertexShader.FloatUniforms[kSpriteUniformBase + StarMedals] = {
                145.0F, 6.0F, 30.0F, 32.0F};
            std::vector<Sm3dlPicaDrawPacket> splitLower;
            for (const uint32_t sprite : kCourseSprites) {
                if (sprite == StarMedals) {
                    splitLower.push_back(medalDraw);
                    splitLower.push_back(emptySlot1Draw);
                } else {
                    splitLower.push_back(MakeDraw(sprite, Pass::Lower));
                }
            }
            FeedCustomLowerFrame(stream, splitLower, 8U);
            (void)fixture.Queue->TakePendingBatch();
            gTestRepeatStarMedalEvent.store((4ULL << 2U) | 0U, std::memory_order_relaxed);
            FeedCustomLowerFrame(stream, splitLower, 9U);
            (void)fixture.Queue->TakePendingBatch();
            std::this_thread::sleep_for(std::chrono::milliseconds(65));
            FeedCustomLowerFrame(stream, splitLower, 10U);
            const auto splitBatch = fixture.Queue->TakePendingBatch();
            // 2 upper + 3 split draws from Draw A + 1 unsplit Draw B + lives + reserve = 8 draws.
            Require(splitBatch.Draws.size() == 8U,
                    "split [filled 0&2] + [empty 1] pulse on slot 0 must not split or pulse empty slot 1");
            // Draw A's pulsing slot 0 is Draws[4]; Draw B (empty slot 1) is Draws[5] and must stay at 1.0x!
            const auto& uEmpty = splitBatch.Draws[5].Packet.VertexShader.FloatUniforms;
            Require(Near(uEmpty[4][1], -1.0F / 120.0F, 1e-5F) && Near(uEmpty[4][3], 1.0F, 1e-5F) &&
                        Near(uEmpty[5][0], -1.0F / 160.0F, 1e-5F) && Near(uEmpty[5][3], 1.0F, 1e-5F),
                    "empty Star Medal slot 1 draw must remain unscaled when slot 0 pulses");
        }
    }
}

// TitleCheatMemory::ReadBytes over a real NativeA32Memory: one bounds-checked
// copy inside a region, page-by-page across adjacent regions, false on an
// unmapped byte, and the same bytes as the Read32/Read8 fallback.
void TestGuestBulkRead() {
    constexpr uint32_t kBaseA = 0x10000000U; // 0x2000 bytes
    constexpr uint32_t kBaseB = 0x10002000U; // 0x1000 bytes, adjacent; 0x10003000 unmapped
    NativeA32Memory memory;
    std::string error;
    Require(memory.MapRegion({"bulk_a", kBaseA, 0x2000U, true, false, {}}, &error), error);
    Require(memory.MapRegion({"bulk_b", kBaseB, 0x1000U, true, false, {}}, &error), error);
    std::vector<uint8_t> pattern(0x3000U);
    for (size_t i = 0U; i < pattern.size(); ++i) {
        pattern[i] = static_cast<uint8_t>((i * 37U + 11U) ^ (i >> 8U));
    }
    Require(memory.WriteBytes(kBaseA, std::span<const uint8_t>(pattern.data(), 0x2000U)), "bulk fill a");
    Require(memory.WriteBytes(kBaseB, std::span<const uint8_t>(pattern.data() + 0x2000U, 0x1000U)),
            "bulk fill b");

    StarboardCtr::TitleCheatMemory fast{};
    fast.Context = &memory;
    fast.ReadBytesFn = [](void* ctx, uint32_t addr, void* dst, size_t len) noexcept {
        return StarboardCtr::ReadNativeGuestBytes(*static_cast<const NativeA32Memory*>(ctx), addr, dst, len);
    };
    StarboardCtr::TitleCheatMemory slow{};
    slow.Context = &memory;
    slow.Read8Fn = [](void* ctx, uint32_t addr, uint8_t* out) noexcept {
        return static_cast<NativeA32Memory*>(ctx)->Read8(addr, out);
    };
    slow.Read32Fn = [](void* ctx, uint32_t addr, uint32_t* out) noexcept {
        return static_cast<NativeA32Memory*>(ctx)->Read32(addr, out);
    };
    const auto check = [&](uint32_t addr, size_t len, const char* label) {
        std::vector<uint8_t> a(len, 0xCDU);
        std::vector<uint8_t> b(len, 0xEFU);
        Require(fast.ReadBytes(addr, a.data(), len), label);
        Require(slow.ReadBytes(addr, b.data(), len), label);
        Require(std::memcmp(a.data(), pattern.data() + (addr - kBaseA), len) == 0, label);
        Require(a == b, label);
    };
    check(kBaseA + 0x100U, 0x220U, "bulk read: aligned 0x220-byte struct");
    check(kBaseA + 0x103U, 37U, "bulk read: unaligned start and tail");
    check(kBaseA + 0xFF6U, 0x40U, "bulk read: crosses a page inside one region");
    check(kBaseA + 0x1FF3U, 0x41U, "bulk read: crosses into the adjacent region");
    check(kBaseA, 0x3000U, "bulk read: both regions whole");
    std::array<uint8_t, 0x20> tail{};
    Require(!fast.ReadBytes(kBaseB + 0xFF0U, tail.data(), tail.size()) &&
                !slow.ReadBytes(kBaseB + 0xFF0U, tail.data(), tail.size()),
            "bulk read: an unmapped tail fails on both paths");
    Require(!fast.ReadBytes(0x20000000U, tail.data(), 4U), "bulk read: unmapped start fails");
    Require(!fast.ReadBytes(0xFFFFFFF0U, tail.data(), tail.size()), "bulk read: a wrapping range fails");
    Require(fast.ReadBytes(0x20000000U, tail.data(), 0U), "bulk read: zero bytes succeed");
}

} // namespace

void TestLowerDrawProbeHelpers() {
    using Profile = CtrTitleProfile;
    Profile::LowerDrawProbe probe;
    probe.TextureWidth = 32U;
    probe.TextureHeight = 16U;
    probe.MinWidth = 14.0F;
    probe.MaxWidth = 18.0F;
    probe.MinHeight = 30.0F;
    probe.MaxHeight = 34.0F;
    Require(probe.Valid(), "a probe with a size range is valid");
    Require(!Profile::LowerDrawProbe{}.Valid(), "an empty probe is not valid");
    Require(probe.AcceptsTexture(32U, 16U) && !probe.AcceptsTexture(16U, 16U),
            "a probe takes only its own texture size");
    Require(probe.AcceptsSize(16.0F, 32.0F) && !probe.AcceptsSize(16.0F, 16.0F) &&
                !probe.AcceptsSize(47.0F, 75.0F),
            "a probe takes only sprites of its own drawn size");
    Profile::LowerDrawProbe anyTexture;
    anyTexture.MinWidth = 250.0F;
    anyTexture.MaxWidth = 520.0F;
    anyTexture.MinHeight = 250.0F;
    anyTexture.MaxHeight = 520.0F;
    Require(anyTexture.AcceptsTexture(256U, 256U) && anyTexture.AcceptsTexture(512U, 512U),
            "a probe without a texture size takes any texture");

    Profile profile;
    profile.AddLowerDrawProbe(Profile::LowerDrawProbe{});
    profile.AddLowerDrawProbe(probe);
    Require(profile.LowerDrawProbeCount == 1U && profile.LowerDrawProbes[0].TextureWidth == 32U,
            "only valid probes are kept, in order");

    const Profile::LowerProbeQuad quad{3U, -134.0F, -248.0F, 378.0F, 264.5F};
    const Profile::LowerProbeQuad back = Profile::UnpackLowerProbeQuad(Profile::PackLowerProbeQuad(quad));
    Require(back.Probe == 3U && Near(back.Left, -134.0F, 0.07F) && Near(back.Top, -248.0F, 0.07F) &&
                Near(back.Right, 378.0F, 0.07F) && Near(back.Bottom, 264.5F, 0.07F),
            "a quad survives packing to within an eighth of a pixel");
    const Profile::LowerProbeQuad far =
        Profile::UnpackLowerProbeQuad(Profile::PackLowerProbeQuad({1U, -9000.0F, 0.0F, 9000.0F, 12.8F}));
    Require(far.Probe == 1U && Near(far.Left, -2048.0F, 0.2F) && Near(far.Right, 2047.9F, 0.2F) &&
                Near(far.Bottom, 12.8F, 0.07F),
            "coordinates far off the screen are clamped, not wrapped");

    // Two sprites in one draw: each is found by its own six vertices.
    const std::array<std::array<float, 2>, 12> points{{
        {144.0F, 119.0F}, {160.0F, 119.0F}, {144.0F, 151.0F}, {144.0F, 151.0F}, {160.0F, 119.0F}, {160.0F, 151.0F},
        {175.0F, 76.0F},  {191.0F, 76.0F},  {175.0F, 108.0F}, {175.0F, 108.0F}, {191.0F, 76.0F},  {191.0F, 108.0F},
    }};
    const Profile::LowerProbeQuad first = Profile::LowerProbeSpriteBounds(points, 0U);
    const Profile::LowerProbeQuad second = Profile::LowerProbeSpriteBounds(points, 1U);
    Require(Near(first.Left, 144.0F) && Near(first.Top, 119.0F) && Near(first.Right, 160.0F) &&
                Near(first.Bottom, 151.0F),
            "the first sprite of a batched draw has its own bounds");
    Require(Near(second.Left, 175.0F) && Near(second.Top, 76.0F) && Near(second.Right, 191.0F) &&
                Near(second.Bottom, 108.0F),
            "the second sprite of a batched draw has its own bounds");
    Require(probe.AcceptsSize(first.Right - first.Left, first.Bottom - first.Top) &&
                probe.AcceptsSize(second.Right - second.Left, second.Bottom - second.Top),
            "each sprite of a batched draw passes the probe on its own");
    const Profile::LowerProbeQuad none = Profile::LowerProbeSpriteBounds(points, 2U);
    Require(none.Right == none.Left && none.Bottom == none.Top, "a sprite past the draw's end is empty");
}

void TestLowerPopupTouchPivotAndYieldDebounce() {
    Sm3dlNativeGame::CtrTitleProfile::LowerHudRegion region{};
    region.YieldToUpperUi = true;
    region.YieldDebouncePasses = 1U;
    Require(region.YieldDebouncePasses == 1U, "YieldDebouncePasses configures 2-pass debounce");

    // Verify OverlayDisableVirtualCursor defaults false and can be opted in.
    Sm3dlNativeGame::CtrTitleProfile profile = Sm3dlNativeGame::GenericTitleProfile(std::nullopt);
    Require(!profile.OverlayDisableVirtualCursor, "OverlayDisableVirtualCursor must default to false");
    profile.OverlayDisableVirtualCursor = true;
    Require(profile.OverlayDisableVirtualCursor, "OverlayDisableVirtualCursor opt-in must persist");
}

void TestCutscenePhotoWidescreenFrame() {
    gSection = "cutscene photo 16:9 WinFrame and native wide parallax layers";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    constexpr float kWide = 16.0F / 15.0F;
    composer.SetWidescreenFactor(kWide);
    Stream stream(composer);

    // Calibrate into Menu scene so upper draws pass through widescreen layout rules.
    FrameSpec menu;
    menu.LowerSprites = kMenuSprites;
    FeedFrame(stream, menu, 0U);
    (void)fixture.Queue->TakePendingBatch();

    auto encodeF24 = [](float v) -> uint32_t {
        const uint32_t bits = std::bit_cast<uint32_t>(v);
        if ((bits & 0x7FFFFFFFU) == 0U) return 0U;
        return ((bits >> 8U) & 0x800000U) | (((bits & 0x7FFFFFFFU) - 0x20000000U) >> 7U);
    };

    // Minimal perspective layout shader (rows c4..c7 -> FirstRow = 4 < kLayoutProjectionRowLimit).
    Sm3dlPicaShaderState shader;
    shader.Swizzles[0] = Asm::Descriptor("x");
    shader.Swizzles[1] = Asm::Descriptor("y");
    shader.Swizzles[2] = Asm::Descriptor("z");
    shader.Swizzles[3] = Asm::Descriptor("w");
    shader.SwizzleWordCount = 4U;
    shader.Program[0] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(4U), Asm::V(0), 0);
    shader.Program[1] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(5U), Asm::V(0), 1);
    shader.Program[2] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(6U), Asm::V(0), 2);
    shader.Program[3] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(7U), Asm::V(0), 3);
    shader.Program[4] = Asm::F2(Asm::END, 0, 0);
    shader.ProgramWordCount = 5U;

    constexpr uint32_t kScratchVboBase = 0x00070000U;
    uint32_t nextVboOffset = kScratchVboBase;
    auto makeLayoutDraw = [&](float x0, float y0, float x1, float y1, uint32_t vertexCount,
                              uint16_t texW, uint16_t texH) {
        std::vector<float> verts(static_cast<size_t>(vertexCount) * 4U, 0.0F);
        // Set bounding vertices across the draw so MeasureNdc sees exact [x0..x1] x [y0..y1] (w = -z = 1).
        for (uint32_t i = 0U; i < vertexCount; ++i) {
            const float x = (i & 1U) ? x1 : x0;
            const float y = (i & 2U) ? y1 : y0;
            verts[i * 4U + 0U] = x;
            verts[i * 4U + 1U] = y;
            verts[i * 4U + 2U] = -1.0F;
            verts[i * 4U + 3U] = 1.0F;
        }
        const uint32_t vboOff = nextVboOffset;
        nextVboOffset += static_cast<uint32_t>((verts.size() * sizeof(float) + 63U) & ~63U);
        Require(fixture.Memory.WriteBytes(
                    kGuestBase + vboOff,
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts.data()),
                                             verts.size() * sizeof(float))),
                "write cutscene photo test vertices");

        Sm3dlPicaDrawPacket pkt;
        pkt.VertexShader = shader;
        pkt.VertexShader.FloatUniforms[4] = {1.0F, 0.0F, 0.0F, 0.0F};
        pkt.VertexShader.FloatUniforms[5] = {0.0F, 1.0F, 0.0F, 0.0F};
        pkt.VertexShader.FloatUniforms[6] = {0.0F, 0.0F, 1.0F, 0.0F};
        pkt.VertexShader.FloatUniforms[7] = {0.0F, 0.0F, -1.0F, 0.0F}; // perspective w = -z
        pkt.Registers[0x11CU] = (kPhysicalBase + kDepthOffset) / 8U;
        pkt.Registers[0x11DU] = (kPhysicalBase + kColorOffset) / 8U;
        pkt.Registers[0x11EU] = 240U | (399U << 12U) | (1U << 24U);
        pkt.Registers[0x041U] = encodeF24(120.0F);
        pkt.Registers[0x043U] = encodeF24(200.0F);
        pkt.Registers[0x2BDU] = 1U;
        pkt.Registers[0x050U] = 0x03020100U;
        pkt.Registers[0x080U] = 1U; // texture unit 0 enabled
        pkt.Registers[0x082U] = (static_cast<uint32_t>(texW) << 16U) | static_cast<uint32_t>(texH);
        pkt.Registers[0x085U] = (kPhysicalBase + 0x00010000U) / 8U;
        pkt.Registers[0x107U] = 0x1F01U;
        pkt.Registers[0x200U] = (kPhysicalBase / 16U) << 1U;
        pkt.Registers[0x201U] = 0x0000000FU;
        pkt.Registers[0x202U] = 0U;
        pkt.Registers[0x203U] = vboOff;
        pkt.Registers[0x204U] = 0U;
        pkt.Registers[0x205U] = (16U << 16U) | (1U << 28U);
        pkt.Registers[0x228U] = vertexCount;
        return pkt;
    };

    auto makeHollowFrameDraw = [&](float outer, float inner, uint16_t texW, uint16_t texH) {
        // Realistic 24-vertex hollow 4-bar nw::lyt::Window frame: outer edge at +/-outer,
        // inner hole vertices at +/-inner (so MeasureNdc(..., cornersOnly=true) would abort!).
        std::vector<float> verts;
        verts.reserve(24U * 4U);
        auto pushQuad = [&](float ax0, float ay0, float ax1, float ay1) {
            const float pts[6][2] = {
                {ax0, ay0}, {ax1, ay0}, {ax0, ay1},
                {ax1, ay0}, {ax1, ay1}, {ax0, ay1},
            };
            for (const auto& p : pts) {
                verts.push_back(p[0]);
                verts.push_back(p[1]);
                verts.push_back(-1.0F);
                verts.push_back(1.0F);
            }
        };
        pushQuad(-outer, -outer, -inner, outer);
        pushQuad(inner, -outer, outer, outer);
        pushQuad(-inner, -outer, inner, -inner);
        pushQuad(-inner, inner, inner, outer);
        const uint32_t vboOff = nextVboOffset;
        nextVboOffset += static_cast<uint32_t>((verts.size() * sizeof(float) + 63U) & ~63U);
        Require(fixture.Memory.WriteBytes(
                    kGuestBase + vboOff,
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts.data()),
                                             verts.size() * sizeof(float))),
                "write hollow frame test vertices");
        Sm3dlPicaDrawPacket pkt = makeLayoutDraw(-outer, -outer, outer, outer, 24U, texW, texH);
        pkt.Registers[0x203U] = vboOff;
        return pkt;
    };

    // 1. Hollow 24-vertex 8x8 WinFrame covering exact 400x240 [-1, +1] with inner hole at +/-0.92
    //    -> MUST stretch to 16:9 (row5 untouched), proving cornersOnly=false works on real frames.
    const auto winFrame = makeHollowFrameDraw(1.0F, 0.92F, 8U, 8U);
    // 2. Oversized 24-vertex 8x8 WinWipeRing iris frame covering [-2.5, +2.5] -> MUST stay 1:1.
    const auto irisFrame = makeHollowFrameDraw(2.5F, 0.40F, 8U, 8U);
    // 3. 6-vertex 512x256 PicBG -> stretches cleanly to 16:9 (zero white sidebars).
    const auto picBg = makeLayoutDraw(-1.03F, -1.03F, 1.03F, 1.03F, 6U, 512U, 256U);
    // 4. 6-vertex foreground photo sprite (e.g. Tail Goomba inside WinFrame) -> stretches with WinFrame
    //    once photo-card mode is active so sprites never clip past the white frame.
    const auto picSprite = makeLayoutDraw(-0.4F, -0.8F, 0.4F, 0.8F, 6U, 128U, 128U);
    // 5. 6-vertex 8x8 PicFlash covering [-1.0, +1.0] -> stretches to 16:9.
    const auto picFlash = makeLayoutDraw(-1.0F, -1.0F, 1.0F, 1.0F, 6U, 8U, 8U);

    stream.Fill();
    stream.Draw(winFrame);
    stream.Draw(irisFrame);
    stream.Draw(picBg);
    stream.Draw(picSprite);
    stream.Draw(picFlash);
    stream.Interrupt();
    stream.Transfer(kColorOffset, kLeftFramebufferOffsets[1], kUpperTransferSize);
    stream.Fill();
    stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
    stream.Interrupt();
    stream.Transfer(kColorOffset, kRightFramebufferOffsets[1], kUpperTransferSize);
    stream.Fill();
    for (const uint32_t sprite : kMenuSprites) stream.Draw(MakeDraw(sprite, Pass::Lower));
    stream.Interrupt();
    stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);

    const auto batch = fixture.Queue->TakePendingBatch();
    Require(batch.Draws.size() >= 5U, "expected 5 cutscene photo draws in batch");
    Require(Near(batch.Draws[0].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F),
            "hollow 24-vertex 8x8 WinFrame [-1, +1] must stretch to 16:9");
    Require(Near(batch.Draws[1].Packet.VertexShader.FloatUniforms[5][1], 1.0F / kWide, 1e-4F),
            "oversized 24-vertex WinWipeRing iris frame must stay widened 1:1");
    Require(Near(batch.Draws[2].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F),
            "512x256 PicBG must stretch cleanly edge-to-edge to 16:9");
    Require(Near(batch.Draws[3].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F),
            "foreground photo sprite must stretch in lockstep with WinFrame");
    Require(Near(batch.Draws[4].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F),
            "exact 400x240 PicFlash quad must stretch to 16:9");

    // Wave 21A: In Unknown scene (no recognized lower sprites), a perspective layout
    // 24-vertex 8x8 WinWipeRingLT iris frame with RadiusY=568 triggers NoteUpperIris via
    // UpperRuleMayApply, keeping fullscreen-spanning 128x128 WinWipeRingC and 128x256
    // WipeMario unstretched (fillsView=false, row5[1] == 1/kWide) both after WinWipeRingLT
    // AND before WinWipeRingLT on the following frame (mPrevUpperIris.RadiusY=568).
    {
        Fixture unknownFix;
        auto& unkComposer = *unknownFix.Composer;
        unkComposer.SetWidescreenFactor(kWide);
        Stream unkStream(unkComposer);
        uint32_t unkVboOff = kScratchVboBase;

        auto makeUnkLayoutDraw = [&](float minX, float minY, float maxX, float maxY, uint32_t vertexCount,
                                     uint16_t texW, uint16_t texH) {
            std::vector<float> verts(static_cast<size_t>(vertexCount) * 4U, 0.0F);
            for (uint32_t i = 0U; i < vertexCount; ++i) {
                verts[i * 4U + 0U] = (i & 1U) ? maxX : minX;
                verts[i * 4U + 1U] = (i & 2U) ? maxY : minY;
                verts[i * 4U + 2U] = -1.0F;
                verts[i * 4U + 3U] = 1.0F;
            }
            const uint32_t vboOff = unkVboOff;
            unkVboOff += static_cast<uint32_t>((verts.size() * sizeof(float) + 63U) & ~63U);
            Require(unknownFix.Memory.WriteBytes(
                        kGuestBase + vboOff,
                        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts.data()),
                                                 verts.size() * sizeof(float))),
                    "write wave21a unknown iris vertices");
            Sm3dlPicaDrawPacket pkt;
            pkt.VertexShader = shader;
            pkt.VertexShader.FloatUniforms[4] = {1.0F, 0.0F, 0.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[5] = {0.0F, 1.0F, 0.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[6] = {0.0F, 0.0F, 1.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[7] = {0.0F, 0.0F, -1.0F, 0.0F};
            pkt.Registers[0x11CU] = (kPhysicalBase + kDepthOffset) / 8U;
            pkt.Registers[0x11DU] = (kPhysicalBase + kColorOffset) / 8U;
            pkt.Registers[0x11EU] = 240U | (399U << 12U) | (1U << 24U);
            pkt.Registers[0x041U] = encodeF24(120.0F);
            pkt.Registers[0x043U] = encodeF24(200.0F);
            pkt.Registers[0x2BDU] = 1U;
            pkt.Registers[0x050U] = 0x03020100U;
            pkt.Registers[0x080U] = 1U;
            pkt.Registers[0x082U] = (static_cast<uint32_t>(texW) << 16U) | static_cast<uint32_t>(texH);
            pkt.Registers[0x085U] = (kPhysicalBase + 0x00010000U) / 8U;
            pkt.Registers[0x107U] = 0x1F01U;
            pkt.Registers[0x200U] = (kPhysicalBase / 16U) << 1U;
            pkt.Registers[0x201U] = 0x0000000FU;
            pkt.Registers[0x202U] = 0U;
            pkt.Registers[0x203U] = vboOff;
            pkt.Registers[0x204U] = 0U;
            pkt.Registers[0x205U] = (16U << 16U) | (1U << 28U);
            pkt.Registers[0x228U] = vertexCount;
            return pkt;
        };

        auto makeUnkIrisRingLt = [&](float holeHalfPx) {
            // Presented x = (1 - ndcY) * 200, presented y = (1 - ndcX) * 120.
            // Build an exact 24-vertex square hollow frame with inner half-size holeHalfPx
            // and outer margin 405.5 px (matching NoteUpperIris's kIrisMargin = 811.0 px).
            constexpr float kMarginPx = 405.5F;
            const float px0 = 200.0F - holeHalfPx - kMarginPx;
            const float px1 = 200.0F - holeHalfPx;
            const float px2 = 200.0F + holeHalfPx;
            const float px3 = 200.0F + holeHalfPx + kMarginPx;
            const float py0 = 120.0F - holeHalfPx - kMarginPx;
            const float py1 = 120.0F - holeHalfPx;
            const float py2 = 120.0F + holeHalfPx;
            const float py3 = 120.0F + holeHalfPx + kMarginPx;
            const auto toNdcX = [](float py) { return 1.0F - py / 120.0F; };
            const auto toNdcY = [](float px) { return 1.0F - px / 200.0F; };
            std::vector<float> verts;
            verts.reserve(24U * 4U);
            auto pushQuad = [&](float ax0, float ay0, float ax1, float ay1) {
                const float xLo = toNdcX(ay1);
                const float xHi = toNdcX(ay0);
                const float yLo = toNdcY(ax1);
                const float yHi = toNdcY(ax0);
                const float pts[6][2] = {
                    {xLo, yLo}, {xHi, yLo}, {xLo, yHi},
                    {xHi, yLo}, {xHi, yHi}, {xLo, yHi},
                };
                for (const auto& p : pts) {
                    verts.push_back(p[0]);
                    verts.push_back(p[1]);
                    verts.push_back(-1.0F);
                    verts.push_back(1.0F);
                }
            };
            pushQuad(px0, py0, px1, py3);
            pushQuad(px2, py0, px3, py3);
            pushQuad(px1, py0, px2, py1);
            pushQuad(px1, py2, px2, py3);
            const uint32_t vboOff = unkVboOff;
            unkVboOff += static_cast<uint32_t>((verts.size() * sizeof(float) + 63U) & ~63U);
            Require(unknownFix.Memory.WriteBytes(
                        kGuestBase + vboOff,
                        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts.data()),
                                                 verts.size() * sizeof(float))),
                    "write wave21a unknown iris ringLT vertices");
            Sm3dlPicaDrawPacket pkt = makeUnkLayoutDraw(-1.0F, -1.0F, 1.0F, 1.0F, 24U, 8U, 8U);
            pkt.Registers[0x203U] = vboOff;
            return pkt;
        };

        const auto irisLt568 = makeUnkIrisRingLt(568.0F);
        const auto irisLt540 = makeUnkIrisRingLt(540.0F);
        auto ringCFull = makeUnkLayoutDraw(-1.5F, -1.5F, 1.5F, 1.5F, 6U, 128U, 128U);
        ringCFull.Registers[0x08EU] = 11U; // A4 iris mask
        auto wipeMarioFull = makeUnkLayoutDraw(-1.5F, -1.5F, 1.5F, 1.5F, 6U, 128U, 256U);
        wipeMarioFull.Registers[0x08EU] = 11U; // A4 iris mask
        auto wipeLuigiFull = makeUnkLayoutDraw(-1.5F, -1.5F, 1.5F, 1.5F, 6U, 256U, 256U);
        wipeLuigiFull.Registers[0x08EU] = 8U; // A8 iris mask

        // Frame 1 (Unknown scene): WinWipeRingLT(24v 8x8, RadiusY=568) MUST trigger NoteUpperIris
        // so WinWipeRingC (128x128), WipeMario (128x256), and WipeLuigi (256x256) keep fillsView=false (1/kWide).
        Require(unkComposer.Scene() == CtrSingleScreenScene::Unknown,
                "Wave 21A: fresh composer must be in Unknown scene");
        unkStream.Fill();
        unkStream.Draw(irisLt568);
        unkStream.Draw(ringCFull);
        unkStream.Draw(wipeMarioFull);
        unkStream.Draw(wipeLuigiFull);
        unkStream.Interrupt();
        unkStream.Transfer(kColorOffset, kLeftFramebufferOffsets[0], kUpperTransferSize);
        unkStream.Fill();
        unkStream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        unkStream.Interrupt();
        unkStream.Transfer(kColorOffset, kRightFramebufferOffsets[0], kUpperTransferSize);
        unkStream.Fill();
        unkStream.Draw(MakeDraw(UpperQuad, Pass::Lower));
        unkStream.Interrupt();
        unkStream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
        {
            const auto b1 = unknownFix.Queue->TakePendingBatch();
            Require(b1.Draws.size() >= 4U &&
                        Near(b1.Draws[1].Packet.VertexShader.FloatUniforms[5][1], 1.0F / kWide, 1e-4F) &&
                        Near(b1.Draws[2].Packet.VertexShader.FloatUniforms[5][1], 1.0F / kWide, 1e-4F) &&
                        Near(b1.Draws[3].Packet.VertexShader.FloatUniforms[5][1], 1.0F / kWide, 1e-4F),
                    "Wave 21A/22: 24v 8x8 WinWipeRingLT in Unknown scene must trigger NoteUpperIris and keep 128x128/128x256/256x256 fillsView=false");
        }

        // Frame 2 (Unknown scene): WinWipeRingC, WipeMario, and WipeLuigi drawn BEFORE WinWipeRingLT
        // while mPrevUpperIris.RadiusY == 568 (> 260) MUST STILL keep fillsView=false (1/kWide).
        unkStream.Fill();
        unkStream.Draw(ringCFull);
        unkStream.Draw(wipeMarioFull);
        unkStream.Draw(wipeLuigiFull);
        unkStream.Draw(irisLt540);
        unkStream.Interrupt();
        unkStream.Transfer(kColorOffset, kLeftFramebufferOffsets[1], kUpperTransferSize);
        unkStream.Fill();
        unkStream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        unkStream.Interrupt();
        unkStream.Transfer(kColorOffset, kRightFramebufferOffsets[1], kUpperTransferSize);
        unkStream.Fill();
        unkStream.Draw(MakeDraw(UpperQuad, Pass::Lower));
        unkStream.Interrupt();
        unkStream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
        {
            const auto b2 = unknownFix.Queue->TakePendingBatch();
            Require(b2.Draws.size() >= 4U &&
                        Near(b2.Draws[0].Packet.VertexShader.FloatUniforms[5][1], 1.0F / kWide, 1e-4F) &&
                        Near(b2.Draws[1].Packet.VertexShader.FloatUniforms[5][1], 1.0F / kWide, 1e-4F) &&
                        Near(b2.Draws[2].Packet.VertexShader.FloatUniforms[5][1], 1.0F / kWide, 1e-4F),
                    "Wave 21A/22: WinWipeRingC/WipeMario/WipeLuigi BEFORE WinWipeRingLT at RadiusY=568 must keep fillsView=false");
        }

        // Wave 23: Story postcard dismiss iris wipe (A press on Luigi/Koopa/Boo card).
        // Character layers (128x128 / 128x256 / 256x256) drawn BEFORE WinFrame MUST stay
        // stretched (FloatUniforms[5][1] == 1.0F) even when mPrevUpperIris.RadiusY > 0,
        // while WinWipeRingC drawn AFTER WinFrame stays unstretched (1.0F / kWide).
        auto makeExactPhotoFrame = [&]() {
            std::vector<float> verts;
            verts.reserve(24U * 4U);
            auto pushQuad = [&](float x0, float y0, float x1, float y1) {
                const float pts[6][2] = {
                    {x0, y0}, {x1, y0}, {x0, y1},
                    {x1, y0}, {x1, y1}, {x0, y1},
                };
                for (const auto& p : pts) {
                    verts.push_back(p[0]);
                    verts.push_back(p[1]);
                    verts.push_back(-1.0F);
                    verts.push_back(1.0F);
                }
            };
            pushQuad(-1.0F, -1.0F, -0.92F, 1.0F);
            pushQuad(0.92F, -1.0F, 1.0F, 1.0F);
            pushQuad(-0.92F, -1.0F, 0.92F, -0.92F);
            pushQuad(-0.92F, 0.92F, 0.92F, 1.0F);
            const uint32_t vboOff = unkVboOff;
            unkVboOff += static_cast<uint32_t>((verts.size() * sizeof(float) + 63U) & ~63U);
            Require(unknownFix.Memory.WriteBytes(
                        kGuestBase + vboOff,
                        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts.data()),
                                                 verts.size() * sizeof(float))),
                    "write wave23 exact photo WinFrame vertices");
            Sm3dlPicaDrawPacket pkt = makeUnkLayoutDraw(-1.0F, -1.0F, 1.0F, 1.0F, 24U, 8U, 8U);
            pkt.Registers[0x203U] = vboOff;
            return pkt;
        };
        const auto photoWinFrame = makeExactPhotoFrame();
        auto picKoopa = makeUnkLayoutDraw(-0.4F, -0.7F, 0.4F, -0.1F, 6U, 128U, 128U);
        picKoopa.Registers[0x08EU] = 13U; // ETC1A4 postcard artwork sprite
        auto picLuigi = makeUnkLayoutDraw(-0.5F, -0.4F, 0.5F, 0.4F, 6U, 128U, 256U);
        picLuigi.Registers[0x08EU] = 13U; // ETC1A4 postcard artwork sprite
        auto picBoo = makeUnkLayoutDraw(-0.4F, 0.2F, 0.4F, 0.8F, 6U, 256U, 256U);
        picBoo.Registers[0x08EU] = 13U; // ETC1A4 postcard artwork sprite

        // Prime postcard + closing iris (Frame 3): establishes mPrevUpperPhotoFrameActive and mPrevUpperIris.
        unkStream.Fill();
        unkStream.Draw(picKoopa);
        unkStream.Draw(picLuigi);
        unkStream.Draw(picBoo);
        unkStream.Draw(photoWinFrame);
        unkStream.Draw(ringCFull);
        unkStream.Draw(irisLt568);
        unkStream.Interrupt();
        unkStream.Transfer(kColorOffset, kLeftFramebufferOffsets[0], kUpperTransferSize);
        unkStream.Fill();
        unkStream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        unkStream.Interrupt();
        unkStream.Transfer(kColorOffset, kRightFramebufferOffsets[0], kUpperTransferSize);
        unkStream.Fill();
        unkStream.Draw(MakeDraw(UpperQuad, Pass::Lower));
        unkStream.Interrupt();
        unkStream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
        (void)unknownFix.Queue->TakePendingBatch();

        // Frame 4: both mPrevUpperPhotoFrameActive and mPrevUpperIris are active.
        unkStream.Fill();
        unkStream.Draw(picKoopa);
        unkStream.Draw(picLuigi);
        unkStream.Draw(picBoo);
        unkStream.Draw(photoWinFrame);
        unkStream.Draw(ringCFull);
        unkStream.Draw(irisLt540);
        unkStream.Interrupt();
        unkStream.Transfer(kColorOffset, kLeftFramebufferOffsets[1], kUpperTransferSize);
        unkStream.Fill();
        unkStream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        unkStream.Interrupt();
        unkStream.Transfer(kColorOffset, kRightFramebufferOffsets[1], kUpperTransferSize);
        unkStream.Fill();
        unkStream.Draw(MakeDraw(UpperQuad, Pass::Lower));
        unkStream.Interrupt();
        unkStream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
        {
            const auto b4 = unknownFix.Queue->TakePendingBatch();
            Require(b4.Draws.size() >= 6U &&
                        Near(b4.Draws[0].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F) &&
                        Near(b4.Draws[1].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F) &&
                        Near(b4.Draws[2].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F) &&
                        Near(b4.Draws[3].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F) &&
                        Near(b4.Draws[4].Packet.VertexShader.FloatUniforms[5][1], 1.0F / kWide, 1e-4F),
                    "Wave 23: postcard characters before WinFrame stay stretched 16:9 during iris wipe while post-WinFrame WinWipeRingC stays 1:1");
        }
    }
}

void TestOffscreenParkedLayoutBookCoverStaysStretched() {
    gSection = "parked off-screen layout book cover stays stretched before PhotoAlbumMenu activates";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    constexpr float kWide = 16.0F / 15.0F;
    composer.SetWidescreenFactor(kWide);
    Stream stream(composer);

    // Stay in Course (PhotoAlbumMenu has NOT activated yet).
    std::vector<Sm3dlPicaDrawPacket> courseLower;
    for (const uint32_t sprite : kCourseSprites) courseLower.push_back(MakeDraw(sprite, Pass::Lower));
    FeedCustomLowerFrame(stream, courseLower, 0U);
    (void)fixture.Queue->TakePendingBatch();
    FeedCustomLowerFrame(stream, courseLower, 1U);
    (void)fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Course,
            "expected Course scene before PhotoAlbumMenu activates");

    auto encodeF24 = [](float v) -> uint32_t {
        const uint32_t bits = std::bit_cast<uint32_t>(v);
        if ((bits & 0x7FFFFFFFU) == 0U) return 0U;
        return ((bits >> 8U) & 0x800000U) | (((bits & 0x7FFFFFFFU) - 0x20000000U) >> 7U);
    };

    auto makePerspShader = [](uint32_t firstRow) {
        Sm3dlPicaShaderState shader;
        shader.Swizzles[0] = Asm::Descriptor("x");
        shader.Swizzles[1] = Asm::Descriptor("y");
        shader.Swizzles[2] = Asm::Descriptor("z");
        shader.Swizzles[3] = Asm::Descriptor("w");
        shader.SwizzleWordCount = 4U;
        shader.Program[0] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(firstRow + 0U), Asm::V(0), 0);
        shader.Program[1] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(firstRow + 1U), Asm::V(0), 1);
        shader.Program[2] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(firstRow + 2U), Asm::V(0), 2);
        shader.Program[3] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(firstRow + 3U), Asm::V(0), 3);
        shader.Program[4] = Asm::F2(Asm::END, 0, 0);
        shader.ProgramWordCount = 5U;
        return shader;
    };

    const Sm3dlPicaShaderState layoutShader = makePerspShader(4U);
    const Sm3dlPicaShaderState worldShader = makePerspShader(86U);
    uint32_t nextVboOffset = 0x00078000U;
    auto makeQuad = [&](bool isLayout, float x0, float y0, float x1, float y1,
                        uint32_t vertexCount, uint16_t texW, uint16_t texH) {
        std::vector<float> verts(static_cast<size_t>(vertexCount) * 4U, 0.0F);
        for (uint32_t i = 0U; i < vertexCount; ++i) {
            verts[i * 4U + 0U] = (i & 1U) ? x1 : x0;
            verts[i * 4U + 1U] = (i & 2U) ? y1 : y0;
            verts[i * 4U + 2U] = -1.0F;
            verts[i * 4U + 3U] = 1.0F;
        }
        const uint32_t vboOff = nextVboOffset;
        nextVboOffset += static_cast<uint32_t>((verts.size() * sizeof(float) + 63U) & ~63U);
        Require(fixture.Memory.WriteBytes(
                    kGuestBase + vboOff,
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts.data()),
                                             verts.size() * sizeof(float))),
                "write parked book cover test vertices");
        const uint32_t firstRow = isLayout ? 4U : 86U;
        Sm3dlPicaDrawPacket pkt;
        pkt.VertexShader = isLayout ? layoutShader : worldShader;
        pkt.VertexShader.FloatUniforms[firstRow + 0U] = {1.0F, 0.0F, 0.0F, 0.0F};
        pkt.VertexShader.FloatUniforms[firstRow + 1U] = {0.0F, 1.0F, 0.0F, 0.0F};
        pkt.VertexShader.FloatUniforms[firstRow + 2U] = {0.0F, 0.0F, 1.0F, 0.0F};
        pkt.VertexShader.FloatUniforms[firstRow + 3U] = {0.0F, 0.0F, -1.0F, 0.0F};
        pkt.Registers[0x11CU] = (kPhysicalBase + kDepthOffset) / 8U;
        pkt.Registers[0x11DU] = (kPhysicalBase + kColorOffset) / 8U;
        pkt.Registers[0x11EU] = 240U | (399U << 12U) | (1U << 24U);
        pkt.Registers[0x041U] = encodeF24(120.0F);
        pkt.Registers[0x043U] = encodeF24(200.0F);
        pkt.Registers[0x2BDU] = 1U;
        pkt.Registers[0x050U] = 0x03020100U;
        pkt.Registers[0x080U] = 1U;
        pkt.Registers[0x082U] = (static_cast<uint32_t>(texW) << 16U) | static_cast<uint32_t>(texH);
        pkt.Registers[0x085U] = (kPhysicalBase + 0x00010000U) / 8U;
        pkt.Registers[0x107U] = 0x1F01U;
        pkt.Registers[0x200U] = (kPhysicalBase / 16U) << 1U;
        pkt.Registers[0x201U] = 0x0000000FU;
        pkt.Registers[0x202U] = 0U;
        pkt.Registers[0x203U] = vboOff;
        pkt.Registers[0x204U] = 0U;
        pkt.Registers[0x205U] = (16U << 16U) | (1U << 28U);
        pkt.Registers[0x228U] = vertexCount;
        return pkt;
    };

    // Rotated 3DS framebuffer: NDC Y = 1 - x/200 (right edge x=400 => NDC Y=-1.0),
    // NDC X = 1 - y/120 (top/bottom edges y=0..240 => NDC X=+1..-1).
    // 0: 6-vertex partial-height layout cover parked wholly right of view (MaxY = -1.0).
    const auto cover6 = makeQuad(true, -0.8F, -2.2F, 0.8F, -1.0F, 6U, 256U, 256U);
    // 1: 24-vertex textured layout cover parked wholly right of view (MaxY = -1.02).
    const auto cover24 = makeQuad(true, -0.95F, -2.5F, 0.95F, -1.02F, 24U, 256U, 256U);
    // 2: 6-vertex layout draw partly inside view (MaxY = -0.6) -> stays widened 1:1.
    const auto slidingIn = makeQuad(true, -0.8F, -1.4F, 0.8F, -0.6F, 6U, 256U, 256U);
    // 3: 12-vertex non-layout 3D world partial-height quad beside view -> stays widened 1:1.
    const auto worldSide = makeQuad(false, -0.8F, -2.2F, 0.8F, -1.0F, 12U, 256U, 256U);

    // 4: WipeBook PicBookCover (16x16, y=-30..270 => NDC X [-1.25, +1.25]) sliding
    //    into view, followed by sibling PicStar and PicLine (12 vertices). All three
    //    must stretch together in 16:9 lockstep without snapping at PhotoAlbumMenu.
    const auto bookCover = makeQuad(true, -1.25F, -1.4F, 1.25F, 0.2F, 6U, 16U, 16U);
    const auto bookStar = makeQuad(true, -0.95F, -0.6F, 0.25F, 0.1F, 6U, 128U, 128U);
    const auto bookLine = makeQuad(true, -1.1F, -1.0F, 0.85F, 0.3F, 12U, 128U, 128U);

    FeedCustomLowerFrame(stream, courseLower, 2U, {cover6, cover24, slidingIn, worldSide});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() >= 6U, "expected 2 base + 4 parked book cover test draws");
        Require(Near(batch.Draws[2].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F),
                "parked 6-vertex partial-height layout cover must stay stretched off-screen");
        Require(Near(batch.Draws[3].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F),
                "parked 24-vertex textured layout cover must stay stretched off-screen");
        Require(Near(batch.Draws[4].Packet.VertexShader.FloatUniforms[5][1], 1.0F / kWide, 1e-4F),
                "partially visible layout draw sliding into view must stay widened 1:1");
        Require(Near(batch.Draws[5].Packet.VertexShader.FloatUniforms[87][1], 1.0F / kWide, 1e-4F),
                "non-layout 3D world partial-height quad beside view must stay widened 1:1");
    }

    FeedCustomLowerFrame(stream, courseLower, 3U, {bookCover, bookStar, bookLine});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() >= 5U, "expected 2 base + 3 WipeBook draws");
        Require(Near(batch.Draws[2].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F),
                "WipeBook PicBookCover must stretch to 16:9 while sliding in");
        Require(Near(batch.Draws[3].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F),
                "WipeBook PicStar must stretch in lockstep with PicBookCover");
        Require(Near(batch.Draws[4].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F),
                "WipeBook PicLine must stretch in lockstep with PicBookCover");
    }
}

void TestCoinShineVsWorldAuraDiscriminator() {
    gSection = "coin shine vs 3D Red Ring aura discriminator";
    Fixture fixture;
    auto& composer = *fixture.Composer;
    Stream stream(composer);

    std::vector<Sm3dlPicaDrawPacket> courseLower;
    for (const uint32_t sprite : kCourseSprites) courseLower.push_back(MakeDraw(sprite, Pass::Lower));

    // Learn Course scene.
    FeedCustomLowerFrame(stream, courseLower, 0U);
    (void)fixture.Queue->TakePendingBatch();
    FeedCustomLowerFrame(stream, courseLower, 1U);
    const auto baselineBatch = fixture.Queue->TakePendingBatch();
    Require(composer.Scene() == CtrSingleScreenScene::Course && baselineBatch.Draws.size() == 5U,
            "failed to learn Course scene");
    const Sm3dlPicaViewportState nativeUpperVp = baselineBatch.Draws[0].State.Viewport;

    auto makeLayoutDraw = [](Rect upperBounds, uint16_t texW, uint16_t texH, bool ortho = false,
                             bool stencilEnabled = false) {
        using namespace Asm;
        Sm3dlPicaDrawPacket packet = MakeDraw(UpperQuad, Pass::Upper);
        auto& shader = packet.VertexShader;
        const std::array<uint32_t, 6> descriptors{
            Descriptor("xyzw"),
            Descriptor("xy", "yxyx", "xyzw", "zwzw"),
            Descriptor("x", "xyzw", "xyzw"),
            Descriptor("y", "xyzw", "xyzw"),
            Descriptor("z", "xyzw", "xyzw"),
            Descriptor("w", "xyzw", "xyzw"),
        };
        const std::array<uint32_t, 8> program{
            F1(MOV, R(0), C(8), 0, 0),
            F1(MOV, R(1), C(9), 0, 0),
            Mad(R(0), V(0), C(9), R(1), 1),
            F1(DP4, O(0), C(4), R(0), 2),
            F1(DP4, O(0), C(5), R(0), 3),
            F1(DP4, O(0), C(6), R(0), 4),
            F1(DP4, O(0), C(7), R(0), 5),
            F2(END, 0, 0),
        };
        for (size_t i = 0U; i < program.size(); ++i) shader.Program[i] = program[i];
        for (size_t i = 0U; i < descriptors.size(); ++i) shader.Swizzles[i] = descriptors[i];
        shader.ProgramWordCount = program.size();
        shader.SwizzleWordCount = descriptors.size();
        const float ndcMaxX = 1.0F - upperBounds.Top / 120.0F;
        const float ndcMinX = 1.0F - upperBounds.Bottom / 120.0F;
        const float ndcMaxY = 1.0F - upperBounds.Left / 200.0F;
        const float ndcMinY = 1.0F - upperBounds.Right / 200.0F;
        const float spanX = ndcMaxX - ndcMinX;
        const float spanY = ndcMaxY - ndcMinY;
        const float centerX = 0.5F * (ndcMaxX + ndcMinX);
        const float centerY = 0.5F * (ndcMaxY + ndcMinY);
        shader.FloatUniforms[8] = {0.0F, 0.0F, -1.0F, 1.0F};
        shader.FloatUniforms[9] = {-spanX, -spanY, 0.5F * spanX, 0.5F * spanY};
        if (ortho) {
            shader.FloatUniforms[4] = {1.0F, 0.0F, 0.0F, centerX};
            shader.FloatUniforms[5] = {0.0F, 1.0F, 0.0F, centerY};
            shader.FloatUniforms[6] = {0.0F, 0.0F, 0.5F, 0.0F};
            shader.FloatUniforms[7] = {0.0F, 0.0F, 0.0F, 1.0F};
        } else {
            shader.FloatUniforms[4] = {1.0F, 0.0F, -centerX, 0.0F};
            shader.FloatUniforms[5] = {0.0F, 1.0F, -centerY, 0.0F};
            shader.FloatUniforms[6] = {0.0F, 0.0F, -0.5F, 0.0F};
            shader.FloatUniforms[7] = {0.0F, 0.0F, -1.0F, 0.0F};
        }
        packet.Registers[0x082U] = (static_cast<uint32_t>(texW) << 16U) | static_cast<uint32_t>(texH);
        packet.Registers[0x107U] = 0x00000F40U;
        if (stencilEnabled) {
            packet.Registers[0x105U] = 1U;
        }
        return packet;
    };

    auto makeCameraEffectDraw = [](Rect upperBounds, uint32_t vertexCount, uint32_t depthColorMask,
                                   float c87Z = 0.0F, float c90W = 0.0F,
                                   float c88Z = 2.4485281F, float c88W = 564.4996F,
                                   float c92W = -289.70563F) {
        using namespace Asm;
        Sm3dlPicaDrawPacket packet = MakeDraw(UpperQuad, Pass::Upper);
        auto& shader = packet.VertexShader;
        const std::array<uint32_t, 6> descriptors{
            Descriptor("xyzw"),
            Descriptor("xy", "xyzw", "xyzw", "zwzw"),
            Descriptor("x", "xyzw", "xyzw"),
            Descriptor("y", "xyzw", "xyzw"),
            Descriptor("z", "xyzw", "xyzw"),
            Descriptor("w", "xyzw", "xyzw"),
        };
        const std::array<uint32_t, 12> program{
            F1(MOV, R(0), C(3), 0, 0),
            F1(MOV, R(1), C(4), 0, 0),
            Mad(R(0), V(0), C(4), R(1), 1),
            F1(MOV, R(2), C(3), 0, 0),
            F1(DP4, R(2), C(90), R(0), 2),
            F1(DP4, R(2), C(91), R(0), 3),
            F1(DP4, R(2), C(92), R(0), 4),
            F1(DP4, O(0), C(86), R(2), 2),
            F1(DP4, O(0), C(87), R(2), 3),
            F1(DP4, O(0), C(88), R(2), 4),
            F1(DP4, O(0), C(89), R(2), 5),
            F2(END, 0, 0),
        };
        for (size_t i = 0U; i < program.size(); ++i) shader.Program[i] = program[i];
        for (size_t i = 0U; i < descriptors.size(); ++i) shader.Swizzles[i] = descriptors[i];
        shader.ProgramWordCount = program.size();
        shader.SwizzleWordCount = descriptors.size();
        const float clipW = -c92W;
        const auto worldX = [&](float ux) {
            const float ndcY = 1.0F - ux / 200.0F;
            return -c90W - (ndcY + c87Z) * clipW / 1.4485281F;
        };
        const auto worldY = [&](float uy) {
            const float ndcX = 1.0F - uy / 120.0F;
            return ndcX * clipW / 2.4142136F;
        };
        const float x0 = worldX(upperBounds.Left);
        const float x1 = worldX(upperBounds.Right);
        const float y0 = worldY(upperBounds.Top);
        const float y1 = worldY(upperBounds.Bottom);
        shader.FloatUniforms[3] = {0.0F, 0.0F, 0.0F, 1.0F};
        shader.FloatUniforms[4] = {x1 - x0, y1 - y0, x0, y0};
        shader.FloatUniforms[86] = {0.0F, 2.4142136F, 0.0F, 0.0F};
        shader.FloatUniforms[87] = {-1.4485281F, 0.0F, c87Z, 0.0F};
        shader.FloatUniforms[88] = {0.0F, 0.0F, c88Z, c88W};
        shader.FloatUniforms[89] = {0.0F, 0.0F, -1.0F, 0.0F};
        shader.FloatUniforms[90] = {1.0F, 0.0F, 0.0F, c90W};
        shader.FloatUniforms[91] = {0.0F, 1.0F, 0.0F, 0.0F};
        shader.FloatUniforms[92] = {0.0F, 0.0F, 1.0F, c92W};
        packet.Registers[0x107U] = depthColorMask;
        packet.Registers[0x202U] = (1U << 28U) | (1U << 17U); // 2 attributes, attr 1 fixed
        packet.Registers[0x2B9U] = 1U;
        packet.Registers[0x2BBU] = 0x10U;
        packet.Registers[0x082U] = (32U << 16U) | 32U;
        packet.Registers[0x228U] = vertexCount;
        return packet;
    };

    const auto counterCoin = makeLayoutDraw({5.5F, 2.0F, 66.0F, 31.0F}, 32U, 256U);
    const auto expectedCoinPlacement = PlaceCtrUpperScreenElement(
        CtrSingleScreenScene::Course, CtrLowerScreenRect{5.5F, 2.0F, 66.0F, 31.0F}, 32U, 256U);
    Require(expectedCoinPlacement.Moves, "expected Course CounterCoin placement to move");
    const auto movedCoinVp = CtrUpperScreenViewportFor(expectedCoinPlacement);
    Sm3dlPicaViewportState expectedCoinVp = nativeUpperVp;
    expectedCoinVp.HalfWidth = movedCoinVp.HalfWidth;
    expectedCoinVp.HalfHeight = movedCoinVp.HalfHeight;
    expectedCoinVp.CornerX = movedCoinVp.CornerX;
    expectedCoinVp.CornerY = movedCoinVp.CornerY;

    // 1. Real 2DCoinGet[1] Star (6v, rotated peak bounds reaching widened
    //    kCourseCoinsShineUpperRegion) & 2DCoinGet[0] Particle (24v) with
    //    0x107 = 0x00000F41 (Depth.TestEnabled=true, WriteEnabled=false) drawn
    //    AFTER CounterCoin -> BOTH relocate to Coin HUD, while depth-writing
    //    (0x00001F41) LayoutCamera mesh does NOT relocate. Under HideHud,
    //    CounterCoin + Star + Particle all drop cleanly.
    const auto coinStar = makeCameraEffectDraw({-26.0F, -30.0F, 64.0F, 60.0F}, 6U, 0x00000F41U);
    const auto coinParticle = makeCameraEffectDraw({-16.0F, -20.0F, 52.0F, 48.0F}, 24U, 0x00000F41U);
    const auto depthWritingMesh = makeCameraEffectDraw({0.0F, 0.0F, 40.0F, 40.0F}, 6U, 0x00001F41U);
    FeedCustomLowerFrame(stream, courseLower, 2U, {counterCoin, coinStar, coinParticle, depthWritingMesh});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 9U, "Case 1: expected 2 base + 4 upper + 3 lower draws");
        const auto& coinDraw = batch.Draws[2];
        const auto& starDraw = batch.Draws[3];
        const auto& particleDraw = batch.Draws[4];
        const auto& depthWriteDraw = batch.Draws[5];
        Require(starDraw.State.OutputMerger.Depth.TestEnabled && !starDraw.State.OutputMerger.Depth.WriteEnabled,
                "Case 1: 0x00000F41 Star must decode as Depth.TestEnabled=true, WriteEnabled=false");
        Require(particleDraw.State.OutputMerger.Depth.TestEnabled &&
                    !particleDraw.State.OutputMerger.Depth.WriteEnabled,
                "Case 1: 0x00000F41 Particle must decode as Depth.TestEnabled=true, WriteEnabled=false");
        Require(SameViewport(coinDraw.State.Viewport, expectedCoinVp),
                "Case 1: CounterCoin layout draw did not relocate to Coin HUD");
        Require(SameViewport(starDraw.State.Viewport, expectedCoinVp),
                "Case 1: 2DCoinGet[1] Star (6v, 0x00000F41) did not relocate to Coin HUD");
        Require(SameViewport(particleDraw.State.Viewport, expectedCoinVp),
                "Case 1: 2DCoinGet[0] Particle (24v, 0x00000F41) did not relocate to Coin HUD");
        Require(SameViewport(depthWriteDraw.State.Viewport, nativeUpperVp),
                "Case 1: depth-writing (0x00001F41) draw was falsely relocated as coin shine");
    }

    // Case 1b: HideHud drops CounterCoin, 2DCoinGet[1] Star, and 2DCoinGet[0] Particle cleanly.
    composer.SetHideHud(true);
    FeedCustomLowerFrame(stream, courseLower, 3U, {counterCoin, coinStar, coinParticle});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 2U,
                "Case 1b: HideHud did not drop CounterCoin + 2DCoinGet Star + 2DCoinGet Particle");
    }
    composer.SetHideHud(false);

    // Case 1c: Ortho non-stencil 2D layout draw also sets mUpper2dLayoutSeenThisFrame,
    //          while a stencil-enabled ortho draw does not.
    const auto orthoStencilDraw = makeLayoutDraw({5.5F, 2.0F, 66.0F, 31.0F}, 32U, 256U, /*ortho=*/true,
                                                 /*stencilEnabled=*/true);
    const auto orthoLayoutDraw = makeLayoutDraw({5.5F, 2.0F, 66.0F, 31.0F}, 32U, 256U, /*ortho=*/true,
                                                /*stencilEnabled=*/false);
    FeedCustomLowerFrame(stream, courseLower, 4U, {orthoStencilDraw, coinStar, orthoLayoutDraw, coinParticle});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 9U, "Case 1c: expected 2 base + 4 upper + 3 lower draws");
        Require(SameViewport(batch.Draws[3].State.Viewport, nativeUpperVp),
                "Case 1c: stencil-enabled ortho draw must not arm coinShinePiece");
        Require(SameViewport(batch.Draws[5].State.Viewport, expectedCoinVp),
                "Case 1c: non-stencil ortho layout draw did not arm coinShinePiece");
    }

    // 2. Stereo-shifted 2DCoinGet (c87[2] = -0.04F, c90[3] = 5.0F) -> STILL relocates to Coin HUD.
    const auto stereoStar =
        makeCameraEffectDraw({-20.0F, -24.0F, 56.0F, 52.0F}, 6U, 0x00000F41U, -0.04F, 5.0F);
    const auto stereoParticle =
        makeCameraEffectDraw({-14.0F, -18.0F, 50.0F, 46.0F}, 24U, 0x00000F41U, -0.04F, 5.0F);
    FeedCustomLowerFrame(stream, courseLower, 5U, {counterCoin, stereoStar, stereoParticle});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 8U, "Case 2: expected 2 base + 3 upper + 3 lower draws");
        Require(SameViewport(batch.Draws[3].State.Viewport, expectedCoinVp),
                "Case 2: stereo-shifted 2DCoinGet Star did not relocate to Coin HUD");
        Require(SameViewport(batch.Draws[4].State.Viewport, expectedCoinVp),
                "Case 2: stereo-shifted 2DCoinGet Particle did not relocate to Coin HUD");
    }

    // 3. World 6-4 3D Red Ring aura (0x107 = 0x00000F41, 6v, 2 attrs, 32x32,
    //    right over (0,0)-(40,40) with 45-deg world camera c88={0,0,1.001,50.05},
    //    c92[3]=-1200) drawn BEFORE or AFTER CounterCoin -> NEVER relocated (and
    //    never hidden under HideHud).
    const auto redRingAura = makeCameraEffectDraw(
        {0.0F, 0.0F, 40.0F, 40.0F}, 6U, 0x00000F41U, 0.0F, 0.0F, 1.001F, 50.05F, -1200.0F);
    FeedCustomLowerFrame(stream, courseLower, 6U, {redRingAura, counterCoin, redRingAura});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 8U, "Case 3: expected 2 base + 3 upper + 3 lower draws");
        Require(SameViewport(batch.Draws[2].State.Viewport, nativeUpperVp),
                "Case 3: 3D Red Ring aura BEFORE CounterCoin was falsely relocated");
        Require(SameViewport(batch.Draws[3].State.Viewport, expectedCoinVp),
                "Case 3: CounterCoin did not relocate");
        Require(SameViewport(batch.Draws[4].State.Viewport, nativeUpperVp),
                "Case 3: 3D Red Ring aura AFTER CounterCoin was falsely relocated");
    }
    composer.SetHideHud(true);
    FeedCustomLowerFrame(stream, courseLower, 7U, {counterCoin, redRingAura});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 3U && SameViewport(batch.Draws[2].State.Viewport, nativeUpperVp),
                "Case 3b: HideHud falsely dropped or moved 3D Red Ring aura");
    }
    composer.SetHideHud(false);

    // 4. Pre-layout LayoutCamera 32x32 draw BEFORE any 2D layout draw -> NEVER
    //    relocated (proving mUpper2dLayoutSeenThisFrame resets cleanly per frame),
    //    while a 2DCoinGet after CounterCoin in the same frame IS relocated.
    FeedCustomLowerFrame(stream, courseLower, 8U, {coinStar, counterCoin, coinParticle});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 8U, "Case 4: expected 2 base + 3 upper + 3 lower draws");
        Require(SameViewport(batch.Draws[2].State.Viewport, nativeUpperVp),
                "Case 4: pre-layout LayoutCamera draw was falsely relocated (stale per-frame flag)");
        Require(SameViewport(batch.Draws[3].State.Viewport, expectedCoinVp),
                "Case 4: CounterCoin did not relocate");
        Require(SameViewport(batch.Draws[4].State.Viewport, expectedCoinVp),
                "Case 4: post-layout 2DCoinGet draw did not relocate");
    }
    // Also verify a standalone pre-layout LayoutCamera frame (with no layout draws at all)
    // stays unmoved after frame 8 saw CounterCoin.
    FeedCustomLowerFrame(stream, courseLower, 9U, {coinStar});
    {
        const auto batch = fixture.Queue->TakePendingBatch();
        Require(batch.Draws.size() == 6U && SameViewport(batch.Draws[2].State.Viewport, nativeUpperVp),
                "Case 4b: LayoutCamera draw with no 2D layout draws in frame was falsely relocated");
    }
}

int main() {
    TestGuestBulkRead();
    TestLowerDrawProbeHelpers();
    TestLowerPopupTouchPivotAndYieldDebounce();
    // The withheld raw copy is opt-in (ctr_single_screen.cpp); its tests run
    // with it on.
    setenv("SM3DL_WITHHOLD_RAW_COPIES", "1", 1);
    // These tests check the moved draws without the clip of lower-screen
    // elements (config/single_screen_clip 0): since 2026-11-28 the clip is on
    // by default and moves the scissor instead of turning it off.
    setenv("SM3DL_SINGLE_SCREEN_CLIP", "0", 1);
    TestCutscenePhotoWidescreenFrame();
    TestOffscreenParkedLayoutBookCoverStaysStretched();
    TestQueueHoldAndViewport();
    TestProjectionTimesViewRows();
    TestMenuFrames(true, false);
    TestMenuFrames(false, false);
    TestMenuFrames(true, true);
    TestCourseAndPauseScenes();
    TestCourseScopeOverlaySuppressesHud();
    TestHudScaleComposer();
    TestHudViewportLinearPreview();
    TestComposerReset();
    TestHideHudComposer();
    TestWorldMapBlueClearRemap();
    TestHardwarePolishComposer();
    TestRc5Worker2ComposerFixes();
    TestCoinShineVsWorldAuraDiscriminator();
    TestStarMedalPulseAndSlots();
    TestPauseTitleMoves();
    TestUpperIrisHidesLowerPieces();
    TestFarOutsideUpperDraws();
    TestMapFadePatchesAndWorldWipe();
    TestMapCurtainWipeClippingAndHints();
    TestMapAppearRamp();
    TestMapRevealWipeAndFileSelectFade();
    TestFrameCaptureNeverArmsDialogOrCoversUpperWipes();
    TestMapStoredItemUpperRule();
    TestFadeMemoSwitch();
    TestBatchedVertexFetchAndCompactMemos();
    TestMeasureNdcMemoEquivalence();
    TestMovingSpriteMissEquivalence();
    TestDialogScene();
    TestWindowSavingTevBackdrop();
    TestWithheldRawCopyCapturesComposedFrame();
    TestForcedScene();
    TestKeepRightEye();
    TestOneUpperPass();
    TestUpperPassCountChanges();
    TestLowerPassesStop();
    TestUpperTransfersWithoutFills();
    TestLowerPassSpecialCases();
    TestTitleParallaxConfigAndModes();
    TestCtrWidescreenFilter();

    // Verify FilterQuadsByBounds (non-indexed backdrop quad stripping via
    // SetNextDrawVertexSlice) and FollowRegionLeftIndex (dynamic counter icon
    // spacing tracking 1-digit vs 3-digit widths).
    {
        gSection = "ctr-widescreen-quad-filter-and-left-follower";
        NativeA32Memory mem;
        std::string mapErr;
        Require(mem.MapRegion({"linear", kGuestBase, kMemorySize, true, false, {}}, &mapErr), mapErr);
        Sm3dlPicaPhysicalMemoryView view(
            mem, std::vector<Sm3dlPicaPhysicalMemoryRegion>{{kPhysicalBase, kGuestBase, kMemorySize}});
        Sm3dlNativePicaSubmissionQueue q(view, true);
        CtrWidescreenFilter wf(q, view, 16.0F / 15.0F);

        Sm3dlPicaShaderState sh;
        sh.Swizzles[0] = Asm::Descriptor("x");
        sh.Swizzles[1] = Asm::Descriptor("y");
        sh.Swizzles[2] = Asm::Descriptor("z");
        sh.Swizzles[3] = Asm::Descriptor("w");
        sh.SwizzleWordCount = 4U;
        sh.Program[0] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(86U), Asm::V(0), 0);
        sh.Program[1] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(87U), Asm::V(0), 1);
        sh.Program[2] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(88U), Asm::V(0), 2);
        sh.Program[3] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(89U), Asm::V(0), 3);
        sh.Program[4] = Asm::F2(Asm::END, 0, 0);
        sh.ProgramWordCount = 5U;

        auto encF24 = [](float v) -> uint32_t {
            const uint32_t bits = std::bit_cast<uint32_t>(v);
            if ((bits & 0x7FFFFFFFU) == 0U) return 0U;
            return ((bits >> 8U) & 0x800000U) | (((bits & 0x7FFFFFFFU) - 0x20000000U) >> 7U);
        };
        auto appendLowerQuad = [](std::vector<float>& out, float l, float t, float r, float b) {
            // Lower screen 320x240 rotated: ndcX = 1 - y/120, ndcY = 1 - x/160.
            const float xTop = 1.0F - t / 120.0F;
            const float xBot = 1.0F - b / 120.0F;
            const float yLeft = 1.0F - l / 160.0F;
            const float yRight = 1.0F - r / 160.0F;
            const float tri[24] = {
                xTop, yLeft, 0.0F, 1.0F,  xTop, yRight, 0.0F, 1.0F,  xBot, yRight, 0.0F, 1.0F,
                xTop, yLeft, 0.0F, 1.0F,  xBot, yRight, 0.0F, 1.0F,  xBot, yLeft,  0.0F, 1.0F,
            };
            out.insert(out.end(), std::begin(tri), std::end(tri));
        };
        uint32_t vboCursor = kVertexOffset;
        auto makeLowerQuads = [&](const std::vector<std::array<float, 4>>& quads,
                                  uint16_t texW, uint16_t texH) {
            std::vector<float> verts;
            verts.reserve(quads.size() * 24U);
            for (const auto& r : quads) appendLowerQuad(verts, r[0], r[1], r[2], r[3]);
            const uint32_t off = vboCursor;
            vboCursor += static_cast<uint32_t>(verts.size() * sizeof(float));
            Require(mem.WriteBytes(kGuestBase + off,
                                   std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts.data()),
                                                            verts.size() * sizeof(float))),
                    "write quad batch verts");
            Sm3dlPicaDrawPacket pkt;
            pkt.VertexShader = sh;
            pkt.VertexShader.FloatUniforms[86] = {1.0F, 0.0F, 0.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[87] = {0.0F, 1.0F, 0.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[88] = {0.0F, 0.0F, 1.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, 0.0F, 1.0F};
            pkt.Registers[0x11CU] = (kPhysicalBase + kDepthOffset) / 8U;
            pkt.Registers[0x11DU] = (kPhysicalBase + kColorOffset) / 8U;
            pkt.Registers[0x11EU] = 240U | (319U << 12U) | (1U << 24U);
            pkt.Registers[0x041U] = encF24(120.0F);
            pkt.Registers[0x043U] = encF24(160.0F);
            pkt.Registers[0x2BDU] = 1U;
            pkt.Registers[0x050U] = 0x03020100U;
            pkt.Registers[0x080U] = 1U;
            pkt.Registers[0x082U] = (static_cast<uint32_t>(texW) << 16U) | texH;
            pkt.Registers[0x107U] = 0x0F00U;
            pkt.Registers[0x200U] = (kPhysicalBase / 16U) << 1U;
            pkt.Registers[0x201U] = 0x0000000FU;
            pkt.Registers[0x203U] = off;
            pkt.Registers[0x205U] = (16U << 16U) | (1U << 28U);
            pkt.Registers[0x228U] = static_cast<uint32_t>(quads.size() * 6U);
            return pkt;
        };
        auto makeUpper3d = [&]() {
            const float verts[12] = {-0.5F, -0.5F, 0.0F, 1.0F, 0.5F, -0.5F, 0.0F, 1.0F, 0.0F, 0.5F, 0.0F, 1.0F};
            const uint32_t off = vboCursor;
            vboCursor += sizeof(verts);
            Require(mem.WriteBytes(kGuestBase + off,
                                   std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts), sizeof(verts))),
                    "write upper 3d verts");
            Sm3dlPicaDrawPacket pkt;
            pkt.VertexShader = sh;
            pkt.VertexShader.FloatUniforms[86] = {1.0F, 0.0F, 0.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[87] = {0.0F, 1.0F, 0.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[88] = {0.0F, 0.0F, 1.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -1.0F, 0.0F};
            pkt.Registers[0x11CU] = (kPhysicalBase + kDepthOffset) / 8U;
            pkt.Registers[0x11DU] = (kPhysicalBase + kColorOffset) / 8U;
            pkt.Registers[0x11EU] = 240U | (399U << 12U) | (1U << 24U);
            pkt.Registers[0x041U] = encF24(120.0F);
            pkt.Registers[0x043U] = encF24(200.0F);
            pkt.Registers[0x2BDU] = 1U;
            pkt.Registers[0x050U] = 0x03020100U;
            pkt.Registers[0x107U] = 0x1F01U;
            pkt.Registers[0x200U] = (kPhysicalBase / 16U) << 1U;
            pkt.Registers[0x201U] = 0x0000000FU;
            pkt.Registers[0x203U] = off;
            pkt.Registers[0x205U] = (16U << 16U) | (1U << 28U);
            pkt.Registers[0x228U] = 3U;
            return pkt;
        };

        CtrTitleProfile prof{};
        prof.LowerHudMinLowerDraws = 1U;
        prof.LowerHudRequiresUpper3dScene = true;
        // Region 0: Counter digits (right-anchored at 54 -> 346 at scale 0.66).
        CtrTitleProfile::LowerHudRegion digits{};
        digits.SrcLeft = 8.0F; digits.SrcTop = 64.0F; digits.SrcRight = 58.0F; digits.SrcBottom = 98.0F;
        digits.MaxDrawWidth = 52.0F; digits.MaxDrawHeight = 36.0F;
        digits.RequiredTextureWidth = 128U; digits.RequiredTextureHeight = 128U;
        digits.AnchorX = 54.0F; digits.AnchorY = 70.0F;
        digits.TargetX = 346.0F; digits.TargetY = 10.0F;
        digits.Scale = 0.66F; digits.WideSide = 1.0F;
        prof.AddLowerHudRegion(digits);
        // Region 1: Counter icon (q0=icon, q1=unrelated sprite) following Region 0 left by 2.5px.
        CtrTitleProfile::LowerHudRegion icon{};
        icon.SrcLeft = 0.0F; icon.SrcTop = 0.0F; icon.SrcRight = 58.0F; icon.SrcBottom = 96.0F;
        icon.MinDrawHeight = 60.0F; icon.MaxDrawWidth = 58.0F; icon.MaxDrawHeight = 98.0F;
        icon.RequiredTextureWidth = 512U; icon.RequiredTextureHeight = 256U;
        icon.AnchorX = 20.0F; icon.AnchorY = 71.0F;
        icon.TargetX = 335.5F; icon.TargetY = 11.3F;
        icon.Scale = 0.66F; icon.WideSide = 1.0F;
        icon.FilterQuadsByBounds = true;
        icon.QuadKeepLeft = 0.0F; icon.QuadKeepTop = 64.0F; icon.QuadKeepRight = 30.0F; icon.QuadKeepBottom = 96.0F;
        icon.QuadKeepMaxWidth = 26.0F; icon.QuadKeepMaxHeight = 26.0F;
        icon.FollowRegionLeftIndex = 0;
        icon.FollowRegionGap = 2.5F;
        prof.AddLowerHudRegion(icon);
        // Region 2: Right item rail (q0..q2 backdrop, q3..q4 sockets).
        CtrTitleProfile::LowerHudRegion rail{};
        rail.SrcLeft = 236.0F; rail.SrcTop = -4.0F; rail.SrcRight = 324.0F; rail.SrcBottom = 244.0F;
        rail.MinDrawWidth = 68.0F; rail.MaxDrawWidth = 88.0F;
        rail.MinDrawHeight = 180.0F; rail.MaxDrawHeight = 248.0F;
        rail.RequiredTextureWidth = 256U; rail.RequiredTextureHeight = 128U;
        rail.AnchorX = 320.0F; rail.AnchorY = 0.0F;
        rail.TargetX = 384.0F; rail.TargetY = 9.0F;
        rail.Scale = 0.52F; rail.WideSide = 1.0F;
        rail.FilterQuadsByBounds = true;
        rail.QuadKeepLeft = 258.0F; rail.QuadKeepTop = -2.0F; rail.QuadKeepRight = 322.0F; rail.QuadKeepBottom = 242.0F;
        rail.QuadKeepMaxWidth = 58.0F; rail.QuadKeepMaxHeight = 58.0F;
        prof.AddLowerHudRegion(rail);

        wf.ApplyProfileLayout(prof);
        wf.SetLowerHudComposeEnabled(true);

        const auto upperDraw = makeUpper3d();
        const auto iconBatch = makeLowerQuads({{2.0F, 71.0F, 20.0F, 89.0F}, {4.0F, 3.0F, 52.0F, 51.0F}}, 512U, 256U);
        const auto digit1 = makeLowerQuads({{42.0F, 70.0F, 54.0F, 92.0F}}, 128U, 128U);
        const auto digit3 = makeLowerQuads({{18.0F, 70.0F, 54.0F, 92.0F}}, 128U, 128U);
        const auto railBatch = makeLowerQuads(
            {{240.0F, 0.0F, 256.0F, 240.0F},
             {256.0F, 0.0F, 320.0F, 120.0F},
             {256.0F, 120.0F, 320.0F, 240.0F},
             {264.0F, 0.0F, 320.0F, 56.0F},
             {264.0F, 184.0F, 320.0F, 240.0F}},
            256U, 128U);
        Sm3dlPicaDisplayTransfer upperXfer{};
        upperXfer.InputAddress = kGuestBase + kColorOffset;
        upperXfer.OutputAddress = kGuestBase + kColorOffset + 0x10000U;
        upperXfer.InputSize = (400U << 16U) | 240U;
        upperXfer.OutputSize = (400U << 16U) | 240U;
        Sm3dlPicaDisplayTransfer lowerXfer{};
        lowerXfer.InputAddress = kGuestBase + kColorOffset;
        lowerXfer.OutputAddress = kGuestBase + kColorOffset + 0x20000U;
        lowerXfer.InputSize = (320U << 16U) | 240U;
        lowerXfer.OutputSize = (320U << 16U) | 240U;

        std::string err;
        auto runFrame = [&](const Sm3dlPicaDrawPacket& digitsPkt) {
            Require(wf.SubmitDrawPacket(upperDraw, &err), err);
            Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
            Require(wf.SubmitDrawPacket(iconBatch, &err), err);
            Require(wf.SubmitDrawPacket(digitsPkt, &err), err);
            Require(wf.SubmitDrawPacket(railBatch, &err), err);
            Require(wf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
            return q.TakePendingDraws();
        };
        // Frame 1 calibrates upper/lower same-target & records 1-digit left=42.
        (void)runFrame(digit1);
        // Frame 2 composes with 1-digit left=42; switches digits to 3-digit left=18 for frame 3.
        const auto f2 = runFrame(digit3);
        Require(f2.size() == 4U, "expected 1 upper + 3 lifted lower draws on composed frame 2");
        Require(f2[1].State.VertexInput.VertexOffset == 0U && f2[1].State.VertexInput.VertexCount == 6U,
                "counterIcon FilterQuadsByBounds must keep only q0 (6 vertices) and drop unrelated quad");
        Require(f2[3].State.VertexInput.VertexOffset == 18U && f2[3].State.VertexInput.VertexCount == 12U,
                "itemFrames FilterQuadsByBounds must drop 3 backdrop quads (18 vtx) and keep 2 socket quads (12 vtx)");
        const int16_t iconCornerY1Digit = f2[1].State.Viewport.CornerY;
        // Frame 3 composes with 3-digit left=18 -> counter icon must shift left (higher CornerY in rotated CTR).
        const auto f3 = runFrame(digit3);
        Require(f3.size() == 4U, "expected 1 upper + 3 lifted lower draws on composed frame 3");
        const int16_t iconCornerY3Digit = f3[1].State.Viewport.CornerY;
        const int16_t expectedShift = static_cast<int16_t>(std::lround((42.0F - 18.0F) * 0.66F));
        Require(std::abs((iconCornerY3Digit - iconCornerY1Digit) - expectedShift) <= 1,
                "FollowRegionLeftIndex did not shift counter icon cleanly when digits widened from 1 to 3");

        // Verify AnchorToMeasuredLeft, FilterQuadsByBounds keptCount==0 (no viewport leak),
        // and LowerHudSuppressOnLowerDimOverlay (cutscene/dialogue HUD suppression).
        prof.LowerHudSuppressOnLowerDimOverlay = true;
        prof.LowerHudRegions[0].AnchorToMeasuredLeft = true;
        prof.LowerHudRegions[0].AnchorX = 18.0F;
        prof.LowerHudRegions[0].TargetX = 28.5F;
        prof.LowerHudRegions[0].WideSide = -1.0F;
        prof.LowerHudRegions[1].MinDrawHeight = 14.0F;
        prof.LowerHudRegions[1].FollowRegionLeftIndex = -1;
        wf.ApplyProfileLayout(prof);

        const auto standaloneEye = makeLowerQuads({{4.0F, 3.0F, 52.0F, 51.0F}}, 512U, 256U);
        const auto standaloneGem = makeLowerQuads({{2.0F, 71.0F, 20.0F, 89.0F}}, 512U, 256U);
        Sm3dlPicaDrawPacket opaqueOverlay = makeLowerQuads({{0.0F, 0.0F, 320.0F, 240.0F}}, 512U, 256U);
        opaqueOverlay.Registers[0x100U] = 0x0100U; // blend mode bit set, but DstRgb=0 (Zero -> opaque)
        opaqueOverlay.Registers[0x101U] = (1U << 16U); // Src=One, Dst=Zero
        Sm3dlPicaDrawPacket dimOverlay = makeLowerQuads({{0.0F, 0.0F, 320.0F, 240.0F}}, 512U, 256U);
        dimOverlay.Registers[0x100U] = 0x0100U; // blend enabled
        dimOverlay.Registers[0x101U] = (7U << 20U) | (6U << 16U); // SrcAlpha, OneMinusSrcAlpha

        auto runCustomLower = [&](const std::vector<Sm3dlPicaDrawPacket>& lowers) {
            Require(wf.SubmitDrawPacket(upperDraw, &err), err);
            Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
            for (const auto& lp : lowers) Require(wf.SubmitDrawPacket(lp, &err), err);
            Require(wf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
            return q.TakePendingDraws();
        };

        // Prime 1-digit frame (left=42) with standalone Eye (0 kept quads) + standalone Gem + 1-digit.
        const auto a1 = runCustomLower({standaloneEye, standaloneGem, digit1});
        // Prime 3-digit frame (left=18) and check 1-digit vs 3-digit screen-left parity.
        const auto a2 = runCustomLower({standaloneEye, standaloneGem, digit3});
        const auto a3 = runCustomLower({standaloneEye, standaloneGem, digit3});
        Require(a1.size() == 3U && a2.size() == 3U && a3.size() == 3U,
                "standalone filtered quad (keptCount==0) must be dropped without breaking icon or digits");
        // In rotated CTR coordinates, screenX = 400 - (CornerY + HalfHeight * (1 - srcX / 160)).
        auto mapLeftX = [](const Sm3dlPicaViewportState& vp, float srcX) {
            const float ndcY = 1.0F - srcX / 160.0F;
            const float rotY = static_cast<float>(vp.CornerY) + vp.HalfHeight * (ndcY + 1.0F);
            return 400.0F - rotY;
        };
        const float left1 = mapLeftX(a1[2].State.Viewport, 42.0F);
        const float left3 = mapLeftX(a2[2].State.Viewport, 18.0F);
        Require(std::abs(left1 - left3) <= 1.5F,
                "AnchorToMeasuredLeft must pin the measured left edge across 1-digit and 3-digit counts");
        // An opaque blend-mode quad (Src=One, Dst=Zero) must NOT falsely trigger lower-dim suppression.
        const uint64_t composedBeforeOpaque = wf.Stats().ComposedLowerHudFrames;
        (void)runCustomLower({standaloneGem, digit1, opaqueOverlay});
        (void)runCustomLower({standaloneGem, digit1, opaqueOverlay});
        Require(wf.Stats().ComposedLowerHudFrames == composedBeforeOpaque + 2U,
                "opaque Dst=Zero quad must not falsely trigger LowerHudSuppressOnLowerDimOverlay");
        // Now submit a real alpha-blended lower dim scrim -> next frame must suppress lower HUD composition.
        (void)runCustomLower({standaloneGem, digit1, dimOverlay});
        const uint64_t composedBeforeDim = wf.Stats().ComposedLowerHudFrames;
        const uint64_t liftedBeforeDim = wf.Stats().LiftedLowerHudDraws;
        (void)runCustomLower({standaloneGem, digit1, dimOverlay});
        Require(wf.Stats().ComposedLowerHudFrames == composedBeforeDim &&
                    wf.Stats().LiftedLowerHudDraws == liftedBeforeDim,
                "LowerHudSuppressOnLowerDimOverlay must suppress lifted lower HUD while dim scrim is active");
        // Untextured alpha-blended dim scrim (TEXUNIT0 disabled) must stay steadily
        // suppressed across consecutive frames without a 1-0-1-0 flip-flop loop.
        {
            Sm3dlPicaDrawPacket untexturedDim = dimOverlay;
            untexturedDim.Registers[0x080U] = 0U;
            const uint64_t composedBeforeUntex = wf.Stats().ComposedLowerHudFrames;
            (void)runCustomLower({standaloneGem, digit1, untexturedDim});
            (void)runCustomLower({standaloneGem, digit1, untexturedDim});
            (void)runCustomLower({standaloneGem, digit1, untexturedDim});
            Require(wf.Stats().ComposedLowerHudFrames == composedBeforeUntex,
                    "untextured alpha-blended lower dim scrim must stay suppressed without 1-0-1-0 flicker");
        }
        // Once dim scrim disappears, HUD composition resumes cleanly on the next frame.
        (void)runCustomLower({standaloneGem, digit1});
        const uint64_t composedBeforeClear = wf.Stats().ComposedLowerHudFrames;
        const uint64_t liftedBeforeClear = wf.Stats().LiftedLowerHudDraws;
        const auto dimCleared = runCustomLower({standaloneGem, digit1});
        Require(dimCleared.size() == 3U &&
                    wf.Stats().ComposedLowerHudFrames == composedBeforeClear + 1U &&
                    wf.Stats().LiftedLowerHudDraws == liftedBeforeClear + 2U,
                "LowerHudSuppressOnLowerDimOverlay must restore lifted lower HUD once dim scrim clears");
        // Fading post-dialogue dim quads below the opacity threshold (< 0.20) via TEV constant
        // alpha or blend constant alpha must NOT suppress lifted lower HUD.
        {
            auto makeTevDim = [&](uint8_t alphaByte) {
                Sm3dlPicaDrawPacket p = dimOverlay;
                p.Registers[0x0C0U] = 0x00EE00EEU; // stage 0 RGB & Alpha = Constant (14)
                p.Registers[0x0C1U] = 0x00000000U;
                p.Registers[0x0C2U] = 0x00000000U; // Replace
                p.Registers[0x0C3U] = (static_cast<uint32_t>(alphaByte) << 24U);
                constexpr std::array<uint16_t, 5> kPass{0x0C8U, 0x0D0U, 0x0D8U, 0x0F0U, 0x0F8U};
                for (uint16_t base : kPass) {
                    p.Registers[base + 0U] = 0x00FF00FFU; // Previous (15)
                    p.Registers[base + 2U] = 0x00000000U; // Replace
                }
                return p;
            };
            // Faint 4% TEV dim tail (10/255 = 0.039 < 0.20): must keep HUD visible.
            const uint64_t composedBeforeFaintTev = wf.Stats().ComposedLowerHudFrames;
            (void)runCustomLower({standaloneGem, digit1, makeTevDim(10U)});
            (void)runCustomLower({standaloneGem, digit1, makeTevDim(10U)});
            Require(wf.Stats().ComposedLowerHudFrames == composedBeforeFaintTev + 2U,
                    "faint TEV dim quad (< 0.20 alpha) must not suppress lifted lower HUD");
            // Visible 50% TEV dim scrim (128/255 = 0.502 >= 0.20): must suppress on next frame.
            (void)runCustomLower({standaloneGem, digit1, makeTevDim(128U)});
            const uint64_t composedDuringStrongTev = wf.Stats().ComposedLowerHudFrames;
            (void)runCustomLower({standaloneGem, digit1, makeTevDim(128U)});
            Require(wf.Stats().ComposedLowerHudFrames == composedDuringStrongTev,
                    "opaque TEV dim scrim (>= 0.20 alpha) must suppress lifted lower HUD");
            // As soon as the TEV dim fades below 0.20 (16/255 = 0.063), HUD must restore immediately.
            (void)runCustomLower({standaloneGem, digit1, makeTevDim(16U)});
            const uint64_t composedBeforeTailRestore = wf.Stats().ComposedLowerHudFrames;
            (void)runCustomLower({standaloneGem, digit1, makeTevDim(16U)});
            Require(wf.Stats().ComposedLowerHudFrames == composedBeforeTailRestore + 1U,
                    "lower HUD must restore immediately when TEV dim fades below 0.20");
            // Blend-constant alpha dim quad (Dst=OneMinusConstantAlpha, 0x103 alpha):
            // 16/255 (< 0.20) must not suppress, 128/255 (>= 0.20) must suppress.
            Sm3dlPicaDrawPacket faintBlendConst = dimOverlay;
            faintBlendConst.Registers[0x101U] = (13U << 20U) | (12U << 16U);
            faintBlendConst.Registers[0x103U] = (16U << 24U);
            const uint64_t composedBeforeFaintConst = wf.Stats().ComposedLowerHudFrames;
            (void)runCustomLower({standaloneGem, digit1, faintBlendConst});
            (void)runCustomLower({standaloneGem, digit1, faintBlendConst});
            Require(wf.Stats().ComposedLowerHudFrames == composedBeforeFaintConst + 2U,
                    "faint blend-constant dim quad (< 0.20 alpha) must not suppress lifted lower HUD");
            Sm3dlPicaDrawPacket strongBlendConst = faintBlendConst;
            strongBlendConst.Registers[0x103U] = (128U << 24U);
            (void)runCustomLower({standaloneGem, digit1, strongBlendConst});
            const uint64_t composedDuringStrongConst = wf.Stats().ComposedLowerHudFrames;
            (void)runCustomLower({standaloneGem, digit1, strongBlendConst});
            Require(wf.Stats().ComposedLowerHudFrames == composedDuringStrongConst,
                    "visible blend-constant dim quad (>= 0.20 alpha) must suppress lifted lower HUD");
            // Clean up lower dim state for subsequent tests.
            (void)runCustomLower({standaloneGem, digit1});
            (void)runCustomLower({standaloneGem, digit1});
        }

        // Verify unified display-transfer classification & OutlinePixels / RequireLowerHudMatch:
        // (1) Tiled (dontSwizzle=1, bit 5) and 2:1 XY bloom (scaling=2, bits 24..25) transfers
        //     must NOT be misclassified as LCD upper/lower scanouts.
        // (2) 2x-SSAA 480x400 transfers with scaling=1 (2:1 X -> 240x400) MUST still be
        //     classified as upper LCD transfers so 2x-SSAA composition works cleanly.
        // (3) LowerHudRegion::OutlinePixels forwards scaled glyph outline, and
        //     RequireLowerHudMatch activates only while a lower HUD region matches.
        prof.LowerHudRegions[0].OutlinePixels = 1.5F;
        CtrTitleProfile::LowerScreenAutoModeRule cardRule{};
        cardRule.Action = LowerScreenAutoAction::AutoCornerCard;
        cardRule.MinTexturedDraws = 1U;
        cardRule.MaxTexturedDraws = 16U;
        cardRule.RequireNoLowerHudMatch = false;
        cardRule.RequireLowerHudMatch = true;
        cardRule.EnterStreak = 1U;
        cardRule.ExitStreak = 4U;
        prof.AddLowerAutoModeRule(cardRule);
        wf.ApplyProfileLayout(prof);
        wf.SetLowerAutoModeRules(prof.LowerAutoModeRules.data(), prof.LowerAutoModeRuleCount);

        Sm3dlPicaDisplayTransfer tiledAuxXfer = lowerXfer;
        tiledAuxXfer.Flags = 0x20U; // dontSwizzle=1 (tiled internal copy)
        Sm3dlPicaDisplayTransfer bloomXfer = upperXfer;
        bloomXfer.InputSize = (400U << 16U) | 240U;
        bloomXfer.OutputSize = (400U << 16U) | 240U;
        bloomXfer.Flags = (2U << 24U); // scaling=2 (2:1 XY -> 120x200)
        Sm3dlPicaDisplayTransfer ssaaUpperXfer = upperXfer;
        ssaaUpperXfer.InputSize = (400U << 16U) | 480U;
        ssaaUpperXfer.OutputSize = (400U << 16U) | 480U;
        ssaaUpperXfer.Flags = (1U << 24U); // scaling=1 (2:1 X -> 240x400)

        const uint64_t composedBeforeAux = wf.Stats().ComposedLowerHudFrames;
        Require(wf.SubmitDrawPacket(upperDraw, &err), err);
        Require(wf.SubmitDisplayTransfer(tiledAuxXfer, nullptr, &err, nullptr), err);
        Require(wf.SubmitDisplayTransfer(bloomXfer, nullptr, &err, nullptr), err);
        Require(wf.SubmitDisplayTransfer(ssaaUpperXfer, nullptr, &err, nullptr), err);
        Require(wf.SubmitDrawPacket(standaloneGem, &err), err);
        Require(wf.SubmitDrawPacket(digit1, &err), err);
        Require(wf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
        const auto auxDraws = q.TakePendingDraws();
        Require(auxDraws.size() == 3U &&
                    wf.Stats().ComposedLowerHudFrames == composedBeforeAux + 1U,
                "2x-SSAA scaling=1 upper transfer must compose while tiled/bloom aux transfers are ignored");
        Require(auxDraws[2].State.Viewport.GlyphOutline > 0.5F,
                "LowerHudRegion::OutlinePixels must set GlyphOutline on lifted HUD draws");
        Require(wf.ActiveAutoModeIndex() == 0,
                "RequireLowerHudMatch auto-mode rule must activate when lower HUD matches");
        // A 0-draw lower pass must NOT fast-exit RequireLowerHudMatch (prevents
        // single-frame flicker on blank/half-rate lower passes), while a real
        // non-HUD screen (draws > 0, no HUD match) fast-exits immediately.
        (void)runCustomLower({});
        Require(wf.ActiveAutoModeIndex() == 0,
                "0-draw lower pass must not fast-exit RequireLowerHudMatch");
        const auto noHudDraws = runCustomLower({opaqueOverlay});
        (void)noHudDraws;
        Require(wf.ActiveAutoModeIndex() == -1,
                "RequireLowerHudMatch auto-mode rule must fast-exit when lower HUD stops matching");
        // Withheld upper transfer must queue PPF into PendingCompletions strictly behind P3D
        // and report deferredToGpu=true when GPU-backed display transfers are deferred, so
        // async GX worker delivery never delivers PPF ahead of P3D to the guest.
        (void)runCustomLower({standaloneGem, digit1});
        (void)q.TakePendingCompletions();
        (void)q.TakePendingDisplayTransfers();
        (void)q.TakePendingDraws();
        Require(wf.SubmitDrawPacket(upperDraw, &err), err);
        Require(wf.SubmitInterruptAfterGpuWork(Sm3dlPicaInterruptId::P3d, &err), err);
        bool withheldDeferred = false;
        bool withheldSuppressed = false;
        Require(wf.SubmitDisplayTransfer(upperXfer, &withheldDeferred, &err, &withheldSuppressed), err);
        Require(withheldDeferred && withheldSuppressed,
                "withheld upper transfer must defer PPF through submission queue with CPU copy suppressed");
        const auto orderedCompletions = q.TakePendingCompletions();
        Require(orderedCompletions.size() == 2U &&
                    orderedCompletions[0].Interrupt == Sm3dlPicaInterruptId::P3d &&
                    orderedCompletions[1].Interrupt == Sm3dlPicaInterruptId::Ppf,
                "withheld upper transfer must order PPF strictly after preceding P3D completion");
        Require(wf.SubmitDrawPacket(standaloneGem, &err), err);
        Require(wf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);

        // Fix #1 regression: when lower HUD compose is off (no withheld upper
        // transfer) and two consecutive stereo frames submit (upperL, upperR)
        // without an intervening lower transfer, mUpperTransfersThisFrame must
        // reset to 0 on the next frame's first upper transfer so upperR stays
        // suppressed instead of leaking right-eye display transfers.
        {
            wf.SetLowerHudComposeEnabled(false);
            wf.SetFilterSkipsRightEye(true);
            // Teach mUpperTransfersPerFrame = 2 with one full stereo frame.
            (void)q.TakePendingDraws();
            (void)q.TakePendingDisplayTransfers();
            (void)q.TakePendingCompletions();
            Require(wf.SubmitDrawPacket(upperDraw, &err), err);
            Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
            bool rightSuppressed = false;
            Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, &rightSuppressed), err);
            Require(wf.SubmitDrawPacket(standaloneGem, &err), err);
            Require(wf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
            (void)q.TakePendingDisplayTransfers();
            (void)q.TakePendingCompletions();
            // Now run two consecutive upper-only frames (no lowerXfer between them).
            for (int f = 0; f < 2; ++f) {
                bool leftDef = false, leftSup = false;
                bool rightDef = false, rightSup = false;
                Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                Require(wf.SubmitDisplayTransfer(upperXfer, &leftDef, &err, &leftSup), err);
                Require(!leftSup, "first upper transfer of upper-only stereo frame must not be suppressed");
                Require(wf.SubmitDisplayTransfer(upperXfer, &rightDef, &err, &rightSup), err);
                Require(rightSup, "second upper transfer (right eye) must stay suppressed across consecutive upper-only frames");
            }
            const auto leakedTransfers = q.TakePendingDisplayTransfers();
            Require(leakedTransfers.size() == 2U,
                    "only the 2 left-eye upper transfers should reach the submission queue (0 right-eye leaks)");
            Require(wf.SubmitDrawPacket(standaloneGem, &err), err);
            Require(wf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
        }

        // Fix #4 regression: semi-transparent fullscreen dim quads in visible
        // cutscenes must keep UpperFullscreenFadeActive() (for HUD suppression)
        // WITHOUT activating UpperOpaqueFullscreenFadeActive() (which drives
        // SceneTransitionSyncTracker blocking waits); genuinely opaque covers
        // (alpha >= 0.85 or non-blended) MUST set UpperOpaqueFullscreenFadeActive().
        {
            wf.SetLowerHudSuppressOnFullscreenFade(true);
            auto makeUpperFullQuad = [&](bool alphaBlend, uint8_t alphaByte) {
                const float verts[24] = {
                    -1.0F, -1.0F, 0.0F, 1.0F,  1.0F, -1.0F, 0.0F, 1.0F,  1.0F,  1.0F, 0.0F, 1.0F,
                    -1.0F, -1.0F, 0.0F, 1.0F,  1.0F,  1.0F, 0.0F, 1.0F, -1.0F,  1.0F, 0.0F, 1.0F,
                };
                const uint32_t off = vboCursor;
                vboCursor += sizeof(verts);
                Require(mem.WriteBytes(kGuestBase + off,
                                       std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts), sizeof(verts))),
                        "write upper fullscreen fade verts");
                Sm3dlPicaDrawPacket p;
                p.VertexShader = sh;
                p.VertexShader.FloatUniforms[86] = {1.0F, 0.0F, 0.0F, 0.0F};
                p.VertexShader.FloatUniforms[87] = {0.0F, 1.0F, 0.0F, 0.0F};
                p.VertexShader.FloatUniforms[88] = {0.0F, 0.0F, 1.0F, 0.0F};
                p.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, 0.0F, 1.0F};
                p.Registers[0x11CU] = (kPhysicalBase + kDepthOffset) / 8U;
                p.Registers[0x11DU] = (kPhysicalBase + kColorOffset) / 8U;
                p.Registers[0x11EU] = 240U | (399U << 12U) | (1U << 24U);
                p.Registers[0x041U] = encF24(120.0F);
                p.Registers[0x043U] = encF24(200.0F);
                p.Registers[0x2BDU] = 1U;
                p.Registers[0x050U] = 0x03020100U;
                p.Registers[0x080U] = 0U; // untextured
                p.Registers[0x107U] = 0x0F00U; // depthless color overlay
                p.Registers[0x200U] = (kPhysicalBase / 16U) << 1U;
                p.Registers[0x201U] = 0x0000000FU;
                p.Registers[0x203U] = off;
                p.Registers[0x205U] = (16U << 16U) | (1U << 28U);
                p.Registers[0x228U] = 6U;
                if (alphaBlend) {
                    p.Registers[0x100U] = 0x0100U; // blend enabled
                    // Src=ConstantAlpha(12), Dst=OneMinusConstantAlpha(13)
                    p.Registers[0x101U] = (13U << 20U) | (12U << 16U);
                    p.Registers[0x103U] = (static_cast<uint32_t>(alphaByte) << 24U);
                } else {
                    p.Registers[0x100U] = 0x0000U; // non-blended opaque cover
                }
                return p;
            };
            const auto semiDim = makeUpperFullQuad(true, 90U);      // ~0.35 alpha
            const auto opaqueAlpha = makeUpperFullQuad(true, 230U); // ~0.90 alpha
            const auto opaqueSolid = makeUpperFullQuad(false, 255U);

            // 1) Semi-transparent dim quad (alpha=0.35): HUD fade active, opaque transition fade FALSE,
            //    and UpperFadeAlpha publishes ~0.35 for SingleScreen==false Title/overlay fades.
            Require(wf.SubmitDrawPacket(upperDraw, &err), err);
            Require(wf.SubmitDrawPacket(semiDim, &err), err);
            Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
            Require(wf.UpperFullscreenFadeActive() && !wf.UpperOpaqueFullscreenFadeActive(),
                    "semi-transparent upper dim quad must keep HUD suppression without triggering opaque transition fade");
            Require(std::fabs(wf.UpperFadeAlpha() - (90.0F / 255.0F)) < 0.02F,
                    "UpperFadeAlpha must track intermediate semi-transparent fade alpha (~0.35)");
            Require(wf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);

            // 2) Opaque alpha-blended blackout (alpha=0.90 >= 0.85): opaque transition fade TRUE,
            //    UpperFadeAlpha tracks ~0.90.
            Require(wf.SubmitDrawPacket(upperDraw, &err), err);
            Require(wf.SubmitDrawPacket(opaqueAlpha, &err), err);
            Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
            Require(wf.UpperFullscreenFadeActive() && wf.UpperOpaqueFullscreenFadeActive(),
                    "opaque alpha-blended fullscreen fade (>= 0.85) must activate UpperOpaqueFullscreenFadeActive");
            Require(std::fabs(wf.UpperFadeAlpha() - (230.0F / 255.0F)) < 0.02F,
                    "UpperFadeAlpha must track fade-out alpha (~0.90)");
            Require(wf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);

            // 3) Non-blended opaque post-3D cover: opaque transition fade TRUE and UpperFadeAlpha == 1.0.
            Require(wf.SubmitDrawPacket(upperDraw, &err), err);
            Require(wf.SubmitDrawPacket(opaqueSolid, &err), err);
            Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
            Require(wf.UpperFullscreenFadeActive() && wf.UpperOpaqueFullscreenFadeActive(),
                    "non-blended opaque fullscreen cover must activate UpperOpaqueFullscreenFadeActive");
            Require(std::fabs(wf.UpperFadeAlpha() - 1.0F) < 0.001F,
                    "non-blended opaque post-3D cover must publish UpperFadeAlpha == 1.0");
            Require(wf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);

            // 4) Smooth fade-in (1.0 -> 0.5 -> 0.0) using an 8x8 tiny solid fade texture
            //    (NW4C MyBase.bclim style) and steady gameplay (0.0).
            auto makeTinyTexFade = [&](uint8_t alphaByte) {
                auto p = makeUpperFullQuad(true, alphaByte);
                p.Registers[0x080U] = 0x01U;               // tex0 enabled
                p.Registers[0x082U] = (8U << 16U) | 8U;    // 8x8 solid fade texture
                return p;
            };
            Require(wf.SubmitDrawPacket(upperDraw, &err), err);
            Require(wf.SubmitDrawPacket(makeTinyTexFade(255U), &err), err);
            Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
            Require(std::fabs(wf.UpperFadeAlpha() - 1.0F) < 0.01F,
                    "8x8 tiny-texture fade-in start must publish UpperFadeAlpha == 1.0");
            Require(wf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);

            Require(wf.SubmitDrawPacket(upperDraw, &err), err);
            Require(wf.SubmitDrawPacket(makeTinyTexFade(128U), &err), err);
            Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
            Require(std::fabs(wf.UpperFadeAlpha() - (128.0F / 255.0F)) < 0.02F,
                    "8x8 tiny-texture fade-in mid must publish UpperFadeAlpha ~0.50");
            Require(wf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);

            // Steady gameplay with no fade quad: UpperFadeAlpha returns to 0.0.
            Require(wf.SubmitDrawPacket(upperDraw, &err), err);
            Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
            Require(wf.UpperFadeAlpha() == 0.0F,
                    "steady gameplay frame without fade quad must publish UpperFadeAlpha == 0.0");
            Require(wf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);

            // 5) PICA output-merger guards for post-3D fullscreen blackout/fade detection:
            //    reject alpha-only clears, stencil-tested shadow/fog quads, non-Always
            //    alpha-tested quads, non-COPY/non-CLEAR logic ops, partial scissors, Gas
            //    mode, and bright/colored non-black TEV/vertex quads while preserving true
            //    RGB-writing non-stenciled black fullscreen fades.
            auto runPost3dQuad = [&](const Sm3dlPicaDrawPacket& quad) {
                Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                Require(wf.SubmitDrawPacket(quad, &err), err);
                Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
            };
            auto finishLowerPass = [&]() {
                Require(wf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
            };
            auto makePerspUpperFullQuad = [&](bool alphaBlend, uint8_t alphaByte) {
                auto p = makeUpperFullQuad(alphaBlend, alphaByte);
                // Non-zero Z in W row routes through perspective constant-W path.
                p.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -0.001F, 1.0F};
                return p;
            };
            auto setTevConstantOnly = [](Sm3dlPicaDrawPacket& p, uint32_t rgba, bool fillPassthrough) {
                p.Registers[0x0C0U] = 0x00EE00EEU; // stage 0 RGB & Alpha = Constant (14)
                p.Registers[0x0C1U] = 0x00000000U;
                p.Registers[0x0C2U] = 0x00000000U; // Replace
                p.Registers[0x0C3U] = rgba;
                if (fillPassthrough) {
                    constexpr std::array<uint16_t, 5> kPass{0x0C8U, 0x0D0U, 0x0D8U, 0x0F0U, 0x0F8U};
                    for (uint16_t base : kPass) {
                        p.Registers[base + 0U] = 0x00FF00FFU; // Previous (15)
                        p.Registers[base + 2U] = 0x00000000U; // Replace
                    }
                }
            };

            // 5a) Alpha-only fullscreen post-3D quad (0x107 write mask = 0x0800, RGB = 0):
            //     must NOT trigger solid blackout or UpperFadeAlpha (both ortho & perspective).
            for (bool persp : {false, true}) {
                auto alphaOnly = persp ? makePerspUpperFullQuad(false, 255U)
                                       : makeUpperFullQuad(false, 255U);
                alphaOnly.Registers[0x107U] = 0x0800U; // Alpha write only, RGB disabled
                alphaOnly.Registers[0x102U] = 3U;      // LogicOp::Copy
                runPost3dQuad(alphaOnly);
                Require(!wf.UpperSolidBlackoutActive() &&
                            !wf.UpperOpaqueFullscreenFadeActive() &&
                            !wf.UpperFullscreenFadeActive() &&
                            wf.UpperFadeAlpha() == 0.0F,
                        "alpha-only fullscreen post-3D quad (0x107=0x0800) must not trigger blackout or UpperFadeAlpha");
                finishLowerPass();

                auto alphaOnlyBlended = persp ? makePerspUpperFullQuad(true, 255U)
                                              : makeUpperFullQuad(true, 255U);
                alphaOnlyBlended.Registers[0x107U] = 0x0800U;
                runPost3dQuad(alphaOnlyBlended);
                Require(!wf.UpperSolidBlackoutActive() &&
                            !wf.UpperOpaqueFullscreenFadeActive() &&
                            !wf.UpperFullscreenFadeActive() &&
                            wf.UpperFadeAlpha() == 0.0F,
                        "alpha-only blended fullscreen post-3D quad must not trigger blackout or UpperFadeAlpha");
                finishLowerPass();
            }

            // 5b) Stencil-tested fullscreen post-3D quad (0x105 bit 0 = 1):
            //     must NOT trigger solid blackout or UpperFadeAlpha (both ortho & perspective).
            for (bool persp : {false, true}) {
                auto stencilQuad = persp ? makePerspUpperFullQuad(false, 255U)
                                         : makeUpperFullQuad(false, 255U);
                stencilQuad.Registers[0x105U] = 0x00000021U; // stencil enabled, Equal
                stencilQuad.Registers[0x102U] = 3U;          // LogicOp::Copy
                runPost3dQuad(stencilQuad);
                Require(!wf.UpperSolidBlackoutActive() &&
                            !wf.UpperOpaqueFullscreenFadeActive() &&
                            !wf.UpperFullscreenFadeActive() &&
                            wf.UpperFadeAlpha() == 0.0F,
                        "stencil-tested fullscreen post-3D quad (0x105 bit 0=1) must not trigger blackout or UpperFadeAlpha");
                finishLowerPass();

                auto stencilBlended = persp ? makePerspUpperFullQuad(true, 255U)
                                            : makeUpperFullQuad(true, 255U);
                stencilBlended.Registers[0x105U] = 0x00000031U; // stencil enabled, NotEqual
                runPost3dQuad(stencilBlended);
                Require(!wf.UpperSolidBlackoutActive() &&
                            !wf.UpperOpaqueFullscreenFadeActive() &&
                            !wf.UpperFullscreenFadeActive() &&
                            wf.UpperFadeAlpha() == 0.0F,
                        "stencil-tested blended fullscreen post-3D quad must not trigger blackout or UpperFadeAlpha");
                finishLowerPass();
            }

            // 5c) Alpha-tested non-Always fullscreen post-3D quad (0x104):
            //     must NOT trigger solid blackout or UpperFadeAlpha; Always (1) still allowed.
            {
                auto alphaTested = makeUpperFullQuad(false, 255U);
                alphaTested.Registers[0x102U] = 3U;
                alphaTested.Registers[0x104U] = 0x00000061U; // enabled, Greater 0
                runPost3dQuad(alphaTested);
                Require(!wf.UpperSolidBlackoutActive() &&
                            !wf.UpperOpaqueFullscreenFadeActive() &&
                            wf.UpperFadeAlpha() == 0.0F,
                        "non-Always alpha-tested fullscreen post-3D quad must not trigger blackout or UpperFadeAlpha");
                finishLowerPass();

                auto alphaAlways = makeUpperFullQuad(false, 255U);
                alphaAlways.Registers[0x102U] = 3U;
                alphaAlways.Registers[0x104U] = 0x00000011U; // enabled, Always (1)
                setTevConstantOnly(alphaAlways, 0xFF000000U, true);
                runPost3dQuad(alphaAlways);
                Require(wf.UpperSolidBlackoutActive() &&
                            std::fabs(wf.UpperFadeAlpha() - 1.0F) < 0.001F,
                        "trivial Always alpha-tested black fullscreen quad must still trigger blackout");
                finishLowerPass();
            }

            // 5d) Logic-op non-COPY / non-CLEAR fullscreen quad (0x102):
            //     NoOp (6), Invert (7), And (1), Set (4) must NOT trigger blackout or fade.
            for (uint32_t badOp : {1U, 4U, 6U, 7U, 11U}) {
                auto logicQuad = makeUpperFullQuad(false, 255U);
                logicQuad.Registers[0x102U] = badOp;
                runPost3dQuad(logicQuad);
                Require(!wf.UpperSolidBlackoutActive() &&
                            !wf.UpperOpaqueFullscreenFadeActive() &&
                            wf.UpperFadeAlpha() == 0.0F,
                        "non-COPY/non-CLEAR logic-op fullscreen quad must not trigger blackout or fade");
                finishLowerPass();
            }

            // 5e) Non-black TEV constant fullscreen quad (TEV stage 0 = Constant with bright RGB):
            //     must NOT trigger UpperSolidBlackoutActive (both with and without passthrough stages,
            //     and for both non-blended LogicOp::Copy and alpha=255 blended white flash).
            for (bool fillPass : {true, false}) {
                auto brightConst = makeUpperFullQuad(false, 255U);
                brightConst.Registers[0x102U] = 3U; // LogicOp::Copy
                setTevConstantOnly(brightConst, 0xFFE0C860U, fillPass);
                runPost3dQuad(brightConst);
                Require(!wf.UpperSolidBlackoutActive() &&
                            !wf.UpperOpaqueFullscreenFadeActive() &&
                            !wf.UpperFullscreenFadeActive() &&
                            wf.UpperFadeAlpha() == 0.0F,
                        "non-black non-blended TEV constant fullscreen quad must NOT activate blackout, opaque fade, or fade=1");
                finishLowerPass();
            }
            {
                auto whiteFlashBlended = makeUpperFullQuad(true, 255U);
                setTevConstantOnly(whiteFlashBlended, 0xFFFFFFFFU, true);
                runPost3dQuad(whiteFlashBlended);
                Require(!wf.UpperSolidBlackoutActive() &&
                            wf.UpperOpaqueFullscreenFadeActive() &&
                            std::fabs(wf.UpperFadeAlpha() - 1.0F) < 0.001F,
                        "blended white flash must publish UpperFadeAlpha == 1.0 without setting UpperSolidBlackoutActive");
                finishLowerPass();
            }

            // 5f) Partial scissor & Gas fragment-op fullscreen quads must NOT trigger blackout/fade.
            {
                auto partialScissor = makeUpperFullQuad(false, 255U);
                partialScissor.Registers[0x065U] = 3U; // Include
                partialScissor.Registers[0x066U] = 0U;
                partialScissor.Registers[0x067U] = 40U | (399U << 16U); // only 41px strip
                runPost3dQuad(partialScissor);
                Require(!wf.UpperSolidBlackoutActive() && wf.UpperFadeAlpha() == 0.0F,
                        "partial Include-scissored fullscreen quad must not trigger blackout or UpperFadeAlpha");
                finishLowerPass();

                auto gasModeQuad = makeUpperFullQuad(false, 255U);
                gasModeQuad.Registers[0x100U] = 1U; // Gas mode
                runPost3dQuad(gasModeQuad);
                Require(!wf.UpperSolidBlackoutActive() && wf.UpperFadeAlpha() == 0.0F,
                        "Gas fragment-operation fullscreen quad must not trigger blackout or UpperFadeAlpha");
                finishLowerPass();
            }

            // 5g) Genuine RGB-writing non-stenciled black fullscreen quads MUST trigger blackout:
            //     - LogicOp::Clear with RGB-only mask (0x0700)
            //     - LogicOp::Copy with black TEV constant (0xFF000000)
            //     - LogicOp::Copy with PrimaryColor black vertex color even when 0x0C3 = 0xFFFFFFFF
            //     - Blended alpha=255 black quad
            {
                auto rgbClear = makeUpperFullQuad(false, 255U);
                rgbClear.Registers[0x107U] = 0x0700U; // RGB only (A=0)
                rgbClear.Registers[0x102U] = 0U;      // LogicOp::Clear
                runPost3dQuad(rgbClear);
                Require(wf.UpperSolidBlackoutActive() &&
                            std::fabs(wf.UpperFadeAlpha() - 1.0F) < 0.001F,
                        "RGB-writing non-stenciled LogicOp::Clear black quad must activate UpperSolidBlackoutActive and UpperFadeAlpha == 1.0");
                finishLowerPass();

                auto copyBlackConst = makeUpperFullQuad(false, 255U);
                copyBlackConst.Registers[0x102U] = 3U; // LogicOp::Copy
                setTevConstantOnly(copyBlackConst, 0xFF000000U, true);
                runPost3dQuad(copyBlackConst);
                Require(wf.UpperSolidBlackoutActive() &&
                            std::fabs(wf.UpperFadeAlpha() - 1.0F) < 0.001F,
                        "RGB-writing non-stenciled LogicOp::Copy black TEV quad must activate UpperSolidBlackoutActive and UpperFadeAlpha == 1.0");
                finishLowerPass();

                // Vertex-colored quad (O(1) = C(90) mapped to color semantic 8..11) with TEV = PrimaryColor (0)
                // and unused bright stage-0 constant 0xFFFFFFFF: black vertex -> blackout true; white vertex -> false.
                Sm3dlPicaShaderState colorSh = sh;
                colorSh.Swizzles[4] = Asm::Descriptor("xyzw");
                colorSh.SwizzleWordCount = 5U;
                colorSh.Program[4] = Asm::F1(Asm::MOV, Asm::O(1), Asm::C(90U), 0, 4);
                colorSh.Program[5] = Asm::F2(Asm::END, 0, 0);
                colorSh.ProgramWordCount = 6U;
                auto makeVertexColorCopyQuad = [&](std::array<float, 4> rgba) {
                    auto p = makeUpperFullQuad(false, 255U);
                    p.VertexShader = colorSh;
                    p.VertexShader.FloatUniforms[86] = {1.0F, 0.0F, 0.0F, 0.0F};
                    p.VertexShader.FloatUniforms[87] = {0.0F, 1.0F, 0.0F, 0.0F};
                    p.VertexShader.FloatUniforms[88] = {0.0F, 0.0F, 1.0F, 0.0F};
                    p.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, 0.0F, 1.0F};
                    p.VertexShader.FloatUniforms[90] = rgba;
                    p.Registers[0x2BDU] = 3U; // O(0) pos + O(1) color
                    p.Registers[0x051U] = 0x0B0A0908U; // R,G,B,A semantics
                    p.Registers[0x102U] = 3U; // LogicOp::Copy
                    p.Registers[0x0C0U] = 0x00000000U; // PrimaryColor (0)
                    p.Registers[0x0C3U] = 0xFFFFFFFFU; // unused bright constant
                    constexpr std::array<uint16_t, 5> kPass{0x0C8U, 0x0D0U, 0x0D8U, 0x0F0U, 0x0F8U};
                    for (uint16_t base : kPass) {
                        p.Registers[base + 0U] = 0x00FF00FFU;
                        p.Registers[base + 2U] = 0x00000000U;
                    }
                    return p;
                };
                runPost3dQuad(makeVertexColorCopyQuad({0.0F, 0.0F, 0.0F, 1.0F}));
                Require(wf.UpperSolidBlackoutActive() &&
                            std::fabs(wf.UpperFadeAlpha() - 1.0F) < 0.001F,
                        "vertex-colored black quad (PrimaryColor) must activate blackout even with bright unused TEV constant");
                finishLowerPass();

                runPost3dQuad(makeVertexColorCopyQuad({0.9F, 0.9F, 0.9F, 1.0F}));
                Require(!wf.UpperSolidBlackoutActive() &&
                            !wf.UpperOpaqueFullscreenFadeActive() &&
                            !wf.UpperFullscreenFadeActive() &&
                            wf.UpperFadeAlpha() == 0.0F,
                        "vertex-colored bright non-blended quad (PrimaryColor) must NOT activate blackout or fade=1");
                finishLowerPass();

                auto blendedBlack = makeUpperFullQuad(true, 255U);
                setTevConstantOnly(blendedBlack, 0xFF000000U, true);
                runPost3dQuad(blendedBlack);
                Require(wf.UpperSolidBlackoutActive() &&
                            std::fabs(wf.UpperFadeAlpha() - 1.0F) < 0.001F,
                        "alpha=255 blended black fullscreen fade must activate UpperSolidBlackoutActive and UpperFadeAlpha == 1.0");
                finishLowerPass();
            }

            // 5g-rtt) Wave 40: a 256x512 or 512x256 fullscreen textured quad sampling a live tracked
            //         offscreen RTT (both secondary upper-sized 240x400 RTTs and smaller offscreen RTTs)
            //         must NOT falsely trip isCaptureFadeQuad / UpperOpaqueFullscreenFadeActive (which
            //         would stall DRS); sampling a non-RTT capture texture of the same size MUST still trip it.
            {
                constexpr uint32_t kOffscreenRttAddr = 0x18600000U;
                constexpr uint32_t kNonRttCaptureAddr = 0x14000000U;
                for (const uint32_t texDimReg :
                     {uint32_t{(256U << 16U) | 512U}, uint32_t{(512U << 16U) | 256U}}) {
                    for (const bool smallOffscreen : {false, true}) {
                        // Render to the live RTT first so CtrWidescreenFilter tracks it this pass.
                        Sm3dlPicaDrawPacket rttDraw = upperDraw;
                        rttDraw.Registers[0x11DU] = kOffscreenRttAddr >> 3U;
                        if (smallOffscreen) {
                            rttDraw.Registers[0x11EU] = 128U | (127U << 12U) | (1U << 24U);
                        }
                        Require(wf.SubmitDrawPacket(rttDraw, &err), err);

                        auto liveRttComposite = makeUpperFullQuad(false, 255U);
                        liveRttComposite.Registers[0x080U] = 1U; // Tex0 enabled
                        liveRttComposite.Registers[0x082U] = texDimReg;
                        liveRttComposite.Registers[0x085U] = kOffscreenRttAddr >> 3U;
                        liveRttComposite.Registers[0x102U] = 3U; // LogicOp::Copy
                        runPost3dQuad(liveRttComposite);
                        Require(!wf.UpperOpaqueFullscreenFadeActive() &&
                                    !wf.UpperFullscreenFadeActive() &&
                                    !wf.UpperSolidBlackoutActive(),
                                "Wave 40: fullscreen 256x512/512x256 composite sampling tracked live RTT must NOT latch opaque fullscreen fade");
                        finishLowerPass();
                    }

                    // Negative control: identical quad sampling a non-RTT capture buffer still latches fade!
                    auto captureFade = makeUpperFullQuad(false, 255U);
                    captureFade.Registers[0x080U] = 1U;
                    captureFade.Registers[0x082U] = texDimReg;
                    captureFade.Registers[0x085U] = kNonRttCaptureAddr >> 3U;
                    captureFade.Registers[0x102U] = 3U;
                    runPost3dQuad(captureFade);
                    Require(wf.UpperOpaqueFullscreenFadeActive() && wf.UpperFullscreenFadeActive(),
                            "Wave 40 control: non-RTT 256x512/512x256 capture fade quad still latches opaque fullscreen fade");
                    finishLowerPass();
                }
            }

            // 5h) Start-of-pass black clear BEFORE 3D draws on a consecutive upper-only frame
            //     (without an intervening lower transfer) must NOT inherit the prior frame's 3D flag.
            {
                Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                // No lowerXfer before the next upper pass: clear quad runs BEFORE 3D scene.
                Require(wf.SubmitDrawPacket(opaqueSolid, &err), err);
                Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                Require(!wf.UpperSolidBlackoutActive() && wf.UpperFadeAlpha() == 0.0F,
                        "start-of-pass clear quad before 3D draws on consecutive upper frame must not trigger blackout");
                finishLowerPass();
            }

            // 5h-2) Wave 24C: File-Select-safe alpha-blended & tiny-textured solid blackout
            //       detection across both ortho and perspective paths, including pure-black
            //       loading passes where the 3D scene pauses (!Upper3dSceneActive()).
            {
                // (a) Textured 256x512 / 512x256 File Select capture quads must NEVER set
                //     UpperSolidBlackoutActive() (alone, post-3D, or on top of a black clear quad).
                for (bool persp : {false, true}) {
                    for (uint32_t dims : {(256U << 16U) | 512U, (512U << 16U) | 256U}) {
                        auto captureQuad = persp ? makePerspUpperFullQuad(false, 255U)
                                                 : makeUpperFullQuad(false, 255U);
                        captureQuad.Registers[0x080U] = 0x01U;
                        captureQuad.Registers[0x082U] = dims;
                        captureQuad.Registers[0x102U] = 3U; // LogicOp::Copy

                        // Pure 2D File Select capture quad alone:
                        Require(wf.SubmitDrawPacket(captureQuad, &err), err);
                        Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                        Require(!wf.UpperSolidBlackoutActive() && !wf.Upper3dSceneActive(),
                                "textured 256x512 File Select capture quad must NEVER set UpperSolidBlackoutActive");
                        finishLowerPass();

                        // Black clear followed by File Select capture quad:
                        Require(wf.SubmitDrawPacket(opaqueSolid, &err), err);
                        Require(wf.SubmitDrawPacket(captureQuad, &err), err);
                        Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                        Require(!wf.UpperSolidBlackoutActive(),
                                "File Select capture quad drawn after black clear must clear UpperSolidBlackoutActive");
                        finishLowerPass();

                        // Alpha=255 blended 256x512 capture quad:
                        auto blendedCapture = persp ? makePerspUpperFullQuad(true, 255U)
                                                    : makeUpperFullQuad(true, 255U);
                        blendedCapture.Registers[0x080U] = 0x01U;
                        blendedCapture.Registers[0x082U] = dims;
                        setTevConstantOnly(blendedCapture, 0xFF000000U, true);
                        Require(wf.SubmitDrawPacket(blendedCapture, &err), err);
                        Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                        Require(!wf.UpperSolidBlackoutActive(),
                                "alpha-blended 256x512 File Select capture quad must NEVER set UpperSolidBlackoutActive");
                        finishLowerPass();
                    }
                }

                // (b) Untextured AND tiny-textured (<=16x16) dark fullscreen alpha fade at
                //     alpha >= 0.99F (and non-blended dark cover) MUST set UpperSolidBlackoutActive()
                //     even when the 3D scene pauses during loading (!Upper3dSceneActive()), in
                //     both ortho and perspective paths; white flashes must remain false.
                for (bool persp : {false, true}) {
                    // Untextured dark alpha=255 fade on pure loading pass (no 3D draws):
                    auto untexDark = persp ? makePerspUpperFullQuad(true, 255U)
                                           : makeUpperFullQuad(true, 255U);
                    setTevConstantOnly(untexDark, 0xFF000000U, true);
                    Require(wf.SubmitDrawPacket(untexDark, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(wf.UpperSolidBlackoutActive() && !wf.Upper3dSceneActive() &&
                                std::fabs(wf.UpperFadeAlpha() - 1.0F) < 0.01F,
                            "untextured dark alpha=255 fade must set UpperSolidBlackoutActive even when 3D scene pauses");
                    finishLowerPass();

                    // Tiny-textured (8x8 and 16x16) dark alpha=255 fade on pure loading pass:
                    for (uint32_t dim : {8U, 16U}) {
                        auto tinyDark = persp ? makePerspUpperFullQuad(true, 255U)
                                              : makeUpperFullQuad(true, 255U);
                        tinyDark.Registers[0x080U] = 0x01U;
                        tinyDark.Registers[0x082U] = (dim << 16U) | dim;
                        setTevConstantOnly(tinyDark, 0xFF000000U, true);
                        Require(wf.SubmitDrawPacket(tinyDark, &err), err);
                        Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                        Require(wf.UpperSolidBlackoutActive() && !wf.Upper3dSceneActive() &&
                                    std::fabs(wf.UpperFadeAlpha() - 1.0F) < 0.01F,
                                "tiny-textured (<=16x16) dark alpha=255 fade must set UpperSolidBlackoutActive even without 3D draws");
                        finishLowerPass();
                    }

                    // Tiny-textured (8x8) WHITE flash at alpha=255 must NOT set UpperSolidBlackoutActive:
                    auto tinyWhite = persp ? makePerspUpperFullQuad(true, 255U)
                                           : makeUpperFullQuad(true, 255U);
                    tinyWhite.Registers[0x080U] = 0x01U;
                    tinyWhite.Registers[0x082U] = (8U << 16U) | 8U;
                    setTevConstantOnly(tinyWhite, 0xFFFFFFFFU, true);
                    Require(wf.SubmitDrawPacket(tinyWhite, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(!wf.UpperSolidBlackoutActive(),
                            "tiny-textured white flash must NEVER set UpperSolidBlackoutActive");
                    finishLowerPass();

                    // Non-blended dark opaque cover on pure loading pass (no 3D draws):
                    auto solidDark = persp ? makePerspUpperFullQuad(false, 255U)
                                           : makeUpperFullQuad(false, 255U);
                    solidDark.Registers[0x102U] = 3U;
                    setTevConstantOnly(solidDark, 0xFF000000U, true);
                    Require(wf.SubmitDrawPacket(solidDark, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(wf.UpperSolidBlackoutActive() && !wf.Upper3dSceneActive(),
                            "non-blended dark opaque blackout cover must set UpperSolidBlackoutActive without 3D draws");
                    finishLowerPass();
                }

                // (c) File-Select safety guard: any visible non-blackout UI draw rendered AFTER
                //     a blackout quad in the same upper pass clears UpperSolidBlackoutActive().
                {
                    const float uiVerts[24] = {
                        -0.5F, -0.5F, 0.0F, 1.0F,  0.5F, -0.5F, 0.0F, 1.0F,  0.5F,  0.5F, 0.0F, 1.0F,
                        -0.5F, -0.5F, 0.0F, 1.0F,  0.5F,  0.5F, 0.0F, 1.0F, -0.5F,  0.5F, 0.0F, 1.0F,
                    };
                    const uint32_t uiOff = vboCursor;
                    vboCursor += sizeof(uiVerts);
                    Require(mem.WriteBytes(kGuestBase + uiOff,
                                           std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(uiVerts),
                                                                    sizeof(uiVerts))),
                            "write menu sprite verts");
                    for (bool persp : {false, true}) {
                        auto bgClear = persp ? makePerspUpperFullQuad(true, 255U)
                                             : makeUpperFullQuad(true, 255U);
                        setTevConstantOnly(bgClear, 0xFF000000U, true);
                        auto menuSprite = persp ? makePerspUpperFullQuad(true, 255U)
                                                : makeUpperFullQuad(true, 255U);
                        menuSprite.Registers[0x203U] = uiOff;
                        menuSprite.Registers[0x080U] = 0x01U;
                        menuSprite.Registers[0x082U] = (64U << 16U) | 64U;
                        menuSprite.Registers[0x085U] = (kPhysicalBase + 0x00020000U) / 8U;
                        setTevConstantOnly(menuSprite, 0xFFFFFFFFU, true);

                        Require(wf.SubmitDrawPacket(bgClear, &err), err);
                        Require(wf.SubmitDrawPacket(menuSprite, &err), err);
                        Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                        Require(!wf.UpperSolidBlackoutActive(),
                                "visible UI/menu draw rendered after blackout quad must clear UpperSolidBlackoutActive");
                        finishLowerPass();
                    }
                }

                // (d) 0-draw upper pass immediately publishes Upper3dSceneActive() == false
                //     even without an intervening lower transfer, and next 3D pass restores true.
                {
                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(wf.Upper3dSceneActive(),
                            "3D upper pass must immediately publish Upper3dSceneActive == true");
                    // Upper-only 0-draw loading pass (no lowerXfer):
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(!wf.Upper3dSceneActive(),
                            "0-draw upper loading pass must immediately publish Upper3dSceneActive == false");
                    finishLowerPass();
                }

                // (e) Pure-black MemoryFill + 0-draw upper pass publishes
                //     UpperSolidBlackoutActive == true (and UpperFadeAlpha == 1.0)
                //     across RGBA8/RGB8/RGB565 black fills, while non-black fills,
                //     depth clears, visible draws, and TextureCopy writes clear it.
                {
                    auto makeUpperFill = [&](uint32_t value, uint32_t control) {
                        Sm3dlPicaMemoryFillCommand cmd{};
                        cmd.Fills[0].StartAddress = upperXfer.InputAddress;
                        cmd.Fills[0].EndAddress = upperXfer.InputAddress + 240U * 400U * 4U;
                        cmd.Fills[0].Value = value;
                        cmd.Fills[0].Control = control | 1U;
                        return cmd;
                    };

                    // RGBA8 black (A=0 and A=255), RGB8 black, RGB565 black:
                    const std::array<std::pair<uint32_t, uint32_t>, 4> blackFills{{
                        {0x00000000U, 1U << 9U}, // 32-bit RGBA8 (0,0,0,0)
                        {0x000000FFU, 1U << 9U}, // 32-bit RGBA8 (0,0,0,255)
                        {0x00000000U, 1U << 8U}, // 24-bit RGB8 (0,0,0)
                        {0x00000000U, 0U},       // 16-bit RGB565 (0,0,0)
                    }};
                    for (const auto& [val, ctrl] : blackFills) {
                        Require(wf.SubmitMemoryFill(makeUpperFill(val, ctrl), nullptr, &err), err);
                        Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                        Require(wf.UpperSolidBlackoutActive() &&
                                    wf.UpperOpaqueFullscreenFadeActive() &&
                                    std::fabs(wf.UpperFadeAlpha() - 1.0F) < 0.001F &&
                                    !wf.Upper3dSceneActive(),
                                "pure-black MemoryFill + 0-draw upper pass must publish UpperSolidBlackoutActive and fade=1");
                        finishLowerPass();
                    }

                    // Non-black fills & depth clears must NOT trigger blackout:
                    const std::array<std::pair<uint32_t, uint32_t>, 4> nonBlackFills{{
                        {0x0000FF00U, 1U << 9U}, // 32-bit RGBA8 blue
                        {0x00FFFFFFU, 1U << 9U}, // 32-bit depth clear / non-black RGB
                        {0x00FFFFFFU, 1U << 8U}, // 24-bit RGB8 white
                        {0x00000020U, 0U},       // 16-bit RGB565 non-black
                    }};
                    for (const auto& [val, ctrl] : nonBlackFills) {
                        Require(wf.SubmitMemoryFill(makeUpperFill(val, ctrl), nullptr, &err), err);
                        Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                        Require(!wf.UpperSolidBlackoutActive() &&
                                    wf.UpperFadeAlpha() == 0.0F,
                                "non-black MemoryFill + 0-draw upper pass must NOT trigger blackout");
                        finishLowerPass();
                    }

                    // Pure-black MemoryFill followed by a visible 3D draw clears blackout,
                    // and a subsequent 0-draw pass without a new black fill stays cleared:
                    Require(wf.SubmitMemoryFill(makeUpperFill(0x000000FFU, 1U << 9U), nullptr, &err), err);
                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(!wf.UpperSolidBlackoutActive() && wf.Upper3dSceneActive(),
                            "visible 3D draw after pure-black MemoryFill must clear blackout");
                    finishLowerPass();
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(!wf.UpperSolidBlackoutActive(),
                            "0-draw upper pass without a preceding pure-black MemoryFill must stay cleared");
                    finishLowerPass();

                    // Pure-black MemoryFill followed by a TextureCopy writing into the
                    // upper color buffer invalidates blackout status:
                    Require(wf.SubmitMemoryFill(makeUpperFill(0x00000000U, 1U << 9U), nullptr, &err), err);
                    Sm3dlPicaDisplayTransfer texCopy{};
                    texCopy.InputAddress = upperXfer.OutputAddress;
                    texCopy.OutputAddress = upperXfer.InputAddress;
                    texCopy.TextureCopyBytes = 240U * 400U * 4U;
                    Require(wf.SubmitDisplayTransfer(texCopy, nullptr, &err, nullptr), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(!wf.UpperSolidBlackoutActive(),
                            "TextureCopy overwriting black-filled upper buffer must clear blackout");
                    finishLowerPass();
                }
            }

            // 5i) Fullscreen post-process quads after 3D draws (live offscreen RTT bloom/blur
            //     pyramid composite, additive glow, zero-alpha / DstAlpha / semi-transparent
            //     atmospheric fog) must stay in World (Composition.Layer == Atmosphere, NOT
            //     CompositionDomain == Ui) so ApplyTargetFxaa runs AFTER them and BEFORE real
            //     sub-fullscreen 2D HUD widgets; zero-alpha / DstAlpha / non-dark opaque quads
            //     must not falsely trigger fade=1; Pause dim scrims and real opaque blackouts
            //     must still trigger cleanly without Atmosphere tagging.
            {
                auto makeUpperSubRect = [&](float left, float top, float right, float bottom, bool persp) {
                    const float minX = 1.0F - bottom / 120.0F;
                    const float maxX = 1.0F - top / 120.0F;
                    const float minY = 1.0F - right / 200.0F;
                    const float maxY = 1.0F - left / 200.0F;
                    const float verts[24] = {
                        minX, minY, 0.0F, 1.0F,  maxX, minY, 0.0F, 1.0F,  maxX, maxY, 0.0F, 1.0F,
                        minX, minY, 0.0F, 1.0F,  maxX, maxY, 0.0F, 1.0F,  minX, maxY, 0.0F, 1.0F,
                    };
                    const uint32_t off = vboCursor;
                    vboCursor += sizeof(verts);
                    Require(mem.WriteBytes(kGuestBase + off,
                                           std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts), sizeof(verts))),
                            "write upper sub-rect HUD verts");
                    auto p = makeUpperFullQuad(true, 255U);
                    p.Registers[0x203U] = off;
                    p.Registers[0x080U] = 0x01U;
                    p.Registers[0x082U] = (64U << 16U) | 64U;
                    p.Registers[0x085U] = (kPhysicalBase + 0x00020000U) / 8U;
                    if (persp) {
                        p.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -0.001F, 1.0F};
                    }
                    return p;
                };

                // Offscreen blur/bloom RTT draw (128x256) -> fullscreen ortho & persp RTT composite
                // -> sub-fullscreen 2D HUD sprite.
                constexpr uint32_t kBloomRttPhys = kPhysicalBase + 0x00180000U;
                auto offscreenBloomDraw = makeUpperFullQuad(false, 255U);
                offscreenBloomDraw.Registers[0x11DU] = kBloomRttPhys / 8U;
                offscreenBloomDraw.Registers[0x11EU] = 128U | (255U << 12U) | (1U << 24U);
                offscreenBloomDraw.Registers[0x041U] = encF24(64.0F);
                offscreenBloomDraw.Registers[0x043U] = encF24(128.0F);

                for (bool persp : {false, true}) {
                    (void)q.TakePendingDraws();
                    auto rttComposite = persp ? makePerspUpperFullQuad(true, 180U)
                                              : makeUpperFullQuad(true, 180U);
                    rttComposite.Registers[0x080U] = 0x01U; // tex0 enabled
                    rttComposite.Registers[0x082U] = (128U << 16U) | 256U;
                    rttComposite.Registers[0x085U] = kBloomRttPhys / 8U;
                    auto hudHeart = makeUpperSubRect(12.0F, 10.0F, 92.0F, 36.0F, persp);

                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDrawPacket(offscreenBloomDraw, &err), err);
                    Require(wf.SubmitDrawPacket(rttComposite, &err), err);
                    Require(wf.SubmitDrawPacket(hudHeart, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    const auto rttDraws = q.TakePendingDraws();
                    Require(rttDraws.size() == 4U &&
                                rttDraws[2].Packet.Composition.Layer == Sm3dlPicaCompositionLayer::Atmosphere &&
                                rttDraws[2].Packet.CompositionDomain != Sm3dlPicaCompositionDomain::Ui &&
                                rttDraws[3].Packet.CompositionDomain == Sm3dlPicaCompositionDomain::Ui &&
                                rttDraws[3].Packet.Composition.Layer != Sm3dlPicaCompositionLayer::Atmosphere &&
                                !wf.UpperFullscreenFadeActive() && !wf.UpperDimScrimActive(),
                            "fullscreen RTT bloom composite after 3D must stay Atmosphere (not Ui/fade/dim) while subsequent HUD sprite tags Ui");
                    finishLowerPass();
                }

                // Fullscreen additive glow, zero-alpha, low-opacity atmospheric tint
                // (alpha=4 ~0.016 and alpha=12 ~0.047 <= 0.06), and DstAlpha blend
                // (dstRgb=8) after 3D draws: all stay Atmosphere without fade=1.
                {
                    (void)q.TakePendingDraws();
                    auto additiveGlow = makeUpperFullQuad(true, 200U);
                    additiveGlow.Registers[0x101U] = (1U << 20U) | (6U << 16U); // dstRgb = One
                    auto zeroAlphaQuad = makeUpperFullQuad(true, 0U);
                    auto nearZeroQuad = makeUpperFullQuad(true, 4U); // 4/255 = 0.0157 <= 0.06
                    auto subtleTintQuad = makeUpperFullQuad(true, 12U); // 12/255 = 0.0471 <= 0.06
                    auto dstAlphaQuad = makeUpperFullQuad(true, 200U);
                    dstAlphaQuad.Registers[0x101U] = (8U << 20U) | (6U << 16U); // dstRgb = DestAlpha
                    auto hudSprite = makeUpperSubRect(12.0F, 10.0F, 92.0F, 36.0F, false);

                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDrawPacket(additiveGlow, &err), err);
                    Require(wf.SubmitDrawPacket(zeroAlphaQuad, &err), err);
                    Require(wf.SubmitDrawPacket(nearZeroQuad, &err), err);
                    Require(wf.SubmitDrawPacket(subtleTintQuad, &err), err);
                    Require(wf.SubmitDrawPacket(dstAlphaQuad, &err), err);
                    Require(wf.SubmitDrawPacket(hudSprite, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    const auto postDraws = q.TakePendingDraws();
                    Require(postDraws.size() == 7U &&
                                postDraws[1].Packet.Composition.Layer == Sm3dlPicaCompositionLayer::Atmosphere &&
                                postDraws[2].Packet.Composition.Layer == Sm3dlPicaCompositionLayer::Atmosphere &&
                                postDraws[3].Packet.Composition.Layer == Sm3dlPicaCompositionLayer::Atmosphere &&
                                postDraws[4].Packet.Composition.Layer == Sm3dlPicaCompositionLayer::Atmosphere &&
                                postDraws[5].Packet.Composition.Layer == Sm3dlPicaCompositionLayer::Atmosphere &&
                                postDraws[6].Packet.CompositionDomain == Sm3dlPicaCompositionDomain::Ui &&
                                !wf.UpperFullscreenFadeActive() &&
                                !wf.UpperOpaqueFullscreenFadeActive() &&
                                wf.UpperFadeAlpha() == 0.0F,
                            "additive, zero-alpha, <=0.06 atmospheric tint, and DstAlpha fullscreen quads after 3D must stay Atmosphere without fade=1, followed by Ui HUD");
                    finishLowerPass();

                    // Genuine fade ramp above 0.06 (alpha=18/255 = 0.0706 > 0.06) MUST activate fade=1 & UpperFadeAlpha.
                    (void)q.TakePendingDraws();
                    auto realFadeStart = makeUpperFullQuad(true, 18U);
                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDrawPacket(realFadeStart, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(wf.UpperFullscreenFadeActive() &&
                                !wf.UpperOpaqueFullscreenFadeActive() &&
                                std::fabs(wf.UpperFadeAlpha() - (18.0F / 255.0F)) < 0.01F,
                            "genuine fade ramp above 0.06 alpha must activate UpperFullscreenFadeActive and publish UpperFadeAlpha");
                    finishLowerPass();
                }

                // Semi-transparent atmospheric fog quad (alpha ~0.25) after 3D stays Atmosphere.
                {
                    (void)q.TakePendingDraws();
                    auto mistFog = makeUpperFullQuad(true, 64U);
                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDrawPacket(mistFog, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    const auto fogDraws = q.TakePendingDraws();
                    Require(fogDraws.size() == 2U &&
                                fogDraws[1].Packet.Composition.Layer == Sm3dlPicaCompositionLayer::Atmosphere &&
                                fogDraws[1].Packet.CompositionDomain != Sm3dlPicaCompositionDomain::Ui,
                            "semi-transparent atmospheric fog quad after 3D must stay Atmosphere");
                    finishLowerPass();
                }

                // Fullscreen Pause dim scrim (once UpperPauseDimActive latches) and genuine opaque
                // black fade MUST NOT be tagged Atmosphere.
                {
                    auto pauseScrim = makeUpperFullQuad(true, 128U);
                    auto pausePanel = makeUpperSubRect(90.0F, 50.0F, 310.0F, 160.0F, false);
                    // Frame 1 latches UpperPauseDimActive.
                    (void)q.TakePendingDraws();
                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDrawPacket(pauseScrim, &err), err);
                    Require(wf.SubmitDrawPacket(pausePanel, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(wf.UpperPauseDimActive(), "pause frame 1 must latch UpperPauseDimActive");
                    finishLowerPass();
                    // Frame 2 with UpperPauseDimActive==true: pause dim scrim stays non-Atmosphere,
                    // pause panel tags Ui.
                    (void)q.TakePendingDraws();
                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDrawPacket(pauseScrim, &err), err);
                    Require(wf.SubmitDrawPacket(pausePanel, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    const auto pauseDraws = q.TakePendingDraws();
                    Require(pauseDraws.size() == 3U &&
                                pauseDraws[1].Packet.Composition.Layer != Sm3dlPicaCompositionLayer::Atmosphere &&
                                pauseDraws[2].Packet.CompositionDomain == Sm3dlPicaCompositionDomain::Ui &&
                                wf.UpperPauseDimActive(),
                            "active Pause dim scrim must stay non-Atmosphere so Pause UI stays crisp after FXAA");
                    finishLowerPass();

                    // Clear pause state, then verify opaque black fade stays non-Atmosphere.
                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    finishLowerPass();
                    (void)q.TakePendingDraws();
                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDrawPacket(opaqueSolid, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    const auto blackDraws = q.TakePendingDraws();
                    Require(blackDraws.size() == 2U &&
                                blackDraws[1].Packet.Composition.Layer != Sm3dlPicaCompositionLayer::Atmosphere &&
                                wf.UpperSolidBlackoutActive() &&
                                wf.UpperOpaqueFullscreenFadeActive() &&
                                std::fabs(wf.UpperFadeAlpha() - 1.0F) < 0.001F,
                            "real opaque black fade must stay non-Atmosphere and trigger blackout/opaque fade");
                    finishLowerPass();
                }

                // Pure-2D screen (no 3D draws on pass): fullscreen quad stays non-Atmosphere.
                {
                    (void)q.TakePendingDraws();
                    auto menuBg = makePerspUpperFullQuad(true, 128U);
                    Require(wf.SubmitDrawPacket(menuBg, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    const auto pure2dDraws = q.TakePendingDraws();
                    Require(pure2dDraws.size() == 1U &&
                                pure2dDraws[0].Packet.Composition.Layer != Sm3dlPicaCompositionLayer::Atmosphere &&
                                pure2dDraws[0].Packet.CompositionDomain == Sm3dlPicaCompositionDomain::Ui,
                            "pure-2D fullscreen menu without 3D draws must keep Ui domain and never tag Atmosphere");
                    finishLowerPass();
                }

                // Wave 43A: A bright/colored pre-3D fullscreen sky/backdrop quad
                // drawn BEFORE 3D world geometry must NOT leave UpperOpaqueFullscreenFadeActive
                // or UpperDimScrimActive stuck true once 3D world draws render on top
                // (otherwise DRS, depth_prepass=auto, and swapchain drain freeze on
                // sky-quad outdoor zones). A pure-2D colored fade (no 3D draws) and a
                // post-3D opaque fade must still report UpperOpaqueFullscreenFadeActive.
                {
                    (void)q.TakePendingDraws();
                    auto brightSkyQuad = makePerspUpperFullQuad(true, 255U);
                    setTevConstantOnly(brightSkyQuad, 0xFFE8A0B8U, true); // opaque bright sky (non-dark)
                    Require(wf.SubmitDrawPacket(brightSkyQuad, &err), err);
                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(!wf.UpperOpaqueFullscreenFadeActive() &&
                                !wf.UpperFullscreenFadeActive() &&
                                !wf.UpperDimScrimActive() &&
                                wf.UpperFadeAlpha() == 0.0F,
                            "Wave 43A: pre-3D bright sky quad covered by 3D draws must clear opaque-fade/dim-scrim state");
                    finishLowerPass();

                    // Negative 1: same bright opaque quad with NO 3D draws following (pure-2D white/color flash).
                    (void)q.TakePendingDraws();
                    Require(wf.SubmitDrawPacket(brightSkyQuad, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(wf.UpperOpaqueFullscreenFadeActive() &&
                                std::fabs(wf.UpperFadeAlpha() - 1.0F) < 0.001F,
                            "Wave 43A: pure-2D opaque bright fade without 3D draws must remain UpperOpaqueFullscreenFadeActive");
                    finishLowerPass();

                    // Negative 2: post-3D bright opaque fade (3D draws first, then white/color flash on top).
                    (void)q.TakePendingDraws();
                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDrawPacket(brightSkyQuad, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(wf.UpperOpaqueFullscreenFadeActive() &&
                                std::fabs(wf.UpperFadeAlpha() - 1.0F) < 0.001F,
                            "Wave 43A: post-3D opaque bright fade must remain UpperOpaqueFullscreenFadeActive");
                    finishLowerPass();

                    // Wave 47: Mid-scene depthless fullscreen sky/backdrop quad drawn AFTER
                    // initial 3D geometry and BEFORE subsequent 3D world geometry MUST clear
                    // opaque-fade/dim-scrim state once subsequent depth-tested 3D draws run
                    // (otherwise DRS, depth_prepass=auto, and ScaleForce pacing stall on
                    // mid-scene sky-quad zones).
                    (void)q.TakePendingDraws();
                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDrawPacket(brightSkyQuad, &err), err);
                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(!wf.UpperOpaqueFullscreenFadeActive() &&
                                !wf.UpperFullscreenFadeActive() &&
                                !wf.UpperDimScrimActive() &&
                                wf.UpperFadeAlpha() == 0.0F,
                            "Wave 47: mid-scene opaque sky/backdrop quad followed by 3D draws must clear fade/dim state");
                    finishLowerPass();

                    // Wave 47: Same for a mid-scene high-opacity (220/255 >= 0.85) blended haze quad
                    // followed by depth-tested 3D world draws.
                    (void)q.TakePendingDraws();
                    auto midHazeQuad = makePerspUpperFullQuad(true, 220U);
                    setTevConstantOnly(midHazeQuad, 0xDCE0B090U, true);
                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDrawPacket(midHazeQuad, &err), err);
                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(!wf.UpperOpaqueFullscreenFadeActive() &&
                                !wf.UpperFullscreenFadeActive() &&
                                !wf.UpperDimScrimActive() &&
                                wf.UpperFadeAlpha() == 0.0F,
                            "Wave 47: mid-scene >=0.85 alpha haze quad followed by 3D draws must clear fade/dim state");
                    finishLowerPass();

                    // Wave 47 negative: genuine end-of-frame post-3D opaque fade followed ONLY by
                    // a depthless 2D HUD/icon draw (no subsequent depth-tested 3D draws) MUST stay active.
                    (void)q.TakePendingDraws();
                    auto small2dHud = makeUpperFullQuad(false, 255U);
                    small2dHud.Registers[0x080U] = 0x01U;
                    // Shrink small2dHud to a small top-left icon quad.
                    small2dHud.VertexShader.FloatUniforms[0] = {0.0F, 0.0F, 0.0F, 0.0F};
                    Require(wf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(wf.SubmitDrawPacket(brightSkyQuad, &err), err);
                    Require(wf.SubmitDrawPacket(small2dHud, &err), err);
                    Require(wf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(wf.UpperOpaqueFullscreenFadeActive() &&
                                std::fabs(wf.UpperFadeAlpha() - 1.0F) < 0.001F,
                            "Wave 47 negative: post-3D opaque fade followed only by depthless 2D UI must stay active");
                    finishLowerPass();
                }

                // Dynamic LowerMenuLifts: transparent 2D menu draw lifting (drops
                // fullscreen backdrops > MaxDrawWidth x MaxDrawHeight, runs on 2D
                // upper scenes independently of HideHud / HudScale / LowerHudSuppressed,
                // supports dual-band lifts, respects upperFullscreenFadeCover, and
                // optional CountsForHudPresence latches LowerHudPresent on 3D scenes).
                {
                    CtrWidescreenFilter liftWf(q, view, 16.0F / 15.0F);
                    liftWf.SetLowerHudRequiresUpper3dScene(true);
                    liftWf.SetLowerHudSuppressOnFullscreenFade(true);
                    liftWf.SetLowerHudSuppressed(true);
                    liftWf.SetHideHud(true);
                    liftWf.SetHudScale(1.25F);
                    liftWf.SetLowerHudComposeEnabled(false);

                    // Upper 2D background draw (non-3D textured full-screen backdrop, 256x256).
                    auto upper2dBg = makeUpperFullQuad(false, 255U);
                    upper2dBg.Registers[0x080U] = 0x01U;
                    upper2dBg.Registers[0x082U] = (256U << 16U) | 256U;
                    upper2dBg.Registers[0x102U] = 3U; // LogicOp::Copy
                    setTevConstantOnly(upper2dBg, 0xFFFFE040U, true);

                    // Lower draws:
                    //   - fullscreen 320x240 backdrop (MUST be dropped!)
                    //   - upper band button pill [12..308, 44..108] (matched by lift 0)
                    //   - bottom-left back button [-2..85, 206..270] (overlaps lift 1, clipped)
                    //   - offscreen button [40..280, 286..340] (MUST be dropped!)
                    const auto lowerFullBg = makeLowerQuads({{0.0F, 0.0F, 320.0F, 240.0F}}, 256U, 256U);
                    const auto lowerBtnPill = makeLowerQuads({{12.0F, 44.0F, 308.0F, 108.0F}}, 32U, 64U);
                    const auto lowerBackBtn = makeLowerQuads({{-2.0F, 206.0F, 85.0F, 270.0F}}, 8U, 64U);
                    const auto lowerOffscreenBtn = makeLowerQuads({{40.0F, 286.0F, 280.0F, 340.0F}}, 32U, 64U);

                    std::array<CtrWidescreenFilter::LowerMenuLiftSpec, 2> lifts{};
                    lifts[0].Active = true;
                    lifts[0].SrcLeft = 0.0F;
                    lifts[0].SrcTop = 36.0F;
                    lifts[0].SrcRight = 320.0F;
                    lifts[0].SrcBottom = 192.0F;
                    lifts[0].MaxDrawWidth = 316.0F;
                    lifts[0].MaxDrawHeight = 230.0F;
                    lifts[0].AnchorX = 160.0F;
                    lifts[0].AnchorY = 113.0F;
                    lifts[0].TargetX = 200.0F;
                    lifts[0].TargetY = 174.5F;
                    lifts[0].Scale = 0.45F;
                    lifts[0].WideSide = 0.0F;
                    lifts[0].ClipToSourceRegion = true;
                    lifts[0].ClipLeft = 0.0F;
                    lifts[0].ClipTop = 36.0F;
                    lifts[0].ClipRight = 320.0F;
                    lifts[0].ClipBottom = 192.0F;

                    lifts[1].Active = true;
                    lifts[1].SrcLeft = 0.0F;
                    lifts[1].SrcTop = 204.0F;
                    lifts[1].SrcRight = 86.0F;
                    lifts[1].SrcBottom = 240.0F;
                    lifts[1].MaxDrawWidth = 92.0F;
                    lifts[1].MaxDrawHeight = 70.0F;
                    lifts[1].AnchorX = 43.0F;
                    lifts[1].AnchorY = 222.0F;
                    lifts[1].TargetX = 36.0F;
                    lifts[1].TargetY = 194.0F;
                    lifts[1].Scale = 0.50F;
                    lifts[1].WideSide = 0.0F;
                    lifts[1].ClipToSourceRegion = true;
                    lifts[1].ClipLeft = 0.0F;
                    lifts[1].ClipTop = 204.0F;
                    lifts[1].ClipRight = 86.0F;
                    lifts[1].ClipBottom = 240.0F;
                    liftWf.SetLowerMenuLifts(lifts.data(), lifts.size());

                    auto runMenuFrame = [&](bool withFade) {
                        (void)q.TakePendingDraws();
                        (void)q.TakePendingDisplayTransfers();
                        Require(liftWf.SubmitDrawPacket(upper2dBg, &err), err);
                        if (withFade) {
                            Require(liftWf.SubmitDrawPacket(opaqueAlpha, &err), err);
                        }
                        Require(liftWf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                        Require(liftWf.SubmitDrawPacket(lowerFullBg, &err), err);
                        Require(liftWf.SubmitDrawPacket(lowerBtnPill, &err), err);
                        Require(liftWf.SubmitDrawPacket(lowerBackBtn, &err), err);
                        Require(liftWf.SubmitDrawPacket(lowerOffscreenBtn, &err), err);
                        Require(liftWf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
                        return q.TakePendingDraws();
                    };

                    // Frame 1 calibrates upper/lower same-target; Frame 2 composes on pure 2D upper scene!
                    (void)runMenuFrame(false);
                    const uint64_t liftedBefore = liftWf.Stats().LiftedLowerMenuDraws;
                    const auto f2 = runMenuFrame(false);
                    Require(f2.size() == 3U &&
                                liftWf.Stats().LiftedLowerMenuDraws == liftedBefore + 2U,
                            "LowerMenuLifts must compose on 2D upper scenes independently of HideHud/LowerHudSuppressed, drop 320x240 backdrop and offscreen draws, and lift both bands");
                    // Verify scale ignores HudScale=1.25F (exact 0.45 and 0.50 scale viewports!).
                    Require(std::fabs(f2[1].State.Viewport.HalfHeight - 160.0F * 0.45F) < 0.5F &&
                                std::fabs(f2[2].State.Viewport.HalfHeight - 160.0F * 0.50F) < 0.5F,
                            "LowerMenuLifts with ApplyHudScale=false must stay immune to HudScale=1.25F");

                    // Fullscreen fade on upper screen must suppress LowerMenuLifts composition cleanly.
                    const uint64_t liftedBeforeFade = liftWf.Stats().LiftedLowerMenuDraws;
                    (void)runMenuFrame(true);
                    Require(liftWf.Stats().LiftedLowerMenuDraws == liftedBeforeFade,
                            "LowerMenuLifts must not compose during an upper fullscreen fade cover");

                    // Disabling LowerMenuLiftComposeEnabled (manual bottom modal open) must suppress lifting.
                    liftWf.SetLowerMenuLiftComposeEnabled(false);
                    const uint64_t liftedBeforeModal = liftWf.Stats().LiftedLowerMenuDraws;
                    (void)runMenuFrame(false);
                    Require(liftWf.Stats().LiftedLowerMenuDraws == liftedBeforeModal,
                            "SetLowerMenuLiftComposeEnabled(false) must suppress LowerMenuLifts");
                    liftWf.SetLowerMenuLiftComposeEnabled(true);

                    // CountsForHudPresence + RequireUpper3dScene + HideWithHud integration:
                    // lifts a mode-specific HUD element on 3D upper scene and latches LowerHudPresent().
                    liftWf.SetHideHud(false);
                    liftWf.SetLowerHudSuppressed(false);
                    liftWf.SetHudScale(1.0F);
                    CtrWidescreenFilter::LowerMenuLiftSpec hudLift{};
                    hudLift.Active = true;
                    hudLift.SrcLeft = 8.0F;
                    hudLift.SrcTop = 2.0F;
                    hudLift.SrcRight = 260.0F;
                    hudLift.SrcBottom = 40.0F;
                    hudLift.MinDrawWidth = 30.0F;
                    hudLift.MinDrawHeight = 14.0F;
                    hudLift.MaxDrawWidth = 252.0F;
                    hudLift.MaxDrawHeight = 38.0F;
                    hudLift.AnchorX = 13.0F;
                    hudLift.AnchorY = 5.0F;
                    hudLift.TargetX = 10.0F;
                    hudLift.TargetY = 6.5F;
                    hudLift.Scale = 0.68F;
                    hudLift.WideSide = -1.0F;
                    hudLift.ClipToSourceRegion = false;
                    hudLift.RequiredTextureWidth = 256U;
                    hudLift.RequiredTextureHeight = 512U;
                    hudLift.RequireUpper3dScene = true;
                    hudLift.HideWithHud = true;
                    hudLift.ApplyHudScale = true;
                    hudLift.CountsForHudPresence = true;
                    liftWf.SetLowerMenuLifts(&hudLift, 1U);

                    const auto courseLabel = makeLowerQuads({{13.0F, 5.0F, 130.0F, 35.0F}}, 256U, 512U);
                    // On 2D upper scene (no 3D), RequireUpper3dScene prevents presence latch.
                    (void)q.TakePendingDraws();
                    Require(liftWf.SubmitDrawPacket(upper2dBg, &err), err);
                    Require(liftWf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(liftWf.SubmitDrawPacket(lowerFullBg, &err), err);
                    Require(liftWf.SubmitDrawPacket(courseLabel, &err), err);
                    Require(liftWf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
                    Require(!liftWf.LowerHudPresent(),
                            "RequireUpper3dScene LowerMenuLift must not latch LowerHudPresent on pure 2D upper scene");

                    // On 3D upper scene, lifts course label AND latches LowerHudPresent() == true!
                    (void)q.TakePendingDraws();
                    Require(liftWf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(liftWf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(liftWf.SubmitDrawPacket(lowerFullBg, &err), err);
                    Require(liftWf.SubmitDrawPacket(courseLabel, &err), err);
                    Require(liftWf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
                    const auto f3d = q.TakePendingDraws();
                    Require(f3d.size() == 2U && liftWf.LowerHudPresent(),
                            "CountsForHudPresence LowerMenuLift on 3D upper scene must lift draw and latch LowerHudPresent");

                    // A CountsForHudPresence lift's presence bit (16 + lift index,
                    // above the 16 LowerHudRegion bits) reaches the auto-mode
                    // classifier whole: a lift-only frame satisfies
                    // RequireLowerHudMatch, and a frame without it does not.
                    {
                        CtrWidescreenFilter presenceWf(q, view, 16.0F / 15.0F);
                        presenceWf.SetLowerMenuLifts(&hudLift, 1U);
                        CtrTitleProfile::LowerScreenAutoModeRule needsHud{};
                        needsHud.Action = LowerScreenAutoAction::SuppressOverlay;
                        needsHud.RequireNoLowerHudMatch = false;
                        needsHud.RequireLowerHudMatch = true;
                        needsHud.MinTexturedDraws = 1U;
                        needsHud.EnterStreak = 1U;
                        needsHud.ExitStreak = 1U;
                        presenceWf.SetLowerAutoModeRules(&needsHud, 1U);
                        const auto runPresenceFrame = [&](bool withLabel) {
                            (void)q.TakePendingDraws();
                            (void)q.TakePendingDisplayTransfers();
                            Require(presenceWf.SubmitDrawPacket(upperDraw, &err), err);
                            Require(presenceWf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                            Require(presenceWf.SubmitDrawPacket(lowerFullBg, &err), err);
                            if (withLabel) {
                                Require(presenceWf.SubmitDrawPacket(courseLabel, &err), err);
                            }
                            Require(presenceWf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
                        };
                        bool enteredOnLift = false;
                        for (int f = 0; f < 3 && !enteredOnLift; ++f) {
                            runPresenceFrame(true);
                            enteredOnLift = presenceWf.LastMatchedLowerHudMask() == 0U &&
                                            presenceWf.ActiveAutoModeIndex() == 0;
                        }
                        Require(enteredOnLift,
                                "lift-only HUD presence (bit 16) must satisfy a RequireLowerHudMatch auto-mode rule");
                        runPresenceFrame(false);
                        Require(presenceWf.ActiveAutoModeIndex() == -1,
                                "RequireLowerHudMatch auto-mode rule must exit once the lifted HUD draw is gone");
                        (void)q.TakePendingDraws();
                        (void)q.TakePendingDisplayTransfers();
                    }

                    // Clearing LowerMenuLifts drops LowerHudPresent on next frame.
                    liftWf.SetLowerMenuLifts(nullptr, 0U);
                    Require(liftWf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(liftWf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(liftWf.SubmitDrawPacket(lowerFullBg, &err), err);
                    Require(liftWf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
                    Require(!liftWf.LowerHudPresent(),
                            "clearing LowerMenuLifts must clear LowerHudPresent on next frame");
                }

                // Wave 2B: descending stage fade-in curtain vs Pause dim scrim + LastUpperProbeMask().
                {
                    CtrWidescreenFilter bannerWf(q, view, 4.0F / 3.0F);
                    CtrTitleProfile::UpperDialogTransform bannerTx{};
                    bannerTx.Enabled = true;
                    bannerTx.SrcLeft = 40.0F;
                    bannerTx.SrcTop = 150.0F;
                    bannerTx.SrcRight = 360.0F;
                    bannerTx.SrcBottom = 230.0F;
                    bannerTx.Scale = 0.66F;
                    bannerTx.AnchorX = 200.0F;
                    bannerTx.AnchorY = 190.0F;
                    bannerTx.TargetX = 200.0F;
                    bannerTx.TargetY = 200.0F;
                    bannerWf.SetUpperDialogTransform(bannerTx);

                    CtrTitleProfile::UpperDrawProbe probe{};
                    probe.SrcLeft = 10.0F; probe.SrcTop = 10.0F;
                    probe.SrcRight = 80.0F; probe.SrcBottom = 60.0F;
                    probe.MinDrawWidth = 20.0F; probe.MaxDrawWidth = 60.0F;
                    probe.MinDrawHeight = 10.0F; probe.MaxDrawHeight = 40.0F;
                    probe.TexturedOnly = false;
                    bannerWf.SetUpperDrawProbes(&probe, 1U);

                    // Frame 0: opaque area-entry blackout (alpha=255) arms descending stage curtain.
                    Require(bannerWf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(bannerWf.SubmitDrawPacket(makeUpperFullQuad(true, 255U), &err), err);
                    Require(bannerWf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(bannerWf.LastUpperProbeMask() == 0U, "no upper probe hit on blackout frame");
                    Require(bannerWf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
                    (void)q.TakePendingBatch();

                    // Frame 1: descending fade-in curtain (alpha=200 < 255) + textured area-entry
                    // stage banner (240x52) + probe quad -> banner MUST transform at 0.66x on Frame 1,
                    // must NOT latch UpperPauseDimActive, AND probe bit 0 must publish!
                    auto makeStageBanner = [&]() {
                        auto pkt = makeUpperSubRect(80.0F, 162.0F, 320.0F, 214.0F, false);
                        pkt.Registers[0x080U] = 0x01U;
                        return pkt;
                    };
                    const uint64_t txBefore = bannerWf.Stats().TransformedUpperDialogDraws;
                    Require(bannerWf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(bannerWf.SubmitDrawPacket(makeUpperFullQuad(true, 200U), &err), err);
                    Require(bannerWf.SubmitDrawPacket(makeStageBanner(), &err), err);
                    Require(bannerWf.SubmitDrawPacket(makeUpperSubRect(20.0F, 20.0F, 60.0F, 40.0F, false), &err), err);
                    Require(bannerWf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(bannerWf.Stats().TransformedUpperDialogDraws == txBefore + 1U,
                            "descending stage fade-in curtain must NOT block stage banner UpperDialogTransform on frame 1");
                    Require(!bannerWf.UpperPauseDimActive(),
                            "descending stage fade-in curtain with stage banner must not latch UpperPauseDimActive");
                    Require(bannerWf.LastUpperProbeMask() == 1U,
                            "LastUpperProbeMask must publish hit upper probe bitmask");
                    Require(bannerWf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
                    (void)q.TakePendingBatch();

                    // Frame 2: curtain continues descending (alpha=140 < 200) with a CENTER-band
                    // textured stage banner (240x66 at y=86..152, NOT a bottom band dialog!) ->
                    // banner must transform via UpperDialogTransform centerActive on frame 2 too!
                    auto makeCenterStageBanner = [&]() {
                        auto pkt = makeUpperSubRect(80.0F, 86.0F, 320.0F, 152.0F, false);
                        pkt.Registers[0x080U] = 0x01U;
                        return pkt;
                    };
                    const uint64_t txBeforeF2 = bannerWf.Stats().TransformedUpperDialogDraws;
                    Require(bannerWf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(bannerWf.SubmitDrawPacket(makeUpperFullQuad(true, 140U), &err), err);
                    Require(bannerWf.SubmitDrawPacket(makeCenterStageBanner(), &err), err);
                    Require(bannerWf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(bannerWf.Stats().TransformedUpperDialogDraws == txBeforeF2 + 1U,
                            "continued descending stage fade-in curtain must keep transforming center stage banner");
                    Require(!bannerWf.UpperPauseDimActive(),
                            "continued descending stage fade-in curtain must not latch UpperPauseDimActive");
                    Require(bannerWf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
                    (void)q.TakePendingBatch();

                    // Clear curtain on rendered 3D frame (no fade quad).
                    Require(bannerWf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(bannerWf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(bannerWf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
                    (void)q.TakePendingBatch();

                    // Non-curtain Pause dim scrim (alpha=140 from 0.0) with a non-band center modal
                    // MUST still block UpperDialogTransform and latch UpperPauseDimActive!
                    const uint64_t txBeforePause = bannerWf.Stats().TransformedUpperDialogDraws;
                    Require(bannerWf.SubmitDrawPacket(upperDraw, &err), err);
                    Require(bannerWf.SubmitDrawPacket(makeUpperFullQuad(true, 140U), &err), err);
                    auto pauseModal = makeUpperSubRect(100.0F, 90.0F, 300.0F, 155.0F, false);
                    pauseModal.Registers[0x080U] = 0x01U;
                    Require(bannerWf.SubmitDrawPacket(pauseModal, &err), err);
                    Require(bannerWf.SubmitDrawPacket(makeUpperSubRect(100.0F, 170.0F, 300.0F, 210.0F, false), &err), err);
                    Require(bannerWf.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                    Require(bannerWf.Stats().TransformedUpperDialogDraws == txBeforePause,
                            "Pause dim scrim (not descending from blackout) must still hold UpperDialogTransform");
                    Require(bannerWf.UpperPauseDimActive(),
                            "Pause dim scrim with modal must still latch UpperPauseDimActive");
                    Require(bannerWf.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
                    (void)q.TakePendingBatch();

                    // Wave 11: configurable TopDialogMinWidth/TopDialogMinHeight scales a
                    // compact 182x41 scale-in top stage banner on Frame 1 while defaults
                    // (220x42) leave it untouched.
                    {
                        auto makeCompactTopBanner = [&]() {
                            auto pkt = makeUpperSubRect(109.0F, 10.0F, 291.0F, 51.0F, false);
                            pkt.Registers[0x080U] = 0x01U;
                            return pkt;
                        };
                        CtrTitleProfile::UpperDialogTransform topDef{};
                        topDef.Enabled = true;
                        topDef.SrcLeft = -96.0F; topDef.SrcTop = 56.0F;
                        topDef.SrcRight = 496.0F; topDef.SrcBottom = 312.0F;
                        topDef.AnchorX = 200.0F; topDef.AnchorY = 236.0F;
                        topDef.TargetX = 200.0F; topDef.TargetY = 228.0F;
                        topDef.Scale = 0.66F;
                        topDef.ApplyToTopDialog = true;
                        topDef.TopSrcTop = -64.0F; topDef.TopSrcBottom = 136.0F;
                        topDef.TopAnchorY = 6.0F; topDef.TopTargetY = 10.0F;

                        CtrWidescreenFilter wfDef(q, view, 4.0F / 3.0F);
                        wfDef.SetUpperDialogTransform(topDef);
                        Require(wfDef.SubmitDrawPacket(upperDraw, &err), err);
                        Require(wfDef.SubmitDrawPacket(makeCompactTopBanner(), &err), err);
                        Require(wfDef.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                        Require(wfDef.Stats().TransformedUpperDialogDraws == 0U,
                                "default 220x42 TopDialogMin threshold must leave 182x41 banner untouched");
                        Require(wfDef.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
                        (void)q.TakePendingBatch();

                        CtrTitleProfile::UpperDialogTransform topCompact = topDef;
                        topCompact.TopDialogMinWidth = 128.0F;
                        topCompact.TopDialogMinHeight = 36.0F;
                        CtrWidescreenFilter wfCompact(q, view, 4.0F / 3.0F);
                        wfCompact.SetUpperDialogTransform(topCompact);
                        Require(wfCompact.SubmitDrawPacket(upperDraw, &err), err);
                        Require(wfCompact.SubmitDrawPacket(makeCompactTopBanner(), &err), err);
                        Require(wfCompact.SubmitDisplayTransfer(upperXfer, nullptr, &err, nullptr), err);
                        Require(wfCompact.Stats().TransformedUpperDialogDraws == 1U,
                                "custom 128x36 TopDialogMin threshold must scale 182x41 top stage banner on Frame 1");
                        Require(wfCompact.SubmitDisplayTransfer(lowerXfer, nullptr, &err, nullptr), err);
                        (void)q.TakePendingBatch();
                    }
                }
            }
        }

        // Fix #5b regression: split overlays hold across 20 empty frames,
        // while centered/docked floating AutoModal popups (e.g. Weather Vane
        // map popup) fade out in 2 empty frames instead of lingering black.
        {
            using Sm3dl::Renderer::UiOverlayAnchor;
            Require(CtrOverlayEmptyFadeThreshold(UiOverlayAnchor::SplitLeft) == 20U &&
                        CtrOverlayEmptyFadeThreshold(UiOverlayAnchor::SplitRight) == 20U &&
                        CtrOverlayEmptyFadeThreshold(UiOverlayAnchor::Center) == 2U &&
                        CtrOverlayEmptyFadeThreshold(UiOverlayAnchor::DockLeft) == 2U &&
                        CtrOverlayEmptyFadeThreshold(UiOverlayAnchor::DockRight) == 2U,
                    "split overlays must use 20-frame empty-fade hold while floating AutoModals use 2 frames");
        }

        // Wave 7D Bug 3 & Bug 4 regression tests:
        // (1) Stereo -> Mono transition with 0 lower transfers (with & without GSP notification,
        //     single-buffered, double-buffered, and reusing an armed interleaved right-eye color buffer).
        // (2) Shared-depth stereo unpresented second upper 3D eye + dead offscreen bloom chain,
        //     ping-pong double-buffered mono negative test, and sampled shared-depth RTT negative test.
        {
            namespace Asm = PicaVertexProgramTestAssembler;
            constexpr float kWide = 4.0F / 3.0F;
            constexpr uint32_t kGuestBase = 0x14000000U;
            constexpr uint32_t kPhysBase = 0x18000000U;
            constexpr uint32_t kMemSize = 0x00800000U;
            constexpr uint32_t kEyeAOff = 0x00080000U;
            constexpr uint32_t kEyeBOff = 0x00100000U;
            constexpr uint32_t kDepthDOff = 0x00180000U;
            constexpr uint32_t kLowerOff = 0x00200000U;
            constexpr uint32_t kCopyAOff = 0x00280000U;
            constexpr uint32_t kCopyBOff = 0x00300000U;
            constexpr uint32_t kBloom1Off = 0x00380000U;
            constexpr uint32_t kBloom2Off = 0x003A0000U;
            constexpr uint32_t kStaticTexOff = 0x003C0000U;
            constexpr uint32_t kLcdL0Off = 0x00400000U;
            constexpr uint32_t kLcdR0Off = 0x00480000U;
            constexpr uint32_t kLcdL1Off = 0x00500000U;
            constexpr uint32_t kLcdR1Off = 0x00580000U;
            constexpr uint32_t kLcdLowerOff = 0x00600000U;
            constexpr uint32_t kVboOff = 0x00680000U;

            std::string err;
            NativeA32Memory rawMem;
            Require(rawMem.MapRegion({"vram", kGuestBase, kMemSize, true, false, {}}, &err),
                    "wave7d: failed to map synthetic VRAM");
            const float triVerts[12] = {
                -1.0F, -1.0F, 0.0F, 1.0F,
                 1.0F, -1.0F, 0.0F, 1.0F,
                 0.0F,  1.0F, 0.0F, 1.0F,
            };
            Require(rawMem.WriteBytes(
                        kGuestBase + kVboOff,
                        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(triVerts), sizeof(triVerts))),
                    "wave7d: failed to write synthetic vertex buffer");
            const Sm3dlPicaPhysicalMemoryView testMem(
                rawMem, std::vector<Sm3dlPicaPhysicalMemoryRegion>{{kPhysBase, kGuestBase, kMemSize}});

            Sm3dlPicaShaderState sh;
            sh.Swizzles[0] = Asm::Descriptor("x");
            sh.Swizzles[1] = Asm::Descriptor("y");
            sh.Swizzles[2] = Asm::Descriptor("z");
            sh.Swizzles[3] = Asm::Descriptor("w");
            sh.SwizzleWordCount = 4U;
            sh.Program[0] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(86U), Asm::V(0), 0);
            sh.Program[1] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(87U), Asm::V(0), 1);
            sh.Program[2] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(88U), Asm::V(0), 2);
            sh.Program[3] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(89U), Asm::V(0), 3);
            sh.Program[4] = Asm::F2(Asm::END, 0, 0);
            sh.ProgramWordCount = 5U;

            auto makeSizedDraw = [&](uint32_t colorOff, uint32_t depthOff, uint32_t fbW, uint32_t fbH,
                                     bool depthOn, bool blendOn, uint32_t tex0Off) {
                Sm3dlPicaDrawPacket pkt{};
                pkt.VertexShader = sh;
                pkt.VertexShader.FloatUniforms[86] = {1.0F, 0.0F, 0.0F, 0.0F};
                pkt.VertexShader.FloatUniforms[87] = {0.0F, 1.0F, 0.0F, 0.0F};
                pkt.VertexShader.FloatUniforms[88] = {0.0F, 0.0F, 1.0F, 0.0F};
                pkt.VertexShader.FloatUniforms[89] =
                    depthOn ? std::array<float, 4>{0.0F, 0.0F, -1.0F, 0.0F}
                            : std::array<float, 4>{0.0F, 0.0F, 0.0F, 1.0F};
                pkt.Registers[0x11DU] = (kPhysBase + colorOff) / 8U;
                pkt.Registers[0x11CU] = (kPhysBase + depthOff) / 8U;
                pkt.Registers[0x11EU] = (fbW & 0x7FFU) | (((fbH - 1U) & 0x3FFU) << 12U) | (1U << 24U);
                pkt.Registers[0x117U] = 0U; // RGBA8
                auto encodeF24 = [](float v) noexcept -> uint32_t {
                    if (v == 0.0F) return 0U;
                    const uint32_t bits = std::bit_cast<uint32_t>(v);
                    const uint32_t sign = (bits >> 8U) & 0x800000U;
                    const uint32_t body = ((bits & 0x7FFFFFFFU) - 0x20000000U) >> 7U;
                    return sign | (body & 0x7FFFFFU);
                };
                pkt.Registers[0x041U] = encodeF24(static_cast<float>(fbW) * 0.5F);
                pkt.Registers[0x043U] = encodeF24(static_cast<float>(fbH) * 0.5F);
                pkt.Registers[0x2BDU] = 1U;
                pkt.Registers[0x050U] = 0x03020100U;
                pkt.Registers[0x107U] = depthOn ? 0x1F01U : 0x0F00U;
                pkt.Registers[0x100U] = blendOn ? 0x0100U : 0x0000U;
                pkt.Registers[0x101U] = blendOn ? 0x76760000U : 0U;
                if (tex0Off != UINT32_MAX) {
                    pkt.Registers[0x080U] = 0x0001U;
                    pkt.Registers[0x085U] = (kPhysBase + tex0Off) / 8U;
                    pkt.Registers[0x082U] = (128U << 16U) | 128U;
                }
                pkt.Registers[0x200U] = (kPhysBase / 16U) << 1U;
                pkt.Registers[0x201U] = 0x0000000FU;
                pkt.Registers[0x203U] = kVboOff;
                pkt.Registers[0x205U] = (16U << 16U) | (1U << 28U);
                pkt.Registers[0x228U] = 3U;
                return pkt;
            };
            auto makeUpperXfer = [&](uint32_t inOff, uint32_t outOff) {
                Sm3dlPicaDisplayTransfer xfer{};
                xfer.InputAddress = kGuestBase + inOff;
                xfer.OutputAddress = kGuestBase + outOff;
                xfer.InputSize = 240U | (400U << 16U);
                xfer.OutputSize = 240U | (400U << 16U);
                xfer.Flags = 0U;
                return xfer;
            };
            auto makeLowerXfer = [&]() {
                Sm3dlPicaDisplayTransfer xfer{};
                xfer.InputAddress = kGuestBase + kLowerOff;
                xfer.OutputAddress = kGuestBase + kLcdLowerOff;
                xfer.InputSize = 240U | (320U << 16U);
                xfer.OutputSize = 240U | (320U << 16U);
                xfer.Flags = 0U;
                return xfer;
            };
            auto makeRawCopy = [&](uint32_t inOff, uint32_t outOff, uint32_t bytes) {
                Sm3dlPicaDisplayTransfer xfer{};
                xfer.InputAddress = kGuestBase + inOff;
                xfer.OutputAddress = kGuestBase + outOff;
                xfer.TextureCopyBytes = bytes;
                xfer.InputSize = 0U;
                xfer.OutputSize = 0U;
                xfer.Flags = 0x00000008U;
                return xfer;
            };
            auto makeMemFill = [&](uint32_t off, uint32_t bytes) {
                Sm3dlPicaMemoryFillCommand cmd{};
                cmd.Fills[0].StartAddress = kGuestBase + off;
                cmd.Fills[0].EndAddress = kGuestBase + off + bytes;
                cmd.Fills[0].Value = 0U;
                cmd.Fills[0].Control = 1U;
                return cmd;
            };
            auto submitDrawViaFrontend = [&](CtrWidescreenFilter& wf, const Sm3dlPicaDrawPacket& pkt,
                                             bool* earlyDroppedOut = nullptr) -> bool {
                std::array<uint32_t, 0x300> regs{};
                pkt.Registers.CopyTo(regs);
                const bool dropped = wf.ShouldDropDrawEarly(regs);
                if (earlyDroppedOut != nullptr) {
                    *earlyDroppedOut = dropped;
                }
                if (dropped) {
                    return true;
                }
                std::string innerErr;
                return wf.SubmitDrawPacket(pkt, &innerErr);
            };

            // 3A: Stereo (2 upper + 1 lower, distinct LCD outputs) -> Mono (1 upper + 0 lower)
            // WITH GSP stereo->mono notification: ZERO dropped draws or transfers on every mono frame!
            {
                Sm3dlNativePicaSubmissionQueue q(testMem, true);
                CtrWidescreenFilter wf(q, testMem, kWide);
                wf.SetFilterSkipsRightEye(true);
                const auto drawA = makeSizedDraw(kEyeAOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);
                const auto lowerDraw = makeSizedDraw(kLowerOff, kDepthDOff, 240U, 320U, false, true, kStaticTexOff);

                // Calibrate stereo (2 frames of 2 upper + 1 lower).
                wf.ObserveTopScreenFramebufferCommit(true, 0U, kGuestBase + kLcdL0Off, kGuestBase + kLcdR0Off);
                wf.ObserveTopScreenFramebufferCommit(true, 1U, kGuestBase + kLcdL1Off, kGuestBase + kLcdR1Off);
                for (int f = 0; f < 2; ++f) {
                    const uint32_t outL = (f & 1) == 0 ? kLcdL0Off : kLcdL1Off;
                    const uint32_t outR = (f & 1) == 0 ? kLcdR0Off : kLcdR1Off;
                    Require(submitDrawViaFrontend(wf, drawA), "3A: stereo left draw");
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, outL), nullptr, &err, nullptr),
                            "3A: stereo left xfer");
                    Require(submitDrawViaFrontend(wf, drawA), "3A: stereo right draw");
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, outR), nullptr, &err, nullptr),
                            "3A: stereo right xfer");
                    Require(submitDrawViaFrontend(wf, lowerDraw), "3A: stereo lower draw");
                    Require(wf.SubmitDisplayTransfer(makeLowerXfer(), nullptr, &err, nullptr),
                            "3A: stereo lower xfer");
                    (void)q.TakePendingBatch();
                }

                // Switch GSP top screen to MONO (addressRight == addressLeft), 0 lower transfers!
                wf.ObserveTopScreenFramebufferCommit(false, 0U, kGuestBase + kLcdL0Off, kGuestBase + kLcdL0Off);
                wf.ObserveTopScreenFramebufferCommit(false, 1U, kGuestBase + kLcdL1Off, kGuestBase + kLcdL1Off);
                const uint64_t droppedBeforeMono = wf.Stats().DroppedRightEyeDraws;
                for (int f = 0; f < 4; ++f) {
                    const uint32_t outMono = (f & 1) == 0 ? kLcdL0Off : kLcdL1Off;
                    bool earlyDropped = false;
                    bool suppressed = false;
                    Require(submitDrawViaFrontend(wf, drawA, &earlyDropped) && !earlyDropped,
                            "3A: mono frame draw must never be dropped after GSP stereo->mono switch");
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, outMono), nullptr, &err, &suppressed) &&
                                !suppressed,
                            "3A: mono frame transfer must never be suppressed after GSP stereo->mono switch");
                    const auto batch = q.TakePendingBatch();
                    Require(batch.Draws.size() == 1U && batch.DisplayTransfers.size() == 1U,
                            "3A: every mono frame (0 lower transfers) must emit its draw and upper transfer");
                }
                Require(wf.Stats().DroppedRightEyeDraws == droppedBeforeMono,
                        "3A: zero draws may be dropped across GSP stereo->mono transition");
            }

            // 3B: Interleaved stereo (armed on EyeB) -> Mono reusing EyeB (0 lower transfers),
            // BOTH without GSP hint (self-healing) and with GSP hint: must disarm EyeB and present!
            for (const bool withGspMonoHint : {false, true}) {
                Sm3dlNativePicaSubmissionQueue q(testMem, true);
                q.BindGuestWriteObservation([](uint32_t, size_t) { return true; });
                CtrWidescreenFilter wf(q, testMem, kWide);
                wf.SetFilterSkipsRightEye(true);
                const auto drawA = makeSizedDraw(kEyeAOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);
                const auto drawB = makeSizedDraw(kEyeBOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);
                const auto lowerDraw = makeSizedDraw(kLowerOff, kDepthDOff, 240U, 320U, false, true, kStaticTexOff);

                for (int f = 0; f < 2; ++f) {
                    Require(submitDrawViaFrontend(wf, drawA), "3B: arm eyeA");
                    Require(submitDrawViaFrontend(wf, drawB), "3B: arm eyeB");
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, kLcdL0Off), nullptr, &err, nullptr),
                            "3B: arm eyeA xfer");
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeBOff, kLcdR0Off), nullptr, &err, nullptr),
                            "3B: arm eyeB xfer");
                    Require(submitDrawViaFrontend(wf, lowerDraw), "3B: arm lower");
                    Require(wf.SubmitDisplayTransfer(makeLowerXfer(), nullptr, &err, nullptr), "3B: arm lower xfer");
                    (void)q.TakePendingBatch();
                }
                Require(wf.InterleavedRightEyeSkipArmed() &&
                            wf.InterleavedRightEyeColorPhys() == kPhysBase + kEyeBOff,
                        "3B: interleaved stereo must arm EyeB before mono switch");

                if (withGspMonoHint) {
                    wf.ObserveTopScreenFramebufferCommit(false, 0U, kGuestBase + kLcdL0Off, kGuestBase + kLcdL0Off);
                }
                // Mono frames reuse EyeB as the sole upper buffer with 0 lower transfers.
                for (int f = 0; f < 3; ++f) {
                    bool earlyDropped = false;
                    bool suppressed = false;
                    Require(submitDrawViaFrontend(wf, drawB, &earlyDropped), "3B: mono EyeB draw");
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeBOff, kLcdL0Off), nullptr, &err, &suppressed) &&
                                !suppressed,
                            "3B: mono transfer reusing former right-eye EyeB must never be suppressed");
                    const auto batch = q.TakePendingBatch();
                    Require(batch.DisplayTransfers.size() == 1U && !wf.InterleavedRightEyeSkipArmed(),
                            "3B: mono transfer reusing EyeB must disarm interleaved skip and present");
                    if (withGspMonoHint || f > 0) {
                        Require(!earlyDropped && batch.Draws.size() == 1U,
                                "3B: mono EyeB draws must pass through once disarmed");
                    }
                }
            }

            // 3C: Self-healing WITHOUT GSP callback: stereo (distinct OutL0/OutR0 & OutL1/OutR1 + lower)
            // -> mono with 0 lower transfers (both single-buffered OutL0 and double-buffered OutL0/OutL1).
            for (const bool doubleBuffered : {false, true}) {
                Sm3dlNativePicaSubmissionQueue q(testMem, true);
                CtrWidescreenFilter wf(q, testMem, kWide);
                wf.SetFilterSkipsRightEye(true);
                const auto drawA = makeSizedDraw(kEyeAOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);
                const auto lowerDraw = makeSizedDraw(kLowerOff, kDepthDOff, 240U, 320U, false, true, kStaticTexOff);

                for (int f = 0; f < 3; ++f) {
                    const uint32_t outL = (f & 1) == 0 ? kLcdL0Off : kLcdL1Off;
                    const uint32_t outR = (f & 1) == 0 ? kLcdR0Off : kLcdR1Off;
                    Require(submitDrawViaFrontend(wf, drawA), "3C: stereo left draw");
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, outL), nullptr, &err, nullptr),
                            "3C: stereo left xfer");
                    Require(submitDrawViaFrontend(wf, drawA), "3C: stereo right draw");
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, outR), nullptr, &err, nullptr),
                            "3C: stereo right xfer");
                    Require(submitDrawViaFrontend(wf, lowerDraw), "3C: stereo lower draw");
                    Require(wf.SubmitDisplayTransfer(makeLowerXfer(), nullptr, &err, nullptr),
                            "3C: stereo lower xfer");
                    (void)q.TakePendingBatch();
                }

                // Switch to mono with 0 lower transfers and NO GSP hint.
                for (int f = 0; f < 4; ++f) {
                    const uint32_t outMono = (doubleBuffered && (f & 1) != 0) ? kLcdL1Off : kLcdL0Off;
                    bool earlyDropped = false;
                    bool suppressed = false;
                    Require(submitDrawViaFrontend(wf, drawA, &earlyDropped), "3C: mono draw");
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, outMono), nullptr, &err, &suppressed) &&
                                !suppressed,
                            "3C: self-healing mono transfer must pass without suppression");
                    const auto batch = q.TakePendingBatch();
                    Require(batch.DisplayTransfers.size() == 1U,
                            "3C: every mono transfer must reach queue");
                    if (f >= 2) {
                        Require(!earlyDropped && batch.Draws.size() == 1U,
                                "3C: after self-healing, subsequent mono frames must drop 0 draws");
                    }
                }
            }

            // 3D: Normal stereo (2 upper OutL/OutR + 1 lower, plus stereo with 0 lower) still skips right eye!
            {
                Sm3dlNativePicaSubmissionQueue q(testMem, true);
                CtrWidescreenFilter wf(q, testMem, kWide);
                wf.SetFilterSkipsRightEye(true);
                wf.ObserveTopScreenFramebufferCommit(true, 0U, kGuestBase + kLcdL0Off, kGuestBase + kLcdR0Off);
                const auto drawA = makeSizedDraw(kEyeAOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);
                const auto lowerDraw = makeSizedDraw(kLowerOff, kDepthDOff, 240U, 320U, false, true, kStaticTexOff);

                // Calibrate stereo.
                Require(submitDrawViaFrontend(wf, drawA), "3D: cal left");
                Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, kLcdL0Off), nullptr, &err, nullptr),
                        "3D: cal left xfer");
                Require(submitDrawViaFrontend(wf, drawA), "3D: cal right");
                Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, kLcdR0Off), nullptr, &err, nullptr),
                        "3D: cal right xfer");
                Require(submitDrawViaFrontend(wf, lowerDraw), "3D: cal lower");
                Require(wf.SubmitDisplayTransfer(makeLowerXfer(), nullptr, &err, nullptr), "3D: cal lower xfer");
                (void)q.TakePendingBatch();

                // Stereo frame with 0 lower transfers: right eye draw + transfer must STILL skip!
                bool leftDrop = false, rightDrop = false;
                bool leftSup = false, rightSup = false;
                Require(submitDrawViaFrontend(wf, drawA, &leftDrop) && !leftDrop, "3D: stereo left passes");
                Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, kLcdL0Off), nullptr, &err, &leftSup) &&
                            !leftSup,
                        "3D: stereo left xfer passes");
                Require(submitDrawViaFrontend(wf, drawA, &rightDrop) && rightDrop, "3D: stereo right draw skips");
                Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, kLcdR0Off), nullptr, &err, &rightSup) &&
                            rightSup,
                        "3D: stereo right xfer skips");
                const auto batch = q.TakePendingBatch();
                Require(batch.Draws.size() == 1U && batch.DisplayTransfers.size() == 1U,
                        "3D: normal stereo must keep skipping right eye cleanly");
            }

            // 4A: Shared-depth stereo unpresented second upper 3D eye + dead offscreen bloom chain
            // sharing scratch buffers (B1, B2) with Eye 1.
            {
                Sm3dlNativePicaSubmissionQueue q(testMem, true);
                q.BindGuestWriteObservation([](uint32_t, size_t) { return true; });
                CtrWidescreenFilter wf(q, testMem, kWide);
                wf.SetFilterSkipsRightEye(true);
                // Mono GSP mode (1 upper LCD transfer per frame, addressRight == addressLeft).
                wf.ObserveTopScreenFramebufferCommit(false, 0U, kGuestBase + kLcdL0Off, kGuestBase + kLcdL0Off);

                const auto eyeA3d = makeSizedDraw(kEyeAOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);
                const auto eyeABloom1 = makeSizedDraw(kBloom1Off, kDepthDOff, 128U, 256U, false, false, kCopyAOff);
                const auto eyeABloom2 = makeSizedDraw(kBloom2Off, kDepthDOff, 64U, 128U, false, false, kBloom1Off);
                const auto eyeAComp = makeSizedDraw(kEyeAOff, kDepthDOff, 240U, 400U, false, true, kBloom2Off);

                const auto eyeB3d = makeSizedDraw(kEyeBOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);
                const auto eyeBBloom1 = makeSizedDraw(kBloom1Off, kDepthDOff, 128U, 256U, false, false, kCopyBOff);
                const auto eyeBBloom2 = makeSizedDraw(kBloom2Off, kDepthDOff, 64U, 128U, false, false, kBloom1Off);
                const auto eyeBComp = makeSizedDraw(kEyeBOff, kDepthDOff, 240U, 400U, false, true, kBloom2Off);

                for (int frame = 1; frame <= 5; ++frame) {
                    const uint64_t droppedBefore = wf.Stats().DroppedRightEyeDraws;
                    bool earlyDropped = false;
                    bool suppressed = false;

                    // Shared depth clear before Eye A (must NEVER be suppressed!).
                    Require(wf.SubmitMemoryFill(makeMemFill(kDepthDOff, 240U * 400U * 4U), nullptr, &err),
                            "4A: shared depth fill");
                    // Eye A 3D + raw copy + bloom B1/B2 + composite + LCD.
                    Require(submitDrawViaFrontend(wf, eyeA3d, &earlyDropped) && !earlyDropped, "4A: Eye A 3D");
                    suppressed = false;
                    Require(wf.SubmitDisplayTransfer(makeRawCopy(kEyeAOff, kCopyAOff, 240U * 400U * 4U),
                                                     nullptr, &err, &suppressed) && !suppressed,
                            "4A: Eye A raw copy");
                    Require(submitDrawViaFrontend(wf, eyeABloom1, &earlyDropped) && !earlyDropped,
                            "4A: Eye A bloom B1 clears prior Eye-B taint");
                    Require(submitDrawViaFrontend(wf, eyeABloom2, &earlyDropped) && !earlyDropped,
                            "4A: Eye A bloom B2 clears prior Eye-B taint");
                    Require(submitDrawViaFrontend(wf, eyeAComp, &earlyDropped) && !earlyDropped,
                            "4A: Eye A composite sampling clean B2");

                    // Eye B (unpresented, sharing depthD!) 8x 3D + raw copy + dead bloom B1/B2 + composite.
                    for (int d = 0; d < 8; ++d) {
                        Require(submitDrawViaFrontend(wf, eyeB3d, &earlyDropped), "4A: Eye B 3D");
                        Require(frame <= 3 ? !earlyDropped : earlyDropped,
                                "4A: Eye B 3D draws must drop once armed on frame 4+");
                    }
                    suppressed = false;
                    Require(wf.SubmitDisplayTransfer(makeRawCopy(kEyeBOff, kCopyBOff, 240U * 400U * 4U),
                                                     nullptr, &err, &suppressed),
                            "4A: Eye B raw copy");
                    Require(frame <= 3 ? !suppressed : suppressed,
                            "4A: Eye B raw copy must suppress once armed");
                    Require(submitDrawViaFrontend(wf, eyeBBloom1, &earlyDropped), "4A: Eye B bloom B1");
                    Require(frame <= 3 ? !earlyDropped : earlyDropped,
                            "4A: Eye B dead offscreen bloom B1 must drop once armed");
                    Require(submitDrawViaFrontend(wf, eyeBBloom2, &earlyDropped), "4A: Eye B bloom B2");
                    Require(frame <= 3 ? !earlyDropped : earlyDropped,
                            "4A: Eye B dead offscreen bloom B2 must drop once armed");
                    Require(submitDrawViaFrontend(wf, eyeBComp, &earlyDropped), "4A: Eye B composite");
                    Require(frame <= 3 ? !earlyDropped : earlyDropped,
                            "4A: Eye B composite must drop once armed");

                    // Present ONLY Eye A to LCD.
                    suppressed = false;
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, kLcdL0Off), nullptr, &err, &suppressed) &&
                                !suppressed,
                            "4A: Eye A LCD transfer");

                    const auto batch = q.TakePendingBatch();
                    if (frame < 3) {
                        Require(!wf.InterleavedRightEyeSkipArmed() && !wf.InterleavedRightEyeSkipUnsafe(),
                                "4A: frames 1..2 observe without arming or false-tripping on dead bloom");
                    } else if (frame == 3) {
                        Require(wf.InterleavedRightEyeSkipArmed() && !wf.InterleavedRightEyeSkipUnsafe() &&
                                    wf.InterleavedRightEyeColorPhys() == kPhysBase + kEyeBOff &&
                                    wf.InterleavedRightEyeDepthPhys() == 0U,
                                "4A: frame 3 must arm shared-depth Eye B with depthPhys == 0");
                    } else {
                        // Armed frames 4..5: keep 4 Eye-A draws, 2 Eye-A transfers (raw copy + LCD),
                        // and the shared depth MemoryFill; drop all 11 Eye-B draws (8x 3D + B1 + B2 + comp).
                        Require(batch.MemoryFills.size() == 1U,
                                "4A: shared depth MemoryFill must remain preserved");
                        Require(batch.Draws.size() == 4U && batch.DisplayTransfers.size() == 2U,
                                "4A: armed shared-depth stereo keeps only Eye A pipeline");
                        Require(wf.Stats().DroppedRightEyeDraws == droppedBefore + 11U,
                                "4A: all 11 Eye-B draws (3D + dead bloom + composite) must be dropped");
                        Require(wf.InterleavedRightEyeSkipArmed() && !wf.InterleavedRightEyeSkipUnsafe(),
                                "4A: must stay armed cleanly across frames");
                    }
                }
            }

            // 4B: Ping-pong double-buffered mono sharing depthD (both single-output without GSP
            // and dual-output LcdL0/LcdL1 with GSP mono) -> NEVER arms!
            for (const bool dualOutputWithGspMono : {false, true}) {
                Sm3dlNativePicaSubmissionQueue q(testMem, true);
                CtrWidescreenFilter wf(q, testMem, kWide);
                wf.SetFilterSkipsRightEye(true);
                if (dualOutputWithGspMono) {
                    wf.ObserveTopScreenFramebufferCommit(false, 0U, kGuestBase + kLcdL0Off, kGuestBase + kLcdL0Off);
                    wf.ObserveTopScreenFramebufferCommit(false, 1U, kGuestBase + kLcdL1Off, kGuestBase + kLcdL1Off);
                }
                const auto drawA = makeSizedDraw(kEyeAOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);
                const auto drawB = makeSizedDraw(kEyeBOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);

                for (int frame = 0; frame < 6; ++frame) {
                    const bool useB = (frame & 1) != 0;
                    const uint32_t outOff = (dualOutputWithGspMono && useB) ? kLcdL1Off : kLcdL0Off;
                    for (int d = 0; d < 10; ++d) {
                        Require(submitDrawViaFrontend(wf, useB ? drawB : drawA), "4B: ping-pong draw");
                    }
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(useB ? kEyeBOff : kEyeAOff, outOff),
                                                     nullptr, &err, nullptr),
                            "4B: ping-pong LCD");
                    (void)q.TakePendingBatch();
                }
                Require(!wf.InterleavedRightEyeSkipArmed() && wf.Stats().DroppedRightEyeDraws == 0U,
                        "4B: ping-pong double-buffered mono sharing depth must NEVER arm");
            }

            // 4C: Sampled offscreen 3D RTT sharing depthD through intermediate blur -> NEVER arms, marks unsafe!
            {
                Sm3dlNativePicaSubmissionQueue q(testMem, true);
                CtrWidescreenFilter wf(q, testMem, kWide);
                wf.SetFilterSkipsRightEye(true);
                const auto eyeA3d = makeSizedDraw(kEyeAOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);
                const auto rtt3d = makeSizedDraw(kEyeBOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);
                const auto rttBlur = makeSizedDraw(kBloom1Off, kDepthDOff, 128U, 256U, false, false, kEyeBOff);
                const auto eyeASamplesBlur = makeSizedDraw(kEyeAOff, kDepthDOff, 240U, 400U, false, true, kBloom1Off);

                for (int frame = 0; frame < 4; ++frame) {
                    Require(submitDrawViaFrontend(wf, eyeA3d), "4C: eyeA");
                    for (int d = 0; d < 8; ++d) {
                        Require(submitDrawViaFrontend(wf, rtt3d), "4C: rtt3d");
                    }
                    Require(submitDrawViaFrontend(wf, rttBlur), "4C: rtt blur into scratch B1");
                    Require(submitDrawViaFrontend(wf, eyeASamplesBlur), "4C: eyeA samples tainted B1");
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, kLcdL0Off), nullptr, &err, nullptr),
                            "4C: eyeA LCD");
                    (void)q.TakePendingBatch();
                }
                Require(!wf.InterleavedRightEyeSkipArmed() && wf.InterleavedRightEyeSkipUnsafe() &&
                            wf.Stats().DroppedRightEyeDraws == 0U,
                        "4C: shared-depth offscreen 3D RTT transitively sampled by Eye A must NEVER arm");
            }

            // 4D: Interleaved stereo with cross-borrowed full-overwrite (blend=1, dst=ZERO)
            // bloom scratch passes (offscreen composite pattern) + distinct-depth right-eye
            // memory-fill suppression.
            {
                Sm3dlNativePicaSubmissionQueue q(testMem, true);
                q.BindGuestWriteObservation([](uint32_t, size_t) { return true; });
                CtrWidescreenFilter wf(q, testMem, kWide);
                wf.SetFilterSkipsRightEye(true);
                wf.ObserveTopScreenFramebufferCommit(true, 0U, kGuestBase + kLcdL0Off, kGuestBase + kLcdR0Off);

                constexpr uint32_t kDepthROff = 0x006A0000U;
                constexpr uint32_t kCopyRPostOff = 0x00700000U;
                constexpr uint32_t kCopyLPostOff = 0x00760000U;
                auto makeFullOverwriteBlend = [&](uint32_t colorOff, uint32_t depthOff, uint32_t tex0Off) {
                    auto pkt = makeSizedDraw(colorOff, depthOff, 240U, 400U, false, true, tex0Off);
                    // Blend enabled (0x100 bit 8), src=ONE(1), dst=ZERO(0) => DrawFullyOverwritesColor == true.
                    pkt.Registers[0x101U] = 0x01010000U;
                    return pkt;
                };

                const auto left3d = makeSizedDraw(kEyeAOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);
                const auto right3d = makeSizedDraw(kEyeBOff, kDepthROff, 240U, 400U, true, false, UINT32_MAX);
                const auto rightBloomToLeft = makeFullOverwriteBlend(kEyeAOff, kDepthDOff, kCopyBOff);
                const auto leftBloomToRight = makeFullOverwriteBlend(kEyeBOff, kDepthROff, kCopyAOff);
                const auto leftRestore = makeFullOverwriteBlend(kEyeAOff, kDepthDOff, kCopyLPostOff);
                const auto rightRestore = makeFullOverwriteBlend(kEyeBOff, kDepthROff, kCopyRPostOff);
                const auto leftHud = makeSizedDraw(kEyeAOff, kDepthDOff, 240U, 400U, false, true, kStaticTexOff);
                const auto rightHud = makeSizedDraw(kEyeBOff, kDepthROff, 240U, 400U, false, true, kStaticTexOff);
                const auto lowerDraw = makeSizedDraw(kLowerOff, kDepthDOff, 240U, 320U, false, true, kStaticTexOff);

                for (int frame = 1; frame <= 4; ++frame) {
                    const uint64_t droppedBefore = wf.Stats().DroppedRightEyeDraws;
                    // Memory fills: Eye A color+depth (must stay), Eye B color+depth (must suppress once armed).
                    Require(wf.SubmitMemoryFill(makeMemFill(kEyeAOff, 240U * 400U * 4U), nullptr, &err), "4D: fill L color");
                    Require(wf.SubmitMemoryFill(makeMemFill(kDepthDOff, 240U * 400U * 4U), nullptr, &err), "4D: fill L depth");
                    Require(wf.SubmitMemoryFill(makeMemFill(kEyeBOff, 240U * 400U * 4U), nullptr, &err), "4D: fill R color");
                    Require(wf.SubmitMemoryFill(makeMemFill(kDepthROff, 240U * 400U * 4U), nullptr, &err), "4D: fill R depth");

                    // Interleaved 3D draws into Eye A (left) and Eye B (right).
                    for (int d = 0; d < 4; ++d) {
                        bool dropL = false, dropR = false;
                        Require(submitDrawViaFrontend(wf, left3d, &dropL) && !dropL, "4D: left 3D kept");
                        Require(submitDrawViaFrontend(wf, right3d, &dropR), "4D: right 3D");
                        Require(frame <= 2 ? !dropR : dropR, "4D: right 3D dropped once armed");
                    }
                    // Save Eye A -> CopyA and Eye B -> CopyB.
                    bool supA = false, supB = false;
                    Require(wf.SubmitDisplayTransfer(makeRawCopy(kEyeAOff, kCopyAOff, 240U * 400U * 4U),
                                                     nullptr, &err, &supA) && !supA,
                            "4D: left raw copy kept");
                    Require(wf.SubmitDisplayTransfer(makeRawCopy(kEyeBOff, kCopyBOff, 240U * 400U * 4U),
                                                     nullptr, &err, &supB),
                            "4D: right raw copy");
                    Require(frame <= 2 ? !supB : supB, "4D: right raw copy suppressed once armed");

                    // Right-eye bloom temporarily borrows Eye A via full-overwrite blend=1, dst=ZERO -> copy to CopyRPost.
                    Require(submitDrawViaFrontend(wf, rightBloomToLeft), "4D: right bloom into borrowed Eye A");
                    bool supRPost = false;
                    Require(wf.SubmitDisplayTransfer(makeRawCopy(kEyeAOff, kCopyRPostOff, 240U * 400U * 4U),
                                                     nullptr, &err, &supRPost),
                            "4D: copy borrowed Eye A -> CopyRPost");
                    Require(frame <= 2 ? !supRPost : supRPost, "4D: CopyRPost suppressed once armed");

                    // Left-eye bloom temporarily borrows Eye B via full-overwrite blend=1, dst=ZERO -> copy to CopyLPost.
                    bool dropLeftBloom = false;
                    Require(submitDrawViaFrontend(wf, leftBloomToRight, &dropLeftBloom) && !dropLeftBloom,
                            "4D: left bloom into clean-overwritten Eye B must NEVER drop");
                    bool supLPost = false;
                    Require(wf.SubmitDisplayTransfer(makeRawCopy(kEyeBOff, kCopyLPostOff, 240U * 400U * 4U),
                                                     nullptr, &err, &supLPost) && !supLPost,
                            "4D: left bloom CopyLPost must NEVER suppress");

                    // Restore clean Left into Eye A, Right into Eye B, then HUD + LCD transfers.
                    Require(submitDrawViaFrontend(wf, leftRestore), "4D: left restore into Eye A");
                    Require(submitDrawViaFrontend(wf, rightRestore), "4D: right restore into Eye B");
                    Require(submitDrawViaFrontend(wf, leftHud), "4D: left HUD");
                    Require(submitDrawViaFrontend(wf, rightHud), "4D: right HUD");

                    bool supL = false, supR = false;
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, kLcdL0Off), nullptr, &err, &supL) && !supL,
                            "4D: left LCD kept");
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeBOff, kLcdR0Off), nullptr, &err, &supR),
                            "4D: right LCD");
                    Require(submitDrawViaFrontend(wf, lowerDraw), "4D: lower draw");
                    Require(wf.SubmitDisplayTransfer(makeLowerXfer(), nullptr, &err, nullptr),
                            "4D: lower LCD");

                    const auto batch = q.TakePendingBatch();
                    if (frame >= 3) {
                        Require(wf.InterleavedRightEyeSkipArmed() && !wf.InterleavedRightEyeSkipUnsafe() &&
                                    wf.InterleavedRightEyeDepthPhys() == kPhysBase + kDepthROff,
                                "4D: armed with distinct right-eye depth buffer");
                        Require(supR, "4D: right LCD transfer suppressed");
                        // Kept draws: 4 left3d + leftBloomToRight + leftRestore + leftHud + lowerDraw = 8.
                        // Dropped draws: 4 right3d + rightBloomToLeft + rightRestore + rightHud = 7.
                        Require(batch.Draws.size() == 8U, "4D: keeps all 7 Eye-A draws plus lower draw");
                        Require(wf.Stats().DroppedRightEyeDraws == droppedBefore + 7U,
                                "4D: drops all 7 Eye-B draws including borrowed-Eye-A bloom");
                        // Kept memory fills: only Eye-A color + depth (2), Eye-B color + depth suppressed!
                        Require(batch.MemoryFills.size() == 2U,
                                "4D: suppresses right-eye color and distinct depth MemoryFills");
                        // Kept transfers: CopyA + CopyLPost + left LCD + lower LCD = 4.
                        Require(batch.DisplayTransfers.size() == 4U,
                                "4D: keeps only Eye-A raw copies, left LCD, and lower LCD transfers");
                    }
                }
            }

            // 4E: Safety tripwire -- if a full-overwrite draw sampling a candidate target
            // writes to Eye A and is NOT overwritten cleanly before Eye A LCD presentation,
            // observation MUST catch it at LCD presentation and mark unsafe!
            {
                Sm3dlNativePicaSubmissionQueue q(testMem, true);
                CtrWidescreenFilter wf(q, testMem, kWide);
                wf.SetFilterSkipsRightEye(true);
                const auto eyeA3d = makeSizedDraw(kEyeAOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);
                const auto rtt3d = makeSizedDraw(kEyeBOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);
                auto fullOvwFromRtt = makeSizedDraw(kEyeAOff, kDepthDOff, 240U, 400U, false, true, kEyeBOff);
                fullOvwFromRtt.Registers[0x101U] = 0x01010000U; // src=ONE, dst=ZERO

                for (int frame = 0; frame < 4; ++frame) {
                    Require(submitDrawViaFrontend(wf, eyeA3d), "4E: eyeA");
                    for (int d = 0; d < 8; ++d) {
                        Require(submitDrawViaFrontend(wf, rtt3d), "4E: rtt3d");
                    }
                    Require(submitDrawViaFrontend(wf, fullOvwFromRtt), "4E: full overwrite Eye A from RTT");
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, kLcdL0Off), nullptr, &err, nullptr),
                            "4E: eyeA LCD");
                    (void)q.TakePendingBatch();
                }
                Require(!wf.InterleavedRightEyeSkipArmed() && wf.InterleavedRightEyeSkipUnsafe() &&
                            wf.Stats().DroppedRightEyeDraws == 0U,
                        "4E: un-cleared full-overwrite composite from RTT to Eye A must trip at LCD and mark unsafe");
            }

            // 4F: Double-buffered stereo with GSP framebuffer commits + 0-lower-transfer
            // loading transition + paired gameplay stereo must NEVER poison observed
            // left-only addresses with right-eye LCD targets or enter a 4-frame
            // right-eye-disarm / HUD-flicker loop; also verifies unpresented->paired
            // promotion and non-RT B2L/L2B copy transfers bypassing LCD classification.
            {
                Sm3dlNativePicaSubmissionQueue q(testMem, true);
                q.SetGpuRawTextureCopies(true);
                q.SetGpuRawCopyDisplayTransfers(true);
                q.BindGuestWriteObservation([](uint32_t, size_t) { return true; });
                CtrWidescreenFilter wf(q, testMem, kWide);
                wf.SetFilterSkipsRightEye(true);
                wf.ObserveTopScreenFramebufferCommit(true, 0U, kGuestBase + kLcdL0Off, kGuestBase + kLcdR0Off);
                wf.ObserveTopScreenFramebufferCommit(true, 1U, kGuestBase + kLcdL1Off, kGuestBase + kLcdR1Off);

                const auto left3d = makeSizedDraw(kEyeAOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);
                const auto right3d = makeSizedDraw(kEyeBOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);
                const auto lowerDraw = makeSizedDraw(kLowerOff, kDepthDOff, 240U, 320U, false, true, kStaticTexOff);

                // Phase 1: 4 frames of 0-lower-transfer loading where Eye B is rendered
                // unpresented (only Eye A transfers to L0/L1), arming fromUnpresented=true.
                for (int frame = 0; frame < 4; ++frame) {
                    const uint32_t outL = (frame & 1) == 0 ? kLcdL0Off : kLcdL1Off;
                    Require(submitDrawViaFrontend(wf, left3d), "4F: load left3d");
                    for (int d = 0; d < 8; ++d) {
                        Require(submitDrawViaFrontend(wf, right3d), "4F: load right3d");
                    }
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, outL), nullptr, &err, nullptr),
                            "4F: load left LCD");
                    (void)q.TakePendingBatch();
                }
                Require(wf.InterleavedRightEyeSkipArmed() && !wf.InterleavedRightEyeSkipUnsafe(),
                        "4F: unpresented second eye arms during loading");

                // Phase 2: 0-lower-transfer stereo transition (L0/R0, L1/R1) must promote
                // cleanly to paired stereo without disarming or poisoning L-only slots.
                for (int frame = 0; frame < 4; ++frame) {
                    const uint32_t outL = (frame & 1) == 0 ? kLcdL0Off : kLcdL1Off;
                    const uint32_t outR = (frame & 1) == 0 ? kLcdR0Off : kLcdR1Off;
                    Require(submitDrawViaFrontend(wf, left3d), "4F: trans left3d");
                    bool dropR = false;
                    Require(submitDrawViaFrontend(wf, right3d, &dropR) && dropR,
                            "4F: trans right3d must stay dropped without disarming");
                    bool supL = false, supR = false;
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, outL), nullptr, &err, &supL) && !supL,
                            "4F: trans left LCD kept");
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeBOff, outR), nullptr, &err, &supR) && supR,
                            "4F: trans right LCD suppressed");
                    (void)q.TakePendingBatch();
                    Require(wf.InterleavedRightEyeSkipArmed(),
                            "4F: paired stereo transition must stay 100% armed on every frame");
                }

                // Phase 3: 12 consecutive gameplay stereo frames (L0/R0, L1/R1 + lower) must
                // keep right-eye skip armed and suppress 100% of right-eye draws & transfers.
                for (int frame = 0; frame < 12; ++frame) {
                    const uint32_t outL = (frame & 1) == 0 ? kLcdL0Off : kLcdL1Off;
                    const uint32_t outR = (frame & 1) == 0 ? kLcdR0Off : kLcdR1Off;
                    Require(submitDrawViaFrontend(wf, left3d), "4F: play left3d");
                    bool dropR = false;
                    Require(submitDrawViaFrontend(wf, right3d, &dropR) && dropR,
                            "4F: play right3d dropped on 100% of frames");
                    bool supL = false, supR = false;
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, outL), nullptr, &err, &supL) && !supL,
                            "4F: play left LCD kept");
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeBOff, outR), nullptr, &err, &supR) && supR,
                            "4F: play right LCD suppressed on 100% of frames");
                    Require(submitDrawViaFrontend(wf, lowerDraw), "4F: play lower");
                    Require(wf.SubmitDisplayTransfer(makeLowerXfer(), nullptr, &err, nullptr),
                            "4F: play lower LCD");
                    const auto batch = q.TakePendingBatch();
                    Require(wf.InterleavedRightEyeSkipArmed() && batch.DisplayTransfers.size() == 2U,
                            "4F: zero 4-frame disarm loop during double-buffered stereo gameplay");
                }

                // Phase 4: 240x400 B2L + L2B GPU copy display transfers reading a raw copy
                // buffer must NOT be misclassified as upper LCD transfers or suppressed.
                constexpr uint32_t kWarpB2lOff = 0x006A0000U;
                constexpr uint32_t kWarpL2bOff = 0x00720000U;
                Require(submitDrawViaFrontend(wf, left3d), "4F: warp left3d");
                bool supRaw = false;
                Require(wf.SubmitDisplayTransfer(makeRawCopy(kEyeAOff, kCopyAOff, 240U * 400U * 4U),
                                                 nullptr, &err, &supRaw) && !supRaw,
                        "4F: warp raw copy C1 kept");
                Sm3dlPicaDisplayTransfer b2lXfer{};
                b2lXfer.InputAddress = kGuestBase + kCopyAOff;
                b2lXfer.OutputAddress = kGuestBase + kWarpB2lOff;
                b2lXfer.InputSize = (400U << 16U) | 240U;
                b2lXfer.OutputSize = (400U << 16U) | 240U;
                b2lXfer.Flags = 0x00000000U; // block-to-linear RGBA8
                bool b2lDeferred = false;
                Require(wf.SubmitDisplayTransfer(b2lXfer, &b2lDeferred, &err, nullptr) && b2lDeferred,
                        "4F: 240x400 B2L copy transfer submitted to GPU queue (not swallowed as LCD)");
                Sm3dlPicaDisplayTransfer l2bXfer{};
                l2bXfer.InputAddress = kGuestBase + kWarpB2lOff;
                l2bXfer.OutputAddress = kGuestBase + kWarpL2bOff;
                l2bXfer.InputSize = (400U << 16U) | 240U;
                l2bXfer.OutputSize = (400U << 16U) | 240U;
                l2bXfer.Flags = 0x00000002U; // linear-to-block RGBA8
                bool l2bDeferred = false;
                Require(wf.SubmitDisplayTransfer(l2bXfer, &l2bDeferred, &err, nullptr) && l2bDeferred,
                        "4F: 240x400 L2B copy transfer submitted to GPU queue (not swallowed as LCD)");
                bool supWarpL = false;
                Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, kLcdL0Off), nullptr, &err, &supWarpL) &&
                            !supWarpL,
                        "4F: real upper LCD transfer after B2L/L2B chain still submits cleanly");
                const auto warpBatch = q.TakePendingBatch();
                Require(warpBatch.DisplayTransfers.size() == 4U &&
                            !warpBatch.DisplayTransfers[1].InputCopyReferences.empty() &&
                            !warpBatch.DisplayTransfers[2].InputCopyReferences.empty(),
                        "4F: all 4 transfers (raw C1 + B2L C2 + L2B C3 + upper LCD) preserved with CopyReferences");
            }

            // Wave 13B-1 (4A & 4C):
            // (a) 2D artwork alpha-fade 16:9 lock when StretchDepthTestedOrthoDraws && !CurrentUpper3dSceneSeen;
            // (b) DisableAutoUpperEdgeAnchor prevents splitting unconfigured centered upper banners;
            // (c) LowerHudMissingGraceFrames holds lifted HUD across 1-2 frame lower-pass skips
            //     and releases cleanly once grace expires.
            {
                auto writeRectVbo = [&](uint32_t vboOff, float left, float right, float top, float bottom) {
                    const float minX = 1.0F - bottom / 120.0F;
                    const float maxX = 1.0F - top / 120.0F;
                    const float minY = 1.0F - right / 200.0F;
                    const float maxY = 1.0F - left / 200.0F;
                    const float verts[16] = {
                        minX, minY, 0.0F, 1.0F,
                        maxX, minY, 0.0F, 1.0F,
                        minX, maxY, 0.0F, 1.0F,
                        maxX, maxY, 0.0F, 1.0F,
                    };
                    Require(rawMem.WriteBytes(
                                kGuestBase + vboOff,
                                std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts), sizeof(verts))),
                            "wave13b1: write rect vbo");
                };
                constexpr uint32_t kRectArtOff = 0x00681000U;
                constexpr uint32_t kRectSmallOff = 0x00681100U;
                constexpr uint32_t kRectLeftOff = 0x00681200U;
                constexpr uint32_t kRectRightOff = 0x00681300U;
                writeRectVbo(kRectArtOff, 10.0F, 210.0F, 20.0F, 220.0F);   // 200x200 artwork panel
                writeRectVbo(kRectSmallOff, 150.0F, 210.0F, 90.0F, 150.0F); // 60x60 small UI icon
                writeRectVbo(kRectLeftOff, 10.0F, 130.0F, 10.0F, 42.0F);    // left-side banner
                writeRectVbo(kRectRightOff, 270.0F, 390.0F, 10.0F, 42.0F);  // right-side banner

                auto makeRectDraw = [&](uint32_t colorOff, uint32_t fbH, uint32_t vboOff,
                                        uint32_t texW, uint32_t texH) {
                    auto pkt = makeSizedDraw(colorOff, kDepthDOff, 240U, fbH, false, true, kStaticTexOff);
                    pkt.Registers[0x082U] = (texW << 16U) | texH;
                    pkt.Registers[0x203U] = vboOff;
                    pkt.Registers[0x228U] = 4U;
                    return pkt;
                };

                // (a) 4A: 2D artwork alpha-fade 16:9 lock (depthTest=0, 512x256 artwork panel stays stretched;
                //     small 60x60 128x128 UI icon stays centered).
                {
                    Sm3dlNativePicaSubmissionQueue q(testMem, true);
                    CtrWidescreenFilter wf(q, testMem, kWide);
                    wf.SetStretchDepthTestedOrthoDraws(true);
                    Require(wf.SubmitDrawPacket(makeRectDraw(kEyeAOff, 400U, kRectArtOff, 512U, 256U), &err), err);
                    Require(wf.SubmitDrawPacket(makeRectDraw(kEyeAOff, 400U, kRectSmallOff, 128U, 128U), &err), err);
                    const auto batch = q.TakePendingBatch();
                    Require(batch.Draws.size() == 2U &&
                                batch.Draws[0].State.Viewport.WidePlacement == 1U &&
                                batch.Draws[1].State.Viewport.WidePlacement == 2U &&
                                wf.Stats().UpperOrthoStretchedDraws == 1U &&
                                wf.Stats().UpperOrthoCenteredDraws == 1U,
                            "4A: depthless 512x256 2D artwork fade stays 16:9 stretched while small icon stays centered");
                }

                // (b) 4C: DisableAutoUpperEdgeAnchor keeps left/right banners centered instead of splitting.
                for (const bool disableAnchor : {false, true}) {
                    Sm3dlNativePicaSubmissionQueue q(testMem, true);
                    CtrWidescreenFilter wf(q, testMem, kWide);
                    wf.SetDisableAutoUpperEdgeAnchor(disableAnchor);
                    Require(wf.SubmitDrawPacket(makeRectDraw(kEyeAOff, 400U, kRectLeftOff, 128U, 128U), &err), err);
                    Require(wf.SubmitDrawPacket(makeRectDraw(kEyeAOff, 400U, kRectRightOff, 128U, 128U), &err), err);
                    const auto batch = q.TakePendingBatch();
                    Require(batch.Draws.size() == 2U, "4C-anchor: draw count");
                    if (disableAnchor) {
                        Require(wf.Stats().UpperOrthoLeftDraws == 0U &&
                                    wf.Stats().UpperOrthoRightDraws == 0U &&
                                    wf.Stats().UpperOrthoCenteredDraws == 2U &&
                                    batch.Draws[0].State.Viewport.WideCanvasShift == 0.0F &&
                                    batch.Draws[1].State.Viewport.WideCanvasShift == 0.0F,
                                "4C: DisableAutoUpperEdgeAnchor keeps left/right banners centered");
                    } else {
                        Require(wf.Stats().UpperOrthoLeftDraws == 1U &&
                                    wf.Stats().UpperOrthoRightDraws == 1U &&
                                    batch.Draws[0].State.Viewport.WideCanvasShift > 0.0F &&
                                    batch.Draws[1].State.Viewport.WideCanvasShift < 0.0F,
                                "4C: default auto upper edge anchor still anchors left/right HUD");
                    }
                }

                // (c) 4C: LowerHudMissingGraceFrames=2 suppresses 1-2 frame lower-pass skips
                //     without releasing uncomposed upper transfers, then releases cleanly after grace.
                {
                    Sm3dlNativePicaSubmissionQueue q(testMem, true);
                    CtrWidescreenFilter wf(q, testMem, kWide);
                    CtrTitleProfile::LowerHudRegion region{};
                    region.SrcLeft = 0.0F;
                    region.SrcTop = 0.0F;
                    region.SrcRight = 320.0F;
                    region.SrcBottom = 240.0F;
                    region.AnchorX = 0.0F;
                    region.AnchorY = 0.0F;
                    region.TargetX = 0.0F;
                    region.TargetY = 0.0F;
                    region.Scale = 1.0F;
                    wf.SetLowerHudRegions(&region, 1U, 0U);
                    wf.SetLowerHudComposeEnabled(true);
                    wf.SetLowerHudMissingGraceFrames(2U);

                    const auto upper3d = makeSizedDraw(kEyeAOff, kDepthDOff, 240U, 400U, true, false, UINT32_MAX);
                    // Lower pass shares the same target color buffer as upper (sets mSawLowerPassToSameTarget).
                    const auto lowerUi = makeRectDraw(kEyeAOff, 320U, kRectSmallOff, 128U, 128U);
                    auto sameTargetLowerXfer = makeLowerXfer();
                    sameTargetLowerXfer.InputAddress = kGuestBase + kEyeAOff;

                    // Warm up 2 normal upper+lower frames so composed lower HUD is active.
                    for (int f = 0; f < 2; ++f) {
                        Require(wf.SubmitDrawPacket(upper3d, &err), err);
                        Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, kLcdL0Off), nullptr, &err, nullptr), err);
                        Require(wf.SubmitDrawPacket(lowerUi, &err), err);
                        Require(wf.SubmitDisplayTransfer(sameTargetLowerXfer, nullptr, &err, nullptr), err);
                        (void)q.TakePendingBatch();
                    }
                    Require(wf.Stats().ComposedLowerHudFrames >= 1U,
                            "4C-grace: steady gameplay must compose lower HUD before skip test");

                    // Frame A: upper transfer withheld (0 transfers emitted immediately).
                    Require(wf.SubmitDrawPacket(upper3d, &err), err);
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, kLcdL0Off), nullptr, &err, nullptr), err);
                    auto bA = q.TakePendingBatch();
                    Require(bA.DisplayTransfers.empty(), "4C-grace: frame A upper transfer withheld");

                    // Frame B (1st skipped lower pass, within grace=2): frame A dropped cleanly (not released uncomposed),
                    // frame B withheld cleanly.
                    Require(wf.SubmitDrawPacket(upper3d, &err), err);
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, kLcdL0Off), nullptr, &err, nullptr), err);
                    auto bB = q.TakePendingBatch();
                    Require(bB.DisplayTransfers.empty(),
                            "4C-grace: 1st skipped lower pass held within grace (zero uncomposed flicker)");

                    // Frame C (2nd skipped lower pass, still within grace=2): frame B dropped cleanly, frame C withheld.
                    Require(wf.SubmitDrawPacket(upper3d, &err), err);
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, kLcdL0Off), nullptr, &err, nullptr), err);
                    auto bC = q.TakePendingBatch();
                    Require(bC.DisplayTransfers.empty(),
                            "4C-grace: 2nd skipped lower pass held within grace (zero uncomposed flicker)");

                    // Frame D (3rd consecutive skipped lower pass, grace exhausted): releases frame C AND submits frame D.
                    Require(wf.SubmitDrawPacket(upper3d, &err), err);
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, kLcdL0Off), nullptr, &err, nullptr), err);
                    auto bD = q.TakePendingBatch();
                    Require(bD.DisplayTransfers.size() >= 1U,
                            "4C-grace: after 2 grace skips expire, uncomposed upper transfer releases cleanly");

                    // Lower pass returns: resets skip streak and resumes composed HUD cleanly.
                    const uint64_t composedBeforeResume = wf.Stats().ComposedLowerHudFrames;
                    Require(wf.SubmitDrawPacket(lowerUi, &err), err);
                    Require(wf.SubmitDisplayTransfer(sameTargetLowerXfer, nullptr, &err, nullptr), err);
                    (void)q.TakePendingBatch();
                    Require(wf.SubmitDrawPacket(upper3d, &err), err);
                    Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEyeAOff, kLcdL0Off), nullptr, &err, nullptr), err);
                    Require(wf.SubmitDrawPacket(lowerUi, &err), err);
                    Require(wf.SubmitDisplayTransfer(sameTargetLowerXfer, nullptr, &err, nullptr), err);
                    (void)q.TakePendingBatch();
                    Require(wf.Stats().ComposedLowerHudFrames > composedBeforeResume,
                            "4C-grace: normal lower pass resets skip streak and resumes HUD composition");
                }
            }
        }
    }
    // Wave 22: Real nwfont_RectDrawerShader dead-texcoord filtering in NoteFlatRows
    // (1-quad, 4-quad, static taint, all 3 cache keys) + UpperIrisCovers DpadUp sync.
    {
        gSection = "Wave 22 nwfont_RectDrawerShader dead-texcoord NoteFlatRows + UpperIrisCovers DpadUp sync";
        Fixture fixture;
        auto& composer = *fixture.Composer;
        constexpr float kWide = 16.0F / 15.0F;
        composer.SetWidescreenFactor(kWide);
        Stream stream(composer);

        std::vector<Sm3dlPicaDrawPacket> courseLower;
        for (const uint32_t sprite : kCourseSprites) courseLower.push_back(MakeDraw(sprite, Pass::Lower));
        FeedCustomLowerFrame(stream, courseLower, 0U);
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, courseLower, 1U);
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Course, "Wave 22: expected Course scene");

        // Real nwfont_RectDrawerShader shape: OutputMask = 0x1F (o0=pos, o1=color, o2=tex0, o3=tex1, o4=tex2).
        // c6 = [alpha, uvIdx=0, rectIdx=1, mtxIdx=0]; reads c[64+uvIdx], c[65+uvIdx], c[66+uvIdx] into o2/o3/o4,
        // and animates position from c[64+rectIdx] (= c65 for 1-quad, c65..c68 for 4-quad).
        auto makeRectDrawer = [](uint32_t reg080, bool fourQuad, float sizeX, float alpha) {
            using namespace Asm;
            Sm3dlPicaDrawPacket packet = MakeDraw(fourQuad ? IrisLeft : UpperQuad, Pass::Upper);
            if (fourQuad) {
                packet.Registers[0x228] = 24U;
            }
            auto& shader = packet.VertexShader;
            shader.Swizzles[0] = Descriptor("xy", "yzyz");
            shader.Swizzles[1] = Descriptor("xyzw", "xyzw");
            shader.Swizzles[2] = Descriptor("xy", "zwxy", "xyzw");
            shader.Swizzles[3] = Descriptor("xy", "xyzw", "xyzw");
            shader.Swizzles[4] = Descriptor("zw", "xyzw");
            shader.Swizzles[5] = Descriptor("xyzw", "xxxx");
            shader.Swizzles[6] = Descriptor("xy", "zzzz");
            if (!fourQuad) {
                shader.Program[0] = F1(MOVA, 0, C(6), 0, 0);          // a0.x = c6.y (0), a0.y = c6.z (1)
                shader.Program[1] = F1(MOV, R(1), C(64), 0, 1, A0Y); // r1 = c65 (rect)
                shader.Program[2] = F1(MUL, R(2), R(1), V(0), 2);
                shader.Program[3] = F1(ADD, O(0), R(2), R(1), 3);
                shader.Program[4] = F1(MOV, O(0), C(2), 0, 4);
                shader.Program[5] = F1(MOV, O(1), C(6), 0, 5);       // o1 = c6.xxxx (alpha)
                shader.Program[6] = F1(MOV, O(2), C(64), 0, 1, A0X); // o2 = c64 (tex0)
                shader.Program[7] = F1(MOV, O(3), C(65), 0, 1, A0X); // o3 = c65 (tex1)
                shader.Program[8] = F1(MOV, O(4), C(66), 0, 1, A0X); // o4 = c66 (tex2)
                shader.Program[9] = F2(END, 0, 0);
                shader.ProgramWordCount = 10U;
            } else {
                // 4-quad: v0.z selects quad index (IrisLeft..IrisBottom -> shift base so c[base+v0.z] = c65..c68).
                shader.Program[0] = F1(MOVA, 0, V(0), 0, 6);
                shader.Program[1] = F1(MOV, R(1), C(65U - static_cast<uint32_t>(IrisLeft)), 0, 1, A0Y);
                shader.Program[2] = F1(MUL, R(2), R(1), V(0), 2);
                shader.Program[3] = F1(ADD, O(0), R(2), R(1), 3);
                shader.Program[4] = F1(MOV, O(0), C(2), 0, 4);
                shader.Program[5] = F1(MOV, O(1), C(6), 0, 5);        // o1 = c6.xxxx
                shader.Program[6] = F1(MOVA, 0, C(6), 0, 0);          // a0.x = c6.y (0)
                shader.Program[7] = F1(MOV, O(2), C(64), 0, 1, A0X);  // o2 = c64 (tex0)
                shader.Program[8] = F1(MOV, O(3), C(65), 0, 1, A0X);  // o3 = c65 (tex1)
                shader.Program[9] = F1(MOV, O(4), C(66), 0, 1, A0X);  // o4 = c66 (tex2)
                shader.Program[10] = F2(END, 0, 0);
                shader.ProgramWordCount = 11U;
            }
            shader.SwizzleWordCount = 7U;
            shader.FloatUniforms[2] = {0.0F, 0.0F, 0.0F, 1.0F};
            shader.FloatUniforms[6] = {alpha, 0.0F, 1.0F, 0.0F};
            shader.FloatUniforms[64] = {0.0F, 0.0F, 1.0F, 1.0F};
            shader.FloatUniforms[65] = {-0.2F, -0.2F, sizeX, sizeX};
            shader.FloatUniforms[66] = {0.1F, -0.2F, sizeX, sizeX};
            shader.FloatUniforms[67] = {-0.2F, 0.1F, sizeX, sizeX};
            shader.FloatUniforms[68] = {0.1F, 0.1F, sizeX, sizeX};
            packet.Registers[0x2BD] = 0x1FU;       // o0..o4
            packet.Registers[0x050] = 0x03020100U; // o0 = Position (0..3)
            packet.Registers[0x051] = 0x0B0A0908U; // o1 = Color (8..11)
            packet.Registers[0x052] = 0x1F1F0D0CU; // o2 = TexCoord0 (12, 13)
            packet.Registers[0x053] = 0x1F1F0F0EU; // o3 = TexCoord1 (14, 15)
            packet.Registers[0x054] = 0x1F1F1716U; // o4 = TexCoord2 (22, 23)
            packet.Registers[0x080] = reg080;
            packet.Registers[0x082] = (128U << 16U) | 128U;
            return packet;
        };
        auto makeStaticRectDrawer = [](uint32_t reg080) {
            using namespace Asm;
            Sm3dlPicaDrawPacket packet = MakeDraw(UpperQuad, Pass::Upper);
            auto& shader = packet.VertexShader;
            shader.Swizzles[0] = Descriptor("xyzw", "xyzw");
            shader.Swizzles[1] = Descriptor("xy", "zwxy", "xyzw");
            shader.Swizzles[2] = Descriptor("xy", "xyzw", "xyzw");
            shader.Swizzles[3] = Descriptor("zw", "xyzw");
            shader.Program[0] = F1(MUL, R(0), C(65), V(0), 1);
            shader.Program[1] = F1(ADD, O(0), C(65), R(0), 2);
            shader.Program[2] = F1(MOV, O(0), C(2), 0, 3);
            shader.Program[3] = F1(MOV, O(1), C(6), 0, 0);
            shader.Program[4] = F1(MOV, O(2), C(64), 0, 0);
            shader.Program[5] = F1(MOV, O(3), C(65), 0, 0);
            shader.Program[6] = F1(MOV, O(4), C(66), 0, 0);
            shader.Program[7] = F2(END, 0, 0);
            shader.ProgramWordCount = 8U;
            shader.SwizzleWordCount = 4U;
            shader.FloatUniforms[2] = {0.0F, 0.0F, 0.0F, 1.0F};
            shader.FloatUniforms[6] = {1.0F, 1.0F, 1.0F, 1.0F};
            shader.FloatUniforms[64] = {0.0F, 0.0F, 1.0F, 1.0F};
            shader.FloatUniforms[65] = {-0.2F, -0.2F, 0.4F, 0.4F};
            shader.FloatUniforms[66] = {0.0F, 0.0F, 1.0F, 1.0F};
            packet.Registers[0x2BD] = 0x1FU;
            packet.Registers[0x050] = 0x03020100U;
            packet.Registers[0x051] = 0x0B0A0908U;
            packet.Registers[0x052] = 0x1F1F0D0CU;
            packet.Registers[0x053] = 0x1F1F0F0EU;
            packet.Registers[0x054] = 0x1F1F1716U;
            packet.Registers[0x080] = reg080;
            packet.Registers[0x082] = (128U << 16U) | 128U;
            return packet;
        };

        constexpr uint64_t kBit64 = uint64_t{1} << 0U;
        constexpr uint64_t kBit65 = uint64_t{1} << 1U;
        constexpr uint64_t kBit66 = uint64_t{1} << 2U;
        constexpr uint64_t kBit67 = uint64_t{1} << 3U;
        constexpr uint64_t kBit68 = uint64_t{1} << 4U;

        // 1-quad MOVA: Tex0 only -> Tex0+Tex1 -> Tex0 only -> Tex0+Tex2(coord1) -> Tex0+Tex2(coord2) -> ProcTex.
        // Repeated identical program/VBO proves MeasureMemo and FlatRowsMemo do not alias across texture enable masks!
        const auto q1Tex0 = makeRectDrawer(0x1U, false, 0.8F, 0.0F);
        const auto q1Tex01 = makeRectDrawer(0x3U, false, 0.8F, 0.0F);
        const auto q1Tex02Coord1 = makeRectDrawer(0x5U | (1U << 13U), false, 0.8F, 0.0F);
        const auto q1Tex02Coord2 = makeRectDrawer(0x5U, false, 0.8F, 0.0F);
        const auto q1ProcTex = makeRectDrawer(0x1U | (1U << 10U), false, 0.8F, 0.0F);
        // 4-quad MOVA: Tex0 only -> Tex0+Tex1 -> Tex0+Tex2(coord2).
        const auto q4Tex0 = makeRectDrawer(0x1U, true, 0.8F, 0.0F);
        const auto q4Tex01 = makeRectDrawer(0x3U, true, 0.8F, 0.0F);
        const auto q4Tex02Coord2 = makeRectDrawer(0x5U, true, 0.8F, 0.0F);
        // Static-taint shader: Tex0 only -> Tex0+Tex1 -> Tex0 only (proves StaticFlatFactsEntry cache key).
        const auto stTex0 = makeStaticRectDrawer(0x1U);
        const auto stTex01 = makeStaticRectDrawer(0x3U);

        FeedCustomLowerFrame(stream, courseLower, 2U,
                             {q1Tex0, q1Tex01, q1Tex0, q1Tex02Coord1, q1Tex02Coord2, q1ProcTex,
                              q4Tex0, q4Tex01, q4Tex02Coord2, stTex0, stTex01, stTex0});
        {
            const auto batch = fixture.Queue->TakePendingBatch();
            // batch.Draws[0..1] are the upper pass prefix draws from FeedCustomLowerFrame; our draws start at [2].
            const auto& fQ1Tex0 = batch.Draws[2].State.FlatRows;
            const auto& fQ1Tex01 = batch.Draws[3].State.FlatRows;
            const auto& fQ1Tex0Again = batch.Draws[4].State.FlatRows;
            const auto& fQ1Tex02C1 = batch.Draws[5].State.FlatRows;
            const auto& fQ1Tex02C2 = batch.Draws[6].State.FlatRows;
            const auto& fQ1Proc = batch.Draws[7].State.FlatRows;
            const auto& fQ4Tex0 = batch.Draws[8].State.FlatRows;
            const auto& fQ4Tex01 = batch.Draws[9].State.FlatRows;
            const auto& fQ4Tex02C2 = batch.Draws[10].State.FlatRows;
            const auto& fStTex0 = batch.Draws[11].State.FlatRows;
            const auto& fStTex01 = batch.Draws[12].State.FlatRows;
            const auto& fStTex0Again = batch.Draws[13].State.FlatRows;

            Require(fQ1Tex0.Known && (fQ1Tex0.PositionOnly[1] & kBit65) != 0ULL &&
                        (fQ1Tex0.PositionOnly[1] & kBit64) == 0ULL,
                    "Wave 22: 1-quad nwfont_RectDrawerShader (Tex0 only) must keep c65 in PositionOnly and exclude live c64");
            Require(fQ1Tex01.Known && (fQ1Tex01.PositionOnly[1] & kBit65) == 0ULL,
                    "Wave 22: enabling Tex1 must exclude c65 from PositionOnly without cache aliasing");
            Require(fQ1Tex0Again.Known && (fQ1Tex0Again.PositionOnly[1] & kBit65) != 0ULL,
                    "Wave 22: returning to Tex0-only must restore c65 in PositionOnly without cache aliasing");
            Require(fQ1Tex02C1.Known && (fQ1Tex02C1.PositionOnly[1] & kBit65) == 0ULL,
                    "Wave 22: Tex2 with Texture2UsesCoordinate1=true must keep tex1Coord live and exclude c65");
            Require(fQ1Tex02C2.Known && (fQ1Tex02C2.PositionOnly[1] & kBit65) != 0ULL,
                    "Wave 22: Tex2 with Texture2UsesCoordinate1=false leaves tex1Coord dead so c65 stays PositionOnly");
            Require(fQ1Proc.Known && (fQ1Proc.PositionOnly[1] & kBit65) == 0ULL,
                    "Wave 22: ProcTex enabled must keep all texcoords live and exclude c65");

            const uint64_t all4 = kBit65 | kBit66 | kBit67 | kBit68;
            Require(fQ4Tex0.Known && (fQ4Tex0.PositionOnly[1] & all4) == all4,
                    "Wave 22: 4-quad nwfont_RectDrawerShader (Tex0 only) must keep c65..c68 in PositionOnly");
            Require(fQ4Tex01.Known && (fQ4Tex01.PositionOnly[1] & kBit65) == 0ULL &&
                        (fQ4Tex01.PositionOnly[1] & (kBit66 | kBit67 | kBit68)) == (kBit66 | kBit67 | kBit68),
                    "Wave 22: 4-quad with Tex1 live excludes c65 while preserving c66..c68");
            Require(fQ4Tex02C2.Known && (fQ4Tex02C2.PositionOnly[1] & kBit66) == 0ULL &&
                        (fQ4Tex02C2.PositionOnly[1] & (kBit65 | kBit67 | kBit68)) == (kBit65 | kBit67 | kBit68),
                    "Wave 22: 4-quad with Tex2(coord2) live excludes c66 while preserving c65/c67/c68");

            Require(fStTex0.Known && (fStTex0.PositionOnly[1] & kBit65) != 0ULL &&
                        fStTex01.Known && (fStTex01.PositionOnly[1] & kBit65) == 0ULL &&
                        fStTex0Again.Known && (fStTex0Again.PositionOnly[1] & kBit65) != 0ULL,
                    "Wave 22: StaticFlatFactsEntry must key on IgnoredOutputMask so static shaders never alias");

            // End-to-end alpha=0.5 interpolation check using the exact FlatRows from NoteFlatRows:
            // c65 animates SizeX/SizeY 0.8 -> 0.4, c6.x animates alpha 0.0 -> 1.0.
            auto makeVisualIrisPlan = [&](uint64_t sub, float sizeX, float alpha) {
                Sm3dlPicaVulkanDrawPlan plan;
                plan.SubmissionId = sub;
                plan.CompositionDomain = Sm3dlPicaCompositionDomain::Scene;
                plan.Composition.Layer = Sm3dlPicaCompositionLayer::Ui;
                plan.VertexShader.StateKey = 0x22990001ULL;
                plan.FragmentShader.StateKey = 0x22990002ULL;
                plan.VertexCount = 6U;
                plan.State.Framebuffer.ColorPhysicalAddress = 0x18000000U;
                plan.State.Framebuffer.Width = 240U;
                plan.State.Framebuffer.Height = 400U;
                plan.State.Viewport.HalfWidth = 120.0F;
                plan.State.Viewport.HalfHeight = 200.0F;
                plan.State.Viewport.DepthRange = 1.0F;
                plan.State.Viewport.WidePlacement = 1U;
                plan.State.Viewport.WideCanvasShift = 0.0F;
                plan.State.FlatRows = fQ1Tex0;
                Sm3dlPicaVulkanTextureBinding tex;
                tex.Slot = 0U;
                tex.State.Enabled = true;
                tex.State.Width = 128U;
                tex.State.Height = 128U;
                tex.State.PhysicalAddress = 0x18650000U;
                plan.Textures.push_back(tex);
                plan.VertexShader.Uniforms.Floats[2] = {0.0F, 0.0F, 0.0F, 1.0F};
                plan.VertexShader.Uniforms.Floats[6] = {alpha, 0.0F, 1.0F, 0.0F};
                plan.VertexShader.Uniforms.Floats[64] = {0.0F, 0.0F, 1.0F, 1.0F};
                plan.VertexShader.Uniforms.Floats[65] = {-0.2F, -0.2F, sizeX, sizeX};
                return plan;
            };
            Sm3dlPicaVisualFrame vf0, vf1;
            vf0.Sequence = 2201U;
            vf1.Sequence = 2202U;
            vf0.TopTransfer.InputPhysicalAddress = 0x18000000U;
            vf1.TopTransfer.InputPhysicalAddress = 0x18000000U;
            vf0.Draws.push_back(makeVisualIrisPlan(1U, 0.8F, 0.0F));
            vf1.Draws.push_back(makeVisualIrisPlan(2U, 0.4F, 1.0F));
            Sm3dlPicaVisualTransitionStats vStats;
            Sm3dlPicaVisualFrameViewSample vSample;
            const bool vOk = AnalyzeAndSampleSm3dlPicaVisualFrameView(vf0, vf1, 0.5F, vStats, vSample) &&
                             vSample.Draws.size() == 1U && vSample.Draws[0].VertexUniforms.has_value();
            Require(vOk &&
                        Near(vSample.Draws[0].VertexUniforms->Floats[65][2], 0.6F, 1e-3F) &&
                        Near(vSample.Draws[0].VertexUniforms->Floats[65][3], 0.6F, 1e-3F) &&
                        Near(vSample.Draws[0].VertexUniforms->Floats[6][0], 0.5F, 1e-3F),
                    "Wave 22: nwfont_RectDrawerShader NoteFlatRows facts must smoothly interpolate c65 SizeX/SizeY and c6.x alpha at 0.5");
        }

        // UpperIrisCovers + UpperIrisCoversButtonHint reserve-item DpadUp sync:
        // Pick an iris radius strictly between the DpadUp rim badge distance and the reserve-item ring center distance
        // so the rim badge sits slightly INSIDE the iris while the ring center is OUTSIDE -> DpadUp MUST be hidden!
        const auto courseHints = CtrSingleScreenButtonHints(CtrSingleScreenScene::Course, -1, false, kWide, 0xFFU, 1.0F);
        const auto reserveOpt = PlaceCtrReserveItem(CtrSingleScreenScene::Course, 1.0F);
        Require(courseHints.size() == 1U && courseHints[0].Kind == CtrButtonHintKind::DpadUp && reserveOpt.has_value(),
                "Wave 22: expected Course DpadUp hint and reserve_item placement");
        const auto ringUpper =
            CtrLowerToUpper(CtrSingleScreenViewportFor(*reserveOpt), CtrCourseReserveItemTouchPoint());
        const float ringShift = (kWide - 1.0F) * kCtrUpperScreenWidth * 0.5F * (1.0F + reserveOpt->WideSide);
        const float ringX = ringUpper.X + ringShift;
        const float ringY = ringUpper.Y;
        const float irisCenterX = 200.0F * kWide;
        const float irisCenterY = 120.0F;
        const auto irisMetric = [&](float px, float py) {
            const float dx = (px - irisCenterX) / kWide;
            const float dy = py - irisCenterY;
            return std::sqrt(dx * dx + dy * dy);
        };
        const float dBadge = irisMetric(courseHints[0].Center.X, courseHints[0].Center.Y);
        const float dRing = irisMetric(ringX, ringY);
        Require(dBadge < dRing - 1.0F,
                "Wave 22: expected DpadUp bottom-right rim badge to be closer to screen center than reserve ring center");
        const float midHoleHalf = 0.5F * (dBadge + dRing);

        FeedCustomLowerFrame(stream, courseLower, 3U, {MakeIrisDraw(midHoleHalf)});
        (void)fixture.Queue->TakePendingBatch();
        Require(!composer.UpperIrisCovers(courseHints[0].Center.X, courseHints[0].Center.Y) &&
                    composer.UpperIrisCovers(ringX, ringY) &&
                    composer.UpperIrisCoversButtonHint(courseHints[0], 1.0F),
                "Wave 22: UpperIrisCoversButtonHint must hide DpadUp when ring center is outside iris even if rim badge is slightly inside");

        // Larger iris covering neither ring nor badge: both visible.
        FeedCustomLowerFrame(stream, courseLower, 4U, {MakeIrisDraw(dRing + 20.0F)});
        (void)fixture.Queue->TakePendingBatch();
        Require(!composer.UpperIrisCovers(courseHints[0].Center.X, courseHints[0].Center.Y) &&
                    !composer.UpperIrisCovers(ringX, ringY) &&
                    !composer.UpperIrisCoversButtonHint(courseHints[0], 1.0F),
                "Wave 22: wide-open iris must not hide DpadUp or reserve ring");

        // Frame without iris clears published iris cleanly.
        FeedCustomLowerFrame(stream, courseLower, 5U, {});
        (void)fixture.Queue->TakePendingBatch();
        Require(!composer.UpperIrisCovers(ringX, ringY) &&
                    !composer.UpperIrisCoversButtonHint(courseHints[0], 1.0F),
                "Wave 22: frame without iris must clear mPublishedUpperIris");

        // Active iris cleared on Reset().
        FeedCustomLowerFrame(stream, courseLower, 6U, {MakeIrisDraw(40.0F)});
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.UpperIrisCovers(ringX, ringY), "Wave 22: small iris must cover reserve ring before Reset");
        composer.Reset();
        Require(!composer.UpperIrisCovers(ringX, ringY), "Wave 22: Reset must clear mPublishedUpperIris");
    }

    // Wave 25B: Hardened NoteUpperFade (KoopaThirdStage stencil shadow-volume & dark-TEV
    // false positives), ETC1A4 postcard sprite vs A4/A8 iris mask format gate, and
    // StartFrameAfterMissedLowerPass state rollover.
    {
        gSection = "Wave 25B NoteUpperFade hardening, iris A4/A8 format gate, and missed-lower rollover";
        Fixture fixture;
        auto& composer = *fixture.Composer;
        constexpr float kWide = 16.0F / 15.0F;
        composer.SetWidescreenFactor(kWide);
        Stream stream(composer);

        std::vector<Sm3dlPicaDrawPacket> courseLower;
        for (const uint32_t sprite : kCourseSprites) courseLower.push_back(MakeDraw(sprite, Pass::Lower));

        // Prime Course scene (2 frames so mUpperScene == Course).
        FeedCustomLowerFrame(stream, courseLower, 0U);
        (void)fixture.Queue->TakePendingBatch();
        FeedCustomLowerFrame(stream, courseLower, 1U);
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.Scene() == CtrSingleScreenScene::Course, "Wave 25B: expected Course scene");

        auto encodeF24 = [](float v) -> uint32_t {
            const uint32_t bits = std::bit_cast<uint32_t>(v);
            if ((bits & 0x7FFFFFFFU) == 0U) return 0U;
            return ((bits >> 8U) & 0x800000U) | (((bits & 0x7FFFFFFFU) - 0x20000000U) >> 7U);
        };
        Sm3dlPicaShaderState layoutColorShader;
        layoutColorShader.Swizzles[0] = Asm::Descriptor("x");
        layoutColorShader.Swizzles[1] = Asm::Descriptor("y");
        layoutColorShader.Swizzles[2] = Asm::Descriptor("z");
        layoutColorShader.Swizzles[3] = Asm::Descriptor("w");
        layoutColorShader.Swizzles[4] = Asm::Descriptor("xyzw");
        layoutColorShader.SwizzleWordCount = 5U;
        layoutColorShader.Program[0] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(4U), Asm::V(0), 0);
        layoutColorShader.Program[1] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(5U), Asm::V(0), 1);
        layoutColorShader.Program[2] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(6U), Asm::V(0), 2);
        layoutColorShader.Program[3] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(7U), Asm::V(0), 3);
        layoutColorShader.Program[4] = Asm::F1(Asm::MOV, Asm::O(1), Asm::C(3U), 0, 4);
        layoutColorShader.Program[5] = Asm::F2(Asm::END, 0, 0);
        layoutColorShader.ProgramWordCount = 6U;

        constexpr uint32_t kWave25bVboBase = 0x00072000U;
        uint32_t nextVbo = kWave25bVboBase;
        auto makeUpperFadeQuad = [&](std::array<float, 4> vtxColor, uint32_t reg100, uint32_t reg101,
                                     uint32_t reg105, uint32_t reg107, uint32_t reg103 = 0xFFFFFFFFU,
                                     bool darkTevConst = false) {
            const float quadVerts[6 * 4] = {
                -1.0F, -1.0F, -1.0F, 1.0F,  1.0F, -1.0F, -1.0F, 1.0F,  -1.0F, 1.0F, -1.0F, 1.0F,
                 1.0F, -1.0F, -1.0F, 1.0F,  1.0F,  1.0F, -1.0F, 1.0F,  -1.0F, 1.0F, -1.0F, 1.0F,
            };
            const uint32_t vboOff = nextVbo;
            nextVbo += 128U;
            Require(fixture.Memory.WriteBytes(
                        kGuestBase + vboOff,
                        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(quadVerts), sizeof(quadVerts))),
                    "Wave 25B: write fullscreen fade quad vertices");
            Sm3dlPicaDrawPacket pkt = MakeDraw(UpperQuad, Pass::Upper);
            pkt.VertexShader = layoutColorShader;
            pkt.VertexShader.FloatUniforms[3] = vtxColor;
            pkt.VertexShader.FloatUniforms[4] = {1.0F, 0.0F, 0.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[5] = {0.0F, 1.0F, 0.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[6] = {0.0F, 0.0F, 1.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[7] = {0.0F, 0.0F, -1.0F, 0.0F};
            pkt.Registers[0x2BDU] = 3U;           // o0 (pos) + o1 (color)
            pkt.Registers[0x050U] = 0x03020100U;
            pkt.Registers[0x051U] = 0x0B0A0908U;  // RGBA
            pkt.Registers[0x201U] = 0x0000000FU;  // 4 floats
            pkt.Registers[0x203U] = vboOff;
            pkt.Registers[0x205U] = (16U << 16U) | (1U << 28U);
            pkt.Registers[0x228U] = 6U;
            pkt.Registers[0x22AU] = 0U;
            pkt.Registers[0x080U] = 1U;
            pkt.Registers[0x082U] = (8U << 16U) | 8U;
            pkt.Registers[0x100U] = reg100;
            pkt.Registers[0x101U] = reg101;
            pkt.Registers[0x102U] = 3U; // LogicOp::Copy
            pkt.Registers[0x103U] = reg103;
            pkt.Registers[0x105U] = reg105;
            pkt.Registers[0x107U] = reg107;
            if (darkTevConst) {
                // Stage 0: Replace RGB/A with TEV constant (0, 0, 0, 1) despite white vertex color.
                pkt.Registers[0x0C0U] = 0x000E000EU; // src0 RGB = 14 (const), src0 A = 14 (const)
                pkt.Registers[0x0C2U] = 0x00000000U; // Replace RGB & A
                pkt.Registers[0x0C3U] = 0xFF000000U; // R=0, G=0, B=0, A=255
                for (uint16_t base : {uint16_t{0x0C8U}, uint16_t{0x0D0U}, uint16_t{0x0D8U},
                                      uint16_t{0x0F0U}, uint16_t{0x0F8U}}) {
                    pkt.Registers[base] = 0x000F000FU; // Previous passthrough
                    pkt.Registers[base + 2U] = 0U;
                }
            }
            return pkt;
        };

        const uint32_t kStdAlphaBlend = (6U << 16U) | (7U << 20U) | (6U << 24U) | (7U << 28U);
        const uint32_t kAdditiveBlend = (6U << 16U) | (1U << 20U) | (6U << 24U) | (1U << 28U);
        const uint32_t kConstAlphaBlend = (12U << 16U) | (13U << 20U) | (12U << 24U) | (13U << 28U);

        // 1) Fullscreen stencil-tested white-vertex-color shadow-volume quad MUST NOT trigger UpperFadeAlpha > 0.
        const auto stencilShadowQuad = makeUpperFadeQuad(
            {1.0F, 1.0F, 1.0F, 1.0F}, 0x0100U, kStdAlphaBlend, /*stencilEnable=*/1U, 0x0F00U);
        FeedCustomLowerFrame(stream, courseLower, 2U, {stencilShadowQuad});
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.UpperFadeAlpha() == 0.0F,
                "Wave 25B: fullscreen stencil-tested white-vertex-color shadow quad must NOT trigger UpperFadeAlpha");

        // 2) Fullscreen dark-TEV-constant quad with white vertex color MUST NOT trigger UpperFadeAlpha > 0.
        const auto darkTevQuad = makeUpperFadeQuad(
            {1.0F, 1.0F, 1.0F, 1.0F}, 0x0100U, kStdAlphaBlend, 0U, 0x0F00U, 0xFFFFFFFFU, /*darkTevConst=*/true);
        FeedCustomLowerFrame(stream, courseLower, 3U, {darkTevQuad});
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.UpperFadeAlpha() == 0.0F,
                "Wave 25B: fullscreen dark-TEV-constant quad with white vertex color must NOT trigger UpperFadeAlpha");

        // Also reject DepthWrite=1, partial ColorWriteMask != 0x0F, and additive blend quads.
        const auto depthWriteQuad = makeUpperFadeQuad(
            {1.0F, 1.0F, 1.0F, 1.0F}, 0x0100U, kStdAlphaBlend, 0U, 0x1F00U);
        const auto alphaOnlyMaskQuad = makeUpperFadeQuad(
            {1.0F, 1.0F, 1.0F, 1.0F}, 0x0100U, kStdAlphaBlend, 0U, 0x0800U);
        const auto additiveWhiteQuad = makeUpperFadeQuad(
            {1.0F, 1.0F, 1.0F, 1.0F}, 0x0100U, kAdditiveBlend, 0U, 0x0F00U);
        FeedCustomLowerFrame(stream, courseLower, 4U, {depthWriteQuad, alphaOnlyMaskQuad, additiveWhiteQuad});
        (void)fixture.Queue->TakePendingBatch();
        Require(composer.UpperFadeAlpha() == 0.0F,
                "Wave 25B: depth-write, partial color-mask, and additive white quads must NOT trigger UpperFadeAlpha");

        // 3) Real Course white fade STILL sets UpperFadeAlpha (SrcAlpha/OneMinusSrcAlpha and ConstantAlpha).
        const auto realWhiteFade = makeUpperFadeQuad(
            {1.0F, 1.0F, 1.0F, 0.65F}, 0x0100U, kStdAlphaBlend, 0U, 0x0F00U);
        FeedCustomLowerFrame(stream, courseLower, 5U, {realWhiteFade});
        (void)fixture.Queue->TakePendingBatch();
        Require(Near(composer.UpperFadeAlpha(), 0.65F, 1e-3F),
                "Wave 25B: genuine Course white fade must publish UpperFadeAlpha == 0.65");

        const auto constAlphaFade = makeUpperFadeQuad(
            {1.0F, 1.0F, 1.0F, 1.0F}, 0x0100U, kConstAlphaBlend, 0U, 0x0F00U, 0x80FFFFFFU); // constA = 128/255
        FeedCustomLowerFrame(stream, courseLower, 6U, {constAlphaFade});
        (void)fixture.Queue->TakePendingBatch();
        Require(Near(composer.UpperFadeAlpha(), 128.0F / 255.0F, 0.01F),
                "Wave 25B: ConstantAlpha white fade must scale UpperFadeAlpha by blend constant alpha");

        // 4) StartFrameAfterMissedLowerPass rolls over UpperFadeAlpha, mPrevUpperIris, and mPrevUpperPhotoFrameActive.
        //    First emit a frame with NO lower pass after an active white fade (alpha 0.502): the missed-lower
        //    rollover on the next left-eye start MUST clear UpperFadeAlpha back to 0.0 when no fade is drawn!
        stream.Fill();
        stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        stream.Interrupt();
        stream.Transfer(kColorOffset, kLeftFramebufferOffsets[0], kUpperTransferSize); // startsFrame -> rolls over
        stream.Fill();
        stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
        stream.Interrupt();
        stream.Transfer(kColorOffset, kRightFramebufferOffsets[0], kUpperTransferSize);
        // Miss the lower pass and jump straight to the next frame's left-eye upper pass:
        stream.Fill();
        stream.Draw(MakeIrisDraw(80.0F));
        stream.Interrupt();
        stream.Transfer(kColorOffset, kLeftFramebufferOffsets[1], kUpperTransferSize); // StartFrameAfterMissedLowerPass!
        Require(composer.UpperFadeAlpha() == 0.0F,
                "Wave 25B: StartFrameAfterMissedLowerPass must roll over and clear stale UpperFadeAlpha");

        // 5) 128x128 ETC1A4 (format 13) postcard sprite during closing iris stays stretched (fillsView = true,
        //    FloatUniforms[5][1] == 1.0F) even AFTER WinFrame during irisMaskPhase, while 128x128 A4 (format 11)
        //    iris center stays unstretched (fillsView = false, FloatUniforms[5][1] == 1.0F / kWide).
        {
            Fixture pcFix;
            auto& pcComposer = *pcFix.Composer;
            pcComposer.SetWidescreenFactor(kWide);
            Stream pcStream(pcComposer);
            uint32_t pcVbo = kWave25bVboBase;
            auto makePcQuad = [&](float x0, float y0, float x1, float y1, uint16_t tw, uint16_t th, uint8_t fmt) {
                const float v[6 * 4] = {
                    x0, y0, -1.0F, 1.0F,  x1, y0, -1.0F, 1.0F,  x0, y1, -1.0F, 1.0F,
                    x1, y0, -1.0F, 1.0F,  x1, y1, -1.0F, 1.0F,  x0, y1, -1.0F, 1.0F,
                };
                const uint32_t off = pcVbo;
                pcVbo += 128U;
                Require(pcFix.Memory.WriteBytes(
                            kGuestBase + off,
                            std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(v), sizeof(v))),
                        "Wave 25B: write postcard quad");
                Sm3dlPicaDrawPacket pkt = MakeDraw(UpperQuad, Pass::Upper);
                pkt.VertexShader = layoutColorShader;
                pkt.VertexShader.FloatUniforms[3] = {1.0F, 1.0F, 1.0F, 1.0F};
                pkt.VertexShader.FloatUniforms[4] = {1.0F, 0.0F, 0.0F, 0.0F};
                pkt.VertexShader.FloatUniforms[5] = {0.0F, 1.0F, 0.0F, 0.0F};
                pkt.VertexShader.FloatUniforms[6] = {0.0F, 0.0F, 1.0F, 0.0F};
                pkt.VertexShader.FloatUniforms[7] = {0.0F, 0.0F, -1.0F, 0.0F};
                pkt.Registers[0x041U] = encodeF24(120.0F);
                pkt.Registers[0x043U] = encodeF24(200.0F);
                pkt.Registers[0x2BDU] = 1U;
                pkt.Registers[0x050U] = 0x03020100U;
                pkt.Registers[0x201U] = 0x0000000FU;
                pkt.Registers[0x203U] = off;
                pkt.Registers[0x205U] = (16U << 16U) | (1U << 28U);
                pkt.Registers[0x228U] = 6U;
                pkt.Registers[0x22AU] = 0U;
                pkt.Registers[0x080U] = 1U;
                pkt.Registers[0x082U] = (static_cast<uint32_t>(tw) << 16U) | static_cast<uint32_t>(th);
                pkt.Registers[0x08EU] = fmt;
                pkt.Registers[0x107U] = 0x0F00U;
                return pkt;
            };
            auto makeHollow24 = [&](float outer, float inner) {
                std::vector<float> verts;
                verts.reserve(24U * 4U);
                auto push = [&](float ax0, float ay0, float ax1, float ay1) {
                    const float pts[6][2] = {{ax0, ay0}, {ax1, ay0}, {ax0, ay1},
                                             {ax1, ay0}, {ax1, ay1}, {ax0, ay1}};
                    for (const auto& pt : pts) {
                        verts.push_back(pt[0]); verts.push_back(pt[1]);
                        verts.push_back(-1.0F); verts.push_back(1.0F);
                    }
                };
                push(-outer, -outer, -inner, outer);
                push(inner, -outer, outer, outer);
                push(-inner, -outer, inner, -inner);
                push(-inner, inner, inner, outer);
                const uint32_t off = pcVbo;
                pcVbo += 512U;
                Require(pcFix.Memory.WriteBytes(
                            kGuestBase + off,
                            std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts.data()),
                                                     verts.size() * sizeof(float))),
                        "Wave 25B: write hollow 24v");
                Sm3dlPicaDrawPacket pkt = makePcQuad(-outer, -outer, outer, outer, 8U, 8U, 11U);
                pkt.Registers[0x203U] = off;
                pkt.Registers[0x228U] = 24U;
                return pkt;
            };
            const auto winFrame = makeHollow24(1.0F, 0.92F);
            const auto etc1a4Sprite = makePcQuad(-0.6F, -0.6F, 0.6F, 0.6F, 128U, 128U, 13U); // ETC1A4 PicEnemyL
            const auto a4IrisCenter = makePcQuad(-1.5F, -1.5F, 1.5F, 1.5F, 128U, 128U, 11U); // A4 WinWipeRingC
            // Prime mPrevUpperIris and mPrevUpperPhotoFrameActive via missed lower pass (upper-only rollover!).
            pcStream.Fill();
            pcStream.Draw(winFrame);
            pcStream.Draw(MakeIrisDraw(180.0F));
            pcStream.Interrupt();
            pcStream.Transfer(kColorOffset, kLeftFramebufferOffsets[0], kUpperTransferSize);
            pcStream.Fill();
            pcStream.Draw(MakeDraw(UpperQuad, Pass::Upper));
            pcStream.Interrupt();
            pcStream.Transfer(kColorOffset, kRightFramebufferOffsets[0], kUpperTransferSize);
            (void)pcFix.Queue->TakePendingBatch();
            // Frame 2 (no lower pass on Frame 1 -> upper-only rollover preserves mPrevUpperIris + mPrevUpperPhotoFrameActive):
            // Draw WinFrame (sets mUpperPhotoFrameSeenThisFrame=true -> irisMaskPhase=true!), then ETC1A4 128x128
            // postcard sprite AND A4 128x128 iris center.
            pcStream.Fill();
            pcStream.Draw(winFrame);
            pcStream.Draw(etc1a4Sprite);
            pcStream.Draw(a4IrisCenter);
            pcStream.Interrupt();
            pcStream.Transfer(kColorOffset, kLeftFramebufferOffsets[1], kUpperTransferSize);
            const auto b = pcFix.Queue->TakePendingBatch();
            Require(b.Draws.size() >= 3U &&
                        Near(b.Draws[0].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F) &&
                        Near(b.Draws[1].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F) &&
                        Near(b.Draws[2].Packet.VertexShader.FloatUniforms[5][1], 1.0F / kWide, 1e-4F),
                    "Wave 25B: ETC1A4 128x128 postcard sprite stays stretched during closing iris while A4 128x128 iris center stays 1:1");
        }

        // Wave 27A: Story postcard resize fixes (1A TitleLogo false-positive gate + upper-only rollover reset,
        // 1B upper-transfer double-rollover preservation across same-frame lower FinishFrame(),
        // 1C Frame-0 A4/A8 WinWipeRing::DrawContent() unstretched before DrawFrame()).
        {
            gSection = "Wave 27A story postcard TitleLogo gate, double-rollover preservation, and Frame-0 iris content";
            Fixture w27Fix;
            auto& w27Composer = *w27Fix.Composer;
            w27Composer.SetWidescreenFactor(kWide);
            CtrUpperPanelScaleConfig titleCfg{};
            titleCfg.TitleLogo = 0.77F;
            w27Composer.SetUpperPanelScaleConfig(titleCfg);
            Stream w27Stream(w27Composer);
            uint32_t w27Vbo = kWave25bVboBase;

            auto makeW27Quad = [&](float x0, float y0, float x1, float y1, uint16_t tw, uint16_t th, uint8_t fmt) {
                const float v[6 * 4] = {
                    x0, y0, -1.0F, 1.0F,  x1, y0, -1.0F, 1.0F,  x0, y1, -1.0F, 1.0F,
                    x1, y0, -1.0F, 1.0F,  x1, y1, -1.0F, 1.0F,  x0, y1, -1.0F, 1.0F,
                };
                const uint32_t off = w27Vbo;
                w27Vbo += 128U;
                Require(w27Fix.Memory.WriteBytes(
                            kGuestBase + off,
                            std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(v), sizeof(v))),
                        "Wave 27A: write quad");
                Sm3dlPicaDrawPacket pkt = MakeDraw(UpperQuad, Pass::Upper);
                pkt.VertexShader = layoutColorShader;
                pkt.VertexShader.FloatUniforms[3] = {1.0F, 1.0F, 1.0F, 1.0F};
                pkt.VertexShader.FloatUniforms[4] = {1.0F, 0.0F, 0.0F, 0.0F};
                pkt.VertexShader.FloatUniforms[5] = {0.0F, 1.0F, 0.0F, 0.0F};
                pkt.VertexShader.FloatUniforms[6] = {0.0F, 0.0F, 1.0F, 0.0F};
                pkt.VertexShader.FloatUniforms[7] = {0.0F, 0.0F, -1.0F, 0.0F};
                pkt.Registers[0x041U] = encodeF24(120.0F);
                pkt.Registers[0x043U] = encodeF24(200.0F);
                pkt.Registers[0x2BDU] = 1U;
                pkt.Registers[0x050U] = 0x03020100U;
                pkt.Registers[0x201U] = 0x0000000FU;
                pkt.Registers[0x203U] = off;
                pkt.Registers[0x205U] = (16U << 16U) | (1U << 28U);
                pkt.Registers[0x228U] = 6U;
                pkt.Registers[0x22AU] = 0U;
                pkt.Registers[0x080U] = 1U;
                pkt.Registers[0x082U] = (static_cast<uint32_t>(tw) << 16U) | static_cast<uint32_t>(th);
                pkt.Registers[0x08EU] = fmt;
                pkt.Registers[0x107U] = 0x0F00U;
                return pkt;
            };
            auto makeW27Hollow24 = [&](float outer, float inner) {
                std::vector<float> verts;
                verts.reserve(24U * 4U);
                auto push = [&](float ax0, float ay0, float ax1, float ay1) {
                    const float pts[6][2] = {{ax0, ay0}, {ax1, ay0}, {ax0, ay1},
                                             {ax1, ay0}, {ax1, ay1}, {ax0, ay1}};
                    for (const auto& pt : pts) {
                        verts.push_back(pt[0]); verts.push_back(pt[1]);
                        verts.push_back(-1.0F); verts.push_back(1.0F);
                    }
                };
                push(-outer, -outer, -inner, outer);
                push(inner, -outer, outer, outer);
                push(-inner, -outer, inner, -inner);
                push(-inner, inner, inner, outer);
                const uint32_t off = w27Vbo;
                w27Vbo += 512U;
                Require(w27Fix.Memory.WriteBytes(
                            kGuestBase + off,
                            std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts.data()),
                                                     verts.size() * sizeof(float))),
                        "Wave 27A: write hollow 24v");
                Sm3dlPicaDrawPacket pkt = makeW27Quad(-outer, -outer, outer, outer, 8U, 8U, 11U);
                pkt.Registers[0x203U] = off;
                pkt.Registers[0x228U] = 24U;
                return pkt;
            };

            // Centered 256x128 ETC1A4 (format 13) sprite matching TitleLogo PicDepth2A/5A bounds
            // (280x140 upper px -> nativeScale ~ 0.99 -> blend == 1.0 if TitleLogo gate misfires).
            const auto titleSizedPostcardSprite = makeW27Quad(-0.58F, -0.70F, 0.58F, 0.70F, 256U, 128U, 13U);
            const auto etc1a4CharSprite = makeW27Quad(-0.5F, -0.5F, 0.5F, 0.5F, 128U, 128U, 13U);
            const auto winFrame = makeW27Hollow24(1.0F, 0.92F);
            const auto a4RingC = makeW27Quad(-1.5F, -1.5F, 1.5F, 1.5F, 128U, 128U, 11U);
            const auto a4WipeMario = makeW27Quad(-1.5F, -1.5F, 1.5F, 1.5F, 128U, 256U, 11U);
            const auto a8WipeLuigi = makeW27Quad(-1.5F, -1.5F, 1.5F, 1.5F, 256U, 256U, 8U);

            // Warm up 2 composed Unknown frames (1 upper + 1 lower, 2D mode) so both left-eye
            // framebuffer addresses are registered in mLeftEyeOutputs (startsFrame == true).
            for (unsigned f = 0U; f < 2U; ++f) {
                w27Stream.Fill();
                w27Stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
                w27Stream.Interrupt();
                w27Stream.Transfer(kColorOffset, kLeftFramebufferOffsets[f & 1U], kUpperTransferSize);
                w27Stream.Fill();
                w27Stream.Draw(MakeDraw(UpperQuad, Pass::Lower));
                w27Stream.Interrupt();
                w27Stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
                (void)w27Fix.Queue->TakePendingBatch();
            }
            Require(w27Composer.Scene() == CtrSingleScreenScene::Unknown,
                    "Wave 27A: expected Unknown scene after warmup");

            // Control check: outside photoCardScene, the 256x128 Unknown splash logo DOES shrink by 0.77x.
            w27Stream.Fill();
            w27Stream.Draw(titleSizedPostcardSprite);
            w27Stream.Interrupt();
            w27Stream.Transfer(kColorOffset, kLeftFramebufferOffsets[0], kUpperTransferSize);
            w27Stream.Fill();
            w27Stream.Draw(MakeDraw(UpperQuad, Pass::Lower));
            w27Stream.Interrupt();
            w27Stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
            {
                const auto splashBatch = w27Fix.Queue->TakePendingBatch();
                Require(!splashBatch.Draws.empty() &&
                            Near(splashBatch.Draws[0].State.Viewport.HalfWidth, 120.0F * 0.77F, 0.5F) &&
                            Near(splashBatch.Draws[0].State.Viewport.HalfHeight, 200.0F * 0.77F, 0.5F),
                        "Wave 27A-1A control: genuine Unknown splash TitleLogo still scales by 0.77x");
            }

            // 1C: Frame-0 postcard dismiss wipe (mUpperIris == {} and mPrevUpperIris == {}):
            // A4/A8 128x128, 128x256, 256x256 WinWipeRing::DrawContent() quads drawn right after
            // WinFrame (before WinWipeRingLT DrawFrame() arms mUpperIris) MUST stay unstretched 1:1
            // while pre- and post-WinFrame ETC1A4 sprites stay stretched 16:9.
            w27Stream.Fill();
            w27Stream.Draw(etc1a4CharSprite);
            w27Stream.Draw(winFrame);
            w27Stream.Draw(etc1a4CharSprite);
            w27Stream.Draw(a4RingC);
            w27Stream.Draw(a4WipeMario);
            w27Stream.Draw(a8WipeLuigi);
            w27Stream.Interrupt();
            w27Stream.Transfer(kColorOffset, kLeftFramebufferOffsets[1], kUpperTransferSize);
            w27Stream.Fill();
            w27Stream.Draw(MakeDraw(UpperQuad, Pass::Lower));
            w27Stream.Interrupt();
            w27Stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
            {
                const auto f0Batch = w27Fix.Queue->TakePendingBatch();
                Require(f0Batch.Draws.size() >= 6U &&
                            Near(f0Batch.Draws[1].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F) &&
                            Near(f0Batch.Draws[2].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F) &&
                            Near(f0Batch.Draws[3].Packet.VertexShader.FloatUniforms[5][1], 1.0F / kWide, 1e-4F) &&
                            Near(f0Batch.Draws[4].Packet.VertexShader.FloatUniforms[5][1], 1.0F / kWide, 1e-4F) &&
                            Near(f0Batch.Draws[5].Packet.VertexShader.FloatUniforms[5][1], 1.0F / kWide, 1e-4F),
                        "Wave 27A-1C: Frame-0 A4/A8 iris content after WinFrame stays 1:1 before DrawFrame() while ETC1A4 stays 16:9");
            }

            // 1A + 1B: Steady upper-only story postcard frames (no lower pass -> StartFrameAfterMissedLowerPass
            // and then mUpperTransfersPerFrame == 0U upper-only rollover), followed by A-press where the lower
            // pass wakes up on the SAME frame as the upper-transfer rollover!
            // Run 5 upper-only frames so prediction resets (mUpperTransfersPerFrame == 0U) and upper-only rollover runs.
            for (unsigned f = 0U; f < 5U; ++f) {
                w27Stream.Fill();
                w27Stream.Draw(titleSizedPostcardSprite);
                w27Stream.Draw(etc1a4CharSprite);
                w27Stream.Draw(winFrame);
                w27Stream.Interrupt();
                w27Stream.Transfer(kColorOffset, kLeftFramebufferOffsets[f & 1U], kUpperTransferSize);
                const auto cardBatch = w27Fix.Queue->TakePendingBatch();
                Require(cardBatch.Draws.size() >= 3U &&
                            Near(cardBatch.Draws[0].State.Viewport.HalfWidth, 120.0F, 0.5F) &&
                            Near(cardBatch.Draws[0].State.Viewport.HalfHeight, 200.0F, 0.5F) &&
                            Near(cardBatch.Draws[0].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F) &&
                            Near(cardBatch.Draws[1].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F),
                        "Wave 27A-1A: 256x128 story postcard sprite never false-triggers 0.77x TitleLogo shrink across upper-only rollovers");
            }

            // A-press frame: upper pass draws postcard + WinFrame + A4 iris center + iris frame (radius=60),
            // left-eye upper transfer runs upper-only rollover (mPrevUpperPhotoFrameActive=true, mPrevUpperIris={r=60}),
            // and THEN on the SAME frame the lower-screen wipe wakes up and calls FinishFrame()!
            w27Stream.Fill();
            w27Stream.Draw(titleSizedPostcardSprite);
            w27Stream.Draw(etc1a4CharSprite);
            w27Stream.Draw(winFrame);
            w27Stream.Draw(a4RingC);
            w27Stream.Draw(MakeIrisDraw(60.0F));
            w27Stream.Interrupt();
            w27Stream.Transfer(kColorOffset, kLeftFramebufferOffsets[1], kUpperTransferSize);
            // Same-frame lower pass wakes up -> FinishFrame() MUST NOT wipe mPrevUpperPhotoFrameActive or mPrevUpperIris!
            w27Stream.Fill();
            w27Stream.Draw(MakeDraw(UpperQuad, Pass::Lower));
            w27Stream.Interrupt();
            w27Stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
            (void)w27Fix.Queue->TakePendingBatch();
            Require(w27Composer.UpperIrisCovers(10.0F, 10.0F),
                    "Wave 27A-1B: same-frame FinishFrame() after upper-only rollover must preserve mPrevUpperIris / mPublishedUpperIris");

            // Next frame after A press: pre-WinFrame postcard sprites MUST still see mPrevUpperPhotoFrameActive == true
            // (full 120x200 viewport, stretched 16:9 with zero 15/16 snap and zero 0.77x TitleLogo shrink),
            // and post-WinFrame A4 iris center stays unstretched 1:1.
            w27Stream.Fill();
            w27Stream.Draw(titleSizedPostcardSprite);
            w27Stream.Draw(etc1a4CharSprite);
            w27Stream.Draw(winFrame);
            w27Stream.Draw(a4RingC);
            w27Stream.Draw(MakeIrisDraw(45.0F));
            w27Stream.Interrupt();
            w27Stream.Transfer(kColorOffset, kLeftFramebufferOffsets[0], kUpperTransferSize);
            w27Stream.Fill();
            w27Stream.Draw(MakeDraw(UpperQuad, Pass::Lower));
            w27Stream.Interrupt();
            w27Stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
            {
                const auto nextBatch = w27Fix.Queue->TakePendingBatch();
                Require(nextBatch.Draws.size() >= 4U &&
                            Near(nextBatch.Draws[0].State.Viewport.HalfWidth, 120.0F, 0.5F) &&
                            Near(nextBatch.Draws[0].State.Viewport.HalfHeight, 200.0F, 0.5F) &&
                            Near(nextBatch.Draws[0].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F) &&
                            Near(nextBatch.Draws[1].Packet.VertexShader.FloatUniforms[5][1], 1.0F, 1e-4F) &&
                            Near(nextBatch.Draws[3].Packet.VertexShader.FloatUniforms[5][1], 1.0F / kWide, 1e-4F),
                        "Wave 27A-1B: frame after A-press keeps mPrevUpperPhotoFrameActive & mPrevUpperIris with zero 15/16 snap or 0.77x shrink");
            }

            // Verify normal composed frame WITHOUT WinFrame / iris cleanly clears mPrevUpperPhotoFrameActive & mPrevUpperIris.
            w27Stream.Fill();
            w27Stream.Draw(MakeDraw(UpperQuad, Pass::Upper));
            w27Stream.Interrupt();
            w27Stream.Transfer(kColorOffset, kLeftFramebufferOffsets[1], kUpperTransferSize);
            w27Stream.Fill();
            w27Stream.Draw(MakeDraw(UpperQuad, Pass::Lower));
            w27Stream.Interrupt();
            w27Stream.Transfer(kLowerTransferInputOffset, kLowerFramebufferOffset, kLowerTransferSize);
            (void)w27Fix.Queue->TakePendingBatch();
            Require(!w27Composer.UpperIrisCovers(10.0F, 10.0F),
                    "Wave 27A-1B: normal FinishFrame() without iris clears mPublishedUpperIris cleanly");
        }
    }

    // Wave 29A: CtrWidescreenFilter SsaaHalfX fullscreen 2D recentering,
    // UpperHudRegion::AnchorToMeasuredCenter, and 60 FPS uniform-matrix 2D UI
    // NoteFlatRows classification + end-to-end visual transition interpolation.
    {
        gSection = "ctr-widescreen-wave29a";
        NativeA32Memory mem;
        std::string mapErr;
        Require(mem.MapRegion({"linear", kGuestBase, kMemorySize, true, false, {}}, &mapErr), mapErr);
        Sm3dlPicaPhysicalMemoryView view(
            mem, std::vector<Sm3dlPicaPhysicalMemoryRegion>{{kPhysicalBase, kGuestBase, kMemorySize}});
        constexpr float kWide = 16.0F / 15.0F;

        auto encF24 = [](float v) -> uint32_t {
            const uint32_t bits = std::bit_cast<uint32_t>(v);
            if ((bits & 0x7FFFFFFFU) == 0U) return 0U;
            return ((bits >> 8U) & 0x800000U) | (((bits & 0x7FFFFFFFU) - 0x20000000U) >> 7U);
        };

        // Shader with o0 = DP4(c86..c89, v0) [position], o1 = ADD(v1, c10) [texcoord0],
        // o2 = MOV(c11) [vertex color].
        Sm3dlPicaShaderState uiShader;
        uiShader.Swizzles[0] = Asm::Descriptor("x");
        uiShader.Swizzles[1] = Asm::Descriptor("y");
        uiShader.Swizzles[2] = Asm::Descriptor("z");
        uiShader.Swizzles[3] = Asm::Descriptor("w");
        uiShader.Swizzles[4] = Asm::Descriptor("xyzw");
        uiShader.SwizzleWordCount = 5U;
        uiShader.Program[0] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(86U), Asm::V(0), 0);
        uiShader.Program[1] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(87U), Asm::V(0), 1);
        uiShader.Program[2] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(88U), Asm::V(0), 2);
        uiShader.Program[3] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(89U), Asm::V(0), 3);
        uiShader.Program[4] = Asm::F1(Asm::ADD, Asm::O(1), Asm::C(10U), Asm::V(1), 4);
        uiShader.Program[5] = Asm::F1(Asm::MOV, Asm::O(2), Asm::C(11U), 0U, 4);
        uiShader.Program[6] = Asm::F2(Asm::END, 0, 0);
        uiShader.ProgramWordCount = 7U;

        auto makeQuadPkt = [&](uint32_t vtxOff, float x0, float y0, float x1, float y1,
                               uint32_t fbW, uint32_t fbH, float vpHalfW, float vpHalfH,
                               bool perspective, bool depthTested, bool textured) {
            const float verts[24] = {
                x0, y0, 0.0F, 1.0F,   0.0F, 0.0F, 0.0F, 1.0F,
                x1, y0, 0.0F, 1.0F,   1.0F, 0.0F, 0.0F, 1.0F,
                x1, y1, 0.0F, 1.0F,   1.0F, 1.0F, 0.0F, 1.0F,
            };
            Require(mem.WriteBytes(
                        kGuestBase + vtxOff,
                        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(verts), sizeof(verts))),
                    "write wave29a verts");
            Sm3dlPicaDrawPacket pkt;
            pkt.VertexShader = uiShader;
            pkt.VertexShader.FloatUniforms[86] = {1.0F, 0.0F, 0.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[87] = {0.0F, 1.0F, 0.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[88] = {0.0F, 0.0F, 1.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[89] = perspective ? std::array<float, 4>{0.0F, 0.0F, -1.0F, 0.0F}
                                                             : std::array<float, 4>{0.0F, 0.0F, 0.0F, 1.0F};
            pkt.VertexShader.FloatUniforms[10] = {0.0F, 0.0F, 0.0F, 0.0F};
            pkt.VertexShader.FloatUniforms[11] = {1.0F, 1.0F, 1.0F, 1.0F};
            pkt.Registers[0x11CU] = (kPhysicalBase + kDepthOffset) / 8U;
            pkt.Registers[0x11DU] = (kPhysicalBase + kColorOffset) / 8U;
            pkt.Registers[0x11EU] = (fbW & 0x7FFU) | (((fbH - 1U) & 0x3FFU) << 12U) | (1U << 24U);
            pkt.Registers[0x041U] = encF24(vpHalfW);
            pkt.Registers[0x043U] = encF24(vpHalfH);
            pkt.Registers[0x068U] = 0U;
            pkt.Registers[0x2BDU] = 0x7U; // o0, o1, o2 enabled
            pkt.Registers[0x050U] = 0x03020100U; // o0 = position.xyzw
            pkt.Registers[0x051U] = 0x1F1F0D0CU; // o1 = texcoord0.uv
            pkt.Registers[0x052U] = 0x0B0A0908U; // o2 = color.rgba
            pkt.Registers[0x080U] = textured ? 1U : 0U;
            pkt.Registers[0x082U] = (64U << 16U) | 64U;
            pkt.Registers[0x085U] = (kPhysicalBase + 0x18000U) / 8U;
            pkt.Registers[0x107U] = depthTested ? 0x1F01U : 0x0F00U;
            pkt.Registers[0x200U] = (kPhysicalBase / 16U) << 1U;
            pkt.Registers[0x201U] = 0x000000FFU; // attr0=float4, attr1=float4
            pkt.Registers[0x202U] = (1U << 28U); // 2 attributes
            pkt.Registers[0x203U] = vtxOff;
            pkt.Registers[0x204U] = 0x00000010U; // comp0=attr0, comp1=attr1
            pkt.Registers[0x205U] = (32U << 16U) | (2U << 28U); // stride 32, 2 components
            pkt.Registers[0x228U] = 3U;
            pkt.Registers[0x2B9U] = 1U; // max input attr = 1
            pkt.Registers[0x2BAU] = 0U;
            pkt.Registers[0x2BBU] = 0x00000010U; // attr0->v0, attr1->v1
            return pkt;
        };

        // 1. SsaaHalfX (2x-SSAA upper 480x400 / 512x400, vpHalfW=240) fullscreen
        //    2D quad recentering scales expected half-width, tolerance, and shiftX by xScale=2.
        {
            Sm3dlNativePicaSubmissionQueue q(view, true);
            CtrWidescreenFilter wf(q, view, kWide);
            wf.SetUpperTargetWidth(480U);
            // Physical PICA X shifted by -0.5 px => logicalShiftX = +0.25 => shiftX = +0.5.
            // Physical PICA Y shifted by -0.125 px => shiftY = +0.125.
            const float dxNdc2x = -0.5F / 240.0F;
            const float dyNdc = -0.125F / 200.0F;
            auto ssaa480 = makeQuadPkt(kVertexOffset,
                                       -1.0F + dxNdc2x, -1.0F + dyNdc,
                                       1.0F + dxNdc2x, 1.0F + dyNdc,
                                       480U, 400U, 240.0F, 200.0F, false, false, false);
            auto ssaa512 = makeQuadPkt(kVertexOffset + 0x100U,
                                       -1.0F + dxNdc2x, -1.0F + dyNdc,
                                       1.0F + dxNdc2x, 1.0F + dyNdc,
                                       512U, 400U, 240.0F, 200.0F, false, false, false);
            auto ssaaCentered = makeQuadPkt(kVertexOffset + 0x200U,
                                            -1.0F, -1.0F, 1.0F, 1.0F,
                                            480U, 400U, 240.0F, 200.0F, false, false, false);
            const float dxNdc1x = -0.25F / 120.0F;
            auto native1x = makeQuadPkt(kVertexOffset + 0x300U,
                                        -1.0F + dxNdc1x, -1.0F + dyNdc,
                                        1.0F + dxNdc1x, 1.0F + dyNdc,
                                        240U, 400U, 120.0F, 200.0F, false, false, false);
            Require(wf.SubmitDrawPacket(ssaa480), "ssaa480 submit");
            Require(wf.SubmitDrawPacket(ssaa512), "ssaa512 submit");
            Require(wf.SubmitDrawPacket(ssaaCentered), "ssaaCentered submit");
            Require(wf.SubmitDrawPacket(native1x), "native1x submit");
            const auto batch = q.TakePendingBatch();
            Require(batch.Draws.size() == 4U, "wave29a ssaa batch size");
            Require(Near(batch.Draws[0].State.Viewport.SubpixelShiftX, 0.5F, 1e-3F) &&
                        Near(batch.Draws[0].State.Viewport.SubpixelShiftY, 0.125F, 1e-3F),
                    "Wave 29A-1: 480x400 2x-SSAA fullscreen quad must recenter with shiftX = logicalShiftX * 2");
            Require(Near(batch.Draws[1].State.Viewport.SubpixelShiftX, 0.5F, 1e-3F) &&
                        Near(batch.Draws[1].State.Viewport.SubpixelShiftY, 0.125F, 1e-3F),
                    "Wave 29A-1: 512x400 2x-SSAA fullscreen quad must recenter with shiftX = logicalShiftX * 2");
            Require(Near(batch.Draws[2].State.Viewport.SubpixelShiftX, 0.0F, 1e-4F) &&
                        Near(batch.Draws[2].State.Viewport.SubpixelShiftY, 0.0F, 1e-4F),
                    "Wave 29A-1: exact centered 2x-SSAA fullscreen quad needs no shift");
            Require(Near(batch.Draws[3].State.Viewport.SubpixelShiftX, 0.25F, 1e-3F) &&
                        Near(batch.Draws[3].State.Viewport.SubpixelShiftY, 0.125F, 1e-3F),
                    "Wave 29A-1: 1x 240x400 fullscreen quad recentering remains unchanged");
        }

        // 2. UpperHudRegion::AnchorToMeasuredCenter: short vs long off-center banners
        //    both relocate identically centered on TargetX (ortho AND perspective).
        {
            Sm3dlNativePicaSubmissionQueue q(view, true);
            CtrWidescreenFilter wf(q, view, kWide);
            CtrTitleProfile::UpperHudRegion banner{};
            banner.SrcLeft = 20.0F;
            banner.SrcTop = 10.0F;
            banner.SrcRight = 380.0F;
            banner.SrcBottom = 60.0F;
            banner.MaxDrawWidth = 360.0F;
            banner.MaxDrawHeight = 50.0F;
            banner.AnchorX = 399.0F; // Deliberately wrong fixed anchor; must be ignored.
            banner.AnchorY = 30.0F;
            banner.TargetX = 200.0F;
            banner.TargetY = 24.0F;
            banner.Scale = 0.80F;
            banner.WideSide = 0.0F;
            banner.AnchorToMeasuredCenter = true;
            wf.SetUpperHudRegions(&banner, 1U);

            auto makeUpperBanner = [&](uint32_t vtxOff, float left, float top, float right, float bottom,
                                       bool perspective) {
                const float minX = 1.0F - bottom / 120.0F;
                const float maxX = 1.0F - top / 120.0F;
                const float minY = 1.0F - right / 200.0F;
                const float maxY = 1.0F - left / 200.0F;
                auto pkt = makeQuadPkt(vtxOff, minX, minY, maxX, maxY,
                                       240U, 400U, 120.0F, 200.0F, perspective, false, true);
                if (perspective) {
                    pkt.VertexShader.FloatUniforms[89] = {0.0F, 0.0F, -0.001F, 1.0F};
                }
                return pkt;
            };
            // Short banner [150..210] (width 60, center 180) vs long banner [80..360] (width 280, center 220).
            Require(wf.SubmitDrawPacket(makeUpperBanner(kVertexOffset, 150.0F, 16.0F, 210.0F, 44.0F, false)),
                    "short ortho banner");
            Require(wf.SubmitDrawPacket(makeUpperBanner(kVertexOffset + 0x100U, 80.0F, 16.0F, 360.0F, 44.0F, false)),
                    "long ortho banner");
            Require(wf.SubmitDrawPacket(makeUpperBanner(kVertexOffset + 0x200U, 150.0F, 16.0F, 210.0F, 44.0F, true)),
                    "short persp banner");
            Require(wf.SubmitDrawPacket(makeUpperBanner(kVertexOffset + 0x300U, 80.0F, 16.0F, 360.0F, 44.0F, true)),
                    "long persp banner");

            const auto batch = q.TakePendingBatch();
            Require(batch.Draws.size() == 4U && wf.Stats().RelocatedUpperHudDraws == 4U,
                    "Wave 29A-4: all 4 banners relocated");
            auto relocatedCenterX = [&](const Sm3dlPicaDrawSubmission& draw, float left, float right,
                                        bool persp) -> float {
                const float minY = 1.0F - right / 200.0F;
                const float maxY = 1.0F - left / 200.0F;
                const float ndcY0 = persp ? (minY / kWide) : minY;
                const float ndcY1 = persp ? (maxY / kWide) : maxY;
                const auto& vp = draw.State.Viewport;
                const float py0 = static_cast<float>(vp.CornerY) + (ndcY0 + 1.0F) * vp.HalfHeight;
                const float py1 = static_cast<float>(vp.CornerY) + (ndcY1 + 1.0F) * vp.HalfHeight;
                const float dstLeft = 400.0F - py1;
                const float dstRight = 400.0F - py0;
                return 0.5F * (dstLeft + dstRight);
            };
            const float shortOrthoCenter = relocatedCenterX(batch.Draws[0], 150.0F, 210.0F, false);
            const float longOrthoCenter = relocatedCenterX(batch.Draws[1], 80.0F, 360.0F, false);
            const float shortPerspCenter = relocatedCenterX(batch.Draws[2], 150.0F, 210.0F, true);
            const float longPerspCenter = relocatedCenterX(batch.Draws[3], 80.0F, 360.0F, true);
            Require(Near(shortOrthoCenter, 200.0F, 0.75F) && Near(longOrthoCenter, 200.0F, 0.75F),
                    "Wave 29A-4: short and long ortho banners must both center identically on TargetX=200");
            Require(Near(shortPerspCenter, 200.0F, 0.75F) && Near(longPerspCenter, 200.0F, 0.75F),
                    "Wave 29A-4: short and long perspective banners must both center identically on TargetX=200");
            Require(batch.Draws[0].State.Viewport.CornerY != batch.Draws[1].State.Viewport.CornerY,
                    "Wave 29A-4: different measured centers must produce distinct viewport offsets");
        }

        // 2b. SetUpperHudRegionOffsetY shifts UpperHudRegions[0..15] vertically
        //     in 3DS upper-screen pixels (scaled cleanly by ClampCtrHudScale(hudScale)),
        //     leaving zero-initialized offsets unchanged and sanitizing non-finite inputs to 0.
        {
            Sm3dlNativePicaSubmissionQueue q(view, true);
            CtrWidescreenFilter wf(q, view, kWide);
            std::array<CtrTitleProfile::UpperHudRegion, CtrTitleProfile::kMaxUpperHudRegions> regs{};
            regs[0].SrcLeft = 2.0F;
            regs[0].SrcTop = 3.0F;
            regs[0].SrcRight = 106.0F;
            regs[0].SrcBottom = 33.0F;
            regs[0].MaxDrawWidth = 104.0F;
            regs[0].MaxDrawHeight = 30.0F;
            regs[0].AnchorX = 3.0F;
            regs[0].AnchorY = 6.0F;
            regs[0].TargetX = 10.0F;
            regs[0].TargetY = 61.0F;
            regs[0].Scale = 0.64F;
            regs[0].WideSide = -1.0F;

            regs[1].SrcLeft = 320.0F;
            regs[1].SrcTop = 2.0F;
            regs[1].SrcRight = 400.0F;
            regs[1].SrcBottom = 36.0F;
            regs[1].MaxDrawWidth = 80.0F;
            regs[1].MaxDrawHeight = 34.0F;
            regs[1].AnchorX = 396.0F;
            regs[1].AnchorY = 7.0F;
            regs[1].TargetX = 390.0F;
            regs[1].TargetY = 20.0F;
            regs[1].Scale = 0.69F;
            regs[1].WideSide = 1.0F;

            // Fill slots 2..13 with non-overlapping valid dummy regions so slot 14 sits at index 14.
            for (size_t i = 2U; i < 14U; ++i) {
                regs[i].SrcLeft = 200.0F + static_cast<float>(i);
                regs[i].SrcTop = 200.0F;
                regs[i].SrcRight = 202.0F + static_cast<float>(i);
                regs[i].SrcBottom = 202.0F;
                regs[i].MaxDrawWidth = 2.0F;
                regs[i].MaxDrawHeight = 2.0F;
                regs[i].AnchorX = regs[i].SrcLeft;
                regs[i].AnchorY = regs[i].SrcTop;
                regs[i].TargetX = regs[i].SrcLeft;
                regs[i].TargetY = regs[i].SrcTop;
                regs[i].Scale = 1.0F;
                regs[i].WideSide = 0.0F;
            }
            regs[14].SrcLeft = 2.0F;
            regs[14].SrcTop = 40.0F;
            regs[14].SrcRight = 106.0F;
            regs[14].SrcBottom = 56.0F;
            regs[14].MaxDrawWidth = 104.0F;
            regs[14].MaxDrawHeight = 16.0F;
            regs[14].AnchorX = 3.0F;
            regs[14].AnchorY = 42.0F;
            regs[14].TargetX = 10.0F;
            regs[14].TargetY = 61.0F;
            regs[14].Scale = 0.64F;
            regs[14].WideSide = -1.0F;
            wf.SetUpperHudRegions(regs.data(), 15U);

            auto makeUpperBox = [&](uint32_t vtxOff, float left, float top, float right, float bottom) {
                const float minX = 1.0F - bottom / 120.0F;
                const float maxX = 1.0F - top / 120.0F;
                const float minY = 1.0F - right / 200.0F;
                const float maxY = 1.0F - left / 200.0F;
                return makeQuadPkt(vtxOff, minX, minY, maxX, maxY,
                                   240U, 400U, 120.0F, 200.0F, false, false, true);
            };
            auto expectedVp = [&](const CtrTitleProfile::UpperHudRegion& reg, float offsetY, float hudScale) {
                const auto t = ScaleCtrHudCornerTarget(reg.TargetX, reg.TargetY + offsetY, reg.WideSide, hudScale);
                CtrUpperScreenPlacement p{};
                p.Moves = true;
                p.Scale = reg.Scale * ClampCtrHudScale(hudScale);
                p.AnchorX = reg.AnchorX;
                p.AnchorY = reg.AnchorY;
                p.TargetX = t.X;
                p.TargetY = t.Y;
                p.WideSide = reg.WideSide;
                return CtrUpperScreenViewportFor(p, 1.0F);
            };

            // Default zero offsets at 1.0x and 1.25x.
            for (const float scale : {1.0F, 1.25F}) {
                wf.SetHudScale(scale);
                std::array<float, 16> offsets{};
                wf.SetUpperHudRegionOffsetY(offsets);
                Require(wf.SubmitDrawPacket(makeUpperBox(kVertexOffset, 4.0F, 6.0F, 92.0F, 28.0F)),
                        "upper offset base r0");
                Require(wf.SubmitDrawPacket(makeUpperBox(kVertexOffset + 0x100U, 330.0F, 7.0F, 396.0F, 30.0F)),
                        "upper offset base r1");
                Require(wf.SubmitDrawPacket(makeUpperBox(kVertexOffset + 0x200U, 4.0F, 42.0F, 92.0F, 52.0F)),
                        "upper offset base r14");
                const auto baseBatch = q.TakePendingBatch();
                Require(baseBatch.Draws.size() == 3U, "upper offset base draw count");
                const auto expBase0 = expectedVp(regs[0], 0.0F, scale);
                const auto expBase1 = expectedVp(regs[1], 0.0F, scale);
                const auto expBase14 = expectedVp(regs[14], 0.0F, scale);
                Require(baseBatch.Draws[0].State.Viewport.CornerX == expBase0.CornerX &&
                            baseBatch.Draws[1].State.Viewport.CornerX == expBase1.CornerX &&
                            baseBatch.Draws[2].State.Viewport.CornerX == expBase14.CornerX,
                        "default zero UpperHudRegionOffsetY must preserve baseline placement");

                // Shift UpperHudRegions[0] and [14] together by -18 px (scaled by ClampCtrHudScale(scale));
                // UpperHudRegions[1] stays untouched.
                constexpr float kShift0 = -18.0F;
                offsets = {};
                offsets[0] = kShift0;
                offsets[14] = kShift0;
                wf.SetUpperHudRegionOffsetY(offsets);
                Require(wf.SubmitDrawPacket(makeUpperBox(kVertexOffset, 4.0F, 6.0F, 92.0F, 28.0F)),
                        "upper offset shifted r0");
                Require(wf.SubmitDrawPacket(makeUpperBox(kVertexOffset + 0x100U, 330.0F, 7.0F, 396.0F, 30.0F)),
                        "upper offset unshifted r1");
                Require(wf.SubmitDrawPacket(makeUpperBox(kVertexOffset + 0x200U, 4.0F, 42.0F, 92.0F, 52.0F)),
                        "upper offset shifted r14");
                const auto shiftedBatch = q.TakePendingBatch();
                Require(shiftedBatch.Draws.size() == 3U, "upper offset shifted draw count");
                const auto expShift0 = expectedVp(regs[0], kShift0, scale);
                const auto expShift14 = expectedVp(regs[14], kShift0, scale);
                Require(shiftedBatch.Draws[0].State.Viewport.CornerX == expShift0.CornerX &&
                            shiftedBatch.Draws[1].State.Viewport.CornerX == expBase1.CornerX &&
                            shiftedBatch.Draws[2].State.Viewport.CornerX == expShift14.CornerX,
                        "UpperHudRegionOffsetY[0] & [14] must shift cleanly in lockstep without moving region 1");
                const float actualDeltaY = static_cast<float>(baseBatch.Draws[0].State.Viewport.CornerX -
                                                              shiftedBatch.Draws[0].State.Viewport.CornerX);
                Require(Near(actualDeltaY, kShift0 * scale, 1.0F),
                        "UpperHudRegionOffsetY[0] vertical shift must scale linearly with ClampCtrHudScale(hudScale)");

                // Compacting UpperHudRegions[0] & [14] all the way to top safe margin (61 - 54.5 = 6.5) pins at 6.5.
                offsets = {};
                offsets[0] = -54.5F;
                offsets[1] = 15.0F;
                offsets[14] = -54.5F;
                wf.SetUpperHudRegionOffsetY(offsets);
                Require(wf.SubmitDrawPacket(makeUpperBox(kVertexOffset, 4.0F, 6.0F, 92.0F, 28.0F)),
                        "upper offset top-compact r0");
                Require(wf.SubmitDrawPacket(makeUpperBox(kVertexOffset + 0x100U, 330.0F, 7.0F, 396.0F, 30.0F)),
                        "upper offset shifted r1");
                Require(wf.SubmitDrawPacket(makeUpperBox(kVertexOffset + 0x200U, 4.0F, 42.0F, 92.0F, 52.0F)),
                        "upper offset top-compact r14");
                const auto bothBatch = q.TakePendingBatch();
                Require(bothBatch.Draws.size() == 3U, "upper offset both draw count");
                const auto expCompact0 = expectedVp(regs[0], -54.5F, scale);
                const auto expShift1 = expectedVp(regs[1], 15.0F, scale);
                const auto expCompact14 = expectedVp(regs[14], -54.5F, scale);
                Require(bothBatch.Draws[0].State.Viewport.CornerX == expCompact0.CornerX &&
                            bothBatch.Draws[1].State.Viewport.CornerX == expShift1.CornerX &&
                            bothBatch.Draws[2].State.Viewport.CornerX == expCompact14.CornerX,
                        "UpperHudRegionOffsetY must compact regions 0 & 14 to top margin and independently shift region 1");
            }
            // Non-finite values sanitize safely to 0.0F across all 16 slots.
            std::array<float, 16> badOffsets{};
            badOffsets[0] = std::numeric_limits<float>::quiet_NaN();
            badOffsets[1] = std::numeric_limits<float>::infinity();
            badOffsets[14] = -std::numeric_limits<float>::infinity();
            wf.SetUpperHudRegionOffsetY(badOffsets);
            const auto sanitized = wf.UpperHudRegionOffsetY();
            Require(sanitized[0] == 0.0F && sanitized[1] == 0.0F && sanitized[14] == 0.0F,
                    "SetUpperHudRegionOffsetY must sanitize NaN/Inf to 0.0F");
        }

        // 3. CtrWidescreenFilter NoteFlatRows: uniform-matrix 2D translations, scales,
        //    and color fades interpolate smoothly at 60 Hz on BOTH upper and lower screens,
        //    while discrete UV rows never smudge and 3D perspective meshes stay untagged.
        {
            struct ScopedNonNw4c {
                ScopedNonNw4c() noexcept { SetSm3dlPicaVisualNw4cViewMatrixUniforms(false); }
                ~ScopedNonNw4c() noexcept { SetSm3dlPicaVisualNw4cViewMatrixUniforms(true); }
            } nonNw4cScope;

            Sm3dlNativePicaSubmissionQueue q(view, true);
            CtrWidescreenFilter wf(q, view, kWide);
            wf.SetFlatRowsEnabled(true);

            // Build a dynamic MOVA 2D shader (Stage 2 memo path):
            //   mova a0.x, c20.x; mov o0, c32[a0.x]; end
            Sm3dlPicaShaderState movaShader;
            movaShader.Swizzles[0] = Asm::Descriptor("x");
            movaShader.Swizzles[1] = Asm::Descriptor("xyzw");
            movaShader.SwizzleWordCount = 2U;
            movaShader.Program[0] = Asm::F1(Asm::MOVA, 0U, Asm::C(20U), 0U, 0);
            movaShader.Program[1] = Asm::F1(Asm::MOV, Asm::O(0), Asm::C(32U), 0U, 1, 1U); // idx=1 -> a0.x
            movaShader.Program[2] = Asm::F2(Asm::END, 0, 0);
            movaShader.ProgramWordCount = 3U;

            auto submitFrame = [&](float posTx, float posScale, float colorAlpha, float uvOffset) {
                // Draw 0: Upper 3D depth-tested perspective mesh (must NOT get FlatRows).
                auto world3d = makeQuadPkt(kVertexOffset, -0.4F, -0.4F, 0.4F, 0.4F,
                                           240U, 400U, 120.0F, 200.0F, true, true, true);
                Require(wf.SubmitDrawPacket(world3d), "w29a 3d submit");

                // Draw 1: Upper 2D ortho UI panel translating & scaling via c86/c87 + fading via c11 (static UV).
                auto upperUi = makeQuadPkt(kVertexOffset + 0x100U, -0.25F, -0.25F, 0.25F, 0.25F,
                                           240U, 400U, 120.0F, 200.0F, false, false, true);
                upperUi.VertexShader.FloatUniforms[86] = {posScale, 0.0F, 0.0F, 0.0F};
                upperUi.VertexShader.FloatUniforms[87] = {0.0F, posScale, 0.0F, posTx};
                upperUi.VertexShader.FloatUniforms[10] = {0.25F, 0.0F, 0.0F, 0.0F};
                upperUi.VertexShader.FloatUniforms[11] = {1.0F, 1.0F, 1.0F, colorAlpha};
                Require(wf.SubmitDrawPacket(upperUi), "w29a upper ui submit");

                // Draw 2: Upper 2D ortho sprite with discrete UV jump on c10 (must NOT smear c10).
                auto upperUvJump = makeQuadPkt(kVertexOffset + 0x200U, -0.6F, 0.4F, -0.3F, 0.8F,
                                               240U, 400U, 120.0F, 200.0F, false, false, true);
                upperUvJump.VertexShader.FloatUniforms[10] = {uvOffset, 0.0F, 0.0F, 0.0F};
                Require(wf.SubmitDrawPacket(upperUvJump), "w29a upper uv jump submit");

                // Draw 3: Lower-screen 2D ortho minimap/menu quad translating via c87.
                auto lowerUi = makeQuadPkt(kVertexOffset + 0x300U, -0.3F, -0.3F, 0.3F, 0.3F,
                                           240U, 320U, 120.0F, 160.0F, false, false, true);
                lowerUi.Registers[0x11DU] = (kPhysicalBase + kColorOffset + 0x80000U) / 8U;
                lowerUi.VertexShader.FloatUniforms[87] = {0.0F, 1.0F, 0.0F, posTx};
                Require(wf.SubmitDrawPacket(lowerUi), "w29a lower ui submit");

                // Draw 4: Lower-screen dynamic MOVA 2D sprite (exercises Stage 2 dynamic memo).
                auto lowerMova = makeQuadPkt(kVertexOffset + 0x400U, -0.2F, -0.2F, 0.2F, 0.2F,
                                             240U, 320U, 120.0F, 160.0F, false, false, false);
                lowerMova.Registers[0x11DU] = (kPhysicalBase + kColorOffset + 0x80000U) / 8U;
                lowerMova.Registers[0x2BDU] = 0x1U; // o0 only
                lowerMova.VertexShader = movaShader;
                lowerMova.VertexShader.FloatUniforms[20] = {2.0F, 0.0F, 0.0F, 0.0F};
                lowerMova.VertexShader.FloatUniforms[34] = {0.0F, posTx, 0.0F, 1.0F};
                Require(wf.SubmitDrawPacket(lowerMova), "w29a lower mova submit");

                return q.TakePendingBatch();
            };

            const auto batch0 = submitFrame(0.0F, 1.0F, 0.20F, 0.00F);
            const auto batch1 = submitFrame(0.20F, 1.20F, 0.80F, 0.50F);
            Require(batch0.Draws.size() == 5U && batch1.Draws.size() == 5U, "wave29a flat frame draw count");

            // 3D depth-tested perspective mesh stays untagged; all 2D upper + lower draws are tagged.
            Require(!batch0.Draws[0].State.FlatRows.Known && !batch1.Draws[0].State.FlatRows.Known,
                    "Wave 29A-3: 3D depth-tested perspective mesh must NOT receive FlatRows");
            for (size_t i = 1U; i < 5U; ++i) {
                Require(batch0.Draws[i].State.FlatRows.Known && batch1.Draws[i].State.FlatRows.Known,
                        "Wave 29A-3: all upper and lower 2D draws must receive FlatRows");
            }
            // Verify exact row classification on uiShader:
            // c86..c89 -> PositionOnly; c11 -> ColorOnly; c10 -> Read only (UV, neither PositionOnly nor ColorOnly).
            const auto& fUpper = batch1.Draws[1].State.FlatRows;
            constexpr uint64_t kProjBitsHi =
                (uint64_t{1} << (86U - 64U)) | (uint64_t{1} << (87U - 64U)) |
                (uint64_t{1} << (88U - 64U)) | (uint64_t{1} << (89U - 64U));
            Require((fUpper.PositionOnly[1] & kProjBitsHi) == kProjBitsHi &&
                        (fUpper.PositionOnly[0] & ((uint64_t{1} << 10U) | (uint64_t{1} << 11U))) == 0U &&
                        (fUpper.ColorOnly[0] & (uint64_t{1} << 11U)) != 0U &&
                        (fUpper.ColorOnly[0] & (uint64_t{1} << 10U)) == 0U &&
                        (fUpper.Read[0] & (uint64_t{1} << 10U)) != 0U,
                    "Wave 29A-3: PositionOnly/ColorOnly/UV row separation must be exact");
            // Verify dynamic MOVA shader tagged c20 as Discrete and c34 as PositionOnly, and hit memo on frame 1!
            const auto& fMova = batch1.Draws[4].State.FlatRows;
            Require((fMova.Discrete[0] & (uint64_t{1} << 20U)) != 0U &&
                        (fMova.PositionOnly[0] & (uint64_t{1} << 34U)) != 0U &&
                        wf.FlatRowsMemoHits() >= 6U && wf.FlatRowsMemoMisses() == 1U,
                    "Wave 29A-3: dynamic MOVA draw must classify c20 discrete, c34 PositionOnly, and hit memo on frame 1");

            // End-to-end 60 FPS visual-frame interpolation check at alpha = 0.5F!
            Sm3dlPicaVulkanShaderSourceCache sourceCache;
            auto buildVisualFrame = [&](const Sm3dlPicaSubmissionBatch& batch, uint64_t frameIndex) {
                Sm3dlPicaVisualFrame vf;
                vf.Sequence = frameIndex;
                for (size_t i = 0U; i < batch.Draws.size(); ++i) {
                    Sm3dlPicaVulkanDrawPlan plan;
                    std::string planErr;
                    Require(BuildSm3dlPicaVulkanDrawPlan(batch.Draws[i], plan, &planErr, &sourceCache),
                            planErr);
                    vf.Draws.push_back(std::move(plan));
                }
                return vf;
            };
            const Sm3dlPicaVisualFrame vf0 = buildVisualFrame(batch0, 1U);
            const Sm3dlPicaVisualFrame vf1 = buildVisualFrame(batch1, 2U);
            Sm3dlPicaPreparedVisualTransition transition;
            Sm3dlPicaVisualTransitionOptions opts{};
            opts.ExactStep = true;
            opts.CarryUnmatched = true;
            transition.SetOptions(opts);
            Require(transition.Prepare(vf0, vf1), "Wave 29A-3: transition prepare");
            const float midAlpha = (Sm3dlPicaVisualLeadMode() == 1) ? 0.0F : 0.5F;
            Sm3dlPicaVisualFrameViewSample mid{};
            Require(transition.Sample(vf0, vf1, midAlpha, mid) && mid.Draws.size() == 5U &&
                        mid.InterpolatedDraws >= 2U,
                    "Wave 29A-3: transition sample at midpoint must interpolate 2D draws");

            auto viewFloats = [](const Sm3dlPicaVisualDrawView& dv)
                -> const std::array<std::array<float, 4>, 96>& {
                return dv.VertexUniforms.has_value()
                           ? dv.VertexUniforms->Floats
                           : dv.BasePlan->VertexShader.Uniforms.Floats;
            };
            // Draw 1 (upper 2D UI): scale (1.0 -> 1.2 => 1.1), translation (0.0 -> 0.2 => 0.1), color alpha (0.2 -> 0.8 => 0.5).
            const auto& midUpper = viewFloats(mid.Draws[1]);
            Require(Near(midUpper[86][0], 1.10F, 1e-3F) &&
                        Near(midUpper[87][1], 1.10F, 1e-3F) &&
                        Near(midUpper[87][3], 0.10F, 1e-3F) &&
                        Near(midUpper[11][3], 0.50F, 1e-3F),
                    "Wave 29A-3: upper uniform-matrix 2D translation, scale, and color fade must interpolate at 60 Hz");

            // Draw 2 (upper UV jump): c10 must NOT half-blend to 0.25!
            const auto& midUv = viewFloats(mid.Draws[2]);
            Require(std::fabs(midUv[10][0] - 0.25F) > 0.1F,
                    "Wave 29A-3: discrete UV uniform row c10 must NOT smear/interpolate halfway");

            // Draw 3 (lower 2D minimap/menu): translation (0.0 -> 0.2 => 0.1).
            const auto& midLower = viewFloats(mid.Draws[3]);
            Require(Near(midLower[87][3], 0.10F, 1e-3F),
                    "Wave 29A-3: lower-screen uniform-matrix 2D translation must interpolate at 60 Hz");
        }

        // Wave 32B: NdcBoundsMemoCache negative "not constant W" caching:
        //  - requireConstantW=true miss on perspective varying-W draw caches NonConstantW=true
        //  - repeated requireConstantW=true call gets instant cache HIT (evalCount == 0)
        //  - subsequent requireConstantW=false call skips negative entry and computes full NDC bounds!
        // Verified for both small draws (<= 64 vertices, content + version layers) and
        // large draws (> 64 vertices, version-only layer).
        {
            using namespace CtrWidescreenMeasureDetail;
            auto runNonConstWCase = [&](uint32_t vertexCount, const char* label) {
                const uint32_t vtxOffset = 0x10000U + vertexCount * 0x100U;
                const uint32_t vtxGuest = kGuestBase + vtxOffset;
                const uint32_t vtxPhys = kPhysicalBase + vtxOffset;

                // Simple vertex shader: o0 = v0 * c0
                // where v0.w varies across vertices (perspective W = 1.0 .. 2.5).
                Sm3dlPicaShaderState perspShader;
                perspShader.Swizzles[0] = Asm::Descriptor("xyzw");
                perspShader.SwizzleWordCount = 1U;
                perspShader.Program[0] = Asm::F1(Asm::MUL, Asm::O(0), Asm::C(0), Asm::V(0), 0);
                perspShader.Program[1] = Asm::F2(Asm::END, 0U, 0U);
                perspShader.ProgramWordCount = 2U;

                std::array<std::array<float, 4>, 96> floats{};
                floats[0] = {1.0F, 1.0F, 1.0F, 1.0F};
                std::array<std::array<uint8_t, 4>, 4> ints{};
                std::array<bool, 16> bools{};
                ShaderProgramView shaderView{};
                shaderView.Program = std::span<const uint32_t>(
                    perspShader.Program.data(), perspShader.ProgramWordCount);
                shaderView.Swizzles = std::span<const uint32_t>(
                    perspShader.Swizzles.data(), perspShader.SwizzleWordCount);
                shaderView.ProgramIdentity = 0x51A001ULL + vertexCount;
                shaderView.SwizzleIdentity = 0x51A002ULL + vertexCount;
                shaderView.FloatUniforms = &floats;
                shaderView.IntegerUniforms = &ints;
                shaderView.BooleanUniforms = &bools;

                // Write vertexCount float4 vertices into guest RAM with varying W.
                std::vector<float> verts(static_cast<size_t>(vertexCount) * 4U, 0.0F);
                for (uint32_t i = 0U; i < vertexCount; ++i) {
                    const float t = static_cast<float>(i) / static_cast<float>(vertexCount - 1U);
                    verts[i * 4U + 0U] = -0.5F + 1.0F * t;
                    verts[i * 4U + 1U] = -0.4F + 0.8F * t;
                    verts[i * 4U + 2U] = 0.5F;
                    verts[i * 4U + 3U] = 1.0F + 1.5F * t; // varies 1.0 -> 2.5 (non-constant W)
                }
                Require(mem.WriteBytes(vtxGuest,
                                       std::span<const uint8_t>(
                                           reinterpret_cast<const uint8_t*>(verts.data()),
                                           verts.size() * sizeof(float))),
                        "Wave 32B: write varying-W vertices");

                std::array<uint32_t, 0x300> regs{};
                // Populate loader 0 PICA register word 2 (1 component, stride 16B) so
                // Layer 1 version certification activates for both small and large draws.
                regs[0x205U] = (1U << 28U) | (16U << 16U);
                Sm3dlPicaDecodedDrawState st{};
                st.VertexInput.PhysicalBaseAddress = vtxPhys;
                st.VertexInput.VertexCount = vertexCount;
                st.VertexInput.Indexed = false;
                st.VertexInput.AttributeCount = 1U;
                st.VertexInput.Attributes[0].Format = Sm3dlPicaVertexFormat::Float;
                st.VertexInput.Attributes[0].ComponentCount = 4U;
                st.VertexInput.Loaders[0].PhysicalAddress = vtxPhys;
                st.VertexInput.Loaders[0].ByteStride = 16U;
                st.VertexInput.Loaders[0].ComponentCount = 1U;
                st.VertexInput.Loaders[0].Components[0] = 0U;
                st.ShaderInterface.InputRegisterByAttribute[0] = 0U;
                st.ShaderInterface.VertexMainOffset = 0U;
                PositionRegInfo posInfo{};
                posInfo.Register = 0U;
                posInfo.Component = {0U, 1U, 2U, 3U};
                posInfo.Found = true;
                std::array<std::array<float, 4>, 16> defAttrs{};

                NdcBoundsMemoCache cache;
                cache.BeginBatch();
                uint32_t evals1 = 0U;
                const auto r1 = cache.Measure(regs, st, view, shaderView, defAttrs, posInfo,
                                              /*currentFrame=*/1U, &evals1, /*requireConstantW=*/true);
                Require(!r1.Valid && !r1.ConstantW && r1.NonConstantW,
                        std::string("Wave 32B ") + label + ": first requireConstantW call must return NonConstantW");
                const uint64_t hitsAfter1 = cache.Stats().Hits;
                const uint64_t missesAfter1 = cache.Stats().Misses;

                // Second requireConstantW=true call must hit cached negative entry with 0 evals!
                uint32_t evals2 = 0U;
                const auto r2 = cache.Measure(regs, st, view, shaderView, defAttrs, posInfo,
                                              /*currentFrame=*/2U, &evals2, /*requireConstantW=*/true);
                Require(!r2.Valid && !r2.ConstantW && r2.NonConstantW &&
                            evals2 == 0U && cache.Stats().Hits == hitsAfter1 + 1U &&
                            cache.Stats().Misses == missesAfter1,
                        std::string("Wave 32B ") + label + ": second requireConstantW call must hit cached NonConstantW");

                // Third call with requireConstantW=false must ignore the negative entry
                // and compute exact valid NDC bounds!
                uint32_t evals3 = 0U;
                const auto r3 = cache.Measure(regs, st, view, shaderView, defAttrs, posInfo,
                                              /*currentFrame=*/3U, &evals3, /*requireConstantW=*/false);
                Require(r3.Valid && !r3.ConstantW && !r3.NonConstantW &&
                            Near(r3.MinX, -0.5F, 1e-3F) && Near(r3.MaxX, 0.2F, 1e-3F) &&
                            Near(r3.MinY, -0.4F, 1e-3F) && Near(r3.MaxY, 0.16F, 1e-3F),
                        std::string("Wave 32B ") + label + ": requireConstantW=false must skip negative entry and return exact NDC bounds");
            };
            runNonConstWCase(12U, "small");
            runNonConstWCase(96U, "large");
        }
    }
    std::cout << "ctr_single_screen_tests: ok\n";
    return 0;
}
