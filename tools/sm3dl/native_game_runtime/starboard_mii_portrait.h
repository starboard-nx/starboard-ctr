#pragma once

// Clean-room Mii portrait decoder and dual-target renderer (analytical-AA
// RGBA8 buffer for in-game 64x64 portrait replacement + vector Canvas adapter
// for the Switch-style Mii picker UI).
//
// No Nintendo assets or console dumps are used. All colours, facial feature
// layouts, and rendering primitives are clean-room implementations driven by
// the Mii's own Switch `MiiCharInfo` or 3DS `CFLStoreData` attributes.

#include "starboard_mii_bridge.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace StarboardCtr {

struct MiiRgb {
    uint8_t R = 0U;
    uint8_t G = 0U;
    uint8_t B = 0U;
};

struct MiiPortraitSpec {
    MiiRgb Skin{246, 208, 178};
    MiiRgb Hair{54, 38, 28};
    MiiRgb Eye{34, 34, 34};
    MiiRgb Eyebrow{54, 38, 28};
    MiiRgb Mouth{196, 86, 72};
    MiiRgb FacialHair{54, 38, 28};
    MiiRgb Glasses{36, 36, 40};
    MiiRgb Shirt{214, 48, 42};

    uint8_t Gender = 0U;
    uint8_t FaceShape = 0U;
    uint8_t Wrinkles = 0U;
    uint8_t Makeup = 0U;

    uint8_t HairStyle = 33U;
    uint8_t HairFlip = 0U;

    uint8_t EyeStyle = 2U;
    uint8_t EyeSize = 4U;
    uint8_t EyeAspect = 3U;
    uint8_t EyeAngle = 4U;
    uint8_t EyePosX = 2U;
    uint8_t EyePosY = 12U;

    uint8_t EyebrowStyle = 6U;
    uint8_t EyebrowSize = 4U;
    uint8_t EyebrowAspect = 3U;
    uint8_t EyebrowAngle = 6U;
    uint8_t EyebrowPosX = 2U;
    uint8_t EyebrowPosY = 10U; // Unified 3DS range [3..18]

    uint8_t NoseStyle = 1U;
    uint8_t NoseSize = 4U;
    uint8_t NosePosY = 9U;

    uint8_t MouthStyle = 23U;
    uint8_t MouthSize = 4U;
    uint8_t MouthAspect = 3U;
    uint8_t MouthPosY = 13U;

    uint8_t BeardStyle = 0U;
    uint8_t MustacheStyle = 0U;
    uint8_t MustacheSize = 4U;
    uint8_t MustachePosY = 10U;

    uint8_t GlassesStyle = 0U;
    uint8_t GlassesSize = 4U;
    uint8_t GlassesPosY = 10U;

    uint8_t HasMole = 0U;
    uint8_t MoleSize = 4U;
    uint8_t MolePosX = 2U;
    uint8_t MolePosY = 20U;
};

namespace MiiPortraitDetail {

inline constexpr float kPi = 3.14159265358979323846F;

// 12 Nintendo Mii favourite shirt colours.
inline constexpr std::array<MiiRgb, 12> kShirtPalette{{
    {214, 46, 36},   // 0 Red
    {242, 118, 28},  // 1 Orange
    {244, 206, 36},  // 2 Yellow
    {124, 198, 42},  // 3 Lime Green
    {24, 134, 62},   // 4 Dark Green
    {28, 102, 214},  // 5 Royal Blue
    {74, 174, 238},  // 6 Sky Blue
    {242, 116, 168}, // 7 Pink
    {132, 62, 196},  // 8 Purple
    {112, 74, 46},   // 9 Brown
    {236, 238, 244}, // 10 White
    {42, 46, 54},    // 11 Black
}};

// 10 Switch FacelineColor skin tones.
inline constexpr std::array<MiiRgb, 10> kSwitchSkinPalette{{
    {255, 224, 198}, // 0 Pale warm
    {248, 204, 168}, // 1 Light peach
    {234, 176, 132}, // 2 Medium warm
    {210, 144, 96},  // 3 Tan
    {166, 102, 62},  // 4 Medium brown
    {114, 66, 40},   // 5 Deep brown
    {255, 234, 214}, // 6 Ivory
    {250, 214, 186}, // 7 Fair pink
    {188, 126, 86},  // 8 Warm bronze
    {90, 52, 34},    // 9 Espresso
}};

// 6 3DS Ver3 skin tones.
inline constexpr std::array<MiiRgb, 6> kVer3SkinPalette{{
    {255, 224, 198}, // 0 Light
    {244, 196, 158}, // 1 Warm peach
    {224, 166, 120}, // 2 Olive / medium
    {198, 134, 88},  // 3 Tan
    {152, 92, 54},   // 4 Brown
    {104, 60, 36},   // 5 Deep brown
}};

// 3DS Ver3 hair / eyebrow / facial hair palette (8 entries).
inline constexpr std::array<MiiRgb, 8> kVer3HairPalette{{
    {34, 34, 38},    // 0 Black
    {84, 52, 34},    // 1 Dark brown
    {138, 62, 38},   // 2 Auburn / reddish brown
    {168, 96, 48},   // 3 Light brown
    {132, 134, 142}, // 4 Grey
    {104, 84, 46},   // 5 Olive / ash brown
    {196, 146, 62},  // 6 Warm blonde
    {232, 202, 114}, // 7 Light blonde
}};

// 3DS Ver3 eye palette (6 entries).
inline constexpr std::array<MiiRgb, 6> kVer3EyePalette{{
    {36, 36, 40},    // 0 Black
    {108, 112, 120}, // 1 Grey
    {116, 72, 42},   // 2 Brown
    {122, 102, 48},  // 3 Hazel
    {52, 118, 206},  // 4 Blue
    {58, 148, 86},   // 5 Green
}};

// 3DS Ver3 mouth/lip palette (5 entries).
inline constexpr std::array<MiiRgb, 5> kVer3MouthPalette{{
    {204, 102, 82},  // 0 Natural coral
    {214, 54, 62},   // 1 Red
    {232, 118, 146}, // 2 Pink
    {196, 126, 98},  // 3 Warm peach
    {168, 102, 86},  // 4 Muted rose
}};

// 3DS Ver3 glasses palette (6 entries).
inline constexpr std::array<MiiRgb, 6> kVer3GlassPalette{{
    {38, 40, 46},    // 0 Black
    {112, 72, 44},   // 1 Brown
    {198, 46, 44},   // 2 Red
    {44, 96, 198},   // 3 Blue
    {228, 174, 42},  // 4 Gold / yellow
    {218, 222, 228}, // 5 Silver / white
}};

// Switch 100-colour CommonColor RGB lookup (faithful to Switch Mii Studio swatches).
[[nodiscard]] inline MiiRgb SwitchCommonColor(uint8_t idx) noexcept {
    static constexpr std::array<MiiRgb, 100> kTable{{
        {32, 32, 36},    {64, 40, 26},    {102, 48, 28},   {142, 74, 38},   {116, 116, 124}, // 0..4
        {92, 76, 44},    {168, 116, 48},  {218, 184, 98},  {26, 26, 30},    {72, 74, 82},    // 5..9
        {132, 134, 142}, {194, 196, 204}, {238, 240, 244}, {180, 32, 36},   {226, 42, 48},   // 10..14
        {246, 92, 96},   {250, 150, 152}, {132, 22, 46},   {196, 32, 72},   {204, 102, 82},  // 15..19
        {214, 52, 62},   {236, 118, 148}, {196, 126, 98},  {168, 102, 86},  {148, 36, 22},   // 20..24
        {204, 62, 26},   {242, 108, 34},  {248, 156, 76},  {252, 200, 134}, {112, 62, 26},   // 25..29
        {162, 92, 36},   {212, 136, 52},  {242, 178, 86},  {250, 214, 142}, {148, 114, 24},  // 30..34
        {204, 162, 30},  {242, 206, 42},  {248, 228, 98},  {252, 242, 156}, {56, 92, 28},    // 35..39
        {86, 142, 36},   {126, 192, 46},  {168, 222, 96},  {208, 240, 156}, {22, 88, 46},    // 40..44
        {32, 134, 66},   {52, 184, 92},   {106, 214, 136}, {166, 236, 184}, {20, 96, 98},    // 45..49
        {28, 148, 150},  {48, 196, 198},  {108, 224, 224}, {170, 240, 240}, {24, 78, 138},   // 50..54
        {34, 116, 196},  {56, 160, 236},  {114, 198, 246}, {174, 226, 250}, {32, 52, 142},   // 55..59
        {48, 78, 198},   {78, 112, 236},  {132, 158, 246}, {186, 202, 250}, {72, 42, 138},   // 60..64
        {104, 62, 192},  {142, 96, 228},  {182, 146, 240}, {216, 194, 248}, {116, 36, 126},  // 65..69
        {164, 52, 178},  {206, 86, 218},  {230, 142, 236}, {242, 194, 246}, {148, 32, 92},   // 70..74
        {204, 48, 128},  {238, 86, 164},  {246, 142, 196}, {250, 194, 224}, {82, 58, 42},    // 75..79
        {118, 86, 62},   {156, 118, 88},  {194, 156, 124}, {226, 196, 168}, {58, 42, 34},    // 80..84
        {92, 66, 52},    {128, 94, 74},   {168, 130, 106}, {206, 172, 148}, {76, 50, 36},    // 85..89
        {118, 76, 52},   {162, 108, 72},  {204, 150, 108}, {234, 194, 156}, {46, 54, 68},    // 90..94
        {72, 86, 108},   {106, 124, 152}, {148, 166, 194}, {194, 206, 226}, {248, 248, 252}, // 95..99
    }};
    return idx < kTable.size() ? kTable[idx] : kTable[0];
}

[[nodiscard]] inline MiiRgb ScaleRgb(MiiRgb c, float factor) noexcept {
    const auto cl = [](float v) -> uint8_t {
        return static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
    };
    return {cl(c.R * factor), cl(c.G * factor), cl(c.B * factor)};
}

[[nodiscard]] inline MiiRgb MixRgb(MiiRgb a, MiiRgb b, float t) noexcept {
    const float u = std::clamp(t, 0.0F, 1.0F);
    const auto cl = [](float v) -> uint8_t {
        return static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
    };
    return {
        cl(a.R + (b.R - a.R) * u),
        cl(a.G + (b.G - a.G) * u),
        cl(a.B + (b.B - a.B) * u),
    };
}

enum class HairFamily : uint8_t {
    Bald,
    BuzzShort,
    ClassicShort,
    SidePart,
    Spiky,
    CurlyShort,
    Bob,
    LongStraight,
    LongWavy,
    Ponytail,
    Pigtails,
    Afro,
    Receding,
    CapHat,
};

[[nodiscard]] inline HairFamily ClassifyHairStyle(uint8_t style) noexcept {
    switch (style) {
    case 30U: case 52U: case 56U: case 57U: case 115U:
        return HairFamily::Bald;
    case 31U: case 32U: case 40U: case 41U: case 53U: case 58U: case 59U:
        return HairFamily::Receding;
    case 36U: case 46U: case 55U: case 63U: case 65U: case 73U: case 83U:
        return HairFamily::BuzzShort;
    case 1U: case 4U: case 11U: case 12U: case 20U: case 22U: case 34U:
    case 35U: case 42U: case 44U: case 45U: case 48U: case 62U: case 64U:
    case 68U: case 69U: case 72U: case 81U: case 86U: case 87U: case 97U:
    case 99U: case 111U: case 114U:
        return HairFamily::SidePart;
    case 2U: case 3U: case 5U: case 7U: case 8U: case 13U: case 14U: case 15U:
    case 24U: case 26U: case 37U: case 38U: case 47U: case 60U: case 61U:
    case 67U: case 74U: case 76U: case 77U: case 80U: case 84U: case 85U:
    case 92U: case 93U: case 104U: case 105U: case 108U: case 109U: case 112U:
        return HairFamily::Spiky;
    case 9U: case 19U: case 27U: case 29U: case 43U: case 51U: case 71U:
    case 78U: case 96U: case 116U:
        return HairFamily::CurlyShort;
    case 18U: case 50U: case 54U: case 117U: case 124U:
        return HairFamily::Afro;
    case 6U: case 16U: case 17U: case 21U: case 23U: case 25U: case 28U:
    case 39U: case 49U: case 70U: case 79U: case 82U: case 88U: case 89U:
    case 90U: case 94U: case 95U: case 100U: case 106U: case 110U: case 113U:
        return HairFamily::Bob;
    case 0U: case 10U: case 75U: case 91U: case 98U: case 101U: case 102U:
    case 103U: case 107U: case 118U: case 119U: case 121U: case 123U:
        return HairFamily::LongStraight;
    case 120U: case 122U: case 125U: case 126U: case 127U: case 128U:
        return HairFamily::LongWavy;
    case 66U: case 129U: case 130U:
        return HairFamily::Ponytail;
    case 131U:
        return HairFamily::Pigtails;
    default:
        return HairFamily::ClassicShort;
    }
}

enum class EyeKind : uint8_t {
    Round,
    Almond,
    Narrow,
    HappyArc,
    Sleepy,
    WideLash,
};

[[nodiscard]] inline EyeKind ClassifyEyeStyle(uint8_t style) noexcept {
    switch (style) {
    case 5U: case 6U: case 11U: case 15U: case 19U: case 24U: case 29U:
    case 35U: case 43U: case 54U:
        return EyeKind::HappyArc;
    case 1U: case 8U: case 12U: case 14U: case 20U: case 25U: case 28U:
    case 36U: case 40U: case 45U: case 50U: case 55U:
        return EyeKind::Narrow;
    case 7U: case 13U: case 21U: case 27U: case 33U: case 41U: case 48U:
        return EyeKind::Sleepy;
    case 3U: case 9U: case 16U: case 17U: case 22U: case 30U: case 34U:
    case 38U: case 44U: case 47U: case 51U: case 56U: case 58U:
        return EyeKind::WideLash;
    case 4U: case 10U: case 18U: case 23U: case 31U: case 37U: case 42U:
    case 46U: case 49U: case 52U: case 57U: case 59U:
        return EyeKind::Almond;
    default:
        return EyeKind::Round;
    }
}

enum class MouthKind : uint8_t {
    SmileCurve,
    OpenGrin,
    NeutralLine,
    FullLipsSmile,
    SmallO,
    Smirk,
    Frown,
};

[[nodiscard]] inline MouthKind ClassifyMouthStyle(uint8_t style) noexcept {
    switch (style) {
    case 1U: case 3U: case 7U: case 10U: case 12U: case 14U: case 18U:
    case 22U: case 25U: case 29U: case 33U:
        return MouthKind::OpenGrin;
    case 0U: case 4U: case 8U: case 13U: case 17U: case 21U: case 26U:
    case 31U:
        return MouthKind::FullLipsSmile;
    case 5U: case 11U: case 19U: case 24U: case 30U:
        return MouthKind::NeutralLine;
    case 6U: case 16U: case 27U: case 34U:
        return MouthKind::SmallO;
    case 9U: case 20U: case 28U:
        return MouthKind::Smirk;
    case 15U: case 32U: case 35U:
        return MouthKind::Frown;
    default:
        return MouthKind::SmileCurve;
    }
}

inline void HeadRadiiForShape(uint8_t shape, float& rx, float& ry, float& jawTaper) noexcept {
    rx = 0.258F;
    ry = 0.292F;
    jawTaper = 0.06F;
    switch (shape % 12U) {
    case 0U:  rx = 0.258F; ry = 0.285F; jawTaper = 0.05F; break; // Classic round
    case 1U:  rx = 0.248F; ry = 0.292F; jawTaper = 0.14F; break; // Pointed oval
    case 2U:  rx = 0.242F; ry = 0.304F; jawTaper = 0.08F; break; // Tall oval
    case 3U:  rx = 0.276F; ry = 0.278F; jawTaper = -0.02F; break; // Wide round
    case 4U:  rx = 0.264F; ry = 0.292F; jawTaper = -0.04F; break; // Square jaw
    case 5U:  rx = 0.252F; ry = 0.298F; jawTaper = 0.10F; break; // Soft heart
    case 6U:  rx = 0.236F; ry = 0.306F; jawTaper = 0.12F; break; // Narrow slim
    case 7U:  rx = 0.272F; ry = 0.284F; jawTaper = 0.02F; break; // Broad cheeks
    case 8U:  rx = 0.248F; ry = 0.288F; jawTaper = 0.16F; break; // Sharp chin
    case 9U:  rx = 0.266F; ry = 0.296F; jawTaper = 0.00F; break; // Strong jaw
    case 10U: rx = 0.232F; ry = 0.294F; jawTaper = 0.10F; break; // Petite oval
    case 11U: rx = 0.260F; ry = 0.296F; jawTaper = 0.07F; break; // Rounded oval
    default: break;
    }
}

// Analytical-AA RGBA8 software canvas for crisp 128x128 in-game portraits.
struct Rgba8Canvas {
    uint32_t Size = 128U;
    std::vector<uint8_t>* Pixels = nullptr;

    void Clear(MiiRgb bg, uint8_t alpha) noexcept {
        const size_t total = static_cast<size_t>(Size) * Size;
        Pixels->resize(total * 4U);
        for (size_t i = 0U; i < total; ++i) {
            (*Pixels)[i * 4U + 0U] = bg.R;
            (*Pixels)[i * 4U + 1U] = bg.G;
            (*Pixels)[i * 4U + 2U] = bg.B;
            (*Pixels)[i * 4U + 3U] = alpha;
        }
    }

    inline void BlendPixel(int x, int y, MiiRgb c, float alpha) noexcept {
        if (x < 0 || y < 0 || x >= static_cast<int>(Size) || y >= static_cast<int>(Size)) return;
        const float sa = std::clamp(alpha, 0.0F, 1.0F);
        if (sa <= 0.001F) return;
        uint8_t* dst = Pixels->data() + (static_cast<size_t>(y) * Size + static_cast<size_t>(x)) * 4U;
        const float da = static_cast<float>(dst[3]) * (1.0F / 255.0F);
        const float outA = sa + da * (1.0F - sa);
        if (outA <= 0.0005F) return;
        const float invOutA = 1.0F / outA;
        const auto ch = [&](uint8_t s, uint8_t d) -> uint8_t {
            const float v = (static_cast<float>(s) * sa + static_cast<float>(d) * da * (1.0F - sa)) * invOutA;
            return static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
        };
        dst[0] = ch(c.R, dst[0]);
        dst[1] = ch(c.G, dst[1]);
        dst[2] = ch(c.B, dst[2]);
        dst[3] = static_cast<uint8_t>(std::clamp(std::lround(outA * 255.0F), 0L, 255L));
    }

    static inline float SmoothCover(float sdfPx) noexcept {
        const float t = std::clamp(0.5F - sdfPx * 0.72F, 0.0F, 1.0F);
        return t * t * (3.0F - 2.0F * t);
    }

    void FillEllipseRot(float cx, float cy, float rx, float ry, float angleRad,
                        MiiRgb fill, float alpha = 1.0F,
                        MiiRgb shade = {0, 0, 0}, float shadeStrength = 0.0F) noexcept {
        if (rx <= 0.0005F || ry <= 0.0005F) return;
        const float s = static_cast<float>(Size);
        const float pcx = cx * s, pcy = cy * s;
        const float prx = rx * s, pry = ry * s;
        const float rad = std::max(prx, pry) + 2.0F;
        const int x0 = std::max(0, static_cast<int>(std::floor(pcx - rad)));
        const int x1 = std::min(static_cast<int>(Size) - 1, static_cast<int>(std::ceil(pcx + rad)));
        const int y0 = std::max(0, static_cast<int>(std::floor(pcy - rad)));
        const int y1 = std::min(static_cast<int>(Size) - 1, static_cast<int>(std::ceil(pcy + rad)));
        const float cs = std::cos(-angleRad);
        const float sn = std::sin(-angleRad);
        const float minR = std::min(prx, pry);
        for (int y = y0; y <= y1; ++y) {
            const float dy = (static_cast<float>(y) + 0.5F) - pcy;
            for (int x = x0; x <= x1; ++x) {
                const float dx = (static_cast<float>(x) + 0.5F) - pcx;
                const float lx = dx * cs - dy * sn;
                const float ly = dx * sn + dy * cs;
                const float nx = lx / prx;
                const float ny = ly / pry;
                const float k0 = std::sqrt(nx * nx + ny * ny);
                const float sdf = (k0 - 1.0F) * minR;
                const float cov = SmoothCover(sdf);
                if (cov <= 0.001F) continue;
                MiiRgb col = fill;
                if (shadeStrength > 0.001F) {
                    const float grad = std::clamp((ny + 0.35F) * 0.55F + (nx * 0.15F), 0.0F, 1.0F);
                    col = MixRgb(fill, shade, grad * shadeStrength);
                }
                BlendPixel(x, y, col, cov * alpha);
            }
        }
    }

    void StrokeEllipseRot(float cx, float cy, float rx, float ry, float angleRad,
                          float thickness, MiiRgb stroke, float alpha = 1.0F) noexcept {
        if (rx <= 0.0005F || ry <= 0.0005F) return;
        const float s = static_cast<float>(Size);
        const float pcx = cx * s, pcy = cy * s;
        const float prx = rx * s, pry = ry * s;
        const float halfW = std::max(0.55F, thickness * s * 0.5F);
        const float rad = std::max(prx, pry) + halfW + 2.0F;
        const int x0 = std::max(0, static_cast<int>(std::floor(pcx - rad)));
        const int x1 = std::min(static_cast<int>(Size) - 1, static_cast<int>(std::ceil(pcx + rad)));
        const int y0 = std::max(0, static_cast<int>(std::floor(pcy - rad)));
        const int y1 = std::min(static_cast<int>(Size) - 1, static_cast<int>(std::ceil(pcy + rad)));
        const float cs = std::cos(-angleRad);
        const float sn = std::sin(-angleRad);
        const float minR = std::min(prx, pry);
        for (int y = y0; y <= y1; ++y) {
            const float dy = (static_cast<float>(y) + 0.5F) - pcy;
            for (int x = x0; x <= x1; ++x) {
                const float dx = (static_cast<float>(x) + 0.5F) - pcx;
                const float lx = dx * cs - dy * sn;
                const float ly = dx * sn + dy * cs;
                const float nx = lx / prx;
                const float ny = ly / pry;
                const float k0 = std::sqrt(nx * nx + ny * ny);
                const float sdf = std::fabs((k0 - 1.0F) * minR) - halfW;
                const float cov = SmoothCover(sdf);
                if (cov > 0.001F) BlendPixel(x, y, stroke, cov * alpha);
            }
        }
    }

    void FillHead(float cx, float cy, float rx, float ry, float jawTaper,
                  MiiRgb skin, MiiRgb outline) noexcept {
        const float s = static_cast<float>(Size);
        const float pcx = cx * s, pcy = cy * s;
        const float prx = rx * s, pry = ry * s;
        const float outW = std::max(1.1F, s * 0.014F);
        const float rad = std::max(prx, pry) + outW + 3.0F;
        const int x0 = std::max(0, static_cast<int>(std::floor(pcx - rad)));
        const int x1 = std::min(static_cast<int>(Size) - 1, static_cast<int>(std::ceil(pcx + rad)));
        const int y0 = std::max(0, static_cast<int>(std::floor(pcy - rad)));
        const int y1 = std::min(static_cast<int>(Size) - 1, static_cast<int>(std::ceil(pcy + rad)));
        const MiiRgb skinHi = MixRgb(skin, {255, 252, 246}, 0.16F);
        const MiiRgb skinLo = ScaleRgb(skin, 0.86F);
        const float minR = std::min(prx, pry);
        for (int y = y0; y <= y1; ++y) {
            const float dy = (static_cast<float>(y) + 0.5F) - pcy;
            const float ny = dy / pry;
            const float widthMod = 1.0F - std::max(0.0F, ny) * jawTaper;
            const float effRx = std::max(4.0F, prx * widthMod);
            for (int x = x0; x <= x1; ++x) {
                const float dx = (static_cast<float>(x) + 0.5F) - pcx;
                const float nx = dx / effRx;
                const float k0 = std::sqrt(nx * nx + ny * ny);
                const float sdf = (k0 - 1.0F) * minR;
                const float covOut = SmoothCover(sdf - outW);
                if (covOut <= 0.001F) continue;
                const float covIn = SmoothCover(sdf);
                // Soft upper-left highlight + warm lower-jaw shading.
                const float lit = std::clamp((ny * 0.55F + nx * 0.22F + 0.45F), 0.0F, 1.0F);
                const MiiRgb fillCol = MixRgb(skinHi, skinLo, lit * 0.65F);
                const MiiRgb col = MixRgb(outline, fillCol, covIn);
                BlendPixel(x, y, col, covOut);
            }
        }
    }

    void FillCapsule(float x0, float y0, float x1, float y1, float radius,
                     MiiRgb color, float alpha = 1.0F) noexcept {
        const float s = static_cast<float>(Size);
        const float ax = x0 * s, ay = y0 * s, bx = x1 * s, by = y1 * s;
        const float r = std::max(0.65F, radius * s);
        const int minX = std::max(0, static_cast<int>(std::floor(std::min(ax, bx) - r - 2.0F)));
        const int maxX = std::min(static_cast<int>(Size) - 1, static_cast<int>(std::ceil(std::max(ax, bx) + r + 2.0F)));
        const int minY = std::max(0, static_cast<int>(std::floor(std::min(ay, by) - r - 2.0F)));
        const int maxY = std::min(static_cast<int>(Size) - 1, static_cast<int>(std::ceil(std::max(ay, by) + r + 2.0F)));
        const float abx = bx - ax, aby = by - ay;
        const float abLenSq = abx * abx + aby * aby;
        for (int y = minY; y <= maxY; ++y) {
            const float py = static_cast<float>(y) + 0.5F;
            for (int x = minX; x <= maxX; ++x) {
                const float px = static_cast<float>(x) + 0.5F;
                const float t = abLenSq > 1e-4F
                                    ? std::clamp(((px - ax) * abx + (py - ay) * aby) / abLenSq, 0.0F, 1.0F)
                                    : 0.0F;
                const float dx = px - (ax + abx * t);
                const float dy = py - (ay + aby * t);
                const float sdf = std::sqrt(dx * dx + dy * dy) - r;
                const float cov = SmoothCover(sdf);
                if (cov > 0.001F) BlendPixel(x, y, color, cov * alpha);
            }
        }
    }

    void StrokeQuadCurve(float x0, float y0, float cx, float cy, float x1, float y1,
                         float radius, MiiRgb color, float alpha = 1.0F) noexcept {
        constexpr int kSegs = 12;
        float px = x0, py = y0;
        for (int i = 1; i <= kSegs; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSegs);
            const float u = 1.0F - t;
            const float nx = u * u * x0 + 2.0F * u * t * cx + t * t * x1;
            const float ny = u * u * y0 + 2.0F * u * t * cy + t * t * y1;
            FillCapsule(px, py, nx, ny, radius, color, alpha);
            px = nx;
            py = ny;
        }
    }

    void FillRoundedRect(float x0, float y0, float x1, float y1, float rad,
                         MiiRgb fill, float alpha = 1.0F) noexcept {
        const float s = static_cast<float>(Size);
        const float cx = (x0 + x1) * 0.5F * s;
        const float cy = (y0 + y1) * 0.5F * s;
        const float hx = (x1 - x0) * 0.5F * s;
        const float hy = (y1 - y0) * 0.5F * s;
        const float r = std::min(rad * s, std::min(hx, hy));
        const int minX = std::max(0, static_cast<int>(std::floor(x0 * s - 2.0F)));
        const int maxX = std::min(static_cast<int>(Size) - 1, static_cast<int>(std::ceil(x1 * s + 2.0F)));
        const int minY = std::max(0, static_cast<int>(std::floor(y0 * s - 2.0F)));
        const int maxY = std::min(static_cast<int>(Size) - 1, static_cast<int>(std::ceil(y1 * s + 2.0F)));
        for (int y = minY; y <= maxY; ++y) {
            const float qy = std::fabs((static_cast<float>(y) + 0.5F) - cy) - (hy - r);
            for (int x = minX; x <= maxX; ++x) {
                const float qx = std::fabs((static_cast<float>(x) + 0.5F) - cx) - (hx - r);
                const float ox = std::max(qx, 0.0F), oy = std::max(qy, 0.0F);
                const float sdf = std::sqrt(ox * ox + oy * oy) + std::min(std::max(qx, qy), 0.0F) - r;
                const float cov = SmoothCover(sdf);
                if (cov > 0.001F) BlendPixel(x, y, fill, cov * alpha);
            }
        }
    }

    void StrokeRoundedRect(float x0, float y0, float x1, float y1, float rad,
                           float thickness, MiiRgb stroke, float alpha = 1.0F) noexcept {
        const float s = static_cast<float>(Size);
        const float cx = (x0 + x1) * 0.5F * s;
        const float cy = (y0 + y1) * 0.5F * s;
        const float hx = (x1 - x0) * 0.5F * s;
        const float hy = (y1 - y0) * 0.5F * s;
        const float r = std::min(rad * s, std::min(hx, hy));
        const float halfW = std::max(0.60F, thickness * s * 0.5F);
        const int minX = std::max(0, static_cast<int>(std::floor(x0 * s - halfW - 2.0F)));
        const int maxX = std::min(static_cast<int>(Size) - 1, static_cast<int>(std::ceil(x1 * s + halfW + 2.0F)));
        const int minY = std::max(0, static_cast<int>(std::floor(y0 * s - halfW - 2.0F)));
        const int maxY = std::min(static_cast<int>(Size) - 1, static_cast<int>(std::ceil(y1 * s + halfW + 2.0F)));
        for (int y = minY; y <= maxY; ++y) {
            const float qy = std::fabs((static_cast<float>(y) + 0.5F) - cy) - (hy - r);
            for (int x = minX; x <= maxX; ++x) {
                const float qx = std::fabs((static_cast<float>(x) + 0.5F) - cx) - (hx - r);
                const float ox = std::max(qx, 0.0F), oy = std::max(qy, 0.0F);
                const float d = std::sqrt(ox * ox + oy * oy) + std::min(std::max(qx, qy), 0.0F) - r;
                const float sdf = std::fabs(d) - halfW;
                const float cov = SmoothCover(sdf);
                if (cov > 0.001F) BlendPixel(x, y, stroke, cov * alpha);
            }
        }
    }

    void FillSmileHalf(float cx, float cy, float rx, float ry, bool teeth,
                       MiiRgb interior, MiiRgb rim) noexcept {
        const float s = static_cast<float>(Size);
        const float pcx = cx * s, pcy = cy * s;
        const float prx = rx * s, pry = ry * s;
        const float minR = std::min(prx, pry);
        const int x0 = std::max(0, static_cast<int>(std::floor(pcx - prx - 3.0F)));
        const int x1 = std::min(static_cast<int>(Size) - 1, static_cast<int>(std::ceil(pcx + prx + 3.0F)));
        const int y0 = std::max(0, static_cast<int>(std::floor(pcy - 3.0F)));
        const int y1 = std::min(static_cast<int>(Size) - 1, static_cast<int>(std::ceil(pcy + pry + 3.0F)));
        const float rimW = std::max(0.85F, s * 0.011F);
        for (int y = y0; y <= y1; ++y) {
            const float dy = (static_cast<float>(y) + 0.5F) - pcy;
            const float ny = dy / pry;
            for (int x = x0; x <= x1; ++x) {
                const float dx = (static_cast<float>(x) + 0.5F) - pcx;
                const float nx = dx / prx;
                const float dEll = (std::sqrt(nx * nx + ny * ny) - 1.0F) * minR;
                const float dTop = -dy;
                const float sdf = std::max(dEll, dTop);
                const float covOut = SmoothCover(sdf - rimW);
                if (covOut <= 0.001F) continue;
                const float covIn = SmoothCover(sdf);
                MiiRgb fill = (teeth && ny < 0.42F) ? MiiRgb{252, 252, 255} : interior;
                BlendPixel(x, y, MixRgb(rim, fill, covIn), covOut);
            }
        }
    }
};

// Shared Mii portrait renderer: draws into any Canvas implementing the 7
// clean normalized [0..1] primitives above (both Rgba8Canvas and ImGui adapter).
template <typename Canvas>
void RenderMiiPortraitOnCanvas(Canvas& c, const MiiPortraitSpec& spec, bool compactBust = false) noexcept {
    const float headCx = 0.50F;
    const float headCy = compactBust ? 0.455F : 0.49F;
    float headRx = 0.258F;
    float headRy = 0.288F;
    float jawTaper = 0.06F;
    HeadRadiiForShape(spec.FaceShape, headRx, headRy, jawTaper);
    if (compactBust) {
        headRx *= 0.94F;
        headRy *= 0.94F;
    }

    const MiiRgb hair = spec.Hair;
    const MiiRgb hairDark = ScaleRgb(hair, 0.72F);
    const MiiRgb hairHi = MixRgb(hair, {255, 255, 255}, 0.20F);
    const MiiRgb skinDark = ScaleRgb(spec.Skin, 0.72F);
    const MiiRgb shirtDark = ScaleRgb(spec.Shirt, 0.76F);
    const float flip = (spec.HairFlip != 0U) ? -1.0F : 1.0F;
    const HairFamily hairFam = ClassifyHairStyle(spec.HairStyle);

    // 1. Back hair layer (behind shoulders, neck, ears, head).
    const float longBottomY = compactBust ? 0.88F : 0.96F;
    switch (hairFam) {
    case HairFamily::LongStraight:
        c.FillRoundedRect(headCx - headRx - 0.072F, headCy - 0.14F,
                          headCx + headRx + 0.072F, longBottomY, 0.14F, hairDark);
        c.FillRoundedRect(headCx - headRx - 0.058F, headCy - 0.13F,
                          headCx + headRx + 0.058F, longBottomY - 0.01F, 0.12F, hair);
        break;
    case HairFamily::LongWavy:
        c.FillEllipseRot(headCx - headRx - 0.025F, headCy + 0.11F, 0.125F, 0.26F, 0.10F, hair, 1.0F, hairDark, 0.4F);
        c.FillEllipseRot(headCx + headRx + 0.025F, headCy + 0.11F, 0.125F, 0.26F, -0.10F, hair, 1.0F, hairDark, 0.4F);
        c.FillEllipseRot(headCx - headRx - 0.038F, headCy + 0.27F, 0.105F, 0.15F, 0.05F, hairDark);
        c.FillEllipseRot(headCx + headRx + 0.038F, headCy + 0.27F, 0.105F, 0.15F, -0.05F, hairDark);
        break;
    case HairFamily::Bob:
        // Side locks framing cheeks/jaw cleanly without protruding beneath the chin.
        c.FillEllipseRot(headCx, headCy - 0.065F, headRx + 0.055F, headRy * 0.92F, 0.0F, hair, 1.0F, hairDark, 0.30F);
        c.FillEllipseRot(headCx - headRx - 0.014F, headCy + 0.025F, 0.088F, 0.225F, 0.06F, hair, 1.0F, hairDark, 0.32F);
        c.FillEllipseRot(headCx + headRx + 0.014F, headCy + 0.025F, 0.088F, 0.225F, -0.06F, hair, 1.0F, hairDark, 0.32F);
        break;
    case HairFamily::Afro:
        c.FillEllipseRot(headCx, headCy - 0.05F, headRx + 0.145F, headRy + 0.130F, 0.0F, hair, 1.0F, hairDark, 0.35F);
        c.FillEllipseRot(headCx - 0.23F, headCy - 0.15F, 0.115F, 0.115F, 0.0F, hair);
        c.FillEllipseRot(headCx + 0.23F, headCy - 0.15F, 0.115F, 0.115F, 0.0F, hair);
        c.FillEllipseRot(headCx, headCy - 0.29F, 0.145F, 0.115F, 0.0F, hairHi, 0.35F);
        break;
    case HairFamily::Ponytail:
        c.FillEllipseRot(headCx + flip * 0.22F, headCy + 0.06F, 0.115F, 0.24F, flip * -0.22F, hair, 1.0F, hairDark, 0.4F);
        c.FillEllipseRot(headCx, headCy - 0.065F, headRx + 0.042F, headRy * 0.92F, 0.0F, hair, 1.0F, hairDark, 0.30F);
        break;
    case HairFamily::Pigtails:
        c.FillEllipseRot(headCx - headRx - 0.072F, headCy + 0.05F, 0.100F, 0.21F, 0.18F, hair, 1.0F, hairDark, 0.35F);
        c.FillEllipseRot(headCx + headRx + 0.072F, headCy + 0.05F, 0.100F, 0.21F, -0.18F, hair, 1.0F, hairDark, 0.35F);
        c.FillEllipseRot(headCx, headCy - 0.065F, headRx + 0.038F, headRy * 0.92F, 0.0F, hair, 1.0F, hairDark, 0.30F);
        break;
    case HairFamily::Bald:
    case HairFamily::Receding:
        break;
    default:
        // Crown volume behind upper head only (never poking beneath the chin).
        c.FillEllipseRot(headCx, headCy - 0.068F, headRx + 0.034F, headRy * 0.90F, 0.0F, hair, 1.0F, hairDark, 0.30F);
        break;
    }

    // 2. Shoulders / shirt bust + neck.
    if (compactBust) {
        // Compact rounded shoulder bust with clean margin for in-game 64x64 save-slot icons.
        c.FillEllipseRot(headCx, 0.855F, 0.280F, 0.115F, 0.0F, shirtDark);
        c.FillEllipseRot(headCx, 0.855F, 0.266F, 0.104F, 0.0F, spec.Shirt, 1.0F, shirtDark, 0.45F);
        c.FillEllipseRot(headCx, 0.768F, 0.105F, 0.056F, 0.0F, MixRgb(spec.Shirt, {255, 255, 255}, 0.22F));
        c.FillRoundedRect(headCx - 0.068F, headCy + headRy - 0.065F,
                          headCx + 0.068F, 0.790F, 0.042F, ScaleRgb(spec.Skin, 0.90F));
        c.FillEllipseRot(headCx, headCy + headRy - 0.01F, 0.080F, 0.042F, 0.0F, skinDark, 0.32F);
    } else {
        c.FillEllipseRot(headCx, 0.99F, 0.355F, 0.225F, 0.0F, shirtDark);
        c.FillEllipseRot(headCx, 0.99F, 0.340F, 0.212F, 0.0F, spec.Shirt, 1.0F, shirtDark, 0.45F);
        // Clean collar cutout + neck.
        c.FillEllipseRot(headCx, 0.815F, 0.118F, 0.072F, 0.0F, MixRgb(spec.Shirt, {255, 255, 255}, 0.22F));
        c.FillRoundedRect(headCx - 0.075F, headCy + headRy - 0.07F,
                          headCx + 0.075F, 0.845F, 0.045F, ScaleRgb(spec.Skin, 0.90F));
        c.FillEllipseRot(headCx, headCy + headRy - 0.01F, 0.088F, 0.048F, 0.0F, skinDark, 0.32F);
    }

    // 3. Ears.
    const float earY = headCy + 0.025F;
    c.FillEllipseRot(headCx - headRx - 0.010F, earY, 0.048F, 0.068F, -0.08F, skinDark);
    c.FillEllipseRot(headCx - headRx - 0.008F, earY, 0.038F, 0.056F, -0.08F, spec.Skin);
    c.FillEllipseRot(headCx + headRx + 0.010F, earY, 0.048F, 0.068F, 0.08F, skinDark);
    c.FillEllipseRot(headCx + headRx + 0.008F, earY, 0.038F, 0.056F, 0.08F, spec.Skin);

    // 4. Head shape.
    c.FillHead(headCx, headCy, headRx, headRy, jawTaper, spec.Skin, ScaleRgb(spec.Skin, 0.62F));

    // 5. Makeup blush & subtle wrinkles.
    if (spec.Makeup != 0U) {
        const MiiRgb blush = (spec.Makeup == 1U || spec.Makeup == 2U || spec.Makeup == 6U || spec.Makeup == 11U)
                                 ? MiiRgb{238, 128, 128}
                                 : MiiRgb{226, 146, 134};
        c.FillEllipseRot(headCx - headRx * 0.56F, headCy + 0.075F, 0.055F, 0.032F, 0.0F, blush, 0.30F);
        c.FillEllipseRot(headCx + headRx * 0.56F, headCy + 0.075F, 0.055F, 0.032F, 0.0F, blush, 0.30F);
    }
    if (spec.Wrinkles != 0U) {
        const MiiRgb wr = ScaleRgb(spec.Skin, 0.78F);
        if (spec.Wrinkles <= 3U || spec.Wrinkles >= 8U) {
            c.StrokeQuadCurve(headCx - 0.11F, headCy + 0.11F, headCx - 0.13F, headCy + 0.15F,
                              headCx - 0.10F, headCy + 0.18F, 0.005F, wr, 0.55F);
            c.StrokeQuadCurve(headCx + 0.11F, headCy + 0.11F, headCx + 0.13F, headCy + 0.15F,
                              headCx + 0.10F, headCy + 0.18F, 0.005F, wr, 0.55F);
        }
    }

    // 6. Beard (behind mouth/moustache).
    if (spec.BeardStyle != 0U) {
        const float beardY = headCy + headRy * 0.62F;
        if (spec.BeardStyle == 1U || spec.BeardStyle == 5U) {
            // Goatee
            c.FillEllipseRot(headCx, beardY + 0.055F, 0.072F, 0.058F, 0.0F, spec.FacialHair, 0.92F);
        } else if (spec.BeardStyle == 2U) {
            // Short chin beard
            c.FillEllipseRot(headCx, beardY + 0.040F, 0.120F, 0.072F, 0.0F, spec.FacialHair, 0.90F);
        } else {
            // Full beard / chin-strap
            c.FillEllipseRot(headCx, beardY + 0.025F, headRx * 0.88F, 0.118F, 0.0F, spec.FacialHair, 0.92F);
            c.FillEllipseRot(headCx, headCy + 0.115F, 0.115F, 0.058F, 0.0F, spec.Skin, 0.92F);
        }
    }

    // 7. Eyes (using Mii's actual X spacing, Y height, size, aspect, and angle).
    const float eyeSpacing = 0.078F + static_cast<float>(std::min<uint8_t>(spec.EyePosX, 12U)) * 0.0115F;
    const float eyeY = headCy - 0.078F + static_cast<float>(std::clamp<int>(spec.EyePosY, 0, 18)) * 0.0085F;
    const float eyeRx = (0.040F + static_cast<float>(std::min<uint8_t>(spec.EyeSize, 7U)) * 0.0048F);
    const float eyeAspectScale = 0.72F + static_cast<float>(std::min<uint8_t>(spec.EyeAspect, 6U)) * 0.11F;
    const float eyeRy = eyeRx * eyeAspectScale * 0.90F;
    const float eyeAng = (static_cast<float>(spec.EyeAngle) - 4.0F) * 0.075F;
    const EyeKind eyeKind = ClassifyEyeStyle(spec.EyeStyle);
    const MiiRgb lashCol{28, 28, 34};

    for (int side = -1; side <= 1; side += 2) {
        const float ex = headCx + static_cast<float>(side) * eyeSpacing;
        const float ang = static_cast<float>(side) * eyeAng;
        if (eyeKind == EyeKind::HappyArc) {
            c.StrokeQuadCurve(ex - eyeRx, eyeY + eyeRy * 0.25F, ex, eyeY - eyeRy * 0.85F,
                              ex + eyeRx, eyeY + eyeRy * 0.25F, 0.0115F, lashCol);
        } else {
            const float effRy = (eyeKind == EyeKind::Narrow) ? eyeRy * 0.62F
                                : (eyeKind == EyeKind::Sleepy ? eyeRy * 0.72F : eyeRy);
            // White sclera + dark outline.
            c.FillEllipseRot(ex, eyeY, eyeRx * 1.05F, effRy * 1.05F, ang, {252, 253, 255});
            // Iris + pupil + bright specular catchlight.
            const float irisR = std::min(eyeRx, effRy) * 0.78F;
            c.FillEllipseRot(ex, eyeY + effRy * 0.04F, irisR, irisR * 1.04F, 0.0F, spec.Eye);
            c.FillEllipseRot(ex, eyeY + effRy * 0.05F, irisR * 0.56F, irisR * 0.58F, 0.0F, {18, 18, 24});
            c.FillEllipseRot(ex - irisR * 0.34F, eyeY - irisR * 0.30F,
                             std::max(0.0075F, irisR * 0.28F), std::max(0.0075F, irisR * 0.28F),
                             0.0F, {255, 255, 255}, 0.94F);
            // Crisp upper eyelid arc.
            const float lidThick = (eyeKind == EyeKind::WideLash) ? 0.0125F : 0.0095F;
            c.StrokeQuadCurve(ex - eyeRx * 1.06F, eyeY - effRy * 0.12F,
                              ex, eyeY - effRy * 1.28F,
                              ex + eyeRx * 1.06F, eyeY - effRy * 0.12F,
                              lidThick, lashCol);
            if (eyeKind == EyeKind::Sleepy) {
                c.FillCapsule(ex - eyeRx * 1.0F, eyeY - effRy * 0.45F,
                              ex + eyeRx * 1.0F, eyeY - effRy * 0.45F,
                              0.009F, spec.Skin);
                c.FillCapsule(ex - eyeRx * 1.04F, eyeY - effRy * 0.28F,
                              ex + eyeRx * 1.04F, eyeY - effRy * 0.28F,
                              0.0075F, lashCol);
            }
        }
    }

    // 8. Eyebrows (skip style 23 = none).
    if (spec.EyebrowStyle != 23U) {
        const float browSpacing = 0.075F + static_cast<float>(std::min<uint8_t>(spec.EyebrowPosX, 12U)) * 0.0115F;
        const float browY = headCy - 0.172F + static_cast<float>(std::clamp<int>(spec.EyebrowPosY, 3, 18)) * 0.0095F;
        const float browHalfW = 0.044F + static_cast<float>(std::min<uint8_t>(spec.EyebrowSize, 8U)) * 0.0050F;
        const float browRad = 0.0085F + static_cast<float>(std::min<uint8_t>(spec.EyebrowAspect, 6U)) * 0.0022F;
        const float browTilt = (static_cast<float>(spec.EyebrowAngle) - 6.0F) * 0.0065F;
        const float archLift = (spec.EyebrowStyle % 3U == 0U) ? 0.016F : 0.009F;
        for (int side = -1; side <= 1; side += 2) {
            const float bx = headCx + static_cast<float>(side) * browSpacing;
            const float innerX = bx - static_cast<float>(side) * browHalfW;
            const float outerX = bx + static_cast<float>(side) * browHalfW;
            const float innerY = browY + browTilt;
            const float outerY = browY - browTilt * 0.65F;
            c.StrokeQuadCurve(innerX, innerY, bx, (innerY + outerY) * 0.5F - archLift,
                              outerX, outerY, browRad, spec.Eyebrow);
        }
    }

    // 9. Nose.
    const float noseY = headCy + 0.005F + static_cast<float>(std::clamp<int>(spec.NosePosY, 0, 18)) * 0.0072F;
    const float noseW = 0.022F + static_cast<float>(std::min<uint8_t>(spec.NoseSize, 8U)) * 0.0040F;
    const MiiRgb noseShade = ScaleRgb(spec.Skin, 0.68F);
    if (spec.NoseStyle == 0U || spec.NoseStyle == 1U || spec.NoseStyle == 5U || spec.NoseStyle == 7U) {
        // Classic Nintendo Mii triangle / bridge nose.
        c.FillCapsule(headCx, noseY - noseW * 1.10F, headCx - noseW * 0.72F, noseY + noseW * 0.55F, 0.0065F, noseShade);
        c.FillCapsule(headCx - noseW * 0.72F, noseY + noseW * 0.55F, headCx + noseW * 0.72F, noseY + noseW * 0.55F, 0.0065F, noseShade);
    } else if (spec.NoseStyle == 2U || spec.NoseStyle == 4U || spec.NoseStyle == 10U) {
        // Soft round button nose.
        c.FillEllipseRot(headCx, noseY + 0.008F, noseW * 0.85F, noseW * 0.68F, 0.0F, ScaleRgb(spec.Skin, 0.90F));
        c.StrokeQuadCurve(headCx - noseW * 0.75F, noseY + noseW * 0.25F,
                          headCx, noseY + noseW * 0.85F,
                          headCx + noseW * 0.75F, noseY + noseW * 0.25F, 0.0065F, noseShade);
    } else {
        // Clean minimalist curved nose.
        c.StrokeQuadCurve(headCx - noseW * 0.65F, noseY + noseW * 0.30F,
                          headCx, noseY + noseW * 0.78F,
                          headCx + noseW * 0.65F, noseY + noseW * 0.30F, 0.0070F, noseShade);
    }

    // 10. Mouth.
    const float mouthY = headCy + 0.055F + static_cast<float>(std::clamp<int>(spec.MouthPosY, 0, 18)) * 0.0078F;
    const float mouthRx = 0.052F + static_cast<float>(std::min<uint8_t>(spec.MouthSize, 8U)) * 0.0065F;
    const float mouthRy = 0.024F + static_cast<float>(std::min<uint8_t>(spec.MouthAspect, 6U)) * 0.0045F;
    const MouthKind mouthKind = ClassifyMouthStyle(spec.MouthStyle);
    const MiiRgb mouthRim = ScaleRgb(spec.Mouth, 0.52F);

    switch (mouthKind) {
    case MouthKind::OpenGrin:
        c.FillSmileHalf(headCx, mouthY - mouthRy * 0.35F, mouthRx, mouthRy * 1.45F,
                        true, MixRgb(spec.Mouth, {210, 68, 76}, 0.55F), mouthRim);
        break;
    case MouthKind::FullLipsSmile:
        c.FillEllipseRot(headCx, mouthY + 0.006F, mouthRx * 0.92F, mouthRy * 0.72F, 0.0F, spec.Mouth);
        c.StrokeQuadCurve(headCx - mouthRx * 0.88F, mouthY,
                          headCx, mouthY + mouthRy * 0.55F,
                          headCx + mouthRx * 0.88F, mouthY, 0.0065F, mouthRim);
        break;
    case MouthKind::NeutralLine:
        c.FillCapsule(headCx - mouthRx * 0.85F, mouthY + 0.005F,
                      headCx + mouthRx * 0.85F, mouthY + 0.005F, 0.0085F, mouthRim);
        break;
    case MouthKind::SmallO:
        c.FillEllipseRot(headCx, mouthY + 0.006F, mouthRx * 0.44F, mouthRy * 0.78F, 0.0F, mouthRim);
        c.FillEllipseRot(headCx, mouthY + 0.006F, mouthRx * 0.30F, mouthRy * 0.54F, 0.0F,
                         MixRgb(spec.Mouth, {214, 84, 92}, 0.50F));
        break;
    case MouthKind::Smirk:
        c.StrokeQuadCurve(headCx - mouthRx * 0.82F, mouthY + 0.010F,
                          headCx + mouthRx * 0.15F, mouthY + mouthRy * 0.55F,
                          headCx + mouthRx * 0.95F, mouthY - 0.012F, 0.0095F, mouthRim);
        break;
    case MouthKind::Frown:
        c.StrokeQuadCurve(headCx - mouthRx * 0.85F, mouthY + mouthRy * 0.55F,
                          headCx, mouthY - mouthRy * 0.45F,
                          headCx + mouthRx * 0.85F, mouthY + mouthRy * 0.55F, 0.0095F, mouthRim);
        break;
    case MouthKind::SmileCurve:
    default:
        c.StrokeQuadCurve(headCx - mouthRx * 0.92F, mouthY - 0.004F,
                          headCx, mouthY + mouthRy * 1.15F,
                          headCx + mouthRx * 0.92F, mouthY - 0.004F, 0.0105F, mouthRim);
        break;
    }

    // 11. Moustache.
    if (spec.MustacheStyle != 0U) {
        const float mustY = headCy + 0.045F + static_cast<float>(std::clamp<int>(spec.MustachePosY, 0, 16)) * 0.0075F;
        const float mustW = 0.068F + static_cast<float>(std::min<uint8_t>(spec.MustacheSize, 8U)) * 0.0080F;
        c.StrokeQuadCurve(headCx - mustW, mustY + 0.022F, headCx - mustW * 0.45F, mustY - 0.018F,
                          headCx, mustY + 0.006F, 0.018F, spec.FacialHair);
        c.StrokeQuadCurve(headCx, mustY + 0.006F, headCx + mustW * 0.45F, mustY - 0.018F,
                          headCx + mustW, mustY + 0.022F, 0.018F, spec.FacialHair);
    }

    // 12. Mole.
    if (spec.HasMole != 0U) {
        const float moleX = headCx - 0.16F + static_cast<float>(std::min<uint8_t>(spec.MolePosX, 16U)) * 0.020F;
        const float moleY = headCy - 0.14F + static_cast<float>(std::min<uint8_t>(spec.MolePosY, 30U)) * 0.014F;
        const float moleR = 0.0075F + static_cast<float>(std::min<uint8_t>(spec.MoleSize, 8U)) * 0.0018F;
        c.FillEllipseRot(moleX, moleY, moleR, moleR, 0.0F, {46, 34, 28});
    }

    // 13. Front hair / scalp bangs (respecting HairFlip).
    const float crownY = headCy - headRy * 0.72F;
    switch (hairFam) {
    case HairFamily::Bald:
        // Subtle glossy head highlight.
        c.FillEllipseRot(headCx - 0.08F, headCy - headRy * 0.56F, 0.072F, 0.036F, -0.35F,
                         {255, 255, 255}, 0.24F);
        break;
    case HairFamily::Receding:
        c.FillEllipseRot(headCx - headRx * 0.88F, headCy - 0.05F, 0.055F, 0.115F, 0.08F, hair);
        c.FillEllipseRot(headCx + headRx * 0.88F, headCy - 0.05F, 0.055F, 0.115F, -0.08F, hair);
        break;
    case HairFamily::BuzzShort:
        c.FillEllipseRot(headCx, crownY - 0.010F, headRx * 0.96F, 0.105F, 0.0F, hair, 1.0F, hairDark, 0.30F);
        break;
    case HairFamily::SidePart:
        // Clean swept side bangs + smooth top cap.
        c.FillEllipseRot(headCx, crownY - 0.012F, headRx * 1.04F, 0.120F, 0.0F, hair, 1.0F, hairDark, 0.25F);
        c.FillEllipseRot(headCx + flip * 0.075F, crownY + 0.044F, headRx * 0.76F, 0.074F, flip * 0.24F, hair);
        c.FillEllipseRot(headCx - flip * 0.155F, crownY + 0.050F, headRx * 0.38F, 0.062F, flip * -0.34F, hair);
        c.FillEllipseRot(headCx - headRx * 0.94F, headCy - 0.055F, 0.045F, 0.105F, 0.06F, hair);
        c.FillEllipseRot(headCx + headRx * 0.94F, headCy - 0.055F, 0.045F, 0.105F, -0.06F, hair);
        c.StrokeQuadCurve(headCx - 0.11F, crownY - 0.036F, headCx, crownY - 0.068F,
                          headCx + 0.11F, crownY - 0.036F, 0.009F, hairHi, 0.38F);
        break;
    case HairFamily::Spiky:
        c.FillEllipseRot(headCx, crownY - 0.018F, headRx * 1.06F, 0.130F, 0.0F, hair, 1.0F, hairDark, 0.25F);
        c.FillEllipseRot(headCx - 0.14F * flip, crownY - 0.085F, 0.072F, 0.085F, -0.45F * flip, hair);
        c.FillEllipseRot(headCx - 0.02F * flip, crownY - 0.110F, 0.078F, 0.095F, -0.15F * flip, hair);
        c.FillEllipseRot(headCx + 0.12F * flip, crownY - 0.088F, 0.074F, 0.088F, 0.35F * flip, hair);
        c.FillEllipseRot(headCx - headRx * 0.94F, headCy - 0.055F, 0.048F, 0.100F, 0.06F, hair);
        c.FillEllipseRot(headCx + headRx * 0.94F, headCy - 0.055F, 0.048F, 0.100F, -0.06F, hair);
        break;
    case HairFamily::CurlyShort:
    case HairFamily::Afro:
        for (int i = -2; i <= 2; ++i) {
            const float px = headCx + static_cast<float>(i) * 0.088F;
            const float py = crownY - 0.020F + std::fabs(static_cast<float>(i)) * 0.018F;
            c.FillEllipseRot(px, py, 0.078F, 0.072F, 0.0F, hair, 1.0F, hairDark, 0.22F);
        }
        break;
    case HairFamily::Bob:
    case HairFamily::LongStraight:
    case HairFamily::LongWavy:
    case HairFamily::Ponytail:
    case HairFamily::Pigtails:
        c.FillEllipseRot(headCx, crownY - 0.008F, headRx * 1.04F, 0.122F, 0.0F, hair, 1.0F, hairDark, 0.22F);
        // Clean fringe across forehead.
        c.FillRoundedRect(headCx - headRx * 0.92F, crownY - 0.012F,
                          headCx + headRx * 0.92F, crownY + 0.088F, 0.052F, hair);
        c.FillEllipseRot(headCx - headRx * 0.94F, headCy - 0.01F, 0.056F, 0.165F, 0.04F, hair);
        c.FillEllipseRot(headCx + headRx * 0.94F, headCy - 0.01F, 0.056F, 0.165F, -0.04F, hair);
        c.StrokeQuadCurve(headCx - 0.12F, crownY - 0.030F, headCx, crownY - 0.064F,
                          headCx + 0.12F, crownY - 0.030F, 0.010F, hairHi, 0.40F);
        break;
    case HairFamily::ClassicShort:
    default:
        c.FillEllipseRot(headCx, crownY - 0.012F, headRx * 1.04F, 0.120F, 0.0F, hair, 1.0F, hairDark, 0.24F);
        c.FillEllipseRot(headCx - 0.08F, crownY + 0.040F, 0.112F, 0.064F, -0.18F, hair);
        c.FillEllipseRot(headCx + 0.08F, crownY + 0.040F, 0.112F, 0.064F, 0.18F, hair);
        c.FillEllipseRot(headCx - headRx * 0.94F, headCy - 0.055F, 0.046F, 0.105F, 0.06F, hair);
        c.FillEllipseRot(headCx + headRx * 0.94F, headCy - 0.055F, 0.046F, 0.105F, -0.06F, hair);
        c.StrokeQuadCurve(headCx - 0.11F, crownY - 0.036F, headCx, crownY - 0.068F,
                          headCx + 0.11F, crownY - 0.036F, 0.009F, hairHi, 0.36F);
        break;
    }

    // 14. Glasses (drawn over eyes & hair edges).
    if (spec.GlassesStyle != 0U) {
        const float glY = headCy - 0.085F + static_cast<float>(std::clamp<int>(spec.GlassesPosY, 0, 20)) * 0.0085F;
        const float glScale = 0.84F + static_cast<float>(std::min<uint8_t>(spec.GlassesSize, 7U)) * 0.055F;
        const float lensW = 0.078F * glScale;
        const float lensH = 0.060F * glScale;
        const float lensCx = 0.108F * std::max(0.95F, glScale * 0.96F);
        const bool isRound = (spec.GlassesStyle == 3U || spec.GlassesStyle == 7U ||
                              spec.GlassesStyle == 14U || spec.GlassesStyle == 16U);
        const bool isSunglasses = (spec.GlassesStyle == 4U || spec.GlassesStyle == 5U ||
                                   spec.GlassesStyle == 6U || spec.GlassesStyle == 13U ||
                                   spec.GlassesStyle == 15U);
        const MiiRgb tint = isSunglasses ? ScaleRgb(spec.Glasses, 0.35F) : MiiRgb{230, 242, 255};
        const float tintAlpha = isSunglasses ? 0.78F : 0.18F;
        for (int side = -1; side <= 1; side += 2) {
            const float gx = headCx + static_cast<float>(side) * lensCx;
            if (isRound) {
                const float rr = std::max(lensW, lensH) * 0.92F;
                c.FillEllipseRot(gx, glY, rr, rr, 0.0F, tint, tintAlpha);
                c.StrokeEllipseRot(gx, glY, rr, rr, 0.0F, 0.015F, spec.Glasses);
            } else {
                c.FillRoundedRect(gx - lensW, glY - lensH, gx + lensW, glY + lensH, 0.022F, tint, tintAlpha);
                c.StrokeRoundedRect(gx - lensW, glY - lensH, gx + lensW, glY + lensH, 0.022F, 0.015F, spec.Glasses);
            }
        }
        // Bridge connecting the two lenses.
        c.FillCapsule(headCx - lensCx + lensW * 0.85F, glY - lensH * 0.18F,
                      headCx + lensCx - lensW * 0.85F, glY - lensH * 0.18F,
                      0.0085F, spec.Glasses);
    }
}

} // namespace MiiPortraitDetail

[[nodiscard]] inline MiiPortraitSpec DecodeMiiPortraitFromSwitch(const SwitchCharInfoRaw& info) noexcept {
    using namespace MiiPortraitDetail;
    MiiPortraitSpec s{};
    s.Skin = info.FaceColour < kSwitchSkinPalette.size() ? kSwitchSkinPalette[info.FaceColour] : kSwitchSkinPalette[0];
    s.Hair = SwitchCommonColor(info.HairColour);
    s.Eye = SwitchCommonColor(info.EyeColour);
    s.Eyebrow = SwitchCommonColor(info.EyebrowColour);
    s.Mouth = SwitchCommonColor(info.MouthColour);
    s.FacialHair = SwitchCommonColor(info.FacialHairColour);
    s.Glasses = SwitchCommonColor(info.GlassesColour);
    s.Shirt = kShirtPalette[info.FavouriteColour % kShirtPalette.size()];

    s.Gender = info.Gender & 1U;
    s.FaceShape = info.FaceShape;
    s.Wrinkles = info.Wrinkles;
    s.Makeup = info.Makeup;
    s.HairStyle = info.HairStyle;
    s.HairFlip = info.HairFlip & 1U;

    s.EyeStyle = info.EyeStyle;
    s.EyeSize = info.EyeSize;
    s.EyeAspect = info.EyeAspect;
    s.EyeAngle = info.EyeAngle;
    s.EyePosX = info.EyePosX;
    s.EyePosY = info.EyePosY;

    s.EyebrowStyle = info.EyebrowStyle;
    s.EyebrowSize = info.EyebrowSize;
    s.EyebrowAspect = info.EyebrowAspect;
    s.EyebrowAngle = info.EyebrowAngle;
    s.EyebrowPosX = info.EyebrowPosX;
    s.EyebrowPosY = static_cast<uint8_t>(std::min<uint32_t>(static_cast<uint32_t>(info.EyebrowPosY) + 3U, 18U));

    s.NoseStyle = info.NoseStyle;
    s.NoseSize = info.NoseSize;
    s.NosePosY = info.NosePosY;

    s.MouthStyle = info.MouthStyle;
    s.MouthSize = info.MouthSize;
    s.MouthAspect = info.MouthAspect;
    s.MouthPosY = info.MouthPosY;

    s.BeardStyle = info.BeardStyle;
    s.MustacheStyle = info.MustacheStyle;
    s.MustacheSize = info.MustacheSize;
    s.MustachePosY = info.MustachePosY;

    s.GlassesStyle = info.GlassesStyle;
    s.GlassesSize = info.GlassesSize;
    s.GlassesPosY = info.GlassesPosY;

    s.HasMole = info.HasMole & 1U;
    s.MoleSize = info.MoleSize;
    s.MolePosX = info.MolePosX;
    s.MolePosY = info.MolePosY;
    return s;
}

[[nodiscard]] inline MiiPortraitSpec DecodeMiiPortraitFromCfsd(std::span<const uint8_t> cfsd) noexcept {
    using namespace MiiPortraitDetail;
    MiiPortraitSpec s{};
    if (cfsd.size() < 0x48U) return s;

    const auto u16 = [&](size_t off) noexcept -> uint16_t {
        return static_cast<uint16_t>(static_cast<uint16_t>(cfsd[off]) |
                                     (static_cast<uint16_t>(cfsd[off + 1U]) << 8U));
    };
    const auto u32 = [&](size_t off) noexcept -> uint32_t {
        return static_cast<uint32_t>(u16(off)) | (static_cast<uint32_t>(u16(off + 2U)) << 16U);
    };

    const uint16_t details = u16(0x18U);
    s.Gender = static_cast<uint8_t>(details & 1U);
    s.Shirt = kShirtPalette[((details >> 10U) & 0x0FU) % kShirtPalette.size()];

    s.FaceShape = static_cast<uint8_t>((cfsd[0x30U] >> 1U) & 0x0FU);
    const uint8_t faceCol = static_cast<uint8_t>((cfsd[0x30U] >> 5U) & 0x07U);
    s.Skin = kVer3SkinPalette[faceCol < kVer3SkinPalette.size() ? faceCol : 0U];
    s.Wrinkles = static_cast<uint8_t>(cfsd[0x31U] & 0x0FU);
    s.Makeup = static_cast<uint8_t>((cfsd[0x31U] >> 4U) & 0x0FU);

    s.HairStyle = cfsd[0x32U];
    const uint8_t hairCol = static_cast<uint8_t>(cfsd[0x33U] & 0x07U);
    s.Hair = kVer3HairPalette[hairCol < kVer3HairPalette.size() ? hairCol : 0U];
    s.HairFlip = static_cast<uint8_t>((cfsd[0x33U] >> 3U) & 1U);

    const uint32_t eye = u32(0x34U);
    s.EyeStyle = static_cast<uint8_t>(eye & 0x3FU);
    const uint8_t eyeCol = static_cast<uint8_t>((eye >> 6U) & 0x07U);
    s.Eye = kVer3EyePalette[eyeCol < kVer3EyePalette.size() ? eyeCol : 0U];
    s.EyeSize = static_cast<uint8_t>((eye >> 9U) & 0x0FU);
    s.EyeAspect = static_cast<uint8_t>((eye >> 13U) & 0x07U);
    s.EyeAngle = static_cast<uint8_t>((eye >> 16U) & 0x1FU);
    s.EyePosX = static_cast<uint8_t>((eye >> 21U) & 0x0FU);
    s.EyePosY = static_cast<uint8_t>((eye >> 25U) & 0x1FU);

    const uint32_t brow = u32(0x38U);
    s.EyebrowStyle = static_cast<uint8_t>(brow & 0x1FU);
    const uint8_t browCol = static_cast<uint8_t>((brow >> 5U) & 0x07U);
    s.Eyebrow = kVer3HairPalette[browCol < kVer3HairPalette.size() ? browCol : 0U];
    s.EyebrowSize = static_cast<uint8_t>((brow >> 8U) & 0x0FU);
    s.EyebrowAspect = static_cast<uint8_t>((brow >> 12U) & 0x07U);
    s.EyebrowAngle = static_cast<uint8_t>((brow >> 16U) & 0x0FU);
    s.EyebrowPosX = static_cast<uint8_t>((brow >> 21U) & 0x0FU);
    s.EyebrowPosY = static_cast<uint8_t>((brow >> 25U) & 0x1FU);

    const uint16_t nose = u16(0x3CU);
    s.NoseStyle = static_cast<uint8_t>(nose & 0x1FU);
    s.NoseSize = static_cast<uint8_t>((nose >> 5U) & 0x0FU);
    s.NosePosY = static_cast<uint8_t>((nose >> 9U) & 0x1FU);

    const uint16_t mouth = u16(0x3EU);
    s.MouthStyle = static_cast<uint8_t>(mouth & 0x3FU);
    const uint8_t mouthCol = static_cast<uint8_t>((mouth >> 6U) & 0x07U);
    s.Mouth = kVer3MouthPalette[mouthCol < kVer3MouthPalette.size() ? mouthCol : 0U];
    s.MouthSize = static_cast<uint8_t>((mouth >> 9U) & 0x0FU);
    s.MouthAspect = static_cast<uint8_t>((mouth >> 13U) & 0x07U);

    const uint16_t must = u16(0x40U);
    s.MouthPosY = static_cast<uint8_t>(must & 0x1FU);
    s.MustacheStyle = static_cast<uint8_t>((must >> 5U) & 0x07U);

    const uint16_t beard = u16(0x42U);
    s.BeardStyle = static_cast<uint8_t>(beard & 0x07U);
    const uint8_t beardCol = static_cast<uint8_t>((beard >> 3U) & 0x07U);
    s.FacialHair = kVer3HairPalette[beardCol < kVer3HairPalette.size() ? beardCol : 0U];
    s.MustacheSize = static_cast<uint8_t>((beard >> 6U) & 0x0FU);
    s.MustachePosY = static_cast<uint8_t>((beard >> 10U) & 0x1FU);

    const uint16_t glass = u16(0x44U);
    s.GlassesStyle = static_cast<uint8_t>(glass & 0x0FU);
    const uint8_t glassCol = static_cast<uint8_t>((glass >> 4U) & 0x07U);
    s.Glasses = kVer3GlassPalette[glassCol < kVer3GlassPalette.size() ? glassCol : 0U];
    s.GlassesSize = static_cast<uint8_t>((glass >> 7U) & 0x0FU);
    s.GlassesPosY = static_cast<uint8_t>((glass >> 11U) & 0x1FU);

    const uint16_t mole = u16(0x46U);
    s.HasMole = static_cast<uint8_t>(mole & 1U);
    s.MoleSize = static_cast<uint8_t>((mole >> 1U) & 0x0FU);
    s.MolePosX = static_cast<uint8_t>((mole >> 5U) & 0x1FU);
    s.MolePosY = static_cast<uint8_t>((mole >> 10U) & 0x1FU);
    return s;
}

inline void RenderMiiPortraitRgba8(const MiiPortraitSpec& spec,
                                   uint32_t size,
                                   bool transparentBg,
                                   std::vector<uint8_t>& outRgba8,
                                   MiiRgb bgColor = {244, 245, 248},
                                   bool flipY = false) {
    if (size == 0U) {
        outRgba8.clear();
        return;
    }
    MiiPortraitDetail::Rgba8Canvas canvas{size, &outRgba8};
    canvas.Clear(transparentBg ? MiiRgb{0, 0, 0} : bgColor, transparentBg ? 0U : 255U);
    MiiPortraitDetail::RenderMiiPortraitOnCanvas(canvas, spec, /*compactBust=*/transparentBg);
    if (flipY && size > 1U) {
        const size_t rowBytes = static_cast<size_t>(size) * 4U;
        std::vector<uint8_t> tmp(rowBytes);
        for (uint32_t y = 0U; y < size / 2U; ++y) {
            uint8_t* top = outRgba8.data() + static_cast<size_t>(y) * rowBytes;
            uint8_t* bot = outRgba8.data() + static_cast<size_t>(size - 1U - y) * rowBytes;
            std::memcpy(tmp.data(), top, rowBytes);
            std::memcpy(top, bot, rowBytes);
            std::memcpy(bot, tmp.data(), rowBytes);
        }
    }
}

} // namespace StarboardCtr
