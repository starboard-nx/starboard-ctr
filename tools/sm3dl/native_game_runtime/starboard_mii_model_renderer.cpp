#include "starboard_mii_model_renderer.h"
#include "starboard_title_hooks.h"

#include "astc.h"
#include "bcn.h"
#include "fp16.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#if defined(__SWITCH__)
#include <dirent.h>
#include <sys/stat.h>
#include <switch.h>
#endif

namespace StarboardCtr {
namespace {

// ---------------------------------------------------------------------------
// Nintendo Switch MiiModel linear colour tables (100 common, 100 upper-lip,
// 10 faceline skin tones, 12 favourite shirt/hat colours).
// ---------------------------------------------------------------------------
struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct Vec4 {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float a = 0.0f;
};

constexpr Vec3 kCommonColorLinear[100] = {
    {0.02624122f, 0.02121902f, 0.02121902f}, {0.05126946f, 0.01444384f, 0.00518152f},
    {0.10702320f, 0.00913407f, 0.00303527f}, {0.20155630f, 0.04231142f, 0.00699541f},
    {0.18782080f, 0.18782080f, 0.21586050f}, {0.07618541f, 0.04817184f, 0.00518152f},
    {0.24620140f, 0.09758739f, 0.00913407f}, {0.63075720f, 0.35153270f, 0.06847817f},
    {0.00000000f, 0.00000000f, 0.00000000f}, {0.14995990f, 0.16202940f, 0.16202940f},
    {0.13286830f, 0.04518623f, 0.02518688f}, {0.11697070f, 0.11193250f, 0.02955684f},
    {0.06124610f, 0.08865561f, 0.39157260f}, {0.03954626f, 0.16202940f, 0.09758739f},
    {0.11697070f, 0.03954626f, 0.00518152f}, {0.39157260f, 0.00518152f, 0.00242822f},
    {0.01444384f, 0.02955684f, 0.13843170f}, {0.39157260f, 0.11697070f, 0.00000000f},
    {0.18782080f, 0.16202940f, 0.13843170f}, {0.68668550f, 0.08437625f, 0.00242822f},
    {0.87136720f, 0.00367651f, 0.00242822f}, {0.91309890f, 0.06480330f, 0.06480330f},
    {0.87136720f, 0.32314330f, 0.17464740f}, {0.26225080f, 0.08021983f, 0.05126946f},
    {0.23074010f, 0.01938238f, 0.01938238f}, {1.00000000f, 0.17144110f, 0.13286830f},
    {1.00000000f, 0.38132610f, 0.38132610f}, {1.00000000f, 0.52711520f, 0.49102090f},
    {0.17144110f, 0.02732090f, 0.04373505f}, {0.31854680f, 0.01370210f, 0.04666509f},
    {0.25415210f, 0.00856813f, 0.04817184f}, {0.46207710f, 0.04817184f, 0.05448031f},
    {0.57112500f, 0.01298304f, 0.09305902f}, {0.43415370f, 0.08650047f, 0.21952620f},
    {0.57112500f, 0.08865561f, 0.15592650f}, {0.95597360f, 0.17788850f, 0.30946900f},
    {0.97344540f, 0.41254280f, 0.58407850f}, {1.00000000f, 0.58407850f, 0.68668550f},
    {0.03071345f, 0.01161226f, 0.05126946f}, {0.03820438f, 0.02121902f, 0.04666509f},
    {0.07227188f, 0.00913407f, 0.07421357f}, {0.15896090f, 0.05448031f, 0.45078580f},
    {0.23455070f, 0.10702320f, 0.47932030f}, {0.52711520f, 0.22696590f, 0.60382740f},
    {0.39157260f, 0.29177070f, 0.58407850f}, {0.55834050f, 0.41254280f, 0.79129800f},
    {0.85499280f, 0.51491790f, 0.95597360f}, {0.64447990f, 0.55834050f, 0.84687350f},
    {0.00972123f, 0.01370210f, 0.05126946f}, {0.00604884f, 0.04970660f, 0.13286830f},
    {0.02315337f, 0.22322810f, 0.65837500f}, {0.09530749f, 0.45641110f, 0.88792340f},
    {0.19461790f, 0.55834050f, 0.73046090f}, {0.25015840f, 0.38132610f, 0.95597360f},
    {0.23074010f, 0.50888140f, 0.95597360f}, {0.35640020f, 0.76815120f, 1.00000000f},
    {0.00334654f, 0.02732090f, 0.03688948f}, {0.00030353f, 0.04666509f, 0.04373505f},
    {0.00402472f, 0.07818746f, 0.09989879f}, {0.01680740f, 0.13286830f, 0.12477180f},
    {0.02955684f, 0.20863690f, 0.26225080f}, {0.07818746f, 0.42326780f, 0.43415370f},
    {0.19461790f, 0.55201150f, 0.34191460f}, {0.21223080f, 0.65837500f, 0.52711520f},
    {0.24228120f, 0.78353800f, 0.46778390f}, {0.00303527f, 0.06847817f, 0.03560133f},
    {0.05612849f, 0.19461790f, 0.00000000f}, {0.00060706f, 0.17788850f, 0.12213880f},
    {0.03688948f, 0.31854680f, 0.16202940f}, {0.07036012f, 0.41788510f, 0.01032982f},
    {0.28744100f, 0.52099570f, 0.00303527f}, {0.12477180f, 0.57112500f, 0.24620140f},
    {0.34191460f, 0.74540430f, 0.05448031f}, {0.30498740f, 0.73046090f, 0.20863690f},
    {0.49693320f, 0.88792340f, 0.40197780f}, {0.31854680f, 0.29177070f, 0.02415765f},
    {0.38132610f, 0.30054390f, 0.12477180f}, {0.60382740f, 0.52711520f, 0.04091523f},
    {0.60382740f, 0.48515000f, 0.24228120f}, {0.69387190f, 0.60382740f, 0.22322810f},
    {0.66538750f, 0.69387190f, 0.15896090f}, {0.66538750f, 0.79129800f, 0.22696590f},
    {0.68668550f, 0.95597360f, 0.33716370f}, {0.20507880f, 0.05951127f, 0.00000000f},
    {0.79129800f, 0.49693320f, 0.19461790f}, {0.99110230f, 0.76052470f, 0.06847817f},
    {0.95597360f, 0.73046090f, 0.22322810f}, {0.93011110f, 0.82278600f, 0.33245170f},
    {0.95597360f, 0.93868600f, 0.32777820f}, {0.38132610f, 0.07421357f, 0.01298304f},
    {1.00000000f, 0.30498740f, 0.00402472f}, {0.63759710f, 0.32777820f, 0.14126340f},
    {1.00000000f, 0.44520130f, 0.13286830f}, {1.00000000f, 0.53947970f, 0.26225080f},
    {0.78353800f, 0.62396060f, 0.43965730f}, {0.05286067f, 0.05286067f, 0.05286067f},
    {0.32777820f, 0.32777820f, 0.32777820f}, {0.51491790f, 0.51491790f, 0.51491790f},
    {0.71569360f, 0.67954270f, 0.61049560f}, {1.00000000f, 1.00000000f, 1.00000000f},
};

constexpr Vec3 kUpperLipColorLinear[100] = {
    {0.00856813f, 0.00699541f, 0.00699541f}, {0.01444384f, 0.00518152f, 0.00242822f},
    {0.02732090f, 0.00367651f, 0.00151764f}, {0.06847817f, 0.01680740f, 0.00367651f},
    {0.08865561f, 0.08865561f, 0.10224170f}, {0.02028857f, 0.01370210f, 0.00242822f},
    {0.08437625f, 0.03560133f, 0.00439145f}, {0.43965730f, 0.21586050f, 0.02121902f},
    {0.00000000f, 0.00000000f, 0.00000000f}, {0.07227188f, 0.07618541f, 0.07618541f},
    {0.03310477f, 0.01298304f, 0.00802321f}, {0.04231142f, 0.03954626f, 0.01228649f},
    {0.02315337f, 0.03189605f, 0.13013650f}, {0.02028857f, 0.07618541f, 0.04817184f},
    {0.02955684f, 0.01161226f, 0.00242822f}, {0.13013650f, 0.00303527f, 0.00151764f},
    {0.00518152f, 0.00913407f, 0.03433982f}, {0.18116420f, 0.05612849f, 0.00000000f},
    {0.08865561f, 0.07618541f, 0.06662599f}, {0.22322810f, 0.02955684f, 0.00913407f},
    {0.18782080f, 0.00367651f, 0.00367651f}, {0.24620140f, 0.01444384f, 0.02121902f},
    {0.71569360f, 0.18782080f, 0.08021983f}, {0.06124610f, 0.01298304f, 0.00303527f},
    {0.07818746f, 0.00856813f, 0.00856813f}, {0.31854680f, 0.05951127f, 0.04666509f},
    {0.79129800f, 0.23455070f, 0.23455070f}, {0.79129800f, 0.35640020f, 0.32777820f},
    {0.05951127f, 0.01161226f, 0.01680740f}, {0.10702320f, 0.00651210f, 0.01850023f},
    {0.08650047f, 0.00439145f, 0.01850023f}, {0.15292620f, 0.01850023f, 0.02121902f},
    {0.18447500f, 0.00604884f, 0.03433982f}, {0.14412850f, 0.03189605f, 0.07421357f},
    {0.18447500f, 0.03189605f, 0.05448031f}, {0.42869060f, 0.08437625f, 0.14412850f},
    {0.76815120f, 0.26225080f, 0.41254280f}, {0.79129800f, 0.40724040f, 0.49693320f},
    {0.00972123f, 0.00439145f, 0.01444384f}, {0.01161226f, 0.00699541f, 0.01370210f},
    {0.01938238f, 0.00367651f, 0.02028857f}, {0.05612849f, 0.02121902f, 0.14702730f},
    {0.08021983f, 0.03820438f, 0.15592650f}, {0.23839760f, 0.10702320f, 0.27467740f},
    {0.18116420f, 0.13563340f, 0.26635570f}, {0.40724040f, 0.27889430f, 0.62396060f},
    {0.65837500f, 0.35153270f, 0.75294240f}, {0.47932030f, 0.40197780f, 0.66538750f},
    {0.00402472f, 0.00518152f, 0.01444384f}, {0.00273175f, 0.01444384f, 0.03310477f},
    {0.01228649f, 0.10461650f, 0.29613830f}, {0.03189605f, 0.30946900f, 0.70110210f},
    {0.10702320f, 0.41788510f, 0.57758060f}, {0.13563340f, 0.23839760f, 0.75294240f},
    {0.12213880f, 0.34670420f, 0.75294240f}, {0.21586050f, 0.57112500f, 0.79129800f},
    {0.00182117f, 0.00856813f, 0.01096010f}, {0.00030353f, 0.01370210f, 0.01298304f},
    {0.00212469f, 0.02121902f, 0.02624122f}, {0.00913407f, 0.06301002f, 0.05951127f},
    {0.01599631f, 0.09758739f, 0.12213880f}, {0.02955684f, 0.25818300f, 0.26635570f},
    {0.11697070f, 0.43415370f, 0.24228120f}, {0.12477180f, 0.52099570f, 0.39675530f},
    {0.14126340f, 0.61720680f, 0.32777820f}, {0.00151764f, 0.01850023f, 0.01096010f},
    {0.02121902f, 0.06662599f, 0.00000000f}, {0.00030353f, 0.06124610f, 0.04373505f},
    {0.01938238f, 0.14702730f, 0.07618541f}, {0.02518688f, 0.25415210f, 0.00000000f},
    {0.15592650f, 0.31854680f, 0.00000000f}, {0.06301002f, 0.45078580f, 0.15896090f},
    {0.22322810f, 0.59061890f, 0.01370210f}, {0.19461790f, 0.57758060f, 0.11697070f},
    {0.34191460f, 0.70110210f, 0.26225080f}, {0.14702730f, 0.13563340f, 0.01298304f},
    {0.17464740f, 0.13843170f, 0.05951127f}, {0.36625270f, 0.31398880f, 0.00802321f},
    {0.47932030f, 0.36625270f, 0.15292620f}, {0.54572450f, 0.46207710f, 0.13013650f},
    {0.52099570f, 0.54572450f, 0.08228273f}, {0.50888140f, 0.62396060f, 0.12743770f},
    {0.50288660f, 0.75294240f, 0.20507880f}, {0.07036012f, 0.02217390f, 0.00000000f},
    {0.62396060f, 0.35640020f, 0.10224170f}, {0.78353800f, 0.56471160f, 0.01599631f},
    {0.75294240f, 0.54572450f, 0.11443540f}, {0.73046090f, 0.63075720f, 0.20155630f},
    {0.75294240f, 0.73791060f, 0.19461790f}, {0.12743770f, 0.02732090f, 0.00604884f},
    {0.60382740f, 0.18782080f, 0.00303527f}, {0.50288660f, 0.22322810f, 0.07227188f},
    {0.79129800f, 0.28744100f, 0.05126946f}, {0.79129800f, 0.37123770f, 0.14126340f},
    {0.61720680f, 0.46778390f, 0.30498740f}, {0.01520852f, 0.01520852f, 0.01520852f},
    {0.20155630f, 0.20155630f, 0.20155630f}, {0.40724040f, 0.40724040f, 0.40724040f},
    {0.56471160f, 0.53327660f, 0.46778390f}, {0.69387190f, 0.69387190f, 0.69387190f},
};

constexpr Vec3 kFacelineColorLinear[10] = {
    {1.00000000f, 0.65140570f, 0.41788510f}, {1.00000000f, 0.46778390f, 0.14702730f},
    {0.73046090f, 0.19120180f, 0.05448031f}, {1.00000000f, 0.40197780f, 0.26225080f},
    {0.41788510f, 0.08228273f, 0.02217390f}, {0.12477180f, 0.02518688f, 0.00913407f},
    {1.00000000f, 0.51491790f, 0.37626220f}, {1.00000000f, 0.55834050f, 0.27467740f},
    {0.26225080f, 0.04518623f, 0.01680740f}, {0.04518623f, 0.02624122f, 0.01680740f},
};

constexpr Vec3 kFavoriteColorLinear[12] = {
    {0.64447987f, 0.01298304f, 0.00699541f}, {1.00000000f, 0.15592650f, 0.00972123f},
    {1.00000000f, 0.68668550f, 0.01444384f}, {0.18782081f, 0.64447987f, 0.01444384f},
    {0.00000000f, 0.18782081f, 0.02955684f}, {0.00303527f, 0.06480330f, 0.45641109f},
    {0.04518623f, 0.40197781f, 0.73046088f}, {0.91309887f, 0.10224170f, 0.20507880f},
    {0.17144109f, 0.02121902f, 0.41788509f}, {0.06480330f, 0.03954626f, 0.00913407f},
    {0.74540430f, 0.74540430f, 0.74540430f}, {0.00913407f, 0.00913407f, 0.00699541f},
};

constexpr Vec3 kBlackLinear{0.0f, 0.0f, 0.0f};
constexpr Vec3 kWhiteLinear{1.0f, 1.0f, 1.0f};
constexpr Vec3 kMoleLinear{0.00604884f, 0.00477695f, 0.00477695f};

// ---------------------------------------------------------------------------
// NFSR (ShapeMid.dat) and NFTR (NXTextureMidSRGB.dat) binary headers.
// ---------------------------------------------------------------------------
#pragma pack(push, 1)
struct ResourceCommonAttribute {
    uint32_t Offset;
    uint32_t Size;
    uint32_t SizeCompressed;
    uint8_t CompressionLevel;
    uint8_t MemoryLevel;
    uint16_t Pad;
};
static_assert(sizeof(ResourceCommonAttribute) == 0x10U);

struct ResourceShapeAttribute {
    uint32_t AttrOffset[5];
    uint32_t AttrSize[5];
    uint32_t IndexOffset;
    uint32_t IndexSize;
    float BoundingBox[2][3];
};
static_assert(sizeof(ResourceShapeAttribute) == 0x48U);

struct ShapeElement {
    ResourceCommonAttribute Common;
    ResourceShapeAttribute Shape;
};
static_assert(sizeof(ShapeElement) == 0x58U);

struct ResourceShapeHairTransform {
    float FrontTranslate[3];
    float FrontRotate[3];
    float SideTranslate[3];
    float SideRotate[3];
    float TopTranslate[3];
    float TopRotate[3];
};
static_assert(sizeof(ResourceShapeHairTransform) == 0x48U);

struct ResourceShapeFacelineTransform {
    float HairTranslate[3];
    float NoseTranslate[3];
    float BeardTranslate[3];
};
static_assert(sizeof(ResourceShapeFacelineTransform) == 0x24U);

struct ResourceShapeHeader {
    char Magic[4];
    uint32_t Version;
    uint32_t FileSize;
    uint32_t MaxSize[12];
    uint32_t MaxAlignment[12];
    ShapeElement Beard[4];
    ShapeElement FaceLine[12];
    ShapeElement Mask[12];
    ShapeElement HatNormal[132];
    ShapeElement HatCap[132];
    ShapeElement ForeheadNormal[132];
    ShapeElement ForeheadCap[132];
    ShapeElement HairNormal[132];
    ShapeElement HairCap[132];
    ShapeElement Glasses[1];
    ShapeElement Nose[18];
    ShapeElement NoseLine[18];
    ResourceShapeHairTransform HairTransform[132];
    ResourceShapeFacelineTransform FaceLineTransform[12];
};
static_assert(sizeof(ResourceShapeHeader) == 0x14DD4U);

struct ResourceTextureAttribute {
    uint32_t Alignment;
    uint16_t Width;
    uint16_t Height;
    uint8_t Format; // 0=R8, 1=RG8, 2=RGBA8, 3=BC4, 4=BC5, 5=BC7, 6=ASTC4x4
    uint8_t MipCount;
    uint8_t TileMode; // 0=Optimal (Tegra block-linear), 1=Linear
    uint8_t Pad;
};
static_assert(sizeof(ResourceTextureAttribute) == 0x0CU);

struct TextureElement {
    ResourceCommonAttribute Common;
    ResourceTextureAttribute Texture;
};
static_assert(sizeof(TextureElement) == 0x1CU);

struct ResourceTextureHeader {
    char Magic[4];
    uint32_t Version;
    uint32_t FileSize;
    uint32_t MaxSize[11];
    uint32_t MaxAlignment[11];
    TextureElement Hat[132];
    TextureElement Eye[62];
    TextureElement Eyebrow[24];
    TextureElement Beard[2];
    TextureElement Wrinkle[12];
    TextureElement Makeup[12];
    TextureElement Glass[20];
    TextureElement Mole[2];
    TextureElement Mouth[37];
    TextureElement Mustache[6];
    TextureElement NoseLine[18];
};
static_assert(sizeof(ResourceTextureHeader) == 0x2428U);
#pragma pack(pop)

// ---------------------------------------------------------------------------
// Math & colour helpers.
// ---------------------------------------------------------------------------
constexpr float kPi = 3.14159265358979323846f;

inline float Clamp01(float v) noexcept {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

inline float SrgbByteToLinear(uint8_t b) noexcept {
    const float s = static_cast<float>(b) * (1.0f / 255.0f);
    return s <= 0.04045f ? (s / 12.92f) : std::pow((s + 0.055f) / 1.055f, 2.4f);
}

inline uint8_t LinearToSrgbByte(float c) noexcept {
    c = Clamp01(c);
    const float s = c <= 0.0031308f ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    const int iv = static_cast<int>(std::lround(Clamp01(s) * 255.0f));
    return static_cast<uint8_t>(std::clamp(iv, 0, 255));
}

inline Vec3 Normalize(Vec3 v) noexcept {
    const float lenSq = v.x * v.x + v.y * v.y + v.z * v.z;
    if (lenSq <= 1e-12f) return {0.0f, 0.0f, 1.0f};
    const float inv = 1.0f / std::sqrt(lenSq);
    return {v.x * inv, v.y * inv, v.z * inv};
}

inline float Dot(Vec3 a, Vec3 b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 UnpackSnorm10_10_10_2(uint32_t packed) noexcept {
    const int32_t nx = static_cast<int32_t>(packed << 22U) >> 22;
    const int32_t ny = static_cast<int32_t>(packed << 12U) >> 22;
    const int32_t nz = static_cast<int32_t>(packed << 2U) >> 22;
    return {
        static_cast<float>(nx) / 511.0f,
        static_cast<float>(ny) / 511.0f,
        static_cast<float>(nz) / 511.0f,
    };
}

inline float MirrorRepeat(float t) noexcept {
    const float f = std::floor(t);
    const int i = static_cast<int>(f);
    const float frac = t - f;
    return (i & 1) != 0 ? (1.0f - frac) : frac;
}

inline uint32_t DivRoundUp(uint32_t n, uint32_t d) noexcept {
    return (n + d - 1U) / d;
}

inline uint32_t GobOffset(uint32_t x, uint32_t y) noexcept {
    return ((x % 64U) / 32U) * 256U + ((y % 8U) / 2U) * 64U + ((x % 32U) / 16U) * 32U +
           (y % 2U) * 16U + (x % 16U);
}

bool DeswizzleWithBlockHeight(uint32_t widthUnits,
                              uint32_t heightUnits,
                              uint32_t bytesPerUnit,
                              uint32_t blockHeight,
                              std::span<const uint8_t> src,
                              std::vector<uint8_t>& outLinear) {
    constexpr uint32_t kGobW = 64U;
    constexpr uint32_t kGobH = 8U;
    constexpr uint32_t kGobSize = 512U;

    const uint32_t rowBytes = widthUnits * bytesPerUnit;
    const uint32_t widthInGobs = DivRoundUp(rowBytes, kGobW);
    const uint32_t blockHeightInRows = kGobH * blockHeight;
    const uint32_t heightInBlocks = DivRoundUp(heightUnits, blockHeightInRows);
    const uint32_t blockSizeInBytes = kGobSize * blockHeight;
    const size_t expectedSwizzled =
        static_cast<size_t>(widthInGobs) * heightInBlocks * blockHeight * kGobSize;
    if (src.size() < expectedSwizzled) {
        return false;
    }

    outLinear.assign(static_cast<size_t>(rowBytes) * heightUnits, 0U);
    for (uint32_t y0 = 0U; y0 < heightUnits; y0 += kGobH) {
        const uint32_t blockY = y0 / blockHeightInRows;
        const uint32_t blockInnerRow = (y0 % blockHeightInRows) / kGobH;
        const size_t offsetY = static_cast<size_t>(blockY) * blockSizeInBytes * widthInGobs +
                               static_cast<size_t>(blockInnerRow) * kGobSize;
        for (uint32_t x0 = 0U; x0 < rowBytes; x0 += kGobW) {
            const uint32_t blockX = x0 / kGobW;
            const size_t gobAddr = offsetY + static_cast<size_t>(blockX) * blockSizeInBytes;
            for (uint32_t y = 0U; y < kGobH && (y0 + y) < heightUnits; ++y) {
                const size_t dstRow = static_cast<size_t>(y0 + y) * rowBytes + x0;
                for (uint32_t x = 0U; x < kGobW && (x0 + x) < rowBytes; ++x) {
                    const size_t srcOff = gobAddr + GobOffset(x, y);
                    if (srcOff < src.size()) {
                        outLinear[dstRow + x] = src[srcOff];
                    }
                }
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Archive loader (mounts Switch `0x0100000000000802` or reads test dir).
// ---------------------------------------------------------------------------
std::string LowerAscii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

bool ReadFileRange(const std::string& path,
                   uint32_t offset,
                   uint32_t size,
                   std::vector<uint8_t>& out) {
    if (size == 0U || size > 32U * 1024U * 1024U) return false;
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (fp == nullptr) return false;
    if (std::fseek(fp, static_cast<long>(offset), SEEK_SET) != 0) {
        std::fclose(fp);
        return false;
    }
    out.resize(size);
    const size_t n = std::fread(out.data(), 1U, size, fp);
    std::fclose(fp);
    return n == size;
}

bool InflateRawDeflateStream(std::span<const uint8_t> src,
                             size_t startOffset,
                             size_t maxOutBytes,
                             std::vector<uint8_t>& out) {
    struct BitReader {
        const uint8_t* Data = nullptr;
        size_t Size = 0U;
        size_t Pos = 0U;
        uint32_t Buf = 0U;
        int Bits = 0;

        bool Fill(int n) noexcept {
            while (Bits < n) {
                if (Pos >= Size) return false;
                Buf |= static_cast<uint32_t>(Data[Pos++]) << Bits;
                Bits += 8;
            }
            return true;
        }
        bool ReadBits(int n, uint32_t& val) noexcept {
            if (n == 0) {
                val = 0U;
                return true;
            }
            if (!Fill(n)) return false;
            val = Buf & ((1U << n) - 1U);
            Buf >>= n;
            Bits -= n;
            return true;
        }
        void AlignToByte() noexcept {
            const int drop = Bits & 7;
            Buf >>= drop;
            Bits -= drop;
        }
        bool ReadAlignedBytes(uint8_t* dst, size_t n) noexcept {
            AlignToByte();
            while (Bits >= 8 && n > 0U) {
                *dst++ = static_cast<uint8_t>(Buf & 0xFFU);
                Buf >>= 8;
                Bits -= 8;
                --n;
            }
            if (Pos + n > Size) return false;
            if (n > 0U) {
                std::memcpy(dst, Data + Pos, n);
                Pos += n;
            }
            return true;
        }
    };

    struct HuffTable {
        uint16_t Count[16]{};
        uint16_t Symbols[288]{};

        bool Build(const uint8_t* lengths, int numSyms) noexcept {
            std::memset(Count, 0, sizeof(Count));
            for (int i = 0; i < numSyms; ++i) {
                if (lengths[i] > 15U) return false;
                if (lengths[i] > 0U) ++Count[lengths[i]];
            }
            uint16_t offs[16]{};
            uint16_t total = 0U;
            for (int len = 1; len <= 15; ++len) {
                offs[len] = total;
                total = static_cast<uint16_t>(total + Count[len]);
            }
            if (total > 288U) return false;
            for (int i = 0; i < numSyms; ++i) {
                const uint8_t l = lengths[i];
                if (l > 0U) {
                    Symbols[offs[l]++] = static_cast<uint16_t>(i);
                }
            }
            return true;
        }

        bool Decode(BitReader& br, uint16_t& sym) const noexcept {
            int code = 0;
            int first = 0;
            int index = 0;
            for (int len = 1; len <= 15; ++len) {
                uint32_t bit = 0U;
                if (!br.ReadBits(1, bit)) return false;
                code |= static_cast<int>(bit);
                const int cnt = Count[len];
                if (code - cnt < first) {
                    sym = Symbols[index + (code - first)];
                    return true;
                }
                index += cnt;
                first = (first + cnt) << 1;
                code <<= 1;
            }
            return false;
        }
    };

    static constexpr uint16_t kLenBase[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static constexpr uint8_t kLenExtra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static constexpr uint16_t kDistBase[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static constexpr uint8_t kDistExtra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    static constexpr uint8_t kCodeLenOrder[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

    if (startOffset > src.size()) return false;
    BitReader br{src.data(), src.size(), startOffset, 0U, 0};
    out.clear();

    for (;;) {
        uint32_t bfinal = 0U;
        uint32_t btype = 0U;
        if (!br.ReadBits(1, bfinal) || !br.ReadBits(2, btype)) return false;

        if (btype == 0U) {
            uint8_t hdr[4]{};
            if (!br.ReadAlignedBytes(hdr, 4U)) return false;
            const uint16_t len = static_cast<uint16_t>(hdr[0] | (static_cast<uint16_t>(hdr[1]) << 8U));
            const uint16_t nlen = static_cast<uint16_t>(hdr[2] | (static_cast<uint16_t>(hdr[3]) << 8U));
            if (static_cast<uint16_t>(len ^ 0xFFFFU) != nlen) return false;
            if (out.size() + len > maxOutBytes) return false;
            const size_t base = out.size();
            out.resize(base + len);
            if (!br.ReadAlignedBytes(out.data() + base, len)) return false;
        } else if (btype == 1U || btype == 2U) {
            HuffTable litLenTable{};
            HuffTable distTable{};
            if (btype == 1U) {
                uint8_t ll[288];
                uint8_t dl[32];
                for (int i = 0; i <= 143; ++i) ll[i] = 8U;
                for (int i = 144; i <= 255; ++i) ll[i] = 9U;
                for (int i = 256; i <= 279; ++i) ll[i] = 7U;
                for (int i = 280; i <= 287; ++i) ll[i] = 8U;
                for (int i = 0; i < 32; ++i) dl[i] = 5U;
                if (!litLenTable.Build(ll, 288) || !distTable.Build(dl, 32)) return false;
            } else {
                uint32_t hlit = 0U, hdist = 0U, hclen = 0U;
                if (!br.ReadBits(5, hlit) || !br.ReadBits(5, hdist) || !br.ReadBits(4, hclen)) {
                    return false;
                }
                const int nLit = static_cast<int>(hlit) + 257;
                const int nDist = static_cast<int>(hdist) + 1;
                const int nClen = static_cast<int>(hclen) + 4;
                if (nLit > 286 || nDist > 30) return false;
                uint8_t clenLens[19]{};
                for (int i = 0; i < nClen; ++i) {
                    uint32_t v = 0U;
                    if (!br.ReadBits(3, v)) return false;
                    clenLens[kCodeLenOrder[i]] = static_cast<uint8_t>(v);
                }
                HuffTable clenTable{};
                if (!clenTable.Build(clenLens, 19)) return false;

                uint8_t allLens[320]{};
                int idx = 0;
                const int totalLens = nLit + nDist;
                while (idx < totalLens) {
                    uint16_t sym = 0U;
                    if (!clenTable.Decode(br, sym)) return false;
                    if (sym < 16U) {
                        allLens[idx++] = static_cast<uint8_t>(sym);
                    } else if (sym == 16U) {
                        if (idx == 0) return false;
                        uint32_t rep = 0U;
                        if (!br.ReadBits(2, rep)) return false;
                        rep += 3U;
                        const uint8_t prev = allLens[idx - 1];
                        if (idx + static_cast<int>(rep) > totalLens) return false;
                        while (rep-- > 0U) allLens[idx++] = prev;
                    } else if (sym == 17U) {
                        uint32_t rep = 0U;
                        if (!br.ReadBits(3, rep)) return false;
                        rep += 3U;
                        if (idx + static_cast<int>(rep) > totalLens) return false;
                        while (rep-- > 0U) allLens[idx++] = 0U;
                    } else if (sym == 18U) {
                        uint32_t rep = 0U;
                        if (!br.ReadBits(7, rep)) return false;
                        rep += 11U;
                        if (idx + static_cast<int>(rep) > totalLens) return false;
                        while (rep-- > 0U) allLens[idx++] = 0U;
                    } else {
                        return false;
                    }
                }
                if (!litLenTable.Build(allLens, nLit) || !distTable.Build(allLens + nLit, nDist)) {
                    return false;
                }
            }

            for (;;) {
                uint16_t sym = 0U;
                if (!litLenTable.Decode(br, sym)) return false;
                if (sym < 256U) {
                    if (out.size() >= maxOutBytes) return false;
                    out.push_back(static_cast<uint8_t>(sym));
                } else if (sym == 256U) {
                    break;
                } else if (sym <= 285U) {
                    const uint32_t li = static_cast<uint32_t>(sym - 257U);
                    uint32_t extra = 0U;
                    if (!br.ReadBits(kLenExtra[li], extra)) return false;
                    const uint32_t copyLen = static_cast<uint32_t>(kLenBase[li]) + extra;

                    uint16_t dsym = 0U;
                    if (!distTable.Decode(br, dsym) || dsym >= 30U) return false;
                    uint32_t dextra = 0U;
                    if (!br.ReadBits(kDistExtra[dsym], dextra)) return false;
                    const uint32_t dist = static_cast<uint32_t>(kDistBase[dsym]) + dextra;
                    if (dist == 0U || dist > out.size() || out.size() + copyLen > maxOutBytes) {
                        return false;
                    }
                    for (uint32_t k = 0U; k < copyLen; ++k) {
                        out.push_back(out[out.size() - dist]);
                    }
                } else {
                    return false;
                }
            }
        } else {
            return false;
        }

        if (bfinal != 0U) break;
    }
    return true;
}

bool InflateResourceChunk(const std::string& path,
                          const ResourceCommonAttribute& common,
                          std::vector<uint8_t>& out) {
    if (common.Size == 0U || common.Size > 16U * 1024U * 1024U) return false;
    const uint32_t readLen = common.SizeCompressed != 0U ? common.SizeCompressed : common.Size;
    std::vector<uint8_t> compressed;
    if (!ReadFileRange(path, common.Offset, readLen, compressed)) {
        return false;
    }
    if (common.CompressionLevel == 0U && readLen == common.Size) {
        out = std::move(compressed);
        return true;
    }
    if (InflateZlibOrDeflateBytes(compressed, common.Size + 65536U, out) && !out.empty()) {
        return true;
    }
    if (compressed.size() == common.Size) {
        out = std::move(compressed);
        return true;
    }
    return false;
}

void FindDatFilesRecursive(const std::string& dirPath,
                           std::string& shapePath,
                           int& shapePriority,
                           std::string& texPath,
                           int& texPriority,
                           bool& texIsLinear,
                           int depth = 0) {
    if (depth > 4) return;
#if defined(__SWITCH__)
    DIR* dir = opendir(dirPath.c_str());
    if (dir == nullptr) return;
    while (struct dirent* ent = readdir(dir)) {
        if (ent->d_name[0] == '.') continue;
        std::string full = dirPath;
        if (!full.empty() && full.back() != '/' && full.back() != ':') {
            full.push_back('/');
        }
        full += ent->d_name;
        const std::string low = LowerAscii(ent->d_name);
        bool isDir = (ent->d_type == DT_DIR);
        if (!isDir && ent->d_type == DT_UNKNOWN) {
            struct stat st{};
            if (stat(full.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
                isDir = true;
            }
        }
        if (isDir) {
            FindDatFilesRecursive(full, shapePath, shapePriority, texPath, texPriority,
                                  texIsLinear, depth + 1);
            continue;
        }
        if (low == "shapemid.dat" && shapePriority < 2) {
            shapePath = full;
            shapePriority = 2;
        } else if (low == "shapehigh.dat" && shapePriority < 1) {
            shapePath = full;
            shapePriority = 1;
        } else if (low == "nxtexturemidsrgb.dat" && texPriority < 4) {
            texPath = full;
            texPriority = 4;
            texIsLinear = false;
        } else if (low == "nxtexturelowsrgb.dat" && texPriority < 3) {
            texPath = full;
            texPriority = 3;
            texIsLinear = false;
        } else if (low == "nxtexturemidlinear.dat" && texPriority < 2) {
            texPath = full;
            texPriority = 2;
            texIsLinear = true;
        } else if (low == "nxtexturelowlinear.dat" && texPriority < 1) {
            texPath = full;
            texPriority = 1;
            texIsLinear = true;
        }
    }
    closedir(dir);
#else
    std::error_code ec;
    if (!std::filesystem::is_directory(dirPath, ec) || ec) return;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(dirPath, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec) || ec) continue;
        const std::string low = LowerAscii(entry.path().filename().string());
        const std::string full = entry.path().string();
        if (low == "shapemid.dat" && shapePriority < 2) {
            shapePath = full;
            shapePriority = 2;
        } else if (low == "shapehigh.dat" && shapePriority < 1) {
            shapePath = full;
            shapePriority = 1;
        } else if (low == "nxtexturemidsrgb.dat" && texPriority < 4) {
            texPath = full;
            texPriority = 4;
            texIsLinear = false;
        } else if (low == "nxtexturelowsrgb.dat" && texPriority < 3) {
            texPath = full;
            texPriority = 3;
            texIsLinear = false;
        } else if (low == "nxtexturemidlinear.dat" && texPriority < 2) {
            texPath = full;
            texPriority = 2;
            texIsLinear = true;
        } else if (low == "nxtexturelowlinear.dat" && texPriority < 1) {
            texPath = full;
            texPriority = 1;
            texIsLinear = true;
        }
    }
#endif
}

struct MiiModelArchiveState {
    std::mutex Mutex;
    bool Initialised = false;
    bool Available = false;
    bool MountedRomfs = false;
    bool TexIsLinear = false;
    std::filesystem::path TestOverrideDir;
    std::string ShapePath;
    std::string TexturePath;
    ResourceShapeHeader ShapeHeader{};
    ResourceTextureHeader TextureHeader{};
};

MiiModelArchiveState& ArchiveState() noexcept {
    static MiiModelArchiveState* s = new MiiModelArchiveState();
    return *s;
}

bool TryOpenDirectoryLocked(MiiModelArchiveState& st, const std::string& root) {
    std::string shapePath;
    std::string texPath;
    int shapePrio = 0;
    int texPrio = 0;
    bool texIsLinear = false;
    FindDatFilesRecursive(root, shapePath, shapePrio, texPath, texPrio, texIsLinear);
    if (shapePath.empty() || texPath.empty()) {
        // Direct filename probe fallback (handles RomFS mounts where readdir omits entries).
        const auto probeFile = [](const std::string& p) -> bool {
            FILE* f = std::fopen(p.c_str(), "rb");
            if (f == nullptr) return false;
            std::fclose(f);
            return true;
        };
        std::string prefix = root;
        if (!prefix.empty() && prefix.back() != '/' && prefix.back() != ':') {
            prefix.push_back('/');
        }
        if (shapePath.empty()) {
            for (const char* cand : {"ShapeMid.dat", "ShapeHigh.dat"}) {
                if (probeFile(prefix + cand)) {
                    shapePath = prefix + cand;
                    break;
                }
            }
        }
        if (texPath.empty()) {
            const struct { const char* Name; bool Linear; } kTexCands[] = {
                {"NXTextureMidSRGB.dat", false},
                {"NXTextureLowSRGB.dat", false},
                {"NXTextureMidLinear.dat", true},
                {"NXTextureLowLinear.dat", true},
            };
            for (const auto& cand : kTexCands) {
                if (probeFile(prefix + cand.Name)) {
                    texPath = prefix + cand.Name;
                    texIsLinear = cand.Linear;
                    break;
                }
            }
        }
    }
    if (shapePath.empty() || texPath.empty()) return false;

    std::vector<uint8_t> shapeHdrBytes;
    std::vector<uint8_t> texHdrBytes;
    if (!ReadFileRange(shapePath, 0U, sizeof(ResourceShapeHeader), shapeHdrBytes) ||
        !ReadFileRange(texPath, 0U, sizeof(ResourceTextureHeader), texHdrBytes)) {
        return false;
    }
    if (std::memcmp(shapeHdrBytes.data(), "NFSR", 4U) != 0 ||
        std::memcmp(texHdrBytes.data(), "NFTR", 4U) != 0) {
        return false;
    }

    std::memcpy(&st.ShapeHeader, shapeHdrBytes.data(), sizeof(ResourceShapeHeader));
    std::memcpy(&st.TextureHeader, texHdrBytes.data(), sizeof(ResourceTextureHeader));
    st.ShapePath = std::move(shapePath);
    st.TexturePath = std::move(texPath);
    st.TexIsLinear = texIsLinear;
    st.Available = true;
    std::fprintf(stderr, "STARBOARD_MIIMODEL loaded shape=%s tex=%s linear=%d\n",
                 st.ShapePath.c_str(), st.TexturePath.c_str(), st.TexIsLinear ? 1 : 0);
    return true;
}

void EnsureInitialisedLocked(MiiModelArchiveState& st) {
    if (st.Initialised) return;
    st.Initialised = true;
    st.Available = false;

    if (!st.TestOverrideDir.empty()) {
        TryOpenDirectoryLocked(st, st.TestOverrideDir.string());
        return;
    }

#if defined(__SWITCH__)
    // 1. Optional SD override directory (works even without console system archives).
    if (TryOpenDirectoryLocked(st, "sdmc:/switch/starboard/miimodel")) {
        return;
    }
    // 2. Respect config/menu_system_font == '0' or config/mii_system_model == '0'
    //    (used on firmwareless emulators where OpenDataStorageByDataId aborts).
    bool systemArchiveAllowed = true;
    const auto& titleId = GetTitleHooks().Identity;
    for (const char* cfgName : {"menu_system_font", "mii_system_model"}) {
        if (FILE* f = std::fopen(titleId.SwitchConfigPath(cfgName).c_str(), "rb")) {
            const int ch = std::fgetc(f);
            std::fclose(f);
            if (ch == '0') {
                systemArchiveAllowed = false;
                break;
            }
        }
    }
    if (!systemArchiveAllowed) {
        std::fprintf(stderr, "STARBOARD_MIIMODEL skipped system archive (config disabled)\n");
        return;
    }
    // 3. Mount Horizon OS's built-in PublicData MiiModel archive (0x0100000000000802).
    if (!st.MountedRomfs) {
        const Result rc = romfsMountFromDataArchive(
            0x0100000000000802ULL, NcmStorageId_BuiltInSystem, "miimodel");
        std::fprintf(stderr, "STARBOARD_MIIMODEL romfsMountFromDataArchive rc=0x%x\n", rc);
        if (R_SUCCEEDED(rc)) {
            st.MountedRomfs = true;
        }
    }
    if (st.MountedRomfs) {
        TryOpenDirectoryLocked(st, "miimodel:/");
    }
#else
    if (const char* env = std::getenv("STARBOARD_MIIMODEL_DIR"); env != nullptr && env[0] != '\0') {
        TryOpenDirectoryLocked(st, env);
    }
#endif
}

// ---------------------------------------------------------------------------
// Decoded textures & meshes.
// ---------------------------------------------------------------------------
struct DecodedTexRgba8 {
    uint32_t Width = 0U;
    uint32_t Height = 0U;
    uint8_t Format = 0U;
    std::vector<uint8_t> Rgba; // width * height * 4, top-to-bottom
};

struct FloatImage {
    uint32_t Width = 0U;
    uint32_t Height = 0U;
    std::vector<Vec4> Pixels; // linear RGBA (or premultiplied RGBA for Mask)

    void Reset(uint32_t w, uint32_t h, Vec4 clear) {
        Width = w;
        Height = h;
        Pixels.assign(static_cast<size_t>(w) * h, clear);
    }

    Vec4 SampleBilinear(float u, float v, bool mirrorRepeat) const noexcept {
        if (Width == 0U || Height == 0U || Pixels.empty()) return {};
        if (mirrorRepeat) {
            u = MirrorRepeat(u);
            v = MirrorRepeat(v);
        } else {
            u = Clamp01(u);
            v = Clamp01(v);
        }
        const float fx = u * static_cast<float>(Width) - 0.5f;
        const float fy = v * static_cast<float>(Height) - 0.5f;
        const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, static_cast<int>(Width) - 1);
        const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, static_cast<int>(Height) - 1);
        const int x1 = std::min(x0 + 1, static_cast<int>(Width) - 1);
        const int y1 = std::min(y0 + 1, static_cast<int>(Height) - 1);
        const float tx = Clamp01(fx - static_cast<float>(x0));
        const float ty = Clamp01(fy - static_cast<float>(y0));

        const Vec4& c00 = Pixels[static_cast<size_t>(y0) * Width + x0];
        const Vec4& c10 = Pixels[static_cast<size_t>(y0) * Width + x1];
        const Vec4& c01 = Pixels[static_cast<size_t>(y1) * Width + x0];
        const Vec4& c11 = Pixels[static_cast<size_t>(y1) * Width + x1];

        const float w00 = (1.0f - tx) * (1.0f - ty);
        const float w10 = tx * (1.0f - ty);
        const float w01 = (1.0f - tx) * ty;
        const float w11 = tx * ty;
        return {
            c00.r * w00 + c10.r * w10 + c01.r * w01 + c11.r * w11,
            c00.g * w00 + c10.g * w10 + c01.g * w01 + c11.g * w11,
            c00.b * w00 + c10.b * w10 + c01.b * w01 + c11.b * w11,
            c00.a * w00 + c10.a * w10 + c01.a * w01 + c11.a * w11,
        };
    }
};

Vec4 SampleRgba8Bilinear(const DecodedTexRgba8& tex, float u, float v) noexcept {
    if (tex.Width == 0U || tex.Height == 0U || tex.Rgba.empty()) return {};
    u = Clamp01(u);
    v = Clamp01(v);
    const float fx = u * static_cast<float>(tex.Width) - 0.5f;
    const float fy = v * static_cast<float>(tex.Height) - 0.5f;
    const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, static_cast<int>(tex.Width) - 1);
    const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, static_cast<int>(tex.Height) - 1);
    const int x1 = std::min(x0 + 1, static_cast<int>(tex.Width) - 1);
    const int y1 = std::min(y0 + 1, static_cast<int>(tex.Height) - 1);
    const float tx = Clamp01(fx - static_cast<float>(x0));
    const float ty = Clamp01(fy - static_cast<float>(y0));

    const auto load = [&](int x, int y) -> Vec4 {
        const size_t idx = (static_cast<size_t>(y) * tex.Width + x) * 4U;
        return {
            static_cast<float>(tex.Rgba[idx + 0U]) * (1.0f / 255.0f),
            static_cast<float>(tex.Rgba[idx + 1U]) * (1.0f / 255.0f),
            static_cast<float>(tex.Rgba[idx + 2U]) * (1.0f / 255.0f),
            static_cast<float>(tex.Rgba[idx + 3U]) * (1.0f / 255.0f),
        };
    };
    const Vec4 c00 = load(x0, y0);
    const Vec4 c10 = load(x1, y0);
    const Vec4 c01 = load(x0, y1);
    const Vec4 c11 = load(x1, y1);
    const float w00 = (1.0f - tx) * (1.0f - ty);
    const float w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty;
    const float w11 = tx * ty;
    return {
        c00.r * w00 + c10.r * w10 + c01.r * w01 + c11.r * w11,
        c00.g * w00 + c10.g * w10 + c01.g * w01 + c11.g * w11,
        c00.b * w00 + c10.b * w10 + c01.b * w01 + c11.b * w11,
        c00.a * w00 + c10.a * w10 + c01.a * w01 + c11.a * w11,
    };
}

bool DecodeTextureElement(const std::string& texPath,
                          const TextureElement& elem,
                          DecodedTexRgba8& out) {
    out = {};
    if (elem.Common.Size == 0U || elem.Texture.Width == 0U || elem.Texture.Height == 0U) {
        return false;
    }
    if (elem.Texture.Width > 1024U || elem.Texture.Height > 1024U) return false;

    std::vector<uint8_t> raw;
    if (!InflateResourceChunk(texPath, elem.Common, raw)) return false;

    const uint32_t w = elem.Texture.Width;
    const uint32_t h = elem.Texture.Height;
    const uint8_t fmt = elem.Texture.Format;

    uint32_t blockSize = 1U;
    uint32_t bytesPerUnit = 1U;
    switch (fmt) {
        case 0U: blockSize = 1U; bytesPerUnit = 1U; break;  // R8
        case 1U: blockSize = 1U; bytesPerUnit = 2U; break;  // RG8
        case 2U: blockSize = 1U; bytesPerUnit = 4U; break;  // RGBA8
        case 3U: blockSize = 4U; bytesPerUnit = 8U; break;  // BC4
        case 4U: blockSize = 4U; bytesPerUnit = 16U; break; // BC5
        case 5U: blockSize = 4U; bytesPerUnit = 16U; break; // BC7
        case 6U: blockSize = 4U; bytesPerUnit = 16U; break; // ASTC 4x4
        default: return false;
    }

    const uint32_t unitsW = DivRoundUp(w, blockSize);
    const uint32_t unitsH = DivRoundUp(h, blockSize);
    std::vector<uint8_t> linear;
    const uint8_t* srcData = raw.data();
    size_t srcSize = raw.size();
    if (elem.Texture.TileMode == 0U) {
        if (!TegraDeswizzleBlockLinear(unitsW, unitsH, bytesPerUnit, raw, linear)) {
            return false;
        }
        srcData = linear.data();
        srcSize = linear.size();
    }

    const size_t minLinearBytes = static_cast<size_t>(unitsW) * unitsH * bytesPerUnit;
    if (srcSize < minLinearBytes) return false;

    out.Width = w;
    out.Height = h;
    out.Format = fmt;
    out.Rgba.assign(static_cast<size_t>(w) * h * 4U, 0U);

    if (fmt == 0U) {
        for (size_t i = 0U; i < static_cast<size_t>(w) * h; ++i) {
            out.Rgba[i * 4U + 0U] = srcData[i];
            out.Rgba[i * 4U + 1U] = 0U;
            out.Rgba[i * 4U + 2U] = 0U;
            out.Rgba[i * 4U + 3U] = 255U;
        }
        return true;
    }
    if (fmt == 1U) {
        for (size_t i = 0U; i < static_cast<size_t>(w) * h; ++i) {
            out.Rgba[i * 4U + 0U] = srcData[i * 2U + 0U];
            out.Rgba[i * 4U + 1U] = srcData[i * 2U + 1U];
            out.Rgba[i * 4U + 2U] = 0U;
            out.Rgba[i * 4U + 3U] = 255U;
        }
        return true;
    }
    if (fmt == 2U) {
        std::memcpy(out.Rgba.data(), srcData, static_cast<size_t>(w) * h * 4U);
        return true;
    }

    std::vector<uint32_t> bgra(static_cast<size_t>(w) * h, 0U);
    int ok = 0;
    if (fmt == 3U) {
        ok = decode_bc4(srcData, w, h, bgra.data());
    } else if (fmt == 4U) {
        ok = decode_bc5(srcData, w, h, bgra.data());
    } else if (fmt == 5U) {
        ok = decode_bc7(srcData, w, h, bgra.data());
    } else if (fmt == 6U) {
        ok = decode_astc(srcData, static_cast<long>(w), static_cast<long>(h), 4, 4, bgra.data());
    }
    if (ok == 0) return false;

    for (size_t i = 0U; i < bgra.size(); ++i) {
        const uint32_t px = bgra[i];
        out.Rgba[i * 4U + 0U] = static_cast<uint8_t>((px >> 16U) & 0xFFU);
        out.Rgba[i * 4U + 1U] = static_cast<uint8_t>((px >> 8U) & 0xFFU);
        out.Rgba[i * 4U + 2U] = static_cast<uint8_t>(px & 0xFFU);
        out.Rgba[i * 4U + 3U] = static_cast<uint8_t>((px >> 24U) & 0xFFU);
    }
    return true;
}

struct Vertex3D {
    Vec3 Pos;
    Vec3 Normal;
    float U = 0.0f;
    float V = 0.0f;
};

struct Mesh3D {
    std::vector<Vertex3D> Vertices;
    std::vector<uint16_t> Indices;
    Vec3 BaseColor{1.0f, 1.0f, 1.0f};
    const FloatImage* Texture = nullptr;
    bool IsDecal = false;        // Mask / NoseLine / Glasses
    bool Premultiplied = false;  // True for Mask texture
    bool UseSpecular = false;
    float ZBias = 0.0f;
};

bool LoadShapeMesh(const std::string& shapePath,
                   const ShapeElement& elem,
                   Vec3 translate,
                   Vec3 scale,
                   Mesh3D& out) {
    out.Vertices.clear();
    out.Indices.clear();
    if (elem.Common.Size == 0U || elem.Shape.AttrSize[0] < 8U || elem.Shape.IndexSize < 6U) {
        return false;
    }

    std::vector<uint8_t> raw;
    if (!InflateResourceChunk(shapePath, elem.Common, raw)) return false;

    const uint32_t posOff = elem.Shape.AttrOffset[0];
    const uint32_t posSize = elem.Shape.AttrSize[0];
    const uint32_t nrmOff = elem.Shape.AttrOffset[1];
    const uint32_t nrmSize = elem.Shape.AttrSize[1];
    const uint32_t uvOff = elem.Shape.AttrOffset[2];
    const uint32_t uvSize = elem.Shape.AttrSize[2];
    const uint32_t idxOff = elem.Shape.IndexOffset;
    const uint32_t idxSize = elem.Shape.IndexSize;

    const uint32_t vtxCount = posSize / 8U;
    const uint32_t idxCount = idxSize / 2U;
    if (vtxCount == 0U || idxCount < 3U) return false;
    if (static_cast<size_t>(posOff) + posSize > raw.size() ||
        static_cast<size_t>(idxOff) + idxSize > raw.size()) {
        return false;
    }

    const bool hasNormals = (nrmSize >= vtxCount * 4U) &&
                            (static_cast<size_t>(nrmOff) + vtxCount * 4U <= raw.size());
    const bool hasUvs = (uvSize >= vtxCount * 4U) &&
                        (static_cast<size_t>(uvOff) + vtxCount * 4U <= raw.size());

    out.Vertices.resize(vtxCount);
    const float nrmFlipX = scale.x < 0.0f ? -1.0f : 1.0f;
    for (uint32_t i = 0U; i < vtxCount; ++i) {
        uint16_t hpos[4]{};
        std::memcpy(hpos, raw.data() + posOff + i * 8U, 8U);
        const float px = fp16_ieee_to_fp32_value(hpos[0]) * scale.x + translate.x;
        const float py = fp16_ieee_to_fp32_value(hpos[1]) * scale.y + translate.y;
        const float pz = fp16_ieee_to_fp32_value(hpos[2]) * scale.z + translate.z;
        out.Vertices[i].Pos = {px, py, pz};

        if (hasNormals) {
            uint32_t packedN = 0U;
            std::memcpy(&packedN, raw.data() + nrmOff + i * 4U, 4U);
            Vec3 n = UnpackSnorm10_10_10_2(packedN);
            n.x *= nrmFlipX;
            out.Vertices[i].Normal = Normalize(n);
        } else {
            out.Vertices[i].Normal = {0.0f, 0.0f, 1.0f};
        }

        if (hasUvs) {
            uint16_t huv[2]{};
            std::memcpy(huv, raw.data() + uvOff + i * 4U, 4U);
            out.Vertices[i].U = fp16_ieee_to_fp32_value(huv[0]);
            out.Vertices[i].V = fp16_ieee_to_fp32_value(huv[1]);
        }
    }

    out.Indices.resize(idxCount);
    std::memcpy(out.Indices.data(), raw.data() + idxOff, idxCount * 2U);
    return true;
}

// ---------------------------------------------------------------------------
// 2D Modulation & Texture Builders (Faceline, Mask, NoseLine, Glasses, Hat).
// ---------------------------------------------------------------------------
enum class ModulationMode : uint8_t {
    DirectTexture = 1,
    LayeredRgbTexture = 2,
    AlphaTexture = 3,
    LuminanceAlphaTexture = 4,
    LuminanceTexture = 5,
};

Vec4 ApplyModulation(Vec4 texSample,
                     ModulationMode mode,
                     Vec3 colorR,
                     Vec3 colorG,
                     Vec3 colorB,
                     bool srgbDirectDecode) noexcept {
    switch (mode) {
        case ModulationMode::DirectTexture: {
            if (srgbDirectDecode) {
                const auto toLin = [](float s) noexcept {
                    s = Clamp01(s);
                    return s <= 0.04045f ? (s / 12.92f) : std::pow((s + 0.055f) / 1.055f, 2.4f);
                };
                return {toLin(texSample.r), toLin(texSample.g), toLin(texSample.b), texSample.a};
            }
            return texSample;
        }
        case ModulationMode::LayeredRgbTexture: {
            float tr = texSample.r;
            float tg = texSample.g;
            float tb = texSample.b;
            if (srgbDirectDecode) {
                const auto toLin = [](float s) noexcept {
                    s = Clamp01(s);
                    return s <= 0.04045f ? (s / 12.92f) : std::pow((s + 0.055f) / 1.055f, 2.4f);
                };
                tr = toLin(tr);
                tg = toLin(tg);
                tb = toLin(tb);
            }
            return {
                tr * colorR.x + tg * colorG.x + tb * colorB.x,
                tr * colorR.y + tg * colorG.y + tb * colorB.y,
                tr * colorR.z + tg * colorG.z + tb * colorB.z,
                texSample.a,
            };
        }
        case ModulationMode::AlphaTexture:
            return {colorR.x, colorR.y, colorR.z, texSample.r};
        case ModulationMode::LuminanceAlphaTexture:
            return {
                texSample.r * colorR.x,
                texSample.r * colorR.y,
                texSample.r * colorR.z,
                texSample.g,
            };
        case ModulationMode::LuminanceTexture:
            return {
                texSample.r * colorR.x,
                texSample.r * colorR.y,
                texSample.r * colorR.z,
                1.0f,
            };
    }
    return {};
}

void CompositeFullTexture(FloatImage& dst,
                          const DecodedTexRgba8& src,
                          ModulationMode mode,
                          Vec3 colorR,
                          Vec3 colorG,
                          Vec3 colorB,
                          bool srgbDirectDecode) {
    if (src.Width == 0U || src.Height == 0U) return;
    const float invW = 1.0f / static_cast<float>(dst.Width);
    const float invH = 1.0f / static_cast<float>(dst.Height);
    for (uint32_t y = 0U; y < dst.Height; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) * invH;
        for (uint32_t x = 0U; x < dst.Width; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) * invW;
            const Vec4 raw = SampleRgba8Bilinear(src, u, v);
            const Vec4 s = ApplyModulation(raw, mode, colorR, colorG, colorB, srgbDirectDecode);
            const float a = Clamp01(s.a);
            if (a <= 1e-5f) continue;
            Vec4& d = dst.Pixels[static_cast<size_t>(y) * dst.Width + x];
            d.r = s.r * a + d.r * (1.0f - a);
            d.g = s.g * a + d.g * (1.0f - a);
            d.b = s.b * a + d.b * (1.0f - a);
            d.a = a + d.a * (1.0f - a);
        }
    }
}

void BuildSingleModulatedImage(const std::string& texPath,
                               const TextureElement& elem,
                               ModulationMode mode,
                               Vec3 colorR,
                               bool texIsLinear,
                               FloatImage& out) {
    DecodedTexRgba8 dec;
    if (!DecodeTextureElement(texPath, elem, dec)) {
        out = {};
        return;
    }
    out.Reset(dec.Width, dec.Height, {0.0f, 0.0f, 0.0f, 0.0f});
    for (uint32_t y = 0U; y < dec.Height; ++y) {
        for (uint32_t x = 0U; x < dec.Width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * dec.Width + x) * 4U;
            const Vec4 raw{
                static_cast<float>(dec.Rgba[idx + 0U]) * (1.0f / 255.0f),
                static_cast<float>(dec.Rgba[idx + 1U]) * (1.0f / 255.0f),
                static_cast<float>(dec.Rgba[idx + 2U]) * (1.0f / 255.0f),
                static_cast<float>(dec.Rgba[idx + 3U]) * (1.0f / 255.0f),
            };
            ModulationMode effMode = mode;
            Vec4 effRaw = raw;
            if (mode == ModulationMode::LuminanceAlphaTexture &&
                (dec.Format == 2U || dec.Format == 5U || dec.Format == 6U)) {
                // 4-channel glass texture stores alpha in A rather than G.
                effRaw.g = raw.a;
            }
            out.Pixels[static_cast<size_t>(y) * dec.Width + x] = ApplyModulation(
                effRaw, effMode, colorR, kWhiteLinear, kWhiteLinear, !texIsLinear);
        }
    }
}

void BuildFacelineTexture(const MiiModelArchiveState& st,
                          const SwitchCharInfoRaw& info,
                          FloatImage& out) {
    constexpr uint32_t kFacelineRes = 256U;
    const Vec3 skin = kFacelineColorLinear[info.FaceColour < 10U ? info.FaceColour : 0U];
    out.Reset(kFacelineRes, kFacelineRes, {skin.x, skin.y, skin.z, 1.0f});

    if (info.Wrinkles != 0U && info.Wrinkles < 12U) {
        DecodedTexRgba8 dec;
        if (DecodeTextureElement(st.TexturePath, st.TextureHeader.Wrinkle[info.Wrinkles], dec)) {
            const bool singleChannel = (dec.Format == 0U || dec.Format == 3U);
            const Vec3 wrinkleCol{skin.x * 0.35f, skin.y * 0.25f, skin.z * 0.20f};
            CompositeFullTexture(
                out, dec,
                singleChannel ? ModulationMode::AlphaTexture : ModulationMode::DirectTexture,
                wrinkleCol, kBlackLinear, kBlackLinear, !st.TexIsLinear);
        }
    }
    if (info.Makeup != 0U && info.Makeup < 12U) {
        DecodedTexRgba8 dec;
        if (DecodeTextureElement(st.TexturePath, st.TextureHeader.Makeup[info.Makeup], dec)) {
            CompositeFullTexture(out, dec, ModulationMode::DirectTexture,
                                 kWhiteLinear, kWhiteLinear, kWhiteLinear, !st.TexIsLinear);
        }
    }
    if (info.BeardStyle >= 4U && info.BeardStyle <= 5U) {
        DecodedTexRgba8 dec;
        const size_t idx = static_cast<size_t>(info.BeardStyle - 4U);
        if (DecodeTextureElement(st.TexturePath, st.TextureHeader.Beard[idx], dec)) {
            const Vec3 beardCol =
                kCommonColorLinear[info.FacialHairColour < 100U ? info.FacialHairColour : 0U];
            CompositeFullTexture(out, dec, ModulationMode::AlphaTexture,
                                 beardCol, kBlackLinear, kBlackLinear, false);
        }
    }
}

// Mask quad placement constants (exact FFL / nn::mii coordinates).
enum class MaskOrigin : uint8_t { Center, Left, Right };

struct MaskQuadSpec {
    float X = 0.0f;
    float Y = 0.0f;
    float Width = 0.0f;
    float Height = 0.0f;
    float AngleDeg = 0.0f;
    MaskOrigin Origin = MaskOrigin::Center;
};

void DrawMaskQuadPremul(FloatImage& mask,
                        const DecodedTexRgba8& tex,
                        const MaskQuadSpec& spec,
                        ModulationMode mode,
                        Vec3 colorR,
                        Vec3 colorG,
                        Vec3 colorB,
                        bool srgbDecode) {
    if (tex.Width == 0U || tex.Height == 0U || spec.Width <= 0.0f || spec.Height <= 0.0f) {
        return;
    }
    constexpr float kTexScaleX = 0.88961464f;
    constexpr float kTexScaleY = 0.9276675f;

    float baseX = -0.5f;
    float s0 = 1.0f;
    float s1 = 0.0f;
    if (spec.Origin == MaskOrigin::Right) {
        baseX = -1.0f;
        s0 = 1.0f;
        s1 = 0.0f;
    } else if (spec.Origin == MaskOrigin::Left) {
        baseX = 0.0f;
        s0 = 0.0f;
        s1 = 1.0f;
    }

    const float sw = spec.Width * kTexScaleX;
    const float sh = spec.Height * kTexScaleY;
    const float theta = -spec.AngleDeg * (kPi / 180.0f);
    const float cs = std::cos(theta);
    const float sn = std::sin(theta);

    // Transform the 4 quad corners to top-down Mask pixel coordinates to compute tight AABB.
    const float corners[4][2] = {
        {baseX, -0.5f}, {baseX + 1.0f, -0.5f}, {baseX + 1.0f, 0.5f}, {baseX, 0.5f}};
    float minX = 1e9f, maxX = -1e9f, minY = 1e9f, maxY = -1e9f;
    for (int i = 0; i < 4; ++i) {
        const float sx = corners[i][0] * sw;
        const float sy = corners[i][1] * sh;
        const float rx = sx * cs - sy * sn;
        const float ry = sx * sn + sy * cs;
        const float px = spec.X + rx;
        const float py = spec.Y - ry;
        minX = std::min(minX, px);
        maxX = std::max(maxX, px);
        minY = std::min(minY, py);
        maxY = std::max(maxY, py);
    }

    const int xStart = std::max(0, static_cast<int>(std::floor(minX)));
    const int xEnd = std::min(static_cast<int>(mask.Width) - 1, static_cast<int>(std::ceil(maxX)));
    const int yStart = std::max(0, static_cast<int>(std::floor(minY)));
    const int yEnd = std::min(static_cast<int>(mask.Height) - 1, static_cast<int>(std::ceil(maxY)));
    if (xStart > xEnd || yStart > yEnd) return;

    const float invSw = 1.0f / sw;
    const float invSh = 1.0f / sh;

    for (int py = yStart; py <= yEnd; ++py) {
        const float ry = spec.Y - (static_cast<float>(py) + 0.5f);
        for (int px = xStart; px <= xEnd; ++px) {
            const float rx = (static_cast<float>(px) + 0.5f) - spec.X;
            // Inverse rotation by -theta.
            const float sx = rx * cs + ry * sn;
            const float sy = -rx * sn + ry * cs;
            const float lx = sx * invSw;
            const float ly = sy * invSh;
            const float tx = lx - baseX;
            const float ty = ly + 0.5f;
            if (tx < 0.0f || tx > 1.0f || ty < 0.0f || ty > 1.0f) continue;

            // Match building.rs: lx = baseX -> u = s1, lx = baseX + 1 -> u = s0;
            // ly = +0.5 (ty = 1.0, top of quad) -> v_quad = 1.0 -> top of original image (v_src = 0.0).
            const float uSrc = s1 + (s0 - s1) * tx;
            const float vSrc = 1.0f - ty;

            const Vec4 raw = SampleRgba8Bilinear(tex, uSrc, vSrc);
            const Vec4 mod = ApplyModulation(raw, mode, colorR, colorG, colorB, srgbDecode);
            const float a = Clamp01(mod.a);
            if (a <= 1e-5f) continue;

            Vec4& dst = mask.Pixels[static_cast<size_t>(py) * mask.Width + px];
            dst.r = mod.r * a + dst.r * (1.0f - a);
            dst.g = mod.g * a + dst.g * (1.0f - a);
            dst.b = mod.b * a + dst.b * (1.0f - a);
            dst.a = a + dst.a * (1.0f - a);
        }
    }
}

void BuildMaskTexture(const MiiModelArchiveState& st,
                      const SwitchCharInfoRaw& info,
                      FloatImage& out) {
    constexpr uint32_t kMaskRes = 256U;
    out.Reset(kMaskRes, kMaskRes, {0.0f, 0.0f, 0.0f, 0.0f});

    constexpr float kTexScaleX = 0.88961464f;
    constexpr float kTexScaleY = 0.9276675f;
    constexpr float kMagicY = 1.1600001f;
    const float baseScale = static_cast<float>(kMaskRes) / 64.0f;

    const auto scale2Dim = [](uint8_t s) noexcept {
        return 1.0f + 0.4f * static_cast<float>(s);
    };
    const auto rot2Ang = [](int r) noexcept {
        return (360.0f / 32.0f) * static_cast<float>(r % 32);
    };

    static constexpr uint8_t kEyeRotBase[80] = {
        3, 4, 4, 4, 3, 4, 4, 4, 3, 4, 4, 4, 4, 3, 3, 4, 4, 4, 3, 3,
        4, 3, 4, 3, 3, 4, 3, 4, 4, 3, 4, 4, 4, 3, 3, 3, 4, 4, 3, 3,
        3, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 3, 4, 4, 3,
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    };
    static constexpr uint8_t kEyebrowRotOffset[24] = {
        26, 26, 27, 25, 26, 25, 26, 25, 28, 25, 26, 24,
        27, 27, 26, 26, 25, 25, 26, 26, 27, 26, 25, 27,
    };

    // 1. Eyes.
    if (info.EyeStyle < 62U) {
        DecodedTexRgba8 eyeTex;
        if (DecodeTextureElement(st.TexturePath, st.TextureHeader.Eye[info.EyeStyle], eyeTex)) {
            const float es = scale2Dim(info.EyeSize);
            const float easp = 0.12f * static_cast<float>(info.EyeAspect) + 0.64f;
            const float espX = kTexScaleX * static_cast<float>(info.EyePosX);
            const float eyeY = 18.451525f + kMagicY * kTexScaleY * static_cast<float>(info.EyePosY);
            const float eyeW = (342.0f / 64.0f) * es;
            const float eyeH = (288.0f / 64.0f) * es * easp;
            const int eyeRotOff = 32 - static_cast<int>(kEyeRotBase[info.EyeStyle]);
            const float eyeAng = rot2Ang(static_cast<int>(info.EyeAngle) + eyeRotOff);
            const Vec3 irisCol = kCommonColorLinear[info.EyeColour < 100U ? info.EyeColour : 8U];

            const MaskQuadSpec eyeL{
                baseScale * (32.0f + espX), eyeY * baseScale,
                eyeW * baseScale, eyeH * baseScale, 360.0f - eyeAng, MaskOrigin::Left};
            const MaskQuadSpec eyeR{
                baseScale * (32.0f - espX), eyeY * baseScale,
                eyeW * baseScale, eyeH * baseScale, eyeAng, MaskOrigin::Right};
            DrawMaskQuadPremul(out, eyeTex, eyeL, ModulationMode::LayeredRgbTexture,
                               kBlackLinear, kWhiteLinear, irisCol, !st.TexIsLinear);
            DrawMaskQuadPremul(out, eyeTex, eyeR, ModulationMode::LayeredRgbTexture,
                               kBlackLinear, kWhiteLinear, irisCol, !st.TexIsLinear);
        }
    }

    // 2. Eyebrows.
    if (info.EyebrowStyle < 24U) {
        DecodedTexRgba8 browTex;
        if (DecodeTextureElement(st.TexturePath, st.TextureHeader.Eyebrow[info.EyebrowStyle], browTex)) {
            const float bs = scale2Dim(info.EyebrowSize);
            const float basp = 0.12f * static_cast<float>(info.EyebrowAspect) + 0.64f;
            const float bspX = kTexScaleX * static_cast<float>(info.EyebrowPosX);
            const float browY =
                16.549807f + kMagicY * kTexScaleY * static_cast<float>(info.EyebrowPosY);
            const float browW = (324.0f / 64.0f) * bs;
            const float browH = (288.0f / 64.0f) * bs * basp;
            const float browAng =
                rot2Ang(static_cast<int>(info.EyebrowAngle) + kEyebrowRotOffset[info.EyebrowStyle]);
            const Vec3 browCol =
                kCommonColorLinear[info.EyebrowColour < 100U ? info.EyebrowColour : 0U];

            const MaskQuadSpec browL{
                baseScale * (32.0f + bspX), browY * baseScale,
                browW * baseScale, browH * baseScale, 360.0f - browAng, MaskOrigin::Left};
            const MaskQuadSpec browR{
                baseScale * (32.0f - bspX), browY * baseScale,
                browW * baseScale, browH * baseScale, browAng, MaskOrigin::Right};
            DrawMaskQuadPremul(out, browTex, browL, ModulationMode::AlphaTexture,
                               browCol, kBlackLinear, kBlackLinear, false);
            DrawMaskQuadPremul(out, browTex, browR, ModulationMode::AlphaTexture,
                               browCol, kBlackLinear, kBlackLinear, false);
        }
    }

    // 3. Mouth.
    if (info.MouthStyle < 37U) {
        DecodedTexRgba8 mouthTex;
        if (DecodeTextureElement(st.TexturePath, st.TextureHeader.Mouth[info.MouthStyle], mouthTex)) {
            const float ms = scale2Dim(info.MouthSize);
            const float masp = 0.12f * static_cast<float>(info.MouthAspect) + 0.64f;
            const float mouthY =
                29.25885f + kMagicY * kTexScaleY * static_cast<float>(info.MouthPosY);
            const float mouthW = (396.0f / 64.0f) * ms;
            const float mouthH = (288.0f / 64.0f) * ms * masp;
            const uint8_t mc = info.MouthColour < 100U ? info.MouthColour : 19U;

            const MaskQuadSpec mouthQ{
                baseScale * 32.0f, mouthY * baseScale,
                mouthW * baseScale, mouthH * baseScale, 0.0f, MaskOrigin::Center};
            DrawMaskQuadPremul(out, mouthTex, mouthQ, ModulationMode::LayeredRgbTexture,
                               kCommonColorLinear[mc], kUpperLipColorLinear[mc], kWhiteLinear, !st.TexIsLinear);
        }
    }

    // 4. Mustache.
    if (info.MustacheStyle != 0U && info.MustacheStyle < 6U) {
        DecodedTexRgba8 musTex;
        if (DecodeTextureElement(st.TexturePath, st.TextureHeader.Mustache[info.MustacheStyle], musTex)) {
            const float ms = scale2Dim(info.MustacheSize);
            const float musY =
                31.763554f + kMagicY * kTexScaleY * static_cast<float>(info.MustachePosY);
            const float musW = (288.0f / 64.0f) * ms;
            const float musH = (576.0f / 64.0f) * ms;
            const Vec3 beardCol =
                kCommonColorLinear[info.FacialHairColour < 100U ? info.FacialHairColour : 0U];

            const MaskQuadSpec musL{
                baseScale * 32.0f, musY * baseScale,
                musW * baseScale, musH * baseScale, 0.0f, MaskOrigin::Left};
            const MaskQuadSpec musR{
                baseScale * 32.0f, musY * baseScale,
                musW * baseScale, musH * baseScale, 0.0f, MaskOrigin::Right};
            DrawMaskQuadPremul(out, musTex, musL, ModulationMode::AlphaTexture,
                               beardCol, kBlackLinear, kBlackLinear, false);
            DrawMaskQuadPremul(out, musTex, musR, ModulationMode::AlphaTexture,
                               beardCol, kBlackLinear, kBlackLinear, false);
        }
    }

    // 5. Mole.
    if (info.HasMole != 0U) {
        DecodedTexRgba8 moleTex;
        if (DecodeTextureElement(st.TexturePath, st.TextureHeader.Mole[1], moleTex)) {
            const float ms = scale2Dim(info.MoleSize);
            const float moleX =
                17.766165f + 2.0f * kTexScaleX * static_cast<float>(info.MolePosX);
            const float moleY =
                17.95986f + kMagicY * kTexScaleY * static_cast<float>(info.MolePosY);
            const MaskQuadSpec moleQ{
                moleX * baseScale, moleY * baseScale,
                ms * baseScale, ms * baseScale, 0.0f, MaskOrigin::Center};
            DrawMaskQuadPremul(out, moleTex, moleQ, ModulationMode::AlphaTexture,
                               kMoleLinear, kBlackLinear, kBlackLinear, false);
        }
    }
}

// ---------------------------------------------------------------------------
// Clean 3D Neck + Shirt shoulders mesh matching Switch Mii Editor framing.
// ---------------------------------------------------------------------------
void BuildNeckAndShirtMeshes(Vec3 faceMin,
                             Vec3 faceMax,
                             uint8_t gender,
                             Vec3 skinColor,
                             Vec3 shirtColor,
                             Mesh3D& outNeck,
                             Mesh3D& outShirt) {
    const float faceW = std::max(faceMax.x - faceMin.x, 30.0f);
    const float faceH = std::max(faceMax.y - faceMin.y, 35.0f);
    const float faceDepth = std::max(faceMax.z - faceMin.z, 30.0f);
    const float centerZ = 0.5f * (faceMin.z + faceMax.z) - faceDepth * 0.06f;

    // Tapered 3D cylinder for neck.
    outNeck = {};
    outNeck.BaseColor = skinColor;
    const float neckRTop = faceW * (gender == 1U ? 0.145f : 0.170f);
    const float neckRBot = neckRTop * 1.18f;
    const float neckYTop = faceMin.y + faceH * 0.08f;
    const float neckYBot = faceMin.y - faceH * 0.30f;
    constexpr int kNeckSegs = 20;
    for (int i = 0; i <= kNeckSegs; ++i) {
        const float a = (static_cast<float>(i) / static_cast<float>(kNeckSegs)) * 2.0f * kPi;
        const float ca = std::cos(a);
        const float sa = std::sin(a);
        const Vec3 n = Normalize({ca, 0.08f, sa});
        outNeck.Vertices.push_back({{ca * neckRTop, neckYTop, centerZ + sa * neckRTop}, n, 0.0f, 0.0f});
        outNeck.Vertices.push_back({{ca * neckRBot, neckYBot, centerZ + sa * neckRBot}, n, 0.0f, 0.0f});
    }
    for (int i = 0; i < kNeckSegs; ++i) {
        const uint16_t a = static_cast<uint16_t>(i * 2);
        const uint16_t b = static_cast<uint16_t>(a + 1U);
        const uint16_t c = static_cast<uint16_t>(a + 2U);
        const uint16_t d = static_cast<uint16_t>(a + 3U);
        outNeck.Indices.insert(outNeck.Indices.end(), {a, b, c, c, b, d});
    }

    // Smooth curved 3D shirt shoulders / crew-neck collar below chin.
    outShirt = {};
    outShirt.BaseColor = shirtColor;
    const float collarY = faceMin.y - faceH * 0.11f;
    const float bottomY = faceMin.y - faceH * 0.62f;
    const float collarRx = neckRBot * 1.15f;
    const float collarRz = neckRBot * 1.05f;
    const float shoulderRx = faceW * (gender == 1U ? 0.56f : 0.64f);
    const float shoulderRz = faceDepth * 0.36f;
    constexpr int kRings = 8;
    constexpr int kCols = 24;
    for (int r = 0; r <= kRings; ++r) {
        const float t = static_cast<float>(r) / static_cast<float>(kRings);
        const float profile = std::sin(t * (kPi * 0.5f));
        const float rx = collarRx + (shoulderRx - collarRx) * profile;
        const float rz = collarRz + (shoulderRz - collarRz) * profile;
        const float y = collarY + (bottomY - collarY) * std::pow(t, 1.35f);
        for (int c = 0; c <= kCols; ++c) {
            const float a = (static_cast<float>(c) / static_cast<float>(kCols)) * 2.0f * kPi;
            const float ca = std::cos(a);
            const float sa = std::sin(a);
            // Slight V-dip at the front collar centre.
            const float frontDip = (sa > 0.0f && r == 0) ? (-faceH * 0.035f * sa * sa) : 0.0f;
            const Vec3 n = Normalize({ca / std::max(rx, 1.0f), (1.0f - t) * 0.03f, sa / std::max(rz, 1.0f)});
            outShirt.Vertices.push_back({{ca * rx, y + frontDip, centerZ + sa * rz}, n, 0.0f, 0.0f});
        }
    }
    const int stride = kCols + 1;
    for (int r = 0; r < kRings; ++r) {
        for (int c = 0; c < kCols; ++c) {
            const uint16_t a = static_cast<uint16_t>(r * stride + c);
            const uint16_t b = static_cast<uint16_t>(a + stride);
            const uint16_t cIdx = static_cast<uint16_t>(a + 1);
            const uint16_t d = static_cast<uint16_t>(b + 1);
            outShirt.Indices.insert(outShirt.Indices.end(), {a, b, cIdx, cIdx, b, d});
        }
    }
}

// ---------------------------------------------------------------------------
// 3D Software Rasteriser (Z-buffered, perspective-correct, linear lighting).
// ---------------------------------------------------------------------------
struct PortraitCamera {
    Vec3 Eye;
    Vec3 Target;
    float FocalScale = 1.0f; // 1 / tan(fovY / 2)
    float ZNear = 1.0f;
    float ZFar = 1000.0f;
    Vec3 Right;
    Vec3 Up;
    Vec3 Forward;

    void Init(Vec3 eye, Vec3 target, float fovYDeg) {
        Eye = eye;
        Target = target;
        FocalScale = 1.0f / std::tan(fovYDeg * (kPi / 360.0f));
        Forward = Normalize({target.x - eye.x, target.y - eye.y, target.z - eye.z});
        // Cross(Forward, WorldUp(0,1,0)) = (-Forward.z, 0, Forward.x)
        Right = Normalize({-Forward.z, 0.0f, Forward.x});
        // Cross(Right, Forward)
        Up = {
            Right.y * Forward.z - Right.z * Forward.y,
            Right.z * Forward.x - Right.x * Forward.z,
            Right.x * Forward.y - Right.y * Forward.x,
        };
    }

    bool Project(Vec3 p,
                 float fbW,
                 float fbH,
                 float& sx,
                 float& sy,
                 float& depth01,
                 float& invW) const noexcept {
        const Vec3 d{p.x - Eye.x, p.y - Eye.y, p.z - Eye.z};
        const float vx = Dot(d, Right);
        const float vy = Dot(d, Up);
        const float vz = Dot(d, Forward); // positive in front of camera
        if (vz <= ZNear) return false;
        invW = 1.0f / vz;
        const float ndcX = (vx * FocalScale) * invW;
        const float ndcY = (vy * FocalScale) * invW;
        sx = (ndcX * 0.5f + 0.5f) * fbW;
        sy = (0.5f - ndcY * 0.5f) * fbH;
        depth01 = (vz - ZNear) / (ZFar - ZNear);
        return true;
    }
};

struct Framebuffer {
    uint32_t Width = 0U;
    uint32_t Height = 0U;
    std::vector<Vec4> Color; // premultiplied linear RGBA
    std::vector<float> Depth;

    void Reset(uint32_t w, uint32_t h) {
        Width = w;
        Height = h;
        Color.assign(static_cast<size_t>(w) * h, {0.0f, 0.0f, 0.0f, 0.0f});
        Depth.assign(static_cast<size_t>(w) * h, 1.0f);
    }
};

void RasterizeMesh(Framebuffer& fb, const PortraitCamera& cam, const Mesh3D& mesh) {
    if (mesh.Vertices.empty() || mesh.Indices.size() < 3U) return;
    const float fbW = static_cast<float>(fb.Width);
    const float fbH = static_cast<float>(fb.Height);

    struct ProjVtx {
        float X = 0.0f;
        float Y = 0.0f;
        float Depth = 1.0f;
        float InvW = 1.0f;
        Vec3 Normal;
        float U = 0.0f;
        float V = 0.0f;
        bool Valid = false;
    };

    std::vector<ProjVtx> pv(mesh.Vertices.size());
    for (size_t i = 0U; i < mesh.Vertices.size(); ++i) {
        const auto& v = mesh.Vertices[i];
        ProjVtx& o = pv[i];
        o.Valid = cam.Project(v.Pos, fbW, fbH, o.X, o.Y, o.Depth, o.InvW);
        o.Normal = v.Normal;
        o.U = v.U;
        o.V = v.V;
    }

    const Vec3 keyLight = Normalize({-0.22f, 0.45f, 0.87f});
    const Vec3 fillLight = Normalize({0.45f, 0.12f, 0.88f});
    const Vec3 halfVec = Normalize({keyLight.x, keyLight.y, keyLight.z + 1.0f});

    const auto edge = [](float ax, float ay, float bx, float by, float px, float py) noexcept {
        return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
    };

    for (size_t i = 0U; i + 2U < mesh.Indices.size(); i += 3U) {
        const uint16_t i0 = mesh.Indices[i + 0U];
        const uint16_t i1 = mesh.Indices[i + 1U];
        const uint16_t i2 = mesh.Indices[i + 2U];
        if (i0 >= pv.size() || i1 >= pv.size() || i2 >= pv.size()) continue;
        const ProjVtx& v0 = pv[i0];
        const ProjVtx& v1 = pv[i1];
        const ProjVtx& v2 = pv[i2];
        if (!v0.Valid || !v1.Valid || !v2.Valid) continue;

        float area = edge(v0.X, v0.Y, v1.X, v1.Y, v2.X, v2.Y);
        if (std::abs(area) < 1e-4f) continue;

        const ProjVtx* a = &v0;
        const ProjVtx* b = &v1;
        const ProjVtx* c = &v2;
        if (area < 0.0f) {
            std::swap(b, c);
            area = -area;
        }
        const float invArea = 1.0f / area;

        const int minX = std::max(0, static_cast<int>(std::floor(std::min({a->X, b->X, c->X}))));
        const int maxX = std::min(static_cast<int>(fb.Width) - 1,
                                  static_cast<int>(std::ceil(std::max({a->X, b->X, c->X}))));
        const int minY = std::max(0, static_cast<int>(std::floor(std::min({a->Y, b->Y, c->Y}))));
        const int maxY = std::min(static_cast<int>(fb.Height) - 1,
                                  static_cast<int>(std::ceil(std::max({a->Y, b->Y, c->Y}))));
        if (minX > maxX || minY > maxY) continue;

        for (int py = minY; py <= maxY; ++py) {
            const float fy = static_cast<float>(py) + 0.5f;
            for (int px = minX; px <= maxX; ++px) {
                const float fx = static_cast<float>(px) + 0.5f;
                const float e0 = edge(b->X, b->Y, c->X, c->Y, fx, fy);
                const float e1 = edge(c->X, c->Y, a->X, a->Y, fx, fy);
                const float e2 = edge(a->X, a->Y, b->X, b->Y, fx, fy);
                if (e0 < 0.0f || e1 < 0.0f || e2 < 0.0f) continue;

                const float l0 = e0 * invArea;
                const float l1 = e1 * invArea;
                const float l2 = e2 * invArea;
                const float depth = l0 * a->Depth + l1 * b->Depth + l2 * c->Depth + mesh.ZBias;
                const size_t idx = static_cast<size_t>(py) * fb.Width + px;
                if (depth > fb.Depth[idx]) continue;

                const float w0 = l0 * a->InvW;
                const float w1 = l1 * b->InvW;
                const float w2 = l2 * c->InvW;
                const float invW = 1.0f / (w0 + w1 + w2);

                Vec3 albedo = mesh.BaseColor;
                float alpha = 1.0f;
                if (mesh.Texture != nullptr && mesh.Texture->Width > 0U) {
                    const float u = (w0 * a->U + w1 * b->U + w2 * c->U) * invW;
                    const float v = (w0 * a->V + w1 * b->V + w2 * c->V) * invW;
                    const Vec4 s = mesh.Texture->SampleBilinear(u, v, /*mirrorRepeat=*/true);
                    if (mesh.IsDecal) {
                        alpha = Clamp01(s.a);
                        if (alpha <= 0.01f) continue;
                        if (mesh.Premultiplied) {
                            albedo = {s.r / alpha, s.g / alpha, s.b / alpha};
                        } else {
                            albedo = {s.r, s.g, s.b};
                        }
                    } else {
                        const float ta = Clamp01(s.a);
                        albedo = {
                            albedo.x * (1.0f - ta) + s.r * ta,
                            albedo.y * (1.0f - ta) + s.g * ta,
                            albedo.z * (1.0f - ta) + s.b * ta,
                        };
                    }
                }

                Vec3 n = Normalize({
                    (w0 * a->Normal.x + w1 * b->Normal.x + w2 * c->Normal.x) * invW,
                    (w0 * a->Normal.y + w1 * b->Normal.y + w2 * c->Normal.y) * invW,
                    (w0 * a->Normal.z + w1 * b->Normal.z + w2 * c->Normal.z) * invW,
                });
                // Double-sided shading (handles hair_flip and interior long hair cleanly).
                if (n.z < 0.0f) {
                    n = {-n.x, -n.y, -n.z};
                }

                const float ndl1 = Dot(n, keyLight);
                const float wrap1 = Clamp01((ndl1 + 0.58f) / 1.58f);
                const float ndl2 = std::max(0.0f, Dot(n, fillLight));
                float light = 0.45f + 0.50f * wrap1 + 0.12f * ndl2;

                float spec = 0.0f;
                if (mesh.UseSpecular) {
                    const float ndh = std::max(0.0f, Dot(n, halfVec));
                    spec = std::pow(ndh, 24.0f) * 0.08f;
                }
                const float rim = std::pow(1.0f - Clamp01(n.z), 3.0f) * 0.04f;

                const Vec3 lit{
                    albedo.x * light + spec + rim * albedo.x,
                    albedo.y * light + spec + rim * albedo.y,
                    albedo.z * light + spec + rim * albedo.z,
                };

                if (!mesh.IsDecal) {
                    fb.Depth[idx] = depth;
                    fb.Color[idx] = {lit.x, lit.y, lit.z, 1.0f};
                } else {
                    Vec4& dst = fb.Color[idx];
                    dst.r = lit.x * alpha + dst.r * (1.0f - alpha);
                    dst.g = lit.y * alpha + dst.g * (1.0f - alpha);
                    dst.b = lit.z * alpha + dst.b * (1.0f - alpha);
                    dst.a = alpha + dst.a * (1.0f - alpha);
                }
            }
        }
    }
}

inline uint16_t ReadLe16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8U));
}

inline uint32_t ReadLe32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(ReadLe16(p)) |
           (static_cast<uint32_t>(ReadLe16(p + 2U)) << 16U);
}

} // namespace

// ---------------------------------------------------------------------------
// Public helpers.
// ---------------------------------------------------------------------------
SwitchCharInfoRaw ConvertCtrMiiToSwitchCharInfo(std::span<const uint8_t> cfsd) noexcept {
    SwitchCharInfoRaw info{};
    if (cfsd.size() < kCtrMiiCoreSize) return info;

    static constexpr std::array<uint8_t, 8> kVer3HairToNx{0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U};
    static constexpr std::array<uint8_t, 6> kVer3EyeToNx{8U, 9U, 10U, 11U, 12U, 13U};
    static constexpr std::array<uint8_t, 5> kVer3MouthToNx{19U, 20U, 21U, 22U, 23U};
    static constexpr std::array<uint8_t, 6> kVer3GlassToNx{8U, 14U, 15U, 16U, 17U, 18U};

    const uint16_t details = ReadLe16(cfsd.data() + 0x18U);
    info.Gender = static_cast<uint8_t>(details & 0x01U);
    info.FavouriteColour = static_cast<uint8_t>(((details >> 10U) & 0x0FU) % 12U);
    for (size_t i = 0U; i < 10U; ++i) {
        info.Name[i] = ReadLe16(cfsd.data() + 0x1AU + i * 2U);
    }
    info.Height = cfsd[0x2EU];
    info.Build = cfsd[0x2FU];

    const uint16_t face = ReadLe16(cfsd.data() + 0x30U);
    info.FaceShape = static_cast<uint8_t>((face >> 1U) & 0x0FU);
    info.FaceColour = static_cast<uint8_t>(std::min<uint32_t>((face >> 5U) & 0x07U, 5U));
    info.Wrinkles = static_cast<uint8_t>((face >> 8U) & 0x0FU);
    info.Makeup = static_cast<uint8_t>((face >> 12U) & 0x0FU);

    const uint16_t hair = ReadLe16(cfsd.data() + 0x32U);
    info.HairStyle = static_cast<uint8_t>(hair & 0xFFU);
    info.HairColour = kVer3HairToNx[(hair >> 8U) & 0x07U];
    info.HairFlip = static_cast<uint8_t>((hair >> 11U) & 0x01U);

    const uint32_t eye = ReadLe32(cfsd.data() + 0x34U);
    info.EyeStyle = static_cast<uint8_t>(eye & 0x3FU);
    info.EyeColour = kVer3EyeToNx[std::min<uint32_t>((eye >> 6U) & 0x07U, 5U)];
    info.EyeSize = static_cast<uint8_t>((eye >> 9U) & 0x0FU);
    info.EyeAspect = static_cast<uint8_t>((eye >> 13U) & 0x07U);
    info.EyeAngle = static_cast<uint8_t>((eye >> 16U) & 0x1FU);
    info.EyePosX = static_cast<uint8_t>((eye >> 21U) & 0x0FU);
    info.EyePosY = static_cast<uint8_t>((eye >> 25U) & 0x1FU);

    const uint32_t brow = ReadLe32(cfsd.data() + 0x38U);
    info.EyebrowStyle = static_cast<uint8_t>(brow & 0x1FU);
    info.EyebrowColour = kVer3HairToNx[(brow >> 5U) & 0x07U];
    info.EyebrowSize = static_cast<uint8_t>((brow >> 8U) & 0x0FU);
    info.EyebrowAspect = static_cast<uint8_t>((brow >> 12U) & 0x07U);
    info.EyebrowAngle = static_cast<uint8_t>((brow >> 16U) & 0x1FU);
    info.EyebrowPosX = static_cast<uint8_t>((brow >> 21U) & 0x0FU);
    info.EyebrowPosY = static_cast<uint8_t>(std::clamp<uint32_t>((brow >> 25U) & 0x1FU, 3U, 18U));

    const uint16_t nose = ReadLe16(cfsd.data() + 0x3CU);
    info.NoseStyle = static_cast<uint8_t>(nose & 0x1FU);
    info.NoseSize = static_cast<uint8_t>((nose >> 5U) & 0x0FU);
    info.NosePosY = static_cast<uint8_t>((nose >> 9U) & 0x1FU);

    const uint16_t mouth = ReadLe16(cfsd.data() + 0x3EU);
    info.MouthStyle = static_cast<uint8_t>(mouth & 0x3FU);
    info.MouthColour = kVer3MouthToNx[std::min<uint32_t>((mouth >> 6U) & 0x07U, 4U)];
    info.MouthSize = static_cast<uint8_t>((mouth >> 9U) & 0x0FU);
    info.MouthAspect = static_cast<uint8_t>((mouth >> 13U) & 0x07U);

    const uint16_t mouth2 = ReadLe16(cfsd.data() + 0x40U);
    info.MouthPosY = static_cast<uint8_t>(mouth2 & 0x1FU);
    info.MustacheStyle = static_cast<uint8_t>((mouth2 >> 5U) & 0x07U);

    const uint16_t beard = ReadLe16(cfsd.data() + 0x42U);
    info.BeardStyle = static_cast<uint8_t>(beard & 0x07U);
    info.FacialHairColour = kVer3HairToNx[(beard >> 3U) & 0x07U];
    info.MustacheSize = static_cast<uint8_t>((beard >> 6U) & 0x0FU);
    info.MustachePosY = static_cast<uint8_t>((beard >> 10U) & 0x1FU);

    const uint16_t glass = ReadLe16(cfsd.data() + 0x44U);
    info.GlassesStyle = static_cast<uint8_t>(glass & 0x0FU);
    info.GlassesColour = kVer3GlassToNx[std::min<uint32_t>((glass >> 4U) & 0x07U, 5U)];
    info.GlassesSize = static_cast<uint8_t>((glass >> 7U) & 0x0FU);
    info.GlassesPosY = static_cast<uint8_t>((glass >> 11U) & 0x1FU);

    const uint16_t mole = ReadLe16(cfsd.data() + 0x46U);
    info.HasMole = static_cast<uint8_t>(mole & 0x01U);
    info.MoleSize = static_cast<uint8_t>((mole >> 1U) & 0x0FU);
    info.MolePosX = static_cast<uint8_t>((mole >> 5U) & 0x1FU);
    info.MolePosY = static_cast<uint8_t>((mole >> 10U) & 0x1FU);
    return info;
}

uint32_t TegraBlockHeightMip0(uint32_t heightBlocks) noexcept {
    const uint32_t hHalf = heightBlocks + (heightBlocks / 2U);
    if (hHalf >= 128U) return 16U;
    if (hHalf >= 64U) return 8U;
    if (hHalf >= 32U) return 4U;
    if (hHalf >= 16U) return 2U;
    return 1U;
}

bool TegraDeswizzleBlockLinear(uint32_t widthUnits,
                               uint32_t heightUnits,
                               uint32_t bytesPerUnit,
                               std::span<const uint8_t> src,
                               std::vector<uint8_t>& outLinear) {
    if (widthUnits == 0U || heightUnits == 0U || bytesPerUnit == 0U) return false;
    uint32_t bh = TegraBlockHeightMip0(heightUnits);
    while (bh >= 1U) {
        if (DeswizzleWithBlockHeight(widthUnits, heightUnits, bytesPerUnit, bh, src, outLinear)) {
            return true;
        }
        if (bh == 1U) break;
        bh >>= 1U;
    }
    return false;
}

bool InflateZlibOrDeflateBytes(std::span<const uint8_t> src,
                               size_t maxOutBytes,
                               std::vector<uint8_t>& out) {
    if (src.empty()) return false;
    // Try standard RFC 1950 zlib stream first when header checksum matches.
    if (src.size() >= 6U) {
        const uint8_t cmf = src[0];
        const uint8_t flg = src[1];
        if ((cmf & 0x0FU) == 8U && (cmf >> 4U) <= 7U &&
            (((static_cast<uint32_t>(cmf) << 8U) | flg) % 31U) == 0U) {
            const size_t hdrLen = (flg & 0x20U) != 0U ? 6U : 2U;
            if (InflateRawDeflateStream(src, hdrLen, maxOutBytes, out)) {
                return true;
            }
        }
    }
    // Fallback: raw RFC 1951 deflate stream.
    return InflateRawDeflateStream(src, 0U, maxOutBytes, out);
}

namespace MiiModelRenderer {

bool IsAvailable() {
    auto& st = ArchiveState();
    std::lock_guard lock(st.Mutex);
    EnsureInitialisedLocked(st);
    return st.Available;
}

void SetArchiveDirectoryForTesting(const std::filesystem::path& dir) {
    auto& st = ArchiveState();
    std::lock_guard lock(st.Mutex);
    st.TestOverrideDir = dir;
    st.Initialised = false;
    st.Available = false;
    st.ShapePath.clear();
    st.TexturePath.clear();
}

bool RenderPortraitRgba8(const SwitchCharInfoRaw& info,
                         uint32_t size,
                         std::vector<uint8_t>& outRgba8) {
    if (size == 0U || size > 512U) return false;

    auto& st = ArchiveState();
    std::lock_guard lock(st.Mutex);
    EnsureInitialisedLocked(st);
    if (!st.Available) return false;

    const uint8_t faceIdx = info.FaceShape < 12U ? info.FaceShape : 0U;
    const uint8_t hairIdx = info.HairStyle < 132U ? info.HairStyle : 0U;
    const uint8_t noseIdx = info.NoseStyle < 18U ? info.NoseStyle : 0U;
    const Vec3 skinCol = kFacelineColorLinear[info.FaceColour < 10U ? info.FaceColour : 0U];
    const Vec3 hairCol = kCommonColorLinear[info.HairColour < 100U ? info.HairColour : 0U];
    const Vec3 beardCol =
        kCommonColorLinear[info.FacialHairColour < 100U ? info.FacialHairColour : 0U];
    const Vec3 shirtCol =
        kFavoriteColorLinear[info.FavouriteColour < 12U ? info.FavouriteColour : 0U];
    const Vec3 glassCol = kCommonColorLinear[info.GlassesColour < 100U ? info.GlassesColour : 8U];

    const auto& xform = st.ShapeHeader.FaceLineTransform[faceIdx];
    const Vec3 hairT{xform.HairTranslate[0], xform.HairTranslate[1], xform.HairTranslate[2]};
    const Vec3 noseT{xform.NoseTranslate[0], xform.NoseTranslate[1], xform.NoseTranslate[2]};
    const Vec3 beardT{xform.BeardTranslate[0], xform.BeardTranslate[1], xform.BeardTranslate[2]};
    const Vec3 hairScale{info.HairFlip != 0U ? -1.0f : 1.0f, 1.0f, 1.0f};

    // 1. Build 2D projected textures.
    FloatImage facelineTex;
    BuildFacelineTexture(st, info, facelineTex);

    FloatImage maskTex;
    BuildMaskTexture(st, info, maskTex);

    FloatImage noselineTex;
    if (st.TextureHeader.NoseLine[noseIdx].Common.Size != 0U) {
        BuildSingleModulatedImage(st.TexturePath, st.TextureHeader.NoseLine[noseIdx],
                                  ModulationMode::AlphaTexture, kBlackLinear, st.TexIsLinear,
                                  noselineTex);
    }

    FloatImage glassTex;
    if (info.GlassesStyle != 0U && info.GlassesStyle < 20U) {
        BuildSingleModulatedImage(st.TexturePath, st.TextureHeader.Glass[info.GlassesStyle],
                                  ModulationMode::LuminanceAlphaTexture, glassCol, st.TexIsLinear,
                                  glassTex);
    }

    FloatImage hatTex;
    if (st.ShapeHeader.HatNormal[hairIdx].Common.Size != 0U &&
        st.TextureHeader.Hat[hairIdx].Common.Size != 0U) {
        BuildSingleModulatedImage(st.TexturePath, st.TextureHeader.Hat[hairIdx],
                                  ModulationMode::LuminanceTexture, shirtCol, st.TexIsLinear,
                                  hatTex);
    }

    // 2. Load 3D shapes.
    Mesh3D faceMesh;
    if (!LoadShapeMesh(st.ShapePath, st.ShapeHeader.FaceLine[faceIdx], {0.0f, 0.0f, 0.0f},
                       {1.0f, 1.0f, 1.0f}, faceMesh)) {
        return false;
    }
    faceMesh.BaseColor = skinCol;
    faceMesh.Texture = &facelineTex;

    Mesh3D foreheadMesh;
    const bool hasForehead = LoadShapeMesh(
        st.ShapePath, st.ShapeHeader.ForeheadNormal[hairIdx], hairT, hairScale, foreheadMesh);
    foreheadMesh.BaseColor = skinCol;

    Mesh3D hairMesh;
    const bool hasHair = LoadShapeMesh(
        st.ShapePath, st.ShapeHeader.HairNormal[hairIdx], hairT, hairScale, hairMesh);
    hairMesh.BaseColor = hairCol;
    hairMesh.UseSpecular = true;

    const float noseScaleF = 0.175f * static_cast<float>(info.NoseSize) + 0.4f;
    const Vec3 nosePos{
        noseT.x,
        noseT.y + (static_cast<float>(info.NosePosY) - 8.0f) * -1.5f,
        noseT.z,
    };
    const Vec3 noseScale{noseScaleF, noseScaleF, noseScaleF};

    Mesh3D noseMesh;
    const bool hasNose = LoadShapeMesh(
        st.ShapePath, st.ShapeHeader.Nose[noseIdx], nosePos, noseScale, noseMesh);
    noseMesh.BaseColor = skinCol;

    Mesh3D beardMesh;
    bool hasBeard = false;
    if (info.BeardStyle >= 1U && info.BeardStyle < 4U) {
        hasBeard = LoadShapeMesh(
            st.ShapePath, st.ShapeHeader.Beard[info.BeardStyle], beardT, {1.0f, 1.0f, 1.0f},
            beardMesh);
        beardMesh.BaseColor = beardCol;
    }

    Mesh3D hatMesh;
    const bool hasHat = LoadShapeMesh(
        st.ShapePath, st.ShapeHeader.HatNormal[hairIdx], hairT, hairScale, hatMesh);
    hatMesh.BaseColor = shirtCol;
    if (hatTex.Width > 0U) {
        hatMesh.Texture = &hatTex;
    }

    Mesh3D maskMesh;
    const bool hasMask = LoadShapeMesh(
        st.ShapePath, st.ShapeHeader.Mask[faceIdx], {0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f},
        maskMesh);
    maskMesh.Texture = &maskTex;
    maskMesh.IsDecal = true;
    maskMesh.Premultiplied = true;
    maskMesh.ZBias = -0.0008f;

    Mesh3D noseLineMesh;
    bool hasNoseLine = false;
    if (noselineTex.Width > 0U) {
        hasNoseLine = LoadShapeMesh(
            st.ShapePath, st.ShapeHeader.NoseLine[noseIdx], nosePos, noseScale, noseLineMesh);
        noseLineMesh.Texture = &noselineTex;
        noseLineMesh.IsDecal = true;
        noseLineMesh.ZBias = -0.0012f;
    }

    Mesh3D glassMesh;
    bool hasGlass = false;
    if (info.GlassesStyle != 0U && glassTex.Width > 0U) {
        const float gs = 0.15f * static_cast<float>(info.GlassesSize) + 0.4f;
        const Vec3 gPos{
            noseT.x,
            noseT.y + (static_cast<float>(info.GlassesPosY) - 11.0f) * -1.5f + 5.0f,
            noseT.z + 2.0f,
        };
        hasGlass = LoadShapeMesh(
            st.ShapePath, st.ShapeHeader.Glasses[0], gPos, {gs, gs, gs}, glassMesh);
        glassMesh.Texture = &glassTex;
        glassMesh.IsDecal = true;
        glassMesh.ZBias = -0.0015f;
    }

    // 3. Compute canonical FaceLine and full-head bounding boxes.
    auto updateBounds = [](const Mesh3D& m, Vec3& lo, Vec3& hi) {
        for (const auto& v : m.Vertices) {
            lo.x = std::min(lo.x, v.Pos.x);
            lo.y = std::min(lo.y, v.Pos.y);
            lo.z = std::min(lo.z, v.Pos.z);
            hi.x = std::max(hi.x, v.Pos.x);
            hi.y = std::max(hi.y, v.Pos.y);
            hi.z = std::max(hi.z, v.Pos.z);
        }
    };
    Vec3 faceMin{1e9f, 1e9f, 1e9f};
    Vec3 faceMax{-1e9f, -1e9f, -1e9f};
    updateBounds(faceMesh, faceMin, faceMax);

    Vec3 allMin = faceMin;
    Vec3 allMax = faceMax;
    if (hasForehead) updateBounds(foreheadMesh, allMin, allMax);
    if (hasHair) updateBounds(hairMesh, allMin, allMax);
    if (hasNose) updateBounds(noseMesh, allMin, allMax);
    if (hasBeard) updateBounds(beardMesh, allMin, allMax);
    if (hasHat) updateBounds(hatMesh, allMin, allMax);
    if (hasGlass) updateBounds(glassMesh, allMin, allMax);

    Mesh3D neckMesh;
    Mesh3D shirtMesh;
    BuildNeckAndShirtMeshes(faceMin, faceMax, info.Gender, skinCol, shirtCol, neckMesh, shirtMesh);

    // 4. Portrait camera framing matching Nintendo Switch Mii Editor thumbnails.
    const float faceH = std::max(faceMax.y - faceMin.y, 35.0f);
    const float baseBottomY = faceMin.y - faceH * 0.23f;
    const float baseTopY = std::max(faceMax.y + faceH * 0.25f, allMax.y + faceH * 0.10f);
    float halfH = 0.5f * (baseTopY - baseBottomY);
    const float maxHalfW = std::max(std::abs(allMin.x), std::abs(allMax.x)) * 1.15f;
    if (maxHalfW > halfH) {
        halfH = maxHalfW;
    }
    const float targetY = baseBottomY + halfH;
    constexpr float kFovYDeg = 24.0f;
    const float camZ =
        halfH / std::tan(kFovYDeg * (kPi / 360.0f)) + std::max(allMax.z, 0.0f) * 0.45f;

    PortraitCamera cam;
    cam.Init({0.0f, targetY + faceH * 0.03f, camZ}, {0.0f, targetY, 0.0f}, kFovYDeg);

    // 5. Render at 2x2 SSAA and downsample with premultiplied box filter.
    const uint32_t ss = (size <= 160U) ? 2U : 1U;
    const uint32_t renderSize = size * ss;
    Framebuffer fb;
    fb.Reset(renderSize, renderSize);

    // Opaque pass first (Z-buffered).
    RasterizeMesh(fb, cam, neckMesh);
    RasterizeMesh(fb, cam, shirtMesh);
    RasterizeMesh(fb, cam, faceMesh);
    if (hasForehead) RasterizeMesh(fb, cam, foreheadMesh);
    if (hasHair) RasterizeMesh(fb, cam, hairMesh);
    if (hasNose) RasterizeMesh(fb, cam, noseMesh);
    if (hasBeard) RasterizeMesh(fb, cam, beardMesh);
    if (hasHat) RasterizeMesh(fb, cam, hatMesh);

    // Transparent decal pass (depth-tested against face + hair bangs!).
    if (hasMask) RasterizeMesh(fb, cam, maskMesh);
    if (hasNoseLine) RasterizeMesh(fb, cam, noseLineMesh);
    if (hasGlass) RasterizeMesh(fb, cam, glassMesh);

    // 6. Downsample & convert linear -> sRGB RGBA8.
    outRgba8.assign(static_cast<size_t>(size) * size * 4U, 0U);
    const float invSamples = 1.0f / static_cast<float>(ss * ss);
    for (uint32_t y = 0U; y < size; ++y) {
        for (uint32_t x = 0U; x < size; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f, a = 0.0f;
            for (uint32_t sy = 0U; sy < ss; ++sy) {
                for (uint32_t sx = 0U; sx < ss; ++sx) {
                    const Vec4& c = fb.Color[static_cast<size_t>(y * ss + sy) * renderSize + (x * ss + sx)];
                    r += c.r;
                    g += c.g;
                    b += c.b;
                    a += c.a;
                }
            }
            r *= invSamples;
            g *= invSamples;
            b *= invSamples;
            a *= invSamples;

            const size_t dstIdx = (static_cast<size_t>(y) * size + x) * 4U;
            if (a > 1e-4f) {
                outRgba8[dstIdx + 0U] = LinearToSrgbByte(r / a);
                outRgba8[dstIdx + 1U] = LinearToSrgbByte(g / a);
                outRgba8[dstIdx + 2U] = LinearToSrgbByte(b / a);
                outRgba8[dstIdx + 3U] =
                    static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(a * 255.0f)), 0, 255));
            }
        }
    }
    return true;
}

} // namespace MiiModelRenderer
} // namespace StarboardCtr
