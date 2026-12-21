#pragma once
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>

#include "fast/backends/pica_ab_cycle.h"
#if defined(__SWITCH__)
#include "starboard_title_hooks.h"
#endif

namespace Sm3dlNativeGame::TevExpressions {
inline constexpr const char* ByteRoundHelpers =
    "vec3 byteround3(vec3 value) { precise vec3 scaled=value*255.0; precise vec3 biased=scaled+0.5; return floor(biased)/255.0; }\n"
    "float byteround1(float value) { precise float scaled=value*255.0; precise float biased=scaled+0.5; return floor(biased)/255.0; }\n";
// Fast fragment arithmetic (opt-in, FragmentFastMath()): colours are not
// rounded to bytes between combiner stages (the colour target rounds the
// final value; alpha keeps its rounding, so the alpha test and the blend
// factor are unchanged) and textures are sampled with the GPU's own level
// selection. The texts differ only in these helper definitions, so
// port/fast-shader-texts.py derives them from the exact ones offline.
inline constexpr const char* ByteRoundHelpersFast =
    "vec3 byteround3(vec3 value) { return value; }\n"
    "float byteround1(float value) { precise float scaled=value*255.0; precise float biased=scaled+0.5; return floor(biased)/255.0; }\n";
// Switch: on unless the file config/shader_fast starts with '0' (the default
// since 2026-12-08 19:26: about 45% fewer fragment instructions, run in every
// console session since 2026-11-28; the state is logged in deko3d.txt,
// "shaders: fragment arithmetic fast|exact"); desktop: SM3DL_SHADER_FAST=1.
// Read once; the deko3d backend reads the same file to pick
// shadercache/deko3d-fast.pack.
inline bool FragmentFastMathConfigured() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        std::ifstream file(
            StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("shader_fast"));
        if (!file) return true;
        char first = '1';
        file.get(first);
        return first != '0';
#else
        const char* value = std::getenv("SM3DL_SHADER_FAST");
        return value != nullptr && value[0] == '1';
#endif
    }();
    return enabled;
}
// The mode texts are generated in now: the configured one, or the other one
// while the comparison cycle (pica_ab_cycle.h) has turned it.
inline bool FragmentFastMath() {
    return FragmentFastMathConfigured() != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kShader);
}
inline std::string ConcatViews(std::string_view s0, std::string_view s1 = {},
                               std::string_view s2 = {}, std::string_view s3 = {},
                               std::string_view s4 = {}, std::string_view s5 = {},
                               std::string_view s6 = {}) {
    std::string out;
    out.reserve(s0.size() + s1.size() + s2.size() + s3.size() + s4.size() + s5.size() + s6.size());
    out.append(s0);
    out.append(s1);
    out.append(s2);
    out.append(s3);
    out.append(s4);
    out.append(s5);
    out.append(s6);
    return out;
}

inline std::string ColorModifier(std::string_view source, uint8_t modifier,
                          bool& supported) {
    switch (modifier) {
    case 0x0:
        return ConcatViews(source, ".rgb");
    case 0x1:
        return ConcatViews("(vec3(1.0) - ", source, ".rgb)");
    case 0x2:
        return ConcatViews(source, ".aaa");
    case 0x3:
        return ConcatViews("(vec3(1.0) - ", source, ".aaa)");
    case 0x4:
        return ConcatViews(source, ".rrr");
    case 0x5:
        return ConcatViews("(vec3(1.0) - ", source, ".rrr)");
    case 0x8:
        return ConcatViews(source, ".ggg");
    case 0x9:
        return ConcatViews("(vec3(1.0) - ", source, ".ggg)");
    case 0xC:
        return ConcatViews(source, ".bbb");
    case 0xD:
        return ConcatViews("(vec3(1.0) - ", source, ".bbb)");
    default:
        supported = false;
        return "vec3(0.0)";
    }
}

inline std::string AlphaModifier(std::string_view source, uint8_t modifier,
                          bool& supported) {
    switch (modifier) {
    case 0:
        return ConcatViews(source, ".a");
    case 1:
        return ConcatViews("(1.0 - ", source, ".a)");
    case 2:
        return ConcatViews(source, ".r");
    case 3:
        return ConcatViews("(1.0 - ", source, ".r)");
    case 4:
        return ConcatViews(source, ".g");
    case 5:
        return ConcatViews("(1.0 - ", source, ".g)");
    case 6:
        return ConcatViews(source, ".b");
    case 7:
        return ConcatViews("(1.0 - ", source, ".b)");
    default:
        supported = false;
        return "0.0";
    }
}

inline std::string ColorOperation(uint8_t operation, std::string_view a,
                           std::string_view b, std::string_view c,
                           bool& supported) {
    switch (operation) {
    case 0:
        return std::string(a);
    case 1:
        return ConcatViews(a, " * ", b);
    case 2:
        return ConcatViews(a, " + ", b);
    case 3:
        return ConcatViews(a, " + ", b, " - vec3(0.5)");
    case 4:
        return ConcatViews("mix(", b, ", ", a, ", ", c, ")");
    case 5:
        return ConcatViews(a, " - ", b);
    case 6:
    case 7:
        return ConcatViews("vec3(dot(", a, " - vec3(0.5), ", b, " - vec3(0.5)) * 4.0)");
    case 8:
        return ConcatViews("fma(", a, ", ", b, ", ", c, ")");
    case 9:
        return ConcatViews("min(", a, " + ", b, ", vec3(1.0)) * ", c);
    default:
        supported = false;
        return "vec3(0.0)";
    }
}

inline std::string AlphaOperation(uint8_t operation, std::string_view a,
                           std::string_view b, std::string_view c,
                           bool& supported) {
    switch (operation) {
    case 0:
        return std::string(a);
    case 1:
        return ConcatViews(a, " * ", b);
    case 2:
        return ConcatViews(a, " + ", b);
    case 3:
        return ConcatViews(a, " + ", b, " - 0.5");
    case 4:
        return ConcatViews("mix(", b, ", ", a, ", ", c, ")");
    case 5:
        return ConcatViews(a, " - ", b);
    case 8:
        return ConcatViews("fma(", a, ", ", b, ", ", c, ")");
    case 9:
        return ConcatViews("min(", a, " + ", b, ", 1.0) * ", c);
    default:
        supported = false;
        return "0.0";
    }
}
} // namespace Sm3dlNativeGame::TevExpressions
