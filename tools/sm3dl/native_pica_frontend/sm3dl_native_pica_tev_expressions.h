#pragma once
#include <atomic>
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
// Legacy v2..v7 fast fragment arithmetic: colours are not rounded to bytes
// between combiner stages while alpha keeps the legacy precise byte rounding.
// Kept bit-identical so existing Switch users updating .nro keep 100% cache
// hits against on-disk recipe 2..7 deko3d-fast.pack files with zero boot wait.
inline constexpr const char* ByteRoundHelpersFastLegacy =
    "vec3 byteround3(vec3 value) { return value; }\n"
    "float byteround1(float value) { precise float scaled=value*255.0; precise float biased=scaled+0.5; return floor(biased)/255.0; }\n";
// Maxwell v8 fast fragment arithmetic: colours are not rounded to bytes
// between combiner stages (the colour target rounds the final value; alpha
// keeps exact byte rounding with FMA + reciprocal multiply so the alpha test
// and the blend factor are unchanged) and textures are sampled with the GPU's
// own level selection.
inline constexpr const char* ByteRoundHelpersFast =
    "vec3 byteround3(vec3 value) { return value; }\n"
    "float byteround1(float value) { return floor(fma(value, 255.0, 0.5)) * (1.0 / 255.0); }\n";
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
namespace Detail {
inline std::atomic<int8_t>& FastMathV8Override() noexcept {
    // -1 = unset (platform/env default), 0 = legacy v2..v7 fast-math, 1 = Maxwell v8 fast-math.
    static std::atomic<int8_t> state{-1};
    return state;
}
inline int8_t& ThreadLocalFastMathOverride() noexcept {
    // -1 = inherit global, 0 = force exact, 1 = force fast-math (thread-isolated).
    static thread_local int8_t state = -1;
    return state;
}
inline int8_t& ThreadLocalFastMathV8Override() noexcept {
    // -1 = inherit global, 0 = force v7 legacy, 1 = force v8 Maxwell (thread-isolated).
    static thread_local int8_t state = -1;
    return state;
}
} // namespace Detail

// The mode texts are generated in now: thread-local override if active, else
// the configured one (or the other one while pica_ab_cycle has turned it).
inline bool FragmentFastMath() {
    const int8_t tl = Detail::ThreadLocalFastMathOverride();
    if (tl >= 0) {
        return tl != 0;
    }
    return FragmentFastMathConfigured() != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kShader);
}

// Selects whether fast-math specialized fragment codegen emits Maxwell v8 GLSL
// (early_fragment_tests, FMA byte rounding, branchless lighting/LUT decode,
// alpha_test=ALWAYS fold) or bit-identical legacy v2..v7 fast-math GLSL.
// Switch boot sets this from shadercache/precompile-fast.stamp before any GLSL
// is generated so existing recipe 2..7 packs boot immediately with 100% pack
// hit rate, while fresh installs and v8 packs run full Maxwell v8 codegen.
inline void SetFragmentFastMathV8Enabled(bool enabled) noexcept {
    Detail::FastMathV8Override().store(enabled ? 1 : 0, std::memory_order_release);
}

inline void ResetFragmentFastMathV8Override() noexcept {
    Detail::FastMathV8Override().store(-1, std::memory_order_release);
}

inline bool FragmentFastMathV8Configured() noexcept {
    const int8_t tl = Detail::ThreadLocalFastMathV8Override();
    if (tl >= 0) {
        return tl != 0;
    }
    const int8_t ov = Detail::FastMathV8Override().load(std::memory_order_acquire);
    if (ov >= 0) {
        return ov != 0;
    }
#if defined(__SWITCH__)
    return true;
#else
    const char* value = std::getenv("SM3DL_SHADER_FAST_V8");
    if (value != nullptr && value[0] == '0') {
        return false;
    }
    return true;
#endif
}

inline bool FragmentFastMathV8() {
    return FragmentFastMath() && FragmentFastMathV8Configured();
}

struct ScopedFragmentFastMathV8Override {
    int8_t Prev = -1;
    explicit ScopedFragmentFastMathV8Override(bool enabled) noexcept
        : Prev(Detail::FastMathV8Override().exchange(enabled ? 1 : 0, std::memory_order_acq_rel)) {}
    ~ScopedFragmentFastMathV8Override() {
        Detail::FastMathV8Override().store(Prev, std::memory_order_release);
    }
    ScopedFragmentFastMathV8Override(const ScopedFragmentFastMathV8Override&) = delete;
    ScopedFragmentFastMathV8Override& operator=(const ScopedFragmentFastMathV8Override&) = delete;
};

// Thread-isolated override for offline/background shader compilation so a
// background v8 upgrader can generate v8 GLSL concurrently while live gameplay
// threads remain strictly on the active session's v7 dialect with zero global
// state mutation.
struct ScopedThreadLocalFastMathDialect {
    int8_t PrevFast = -1;
    int8_t PrevV8 = -1;
    ScopedThreadLocalFastMathDialect(bool fastMath, bool fastMathV8) noexcept
        : PrevFast(Detail::ThreadLocalFastMathOverride()),
          PrevV8(Detail::ThreadLocalFastMathV8Override()) {
        Detail::ThreadLocalFastMathOverride() = fastMath ? 1 : 0;
        Detail::ThreadLocalFastMathV8Override() = fastMathV8 ? 1 : 0;
    }
    ~ScopedThreadLocalFastMathDialect() {
        Detail::ThreadLocalFastMathOverride() = PrevFast;
        Detail::ThreadLocalFastMathV8Override() = PrevV8;
    }
    ScopedThreadLocalFastMathDialect(const ScopedThreadLocalFastMathDialect&) = delete;
    ScopedThreadLocalFastMathDialect& operator=(const ScopedThreadLocalFastMathDialect&) = delete;
};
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
