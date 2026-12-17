#pragma once

// Comparison cycle (config/ab_cycle on the console, SM3DL_AB_CYCLE on the
// desktop): for the first minutes of a run the program turns one switch at a
// time to the opposite of its configured value, a few seconds each, and
// writes which variant was active into logs/perf.txt next to the GPU times.
// One run on a console then measures every listed switch in the scenes the
// player went through; no file has to be edited between runs.
//
// The switches a variant can turn (each site reads its configured value and
// applies Toggled()):
//   shader   fragment arithmetic exact <-> fast (both packs are loaded)
//   clip     config/single_screen_clip
//   alpha0   config/deko3d_alpha_zero_drop
//   barrier  config/deko3d_scanout_barrier (full <-> fragments)
//   fbc      config/deko3d_fb_compression (the top-screen targets are made
//            again when it turns)
//   tight    config/single_screen_clip 1 <-> 2 (clip at the element's bounds)
//   sky      config/sky_last (the sky issued after the opaque geometry)
//   prepass  config/depth_prepass (a depth-only pass of the opaque geometry)
//   lead     config/fps60_lead (60 pictures per second: the step picture is
//            the newest step, the in-between picture half a step ahead)
//   submit   config/deko3d_early_submit (the scene goes to the GPU in parts
//            while the render thread records the rest)
//   rigid    config/interp_rigid (root-relative rigid bone palette blend)
//   texunwrap config/interp_tex_unwrap (texture scroll unwrap of the in-between pictures)
//   caches   new widened/multi-slot render, plan, and submission caches
//            (base = new right-sized caches on; caches = v68 cache sizes and
//            1-slot uniform dedup)
//
// The file's text: "<minutes> <name> <name> ..." (all optional). Default: 8
// minutes, variants shader clip alpha0 tight (barrier and fbc only by name: the
// barrier costs under 0.1 ms on the console, and compression with picture
// copies is untested on hardware). Variant 0 is always the
// configured state ("base") and is visited between the others, so every
// variant has base intervals next to it in time.
//
// The driver (sm3dl_native_a32_window_frame.cpp) advances at the perf
// window's boundaries, so one perf interval never mixes two variants.

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#if defined(__SWITCH__)
#include "fast/backends/gfx_deko3d.h"
#endif

namespace Fast::PicaAbCycle {

enum Bit : uint32_t {
    kShader = 1U << 0,
    kClip = 1U << 1,
    kAlphaZero = 1U << 2,
    kBarrier = 1U << 3,
    kFbCompression = 1U << 4,
    kTightClip = 1U << 5,
    kSkyLast = 1U << 6,
    kDepthPrepass = 1U << 7,
    kLead = 1U << 8,
    kParticles = 1U << 9,
    kStencil = 1U << 10,
    kGxHold = 1U << 11,
    kHalfLead = 1U << 12,
    kFrameDelay = 1U << 13,
    kFlat = 1U << 14,
    kEarlySubmit = 1U << 15,
    // The game's right-eye draw list (ctr_right_eye_skip.h).
    kRightEye = 1U << 16,
    // Plan worker core mask 0|1|2 with ideal core 0 (sm3dl_switch_threads.h).
    kPlanCore0 = 1U << 17,
    // Root-relative rigid bone palette interpolation (config/interp_rigid, B37).
    kRigid = 1U << 18,
    // Widened/multi-slot render, plan, and submission caches (B38).
    kCaches = 1U << 19,
    // Texture scroll unwrap of the in-between pictures (config/interp_tex_unwrap,
    // B42: the World 6-1 waterfall); also the settings menu's "Waterfall fix".
    kTexUnwrap = 1U << 20,
    // Built-in 2D UI & artwork upscaling (config/ui_upscale).
    kUiUpscale = 1U << 21,
    // Optional FXAA edge smoothing in the deko3d scanout pass (config/fxaa).
    kFxaa = 1U << 22,
    // Live toggle for user-installed HD texture packs (config/hd_textures).
    kHdTextures = 1U << 23,
    // Live toggle to disable PICA distance fog without shader recompilation (config/distance_fog).
    kDisableFog = 1U << 24,
};

struct Variant {
    const char* Name;
    uint32_t Bits;
};

inline constexpr std::array<Variant, 25> kKnownVariants{{
    {"shader", kShader},
    {"clip", kClip},
    {"alpha0", kAlphaZero},
    {"tight", kTightClip},
    {"barrier", kBarrier},
    {"fbc", kFbCompression},
    {"sky", kSkyLast},
    {"prepass", kDepthPrepass},
    {"lead", kLead},
    {"particles", kParticles},
    {"stencil", kStencil},
    {"gxhold", kGxHold},
    {"halflead", kHalfLead},
    {"framedelay", kFrameDelay},
    {"flat", kFlat},
    {"submit", kEarlySubmit},
    {"righteye", kRightEye},
    {"plan0", kPlanCore0},
    {"rigid", kRigid},
    {"caches", kCaches},
    {"texunwrap", kTexUnwrap},
    {"uiupscale", kUiUpscale},
    {"fxaa", kFxaa},
    {"hdtextures", kHdTextures},
    {"nofog", kDisableFog},
}};

struct Config {
    bool Enabled = false;
    double Minutes = 8.0;
    std::vector<Variant> Variants; // without base
    bool UsesShader = false;
};

inline Config ParseConfig(const std::string& text) {
    Config config;
    config.Enabled = true;
    std::istringstream words(text);
    std::string word;
    bool first = true;
    while (words >> word) {
        if (first) {
            first = false;
            char* end = nullptr;
            const double minutes = std::strtod(word.c_str(), &end);
            if (end != word.c_str() && *end == '\0') {
                if (minutes > 0.0) config.Minutes = minutes;
                continue;
            }
        }
        for (const auto& known : kKnownVariants) {
            if (word == known.Name) {
                config.Variants.push_back(known);
            }
        }
    }
    if (config.Variants.empty()) {
        config.Variants.assign(kKnownVariants.begin(), kKnownVariants.begin() + 4);
    }
    for (const auto& variant : config.Variants) {
        config.UsesShader |= (variant.Bits & kShader) != 0U;
    }
    return config;
}

// Read once (any thread; the first caller reads the file).
inline const Config& GetConfig() {
    static const Config config = [] {
#if defined(__SWITCH__)
        std::ifstream file(Fast::Deko3d::SwitchPath("config/ab_cycle"));
        if (!file) return Config{};
        std::stringstream text;
        text << file.rdbuf();
        return ParseConfig(text.str());
#else
        const char* value = std::getenv("SM3DL_AB_CYCLE");
        if (value == nullptr) return Config{};
        return ParseConfig(value);
#endif
    }();
    return config;
}

struct State {
    std::atomic<uint32_t> Bits{0U};
    // 0: base; n: Variants[n - 1]. For the log and the on-screen label.
    std::atomic<uint32_t> Index{0U};
    std::atomic<bool> Running{false};
    // The in-game settings menu (sm3dl_native_settings_menu.h) turns the
    // same switches: MenuBits are the bits it has turned from their
    // configured state, MenuTouched the bits of every switch it changed in
    // this run. The menu's choice wins over the cycle for those switches
    // (the driver skips variants that use them).
    std::atomic<uint32_t> MenuBits{0U};
    std::atomic<uint32_t> MenuTouched{0U};
};
inline State gState;

[[nodiscard]] inline bool Toggled(uint32_t bit) noexcept {
    const uint32_t cycle = gState.Bits.load(std::memory_order_relaxed) &
                           ~gState.MenuTouched.load(std::memory_order_relaxed);
    return ((cycle ^ gState.MenuBits.load(std::memory_order_relaxed)) & bit) != 0U;
}

// True when the widened/multi-slot render, plan, and submission caches are
// active (default off so runs keep the compact v68 cache sizes and 1-slot
// uniform dedup; toggled on by the "caches" comparison-cycle variant for
// console A/B measurement).
[[nodiscard]] inline bool UseNewCaches() noexcept {
    return Toggled(kCaches);
}

// The sequence base, v1, base, v2, ...: `step` counts variant slots.
[[nodiscard]] inline uint32_t IndexOfStep(uint64_t step, size_t variantCount) noexcept {
    if (variantCount == 0U || (step & 1U) == 0U) return 0U;
    return static_cast<uint32_t>((step / 2U) % variantCount) + 1U;
}

[[nodiscard]] inline const char* NameOfIndex(const Config& config, uint32_t index) noexcept {
    if (index == 0U || index > config.Variants.size()) return "base";
    return config.Variants[index - 1U].Name;
}

} // namespace Fast::PicaAbCycle
