#pragma once

// Distribution of the process threads across the Switch cores (Horizon).
// Only the policy: pure and testable on the host (sm3dl_switch_thread_layout_tests);
// sm3dl_switch_threads.cpp applies it.
//
// Rules of the Horizon scheduler that the policy follows:
// - lower priority = more urgent; only 0x3B shares time between threads of the
//   same priority. At any other priority, a busy thread blocks the threads of
//   equal or lower priority on the same core, even with other cores
//   idle (migration only happens at rescheduling points);
// - a thread with a mask of several cores can be moved to an idle
//   core; with a single-core mask, never.
//
// Layouts (file sdmc:/switch/sm3dl/config/thread_layout, first
// word; absent = fixed):
// - fixed  : game alone on core 0; render thread pinned to core 2; plan
//            worker with ideal core 2 and mask 1|2 (2026-11-27: on core 1 it
//            stayed behind the GX worker); host audio and SDL audio on core 1;
//            GX worker with ideal core 1 and mask 1|2; service threads
//            (log, Mesa shader cache, resources, loaders) at 0x3B
//            with mask 1|2: they never take the place of the threads that draw or play sound.
// - float  : like fixed, but render thread and plan worker with mask
//            1|2 (ideal cores 2 and 1): the kernel can move them to the free core.
//            (StevensND/nfsmw-nx: pinning the render thread made the worst case worse.)
// - legacy : the previous behavior, for A/B: every new pthread at the
//            game priority (0x2C), alternating cores 1/2; SDL audio
//            on the core it started on; 500 us spin in the pacer.
// Options after the mode: pacer_spin_us=N (busy wait before the pacer
// deadline; default 350 in fixed/float/plan0 to absorb Horizon svcSleepThread
// wake jitter without crossing 16.7 ms, and 500 in legacy).

#include <cstdint>
#include <string_view>

namespace Sm3dlNativeGame {

enum class SwitchThreadLayout : uint8_t { Fixed, Float, Legacy, PlanCore0 };

enum class SwitchThreadRole : uint8_t {
    Game,       // main thread: the game (guest CPU, DSP HLE, submission)
    Render,     // NativeRenderCommandStream: all of GL
    PicaPlan,   // pre-assembly of the PICA plans
    PicaFrontend, // GX requests off the game thread (sm3dl_native_pica_gx_worker.h)
    StepPrePrepare, // async Resolve + Prepare + Sample(0.5) off the render thread
    HostAudio,  // HostAudioStream: stretch, resampling, SDL queue
    SdlAudio,   // SDL audio thread (audren)
    Service,    // any other pthread (log, Mesa, resources, loaders)
    Count
};

inline constexpr int kSwitchGamePriority = 0x2C;
inline constexpr int kSwitchRenderPriority = 0x2C;
inline constexpr int kSwitchPicaFrontendPriority = 0x2D;
inline constexpr int kSwitchPicaPlanPriority = 0x2E;
inline constexpr int kSwitchAudioPriority = 0x2B;
// The only priority with time slicing; below all the others.
inline constexpr int kSwitchServicePriority = 0x3B;

struct SwitchThreadPlacement {
    int Priority = kSwitchServicePriority;
    // Ideal core (0-2); -1 = do not change the affinity; -2 = alternate 1/2 at
    // creation (legacy).
    int IdealCore = -1;
    uint32_t CoreMask = 0U;  // bits 0-2; 0 = do not change
};

struct SwitchThreadLayoutConfig {
    SwitchThreadLayout Layout = SwitchThreadLayout::Fixed;
    // Pacer busy wait before the deadline, in microseconds.
    int PacerSpinMicroseconds = 0;
    bool Valid = true;  // false: text not recognized (falls back to fixed)
};

[[nodiscard]] constexpr const char* SwitchThreadLayoutName(
    SwitchThreadLayout layout) noexcept {
    switch (layout) {
    case SwitchThreadLayout::Fixed: return "fixed";
    case SwitchThreadLayout::Float: return "float";
    case SwitchThreadLayout::Legacy: return "legacy";
    case SwitchThreadLayout::PlanCore0: return "plan0";
    }
    return "?";
}

[[nodiscard]] constexpr const char* SwitchThreadRoleName(
    SwitchThreadRole role) noexcept {
    switch (role) {
    case SwitchThreadRole::Game: return "game";
    case SwitchThreadRole::Render: return "render";
    case SwitchThreadRole::PicaPlan: return "plan";
    case SwitchThreadRole::PicaFrontend: return "gx";
    case SwitchThreadRole::StepPrePrepare: return "preprep";
    case SwitchThreadRole::HostAudio: return "audio";
    case SwitchThreadRole::SdlAudio: return "sdl_audio";
    case SwitchThreadRole::Service: return "service";
    case SwitchThreadRole::Count: break;
    }
    return "?";
}

[[nodiscard]] constexpr int DefaultSwitchPacerSpinMicroseconds(
    SwitchThreadLayout layout) noexcept {
    // Horizon OS svcSleepThread wake jitter is ~0.4-0.85 ms; waking 1000 us
    // (1.0 ms) before the refresh deadline and spinning with ARM64 yield
    // eliminates 17.0-17.4 ms frame overshoots while staying well inside
    // period / 8 (2.08 ms at 60 Hz).
    (void)layout;
    return 1000;
}

// Content of the config/thread_layout file. Empty = fixed.
[[nodiscard]] constexpr SwitchThreadLayoutConfig ParseSwitchThreadLayoutConfig(
    std::string_view text) noexcept {
    SwitchThreadLayoutConfig config;
    bool first = true;
    bool spinGiven = false;
    size_t position = 0;
    while (position < text.size()) {
        while (position < text.size() &&
               (text[position] == ' ' || text[position] == '\t' ||
                text[position] == '\r' || text[position] == '\n' ||
                text[position] == ',')) {
            ++position;
        }
        const size_t start = position;
        while (position < text.size() && text[position] != ' ' &&
               text[position] != '\t' && text[position] != '\r' &&
               text[position] != '\n' && text[position] != ',') {
            ++position;
        }
        const std::string_view token = text.substr(start, position - start);
        if (token.empty()) {
            break;
        }
        constexpr std::string_view kSpin = "pacer_spin_us=";
        if (token.substr(0, kSpin.size()) == kSpin) {
            const std::string_view digits = token.substr(kSpin.size());
            int value = 0;
            bool ok = !digits.empty() && digits.size() <= 5U;
            for (const char c : digits) {
                if (c < '0' || c > '9') {
                    ok = false;
                    break;
                }
                value = value * 10 + (c - '0');
            }
            if (ok && value <= 4000) {
                config.PacerSpinMicroseconds = value;
                spinGiven = true;
            } else {
                config.Valid = false;
            }
        } else if (first && token == "fixed") {
            config.Layout = SwitchThreadLayout::Fixed;
        } else if (first && token == "float") {
            config.Layout = SwitchThreadLayout::Float;
        } else if (first && token == "legacy") {
            config.Layout = SwitchThreadLayout::Legacy;
        } else if (first && token == "plan0") {
            config.Layout = SwitchThreadLayout::PlanCore0;
        } else {
            config.Valid = false;
        }
        first = false;
    }
    if (!spinGiven) {
        config.PacerSpinMicroseconds =
            DefaultSwitchPacerSpinMicroseconds(config.Layout);
    }
    return config;
}

// processMask: cores allowed to the process (bits 0-2). Cores outside it
// are removed from the mask; with no core left, the affinity stays as it is.
[[nodiscard]] constexpr SwitchThreadPlacement ResolveSwitchThreadPlacement(
    SwitchThreadLayout layout, SwitchThreadRole role,
    uint32_t processMask) noexcept {
    SwitchThreadPlacement placement;
    const bool legacy = layout == SwitchThreadLayout::Legacy;
    const bool floating = layout == SwitchThreadLayout::Float;
    const bool planCore0 = layout == SwitchThreadLayout::PlanCore0;
    switch (role) {
    case SwitchThreadRole::Game:
        placement = {kSwitchGamePriority, 0, 0x1U};
        break;
    case SwitchThreadRole::Render:
        placement = {kSwitchRenderPriority, 2, floating ? 0x6U : 0x4U};
        break;
    case SwitchThreadRole::PicaPlan:
        // fixed: ideal core 2, with the render thread it feeds (which is idle
        // most of a frame), and free to move to core 1. Core 1 alone left it
        // behind the GX worker (0x2D, about half a core): no time slicing at
        // these priorities, so it only ran when the worker waited.
        // plan0: widens the mask to cores 0|1|2 with ideal core 0; the game
        // thread keeps its higher priority (0x2C vs 0x2E), so the plan worker
        // runs on core 0 only while the game thread waits or sleeps.
        placement = planCore0 ? SwitchThreadPlacement{kSwitchPicaPlanPriority, 0, 0x7U}
                  : floating  ? SwitchThreadPlacement{kSwitchPicaPlanPriority, 1, 0x6U}
                              : SwitchThreadPlacement{kSwitchPicaPlanPriority, 2, 0x6U};
        break;
    case SwitchThreadRole::PicaFrontend:
        // Runs at 0x2D: strictly below Render (0x2C) so it can never starve
        // Core 2 when preempted off Core 1 by audio, above the plan worker
        // (0x2E), and free to move to core 2 while the render thread waits.
        placement = legacy ? SwitchThreadPlacement{kSwitchGamePriority, -2, 0U}
                           : SwitchThreadPlacement{kSwitchPicaFrontendPriority, 1, 0x6U};
        break;
    case SwitchThreadRole::StepPrePrepare:
        // Async visual transition worker (Resolve + Prepare + Sample): runs at
        // 0x2E (strictly below Audio 0x2B, Game/Render 0x2C, GX 0x2D) across
        // cores 0|1|2 (ideal core 0) so Render always preempts it immediately,
        // while StepPrePrepare can run on Core 2 during Render's idle pacer
        // wait and immediately finish when Render blocks on prePrepareDoneCv.
        placement = legacy ? SwitchThreadPlacement{kSwitchGamePriority, -2, 0U}
                           : SwitchThreadPlacement{kSwitchPicaPlanPriority, 0, 0x7U};
        break;
    case SwitchThreadRole::HostAudio:
        placement = {kSwitchAudioPriority, 1, 0x2U};
        break;
    case SwitchThreadRole::SdlAudio:
        placement = legacy ? SwitchThreadPlacement{kSwitchAudioPriority, -1, 0U}
                           : SwitchThreadPlacement{kSwitchAudioPriority, 1, 0x2U};
        break;
    case SwitchThreadRole::Service:
    case SwitchThreadRole::Count:
        placement = legacy
                        ? SwitchThreadPlacement{kSwitchGamePriority, -2, 0U}
                        : SwitchThreadPlacement{kSwitchServicePriority, 1, 0x6U};
        break;
    }
    if (placement.CoreMask != 0U) {
        placement.CoreMask &= processMask & 0x7U;
        if (placement.CoreMask == 0U) {
            placement.IdealCore = -1;
        } else if ((placement.CoreMask & (1U << placement.IdealCore)) == 0U) {
            // The ideal core must be in the mask: the lowest one left.
            for (int core = 0; core < 3; ++core) {
                if ((placement.CoreMask & (1U << core)) != 0U) {
                    placement.IdealCore = core;
                    break;
                }
            }
        }
    }
    return placement;
}

// Comparison-cycle variant `plan0`: toggles the plan worker between its
// configured placement and `PlanCore0` (when `PlanCore0` is configured,
// toggling switches back to `Fixed`).
[[nodiscard]] constexpr SwitchThreadPlacement ResolvePicaPlanPlacement(
    SwitchThreadLayout configured, bool toggled,
    uint32_t processMask) noexcept {
    const SwitchThreadLayout effective =
        configured == SwitchThreadLayout::PlanCore0
            ? (toggled ? SwitchThreadLayout::Fixed : SwitchThreadLayout::PlanCore0)
            : (toggled ? SwitchThreadLayout::PlanCore0 : configured);
    return ResolveSwitchThreadPlacement(effective, SwitchThreadRole::PicaPlan,
                                        processMask);
}

} // namespace Sm3dlNativeGame
