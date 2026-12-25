// Switch thread policy (sm3dl_switch_thread_layout.h): role ->
// priority/cores per layout, parsing of config/thread_layout.
#include "sm3dl_switch_thread_layout.h"
#include "../../../runtime/three_ds_recomp/include/fast/backends/pica_ab_cycle.h"

#include <cstdlib>
#include <cstring>
#include <iostream>

namespace {

using namespace Sm3dlNativeGame;

void Require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "sm3dl_switch_thread_layout_tests: " << message << '\n';
        std::exit(1);
    }
}

constexpr uint32_t kAllCores = 0x7U;

SwitchThreadPlacement Place(SwitchThreadLayout layout, SwitchThreadRole role,
                            uint32_t mask = kAllCores) {
    return ResolveSwitchThreadPlacement(layout, role, mask);
}

void TestParse() {
    auto config = ParseSwitchThreadLayoutConfig("");
    Require(config.Valid && config.Layout == SwitchThreadLayout::Fixed &&
                config.PacerSpinMicroseconds == 1000,
            "empty file must be fixed with 1000 us pacer spin");
    config = ParseSwitchThreadLayoutConfig("float\n");
    Require(config.Valid && config.Layout == SwitchThreadLayout::Float &&
                config.PacerSpinMicroseconds == 1000,
            "float");
    config = ParseSwitchThreadLayoutConfig("plan0\n");
    Require(config.Valid && config.Layout == SwitchThreadLayout::PlanCore0 &&
                config.PacerSpinMicroseconds == 1000 &&
                std::strcmp(SwitchThreadLayoutName(config.Layout), "plan0") == 0,
            "plan0 layout must parse with 1000 us pacer spin");
    config = ParseSwitchThreadLayoutConfig("plan0 pacer_spin_us=120");
    Require(config.Valid && config.Layout == SwitchThreadLayout::PlanCore0 &&
                config.PacerSpinMicroseconds == 120,
            "plan0 layout must accept explicit pacer_spin_us");
    config = ParseSwitchThreadLayoutConfig("legacy");
    Require(config.Valid && config.Layout == SwitchThreadLayout::Legacy &&
                config.PacerSpinMicroseconds == 1000,
            "legacy must use 1000 us pacer spin to absorb Horizon wake jitter");
    config = ParseSwitchThreadLayoutConfig("float pacer_spin_us=200\r\n");
    Require(config.Valid && config.Layout == SwitchThreadLayout::Float &&
                config.PacerSpinMicroseconds == 200,
            "explicit spin after the mode");
    config = ParseSwitchThreadLayoutConfig("legacy,pacer_spin_us=0");
    Require(config.Valid && config.PacerSpinMicroseconds == 0,
            "explicit spin overrides the legacy default");
    config = ParseSwitchThreadLayoutConfig("pacer_spin_us=50");
    Require(config.Valid && config.Layout == SwitchThreadLayout::Fixed &&
                config.PacerSpinMicroseconds == 50,
            "spin alone keeps fixed");
    config = ParseSwitchThreadLayoutConfig("turbo");
    Require(!config.Valid && config.Layout == SwitchThreadLayout::Fixed,
            "unknown mode falls back to fixed, marked invalid");
    config = ParseSwitchThreadLayoutConfig("fixed pacer_spin_us=abc");
    Require(!config.Valid && config.PacerSpinMicroseconds == 1000,
            "bad spin value is ignored");
    config = ParseSwitchThreadLayoutConfig("fixed pacer_spin_us=99999");
    Require(!config.Valid && config.PacerSpinMicroseconds == 1000,
            "spin above 4 ms is refused");
}

// What must never happen in any layout: a service thread on the game's core
// or with a priority that can preempt render/plans/audio;
// render/plans above the game; audio below the render thread.
void TestInvariants() {
    for (const auto layout :
         {SwitchThreadLayout::Fixed, SwitchThreadLayout::Float,
          SwitchThreadLayout::Legacy, SwitchThreadLayout::PlanCore0}) {
        const auto game = Place(layout, SwitchThreadRole::Game);
        const auto render = Place(layout, SwitchThreadRole::Render);
        const auto plan = Place(layout, SwitchThreadRole::PicaPlan);
        const auto gx = Place(layout, SwitchThreadRole::PicaFrontend);
        const auto preprep = Place(layout, SwitchThreadRole::StepPrePrepare);
        const auto audio = Place(layout, SwitchThreadRole::HostAudio);
        const auto sdlAudio = Place(layout, SwitchThreadRole::SdlAudio);
        const auto service = Place(layout, SwitchThreadRole::Service);
        Require(game.CoreMask == 0x1U && game.IdealCore == 0, "game owns core 0");
        Require((render.CoreMask & 0x1U) == 0U && (gx.CoreMask & 0x1U) == 0U &&
                    (audio.CoreMask & 0x1U) == 0U && (sdlAudio.CoreMask & 0x1U) == 0U &&
                    (service.CoreMask & 0x1U) == 0U,
                "render, GX, audio and service may never run on the game's core");
        if (layout != SwitchThreadLayout::PlanCore0) {
            Require((plan.CoreMask & 0x1U) == 0U,
                    "plan worker stays off core 0 unless plan0 is active");
        } else {
            Require(plan.CoreMask == 0x7U && plan.IdealCore == 0,
                    "plan0 widens plan worker to cores 0|1|2 with ideal core 0");
        }
        Require(render.Priority >= game.Priority && plan.Priority > render.Priority,
                "render not above the game, plan worker below render");
        Require(audio.Priority < render.Priority && sdlAudio.Priority < render.Priority,
                "audio must preempt the render thread");
        Require(render.CoreMask != 0U &&
                    (render.CoreMask & (1U << render.IdealCore)) != 0U,
                "render ideal core inside its mask");
        if (layout != SwitchThreadLayout::Legacy) {
            Require(render.Priority < gx.Priority && gx.Priority < plan.Priority,
                    "render must preempt GX worker on core 2, and GX must stay above plan worker");
            Require(preprep.Priority == kSwitchPicaPlanPriority &&
                        preprep.Priority > render.Priority &&
                        preprep.Priority > gx.Priority &&
                        preprep.Priority > game.Priority &&
                        preprep.Priority > audio.Priority &&
                        preprep.Priority < service.Priority,
                    "StepPrePrepare runs at 0x2E, strictly below render/gx/game/audio and above service");
            Require(preprep.CoreMask == 0x7U && preprep.IdealCore == 0,
                    "StepPrePrepare floats across cores 0|1|2 with ideal core 0");
            Require(service.Priority == kSwitchServicePriority &&
                        service.Priority > plan.Priority,
                    "service threads below every thread that matters");
            Require(service.CoreMask == 0x6U, "service threads float on cores 1|2");
            Require(sdlAudio.CoreMask == 0x2U && sdlAudio.IdealCore == 1,
                    "SDL audio joins the host audio on core 1");
        }
    }
}

void TestLayouts() {
    auto render = Place(SwitchThreadLayout::Fixed, SwitchThreadRole::Render);
    Require(render.CoreMask == 0x4U && render.IdealCore == 2 &&
                render.Priority == 0x2C,
            "fixed: render pinned to core 2 at 0x2C");
    auto plan = Place(SwitchThreadLayout::Fixed, SwitchThreadRole::PicaPlan);
    Require(plan.CoreMask == 0x6U && plan.IdealCore == 2 && plan.Priority == 0x2E,
            "fixed: plan worker on cores 1|2, ideal 2 (beside the render thread)");
    const auto gx = Place(SwitchThreadLayout::Fixed, SwitchThreadRole::PicaFrontend);
    Require(gx.CoreMask == 0x6U && gx.IdealCore == 1 && gx.Priority == 0x2D,
            "fixed: GX worker on cores 1|2, ideal 1 at 0x2D");
    for (const auto role :
         {SwitchThreadRole::Game, SwitchThreadRole::Render,
          SwitchThreadRole::PicaFrontend, SwitchThreadRole::HostAudio,
          SwitchThreadRole::SdlAudio, SwitchThreadRole::Service}) {
        const auto a = Place(SwitchThreadLayout::Fixed, role);
        const auto b = Place(SwitchThreadLayout::PlanCore0, role);
        Require(a.Priority == b.Priority && a.IdealCore == b.IdealCore &&
                    a.CoreMask == b.CoreMask,
                "plan0 must match fixed on every role except PicaPlan");
    }
    plan = Place(SwitchThreadLayout::PlanCore0, SwitchThreadRole::PicaPlan);
    Require(plan.CoreMask == 0x7U && plan.IdealCore == 0 && plan.Priority == 0x2E,
            "plan0: plan worker on cores 0|1|2, ideal 0 at 0x2E");
    render = Place(SwitchThreadLayout::Float, SwitchThreadRole::Render);
    Require(render.CoreMask == 0x6U && render.IdealCore == 2,
            "float: render may run on cores 1|2, ideal 2");
    plan = Place(SwitchThreadLayout::Float, SwitchThreadRole::PicaPlan);
    Require(plan.CoreMask == 0x6U && plan.IdealCore == 1,
            "float: plan worker on cores 1|2, ideal 1");
    const auto audio = Place(SwitchThreadLayout::Float, SwitchThreadRole::HostAudio);
    Require(audio.CoreMask == 0x2U, "audio stays pinned in float");
    // Legacy = the previous code exactly.
    const auto service = Place(SwitchThreadLayout::Legacy, SwitchThreadRole::Service);
    Require(service.Priority == 0x2C && service.IdealCore == -2 && service.CoreMask == 0U,
            "legacy: new pthreads at the game's priority, alternating cores");
    const auto sdl = Place(SwitchThreadLayout::Legacy, SwitchThreadRole::SdlAudio);
    Require(sdl.Priority == 0x2B && sdl.IdealCore == -1 && sdl.CoreMask == 0U,
            "legacy: SDL audio keeps its creation core");
}

void TestProcessMask() {
    // Process without core 2: fixed leaves the render thread alone; float
    // keeps core 1.
    auto render = Place(SwitchThreadLayout::Fixed, SwitchThreadRole::Render, 0x3U);
    Require(render.CoreMask == 0U && render.IdealCore == -1,
            "fixed render without core 2: affinity left alone");
    render = Place(SwitchThreadLayout::Float, SwitchThreadRole::Render, 0x3U);
    Require(render.CoreMask == 0x2U && render.IdealCore == 1,
            "float render without core 2: core 1 is ideal");
    const auto game = Place(SwitchThreadLayout::Fixed, SwitchThreadRole::Game, 0x6U);
    Require(game.CoreMask == 0U && game.IdealCore == -1,
            "game without core 0: affinity left alone");
    const auto planNoCore0 = Place(SwitchThreadLayout::PlanCore0, SwitchThreadRole::PicaPlan, 0x6U);
    Require(planNoCore0.CoreMask == 0x6U && planNoCore0.IdealCore == 1,
            "plan0 without core 0 falls back to cores 1|2 with ideal core 1");
}

void TestAbCyclePlan0() {
    const auto baseFixed = ResolvePicaPlanPlacement(SwitchThreadLayout::Fixed, false, kAllCores);
    Require(baseFixed.CoreMask == 0x6U && baseFixed.IdealCore == 2,
            "untoggled fixed keeps PicaPlan on cores 1|2 ideal 2");
    const auto toggledFixed = ResolvePicaPlanPlacement(SwitchThreadLayout::Fixed, true, kAllCores);
    Require(toggledFixed.CoreMask == 0x7U && toggledFixed.IdealCore == 0 &&
                toggledFixed.Priority == kSwitchPicaPlanPriority,
            "toggled fixed widens PicaPlan to cores 0|1|2 ideal 0");
    const auto toggledPlan0 = ResolvePicaPlanPlacement(SwitchThreadLayout::PlanCore0, true, kAllCores);
    Require(toggledPlan0.CoreMask == 0x6U && toggledPlan0.IdealCore == 2,
            "toggled plan0 switches PicaPlan back to fixed (cores 1|2 ideal 2)");

    const auto ab = Fast::PicaAbCycle::ParseConfig("8 plan0");
    Require(ab.Enabled && ab.Variants.size() == 1U &&
                std::strcmp(ab.Variants[0].Name, "plan0") == 0 &&
                ab.Variants[0].Bits == Fast::PicaAbCycle::kPlanCore0,
            "ab_cycle must recognize variant name plan0");
}

} // namespace

int main() {
    TestParse();
    TestInvariants();
    TestLayouts();
    TestProcessMask();
    TestAbCyclePlan0();
    std::cout << "sm3dl_switch_thread_layout_tests: ok\n";
    return 0;
}
