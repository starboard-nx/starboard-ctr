#include "ctr_single_screen_layout.h"
#include "sm3dl_native_controller_tap_latch.h"
#include "sm3dl_native_hid_edge_capture.h"
#include "sm3dl_native_a32_input.h"
#include "sm3dl_native_input_frame_delay.h"
#include "sm3dl_native_input_latency.h"
#include "starboard_button_mapping.h"
#include "starboard_single_joycon_mapping.h"
#include "starboard_title_hooks.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <nlohmann/json.hpp>

namespace {

using namespace Sm3dlNativeGame;

[[noreturn]] void Fail(std::string_view message) {
    std::cerr << "sm3dl_native_a32_input_tests: " << message << '\n';
    std::exit(1);
}

void Require(bool condition, std::string_view message) {
    if (!condition) {
        Fail(message);
    }
}

void WriteText(const std::filesystem::path& path, std::string_view text) {
    std::ofstream output(path, std::ios::trunc);
    Require(output.good(), "cannot create temporary timeline");
    output << text;
    Require(output.good(), "cannot write temporary timeline");
}

void RequireTouch(const NativeA32TouchMapping& touch, bool inside,
                  bool pressed, uint16_t x, uint16_t y,
                  std::string_view message) {
    Require(touch.Inside == inside && touch.Pressed == pressed &&
                touch.X == x && touch.Y == y,
            message);
}

class ControllerButtonSource final : public ThreeDsRecomp::Input::HostButtonSource {
  public:
    NativeGamepadButton Held = NativeGamepadButton::None;
    bool IsKeyboardKeyHeld(NativeKeyboardKey) const noexcept override { return false; }
    bool IsMouseButtonHeld(NativeMouseButton) const noexcept override { return false; }
    bool IsGamepadButtonHeld(NativeGamepadButton button) const noexcept override {
        return button == Held;
    }
};

void TestShoulderMappings() {
    using ThreeDsRecomp::Input::IsHostBindingHeld;
    constexpr std::array actions{NativeControlAction::L, NativeControlAction::R,
                                 NativeControlAction::Zl, NativeControlAction::Zr};
    constexpr std::array masks{NativeA32HidButtonMask(NativeA32HidButton::L),
                               NativeA32HidButtonMask(NativeA32HidButton::R),
                               NativeA32HidButtonMask(NativeA32HidButton::Zl),
                               NativeA32HidButtonMask(NativeA32HidButton::Zr)};
    std::array sources{NativeGamepadButton::LeftShoulder, NativeGamepadButton::RightShoulder,
                       NativeGamepadButton::LeftTrigger, NativeGamepadButton::RightTrigger};
    std::sort(sources.begin(), sources.end());
    unsigned permutations = 0;
    do {
        auto config = NativeControlPreset(NativeControlProfile::Controller);
        config.Profile = NativeControlProfile::Custom;
        for (size_t i = 0; i < actions.size(); ++i)
            config.Bindings[static_cast<size_t>(actions[i])].Gamepad = sources[i];
        std::string json, error;
        NativeControlConfig loaded;
        Require(SerializeNativeControlConfigText(config, &json, &error) &&
                    ParseNativeControlConfigText(json, &loaded, &error) && loaded == config,
                "custom shoulder mapping did not survive save/reload");
        ControllerButtonSource physical;
        for (size_t i = 0; i < actions.size(); ++i) {
            // Exercise the same host-binding -> title action -> native HID path as the window.
            for (const bool held : {true, true, false}) {
                physical.Held = held ? sources[i] : NativeGamepadButton::None;
                NativeControlHostInputState host;
                for (size_t j = 0; j < host.Actions.size(); ++j)
                    host.Actions[j] = IsHostBindingHeld(loaded.Bindings[j], {}, physical);
                const auto frame = MapNativeControlInput(loaded, host);
                Require(frame.Hid.Buttons == (held ? masks[i] : 0U),
                        "remapped shoulder lost ZL/ZR or leaked L/R into the item press");
            }
        }
        ++permutations;
    } while (std::next_permutation(sources.begin(), sources.end()));
    Require(permutations == 24U, "not all shoulder/trigger assignments were exercised");
}

// PollNativeA32Input's raw SDL layout (LusHostButtonSource): bits 0..14 are
// GamepadButton A..DpadRight, bit 30 = LeftTrigger, bit 31 = RightTrigger.
class RawSdlMaskSource final : public ThreeDsRecomp::Input::HostButtonSource {
  public:
    uint32_t Raw = 0U;
    bool IsKeyboardKeyHeld(NativeKeyboardKey) const noexcept override { return false; }
    bool IsMouseButtonHeld(NativeMouseButton) const noexcept override { return false; }
    bool IsGamepadButtonHeld(NativeGamepadButton button) const noexcept override {
        if (button == NativeGamepadButton::LeftTrigger) return (Raw & (uint32_t{1U} << 30U)) != 0U;
        if (button == NativeGamepadButton::RightTrigger) return (Raw & (uint32_t{1U} << 31U)) != 0U;
        const int idx = static_cast<int>(button);
        return idx >= 0 && idx <= static_cast<int>(NativeGamepadButton::DpadRight) &&
               (Raw & (uint32_t{1U} << static_cast<unsigned>(idx))) != 0U;
    }
};

// Co-op seat layout (MapCoopGamepadMask): GamepadButton mask, bit = button index.
class GamepadMaskSource final : public ThreeDsRecomp::Input::HostButtonSource {
  public:
    uint32_t Mask = 0U;
    bool IsKeyboardKeyHeld(NativeKeyboardKey) const noexcept override { return false; }
    bool IsMouseButtonHeld(NativeMouseButton) const noexcept override { return false; }
    bool IsGamepadButtonHeld(NativeGamepadButton button) const noexcept override {
        const int bit = static_cast<int>(button);
        return bit >= 0 && bit <= static_cast<int>(NativeGamepadButton::RightTrigger) &&
               (Mask & (uint32_t{1U} << static_cast<unsigned>(bit))) != 0U;
    }
};

// Single sideways Joy-Con: stick click is LeftStick only (never D-pad Up) and
// reserved for the Settings shortcut; Button Mapping capture and gameplay
// remaps see the rotated buttons for Player 1 (raw SDL layout) and Player 2
// (co-op gamepad mask) alike.
void TestSingleJoyConStickAndRemap() {
    using ThreeDsRecomp::Input::BindingCapturePhase;
    using ThreeDsRecomp::Input::BindingDevice;
    using ThreeDsRecomp::Input::HostBindingCapture;
    using ThreeDsRecomp::Input::IsHostBindingHeld;
    using GB = NativeGamepadButton;
    const auto gbit = [](GB b) noexcept { return uint32_t{1U} << static_cast<unsigned>(b); };
    const auto npad = [](unsigned bit) noexcept { return uint64_t{1U} << bit; };
    constexpr std::array uprights{SwitchNpadStyleKind::Handheld, SwitchNpadStyleKind::FullKey,
                                  SwitchNpadStyleKind::JoyDual};

    // 1. Stick click on either single sideways Joy-Con emits ONLY LeftStick.
    for (const bool crossed : {false, true}) {
        for (const auto& [style, stickBit] :
             {std::pair{SwitchNpadStyleKind::JoyLeft, 4U}, std::pair{SwitchNpadStyleKind::JoyRight, 5U}}) {
            const uint32_t m = MapSwitchNpadStyleButtonsToGamepadMask(npad(stickBit), style, crossed);
            Require(m == gbit(GB::LeftStick), "single Joy-Con stick click must map to LeftStick only");
            Require((m & gbit(GB::DpadUp)) == 0U, "single Joy-Con stick click must never emit DpadUp");
            Require(SingleJoyConSettingsStickHeld(m, style),
                    "single Joy-Con stick click must count as the Settings shortcut");
            Require(StripSingleJoyConSettingsStick(m, style) == 0U,
                    "single Joy-Con stick click must be stripped from gameplay");
            // Other buttons survive the strip untouched.
            const uint32_t withFace =
                MapSwitchNpadStyleButtonsToGamepadMask(npad(stickBit) | npad(style == SwitchNpadStyleKind::JoyLeft ? 15U : 2U),
                                                       style, crossed);
            Require(StripSingleJoyConSettingsStick(withFace, style) == gbit(GB::A),
                    "strip must keep the rotated A held with the stick click");
        }
        // 2. Upright controllers: L3 stays L3, never the single Joy-Con shortcut.
        for (const auto style : uprights) {
            const uint32_t m = MapSwitchNpadStyleButtonsToGamepadMask(npad(4U), style, crossed);
            Require(m == gbit(GB::LeftStick), "upright StickL must map to LeftStick");
            Require(!SingleJoyConSettingsStickHeld(m, style),
                    "upright L3 alone must never count as the single Joy-Con Settings shortcut");
            Require(StripSingleJoyConSettingsStick(m, style) == m, "upright L3 must not be stripped");
        }
    }
    Require(MapSwitchNpadStyleButtonsToGamepadMask(npad(4U), SwitchNpadStyleKind::None) == 0U &&
                !SingleJoyConSettingsStickHeld(gbit(GB::LeftStick), SwitchNpadStyleKind::None),
            "style None must map nothing and never open Settings");

    // 3. Button Mapping capture: the window feeds Player 1's rotated mask (raw
    //    SDL layout, Settings stick stripped) and each secondary controller's
    //    (PeekSwitchNpadMenuButtons captureRawOut) into HostBindingCapture.
    const auto capture = [&](uint64_t buttons, SwitchNpadStyleKind style, BindingCapturePhase* phase) {
        HostBindingCapture cap;
        cap.Begin(BindingDevice::Gamepad);
        RawSdlMaskSource src;
        cap.Observe(src, false);  // the opening press is released
        src.Raw = GamepadMaskToRawSdlButtons(StripSingleJoyConSettingsStick(
            MapSwitchNpadStyleButtonsToGamepadMask(buttons, style, true), style));
        cap.Observe(src, false);
        const auto snap = cap.Snapshot();
        if (phase != nullptr) *phase = snap.Phase;
        return snap.Phase == BindingCapturePhase::Complete ? snap.Binding.Gamepad : GB::None;
    };
    struct Case { uint64_t Bits; GB Want; };
    const std::array<Case, 7> joyLeft{{{npad(15U), GB::A}, {npad(12U), GB::B}, {npad(14U), GB::X},
                                       {npad(13U), GB::Y}, {npad(24U), GB::LeftShoulder},
                                       {npad(25U), GB::RightShoulder}, {npad(11U), GB::Start}}};
    const std::array<Case, 7> joyRight{{{npad(2U), GB::A}, {npad(0U), GB::B}, {npad(3U), GB::X},
                                        {npad(1U), GB::Y}, {npad(26U), GB::LeftShoulder},
                                        {npad(27U), GB::RightShoulder}, {npad(10U), GB::Start}}};
    for (const auto& c : joyLeft) {
        Require(capture(c.Bits, SwitchNpadStyleKind::JoyLeft, nullptr) == c.Want,
                "JoyLeft rebind must capture the rotated (intuitive) button");
    }
    for (const auto& c : joyRight) {
        Require(capture(c.Bits, SwitchNpadStyleKind::JoyRight, nullptr) == c.Want,
                "JoyRight rebind must capture the rotated (intuitive) button");
    }
    for (const auto& [style, stickBit] :
         {std::pair{SwitchNpadStyleKind::JoyLeft, 4U}, std::pair{SwitchNpadStyleKind::JoyRight, 5U}}) {
        BindingCapturePhase phase = BindingCapturePhase::Idle;
        Require(capture(npad(stickBit), style, &phase) == GB::None &&
                    phase == BindingCapturePhase::Listening,
                "single Joy-Con Settings stick must not be captured as a binding (capture keeps listening)");
    }
    Require(capture(npad(4U), SwitchNpadStyleKind::FullKey, nullptr) == GB::LeftStick,
            "upright L3 must still be capturable");

    // 4. Gameplay remaps apply to the rotated buttons on both paths.
    auto config = NativeControlPreset(NativeControlProfile::Controller);
    config.Profile = NativeControlProfile::Custom;
    for (auto& binding : config.Bindings) binding.Gamepad = GB::None;
    config.Bindings[static_cast<size_t>(NativeControlAction::A)].Gamepad = GB::X;
    config.Bindings[static_cast<size_t>(NativeControlAction::X)].Gamepad = GB::LeftStick;
    const auto p1Frame = [&](uint64_t buttons, SwitchNpadStyleKind style) {
        RawSdlMaskSource src;
        src.Raw = GamepadMaskToRawSdlButtons(StripSingleJoyConSettingsStick(
            MapSwitchNpadStyleButtonsToGamepadMask(buttons, style, true), style));
        NativeControlHostInputState host;
        for (size_t j = 0; j < host.Actions.size(); ++j)
            host.Actions[j] = IsHostBindingHeld(config.Bindings[j], {}, src);
        return MapNativeControlInput(config, host).Hid.Buttons;
    };
    const auto p2Frame = [&](uint64_t buttons, SwitchNpadStyleKind style) {
        GamepadMaskSource src;
        src.Mask = StripSingleJoyConSettingsStick(
            MapSwitchNpadStyleButtonsToGamepadMask(buttons, style, true), style);
        NativeControlHostInputState host;
        for (size_t j = 0; j < host.Actions.size(); ++j)
            host.Actions[j] = IsHostBindingHeld(config.Bindings[j], {}, src);
        return MapNativeControlInput(config, host).Hid.Buttons;
    };
    const uint32_t hidA = NativeA32HidButtonMask(NativeA32HidButton::A);
    const uint32_t hidX = NativeA32HidButtonMask(NativeA32HidButton::X);
    Require(p1Frame(npad(14U), SwitchNpadStyleKind::JoyLeft) == hidA &&
                p1Frame(npad(3U), SwitchNpadStyleKind::JoyRight) == hidA,
            "P1 single Joy-Con: remap (3DS A <- rotated X) must apply");
    Require(p2Frame(npad(14U), SwitchNpadStyleKind::JoyLeft) == hidA &&
                p2Frame(npad(3U), SwitchNpadStyleKind::JoyRight) == hidA,
            "P2 single Joy-Con: remap (3DS A <- rotated X) must apply through P1's bindings");
    Require(p1Frame(npad(15U), SwitchNpadStyleKind::JoyLeft) == 0U &&
                p2Frame(npad(2U), SwitchNpadStyleKind::JoyRight) == 0U,
            "rotated A unbound by the remap must not press anything");
    Require(p1Frame(npad(4U), SwitchNpadStyleKind::JoyLeft) == 0U &&
                p1Frame(npad(5U), SwitchNpadStyleKind::JoyRight) == 0U &&
                p2Frame(npad(4U), SwitchNpadStyleKind::JoyLeft) == 0U &&
                p2Frame(npad(5U), SwitchNpadStyleKind::JoyRight) == 0U,
            "single Joy-Con stick click must never reach gameplay, even when bound");
    Require(p1Frame(npad(4U), SwitchNpadStyleKind::FullKey) == hidX &&
                p2Frame(npad(4U), SwitchNpadStyleKind::Handheld) == hidX,
            "upright L3 bound to an action must still reach gameplay");
}

// starboard_button_mapping.h: a title that reads another player's controller
// itself (a co-op Player 2 on its own Npad slot, sideways or upright) gets the
// SAME Button Mapping as Player 1, Start included, and can tell whether a
// button was rebound off its own 3DS button.
void TestActiveButtonMappingForEveryPlayer() {
    using GB = NativeGamepadButton;
    const auto gbit = [](GB b) noexcept { return uint32_t{1U} << static_cast<unsigned>(b); };
    const auto npad = [](unsigned bit) noexcept { return uint64_t{1U} << bit; };
    const uint32_t hidA = NativeA32HidButtonMask(NativeA32HidButton::A);
    const uint32_t hidB = NativeA32HidButtonMask(NativeA32HidButton::B);
    const uint32_t hidX = NativeA32HidButtonMask(NativeA32HidButton::X);
    const uint32_t hidY = NativeA32HidButtonMask(NativeA32HidButton::Y);
    const uint32_t hidStart = NativeA32HidButtonMask(NativeA32HidButton::Start);

    // 1. Canonical table: each button on its own 3DS button; nothing rebound.
    StarboardCtr::ResetActiveButtonMapping();
    Require(!StarboardCtr::ActiveButtonMappingPublished(), "reset must clear the published flag");
    const auto canonical = StarboardCtr::CanonicalButtonMappingTable();
    for (unsigned bit = 0U; bit < StarboardCtr::kButtonMappingGamepadBits; ++bit) {
        Require(!canonical.IsRebound(bit), "canonical table must not count any button as rebound");
    }
    Require(StarboardCtr::MapActiveGamepadMaskToCtrHidButtons(gbit(GB::X) | gbit(GB::Start)) ==
                (hidX | hidStart),
            "before the first publish the canonical table must be active");

    // 2. The default controller preset: the table equals Player 1's path for
    //    every single button and for every pair (file-local
    //    MapGamepadMaskToCtrHidButtons delegates to MapGamepadMaskThroughBindings).
    const auto preset = NativeControlPreset(NativeControlProfile::Controller);
    const auto presetTable = StarboardCtr::BuildButtonMappingTable(preset, true);
    const auto presetNoStart = StarboardCtr::BuildButtonMappingTable(preset, false);
    for (unsigned a = 0U; a < StarboardCtr::kButtonMappingGamepadBits; ++a) {
        for (unsigned b = a; b < StarboardCtr::kButtonMappingGamepadBits; ++b) {
            const uint32_t mask = (uint32_t{1U} << a) | (uint32_t{1U} << b);
            Require(presetTable.Map(mask) ==
                        StarboardCtr::MapGamepadMaskThroughBindings(mask, preset, true),
                    "table must equal the bindings mapping (Start included)");
            Require(presetNoStart.Map(mask) ==
                        StarboardCtr::MapGamepadMaskThroughBindings(mask, preset, false),
                    "table must equal the bindings mapping (Start left out)");
        }
    }
    Require(presetTable.Map(gbit(GB::Start)) == hidStart && presetNoStart.Map(gbit(GB::Start)) == 0U,
            "includeStart must decide whether Start reaches the table");
    Require(!presetTable.IsRebound(static_cast<unsigned>(GB::A)) &&
                !presetTable.IsRebound(static_cast<unsigned>(GB::X)),
            "the controller preset must keep A and X on their own buttons");
    auto disabled = preset;
    disabled.ControllerEnabled = false;
    Require(StarboardCtr::MapGamepadMaskThroughBindings(gbit(GB::A), disabled, true) == 0U &&
                StarboardCtr::BuildButtonMappingTable(disabled).Map(gbit(GB::A)) == hidA,
            "Player 1's path honours ControllerEnabled; the table (other players) does not");

    // 3. Custom mapping: 3DS A <- X, 3DS X <- A, 3DS B <- Y, 3DS Y unbound
    //    (so the physical B presses nothing and counts as rebound too).
    auto custom = preset;
    custom.Profile = NativeControlProfile::Custom;
    custom.Bindings[static_cast<size_t>(NativeControlAction::A)].Gamepad = GB::X;
    custom.Bindings[static_cast<size_t>(NativeControlAction::X)].Gamepad = GB::A;
    custom.Bindings[static_cast<size_t>(NativeControlAction::B)].Gamepad = GB::Y;
    custom.Bindings[static_cast<size_t>(NativeControlAction::Y)].Gamepad = GB::None;
    StarboardCtr::PublishActiveButtonMapping(custom, 7U);
    uint64_t revision = 0U;
    Require(StarboardCtr::ActiveButtonMappingPublished(&revision) && revision == 7U,
            "publish must record the configuration revision");
    Require(StarboardCtr::IsActiveGamepadButtonRebound(static_cast<unsigned>(GB::A)) &&
                StarboardCtr::IsActiveGamepadButtonRebound(static_cast<unsigned>(GB::X)) &&
                StarboardCtr::IsActiveGamepadButtonRebound(static_cast<unsigned>(GB::Y)) &&
                StarboardCtr::IsActiveGamepadButtonRebound(static_cast<unsigned>(GB::B)) &&
                !StarboardCtr::IsActiveGamepadButtonRebound(static_cast<unsigned>(GB::Start)) &&
                !StarboardCtr::IsActiveGamepadButtonRebound(static_cast<unsigned>(GB::DpadUp)),
            "rebound detection must follow the published mapping");

    // 4. Player 2 on a single sideways Joy-Con (rotated) and upright: the same
    //    physical buttons press the same 3DS buttons as Player 1's path.
    struct Pad { SwitchNpadStyleKind Style; uint64_t A, B, X, Y, Plus; };
    const std::array<Pad, 4> pads{{
        {SwitchNpadStyleKind::JoyLeft, npad(15U), npad(12U), npad(14U), npad(13U), npad(11U)},
        {SwitchNpadStyleKind::JoyRight, npad(2U), npad(0U), npad(3U), npad(1U), npad(10U)},
        {SwitchNpadStyleKind::FullKey, npad(0U), npad(1U), npad(2U), npad(3U), npad(10U)},
        {SwitchNpadStyleKind::JoyDual, npad(0U), npad(1U), npad(2U), npad(3U), npad(10U)},
    }};
    for (const auto& pad : pads) {
        const auto p2 = [&](uint64_t buttons) {
            const uint32_t gb = StripSingleJoyConSettingsStick(
                MapSwitchNpadStyleButtonsToGamepadMask(buttons, pad.Style, false), pad.Style);
            return StarboardCtr::MapActiveGamepadMaskToCtrHidButtons(gb);
        };
        const auto p1 = [&](uint64_t buttons) {
            const uint32_t gb = StripSingleJoyConSettingsStick(
                MapSwitchNpadStyleButtonsToGamepadMask(buttons, pad.Style, false), pad.Style);
            return StarboardCtr::MapGamepadMaskThroughBindings(gb, custom, true);
        };
        for (const uint64_t buttons : {pad.A, pad.B, pad.X, pad.Y, pad.Plus, pad.A | pad.X,
                                       pad.B | pad.Y | pad.Plus}) {
            Require(p2(buttons) == p1(buttons), "P2 must press exactly what P1 presses");
        }
        Require(p2(pad.X) == hidA && p2(pad.A) == hidX && p2(pad.Y) == hidB && p2(pad.B) == 0U,
                "P2 custom mapping must apply to rotated and upright buttons");
        Require(p2(pad.Plus) == hidStart, "P2 keeps Start (Plus) through the mapping");
        const auto own = [&](uint64_t buttons) {
            return StarboardCtr::ActiveButtonMapping().OwnSlotHid(StripSingleJoyConSettingsStick(
                MapSwitchNpadStyleButtonsToGamepadMask(buttons, pad.Style, false), pad.Style));
        };
        Require(own(pad.X) == 0U && own(pad.A) == 0U,
                "rebound X / A must never count as held on their own slot");
        Require(own(pad.Plus) == hidStart, "an unchanged button is held on its own slot");
        Require((hidY & p2(pad.Y)) == 0U, "unbound 3DS Y must not be pressed by Y");
    }

    // 5. Back to the preset: X / A held on their own slots again.
    StarboardCtr::PublishActiveButtonMapping(preset, 8U);
    Require(StarboardCtr::ActiveButtonMapping().OwnSlotHid(gbit(GB::X) | gbit(GB::A)) ==
                (hidX | hidA),
            "the preset must give X and A back their own slots");
    StarboardCtr::ResetActiveButtonMapping();
}

void EmitMouseAimTimeline(const std::filesystem::path& path, std::string_view axis) {
    Require(axis == "pitch" || axis == "yaw", "probe axis must be pitch or yaw");
    const auto config = NativeControlPreset(NativeControlProfile::KeyboardMouse);
    ThreeDsRecomp::Input::VirtualMotionState motion;
    nlohmann::json segments = nlohmann::json::array();
    for (int frame = 0; frame < 320; ++frame) {
        NativeControlHostInputState host;
        host.SamplePeriodSeconds = 1.0 / 30.0;
        if (frame >= 100 && frame < 140) {
            if (axis == "pitch") host.MouseDeltaY = 3;
            else host.MouseDeltaX = 3;
        }
        const auto mapped = MapNativeControlInput(config, host, {}, nullptr, true, &motion);
        segments.push_back({{"start_frame", frame}, {"end_frame_exclusive", frame + 1},
            {"buttons", frame >= 60 && frame < 310 ? nlohmann::json::array({"zr"}) : nlohmann::json::array()},
            {"gyroscope_dps", mapped.Hid.GyroscopeDegreesPerSecond},
            {"accelerometer_g", mapped.Hid.Accelerometer}});
    }
    WriteText(path, nlohmann::json{{"schema", "sm3dl.native_game.input_timeline.v1"},
        {"frame_origin", "run"}, {"segments", segments}}.dump(2));
}

// ForegroundSpinSlices: off for SM3DL (all six regions) and a run without a
// title id, on for any other title.
void TestForegroundSpinSlices() {
    for (const uint64_t id : {0x0004000000053F00ULL, 0x0004000000054000ULL, 0x0004000000054100ULL,
                              0x0004000000089D00ULL, 0x0004000000089E00ULL,
                              0x0004000000089F00ULL}) {
        Require(SelectCtrTitleProfile(id).ForegroundSpinSlices == 0U, "SM3DL must run until its threads wait");
        Require(SelectCtrTitleProfile(id).Name == "sm3dl", "SM3DL region title id must select sm3dl profile");
    }
    Require(SelectCtrTitleProfile(std::nullopt).ForegroundSpinSlices == 0U,
            "a run without a title id must run until its threads wait");
    Require(SelectCtrTitleProfile(0x0004000000099800ULL).ForegroundSpinSlices == 64U &&
                SelectCtrTitleProfile(0x0004000000099900ULL).ForegroundSpinSlices == 64U,
            "other titles give the host its turn after 64 slices");
}

// Single-screen input defaults from ctr_title_profile.h.
void TestSingleScreenInput() {
    const auto generic = GenericTitleProfile(std::nullopt);
    Require(generic.Name == "generic" && !generic.SingleScreen &&
                generic.BottomScreenPictureInPicture &&
                generic.ReserveItemShortcut.ButtonMask == 0U &&
                generic.MapCharacterShortcut.ButtonMask == 0U &&
                !generic.MapWorldTabShortcut && !generic.RightStickTurnsCamera &&
                !generic.RightStickPansCamera &&
                !generic.CrouchJumpBuffer && generic.ForegroundSpinSlices == 64U,
            "GenericTitleProfile must keep SM3DL-specific input shortcuts off");
    const auto fallback = SelectCtrTitleProfile(std::nullopt);
    const auto sm3dl = SelectCtrTitleProfile(0x0004000000053F00ULL);
    const auto& shortcut = sm3dl.ReserveItemShortcut;
    Require(fallback.SingleScreen && sm3dl.SingleScreen &&
                shortcut.ButtonMask == NativeA32HidButtonMask(NativeA32HidButton::DpadUp) &&
                shortcut.TouchX == 160U && shortcut.TouchY == 131U && shortcut.HoldRefreshes == 3U &&
                !shortcut.ConsumeButton,
            "the SM3DL profile does not tap the reserve item at (160, 131) with D-pad Up");
    Require(sm3dl.ZlZrAsShoulders && fallback.ZlZrAsShoulders,
            "ZL/ZR as L/R must be on for the SM3DL profile");
    {
        NativeA32InputFrame frame;
        frame.Hid.Buttons = NativeA32HidButtonMask(NativeA32HidButton::Zl) |
                            NativeA32HidButtonMask(NativeA32HidButton::B);
        MirrorZlZrToShoulders(frame);
        Require((frame.Hid.Buttons & NativeA32HidButtonMask(NativeA32HidButton::L)) != 0U &&
                    (frame.Hid.Buttons & NativeA32HidButtonMask(NativeA32HidButton::R)) == 0U &&
                    (frame.Hid.Buttons & NativeA32HidButtonMask(NativeA32HidButton::B)) != 0U,
                "ZL does not also press L, or pressed R");
        frame.Hid.Buttons = NativeA32HidButtonMask(NativeA32HidButton::Zr);
        MirrorZlZrToShoulders(frame);
        Require((frame.Hid.Buttons & NativeA32HidButtonMask(NativeA32HidButton::R)) != 0U,
                "ZR does not also press R");
    }
    Require(sm3dl.RightStickTurnsCamera && fallback.RightStickTurnsCamera &&
                !sm3dl.RightStickPansCamera && !fallback.RightStickPansCamera,
            "right stick camera must be on (turn-only, not pan) for the SM3DL profile");
    {
        const uint32_t left = NativeA32HidButtonMask(NativeA32HidButton::DpadLeft);
        const uint32_t right = NativeA32HidButtonMask(NativeA32HidButton::DpadRight);
        RightStickDpadState state;
        const auto apply = [&](int16_t x, bool allowed) {
            NativeA32InputFrame frame;
            frame.Hid.Buttons = NativeA32HidButtonMask(NativeA32HidButton::B);
            frame.CStick.X = x;
            MirrorRightStickToDpad(frame, state, allowed);
            Require((frame.Hid.Buttons & NativeA32HidButtonMask(NativeA32HidButton::B)) != 0U,
                    "right stick camera dropped a button");
            return frame.Hid.Buttons & (left | right);
        };
        Require(apply(60, true) == 0U, "right stick under half pressed the D-pad");
        Require(apply(100, true) == right, "right stick past half did not hold D-pad right");
        Require(apply(40, true) == right, "right stick released D-pad right above the release point");
        Require(apply(20, true) == 0U, "right stick did not release D-pad right");
        Require(apply(-154, true) == left, "right stick did not hold D-pad left");
        Require(apply(-154, false) == 0U, "right stick pressed the D-pad outside a level");
        Require(state.Held == 0, "right stick state kept outside a level");
        Require(apply(-40, true) == 0U, "right stick resumed a hold after leaving a level");

        // Inverted X flips right-stick horizontal camera direction.
        {
            NativeA32InputFrame invFrame;
            invFrame.CStick.X = 120;
            RightStickDpadState invState;
            MirrorRightStickToDpad(invFrame, invState, true, true);
            Require((invFrame.Hid.Buttons & left) != 0U && (invFrame.Hid.Buttons & right) == 0U,
                    "inverted right-stick X must map positive stick to D-pad left");
        }

        // 4-way/8-way right-stick D-pad camera pan (includeY=true): cardinals,
        // diagonals, Y hysteresis, axis inversion, allowed=false, Relative ignore,
        // physical D-pad preservation, and RightStickDpadHeldMask.
        {
            const uint32_t up = NativeA32HidButtonMask(NativeA32HidButton::DpadUp);
            const uint32_t down = NativeA32HidButtonMask(NativeA32HidButton::DpadDown);
            const uint32_t dpadAll = left | right | up | down;
            RightStickDpadState panState;
            Require(RightStickDpadHeldMask(panState) == 0U,
                    "initial RightStickDpadHeldMask must be 0");

            const auto applyPan = [&](int16_t x, int16_t y, bool allowed,
                                      bool invertX = false, bool invertY = false,
                                      ThreeDsRecomp::Input::AxisInputKind kind =
                                          ThreeDsRecomp::Input::AxisInputKind::Absolute,
                                      uint32_t initialButtons =
                                          NativeA32HidButtonMask(NativeA32HidButton::B)) {
                NativeA32InputFrame frame;
                frame.Hid.Buttons = initialButtons;
                frame.CStick.X = x;
                frame.CStick.Y = y;
                frame.CStick.Kind = kind;
                MirrorRightStickToDpad(frame, panState, allowed, invertX, true, invertY);
                return frame.Hid.Buttons;
            };

            // Y hysteresis (press at 77, hold down to 31, release under 31).
            Require((applyPan(0, 76, true) & dpadAll) == 0U &&
                        RightStickDpadHeldMask(panState) == 0U,
                    "right-stick Y=76 must not press D-pad up");
            Require((applyPan(0, 77, true) & dpadAll) == up &&
                        panState.Held == 0 && panState.HeldY == 1 &&
                        RightStickDpadHeldMask(panState) == up,
                    "right-stick Y=77 must press D-pad up");
            Require((applyPan(0, 31, true) & dpadAll) == up &&
                        RightStickDpadHeldMask(panState) == up,
                    "right-stick Y=31 must keep holding D-pad up");
            Require((applyPan(0, 30, true) & dpadAll) == 0U &&
                        panState.HeldY == 0 && RightStickDpadHeldMask(panState) == 0U,
                    "right-stick Y=30 must release D-pad up");
            Require((applyPan(0, -76, true) & dpadAll) == 0U,
                    "right-stick Y=-76 must not press D-pad down");
            Require((applyPan(0, -77, true) & dpadAll) == down &&
                        panState.HeldY == -1 && RightStickDpadHeldMask(panState) == down,
                    "right-stick Y=-77 must press D-pad down");
            Require((applyPan(0, -31, true) & dpadAll) == down,
                    "right-stick Y=-31 must keep holding D-pad down");
            Require((applyPan(0, -30, true) & dpadAll) == 0U && panState.HeldY == 0,
                    "right-stick Y=-30 must release D-pad down");

            // 8-way diagonals (109 ~= 154 * cos(45 deg) > 77 on both axes).
            Require((applyPan(109, 109, true) & dpadAll) == (right | up) &&
                        RightStickDpadHeldMask(panState) == (right | up),
                    "diagonal (109, 109) must hold D-pad right + up");
            Require((applyPan(-109, -109, true) & dpadAll) == (left | down) &&
                        RightStickDpadHeldMask(panState) == (left | down),
                    "diagonal (-109, -109) must hold D-pad left + down");
            Require((applyPan(109, -109, true) & dpadAll) == (right | down) &&
                        RightStickDpadHeldMask(panState) == (right | down),
                    "diagonal (109, -109) must hold D-pad right + down");
            Require((applyPan(-109, 109, true) & dpadAll) == (left | up) &&
                        RightStickDpadHeldMask(panState) == (left | up),
                    "diagonal (-109, 109) must hold D-pad left + up");

            // Physical D-pad bits are OR'd seamlessly alongside right stick.
            const uint32_t combined = applyPan(100, 0, true, false, false,
                                               ThreeDsRecomp::Input::AxisInputKind::Absolute,
                                               up | NativeA32HidButtonMask(NativeA32HidButton::A));
            Require((combined & (right | up | NativeA32HidButtonMask(NativeA32HidButton::A))) ==
                            (right | up | NativeA32HidButtonMask(NativeA32HidButton::A)) &&
                        RightStickDpadHeldMask(panState) == right,
                    "right-stick pan must OR with physical D-pad without dropping other buttons");

            // Invert X, Invert Y, and Invert Both.
            panState = {};
            Require((applyPan(109, 109, true, true, false) & dpadAll) == (left | up),
                    "invertX=true must flip horizontal pan only");
            panState = {};
            Require((applyPan(109, 109, true, false, true) & dpadAll) == (right | down),
                    "invertY=true must flip vertical pan only");
            panState = {};
            Require((applyPan(109, 109, true, true, true) & dpadAll) == (left | down),
                    "invertX=true + invertY=true must flip both pan axes");

            // allowed=false clears both X and Y holds so sub-threshold stick does not resume.
            Require((applyPan(109, 109, true) & dpadAll) == (right | up),
                    "establish diagonal hold before allowed=false check");
            Require((applyPan(109, 109, false) & dpadAll) == 0U &&
                        panState.Held == 0 && panState.HeldY == 0 &&
                        RightStickDpadHeldMask(panState) == 0U,
                    "allowed=false must clear both Held and HeldY");
            Require((applyPan(40, 40, true) & dpadAll) == 0U,
                    "re-entering gameplay below press threshold must not resume cleared hold");

            // AxisInputKind::Relative (mouse deltas) must be ignored and clear held state.
            Require((applyPan(109, 109, true) & dpadAll) == (right | up),
                    "establish diagonal hold before Relative axis check");
            Require((applyPan(120, 120, true, false, false,
                              ThreeDsRecomp::Input::AxisInputKind::Relative) & dpadAll) == 0U &&
                        panState.Held == 0 && panState.HeldY == 0 &&
                        RightStickDpadHeldMask(panState) == 0U,
                    "Relative axis input must be ignored and clear both Held and HeldY");

            // Switching back to includeY=false clears any stale HeldY bit.
            Require((applyPan(109, 109, true) & dpadAll) == (right | up),
                    "establish diagonal hold before includeY=false check");
            {
                NativeA32InputFrame xOnlyFrame;
                xOnlyFrame.CStick.X = 109;
                xOnlyFrame.CStick.Y = 109;
                MirrorRightStickToDpad(xOnlyFrame, panState, true, false, false, false);
                Require((xOnlyFrame.Hid.Buttons & dpadAll) == right &&
                            panState.Held == 1 && panState.HeldY == 0 &&
                            RightStickDpadHeldMask(panState) == right,
                        "includeY=false must emit horizontal only and clear HeldY");
            }
        }

        // Right-stick vertical course camera pitch/tilt: deadzone, sign, invert, return to neutral.
        {
            Require(UpdateCourseCameraPitch(0.0F, 0, true, false, 1.0F / 60.0F) == 0.0F,
                    "untouched right-stick Y must stay strictly 0.0");
            Require(UpdateCourseCameraPitch(0.0F, 20, true, false, 1.0F / 60.0F) == 0.0F,
                    "right-stick Y inside deadzone must stay 0.0");
            const float upPitch = UpdateCourseCameraPitch(0.0F, 154, true, false, 1.0F / 60.0F);
            Require(upPitch < 0.0F, "pushing right stick up must produce negative ndc.x tilt (look up)");
            const float invUpPitch = UpdateCourseCameraPitch(0.0F, 154, true, true, 1.0F / 60.0F);
            Require(invUpPitch > 0.0F, "invertY must flip right-stick vertical tilt sign");
            Require(UpdateCourseCameraPitch(upPitch, 154, false, false, 1.0F / 60.0F) == 0.0F,
                    "leaving a course must immediately reset pitch to 0.0");
            float settled = upPitch;
            for (int step = 0; step < 60; ++step) {
                settled = UpdateCourseCameraPitch(settled, 0, true, false, 1.0F / 60.0F);
            }
            Require(settled == 0.0F, "releasing right stick must smoothly settle pitch back to 0.0");
        }
    }
    {
        // Controller tap latch: presses and releases of the selected controller
        // only, triggers past the threshold with release tracking, cleared by Take.
        ControllerTapLatch taps;
        taps.ObserveButtonDown(3, 1);
        taps.ObserveButtonUp(3, 1);
        Require(taps.Peek() == 0U && taps.PeekReleases() == 0U,
                "tap latch recorded an edge before a controller was selected");
        taps.SetController(3, 6000);
        taps.ObserveButtonDown(4, 1);
        taps.ObserveButtonUp(4, 1);
        Require(taps.Peek() == 0U && taps.PeekReleases() == 0U,
                "tap latch recorded another controller's edge");
        taps.ObserveButtonDown(3, 1);
        taps.ObserveButtonDown(3, 15);
        taps.ObserveTrigger(3, true, 5000);
        Require(ControllerTapLatch::Has(taps.Peek(), 1) && !ControllerTapLatch::Has(taps.Peek(), 0) &&
                    !ControllerTapLatch::Has(taps.Peek(), ControllerTapLatch::kLeftTrigger) &&
                    taps.PeekReleases() == 0U,
                "tap latch: B, an invalid button or a light trigger");
        taps.ObserveTrigger(3, false, 7000);
        taps.ObserveButtonUp(3, 1);
        taps.ObserveTrigger(3, false, 6500); // still above threshold -> no release
        Require(ControllerTapLatch::Has(taps.PeekReleases(), 1) &&
                    !ControllerTapLatch::Has(taps.PeekReleases(), ControllerTapLatch::kRightTrigger),
                "tap latch release tracking must observe button-up without false trigger release");
        taps.ObserveTrigger(3, false, 4000); // crossed below threshold -> release recorded
        const uint32_t taken = taps.Take();
        const uint32_t takenReleases = taps.TakeReleases();
        Require(ControllerTapLatch::Has(taken, 1) &&
                    ControllerTapLatch::Has(taken, ControllerTapLatch::kRightTrigger),
                "tap latch lost a press");
        Require(ControllerTapLatch::Has(takenReleases, 1) &&
                    ControllerTapLatch::Has(takenReleases, ControllerTapLatch::kRightTrigger),
                "tap latch lost a release");
        Require(taps.Peek() == 0U && taps.PeekReleases() == 0U,
                "tap latch not cleared by Take/TakeReleases");
        // Switching controllers clears stale edges cleanly.
        taps.ObserveButtonDown(3, 2);
        taps.ObserveButtonUp(3, 2);
        taps.SetController(9, 6000);
        Require(taps.Peek() == 0U && taps.PeekReleases() == 0U,
                "controller switch must clear stale tap/release edges");
    }
    Require(sm3dl.CrouchJumpBuffer && fallback.CrouchJumpBuffer,
            "crouch-jump buffer must be on for the SM3DL profile");
    {
        const uint32_t l = NativeA32HidButtonMask(NativeA32HidButton::L);
        const uint32_t b = NativeA32HidButtonMask(NativeA32HidButton::B);
        const auto run = [&](const std::vector<uint32_t>& in, bool allowed) {
            CrouchJumpBufferState state;
            std::vector<uint32_t> out;
            for (const uint32_t buttons : in) {
                NativeA32InputFrame frame;
                frame.Hid.Buttons = buttons;
                ApplyCrouchJumpBuffer(frame, state, allowed);
                out.push_back(frame.Hid.Buttons);
            }
            return out;
        };
        // L and B together: B two refreshes after L.
        auto out = run({0U, l | b, l | b, l | b, l | b, l}, true);
        Require(out == std::vector<uint32_t>({0U, l, l, l | b, l | b, l}),
                "crouch and jump together: jump not passed two refreshes after the crouch");
        // B one refresh after L: passed one refresh later.
        out = run({0U, l, l | b, l | b, l | b}, true);
        Require(out == std::vector<uint32_t>({0U, l, l, l | b, l | b}),
                "jump one refresh after the crouch not moved to two refreshes after it");
        // B two refreshes after L: unchanged.
        out = run({0U, l, l, l | b, l | b}, true);
        Require(out == std::vector<uint32_t>({0U, l, l, l | b, l | b}),
                "jump two refreshes after the crouch was changed");
        // A tap of B released while held back is still passed for two refreshes.
        out = run({0U, l | b, l, l, l, l}, true);
        Require(out == std::vector<uint32_t>({0U, l, l, l | b, l | b, l}),
                "a short jump tap held back was lost");
        // Jump already held when the crouch comes: unchanged (a ground pound
        // during a jump).
        out = run({b, b, l | b, l | b}, true);
        Require(out == std::vector<uint32_t>({b, b, l | b, l | b}),
                "a held jump was changed by a crouch");
        // Outside a level nothing changes.
        out = run({0U, l | b, l | b, l | b}, false);
        Require(out == std::vector<uint32_t>({0U, l | b, l | b, l | b}),
                "crouch-jump buffer acted outside a level");
    }
    {
        // Late controller read: legacy Pair-only overloads stay compatible.
        InputFrameDelay delay;
        for (size_t i = 0; i + 1U < InputFrameDelay::kWindow; ++i) delay.Observe(true, 10.0, 0.0);
        Require(delay.NextDelayMs() == 0.0, "frame delay before a full window");
        delay.Observe(true, 8.0, 0.0);
        Require(std::fabs(delay.NextDelayMs() - (8.0 - InputFrameDelay::kMarginMs)) < 1e-9,
                "frame delay is the smallest slack minus the margin");
        delay.Observe(true, 2.0, 5.0);   // slack 7 with the delay applied
        Require(std::fabs(delay.NextDelayMs() - (7.0 - InputFrameDelay::kMarginMs)) < 1e-9,
                "frame delay counts the applied delay into the slack");
        for (size_t i = 0; i < InputFrameDelay::kWindow; ++i) delay.Observe(true, 40.0, 0.0);
        Require(delay.NextDelayMs() == InputFrameDelay::kPairCapMs, "pair frame delay is capped at 24.0 ms");
        delay.Observe(true, 0.2, 6.0);   // near miss
        Require(delay.NextDelayMs() == 0.0, "a near miss stops the frame delay");
        InputFrameDelay reset;
        for (size_t i = 0; i < InputFrameDelay::kWindow; ++i) reset.Observe(true, 10.0, 0.0);
        reset.Observe(false, 10.0, 0.0);
        Require(reset.NextDelayMs() == 0.0, "a pass that is not a pair resets the frame delay");

        // Multi-bucket InputFrameDelay Stage 1: all 4 cadence buckets track
        // independent sliding windows with 2.0 ms margin, 12.5 ms cap, soft
        // vs hard two-tier backoff, and 16-pass cooldown isolation.
        using Bucket = InputFrameDelay::CadenceBucket;
        using Headroom = InputFrameDelay::RenderHeadroomSample;
        Require(InputFrameDelay::kWindow == 12U &&
                    InputFrameDelay::kMarginMs == 2.0 &&
                    InputFrameDelay::kCapMs == 12.5 &&
                    InputFrameDelay::kSingleStepCapMs == 12.5 &&
                    InputFrameDelay::kPairCapMs == 24.0 &&
                    InputFrameDelay::kPairTotalDelayCapMs == 28.0 &&
                    InputFrameDelay::kHardNearMissMs == 0.25 &&
                    InputFrameDelay::kSoftNearMissMs == 1.50 &&
                    InputFrameDelay::kCooldownPasses == 6U &&
                    InputFrameDelay::kRenderMarginMs == 2.5 &&
                    InputFrameDelay::kRenderMinSafeSlackMs == 1.0 &&
                    InputFrameDelay::kMaxCrossBoundaryMs == 6.0 &&
                    InputFrameDelay::kRenderCooldownPasses == 12U &&
                    InputFrameDelay::kSoftRenderCooldownPasses == 6U &&
                    InputFrameDelay::kStage1RenderStepDownMs == 1.0 &&
                    InputFrameDelay::kStage1RenderRecoveryStepMs == 1.0 &&
                    InputFrameDelay::kStage1RenderRecoveryPasses == 6U,
                "InputFrameDelay Stage 1/2 constants mismatch");
        InputFrameDelay multi;
        for (size_t i = 0; i < InputFrameDelay::kWindow; ++i) {
            multi.Observe(11.0, Bucket::Pair);
            multi.Observe(Bucket::SingleStep, 6.5, 0.0);
            multi.Observe(12.5, Bucket::SingleNonStep);
            multi.Observe(Bucket::Native30, 10.0, 1.0);
        }
        Require(std::fabs(multi.DelayMs(Bucket::Pair) - 9.0) < 1e-9,
                "Pair bucket reports independent slack minus 2.0 ms margin");
        Require(std::fabs(multi.DelayMs(Bucket::SingleStep) - 4.5) < 1e-9,
                "SingleStep bucket reports slack minus 2.0 ms margin");
        Require(std::fabs(multi.DelayMs(Bucket::SingleNonStep) - 10.5) < 1e-9,
                "SingleNonStep bucket tracks independent slack without resetting Pair");
        Require(std::fabs(multi.DelayMs(Bucket::Native30) - 9.0) < 1e-9,
                "Native30 bucket counts applied delay into its independent window");

        // Single-refresh buckets cap at 12.5 ms in Stage 1; Pair (33.33 ms) caps at 24.0 ms.
        for (size_t i = 0; i < InputFrameDelay::kWindow; ++i) {
            multi.Observe(30.0, Bucket::Pair);
            multi.Observe(30.0, Bucket::SingleStep);
            multi.Observe(30.0, Bucket::SingleNonStep);
            multi.Observe(30.0, Bucket::Native30);
        }
        Require(std::fabs(multi.DelayMs(Bucket::Pair) - InputFrameDelay::kPairCapMs) < 1e-9,
                "Pair bucket caps at 24.0 ms");
        Require(std::fabs(multi.DelayMs(Bucket::SingleStep) -
                          InputFrameDelay::kSingleStepCapMs) < 1e-9,
                "SingleStep bucket caps at 12.5 ms");
        Require(std::fabs(multi.DelayMs(Bucket::SingleNonStep) - InputFrameDelay::kCapMs) < 1e-9,
                "SingleNonStep bucket caps at 12.5 ms");
        Require(std::fabs(multi.DelayMs(Bucket::Native30) - InputFrameDelay::kCapMs) < 1e-9,
                "Native30 bucket caps at 12.5 ms");

        // Soft near-miss (0.25 <= wait < 1.50): proportional step-down clamping
        // the window to observed slack without oscillating to 0.0 ms.
        multi.Observe(Bucket::SingleStep, 0.60, 8.65); // slack = 9.25 -> delay steps down to 7.25 ms
        Require(std::fabs(multi.DelayMs(Bucket::SingleStep) - 7.25) < 1e-9,
                "SingleStep soft near-miss must step down proportionally without dropping to zero");
        Require(std::fabs(multi.DelayMs(Bucket::Pair) - InputFrameDelay::kPairCapMs) < 1e-9,
                "SingleStep soft near-miss does not disturb other buckets");

        // Hard near-miss (< 0.25 ms) on SingleStep triggers instant drop to 0.0
        // and cooldown ONLY on SingleStep; all other buckets stay untouched.
        multi.Observe(0.20, Bucket::SingleStep);
        Require(multi.DelayMs(Bucket::SingleStep) == 0.0,
                "SingleStep hard near-miss immediately drops SingleStep delay to zero");
        Require(std::fabs(multi.DelayMs(Bucket::Pair) - InputFrameDelay::kPairCapMs) < 1e-9 &&
                    std::fabs(multi.DelayMs(Bucket::SingleNonStep) - InputFrameDelay::kCapMs) < 1e-9 &&
                    std::fabs(multi.DelayMs(Bucket::Native30) - InputFrameDelay::kCapMs) < 1e-9,
                "SingleStep hard backoff does not disturb Pair, SingleNonStep, or Native30");

        const size_t recoveryPasses =
            std::max<size_t>(InputFrameDelay::kCooldownPasses, InputFrameDelay::kWindow);
        for (size_t pass = 0; pass + 1U < recoveryPasses; ++pass) {
            multi.Observe(16.0, Bucket::SingleStep);
            Require(multi.DelayMs(Bucket::SingleStep) == 0.0,
                    "SingleStep remains at zero until cooldown and window recover");
        }
        multi.Observe(16.0, Bucket::SingleStep);
        Require(std::fabs(multi.DelayMs(Bucket::SingleStep) -
                          InputFrameDelay::kSingleStepCapMs) < 1e-9,
                "SingleStep resumes cleanly once cooldown and window finish");

        // Stage 2 cross-boundary closed-loop controller:
        // Ramps up to +6.0 ms when TailFence finishes before swap and render
        // headroom exists, never applies Stage 2 on SingleNonStep, does not
        // falsely trip Stage 1 hard-backoff when submitWaitMs == 0 during
        // intentional crossing, and instantly zeroes Stage 2 in 1 frame on any
        // unsafe render sample while keeping Stage 1 intact.
        {
            InputFrameDelay cross;
            Require(cross.CrossBoundaryEnabled(), "Stage 2 cross-boundary enabled by default");
            const Headroom healthy{0.0, 10.0, 9.5, true, false};
            for (size_t i = 0; i < InputFrameDelay::kWindow; ++i) {
                cross.Observe(Bucket::SingleStep, 11.0, 0.0); // Stage 1 = 9.0 ms
                cross.ObserveRenderHeadroom(Bucket::SingleStep, healthy);
                cross.Observe(Bucket::SingleNonStep, 11.0, 0.0);
                cross.ObserveRenderHeadroom(Bucket::SingleNonStep, healthy);
            }
            Require(std::fabs(cross.Stage1DelayMs(Bucket::SingleStep) - 9.0) < 1e-9,
                    "Stage 1 reaches 9.0 ms");
            Require(std::fabs(cross.CrossBoundaryDelayMs(Bucket::SingleStep) - 6.0) < 1e-9,
                    "Stage 2 ramps up to +6.0 ms cap when GPU and render headroom are healthy");
            Require(std::fabs(cross.DelayMs(Bucket::SingleStep) - 15.0) < 1e-9,
                    "Total delay combines Stage 1 + Stage 2");
            Require(cross.CrossBoundaryDelayMs(Bucket::SingleNonStep) == 0.0 &&
                        std::fabs(cross.Stage1DelayMs(Bucket::SingleNonStep) - 9.0) < 1e-9,
                    "SingleNonStep stays strictly pre-boundary so in-between frames keep full GPU budget");

            // Total delay caps cleanly at kTotalDelayCapMs (16.0 ms) even when
            // Stage 1 (12.5) + Stage 2 (6.0) = 18.5 ms.
            InputFrameDelay capped;
            for (size_t i = 0; i < InputFrameDelay::kWindow; ++i) {
                capped.Observe(Bucket::Native30, 16.0, 0.0);
                capped.ObserveRenderHeadroom(Bucket::Native30, healthy);
            }
            Require(std::fabs(capped.Stage1DelayMs(Bucket::Native30) - 12.5) < 1e-9 &&
                        std::fabs(capped.CrossBoundaryDelayMs(Bucket::Native30) - 6.0) < 1e-9 &&
                        std::fabs(capped.DelayMs(Bucket::Native30) - 16.0) < 1e-9,
                    "Stage 1 + Stage 2 total delay respects 16.0 ms ceiling");
            for (size_t i = 0; i < InputFrameDelay::kWindow; ++i) {
                capped.Observe(Bucket::Pair, 28.0, 0.0);
                capped.ObserveRenderHeadroom(Bucket::Pair, healthy);
            }
            Require(std::fabs(capped.Stage1DelayMs(Bucket::Pair) - 24.0) < 1e-9 &&
                        std::fabs(capped.CrossBoundaryDelayMs(Bucket::Pair) - 6.0) < 1e-9 &&
                        std::fabs(capped.DelayMs(Bucket::Pair) - 28.0) < 1e-9,
                    "Pair (33.33 ms) Stage 1 + Stage 2 total delay respects 28.0 ms ceiling");

            // During normal cross-boundary operation, submitWaitMs == 0.0 while
            // applied == 15.0, expectedCross == 6.0, renderIdleMs == 4.0:
            // effectiveWait = 0 + 6.0 - 4.0 = 2.0 >= 1.50 (healthy) and
            // slack = 0 + 15.0 - 4.0 = 11.0 (Stage 1 stays 9.0 ms, zero false backoff!).
            for (size_t i = 0; i < InputFrameDelay::kWindow; ++i) {
                cross.Observe(Bucket::SingleStep, 0.0, 15.0, 6.0, 4.0);
                cross.ObserveRenderHeadroom(Bucket::SingleStep, {4.0, 6.0, 5.5, true, false});
            }
            Require(std::fabs(cross.Stage1DelayMs(Bucket::SingleStep) - 9.0) < 1e-9 &&
                        std::fabs(cross.CrossBoundaryDelayMs(Bucket::SingleStep) - 6.0) < 1e-9 &&
                        std::fabs(cross.DelayMs(Bucket::SingleStep) - 15.0) < 1e-9,
                    "Stage 2 crossing D_{K-1} must not falsely trigger Stage 1 hard-backoff");

            // Soft near-miss cools Stage 2 while smoothly stepping Stage 1 down.
            {
                InputFrameDelay softTest = cross;
                softTest.Observe(Bucket::SingleStep, 0.0, 15.0, 6.0, 5.2); // effectiveWait = 0.8 (soft)
                Require(softTest.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0 &&
                            std::fabs(softTest.Stage1DelayMs(Bucket::SingleStep) - 7.8) < 1e-9,
                        "soft near-miss cools Stage 2 while keeping Stage 1 smoothly stepped down");
            }

            // Disabling cross-boundary zeroes Stage 2 immediately while preserving Stage 1.
            cross.SetCrossBoundaryEnabled(false);
            Require(cross.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0 &&
                        std::fabs(cross.DelayMs(Bucket::SingleStep) - 9.0) < 1e-9,
                    "SetCrossBoundaryEnabled(false) disables Stage 2 while keeping Stage 1");
            cross.SetCrossBoundaryEnabled(true);
            Require(std::fabs(cross.CrossBoundaryDelayMs(Bucket::SingleStep) - 6.0) < 1e-9,
                    "SetCrossBoundaryEnabled(true) restores Stage 2");

            // Late GPU tail zeroes Stage 2 in 1 frame while keeping Stage 1 intact;
            // an actual DeadlineMissed with active Stage 1 delay ALSO immediately
            // backs off Stage 1 by kStage1DeadlineMissStepDownMs (2.5 ms) even when
            // Stage 2 was on and GpuFinishedBeforeSwap == true.
            {
                InputFrameDelay testLateGpu = cross;
                testLateGpu.ObserveRenderHeadroom(Bucket::SingleStep, {1.5, 6.5, 5.5, false, false});
                Require(testLateGpu.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0 &&
                            std::fabs(testLateGpu.Stage1DelayMs(Bucket::SingleStep) - 9.0) < 1e-9 &&
                            std::fabs(testLateGpu.DelayMs(Bucket::SingleStep) - 9.0) < 1e-9,
                        "non-deadline late GPU sample zeroes Stage 2 while preserving Stage 1 intact");

                InputFrameDelay testMiss = cross;
                testMiss.ObserveRenderHeadroom(Bucket::SingleStep, {1.5, 6.5, 5.5, true, true});
                Require(testMiss.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0 &&
                            testMiss.Stage1DelayMs(Bucket::SingleStep) == 0.0 &&
                            std::fabs(testMiss.DelayCeilingMsForBucket(Bucket::SingleStep) - 7.5) < 1e-9,
                        "DeadlineMissed with active delay enters 30-pass cooldown (0 ms) and halves DelayCeilingMs");
            }
            // Tight (but on-time) render slack steps Stage 2 down proportionally
            // without sawtoothing to 0 when totalHeadroom > kRenderMarginMs, and
            // zeroes Stage 2 cleanly when totalHeadroom <= kRenderMarginMs.
            {
                InputFrameDelay tightSoft = cross;
                tightSoft.ObserveRenderHeadroom(Bucket::SingleStep, {4.5, 0.9, 5.5, true, false});
                // totalHeadroom = 0.9 + 4.5 = 5.4 -> Stage 2 steps down to 5.4 - 2.5 = 2.9 ms.
                Require(std::fabs(tightSoft.CrossBoundaryDelayMs(Bucket::SingleStep) - 2.9) < 1e-9 &&
                            std::fabs(tightSoft.Stage1DelayMs(Bucket::SingleStep) - 9.0) < 1e-9,
                        "tight on-time slack steps Stage 2 down proportionally without sawtoothing to zero");
                InputFrameDelay tightZero = cross;
                tightZero.ObserveRenderHeadroom(Bucket::SingleStep, {1.5, 6.5, 0.9, true, false});
                // totalHeadroom = 0.9 + 1.5 = 2.4 <= 2.5 -> Stage 2 clamps to 0.0 ms.
                Require(tightZero.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0 &&
                            std::fabs(tightZero.Stage1DelayMs(Bucket::SingleStep) - 9.0) < 1e-9,
                        "tight slack below render margin clamps Stage 2 to 0 while keeping Stage 1");
            }

            // ComputeRenderGpuWallSlackMs must subtract render-thread CPU lead
            // time so Stage 2 does not push ~10 ms GPU frames over 16.67 ms.
            const double lightSlack =
                ComputeRenderGpuWallSlackMs(16.67, 0.0, 1.5, 6.5, 14.0, 0.3);
            Require(std::fabs(lightSlack - (16.67 - 7.25)) < 1e-6,
                    "light stage keeps full GPU wall slack");
            const double medSlack =
                ComputeRenderGpuWallSlackMs(16.67, 0.0, 3.0, 10.0, 13.0, 0.3);
            Require(std::fabs(medSlack - (16.67 - 11.5)) < 1e-6,
                    "medium stage subtracts half of render CPU lead time");
            const double heavyCpuSlack =
                ComputeRenderGpuWallSlackMs(16.67, 0.0, 12.0, 4.0, 10.0, 0.3);
            Require(std::fabs(heavyCpuSlack - (16.67 - 13.5)) < 1e-6,
                    "heavy render CPU enforces renderBusy + 1.5 ms tail bound");

            // Closed-loop Stage 1 render backoff:
            // - Pure GPU-bound frames with RenderIdleMs == 0 and DeadlineMissed == false
            //   zero Stage 2 but NEVER falsely lock out Stage 1 (Stage 1 finishes before D_{K-1}).
            // - Genuine causal misses (DeadlineMissed or RenderIdleMs > 0.25 with late GPU)
            //   while Stage 2 is already off step Stage 1 down smoothly and recover cleanly.
            {
                InputFrameDelay backoff = cross;
                const Headroom gpuOnlyNoIdle{0.0, 5.0, 4.0, false, false};
                const Headroom renderStarvedLateGpu{0.8, 5.0, 4.0, false, false};
                const Headroom deadlineMissNoIdle{0.0, 0.0, 4.0, true, true};
                const Headroom deadlineMissWithIdle{0.6, 0.0, 4.0, true, true};
                const Headroom tightOnly{0.0, 0.5, 4.0, true, false};
                // Repeated pure GPU-bound frames (RenderIdleMs == 0, DeadlineMissed == false)
                // cool Stage 2 without falsely locking out Stage 1.
                for (int i = 0; i < 5; ++i) {
                    backoff.ObserveRenderHeadroom(Bucket::SingleStep, gpuOnlyNoIdle);
                }
                Require(backoff.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0 &&
                            std::fabs(backoff.Stage1DelayMs(Bucket::SingleStep) - 9.0) < 1e-9,
                        "pure GPU-bound !GpuFinishedBeforeSwap with zero render idle must not falsely lock out Stage 1");
                // Tight slack alone while Stage 2 is cooling does NOT penalise Stage 1.
                backoff.ObserveRenderHeadroom(Bucket::SingleStep, tightOnly);
                Require(std::fabs(backoff.Stage1DelayMs(Bucket::SingleStep) - 9.0) < 1e-9,
                        "tight slack alone must not penalise Stage 1");
                // Causal misses while Stage 2 is off:
                // - render-starved late GPU steps Stage 1 down by 1.0 ms and recovers cleanly.
                // - DeadlineMissed with active delay enters 30-pass cooldown (0 ms) and halves DelayCeilingMs.
                backoff.ObserveRenderHeadroom(Bucket::SingleStep, renderStarvedLateGpu);
                Require(std::fabs(backoff.Stage1DelayMs(Bucket::SingleStep) - 8.0) < 1e-9,
                        "render-starved late GPU while Stage 2 is off steps Stage 1 down by 1.0 ms");
                InputFrameDelay nonDeadlineRecovery = backoff;
                nonDeadlineRecovery.ObserveRenderHeadroom(Bucket::SingleStep, renderStarvedLateGpu);
                Require(std::fabs(nonDeadlineRecovery.Stage1DelayMs(Bucket::SingleStep) - 7.0) < 1e-9 &&
                            nonDeadlineRecovery.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0,
                        "second render-starved late GPU steps Stage 1 down by another 1.0 ms");
                for (uint32_t i = 0U; i < InputFrameDelay::kStage1RenderRecoveryPasses; ++i) {
                    nonDeadlineRecovery.ObserveRenderHeadroom(Bucket::SingleStep, healthy);
                }
                Require(std::fabs(nonDeadlineRecovery.Stage1DelayMs(Bucket::SingleStep) - 8.0) < 1e-9 &&
                            nonDeadlineRecovery.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0,
                        "6 clean passes recover 1.0 ms of Stage 1 while keeping Stage 2 off");
                for (uint32_t i = 0U; i < InputFrameDelay::kStage1RenderRecoveryPasses; ++i) {
                    nonDeadlineRecovery.ObserveRenderHeadroom(Bucket::SingleStep, healthy);
                }
                Require(std::fabs(nonDeadlineRecovery.Stage1DelayMs(Bucket::SingleStep) - 9.0) < 1e-9 &&
                            nonDeadlineRecovery.CrossBoundaryDelayMs(Bucket::SingleStep) > 0.0,
                        "full recovery restores Stage 1 and allows Stage 2 to resume");

                backoff.ObserveRenderHeadroom(Bucket::SingleStep, deadlineMissNoIdle);
                Require(backoff.Stage1DelayMs(Bucket::SingleStep) == 0.0 &&
                            backoff.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0 &&
                            std::fabs(backoff.DelayCeilingMsForBucket(Bucket::SingleStep) - 7.5) < 1e-9,
                        "DeadlineMissed with GpuFinishedBeforeSwap=true and zero idle enters 30-pass cooldown and halves DelayCeilingMs");
                backoff.ObserveRenderHeadroom(Bucket::SingleStep, deadlineMissWithIdle);
                Require(backoff.Stage1DelayMs(Bucket::SingleStep) == 0.0 &&
                            backoff.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0 &&
                            std::fabs(backoff.DelayCeilingMsForBucket(Bucket::SingleStep) - 7.5) < 1e-9,
                        "second DeadlineMissed preserves 0 ms cooldown and halved DelayCeilingMs");

                // Regression: Stage 1 penalty must recover smoothly under repeated
                // non-causal !GpuFinishedBeforeSwap && !DeadlineMissed && RenderIdleMs <= 0.25
                // frames (e.g. pure GPU-bound or transient FIFO-2 lock) while Stage 2 stays off.
                InputFrameDelay fifo2Recovery = cross;
                fifo2Recovery.ObserveRenderHeadroom(Bucket::SingleStep, gpuOnlyNoIdle);
                fifo2Recovery.ObserveRenderHeadroom(Bucket::SingleStep, renderStarvedLateGpu);
                fifo2Recovery.ObserveRenderHeadroom(Bucket::SingleStep, renderStarvedLateGpu);
                Require(std::fabs(fifo2Recovery.Stage1DelayMs(Bucket::SingleStep) - 7.0) < 1e-9 &&
                            fifo2Recovery.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0,
                        "causal misses establish 2.0 ms Stage 1 penalty before GPU-bound recovery test");
                const Headroom gpuLateBoundaryIdle{0.25, 5.0, 4.0, false, false};
                for (uint32_t i = 0U; i < InputFrameDelay::kStage1RenderRecoveryPasses; ++i) {
                    fifo2Recovery.ObserveRenderHeadroom(Bucket::SingleStep,
                                                        (i % 2U == 0U) ? gpuOnlyNoIdle : gpuLateBoundaryIdle);
                }
                Require(std::fabs(fifo2Recovery.Stage1DelayMs(Bucket::SingleStep) - 8.0) < 1e-9 &&
                            fifo2Recovery.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0,
                        "6 non-causal !GpuFinishedBeforeSwap frames unwind 1.0 ms of Stage 1 while Stage 2 stays off");
                for (uint32_t i = 0U; i < InputFrameDelay::kStage1RenderRecoveryPasses; ++i) {
                    fifo2Recovery.ObserveRenderHeadroom(Bucket::SingleStep, gpuOnlyNoIdle);
                }
                Require(std::fabs(fifo2Recovery.Stage1DelayMs(Bucket::SingleStep) - 9.0) < 1e-9 &&
                            fifo2Recovery.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0,
                        "Stage 1 penalty fully unwinds under sustained non-causal GPU-bound frames while Stage 2 stays off");

                // PrePrepare starvation: when Render misses deadline while blocked on
                // StepPrePrepare (PrePrepareWaitMs > 0.25) even with RenderIdleMs == 0,
                // Stage 1 and Stage 2 zero immediately into 30-pass cooldown with halved ceiling.
                InputFrameDelay prePrep = cross;
                const Headroom prePrepStarved{0.0, 0.0, 2.0, true, true, 5.5};
                prePrep.ObserveRenderHeadroom(Bucket::SingleStep, prePrepStarved);
                Require(prePrep.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0 &&
                            prePrep.Stage1DelayMs(Bucket::SingleStep) == 0.0 &&
                            std::fabs(prePrep.DelayCeilingMsForBucket(Bucket::SingleStep) - 7.5) < 1e-9,
                        "StepPrePrepare starvation with DeadlineMissed zeroes Stage 1+2 and halves DelayCeilingMs");
                // Proactive PrePrepare pressure BEFORE any deadline miss:
                // - PrePrepareWaitMs > 0.5 with DeadlineMissed == false blocks
                //   Stage 1 penalty unwind and subtracts wait time from headroom.
                // - PrePrepareWaitMs = 3.0 (> 1.0) with DeadlineMissed == false
                //   stops Stage 1 unwind, zeroes Stage 2, and steps Stage 1 down
                //   proactively before Game ratchets into a deadline miss.
                InputFrameDelay prePrepOnTime = cross;
                const Headroom prePrepOnTimeStall{0.0, 8.0, 8.0, true, false, 3.0};
                prePrepOnTime.ObserveRenderHeadroom(Bucket::SingleStep, prePrepOnTimeStall);
                Require(std::fabs(prePrepOnTime.Stage1DelayMs(Bucket::SingleStep) - 7.5) < 1e-9 &&
                            prePrepOnTime.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0,
                        "PrePrepareWaitMs = 3.0 with DeadlineMissed == false establishes proactive 1.5 ms backoff");
                for (uint32_t i = 0U; i + 1U < InputFrameDelay::kStage1RenderRecoveryPasses; ++i) {
                    prePrepOnTime.ObserveRenderHeadroom(Bucket::SingleStep, healthy);
                }
                const Headroom prePrepMildPressure{0.0, 10.0, 9.5, true, false, 0.75};
                for (uint32_t i = 0U; i < InputFrameDelay::kStage1RenderRecoveryPasses; ++i) {
                    prePrepOnTime.ObserveRenderHeadroom(Bucket::SingleStep, prePrepMildPressure);
                }
                Require(std::fabs(prePrepOnTime.Stage1DelayMs(Bucket::SingleStep) - 7.5) < 1e-9 &&
                            prePrepOnTime.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0,
                        "PrePrepareWaitMs > 0.5 with DeadlineMissed == false blocks Stage 1 unwind");
                prePrepOnTime.ObserveRenderHeadroom(Bucket::SingleStep, prePrepOnTimeStall);
                Require(std::fabs(prePrepOnTime.Stage1DelayMs(Bucket::SingleStep) - 6.0) < 1e-9 &&
                            prePrepOnTime.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0,
                        "PrePrepareWaitMs = 3.0 with DeadlineMissed == false stops unwind and backs off Stage 1");
                for (uint32_t i = 0U; i < InputFrameDelay::kStage1RenderRecoveryPasses; ++i) {
                    prePrepOnTime.ObserveRenderHeadroom(Bucket::SingleStep, healthy);
                }
                Require(std::fabs(prePrepOnTime.Stage1DelayMs(Bucket::SingleStep) - 7.0) < 1e-9,
                        "Stage 1 recovers smoothly once PrePrepareWaitMs returns to zero");
                InputFrameDelay prePrepEarly = cross;
                prePrepEarly.ObserveRenderHeadroom(Bucket::SingleStep, prePrepOnTimeStall);
                Require(prePrepEarly.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0 &&
                            std::fabs(prePrepEarly.Stage1DelayMs(Bucket::SingleStep) - 7.5) < 1e-9,
                        "PrePrepareWaitMs = 3.0 on an otherwise clean frame drops Stage 2 and backs off Stage 1 before a deadline miss");
                InputFrameDelay prePrepTrim = cross;
                prePrepTrim.ObserveRenderHeadroom(Bucket::SingleStep, {0.0, 5.0, 5.0, true, false, 0.75});
                Require(std::fabs(prePrepTrim.CrossBoundaryDelayMs(Bucket::SingleStep) - 1.75) < 1e-9 &&
                            std::fabs(prePrepTrim.Stage1DelayMs(Bucket::SingleStep) - 9.0) < 1e-9,
                        "PrePrepareWaitMs in (0.5, 1.0] subtracts pre-prepare wait from Stage 2 headroom without trimming Stage 1");
                // CoolForSceneTransition clears accumulated slack and cools both stages.
                InputFrameDelay cooled = cross;
                cooled.CoolForSceneTransition();
                Require(cooled.Stage1DelayMs(Bucket::SingleStep) == 0.0 &&
                            cooled.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0,
                        "CoolForSceneTransition clears Stage 1 and Stage 2 across stage boundaries");

                // Fix C: Fade/blackout/transition and explicit non-gameplay menu/title
                // scenes suppress InputFrameDelay and keep it cooled so frame +165 after
                // a dark intro fade never fires a stale 9-11 ms sleep onto gameplay, while
                // Unknown / Course / Map gameplay keeps 100% of InputFrameDelay!
                Require(CtrSceneSuppressesInputFrameDelay(CtrSingleScreenScene::Title) &&
                            CtrSceneSuppressesInputFrameDelay(CtrSingleScreenScene::TitleMenu) &&
                            CtrSceneSuppressesInputFrameDelay(CtrSingleScreenScene::FileSelect) &&
                            CtrSceneSuppressesInputFrameDelay(CtrSingleScreenScene::FileInfo) &&
                            CtrSceneSuppressesInputFrameDelay(CtrSingleScreenScene::Menu) &&
                            CtrSceneSuppressesInputFrameDelay(CtrSingleScreenScene::Dialog) &&
                            CtrSceneSuppressesInputFrameDelay(CtrSingleScreenScene::Window),
                        "explicit non-gameplay menu/title scenes must suppress InputFrameDelay");
                Require(!CtrSceneSuppressesInputFrameDelay(CtrSingleScreenScene::Unknown) &&
                            !CtrSceneSuppressesInputFrameDelay(CtrSingleScreenScene::Course) &&
                            !CtrSceneSuppressesInputFrameDelay(CtrSingleScreenScene::Map) &&
                            !CtrSceneSuppressesInputFrameDelay(CtrSingleScreenScene::Pause) &&
                            !CtrSceneSuppressesInputFrameDelay(CtrSingleScreenScene::MapPause),
                        "Unknown and active gameplay scenes must NOT suppress InputFrameDelay");
                Require(InputFrameDelay::ShouldSuppressForVisualState(true, false, false, false) &&
                            InputFrameDelay::ShouldSuppressForVisualState(false, true, false, false) &&
                            InputFrameDelay::ShouldSuppressForVisualState(false, false, true, false) &&
                            InputFrameDelay::ShouldSuppressForVisualState(false, false, false, true) &&
                            !InputFrameDelay::ShouldSuppressForVisualState(false, false, false, false),
                        "ShouldSuppressForVisualState gates fade, blackout, transition, and menu scenes");
                {
                    // Simulate 165 dark intro fade / cutscene frames (high slack) where
                    // visual-state suppression cools InputFrameDelay each frame: first
                    // gameplay frame AND the 16-pass post-fade hold must stay at 0.0 ms
                    // delay before ramping smoothly back up.
                    Require(InputFrameDelay::ShouldSuppressForVisualState(
                                false, false, false, false, true),
                            "cutsceneOrWipeActive suppresses InputFrameDelay");
                    InputFrameDelay fadeSim;
                    fadeSim.SetUnifiedAdaptiveEnabled(true);
                    fadeSim.SetCrossBoundaryEnabled(true);
                    for (int f = 0; f < 165; ++f) {
                        const bool suppressed = InputFrameDelay::ShouldSuppressForVisualState(
                            /*upperFadeActive=*/false, false, false, false,
                            /*cutsceneOrWipeActive=*/true);
                        if (suppressed) {
                            fadeSim.CoolForSceneTransition();
                        } else {
                            fadeSim.Observe(Bucket::SingleStep, 14.0, 0.0);
                        }
                    }
                    Require(fadeSim.DelayMs(Bucket::SingleStep) == 0.0,
                            "first gameplay frame after dark fade/cutscene must have 0.0 ms input delay");
                    for (uint32_t post = 0U; post + 1U < InputFrameDelay::kSceneTransitionCooldownPasses; ++post) {
                        fadeSim.Observe(Bucket::SingleStep, 14.0, 0.0);
                        Require(fadeSim.DelayMs(Bucket::SingleStep) == 0.0,
                                "post-fade/cutscene cooldown holds 0.0 ms across all 16 passes");
                    }
                    fadeSim.Observe(Bucket::SingleStep, 14.0, 0.0);
                    Require(fadeSim.DelayMs(Bucket::SingleStep) > 0.0,
                            "delay resumes smoothly once the 16-pass post-fade cooldown finishes");
                }
                {
                    // Interpolated 30->60 Hz safety margin cushion (+1.25 ms): lowers
                    // Stage 1 single cap (14.0 -> 12.75 ms) and widens end-to-end margin
                    // (2.75 -> 4.00 ms) so interpolated steps keep ~3.25 ms total Stage 1
                    // margin for Core-1 StepPrePrepare while cutting real-hardware input lag.
                    InputFrameDelay cushioned;
                    cushioned.SetUnifiedAdaptiveEnabled(true);
                    cushioned.SetCrossBoundaryEnabled(true);
                    cushioned.SetExtraSafetyMarginMs(
                        InputFrameDelay::kDefaultInterpolatedSafetyMarginMs);
                    Require(std::fabs(cushioned.ActiveCapMsForBucket(Bucket::SingleStep) - 12.75) < 1e-9,
                            "interpolated safety cushion caps single-frame Stage 1 at 12.75 ms");
                    for (size_t i = 0U; i < InputFrameDelay::kWindow; ++i) {
                        cushioned.Observe(Bucket::SingleStep, 14.1, 0.0);
                        cushioned.ObserveRenderHeadroom(
                            Bucket::SingleStep, {0.0, 11.0, 10.5, true, false});
                    }
                    // Light room (H_r = 10.5 ms > 4.0 ms): Stage 1 = 10.85 ms, Stage 2 = 6.5 ms -> 17.35 ms.
                    Require(std::fabs(cushioned.Stage1DelayMs(Bucket::SingleStep) - 10.85) < 1e-9 &&
                                std::fabs(cushioned.CrossBoundaryDelayMs(Bucket::SingleStep) - 6.5) < 1e-9 &&
                                std::fabs(cushioned.DelayMs(Bucket::SingleStep) - 17.35) < 1e-9,
                            "interpolated safety margin keeps full 4.0 ms render margin on light rooms");
                    // Heavy render headroom (H_r = 3.5 ms <= 4.0 ms) zeroes Stage 2
                    // completely while keeping Stage 1 safely at 10.85 ms (< 12.75 ms cap).
                    InputFrameDelay tightRender;
                    tightRender.SetUnifiedAdaptiveEnabled(true);
                    tightRender.SetCrossBoundaryEnabled(true);
                    tightRender.SetExtraSafetyMarginMs(
                        InputFrameDelay::kDefaultInterpolatedSafetyMarginMs);
                    for (size_t i = 0U; i < InputFrameDelay::kWindow; ++i) {
                        tightRender.Observe(Bucket::SingleStep, 14.1, 0.0);
                        tightRender.ObserveRenderHeadroom(
                            Bucket::SingleStep, {0.0, 5.5, 3.5, true, false});
                    }
                    Require(tightRender.CrossBoundaryDelayMs(Bucket::SingleStep) == 0.0 &&
                                std::fabs(tightRender.Stage1DelayMs(Bucket::SingleStep) - 10.85) < 1e-9,
                            "heavy render headroom disables Stage 2 cleanly under safety margin");
                }
            }

            // Unified adaptive low-latency mode:
            // - Eliminates double-margin waste (2.0 + 2.5 = 4.5 ms -> single 2.75 ms
            //   end-to-end margin) continuously across light, medium, and heavy GPU scenes.
            // - Ramps Stage 1 conservatively from pass 4 (+2.0 ms transient margin decaying
            //   to 0.0 ms at pass 12) while gating Stage 2 on full 12-pass windows.
            // - Safely lifts Stage 2 ceiling up to +10.0 ms (total 22.0 ms single / 36.0 ms Pair)
            //   bounded by game slack minus 0.5 ms (and SingleNonStep slack minus 0.5 ms) so
            //   any GPU/GX spike backs off in 1 frame with zero deadline misses.
            {
                InputFrameDelay adaptive;
                Require(!adaptive.UnifiedAdaptiveEnabled(),
                        "legacy InputFrameDelay defaults to classic mode until enabled");
                adaptive.SetUnifiedAdaptiveEnabled(true);
                Require(adaptive.UnifiedAdaptiveEnabled(),
                        "SetUnifiedAdaptiveEnabled(true) activates unified adaptive mode");

                // Conservative 4-pass Stage 1 warmup ramp-in (zero delay on passes 1..3,
                // +2.0 ms extra transient margin on pass 4 decaying linearly to 0 at pass 12).
                for (size_t i = 0; i < InputFrameDelay::kWarmupMinPasses - 1U; ++i) {
                    adaptive.Observe(Bucket::Pair, 24.0, 0.0);
                    Require(adaptive.Stage1DelayMs(Bucket::Pair) == 0.0,
                            "unified warmup stays zero before kWarmupMinPasses");
                }
                adaptive.Observe(Bucket::Pair, 24.0, 0.0); // pass 4: margin 2.0 + 2.0 = 4.0 -> 20.0 ms
                Require(std::fabs(adaptive.Stage1DelayMs(Bucket::Pair) - 20.0) < 1e-9 &&
                            adaptive.CrossBoundaryDelayMs(Bucket::Pair) == 0.0,
                        "unified warmup pass 4 ramps Stage 1 with +2.0 ms transient margin while keeping Stage 2 off");
                for (size_t i = 0; i < 4U; ++i) {
                    adaptive.Observe(Bucket::Pair, 24.0, 0.0); // pass 8: margin 2.0 + 1.0 = 3.0 -> 21.0 ms
                }
                Require(std::fabs(adaptive.Stage1DelayMs(Bucket::Pair) - 21.0) < 1e-9,
                        "unified warmup pass 8 decays transient margin to +1.0 ms");
                for (size_t i = 0; i < 4U; ++i) {
                    adaptive.Observe(Bucket::Pair, 24.0, 0.0); // pass 12: full window -> 22.0 ms
                }
                Require(std::fabs(adaptive.Stage1DelayMs(Bucket::Pair) - 22.0) < 1e-9,
                        "unified warmup converges smoothly to standard 2.0 ms margin at pass 12");

                // Continuous double-margin elimination across heavy, medium, and light GPU:
                // 1) Heavy docked GPU profile (S_g = 8.8 ms, H_r = 4.0 ms):
                //    Legacy gives (8.8-2.0) + (4.0-2.5) = 8.3 ms (still pre-boundary!).
                //    Unified ramps reclaimed margin smoothly over [2.75..4.75 ms]:
                //    at H_r = 4.0 (ramp = 1.25/2.0 = 0.625), total = 6.8 + 1.25 + 1.25 = 9.30 ms;
                //    at H_r = 4.75 (ramp = 1.0), total = 8.8 + 4.75 - 2.75 = 10.80 ms.
                InputFrameDelay heavyDocked;
                heavyDocked.SetUnifiedAdaptiveEnabled(true);
                for (size_t i = 0; i < InputFrameDelay::kWindow; ++i) {
                    heavyDocked.Observe(Bucket::SingleStep, 8.8, 0.0);
                    heavyDocked.ObserveRenderHeadroom(Bucket::SingleStep, {0.0, 12.0, 4.0, true, false});
                }
                Require(std::fabs(heavyDocked.Stage1DelayMs(Bucket::SingleStep) - 6.8) < 1e-9 &&
                            std::fabs(heavyDocked.DelayMs(Bucket::SingleStep) - 9.30) < 1e-9,
                        "unified mode ramps smoothly without discontinuity on heavy docked GPU frames");

                // Stage 2 ramp continuity sweep across 2.75..4.75 ms (zero +2.01 ms step cliff).
                {
                    auto queryUnifiedStage2 = [](double renderHeadroomMs) -> double {
                        InputFrameDelay d;
                        d.SetUnifiedAdaptiveEnabled(true);
                        for (size_t i = 0U; i < InputFrameDelay::kWindow; ++i) {
                            d.Observe(Bucket::SingleStep, 11.5, 0.0);
                            d.ObserveRenderHeadroom(
                                Bucket::SingleStep, {0.0, 14.0, renderHeadroomMs, true, false});
                        }
                        return d.CrossBoundaryDelayMs(Bucket::SingleStep);
                    };
                    Require(queryUnifiedStage2(2.75) == 0.0,
                            "Stage 2 stays 0.0 ms at kAdaptiveEndToEndMarginMs (2.75 ms)");
                    const double at276 = queryUnifiedStage2(2.76);
                    Require(at276 > 0.0 && at276 < 0.05,
                            "Stage 2 at 2.76 ms ramps continuously (~0.02 ms) with zero +2.01 ms cliff");
                    double prev = 0.0;
                    for (int step = 0; step <= 44; ++step) {
                        const double hr = 2.75 + static_cast<double>(step) * 0.05;
                        const double s2 = queryUnifiedStage2(hr);
                        Require(s2 >= prev - 1e-9 && (s2 - prev) <= 0.105,
                                "Stage 2 ramp is monotonic and continuous across 2.75..4.95 ms");
                        prev = s2;
                    }
                    Require(std::fabs(queryUnifiedStage2(4.75) - 4.0) < 1e-9,
                            "Stage 2 reaches full double-margin reclamation (4.0 ms) at 4.75 ms");
                }

                // 2) Light docked GPU profile (S_g = 12.5 ms, H_r = 10.8 ms):
                //    Legacy caps at 16.0 ms; unified reaches 12.5 + 10.8 - 2.75 = 20.55 ms
                //    (sub-frame ~12.8 ms input-to-swap with 2.75 ms GPU safety margin).
                InputFrameDelay lightDocked;
                lightDocked.SetUnifiedAdaptiveEnabled(true);
                for (size_t i = 0; i < InputFrameDelay::kWindow; ++i) {
                    lightDocked.Observe(Bucket::SingleStep, 12.5, 0.0);
                    lightDocked.ObserveRenderHeadroom(Bucket::SingleStep, {0.0, 14.0, 10.8, true, false});
                }
                Require(std::fabs(lightDocked.DelayMs(Bucket::SingleStep) - 20.55) < 1e-9 &&
                            lightDocked.DelayMs(Bucket::SingleStep) <= InputFrameDelay::kAdaptiveTotalDelayCapMs,
                        "unified mode reaches sub-frame delay on light 5 ms GPU scenes within 22 ms cap");

                // 3) SingleNonStep cross-guard: if SingleNonStep has tight game slack (e.g. 5.5 ms),
                //    SingleStep crossing is capped at SingleNonStep_min - 0.5 = 5.0 ms so SingleStep
                //    never starves the in-between frame's GPU budget.
                InputFrameDelay guarded = lightDocked;
                for (size_t i = 0; i < InputFrameDelay::kWarmupMinPasses; ++i) {
                    guarded.Observe(Bucket::SingleNonStep, 5.5, 0.0);
                }
                Require(std::fabs(guarded.DelayMs(Bucket::SingleStep) - (12.5 + 5.0)) < 1e-9,
                        "SingleStep cross-boundary excursion respects SingleNonStep slack guard");

                // 4) Pair mode (33.33 ms game / 16.67 ms picture 1) reaches up to 36.0 ms cap.
                InputFrameDelay pairAdaptive;
                pairAdaptive.SetUnifiedAdaptiveEnabled(true);
                for (size_t i = 0; i < InputFrameDelay::kWindow; ++i) {
                    pairAdaptive.Observe(Bucket::Pair, 26.0, 0.0);
                    pairAdaptive.ObserveRenderHeadroom(Bucket::Pair, {0.0, 13.0, 11.2, true, false});
                }
                Require(std::fabs(pairAdaptive.DelayMs(Bucket::Pair) - 34.45) < 1e-9,
                        "Pair unified mode achieves 26.0 + 11.2 - 2.75 = 34.45 ms delay");

                // 5) Closed-loop discrete-time pipeline verification across light, medium,
                //    heavy GPU, and sudden mid-scene GPU+GX spike (5.2 ms -> 13.5 ms):
                //    must save >= 4.0 ms on light scenes, maintain >= 2.0 ms steady GPU margin,
                //    and suffer 0 missed 16.67 ms presentation deadlines across load spikes.
                const auto runClosedLoopSim = [](bool unifiedMode, bool injectSpike) {
                    struct SimStats {
                        double SteadyLagMs = 0.0;
                        double MinSteadyGpuMarginMs = 1e9;
                        uint32_t DeadlineMisses = 0U;
                        uint32_t PostSpikeGpuLates = 0U;
                    } stats{};
                    InputFrameDelay sim;
                    sim.SetUnifiedAdaptiveEnabled(unifiedMode);
                    constexpr double kPeriodMs = 1000.0 / 60.0;
                    constexpr double kSwapMs = 0.25;
                    double prevHandoffMs = 0.0;
                    double prevRenderEndMs = kPeriodMs;
                    double prevRenderIdleMs = 0.0;
                    bool prevCrossActive = false;
                    bool hasPendingRender = false;
                    Headroom pendingRender{};
                    double lagSum = 0.0;
                    uint32_t lagCount = 0U;
                    for (uint32_t frame = 0U; frame < 300U; ++frame) {
                        if (hasPendingRender) {
                            sim.ObserveRenderHeadroom(Bucket::SingleStep, pendingRender);
                            hasPendingRender = false;
                        }
                        const double jitter = (static_cast<int>(frame % 5U) - 2) * 0.12;
                        const bool spiked = injectSpike && frame >= 120U;
                        const double guestMs = (spiked ? 6.2 : 4.2) + jitter;
                        const double rtMs = (spiked ? 2.4 : 1.15) + jitter * 0.5;
                        const double gpuMs = (spiked ? 13.2 : 5.27) + jitter;

                        const double startOffset = prevRenderIdleMs;
                        const double s1 = sim.Stage1DelayMs(Bucket::SingleStep);
                        const double total = sim.DelayMs(Bucket::SingleStep);
                        const double s2 = std::max(0.0, total - s1);
                        const double sleepMs = std::max(0.0, total - startOffset);

                        const double pollMs = prevHandoffMs + sleepMs;
                        const double submitEnterMs = pollMs + guestMs;
                        const double submitWaitMs =
                            submitEnterMs <= prevRenderEndMs ? (prevRenderEndMs - submitEnterMs) : 0.0;
                        const double handoffMs = std::max(prevRenderEndMs, submitEnterMs);
                        const double renderIdleMs =
                            submitEnterMs > prevRenderEndMs ? (submitEnterMs - prevRenderEndMs) : 0.0;

                        const double deadlineMs = prevRenderEndMs + kPeriodMs;
                        const double cpuEndMs = handoffMs + rtMs;
                        const double pacerWaitMs = std::max(0.0, deadlineMs - cpuEndMs - kSwapMs);
                        const bool missed = (cpuEndMs + kSwapMs) > deadlineMs;
                        const double renderLeadMs = std::min(rtMs * 0.5, 4.0);
                        const double gpuFinishMs = std::max(
                            handoffMs + renderLeadMs + gpuMs, handoffMs + rtMs + 1.5);
                        const double gpuMarginMs = deadlineMs - gpuFinishMs;
                        const bool gpuOnTime = gpuFinishMs <= deadlineMs;
                        const double actualSwapMs = missed ? (cpuEndMs + kSwapMs) : deadlineMs;
                        const double wallSlackMs = ComputeRenderGpuWallSlackMs(
                            kPeriodMs, renderIdleMs, rtMs, gpuMs, pacerWaitMs, kSwapMs);

                        pendingRender = {renderIdleMs, pacerWaitMs, wallSlackMs, gpuOnTime, missed, 0.0};
                        hasPendingRender = true;

                        const double effDelay = startOffset + sleepMs;
                        const double expCross = std::max(
                            s2, prevCrossActive ? std::max(0.0, startOffset - s1) : 0.0);
                        sim.Observe(Bucket::SingleStep, submitWaitMs, effDelay, expCross, renderIdleMs);

                        if (missed) ++stats.DeadlineMisses;
                        if (spiked && frame >= 122U && !gpuOnTime) ++stats.PostSpikeGpuLates;
                        if (!injectSpike && frame >= 60U) {
                            lagSum += (actualSwapMs - pollMs);
                            ++lagCount;
                            stats.MinSteadyGpuMarginMs =
                                std::min(stats.MinSteadyGpuMarginMs, gpuMarginMs);
                        }
                        prevHandoffMs = handoffMs;
                        prevRenderEndMs = actualSwapMs;
                        prevRenderIdleMs = renderIdleMs;
                        prevCrossActive = expCross > 0.0;
                    }
                    stats.SteadyLagMs = lagCount > 0U ? lagSum / static_cast<double>(lagCount) : 0.0;
                    return stats;
                };
                const auto baseLight = runClosedLoopSim(false, false);
                const auto unifiedLight = runClosedLoopSim(true, false);
                Require(baseLight.DeadlineMisses == 0U && unifiedLight.DeadlineMisses == 0U &&
                            unifiedLight.MinSteadyGpuMarginMs >= 2.5 &&
                            (baseLight.SteadyLagMs - unifiedLight.SteadyLagMs) >= 3.9,
                        "unified closed-loop pacing saves ~4.0 ms on light 5.3 ms GPU scenes with >= 2.5 ms margin");
                const auto spikeRecovery = runClosedLoopSim(true, true);
                Require(spikeRecovery.DeadlineMisses == 0U &&
                            spikeRecovery.PostSpikeGpuLates == 0U,
                        "unified adaptive backoff recovers immediately from sudden 5.3 -> 13.2 ms GPU+GX spike with 0 deadline misses");

                // 6) Wave 25C: Tightened GPU-aware Stage 1/2 headroom caps & mid-sleep abort:
                //    - Easy frames (gpu <= 11.17 ms at 60 Hz, gpuFree >= 5.5 ms) stay 100%
                //      uncapped at 14.0 ms.
                //    - Heavy 60 Hz frames (gpu = 13.0 ms -> gpuFree = 3.67 ms) taper Stage 1
                //      quadratically to ~2.12 ms and hit 0.0 ms at gpu >= 14.17 ms (floor 2.5 ms).
                //    - Stage 2 cross-boundary shuts off whenever gpuFree < 5.0 ms (gpu > 11.67 ms).
                {
                    constexpr double kPeriod60 = 1000.0 / 60.0;
                    const double cap13 = InputFrameDelay::ComputeStage1GpuCapMs(kPeriod60, 13.0, 14.0);
                    Require(InputFrameDelay::kStage1GpuFullHeadroomMs == 5.5 &&
                                InputFrameDelay::kStage1GpuFloorMs == 2.5 &&
                                InputFrameDelay::kStage2GpuMinFreeMs == 5.0,
                            "Wave 25C GPU headroom thresholds match 5.5 / 2.5 / 5.0 ms");
                    Require(std::fabs(InputFrameDelay::ComputeStage1GpuCapMs(kPeriod60, 5.3, 14.0) - 14.0) < 1e-9 &&
                                std::fabs(InputFrameDelay::ComputeStage1GpuCapMs(kPeriod60, 10.0, 14.0) - 14.0) < 1e-9 &&
                                std::fabs(InputFrameDelay::ComputeStage1GpuCapMs(kPeriod60, 11.1, 14.0) - 14.0) < 1e-9 &&
                                std::fabs(cap13 - 2.1172839506) < 0.02 &&
                                InputFrameDelay::ComputeStage1GpuCapMs(kPeriod60, 14.2, 14.0) == 0.0 &&
                                std::fabs(InputFrameDelay::ComputeStage1GpuCapMs(1000.0 / 30.0, 14.5, 14.0) - 14.0) < 1e-9,
                            "ComputeStage1GpuCapMs keeps <=11.17 ms 60fps uncapped, caps 13.0 ms to ~2.12 ms, and zeroes >=14.17 ms");

                    // Mid-sleep abort predicate fires on DeadlineMissed or gpuFree < 2.5 ms.
                    Require(InputFrameDelay::ShouldAbortSleepForSample({0.0, 0.0, 4.0, true, true, 0.0, 10.0, kPeriod60}) &&
                                InputFrameDelay::ShouldAbortSleepForSample({0.0, 6.0, 2.0, true, false, 0.0, 14.3, kPeriod60}) &&
                                !InputFrameDelay::ShouldAbortSleepForSample({0.0, 8.0, 6.0, true, false, 0.0, 10.0, kPeriod60}) &&
                                !InputFrameDelay::ShouldAbortSleepForSample({0.0, 6.0, 3.0, true, false, 0.0, 13.0, kPeriod60}),
                            "ShouldAbortSleepForSample aborts mid-sleep on DeadlineMissed or gpuFree < kStage1GpuFloorMs");

                    // Easy 60 Hz GPU (gpu = 10.0 ms): Stage 1 stays uncapped (9.5 ms),
                    // while tight render headroom (2.2 <= 2.75 ms) keeps Stage 2 at 0.0 ms.
                    InputFrameDelay easyNative60;
                    easyNative60.SetUnifiedAdaptiveEnabled(true);
                    for (size_t i = 0U; i < InputFrameDelay::kWindow; ++i) {
                        easyNative60.Observe(Bucket::Native30, 11.5, 0.0);
                        easyNative60.ObserveRenderHeadroom(
                            Bucket::Native30, {0.0, 11.0, 2.2, true, false, 0.0, 10.0, kPeriod60});
                    }
                    Require(easyNative60.CrossBoundaryDelayMs(Bucket::Native30) == 0.0 &&
                                std::fabs(easyNative60.Stage1DelayMs(Bucket::Native30) - 9.5) < 1e-9 &&
                                std::fabs(easyNative60.DelayMs(Bucket::Native30) - 9.5) < 1e-9,
                            "easy 60fps (gpu=10.0 ms) stays uncapped at full 9.5 ms Stage 1 while zeroing Stage 2 on tight render slack");

                    // Heavy 60 Hz GPU (gpu = 13.0 ms): Stage 1 caps to ~2.12 ms and Stage 2 is 0.0 ms.
                    InputFrameDelay heavyNative60;
                    heavyNative60.SetUnifiedAdaptiveEnabled(true);
                    for (size_t i = 0U; i < InputFrameDelay::kWindow; ++i) {
                        heavyNative60.Observe(Bucket::Native30, 2.0, 9.5);
                        heavyNative60.ObserveRenderHeadroom(
                            Bucket::Native30, {0.0, 11.0, 6.0, true, false, 0.0, 13.0, kPeriod60});
                    }
                    Require(heavyNative60.CrossBoundaryDelayMs(Bucket::Native30) == 0.0 &&
                                std::fabs(heavyNative60.Stage1DelayMs(Bucket::Native30) - cap13) < 1e-6,
                            "gpu=13.0 ms at 60fps caps Stage 1 to ~2.12 ms and disables Stage 2");

                    // DeadlineMissed with GpuFinishedBeforeSwap=true while Stage 1 & Stage 2 were
                    // active immediately backs off Stage 1 penalty on the very next frame (fixing
                    // back-to-back double-hitches).
                    InputFrameDelay missBackoff;
                    missBackoff.SetUnifiedAdaptiveEnabled(true);
                    for (size_t i = 0U; i < InputFrameDelay::kWindow; ++i) {
                        missBackoff.Observe(Bucket::Native30, 2.0, 9.5);
                        missBackoff.ObserveRenderHeadroom(
                            Bucket::Native30, {0.0, 12.0, 6.0, true, false, 0.0, 10.0, kPeriod60});
                    }
                    Require(std::fabs(missBackoff.Stage1DelayMs(Bucket::Native30) - 9.5) < 1e-9 &&
                                missBackoff.CrossBoundaryDelayMs(Bucket::Native30) > 0.0,
                            "healthy 60fps bucket arms both Stage 1 and Stage 2 before miss test");
                    missBackoff.ObserveRenderHeadroom(
                        Bucket::Native30, {0.0, 0.0, 0.0, true, true, 0.0, 10.0, kPeriod60});
                    Require(missBackoff.CrossBoundaryDelayMs(Bucket::Native30) == 0.0 &&
                                missBackoff.Stage1DelayMs(Bucket::Native30) == 0.0 &&
                                std::fabs(missBackoff.DelayCeilingMsForBucket(Bucket::Native30) - 4.75) < 1e-9,
                            "DeadlineMissed with active delay enters 30-pass cooldown and halves DelayCeilingMs to 4.75 ms");

                    // Tight-GPU early_tail_late (!GpuFinishedBeforeSwap with tight
                    // GpuWallSlackMs / heavy GpuMs) backs Stage 1 down smoothly to 0.0 ms.
                    for (int i = 0; i < 10; ++i) {
                        easyNative60.ObserveRenderHeadroom(
                            Bucket::Native30, {0.0, 10.0, 1.5, false, false, 0.0, 14.2, kPeriod60});
                    }
                    Require(easyNative60.DelayMs(Bucket::Native30) == 0.0,
                            "repeated tight-GPU early_tail_late cools Stage 1 all the way to 0.0 ms");

                    // Closed-loop 60fps simulation of heavy-GPU / low-CPU scene
                    // (guest=4-5 ms with +1.5 ms jitter, rt=2.5 ms, gpu=12.3..13.4 ms):
                    // tightened GPU cap cools frame delay cleanly so steady-state
                    // early_tail_late == 0 and deadline misses == 0.
                    InputFrameDelay highGpuSim;
                    highGpuSim.SetUnifiedAdaptiveEnabled(true);
                    double prevHandoffMs = 0.0;
                    double prevRenderEndMs = kPeriod60;
                    double prevRenderIdleMs = 0.0;
                    bool prevCrossActive = false;
                    bool hasPendingRender = false;
                    Headroom pendingRender{};
                    uint32_t steadyTailLates = 0U;
                    double steadyDelaySum = 0.0;
                    uint32_t steadyCount = 0U;
                    for (uint32_t f = 0U; f < 240U; ++f) {
                        if (hasPendingRender) {
                            highGpuSim.ObserveRenderHeadroom(Bucket::Native30, pendingRender);
                            hasPendingRender = false;
                        }
                        const double guestMs = 4.2 + ((f % 7U == 0U) ? 1.8 : ((f % 3U) * 0.25));
                        const double rtMs = 2.4 + ((f % 5U) * 0.15);
                        const double gpuMs = 12.3 + ((f % 6U == 0U) ? 1.1 : ((f % 3U) * 0.25));

                        const double startOffset = prevRenderIdleMs;
                        const double s1 = highGpuSim.Stage1DelayMs(Bucket::Native30);
                        const double total = highGpuSim.DelayMs(Bucket::Native30);
                        const double s2 = std::max(0.0, total - s1);
                        const double sleepMs = std::max(0.0, total - startOffset);

                        const double pollMs = prevHandoffMs + sleepMs;
                        const double submitEnterMs = pollMs + guestMs;
                        const double submitWaitMs =
                            submitEnterMs <= prevRenderEndMs ? (prevRenderEndMs - submitEnterMs) : 0.0;
                        const double handoffMs = std::max(prevRenderEndMs, submitEnterMs);
                        const double renderIdleMs =
                            submitEnterMs > prevRenderEndMs ? (submitEnterMs - prevRenderEndMs) : 0.0;

                        const double deadlineMs = prevRenderEndMs + kPeriod60;
                        const double cpuEndMs = handoffMs + rtMs;
                        const double pacerWaitMs = std::max(0.0, deadlineMs - cpuEndMs - 0.25);
                        const bool missed = (cpuEndMs + 0.25) > deadlineMs;
                        const double renderLeadMs = std::min(rtMs * 0.5, 4.0);
                        const double gpuFinishMs = std::max(
                            handoffMs + renderLeadMs + gpuMs, handoffMs + rtMs + 1.5);
                        const bool gpuOnTime = gpuFinishMs <= deadlineMs;
                        const double actualSwapMs = missed ? (cpuEndMs + 0.25) : deadlineMs;
                        const double wallSlackMs = ComputeRenderGpuWallSlackMs(
                            kPeriod60, renderIdleMs, rtMs, gpuMs, pacerWaitMs, 0.25);

                        pendingRender = {renderIdleMs, pacerWaitMs, wallSlackMs, gpuOnTime,
                                         missed, 0.0, gpuMs, kPeriod60};
                        hasPendingRender = true;

                        const double effDelay = startOffset + sleepMs;
                        const double expCross = std::max(
                            s2, prevCrossActive ? std::max(0.0, startOffset - s1) : 0.0);
                        highGpuSim.Observe(Bucket::Native30, submitWaitMs, effDelay, expCross, renderIdleMs);

                        if (f >= 30U) {
                            if (!gpuOnTime) ++steadyTailLates;
                            steadyDelaySum += sleepMs;
                            ++steadyCount;
                        }
                        prevHandoffMs = handoffMs;
                        prevRenderEndMs = actualSwapMs;
                        prevRenderIdleMs = renderIdleMs;
                        prevCrossActive = expCross > 0.0;
                    }
                    const double avgSteadyDelay = steadyDelaySum / static_cast<double>(steadyCount);
                    Require(steadyTailLates == 0U && avgSteadyDelay > 0.5 && avgSteadyDelay <= 2.5,
                            "high-GPU / low-CPU 60fps simulation tapers Stage 1 safely while keeping early_tail_late == 0");
                }

                // 7) Game-thread Pair P90 headroom cap:
                //    - Heavy 30 Hz interpolated Pair passes (gamePairP90 = 24.80 ms at
                //      33.33 ms budget) cap Pair Stage 1 to 33.3333 - 24.80 - 4.5 = 4.0333 ms
                //      and disable Stage 2 cross-boundary delay.
                //    - Unpaired SingleStep passes during heavy 30 Hz work (p90 >= 16.67 ms)
                //      cap Stage 1 to 0.0 ms so they never sleep into a 17-20 ms hitch.
                //    - Native30 (native 60 Hz / locked 30) and SingleNonStep remain uncapped.
                {
                    constexpr double kPeriod60 = 1000.0 / 60.0;
                    const double expPairCap =
                        2.0 * kPeriod60 - 24.80 - InputFrameDelay::kPairGameP90SafetyMarginMs;
                    Require(std::fabs(InputFrameDelay::ComputeStage1GameBudgetCapMs(
                                          Bucket::Pair, kPeriod60, 24.80, 14.0) -
                                      expPairCap) < 1e-6 &&
                                InputFrameDelay::ComputeStage1GameBudgetCapMs(
                                    Bucket::Pair, kPeriod60, 29.0, 14.0) == 0.0 &&
                                std::fabs(InputFrameDelay::ComputeStage1GameBudgetCapMs(
                                              Bucket::Pair, kPeriod60, 12.0, 14.0) -
                                          14.0) < 1e-9 &&
                                InputFrameDelay::ComputeStage1GameBudgetCapMs(
                                    Bucket::SingleStep, kPeriod60, 20.0, 14.0) == 0.0 &&
                                std::fabs(InputFrameDelay::ComputeStage1GameBudgetCapMs(
                                              Bucket::SingleStep, kPeriod60, 10.0, 14.0) -
                                          14.0) < 1e-9 &&
                                std::fabs(InputFrameDelay::ComputeStage1GameBudgetCapMs(
                                              Bucket::Native30, kPeriod60, 24.80, 14.0) -
                                          14.0) < 1e-9 &&
                                std::fabs(InputFrameDelay::ComputeStage1GameBudgetCapMs(
                                              Bucket::SingleNonStep, kPeriod60, 24.80, 14.0) -
                                          14.0) < 1e-9,
                            "ComputeStage1GameBudgetCapMs caps Pair/heavy SingleStep while leaving Native30 and SingleNonStep uncapped");

                    InputFrameDelay gameCapDelay;
                    gameCapDelay.SetUnifiedAdaptiveEnabled(true);
                    for (size_t i = 0U; i < InputFrameDelay::kWindow; ++i) {
                        gameCapDelay.Observe(Bucket::Pair, 12.0, 0.0);
                        gameCapDelay.ObserveRenderHeadroom(
                            Bucket::Pair, {0.0, 12.0, 8.0, true, false, 0.0, 8.0, kPeriod60});
                        gameCapDelay.Observe(Bucket::SingleStep, 8.0, 0.0);
                        gameCapDelay.ObserveRenderHeadroom(
                            Bucket::SingleStep, {0.0, 12.0, 8.0, true, false, 0.0, 8.0, kPeriod60});
                        gameCapDelay.Observe(Bucket::Native30, 11.5, 0.0);
                        gameCapDelay.ObserveRenderHeadroom(
                            Bucket::Native30, {0.0, 12.0, 8.0, true, false, 0.0, 8.0, kPeriod60});
                    }
                    Require(gameCapDelay.Stage1DelayMs(Bucket::Pair) > expPairCap + 3.0 &&
                                gameCapDelay.CrossBoundaryDelayMs(Bucket::Pair) > 0.0,
                            "before game P90 cap, light-GPU Pair bucket should arm >7 ms Stage 1 and active Stage 2");

                    gameCapDelay.SetGamePairP90Ms(kPeriod60, 24.80);
                    Require(std::fabs(gameCapDelay.GamePairP90Ms() - 24.80) < 1e-9 &&
                                std::fabs(gameCapDelay.Stage1DelayMs(Bucket::Pair) - expPairCap) < 1e-6 &&
                                gameCapDelay.CrossBoundaryDelayMs(Bucket::Pair) == 0.0 &&
                                gameCapDelay.DelayMs(Bucket::SingleStep) == 0.0 &&
                                std::fabs(gameCapDelay.Stage1DelayMs(Bucket::Native30) - 9.5) < 1e-9,
                            "SetGamePairP90Ms(24.80) caps Pair Stage 1, disables Pair Stage 2, zeroes SingleStep, and preserves Native30");

                    gameCapDelay.SetGamePairP90Ms(kPeriod60, 29.0);
                    Require(gameCapDelay.DelayMs(Bucket::Pair) == 0.0,
                            "SetGamePairP90Ms(29.0) zeroes Pair delay completely when CPU P90 consumes pair budget");

                    gameCapDelay.Reset();
                    Require(gameCapDelay.GamePairP90Ms() == 0.0,
                            "InputFrameDelay::Reset clears stored GamePairP90Ms");
                }

                // 8) Wave H6A-2: 64-pass PassBusyMs high-water ring, budget-relative
                //    cap, non-shortenable 30-pass miss cooldown + halved ceiling +
                //    120-pass recovery, and cadence-change bucket reset.
                {
                    constexpr double kPeriod60 = 1000.0 / 60.0;
                    // 8a) 64-entry PassBusyMs ring retains a periodic spike for 64 passes
                    //     and evicts cleanly after 64 clean passes.
                    InputFrameDelay busyCap;
                    busyCap.SetUnifiedAdaptiveEnabled(true);
                    busyCap.SetGamePairP90Ms(kPeriod60, 0.0);
                    for (size_t i = 0U; i < InputFrameDelay::kWindow; ++i) {
                        busyCap.Observe(Bucket::Native30, 12.0, 0.0);
                        busyCap.ObserveRenderHeadroom(
                            Bucket::Native30, {0.0, 13.0, 10.0, true, false, 0.0, 5.0, kPeriod60});
                    }
                    // Budget-relative cap before any PassBusyMs sample: 16.6667 - 3.0 = 13.6667 ms.
                    const double expBudgetCap = kPeriod60 - InputFrameDelay::kPassBusySafetyMarginMs;
                    Require(busyCap.ChainCapMsForBucket(Bucket::Native30) < 0.0 &&
                                std::fabs(busyCap.ActiveTotalCapMsForBucket(Bucket::Native30) - expBudgetCap) < 1e-6 &&
                                busyCap.DelayMs(Bucket::Native30) <= expBudgetCap + 1e-6,
                            "Wave H6A-2: budget-relative cap replaces fixed 22 ms when singlePeriodMs > 0");
                    const double expPairBudgetCap = 2.0 * kPeriod60 - InputFrameDelay::kPassBusySafetyMarginMs;
                    Require(std::fabs(busyCap.ActiveTotalCapMsForBucket(Bucket::Pair) - expPairBudgetCap) < 1e-6,
                            "Wave H6A-2: Pair budget-relative cap replaces fixed 36 ms when singlePeriodMs > 0");

                    // Inject a 9.0 ms busy spike: chainCap = 16.6667 - 9.0 - 3.0 = 4.6667 ms.
                    busyCap.ObservePassBusy(Bucket::Native30, 9.0);
                    const double expSpikeChainCap =
                        kPeriod60 - 9.0 - InputFrameDelay::kPassBusySafetyMarginMs;
                    Require(std::fabs(busyCap.PassBusyHighWaterMs(Bucket::Native30) - 9.0) < 1e-9 &&
                                std::fabs(busyCap.ChainCapMsForBucket(Bucket::Native30) - expSpikeChainCap) < 1e-6 &&
                                std::fabs(busyCap.Stage1DelayMs(Bucket::Native30) - expSpikeChainCap) < 1e-6 &&
                                std::fabs(busyCap.DelayMs(Bucket::Native30) - expSpikeChainCap) < 1e-6,
                            "Wave H6A-2: PassBusyMs high-water clamps Stage 1 and total delay to chainCap");
                    // 63 clean 4.0 ms passes still retain the 9.0 ms spike in the 64-entry ring.
                    for (size_t i = 0U; i < InputFrameDelay::kPassBusyWindow - 1U; ++i) {
                        busyCap.ObservePassBusy(Bucket::Native30, 4.0);
                    }
                    Require(std::fabs(busyCap.PassBusyHighWaterMs(Bucket::Native30) - 9.0) < 1e-9 &&
                                std::fabs(busyCap.ChainCapMsForBucket(Bucket::Native30) - expSpikeChainCap) < 1e-6,
                            "Wave H6A-2: 64-entry PassBusyMs ring retains spike through pass 63");
                    // 64th clean 4.0 ms pass evicts the 9.0 ms spike cleanly.
                    busyCap.ObservePassBusy(Bucket::Native30, 4.0);
                    const double expCleanChainCap =
                        kPeriod60 - 4.0 - InputFrameDelay::kPassBusySafetyMarginMs;
                    Require(std::fabs(busyCap.PassBusyHighWaterMs(Bucket::Native30) - 4.0) < 1e-9 &&
                                std::fabs(busyCap.ChainCapMsForBucket(Bucket::Native30) - expCleanChainCap) < 1e-6 &&
                                std::fabs(busyCap.Stage1DelayMs(Bucket::Native30) - expCleanChainCap) < 1e-6,
                            "Wave H6A-2: 64th clean pass evicts old spike and restores higher chainCap");

                    // 8b) Non-shortenable 30-pass deadline-miss cooldown + halved ceiling + 120-pass recovery.
                    InputFrameDelay missCool;
                    missCool.SetUnifiedAdaptiveEnabled(true);
                    missCool.SetGamePairP90Ms(kPeriod60, 0.0);
                    for (size_t i = 0U; i < InputFrameDelay::kWindow; ++i) {
                        missCool.Observe(Bucket::Native30, 2.0, 10.0);
                        missCool.ObserveRenderHeadroom(
                            Bucket::Native30, {0.0, 12.0, 8.0, true, false, 0.0, 6.0, kPeriod60});
                    }
                    missCool.ObserveRenderHeadroom(
                        Bucket::Native30, {0.0, 0.0, 0.0, true, true, 0.0, 6.0, kPeriod60});
                    Require(missCool.DelayMs(Bucket::Native30) == 0.0 &&
                                std::fabs(missCool.DelayCeilingMsForBucket(Bucket::Native30) - 5.0) < 1e-9,
                            "Wave H6A-2: deadline miss arms 30-pass cooldown and halves ceiling to 5.0 ms");
                    // A hard near-miss during cooldown must NEVER shorten 30 passes down to 6!
                    missCool.Observe(Bucket::Native30, 0.0, 0.0);
                    for (uint32_t i = 0U; i < InputFrameDelay::kDeadlineMissCooldownPasses - 1U; ++i) {
                        missCool.Observe(Bucket::Native30, 12.0, 0.0);
                        missCool.ObserveRenderHeadroom(
                            Bucket::Native30, {0.0, 12.0, 8.0, true, false, 0.0, 6.0, kPeriod60});
                        Require(missCool.DelayMs(Bucket::Native30) == 0.0,
                                "Wave H6A-2: hard near-miss must not shorten 30-pass deadline-miss cooldown");
                    }
                    // Pass 30 expires cooldown: delay resumes capped at DelayCeilingMs (5.0 ms).
                    missCool.Observe(Bucket::Native30, 12.0, 0.0);
                    missCool.ObserveRenderHeadroom(
                        Bucket::Native30, {0.0, 12.0, 8.0, true, false, 0.0, 6.0, kPeriod60});
                    Require(std::fabs(missCool.Stage1DelayMs(Bucket::Native30) - 5.0) < 1e-9 &&
                                std::fabs(missCool.DelayMs(Bucket::Native30) - 5.0) < 1e-9,
                            "Wave H6A-2: after 30 clean passes delay resumes capped at halved DelayCeilingMs");
                    // 120 clean post-cooldown render frames raise DelayCeilingMs by +1.0 ms (5.0 -> 6.0).
                    // Pass 30 above was already clean post-cooldown frame #1 (Cooldown hit 0 before ObserveRenderHeadroom).
                    for (uint32_t i = 0U; i < InputFrameDelay::kDelayCeilingRecoveryPasses - 2U; ++i) {
                        missCool.ObserveRenderHeadroom(
                            Bucket::Native30, {0.0, 12.0, 8.0, true, false, 0.0, 6.0, kPeriod60});
                    }
                    Require(std::fabs(missCool.DelayCeilingMsForBucket(Bucket::Native30) - 5.0) < 1e-9,
                            "Wave H6A-2: ceiling holds until 120 clean post-cooldown frames");
                    missCool.ObserveRenderHeadroom(
                        Bucket::Native30, {0.0, 12.0, 8.0, true, false, 0.0, 6.0, kPeriod60});
                    Require(std::fabs(missCool.DelayCeilingMsForBucket(Bucket::Native30) - 6.0) < 1e-9,
                            "Wave H6A-2: 120 clean post-cooldown frames recover DelayCeilingMs by +1.0 ms");
                    // CoolForSceneTransition clears PassBusyMs ring and DelayCeilingMs.
                    missCool.ObservePassBusy(Bucket::Native30, 11.0);
                    missCool.CoolForSceneTransition();
                    Require(missCool.PassBusyHighWaterMs(Bucket::Native30) == 0.0 &&
                                missCool.DelayCeilingMsForBucket(Bucket::Native30) == 0.0,
                            "Wave H6A-2: CoolForSceneTransition clears busy ring and DelayCeilingMs");

                    // 8c) NotifyCadenceChange resets bucket and holds 6-pass cooldown.
                    InputFrameDelay cadence = busyCap;
                    Require(cadence.DelayMs(Bucket::Native30) > 0.0,
                            "Wave H6A-2: bucket warmed before NotifyCadenceChange");
                    cadence.NotifyCadenceChange(Bucket::Native30);
                    Require(cadence.DelayMs(Bucket::Native30) == 0.0 &&
                                cadence.PassBusyHighWaterMs(Bucket::Native30) == 0.0 &&
                                cadence.DelayCeilingMsForBucket(Bucket::Native30) == 0.0,
                            "Wave H6A-2: NotifyCadenceChange clears bucket immediately");
                    for (uint32_t i = 0U; i < InputFrameDelay::kCooldownPasses - 1U; ++i) {
                        cadence.Observe(Bucket::Native30, 12.0, 0.0);
                        Require(cadence.DelayMs(Bucket::Native30) == 0.0,
                                "Wave H6A-2: NotifyCadenceChange holds 0 ms through 6-pass cooldown");
                    }
                    cadence.Observe(Bucket::Native30, 12.0, 0.0);
                    Require(cadence.Stage1DelayMs(Bucket::Native30) > 0.0,
                            "Wave H6A-2: NotifyCadenceChange resumes after 6th clean pass in unified adaptive mode");
                }
            }
        }

        // Single-bucket Reset clears only the specified bucket; full Reset clears all.
        multi.Reset(Bucket::Native30);
        Require(multi.DelayMs(Bucket::Native30) == 0.0 &&
                    multi.DelayMs(Bucket::Pair) > 0.0 &&
                    multi.DelayMs(Bucket::SingleStep) > 0.0 &&
                    multi.DelayMs(Bucket::SingleNonStep) > 0.0,
                "single-bucket Reset leaves other cadence buckets intact");
        multi.Reset();
        Require(multi.DelayMs(Bucket::Pair) == 0.0 &&
                    multi.DelayMs(Bucket::SingleStep) == 0.0 &&
                    multi.DelayMs(Bucket::SingleNonStep) == 0.0 &&
                    multi.DelayMs(Bucket::Native30) == 0.0,
                "full Reset clears every cadence bucket");
    }
    const auto& character = sm3dl.MapCharacterShortcut;
    Require(character.ButtonMask == NativeA32HidButtonMask(NativeA32HidButton::Select) && character.TouchX == 292U &&
                character.TouchY == 192U && character.ConsumeButton,
            "the SM3DL profile does not turn Select on the map into the Mario/Luigi tap only");

    // --- pointer on the presented upper screen ---
    // The mapper stands for CtrSingleScreenComposer::MapTouch: here one
    // element, lower (100..220, 90..150), drawn 40 pixels to the right.
    float seenX = -1.0F;
    float seenY = -1.0F;
    unsigned calls = 0;
    const NativeA32SingleScreenTouchMapper mapper =
        [&](float upperX, float upperY) -> std::optional<std::pair<uint16_t, uint16_t>> {
        seenX = upperX;
        seenY = upperY;
        ++calls;
        if (upperX < 140.0F || upperX > 260.0F || upperY < 90.0F || upperY > 150.0F) return std::nullopt;
        return std::pair<uint16_t, uint16_t>{static_cast<uint16_t>(upperX - 40.0F), static_cast<uint16_t>(upperY)};
    };
    // 1280x720: the 400x240 upper screen is fitted to 1200x720 at x 40.
    RequireTouch(MapHostPointerToSingleScreenTouch(640, 360, 1280, 720, true, mapper), true, true, 160, 120,
                 "the window centre did not map through the upper screen's centre");
    Require(std::fabs(seenX - 200.0F) < 0.01F && std::fabs(seenY - 120.0F) < 0.01F,
            "the mapper was not given upper-screen coordinates");
    RequireTouch(MapHostPointerToSingleScreenTouch(40 + 150 * 3, 100 * 3, 1280, 720, true, mapper), true, true, 110,
                 100, "an element's point did not map to its lower-screen position");
    RequireTouch(MapHostPointerToSingleScreenTouch(640, 360, 1280, 720, false, mapper), true, false, 160, 120,
                 "a released pointer did not keep its mapped position");
    RequireTouch(MapHostPointerToSingleScreenTouch(40 + 20 * 3, 20 * 3, 1280, 720, true, mapper), false, false, 0, 0,
                 "a point with no lower-screen element became a touch");
    calls = 0;
    RequireTouch(MapHostPointerToSingleScreenTouch(20, 360, 1280, 720, true, mapper), false, false, 0, 0,
                 "the pillarbox became a touch");
    Require(calls == 0U, "the mapper was asked about a point outside the upper screen");
    // 1920x1080 and a 4:3 window.
    RequireTouch(MapHostPointerToSingleScreenTouch(960, 540, 1920, 1080, true, mapper), true, true, 160, 120,
                 "the 1080p centre did not map");
    RequireTouch(MapHostPointerToSingleScreenTouch(400, 300, 800, 600, true, mapper), true, true, 160, 120,
                 "the 4:3 centre did not map");
    RequireTouch(MapHostPointerToSingleScreenTouch(400, 30, 800, 600, true, mapper), false, false, 0, 0,
                 "the letterbox became a touch");
    RequireTouch(MapHostPointerToSingleScreenTouch(640, 360, 1280, 720, true, {}), false, false, 0, 0,
                 "a missing mapper produced a touch");
    RequireTouch(MapHostPointerToSingleScreenTouch(640, 360, 0, 720, true, mapper), false, false, 0, 0,
                 "an invalid window size produced a touch");
    // Widescreen 16:9: the picture is 426.67 upper-screen pixels wide and
    // fills a 1280x720 window (3 window pixels per upper-screen pixel); the
    // native 400 are its middle, so the window's left edge is x -13.33.
    SetNativeA32SingleScreenPresentedWidth(400.0F * 16.0F / 15.0F);
    RequireTouch(MapHostPointerToSingleScreenTouch(640, 360, 1280, 720, true, mapper), true, true, 160, 120,
                 "the widescreen window centre did not map through the upper screen's centre");
    Require(std::fabs(seenX - 200.0F) < 0.01F, "the widescreen centre is not upper-screen x 200");
    (void)MapHostPointerToSingleScreenTouch(20, 360, 1280, 720, true, mapper);
    Require(std::fabs(seenX - (20.0F / 3.0F - 40.0F / 3.0F)) < 0.01F,
            "a point in the widescreen margin was not given as a negative x");
    SetNativeA32SingleScreenPresentedWidth(400.0F);

    const NativeA32SingleScreenTouchMapper outside = [](float, float) {
        return std::optional<std::pair<uint16_t, uint16_t>>{std::pair<uint16_t, uint16_t>{320U, 240U}};
    };
    RequireTouch(MapHostPointerToSingleScreenTouch(640, 360, 1280, 720, true, outside), false, false, 0, 0,
                 "a position outside the lower screen became a touch");

    // --- D-pad Up taps the reserve item ---
    const uint32_t up = NativeA32HidButtonMask(NativeA32HidButton::DpadUp);
    const uint32_t a = NativeA32HidButtonMask(NativeA32HidButton::A);
    const auto sample = [&](uint32_t buttons, bool allowed, bool consume, CtrTouchShortcutState& state,
                            const CtrTitleTouchShortcut& which, bool realTouch = false) {
        NativeA32InputFrame frame;
        frame.Hid.Buttons = buttons;
        if (realTouch) {
            frame.Hid.TouchX = 10U;
            frame.Hid.TouchY = 20U;
            frame.Hid.TouchPressed = true;
        }
        const bool applied = ApplyCtrTitleTouchShortcut(frame, which, allowed, consume, state);
        Require(applied == (frame.Hid.TouchPressed && !realTouch), "the return value does not match the sample");
        return frame;
    };
    {
        // Held for exactly three consumed refreshes, once per press.
        CtrTouchShortcutState state;
        auto frame = sample(a, true, true, state, shortcut);
        Require(!frame.Hid.TouchPressed && frame.Hid.Buttons == a, "a touch appeared without D-pad Up");
        for (unsigned refresh = 0; refresh < 3U; ++refresh) {
            frame = sample(up | a, true, true, state, shortcut);
            Require(frame.Hid.TouchPressed && frame.Hid.TouchX == 160U && frame.Hid.TouchY == 131U,
                    "D-pad Up did not tap the reserve item");
            Require(frame.Hid.Buttons == (up | a), "the shortcut changed the buttons");
        }
        for (unsigned refresh = 0; refresh < 5U; ++refresh) {
            frame = sample(up, true, true, state, shortcut);
            Require(!frame.Hid.TouchPressed, "holding D-pad Up kept or repeated the tap");
        }
        frame = sample(0U, true, true, state, shortcut);
        Require(!frame.Hid.TouchPressed, "releasing D-pad Up tapped");
        frame = sample(up, true, true, state, shortcut);
        Require(frame.Hid.TouchPressed, "a second press did not tap again");
    }
    {
        // A press shorter than the tap still gives the whole tap.
        CtrTouchShortcutState state;
        Require(sample(up, true, true, state, shortcut).Hid.TouchPressed &&
                    sample(0U, true, true, state, shortcut).Hid.TouchPressed &&
                    sample(0U, true, true, state, shortcut).Hid.TouchPressed &&
                    !sample(0U, true, true, state, shortcut).Hid.TouchPressed,
                "a short press did not give a three-refresh tap");
    }
    {
        // Host polls a guest refresh does not consume do not use the tap up.
        CtrTouchShortcutState state;
        for (unsigned poll = 0; poll < 6U; ++poll) {
            Require(sample(up, true, false, state, shortcut).Hid.TouchPressed, "an unconsumed poll lost the tap");
        }
        Require(state.RemainingRefreshes == 3U, "unconsumed polls used the tap up");
        Require(sample(up, true, true, state, shortcut).Hid.TouchPressed &&
                    sample(up, true, true, state, shortcut).Hid.TouchPressed &&
                    sample(up, true, true, state, shortcut).Hid.TouchPressed &&
                    !sample(up, true, true, state, shortcut).Hid.TouchPressed,
                "the tap did not last three consumed refreshes");
    }
    {
        // Not in a level: D-pad Up is menu navigation and taps nothing, also
        // when the level layout appears while it is still held.
        CtrTouchShortcutState state;
        Require(!sample(up, false, true, state, shortcut).Hid.TouchPressed &&
                    !sample(up, true, true, state, shortcut).Hid.TouchPressed,
                "D-pad Up tapped outside a level or without a new press");
        Require(sample(0U, true, true, state, shortcut).Hid.Buttons == 0U &&
                    sample(up, true, true, state, shortcut).Hid.TouchPressed,
                "a new press in a level did not tap");
    }
    {
        // A real touch wins and the tap is not replayed after it.
        CtrTouchShortcutState state;
        auto frame = sample(up, true, true, state, shortcut, true);
        Require(frame.Hid.TouchPressed && frame.Hid.TouchX == 10U && frame.Hid.TouchY == 20U,
                "the shortcut replaced a real touch");
        frame = sample(up, true, true, state, shortcut, true);
        frame = sample(up, true, true, state, shortcut, true);
        Require(!sample(up, true, true, state, shortcut).Hid.TouchPressed, "the tap was replayed after a real touch");
    }
    {
        // ConsumeButton: the title does not see the button while allowed.
        auto consuming = shortcut;
        consuming.ConsumeButton = true;
        CtrTouchShortcutState state;
        auto frame = sample(up | a, true, true, state, consuming);
        Require(frame.Hid.TouchPressed && frame.Hid.Buttons == a, "the consumed button reached the title");
        frame = sample(up | a, false, true, state, consuming);
        Require(frame.Hid.Buttons == (up | a), "the button was consumed although the shortcut is not allowed");
    }
    {
        // No shortcut (disabled): nothing changes, whatever the arguments.
        CtrTouchShortcutState state;
        const auto frame = sample(up | a, true, true, state, decltype(sm3dl.ReserveItemShortcut){});
        Require(!frame.Hid.TouchPressed && frame.Hid.Buttons == (up | a) && !state.ButtonHeld &&
                    state.RemainingRefreshes == 0U,
                "a disabled shortcut changed the input");
    }
}

} // namespace

// L and R on the world map choose a world (the arrow shows it); half a
// second after the last press that world's tab is tapped once.
void TestMapWorldShortcut() {
    const uint32_t l = NativeA32HidButtonMask(NativeA32HidButton::L);
    const uint32_t r = NativeA32HidButtonMask(NativeA32HidButton::R);
    const uint32_t b = NativeA32HidButtonMask(NativeA32HidButton::B);
    const auto sample = [&](uint32_t buttons, int selected, bool allowed, CtrMapWorldShortcutState& state,
                            bool realTouch = false, bool ready = true) {
        NativeA32InputFrame frame;
        frame.Hid.Buttons = buttons;
        if (realTouch) {
            frame.Hid.TouchX = 10U;
            frame.Hid.TouchY = 20U;
            frame.Hid.TouchPressed = true;
        }
        const bool applied = ApplyCtrMapWorldShortcut(frame, selected, allowed, true, state, ready);
        Require(applied == (frame.Hid.TouchPressed && !realTouch), "the return value does not match the sample");
        return frame;
    };
    // Refreshes with nothing pressed until the tap (or `limit`); returns the
    // tap's x, 0 when there was none.
    const auto waitForTap = [&](int selected, CtrMapWorldShortcutState& state, unsigned limit, bool ready = true) {
        for (unsigned refresh = 0; refresh < limit; ++refresh) {
            const auto frame = sample(0U, selected, true, state, false, ready);
            if (frame.Hid.TouchPressed) return static_cast<unsigned>(frame.Hid.TouchX);
        }
        return 0U;
    };
    {
        // R at world 3 (tab 2): nothing at once, the arrow goes to tab 3;
        // tab 3 (x 140) is tapped for three refreshes half a second later;
        // L and R never reach the title on the map.
        CtrMapWorldShortcutState state;
        auto frame = sample(r | b, 2, true, state);
        Require(!frame.Hid.TouchPressed && frame.Hid.Buttons == b, "R tapped at once or reached the title");
        Require(CtrMapWorldPreviewTab(state) == 3, "the arrow did not move to the chosen world");
        unsigned refresh = 1;
        while (refresh < kCtrMapWorldSettleRefreshes - 1U) {
            frame = sample(0U, 2, true, state);
            Require(!frame.Hid.TouchPressed, "tapped before half a second without a press");
            ++refresh;
        }
        unsigned taps = 0;
        for (unsigned more = 0; more < 6U; ++more) {
            frame = sample(0U, 2, true, state);
            if (frame.Hid.TouchPressed) {
                ++taps;
                Require(frame.Hid.TouchX == 140U && frame.Hid.TouchY == 24U, "the tap was not on world 4's tab");
            }
        }
        Require(taps == kCtrMapWorldTapRefreshes, "the tap did not last three refreshes");
        Require(CtrMapWorldPreviewTab(state) == 3, "the arrow left the tapped world before the game selected it");
        sample(0U, 3, true, state);
        Require(CtrMapWorldPreviewTab(state) == -1, "the arrow was kept after the game selected the world");
    }
    {
        // Three quick presses of L from world 6 (tab 5): one tap, on world 3.
        CtrMapWorldShortcutState state;
        for (int press = 0; press < 3; ++press) {
            sample(l, 5, true, state);
            sample(0U, 5, true, state);
        }
        Require(CtrMapWorldPreviewTab(state) == 2, "three presses of L did not choose three worlds back");
        Require(waitForTap(5, state, 60U) == 100U, "three presses of L did not tap world 3's tab");
    }
    {
        // L then R: back where it started, nothing is tapped. At the first
        // tab L does nothing, at the last R does nothing, an unknown tab
        // taps nothing.
        CtrMapWorldShortcutState state;
        sample(l, 4, true, state);
        sample(0U, 4, true, state);
        sample(r, 4, true, state);
        Require(waitForTap(4, state, 60U) == 0U && CtrMapWorldPreviewTab(state) == -1, "L then R tapped something");
        sample(0U, 0, true, state);
        sample(l, 0, true, state);
        Require(waitForTap(0, state, 60U) == 0U, "L at the first world tapped something");
        sample(r, 7, true, state);
        Require(waitForTap(7, state, 60U) == 0U, "R at the last world tapped something");
        CtrMapWorldShortcutState unknown;
        sample(r, -1, true, unknown);
        Require(waitForTap(-1, unknown, 60U) == 0U, "R with no known world tapped something");
    }
    {
        // While the map still changes world (not ready): presses count and
        // stay away from the title; the tap waits until the map is at rest.
        CtrMapWorldShortcutState state;
        auto frame = sample(r, 3, true, state, false, false);
        Require(!frame.Hid.TouchPressed && frame.Hid.Buttons == 0U, "R tapped or reached the title while the map changed world");
        sample(0U, 3, true, state, false, false);
        sample(r, 3, true, state, false, false);
        Require(waitForTap(3, state, 60U, false) == 0U, "tapped while the map changed world");
        Require(waitForTap(3, state, 5U) == 220U, "the two presses did not tap world 6's tab once the map was at rest");
    }
    {
        // A press after the tap counts from the tapped world.
        CtrMapWorldShortcutState state;
        sample(r, 1, true, state);
        Require(waitForTap(1, state, 60U) == 100U, "R did not tap world 3's tab");
        sample(r, 1, true, state);
        Require(CtrMapWorldPreviewTab(state) == 3, "a press after the tap did not count from the tapped world");
    }
    {
        // Not on the map: L and R pass through, nothing is tapped, and a
        // choice in progress is dropped.
        CtrMapWorldShortcutState state;
        sample(r, 3, true, state);
        const auto frame = sample(l | r, 3, false, state);
        Require(!frame.Hid.TouchPressed && frame.Hid.Buttons == (l | r), "the shortcut acted outside the map");
        Require(CtrMapWorldPreviewTab(state) == -1, "a choice was kept outside the map");
    }
    {
        // A real touch wins.
        CtrMapWorldShortcutState state;
        sample(r, 2, true, state);
        for (unsigned refresh = 0; refresh < 40U; ++refresh) {
            const auto frame = sample(0U, 2, true, state, true);
            Require(frame.Hid.TouchX == 10U, "the tap replaced a real touch");
        }
    }
    {
        // Locked worlds are never previewed or tapped: with only W1 and W2
        // unlocked (mask 0x03), R on W2 does nothing and R twice from W1
        // clamps to W2.
        CtrMapWorldShortcutState state;
        auto sampleMasked = [&](uint32_t buttons, int selected, uint8_t mask) {
            NativeA32InputFrame frame;
            frame.Hid.Buttons = buttons;
            ApplyCtrMapWorldShortcut(frame, selected, true, true, state, true, mask);
            return frame;
        };
        auto frame = sampleMasked(r, 1, 0x03U);
        Require(!frame.Hid.TouchPressed && frame.Hid.Buttons == 0U && CtrMapWorldPreviewTab(state) == -1,
                "R on the last unlocked world moved the preview onto a locked tab");
        for (unsigned refresh = 0; refresh < 60U; ++refresh) {
            Require(!sampleMasked(0U, 1, 0x03U).Hid.TouchPressed, "R on the last unlocked world tapped a locked tab");
        }
        sampleMasked(r, 0, 0x03U);
        sampleMasked(0U, 0, 0x03U);
        sampleMasked(r, 0, 0x03U);
        Require(CtrMapWorldPreviewTab(state) == 1, "repeated R from W1 did not clamp at W2");
        unsigned tapX = 0U;
        for (unsigned refresh = 0; refresh < 60U; ++refresh) {
            const auto f = sampleMasked(0U, 0, 0x03U);
            if (f.Hid.TouchPressed) {
                tapX = f.Hid.TouchX;
                break;
            }
        }
        Require(tapX == 60U, "clamped R did not tap W2");
        // Non-contiguous unlocked mask (W1, W2, W4 = 0x0B): R from W2 skips
        // locked W3 and lands on W4.
        CtrMapWorldShortcutState skipState;
        NativeA32InputFrame skipFrame;
        skipFrame.Hid.Buttons = r;
        ApplyCtrMapWorldShortcut(skipFrame, 1, true, true, skipState, true, 0x0BU);
        Require(CtrMapWorldPreviewTab(skipState) == 3, "R did not skip a locked tab to reach W4");
    }
}


// Single Joy-Con Button Mapping: its own six-button list, its own profile file
// (never config/button_map), and P1 / P2 sideways Joy-Cons routed through it
// while upright controllers keep the full bindings.
void TestSingleJoyConButtonMappingProfile() {
    using GB = Sm3dlNativeGame::NativeGamepadButton;
    using Action = Sm3dlNativeGame::NativeControlAction;
    namespace SB = StarboardCtr;
    const auto hid = [](GB b) { return SB::CanonicalCtrHidForGamepadBit(static_cast<unsigned>(b)); };
    const auto gbit = [](GB b) { return uint32_t{1U} << static_cast<unsigned>(b); };
    // List filtering: only buttons a single sideways Joy-Con has.
    Require(SB::kSingleJoyConSlotCount == 6U, "single Joy-Con list has six rows");
    const std::array<GB, 6> wantButtons{GB::A, GB::B, GB::X, GB::Y, GB::LeftShoulder, GB::RightShoulder};
    const std::array<std::string_view, 6> wantLabels{"A (Right)", "B (Bottom)", "X (Top)", "Y (Left)", "SL", "SR"};
    for (size_t i = 0U; i < SB::kSingleJoyConSlotCount; ++i) {
        Require(SB::kSingleJoyConSlots[i].Button == wantButtons[i] &&
                    std::string_view(SB::kSingleJoyConSlots[i].Label) == wantLabels[i],
                "single Joy-Con list: rotated A/B/X/Y, SL and SR in order");
        const GB b = SB::kSingleJoyConSlots[i].Button;
        Require(b != GB::LeftTrigger && b != GB::RightTrigger && b != GB::DpadUp && b != GB::DpadDown &&
                    b != GB::DpadLeft && b != GB::DpadRight && b != GB::LeftStick && b != GB::RightStick &&
                    b != GB::Back && b != GB::Start,
                "single Joy-Con list hides ZL, ZR, D-Pad, L3, R3, Select and Start rows");
    }
    // Profile edits swap so a target is on one button at most.
    SB::SingleJoyConMapping m = SB::DefaultSingleJoyConMapping();
    Require(SB::RebindSingleJoyConSlot(m, 0U, Action::B) == 1U && m.Targets[0] == Action::B &&
                m.Targets[1] == Action::A,
            "single Joy-Con: binding A (Right) to B swaps with B (Bottom)");
    Require(SB::CycleSingleJoyConSlot(m, 4U, 1) == SB::kSingleJoyConSlotCount && m.Targets[4] == Action::Zl,
            "single Joy-Con: SL steps L -> ZL");
    Require(SB::ResetSingleJoyConSlot(m, 4U) == SB::kSingleJoyConSlotCount && m.Targets[4] == Action::L,
            "single Joy-Con: reset row puts SL back on L");
    SB::SingleJoyConMapping parsed{};
    Require(SB::ParseSingleJoyConMapping(SB::SerializeSingleJoyConMapping(m), parsed) && parsed == m,
            "single Joy-Con profile text round-trips");
    Require(!SB::ParseSingleJoyConMapping("a=b\nzl=a\nbogus\n", parsed) && parsed.Targets[0] == Action::B,
            "single Joy-Con profile parser keeps valid lines and rejects unknown ones");
    // Separate file, atomic save, reset only the single Joy-Con profile.
    const auto dir = std::filesystem::temp_directory_path() / "starboard_single_joycon_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string fullPath = (dir / "button_map").string();
    const std::string singlePath = (dir / SB::kSingleJoyConMappingFileName).string();
    {
        std::FILE* f = std::fopen(fullPath.c_str(), "wb");
        std::fputs("a=y\n", f);
        std::fclose(f);
    }
    const auto readAll = [](const std::string& path) {
        std::string text;
        if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
            char c = 0;
            while (std::fread(&c, 1U, 1U, f) == 1U) text.push_back(c);
            std::fclose(f);
        }
        return text;
    };
    SB::SingleJoyConMapping loaded{};
    Require(!SB::LoadSingleJoyConMappingFile(singlePath, loaded) && loaded == SB::DefaultSingleJoyConMapping(),
            "missing single Joy-Con profile loads the defaults");
    Require(SB::SaveSingleJoyConMappingFile(singlePath, m), "single Joy-Con profile saves");
    Require(SB::SaveSingleJoyConMappingFile(singlePath, m), "single Joy-Con profile saves over itself");
    Require(SB::LoadSingleJoyConMappingFile(singlePath, loaded) && loaded == m, "single Joy-Con profile loads back");
    Require(!std::filesystem::exists(singlePath + ".tmp"), "single Joy-Con save leaves no temporary file");
    Require(readAll(fullPath) == "a=y\n", "single Joy-Con save never touches config/button_map");
    Require(SB::SaveSingleJoyConMappingFile(singlePath, SB::DefaultSingleJoyConMapping()) &&
                SB::LoadSingleJoyConMappingFile(singlePath, loaded) && loaded == SB::DefaultSingleJoyConMapping() &&
                readAll(fullPath) == "a=y\n",
            "single Joy-Con reset restores only the single Joy-Con profile");
    std::filesystem::remove_all(dir);
    // Isolation: a full-controller rebind never reaches a sideways Joy-Con,
    // and a single Joy-Con rebind never reaches an upright controller.
    Sm3dlNativeGame::NativeControlConfig base{};
    base.ControllerEnabled = true;
    for (size_t idx = 0U; idx < Sm3dlNativeGame::kNativeControlActionCount; ++idx) {
        base.Bindings[idx].Gamepad = GB::None;
    }
    const auto bind = [&](Action a, GB b) { base.Bindings[static_cast<size_t>(a)].Gamepad = b; };
    bind(Action::A, GB::Y);  // full-controller custom: A action on Y, Y action on A
    bind(Action::Y, GB::A);
    bind(Action::B, GB::B);
    bind(Action::X, GB::X);
    bind(Action::L, GB::LeftShoulder);
    bind(Action::R, GB::RightShoulder);
    bind(Action::Zl, GB::LeftTrigger);
    bind(Action::Zr, GB::RightTrigger);
    bind(Action::Select, GB::Back);
    bind(Action::Start, GB::Start);
    const SB::ButtonMappingTable upright = SB::BuildButtonMappingTable(base);
    const SB::SingleJoyConMapping single = m;  // A (Right) -> B, B (Bottom) -> A
    const auto sidewaysCfg = SB::SingleJoyConControlConfig(base, single);
    const SB::ButtonMappingTable sideways = SB::BuildButtonMappingTable(sidewaysCfg);
    const SB::ButtonMappingTable direct = SB::BuildSingleJoyConButtonMappingTable(single);
    Require(upright.Map(gbit(GB::A)) == hid(GB::Y) && upright.Map(gbit(GB::Y)) == hid(GB::A),
            "upright controller keeps its full-controller rebind");
    Require(sideways.Map(gbit(GB::A)) == hid(GB::B) && sideways.Map(gbit(GB::B)) == hid(GB::A) &&
                sideways.Map(gbit(GB::Y)) == hid(GB::Y) && sideways.Map(gbit(GB::X)) == hid(GB::X) &&
                sideways.Map(gbit(GB::LeftShoulder)) == hid(GB::LeftShoulder) &&
                sideways.Map(gbit(GB::Start)) == hid(GB::Start),
            "sideways Joy-Con follows only the single Joy-Con profile");
    Require(sideways.Map(gbit(GB::LeftStick)) == 0U, "sideways Joy-Con stick click presses nothing");
    for (unsigned bit : {0U, 1U, 2U, 3U, 6U, 7U, 9U, 10U}) {
        Require(sideways.Map(uint32_t{1U} << bit) == direct.Map(uint32_t{1U} << bit),
                "single Joy-Con published table equals the single Joy-Con bindings");
    }
    Require(SB::BuildButtonMappingTable(base).Map(gbit(GB::A)) == hid(GB::Y),
            "single Joy-Con edits never change the full-controller table");
    Require(sidewaysCfg.Bindings[static_cast<size_t>(Action::A)].Gamepad == GB::B &&
                base.Bindings[static_cast<size_t>(Action::A)].Gamepad == GB::Y,
            "single Joy-Con config is a copy; the base bindings stay as they were");
    // Both players: the active single profile routes sideways masks (P1 and
    // a P2 a title reads itself), the active full mapping routes upright ones.
    SB::PublishActiveButtonMapping(base, 77U);
    SB::SetActiveSingleJoyConMapping(single);
    Require(SB::ActiveSingleJoyConMapping() == single, "active single Joy-Con profile is published");
    for (const auto style : {Sm3dlNativeGame::SwitchNpadStyleKind::JoyLeft,
                             Sm3dlNativeGame::SwitchNpadStyleKind::JoyRight}) {
        // JoyLeft Down / JoyRight X is the rotated A (Right).
        const uint64_t raw = style == Sm3dlNativeGame::SwitchNpadStyleKind::JoyLeft ? (uint64_t{1U} << 15U)
                                                                                    : (uint64_t{1U} << 2U);
        const uint32_t mask = Sm3dlNativeGame::StripSingleJoyConSettingsStick(
            Sm3dlNativeGame::MapSwitchNpadStyleButtonsToGamepadMask(raw, style), style);
        Require(SB::MapActiveGamepadMaskToCtrHidButtons(mask, true) == hid(GB::B),
                "P1/P2 sideways A (Right) goes through the single Joy-Con profile");
        Require(SB::MapActiveGamepadMaskToCtrHidButtons(mask, false) == hid(GB::Y),
                "the same mask from an upright controller uses the full mapping");
    }
    SB::ResetActiveSingleJoyConMapping();
    SB::ResetActiveButtonMapping();
    Require(SB::ActiveSingleJoyConMapping() == SB::DefaultSingleJoyConMapping(),
            "reset puts the single Joy-Con profile back to defaults");
    // The solo shortcut's menu button never reaches gameplay while the stick is held.
    for (const auto style : {Sm3dlNativeGame::SwitchNpadStyleKind::JoyLeft,
                             Sm3dlNativeGame::SwitchNpadStyleKind::JoyRight}) {
        const bool left = style == Sm3dlNativeGame::SwitchNpadStyleKind::JoyLeft;
        const uint64_t stickRaw = left ? (uint64_t{1U} << 4U) : (uint64_t{1U} << 5U);
        const uint64_t menuRaw = left ? (uint64_t{1U} << 11U) : (uint64_t{1U} << 10U);
        const uint32_t both = Sm3dlNativeGame::MapSwitchNpadStyleButtonsToGamepadMask(stickRaw | menuRaw, style);
        const uint32_t menuOnly = Sm3dlNativeGame::MapSwitchNpadStyleButtonsToGamepadMask(menuRaw, style);
        Require(Sm3dlNativeGame::StripSingleJoyConSettingsStick(both, style) == 0U,
                "stick + Minus/Plus on a single Joy-Con never pauses the game");
        Require(Sm3dlNativeGame::StripSingleJoyConSettingsStick(menuOnly, style) == gbit(GB::Start),
                "Minus/Plus alone on a single Joy-Con still pauses the game");
    }
}

int main(int argc, char** argv) {
    if (argc == 4 && std::string_view(argv[1]) == "--emit-mouse-aim") {
        EmitMouseAimTimeline(argv[2], argv[3]);
        return 0;
    }
    Require(argc == 1, "usage: [--emit-mouse-aim FILE pitch|yaw]");
    TestShoulderMappings();
    TestSingleJoyConStickAndRemap();
    TestActiveButtonMappingForEveryPlayer();
    TestSingleJoyConButtonMappingProfile();
    TestMapWorldShortcut();
    const auto mousePreset = NativeControlPreset(NativeControlProfile::KeyboardMouse);
    const auto controllerPreset = NativeControlPreset(NativeControlProfile::Controller);
    Require(mousePreset.NativeAimSource == NativeMotionSource::Mouse &&
            mousePreset.FreeCameraSource == NativeMotionSource::Mouse && mousePreset.CaptureMouseInGameplay,
            "keyboard/mouse preset must use mouse for aim and free camera");
    Require(controllerPreset.NativeAimSource == NativeMotionSource::Automatic &&
            controllerPreset.FreeCameraSource == NativeMotionSource::RightStick,
            "controller preset must discover aiming sensors without changing free camera");
    NativeControlHostInputState controllerMotion;
    controllerMotion.RightStickX = 28000;
    controllerMotion.ControllerMotion.GyroscopeValid = true;
    controllerMotion.ControllerMotion.GyroscopeDegreesPerSecond = {-90, 0, -90};
    const auto controllerMapped = MapNativeControlInput(controllerPreset, controllerMotion);
    controllerMotion.ControllerMotion = {};
    const auto withoutSensor = MapNativeControlInput(controllerPreset, controllerMotion);
    Require(controllerMapped.CStick.X > 0 && controllerMapped.CStick.X == withoutSensor.CStick.X &&
            controllerMapped.Hid.GyroscopeDegreesPerSecond[0] < -89.0F &&
            std::abs(controllerMapped.Hid.GyroscopeDegreesPerSecond[1]) > 1.0F,
            "controller preset must combine stick and gyro in aim, but not in camera");
    controllerMotion.RightStickX = 0;
    controllerMotion.ControllerMotion.GyroscopeValid = true;
    controllerMotion.ControllerMotion.AccelerometerValid = true;
    controllerMotion.ControllerMotion.GyroscopeDegreesPerSecond = {-12, 23, 5};
    controllerMotion.ControllerMotion.Accelerometer = {0.1F, -0.95F, 0.2F};
    const auto automaticMotion = MapNativeControlInput(controllerPreset, controllerMotion);
    Require(automaticMotion.Hid.GyroscopeDegreesPerSecond == controllerMotion.ControllerMotion.GyroscopeDegreesPerSecond &&
            automaticMotion.Hid.Accelerometer == controllerMotion.ControllerMotion.Accelerometer &&
            automaticMotion.CStick.X == 0 && automaticMotion.CStick.Y == 0,
            "factory controller preset requires manual setup/calibration for motion aiming");
    auto explicitStick = controllerPreset;
    explicitStick.NativeAimSource = NativeMotionSource::RightStick;
    Require(MapNativeControlInput(explicitStick, controllerMotion).Hid.GyroscopeDegreesPerSecond == std::array<float, 3>{},
            "automatic motion overrides explicit stick-only choice");
    const auto defaults = NativeControlDefaults();
    Require(defaults.ControllerEnabled && defaults.KeyboardEnabled && defaults.MouseEnabled &&
                defaults.MovementStick == NativeAnalogStick::Left &&
                defaults.NativeAimSource == NativeMotionSource::Automatic &&
                defaults.FreeCameraSource == NativeMotionSource::Automatic &&
                defaults.PreferredControllerGuid.empty(),
            "fresh-install controls must accept all devices without a device-specific GUID");
    NativeControlHostInputState defaultGamepad;
    defaultGamepad.LeftStickX = 32767;
    defaultGamepad.RightStickY = 32767;
    const auto mappedDefaultGamepad = MapNativeControlInput(defaults, defaultGamepad);
    Require(mappedDefaultGamepad.Hid.CirclePadX == 154 && mappedDefaultGamepad.CStick.Y == 154,
            "fresh-install defaults discarded controller movement or camera axes");
    const auto keyboardMouse =
        NativeControlPreset(NativeControlProfile::KeyboardMouse);
    Require(keyboardMouse.Profile ==
                NativeControlProfile::KeyboardMouse &&
                keyboardMouse.KeyboardEnabled &&
                keyboardMouse.MouseEnabled &&
                keyboardMouse.Bindings[static_cast<size_t>(
                    NativeControlAction::MoveForward)]
                        .KeyboardPrimary == NativeKeyboardKey::W &&
                keyboardMouse.Bindings[static_cast<size_t>(
                    NativeControlAction::A)]
                        .Mouse == NativeMouseButton::Left,
            "keyboard/mouse preset lost its canonical bindings");

    std::size_t nativeDigitalActions = 0;
    std::size_t nativeTouchShortcuts = 0;
    for (std::size_t index = 0; index < kNativeControlActionCount; ++index) {
        const auto action = static_cast<NativeControlAction>(index);
        ThreeDsRecomp::Input::DigitalControl control;
        if (MapNativeControlActionToThreeDsControl(action, &control)) {
            ++nativeDigitalActions;
            Require(ThreeDsRecomp::Input::NativeRouteFor(control).Channel !=
                        ThreeDsRecomp::Input::NativeChannelKind::None,
                    "an SM3DL binding targets no native 3DS channel");
            NativeControlHostInputState host;
            host.Actions[index] = true;
            auto frame = MapNativeControlInput(keyboardMouse, host);
            ApplyNativeControlShortcutTouch(host, frame);
            Require(!frame.Hid.TouchPressed,
                    "a regular native control became a title shortcut");
            continue;
        }

        ++nativeTouchShortcuts;
        NativeControlHostInputState host;
        host.Actions[index] = true;
        const auto page = ResolveNativeControlPageShortcut(host);
        auto frame = MapNativeControlInput(keyboardMouse, host);
        Require(!frame.Hid.TouchPressed,
                "a title shortcut bypassed its native touch adapter");
        ApplyNativeControlShortcutTouch(host, frame);
        const auto expected = MapTopScreenPageShortcutToNativeTouch(page);
        Require(page != NativeA32TopScreenPage::None && expected.Pressed &&
                    frame.Hid.TouchPressed && frame.Hid.TouchX == expected.X &&
                    frame.Hid.TouchY == expected.Y,
                "an SM3DL convenience binding did not synthesize native touch");
    }
    Require(nativeDigitalActions ==
                ThreeDsRecomp::Input::kDigitalControlCount &&
                nativeTouchShortcuts == 3U,
            "SM3DL actions are duplicated or missing from native routes");

    NativeControlHostInputState mappedHost;
    mappedHost.Actions[static_cast<size_t>(
        NativeControlAction::MoveForward)] = true;
    mappedHost.Actions[static_cast<size_t>(
        NativeControlAction::MoveRight)] = true;
    mappedHost.Actions[static_cast<size_t>(NativeControlAction::A)] = true;
    mappedHost.Actions[static_cast<size_t>(
        NativeControlAction::Start)] = true;
    mappedHost.MouseDeltaX = 2;
    mappedHost.MouseDeltaY = -1;
    mappedHost.SamplePeriodSeconds = 0.01;
    const auto mappedKeyboardMouse =
        MapNativeControlInput(keyboardMouse, mappedHost);
    Require(mappedKeyboardMouse.Hid.CirclePadX == 154 &&
                mappedKeyboardMouse.Hid.CirclePadY == 154 &&
                (mappedKeyboardMouse.Hid.Buttons &
                 NativeA32HidButtonMask(NativeA32HidButton::A)) != 0U &&
                (mappedKeyboardMouse.Hid.Buttons &
                 NativeA32HidButtonMask(NativeA32HidButton::Start)) != 0U &&
                mappedKeyboardMouse.CStick.X == 8 &&
                mappedKeyboardMouse.CStick.Y == 4 &&
                mappedKeyboardMouse.CStick.Kind ==
                    NativeFreeCameraInputKind::Relative &&
                mappedKeyboardMouse.Hid.GyroscopeValid &&
                std::abs(
                    mappedKeyboardMouse.Hid
                        .GyroscopeDegreesPerSecond[0] +
                    35.0F) < 0.001F &&
                std::abs(
                    mappedKeyboardMouse.Hid
                        .GyroscopeDegreesPerSecond[1] +
                    70.0F) < 0.001F,
            "keyboard/mouse profile did not map movement, buttons and "
            "native gyro units");

    auto controllerConfig =
        NativeControlPreset(NativeControlProfile::Controller);
    controllerConfig.GyroscopeBiasDegreesPerSecond =
        {1.0F, 2.0F, 3.0F};
    NativeControlHostInputState controllerHost;
    controllerHost.LeftStickX = 32767;
    controllerHost.RightStickY = 32767;
    controllerHost.ControllerMotion.GyroscopeDegreesPerSecond =
        {11.0F, 22.0F, 33.0F};
    controllerHost.ControllerMotion.GyroscopeValid = true;
    controllerHost.ControllerMotion.Accelerometer =
        {0.25F, -0.9F, 0.1F};
    controllerHost.ControllerMotion.AccelerometerValid = true;
    const auto mappedController =
        MapNativeControlInput(controllerConfig, controllerHost);
    Require(mappedController.Hid.CirclePadX == 154 &&
                mappedController.CStick.Y == 154 &&
                mappedController.Hid.GyroscopeValid &&
                mappedController.Hid.AccelerometerValid &&
                std::abs(
                    mappedController.Hid.GyroscopeDegreesPerSecond[0] -
                    -170.0F) < 0.001F &&
                std::abs(
                    mappedController.Hid.GyroscopeDegreesPerSecond[2] -
                    (20.0F * std::sin(3.14159265358979323846 / 120.0) +
                     30.0F * std::cos(3.14159265358979323846 / 120.0))) < 0.001F,
            "automatic controller profile did not compose calibrated motion with C-stick");
    auto motionOnlyControllerHost = controllerHost;
    motionOnlyControllerHost.RightStickY = 0;
    auto automaticControllerConfig = controllerConfig;
    automaticControllerConfig.NativeAimSource = NativeMotionSource::Automatic;
    const auto mappedControllerMotion =
        MapNativeControlInput(automaticControllerConfig, motionOnlyControllerHost);
    Require(mappedControllerMotion.Hid.GyroscopeValid &&
                mappedControllerMotion.Hid.AccelerometerValid &&
                std::abs(mappedControllerMotion.Hid
                             .GyroscopeDegreesPerSecond[0] -
                         10.0F) < 0.001F &&
                std::abs(mappedControllerMotion.Hid
                             .GyroscopeDegreesPerSecond[2] -
                         30.0F) < 0.001F,
            "automatic controller profile lost calibrated motion fallback");

    auto rightStickAimConfig = controllerConfig;
    rightStickAimConfig.NativeAimSource = NativeMotionSource::RightStick;
    rightStickAimConfig.LookStickDeadZonePercent = 0;
    rightStickAimConfig.RightStickAimMaximumDegreesPerSecond = 180.0F;
    NativeControlHostInputState rightStickAimHost;
    rightStickAimHost.RightStickX = 32767;
    rightStickAimHost.RightStickY = 32767;
    const auto transformedRightStickAim = MapNativeControlInput(
        rightStickAimConfig, rightStickAimHost,
        {.RightStickScale = 2.0F, .RightStickInvertX = true});
    Require(transformedRightStickAim.Hid.GyroscopeValid &&
                std::abs(transformedRightStickAim.Hid
                             .GyroscopeDegreesPerSecond[0] +
                         360.0F) < 0.001F &&
                transformedRightStickAim.Hid.GyroscopeDegreesPerSecond[1] > 0.0F &&
                std::abs(std::hypot(transformedRightStickAim.Hid.GyroscopeDegreesPerSecond[1],
                                    transformedRightStickAim.Hid.GyroscopeDegreesPerSecond[2]) -
                         360.0F) < 0.001F,
            "profile transform did not scale and invert right-stick aim");
    auto smoothedRightStickConfig = rightStickAimConfig;
    smoothedRightStickConfig.FreeCameraSource = NativeMotionSource::RightStick;
    NativeRightStickProfileState rightStickState;
    NativeAimProfileTransform smoothingTransform;
    smoothingTransform.RightStickSmoothingCoefficient = 0.5F;
    const auto firstSmoothedFrame = MapNativeControlInput(
        smoothedRightStickConfig, rightStickAimHost, smoothingTransform,
        &rightStickState, true);
    const auto heldSmoothedFrame = MapNativeControlInput(
        smoothedRightStickConfig, rightStickAimHost, smoothingTransform,
        &rightStickState, false);
    const auto secondSmoothedFrame = MapNativeControlInput(
        smoothedRightStickConfig, rightStickAimHost, smoothingTransform,
        &rightStickState, true);
    Require(firstSmoothedFrame.CStick.X == 154 &&
                heldSmoothedFrame.CStick.X == 154 &&
                secondSmoothedFrame.CStick.X == 154 &&
                std::abs(std::hypot(firstSmoothedFrame.Hid.GyroscopeDegreesPerSecond[1],
                                    firstSmoothedFrame.Hid.GyroscopeDegreesPerSecond[2]) -
                         90.0F) < 0.001F,
            "C-stick aiming smoothing contaminated free-camera input");

    NativeControlHostInputState fastMouseHost;
    fastMouseHost.MouseDeltaX = 100;
    const auto fastMouseFrame = MapNativeControlInput(
        keyboardMouse, fastMouseHost);
    Require(fastMouseFrame.CStick.X == 400 &&
                fastMouseFrame.CStick.Kind ==
                    NativeFreeCameraInputKind::Relative,
            "relative free-camera mouse input was clamped as an analog stick");
    NativeFreeCameraInputAccumulator freeCameraInput;
    freeCameraInput.Observe(
        {12, -7, NativeFreeCameraInputKind::Relative});
    freeCameraInput.Observe(
        {0, 0, NativeFreeCameraInputKind::Relative});
    freeCameraInput.Observe(
        {5, 3, NativeFreeCameraInputKind::Relative});
    const auto retainedMouseInput = freeCameraInput.Consume();
    Require(retainedMouseInput.X == 17 && retainedMouseInput.Y == -4 &&
                retainedMouseInput.Kind ==
                    NativeFreeCameraInputKind::Relative &&
                freeCameraInput.Peek().X == 0 &&
                freeCameraInput.Peek().Y == 0 &&
                freeCameraInput.RelativeSamplesObserved() == 2U &&
                freeCameraInput.RelativeSamplesConsumed() == 1U,
            "relative free-camera input was lost before camera consumption");
    freeCameraInput.Observe(
        {80, -40, NativeFreeCameraInputKind::Absolute});
    const auto heldAnalogInput = freeCameraInput.Consume();
    Require(heldAnalogInput.X == 80 && heldAnalogInput.Y == -40 &&
                freeCameraInput.Peek().X == 80 &&
                freeCameraInput.Peek().Y == -40,
            "held analog free-camera input was consumed as a mouse delta");
    Require(ResolveNativeGameplayMouseOwnership(false, false, true, true) &&
                !ResolveNativeGameplayMouseOwnership(true, false, true,
                                                     true) &&
                !ResolveNativeGameplayMouseOwnership(false, true, true,
                                                     true),
            "gameplay mouse ownership did not respect frontend and host GUI");
    const auto unchangedPhysicalMotion = MapNativeControlInput(
        automaticControllerConfig, motionOnlyControllerHost,
        {.RightStickScale = 2.0F,
         .RightStickInvertX = true,
         .RightStickInvertY = true});
    Require(std::abs(unchangedPhysicalMotion.Hid
                         .GyroscopeDegreesPerSecond[0] -
                     10.0F) < 0.001F &&
                std::abs(unchangedPhysicalMotion.Hid
                             .GyroscopeDegreesPerSecond[2] -
                         30.0F) < 0.001F,
            "right-stick profile transform contaminated physical motion");

    std::string serializedControls;
    std::string controlsError;
    controllerConfig.PreferredControllerGuid = "test-pad";
    controllerConfig.PreferredControllerSerial = "aa01";
    Require(SerializeNativeControlConfigText(
                controllerConfig, &serializedControls, &controlsError),
            controlsError);
    NativeControlConfig parsedControls;
    Require(ParseNativeControlConfigText(
                R"({"schema":"sm3dl_native_controls_v1","profile":"controller","controller_guid":"legacy"})",
                &parsedControls, &controlsError) &&
                parsedControls.PreferredControllerGuid == "legacy" &&
                parsedControls.PreferredControllerSerial.empty(),
            "legacy GUID-only configuration did not load");
    Require(ParseNativeControlConfigText(
                serializedControls, &parsedControls, &controlsError) &&
                parsedControls.Profile ==
                    NativeControlProfile::Controller &&
                parsedControls.PreferredControllerGuid == "test-pad" &&
                parsedControls.PreferredControllerSerial == "aa01" &&
                parsedControls.GyroscopeBiasDegreesPerSecond ==
                    controllerConfig.GyroscopeBiasDegreesPerSecond,
            "native control JSON did not round-trip");
    for (const auto& config : {defaults, keyboardMouse}) {
        Require(SerializeNativeControlConfigText(config, &serializedControls, &controlsError) &&
                    ParseNativeControlConfigText(serializedControls, &parsedControls, &controlsError) &&
                    parsedControls == config,
                "control persistence changed combined defaults or an explicit keyboard-only preference");
    }

    Require(ParseNativeControlConfigText(
                R"({"schema":"sm3dl_native_controls_v1","profile":"controller","free_camera":{"source":"controller_motion","motion_sensitivity":4}})",
                &parsedControls, &controlsError) &&
                parsedControls.FreeCameraSource == NativeMotionSource::RightStick,
            "legacy motion camera profile was not migrated");
    parsedControls.FreeCameraSource = NativeMotionSource::ControllerAccelerometer;
    NativeControlConfigRuntime migratedCamera({}, parsedControls);
    Require(migratedCamera.Snapshot().Config.FreeCameraSource == NativeMotionSource::RightStick &&
                migratedCamera.Preview(parsedControls, &controlsError) &&
                migratedCamera.Snapshot().Config.FreeCameraSource == NativeMotionSource::RightStick &&
                SerializeNativeControlConfigText(parsedControls, &serializedControls, &controlsError) &&
                serializedControls.find("motion_sensitivity") == std::string::npos,
            "programmatic camera profile or serialization retained motion routing");

    RequireTouch(MapHostPointerToNativeA32Touch(160, 0, 1280, 720, true),
                 true, true, 0, 0,
                 "720p presentation origin did not map to native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(1119, 719, 1280, 720, true),
                 true, true, 319, 239,
                 "720p presentation extent did not map to native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(640, 360, 1280, 720, true),
                 true, true, 160, 120,
                 "720p presentation center did not map to native touch");
    // A generic title's lower screen is a picture-in-picture at the window's
    // bottom-right (PlaceUiPictureInPicture: 320x240 at 945.6, 465.6 in 720p);
    // a click there is the 3DS touch, anywhere else is no touch (SM3DL).
    RequireTouch(MapHostPointerToNativeA32Touch(
                     1106, 586, 1280, 720, true,
                     NativeA32TouchPresentation::LowerScreenPictureInPicture),
                 true, true, 160, 120,
                 "the picture-in-picture center did not map to native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(
                     946, 466, 1280, 720, true,
                     NativeA32TouchPresentation::LowerScreenPictureInPicture),
                 true, true, 0, 0,
                 "the picture-in-picture origin did not map to native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(
                     640, 360, 1280, 720, true,
                     NativeA32TouchPresentation::LowerScreenPictureInPicture),
                 false, false, 0, 0,
                 "a click on the top screen became a lower-screen touch");
    // Top-right corner PiP sits at (945.6, 14.4) with size 320x240 in 720p.
    RequireTouch(MapHostPointerToNativeA32Touch(
                     1106, 135, 1280, 720, true,
                     NativeA32TouchPresentation::LowerScreenPictureInPictureTopRight),
                 true, true, 160, 120,
                 "the top-right picture-in-picture center did not map to native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(
                     946, 15, 1280, 720, true,
                     NativeA32TouchPresentation::LowerScreenPictureInPictureTopRight),
                 true, true, 0, 0,
                 "the top-right picture-in-picture origin did not map to native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(
                     1106, 586, 1280, 720, true,
                     NativeA32TouchPresentation::LowerScreenPictureInPictureTopRight),
                 false, false, 0, 0,
                 "bottom-right click should not hit top-right picture-in-picture");
    RequireTouch(MapHostPointerToNativeA32Touch(159, 360, 1280, 720, true),
                 false, false, 0, 0,
                 "left pillarbox accepted a native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(1120, 360, 1280, 720, true),
                 false, false, 0, 0,
                 "right pillarbox accepted a native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(1920, 1080, 3840, 2160, true),
                 true, true, 160, 120,
                 "4K presentation center did not map to native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(799, 599, 800, 600, true),
                 true, true, 319, 239,
                 "4:3 presentation extent did not map to native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(33, 350, 1000, 700, true),
                 false, false, 0, 0,
                 "fractional left pillarbox accepted a native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(34, 350, 1000, 700, true),
                 true, true, 0, 120,
                 "fractional presentation origin did not map to native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(966, 699, 1000, 700, true),
                 true, true, 319, 239,
                 "fractional presentation extent did not map to native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(967, 350, 1000, 700, true),
                 false, false, 0, 0,
                 "fractional right pillarbox accepted a native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(960, 540, 1920, 1080, false),
                 true, false, 160, 120,
                 "released pointer did not preserve its mapped position");
    RequireTouch(MapHostPointerToNativeA32Touch(0, 0, 0, 1080, true), false,
                 false, 0, 0,
                 "invalid host extent accepted a native touch");
    const auto topScreenPresentation =
        NativeA32TouchPresentation::TopScreen400x240;
    RequireTouch(MapHostPointerToNativeA32Touch(
                     400, 663, 1280, 720, true, topScreenPresentation),
                 true, true, 96, 221,
                 "widescreen TopScreen Gear target did not map to native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(
                     640, 663, 1280, 720, true, topScreenPresentation),
                 true, true, 160, 221,
                 "widescreen TopScreen Map target did not map to native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(
                     880, 663, 1280, 720, true, topScreenPresentation),
                 true, true, 224, 221,
                 "widescreen TopScreen Items target did not map to native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(
                     308, 643, 1024, 768, true, topScreenPresentation),
                 true, true, 96, 221,
                 "4:3 TopScreen Gear target did not map to native touch");
    RequireTouch(MapHostPointerToNativeA32Touch(
                     512, 76, 1024, 768, true, topScreenPresentation),
                 false, false, 0, 0,
                 "TopScreen letterbox accepted a native touch");
    RequireTouch(MapTopScreenPageShortcutToNativeTouch(
                     NativeA32TopScreenPage::Gear),
                 true, true, 96, 221,
                 "Gear shortcut did not preserve the native touch target");
    RequireTouch(MapTopScreenPageShortcutToNativeTouch(
                     NativeA32TopScreenPage::Map),
                 true, true, 160, 221,
                 "Map shortcut did not preserve the native touch target");
    RequireTouch(MapTopScreenPageShortcutToNativeTouch(
                     NativeA32TopScreenPage::Items),
                 true, true, 224, 221,
                 "Items shortcut did not preserve the native touch target");
    RequireTouch(MapTopScreenPageShortcutToNativeTouch(
                     NativeA32TopScreenPage::None),
                 false, false, 0, 0,
                 "inactive page shortcut synthesized a touch");
    Require(IsTopScreenStartRoutingMode(0U) &&
                !IsTopScreenStartRoutingMode(1U) &&
                !IsTopScreenStartRoutingMode(2U),
            "TopScreen START routing must leave the title demo's START alone");
    Require(IsTopScreenGameplayInputMode(0U) &&
                IsTopScreenGameplayInputMode(1U) &&
                !IsTopScreenGameplayInputMode(2U) &&
                !IsTopScreenGameplayInputMode(UINT32_MAX),
            "TopScreen gameplay input mode gate drifted");

    NativeA32PolledButtonLatch heldStart;
    ObserveNativeA32PolledButton(true, heldStart);
    Require(ResolveNativeA32PolledButton(true, heldStart) &&
                !heldStart.PendingPressed &&
                heldStart.ObservedPresses == 1U &&
                heldStart.RecoveredShortPresses == 0U,
            "held host START did not reach its first guest refresh");
    Require(ResolveNativeA32PolledButton(true, heldStart),
            "held host START became a one-refresh pulse");
    ObserveNativeA32PolledButton(false, heldStart);
    Require(!ResolveNativeA32PolledButton(false, heldStart),
            "released host START remained asserted");

    NativeA32PolledButtonLatch shortStart;
    ObserveNativeA32PolledButton(true, shortStart);
    ObserveNativeA32PolledButton(false, shortStart);
    Require(ResolveNativeA32PolledButton(false, shortStart) &&
                !shortStart.PendingPressed &&
                shortStart.ObservedPresses == 1U &&
                shortStart.RecoveredShortPresses == 1U,
            "START tap between guest refreshes was lost");
    Require(!ResolveNativeA32PolledButton(false, shortStart),
            "recovered short START tap was delivered more than once");

    NativeA32InputFrame defaultStart;
    TopScreenStartRoutingState startRouting;
    defaultStart.Hid.Buttons =
        NativeA32HidButtonMask(NativeA32HidButton::Start);
    ApplyTopScreenStartRouting(defaultStart, false, false, false, true,
                               startRouting);
    Require(defaultStart.Hid.Buttons ==
                NativeA32HidButtonMask(NativeA32HidButton::Start) &&
                !defaultStart.Hid.TouchPressed &&
                !startRouting.OpenGestureHeld &&
                !startRouting.CloseGestureHeld,
            "default profile did not preserve native START");
    startRouting = {};

    Require(ResolveNativeA32TouchInputEnabled(false, true, false, false),
            "default profile ignored native touch ownership");
    Require(!ResolveNativeA32TouchInputEnabled(true, true, false, false),
            "TopScreen gameplay inherited broad native touch ownership");
    Require(ResolveNativeA32TouchInputEnabled(true, true, true, false) &&
                ResolveNativeA32TouchInputEnabled(true, true, false, true),
            "TopScreen did not retain frontend or pause-page touch ownership");

    // TopScreen 2.1.1 reopens the last page that owned the pause UI
    // (005E21C8): Items first, then Gear, then Map; other states keep it.
    {
        TopScreenStartRoutingState pageMemory;
        const auto opened = [&](bool items, bool gear, bool map) {
            ObserveTopScreenStartRoutingPage(items, gear, map, pageMemory);
            NativeA32InputFrame start;
            start.Hid.Buttons = NativeA32HidButtonMask(NativeA32HidButton::Start);
            ReleaseTopScreenStartRoutingLatch(false, pageMemory);
            ApplyTopScreenStartRouting(start, true, true, false, true, pageMemory);
            Require(pageMemory.OpenRequested && !start.Hid.TouchPressed,
                    "START did not capture a request without synthetic touch");
            return pageMemory.LastPage;
        };
        Require(opened(false, false, false) == NativeA32TopScreenPage::Items &&
                    opened(false, true, false) == NativeA32TopScreenPage::Gear &&
                    opened(false, false, false) == NativeA32TopScreenPage::Gear &&
                    opened(false, false, true) == NativeA32TopScreenPage::Map &&
                    opened(true, true, true) == NativeA32TopScreenPage::Items,
                "TopScreen START did not reopen the last native pause page");
    }

    NativeA32InputFrame gameplayStart;
    gameplayStart.Hid.Buttons =
        NativeA32HidButtonMask(NativeA32HidButton::A) |
        NativeA32HidButtonMask(NativeA32HidButton::Start);
    ApplyTopScreenStartRouting(gameplayStart, true, true, false, false,
                               startRouting);
    Require(gameplayStart.Hid.Buttons ==
                (NativeA32HidButtonMask(NativeA32HidButton::A) |
                 NativeA32HidButtonMask(NativeA32HidButton::Start)) &&
                !gameplayStart.Hid.TouchPressed &&
                !startRouting.OpenGestureHeld &&
                !startRouting.CloseGestureHeld,
            "presentation-only frame consumed TopScreen gameplay START");

    ApplyTopScreenStartRouting(gameplayStart, true, true, false, true,
                               startRouting);
    Require(gameplayStart.Hid.Buttons ==
                NativeA32HidButtonMask(NativeA32HidButton::A) &&
                !gameplayStart.Hid.TouchPressed &&
                startRouting.OpenRequested &&
                startRouting.OpenGestureHeld &&
                !startRouting.CloseGestureHeld,
            "TopScreen gameplay START did not request the last page");

    NativeA32InputFrame continuedOpeningStart;
    continuedOpeningStart.Hid.Buttons =
        NativeA32HidButtonMask(NativeA32HidButton::Start);
    ApplyTopScreenStartRouting(continuedOpeningStart, true, true, false, true,
                               startRouting);
    Require(continuedOpeningStart.Hid.Buttons == 0U &&
                !continuedOpeningStart.Hid.TouchPressed &&
                !startRouting.OpenRequested &&
                startRouting.OpenGestureHeld &&
                !startRouting.CloseGestureHeld,
            "held opening START repeated its request or synthesized touch");

    NativeA32InputFrame heldOpeningStart;
    heldOpeningStart.Hid.Buttons =
        NativeA32HidButtonMask(NativeA32HidButton::Start);
    ApplyTopScreenStartRouting(heldOpeningStart, true, false, false, true,
                               startRouting);
    Require(heldOpeningStart.Hid.Buttons == 0U &&
                !heldOpeningStart.Hid.TouchPressed &&
                startRouting.OpenGestureHeld,
            "transient ownership gap duplicated TopScreen opening START");

    NativeA32InputFrame stillHeldOpeningStart;
    stillHeldOpeningStart.Hid.Buttons =
        NativeA32HidButtonMask(NativeA32HidButton::Start);
    ApplyTopScreenStartRouting(stillHeldOpeningStart, true, false, true, true,
                               startRouting);
    Require(stillHeldOpeningStart.Hid.Buttons == 0U &&
                !stillHeldOpeningStart.Hid.TouchPressed &&
                startRouting.OpenGestureHeld,
            "held TopScreen opening START reached the new pause owner");

    NativeA32InputFrame releasedOpeningStart;
    ApplyTopScreenStartRouting(releasedOpeningStart, true, false, true, false,
                               startRouting);
    Require(startRouting.OpenGestureHeld,
            "presentation-only release cleared TopScreen START latch");
    ApplyTopScreenStartRouting(releasedOpeningStart, true, false, true, true,
                               startRouting);
    Require(!startRouting.OpenGestureHeld,
            "TopScreen opening START latch survived release");

    NativeA32InputFrame pauseStart;
    pauseStart.Hid.Buttons =
        NativeA32HidButtonMask(NativeA32HidButton::Start);
    ApplyTopScreenStartRouting(pauseStart, true, false, true, true,
                               startRouting);
    Require(pauseStart.Hid.Buttons ==
                NativeA32HidButtonMask(NativeA32HidButton::Start) &&
                !pauseStart.Hid.TouchPressed,
            "TopScreen pause START did not remain native");

    MarkTopScreenStartCloseGestureConsumed(startRouting);
    NativeA32InputFrame heldClosingStart;
    heldClosingStart.Hid.Buttons =
        NativeA32HidButtonMask(NativeA32HidButton::Start);
    ApplyTopScreenStartRouting(heldClosingStart, true, true, false, true,
                               startRouting);
    Require(heldClosingStart.Hid.Buttons == 0U &&
                !heldClosingStart.Hid.TouchPressed &&
                !startRouting.OpenGestureHeld &&
                startRouting.CloseGestureHeld,
            "held closing START reopened the TopScreen pause page");
    NativeA32InputFrame releasedClosingStart;
    ApplyTopScreenStartRouting(releasedClosingStart, true, true, false, true,
                               startRouting);
    Require(!startRouting.OpenGestureHeld &&
                !startRouting.CloseGestureHeld,
            "closing START latch survived the physical release");

    MarkTopScreenStartOpenGestureConsumed(startRouting);
    ReleaseTopScreenStartRoutingLatch(true, startRouting);
    Require(startRouting.OpenGestureHeld &&
                !startRouting.CloseGestureHeld,
            "poll-rate latch release fired while START was still held");
    ReleaseTopScreenStartRoutingLatch(false, startRouting);
    Require(!startRouting.OpenGestureHeld &&
                !startRouting.CloseGestureHeld,
            "poll-rate latch release ignored the physical release");
    NativeA32InputFrame repressedStart;
    repressedStart.Hid.Buttons =
        NativeA32HidButtonMask(NativeA32HidButton::Start);
    ApplyTopScreenStartRouting(repressedStart, true, true, false, true,
                               startRouting);
    Require(!repressedStart.Hid.TouchPressed && startRouting.OpenRequested &&
                startRouting.OpenGestureHeld &&
                !startRouting.CloseGestureHeld,
            "START re-press after a poll-rate release was swallowed");

    ReleaseTopScreenStartRoutingLatch(false, startRouting);

    // A held START that began outside gameplay does not become a fresh edge.
    {
        TopScreenStartRoutingState route;
        NativeA32InputFrame sample;
        sample.Hid.Buttons = NativeA32HidButtonMask(NativeA32HidButton::Start);
        ApplyTopScreenStartRouting(sample, true, false, false, true, route);
        Require(!route.OpenRequested, "ineligible START requested a page");
        ApplyTopScreenStartRouting(sample, true, true, false, true, route);
        Require(!route.OpenRequested, "held START became an edge on entering gameplay");
        ReleaseTopScreenStartRoutingLatch(false, route);
        sample.Hid.TouchPressed = true;
        sample.Hid.TouchX = 31U;
        sample.Hid.TouchY = 47U;
        ApplyTopScreenStartRouting(sample, true, true, false, true, route);
        Require(route.OpenRequested && sample.Hid.TouchPressed &&
                    sample.Hid.TouchX == 31U && sample.Hid.TouchY == 47U,
                "START changed an independent native touch sample");
        sample.Hid.Buttons = 0U;
        ApplyTopScreenStartRouting(sample, true, true, false, true, route);
        Require(!route.OpenRequested && !route.OpenGestureHeld,
                "short START request or gesture survived its consuming sample");
    }

    // One-screen title: the withheld version choice receives nothing until a
    // START, A or touch press reveals it; that press never reaches the guest.
    {
        const uint32_t start = NativeA32HidButtonMask(NativeA32HidButton::Start);
        const uint32_t a = NativeA32HidButtonMask(NativeA32HidButton::A);
        const uint32_t right = NativeA32HidButtonMask(NativeA32HidButton::DpadRight);
        TopScreenVersionChoiceRevealState reveal;
        NativeA32InputFrame idle;
        idle.Hid.Buttons = right;
        idle.Hid.CirclePadX = 120;
        Require(!ApplyTopScreenVersionChoiceReveal(idle, true, false, reveal) &&
                    idle.Hid.Buttons == 0U && idle.Hid.CirclePadX == 0 &&
                    !reveal.GestureHeld,
                "withheld version choice received navigation");
        NativeA32InputFrame press;
        press.Hid.Buttons = start;
        Require(ApplyTopScreenVersionChoiceReveal(press, true, false, reveal) &&
                    press.Hid.Buttons == 0U && reveal.GestureHeld,
                "START did not reveal the version choice");
        NativeA32InputFrame held;
        held.Hid.Buttons = start | right;
        Require(!ApplyTopScreenVersionChoiceReveal(held, false, false, reveal) &&
                    held.Hid.Buttons == 0U,
                "the revealing START reached the revealed choice");
        NativeA32InputFrame released;
        released.Hid.Buttons = right;
        Require(!ApplyTopScreenVersionChoiceReveal(released, false, false, reveal) &&
                    released.Hid.Buttons == right && !reveal.GestureHeld,
                "input after the revealing release was withheld");
        NativeA32InputFrame confirm;
        confirm.Hid.Buttons = a;
        Require(!ApplyTopScreenVersionChoiceReveal(confirm, false, false, reveal) &&
                    confirm.Hid.Buttons == a,
                "A did not reach the revealed choice");
        TopScreenVersionChoiceRevealState touchReveal;
        NativeA32InputFrame touch;
        touch.Hid.TouchPressed = true;
        touch.Hid.TouchX = 100U;
        Require(ApplyTopScreenVersionChoiceReveal(touch, true, false, touchReveal) &&
                    !touch.Hid.TouchPressed,
                "a touch did not reveal the version choice");
        TopScreenVersionChoiceRevealState aReveal;
        NativeA32InputFrame aPress;
        aPress.Hid.Buttons = a;
        Require(ApplyTopScreenVersionChoiceReveal(aPress, true, false, aReveal) &&
                    aPress.Hid.Buttons == 0U,
                "A did not reveal the version choice");
        // START on the title prompt reaches the game (which brings the panels
        // in) and is the reveal; holding it must not confirm a panel.
        TopScreenVersionChoiceRevealState promptReveal;
        NativeA32InputFrame promptStart;
        promptStart.Hid.Buttons = start;
        Require(ApplyTopScreenVersionChoiceReveal(promptStart, false, true, promptReveal) &&
                    promptStart.Hid.Buttons == start && promptReveal.GestureHeld,
                "START on the title prompt was not passed and counted as the reveal");
        NativeA32InputFrame promptHeld;
        promptHeld.Hid.Buttons = start;
        Require(!ApplyTopScreenVersionChoiceReveal(promptHeld, false, false, promptReveal) &&
                    promptHeld.Hid.Buttons == 0U,
                "the held prompt START reached the panels");
        NativeA32InputFrame promptIdle;
        promptIdle.Hid.Buttons = right;
        Require(!ApplyTopScreenVersionChoiceReveal(promptIdle, false, true, aReveal) &&
                    promptIdle.Hid.Buttons == right,
                "the title prompt withheld unrelated input");
    }

    const auto path = std::filesystem::temp_directory_path() /
                      "sm3dl_native_a32_input_timeline.json";
    const auto controlsPath = std::filesystem::temp_directory_path() /
                              "sm3dl_native_controls_test.json";
    std::filesystem::remove(controlsPath);
    {
        NativeControlConfigRuntime runtime(controlsPath, keyboardMouse);
        auto preview = keyboardMouse;
        preview.MouseFreeCameraUnitsPerPixel = 7.0F;
        const auto initialRevision = runtime.Snapshot().Revision;
        Require(runtime.Preview(preview, &controlsError) &&
                    runtime.Snapshot().Revision == initialRevision + 1U &&
                    runtime.Snapshot().Config == preview &&
                    !std::filesystem::exists(controlsPath),
                "control live preview was not isolated from persistence");
        NativeControlDeviceDescriptor calibratedDevice{1, "gyro-pad", "Motion pad", true, true, "unit1", true};
        runtime.ObserveDevices({calibratedDevice});
        runtime.BeginMotionCalibration();
        NativeControlMotionObservation observation;
        observation.GyroscopeDegreesPerSecond = {1.0F, -2.0F, 3.0F};
        observation.GyroscopeValid = true;
        observation.Accelerometer = {0.1F, -0.95F, 0.2F};
        observation.AccelerometerValid = true;
        for (uint32_t sample = 0; sample < 60U; ++sample) {
            runtime.ObserveMotion(observation);
        }
        const auto calibrated = runtime.Snapshot().Config;
        Require(!runtime.CalibrationStatus().Active &&
                    runtime.CalibrationStatus()
                        .LastCalibrationSucceeded &&
                    calibrated.GyroscopeBiasDegreesPerSecond ==
                        observation.GyroscopeDegreesPerSecond &&
                    calibrated.AccelerometerNeutral ==
                        observation.Accelerometer &&
                    std::filesystem::is_regular_file(controlsPath),
                "motion calibration did not average and persist samples");
        Require(calibrated.CalibrationControllerGuid == "gyro-pad" &&
                calibrated.CalibrationControllerSerial == "unit1" &&
                ControlsForDevice(calibrated, &calibratedDevice).GyroscopeBiasDegreesPerSecond ==
                    observation.GyroscopeDegreesPerSecond,
                "calibration was not associated with selected device");
        calibratedDevice.Serial = "unit2";
        Require(ControlsForDevice(calibrated, &calibratedDevice).GyroscopeBiasDegreesPerSecond ==
                    std::array<float, 3>{}, "calibration leaked to another physical controller");
        NativeControlConfig reloaded;
        Require(LoadNativeControlConfig(controlsPath, &reloaded, &controlsError) && reloaded == calibrated,
                "device-scoped calibration round trip");
        runtime.BeginMotionCalibration();
        runtime.ObserveDevices({});
        Require(!runtime.CalibrationStatus().Active && !runtime.CalibrationStatus().Error.empty(),
                "disconnect did not cancel calibration");
        runtime.ObserveDevices({calibratedDevice});
        observation.GyroscopeValid = false;
        runtime.BeginMotionCalibration();
        for (uint32_t sample = 0; sample < 60U; ++sample) runtime.ObserveMotion(observation);
        Require(runtime.Snapshot().Config.GyroscopeBiasDegreesPerSecond == std::array<float, 3>{},
                "partial calibration reused the previous controller's unavailable sensor bias");
        runtime.BeginMotionCalibration();
        Require(runtime.ResetMotionCalibration(&controlsError) && !runtime.CalibrationStatus().Active &&
                runtime.Snapshot().Config.CalibrationControllerGuid.empty(),
                "reset left pending calibration able to overwrite neutral values");
        auto invalidTouch = calibrated;
        invalidTouch.ControllerTouchpadIndex = -1;
        Require(!ValidateNativeControlConfig(invalidTouch, &controlsError), "invalid touchpad index accepted");
    }
    WriteText(path, R"json({
  "schema": "sm3dl.native_game.input_timeline.v1",
  "segments": [
    {
      "start_frame": 3,
      "end_frame_exclusive": 6,
      "buttons": ["a", "start"],
      "topscreen_zr": true,
      "circle_x": 1.0,
      "circle_y": -0.5,
      "right_x": 0.25,
      "right_y": -0.75,
      "touch": {"pressed": true, "x": 319, "y": 239}
    },
    {
      "start_frame": 8,
      "end_frame_exclusive": 9,
      "buttons": ["b"]
    }
  ]
})json");

    const auto timeline = NativeA32InputTimeline::LoadFile(path);
    Require(timeline.Enabled() && timeline.SegmentCount() == 2U,
            "valid native input timeline was not loaded");
    Require(timeline.FrameOrigin() ==
                NativeA32InputTimelineFrameOrigin::Guest,
            "legacy timeline did not retain guest-frame origin");
    const auto gap = timeline.Sample(2, 1002);
    Require(gap.Scripted && gap.ScriptSegmentIndex == -1 &&
                gap.Hid.Buttons == 0U,
            "scripted timeline gap did not resolve to neutral input");
    const auto active = timeline.Sample(3, 1003);
    Require(active.ScriptSegmentIndex == 0 &&
                active.Hid.Buttons ==
                    (NativeA32HidButtonMask(NativeA32HidButton::A) |
                     NativeA32HidButtonMask(NativeA32HidButton::Start) |
                     ThreeDsRecomp::Input::ButtonMask(
                         ThreeDsRecomp::Input::Button::Zr)) &&
                active.Hid.CirclePadX == 154 &&
                active.Hid.CirclePadY == -77 &&
                ThreeDsRecomp::Input::IsButtonHeld(
                    active, ThreeDsRecomp::Input::Button::Zr) &&
                !ThreeDsRecomp::Input::IsButtonHeld(
                    active, ThreeDsRecomp::Input::Button::Zl) &&
                active.CStick.X == 39 &&
                active.CStick.Y == -116 &&
                active.Hid.TouchPressed && active.Hid.TouchX == 319U &&
                active.Hid.TouchY == 239U,
            "native input segment payload was decoded incorrectly");

    NativeA32InputDiagnostics diagnostics;
    diagnostics.Observe(gap);
    diagnostics.Observe(active);
    Require(diagnostics.SampledFrameCount == 2U &&
                diagnostics.ScriptedFrameCount == 2U &&
                diagnostics.ActiveSegmentFrameCount == 1U &&
                diagnostics.ButtonFrameCount == 1U &&
                diagnostics.CirclePadFrameCount == 1U &&
                diagnostics.TouchFrameCount == 1U,
            "native input diagnostics did not preserve sampled states");

    WriteText(path, R"json({
  "schema": "sm3dl.native_game.input_timeline.v1",
  "frame_origin": "run",
  "segments": [{"start_frame": 3, "end_frame_exclusive": 4,
                "buttons": ["a"]}]
})json");
    const auto runTimeline = NativeA32InputTimeline::LoadFile(path);
    Require(runTimeline.FrameOrigin() ==
                NativeA32InputTimelineFrameOrigin::Run &&
                runTimeline.Sample(3, 2).ScriptSegmentIndex == -1 &&
                runTimeline.Sample(1003, 3).ScriptSegmentIndex == 0,
            "run-relative input timeline used the guest frame");

    WriteText(path, R"json({
      "schema": "sm3dl.native_game.input_timeline.v1",
      "segments": [{"start_frame": 0, "end_frame_exclusive": 2,
        "buttons": ["zr", "zl"], "gyroscope_dps": [10, -20, 30],
        "accelerometer_g": [0.5, -1, 0.25]}]
    })json");
    const auto sensorTimeline = NativeA32InputTimeline::LoadFile(path);
    const auto sensorFrame = sensorTimeline.Sample(0, 0);
    Require(ThreeDsRecomp::Input::IsButtonHeld(sensorFrame, ThreeDsRecomp::Input::Button::Zr) &&
            ThreeDsRecomp::Input::IsButtonHeld(sensorFrame, ThreeDsRecomp::Input::Button::Zl),
            "absent legacy TopScreen aliases cleared explicit native shoulder buttons");
    Require(sensorFrame.Hid.GyroscopeValid && sensorFrame.Hid.AccelerometerValid &&
            sensorFrame.Hid.GyroscopeDegreesPerSecond == std::array<float, 3>{10, -20, 30} &&
            sensorFrame.Hid.Accelerometer == std::array<float, 3>{0.5F, -1, 0.25F} &&
            !sensorTimeline.Sample(2, 2).Hid.GyroscopeValid,
            "timeline sensor units or sample lifetime changed");
    WriteText(path, R"json({
      "schema": "sm3dl.native_game.input_timeline.v1",
      "segments": [{"start_frame": 0, "end_frame_exclusive": 2, "gyroscope_dps": [1, 2]}]
    })json");
    bool rejectedMotion = false;
    try { static_cast<void>(NativeA32InputTimeline::LoadFile(path)); }
    catch (const std::runtime_error&) { rejectedMotion = true; }
    Require(rejectedMotion, "malformed timeline motion vector was accepted");

    WriteText(path, R"json({
  "schema": "sm3dl.native_game.input_timeline.v1",
  "frame_origin": "invalid",
  "segments": [{"start_frame": 0, "end_frame_exclusive": 1}]
})json");
    bool rejectedUnknownOrigin = false;
    try {
        static_cast<void>(NativeA32InputTimeline::LoadFile(path));
    } catch (const std::runtime_error&) {
        rejectedUnknownOrigin = true;
    }
    Require(rejectedUnknownOrigin,
            "unknown native input timeline frame origin was accepted");

    WriteText(path, R"json({
  "schema": "sm3dl.native_game.input_timeline.v1",
  "segments": [{"start_frame": 0, "end_frame_exclusive": 1,
                "buttons": ["unknown"]}]
})json");
    bool rejectedUnknownButton = false;
    try {
        static_cast<void>(NativeA32InputTimeline::LoadFile(path));
    } catch (const std::runtime_error&) {
        rejectedUnknownButton = true;
    }
    Require(rejectedUnknownButton, "unknown native HID button was accepted");

    TestSingleScreenInput();
    TestForegroundSpinSlices();
    {
        // Centered-overlay tab controller: open, toggle-close with CloseTouch,
        // B-button dismiss, Minus dismiss, and direct ZL <-> ZR tab switch.
        const CtrTitleProfile::OverlayTabShortcut zlTab{80U, 224U, "Tab1", 160U, 224U, true};
        const CtrTitleProfile::OverlayTabShortcut zrTab{240U, 224U, "Tab2", 160U, 224U, true};
        CtrCenteredOverlayTabController ctrl{};
        bool visible = false;
        bool cursor = false;
        bool manual = false;

        // ZL opens Tab 1 and queues open tap (80, 224).
        ctrl.ApplyRisingEdges(false, true, false, false, zlTab, zrTab, visible, cursor, manual);
        Require(visible && ctrl.ActiveTab == 1U && ctrl.ClosesOnB(zlTab, zrTab),
                "ZL opens centered overlay on tab 1");
        bool pressed = false;
        uint16_t tx = 0U, ty = 0U;
        ctrl.ApplySyntheticTouch(true, pressed, tx, ty);
        Require(pressed && tx == 80U && ty == 224U, "ZL emits open tap");
        for (int i = 0; i < 4; ++i) {
            pressed = false;
            ctrl.ApplySyntheticTouch(true, pressed, tx, ty);
        }
        Require(!pressed, "ZL open tap completes after hold refreshes");

        // Pressing ZL again hides overlay AND queues close tap (160, 224).
        ctrl.ApplyRisingEdges(false, true, false, false, zlTab, zrTab, visible, cursor, manual);
        Require(!visible && ctrl.ActiveTab == 0U, "ZL toggle closes overlay");
        pressed = false;
        ctrl.ApplySyntheticTouch(true, pressed, tx, ty);
        Require(pressed && tx == 160U && ty == 224U, "ZL toggle emits close tap");

        // Open Tab 1 again, then switch directly to Tab 2 via ZR: closes then opens.
        ctrl.Reset();
        ctrl.ApplyRisingEdges(false, true, false, false, zlTab, zrTab, visible, cursor, manual);
        ctrl.ApplyRisingEdges(false, false, true, false, zlTab, zrTab, visible, cursor, manual);
        Require(visible && ctrl.ActiveTab == 2U, "ZR from Tab 1 switches to Tab 2");
        pressed = false;
        ctrl.ApplySyntheticTouch(true, pressed, tx, ty);
        Require(pressed && tx == 160U && ty == 224U, "Tab switch first emits close tap");
        for (int i = 0; i < CtrCenteredOverlayTabController::kTapHoldRefreshes - 1; ++i) {
            pressed = false;
            ctrl.ApplySyntheticTouch(true, pressed, tx, ty);
            Require(pressed && tx == 160U && ty == 224U, "Close tap holds full duration");
        }
        for (int i = 0; i < CtrCenteredOverlayTabController::kTabSwitchWaitRefreshes; ++i) {
            const uint8_t expectedTab =
                (i < CtrCenteredOverlayTabController::kTabCloseHoldRefreshes) ? 1U : 0U;
            Require(ctrl.DisplayActiveTab() == expectedTab && ctrl.TabTransitionInProgress(),
                    "DisplayActiveTab holds departing tab briefly while closing, then switches to base tab");
            pressed = false;
            ctrl.ApplySyntheticTouch(true, pressed, tx, ty);
            Require(!pressed, "Gap wait between close tap and open tap emits no touch");
        }
        pressed = false;
        ctrl.ApplySyntheticTouch(true, pressed, tx, ty);
        Require(pressed && tx == 240U && ty == 224U, "Chained open tap fires after gap");
        for (int i = 0; i < CtrCenteredOverlayTabController::kTapHoldRefreshes - 1; ++i) {
            Require(ctrl.DisplayActiveTab() == 0U && ctrl.TabTransitionInProgress(),
                    "DisplayActiveTab stays on base tab while chained open tap holds");
            pressed = false;
            ctrl.ApplySyntheticTouch(true, pressed, tx, ty);
            Require(pressed && tx == 240U && ty == 224U, "Chained open tap holds full duration");
        }
        for (int i = 0; i < CtrCenteredOverlayTabController::kOpenVisualDelayRefreshes; ++i) {
            Require(ctrl.DisplayActiveTab() == 0U && ctrl.TabTransitionInProgress(),
                    "DisplayActiveTab stays on base tab during brief post-tap visual slide-in");
            pressed = false;
            ctrl.ApplySyntheticTouch(true, pressed, tx, ty);
            Require(!pressed, "No touch during post-tap visual slide-in delay");
        }
        Require(ctrl.DisplayActiveTab() == 2U && !ctrl.TabTransitionInProgress(),
                "DisplayActiveTab flips to target tab once chained slide-in completes");

        // Pressing B while Tab 2 is active dismisses overlay without synthetic tap
        // and arms CloseCooldownRefreshes so an immediate reopen waits for close animation.
        ctrl.PendingTapRefreshes = 0U;
        ctrl.ApplyRisingEdges(false, false, false, true, zlTab, zrTab, visible, cursor, manual);
        Require(!visible && ctrl.ActiveTab == 0U && ctrl.PendingTapRefreshes == 0U &&
                    ctrl.CloseCooldownRefreshes == CtrCenteredOverlayTabController::kCloseCooldownRefreshes,
                "B dismisses overlay when CloseOverlayOnB is enabled and arms close cooldown");
        ctrl.CloseCooldownRefreshes = 0U;

        // Pressing Minus opens base screen (ActiveTab == 0); B must NOT close base screen.
        ctrl.ApplyRisingEdges(true, false, false, false, zlTab, zrTab, visible, cursor, manual);
        Require(visible && ctrl.ActiveTab == 0U && !ctrl.ClosesOnB(zlTab, zrTab),
                "Minus opens base lower screen");
        ctrl.ApplyRisingEdges(false, false, false, true, zlTab, zrTab, visible, cursor, manual);
        Require(visible, "B does not dismiss base lower screen");

        // Pressing Minus while Tab 2 is active closes overlay and emits close tap.
        ctrl.ApplyRisingEdges(false, false, true, false, zlTab, zrTab, visible, cursor, manual);
        ctrl.PendingTapRefreshes = 0U;
        ctrl.ApplyRisingEdges(true, false, false, false, zlTab, zrTab, visible, cursor, manual);
        Require(!visible && ctrl.ActiveTab == 0U, "Minus closes active tab overlay");
        pressed = false;
        ctrl.ApplySyntheticTouch(true, pressed, tx, ty);
        Require(pressed && tx == 160U && ty == 224U, "Minus from active tab emits close tap");

        // Corner-minimap mode (keepBaseVisible = true): ZL/ZR pop up centered tab
        // and closing via B, same-tab toggle, or Minus restores corner minimap visibility.
        ctrl.Reset();
        visible = true;
        ctrl.ApplyRisingEdges(false, true, false, false, zlTab, zrTab, visible, cursor, manual, true);
        Require(visible && ctrl.ActiveTab == 1U, "Corner mode: ZL pops tab 1");
        ctrl.ApplyRisingEdges(false, false, true, false, zlTab, zrTab, visible, cursor, manual, true);
        Require(visible && ctrl.ActiveTab == 2U, "Corner mode: ZR switches to tab 2");
        ctrl.PendingTapRefreshes = 0U;
        ctrl.ApplyRisingEdges(false, false, false, true, zlTab, zrTab, visible, cursor, manual, true);
        Require(visible && ctrl.ActiveTab == 0U, "Corner mode: B closes tab and keeps corner minimap visible");

        ctrl.ApplyRisingEdges(false, true, false, false, zlTab, zrTab, visible, cursor, manual, true);
        ctrl.PendingTapRefreshes = 0U;
        ctrl.ApplyRisingEdges(true, false, false, false, zlTab, zrTab, visible, cursor, manual, true);
        Require(visible && ctrl.ActiveTab == 0U, "Corner mode: Minus closes active tab back to corner minimap");
        pressed = false;
        ctrl.ApplySyntheticTouch(true, pressed, tx, ty);
        Require(pressed && tx == 160U && ty == 224U, "Corner mode: Minus emits close tap");

        // If the corner minimap was hidden with Minus, closing a tab returns to hidden.
        ctrl.Reset();
        visible = true;
        ctrl.ApplyRisingEdges(true, false, false, false, zlTab, zrTab, visible, cursor, manual, true);
        Require(!visible && ctrl.ActiveTab == 0U, "Corner mode: Minus hides corner minimap");
        ctrl.ApplyRisingEdges(false, true, false, false, zlTab, zrTab, visible, cursor, manual, true);
        Require(visible && ctrl.ActiveTab == 1U, "Corner mode: ZL opens tab while minimap hidden");
        ctrl.PendingTapRefreshes = 0U;
        ctrl.ApplyRisingEdges(false, false, false, true, zlTab, zrTab, visible, cursor, manual, true);
        Require(!visible && ctrl.ActiveTab == 0U, "Corner mode: B restores hidden state when minimap was off");

        // Pre-gameplay boot/file-select phase keeps centered overlay active even in corner mode,
        // then hands off to persistent corner PiP once gameplay begins.
        CtrTitleProfile dual;
        dual.BottomScreenPictureInPicture = true;
        dual.BottomScreenCenteredOverlay = true;
        dual.BottomScreenAutoHideAfterBoot = true;
        Require(CtrBootOverlayPhaseActive(dual, false) &&
                CtrUseCenteredOverlayLayout(dual, 0, false) &&
                CtrUseCenteredOverlayLayout(dual, 1, false),
                "Boot phase must use centered overlay in both overlay and corner styles");
        Require(!CtrBootOverlayPhaseActive(dual, true) &&
                CtrUseCenteredOverlayLayout(dual, 0, true) &&
                !CtrUseCenteredOverlayLayout(dual, 1, true),
                "Gameplay phase must use centered overlay for style 0 and corner PiP for style 1");

        // Decoupled HUD overlay vs Map display: HasLowerHudRegions does NOT
        // force corner mode back into centred overlay; style 0 = Modal only,
        // style 1 = Corner minimap during gameplay, while Minus/ZL/ZR/+ still
        // expand the centred modal and B restores corner minimap visibility.
        dual.AddLowerHudRegion({250.0F, 0.0F, 320.0F, 32.0F, 72.0F, 36.0F, 0.0F, 0.0F,
                                320.0F, 2.0F, 394.0F, 6.0F, 1.0F, 1.0F, false});
        Require(dual.HasLowerHudRegions() &&
                CtrUseCenteredOverlayLayout(dual, 0, true) &&
                !CtrUseCenteredOverlayLayout(dual, 1, true),
                "HasLowerHudRegions must keep style 0 modal and style 1 corner minimap");

        // CornerMinimapSpec::HasCrop and UpperHudRegion::Valid validation:
        CtrTitleProfile::CornerMinimapSpec mm{};
        Require(!mm.HasCrop(), "zero CornerMinimapSpec has no crop");
        mm = {100U, 60U, 200U, 140U, 0.25F, true, true};
        Require(mm.HasCrop(), "valid 320x240 CornerMinimapSpec reports HasCrop");
        mm.CropRight = 321U;
        Require(!mm.HasCrop(), "out-of-range CornerMinimapSpec rejects HasCrop");

        dual.AddUpperHudRegion({4.0F, 4.0F, 80.0F, 40.0F});
        Require(dual.HasUpperHudRegions() && dual.UpperHudRegionCount == 1U,
                "AddUpperHudRegion stores valid UpperHudRegion");
        dual.AddUpperHudRegion({100.0F, 10.0F, 80.0F, 40.0F});
        Require(dual.UpperHudRegionCount == 1U,
                "AddUpperHudRegion ignores invalid bounds");

        // Modal-only closeBaseOnB dismisses base modal on B while consuming B:
        ctrl.Reset();
        visible = false;
        ctrl.ApplyRisingEdges(true, false, false, false, zlTab, zrTab, visible, cursor, manual,
                              false, false, false, true, nullptr);
        Require(visible && ctrl.ActiveTab == 0U && !ctrl.IsCenteredModalOpen(),
                "Modal-only Minus opens base modal with ActiveTab == 0");
        bool consumedB = false;
        ctrl.ApplyRisingEdges(false, false, false, true, zlTab, zrTab, visible, cursor, manual,
                              false, false, false, true, &consumedB);
        Require(consumedB && !visible && ctrl.ActiveTab == 0U,
                "closeBaseOnB must dismiss base modal and report B consumed");

        // Corner minimap mode with backOpensBaseModal = true:
        // Minus expands BaseModalExpanded, B dismisses back to corner minimap
        // while consuming B, and ZL/ZR tabs also return to corner minimap.
        ctrl.Reset();
        visible = true;
        Require(!ctrl.IsCenteredModalOpen(), "corner minimap alone is not a centred modal");
        ctrl.ApplyRisingEdges(true, false, false, false, zlTab, zrTab, visible, cursor, manual,
                              true, false, false, true, nullptr, true);
        Require(visible && ctrl.BaseModalExpanded && ctrl.IsCenteredModalOpen() &&
                ctrl.ActiveTab == 0U && ctrl.RestoreVisibleAfterTab,
                "Corner minimap Minus expands BaseModalExpanded into centred modal");
        consumedB = false;
        ctrl.ApplyRisingEdges(false, false, false, true, zlTab, zrTab, visible, cursor, manual,
                              true, false, false, true, &consumedB, true);
        Require(consumedB && visible && !ctrl.BaseModalExpanded && !ctrl.IsCenteredModalOpen(),
                "B collapses BaseModalExpanded back to persistent corner minimap and consumes B");
        ctrl.ApplyRisingEdges(false, true, false, false, zlTab, zrTab, visible, cursor, manual,
                              true, false, false, true, nullptr, true);
        Require(visible && ctrl.IsCenteredModalOpen() && ctrl.ActiveTab == 1U,
                "Corner minimap ZL opens centred Tab 1");
        ctrl.PendingTapRefreshes = 0U;
        ctrl.ApplyRisingEdges(false, false, false, true, zlTab, zrTab, visible, cursor, manual,
                              true, false, false, true, nullptr, true);
        Require(visible && !ctrl.IsCenteredModalOpen() && ctrl.ActiveTab == 0U,
                "Corner minimap B on Tab 1 returns cleanly to corner minimap");

        // Cropped corner minimap pointer mapping through MapHostPointerToNativeA32Touch:
        // 1280x720 with heightFraction=0.25 and [100..200, 60..140] gives a 225x180
        // bottom-right rect centred at (1153.1, 615.6); pixel (1154, 616) -> (150, 100).
        RequireTouch(MapHostPointerToNativeA32Touch(
                         1154, 616, 1280, 720, true,
                         NativeA32TouchPresentation::LowerScreenPictureInPicture,
                         0.25F, 100.0F, 60.0F, 200.0F, 140.0F),
                     true, true, 150, 100,
                     "cropped corner minimap pointer did not map to logical sub-rect centre");

        // SplitLeft / SplitRight / DockLeft / DockRight pointer touch mapping:
        {
            using Sm3dl::Renderer::UiOverlayAnchor;
            using Sm3dl::Renderer::UiOverlayLayoutSpec;
            constexpr float kUpperW = 400.0F * (16.0F / 15.0F);
            constexpr float kUpperH = 240.0F;

            // At 1920x1080, SplitLeft places LowerRect at X=48, Y=253.03, W=765.26, H=573.94
            // (centre ~ (431, 540)), UpperRect at X=851.66..1872.0 (centre ~ (1362, 540)).
            UiOverlayLayoutSpec splitLeft{};
            splitLeft.Anchor = UiOverlayAnchor::SplitLeft;
            splitLeft.HeightFraction = 0.0F;
            const auto hitSplitLeft = MapHostPointerToNativeA32Touch(
                431, 540, 1920, 1080, true,
                NativeA32TouchPresentation::LowerScreenCenteredOverlay,
                0.0F, 0.0F, 0.0F, 0.0F, 0.0F, &splitLeft, kUpperW, kUpperH);
            Require(hitSplitLeft.Inside && hitSplitLeft.Pressed &&
                        std::abs(static_cast<int>(hitSplitLeft.X) - 160) <= 1 &&
                        std::abs(static_cast<int>(hitSplitLeft.Y) - 120) <= 1,
                    "SplitLeft drawer centre did not map to (160, 120)");
            const auto missSplitLeftUpper = MapHostPointerToNativeA32Touch(
                1362, 540, 1920, 1080, true,
                NativeA32TouchPresentation::LowerScreenCenteredOverlay,
                0.0F, 0.0F, 0.0F, 0.0F, 0.0F, &splitLeft, kUpperW, kUpperH);
            Require(!missSplitLeftUpper.Inside && !missSplitLeftUpper.Pressed,
                    "SplitLeft pointer over upper card must not trigger lower touch");

            // SplitRight places LowerRect at X=1106.74..1872.0 (centre ~ (1489, 540)).
            UiOverlayLayoutSpec splitRight{};
            splitRight.Anchor = UiOverlayAnchor::SplitRight;
            splitRight.HeightFraction = 0.0F;
            const auto hitSplitRight = MapHostPointerToNativeA32Touch(
                1489, 540, 1920, 1080, true,
                NativeA32TouchPresentation::LowerScreenCenteredOverlay,
                0.0F, 0.0F, 0.0F, 0.0F, 0.0F, &splitRight, kUpperW, kUpperH);
            Require(hitSplitRight.Inside && hitSplitRight.Pressed &&
                        std::abs(static_cast<int>(hitSplitRight.X) - 160) <= 1 &&
                        std::abs(static_cast<int>(hitSplitRight.Y) - 120) <= 1,
                    "SplitRight drawer centre did not map to (160, 120)");
            const auto missSplitRightUpper = MapHostPointerToNativeA32Touch(
                558, 540, 1920, 1080, true,
                NativeA32TouchPresentation::LowerScreenCenteredOverlay,
                0.0F, 0.0F, 0.0F, 0.0F, 0.0F, &splitRight, kUpperW, kUpperH);
            Require(!missSplitRightUpper.Inside && !missSplitRightUpper.Pressed,
                    "SplitRight pointer over upper card must not trigger lower touch");

            // DockLeft at 0.64H on 1920x1080: X=48, W=921.6, H=691.2 (centre ~ (509, 540)).
            UiOverlayLayoutSpec dockLeft{};
            dockLeft.Anchor = UiOverlayAnchor::DockLeft;
            dockLeft.HeightFraction = 0.64F;
            const auto hitDockLeft = MapHostPointerToNativeA32Touch(
                509, 540, 1920, 1080, true,
                NativeA32TouchPresentation::LowerScreenCenteredOverlay,
                0.0F, 0.0F, 0.0F, 0.0F, 0.0F, &dockLeft, kUpperW, kUpperH);
            Require(hitDockLeft.Inside && hitDockLeft.Pressed &&
                        std::abs(static_cast<int>(hitDockLeft.X) - 160) <= 1 &&
                        std::abs(static_cast<int>(hitDockLeft.Y) - 120) <= 1,
                    "DockLeft drawer centre did not map to (160, 120)");

            // DockRight at 0.64H on 1920x1080: X=950.4..1872.0 (centre ~ (1411, 540)).
            UiOverlayLayoutSpec dockRight{};
            dockRight.Anchor = UiOverlayAnchor::DockRight;
            dockRight.HeightFraction = 0.64F;
            const auto hitDockRight = MapHostPointerToNativeA32Touch(
                1411, 540, 1920, 1080, true,
                NativeA32TouchPresentation::LowerScreenCenteredOverlay,
                0.0F, 0.0F, 0.0F, 0.0F, 0.0F, &dockRight, kUpperW, kUpperH);
            Require(hitDockRight.Inside && hitDockRight.Pressed &&
                        std::abs(static_cast<int>(hitDockRight.X) - 160) <= 1 &&
                        std::abs(static_cast<int>(hitDockRight.Y) - 120) <= 1,
                    "DockRight drawer centre did not map to (160, 120)");
            const auto missDockRight = MapHostPointerToNativeA32Touch(
                100, 540, 1920, 1080, true,
                NativeA32TouchPresentation::LowerScreenCenteredOverlay,
                0.0F, 0.0F, 0.0F, 0.0F, 0.0F, &dockRight, kUpperW, kUpperH);
            Require(!missDockRight.Inside, "DockRight left-edge pointer must not hit drawer");
        }

        // ObserveTouchPress direct tab-button sync, ResolveActiveOverlayLayout, and AutoModal B-passthrough:
        {
            CtrTitleProfile tabProfile{};
            tabProfile.OverlayBaseLayout.Anchor = Sm3dl::Renderer::UiOverlayAnchor::Center;
            tabProfile.OverlayBootLayout.Anchor = Sm3dl::Renderer::UiOverlayAnchor::Center;
            tabProfile.OverlayZlTab = {80U, 224U, "Tab1", 160U, 224U, true};
            tabProfile.OverlayZlTab.Layout.Anchor = Sm3dl::Renderer::UiOverlayAnchor::SplitLeft;
            tabProfile.OverlayZlTab.HitLeft = 0U;
            tabProfile.OverlayZlTab.HitTop = 216U;
            tabProfile.OverlayZlTab.HitRight = 159U;
            tabProfile.OverlayZlTab.HitBottom = 240U;
            tabProfile.OverlayZlTab.CloseHitLeft = 100U;
            tabProfile.OverlayZlTab.CloseHitTop = 216U;
            tabProfile.OverlayZlTab.CloseHitRight = 220U;
            tabProfile.OverlayZlTab.CloseHitBottom = 240U;

            tabProfile.OverlayZrTab = {240U, 224U, "Tab2", 160U, 224U, true};
            tabProfile.OverlayZrTab.Layout.Anchor = Sm3dl::Renderer::UiOverlayAnchor::SplitRight;
            tabProfile.OverlayZrTab.HitLeft = 160U;
            tabProfile.OverlayZrTab.HitTop = 216U;
            tabProfile.OverlayZrTab.HitRight = 320U;
            tabProfile.OverlayZrTab.HitBottom = 240U;
            tabProfile.OverlayZrTab.CloseHitLeft = 100U;
            tabProfile.OverlayZrTab.CloseHitTop = 216U;
            tabProfile.OverlayZrTab.CloseHitRight = 220U;
            tabProfile.OverlayZrTab.CloseHitBottom = 240U;

            CtrTitleProfile::LowerScreenAutoModeRule autoModalRule{};
            autoModalRule.Action = LowerScreenAutoAction::AutoModal;
            autoModalRule.ModalLayout.Anchor = Sm3dl::Renderer::UiOverlayAnchor::DockRight;

            CtrCenteredOverlayTabController touchCtrl{};
            bool vis = true;
            bool cur = true;
            Require(ResolveActiveOverlayLayout(tabProfile, touchCtrl, true).Anchor ==
                        Sm3dl::Renderer::UiOverlayAnchor::Center,
                    "Boot phase must resolve OverlayBootLayout");
            Require(ResolveActiveOverlayLayout(tabProfile, touchCtrl, false, &autoModalRule).Anchor ==
                        Sm3dl::Renderer::UiOverlayAnchor::DockRight,
                    "AutoModal must resolve activeAutoMode->ModalLayout when ActiveTab == 0");

            // Tapping inside ZL tab HitRect transitions ActiveTab 0 -> 1 without queuing duplicate tap.
            Require(touchCtrl.ObserveTouchPress(80U, 224U, tabProfile.OverlayZlTab, tabProfile.OverlayZrTab,
                                                vis, false, &cur),
                    "ObserveTouchPress must transition ActiveTab on ZL hit rect");
            Require(vis && touchCtrl.ActiveTab == 1U && touchCtrl.PendingTapRefreshes == 0U &&
                        ResolveActiveOverlayLayout(tabProfile, touchCtrl, false).Anchor ==
                            Sm3dl::Renderer::UiOverlayAnchor::SplitLeft,
                    "ObserveTouchPress ZL tap must switch layout to SplitLeft without duplicate synthetic tap");

            // Tapping inside ZL CloseHitRect returns cleanly to ActiveTab 0 and hides modal in modal-only mode.
            Require(touchCtrl.ObserveTouchPress(160U, 224U, tabProfile.OverlayZlTab, tabProfile.OverlayZrTab,
                                                vis, false, &cur),
                    "ObserveTouchPress must close tab on ZL CloseHitRect");
            Require(!vis && !cur && touchCtrl.ActiveTab == 0U && touchCtrl.PendingTapRefreshes == 0U,
                    "ObserveTouchPress close hit must reset tab and cursor cleanly");

            // Corner-minimap mode (keepBaseVisible = true): tapping ZR hit rect opens tab 2,
            // and tapping ZR CloseHitRect returns to corner minimap visibility.
            vis = true;
            touchCtrl.BaseModalExpanded = true;
            touchCtrl.RestoreVisibleAfterTab = true;
            Require(touchCtrl.ObserveTouchPress(240U, 224U, tabProfile.OverlayZlTab, tabProfile.OverlayZrTab,
                                                vis, true, &cur),
                    "ObserveTouchPress must transition ActiveTab on ZR hit rect");
            Require(vis && touchCtrl.ActiveTab == 2U &&
                        ResolveActiveOverlayLayout(tabProfile, touchCtrl, false).Anchor ==
                            Sm3dl::Renderer::UiOverlayAnchor::SplitRight,
                    "ObserveTouchPress ZR tap must resolve SplitRight layout");
            Require(touchCtrl.ObserveTouchPress(160U, 224U, tabProfile.OverlayZlTab, tabProfile.OverlayZrTab,
                                                vis, true, &cur),
                    "ObserveTouchPress must close ZR tab on CloseHitRect");
            Require(vis && touchCtrl.ActiveTab == 0U && !touchCtrl.IsCenteredModalOpen(),
                    "Corner mode ObserveTouchPress close must restore corner visibility");

            // AutoModal B-passthrough: with closeBaseOnB = false, B leaves AutoModal visible and unconsumed.
            touchCtrl.Reset();
            vis = true;
            touchCtrl.AutoModalOpenedOverlay = true;
            bool autoConsumedB = true;
            bool autoManual = false;
            touchCtrl.ApplyRisingEdges(false, false, false, true,
                                       tabProfile.OverlayZlTab, tabProfile.OverlayZrTab,
                                       vis, cur, autoManual,
                                       false, false, false, false, &autoConsumedB, true);
            Require(vis && !autoConsumedB && touchCtrl.ActiveTab == 0U,
                    "AutoModal B press must pass through to guest without closing or consuming B");
        }
    }
    {
        // InputLatencyRecorder: Single (1,1,1,1) mode across Smooth / Balanced / Low,
        // plus Pair mode and clean mode transitions.
        using Clock = InputLatencyRecorder::Clock;
        const auto ms = [](int value) { return std::chrono::milliseconds(value); };
        const Clock::time_point t0 = Clock::now();
        InputLatencyRecorder rec;

        // Smooth (leadMode == 0): step at +14ms (shows n-1), in-between at +31ms (first), next step at +47ms (full).
        rec.SingleStepPresented(t0, 0, t0 + ms(14));
        rec.SingleInBetweenPresented(t0 + ms(31));
        rec.SingleStepPresented(t0 + ms(33), 0, t0 + ms(47));
        rec.SingleInBetweenPresented(t0 + ms(64));
        auto s = rec.Take();
        Require(s.Samples == 1U && std::abs(s.FirstMedianMs - 31.0) < 0.5 &&
                    std::abs(s.FullMedianMs - 47.0) < 0.5,
                "Single Smooth latency samples mismatch");

        // Balanced (leadMode == 1): step at +14ms (first), in-between at +31ms (full).
        rec.SingleStepPresented(t0 + ms(100), 1, t0 + ms(114));
        rec.SingleInBetweenPresented(t0 + ms(131));
        s = rec.Take();
        Require(s.Samples == 1U && std::abs(s.FirstMedianMs - 14.0) < 0.5 &&
                    std::abs(s.FullMedianMs - 31.0) < 0.5,
                "Single Balanced latency samples mismatch");

        // Low (leadMode == 2): step at +14ms is both first and full; in-between is a no-op.
        rec.SingleStepPresented(t0 + ms(200), 2, t0 + ms(214));
        rec.SingleInBetweenPresented(t0 + ms(231));
        s = rec.Take();
        Require(s.Samples == 1U && std::abs(s.FirstMedianMs - 14.0) < 0.5 &&
                    std::abs(s.FullMedianMs - 14.0) < 0.5,
                "Single Low latency samples mismatch");

        // Transitioning from Single Balanced to Pair Smooth clears stale single state.
        rec.SingleStepPresented(t0 + ms(300), 1, t0 + ms(314));
        rec.StepPresented(t0 + ms(333), true, t0 + ms(347));
        rec.SingleInBetweenPresented(t0 + ms(364)); // must be ignored after StepPresented
        rec.InBetweenPresented(t0 + ms(333), t0 + ms(364));
        rec.StepPresented(t0 + ms(366), true, t0 + ms(380));
        s = rec.Take();
        Require(s.Samples == 1U && std::abs(s.FullMedianMs - 47.0) < 0.5,
                "Mode switch from Single to Pair must not leak stale full sample");
    }
    {
        // Regression test: closing a split ZL/ZR tab must latch AutoModalWaitForClear
        // so AutoModal does not snap the closing tab back open in Center layout while
        // the game finishes its close animation.
        Sm3dlNativeGame::CtrTitleProfile::OverlayTabShortcut zlTab{};
        zlTab.TouchX = 80U;
        zlTab.TouchY = 224U;
        zlTab.CloseTouchX = 160U;
        zlTab.CloseTouchY = 224U;
        zlTab.CloseOverlayOnB = true;
        zlTab.HitLeft = 0U; zlTab.HitTop = 212U; zlTab.HitRight = 159U; zlTab.HitBottom = 240U;
        zlTab.CloseHitLeft = 100U; zlTab.CloseHitTop = 212U; zlTab.CloseHitRight = 220U; zlTab.CloseHitBottom = 240U;
        Sm3dlNativeGame::CtrTitleProfile::OverlayTabShortcut zrTab = zlTab;
        zrTab.TouchX = 240U;
        zrTab.HitLeft = 161U; zrTab.HitRight = 320U;

        Sm3dlNativeGame::CtrCenteredOverlayTabController tabs{};
        bool visible = false;
        bool cursor = false;
        bool manual = false;
        bool consumeB = false;

        // Open ZL tab, then close via B.
        tabs.ApplyRisingEdges(false, true, false, false, zlTab, zrTab, visible, cursor, manual);
        Require(visible && tabs.ActiveTab == 1U && !tabs.AutoModalWaitForClear,
                "ZL open should activate tab 1 without wait-for-clear");
        tabs.ApplyRisingEdges(false, false, false, true, zlTab, zrTab, visible, cursor, manual,
                              false, false, false, true, &consumeB);
        Require(!visible && tabs.ActiveTab == 0U && tabs.AutoModalWaitForClear,
                "Closing ZL tab via B must latch AutoModalWaitForClear");

        // Open ZR tab, clear flag, then close via touch Close hit-rect.
        tabs.AutoModalWaitForClear = false;
        tabs.ApplyRisingEdges(false, false, true, false, zlTab, zrTab, visible, cursor, manual);
        Require(visible && tabs.ActiveTab == 2U, "ZR open should activate tab 2");
        Require(tabs.ObserveTouchPress(160U, 224U, zlTab, zrTab, visible, false, &cursor),
                "Touch close hit-rect should close ZR tab");
        Require(!visible && tabs.ActiveTab == 0U && tabs.AutoModalWaitForClear,
                "Closing ZR tab via touch must latch AutoModalWaitForClear");

        tabs.Reset();
        Require(!tabs.AutoModalWaitForClear, "Reset must clear AutoModalWaitForClear");
    }
    {
        // Zero-drop 200 Hz rapid button-mash capture: StepButtonEdgeLatch,
        // ExtractChronologicalFifoEdges, and MapSwitchNpadButtonsToGamepadMask.
        const uint32_t y = NativeA32HidButtonMask(NativeA32HidButton::Y);
        const uint32_t a = NativeA32HidButtonMask(NativeA32HidButton::A);
        const uint32_t start = NativeA32HidButtonMask(NativeA32HidButton::Start);
        const uint32_t eligible =
            (ThreeDsRecomp::Input::kStandardHidButtonMask |
             ThreeDsRecomp::Input::kExtraHidButtonMask) &
            ~start;

        // 1. 10 ms tap arriving on SingleNonStep and already released before
        //    SingleStep: uncommitted on SingleNonStep -> still delivered on SingleStep!
        {
            StepButtonEdgeLatch latch;
            latch.ObservePoll(y); // SingleNonStep poll sees Y pressed
            Require(latch.ResolveForRefresh(y, eligible) == y,
                    "SingleNonStep resolves pressed tap as 1");
            // Do NOT commit on SingleNonStep!
            latch.ObservePoll(0U); // SingleStep poll: user already released Y
            const uint32_t stepDelivered = latch.ResolveForRefresh(0U, eligible);
            Require(stepDelivered == y,
                    "SingleStep must still deliver brief 10 ms tap observed on SingleNonStep");
            latch.CommitStep(stepDelivered, eligible);
            // Next step with Y still released delivers 0 cleanly.
            latch.ObservePoll(0U);
            const uint32_t afterStep = latch.ResolveForRefresh(0U, eligible);
            Require(afterStep == 0U, "released tap clears cleanly on the step after commit");
            latch.CommitStep(afterStep, eligible);
        }

        // 2. Sub-16.7 ms FIFO tap ([0, Y, Y, 0]) where physicalNow == 0 at poll time.
        {
            StepButtonEdgeLatch latch;
            FifoEdgeCursor cursor;
            const std::array<FifoButtonSample, 1> seed{{{100U, 0U}}};
            (void)ExtractChronologicalFifoEdges(seed, cursor);
            // Newest-first 4 samples: 104(0), 103(Y), 102(Y), 101(0).
            const std::array<FifoButtonSample, 4> tapFifo{{
                {104U, 0U}, {103U, y}, {102U, y}, {101U, 0U},
            }};
            const auto extracted = ExtractChronologicalFifoEdges(tapFifo, cursor);
            Require(extracted.HasSamples && !extracted.DiscontinuityReset &&
                        extracted.LatestButtons == 0U &&
                        extracted.RisingEdges == y && extracted.FallingEdges == y &&
                        extracted.SubFrameCount == 4U &&
                        extracted.SubFrameSamples[0] == 0U &&
                        extracted.SubFrameSamples[1] == y &&
                        extracted.SubFrameSamples[2] == y &&
                        extracted.SubFrameSamples[3] == 0U,
                    "FIFO extractor must recover chronological [0, Y, Y, 0] tap edges");
            latch.ObservePoll(extracted.LatestButtons, extracted.RisingEdges,
                              extracted.FallingEdges);
            const uint32_t step1 = latch.ResolveForRefresh(0U, eligible);
            Require(step1 == y, "sub-16.7 ms FIFO tap must be delivered on the step");
            latch.CommitStep(step1, eligible);
            // Next step with a hold must NOT suffer a stale bounce release from the old tap.
            latch.ObservePoll(y, 0U, 0U);
            Require(latch.ResolveForRefresh(y, eligible) == y,
                    "committing a 1 must clear stale tap fall so a subsequent hold does not bounce");
        }

        // 3. 15 Hz rapid mash (1 -> 0 -> 1 between every step): delivers clean
        //    alternating Y, 0, Y, 0, Y across 5 consecutive steps with zero drops!
        {
            StepButtonEdgeLatch latch;
            // Step 1: initial press.
            latch.ObservePoll(y, y, 0U);
            const uint32_t s1 = latch.ResolveForRefresh(y, eligible);
            latch.CommitStep(s1, eligible);
            // Step 2: user released and re-pressed between steps (physicalNow == Y, fall & rise set).
            latch.ObservePoll(y, y, y);
            const uint32_t s2 = latch.ResolveForRefresh(y, eligible);
            latch.CommitStep(s2, eligible);
            // Step 3: still held (or mashed again) -> immediately delivers Y!
            latch.ObservePoll(y, 0U, 0U);
            const uint32_t s3 = latch.ResolveForRefresh(y, eligible);
            latch.CommitStep(s3, eligible);
            // Step 4: another 1 -> 0 -> 1 mash between steps -> injects 0 release.
            latch.ObservePoll(y, y, y);
            const uint32_t s4 = latch.ResolveForRefresh(y, eligible);
            latch.CommitStep(s4, eligible);
            // Step 5: even if user released by Step 5, pending rise still delivers Y!
            latch.ObservePoll(0U, 0U, y);
            const uint32_t s5 = latch.ResolveForRefresh(0U, eligible);
            latch.CommitStep(s5, eligible);
            Require(s1 == y && s2 == 0U && s3 == y && s4 == 0U && s5 == y,
                    "15 Hz rapid mash must alternate Y, 0, Y, 0, Y with zero dropped mashes");
        }

        // 3b. 30 Hz rapid mash via PendingRePressMask + 60 Hz sub-step HID ring
        //     injection: consecutive 30 Hz steps each observe a fresh 0 -> 1
        //     rising edge (33.3 ms cycle) while < 2 samples keep the 2-step fallback.
        {
            StepButtonEdgeLatch latch;
            // Step 1: initial press -> delivers Y, PendingRePressMask == 0.
            latch.ObservePoll(y, y, 0U);
            Require(latch.PendingRePressMask(y, eligible) == 0U,
                    "initial press must not report a pending re-press");
            const uint32_t s1 = latch.ResolveForRefresh(y, eligible);
            Require(s1 == y, "step 1 delivers initial Y press");
            latch.CommitStep(s1, eligible);

            // Step 2: 1 -> 0 -> 1 mash between steps with >= 2 sub-step ring samples.
            latch.ObservePoll(y | start, y | start, y | start);
            const uint32_t r2 = latch.PendingRePressMask(y | start, eligible);
            Require(r2 == y,
                    "step 2 rapid 1 -> 0 -> 1 mash must report eligible Y re-press only");
            const uint32_t early2 = latch.ResolveForRefresh(y, eligible);
            const uint32_t final2 = early2 | r2;
            Require(early2 == 0U && final2 == y,
                    "step 2 sub-step ring injects 0 release then Y re-press");
            latch.CommitStep(final2, eligible);
            Require(latch.LastStepDelivered() == y &&
                        (latch.PendingRise() & eligible) == 0U &&
                        (latch.PendingFall() & eligible) == 0U,
                    "committing sub-step re-press clears pending rise/fall cleanly");

            // Step 3: immediate consecutive 1 -> 0 -> 1 mash -> another 0 -> Y pair!
            latch.ObservePoll(y, y, y);
            const uint32_t r3 = latch.PendingRePressMask(y, eligible);
            const uint32_t early3 = latch.ResolveForRefresh(y, eligible);
            const uint32_t final3 = early3 | r3;
            Require(r3 == y && early3 == 0U && final3 == y,
                    "step 3 consecutive 30 Hz rapid mash injects fresh 0 -> Y rising edge");
            latch.CommitStep(final3, eligible);

            // Step 4: continuous hold has zero pending re-press.
            latch.ObservePoll(y, 0U, 0U);
            Require(latch.PendingRePressMask(y, eligible) == 0U &&
                        latch.ResolveForRefresh(y, eligible) == y,
                    "continuous hold after rapid mash reports no spurious re-press");
            latch.CommitStep(y, eligible);

            // Step 5-6: when < 2 ring samples are available, commit ResolveForRefresh
            // (0) so the 2-step fallback delivers 0 on step 5 and Y on step 6.
            latch.ObservePoll(y, y, y);
            const uint32_t fallback5 = latch.ResolveForRefresh(y, eligible);
            Require(fallback5 == 0U, "single-sample fallback injects 0 release on step 5");
            latch.CommitStep(fallback5, eligible);
            latch.ObservePoll(y, 0U, 0U);
            const uint32_t fallback6 = latch.ResolveForRefresh(y, eligible);
            Require(fallback6 == y, "single-sample fallback delivers Y re-press on step 6");
            latch.CommitStep(fallback6, eligible);
        }

        // 4. Continuous hold (1, 1, 1, 1) untouched, zero release lag, Start passthrough.
        {
            StepButtonEdgeLatch latch;
            for (int step = 0; step < 6; ++step) {
                const uint32_t raw = a | ((step % 2 == 0) ? start : 0U);
                latch.ObservePoll(raw);
                const uint32_t resolved = latch.ResolveForRefresh(raw, eligible);
                Require(resolved == raw,
                        "continuous hold must stay 1 and ineligible Start must pass through verbatim");
                latch.CommitStep(resolved, eligible);
            }
            // Immediate release with zero extra lag.
            latch.ObservePoll(0U);
            Require(latch.ResolveForRefresh(0U, eligible) == 0U,
                    "releasing a continuously held button must clear immediately on the same step");
        }

        // 4b. Interrupted-refresh continuation must commit the stalled step's
        //     delivered button and re-resolve physicalInputFrame before refresh 0
        //     so a brief tap (e.g. B entering Binoculars during a 34.5 ms stall)
        //     cannot replay on the first un-stalled refresh while a brand-new tap
        //     on the next frame is preserved.
        {
            const uint32_t b = NativeA32HidButtonMask(NativeA32HidButton::B);
            const uint32_t x = NativeA32HidButtonMask(NativeA32HidButton::X);
            HidEdgeCaptureRuntime rt;
            rt.Reset(0U);
            rt.LastEligibleMask = eligible;
            // Frame N: brief B tap (0 -> B -> 0) starts a refresh that interrupts mid-step.
            rt.Latch.ObservePoll(0U, b, b);
            rt.LastRawPhysicalButtons = 0U;
            rt.LastDeliveredButtons = rt.Latch.ResolveForRefresh(0U, eligible);
            Require(rt.LastDeliveredButtons == b, "stalled frame N receives latched B tap");
            rt.NoteInterruptedRefresh();

            // Frame N+1 polls BEFORE continuedGuestRefresh runs: physical B is 0,
            // fresh X tap arrives (0 -> X -> 0). Because frame N wasn't committed yet,
            // pre-continuation physicalInputFrame still contains B | X.
            rt.Latch.ObservePoll(0U, x, x);
            rt.LastRawPhysicalButtons = 0U;
            const uint32_t preContinueButtons = rt.Latch.ResolveForRefresh(0U, eligible);
            rt.LastDeliveredButtons = preContinueButtons;
            Require(preContinueButtons == (b | x), "pre-continuation poll contains uncommitted B plus new X");

            // continuedGuestRefresh completes frame N's step: commits B (NOT X) and
            // re-resolves physicalInputFrame for guestRefreshIndex == 0 -> ONLY X!
            const uint32_t postContinueButtons = rt.CommitInterruptedStepAndReResolve(preContinueButtons);
            Require(postContinueButtons == x && rt.LastDeliveredButtons == x &&
                        !rt.InterruptedRefreshValid,
                    "continuedGuestRefresh commit must clear stale B tap without dropping fresh X tap");
        }

        // 5. ExtractChronologicalFifoEdges: >4 sample compression & controller-switch reset.
        {
            FifoEdgeCursor cursor;
            const std::array<FifoButtonSample, 1> seed{{{500U, 0U}}};
            (void)ExtractChronologicalFifoEdges(seed, cursor);
            // 6 samples (newest-first): 506(A), 505(A), 504(0), 503(Y), 502(Y), 501(0).
            const std::array<FifoButtonSample, 6> sixSamples{{
                {506U, a}, {505U, a}, {504U, 0U}, {503U, y}, {502U, y}, {501U, 0U},
            }};
            const auto compressed = ExtractChronologicalFifoEdges(sixSamples, cursor);
            Require(compressed.SubFrameCount == 4U &&
                        compressed.SubFrameSamples[0] == 0U &&
                        compressed.SubFrameSamples[1] == y &&
                        compressed.SubFrameSamples[2] == 0U &&
                        compressed.SubFrameSamples[3] == a &&
                        compressed.LatestButtons == a &&
                        compressed.RisingEdges == (y | a) &&
                        compressed.FallingEdges == y,
                    "FIFO compression of >4 samples must preserve transitions and final state");
            // Same sampling number -> no duplicate edges.
            const std::array<FifoButtonSample, 1> sameSample{{{506U, a}}};
            const auto noNew = ExtractChronologicalFifoEdges(sameSample, cursor);
            Require(noNew.RisingEdges == 0U && noNew.FallingEdges == 0U &&
                        noNew.LatestButtons == a && !noNew.DiscontinuityReset,
                    "unchanged sampling number must emit zero edges");
            // Controller switch: sampling number resets downwards (506 -> 12).
            const std::array<FifoButtonSample, 2> switched{{
                {12U, y}, {11U, 0U},
            }};
            const auto afterSwitch = ExtractChronologicalFifoEdges(switched, cursor);
            Require(afterSwitch.DiscontinuityReset && afterSwitch.LatestButtons == y &&
                        afterSwitch.RisingEdges == y && afterSwitch.FallingEdges == a &&
                        cursor.LastSamplingNumber == 12U,
                    "sampling-number decrease (controller switch) must reset cursor safely");
        }

        // 6. MapSwitchNpadButtonsToGamepadMask exact libnx -> SDL2 GamepadButton bit mapping
        //    (including crossed L/R <-> ZL/ZR shoulders).
        {
            const auto gb = [](ThreeDsRecomp::Input::GamepadButton b) noexcept -> uint32_t {
                return uint32_t{1U} << static_cast<unsigned>(b);
            };
            using GB = ThreeDsRecomp::Input::GamepadButton;
            Require(MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 0U) == gb(GB::A) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 1U) == gb(GB::B) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 2U) == gb(GB::X) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 3U) == gb(GB::Y) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 4U) == gb(GB::LeftStick) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 5U) == gb(GB::RightStick) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 6U) == gb(GB::LeftTrigger) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 7U) == gb(GB::RightTrigger) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 8U) == gb(GB::LeftShoulder) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 9U) == gb(GB::RightShoulder) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 10U) == gb(GB::Start) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 11U) == gb(GB::Back) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 12U) == gb(GB::DpadLeft) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 13U) == gb(GB::DpadUp) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 14U) == gb(GB::DpadRight) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 15U) == gb(GB::DpadDown),
                    "Switch Npad button bit mapping mismatch");
            Require(MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 6U, false) == gb(GB::LeftShoulder) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 7U, false) == gb(GB::RightShoulder) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 8U, false) == gb(GB::LeftTrigger) &&
                        MapSwitchNpadButtonsToGamepadMask(uint64_t{1U} << 9U, false) == gb(GB::RightTrigger),
                    "Uncrossed Switch Npad shoulder mapping must map L/R and ZL/ZR 1:1 by label");
            // 6b. Switch single sideways Joy-Con (JoyLeft / JoyRight) button & stick rotation
            //     for lock-free 200 Hz Horizon Npad FIFO P1 & co-op input. Horizon's
            //     HidNpadJoyHoldType_Horizontal never rotates raw hidGetNpadStatesJoyLeft/Right
            //     bits or analog sticks, so both false and true must apply full sideways rotation.
            for (const bool horiz : {false, true}) {
                Require(MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 15U, SwitchNpadStyleKind::JoyLeft, false, horiz) == gb(GB::A) &&
                            MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 12U, SwitchNpadStyleKind::JoyLeft, false, horiz) == gb(GB::B) &&
                            MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 14U, SwitchNpadStyleKind::JoyLeft, false, horiz) == gb(GB::X) &&
                            MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 13U, SwitchNpadStyleKind::JoyLeft, false, horiz) == gb(GB::Y) &&
                            MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 24U, SwitchNpadStyleKind::JoyLeft, false, horiz) == gb(GB::LeftShoulder) &&
                            MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 25U, SwitchNpadStyleKind::JoyLeft, false, horiz) == gb(GB::RightShoulder) &&
                            MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 11U, SwitchNpadStyleKind::JoyLeft, false, horiz) == gb(GB::Start) &&
                            MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 4U, SwitchNpadStyleKind::JoyLeft, false, horiz) == gb(GB::LeftStick),
                        "Switch JoyLeft sideways button rotation mismatch");
                Require(MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 2U, SwitchNpadStyleKind::JoyRight, false, horiz) == gb(GB::A) &&
                            MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 0U, SwitchNpadStyleKind::JoyRight, false, horiz) == gb(GB::B) &&
                            MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 3U, SwitchNpadStyleKind::JoyRight, false, horiz) == gb(GB::X) &&
                            MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 1U, SwitchNpadStyleKind::JoyRight, false, horiz) == gb(GB::Y) &&
                            MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 26U, SwitchNpadStyleKind::JoyRight, false, horiz) == gb(GB::LeftShoulder) &&
                            MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 27U, SwitchNpadStyleKind::JoyRight, false, horiz) == gb(GB::RightShoulder) &&
                            MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 10U, SwitchNpadStyleKind::JoyRight, false, horiz) == gb(GB::Start) &&
                            MapSwitchNpadStyleButtonsToGamepadMask(uint64_t{1U} << 5U, SwitchNpadStyleKind::JoyRight, false, horiz) == gb(GB::LeftStick),
                        "Switch JoyRight sideways button rotation mismatch");
                const auto leftStickRot = MapSwitchNpadStyleSticks(10000, 20000, 0, 0, SwitchNpadStyleKind::JoyLeft, horiz);
                const auto rightStickRot = MapSwitchNpadStyleSticks(0, 0, 10000, 20000, SwitchNpadStyleKind::JoyRight, horiz);
                Require(leftStickRot.LeftX == -20000 && leftStickRot.LeftY == 10000 &&
                            rightStickRot.LeftX == 20000 && rightStickRot.LeftY == -10000,
                        "Switch sideways Joy-Con stick rotation mismatch");
            }
            // 6c. GamepadMaskToRawSdlButtons round-trip (buttons 0..14 + triggers 15/16 -> 30/31).
            Require(GamepadMaskToRawSdlButtons(gb(GB::A) | gb(GB::LeftShoulder) | gb(GB::Start)) ==
                        (gb(GB::A) | gb(GB::LeftShoulder) | gb(GB::Start)) &&
                        GamepadMaskToRawSdlButtons(gb(GB::LeftTrigger) | gb(GB::RightTrigger)) ==
                            ((uint32_t{1U} << 30U) | (uint32_t{1U} << 31U)),
                    "GamepadMaskToRawSdlButtons trigger bit layout mismatch");
        }

        // 7. ReconcileLateCrouchJumpBuffer: late mid-refresh crouch+jump edges
        //    must not bypass ApplyCrouchJumpBuffer into a normal jump, and must
        //    never drop a quick jump tap released before ReleaseAt.
        {
            const uint32_t lBtn = NativeA32HidButtonMask(NativeA32HidButton::L);
            const uint32_t aBtn = NativeA32HidButtonMask(NativeA32HidButton::A);
            // Case A: simultaneous late crouch + jump on refresh 1 -> jump held
            // back on refresh 1 and 2, delivered on refresh 3 even if released.
            {
                CrouchJumpBufferState cj{};
                NativeA32InputFrame f{};
                ApplyCrouchJumpBuffer(f, cj, true); // Refresh 1: idle
                uint32_t late = lBtn | aBtn;
                const uint32_t suppressed = ReconcileLateCrouchJumpBuffer(late, cj, true);
                Require(suppressed == aBtn && late == lBtn && cj.CrouchHeld && cj.CrouchRoseAt == 1U &&
                            cj.Waiting == aBtn && cj.ReleaseAt == 3U && cj.Buffered == 1U,
                        "late simultaneous crouch+jump must suppress jump and arm buffer on refresh 1");
                f.Hid.Buttons = lBtn; // Refresh 2: player released jump quickly, still crouching
                ApplyCrouchJumpBuffer(f, cj, true);
                Require(f.Hid.Buttons == lBtn, "buffered jump must still wait on refresh 2");
                f.Hid.Buttons = lBtn; // Refresh 3: ReleaseAt reached -> forced jump delivered
                ApplyCrouchJumpBuffer(f, cj, true);
                Require(f.Hid.Buttons == (lBtn | aBtn),
                        "buffered quick jump tap must fire on refresh 3");
            }
            // Case B: late crouch-only on refresh 1, then jump on refresh 2 ->
            // jump buffered until refresh 3.
            {
                CrouchJumpBufferState cj{};
                NativeA32InputFrame f{};
                ApplyCrouchJumpBuffer(f, cj, true); // Refresh 1: idle
                uint32_t late = lBtn;
                Require(ReconcileLateCrouchJumpBuffer(late, cj, true) == 0U && late == lBtn &&
                            cj.CrouchHeld && cj.CrouchRoseAt == 1U,
                        "late crouch-only must record CrouchRoseAt without suppressing");
                f.Hid.Buttons = lBtn | aBtn; // Refresh 2
                ApplyCrouchJumpBuffer(f, cj, true);
                Require(f.Hid.Buttons == lBtn,
                        "jump on refresh 2 after late refresh-1 crouch must wait until refresh 3");
                f.Hid.Buttons = lBtn | aBtn; // Refresh 3
                ApplyCrouchJumpBuffer(f, cj, true);
                Require(f.Hid.Buttons == (lBtn | aBtn),
                        "jump must release on refresh 3");
            }
            // Case C: already crouching for >= 2 refreshes -> late jump fires immediately.
            {
                CrouchJumpBufferState cj{};
                NativeA32InputFrame f{};
                f.Hid.Buttons = lBtn;
                ApplyCrouchJumpBuffer(f, cj, true); // Refresh 1: crouch rises
                ApplyCrouchJumpBuffer(f, cj, true); // Refresh 2
                ApplyCrouchJumpBuffer(f, cj, true); // Refresh 3
                uint32_t late = lBtn | aBtn;
                Require(ReconcileLateCrouchJumpBuffer(late, cj, true) == 0U &&
                            late == (lBtn | aBtn) && cj.Buffered == 0U,
                        "late jump while already crouching >= 2 refreshes must pass immediately");
            }
            // Case D: normal late jump without crouch -> fires immediately.
            {
                CrouchJumpBufferState cj{};
                NativeA32InputFrame f{};
                ApplyCrouchJumpBuffer(f, cj, true);
                uint32_t late = aBtn;
                Require(ReconcileLateCrouchJumpBuffer(late, cj, true) == 0U && late == aBtn,
                        "normal late jump without crouch must pass immediately");
            }
        }

        // 8. Title hook DefaultTriggersAsShoulders puts 3DS L/R on Switch ZL/ZR
        //    and 3DS ZL/ZR on Switch L/R inside NativeControlPreset so Button
        //    Mapping reflects and rebinds every button 1:1.
        {
            const auto savedHooks = StarboardCtr::GetTitleHooks();
            auto customHooks = savedHooks;
            customHooks.DefaultTriggersAsShoulders = true;
            StarboardCtr::SetTitleHooks(customHooks);
            const auto trigPreset = NativeControlPreset(NativeControlProfile::Controller);
            Require(trigPreset.Bindings[static_cast<size_t>(NativeControlAction::L)].Gamepad ==
                        NativeGamepadButton::LeftTrigger &&
                        trigPreset.Bindings[static_cast<size_t>(NativeControlAction::R)].Gamepad ==
                            NativeGamepadButton::RightTrigger &&
                        trigPreset.Bindings[static_cast<size_t>(NativeControlAction::Zl)].Gamepad ==
                            NativeGamepadButton::LeftShoulder &&
                        trigPreset.Bindings[static_cast<size_t>(NativeControlAction::Zr)].Gamepad ==
                            NativeGamepadButton::RightShoulder,
                    "DefaultTriggersAsShoulders must bind L/R -> ZL/ZR and ZL/ZR -> L/R in default preset");
            StarboardCtr::SetTitleHooks(savedHooks);
        }

        // 9. Automated co-op P2 timeline channel ("p2" object per segment)
        //    parses joined/connected state, buttons, and circle pad axes cleanly.
        {
            const auto coopPath =
                std::filesystem::temp_directory_path() / "sm3dl_coop_p2_timeline_test.json";
            {
                std::ofstream out(coopPath);
                out << R"({
                    "schema": "sm3dl.native_game.input_timeline.v1",
                    "frame_origin": "run",
                    "segments": [
                        {"start_frame": 0, "end_frame_exclusive": 10, "p2": {"joined": true, "buttons": ["l", "r"], "circle_x": 0.5, "circle_y": -0.5}},
                        {"start_frame": 10, "end_frame_exclusive": 20, "p2": {"joined": true, "connected": false}}
                    ]
                })";
            }
            const auto tl = NativeA32InputTimeline::LoadFile(coopPath);
            Require(tl.Enabled() && tl.HasCoopPort1(), "co-op timeline must report HasCoopPort1");
            const auto s0 = tl.SampleCoopPort1(0U, 5U);
            Require(s0.Joined && s0.Connected &&
                        s0.Buttons == (NativeA32HidButtonMask(ThreeDsRecomp::Input::Button::L) |
                                       NativeA32HidButtonMask(ThreeDsRecomp::Input::Button::R)) &&
                        s0.CirclePadX > 70 && s0.CirclePadY < -70,
                    "co-op timeline segment 0 must decode joined, default connected, buttons, and stick");
            const auto s1 = tl.SampleCoopPort1(0U, 15U);
            Require(s1.Joined && !s1.Connected && s1.Buttons == 0U,
                    "co-op timeline segment 1 must preserve explicit connected=false");
            const auto s2 = tl.SampleCoopPort1(0U, 25U);
            Require(!s2.Joined && !s2.Connected, "out-of-range co-op sample must read unjoined");
            std::error_code ec;
            std::filesystem::remove(coopPath, ec);
        }

        // 10. Independent right-stick / first-person aim invert X & Y must flip
        //     right-stick C-Stick and virtual-gyro aim axes without interfering
        //     with physical gyroscope (InvertGyroX/Y) or southpaw movement.
        {
            auto cfg = NativeControlPreset(NativeControlProfile::Controller);
            cfg.MovementStick = NativeAnalogStick::Left;
            cfg.NativeAimSource = NativeMotionSource::RightStick;
            cfg.FreeCameraSource = NativeMotionSource::RightStick;
            cfg.LookStickDeadZonePercent = 0;
            cfg.RightStickAimMaximumDegreesPerSecond = 180.0F;

            NativeControlHostInputState baseHost;
            baseHost.LeftStickX = 16000;
            baseHost.LeftStickY = -12000;
            baseHost.RightStickX = 24000;
            baseHost.RightStickY = -32768; // verify INT16_MIN safe negation clamp
            baseHost.ControllerMotion.GyroscopeValid = true;
            baseHost.ControllerMotion.GyroscopeDegreesPerSecond = {12.0F, 24.0F, -36.0F};
            baseHost.ControllerMotion.AccelerometerValid = true;
            baseHost.ControllerMotion.Accelerometer = {0.2F, -0.9F, 0.1F};

            const auto uninverted = MapNativeControlInput(cfg, baseHost);

            // Invert Aim X only: flips CStick.X and yaw gyro, leaves Y and physical gyro untouched.
            auto hostX = baseHost;
            NativeAimProfileTransform xformX{};
            ApplyNativeRightStickAimInvert(cfg, true, false, hostX, xformX);
            const auto invX = MapNativeControlInput(cfg, hostX, xformX);
            Require(invX.CStick.X == -uninverted.CStick.X &&
                        invX.CStick.Y == uninverted.CStick.Y &&
                        invX.Hid.GyroscopeDegreesPerSecond[1] * uninverted.Hid.GyroscopeDegreesPerSecond[1] < 0.0F &&
                        std::abs(invX.Hid.GyroscopeDegreesPerSecond[0] - uninverted.Hid.GyroscopeDegreesPerSecond[0]) < 0.001F &&
                        hostX.ControllerMotion.GyroscopeDegreesPerSecond == baseHost.ControllerMotion.GyroscopeDegreesPerSecond &&
                        hostX.ControllerMotion.Accelerometer == baseHost.ControllerMotion.Accelerometer,
                    "Invert Aim X must flip horizontal right-stick aim only and leave physical gyro untouched");

            // Invert Aim Y only: flips CStick.Y (safely clamping -32768 -> 32767) and pitch gyro.
            auto hostY = baseHost;
            NativeAimProfileTransform xformY{};
            ApplyNativeRightStickAimInvert(cfg, false, true, hostY, xformY);
            const auto invY = MapNativeControlInput(cfg, hostY, xformY);
            Require(hostY.RightStickY == 32767 &&
                        invY.CStick.X == uninverted.CStick.X &&
                        invY.CStick.Y == -uninverted.CStick.Y &&
                        invY.Hid.GyroscopeDegreesPerSecond[0] * uninverted.Hid.GyroscopeDegreesPerSecond[0] < 0.0F &&
                        hostY.ControllerMotion.GyroscopeDegreesPerSecond == baseHost.ControllerMotion.GyroscopeDegreesPerSecond,
                    "Invert Aim Y must flip vertical right-stick aim only with safe INT16_MIN clamping");

            // Physical gyro mode (ControllerMotion) must remain completely unaffected by Invert Aim X/Y.
            auto physCfg = cfg;
            physCfg.NativeAimSource = NativeMotionSource::ControllerMotion;
            auto physHost = baseHost;
            NativeAimProfileTransform physXform{};
            ApplyNativeRightStickAimInvert(physCfg, true, true, physHost, physXform);
            const auto physUninv = MapNativeControlInput(physCfg, baseHost);
            const auto physInv = MapNativeControlInput(physCfg, physHost, physXform);
            Require(physInv.Hid.GyroscopeDegreesPerSecond == physUninv.Hid.GyroscopeDegreesPerSecond &&
                        physInv.Hid.Accelerometer == physUninv.Hid.Accelerometer,
                    "Invert Aim X/Y must never interfere with physical gyroscope/accelerometer aiming");

            // Southpaw (MovementStick == Right): movement CirclePad stays un-inverted while
            // right-stick virtual-gyro aiming is inverted via aimTransform.
            auto southpawCfg = cfg;
            southpawCfg.MovementStick = NativeAnalogStick::Right;
            auto spHost = baseHost;
            NativeAimProfileTransform spXform{};
            ApplyNativeRightStickAimInvert(southpawCfg, true, true, spHost, spXform);
            const auto spBase = MapNativeControlInput(southpawCfg, baseHost);
            const auto spInv = MapNativeControlInput(southpawCfg, spHost, spXform);
            Require(spInv.Hid.CirclePadX == spBase.Hid.CirclePadX &&
                        spInv.Hid.CirclePadY == spBase.Hid.CirclePadY &&
                        spXform.RightStickInvertX && spXform.RightStickInvertY &&
                        spInv.Hid.GyroscopeDegreesPerSecond[0] * spBase.Hid.GyroscopeDegreesPerSecond[0] < 0.0F,
                    "Southpaw right-stick movement must stay un-inverted while virtual aim inverts");

            // Binoculars / Cannon scope overlay active: CirclePad X/Y inverts cleanly
            // (for both normal and Southpaw configs) without double-inverting or
            // affecting regular non-scope movement.
            auto normalOut = MapNativeControlInput(cfg, baseHost);
            const int16_t origCpX = normalOut.Hid.CirclePadX;
            const int16_t origCpY = normalOut.Hid.CirclePadY;
            Require(origCpX != 0 && origCpY != 0, "base host left stick should drive non-zero CirclePad");
            ApplyNativeScopeCirclePadAimInvert(false, true, true, normalOut);
            Require(normalOut.Hid.CirclePadX == origCpX && normalOut.Hid.CirclePadY == origCpY,
                    "CirclePad must stay un-inverted outside scope overlays");
            ApplyNativeScopeCirclePadAimInvert(true, true, false, normalOut);
            Require(normalOut.Hid.CirclePadX == -origCpX && normalOut.Hid.CirclePadY == origCpY,
                    "Scope Invert Aim X must flip CirclePadX only");
            ApplyNativeScopeCirclePadAimInvert(true, false, true, normalOut);
            Require(normalOut.Hid.CirclePadX == -origCpX && normalOut.Hid.CirclePadY == -origCpY,
                    "Scope Invert Aim Y must flip CirclePadY only");
            auto spScope = spInv;
            ApplyNativeScopeCirclePadAimInvert(true, true, true, spScope);
            Require(spScope.Hid.CirclePadX == -spBase.Hid.CirclePadX &&
                        spScope.Hid.CirclePadY == -spBase.Hid.CirclePadY,
                    "Southpaw CirclePad must invert once (not double-invert) inside scope overlays");
        }
        {
            // InputFrameDelay::ShouldCoolForRawCopy: cool immediately on deferred readback,
            // B2L capture, or isolated raw copy (>= 8 frames since last), while never cooling
            // steady per-frame bloom raw copies (< 8 frames).
            using Sm3dlNativeGame::InputFrameDelay;
            Require(InputFrameDelay::ShouldCoolForRawCopy(true, false, false, 1U) &&
                        InputFrameDelay::ShouldCoolForRawCopy(false, true, false, 1U) &&
                        InputFrameDelay::ShouldCoolForRawCopy(false, false, true, 8U) &&
                        InputFrameDelay::ShouldCoolForRawCopy(false, false, true, UINT64_MAX) &&
                        !InputFrameDelay::ShouldCoolForRawCopy(false, false, true, 1U) &&
                        !InputFrameDelay::ShouldCoolForRawCopy(false, false, true, 7U) &&
                        !InputFrameDelay::ShouldCoolForRawCopy(false, false, false, 100U),
                    "ShouldCoolForRawCopy must cool on deferred resolve/B2L/isolated copy but keep steady bloom copies running");
        }
    }

    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    std::filesystem::remove(controlsPath, ignored);
    std::cout << "sm3dl_native_a32_input_tests: ok\n";
    return 0;
}
