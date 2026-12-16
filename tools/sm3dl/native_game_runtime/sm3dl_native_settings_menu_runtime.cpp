#include "sm3dl_native_settings_menu_runtime.h"

#if defined(__SWITCH__)
#include "fast/backends/gfx_deko3d_shader_pack.h"
#endif

#include "ctr_game_font.h"
#include "ctr_single_screen.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "fast/backends/pica_ab_cycle.h"
#include "sm3dl_native_pica_visual_frame.h"
#include "sm3dl_native_pica_presentation_scheduler.h"
#include "sm3dl_host_audio_stream.h"
#include "starboard_hd_rumble.h"
#include "starboard_mii_bridge.h"
#include "starboard_title_hooks.h"

#include <imgui.h>

#if defined(__SWITCH__)
#include <switch.h>
#if defined(SM3DL_ENABLE_SWITCH_UPDATER)
#include "sm3dl_native_a32_memory.h"
#include "sm3dl_switch_updater.h"
#include "sm3dl_title_whole_aot_abi.h"
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#endif
#endif

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iterator>
#include <optional>
#include <sstream>
#include <utility>

namespace Sm3dlNativeGame::SettingsMenuRuntime {
namespace {

using namespace SettingsMenu;
namespace Ab = Fast::PicaAbCycle;

// What a switch's file (console) or environment variable (desktop) says:
// the first line, or nullopt when there is none.
std::optional<std::string> ReadSetting(const char* file, const char* env) {
#if defined(__SWITCH__)
    (void)env;
    std::ifstream in(
        StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath(file),
        std::ios::binary);
    if (!in) return std::nullopt;
    std::string text;
    std::getline(in, text);
    return text;
#else
    (void)file;
    const char* value = env != nullptr ? std::getenv(env) : nullptr;
    if (value == nullptr) return std::nullopt;
    return std::string(value);
#endif
}

// The usual rule of this port's switches: a file that exists and does not
// start with '0' (an empty file counts as on).
bool OnUnlessZero(const std::optional<std::string>& text) {
    return text.has_value() && (text->empty() || (*text)[0] != '0');
}

Row OnOff(std::string key, std::string label, Applies when, bool configuredOn, uint32_t bit,
          std::optional<std::string> offText = std::nullopt, std::string onText = "1") {
    Row row;
    row.Key = key;
    row.File = std::move(key);
    row.Label = std::move(label);
    row.When = when;
    row.Values = {{"off", std::move(offText), 0U}, {"on", std::move(onText), bit}};
    row.Configured = row.Current = configuredOn ? 1 : 0;
    return row;
}

// A row's file written or deleted at once, on the frame loop's thread: one
// small file per change, made while the player is in the menu. (Not on a
// detached thread: libnx has no thread detach, std::thread::detach throws on
// the Switch and ended the program at the first change.)
void WriteSettingFile(const std::string& path, const std::optional<std::string>& text) {
    if (text.has_value()) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << *text;
    } else {
        std::remove(path.c_str());
    }
}

struct ScriptStep {
    uint64_t Frame = 0;
    std::string Action;
};

struct GameFonts {
    ImFont* Title = nullptr; // MarioFont32: the game's big outlined letters
    ImFont* Text = nullptr;  // MessageFont18 (with the letters it lacks from MessageFont14)
    // The rows, values and button line: the console's own system font (on the
    // desktop a system font of the PC). The owner found the game's message
    // font hard to read in the menu (2026-12-06); the title stays the game's.
    // Null: the rows use Text, drawn twice for thicker strokes, as before.
    ImFont* Body = nullptr;
};

struct State {
    // NoteButtonHintButtons: the kinds held at the last sample and when each
    // was released.
    uint32_t HintHeld = 0;
    std::array<std::optional<std::chrono::steady_clock::time_point>, 4> HintReleased{};
    bool Initialised = false;
    Menu TheMenu;
    std::string ConfigDirectory; // empty: no writes (desktop without SM3DL_SETTINGS_MENU_CONFIG_DIR)
    std::vector<std::string> LogLines;
    std::vector<ScriptStep> Script;
    size_t ScriptIndex = 0;
    uint64_t HostFrame = 0;
    bool FpsCounter = false;
    bool GpuTime = false;
    bool ButtonHints = true;
    bool MotionControls = true;
    float CameraZoom = 1.0F;
    bool CameraPitch = true;
    bool InvertCameraX = false;
    bool InvertCameraY = false;
    float GyroSensitivity = 1.0F;
    bool InvertGyroX = false;
    bool InvertGyroY = false;
    CtrSm3dlCheatConfig Cheats{};
    int BottomScreenStyle = 0; // 0 = centred overlay, 1 = corner PiP
    bool PauseGame = true;
    bool MiiEditorRequested = false;
    double GpuMs = 0.0;
    std::chrono::steady_clock::time_point LastSample{};
    GameFonts Fonts;
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    std::unique_ptr<SwitchUpdaterUiController> Updater;
    std::thread UpdaterThread;
    // The updater's last status text written to the log (logs show what the menu showed: the end-to-end
    // emulator test of 2026-12-08 could not read a failed check's reason from the pictures).
    std::string UpdaterLoggedStatus;
    std::atomic<bool> UpdaterCancel{false};
    std::atomic<bool> BackgroundCheckRunning{false};
    bool UpdaterCancelWaitBRelease = false;
    std::atomic<bool> UpdaterRestartRequested{false};
    std::optional<std::chrono::steady_clock::time_point> UpdaterAutoRestartAt;
    std::mutex ToastMutex;
    std::string UpdateToastText;
    std::optional<std::chrono::steady_clock::time_point> UpdateToastStarted;
    std::string SelfNroPath =
        StarboardCtr::GetTitleHooks().Identity.SwitchDefaultNroPath();
#endif
};

#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
void JoinUpdaterThread(State& state) {
    if (state.UpdaterThread.joinable()) {
        state.UpdaterThread.join();
    }
}

std::string TrimLine(std::string text) {
    while (!text.empty() &&
           (text.back() == '\n' || text.back() == '\r' || text.back() == ' ' || text.back() == '\t')) {
        text.pop_back();
    }
    size_t start = 0U;
    while (start < text.size() && (text[start] == ' ' || text[start] == '\t')) {
        ++start;
    }
    if (start > 0U) {
        text.erase(0U, start);
    }
    return text;
}
#endif

// Never destroyed (used until the process ends).
State& Get() {
    static State* state = new State;
    return *state;
}

std::vector<ScriptStep> ParseScript(const std::string& text) {
    std::vector<ScriptStep> steps;
    std::stringstream in(text);
    std::string item;
    while (std::getline(in, item, ',')) {
        const size_t colon = item.find(':');
        if (colon == std::string::npos) continue;
        ScriptStep step;
        step.Frame = std::strtoull(item.substr(0, colon).c_str(), nullptr, 10);
        step.Action = item.substr(colon + 1);
        while (!step.Action.empty() && (step.Action.back() == '\n' || step.Action.back() == '\r' ||
                                        step.Action.back() == ' ')) {
            step.Action.pop_back();
        }
        steps.push_back(step);
    }
    std::stable_sort(steps.begin(), steps.end(),
                     [](const ScriptStep& a, const ScriptStep& b) { return a.Frame < b.Frame; });
    return steps;
}

std::vector<Value> BuildMiiRowValues(int* outCurrent) {
    std::vector<Value> values;
    const auto entries = StarboardCtr::MiiBridge::Entries();
    if (entries.empty()) {
        values.push_back({"Default", std::nullopt, 0U});
        if (outCurrent != nullptr) *outCurrent = 0;
        return values;
    }
    values.reserve(entries.size());
    for (const auto& entry : entries) {
        std::string label = entry.DisplayName;
        if (label.size() > 14U) {
            label.resize(13U);
            label.push_back('.');
        }
        values.push_back({std::move(label), entry.StableId, 0U});
    }
    const size_t active = StarboardCtr::MiiBridge::ActiveIndex();
    if (outCurrent != nullptr) {
        *outCurrent = active < values.size() ? static_cast<int>(active) : 0;
    }
    return values;
}

std::vector<Row> MakeRows() {
    std::vector<Row> rows;
    rows.push_back(OnOff("fps_counter", "Show FPS", Applies::Now,
                         ReadSetting("fps_counter", "SM3DL_FPS_COUNTER").has_value(), 0U));
    {
        // A file starting with 0 is off too (a staged file can turn off one
        // the menu wrote before the row was taken out of the list).
        const auto text = ReadSetting("gpu_time_overlay", "SM3DL_GPU_TIME_OVERLAY");
        rows.push_back(OnOff("gpu_time_overlay", "Show GPU time", Applies::Now,
                             text.has_value() && (text->empty() || (*text)[0] != '0'), 0U));
    }
    {
        // On by default: no file = on, 0 = off.
        const auto text = ReadSetting("button_hints", "SM3DL_BUTTON_HINTS");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("button_hints", "Button hints", Applies::Now, on, 0U, std::string("0")));
    }
    {
        // Built-in 2D UI & artwork upscaling (on by default: no file = on, 0 = off;
        // skipped automatically per texture whenever a custom HD pack replaces it).
        const auto text = ReadSetting("ui_upscale", "SM3DL_UI_UPSCALE");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("ui_upscale", "UI upscaling", Applies::Now, on, Ab::kUiUpscale, std::string("0")));
    }
    {
        // Lightweight scanout FXAA edge smoothing (off by default: no file = off, 1 = on).
        rows.push_back(OnOff("fxaa", "Smooth edges (FXAA)", Applies::Now,
                             OnUnlessZero(ReadSetting("fxaa", "SM3DL_FXAA")), Ab::kFxaa));
    }
    {
        // Live toggle for user-installed Azahar/Citra HD texture packs in textures/
        // (on by default when a pack is installed; displays "none" when no pack is found).
        const auto text = ReadSetting("hd_textures", "SM3DL_HD_TEXTURES");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("hd_textures", "HD texture packs", Applies::Now, on, Ab::kHdTextures, std::string("0")));
    }
    {
        // On by default: no file = on, 0 = off.
        const auto text = ReadSetting("motion_controls", "SM3DL_MOTION_CONTROLS");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("motion_controls", "Motion controls", Applies::Now, on, 0U, std::string("0")));
    }
    {
        // Course 3D camera zoom: closer (1.15x) / normal (1.0x, default) / wider (0.88x) / wide (0.78x).
        Row row;
        row.Key = row.File = "camera_zoom";
        row.Label = "Camera zoom";
        row.When = Applies::Now;
        row.Values = {
            {"closer", std::string("closer"), 0U},
            {"normal", std::nullopt, 0U},
            {"wider", std::string("wider"), 0U},
            {"wide", std::string("wide"), 0U},
        };
        const auto text = ReadSetting("camera_zoom", "SM3DL_CAMERA_ZOOM");
        int value = 1;
        if (text.has_value() && !text->empty()) {
            const char c = (*text)[0];
            if (c == 'c' || c == 'C' || c == '0') {
                value = 0;
            } else if (*text == "wider" || *text == "WIDER" || c == '2') {
                value = 2;
            } else if (*text == "wide" || *text == "WIDE" || c == '3') {
                value = 3;
            }
        }
        row.Configured = row.Current = value;
        rows.push_back(std::move(row));
    }
    {
        // Right-stick vertical camera tilt in courses (on by default; neutral when stick untouched).
        const auto text = ReadSetting("camera_pitch", "SM3DL_CAMERA_PITCH");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("camera_pitch", "Right-stick tilt", Applies::Now, on, 0U, std::string("0")));
    }
    {
        // Invert right-stick camera axes: off / X / Y / both.
        Row row;
        row.Key = row.File = "invert_camera";
        row.Label = "Invert camera";
        row.When = Applies::Now;
        row.Values = {
            {"off", std::nullopt, 0U},
            {"X", std::string("x"), 0U},
            {"Y", std::string("y"), 0U},
            {"both", std::string("both"), 0U},
        };
        const auto text = ReadSetting("invert_camera", "SM3DL_INVERT_CAMERA");
        int value = 0;
        if (text.has_value() && !text->empty()) {
            const char c = (*text)[0];
            if (c == 'x' || c == 'X' || c == '1') value = 1;
            else if (c == 'y' || c == 'Y' || c == '2') value = 2;
            else if (c == 'b' || c == 'B' || c == '3') value = 3;
        }
        row.Configured = row.Current = value;
        rows.push_back(std::move(row));
    }
    {
        // Six-axis gyroscope aiming sensitivity: low (0.65x) / normal (1.0x) / high (1.45x).
        Row row;
        row.Key = row.File = "gyro_sensitivity";
        row.Label = "Gyro sensitivity";
        row.When = Applies::Now;
        row.Values = {
            {"low", std::string("low"), 0U},
            {"normal", std::nullopt, 0U},
            {"high", std::string("high"), 0U},
        };
        const auto text = ReadSetting("gyro_sensitivity", "SM3DL_GYRO_SENSITIVITY");
        int value = 1;
        if (text.has_value() && !text->empty()) {
            const char c = (*text)[0];
            if (c == 'l' || c == 'L' || c == '0') value = 0;
            else if (c == 'h' || c == 'H' || c == '2') value = 2;
        }
        row.Configured = row.Current = value;
        rows.push_back(std::move(row));
    }
    {
        // Invert six-axis gyroscope axes: off / X / Y / both.
        Row row;
        row.Key = row.File = "invert_gyro";
        row.Label = "Invert gyro";
        row.When = Applies::Now;
        row.Values = {
            {"off", std::nullopt, 0U},
            {"X", std::string("x"), 0U},
            {"Y", std::string("y"), 0U},
            {"both", std::string("both"), 0U},
        };
        const auto text = ReadSetting("invert_gyro", "SM3DL_INVERT_GYRO");
        int value = 0;
        if (text.has_value() && !text->empty()) {
            const char c = (*text)[0];
            if (c == 'x' || c == 'X' || c == '1') value = 1;
            else if (c == 'y' || c == 'Y' || c == '2') value = 2;
            else if (c == 'b' || c == 'B' || c == '3') value = 3;
        }
        row.Configured = row.Current = value;
        rows.push_back(std::move(row));
    }
    if (StarboardCtr::GetTitleHooks().EnableSm3dlCheats) {
        rows.push_back(OnOff("cheat_inf_lives", "Infinite lives", Applies::Now,
                             OnUnlessZero(ReadSetting("cheat_inf_lives", "SM3DL_CHEAT_INF_LIVES")), 0U));
        rows.push_back(OnOff("cheat_freeze_timer", "Freeze timer", Applies::Now,
                             OnUnlessZero(ReadSetting("cheat_freeze_timer", "SM3DL_CHEAT_FREEZE_TIMER")), 0U));
        rows.push_back(OnOff("cheat_inf_coins", "Infinite coins", Applies::Now,
                             OnUnlessZero(ReadSetting("cheat_inf_coins", "SM3DL_CHEAT_INF_COINS")), 0U));
        {
            Row row;
            row.Key = row.File = "cheat_reserve_item";
            row.Label = "Reserve item";
            row.When = Applies::Now;
            row.Values = {
                {"off", std::nullopt, 0U},
                {"Mushroom", std::string("1"), 0U},
                {"Fire Flower", std::string("2"), 0U},
                {"Super Leaf", std::string("3"), 0U},
                {"Statue Leaf", std::string("4"), 0U},
                {"Boomerang", std::string("5"), 0U},
            };
            const auto text = ReadSetting("cheat_reserve_item", "SM3DL_CHEAT_RESERVE_ITEM");
            int value = 0;
            if (text.has_value() && !text->empty()) {
                const long parsed = std::strtol(text->c_str(), nullptr, 10);
                if (parsed >= 1L && parsed <= 5L) value = static_cast<int>(parsed);
            }
            row.Configured = row.Current = value;
            rows.push_back(std::move(row));
        }
    }
    {
        // Nintendo Switch HD Rumble intensity (config/rumble: off / light / normal / strong;
        // default normal with no file).
        Row row;
        row.Key = row.File = "rumble";
        row.Label = "HD Rumble";
        row.When = Applies::Now;
        row.Values = {
            {"off", std::string("0"), 0U},
            {"light", std::string("light"), 0U},
            {"normal", std::nullopt, 0U},
            {"strong", std::string("strong"), 0U},
        };
        const auto text = ReadSetting("rumble", "SM3DL_RUMBLE");
        const auto strength = text.has_value()
                                  ? StarboardCtr::ParseRumbleStrength(*text)
                                  : StarboardCtr::RumbleStrength::Normal;
        row.Configured = row.Current = static_cast<int>(strength);
        rows.push_back(std::move(row));
    }
    {
        // Bottom screen layout for dual-screen titles with CenteredOverlay:
        // - Titles with native LowerHudRegions: "HUD overlay" ("on" default / "off" clean 16:9).
        // - Other dual-screen titles: "Bottom screen" ("overlay" default / "corner" PiP).
        const auto& hooks = StarboardCtr::GetTitleHooks();
        const bool nativeHud =
            hooks.SelectProfile != nullptr && hooks.SelectProfile(std::nullopt).HasLowerHudRegions();
        Row row;
        row.Key = row.File = "bottom_screen_style";
        row.Label = nativeHud ? "HUD overlay" : "Bottom screen";
        row.When = Applies::Now;
        if (nativeHud) {
            row.Values = {{"on", std::nullopt, 0U}, {"off", std::string("off"), 0U}};
        } else {
            row.Values = {{"overlay", std::nullopt, 0U}, {"corner", std::string("corner"), 0U}};
        }
        const auto text = ReadSetting("bottom_screen_style", "SM3DL_BOTTOM_SCREEN_STYLE");
        int value = 0;
        if (text.has_value() && !text->empty()) {
            const char c = (*text)[0];
            if (nativeHud) {
                if ((c == 'o' || c == 'O') && text->size() >= 2U && ((*text)[1] == 'f' || (*text)[1] == 'F')) {
                    value = 1;
                } else if (c == '1' || c == 'h' || c == 'H' || c == 'c' || c == 'C') {
                    value = 1;
                }
            } else if (c == 'c' || c == 'C' || c == '1') {
                value = 1;
            }
        }
        row.Configured = row.Current = value;
        rows.push_back(std::move(row));
    }
    {
        // The fast pack is read when the file says so; the other pack is
        // read the first time the menu turns the mode (gfx_deko3d_shaders.cpp).
        const auto text = ReadSetting("shader_fast", "SM3DL_SHADER_FAST");
#if defined(__SWITCH__)
        // On by default since 2026-12-08: no file = on, 0 = off (as the fragment
        // emitter and the deko3d store read it).
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
#else
        const bool on = text.has_value() && !text->empty() && (*text)[0] == '1';
#endif
        rows.push_back(OnOff("shader_fast", "Fast shaders", Applies::Now, on, Ab::kShader, std::string("0")));
    }
    rows.push_back(OnOff("sky_last", "Sky after solid ground", Applies::Now,
                         OnUnlessZero(ReadSetting("sky_last", "SM3DL_SKY_LAST")), Ab::kSkyLast));
    {
        // off / on (half-step lead: half a step sooner, nothing extrapolated) / full (1).
        Row row;
        row.Key = row.File = "fps60_lead";
        row.Label = "Shorter input delay";
        row.When = Applies::Now;
        // Half-step lead ("on") is the default: "off" writes 0, "on" removes the file.
        row.Values = {{"off", std::string("0"), 0U}, {"on", std::nullopt, Ab::kHalfLead}, {"full", std::string("1"), Ab::kLead}};
        const auto text = ReadSetting("fps60_lead", "SM3DL_FPS60_LEAD");
        int value = 1;
        if (text.has_value()) {
            const char first = text->empty() ? '1' : (*text)[0];
            value = first == 'h' || first == 'H' ? 1 : first == '0' ? 0 : 2;
#if !defined(__SWITCH__)
            if (text->empty()) value = 1;   // desktop: an empty variable is the default
            if (first != '1' && value == 2) value = 0;  // desktop: only 0, 1 or h
#endif
        }
        row.Configured = row.Current = value;
        rows.push_back(std::move(row));
    }
    rows.push_back(OnOff("input_frame_delay", "Read input later", Applies::Now,
                         OnUnlessZero(ReadSetting("input_frame_delay", "SM3DL_INPUT_FRAME_DELAY")),
                         Ab::kFrameDelay));
    {
        // No file = auto since 2026-11-29 (the console keeps the pass where it
        // measures it faster): auto removes the file. The row sets the mode
        // itself (three values; the cycle bit only turns it around).
        Row row;
        row.Key = row.File = "depth_prepass";
        row.Label = "Depth-only pass first";
        row.When = Applies::Now;
        row.Values = {{"auto", std::nullopt, 0U}, {"off", std::string("0"), 0U}, {"on", std::string("1"), 0U}};
        row.Configured = row.Current = std::clamp(Sm3dlPicaConfiguredDepthPrepassMenuValue(), 0, 2);
        rows.push_back(std::move(row));
    }
    rows.push_back(OnOff("deko3d_alpha_zero_drop", "Skip see-through pixels", Applies::Now,
                         OnUnlessZero(ReadSetting("deko3d_alpha_zero_drop", "SM3DL_GL_ALPHA_ZERO_DROP")),
                         Ab::kAlphaZero));
    {
        Row row;
        row.Key = row.File = "interp_weak_pairs";
        row.Label = "In-between picture rule";
        row.When = Applies::Now;
        row.Values = {{"0 old", std::string("0"), 0U}, {"1 new", std::string("1"), 0U}, {"2 strict", std::string("2"), 0U}};
        row.Configured = row.Current = std::clamp(Sm3dlPicaVisualConfiguredWeakPairPolicy(), 0, 2);
        rows.push_back(std::move(row));
    }
    {
        const auto text = ReadSetting("interp_stencil", "SM3DL_INTERP_STENCIL");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("interp_stencil", "Blend shadows", Applies::Now, on, Ab::kStencil, std::string("0")));
    }
    rows.push_back(OnOff("interp_particles", "Blend matching particles", Applies::Now,
                         OnUnlessZero(ReadSetting("interp_particles", "SM3DL_INTERP_PARTICLES")),
                         Ab::kParticles));
    {
        // On by default since 2026-11-29 night: no file = on, 0 = off.
        const auto text = ReadSetting("interp_flat", "SM3DL_INTERP_FLAT");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("interp_flat", "Smooth menus and HUD", Applies::Now, on, Ab::kFlat, std::string("0")));
    }
    {
        // B37: the face fix (bone palettes of the in-between pictures blended
        // as whole turns). On unless its file starts with 0, as in
        // RigidMatrixBlendConfigured (built in since 2026-12-06).
        const auto text = ReadSetting("interp_rigid", "SM3DL_INTERP_RIGID");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        // "off" writes 0: with the file deleted the fix is on (the default), so the row
        // could not turn it off for the next start (2026-12-08 fix).
        rows.push_back(OnOff("interp_rigid", "Face fix when turning", Applies::Now, on, Ab::kRigid,
                             std::string("0")));
    }
    {
        // B42: the texture scroll of the in-between pictures unwrapped (the
        // World 6-1 waterfall). On unless its file starts with '0' (staged at
        // 0 until the owner compares the waterfall with it on and off).
        const auto text = ReadSetting("interp_tex_unwrap", "SM3DL_INTERP_TEX_UNWRAP");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("interp_tex_unwrap", "Waterfall fix", Applies::Now, on, Ab::kTexUnwrap,
                             std::string("0")));
    }
    {
        Row row;
        row.Key = row.File = "title_parallax";
        row.Label = "Title 3D parallax";
        row.When = Applies::NextStart;
        row.Values = {{"off", std::nullopt, 0U},
                      {"right stick", std::string("stick"), 0U},
                      {"gentle sway", std::string("sway"), 0U}};
        const auto text = ReadSetting("title_parallax", "SM3DL_TITLE_PARALLAX");
        const auto cfg = text.has_value() ? ParseCtrTitleParallaxConfig(*text) : CtrTitleParallaxConfig{};
        row.Configured = row.Current = cfg.Mode == CtrTitleParallaxMode::RightStick ? 1
                                     : cfg.Mode == CtrTitleParallaxMode::Sway ? 2
                                                                              : 0;
        rows.push_back(std::move(row));
    }
    {
        Row row;
        row.Key = row.File = "single_screen_clip";
        row.Label = "Clip of lower-screen parts";
        row.When = Applies::Now;
        row.Values = {{"off", std::string("0"), 0U},
                      {"on", std::nullopt, Ab::kClip},
                      {"tight", std::string("2"), Ab::kClip | Ab::kTightClip}};
        const auto text = ReadSetting("single_screen_clip", "SM3DL_SINGLE_SCREEN_CLIP");
        int value = 1;
        if (text.has_value() && !text->empty()) value = (*text)[0] == '0' ? 0 : (*text)[0] == '2' ? 2 : 1;
        row.Configured = row.Current = value;
        rows.push_back(std::move(row));
    }
    {
        // On by default since 2026-11-29: no file = on, 0 = off.
        const auto text = ReadSetting("gx_hold_early", "SM3DL_GX_HOLD_EARLY");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("gx_hold_early", "Short worker pause after wipes", Applies::Now, on, Ab::kGxHold,
                             std::string("0")));
    }
    rows.push_back(OnOff("deko3d_fb_compression", "Picture compression", Applies::Now,
                         OnUnlessZero(ReadSetting("deko3d_fb_compression", nullptr)), Ab::kFbCompression));
    // config/deko3d_early_submit (off): the scene goes to the GPU in parts
    // while the render thread records the rest, so the GPU starts a picture
    // several milliseconds sooner (gfx_deko3d_pica_plan.h). Listed: it is off
    // and has not run on a console.
    {
        // Read as the backend reads it (" 0" is off, "0abc" is on with the
        // default part size).
        const auto text = ReadSetting("deko3d_early_submit", nullptr);
        const bool on =
            Fast::Deko3d::ParseEarlySubmitDraws(text.has_value(), text.has_value() ? *text : std::string()) != 0U;
        rows.push_back(OnOff("deko3d_early_submit", "Send work to the GPU sooner", Applies::Now, on, Ab::kEarlySubmit));
    }
    {
        // config/audio_volume: master output volume (0..100 in 10% steps;
        // 100% is the default with no file).
        Row row;
        row.Key = row.File = "audio_volume";
        row.Label = "Volume";
        row.When = Applies::Now;
        row.Values = {
            {"off", std::string("0"), 0U},   {"10%", std::string("10"), 0U},
            {"20%", std::string("20"), 0U},  {"30%", std::string("30"), 0U},
            {"40%", std::string("40"), 0U},  {"50%", std::string("50"), 0U},
            {"60%", std::string("60"), 0U},  {"70%", std::string("70"), 0U},
            {"80%", std::string("80"), 0U},  {"90%", std::string("90"), 0U},
            {"100%", std::nullopt, 0U},
        };
        const auto text = ReadSetting("audio_volume", "SM3DL_AUDIO_VOLUME");
        int value = 10;
        if (text.has_value() && !text->empty()) {
            char* end = nullptr;
            const long parsed = std::strtol(text->c_str(), &end, 10);
            if (end != text->c_str()) {
                const long clamped = std::clamp<long>(parsed, 0L, 100L);
                value = static_cast<int>((clamped + 5L) / 10L);
            }
        }
        row.Configured = row.Current = value;
        rows.push_back(std::move(row));
    }
    {
        // config/audio_target_frames: frames the sound queue is held at
        // (48 kHz). Shorter (2048 frames = ~42.7 ms) is the default on Switch;
        // normal (4800 frames = 100 ms) adds extra headroom for slow cards.
        Row row;
        row.Key = row.File = "audio_target_frames";
        row.Label = "Sound delay";
        row.When = Applies::Now;
        row.Values = {{"normal", std::string("4800"), 0U}, {"shorter", std::nullopt, 0U},
                      {"shortest", std::string("1280"), 0U}};
        const auto text = ReadSetting("audio_target_frames", "SM3DL_AUDIO_TARGET_FRAMES");
        int value = 1;
        if (text.has_value()) {
            const long frames = std::strtol(text->c_str(), nullptr, 10);
            if (frames >= 512 && frames <= 1664) value = 2;
            else if (frames > 3072) value = 0;
            else value = 1;
        }
        row.Configured = row.Current = value;
        rows.push_back(std::move(row));
    }
    {
        // On without the file since 2026-12-08 (B56, as sm3dl_native_game.cpp reads it); 0 = off.
        const auto text = ReadSetting("fps60", nullptr);
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("fps60", "Force 60 FPS", Applies::NextStart, on, 0U, std::string("0")));
    }
    // config/dynamic_resolution (off): the scene is drawn up to three steps
    // of 0.25 smaller while a pair of pictures runs over budget (World 3-2
    // docked: 16-18 ms of GPU per picture in the fourth run), and back at the
    // configured scale when it fits (sm3dl_native_dynamic_resolution.h). A
    // trade-off of sharpness for steady 60 pictures; an empty file means the
    // default lowest scale.
    // config/gl_etc2 (off): ETC1 textures uploaded compressed (ETC2) instead
    // of decoded to RGBA8 (deko3d and OpenGL): an eighth of the texture bytes
    // the GPU reads. Not judged on a console yet.
    rows.push_back(OnOff("gl_etc2", "Compressed textures", Applies::NextStart,
                         [] {
                             const auto text = ReadSetting("gl_etc2", "SM3DL_GL_ETC2");
                             return text.has_value() && !text->empty() && (*text)[0] == '1';
                         }(),
                         0U));
    rows.push_back(OnOff("dynamic_resolution", "Lower resolution when slow", Applies::NextStart,
                         ReadSetting("dynamic_resolution", "SM3DL_DYNAMIC_RESOLUTION").has_value(), 0U,
                         std::nullopt, std::string()));
    // config/interp_scale (off): an in-between picture that would not fit on
    // the GPU at full size is drawn at scale 3.75 (900 lines) instead of being
    // dropped (the step picture shown twice); the step pictures stay at the
    // configured scale. 3.75 lies between the handheld (3) and docked (4.5)
    // scales, so it only acts docked; on-demand mode (only when the full
    // in-between picture does not fit). In the owner's docked run9, World
    // 6-1's bridge with the big jumping fish dropped 30 of 75 in-between
    // pictures in one window. Read at start (sm3dl_native_interpolation_pacing.h).
    rows.push_back(OnOff("interp_scale", "Keep 60 when the GPU is busy", Applies::NextStart,
                         [] {
                             const auto text = ReadSetting("interp_scale", "SM3DL_INTERP_SCALE");
                             return text.has_value() && !text->empty() && (*text)[0] != '0';
                         }(),
                         0U, std::nullopt, std::string("3.75")));
    {
        const auto text = ReadSetting("ab_cycle", "SM3DL_AB_CYCLE");
        rows.push_back(OnOff("ab_cycle", "Comparison cycle", Applies::NextStart, text.has_value(), 0U,
                             std::nullopt, text.has_value() && !text->empty() ? *text : std::string("8")));
    }
    {
        Row row;
        row.Key = row.File = "mii";
        row.Label = "Active Mii";
        row.When = Applies::NextStart;
        int current = 0;
        row.Values = BuildMiiRowValues(&current);
        row.Configured = row.Current = current;
        rows.push_back(std::move(row));
    }
#if defined(__SWITCH__)
    {
        Row row;
        row.Key = "edit_miis";
        row.Label = "Switch Mii Editor";
        row.When = Applies::Now;
        row.Values = {{"open", std::nullopt, 0U}};
        rows.push_back(std::move(row));
    }
#endif
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    {
        // Default on: checks GitHub Releases silently in the background on launch
        // and shows a small notification if a newer version is available.
        const auto text = ReadSetting("auto_update_check", nullptr);
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("auto_update_check", "Check for updates on launch", Applies::NextStart,
                             on, 0U, std::string("0")));
    }
    {
        Row row;
        row.Key = "check_updates";
        row.Label = "Update game";
        row.When = Applies::Now;
        row.Values = {{"update", std::nullopt, 0U}};
        rows.push_back(std::move(row));
    }
#endif
    // Categorised player-facing menu: Display, Controls, Audio, System.
    // Every remaining developer/A-B row sits under Advanced (hidden unless
    // config/settings_menu_all is present).
    const auto& titleHooks = StarboardCtr::GetTitleHooks();
    const bool native60 = titleHooks.Native60Hz;
    const bool hasRumble = !titleHooks.DspHaptics.empty();
    const bool showMii = titleHooks.ShowMiiSettings;
    const bool singleScreen =
        titleHooks.SelectProfile != nullptr && titleHooks.SelectProfile(std::nullopt).SingleScreen;

    struct MenuPlacement {
        std::string_view Key;
        const char* Category;
        const char* Description;
    };
    std::vector<MenuPlacement> placements;
    // --- Display ---
    if (!native60) {
        placements.push_back({"fps60", "Display", "Smooth 60 FPS frame interpolation on stock clocks (takes effect next start)"});
        placements.push_back({"dynamic_resolution", "Display", "Lowers internal resolution slightly in heavy scenes to hold 60 FPS (next start)"});
    }
    placements.push_back({"fxaa", "Display", "Lightweight post-process anti-aliasing for smoother 3D edges"});
    placements.push_back({"ui_upscale", "Display", "Built-in edge-directed upscaling for 2D menus and HUD (auto-skipped per HD texture)"});
    placements.push_back({"hd_textures", "Display", ""});
    if (native60) {
        placements.push_back({"bottom_screen_style", "Display", "Controls how the 3DS lower screen HUD or panel is presented"});
    }
    placements.push_back({"fps_counter", "Display", "Shows a live frames-per-second counter in the corner of the screen"});

    // --- Controls ---
    if (hasRumble) {
        placements.push_back({"rumble", "Controls", "Nintendo Switch HD Rumble strength (use Left/Right or A to test)"});
    }
    if (singleScreen) {
        placements.push_back({"camera_zoom", "Controls", "Adjusts 3D course camera framing (closer, normal, wider, or wide)"});
        placements.push_back({"camera_pitch", "Controls", "Tilts the course camera vertically when pushing the right stick up or down"});
        placements.push_back({"invert_camera", "Controls", "Inverts right-stick camera look axes (off, X, Y, or both)"});
    }
    placements.push_back({"motion_controls", "Controls", "Nintendo Switch six-axis gyroscope and accelerometer aiming"});
    placements.push_back({"gyro_sensitivity", "Controls", "Scales six-axis gyroscope aiming speed (low, normal, or high)"});
    placements.push_back({"invert_gyro", "Controls", "Inverts six-axis gyroscope aiming axes (off, X, Y, or both)"});
    if (!native60) {
        placements.push_back({"fps60_lead", "Controls", "Reduces controller input latency during 60 FPS frame interpolation"});
    }
    if (singleScreen) {
        placements.push_back({"button_hints", "Controls", "Shows Switch button prompts on single-screen HUD shortcuts"});
    }

    // --- Audio ---
    placements.push_back({"audio_volume", "Audio", "Master game audio output volume (nudge with Left/Right)"});
    placements.push_back({"audio_target_frames", "Audio", "Audio buffer latency (choose normal if you ever hear crackles)"});

    // --- Cheats (opt-in per title; every row defaults to off) ---
    if (titleHooks.EnableSm3dlCheats) {
        placements.push_back({"cheat_inf_lives", "Cheats", "Optional: keeps your life counter at 99 or higher (off by default)"});
        placements.push_back({"cheat_freeze_timer", "Cheats", "Optional: stops the course countdown clock from ticking down (off by default)"});
        placements.push_back({"cheat_inf_coins", "Cheats", "Optional: keeps your coin counter at 99 while playing (off by default)"});
        placements.push_back({"cheat_reserve_item", "Cheats", "Optional: sets the reserve item box for courses (off by default)"});
    }

    // --- System ---
    if (showMii) {
        placements.push_back({"mii", "System", ""});
#if defined(__SWITCH__)
        placements.push_back({"edit_miis", "System", "Opens the Nintendo Switch Mii Editor offline, then refreshes your Mii list"});
#endif
    }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    placements.push_back({"auto_update_check", "System", "Checks GitHub Releases silently on launch and notifies you of new versions"});
    placements.push_back({"check_updates", "System", "Checks for, downloads, and installs updates directly on the Switch"});
#endif

    const bool listAll = ReadSetting("settings_menu_all", "SM3DL_SETTINGS_MENU_ALL").has_value();
    std::vector<Row> ordered;
    ordered.reserve(rows.size());
    std::vector<bool> taken(rows.size(), false);
    for (const auto& place : placements) {
        for (size_t index = 0; index < rows.size(); ++index) {
            if (taken[index] || rows[index].Key != place.Key) continue;
            taken[index] = true;
            rows[index].Category = place.Category;
            if (place.Description != nullptr && place.Description[0] != '\0') {
                rows[index].Description = place.Description;
            }
            ordered.push_back(std::move(rows[index]));
        }
    }
    for (size_t index = 0; index < rows.size(); ++index) {
        if (taken[index]) continue;
        rows[index].Hidden = !listAll;
        rows[index].Category = "Advanced";
        ordered.push_back(std::move(rows[index]));
    }
    return ordered;
}

// --- The game's fonts in ImGui's atlas -------------------------------------

struct PendingGlyph {
    int RectId = -1;
    uint32_t Width = 0;
    uint32_t Height = 0;
    std::vector<uint8_t> La;
};

// A glyph of another font scaled to `scale` (bilinear), for letters the
// first font lacks.
CtrFontGlyph Scaled(const CtrFontGlyph& glyph, float scale) {
    CtrFontGlyph out;
    out.Code = glyph.Code;
    out.Left = static_cast<int>(std::lround(glyph.Left * scale));
    out.Width = std::max<uint32_t>(1U, static_cast<uint32_t>(std::lround(glyph.Width * scale)));
    out.Height = std::max<uint32_t>(1U, static_cast<uint32_t>(std::lround(glyph.Height * scale)));
    out.Advance = static_cast<uint32_t>(std::lround(glyph.Advance * scale));
    out.La.assign(size_t{out.Width} * out.Height * 2U, 0U);
    // A glyph without pixels (a space: width 0) stays transparent; the
    // sampling below reads glyph.La and needs at least one pixel.
    if (glyph.Width == 0U || glyph.Height == 0U || glyph.La.size() < size_t{glyph.Width} * glyph.Height * 2U) {
        return out;
    }
    for (uint32_t y = 0; y < out.Height; ++y) {
        for (uint32_t x = 0; x < out.Width; ++x) {
            const float sx = std::clamp((x + 0.5F) / scale - 0.5F, 0.0F, static_cast<float>(glyph.Width - 1U));
            const float sy = std::clamp((y + 0.5F) / scale - 0.5F, 0.0F, static_cast<float>(glyph.Height - 1U));
            const uint32_t x0 = static_cast<uint32_t>(sx);
            const uint32_t y0 = static_cast<uint32_t>(sy);
            const uint32_t x1 = std::min(x0 + 1U, glyph.Width - 1U);
            const uint32_t y1 = std::min(y0 + 1U, glyph.Height - 1U);
            const float fx = sx - static_cast<float>(x0);
            const float fy = sy - static_cast<float>(y0);
            for (uint32_t c = 0; c < 2U; ++c) {
                const auto at = [&](uint32_t px, uint32_t py) {
                    return static_cast<float>(glyph.La[(size_t{py} * glyph.Width + px) * 2U + c]);
                };
                const float top = at(x0, y0) * (1.0F - fx) + at(x1, y0) * fx;
                const float bottom = at(x0, y1) * (1.0F - fx) + at(x1, y1) * fx;
                out.La[(size_t{y} * out.Width + x) * 2U + c] =
                    static_cast<uint8_t>(std::clamp(top * (1.0F - fy) + bottom * fy + 0.5F, 0.0F, 255.0F));
            }
        }
    }
    return out;
}

ImFont* AddGameFont(const CtrFont& font, const CtrFont* fill, const char* name, std::vector<PendingGlyph>& pending,
                    std::vector<std::vector<ImWchar>>& fallbackRanges) {
    ImGuiIO& io = ImGui::GetIO();
    // Keep space plus any printable ASCII codepoints missing from both the
    // game font and its fill font (for example '%' in stripped BCFNTs) so
    // labels never degrade to '?' when the console system font is unavailable.
    std::vector<ImWchar> ranges;
    ranges.push_back(0x20);
    ranges.push_back(0x20);
    for (uint32_t code = 0x21; code < 0x7F; ++code) {
        if (font.Find(code) != nullptr) continue;
        if (fill != nullptr && fill->CellHeight != 0U && fill->Find(code) != nullptr) continue;
        ranges.push_back(static_cast<ImWchar>(code));
        ranges.push_back(static_cast<ImWchar>(code));
    }
    ranges.push_back(0);
    fallbackRanges.push_back(std::move(ranges));
    ImFontConfig config;
    config.SizePixels = static_cast<float>(font.CellHeight);
    config.GlyphRanges = fallbackRanges.back().data();
    config.OversampleH = config.OversampleV = 1;
    std::snprintf(config.Name, sizeof(config.Name), "%s", name);
    ImFont* imFont = io.Fonts->AddFontDefault(&config);
    const auto add = [&](const CtrFontGlyph& glyph) {
        if (glyph.Code > 0xFFFFU) return;
        PendingGlyph entry;
        entry.Width = std::max<uint32_t>(1U, glyph.Width);
        entry.Height = std::max<uint32_t>(1U, glyph.Height);
        entry.La = glyph.La;
        entry.La.resize(size_t{entry.Width} * entry.Height * 2U, 0U);
        entry.RectId = io.Fonts->AddCustomRectFontGlyph(imFont, static_cast<ImWchar>(glyph.Code),
                                                         static_cast<int>(entry.Width),
                                                         static_cast<int>(entry.Height),
                                                         static_cast<float>(glyph.Advance),
                                                         ImVec2(static_cast<float>(glyph.Left), 0.0F));
        pending.push_back(std::move(entry));
    };
    for (const auto& glyph : font.Glyphs) add(glyph);
    if (fill != nullptr && fill->CellHeight != 0U) {
        const float scale = static_cast<float>(font.CellHeight) / static_cast<float>(fill->CellHeight);
        for (uint32_t code = 0x20; code < 0x7F; ++code) {
            if (font.Find(code) != nullptr) continue;
            if (const auto* glyph = fill->Find(code); glyph != nullptr) add(Scaled(*glyph, scale));
        }
    }
    return imFont;
}

// The rows' font is baked at this size and drawn scaled (the rows are about
// 28 pixels high docked at 1080p and 19 in the hand at 720p).
constexpr float kBodyFontPixels = 36.0F;

// The body font's file, kept for the whole run: the atlas keeps a pointer to
// it (FontDataOwnedByAtlas = false).
std::vector<unsigned char>& BodyFontData() {
    static auto* data = new std::vector<unsigned char>;
    return *data;
}

// The console's shared system font (pl:u, Standard: the Latin letters of the
// system menus), read from the console at run time; on the desktop a system
// font of the PC (SM3DL_SETTINGS_MENU_FONT names another file). Null when
// there is none: the rows then keep the game's message font.
ImFont* AddSystemBodyFont() {
    auto& data = BodyFontData();
    const char* source = "none";
#if defined(__SWITCH__)
    // config/menu_system_font containing 0: the game's font (the emulator's
    // test runs set it: Ryujinx without the console's firmware ends at the
    // shared font request).
    bool wanted = true;
    const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
    if (std::FILE* file = std::fopen(titleId.SwitchConfigPath("menu_system_font").c_str(), "rb")) {
        wanted = std::fgetc(file) != '0';
        std::fclose(file);
    }
    if (wanted && R_SUCCEEDED(plInitialize(PlServiceType_User))) {
        PlFontData font{};
        if (R_SUCCEEDED(plGetSharedFontByType(&font, PlSharedFontType_Standard)) && font.address != nullptr &&
            font.size != 0U) {
            const auto* bytes = static_cast<const unsigned char*>(font.address);
            data.assign(bytes, bytes + font.size);
            source = "system";
        }
        plExit();
    }
    // Without the system font: a TTF file on the card, config/menu_font.ttf
    // (how the emulator's runs check this path; the console has the system font).
    if (data.empty()) {
        if (std::FILE* file = std::fopen(titleId.SwitchConfigPath("menu_font.ttf").c_str(), "rb")) {
            unsigned char buffer[16384];
            size_t got = 0;
            while ((got = std::fread(buffer, 1, sizeof(buffer), file)) > 0) data.insert(data.end(), buffer, buffer + got);
            std::fclose(file);
            if (!data.empty()) source = "config/menu_font.ttf";
        }
    }
#else
    const char* wantedText = std::getenv("SM3DL_MENU_SYSTEM_FONT");
    if (wantedText != nullptr && wantedText[0] == '0') {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU body font: off (the game's message font)\n");
        return nullptr;
    }
    const char* candidates[] = {std::getenv("SM3DL_SETTINGS_MENU_FONT"),
                                "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
                                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"};
    for (const char* candidate : candidates) {
        if (candidate == nullptr || candidate[0] == '\0') continue;
        std::ifstream in(candidate, std::ios::binary);
        if (!in) continue;
        data.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        if (!data.empty()) {
            source = candidate;
            break;
        }
    }
#endif
    if (data.empty()) {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU body font: none (the game's message font)\n");
        return nullptr;
    }
    ImFontConfig config;
    config.FontDataOwnedByAtlas = false;
    config.OversampleH = 2;
    config.OversampleV = 2;
    std::snprintf(config.Name, sizeof(config.Name), "%s", "MenuBody");
    ImFont* font = ImGui::GetIO().Fonts->AddFontFromMemoryTTF(data.data(), static_cast<int>(data.size()),
                                                              kBodyFontPixels, &config);
    std::fprintf(stderr, "SM3DL_SETTINGS_MENU body font: %s (%zu bytes)%s\n", source, data.size(),
                 font != nullptr ? "" : " not added");
    return font;
}

void LoadFonts(const std::filesystem::path& image, uint64_t offset, uint64_t size) {
    const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
    const std::vector<std::string_view> archives = titleId.GameFontArchives();
    if (archives.empty() || titleId.TitleFontName.empty() || titleId.TextFontName.empty()) {
        ImGuiIO& io = ImGui::GetIO();
        if (!io.Fonts->Locked) {
            Get().Fonts.Body = AddSystemBodyFont();
            io.Fonts->Build();
        }
        return;
    }
    const std::string titleFontName(titleId.TitleFontName);
    const std::string textFontName(titleId.TextFontName);
    const std::string smallFontName(titleId.SmallFontName);
    std::string error;
    // The first archive the RomFS has (the other releases keep the same fonts
    // under their own LocalizedData folder).
    std::string archive;
    std::optional<CtrFont> title;
    for (const std::string_view candidate : archives) {
        archive.assign(candidate);
        title = LoadCtrGameFont(image, offset, size, archive, titleFontName, &error);
        if (title.has_value()) {
            break;
        }
    }
    if (!title.has_value()) {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU font %s not loaded: %s\n", titleFontName.c_str(), error.c_str());
        return;
    }
    if (archive != titleId.GameFontArchive) {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU font archive %s\n", archive.c_str());
    }
    const auto text = LoadCtrGameFont(image, offset, size, archive, textFontName, &error);
    const auto small = smallFontName.empty()
                           ? std::optional<CtrFont>{}
                           : LoadCtrGameFont(image, offset, size, archive, smallFontName, &error);
    if (!text.has_value()) {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU font %s not loaded: %s\n", textFontName.c_str(), error.c_str());
        return;
    }
    ImGuiIO& io = ImGui::GetIO();
    if (io.Fonts->Locked) {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU fonts not added: atlas in use\n");
        return;
    }
    std::vector<PendingGlyph> pending;
    std::vector<std::vector<ImWchar>> fallbackRanges;
    fallbackRanges.reserve(2U);
    auto& fonts = Get().Fonts;
    fonts.Title = AddGameFont(*title, nullptr, "MarioFont32", pending, fallbackRanges);
    fonts.Text = AddGameFont(*text, small.has_value() ? &*small : nullptr, "MessageFont18", pending, fallbackRanges);
    fonts.Body = AddSystemBodyFont();
    if (!io.Fonts->Build()) {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU font atlas build failed\n");
        fonts = {};
        return;
    }
    unsigned char* pixels = nullptr;
    int atlasWidth = 0;
    int atlasHeight = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &atlasWidth, &atlasHeight);
    for (const auto& glyph : pending) {
        const ImFontAtlasCustomRect* rect = io.Fonts->GetCustomRectByIndex(glyph.RectId);
        if (rect == nullptr || !rect->IsPacked()) continue;
        for (uint32_t y = 0; y < glyph.Height; ++y) {
            for (uint32_t x = 0; x < glyph.Width; ++x) {
                const size_t source = (size_t{y} * glyph.Width + x) * 2U;
                unsigned char* target =
                    pixels + (static_cast<size_t>(rect->Y + y) * static_cast<size_t>(atlasWidth) + rect->X + x) * 4U;
                // Luminance as colour (the title font's black outline), alpha as alpha.
                target[0] = target[1] = target[2] = glyph.La[source];
                target[3] = glyph.La[source + 1U];
            }
        }
    }
    std::fprintf(stderr, "SM3DL_SETTINGS_MENU fonts title=%zu text=%zu glyphs body=%s, atlas %dx%d\n",
                 title->Glyphs.size(), text->Glyphs.size(), fonts.Body != nullptr ? "system" : "game", atlasWidth,
                 atlasHeight);
}

// --- Changes ---------------------------------------------------------------

void Apply(State& state, const Change& change) {
    const Row& row = state.TheMenu.Rows()[change.RowIndex];
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    if (row.Key == "check_updates") {
        if (state.Updater == nullptr) return;
        if (state.BackgroundCheckRunning.load(std::memory_order_acquire)) {
            state.UpdaterCancel.store(true, std::memory_order_release);
            JoinUpdaterThread(state);
        }
        SwitchReleaseManifest toInstall{};
        const SwitchUpdaterUiAction action = state.Updater->Activate(&toInstall);
        if (action == SwitchUpdaterUiAction::StartCheck) {
            JoinUpdaterThread(state);
            state.UpdaterCancel.store(false, std::memory_order_release);
            state.UpdaterAutoRestartAt.reset();
            const std::string url = state.Updater->ManifestUrl();
            const std::string nroPath = state.SelfNroPath;
            SwitchUpdaterUiController* controller = state.Updater.get();
            std::atomic<bool>* cancelFlag = &state.UpdaterCancel;
            try {
                state.UpdaterThread = std::thread([controller, url, nroPath, cancelFlag]() {
                    SwitchReleaseManifest fetched{};
                    std::string err;
                    const bool ok = FetchSwitchReleaseManifestHttps(url, fetched, &err, cancelFlag);
                    if (cancelFlag->load(std::memory_order_acquire) && !ok) {
                        controller->OnCancelled();
                        return;
                    }
                    controller->OnCheckCompleted(ok, fetched, err);
                    SwitchReleaseManifest autoInstall{};
                    if (controller->TryStartPendingDownload(&autoInstall)) {
                        const auto onProgress = [](uint64_t downloaded, uint64_t total, void* user) {
                            static_cast<SwitchUpdaterUiController*>(user)->OnDownloadProgress(downloaded, total);
                        };
                        std::string dlErr;
                        const bool dlOk = DownloadAndInstallSwitchUpdateHttps(
                            autoInstall, nroPath, onProgress, controller, &dlErr, cancelFlag);
                        if (cancelFlag->load(std::memory_order_acquire) && !dlOk) {
                            controller->OnCancelled();
                            return;
                        }
                        controller->OnInstallCompleted(dlOk, dlErr);
                    }
                });
                state.LogLines.push_back("check_updates=checking");
            } catch (const std::exception& ex) {
                controller->OnCheckCompleted(false, {}, std::string("could not start update thread: ") + ex.what());
                state.LogLines.push_back("check_updates=thread_error");
            } catch (...) {
                controller->OnCheckCompleted(false, {}, "could not start update thread");
                state.LogLines.push_back("check_updates=thread_error");
            }
        } else if (action == SwitchUpdaterUiAction::StartDownloadAndInstall) {
            JoinUpdaterThread(state);
            state.UpdaterCancel.store(false, std::memory_order_release);
            state.UpdaterAutoRestartAt.reset();
            const std::string nroPath = state.SelfNroPath;
            SwitchUpdaterUiController* controller = state.Updater.get();
            std::atomic<bool>* cancelFlag = &state.UpdaterCancel;
            try {
                state.UpdaterThread = std::thread([controller, toInstall, nroPath, cancelFlag]() {
                    const auto onProgress = [](uint64_t downloaded, uint64_t total, void* user) {
                        static_cast<SwitchUpdaterUiController*>(user)->OnDownloadProgress(downloaded, total);
                    };
                    std::string err;
                    const bool ok =
                        DownloadAndInstallSwitchUpdateHttps(toInstall, nroPath, onProgress, controller, &err, cancelFlag);
                    if (cancelFlag->load(std::memory_order_acquire) && !ok) {
                        controller->OnCancelled();
                        return;
                    }
                    controller->OnInstallCompleted(ok, err);
                });
                state.LogLines.push_back("check_updates=downloading_" + toInstall.Version);
            } catch (const std::exception& ex) {
                controller->OnInstallCompleted(false, std::string("could not start download thread: ") + ex.what());
                state.LogLines.push_back("check_updates=thread_error");
            } catch (...) {
                controller->OnInstallCompleted(false, "could not start download thread");
                state.LogLines.push_back("check_updates=thread_error");
            }
        } else if (action == SwitchUpdaterUiAction::RestartApp) {
            JoinUpdaterThread(state);
            state.UpdaterAutoRestartAt.reset();
            std::string err;
            if (ScheduleSwitchNroReload(state.SelfNroPath.c_str(), &err)) {
                state.UpdaterRestartRequested.store(true, std::memory_order_release);
                state.TheMenu.SetOpen(false);
                state.LogLines.push_back("check_updates=restart");
            } else {
                state.Updater->OnReloadUnavailable(err);
                state.LogLines.push_back("check_updates=manual_relaunch");
            }
        }
        return;
    }
#endif
    if (row.Key == "edit_miis") {
        state.MiiEditorRequested = true;
        state.LogLines.push_back("edit_miis=open");
        return;
    }
#if defined(__SWITCH__)
    if (row.Key == "hd_textures" && !Fast::Deko3d::HasInstalledTexturePack()) {
        // Keep the setting untouched until the player installs a texture pack.
        state.TheMenu.OverrideAtStart("hd_textures", row.Configured);
        return;
    }
#endif
    if (row.Key == "mii") {
        if (StarboardCtr::MiiBridge::HasBridgeMiis()) {
            StarboardCtr::MiiBridge::SelectByIndex(static_cast<size_t>(std::max(0, row.Current)));
            (void)StarboardCtr::MiiBridge::SyncKnownDatabaseFile();
        }
    }
    Ab::gState.MenuBits.store(state.TheMenu.MenuBits(), std::memory_order_relaxed);
    Ab::gState.MenuTouched.store(state.TheMenu.TouchedBits(), std::memory_order_relaxed);
    if (row.Key == "fps_counter") state.FpsCounter = row.Current == 1;
    if (row.Key == "gpu_time_overlay") state.GpuTime = row.Current == 1;
    if (row.Key == "button_hints") state.ButtonHints = row.Current == 1;
    if (row.Key == "motion_controls") state.MotionControls = row.Current == 1;
    if (row.Key == "camera_zoom") {
        constexpr std::array<float, 4> kZooms{1.15F, 1.0F, 0.88F, 0.78F};
        state.CameraZoom = kZooms[static_cast<size_t>(std::clamp(row.Current, 0, 3))];
    }
    if (row.Key == "camera_pitch") state.CameraPitch = row.Current == 1;
    if (row.Key == "invert_camera") {
        state.InvertCameraX = (row.Current == 1 || row.Current == 3);
        state.InvertCameraY = (row.Current == 2 || row.Current == 3);
    }
    if (row.Key == "gyro_sensitivity") {
        constexpr std::array<float, 3> kGyro{0.65F, 1.0F, 1.45F};
        state.GyroSensitivity = kGyro[static_cast<size_t>(std::clamp(row.Current, 0, 2))];
    }
    if (row.Key == "invert_gyro") {
        state.InvertGyroX = (row.Current == 1 || row.Current == 3);
        state.InvertGyroY = (row.Current == 2 || row.Current == 3);
    }
    if (row.Key == "cheat_inf_lives") state.Cheats.InfiniteLives = row.Current == 1;
    if (row.Key == "cheat_freeze_timer") state.Cheats.FreezeTimer = row.Current == 1;
    if (row.Key == "cheat_inf_coins") state.Cheats.InfiniteCoins = row.Current == 1;
    if (row.Key == "cheat_reserve_item") {
        state.Cheats.ReserveItem = static_cast<uint8_t>(std::clamp(row.Current, 0, 5));
    }
    if (row.Key == "rumble") {
        const auto strength = static_cast<StarboardCtr::RumbleStrength>(
            std::clamp(row.Current, 0, 3));
        StarboardCtr::HdRumble::SetStrength(strength);
        if (strength != StarboardCtr::RumbleStrength::Off) {
            StarboardCtr::HdRumble::TriggerPreset(
                StarboardCtr::HdRumblePreset::SettingsConfirm, 1.0F, 1.0F, true);
        }
    }
    if (row.Key == "bottom_screen_style") state.BottomScreenStyle = row.Current;
    if (row.Key == "interp_weak_pairs") SetSm3dlPicaVisualWeakPairPolicy(row.Current);
    if (row.Key == "depth_prepass") SetSm3dlPicaDepthPrepassMenuValue(row.Current);
    if (row.Key == "audio_volume") {
        SetHostAudioVolumePercent(row.Current * 10);
    }
    if (row.Key == "audio_target_frames") {
        SetHostAudioTargetFramesOverride(row.Current == 0   ? 4800
                                         : row.Current == 1 ? 2048
                                                            : 1280);
    }
    if (!state.ConfigDirectory.empty()) {
        WriteSettingFile(state.ConfigDirectory + row.File, state.TheMenu.FileText(change.RowIndex));
    }
    std::string value = row.Values[static_cast<size_t>(row.Current)].Name;
    std::replace(value.begin(), value.end(), ' ', '_');
    state.LogLines.push_back(row.Key + "=" + value);
}

// --- Drawing ---------------------------------------------------------------

float TextWidth(ImFont* font, float size, const char* text) {
    ImFont* used = font != nullptr ? font : ImGui::GetFont();
    return used->CalcTextSizeA(size, 1.0e9F, 0.0F, text).x;
}

void DrawText(ImDrawList* list, ImFont* font, float size, ImVec2 position, ImU32 colour, const char* text) {
    list->AddText(font != nullptr ? font : ImGui::GetFont(), size, position, colour, text);
}

// The message font's strokes are thin at the menu's sizes (the owner found
// them hard to read): drawn twice, the second copy shifted right by about
// a twentieth of the size, the strokes come out thicker.
void DrawBoldText(ImDrawList* list, ImFont* font, float size, ImVec2 position, ImU32 colour, const char* text) {
    const float shift = std::max(1.0F, std::round(size * 0.05F));
    DrawText(list, font, size, position, colour, text);
    DrawText(list, font, size, ImVec2(position.x + shift, position.y), colour, text);
}

// The rows' font: the system font when there is one, else the game's message
// font drawn twice (thicker strokes).
ImFont* BodyFont(const GameFonts& fonts) {
    return fonts.Body != nullptr ? fonts.Body : fonts.Text;
}

void DrawBodyText(ImDrawList* list, const GameFonts& fonts, float size, ImVec2 position, ImU32 colour,
                  const char* text) {
    if (fonts.Body != nullptr) {
        DrawText(list, fonts.Body, size, position, colour, text);
    } else if (StarboardCtr::GetTitleHooks().MenuTheme.BoldGameBodyFont) {
        DrawBoldText(list, fonts.Text, size, position, colour, text);
    } else {
        DrawText(list, fonts.Text, size, position, colour, text);
    }
}

void DrawButtonBadge(ImDrawList* list, const GameFonts& fonts, ImVec2 centre, float iconSize, const char* label) {
    list->AddCircleFilled(centre, iconSize * 0.46F, IM_COL32(24, 24, 24, 255), 32);
    list->AddCircleFilled(centre, iconSize * 0.40F, IM_COL32(255, 255, 255, 255), 32);
    const float glyphSize = iconSize * 0.62F;
    const float glyphWidth = TextWidth(BodyFont(fonts), glyphSize, label);
    DrawText(list, BodyFont(fonts), glyphSize,
             ImVec2(centre.x - glyphWidth * 0.5F, centre.y - glyphSize * 0.52F), IM_COL32(24, 24, 24, 255), label);
}

void DrawShoulderBadge(ImDrawList* list, const GameFonts& fonts, ImVec2 centre, float widthPx, float heightPx,
                       const char* label) {
    const float rx = widthPx * 0.5F;
    const float ry = heightPx * 0.5F;
    const float radius = ry * 0.72F;
    const ImVec2 outerMin(centre.x - rx, centre.y - ry);
    const ImVec2 outerMax(centre.x + rx, centre.y + ry);
    const float border = std::max(1.5F, heightPx * 0.08F);
    list->AddRectFilled(outerMin, outerMax, IM_COL32(24, 24, 24, 255), radius);
    list->AddRectFilled(ImVec2(outerMin.x + border, outerMin.y + border),
                        ImVec2(outerMax.x - border, outerMax.y - border),
                        IM_COL32(255, 255, 255, 255), std::max(1.0F, radius - border));
    const float glyphSize = heightPx * 0.64F;
    const float glyphWidth = TextWidth(BodyFont(fonts), glyphSize, label);
    DrawText(list, BodyFont(fonts), glyphSize,
             ImVec2(std::round(centre.x - glyphWidth * 0.5F), std::round(centre.y - glyphSize * 0.56F)),
             IM_COL32(24, 24, 24, 255), label);
}

constexpr ImU32 kWhite = IM_COL32(255, 255, 255, 255);

void DrawMenu(State& state, float width, float height) {
    const auto& theme = StarboardCtr::GetTitleHooks().MenuTheme;
    const ImU32 kDim = theme.Dim;
    const ImU32 kShadow = theme.Shadow;
    const ImU32 kRim = theme.Rim;
    const ImU32 kPanel = theme.Panel;
    const ImU32 kPanelLight = theme.PanelLight;
    const ImU32 kButton = theme.Button;
    const ImU32 kButtonSelected = theme.ButtonSelected;
    const ImU32 kSelectRim = theme.SelectRim;
    const ImU32 kTitleText = theme.TitleText;
    const ImU32 kText = theme.Text;
    const ImU32 kSelectedText = theme.SelectedText;
    const ImU32 kNoteText = theme.NoteText;
    const ImU32 kOn = theme.AccentOn;
    const ImU32 kOff = theme.AccentOff;
    const ImU32 kOther = theme.AccentOther;
    const ImU32 kTabInactive = theme.TabInactive;
    const ImU32 kTabInactiveText = theme.TabInactiveText;
    const ImU32 kDivider = theme.Divider;

    ImDrawList* list = ImGui::GetForegroundDrawList();
    const auto& rows = state.TheMenu.Rows();
    const auto& categories = state.TheMenu.Categories();
    const bool hasTabs = categories.size() > 1U;
    const GameFonts& fonts = state.Fonts;

    const float titleSize = std::round(height * 0.068F);
    const size_t slotCount = hasTabs
                                 ? std::max<size_t>(4U, state.TheMenu.MaxCategoryRowCount())
                                 : std::max<size_t>(1U, state.TheMenu.ListedCount());
    const float tabUnits = hasTabs ? 1.55F : 0.0F;
    const float rowUnits = static_cast<float>(slotCount) * 1.24F + tabUnits + 2.85F;
    const float fitted = (height * 0.90F - titleSize * 1.42F) / std::max(rowUnits, 1.0F);
    const float rowHeight = std::round(std::min(height * 0.060F, fitted));
    const float rowGap = std::round(rowHeight * 0.24F);
    const float textSize = std::round(rowHeight * 0.62F);
    const float tabTextSize = std::round(rowHeight * 0.56F);
    const float noteSize = std::round(rowHeight * 0.50F);
    const float titleBand = std::round(titleSize * 1.42F);
    const float tabBand = hasTabs ? std::round(rowHeight * 1.45F) : 0.0F;
    const float topPad = std::round(rowHeight * 0.30F);
    const float noteBand = std::round(rowHeight * 1.05F);
    const float footerBand = std::round(rowHeight * 1.45F);
    const float panelWidth = std::min(width * 0.72F, height * 1.24F);
    const float panelHeight =
        titleBand + tabBand + topPad + static_cast<float>(slotCount) * (rowHeight + rowGap) + noteBand + footerBand;
    const ImVec2 panelMin(std::round((width - panelWidth) * 0.5F), std::round((height - panelHeight) * 0.5F));
    const ImVec2 panelMax(panelMin.x + panelWidth, panelMin.y + panelHeight);
    const float rounding = std::round(rowHeight * 0.55F);
    const float rim = std::max(3.0F, std::round(height * 0.006F));

    list->AddRectFilled(ImVec2(0, 0), ImVec2(width, height), kDim);
    const float shadow = std::round(height * 0.012F);
    list->AddRectFilled(ImVec2(panelMin.x + shadow, panelMin.y + shadow),
                        ImVec2(panelMax.x + shadow, panelMax.y + shadow), kShadow, rounding + rim);
    list->AddRectFilled(ImVec2(panelMin.x - rim, panelMin.y - rim), ImVec2(panelMax.x + rim, panelMax.y + rim),
                        kRim, rounding + rim);
    list->AddRectFilled(panelMin, panelMax, kPanel, rounding);
    // Lighter header band behind title + tab strip, like native Nintendo game cards.
    const float headerEndY = panelMin.y + titleBand + tabBand;
    list->AddRectFilled(panelMin, ImVec2(panelMax.x, headerEndY), kPanelLight, rounding,
                        ImDrawFlags_RoundCornersTop);
    list->AddRectFilled(ImVec2(panelMin.x, headerEndY - 2.0F), ImVec2(panelMax.x, headerEndY), kDivider);

    const char* title = "SETTINGS";
    const float titleWidth = TextWidth(fonts.Title, titleSize, title);
    const ImVec2 titlePos(std::round((width - titleWidth) * 0.5F), panelMin.y + titleSize * 0.24F);
    if (theme.TitleDropShadow) {
        const float drop = std::max(2.0F, std::round(titleSize * 0.05F));
        DrawText(list, fonts.Title, titleSize, ImVec2(titlePos.x + drop, titlePos.y + drop), IM_COL32(0, 0, 0, 170),
                 title);
    }
    DrawText(list, fonts.Title, titleSize, titlePos, fonts.Title != nullptr ? kTitleText : kText, title);

    const float margin = std::round(rowHeight * 0.90F);
    const float rowLeft = panelMin.x + margin;
    const float rowRight = panelMax.x - margin * 0.65F;

    // Category tab bar flanked by [L] and [R] shoulder badges.
    if (hasTabs) {
        const float tabStripTop = panelMin.y + titleBand + std::round(tabBand * 0.14F);
        const float tabH = std::round(tabBand * 0.68F);
        const float tabMidY = tabStripTop + tabH * 0.5F;
        const float shoulderW = std::round(tabH * 1.18F);
        const float shoulderH = std::round(tabH * 0.80F);
        const float shoulderGap = std::round(rowHeight * 0.28F);

        DrawShoulderBadge(list, fonts, ImVec2(rowLeft + shoulderW * 0.5F, tabMidY), shoulderW, shoulderH, "L");
        DrawShoulderBadge(list, fonts, ImVec2(rowRight - shoulderW * 0.5F, tabMidY), shoulderW, shoulderH, "R");

        const float tabsLeft = rowLeft + shoulderW + shoulderGap;
        const float tabsRight = rowRight - shoulderW - shoulderGap;
        const float tabGap = std::round(rowHeight * 0.20F);
        const float totalGap = tabGap * static_cast<float>(categories.size() - 1U);
        const float tabW = std::max(40.0F, (tabsRight - tabsLeft - totalGap) / static_cast<float>(categories.size()));
        const float tabRadius = tabH * 0.48F;
        const size_t activeCat = state.TheMenu.ActiveCategory();
        for (size_t c = 0U; c < categories.size(); ++c) {
            const float x0 = std::round(tabsLeft + static_cast<float>(c) * (tabW + tabGap));
            const float x1 = std::round(x0 + tabW);
            const ImVec2 tMin(x0, tabStripTop);
            const ImVec2 tMax(x1, tabStripTop + tabH);
            const bool active = (c == activeCat);
            if (active) {
                const float border = std::max(2.0F, std::round(tabH * 0.08F));
                list->AddRectFilled(ImVec2(tMin.x - border, tMin.y - border),
                                    ImVec2(tMax.x + border, tMax.y + border), kSelectRim, tabRadius + border);
                list->AddRectFilled(tMin, tMax, kButtonSelected, tabRadius);
            } else {
                list->AddRectFilled(tMin, tMax, kTabInactive, tabRadius);
            }
            const char* catLabel = categories[c].c_str();
            const float rawW = TextWidth(BodyFont(fonts), tabTextSize, catLabel);
            const float maxW = std::max(10.0F, tabW - tabH * 0.4F);
            const float drawSz = rawW > maxW ? std::max(10.0F, tabTextSize * (maxW / rawW)) : tabTextSize;
            const float drawW = TextWidth(BodyFont(fonts), drawSz, catLabel);
            DrawBodyText(list, fonts, drawSz,
                         ImVec2(std::round((x0 + x1 - drawW) * 0.5F), std::round(tabStripTop + (tabH - drawSz) * 0.5F)),
                         active ? kSelectedText : kTabInactiveText, catLabel);
        }
    }

    // The widest value across all visible rows decides the chips' width so chips
    // stay completely steady when switching categories.
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    const std::optional<SwitchUpdaterUiSnapshot> updaterSnap =
        state.Updater != nullptr ? std::optional<SwitchUpdaterUiSnapshot>(state.Updater->Snapshot()) : std::nullopt;
    if (updaterSnap.has_value()) {
        std::string status = updaterSnap->ChipText;
        if (!updaterSnap->NoteText.empty()) status += " | " + updaterSnap->NoteText;
        if (status != state.UpdaterLoggedStatus) {
            state.UpdaterLoggedStatus = status;
            state.LogLines.push_back("check_updates_status=" + status);
        }
    }
#endif
    float chipWidth = 0.0F;
    for (size_t index = 0; index < rows.size(); ++index) {
        if (rows[index].Hidden) continue;
        for (const auto& value : rows[index].Values) {
            chipWidth = std::max(chipWidth, TextWidth(BodyFont(fonts), textSize, value.Name.c_str()));
        }
    }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    if (updaterSnap.has_value()) {
        for (const char* label : {"relaunching", "installing", "up to date", "PC setup", updaterSnap->ChipText.c_str()}) {
            chipWidth = std::max(chipWidth, TextWidth(BodyFont(fonts), textSize, label));
        }
    }
#endif
    chipWidth = std::min(panelWidth * 0.36F, chipWidth + rowHeight * 1.15F);

    float y = headerEndY + topPad;
    for (size_t index = 0; index < rows.size(); ++index) {
        const Row& row = rows[index];
        if (!state.TheMenu.Listed(index)) continue;
        const bool selected = index == state.TheMenu.Selected();
        const ImVec2 rowMin(rowLeft, y);
        const ImVec2 rowMax(rowRight, y + rowHeight);
        if (selected) {
            const float grow = std::max(2.0F, rowHeight * 0.06F);
            list->AddRectFilled(ImVec2(rowMin.x - grow, rowMin.y - grow), ImVec2(rowMax.x + grow, rowMax.y + grow),
                                kSelectRim, rowHeight * 0.5F + grow);
            list->AddRectFilled(ImVec2(rowMin.x + grow, rowMin.y + grow), ImVec2(rowMax.x - grow, rowMax.y - grow),
                                kButtonSelected, rowHeight * 0.5F - grow);
            if (theme.UseMarioFontIcons && fonts.Title != nullptr) {
                const float arrowSize = rowHeight * 0.98F;
                const float arrowWidth = TextWidth(fonts.Title, arrowSize, "]");
                DrawText(list, fonts.Title, arrowSize,
                         ImVec2(rowMin.x - arrowWidth - rowHeight * 0.06F, y - (arrowSize - rowHeight) * 0.56F),
                         kWhite, "]");
            } else {
                const float triH = rowHeight * 0.42F;
                const float triW = triH * 0.85F;
                const float tipX = rowMin.x - rowHeight * 0.16F;
                const float midY = y + rowHeight * 0.5F;
                list->AddTriangleFilled(ImVec2(tipX - triW, midY - triH * 0.5F),
                                        ImVec2(tipX - triW, midY + triH * 0.5F), ImVec2(tipX, midY), kSelectRim);
            }
        } else {
            list->AddRectFilled(rowMin, rowMax, kButton, rowHeight * 0.5F);
        }
        const float textY = y + (rowHeight - textSize) * 0.5F;
        DrawBodyText(list, fonts, textSize, ImVec2(rowMin.x + rowHeight * 0.48F, textY),
                     selected ? kSelectedText : kText, row.Label.c_str());

        // Value chip at the right end of the row.
        const Value& value = row.Values[static_cast<size_t>(row.Current)];
        const char* chipText = value.Name.c_str();
        ImU32 chipColour = value.Name == "on" ? kOn : value.Name == "off" ? kOff : kOther;
#if defined(__SWITCH__)
        if (row.Key == "hd_textures" && !Fast::Deko3d::HasInstalledTexturePack()) {
            chipText = "none";
            chipColour = kOff;
        }
#endif
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
        if (row.Key == "check_updates" && updaterSnap.has_value()) {
            chipText = updaterSnap->ChipText.c_str();
            if (updaterSnap->Phase == SwitchUpdaterUiPhase::UpdateAvailable ||
                updaterSnap->Phase == SwitchUpdaterUiPhase::InstalledReadyToRestart) {
                chipColour = kOn;
            } else if (updaterSnap->Phase == SwitchUpdaterUiPhase::UpToDate ||
                       updaterSnap->Phase == SwitchUpdaterUiPhase::Checking) {
                chipColour = kOff;
            } else {
                chipColour = kOther;
            }
        }
#endif
        const float inset = rowHeight * 0.13F;
        const ImVec2 chipMin(rowMax.x - inset - chipWidth, y + inset);
        const ImVec2 chipMax(rowMax.x - inset, y + rowHeight - inset);
        const float chipRadius = (chipMax.y - chipMin.y) * 0.5F;

        bool drewCustomBar = false;
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
        if (row.Key == "check_updates" && updaterSnap.has_value() &&
            updaterSnap->Phase == SwitchUpdaterUiPhase::Downloading) {
            list->AddRectFilled(chipMin, chipMax, IM_COL32(76, 80, 88, 255), chipRadius);
            const float frac = std::clamp(static_cast<float>(updaterSnap->ProgressPercent) / 100.0F, 0.0F, 1.0F);
            const float fillW = (chipMax.x - chipMin.x) * frac;
            if (fillW > 1.0F) {
                list->PushClipRect(chipMin, ImVec2(chipMin.x + fillW, chipMax.y), true);
                list->AddRectFilled(chipMin, chipMax, kOn, chipRadius);
                list->PopClipRect();
            }
            drewCustomBar = true;
        }
#endif
        if (!drewCustomBar && row.Key == "audio_volume" && row.Values.size() > 1U) {
            list->AddRectFilled(chipMin, chipMax, kOff, chipRadius);
            const float frac = static_cast<float>(row.Current) / static_cast<float>(row.Values.size() - 1U);
            const float fillW = (chipMax.x - chipMin.x) * std::clamp(frac, 0.0F, 1.0F);
            if (fillW > 1.0F) {
                list->PushClipRect(chipMin, ImVec2(chipMin.x + fillW, chipMax.y), true);
                list->AddRectFilled(chipMin, chipMax, kOther, chipRadius);
                list->PopClipRect();
            }
            drewCustomBar = true;
        }
        if (!drewCustomBar) {
            list->AddRectFilled(chipMin, chipMax, chipColour, chipRadius);
        }

        // Subtle Left/Right nudge chevrons inside the selected chip on multi-value rows.
        if (selected && row.Values.size() > 2U) {
            const float chevH = (chipMax.y - chipMin.y) * 0.34F;
            const float chevW = chevH * 0.72F;
            const float chevY = (chipMin.y + chipMax.y) * 0.5F;
            const float chevPad = chipRadius * 0.55F;
            const ImU32 chevActive = IM_COL32(255, 255, 255, 225);
            const ImU32 chevMuted = IM_COL32(255, 255, 255, 75);
            const ImU32 leftCol = row.Current > 0 ? chevActive : chevMuted;
            const ImU32 rightCol = static_cast<size_t>(row.Current + 1) < row.Values.size() ? chevActive : chevMuted;
            const float lx = chipMin.x + chevPad;
            list->AddTriangleFilled(ImVec2(lx, chevY), ImVec2(lx + chevW, chevY - chevH * 0.5F),
                                    ImVec2(lx + chevW, chevY + chevH * 0.5F), leftCol);
            const float rx = chipMax.x - chevPad;
            list->AddTriangleFilled(ImVec2(rx, chevY), ImVec2(rx - chevW, chevY - chevH * 0.5F),
                                    ImVec2(rx - chevW, chevY + chevH * 0.5F), rightCol);
        }

        const float rawValW = TextWidth(BodyFont(fonts), textSize, chipText);
        const float maxValW = std::max(10.0F, chipWidth - rowHeight * 0.75F);
        const float valSize = rawValW > maxValW ? std::max(10.0F, textSize * (maxValW / rawValW)) : textSize;
        const float valueWidth = TextWidth(BodyFont(fonts), valSize, chipText);
        DrawBodyText(list, fonts, valSize,
                     ImVec2(std::round((chipMin.x + chipMax.x - valueWidth) * 0.5F),
                            std::round(y + (rowHeight - valSize) * 0.5F)),
                     kWhite, chipText);
        y += rowHeight + rowGap;
    }

    // Context-sensitive description line anchored cleanly above the footer.
    const float noteTop = panelMax.y - footerBand - noteBand;
    list->AddRectFilled(ImVec2(panelMin.x + margin * 0.5F, noteTop),
                        ImVec2(panelMax.x - margin * 0.5F, noteTop + 1.5F), kDivider);
    if (const size_t selected = state.TheMenu.Selected(); selected < rows.size()) {
        const char* note = nullptr;
        std::string dynamicNote;
        if (!rows[selected].Description.empty()) {
            note = rows[selected].Description.c_str();
        } else if (rows[selected].When == Applies::NextStart) {
            note = "Takes effect the next time the game starts";
        }
        if (rows[selected].Key == "hd_textures") {
#if defined(__SWITCH__)
            if (Fast::Deko3d::HasInstalledTexturePack()) {
                dynamicNote = "Toggles installed custom HD textures live without restarting";
            } else {
                dynamicNote = "No pack found; drop an Azahar/Citra HD pack into " +
                              StarboardCtr::GetTitleHooks().Identity.SwitchPath("textures/");
            }
#else
            dynamicNote = "Toggles installed custom HD textures live without restarting";
#endif
            note = dynamicNote.c_str();
        }
        if (rows[selected].Key == "mii") {
            note = StarboardCtr::MiiBridge::HasBridgeMiis()
                       ? "Synced from Switch Miis and sdmc:/switch/starboard/miis/ (next start for loaded saves)"
                       : "No Switch Miis found yet; open Switch Mii Editor or add .charinfo to /switch/starboard/miis/";
        }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
        if (rows[selected].Key == "check_updates" && updaterSnap.has_value() && !updaterSnap->NoteText.empty()) {
            note = updaterSnap->NoteText.c_str();
        }
#endif
        if (note != nullptr) {
            const float rawNoteWidth = TextWidth(BodyFont(fonts), noteSize, note);
            const float maxNoteWidth = std::max(1.0F, panelWidth - margin * 1.4F);
            const float fittedNoteSize =
                rawNoteWidth > maxNoteWidth ? std::max(10.0F, noteSize * (maxNoteWidth / rawNoteWidth)) : noteSize;
            const float noteWidth = TextWidth(BodyFont(fonts), fittedNoteSize, note);
            DrawBodyText(list, fonts, fittedNoteSize,
                         ImVec2(std::round((width - noteWidth) * 0.5F),
                                std::round(noteTop + (noteBand - fittedNoteSize) * 0.5F)),
                         kNoteText, note);
        }
    }

    // Footer: [L][R] Category   [A] Change   [B] Close
    const float iconSize = rowHeight * 0.88F;
    const float footerTextSize = std::round(rowHeight * 0.56F);
    const float footerY = panelMax.y - footerBand + (footerBand - iconSize) * 0.5F;
    const char* change = "Change";
    const char* close = "Close";
    if (const size_t selected = state.TheMenu.Selected(); selected < rows.size()) {
        if (rows[selected].Key == "edit_miis") {
            change = "Open";
        }
    }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    if (updaterSnap.has_value() &&
        (updaterSnap->Phase == SwitchUpdaterUiPhase::Checking ||
         updaterSnap->Phase == SwitchUpdaterUiPhase::Downloading)) {
        close = "Cancel";
    }
    if (const size_t selected = state.TheMenu.Selected();
        selected < rows.size() && rows[selected].Key == "check_updates" && updaterSnap.has_value()) {
        if (updaterSnap->Phase == SwitchUpdaterUiPhase::Checking ||
            updaterSnap->Phase == SwitchUpdaterUiPhase::Downloading) {
            change = "Updating...";
        } else if (updaterSnap->Phase == SwitchUpdaterUiPhase::InstalledReadyToRestart) {
            change = updaterSnap->ChipText == "relaunching" ? "Relaunching..." : "Restart";
        } else if (updaterSnap->Phase == SwitchUpdaterUiPhase::UpdateAvailable) {
            change = "Install";
        } else {
            change = "Check";
        }
    }
#endif
    const float spacing = rowHeight * 0.24F;
    const float groupGap = rowHeight * 0.95F;
    const bool useMarioA = theme.UseMarioFontIcons && fonts.Title != nullptr;
    const float aWidth = useMarioA ? TextWidth(fonts.Title, iconSize, "$") : iconSize;
    const float lrW = iconSize * 1.05F;
    const float lrH = iconSize * 0.72F;
    const float tabPromptW = hasTabs ? (lrW * 2.0F + spacing * 1.4F + TextWidth(BodyFont(fonts), footerTextSize, "Category") + groupGap) : 0.0F;
    const float footerWidth = tabPromptW +
                              aWidth + spacing + TextWidth(BodyFont(fonts), footerTextSize, change) + groupGap +
                              iconSize + spacing + TextWidth(BodyFont(fonts), footerTextSize, close);
    float x = std::round((width - footerWidth) * 0.5F);
    const float footerMidY = footerY + iconSize * 0.5F;
    const float footerTextY = std::round(footerMidY - footerTextSize * 0.5F);
    if (hasTabs) {
        DrawShoulderBadge(list, fonts, ImVec2(x + lrW * 0.5F, footerMidY), lrW, lrH, "L");
        x += lrW + spacing * 0.4F;
        DrawShoulderBadge(list, fonts, ImVec2(x + lrW * 0.5F, footerMidY), lrW, lrH, "R");
        x += lrW + spacing;
        DrawText(list, BodyFont(fonts), footerTextSize, ImVec2(x, footerTextY), kNoteText, "Category");
        x += TextWidth(BodyFont(fonts), footerTextSize, "Category") + groupGap;
    }
    if (useMarioA) {
        DrawText(list, fonts.Title, iconSize, ImVec2(x, footerY), kWhite, "$");
    } else {
        DrawButtonBadge(list, fonts, ImVec2(x + iconSize * 0.5F, footerMidY), iconSize, "A");
    }
    x += aWidth + spacing;
    DrawText(list, BodyFont(fonts), footerTextSize, ImVec2(x, footerTextY), kNoteText, change);
    x += TextWidth(BodyFont(fonts), footerTextSize, change) + groupGap;
    DrawButtonBadge(list, fonts, ImVec2(x + iconSize * 0.5F, footerMidY), iconSize, "B");
    x += iconSize + spacing;
    DrawText(list, BodyFont(fonts), footerTextSize, ImVec2(x, footerTextY), kNoteText, close);
}

#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
constexpr float kUpdateToastDurationSeconds = 7.0F;

void DrawUpdateToast(State& state, float width, float height, float bottomHudLift,
                     bool overlayTopLeft) {
    if (state.TheMenu.Open()) return;
    std::string text;
    std::optional<std::chrono::steady_clock::time_point> started;
    {
        std::lock_guard<std::mutex> lock(state.ToastMutex);
        if (!state.UpdateToastStarted.has_value() || state.UpdateToastText.empty()) {
            return;
        }
        text = state.UpdateToastText;
        started = state.UpdateToastStarted;
    }
    const float elapsed = std::chrono::duration<float>(std::chrono::steady_clock::now() - *started).count();
    if (elapsed < 0.0F || elapsed >= kUpdateToastDurationSeconds) {
        std::lock_guard<std::mutex> lock(state.ToastMutex);
        state.UpdateToastStarted.reset();
        return;
    }
    float alpha = 1.0F;
    if (elapsed < 0.30F) {
        alpha = elapsed / 0.30F;
    } else if (elapsed > kUpdateToastDurationSeconds - 1.0F) {
        alpha = std::clamp(kUpdateToastDurationSeconds - elapsed, 0.0F, 1.0F);
    }
    const auto aByte = [alpha](int base) {
        return static_cast<int>(std::lround(static_cast<float>(base) * alpha));
    };
    const float textSize = std::max(16.0F, std::round(height * 0.028F));
    const float padX = textSize * 0.85F;
    const float padY = textSize * 0.45F;
    const float dotR = textSize * 0.24F;
    const float dotGap = textSize * 0.48F;
    const float textW = TextWidth(BodyFont(state.Fonts), textSize, text.c_str());
    const float pillW = std::min(width - textSize * 2.0F, padX * 2.0F + dotR * 2.0F + dotGap + textW);
    const float pillH = textSize + padY * 2.0F;
    const float margin = std::round(height * 0.024F);
    const float gap = std::round(height * 0.010F);
    const float hudFont = std::max(15.0F, std::round(height / 36.0F));
    const float hudPillH = hudFont + std::round(hudFont * 0.28F) * 2.0F;
    float stack = overlayTopLeft ? 0.0F : bottomHudLift;
    if (state.FpsCounter) stack += hudPillH + gap;
    if (state.GpuTime) stack += hudPillH + gap;
    const float pMinY = overlayTopLeft
        ? std::round(margin + stack)
        : std::round(height - margin - stack - pillH);
    const ImVec2 pMin(margin, pMinY);
    const ImVec2 pMax(pMin.x + pillW, pMin.y + pillH);
    const float radius = pillH * 0.5F;
    ImDrawList* list = ImGui::GetForegroundDrawList();
    list->AddRectFilled(ImVec2(pMin.x + 2.0F, pMin.y + 3.0F), ImVec2(pMax.x + 2.0F, pMax.y + 3.0F),
                        IM_COL32(0, 0, 0, aByte(95)), radius);
    list->AddRectFilled(pMin, pMax, IM_COL32(20, 26, 38, aByte(228)), radius);
    list->AddRect(pMin, pMax, IM_COL32(255, 255, 255, aByte(185)), radius, 0, std::max(1.5F, height * 0.002F));
    const ImVec2 dotC(pMin.x + padX + dotR, (pMin.y + pMax.y) * 0.5F);
    list->AddCircleFilled(dotC, dotR, IM_COL32(52, 200, 89, aByte(255)), 16);
    DrawBodyText(list, state.Fonts, textSize,
                 ImVec2(dotC.x + dotR + dotGap, std::round(pMin.y + (pillH - textSize) * 0.5F)),
                 IM_COL32(248, 250, 255, aByte(255)), text.c_str());
}
#endif

} // namespace

void Init(const std::filesystem::path& romfsImage, uint64_t romfsOffset, uint64_t romfsSize) {
    State& state = Get();
    if (state.Initialised) return;
    state.Initialised = true;
    state.TheMenu = Menu(MakeRows());
    if (const Row* row = state.TheMenu.Find("fps_counter")) state.FpsCounter = row->Current == 1;
    if (const Row* row = state.TheMenu.Find("gpu_time_overlay")) state.GpuTime = row->Current == 1;
    if (const Row* row = state.TheMenu.Find("motion_controls")) state.MotionControls = row->Current == 1;
    if (const Row* row = state.TheMenu.Find("camera_zoom")) {
        constexpr std::array<float, 4> kZooms{1.15F, 1.0F, 0.88F, 0.78F};
        state.CameraZoom = kZooms[static_cast<size_t>(std::clamp(row->Current, 0, 3))];
    }
    if (const Row* row = state.TheMenu.Find("camera_pitch")) state.CameraPitch = row->Current == 1;
    if (const Row* row = state.TheMenu.Find("invert_camera")) {
        state.InvertCameraX = (row->Current == 1 || row->Current == 3);
        state.InvertCameraY = (row->Current == 2 || row->Current == 3);
    }
    if (const Row* row = state.TheMenu.Find("gyro_sensitivity")) {
        constexpr std::array<float, 3> kGyro{0.65F, 1.0F, 1.45F};
        state.GyroSensitivity = kGyro[static_cast<size_t>(std::clamp(row->Current, 0, 2))];
    }
    if (const Row* row = state.TheMenu.Find("invert_gyro")) {
        state.InvertGyroX = (row->Current == 1 || row->Current == 3);
        state.InvertGyroY = (row->Current == 2 || row->Current == 3);
    }
    if (const Row* row = state.TheMenu.Find("cheat_inf_lives")) state.Cheats.InfiniteLives = row->Current == 1;
    if (const Row* row = state.TheMenu.Find("cheat_freeze_timer")) state.Cheats.FreezeTimer = row->Current == 1;
    if (const Row* row = state.TheMenu.Find("cheat_inf_coins")) state.Cheats.InfiniteCoins = row->Current == 1;
    if (const Row* row = state.TheMenu.Find("cheat_reserve_item")) {
        state.Cheats.ReserveItem = static_cast<uint8_t>(std::clamp(row->Current, 0, 5));
    }
    if (const Row* row = state.TheMenu.Find("rumble")) {
        StarboardCtr::HdRumble::SetStrength(static_cast<StarboardCtr::RumbleStrength>(
            std::clamp(row->Current, 0, 3)));
    }
    if (const Row* row = state.TheMenu.Find("bottom_screen_style")) state.BottomScreenStyle = row->Current;
    if (const Row* row = state.TheMenu.Find("audio_volume")) {
        SetHostAudioVolumePercent(row->Current * 10);
    }
    // Without this a saved "off" showed as off in the menu while the hints
    // were drawn until the row was turned twice.
    if (const Row* row = state.TheMenu.Find("button_hints")) state.ButtonHints = row->Current == 1;
    {
        // On without a file; a file that starts with 0 turns it off.
        const auto pause = ReadSetting("menu_pause", "SM3DL_MENU_PAUSE");
        state.PauseGame = !pause.has_value() || pause->empty() || (*pause)[0] != '0';
    }
#if defined(__SWITCH__)
    // config/shader_fast without shadercache/deko3d-fast.pack drew nothing
    // (every fast fragment stage missing; seen in the emulator, 2026-11-29):
    // the exact shaders are used instead, as if the row had been turned off
    // (the file stays as it is; the deko3d store reads the exact pack when
    // the mode turns).
    const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
    if (const Row* row = state.TheMenu.Find("shader_fast"); row != nullptr && row->Configured == 1) {
        // With the console compiler (Fast::Deko3d::ShaderCompilerOnConsole)
        // the fast texts are compiled when missing, so no pack is needed.
        std::FILE* pack = std::fopen(titleId.SwitchPath("shadercache/deko3d-fast.pack").c_str(), "rb");
        if (pack != nullptr) {
            std::fclose(pack);
        } else if (Fast::Deko3d::ShaderCompilerOnConsole()) {
            std::fprintf(stderr, "SM3DL_SETTINGS_MENU shader_fast without deko3d-fast.pack: compiled on the console\n");
        } else if (state.TheMenu.OverrideAtStart("shader_fast", 0)) {
            Ab::gState.MenuBits.store(state.TheMenu.MenuBits(), std::memory_order_relaxed);
            Ab::gState.MenuTouched.store(state.TheMenu.TouchedBits(), std::memory_order_relaxed);
            std::fprintf(stderr, "SM3DL_SETTINGS_MENU shader_fast is on but deko3d-fast.pack is missing: exact shaders\n");
        }
    }
    state.ConfigDirectory = titleId.SwitchConfigDir();
    if (std::ifstream script(titleId.SwitchConfigPath("settings_menu_script")); script) {
        std::stringstream text;
        text << script.rdbuf();
        state.Script = ParseScript(text.str());
    }
#if defined(SM3DL_ENABLE_SWITCH_UPDATER)
    {
        std::string manifestUrl;
        if (const auto configuredUrl = ReadSetting("update_url", nullptr); configuredUrl.has_value()) {
            manifestUrl = TrimLine(*configuredUrl);
        }
#if defined(SM3DL_SWITCH_UPDATE_MANIFEST_URL)
        if (manifestUrl.empty()) {
            manifestUrl = SM3DL_SWITCH_UPDATE_MANIFEST_URL;
        }
#endif
        if (manifestUrl.empty() && !titleId.DefaultUpdaterManifestUrl.empty()) {
            manifestUrl = std::string(titleId.DefaultUpdaterManifestUrl);
        }
        const std::string appVersion =
#if defined(SM3DL_SWITCH_APP_VERSION)
            SM3DL_SWITCH_APP_VERSION;
#else
            "0.1.0";
#endif
        state.Updater = std::make_unique<SwitchUpdaterUiController>(
            SwitchInstalledVersion{appVersion, kSm3dlWholeAotPluginAbiV2,
                                   NativeA32Memory::WriteObservationAbiVersion()},
            manifestUrl);
        // Optional silent background update check at launch (default ON).
        const Row* autoRow = state.TheMenu.Find("auto_update_check");
        const bool autoCheckEnabled = autoRow != nullptr && autoRow->Current == 1;
        const bool explicitUrlOverride = ReadSetting("update_url", nullptr).has_value();
        if (autoCheckEnabled && ValidateSwitchReleaseUrl(manifestUrl) &&
            (state.Script.empty() || explicitUrlOverride)) {
            state.UpdaterCancel.store(false, std::memory_order_release);
            state.BackgroundCheckRunning.store(true, std::memory_order_release);
            SwitchUpdaterUiController* controller = state.Updater.get();
            std::atomic<bool>* cancelFlag = &state.UpdaterCancel;
            std::atomic<bool>* runningFlag = &state.BackgroundCheckRunning;
            State* statePtr = &state;
            try {
                state.UpdaterThread = std::thread([controller, manifestUrl, cancelFlag, runningFlag, statePtr]() {
                    SwitchReleaseManifest fetched{};
                    std::string err;
                    const bool ok =
                        FetchSwitchReleaseManifestHttps(manifestUrl, fetched, &err, cancelFlag, /*silentBackground=*/true);
                    if (!cancelFlag->load(std::memory_order_acquire)) {
                        std::string toastText;
                        if (controller->OnBackgroundCheckCompleted(ok, fetched, &toastText) && !toastText.empty()) {
                            std::lock_guard<std::mutex> lock(statePtr->ToastMutex);
                            statePtr->UpdateToastText = std::move(toastText);
                            statePtr->UpdateToastStarted = std::chrono::steady_clock::now();
                        }
                    }
                    runningFlag->store(false, std::memory_order_release);
                });
            } catch (...) {
                state.BackgroundCheckRunning.store(false, std::memory_order_release);
            }
        }
    }
#endif
#else
    if (const char* directory = std::getenv("SM3DL_SETTINGS_MENU_CONFIG_DIR")) {
        state.ConfigDirectory = std::string(directory) + "/";
    }
    if (const char* script = std::getenv("SM3DL_SETTINGS_MENU_SCRIPT")) state.Script = ParseScript(script);
#endif
    if (!romfsImage.empty()) {
        try {
            LoadFonts(romfsImage, romfsOffset, romfsSize);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "SM3DL_SETTINGS_MENU fonts not loaded: %s\n", error.what());
        }
    }
    state.LastSample = std::chrono::steady_clock::now();
    std::fprintf(stderr, "SM3DL_SETTINGS_MENU rows=%zu script_steps=%zu config_writes=%d\n",
                 state.TheMenu.Rows().size(), state.Script.size(), state.ConfigDirectory.empty() ? 0 : 1);
}

void BeginHostFrame(uint64_t hostFrame) { Get().HostFrame = hostFrame; }

bool Sample(Buttons buttons) {
    State& state = Get();
    const uint64_t hostFrame = state.HostFrame;
    if (!state.Initialised) return false;
    // One scripted press per sample; the next sample releases it.
    if (state.ScriptIndex < state.Script.size() && state.Script[state.ScriptIndex].Frame <= hostFrame) {
        const std::string& action = state.Script[state.ScriptIndex].Action;
        if (action == "open") buttons.Key = !state.TheMenu.Open();
        else if (action == "close") buttons.Key = state.TheMenu.Open();
        else if (action == "up") buttons.Up = true;
        else if (action == "down") buttons.Down = true;
        else if (action == "left") buttons.Left = true;
        else if (action == "right") buttons.Right = true;
        else if (action == "l") buttons.L = true;
        else if (action == "r") buttons.R = true;
        else if (action == "a") buttons.A = true;
        else if (action == "b") buttons.B = true;
        ++state.ScriptIndex;
    }
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - state.LastSample).count();
    state.LastSample = now;
    const bool wasOpen = state.TheMenu.Open();
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    // Pressing B while an update check/download is active cancels it instead of closing the menu.
    // Keep swallowing B until released so cancelling mid-press never closes the menu on the next frame.
    if (state.UpdaterCancelWaitBRelease) {
        if (buttons.B) {
            buttons.B = false;
        } else {
            state.UpdaterCancelWaitBRelease = false;
        }
    }
    if (wasOpen && buttons.B && state.Updater != nullptr) {
        const auto phase = state.Updater->Snapshot().Phase;
        if (phase == SwitchUpdaterUiPhase::Checking || phase == SwitchUpdaterUiPhase::Downloading) {
            state.UpdaterCancelWaitBRelease = true;
            if (!state.UpdaterCancel.exchange(true, std::memory_order_acq_rel)) {
                state.LogLines.push_back("check_updates=cancel_requested");
            }
            buttons.B = false;
        }
    }
#endif
    if (const auto change = state.TheMenu.Update(buttons, std::min(seconds, 0.25)); change.has_value()) {
        // The menu must never end the game: a failure is logged and ignored.
        try {
            Apply(state, *change);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "SM3DL_SETTINGS_MENU change failed: %s\n", error.what());
        }
    }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    // One-tap auto-relaunch: after verified install completes, briefly show
    // "Updated to vX.Y.Z - relaunching game..." and then automatically trigger
    // envSetNextLoad + clean exit so Homebrew Loader relaunches the new version.
    if (state.Updater != nullptr && !state.UpdaterRestartRequested.load(std::memory_order_acquire)) {
        const auto snap = state.Updater->Snapshot();
        if (snap.Phase == SwitchUpdaterUiPhase::InstalledReadyToRestart &&
            snap.ChipText == "relaunching") {
            if (!state.UpdaterAutoRestartAt.has_value()) {
                state.UpdaterAutoRestartAt = now + std::chrono::milliseconds(750);
            } else if (now >= *state.UpdaterAutoRestartAt && state.Updater->ConsumeAutoRestart()) {
                state.UpdaterAutoRestartAt.reset();
                JoinUpdaterThread(state);
                std::string err;
                if (ScheduleSwitchNroReload(state.SelfNroPath.c_str(), &err)) {
                    state.UpdaterRestartRequested.store(true, std::memory_order_release);
                    state.TheMenu.SetOpen(false);
                    state.LogLines.push_back("check_updates=auto_restart");
                } else {
                    state.Updater->OnReloadUnavailable(err);
                    state.LogLines.push_back("check_updates=manual_relaunch");
                }
            }
        } else {
            state.UpdaterAutoRestartAt.reset();
        }
    }
#endif
    if (wasOpen != state.TheMenu.Open()) {
        state.LogLines.push_back(std::string("open=") + (state.TheMenu.Open() ? "1" : "0"));
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
        if (state.TheMenu.Open()) {
            std::lock_guard<std::mutex> lock(state.ToastMutex);
            state.UpdateToastStarted.reset();
        }
#endif
    }
    // Also true just after closing while the closing button is still down
    // (Menu::HoldsInput): the game must not get that press.
    return state.TheMenu.HoldsInput();
}

bool IsOpen() {
    const State& state = Get();
    return state.Initialised && state.TheMenu.Open();
}

bool HoldsInput() {
    const State& state = Get();
    return state.Initialised && state.TheMenu.HoldsInput();
}

bool HoldsGame() {
    const State& state = Get();
    return state.Initialised && state.PauseGame && state.TheMenu.Open();
}

void Draw(uint32_t width, uint32_t height, float bottomHudLift,
          bool overlayTopLeft) {
    State& state = Get();
    if (!state.Initialised) return;
    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    if (state.GpuTime) {
        // Corner pill stacked cleanly alongside the FPS pill when both are enabled.
        const float fontSize = std::max(15.0F, std::round(h / 36.0F));
        const float padX = std::round(fontSize * 0.55F);
        const float padY = std::round(fontSize * 0.28F);
        const float margin = std::round(h * 0.024F);
        const float gap = std::round(h * 0.010F);
        const float pillH = fontSize + padY * 2.0F;
        char text[32];
        std::snprintf(text, sizeof(text), "GPU %.1f ms", state.GpuMs);
        ImFont* font = ImGui::GetFont();
        const ImVec2 textSz =
            font != nullptr ? font->CalcTextSizeA(fontSize, FLT_MAX, 0.0F, text) : ImVec2(fontSize * 6.0F, fontSize);
        const float stackY =
            (overlayTopLeft ? 0.0F : bottomHudLift) + (state.FpsCounter ? (pillH + gap) : 0.0F);
        const float pMinY = overlayTopLeft
            ? std::round(margin + stackY)
            : std::round(h - margin - stackY - pillH);
        const ImVec2 pMin(margin, pMinY);
        const ImVec2 pMax(pMin.x + textSz.x + padX * 2.0F, pMin.y + pillH);
        const float radius = pillH * 0.35F;
        ImDrawList* list = ImGui::GetForegroundDrawList();
        list->AddRectFilled(pMin, pMax, IM_COL32(16, 22, 34, 196), radius);
        list->AddRect(pMin, pMax, IM_COL32(255, 255, 255, 58), radius, 0, 1.0F);
        const ImVec2 textPos(std::round(pMin.x + padX), std::round(pMin.y + padY));
        list->AddText(font, fontSize, ImVec2(textPos.x + 1.0F, textPos.y + 1.0F), IM_COL32(0, 0, 0, 200), text);
        list->AddText(font, fontSize, textPos, IM_COL32(120, 255, 160, 255), text);
    }
    if (state.TheMenu.Open()) {
        DrawMenu(state, w, h);
    }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    else {
        DrawUpdateToast(state, w, h, bottomHudLift, overlayTopLeft);
    }
#endif
}

void NoteButtonHintButtons(uint32_t heldKinds) {
    State& state = Get();
    const auto now = std::chrono::steady_clock::now();
    for (uint32_t kind = 0; kind < state.HintReleased.size(); ++kind) {
        const uint32_t bit = 1U << kind;
        if ((state.HintHeld & bit) != 0U && (heldKinds & bit) == 0U) state.HintReleased[kind] = now;
    }
    state.HintHeld = heldKinds;
}

namespace {
// 1 while the hint's button is held, then down to 0 over 0.2 s.
float HintPressLevel(const State& state, CtrButtonHintKind kind) {
    const auto index = static_cast<uint32_t>(kind);
    if (index >= state.HintReleased.size()) return 0.0F;
    if ((state.HintHeld & (1U << index)) != 0U) return 1.0F;
    if (!state.HintReleased[index].has_value()) return 0.0F;
    const float since =
        std::chrono::duration<float>(std::chrono::steady_clock::now() - *state.HintReleased[index]).count();
    return std::clamp(1.0F - since / 0.2F, 0.0F, 1.0F);
}
} // namespace

void DrawButtonHints(uint32_t width, uint32_t height, float presentedWidth, std::span<const CtrButtonHint> hints,
                     float strength) {
    State& state = Get();
    if (!state.Initialised || !state.ButtonHints || hints.empty() || state.TheMenu.Open()) return;
    strength = std::clamp(strength, 0.0F, 1.0F);
    if (strength <= 0.01F) return;
    const auto faded = [strength](int r, int g, int b, int a) {
        return IM_COL32(r, g, b, static_cast<int>(std::lround(static_cast<float>(a) * strength)));
    };
    // The picture fills the window's height (or its width, letterboxed).
    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    const float aspect = std::max(presentedWidth, 1.0F) / 240.0F;
    const float pictureW = std::min(w, h * aspect);
    const float pictureH = pictureW / aspect;
    const float left = (w - pictureW) * 0.5F;
    const float top = (h - pictureH) * 0.5F;
    const float scale = pictureH / 240.0F;
    ImDrawList* list = ImGui::GetForegroundDrawList();
    ImFont* font = state.Fonts.Title != nullptr ? state.Fonts.Title : ImGui::GetFont();
    const auto mix = [](int from, int to, float t) {
        return static_cast<int>(std::lround(static_cast<float>(from) + (static_cast<float>(to - from)) * t));
    };
    for (const auto& hint : hints) {
        // Pressed: a light face with a dark symbol, a little smaller, no drop
        // shadow (NoteButtonHintButtons).
        const float press = HintPressLevel(state, hint.Kind);
        const ImU32 fill = faded(mix(44, 235, press), mix(44, 235, press), mix(48, 240, press), 230);
        const ImU32 edge = faded(255, 255, 255, 240);
        const ImU32 ink = faded(mix(255, 30, press), mix(255, 30, press), mix(255, 34, press), 255);
        const ImU32 shadow = faded(0, 0, 0, static_cast<int>(std::lround(90.0F * (1.0F - press))));
        const float cx = left + hint.Center.X * scale;
        const float cy = top + hint.Center.Y * scale;
        const float size = hint.Height * scale * (1.0F - 0.08F * press);
        const float line = std::max(1.0F, size * 0.09F);
        const ImVec2 drop(size * 0.06F, size * 0.08F);
        switch (hint.Kind) {
        case CtrButtonHintKind::L:
        case CtrButtonHintKind::R: {
            // A shoulder button: a rounded bar with its letter.
            const float halfW = size * 0.62F;
            const float halfH = size * 0.5F;
            const ImVec2 a(cx - halfW, cy - halfH);
            const ImVec2 b(cx + halfW, cy + halfH);
            list->AddRectFilled(ImVec2(a.x + drop.x, a.y + drop.y), ImVec2(b.x + drop.x, b.y + drop.y), shadow, halfH);
            list->AddRectFilled(a, b, fill, halfH);
            list->AddRect(a, b, edge, halfH, 0, line);
            const char* letter = hint.Kind == CtrButtonHintKind::L ? "L" : "R";
            const float fontSize = size * 0.78F;
            const ImVec2 extent = font->CalcTextSizeA(fontSize, FLT_MAX, 0.0F, letter);
            list->AddText(font, fontSize, ImVec2(cx - extent.x * 0.5F, cy - extent.y * 0.5F), ink, letter);
            break;
        }
        case CtrButtonHintKind::Minus: {
            const float radius = size * 0.5F;
            list->AddCircleFilled(ImVec2(cx + drop.x, cy + drop.y), radius, shadow);
            list->AddCircleFilled(ImVec2(cx, cy), radius, fill);
            list->AddCircle(ImVec2(cx, cy), radius, edge, 0, line);
            list->AddRectFilled(ImVec2(cx - radius * 0.5F, cy - radius * 0.11F),
                                ImVec2(cx + radius * 0.5F, cy + radius * 0.11F), ink, radius * 0.08F);
            break;
        }
        case CtrButtonHintKind::DpadUp: {
            // A D-pad with its upper arm lit.
            const float radius = size * 0.5F;
            list->AddCircleFilled(ImVec2(cx + drop.x, cy + drop.y), radius, shadow);
            list->AddCircleFilled(ImVec2(cx, cy), radius, fill);
            list->AddCircle(ImVec2(cx, cy), radius, edge, 0, line);
            const float arm = radius * 0.24F;
            const float reach = radius * 0.72F;
            const ImU32 dim = faded(mix(140, 120, press), mix(140, 120, press), mix(150, 128, press), 255);
            list->AddRectFilled(ImVec2(cx - reach, cy - arm), ImVec2(cx + reach, cy + arm), dim, arm * 0.4F);
            list->AddRectFilled(ImVec2(cx - arm, cy - reach), ImVec2(cx + arm, cy + reach), dim, arm * 0.4F);
            list->AddRectFilled(ImVec2(cx - arm, cy - reach), ImVec2(cx + arm, cy - arm * 0.4F), ink, arm * 0.4F);
            break;
        }
        }
    }
}

bool FpsCounterOn() { return Get().FpsCounter; }
bool GpuTimeOn() { return Get().GpuTime; }
bool MotionControlsOn() { return Get().MotionControls; }
float CameraZoomFactor() { return Get().CameraZoom; }
bool CameraPitchOn() { return Get().CameraPitch; }
bool InvertCameraX() { return Get().InvertCameraX; }
bool InvertCameraY() { return Get().InvertCameraY; }
float GyroSensitivityScale() { return Get().GyroSensitivity; }
bool InvertGyroX() { return Get().InvertGyroX; }
bool InvertGyroY() { return Get().InvertGyroY; }
CtrSm3dlCheatConfig Sm3dlCheats() { return Get().Cheats; }
int BottomScreenStyle() { return Get().BottomScreenStyle; }
bool ButtonHintsOn() {
    const State& state = Get();
    return state.Initialised && state.ButtonHints;
}
bool ButtonHintsAnimating() {
    const State& state = Get();
    if (!state.Initialised) return false;
    if (state.HintHeld != 0U) return true;
    const auto now = std::chrono::steady_clock::now();
    for (const auto& released : state.HintReleased) {
        if (released.has_value() &&
            std::chrono::duration<float>(now - *released).count() <= 0.25F) {
            return true;
        }
    }
    return false;
}
bool HasActiveNotification() {
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    State& state = Get();
    if (!state.Initialised || state.TheMenu.Open()) return false;
    std::lock_guard<std::mutex> lock(state.ToastMutex);
    if (!state.UpdateToastStarted.has_value()) return false;
    const float elapsed =
        std::chrono::duration<float>(std::chrono::steady_clock::now() - *state.UpdateToastStarted).count();
    if (elapsed >= kUpdateToastDurationSeconds) {
        state.UpdateToastStarted.reset();
        return false;
    }
    return true;
#else
    return false;
#endif
}
void SetGpuMsStep(double milliseconds) { Get().GpuMs = milliseconds; }
double GpuMsStep() { return Get().GpuMs; }

std::vector<std::string> TakeLogLines() {
    std::vector<std::string> lines;
    lines.swap(Get().LogLines);
    return lines;
}

void SetSelfNroPath(const char* argv0) {
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    Get().SelfNroPath = ResolveSwitchSelfNroPath(argv0 != nullptr ? argv0 : "");
    CleanupStaleUpdaterArtifacts(Get().SelfNroPath);
#else
    (void)argv0;
#endif
}

bool RestartRequested() {
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    return Get().UpdaterRestartRequested.load(std::memory_order_acquire);
#else
    return false;
#endif
}

bool ConsumeMiiEditorRequest() {
    State& state = Get();
    if (!state.MiiEditorRequested) return false;
    state.MiiEditorRequested = false;
    return true;
}

void RefreshMiiRows() {
    State& state = Get();
    if (!state.Initialised) return;
    int current = 0;
    auto values = BuildMiiRowValues(&current);
    (void)state.TheMenu.ReplaceRowValues("mii", std::move(values), current);
    if (!state.ConfigDirectory.empty()) {
        const std::string activeId = StarboardCtr::MiiBridge::ActiveStableId();
        if (!activeId.empty()) {
            WriteSettingFile(state.ConfigDirectory + "mii", activeId);
        }
    }
}

void Shutdown() {
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    Get().UpdaterCancel.store(true, std::memory_order_release);
    JoinUpdaterThread(Get());
#endif
}

} // namespace Sm3dlNativeGame::SettingsMenuRuntime
