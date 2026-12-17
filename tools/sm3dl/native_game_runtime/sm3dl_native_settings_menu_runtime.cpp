#include "sm3dl_native_settings_menu_runtime.h"

#if defined(__SWITCH__)
#include "fast/backends/gfx_deko3d_shader_pack.h"
#endif

#include "ctr_game_font.h"
#include "ctr_single_screen.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "fast/backends/pica_ab_cycle.h"
#include "sm3dl/renderer/azahar_texture_pack.h"
#include "sm3dl_native_control_config.h"
#include "sm3dl_native_pica_visual_frame.h"
#include "sm3dl_native_pica_presentation_scheduler.h"
#include "sm3dl_native_pica_vulkan_bridge.h"
#include "sm3dl_host_audio_stream.h"
#include "sm3dl_native_a32_dsp_hle.h"
#include "sm3dl_savestate_library.h"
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
#include <thread>
#endif
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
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

std::optional<std::string> ReadMultilineSetting(const char* file, const char* env) {
#if defined(__SWITCH__)
    (void)env;
    std::ifstream in(
        StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath(file),
        std::ios::binary);
    if (!in) return std::nullopt;
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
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

bool IsExplicitOff(const std::optional<std::string>& text) {
    if (!text.has_value()) return false;
    std::string trimmed = *text;
    while (!trimmed.empty() &&
           (trimmed.back() == '\r' || trimmed.back() == '\n' ||
            trimmed.back() == ' ' || trimmed.back() == '\t')) {
        trimmed.pop_back();
    }
    size_t start = 0U;
    while (start < trimmed.size() && (trimmed[start] == ' ' || trimmed[start] == '\t')) {
        ++start;
    }
    trimmed.erase(0U, start);
    if (trimmed.empty()) return false;
    for (char& ch : trimmed) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return trimmed[0] == '0' || trimmed == "off" || trimmed == "false";
}

struct ButtonMapEntry {
    NativeControlAction Action;
    const char* Label;
};

constexpr std::array<ButtonMapEntry, 14> kButtonMapEntries{{
    {NativeControlAction::A, "A"},
    {NativeControlAction::B, "B"},
    {NativeControlAction::X, "X"},
    {NativeControlAction::Y, "Y"},
    {NativeControlAction::L, "L"},
    {NativeControlAction::R, "R"},
    {NativeControlAction::Zl, "ZL"},
    {NativeControlAction::Zr, "ZR"},
    {NativeControlAction::Start, "Start"},
    {NativeControlAction::Select, "Select"},
    {NativeControlAction::DpadUp, "D-Pad Up"},
    {NativeControlAction::DpadDown, "D-Pad Down"},
    {NativeControlAction::DpadLeft, "D-Pad Left"},
    {NativeControlAction::DpadRight, "D-Pad Right"},
}};
constexpr int kButtonMapRowCount = static_cast<int>(kButtonMapEntries.size()) + 1;
constexpr float kButtonMapCaptureTimeoutSeconds = 5.0F;

const char* SwitchGamepadButtonLabel(NativeGamepadButton button) noexcept {
    switch (button) {
    case NativeGamepadButton::A: return "A";
    case NativeGamepadButton::B: return "B";
    case NativeGamepadButton::X: return "X";
    case NativeGamepadButton::Y: return "Y";
    case NativeGamepadButton::LeftShoulder: return "L";
    case NativeGamepadButton::RightShoulder: return "R";
    case NativeGamepadButton::LeftTrigger: return "ZL";
    case NativeGamepadButton::RightTrigger: return "ZR";
    case NativeGamepadButton::Back: return "-";
    case NativeGamepadButton::Start: return "+";
    case NativeGamepadButton::LeftStick: return "L3";
    case NativeGamepadButton::RightStick: return "R3";
    case NativeGamepadButton::DpadUp: return "D-Pad Up";
    case NativeGamepadButton::DpadDown: return "D-Pad Down";
    case NativeGamepadButton::DpadLeft: return "D-Pad Left";
    case NativeGamepadButton::DpadRight: return "D-Pad Right";
    case NativeGamepadButton::Guide: return "Home";
    case NativeGamepadButton::None:
    default: return "None";
    }
}

constexpr int kSavestateSlotCount = 5;
constexpr std::array<const char*, kSavestateSlotCount> kSavestateSlotLabels{
    "Quick", "Slot 1", "Slot 2", "Slot 3", "Slot 4",
};
constexpr std::array<const char*, kSavestateSlotCount> kSavestateSlotFiles{
    "quick.sm3dlsav",
    "slot1.sm3dlsav",
    "slot2.sm3dlsav",
    "slot3.sm3dlsav",
    "slot4.sm3dlsav",
};
constexpr std::array<const char*, kSavestateSlotCount> kSavestateSlotKeys{
    "savestate_slot_0",
    "savestate_slot_1",
    "savestate_slot_2",
    "savestate_slot_3",
    "savestate_slot_4",
};

int SavestateSlotIndexFromKey(std::string_view key) noexcept {
    for (int i = 0; i < kSavestateSlotCount; ++i) {
        if (key == kSavestateSlotKeys[static_cast<size_t>(i)]) {
            return i;
        }
    }
    return -1;
}

std::filesystem::path SavestateSlotPath(const SavestateLibrary& library, int slotIndex) {
    const int clamped = std::clamp(slotIndex, 0, kSavestateSlotCount - 1);
    if (clamped == 0 && !library.FixedSlot().empty()) {
        return library.FixedSlot();
    }
    return library.Directory() / kSavestateSlotFiles[static_cast<size_t>(clamped)];
}

std::string FormatSavestateTimestamp(std::filesystem::file_time_type ftime) {
    using namespace std::chrono;
    const auto sctp = time_point_cast<system_clock::duration>(
        ftime - std::filesystem::file_time_type::clock::now() + system_clock::now());
    const std::time_t tt = system_clock::to_time_t(sctp);
    const std::time_t nowTt = system_clock::to_time_t(system_clock::now());
    std::tm fileTm{};
    std::tm nowTm{};
#if defined(_WIN32)
    if (localtime_s(&fileTm, &tt) != 0 || localtime_s(&nowTm, &nowTt) != 0) {
        return "Saved";
    }
#else
    if (localtime_r(&tt, &fileTm) == nullptr || localtime_r(&nowTt, &nowTm) == nullptr) {
        return "Saved";
    }
#endif
    char buf[32]{};
    if (fileTm.tm_year == nowTm.tm_year && fileTm.tm_yday == nowTm.tm_yday) {
        std::snprintf(buf, sizeof(buf), "Saved  %02d:%02d", fileTm.tm_hour, fileTm.tm_min);
    } else {
        static constexpr const char* kMonths[12]{
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
        const char* mon = (fileTm.tm_mon >= 0 && fileTm.tm_mon < 12) ? kMonths[fileTm.tm_mon] : "???";
        std::snprintf(buf, sizeof(buf), "Saved  %s %02d", mon, fileTm.tm_mday);
    }
    return std::string(buf);
}

Row OnOff(std::string key, std::string label, Applies when, bool configuredOn, uint32_t bit,
          std::optional<std::string> offText = std::nullopt, std::string onText = "1") {
    Row row;
    row.Key = key;
    row.File = std::move(key);
    row.Label = std::move(label);
    row.When = when;
    const bool defaultOn = offText.has_value();
    row.Values = {{"off", std::move(offText), 0U}, {"on", std::move(onText), bit}};
    row.Configured = row.Current = configuredOn ? 1 : 0;
    row.DefaultValue = defaultOn ? 1 : 0;
    row.Resettable = true;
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
    // Two baked sizes avoid heavy bilinear downsampling at 720p handheld.
    ImFont* Body = nullptr;      // baked at 32 px for 1080p rows and headers
    ImFont* BodySmall = nullptr; // baked at 18 px for 720p rows, notes and footers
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
    int FpsCounterPosition = 0; // 0 = off, 1 = bottom left, 2 = bottom right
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
    CtrGatewayCheats GatewayCheats;
    std::optional<uint64_t> GatewayTitleId;
    uint32_t GatewayCodeStart = 0U;
    uint32_t GatewayCodeEnd = 0U;
    int BottomScreenStyle = 0; // 0 = centred overlay / modal only, 1 = corner PiP / minimap
    bool HudOverlay = true;
    bool HideHud = false;
    bool DistanceFog = true;
    uint8_t HdTextureScaleShift = 0U;
    bool DockedMode = true;
    int HudScaleHandheldIdx = static_cast<int>(kCtrHudDefaultScaleIndex);
    int HudScaleDockedIdx = static_cast<int>(kCtrHudDefaultScaleIndex);
    std::shared_ptr<NativeControlConfigRuntime> ControlConfig;
    bool ButtonMapOpen = false;
    bool ButtonMapWaitRelease = false;
    int ButtonMapSelected = 0;
    int ButtonMapScroll = 0;
    bool ButtonMapPrevA = false;
    bool ButtonMapPrevB = false;
    int ButtonMapMoveDir = 0;
    double ButtonMapMoveSeconds = 0.0;
    int ButtonMapMoveRepeats = 0;
    bool ButtonMapCapturing = false;
    NativeControlAction ButtonMapCaptureAction = NativeControlAction::A;
    std::chrono::steady_clock::time_point ButtonMapCaptureStartedAt{};
    std::shared_ptr<SavestateLibrary> Savestates;
    struct SavestateSlotInfo {
        bool Occupied = false;
        std::string StatusText = "Empty";
    };
    std::array<SavestateSlotInfo, kSavestateSlotCount> SavestateSlotInfos{};
    bool SavestateShortcuts = false;
    std::optional<SavestateRequest> PendingSavestateRequest;
    int PendingSavestateFrames = 0;
    std::atomic<bool> SavestateBannerShown{false};
    std::atomic<uint64_t> LiveDisplayRevision{0U};
    ConfirmModalState ConfirmModal{};
    bool ConfirmWaitRelease = false;
    bool PrevMenuX = false;
    bool PrevMenuY = false;
    bool PrevQuickSaveCombo = false;
    bool PrevQuickLoadCombo = false;
    bool CloseWaitButtonRelease = false;
    std::mutex StatusToastMutex;
    std::string StatusToastText;
    std::chrono::steady_clock::time_point StatusToastStartedAt{};
    std::chrono::steady_clock::time_point StatusToastExpiresAt{};
    std::vector<GameLanguage> AvailableLanguages;
    std::string ActiveBootLanguageCode = "en";
    std::string ActiveBootLanguageLabel = "English";
    bool PauseGame = true;
    bool MiiEditorRequested = false;
    int MiiEditorPendingFrames = 0;
    double GpuMs = 0.0;
    std::chrono::steady_clock::time_point LastSample{};
    GameFonts Fonts;
    struct MenuUiAnim {
        bool Active = false;
        size_t LastCategory = 0;
        size_t ScrollTop = 0;
        float FocusY = 0.0F;
        float SidebarFocusY = 0.0F;
        std::vector<float> TogglePos;
    };
    MenuUiAnim MenuAnim;
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    std::unique_ptr<SwitchUpdaterUiController> Updater;
    std::thread UpdaterThread;
    std::thread ReleaseListThread;
    std::mutex ReleaseListMutex;
    std::vector<SwitchReleaseListEntry> ReleaseListEntries;
    bool ReleaseListLoading = false;
    bool ReleaseListLoaded = false;
    bool ReleaseListPendingApply = false;
    std::string ReleaseListError;
    std::string SelectedReleaseManifestUrl;
    bool VersionDropdownOpen = false;
    int VersionDropdownCursor = 0;
    int VersionDropdownScroll = 0;
    bool VersionDropdownPrevUp = false;
    bool VersionDropdownPrevDown = false;
    bool VersionDropdownPrevA = false;
    bool VersionDropdownPrevB = false;
    bool VersionDropdownWaitRelease = false;
    bool DevModeUnlocked = false;
    int DevUnlockTaps = 0;
    bool DevJustUnlocked = false;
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

void JoinReleaseListThread(State& state) {
    if (state.ReleaseListThread.joinable()) {
        state.ReleaseListThread.join();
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

void SetStatusToast(State& state, std::string message, float durationSeconds) {
    std::lock_guard<std::mutex> lock(state.StatusToastMutex);
    if (message.empty() || durationSeconds <= 0.0F) {
        state.StatusToastText.clear();
        state.StatusToastStartedAt = {};
        state.StatusToastExpiresAt = {};
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const float clampedSec = std::clamp(durationSeconds, 0.25F, 30.0F);
    state.StatusToastText = std::move(message);
    state.StatusToastStartedAt = now;
    state.StatusToastExpiresAt =
        now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                  std::chrono::duration<float>(clampedSec));
}

void RefreshSavestateSlotCache(State& state) {
    for (auto& info : state.SavestateSlotInfos) {
        info.Occupied = false;
        info.StatusText = "Empty";
    }
    if (state.Savestates == nullptr) return;
    for (int i = 0; i < kSavestateSlotCount; ++i) {
        const auto path = SavestateSlotPath(*state.Savestates, i);
        std::error_code ec;
        const bool exists = std::filesystem::is_regular_file(path, ec) && !ec;
        auto& slot = state.SavestateSlotInfos[static_cast<size_t>(i)];
        slot.Occupied = exists;
        if (exists) {
            std::error_code timeEc;
            const auto mtime = std::filesystem::last_write_time(path, timeEc);
            slot.StatusText = timeEc ? std::string("Saved") : FormatSavestateTimestamp(mtime);
        } else {
            slot.StatusText = "Empty";
        }
    }
}

void BumpLiveDisplayRevision(State& state) noexcept {
    state.LiveDisplayRevision.fetch_add(1U, std::memory_order_release);
}

void QueueInteractiveSavestate(State& state, SavestateRequestKind kind, int slotIndex,
                               bool fromMenu = true) {
    if (state.Savestates == nullptr) return;
    const int slot = std::clamp(slotIndex, 0, kSavestateSlotCount - 1);
    const auto path = SavestateSlotPath(*state.Savestates, slot);
    SetStatusToast(state,
                   kind == SavestateRequestKind::Save ? "Saving state..." : "Loading state...",
                   10.0F);
    state.PendingSavestateRequest = SavestateRequest{kind, false, path};
    state.PendingSavestateFrames = 2;
    state.SavestateBannerShown.store(true, std::memory_order_release);
    if (fromMenu) {
        state.TheMenu.SetOpen(false);
        state.CloseWaitButtonRelease = true;
    }
    StarboardCtr::HdRumble::TriggerPreset(
        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.85F, 0.85F, true);
    state.LogLines.push_back(
        std::string(kind == SavestateRequestKind::Save ? "savestate_save=slot_"
                                                       : "savestate_load=slot_") +
        std::to_string(slot));
}

void SyncControlRowsFromRuntime(State& state) {
    if (state.ControlConfig == nullptr) return;
    const auto cfg = state.ControlConfig->Snapshot().Config;
    (void)state.TheMenu.SyncRowValue(
        "left_stick_deadzone", DeadzoneIndexForPercent(cfg.MovementStickDeadZonePercent));
    (void)state.TheMenu.SyncRowValue(
        "right_stick_deadzone", DeadzoneIndexForPercent(cfg.LookStickDeadZonePercent));
}

bool ApplyControlConfig(State& state, const NativeControlConfig& cfg, const char* context) {
    if (state.ControlConfig == nullptr) return false;
    std::string err;
    if (state.ControlConfig->Persistent()) {
        if (state.ControlConfig->Apply(cfg, &err)) {
            return true;
        }
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU %s save failed: %s\n", context, err.c_str());
        return state.ControlConfig->Preview(cfg, nullptr);
    }
    return state.ControlConfig->Preview(cfg, nullptr);
}

void PollBindingCaptureState(State& state, bool completedOrCancelledHint) {
    if (!state.ButtonMapCapturing) return;
    if (state.ControlConfig == nullptr) {
        state.ButtonMapCapturing = false;
        state.ButtonMapWaitRelease = true;
        return;
    }
    using Phase = ThreeDsRecomp::Input::BindingCapturePhase;
    const auto snap = state.ControlConfig->BindingCaptureStatus();
    if (snap.Phase == Phase::Complete) {
        const NativeGamepadButton captured = snap.Binding.Gamepad;
        state.ControlConfig->CancelBindingCapture();
        if (captured != NativeGamepadButton::None) {
            auto cfg = state.ControlConfig->Snapshot().Config;
            const size_t actionIdx = static_cast<size_t>(state.ButtonMapCaptureAction);
            if (actionIdx < cfg.Bindings.size()) {
                const NativeGamepadButton previous = cfg.Bindings[actionIdx].Gamepad;
                if (previous != captured) {
                    if (previous != NativeGamepadButton::None) {
                        ThreeDsRecomp::Input::SwapGamepadSources(cfg.Bindings, previous, captured);
                    } else {
                        for (auto& b : cfg.Bindings) {
                            if (b.Gamepad == captured) b.Gamepad = NativeGamepadButton::None;
                        }
                        cfg.Bindings[actionIdx].Gamepad = captured;
                    }
                    cfg.Profile = NativeControlProfile::Custom;
                    (void)ApplyControlConfig(state, cfg, "button_mapping");
                    StarboardCtr::HdRumble::TriggerPreset(
                        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.75F, 0.75F, true);
                    state.LogLines.push_back(
                        std::string("button_map_") + NativeControlActionName(state.ButtonMapCaptureAction) +
                        "=" + NativeGamepadButtonName(captured));
                }
            }
        }
        state.ButtonMapCapturing = false;
        state.ButtonMapWaitRelease = true;
        return;
    }
    if (snap.Phase == Phase::Cancelled || snap.Phase == Phase::Idle) {
        state.ButtonMapCapturing = false;
        state.ButtonMapWaitRelease = true;
        return;
    }
    const float elapsed =
        std::chrono::duration<float>(std::chrono::steady_clock::now() - state.ButtonMapCaptureStartedAt).count();
    if (elapsed >= kButtonMapCaptureTimeoutSeconds || completedOrCancelledHint) {
        state.ControlConfig->CancelBindingCapture();
        state.ButtonMapCapturing = false;
        state.ButtonMapWaitRelease = true;
    }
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
    {
        // Show FPS corner overlay: Off / Bottom left / Bottom right.
        // Backwards compatible with legacy config/fps_counter ("1" or empty = Bottom left,
        // "0" or absent = Off, "2" or "right" = Bottom right).
        Row row;
        row.Key = row.File = "fps_counter";
        row.Label = "Show FPS";
        row.When = Applies::Now;
        row.Values = {
            {"Off", std::nullopt, 0U},
            {"Bottom left", std::string("1"), 0U},
            {"Bottom right", std::string("2"), 0U},
        };
        const auto text = ReadSetting("fps_counter", "SM3DL_FPS_COUNTER");
        int value = 0;
        if (text.has_value()) {
            std::string trimmed = *text;
            while (!trimmed.empty() &&
                   (trimmed.back() == '\r' || trimmed.back() == '\n' || trimmed.back() == ' ')) {
                trimmed.pop_back();
            }
            if (trimmed.empty()) {
                value = 1;
            } else {
                const char c = trimmed[0];
                if (c == '0' || trimmed == "off" || trimmed == "OFF") {
                    value = 0;
                } else if (c == '2' || c == 'r' || c == 'R' || trimmed == "br" || trimmed == "BR") {
                    value = 2;
                } else {
                    value = 1;
                }
            }
        }
        row.Configured = row.Current = value;
        rows.push_back(std::move(row));
    }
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
        // Unified HD texture packs selector (Off / Half / Full; default Full).
        // Persisted cleanly to config/hd_textures ("0" when Off, deleted when On)
        // and config/hd_texture_scale ("half" when Half, deleted when Full) for
        // 100% backwards compatibility with existing user configs on disk.
        Row row;
        row.Key = "hd_textures";
        row.File.clear(); // Persisted manually in Apply().
        row.Label = "HD texture packs";
        row.When = Applies::Now;
        row.Values = {
            {"Off", std::string("0"), 0U},
            {"Half", std::string("half"), Ab::kHdTextures},
            {"Full", std::nullopt, Ab::kHdTextures},
        };
        const auto hdText = ReadSetting("hd_textures", "SM3DL_HD_TEXTURES");
        const auto scaleText = ReadSetting("hd_texture_scale", "SM3DL_HD_TEXTURE_SCALE");
        const int mode = ParseHdTexturePackMode(
            hdText.has_value() ? std::optional<std::string_view>(*hdText) : std::nullopt,
            scaleText.has_value() ? std::optional<std::string_view>(*scaleText) : std::nullopt);
        row.Configured = row.Current = mode;
        row.DefaultValue = 2;
        rows.push_back(std::move(row));
    }
    {
        // In-game PICA distance fog (on by default; "0"/"off"/"false" disables).
        const auto text = ReadSetting("distance_fog", "SM3DL_DISTANCE_FOG");
        const bool on = !IsExplicitOff(text);
        rows.push_back(OnOff("distance_fog", "Distance fog", Applies::Now, on, 0U, std::string("0")));
    }
    {
        // Hide course and world map HUD (shown when paused). Hidden from the
        // Settings UI while still honouring manual config/hide_hud files (default off).
        const auto text = ReadSetting("hide_hud", "SM3DL_HIDE_HUD");
        const bool on = text.has_value() && !IsExplicitOff(text);
        Row row = OnOff("hide_hud", "Hide HUD", Applies::Now, on, 0U);
        row.Hidden = true;
        rows.push_back(std::move(row));
    }
    {
        // Stick deadzones (0%..40% in 1% steps, default 0%) and interactive
        // controller button mapping (backed by NativeControlConfigRuntime and
        // persisted in sm3dl_controls.json).
        const auto& ctrl = Get().ControlConfig;
        const NativeControlConfig defaultCfg{};
        const NativeControlConfig cfg =
            ctrl != nullptr ? ctrl->Snapshot().Config : defaultCfg;
        rows.push_back(BuildDeadzoneSliderRow("left_stick_deadzone", "Left stick deadzone",
                                              cfg.MovementStickDeadZonePercent, ctrl == nullptr));
        rows.push_back(BuildDeadzoneSliderRow("right_stick_deadzone", "Right stick deadzone",
                                              cfg.LookStickDeadZonePercent, ctrl == nullptr));
        Row mapRow;
        mapRow.Key = "button_mapping";
        mapRow.File.clear();
        mapRow.Label = "Button mapping";
        mapRow.When = Applies::Now;
        mapRow.Hidden = (ctrl == nullptr);
        mapRow.Values = {{"Open", std::nullopt, 0U}};
        mapRow.Resettable = false;
        rows.push_back(std::move(mapRow));
    }
    {
        // Configurable shortcut combo to open/close the Settings menu (persisted
        // in config/menu_combo; default L3 + R3).
        Row row;
        row.Key = row.File = "menu_combo";
        row.Label = "Menu shortcut";
        row.When = Applies::Now;
        row.Values = {
            {ShortcutComboLabel(ShortcutCombo::L3R3), ShortcutComboFileText(ShortcutCombo::L3R3), 0U},
            {ShortcutComboLabel(ShortcutCombo::LRPlus), ShortcutComboFileText(ShortcutCombo::LRPlus), 0U},
            {ShortcutComboLabel(ShortcutCombo::LRMinus), ShortcutComboFileText(ShortcutCombo::LRMinus), 0U},
            {ShortcutComboLabel(ShortcutCombo::ZlZrMinus), ShortcutComboFileText(ShortcutCombo::ZlZrMinus), 0U},
        };
        const auto text = ReadSetting("menu_combo", "SM3DL_MENU_COMBO");
        const ShortcutCombo combo =
            text.has_value() ? ParseShortcutCombo(*text) : ShortcutCombo::L3R3;
        row.Configured = row.Current = static_cast<int>(combo);
        row.DefaultValue = 0;
        rows.push_back(std::move(row));
    }
    {
        // Dedicated Save states tab: 5 direct slot rows (Quick, Slot 1..4) plus
        // default-off Quick shortcuts toggle (L3 + L / R). Hidden automatically
        // when no SavestateLibrary is injected.
        const bool hasSavestates = Get().Savestates != nullptr;
        for (int s = 0; s < kSavestateSlotCount; ++s) {
            Row slotRow;
            slotRow.Key = kSavestateSlotKeys[static_cast<size_t>(s)];
            slotRow.File.clear();
            slotRow.Label = kSavestateSlotLabels[static_cast<size_t>(s)];
            slotRow.When = Applies::Now;
            slotRow.Hidden = !hasSavestates;
            slotRow.Values = {{"Empty", std::nullopt, 0U}};
            slotRow.Resettable = false;
            rows.push_back(std::move(slotRow));
        }
        Row shortcutsRow;
        shortcutsRow.Key = shortcutsRow.File = "savestate_shortcuts";
        shortcutsRow.Label = "Quick shortcuts";
        shortcutsRow.When = Applies::Now;
        shortcutsRow.Hidden = !hasSavestates;
        shortcutsRow.Values = {
            {"Off", std::nullopt, 0U},
            {"L3 + L / R", std::string("1"), 0U},
        };
        const auto text = ReadSetting("savestate_shortcuts", "SM3DL_SAVESTATE_SHORTCUTS");
        const bool enabled = text.has_value() && !text->empty() && !IsExplicitOff(text);
        shortcutsRow.Configured = shortcutsRow.Current = enabled ? 1 : 0;
        shortcutsRow.DefaultValue = 0;
        rows.push_back(std::move(shortcutsRow));
    }
    {
        // On by default: no file = on, 0 = off.
        const auto text = ReadSetting("motion_controls", "SM3DL_MOTION_CONTROLS");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("motion_controls", "Motion controls", Applies::Now, on, 0U, std::string("0")));
    }
    {
        // Course 3D camera distance: Close (1.15x) / Normal (1.0x, default) / Far (0.88x) / Very far (0.78x).
        // Keeps config file values (closer/wider/wide) backwards compatible with existing saves.
        Row row;
        row.Key = row.File = "camera_zoom";
        row.Label = "Camera distance";
        row.When = Applies::Now;
        row.Values = {
            {"Close", std::string("closer"), 0U},
            {"Normal", std::nullopt, 0U},
            {"Far", std::string("wider"), 0U},
            {"Very far", std::string("wide"), 0U},
        };
        const auto text = ReadSetting("camera_zoom", "SM3DL_CAMERA_ZOOM");
        int value = 1;
        if (text.has_value() && !text->empty()) {
            const char c = (*text)[0];
            if (c == 'c' || c == 'C' || c == '0') {
                value = 0;
            } else if (*text == "wider" || *text == "WIDER" || c == 'f' || c == 'F' || c == '2') {
                value = 2;
            } else if (*text == "wide" || *text == "WIDE" || c == 'v' || c == 'V' || c == '3') {
                value = 3;
            }
        }
        row.Configured = row.Current = value;
        row.DefaultValue = 1;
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
            {"Off", std::nullopt, 0U},
            {"X", std::string("x"), 0U},
            {"Y", std::string("y"), 0U},
            {"Both", std::string("both"), 0U},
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
        row.DefaultValue = 0;
        rows.push_back(std::move(row));
    }
    {
        // Six-axis gyroscope aiming sensitivity: low (0.65x) / normal (1.0x) / high (1.45x).
        Row row;
        row.Key = row.File = "gyro_sensitivity";
        row.Label = "Gyro sensitivity";
        row.When = Applies::Now;
        row.Values = {
            {"Low", std::string("low"), 0U},
            {"Normal", std::nullopt, 0U},
            {"High", std::string("high"), 0U},
        };
        const auto text = ReadSetting("gyro_sensitivity", "SM3DL_GYRO_SENSITIVITY");
        int value = 1;
        if (text.has_value() && !text->empty()) {
            const char c = (*text)[0];
            if (c == 'l' || c == 'L' || c == '0') value = 0;
            else if (c == 'h' || c == 'H' || c == '2') value = 2;
        }
        row.Configured = row.Current = value;
        row.DefaultValue = 1;
        rows.push_back(std::move(row));
    }
    {
        // Invert six-axis gyroscope axes: off / X / Y / both.
        Row row;
        row.Key = row.File = "invert_gyro";
        row.Label = "Invert gyro";
        row.When = Applies::Now;
        row.Values = {
            {"Off", std::nullopt, 0U},
            {"X", std::string("x"), 0U},
            {"Y", std::string("y"), 0U},
            {"Both", std::string("both"), 0U},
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
    {
        const auto& gw = Get().GatewayCheats;
        const auto& entries = gw.Entries();
        for (size_t idx = 0U; idx < entries.size(); ++idx) {
            const auto& entry = entries[idx];
            const std::string key = "gw_cheat_" + std::to_string(idx);
            Row row = OnOff(key.c_str(), entry.Name.c_str(), Applies::Now, entry.Enabled ? 1 : 0, 0U);
            row.File.clear(); // Persisted jointly in config/gateway_cheats.
            row.Category = "Cheats";
            if (entry.StaticCodePatch) {
                row.Description = "Requires ARM32 code patching (not supported yet)";
            } else if (!entry.Description.empty()) {
                row.Description = entry.Description;
            } else if (!gw.Discovery().SelectedFile.empty()) {
                row.Description = "Custom cheat from " + gw.Discovery().SelectedFile.filename().string();
            }
            rows.push_back(std::move(row));
        }
        if (entries.empty() && gw.Discovery().MismatchedTitleIdFiles > 0U &&
            !gw.Discovery().ExpectedTitleIdHex.empty()) {
            Row row;
            row.Key = "gw_cheat_mismatch";
            row.Label = "Custom cheats";
            row.When = Applies::Now;
            row.Category = "Cheats";
            row.Values = {{"Wrong region", std::nullopt, 0U}};
            row.Resettable = false;
            row.Description = "Expected " + gw.Discovery().ExpectedTitleIdHex + ".txt or cheats.txt in cheats/";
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
            {"Off", std::string("0"), 0U},
            {"Light", std::string("light"), 0U},
            {"Normal", std::nullopt, 0U},
            {"Strong", std::string("strong"), 0U},
        };
        const auto text = ReadSetting("rumble", "SM3DL_RUMBLE");
        const auto strength = text.has_value()
                                  ? StarboardCtr::ParseRumbleStrength(*text)
                                  : StarboardCtr::RumbleStrength::Normal;
        row.Configured = row.Current = static_cast<int>(strength);
        row.DefaultValue = static_cast<int>(StarboardCtr::RumbleStrength::Normal);
        rows.push_back(std::move(row));
    }
    {
        // Floating HUD relocation/composition toggle (on by default: no file = on, 0 = off).
        const auto text = ReadSetting("hud_overlay", "SM3DL_HUD_OVERLAY");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("hud_overlay", "HUD overlay", Applies::Now, on, 0U, std::string("0")));
    }
    {
        // Corner-anchored HUD size multiplier, remembered separately for
        // handheld (config/hud_scale_handheld) and docked (config/hud_scale_docked)
        // with fallback to legacy config/hud_scale.
        auto& st = Get();
        const auto legacy = ReadSetting("hud_scale", "SM3DL_HUD_SCALE");
        const auto hhText = ReadSetting("hud_scale_handheld", "SM3DL_HUD_SCALE_HANDHELD");
        const auto dockedText = ReadSetting("hud_scale_docked", "SM3DL_HUD_SCALE_DOCKED");
        st.HudScaleHandheldIdx = static_cast<int>(
            hhText.has_value() ? ParseCtrHudScaleIndex(*hhText)
                               : (legacy.has_value() ? ParseCtrHudScaleIndex(*legacy)
                                                     : kCtrHudDefaultScaleIndex));
        st.HudScaleDockedIdx = static_cast<int>(
            dockedText.has_value() ? ParseCtrHudScaleIndex(*dockedText)
                                   : (legacy.has_value() ? ParseCtrHudScaleIndex(*legacy)
                                                         : kCtrHudDefaultScaleIndex));
        Row row;
        row.Key = "hud_scale";
        // Persisted manually in Apply() to hud_scale_docked or hud_scale_handheld.
        row.File.clear();
        row.Label = "HUD size";
        row.When = Applies::Now;
        row.Values = {
            {"Compact", std::string("compact"), 0U},
            {"Normal", std::nullopt, 0U},
            {"Large", std::string("large"), 0U},
            {"Extra large", std::string("xlarge"), 0U},
        };
        row.Configured = row.Current = st.DockedMode ? st.HudScaleDockedIdx : st.HudScaleHandheldIdx;
        row.DefaultValue = static_cast<int>(kCtrHudDefaultScaleIndex);
        rows.push_back(std::move(row));
    }
    {
        // Bottom screen layout for dual-screen titles with CenteredOverlay:
        // - Titles with native LowerHudRegions: "Map display" ("Modal only" / "Corner minimap").
        // - Other dual-screen titles: "Bottom screen" ("Overlay" / "Corner").
        const auto& hooks = StarboardCtr::GetTitleHooks();
        const bool nativeHud =
            hooks.SelectProfile != nullptr && hooks.SelectProfile(std::nullopt).HasLowerHudRegions();
        Row row;
        row.Key = row.File = "bottom_screen_style";
        row.Label = nativeHud ? "Map display" : "Bottom screen";
        row.When = Applies::Now;
        if (nativeHud) {
            row.Values = {{"Modal only", std::nullopt, 0U}, {"Corner minimap", std::string("corner"), 0U}};
        } else {
            row.Values = {{"Overlay", std::nullopt, 0U}, {"Corner", std::string("corner"), 0U}};
        }
        const auto text = ReadSetting("bottom_screen_style", "SM3DL_BOTTOM_SCREEN_STYLE");
        int value = 0;
        if (text.has_value() && !text->empty()) {
            const char c = (*text)[0];
            if (c == 'c' || c == 'C' || c == '1') {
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
        Row row = OnOff("shader_fast", "Fast shaders", Applies::Now, on, Ab::kShader, std::string("0"));
#if !defined(__SWITCH__)
        row.DefaultValue = 0;
#endif
        rows.push_back(std::move(row));
    }
    rows.push_back(OnOff("sky_last", "Sky after solid ground", Applies::Now,
                         OnUnlessZero(ReadSetting("sky_last", "SM3DL_SKY_LAST")), Ab::kSkyLast));
    {
        // 60 FPS visual lead: Smooth (0, pure delay) / Balanced (default, half-step lead,
        // zero extrapolation) / Low (1, full lead cutting 1 frame of 60 FPS delay).
        // Hidden from Settings UI so Balanced (HalfLead) is locked globally by default
        // while still honouring manual config/fps60_lead files for testing.
        Row row;
        row.Key = row.File = "fps60_lead";
        row.Label = "Input latency";
        row.When = Applies::Now;
        // Half-step lead ("Balanced") is the default: "Smooth" writes 0, "Balanced" removes the file.
        row.Values = {{"Smooth", std::string("0"), 0U}, {"Balanced", std::nullopt, Ab::kHalfLead}, {"Low", std::string("1"), Ab::kLead}};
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
        row.DefaultValue = 1;
        row.Hidden = true;
        rows.push_back(std::move(row));
    }
    {
        const auto text = ReadSetting("input_frame_delay", "SM3DL_INPUT_FRAME_DELAY");
#if defined(__SWITCH__)
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
#else
        const bool on = text.has_value() && !text->empty() && (*text)[0] == '1';
#endif
        Row row = OnOff("input_frame_delay", "Read input later", Applies::Now,
                        on, Ab::kFrameDelay, std::string("0"));
#if !defined(__SWITCH__)
        row.DefaultValue = 0;
#endif
        rows.push_back(std::move(row));
    }
    {
        // No file = auto since 2026-11-29 (the console keeps the pass where it
        // measures it faster): auto removes the file. The row sets the mode
        // itself (three values; the cycle bit only turns it around).
        Row row;
        row.Key = row.File = "depth_prepass";
        row.Label = "Depth-only pass first";
        row.When = Applies::Now;
        row.Values = {{"Auto", std::nullopt, 0U}, {"Off", std::string("0"), 0U}, {"On", std::string("1"), 0U}};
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
        row.DefaultValue = 1;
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
        row.Values = {{"Off", std::nullopt, 0U},
                      {"Right stick", std::string("stick"), 0U},
                      {"Gentle sway", std::string("sway"), 0U}};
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
        row.Values = {{"Off", std::string("0"), 0U},
                      {"On", std::nullopt, Ab::kClip},
                      {"Tight", std::string("2"), Ab::kClip | Ab::kTightClip}};
        const auto text = ReadSetting("single_screen_clip", "SM3DL_SINGLE_SCREEN_CLIP");
        int value = 1;
        if (text.has_value() && !text->empty()) value = (*text)[0] == '0' ? 0 : (*text)[0] == '2' ? 2 : 1;
        row.Configured = row.Current = value;
        row.DefaultValue = 1;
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
        // Master, Music, and SFX output volumes (0..100 in 10% steps; 100% is
        // the default with no file). Music and SFX separate streamed BGM voices
        // from one-shot/looping sound effects directly in the DSP mixer.
        auto makeVolumeRow = [](const char* key, const char* label, const char* env) {
            Row row;
            row.Key = row.File = key;
            row.Label = label;
            row.When = Applies::Now;
            row.IsSlider = true;
            row.Values = {
                {"Off", std::string("0"), 0U},   {"10%", std::string("10"), 0U},
                {"20%", std::string("20"), 0U},  {"30%", std::string("30"), 0U},
                {"40%", std::string("40"), 0U},  {"50%", std::string("50"), 0U},
                {"60%", std::string("60"), 0U},  {"70%", std::string("70"), 0U},
                {"80%", std::string("80"), 0U},  {"90%", std::string("90"), 0U},
                {"100%", std::nullopt, 0U},
            };
            const auto text = ReadSetting(key, env);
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
            row.DefaultValue = 10;
            return row;
        };
        rows.push_back(makeVolumeRow("audio_volume", "Overall volume", "SM3DL_AUDIO_VOLUME"));
        rows.push_back(makeVolumeRow("audio_music_volume", "Music", "SM3DL_AUDIO_MUSIC_VOLUME"));
        rows.push_back(makeVolumeRow("audio_sfx_volume", "Sound effects", "SM3DL_AUDIO_SFX_VOLUME"));
    }
    {
        // config/audio_target_frames: frames the sound queue is held at
        // (48 kHz). Shorter (2048 frames = ~42.7 ms) is the default on Switch;
        // normal (4800 frames = 100 ms) adds extra headroom for slow cards.
        Row row;
        row.Key = row.File = "audio_target_frames";
        row.Label = "Sound delay";
        row.When = Applies::Now;
        row.Values = {{"Normal", std::string("4800"), 0U}, {"Shorter", std::nullopt, 0U},
                      {"Shortest", std::string("1280"), 0U}};
        const auto text = ReadSetting("audio_target_frames", "SM3DL_AUDIO_TARGET_FRAMES");
        int value = 1;
        if (text.has_value()) {
            const long frames = std::strtol(text->c_str(), nullptr, 10);
            if (frames >= 512 && frames <= 1664) value = 2;
            else if (frames > 3072) value = 0;
            else value = 1;
        }
        row.Configured = row.Current = value;
        row.DefaultValue = 1;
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
        // Multi-language selector (hidden on single-language dumps): Auto follows
        // Switch system language (or falls back to English/first available).
        const auto& available = Get().AvailableLanguages;
        if (available.size() > 1U) {
            Row row;
            row.Key = row.File = "language";
            row.Label = "Language";
            row.When = Applies::NextStart;
            row.Values.reserve(available.size() + 1U);
            row.Values.push_back({"Auto", std::nullopt, 0U});
            for (const auto& lang : available) {
                row.Values.push_back({lang.Label, lang.Code, 0U});
            }
            int current = 0;
            if (const auto text = ReadSetting("language", "SM3DL_LANGUAGE"); text.has_value()) {
                std::string trimmed = *text;
                while (!trimmed.empty() &&
                       (trimmed.back() == '\r' || trimmed.back() == '\n' ||
                        trimmed.back() == ' ' || trimmed.back() == '\t')) {
                    trimmed.pop_back();
                }
                size_t start = 0U;
                while (start < trimmed.size() && (trimmed[start] == ' ' || trimmed[start] == '\t')) {
                    ++start;
                }
                trimmed.erase(0U, start);
                for (size_t i = 0U; i < available.size(); ++i) {
                    if (available[i].Code == trimmed) {
                        current = static_cast<int>(i + 1U);
                        break;
                    }
                }
            }
            row.Configured = row.Current = current;
            rows.push_back(std::move(row));
        }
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
        row.Values = {{"Open", std::nullopt, 0U}};
        row.Resettable = false;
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
        // config/update_channel: absent/stable = stable releases (/releases/latest/);
        // "prerelease" = rolling pre-release builds (/releases/download/prerelease/).
        // Pre-release option stays locked until unlocked via the 7-press Easter egg
        // (persisted in config/dev_mode) or pre-configured on SD.
        const auto devFile = ReadSetting("dev_mode", nullptr);
        const auto chanFile = ReadSetting("update_channel", nullptr);
        const std::string chanTrimmed = chanFile.has_value() ? TrimLine(*chanFile) : std::string{};
        const bool preConfigured = (chanTrimmed == "prerelease" || chanTrimmed == "pre-release" ||
                                    chanTrimmed == "beta" || chanTrimmed == "1");
        const bool devUnlocked = OnUnlessZero(devFile) || preConfigured;
        Get().DevModeUnlocked = devUnlocked;

        Row row;
        row.Key = row.File = "update_channel";
        row.Label = "Update channel";
        row.When = Applies::Now;
        if (devUnlocked) {
            row.Values = {{"Stable", std::nullopt, 0U}, {"Pre-release", std::string("prerelease"), 0U}};
            row.Configured = row.Current = preConfigured ? 1 : 0;
        } else {
            row.Values = {{"Stable", std::nullopt, 0U}};
            row.Configured = row.Current = 0;
        }
        row.DefaultValue = 0;
        row.Resettable = devUnlocked;
        rows.push_back(std::move(row));
    }
    {
        // Developer-only version switcher: hidden until dev_mode is unlocked.
        // Never persisted to disk so a test rollback never pins updates permanently.
        Row row;
        row.Key = "update_version";
        row.Label = "Target version";
        row.When = Applies::Now;
        row.Hidden = !Get().DevModeUnlocked;
        row.Values = {{"Channel latest", std::nullopt, 0U}};
        row.Configured = row.Current = 0;
        row.Resettable = false;
        rows.push_back(std::move(row));
    }
    {
        Row row;
        row.Key = "check_updates";
        row.Label = "Update game";
        row.When = Applies::Now;
        row.Values = {{"Update", std::nullopt, 0U}};
        row.Resettable = false;
        rows.push_back(std::move(row));
    }
#endif
    // Categorised player-facing menu: Display, optional Appearance, Controls,
    // Audio, optional Cheats, System, plus any custom per-title categories.
    // Every remaining developer/A-B row sits under Advanced (hidden unless
    // config/settings_menu_all is present).
    const auto& titleHooks = StarboardCtr::GetTitleHooks();
    std::vector<TitleRowPlacement> titleRows =
        AppendTitleHookRows(rows, titleHooks, [](const char* file, const char* env) {
            return ReadSetting(file, env);
        });
    const bool native60 = titleHooks.Native60Hz;
    const bool hasRumble = !titleHooks.DspHaptics.empty();
    const bool showMii = titleHooks.ShowMiiSettings;
    const auto profile =
        titleHooks.SelectProfile != nullptr ? titleHooks.SelectProfile(std::nullopt) : CtrTitleProfile{};
    const bool singleScreen = profile.SingleScreen;
    const bool hasLowerHud = profile.HasLowerHudRegions();
    const bool hasHudOverlay = profile.HasLowerHudRegions() || profile.HasUpperHudRegions();

    std::vector<RowPlacement> placements;
    const auto pushTitleRowsForCategory = [&](std::string_view category) {
        PushTitleRowsForCategory(titleRows, category, placements);
    };
    // --- Display ---
    if (!native60) {
        placements.push_back({"fps60", "Display", "Run at 60 FPS (next start)"});
        placements.push_back({"dynamic_resolution", "Display", "Lower resolution in heavy scenes to hold 60 FPS"});
    }
    placements.push_back({"fxaa", "Display", "Soften jagged 3D edges"});
    placements.push_back({"distance_fog", "Display", "Show in-game distance fog"});
    placements.push_back({"ui_upscale", "Display", "Sharpen 2D menus and HUD artwork"});
    placements.push_back({"hd_textures", "Display", ""});
    if (hasHudOverlay) {
        placements.push_back({"hud_overlay", "Display", "Relocate floating HUD elements onto the wide screen"});
    }
    if (singleScreen || hasHudOverlay) {
        placements.push_back({"hud_scale", "Display", "Adjust the size of on-screen HUD elements"});
    }
    placements.push_back({"hide_hud", "Display",
                          singleScreen ? "Hide course and world map HUD (shown when paused)"
                                       : "Hide gameplay HUD elements"});
    if (native60 || (!singleScreen && profile.BottomScreenCenteredOverlay)) {
        placements.push_back({"bottom_screen_style", "Display",
                              hasLowerHud ? "Choose between modal map or corner minimap"
                                          : "Choose how the lower screen is shown"});
    }
    pushTitleRowsForCategory("Display");
    placements.push_back({"fps_counter", "Display", "Show the FPS counter in a bottom corner"});

    // --- Appearance (opt-in per title; hidden automatically when no rows are registered) ---
    pushTitleRowsForCategory("Appearance");

    // --- Controls ---
    placements.push_back({"button_mapping", "Controls", "Customise controller button layout"});
    placements.push_back({"menu_combo", "Controls", "Button combo held 0.5s to open this menu"});
    placements.push_back({"left_stick_deadzone", "Controls", "Ignore small resting movement on the left stick"});
    placements.push_back({"right_stick_deadzone", "Controls", "Ignore small resting movement on the right stick"});
    if (hasRumble) {
        placements.push_back({"rumble", "Controls", "Controller vibration strength"});
    }
    placements.push_back({"fps60_lead", "Controls", "Balanced is default, Low cuts 1 frame of 60 FPS delay"});
    if (singleScreen) {
        placements.push_back({"camera_zoom", "Controls", "Adjust how far back the camera sits"});
        placements.push_back({"invert_camera", "Controls", "Flip the right-stick camera axes"});
    }
    placements.push_back({"motion_controls", "Controls", "Use motion controls for aiming"});
    placements.push_back({"gyro_sensitivity", "Controls", "Adjust motion aiming speed"});
    placements.push_back({"invert_gyro", "Controls", "Flip the motion aiming axes"});
    if (singleScreen) {
        placements.push_back({"button_hints", "Controls", "Show Switch button icons on HUD shortcuts"});
    }
    pushTitleRowsForCategory("Controls");

    // --- Audio ---
    placements.push_back({"audio_volume", "Audio", "Adjust overall volume"});
    placements.push_back({"audio_music_volume", "Audio", "Adjust background music volume"});
    placements.push_back({"audio_sfx_volume", "Audio", "Adjust sound effects volume"});
    pushTitleRowsForCategory("Audio");

    // --- Cheats (opt-in per title; every row defaults to off) ---
    pushTitleRowsForCategory("Cheats");
    {
        const auto& gw = Get().GatewayCheats;
        for (size_t idx = 0U; idx < gw.Entries().size(); ++idx) {
            placements.push_back({"gw_cheat_" + std::to_string(idx), "Cheats", ""});
        }
        if (gw.Entries().empty() && gw.Discovery().MismatchedTitleIdFiles > 0U) {
            placements.push_back({"gw_cheat_mismatch", "Cheats", ""});
        }
    }

    // --- Save states (shown automatically whenever SavestateLibrary is injected) ---
    for (int s = 0; s < kSavestateSlotCount; ++s) {
        placements.push_back({kSavestateSlotKeys[static_cast<size_t>(s)], "Save states", ""});
    }
    placements.push_back({"savestate_shortcuts", "Save states",
                          "Hold L3 + L to quick-save, L3 + R to quick-load (Off by default)"});

    // --- System ---
    if (Get().AvailableLanguages.size() > 1U) {
        placements.push_back({"language", "System", "Game language (applies on next launch)"});
    }
    if (showMii) {
        placements.push_back({"mii", "System", ""});
#if defined(__SWITCH__)
        placements.push_back({"edit_miis", "System", "Create or edit Miis in the Switch Mii Editor"});
#endif
    }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    placements.push_back({"auto_update_check", "System", "Check for new releases on launch"});
    placements.push_back({"update_channel", "System", "Receiving stable releases"});
    placements.push_back({"update_version", "System", "Choose a specific version or follow the active channel"});
    placements.push_back({"check_updates", "System", "Download and install updates on your Switch"});
#endif
    pushTitleRowsForCategory("System");

    // Preserve any additional custom non-empty categories registered by a title
    // before sweeping unplaced developer rows into hidden Advanced.
    PushRemainingCustomTitleCategories(titleRows, placements);

    const bool listAll = ReadSetting("settings_menu_all", "SM3DL_SETTINGS_MENU_ALL").has_value();
    return ApplyRowPlacements(std::move(rows), placements, listAll);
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

// The rows' font is baked at two sizes so neither 1080p docked nor 720p
// handheld heavily downsamples the texture atlas without mipmaps: Body (32 px)
// handles headers and 1080p rows, while BodySmall (18 px) handles 720p rows,
// descriptions and footers near 1:1 texel scale.
constexpr float kBodyFontLargePixels = 32.0F;
constexpr float kBodyFontSmallPixels = 18.0F;
constexpr float kBodyFontSmallCutoffPixels = 22.0F;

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
void AddSystemBodyFonts(GameFonts& fonts) {
    fonts.Body = nullptr;
    fonts.BodySmall = nullptr;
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
        return;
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
        return;
    }
    ImFontConfig largeConfig;
    largeConfig.FontDataOwnedByAtlas = false;
    largeConfig.OversampleH = 2;
    largeConfig.OversampleV = 2;
    largeConfig.PixelSnapH = true;
    std::snprintf(largeConfig.Name, sizeof(largeConfig.Name), "%s", "MenuBody");
    fonts.Body = ImGui::GetIO().Fonts->AddFontFromMemoryTTF(data.data(), static_cast<int>(data.size()),
                                                            kBodyFontLargePixels, &largeConfig);

    ImFontConfig smallConfig;
    smallConfig.FontDataOwnedByAtlas = false;
    smallConfig.OversampleH = 3;
    smallConfig.OversampleV = 2;
    smallConfig.PixelSnapH = true;
    std::snprintf(smallConfig.Name, sizeof(smallConfig.Name), "%s", "MenuBodySmall");
    fonts.BodySmall = ImGui::GetIO().Fonts->AddFontFromMemoryTTF(data.data(), static_cast<int>(data.size()),
                                                                 kBodyFontSmallPixels, &smallConfig);
    std::fprintf(stderr, "SM3DL_SETTINGS_MENU body font: %s (%zu bytes, 32px+18px)%s\n", source, data.size(),
                 fonts.Body != nullptr ? "" : " not added");
}

void LoadFonts(const std::filesystem::path& image, uint64_t offset, uint64_t size) {
    const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
    const std::vector<std::string_view> archives = titleId.GameFontArchives();
    if (archives.empty() || titleId.TitleFontName.empty() || titleId.TextFontName.empty()) {
        ImGuiIO& io = ImGui::GetIO();
        if (!io.Fonts->Locked) {
            AddSystemBodyFonts(Get().Fonts);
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
    AddSystemBodyFonts(fonts);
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

#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
std::string ResolveUpdaterBaseStableUrl() {
    const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
    std::string stableUrl;
#if defined(SM3DL_SWITCH_UPDATE_MANIFEST_URL)
    stableUrl = SM3DL_SWITCH_UPDATE_MANIFEST_URL;
#endif
    if (stableUrl.empty() && !titleId.DefaultUpdaterManifestUrl.empty()) {
        stableUrl = std::string(titleId.DefaultUpdaterManifestUrl);
    }
    return stableUrl;
}

std::string ResolveUpdaterManifestUrl(bool prereleaseChannel, bool ignoreUrlOverride = false) {
    if (!ignoreUrlOverride) {
        if (const auto configuredUrl = ReadSetting("update_url", nullptr); configuredUrl.has_value()) {
            const std::string trimmed = TrimLine(*configuredUrl);
            if (!trimmed.empty()) return trimmed;
        }
    }
    const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
    const std::string stableUrl = ResolveUpdaterBaseStableUrl();
    if (prereleaseChannel) {
        if (!titleId.DefaultPrereleaseManifestUrl.empty()) {
            return std::string(titleId.DefaultPrereleaseManifestUrl);
        }
        if (const std::string derived = DeriveSwitchPrereleaseManifestUrl(stableUrl); !derived.empty()) {
            return derived;
        }
    }
    return stableUrl;
}

void StartReleaseListFetch(State& state) {
    {
        std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
        if (state.ReleaseListLoading) return;
        state.ReleaseListLoading = true;
        state.ReleaseListError.clear();
        state.ReleaseListPendingApply = false;
    }
    JoinReleaseListThread(state);
    const std::string stableUrl = ResolveUpdaterBaseStableUrl();
    const std::string apiUrl = DeriveSwitchReleasesApiUrl(stableUrl);
    const std::string assetName = ExtractSwitchManifestAssetName(stableUrl);
    if (apiUrl.empty() || assetName.empty()) {
        std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
        state.ReleaseListLoading = false;
        state.ReleaseListError = "No GitHub repository configured";
        state.ReleaseListPendingApply = true;
        return;
    }
    std::atomic<bool>* cancelFlag = &state.UpdaterCancel;
    try {
        state.ReleaseListThread = std::thread([&state, apiUrl, assetName, cancelFlag]() {
            std::vector<SwitchReleaseListEntry> fetched;
            std::string err;
            const bool ok = FetchSwitchReleaseListHttps(apiUrl, assetName, fetched, &err, cancelFlag);
            std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
            state.ReleaseListLoading = false;
            if (ok) {
                state.ReleaseListEntries = std::move(fetched);
                state.ReleaseListLoaded = true;
                state.ReleaseListError.clear();
            } else {
                state.ReleaseListError = err.empty() ? "Could not fetch releases from GitHub" : err;
            }
            state.ReleaseListPendingApply = true;
        });
    } catch (...) {
        std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
        state.ReleaseListLoading = false;
        state.ReleaseListError = "Could not start release fetch thread";
        state.ReleaseListPendingApply = true;
    }
}

void ApplyPendingReleaseList(State& state) {
    std::vector<SwitchReleaseListEntry> entries;
    bool loaded = false;
    {
        std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
        if (!state.ReleaseListPendingApply) return;
        state.ReleaseListPendingApply = false;
        entries = state.ReleaseListEntries;
        loaded = state.ReleaseListLoaded;
    }
    if (!loaded || entries.empty()) return;
    std::vector<Value> values;
    values.reserve(entries.size() + 1U);
    values.push_back({"Channel latest", std::nullopt, 0U});
    int activeIdx = 0;
    for (size_t i = 0U; i < entries.size(); ++i) {
        values.push_back({entries[i].Label, std::nullopt, 0U});
        if (!state.SelectedReleaseManifestUrl.empty() &&
            entries[i].ManifestUrl == state.SelectedReleaseManifestUrl) {
            activeIdx = static_cast<int>(i + 1U);
        }
    }
    (void)state.TheMenu.ReplaceRowValues("update_version", std::move(values), activeIdx);
    if (state.VersionDropdownOpen) {
        const Row* verRow = state.TheMenu.Find("update_version");
        const int count = verRow != nullptr ? static_cast<int>(verRow->Values.size()) : 1;
        state.VersionDropdownCursor = std::clamp(activeIdx, 0, std::max(0, count - 1));
    }
}

void ApplySelectedTargetVersion(State& state, int chosenIndex) {
    if (!state.DevModeUnlocked) return;
    std::string selectedUrl;
    {
        std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
        if (chosenIndex > 0 && static_cast<size_t>(chosenIndex - 1) < state.ReleaseListEntries.size()) {
            selectedUrl = state.ReleaseListEntries[static_cast<size_t>(chosenIndex - 1)].ManifestUrl;
        }
    }
    (void)state.TheMenu.OverrideAtStart("update_version", chosenIndex);
    state.SelectedReleaseManifestUrl = selectedUrl;
    if (state.Updater != nullptr) {
        state.Updater->SetAllowDowngrade(true);
        if (!selectedUrl.empty()) {
            state.Updater->SetManifestUrl(selectedUrl);
        } else {
            const Row* chanRow = state.TheMenu.Find("update_channel");
            const bool prereleaseChannel = chanRow != nullptr && chanRow->Current == 1;
            state.Updater->SetManifestUrl(ResolveUpdaterManifestUrl(prereleaseChannel, true));
        }
    }
    StarboardCtr::HdRumble::TriggerPreset(
        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.75F, 0.75F, true);
}
#endif

void Apply(State& state, const Change& change) {
    const Row& row = state.TheMenu.Rows()[change.RowIndex];
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    if (row.Key == "update_channel") {
        if (!state.DevModeUnlocked) {
            constexpr int kUnlockTaps = 7;
            ++state.DevUnlockTaps;
            if (state.DevUnlockTaps >= kUnlockTaps) {
                state.DevModeUnlocked = true;
                state.DevUnlockTaps = 0;
                state.DevJustUnlocked = true;
                if (!state.ConfigDirectory.empty()) {
                    WriteSettingFile(state.ConfigDirectory + "dev_mode", std::string("1"));
                }
                StarboardCtr::HdRumble::TriggerPreset(
                    StarboardCtr::HdRumblePreset::SettingsConfirm, 1.0F, 1.0F, true);
                state.TheMenu.ReplaceRowValues(
                    "update_channel",
                    {{"Stable", std::nullopt, 0U}, {"Pre-release", std::string("prerelease"), 0U}}, 0);
                state.TheMenu.SetRowHidden("update_version", false);
                if (state.Updater != nullptr) {
                    state.Updater->SetAllowDowngrade(true);
                }
                StartReleaseListFetch(state);
                state.LogLines.push_back("dev_mode=unlocked");
            }
            return;
        }
        state.DevJustUnlocked = false;
        state.SelectedReleaseManifestUrl.clear();
        if (const Row* verRow = state.TheMenu.Find("update_version"); verRow != nullptr && !verRow->Values.empty()) {
            (void)state.TheMenu.OverrideAtStart("update_version", 0);
        }
        if (!state.ConfigDirectory.empty()) {
            WriteSettingFile(state.ConfigDirectory + "update_url", std::nullopt);
        }
        if (state.Updater != nullptr) {
            state.Updater->SetAllowDowngrade(true);
            state.Updater->SetManifestUrl(ResolveUpdaterManifestUrl(row.Current == 1, true));
        }
    }
    if (row.Key == "update_version") {
        if (!state.DevModeUnlocked) return;
        bool needFetch = false;
        std::string selectedUrl;
        {
            std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
            if (!state.ReleaseListLoaded || state.ReleaseListEntries.empty()) {
                needFetch = !state.ReleaseListLoading;
            } else if (row.Current > 0 && static_cast<size_t>(row.Current - 1) < state.ReleaseListEntries.size()) {
                selectedUrl = state.ReleaseListEntries[static_cast<size_t>(row.Current - 1)].ManifestUrl;
            }
        }
        if (needFetch) {
            StartReleaseListFetch(state);
            return;
        }
        state.SelectedReleaseManifestUrl = selectedUrl;
        if (state.Updater != nullptr) {
            state.Updater->SetAllowDowngrade(true);
            if (!selectedUrl.empty()) {
                state.Updater->SetManifestUrl(selectedUrl);
            } else {
                const Row* chanRow = state.TheMenu.Find("update_channel");
                const bool prereleaseChannel = chanRow != nullptr && chanRow->Current == 1;
                state.Updater->SetManifestUrl(ResolveUpdaterManifestUrl(prereleaseChannel, true));
            }
        }
        return;
    }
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
        if (state.MiiEditorPendingFrames == 0 && !state.MiiEditorRequested) {
            // Render two frames showing "Opening..." before Horizon OS launches the applet.
            state.MiiEditorPendingFrames = 2;
            state.LogLines.push_back("edit_miis=open");
        }
        return;
    }
#if defined(__SWITCH__)
    if (row.Key == "hd_textures" && !Fast::Deko3d::HasInstalledTexturePack()) {
        // Keep the setting untouched until the player installs a texture pack.
        state.TheMenu.OverrideAtStart(row.Key, row.Configured);
        return;
    }
#endif
    if (row.Key == "button_mapping") {
        if (state.ControlConfig != nullptr) {
            state.ButtonMapOpen = true;
            state.ButtonMapWaitRelease = true;
            state.ButtonMapSelected = 0;
            state.ButtonMapScroll = 0;
            state.ButtonMapCapturing = false;
            state.ButtonMapPrevA = true;
            state.ButtonMapPrevB = false;
            state.ButtonMapMoveDir = 0;
            state.ButtonMapMoveSeconds = 0.0;
            state.ButtonMapMoveRepeats = 0;
        }
        return;
    }
    if (row.Key == "left_stick_deadzone" || row.Key == "right_stick_deadzone") {
        if (state.ControlConfig != nullptr) {
            const int32_t pct = DeadzonePercentForIndex(row.Current);
            auto cfg = state.ControlConfig->Snapshot().Config;
            if (row.Key == "left_stick_deadzone") {
                cfg.MovementStickDeadZonePercent = pct;
            } else {
                cfg.LookStickDeadZonePercent = pct;
            }
            (void)ApplyControlConfig(state, cfg, row.Key.c_str());
            state.LogLines.push_back(row.Key + "=" + std::to_string(pct));
        }
        return;
    }
    if (const int slot = SavestateSlotIndexFromKey(row.Key); slot >= 0) {
        if (state.Savestates != nullptr) {
            const auto path = SavestateSlotPath(*state.Savestates, slot);
            std::error_code ec;
            const bool exists = std::filesystem::is_regular_file(path, ec) && !ec;
            state.SavestateSlotInfos[static_cast<size_t>(slot)].Occupied = exists;
            QueueInteractiveSavestate(
                state, exists ? SavestateRequestKind::Load : SavestateRequestKind::Save, slot);
        }
        return;
    }
    if (row.Key == "savestate_shortcuts") {
        state.SavestateShortcuts = (row.Current == 1);
    }
    if (row.Key == "menu_combo") {
        state.TheMenu.SetShortcutCombo(
            static_cast<ShortcutCombo>(std::clamp(row.Current, 0, 3)));
    }
    if (row.Key == "mii") {
        if (StarboardCtr::MiiBridge::HasBridgeMiis()) {
            StarboardCtr::MiiBridge::SelectByIndex(static_cast<size_t>(std::max(0, row.Current)));
            (void)StarboardCtr::MiiBridge::SyncKnownDatabaseFile();
        }
    }
    Ab::gState.MenuBits.store(state.TheMenu.MenuBits(), std::memory_order_relaxed);
    Ab::gState.MenuTouched.store(state.TheMenu.TouchedBits(), std::memory_order_relaxed);
    if (row.Key == "fps_counter") state.FpsCounterPosition = std::clamp(row.Current, 0, 2);
    if (row.Key == "gpu_time_overlay") state.GpuTime = row.Current == 1;
    if (row.Key == "button_hints") state.ButtonHints = row.Current == 1;
    if (row.Key == "hide_hud") {
        state.HideHud = row.Current == 1;
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "distance_fog") {
        state.DistanceFog = row.Current == 1;
        Sm3dlNativeGame::SetPicaDistanceFogEnabled(state.DistanceFog);
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "fxaa" || row.Key == "ui_upscale") {
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "hd_textures") {
        const uint8_t shift = (row.Current == 1) ? 1U : 0U;
        state.HdTextureScaleShift = shift;
        Fast::Deko3d::SetTexturePackDownscaleShift(shift);
        Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetDownscaleShift(shift);
        if (!state.ConfigDirectory.empty()) {
            if (row.Current == 0) {
                WriteSettingFile(state.ConfigDirectory + "hd_textures", std::string("0"));
            } else if (row.Current == 1) {
                WriteSettingFile(state.ConfigDirectory + "hd_textures", std::nullopt);
                WriteSettingFile(state.ConfigDirectory + "hd_texture_scale", std::string("half"));
            } else {
                WriteSettingFile(state.ConfigDirectory + "hd_textures", std::nullopt);
                WriteSettingFile(state.ConfigDirectory + "hd_texture_scale", std::nullopt);
            }
        }
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "motion_controls") state.MotionControls = row.Current == 1;
    if (row.Key == "camera_zoom") {
        constexpr std::array<float, 4> kZooms{1.15F, 1.0F, 0.88F, 0.78F};
        state.CameraZoom = kZooms[static_cast<size_t>(std::clamp(row.Current, 0, 3))];
        BumpLiveDisplayRevision(state);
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
    if (DispatchTitleHookSettingChange(row, StarboardCtr::GetTitleHooks()) &&
        row.Source == RowSource::TitleSetting) {
        BumpLiveDisplayRevision(state);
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
    if (row.Key == "hud_overlay") {
        state.HudOverlay = row.Current == 1;
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "hud_scale") {
        const int clamped = std::clamp(row.Current, 0, static_cast<int>(kCtrHudScalePresetCount) - 1);
        const char* modeFile = state.DockedMode ? "hud_scale_docked" : "hud_scale_handheld";
        if (state.DockedMode) {
            state.HudScaleDockedIdx = clamped;
        } else {
            state.HudScaleHandheldIdx = clamped;
        }
        if (!state.ConfigDirectory.empty()) {
            WriteSettingFile(state.ConfigDirectory + modeFile, state.TheMenu.FileText(change.RowIndex));
        }
        BumpLiveDisplayRevision(state);
        std::string value = row.Values[static_cast<size_t>(clamped)].Name;
        std::replace(value.begin(), value.end(), ' ', '_');
        state.LogLines.push_back(std::string(modeFile) + "=" + value);
        return;
    }
    if (row.Key == "bottom_screen_style") {
        state.BottomScreenStyle = row.Current;
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "interp_weak_pairs") SetSm3dlPicaVisualWeakPairPolicy(row.Current);
    if (row.Key == "depth_prepass") SetSm3dlPicaDepthPrepassMenuValue(row.Current);
    if (row.Key == "audio_volume") {
        SetHostAudioVolumePercent(row.Current * 10);
    }
    if (row.Key == "audio_music_volume") {
        SetDspMusicVolumePercent(row.Current * 10);
    }
    if (row.Key == "audio_sfx_volume") {
        SetDspSfxVolumePercent(row.Current * 10);
    }
    if (row.Key == "audio_target_frames") {
        SetHostAudioTargetFramesOverride(row.Current == 0   ? 4800
                                         : row.Current == 1 ? 2048
                                                            : 1280);
    }
    if (row.Key == "gw_cheat_mismatch") {
        return;
    }
    if (row.Key.rfind("gw_cheat_", 0U) == 0U) {
        const size_t idx = static_cast<size_t>(std::strtoull(row.Key.c_str() + 9U, nullptr, 10));
        const auto& entries = state.GatewayCheats.Entries();
        if (idx < entries.size() && (entries[idx].StaticCodePatch || entries[idx].HitCodePatch)) {
            state.TheMenu.OverrideAtStart(row.Key, 0);
            state.GatewayCheats.SetEnabled(idx, false);
            return;
        }
        state.GatewayCheats.SetEnabled(idx, row.Current == 1);
        if (!state.ConfigDirectory.empty()) {
            std::string enabledList;
            for (const auto& entry : state.GatewayCheats.Entries()) {
                if (entry.Enabled) {
                    enabledList += entry.Name;
                    enabledList.push_back('\n');
                }
            }
            WriteSettingFile(state.ConfigDirectory + "gateway_cheats",
                             enabledList.empty() ? std::nullopt : std::optional<std::string>(enabledList));
        }
        state.LogLines.push_back(row.Key + "=" + (row.Current == 1 ? "on" : "off"));
        return;
    }
    if (!state.ConfigDirectory.empty() && !row.File.empty()) {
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
    const ImVec2 snapped(std::round(position.x), std::round(position.y));
    list->AddText(font != nullptr ? font : ImGui::GetFont(), size, snapped, colour, text);
}

// The message font's strokes are thin at the menu's sizes (the owner found
// them hard to read): drawn twice, the second copy shifted right by about
// a twentieth of the size, the strokes come out thicker.
void DrawBoldText(ImDrawList* list, ImFont* font, float size, ImVec2 position, ImU32 colour, const char* text) {
    const float shift = std::max(1.0F, std::round(size * 0.05F));
    DrawText(list, font, size, position, colour, text);
    DrawText(list, font, size, ImVec2(position.x + shift, position.y), colour, text);
}

// The rows' font: the system font when there is one (picking the 18 px face
// at handheld/caption sizes and 32 px above that), else the game's message
// font drawn twice (thicker strokes).
ImFont* BodyFont(const GameFonts& fonts, float size) {
    if (fonts.BodySmall != nullptr && size <= kBodyFontSmallCutoffPixels) {
        return fonts.BodySmall;
    }
    return fonts.Body != nullptr ? fonts.Body : fonts.Text;
}

void DrawBodyText(ImDrawList* list, const GameFonts& fonts, float size, ImVec2 position, ImU32 colour,
                  const char* text) {
    if (fonts.Body != nullptr) {
        DrawText(list, BodyFont(fonts, size), size, position, colour, text);
    } else if (StarboardCtr::GetTitleHooks().MenuTheme.BoldGameBodyFont) {
        DrawBoldText(list, fonts.Text, size, position, colour, text);
    } else {
        DrawText(list, fonts.Text, size, position, colour, text);
    }
}

ImU32 WithAlpha(ImU32 col, uint8_t alpha) {
    return (col & 0x00FFFFFFU) | (static_cast<ImU32>(alpha) << 24U);
}

ImU32 ScaleAlpha(ImU32 col, float factor) {
    const uint8_t a = static_cast<uint8_t>((col >> 24U) & 0xFFU);
    const int scaled = static_cast<int>(std::lround(static_cast<float>(a) * std::clamp(factor, 0.0F, 1.0F)));
    return WithAlpha(col, static_cast<uint8_t>(std::clamp(scaled, 0, 255)));
}

ImU32 LerpColour(ImU32 a, ImU32 b, float t) {
    t = std::clamp(t, 0.0F, 1.0F);
    auto mix = [t](uint8_t x, uint8_t y) -> uint8_t {
        return static_cast<uint8_t>(std::lround(static_cast<float>(x) + (static_cast<float>(y) - static_cast<float>(x)) * t));
    };
    return IM_COL32(mix(a & 0xFFU, b & 0xFFU),
                    mix((a >> 8U) & 0xFFU, (b >> 8U) & 0xFFU),
                    mix((a >> 16U) & 0xFFU, (b >> 16U) & 0xFFU),
                    mix((a >> 24U) & 0xFFU, (b >> 24U) & 0xFFU));
}

ImU32 ContrastTextOn(ImU32 bg) {
    const float r = static_cast<float>(bg & 0xFFU);
    const float g = static_cast<float>((bg >> 8U) & 0xFFU);
    const float b = static_cast<float>((bg >> 16U) & 0xFFU);
    const float luma = 0.299F * r + 0.587F * g + 0.114F * b;
    return luma > 152.0F ? IM_COL32(28, 24, 16, 255) : IM_COL32(255, 255, 255, 255);
}

void DrawButtonBadge(ImDrawList* list, const GameFonts& fonts, ImVec2 centre, float iconSize, const char* label,
                     ImU32 bg = IM_COL32(255, 255, 255, 255), ImU32 ink = IM_COL32(36, 30, 24, 255)) {
    const float r = iconSize * 0.46F;
    const float stroke = std::max(1.5F, iconSize * 0.075F);
    list->AddCircleFilled(ImVec2(centre.x, centre.y + std::max(1.0F, iconSize * 0.06F)), r, IM_COL32(0, 0, 0, 56), 28);
    list->AddCircleFilled(centre, r, bg, 28);
    list->AddCircle(centre, r - stroke * 0.35F, ink, 28, stroke);
    const float glyphSize = iconSize * 0.58F;
    const float glyphWidth = TextWidth(BodyFont(fonts, glyphSize), glyphSize, label);
    DrawBodyText(list, fonts, glyphSize,
                 ImVec2(std::round(centre.x - glyphWidth * 0.5F), std::round(centre.y - glyphSize * 0.51F)), ink,
                 label);
}

void DrawSliderStepBadge(ImDrawList* list, ImVec2 centre, float iconSize,
                         ImU32 bg = IM_COL32(255, 255, 255, 255), ImU32 ink = IM_COL32(36, 30, 24, 255)) {
    const float halfH = iconSize * 0.46F;
    const float halfW = iconSize * 0.69F;
    const float stroke = std::max(1.5F, iconSize * 0.075F);
    const ImVec2 bMin(std::round(centre.x - halfW), std::round(centre.y - halfH));
    const ImVec2 bMax(std::round(centre.x + halfW), std::round(centre.y + halfH));
    const float dropY = std::max(1.0F, iconSize * 0.06F);
    list->AddRectFilled(ImVec2(bMin.x, bMin.y + dropY), ImVec2(bMax.x, bMax.y + dropY), IM_COL32(0, 0, 0, 56), halfH);
    list->AddRectFilled(bMin, bMax, bg, halfH);
    list->AddRect(bMin, bMax, ink, halfH, 0, stroke);
    const float chevH = iconSize * 0.34F;
    const float chevW = chevH * 0.68F;
    const float chevOffset = iconSize * 0.14F;
    const float lx = centre.x - chevOffset;
    list->AddTriangleFilled(ImVec2(lx - chevW, centre.y),
                            ImVec2(lx, centre.y - chevH * 0.5F),
                            ImVec2(lx, centre.y + chevH * 0.5F), ink);
    const float rx = centre.x + chevOffset;
    list->AddTriangleFilled(ImVec2(rx + chevW, centre.y),
                            ImVec2(rx, centre.y - chevH * 0.5F),
                            ImVec2(rx, centre.y + chevH * 0.5F), ink);
}

// Geometric vector category icons drawn crisply via ImDrawList (zero textures).
void DrawCategoryIcon(ImDrawList* list, const std::string& category, ImVec2 c, float size, ImU32 colour) {
    const float s = size * 0.5F;
    const float stroke = std::max(1.6F, std::round(size * 0.105F));
    if (category == "Display") {
        // Widescreen monitor frame + stand.
        const ImVec2 scrMin(std::round(c.x - s * 0.94F), std::round(c.y - s * 0.72F));
        const ImVec2 scrMax(std::round(c.x + s * 0.94F), std::round(c.y + s * 0.34F));
        list->AddRect(scrMin, scrMax, colour, std::max(2.0F, size * 0.12F), 0, stroke);
        list->AddLine(ImVec2(std::round(c.x), scrMax.y), ImVec2(std::round(c.x), std::round(c.y + s * 0.72F)), colour,
                      stroke);
        list->AddLine(ImVec2(std::round(c.x - s * 0.46F), std::round(c.y + s * 0.74F)),
                      ImVec2(std::round(c.x + s * 0.46F), std::round(c.y + s * 0.74F)), colour, stroke);
        return;
    }
    if (category == "Appearance") {
        // Crisp artist palette contour with thumb notch and three colour-well dots.
        const float r = s * 0.88F;
        list->PathClear();
        list->PathArcTo(c, r, 1.18F, 6.08F, 22);
        list->PathLineTo(ImVec2(c.x + r * 0.62F, c.y + r * 0.04F));
        list->PathLineTo(ImVec2(c.x + r * 0.36F, c.y + r * 0.24F));
        list->PathLineTo(ImVec2(c.x + r * 0.34F, c.y + r * 0.56F));
        list->PathStroke(colour, ImDrawFlags_Closed, stroke);
        const float dotR = std::max(1.5F, s * 0.155F);
        list->AddCircleFilled(ImVec2(c.x + r * 0.20F, c.y - r * 0.44F), dotR, colour, 12);
        list->AddCircleFilled(ImVec2(c.x - r * 0.39F, c.y - r * 0.27F), dotR, colour, 12);
        list->AddCircleFilled(ImVec2(c.x - r * 0.34F, c.y + r * 0.34F), dotR, colour, 12);
        return;
    }
    if (category == "Controls") {
        // Compact gamepad capsule with D-pad on the left and two face dots on the right.
        const ImVec2 bMin(std::round(c.x - s * 0.96F), std::round(c.y - s * 0.56F));
        const ImVec2 bMax(std::round(c.x + s * 0.96F), std::round(c.y + s * 0.56F));
        list->AddRect(bMin, bMax, colour, (bMax.y - bMin.y) * 0.42F, 0, stroke);
        const float dx = std::round(c.x - s * 0.42F);
        const float dy = std::round(c.y);
        const float arm = std::max(2.5F, s * 0.28F);
        list->AddLine(ImVec2(dx - arm, dy), ImVec2(dx + arm, dy), colour, stroke);
        list->AddLine(ImVec2(dx, dy - arm), ImVec2(dx, dy + arm), colour, stroke);
        const float dotR = std::max(1.5F, s * 0.13F);
        list->AddCircleFilled(ImVec2(c.x + s * 0.28F, c.y + s * 0.14F), dotR, colour, 12);
        list->AddCircleFilled(ImVec2(c.x + s * 0.54F, c.y - s * 0.14F), dotR, colour, 12);
        return;
    }
    if (category == "Audio") {
        // Minimal speaker silhouette + two acoustic wave arcs.
        const float x0 = std::round(c.x - s * 0.84F);
        const float x1 = std::round(c.x - s * 0.42F);
        const float x2 = std::round(c.x + s * 0.04F);
        const float yInner = s * 0.30F;
        const float yOuter = s * 0.68F;
        const ImVec2 pts[6] = {
            ImVec2(x0, c.y - yInner), ImVec2(x1, c.y - yInner), ImVec2(x2, c.y - yOuter),
            ImVec2(x2, c.y + yOuter), ImVec2(x1, c.y + yInner), ImVec2(x0, c.y + yInner),
        };
        list->AddConvexPolyFilled(pts, 6, colour);
        const ImVec2 arcOrigin(c.x + s * 0.08F, c.y);
        list->PathClear();
        list->PathArcTo(arcOrigin, s * 0.42F, -0.72F, 0.72F, 12);
        list->PathStroke(colour, 0, stroke);
        list->PathClear();
        list->PathArcTo(arcOrigin, s * 0.78F, -0.78F, 0.78F, 14);
        list->PathStroke(colour, 0, stroke);
        return;
    }
    if (category == "Cheats") {
        // Crisp 4-point sparkle star + tiny secondary glint.
        const float r = s * 0.88F;
        const float inner = r * 0.26F;
        const ImVec2 cx(c.x - s * 0.06F, c.y + s * 0.04F);
        list->AddTriangleFilled(ImVec2(cx.x, cx.y - r), ImVec2(cx.x + inner, cx.y - inner),
                                ImVec2(cx.x - inner, cx.y - inner), colour);
        list->AddTriangleFilled(ImVec2(cx.x + r, cx.y), ImVec2(cx.x + inner, cx.y + inner),
                                ImVec2(cx.x + inner, cx.y - inner), colour);
        list->AddTriangleFilled(ImVec2(cx.x, cx.y + r), ImVec2(cx.x - inner, cx.y + inner),
                                ImVec2(cx.x + inner, cx.y + inner), colour);
        list->AddTriangleFilled(ImVec2(cx.x - r, cx.y), ImVec2(cx.x - inner, cx.y - inner),
                                ImVec2(cx.x - inner, cx.y + inner), colour);
        list->AddRectFilled(ImVec2(cx.x - inner, cx.y - inner), ImVec2(cx.x + inner, cx.y + inner), colour);
        list->AddCircleFilled(ImVec2(c.x + s * 0.64F, c.y - s * 0.62F), std::max(1.5F, s * 0.16F), colour, 12);
        return;
    }
    if (category == "Save states") {
        // Clean floppy-disk / snapshot cartridge silhouette with notch and label slot.
        const float half = s * 0.82F;
        const float cut = half * 0.42F;
        const ImVec2 pts[5] = {
            ImVec2(std::round(c.x - half), std::round(c.y - half)),
            ImVec2(std::round(c.x + half - cut), std::round(c.y - half)),
            ImVec2(std::round(c.x + half), std::round(c.y - half + cut)),
            ImVec2(std::round(c.x + half), std::round(c.y + half)),
            ImVec2(std::round(c.x - half), std::round(c.y + half)),
        };
        list->AddPolyline(pts, 5, colour, ImDrawFlags_Closed, stroke);
        // Top shutter window.
        list->AddRect(ImVec2(std::round(c.x - half * 0.45F), std::round(c.y - half)),
                      ImVec2(std::round(c.x + half * 0.25F), std::round(c.y - half * 0.28F)),
                      colour, 1.0F, 0, stroke * 0.85F);
        // Bottom label box.
        list->AddRect(ImVec2(std::round(c.x - half * 0.52F), std::round(c.y + half * 0.12F)),
                      ImVec2(std::round(c.x + half * 0.52F), std::round(c.y + half)),
                      colour, 1.0F, 0, stroke * 0.85F);
        return;
    }
    if (category == "System") {
        // Three precision horizontal slider bars with staggered circular knobs.
        const float xL = std::round(c.x - s * 0.86F);
        const float xR = std::round(c.x + s * 0.86F);
        const float dy = s * 0.56F;
        const float knobR = std::max(2.2F, s * 0.22F);
        const std::array<std::pair<float, float>, 3> bars = {
            std::make_pair(c.y - dy, c.x - s * 0.28F),
            std::make_pair(c.y, c.x + s * 0.34F),
            std::make_pair(c.y + dy, c.x - s * 0.08F),
        };
        for (const auto& [by, kx] : bars) {
            const float y = std::round(by);
            list->AddLine(ImVec2(xL, y), ImVec2(xR, y), colour, stroke);
            list->AddCircleFilled(ImVec2(std::round(kx), y), knobR, colour, 14);
        }
        return;
    }
    // Clean 2x2 grid fallback for any custom category name.
    const float g = s * 0.16F;
    const float cell = s * 0.56F;
    const float rad = std::max(1.5F, cell * 0.25F);
    list->AddRectFilled(ImVec2(c.x - g - cell, c.y - g - cell), ImVec2(c.x - g, c.y - g), colour, rad);
    list->AddRectFilled(ImVec2(c.x + g, c.y - g - cell), ImVec2(c.x + g + cell, c.y - g), colour, rad);
    list->AddRectFilled(ImVec2(c.x - g - cell, c.y + g), ImVec2(c.x - g, c.y + g + cell), colour, rad);
    list->AddRectFilled(ImVec2(c.x + g, c.y + g), ImVec2(c.x + g + cell, c.y + g + cell), colour, rad);
}

bool IsOnOffBooleanRow(const Row& row) {
    if (row.Values.size() != 2U) return false;
    if (row.Values[0].SwatchRgba32 != 0U || row.Values[1].SwatchRgba32 != 0U) return false;
    return (row.Values[0].Name == "off" && row.Values[1].Name == "on") ||
           (row.Values[0].Name == "on" && row.Values[1].Name == "off");
}

void DrawMenu(State& state, float width, float height) {
    const auto& hooks = StarboardCtr::GetTitleHooks();
    const auto& theme = hooks.MenuTheme;
    const ImU32 kDim = theme.Dim;
    const ImU32 kShadow = theme.Shadow;
    const ImU32 kRim = theme.Rim;
    const ImU32 kPanel = theme.Panel;
    const ImU32 kPanelLight = theme.PanelLight;
    const ImU32 kButtonSelected = theme.ButtonSelected;
    const ImU32 kSelectRim = theme.SelectRim;
    const ImU32 kTitleText = theme.TitleText;
    const ImU32 kText = theme.Text;
    const ImU32 kSelectedText = theme.SelectedText;
    const ImU32 kNoteText = theme.NoteText;
    const ImU32 kOn = theme.AccentOn;
    const ImU32 kOff = theme.AccentOff;
    const ImU32 kOther = theme.AccentOther;
    const ImU32 kDivider = theme.Divider;
    const ImU32 kSidebar = theme.Sidebar;
    const ImU32 kSidebarActive = theme.SidebarActive;
    const ImU32 kSidebarText = theme.SidebarText;
    const ImU32 kSidebarActiveText = theme.SidebarActiveText;
    const ImU32 kFooterBg = theme.FooterBg;
    const ImU32 kControlSurface = theme.ControlSurface;
    const ImU32 kControlSurfaceSel = theme.ControlSurfaceSelected;
    const ImU32 kControlText = theme.ControlText;
    const ImU32 kBadgeBg = theme.BadgeBg;
    const ImU32 kBadgeBorder = theme.BadgeBorder;
    const ImU32 kThumbFill = theme.ThumbFill;

    ImDrawList* list = ImGui::GetForegroundDrawList();
    const auto& rows = state.TheMenu.Rows();
    const auto& categories = state.TheMenu.Categories();
    const bool hasTabs = categories.size() > 1U;
    const bool sidebarFocused = hasTabs && state.TheMenu.SidebarFocused();
    const size_t activeCat = state.TheMenu.ActiveCategory();
    const GameFonts& fonts = state.Fonts;
    const float dt = std::clamp(ImGui::GetIO().DeltaTime, 0.0F, 0.05F);
    const float smooth = dt > 0.0F ? (1.0F - std::exp(-24.0F * dt)) : 1.0F;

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

    // --- Architectural proportions (consistent across 1080p docked & 720p handheld) ---
    constexpr size_t kMaxVisibleSlots = 8U;
    const size_t maxCatRows = hasTabs ? std::max<size_t>(5U, state.TheMenu.MaxCategoryRowCount())
                                      : std::max<size_t>(1U, state.TheMenu.ListedCount());
    const size_t slotCount = std::min<size_t>(maxCatRows, kMaxVisibleSlots);
    const float panelWidth = std::round(std::min(width * (hasTabs ? 0.80F : 0.66F), height * (hasTabs ? 1.42F : 1.18F)));
    const float sidebarW = hasTabs ? std::round(panelWidth * 0.255F) : 0.0F;
    const float headerH = std::round(height * 0.082F);
    const float bottomBandH = std::round(height * 0.126F);
    const float listPadY = std::round(height * 0.015F);
    const float maxPanelH = std::round(height * 0.845F);
    const float availRowsH = std::max(120.0F, maxPanelH - headerH - bottomBandH - listPadY * 2.0F);
    const float idealRowStep = std::round(height * 0.072F);
    const float rowStep = std::floor(std::min(idealRowStep, availRowsH / static_cast<float>(slotCount)));
    const float rowGap = std::max(3.0F, std::round(rowStep * 0.095F));
    const float rowH = std::max(24.0F, rowStep - rowGap);
    const float panelHeight = headerH + listPadY * 2.0F + static_cast<float>(slotCount) * rowStep + bottomBandH;

    const ImVec2 panelMin(std::round((width - panelWidth) * 0.5F), std::round((height - panelHeight) * 0.5F));
    const ImVec2 panelMax(panelMin.x + panelWidth, panelMin.y + panelHeight);
    const float splitX = panelMin.x + sidebarW;
    const float headerEndY = panelMin.y + headerH;
    const float bottomBandTop = panelMax.y - bottomBandH;
    const float rounding = std::round(height * 0.022F);
    const float rim = std::max(2.5F, std::round(height * 0.0032F));

    // --- Soft dimmed backdrop with subtle top/bottom edge vignette ---
    // While adjusting HUD visibility / size, keep the backdrop lighter and skip
    // dark edge vignettes so the live HUD corners remain crisp and readable.
    const bool liveHudPreview =
        !sidebarFocused && state.TheMenu.Selected() < rows.size() &&
        (rows[state.TheMenu.Selected()].Key == "hud_scale" ||
         rows[state.TheMenu.Selected()].Key == "hide_hud" ||
         rows[state.TheMenu.Selected()].Key == "hud_overlay");
    list->AddRectFilled(ImVec2(0.0F, 0.0F), ImVec2(width, height),
                        liveHudPreview ? ScaleAlpha(kDim, 0.35F) : kDim);
    if (!liveHudPreview) {
        const float vigH = std::round(height * 0.18F);
        list->AddRectFilledMultiColor(ImVec2(0.0F, 0.0F), ImVec2(width, vigH),
                                      IM_COL32(0, 0, 0, 62), IM_COL32(0, 0, 0, 62),
                                      IM_COL32(0, 0, 0, 0), IM_COL32(0, 0, 0, 0));
        list->AddRectFilledMultiColor(ImVec2(0.0F, height - vigH), ImVec2(width, height),
                                      IM_COL32(0, 0, 0, 0), IM_COL32(0, 0, 0, 0),
                                      IM_COL32(0, 0, 0, 74), IM_COL32(0, 0, 0, 74));
    }

    // --- Three-pass ambient elevation shadow behind the floating console card ---
    const float s1 = std::round(height * 0.014F);
    const float s2 = std::round(height * 0.007F);
    const float s3 = std::round(height * 0.0025F);
    list->AddRectFilled(ImVec2(panelMin.x - s2, panelMin.y + s1), ImVec2(panelMax.x + s2, panelMax.y + s1 + s2),
                        ScaleAlpha(kShadow, 0.28F), rounding + rim + s2);
    list->AddRectFilled(ImVec2(panelMin.x - s3, panelMin.y + s2), ImVec2(panelMax.x + s3, panelMax.y + s2 + s3),
                        ScaleAlpha(kShadow, 0.48F), rounding + rim + s3);
    list->AddRectFilled(ImVec2(panelMin.x, panelMin.y + s3), ImVec2(panelMax.x, panelMax.y + s3 * 1.6F),
                        ScaleAlpha(kShadow, 0.68F), rounding + rim);

    // --- Outer crisp frame + two-pane architectural surfaces ---
    list->AddRectFilled(ImVec2(panelMin.x - rim, panelMin.y - rim), ImVec2(panelMax.x + rim, panelMax.y + rim),
                        kRim, rounding + rim);
    if (hasTabs) {
        // Left navigation rail.
        list->AddRectFilled(panelMin, ImVec2(splitX, panelMax.y), kSidebar, rounding, ImDrawFlags_RoundCornersLeft);
        // Right content sheet.
        list->AddRectFilled(ImVec2(splitX, panelMin.y), panelMax, kPanel, rounding, ImDrawFlags_RoundCornersRight);
        // Right header band.
        list->AddRectFilled(ImVec2(splitX, panelMin.y), ImVec2(panelMax.x, headerEndY), kPanelLight, rounding,
                            ImDrawFlags_RoundCornersTopRight);
        // Right bottom description & action strip.
        list->AddRectFilled(ImVec2(splitX, bottomBandTop), panelMax, kFooterBg, rounding,
                            ImDrawFlags_RoundCornersBottomRight);
        // Continuous architectural hairline rules (vertical split + horizontal header/footer datums).
        list->AddRectFilled(ImVec2(splitX - 1.0F, panelMin.y), ImVec2(splitX + 0.5F, panelMax.y), kDivider);
        list->AddRectFilled(ImVec2(panelMin.x, headerEndY - 1.0F), ImVec2(panelMax.x, headerEndY + 0.5F), kDivider);
        list->AddRectFilled(ImVec2(panelMin.x, bottomBandTop - 1.0F), ImVec2(panelMax.x, bottomBandTop + 0.5F),
                            kDivider);
    } else {
        list->AddRectFilled(panelMin, panelMax, kPanel, rounding);
        list->AddRectFilled(panelMin, ImVec2(panelMax.x, headerEndY), kPanelLight, rounding,
                            ImDrawFlags_RoundCornersTop);
        list->AddRectFilled(ImVec2(panelMin.x, bottomBandTop), panelMax, kFooterBg, rounding,
                            ImDrawFlags_RoundCornersBottom);
        list->AddRectFilled(ImVec2(panelMin.x, headerEndY - 1.0F), ImVec2(panelMax.x, headerEndY + 0.5F), kDivider);
        list->AddRectFilled(ImVec2(panelMin.x, bottomBandTop - 1.0F), ImVec2(panelMax.x, bottomBandTop + 0.5F),
                            kDivider);
    }
    // Delicate 1px inner bevel sheen.
    list->AddRect(ImVec2(panelMin.x + 1.0F, panelMin.y + 1.0F), ImVec2(panelMax.x - 1.0F, panelMax.y - 1.0F),
                  IM_COL32(255, 255, 255, 34), std::max(1.0F, rounding - 1.0F), 0, 1.0F);

    // --- Left Navigation Rail ---
    const float railPadX = std::round(sidebarW * 0.085F);
    if (hasTabs) {
        // Title ("SETTINGS") centred cleanly inside the rail header.
        const char* title = "SETTINGS";
        ImFont* titleFont = (theme.UseGameTitleFont && fonts.Title != nullptr)
                                ? fonts.Title
                                : (fonts.Body != nullptr ? fonts.Body : fonts.Title);
        const float baseTitleSz = std::round(height * (titleFont == fonts.Body ? 0.036F : 0.044F));
        const float maxTitleW = std::max(40.0F, sidebarW - railPadX * 2.1F);
        const float rawTitleW = TextWidth(titleFont, baseTitleSz, title);
        const float titleSize =
            rawTitleW > maxTitleW ? std::max(14.0F, std::floor(baseTitleSz * (maxTitleW / rawTitleW))) : baseTitleSz;
        const float titleW = TextWidth(titleFont, titleSize, title);
        const ImVec2 titlePos(std::round(panelMin.x + (sidebarW - titleW) * 0.5F),
                              std::round(panelMin.y + (headerH - titleSize) * 0.50F));
        if (theme.TitleDropShadow) {
            const float drop = std::max(1.5F, std::round(titleSize * 0.055F));
            DrawText(list, titleFont, titleSize, ImVec2(titlePos.x + drop, titlePos.y + drop),
                     IM_COL32(0, 0, 0, 155), title);
        }
        DrawText(list, titleFont, titleSize, titlePos, titleFont != nullptr ? kTitleText : kSidebarText, title);

        // Vertical category items with custom crisp vector icons.
        const float railBodyTop = headerEndY + listPadY;
        const float railBodyH = std::max(40.0F, (bottomBandTop - listPadY) - railBodyTop);
        const float idealCatH = std::round(height * 0.056F);
        const float idealCatGap = std::round(height * 0.010F);
        const float totalIdealCatH = static_cast<float>(categories.size()) * idealCatH +
                                     static_cast<float>(categories.size() - 1U) * idealCatGap;
        const float catScale = totalIdealCatH > railBodyH ? (railBodyH / totalIdealCatH) : 1.0F;
        const float catH = std::round(idealCatH * catScale);
        const float catGap = std::round(idealCatGap * catScale);
        const float catTextSize = std::round(std::min(catH * 0.46F, height * 0.0255F));
        const float iconSz = std::round(catH * 0.43F);
        const float catRadius = std::round(catH * 0.24F);
        const float barW = std::max(3.5F, std::round(height * 0.0042F));
        const float barInset = std::round(catH * 0.16F);
        const float iconCenterX = std::round(panelMin.x + railPadX + barInset + barW + catH * 0.36F);
        const float labelX = std::round(iconCenterX + iconSz * 0.86F);
        const float catChevH = std::round(catH * 0.24F);
        const float catChevW = std::round(catChevH * 0.65F);
        const float catChevRight = splitX - railPadX - std::round(catH * 0.26F);
        const float maxCatLabelW = std::max(24.0F, (catChevRight - catChevW - catH * 0.16F) - labelX);

        const float targetSidebarY = railBodyTop + static_cast<float>(activeCat) * (catH + catGap);
        if (!state.MenuAnim.Active) {
            state.MenuAnim.SidebarFocusY = targetSidebarY;
        } else {
            state.MenuAnim.SidebarFocusY += (targetSidebarY - state.MenuAnim.SidebarFocusY) * smooth;
            if (std::fabs(targetSidebarY - state.MenuAnim.SidebarFocusY) < 0.5F) {
                state.MenuAnim.SidebarFocusY = targetSidebarY;
            }
        }

        // Smooth gliding category selection pill (elevated focus ring when sidebar focused,
        // calm resting tint when editing settings on the right).
        {
            const ImVec2 cMin(panelMin.x + railPadX, std::round(state.MenuAnim.SidebarFocusY));
            const ImVec2 cMax(splitX - railPadX, std::round(state.MenuAnim.SidebarFocusY + catH));
            const float midY = (cMin.y + cMax.y) * 0.5F;
            if (sidebarFocused) {
                list->AddRectFilled(ImVec2(cMin.x, cMin.y + 3.0F), ImVec2(cMax.x, cMax.y + 4.5F),
                                    ScaleAlpha(kShadow, 0.34F), catRadius);
                list->AddRectFilled(cMin, cMax, kSidebarActive, catRadius);
                list->AddRect(cMin, cMax, kSelectRim, catRadius, 0,
                              std::max(1.8F, std::round(height * 0.0020F)));
            } else {
                list->AddRectFilled(cMin, cMax, ScaleAlpha(kSidebarActive, 0.72F), catRadius);
                list->AddRect(cMin, cMax, WithAlpha(kSelectRim, 72), catRadius, 0, 1.0F);
            }
            const float barH = std::round(catH * 0.54F);
            const float barX = cMin.x + barInset;
            list->AddRectFilled(ImVec2(barX, std::round(midY - barH * 0.5F)),
                                ImVec2(barX + barW, std::round(midY + barH * 0.5F)),
                                sidebarFocused ? kSelectRim : ScaleAlpha(kSelectRim, 0.65F), barW * 0.5F);
            if (sidebarFocused) {
                list->AddTriangleFilled(ImVec2(catChevRight, midY),
                                        ImVec2(catChevRight - catChevW, midY - catChevH * 0.5F),
                                        ImVec2(catChevRight - catChevW, midY + catChevH * 0.5F), kSelectRim);
            }
        }

        float cy = railBodyTop;
        for (size_t c = 0U; c < categories.size(); ++c) {
            const bool active = (c == activeCat);
            const float midY = cy + catH * 0.5F;
            const ImU32 iconCol = active ? (sidebarFocused ? kSelectRim : ScaleAlpha(kSelectRim, 0.78F))
                                         : ScaleAlpha(kSidebarText, 0.80F);
            DrawCategoryIcon(list, categories[c], ImVec2(iconCenterX, midY), iconSz, iconCol);

            const char* catLabel = categories[c].c_str();
            const float rawW = TextWidth(BodyFont(fonts, catTextSize), catTextSize, catLabel);
            const float drawSz = rawW > maxCatLabelW ? std::max(10.0F, catTextSize * (maxCatLabelW / rawW)) : catTextSize;
            DrawBodyText(list, fonts, drawSz, ImVec2(labelX, std::round(midY - drawSz * 0.50F)),
                         active ? (sidebarFocused ? kSidebarActiveText : ScaleAlpha(kSidebarActiveText, 0.88F))
                                : kSidebarText,
                         catLabel);
            cy += catH + catGap;
        }

        // Rail bottom band: clean two-line signature (game name over Starboard).
        const float railBotMid1 = bottomBandTop + bottomBandH * 0.36F;
        const float railBotMid2 = bottomBandTop + bottomBandH * 0.70F;
        const std::string titleSig = hooks.Identity.DisplayName.empty()
                                         ? std::string("Starboard")
                                         : std::string(hooks.Identity.DisplayName);
        const float baseSigSz = std::round(height * 0.0185F);
        const float maxSigW = std::max(40.0F, sidebarW - railPadX * 1.8F);
        const float rawSigW = TextWidth(BodyFont(fonts, baseSigSz), baseSigSz, titleSig.c_str());
        const float sigSz = rawSigW > maxSigW ? std::max(10.0F, baseSigSz * (maxSigW / rawSigW)) : baseSigSz;
        const float sigW = TextWidth(BodyFont(fonts, sigSz), sigSz, titleSig.c_str());
        const bool showSubBrand = (titleSig != "Starboard");
        const float titleY = showSubBrand ? std::round(railBotMid1 - sigSz * 0.50F)
                                          : std::round(bottomBandTop + (bottomBandH - sigSz) * 0.50F);
        DrawBodyText(list, fonts, sigSz,
                     ImVec2(std::round(panelMin.x + (sidebarW - sigW) * 0.5F), titleY),
                     ScaleAlpha(kSidebarText, 0.86F), titleSig.c_str());

        if (showSubBrand) {
            const char* brandLabel = "Starboard";
            const float brandSz = std::round(height * 0.0165F);
            const float brandW = TextWidth(BodyFont(fonts, brandSz), brandSz, brandLabel);
            DrawBodyText(list, fonts, brandSz,
                         ImVec2(std::round(panelMin.x + (sidebarW - brandW) * 0.5F),
                                std::round(railBotMid2 - brandSz * 0.50F)),
                         ScaleAlpha(kSidebarText, 0.56F), brandLabel);
        }
    }

    // --- Collect listed rows for the active category ---
    std::vector<size_t> listedRows;
    listedRows.reserve(rows.size());
    size_t selectedSlot = 0U;
    for (size_t i = 0U; i < rows.size(); ++i) {
        if (!state.TheMenu.Listed(i)) continue;
        if (i == state.TheMenu.Selected()) selectedSlot = listedRows.size();
        listedRows.push_back(i);
    }

    // --- Right Content Header (Category title + subtle "1 / N" counter) ---
    const float contentX = hasTabs ? splitX : panelMin.x;
    const float contentW = panelMax.x - contentX;
    const float contentPadX = std::round(contentW * 0.042F);
    const float rowLeft = contentX + contentPadX;
    const float rowRight = panelMax.x - contentPadX;

    if (hasTabs && activeCat < categories.size()) {
        const float catHdrSz = std::round(height * 0.034F);
        DrawBodyText(list, fonts, catHdrSz,
                     ImVec2(rowLeft, std::round(panelMin.y + (headerH - catHdrSz) * 0.50F)),
                     kSelectedText, categories[activeCat].c_str());
        if (!listedRows.empty()) {
            char countBuf[32];
            if (sidebarFocused) {
                std::snprintf(countBuf, sizeof(countBuf), "%zu %s", listedRows.size(),
                              listedRows.size() == 1U ? "option" : "options");
            } else {
                std::snprintf(countBuf, sizeof(countBuf), "%zu / %zu", selectedSlot + 1U, listedRows.size());
            }
            const float cntSz = std::round(height * 0.0205F);
            const float cntW = TextWidth(BodyFont(fonts, cntSz), cntSz, countBuf);
            DrawBodyText(list, fonts, cntSz,
                         ImVec2(std::round(rowRight - cntW), std::round(panelMin.y + (headerH - cntSz) * 0.52F)),
                         kNoteText, countBuf);
        }
    } else {
        const char* title = "SETTINGS";
        const float titleSize = std::round(height * 0.048F);
        const float titleW = TextWidth(fonts.Title, titleSize, title);
        DrawText(list, fonts.Title, titleSize,
                 ImVec2(std::round(contentX + (contentW - titleW) * 0.5F),
                        std::round(panelMin.y + (headerH - titleSize) * 0.50F)),
                 fonts.Title != nullptr ? kTitleText : kText, title);
    }

    // --- Smooth 60 FPS animation state & right-pane scrolling ---
    const float rowsTop = headerEndY + listPadY;
    const bool scrollable = listedRows.size() > slotCount;
    if (!state.MenuAnim.Active || state.MenuAnim.LastCategory != activeCat) {
        state.MenuAnim.ScrollTop = 0U;
    }
    if (scrollable) {
        if (selectedSlot < state.MenuAnim.ScrollTop) {
            state.MenuAnim.ScrollTop = selectedSlot;
        } else if (selectedSlot >= state.MenuAnim.ScrollTop + slotCount) {
            state.MenuAnim.ScrollTop = selectedSlot + 1U - slotCount;
        }
        const size_t maxTop = listedRows.size() - slotCount;
        if (state.MenuAnim.ScrollTop > maxTop) state.MenuAnim.ScrollTop = maxTop;
    } else {
        state.MenuAnim.ScrollTop = 0U;
    }
    const size_t firstVisibleSlot = state.MenuAnim.ScrollTop;
    const size_t visibleEndSlot = std::min(listedRows.size(), firstVisibleSlot + slotCount);
    const size_t visibleSelectedSlot = selectedSlot - firstVisibleSlot;
    const float targetFocusY = rowsTop + static_cast<float>(visibleSelectedSlot) * rowStep;
    if (!state.MenuAnim.Active || state.MenuAnim.TogglePos.size() != rows.size()) {
        state.MenuAnim.Active = true;
        state.MenuAnim.LastCategory = activeCat;
        state.MenuAnim.FocusY = targetFocusY;
        state.MenuAnim.TogglePos.resize(rows.size());
        for (size_t i = 0U; i < rows.size(); ++i) {
            const bool isOn = rows[i].Current >= 0 && static_cast<size_t>(rows[i].Current) < rows[i].Values.size() &&
                              rows[i].Values[static_cast<size_t>(rows[i].Current)].Name == "on";
            state.MenuAnim.TogglePos[i] = isOn ? 1.0F : 0.0F;
        }
    } else {
        if (state.MenuAnim.LastCategory != activeCat) {
            state.MenuAnim.LastCategory = activeCat;
            state.MenuAnim.FocusY = targetFocusY;
        } else {
            state.MenuAnim.FocusY += (targetFocusY - state.MenuAnim.FocusY) * smooth;
            if (std::fabs(targetFocusY - state.MenuAnim.FocusY) < 0.5F) state.MenuAnim.FocusY = targetFocusY;
        }
        for (size_t i = 0U; i < rows.size(); ++i) {
            const bool isOn = rows[i].Current >= 0 && static_cast<size_t>(rows[i].Current) < rows[i].Values.size() &&
                              rows[i].Values[static_cast<size_t>(rows[i].Current)].Name == "on";
            const float target = isOn ? 1.0F : 0.0F;
            state.MenuAnim.TogglePos[i] += (target - state.MenuAnim.TogglePos[i]) * smooth;
            if (std::fabs(target - state.MenuAnim.TogglePos[i]) < 0.01F) state.MenuAnim.TogglePos[i] = target;
        }
    }

    // --- Elevated Focus Card (drawn behind rows, zero unselected pill clutter!) ---
    const float cardRadius = std::round(rowH * 0.22F);
    const float focusPadX = std::round(contentPadX * 0.34F);
    const float focusBarW = std::max(3.5F, std::round(height * 0.0042F));
    const float focusBarInset = std::round(rowH * 0.16F);
    if (!listedRows.empty() && !sidebarFocused) {
        const ImVec2 fMin(rowLeft - focusPadX, std::round(state.MenuAnim.FocusY));
        const ImVec2 fMax(rowRight + focusPadX, std::round(state.MenuAnim.FocusY + rowH));
        const float fMidY = (fMin.y + fMax.y) * 0.5F;
        list->AddRectFilled(ImVec2(fMin.x, fMin.y + 3.0F), ImVec2(fMax.x, fMax.y + 4.5F),
                            ScaleAlpha(kShadow, 0.32F), cardRadius);
        list->AddRectFilled(fMin, fMax, kButtonSelected, cardRadius);
        list->AddRect(fMin, fMax, kSelectRim, cardRadius, 0, std::max(1.8F, std::round(height * 0.0020F)));
        const float barH = std::round(rowH * 0.54F);
        const float barX = fMin.x + focusBarInset;
        list->AddRectFilled(ImVec2(barX, std::round(fMidY - barH * 0.5F)),
                            ImVec2(barX + focusBarW, std::round(fMidY + barH * 0.5F)), kSelectRim, focusBarW * 0.5F);
    }

    // --- Hairline Dividers & Settings Rows ---
    const float labelIndent = std::round(focusBarInset + focusBarW + rowH * 0.14F - focusPadX);
    const float labelX = rowLeft + std::max(0.0F, labelIndent);
    const float labelSize = std::round(std::min(rowH * 0.44F, height * 0.0265F));
    const float valueSize = std::round(std::min(rowH * 0.39F, height * 0.0235F));
    const float controlW = std::round(std::clamp(contentW * 0.275F, 155.0F, 308.0F));
    const float controlRight = rowRight;

    // Subtle scrollbar when a category holds more rows than fit on one page.
    if (scrollable) {
        const float barTrackW = std::max(3.5F, std::round(height * 0.0040F));
        const float barTrackX = std::round(panelMax.x - contentPadX * 0.42F - barTrackW * 0.5F);
        const float barTrackTop = rowsTop + 2.0F;
        const float barTrackH = std::max(32.0F, static_cast<float>(slotCount) * rowStep - rowGap - 4.0F);
        list->AddRectFilled(ImVec2(barTrackX, barTrackTop), ImVec2(barTrackX + barTrackW, barTrackTop + barTrackH),
                            WithAlpha(kDivider, 90), barTrackW * 0.5F);
        const float thumbH = std::max(24.0F, barTrackH * (static_cast<float>(slotCount) / static_cast<float>(listedRows.size())));
        const float scrollFrac = static_cast<float>(firstVisibleSlot) / static_cast<float>(listedRows.size() - slotCount);
        const float thumbY = barTrackTop + scrollFrac * (barTrackH - thumbH);
        list->AddRectFilled(ImVec2(barTrackX, thumbY), ImVec2(barTrackX + barTrackW, thumbY + thumbH),
                            ScaleAlpha(kSelectRim, 0.72F), barTrackW * 0.5F);
    }

    for (size_t slot = firstVisibleSlot; slot < visibleEndSlot; ++slot) {
        const size_t index = listedRows[slot];
        const Row& row = rows[index];
        const bool selected = !sidebarFocused && (index == state.TheMenu.Selected());
        const float y = rowsTop + static_cast<float>(slot - firstVisibleSlot) * rowStep;
        const float midY = y + rowH * 0.5F;

        // Crisp 1px hairline between unselected rows (never touching the elevated focus card).
        if (slot + 1U < visibleEndSlot && (sidebarFocused || (slot != selectedSlot && (slot + 1U) != selectedSlot))) {
            const float divY = std::round(y + rowH + rowGap * 0.5F);
            list->AddLine(ImVec2(rowLeft, divY), ImVec2(rowRight, divY), kDivider, 1.0F);
        }

        // Row label (auto-fitted cleanly so it never collides with the control column).
        const float maxLabelW = std::max(60.0F, (controlRight - controlW - rowH * 0.40F) - labelX);
        const float rawLblW = TextWidth(BodyFont(fonts, labelSize), labelSize, row.Label.c_str());
        const float drawLblSz =
            rawLblW > maxLabelW ? std::max(11.0F, labelSize * (maxLabelW / rawLblW)) : labelSize;
        DrawBodyText(list, fonts, drawLblSz, ImVec2(labelX, std::round(midY - drawLblSz * 0.50F)),
                     selected ? kSelectedText : kText, row.Label.c_str());

        // --- Purpose-Built Native Controls ---
        const Value& value = row.Values[static_cast<size_t>(row.Current)];
        const char* chipText = value.Name.c_str();
        bool missingTexturePack = false;
#if defined(__SWITCH__)
        if (row.Key == "hd_textures" && !Fast::Deko3d::HasInstalledTexturePack()) {
            missingTexturePack = true;
            chipText = "No pack";
        }
#endif
        if (row.Key == "gw_cheat_mismatch") {
            missingTexturePack = true;
            chipText = "Wrong region";
        } else if (row.Key.rfind("gw_cheat_", 0U) == 0U) {
            const size_t idx = static_cast<size_t>(std::strtoull(row.Key.c_str() + 9U, nullptr, 10));
            const auto& entries = state.GatewayCheats.Entries();
            if (idx < entries.size() && (entries[idx].StaticCodePatch || entries[idx].HitCodePatch)) {
                missingTexturePack = true;
                chipText = "Code patch";
            }
        }
        bool isDownloading = false;
        int downloadPercent = 0;
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
        if (row.Key == "update_channel" && !state.DevModeUnlocked) {
            missingTexturePack = true;
            chipText = "Stable";
        }
        if (row.Key == "update_version" && row.Values.size() <= 1U) {
            bool loading = false;
            bool hasErr = false;
            {
                std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
                loading = state.ReleaseListLoading;
                hasErr = !state.ReleaseListError.empty();
            }
            chipText = loading ? "Loading..." : (hasErr ? "Retry" : "Load list");
        }
        if (row.Key == "check_updates" && updaterSnap.has_value()) {
            chipText = updaterSnap->ChipText.c_str();
            if (updaterSnap->Phase == SwitchUpdaterUiPhase::Downloading &&
                updaterSnap->ProgressPercent < 100U) {
                isDownloading = true;
                downloadPercent = updaterSnap->ProgressPercent;
            }
        }
#endif

        // 1. Horizontal Slider (Volume, Stick Deadzones, etc.) or Download Progress Bar.
        const bool isSlider = row.IsSlider && row.Values.size() > 1U;
        if (isDownloading || isSlider) {
            const float frac = isDownloading
                                   ? std::clamp(static_cast<float>(downloadPercent) / 100.0F, 0.0F, 1.0F)
                                   : std::clamp(static_cast<float>(row.Current) /
                                                    static_cast<float>(row.Values.size() - 1U),
                                                0.0F, 1.0F);
            const ImU32 fillCol = isDownloading ? kOn : (selected ? kSelectRim : kOther);
            const float labelPad = std::round(rowH * 0.16F);
            const float minSlotW = TextWidth(BodyFont(fonts, valueSize), valueSize, "100%") + labelPad;
            const float pctW = TextWidth(BodyFont(fonts, valueSize), valueSize, chipText);
            const float pctSlotW = std::max(minSlotW, pctW + labelPad);
            DrawBodyText(list, fonts, valueSize,
                         ImVec2(std::round(controlRight - pctW), std::round(midY - valueSize * 0.50F)),
                         selected ? kSelectedText : kText, chipText);

            const float trackGap = std::round(rowH * 0.20F);
            const float trackH = std::max(6.0F, std::round(rowH * 0.14F));
            const float trackRight = controlRight - pctSlotW - trackGap;
            const float trackLeft = controlRight - controlW;
            const float trackW = std::max(0.0F, trackRight - trackLeft);
            if (trackW >= 24.0F) {
                const ImVec2 tMin(trackLeft, std::round(midY - trackH * 0.5F));
                const ImVec2 tMax(trackLeft + trackW, std::round(midY + trackH * 0.5F));
                const float tRad = trackH * 0.5F;
                list->AddRectFilled(tMin, tMax, selected ? kControlSurfaceSel : kControlSurface, tRad);
                list->AddRect(tMin, tMax, selected ? WithAlpha(kSelectRim, 140) : kDivider, tRad, 0, 1.0F);
                const float baseThumbR = std::max(6.5F, trackH * 1.15F);
                const float thumbR = selected ? (baseThumbR * 1.10F) : baseThumbR;
                const float thumbSpan = std::max(0.0F, trackW - baseThumbR);
                const float thumbX = tMin.x + baseThumbR * 0.5F + thumbSpan * frac;
                const float fillW = isDownloading
                                        ? (trackW * frac)
                                        : (frac > 0.0F ? std::max(0.0F, thumbX - tMin.x) : 0.0F);
                if (fillW > 0.5F) {
                    list->PushClipRect(tMin, ImVec2(std::min(tMax.x, tMin.x + fillW), tMax.y), true);
                    list->AddRectFilled(tMin, tMax, fillCol, tRad);
                    list->PopClipRect();
                }
                if (!isDownloading) {
                    if (selected) {
                        list->AddCircleFilled(ImVec2(thumbX, midY), thumbR + std::max(2.5F, trackH * 0.35F),
                                              WithAlpha(kSelectRim, 72), 28);
                    }
                    list->AddCircleFilled(ImVec2(thumbX, midY + 1.5F), thumbR,
                                          IM_COL32(0, 0, 0, selected ? 76 : 52), 24);
                    list->AddCircleFilled(ImVec2(thumbX, midY), thumbR, fillCol, 24);
                    list->AddCircleFilled(ImVec2(thumbX, midY), thumbR * (selected ? 0.62F : 0.66F), kThumbFill, 24);
                }
            }
            continue;
        }

        // 2. Disabled / Missing Pack Status Pill.
        if (missingTexturePack) {
            const float pillH = std::round(rowH * 0.54F);
            const float txtW = TextWidth(BodyFont(fonts, valueSize), valueSize, chipText);
            const float pillW = std::max(controlW * 0.48F, txtW + pillH * 0.90F);
            const ImVec2 pMin(controlRight - pillW, std::round(midY - pillH * 0.5F));
            const ImVec2 pMax(controlRight, std::round(midY + pillH * 0.5F));
            list->AddRectFilled(pMin, pMax, kControlSurface, pillH * 0.48F);
            list->AddRect(pMin, pMax, kDivider, pillH * 0.48F, 0, 1.0F);
            DrawBodyText(list, fonts, valueSize,
                         ImVec2(std::round((pMin.x + pMax.x - txtW) * 0.5F), std::round(midY - valueSize * 0.50F)),
                         kNoteText, chipText);
            continue;
        }

        // 3. Tactile Switch Toggle (on / off booleans).
        if (IsOnOffBooleanRow(row)) {
            const float t = state.MenuAnim.TogglePos[index];
            const bool isOn = value.Name == "on";
            const float trackH = std::round(std::clamp(rowH * 0.46F, 18.0F, 32.0F));
            const float trackW = std::round(trackH * 1.88F);
            const ImVec2 tMin(controlRight - trackW, std::round(midY - trackH * 0.5F));
            const ImVec2 tMax(controlRight, std::round(midY + trackH * 0.5F));
            const float tRad = trackH * 0.5F;
            const ImU32 trackCol = LerpColour(kOff, kOn, t);
            list->AddRectFilled(tMin, tMax, trackCol, tRad);
            list->AddRect(tMin, tMax, isOn ? IM_COL32(255, 255, 255, 42) : WithAlpha(kBadgeBorder, 32), tRad, 0, 1.0F);
            const float thumbR = trackH * 0.385F;
            const float thumbX = tMin.x + tRad + t * (trackW - trackH);
            list->AddCircleFilled(ImVec2(thumbX, midY + 1.5F), thumbR, IM_COL32(0, 0, 0, 58), 24);
            list->AddCircleFilled(ImVec2(thumbX, midY), thumbR, kThumbFill, 24);

            const char* stateLabel = isOn ? "On" : "Off";
            const float lblW = TextWidth(BodyFont(fonts, valueSize), valueSize, stateLabel);
            const float lblGap = std::round(trackH * 0.48F);
            DrawBodyText(list, fonts, valueSize,
                         ImVec2(std::round(tMin.x - lblGap - lblW), std::round(midY - valueSize * 0.50F)),
                         isOn ? kOn : kNoteText, stateLabel);
            continue;
        }

        // 4. Dropdown Select (Target version) or Action Button (Switch Mii Editor, Update game).
        if (row.Key == "update_version") {
            const float dropH = std::round(rowH * 0.62F);
            const ImVec2 dMin(controlRight - controlW, std::round(midY - dropH * 0.5F));
            const ImVec2 dMax(controlRight, std::round(midY + dropH * 0.5F));
            const float dRad = std::round(dropH * 0.28F);
            list->AddRectFilled(dMin, dMax, selected ? kControlSurfaceSel : kControlSurface, dRad);
            list->AddRect(dMin, dMax, selected ? WithAlpha(kSelectRim, 200) : kDivider, dRad, 0,
                          selected ? 1.5F : 1.0F);
            const float chevW = dropH * 0.28F;
            const float chevH = chevW * 0.62F;
            const float chevPad = std::round(dropH * 0.36F);
            const float chevX = dMax.x - chevPad - chevW * 0.5F;
            const ImU32 chevCol = selected ? kSelectRim : ScaleAlpha(kControlText, 0.55F);
            list->AddTriangleFilled(ImVec2(chevX - chevW * 0.5F, midY - chevH * 0.45F),
                                    ImVec2(chevX + chevW * 0.5F, midY - chevH * 0.45F),
                                    ImVec2(chevX, midY + chevH * 0.55F), chevCol);
            const float textLeft = dMin.x + std::round(dropH * 0.38F);
            const float maxDropW = std::max(24.0F, (chevX - chevW * 0.5F - chevPad * 0.6F) - textLeft);
            const float rawW = TextWidth(BodyFont(fonts, valueSize), valueSize, chipText);
            const float drawSz = rawW > maxDropW ? std::max(10.0F, valueSize * (maxDropW / rawW)) : valueSize;
            DrawBodyText(list, fonts, drawSz,
                         ImVec2(std::round(textLeft), std::round(midY - drawSz * 0.50F)),
                         selected ? kSelectedText : kControlText, chipText);
            continue;
        }
        if (row.Values.size() == 1U || row.Key == "edit_miis" || row.Key == "check_updates") {
            ImU32 btnFill = selected ? kOther : kControlSurface;
            ImU32 btnBorder = selected ? WithAlpha(kOther, 220) : kDivider;
            ImU32 btnText = selected ? ContrastTextOn(kOther) : kControlText;
            const bool miiOpening =
                (row.Key == "edit_miis") && (state.MiiEditorPendingFrames > 0 || state.MiiEditorRequested);
            const bool isOpenAction =
                (row.Key == "edit_miis" || row.Key == "button_mapping") && !miiOpening;
            const char* btnLabel = miiOpening ? "Opening..." : (isOpenAction ? "Open" : chipText);
            if (const int slotIdx = SavestateSlotIndexFromKey(row.Key); slotIdx >= 0) {
                const auto& slotInfo = state.SavestateSlotInfos[static_cast<size_t>(slotIdx)];
                btnLabel = slotInfo.StatusText.c_str();
                if (slotInfo.Occupied) {
                    btnFill = selected ? kOn : kControlSurface;
                    btnBorder = selected ? kOn : WithAlpha(kOn, 165);
                    btnText = selected ? ContrastTextOn(kOn) : kOn;
                } else {
                    btnFill = kControlSurface;
                    btnBorder = selected ? WithAlpha(kSelectRim, 170) : kDivider;
                    btnText = kNoteText;
                }
            }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
            if (row.Key == "check_updates" && updaterSnap.has_value()) {
                if (updaterSnap->Phase == SwitchUpdaterUiPhase::UpdateAvailable ||
                    updaterSnap->Phase == SwitchUpdaterUiPhase::InstalledReadyToRestart ||
                    updaterSnap->Phase == SwitchUpdaterUiPhase::Downloading) {
                    btnFill = kOn;
                    btnBorder = kOn;
                    btnText = ContrastTextOn(kOn);
                } else if (updaterSnap->Phase == SwitchUpdaterUiPhase::UpToDate ||
                           updaterSnap->Phase == SwitchUpdaterUiPhase::Checking) {
                    btnFill = kControlSurface;
                    btnBorder = selected ? WithAlpha(kSelectRim, 175) : kDivider;
                    btnText = kNoteText;
                }
            }
#endif
            const float btnH = std::round(rowH * 0.58F);
            const float chevGap = isOpenAction ? btnH * 0.28F : 0.0F;
            const float chH = btnH * 0.27F;
            const float chW = chH * 0.65F;
            const float chevExtra = isOpenAction ? (chevGap + chW) : 0.0F;
            const float rawW = TextWidth(BodyFont(fonts, valueSize), valueSize, btnLabel);
            const float maxBtnTextW = std::max(40.0F, controlW - btnH * 0.95F - chevExtra);
            const float drawSz = rawW > maxBtnTextW ? std::max(10.0F, valueSize * (maxBtnTextW / rawW)) : valueSize;
            const float txtW = TextWidth(BodyFont(fonts, drawSz), drawSz, btnLabel);
            const float btnW = std::clamp(txtW + btnH * 1.05F + chevExtra, controlW * 0.52F, controlW);
            const ImVec2 bMin(controlRight - btnW, std::round(midY - btnH * 0.5F));
            const ImVec2 bMax(controlRight, std::round(midY + btnH * 0.5F));
            const float bRad = btnH * 0.48F;
            list->AddRectFilled(bMin, bMax, btnFill, bRad);
            list->AddRect(bMin, bMax, btnBorder, bRad, 0, selected ? 1.5F : 1.0F);
            const float contentLeft = (bMin.x + bMax.x - (txtW + chevExtra)) * 0.5F;
            DrawBodyText(list, fonts, drawSz, ImVec2(std::round(contentLeft), std::round(midY - drawSz * 0.50F)),
                         btnText, btnLabel);
            if (isOpenAction) {
                const float chX = std::round(contentLeft + txtW + chevGap);
                list->AddTriangleFilled(ImVec2(chX + chW, midY), ImVec2(chX, midY - chH * 0.5F),
                                        ImVec2(chX, midY + chH * 0.5F), btnText);
            }
            continue;
        }

        // 5. Multi-Option Stepper (sleek surface + crisp chevrons + discrete step bar).
        const bool hasPips = row.Values.size() >= 3U && row.Values.size() <= 8U;
        const float stepH = std::round(rowH * (hasPips ? 0.70F : 0.62F));
        const ImVec2 sMin(controlRight - controlW, std::round(midY - stepH * 0.5F));
        const ImVec2 sMax(controlRight, std::round(midY + stepH * 0.5F));
        const float sRad = std::round(stepH * 0.28F);
        list->AddRectFilled(sMin, sMax, selected ? kControlSurfaceSel : kControlSurface, sRad);
        list->AddRect(sMin, sMax, selected ? WithAlpha(kSelectRim, 185) : kDivider, sRad, 0, selected ? 1.5F : 1.0F);

        const float chevH = stepH * 0.25F;
        const float chevW = chevH * 0.70F;
        const float chevPad = std::round(stepH * 0.34F);
        const bool canStep = row.Values.size() > 1U;
        const ImU32 activeChev = selected ? kSelectRim : ScaleAlpha(kControlText, 0.45F);
        const ImU32 mutedChev = ScaleAlpha(kControlText, 0.16F);
        const float textCenterY = hasPips ? (midY - stepH * 0.12F) : midY;
        const float lx = sMin.x + chevPad;
        list->AddTriangleFilled(ImVec2(lx, textCenterY), ImVec2(lx + chevW, textCenterY - chevH * 0.5F),
                                ImVec2(lx + chevW, textCenterY + chevH * 0.5F), canStep ? activeChev : mutedChev);
        const float rx = sMax.x - chevPad;
        list->AddTriangleFilled(ImVec2(rx, textCenterY), ImVec2(rx - chevW, textCenterY - chevH * 0.5F),
                                ImVec2(rx - chevW, textCenterY + chevH * 0.5F), canStep ? activeChev : mutedChev);

        const float baseStepValSz = hasPips ? std::round(valueSize * 0.92F) : valueSize;
        const bool hasSwatch = (value.SwatchRgba32 != 0U);
        const float swatchR = hasSwatch ? std::max(4.0F, std::round(baseStepValSz * 0.34F)) : 0.0F;
        const float swatchGap = hasSwatch ? std::max(5.0F, std::round(baseStepValSz * 0.34F)) : 0.0F;
        const float swatchExtra = hasSwatch ? (swatchR * 2.0F + swatchGap) : 0.0F;
        const float maxInnerW = std::max(20.0F, controlW - (chevPad + chevW) * 2.35F);
        const float maxValW = std::max(16.0F, maxInnerW - swatchExtra);
        const float rawValW = TextWidth(BodyFont(fonts, baseStepValSz), baseStepValSz, chipText);
        const float valSz = rawValW > maxValW ? std::max(10.0F, baseStepValSz * (maxValW / rawValW)) : baseStepValSz;
        const float valW = TextWidth(BodyFont(fonts, valSz), valSz, chipText);
        const float contentLeft = (sMin.x + sMax.x - (swatchExtra + valW)) * 0.5F;
        if (hasSwatch) {
            const ImU32 swatchCol = (value.SwatchRgba32 & 0xFF000000U) != 0U
                                        ? static_cast<ImU32>(value.SwatchRgba32)
                                        : WithAlpha(static_cast<ImU32>(value.SwatchRgba32), 255U);
            const float sr = static_cast<float>(swatchCol & 0xFFU);
            const float sg = static_cast<float>((swatchCol >> 8U) & 0xFFU);
            const float sb = static_cast<float>((swatchCol >> 16U) & 0xFFU);
            const float luma = 0.299F * sr + 0.587F * sg + 0.114F * sb;
            const ImVec2 sc(std::round(contentLeft + swatchR), std::round(textCenterY));
            const ImU32 outerBorder = luma > 160.0F ? IM_COL32(20, 24, 30, 130) : IM_COL32(255, 255, 255, 115);
            const ImU32 innerRing = luma > 160.0F ? IM_COL32(0, 0, 0, 48) : IM_COL32(255, 255, 255, 58);
            list->AddCircleFilled(ImVec2(sc.x, sc.y + 1.0F), swatchR, IM_COL32(0, 0, 0, 44), 24);
            list->AddCircleFilled(sc, swatchR, swatchCol, 24);
            list->AddCircle(sc, swatchR, outerBorder, 24, 1.25F);
            list->AddCircle(sc, std::max(1.0F, swatchR - 1.25F), innerRing, 24, 0.75F);
        }
        DrawBodyText(list, fonts, valSz,
                     ImVec2(std::round(contentLeft + swatchExtra), std::round(textCenterY - valSz * 0.50F)),
                     kControlText, chipText);

        if (hasPips) {
            const size_t n = row.Values.size();
            const float pipH = std::max(2.5F, std::round(stepH * 0.068F));
            const float pipGap = std::max(3.5F, std::round(stepH * 0.105F));
            const float pipSpanW = std::min(controlW * 0.58F, static_cast<float>(n) * stepH * 0.50F);
            const float pipW = std::max(6.0F, (pipSpanW - pipGap * static_cast<float>(n - 1U)) / static_cast<float>(n));
            const float totalPipW = pipW * static_cast<float>(n) + pipGap * static_cast<float>(n - 1U);
            float px = std::round((sMin.x + sMax.x - totalPipW) * 0.5F);
            const float py = std::round(sMax.y - pipH - std::max(3.0F, stepH * 0.085F));
            for (size_t p = 0U; p < n; ++p) {
                const bool cur = static_cast<int>(p) == row.Current;
                const ImU32 pipCol = cur ? (selected ? kSelectRim : kOther) : ScaleAlpha(kNoteText, 0.28F);
                list->AddRectFilled(ImVec2(px, py), ImVec2(px + pipW, py + pipH), pipCol, pipH * 0.5F);
                px += pipW + pipGap;
            }
        }
    }

    // --- Anchored Bottom Description Strip & Right-Aligned Action Prompts ---
    const float descZoneH = bottomBandH * 0.50F;
    const float footZoneH = bottomBandH - descZoneH;
    const float descMidY = bottomBandTop + descZoneH * 0.52F;
    const float footMidY = bottomBandTop + descZoneH + footZoneH * 0.46F;
    const float noteSize = std::round(height * 0.0215F);

    if (sidebarFocused && activeCat < categories.size()) {
        const std::string& cat = categories[activeCat];
        const char* catNote = "Press A or Right to adjust settings in this category";
        if (cat == "Display") {
            catNote = "Resolution, fog, upscaling, HD textures, and overlays";
        } else if (cat == "Appearance") {
            catNote = "Customise character and visual colour presets";
        } else if (cat == "Controls") {
            catNote = state.ControlConfig != nullptr
                          ? "Button mapping, deadzones, camera, motion, and HD Rumble"
                          : "Camera, motion controls, and HD Rumble";
        } else if (cat == "Audio") {
            catNote = "Adjust overall, music, and sound effect volume";
        } else if (cat == "Cheats") {
            catNote = "Optional gameplay modifiers and custom cheats";
        } else if (cat == "Save states") {
            catNote = "Save, load, overwrite, or delete snapshot slots";
        } else if (cat == "System") {
            catNote = state.AvailableLanguages.size() > 1U
                          ? "Language, Mii selection, and software updates"
                          : "Mii selection and software updates";
        }
        const float accentW = std::max(3.0F, std::round(height * 0.0032F));
        const float accentH = std::round(noteSize * 0.92F);
        list->AddRectFilled(ImVec2(rowLeft, std::round(descMidY - accentH * 0.5F)),
                            ImVec2(rowLeft + accentW, std::round(descMidY + accentH * 0.5F)),
                            kSelectRim, accentW * 0.5F);
        const float textStartX = rowLeft + accentW + std::round(noteSize * 0.55F);
        const float maxNoteW = std::max(40.0F, rowRight - textStartX);
        const float rawNoteW = TextWidth(BodyFont(fonts, noteSize), noteSize, catNote);
        const float drawNoteSz = rawNoteW > maxNoteW ? std::max(10.0F, noteSize * (maxNoteW / rawNoteW)) : noteSize;
        DrawBodyText(list, fonts, drawNoteSz,
                     ImVec2(textStartX, std::round(descMidY - drawNoteSz * 0.50F)), kNoteText, catNote);
    } else if (const size_t selected = state.TheMenu.Selected(); selected < rows.size()) {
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
                dynamicNote = "Custom HD textures from textures/ (Half uses less memory)";
            } else {
                dynamicNote = "No pack found in " + hooks.Identity.SwitchPath("textures/");
            }
#else
            dynamicNote = "Custom HD textures from textures/ (Half uses less memory)";
#endif
            note = dynamicNote.c_str();
        }
        if (const int slotIdx = SavestateSlotIndexFromKey(rows[selected].Key); slotIdx >= 0) {
            const auto& slotInfo = state.SavestateSlotInfos[static_cast<size_t>(slotIdx)];
            note = slotInfo.Occupied
                       ? "Press A to load, X to overwrite, or Y to delete this slot"
                       : "Empty slot - press A to save current gameplay and save data";
        }
        if (rows[selected].Key == "menu_combo") {
            dynamicNote = std::string("Hold ") +
                          ShortcutComboLabel(state.TheMenu.ActiveShortcutCombo()) +
                          " for 0.5s to open or close Settings";
            note = dynamicNote.c_str();
        }
        if (rows[selected].Key == "hud_scale") {
            note = state.DockedMode
                       ? "HUD size in docked mode"
                       : "HUD size in handheld mode";
        }
        if (rows[selected].Key == "language") {
            if (rows[selected].Current != rows[selected].Configured) {
                note = "Restart the game to apply the new language";
            } else if (rows[selected].Current == 0) {
                dynamicNote = "Follow Switch system language (active: " +
                              state.ActiveBootLanguageLabel + ")";
                note = dynamicNote.c_str();
            } else {
                note = "Game language (applies on next launch)";
            }
        }
        if (rows[selected].Key == "mii") {
            note = StarboardCtr::MiiBridge::HasBridgeMiis()
                       ? "Mii shown on your save file (next start)"
                       : "Create Miis in the Switch Mii Editor";
        }
        if (rows[selected].Key == "edit_miis" &&
            (state.MiiEditorPendingFrames > 0 || state.MiiEditorRequested)) {
            note = "Opening Switch Mii Editor...";
        }
        if (rows[selected].Key.rfind("gw_cheat_", 0U) == 0U && rows[selected].Key != "gw_cheat_mismatch") {
            const size_t idx = static_cast<size_t>(std::strtoull(rows[selected].Key.c_str() + 9U, nullptr, 10));
            const auto& entries = state.GatewayCheats.Entries();
            if (idx < entries.size() && (entries[idx].StaticCodePatch || entries[idx].HitCodePatch)) {
                note = "Requires ARM32 code patching";
            }
        }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
        if (rows[selected].Key == "update_channel") {
            if (!state.DevModeUnlocked) {
                if (state.DevUnlockTaps >= 4 && state.DevUnlockTaps < 7) {
                    const int left = 7 - state.DevUnlockTaps;
                    dynamicNote = std::to_string(left) +
                                  (left == 1 ? " more press to unlock developer options"
                                             : " more presses to unlock developer options");
                    note = dynamicNote.c_str();
                } else {
                    note = "Receiving stable releases";
                }
            } else if (state.DevJustUnlocked) {
                note = "Developer options unlocked";
            } else {
                note = "Switch between stable releases and test pre-releases";
            }
        }
        if (rows[selected].Key == "update_version") {
            std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
            if (state.ReleaseListLoading) {
                note = "Loading releases from GitHub...";
            } else if (!state.ReleaseListError.empty() && state.ReleaseListEntries.empty()) {
                dynamicNote = "Could not load releases: " + state.ReleaseListError;
                note = dynamicNote.c_str();
            } else if (state.ReleaseListEntries.empty()) {
                note = "Press A to load available releases";
            } else if (rows[selected].Current == 0) {
                note = "Press A to choose a specific version";
            } else {
                dynamicNote = "Selected " + rows[selected].Values[static_cast<size_t>(rows[selected].Current)].Name +
                              ", press Update game to install";
                note = dynamicNote.c_str();
            }
        }
        if (rows[selected].Key == "check_updates" && updaterSnap.has_value() && !updaterSnap->NoteText.empty()) {
            note = updaterSnap->NoteText.c_str();
        }
#endif
        if (note != nullptr) {
            const float accentW = std::max(3.0F, std::round(height * 0.0032F));
            const float accentH = std::round(noteSize * 0.92F);
            list->AddRectFilled(ImVec2(rowLeft, std::round(descMidY - accentH * 0.5F)),
                                ImVec2(rowLeft + accentW, std::round(descMidY + accentH * 0.5F)),
                                kSelectRim, accentW * 0.5F);
            const float textStartX = rowLeft + accentW + std::round(noteSize * 0.55F);
            const float maxNoteW = std::max(40.0F, rowRight - textStartX);
            const float rawNoteW = TextWidth(BodyFont(fonts, noteSize), noteSize, note);
            const float drawNoteSz = rawNoteW > maxNoteW ? std::max(10.0F, noteSize * (maxNoteW / rawNoteW)) : noteSize;
            DrawBodyText(list, fonts, drawNoteSz,
                         ImVec2(textStartX, std::round(descMidY - drawNoteSz * 0.50F)), kNoteText, note);
        }
    }

    // Subtle divider between description strip and button prompt bar.
    list->AddLine(ImVec2(rowLeft, std::round(bottomBandTop + descZoneH)),
                  ImVec2(rowRight, std::round(bottomBandTop + descZoneH)), ScaleAlpha(kDivider, 0.55F), 1.0F);

    // Action prompts: right-aligned Joy-Con caps, dynamically adapted to the active row.
    struct FooterPrompt {
        const char* Cap = "";
        const char* Label = "";
        bool SliderBadge = false;
    };
    std::array<FooterPrompt, 4> prompts{};
    size_t promptCount = 0U;
    const char* change = sidebarFocused ? "Open" : "Change";
    const char* close = (hasTabs && !sidebarFocused) ? "Back" : "Close";
    bool isSavestateSlotRow = false;
    bool savestateSlotOccupied = false;
    bool isSliderRow = false;
    bool selectedCanReset = false;
    bool anyResettableVisible = false;
    for (const auto& r : rows) {
        if (!r.Hidden && r.CanReset()) {
            anyResettableVisible = true;
            break;
        }
    }
    if (!sidebarFocused) {
        if (const size_t selected = state.TheMenu.Selected(); selected < rows.size()) {
            if (const int slotIdx = SavestateSlotIndexFromKey(rows[selected].Key); slotIdx >= 0) {
                isSavestateSlotRow = true;
                savestateSlotOccupied = state.SavestateSlotInfos[static_cast<size_t>(slotIdx)].Occupied;
                change = savestateSlotOccupied ? "Load" : "Save";
            } else if (rows[selected].Key == "edit_miis") {
                change = (state.MiiEditorPendingFrames > 0 || state.MiiEditorRequested) ? "Opening..." : "Open";
            } else if (rows[selected].Key == "button_mapping") {
                change = "Open";
            } else if (rows[selected].Key == "update_version") {
                change = "Choose";
            } else if (rows[selected].IsSlider) {
                isSliderRow = true;
                change = "Adjust";
            }
            selectedCanReset = rows[selected].CanReset();
        }
    }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    if (updaterSnap.has_value() &&
        (updaterSnap->Phase == SwitchUpdaterUiPhase::Checking ||
         updaterSnap->Phase == SwitchUpdaterUiPhase::Downloading)) {
        close = "Cancel";
    }
    if (!sidebarFocused) {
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
    }
#endif
    if (isSavestateSlotRow) {
        prompts[promptCount++] = {"A", change, false};
        if (savestateSlotOccupied) {
            prompts[promptCount++] = {"X", "Overwrite", false};
            prompts[promptCount++] = {"Y", "Delete", false};
        }
        prompts[promptCount++] = {"B", close, false};
    } else {
        prompts[promptCount++] = {"A", change, isSliderRow};
        if (!sidebarFocused && selectedCanReset) {
            prompts[promptCount++] = {"Y", "Reset", false};
        }
        if (!sidebarFocused && anyResettableVisible) {
            prompts[promptCount++] = {"X", "Reset all", false};
        }
        prompts[promptCount++] = {"B", close, false};
    }

    float capSize = std::round(height * 0.0285F);
    float footerTextSz = std::round(height * 0.0205F);
    float capGap = std::round(capSize * 0.34F);
    float groupGap = std::round(capSize * 1.05F);
    const auto badgeWFor = [](const FooterPrompt& p, float cSz) {
        return p.SliderBadge ? std::round(cSz * 1.38F) : cSz;
    };
    const auto measurePrompts = [&](float cSz, float tSz, float cGap, float gGap) {
        float total = 0.0F;
        for (size_t i = 0U; i < promptCount; ++i) {
            total += badgeWFor(prompts[i], cSz) + cGap + TextWidth(BodyFont(fonts, tSz), tSz, prompts[i].Label);
            if (i + 1U < promptCount) total += gGap;
        }
        return total;
    };
    float promptW = measurePrompts(capSize, footerTextSz, capGap, groupGap);
    const float maxPromptW = std::max(120.0F, rowRight - rowLeft);
    if (promptW > maxPromptW && promptW > 0.0F) {
        const float shrink = std::max(0.72F, maxPromptW / promptW);
        capSize = std::max(14.0F, std::floor(capSize * shrink));
        footerTextSz = std::max(11.0F, std::floor(footerTextSz * shrink));
        capGap = std::max(4.0F, std::floor(capGap * shrink));
        groupGap = std::max(8.0F, std::floor(groupGap * shrink));
        promptW = measurePrompts(capSize, footerTextSz, capGap, groupGap);
    }
    float fx = std::max(rowLeft, std::round(rowRight - promptW));
    for (size_t i = 0U; i < promptCount; ++i) {
        const float bw = badgeWFor(prompts[i], capSize);
        if (prompts[i].SliderBadge) {
            DrawSliderStepBadge(list, ImVec2(fx + bw * 0.5F, footMidY), capSize, kBadgeBg, kBadgeBorder);
        } else {
            DrawButtonBadge(list, fonts, ImVec2(fx + bw * 0.5F, footMidY), capSize, prompts[i].Cap,
                            kBadgeBg, kBadgeBorder);
        }
        fx += bw + capGap;
        const float lblW = TextWidth(BodyFont(fonts, footerTextSz), footerTextSz, prompts[i].Label);
        DrawBodyText(list, fonts, footerTextSz, ImVec2(fx, std::round(footMidY - footerTextSz * 0.50F)),
                     kNoteText, prompts[i].Label);
        fx += lblW + groupGap;
    }

#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    // --- Floating Switch-style Dropdown Picker for Target version ---
    if (state.VersionDropdownOpen) {
        const Row* verRow = state.TheMenu.Find("update_version");
        if (verRow != nullptr && !verRow->Values.empty()) {
            list->AddRectFilled(panelMin, panelMax, IM_COL32(0, 0, 0, 128), rounding);
            const size_t totalItems = verRow->Values.size();
            bool loadingNow = false;
            std::string loadErr;
            {
                std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
                loadingNow = state.ReleaseListLoading;
                loadErr = state.ReleaseListError;
            }
            const int maxVisible = 6;
            const int visCount = std::max(1, std::min<int>(static_cast<int>(totalItems), maxVisible));
            const bool showStatusLine = loadingNow || (!loadErr.empty() && totalItems <= 1U);
            const float dropW = std::round(panelWidth * 0.48F);
            const float dropHeaderH = std::round(height * 0.062F);
            const float dropItemH = std::round(height * 0.056F);
            const float dropItemGap = std::max(3.0F, std::round(height * 0.006F));
            const float dropPad = std::round(height * 0.018F);
            const float statusLineH = showStatusLine ? std::round(height * 0.036F) : 0.0F;
            const float dropFootH = std::round(height * 0.052F);
            const float listH = static_cast<float>(visCount) * dropItemH +
                                static_cast<float>(std::max(0, visCount - 1)) * dropItemGap;
            const float dropH = dropHeaderH + dropPad + listH + statusLineH + dropPad + dropFootH;
            const ImVec2 dMin(std::round(panelMin.x + (panelWidth - dropW) * 0.5F),
                              std::round(panelMin.y + (panelHeight - dropH) * 0.5F));
            const ImVec2 dMax(dMin.x + dropW, dMin.y + dropH);
            const float dRound = std::round(height * 0.018F);

            // Elevation shadow + modal card frame.
            list->AddRectFilled(ImVec2(dMin.x - 4.0F, dMin.y + 8.0F), ImVec2(dMax.x + 4.0F, dMax.y + 12.0F),
                                ScaleAlpha(kShadow, 0.58F), dRound + 4.0F);
            list->AddRectFilled(ImVec2(dMin.x - 2.0F, dMin.y - 2.0F), ImVec2(dMax.x + 2.0F, dMax.y + 2.0F),
                                WithAlpha(kSelectRim, 220), dRound + 2.0F);
            list->AddRectFilled(dMin, dMax, kPanel, dRound);
            list->AddRectFilled(dMin, ImVec2(dMax.x, dMin.y + dropHeaderH), kPanelLight, dRound,
                                ImDrawFlags_RoundCornersTop);
            list->AddRectFilled(ImVec2(dMin.x, dMax.y - dropFootH), dMax, kFooterBg, dRound,
                                ImDrawFlags_RoundCornersBottom);
            list->AddRectFilled(ImVec2(dMin.x, dMin.y + dropHeaderH - 1.0F),
                                ImVec2(dMax.x, dMin.y + dropHeaderH + 0.5F), kDivider);
            list->AddRectFilled(ImVec2(dMin.x, dMax.y - dropFootH - 1.0F),
                                ImVec2(dMax.x, dMax.y - dropFootH + 0.5F), kDivider);

            const float hdrTextSz = std::round(height * 0.0265F);
            DrawBodyText(list, fonts, hdrTextSz,
                         ImVec2(std::round(dMin.x + dropPad * 1.1F),
                                std::round(dMin.y + (dropHeaderH - hdrTextSz) * 0.50F)),
                         kSelectedText, "Target version");

            const int cursor = std::clamp(state.VersionDropdownCursor, 0, static_cast<int>(totalItems) - 1);
            int scrollTop = std::clamp(state.VersionDropdownScroll, 0,
                                       std::max(0, static_cast<int>(totalItems) - visCount));
            if (cursor < scrollTop) scrollTop = cursor;
            if (cursor >= scrollTop + visCount) scrollTop = cursor - visCount + 1;
            state.VersionDropdownScroll = scrollTop;

            const float itemLeft = dMin.x + dropPad;
            const bool hasScroll = static_cast<int>(totalItems) > visCount;
            const float scrollTrackW = hasScroll ? std::max(4.0F, std::round(height * 0.0045F)) : 0.0F;
            const float itemRight = dMax.x - dropPad - (hasScroll ? (scrollTrackW + dropPad * 0.55F) : 0.0F);
            const float itemTextSz = std::round(height * 0.0245F);
            const float itemRad = std::round(dropItemH * 0.24F);
            float iy = dMin.y + dropHeaderH + dropPad;
            for (int vi = 0; vi < visCount; ++vi) {
                const int idx = scrollTop + vi;
                if (idx >= static_cast<int>(totalItems)) break;
                const bool isFocused = (idx == cursor);
                const bool isCurrent = (idx == verRow->Current);
                const ImVec2 iMin(itemLeft, std::round(iy));
                const ImVec2 iMax(itemRight, std::round(iy + dropItemH));
                const float iMidY = (iMin.y + iMax.y) * 0.5F;
                if (isFocused) {
                    list->AddRectFilled(iMin, iMax, kControlSurfaceSel, itemRad);
                    list->AddRect(iMin, iMax, kSelectRim, itemRad, 0, 1.8F);
                    const float barW = std::max(3.5F, std::round(height * 0.0038F));
                    const float barH = std::round(dropItemH * 0.54F);
                    list->AddRectFilled(ImVec2(iMin.x + 6.0F, std::round(iMidY - barH * 0.5F)),
                                        ImVec2(iMin.x + 6.0F + barW, std::round(iMidY + barH * 0.5F)),
                                        kSelectRim, barW * 0.5F);
                } else {
                    list->AddRectFilled(iMin, iMax, ScaleAlpha(kControlSurface, 0.55F), itemRad);
                }
                const char* itemLabel = verRow->Values[static_cast<size_t>(idx)].Name.c_str();
                const float lblX = std::round(iMin.x + dropItemH * 0.42F);
                const float rightReserve = isCurrent ? (dropItemH * 0.65F) : (dropItemH * 0.30F);
                const float maxLblW = std::max(40.0F, (iMax.x - rightReserve) - lblX);
                const float rawW = TextWidth(BodyFont(fonts, itemTextSz), itemTextSz, itemLabel);
                const float drawSz = rawW > maxLblW ? std::max(10.0F, itemTextSz * (maxLblW / rawW)) : itemTextSz;
                DrawBodyText(list, fonts, drawSz, ImVec2(lblX, std::round(iMidY - drawSz * 0.50F)),
                             isFocused ? kSelectedText : kText, itemLabel);
                if (isCurrent) {
                    const float dotR = std::max(4.5F, std::round(dropItemH * 0.13F));
                    list->AddCircleFilled(ImVec2(iMax.x - dropItemH * 0.36F, iMidY), dotR, kOn, 20);
                }
                iy += dropItemH + dropItemGap;
            }

            if (hasScroll) {
                const float trackX = dMax.x - dropPad - scrollTrackW;
                const float trackTop = dMin.y + dropHeaderH + dropPad;
                const float trackH = listH;
                list->AddRectFilled(ImVec2(trackX, trackTop), ImVec2(trackX + scrollTrackW, trackTop + trackH),
                                    ScaleAlpha(kDivider, 0.55F), scrollTrackW * 0.5F);
                const float thumbH = std::max(20.0F, trackH * (static_cast<float>(visCount) /
                                                               static_cast<float>(totalItems)));
                const float maxScroll = static_cast<float>(std::max<int>(1, static_cast<int>(totalItems) - visCount));
                const float thumbY = trackTop + (trackH - thumbH) * (static_cast<float>(scrollTop) / maxScroll);
                list->AddRectFilled(ImVec2(trackX, thumbY), ImVec2(trackX + scrollTrackW, thumbY + thumbH),
                                    kSelectRim, scrollTrackW * 0.5F);
            }

            if (showStatusLine) {
                const std::string statusMsg =
                    loadingNow ? std::string("Loading releases from GitHub...")
                               : ("Could not load releases: " + loadErr);
                const float stSz = std::round(height * 0.0195F);
                const float stY = std::round(dMin.y + dropHeaderH + dropPad + listH + statusLineH * 0.5F - stSz * 0.5F);
                const float maxStW = std::max(40.0F, dropW - dropPad * 2.0F);
                const float rawStW = TextWidth(BodyFont(fonts, stSz), stSz, statusMsg.c_str());
                const float drawStSz = rawStW > maxStW ? std::max(10.0F, stSz * (maxStW / rawStW)) : stSz;
                DrawBodyText(list, fonts, drawStSz, ImVec2(std::round(itemLeft), stY), kNoteText, statusMsg.c_str());
            }

            // Dropdown footer prompts: [A] Select   [B] Cancel
            const float dFootMidY = dMax.y - dropFootH * 0.5F;
            const float dCapSz = std::round(height * 0.025F);
            const float dFootSz = std::round(height * 0.0195F);
            const float dCapGap = std::round(dCapSz * 0.34F);
            const float dGrpGap = std::round(dCapSz * 1.05F);
            const float selW = TextWidth(BodyFont(fonts, dFootSz), dFootSz, "Select");
            const float canW = TextWidth(BodyFont(fonts, dFootSz), dFootSz, "Cancel");
            const float dPromptW = dCapSz + dCapGap + selW + dGrpGap + dCapSz + dCapGap + canW;
            float dfx = std::round(dMax.x - dropPad - dPromptW);
            DrawButtonBadge(list, fonts, ImVec2(dfx + dCapSz * 0.5F, dFootMidY), dCapSz, "A", kBadgeBg, kBadgeBorder);
            dfx += dCapSz + dCapGap;
            DrawBodyText(list, fonts, dFootSz, ImVec2(dfx, std::round(dFootMidY - dFootSz * 0.50F)), kNoteText,
                         "Select");
            dfx += selW + dGrpGap;
            DrawButtonBadge(list, fonts, ImVec2(dfx + dCapSz * 0.5F, dFootMidY), dCapSz, "B", kBadgeBg, kBadgeBorder);
            dfx += dCapSz + dCapGap;
            DrawBodyText(list, fonts, dFootSz, ImVec2(dfx, std::round(dFootMidY - dFootSz * 0.50F)), kNoteText,
                         "Cancel");
        }
    }
#endif

    // --- Interactive Controller Button Mapping Sub-Modal ---
    if (state.ButtonMapOpen && state.ControlConfig != nullptr) {
        const auto cfg = state.ControlConfig->Snapshot().Config;
        list->AddRectFilled(panelMin, panelMax, IM_COL32(0, 0, 0, 132), rounding);
        constexpr int kMaxVisible = 7;
        const int totalItems = kButtonMapRowCount;
        const int visCount = std::min(totalItems, kMaxVisible);
        const float modalW = std::round(panelWidth * 0.56F);
        const float modalHdrH = std::round(height * 0.062F);
        const float itemH = std::round(height * 0.054F);
        const float itemGap = std::max(3.0F, std::round(height * 0.006F));
        const float modalPad = std::round(height * 0.018F);
        const float bannerGap = state.ButtonMapCapturing ? std::round(modalPad * 0.65F) : 0.0F;
        const float bannerH = state.ButtonMapCapturing ? std::round(height * 0.044F) : 0.0F;
        const float modalFootH = std::round(height * 0.052F);
        const float listH = static_cast<float>(visCount) * itemH +
                            static_cast<float>(std::max(0, visCount - 1)) * itemGap;
        const float modalH = modalHdrH + modalPad + listH + bannerGap + bannerH + modalPad + modalFootH;
        const ImVec2 mMin(std::round(panelMin.x + (panelWidth - modalW) * 0.5F),
                          std::round(panelMin.y + (panelHeight - modalH) * 0.5F));
        const ImVec2 mMax(mMin.x + modalW, mMin.y + modalH);
        const float mRound = std::round(height * 0.018F);

        // Elevation shadow + modal card frame.
        list->AddRectFilled(ImVec2(mMin.x - 4.0F, mMin.y + 8.0F), ImVec2(mMax.x + 4.0F, mMax.y + 12.0F),
                            ScaleAlpha(kShadow, 0.58F), mRound + 4.0F);
        list->AddRectFilled(ImVec2(mMin.x - 2.0F, mMin.y - 2.0F), ImVec2(mMax.x + 2.0F, mMax.y + 2.0F),
                            WithAlpha(kSelectRim, 220), mRound + 2.0F);
        list->AddRectFilled(mMin, mMax, kPanel, mRound);
        list->AddRectFilled(mMin, ImVec2(mMax.x, mMin.y + modalHdrH), kPanelLight, mRound,
                            ImDrawFlags_RoundCornersTop);
        list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH), mMax, kFooterBg, mRound,
                            ImDrawFlags_RoundCornersBottom);
        list->AddRectFilled(ImVec2(mMin.x, mMin.y + modalHdrH - 1.0F),
                            ImVec2(mMax.x, mMin.y + modalHdrH + 0.5F), kDivider);
        list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH - 1.0F),
                            ImVec2(mMax.x, mMax.y - modalFootH + 0.5F), kDivider);

        const int cursor = std::clamp(state.ButtonMapSelected, 0, totalItems - 1);
        int scrollTop = std::clamp(state.ButtonMapScroll, 0, std::max(0, totalItems - visCount));
        if (cursor < scrollTop) scrollTop = cursor;
        if (cursor >= scrollTop + visCount) scrollTop = cursor - visCount + 1;
        state.ButtonMapScroll = scrollTop;

        const float hdrTextSz = std::round(height * 0.0265F);
        DrawBodyText(list, fonts, hdrTextSz,
                     ImVec2(std::round(mMin.x + modalPad * 1.1F),
                            std::round(mMin.y + (modalHdrH - hdrTextSz) * 0.50F)),
                     kSelectedText, "Button mapping");
        char cntBuf[24];
        std::snprintf(cntBuf, sizeof(cntBuf), "%d / %d", cursor + 1, totalItems);
        const float cntSz = std::round(height * 0.0195F);
        const float cntW = TextWidth(BodyFont(fonts, cntSz), cntSz, cntBuf);
        DrawBodyText(list, fonts, cntSz,
                     ImVec2(std::round(mMax.x - modalPad * 1.1F - cntW),
                            std::round(mMin.y + (modalHdrH - cntSz) * 0.52F)),
                     kNoteText, cntBuf);

        const float itemLeft = mMin.x + modalPad;
        const bool hasScroll = totalItems > visCount;
        const float scrollTrackW = hasScroll ? std::max(4.0F, std::round(height * 0.0045F)) : 0.0F;
        const float itemRight = mMax.x - modalPad - (hasScroll ? (scrollTrackW + modalPad * 0.55F) : 0.0F);
        const float itemTextSz = std::round(height * 0.0235F);
        const float pillTextSz = std::round(height * 0.0215F);
        const float itemRad = std::round(itemH * 0.24F);
        float iy = mMin.y + modalHdrH + modalPad;
        for (int vi = 0; vi < visCount; ++vi) {
            const int idx = scrollTop + vi;
            if (idx >= totalItems) break;
            const bool isResetRow = (idx == static_cast<int>(kButtonMapEntries.size()));
            const bool isFocused = (idx == cursor);
            const bool isCapturingRow =
                state.ButtonMapCapturing && !isResetRow &&
                (kButtonMapEntries[static_cast<size_t>(idx)].Action == state.ButtonMapCaptureAction);
            const ImVec2 iMin(itemLeft, std::round(iy));
            const ImVec2 iMax(itemRight, std::round(iy + itemH));
            const float iMidY = (iMin.y + iMax.y) * 0.5F;
            if (isFocused || isCapturingRow) {
                list->AddRectFilled(iMin, iMax, kControlSurfaceSel, itemRad);
                list->AddRect(iMin, iMax, isCapturingRow ? kOn : kSelectRim, itemRad, 0, 1.8F);
                const float barW = std::max(3.5F, std::round(height * 0.0038F));
                const float barH = std::round(itemH * 0.54F);
                list->AddRectFilled(ImVec2(iMin.x + 6.0F, std::round(iMidY - barH * 0.5F)),
                                    ImVec2(iMin.x + 6.0F + barW, std::round(iMidY + barH * 0.5F)),
                                    isCapturingRow ? kOn : kSelectRim, barW * 0.5F);
            } else {
                list->AddRectFilled(iMin, iMax, ScaleAlpha(kControlSurface, 0.55F), itemRad);
            }

            const char* actionLabel =
                isResetRow ? "Reset to defaults" : kButtonMapEntries[static_cast<size_t>(idx)].Label;
            const char* pillLabel = "Reset";
            if (!isResetRow) {
                if (isCapturingRow) {
                    pillLabel = "...";
                } else {
                    const size_t actionIdx =
                        static_cast<size_t>(kButtonMapEntries[static_cast<size_t>(idx)].Action);
                    const NativeGamepadButton bound =
                        actionIdx < cfg.Bindings.size() ? cfg.Bindings[actionIdx].Gamepad
                                                        : NativeGamepadButton::None;
                    pillLabel = SwitchGamepadButtonLabel(bound);
                }
            }

            const float pillH = std::round(itemH * 0.64F);
            const float pillTxtW = TextWidth(BodyFont(fonts, pillTextSz), pillTextSz, pillLabel);
            const float pillW = std::max(itemH * 1.45F, pillTxtW + pillH * 0.85F);
            const ImVec2 pMax(iMax.x - std::round(itemH * 0.22F), std::round(iMidY + pillH * 0.5F));
            const ImVec2 pMin(pMax.x - pillW, std::round(iMidY - pillH * 0.5F));
            const float pRad = pillH * 0.45F;
            ImU32 pFill = isCapturingRow ? kOn : (isFocused ? kOther : kControlSurface);
            ImU32 pBorder = isCapturingRow ? kOn : (isFocused ? WithAlpha(kOther, 220) : kDivider);
            ImU32 pInk = isCapturingRow ? ContrastTextOn(kOn)
                                        : (isFocused ? ContrastTextOn(kOther) : kControlText);
            list->AddRectFilled(pMin, pMax, pFill, pRad);
            list->AddRect(pMin, pMax, pBorder, pRad, 0, 1.2F);
            DrawBodyText(list, fonts, pillTextSz,
                         ImVec2(std::round((pMin.x + pMax.x - pillTxtW) * 0.5F),
                                std::round(iMidY - pillTextSz * 0.50F)),
                         pInk, pillLabel);

            const float lblX = std::round(iMin.x + itemH * 0.42F);
            const float maxLblW = std::max(40.0F, (pMin.x - itemH * 0.28F) - lblX);
            const float rawW = TextWidth(BodyFont(fonts, itemTextSz), itemTextSz, actionLabel);
            const float drawSz = rawW > maxLblW ? std::max(10.0F, itemTextSz * (maxLblW / rawW)) : itemTextSz;
            DrawBodyText(list, fonts, drawSz, ImVec2(lblX, std::round(iMidY - drawSz * 0.50F)),
                         isFocused ? kSelectedText : kText, actionLabel);
            iy += itemH + itemGap;
        }

        if (hasScroll) {
            const float trackX = mMax.x - modalPad - scrollTrackW;
            const float trackTop = mMin.y + modalHdrH + modalPad;
            const float trackH = listH;
            list->AddRectFilled(ImVec2(trackX, trackTop), ImVec2(trackX + scrollTrackW, trackTop + trackH),
                                ScaleAlpha(kDivider, 0.55F), scrollTrackW * 0.5F);
            const float thumbH = std::max(20.0F, trackH * (static_cast<float>(visCount) /
                                                           static_cast<float>(totalItems)));
            const float maxScroll = static_cast<float>(std::max<int>(1, totalItems - visCount));
            const float thumbY = trackTop + (trackH - thumbH) * (static_cast<float>(scrollTop) / maxScroll);
            list->AddRectFilled(ImVec2(trackX, thumbY), ImVec2(trackX + scrollTrackW, thumbY + thumbH),
                                kSelectRim, scrollTrackW * 0.5F);
        }

        if (state.ButtonMapCapturing) {
            const float bTop = std::round(mMin.y + modalHdrH + modalPad + listH + bannerGap);
            const ImVec2 bMin(itemLeft, bTop);
            const ImVec2 bMax(mMax.x - modalPad, bTop + bannerH);
            const float bRad = std::round(bannerH * 0.26F);
            list->AddRectFilled(bMin, bMax, ScaleAlpha(kControlSurfaceSel, 0.92F), bRad);
            list->AddRect(bMin, bMax, kOn, bRad, 0, 1.4F);
            const float elapsed =
                std::chrono::duration<float>(std::chrono::steady_clock::now() - state.ButtonMapCaptureStartedAt)
                    .count();
            const float remFrac =
                std::clamp(1.0F - elapsed / kButtonMapCaptureTimeoutSeconds, 0.0F, 1.0F);
            const float progH = std::max(3.0F, std::round(bannerH * 0.11F));
            const float progW = std::max(0.0F, (bMax.x - bMin.x - 8.0F) * remFrac);
            if (progW > 1.0F) {
                list->AddRectFilled(ImVec2(bMin.x + 4.0F, bMax.y - progH - 2.0F),
                                    ImVec2(bMin.x + 4.0F + progW, bMax.y - 2.0F), kOn, progH * 0.5F);
            }
            const char* capMsg = "Press any button... (wait 5s to cancel)";
            const float capSz = std::round(height * 0.0205F);
            const float maxCapW = std::max(40.0F, (bMax.x - bMin.x) - modalPad);
            const float rawCapW = TextWidth(BodyFont(fonts, capSz), capSz, capMsg);
            const float drawCapSz = rawCapW > maxCapW ? std::max(10.0F, capSz * (maxCapW / rawCapW)) : capSz;
            const float capW = TextWidth(BodyFont(fonts, drawCapSz), drawCapSz, capMsg);
            DrawBodyText(list, fonts, drawCapSz,
                         ImVec2(std::round((bMin.x + bMax.x - capW) * 0.5F),
                                std::round((bMin.y + bMax.y - progH - drawCapSz) * 0.5F)),
                         kSelectedText, capMsg);
        }

        const float mFootMidY = mMax.y - modalFootH * 0.5F;
        const float mCapSz = std::round(height * 0.025F);
        const float mFootSz = std::round(height * 0.0195F);
        if (state.ButtonMapCapturing) {
            const char* waitTxt = "Waiting for controller input...";
            const float wW = TextWidth(BodyFont(fonts, mFootSz), mFootSz, waitTxt);
            DrawBodyText(list, fonts, mFootSz,
                         ImVec2(std::round((mMin.x + mMax.x - wW) * 0.5F),
                                std::round(mFootMidY - mFootSz * 0.50F)),
                         kNoteText, waitTxt);
        } else {
            const char* aAction = (cursor == static_cast<int>(kButtonMapEntries.size())) ? "Reset" : "Rebind";
            const float mCapGap = std::round(mCapSz * 0.34F);
            const float mGrpGap = std::round(mCapSz * 1.05F);
            const float actW = TextWidth(BodyFont(fonts, mFootSz), mFootSz, aAction);
            const float backW = TextWidth(BodyFont(fonts, mFootSz), mFootSz, "Back");
            const float mPromptW = mCapSz + mCapGap + actW + mGrpGap + mCapSz + mCapGap + backW;
            float mfx = std::round(mMax.x - modalPad - mPromptW);
            DrawButtonBadge(list, fonts, ImVec2(mfx + mCapSz * 0.5F, mFootMidY), mCapSz, "A", kBadgeBg, kBadgeBorder);
            mfx += mCapSz + mCapGap;
            DrawBodyText(list, fonts, mFootSz, ImVec2(mfx, std::round(mFootMidY - mFootSz * 0.50F)), kNoteText,
                         aAction);
            mfx += actW + mGrpGap;
            DrawButtonBadge(list, fonts, ImVec2(mfx + mCapSz * 0.5F, mFootMidY), mCapSz, "B", kBadgeBg, kBadgeBorder);
            mfx += mCapSz + mCapGap;
            DrawBodyText(list, fonts, mFootSz, ImVec2(mfx, std::round(mFootMidY - mFootSz * 0.50F)), kNoteText,
                         "Back");
        }
    }

    // --- Centered Confirmation Modal (Reset / Reset All / Overwrite / Delete) ---
    if (state.ConfirmModal.Open()) {
        list->AddRectFilled(panelMin, panelMax, IM_COL32(0, 0, 0, 148), rounding);
        const float modalW = std::clamp(std::round(panelWidth * 0.52F), 320.0F, std::round(panelWidth * 0.78F));
        const float modalHdrH = std::round(height * 0.060F);
        const float modalPad = std::round(height * 0.022F);
        const float bodyH = std::round(height * 0.068F);
        const float btnH = std::round(height * 0.058F);
        const float modalFootH = std::round(height * 0.048F);
        const float modalH = modalHdrH + modalPad + bodyH + modalPad * 0.75F + btnH + modalPad + modalFootH;
        const ImVec2 mMin(std::round(panelMin.x + (panelWidth - modalW) * 0.5F),
                          std::round(panelMin.y + (panelHeight - modalH) * 0.5F));
        const ImVec2 mMax(mMin.x + modalW, mMin.y + modalH);
        const float mRound = std::round(height * 0.018F);

        const ImU32 destructiveAccent = IM_COL32(226, 74, 74, 255);
        const ImU32 modalRim = state.ConfirmModal.Destructive ? destructiveAccent : kSelectRim;
        list->AddRectFilled(ImVec2(mMin.x - 4.0F, mMin.y + 8.0F), ImVec2(mMax.x + 4.0F, mMax.y + 12.0F),
                            ScaleAlpha(kShadow, 0.62F), mRound + 4.0F);
        list->AddRectFilled(ImVec2(mMin.x - 2.0F, mMin.y - 2.0F), ImVec2(mMax.x + 2.0F, mMax.y + 2.0F),
                            WithAlpha(modalRim, 224), mRound + 2.0F);
        list->AddRectFilled(mMin, mMax, kPanel, mRound);
        list->AddRectFilled(mMin, ImVec2(mMax.x, mMin.y + modalHdrH), kPanelLight, mRound,
                            ImDrawFlags_RoundCornersTop);
        list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH), mMax, kFooterBg, mRound,
                            ImDrawFlags_RoundCornersBottom);
        list->AddRectFilled(ImVec2(mMin.x, mMin.y + modalHdrH - 1.0F),
                            ImVec2(mMax.x, mMin.y + modalHdrH + 0.5F), kDivider);
        list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH - 1.0F),
                            ImVec2(mMax.x, mMax.y - modalFootH + 0.5F), kDivider);

        const float hdrSz = std::round(height * 0.0255F);
        DrawBodyText(list, fonts, hdrSz,
                     ImVec2(std::round(mMin.x + modalPad),
                            std::round(mMin.y + (modalHdrH - hdrSz) * 0.50F)),
                     kSelectedText, state.ConfirmModal.Title.c_str());

        const float bodySz = std::round(height * 0.024F);
        const float maxBodyW = std::max(80.0F, modalW - modalPad * 2.0F);
        const float rawBodyW = TextWidth(BodyFont(fonts, bodySz), bodySz, state.ConfirmModal.Body.c_str());
        const float drawBodySz = rawBodyW > maxBodyW ? std::max(11.0F, bodySz * (maxBodyW / rawBodyW)) : bodySz;
        const float drawnBodyW = TextWidth(BodyFont(fonts, drawBodySz), drawBodySz, state.ConfirmModal.Body.c_str());
        const float bodyCenterY = mMin.y + modalHdrH + modalPad + bodyH * 0.5F;
        DrawBodyText(list, fonts, drawBodySz,
                     ImVec2(std::round((mMin.x + mMax.x - drawnBodyW) * 0.5F),
                            std::round(bodyCenterY - drawBodySz * 0.50F)),
                     kText, state.ConfirmModal.Body.c_str());

        const float btnGap = std::round(modalPad * 0.90F);
        const float btnW = std::floor((modalW - modalPad * 2.0F - btnGap) * 0.5F);
        const float btnTop = std::round(mMin.y + modalHdrH + modalPad + bodyH + modalPad * 0.75F);
        const float btnRad = std::round(btnH * 0.28F);
        const float btnTextSz = std::round(height * 0.0235F);
        const std::array<const char*, 2> btnLabels = {"Cancel", state.ConfirmModal.ConfirmLabel.c_str()};
        for (int bi = 0; bi < 2; ++bi) {
            const bool focused = (state.ConfirmModal.FocusedButton == bi);
            const bool isConfirmDestructive = (bi == 1 && state.ConfirmModal.Destructive);
            const ImVec2 bMin(std::round(mMin.x + modalPad + static_cast<float>(bi) * (btnW + btnGap)), btnTop);
            const ImVec2 bMax(bMin.x + btnW, btnTop + btnH);
            const ImU32 accent = isConfirmDestructive ? destructiveAccent : kSelectRim;
            const ImU32 fill = focused ? accent : kControlSurface;
            const ImU32 border = focused ? accent : kDivider;
            const ImU32 ink = focused ? ContrastTextOn(accent) : kControlText;
            list->AddRectFilled(bMin, bMax, fill, btnRad);
            list->AddRect(bMin, bMax, border, btnRad, 0, focused ? 2.0F : 1.2F);
            const float maxLblW = std::max(40.0F, btnW - btnH * 0.4F);
            const float rawW = TextWidth(BodyFont(fonts, btnTextSz), btnTextSz, btnLabels[static_cast<size_t>(bi)]);
            const float drawSz = rawW > maxLblW ? std::max(10.0F, btnTextSz * (maxLblW / rawW)) : btnTextSz;
            const float lblW = TextWidth(BodyFont(fonts, drawSz), drawSz, btnLabels[static_cast<size_t>(bi)]);
            DrawBodyText(list, fonts, drawSz,
                         ImVec2(std::round((bMin.x + bMax.x - lblW) * 0.5F),
                                std::round((bMin.y + bMax.y - drawSz) * 0.50F)),
                         ink, btnLabels[static_cast<size_t>(bi)]);
        }

        const float cFootMidY = mMax.y - modalFootH * 0.5F;
        const float cCapSz = std::round(height * 0.0235F);
        const float cFootSz = std::round(height * 0.0185F);
        const float cCapGap = std::round(cCapSz * 0.34F);
        const float cGrpGap = std::round(cCapSz * 1.0F);
        const float selW = TextWidth(BodyFont(fonts, cFootSz), cFootSz, "Select");
        const float canW = TextWidth(BodyFont(fonts, cFootSz), cFootSz, "Cancel");
        const float cPromptW = cCapSz + cCapGap + selW + cGrpGap + cCapSz + cCapGap + canW;
        float cfx = std::round(mMax.x - modalPad - cPromptW);
        DrawButtonBadge(list, fonts, ImVec2(cfx + cCapSz * 0.5F, cFootMidY), cCapSz, "A", kBadgeBg, kBadgeBorder);
        cfx += cCapSz + cCapGap;
        DrawBodyText(list, fonts, cFootSz, ImVec2(cfx, std::round(cFootMidY - cFootSz * 0.50F)), kNoteText, "Select");
        cfx += selW + cGrpGap;
        DrawButtonBadge(list, fonts, ImVec2(cfx + cCapSz * 0.5F, cFootMidY), cCapSz, "B", kBadgeBg, kBadgeBorder);
        cfx += cCapSz + cCapGap;
        DrawBodyText(list, fonts, cFootSz, ImVec2(cfx, std::round(cFootMidY - cFootSz * 0.50F)), kNoteText, "Cancel");
    }
}

#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
constexpr float kUpdateToastDurationSeconds = 7.0F;

float DrawUpdateToast(State& state, float width, float height, float bottomHudLift,
                      bool overlayTopLeft) {
    if (state.TheMenu.Open()) return 0.0F;
    std::string text;
    std::optional<std::chrono::steady_clock::time_point> started;
    {
        std::lock_guard<std::mutex> lock(state.ToastMutex);
        if (!state.UpdateToastStarted.has_value() || state.UpdateToastText.empty()) {
            return 0.0F;
        }
        text = state.UpdateToastText;
        started = state.UpdateToastStarted;
    }
    if (const size_t pos = text.find("L3 + R3"); pos != std::string::npos) {
        text.replace(pos, 7U, ShortcutComboLabel(state.TheMenu.ActiveShortcutCombo()));
    }
    const float elapsed = std::chrono::duration<float>(std::chrono::steady_clock::now() - *started).count();
    if (elapsed < 0.0F || elapsed >= kUpdateToastDurationSeconds) {
        std::lock_guard<std::mutex> lock(state.ToastMutex);
        state.UpdateToastStarted.reset();
        return 0.0F;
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
    const float textW = TextWidth(BodyFont(state.Fonts, textSize), textSize, text.c_str());
    const float pillW = std::min(width - textSize * 2.0F, padX * 2.0F + dotR * 2.0F + dotGap + textW);
    const float pillH = textSize + padY * 2.0F;
    const auto hud = ComputeCornerHudPillMetrics(height);
    float stack = overlayTopLeft ? 0.0F : bottomHudLift;
    if (state.FpsCounterPosition == 1) stack += hud.PillHeight + hud.Gap;
    if (state.GpuTime) stack += hud.PillHeight + hud.Gap;
    const float pMinY = overlayTopLeft
        ? std::round(hud.MarginY + stack)
        : std::round(height - hud.MarginY - stack - pillH);
    const ImVec2 pMin(hud.MarginX, pMinY);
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
    return pillH + hud.Gap;
}
#endif

void DrawStatusToast(State& state, float width, float height, float bottomHudLift,
                     bool overlayTopLeft, float extraStackOffset) {
    std::string text;
    std::chrono::steady_clock::time_point startedAt{};
    std::chrono::steady_clock::time_point expiresAt{};
    {
        std::lock_guard<std::mutex> lock(state.StatusToastMutex);
        if (state.StatusToastText.empty()) return;
        text = state.StatusToastText;
        startedAt = state.StatusToastStartedAt;
        expiresAt = state.StatusToastExpiresAt;
    }
    const auto now = std::chrono::steady_clock::now();
    const float remaining = std::chrono::duration<float>(expiresAt - now).count();
    if (remaining <= 0.0F) {
        std::lock_guard<std::mutex> lock(state.StatusToastMutex);
        if (state.StatusToastExpiresAt <= now) {
            state.StatusToastText.clear();
        }
        return;
    }
    const float elapsed = std::chrono::duration<float>(now - startedAt).count();
    float alpha = 1.0F;
    if (elapsed >= 0.0F && elapsed < 0.15F) {
        alpha = std::clamp(elapsed / 0.15F, 0.0F, 1.0F);
    }
    if (remaining < 0.40F) {
        alpha = std::min(alpha, std::clamp(remaining / 0.40F, 0.0F, 1.0F));
    }
    const auto aByte = [alpha](int base) {
        return static_cast<int>(std::lround(static_cast<float>(base) * alpha));
    };
    const auto hud = ComputeCornerHudPillMetrics(height);
    const float textSize = std::max(16.0F, std::round(height * 0.025F));
    const float padX = textSize * 0.80F;
    const float padY = textSize * 0.42F;
    const float dotR = textSize * 0.22F;
    const float dotGap = textSize * 0.46F;
    const float rawTextW = TextWidth(BodyFont(state.Fonts, textSize), textSize, text.c_str());
    const float pillW = std::min(width - hud.MarginX * 2.0F, padX * 2.0F + dotR * 2.0F + dotGap + rawTextW);
    const float pillH = std::max(hud.PillHeight, textSize + padY * 2.0F);
    float stack = (overlayTopLeft ? 0.0F : bottomHudLift) + extraStackOffset;
    if (state.FpsCounterPosition == 1) stack += hud.PillHeight + hud.Gap;
    if (!state.TheMenu.Open() && state.GpuTime) stack += hud.PillHeight + hud.Gap;
    const float pMinY = overlayTopLeft
        ? std::round(hud.MarginY + stack)
        : std::round(height - hud.MarginY - stack - pillH);
    const ImVec2 pMin(hud.MarginX, pMinY);
    const ImVec2 pMax(pMin.x + pillW, pMin.y + pillH);
    const float radius = pillH * 0.5F;
    ImDrawList* list = ImGui::GetForegroundDrawList();
    list->AddRectFilled(ImVec2(pMin.x + 2.0F, pMin.y + 3.0F), ImVec2(pMax.x + 2.0F, pMax.y + 3.0F),
                        IM_COL32(0, 0, 0, aByte(95)), radius);
    list->AddRectFilled(pMin, pMax, IM_COL32(20, 26, 38, aByte(228)), radius);
    list->AddRect(pMin, pMax, IM_COL32(255, 255, 255, aByte(185)), radius, 0, std::max(1.5F, height * 0.002F));
    const ImVec2 dotC(pMin.x + padX + dotR, (pMin.y + pMax.y) * 0.5F);
    const ImU32 accentDot = StarboardCtr::GetTitleHooks().MenuTheme.SelectRim;
    list->AddCircleFilled(dotC, dotR, ScaleAlpha(accentDot, alpha), 16);
    const float maxTextW = std::max(40.0F, pillW - (padX * 2.0F + dotR * 2.0F + dotGap));
    const float drawSz = rawTextW > maxTextW ? std::max(11.0F, textSize * (maxTextW / rawTextW)) : textSize;
    DrawBodyText(list, state.Fonts, drawSz,
                 ImVec2(dotC.x + dotR + dotGap, std::round(pMin.y + (pillH - drawSz) * 0.5F)),
                 IM_COL32(248, 250, 255, aByte(255)), text.c_str());
}

} // namespace

void SetGameLanguageContext(std::vector<GameLanguage> available,
                            std::string activeBootCode,
                            std::string activeBootLabel) {
    State& state = Get();
    state.AvailableLanguages = std::move(available);
    state.ActiveBootLanguageCode = activeBootCode.empty() ? "en" : std::move(activeBootCode);
    state.ActiveBootLanguageLabel = activeBootLabel.empty() ? "English" : std::move(activeBootLabel);
}

void SetGatewayCheatContext(std::optional<uint64_t> titleId, uint32_t codeStart, uint32_t codeEnd) {
    State& state = Get();
    state.GatewayTitleId = titleId;
    state.GatewayCodeStart = codeStart;
    state.GatewayCodeEnd = codeEnd;
    state.GatewayCheats.ConfigureCodeRange(codeStart, codeEnd);
}

CtrGatewayCheats& GatewayCheats() { return Get().GatewayCheats; }

void Init(const std::filesystem::path& romfsImage, uint64_t romfsOffset, uint64_t romfsSize) {
    State& state = Get();
    if (state.Initialised) return;
    state.Initialised = true;
#if defined(__SWITCH__)
    state.DockedMode = (appletGetOperationMode() == AppletOperationMode_Console);
#else
    state.DockedMode = true;
#endif
    {
        const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
        std::filesystem::path cheatsDir;
        std::filesystem::path rootFallback;
#if defined(__SWITCH__)
        cheatsDir = titleId.SwitchPath("cheats");
        rootFallback = titleId.SwitchPath("cheats.txt");
#else
        if (const char* envDir = std::getenv("STARBOARD_CHEATS_DIR"); envDir != nullptr && envDir[0] != '\0') {
            cheatsDir = envDir;
        } else if (const char* cfgDir = std::getenv("SM3DL_SETTINGS_MENU_CONFIG_DIR");
                   cfgDir != nullptr && cfgDir[0] != '\0') {
            const std::filesystem::path parent = std::filesystem::path(cfgDir).parent_path();
            cheatsDir = parent / "cheats";
            rootFallback = parent / "cheats.txt";
        }
#endif
        if (state.GatewayCheats.LoadFromDiscovery(cheatsDir, rootFallback, state.GatewayTitleId,
                                                  state.GatewayCodeStart, state.GatewayCodeEnd)) {
            if (const auto saved = ReadMultilineSetting("gateway_cheats", "SM3DL_GATEWAY_CHEATS");
                saved.has_value() && !saved->empty()) {
                std::unordered_set<std::string> enabled;
                size_t p = 0U;
                while (p < saved->size()) {
                    size_t e = saved->find('\n', p);
                    if (e == std::string::npos) e = saved->size();
                    std::string line = saved->substr(p, e - p);
                    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
                    if (!line.empty()) enabled.insert(std::move(line));
                    p = e < saved->size() ? e + 1U : saved->size();
                }
                state.GatewayCheats.ApplyEnabledSet(enabled);
            }
            std::fprintf(stderr, "STARBOARD_CHEATS loaded=%zu file=%s\n",
                         state.GatewayCheats.Entries().size(),
                         state.GatewayCheats.Discovery().SelectedFile.string().c_str());
        } else if (state.GatewayCheats.Discovery().MismatchedTitleIdFiles > 0U) {
            std::fprintf(stderr, "STARBOARD_CHEATS mismatched=%zu expected=%s.txt\n",
                         state.GatewayCheats.Discovery().MismatchedTitleIdFiles,
                         state.GatewayCheats.Discovery().ExpectedTitleIdHex.c_str());
        }
    }
    state.TheMenu = Menu(MakeRows());
    if (const Row* row = state.TheMenu.Find("fps_counter")) {
        state.FpsCounterPosition = std::clamp(row->Current, 0, 2);
    }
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
    DispatchTitleHookInitialSettings(state.TheMenu, StarboardCtr::GetTitleHooks());
    if (const Row* row = state.TheMenu.Find("rumble")) {
        StarboardCtr::HdRumble::SetStrength(static_cast<StarboardCtr::RumbleStrength>(
            std::clamp(row->Current, 0, 3)));
    }
    if (const Row* row = state.TheMenu.Find("hud_overlay")) state.HudOverlay = row->Current == 1;
    if (const Row* row = state.TheMenu.Find("hide_hud")) state.HideHud = row->Current == 1;
    if (const Row* row = state.TheMenu.Find("distance_fog")) {
        state.DistanceFog = row->Current == 1;
        Sm3dlNativeGame::SetPicaDistanceFogEnabled(state.DistanceFog);
    }
    if (const Row* row = state.TheMenu.Find("hd_textures")) {
        const uint8_t shift = (row->Current == 1) ? 1U : 0U;
        state.HdTextureScaleShift = shift;
        Fast::Deko3d::SetTexturePackDownscaleShift(shift);
        Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetDownscaleShift(shift);
    }
    if (const Row* row = state.TheMenu.Find("savestate_shortcuts")) {
        state.SavestateShortcuts = row->Current == 1;
    }
    if (const Row* row = state.TheMenu.Find("menu_combo")) {
        state.TheMenu.SetShortcutCombo(
            static_cast<ShortcutCombo>(std::clamp(row->Current, 0, 3)));
    }
    RefreshSavestateSlotCache(state);
    if (const Row* row = state.TheMenu.Find("bottom_screen_style")) state.BottomScreenStyle = row->Current;
    if (const Row* row = state.TheMenu.Find("audio_volume")) {
        SetHostAudioVolumePercent(row->Current * 10);
    }
    if (const Row* row = state.TheMenu.Find("audio_music_volume")) {
        SetDspMusicVolumePercent(row->Current * 10);
    }
    if (const Row* row = state.TheMenu.Find("audio_sfx_volume")) {
        SetDspSfxVolumePercent(row->Current * 10);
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
        const Row* channelRow = state.TheMenu.Find("update_channel");
        const bool prereleaseChannel =
            state.DevModeUnlocked && channelRow != nullptr && channelRow->Current == 1;
        const std::string manifestUrl = ResolveUpdaterManifestUrl(prereleaseChannel);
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
        if (state.DevModeUnlocked) {
            state.Updater->SetAllowDowngrade(true);
        }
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
        else if (action == "x") buttons.X = true;
        else if (action == "y") buttons.Y = true;
        ++state.ScriptIndex;
    }
    if (state.PendingSavestateFrames > 0) {
        --state.PendingSavestateFrames;
        if (state.PendingSavestateFrames == 0 && state.PendingSavestateRequest.has_value()) {
            if (state.Savestates != nullptr) {
                state.Savestates->Request(*state.PendingSavestateRequest);
            }
            state.PendingSavestateRequest.reset();
        }
    }
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - state.LastSample).count();
    state.LastSample = now;
    const bool wasOpen = state.TheMenu.Open();
    if (state.MiiEditorPendingFrames > 0) {
        --state.MiiEditorPendingFrames;
        if (state.MiiEditorPendingFrames == 0) {
            state.MiiEditorRequested = true;
        }
        return state.TheMenu.HoldsInput();
    }
    if (!wasOpen && state.CloseWaitButtonRelease) {
        if (!buttons.A && !buttons.B && !buttons.X && !buttons.Y && !state.TheMenu.IsComboHeld(buttons)) {
            state.CloseWaitButtonRelease = false;
        } else {
            return true;
        }
    }
    if (wasOpen && state.ConfirmModal.Open()) {
        const auto action = state.ConfirmModal.Update(buttons);
        if (action == ConfirmModalState::Action::Cancelled) {
            state.ConfirmModal.Close();
            state.ConfirmWaitRelease = true;
        } else if (action == ConfirmModalState::Action::Confirmed) {
            const ConfirmKind kind = state.ConfirmModal.Kind;
            const size_t targetRow = state.ConfirmModal.TargetRowIndex;
            const int targetSlot = state.ConfirmModal.TargetSlotIndex;
            state.ConfirmModal.Close();
            state.ConfirmWaitRelease = true;
            if (kind == ConfirmKind::ResetRow) {
                if (const auto ch = state.TheMenu.ResetRow(targetRow, true); ch.has_value()) {
                    try {
                        Apply(state, *ch);
                    } catch (const std::exception& error) {
                        std::fprintf(stderr, "SM3DL_SETTINGS_MENU reset row failed: %s\n", error.what());
                    }
                    StarboardCtr::HdRumble::TriggerPreset(
                        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.85F, 0.85F, true);
                    SetStatusToast(state, "Reset to default", 2.4F);
                    state.LogLines.push_back("reset_row=" + state.TheMenu.Rows()[targetRow].Key);
                }
            } else if (kind == ConfirmKind::ResetAll) {
                const auto changes = state.TheMenu.ResetAllVisible();
                for (const auto& ch : changes) {
                    try {
                        Apply(state, ch);
                    } catch (const std::exception& error) {
                        std::fprintf(stderr, "SM3DL_SETTINGS_MENU reset all failed: %s\n", error.what());
                    }
                }
                // Reset both docked and handheld HUD scales so neither mode retains an override.
                state.HudScaleDockedIdx = static_cast<int>(kCtrHudDefaultScaleIndex);
                state.HudScaleHandheldIdx = static_cast<int>(kCtrHudDefaultScaleIndex);
                if (!state.ConfigDirectory.empty()) {
                    WriteSettingFile(state.ConfigDirectory + "hud_scale_docked", std::nullopt);
                    WriteSettingFile(state.ConfigDirectory + "hud_scale_handheld", std::nullopt);
                    WriteSettingFile(state.ConfigDirectory + "hud_scale", std::nullopt);
                }
                BumpLiveDisplayRevision(state);
                StarboardCtr::HdRumble::TriggerPreset(
                    StarboardCtr::HdRumblePreset::SettingsConfirm, 0.85F, 0.85F, true);
                SetStatusToast(state, "Settings reset to defaults", 2.8F);
                state.LogLines.push_back("reset_all=1");
            } else if (kind == ConfirmKind::OverwriteSavestate) {
                QueueInteractiveSavestate(state, SavestateRequestKind::Save, targetSlot);
            } else if (kind == ConfirmKind::DeleteSavestate) {
                if (state.Savestates != nullptr && targetSlot >= 0 && targetSlot < kSavestateSlotCount) {
                    const auto path = SavestateSlotPath(*state.Savestates, targetSlot);
                    std::error_code ec;
                    const bool removed = std::filesystem::remove(path, ec);
                    RefreshSavestateSlotCache(state);
                    StarboardCtr::HdRumble::TriggerPreset(
                        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.85F, 0.85F, true);
                    SetStatusToast(state,
                                   (removed && !ec)
                                       ? (std::string("Deleted ") + kSavestateSlotLabels[static_cast<size_t>(targetSlot)])
                                       : std::string("Could not delete slot"),
                                   2.6F);
                    state.LogLines.push_back("savestate_delete=slot_" + std::to_string(targetSlot));
                }
            }
        }
        state.PrevMenuX = buttons.X;
        state.PrevMenuY = buttons.Y;
        return true;
    }
    if (state.ConfirmWaitRelease) {
        if (!buttons.A && !buttons.B && !buttons.X && !buttons.Y && !buttons.Key &&
            !buttons.Left && !buttons.Right && !buttons.Up && !buttons.Down) {
            state.ConfirmWaitRelease = false;
        } else {
            buttons.A = false;
            buttons.B = false;
            buttons.X = false;
            buttons.Y = false;
            buttons.Key = false;
            buttons.Left = false;
            buttons.Right = false;
            buttons.Up = false;
            buttons.Down = false;
        }
    }
    if (wasOpen && state.ButtonMapOpen) {
        if (state.ControlConfig == nullptr) {
            state.ButtonMapOpen = false;
            state.ButtonMapCapturing = false;
            state.ButtonMapWaitRelease = false;
            state.ConfirmModal.Close();
            state.ConfirmWaitRelease = false;
        } else if (state.ButtonMapCapturing) {
            PollBindingCaptureState(state, false);
            state.ButtonMapPrevA = buttons.A;
            state.ButtonMapPrevB = buttons.B;
            return true;
        } else if (state.ButtonMapWaitRelease) {
            if (!buttons.A && !buttons.B && !buttons.Up && !buttons.Down &&
                !buttons.Left && !buttons.Right) {
                state.ButtonMapWaitRelease = false;
            }
            state.ButtonMapPrevA = buttons.A;
            state.ButtonMapPrevB = buttons.B;
            state.ButtonMapMoveDir = 0;
            state.ButtonMapMoveSeconds = 0.0;
            state.ButtonMapMoveRepeats = 0;
            return true;
        } else {
            const int dir = buttons.Up == buttons.Down ? 0 : (buttons.Up ? -1 : 1);
            bool moveStep = false;
            if (dir == 0 || dir != state.ButtonMapMoveDir) {
                state.ButtonMapMoveSeconds = 0.0;
                state.ButtonMapMoveRepeats = 0;
                moveStep = (dir != 0);
            } else {
                state.ButtonMapMoveSeconds += std::min(seconds, 0.25);
                const double due = Menu::kRepeatDelay + Menu::kRepeatPeriod * state.ButtonMapMoveRepeats;
                if (state.ButtonMapMoveSeconds >= due - 1.0e-6) {
                    ++state.ButtonMapMoveRepeats;
                    moveStep = true;
                }
            }
            state.ButtonMapMoveDir = dir;
            const bool aEdge = buttons.A && !state.ButtonMapPrevA;
            const bool bEdge = buttons.B && !state.ButtonMapPrevB;
            if (moveStep) {
                state.ButtonMapSelected =
                    (state.ButtonMapSelected + (dir > 0 ? 1 : (kButtonMapRowCount - 1))) % kButtonMapRowCount;
            } else if (aEdge) {
                if (state.ButtonMapSelected >= 0 &&
                    state.ButtonMapSelected < static_cast<int>(kButtonMapEntries.size())) {
                    state.ButtonMapCaptureAction =
                        kButtonMapEntries[static_cast<size_t>(state.ButtonMapSelected)].Action;
                    state.ButtonMapCapturing = true;
                    state.ButtonMapCaptureStartedAt = now;
                    state.ControlConfig->BeginBindingCapture(ThreeDsRecomp::Input::BindingDevice::Gamepad);
                } else {
                    auto cfg = state.ControlConfig->Snapshot().Config;
                    const auto preset = NativeControlPreset(NativeControlProfile::Controller);
                    for (size_t i = 0U; i < cfg.Bindings.size(); ++i) {
                        cfg.Bindings[i].Gamepad = preset.Bindings[i].Gamepad;
                    }
                    (void)ApplyControlConfig(state, cfg, "button_mapping_reset");
                    StarboardCtr::HdRumble::TriggerPreset(
                        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.85F, 0.85F, true);
                    SetStatusToast(state, "Controls reset", 2.6F);
                    state.LogLines.push_back("button_mapping=reset");
                    state.ButtonMapWaitRelease = true;
                }
            } else if (bEdge || buttons.Key) {
                state.ButtonMapOpen = false;
                state.ButtonMapWaitRelease = true;
            }
            state.ButtonMapPrevA = buttons.A;
            state.ButtonMapPrevB = buttons.B;
            return true;
        }
    }
    if (state.ButtonMapWaitRelease) {
        if (!buttons.A && !buttons.B && !buttons.Key) {
            state.ButtonMapWaitRelease = false;
        } else {
            buttons.A = false;
            buttons.B = false;
            buttons.Key = false;
        }
    }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    ApplyPendingReleaseList(state);
    if (wasOpen && state.VersionDropdownOpen) {
        const Row* verRow = state.TheMenu.Find("update_version");
        const int count = verRow != nullptr ? static_cast<int>(verRow->Values.size()) : 0;
        if (count <= 0) {
            state.VersionDropdownOpen = false;
        } else if (state.VersionDropdownWaitRelease) {
            if (!buttons.A && !buttons.B && !buttons.Up && !buttons.Down) {
                state.VersionDropdownWaitRelease = false;
            }
        } else {
            const bool upEdge = buttons.Up && !state.VersionDropdownPrevUp;
            const bool downEdge = buttons.Down && !state.VersionDropdownPrevDown;
            const bool aEdge = buttons.A && !state.VersionDropdownPrevA;
            const bool bEdge = buttons.B && !state.VersionDropdownPrevB;
            if (upEdge) {
                state.VersionDropdownCursor =
                    (state.VersionDropdownCursor > 0) ? (state.VersionDropdownCursor - 1) : (count - 1);
            } else if (downEdge) {
                state.VersionDropdownCursor =
                    (state.VersionDropdownCursor + 1 < count) ? (state.VersionDropdownCursor + 1) : 0;
            } else if (aEdge) {
                const int chosen = std::clamp(state.VersionDropdownCursor, 0, count - 1);
                ApplySelectedTargetVersion(state, chosen);
                state.VersionDropdownOpen = false;
                state.VersionDropdownWaitRelease = true;
            } else if (bEdge || buttons.Key) {
                state.VersionDropdownOpen = false;
                state.VersionDropdownWaitRelease = true;
            }
        }
        state.VersionDropdownPrevUp = buttons.Up;
        state.VersionDropdownPrevDown = buttons.Down;
        state.VersionDropdownPrevA = buttons.A;
        state.VersionDropdownPrevB = buttons.B;
        return true;
    }
    if (state.VersionDropdownWaitRelease) {
        if (!buttons.A && !buttons.B && !buttons.Key) {
            state.VersionDropdownWaitRelease = false;
        } else {
            buttons.A = false;
            buttons.B = false;
            buttons.Key = false;
        }
    }
    // Opening the Target version dropdown with A (and preventing accidental Left/Right cycling).
    if (wasOpen && !state.TheMenu.SidebarFocused()) {
        const size_t sel = state.TheMenu.Selected();
        const auto& rows = state.TheMenu.Rows();
        if (sel < rows.size() && rows[sel].Key == "update_version") {
            const bool aEdge = buttons.A && !state.VersionDropdownPrevA;
            state.VersionDropdownPrevA = buttons.A;
            if (aEdge) {
                state.VersionDropdownOpen = true;
                state.VersionDropdownCursor = rows[sel].Current;
                state.VersionDropdownScroll = 0;
                state.VersionDropdownWaitRelease = true;
                state.VersionDropdownPrevUp = buttons.Up;
                state.VersionDropdownPrevDown = buttons.Down;
                state.VersionDropdownPrevB = buttons.B;
                bool shouldFetch = false;
                {
                    std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
                    shouldFetch = (!state.ReleaseListLoaded || state.ReleaseListEntries.empty()) &&
                                  !state.ReleaseListLoading;
                }
                if (shouldFetch) {
                    StartReleaseListFetch(state);
                }
                return true;
            }
            buttons.Left = false;
            buttons.Right = false;
            buttons.A = false;
        } else {
            state.VersionDropdownPrevA = buttons.A;
        }
    } else {
        state.VersionDropdownPrevA = buttons.A;
    }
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
    if (wasOpen && !state.TheMenu.SidebarFocused()) {
        const bool xEdge = buttons.X && !state.PrevMenuX;
        const bool yEdge = buttons.Y && !state.PrevMenuY;
        state.PrevMenuX = buttons.X;
        state.PrevMenuY = buttons.Y;
        if (xEdge || yEdge) {
            const size_t sel = state.TheMenu.Selected();
            const auto& rows = state.TheMenu.Rows();
            if (sel < rows.size()) {
                if (const int slotIdx = SavestateSlotIndexFromKey(rows[sel].Key); slotIdx >= 0) {
                    const auto& info = state.SavestateSlotInfos[static_cast<size_t>(slotIdx)];
                    if (info.Occupied) {
                        const char* slotName = kSavestateSlotLabels[static_cast<size_t>(slotIdx)];
                        if (xEdge) {
                            state.ConfirmModal.Show(
                                ConfirmKind::OverwriteSavestate, "Overwrite save state",
                                std::string("Overwrite ") + slotName + "?", "Overwrite", true, sel, slotIdx);
                            return true;
                        }
                        if (yEdge) {
                            state.ConfirmModal.Show(
                                ConfirmKind::DeleteSavestate, "Delete save state",
                                std::string("Delete ") + slotName + "?", "Delete", true, sel, slotIdx);
                            return true;
                        }
                    }
                } else {
                    if (yEdge && rows[sel].CanReset()) {
                        state.ConfirmModal.Show(
                            ConfirmKind::ResetRow, "Reset setting",
                            "Reset '" + rows[sel].Label + "' to default?", "Reset", false, sel);
                        return true;
                    }
                    if (xEdge) {
                        bool anyResettable = false;
                        for (const auto& r : rows) {
                            if (!r.Hidden && r.CanReset()) {
                                anyResettable = true;
                                break;
                            }
                        }
                        if (anyResettable) {
                            state.ConfirmModal.Show(
                                ConfirmKind::ResetAll, "Reset all settings",
                                "Reset all settings to defaults?", "Reset all", true);
                            return true;
                        }
                    }
                }
            }
        }
    } else {
        state.PrevMenuX = buttons.X;
        state.PrevMenuY = buttons.Y;
    }
    if (const auto change = state.TheMenu.Update(buttons, std::min(seconds, 0.25)); change.has_value()) {
        // The menu must never end the game: a failure is logged and ignored.
        try {
            Apply(state, *change);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "SM3DL_SETTINGS_MENU change failed: %s\n", error.what());
        }
    }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    if (!state.TheMenu.Open() || state.TheMenu.SidebarFocused() ||
        state.TheMenu.Selected() >= state.TheMenu.Rows().size() ||
        state.TheMenu.Rows()[state.TheMenu.Selected()].Key != "update_channel") {
        state.DevUnlockTaps = 0;
        state.DevJustUnlocked = false;
    }
#endif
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
        if (state.TheMenu.Open()) {
            SyncControlRowsFromRuntime(state);
            RefreshSavestateSlotCache(state);
        } else {
            if (state.ButtonMapCapturing && state.ControlConfig != nullptr) {
                state.ControlConfig->CancelBindingCapture();
            }
            state.ButtonMapOpen = false;
            state.ButtonMapCapturing = false;
            state.ButtonMapWaitRelease = false;
            state.ConfirmModal.Close();
            state.ConfirmWaitRelease = false;
        }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
        if (state.TheMenu.Open()) {
            {
                std::lock_guard<std::mutex> lock(state.ToastMutex);
                state.UpdateToastStarted.reset();
            }
            if (state.DevModeUnlocked) {
                bool shouldFetch = false;
                {
                    std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
                    shouldFetch = !state.ReleaseListLoaded && !state.ReleaseListLoading;
                }
                if (shouldFetch) {
                    StartReleaseListFetch(state);
                }
            }
        }
#endif
    }
    // Optional controller quick-save / quick-load shortcuts (L3 + L / L3 + R).
    // OFF by default (config/savestate_shortcuts == 0 or absent) so normal
    // gameplay inputs never accidentally trigger savestates.
    const bool quickSaveHeld = buttons.L3 && buttons.L && !buttons.R3 && !buttons.R;
    const bool quickLoadHeld = buttons.L3 && buttons.R && !buttons.R3 && !buttons.L;
    if (!wasOpen && !state.TheMenu.Open() && !state.TheMenu.HoldsInput() &&
        !state.CloseWaitButtonRelease && state.SavestateShortcuts &&
        state.Savestates != nullptr && state.PendingSavestateFrames == 0) {
        if (quickSaveHeld && !state.PrevQuickSaveCombo) {
            QueueInteractiveSavestate(state, SavestateRequestKind::Save, 0, /*fromMenu=*/false);
        } else if (quickLoadHeld && !state.PrevQuickLoadCombo) {
            const auto quickPath = SavestateSlotPath(*state.Savestates, 0);
            std::error_code ec;
            if (std::filesystem::is_regular_file(quickPath, ec) && !ec) {
                QueueInteractiveSavestate(state, SavestateRequestKind::Load, 0, /*fromMenu=*/false);
            } else {
                SetStatusToast(state, "Quick slot is empty", 2.4F);
            }
        }
    }
    state.PrevQuickSaveCombo = quickSaveHeld;
    state.PrevQuickLoadCombo = quickLoadHeld;
    // Also true just after closing while the closing button is still down
    // (Menu::HoldsInput): the game must not get that press.
    return state.TheMenu.HoldsInput() || state.CloseWaitButtonRelease;
}

bool IsOpen() {
    const State& state = Get();
    return state.Initialised && state.TheMenu.Open();
}

bool HoldsInput() {
    const State& state = Get();
    return state.Initialised && (state.TheMenu.HoldsInput() || state.CloseWaitButtonRelease);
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
        const auto hud = ComputeCornerHudPillMetrics(h);
        char text[32];
        std::snprintf(text, sizeof(text), "GPU %.1f ms", state.GpuMs);
        ImFont* font = ImGui::GetFont();
        const ImVec2 textSz = font != nullptr
                                  ? font->CalcTextSizeA(hud.FontSize, FLT_MAX, 0.0F, text)
                                  : ImVec2(hud.FontSize * 6.0F, hud.FontSize);
        const float stackY = (overlayTopLeft ? 0.0F : bottomHudLift) +
                             (state.FpsCounterPosition == 1 ? (hud.PillHeight + hud.Gap) : 0.0F);
        const float pMinY = overlayTopLeft
            ? std::round(hud.MarginY + stackY)
            : std::round(h - hud.MarginY - stackY - hud.PillHeight);
        const ImVec2 pMin(hud.MarginX, pMinY);
        const ImVec2 pMax(pMin.x + textSz.x + hud.PadX * 2.0F, pMin.y + hud.PillHeight);
        const float radius = hud.PillHeight * 0.35F;
        ImDrawList* list = ImGui::GetForegroundDrawList();
        list->AddRectFilled(pMin, pMax, IM_COL32(16, 22, 34, 196), radius);
        list->AddRect(pMin, pMax, IM_COL32(255, 255, 255, 58), radius, 0, 1.0F);
        const ImVec2 textPos(std::round(pMin.x + hud.PadX), std::round(pMin.y + hud.PadY));
        list->AddText(font, hud.FontSize, ImVec2(textPos.x + 1.0F, textPos.y + 1.0F),
                      IM_COL32(0, 0, 0, 200), text);
        list->AddText(font, hud.FontSize, textPos, IM_COL32(120, 255, 160, 255), text);
    }
    float extraToastStack = 0.0F;
    if (state.TheMenu.Open()) {
        DrawMenu(state, w, h);
    } else {
        state.MenuAnim.Active = false;
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
        extraToastStack = DrawUpdateToast(state, w, h, bottomHudLift, overlayTopLeft);
#endif
    }
    DrawStatusToast(state, w, h, bottomHudLift, overlayTopLeft, extraToastStack);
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

void DrawTouchFocusHighlight(uint32_t width,
                             uint32_t height,
                             float presentedWidth,
                             CtrLowerScreenRect presentedRect,
                             float strength,
                             float pulseSeconds) {
    if (IsOpen() || width == 0U || height == 0U || !presentedRect.Valid()) return;
    strength = std::clamp(strength, 0.0F, 1.0F);
    if (strength <= 0.001F) return;

    // Share DrawButtonHints' exact letterbox projection (presentedWidth x 240 into width x height).
    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    const float aspect = std::max(presentedWidth, 1.0F) / 240.0F;
    const float pictureW = std::min(w, h * aspect);
    const float pictureH = pictureW / aspect;
    const float left = (w - pictureW) * 0.5F;
    const float top = (h - pictureH) * 0.5F;
    const float scale = pictureH / 240.0F;

    const float x0 = left + presentedRect.Left * scale;
    const float y0 = top + presentedRect.Top * scale;
    const float x1 = left + presentedRect.Right * scale;
    const float y1 = top + presentedRect.Bottom * scale;
    if (x1 <= x0 || y1 <= y0) return;

    const float wave = 0.5F + 0.5F * std::sin(pulseSeconds * 4.2F);
    const float expand = std::clamp(scale * (0.30F + 0.14F * wave), 1.0F, 2.2F);
    const float alphaPulse = (0.80F + 0.20F * wave) * strength;
    const float rectMinDim = std::min(x1 - x0, y1 - y0);
    const float rounding = std::clamp(rectMinDim * 0.12F, 3.0F, std::max(4.5F, scale * 2.5F));

    const ImVec2 rMin(std::round(x0 - expand), std::round(y0 - expand));
    const ImVec2 rMax(std::round(x1 + expand), std::round(y1 + expand));
    const auto rgba = [](int r, int g, int b, float a) {
        return IM_COL32(r, g, b, std::clamp(static_cast<int>(std::lround(a)), 0, 255));
    };

    ImDrawList* list = ImGui::GetForegroundDrawList();
    const float glowOut = std::clamp(scale * 0.30F, 1.0F, 1.5F);
    list->AddRect(ImVec2(rMin.x - glowOut, rMin.y - glowOut),
                  ImVec2(rMax.x + glowOut, rMax.y + glowOut),
                  rgba(255, 214, 92, 62.0F * alphaPulse), rounding + glowOut, 0,
                  std::clamp(scale * 0.70F, 2.0F, 3.2F));
    list->AddRect(ImVec2(rMin.x - 1.0F, rMin.y - 1.0F),
                  ImVec2(rMax.x + 1.0F, rMax.y + 1.0F),
                  rgba(24, 18, 8, 145.0F * strength), rounding + 1.0F, 0, 1.25F);
    const float rimThickness = std::clamp(h * 0.0020F, 2.0F, 3.0F);
    list->AddRect(rMin, rMax, rgba(255, 240, 178, 248.0F * alphaPulse), rounding, 0, rimThickness);
    list->AddRect(ImVec2(rMin.x + 1.0F, rMin.y + 1.0F),
                  ImVec2(rMax.x - 1.0F, rMax.y - 1.0F),
                  rgba(255, 255, 255, 195.0F * alphaPulse), std::max(2.0F, rounding - 1.0F), 0, 1.0F);
}

void DrawMenuShortcutHint(uint32_t width, uint32_t height, float strength, bool topLeft) {
    const State& state = Get();
    if (!state.Initialised || width == 0U || height == 0U || state.TheMenu.Open()) return;
    strength = std::clamp(strength, 0.0F, 1.0F);
    if (strength <= 0.01F) return;

    const auto faded = [strength](int r, int g, int b, int a) {
        return IM_COL32(r, g, b,
                        std::clamp(static_cast<int>(std::lround(static_cast<float>(a) * strength)), 0, 255));
    };

    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    const float iconH = std::round(std::clamp(h * 0.031F, 21.0F, 34.0F));
    const float labelSz = std::round(iconH * 0.78F);
    const float badgeSz = std::round(iconH * 0.58F);
    const float plusSz = std::round(iconH * 0.34F);
    const float plusGap = std::round(iconH * 0.22F);
    const float sectionGap = std::round(iconH * 0.38F);
    const float padX = std::round(iconH * 0.54F);
    const float padY = std::round(iconH * 0.26F);
    const float pillH = iconH + padY * 2.0F;

    ImFont* gameFont = state.Fonts.Text != nullptr ? state.Fonts.Text : BodyFont(state.Fonts, labelSz);
    if (gameFont == nullptr) gameFont = ImGui::GetFont();
    ImFont* badgeFont = state.Fonts.Text != nullptr ? state.Fonts.Text : BodyFont(state.Fonts, badgeSz);
    if (badgeFont == nullptr) badgeFont = ImGui::GetFont();
    if (gameFont == nullptr || badgeFont == nullptr) return;

    enum class BadgeKind : uint8_t { L3, R3, L, R, ZL, ZR, Plus, Minus };
    std::array<BadgeKind, 3> badges{};
    size_t badgeCount = 0U;
    switch (state.TheMenu.ActiveShortcutCombo()) {
    case ShortcutCombo::L3R3:
        badges[0] = BadgeKind::L3;
        badges[1] = BadgeKind::R3;
        badgeCount = 2U;
        break;
    case ShortcutCombo::LRPlus:
        badges[0] = BadgeKind::L;
        badges[1] = BadgeKind::R;
        badges[2] = BadgeKind::Plus;
        badgeCount = 3U;
        break;
    case ShortcutCombo::LRMinus:
        badges[0] = BadgeKind::L;
        badges[1] = BadgeKind::R;
        badges[2] = BadgeKind::Minus;
        badgeCount = 3U;
        break;
    case ShortcutCombo::ZlZrMinus:
        badges[0] = BadgeKind::ZL;
        badges[1] = BadgeKind::ZR;
        badges[2] = BadgeKind::Minus;
        badgeCount = 3U;
        break;
    }

    const auto badgeText = [](BadgeKind kind) noexcept -> const char* {
        switch (kind) {
        case BadgeKind::L3: return "L3";
        case BadgeKind::R3: return "R3";
        case BadgeKind::L:  return "L";
        case BadgeKind::R:  return "R";
        case BadgeKind::ZL: return "ZL";
        case BadgeKind::ZR: return "ZR";
        case BadgeKind::Plus:
        case BadgeKind::Minus:
            return nullptr;
        }
        return nullptr;
    };
    const auto badgeWidth = [&](BadgeKind kind) -> float {
        if (kind == BadgeKind::Plus || kind == BadgeKind::Minus) {
            return iconH;
        }
        const char* txt = badgeText(kind);
        const float tw = txt != nullptr ? badgeFont->CalcTextSizeA(badgeSz, FLT_MAX, 0.0F, txt).x : 0.0F;
        const float minW = (kind == BadgeKind::ZL || kind == BadgeKind::ZR)
                               ? (iconH * 1.42F)
                               : (iconH * 1.24F);
        return std::round(std::max(minW, tw + iconH * 0.48F));
    };

    const char* prefixText = "Hold";
    const char* suffixText = "Settings";
    const ImVec2 prefixExt = gameFont->CalcTextSizeA(labelSz, FLT_MAX, 0.0F, prefixText);
    const ImVec2 suffixExt = gameFont->CalcTextSizeA(labelSz, FLT_MAX, 0.0F, suffixText);
    float badgesW = 0.0F;
    for (size_t i = 0U; i < badgeCount; ++i) {
        badgesW += badgeWidth(badges[i]);
        if (i + 1U < badgeCount) {
            badgesW += plusGap * 2.0F + plusSz;
        }
    }
    const float totalW = std::round(padX * 2.0F + prefixExt.x + sectionGap + badgesW + sectionGap + suffixExt.x);

    const auto hud = ComputeCornerHudPillMetrics(h);
    const float marginX = std::round(h * 0.024F);
    const float baseMarginY = std::round(h * 0.024F);
    ImVec2 pMin;
    if (topLeft) {
        pMin = ImVec2(marginX, baseMarginY);
    } else {
        const float fpsLift = state.FpsCounterPosition == 2 ? (hud.PillHeight + hud.Gap) : 0.0F;
        const float marginY = baseMarginY + fpsLift;
        pMin = ImVec2(std::max(marginX, std::round(w - marginX - totalW)),
                      std::max(marginY, std::round(h - marginY - pillH)));
    }
    const ImVec2 pMax(std::round(pMin.x + totalW), std::round(pMin.y + pillH));
    const float pillRad = pillH * 0.5F;
    const float midY = (pMin.y + pMax.y) * 0.5F;

    ImDrawList* list = ImGui::GetForegroundDrawList();
    const float shadowShift = std::max(1.0F, std::round(h / 720.0F));
    list->AddRectFilled(ImVec2(pMin.x + shadowShift, pMin.y + shadowShift * 1.5F),
                        ImVec2(pMax.x + shadowShift, pMax.y + shadowShift * 1.5F),
                        faded(0, 0, 0, 82), pillRad);
    list->AddRectFilled(pMin, pMax, faded(20, 24, 34, 174), pillRad);
    list->AddRect(pMin, pMax, faded(255, 255, 255, 76), pillRad, 0, std::max(1.0F, h * 0.0014F));

    const auto drawLabel = [&](float x, const char* text, const ImVec2& ext, ImU32 inkCol) {
        const ImVec2 pos(std::round(x), std::round(midY - ext.y * 0.50F));
        list->AddText(gameFont, labelSz, ImVec2(pos.x + shadowShift, pos.y + shadowShift),
                      faded(0, 0, 0, 185), text);
        list->AddText(gameFont, labelSz, pos, inkCol, text);
    };

    float x = pMin.x + padX;
    drawLabel(x, prefixText, prefixExt, faded(230, 235, 246, 232));
    x += prefixExt.x + sectionGap;

    const ImU32 btnFill = faded(44, 44, 48, 232);
    const ImU32 btnEdge = faded(255, 255, 255, 242);
    const ImU32 btnInk = faded(255, 255, 255, 255);
    const ImU32 btnShadow = faded(0, 0, 0, 90);
    const ImU32 joinInk = faded(235, 240, 248, 200);
    const float btnLine = std::max(1.25F, iconH * 0.085F);
    const ImVec2 btnDrop(std::max(1.0F, iconH * 0.05F), std::max(1.0F, iconH * 0.07F));
    const float halfH = iconH * 0.5F;

    for (size_t i = 0U; i < badgeCount; ++i) {
        const BadgeKind kind = badges[i];
        const float bw = badgeWidth(kind);
        const float cx = x + bw * 0.5F;
        if (kind == BadgeKind::Plus || kind == BadgeKind::Minus) {
            const float r = halfH;
            list->AddCircleFilled(ImVec2(cx + btnDrop.x, midY + btnDrop.y), r, btnShadow, 24);
            list->AddCircleFilled(ImVec2(cx, midY), r, btnFill, 24);
            list->AddCircle(ImVec2(cx, midY), r, btnEdge, 24, btnLine);
            list->AddRectFilled(ImVec2(cx - r * 0.48F, midY - r * 0.12F),
                                ImVec2(cx + r * 0.48F, midY + r * 0.12F), btnInk, r * 0.08F);
            if (kind == BadgeKind::Plus) {
                list->AddRectFilled(ImVec2(cx - r * 0.12F, midY - r * 0.48F),
                                    ImVec2(cx + r * 0.12F, midY + r * 0.48F), btnInk, r * 0.08F);
            }
        } else {
            const ImVec2 bMin(std::round(x), std::round(midY - halfH));
            const ImVec2 bMax(std::round(x + bw), std::round(midY + halfH));
            const float rad = (kind == BadgeKind::ZL || kind == BadgeKind::ZR) ? (iconH * 0.42F) : halfH;
            list->AddRectFilled(ImVec2(bMin.x + btnDrop.x, bMin.y + btnDrop.y),
                                ImVec2(bMax.x + btnDrop.x, bMax.y + btnDrop.y), btnShadow, rad);
            list->AddRectFilled(bMin, bMax, btnFill, rad);
            list->AddRect(bMin, bMax, btnEdge, rad, 0, btnLine);
            if (kind == BadgeKind::L3 || kind == BadgeKind::R3) {
                const float inset = std::max(2.0F, btnLine * 1.4F);
                list->AddRect(ImVec2(bMin.x + inset, bMin.y + inset),
                              ImVec2(bMax.x - inset, bMax.y - inset),
                              faded(255, 255, 255, 64), std::max(1.0F, rad - inset), 0, 1.0F);
            }
            if (const char* txt = badgeText(kind); txt != nullptr) {
                const ImVec2 ext = badgeFont->CalcTextSizeA(badgeSz, FLT_MAX, 0.0F, txt);
                list->AddText(badgeFont, badgeSz,
                              ImVec2(std::round(cx - ext.x * 0.5F), std::round(midY - ext.y * 0.5F)),
                              btnInk, txt);
            }
        }
        x += bw;
        if (i + 1U < badgeCount) {
            x += plusGap;
            const float jx = x + plusSz * 0.5F;
            const float arm = plusSz * 0.46F;
            const float thick = std::max(1.2F, iconH * 0.075F);
            list->AddRectFilled(ImVec2(jx - arm, midY - thick * 0.5F),
                                ImVec2(jx + arm, midY + thick * 0.5F), joinInk, thick * 0.4F);
            list->AddRectFilled(ImVec2(jx - thick * 0.5F, midY - arm),
                                ImVec2(jx + thick * 0.5F, midY + arm), joinInk, thick * 0.4F);
            x += plusSz + plusGap;
        }
    }

    x += sectionGap;
    drawLabel(x, suffixText, suffixExt, faded(255, 255, 255, 255));
}

int FpsCounterPosition() { return Get().FpsCounterPosition; }
bool FpsCounterOn() { return Get().FpsCounterPosition != 0; }
bool GpuTimeOn() { return Get().GpuTime; }
bool MotionControlsOn() { return Get().MotionControls; }
float CameraZoomFactor() { return Get().CameraZoom; }
bool CameraPitchOn() { return Get().CameraPitch; }
bool InvertCameraX() { return Get().InvertCameraX; }
bool InvertCameraY() { return Get().InvertCameraY; }
float GyroSensitivityScale() { return Get().GyroSensitivity; }
bool InvertGyroX() { return Get().InvertGyroX; }
bool InvertGyroY() { return Get().InvertGyroY; }
int BottomScreenStyle() { return Get().BottomScreenStyle; }
bool HudOverlayOn() { return Get().HudOverlay; }
bool HideHudOn() { return Get().HideHud; }
bool DistanceFogOn() { return Get().DistanceFog; }
uint8_t HdTextureScaleShift() { return Get().HdTextureScaleShift; }
void SetControlConfigRuntime(std::shared_ptr<NativeControlConfigRuntime> runtime) {
    State& state = Get();
    if (state.ButtonMapCapturing && state.ControlConfig != nullptr && state.ControlConfig != runtime) {
        state.ControlConfig->CancelBindingCapture();
    }
    state.ControlConfig = std::move(runtime);
    if (state.ControlConfig == nullptr) {
        state.ButtonMapOpen = false;
        state.ButtonMapCapturing = false;
        state.ButtonMapWaitRelease = false;
    }
    if (state.Initialised) {
        const bool hidden = (state.ControlConfig == nullptr);
        (void)state.TheMenu.SetRowHidden("left_stick_deadzone", hidden);
        (void)state.TheMenu.SetRowHidden("right_stick_deadzone", hidden);
        (void)state.TheMenu.SetRowHidden("button_mapping", hidden);
        if (!hidden) {
            SyncControlRowsFromRuntime(state);
        }
    }
}
void SetSavestateLibrary(std::shared_ptr<SavestateLibrary> library) {
    State& state = Get();
    state.Savestates = std::move(library);
    if (state.Initialised) {
        const bool hidden = (state.Savestates == nullptr);
        for (const char* slotKey : kSavestateSlotKeys) {
            (void)state.TheMenu.SetRowHidden(slotKey, hidden);
        }
        (void)state.TheMenu.SetRowHidden("savestate_shortcuts", hidden);
        RefreshSavestateSlotCache(state);
    }
}
bool SavestateShortcutsOn() { return Get().SavestateShortcuts; }
const char* MenuShortcutLabel() { return ShortcutComboLabel(Get().TheMenu.ActiveShortcutCombo()); }
uint64_t LiveDisplayRevision() noexcept { return Get().LiveDisplayRevision.load(std::memory_order_acquire); }
void RefreshSavestateSlots() {
    State& state = Get();
    if (state.Initialised) {
        RefreshSavestateSlotCache(state);
    }
}
void MarkSavestateBannerShown() { Get().SavestateBannerShown.store(true, std::memory_order_release); }
bool ConsumeSavestateBannerShown() { return Get().SavestateBannerShown.exchange(false, std::memory_order_acq_rel); }
bool BindingCaptureActive() {
    const State& state = Get();
    return state.ButtonMapOpen && state.ButtonMapCapturing;
}
void NoteBindingCaptureObserved(bool active, bool completedOrCancelled) {
    State& state = Get();
    (void)active;
    if (!state.ButtonMapCapturing) return;
    PollBindingCaptureState(state, completedOrCancelled);
}
void NotifyStatusToast(std::string message, float durationSeconds) {
    SetStatusToast(Get(), std::move(message), durationSeconds);
}
float HudScale() {
    const State& state = Get();
    const int idx = state.DockedMode ? state.HudScaleDockedIdx : state.HudScaleHandheldIdx;
    return CtrHudScaleForIndex(static_cast<size_t>(std::clamp(idx, 0, static_cast<int>(kCtrHudScalePresetCount) - 1)));
}
void SetDockedMode(bool docked) {
    State& state = Get();
    if (state.DockedMode == docked) {
        return;
    }
    state.DockedMode = docked;
    const int idx = docked ? state.HudScaleDockedIdx : state.HudScaleHandheldIdx;
    (void)state.TheMenu.SyncRowValue("hud_scale", idx);
    BumpLiveDisplayRevision(state);
}

void DrawCornerMinimapBezel(float x, float y, float w, float h, float openAlpha) {
    if (w <= 0.0F || h <= 0.0F) {
        return;
    }
    const float alpha = std::clamp(openAlpha, 0.0F, 1.0F);
    if (alpha <= 0.001F) {
        return;
    }
    const auto& theme = StarboardCtr::GetTitleHooks().MenuTheme;
    ImDrawList* list = ImGui::GetForegroundDrawList();
    const ImVec2 pMin(std::round(x), std::round(y));
    const ImVec2 pMax(std::round(x + w), std::round(y + h));
    const float rim = std::max(2.0F, std::round(h * 0.011F));
    const float accent = std::max(1.0F, rim * 0.5F);
    const float s1 = std::max(4.0F, std::round(h * 0.030F));
    const float s2 = std::max(2.0F, std::round(h * 0.015F));
    const float radius = std::max(3.0F, std::round(h * 0.025F));
    auto drawOutsideRing = [&](float padOut, float thick, float yShift, ImU32 col, float r) {
        const float expand = padOut + thick * 0.5F;
        list->AddRect(
            ImVec2(pMin.x - expand, pMin.y - expand + yShift),
            ImVec2(pMax.x + expand, pMax.y + expand + yShift),
            col, r, 0, thick);
    };
    drawOutsideRing(rim, s1, std::min(s2, rim), ScaleAlpha(theme.Shadow, 0.24F * alpha), radius + rim + s1 * 0.5F);
    drawOutsideRing(rim, s2, std::min(1.5F, rim), ScaleAlpha(theme.Shadow, 0.45F * alpha), radius + rim + s2 * 0.5F);
    drawOutsideRing(accent, rim, 0.0F, ScaleAlpha(theme.Rim, 0.92F * alpha), radius + rim * 0.5F);
    drawOutsideRing(0.0F, accent, 0.0F, ScaleAlpha(theme.SelectRim, 0.55F * alpha), std::max(1.5F, radius * 0.5F));
}

void DrawBottomScreenModalChrome(const BottomScreenModalChromeSpec& spec) {
    if (spec.OverlayWidth <= 0.0F || spec.OverlayHeight <= 0.0F ||
        spec.WindowWidth == 0U || spec.WindowHeight == 0U) {
        return;
    }
    const float t = std::clamp(spec.OpenProgress, 0.0F, 1.0F);
    const float ease = 1.0F - (1.0F - t) * (1.0F - t) * (1.0F - t);
    if (ease <= 0.001F) {
        return;
    }

    const auto& theme = StarboardCtr::GetTitleHooks().MenuTheme;
    const GameFonts& fonts = Get().Fonts;
    ImDrawList* list = ImGui::GetForegroundDrawList();
    const float winW = static_cast<float>(spec.WindowWidth);
    const float winH = static_cast<float>(spec.WindowHeight);
    const ImVec2 pMin(std::round(spec.OverlayX), std::round(spec.OverlayY));
    const ImVec2 pMax(std::round(spec.OverlayX + spec.OverlayWidth),
                      std::round(spec.OverlayY + spec.OverlayHeight));
    const bool hasUpperCard =
        spec.HasUpperCard && spec.UpperWidth > 0.0F && spec.UpperHeight > 0.0F;
    const ImVec2 uMin(std::round(spec.UpperX), std::round(spec.UpperY));
    const ImVec2 uMax(std::round(spec.UpperX + spec.UpperWidth),
                      std::round(spec.UpperY + spec.UpperHeight));

    const float rim = std::max(2.5F, std::round(winH * 0.0035F));
    const float accent = std::max(1.5F, std::round(winH * 0.0020F));
    const float outerRadius = std::round(winH * 0.014F);
    const float s1 = std::round(winH * 0.014F);
    const float s2 = std::round(winH * 0.007F);
    const float s3 = std::round(winH * 0.003F);

    auto drawOutsideRing = [&](const ImVec2& cMin, const ImVec2& cMax,
                               float padOut, float thick, float yShift,
                               ImU32 col, float r) {
        const float expand = padOut + thick * 0.5F;
        list->AddRect(
            ImVec2(cMin.x - expand, cMin.y - expand + yShift),
            ImVec2(cMax.x + expand, cMax.y + expand + yShift),
            col, r, 0, thick);
    };

    float spanLeft = pMin.x;
    float spanRight = pMax.x;
    float spanTop = pMin.y;
    float spanBottom = pMax.y;

    if (hasUpperCard) {
        const bool lowerOnLeft = pMin.x <= uMin.x;
        const ImVec2 leftMin = lowerOnLeft ? pMin : uMin;
        const ImVec2 leftMax = lowerOnLeft ? pMax : uMax;
        const ImVec2 rightMin = lowerOnLeft ? uMin : pMin;
        const ImVec2 rightMax = lowerOnLeft ? uMax : pMax;
        spanLeft = std::min(leftMin.x, rightMin.x);
        spanRight = std::max(leftMax.x, rightMax.x);
        spanTop = std::min(leftMin.y, rightMin.y);
        spanBottom = std::max(leftMax.y, rightMax.y);

        // Five non-overlapping frame bands around the two side-by-side cards
        // so both upper and lower scanouts stay completely unobstructed.
        const ImU32 frameCol = ScaleAlpha(theme.Sidebar, 0.96F * ease);
        if (spanTop > 0.0F) {
            list->AddRectFilled(ImVec2(0.0F, 0.0F), ImVec2(winW, spanTop), frameCol);
        }
        if (spanBottom < winH) {
            list->AddRectFilled(ImVec2(0.0F, spanBottom), ImVec2(winW, winH), frameCol);
        }
        if (leftMin.x > 0.0F) {
            list->AddRectFilled(ImVec2(0.0F, spanTop), ImVec2(leftMin.x, spanBottom), frameCol);
        }
        if (rightMin.x > leftMax.x) {
            list->AddRectFilled(ImVec2(leftMax.x, spanTop), ImVec2(rightMin.x, spanBottom), frameCol);
        }
        if (rightMax.x < winW) {
            list->AddRectFilled(ImVec2(rightMax.x, spanTop), ImVec2(winW, spanBottom), frameCol);
        }
        // Fill any vertical slack if the two cards differ slightly in height.
        if (leftMin.y > spanTop) {
            list->AddRectFilled(ImVec2(leftMin.x, spanTop), ImVec2(leftMax.x, leftMin.y), frameCol);
        }
        if (leftMax.y < spanBottom) {
            list->AddRectFilled(ImVec2(leftMin.x, leftMax.y), ImVec2(leftMax.x, spanBottom), frameCol);
        }
        if (rightMin.y > spanTop) {
            list->AddRectFilled(ImVec2(rightMin.x, spanTop), ImVec2(rightMax.x, rightMin.y), frameCol);
        }
        if (rightMax.y < spanBottom) {
            list->AddRectFilled(ImVec2(rightMin.x, rightMax.y), ImVec2(rightMax.x, spanBottom), frameCol);
        }

        // Upper card elevation shadows + neutral theme.Rim frame.
        drawOutsideRing(uMin, uMax, rim, s1, std::min(s2, rim), ScaleAlpha(theme.Shadow, 0.24F * ease),
                        outerRadius + rim + s1 * 0.5F);
        drawOutsideRing(uMin, uMax, rim, s2, std::min(s3, rim), ScaleAlpha(theme.Shadow, 0.44F * ease),
                        outerRadius + rim + s2 * 0.5F);
        drawOutsideRing(uMin, uMax, rim, s3, std::min(1.5F, rim), ScaleAlpha(theme.Shadow, 0.64F * ease),
                        outerRadius + rim + s3 * 0.5F);
        drawOutsideRing(uMin, uMax, accent, rim, 0.0F, ScaleAlpha(theme.Rim, 0.92F * ease),
                        outerRadius + rim * 0.5F);
        drawOutsideRing(uMin, uMax, 0.0F, accent, 0.0F, ScaleAlpha(theme.Rim, 0.45F * ease),
                        std::max(2.0F, outerRadius * 0.5F));

        // Interactive lower drawer elevation shadows + highlighted theme.SelectRim border.
        drawOutsideRing(pMin, pMax, rim, s1, std::min(s2, rim), ScaleAlpha(theme.Shadow, 0.24F * ease),
                        outerRadius + rim + s1 * 0.5F);
        drawOutsideRing(pMin, pMax, rim, s2, std::min(s3, rim), ScaleAlpha(theme.Shadow, 0.44F * ease),
                        outerRadius + rim + s2 * 0.5F);
        drawOutsideRing(pMin, pMax, rim, s3, std::min(1.5F, rim), ScaleAlpha(theme.Shadow, 0.64F * ease),
                        outerRadius + rim + s3 * 0.5F);
        drawOutsideRing(pMin, pMax, accent, rim, 0.0F, ScaleAlpha(theme.Rim, ease),
                        outerRadius + rim * 0.5F);
        drawOutsideRing(pMin, pMax, 0.0F, accent, 0.0F, ScaleAlpha(theme.SelectRim, ease),
                        std::max(2.0F, outerRadius * 0.5F));
    } else {
        // Fullscreen dimmed backdrop split into 4 border rectangles around
        // overlayRect so the lower-screen scanout inside stays full brightness.
        const float dimScale = std::clamp(
            std::isfinite(spec.DimAlphaScale) ? spec.DimAlphaScale : 1.0F,
            0.0F, 1.0F);
        if (dimScale > 0.001F) {
            const ImU32 dimCol = ScaleAlpha(theme.Dim, ease * dimScale);
            if (pMin.y > 0.0F) {
                list->AddRectFilled(ImVec2(0.0F, 0.0F), ImVec2(winW, pMin.y), dimCol);
            }
            if (pMax.y < winH) {
                list->AddRectFilled(ImVec2(0.0F, pMax.y), ImVec2(winW, winH), dimCol);
            }
            if (pMin.x > 0.0F) {
                list->AddRectFilled(ImVec2(0.0F, pMin.y), ImVec2(pMin.x, pMax.y), dimCol);
            }
            if (pMax.x < winW) {
                list->AddRectFilled(ImVec2(pMax.x, pMin.y), ImVec2(winW, pMax.y), dimCol);
            }
        }

        // Crisp multi-pass elevation shadow and rounded accent border strictly outside overlayRect.
        drawOutsideRing(pMin, pMax, rim, s1, std::min(s2, rim), ScaleAlpha(theme.Shadow, 0.24F * ease),
                        outerRadius + rim + s1 * 0.5F);
        drawOutsideRing(pMin, pMax, rim, s2, std::min(s3, rim), ScaleAlpha(theme.Shadow, 0.44F * ease),
                        outerRadius + rim + s2 * 0.5F);
        drawOutsideRing(pMin, pMax, rim, s3, std::min(1.5F, rim), ScaleAlpha(theme.Shadow, 0.64F * ease),
                        outerRadius + rim + s3 * 0.5F);
        drawOutsideRing(pMin, pMax, accent, rim, 0.0F, ScaleAlpha(theme.Rim, ease),
                        outerRadius + rim * 0.5F);
        drawOutsideRing(pMin, pMax, 0.0F, accent, 0.0F, ScaleAlpha(theme.SelectRim, ease),
                        std::max(2.0F, outerRadius * 0.5F));
    }

    auto drawKeyCap = [&](float xLeft, float midY, float capH, const char* keyText,
                          ImU32 bgCol, ImU32 borderCol, ImU32 textCol) -> float {
        const float fontSz = std::round(capH * 0.58F);
        ImFont* fnt = BodyFont(fonts, fontSz);
        const float tw = TextWidth(fnt, fontSz, keyText);
        const float capW = std::max(capH * 1.05F, tw + capH * 0.58F);
        const float rad = capH * 0.46F;
        const ImVec2 cMin(std::round(xLeft), std::round(midY - capH * 0.5F));
        const ImVec2 cMax(std::round(xLeft + capW), std::round(midY + capH * 0.5F));
        list->AddRectFilled(cMin, cMax, bgCol, rad);
        list->AddRect(cMin, cMax, borderCol, rad, 0, std::max(1.2F, capH * 0.07F));
        DrawBodyText(list, fonts, fontSz,
                     ImVec2(std::round((cMin.x + cMax.x - tw) * 0.5F),
                            std::round(midY - fontSz * 0.52F)),
                     textCol, keyText);
        return capW;
    };

    const float edgePad = std::max(12.0F, std::round(winW * 0.02F));

    // Switch-style top tab pill bar centred above the active card span and clamped inside window margins.
    if (!spec.BootPhase && !spec.AutoModalMode) {
        struct TabPill {
            uint8_t Id = 0U;
            const char* Key = nullptr;
            const char* Label = nullptr;
            float Width = 0.0F;
        };
        std::array<TabPill, 4> tabs{};
        size_t tabCount = 0U;
        if (spec.ZlTabLabel != nullptr && spec.ZlTabLabel[0] != '\0') {
            tabs[tabCount++] = {1U, "ZL", spec.ZlTabLabel, 0.0F};
        }
        if (spec.BaseTabLabel != nullptr && spec.BaseTabLabel[0] != '\0') {
            tabs[tabCount++] = {0U, "-", spec.BaseTabLabel, 0.0F};
        }
        if (spec.ZrTabLabel != nullptr && spec.ZrTabLabel[0] != '\0') {
            tabs[tabCount++] = {2U, "ZR", spec.ZrTabLabel, 0.0F};
        }
        if (spec.StartTabLabel != nullptr && spec.StartTabLabel[0] != '\0') {
            tabs[tabCount++] = {3U, "+", spec.StartTabLabel, 0.0F};
        }
        if (tabCount > 0U) {
            const float availTop = std::max(24.0F, spanTop - rim - 6.0F);
            float pillH = std::clamp(std::round(winH * 0.049F), 26.0F, std::min(54.0F, availTop * 0.72F));
            float pillGap = std::round(pillH * 0.28F);
            const auto measureTabs = [&](float h, float gap) {
                const float padX = std::round(h * 0.36F);
                const float capH = std::round(h * 0.62F);
                const float capGap = std::round(h * 0.22F);
                const float lblSz = std::round(h * 0.45F);
                ImFont* capFont = BodyFont(fonts, std::round(capH * 0.58F));
                ImFont* lblFont = BodyFont(fonts, lblSz);
                float sumW = 0.0F;
                for (size_t i = 0U; i < tabCount; ++i) {
                    const float keyW = TextWidth(capFont, std::round(capH * 0.58F), tabs[i].Key);
                    const float capW = std::max(capH * 1.05F, keyW + capH * 0.58F);
                    const float lblW = TextWidth(lblFont, lblSz, tabs[i].Label);
                    tabs[i].Width = std::round(padX * 2.0F + capW + capGap + lblW);
                    sumW += tabs[i].Width;
                }
                return sumW + gap * static_cast<float>(tabCount - 1U);
            };
            float totalW = measureTabs(pillH, pillGap);
            const float maxBarW = std::max(120.0F, winW - edgePad * 2.0F);
            if (totalW > maxBarW && totalW > 0.0F) {
                const float s = maxBarW / totalW;
                pillH = std::max(22.0F, std::floor(pillH * s));
                pillGap = std::max(6.0F, std::floor(pillGap * s));
                totalW = measureTabs(pillH, pillGap);
            }
            const float padX = std::round(pillH * 0.36F);
            const float capH = std::round(pillH * 0.62F);
            const float capGap = std::round(pillH * 0.22F);
            const float lblSz = std::round(pillH * 0.45F);
            const float slideY = (1.0F - ease) * std::round(winH * 0.014F);
            const float barBottom = std::max(pillH + 4.0F, spanTop - rim - std::max(10.0F, winH * 0.018F) - slideY);
            const float barTop = std::max(4.0F, barBottom - pillH);
            const float pillRad = pillH * 0.48F;
            const float maxBarX = std::max(edgePad, winW - edgePad - totalW);
            float curX = std::clamp(std::round((spanLeft + spanRight - totalW) * 0.5F), edgePad, maxBarX);
            const float midY = (barTop + barTop + pillH) * 0.5F;
            for (size_t i = 0U; i < tabCount; ++i) {
                const bool active = (tabs[i].Id == spec.ActiveTab);
                const ImVec2 tMin(curX, barTop);
                const ImVec2 tMax(curX + tabs[i].Width, barTop + pillH);
                if (active) {
                    list->AddRectFilled(ImVec2(tMin.x, tMin.y + 2.5F), ImVec2(tMax.x, tMax.y + 3.5F),
                                        ScaleAlpha(theme.Shadow, 0.52F * ease), pillRad);
                    list->AddRectFilled(tMin, tMax, ScaleAlpha(theme.SidebarActive, ease), pillRad);
                    list->AddRect(tMin, tMax, ScaleAlpha(theme.SelectRim, ease), pillRad, 0,
                                  std::max(1.8F, std::round(winH * 0.0022F)));
                    const ImU32 badgeBg = ScaleAlpha(theme.SelectRim, ease);
                    const float capW = drawKeyCap(tMin.x + padX, midY, capH, tabs[i].Key, badgeBg,
                                                  badgeBg, ScaleAlpha(ContrastTextOn(theme.SelectRim), ease));
                    DrawBodyText(list, fonts, lblSz,
                                 ImVec2(std::round(tMin.x + padX + capW + capGap),
                                        std::round(midY - lblSz * 0.52F)),
                                 ScaleAlpha(theme.SidebarActiveText, ease), tabs[i].Label);
                } else {
                    list->AddRectFilled(ImVec2(tMin.x, tMin.y + 1.5F), ImVec2(tMax.x, tMax.y + 2.5F),
                                        ScaleAlpha(theme.Shadow, 0.28F * ease), pillRad);
                    list->AddRectFilled(tMin, tMax, ScaleAlpha(theme.TabInactive, ease), pillRad);
                    list->AddRect(tMin, tMax, ScaleAlpha(theme.Rim, 0.35F * ease), pillRad, 0, 1.0F);
                    const float capW = drawKeyCap(tMin.x + padX, midY, capH, tabs[i].Key,
                                                  ScaleAlpha(theme.BadgeBg, 0.90F * ease),
                                                  ScaleAlpha(theme.BadgeBorder, 0.85F * ease),
                                                  ScaleAlpha(ContrastTextOn(theme.BadgeBg), ease));
                    DrawBodyText(list, fonts, lblSz,
                                 ImVec2(std::round(tMin.x + padX + capW + capGap),
                                        std::round(midY - lblSz * 0.52F)),
                                 ScaleAlpha(theme.TabInactiveText, ease), tabs[i].Label);
                }
                curX += tabs[i].Width + pillGap;
            }
        }
    }

    // Bottom control legend pill strip using theme.FooterBg + crisp Switch button badges.
    {
        const float stripH = std::clamp(std::round(winH * 0.045F), 24.0F, 48.0F);
        const float capH = std::round(stripH * 0.60F);
        const float lblSz = std::round(stripH * 0.44F);
        const float capSz = std::round(capH * 0.58F);
        ImFont* capFont = BodyFont(fonts, capSz);
        ImFont* lblFont = BodyFont(fonts, lblSz);
        const auto capWFor = [&](const char* k) {
            return std::max(capH * 1.05F, TextWidth(capFont, capSz, k) + capH * 0.58F);
        };
        const float padX = std::round(stripH * 0.48F);
        const float itemGap = std::round(stripH * 0.65F);
        const float pieceGap = std::round(stripH * 0.16F);
        const float slashW = TextWidth(lblFont, lblSz, "/");
        const float plusW = TextWidth(lblFont, lblSz, "+");

        float contentW = 0.0F;
        if (spec.BootPhase) {
            const float selectW = capWFor("D-Pad") + pieceGap + slashW + pieceGap + capWFor("A") +
                                  pieceGap * 1.4F + TextWidth(lblFont, lblSz, "Select");
            const float touchW = capWFor("R-Stick") + pieceGap + plusW + pieceGap + capWFor("A") +
                                 pieceGap * 1.4F + TextWidth(lblFont, lblSz, "Touch");
            contentW = selectW + itemGap + touchW;
        } else if (spec.AutoModalMode) {
            const float backW = capWFor("B") + pieceGap * 1.4F + TextWidth(lblFont, lblSz, "Back");
            const float touchW = capWFor("R-Stick") + pieceGap + plusW + pieceGap + capWFor("A") +
                                 pieceGap * 1.4F + TextWidth(lblFont, lblSz, "Touch");
            contentW = backW + itemGap + touchW;
        } else {
            float closeW = capWFor("-");
            if (spec.ClosesOnB) {
                closeW += pieceGap + slashW + pieceGap + capWFor("B");
            }
            closeW += pieceGap * 1.4F + TextWidth(lblFont, lblSz, "Close");
            const float touchW = capWFor("R-Stick") + pieceGap + plusW + pieceGap + capWFor("A") +
                                 pieceGap * 1.4F + TextWidth(lblFont, lblSz, "Touch");
            contentW = closeW + itemGap + touchW;
        }
        const float totalW = contentW + padX * 2.0F;
        const float slideY = (1.0F - ease) * std::round(winH * 0.014F);
        const float stripTop = std::min(spanBottom + rim + std::max(10.0F, winH * 0.018F) + slideY,
                                        winH - stripH - 4.0F);
        const float maxStripX = std::max(edgePad, winW - edgePad - totalW);
        const float stripX = std::clamp(std::round((spanLeft + spanRight - totalW) * 0.5F), edgePad, maxStripX);
        const ImVec2 fMin(stripX, std::round(stripTop));
        const ImVec2 fMax(std::round(fMin.x + totalW), std::round(fMin.y + stripH));
        const float fRad = stripH * 0.48F;
        const float fMidY = (fMin.y + fMax.y) * 0.5F;

        list->AddRectFilled(ImVec2(fMin.x, fMin.y + 2.0F), ImVec2(fMax.x, fMax.y + 3.0F),
                            ScaleAlpha(theme.Shadow, 0.50F * ease), fRad);
        list->AddRectFilled(fMin, fMax, ScaleAlpha(theme.FooterBg, ease), fRad);
        list->AddRect(fMin, fMax, ScaleAlpha(theme.Rim, 0.85F * ease), fRad, 0, 1.4F);

        const ImU32 bBg = ScaleAlpha(theme.BadgeBg, ease);
        const ImU32 bBorder = ScaleAlpha(theme.BadgeBorder, ease);
        const ImU32 bInk = ScaleAlpha(ContrastTextOn(theme.BadgeBg), ease);
        const ImU32 lCol = ScaleAlpha(theme.Text, ease);
        const ImU32 sepCol = ScaleAlpha(theme.NoteText, ease);
        float x = fMin.x + padX;
        const auto drawLabel = [&](const char* txt, ImU32 col) {
            DrawBodyText(list, fonts, lblSz, ImVec2(std::round(x), std::round(fMidY - lblSz * 0.52F)), col, txt);
            x += TextWidth(lblFont, lblSz, txt);
        };
        if (spec.BootPhase) {
            x += drawKeyCap(x, fMidY, capH, "D-Pad", bBg, bBorder, bInk) + pieceGap;
            drawLabel("/", sepCol);
            x += pieceGap;
            x += drawKeyCap(x, fMidY, capH, "A", bBg, bBorder, bInk) + pieceGap * 1.4F;
            drawLabel("Select", lCol);
        } else if (spec.AutoModalMode) {
            x += drawKeyCap(x, fMidY, capH, "B", bBg, bBorder, bInk) + pieceGap * 1.4F;
            drawLabel("Back", lCol);
        } else {
            x += drawKeyCap(x, fMidY, capH, "-", bBg, bBorder, bInk);
            if (spec.ClosesOnB) {
                x += pieceGap;
                drawLabel("/", sepCol);
                x += pieceGap;
                x += drawKeyCap(x, fMidY, capH, "B", bBg, bBorder, bInk);
            }
            x += pieceGap * 1.4F;
            drawLabel("Close", lCol);
        }
        x += itemGap;
        x += drawKeyCap(x, fMidY, capH, "R-Stick", bBg, bBorder, bInk) + pieceGap;
        drawLabel("+", sepCol);
        x += pieceGap;
        x += drawKeyCap(x, fMidY, capH, "A", bBg, bBorder, bInk) + pieceGap * 1.4F;
        drawLabel("Touch", lCol);
    }

    // Virtual right-stick touch cursor tinted with theme.SelectRim + theme.Shadow.
    if (spec.CursorActive) {
        const float cx = spec.OverlayX + (spec.CursorX / 320.0F) * spec.OverlayWidth;
        const float cy = spec.OverlayY + (spec.CursorY / 240.0F) * spec.OverlayHeight;
        const float r = std::max(8.0F, spec.OverlayHeight * 0.018F);
        list->AddCircle(ImVec2(cx + 1.0F, cy + 1.5F), r + 1.5F,
                        ScaleAlpha(theme.Shadow, 0.85F * ease), 24, 3.5F);
        list->AddCircle(ImVec2(cx, cy), r, ScaleAlpha(theme.SelectRim, ease), 24, 2.4F);
        list->AddCircleFilled(ImVec2(cx, cy), std::max(2.5F, r * 0.25F),
                              ScaleAlpha(theme.ButtonSelected, ease), 12);
        list->AddCircle(ImVec2(cx, cy), std::max(2.5F, r * 0.25F),
                        ScaleAlpha(theme.SelectRim, ease), 12, 1.2F);
    }
}

void DrawQuickTapPromptPill(const char* keyLabel, const char* actionLabel,
                            uint32_t windowWidth, uint32_t windowHeight,
                            float openAlpha) {
    if (windowWidth == 0U || windowHeight == 0U) {
        return;
    }
    const bool hasKey = keyLabel != nullptr && keyLabel[0] != '\0';
    const bool hasAction = actionLabel != nullptr && actionLabel[0] != '\0';
    if (!hasKey && !hasAction) {
        return;
    }
    const float t = std::clamp(openAlpha, 0.0F, 1.0F);
    const float ease = 1.0F - (1.0F - t) * (1.0F - t) * (1.0F - t);
    if (ease <= 0.001F) {
        return;
    }
    const auto& theme = StarboardCtr::GetTitleHooks().MenuTheme;
    const GameFonts& fonts = Get().Fonts;
    ImDrawList* list = ImGui::GetForegroundDrawList();
    const float winW = static_cast<float>(windowWidth);
    const float winH = static_cast<float>(windowHeight);
    const float pillH = std::clamp(std::round(winH * 0.048F), 26.0F, 52.0F);
    const float capH = std::round(pillH * 0.62F);
    const float capSz = std::round(capH * 0.56F);
    const float lblSz = std::round(pillH * 0.45F);
    const float padX = std::round(pillH * 0.42F);
    const float capGap = std::round(pillH * 0.26F);
    ImFont* capFont = BodyFont(fonts, capSz);
    ImFont* lblFont = BodyFont(fonts, lblSz);
    const float keyW = hasKey ? TextWidth(capFont, capSz, keyLabel) : 0.0F;
    const float capW = hasKey ? std::max(capH * 1.05F, keyW + capH * 0.62F) : 0.0F;
    const float lblW = hasAction ? TextWidth(lblFont, lblSz, actionLabel) : 0.0F;
    const float totalW = std::round(padX * 2.0F + capW + (hasKey && hasAction ? capGap : 0.0F) + lblW);
    const float marginX = std::round(winW * 0.028F);
    const float marginY = std::round(winH * 0.036F);
    const float slideY = (1.0F - ease) * std::round(winH * 0.012F);
    const ImVec2 pMin(std::round(winW - marginX - totalW),
                      std::round(winH - marginY - pillH + slideY));
    const ImVec2 pMax(std::round(pMin.x + totalW), std::round(pMin.y + pillH));
    const float rad = pillH * 0.48F;
    const float midY = (pMin.y + pMax.y) * 0.5F;

    list->AddRectFilled(ImVec2(pMin.x, pMin.y + 2.0F), ImVec2(pMax.x, pMax.y + 3.5F),
                        ScaleAlpha(theme.Shadow, 0.54F * ease), rad);
    list->AddRectFilled(pMin, pMax, ScaleAlpha(theme.FooterBg, 0.94F * ease), rad);
    list->AddRect(pMin, pMax, ScaleAlpha(theme.Rim, 0.90F * ease), rad, 0, 1.5F);

    float x = pMin.x + padX;
    if (hasKey) {
        const float capRad = capH * 0.46F;
        const ImVec2 cMin(std::round(x), std::round(midY - capH * 0.5F));
        const ImVec2 cMax(std::round(x + capW), std::round(midY + capH * 0.5F));
        list->AddRectFilled(cMin, cMax, ScaleAlpha(theme.BadgeBg, ease), capRad);
        list->AddRect(cMin, cMax, ScaleAlpha(theme.BadgeBorder, ease), capRad, 0,
                      std::max(1.2F, capH * 0.07F));
        DrawBodyText(list, fonts, capSz,
                     ImVec2(std::round((cMin.x + cMax.x - keyW) * 0.5F),
                            std::round(midY - capSz * 0.52F)),
                     ScaleAlpha(ContrastTextOn(theme.BadgeBg), ease), keyLabel);
        x += capW + (hasAction ? capGap : 0.0F);
    }
    if (hasAction) {
        DrawBodyText(list, fonts, lblSz,
                     ImVec2(std::round(x), std::round(midY - lblSz * 0.52F)),
                     ScaleAlpha(theme.Text, ease), actionLabel);
    }
}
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
    State& state = Get();
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(state.StatusToastMutex);
        if (!state.StatusToastText.empty()) {
            if (now < state.StatusToastExpiresAt) {
                return true;
            }
            state.StatusToastText.clear();
        }
    }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    if (!state.Initialised || state.TheMenu.Open()) return false;
    std::lock_guard<std::mutex> lock(state.ToastMutex);
    if (!state.UpdateToastStarted.has_value()) return false;
    const float elapsed =
        std::chrono::duration<float>(now - *state.UpdateToastStarted).count();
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
    State& state = Get();
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    state.UpdaterCancel.store(true, std::memory_order_release);
    JoinUpdaterThread(state);
    JoinReleaseListThread(state);
#endif
    if (state.ButtonMapCapturing && state.ControlConfig != nullptr) {
        state.ControlConfig->CancelBindingCapture();
    }
    state.ButtonMapOpen = false;
    state.ButtonMapCapturing = false;
    state.ButtonMapWaitRelease = false;
    state.ConfirmModal.Close();
    state.ConfirmWaitRelease = false;
    state.PendingSavestateRequest.reset();
    state.PendingSavestateFrames = 0;
    state.SavestateBannerShown.store(false, std::memory_order_release);
    state.PrevQuickSaveCombo = false;
    state.PrevQuickLoadCombo = false;
    state.CloseWaitButtonRelease = false;
    state.ControlConfig.reset();
    state.Savestates.reset();
    {
        std::lock_guard<std::mutex> lock(state.StatusToastMutex);
        state.StatusToastText.clear();
        state.StatusToastStartedAt = {};
        state.StatusToastExpiresAt = {};
    }
}

} // namespace Sm3dlNativeGame::SettingsMenuRuntime
