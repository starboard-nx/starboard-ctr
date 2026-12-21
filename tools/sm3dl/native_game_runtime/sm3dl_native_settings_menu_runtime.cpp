#include "sm3dl_native_settings_menu_runtime.h"

#if defined(__SWITCH__)
#include "fast/backends/gfx_deko3d_shader_pack.h"
#endif

#include "ctr_game_font.h"
#include "ctr_layout_image.h"
#include "ctr_single_screen.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "fast/backends/pica_ab_cycle.h"
#include "fast/sm3dl/pica_ui_upscale.h"
#include "sm3dl/renderer/azahar_texture_pack.h"
#include "sm3dl_native_control_config.h"
#include "sm3dl_native_pica_visual_frame.h"
#include "sm3dl_native_pica_presentation_scheduler.h"
#include "sm3dl_native_pica_vulkan_bridge.h"
#include "sm3dl_host_audio_stream.h"
#include "sm3dl_native_a32_ctr_host.h"
#include "sm3dl_native_a32_dsp_hle.h"
#include "sm3dl_savestate_library.h"
#include "sm3dl_native_a32_savestate.h"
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
constexpr size_t kButtonMapEntryCount = kButtonMapEntries.size();

ButtonMappingPreset DefaultTitleButtonMappingPreset() noexcept {
    return StarboardCtr::GetTitleHooks().DefaultTriggersAsShoulders
               ? ButtonMappingPreset::Switch3dWorld
               : ButtonMappingPreset::Default;
}

const char* ButtonMapActionLabel(size_t idx) noexcept {
    if (idx >= kButtonMapEntryCount) {
        return "";
    }
    const auto& custom = StarboardCtr::GetTitleHooks().ButtonMapActionLabels;
    if (idx < custom.size() && !custom[idx].empty()) {
        return custom[idx].data();
    }
    return kButtonMapEntries[idx].Label;
}
constexpr float kButtonMapCaptureTimeoutSeconds = 5.0F;
constexpr double kButtonMapCancelHoldSeconds = 0.45;
constexpr float kButtonMapFeedbackDurationSeconds = 2.4F;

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

std::array<NativeGamepadButton, kButtonMapEntryCount> PresetGamepadButtons(ButtonMappingPreset preset) noexcept {
    switch (preset) {
    case ButtonMappingPreset::Switch3dWorld:
        return {
            NativeGamepadButton::A,
            NativeGamepadButton::B,
            NativeGamepadButton::X,
            NativeGamepadButton::Y,
            NativeGamepadButton::LeftTrigger,
            NativeGamepadButton::RightTrigger,
            NativeGamepadButton::LeftShoulder,
            NativeGamepadButton::RightShoulder,
            NativeGamepadButton::Start,
            NativeGamepadButton::Back,
            NativeGamepadButton::DpadUp,
            NativeGamepadButton::DpadDown,
            NativeGamepadButton::DpadLeft,
            NativeGamepadButton::DpadRight,
        };
    case ButtonMappingPreset::Classic:
        return {
            NativeGamepadButton::B,
            NativeGamepadButton::A,
            NativeGamepadButton::Y,
            NativeGamepadButton::X,
            NativeGamepadButton::LeftShoulder,
            NativeGamepadButton::RightShoulder,
            NativeGamepadButton::LeftTrigger,
            NativeGamepadButton::RightTrigger,
            NativeGamepadButton::Start,
            NativeGamepadButton::Back,
            NativeGamepadButton::DpadUp,
            NativeGamepadButton::DpadDown,
            NativeGamepadButton::DpadLeft,
            NativeGamepadButton::DpadRight,
        };
    case ButtonMappingPreset::Default:
    default:
        return {
            NativeGamepadButton::A,
            NativeGamepadButton::B,
            NativeGamepadButton::X,
            NativeGamepadButton::Y,
            NativeGamepadButton::LeftShoulder,
            NativeGamepadButton::RightShoulder,
            NativeGamepadButton::LeftTrigger,
            NativeGamepadButton::RightTrigger,
            NativeGamepadButton::Start,
            NativeGamepadButton::Back,
            NativeGamepadButton::DpadUp,
            NativeGamepadButton::DpadDown,
            NativeGamepadButton::DpadLeft,
            NativeGamepadButton::DpadRight,
        };
    }
}

std::array<NativeGamepadButton, kButtonMapEntryCount> ExtractMappedButtons(
    const NativeControlConfig& cfg) noexcept {
    std::array<NativeGamepadButton, kButtonMapEntryCount> out{};
    for (size_t i = 0U; i < kButtonMapEntryCount; ++i) {
        const size_t actionIdx = static_cast<size_t>(kButtonMapEntries[i].Action);
        out[i] = actionIdx < cfg.Bindings.size() ? cfg.Bindings[actionIdx].Gamepad
                                                 : NativeGamepadButton::None;
    }
    return out;
}

void WriteMappedButtons(NativeControlConfig& cfg,
                        const std::array<NativeGamepadButton, kButtonMapEntryCount>& mapped) noexcept {
    for (size_t i = 0U; i < kButtonMapEntryCount; ++i) {
        const size_t actionIdx = static_cast<size_t>(kButtonMapEntries[i].Action);
        if (actionIdx < cfg.Bindings.size()) {
            cfg.Bindings[actionIdx].Gamepad = mapped[i];
        }
    }
}

std::optional<ButtonMappingPreset> DetectActiveButtonMappingPreset(const NativeControlConfig& cfg) noexcept {
    const auto current = ExtractMappedButtons(cfg);
    for (size_t i = 0U; i < kButtonMappingPresetCount; ++i) {
        const auto preset = static_cast<ButtonMappingPreset>(i);
        if (current == PresetGamepadButtons(preset)) {
            return preset;
        }
    }
    return std::nullopt;
}

bool IsLiveMenuButtonHeld(const Buttons& live, NativeGamepadButton button) noexcept {
    switch (button) {
    case NativeGamepadButton::A: return live.A;
    case NativeGamepadButton::B: return live.B;
    case NativeGamepadButton::X: return live.X;
    case NativeGamepadButton::Y: return live.Y;
    case NativeGamepadButton::LeftShoulder: return live.L;
    case NativeGamepadButton::RightShoulder: return live.R;
    case NativeGamepadButton::LeftTrigger: return live.ZL;
    case NativeGamepadButton::RightTrigger: return live.ZR;
    case NativeGamepadButton::Back: return live.Minus;
    case NativeGamepadButton::Start: return live.Plus;
    case NativeGamepadButton::LeftStick: return live.L3;
    case NativeGamepadButton::RightStick: return live.R3;
    case NativeGamepadButton::DpadUp: return live.Up;
    case NativeGamepadButton::DpadDown: return live.Down;
    case NativeGamepadButton::DpadLeft: return live.Left;
    case NativeGamepadButton::DpadRight: return live.Right;
    case NativeGamepadButton::Guide:
    case NativeGamepadButton::None:
    default: return false;
    }
}

// Standard 3DS/Switch Mii shirt colour palette (index 0..11 from CFLStoreData +0x18 bits 10..13).
ImU32 MiiShirtAccentColour(const std::array<uint8_t, StarboardCtr::kCtrMiiStoreSize>& cfsd) noexcept {
    static constexpr std::array<ImU32, 12> kShirtPalette{{
        IM_COL32(214, 46, 46, 255),   // Red
        IM_COL32(236, 118, 32, 255),  // Orange
        IM_COL32(232, 192, 34, 255),  // Yellow
        IM_COL32(118, 198, 44, 255),  // Lime
        IM_COL32(34, 146, 68, 255),   // Green
        IM_COL32(42, 118, 224, 255),  // Blue
        IM_COL32(58, 182, 230, 255),  // Light Blue
        IM_COL32(232, 98, 158, 255),  // Pink
        IM_COL32(138, 72, 208, 255),  // Purple
        IM_COL32(136, 86, 52, 255),   // Brown
        IM_COL32(228, 234, 242, 255), // White
        IM_COL32(48, 54, 66, 255),    // Black
    }};
    const uint16_t details = static_cast<uint16_t>(cfsd[0x18U]) |
                             (static_cast<uint16_t>(cfsd[0x19U]) << 8U);
    const size_t idx = static_cast<size_t>((details >> 10U) & 0x0FU) % kShirtPalette.size();
    return kShirtPalette[idx];
}

const char* MiiSourceDisplayLabel(std::string_view sourceTag) noexcept {
    if (sourceTag == "switch") return "Switch";
    if (sourceTag == "file") return "SD";
    return "Default";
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

// Where the running title's game data is (Init), for ReadTitleGameFile.
struct TitleGameDataLocation {
    std::mutex Mutex;
    std::filesystem::path Image;
    uint64_t Offset = 0U;
    uint64_t Size = 0U;
};

TitleGameDataLocation& TitleGameData() noexcept {
    static TitleGameDataLocation* location = new TitleGameDataLocation();
    return *location;
}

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
    bool ButtonMapPresetFocused = false;
    int ButtonMapPresetCursor = 0;
    int ButtonMapSelected = 0;
    int ButtonMapScroll = 0;
    bool ButtonMapPrevA = false;
    bool ButtonMapPrevB = false;
    bool ButtonMapPrevX = false;
    bool ButtonMapPrevY = false;
    bool ButtonMapPrevL = false;
    bool ButtonMapPrevR = false;
    bool ButtonMapPrevLeft = false;
    bool ButtonMapPrevRight = false;
    bool ButtonMapPrevMinus = false;
    bool ButtonMapShow3dsDiagram = false;
    int ButtonMapMoveDir = 0;
    double ButtonMapMoveSeconds = 0.0;
    int ButtonMapMoveRepeats = 0;
    bool ButtonMapCapturing = false;
    bool ButtonMapPendingB = false;
    double ButtonMapPendingBHoldSec = 0.0;
    NativeControlAction ButtonMapCaptureAction = NativeControlAction::A;
    std::chrono::steady_clock::time_point ButtonMapCaptureStartedAt{};
    Buttons ButtonMapLiveButtons{};
    std::string ButtonMapFeedbackText;
    std::chrono::steady_clock::time_point ButtonMapFeedbackExpiresAt{};
    bool TexPackOpen = false;
    bool TexPackWaitRelease = false;
    bool TexPackGrabbed = false;
    int TexPackPreGrabSelected = 0;
    std::vector<Sm3dl::Renderer::AzaharDiscoveredTexturePack> TexPackPreGrabOrder;
    std::vector<Sm3dl::Renderer::AzaharDiscoveredTexturePack> TexPackItems;
    std::vector<float> TexPackTogglePos;
    int TexPackSelected = 0;
    int TexPackScroll = 0;
    bool TexPackPrevA = false;
    bool TexPackPrevB = false;
    bool TexPackPrevX = false;
    bool TexPackPrevY = false;
    bool TexPackPrevL = false;
    bool TexPackPrevR = false;
    bool TexPackPrevLeft = false;
    bool TexPackPrevRight = false;
    int TexPackMoveDir = 0;
    double TexPackMoveSeconds = 0.0;
    int TexPackMoveRepeats = 0;
    bool PrevMenuHdTexturesA = false;
    bool MiiPickerOpen = false;
    bool MiiPickerEnableCancel = true;
    bool MiiPickerEnableGuest = false;
    std::string MiiPickerTitle;
    std::vector<StarboardCtr::StarboardMiiEntry> MiiPickerEntries;
    bool MiiPickerAtlasDirty = false;
    uint32_t MiiPickerAtlasTexId = 0U;
    uint32_t MiiPickerAtlasCols = 0U;
    uint32_t MiiPickerAtlasRows = 0U;
    uint32_t MiiPickerAtlasCount = 0U;
    int MiiPickerSelected = 0;
    int MiiPickerScroll = 0;
    bool MiiPickerWaitRelease = false;
    bool MiiPickerPrevA = false;
    bool MiiPickerPrevB = false;
    bool MiiPickerPrevY = false;
    int MiiPickerMoveDirX = 0;
    int MiiPickerMoveDirY = 0;
    double MiiPickerMoveSeconds = 0.0;
    int MiiPickerMoveRepeats = 0;
    std::optional<MiiPickerResult> PendingMiiPickerResult;
    std::shared_ptr<SavestateLibrary> Savestates;
    struct SavestateSlotInfo {
        bool Occupied = false;
        std::string StatusText = "Empty";
    };
    std::array<SavestateSlotInfo, kSavestateSlotCount> SavestateSlotInfos{};
    bool SavestateShortcuts = false;
    std::optional<SavestateRequest> PendingSavestateRequest;
    int PendingSavestateFrames = 0;
    // config/texture_packs as it should be written (nullopt in the optional:
    // the file is removed), held back while the player is still toggling or
    // reordering packs: every write to the card held the frame for 40-70 ms.
    // Written once the list has been quiet for kTexturePackWriteQuietFrames,
    // when the pack screen or the menu closes, and at shutdown.
    std::optional<std::optional<std::string>> PendingTexturePackFile;
    int PendingTexturePackFileFrames = 0;
    std::atomic<bool> SavestateBannerShown{false};
    std::atomic<uint64_t> LiveDisplayRevision{0U};
    ConfirmModalState ConfirmModal{};
    bool ConfirmWaitRelease = false;
    bool PrevMenuX = false;
    bool PrevMenuY = false;
    bool PrevMenuR = false;
    bool CopyQuickModalOpen = false;
    int CopyQuickModalCursor = 1; // target slot 1..4
    bool CopyQuickModalWaitRelease = false;
    bool CopyQuickModalPrevUp = false;
    bool CopyQuickModalPrevDown = false;
    bool CopyQuickModalPrevA = false;
    bool CopyQuickModalPrevB = false;
    bool PrevQuickSaveCombo = false;
    bool PrevQuickLoadCombo = false;
    bool PrevSavestateL3 = false;
    bool SavestateShortcutArmed = false;
    bool SavestateShortcutSuppressActive = false;
    bool SavestateShortcutWaitRelease = false;
    bool CloseWaitButtonRelease = false;
    bool PendingOpenRequest = false;
    std::mutex StatusToastMutex;
    std::string StatusToastText;
    std::chrono::steady_clock::time_point StatusToastStartedAt{};
    std::chrono::steady_clock::time_point StatusToastExpiresAt{};
    float ShortcutHintBottomLeftStack = 0.0F;
    std::vector<GameLanguage> AvailableLanguages;
    std::string ActiveBootLanguageCode = "en";
    std::string ActiveBootLanguageLabel = "English";
    bool PauseGame = true;
    bool MiiEditorRequested = false;
    int MiiEditorPendingFrames = 0;
    double GpuMs = 0.0;
    std::chrono::steady_clock::time_point LastSample{};
    GameFonts Fonts;
    // The lower-screen regions the title overlay asked for in its last Draw.
    std::array<StarboardCtr::TitleOverlayScreenRegion, StarboardCtr::TitleOverlayCanvas::kMaxScreenRegions>
        TitleOverlayRegions{};
    size_t TitleOverlayRegionCount = 0U;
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
    state.LogLines.push_back(
        std::string(kind == SavestateRequestKind::Save ? "savestate_save=slot_"
                                                       : "savestate_load=slot_") +
        std::to_string(slot));
}

bool CopyQuickSavestateToSlot(State& state, int targetSlot) {
    if (state.Savestates == nullptr || targetSlot < 1 || targetSlot >= kSavestateSlotCount) {
        return false;
    }
    (void)Sm3dlNativeGame::JoinPendingAsyncSavestate();
    const auto srcPath = SavestateSlotPath(*state.Savestates, 0);
    const auto dstPath = SavestateSlotPath(*state.Savestates, targetSlot);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(srcPath, ec) || ec) {
        SetStatusToast(state, "Quick slot is empty", 2.4F);
        return false;
    }
    if (!dstPath.parent_path().empty()) {
        std::filesystem::create_directories(dstPath.parent_path(), ec);
    }
    auto tmpPath = dstPath;
    tmpPath += ".copy-tmp";
    std::filesystem::remove(tmpPath, ec);
    ec.clear();
    std::filesystem::copy_file(srcPath, tmpPath, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
        std::filesystem::remove(tmpPath, ec);
        SetStatusToast(state, "Could not copy Quick save", 2.6F);
        return false;
    }
    std::filesystem::rename(tmpPath, dstPath, ec);
    if (ec) {
        std::error_code rmEc;
        std::filesystem::remove(dstPath, rmEc);
        ec.clear();
        std::filesystem::rename(tmpPath, dstPath, ec);
    }
    if (ec) {
        std::error_code rmEc;
        std::filesystem::remove(tmpPath, rmEc);
        SetStatusToast(state, "Could not copy Quick save", 2.6F);
        return false;
    }
    Sm3dlNativeGame::ClearHotSavestateCache();
    RefreshSavestateSlotCache(state);
    StarboardCtr::HdRumble::TriggerPreset(
        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.85F, 0.85F, true);
    SetStatusToast(state,
                   std::string("Copied Quick to ") + kSavestateSlotLabels[static_cast<size_t>(targetSlot)],
                   2.6F);
    state.LogLines.push_back("savestate_copy_quick=slot_" + std::to_string(targetSlot));
    return true;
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

void SetButtonMapFeedback(State& state, std::string message, bool showCornerToast = true) {
    state.ButtonMapFeedbackText = message;
    state.ButtonMapFeedbackExpiresAt =
        std::chrono::steady_clock::now() +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<float>(kButtonMapFeedbackDurationSeconds));
    if (showCornerToast && !message.empty()) {
        SetStatusToast(state, std::move(message), 2.4F);
    }
}

void CommitCapturedGamepadButton(State& state, NativeGamepadButton captured) {
    if (state.ControlConfig == nullptr || captured == NativeGamepadButton::None) return;
    size_t targetIdx = kButtonMapEntryCount;
    for (size_t i = 0U; i < kButtonMapEntryCount; ++i) {
        if (kButtonMapEntries[i].Action == state.ButtonMapCaptureAction) {
            targetIdx = i;
            break;
        }
    }
    if (targetIdx >= kButtonMapEntryCount) return;

    auto cfg = state.ControlConfig->Snapshot().Config;
    auto mapped = ExtractMappedButtons(cfg);
    if (mapped[targetIdx] == captured) {
        SetButtonMapFeedback(state,
                             std::string(ButtonMapActionLabel(targetIdx)) + " already uses " +
                                 SwitchGamepadButtonLabel(captured),
                             false);
        return;
    }
    const auto swappedWith = RebindWithAutoSwap(mapped, targetIdx, captured, NativeGamepadButton::None);
    WriteMappedButtons(cfg, mapped);
    cfg.Profile = NativeControlProfile::Custom;
    (void)ApplyControlConfig(state, cfg, "button_mapping");
    if (const auto detected = DetectActiveButtonMappingPreset(cfg); detected.has_value()) {
        state.ButtonMapPresetCursor = static_cast<int>(*detected);
    }
    StarboardCtr::HdRumble::TriggerPreset(
        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.75F, 0.75F, true);
    std::string feedback = std::string("Bound ") + ButtonMapActionLabel(targetIdx) + " -> " +
                           SwitchGamepadButtonLabel(captured);
    if (swappedWith.has_value() && *swappedWith < kButtonMapEntryCount) {
        feedback += std::string(" (swapped with ") + ButtonMapActionLabel(*swappedWith) + ")";
    }
    SetButtonMapFeedback(state, std::move(feedback));
    state.LogLines.push_back(
        std::string("button_map_") + NativeControlActionName(state.ButtonMapCaptureAction) +
        "=" + NativeGamepadButtonName(captured));
}

void ApplyButtonMappingPreset(State& state, ButtonMappingPreset preset, bool showResetWord = false) {
    if (state.ControlConfig == nullptr) return;
    auto cfg = state.ControlConfig->Snapshot().Config;
    WriteMappedButtons(cfg, PresetGamepadButtons(preset));
    cfg.Profile = NativeControlProfile::Custom;
    (void)ApplyControlConfig(state, cfg, "button_mapping_preset");
    state.ButtonMapPresetCursor = static_cast<int>(preset);
    StarboardCtr::HdRumble::TriggerPreset(
        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.80F, 0.80F, true);
    const char* presetLabel = ButtonMappingPresetLabelForSlug(
        preset, StarboardCtr::GetTitleHooks().Identity.Slug);
    const std::string msg = showResetWord
                                ? std::string("Button mapping reset")
                                : (std::string("Preset: ") + presetLabel);
    SetButtonMapFeedback(state, msg);
    state.LogLines.push_back(
        showResetWord ? std::string("button_mapping=reset")
                      : (std::string("button_mapping_preset=") + presetLabel));
}

void ResetSingleButtonBinding(State& state, size_t entryIdx) {
    if (state.ControlConfig == nullptr || entryIdx >= kButtonMapEntryCount) return;
    const auto defaults = PresetGamepadButtons(DefaultTitleButtonMappingPreset());
    const NativeGamepadButton defBtn = defaults[entryIdx];
    auto cfg = state.ControlConfig->Snapshot().Config;
    auto mapped = ExtractMappedButtons(cfg);
    if (mapped[entryIdx] == defBtn) {
        SetButtonMapFeedback(state,
                             std::string(ButtonMapActionLabel(entryIdx)) + " is already default",
                             false);
        return;
    }
    const auto swappedWith = RebindWithAutoSwap(mapped, entryIdx, defBtn, NativeGamepadButton::None);
    WriteMappedButtons(cfg, mapped);
    cfg.Profile = NativeControlProfile::Custom;
    (void)ApplyControlConfig(state, cfg, "button_mapping_reset_one");
    if (const auto detected = DetectActiveButtonMappingPreset(cfg); detected.has_value()) {
        state.ButtonMapPresetCursor = static_cast<int>(*detected);
    }
    StarboardCtr::HdRumble::TriggerPreset(
        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.75F, 0.75F, true);
    std::string msg = std::string("Reset ") + ButtonMapActionLabel(entryIdx) + " -> " +
                      SwitchGamepadButtonLabel(defBtn);
    if (swappedWith.has_value() && *swappedWith < kButtonMapEntryCount) {
        msg += std::string(" (swapped with ") + ButtonMapActionLabel(*swappedWith) + ")";
    }
    SetButtonMapFeedback(state, std::move(msg));
    state.LogLines.push_back(
        std::string("button_map_reset=") + NativeControlActionName(kButtonMapEntries[entryIdx].Action));
}

void PollBindingCaptureState(State& state, bool completedOrCancelledHint) {
    if (!state.ButtonMapCapturing || state.ButtonMapPendingB) return;
    if (state.ControlConfig == nullptr) {
        state.ButtonMapCapturing = false;
        state.ButtonMapPendingB = false;
        state.ButtonMapWaitRelease = true;
        return;
    }
    using Phase = ThreeDsRecomp::Input::BindingCapturePhase;
    const auto snap = state.ControlConfig->BindingCaptureStatus();
    if (snap.Phase == Phase::Complete) {
        const NativeGamepadButton captured = snap.Binding.Gamepad;
        state.ControlConfig->CancelBindingCapture();
        if (captured == NativeGamepadButton::B) {
            // Disambiguate tap B (bind B) vs hold B (cancel capture).
            state.ButtonMapPendingB = true;
            state.ButtonMapPendingBHoldSec = 0.0;
            return;
        }
        if (captured != NativeGamepadButton::None) {
            CommitCapturedGamepadButton(state, captured);
        }
        state.ButtonMapCapturing = false;
        state.ButtonMapPendingB = false;
        state.ButtonMapWaitRelease = true;
        return;
    }
    if (snap.Phase == Phase::Cancelled || snap.Phase == Phase::Idle) {
        state.ButtonMapCapturing = false;
        state.ButtonMapPendingB = false;
        state.ButtonMapWaitRelease = true;
        return;
    }
    const float elapsed =
        std::chrono::duration<float>(std::chrono::steady_clock::now() - state.ButtonMapCaptureStartedAt).count();
    if (elapsed >= kButtonMapCaptureTimeoutSeconds || completedOrCancelledHint) {
        state.ControlConfig->CancelBindingCapture();
        state.ButtonMapCapturing = false;
        state.ButtonMapPendingB = false;
        state.ButtonMapWaitRelease = true;
        SetButtonMapFeedback(state, "Rebind cancelled", false);
    }
}

bool HasTexturePacksInstalled(
    const std::vector<Sm3dl::Renderer::AzaharDiscoveredTexturePack>& packs) noexcept {
#if defined(__SWITCH__)
    return Fast::Deko3d::HasInstalledTexturePack() || !packs.empty();
#else
    return !packs.empty();
#endif
}

std::string FormatTexturePackMetaLine(const Sm3dl::Renderer::AzaharDiscoveredTexturePack& entry) {
    std::string meta;
    if (!entry.Author.empty()) {
        meta += "by ";
        meta += entry.Author;
    }
    if (!entry.Version.empty()) {
        if (!meta.empty()) meta += "  ";
        const char first = entry.Version.front();
        if (first != 'v' && first != 'V') {
            meta.push_back('v');
        }
        meta += entry.Version;
    }
    if (entry.TextureCount > 0U) {
        if (!meta.empty()) meta += "  -  ";
        meta += std::to_string(entry.TextureCount);
        meta += (entry.TextureCount == 1U ? " texture" : " textures");
    }
    if (!entry.UseNewHash) {
        if (meta.empty()) {
            meta = "Legacy hash";
        } else {
            meta += " (Legacy)";
        }
    }
    if (meta.empty()) {
        meta = entry.Id;
    }
    return meta;
}

constexpr int kTexturePackWriteQuietFrames = 45;

void FlushPendingTexturePackFile(State& state) {
    if (!state.PendingTexturePackFile.has_value()) return;
    if (!state.ConfigDirectory.empty()) {
        WriteSettingFile(state.ConfigDirectory + "texture_packs", *state.PendingTexturePackFile);
    }
    state.PendingTexturePackFile.reset();
    state.PendingTexturePackFileFrames = 0;
    state.LogLines.push_back("texture_packs_written=1");
}

void TickPendingTexturePackFile(State& state) {
    if (!state.PendingTexturePackFile.has_value()) return;
    if (state.PendingTexturePackFileFrames > 0) --state.PendingTexturePackFileFrames;
    if (state.PendingTexturePackFileFrames == 0 || !state.TexPackOpen) FlushPendingTexturePackFile(state);
}

void SaveAndApplyTexturePackPreferences(State& state) {
    std::vector<Sm3dl::Renderer::AzaharTexturePackPreference> prefs;
    prefs.reserve(state.TexPackItems.size());
    std::string summary;
    for (size_t i = 0U; i < state.TexPackItems.size(); ++i) {
        const auto& item = state.TexPackItems[i];
        prefs.push_back({item.Id, item.Enabled});
        if (i > 0U) summary.push_back(',');
        summary.push_back(item.Enabled ? '+' : '-');
        summary += item.Id;
    }
    Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetPackPreferences(prefs);
    if (!state.ConfigDirectory.empty()) {
        const std::string serialized = Sm3dl::Renderer::SerializeTexturePackPreferences(prefs);
        state.PendingTexturePackFile = serialized.empty() ? std::nullopt : std::optional<std::string>(serialized);
        state.PendingTexturePackFileFrames = kTexturePackWriteQuietFrames;
    }
    BumpLiveDisplayRevision(state);
    StarboardCtr::HdRumble::TriggerPreset(
        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.75F, 0.75F, true);
    state.LogLines.push_back("texture_packs_updated=" + summary);
}

void ResetTexturePackPreferences(State& state, bool updateSubscreenState) {
    state.PendingTexturePackFile.reset();
    state.PendingTexturePackFileFrames = 0;
    if (!state.ConfigDirectory.empty()) {
        WriteSettingFile(state.ConfigDirectory + "texture_packs", std::nullopt);
    }
    Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetPackPreferences({});
    BumpLiveDisplayRevision(state);
    if (updateSubscreenState) {
        std::vector<std::pair<std::string, float>> prevToggleById;
        prevToggleById.reserve(state.TexPackItems.size());
        for (size_t i = 0U; i < state.TexPackItems.size(); ++i) {
            const float pos = (i < state.TexPackTogglePos.size())
                                  ? state.TexPackTogglePos[i]
                                  : (state.TexPackItems[i].Enabled ? 1.0F : 0.0F);
            prevToggleById.emplace_back(state.TexPackItems[i].Id, pos);
            state.TexPackItems[i].Enabled = true;
        }
        std::sort(state.TexPackItems.begin(), state.TexPackItems.end(),
                  [](const Sm3dl::Renderer::AzaharDiscoveredTexturePack& a,
                     const Sm3dl::Renderer::AzaharDiscoveredTexturePack& b) {
                      return a.Id < b.Id;
                  });
        state.TexPackTogglePos.resize(state.TexPackItems.size());
        for (size_t i = 0U; i < state.TexPackItems.size(); ++i) {
            float pos = 1.0F;
            for (const auto& kv : prevToggleById) {
                if (kv.first == state.TexPackItems[i].Id) {
                    pos = kv.second;
                    break;
                }
            }
            state.TexPackTogglePos[i] = pos;
        }
        state.TexPackSelected = 0;
        state.TexPackScroll = 0;
        state.TexPackGrabbed = false;
        state.TexPackPreGrabOrder.clear();
        StarboardCtr::HdRumble::TriggerPreset(
            StarboardCtr::HdRumblePreset::SettingsConfirm, 0.80F, 0.80F, true);
        SetStatusToast(state, "Texture packs reset", 2.4F);
        state.LogLines.push_back("texture_packs_updated=reset");
    }
}

void OpenTexturePacksScreen(State& state,
                            std::vector<Sm3dl::Renderer::AzaharDiscoveredTexturePack> packs) {
    state.TexPackItems = std::move(packs);
    state.TexPackTogglePos.resize(state.TexPackItems.size());
    for (size_t i = 0U; i < state.TexPackItems.size(); ++i) {
        state.TexPackTogglePos[i] = state.TexPackItems[i].Enabled ? 1.0F : 0.0F;
    }
    state.TexPackSelected = 0;
    state.TexPackScroll = 0;
    state.TexPackOpen = true;
    state.TexPackWaitRelease = true;
    state.TexPackGrabbed = false;
    state.TexPackPreGrabSelected = 0;
    state.TexPackPreGrabOrder.clear();
    state.TexPackPrevA = true;
    state.TexPackPrevB = false;
    state.TexPackPrevX = false;
    state.TexPackPrevY = false;
    state.TexPackPrevL = false;
    state.TexPackPrevR = false;
    state.TexPackPrevLeft = false;
    state.TexPackPrevRight = false;
    state.TexPackMoveDir = 0;
    state.TexPackMoveSeconds = 0.0;
    state.TexPackMoveRepeats = 0;
    state.LogLines.push_back("texture_packs=open");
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
        row.Label = "Texture packs";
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
        // Hide in-game HUD during gameplay (default off; shown when paused).
        const auto text = ReadSetting("hide_hud", "SM3DL_HIDE_HUD");
        const bool on = text.has_value() && !IsExplicitOff(text);
        Row row = OnOff("hide_hud", "Hide HUD", Applies::Now, on, 0U);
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
        shortcutsRow.Label = "Quick slot shortcuts";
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
        // handheld (config/hud_scale_handheld) and docked
        // (config/hud_scale_docked) with fallback to legacy config/hud_scale.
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
        // A title that draws a map of its own (a native overlay) and gives no
        // crop for the corner picture has no use for the row: the corner
        // picture would sit over that map. The layout stays at the default.
        const auto& hooks = StarboardCtr::GetTitleHooks();
        const auto styleProfile = hooks.SelectProfile != nullptr
                                      ? hooks.SelectProfile(std::nullopt)
                                      : SelectCtrTitleProfile(std::nullopt);
        const bool nativeHud = styleProfile.HasLowerHudRegions();
        const bool nativeMapOnly = hooks.NativeOverlay.Enabled() && !styleProfile.CornerMinimap.HasCrop();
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
        if (!nativeMapOnly) {
            rows.push_back(std::move(row));
        }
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
#if defined(__SWITCH__)
            // Migrate legacy v0.2.0 "1" (Low) configs back to Balanced (1) since
            // this row is hidden from Settings; explicit "2" remains opt-in.
            value = first == '0' ? 0 : first == '2' ? 2 : 1;
#else
            value = first == 'h' || first == 'H' ? 1 : first == '0' ? 0 : 2;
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
        // (48 kHz). Shorter (2880 frames = 60 ms) is the default on Switch;
        // normal (4800 frames = 100 ms) adds extra headroom for slow cards.
        Row row;
        row.Key = row.File = "audio_target_frames";
        row.Label = "Sound delay";
        row.When = Applies::Now;
        row.Values = {{"Normal", std::string("4800"), 0U}, {"Shorter", std::nullopt, 0U},
                      {"Shortest", std::string("1920"), 0U}};
        const auto text = ReadSetting("audio_target_frames", "SM3DL_AUDIO_TARGET_FRAMES");
        int value = 1;
        if (text.has_value()) {
            const long frames = std::strtol(text->c_str(), nullptr, 10);
            if (frames >= 512 && frames <= 2200) value = 2;
            else if (frames > 3600) value = 0;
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
    {
        Row dynResRow = OnOff("dynamic_resolution", "Lower resolution when slow", Applies::NextStart,
                              ReadSetting("dynamic_resolution", "SM3DL_DYNAMIC_RESOLUTION").has_value(), 0U,
                              std::nullopt, std::string());
        dynResRow.Hidden = true;
        rows.push_back(std::move(dynResRow));
    }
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
    {
        Row row;
        row.Key = "reset_all_settings";
        row.File.clear();
        row.Label = "Reset all settings";
        row.When = Applies::Now;
        row.Values = {{"Reset", std::nullopt, 0U}};
        row.Resettable = false;
        rows.push_back(std::move(row));
    }
    // Categorised player-facing menu: Display, optional Appearance, Controls,
    // Camera, Audio, optional Cheats, Save states, System, plus any custom
    // per-title categories. Every remaining developer/A-B row sits under
    // Advanced (hidden unless config/settings_menu_all is present).
    const auto& titleHooks = StarboardCtr::GetTitleHooks();
    std::vector<TitleRowPlacement> titleRows =
        AppendTitleHookRows(rows, titleHooks, [](const char* file, const char* env) {
            return ReadSetting(file, env);
        });
    const bool native60 = titleHooks.Native60Hz;
    const bool hasRumble = !titleHooks.DspHaptics.empty();
    const bool showMii = titleHooks.ShowMiiSettings && titleHooks.ShowSystemMiiSettings;
    const auto profile = titleHooks.SelectProfile != nullptr
                             ? titleHooks.SelectProfile(std::nullopt)
                             : SelectCtrTitleProfile(std::nullopt);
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
    }
    placements.push_back({"fxaa", "Display", "Soften jagged 3D edges"});
    placements.push_back({"distance_fog", "Display", "Show in-game distance fog"});
    placements.push_back({"ui_upscale", "Display", "Sharpen 2D menus and HUD artwork"});
    placements.push_back({"hd_textures", "Display", ""});
    if (hasHudOverlay) {
        placements.push_back({"hud_overlay", "Display", "Relocate floating HUD elements onto the wide screen"});
    }
    if (singleScreen || hasHudOverlay) {
        placements.push_back({"hud_scale", "Display", "Adjust on-screen HUD size"});
    }
    placements.push_back({"hide_hud", "Display",
                          singleScreen ? "Hide course and world map HUD (shown when paused)"
                                       : "Hide in-game HUD during gameplay"});
    const bool nativeMapOnly = titleHooks.NativeOverlay.Enabled() && !profile.CornerMinimap.HasCrop();
    if (!nativeMapOnly && (native60 || (!singleScreen && profile.BottomScreenCenteredOverlay))) {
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
    if (singleScreen) {
        placements.push_back({"button_hints", "Controls", "Show Switch button icons on HUD shortcuts"});
    }
    placements.push_back({"fps60_lead", "Controls", "Low cuts 1 frame of 60 FPS input delay"});
    pushTitleRowsForCategory("Controls");

    // --- Camera (automatically omitted if a title has no visible camera/motion rows) ---
    if (singleScreen) {
        placements.push_back({"camera_zoom", "Camera", "Adjust how far back the camera sits"});
        placements.push_back({"invert_camera", "Camera", "Flip the right-stick camera axes"});
    }
    placements.push_back({"motion_controls", "Camera", "Use motion controls for aiming"});
    placements.push_back({"gyro_sensitivity", "Camera", "Adjust motion aiming speed"});
    placements.push_back({"invert_gyro", "Camera", "Flip the motion aiming axes"});
    pushTitleRowsForCategory("Camera");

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
                          "Hold L3 + L to overwrite Quick slot, L3 + R to load Quick slot"});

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
    placements.push_back({"reset_all_settings", "System",
                          "Reset every setting across all tabs to defaults"});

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
    // config/menu_system_font containing 0 forces the game's font; 1 forces
    // the Switch system font. When absent, follow the title theme preference.
    const auto& hooks = StarboardCtr::GetTitleHooks();
    bool wanted = !hooks.MenuTheme.PreferGameBodyFont;
    const auto& titleId = hooks.Identity;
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
    if (wanted && data.empty()) {
        if (std::FILE* file = std::fopen(titleId.SwitchConfigPath("menu_font.ttf").c_str(), "rb")) {
            unsigned char buffer[16384];
            size_t got = 0;
            while ((got = std::fread(buffer, 1, sizeof(buffer), file)) > 0) data.insert(data.end(), buffer, buffer + got);
            std::fclose(file);
            if (!data.empty()) source = "config/menu_font.ttf";
        }
    }
#else
    bool wanted = !StarboardCtr::GetTitleHooks().MenuTheme.PreferGameBodyFont;
    const char* wantedText = std::getenv("SM3DL_MENU_SYSTEM_FONT");
    if (wantedText != nullptr && wantedText[0] != '\0') {
        wanted = wantedText[0] != '0';
    }
    if (!wanted) {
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
    fonts.Title = AddGameFont(*title, nullptr,
                              titleFontName.empty() ? "GameTitleFont" : titleFontName.c_str(),
                              pending, fallbackRanges);
    fonts.Text = AddGameFont(*text, small.has_value() ? &*small : nullptr,
                             textFontName.empty() ? "GameTextFont" : textFontName.c_str(),
                             pending, fallbackRanges);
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
    if (row.Key == "hd_textures") {
        const auto packs = Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().DiscoveredPacks();
        if (!HasTexturePacksInstalled(packs)) {
            // Keep the setting untouched until the player installs a texture pack.
            state.TheMenu.OverrideAtStart(row.Key, row.Configured);
            return;
        }
    }
    if (row.Key == "reset_all_settings") {
        state.ConfirmModal.Show(
            ConfirmKind::ResetAll, "Reset all settings",
            "Reset every setting across all tabs to defaults?", "Reset all", true);
        return;
    }
    if (row.Key == "button_mapping") {
        if (state.ControlConfig != nullptr) {
            const auto cfg = state.ControlConfig->Snapshot().Config;
            const auto activePreset = DetectActiveButtonMappingPreset(cfg);
            state.ButtonMapOpen = true;
            state.ButtonMapWaitRelease = true;
            state.ButtonMapPresetFocused = false;
            state.ButtonMapPresetCursor = activePreset.has_value() ? static_cast<int>(*activePreset) : 0;
            state.ButtonMapSelected = 0;
            state.ButtonMapScroll = 0;
            state.ButtonMapCapturing = false;
            state.ButtonMapPendingB = false;
            state.ButtonMapPendingBHoldSec = 0.0;
            state.ButtonMapPrevA = true;
            state.ButtonMapPrevB = false;
            state.ButtonMapPrevX = false;
            state.ButtonMapPrevY = false;
            state.ButtonMapPrevL = false;
            state.ButtonMapPrevR = false;
            state.ButtonMapPrevLeft = false;
            state.ButtonMapPrevRight = false;
            state.ButtonMapPrevMinus = false;
            state.ButtonMapShow3dsDiagram = false;
            state.ButtonMapMoveDir = 0;
            state.ButtonMapMoveSeconds = 0.0;
            state.ButtonMapMoveRepeats = 0;
            state.ButtonMapFeedbackText.clear();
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
            const bool occupied = state.SavestateSlotInfos[static_cast<size_t>(slot)].Occupied;
            if (occupied) {
                const char* slotName = kSavestateSlotLabels[static_cast<size_t>(slot)];
                state.ConfirmModal.Show(
                    ConfirmKind::OverwriteSavestate, "Overwrite save state",
                    std::string("Overwrite ") + slotName + "?", "Overwrite", true,
                    state.TheMenu.Selected(), slot);
            } else {
                QueueInteractiveSavestate(state, SavestateRequestKind::Save, slot);
            }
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
                                         : row.Current == 1 ? 2880
                                                            : 1920);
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

void CycleTexturePackQuality(State& state, int delta) {
    const auto& rows = state.TheMenu.Rows();
    for (size_t i = 0U; i < rows.size(); ++i) {
        if (rows[i].Key != "hd_textures" || rows[i].Values.empty()) continue;
        const int count = static_cast<int>(rows[i].Values.size());
        const int nextMode = (rows[i].Current + delta + count) % count;
        if (nextMode == rows[i].Current) return;
        if (!state.TheMenu.OverrideAtStart("hd_textures", nextMode)) return;
        try {
            Apply(state, Change{i, nextMode});
        } catch (const std::exception& error) {
            std::fprintf(stderr, "SM3DL_SETTINGS_MENU hd_textures quality change failed: %s\n", error.what());
        }
        StarboardCtr::HdRumble::TriggerPreset(
            StarboardCtr::HdRumblePreset::SettingsConfirm, 0.75F, 0.75F, true);
        return;
    }
}

void UpdateTexturePacks(State& state, const Buttons& buttons, double seconds) {
    const int itemCount = static_cast<int>(state.TexPackItems.size());
    if (itemCount <= 0) {
        state.TexPackOpen = false;
        state.TexPackWaitRelease = false;
        state.TexPackGrabbed = false;
        state.TexPackPreGrabOrder.clear();
        return;
    }
    if (state.TexPackWaitRelease) {
        const bool anyDown = buttons.A || buttons.B || buttons.X || buttons.Y ||
                             buttons.L || buttons.R || buttons.ZL || buttons.ZR ||
                             buttons.Up || buttons.Down || buttons.Left || buttons.Right ||
                             buttons.Key;
        if (!anyDown) {
            state.TexPackWaitRelease = false;
        }
        state.TexPackPrevA = buttons.A;
        state.TexPackPrevB = buttons.B;
        state.TexPackPrevX = buttons.X;
        state.TexPackPrevY = buttons.Y;
        state.TexPackPrevL = buttons.L;
        state.TexPackPrevR = buttons.R;
        state.TexPackPrevLeft = buttons.Left;
        state.TexPackPrevRight = buttons.Right;
        state.TexPackMoveDir = 0;
        state.TexPackMoveSeconds = 0.0;
        state.TexPackMoveRepeats = 0;
        return;
    }

    const int dir = buttons.Up == buttons.Down ? 0 : (buttons.Up ? -1 : 1);
    bool moveStep = false;
    if (dir == 0 || dir != state.TexPackMoveDir) {
        state.TexPackMoveSeconds = 0.0;
        state.TexPackMoveRepeats = 0;
        moveStep = (dir != 0);
    } else {
        state.TexPackMoveSeconds += std::min(seconds, 0.25);
        const double due = Menu::kRepeatDelay + Menu::kRepeatPeriod * state.TexPackMoveRepeats;
        if (state.TexPackMoveSeconds >= due - 1.0e-6) {
            ++state.TexPackMoveRepeats;
            moveStep = true;
        }
    }
    state.TexPackMoveDir = dir;

    const bool aEdge = buttons.A && !state.TexPackPrevA;
    const bool bEdge = buttons.B && !state.TexPackPrevB;
    const bool xEdge = buttons.X && !state.TexPackPrevX;
    const bool yEdge = buttons.Y && !state.TexPackPrevY;
    const bool lEdge = buttons.L && !state.TexPackPrevL;
    const bool rEdge = buttons.R && !state.TexPackPrevR;
    const bool leftEdge = buttons.Left && !state.TexPackPrevLeft;
    const bool rightEdge = buttons.Right && !state.TexPackPrevRight;
    state.TexPackPrevA = buttons.A;
    state.TexPackPrevB = buttons.B;
    state.TexPackPrevX = buttons.X;
    state.TexPackPrevY = buttons.Y;
    state.TexPackPrevL = buttons.L;
    state.TexPackPrevR = buttons.R;
    state.TexPackPrevLeft = buttons.Left;
    state.TexPackPrevRight = buttons.Right;

    state.TexPackSelected = std::clamp(state.TexPackSelected, 0, itemCount - 1);

    if (state.TexPackGrabbed) {
        if (bEdge || buttons.Key) {
            if (!state.TexPackPreGrabOrder.empty()) {
                state.TexPackItems = state.TexPackPreGrabOrder;
                state.TexPackSelected = std::clamp(
                    state.TexPackPreGrabSelected, 0,
                    std::max(0, static_cast<int>(state.TexPackItems.size()) - 1));
                state.TexPackTogglePos.resize(state.TexPackItems.size());
                for (size_t i = 0U; i < state.TexPackItems.size(); ++i) {
                    state.TexPackTogglePos[i] = state.TexPackItems[i].Enabled ? 1.0F : 0.0F;
                }
            }
            state.TexPackGrabbed = false;
            state.TexPackPreGrabOrder.clear();
        } else if (aEdge || yEdge) {
            const bool orderChanged = (state.TexPackItems != state.TexPackPreGrabOrder);
            state.TexPackGrabbed = false;
            state.TexPackPreGrabOrder.clear();
            if (orderChanged) {
                SaveAndApplyTexturePackPreferences(state);
                SetStatusToast(state, "Texture pack order updated", 2.4F);
            } else {
                StarboardCtr::HdRumble::TriggerPreset(
                    StarboardCtr::HdRumblePreset::SettingsConfirm, 0.55F, 0.55F, true);
            }
        } else if (moveStep && itemCount > 1) {
            const int target = state.TexPackSelected + dir;
            if (target >= 0 && target < itemCount) {
                const size_t cur = static_cast<size_t>(state.TexPackSelected);
                const size_t dst = static_cast<size_t>(target);
                std::swap(state.TexPackItems[cur], state.TexPackItems[dst]);
                if (state.TexPackTogglePos.size() == state.TexPackItems.size()) {
                    std::swap(state.TexPackTogglePos[cur], state.TexPackTogglePos[dst]);
                }
                state.TexPackSelected = target;
                StarboardCtr::HdRumble::TriggerPreset(
                    StarboardCtr::HdRumblePreset::SettingsConfirm, 0.38F, 0.38F, true);
            }
        }
        return;
    }

    if (bEdge || buttons.Key) {
        state.TexPackOpen = false;
        state.TexPackWaitRelease = true;
        state.TexPackGrabbed = false;
        state.TexPackPreGrabOrder.clear();
        state.PrevMenuHdTexturesA = true;
        state.LogLines.push_back("texture_packs=close");
        FlushPendingTexturePackFile(state);
    } else if (lEdge || rEdge || leftEdge || rightEdge) {
        CycleTexturePackQuality(state, (rEdge || rightEdge) ? 1 : -1);
    } else if (xEdge) {
        bool anyDisabled = false;
        for (const auto& item : state.TexPackItems) {
            if (!item.Enabled) {
                anyDisabled = true;
                break;
            }
        }
        if (itemCount >= 2 || anyDisabled) {
            ResetTexturePackPreferences(state, true);
        }
    } else if (yEdge && itemCount >= 2) {
        state.TexPackGrabbed = true;
        state.TexPackPreGrabOrder = state.TexPackItems;
        state.TexPackPreGrabSelected = state.TexPackSelected;
        StarboardCtr::HdRumble::TriggerPreset(
            StarboardCtr::HdRumblePreset::SettingsConfirm, 0.45F, 0.45F, true);
    } else if (moveStep && itemCount > 1) {
        state.TexPackSelected =
            (state.TexPackSelected + (dir > 0 ? 1 : (itemCount - 1))) % itemCount;
    } else if (aEdge) {
        const size_t idx = static_cast<size_t>(state.TexPackSelected);
        state.TexPackItems[idx].Enabled = !state.TexPackItems[idx].Enabled;
        SaveAndApplyTexturePackPreferences(state);
    }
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
    if (label != nullptr && (label[0] == '-' || label[0] == '+') && label[1] == '\0') {
        const float arm = r * 0.46F;
        const float thick = std::max(1.8F, r * 0.22F);
        list->AddRectFilled(ImVec2(centre.x - arm, centre.y - thick * 0.5F),
                            ImVec2(centre.x + arm, centre.y + thick * 0.5F), ink, thick * 0.35F);
        if (label[0] == '+') {
            list->AddRectFilled(ImVec2(centre.x - thick * 0.5F, centre.y - arm),
                                ImVec2(centre.x + thick * 0.5F, centre.y + arm), ink, thick * 0.35F);
        }
        return;
    }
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

void DrawVerticalStepBadge(ImDrawList* list, ImVec2 centre, float iconSize,
                           ImU32 bg = IM_COL32(255, 255, 255, 255), ImU32 ink = IM_COL32(36, 30, 24, 255)) {
    const float halfH = iconSize * 0.46F;
    const float halfW = iconSize * 0.56F;
    const float stroke = std::max(1.5F, iconSize * 0.075F);
    const ImVec2 bMin(std::round(centre.x - halfW), std::round(centre.y - halfH));
    const ImVec2 bMax(std::round(centre.x + halfW), std::round(centre.y + halfH));
    const float dropY = std::max(1.0F, iconSize * 0.06F);
    list->AddRectFilled(ImVec2(bMin.x, bMin.y + dropY), ImVec2(bMax.x, bMax.y + dropY), IM_COL32(0, 0, 0, 56), halfH);
    list->AddRectFilled(bMin, bMax, bg, halfH);
    list->AddRect(bMin, bMax, ink, halfH, 0, stroke);
    const float chevW = iconSize * 0.34F;
    const float chevH = chevW * 0.64F;
    const float chevOffset = iconSize * 0.06F;
    const float uy = centre.y - chevOffset;
    list->AddTriangleFilled(ImVec2(centre.x, uy - chevH),
                            ImVec2(centre.x - chevW * 0.5F, uy),
                            ImVec2(centre.x + chevW * 0.5F, uy), ink);
    const float dy = centre.y + chevOffset;
    list->AddTriangleFilled(ImVec2(centre.x, dy + chevH),
                            ImVec2(centre.x - chevW * 0.5F, dy),
                            ImVec2(centre.x + chevW * 0.5F, dy), ink);
}

float WideCapBadgeWidth(const GameFonts& fonts, float iconSize, const char* label) {
    const float glyphSize = iconSize * 0.54F;
    const float glyphWidth = TextWidth(BodyFont(fonts, glyphSize), glyphSize, label);
    return std::round(std::max(iconSize * 1.38F, glyphWidth + iconSize * 0.56F));
}

void DrawWideCapBadge(ImDrawList* list, const GameFonts& fonts, ImVec2 centre, float iconSize, const char* label,
                      ImU32 bg = IM_COL32(255, 255, 255, 255), ImU32 ink = IM_COL32(36, 30, 24, 255)) {
    const float halfH = iconSize * 0.46F;
    const float halfW = WideCapBadgeWidth(fonts, iconSize, label) * 0.5F;
    const float stroke = std::max(1.5F, iconSize * 0.075F);
    const ImVec2 bMin(std::round(centre.x - halfW), std::round(centre.y - halfH));
    const ImVec2 bMax(std::round(centre.x + halfW), std::round(centre.y + halfH));
    const float dropY = std::max(1.0F, iconSize * 0.06F);
    list->AddRectFilled(ImVec2(bMin.x, bMin.y + dropY), ImVec2(bMax.x, bMax.y + dropY), IM_COL32(0, 0, 0, 56), halfH);
    list->AddRectFilled(bMin, bMax, bg, halfH);
    list->AddRect(bMin, bMax, ink, halfH, 0, stroke);
    const float glyphSize = iconSize * 0.54F;
    const float glyphWidth = TextWidth(BodyFont(fonts, glyphSize), glyphSize, label);
    DrawBodyText(list, fonts, glyphSize,
                 ImVec2(std::round(centre.x - glyphWidth * 0.5F), std::round(centre.y - glyphSize * 0.51F)), ink,
                 label);
}

// Geometric vector category icons drawn crisply via ImDrawList (zero textures).
void DrawCategoryIcon(ImDrawList* list, const std::string& category, ImVec2 c, float size, ImU32 colour) {
    const float s = size * 0.5F;
    const float stroke = std::max(1.6F, std::round(size * 0.105F));
    // A title's own icon for the category, from its paths.
    if (const auto* style = StarboardCtr::FindTitleSettingCategoryStyle(StarboardCtr::GetTitleHooks().Settings,
                                                                        category);
        style != nullptr && !style->Icon.empty()) {
        for (const StarboardCtr::TitleIconPath& path : style->Icon) {
            list->PathClear();
            for (size_t i = 0U; i + 1U < path.Points.size(); i += 2U) {
                list->PathLineTo(ImVec2(c.x + path.Points[i] * s, c.y + path.Points[i + 1U] * s));
            }
            if (path.Filled) {
                list->PathFillConvex(colour);
            } else {
                list->PathStroke(colour, path.Closed ? ImDrawFlags_Closed : 0, stroke);
            }
        }
        return;
    }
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
    if (category == "Camera") {
        // Crisp camera body with top viewfinder bump and centered lens ring.
        const ImVec2 bodyMin(std::round(c.x - s * 0.90F), std::round(c.y - s * 0.44F));
        const ImVec2 bodyMax(std::round(c.x + s * 0.90F), std::round(c.y + s * 0.68F));
        list->AddRect(bodyMin, bodyMax, colour, std::max(2.0F, size * 0.12F), 0, stroke);
        const ImVec2 bumpPts[4] = {
            ImVec2(std::round(c.x - s * 0.42F), bodyMin.y),
            ImVec2(std::round(c.x - s * 0.26F), std::round(c.y - s * 0.74F)),
            ImVec2(std::round(c.x + s * 0.26F), std::round(c.y - s * 0.74F)),
            ImVec2(std::round(c.x + s * 0.42F), bodyMin.y),
        };
        list->AddPolyline(bumpPts, 4, colour, 0, stroke);
        const float lensY = (bodyMin.y + bodyMax.y) * 0.5F;
        list->AddCircle(ImVec2(std::round(c.x), std::round(lensY)), std::max(2.6F, s * 0.34F), colour, 18, stroke);
        list->AddCircleFilled(ImVec2(std::round(c.x + s * 0.56F), std::round(bodyMin.y + (bodyMax.y - bodyMin.y) * 0.28F)),
                              std::max(1.2F, s * 0.10F), colour, 10);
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

enum class ControllerDiagramStyle : uint8_t {
    SwitchPro = 0,
    SwitchHandheld = 1,
    SwitchJoyCon = 2,
    Nintendo3ds = 3,
};

ControllerDiagramStyle DetectConnectedSwitchControllerStyle() noexcept {
#if defined(__SWITCH__)
    if ((hidGetNpadStyleSet(HidNpadIdType_No1) & HidNpadStyleTag_NpadFullKey) != 0U) {
        HidNpadFullKeyState st{};
        if (hidGetNpadStatesFullKey(HidNpadIdType_No1, &st, 1U) > 0U &&
            (st.attributes & static_cast<u32>(HidNpadAttribute_IsConnected)) != 0U) {
            return ControllerDiagramStyle::SwitchPro;
        }
    }
    if ((hidGetNpadStyleSet(HidNpadIdType_No1) & HidNpadStyleTag_NpadJoyDual) != 0U) {
        HidNpadJoyDualState st{};
        constexpr u32 kJoyDualConnectedMask =
            static_cast<u32>(HidNpadAttribute_IsConnected) |
            static_cast<u32>(HidNpadAttribute_IsLeftConnected) |
            static_cast<u32>(HidNpadAttribute_IsRightConnected);
        if (hidGetNpadStatesJoyDual(HidNpadIdType_No1, &st, 1U) > 0U &&
            (st.attributes & kJoyDualConnectedMask) != 0U) {
            return ControllerDiagramStyle::SwitchJoyCon;
        }
    }
    if ((hidGetNpadStyleSet(HidNpadIdType_Handheld) & HidNpadStyleTag_NpadHandheld) != 0U) {
        HidNpadHandheldState st{};
        if (hidGetNpadStatesHandheld(HidNpadIdType_Handheld, &st, 1U) > 0U &&
            (st.attributes & static_cast<u32>(HidNpadAttribute_IsConnected)) != 0U) {
            return ControllerDiagramStyle::SwitchHandheld;
        }
    }
    if (appletGetOperationMode() == AppletOperationMode_Handheld) {
        return ControllerDiagramStyle::SwitchHandheld;
    }
    return ControllerDiagramStyle::SwitchPro;
#else
    return ControllerDiagramStyle::SwitchPro;
#endif
}

const char* ControllerDiagramStyleLabel(ControllerDiagramStyle style) noexcept {
    switch (style) {
    case ControllerDiagramStyle::SwitchHandheld: return "Handheld";
    case ControllerDiagramStyle::SwitchJoyCon:   return "Joy-Con";
    case ControllerDiagramStyle::Nintendo3ds:    return "Nintendo 3DS";
    case ControllerDiagramStyle::SwitchPro:
    default:                                     return "Pro Controller";
    }
}

// Draws a resolution-independent controller silhouette (auto-detected Switch
// Pro Controller / Handheld / Dual Joy-Con, or Nintendo 3DS) with glowing
// accent highlights for the selected action and live green highlights for
// physically pressed buttons.
void DrawControllerDiagram(ImDrawList* list,
                           const GameFonts& fonts,
                           ImVec2 areaMin,
                           ImVec2 areaMax,
                           ControllerDiagramStyle style,
                           NativeGamepadButton boundHighlight,
                           std::optional<NativeControlAction> selected3dsAction,
                           const std::array<NativeGamepadButton, kButtonMapEntryCount>& mapped,
                           const Buttons& liveButtons,
                           ImU32 boundCol,
                           ImU32 liveCol,
                           bool capturingPulse) {
    const float availW = std::max(80.0F, (areaMax.x - areaMin.x) * 0.92F);
    const float availH = std::max(60.0F, (areaMax.y - areaMin.y) * 0.88F);
    float aspect = 1.24F;
    if (style == ControllerDiagramStyle::SwitchHandheld) aspect = 1.94F;
    else if (style == ControllerDiagramStyle::SwitchJoyCon) aspect = 1.38F;
    else if (style == ControllerDiagramStyle::Nintendo3ds) aspect = 1.62F;

    const float ctrlW = std::min(availW, availH * aspect);
    const float ctrlH = ctrlW / aspect;
    const float cx = (areaMin.x + areaMax.x) * 0.5F;
    const float cy = (areaMin.y + areaMax.y) * 0.5F + ctrlH * 0.03F;

    const auto pt = [cx, cy, ctrlW, ctrlH](float nx, float ny) -> ImVec2 {
        return ImVec2(std::round(cx + nx * ctrlW), std::round(cy + ny * ctrlH));
    };

    const ImU32 shellShadow = IM_COL32(0, 0, 0, 74);
    const ImU32 shellBody = IM_COL32(36, 42, 54, 255);
    const ImU32 shellInner = IM_COL32(46, 54, 68, 255);
    const ImU32 shellRim = IM_COL32(255, 255, 255, 38);
    const ImU32 screenFrame = IM_COL32(22, 26, 34, 255);
    const ImU32 screenGlass = IM_COL32(30, 38, 52, 255);
    const ImU32 capRestFill = IM_COL32(64, 72, 86, 255);
    const ImU32 capRestRim = IM_COL32(126, 138, 158, 155);
    const ImU32 capRestInk = IM_COL32(228, 236, 248, 238);

    auto resolveStyle = [&](bool isBound, bool isHeld, ImU32& fill, ImU32& rim, ImU32& ink,
                            bool& glow, ImU32& glowCol) {
        glow = isBound || isHeld;
        if (isHeld) {
            fill = liveCol;
            rim = IM_COL32(255, 255, 255, 240);
            ink = ContrastTextOn(liveCol);
            glowCol = liveCol;
        } else if (isBound) {
            const ImU32 col = capturingPulse ? liveCol : boundCol;
            fill = col;
            rim = IM_COL32(255, 255, 255, 232);
            ink = ContrastTextOn(col);
            glowCol = col;
        } else {
            fill = capRestFill;
            rim = capRestRim;
            ink = capRestInk;
            glowCol = 0U;
        }
    };

    auto buttonStyle = [&](NativeGamepadButton btn, ImU32& fill, ImU32& rim, ImU32& ink,
                           bool& glow, ImU32& glowCol) {
        const bool isBound = (btn != NativeGamepadButton::None && btn == boundHighlight);
        const bool isHeld = IsLiveMenuButtonHeld(liveButtons, btn);
        resolveStyle(isBound, isHeld, fill, rim, ink, glow, glowCol);
    };

    auto action3dsStyle = [&](NativeControlAction act, ImU32& fill, ImU32& rim, ImU32& ink,
                              bool& glow, ImU32& glowCol) {
        const bool isBound = selected3dsAction.has_value() && (*selected3dsAction == act);
        bool isHeld = false;
        for (size_t i = 0U; i < kButtonMapEntryCount; ++i) {
            if (kButtonMapEntries[i].Action == act) {
                isHeld = IsLiveMenuButtonHeld(liveButtons, mapped[i]);
                break;
            }
        }
        resolveStyle(isBound, isHeld, fill, rim, ink, glow, glowCol);
    };

    auto drawPill = [&](float nx, float ny, float nw, float nh, float radFrac,
                        ImU32 fill, ImU32 rim, ImU32 ink, bool glow, ImU32 glowCol,
                        const char* label, float lblScale = 0.62F) {
        const float halfW = nw * ctrlW * 0.5F;
        const float halfH = nh * ctrlH * 0.5F;
        const ImVec2 c = pt(nx, ny);
        const ImVec2 bMin(std::round(c.x - halfW), std::round(c.y - halfH));
        const ImVec2 bMax(std::round(c.x + halfW), std::round(c.y + halfH));
        const float rad = std::max(3.0F, (bMax.y - bMin.y) * radFrac);
        if (glow) {
            const float g = std::max(3.0F, ctrlW * 0.015F);
            list->AddRectFilled(ImVec2(bMin.x - g, bMin.y - g), ImVec2(bMax.x + g, bMax.y + g),
                                WithAlpha(glowCol, 88), rad + g);
            list->AddRect(ImVec2(bMin.x - g * 0.5F, bMin.y - g * 0.5F),
                          ImVec2(bMax.x + g * 0.5F, bMax.y + g * 0.5F),
                          WithAlpha(glowCol, 220), rad + g * 0.5F, 0, 1.4F);
        }
        list->AddRectFilled(bMin, bMax, fill, rad);
        list->AddRect(bMin, bMax, rim, rad, 0, glow ? 1.8F : 1.1F);
        if (label != nullptr && label[0] != '\0') {
            float lblSz = std::max(9.0F, std::round((bMax.y - bMin.y) * lblScale));
            const float maxW = std::max(12.0F, (bMax.x - bMin.x) - 6.0F);
            const float rawW = TextWidth(BodyFont(fonts, lblSz), lblSz, label);
            if (rawW > maxW && rawW > 0.0F) {
                lblSz = std::max(8.0F, lblSz * (maxW / rawW));
            }
            const float tw = TextWidth(BodyFont(fonts, lblSz), lblSz, label);
            DrawBodyText(list, fonts, lblSz,
                         ImVec2(std::round((bMin.x + bMax.x - tw) * 0.5F),
                                std::round(c.y - lblSz * 0.50F)),
                         ink, label);
        }
    };

    auto drawPillButton = [&](float nx, float ny, float nw, float nh, float radFrac,
                              NativeGamepadButton btn, const char* label) {
        ImU32 fill = 0U, rim = 0U, ink = 0U, glowCol = 0U;
        bool glow = false;
        buttonStyle(btn, fill, rim, ink, glow, glowCol);
        drawPill(nx, ny, nw, nh, radFrac, fill, rim, ink, glow, glowCol, label);
    };

    auto drawCenterSymbolButton = [&](float nx, float ny, float rFrac,
                                      NativeGamepadButton btn, bool isPlus) {
        ImU32 fill = 0U, rim = 0U, ink = 0U, glowCol = 0U;
        bool glow = false;
        buttonStyle(btn, fill, rim, ink, glow, glowCol);
        const ImVec2 c = pt(nx, ny);
        const float r = std::max(6.0F, ctrlW * rFrac);
        if (glow) {
            list->AddCircleFilled(c, r + std::max(3.0F, ctrlW * 0.015F), WithAlpha(glowCol, 92), 20);
        }
        list->AddCircleFilled(c, r, fill, 20);
        list->AddCircle(c, r, rim, 20, glow ? 1.8F : 1.1F);
        const float arm = r * 0.48F;
        const float thick = std::max(1.6F, r * 0.22F);
        list->AddRectFilled(ImVec2(c.x - arm, c.y - thick * 0.5F),
                            ImVec2(c.x + arm, c.y + thick * 0.5F), ink, thick * 0.35F);
        if (isPlus) {
            list->AddRectFilled(ImVec2(c.x - thick * 0.5F, c.y - arm),
                                ImVec2(c.x + thick * 0.5F, c.y + arm), ink, thick * 0.35F);
        }
    };

    auto drawStick = [&](float nx, float ny, float wellFrac,
                         NativeGamepadButton btn, const char* label) {
        ImU32 fill = 0U, rim = 0U, ink = 0U, glowCol = 0U;
        bool glow = false;
        buttonStyle(btn, fill, rim, ink, glow, glowCol);
        const ImVec2 c = pt(nx, ny);
        const float wellR = std::max(10.0F, ctrlW * wellFrac);
        const float capR = wellR * 0.78F;
        list->AddCircleFilled(c, wellR, IM_COL32(24, 28, 36, 255), 28);
        list->AddCircle(c, wellR, IM_COL32(255, 255, 255, 26), 28, 1.0F);
        if (glow) {
            const float gR = wellR + std::max(3.0F, ctrlW * 0.014F);
            list->AddCircleFilled(c, gR, WithAlpha(glowCol, 88), 28);
            list->AddCircle(c, gR, WithAlpha(glowCol, 220), 28, 1.4F);
        }
        list->AddCircleFilled(c, capR, fill, 24);
        list->AddCircle(c, capR, rim, 24, glow ? 1.8F : 1.1F);
        const float lblSz = std::max(8.5F, std::round(capR * 0.84F));
        const float tw = TextWidth(BodyFont(fonts, lblSz), lblSz, label);
        DrawBodyText(list, fonts, lblSz,
                     ImVec2(std::round(c.x - tw * 0.5F), std::round(c.y - lblSz * 0.50F)),
                     ink, label);
    };

    auto drawFaceDiamond = [&](float nx, float ny, float distFrac, float btnRFrac, bool is3ds) {
        const ImVec2 fc = pt(nx, ny);
        const float dist = std::max(11.0F, ctrlW * distFrac);
        const float btnR = std::max(6.0F, ctrlW * btnRFrac);
        struct FaceSpec {
            NativeGamepadButton PadBtn;
            NativeControlAction Act3ds;
            const char* Label;
            float Dx;
            float Dy;
        };
        const std::array<FaceSpec, 4> faces{{
            {NativeGamepadButton::X, NativeControlAction::X, "X", 0.0F, -dist},
            {NativeGamepadButton::Y, NativeControlAction::Y, "Y", -dist, 0.0F},
            {NativeGamepadButton::A, NativeControlAction::A, "A", dist, 0.0F},
            {NativeGamepadButton::B, NativeControlAction::B, "B", 0.0F, dist},
        }};
        for (const auto& f : faces) {
            ImU32 fill = 0U, rim = 0U, ink = 0U, glowCol = 0U;
            bool glow = false;
            if (is3ds) {
                action3dsStyle(f.Act3ds, fill, rim, ink, glow, glowCol);
            } else {
                buttonStyle(f.PadBtn, fill, rim, ink, glow, glowCol);
            }
            const ImVec2 c(std::round(fc.x + f.Dx), std::round(fc.y + f.Dy));
            if (glow) {
                const float gR = btnR + std::max(3.0F, ctrlW * 0.015F);
                list->AddCircleFilled(c, gR, WithAlpha(glowCol, 96), 24);
                list->AddCircle(c, gR, WithAlpha(glowCol, 225), 24, 1.4F);
            }
            list->AddCircleFilled(c, btnR, fill, 24);
            list->AddCircle(c, btnR, rim, 24, glow ? 1.8F : 1.1F);
            const float lblSz = std::max(9.0F, std::round(btnR * 1.18F));
            const float tw = TextWidth(BodyFont(fonts, lblSz), lblSz, f.Label);
            DrawBodyText(list, fonts, lblSz,
                         ImVec2(std::round(c.x - tw * 0.5F), std::round(c.y - lblSz * 0.50F)),
                         ink, f.Label);
        }
    };

    auto drawJoyConDpadButtons = [&](float nx, float ny, float distFrac, float btnRFrac) {
        const ImVec2 dc = pt(nx, ny);
        const float dist = std::max(11.0F, ctrlW * distFrac);
        const float btnR = std::max(6.0F, ctrlW * btnRFrac);
        struct DirSpec {
            NativeGamepadButton Btn;
            float Dx;
            float Dy;
            float DirX;
            float DirY;
        };
        const std::array<DirSpec, 4> dirs{{
            {NativeGamepadButton::DpadUp, 0.0F, -dist, 0.0F, -1.0F},
            {NativeGamepadButton::DpadDown, 0.0F, dist, 0.0F, 1.0F},
            {NativeGamepadButton::DpadLeft, -dist, 0.0F, -1.0F, 0.0F},
            {NativeGamepadButton::DpadRight, dist, 0.0F, 1.0F, 0.0F},
        }};
        for (const auto& d : dirs) {
            ImU32 fill = 0U, rim = 0U, ink = 0U, glowCol = 0U;
            bool glow = false;
            buttonStyle(d.Btn, fill, rim, ink, glow, glowCol);
            const ImVec2 c(std::round(dc.x + d.Dx), std::round(dc.y + d.Dy));
            if (glow) {
                const float gR = btnR + std::max(3.0F, ctrlW * 0.014F);
                list->AddCircleFilled(c, gR, WithAlpha(glowCol, 96), 24);
                list->AddCircle(c, gR, WithAlpha(glowCol, 225), 24, 1.4F);
            }
            list->AddCircleFilled(c, btnR, fill, 24);
            list->AddCircle(c, btnR, rim, 24, glow ? 1.8F : 1.1F);
            const float ts = btnR * 0.45F;
            const ImVec2 tip(c.x + d.DirX * ts, c.y + d.DirY * ts);
            const ImVec2 baseC(c.x - d.DirX * ts * 0.72F, c.y - d.DirY * ts * 0.72F);
            const ImVec2 perp(-d.DirY * ts * 0.85F, d.DirX * ts * 0.85F);
            list->AddTriangleFilled(tip, ImVec2(baseC.x + perp.x, baseC.y + perp.y),
                                    ImVec2(baseC.x - perp.x, baseC.y - perp.y), ink);
        }
    };

    auto drawCrossDpad = [&](float nx, float ny, float armLenFrac, float armHalfTFrac, bool is3ds) {
        const ImVec2 dc = pt(nx, ny);
        const float armLen = std::max(10.0F, ctrlW * armLenFrac);
        const float armHalfT = std::max(4.5F, ctrlW * armHalfTFrac);
        const float armRad = std::max(2.0F, armHalfT * 0.35F);
        list->AddRectFilled(ImVec2(dc.x - armLen - 2.0F, dc.y - armHalfT - 2.0F),
                            ImVec2(dc.x + armLen + 2.0F, dc.y + armHalfT + 2.0F),
                            IM_COL32(24, 28, 36, 255), armRad + 1.5F);
        list->AddRectFilled(ImVec2(dc.x - armHalfT - 2.0F, dc.y - armLen - 2.0F),
                            ImVec2(dc.x + armHalfT + 2.0F, dc.y + armLen + 2.0F),
                            IM_COL32(24, 28, 36, 255), armRad + 1.5F);
        list->AddRectFilled(ImVec2(dc.x - armHalfT, dc.y - armHalfT),
                            ImVec2(dc.x + armHalfT, dc.y + armHalfT), capRestFill, 1.0F);
        struct DpadArm {
            NativeGamepadButton PadBtn;
            NativeControlAction Act3ds;
            ImVec2 Min;
            ImVec2 Max;
            ImVec2 TriA;
            ImVec2 TriB;
            ImVec2 TriC;
        };
        const float triS = armHalfT * 0.48F;
        const float triOff = armHalfT + (armLen - armHalfT) * 0.52F;
        const std::array<DpadArm, 4> arms{{
            {NativeGamepadButton::DpadUp, NativeControlAction::DpadUp,
             ImVec2(dc.x - armHalfT, dc.y - armLen), ImVec2(dc.x + armHalfT, dc.y - armHalfT * 0.5F),
             ImVec2(dc.x, dc.y - triOff - triS * 0.65F),
             ImVec2(dc.x - triS, dc.y - triOff + triS * 0.55F),
             ImVec2(dc.x + triS, dc.y - triOff + triS * 0.55F)},
            {NativeGamepadButton::DpadDown, NativeControlAction::DpadDown,
             ImVec2(dc.x - armHalfT, dc.y + armHalfT * 0.5F), ImVec2(dc.x + armHalfT, dc.y + armLen),
             ImVec2(dc.x, dc.y + triOff + triS * 0.65F),
             ImVec2(dc.x - triS, dc.y + triOff - triS * 0.55F),
             ImVec2(dc.x + triS, dc.y + triOff - triS * 0.55F)},
            {NativeGamepadButton::DpadLeft, NativeControlAction::DpadLeft,
             ImVec2(dc.x - armLen, dc.y - armHalfT), ImVec2(dc.x - armHalfT * 0.5F, dc.y + armHalfT),
             ImVec2(dc.x - triOff - triS * 0.65F, dc.y),
             ImVec2(dc.x - triOff + triS * 0.55F, dc.y - triS),
             ImVec2(dc.x - triOff + triS * 0.55F, dc.y + triS)},
            {NativeGamepadButton::DpadRight, NativeControlAction::DpadRight,
             ImVec2(dc.x + armHalfT * 0.5F, dc.y - armHalfT), ImVec2(dc.x + armLen, dc.y + armHalfT),
             ImVec2(dc.x + triOff + triS * 0.65F, dc.y),
             ImVec2(dc.x + triOff - triS * 0.55F, dc.y - triS),
             ImVec2(dc.x + triOff - triS * 0.55F, dc.y + triS)},
        }};
        for (const auto& arm : arms) {
            ImU32 fill = 0U, rim = 0U, ink = 0U, glowCol = 0U;
            bool glow = false;
            if (is3ds) {
                action3dsStyle(arm.Act3ds, fill, rim, ink, glow, glowCol);
            } else {
                buttonStyle(arm.PadBtn, fill, rim, ink, glow, glowCol);
            }
            if (glow) {
                const float g = std::max(2.5F, ctrlW * 0.012F);
                list->AddRectFilled(ImVec2(arm.Min.x - g, arm.Min.y - g),
                                    ImVec2(arm.Max.x + g, arm.Max.y + g),
                                    WithAlpha(glowCol, 96), armRad + g);
            }
            list->AddRectFilled(arm.Min, arm.Max, fill, armRad);
            list->AddRect(arm.Min, arm.Max, rim, armRad, 0, glow ? 1.6F : 0.9F);
            list->AddTriangleFilled(arm.TriA, arm.TriB, arm.TriC, ink);
        }
    };

    const ImVec2 sh(2.0F, 5.0F);

    if (style == ControllerDiagramStyle::SwitchHandheld) {
        // Nintendo Switch Handheld: console screen + left/right attached Joy-Con rails.
        drawPillButton(-0.40F, -0.45F, 0.145F, 0.125F, 0.36F, NativeGamepadButton::LeftTrigger, "ZL");
        drawPillButton(0.40F, -0.45F, 0.145F, 0.125F, 0.36F, NativeGamepadButton::RightTrigger, "ZR");
        drawPillButton(-0.40F, -0.34F, 0.175F, 0.110F, 0.45F, NativeGamepadButton::LeftShoulder, "L");
        drawPillButton(0.40F, -0.34F, 0.175F, 0.110F, 0.45F, NativeGamepadButton::RightShoulder, "R");

        const float jcRad = std::round(ctrlH * 0.24F);
        const ImVec2 lJcMin = pt(-0.49F, -0.28F);
        const ImVec2 lJcMax = pt(-0.305F, 0.42F);
        const ImVec2 rJcMin = pt(0.305F, -0.28F);
        const ImVec2 rJcMax = pt(0.49F, 0.42F);
        const ImVec2 midMin = pt(-0.31F, -0.28F);
        const ImVec2 midMax = pt(0.31F, 0.42F);

        // Shadow.
        list->AddRectFilled(ImVec2(lJcMin.x + sh.x, lJcMin.y + sh.y),
                            ImVec2(rJcMax.x + sh.x, rJcMax.y + sh.y), shellShadow, jcRad);
        // Attached Left Joy-Con (subtle cool blue rail accent).
        list->AddRectFilled(lJcMin, lJcMax, IM_COL32(34, 48, 66, 255), jcRad, ImDrawFlags_RoundCornersLeft);
        list->AddRect(lJcMin, lJcMax, IM_COL32(84, 178, 240, 150), jcRad, ImDrawFlags_RoundCornersLeft, 1.4F);
        // Attached Right Joy-Con (subtle warm red rail accent).
        list->AddRectFilled(rJcMin, rJcMax, IM_COL32(62, 36, 44, 255), jcRad, ImDrawFlags_RoundCornersRight);
        list->AddRect(rJcMin, rJcMax, IM_COL32(236, 98, 102, 150), jcRad, ImDrawFlags_RoundCornersRight, 1.4F);
        // Center Switch Console Body + Glossy Screen Bezel.
        list->AddRectFilled(midMin, midMax, shellBody, 2.0F);
        list->AddRect(midMin, midMax, shellRim, 2.0F, 0, 1.1F);
        const ImVec2 scrMin = pt(-0.275F, -0.21F);
        const ImVec2 scrMax = pt(0.275F, 0.35F);
        list->AddRectFilled(scrMin, scrMax, screenFrame, 4.0F);
        const ImVec2 dispMin = pt(-0.250F, -0.17F);
        const ImVec2 dispMax = pt(0.250F, 0.31F);
        list->AddRectFilled(dispMin, dispMax, screenGlass, 2.0F);
        const ImVec2 sheen[4] = {
            dispMin, ImVec2(dispMin.x + (dispMax.x - dispMin.x) * 0.48F, dispMin.y),
            ImVec2(dispMin.x + (dispMax.x - dispMin.x) * 0.22F, dispMax.y), ImVec2(dispMin.x, dispMax.y),
        };
        list->AddConvexPolyFilled(sheen, 4, IM_COL32(255, 255, 255, 10));
        // Metallic rail seam lines.
        list->AddLine(ImVec2(midMin.x, midMin.y), ImVec2(midMin.x, midMax.y), IM_COL32(14, 16, 22, 235), 2.0F);
        list->AddLine(ImVec2(midMax.x, midMin.y), ImVec2(midMax.x, midMax.y), IM_COL32(14, 16, 22, 235), 2.0F);

        drawCenterSymbolButton(-0.345F, -0.20F, 0.025F, NativeGamepadButton::Back, false);
        drawCenterSymbolButton(0.345F, -0.20F, 0.025F, NativeGamepadButton::Start, true);
        drawStick(-0.402F, -0.05F, 0.052F, NativeGamepadButton::LeftStick, "L3");
        drawJoyConDpadButtons(-0.402F, 0.21F, 0.044F, 0.022F);
        drawFaceDiamond(0.402F, -0.05F, 0.044F, 0.022F, false);
        drawStick(0.402F, 0.21F, 0.052F, NativeGamepadButton::RightStick, "R3");
        return;
    }

    if (style == ControllerDiagramStyle::SwitchJoyCon) {
        // Paired Detached Dual Joy-Con L + R silhouettes with inner SL/SR rail strips.
        drawPillButton(-0.26F, -0.45F, 0.21F, 0.115F, 0.36F, NativeGamepadButton::LeftTrigger, "ZL");
        drawPillButton(0.26F, -0.45F, 0.21F, 0.115F, 0.36F, NativeGamepadButton::RightTrigger, "ZR");
        drawPillButton(-0.26F, -0.32F, 0.27F, 0.105F, 0.45F, NativeGamepadButton::LeftShoulder, "L");
        drawPillButton(0.26F, -0.32F, 0.27F, 0.105F, 0.45F, NativeGamepadButton::RightShoulder, "R");

        const float outerRad = std::round(ctrlW * 0.12F);
        const ImVec2 lMin = pt(-0.41F, -0.26F);
        const ImVec2 lMax = pt(-0.095F, 0.45F);
        const ImVec2 rMin = pt(0.095F, -0.26F);
        const ImVec2 rMax = pt(0.41F, 0.45F);

        list->AddRectFilled(ImVec2(lMin.x + sh.x, lMin.y + sh.y), ImVec2(lMax.x + sh.x, lMax.y + sh.y),
                            shellShadow, outerRad, ImDrawFlags_RoundCornersLeft);
        list->AddRectFilled(ImVec2(rMin.x + sh.x, rMin.y + sh.y), ImVec2(rMax.x + sh.x, rMax.y + sh.y),
                            shellShadow, outerRad, ImDrawFlags_RoundCornersRight);

        // Left Joy-Con body + inner rail bar.
        list->AddRectFilled(lMin, lMax, IM_COL32(34, 48, 66, 255), outerRad, ImDrawFlags_RoundCornersLeft);
        list->AddRect(lMin, lMax, IM_COL32(84, 178, 240, 165), outerRad, ImDrawFlags_RoundCornersLeft, 1.5F);
        const float railW = std::max(4.0F, std::round(ctrlW * 0.018F));
        list->AddRectFilled(ImVec2(lMax.x - railW, lMin.y + 4.0F), ImVec2(lMax.x, lMax.y - 4.0F),
                            IM_COL32(20, 24, 32, 245), 1.5F);

        // Right Joy-Con body + inner rail bar.
        list->AddRectFilled(rMin, rMax, IM_COL32(62, 36, 44, 255), outerRad, ImDrawFlags_RoundCornersRight);
        list->AddRect(rMin, rMax, IM_COL32(236, 98, 102, 165), outerRad, ImDrawFlags_RoundCornersRight, 1.5F);
        list->AddRectFilled(ImVec2(rMin.x, rMin.y + 4.0F), ImVec2(rMin.x + railW, rMax.y - 4.0F),
                            IM_COL32(20, 24, 32, 245), 1.5F);

        drawCenterSymbolButton(-0.155F, -0.17F, 0.032F, NativeGamepadButton::Back, false);
        drawCenterSymbolButton(0.155F, -0.17F, 0.032F, NativeGamepadButton::Start, true);
        drawStick(-0.265F, -0.02F, 0.078F, NativeGamepadButton::LeftStick, "L3");
        drawJoyConDpadButtons(-0.265F, 0.25F, 0.068F, 0.034F);
        drawFaceDiamond(0.265F, -0.02F, 0.068F, 0.034F, false);
        drawStick(0.265F, 0.25F, 0.078F, NativeGamepadButton::RightStick, "R3");
        return;
    }

    if (style == ControllerDiagramStyle::Nintendo3ds) {
        // Nintendo 3DS / New 3DS face layout: L / ZL / ZR / R shoulders,
        // clamshell hinge, Circle Pad, + D-Pad, lower touch screen, ABXY, Start / Select.
        auto draw3dsPill = [&](float nx, float ny, float nw, float nh, float radFrac,
                               NativeControlAction act, const char* label, float lblScale = 0.62F) {
            ImU32 fill = 0U, rim = 0U, ink = 0U, glowCol = 0U;
            bool glow = false;
            action3dsStyle(act, fill, rim, ink, glow, glowCol);
            drawPill(nx, ny, nw, nh, radFrac, fill, rim, ink, glow, glowCol, label, lblScale);
        };

        // Top shoulders: L, ZL, ZR, R.
        draw3dsPill(-0.37F, -0.37F, 0.20F, 0.12F, 0.45F, NativeControlAction::L, "L");
        draw3dsPill(-0.16F, -0.37F, 0.16F, 0.11F, 0.40F, NativeControlAction::Zl, "ZL");
        draw3dsPill(0.16F, -0.37F, 0.16F, 0.11F, 0.40F, NativeControlAction::Zr, "ZR");
        draw3dsPill(0.37F, -0.37F, 0.20F, 0.12F, 0.45F, NativeControlAction::R, "R");

        // Clamshell lower deck body + hinge barrel.
        const ImVec2 bodyMin = pt(-0.485F, -0.27F);
        const ImVec2 bodyMax = pt(0.485F, 0.42F);
        const float bodyRad = std::round(ctrlW * 0.065F);
        list->AddRectFilled(ImVec2(bodyMin.x + sh.x, bodyMin.y + sh.y),
                            ImVec2(bodyMax.x + sh.x, bodyMax.y + sh.y), shellShadow, bodyRad);
        list->AddRectFilled(bodyMin, bodyMax, shellBody, bodyRad);
        list->AddRectFilled(ImVec2(bodyMin.x + 3.0F, bodyMin.y + 3.0F),
                            ImVec2(bodyMax.x - 3.0F, bodyMax.y - 3.0F), shellInner, std::max(2.0F, bodyRad - 2.0F));
        list->AddRect(bodyMin, bodyMax, shellRim, bodyRad, 0, 1.3F);

        // Top clamshell hinge strip.
        const ImVec2 hMin = pt(-0.44F, -0.29F);
        const ImVec2 hMax = pt(0.44F, -0.22F);
        list->AddRectFilled(hMin, hMax, IM_COL32(28, 34, 44, 255), (hMax.y - hMin.y) * 0.45F);
        list->AddRect(hMin, hMax, IM_COL32(255, 255, 255, 32), (hMax.y - hMin.y) * 0.45F, 0, 1.0F);

        // Center 4:3 lower touch screen.
        const ImVec2 tsFrameMin = pt(-0.205F, -0.18F);
        const ImVec2 tsFrameMax = pt(0.205F, 0.23F);
        list->AddRectFilled(tsFrameMin, tsFrameMax, screenFrame, 4.0F);
        list->AddRect(tsFrameMin, tsFrameMax, IM_COL32(255, 255, 255, 28), 4.0F, 0, 1.0F);
        const ImVec2 tsMin = pt(-0.185F, -0.15F);
        const ImVec2 tsMax = pt(0.185F, 0.20F);
        list->AddRectFilled(tsMin, tsMax, screenGlass, 2.0F);
        const ImVec2 tsSheen[4] = {
            tsMin, ImVec2(tsMin.x + (tsMax.x - tsMin.x) * 0.45F, tsMin.y),
            ImVec2(tsMin.x + (tsMax.x - tsMin.x) * 0.18F, tsMax.y), ImVec2(tsMin.x, tsMax.y),
        };
        list->AddConvexPolyFilled(tsSheen, 4, IM_COL32(255, 255, 255, 11));

        // Left: Circle Pad (smooth light disc) + classic cross D-Pad.
        {
            const ImVec2 cpc = pt(-0.345F, -0.06F);
            const float wellR = std::max(11.0F, ctrlW * 0.078F);
            const float padR = wellR * 0.80F;
            list->AddCircleFilled(cpc, wellR, IM_COL32(24, 28, 36, 255), 28);
            list->AddCircle(cpc, wellR, IM_COL32(255, 255, 255, 26), 28, 1.0F);
            list->AddCircleFilled(cpc, padR, IM_COL32(118, 128, 144, 255), 28);
            list->AddCircle(cpc, padR, IM_COL32(190, 200, 214, 185), 28, 1.1F);
            list->AddCircle(cpc, padR * 0.68F, IM_COL32(255, 255, 255, 34), 24, 1.0F);
        }
        drawCrossDpad(-0.345F, 0.205F, 0.078F, 0.026F, true);

        // Right: tiny C-Stick nub + ABXY diamond.
        {
            const ImVec2 nub = pt(0.262F, -0.135F);
            const float nubR = std::max(4.0F, ctrlW * 0.022F);
            list->AddCircleFilled(nub, nubR + 1.5F, IM_COL32(24, 28, 36, 255), 16);
            list->AddCircleFilled(nub, nubR, IM_COL32(114, 124, 140, 255), 16);
        }
        drawFaceDiamond(0.355F, 0.045F, 0.072F, 0.036F, true);

        // Bottom-center SELECT and START pill buttons under the touchscreen.
        draw3dsPill(-0.105F, 0.325F, 0.175F, 0.105F, 0.45F, NativeControlAction::Select, "SELECT", 0.54F);
        draw3dsPill(0.105F, 0.325F, 0.175F, 0.105F, 0.45F, NativeControlAction::Start, "START", 0.54F);

        // Tiny classic 3DS power LED indicator in bottom-right corner.
        list->AddCircleFilled(pt(0.425F, 0.335F), std::max(2.0F, ctrlW * 0.010F),
                              IM_COL32(72, 224, 146, 220), 12);
        return;
    }

    // Default: Authentic Nintendo Switch Pro Controller silhouette rendered
    // with smooth cubic Bezier curves, curved wraparound L/R bumpers, subtle
    // ZL/ZR shoulder triggers, smoked translucent centre chassis, matte dark
    // ergonomic grips, asymmetrical recessed sticks, Nintendo cross D-Pad,
    // ABXY diamond, - / + / Capture / Home buttons, and 4 player LEDs.
    auto appendCubic = [](std::vector<ImVec2>& out, ImVec2 p0, ImVec2 p1, ImVec2 p2, ImVec2 p3, int steps) {
        for (int i = 1; i <= steps; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(steps);
            const float u = 1.0F - t;
            out.emplace_back(
                u * u * u * p0.x + 3.0F * u * u * t * p1.x + 3.0F * u * t * t * p2.x + t * t * t * p3.x,
                u * u * u * p0.y + 3.0F * u * u * t * p1.y + 3.0F * u * t * t * p2.y + t * t * t * p3.y);
        }
    };
    auto fillStarFan = [&](const std::vector<ImVec2>& poly, ImVec2 hub, ImU32 col, ImVec2 offset = ImVec2(0.0F, 0.0F)) {
        const size_t n = poly.size();
        if (n < 3U) return;
        // Disable per-triangle AA fill fringe so adjacent fan triangles never show radial seams;
        // the caller strokes the outer perimeter with anti-aliased AddPolyline instead.
        const ImDrawListFlags savedFlags = list->Flags;
        list->Flags &= ~ImDrawListFlags_AntiAliasedFill;
        const ImVec2 h(hub.x + offset.x, hub.y + offset.y);
        for (size_t i = 0U; i < n; ++i) {
            const ImVec2& a = poly[i];
            const ImVec2& b = poly[(i + 1U) % n];
            list->AddTriangleFilled(h, ImVec2(a.x + offset.x, a.y + offset.y),
                                    ImVec2(b.x + offset.x, b.y + offset.y), col);
        }
        list->Flags = savedFlags;
    };
    auto fillQuadStrip = [&](const std::vector<ImVec2>& outerArc, const std::vector<ImVec2>& innerArc,
                             ImU32 fill, ImU32 rim, bool glow, ImU32 glowCol) {
        const size_t n = std::min(outerArc.size(), innerArc.size());
        if (n < 2U) return;
        std::vector<ImVec2> closed;
        closed.reserve(n * 2U);
        for (size_t i = 0U; i < n; ++i) closed.push_back(outerArc[i]);
        for (size_t i = n; i-- > 0U;) closed.push_back(innerArc[i]);
        if (glow) {
            list->AddPolyline(closed.data(), static_cast<int>(closed.size()),
                              WithAlpha(glowCol, 145), ImDrawFlags_Closed, std::max(5.0F, ctrlW * 0.020F));
        }
        const ImDrawListFlags savedFlags = list->Flags;
        list->Flags &= ~ImDrawListFlags_AntiAliasedFill;
        for (size_t i = 0U; i + 1U < n; ++i) {
            list->AddQuadFilled(outerArc[i], outerArc[i + 1U], innerArc[i + 1U], innerArc[i], fill);
        }
        list->Flags = savedFlags;
        list->AddPolyline(closed.data(), static_cast<int>(closed.size()),
                          fill, ImDrawFlags_Closed, 1.4F);
        list->AddPolyline(closed.data(), static_cast<int>(closed.size()),
                          rim, ImDrawFlags_Closed, glow ? 2.0F : 1.25F);
    };

    // Smooth curved ZL / ZR rear triggers + curved wraparound L / R bumpers (quad-strip filled, zero seams).
    auto drawCurvedShoulder = [&](float side, bool isTrigger, NativeGamepadButton btn, const char* label) {
        ImU32 fill = 0U, rim = 0U, ink = 0U, glowCol = 0U;
        bool glow = false;
        buttonStyle(btn, fill, rim, ink, glow, glowCol);
        std::vector<ImVec2> outerArc;
        std::vector<ImVec2> innerArc;
        if (isTrigger) {
            const ImVec2 o0 = pt(side * 0.188F, -0.436F);
            const ImVec2 o3 = pt(side * 0.382F, -0.406F);
            outerArc.push_back(o0);
            appendCubic(outerArc, o0, pt(side * 0.246F, -0.466F), pt(side * 0.336F, -0.458F), o3, 12);
            const ImVec2 i0 = pt(side * 0.184F, -0.382F);
            const ImVec2 i3 = pt(side * 0.376F, -0.358F);
            innerArc.push_back(i0);
            appendCubic(innerArc, i0, pt(side * 0.252F, -0.398F), pt(side * 0.330F, -0.392F), i3, 12);
        } else {
            const ImVec2 o0 = pt(side * 0.170F, -0.368F);
            const ImVec2 o3 = pt(side * 0.435F, -0.268F);
            outerArc.push_back(o0);
            appendCubic(outerArc, o0, pt(side * 0.268F, -0.386F), pt(side * 0.378F, -0.360F), o3, 12);
            const ImVec2 i0 = pt(side * 0.172F, -0.295F);
            const ImVec2 i3 = pt(side * 0.402F, -0.220F);
            innerArc.push_back(i0);
            appendCubic(innerArc, i0, pt(side * 0.265F, -0.308F), pt(side * 0.355F, -0.284F), i3, 12);
        }
        fillQuadStrip(outerArc, innerArc, fill, rim, glow, glowCol);
        const float lblSz = std::max(9.0F, std::round(ctrlW * 0.042F));
        const float tw = TextWidth(BodyFont(fonts, lblSz), lblSz, label);
        const ImVec2 lc = isTrigger ? pt(side * 0.285F, -0.418F) : pt(side * 0.300F, -0.332F);
        DrawBodyText(list, fonts, lblSz,
                     ImVec2(std::round(lc.x - tw * 0.5F), std::round(lc.y - lblSz * 0.50F)),
                     ink, label);
    };
    drawCurvedShoulder(-1.0F, true, NativeGamepadButton::LeftTrigger, "ZL");
    drawCurvedShoulder(1.0F, true, NativeGamepadButton::RightTrigger, "ZR");
    drawCurvedShoulder(-1.0F, false, NativeGamepadButton::LeftShoulder, "L");
    drawCurvedShoulder(1.0F, false, NativeGamepadButton::RightShoulder, "R");

    // Smooth single-contour Switch Pro Controller silhouette pieces (strictly star-shaped).
    std::vector<ImVec2> centerHull;
    {
        const ImVec2 tL = pt(-0.310F, -0.298F);
        const ImVec2 tR = pt(0.310F, -0.298F);
        const ImVec2 sR = pt(0.455F, -0.145F);
        const ImVec2 bR = pt(0.285F, 0.190F);
        const ImVec2 bL = pt(-0.285F, 0.190F);
        const ImVec2 sL = pt(-0.455F, -0.145F);
        centerHull.push_back(tL);
        appendCubic(centerHull, tL, pt(-0.12F, -0.312F), pt(0.12F, -0.312F), tR, 10);
        appendCubic(centerHull, tR, pt(0.405F, -0.290F), pt(0.455F, -0.225F), sR, 8);
        appendCubic(centerHull, sR, pt(0.460F, 0.02F), pt(0.390F, 0.165F), bR, 8);
        appendCubic(centerHull, bR, pt(0.12F, 0.198F), pt(-0.12F, 0.198F), bL, 10);
        appendCubic(centerHull, bL, pt(-0.390F, 0.165F), pt(-0.460F, 0.02F), sL, 8);
        appendCubic(centerHull, sL, pt(-0.455F, -0.225F), pt(-0.405F, -0.290F), tL, 8);
    }
    auto makeGripContour = [&](float side, bool innerMatte) {
        std::vector<ImVec2> g;
        const float inset = innerMatte ? 0.010F : 0.0F;
        const ImVec2 topOut = pt(side * (0.455F - inset), innerMatte ? 0.032F : -0.155F);
        const ImVec2 midOut = pt(side * (0.492F - inset), 0.255F);
        const ImVec2 tipOut = pt(side * (0.448F - inset), 0.432F);
        const ImVec2 tipMid = pt(side * (0.372F), 0.452F - inset);
        const ImVec2 tipIn = pt(side * (0.305F + inset), 0.405F);
        const ImVec2 innerTop = pt(side * (0.248F + inset), innerMatte ? 0.152F : 0.150F);
        g.push_back(topOut);
        appendCubic(g, topOut, pt(side * (0.488F - inset), 0.020F),
                    pt(side * (0.498F - inset), 0.155F), midOut, 10);
        appendCubic(g, midOut, pt(side * (0.490F - inset), 0.348F),
                    pt(side * (0.478F - inset), 0.408F), tipOut, 8);
        appendCubic(g, tipOut, pt(side * (0.422F - inset), 0.456F - inset),
                    pt(side * 0.395F, 0.456F - inset), tipMid, 6);
        appendCubic(g, tipMid, pt(side * 0.340F, 0.452F - inset),
                    pt(side * (0.318F + inset), 0.435F - inset), tipIn, 6);
        appendCubic(g, tipIn, pt(side * (0.285F + inset), 0.345F),
                    pt(side * (0.268F + inset), 0.235F), innerTop, 8);
        if (innerMatte) {
            appendCubic(g, innerTop, pt(side * 0.315F, 0.118F), pt(side * 0.385F, 0.075F), topOut, 8);
        } else {
            g.push_back(pt(side * 0.280F, -0.110F));
        }
        return g;
    };
    const auto leftGrip = makeGripContour(-1.0F, false);
    const auto rightGrip = makeGripContour(1.0F, false);
    const auto leftMatte = makeGripContour(-1.0F, true);
    const auto rightMatte = makeGripContour(1.0F, true);

    // Unified outer perimeter polyline (clean closed silhouette rim, zero seams).
    std::vector<ImVec2> outerRim;
    {
        const ImVec2 tL = pt(-0.310F, -0.298F);
        const ImVec2 tR = pt(0.310F, -0.298F);
        const ImVec2 sR = pt(0.455F, -0.155F);
        const ImVec2 mR = pt(0.492F, 0.255F);
        const ImVec2 oR = pt(0.448F, 0.432F);
        const ImVec2 cR = pt(0.372F, 0.452F);
        const ImVec2 iR = pt(0.305F, 0.405F);
        const ImVec2 bR = pt(0.245F, 0.185F);
        const ImVec2 bL = pt(-0.245F, 0.185F);
        const ImVec2 iL = pt(-0.305F, 0.405F);
        const ImVec2 cL = pt(-0.372F, 0.452F);
        const ImVec2 oL = pt(-0.448F, 0.432F);
        const ImVec2 mL = pt(-0.492F, 0.255F);
        const ImVec2 sL = pt(-0.455F, -0.155F);
        outerRim.push_back(tL);
        appendCubic(outerRim, tL, pt(-0.12F, -0.312F), pt(0.12F, -0.312F), tR, 10);
        appendCubic(outerRim, tR, pt(0.405F, -0.290F), pt(0.455F, -0.228F), sR, 8);
        appendCubic(outerRim, sR, pt(0.488F, 0.020F), pt(0.498F, 0.155F), mR, 10);
        appendCubic(outerRim, mR, pt(0.490F, 0.348F), pt(0.478F, 0.408F), oR, 8);
        appendCubic(outerRim, oR, pt(0.422F, 0.456F), pt(0.395F, 0.456F), cR, 6);
        appendCubic(outerRim, cR, pt(0.340F, 0.452F), pt(0.318F, 0.435F), iR, 6);
        appendCubic(outerRim, iR, pt(0.285F, 0.338F), pt(0.272F, 0.215F), bR, 8);
        appendCubic(outerRim, bR, pt(0.115F, 0.194F), pt(-0.115F, 0.194F), bL, 10);
        appendCubic(outerRim, bL, pt(-0.272F, 0.215F), pt(-0.285F, 0.338F), iL, 8);
        appendCubic(outerRim, iL, pt(-0.318F, 0.435F), pt(-0.340F, 0.452F), cL, 6);
        appendCubic(outerRim, cL, pt(-0.395F, 0.456F), pt(-0.422F, 0.456F), oL, 6);
        appendCubic(outerRim, oL, pt(-0.478F, 0.408F), pt(-0.490F, 0.348F), mL, 8);
        appendCubic(outerRim, mL, pt(-0.498F, 0.155F), pt(-0.488F, 0.020F), sL, 10);
        appendCubic(outerRim, sL, pt(-0.455F, -0.228F), pt(-0.405F, -0.290F), tL, 8);
    }

    const ImU32 proShell = IM_COL32(52, 56, 66, 255);
    const ImU32 proCenter = IM_COL32(60, 65, 76, 255);
    const ImU32 proGripMatte = IM_COL32(36, 40, 48, 255);
    const ImU32 proSeam = IM_COL32(255, 255, 255, 28);
    const ImU32 proOuterEdge = IM_COL32(130, 138, 154, 155);

    // Soft uniform drop shadow behind the Switch Pro Controller silhouette (no internal overlap blotches).
    {
        std::vector<ImVec2> shRim1;
        std::vector<ImVec2> shRim2;
        shRim1.reserve(outerRim.size());
        shRim2.reserve(outerRim.size());
        for (const auto& p : outerRim) {
            shRim1.emplace_back(p.x, p.y + 5.0F);
            shRim2.emplace_back(p.x, p.y + 2.5F);
        }
        list->AddPolyline(shRim1.data(), static_cast<int>(shRim1.size()),
                          IM_COL32(0, 0, 0, 28), ImDrawFlags_Closed, 8.0F);
        list->AddPolyline(shRim2.data(), static_cast<int>(shRim2.size()),
                          IM_COL32(0, 0, 0, 42), ImDrawFlags_Closed, 4.0F);
    }

    // Main translucent charcoal Pro Controller shell + smooth anti-aliased fill rim.
    fillStarFan(leftGrip, pt(-0.375F, 0.175F), proShell);
    fillStarFan(rightGrip, pt(0.375F, 0.175F), proShell);
    fillStarFan(centerHull, pt(0.0F, -0.055F), proShell);

    // Subtle matte lower grip shells (signature two-tone Switch Pro Controller grips).
    fillStarFan(leftMatte, pt(-0.382F, 0.275F), proGripMatte);
    fillStarFan(rightMatte, pt(0.382F, 0.275F), proGripMatte);
    list->AddPolyline(leftMatte.data(), static_cast<int>(leftMatte.size()), proGripMatte, ImDrawFlags_Closed, 1.2F);
    list->AddPolyline(rightMatte.data(), static_cast<int>(rightMatte.size()), proGripMatte, ImDrawFlags_Closed, 1.2F);
    // Curved grip seam lines matching the real Switch Pro Controller handle joint.
    {
        std::vector<ImVec2> lSeam{pt(-0.450F, 0.032F)};
        appendCubic(lSeam, pt(-0.450F, 0.032F), pt(-0.385F, 0.075F), pt(-0.315F, 0.118F), pt(-0.258F, 0.152F), 8);
        list->AddPolyline(lSeam.data(), static_cast<int>(lSeam.size()), proSeam, 0, 1.25F);
        std::vector<ImVec2> rSeam{pt(0.450F, 0.032F)};
        appendCubic(rSeam, pt(0.450F, 0.032F), pt(0.385F, 0.075F), pt(0.315F, 0.118F), pt(0.258F, 0.152F), 8);
        list->AddPolyline(rSeam.data(), static_cast<int>(rSeam.size()), proSeam, 0, 1.25F);
    }

    // Smoked translucent central face plate accent + crisp unified anti-aliased silhouette bevel.
    {
        std::vector<ImVec2> inlay;
        const ImVec2 a = pt(-0.205F, -0.255F), b = pt(0.205F, -0.255F);
        const ImVec2 c = pt(0.228F, 0.145F), d = pt(-0.228F, 0.145F);
        inlay.push_back(a);
        appendCubic(inlay, a, pt(0.0F, -0.266F), pt(0.0F, -0.266F), b, 6);
        inlay.push_back(c);
        appendCubic(inlay, c, pt(0.0F, 0.154F), pt(0.0F, 0.154F), d, 6);
        fillStarFan(inlay, pt(0.0F, -0.055F), proCenter);
        list->AddPolyline(inlay.data(), static_cast<int>(inlay.size()), proCenter, ImDrawFlags_Closed, 1.2F);
    }
    list->AddPolyline(outerRim.data(), static_cast<int>(outerRim.size()),
                      proShell, ImDrawFlags_Closed, 2.2F);
    list->AddPolyline(outerRim.data(), static_cast<int>(outerRim.size()),
                      proOuterEdge, ImDrawFlags_Closed, 1.5F);

    // Capture (rounded square) & Home (ringed circle) below - and +, plus 4 player LEDs.
    {
        const ImVec2 capMin = pt(-0.084F, -0.052F);
        const ImVec2 capMax = pt(-0.042F, 0.000F);
        list->AddRectFilled(capMin, capMax, IM_COL32(42, 46, 56, 240), 2.5F);
        list->AddRect(capMin, capMax, IM_COL32(110, 118, 134, 150), 2.5F, 0, 1.0F);
        list->AddCircleFilled(ImVec2((capMin.x + capMax.x) * 0.5F, (capMin.y + capMax.y) * 0.5F),
                              std::max(2.0F, (capMax.x - capMin.x) * 0.24F), IM_COL32(26, 28, 34, 240), 12);
        const ImVec2 homeC = pt(0.063F, -0.027F);
        const float homeR = std::max(4.5F, ctrlW * 0.025F);
        list->AddCircleFilled(homeC, homeR, IM_COL32(42, 46, 56, 240), 18);
        list->AddCircle(homeC, homeR, IM_COL32(142, 152, 170, 185), 18, 1.3F);
    }
    const float ledR = std::max(1.6F, ctrlW * 0.0075F);
    const float ledGap = ctrlW * 0.028F;
    const float ledY = pt(0.0F, 0.145F).y;
    for (int i = 0; i < 4; ++i) {
        const float lx = cx + (static_cast<float>(i) - 1.5F) * ledGap;
        list->AddCircleFilled(ImVec2(std::round(lx), ledY), ledR,
                              i == 0 ? IM_COL32(96, 236, 138, 240) : IM_COL32(96, 108, 126, 130), 10);
    }

    drawCenterSymbolButton(-0.108F, -0.150F, 0.032F, NativeGamepadButton::Back, false);
    drawCenterSymbolButton(0.108F, -0.150F, 0.032F, NativeGamepadButton::Start, true);
    drawStick(-0.292F, -0.102F, 0.074F, NativeGamepadButton::LeftStick, "L3");
    drawCrossDpad(-0.168F, 0.068F, 0.072F, 0.024F, false);
    drawFaceDiamond(0.292F, -0.102F, 0.068F, 0.034F, false);
    drawStick(0.168F, 0.068F, 0.072F, NativeGamepadButton::RightStick, "R3");
}

void DrawTexturePacksScreen(State& state, float width, float height) {
    if (state.TexPackItems.empty()) return;

    const auto& theme = StarboardCtr::GetTitleHooks().MenuTheme;
    const ImU32 kShadow = theme.Shadow;
    const ImU32 kPanel = theme.Panel;
    const ImU32 kPanelLight = theme.PanelLight;
    const ImU32 kButtonSelected = theme.ButtonSelected;
    const ImU32 kSelectRim = theme.SelectRim;
    const ImU32 kText = theme.Text;
    const ImU32 kSelectedText = theme.SelectedText;
    const ImU32 kNoteText = theme.NoteText;
    const ImU32 kOn = theme.AccentOn;
    const ImU32 kOff = theme.AccentOff;
    const ImU32 kDivider = theme.Divider;
    const ImU32 kFooterBg = theme.FooterBg;
    const ImU32 kControlSurface = theme.ControlSurface;
    const ImU32 kControlSurfaceSel = theme.ControlSurfaceSelected;
    const ImU32 kControlText = theme.ControlText;
    const ImU32 kBadgeBg = theme.BadgeBg;
    const ImU32 kBadgeBorder = theme.BadgeBorder;
    const ImU32 kThumbFill = theme.ThumbFill;

    ImDrawList* list = ImGui::GetForegroundDrawList();
    const GameFonts& fonts = state.Fonts;
    const float dt = std::clamp(ImGui::GetIO().DeltaTime, 0.0F, 0.05F);
    const float smooth = dt > 0.0F ? (1.0F - std::exp(-24.0F * dt)) : 1.0F;

    int qualityMode = 2;
    if (const Row* hdRow = state.TheMenu.Find("hd_textures")) {
        qualityMode = std::clamp(hdRow->Current, 0, 2);
    }
    const bool masterOff = (qualityMode == 0);

    const int totalItems = static_cast<int>(state.TexPackItems.size());
    int enabledCount = 0;
    for (const auto& item : state.TexPackItems) {
        if (item.Enabled) ++enabledCount;
    }

    constexpr int kMaxVisible = 5;
    const int visCount = std::max(1, std::min(totalItems, kMaxVisible));

    // Backdrop dim over the underlying Settings menu.
    list->AddRectFilled(ImVec2(0.0F, 0.0F), ImVec2(width, height), IM_COL32(0, 0, 0, 140));

    const float modalW = std::round(std::min(width * 0.78F, height * 1.38F));
    const float modalHdrH = std::round(height * 0.068F);
    const float qualityBarH = std::round(height * 0.064F);
    const float sectionHdrH = std::round(height * 0.036F);
    const float modalPad = std::round(height * 0.018F);
    const float listPadY = std::round(height * 0.012F);
    const float modalDescH = std::round(height * 0.044F);
    const float modalHintsH = std::round(height * 0.056F);
    const float modalFootH = modalDescH + modalHintsH;
    const float itemGap = std::max(4.0F, std::round(height * 0.008F));
    const float maxBodyH = std::max(
        80.0F,
        std::round(height * 0.88F) - modalHdrH - qualityBarH - sectionHdrH - modalFootH - listPadY * 2.0F);
    const float idealItemH = std::round(height * 0.094F);
    const float itemH = std::max(
        46.0F,
        std::floor(std::min(idealItemH,
                            (maxBodyH - itemGap * static_cast<float>(std::max(0, visCount - 1))) /
                                static_cast<float>(visCount))));
    const float listH = static_cast<float>(visCount) * itemH +
                        static_cast<float>(std::max(0, visCount - 1)) * itemGap;
    const float modalH = modalHdrH + qualityBarH + sectionHdrH + listPadY * 2.0F + listH + modalFootH;

    const ImVec2 mMin(std::round((width - modalW) * 0.5F), std::round((height - modalH) * 0.5F));
    const ImVec2 mMax(mMin.x + modalW, mMin.y + modalH);
    const float mRound = std::round(height * 0.020F);
    const float contentPadX = std::round(modalPad * 1.25F);

    // Elevation shadow + Switch card frame.
    list->AddRectFilled(ImVec2(mMin.x - 5.0F, mMin.y + 9.0F), ImVec2(mMax.x + 5.0F, mMax.y + 14.0F),
                        ScaleAlpha(kShadow, 0.62F), mRound + 5.0F);
    list->AddRectFilled(ImVec2(mMin.x - 2.0F, mMin.y - 2.0F), ImVec2(mMax.x + 2.0F, mMax.y + 2.0F),
                        WithAlpha(kSelectRim, 224), mRound + 2.0F);
    list->AddRectFilled(mMin, mMax, kPanel, mRound);
    list->AddRectFilled(mMin, ImVec2(mMax.x, mMin.y + modalHdrH), kPanelLight, mRound,
                        ImDrawFlags_RoundCornersTop);
    list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH), mMax, kFooterBg, mRound,
                        ImDrawFlags_RoundCornersBottom);
    list->AddRectFilled(ImVec2(mMin.x, mMin.y + modalHdrH - 1.0F),
                        ImVec2(mMax.x, mMin.y + modalHdrH + 0.5F), kDivider);
    list->AddRectFilled(ImVec2(mMin.x, mMin.y + modalHdrH + qualityBarH - 1.0F),
                        ImVec2(mMax.x, mMin.y + modalHdrH + qualityBarH + 0.5F), kDivider);
    list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH - 1.0F),
                        ImVec2(mMax.x, mMax.y - modalFootH + 0.5F), kDivider);

    // Header: "Texture packs" on left, pack summary pill on right.
    const float hdrTextSz = std::round(height * 0.0285F);
    DrawBodyText(list, fonts, hdrTextSz,
                 ImVec2(std::round(mMin.x + contentPadX),
                        std::round(mMin.y + (modalHdrH - hdrTextSz) * 0.50F)),
                 kSelectedText, "Texture packs");
    {
        std::string summaryText;
        if (totalItems == 1 && enabledCount == 1) {
            summaryText = "1 pack";
        } else {
            summaryText = std::to_string(enabledCount) + " / " + std::to_string(totalItems) + " active";
        }
        const bool showActiveDot = (!masterOff && enabledCount > 0);
        const float stSz = std::round(height * 0.0205F);
        const float pillH = std::round(modalHdrH * 0.58F);
        const float dotR = showActiveDot ? std::max(3.5F, pillH * 0.14F) : 0.0F;
        const float dotSpace = showActiveDot ? (dotR * 2.0F + pillH * 0.24F) : 0.0F;
        const float maxStW = std::max(60.0F, modalW * 0.42F - dotSpace);
        const float rawW = TextWidth(BodyFont(fonts, stSz), stSz, summaryText.c_str());
        const float drawSz = rawW > maxStW ? std::max(10.0F, stSz * (maxStW / rawW)) : stSz;
        const float txtW = TextWidth(BodyFont(fonts, drawSz), drawSz, summaryText.c_str());
        const float pillW = txtW + dotSpace + pillH * 0.85F;
        const float hdrMidY = mMin.y + modalHdrH * 0.5F;
        const ImVec2 pMax(std::round(mMax.x - contentPadX), std::round(hdrMidY + pillH * 0.5F));
        const ImVec2 pMin(std::round(pMax.x - pillW), std::round(hdrMidY - pillH * 0.5F));
        list->AddRectFilled(pMin, pMax, showActiveDot ? WithAlpha(kOn, 32) : kControlSurface, pillH * 0.48F);
        list->AddRect(pMin, pMax, showActiveDot ? WithAlpha(kOn, 185) : kDivider, pillH * 0.48F, 0, 1.0F);
        const float startX = (pMin.x + pMax.x - (txtW + dotSpace)) * 0.5F;
        if (showActiveDot) {
            list->AddCircleFilled(ImVec2(std::round(startX + dotR), hdrMidY), dotR, kOn, 16);
        }
        DrawBodyText(list, fonts, drawSz,
                     ImVec2(std::round(startX + dotSpace), std::round(hdrMidY - drawSz * 0.50F)),
                     showActiveDot ? kSelectedText : kNoteText, summaryText.c_str());
    }

    // Top Quality Bar: [L]  Off  |  Half  |  Full  [R]
    {
        const float barTop = mMin.y + modalHdrH;
        const float barMidY = barTop + qualityBarH * 0.5F;
        const float barAlpha = state.TexPackGrabbed ? 0.55F : 1.0F;
        const float shCapH = std::round(qualityBarH * 0.52F);
        const float shCapW = std::round(shCapH * 1.48F);
        const float shFontSz = std::round(shCapH * 0.62F);
        auto drawShoulderPill = [&](float xLeft, const char* txt) {
            const ImVec2 sMin(std::round(xLeft), std::round(barMidY - shCapH * 0.5F));
            const ImVec2 sMax(std::round(xLeft + shCapW), std::round(barMidY + shCapH * 0.5F));
            list->AddRectFilled(sMin, sMax, ScaleAlpha(kBadgeBg, barAlpha), shCapH * 0.45F);
            list->AddRect(sMin, sMax, ScaleAlpha(kBadgeBorder, barAlpha), shCapH * 0.45F, 0, 1.2F);
            const float tw = TextWidth(BodyFont(fonts, shFontSz), shFontSz, txt);
            DrawBodyText(list, fonts, shFontSz,
                         ImVec2(std::round((sMin.x + sMax.x - tw) * 0.5F),
                                std::round(barMidY - shFontSz * 0.50F)),
                         ScaleAlpha(ContrastTextOn(kBadgeBg), barAlpha), txt);
        };
        const float leftL = mMin.x + contentPadX;
        const float rightR = mMax.x - contentPadX - shCapW;
        drawShoulderPill(leftL, "L");
        drawShoulderPill(rightR, "R");

        const float innerLeft = leftL + shCapW + modalPad * 0.75F;
        const float innerRight = rightR - modalPad * 0.75F;
        const float pillGap = std::round(modalPad * 0.65F);
        constexpr std::array<const char*, 3> kQualityLabels{"Off", "Half", "Full"};
        const float pillW = std::floor(
            (innerRight - innerLeft - pillGap * static_cast<float>(kQualityLabels.size() - 1U)) /
            static_cast<float>(kQualityLabels.size()));
        const float pillH = std::round(qualityBarH * 0.66F);
        const float pillRad = pillH * 0.46F;
        const float qualTxtSz = std::round(height * 0.0215F);
        for (size_t qi = 0U; qi < kQualityLabels.size(); ++qi) {
            const bool isActive = (static_cast<int>(qi) == qualityMode);
            const ImVec2 pMin(std::round(innerLeft + static_cast<float>(qi) * (pillW + pillGap)),
                              std::round(barMidY - pillH * 0.5F));
            const ImVec2 pMax(pMin.x + pillW, pMin.y + pillH);
            const ImU32 pFill = isActive ? kControlSurfaceSel : kControlSurface;
            const ImU32 pBorder = isActive ? kSelectRim : kDivider;
            const ImU32 pInk = isActive ? kSelectedText : kControlText;
            list->AddRectFilled(pMin, pMax, ScaleAlpha(pFill, barAlpha), pillRad);
            list->AddRect(pMin, pMax, ScaleAlpha(pBorder, barAlpha), pillRad, 0, isActive ? 2.0F : 1.0F);

            const char* qLabel = kQualityLabels[qi];
            const float dotSpace = isActive ? (pillH * 0.46F) : 0.0F;
            const float maxTxtW = std::max(36.0F, pillW - pillH * 0.65F - dotSpace);
            const float rawW = TextWidth(BodyFont(fonts, qualTxtSz), qualTxtSz, qLabel);
            const float drawSz = rawW > maxTxtW ? std::max(10.0F, qualTxtSz * (maxTxtW / rawW)) : qualTxtSz;
            const float txtW = TextWidth(BodyFont(fonts, drawSz), drawSz, qLabel);
            const float startX = (pMin.x + pMax.x - (txtW + dotSpace)) * 0.5F;
            if (isActive) {
                const float dotR = std::max(3.5F, pillH * 0.14F);
                const ImU32 dotCol = (qi == 0U) ? kOff : kOn;
                list->AddCircleFilled(ImVec2(std::round(startX + dotR), barMidY), dotR,
                                      ScaleAlpha(dotCol, barAlpha), 16);
            }
            DrawBodyText(list, fonts, drawSz,
                         ImVec2(std::round(startX + dotSpace), std::round(barMidY - drawSz * 0.50F)),
                         ScaleAlpha(pInk, barAlpha), qLabel);
        }
    }

    // Quiet column/section datum strip above the pack sheet.
    const float sectionTop = mMin.y + modalHdrH + qualityBarH;
    const float listLeft = mMin.x + contentPadX;
    const bool hasScroll = totalItems > visCount;
    const float scrollTrackW = hasScroll ? std::max(4.0F, std::round(height * 0.0045F)) : 0.0F;
    const float listRight = mMax.x - contentPadX - (hasScroll ? (scrollTrackW + modalPad * 0.55F) : 0.0F);
    {
        const float secMidY = sectionTop + sectionHdrH * 0.56F;
        const float secSz = std::round(height * 0.0165F);
        DrawBodyText(list, fonts, secSz,
                     ImVec2(std::round(listLeft), std::round(secMidY - secSz * 0.50F)),
                     ScaleAlpha(kNoteText, 0.80F), "INSTALLED PACKS");
        if (totalItems >= 2) {
            const char* rightHint = state.TexPackGrabbed ? "Reordering priority..." : "Highest priority at top";
            const float rhW = TextWidth(BodyFont(fonts, secSz), secSz, rightHint);
            DrawBodyText(list, fonts, secSz,
                         ImVec2(std::round(listRight - rhW), std::round(secMidY - secSz * 0.50F)),
                         state.TexPackGrabbed ? kSelectRim : ScaleAlpha(kNoteText, 0.74F), rightHint);
        }
        list->AddLine(ImVec2(listLeft, std::round(sectionTop + sectionHdrH - 1.0F)),
                      ImVec2(listRight, std::round(sectionTop + sectionHdrH - 1.0F)),
                      ScaleAlpha(kDivider, 0.75F), 1.0F);
    }

    // Smooth toggle knob animation + scroll window.
    if (state.TexPackTogglePos.size() != state.TexPackItems.size()) {
        state.TexPackTogglePos.resize(state.TexPackItems.size());
        for (size_t i = 0U; i < state.TexPackItems.size(); ++i) {
            state.TexPackTogglePos[i] = state.TexPackItems[i].Enabled ? 1.0F : 0.0F;
        }
    } else {
        for (size_t i = 0U; i < state.TexPackItems.size(); ++i) {
            const float target = state.TexPackItems[i].Enabled ? 1.0F : 0.0F;
            state.TexPackTogglePos[i] += (target - state.TexPackTogglePos[i]) * smooth;
            if (std::fabs(target - state.TexPackTogglePos[i]) < 0.01F) {
                state.TexPackTogglePos[i] = target;
            }
        }
    }

    const int cursor = std::clamp(state.TexPackSelected, 0, totalItems - 1);
    int scrollTop = std::clamp(state.TexPackScroll, 0, std::max(0, totalItems - visCount));
    if (cursor < scrollTop) scrollTop = cursor;
    if (cursor >= scrollTop + visCount) scrollTop = cursor - visCount + 1;
    state.TexPackScroll = scrollTop;

    // Zero-pill-on-pill Pack Priority Sheet (unselected rows sit directly on kPanel
    // separated by 1px hairline dividers; only the focused/grabbed row lifts).
    const float listTop = sectionTop + sectionHdrH + listPadY;
    const float focusPadX = std::round(contentPadX * 0.28F);
    const float focusBarW = std::max(3.5F, std::round(height * 0.0042F));
    const float focusBarInset = std::round(itemH * 0.14F);
    const float cardRad = std::round(itemH * 0.20F);
    const float nameSz = std::round(std::min(itemH * 0.34F, height * 0.0245F));
    const float metaSz = std::round(std::min(itemH * 0.245F, height * 0.0185F));
    const float rankSz = std::round(std::min(itemH * 0.285F, height * 0.0205F));
    const float stateSz = std::round(std::min(itemH * 0.30F, height * 0.0215F));
    const float trackH = std::round(std::clamp(itemH * 0.36F, 18.0F, 30.0F));
    const float trackW = std::round(trackH * 1.88F);
    const float stateGap = std::round(trackH * 0.45F);
    const float maxStateLblW = std::max(TextWidth(BodyFont(fonts, stateSz), stateSz, "On"),
                                        TextWidth(BodyFont(fonts, stateSz), stateSz, "Off"));
    const float rankColW = std::max(std::round(itemH * 0.72F),
                                    TextWidth(BodyFont(fonts, rankSz), rankSz, "#99") + std::round(itemH * 0.30F));

    float iy = listTop;
    for (int vi = 0; vi < visCount; ++vi) {
        const int idx = scrollTop + vi;
        if (idx >= totalItems) break;
        const auto& entry = state.TexPackItems[static_cast<size_t>(idx)];
        const bool isFocused = (idx == cursor);
        const bool isGrabbed = isFocused && state.TexPackGrabbed;
        const float rowY = std::round(iy);
        const float iMidY = rowY + itemH * 0.5F;

        // Crisp 1px hairline divider between unselected rows (never touching the focused card).
        if (vi + 1 < visCount && (idx + 1) < totalItems && !isFocused && (idx + 1) != cursor) {
            const float divY = std::round(rowY + itemH + itemGap * 0.5F);
            list->AddLine(ImVec2(listLeft, divY), ImVec2(listRight, divY), kDivider, 1.0F);
        }

        // Focused or lifted grabbed card (drawn behind row content).
        if (isFocused) {
            const float liftExpandX = isGrabbed ? 2.0F : 0.0F;
            const ImVec2 fMin(listLeft - focusPadX - liftExpandX, rowY);
            const ImVec2 fMax(listRight + focusPadX + liftExpandX, rowY + itemH);
            if (isGrabbed) {
                list->AddRectFilled(ImVec2(fMin.x - 2.0F, fMin.y + 6.0F),
                                    ImVec2(fMax.x + 2.0F, fMax.y + 9.0F),
                                    ScaleAlpha(kShadow, 0.34F), cardRad + 2.0F);
                list->AddRectFilled(ImVec2(fMin.x, fMin.y + 3.5F),
                                    ImVec2(fMax.x, fMax.y + 5.5F),
                                    ScaleAlpha(kShadow, 0.56F), cardRad);
                list->AddRectFilled(fMin, fMax, kButtonSelected, cardRad);
                list->AddRectFilled(fMin, fMax, WithAlpha(kSelectRim, 28), cardRad);
                list->AddRect(fMin, fMax, kSelectRim, cardRad, 0,
                              std::max(2.0F, std::round(height * 0.0024F)));
            } else {
                list->AddRectFilled(ImVec2(fMin.x, fMin.y + 3.0F), ImVec2(fMax.x, fMax.y + 4.5F),
                                    ScaleAlpha(kShadow, 0.34F), cardRad);
                list->AddRectFilled(fMin, fMax, kButtonSelected, cardRad);
                list->AddRect(fMin, fMax, kSelectRim, cardRad, 0,
                              std::max(1.8F, std::round(height * 0.0020F)));
            }
            const float barH = std::round(itemH * (isGrabbed ? 0.62F : 0.54F));
            const float barX = fMin.x + focusBarInset;
            list->AddRectFilled(ImVec2(barX, std::round(iMidY - barH * 0.5F)),
                                ImVec2(barX + focusBarW, std::round(iMidY + barH * 0.5F)),
                                kSelectRim, focusBarW * 0.5F);
        }

        // Left Rank Column (#1, #2, ...; with vector up/down reorder arrows when grabbed).
        const float rankLeft = std::round(listLeft + std::max(0.0F, focusBarInset + focusBarW + itemH * 0.08F - focusPadX));
        const float rankCenterX = rankLeft + rankColW * 0.5F;
        char rankBuf[16];
        std::snprintf(rankBuf, sizeof(rankBuf), "#%d", idx + 1);
        const float rankTxtW = TextWidth(BodyFont(fonts, rankSz), rankSz, rankBuf);
        if (isGrabbed) {
            const float triH = std::max(5.0F, std::round(itemH * 0.11F));
            const float triW = triH * 1.45F;
            const float triGap = std::max(3.5F, std::round(itemH * 0.065F));
            const bool canUp = (idx > 0);
            const bool canDown = (idx + 1 < totalItems);
            const ImU32 upCol = canUp ? kSelectRim : ScaleAlpha(kNoteText, 0.28F);
            const ImU32 downCol = canDown ? kSelectRim : ScaleAlpha(kNoteText, 0.28F);
            const float upBaseY = std::round(iMidY - rankSz * 0.52F - triGap);
            list->AddTriangleFilled(ImVec2(rankCenterX, upBaseY - triH),
                                    ImVec2(rankCenterX - triW * 0.5F, upBaseY),
                                    ImVec2(rankCenterX + triW * 0.5F, upBaseY), upCol);
            DrawBodyText(list, fonts, rankSz,
                         ImVec2(std::round(rankCenterX - rankTxtW * 0.5F),
                                std::round(iMidY - rankSz * 0.50F)),
                         kSelectRim, rankBuf);
            const float downBaseY = std::round(iMidY + rankSz * 0.52F + triGap);
            list->AddTriangleFilled(ImVec2(rankCenterX, downBaseY + triH),
                                    ImVec2(rankCenterX - triW * 0.5F, downBaseY),
                                    ImVec2(rankCenterX + triW * 0.5F, downBaseY), downCol);
        } else {
            const bool isTopActive = (idx == 0 && entry.Enabled && !masterOff);
            if (isTopActive) {
                const float badgeH = std::round(itemH * 0.42F);
                const float badgeW = std::min(rankColW, std::max(badgeH * 1.42F, rankTxtW + badgeH * 0.68F));
                const ImVec2 bMin(std::round(rankCenterX - badgeW * 0.5F), std::round(iMidY - badgeH * 0.5F));
                const ImVec2 bMax(std::round(rankCenterX + badgeW * 0.5F), std::round(iMidY + badgeH * 0.5F));
                list->AddRectFilled(bMin, bMax, kSelectRim, badgeH * 0.45F);
                DrawBodyText(list, fonts, rankSz,
                             ImVec2(std::round(rankCenterX - rankTxtW * 0.5F),
                                    std::round(iMidY - rankSz * 0.50F)),
                             ContrastTextOn(kSelectRim), rankBuf);
            } else {
                const ImU32 rankInk = entry.Enabled
                                          ? (isFocused ? kSelectedText : ScaleAlpha(kNoteText, 0.88F))
                                          : ScaleAlpha(kNoteText, 0.48F);
                DrawBodyText(list, fonts, rankSz,
                             ImVec2(std::round(rankCenterX - rankTxtW * 0.5F),
                                    std::round(iMidY - rankSz * 0.50F)),
                             rankInk, rankBuf);
            }
        }

        // Right Column: Tactile Switch Toggle (dimmed gently when master quality is Off).
        const float toggleAlpha = masterOff ? 0.46F : 1.0F;
        const float t = state.TexPackTogglePos[static_cast<size_t>(idx)];
        const ImVec2 tMin(std::round(listRight - trackW), std::round(iMidY - trackH * 0.5F));
        const ImVec2 tMax(std::round(listRight), std::round(iMidY + trackH * 0.5F));
        const float tRad = trackH * 0.5F;
        const ImU32 trackCol = ScaleAlpha(LerpColour(kOff, kOn, t), toggleAlpha);
        list->AddRectFilled(tMin, tMax, trackCol, tRad);
        list->AddRect(tMin, tMax,
                      ScaleAlpha(entry.Enabled ? IM_COL32(255, 255, 255, 42) : WithAlpha(kBadgeBorder, 32), toggleAlpha),
                      tRad, 0, 1.0F);
        const float thumbR = trackH * 0.385F;
        const float thumbX = tMin.x + tRad + t * (trackW - trackH);
        list->AddCircleFilled(ImVec2(thumbX, iMidY + 1.5F), thumbR,
                              ScaleAlpha(IM_COL32(0, 0, 0, 58), toggleAlpha), 24);
        list->AddCircleFilled(ImVec2(thumbX, iMidY), thumbR, ScaleAlpha(kThumbFill, toggleAlpha), 24);

        const char* stateLabel = entry.Enabled ? "On" : "Off";
        const float stLblW = TextWidth(BodyFont(fonts, stateSz), stateSz, stateLabel);
        const ImU32 stCol = ScaleAlpha(entry.Enabled ? kOn : kNoteText, toggleAlpha);
        DrawBodyText(list, fonts, stateSz,
                     ImVec2(std::round(tMin.x - stateGap - stLblW), std::round(iMidY - stateSz * 0.50F)),
                     stCol, stateLabel);

        // Main Text Column: Pack DisplayName (primary) over Metadata (secondary).
        const float textLeft = std::round(rankLeft + rankColW + itemH * 0.22F);
        const float controlsLeft = tMin.x - stateGap - maxStateLblW;
        const float maxTextW = std::max(80.0F, controlsLeft - itemH * 0.28F - textLeft);

        const std::string& displayName = entry.DisplayName.empty() ? entry.Id : entry.DisplayName;
        const float rawNameW = TextWidth(BodyFont(fonts, nameSz), nameSz, displayName.c_str());
        const float drawNameSz = rawNameW > maxTextW ? std::max(11.0F, nameSz * (maxTextW / rawNameW)) : nameSz;
        const float nameAlpha = entry.Enabled ? (masterOff ? 0.72F : 1.0F) : 0.52F;
        const ImU32 nameCol = ScaleAlpha(isFocused ? kSelectedText : kText, nameAlpha);
        DrawBodyText(list, fonts, drawNameSz,
                     ImVec2(textLeft, std::round(rowY + itemH * 0.31F - drawNameSz * 0.50F)),
                     nameCol, displayName.c_str());

        const std::string metaLine = FormatTexturePackMetaLine(entry);
        const float rawMetaW = TextWidth(BodyFont(fonts, metaSz), metaSz, metaLine.c_str());
        const float drawMetaSz = rawMetaW > maxTextW ? std::max(10.0F, metaSz * (maxTextW / rawMetaW)) : metaSz;
        const float metaAlpha = entry.Enabled ? (masterOff ? 0.65F : 0.90F) : 0.48F;
        DrawBodyText(list, fonts, drawMetaSz,
                     ImVec2(textLeft, std::round(rowY + itemH * 0.70F - drawMetaSz * 0.50F)),
                     ScaleAlpha(kNoteText, metaAlpha), metaLine.c_str());

        iy += itemH + itemGap;
    }

    if (hasScroll) {
        const float trackX = mMax.x - contentPadX - scrollTrackW;
        const float trackTop = listTop;
        const float trackHScroll = listH;
        list->AddRectFilled(ImVec2(trackX, trackTop), ImVec2(trackX + scrollTrackW, trackTop + trackHScroll),
                            ScaleAlpha(kDivider, 0.55F), scrollTrackW * 0.5F);
        const float thumbH = std::max(24.0F, trackHScroll * (static_cast<float>(visCount) /
                                                             static_cast<float>(totalItems)));
        const float maxScroll = static_cast<float>(std::max<int>(1, totalItems - visCount));
        const float thumbY = trackTop + (trackHScroll - thumbH) * (static_cast<float>(scrollTop) / maxScroll);
        list->AddRectFilled(ImVec2(trackX, thumbY), ImVec2(trackX + scrollTrackW, thumbY + thumbH),
                            kSelectRim, scrollTrackW * 0.5F);
    }

    // Footer Band: Context-sensitive description line + hairline + right-aligned action hints.
    const float footTop = mMax.y - modalFootH;
    const float descMidY = footTop + modalDescH * 0.52F;
    const float hintsMidY = footTop + modalDescH + modalHintsH * 0.48F;
    const float footLeft = mMin.x + contentPadX;
    const float footRight = mMax.x - contentPadX;
    {
        const char* descText = nullptr;
        if (state.TexPackGrabbed) {
            descText = "Move pack up or down in priority, then press A to place";
        } else if (totalItems >= 2) {
            descText = "Top pack overrides lower packs.";
        } else {
            descText = "Add more packs as subfolders in textures/.";
        }
        const float noteSz = std::round(height * 0.0205F);
        const float accentW = std::max(3.0F, std::round(height * 0.0032F));
        const float accentH = std::round(noteSz * 0.92F);
        list->AddRectFilled(ImVec2(footLeft, std::round(descMidY - accentH * 0.5F)),
                            ImVec2(footLeft + accentW, std::round(descMidY + accentH * 0.5F)),
                            kSelectRim, accentW * 0.5F);
        const float textStartX = footLeft + accentW + std::round(noteSz * 0.55F);
        const float maxNoteW = std::max(40.0F, footRight - textStartX);
        const float rawNoteW = TextWidth(BodyFont(fonts, noteSz), noteSz, descText);
        const float drawNoteSz = rawNoteW > maxNoteW ? std::max(10.0F, noteSz * (maxNoteW / rawNoteW)) : noteSz;
        DrawBodyText(list, fonts, drawNoteSz,
                     ImVec2(textStartX, std::round(descMidY - drawNoteSz * 0.50F)),
                     kNoteText, descText);

        list->AddLine(ImVec2(footLeft, std::round(footTop + modalDescH)),
                      ImVec2(footRight, std::round(footTop + modalDescH)),
                      ScaleAlpha(kDivider, 0.55F), 1.0F);
    }

    {
        enum class BadgeKind : uint8_t { Circle, WideCap, VerticalStep };
        struct TexPrompt {
            const char* Cap = "";
            const char* Label = "";
            BadgeKind Kind = BadgeKind::Circle;
        };
        std::array<TexPrompt, 5> prompts{};
        size_t promptCount = 0U;
        if (state.TexPackGrabbed) {
            prompts[promptCount++] = {"", "Move", BadgeKind::VerticalStep};
            prompts[promptCount++] = {"A", "Drop", BadgeKind::Circle};
            prompts[promptCount++] = {"B", "Cancel", BadgeKind::Circle};
        } else if (totalItems >= 2) {
            prompts[promptCount++] = {"A", "Toggle", BadgeKind::Circle};
            prompts[promptCount++] = {"Y", "Reorder", BadgeKind::Circle};
            prompts[promptCount++] = {"L/R", "Quality", BadgeKind::WideCap};
            prompts[promptCount++] = {"X", "Reset", BadgeKind::Circle};
            prompts[promptCount++] = {"B", "Back", BadgeKind::Circle};
        } else {
            prompts[promptCount++] = {"A", "Toggle", BadgeKind::Circle};
            prompts[promptCount++] = {"L/R", "Quality", BadgeKind::WideCap};
            prompts[promptCount++] = {"B", "Back", BadgeKind::Circle};
        }

        float capSz = std::round(height * 0.0255F);
        float txtSz = std::round(height * 0.0195F);
        float capGap = std::round(capSz * 0.34F);
        float grpGap = std::round(capSz * 1.05F);
        const auto badgeWFor = [&](const TexPrompt& p, float cSz) {
            if (p.Kind == BadgeKind::VerticalStep) return std::round(cSz * 1.12F);
            if (p.Kind == BadgeKind::WideCap) return WideCapBadgeWidth(fonts, cSz, p.Cap);
            return cSz;
        };
        const auto measure = [&](float cSz, float tSz, float cGap, float gGap) {
            float total = 0.0F;
            for (size_t i = 0U; i < promptCount; ++i) {
                total += badgeWFor(prompts[i], cSz) + cGap + TextWidth(BodyFont(fonts, tSz), tSz, prompts[i].Label);
                if (i + 1U < promptCount) total += gGap;
            }
            return total;
        };
        float totalW = measure(capSz, txtSz, capGap, grpGap);
        const float maxW = std::max(160.0F, footRight - footLeft);
        if (totalW > maxW && totalW > 0.0F) {
            const float s = std::max(0.70F, maxW / totalW);
            capSz = std::max(14.0F, std::floor(capSz * s));
            txtSz = std::max(11.0F, std::floor(txtSz * s));
            capGap = std::max(4.0F, std::floor(capGap * s));
            grpGap = std::max(8.0F, std::floor(grpGap * s));
            totalW = measure(capSz, txtSz, capGap, grpGap);
        }
        float fx = std::max(footLeft, std::round(footRight - totalW));
        for (size_t i = 0U; i < promptCount; ++i) {
            const float bw = badgeWFor(prompts[i], capSz);
            const ImVec2 c(fx + bw * 0.5F, hintsMidY);
            if (prompts[i].Kind == BadgeKind::VerticalStep) {
                DrawVerticalStepBadge(list, c, capSz, kBadgeBg, kBadgeBorder);
            } else if (prompts[i].Kind == BadgeKind::WideCap) {
                DrawWideCapBadge(list, fonts, c, capSz, prompts[i].Cap, kBadgeBg, kBadgeBorder);
            } else {
                DrawButtonBadge(list, fonts, c, capSz, prompts[i].Cap, kBadgeBg, kBadgeBorder);
            }
            fx += bw + capGap;
            const float lw = TextWidth(BodyFont(fonts, txtSz), txtSz, prompts[i].Label);
            DrawBodyText(list, fonts, txtSz, ImVec2(fx, std::round(hintsMidY - txtSz * 0.50F)),
                         kNoteText, prompts[i].Label);
            fx += lw + grpGap;
        }
    }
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
    const auto discoveredTexturePacks =
        Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().DiscoveredPacks();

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
    constexpr size_t kMaxVisibleSlots = 9U;
    const size_t maxCatRows = hasTabs ? std::max<size_t>(5U, state.TheMenu.MaxCategoryRowCount())
                                      : std::max<size_t>(1U, state.TheMenu.ListedCount());
    const size_t slotCount = std::min<size_t>(maxCatRows, kMaxVisibleSlots);
    const float panelWidth = std::round(std::min(width * (hasTabs ? 0.80F : 0.66F), height * (hasTabs ? 1.42F : 1.18F)));
    const float sidebarW = hasTabs ? std::round(panelWidth * 0.255F) : 0.0F;
    const float headerH = std::round(height * 0.082F);
    const float bottomBandH = std::round(height * 0.126F);
    const float listPadY = std::round(height * 0.015F);
    const float maxPanelH = std::round(height * 0.860F);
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
    list->AddRectFilled(ImVec2(0.0F, 0.0F), ImVec2(width, height), kDim);
    {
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
        // Title ("Settings") centred cleanly inside the rail header.
        const char* title = "Settings";
        ImFont* titleFont = (theme.UseGameTitleFont && fonts.Title != nullptr)
                                ? fonts.Title
                                : (fonts.Body != nullptr ? fonts.Body : fonts.Title);
        const bool usingGameTitle = (titleFont != nullptr && titleFont == fonts.Title && fonts.Title != fonts.Body);
        const float baseTitleSz = std::round(height * (usingGameTitle ? 0.042F : 0.036F));
        const float maxTitleW = std::max(40.0F, sidebarW - railPadX * 2.2F);
        const float rawTitleW = TextWidth(titleFont, baseTitleSz, title);
        const float titleSize =
            rawTitleW > maxTitleW ? std::max(14.0F, std::floor(baseTitleSz * (maxTitleW / rawTitleW))) : baseTitleSz;
        const float titleW = TextWidth(titleFont, titleSize, title);
        const ImVec2 titlePos(std::round(panelMin.x + (sidebarW - titleW) * 0.5F),
                              std::round(panelMin.y + (headerH - titleSize) * 0.48F));
        if (theme.TitleDropShadow) {
            const float drop = std::max(1.5F, std::round(titleSize * 0.055F));
            DrawText(list, titleFont, titleSize, ImVec2(titlePos.x + drop, titlePos.y + drop),
                     IM_COL32(0, 0, 0, 175), title);
        }
        DrawText(list, titleFont, titleSize, titlePos, titleFont != nullptr ? kTitleText : kSidebarText, title);
        if (usingGameTitle) {
            // Subtle accent underline anchors the title lettering inside the rail header.
            const float ruleW = std::min(sidebarW - railPadX * 2.4F, titleW * 0.92F);
            const float ruleX = std::round(panelMin.x + (sidebarW - ruleW) * 0.5F);
            const float ruleY = std::round(std::min(headerEndY - 6.0F, titlePos.y + titleSize + 5.0F));
            const ImU32 ruleCol = ScaleAlpha(kSelectRim, 0.72F);
            list->AddRectFilled(ImVec2(ruleX, ruleY), ImVec2(ruleX + ruleW, ruleY + 2.0F), ruleCol, 1.0F);
        }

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

            const std::string catLabelText(StarboardCtr::TitleSettingCategoryLabel(
                StarboardCtr::GetTitleHooks().Settings, categories[c]));
            const char* catLabel = catLabelText.c_str();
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
        const std::string catHeader(StarboardCtr::TitleSettingCategoryLabel(
            StarboardCtr::GetTitleHooks().Settings, categories[activeCat]));
        DrawBodyText(list, fonts, catHdrSz,
                     ImVec2(rowLeft, std::round(panelMin.y + (headerH - catHdrSz) * 0.50F)),
                     kSelectedText, catHeader.c_str());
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
        std::string dynamicChipText;
        const char* chipText = value.Name.c_str();
        bool missingTexturePack = false;
        if (row.Key == "hd_textures") {
            if (!HasTexturePacksInstalled(discoveredTexturePacks)) {
                missingTexturePack = true;
                chipText = "No pack";
            } else {
                chipText = "Open";
            }
        }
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
        const bool hdTexturesSubmenu =
            (row.Key == "hd_textures" && !discoveredTexturePacks.empty());
        if (row.Values.size() == 1U || row.Key == "edit_miis" || row.Key == "check_updates" ||
            hdTexturesSubmenu) {
            ImU32 btnFill = selected ? kOther : kControlSurface;
            ImU32 btnBorder = selected ? WithAlpha(kOther, 220) : kDivider;
            ImU32 btnText = selected ? ContrastTextOn(kOther) : kControlText;
            const bool miiOpening =
                (row.Key == "edit_miis") && (state.MiiEditorPendingFrames > 0 || state.MiiEditorRequested);
            const bool isOpenAction =
                (row.Key == "edit_miis" || row.Key == "button_mapping" || hdTexturesSubmenu) && !miiOpening;
            const char* btnLabel =
                miiOpening ? "Opening..."
                           : ((row.Key == "edit_miis" || row.Key == "button_mapping") ? "Open" : chipText);
            if (row.Key == "reset_all_settings") {
                const ImU32 dangerCol = IM_COL32(214, 62, 62, 255);
                btnFill = selected ? dangerCol : kControlSurface;
                btnBorder = selected ? dangerCol : WithAlpha(dangerCol, 150);
                btnText = selected ? IM_COL32(255, 255, 255, 255) : dangerCol;
            }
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
            catNote = "Resolution, fog, upscaling, texture packs, and overlays";
        } else if (cat == "Appearance") {
            catNote = "Customise character and visual colour presets";
        } else if (cat == "Controls") {
            catNote = state.ControlConfig != nullptr
                          ? "Button mapping, menu shortcut, stick deadzones, and rumble"
                          : "Menu shortcut, button hints, and HD Rumble";
        } else if (cat == "Camera") {
            catNote = "Camera distance, axis inversion, and motion aiming";
        } else if (cat == "Audio") {
            catNote = "Adjust overall, music, and sound effect volume";
        } else if (cat == "Cheats") {
            catNote = "Optional gameplay modifiers and custom cheats";
        } else if (cat == "Save states") {
            catNote = "Save, load, overwrite, or delete snapshot slots";
        } else if (cat == "System") {
            const bool showSysMii = hooks.ShowMiiSettings && hooks.ShowSystemMiiSettings;
            if (showSysMii) {
                catNote = state.AvailableLanguages.size() > 1U
                              ? "Language, Mii selection, updates, and settings reset"
                              : "Mii selection, updates, and settings reset";
            } else {
                catNote = state.AvailableLanguages.size() > 1U
                              ? "Language, software updates, and settings reset"
                              : "Software updates and settings reset";
            }
        }
        const float accentW = std::max(3.0F, std::round(height * 0.0032F));
        const float accentH = std::round(noteSize * 0.92F);
        list->AddRectFilled(ImVec2(rowLeft, std::round(descMidY - accentH * 0.5F)),
                            ImVec2(rowLeft + accentW, std::round(descMidY + accentH * 0.5F)),
                            kSelectRim, accentW * 0.5F);
        const float textStartX = rowLeft + accentW + std::round(noteSize * 0.55F);
        const float maxNoteW = std::max(40.0F, rowRight - textStartX);
        // A title may word the line for its own category.
        const std::string titleNote(StarboardCtr::TitleSettingCategoryNote(
            StarboardCtr::GetTitleHooks().Settings, cat, catNote));
        catNote = titleNote.c_str();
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
            if (!HasTexturePacksInstalled(discoveredTexturePacks)) {
#if defined(__SWITCH__)
                dynamicNote = "No pack found in " + hooks.Identity.SwitchPath("textures/");
#else
                dynamicNote = "No pack found in textures/";
#endif
            } else if (discoveredTexturePacks.size() >= 2U) {
                dynamicNote = "Press A to manage texture packs, quality, and priority";
            } else if (discoveredTexturePacks.size() == 1U) {
                dynamicNote = "Press A to manage texture pack and quality";
            } else {
                dynamicNote = "Custom textures from textures/ (Half uses less memory)";
            }
            note = dynamicNote.c_str();
        }
        if (const int slotIdx = SavestateSlotIndexFromKey(rows[selected].Key); slotIdx >= 0) {
            const auto& slotInfo = state.SavestateSlotInfos[static_cast<size_t>(slotIdx)];
            note = slotInfo.Occupied
                       ? (slotIdx == 0
                              ? "Press A to overwrite, X to load, R to copy to a slot, or Y to delete"
                              : "Press A to overwrite, X to load, or Y to delete this slot")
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
                       ? "Adjust on-screen HUD size (docked mode)"
                       : "Adjust on-screen HUD size (handheld mode)";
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
    std::array<FooterPrompt, 5> prompts{};
    size_t promptCount = 0U;
    const char* change = sidebarFocused ? "Open" : "Change";
    const char* close = (hasTabs && !sidebarFocused) ? "Back" : "Close";
    bool isSavestateSlotRow = false;
    bool savestateSlotOccupied = false;
    bool savestateSlotIsQuick = false;
    bool isHdTexturesManageRow = false;
    bool isSliderRow = false;
    bool selectedCanReset = false;
    const bool anyResettableInTab = state.TheMenu.HasResettableInActiveCategory();
    if (!sidebarFocused) {
        if (const size_t selected = state.TheMenu.Selected(); selected < rows.size()) {
            if (const int slotIdx = SavestateSlotIndexFromKey(rows[selected].Key); slotIdx >= 0) {
                isSavestateSlotRow = true;
                savestateSlotOccupied = state.SavestateSlotInfos[static_cast<size_t>(slotIdx)].Occupied;
                savestateSlotIsQuick = (slotIdx == 0);
                change = savestateSlotOccupied ? "Overwrite" : "Save";
            } else if (rows[selected].Key == "hd_textures" && !discoveredTexturePacks.empty()) {
                isHdTexturesManageRow = true;
            } else if (rows[selected].Key == "edit_miis") {
                change = (state.MiiEditorPendingFrames > 0 || state.MiiEditorRequested) ? "Opening..." : "Open";
            } else if (rows[selected].Key == "button_mapping") {
                change = "Open";
            } else if (rows[selected].Key == "reset_all_settings") {
                change = "Reset";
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
            prompts[promptCount++] = {"X", "Load", false};
            if (savestateSlotIsQuick) {
                prompts[promptCount++] = {"R", "Copy", false};
            }
            prompts[promptCount++] = {"Y", "Delete", false};
        }
        prompts[promptCount++] = {"B", close, false};
    } else if (isHdTexturesManageRow) {
        prompts[promptCount++] = {"A", "Manage", false};
        if (!sidebarFocused && selectedCanReset) {
            prompts[promptCount++] = {"Y", "Reset", false};
        }
        if (!sidebarFocused && anyResettableInTab) {
            prompts[promptCount++] = {"X", "Reset tab", false};
        }
        prompts[promptCount++] = {"B", close, false};
    } else {
        prompts[promptCount++] = {"A", change, isSliderRow};
        if (!sidebarFocused && selectedCanReset) {
            prompts[promptCount++] = {"Y", "Reset", false};
        }
        if (!sidebarFocused && anyResettableInTab) {
            prompts[promptCount++] = {"X", "Reset tab", false};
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

    // --- Revamped Two-Column Switch-Style Controller Button Mapping Screen ---
    if (state.ButtonMapOpen && state.ControlConfig != nullptr) {
        const auto cfg = state.ControlConfig->Snapshot().Config;
        const auto mapped = ExtractMappedButtons(cfg);
        const auto defaultPreset = DefaultTitleButtonMappingPreset();
        const auto defaultMapped = PresetGamepadButtons(defaultPreset);
        const auto activePreset = DetectActiveButtonMappingPreset(cfg);
        const auto nowTp = std::chrono::steady_clock::now();
        const bool showFeedback = !state.ButtonMapFeedbackText.empty() && nowTp < state.ButtonMapFeedbackExpiresAt;

        list->AddRectFilled(ImVec2(0.0F, 0.0F), ImVec2(width, height), IM_COL32(0, 0, 0, 140));
        const float modalW = std::round(std::min(width * 0.86F, height * 1.50F));
        const float modalH = std::round(height * 0.88F);
        const ImVec2 mMin(std::round((width - modalW) * 0.5F), std::round((height - modalH) * 0.5F));
        const ImVec2 mMax(mMin.x + modalW, mMin.y + modalH);
        const float mRound = std::round(height * 0.020F);
        const float modalHdrH = std::round(height * 0.068F);
        const float modalFootH = std::round(height * 0.058F);
        const float modalPad = std::round(height * 0.018F);

        // Elevation shadow + crisp Switch modal frame.
        list->AddRectFilled(ImVec2(mMin.x - 5.0F, mMin.y + 9.0F), ImVec2(mMax.x + 5.0F, mMax.y + 14.0F),
                            ScaleAlpha(kShadow, 0.62F), mRound + 5.0F);
        list->AddRectFilled(ImVec2(mMin.x - 2.0F, mMin.y - 2.0F), ImVec2(mMax.x + 2.0F, mMax.y + 2.0F),
                            WithAlpha(kSelectRim, 224), mRound + 2.0F);
        list->AddRectFilled(mMin, mMax, kPanel, mRound);
        list->AddRectFilled(mMin, ImVec2(mMax.x, mMin.y + modalHdrH), kPanelLight, mRound,
                            ImDrawFlags_RoundCornersTop);
        list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH), mMax, kFooterBg, mRound,
                            ImDrawFlags_RoundCornersBottom);
        list->AddRectFilled(ImVec2(mMin.x, mMin.y + modalHdrH - 1.0F),
                            ImVec2(mMax.x, mMin.y + modalHdrH + 0.5F), kDivider);
        list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH - 1.0F),
                            ImVec2(mMax.x, mMax.y - modalFootH + 0.5F), kDivider);

        // Header: title on left, optional transient feedback / Custom badge on right.
        const float hdrTextSz = std::round(height * 0.0285F);
        DrawBodyText(list, fonts, hdrTextSz,
                     ImVec2(std::round(mMin.x + modalPad * 1.15F),
                            std::round(mMin.y + (modalHdrH - hdrTextSz) * 0.50F)),
                     kSelectedText, "Button mapping");
        {
            const bool isCustom = !activePreset.has_value() || *activePreset != defaultPreset;
            if (showFeedback || isCustom) {
                const std::string hdrBadge = showFeedback ? state.ButtonMapFeedbackText : std::string("Custom");
                const float stSz = std::round(height * 0.0205F);
                const float pillH = std::round(modalHdrH * 0.58F);
                const float maxStW = std::max(80.0F, modalW * 0.52F);
                const float rawW = TextWidth(BodyFont(fonts, stSz), stSz, hdrBadge.c_str());
                const float drawSz = rawW > maxStW ? std::max(10.0F, stSz * (maxStW / rawW)) : stSz;
                const float txtW = TextWidth(BodyFont(fonts, drawSz), drawSz, hdrBadge.c_str());
                const float pillW = txtW + pillH * 0.85F;
                const float hdrMidY = mMin.y + modalHdrH * 0.5F;
                const ImVec2 pMax(std::round(mMax.x - modalPad * 1.15F), std::round(hdrMidY + pillH * 0.5F));
                const ImVec2 pMin(std::round(pMax.x - pillW), std::round(hdrMidY - pillH * 0.5F));
                const ImU32 pFill = showFeedback ? kOn : kControlSurface;
                const ImU32 pInk = showFeedback ? ContrastTextOn(kOn) : kNoteText;
                list->AddRectFilled(pMin, pMax, pFill, pillH * 0.48F);
                list->AddRect(pMin, pMax, showFeedback ? kOn : kDivider, pillH * 0.48F, 0, 1.0F);
                DrawBodyText(list, fonts, drawSz,
                             ImVec2(std::round((pMin.x + pMax.x - txtW) * 0.5F),
                                    std::round(hdrMidY - drawSz * 0.50F)),
                             pInk, hdrBadge.c_str());
            }
        }

        // Two-Column Body: Left ~43% Authentic Switch Controller Diagram, Right ~57% Action List.
        const float bodyTop = mMin.y + modalHdrH + modalPad;
        const float bodyBottom = mMax.y - modalFootH - modalPad;
        const float innerW = modalW - modalPad * 2.0F;
        const float colGap = std::round(modalPad * 0.95F);
        const float leftColW = std::round((innerW - colGap) * 0.43F);
        const float leftColMinX = mMin.x + modalPad;
        const float leftColMaxX = leftColMinX + leftColW;
        const float rightColMinX = leftColMaxX + colGap;
        const float rightColMaxX = mMax.x - modalPad;

        const int totalItems = static_cast<int>(kButtonMapEntryCount);
        const int cursor = std::clamp(state.ButtonMapSelected, 0, totalItems - 1);
        const NativeGamepadButton highlightedBound = mapped[static_cast<size_t>(cursor)];
        const std::optional<NativeControlAction> selected3dsAction =
            kButtonMapEntries[static_cast<size_t>(cursor)].Action;
        const ControllerDiagramStyle activeDiagramStyle = DetectConnectedSwitchControllerStyle();

        // Left Column Card: Auto-Detected Switch Controller Silhouette + Live Highlights + Callout.
        {
            const ImVec2 cMin(leftColMinX, bodyTop);
            const ImVec2 cMax(leftColMaxX, bodyBottom);
            const float cRad = std::round(height * 0.015F);
            list->AddRectFilled(cMin, cMax, ScaleAlpha(kControlSurface, 0.72F), cRad);
            list->AddRect(cMin, cMax, kDivider, cRad, 0, 1.0F);

            const float cardTopHdrH = std::round(height * 0.052F);
            const float cardBotCapH = std::round(height * 0.068F);
            {
                const float viewAlpha = state.ButtonMapCapturing ? 0.45F : 1.0F;
                const float pillH = std::round(cardTopHdrH * 0.64F);
                const float pillMidY = cMin.y + cardTopHdrH * 0.54F;
                const float lblSz = std::round(height * 0.0175F);
                const char* viewLabel = ControllerDiagramStyleLabel(activeDiagramStyle);
                const float maxTextW = std::max(60.0F, (cMax.x - cMin.x) - modalPad * 1.8F);
                const float rawTW = TextWidth(BodyFont(fonts, lblSz), lblSz, viewLabel);
                const float drawSz = rawTW > maxTextW ? std::max(10.0F, lblSz * (maxTextW / rawTW)) : lblSz;
                const float txtW = TextWidth(BodyFont(fonts, drawSz), drawSz, viewLabel);
                const float pillW = std::min((cMax.x - cMin.x) - modalPad * 1.1F,
                                             txtW + pillH * 0.90F);
                const ImVec2 vMin(std::round((cMin.x + cMax.x - pillW) * 0.5F),
                                  std::round(pillMidY - pillH * 0.5F));
                const ImVec2 vMax(vMin.x + pillW, vMin.y + pillH);
                list->AddRectFilled(vMin, vMax, ScaleAlpha(kPanelLight, viewAlpha), pillH * 0.48F);
                list->AddRect(vMin, vMax, ScaleAlpha(kDivider, viewAlpha), pillH * 0.48F, 0, 1.1F);
                DrawBodyText(list, fonts, drawSz,
                             ImVec2(std::round((vMin.x + vMax.x - txtW) * 0.5F),
                                    std::round(pillMidY - drawSz * 0.50F)),
                             ScaleAlpha(kSelectedText, viewAlpha), viewLabel);
            }

            const bool capturingPulse = state.ButtonMapCapturing &&
                ((static_cast<int>(std::chrono::duration<float>(
                     nowTp - state.ButtonMapCaptureStartedAt).count() * 4.0F) % 2) == 0);
            DrawControllerDiagram(list, fonts,
                                  ImVec2(cMin.x + 8.0F, cMin.y + cardTopHdrH),
                                  ImVec2(cMax.x - 8.0F, cMax.y - cardBotCapH),
                                  activeDiagramStyle, highlightedBound, selected3dsAction,
                                  mapped, state.ButtonMapLiveButtons,
                                  kSelectRim, kOn, capturingPulse);

            // Bottom callout box inside controller card.
            const ImVec2 callMin(cMin.x + modalPad * 0.65F, cMax.y - cardBotCapH + 4.0F);
            const ImVec2 callMax(cMax.x - modalPad * 0.65F, cMax.y - modalPad * 0.60F);
            const float callRad = std::round((callMax.y - callMin.y) * 0.30F);
            list->AddRectFilled(callMin, callMax, state.ButtonMapCapturing ? kControlSurfaceSel : kPanelLight, callRad);
            list->AddRect(callMin, callMax, state.ButtonMapCapturing ? kOn : kDivider, callRad, 0,
                          state.ButtonMapCapturing ? 1.5F : 1.0F);

            std::string callout;
            if (state.ButtonMapCapturing) {
                callout = std::string("Rebinding ") + ButtonMapActionLabel(static_cast<size_t>(cursor));
            } else {
                callout = std::string(ButtonMapActionLabel(static_cast<size_t>(cursor))) +
                          "  ->  Switch " + SwitchGamepadButtonLabel(highlightedBound);
            }
            const float callSz = std::round(height * 0.0195F);
            const float maxCallW = std::max(40.0F, (callMax.x - callMin.x) - 16.0F);
            const float rawCallW = TextWidth(BodyFont(fonts, callSz), callSz, callout.c_str());
            const float drawCallSz = rawCallW > maxCallW ? std::max(10.0F, callSz * (maxCallW / rawCallW)) : callSz;
            const float callW = TextWidth(BodyFont(fonts, drawCallSz), drawCallSz, callout.c_str());
            DrawBodyText(list, fonts, drawCallSz,
                         ImVec2(std::round((callMin.x + callMax.x - callW) * 0.5F),
                                std::round((callMin.y + callMax.y - drawCallSz) * 0.50F)),
                         state.ButtonMapCapturing ? kSelectedText : kText, callout.c_str());
        }

        // Right Column: Scrollable 3DS Action -> Bound Switch Button List.
        {
            constexpr int kMaxVisible = 8;
            const int visCount = std::min(totalItems, kMaxVisible);
            int scrollTop = std::clamp(state.ButtonMapScroll, 0, std::max(0, totalItems - visCount));
            if (cursor < scrollTop) scrollTop = cursor;
            if (cursor >= scrollTop + visCount) scrollTop = cursor - visCount + 1;
            state.ButtonMapScroll = scrollTop;

            const bool hasScroll = totalItems > visCount;
            const float scrollTrackW = hasScroll ? std::max(4.0F, std::round(height * 0.0045F)) : 0.0F;
            const float itemLeft = rightColMinX;
            const float itemRight = rightColMaxX - (hasScroll ? (scrollTrackW + modalPad * 0.55F) : 0.0F);

            const float colHdrH = std::round(height * 0.028F);
            const float colHdrGap = std::max(4.0F, std::round(height * 0.007F));
            {
                const float hdrSz = std::round(height * 0.0155F);
                const float hdrMidY = bodyTop + colHdrH * 0.45F;
                DrawBodyText(list, fonts, hdrSz,
                             ImVec2(std::round(itemLeft + 8.0F), std::round(hdrMidY - hdrSz * 0.50F)),
                             ScaleAlpha(kNoteText, 0.80F), "3DS ACTION");
                const char* rHdr = "SWITCH BUTTON";
                const float rhW = TextWidth(BodyFont(fonts, hdrSz), hdrSz, rHdr);
                DrawBodyText(list, fonts, hdrSz,
                             ImVec2(std::round(itemRight - rhW - 8.0F), std::round(hdrMidY - hdrSz * 0.50F)),
                             ScaleAlpha(kNoteText, 0.80F), rHdr);
                list->AddLine(ImVec2(itemLeft, std::round(bodyTop + colHdrH - 1.0F)),
                              ImVec2(itemRight, std::round(bodyTop + colHdrH - 1.0F)),
                              ScaleAlpha(kDivider, 0.75F), 1.0F);
            }

            const float listTop = bodyTop + colHdrH + colHdrGap;
            const float bannerGap = state.ButtonMapCapturing ? std::round(modalPad * 0.55F) : 0.0F;
            const float bannerH = state.ButtonMapCapturing ? std::round(height * 0.052F) : 0.0F;
            const float listAvailH = std::max(100.0F, bodyBottom - listTop - bannerH - bannerGap);
            const float itemGap = std::max(4.0F, std::round(height * 0.0075F));
            const float itemH = std::floor((listAvailH - itemGap * static_cast<float>(std::max(0, visCount - 1))) /
                                           static_cast<float>(visCount));
            const float listH = static_cast<float>(visCount) * itemH +
                                static_cast<float>(std::max(0, visCount - 1)) * itemGap;
            const float itemTextSz = std::round(std::min(itemH * 0.44F, height * 0.0245F));
            const float pillTextSz = std::round(std::min(itemH * 0.40F, height * 0.0220F));
            const float itemRad = std::round(itemH * 0.24F);

            float iy = listTop;
            for (int vi = 0; vi < visCount; ++vi) {
                const int idx = scrollTop + vi;
                if (idx >= totalItems) break;
                const bool isFocused = !state.ButtonMapPresetFocused && (idx == cursor);
                const bool isCapturingRow =
                    state.ButtonMapCapturing &&
                    (kButtonMapEntries[static_cast<size_t>(idx)].Action == state.ButtonMapCaptureAction);
                const NativeGamepadButton bound = mapped[static_cast<size_t>(idx)];
                const bool isModified = (bound != defaultMapped[static_cast<size_t>(idx)]);

                const ImVec2 iMin(itemLeft, std::round(iy));
                const ImVec2 iMax(itemRight, std::round(iy + itemH));
                const float iMidY = (iMin.y + iMax.y) * 0.5F;
                if (isFocused || isCapturingRow) {
                    list->AddRectFilled(iMin, iMax, kControlSurfaceSel, itemRad);
                    list->AddRect(iMin, iMax, isCapturingRow ? kOn : kSelectRim, itemRad, 0, 2.0F);
                    const float barW = std::max(3.5F, std::round(height * 0.0040F));
                    const float barH = std::round(itemH * 0.54F);
                    list->AddRectFilled(ImVec2(iMin.x + 7.0F, std::round(iMidY - barH * 0.5F)),
                                        ImVec2(iMin.x + 7.0F + barW, std::round(iMidY + barH * 0.5F)),
                                        isCapturingRow ? kOn : kSelectRim, barW * 0.5F);
                } else {
                    list->AddRectFilled(iMin, iMax, ScaleAlpha(kControlSurface, 0.55F), itemRad);
                }

                // Right-side Switch button pill badge (or glowing capture prompt).
                const float pillH = std::round(itemH * 0.66F);
                const char* pillLabel = isCapturingRow ? "Press a button..." : SwitchGamepadButtonLabel(bound);
                const float pillTxtW = TextWidth(BodyFont(fonts, pillTextSz), pillTextSz, pillLabel);
                const float minPillW = isCapturingRow ? ((iMax.x - iMin.x) * 0.44F) : (itemH * 1.75F);
                const float pillW = std::min((iMax.x - iMin.x) * 0.58F,
                                             std::max(minPillW, pillTxtW + pillH * 0.90F));
                const ImVec2 pMax(iMax.x - std::round(itemH * 0.24F), std::round(iMidY + pillH * 0.5F));
                const ImVec2 pMin(pMax.x - pillW, std::round(iMidY - pillH * 0.5F));
                const float pRad = pillH * 0.46F;
                const bool liveDown = !isCapturingRow && IsLiveMenuButtonHeld(state.ButtonMapLiveButtons, bound);
                const ImU32 pFill = isCapturingRow ? kOn
                                                   : (liveDown ? kOn : (isFocused ? kSelectRim : kPanelLight));
                const ImU32 pBorder = isCapturingRow ? kOn
                                                     : (liveDown ? kOn : (isFocused ? kSelectRim : kDivider));
                const ImU32 pInk = (isCapturingRow || liveDown)
                                       ? ContrastTextOn(kOn)
                                       : (isFocused ? ContrastTextOn(kSelectRim) : kControlText);
                list->AddRectFilled(pMin, pMax, pFill, pRad);
                list->AddRect(pMin, pMax, pBorder, pRad, 0, (isFocused || isCapturingRow || liveDown) ? 1.5F : 1.0F);
                const float maxPillTxtW = std::max(24.0F, pillW - pillH * 0.55F);
                const float drawPillSz =
                    pillTxtW > maxPillTxtW ? std::max(10.0F, pillTextSz * (maxPillTxtW / pillTxtW)) : pillTextSz;
                const float drawnPillW = TextWidth(BodyFont(fonts, drawPillSz), drawPillSz, pillLabel);
                DrawBodyText(list, fonts, drawPillSz,
                             ImVec2(std::round((pMin.x + pMax.x - drawnPillW) * 0.5F),
                                    std::round(iMidY - drawPillSz * 0.50F)),
                             pInk, pillLabel);

                // Left-side 3DS action label + subtle modified indicator dot.
                const char* actionLabel = ButtonMapActionLabel(static_cast<size_t>(idx));
                const float lblX = std::round(iMin.x + itemH * 0.46F);
                const float modSpace = isModified ? (itemH * 0.34F) : 0.0F;
                const float maxLblW = std::max(40.0F, (pMin.x - itemH * 0.30F - modSpace) - lblX);
                const float rawW = TextWidth(BodyFont(fonts, itemTextSz), itemTextSz, actionLabel);
                const float drawSz = rawW > maxLblW ? std::max(10.0F, itemTextSz * (maxLblW / rawW)) : itemTextSz;
                DrawBodyText(list, fonts, drawSz, ImVec2(lblX, std::round(iMidY - drawSz * 0.50F)),
                             (isFocused || isCapturingRow) ? kSelectedText : kText, actionLabel);
                if (isModified) {
                    const float lblW = TextWidth(BodyFont(fonts, drawSz), drawSz, actionLabel);
                    const float dotR = std::max(3.0F, itemH * 0.085F);
                    list->AddCircleFilled(ImVec2(std::round(lblX + lblW + itemH * 0.22F), iMidY),
                                          dotR, kSelectRim, 14);
                }

                iy += itemH + itemGap;
            }

            if (hasScroll) {
                const float trackX = rightColMaxX - scrollTrackW;
                const float trackTop = listTop;
                const float trackH = listH;
                list->AddRectFilled(ImVec2(trackX, trackTop), ImVec2(trackX + scrollTrackW, trackTop + trackH),
                                    ScaleAlpha(kDivider, 0.55F), scrollTrackW * 0.5F);
                const float thumbH = std::max(24.0F, trackH * (static_cast<float>(visCount) /
                                                               static_cast<float>(totalItems)));
                const float maxScroll = static_cast<float>(std::max<int>(1, totalItems - visCount));
                const float thumbY = trackTop + (trackH - thumbH) * (static_cast<float>(scrollTop) / maxScroll);
                list->AddRectFilled(ImVec2(trackX, thumbY), ImVec2(trackX + scrollTrackW, thumbY + thumbH),
                                    kSelectRim, scrollTrackW * 0.5F);
            }

            if (state.ButtonMapCapturing) {
                const float bTop = std::round(bodyBottom - bannerH);
                const ImVec2 bMin(itemLeft, bTop);
                const ImVec2 bMax(rightColMaxX, bodyBottom);
                const float bRad = std::round(bannerH * 0.26F);
                const ImU32 bannerBorder = state.ButtonMapPendingB ? IM_COL32(236, 152, 48, 255) : kOn;
                list->AddRectFilled(bMin, bMax, ScaleAlpha(kControlSurfaceSel, 0.96F), bRad);
                list->AddRect(bMin, bMax, bannerBorder, bRad, 0, 1.6F);
                const float progH = std::max(3.0F, std::round(bannerH * 0.12F));
                float progFrac = 0.0F;
                if (state.ButtonMapPendingB) {
                    progFrac = std::clamp(
                        static_cast<float>(state.ButtonMapPendingBHoldSec / kButtonMapCancelHoldSeconds),
                        0.0F, 1.0F);
                } else {
                    const float elapsed =
                        std::chrono::duration<float>(nowTp - state.ButtonMapCaptureStartedAt).count();
                    progFrac = std::clamp(1.0F - elapsed / kButtonMapCaptureTimeoutSeconds, 0.0F, 1.0F);
                }
                const float progW = std::max(0.0F, (bMax.x - bMin.x - 10.0F) * progFrac);
                if (progW > 1.0F) {
                    list->AddRectFilled(ImVec2(bMin.x + 5.0F, bMax.y - progH - 3.0F),
                                        ImVec2(bMin.x + 5.0F + progW, bMax.y - 3.0F),
                                        bannerBorder, progH * 0.5F);
                }
                const char* capMsg = state.ButtonMapPendingB
                                         ? "Keep holding B to cancel, or release to bind B"
                                         : "Press a button... (hold B to cancel)";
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
        }

        // Footer legend: (-) 3DS/Switch view   (A) Rebind/Apply   (Y) Reset button   (X) Reset mapping   (B) Done
        {
            const float mFootMidY = mMax.y - modalFootH * 0.5F;
            float mCapSz = std::round(height * 0.0255F);
            float mFootSz = std::round(height * 0.0195F);
            if (state.ButtonMapCapturing) {
                const char* waitTxt = "Press any Switch button to bind  |  Hold B to cancel";
                const float wW = TextWidth(BodyFont(fonts, mFootSz), mFootSz, waitTxt);
                DrawBodyText(list, fonts, mFootSz,
                             ImVec2(std::round((mMin.x + mMax.x - wW) * 0.5F),
                                    std::round(mFootMidY - mFootSz * 0.50F)),
                             kNoteText, waitTxt);
            } else {
                struct MapPrompt {
                    const char* Cap;
                    const char* Label;
                };
                std::array<MapPrompt, 4> mPrompts{};
                size_t mCount = 0U;
                mPrompts[mCount++] = {"A", "Rebind"};
                mPrompts[mCount++] = {"Y", "Reset button"};
                mPrompts[mCount++] = {"X", "Reset all"};
                mPrompts[mCount++] = {"B", "Done"};

                float mCapGap = std::round(mCapSz * 0.34F);
                float mGrpGap = std::round(mCapSz * 1.05F);
                const auto measureMapPrompts = [&](float cSz, float tSz, float cGap, float gGap) {
                    float total = 0.0F;
                    for (size_t i = 0U; i < mCount; ++i) {
                        total += cSz + cGap + TextWidth(BodyFont(fonts, tSz), tSz, mPrompts[i].Label);
                        if (i + 1U < mCount) total += gGap;
                    }
                    return total;
                };
                float mPromptW = measureMapPrompts(mCapSz, mFootSz, mCapGap, mGrpGap);
                const float maxPW = std::max(160.0F, modalW - modalPad * 2.2F);
                if (mPromptW > maxPW && mPromptW > 0.0F) {
                    const float s = std::max(0.70F, maxPW / mPromptW);
                    mCapSz = std::max(14.0F, std::floor(mCapSz * s));
                    mFootSz = std::max(11.0F, std::floor(mFootSz * s));
                    mCapGap = std::max(4.0F, std::floor(mCapGap * s));
                    mGrpGap = std::max(8.0F, std::floor(mGrpGap * s));
                    mPromptW = measureMapPrompts(mCapSz, mFootSz, mCapGap, mGrpGap);
                }
                float mfx = std::round(mMax.x - modalPad * 1.15F - mPromptW);
                for (size_t i = 0U; i < mCount; ++i) {
                    DrawButtonBadge(list, fonts, ImVec2(mfx + mCapSz * 0.5F, mFootMidY), mCapSz,
                                    mPrompts[i].Cap, kBadgeBg, kBadgeBorder);
                    mfx += mCapSz + mCapGap;
                    const float lw = TextWidth(BodyFont(fonts, mFootSz), mFootSz, mPrompts[i].Label);
                    DrawBodyText(list, fonts, mFootSz,
                                 ImVec2(mfx, std::round(mFootMidY - mFootSz * 0.50F)),
                                 kNoteText, mPrompts[i].Label);
                    mfx += lw + mGrpGap;
                }
            }
        }
    }

    // --- Switch-Style Texture Packs Manager Sub-Screen ---
    if (state.TexPackOpen) {
        DrawTexturePacksScreen(state, width, height);
    }

    // --- Centered Copy Quick Save to Slot 1..4 Picker Modal ---
    if (state.CopyQuickModalOpen) {
        list->AddRectFilled(panelMin, panelMax, IM_COL32(0, 0, 0, 148), rounding);
        const float modalW = std::clamp(std::round(panelWidth * 0.50F), 320.0F, std::round(panelWidth * 0.72F));
        const float modalHdrH = std::round(height * 0.060F);
        const float modalPad = std::round(height * 0.020F);
        const float slotRowH = std::round(height * 0.056F);
        const float slotGap = std::max(4.0F, std::round(height * 0.008F));
        const float modalFootH = std::round(height * 0.048F);
        constexpr int kCopyTargetCount = kSavestateSlotCount - 1; // Slot 1..4
        const float listH = static_cast<float>(kCopyTargetCount) * slotRowH +
                            static_cast<float>(kCopyTargetCount - 1) * slotGap;
        const float modalH = modalHdrH + modalPad + listH + modalPad + modalFootH;
        const ImVec2 mMin(std::round(panelMin.x + (panelWidth - modalW) * 0.5F),
                          std::round(panelMin.y + (panelHeight - modalH) * 0.5F));
        const ImVec2 mMax(mMin.x + modalW, mMin.y + modalH);
        const float mRad = std::round(height * 0.018F);
        list->AddRectFilled(ImVec2(mMin.x + 4.0F, mMin.y + 8.0F), ImVec2(mMax.x + 4.0F, mMax.y + 8.0F),
                            kShadow, mRad);
        list->AddRectFilled(mMin, mMax, kPanel, mRad);
        list->AddRectFilled(mMin, ImVec2(mMax.x, mMin.y + modalHdrH), kPanelLight, mRad, ImDrawFlags_RoundCornersTop);
        list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH), mMax, kFooterBg, mRad,
                            ImDrawFlags_RoundCornersBottom);
        list->AddRect(mMin, mMax, kSelectRim, mRad, 0, 2.0F);
        list->AddLine(ImVec2(mMin.x + 1.0F, mMin.y + modalHdrH), ImVec2(mMax.x - 1.0F, mMin.y + modalHdrH),
                      kDivider, 1.0F);
        list->AddLine(ImVec2(mMin.x + 1.0F, mMax.y - modalFootH), ImVec2(mMax.x - 1.0F, mMax.y - modalFootH),
                      kDivider, 1.0F);

        const float hdrSz = std::round(height * 0.0265F);
        DrawBodyText(list, fonts, hdrSz,
                     ImVec2(std::round(mMin.x + modalPad * 1.15F),
                            std::round(mMin.y + (modalHdrH - hdrSz) * 0.50F)),
                     kSelectedText, "Copy Quick save to slot");

        const float itemLeft = mMin.x + modalPad * 1.15F;
        const float itemRight = mMax.x - modalPad * 1.15F;
        const float itemTextSz = std::round(height * 0.0235F);
        const float statusSz = std::round(height * 0.0195F);
        const float itemRad = std::round(slotRowH * 0.24F);
        float sy = mMin.y + modalHdrH + modalPad;
        const int chosenSlot = std::clamp(state.CopyQuickModalCursor, 1, kSavestateSlotCount - 1);
        for (int s = 1; s < kSavestateSlotCount; ++s) {
            const bool sel = (s == chosenSlot);
            const auto& info = state.SavestateSlotInfos[static_cast<size_t>(s)];
            const ImVec2 rMin(itemLeft, std::round(sy));
            const ImVec2 rMax(itemRight, std::round(sy + slotRowH));
            const float rMidY = (rMin.y + rMax.y) * 0.5F;
            list->AddRectFilled(rMin, rMax, sel ? kControlSurfaceSel : ScaleAlpha(kControlSurface, 0.55F), itemRad);
            if (sel) {
                list->AddRect(rMin, rMax, kSelectRim, itemRad, 0, 2.0F);
            }
            DrawBodyText(list, fonts, itemTextSz,
                         ImVec2(std::round(rMin.x + slotRowH * 0.36F), std::round(rMidY - itemTextSz * 0.50F)),
                         sel ? kSelectedText : kText, kSavestateSlotLabels[static_cast<size_t>(s)]);
            const char* st = info.StatusText.c_str();
            const float stW = TextWidth(BodyFont(fonts, statusSz), statusSz, st);
            DrawBodyText(list, fonts, statusSz,
                         ImVec2(std::round(rMax.x - stW - slotRowH * 0.36F), std::round(rMidY - statusSz * 0.50F)),
                         info.Occupied ? kOn : kNoteText, st);
            sy += slotRowH + slotGap;
        }

        const float fMidY = mMax.y - modalFootH * 0.5F;
        const float fCap = std::round(height * 0.024F);
        const float fTxt = std::round(height * 0.0195F);
        const float fGap = std::round(fCap * 0.34F);
        const float fGrp = std::round(fCap * 1.05F);
        const float copyW = fCap + fGap + TextWidth(BodyFont(fonts, fTxt), fTxt, "Copy");
        const float cancelW = fCap + fGap + TextWidth(BodyFont(fonts, fTxt), fTxt, "Cancel");
        float cx = std::round(mMax.x - modalPad * 1.15F - (copyW + fGrp + cancelW));
        DrawButtonBadge(list, fonts, ImVec2(cx + fCap * 0.5F, fMidY), fCap, "A", kBadgeBg, kBadgeBorder);
        cx += fCap + fGap;
        DrawBodyText(list, fonts, fTxt, ImVec2(cx, std::round(fMidY - fTxt * 0.50F)), kNoteText, "Copy");
        cx += TextWidth(BodyFont(fonts, fTxt), fTxt, "Copy") + fGrp;
        DrawButtonBadge(list, fonts, ImVec2(cx + fCap * 0.5F, fMidY), fCap, "B", kBadgeBg, kBadgeBorder);
        cx += fCap + fGap;
        DrawBodyText(list, fonts, fTxt, ImVec2(cx, std::round(fMidY - fTxt * 0.50F)), kNoteText, "Cancel");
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

namespace {

struct MiiFavRgb {
    uint8_t R;
    uint8_t G;
    uint8_t B;
};

constexpr MiiFavRgb kMiiFavouriteRgb[12] = {
    {210, 30, 20},   {255, 110, 25},  {255, 216, 31},  {120, 210, 32},
    {0, 120, 48},    {10, 72, 180},   {58, 170, 226},  {246, 92, 125},
    {115, 40, 173},  {72, 56, 24},    {224, 224, 224}, {24, 24, 20},
};

inline MiiFavRgb MiiEntryFavRgb(const StarboardCtr::StarboardMiiEntry& entry) noexcept {
    uint8_t fav = 0U;
    if (entry.SwitchInfo.has_value()) {
        fav = entry.SwitchInfo->FavouriteColour;
    } else if (entry.Cfsd.size() >= 0x1AU) {
        const uint16_t details = static_cast<uint16_t>(
            entry.Cfsd[0x18U] | (static_cast<uint16_t>(entry.Cfsd[0x19U]) << 8U));
        fav = static_cast<uint8_t>((details >> 10U) & 0x0FU);
    }
    return kMiiFavouriteRgb[fav % 12U];
}

constexpr int kMiiPickerCols = 4;
constexpr int kMiiPickerVisibleRows = 2;
constexpr uint32_t kMiiPickerAtlasCellSize = 128U;
constexpr uint32_t kMiiPickerAtlasMaxEntries = 64U;

void RebuildMiiPickerAtlasIfNeeded(State& state) {
    if (!state.MiiPickerAtlasDirty) return;
    state.MiiPickerAtlasDirty = false;

    const auto clearAtlas = [&]() {
        if (state.MiiPickerAtlasTexId != 0U) {
            Fast::Deko3dUnregisterImGuiTexture(state.MiiPickerAtlasTexId);
            state.MiiPickerAtlasTexId = 0U;
        }
        state.MiiPickerAtlasCols = 0U;
        state.MiiPickerAtlasRows = 0U;
        state.MiiPickerAtlasCount = 0U;
    };

    const uint32_t count = static_cast<uint32_t>(
        std::min<size_t>(state.MiiPickerEntries.size(), kMiiPickerAtlasMaxEntries));
    if (count == 0U) {
        clearAtlas();
        return;
    }

    const uint32_t cols = std::min<uint32_t>(count, 8U);
    const uint32_t rows = (count + cols - 1U) / cols;
    const uint32_t atlasW = cols * kMiiPickerAtlasCellSize;
    const uint32_t atlasH = rows * kMiiPickerAtlasCellSize;
    std::vector<uint8_t> atlas(static_cast<size_t>(atlasW) * atlasH * 4U, 0U);

    bool anyRealModel = false;
    std::vector<uint8_t> cell;
    for (uint32_t i = 0U; i < count; ++i) {
        bool usedReal = false;
        if (!StarboardCtr::MiiBridge::RenderEntryPortraitRgba8(
                state.MiiPickerEntries[i], kMiiPickerAtlasCellSize, cell, &usedReal) ||
            !usedReal ||
            cell.size() != static_cast<size_t>(kMiiPickerAtlasCellSize) * kMiiPickerAtlasCellSize * 4U) {
            continue;
        }
        anyRealModel = true;
        const uint32_t dstCol = i % cols;
        const uint32_t dstRow = i / cols;
        for (uint32_t y = 0U; y < kMiiPickerAtlasCellSize; ++y) {
            const size_t srcOff = static_cast<size_t>(y) * kMiiPickerAtlasCellSize * 4U;
            const size_t dstOff =
                (static_cast<size_t>(dstRow * kMiiPickerAtlasCellSize + y) * atlasW +
                 dstCol * kMiiPickerAtlasCellSize) * 4U;
            std::memcpy(atlas.data() + dstOff, cell.data() + srcOff,
                        static_cast<size_t>(kMiiPickerAtlasCellSize) * 4U);
        }
    }

    if (!anyRealModel) {
        clearAtlas();
        std::fprintf(stderr, "STARBOARD_MII picker_atlas unavailable (count=%u, no MiiModel archive)\n", count);
        return;
    }

    state.MiiPickerAtlasTexId = Fast::Deko3dRegisterImGuiRgba8Texture(
        state.MiiPickerAtlasTexId, atlas.data(), atlasW, atlasH);
    state.MiiPickerAtlasCols = cols;
    state.MiiPickerAtlasRows = rows;
    state.MiiPickerAtlasCount = count;
    std::fprintf(stderr, "STARBOARD_MII picker_atlas count=%u size=%ux%u real=1 tex=0x%x\n",
                 count, atlasW, atlasH, state.MiiPickerAtlasTexId);
}

} // namespace

void DrawMiiPicker(State& state, float width, float height) {
    RebuildMiiPickerAtlasIfNeeded(state);
    const auto& theme = StarboardCtr::GetTitleHooks().MenuTheme;
    const GameFonts& fonts = state.Fonts;
    ImDrawList* list = ImGui::GetForegroundDrawList();

    const ImU32 kDim = theme.Dim;
    const ImU32 kShadow = theme.Shadow;
    const ImU32 kPanel = theme.Panel;
    const ImU32 kPanelLight = theme.PanelLight;
    const ImU32 kFooterBg = theme.FooterBg;
    const ImU32 kSelectRim = theme.SelectRim;
    const ImU32 kText = theme.Text;
    const ImU32 kSelectedText = theme.SelectedText;
    const ImU32 kNoteText = theme.NoteText;
    const ImU32 kOn = theme.AccentOn;
    const ImU32 kDivider = theme.Divider;
    const ImU32 kControlSurface = theme.ControlSurface;
    const ImU32 kBadgeBg = theme.BadgeBg;
    const ImU32 kBadgeBorder = theme.BadgeBorder;

    // Soft dimmed backdrop with subtle edge vignette.
    list->AddRectFilled(ImVec2(0.0F, 0.0F), ImVec2(width, height), kDim);
    {
        const float vigH = std::round(height * 0.16F);
        list->AddRectFilledMultiColor(ImVec2(0.0F, 0.0F), ImVec2(width, vigH),
                                      IM_COL32(0, 0, 0, 58), IM_COL32(0, 0, 0, 58),
                                      IM_COL32(0, 0, 0, 0), IM_COL32(0, 0, 0, 0));
        list->AddRectFilledMultiColor(ImVec2(0.0F, height - vigH), ImVec2(width, height),
                                      IM_COL32(0, 0, 0, 0), IM_COL32(0, 0, 0, 0),
                                      IM_COL32(0, 0, 0, 68), IM_COL32(0, 0, 0, 68));
    }

    const int totalItems = static_cast<int>(state.MiiPickerEntries.size());
    const int totalRows = std::max(1, (totalItems + kMiiPickerCols - 1) / kMiiPickerCols);
    const int visRows = std::min(totalRows, kMiiPickerVisibleRows);
    const bool openingEditor = (state.MiiEditorPendingFrames > 0 || state.MiiEditorRequested);

    // Nintendo Switch Mii selector layout: square face cards arranged in rows
    // with full Mii names centred underneath each square.
    const float modalW = std::round(std::clamp(width * 0.70F, 520.0F, height * 1.24F));
    const float modalHdrH = std::round(height * 0.072F);
    const float modalPad = std::round(height * 0.024F);
    const float modalFootH = std::round(height * 0.058F);
    const float colGap = std::round(height * 0.022F);
    const float rowGap = std::round(height * 0.022F);
    const bool hasScroll = totalRows > visRows;
    const float scrollTrackW = hasScroll ? std::max(4.0F, std::round(height * 0.0045F)) : 0.0F;
    const float gridW = modalW - modalPad * 2.0F - (hasScroll ? (scrollTrackW + modalPad * 0.60F) : 0.0F);
    const float sqSize = std::floor(std::min(
        (gridW - colGap * static_cast<float>(kMiiPickerCols - 1)) / static_cast<float>(kMiiPickerCols),
        height * 0.255F));
    const float nameBandH = std::round(height * 0.040F);
    const float cellH = sqSize + nameBandH;
    const float gridH = static_cast<float>(visRows) * cellH +
                        static_cast<float>(std::max(0, visRows - 1)) * rowGap;
    const float modalH = modalHdrH + modalPad + gridH + modalPad + modalFootH;

    const ImVec2 mMin(std::round((width - modalW) * 0.5F), std::round((height - modalH) * 0.5F));
    const ImVec2 mMax(mMin.x + modalW, mMin.y + modalH);
    const float mRound = std::round(height * 0.020F);

    // Elevation shadow + Switch card frame.
    list->AddRectFilled(ImVec2(mMin.x - 5.0F, mMin.y + 9.0F), ImVec2(mMax.x + 5.0F, mMax.y + 14.0F),
                        ScaleAlpha(kShadow, 0.62F), mRound + 5.0F);
    list->AddRectFilled(ImVec2(mMin.x - 2.0F, mMin.y - 2.0F), ImVec2(mMax.x + 2.0F, mMax.y + 2.0F),
                        WithAlpha(kSelectRim, 224), mRound + 2.0F);
    list->AddRectFilled(mMin, mMax, kPanel, mRound);
    list->AddRectFilled(mMin, ImVec2(mMax.x, mMin.y + modalHdrH), kPanelLight, mRound,
                        ImDrawFlags_RoundCornersTop);
    list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH), mMax, kFooterBg, mRound,
                        ImDrawFlags_RoundCornersBottom);
    list->AddRectFilled(ImVec2(mMin.x, mMin.y + modalHdrH - 1.0F),
                        ImVec2(mMax.x, mMin.y + modalHdrH + 0.5F), kDivider);
    list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH - 1.0F),
                        ImVec2(mMax.x, mMax.y - modalFootH + 0.5F), kDivider);

    const int cursor = totalItems > 0 ? std::clamp(state.MiiPickerSelected, 0, totalItems - 1) : 0;
    const int cursorRow = cursor / kMiiPickerCols;
    int scrollRow = std::clamp(state.MiiPickerScroll, 0, std::max(0, totalRows - visRows));
    if (cursorRow < scrollRow) scrollRow = cursorRow;
    if (cursorRow >= scrollRow + visRows) scrollRow = cursorRow - visRows + 1;
    state.MiiPickerScroll = scrollRow;

    // Header: clean Switch-style title only (no distracting item counter).
    const std::string& title = state.MiiPickerTitle.empty()
                                   ? std::string("Select a Mii")
                                   : state.MiiPickerTitle;
    const float hdrSz = std::round(height * 0.0285F);
    const float maxTitleW = std::max(80.0F, modalW - modalPad * 2.2F);
    const float rawTitleW = TextWidth(BodyFont(fonts, hdrSz), hdrSz, title.c_str());
    const float drawTitleSz = rawTitleW > maxTitleW ? std::max(11.0F, hdrSz * (maxTitleW / rawTitleW)) : hdrSz;
    DrawBodyText(list, fonts, drawTitleSz,
                 ImVec2(std::round(mMin.x + modalPad * 1.05F),
                        std::round(mMin.y + (modalHdrH - drawTitleSz) * 0.50F)),
                 kSelectedText, title.c_str());

    // Centre the columns horizontally inside the grid area.
    const int shownCols = std::min(kMiiPickerCols, std::max(1, totalItems));
    const float usedRowW = static_cast<float>(shownCols) * sqSize +
                           static_cast<float>(std::max(0, shownCols - 1)) * colGap;
    const float gridLeft = std::round(mMin.x + modalPad + (gridW - usedRowW) * 0.5F);
    const float gridTop = std::round(mMin.y + modalHdrH + modalPad);
    const float sqRad = std::round(sqSize * 0.10F);
    const float nameSz = std::round(height * 0.0225F);

    for (int vr = 0; vr < visRows; ++vr) {
        const int rowIdx = scrollRow + vr;
        const float cyTop = std::round(gridTop + static_cast<float>(vr) * (cellH + rowGap));
        for (int col = 0; col < kMiiPickerCols; ++col) {
            const int idx = rowIdx * kMiiPickerCols + col;
            if (idx >= totalItems) break;
            const auto& entry = state.MiiPickerEntries[static_cast<size_t>(idx)];
            const bool isFocused = (idx == cursor);

            const float cxLeft = std::round(gridLeft + static_cast<float>(col) * (sqSize + colGap));
            const ImVec2 sqMin(cxLeft, cyTop);
            const ImVec2 sqMax(cxLeft + sqSize, cyTop + sqSize);

            // Switch-style square Mii card with soft elevation + clean light portrait tile.
            if (isFocused) {
                const float g = std::max(4.0F, std::round(sqSize * 0.032F));
                list->AddRectFilled(ImVec2(sqMin.x - g, sqMin.y - g),
                                    ImVec2(sqMax.x + g, sqMax.y + g),
                                    WithAlpha(kSelectRim, 72), sqRad + g);
            }
            list->AddRectFilled(ImVec2(sqMin.x, sqMin.y + 3.0F), ImVec2(sqMax.x, sqMax.y + 4.0F),
                                IM_COL32(0, 0, 0, 42), sqRad);
            const ImU32 tileBg = isFocused ? IM_COL32(252, 253, 255, 255) : IM_COL32(240, 242, 247, 255);
            list->AddRectFilled(sqMin, sqMax, tileBg, sqRad);

            // Soft subtle bottom favourite-colour tint gradient inside the Switch portrait square.
            const MiiFavRgb favRgb = MiiEntryFavRgb(entry);
            list->AddRectFilledMultiColor(
                ImVec2(sqMin.x + 2.0F, sqMin.y + sqSize * 0.45F),
                ImVec2(sqMax.x - 2.0F, sqMax.y - 2.0F),
                IM_COL32(favRgb.R, favRgb.G, favRgb.B, 0),
                IM_COL32(favRgb.R, favRgb.G, favRgb.B, 0),
                IM_COL32(favRgb.R, favRgb.G, favRgb.B, 28),
                IM_COL32(favRgb.R, favRgb.G, favRgb.B, 28));

            // Render real 3D Switch Mii portrait from the console MiiModel atlas when available,
            // or a clean monogram badge on firmwareless emulators without the system archive.
            list->PushClipRect(ImVec2(sqMin.x + 2.0F, sqMin.y + 2.0F),
                               ImVec2(sqMax.x - 2.0F, sqMax.y - 2.0F), true);
            if (state.MiiPickerAtlasTexId != 0U &&
                state.MiiPickerAtlasCols > 0U &&
                state.MiiPickerAtlasRows > 0U &&
                static_cast<uint32_t>(idx) < state.MiiPickerAtlasCount) {
                const uint32_t aCol = static_cast<uint32_t>(idx) % state.MiiPickerAtlasCols;
                const uint32_t aRow = static_cast<uint32_t>(idx) / state.MiiPickerAtlasCols;
                const float atlasW = static_cast<float>(state.MiiPickerAtlasCols * kMiiPickerAtlasCellSize);
                const float atlasH = static_cast<float>(state.MiiPickerAtlasRows * kMiiPickerAtlasCellSize);
                const float cellF = static_cast<float>(kMiiPickerAtlasCellSize);
                const float u0 = (static_cast<float>(aCol) * cellF + 0.5F) / atlasW;
                const float u1 = (static_cast<float>(aCol + 1U) * cellF - 0.5F) / atlasW;
                const float v0 = (static_cast<float>(aRow) * cellF + 0.5F) / atlasH;
                const float v1 = (static_cast<float>(aRow + 1U) * cellF - 0.5F) / atlasH;
                const float padX = std::round(sqSize * 0.02F);
                const float padTop = std::round(sqSize * 0.03F);
                list->AddImage((ImTextureID)(uintptr_t)state.MiiPickerAtlasTexId,
                               ImVec2(sqMin.x + padX, sqMin.y + padTop),
                               ImVec2(sqMax.x - padX, sqMax.y - 1.0F),
                               ImVec2(u0, v0), ImVec2(u1, v1), IM_COL32(255, 255, 255, 255));
            } else {
                const ImVec2 center(std::round(sqMin.x + sqSize * 0.5F),
                                    std::round(sqMin.y + sqSize * 0.5F));
                const float badgeR = std::round(sqSize * 0.30F);
                const ImU32 favCol = IM_COL32(favRgb.R, favRgb.G, favRgb.B, 235);
                list->AddCircleFilled(center, badgeR, favCol, 32);
                char initial[2] = {'M', '\0'};
                if (!entry.DisplayName.empty()) {
                    unsigned char ch = static_cast<unsigned char>(entry.DisplayName[0]);
                    if (ch >= 'a' && ch <= 'z') ch = static_cast<unsigned char>(ch - 'a' + 'A');
                    if (ch >= 0x20U && ch <= 0x7EU) initial[0] = static_cast<char>(ch);
                }
                const float initSz = std::round(badgeR * 1.10F);
                const float initW = TextWidth(BodyFont(fonts, initSz), initSz, initial);
                DrawBodyText(list, fonts, initSz,
                             ImVec2(std::round(center.x - initW * 0.5F),
                                    std::round(center.y - initSz * 0.52F)),
                             ContrastTextOn(favCol), initial);
            }
            list->PopClipRect();

            // Crisp Switch-style border around the square tile.
            if (isFocused) {
                list->AddRect(sqMin, sqMax, kSelectRim, sqRad, 0, std::max(3.0F, std::round(sqSize * 0.026F)));
            } else {
                list->AddRect(sqMin, sqMax, ScaleAlpha(kDivider, 0.90F), sqRad, 0, 1.2F);
            }

            // Full Mii name centred cleanly underneath the square card.
            const char* nameStr = entry.DisplayName.empty() ? "Mii" : entry.DisplayName.c_str();
            const float maxNameW = sqSize + colGap * 0.45F;
            const float rawNameW = TextWidth(BodyFont(fonts, nameSz), nameSz, nameStr);
            const float drawNameSz =
                rawNameW > maxNameW ? std::max(11.0F, nameSz * (maxNameW / rawNameW)) : nameSz;
            const float finalNameW = TextWidth(BodyFont(fonts, drawNameSz), drawNameSz, nameStr);
            const float nameY = std::round(sqMax.y + (nameBandH - drawNameSz) * 0.56F);
            DrawBodyText(list, fonts, drawNameSz,
                         ImVec2(std::round(cxLeft + (sqSize - finalNameW) * 0.5F), nameY),
                         isFocused ? kSelectedText : kText, nameStr);
        }
    }

    if (hasScroll) {
        const float trackX = mMax.x - modalPad - scrollTrackW;
        const float trackTop = gridTop;
        const float trackH = gridH;
        list->AddRectFilled(ImVec2(trackX, trackTop), ImVec2(trackX + scrollTrackW, trackTop + trackH),
                            ScaleAlpha(kDivider, 0.55F), scrollTrackW * 0.5F);
        const float thumbH = std::max(24.0F, trackH * (static_cast<float>(visRows) /
                                                       static_cast<float>(totalRows)));
        const float maxScroll = static_cast<float>(std::max<int>(1, totalRows - visRows));
        const float thumbY = trackTop + (trackH - thumbH) * (static_cast<float>(scrollRow) / maxScroll);
        list->AddRectFilled(ImVec2(trackX, thumbY), ImVec2(trackX + scrollTrackW, thumbY + thumbH),
                            kSelectRim, scrollTrackW * 0.5F);
    }

    // Footer band (ASCII only): fixed-height footer shows either centered
    // "Opening Switch Mii Editor..." status or action prompts without resizing the modal.
    {
        const float fMidY = mMax.y - modalFootH * 0.5F;
        if (openingEditor) {
            const char* msg = "Opening Switch Mii Editor...";
            const float baseSz = std::round(height * 0.0205F);
            const float dotR = std::max(3.5F, std::round(modalFootH * 0.11F));
            const float dotGap = std::round(dotR * 2.2F);
            const float maxMsgW = std::max(80.0F, modalW - modalPad * 2.4F - (dotR * 2.0F + dotGap));
            const float rawW = TextWidth(BodyFont(fonts, baseSz), baseSz, msg);
            const float drawSz = rawW > maxMsgW ? std::max(10.0F, baseSz * (maxMsgW / rawW)) : baseSz;
            const float stW = TextWidth(BodyFont(fonts, drawSz), drawSz, msg);
            const float totalW = dotR * 2.0F + dotGap + stW;
            const float startX = std::round((mMin.x + mMax.x - totalW) * 0.5F);
            list->AddCircleFilled(ImVec2(std::round(startX + dotR), fMidY), dotR, kSelectRim, 16);
            DrawBodyText(list, fonts, drawSz,
                         ImVec2(std::round(startX + dotR * 2.0F + dotGap), std::round(fMidY - drawSz * 0.50F)),
                         kSelectRim, msg);
        } else {
            struct PickerPrompt {
                const char* Cap;
                const char* Label;
            };
            std::array<PickerPrompt, 3> pList{};
            size_t pCount = 0U;
            pList[pCount++] = {"A", "Select"};
#if defined(__SWITCH__)
            pList[pCount++] = {"Y", "Mii Editor"};
#endif
            if (state.MiiPickerEnableCancel) {
                pList[pCount++] = {"B", "Cancel"};
            }
            float capSz = std::round(height * 0.0255F);
            float txtSz = std::round(height * 0.0195F);
            float capGap = std::round(capSz * 0.34F);
            float grpGap = std::round(capSz * 1.05F);
            const auto measure = [&](float cSz, float tSz, float cGap, float gGap) {
                float total = 0.0F;
                for (size_t i = 0U; i < pCount; ++i) {
                    total += cSz + cGap + TextWidth(BodyFont(fonts, tSz), tSz, pList[i].Label);
                    if (i + 1U < pCount) total += gGap;
                }
                return total;
            };
            float totalW = measure(capSz, txtSz, capGap, grpGap);
            const float maxW = std::max(140.0F, modalW - modalPad * 2.2F);
            if (totalW > maxW && totalW > 0.0F) {
                const float s = std::max(0.72F, maxW / totalW);
                capSz = std::max(14.0F, std::floor(capSz * s));
                txtSz = std::max(11.0F, std::floor(txtSz * s));
                capGap = std::max(4.0F, std::floor(capGap * s));
                grpGap = std::max(8.0F, std::floor(grpGap * s));
                totalW = measure(capSz, txtSz, capGap, grpGap);
            }
            float fx = std::round(mMax.x - modalPad * 1.1F - totalW);
            for (size_t i = 0U; i < pCount; ++i) {
                DrawButtonBadge(list, fonts, ImVec2(fx + capSz * 0.5F, fMidY), capSz, pList[i].Cap,
                                kBadgeBg, kBadgeBorder);
                fx += capSz + capGap;
                const float lw = TextWidth(BodyFont(fonts, txtSz), txtSz, pList[i].Label);
                DrawBodyText(list, fonts, txtSz,
                             ImVec2(fx, std::round(fMidY - txtSz * 0.50F)), kNoteText, pList[i].Label);
                fx += lw + grpGap;
            }
        }
    }
}

#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
constexpr float kUpdateToastDurationSeconds = 7.0F;

float DrawUpdateToast(State& state, float width, float height, float bottomHudLift,
                      bool overlayTopLeft, float shortcutStackOffset = 0.0F) {
    if (state.TheMenu.Open() || state.MiiPickerOpen) return 0.0F;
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
    if (const size_t pos = text.find(" (hold "); pos != std::string::npos) {
        text.erase(pos);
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
    float stack = overlayTopLeft ? 0.0F : (bottomHudLift + shortcutStackOffset);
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
    {
        std::lock_guard<std::mutex> lock(TitleGameData().Mutex);
        TitleGameData().Image = romfsImage;
        TitleGameData().Offset = romfsOffset;
        TitleGameData().Size = romfsSize;
    }
#if defined(__SWITCH__)
    state.DockedMode = (appletGetOperationMode() == AppletOperationMode_Console);
#else
    state.DockedMode = true;
#endif
    {
        const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
        (void)titleId;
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
    if (const auto packPrefsText = ReadMultilineSetting("texture_packs", "SM3DL_TEXTURE_PACKS");
        packPrefsText.has_value()) {
        Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetPackPreferences(
            Sm3dl::Renderer::ParseTexturePackPreferences(*packPrefsText));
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

void BeginHostFrame(uint64_t hostFrame) {
    State& state = Get();
    state.HostFrame = hostFrame;
    state.ShortcutHintBottomLeftStack = 0.0F;
    TickPendingTexturePackFile(state);
}

void RequestOpen() {
    State& state = Get();
    if (!state.Initialised) return;
    state.PendingOpenRequest = true;
}

bool Sample(Buttons buttons) {
    State& state = Get();
    const uint64_t hostFrame = state.HostFrame;
    if (!state.Initialised && !state.MiiPickerOpen) return false;
    if (state.PendingOpenRequest) {
        state.PendingOpenRequest = false;
        if (!state.TheMenu.Open() && !state.MiiPickerOpen) {
            buttons.Key = true;
        }
    }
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
    const double seconds =
        state.LastSample.time_since_epoch().count() != 0
            ? std::clamp(std::chrono::duration<double>(now - state.LastSample).count(), 0.0, 0.25)
            : 0.0;
    state.LastSample = now;
    const bool wasOpen = state.TheMenu.Open();
    if (state.MiiEditorPendingFrames > 0) {
        --state.MiiEditorPendingFrames;
        if (state.MiiEditorPendingFrames == 0) {
            state.MiiEditorRequested = true;
        }
        return state.TheMenu.HoldsInput() || state.MiiPickerOpen;
    }
    if (state.MiiPickerOpen) {
        const int entryCount = static_cast<int>(state.MiiPickerEntries.size());
        if (state.MiiPickerWaitRelease) {
            if (!buttons.A && !buttons.B && !buttons.Y && !buttons.Up && !buttons.Down &&
                !buttons.Left && !buttons.Right) {
                state.MiiPickerWaitRelease = false;
            }
            state.MiiPickerPrevA = buttons.A;
            state.MiiPickerPrevB = buttons.B;
            state.MiiPickerPrevY = buttons.Y;
            state.MiiPickerMoveDirX = 0;
            state.MiiPickerMoveDirY = 0;
            state.MiiPickerMoveSeconds = 0.0;
            state.MiiPickerMoveRepeats = 0;
            return true;
        }
        const int dirX = buttons.Left == buttons.Right ? 0 : (buttons.Left ? -1 : 1);
        const int dirY = buttons.Up == buttons.Down ? 0 : (buttons.Up ? -1 : 1);
        bool moveStep = false;
        if ((dirX == 0 && dirY == 0) || dirX != state.MiiPickerMoveDirX || dirY != state.MiiPickerMoveDirY) {
            state.MiiPickerMoveSeconds = 0.0;
            state.MiiPickerMoveRepeats = 0;
            moveStep = (dirX != 0 || dirY != 0);
        } else {
            state.MiiPickerMoveSeconds += std::min(seconds, 0.25);
            const double due = Menu::kRepeatDelay + Menu::kRepeatPeriod * state.MiiPickerMoveRepeats;
            if (state.MiiPickerMoveSeconds >= due - 1.0e-6) {
                ++state.MiiPickerMoveRepeats;
                moveStep = true;
            }
        }
        state.MiiPickerMoveDirX = dirX;
        state.MiiPickerMoveDirY = dirY;
        const bool aEdge = buttons.A && !state.MiiPickerPrevA;
        const bool bEdge = buttons.B && !state.MiiPickerPrevB;
        const bool yEdge = buttons.Y && !state.MiiPickerPrevY;
        state.MiiPickerPrevA = buttons.A;
        state.MiiPickerPrevB = buttons.B;
        state.MiiPickerPrevY = buttons.Y;

        if (moveStep && entryCount > 1) {
            int nextSel = std::clamp(state.MiiPickerSelected, 0, entryCount - 1);
            if (dirX != 0) {
                nextSel = (nextSel + (dirX > 0 ? 1 : (entryCount - 1))) % entryCount;
            } else if (dirY != 0) {
                const int target = nextSel + dirY * kMiiPickerCols;
                if (target >= 0 && target < entryCount) {
                    nextSel = target;
                } else if (dirY > 0 && nextSel + 1 < entryCount) {
                    nextSel = entryCount - 1;
                }
            }
            state.MiiPickerSelected = nextSel;
        } else if (aEdge && entryCount > 0) {
            const size_t idx = static_cast<size_t>(std::clamp(state.MiiPickerSelected, 0, entryCount - 1));
            const auto entry = state.MiiPickerEntries[idx];
            StarboardCtr::MiiBridge::SelectByIndex(idx);
            if (!state.ConfigDirectory.empty() && !entry.StableId.empty()) {
                WriteSettingFile(state.ConfigDirectory + "mii", entry.StableId);
            }
            (void)StarboardCtr::MiiBridge::SyncKnownDatabaseFile();
            state.PendingMiiPickerResult = MiiPickerResult{false, entry.Cfsd};
            state.MiiPickerOpen = false;
            state.CloseWaitButtonRelease = true;
            StarboardCtr::HdRumble::TriggerPreset(
                StarboardCtr::HdRumblePreset::SettingsConfirm, 0.80F, 0.80F, true);
            state.LogLines.push_back("mii_picker=select_" + entry.DisplayName);
        } else if (yEdge) {
#if defined(__SWITCH__)
            if (state.MiiEditorPendingFrames == 0 && !state.MiiEditorRequested) {
                state.MiiEditorPendingFrames = 2;
                state.MiiPickerWaitRelease = true;
                state.LogLines.push_back("mii_picker=edit_miis");
            }
#endif
        } else if ((bEdge || buttons.Key) && state.MiiPickerEnableCancel) {
            state.PendingMiiPickerResult = MiiPickerResult{true, {}};
            state.MiiPickerOpen = false;
            state.CloseWaitButtonRelease = true;
            state.LogLines.push_back("mii_picker=cancel");
        }
        return true;
    }
    if (!wasOpen && state.CloseWaitButtonRelease) {
        if (!buttons.A && !buttons.B && !buttons.X && !buttons.Y &&
            !state.TheMenu.AnyComboButtonHeld(buttons)) {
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
                    if (state.TheMenu.Rows()[targetRow].Key == "hd_textures") {
                        ResetTexturePackPreferences(state, false);
                    }
                    StarboardCtr::HdRumble::TriggerPreset(
                        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.85F, 0.85F, true);
                    SetStatusToast(state, "Reset to default", 2.4F);
                    state.LogLines.push_back("reset_row=" + state.TheMenu.Rows()[targetRow].Key);
                }
            } else if (kind == ConfirmKind::ResetTab) {
                const size_t catIdx = static_cast<size_t>(std::max(0, targetSlot));
                const auto& cats = state.TheMenu.Categories();
                const std::string tabName = catIdx < cats.size() ? cats[catIdx] : std::string("Settings");
                bool resetsHudScale = false;
                bool resetsHdTextures = false;
                const auto& menuRows = state.TheMenu.Rows();
                for (size_t i = 0U; i < menuRows.size(); ++i) {
                    if (!state.TheMenu.ListedInCategory(i, catIdx)) continue;
                    if (menuRows[i].Key == "hud_scale") resetsHudScale = true;
                    if (menuRows[i].Key == "hd_textures") resetsHdTextures = true;
                }
                const auto changes = state.TheMenu.ResetCategory(catIdx);
                for (const auto& ch : changes) {
                    try {
                        Apply(state, ch);
                    } catch (const std::exception& error) {
                        std::fprintf(stderr, "SM3DL_SETTINGS_MENU reset tab failed: %s\n", error.what());
                    }
                }
                if (resetsHudScale) {
                    state.HudScaleDockedIdx = static_cast<int>(kCtrHudDefaultScaleIndex);
                    state.HudScaleHandheldIdx = static_cast<int>(kCtrHudDefaultScaleIndex);
                    if (!state.ConfigDirectory.empty()) {
                        WriteSettingFile(state.ConfigDirectory + "hud_scale_docked", std::nullopt);
                        WriteSettingFile(state.ConfigDirectory + "hud_scale_handheld", std::nullopt);
                        WriteSettingFile(state.ConfigDirectory + "hud_scale", std::nullopt);
                    }
                    BumpLiveDisplayRevision(state);
                }
                if (resetsHdTextures) {
                    ResetTexturePackPreferences(state, false);
                }
                StarboardCtr::HdRumble::TriggerPreset(
                    StarboardCtr::HdRumblePreset::SettingsConfirm, 0.85F, 0.85F, true);
                SetStatusToast(state, tabName + " reset to defaults", 2.6F);
                state.LogLines.push_back("reset_tab=" + tabName);
            } else if (kind == ConfirmKind::ResetAll) {
                const auto changes = state.TheMenu.ResetAllVisible();
                for (const auto& ch : changes) {
                    try {
                        Apply(state, ch);
                    } catch (const std::exception& error) {
                        std::fprintf(stderr, "SM3DL_SETTINGS_MENU reset all failed: %s\n", error.what());
                    }
                }
                // Reset both docked and handheld HUD scales and unhide HUD so neither mode retains an override.
                state.HideHud = false;
                (void)state.TheMenu.SyncRowValue("hide_hud", 0);
                state.HudScaleDockedIdx = static_cast<int>(kCtrHudDefaultScaleIndex);
                state.HudScaleHandheldIdx = static_cast<int>(kCtrHudDefaultScaleIndex);
                if (!state.ConfigDirectory.empty()) {
                    WriteSettingFile(state.ConfigDirectory + "hide_hud", std::nullopt);
                    WriteSettingFile(state.ConfigDirectory + "hud_scale_docked", std::nullopt);
                    WriteSettingFile(state.ConfigDirectory + "hud_scale_handheld", std::nullopt);
                    WriteSettingFile(state.ConfigDirectory + "hud_scale", std::nullopt);
                }
                ResetTexturePackPreferences(state, false);
                // Restore default controller button mapping alongside deadzones.
                if (state.ControlConfig != nullptr) {
                    auto cfg = state.ControlConfig->Snapshot().Config;
                    WriteMappedButtons(cfg, PresetGamepadButtons(DefaultTitleButtonMappingPreset()));
                    cfg.MovementStickDeadZonePercent = kDeadzoneDefaultPercent;
                    cfg.LookStickDeadZonePercent = kDeadzoneDefaultPercent;
                    (void)ApplyControlConfig(state, cfg, "reset_all_controls");
                }
                BumpLiveDisplayRevision(state);
                StarboardCtr::HdRumble::TriggerPreset(
                    StarboardCtr::HdRumblePreset::SettingsConfirm, 0.85F, 0.85F, true);
                SetStatusToast(state, "All settings reset to defaults", 2.8F);
                state.LogLines.push_back("reset_all=1");
            } else if (kind == ConfirmKind::OverwriteSavestate) {
                QueueInteractiveSavestate(state, SavestateRequestKind::Save, targetSlot);
            } else if (kind == ConfirmKind::CopyQuickToSlot) {
                (void)CopyQuickSavestateToSlot(state, targetSlot);
            } else if (kind == ConfirmKind::DeleteSavestate) {
                if (state.Savestates != nullptr && targetSlot >= 0 && targetSlot < kSavestateSlotCount) {
                    (void)Sm3dlNativeGame::JoinPendingAsyncSavestate();
                    const auto path = SavestateSlotPath(*state.Savestates, targetSlot);
                    std::error_code ec;
                    const bool removed = std::filesystem::remove(path, ec);
                    Sm3dlNativeGame::ClearHotSavestateCache();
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
        state.PrevMenuR = buttons.R;
        return true;
    }
    if (wasOpen && state.CopyQuickModalOpen) {
        if (state.CopyQuickModalWaitRelease) {
            if (!buttons.A && !buttons.B && !buttons.R && !buttons.Up && !buttons.Down) {
                state.CopyQuickModalWaitRelease = false;
            }
            state.CopyQuickModalPrevUp = buttons.Up;
            state.CopyQuickModalPrevDown = buttons.Down;
            state.CopyQuickModalPrevA = buttons.A;
            state.CopyQuickModalPrevB = buttons.B;
            state.PrevMenuX = buttons.X;
            state.PrevMenuY = buttons.Y;
            state.PrevMenuR = buttons.R;
            return true;
        }
        const bool upEdge = buttons.Up && !state.CopyQuickModalPrevUp;
        const bool downEdge = buttons.Down && !state.CopyQuickModalPrevDown;
        const bool aEdge = buttons.A && !state.CopyQuickModalPrevA;
        const bool bEdge = buttons.B && !state.CopyQuickModalPrevB;
        state.CopyQuickModalPrevUp = buttons.Up;
        state.CopyQuickModalPrevDown = buttons.Down;
        state.CopyQuickModalPrevA = buttons.A;
        state.CopyQuickModalPrevB = buttons.B;
        state.PrevMenuX = buttons.X;
        state.PrevMenuY = buttons.Y;
        state.PrevMenuR = buttons.R;
        if (upEdge && !downEdge) {
            state.CopyQuickModalCursor =
                (state.CopyQuickModalCursor <= 1) ? (kSavestateSlotCount - 1) : (state.CopyQuickModalCursor - 1);
        } else if (downEdge && !upEdge) {
            state.CopyQuickModalCursor =
                (state.CopyQuickModalCursor >= kSavestateSlotCount - 1) ? 1 : (state.CopyQuickModalCursor + 1);
        } else if (aEdge) {
            const int targetSlot = std::clamp(state.CopyQuickModalCursor, 1, kSavestateSlotCount - 1);
            state.CopyQuickModalOpen = false;
            state.ConfirmWaitRelease = true;
            if (state.SavestateSlotInfos[static_cast<size_t>(targetSlot)].Occupied) {
                const char* slotName = kSavestateSlotLabels[static_cast<size_t>(targetSlot)];
                state.ConfirmModal.Show(
                    ConfirmKind::CopyQuickToSlot, "Copy Quick save",
                    std::string("Overwrite ") + slotName + " with Quick save?", "Copy", true,
                    state.TheMenu.Selected(), targetSlot);
            } else {
                (void)CopyQuickSavestateToSlot(state, targetSlot);
            }
        } else if (bEdge || buttons.Key) {
            state.CopyQuickModalOpen = false;
            state.ConfirmWaitRelease = true;
        }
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
        state.ButtonMapLiveButtons = buttons;
        if (state.ControlConfig == nullptr) {
            state.ButtonMapOpen = false;
            state.ButtonMapShow3dsDiagram = false;
            state.ButtonMapCapturing = false;
            state.ButtonMapPendingB = false;
            state.ButtonMapWaitRelease = false;
            state.ConfirmModal.Close();
            state.ConfirmWaitRelease = false;
            state.CopyQuickModalOpen = false;
            state.CopyQuickModalWaitRelease = false;
        } else if (state.ButtonMapCapturing) {
            if (state.ButtonMapPendingB) {
                if (buttons.B) {
                    state.ButtonMapPendingBHoldSec += std::min(seconds, 0.25);
                    if (state.ButtonMapPendingBHoldSec >= kButtonMapCancelHoldSeconds) {
                        state.ButtonMapCapturing = false;
                        state.ButtonMapPendingB = false;
                        state.ButtonMapWaitRelease = true;
                        SetButtonMapFeedback(state, "Rebind cancelled", false);
                    }
                } else {
                    CommitCapturedGamepadButton(state, NativeGamepadButton::B);
                    state.ButtonMapCapturing = false;
                    state.ButtonMapPendingB = false;
                    state.ButtonMapWaitRelease = true;
                }
            } else {
                if (buttons.Key) {
                    state.ControlConfig->CancelBindingCapture();
                    state.ButtonMapCapturing = false;
                    state.ButtonMapPendingB = false;
                    state.ButtonMapWaitRelease = true;
                    SetButtonMapFeedback(state, "Rebind cancelled", false);
                } else {
                    PollBindingCaptureState(state, false);
                }
            }
            state.ButtonMapPrevA = buttons.A;
            state.ButtonMapPrevB = buttons.B;
            state.ButtonMapPrevX = buttons.X;
            state.ButtonMapPrevY = buttons.Y;
            state.ButtonMapPrevL = buttons.L;
            state.ButtonMapPrevR = buttons.R;
            state.ButtonMapPrevLeft = buttons.Left;
            state.ButtonMapPrevRight = buttons.Right;
            state.ButtonMapPrevMinus = buttons.Minus;
            return true;
        } else if (state.ButtonMapWaitRelease) {
            const bool anyDown = buttons.A || buttons.B || buttons.X || buttons.Y ||
                                 buttons.L || buttons.R || buttons.ZL || buttons.ZR ||
                                 buttons.L3 || buttons.R3 || buttons.Plus || buttons.Minus ||
                                 buttons.Up || buttons.Down || buttons.Left || buttons.Right;
            if (!anyDown) {
                state.ButtonMapWaitRelease = false;
            }
            state.ButtonMapPrevA = buttons.A;
            state.ButtonMapPrevB = buttons.B;
            state.ButtonMapPrevX = buttons.X;
            state.ButtonMapPrevY = buttons.Y;
            state.ButtonMapPrevL = buttons.L;
            state.ButtonMapPrevR = buttons.R;
            state.ButtonMapPrevLeft = buttons.Left;
            state.ButtonMapPrevRight = buttons.Right;
            state.ButtonMapPrevMinus = buttons.Minus;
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
            const bool xEdge = buttons.X && !state.ButtonMapPrevX;
            const bool yEdge = buttons.Y && !state.ButtonMapPrevY;
            const bool leftEdge = buttons.Left && !state.ButtonMapPrevLeft;
            const bool rightEdge = buttons.Right && !state.ButtonMapPrevRight;
            const int entryCount = static_cast<int>(kButtonMapEntryCount);
            state.ButtonMapPresetFocused = false;
            state.ButtonMapShow3dsDiagram = false;

            if (xEdge) {
                ApplyButtonMappingPreset(state, DefaultTitleButtonMappingPreset(), true);
            } else if (yEdge) {
                const size_t idx = static_cast<size_t>(std::clamp(state.ButtonMapSelected, 0, entryCount - 1));
                ResetSingleButtonBinding(state, idx);
            } else if (moveStep) {
                state.ButtonMapSelected =
                    (state.ButtonMapSelected + (dir > 0 ? 1 : (entryCount - 1))) % entryCount;
            } else if (aEdge) {
                if (state.ButtonMapSelected >= 0 && state.ButtonMapSelected < entryCount) {
                    state.ButtonMapCaptureAction =
                        kButtonMapEntries[static_cast<size_t>(state.ButtonMapSelected)].Action;
                    state.ButtonMapCapturing = true;
                    state.ButtonMapPendingB = false;
                    state.ButtonMapPendingBHoldSec = 0.0;
                    state.ButtonMapCaptureStartedAt = now;
                    state.ControlConfig->BeginBindingCapture(ThreeDsRecomp::Input::BindingDevice::Gamepad);
                }
            } else if (bEdge || buttons.Key) {
                state.ButtonMapOpen = false;
                state.ButtonMapWaitRelease = true;
            }
            state.ButtonMapPrevA = buttons.A;
            state.ButtonMapPrevB = buttons.B;
            state.ButtonMapPrevX = buttons.X;
            state.ButtonMapPrevY = buttons.Y;
            state.ButtonMapPrevL = buttons.L;
            state.ButtonMapPrevR = buttons.R;
            state.ButtonMapPrevLeft = buttons.Left;
            state.ButtonMapPrevRight = buttons.Right;
            state.ButtonMapPrevMinus = buttons.Minus;
            return true;
        }
    }
    if (state.ButtonMapWaitRelease) {
        if (!buttons.A && !buttons.B && !buttons.X && !buttons.Y && !buttons.Key) {
            state.ButtonMapWaitRelease = false;
        } else {
            buttons.A = false;
            buttons.B = false;
            buttons.X = false;
            buttons.Y = false;
            buttons.Key = false;
        }
    }
    if (wasOpen && state.TexPackOpen) {
        UpdateTexturePacks(state, buttons, seconds);
        return true;
    }
    if (state.TexPackWaitRelease) {
        if (!buttons.A && !buttons.B && !buttons.X && !buttons.Y &&
            !buttons.L && !buttons.R && !buttons.Left && !buttons.Right &&
            !buttons.Up && !buttons.Down && !buttons.Key) {
            state.TexPackWaitRelease = false;
        } else {
            buttons.A = false;
            buttons.B = false;
            buttons.X = false;
            buttons.Y = false;
            buttons.L = false;
            buttons.R = false;
            buttons.Left = false;
            buttons.Right = false;
            buttons.Up = false;
            buttons.Down = false;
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
        const size_t sel = state.TheMenu.Selected();
        const auto& rows = state.TheMenu.Rows();
        if (sel < rows.size() && rows[sel].Key == "hd_textures") {
            const bool aEdge = buttons.A && !state.PrevMenuHdTexturesA;
            state.PrevMenuHdTexturesA = buttons.A;
            auto discovered = Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().DiscoveredPacks();
            if (!discovered.empty()) {
                if (aEdge) {
                    OpenTexturePacksScreen(state, std::move(discovered));
                    state.PrevMenuX = buttons.X;
                    state.PrevMenuY = buttons.Y;
                    return true;
                }
                // Keep all Texture packs controls (quality, toggles, priority) inside the modal.
                buttons.Left = false;
                buttons.Right = false;
                buttons.A = false;
            }
        } else {
            state.PrevMenuHdTexturesA = buttons.A;
        }
    } else {
        state.PrevMenuHdTexturesA = buttons.A;
    }
    if (wasOpen && !state.TheMenu.SidebarFocused()) {
        const bool xEdge = buttons.X && !state.PrevMenuX;
        const bool yEdge = buttons.Y && !state.PrevMenuY;
        const bool rEdge = buttons.R && !state.PrevMenuR;
        state.PrevMenuX = buttons.X;
        state.PrevMenuY = buttons.Y;
        state.PrevMenuR = buttons.R;
        if (xEdge || yEdge || rEdge) {
            const size_t sel = state.TheMenu.Selected();
            const auto& rows = state.TheMenu.Rows();
            if (sel < rows.size()) {
                if (const int slotIdx = SavestateSlotIndexFromKey(rows[sel].Key); slotIdx >= 0) {
                    const auto& info = state.SavestateSlotInfos[static_cast<size_t>(slotIdx)];
                    if (info.Occupied) {
                        const char* slotName = kSavestateSlotLabels[static_cast<size_t>(slotIdx)];
                        if (xEdge) {
                            QueueInteractiveSavestate(state, SavestateRequestKind::Load, slotIdx);
                            return true;
                        }
                        if (rEdge && slotIdx == 0) {
                            state.CopyQuickModalOpen = true;
                            state.CopyQuickModalCursor = 1;
                            // Default-highlight the first empty target slot when available.
                            for (int s = 1; s < kSavestateSlotCount; ++s) {
                                if (!state.SavestateSlotInfos[static_cast<size_t>(s)].Occupied) {
                                    state.CopyQuickModalCursor = s;
                                    break;
                                }
                            }
                            state.CopyQuickModalWaitRelease = true;
                            state.CopyQuickModalPrevUp = buttons.Up;
                            state.CopyQuickModalPrevDown = buttons.Down;
                            state.CopyQuickModalPrevA = buttons.A;
                            state.CopyQuickModalPrevB = buttons.B;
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
                    if (xEdge && state.TheMenu.HasResettableInActiveCategory()) {
                        const auto& cats = state.TheMenu.Categories();
                        const size_t activeCat = state.TheMenu.ActiveCategory();
                        const std::string tabName =
                            activeCat < cats.size() ? cats[activeCat] : std::string("tab");
                        state.ConfirmModal.Show(
                            ConfirmKind::ResetTab, "Reset " + tabName,
                            "Reset all " + tabName + " settings to defaults?", "Reset tab", true, 0U,
                            static_cast<int>(activeCat));
                        return true;
                    }
                }
            }
        }
    } else {
        state.PrevMenuX = buttons.X;
        state.PrevMenuY = buttons.Y;
        state.PrevMenuR = buttons.R;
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
            state.ButtonMapShow3dsDiagram = false;
            state.ButtonMapCapturing = false;
            state.ButtonMapPendingB = false;
            state.ButtonMapWaitRelease = false;
            state.TexPackOpen = false;
            state.TexPackWaitRelease = false;
            state.TexPackGrabbed = false;
            state.TexPackPreGrabOrder.clear();
            state.ConfirmModal.Close();
            state.ConfirmWaitRelease = false;
            state.CopyQuickModalOpen = false;
            state.CopyQuickModalWaitRelease = false;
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
    // gameplay inputs never accidentally trigger savestates. Require L3 to be
    // pressed BEFORE L/R (with R3 released) so an accidental L3 stick-click
    // while already holding L/ZL to crouch never cancels crouch or triggers a
    // quick save.
    const bool l3Rising = buttons.L3 && !state.PrevSavestateL3;
    if (!state.SavestateShortcuts || !buttons.L3 || buttons.R3 ||
        wasOpen || state.TheMenu.Open() || state.TheMenu.HoldsInput() ||
        state.CloseWaitButtonRelease) {
        state.SavestateShortcutArmed = false;
    } else if (l3Rising && !buttons.L && !buttons.R) {
        state.SavestateShortcutArmed = true;
    }
    const bool quickSaveHeld =
        state.SavestateShortcutArmed && buttons.L3 && buttons.L && !buttons.R3 && !buttons.R;
    const bool quickLoadHeld =
        state.SavestateShortcutArmed && buttons.L3 && buttons.R && !buttons.R3 && !buttons.L;
    if (!buttons.L && !buttons.R) {
        state.SavestateShortcutWaitRelease = false;
    }
    if (!wasOpen && !state.TheMenu.Open() && !state.TheMenu.HoldsInput() &&
        !state.CloseWaitButtonRelease && state.SavestateShortcuts &&
        state.Savestates != nullptr && state.PendingSavestateFrames == 0) {
        if (quickSaveHeld && !state.PrevQuickSaveCombo) {
            state.SavestateShortcutWaitRelease = true;
            QueueInteractiveSavestate(state, SavestateRequestKind::Save, 0, /*fromMenu=*/false);
        } else if (quickLoadHeld && !state.PrevQuickLoadCombo) {
            state.SavestateShortcutWaitRelease = true;
            (void)Sm3dlNativeGame::JoinPendingAsyncSavestate();
            const auto quickPath = SavestateSlotPath(*state.Savestates, 0);
            std::error_code ec;
            if (std::filesystem::is_regular_file(quickPath, ec) && !ec) {
                QueueInteractiveSavestate(state, SavestateRequestKind::Load, 0, /*fromMenu=*/false);
            } else {
                SetStatusToast(state, "Quick slot is empty", 2.4F);
            }
        }
    }
    state.SavestateShortcutSuppressActive =
        state.SavestateShortcuts &&
        (state.SavestateShortcutArmed || state.SavestateShortcutWaitRelease);
    state.PrevSavestateL3 = buttons.L3;
    state.PrevQuickSaveCombo = quickSaveHeld;
    state.PrevQuickLoadCombo = quickLoadHeld;
    // Also true just after closing while the closing button is still down
    // (Menu::HoldsInput): the game must not get that press.
    return state.TheMenu.HoldsInput() || state.CloseWaitButtonRelease;
}

bool SuppressesSavestateShortcutButtons() {
    const State& state = Get();
    return state.Initialised && state.SavestateShortcutSuppressActive;
}

bool IsOpen() {
    const State& state = Get();
    return state.Initialised && state.TheMenu.Open();
}

bool HoldsInput() {
    const State& state = Get();
    return (state.Initialised &&
            (state.TheMenu.HoldsInput() || state.CloseWaitButtonRelease || state.TexPackOpen ||
             state.CopyQuickModalOpen)) ||
           state.MiiPickerOpen;
}

bool HoldsGame() {
    const State& state = Get();
    const bool pendingLoadHold =
        state.Initialised && state.PendingSavestateRequest.has_value() &&
        state.PendingSavestateRequest->Kind == SavestateRequestKind::Load;
    return (state.Initialised && state.PauseGame && state.TheMenu.Open()) ||
           state.MiiPickerOpen || pendingLoadHold;
}

void Draw(uint32_t width, uint32_t height, float bottomHudLift,
          bool overlayTopLeft) {
    State& state = Get();
    if (!state.Initialised && !state.MiiPickerOpen) return;
    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    if (state.Initialised && state.GpuTime) {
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
    const float shortcutStack = overlayTopLeft ? 0.0F : state.ShortcutHintBottomLeftStack;
    float extraToastStack = shortcutStack;
    if (state.MiiPickerOpen) {
        state.MenuAnim.Active = false;
        DrawMiiPicker(state, w, h);
    } else if (state.Initialised && state.TheMenu.Open()) {
        DrawMenu(state, w, h);
    } else if (state.Initialised) {
        state.MenuAnim.Active = false;
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
        extraToastStack += DrawUpdateToast(state, w, h, bottomHudLift, overlayTopLeft, shortcutStack);
#endif
    }
    if (state.Initialised) {
        DrawStatusToast(state, w, h, bottomHudLift, overlayTopLeft, extraToastStack);
    }
    state.ShortcutHintBottomLeftStack = 0.0F;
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
    if (!state.Initialised || !state.ButtonHints || hints.empty() || state.TheMenu.Open() || state.MiiPickerOpen) return;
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
                             const CtrLowerScreenRect& upperBounds,
                             float strength,
                             bool insetBrackets) {
    if (IsOpen() || MiiPickerOpen() || width == 0U || height == 0U || !upperBounds.Valid()) return;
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

    const float x0 = left + upperBounds.Left * scale;
    const float y0 = top + upperBounds.Top * scale;
    const float x1 = left + upperBounds.Right * scale;
    const float y1 = top + upperBounds.Bottom * scale;
    if (x1 <= x0 || y1 <= y0) return;

    // Native SM3DL 4-corner maroon Cursor.bclyt L-brackets with 3 Hz radial breathing.
    static const auto sCursorStart = std::chrono::steady_clock::now();
    const float elapsed = std::chrono::duration<float>(
        std::chrono::steady_clock::now() - sCursorStart).count();
    constexpr float kTwoPi = 6.28318530718F;
    constexpr float kBreathPeriodSec = 0.33333334F;
    const float breathPhase = 0.5F - 0.5F * std::cos(elapsed * (kTwoPi / kBreathPeriodSec));
    const float breathOut = breathPhase * 0.67F * scale;

    const float baseOffset = insetBrackets ? (-2.0F * scale) : (1.5F * scale);
    const float expand = baseOffset + breathOut;
    const float bx0 = x0 - expand;
    const float by0 = y0 - expand;
    const float bx1 = x1 + expand;
    const float by1 = y1 + expand;
    if (bx1 <= bx0 || by1 <= by0) return;

    const float minRectDimUpper = std::min(upperBounds.Right - upperBounds.Left,
                                           upperBounds.Bottom - upperBounds.Top);
    const float armLen = std::min(4.0F, minRectDimUpper * 0.32F) * scale;
    const float thickness = std::max(2.0F, armLen * 0.39F);
    const float cornerRad = thickness * 0.35F;

    const int alpha = std::clamp(static_cast<int>(std::lround(255.0F * strength)), 0, 255);
    const int aShadow = std::clamp(static_cast<int>(std::lround(118.0F * strength)), 0, 255);
    const ImU32 fillCol = IM_COL32(102, 2, 0, alpha);
    const ImU32 shadowCol = IM_COL32(145, 38, 0, aShadow);
    const float shadowDx = 0.67F * scale;
    const float shadowDy = 0.67F * scale;

    ImDrawList* list = ImGui::GetForegroundDrawList();
    const auto drawFourBrackets = [&](float dx, float dy, ImU32 col) {
        const float l = bx0 + dx;
        const float t = by0 + dy;
        const float r = bx1 + dx;
        const float b = by1 + dy;
        // Top-left L-bracket
        list->AddRectFilled(ImVec2(l, t), ImVec2(l + armLen, t + thickness), col, cornerRad);
        list->AddRectFilled(ImVec2(l, t), ImVec2(l + thickness, t + armLen), col, cornerRad);
        // Top-right L-bracket
        list->AddRectFilled(ImVec2(r - armLen, t), ImVec2(r, t + thickness), col, cornerRad);
        list->AddRectFilled(ImVec2(r - thickness, t), ImVec2(r, t + armLen), col, cornerRad);
        // Bottom-left L-bracket
        list->AddRectFilled(ImVec2(l, b - thickness), ImVec2(l + armLen, b), col, cornerRad);
        list->AddRectFilled(ImVec2(l, b - armLen), ImVec2(l + thickness, b), col, cornerRad);
        // Bottom-right L-bracket
        list->AddRectFilled(ImVec2(r - armLen, b - thickness), ImVec2(r, b), col, cornerRad);
        list->AddRectFilled(ImVec2(r - thickness, b - armLen), ImVec2(r, b), col, cornerRad);
    };

    drawFourBrackets(shadowDx, shadowDy, shadowCol);
    drawFourBrackets(0.0F, 0.0F, fillCol);
}

void DrawMenuShortcutHint(uint32_t width, uint32_t height, float strength, bool topLeft) {
    State& state = Get();
    if (!state.Initialised || width == 0U || height == 0U || state.TheMenu.Open() || state.MiiPickerOpen) {
        state.ShortcutHintBottomLeftStack = 0.0F;
        return;
    }
    strength = std::clamp(strength, 0.0F, 1.0F);
    if (strength <= 0.01F) {
        state.ShortcutHintBottomLeftStack = 0.0F;
        return;
    }

    const auto scaledAlpha = [strength](int baseAlpha) noexcept {
        return std::clamp(static_cast<int>(std::lround(static_cast<float>(baseAlpha) * strength)), 0, 255);
    };

    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    const auto hud = ComputeCornerHudPillMetrics(h);
    ImFont* font = BodyFont(state.Fonts, hud.FontSize);
    if (font == nullptr) font = ImGui::GetFont();
    if (font == nullptr) {
        state.ShortcutHintBottomLeftStack = 0.0F;
        return;
    }

    const ShortcutCombo combo = state.TheMenu.ActiveShortcutCombo();
    const bool isStickClick = (combo == ShortcutCombo::L3R3);
    const char* settingsText = "Settings";
    const ImVec2 settingsSz = font->CalcTextSizeA(hud.FontSize, FLT_MAX, 0.0F, settingsText);

    const float plusSz = std::max(12.0F, std::round(hud.FontSize * 0.82F));
    const ImVec2 plusTxtSz = font->CalcTextSizeA(plusSz, FLT_MAX, 0.0F, "+");
    const float elemGap = std::max(3.5F, std::round(hud.FontSize * 0.24F));
    const float chevH = std::max(6.0F, std::round(hud.FontSize * 0.44F));
    const float chevW = std::max(4.0F, std::round(chevH * 0.72F));
    const float chevGap = std::max(5.0F, std::round(hud.FontSize * 0.38F));

    // Geometry for either custom analog-stick-click vector icons (L3 + R3)
    // or clean Switch button caps (L + R + +, L + R + -, ZL + ZR + -).
    const float stickOuterR = std::max(10.5F, std::round(hud.FontSize * 0.64F));
    const float stickIconW = stickOuterR * 2.0F + 4.0F;
    const float capH = std::max(16.0F, std::round(hud.FontSize * 1.12F));
    const float capFontSz = std::max(10.0F, std::round(capH * 0.62F));
    const auto capWidthFor = [&](const char* lbl, bool circular) noexcept -> float {
        if (circular) return capH;
        const float tw = font->CalcTextSizeA(capFontSz, FLT_MAX, 0.0F, lbl).x;
        return std::round(std::max(capH * 1.32F, tw + capH * 0.54F));
    };

    struct ComboCapSpec {
        const char* Label = "";
        bool Circular = false;
        bool IsPlusSymbol = false;
    };
    std::array<ComboCapSpec, 3> capSpecs{};
    size_t capCount = 0U;
    if (combo == ShortcutCombo::LRPlus) {
        capSpecs[capCount++] = {"L", false, false};
        capSpecs[capCount++] = {"R", false, false};
        capSpecs[capCount++] = {"+", true, true};
    } else if (combo == ShortcutCombo::LRMinus) {
        capSpecs[capCount++] = {"L", false, false};
        capSpecs[capCount++] = {"R", false, false};
        capSpecs[capCount++] = {"-", true, false};
    } else if (combo == ShortcutCombo::ZlZrMinus) {
        capSpecs[capCount++] = {"ZL", false, false};
        capSpecs[capCount++] = {"ZR", false, false};
        capSpecs[capCount++] = {"-", true, false};
    }

    float comboW = 0.0F;
    if (isStickClick) {
        comboW = stickIconW + elemGap + plusTxtSz.x + elemGap + stickIconW;
    } else {
        for (size_t i = 0U; i < capCount; ++i) {
            comboW += capWidthFor(capSpecs[i].Label, capSpecs[i].Circular);
            if (i + 1U < capCount) {
                comboW += elemGap + plusTxtSz.x + elemGap;
            }
        }
    }

    const float pillH = isStickClick
                            ? std::max(hud.PillHeight, std::round(stickOuterR * 2.48F + hud.PadY * 1.6F))
                            : std::max(hud.PillHeight, std::round(capH + hud.PadY * 2.0F));
    const float pillW = std::round(hud.PadX * 2.0F + comboW + chevGap + chevW + chevGap + settingsSz.x);

    // Place cleanly in the bottom corner; stack vertically above any FPS/GPU
    // pills occupying that corner and record the bottom-left stack height so
    // update/status toasts always stack cleanly above this pill.
    float pMinX = hud.MarginX;
    float pMinY = std::round(h - hud.MarginY - pillH);
    if (topLeft) {
        pMinX = hud.MarginX;
        pMinY = hud.MarginY;
        state.ShortcutHintBottomLeftStack = 0.0F;
    } else if (state.FpsCounterPosition == 2) {
        pMinX = std::round(w - hud.MarginX - pillW);
        pMinY = std::round(h - hud.MarginY - hud.PillHeight - hud.Gap - pillH);
        state.ShortcutHintBottomLeftStack = 0.0F;
    } else {
        float blStack = 0.0F;
        if (state.FpsCounterPosition == 1) blStack += hud.PillHeight + hud.Gap;
        if (state.GpuTime) blStack += hud.PillHeight + hud.Gap;
        pMinX = hud.MarginX;
        pMinY = std::round(h - hud.MarginY - blStack - pillH);
        state.ShortcutHintBottomLeftStack = pillH + hud.Gap;
    }
    pMinX = std::clamp(pMinX, hud.MarginX, std::max(hud.MarginX, w - hud.MarginX - pillW));
    pMinY = std::max(hud.MarginY, pMinY);

    const ImVec2 pMin(pMinX, pMinY);
    const ImVec2 pMax(pMin.x + pillW, pMin.y + pillH);
    const float radius = std::min(pillH * 0.42F, hud.PillHeight * 0.42F);
    const float midY = (pMin.y + pMax.y) * 0.5F;

    ImDrawList* list = ImGui::GetForegroundDrawList();
    list->AddRectFilled(pMin, pMax, IM_COL32(16, 22, 34, scaledAlpha(196)), radius);
    list->AddRect(pMin, pMax, IM_COL32(255, 255, 255, scaledAlpha(62)), radius, 0, 1.0F);

    const ImU32 shadowCol = IM_COL32(0, 0, 0, scaledAlpha(200));
    const ImU32 accentCol = IM_COL32(150, 208, 255, scaledAlpha(245));
    const ImU32 plusCol = IM_COL32(198, 212, 232, scaledAlpha(225));
    const ImU32 labelCol = IM_COL32(240, 246, 255, scaledAlpha(250));

    auto drawPlusSep = [&](float px) {
        const float py = std::round(midY - plusSz * 0.50F);
        list->AddText(font, plusSz, ImVec2(px + 1.0F, py + 1.0F), shadowCol, "+");
        list->AddText(font, plusSz, ImVec2(px, py), plusCol, "+");
    };

    auto drawStickClickIcon = [&](float leftX, const char* label) {
        const float cx = std::round(leftX + stickIconW * 0.5F);
        const float cy = std::round(midY + stickOuterR * 0.16F);
        const float capR = std::round(stickOuterR * 0.78F);

        // Downward press chevron + top press-in arc ticks signifying "click stick in".
        const float triH = std::max(3.5F, std::round(stickOuterR * 0.28F));
        const float triW = std::max(6.0F, std::round(triH * 1.75F));
        const float tipY = std::round(cy - stickOuterR - 0.5F);
        const float baseY = tipY - triH;
        list->AddTriangleFilled(ImVec2(cx + 0.5F, tipY + 1.0F),
                                ImVec2(cx - triW * 0.5F + 0.5F, baseY + 1.0F),
                                ImVec2(cx + triW * 0.5F + 0.5F, baseY + 1.0F),
                                IM_COL32(0, 0, 0, scaledAlpha(170)));
        list->AddTriangleFilled(ImVec2(cx, tipY),
                                ImVec2(cx - triW * 0.5F, baseY),
                                ImVec2(cx + triW * 0.5F, baseY),
                                accentCol);
        const float arcR = stickOuterR + 1.6F;
        const float arcStroke = std::max(1.1F, stickOuterR * 0.095F);
        const ImU32 arcCol = IM_COL32(150, 208, 255, scaledAlpha(165));
        list->PathClear();
        list->PathArcTo(ImVec2(cx, cy), arcR, -2.58F, -2.02F, 8);
        list->PathStroke(arcCol, 0, arcStroke);
        list->PathClear();
        list->PathArcTo(ImVec2(cx, cy), arcR, -1.12F, -0.56F, 8);
        list->PathStroke(arcCol, 0, arcStroke);

        // Circular analog stick base rim + subtle drop shadow.
        list->AddCircleFilled(ImVec2(cx, cy + 1.4F), stickOuterR, IM_COL32(0, 0, 0, scaledAlpha(115)), 24);
        list->AddCircleFilled(ImVec2(cx, cy), stickOuterR, IM_COL32(26, 33, 46, scaledAlpha(248)), 24);
        list->AddCircle(ImVec2(cx, cy), stickOuterR, IM_COL32(196, 212, 236, scaledAlpha(215)), 24,
                        std::max(1.2F, stickOuterR * 0.105F));

        // Raised inner stick cap dome + upper highlight bevel.
        list->AddCircleFilled(ImVec2(cx, cy), capR, IM_COL32(62, 74, 94, scaledAlpha(255)), 24);
        list->PathClear();
        list->PathArcTo(ImVec2(cx, cy), std::max(1.0F, capR - 0.8F), -2.55F, -0.59F, 12);
        list->PathStroke(IM_COL32(255, 255, 255, scaledAlpha(125)), 0, std::max(1.0F, stickOuterR * 0.085F));
        list->AddCircle(ImVec2(cx, cy), capR, IM_COL32(236, 244, 255, scaledAlpha(205)), 24,
                        std::max(1.0F, stickOuterR * 0.085F));

        // Crisp L3 / R3 text centered inside the stick cap.
        float lblSz = std::max(9.5F, std::round(capR * 1.24F));
        ImVec2 lSz = font->CalcTextSizeA(lblSz, FLT_MAX, 0.0F, label);
        const float maxLblW = capR * 1.66F;
        if (lSz.x > maxLblW && lSz.x > 0.0F) {
            lblSz = std::max(8.5F, lblSz * (maxLblW / lSz.x));
            lSz = font->CalcTextSizeA(lblSz, FLT_MAX, 0.0F, label);
        }
        const ImVec2 lPos(std::round(cx - lSz.x * 0.5F), std::round(cy - lblSz * 0.50F));
        list->AddText(font, lblSz, ImVec2(lPos.x + 0.8F, lPos.y + 0.8F), IM_COL32(0, 0, 0, scaledAlpha(200)), label);
        list->AddText(font, lblSz, lPos, IM_COL32(255, 255, 255, scaledAlpha(255)), label);
    };

    auto drawComboCap = [&](float leftX, const ComboCapSpec& spec) -> float {
        const float cw = capWidthFor(spec.Label, spec.Circular);
        const float cx = std::round(leftX + cw * 0.5F);
        const float cy = std::round(midY);
        const ImU32 fillCol = IM_COL32(52, 62, 80, scaledAlpha(245));
        const ImU32 rimCol = IM_COL32(226, 236, 250, scaledAlpha(220));
        const ImU32 inkCol = IM_COL32(255, 255, 255, scaledAlpha(255));
        const float stroke = std::max(1.1F, capH * 0.075F);
        if (spec.Circular) {
            const float r = capH * 0.48F;
            list->AddCircleFilled(ImVec2(cx, cy + 1.2F), r, IM_COL32(0, 0, 0, scaledAlpha(110)), 20);
            list->AddCircleFilled(ImVec2(cx, cy), r, fillCol, 20);
            list->AddCircle(ImVec2(cx, cy), r, rimCol, 20, stroke);
            const float arm = r * 0.46F;
            const float thick = std::max(1.6F, r * 0.22F);
            list->AddRectFilled(ImVec2(cx - arm, cy - thick * 0.5F),
                                ImVec2(cx + arm, cy + thick * 0.5F), inkCol, thick * 0.35F);
            if (spec.IsPlusSymbol) {
                list->AddRectFilled(ImVec2(cx - thick * 0.5F, cy - arm),
                                    ImVec2(cx + thick * 0.5F, cy + arm), inkCol, thick * 0.35F);
            }
        } else {
            const float halfH = capH * 0.46F;
            const ImVec2 bMin(std::round(leftX), std::round(cy - halfH));
            const ImVec2 bMax(std::round(leftX + cw), std::round(cy + halfH));
            const float bRad = halfH * 0.65F;
            list->AddRectFilled(ImVec2(bMin.x, bMin.y + 1.2F), ImVec2(bMax.x, bMax.y + 1.2F),
                                IM_COL32(0, 0, 0, scaledAlpha(110)), bRad);
            list->AddRectFilled(bMin, bMax, fillCol, bRad);
            list->AddRect(bMin, bMax, rimCol, bRad, 0, stroke);
            const ImVec2 tSz = font->CalcTextSizeA(capFontSz, FLT_MAX, 0.0F, spec.Label);
            const ImVec2 tPos(std::round(cx - tSz.x * 0.5F), std::round(cy - capFontSz * 0.50F));
            list->AddText(font, capFontSz, ImVec2(tPos.x + 0.8F, tPos.y + 0.8F), shadowCol, spec.Label);
            list->AddText(font, capFontSz, tPos, inkCol, spec.Label);
        }
        return cw;
    };

    float x = std::round(pMin.x + hud.PadX);
    if (isStickClick) {
        drawStickClickIcon(x, "L3");
        x += stickIconW + elemGap;
        drawPlusSep(x);
        x += plusTxtSz.x + elemGap;
        drawStickClickIcon(x, "R3");
        x += stickIconW + chevGap;
    } else {
        for (size_t i = 0U; i < capCount; ++i) {
            x += drawComboCap(x, capSpecs[i]);
            if (i + 1U < capCount) {
                x += elemGap;
                drawPlusSep(x);
                x += plusTxtSz.x + elemGap;
            }
        }
        x += chevGap;
    }

    const float cy = std::round(midY);
    list->AddTriangleFilled(ImVec2(x + chevW + 1.0F, cy + 1.0F),
                            ImVec2(x + 1.0F, cy - chevH * 0.5F + 1.0F),
                            ImVec2(x + 1.0F, cy + chevH * 0.5F + 1.0F),
                            IM_COL32(0, 0, 0, scaledAlpha(170)));
    list->AddTriangleFilled(ImVec2(x + chevW, cy),
                            ImVec2(x, cy - chevH * 0.5F),
                            ImVec2(x, cy + chevH * 0.5F),
                            accentCol);
    x += chevW + chevGap;

    const float sx = std::round(x);
    const float textY = std::round(midY - hud.FontSize * 0.50F);
    list->AddText(font, hud.FontSize, ImVec2(sx + 1.0F, textY + 1.0F), shadowCol, settingsText);
    list->AddText(font, hud.FontSize, ImVec2(sx, textY), labelCol, settingsText);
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
bool SetTitleSetting(std::string_view key, int valueIndex) {
    State& state = Get();
    const Row* row = state.TheMenu.Find(key);
    if (row == nullptr || row->Source != RowSource::TitleSetting) {
        return false;
    }
    const auto change = state.TheMenu.SetRowValue(key, valueIndex);
    if (!change.has_value()) {
        return false;
    }
    Apply(state, *change);
    return true;
}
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
        state.ButtonMapPresetFocused = false;
        state.ButtonMapShow3dsDiagram = false;
        state.ButtonMapCapturing = false;
        state.ButtonMapPendingB = false;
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
bool IsShortcutComboHeld(const SettingsMenu::Buttons& buttons) {
    return Get().TheMenu.IsComboHeld(buttons);
}
bool MenuShortcutUsesLRStartSelect() {
    return Get().TheMenu.ShortcutUsesLRStartSelect();
}
uint64_t LiveDisplayRevision() noexcept { return Get().LiveDisplayRevision.load(std::memory_order_acquire); }
void RefreshSavestateSlots() {
    State& state = Get();
    if (state.Initialised) {
        RefreshSavestateSlotCache(state);
    }
}
void MarkSavestateBannerShown() noexcept { Get().SavestateBannerShown.store(true, std::memory_order_release); }
bool ConsumeSavestateBannerShown() noexcept { return Get().SavestateBannerShown.exchange(false, std::memory_order_acq_rel); }
bool BindingCaptureActive() {
    const State& state = Get();
    return state.ButtonMapOpen && state.ButtonMapCapturing && !state.ButtonMapPendingB;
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

namespace {

// TitleOverlayCanvas over the host interface's background draw list: under
// the settings menu, toasts and hints, over the game picture.
class ImGuiTitleOverlayCanvas final : public StarboardCtr::TitleOverlayCanvas {
  public:
    ImGuiTitleOverlayCanvas(State& state, float width, float height)
        : mState(state), mList(ImGui::GetBackgroundDrawList()), mWidth(width), mHeight(height) {}

    [[nodiscard]] float Width() const noexcept override { return mWidth; }
    [[nodiscard]] float Height() const noexcept override { return mHeight; }

    void FillRect(const StarboardCtr::TitleOverlayRect& rect, uint32_t colour, float rounding) override {
        if (!rect.Valid()) return;
        mList->AddRectFilled(ImVec2(rect.X, rect.Y), ImVec2(rect.X + rect.W, rect.Y + rect.H), colour, rounding);
    }
    void FillRectCorners(const StarboardCtr::TitleOverlayRect& rect, uint32_t colour, float rounding,
                         uint32_t corners) override {
        if (!rect.Valid()) return;
        namespace Corner = StarboardCtr::TitleOverlayCorner;
        ImDrawFlags flags = ImDrawFlags_RoundCornersNone;
        if ((corners & Corner::All) != 0U) {
            flags = 0;
            if ((corners & Corner::TopLeft) != 0U) flags |= ImDrawFlags_RoundCornersTopLeft;
            if ((corners & Corner::TopRight) != 0U) flags |= ImDrawFlags_RoundCornersTopRight;
            if ((corners & Corner::BottomLeft) != 0U) flags |= ImDrawFlags_RoundCornersBottomLeft;
            if ((corners & Corner::BottomRight) != 0U) flags |= ImDrawFlags_RoundCornersBottomRight;
        }
        mList->AddRectFilled(ImVec2(rect.X, rect.Y), ImVec2(rect.X + rect.W, rect.Y + rect.H), colour, rounding,
                             flags);
    }
    void StrokeRect(const StarboardCtr::TitleOverlayRect& rect, uint32_t colour, float rounding,
                    float thickness) override {
        if (!rect.Valid()) return;
        mList->AddRect(ImVec2(rect.X, rect.Y), ImVec2(rect.X + rect.W, rect.Y + rect.H), colour, rounding, 0,
                       thickness);
    }
    void FillCircle(float cx, float cy, float radius, uint32_t colour) override {
        if (radius > 0.0F) mList->AddCircleFilled(ImVec2(cx, cy), radius, colour, 48);
    }
    void StrokeCircle(float cx, float cy, float radius, uint32_t colour, float thickness) override {
        if (radius > 0.0F) mList->AddCircle(ImVec2(cx, cy), radius, colour, 64, thickness);
    }
    void FillTriangle(float ax, float ay, float bx, float by, float cx, float cy, uint32_t colour) override {
        mList->AddTriangleFilled(ImVec2(ax, ay), ImVec2(bx, by), ImVec2(cx, cy), colour);
    }

    [[nodiscard]] StarboardCtr::TitleOverlaySize MeasureText(StarboardCtr::TitleOverlayFont font, float size,
                                                             std::string_view text) override {
        ImFont* used = Font(font, size);
        if (used == nullptr || text.empty()) return {0.0F, size};
        const ImVec2 measured = used->CalcTextSizeA(size, 1.0e9F, 0.0F, text.data(), text.data() + text.size());
        return {measured.x + (HeadingInBodyFont(font) ? HeadingShift(size) : 0.0F), measured.y};
    }
    void Text(StarboardCtr::TitleOverlayFont font, float size, float x, float y, uint32_t colour,
              std::string_view text, float wrapWidth) override {
        ImFont* used = Font(font, size);
        if (used == nullptr || text.empty()) return;
        mList->AddText(used, size, ImVec2(std::round(x), std::round(y)), colour, text.data(),
                       text.data() + text.size(), wrapWidth > 0.0F ? wrapWidth : 0.0F);
        if (HeadingInBodyFont(font)) {
            // The body face has one weight: a second pass makes the heading.
            mList->AddText(used, size, ImVec2(std::round(x) + HeadingShift(size), std::round(y)), colour,
                           text.data(), text.data() + text.size(), wrapWidth > 0.0F ? wrapWidth : 0.0F);
        }
    }

    void Image(uint32_t texture, const StarboardCtr::TitleOverlayRect& rect, float u0, float v0, float u1,
               float v1, uint32_t tint) override {
        if (texture == 0U || !rect.Valid()) return;
        mList->AddImage((ImTextureID)(uintptr_t)texture, ImVec2(rect.X, rect.Y),
                        ImVec2(rect.X + rect.W, rect.Y + rect.H), ImVec2(u0, v0), ImVec2(u1, v1), tint);
    }

    void ButtonGlyph(uint32_t button, float cx, float cy, float size, float alpha) override {
        namespace B = StarboardCtr::TitleOverlayButton;
        const ImU32 bg = ScaleAlpha(IM_COL32(255, 255, 255, 255), alpha);
        const ImU32 ink = ScaleAlpha(IM_COL32(36, 30, 24, 255), alpha);
        const ImVec2 centre(std::round(cx), std::round(cy));
        const char* round = button == B::A ? "A" : button == B::B ? "B" : button == B::X ? "X"
                            : button == B::Y ? "Y" : button == B::Plus ? "+" : button == B::Minus ? "-" : nullptr;
        if (round != nullptr) {
            DrawButtonBadge(mList, mState.Fonts, centre, size, round, bg, ink);
            return;
        }
        const char* cap = button == B::L ? "L" : button == B::R ? "R" : button == B::ZL ? "ZL"
                          : button == B::ZR ? "ZR" : button == B::L3 ? "L3" : button == B::R3 ? "R3" : nullptr;
        if (cap != nullptr) {
            DrawWideCapBadge(mList, mState.Fonts, centre, size, cap, bg, ink);
            return;
        }
        // Directions: a round badge with an arrow head.
        const float r = size * 0.46F;
        mList->AddCircleFilled(centre, r, bg, 28);
        mList->AddCircle(centre, r - std::max(1.5F, size * 0.075F) * 0.35F, ink, 28, std::max(1.5F, size * 0.075F));
        const float a = r * 0.5F;
        float dx = 0.0F;
        float dy = 0.0F;
        if (button == B::Up) dy = -1.0F;
        else if (button == B::Down) dy = 1.0F;
        else if (button == B::Left) dx = -1.0F;
        else if (button == B::Right) dx = 1.0F;
        else return;
        const ImVec2 tip(centre.x + dx * a, centre.y + dy * a);
        const ImVec2 left(centre.x - dx * a * 0.6F - dy * a, centre.y - dy * a * 0.6F - dx * a);
        const ImVec2 right(centre.x - dx * a * 0.6F + dy * a, centre.y - dy * a * 0.6F + dx * a);
        mList->AddTriangleFilled(tip, left, right, ink);
    }

    void ScreenRegion(const StarboardCtr::TitleOverlayScreenRegion& region) override {
        if (!region.Valid() || mState.TitleOverlayRegionCount >= mState.TitleOverlayRegions.size()) return;
        mState.TitleOverlayRegions[mState.TitleOverlayRegionCount++] = region;
    }

  private:
    // Headings follow the menu theme, like the settings menu's own title:
    // the game's big bitmap letters only where the theme asks for them, else
    // the sharp body face drawn as a heading.
    [[nodiscard]] bool HeadingInBodyFont(StarboardCtr::TitleOverlayFont font) const {
        return font == StarboardCtr::TitleOverlayFont::Title && mState.Fonts.Body != nullptr &&
               !StarboardCtr::GetTitleHooks().MenuTheme.UseGameOverlayTitleFont;
    }
    [[nodiscard]] static float HeadingShift(float size) { return std::max(1.0F, std::round(size * 0.04F)); }

    [[nodiscard]] ImFont* Font(StarboardCtr::TitleOverlayFont font, float size) const {
        const GameFonts& fonts = mState.Fonts;
        if (font == StarboardCtr::TitleOverlayFont::GameText) {
            if (fonts.Text != nullptr) return fonts.Text;
        }
        if (font == StarboardCtr::TitleOverlayFont::Title && !HeadingInBodyFont(font)) {
            if (fonts.Title != nullptr) return fonts.Title;
            if (fonts.Text != nullptr) return fonts.Text;
        }
        ImFont* body = BodyFont(fonts, size);
        return body != nullptr ? body : ImGui::GetFont();
    }

    State& mState;
    ImDrawList* mList;
    float mWidth;
    float mHeight;
};

} // namespace

void DrawTitleOverlay(uint32_t width, uint32_t height, double seconds) {
    State& state = Get();
    state.TitleOverlayRegionCount = 0U;
    const auto& provider = StarboardCtr::GetTitleHooks().NativeOverlay;
    if (!provider.Enabled() || width == 0U || height == 0U) return;
    ImGuiTitleOverlayCanvas canvas(state, static_cast<float>(width), static_cast<float>(height));
    provider.Draw(canvas, seconds);
}

void ClearTitleOverlayScreenRegions() {
    Get().TitleOverlayRegionCount = 0U;
}

std::span<const StarboardCtr::TitleOverlayScreenRegion> TitleOverlayScreenRegions() {
    const State& state = Get();
    return {state.TitleOverlayRegions.data(), state.TitleOverlayRegionCount};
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
        // Fullscreen dimmed backdrop split cleanly around overlayRect (and an
        // optional extracted side detail card cutout) so active UI panels stay
        // at 100% brightness while the 3D background dims softly.
        const float dimScale = std::clamp(
            std::isfinite(spec.DimAlphaScale) ? spec.DimAlphaScale : 1.0F,
            0.0F, 1.0F);
        const float unDimBot = std::clamp(
            std::isfinite(spec.UnDimBottomFraction) ? spec.UnDimBottomFraction : 0.0F,
            0.0F, 0.60F);
        const float dimMaxY = std::round(winH * (1.0F - unDimBot));
        const float dimFadeH = unDimBot > 0.001F ? std::round(winH * 0.055F) : 0.0F;
        const float dimSolidMaxY = std::max(0.0F, dimMaxY - dimFadeH);
        const auto addDimRect = [&](float x0, float y0, float x1, float y1) {
            if (x1 <= x0 || y1 <= y0 || dimScale <= 0.001F) {
                return;
            }
            const float clippedY1 = std::min(y1, dimMaxY);
            if (clippedY1 <= y0) {
                return;
            }
            const float baseAlpha = ease * dimScale;
            if (dimFadeH <= 0.5F || clippedY1 <= dimSolidMaxY) {
                list->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, clippedY1), ScaleAlpha(theme.Dim, baseAlpha));
                return;
            }
            if (y0 < dimSolidMaxY) {
                list->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, dimSolidMaxY), ScaleAlpha(theme.Dim, baseAlpha));
            }
            const float gradY0 = std::max(y0, dimSolidMaxY);
            if (clippedY1 > gradY0) {
                const float t0 = std::clamp((dimMaxY - gradY0) / dimFadeH, 0.0F, 1.0F);
                const float t1 = std::clamp((dimMaxY - clippedY1) / dimFadeH, 0.0F, 1.0F);
                const ImU32 cTop = ScaleAlpha(theme.Dim, baseAlpha * t0);
                const ImU32 cBot = ScaleAlpha(theme.Dim, baseAlpha * t1);
                list->AddRectFilledMultiColor(ImVec2(x0, gradY0), ImVec2(x1, clippedY1), cTop, cTop, cBot, cBot);
            }
        };
        const bool hasSideCutout =
            spec.HasSideCutout && spec.SideCutoutWidth > 0.0F && spec.SideCutoutHeight > 0.0F;
        if (hasSideCutout) {
            const ImVec2 cMin(std::round(spec.SideCutoutX), std::round(spec.SideCutoutY));
            const ImVec2 cMax(std::round(spec.SideCutoutX + spec.SideCutoutWidth),
                              std::round(spec.SideCutoutY + spec.SideCutoutHeight));
            const bool lowerOnLeft = pMin.x <= cMin.x;
            const ImVec2 leftMin = lowerOnLeft ? pMin : cMin;
            const ImVec2 leftMax = lowerOnLeft ? pMax : cMax;
            const ImVec2 rightMin = lowerOnLeft ? cMin : pMin;
            const ImVec2 rightMax = lowerOnLeft ? cMax : pMax;
            spanLeft = std::min(leftMin.x, rightMin.x);
            spanRight = std::max(leftMax.x, rightMax.x);
            spanTop = std::min(leftMin.y, rightMin.y);
            spanBottom = std::max(leftMax.y, rightMax.y);
            if (dimScale > 0.001F) {
                const float bandBot = std::min(spanBottom, dimMaxY);
                addDimRect(0.0F, 0.0F, winW, spanTop);
                addDimRect(0.0F, bandBot, winW, dimMaxY);
                addDimRect(0.0F, spanTop, leftMin.x, bandBot);
                addDimRect(leftMax.x, spanTop, rightMin.x, bandBot);
                addDimRect(rightMax.x, spanTop, winW, bandBot);
                addDimRect(leftMin.x, spanTop, leftMax.x, std::min(leftMin.y, bandBot));
                addDimRect(leftMin.x, leftMax.y, leftMax.x, bandBot);
                addDimRect(rightMin.x, spanTop, rightMax.x, std::min(rightMin.y, bandBot));
                addDimRect(rightMin.x, rightMax.y, rightMax.x, bandBot);
                const float chamferFrac = std::clamp(
                    std::isfinite(spec.SideCutoutCornerChamfer) ? spec.SideCutoutCornerChamfer : 0.0F,
                    0.0F, 0.25F);
                const float cLeg = std::round(
                    std::min(cMax.x - cMin.x, cMax.y - cMin.y) * chamferFrac);
                if (cLeg >= 2.0F) {
                    const ImU32 cornerDim = ScaleAlpha(theme.Dim, ease * dimScale);
                    list->AddTriangleFilled(cMin, ImVec2(cMin.x + cLeg, cMin.y), ImVec2(cMin.x, cMin.y + cLeg), cornerDim);
                    list->AddTriangleFilled(ImVec2(cMax.x, cMin.y), ImVec2(cMax.x - cLeg, cMin.y), ImVec2(cMax.x, cMin.y + cLeg), cornerDim);
                    list->AddTriangleFilled(ImVec2(cMin.x, cMax.y), ImVec2(cMin.x + cLeg, cMax.y), ImVec2(cMin.x, cMax.y - cLeg), cornerDim);
                    list->AddTriangleFilled(cMax, ImVec2(cMax.x - cLeg, cMax.y), ImVec2(cMax.x, cMax.y - cLeg), cornerDim);
                }
            }
        } else if (dimScale > 0.001F) {
            const float clippedPMaxY = std::min(pMax.y, dimMaxY);
            addDimRect(0.0F, 0.0F, winW, pMin.y);
            addDimRect(0.0F, clippedPMaxY, winW, dimMaxY);
            addDimRect(0.0F, pMin.y, pMin.x, clippedPMaxY);
            addDimRect(pMax.x, pMin.y, winW, clippedPMaxY);
        }

        // Crisp multi-pass elevation shadow and rounded accent border strictly outside overlayRect.
        drawOutsideRing(pMin, pMax, rim, s1, std::min(s2, rim), ScaleAlpha(theme.Shadow, 0.24F * ease),
                        outerRadius + rim + s1 * 0.5F);
        drawOutsideRing(pMin, pMax, rim, s2, std::min(s3, rim), ScaleAlpha(theme.Shadow, 0.44F * ease),
                        outerRadius + rim + s2 * 0.5F);
        drawOutsideRing(pMin, pMax, rim, s3, std::min(1.5F, rim), ScaleAlpha(theme.Shadow, 0.64F * ease),
                        outerRadius + rim + s3 * 0.5F);
        drawOutsideRing(pMin, pMax, accent, rim, 0.0F,
                        spec.DarkRim ? ScaleAlpha(theme.Shadow, 0.80F * ease) : ScaleAlpha(theme.Rim, ease),
                        outerRadius + rim * 0.5F);
        drawOutsideRing(pMin, pMax, 0.0F, accent, 0.0F,
                        spec.DarkRim ? ScaleAlpha(theme.Shadow, 0.90F * ease) : ScaleAlpha(theme.SelectRim, ease),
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
#if defined(__SWITCH__)
        constexpr const char* kLeftTabKey = "L";
        constexpr const char* kRightTabKey = "R";
#else
        constexpr const char* kLeftTabKey = "ZL";
        constexpr const char* kRightTabKey = "ZR";
#endif
        if (spec.ZlTabLabel != nullptr && spec.ZlTabLabel[0] != '\0') {
            tabs[tabCount++] = {1U, kLeftTabKey, spec.ZlTabLabel, 0.0F};
        }
        if (spec.BaseTabLabel != nullptr && spec.BaseTabLabel[0] != '\0') {
            tabs[tabCount++] = {0U, "-", spec.BaseTabLabel, 0.0F};
        }
        if (spec.ZrTabLabel != nullptr && spec.ZrTabLabel[0] != '\0') {
            tabs[tabCount++] = {2U, kRightTabKey, spec.ZrTabLabel, 0.0F};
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
            float curX = std::clamp(std::round((winW - totalW) * 0.5F), edgePad, maxBarX);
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
    if (!spec.HideFooterLegend) {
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

        const float touchW = spec.HideTouchCursorHint
                                 ? 0.0F
                                 : (capWFor("R-Stick") + pieceGap + plusW + pieceGap + capWFor("A") +
                                    pieceGap * 1.4F + TextWidth(lblFont, lblSz, "Touch"));
        float contentW = 0.0F;
        if (spec.BootPhase) {
            const float selectW = capWFor("D-Pad") + pieceGap + slashW + pieceGap + capWFor("A") +
                                  pieceGap * 1.4F + TextWidth(lblFont, lblSz, "Select");
            contentW = selectW;
        } else if (spec.AutoModalMode) {
            const float selectW = capWFor("D-Pad") + pieceGap + slashW + pieceGap + capWFor("A") +
                                  pieceGap * 1.4F + TextWidth(lblFont, lblSz, "Select");
            const float backW = capWFor("B") + pieceGap * 1.4F + TextWidth(lblFont, lblSz, "Back");
            contentW = selectW + itemGap + backW;
        } else {
            float closeW = capWFor("-");
            if (spec.ClosesOnB) {
                closeW += pieceGap + slashW + pieceGap + capWFor("B");
            }
            closeW += pieceGap * 1.4F + TextWidth(lblFont, lblSz, "Close");
            contentW = closeW;
        }
        if (!spec.HideTouchCursorHint) {
            contentW += itemGap + touchW;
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
            x += drawKeyCap(x, fMidY, capH, "D-Pad", bBg, bBorder, bInk) + pieceGap;
            drawLabel("/", sepCol);
            x += pieceGap;
            x += drawKeyCap(x, fMidY, capH, "A", bBg, bBorder, bInk) + pieceGap * 1.4F;
            drawLabel("Select", lCol);
            x += itemGap;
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
        if (!spec.HideTouchCursorHint) {
            x += itemGap;
            x += drawKeyCap(x, fMidY, capH, "R-Stick", bBg, bBorder, bInk) + pieceGap;
            drawLabel("+", sepCol);
            x += pieceGap;
            x += drawKeyCap(x, fMidY, capH, "A", bBg, bBorder, bInk) + pieceGap * 1.4F;
            drawLabel("Touch", lCol);
        }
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

void DrawSubtitleStripBackdrop(ImDrawList* list, float winW, float winH, float alpha,
                               float stripHeightFraction) {
    if (winW <= 0.0F || winH <= 0.0F) {
        return;
    }
    const float clampedAlpha = std::clamp(alpha, 0.0F, 1.0F);
    if (clampedAlpha <= 0.01F) {
        return;
    }
    if (list == nullptr) {
        list = ImGui::GetForegroundDrawList();
        if (list == nullptr) {
            return;
        }
    }
    const float frac = std::clamp(stripHeightFraction, 0.04F, 0.45F);
    const float stripH = std::round(winH * frac);
    const float topY = std::max(0.0F, winH - stripH);
    const float midY = std::round(topY + stripH * 0.36F);
    const auto& theme = StarboardCtr::GetTitleHooks().MenuTheme;

    // Two-band vertical gradient scrim: 0% at top edge easing smoothly into
    // 72% charcoal at the bottom edge so cinema captions stay legible over
    // bright scenes without framing them in an opaque box.
    const ImU32 colTop = IM_COL32(10, 12, 16, 0);
    const ImU32 colMid = IM_COL32(10, 12, 16, static_cast<int>(std::lround(255.0F * 0.44F * clampedAlpha)));
    const ImU32 colBot = IM_COL32(10, 12, 16, static_cast<int>(std::lround(255.0F * 0.72F * clampedAlpha)));
    list->AddRectFilledMultiColor(ImVec2(0.0F, topY), ImVec2(winW, midY), colTop, colTop, colMid, colMid);
    list->AddRectFilledMultiColor(ImVec2(0.0F, midY), ImVec2(winW, winH), colMid, colMid, colBot, colBot);

    // Subtle tapered hairline accent near the upper portion of the strip.
    const float lineInset = std::round(winW * 0.14F);
    const float lineY = std::round(topY + stripH * 0.16F);
    const ImU32 lineMid = ScaleAlpha(theme.Rim, 0.18F * clampedAlpha);
    const ImU32 lineEdge = WithAlpha(theme.Rim, 0U);
    const float midX = winW * 0.5F;
    list->AddRectFilledMultiColor(ImVec2(lineInset, lineY), ImVec2(midX, lineY + 1.0F),
                                  lineEdge, lineMid, lineMid, lineEdge);
    list->AddRectFilledMultiColor(ImVec2(midX, lineY), ImVec2(winW - lineInset, lineY + 1.0F),
                                  lineMid, lineEdge, lineEdge, lineMid);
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
    if (state.MiiPickerOpen) return true;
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
    if (state.Initialised) {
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
    if (state.MiiPickerOpen) {
        state.MiiPickerEntries = StarboardCtr::MiiBridge::Entries();
        if (state.MiiPickerEntries.empty()) {
            StarboardCtr::StarboardMiiEntry fallback{};
            fallback.DisplayName = "Mii";
            fallback.SourceTag = "default";
            fallback.Cfsd = StarboardCtr::ConvertSwitchCharInfoToCtrMii(StarboardCtr::SwitchCharInfoRaw{}, 0U);
            state.MiiPickerEntries.push_back(std::move(fallback));
        }
        const size_t activeIdx = StarboardCtr::MiiBridge::ActiveIndex();
        state.MiiPickerSelected = activeIdx < state.MiiPickerEntries.size()
                                      ? static_cast<int>(activeIdx)
                                      : std::clamp(state.MiiPickerSelected, 0,
                                                   static_cast<int>(state.MiiPickerEntries.size()) - 1);
        state.MiiPickerWaitRelease = true;
        state.MiiPickerAtlasDirty = true;
    }
}

void OpenMiiPicker(const CtrMiiSelectorRequest& request) {
    State& state = Get();
    if (state.TheMenu.Open()) {
        state.TheMenu.SetOpen(false);
    }
    state.TexPackOpen = false;
    state.TexPackWaitRelease = false;
    state.TexPackGrabbed = false;
    state.TexPackPreGrabOrder.clear();
    state.MiiPickerEntries = StarboardCtr::MiiBridge::Entries();
    if (state.MiiPickerEntries.empty()) {
        StarboardCtr::MiiBridge::Refresh();
        state.MiiPickerEntries = StarboardCtr::MiiBridge::Entries();
    }
    if (state.MiiPickerEntries.empty()) {
        StarboardCtr::StarboardMiiEntry fallback{};
        fallback.DisplayName = "Mii";
        fallback.SourceTag = "default";
        fallback.Cfsd = StarboardCtr::ConvertSwitchCharInfoToCtrMii(StarboardCtr::SwitchCharInfoRaw{}, 0U);
        state.MiiPickerEntries.push_back(std::move(fallback));
    }
    state.MiiPickerOpen = true;
    state.MiiPickerAtlasDirty = true;
    state.MiiPickerEnableCancel = request.EnableCancelButton;
    state.MiiPickerEnableGuest = request.EnableGuestMii;
    state.MiiPickerTitle = request.Title.empty() ? std::string("Select a Mii") : request.Title;
    const size_t entryCount = state.MiiPickerEntries.size();
    const size_t activeIdx = StarboardCtr::MiiBridge::ActiveIndex();
    if (request.InitialIndex > 0U && static_cast<size_t>(request.InitialIndex) < entryCount) {
        state.MiiPickerSelected = static_cast<int>(request.InitialIndex);
    } else if (activeIdx < entryCount) {
        state.MiiPickerSelected = static_cast<int>(activeIdx);
    } else {
        state.MiiPickerSelected = 0;
    }
    state.MiiPickerScroll = 0;
    state.MiiPickerWaitRelease = true;
    state.MiiPickerPrevA = true;
    state.MiiPickerPrevB = true;
    state.MiiPickerPrevY = true;
    state.MiiPickerMoveDirX = 0;
    state.MiiPickerMoveDirY = 0;
    state.MiiPickerMoveSeconds = 0.0;
    state.MiiPickerMoveRepeats = 0;
    state.PendingMiiPickerResult.reset();
    state.LogLines.push_back("mii_picker=open");
}

void CloseMiiPicker() {
    State& state = Get();
    const bool wasOpen = state.MiiPickerOpen;
    state.MiiPickerOpen = false;
    state.MiiPickerWaitRelease = false;
    state.PendingMiiPickerResult.reset();
    if (wasOpen) {
        state.MiiEditorPendingFrames = 0;
        state.MiiEditorRequested = false;
        state.CloseWaitButtonRelease = true;
    }
}

bool MiiPickerOpen() {
    return Get().MiiPickerOpen;
}

std::optional<MiiPickerResult> ConsumeMiiPickerResult() {
    State& state = Get();
    if (!state.PendingMiiPickerResult.has_value()) {
        return std::nullopt;
    }
    auto out = std::move(state.PendingMiiPickerResult);
    state.PendingMiiPickerResult.reset();
    return out;
}

void Shutdown() {
    State& state = Get();
    FlushPendingTexturePackFile(state);
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    state.UpdaterCancel.store(true, std::memory_order_release);
    JoinUpdaterThread(state);
    JoinReleaseListThread(state);
#endif
    if (state.ButtonMapCapturing && state.ControlConfig != nullptr) {
        state.ControlConfig->CancelBindingCapture();
    }
    state.ButtonMapOpen = false;
    state.ButtonMapPresetFocused = false;
    state.ButtonMapCapturing = false;
    state.ButtonMapPendingB = false;
    state.ButtonMapWaitRelease = false;
    state.TexPackOpen = false;
    state.TexPackWaitRelease = false;
    state.TexPackGrabbed = false;
    state.TexPackPreGrabOrder.clear();
    state.TexPackItems.clear();
    state.TexPackTogglePos.clear();
    state.MiiPickerOpen = false;
    state.MiiPickerWaitRelease = false;
    state.MiiPickerEntries.clear();
    state.MiiPickerAtlasDirty = false;
    if (state.MiiPickerAtlasTexId != 0U) {
        Fast::Deko3dUnregisterImGuiTexture(state.MiiPickerAtlasTexId);
        state.MiiPickerAtlasTexId = 0U;
    }
    state.MiiPickerAtlasCols = 0U;
    state.MiiPickerAtlasRows = 0U;
    state.MiiPickerAtlasCount = 0U;
    state.PendingMiiPickerResult.reset();
    state.ConfirmModal.Close();
    state.ConfirmWaitRelease = false;
    state.PendingSavestateRequest.reset();
    state.PendingSavestateFrames = 0;
    state.SavestateBannerShown.store(false, std::memory_order_release);
    state.PrevQuickSaveCombo = false;
    state.PrevQuickLoadCombo = false;
    state.PrevSavestateL3 = false;
    state.SavestateShortcutArmed = false;
    state.SavestateShortcutSuppressActive = false;
    state.SavestateShortcutWaitRelease = false;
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

namespace StarboardCtr {

uint32_t RegisterTitleOverlayTexture(uint32_t existingKey, std::span<const uint8_t> rgba8, uint32_t width,
                                     uint32_t height) {
    if (width == 0U || height == 0U || rgba8.size() < static_cast<size_t>(width) * height * 4U) {
        return 0U;
    }
    return Fast::Deko3dRegisterImGuiRgba8Texture(existingKey, rgba8.data(), width, height);
}

void UnregisterTitleOverlayTexture(uint32_t key) {
    if (key != 0U) {
        Fast::Deko3dUnregisterImGuiTexture(key);
    }
}

std::optional<std::vector<uint8_t>> ReadTitleGameFile(std::string_view path) {
    std::filesystem::path image;
    uint64_t offset = 0U;
    uint64_t size = 0U;
    {
        auto& location = Sm3dlNativeGame::SettingsMenuRuntime::TitleGameData();
        std::lock_guard<std::mutex> lock(location.Mutex);
        image = location.Image;
        offset = location.Offset;
        size = location.Size;
    }
    if (image.empty() || path.empty()) {
        return std::nullopt;
    }
    return Sm3dlNativeGame::ReadCtrRomFsFile(image, offset, size, path);
}

std::optional<std::vector<uint8_t>> ReadTitleGameArchive(std::string_view path) {
    const auto packed = ReadTitleGameFile(path);
    if (!packed.has_value() || packed->empty()) {
        return std::nullopt;
    }
    return Sm3dlNativeGame::DecompressCtrYaz0(*packed);
}

std::string TitleActiveLanguageCode() {
    const auto& state = Sm3dlNativeGame::SettingsMenuRuntime::Get();
    return state.ActiveBootLanguageCode.empty() ? std::string("en") : state.ActiveBootLanguageCode;
}

uint64_t TitleOverlayAssetGeneration() noexcept {
    const auto& pack = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
    const uint64_t gen = pack.PackGeneration();
    const uint64_t ready = pack.IsIndexReady() ? 1ULL : 0ULL;
    const uint64_t upscale = Fast::Sm3dl::PicaUiUpscaleConfigured() ? 1ULL : 0ULL;
    return (gen << 2U) | (ready << 1U) | upscale;
}

namespace {

struct TitleLayoutArchiveCache {
    std::mutex Mutex;
    std::string Path;
    std::vector<uint8_t> Archive;
};

TitleLayoutArchiveCache& TitleLayoutArchive() noexcept {
    static TitleLayoutArchiveCache* cache = new TitleLayoutArchiveCache();
    return *cache;
}

} // namespace

std::optional<TitleOverlayPixels> ReadTitleLayoutImage(std::string_view archivePath,
                                                       std::string_view imageName,
                                                       uint32_t maxExtent) {
    auto& cache = TitleLayoutArchive();
    std::lock_guard<std::mutex> lock(cache.Mutex);
    if (cache.Path != archivePath || cache.Archive.empty()) {
        cache.Path.clear();
        cache.Archive.clear();
        const auto packed = ReadTitleGameFile(archivePath);
        if (!packed.has_value()) {
            return std::nullopt;
        }
        auto archive = Sm3dlNativeGame::DecompressCtrYaz0(*packed);
        if (!archive.has_value() || archive->empty()) {
            return std::nullopt;
        }
        cache.Archive = std::move(*archive);
        cache.Path.assign(archivePath);
    }
    const auto file = Sm3dlNativeGame::FindCtrSarcFile(cache.Archive, imageName);
    if (!file.has_value()) {
        return std::nullopt;
    }
    if (maxExtent > 0U) {
        if (const auto header = Sm3dlNativeGame::ParseCtrLayoutImageHeader(*file); header.has_value()) {
            const auto& pack = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
            std::optional<Sm3dlNativeGame::CtrLayoutImage> storedNative;
            if (pack.IsIndexReady() && pack.HasIndexedTextures()) {
                ::Sm3dl::Renderer::AzaharTextureRequest req{};
                req.Width = static_cast<uint16_t>(header->StoredWidth);
                req.Height = static_cast<uint16_t>(header->StoredHeight);
                req.NativeFormat = header->PicaFormat;
                req.NativeBytes = std::span<const uint8_t>(file->data(), header->StoredBytes);
                if (pack.PackHasLegacyTextures() && header->PicaFormat >= 5U) {
                    storedNative = Sm3dlNativeGame::DecodeCtrLayoutImageStored(*file);
                    if (storedNative.has_value()) {
                        req.NativeRgba8 = storedNative->Rgba8;
                    }
                }
                if (const auto rep = pack.ResolveOverlayRgba8(req);
                    rep != nullptr && rep->Width > 0U && rep->Height > 0U &&
                    rep->Rgba8 != nullptr && !rep->Rgba8->empty()) {
                    if (auto extracted = Sm3dlNativeGame::ExtractCtrLayoutImageFromStoredRgba8(
                            *header, *rep->Rgba8, rep->Width, rep->Height, maxExtent);
                        extracted.has_value()) {
                        TitleOverlayPixels pixels;
                        pixels.Width = extracted->Width;
                        pixels.Height = extracted->Height;
                        pixels.Rgba8 = std::move(extracted->Rgba8);
                        return pixels;
                    }
                }
            }
            if (!storedNative.has_value()) {
                storedNative = Sm3dlNativeGame::DecodeCtrLayoutImageStored(*file);
            }
            if (storedNative.has_value()) {
                const uint32_t maxStored = std::max(storedNative->Width, storedNative->Height);
                if (Fast::Sm3dl::PicaUiUpscaleConfigured() && maxStored < maxExtent && maxStored <= 128U) {
                    const uint32_t scale = (maxStored * 4U <= maxExtent * 2U && maxStored <= 64U) ? 4U : 2U;
                    Fast::Sm3dl::PicaUiUpscaleResult upscaled;
                    if (Fast::Sm3dl::UpscalePicaUiRgba8(storedNative->Rgba8, storedNative->Width, storedNative->Height,
                                                        scale, false, false, upscaled) &&
                        !upscaled.Rgba8.empty()) {
                        if (auto extracted = Sm3dlNativeGame::ExtractCtrLayoutImageFromStoredRgba8(
                                *header, upscaled.Rgba8, upscaled.Width, upscaled.Height, maxExtent);
                            extracted.has_value()) {
                            TitleOverlayPixels pixels;
                            pixels.Width = extracted->Width;
                            pixels.Height = extracted->Height;
                            pixels.Rgba8 = std::move(extracted->Rgba8);
                            return pixels;
                        }
                    }
                }
                if (auto extracted = Sm3dlNativeGame::ExtractCtrLayoutImageFromStoredRgba8(
                        *header, storedNative->Rgba8, storedNative->Width, storedNative->Height, maxExtent);
                    extracted.has_value()) {
                    TitleOverlayPixels pixels;
                    pixels.Width = extracted->Width;
                    pixels.Height = extracted->Height;
                    pixels.Rgba8 = std::move(extracted->Rgba8);
                    return pixels;
                }
            }
        }
    }
    auto image = Sm3dlNativeGame::DecodeCtrLayoutImage(*file);
    if (!image.has_value()) {
        return std::nullopt;
    }
    TitleOverlayPixels pixels;
    pixels.Width = image->Width;
    pixels.Height = image->Height;
    pixels.Rgba8 = std::move(image->Rgba8);
    return pixels;
}

void ReleaseTitleLayoutArchive() {
    auto& cache = TitleLayoutArchive();
    std::lock_guard<std::mutex> lock(cache.Mutex);
    cache.Path.clear();
    cache.Archive.clear();
    cache.Archive.shrink_to_fit();
}

} // namespace StarboardCtr
