#pragma once

#include "sm3dl_native_settings_menu_runtime.h"
#include "sm3dl_native_settings_menu_overlay_internal.h"

#include "ctr_title_profile.h"
#include "fast/backends/gfx_deko3d.h"
#include "sm3dl/renderer/azahar_texture_pack.h"
#include "sm3dl_native_control_config.h"
#include "sm3dl_savestate_library.h"
#include "starboard_mii_bridge.h"
#include "starboard_single_joycon_mapping.h"
#include "starboard_title_hooks.h"

#include <imgui.h>

#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
#include "sm3dl_switch_updater.h"
#include <thread>
#endif

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Sm3dlNativeGame::SettingsMenuRuntime::Detail {

using namespace SettingsMenu;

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

// An edit of the single Joy-Con Button Mapping list (A / Right: next target,
// Left: previous, Y: reset the row, X: reset the single Joy-Con profile).
enum class SingleJoyConMapEdit : uint8_t { None, Next, Previous, ResetSlot, ResetAll };

inline ButtonMappingPreset DefaultTitleButtonMappingPreset() noexcept {
    return StarboardCtr::GetTitleHooks().DefaultTriggersAsShoulders
               ? ButtonMappingPreset::Switch3dWorld
               : ButtonMappingPreset::Default;
}

inline const char* ButtonMapActionLabel(size_t idx) noexcept {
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

inline const char* SwitchGamepadButtonLabel(NativeGamepadButton button) noexcept {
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

inline std::array<NativeGamepadButton, kButtonMapEntryCount> PresetGamepadButtons(ButtonMappingPreset preset) noexcept {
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

inline std::array<NativeGamepadButton, kButtonMapEntryCount> ExtractMappedButtons(
    const NativeControlConfig& cfg) noexcept {
    std::array<NativeGamepadButton, kButtonMapEntryCount> out{};
    for (size_t i = 0U; i < kButtonMapEntryCount; ++i) {
        const size_t actionIdx = static_cast<size_t>(kButtonMapEntries[i].Action);
        out[i] = actionIdx < cfg.Bindings.size() ? cfg.Bindings[actionIdx].Gamepad
                                                 : NativeGamepadButton::None;
    }
    return out;
}

inline void WriteMappedButtons(NativeControlConfig& cfg,
                        const std::array<NativeGamepadButton, kButtonMapEntryCount>& mapped) noexcept {
    for (size_t i = 0U; i < kButtonMapEntryCount; ++i) {
        const size_t actionIdx = static_cast<size_t>(kButtonMapEntries[i].Action);
        if (actionIdx < cfg.Bindings.size()) {
            cfg.Bindings[actionIdx].Gamepad = mapped[i];
        }
    }
}

inline std::optional<ButtonMappingPreset> DetectActiveButtonMappingPreset(const NativeControlConfig& cfg) noexcept {
    const auto current = ExtractMappedButtons(cfg);
    for (size_t i = 0U; i < kButtonMappingPresetCount; ++i) {
        const auto preset = static_cast<ButtonMappingPreset>(i);
        if (current == PresetGamepadButtons(preset)) {
            return preset;
        }
    }
    return std::nullopt;
}

inline bool IsLiveMenuButtonHeld(const Buttons& live, NativeGamepadButton button) noexcept {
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

constexpr int kAutoSavestateSlotCount = kAutoSavestateMaxRingSlotCount;

inline bool IsRewindFilmstripRowKey(std::string_view key) noexcept {
    return key == "savestate_rewind_strip";
}

inline int SavestateSlotIndexFromKey(std::string_view key) noexcept {
    for (int i = 0; i < kSavestateSlotCount; ++i) {
        if (key == kSavestateSlotKeys[static_cast<size_t>(i)]) {
            return i;
        }
    }
    return -1;
}

inline constexpr float kBodyFontLargePixels = 32.0F;
inline constexpr float kBodyFontSmallPixels = 18.0F;
inline constexpr float kBodyFontSmallCutoffPixels = 22.0F;
inline constexpr int kMiiPickerCols = 4;
inline constexpr int kMiiPickerVisibleRows = 2;
inline constexpr float kUpdateToastDurationSeconds = 7.0F;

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
    // Sorted codepoints genuinely present in the game's title BCFNT/BFFNT
    // (excluding ImGui ProggyClean ASCII fallbacks added by AddGameFont).
    std::vector<uint32_t> TitleNativeGlyphs;
};

struct State {
    // NoteButtonHintButtons: the kinds held at the last sample and when each
    // was released.
    bool Initialised = false;
    Menu TheMenu;
    std::string ConfigDirectory; // empty: no writes (desktop without SM3DL_SETTINGS_MENU_CONFIG_DIR)
    std::vector<std::string> LogLines;
    std::vector<ScriptStep> Script;
    size_t ScriptIndex = 0;
    uint64_t HostFrame = 0;
    int FpsCounterPosition = 0; // 0 = off, 1 = bottom left, 2 = bottom right
    bool GpuTime = false;
    bool ClockOverlay = false;
    bool ButtonHints = true;
    bool MotionControls = true;
    float CameraZoom = 1.0F;
    bool CameraPitch = true;
    bool RightStickCamera = true;
    bool InvertCameraX = false;
    bool InvertCameraY = false;
    bool InvertAimX = false;
    bool InvertAimY = false;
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
    uint32_t DistanceFogPercent = 100U;
    uint8_t HdTextureScaleShift = 0U;
    std::atomic<uint8_t> HandheldGpuMode{static_cast<uint8_t>(Sm3dlNativeGame::HandheldGpuMode::Auto)};
    std::atomic<uint8_t> HandheldRamMode{static_cast<uint8_t>(Sm3dlNativeGame::HandheldRamMode::Auto)};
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
    // Button Mapping opened while a single sideways Joy-Con is active: the
    // list shows that Joy-Con's six buttons and edits its own profile
    // (starboard_single_joycon_mapping.h), never the full controller's.
    bool ButtonMapSingleJoyCon = false;
    StarboardCtr::SingleJoyConMapping SingleJoyConMap{};
    std::string ButtonMapFeedbackText;
    std::chrono::steady_clock::time_point ButtonMapFeedbackExpiresAt{};
    bool TexPackOpen = false;
    bool TexPackWaitRelease = false;
    bool TexPackGrabbed = false;
    int TexPackPreGrabSelected = 0;
    std::vector<Sm3dl::Renderer::AzaharDiscoveredTexturePack> TexPackPreGrabOrder;
    std::vector<Sm3dl::Renderer::AzaharDiscoveredTexturePack> TexPackItems;
    std::vector<float> TexPackTogglePos;
    float TexPackHdHudTogglePos = 0.0F;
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
    struct AutoSavestateSlotInfo {
        bool Occupied = false;
        int RingIndex = 0;
        std::filesystem::path FilePath;
        std::filesystem::path ThumbnailPath;
        bool HasThumbnail = false;
        std::string StatusText;
    };
    std::array<SavestateSlotInfo, kSavestateSlotCount> SavestateSlotInfos{};
    std::vector<AutoSavestateSlotInfo> RewindSnapshots;
    std::atomic<bool> SavestateSlotsDirty{true};
    int RewindSelectedIndex = 0;
    float RewindScrollPos = 0.0F;
    int RewindMoveDir = 0;
    double RewindMoveSeconds = 0.0;
    int RewindMoveRepeats = 0;
    bool RewindAtlasDirty = false;
    uint32_t RewindAtlasTexId = 0U;
    uint32_t RewindAtlasCols = 0U;
    uint32_t RewindAtlasRows = 0U;
    uint32_t RewindAtlasCount = 0U;
    std::array<uint8_t, kAutoSavestateMaxRingSlotCount> RewindAtlasSlotValid{};
    SavestateSubView ActiveSavestateSubView = SavestateSubView::Manual;
    bool ListAllSettings = false;
    int AutoSaveIntervalSeconds = 0;
    int AutoSaveMaxKeep = kDefaultAutoSaveMaxKeep;
    bool AutoSaveToast = false;
    AutoSaveCustomModalState AutoSaveCustomModal{};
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
    bool PrevMenuA = false;
    bool PrevMenuZL = false;
    bool PrevMenuZR = false;
    bool PrevMenuLeft = false;
    bool PrevMenuRight = false;
    bool CopyQuickModalOpen = false;
    int CopyQuickModalCursor = 1; // target manual slot (0..4 for Rewind, 1..4 for Quick)
    int CopyModalSourceAutoIndex = -1; // -1 = Quick slot, 0..N-1 = RewindSnapshots[idx]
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
    SettingsMenuRuntime::StatusToastStyle StatusToastPlacement =
        SettingsMenuRuntime::StatusToastStyle::Default;
    std::chrono::steady_clock::time_point StatusToastStartedAt{};
    std::chrono::steady_clock::time_point StatusToastExpiresAt{};
    std::vector<GameLanguage> AvailableLanguages;
    std::string ActiveBootLanguageCode = "en";
    std::string ActiveBootLanguageLabel = "English";
    std::string AutoLanguageCode = "en";
    std::string SelectedUiLanguageCode = "en";
    bool CodePatchAvailable = false;
    bool CodePatchActiveAtBoot = false;
    bool CodePatchHdHudAvailable = false;
    bool CodePatchHdHudActiveAtBoot = false;
    bool CodePatchHdHudEnabled = false;
    std::string CodePatchLabel = "Code Patch";
    std::string CodePatchVariant;
    bool CodePatchReloadUnavailable = false;
    bool DevModeUnlocked = false;
    int8_t DisplayBrightnessPercent = 0;
    uint8_t DisplayColorProfile = 0U;
    uint8_t DisplayScreenScalePercent = 100U;
    bool PauseGame = true;
    bool MiiEditorRequested = false;
    int MiiEditorPendingFrames = 0;
    double GpuMs = 0.0;
    std::chrono::steady_clock::time_point LastSample{};
    GameFonts Fonts;
    // The lower-screen regions the title overlay asked for in its last Draw.
    struct MenuUiAnim {
        bool Active = false;
        size_t LastCategory = 0;
        std::string LastSubPage;
        size_t ScrollTop = 0;
        float FocusY = 0.0F;
        float SidebarFocusY = 0.0F;
        float PageSlideX = 0.0F;
        float PageFade = 1.0F;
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

inline bool HasTexturePacksInstalled(
    const std::vector<Sm3dl::Renderer::AzaharDiscoveredTexturePack>& packs) noexcept {
#if defined(__SWITCH__)
    return Fast::Deko3d::HasInstalledTexturePack() || !packs.empty();
#else
    return !packs.empty();
#endif
}

void DrawMenu(State& state, float width, float height);
void ReleaseRewindAtlas(State& state) noexcept;
void DrawMiiPicker(State& state, float width, float height);
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
float DrawUpdateToast(State& state, float width, float height, float bottomHudLift,
                      bool overlayTopLeft, float shortcutStackOffset = 0.0F,
                      float offsetX = 0.0F, float shortcutBottomLeftRightX = 0.0F);
#endif
void DrawStatusToast(State& state, float width, float height, float bottomHudLift,
                     bool overlayTopLeft, float extraStackOffset = 0.0F,
                     float offsetX = 0.0F, float avoidHeight = 0.0F,
                     float shortcutBottomLeftRightX = 0.0F);

} // namespace Sm3dlNativeGame::SettingsMenuRuntime::Detail
