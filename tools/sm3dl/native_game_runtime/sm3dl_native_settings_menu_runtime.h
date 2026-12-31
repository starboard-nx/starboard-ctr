#pragma once

#include "ctr_gateway_cheats.h"
#include "ctr_handheld_clocks.h"
#include "ctr_single_screen_layout.h"
#include "sm3dl_game_language.h"
#include "starboard_cutscene_skip.h"
#include "starboard_title_overlay.h"

#include <span>

// The in-game settings menu as the window uses it (state machine in
// sm3dl_native_settings_menu.h): the rows of this port's switches, their
// configured values, the files, the game's own fonts for its text and the
// drawing. Everything here runs on the thread that runs the frame loop; the
// file writes go to a thread of their own.

#include "sm3dl_native_settings_menu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

struct ImDrawData;
struct ImDrawList;
struct ImFont;

namespace Sm3dlNativeGame {
class NativeControlConfigRuntime;
class SavestateLibrary;
struct CtrMiiSelectorRequest;
} // namespace Sm3dlNativeGame

namespace Sm3dlNativeGame::SettingsMenuRuntime {

// Shared compact corner HUD pill geometry used across FPS, GPU time, A/B test
// label, and launch update toast overlays so stacked corner widgets align
// consistently at both 720p handheld and 1080p docked.
struct CornerHudPillMetrics {
    float FontSize = 18.0F;
    float PadX = 9.0F;
    float PadY = 4.0F;
    float MarginX = 9.0F;
    float MarginY = 7.0F;
    float Gap = 6.0F;
    float PillHeight = 26.0F;
};

[[nodiscard]] inline CornerHudPillMetrics ComputeCornerHudPillMetrics(float height) noexcept {
    CornerHudPillMetrics m{};
    m.FontSize = std::max(14.0F, std::round(height / 40.0F));
    m.PadX = std::round(m.FontSize * 0.50F);
    m.PadY = std::round(m.FontSize * 0.22F);
    m.MarginX = std::round(height * 0.012F);
    m.MarginY = std::round(height * 0.010F);
    m.Gap = std::round(height * 0.008F);
    m.PillHeight = m.FontSize + m.PadY * 2.0F;
    return m;
}

// Preloads RomFS game fonts and platform shared-font bytes before the renderer
// tears down the pre-window software splash screen, eliminating mid-splash
// black gaps during font/RomFS I/O. Safe to call without an ImGui context.
void PreloadBeforeWindow(const std::filesystem::path& romfsImage, uint64_t romfsOffset, uint64_t romfsSize);

// Once, before the first ImGui frame: rows and their configured values, and
// the game's fonts from its RomFS (the menu falls back to ImGui's font when
// they cannot be read).
void Init(const std::filesystem::path& romfsImage, uint64_t romfsOffset, uint64_t romfsSize);

// The frame loop's host frame number, before the input poll: it drives the
// scripted test (SM3DL_SETTINGS_MENU_SCRIPT on the desktop,
// config/settings_menu_script on the console: "frame:action,..." with the
// actions open, close, up, down, a, b).
void BeginHostFrame(uint64_t hostFrame);
// Resets per-GUI-frame overlay stacking metrics at ImGui frame start (before
// DrawMenuShortcutHint runs) so BeginHostFrame never wipes same-frame metrics.
void BeginGuiOverlayFrame() noexcept;
// One sample of the controller per host frame (the input poll). True while
// the menu is open: the game then gets neutral input.
bool Sample(SettingsMenu::Buttons buttons);
void RequestOpen();
[[nodiscard]] bool IsOpen();
[[nodiscard]] bool AcceptsNavigationInput();
[[nodiscard]] bool HoldsInput();
// The game stands still while the menu is open (the owner's request of
// 2026-12-01): the frame loop runs no game refresh and shows the last picture
// again. On unless config/menu_pause (desktop SM3DL_MENU_PAUSE) starts
// with 0. The state of the last sample: the frame loop asks before its poll.
[[nodiscard]] bool HoldsGame();

// Draws the menu (and the GPU time / update toast pills) into ImGui's
// foreground list. bottomHudLift shifts bottom-left overlays upward to clear
// bottom HUD bars; overlayTopLeft anchors corner pills at the top-left instead.
void Draw(uint32_t width, uint32_t height, float bottomHudLift = 0.0F,
          bool overlayTopLeft = false, float statusToastOffsetX = 0.0F,
          float statusToastAvoidHeight = 0.0F);

// Button hints (CtrSingleScreenButtonHints) over the presented picture
// (presentedWidth: its width in upper-screen pixels, 400 times the
// widescreen factor). Row "Button hints" (config/button_hints, on); not while
// the menu is open. strength (0 to 1) scales their opacity: they fade with
// the pieces they belong to.
void DrawButtonHints(uint32_t width, uint32_t height, float presentedWidth, std::span<const CtrButtonHint> hints,
                     float strength = 1.0F);
void DrawTouchFocusHighlight(uint32_t width,
                             uint32_t height,
                             float presentedWidth,
                             const CtrLowerScreenRect& upperBounds,
                             float strength,
                             bool insetBrackets = false);
// Corner-pill prompt showing the active Settings menu shortcut combo alongside
// the FPS counter on the bottom row. No-op when strength <= 0.01F or the
// Settings menu or Mii picker is open.
void DrawMenuShortcutHint(uint32_t width, uint32_t height, float strength, bool topLeft = false);

// The buttons behind the hints that are held now, one bit per
// CtrButtonHintKind (1 << kind). A held button's hint is drawn pressed (light
// face, dark symbol, a little smaller) and comes back over 0.2 s after the
// release (owner, 2026-12-02: the hints should show when they act). Config
// row "Button hints" covers it.
void NoteButtonHintButtons(uint32_t heldKinds);

// Overlay switches (rows "Show FPS", "Show GPU time", "Show clock speeds").
// FpsCounterPosition: 0 = off, 1 = bottom left, 2 = bottom right.
[[nodiscard]] int FpsCounterPosition();
[[nodiscard]] bool FpsCounterOn();
[[nodiscard]] bool GpuTimeOn();
[[nodiscard]] bool ClockOverlayOn();
[[nodiscard]] bool ButtonHintsOn();
// Live motion-sensor switch (row "Motion controls", config/motion_controls, on by default).
[[nodiscard]] bool MotionControlsOn();
// Live course camera zoom factor (1.0 = normal, <1.0 = wider, >1.0 = closer).
[[nodiscard]] float CameraZoomFactor();
// Live right-stick vertical camera tilt toggle (on by default; strictly neutral when stick untouched).
[[nodiscard]] bool CameraPitchOn();
// Live right-stick camera mirroring toggle (on by default; config/rstick_camera=0 turns it off).
[[nodiscard]] bool RightStickCameraOn();
[[nodiscard]] bool InvertCameraX();
[[nodiscard]] bool InvertCameraY();
// Live right-stick / first-person aim axis inversion (config/invert_aim,
// with legacy fallback to invert_aim_x/y; independent of physical gyro).
[[nodiscard]] bool InvertAimX();
[[nodiscard]] bool InvertAimY();
// Live gyroscope sensitivity multiplier (low = 0.65, normal = 1.0, high = 1.45) and axis inversion.
[[nodiscard]] float GyroSensitivityScale();
[[nodiscard]] bool InvertGyroX();
[[nodiscard]] bool InvertGyroY();
// Configures the mounted 3DS title ID and .text range before Init() so the
// shared Gateway (.txt) cheat loader can match regional files automatically.
void SetGatewayCheatContext(std::optional<uint64_t> titleId, uint32_t codeStart, uint32_t codeEnd);
// Shared Gateway / Action Replay (.txt) cheat engine (empty unless a .txt file
// is installed in cheats/).
[[nodiscard]] CtrGatewayCheats& GatewayCheats();
// 0 = centred overlay / modal only (default), 1 = compact corner PiP / minimap.
[[nodiscard]] int BottomScreenStyle();
// Floating HUD relocation/composition toggle (row "HUD overlay", config/hud_overlay, on by default).
[[nodiscard]] bool HudOverlayOn();
// Live HUD size multiplier for the active display mode (handheld and docked
// preferences are saved separately in config/hud_scale_handheld and
// config/hud_scale_docked and switched live on dock/undock).
[[nodiscard]] float HudScale();
// Live toggle to hide course and world map HUD elements (shown when paused).
[[nodiscard]] bool HideHudOn();
// Sets one of the title's own setting rows (TitleHooks::Settings) from
// outside the menu: the row shows the value, its file is written and the
// title's OnSettingChanged runs, as for a change made in the menu. Returns
// false for an unknown key, a value out of range or no change.
bool SetTitleSetting(std::string_view key, int valueIndex);
// Live strength slider for in-game PICA distance fog (0..100%, default 100%).
[[nodiscard]] bool DistanceFogOn();
[[nodiscard]] uint32_t DistanceFogPercent();
// Live HD texture pack decode downscale shift (0 = Full, 1 = Half, 2 = Quarter).
[[nodiscard]] uint8_t HdTextureScaleShift();
// Universal console Display settings (zero GPU overhead at defaults).
[[nodiscard]] int8_t DisplayBrightnessPercent() noexcept;
[[nodiscard]] uint8_t DisplayColorProfile() noexcept;
[[nodiscard]] uint8_t DisplayScreenScalePercent() noexcept;
// Live Switch official Horizon OS handheld clock profile modes (lock-free, safe from render thread).
[[nodiscard]] Sm3dlNativeGame::HandheldGpuMode HandheldGpuModeSetting() noexcept;
[[nodiscard]] Sm3dlNativeGame::HandheldRamMode HandheldRamModeSetting() noexcept;
// Quick savestate controller shortcuts (L3 + L save / L3 + R load). Off by default.
[[nodiscard]] bool SavestateShortcutsOn();
// Rolling background auto-savestate interval in seconds (0 = Off, or 5..3600).
[[nodiscard]] int AutoSaveIntervalSeconds() noexcept;
// Legacy minutes view (rounded up to >= 1 when enabled < 60s).
[[nodiscard]] int AutoSaveIntervalMinutes() noexcept;
// Configured maximum rolling rewind snapshots kept on disk (1..20, default 10).
[[nodiscard]] int AutoSaveMaxKeep() noexcept;
// Optional subtle "Auto-saved" notification pill (config/autosave_toast, OFF by default).
[[nodiscard]] bool AutoSaveToastOn() noexcept;
// Human-readable label of the currently configured Settings menu shortcut combo.
[[nodiscard]] const char* MenuShortcutLabel();
// Currently configured Settings menu shortcut combo.
[[nodiscard]] SettingsMenu::ShortcutCombo ActiveShortcutCombo();
// True while every button of the configured Settings menu shortcut combo is held.
[[nodiscard]] bool IsShortcutComboHeld(const SettingsMenu::Buttons& buttons);
// True when the configured Settings menu shortcut uses L/R/ZL/ZR + Start/Select
// rather than L3 + R3.
[[nodiscard]] bool MenuShortcutUsesLRStartSelect();
// Monotonic revision bumped whenever a live display-visible setting changes
// (HUD size, Hide HUD, HUD overlay, Distance fog, FXAA, HD textures, etc.) so
// the frame loop can refresh the paused background live behind Settings.
[[nodiscard]] uint64_t LiveDisplayRevision() noexcept;
// Injects the active control configuration runtime so Controls exposes stick
// deadzones and interactive controller button mapping.
void SetControlConfigRuntime(std::shared_ptr<NativeControlConfigRuntime> runtime);
// Injects the active save-state library so the Save states tab is shown.
void SetSavestateLibrary(std::shared_ptr<SavestateLibrary> library);
// Refreshes Save states tab slot occupancy and timestamps from disk (lazily
// deferred if the Settings menu is closed or on another category).
void RefreshSavestateSlots();
// Marks Save states slot metadata dirty with zero SD I/O so the next visit to
// the Save states tab refreshes cleanly.
void MarkSavestateSlotsDirty() noexcept;
// Coordinates the visible "Saving state..." / "Loading state..." banner frame
// between SettingsMenuRuntime and ServiceSavestateRequests().
void MarkSavestateBannerShown() noexcept;
[[nodiscard]] bool ConsumeSavestateBannerShown() noexcept;
// True while the button-mapping sub-modal is actively capturing a gamepad button.
[[nodiscard]] bool BindingCaptureActive();
// Notifies the menu after the host input poll observes binding capture state.
void NoteBindingCaptureObserved(bool active, bool completedOrCancelled);
enum class StatusToastStyle : uint8_t {
    Default = 0,
    SubtleTopRight = 1,
};

// Displays a transient corner status pill (fading out cleanly over the last 0.4s).
void NotifyStatusToast(std::string message, float durationSeconds = 2.6F,
                       StatusToastStyle style = StatusToastStyle::Default);
// Syncs the active display mode (docked vs handheld) so HUD size tracks each
// mode's saved preference live.
void SetDockedMode(bool docked);
// Configures detected RomFS languages and active boot/UI language before Init()
// so System -> Language displays only available languages (hidden on
// single-language dumps) while host UI and system fonts follow the console's
// language even when the mounted 3DS ROM lacks that game language.
void SetGameLanguageContext(std::vector<GameLanguage> available,
                            std::string activeBootCode,
                            std::string activeBootLabel,
                            std::string activeUiCode = {},
                            std::string autoUiCode = {});
// Configures optional side-by-side code patch availability, active boot state,
// display label, optional patch.json variant, and optional companion HD HUD
// dual-variant toggle state before Init() so System exposes the toggle ONLY
// when a code patch is installed and Display -> HD textures exposes HD HUD
// ONLY when the code patch is On and the companion HD HUD slot is installed.
void SetCodePatchContext(bool available, bool activeAtBoot, std::string label = {},
                         std::string variant = {},
                         bool hdHudAvailable = false,
                         bool hdHudActiveAtBoot = false);
// Records / queries the active precompiled shader pack recipe version loaded
// at boot (e.g. 7, 9, or 10; 0 when no precompiled pack is active).
void SetActiveShaderPackRecipeVersion(uint32_t recipeVersion) noexcept;
[[nodiscard]] uint32_t ActiveShaderPackRecipeVersion() noexcept;

// Switch-themed modal chrome and corner minimap bezel for dual-screen titles
// using CtrTitleProfile::OverlayStyledModalChrome.
struct BottomScreenModalChromeSpec {
    float OverlayX = 0.0F;
    float OverlayY = 0.0F;
    float OverlayWidth = 0.0F;
    float OverlayHeight = 0.0F;
    uint32_t WindowWidth = 0U;
    uint32_t WindowHeight = 0U;
    bool BootPhase = false;
    bool ClosesOnB = false;
    bool CursorActive = false;
    float CursorX = 160.0F;
    float CursorY = 120.0F;
    uint8_t ActiveTab = 0U; // 0 = Base, 1 = ZL, 2 = ZR, 3 = Start
    const char* BaseTabLabel = nullptr;
    const char* ZlTabLabel = nullptr;
    const char* ZrTabLabel = nullptr;
    const char* StartTabLabel = nullptr;
    float OpenProgress = 1.0F; // 0..1 smooth ease-in on open
    bool HasUpperCard = false;
    float UpperX = 0.0F;
    float UpperY = 0.0F;
    float UpperWidth = 0.0F;
    float UpperHeight = 0.0F;
    float DimAlphaScale = 1.0F;
    bool AutoModalMode = false;
    bool DarkRim = false; // frame in the shadow colour (the picture inside fades with the game)
    bool HideTouchCursorHint = false;
    bool HideFooterLegend = false;
    // Optional second bright cutout (e.g., an extracted upper-screen detail
    // card placed beside a DockLeft/DockRight modal) excluded from dimming.
    bool HasSideCutout = false;
    float SideCutoutX = 0.0F;
    float SideCutoutY = 0.0F;
    float SideCutoutWidth = 0.0F;
    float SideCutoutHeight = 0.0F;
    float SideCutoutCornerChamfer = 0.0F;
    // Keep the bottom fraction of the window undimmed (for upper-screen bottom
    // preview bars visible beneath a top-biased modal).
    float UnDimBottomFraction = 0.0F;
};

void DrawBottomScreenModalChrome(const BottomScreenModalChromeSpec& spec);
// The title's native overlay (starboard_title_overlay.h), drawn under the
// rest of the host interface. The lower-screen regions it asked for stay
// readable until the next call.
void DrawTitleOverlay(uint32_t width, uint32_t height, double seconds, float visualAlpha = 1.0F);
// Builds a thread-safe self-owned ImDrawData snapshot for a paired 60 FPS
// in-between picture (config/fps60_pair): renders the active TitleNativeOverlay
// into a standalone background draw list at (seconds, visualAlpha) while
// temporarily publishing visualAlpha via TitleOverlayVisualAlphaValue() and
// restoring it on exit without modifying step-frame TitleOverlayScreenRegions,
// then clones all non-background foreground draw lists from ImGui's current
// step ImDrawData so FPS/clock/hints/toasts/curtain stay steady across both
// pictures. Returns nullptr when no native overlay is enabled or ImGui is
// unavailable.
[[nodiscard]] std::shared_ptr<ImDrawData> BuildPairedTitleOverlayDrawData(
    uint32_t width, uint32_t height, double seconds, float visualAlpha);
void ClearTitleOverlayScreenRegions();
[[nodiscard]] std::span<const StarboardCtr::TitleOverlayScreenRegion> TitleOverlayScreenRegions();
// Shared bottom-right cutscene skip Switch pill (starboard_cutscene_skip.h).
// No-op when state is invisible or Settings / Mii picker is open.
void DrawCutsceneSkipOverlay(uint32_t width, uint32_t height,
                             const StarboardCtr::CutsceneSkipFrameState& state,
                             double seconds);
[[nodiscard]] StarboardCtr::CutsceneSkipPillLayout LastCutsceneSkipPillLayout() noexcept;
void DrawCornerMinimapBezel(float x, float y, float w, float h, float openAlpha = 1.0F);
void DrawQuickTapPromptPill(const char* keyLabel, const char* actionLabel,
                            uint32_t windowWidth, uint32_t windowHeight,
                            float openAlpha = 1.0F);
void DrawSubtitleStripBackdrop(ImDrawList* list, float winW, float winH, float alpha,
                               float stripHeightFraction = 0.16F);
[[nodiscard]] bool ButtonHintsAnimating();
// True while a transient corner notification (such as a launch update toast)
// is visible so the frame loop keeps ImGui active while it animates.
[[nodiscard]] bool HasActiveNotification();
// gpu_ms_step of the last perf window (deko3d/OpenGL timer), for the GPU line.
void SetGpuMsStep(double milliseconds);
[[nodiscard]] double GpuMsStep();

// "name=value" for each change since the last call (the frame loop writes
// them to logs/perf.txt as "menu host_frames=N name=value").
[[nodiscard]] std::vector<std::string> TakeLogLines();

// Optional Switch self-NRO path (argv[0]) for the opt-in in-console updater.
void SetSelfNroPath(const char* argv0);
// True after an in-console update finished and the player confirmed restart.
[[nodiscard]] bool RestartRequested();
// True once when the player chooses "Switch Mii Editor" in the settings menu.
[[nodiscard]] bool ConsumeMiiEditorRequest();
// Rebuilds the "Active Mii" row choices after returning from Switch Mii Editor.
void RefreshMiiRows();

// Switch-styled in-game Mii Picker modal (invoked when a title opens the 3DS
// APT MiiSelector LibraryApplet). While open, HoldsGame() and HoldsInput()
// return true and Draw() renders the centered picker modal.
struct MiiPickerResult {
    bool Cancelled = false;
    std::array<uint8_t, 96> Cfsd{};
};
void OpenMiiPicker(const CtrMiiSelectorRequest& request);
void CloseMiiPicker();
[[nodiscard]] bool MiiPickerOpen();
[[nodiscard]] std::optional<MiiPickerResult> ConsumeMiiPickerResult();

// True while quick-save / quick-load modifier (L3 pressed before L/R) is armed
// or physical L/R haven't been released after firing a shortcut, so only the
// physical L/R shortcut buttons are suppressed (never ZL/ZR crouch).
[[nodiscard]] bool SuppressesSavestateShortcutButtons();

// Accessors used by starboard_title_overlay.cpp and starboard_single_screen_chrome.cpp
// without coupling overlay asset decoding or modal chrome to the settings menu monolith.
[[nodiscard]] bool GetTitleGameRomFsLocation(std::filesystem::path& image,
                                             uint64_t& offset, uint64_t& size);
[[nodiscard]] std::string ActiveBootLanguageCode();
[[nodiscard]] std::string ActiveUiLanguageCode();
[[nodiscard]] float TitleOverlayVisualAlphaValue() noexcept;
[[nodiscard]] ImFont* ResolveMenuBodyFont(float size);
void DrawMenuBodyText(ImDrawList* list, float size, float x, float y,
                      uint32_t colour, const char* text);
void DrawMenuBodyTextCentered(ImDrawList* list, float size, float cx, float cy,
                              uint32_t colour, const char* text);

// Joins any active background updater worker thread cleanly before exit.
void Shutdown();

} // namespace Sm3dlNativeGame::SettingsMenuRuntime
