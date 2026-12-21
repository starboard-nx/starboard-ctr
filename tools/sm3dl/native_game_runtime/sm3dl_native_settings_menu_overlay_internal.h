#pragma once

#include "sm3dl_native_settings_menu.h"

#include <imgui.h>

#include <cstdint>

namespace Sm3dlNativeGame::SettingsMenuRuntime::Detail {

struct OverlayFonts {
    ImFont* Title = nullptr;
    ImFont* Text = nullptr;
    ImFont* Body = nullptr;
    ImFont* BodySmall = nullptr;
};

struct OverlayRuntimeSnapshot {
    bool Initialised = false;
    bool ButtonHints = true;
    bool MenuOpen = false;
    bool MiiPickerOpen = false;
    int FpsCounterPosition = 0;
    bool GpuTime = false;
    SettingsMenu::ShortcutCombo ActiveShortcutCombo = SettingsMenu::ShortcutCombo::L3R3;
    OverlayFonts Fonts{};
};

OverlayRuntimeSnapshot SnapshotForOverlay() noexcept;
float& ShortcutHintBottomLeftStackRef() noexcept;

ImFont* ResolveBodyFont(const OverlayFonts& fonts, float size) noexcept;
void DrawOverlayBodyText(ImDrawList* list, const OverlayFonts& fonts, float size,
                         ImVec2 position, ImU32 colour, const char* text);
void DrawOverlayButtonBadge(ImDrawList* list, const OverlayFonts& fonts, ImVec2 centre,
                            float iconSize, const char* label, ImU32 bg, ImU32 ink);
void DrawOverlayWideCapBadge(ImDrawList* list, const OverlayFonts& fonts, ImVec2 centre,
                             float iconSize, const char* label, ImU32 bg, ImU32 ink);
ImU32 ScaleOverlayAlpha(ImU32 col, float factor) noexcept;

} // namespace Sm3dlNativeGame::SettingsMenuRuntime::Detail
