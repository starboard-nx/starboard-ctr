#pragma once

// Settings menu inside the game (the owner's request of 2026-11-29; plan in
// docs/MARATHON_PLAN.md, section 5a). Hold both stick buttons (L3 + R3) for
// half a second to open or close it. When categories are present, focus starts
// in the left category rail (Up/Down switches categories, A/Right enters the
// settings list, B closes); inside the settings list, Up/Down selects a row,
// Left/Right or A adjusts values, and B returns to the category rail. While it
// is open the game gets neutral input (the game keeps running).
//
// Each row is one file in sdmc:/switch/sm3dl/config/. A change that applies
// at once turns the switch through the comparison cycle's menu mask
// (fast/backends/pica_ab_cycle.h: every site already computes "configured
// != Toggled(bit)") or through a runtime value the caller keeps; every
// change also writes or deletes the file, so the choice holds at the next
// start. Rows marked "next start" only write the file.
//
// This header has no file, input or graphics calls: the window code feeds
// it the buttons and carries out the changes it returns
// (sm3dl_native_settings_menu_runtime.cpp), so it has a unit test
// (sm3dl_native_settings_menu_tests.cpp).

#include "starboard_title_hooks.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace Sm3dlNativeGame::SettingsMenu {

enum class Applies : uint8_t { Now, NextStart };

enum class RowSource : uint8_t { BuiltIn, TitleSetting, TitleCheat };

// Configurable button combination held for Menu::kHoldSeconds (0.5 s) to open
// and close the in-game settings menu. Persisted in config/menu_combo.
enum class ShortcutCombo : uint8_t {
    L3R3 = 0,      // L3 + R3 (default)
    LRPlus = 1,    // L + R + Plus
    LRMinus = 2,   // L + R + Minus
    ZlZrMinus = 3, // ZL + ZR + Minus
};

[[nodiscard]] inline ShortcutCombo ParseShortcutCombo(std::string_view text) noexcept {
    while (!text.empty() &&
           (text.front() == ' ' || text.front() == '\t' || text.front() == '\r' || text.front() == '\n')) {
        text.remove_prefix(1U);
    }
    while (!text.empty() &&
           (text.back() == ' ' || text.back() == '\t' || text.back() == '\r' || text.back() == '\n')) {
        text.remove_suffix(1U);
    }
    if (text.empty()) return ShortcutCombo::L3R3;
    std::string lower;
    lower.reserve(text.size());
    for (const char ch : text) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (lower == "l_r_plus" || lower == "lrplus" || lower == "l+r+plus" || lower == "1") {
        return ShortcutCombo::LRPlus;
    }
    if (lower == "l_r_minus" || lower == "lrminus" || lower == "l+r+minus" || lower == "2") {
        return ShortcutCombo::LRMinus;
    }
    if (lower == "zl_zr_minus" || lower == "zlzrminus" || lower == "zl+zr+minus" || lower == "3") {
        return ShortcutCombo::ZlZrMinus;
    }
    return ShortcutCombo::L3R3;
}

[[nodiscard]] inline const char* ShortcutComboLabel(ShortcutCombo combo) noexcept {
    switch (combo) {
    case ShortcutCombo::L3R3:      return "L3 + R3";
    case ShortcutCombo::LRPlus:    return "L + R + Plus";
    case ShortcutCombo::LRMinus:   return "L + R + Minus";
    case ShortcutCombo::ZlZrMinus: return "ZL + ZR + Minus";
    }
    return "L3 + R3";
}

[[nodiscard]] inline std::optional<std::string> ShortcutComboFileText(ShortcutCombo combo) {
    switch (combo) {
    case ShortcutCombo::L3R3:      return std::nullopt;
    case ShortcutCombo::LRPlus:    return std::string("l_r_plus");
    case ShortcutCombo::LRMinus:   return std::string("l_r_minus");
    case ShortcutCombo::ZlZrMinus: return std::string("zl_zr_minus");
    }
    return std::nullopt;
}

// True when the configured shortcut combo uses shoulder/trigger + Start/Select
// (L+R+Plus, L+R+Minus, or ZL+ZR+Minus) rather than L3+R3.
[[nodiscard]] constexpr bool ShortcutComboUsesLRStartSelect(ShortcutCombo combo) noexcept {
    return combo == ShortcutCombo::LRPlus ||
           combo == ShortcutCombo::LRMinus ||
           combo == ShortcutCombo::ZlZrMinus;
}

// Parses unified HD texture pack setting (0 = Off, 1 = Half, 2 = Full) while
// preserving 100% backwards compatibility with legacy config/hd_textures
// ("0"/"1") and config/hd_texture_scale ("full"/"half"/"quarter"/"1"/"2").
[[nodiscard]] inline int ParseHdTexturePackMode(std::optional<std::string_view> hdTexturesText,
                                                std::optional<std::string_view> hdTextureScaleText) noexcept {
    auto trimLower = [](std::string_view sv) {
        while (!sv.empty() &&
               (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
            sv.remove_prefix(1U);
        }
        while (!sv.empty() &&
               (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
            sv.remove_suffix(1U);
        }
        std::string out;
        out.reserve(sv.size());
        for (const char ch : sv) {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
        return out;
    };
    if (hdTexturesText.has_value()) {
        const std::string hd = trimLower(*hdTexturesText);
        if (!hd.empty()) {
            if (hd[0] == '0' || hd == "off" || hd == "false") {
                return 0; // Off
            }
            if (hd == "half" || hd == "quarter") {
                return 1; // Half
            }
        }
    }
    if (hdTextureScaleText.has_value()) {
        const std::string sc = trimLower(*hdTextureScaleText);
        if (sc == "half" || sc == "1" || sc == "quarter" || sc == "2") {
            return 1; // Half
        }
    }
    return 2; // Full (default)
}

// Rolling background auto-savestate interval settings (seconds; 0 = Off,
// safe floor 5s, max 3600s = 60m). Persisted in config/autosave_interval_sec
// (desktop: SM3DL_AUTOSAVE_INTERVAL_SEC), with full backwards-compatible
// fallback to legacy config/autosave_interval_min (min * 60).
inline constexpr int kMinAutoSaveIntervalSec = 5;
inline constexpr int kMaxAutoSaveIntervalSec = 3600;
inline constexpr int kAutoSaveCustomSecondStep = 5;
inline constexpr int kAutoSaveCustomMaxMinutes = 60;
inline constexpr std::array<int, 9> kAutoSaveIntervalPresetsSec{
    0, 10, 15, 30, 60, 120, 180, 300, 600};

// Legacy minute preset array kept for backwards-compatible helper callers.
inline constexpr std::array<int, 5> kAutoSaveIntervalMinutes{0, 1, 3, 5, 10};

[[nodiscard]] constexpr int ClampAutoSaveIntervalSeconds(int seconds) noexcept {
    if (seconds <= 0) return 0;
    if (seconds < kMinAutoSaveIntervalSec) return kMinAutoSaveIntervalSec;
    if (seconds > kMaxAutoSaveIntervalSec) return kMaxAutoSaveIntervalSec;
    return seconds;
}

[[nodiscard]] constexpr int AutoSaveIntervalMinutesForIndex(int index) noexcept {
    if (index <= 0) return 0;
    if (index >= static_cast<int>(kAutoSaveIntervalMinutes.size())) {
        return kAutoSaveIntervalMinutes.back();
    }
    return kAutoSaveIntervalMinutes[static_cast<size_t>(index)];
}

[[nodiscard]] inline int ParseAutoSaveIntervalIndex(
    std::optional<std::string_view> text) noexcept {
    if (!text.has_value()) return 0;
    std::string_view sv = *text;
    while (!sv.empty() &&
           (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1U);
    }
    while (!sv.empty() &&
           (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1U);
    }
    if (sv.empty()) return 0;
    std::string lower;
    lower.reserve(sv.size());
    for (const char ch : sv) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (lower == "0" || lower == "off" || lower == "false" || lower == "none") {
        return 0;
    }
    char* endPtr = nullptr;
    const long mins = std::strtol(lower.c_str(), &endPtr, 10);
    if (endPtr == lower.c_str() || mins <= 0L) {
        return 0;
    }
    if (mins <= 1L) return 1;
    if (mins <= 3L) return 2;
    if (mins <= 5L) return 3;
    return 4;
}

[[nodiscard]] inline int ParseAutoSaveIntervalSeconds(
    std::optional<std::string_view> secText,
    std::optional<std::string_view> legacyMinText = std::nullopt) noexcept {
    const auto trimLower = [](std::string_view sv) {
        while (!sv.empty() &&
               (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
            sv.remove_prefix(1U);
        }
        while (!sv.empty() &&
               (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
            sv.remove_suffix(1U);
        }
        std::string out;
        out.reserve(sv.size());
        for (const char ch : sv) {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
        return out;
    };
    if (secText.has_value()) {
        const std::string s = trimLower(*secText);
        if (s.empty() || s == "0" || s == "off" || s == "false" || s == "none") {
            return 0;
        }
        char* endPtr = nullptr;
        const long val = std::strtol(s.c_str(), &endPtr, 10);
        if (endPtr == s.c_str() || val <= 0L) {
            return 0;
        }
        const long scaled = (*endPtr == 'm') ? (val * 60L) : val;
        if (scaled > static_cast<long>(kMaxAutoSaveIntervalSec)) {
            return kMaxAutoSaveIntervalSec;
        }
        return ClampAutoSaveIntervalSeconds(static_cast<int>(scaled));
    }
    if (legacyMinText.has_value()) {
        const std::string m = trimLower(*legacyMinText);
        if (m.empty() || m == "0" || m == "off" || m == "false" || m == "none") {
            return 0;
        }
        char* endPtr = nullptr;
        const long mins = std::strtol(m.c_str(), &endPtr, 10);
        if (endPtr == m.c_str() || mins <= 0L) {
            return 0;
        }
        if (mins >= 60L) {
            return kMaxAutoSaveIntervalSec;
        }
        return ClampAutoSaveIntervalSeconds(static_cast<int>(mins * 60L));
    }
    return 0;
}

[[nodiscard]] inline std::string FormatAutoSaveIntervalShort(int seconds) {
    const int clamped = ClampAutoSaveIntervalSeconds(seconds);
    if (clamped <= 0) return "Off";
    if (clamped < 60) return std::to_string(clamped) + "s";
    const int mins = clamped / 60;
    const int remSec = clamped % 60;
    if (remSec == 0) return std::to_string(mins) + "m";
    return std::to_string(mins) + "m " + std::to_string(remSec) + "s";
}

[[nodiscard]] constexpr int AutoSaveIntervalPresetIndex(int seconds) noexcept {
    const int clamped = ClampAutoSaveIntervalSeconds(seconds);
    for (size_t i = 0U; i < kAutoSaveIntervalPresetsSec.size(); ++i) {
        if (kAutoSaveIntervalPresetsSec[i] == clamped) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

[[nodiscard]] constexpr int StepAutoSaveIntervalPreset(int currentSeconds, int direction) noexcept {
    const int clamped = ClampAutoSaveIntervalSeconds(currentSeconds);
    if (direction == 0) return clamped;
    const int n = static_cast<int>(kAutoSaveIntervalPresetsSec.size());
    const int exact = AutoSaveIntervalPresetIndex(clamped);
    if (exact >= 0) {
        return kAutoSaveIntervalPresetsSec[static_cast<size_t>((exact + direction + n) % n)];
    }
    if (direction > 0) {
        for (int preset : kAutoSaveIntervalPresetsSec) {
            if (preset > clamped) return preset;
        }
        return kAutoSaveIntervalPresetsSec.front();
    }
    for (int i = n - 1; i >= 0; --i) {
        if (kAutoSaveIntervalPresetsSec[static_cast<size_t>(i)] < clamped) {
            return kAutoSaveIntervalPresetsSec[static_cast<size_t>(i)];
        }
    }
    return kAutoSaveIntervalPresetsSec.back();
}

// Optional "Auto-saved" toast notice (default OFF). Persisted in
// config/autosave_toast (desktop: SM3DL_AUTOSAVE_TOAST); only explicit "1"/on
// enables the subtle neutral top-right notice.
[[nodiscard]] inline bool ParseAutoSaveToastEnabled(
    std::optional<std::string_view> valueText) noexcept {
    if (!valueText.has_value() || valueText->empty()) {
        return false;
    }
    std::string_view s = *valueText;
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1U);
    }
    return !s.empty() && s.front() != '0' && s.front() != 'f' && s.front() != 'F';
}

// Chronological Rewind timeline helpers: index 0 = oldest, count - 1 = newest.
// Opening Rewind starts on the newest snapshot (rightmost) so Left (-1)
// rewinds back in time and Right (+1) steps forward in time.
[[nodiscard]] constexpr int DefaultRewindSelectedIndex(size_t snapshotCount) noexcept {
    return snapshotCount == 0U ? 0 : static_cast<int>(snapshotCount - 1U);
}

[[nodiscard]] constexpr bool IsLatestRewindSnapshotIndex(int index, size_t snapshotCount) noexcept {
    return snapshotCount > 0U && index == static_cast<int>(snapshotCount - 1U);
}

[[nodiscard]] constexpr int StepRewindSelectedIndex(int currentIndex, int direction,
                                                    size_t snapshotCount) noexcept {
    if (snapshotCount == 0U) {
        return 0;
    }
    const int maxIdx = static_cast<int>(snapshotCount - 1U);
    const int clamped = currentIndex < 0 ? 0 : (currentIndex > maxIdx ? maxIdx : currentIndex);
    const int next = clamped + direction;
    return next < 0 ? 0 : (next > maxIdx ? maxIdx : next);
}

// Configurable max rolling rewind snapshots kept on disk (1..20, default 10).
// Persisted in config/autosave_max_keep (desktop: SM3DL_AUTOSAVE_MAX_KEEP).
inline constexpr int kMinAutoSaveMaxKeep = 1;
inline constexpr int kMaxAutoSaveMaxKeep = 20;
inline constexpr int kDefaultAutoSaveMaxKeep = 10;
inline constexpr std::array<int, 5> kAutoSaveMaxKeepChoices{3, 5, 10, 15, 20};

[[nodiscard]] constexpr int ClampAutoSaveMaxKeep(int count) noexcept {
    if (count < kMinAutoSaveMaxKeep) return kMinAutoSaveMaxKeep;
    if (count > kMaxAutoSaveMaxKeep) return kMaxAutoSaveMaxKeep;
    return count;
}

[[nodiscard]] inline int ParseAutoSaveMaxKeep(
    std::optional<std::string_view> text) noexcept {
    if (!text.has_value()) return kDefaultAutoSaveMaxKeep;
    std::string_view sv = *text;
    while (!sv.empty() &&
           (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1U);
    }
    while (!sv.empty() &&
           (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1U);
    }
    if (sv.empty()) return kDefaultAutoSaveMaxKeep;
    std::string buf(sv);
    char* endPtr = nullptr;
    const long val = std::strtol(buf.c_str(), &endPtr, 10);
    if (endPtr == buf.c_str() || val <= 0L) {
        return kDefaultAutoSaveMaxKeep;
    }
    if (val > static_cast<long>(kMaxAutoSaveMaxKeep)) {
        return kMaxAutoSaveMaxKeep;
    }
    return ClampAutoSaveMaxKeep(static_cast<int>(val));
}

[[nodiscard]] constexpr int AutoSaveMaxKeepForChoiceIndex(int index) noexcept {
    if (index <= 0) return kAutoSaveMaxKeepChoices.front();
    if (index >= static_cast<int>(kAutoSaveMaxKeepChoices.size())) {
        return kAutoSaveMaxKeepChoices.back();
    }
    return kAutoSaveMaxKeepChoices[static_cast<size_t>(index)];
}

[[nodiscard]] constexpr int AutoSaveMaxKeepChoiceIndex(int keep) noexcept {
    const int clamped = ClampAutoSaveMaxKeep(keep);
    int bestIdx = 2; // 10 (default)
    int bestDiff = 1000;
    for (size_t i = 0U; i < kAutoSaveMaxKeepChoices.size(); ++i) {
        const int diff = std::abs(kAutoSaveMaxKeepChoices[i] - clamped);
        if (diff < bestDiff) {
            bestDiff = diff;
            bestIdx = static_cast<int>(i);
        }
    }
    return bestIdx;
}

// Formats a manual savestate slot badge ("Saved  14:32" or "Saved  Dec 22").
// Pass through TranslateUiDynamic(..., langCode) when rendering so "Saved" and
// non-English month/day dates adapt cleanly to the active UI language.
[[nodiscard]] inline std::string FormatSavestateSlotTimestamp(
    int hour, int minute, int month, int day, bool sameDay) {
    char buf[32]{};
    if (sameDay) {
        std::snprintf(buf, sizeof(buf), "Saved  %02d:%02d",
                      std::clamp(hour, 0, 23), std::clamp(minute, 0, 59));
    } else {
        static constexpr const char* kMonths[12]{
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
        const char* mon = (month >= 0 && month < 12) ? kMonths[month] : "???";
        std::snprintf(buf, sizeof(buf), "Saved  %s %02d", mon, std::clamp(day, 1, 31));
    }
    return std::string(buf);
}

// Formats a Rewind snapshot card timestamp ("15s ago - 03:35:20", etc.).
[[nodiscard]] inline std::string FormatRewindSnapshotTimestamp(
    int64_t ageSec, int hour, int minute, int second, int month, int day,
    bool sameDay) {
    char clockBuf[16]{};
    std::snprintf(clockBuf, sizeof(clockBuf), "%02d:%02d:%02d",
                  std::clamp(hour, 0, 23), std::clamp(minute, 0, 59),
                  std::clamp(second, 0, 59));
    char buf[64]{};
    if (ageSec >= 0 && ageSec < 5) {
        std::snprintf(buf, sizeof(buf), "Just now - %s", clockBuf);
    } else if (ageSec >= 5 && ageSec < 60) {
        std::snprintf(buf, sizeof(buf), "%ds ago - %s", static_cast<int>(ageSec), clockBuf);
    } else if (ageSec >= 60 && ageSec < 3600) {
        std::snprintf(buf, sizeof(buf), "%dm ago - %s", static_cast<int>(ageSec / 60), clockBuf);
    } else if (ageSec >= 3600 && ageSec < 86400 && sameDay) {
        std::snprintf(buf, sizeof(buf), "%dh ago - %s", static_cast<int>(ageSec / 3600), clockBuf);
    } else {
        static constexpr const char* kMonths[12]{
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
        const char* mon = (month >= 0 && month < 12) ? kMonths[month] : "???";
        std::snprintf(buf, sizeof(buf), "Saved - %s %02d %02d:%02d",
                      mon, std::clamp(day, 1, 31),
                      std::clamp(hour, 0, 23), std::clamp(minute, 0, 59));
    }
    return std::string(buf);
}

struct Value {
    std::string Name;                    // shown
    std::optional<std::string> FileText; // nullopt: the file is deleted
    // Comparison-cycle bits that are set when the switch has this value
    // (the effective state of the cycle's bits for the row). For a row whose
    // value is a runtime value of the caller, 0.
    uint32_t CycleState = 0;
    // Optional packed RGBA8888 colour swatch rendered in the stepper pill (0 = none).
    uint32_t SwatchRgba32 = 0U;
};

struct Row {
    std::string Key;   // short name for the log ("shader_fast")
    std::string Label; // shown
    std::string File;  // under config/
    Applies When = Applies::Now;
    std::vector<Value> Values;
    int Configured = 0; // value index at start (what the file said)
    int Current = 0;    // value index now
    // Not listed (a setting with no downside at its default; its file still
    // works): the menu skips it.
    bool Hidden = false;
    // Optional category tab name ("Display", "Appearance", "Controls", "Audio", "System").
    // Empty keeps flat uncategorised menu behaviour.
    std::string Category;
    // Optional drill-down sub-page ID inside `Category` (empty = top-level row).
    std::string SubPage;
    // Non-empty on parent drill-down rows (`Graphics >`, `HUD >`, etc.): pressing
    // A enters the child sub-page with this ID inside the same category.
    std::string OpensSubPage;
    // Optional one-line description displayed above the footer when selected.
    std::string Description;
    // Origin of the row (routes TitleHooks::Settings / Cheats callbacks strictly
    // to rows owned by each provider).
    RowSource Source = RowSource::BuiltIn;
    // Default value index restored by (Y) Reset / (X) Reset all.
    int DefaultValue = 0;
    // False for action-only rows (Update, Mii Editor, Button mapping, Save State slots).
    bool Resettable = true;
    // True for continuous/stepped horizontal sliders (volume, stick deadzones):
    // Left/Right clamp at bounds, A does not jump/wrap, and large ranges (> 15
    // steps) use faster hold-repeat for smooth scrubbing.
    bool IsSlider = false;
    // True when a dependent control is temporarily inactive (e.g. HUD size /
    // HUD relocation while Show HUD is Off): rendered dimmed and non-editable.
    bool Disabled = false;

    [[nodiscard]] bool IsSubPageLink() const noexcept { return !OpensSubPage.empty(); }
    [[nodiscard]] bool CanReset() const noexcept {
        return Resettable && !Disabled && !IsSubPageLink() && Values.size() > 1U;
    }
    [[nodiscard]] bool CanResetInGroup() const noexcept {
        return Resettable && !IsSubPageLink() && Values.size() > 1U;
    }
};

struct Buttons {
    bool L3 = false;
    bool R3 = false;
    bool Up = false;
    bool Down = false;
    bool Left = false;
    bool Right = false;
    bool A = false;
    bool B = false;
    bool Key = false;   // desktop key that opens and closes at once
    bool L = false;     // left shoulder (L)
    bool R = false;     // right shoulder (R)
    bool X = false;     // X face button (Overwrite / Reset all)
    bool Y = false;     // Y face button (Delete / Reset row)
    bool ZL = false;    // left trigger (ZL)
    bool ZR = false;    // right trigger (ZR)
    bool Plus = false;  // Plus / Start
    bool Minus = false; // Minus / Back
};

enum class ConfirmKind : uint8_t {
    None = 0,
    ResetRow,
    ResetSubPage,
    ResetTab,
    ResetAll,
    OverwriteSavestate,
    DeleteSavestate,
    CopyQuickToSlot,
    CopyAutoToSlot,
    DeleteAutoSavestate,
};

// Reusable centered modal confirmation state machine (shared across Reset row,
// Reset all settings, Overwrite save slot, and Delete save slot). Focus always
// starts on Cancel (0) so accidental presses never lose data or settings.
struct ConfirmModalState {
    enum class Action : uint8_t { Pending, Cancelled, Confirmed };

    ConfirmKind Kind = ConfirmKind::None;
    size_t TargetRowIndex = 0U;
    int TargetSlotIndex = -1;
    std::string TargetSubPage;
    std::string Title;
    std::string Body;
    std::string ConfirmLabel = "Confirm";
    bool Destructive = false;
    int FocusedButton = 0; // 0 = Cancel, 1 = Confirm
    bool WaitRelease = false;
    bool PrevLeft = false;
    bool PrevRight = false;
    bool PrevA = false;
    bool PrevB = false;

    [[nodiscard]] bool Open() const noexcept { return Kind != ConfirmKind::None; }

    void Show(ConfirmKind kind, std::string title, std::string body, std::string confirmLabel, bool destructive,
              size_t rowIndex = 0U, int slotIndex = -1, std::string subPage = {}) {
        Kind = kind;
        TargetRowIndex = rowIndex;
        TargetSlotIndex = slotIndex;
        TargetSubPage = std::move(subPage);
        Title = std::move(title);
        Body = std::move(body);
        ConfirmLabel = std::move(confirmLabel);
        Destructive = destructive;
        FocusedButton = 0;
        WaitRelease = true;
        PrevLeft = PrevRight = PrevA = PrevB = true;
    }

    void Close() noexcept {
        Kind = ConfirmKind::None;
        TargetRowIndex = 0U;
        TargetSlotIndex = -1;
        TargetSubPage.clear();
        FocusedButton = 0;
        WaitRelease = false;
    }

    Action Update(const Buttons& buttons) noexcept {
        if (!Open()) return Action::Pending;
        if (WaitRelease) {
            if (!buttons.A && !buttons.B && !buttons.X && !buttons.Y && !buttons.Left && !buttons.Right) {
                WaitRelease = false;
            }
            PrevLeft = buttons.Left;
            PrevRight = buttons.Right;
            PrevA = buttons.A;
            PrevB = buttons.B;
            return Action::Pending;
        }
        const bool leftEdge = buttons.Left && !PrevLeft;
        const bool rightEdge = buttons.Right && !PrevRight;
        const bool aEdge = buttons.A && !PrevA;
        const bool bEdge = buttons.B && !PrevB;
        PrevLeft = buttons.Left;
        PrevRight = buttons.Right;
        PrevA = buttons.A;
        PrevB = buttons.B;
        if (leftEdge) {
            FocusedButton = 0;
        } else if (rightEdge) {
            FocusedButton = 1;
        } else if (bEdge || buttons.Key) {
            return Action::Cancelled;
        } else if (aEdge) {
            return FocusedButton == 1 ? Action::Confirmed : Action::Cancelled;
        }
        return Action::Pending;
    }
};

// Compact Nintendo Switch-native Custom Auto-Save Interval modal state machine.
// Left/Right switches between Minutes (0..60) and Seconds (0..55 in 5s steps);
// Up/Down increments/decrements with hold-repeat (enforcing Off or >= 5s and
// <= 60m); A confirms and B cancels.
struct AutoSaveCustomModalState {
    enum class Action : uint8_t { Pending, Cancelled, Confirmed };

    static constexpr double kRepeatDelay = 0.35;
    static constexpr double kRepeatPeriod = 0.085;

    bool IsOpen = false;
    int Minutes = 0;       // 0..60
    int Seconds = 15;      // 0..55 in 5s steps (0 when Minutes == 60)
    int FocusedColumn = 0; // 0 = Minutes, 1 = Seconds
    bool WaitRelease = false;
    bool PrevLeft = false;
    bool PrevRight = false;
    bool PrevA = false;
    bool PrevB = false;
    int MoveDir = 0;
    double MoveSeconds = 0.0;
    int MoveRepeats = 0;

    [[nodiscard]] bool Open() const noexcept { return IsOpen; }

    void OpenWithSeconds(int currentSeconds) noexcept {
        const int clamped = ClampAutoSaveIntervalSeconds(currentSeconds);
        Minutes = clamped / 60;
        const int rem = clamped % 60;
        // Snap sub-minute remainder to nearest 5s step while preserving >= 5s when enabled.
        int snapped = ((rem + kAutoSaveCustomSecondStep / 2) / kAutoSaveCustomSecondStep) *
                      kAutoSaveCustomSecondStep;
        if (snapped >= 60) {
            snapped = 0;
            if (Minutes < kAutoSaveCustomMaxMinutes) {
                ++Minutes;
            }
        }
        if (Minutes >= kAutoSaveCustomMaxMinutes) {
            Minutes = kAutoSaveCustomMaxMinutes;
            snapped = 0;
        }
        if (clamped > 0 && Minutes == 0 && snapped < kMinAutoSaveIntervalSec) {
            snapped = kMinAutoSaveIntervalSec;
        }
        Seconds = snapped;
        FocusedColumn = (Minutes == 0 && Seconds > 0) ? 1 : 0;
        IsOpen = true;
        WaitRelease = true;
        PrevLeft = PrevRight = PrevA = PrevB = true;
        MoveDir = 0;
        MoveSeconds = 0.0;
        MoveRepeats = 0;
    }

    void Close() noexcept {
        IsOpen = false;
        WaitRelease = false;
        MoveDir = 0;
        MoveSeconds = 0.0;
        MoveRepeats = 0;
    }

    [[nodiscard]] int TotalSeconds() const noexcept {
        return ClampAutoSaveIntervalSeconds(Minutes * 60 + Seconds);
    }

    void StepFocused(int delta) noexcept {
        if (delta == 0) return;
        if (FocusedColumn == 0) {
            Minutes = (Minutes + delta + (kAutoSaveCustomMaxMinutes + 1)) %
                      (kAutoSaveCustomMaxMinutes + 1);
            if (Minutes >= kAutoSaveCustomMaxMinutes) {
                Minutes = kAutoSaveCustomMaxMinutes;
                Seconds = 0;
            }
        } else {
            if (Minutes >= kAutoSaveCustomMaxMinutes) {
                Seconds = 0;
                return;
            }
            constexpr int kSteps = 60 / kAutoSaveCustomSecondStep; // 12 (0..55)
            const int curStep = (Seconds / kAutoSaveCustomSecondStep) % kSteps;
            const int nextStep = (curStep + delta + kSteps) % kSteps;
            Seconds = nextStep * kAutoSaveCustomSecondStep;
        }
    }

    Action Update(const Buttons& buttons, double dtSeconds,
                  bool* outMoved = nullptr) noexcept {
        if (outMoved != nullptr) *outMoved = false;
        if (!IsOpen) return Action::Pending;
        if (WaitRelease) {
            if (!buttons.A && !buttons.B && !buttons.Left && !buttons.Right &&
                !buttons.Up && !buttons.Down) {
                WaitRelease = false;
            }
            PrevLeft = buttons.Left;
            PrevRight = buttons.Right;
            PrevA = buttons.A;
            PrevB = buttons.B;
            return Action::Pending;
        }
        const bool leftEdge = buttons.Left && !PrevLeft;
        const bool rightEdge = buttons.Right && !PrevRight;
        const bool aEdge = buttons.A && !PrevA;
        const bool bEdge = buttons.B && !PrevB;
        PrevLeft = buttons.Left;
        PrevRight = buttons.Right;
        PrevA = buttons.A;
        PrevB = buttons.B;

        if (bEdge || buttons.Key) {
            return Action::Cancelled;
        }
        if (aEdge) {
            return Action::Confirmed;
        }
        if (leftEdge && !rightEdge) {
            if (FocusedColumn != 0) {
                FocusedColumn = 0;
                if (outMoved != nullptr) *outMoved = true;
            }
            MoveDir = 0;
            MoveSeconds = 0.0;
            MoveRepeats = 0;
            return Action::Pending;
        }
        if (rightEdge && !leftEdge) {
            if (FocusedColumn != 1) {
                FocusedColumn = 1;
                if (outMoved != nullptr) *outMoved = true;
            }
            MoveDir = 0;
            MoveSeconds = 0.0;
            MoveRepeats = 0;
            return Action::Pending;
        }
        // Up increases value (+1m / +5s), Down decreases value (-1m / -5s).
        const int dir = buttons.Up == buttons.Down ? 0 : (buttons.Up ? 1 : -1);
        bool step = false;
        if (dir == 0 || dir != MoveDir) {
            MoveSeconds = 0.0;
            MoveRepeats = 0;
            step = (dir != 0);
        } else {
            MoveSeconds += dtSeconds;
            const double due = kRepeatDelay + kRepeatPeriod * MoveRepeats;
            if (MoveSeconds >= due - 1.0e-6) {
                ++MoveRepeats;
                step = true;
            }
        }
        MoveDir = dir;
        if (step) {
            StepFocused(dir);
            if (outMoved != nullptr) *outMoved = true;
        }
        return Action::Pending;
    }
};

enum class FocusPane : uint8_t { Categories, Settings };

[[nodiscard]] constexpr bool IsShortcutComboHeldFor(const Buttons& buttons,
                                                    ShortcutCombo combo) noexcept {
    switch (combo) {
    case ShortcutCombo::L3R3:      return buttons.L3 && buttons.R3;
    case ShortcutCombo::LRPlus:    return buttons.L && buttons.R && buttons.Plus;
    case ShortcutCombo::LRMinus:   return buttons.L && buttons.R && buttons.Minus;
    case ShortcutCombo::ZlZrMinus: return buttons.ZL && buttons.ZR && buttons.Minus;
    }
    return buttons.L3 && buttons.R3;
}

[[nodiscard]] constexpr bool AnyShortcutComboButtonHeldFor(const Buttons& buttons,
                                                           ShortcutCombo combo) noexcept {
    switch (combo) {
    case ShortcutCombo::L3R3:      return buttons.L3 || buttons.R3;
    case ShortcutCombo::LRPlus:    return buttons.L || buttons.R || buttons.Plus;
    case ShortcutCombo::LRMinus:   return buttons.L || buttons.R || buttons.Minus;
    case ShortcutCombo::ZlZrMinus: return buttons.ZL || buttons.ZR || buttons.Minus;
    }
    return buttons.L3 || buttons.R3;
}

// Merges a secondary controller's buttons (e.g. Player 2 / pad1) into the
// combined Settings menu input without allowing cross-controller half-chords
// (e.g. P1 L3 + P2 R3) or leaking stray P2 gameplay buttons when the menu is
// closed. Returns true iff `secondary` itself holds the complete active combo.
inline bool MergeSecondaryMenuButtons(Buttons& dst, const Buttons& secondary,
                                      ShortcutCombo combo, bool acceptsNavigation,
                                      bool menuHoldsInput) noexcept {
    const bool secondaryCombo = IsShortcutComboHeldFor(secondary, combo);
    const auto applyCombo = [&](bool includePartial) noexcept {
        switch (combo) {
        case ShortcutCombo::L3R3:
            if (secondaryCombo || (includePartial && secondary.L3)) dst.L3 = true;
            if (secondaryCombo || (includePartial && secondary.R3)) dst.R3 = true;
            break;
        case ShortcutCombo::LRPlus:
            if (secondaryCombo || (includePartial && secondary.L)) dst.L = true;
            if (secondaryCombo || (includePartial && secondary.R)) dst.R = true;
            if (secondaryCombo || (includePartial && secondary.Plus)) dst.Plus = true;
            break;
        case ShortcutCombo::LRMinus:
            if (secondaryCombo || (includePartial && secondary.L)) dst.L = true;
            if (secondaryCombo || (includePartial && secondary.R)) dst.R = true;
            if (secondaryCombo || (includePartial && secondary.Minus)) dst.Minus = true;
            break;
        case ShortcutCombo::ZlZrMinus:
            if (secondaryCombo || (includePartial && secondary.ZL)) dst.ZL = true;
            if (secondaryCombo || (includePartial && secondary.ZR)) dst.ZR = true;
            if (secondaryCombo || (includePartial && secondary.Minus)) dst.Minus = true;
            break;
        }
    };
    if (acceptsNavigation) {
        dst.Up = dst.Up || secondary.Up;
        dst.Down = dst.Down || secondary.Down;
        dst.Left = dst.Left || secondary.Left;
        dst.Right = dst.Right || secondary.Right;
        dst.A = dst.A || secondary.A;
        dst.B = dst.B || secondary.B;
        dst.X = dst.X || secondary.X;
        dst.Y = dst.Y || secondary.Y;
        const bool isLRPlus = combo == ShortcutCombo::LRPlus;
        const bool isLRMinus = combo == ShortcutCombo::LRMinus;
        const bool isZlZrMinus = combo == ShortcutCombo::ZlZrMinus;
        if (secondaryCombo || (!isLRPlus && !isLRMinus)) {
            dst.L = dst.L || secondary.L;
            dst.R = dst.R || secondary.R;
        }
        if (secondaryCombo || !isZlZrMinus) {
            dst.ZL = dst.ZL || secondary.ZL;
            dst.ZR = dst.ZR || secondary.ZR;
        }
        if (secondaryCombo || !isLRPlus) {
            dst.Plus = dst.Plus || secondary.Plus;
        }
        if (secondaryCombo || (!isLRMinus && !isZlZrMinus)) {
            dst.Minus = dst.Minus || secondary.Minus;
        }
        applyCombo(false);
        return secondaryCombo;
    }
    if (menuHoldsInput) {
        dst.A = dst.A || secondary.A;
        dst.B = dst.B || secondary.B;
        dst.X = dst.X || secondary.X;
        dst.Y = dst.Y || secondary.Y;
        applyCombo(true);
        return secondaryCombo;
    }
    if (secondaryCombo) {
        applyCombo(false);
    }
    return secondaryCombo;
}

struct Change {
    size_t RowIndex = 0;
    int Value = 0;
};

class Menu {
  public:
    static constexpr double kHoldSeconds = 0.5;
    static constexpr double kRepeatDelay = 0.4;
    static constexpr double kRepeatPeriod = 0.1;
    static constexpr double kSliderRepeatDelay = 0.25;
    static constexpr double kSliderRepeatPeriod = 0.04;
    static constexpr size_t kFastSliderStepThreshold = 15U;

    Menu() = default;
    explicit Menu(std::vector<Row> rows) : mRows(std::move(rows)) {
        RebuildCategories();
        mSelected = FirstListedInActiveCategory();
        mFocusPane = HasCategories() ? FocusPane::Categories : FocusPane::Settings;
    }

    void SetShortcutCombo(ShortcutCombo combo) noexcept {
        if (mShortcutCombo != combo) {
            mShortcutCombo = combo;
            mComboSeconds = 0.0;
            mComboFired = false;
        }
    }
    [[nodiscard]] ShortcutCombo ActiveShortcutCombo() const noexcept { return mShortcutCombo; }
    [[nodiscard]] bool ShortcutUsesLRStartSelect() const noexcept {
        return ShortcutComboUsesLRStartSelect(mShortcutCombo);
    }
    [[nodiscard]] bool IsComboHeld(const Buttons& buttons) const noexcept {
        return IsShortcutComboHeldFor(buttons, mShortcutCombo);
    }
    [[nodiscard]] bool AnyComboButtonHeld(const Buttons& buttons) const noexcept {
        return AnyShortcutComboButtonHeldFor(buttons, mShortcutCombo);
    }

    // One sample of the buttons; `seconds` since the previous sample.
    // Returns the change this sample made, if any.
    std::optional<Change> Update(const Buttons& buttons, double seconds) {
        std::optional<Change> change;
        const bool combo = IsComboHeld(buttons);
        bool toggle = false;
        if (combo) {
            mComboSeconds += seconds;
            if (!mComboFired && mComboSeconds >= kHoldSeconds - 1.0e-6) {
                mComboFired = true;
                toggle = true;
            }
        } else {
            mComboSeconds = 0.0;
            mComboFired = false;
        }
        if (buttons.Key && !mPrevious.Key) toggle = true;
        if (toggle) {
            mOpen = !mOpen;
            mActiveSubPage.clear();
            if (mOpen) {
                mFocusPane = HasCategories() ? FocusPane::Categories : FocusPane::Settings;
                mSelected = FirstListedInActiveCategory();
                mMoveDirection = buttons.Up == buttons.Down ? 0 : (buttons.Up ? -1 : 1);
                mMoveSeconds = 0.0;
                mMoveRepeats = 0;
                mAdjustDirection = buttons.Left == buttons.Right ? 0 : (buttons.Left ? -1 : 1);
                mAdjustSeconds = 0.0;
                mAdjustRepeats = 0;
            } else {
                mReleaseWait = buttons.A || buttons.B || buttons.X || buttons.Y || AnyComboButtonHeld(buttons);
                mMoveDirection = 0;
                mAdjustDirection = 0;
            }
            mPrevious = buttons;
            return change;
        }
        // After closing, the game gets no input until every button that acts
        // in the menu (and every constituent button of the active shortcut
        // combo) is up: releasing L one frame before Plus must not leak Plus
        // into Pause.
        if (!mOpen && mReleaseWait && !buttons.A && !buttons.B && !buttons.X && !buttons.Y &&
            !AnyComboButtonHeld(buttons)) {
            mReleaseWait = false;
        }
        if (mOpen && !mRows.empty()) {
            // Up or down held: one step at once, then after kRepeatDelay one
            // step every kRepeatPeriod.
            const int direction = buttons.Up == buttons.Down ? 0 : (buttons.Up ? -1 : 1);
            bool move = false;
            if (direction == 0 || direction != mMoveDirection) {
                mMoveSeconds = 0.0;
                mMoveRepeats = 0;
                move = direction != 0;
            } else {
                mMoveSeconds += seconds;
                const double due = kRepeatDelay + kRepeatPeriod * mMoveRepeats;
                if (mMoveSeconds >= due - 1.0e-6) {
                    ++mMoveRepeats;
                    move = true;
                }
            }
            mMoveDirection = direction;
            const int adjustDir = buttons.Left == buttons.Right ? 0 : (buttons.Left ? -1 : 1);
            bool adjust = false;
            const bool fastSlider =
                !SidebarFocused() && mSelected < mRows.size() &&
                mRows[mSelected].IsSlider && mRows[mSelected].Values.size() > kFastSliderStepThreshold;
            const double adjustRepeatDelay = fastSlider ? kSliderRepeatDelay : kRepeatDelay;
            const double adjustRepeatPeriod = fastSlider ? kSliderRepeatPeriod : kRepeatPeriod;
            if (direction != 0 || adjustDir == 0 || adjustDir != mAdjustDirection) {
                mAdjustSeconds = 0.0;
                mAdjustRepeats = 0;
                adjust = direction == 0 && adjustDir != 0;
            } else {
                mAdjustSeconds += seconds;
                const double due = adjustRepeatDelay + adjustRepeatPeriod * mAdjustRepeats;
                if (mAdjustSeconds >= due - 1.0e-6) {
                    ++mAdjustRepeats;
                    adjust = true;
                }
            }
            mAdjustDirection = direction == 0 ? adjustDir : 0;

            if (SidebarFocused()) {
                if (move) {
                    mActiveSubPage.clear();
                    const size_t count = mCategories.size();
                    mActiveCategory = direction > 0 ? (mActiveCategory + 1U) % count
                                                    : (mActiveCategory + count - 1U) % count;
                    mSelected = FirstListedInActiveCategory();
                } else if (direction != 0) {
                    // Wait for vertical motion to settle before entering pane or closing.
                } else if ((buttons.A && !mPrevious.A) || (buttons.Right && !mPrevious.Right)) {
                    mFocusPane = FocusPane::Settings;
                    // Latch held Right so entering the settings pane never steps a multi-value row.
                    mAdjustDirection = adjustDir;
                    mAdjustSeconds = 0.0;
                    mAdjustRepeats = 0;
                } else if (buttons.B && !mPrevious.B) {
                    mOpen = false;
                    mReleaseWait = true;
                }
            } else if (move) {
                mSelected = Step(mSelected, direction);
            } else if (direction != 0) {
                // A direction is held: Left/Right, A and B wait.
            } else if (adjust) {
                Row& row = mRows[mSelected];
                if (!row.Disabled && !row.IsSubPageLink() && row.Values.size() > 1U) {
                    const int count = static_cast<int>(row.Values.size());
                    const int maxIndex = count - 1;
                    const int next = row.IsSlider
                                         ? std::clamp(row.Current + adjustDir, 0, maxIndex)
                                         : (row.Current + adjustDir + count) % count;
                    if (next != row.Current) {
                        row.Current = next;
                        mTouched |= RowBits(row);
                        change = Change{mSelected, row.Current};
                    }
                }
            } else if (buttons.A && !mPrevious.A) {
                Row& row = mRows[mSelected];
                if (row.IsSubPageLink()) {
                    if (!row.Disabled) {
                        (void)EnterSubPage(row.OpensSubPage, mSelected);
                    }
                } else if (!row.Disabled && !row.Values.empty() && !row.IsSlider) {
                    row.Current = (row.Current + 1) % static_cast<int>(row.Values.size());
                    mTouched |= RowBits(row);
                    change = Change{mSelected, row.Current};
                }
            } else if (buttons.B && !mPrevious.B) {
                if (InSubPage()) {
                    (void)ExitSubPage();
                } else if (HasCategories()) {
                    mFocusPane = FocusPane::Categories;
                    mMoveDirection = 0;
                    mAdjustDirection = 0;
                } else {
                    mOpen = false;
                    mReleaseWait = true;
                }
            }
        } else {
            mMoveDirection = 0;
            mAdjustDirection = 0;
        }
        mPrevious = buttons;
        return change;
    }

    [[nodiscard]] bool Open() const noexcept { return mOpen; }
    // The menu takes the pad: it is open, or it has just closed and a button
    // that acts in it (A, B, both sticks) is still down.
    [[nodiscard]] bool HoldsInput() const noexcept { return mOpen || mReleaseWait; }
    void SetOpen(bool open) noexcept { mOpen = open; }
    [[nodiscard]] size_t Selected() const noexcept { return mSelected; }
    [[nodiscard]] const std::vector<std::string>& Categories() const noexcept { return mCategories; }
    [[nodiscard]] bool HasCategories() const noexcept { return mCategories.size() > 1U; }
    [[nodiscard]] FocusPane ActivePane() const noexcept {
        return HasCategories() ? mFocusPane : FocusPane::Settings;
    }
    [[nodiscard]] bool SidebarFocused() const noexcept {
        return ActivePane() == FocusPane::Categories;
    }
    void SetFocusPane(FocusPane pane) noexcept {
        mFocusPane = HasCategories() ? pane : FocusPane::Settings;
    }
    [[nodiscard]] size_t ActiveCategory() const noexcept { return mActiveCategory; }
    [[nodiscard]] const std::string& ActiveSubPage() const noexcept { return mActiveSubPage; }
    [[nodiscard]] bool InSubPage() const noexcept { return !mActiveSubPage.empty(); }
    [[nodiscard]] std::string ActiveSubPageLabel() const {
        if (mActiveSubPage.empty()) return {};
        if (mSubPageReturnRow < mRows.size() && mRows[mSubPageReturnRow].OpensSubPage == mActiveSubPage) {
            return mRows[mSubPageReturnRow].Label;
        }
        for (const auto& row : mRows) {
            if (row.OpensSubPage == mActiveSubPage) return row.Label;
        }
        return mActiveSubPage;
    }
    bool EnterSubPage(std::string_view subPageId, size_t parentRowIndex) {
        if (subPageId.empty()) return false;
        size_t firstChild = mRows.size();
        for (size_t i = 0U; i < mRows.size(); ++i) {
            if (ListedInSubPage(i, mActiveCategory, subPageId)) {
                firstChild = i;
                break;
            }
        }
        if (firstChild >= mRows.size()) return false;
        mActiveSubPage = std::string(subPageId);
        mSubPageReturnRow = parentRowIndex;
        mFocusPane = FocusPane::Settings;
        mSelected = firstChild;
        mMoveDirection = 0;
        mAdjustDirection = 0;
        mAdjustSeconds = 0.0;
        mAdjustRepeats = 0;
        return true;
    }
    bool ExitSubPage() {
        if (mActiveSubPage.empty()) return false;
        mActiveSubPage.clear();
        mFocusPane = FocusPane::Settings;
        if (mSubPageReturnRow < mRows.size() && ListedInCategory(mSubPageReturnRow, mActiveCategory)) {
            mSelected = mSubPageReturnRow;
        } else {
            mSelected = FirstListedInActiveCategory();
        }
        mMoveDirection = 0;
        mAdjustDirection = 0;
        mAdjustSeconds = 0.0;
        mAdjustRepeats = 0;
        return true;
    }
    void SelectCategory(size_t index) noexcept {
        if (mCategories.empty()) return;
        mActiveSubPage.clear();
        mActiveCategory = index % mCategories.size();
        mSelected = FirstListedInActiveCategory();
    }
    [[nodiscard]] bool ListedInCategory(size_t index, size_t categoryIndex) const noexcept {
        if (index >= mRows.size() || mRows[index].Hidden || !mRows[index].SubPage.empty()) return false;
        if (mCategories.empty()) return true;
        return categoryIndex < mCategories.size() && mRows[index].Category == mCategories[categoryIndex];
    }
    [[nodiscard]] bool ListedInSubPage(size_t index, size_t categoryIndex,
                                       std::string_view subPageId) const noexcept {
        if (index >= mRows.size() || mRows[index].Hidden || subPageId.empty()) return false;
        if (mRows[index].SubPage != subPageId) return false;
        if (mCategories.empty()) return true;
        return categoryIndex < mCategories.size() && mRows[index].Category == mCategories[categoryIndex];
    }
    [[nodiscard]] bool BelongsToCategory(size_t index, size_t categoryIndex) const noexcept {
        if (index >= mRows.size() || mRows[index].Hidden) return false;
        if (mCategories.empty()) return true;
        return categoryIndex < mCategories.size() && mRows[index].Category == mCategories[categoryIndex];
    }
    [[nodiscard]] size_t MaxCategoryRowCount() const noexcept {
        if (mCategories.empty()) return ListedCount();
        size_t best = 0U;
        for (size_t c = 0U; c < mCategories.size(); ++c) {
            size_t count = 0U;
            for (size_t i = 0U; i < mRows.size(); ++i) {
                count += ListedInCategory(i, c) ? 1U : 0U;
            }
            if (count > best) best = count;
        }
        return best;
    }
    // The row is drawn and can be selected in the active view (top-level category or active sub-page).
    [[nodiscard]] bool Listed(size_t index) const noexcept {
        if (!mActiveSubPage.empty()) {
            return ListedInSubPage(index, mActiveCategory, mActiveSubPage);
        }
        return ListedInCategory(index, mActiveCategory);
    }
    [[nodiscard]] size_t ListedCount() const noexcept {
        size_t count = 0;
        for (size_t index = 0; index < mRows.size(); ++index) count += Listed(index) ? 1U : 0U;
        return count;
    }
    [[nodiscard]] const std::vector<Row>& Rows() const noexcept { return mRows; }
    // The program overrides a row at start (no file is written, no change
    // is reported): the row shows `value` and the comparison cycle leaves
    // its bits alone. Used when the configured value cannot work (the fast
    // shader pack is missing).
    bool OverrideAtStart(const std::string& key, int value) noexcept {
        for (auto& row : mRows) {
            if (row.Key != key || value < 0 || static_cast<size_t>(value) >= row.Values.size()) continue;
            row.Current = value;
            mTouched |= RowBits(row);
            return true;
        }
        return false;
    }
    bool SyncRowValue(const std::string& key, int value) noexcept {
        for (auto& row : mRows) {
            if (row.Key != key || value < 0 || static_cast<size_t>(value) >= row.Values.size()) continue;
            row.Current = value;
            row.Configured = value;
            return true;
        }
        return false;
    }
    bool ReplaceRowValues(const std::string& key, std::vector<Value> values, int current) {
        for (auto& row : mRows) {
            if (row.Key != key || values.empty()) continue;
            row.Values = std::move(values);
            row.Current = (current >= 0 && static_cast<size_t>(current) < row.Values.size()) ? current : 0;
            row.Configured = row.Current;
            return true;
        }
        return false;
    }
    bool SetRowDisabled(std::string_view key, bool disabled) noexcept {
        for (auto& row : mRows) {
            if (row.Key != key) continue;
            row.Disabled = disabled;
            return true;
        }
        return false;
    }
    bool SetRowHidden(const std::string& key, bool hidden) {
        for (size_t i = 0U; i < mRows.size(); ++i) {
            if (mRows[i].Key != key) continue;
            if (mRows[i].Hidden == hidden) return true;
            const std::string activeCategory =
                mActiveCategory < mCategories.size() ? mCategories[mActiveCategory] : std::string{};
            mRows[i].Hidden = hidden;
            RebuildCategories();
            if (!activeCategory.empty()) {
                for (size_t c = 0U; c < mCategories.size(); ++c) {
                    if (mCategories[c] == activeCategory) {
                        mActiveCategory = c;
                        break;
                    }
                }
            }
            if (!mActiveSubPage.empty()) {
                bool subHasAny = false;
                for (size_t r = 0U; r < mRows.size(); ++r) {
                    if (ListedInSubPage(r, mActiveCategory, mActiveSubPage)) {
                        subHasAny = true;
                        break;
                    }
                }
                if (!subHasAny) {
                    mActiveSubPage.clear();
                }
            }
            if (mSelected >= mRows.size() || !Listed(mSelected)) {
                mSelected = FirstListedInActiveView();
            }
            return true;
        }
        return false;
    }
    [[nodiscard]] const Row* Find(std::string_view key) const noexcept {
        for (const auto& row : mRows) {
            if (row.Key == key) return &row;
        }
        return nullptr;
    }

    // Sets the row with this key to one of its values (a change that did not
    // come from the menu's own controls). Returns a Change when the value
    // actually changed.
    std::optional<Change> SetRowValue(std::string_view key, int value) noexcept {
        for (size_t i = 0U; i < mRows.size(); ++i) {
            Row& row = mRows[i];
            if (row.Key != key) continue;
            if (value < 0 || static_cast<size_t>(value) >= row.Values.size() || row.Current == value) {
                return std::nullopt;
            }
            row.Current = value;
            mTouched |= RowBits(row);
            return Change{i, row.Current};
        }
        return std::nullopt;
    }

    // Resets a single resettable row to its DefaultValue. Returns a Change
    // when the value actually changed (or when forceEmit is true).
    std::optional<Change> ResetRow(size_t rowIndex, bool forceEmit = false) noexcept {
        if (rowIndex >= mRows.size()) return std::nullopt;
        Row& row = mRows[rowIndex];
        if (!row.CanResetInGroup()) return std::nullopt;
        const int target = std::clamp(row.DefaultValue, 0, static_cast<int>(row.Values.size()) - 1);
        if (row.Current == target && !forceEmit) return std::nullopt;
        row.Current = target;
        mTouched |= RowBits(row);
        return Change{rowIndex, row.Current};
    }

    // True when at least one visible row in the active category (including its
    // sub-pages) is resettable.
    [[nodiscard]] bool HasResettableInActiveCategory() const noexcept {
        for (size_t i = 0U; i < mRows.size(); ++i) {
            if (BelongsToCategory(i, mActiveCategory) && mRows[i].CanResetInGroup()) return true;
        }
        return false;
    }

    // True when at least one visible row in the current view (active sub-page if
    // drilled down, else active category including its sub-pages) is resettable.
    [[nodiscard]] bool HasResettableInActiveView() const noexcept {
        if (!mActiveSubPage.empty()) {
            for (size_t i = 0U; i < mRows.size(); ++i) {
                if (ListedInSubPage(i, mActiveCategory, mActiveSubPage) && mRows[i].CanResetInGroup()) {
                    return true;
                }
            }
            return false;
        }
        return HasResettableInActiveCategory();
    }

    // Resets every visible resettable row inside `subPageId` of `categoryIndex`.
    [[nodiscard]] std::vector<Change> ResetSubPage(size_t categoryIndex, std::string_view subPageId) {
        std::vector<Change> changes;
        for (size_t i = 0U; i < mRows.size(); ++i) {
            if (!ListedInSubPage(i, categoryIndex, subPageId) || !mRows[i].CanResetInGroup()) continue;
            if (auto ch = ResetRow(i); ch.has_value()) {
                changes.push_back(*ch);
            }
        }
        return changes;
    }

    // Resets every visible resettable row in `categoryIndex` (including its sub-pages).
    [[nodiscard]] std::vector<Change> ResetCategory(size_t categoryIndex) {
        std::vector<Change> changes;
        for (size_t i = 0U; i < mRows.size(); ++i) {
            if (!BelongsToCategory(i, categoryIndex) || !mRows[i].CanResetInGroup()) continue;
            if (auto ch = ResetRow(i); ch.has_value()) {
                changes.push_back(*ch);
            }
        }
        return changes;
    }

    // Resets every visible resettable row in the currently active category.
    [[nodiscard]] std::vector<Change> ResetActiveCategory() {
        return ResetCategory(mActiveCategory);
    }

    // Resets every visible resettable row across all categories and sub-pages.
    [[nodiscard]] std::vector<Change> ResetAllVisible() {
        std::vector<Change> changes;
        for (size_t i = 0U; i < mRows.size(); ++i) {
            if (mRows[i].Hidden || !mRows[i].CanResetInGroup()) continue;
            if (auto ch = ResetRow(i); ch.has_value()) {
                changes.push_back(*ch);
            }
        }
        return changes;
    }

    // The comparison-cycle bits the menu has turned from their configured
    // state: xor them into the cycle's own bits.
    [[nodiscard]] uint32_t MenuBits() const noexcept {
        uint32_t bits = 0;
        for (const auto& row : mRows) {
            if (row.Values.empty()) continue;
            bits ^= row.Values[static_cast<size_t>(row.Configured)].CycleState ^
                    row.Values[static_cast<size_t>(row.Current)].CycleState;
        }
        return bits;
    }
    // Bits of every row the menu has changed in this run: the comparison
    // cycle leaves them to the menu (it skips variants that use them).
    [[nodiscard]] uint32_t TouchedBits() const noexcept { return mTouched; }

    // The file action of a row's current value: nullopt deletes the file.
    [[nodiscard]] const std::optional<std::string>& FileText(size_t rowIndex) const {
        const Row& row = mRows[rowIndex];
        return row.Values[static_cast<size_t>(row.Current)].FileText;
    }

  private:
    void RebuildCategories() {
        mCategories.clear();
        for (const auto& row : mRows) {
            if (row.Hidden || row.Category.empty() || !row.SubPage.empty()) continue;
            bool seen = false;
            for (const auto& existing : mCategories) {
                if (existing == row.Category) {
                    seen = true;
                    break;
                }
            }
            if (!seen) mCategories.push_back(row.Category);
        }
        if (mActiveCategory >= mCategories.size()) mActiveCategory = 0U;
    }
    [[nodiscard]] size_t FirstListedInActiveCategory() const noexcept {
        for (size_t i = 0U; i < mRows.size(); ++i) {
            if (ListedInCategory(i, mActiveCategory)) return i;
        }
        return 0U;
    }
    [[nodiscard]] size_t FirstListedInActiveView() const noexcept {
        for (size_t i = 0U; i < mRows.size(); ++i) {
            if (Listed(i)) return i;
        }
        return 0U;
    }
    // The next listed row from `from` in `direction` (+1 or -1), wrapping;
    // `from` itself when no other row is listed.
    [[nodiscard]] size_t Step(size_t from, int direction) const noexcept {
        const size_t count = mRows.size();
        if (count == 0U) return 0U;
        size_t index = from % count;
        for (size_t tried = 0; tried < count; ++tried) {
            index = direction > 0 ? (index + 1U) % count : (index + count - 1U) % count;
            if (Listed(index)) return index;
        }
        return from % count;
    }
    static uint32_t RowBits(const Row& row) noexcept {
        uint32_t bits = 0;
        for (const auto& value : row.Values) bits |= value.CycleState;
        return bits;
    }

    std::vector<Row> mRows;
    std::vector<std::string> mCategories;
    size_t mActiveCategory = 0;
    std::string mActiveSubPage;
    size_t mSubPageReturnRow = 0;
    FocusPane mFocusPane = FocusPane::Settings;
    bool mOpen = false;
    size_t mSelected = 0;
    ShortcutCombo mShortcutCombo = ShortcutCombo::L3R3;
    double mComboSeconds = 0.0;
    bool mComboFired = false;
    uint32_t mTouched = 0;
    Buttons mPrevious{};
    bool mReleaseWait = false;
    int mMoveDirection = 0;
    double mMoveSeconds = 0.0;
    int mMoveRepeats = 0;
    int mAdjustDirection = 0;
    double mAdjustSeconds = 0.0;
    int mAdjustRepeats = 0;
};

struct RowPlacement {
    std::string Key;
    std::string Category;
    std::string Description;
    std::string SubPage = {};
};

struct TitleRowPlacement {
    std::string Key;
    std::string Category;
    std::string Description;
    bool Placed = false;
};

// Computes vertical stack offset for bottom-left host status toasts (Fable P2
// review of Akokoo rc.9 item 3). When anchored bottom-left (`!overlayTopLeft`
// and `!shiftRightOfBottomLeft`), ensures the toast clears at least
// `avoidHeight` (e.g., SM3DL's in-course Reserve Item ring) without adding
// redundant FPS-pill height on top of the ring clearance.
[[nodiscard]] constexpr float ComputeStatusToastBottomStack(float bottomHudLift, float cornerPillStack,
                                                            float avoidHeight, float extraStackOffset,
                                                            bool overlayTopLeft,
                                                            bool shiftRightOfBottomLeft) noexcept {
    if (overlayTopLeft) {
        return extraStackOffset + cornerPillStack;
    }
    if (shiftRightOfBottomLeft) {
        return bottomHudLift;
    }
    const float base = bottomHudLift + cornerPillStack;
    const float minLift = avoidHeight > 0.0F ? avoidHeight : 0.0F;
    return (base > minLift ? base : minLift) + extraStackOffset;
}

// Overload that also checks horizontal clearance against a bottom-left
// shortcut hint pill when `shiftRightOfBottomLeft` shifts the toast to `offsetX`.
// If the shifted X would still overlap [marginX, shortcutBottomLeftRightX],
// lifts the toast cleanly above the corner pills + shortcut hint stack.
[[nodiscard]] constexpr float ComputeStatusToastBottomStack(float bottomHudLift, float cornerPillStack,
                                                            float avoidHeight, float extraStackOffset,
                                                            bool overlayTopLeft,
                                                            bool shiftRightOfBottomLeft,
                                                            float offsetX,
                                                            float shortcutBottomLeftRightX,
                                                            float shortcutGap) noexcept {
    if (overlayTopLeft) {
        return extraStackOffset + cornerPillStack;
    }
    if (shiftRightOfBottomLeft) {
        const bool collidesWithShortcut =
            shortcutBottomLeftRightX > 0.0F &&
            offsetX < shortcutBottomLeftRightX + shortcutGap;
        if (!collidesWithShortcut) {
            return bottomHudLift;
        }
        return bottomHudLift + cornerPillStack + extraStackOffset;
    }
    const float base = bottomHudLift + cornerPillStack;
    const float minLift = avoidHeight > 0.0F ? avoidHeight : 0.0F;
    return (base > minLift ? base : minLift) + extraStackOffset;
}

// Settings > Display "Soft bloom" / "Depth AO" (config/post_bloom,
// config/post_ao): on unless the file starts with '0' (no file or an empty
// file = on, as the deko3d renderer reads them at boot); "off" writes "0",
// "on" writes "1". The "on" value carries the comparison-cycle bit (Ab::kBloom
// / Ab::kAo), so MenuBits() turns the renderer's boot value live on the next
// frame. `defaultOn` is the title's default, restored by Reset.
[[nodiscard]] inline Row MakeRemasterPartRow(std::string key, std::string label,
                                             const std::optional<std::string>& savedText, uint32_t bit,
                                             bool defaultOn) {
    Row row;
    row.Key = key;
    row.File = std::move(key);
    row.Label = std::move(label);
    row.When = Applies::Now;
    row.Values = {{"off", std::string("0"), 0U}, {"on", std::string("1"), bit}};
    const bool on = !savedText.has_value() || savedText->empty() || (*savedText)[0] != '0';
    row.Configured = row.Current = on ? 1 : 0;
    row.DefaultValue = defaultOn ? 1 : 0;
    row.Resettable = true;
    return row;
}

// Builds a SettingsMenu::Row from a per-title TitleSettingRowSpec and optional
// persisted setting text (config file line or environment variable value).
[[nodiscard]] inline Row BuildTitleSettingRow(const StarboardCtr::TitleSettingRowSpec& spec,
                                              const std::optional<std::string>& savedText,
                                              std::string_view defaultCategory = "Display",
                                              RowSource source = RowSource::TitleSetting) {
    Row row;
    row.Key = std::string(spec.Key);
    row.File = std::string(spec.File.empty() ? spec.Key : spec.File);
    row.Label = std::string(spec.Label);
    row.Category = std::string(spec.Category.empty() ? defaultCategory : spec.Category);
    row.Description = std::string(spec.Description);
    row.Source = source;
    row.When = Applies::Now;
    if (spec.Options.empty() && spec.DefaultOn) {
        const bool configuredOff =
            savedText.has_value() && !savedText->empty() &&
            ((*savedText)[0] == '0' || savedText->starts_with("off") || savedText->starts_with("false"));
        row.Values = {
            Value{"off", std::string("0"), 0U, 0U},
            Value{"on", std::nullopt, 0U, 0U},
        };
        row.Configured = row.Current = configuredOff ? 0 : 1;
        row.DefaultValue = 1;
        row.Resettable = true;
        return row;
    }
    if (spec.Options.empty()) {
        const bool configuredOn = savedText.has_value() && (savedText->empty() || (*savedText)[0] != '0');
        row.Values = {
            Value{"off", std::nullopt, 0U, 0U},
            Value{"on", std::string("1"), 0U, 0U},
        };
        row.Configured = row.Current = configuredOn ? 1 : 0;
        row.DefaultValue = 0;
        row.Resettable = true;
        return row;
    }
    row.Values.reserve(spec.Options.size());
    for (const auto& opt : spec.Options) {
        row.Values.push_back(Value{
            std::string(opt.Name),
            opt.FileValue.has_value() ? std::optional<std::string>(std::string(*opt.FileValue)) : std::nullopt,
            0U,
            opt.SwatchRgba32,
        });
    }
    int defaultIdx = 0;
    for (size_t i = 0U; i < spec.Options.size(); ++i) {
        if (!spec.Options[i].FileValue.has_value()) {
            defaultIdx = static_cast<int>(i);
            break;
        }
    }
    int value = defaultIdx;
    if (savedText.has_value() && !savedText->empty()) {
        std::string trimmed = *savedText;
        while (!trimmed.empty() && (trimmed.back() == '\r' || trimmed.back() == '\n' ||
                                    trimmed.back() == ' ' || trimmed.back() == '\t')) {
            trimmed.pop_back();
        }
        size_t start = 0U;
        while (start < trimmed.size() && (trimmed[start] == ' ' || trimmed[start] == '\t')) {
            ++start;
        }
        trimmed.erase(0U, start);
        bool matched = false;
        for (size_t i = 0U; i < spec.Options.size(); ++i) {
            if (spec.Options[i].FileValue.has_value() && *spec.Options[i].FileValue == trimmed) {
                value = static_cast<int>(i);
                matched = true;
                break;
            }
        }
        if (!matched && !trimmed.empty()) {
            char* end = nullptr;
            const long parsed = std::strtol(trimmed.c_str(), &end, 10);
            if (end != trimmed.c_str() && *end == '\0' && parsed >= 0L &&
                static_cast<size_t>(parsed) < spec.Options.size()) {
                value = static_cast<int>(parsed);
            }
        }
    }
    row.Configured = row.Current = value;
    row.DefaultValue = defaultIdx;
    row.Resettable = row.Values.size() > 1U;
    return row;
}

// Appends a single title setting row when its key is non-empty and not already
// present in `rows`. Returns true if the row was appended.
inline bool AppendTitleSettingRow(std::vector<Row>& rows, const StarboardCtr::TitleSettingRowSpec& spec,
                                  const std::optional<std::string>& savedText,
                                  std::string_view defaultCategory = "Display",
                                  RowSource source = RowSource::TitleSetting) {
    if (spec.Key.empty()) return false;
    for (const auto& existing : rows) {
        if (existing.Key == spec.Key) return false;
    }
    rows.push_back(BuildTitleSettingRow(spec, savedText, defaultCategory, source));
    return true;
}

// Appends rows registered in both TitleHooks::Settings and TitleHooks::Cheats,
// returning placement records for the newly appended rows in registration order.
template <typename ReadSettingFn>
[[nodiscard]] inline std::vector<TitleRowPlacement> AppendTitleHookRows(std::vector<Row>& rows,
                                                                        const StarboardCtr::TitleHooks& hooks,
                                                                        ReadSettingFn&& readSetting) {
    std::vector<TitleRowPlacement> placements;
    placements.reserve(hooks.Settings.Rows.size() + hooks.Cheats.Rows.size());
    const auto appendSpec = [&](const StarboardCtr::TitleSettingRowSpec& spec, std::string_view defaultCategory,
                                RowSource source) {
        if (spec.Key.empty()) return;
        const std::string file(spec.File.empty() ? spec.Key : spec.File);
        const std::string env(spec.EnvVar);
        const std::optional<std::string> text =
            readSetting(file.c_str(), env.empty() ? nullptr : env.c_str());
        if (AppendTitleSettingRow(rows, spec, text, defaultCategory, source)) {
            const Row& added = rows.back();
            placements.push_back(TitleRowPlacement{added.Key, added.Category, added.Description, false});
        }
    };
    for (const auto& spec : hooks.Settings.Rows) {
        appendSpec(spec, "Display", RowSource::TitleSetting);
    }
    for (const auto& spec : hooks.Cheats.Rows) {
        appendSpec(spec, "Cheats", RowSource::TitleCheat);
    }
    return placements;
}

inline void PushTitleRowsForCategory(std::vector<TitleRowPlacement>& titleRows, std::string_view category,
                                     std::vector<RowPlacement>& placements) {
    for (auto& entry : titleRows) {
        if (entry.Placed || entry.Category != category) continue;
        entry.Placed = true;
        placements.push_back(RowPlacement{entry.Key, entry.Category, entry.Description});
    }
}

// Emits any remaining custom non-empty title categories (grouped contiguously
// by first appearance, excluding "Advanced") before the hidden Advanced sweep.
inline void PushRemainingCustomTitleCategories(std::vector<TitleRowPlacement>& titleRows,
                                               std::vector<RowPlacement>& placements) {
    for (size_t i = 0U; i < titleRows.size(); ++i) {
        if (titleRows[i].Placed || titleRows[i].Category.empty() || titleRows[i].Category == "Advanced") {
            continue;
        }
        const std::string category = titleRows[i].Category;
        PushTitleRowsForCategory(titleRows, category, placements);
    }
}

[[nodiscard]] inline std::vector<Row> ApplyRowPlacements(std::vector<Row> rows,
                                                         std::span<const RowPlacement> placements, bool listAll) {
    std::vector<Row> ordered;
    ordered.reserve(rows.size());
    std::vector<bool> taken(rows.size(), false);
    for (const auto& place : placements) {
        for (size_t index = 0U; index < rows.size(); ++index) {
            if (taken[index] || rows[index].Key != place.Key) continue;
            taken[index] = true;
            rows[index].Category = place.Category;
            rows[index].SubPage = place.SubPage;
            if (!place.Description.empty()) {
                rows[index].Description = place.Description;
            }
            ordered.push_back(std::move(rows[index]));
        }
    }
    for (size_t index = 0U; index < rows.size(); ++index) {
        if (taken[index]) continue;
        rows[index].Hidden = !listAll;
        rows[index].Category = "Advanced";
        rows[index].SubPage.clear();
        ordered.push_back(std::move(rows[index]));
    }
    return ordered;
}

// Dispatches initial row values to TitleHooks::Settings and TitleHooks::Cheats
// on menu boot initialisation (deduplicated; only rows owned by each provider fire).
inline void DispatchTitleHookInitialSettings(const Menu& menu,
                                             const StarboardCtr::TitleHooks& hooks) noexcept {
    const auto alreadySeenIn = [](std::span<const StarboardCtr::TitleSettingRowSpec> prior,
                                  std::string_view key) noexcept {
        for (const auto& prev : prior) {
            if (prev.Key == key) return true;
        }
        return false;
    };
    if (hooks.Settings.OnSettingChanged != nullptr) {
        for (size_t i = 0U; i < hooks.Settings.Rows.size(); ++i) {
            const auto& spec = hooks.Settings.Rows[i];
            if (spec.Key.empty() || alreadySeenIn(hooks.Settings.Rows.subspan(0U, i), spec.Key)) {
                continue;
            }
            if (const Row* row = menu.Find(spec.Key);
                row != nullptr && row->Source == RowSource::TitleSetting) {
                hooks.Settings.OnSettingChanged(spec.Key, row->Current);
            }
        }
    }
    if (hooks.Cheats.OnSettingChanged != nullptr) {
        for (size_t i = 0U; i < hooks.Cheats.Rows.size(); ++i) {
            const auto& spec = hooks.Cheats.Rows[i];
            if (spec.Key.empty() || alreadySeenIn(hooks.Cheats.Rows.subspan(0U, i), spec.Key)) {
                continue;
            }
            if (const Row* row = menu.Find(spec.Key);
                row != nullptr && row->Source == RowSource::TitleCheat) {
                hooks.Cheats.OnSettingChanged(spec.Key, row->Current);
            }
        }
    }
}

// Dispatches a live setting change to TitleHooks::Settings or TitleHooks::Cheats
// based on row ownership. Returns true when a callback was invoked.
inline bool DispatchTitleHookSettingChange(const Row& row,
                                           const StarboardCtr::TitleHooks& hooks) noexcept {
    if (row.Source == RowSource::TitleSetting && hooks.Settings.OnSettingChanged != nullptr) {
        hooks.Settings.OnSettingChanged(row.Key, row.Current);
        return true;
    }
    if (row.Source == RowSource::TitleCheat && hooks.Cheats.OnSettingChanged != nullptr) {
        hooks.Cheats.OnSettingChanged(row.Key, row.Current);
        return true;
    }
    return false;
}

// Radial stick deadzone slider domain (0%..40% in 1% steps, defaulting to 0% so
// calibrated Switch controllers are never double-deadzoned).
inline constexpr int32_t kDeadzoneMinPercent = 0;
inline constexpr int32_t kDeadzoneMaxPercent = 40;
inline constexpr size_t kDeadzoneStepCount =
    static_cast<size_t>(kDeadzoneMaxPercent - kDeadzoneMinPercent + 1);
inline constexpr int32_t kDeadzoneDefaultPercent = 0;

[[nodiscard]] inline int DeadzoneIndexForPercent(int32_t percent) noexcept {
    return static_cast<int>(std::clamp(percent, kDeadzoneMinPercent, kDeadzoneMaxPercent) - kDeadzoneMinPercent);
}

[[nodiscard]] inline int32_t DeadzonePercentForIndex(int index) noexcept {
    return std::clamp(index, 0, static_cast<int>(kDeadzoneStepCount) - 1) + kDeadzoneMinPercent;
}

[[nodiscard]] inline Row BuildDeadzoneSliderRow(std::string key, std::string label,
                                                int32_t currentPercent, bool hidden = false) {
    Row row;
    row.Key = std::move(key);
    row.File.clear();
    row.Label = std::move(label);
    row.Category = "Controls";
    row.When = Applies::Now;
    row.Hidden = hidden;
    row.IsSlider = true;
    row.Values.reserve(kDeadzoneStepCount);
    for (int32_t pct = kDeadzoneMinPercent; pct <= kDeadzoneMaxPercent; ++pct) {
        row.Values.push_back({std::to_string(pct) + "%", std::nullopt, 0U});
    }
    row.Configured = row.Current = DeadzoneIndexForPercent(currentPercent);
    row.DefaultValue = DeadzoneIndexForPercent(kDeadzoneDefaultPercent);
    return row;
}

// Reusable Switch-style controller button mapping presets and conflict auto-swap.
enum class ButtonMappingPreset : uint8_t {
    Default = 0,
    Switch3dWorld = 1,
    Classic = 2,
};

inline constexpr size_t kButtonMappingPresetCount = 3U;

[[nodiscard]] inline const char* ButtonMappingPresetLabel(ButtonMappingPreset preset) noexcept {
    switch (preset) {
    case ButtonMappingPreset::Default:       return "Default";
    case ButtonMappingPreset::Switch3dWorld: return "Switch / 3D World";
    case ButtonMappingPreset::Classic:       return "Classic";
    }
    return "Default";
}

[[nodiscard]] inline const char* ButtonMappingPresetLabelForSlug(
    ButtonMappingPreset preset, std::string_view titleSlug) noexcept {
    if (preset == ButtonMappingPreset::Switch3dWorld &&
        !titleSlug.empty() && titleSlug != "sm3dl") {
        return "Switch / Modern";
    }
    return ButtonMappingPresetLabel(preset);
}

[[nodiscard]] inline const char* ButtonMappingPresetDescription(ButtonMappingPreset preset) noexcept {
    switch (preset) {
    case ButtonMappingPreset::Default:
        return "Standard 1:1 3DS controller layout";
    case ButtonMappingPreset::Switch3dWorld:
        return "Ergonomic ZL/ZR triggers for L/R actions";
    case ButtonMappingPreset::Classic:
        return "Swapped face buttons (A/B and X/Y)";
    }
    return "Standard 1:1 3DS controller layout";
}

// Assigns `newButton` to `bindings[targetIndex]`. If another entry already uses
// `newButton`, automatically swaps that entry to receive `targetIndex`'s
// previous button (Nintendo Switch Change Button Mapping behaviour) and returns
// the swapped entry's index (or std::nullopt if no conflict occurred).
template <typename ButtonT, size_t N>
[[nodiscard]] inline std::optional<size_t> RebindWithAutoSwap(std::array<ButtonT, N>& bindings,
                                                              size_t targetIndex,
                                                              ButtonT newButton,
                                                              ButtonT noneValue) noexcept {
    if (targetIndex >= N || newButton == noneValue) return std::nullopt;
    const ButtonT previous = bindings[targetIndex];
    if (previous == newButton) return std::nullopt;
    std::optional<size_t> swappedWith;
    for (size_t i = 0U; i < N; ++i) {
        if (i == targetIndex) continue;
        if (bindings[i] == newButton) {
            bindings[i] = previous;
            swappedWith = i;
            break;
        }
    }
    bindings[targetIndex] = newButton;
    return swappedWith;
}

// Show Camera -> Invert aim (Off / X / Y / Both) only on titles whose profile
// uses right-stick camera/aiming or motion aiming.
[[nodiscard]] constexpr bool ShowRightStickAimInvertRows(
    bool rightStickTurnsCamera, bool showMotionSettings) noexcept {
    return rightStickTurnsCamera || showMotionSettings;
}

// Creates a Nintendo Switch / iOS-style drill-down row (`Graphics >`, `HUD >`,
// `Sticks >`, `Updates >`) that opens a child sub-page inside the
// right content pane without adding front-page scrollbars.
[[nodiscard]] inline Row MakeSubPageLinkRow(std::string key, std::string label,
                                            std::string opensSubPage,
                                            std::string description = {}) {
    Row row;
    row.Key = std::move(key);
    row.File.clear();
    row.Label = std::move(label);
    row.OpensSubPage = std::move(opensSubPage);
    row.Description = std::move(description);
    row.When = Applies::Now;
    row.Values = {{"", std::nullopt, 0U}};
    row.Resettable = false;
    return row;
}

// Synchronises dependent HUD rows (HUD size and HUD relocation) so they appear
// cleanly dimmed/inactive whenever Show HUD (`hide_hud`, Current == 0) is Off.
inline void SyncHudSubrowState(Menu& menu) noexcept {
    const Row* showHud = menu.Find("hide_hud");
    const bool hudHidden =
        (showHud != nullptr && !showHud->Hidden && showHud->Current == 0);
    (void)menu.SetRowDisabled("hud_scale", hudHidden);
    (void)menu.SetRowDisabled("hud_overlay", hudHidden);
}

// Pure helpers for the Hardware MSAA row (`config/deko3d_msaa`):
//   0 = Default (delete override file -> uses title's DefaultDeko3dMsaa)
//   1 = Off     ("0")
//   2 = 2x      ("2")
//   3 = 4x      ("4")
//   4 = 8x      ("8")
//   5 = Auto    ("1": 4x docked / 2x handheld)
//   6 = Ultra   ("9": 8x docked / 4x handheld)
[[nodiscard]] inline int ParseDeko3dMsaaMenuIndex(
    std::optional<std::string_view> content) noexcept {
    if (!content.has_value()) {
        return 0; // Default
    }
    std::string_view sv = *content;
    const size_t nl = sv.find_first_of("\r\n");
    if (nl != std::string_view::npos) {
        sv = sv.substr(0U, nl);
    }
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) {
        sv.remove_prefix(1U);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) {
        sv.remove_suffix(1U);
    }
    if (sv.empty()) {
        return 5; // Auto (empty file matches ParseDeko3dMsaaConfig)
    }
    const auto is = [&](std::string_view token) noexcept -> bool {
        if (sv.size() != token.size()) {
            return false;
        }
        for (size_t i = 0U; i < token.size(); ++i) {
            const char c = sv[i];
            const char lower =
                (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
            if (lower != token[i]) {
                return false;
            }
        }
        return true;
    };
    if (is("0") || is("off") || is("false") || is("none") || is("1x")) return 1;
    if (is("2") || is("2x")) return 2;
    if (is("4") || is("4x")) return 3;
    if (is("8") || is("8x")) return 4;
    if (is("1") || is("auto") || is("on")) return 5;
    if (is("9") || is("ultra") || is("auto-ultra") || is("auto_ultra")) return 6;
    return 0;
}

[[nodiscard]] constexpr int8_t Deko3dMsaaOverrideForMenuIndex(int index) noexcept {
    switch (index) {
    case 0: return -2; // kDeko3dLiveMsaaOverrideUseTitleDefault
    case 1: return 0;  // Off
    case 2: return 2;  // 2x
    case 3: return 4;  // 4x
    case 4: return 8;  // 8x
    case 5: return 1;  // Auto (4x docked / 2x handheld)
    case 6: return 9;  // Ultra (8x docked / 4x handheld)
    default: return -2;
    }
}

[[nodiscard]] inline std::optional<std::string> Deko3dMsaaFileTextForMenuIndex(int index) {
    switch (index) {
    case 0: return std::nullopt;
    case 1: return std::string("0");
    case 2: return std::string("2");
    case 3: return std::string("4");
    case 4: return std::string("8");
    case 5: return std::string("1");
    case 6: return std::string("9");
    default: return std::nullopt;
    }
}

// Collects short English tokens for the Graphics sub-page live parent summary
// (e.g. {"FXAA", "Grade", "Bloom"} or {"2D upscale"} or {"Off"}).
[[nodiscard]] inline std::vector<std::string> CollectGraphicsSummaryTokens(const Menu& menu) {
    const auto isOn = [&](std::string_view key) noexcept -> bool {
        const Row* r = menu.Find(key);
        return r != nullptr && !r->Hidden && r->Current == 1;
    };
    std::vector<std::string> tokens;
    const bool fxaa = isOn("fxaa");
    const Row* msaaRow = menu.Find("deko3d_msaa");
    const bool msaa = msaaRow != nullptr && !msaaRow->Hidden && msaaRow->Current >= 2;
    const bool grade = isOn("post_grade");
    const bool bloom = grade && isOn("post_bloom");
    const bool ao = grade && isOn("post_ao");
    const bool uiUp = isOn("ui_upscale");
    if (fxaa) tokens.emplace_back("FXAA");
    if (msaa) tokens.emplace_back("MSAA");
    if (grade) tokens.emplace_back("Grade");
    if (bloom) tokens.emplace_back("Bloom");
    if (ao) tokens.emplace_back("AO");
    if (tokens.empty() && uiUp) {
        tokens.emplace_back("2D upscale");
    }
    if (tokens.empty()) {
        tokens.emplace_back("Off");
    }
    return tokens;
}

// Formats a concise English summary for `Display -> Graphics >`.
[[nodiscard]] inline std::string FormatGraphicsSubPageSummary(const Menu& menu) {
    const auto tokens = CollectGraphicsSummaryTokens(menu);
    if (tokens.empty()) return "Off";
    if (tokens.size() <= 3U) {
        std::string out = tokens[0];
        for (size_t i = 1U; i < tokens.size(); ++i) {
            out += ", ";
            out += tokens[i];
        }
        return out;
    }
    return tokens[0] + ", " + tokens[1] + ", +" + std::to_string(tokens.size() - 2U);
}

// Formats a concise English summary for `Display -> HUD >`
// (e.g. "Hidden", "Compact", "Normal", "Large", "Extra large", "Pro", "Master").
[[nodiscard]] inline std::string FormatHudSubPageSummary(const Menu& menu) {
    if (const Row* hudMode = menu.Find("hud_mode");
        hudMode != nullptr && !hudMode->Hidden && hudMode->SubPage == "hud" &&
        hudMode->Current >= 0 && static_cast<size_t>(hudMode->Current) < hudMode->Values.size()) {
        if (hudMode->Current != 0) {
            return hudMode->Values[static_cast<size_t>(hudMode->Current)].Name;
        }
        if (const Row* scale = menu.Find("hud_scale");
            scale != nullptr && !scale->Hidden && scale->SubPage == "hud" &&
            scale->Current >= 0 && static_cast<size_t>(scale->Current) < scale->Values.size()) {
            return scale->Values[static_cast<size_t>(scale->Current)].Name;
        }
        return hudMode->Values[static_cast<size_t>(hudMode->Current)].Name;
    }
    if (const Row* showHud = menu.Find("hide_hud");
        showHud != nullptr && !showHud->Hidden && showHud->SubPage == "hud" && showHud->Current == 0) {
        return "Hidden";
    }
    if (const Row* scale = menu.Find("hud_scale");
        scale != nullptr && !scale->Hidden && scale->SubPage == "hud" &&
        scale->Current >= 0 && static_cast<size_t>(scale->Current) < scale->Values.size()) {
        return scale->Values[static_cast<size_t>(scale->Current)].Name;
    }
    if (const Row* bottom = menu.Find("bottom_screen_style");
        bottom != nullptr && !bottom->Hidden && bottom->SubPage == "hud" &&
        bottom->Current >= 0 && static_cast<size_t>(bottom->Current) < bottom->Values.size()) {
        return bottom->Values[static_cast<size_t>(bottom->Current)].Name;
    }
    return "Shown";
}

// Formats a concise English summary for `Controls -> Sticks >`
// (e.g. "Deadzones 0%", "Deadzones 15%", "Deadzones 10/15%").
[[nodiscard]] inline std::string FormatControlsTuningSubPageSummary(const Menu& menu) {
    const Row* leftDz = menu.Find("left_stick_deadzone");
    const Row* rightDz = menu.Find("right_stick_deadzone");

    const bool hasDeadzones =
        leftDz != nullptr && !leftDz->Hidden && leftDz->SubPage == "controls_tuning" &&
        rightDz != nullptr && !rightDz->Hidden && rightDz->SubPage == "controls_tuning";
    if (hasDeadzones) {
        const int32_t lPct = DeadzonePercentForIndex(leftDz->Current);
        const int32_t rPct = DeadzonePercentForIndex(rightDz->Current);
        if (lPct == rPct) {
            return "Deadzones " + std::to_string(lPct) + "%";
        }
        return "Deadzones " + std::to_string(lPct) + "/" + std::to_string(rPct) + "%";
    }
    return "Default";
}

// Formats a concise English summary for `System -> Updates >`.
[[nodiscard]] inline std::string FormatUpdatesSubPageSummary(
    const Menu& menu, bool updateAvailable = false, bool restartReady = false) {
    if (restartReady) return "Restart ready";
    if (updateAvailable) return "Update available";
    if (const Row* chan = menu.Find("update_channel");
        chan != nullptr && !chan->Hidden &&
        chan->Current >= 0 && static_cast<size_t>(chan->Current) < chan->Values.size()) {
        return chan->Values[static_cast<size_t>(chan->Current)].Name;
    }
    return "Stable";
}

// Progressive disclosure for Camera gyro sub-rows: hides gyro_sensitivity and
// invert_gyro whenever motion_controls is Off so players only see active controls.
inline void SyncCameraMotionSubrowVisibility(Menu& menu) {
    const Row* motion = menu.Find("motion_controls");
    if (motion == nullptr || motion->Hidden) return;
    const bool hideSubrows = (motion->Current == 0);
    (void)menu.SetRowHidden("gyro_sensitivity", hideSubrows);
    (void)menu.SetRowHidden("invert_gyro", hideSubrows);
}

// Segmented sub-views inside Save states so Manual (6 rows) and Rewind
// (Hero snapshot filmstrip + 2 compact control rows) each fit cleanly in the
// viewport with zero vertical scrollbar at both 720p and 1080p.
enum class SavestateSubView : uint8_t {
    Manual = 0, // Quick, Slot 1..4, Quick slot shortcuts (6 rows)
    Rewind = 1, // Horizontal Rewind filmstrip + Auto-save interval + Snapshots kept (3 focus stops)
    Auto = Rewind,
};

// Applies visibility for the active Save states sub-view. Unhides the target
// sub-view BEFORE hiding the previous sub-view so the Save states category
// never momentarily empties and loses focus during a sub-view switch.
inline void ApplySavestateSubViewVisibility(Menu& menu, bool hasSavestates,
                                            SavestateSubView subView) {
    static constexpr std::array<const char*, 6> kManualKeys{
        "savestate_slot_0", "savestate_slot_1", "savestate_slot_2",
        "savestate_slot_3", "savestate_slot_4", "savestate_shortcuts",
    };
    static constexpr std::array<const char*, 4> kRewindKeys{
        "savestate_rewind_strip", "autosave_interval_sec", "autosave_max_keep",
        "autosave_toast",
    };
    if (!hasSavestates) {
        for (const char* key : kManualKeys) (void)menu.SetRowHidden(key, true);
        for (const char* key : kRewindKeys) (void)menu.SetRowHidden(key, true);
        return;
    }
    if (subView == SavestateSubView::Manual) {
        for (const char* key : kManualKeys) (void)menu.SetRowHidden(key, false);
        for (const char* key : kRewindKeys) (void)menu.SetRowHidden(key, true);
    } else {
        for (const char* key : kRewindKeys) (void)menu.SetRowHidden(key, false);
        for (const char* key : kManualKeys) (void)menu.SetRowHidden(key, true);
    }
}

// Profile flags governing the clean Switch-native Settings tab & sub-page layout.
// Shared between MakeRows() and unit tests so row counts and zero-overflow
// guarantees are verified directly against production placement logic.
struct StandardPlacementProfile {
    bool Native60Hz = false;
    bool SingleScreen = false;
    bool HasLowerHud = false;
    bool HasHudOverlay = false;
    bool HasNativeOverlay = false;
    bool HasCornerMinimapCrop = false;
    bool BottomScreenCenteredOverlay = false;
    bool ShowDistanceFogSetting = true;
    bool RightStickTurnsCamera = false;
    bool ShowMotionSettings = true;
    bool HasRumble = false;
    bool ShowSystemMii = false;
    bool HasSwitchMiiEditor = false;
    bool HasSwitchUpdater = false;
    bool HasMultiLanguage = false;
    bool HasCodePatch = false;
    size_t GatewayCheatCount = 0U;
    bool GatewayCheatMismatch = false;
};

[[nodiscard]] inline std::vector<RowPlacement> BuildStandardRowPlacements(
    const StandardPlacementProfile& p, std::vector<TitleRowPlacement>& titleRows) {
    std::vector<RowPlacement> placements;
    const auto pushTitleRowsForCategory = [&](std::string_view category) {
        PushTitleRowsForCategory(titleRows, category, placements);
    };
    TitleRowPlacement* titleHudMode = nullptr;
    for (auto& entry : titleRows) {
        if (!entry.Placed && entry.Category == "Display" && entry.Key == "hud_mode") {
            titleHudMode = &entry;
            break;
        }
    }
    const bool titleProvidesHudMode = (titleHudMode != nullptr);

    // --- Display (5-6 top-level rows + Graphics & HUD sub-pages, zero scrollbar) ---
    if (!p.Native60Hz) {
        placements.push_back({"fps60", "Display", "Choose between 60 FPS and original 30 FPS (next start)"});
    }
    placements.push_back({"subpage_graphics", "Display",
                          "Anti-aliasing, remaster grading, bloom, AO, 2D upscale, and fog"});
    placements.push_back({"hd_textures", "Display", ""});
    placements.push_back({"subpage_hud", "Display",
                          "HUD visibility, size, relocation, and bottom-screen layout"});
    // Place title-provided `hud_mode` inside Display -> HUD so HUD settings stay unified.
    if (titleProvidesHudMode) {
        titleHudMode->Placed = true;
    }
    pushTitleRowsForCategory("Display");
    placements.push_back({"fps_counter", "Display", "Show the FPS counter in a bottom corner"});

    // --- Display > Graphics sub-page (6-7 rows, 100% individually customisable, zero scrollbar) ---
    placements.push_back({"fxaa", "Display", "Smooth jagged 3D edges with fast anti-aliasing", "graphics"});
    placements.push_back({"deko3d_msaa", "Display",
                          "Hardware MSAA smooths 3D edges without blurring textures", "graphics"});
    placements.push_back({"post_grade", "Display", "Sharper, richer filmic 3D image", "graphics"});
    placements.push_back({"post_bloom", "Display", "Soft glow on bright 3D light (with Remaster grading)", "graphics"});
    placements.push_back({"post_ao", "Display", "Contact shadows in 3D corners (with Remaster grading)", "graphics"});
    placements.push_back({"ui_upscale", "Display", "Sharpen 2D menus, text, and HUD artwork", "graphics"});
    if (p.ShowDistanceFogSetting) {
        placements.push_back({"distance_fog", "Display", "Adjust in-game 3D distance fog intensity", "graphics"});
    }

    // --- Display > HUD sub-page (1-4 rows, zero scrollbar) ---
    if (titleProvidesHudMode) {
        placements.push_back({titleHudMode->Key, "Display", titleHudMode->Description, "hud"});
    } else {
        placements.push_back({"hide_hud", "Display",
                              p.SingleScreen ? "Show course and world map HUD during gameplay"
                                             : "Show in-game HUD during gameplay",
                              "hud"});
    }
    if (p.SingleScreen || p.HasHudOverlay) {
        placements.push_back({"hud_scale", "Display", "Adjust on-screen HUD size", "hud"});
    }
    if (p.HasHudOverlay) {
        placements.push_back({"hud_overlay", "Display", "Relocate lower-screen HUD elements onto the main screen",
                              "hud"});
    }
    const bool nativeMapOnly = p.HasNativeOverlay && !p.HasCornerMinimapCrop;
    if (!nativeMapOnly && (p.Native60Hz || (!p.SingleScreen && p.BottomScreenCenteredOverlay))) {
        placements.push_back({"bottom_screen_style", "Display",
                              p.HasLowerHud ? "Choose between modal map or corner minimap"
                                            : "Choose how the lower screen is shown",
                              "hud"});
    }

    // --- Appearance (opt-in per title; hidden automatically when empty) ---
    pushTitleRowsForCategory("Appearance");

    // --- Controls (4-6 top-level rows + Sticks sub-page, zero scrollbar) ---
    placements.push_back({"button_mapping", "Controls", "Customise controller button layout"});
    if (p.HasRumble) {
        placements.push_back({"rumble", "Controls", "Controller vibration strength"});
    }
    pushTitleRowsForCategory("Controls");
    if (p.SingleScreen) {
        placements.push_back({"button_hints", "Controls", "Show Switch button icons on HUD shortcuts"});
    }
    placements.push_back({"menu_combo", "Controls", "Button combo held 0.5s to open this menu"});
    placements.push_back({"subpage_controls_tuning", "Controls", "Left and right stick deadzones"});

    // --- Controls > Sticks sub-page (2 rows, zero scrollbar) ---
    placements.push_back({"left_stick_deadzone", "Controls", "Adjust left stick inner deadzone", "controls_tuning"});
    placements.push_back({"right_stick_deadzone", "Controls", "Adjust right stick inner deadzone", "controls_tuning"});

    // --- Camera (4-6 rows, zero scrollbar; gyro sub-rows hide when motion is Off) ---
    if (p.SingleScreen) {
        placements.push_back({"camera_zoom", "Camera", "Adjust how far back the camera sits"});
        placements.push_back({"invert_camera", "Camera", "Flip the right-stick camera axes"});
    }
    if (ShowRightStickAimInvertRows(p.RightStickTurnsCamera, p.ShowMotionSettings)) {
        placements.push_back({"invert_aim", "Camera", "Flip the right-stick aiming axes"});
    }
    if (p.ShowMotionSettings) {
        placements.push_back({"motion_controls", "Camera", "Use motion controls for aiming"});
        placements.push_back({"gyro_sensitivity", "Camera", "Adjust motion aiming speed"});
        placements.push_back({"invert_gyro", "Camera", "Flip the motion aiming axes"});
    }
    pushTitleRowsForCategory("Camera");

    // --- Audio (3 rows, zero scrollbar) ---
    placements.push_back({"audio_volume", "Audio", "Adjust overall volume"});
    placements.push_back({"audio_music_volume", "Audio", "Adjust background music volume"});
    placements.push_back({"audio_sfx_volume", "Audio", "Adjust sound effects volume"});
    pushTitleRowsForCategory("Audio");

    // --- Cheats (opt-in per title / user Gateway .txt; may scroll if unbounded) ---
    pushTitleRowsForCategory("Cheats");
    for (size_t idx = 0U; idx < p.GatewayCheatCount; ++idx) {
        placements.push_back({"gw_cheat_" + std::to_string(idx), "Cheats", ""});
    }
    if (p.GatewayCheatCount == 0U && p.GatewayCheatMismatch) {
        placements.push_back({"gw_cheat_mismatch", "Cheats", ""});
    }

    // --- Save states (Manual = 6 rows, Rewind = Filmstrip + 3 control rows; zero scrollbar) ---
    for (int s = 0; s < 5; ++s) {
        placements.push_back({"savestate_slot_" + std::to_string(s), "Save states", ""});
    }
    placements.push_back({"savestate_shortcuts", "Save states",
                          "Hold L3 + L to overwrite Quick slot, L3 + R to load Quick slot"});
    placements.push_back({"savestate_rewind_strip", "Save states", ""});
    placements.push_back({"autosave_interval_sec", "Save states",
                          "How often to capture rewind snapshots"});
    placements.push_back({"autosave_max_keep", "Save states",
                          "Number of rewind snapshots to keep"});
    placements.push_back({"autosave_toast", "Save states",
                          "Show a brief notice when auto-saving"});

    // --- System (2-5 top-level rows + Updates sub-page, zero scrollbar) ---
    if (p.HasMultiLanguage) {
        placements.push_back({"language", "System", "Game language (applies on next launch)"});
    }
    if (p.HasCodePatch) {
        placements.push_back({"code_patch_enabled", "System",
                              "Use installed code patch (requires restart)"});
    }
    if (p.ShowSystemMii) {
        placements.push_back({"mii", "System", ""});
        if (p.HasSwitchMiiEditor) {
            placements.push_back({"edit_miis", "System", "Create or edit Miis in the Switch Mii Editor"});
        }
    }
    if (p.HasSwitchUpdater) {
        placements.push_back({"subpage_updates", "System",
                              "Check for updates, auto-check on launch, and update channel"});
        // --- System > Updates sub-page (3-4 rows, zero scrollbar) ---
        placements.push_back({"check_updates", "System", "Download and install updates on your Switch", "updates"});
        placements.push_back({"auto_update_check", "System",
                              "Silently check for updates when the game launches", "updates"});
        placements.push_back({"update_channel", "System", "Receiving stable releases", "updates"});
        placements.push_back({"update_version", "System",
                              "Choose a specific version or follow the active channel", "updates"});
    }
    pushTitleRowsForCategory("System");
    placements.push_back({"reset_all_settings", "System",
                          "Reset every setting across all tabs to defaults"});

    // Preserve any additional custom non-empty categories registered by a title
    // before sweeping unplaced power-user/developer rows into hidden Advanced.
    PushRemainingCustomTitleCategories(titleRows, placements);
    return placements;
}

// Shared layout proportions for the two-pane Settings card (720p handheld and
// 1080p docked). Tabbed mode locks to a steady full-height 8-slot card (~82.4%
// of viewport height) independent of active tab row count so the menu never
// shrinks or feels squat when switching tabs or drilling into sub-pages.
struct MenuLayoutMetrics {
    static constexpr size_t kMinTabbedSlots = 8U;
    static constexpr size_t kMaxVisibleSlots = 8U;

    size_t SlotCount = kMaxVisibleSlots;
    float PanelWidth = 0.0F;
    float PanelHeight = 0.0F;
    float SidebarWidth = 0.0F;
    float HeaderHeight = 0.0F;
    float BottomBandHeight = 0.0F;
    float ListPadY = 0.0F;
    float RowStep = 0.0F;
    float RowGap = 0.0F;
    float RowHeight = 0.0F;
    bool Scrollable = false;
    bool ShowScrollbar = false;
    bool ShowHeaderCounter = false;
};

[[nodiscard]] inline MenuLayoutMetrics ComputeMenuLayoutMetrics(
    float width, float height, bool hasTabs, size_t maxCategoryRows,
    size_t activeTabRows) noexcept {
    (void)maxCategoryRows;
    MenuLayoutMetrics m{};
    m.SlotCount = hasTabs
                      ? MenuLayoutMetrics::kMaxVisibleSlots
                      : std::min<size_t>(std::max<size_t>(1U, activeTabRows),
                                         MenuLayoutMetrics::kMaxVisibleSlots);
    m.PanelWidth = std::round(std::min(width * (hasTabs ? 0.80F : 0.66F),
                                       height * (hasTabs ? 1.42F : 1.18F)));
    m.SidebarWidth = hasTabs ? std::round(m.PanelWidth * 0.255F) : 0.0F;
    m.HeaderHeight = std::round(height * 0.085F);
    m.BottomBandHeight = std::round(height * 0.128F);
    m.ListPadY = std::round(height * 0.017F);
    const float maxPanelH = std::round(height * 0.860F);
    const float availRowsH =
        std::max(120.0F, maxPanelH - m.HeaderHeight - m.BottomBandHeight - m.ListPadY * 2.0F);
    const float idealRowStep = std::round(height * 0.072F);
    m.RowStep = std::floor(std::min(idealRowStep, availRowsH / static_cast<float>(m.SlotCount)));
    m.RowGap = std::max(3.0F, std::round(m.RowStep * 0.095F));
    m.RowHeight = std::max(24.0F, m.RowStep - m.RowGap);
    m.PanelHeight = m.HeaderHeight + m.ListPadY * 2.0F +
                    static_cast<float>(m.SlotCount) * m.RowStep + m.BottomBandHeight;
    m.Scrollable = activeTabRows > m.SlotCount;
    m.ShowScrollbar = m.Scrollable;
    m.ShowHeaderCounter = m.Scrollable;
    return m;
}

// Pure geometry for the Nintendo Switch Online-style Rewind Snapshot Filmstrip
// sub-view inside Save states -> Rewind. Shared between production rendering
// and host unit tests so 720p & 1080p zero-overflow guarantees are exact.
struct RewindFilmstripLayout {
    float ViewportTop = 0.0F;
    float ViewportBottom = 0.0F;
    float HeroTop = 0.0F;
    float HeroBottom = 0.0F;
    float HeroCenterX = 0.0F;
    float HeroCardX = 0.0F;
    float HeroCardY = 0.0F;
    float HeroCardW = 0.0F;
    float HeroCardH = 0.0F;
    float SideCardW = 0.0F;
    float SideCardH = 0.0F;
    float CardPitch = 0.0F;
    float CaptionY = 0.0F;
    float CaptionHeight = 0.0F;
    float DividerY = 0.0F;
    std::array<float, 3> ControlRowY{};
    float ControlRowHeight = 0.0F;
    bool FitsWithoutOverflow = false;
};

[[nodiscard]] inline RewindFilmstripLayout ComputeRewindFilmstripLayout(
    float rowLeft, float rowRight, float rowsTop,
    const MenuLayoutMetrics& metrics, float screenHeight) noexcept {
    RewindFilmstripLayout L{};
    const float viewportH = static_cast<float>(metrics.SlotCount) * metrics.RowStep;
    const float innerW = std::max(240.0F, rowRight - rowLeft);
    L.ViewportTop = rowsTop;
    L.ViewportBottom = rowsTop + viewportH;

    // Anchor the 3 compact control rows cleanly at the bottom of the viewport
    // while keeping the 16:9 hero filmstrip generous at both 720p and 1080p.
    L.ControlRowHeight = std::max(32.0F, std::round(metrics.RowHeight * 0.84F));
    const float ctrlStep = std::max(L.ControlRowHeight + 4.0F, std::round(metrics.RowStep * 0.84F));
    const float controlsBlockH = ctrlStep * 2.0F + L.ControlRowHeight;
    L.ControlRowY[0] = std::round(L.ViewportBottom - controlsBlockH);
    L.ControlRowY[1] = std::round(L.ControlRowY[0] + ctrlStep);
    L.ControlRowY[2] = std::round(L.ControlRowY[1] + ctrlStep);

    const float stripBottomGap = std::max(8.0F, std::round(screenHeight * 0.012F));
    L.DividerY = std::round(L.ControlRowY[0] - stripBottomGap * 0.50F);
    L.HeroTop = rowsTop;
    L.HeroBottom = std::round(L.ControlRowY[0] - stripBottomGap);

    const float heroH = std::max(80.0F, L.HeroBottom - L.HeroTop);
    const float topPad = std::max(2.0F, std::round(heroH * 0.025F));
    L.CaptionHeight = std::max(20.0F, std::round(screenHeight * 0.032F));
    const float cardGapToCaption = std::max(4.0F, std::round(screenHeight * 0.007F));
    const float availCardH = std::max(64.0F, heroH - topPad - cardGapToCaption - L.CaptionHeight);
    const float maxCardW = std::floor(innerW * 0.44F);
    const float maxCardHFromW = std::floor(maxCardW * (9.0F / 16.0F));

    L.HeroCardH = std::floor(std::min(availCardH, maxCardHFromW));
    L.HeroCardW = std::round(L.HeroCardH * (16.0F / 9.0F));
    L.SideCardH = std::floor(L.HeroCardH * 0.76F);
    L.SideCardW = std::round(L.SideCardH * (16.0F / 9.0F));
    const float cardGap = std::max(14.0F, std::round(innerW * 0.026F));
    L.CardPitch = std::round(L.HeroCardW * 0.5F + L.SideCardW * 0.5F + cardGap);

    L.HeroCenterX = std::round((rowLeft + rowRight) * 0.5F);
    const float blockH = L.HeroCardH + cardGapToCaption + L.CaptionHeight;
    const float blockTop = std::round(L.HeroTop + std::max(0.0F, (heroH - blockH) * 0.5F));
    L.HeroCardX = std::round(L.HeroCenterX - L.HeroCardW * 0.5F);
    L.HeroCardY = blockTop;
    L.CaptionY = std::round(L.HeroCardY + L.HeroCardH + cardGapToCaption);

    L.FitsWithoutOverflow =
        (L.HeroCardH >= 96.0F) &&
        (L.HeroCardW >= 170.0F) &&
        (L.HeroCardY >= L.HeroTop) &&
        (L.CaptionY + L.CaptionHeight <= L.HeroBottom + 1.0F) &&
        (L.HeroBottom <= L.ControlRowY[0]) &&
        (L.ControlRowY[2] + L.ControlRowHeight <= L.ViewportBottom + 1.0F);
    return L;
}

} // namespace Sm3dlNativeGame::SettingsMenu
