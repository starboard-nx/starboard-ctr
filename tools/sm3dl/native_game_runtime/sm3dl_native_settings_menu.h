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

    [[nodiscard]] bool CanReset() const noexcept { return Resettable && Values.size() > 1U; }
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
    ResetTab,
    ResetAll,
    OverwriteSavestate,
    DeleteSavestate,
    CopyQuickToSlot,
};

// Reusable centered modal confirmation state machine (shared across Reset row,
// Reset all settings, Overwrite save slot, and Delete save slot). Focus always
// starts on Cancel (0) so accidental presses never lose data or settings.
struct ConfirmModalState {
    enum class Action : uint8_t { Pending, Cancelled, Confirmed };

    ConfirmKind Kind = ConfirmKind::None;
    size_t TargetRowIndex = 0U;
    int TargetSlotIndex = -1;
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
              size_t rowIndex = 0U, int slotIndex = -1) {
        Kind = kind;
        TargetRowIndex = rowIndex;
        TargetSlotIndex = slotIndex;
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

enum class FocusPane : uint8_t { Categories, Settings };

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
        switch (mShortcutCombo) {
        case ShortcutCombo::L3R3:      return buttons.L3 && buttons.R3;
        case ShortcutCombo::LRPlus:    return buttons.L && buttons.R && buttons.Plus;
        case ShortcutCombo::LRMinus:   return buttons.L && buttons.R && buttons.Minus;
        case ShortcutCombo::ZlZrMinus: return buttons.ZL && buttons.ZR && buttons.Minus;
        }
        return buttons.L3 && buttons.R3;
    }
    [[nodiscard]] bool AnyComboButtonHeld(const Buttons& buttons) const noexcept {
        switch (mShortcutCombo) {
        case ShortcutCombo::L3R3:      return buttons.L3 || buttons.R3;
        case ShortcutCombo::LRPlus:    return buttons.L || buttons.R || buttons.Plus;
        case ShortcutCombo::LRMinus:   return buttons.L || buttons.R || buttons.Minus;
        case ShortcutCombo::ZlZrMinus: return buttons.ZL || buttons.ZR || buttons.Minus;
        }
        return buttons.L3 || buttons.R3;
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
            if (mOpen) {
                mFocusPane = HasCategories() ? FocusPane::Categories : FocusPane::Settings;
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
                if (row.Values.size() > 1U) {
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
                if (!row.Values.empty() && !row.IsSlider) {
                    row.Current = (row.Current + 1) % static_cast<int>(row.Values.size());
                    mTouched |= RowBits(row);
                    change = Change{mSelected, row.Current};
                }
            } else if (buttons.B && !mPrevious.B) {
                if (HasCategories()) {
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
    void SelectCategory(size_t index) noexcept {
        if (mCategories.empty()) return;
        mActiveCategory = index % mCategories.size();
        mSelected = FirstListedInActiveCategory();
    }
    [[nodiscard]] bool ListedInCategory(size_t index, size_t categoryIndex) const noexcept {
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
    // The row is drawn and can be selected in the active category.
    [[nodiscard]] bool Listed(size_t index) const noexcept {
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
            if (mSelected >= mRows.size() || !Listed(mSelected)) {
                mSelected = FirstListedInActiveCategory();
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
        if (!row.CanReset()) return std::nullopt;
        const int target = std::clamp(row.DefaultValue, 0, static_cast<int>(row.Values.size()) - 1);
        if (row.Current == target && !forceEmit) return std::nullopt;
        row.Current = target;
        mTouched |= RowBits(row);
        return Change{rowIndex, row.Current};
    }

    // True when at least one visible row in the active category is resettable.
    [[nodiscard]] bool HasResettableInActiveCategory() const noexcept {
        for (size_t i = 0U; i < mRows.size(); ++i) {
            if (Listed(i) && mRows[i].CanReset()) return true;
        }
        return false;
    }

    // Resets every visible resettable row in `categoryIndex` to its default.
    [[nodiscard]] std::vector<Change> ResetCategory(size_t categoryIndex) {
        std::vector<Change> changes;
        for (size_t i = 0U; i < mRows.size(); ++i) {
            if (!ListedInCategory(i, categoryIndex) || !mRows[i].CanReset()) continue;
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

    // Resets every visible resettable row across all categories to its default.
    [[nodiscard]] std::vector<Change> ResetAllVisible() {
        std::vector<Change> changes;
        for (size_t i = 0U; i < mRows.size(); ++i) {
            if (mRows[i].Hidden || !mRows[i].CanReset()) continue;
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
            if (row.Hidden || row.Category.empty()) continue;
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
};

struct TitleRowPlacement {
    std::string Key;
    std::string Category;
    std::string Description;
    bool Placed = false;
};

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

} // namespace Sm3dlNativeGame::SettingsMenu
