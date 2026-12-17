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
    bool Key = false; // desktop key that opens and closes at once
    bool L = false;   // unused (kept for source compatibility)
    bool R = false;   // unused (kept for source compatibility)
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

    Menu() = default;
    explicit Menu(std::vector<Row> rows) : mRows(std::move(rows)) {
        RebuildCategories();
        mSelected = FirstListedInActiveCategory();
        mFocusPane = HasCategories() ? FocusPane::Categories : FocusPane::Settings;
    }

    // One sample of the buttons; `seconds` since the previous sample.
    // Returns the change this sample made, if any.
    std::optional<Change> Update(const Buttons& buttons, double seconds) {
        std::optional<Change> change;
        const bool combo = buttons.L3 && buttons.R3;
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
                mReleaseWait = buttons.A || buttons.B || (buttons.L3 && buttons.R3);
                mMoveDirection = 0;
                mAdjustDirection = 0;
            }
            mPrevious = buttons;
            return change;
        }
        // After closing, the game gets no input until the buttons that act
        // in the menu are up: the B that closed it must not reach the game.
        if (!mOpen && mReleaseWait && !buttons.A && !buttons.B && !(buttons.L3 && buttons.R3)) {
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
            if (direction != 0 || adjustDir == 0 || adjustDir != mAdjustDirection) {
                mAdjustSeconds = 0.0;
                mAdjustRepeats = 0;
                adjust = direction == 0 && adjustDir != 0;
            } else {
                mAdjustSeconds += seconds;
                const double due = kRepeatDelay + kRepeatPeriod * mAdjustRepeats;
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
                    const int maxIndex = static_cast<int>(row.Values.size()) - 1;
                    const int next = row.Current + adjustDir < 0
                                         ? 0
                                         : (row.Current + adjustDir > maxIndex ? maxIndex : row.Current + adjustDir);
                    if (next != row.Current) {
                        row.Current = next;
                        mTouched |= RowBits(row);
                        change = Change{mSelected, row.Current};
                    }
                }
            } else if (buttons.A && !mPrevious.A) {
                Row& row = mRows[mSelected];
                if (!row.Values.empty()) {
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
    if (spec.Options.empty()) {
        const bool configuredOn = savedText.has_value() && (savedText->empty() || (*savedText)[0] != '0');
        row.Values = {
            Value{"off", std::nullopt, 0U, 0U},
            Value{"on", std::string("1"), 0U, 0U},
        };
        row.Configured = row.Current = configuredOn ? 1 : 0;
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
    int value = 0;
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

} // namespace Sm3dlNativeGame::SettingsMenu
