// Tests of the in-game settings menu's state machine
// (sm3dl_native_settings_menu.h): opening with the held combination, moving,
// changing a value, the comparison-cycle bits and the file action, closing.
#include "ctr_single_screen_layout.h"
#include "sm3dl_native_settings_menu.h"
#include "starboard_async_file_writer.h"
#include "starboard_cjk_font_policy.h"
#include "starboard_title_hooks.h"
#include "starboard_ui_i18n.h"
#include "../../../runtime/three_ds_recomp/include/fast/backends/gfx_deko3d.h"
#include "../../../runtime/three_ds_recomp/include/fast/backends/pica_ab_cycle.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <utility>

using namespace Sm3dlNativeGame::SettingsMenu;

namespace {
int gFailures = 0;
void Require(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++gFailures;
    }
}

constexpr uint32_t kShaderBit = 1U << 0;
constexpr uint32_t kClipBit = 1U << 1;
constexpr uint32_t kTightBit = 1U << 5;

Menu MakeMenu() {
    std::vector<Row> rows;
    rows.push_back(Row{"fps_counter", "Show pictures per second", "fps_counter", Applies::Now,
                       {{"off", std::nullopt, 0}, {"on", std::string("1"), 0}}, 0, 0});
    // Configured on (the staged state): value 1.
    rows.push_back(Row{"shader_fast", "Fast shaders", "shader_fast", Applies::Now,
                       {{"off", std::string("0"), 0}, {"on", std::string("1"), kShaderBit}}, 1, 1});
    // Clip configured 1 (no file): off / on / tight.
    rows.push_back(Row{"single_screen_clip", "Clip", "single_screen_clip", Applies::Now,
                       {{"off", std::string("0"), 0},
                        {"on", std::nullopt, kClipBit},
                        {"tight", std::string("2"), kClipBit | kTightBit}},
                       1, 1});
    rows.push_back(Row{"fps60", "60 pictures per second", "fps60", Applies::NextStart,
                       {{"off", std::nullopt, 0}, {"on", std::string("1"), 0}}, 1, 1});
    return Menu(std::move(rows));
}

void Step(Menu& menu, Buttons buttons, std::optional<Change>* change = nullptr) {
    auto result = menu.Update(buttons, 1.0 / 30.0);
    if (change != nullptr) *change = result;
}
} // namespace

int main() {
    {
        // A title toggle that is on by default: an Off/On row (the switch
        // pill, not a selector), on with no file, "0" when turned off.
        {
            // A title may present a category under its own name, note and icon.
            static constexpr std::array<float, 6> kTriangle{-1.0F, 1.0F, 0.0F, -1.0F, 1.0F, 1.0F};
            static constexpr std::array<StarboardCtr::TitleIconPath, 1> kIcon{{{kTriangle, true, false}}};
            static constexpr std::array<StarboardCtr::TitleSettingCategoryStyle, 2> kStyles{{
                {"Appearance", "Hero", "Choose the hero's colours", kIcon},
                {"Audio", "", "", {}},
            }};
            StarboardCtr::TitleSettingsProvider styled{};
            Require(StarboardCtr::TitleSettingCategoryLabel(styled, "Appearance") == "Appearance" &&
                        StarboardCtr::FindTitleSettingCategoryStyle(styled, "Appearance") == nullptr,
                    "without styles a category keeps its name");
            styled.CategoryStyles = kStyles;
            const auto* style = StarboardCtr::FindTitleSettingCategoryStyle(styled, "Appearance");
            Require(style != nullptr && style->Icon.size() == 1U && style->Icon[0].Closed &&
                        style->Icon[0].Points.size() == 6U,
                    "a styled category carries its icon paths");
            Require(StarboardCtr::TitleSettingCategoryLabel(styled, "Appearance") == "Hero" &&
                        StarboardCtr::TitleSettingCategoryNote(styled, "Appearance", "host") ==
                            "Choose the hero's colours",
                    "a styled category goes by the title's name and note");
            Require(StarboardCtr::TitleSettingCategoryLabel(styled, "Audio") == "Audio" &&
                        StarboardCtr::TitleSettingCategoryNote(styled, "Audio", "host") == "host" &&
                        StarboardCtr::TitleSettingCategoryLabel(styled, "Display") == "Display" &&
                        StarboardCtr::FindTitleSettingCategoryStyle(styled, "") == nullptr,
                    "empty fields and other categories keep the host's");
        }
        static constexpr std::array<StarboardCtr::TitleSettingRowSpec, 1> kDefaultOnRows{{
            {"corner_map", "corner_map", "TEST_CORNER_MAP", "Corner map", "Map in a corner", {}, "Display", true},
        }};
        const Row fresh = BuildTitleSettingRow(kDefaultOnRows[0], std::nullopt);
        Require(fresh.Values.size() == 2U && fresh.Values[0].Name == "off" && fresh.Values[1].Name == "on",
                "a default-on title toggle is an off/on row");
        Require(fresh.Current == 1 && fresh.Configured == 1 && fresh.DefaultValue == 1 && fresh.Resettable,
                "with no file it is on, and reset puts it back on");
        Require(!fresh.Values[1].FileText.has_value() && fresh.Values[0].FileText == std::string("0"),
                "on removes the file, off writes 0");
        Require(BuildTitleSettingRow(kDefaultOnRows[0], std::string("0")).Current == 0 &&
                    BuildTitleSettingRow(kDefaultOnRows[0], std::string("off\n")).Current == 0 &&
                    BuildTitleSettingRow(kDefaultOnRows[0], std::string("1")).Current == 1 &&
                    BuildTitleSettingRow(kDefaultOnRows[0], std::string("")).Current == 1,
                "a stored 0 or off turns it off, anything else leaves it on");
        const StarboardCtr::TitleSettingRowSpec plain{"flag", "flag", "TEST_FLAG", "Flag", "A flag", {}, "Display"};
        Require(!plain.DefaultOn && BuildTitleSettingRow(plain, std::nullopt).Current == 0 &&
                    BuildTitleSettingRow(plain, std::nullopt).DefaultValue == 0,
                "a plain title toggle stays off by default");
        static constexpr std::array<StarboardCtr::TitleSettingOption, 5> kCenteredOpts{{
            {"Very close", std::string_view("very_close")},
            {"Close", std::string_view("close")},
            {"Normal", std::nullopt},
            {"Far", std::string_view("far")},
            {"Very far", std::string_view("very_far")},
        }};
        const StarboardCtr::TitleSettingRowSpec centered{
            "cam_dist", "cam_dist", "TEST_CAM_DIST", "Camera distance", "Adjust zoom", kCenteredOpts, "Camera"};
        const Row centeredFresh = BuildTitleSettingRow(centered, std::nullopt);
        Require(centeredFresh.Current == 2 && centeredFresh.Configured == 2 && centeredFresh.DefaultValue == 2,
                "option list with nullopt FileValue at index 2 defaults to index 2");
        Require(BuildTitleSettingRow(centered, std::string("close")).Current == 1 &&
                    BuildTitleSettingRow(centered, std::string("very_far")).Current == 4 &&
                    BuildTitleSettingRow(centered, std::string("very_close")).Current == 0,
                "saved string FileValues map cleanly across reordered options");

        // A value set from outside the menu's own controls.
        std::vector<Row> rows;
        rows.push_back(fresh);
        Menu m(std::move(rows));
        Require(!m.SetRowValue("corner_map", 1).has_value(), "setting the value a row already has is no change");
        Require(!m.SetRowValue("corner_map", 2).has_value() && !m.SetRowValue("corner_map", -1).has_value() &&
                    !m.SetRowValue("no_such_row", 0).has_value(),
                "a value out of range or an unknown key is refused");
        const auto change = m.SetRowValue("corner_map", 0);
        Require(change.has_value() && change->RowIndex == 0U && change->Value == 0 &&
                    m.Find("corner_map")->Current == 0 && m.FileText(0U) == std::string("0"),
                "a new value is taken and reported as a change with its file text");
    }
    Menu menu = MakeMenu();
    Buttons none;
    Buttons both;
    both.L3 = both.R3 = true;

    // A short press of both does nothing; half a second opens.
    for (int i = 0; i < 10; ++i) Step(menu, both);
    Require(!menu.Open(), "a third of a second does not open");
    Step(menu, none);
    for (int i = 0; i < 14; ++i) Step(menu, both);
    Require(!menu.Open(), "14 samples (0.47 s) do not open");
    Step(menu, both);
    Require(menu.Open(), "15 samples (0.5 s) open");
    // Holding on does not close it again.
    for (int i = 0; i < 40; ++i) Step(menu, both);
    Require(menu.Open(), "held on: stays open");
    Step(menu, none);

    // Moving: down twice, up once.
    Buttons down;
    down.Down = true;
    Buttons up;
    up.Up = true;
    Step(menu, down);
    Step(menu, down); // held: no second move
    Require(menu.Selected() == 1U, "held down moves once");
    Step(menu, none);
    Step(menu, down);
    Step(menu, none);
    Require(menu.Selected() == 2U, "second press moves again");
    Step(menu, up);
    Step(menu, none);
    Require(menu.Selected() == 1U, "up moves back");
    Step(menu, up);
    Step(menu, none);
    Step(menu, up);
    Step(menu, none);
    Require(menu.Selected() == 3U, "up from the first row wraps to the last");
    Step(menu, down);
    Step(menu, none);
    Step(menu, down);
    Step(menu, none);
    Require(menu.Selected() == 1U, "down wraps to the first row");

    // A on "Fast shaders" (configured on): off, the bit turns, file "0".
    Buttons a;
    a.A = true;
    std::optional<Change> change;
    Step(menu, a, &change);
    Require(change.has_value() && change->RowIndex == 1U && change->Value == 0, "A changes the row");
    Require(menu.MenuBits() == kShaderBit, "shader bit turned");
    Require(menu.TouchedBits() == kShaderBit, "shader bit touched");
    Require(menu.FileText(1U).has_value() && *menu.FileText(1U) == "0", "file says 0");
    Step(menu, a, &change);
    Require(!change.has_value(), "held A changes once");
    Step(menu, none);
    Step(menu, a, &change);
    Step(menu, none);
    Require(change.has_value() && change->Value == 1, "A again: on");
    Require(menu.MenuBits() == 0U, "back to configured: no bit");
    Require(menu.TouchedBits() == kShaderBit, "touched stays");

    // Clip: on -> tight -> off -> on.
    Step(menu, down);
    Step(menu, none);
    Step(menu, a, &change);
    Step(menu, none);
    Require(menu.MenuBits() == kTightBit, "clip tight: only the tight bit turns");
    Require(menu.FileText(2U).has_value() && *menu.FileText(2U) == "2", "tight writes 2");
    Step(menu, a, &change);
    Step(menu, none);
    Require(menu.MenuBits() == kClipBit, "clip off: the clip bit turns");
    Step(menu, a, &change);
    Step(menu, none);
    Require(menu.MenuBits() == 0U && !menu.FileText(2U).has_value(), "clip on: file deleted");

    // A next-start row: changes the value and the file, no bit.
    Step(menu, down);
    Step(menu, none);
    Step(menu, a, &change);
    Step(menu, none);
    Require(change.has_value() && change->RowIndex == 3U && change->Value == 0, "fps60 off");
    Require(!menu.FileText(3U).has_value(), "fps60 off deletes the file");
    Require(menu.MenuBits() == 0U, "next-start row has no bit");

    // A direction held on: one step at once, the next after 0.4 s, then one
    // every 0.1 s (samples of 1/30 s: the 12th held sample, then every 3rd).
    {
        Menu held = MakeMenu();
        Buttons open;
        open.Key = true;
        Step(held, open);
        Step(held, none);
        Require(held.Selected() == 0U, "repeat test starts on the first row");
        for (int i = 0; i < 12; ++i) Step(held, down);
        Require(held.Selected() == 1U, "held down for 0.37 s: one step");
        Step(held, down);
        Require(held.Selected() == 2U, "held down for 0.4 s: second step");
        Step(held, down);
        Step(held, down);
        Require(held.Selected() == 2U, "no step between repeats");
        Step(held, down);
        Require(held.Selected() == 3U, "0.1 s later: third step");
        // A pressed while a direction is held does nothing.
        Buttons downA = down;
        downA.A = true;
        std::optional<Change> none_;
        Step(held, downA, &none_);
        Require(!none_.has_value(), "A waits while a direction is held");
        Step(held, none);
        // Changing direction steps at once.
        Step(held, up);
        Require(held.Selected() == 2U, "up after down steps at once");
        Step(held, none);
    }

    // B closes; buttons do nothing while closed. The menu keeps the pad
    // until that B is up, so the game does not get the press.
    Buttons b;
    b.B = true;
    Require(menu.HoldsInput(), "open: the menu holds the pad");
    Step(menu, b);
    Require(!menu.Open(), "B closes");
    Require(menu.HoldsInput(), "B still down after closing: the menu still holds the pad");
    Step(menu, b);
    Require(menu.HoldsInput(), "B held on: still held");
    Step(menu, none);
    Require(!menu.HoldsInput(), "B up: the game gets the pad back");
    Step(menu, a, &change);
    Step(menu, none);
    Require(!change.has_value(), "A does nothing while closed");

    // The desktop key opens and closes at once, without holding the pad once
    // no menu action button is down.
    Buttons key;
    key.Key = true;
    Step(menu, key);
    Step(menu, none);
    Require(menu.Open(), "key opens");
    Step(menu, key);
    Require(!menu.Open() && !menu.HoldsInput(), "key closes without holding pad when A/B/sticks are up");
    Step(menu, none);

    // Opening with L3+R3 while a direction is already held (walking in-game)
    // does not jump off the selected row on the first frame after opening.
    {
        Menu walking = MakeMenu();
        Buttons bothDown = both;
        bothDown.Down = true;
        for (int i = 0; i < 15; ++i) Step(walking, bothDown);
        Require(walking.Open() && walking.Selected() == 0U, "opened while holding down starts on row 0");
        Buttons justDown = down;
        Step(walking, justDown);
        Require(walking.Selected() == 0U, "direction held across open does not immediately step");
        Step(walking, none);
        Step(walking, down);
        Require(walking.Selected() == 1U, "fresh down press after release steps normally");
    }

    // The combination closes as it opens, and holds input until EVERY
    // constituent button of the combo is released (!AnyComboButtonHeld).
    for (int i = 0; i < 15; ++i) Step(menu, both);
    Require(menu.Open(), "combination opens again");
    Step(menu, none);
    for (int i = 0; i < 15; ++i) Step(menu, both);
    Require(!menu.Open(), "combination closes");
    Require(menu.HoldsInput(), "both sticks still down after closing: held");
    Buttons one;
    one.L3 = true;
    Step(menu, one);
    Require(menu.HoldsInput(), "one stick button still down after closing: still held");
    Step(menu, none);
    Require(!menu.HoldsInput(), "all combo buttons up: released");

    // A start override (the fast pack is missing): the row shows off, its
    // bit is turned and touched, nothing is reported as a change.
    {
        Menu started = MakeMenu();
        Require(started.OverrideAtStart("shader_fast", 0), "start override applied");
        Require(started.MenuBits() == kShaderBit && started.TouchedBits() == kShaderBit,
                "start override turns and touches the shader bit");
        Require(!started.OverrideAtStart("no_such_row", 0) && !started.OverrideAtStart("shader_fast", 5),
                "start override rejects an unknown row or value");
    }

    // Hidden rows are skipped when moving, and the first listed row is
    // selected at start.
    {
        std::vector<Row> rows;
        for (const char* key : {"a", "b", "c", "d"}) {
            rows.push_back(Row{key, key, key, Applies::Now, {{"off", std::nullopt, 0}, {"on", std::string("1"), 0}}, 0, 0});
        }
        rows[0].Hidden = true;
        rows[2].Hidden = true;
        Menu hidden(std::move(rows));
        Require(hidden.Selected() == 1U, "the first listed row is selected at start");
        Buttons open;
        open.Key = true;
        Step(hidden, open);
        Step(hidden, none);
        Step(hidden, down);
        Step(hidden, none);
        Require(hidden.Selected() == 3U, "down skips a hidden row");
        Step(hidden, down);
        Step(hidden, none);
        Require(hidden.Selected() == 1U, "down wraps past a hidden first row");
        Step(hidden, up);
        Step(hidden, none);
        Require(hidden.Selected() == 3U, "up wraps past hidden rows");
    }

    // Custom title hooks identity and SettingsMenuTheme defaults.
    {
        const auto savedHooks = StarboardCtr::GetTitleHooks();
        Require(savedHooks.Identity.UiProfile == "sm3dl", "default hook ui profile is sm3dl");
        Require(!savedHooks.MenuTheme.UseMarioFontIcons, "default theme stays game-agnostic (no MarioFont32 icons)");
        Require(!savedHooks.MenuTheme.UseGameTitleFont, "default theme uses crisp Switch system font");
        Require(!savedHooks.MenuTheme.PreferGameBodyFont, "default theme prefers Switch system body font");
        Require(!savedHooks.MenuTheme.BoldGameBodyFont, "default theme does not double-draw body font");
        Require(savedHooks.Cheats.Rows.empty() && savedHooks.Cheats.Update == nullptr,
                "default hooks have no hardcoded game cheats");

        auto custom = savedHooks;
        custom.Identity.Slug = "custom_title";
        custom.Identity.UiProfile = "custom_title";
        custom.Native60Hz = true;
        custom.MenuTheme.UseMarioFontIcons = false;
        custom.MenuTheme.PreferGameBodyFont = true;
        custom.MenuTheme.BoldGameBodyFont = false;
        custom.MenuTheme.Panel = StarboardCtr::PackRgba32(22, 54, 34, 246);
        StarboardCtr::SetTitleHooks(custom);
        Require(StarboardCtr::GetTitleHooks().Identity.UiProfile == "custom_title", "custom ui profile stored");
        Require(StarboardCtr::GetTitleHooks().Native60Hz, "custom Native60Hz stored");
        Require(!StarboardCtr::GetTitleHooks().MenuTheme.UseMarioFontIcons, "custom icon flag stored");
        Require(StarboardCtr::GetTitleHooks().MenuTheme.PreferGameBodyFont, "custom game body font flag stored");
        Require(StarboardCtr::GetTitleHooks().MenuTheme.Panel == StarboardCtr::PackRgba32(22, 54, 34, 246),
                "custom menu theme color round-trips");
        StarboardCtr::SetTitleHooks(savedHooks);
    }

    // Left/Right stepping on slider rows clamps at bounds, ignores A, repeats
    // when held, and ignores single-value action rows (such as Update game).
    {
        std::vector<Row> rows;
        rows.push_back(Row{"audio_volume", "Volume", "audio_volume", Applies::Now,
                           {{"off", std::string("0"), 0},
                            {"50%", std::string("50"), 0},
                            {"100%", std::nullopt, 0}},
                           2, 2});
        rows.back().IsSlider = true;
        rows.push_back(Row{"check_updates", "Update game", "", Applies::Now,
                           {{"update", std::nullopt, 0}}, 0, 0});
        Menu lr(std::move(rows));
        Buttons open;
        open.Key = true;
        Step(lr, open);
        Step(lr, none);

        Buttons left;
        left.Left = true;
        Buttons right;
        right.Right = true;
        std::optional<Change> ch;

        // Right at max bound is a no-op (clamps, does not wrap to off).
        Step(lr, right, &ch);
        Require(!ch.has_value() && lr.Rows()[0].Current == 2, "Right clamps slider at max value");
        Step(lr, none);

        // Pressing A on a slider row does not jump or wrap it.
        Step(lr, a, &ch);
        Require(!ch.has_value() && lr.Rows()[0].Current == 2, "A does not jump or wrap slider");
        Step(lr, none);

        // Left steps down one value at a time and clamps at 0.
        Step(lr, left, &ch);
        Require(ch.has_value() && ch->Value == 1 && lr.Rows()[0].Current == 1, "Left steps down from 100% to 50%");
        Step(lr, none);
        Step(lr, left, &ch);
        Require(ch.has_value() && ch->Value == 0 && lr.Rows()[0].Current == 0, "Left steps down from 50% to off");
        Step(lr, none);
        Step(lr, left, &ch);
        Require(!ch.has_value() && lr.Rows()[0].Current == 0, "Left clamps slider at min value");
        Step(lr, none);

        // Holding Right auto-repeats back up to max.
        int changes = 0;
        for (int i = 0; i < 20; ++i) {
            Step(lr, right, &ch);
            if (ch.has_value()) ++changes;
        }
        Require(changes == 2 && lr.Rows()[0].Current == 2, "Holding Right repeats up to max and stops");
        Step(lr, none);

        // Single-value action row ignores Left/Right, still fires on A.
        Step(lr, down);
        Step(lr, none);
        Require(lr.Selected() == 1U, "moved to single-value action row");
        Step(lr, left, &ch);
        Require(!ch.has_value(), "Left ignored on single-value action row");
        Step(lr, none);
        Step(lr, right, &ch);
        Require(!ch.has_value(), "Right ignored on single-value action row");
        Step(lr, none);
        Buttons pressA;
        pressA.A = true;
        Step(lr, pressA, &ch);
        Require(ch.has_value() && ch->RowIndex == 1U, "A still activates single-value action row");
    }

    // Two-pane category navigation: focus starts in the vertical left sidebar,
    // Up/Down steps categories, A or Right enters the settings pane (without
    // accidentally stepping a value), B steps back to categories, B again closes,
    // and L/R never hijack categories or multi-option settings.
    {
        std::vector<Row> rows;
        auto addRow = [&](const char* key, const char* category, bool hidden = false) {
            Row r;
            r.Key = r.File = r.Label = key;
            r.Values = {{"off", std::nullopt, 0}, {"on", std::string("1"), 0}};
            r.Hidden = hidden;
            r.Category = category;
            rows.push_back(std::move(r));
        };
        addRow("fps60", "Display");
        addRow("ui_upscale", "Display");
        addRow("fps_counter", "Display");
        addRow("rumble", "Controls");
        addRow("motion", "Controls");
        addRow("volume", "Audio");
        addRow("secret", "Advanced", true);

        Menu tabs(std::move(rows));
        Require(tabs.Categories().size() == 3U, "3 visible categories (hidden-only omitted)");
        Require(tabs.Categories()[0] == "Display" && tabs.Categories()[1] == "Controls" &&
                    tabs.Categories()[2] == "Audio",
                "category order preserved");
        Require(tabs.MaxCategoryRowCount() == 3U, "MaxCategoryRowCount == 3");
        Require(tabs.ActiveCategory() == 0U && tabs.Selected() == 0U && tabs.SidebarFocused(),
                "starts focused on Display in left category rail");

        Buttons open;
        open.Key = true;
        Buttons right;
        right.Right = true;
        Buttons left;
        left.Left = true;
        Buttons rBtn;
        rBtn.R = true;
        Buttons lBtn;
        lBtn.L = true;
        std::optional<Change> ch;

        Step(tabs, open);
        Step(tabs, none);
        Require(tabs.Open() && tabs.SidebarFocused(), "opening starts in Categories pane");

        // L and R are ignored in both panes.
        Step(tabs, rBtn, &ch); Step(tabs, none);
        Step(tabs, lBtn, &ch); Step(tabs, none);
        Require(tabs.ActiveCategory() == 0U && tabs.SidebarFocused() && !ch.has_value(),
                "L/R do not switch categories");

        // Up/Down in Categories pane scrolls top-to-bottom with wrap-around.
        Step(tabs, down); Step(tabs, none);
        Require(tabs.ActiveCategory() == 1U && tabs.Selected() == 3U && tabs.SidebarFocused(),
                "Down in sidebar moves to Controls");
        Step(tabs, down); Step(tabs, none);
        Require(tabs.ActiveCategory() == 2U && tabs.Selected() == 5U, "Down in sidebar moves to Audio");
        Step(tabs, down); Step(tabs, none);
        Require(tabs.ActiveCategory() == 0U && tabs.Selected() == 0U, "Down in sidebar wraps to Display");
        Step(tabs, up); Step(tabs, none);
        Require(tabs.ActiveCategory() == 2U && tabs.Selected() == 5U, "Up in sidebar wraps to Audio");
        Step(tabs, down); Step(tabs, none);
        Require(tabs.ActiveCategory() == 0U && tabs.Selected() == 0U, "back on Display");

        // Right enters Settings pane without stepping row 0's value even if held for one extra sample.
        Step(tabs, right, &ch);
        Require(!tabs.SidebarFocused() && !ch.has_value() && tabs.Rows()[0].Current == 0,
                "Right enters Settings pane without changing value");
        Step(tabs, right, &ch);
        Require(!ch.has_value() && tabs.Rows()[0].Current == 0,
                "Right held across pane entry does not immediately change value");
        Step(tabs, none);

        // Inside Settings pane, L/R still never switch categories.
        Step(tabs, rBtn, &ch); Step(tabs, none);
        Step(tabs, lBtn, &ch); Step(tabs, none);
        Require(tabs.ActiveCategory() == 0U && !tabs.SidebarFocused(),
                "L/R ignored while inside Settings pane");

        // Left at min option on a discrete row wraps to last and never kicks focus back to sidebar.
        Step(tabs, left, &ch); Step(tabs, none);
        Require(!tabs.SidebarFocused() && tabs.Rows()[0].Current == 1 && ch.has_value(),
                "Left at min wraps discrete row without leaving Settings pane");

        // Right wraps row 0 back to 0 inside Settings pane; Down wraps inside Display.
        Step(tabs, right, &ch); Step(tabs, none);
        Require(ch.has_value() && ch->RowIndex == 0U && ch->Value == 0,
                "Right wraps discrete setting value inside Settings pane");
        Step(tabs, down); Step(tabs, none);
        Step(tabs, down); Step(tabs, none);
        Require(tabs.Selected() == 2U, "Display row 2");
        Step(tabs, down); Step(tabs, none);
        Require(tabs.Selected() == 0U, "Down wraps inside active category");

        // B inside Settings returns focus to Categories without closing.
        Step(tabs, b); Step(tabs, none);
        Require(tabs.Open() && tabs.SidebarFocused() && tabs.ActiveCategory() == 0U,
                "B returns from Settings pane to Categories sidebar");

        // A on Categories enters Settings pane cleanly.
        Step(tabs, down); Step(tabs, none);
        Require(tabs.ActiveCategory() == 1U && tabs.Selected() == 3U, "Controls highlighted");
        Step(tabs, a, &ch); Step(tabs, none);
        Require(!tabs.SidebarFocused() && !ch.has_value() && tabs.Selected() == 3U,
                "A enters Controls settings without toggling row 0");

        // B steps back to Categories, second B closes the menu and holds input until release.
        Step(tabs, b); Step(tabs, none);
        Require(tabs.Open() && tabs.SidebarFocused(), "first B returns to Categories");
        Step(tabs, b);
        Require(!tabs.Open() && tabs.HoldsInput(), "second B closes menu and holds pad");
        Step(tabs, none);
        Require(!tabs.HoldsInput(), "releasing B releases pad");

        // Re-opening starts on Categories with the last category remembered.
        Step(tabs, open); Step(tabs, none);
        Require(tabs.Open() && tabs.SidebarFocused() && tabs.ActiveCategory() == 1U,
                "re-opening remembers category and focuses Categories rail");

        // ReplaceRowValues updates dynamic Mii values cleanly.
        Require(tabs.ReplaceRowValues("volume", {{"A", std::string("a"), 0}, {"B", std::string("b"), 0}}, 1),
                "ReplaceRowValues succeeds");
        Require(tabs.Find("volume")->Values.size() == 2U && tabs.Find("volume")->Current == 1,
                "ReplaceRowValues sets values and current index");
    }

    // HUD size preset parsing & persistence (Compact / Normal / Large / Extra large).
    {
        Require(Sm3dlNativeGame::ParseCtrHudScaleIndex("compact") == 0U, "hud scale compact");
        Require(Sm3dlNativeGame::ParseCtrHudScaleIndex("  small \n") == 0U, "hud scale small alias");
        Require(Sm3dlNativeGame::ParseCtrHudScaleIndex("normal") == 1U, "hud scale normal");
        Require(Sm3dlNativeGame::ParseCtrHudScaleIndex("") == 1U, "hud scale empty -> normal");
        Require(Sm3dlNativeGame::ParseCtrHudScaleIndex("large") == 2U, "hud scale large");
        Require(Sm3dlNativeGame::ParseCtrHudScaleIndex("xlarge") == 3U, "hud scale xlarge");
        Require(Sm3dlNativeGame::ParseCtrHudScaleIndex("extra large") == 3U, "hud scale extra large");
        Require(Sm3dlNativeGame::ParseCtrHudScaleIndex("115%") == 2U, "hud scale 115% -> large");
        Require(Sm3dlNativeGame::ParseCtrHudScaleIndex("1.25") == 3U, "hud scale 1.25 -> xlarge");
        Require(Sm3dlNativeGame::ParseCtrHudScaleIndex("bogus") == 1U, "hud scale invalid -> normal");

        Row hudRow;
        hudRow.Key = "hud_scale";
        hudRow.Label = "HUD size";
        hudRow.Category = "Display";
        hudRow.When = Applies::Now;
        hudRow.Values = {
            {"Compact", std::string("compact"), 0U},
            {"Normal", std::nullopt, 0U},
            {"Large", std::string("large"), 0U},
            {"Extra large", std::string("xlarge"), 0U},
        };
        hudRow.Configured = hudRow.Current = 1;
        Menu m({hudRow});
        Buttons none;
        Buttons open;
        open.Key = true;
        Buttons right;
        right.Right = true;
        std::optional<Change> ch;
        Step(m, open); Step(m, none);
        if (m.SidebarFocused()) {
            Step(m, right); Step(m, none); // focus Display rows when sidebar active
        }
        Require(!m.FileText(0).has_value(), "Normal HUD size deletes config file");
        Step(m, right, &ch); Step(m, none);
        Require(ch.has_value() && m.FileText(0) == std::optional<std::string>("large"),
                "stepping right selects Large -> large");
        Step(m, right, &ch); Step(m, none);
        Require(ch.has_value() && m.FileText(0) == std::optional<std::string>("xlarge"),
                "stepping right again selects Extra large -> xlarge");
        Require(m.SyncRowValue("hud_scale", 0) && m.Find("hud_scale")->Current == 0 &&
                m.Find("hud_scale")->Configured == 0 &&
                m.FileText(0) == std::optional<std::string>("compact"),
                "SyncRowValue switches docked/handheld HUD scale cleanly");
    }

    // Display tab additions: hide_hud (default off), distance_fog (default on,
    // writes "0" when disabled), and hd_texture_scale (Full / Half / Quarter).
    {
        Require(Fast::Deko3d::ParseTexturePackDownscaleShift("") == 0U, "hd_texture_scale empty -> Full (0)");
        Require(Fast::Deko3d::ParseTexturePackDownscaleShift("full") == 0U, "hd_texture_scale full -> 0");
        Require(Fast::Deko3d::ParseTexturePackDownscaleShift("half") == 1U, "hd_texture_scale half -> 1");
        Require(Fast::Deko3d::ParseTexturePackDownscaleShift("  HALF \r\n") == 1U, "hd_texture_scale trimmed HALF -> 1");
        Require(Fast::Deko3d::ParseTexturePackDownscaleShift("1") == 1U, "hd_texture_scale 1 -> 1");
        Require(Fast::Deko3d::ParseTexturePackDownscaleShift("quarter") == 2U, "hd_texture_scale quarter -> 2");
        Require(Fast::Deko3d::ParseTexturePackDownscaleShift("QUARTER") == 2U, "hd_texture_scale QUARTER -> 2");
        Require(Fast::Deko3d::ParseTexturePackDownscaleShift("2") == 2U, "hd_texture_scale 2 -> 2");
        Require(Fast::Deko3d::ParseTexturePackDownscaleShift("invalid") == 0U, "hd_texture_scale invalid -> 0");

        Fast::Deko3d::SetTexturePackDownscaleShift(1U);
        Require(Fast::Deko3d::TexturePackDownscaleShift() == 1U, "Deko3d downscale shift 1 stored");
        Fast::Deko3d::SetTexturePackDownscaleShift(2U);
        Require(Fast::Deko3d::TexturePackDownscaleShift() == 2U, "Deko3d downscale shift 2 stored");
        Fast::Deko3d::SetTexturePackDownscaleShift(9U);
        Require(Fast::Deko3d::TexturePackDownscaleShift() == 2U, "Deko3d downscale shift clamped to 2");
        Fast::Deko3d::SetTexturePackDownscaleShift(0U);
        Require(Fast::Deko3d::TexturePackDownscaleShift() == 0U, "Deko3d downscale shift reset to 0");

        std::vector<Row> rows;
        {
            Row r;
            r.Key = r.File = "hide_hud";
            r.Label = "Hide HUD";
            r.Category = "Display";
            r.When = Applies::Now;
            r.Values = {{"off", std::nullopt, 0U}, {"on", std::string("1"), 0U}};
            r.Configured = r.Current = 0;
            rows.push_back(std::move(r));
        }
        {
            Row r;
            r.Key = r.File = "distance_fog";
            r.Label = "Distance fog";
            r.Category = "Display";
            r.When = Applies::Now;
            r.Values = {
                {"0%", std::string("0"), 0U},   {"10%", std::string("10"), 0U},
                {"20%", std::string("20"), 0U}, {"30%", std::string("30"), 0U},
                {"40%", std::string("40"), 0U}, {"50%", std::string("50"), 0U},
                {"60%", std::string("60"), 0U}, {"70%", std::string("70"), 0U},
                {"80%", std::string("80"), 0U}, {"90%", std::string("90"), 0U},
                {"100%", std::string("100"), 0U},
            };
            r.Configured = r.Current = 10;
            r.IsSlider = true;
            rows.push_back(std::move(r));
        }
        {
            Row r;
            r.Key = r.File = "hd_texture_scale";
            r.Label = "HD texture resolution";
            r.Category = "Display";
            r.When = Applies::Now;
            r.Values = {
                {"Full", std::nullopt, 0U},
                {"Half", std::string("half"), 0U},
                {"Quarter", std::string("quarter"), 0U},
            };
            r.Configured = r.Current = 0;
            rows.push_back(std::move(r));
        }

        Menu display(std::move(rows));
        Buttons open;
        open.Key = true;
        Buttons right;
        right.Right = true;
        Buttons left;
        left.Left = true;
        std::optional<Change> ch;

        Step(display, open); Step(display, none);
        // hide_hud: default off -> on ("1") -> off (nullopt).
        Require(display.Find("hide_hud")->Current == 0 && !display.FileText(0U).has_value(),
                "hide_hud defaults to off with no file");
        Step(display, a, &ch); Step(display, none);
        Require(ch.has_value() && display.Find("hide_hud")->Current == 1 &&
                    display.FileText(0U) == std::optional<std::string>("1"),
                "hide_hud toggles on and writes 1");
        Step(display, a, &ch); Step(display, none);
        Require(ch.has_value() && display.Find("hide_hud")->Current == 0 && !display.FileText(0U).has_value(),
                "hide_hud toggles back off and deletes file");

        // distance_fog: slider 0%..100% (default 100%, clamps without wrapping).
        Step(display, down); Step(display, none);
        Require(display.Selected() == 1U && display.Find("distance_fog")->Current == 10 &&
                    display.Find("distance_fog")->IsSlider,
                "distance_fog defaults to 100% slider");
        Step(display, left, &ch); Step(display, none);
        Require(ch.has_value() && display.Find("distance_fog")->Current == 9 &&
                    display.FileText(1U) == std::optional<std::string>("90"),
                "distance_fog Left steps down from 100% to 90% and writes 90");
        Step(display, right, &ch); Step(display, none);
        Require(ch.has_value() && display.Find("distance_fog")->Current == 10 &&
                    display.FileText(1U) == std::optional<std::string>("100"),
                "distance_fog Right steps back up to 100% and writes 100");
        // Slider clamps at 100% rather than wrapping to 0%.
        ch.reset();
        Step(display, right, &ch); Step(display, none);
        Require(!ch.has_value() && display.Find("distance_fog")->Current == 10,
                "distance_fog slider clamps at 100%");

        // hd_texture_scale: Full (nullopt) -> Half ("half") -> Quarter ("quarter"), wraps on Left/Right.
        Step(display, down); Step(display, none);
        Require(display.Selected() == 2U && !display.FileText(2U).has_value(),
                "hd_texture_scale Full deletes config file");
        Step(display, left, &ch); Step(display, none);
        Require(ch.has_value() && display.Find("hd_texture_scale")->Current == 2 &&
                    display.FileText(2U) == std::optional<std::string>("quarter"),
                "hd_texture_scale Left at Full wraps to Quarter");
        Step(display, right, &ch); Step(display, none);
        Require(ch.has_value() && display.Find("hd_texture_scale")->Current == 0 &&
                    !display.FileText(2U).has_value(),
                "hd_texture_scale Right at Quarter wraps back to Full");
        Step(display, right, &ch); Step(display, none);
        Require(ch.has_value() && display.Find("hd_texture_scale")->Current == 1 &&
                    display.FileText(2U) == std::optional<std::string>("half"),
                "hd_texture_scale steps to Half -> half");
        Step(display, right, &ch); Step(display, none);
        Require(ch.has_value() && display.Find("hd_texture_scale")->Current == 2 &&
                    display.FileText(2U) == std::optional<std::string>("quarter"),
                "hd_texture_scale steps to Quarter -> quarter");
        Step(display, a, &ch); Step(display, none);
        Require(ch.has_value() && display.Find("hd_texture_scale")->Current == 0 &&
                    !display.FileText(2U).has_value(),
                "hd_texture_scale A wraps Quarter back to Full");
    }

    // Controls deadzone / button mapping and System save-state rows remain hidden
    // until their runtimes are injected, then appear cleanly in their categories.
    {
        std::vector<Row> rows;
        {
            Row r;
            r.Key = r.File = "fps_counter";
            r.Label = "Show FPS";
            r.Category = "Display";
            r.Values = {{"Off", std::nullopt, 0U}, {"Bottom left", std::string("1"), 0U}};
            rows.push_back(std::move(r));
        }
        rows.push_back(BuildDeadzoneSliderRow("left_stick_deadzone", "Left stick deadzone", 1, true));
        rows.push_back(BuildDeadzoneSliderRow("right_stick_deadzone", "Right stick deadzone", 0, true));
        {
            Row r;
            r.Key = "button_mapping";
            r.Label = "Button mapping";
            r.Category = "Controls";
            r.When = Applies::Now;
            r.Hidden = true;
            r.Values = {{"Open", std::nullopt, 0U}};
            rows.push_back(std::move(r));
        }
        {
            Row r;
            r.Key = r.File = "savestate_slot";
            r.Label = "Save state slot";
            r.Category = "System";
            r.When = Applies::Now;
            r.Hidden = true; // Hidden until SavestateLibrary is injected.
            r.Values = {
                {"Quick", std::nullopt, 0U},
                {"Slot 1", std::string("1"), 0U},
                {"Slot 2", std::string("2"), 0U},
                {"Slot 3", std::string("3"), 0U},
                {"Slot 4", std::string("4"), 0U},
                {"Slot 5", std::string("5"), 0U},
            };
            rows.push_back(std::move(r));
        }
        {
            Row r;
            r.Key = "savestate_save";
            r.Label = "Save state";
            r.Category = "System";
            r.When = Applies::Now;
            r.Hidden = true;
            r.Values = {{"Save", std::nullopt, 0U}};
            rows.push_back(std::move(r));
        }
        {
            Row r;
            r.Key = "savestate_load";
            r.Label = "Load state";
            r.Category = "System";
            r.When = Applies::Now;
            r.Hidden = true;
            r.Values = {{"Load", std::nullopt, 0U}};
            rows.push_back(std::move(r));
        }

        Menu m(std::move(rows));
        Require(m.Categories().size() == 1U && m.Categories()[0] == "Display",
                "hidden Controls/System rows omit empty categories before runtime injection");

        // Inject control config runtime -> Controls category appears with 3 rows.
        Require(m.SetRowHidden("left_stick_deadzone", false) &&
                    m.SetRowHidden("right_stick_deadzone", false) &&
                    m.SetRowHidden("button_mapping", false),
                "unhiding Controls deadzone and button mapping rows succeeds");
        Require(m.Categories().size() == 2U && m.Categories()[1] == "Controls",
                "Controls category appears when control runtime is injected");

        // Inject savestate library -> System category appears with 3 rows.
        Require(m.SetRowHidden("savestate_slot", false) &&
                    m.SetRowHidden("savestate_save", false) &&
                    m.SetRowHidden("savestate_load", false),
                "unhiding System save-state rows succeeds");
        Require(m.Categories().size() == 3U && m.Categories()[2] == "System",
                "System category appears when savestate library is injected");

        Buttons open;
        open.Key = true;
        Buttons right;
        right.Right = true;
        Buttons left;
        left.Left = true;
        std::optional<Change> ch;

        // Navigate into Controls and verify deadzone clamping and empty config File.
        Step(m, open); Step(m, none);
        Step(m, down); Step(m, none); // Controls in sidebar
        Require(m.ActiveCategory() == 1U && m.SidebarFocused(), "Controls category selected");
        Step(m, right); Step(m, none); // enter Controls pane
        Require(!m.SidebarFocused() && m.Rows()[m.Selected()].Key == "left_stick_deadzone",
                "first Controls row is left_stick_deadzone");
        Require(m.Find("left_stick_deadzone")->File.empty() &&
                    m.Find("right_stick_deadzone")->File.empty(),
                "deadzone rows use empty File (persisted via control config JSON only)");
        Step(m, left, &ch); Step(m, none);
        Require(ch.has_value() && m.Find("left_stick_deadzone")->Current == 0,
                "left_stick_deadzone steps down from 1% to 0%");
        Step(m, left, &ch); Step(m, none);
        Require(!ch.has_value() && m.Find("left_stick_deadzone")->Current == 0,
                "left_stick_deadzone clamps at 0%");

        // Navigate to button_mapping action row.
        Step(m, down); Step(m, none); // right_stick_deadzone
        Step(m, down); Step(m, none); // button_mapping
        Require(m.Rows()[m.Selected()].Key == "button_mapping", "button_mapping row selected");
        Step(m, right, &ch); Step(m, none);
        Require(!ch.has_value(), "button_mapping action row ignores Right");
        Step(m, a, &ch); Step(m, none);
        Require(ch.has_value() && m.Rows()[ch->RowIndex].Key == "button_mapping",
                "button_mapping fires on A");

        // Return to sidebar, enter System, verify save-state slot stepping & save/load actions.
        Step(m, b); Step(m, none);
        Step(m, down); Step(m, none); // System
        Step(m, a); Step(m, none);    // enter System
        Require(!m.SidebarFocused() && m.Rows()[m.Selected()].Key == "savestate_slot",
                "first System row is savestate_slot");
        Require(!m.FileText(m.Selected()).has_value(), "Quick slot uses nullopt file text");
        Step(m, right, &ch); Step(m, none);
        Require(ch.has_value() && m.Find("savestate_slot")->Current == 1 &&
                    m.FileText(m.Selected()) == std::optional<std::string>("1"),
                "savestate_slot steps from Quick to Slot 1");
        Step(m, down); Step(m, none); // savestate_save
        Require(m.Rows()[m.Selected()].Key == "savestate_save", "savestate_save selected");
        Step(m, a, &ch); Step(m, none);
        Require(ch.has_value() && m.Rows()[ch->RowIndex].Key == "savestate_save",
                "savestate_save activates on A");
        m.SetOpen(false);
        Require(!m.Open(), "SetOpen(false) closes menu after queuing savestate action");
    }

    // Per-title settings hub seams: TitleHooks::Settings, TextureHashAliases,
    // TextureColorTransform, Appearance category visibility, SwatchRgba32
    // propagation, and OnSettingChanged dispatch on Init and Apply.
    {
        struct TitleHooksGuard {
            StarboardCtr::TitleHooks Saved;
            TitleHooksGuard() noexcept : Saved(StarboardCtr::GetTitleHooks()) {}
            ~TitleHooksGuard() noexcept { StarboardCtr::SetTitleHooks(Saved); }
        };

        // 1. Defaults & round-trip for Settings, TextureHashAliases, TextureColorTransform.
        {
            const auto& defaults = StarboardCtr::GetTitleHooks();
            Require(defaults.Settings.Rows.empty() && defaults.Settings.OnSettingChanged == nullptr,
                    "default TitleHooks::Settings is empty");
            Require(defaults.TextureHashAliases.empty(),
                    "default TitleHooks::TextureHashAliases is empty");
            Require(!defaults.TextureColorTransform.Active() &&
                        defaults.TextureColorTransform.Revision == nullptr &&
                        defaults.TextureColorTransform.MatchesTexture == nullptr &&
                        defaults.TextureColorTransform.TransformRgba8 == nullptr &&
                        !defaults.TextureColorTransform.NeedsLegacyHash,
                    "default TitleHooks::TextureColorTransform is inactive");

            static constexpr std::array<StarboardCtr::TextureHashAlias, 2> kAliases{{
                {0x1111222233334444ULL, 0xAAAABBBBCCCCDDDDULL},
                {0x5555666677778888ULL, 0xEEEEFFFF00001111ULL},
            }};
            static constexpr std::array<StarboardCtr::TitleSettingOption, 2> kSimpleOpts{{
                {"Default", std::nullopt, 0U},
                {"Vibrant", "vibrant", StarboardCtr::PackRgba32(48, 180, 120, 255)},
            }};
            static constexpr std::array<StarboardCtr::TitleSettingRowSpec, 1> kSimpleRows{{
                {"visual_preset", "visual_preset", "TEST_VISUAL_PRESET", "Visual preset",
                 "Select colour preset", kSimpleOpts, "Appearance"},
            }};

            constexpr uint64_t (*kRevFn)() noexcept = []() noexcept -> uint64_t { return 42ULL; };
            constexpr bool (*kMatchFn)(uint64_t, uint64_t) noexcept =
                [](uint64_t nativeHash, uint64_t legacyHash) noexcept -> bool {
                    return nativeHash == 0x1234ULL || legacyHash == 0x5678ULL;
                };
            constexpr void (*kTransformFn)(uint64_t, uint64_t, uint32_t, uint32_t, uint8_t*) noexcept =
                [](uint64_t, uint64_t, uint32_t width, uint32_t height, uint8_t* rgba8) noexcept {
                    if (rgba8 != nullptr && width > 0U && height > 0U) {
                        rgba8[0] = 200U;
                    }
                };
            constexpr void (*kNoopChanged)(std::string_view, int) noexcept =
                [](std::string_view, int) noexcept {};

            {
                TitleHooksGuard guard;
                auto custom = guard.Saved;
                custom.Settings.Rows = kSimpleRows;
                custom.Settings.OnSettingChanged = kNoopChanged;
                custom.TextureHashAliases = kAliases;
                custom.TextureColorTransform.Revision = kRevFn;
                custom.TextureColorTransform.MatchesTexture = kMatchFn;
                custom.TextureColorTransform.TransformRgba8 = nullptr;
                Require(!custom.TextureColorTransform.Active(),
                        "partial TextureColorTransform is not active");

                custom.TextureColorTransform.TransformRgba8 = kTransformFn;
                custom.TextureColorTransform.HasActiveTransform = []() noexcept -> bool { return false; };
                custom.TextureColorTransform.NeedsLegacyHash = true;
                StarboardCtr::SetTitleHooks(custom);

                const auto& active = StarboardCtr::GetTitleHooks();
                Require(active.Settings.Rows.size() == 1U &&
                            active.Settings.Rows[0].Key == "visual_preset" &&
                            active.Settings.OnSettingChanged == kNoopChanged,
                        "TitleHooks::Settings round-trips cleanly");
                Require(active.TextureHashAliases.size() == 2U &&
                            active.TextureHashAliases[0].SourceHash == 0x1111222233334444ULL &&
                            active.TextureHashAliases[0].CanonicalHash == 0xAAAABBBBCCCCDDDDULL &&
                            active.TextureHashAliases[1].CanonicalHash == 0xEEEEFFFF00001111ULL,
                        "TitleHooks::TextureHashAliases round-trips cleanly");
                Require(active.TextureColorTransform.Active() &&
                            active.TextureColorTransform.HasActiveTransform != nullptr &&
                            !active.TextureColorTransform.HasActiveTransform() &&
                            active.TextureColorTransform.NeedsLegacyHash &&
                            active.TextureColorTransform.Revision() == 42ULL &&
                            active.TextureColorTransform.MatchesTexture(0x1234ULL, 0ULL) &&
                            active.TextureColorTransform.MatchesTexture(0ULL, 0x5678ULL) &&
                            !active.TextureColorTransform.MatchesTexture(0x9999ULL, 0ULL),
                        "TitleHooks::TextureColorTransform round-trips and reports Active()");
                uint8_t px[4] = {10U, 20U, 30U, 255U};
                active.TextureColorTransform.TransformRgba8(0x1234ULL, 0ULL, 1U, 1U, px);
                Require(px[0] == 200U && px[3] == 255U,
                        "TitleHooks::TextureColorTransform::TransformRgba8 runs cleanly");
            }
            Require(StarboardCtr::GetTitleHooks().Settings.Rows.empty() &&
                        StarboardCtr::GetTitleHooks().TextureHashAliases.empty() &&
                        !StarboardCtr::GetTitleHooks().TextureColorTransform.Active(),
                    "TitleHooksGuard restores default hooks on scope exit");
        }

        // Helper reproducing MakeRows() + Organise() category ordering using the shared header helpers.
        const auto buildOrganisedMenu = [](const StarboardCtr::TitleHooks& hooks,
                                           const std::vector<std::pair<std::string, std::string>>& saved,
                                           bool listAll = false) {
            std::vector<Row> rows;
            auto addBuiltIn = [&](const char* key, const char* label) {
                Row r;
                r.Key = r.File = key;
                r.Label = label;
                r.Values = {{"off", std::nullopt, 0U}, {"on", std::string("1"), 0U}};
                rows.push_back(std::move(r));
            };
            addBuiltIn("fps_counter", "Show FPS");
            addBuiltIn("motion_controls", "Motion controls");
            addBuiltIn("audio_volume", "Overall volume");
            addBuiltIn("savestate_slot", "Save state slot");
            addBuiltIn("dev_hidden_flag", "Internal flag");

            std::vector<TitleRowPlacement> titleRows = AppendTitleHookRows(
                rows, hooks, [&](const char* file, const char*) -> std::optional<std::string> {
                    for (const auto& kv : saved) {
                        if (kv.first == file) return kv.second;
                    }
                    return std::nullopt;
                });

            std::vector<RowPlacement> placements;
            PushTitleRowsForCategory(titleRows, "Display", placements);
            placements.push_back({"fps_counter", "Display", "Show FPS"});
            PushTitleRowsForCategory(titleRows, "Appearance", placements);
            placements.push_back({"motion_controls", "Controls", "Motion"});
            PushTitleRowsForCategory(titleRows, "Controls", placements);
            placements.push_back({"audio_volume", "Audio", "Audio"});
            PushTitleRowsForCategory(titleRows, "Audio", placements);
            PushTitleRowsForCategory(titleRows, "Cheats", placements);
            placements.push_back({"savestate_slot", "System", "Slot"});
            PushTitleRowsForCategory(titleRows, "System", placements);
            PushRemainingCustomTitleCategories(titleRows, placements);

            return Menu(ApplyRowPlacements(std::move(rows), placements, listAll));
        };

        // 2. Appearance category is absent when no Appearance rows are registered.
        {
            TitleHooksGuard guard;
            auto noAppearance = guard.Saved;
            noAppearance.Settings = {};
            noAppearance.Cheats = {};
            StarboardCtr::SetTitleHooks(noAppearance);

            Menu m = buildOrganisedMenu(StarboardCtr::GetTitleHooks(), {});
            Require(m.Categories().size() == 4U && m.Categories()[0] == "Display" &&
                        m.Categories()[1] == "Controls" && m.Categories()[2] == "Audio" &&
                        m.Categories()[3] == "System",
                    "Appearance category is omitted when no Appearance rows are registered");
            bool hasAppearance = false;
            for (const auto& cat : m.Categories()) {
                if (cat == "Appearance") hasAppearance = true;
            }
            Require(!hasAppearance, "Categories() does not contain Appearance by default");
        }

        // 3. Appearance category, SwatchRgba32 propagation, duplicate guards, custom categories,
        //    and Init + Apply dispatch for TitleHooks::Settings and TitleHooks::Cheats.
        {
            constexpr uint32_t kCobalt = StarboardCtr::PackRgba32(36, 110, 224, 255);
            constexpr uint32_t kCrimson = StarboardCtr::PackRgba32(214, 48, 56, 255);
            constexpr uint32_t kEmerald = StarboardCtr::PackRgba32(34, 178, 92, 255);
            static constexpr std::array<StarboardCtr::TitleSettingOption, 4> kPaletteOpts{{
                {"Default", std::nullopt, 0U},
                {"Cobalt", "cobalt", kCobalt},
                {"Crimson", "crimson", kCrimson},
                {"Emerald", "emerald", kEmerald},
            }};
            static constexpr std::array<StarboardCtr::TitleSettingRowSpec, 8> kTitleSettingsRows{{
                {"primary_palette", "primary_palette", "TEST_PRIMARY_PALETTE", "Primary palette",
                 "Choose primary colour preset", kPaletteOpts, "Appearance"},
                {"accent_palette", "accent_palette", "TEST_ACCENT_PALETTE", "Accent palette",
                 "Choose accent colour preset", kPaletteOpts, "Appearance"},
                {"default_display_opt", "default_display_opt", "", "Display option",
                 "Empty category defaults to Display", {}, ""},
                {"custom_system_opt", "custom_system_opt", "", "System option",
                 "Appended to System", {}, "System"},
                {"custom_gameplay_opt", "custom_gameplay_opt", "", "Gameplay option",
                 "Preserved in custom category", {}, "Gameplay"},
                // Duplicate key, built-in collision, and empty key must all be skipped safely.
                {"primary_palette", "primary_palette", "", "Duplicate palette", "", kPaletteOpts, "Appearance"},
                {"fps_counter", "fps_counter", "", "Built-in collision", "", {}, "Display"},
                {"", "", "", "Empty key", "", {}, "Appearance"},
            }};
            static constexpr std::array<StarboardCtr::TitleSettingRowSpec, 2> kTitleCheatRows{{
                {"custom_cheat_flag", "custom_cheat_flag", "", "Bonus modifier",
                 "Empty category defaults to Cheats", {}, ""},
                // Collides with TitleHooks::Settings key -> skipped cleanly.
                {"primary_palette", "primary_palette", "", "Cheat collision", "", {}, "Cheats"},
            }};

            struct RecordedCall {
                std::string Key;
                int Value = -1;
            };
            static std::vector<RecordedCall> sSettingsCalls;
            static std::vector<RecordedCall> sCheatCalls;
            sSettingsCalls.clear();
            sCheatCalls.clear();

            auto onSettingChanged = [](std::string_view key, int valueIndex) noexcept {
                sSettingsCalls.push_back(RecordedCall{std::string(key), valueIndex});
            };
            auto onCheatChanged = [](std::string_view key, int valueIndex) noexcept {
                sCheatCalls.push_back(RecordedCall{std::string(key), valueIndex});
            };

            TitleHooksGuard guard;
            auto hooks = guard.Saved;
            hooks.Settings.Rows = kTitleSettingsRows;
            hooks.Settings.OnSettingChanged = onSettingChanged;
            hooks.Cheats.Rows = kTitleCheatRows;
            hooks.Cheats.OnSettingChanged = onCheatChanged;
            StarboardCtr::SetTitleHooks(hooks);

            Menu m = buildOrganisedMenu(
                StarboardCtr::GetTitleHooks(),
                {{"primary_palette", "  cobalt \r\n"},
                 {"accent_palette", "3"},
                 {"default_display_opt", "1"},
                 {"custom_cheat_flag", "1"}});

            // Categories order: Display -> Appearance -> Controls -> Audio -> Cheats -> System -> Gameplay.
            Require(m.Categories().size() == 7U &&
                        m.Categories()[0] == "Display" &&
                        m.Categories()[1] == "Appearance" &&
                        m.Categories()[2] == "Controls" &&
                        m.Categories()[3] == "Audio" &&
                        m.Categories()[4] == "Cheats" &&
                        m.Categories()[5] == "System" &&
                        m.Categories()[6] == "Gameplay",
                    "Appearance appears right after Display and custom categories are preserved");

            // Duplicate / colliding / empty keys were not duplicated.
            size_t primaryCount = 0U;
            size_t fpsCount = 0U;
            for (const auto& r : m.Rows()) {
                if (r.Key == "primary_palette") ++primaryCount;
                if (r.Key == "fps_counter") ++fpsCount;
            }
            Require(primaryCount == 1U && fpsCount == 1U,
                    "duplicate title keys and built-in key collisions are guarded cleanly");

            // Hidden developer row stays hidden in Advanced.
            const Row* devRow = m.Find("dev_hidden_flag");
            Require(devRow != nullptr && devRow->Hidden && devRow->Category == "Advanced",
                    "unplaced built-in developer row remains hidden in Advanced");

            // Category placements & SwatchRgba32 propagation & saved-value parsing.
            const Row* primary = m.Find("primary_palette");
            const Row* accent = m.Find("accent_palette");
            const Row* dispOpt = m.Find("default_display_opt");
            const Row* sysOpt = m.Find("custom_system_opt");
            const Row* gpOpt = m.Find("custom_gameplay_opt");
            const Row* cheatOpt = m.Find("custom_cheat_flag");
            Require(primary != nullptr && primary->Category == "Appearance" &&
                        primary->Current == 1 && primary->Configured == 1 &&
                        primary->Values.size() == 4U &&
                        primary->Values[0].SwatchRgba32 == 0U &&
                        primary->Values[1].SwatchRgba32 == kCobalt &&
                        primary->Values[2].SwatchRgba32 == kCrimson &&
                        primary->Values[3].SwatchRgba32 == kEmerald,
                    "SwatchRgba32 propagates into SettingsMenu::Value and trimmed FileValue matches");
            Require(accent != nullptr && accent->Category == "Appearance" &&
                        accent->Current == 3 && accent->Values[3].SwatchRgba32 == kEmerald,
                    "numeric index fallback parses saved option index cleanly");
            Require(dispOpt != nullptr && dispOpt->Category == "Display" &&
                        dispOpt->Current == 1 && dispOpt->Values.size() == 2U &&
                        dispOpt->Values[0].SwatchRgba32 == 0U && dispOpt->Values[1].SwatchRgba32 == 0U,
                    "empty Category in TitleHooks::Settings defaults to Display and empty Options builds Off/On");
            Require(sysOpt != nullptr && sysOpt->Category == "System",
                    "System title row lands in System category");
            Require(gpOpt != nullptr && gpOpt->Category == "Gameplay",
                    "custom category title row lands in its custom category");
            Require(cheatOpt != nullptr && cheatOpt->Category == "Cheats" && cheatOpt->Current == 1,
                    "empty Category in TitleHooks::Cheats defaults to Cheats");

            // Init dispatch fires OnSettingChanged once per unique row with initial value.
            DispatchTitleHookInitialSettings(m, StarboardCtr::GetTitleHooks());
            Require(sSettingsCalls.size() == 5U &&
                        sSettingsCalls[0].Key == "primary_palette" && sSettingsCalls[0].Value == 1 &&
                        sSettingsCalls[1].Key == "accent_palette" && sSettingsCalls[1].Value == 3 &&
                        sSettingsCalls[2].Key == "default_display_opt" && sSettingsCalls[2].Value == 1 &&
                        sSettingsCalls[3].Key == "custom_system_opt" && sSettingsCalls[3].Value == 0 &&
                        sSettingsCalls[4].Key == "custom_gameplay_opt" && sSettingsCalls[4].Value == 0,
                    "Init dispatches TitleHooks::Settings.OnSettingChanged cleanly for every unique row");
            Require(sCheatCalls.size() == 1U &&
                        sCheatCalls[0].Key == "custom_cheat_flag" && sCheatCalls[0].Value == 1,
                    "Init dispatches TitleHooks::Cheats.OnSettingChanged without duplicating Settings keys");

            // Live Apply dispatch via menu navigation into Appearance and Cheats.
            sSettingsCalls.clear();
            sCheatCalls.clear();
            Buttons open;
            open.Key = true;
            Buttons right;
            right.Right = true;
            Buttons left;
            left.Left = true;
            std::optional<Change> ch;

            Step(m, open); Step(m, none);
            Step(m, down); Step(m, none); // Appearance in sidebar
            Require(m.ActiveCategory() == 1U && m.Categories()[m.ActiveCategory()] == "Appearance",
                    "sidebar navigates to Appearance category");
            Step(m, right); Step(m, none); // enter Appearance settings pane
            Require(!m.SidebarFocused() && m.Rows()[m.Selected()].Key == "primary_palette",
                    "first Appearance row is primary_palette");

            // Step right: Cobalt (1) -> Crimson (2).
            Step(m, right, &ch); Step(m, none);
            Require(ch.has_value() && m.Rows()[ch->RowIndex].Current == 2 &&
                        m.FileText(ch->RowIndex) == std::optional<std::string>("crimson"),
                    "stepping right selects Crimson and sets FileText to crimson");
            Require(DispatchTitleHookSettingChange(m.Rows()[ch->RowIndex],
                                                   StarboardCtr::GetTitleHooks()),
                    "Apply dispatch returns true for TitleHooks::Settings row");
            Require(sSettingsCalls.size() == 1U &&
                        sSettingsCalls[0].Key == "primary_palette" && sSettingsCalls[0].Value == 2 &&
                        sCheatCalls.empty(),
                    "Apply fires TitleHooks::Settings.OnSettingChanged with updated value");

            // Built-in row (even if a title spec tried to reuse its key) never fires title callbacks.
            Require(m.Find("fps_counter") != nullptr &&
                        !DispatchTitleHookSettingChange(*m.Find("fps_counter"),
                                                        StarboardCtr::GetTitleHooks()) &&
                        sSettingsCalls.size() == 1U && sCheatCalls.empty(),
                    "built-in row does not trigger TitleHooks::Settings callback on key collision");

            // Step left twice back to Default (0 -> nullopt deletes file).
            Step(m, left, &ch); Step(m, none);
            Require(ch.has_value() && ch->Value == 1, "stepping left returns to Cobalt");
            Step(m, left, &ch); Step(m, none);
            Require(ch.has_value() && ch->Value == 0 && !m.FileText(ch->RowIndex).has_value(),
                    "Default option yields nullopt FileText so config file is deleted");
            (void)DispatchTitleHookSettingChange(m.Rows()[ch->RowIndex],
                                                 StarboardCtr::GetTitleHooks());
            Require(sSettingsCalls.size() == 2U &&
                        sSettingsCalls[1].Key == "primary_palette" && sSettingsCalls[1].Value == 0,
                    "Apply fires TitleHooks::Settings.OnSettingChanged when returning to Default");

            // Navigate to Cheats and toggle custom_cheat_flag (1 -> 0).
            Step(m, b); Step(m, none);
            Step(m, down); Step(m, none); // Controls
            Step(m, down); Step(m, none); // Audio
            Step(m, down); Step(m, none); // Cheats
            Require(m.Categories()[m.ActiveCategory()] == "Cheats", "sidebar navigates to Cheats");
            Step(m, a); Step(m, none); // enter Cheats pane
            Step(m, a, &ch); Step(m, none); // toggle off
            Require(ch.has_value() && m.Rows()[ch->RowIndex].Key == "custom_cheat_flag" && ch->Value == 0,
                    "toggling cheat row changes value to 0");
            Require(DispatchTitleHookSettingChange(m.Rows()[ch->RowIndex],
                                                   StarboardCtr::GetTitleHooks()),
                    "Apply dispatch returns true for TitleHooks::Cheats row");
            Require(sCheatCalls.size() == 1U &&
                        sCheatCalls[0].Key == "custom_cheat_flag" && sCheatCalls[0].Value == 0 &&
                        sSettingsCalls.size() == 2U,
                    "Apply fires TitleHooks::Cheats.OnSettingChanged independently of Settings");
        }
        Require(StarboardCtr::GetTitleHooks().Settings.Rows.empty() &&
                    StarboardCtr::GetTitleHooks().Cheats.Rows.empty(),
                "original TitleHooks restored cleanly after test scope");
    }

    // Configurable Menu shortcut combos (L3+R3, L+R+Plus, L+R+Minus, ZL+ZR+Minus).
    {
        Require(ParseShortcutCombo("") == ShortcutCombo::L3R3, "empty menu_combo -> L3+R3");
        Require(ParseShortcutCombo("l3_r3") == ShortcutCombo::L3R3, "parse l3_r3");
        Require(ParseShortcutCombo("  L_R_PLUS \r\n") == ShortcutCombo::LRPlus, "parse l_r_plus");
        Require(ParseShortcutCombo("l_r_minus") == ShortcutCombo::LRMinus, "parse l_r_minus");
        Require(ParseShortcutCombo("ZL_ZR_MINUS") == ShortcutCombo::ZlZrMinus, "parse zl_zr_minus");
        Require(ParseShortcutCombo("bogus") == ShortcutCombo::L3R3, "invalid menu_combo -> L3+R3");
        Require(std::string(ShortcutComboLabel(ShortcutCombo::L3R3)) == "L3 + R3", "L3R3 label");
        Require(std::string(ShortcutComboLabel(ShortcutCombo::LRPlus)) == "L + R + Plus", "LRPlus label");
        Require(std::string(ShortcutComboLabel(ShortcutCombo::LRMinus)) == "L + R + Minus", "LRMinus label");
        Require(std::string(ShortcutComboLabel(ShortcutCombo::ZlZrMinus)) == "ZL + ZR + Minus", "ZlZrMinus label");
        Require(!ShortcutComboFileText(ShortcutCombo::L3R3).has_value(), "default L3R3 deletes config file");
        Require(ShortcutComboFileText(ShortcutCombo::LRPlus) == std::optional<std::string>("l_r_plus"), "LRPlus file text");
        Require(ShortcutComboFileText(ShortcutCombo::LRMinus) == std::optional<std::string>("l_r_minus"), "LRMinus file text");
        Require(ShortcutComboFileText(ShortcutCombo::ZlZrMinus) == std::optional<std::string>("zl_zr_minus"), "ZlZrMinus file text");

        auto testCombo = [&](ShortcutCombo combo, Buttons triggerButtons) {
            Menu m = MakeMenu();
            m.SetShortcutCombo(combo);
            Require(m.ActiveShortcutCombo() == combo, "SetShortcutCombo stores combo");
            // Default L3+R3 must not open when a different combo is selected.
            if (combo != ShortcutCombo::L3R3) {
                for (int i = 0; i < 20; ++i) Step(m, both);
                Require(!m.Open(), "old L3+R3 ignored when custom menu combo active");
                Step(m, none);
            }
            for (int i = 0; i < 14; ++i) Step(m, triggerButtons);
            Require(!m.Open(), "custom combo < 0.5s does not open");
            Step(m, triggerButtons);
            Require(m.Open(), "custom combo at 0.5s opens menu");
            Step(m, none);
            for (int i = 0; i < 15; ++i) Step(m, triggerButtons);
            Require(!m.Open() && m.HoldsInput(), "custom combo closes menu and holds pad until release");
            Step(m, none);
            Require(!m.HoldsInput(), "releasing custom combo releases pad");
        };
        Buttons lrPlus; lrPlus.L = lrPlus.R = lrPlus.Plus = true;
        Buttons lrMinus; lrMinus.L = lrMinus.R = lrMinus.Minus = true;
        Buttons zlZrMinus; zlZrMinus.ZL = zlZrMinus.ZR = zlZrMinus.Minus = true;
        testCombo(ShortcutCombo::L3R3, both);
        testCombo(ShortcutCombo::LRPlus, lrPlus);
        testCombo(ShortcutCombo::LRMinus, lrMinus);
        testCombo(ShortcutCombo::ZlZrMinus, zlZrMinus);
    }

    // Unified HD texture packs (Off / Half / Full) legacy persistence compatibility.
    {
        Require(ParseHdTexturePackMode(std::nullopt, std::nullopt) == 2, "absent hd files -> Full (2)");
        Require(ParseHdTexturePackMode("1", std::nullopt) == 2, "hd_textures=1 -> Full (2)");
        Require(ParseHdTexturePackMode("0", std::nullopt) == 0, "hd_textures=0 -> Off (0)");
        Require(ParseHdTexturePackMode("0", "half") == 0, "hd_textures=0 overrides hd_texture_scale=half -> Off (0)");
        Require(ParseHdTexturePackMode("off", std::nullopt) == 0, "hd_textures=off -> Off (0)");
        Require(ParseHdTexturePackMode(std::nullopt, "half") == 1, "legacy hd_texture_scale=half -> Half (1)");
        Require(ParseHdTexturePackMode("1", "  HALF \n") == 1, "hd_textures=1 + scale=HALF -> Half (1)");
        Require(ParseHdTexturePackMode(std::nullopt, "1") == 1, "legacy hd_texture_scale=1 -> Half (1)");
        Require(ParseHdTexturePackMode(std::nullopt, "full") == 2, "legacy hd_texture_scale=full -> Full (2)");
        Require(ParseHdTexturePackMode("half", std::nullopt) == 1, "hd_textures=half -> Half (1)");
    }

    // Dedicated Save states tab (5 direct slots + default-off Quick shortcuts)
    // and ResetRow / ResetAllVisible / ConfirmModalState confirmation dialog.
    {
        std::vector<Row> rows;
        {
            Row r;
            r.Key = r.File = "hd_textures";
            r.Label = "HD texture packs";
            r.Category = "Display";
            r.Values = {{"Off", std::string("0"), 0U}, {"Half", std::string("half"), kShaderBit}, {"Full", std::nullopt, kShaderBit}};
            r.Configured = r.Current = 0; // non-default Off
            r.DefaultValue = 2;           // default Full
            rows.push_back(std::move(r));
        }
        {
            Row r;
            r.Key = r.File = "rumble";
            r.Label = "HD Rumble";
            r.Category = "Controls";
            r.Values = {{"Off", std::string("0"), 0U}, {"Light", std::string("light"), 0U},
                        {"Normal", std::nullopt, 0U}, {"Strong", std::string("strong"), 0U}};
            r.Configured = r.Current = 3; // Strong
            r.DefaultValue = 2;           // default Normal
            rows.push_back(std::move(r));
        }
        {
            Row r;
            r.Key = "button_mapping";
            r.Label = "Button mapping";
            r.Category = "Controls";
            r.Values = {{"Open", std::nullopt, 0U}};
            r.Resettable = false;
            rows.push_back(std::move(r));
        }
        {
            Row r;
            r.Key = r.File = "hidden_dev";
            r.Label = "Hidden dev";
            r.Category = "Advanced";
            r.Hidden = true;
            r.Values = {{"Off", std::nullopt, 0U}, {"On", std::string("1"), 0U}};
            r.Configured = r.Current = 1;
            r.DefaultValue = 0;
            rows.push_back(std::move(r));
        }
        for (int s = 0; s < 5; ++s) {
            Row r;
            r.Key = "savestate_slot_" + std::to_string(s);
            r.Label = s == 0 ? "Quick" : ("Slot " + std::to_string(s));
            r.Category = "Save states";
            r.Hidden = true;
            r.Values = {{"Empty", std::nullopt, 0U}};
            r.Resettable = false;
            rows.push_back(std::move(r));
        }
        {
            Row r;
            r.Key = r.File = "savestate_shortcuts";
            r.Label = "Quick shortcuts";
            r.Category = "Save states";
            r.Hidden = true;
            r.Values = {{"Off", std::nullopt, 0U}, {"L3 + L / R", std::string("1"), 0U}};
            r.Configured = r.Current = 0;
            r.DefaultValue = 0;
            rows.push_back(std::move(r));
        }

        Menu m(std::move(rows));
        Require(m.Categories().size() == 2U && m.Categories()[0] == "Display" &&
                    m.Categories()[1] == "Controls",
                "Save states tab hidden until savestate library is injected");

        for (int s = 0; s < 5; ++s) {
            Require(m.SetRowHidden("savestate_slot_" + std::to_string(s), false), "unhide save slot");
        }
        Require(m.SetRowHidden("savestate_shortcuts", false), "unhide savestate_shortcuts");
        Require(m.Categories().size() == 3U && m.Categories()[2] == "Save states",
                "dedicated Save states tab appears when unhidden");
        Require(m.Find("savestate_shortcuts")->Current == 0 &&
                    !m.Find("savestate_shortcuts")->Values[0].FileText.has_value(),
                "Quick shortcuts defaults to Off");
        Require(!m.Find("savestate_slot_0")->CanReset() && !m.Find("button_mapping")->CanReset(),
                "action-only rows report CanReset() == false");

        // ResetRow restores single row to DefaultValue & updates cycle bits.
        const auto singleReset = m.ResetRow(0U);
        Require(singleReset.has_value() && singleReset->RowIndex == 0U && singleReset->Value == 2 &&
                    m.Find("hd_textures")->Current == 2 && m.MenuBits() == kShaderBit,
                "ResetRow restores hd_textures from Off to default Full");
        Require(!m.ResetRow(0U).has_value(), "ResetRow returns nullopt when already at default");
        Require(m.ResetRow(0U, true).has_value(), "ResetRow(forceEmit=true) emits even at default");
        Require(!m.ResetRow(2U, true).has_value(), "ResetRow ignores non-resettable action row");

        // ResetAllVisible resets visible resettable rows across categories while skipping hidden rows.
        Require(m.SyncRowValue("savestate_shortcuts", 1), "enable savestate_shortcuts before reset all");
        const auto allResets = m.ResetAllVisible();
        Require(allResets.size() == 2U && m.Find("rumble")->Current == 2 &&
                    m.Find("savestate_shortcuts")->Current == 0 &&
                    m.Find("hidden_dev")->Current == 1,
                "ResetAllVisible resets visible rows across categories without touching hidden rows");

        // ConfirmModalState defaults to Cancel, waits for release, confirms only after Right + A.
        ConfirmModalState modal;
        modal.Show(ConfirmKind::ResetRow, "Reset setting", "Reset 'HD Rumble' to default?", "Reset", false, 1U);
        Require(modal.Open() && modal.FocusedButton == 0 && modal.WaitRelease,
                "ConfirmModal starts open on Cancel waiting for button release");
        Buttons pressY; pressY.Y = true;
        Require(modal.Update(pressY) == ConfirmModalState::Action::Pending && modal.WaitRelease,
                "ConfirmModal waits while trigger button Y is still held");
        Require(modal.Update(none) == ConfirmModalState::Action::Pending && !modal.WaitRelease,
                "releasing buttons arms ConfirmModal input");
        Require(modal.Update(a) == ConfirmModalState::Action::Cancelled,
                "pressing A on default Cancel focus cancels cleanly");

        modal.Show(ConfirmKind::DeleteSavestate, "Delete save state", "Delete Slot 1?", "Delete", true, 4U, 1);
        Require(modal.Update(none) == ConfirmModalState::Action::Pending, "release arms second modal");
        Buttons rightBtn; rightBtn.Right = true;
        Require(modal.Update(rightBtn) == ConfirmModalState::Action::Pending && modal.FocusedButton == 1,
                "Right moves ConfirmModal focus to destructive Confirm button");
        (void)modal.Update(none);
        Require(modal.Update(a) == ConfirmModalState::Action::Confirmed && modal.TargetSlotIndex == 1,
                "A on Confirm button returns Confirmed with target slot");
        modal.Close();
        Require(!modal.Open(), "Close resets ConfirmModal");
    }

    // Discrete multi-select wrapping, slider clamping & fast 41-step repeat,
    // separate visible hud_scale (4 presets, no Hidden) + hide_hud rows,
    // hidden fps60_lead row, single hd_textures default Full (2),
    // and 0%..40% deadzone slider defaults.
    {
        Require(kDeadzoneMinPercent == 0 && kDeadzoneMaxPercent == 40 &&
                    kDeadzoneStepCount == 41U && kDeadzoneDefaultPercent == 0,
                "deadzone slider domain spans 0%..40% in 41 1% steps defaulting to 0%");
        Require(DeadzoneIndexForPercent(-5) == 0 && DeadzoneIndexForPercent(0) == 0 &&
                    DeadzoneIndexForPercent(18) == 18 && DeadzoneIndexForPercent(40) == 40 &&
                    DeadzoneIndexForPercent(95) == 40,
                "DeadzoneIndexForPercent maps and clamps cleanly");
        Require(DeadzonePercentForIndex(-1) == 0 && DeadzonePercentForIndex(0) == 0 &&
                    DeadzonePercentForIndex(25) == 25 && DeadzonePercentForIndex(40) == 40 &&
                    DeadzonePercentForIndex(99) == 40,
                "DeadzonePercentForIndex maps and clamps cleanly");

        std::vector<Row> rawRows;
        {
            Row r;
            r.Key = "hd_textures";
            r.Label = "Texture packs";
            r.When = Applies::Now;
            r.Values = {
                {"Off", std::string("0"), 0U},
                {"Half", std::string("half"), kShaderBit},
                {"Full", std::nullopt, kShaderBit},
            };
            r.Configured = r.Current = 2;
            r.DefaultValue = 2;
            rawRows.push_back(std::move(r));
        }
        {
            Row r;
            r.Key = "hud_scale";
            r.Label = "HUD size";
            r.When = Applies::Now;
            r.Values = {
                {"Compact", std::string("compact"), 0U},
                {"Normal", std::nullopt, 0U},
                {"Large", std::string("large"), 0U},
                {"Extra large", std::string("xlarge"), 0U},
            };
            r.Configured = r.Current = 1;
            r.DefaultValue = 1;
            rawRows.push_back(std::move(r));
        }
        {
            Row r;
            r.Key = r.File = "hide_hud";
            r.Label = "Hide HUD";
            r.When = Applies::Now;
            r.Values = {{"off", std::nullopt, 0U}, {"on", std::string("1"), 0U}};
            r.Configured = r.Current = 1;
            r.DefaultValue = 0;
            r.Hidden = false;
            rawRows.push_back(std::move(r));
        }
        {
            Row r;
            r.Key = r.File = "fps60_lead";
            r.Label = "Input latency";
            r.When = Applies::Now;
            r.Values = {{"Smooth", std::string("0"), 0U}, {"Balanced", std::nullopt, kClipBit}, {"Low", std::string("1"), kTightBit}};
            r.Configured = r.Current = 1; // Balanced (HalfLead) locked globally by default
            r.DefaultValue = 1;
            r.Hidden = true;
            rawRows.push_back(std::move(r));
        }
        rawRows.push_back(BuildDeadzoneSliderRow("left_stick_deadzone", "Left stick deadzone", 0));
        rawRows.push_back(BuildDeadzoneSliderRow("right_stick_deadzone", "Right stick deadzone", 0));

        const std::array<RowPlacement, 6> placements{{
            {"hd_textures", "Display", ""},
            {"hud_scale", "Display", "Adjust on-screen HUD size"},
            {"hide_hud", "Display", "Hide in-game HUD during gameplay"},
            {"left_stick_deadzone", "Controls", "Left deadzone"},
            {"right_stick_deadzone", "Controls", "Right deadzone"},
            {"fps60_lead", "Controls", "Input latency"},
        }};

        // Verify hud_scale and hide_hud are separate visible rows while fps60_lead stays hidden even when listAll == true.
        Menu placedAll(ApplyRowPlacements(rawRows, placements, /*listAll=*/true));
        Require(placedAll.Find("hud_scale") != nullptr && !placedAll.Find("hud_scale")->Hidden &&
                    placedAll.Find("hud_scale")->Values.size() == Sm3dlNativeGame::kCtrHudScalePresetCount,
                "hud_scale is visible and holds only the 4 size presets (no Hidden value)");
        Require(placedAll.Find("hide_hud") != nullptr && !placedAll.Find("hide_hud")->Hidden &&
                    placedAll.Find("hide_hud")->Current == 1,
                "hide_hud is a separate visible Display row preserving its configured value");
        Require(placedAll.Find("fps60_lead") != nullptr && placedAll.Find("fps60_lead")->Hidden &&
                    placedAll.Find("fps60_lead")->Current == 1 && placedAll.Find("fps60_lead")->DefaultValue == 1,
                "fps60_lead stays hidden from Settings UI with Balanced (1) default");

        Menu m(ApplyRowPlacements(std::move(rawRows), placements, /*listAll=*/false));
        const Row* hd = m.Find("hd_textures");
        const Row* hs = m.Find("hud_scale");
        const Row* hh = m.Find("hide_hud");
        const Row* ldz = m.Find("left_stick_deadzone");
        const Row* rdz = m.Find("right_stick_deadzone");
        Require(hd != nullptr && !hd->Hidden && !hd->IsSlider && hd->Values.size() == 3U &&
                    hd->Current == 2 && hd->DefaultValue == 2 && hd->Values[2].Name == "Full",
                "hd_textures is a single visible discrete row defaulting to Full (2)");
        Require(hs != nullptr && !hs->Hidden && hs->Label == "HUD size" &&
                    hs->Values.size() == Sm3dlNativeGame::kCtrHudScalePresetCount &&
                    hs->Values.back().Name == "Extra large",
                "hud_scale has clean HUD size label and 4 size presets only");
        Require(hh != nullptr && !hh->Hidden && hh->Label == "Hide HUD" &&
                    hh->Values.size() == 2U && hh->Current == 1 && hh->DefaultValue == 0,
                "hide_hud is a separate visible Off/On row in Display");
        Require(ldz != nullptr && !ldz->Hidden && ldz->IsSlider && ldz->Values.size() == 41U &&
                    ldz->Values.front().Name == "0%" && ldz->Values.back().Name == "40%" &&
                    ldz->Current == 0 && ldz->DefaultValue == 0,
                "left_stick_deadzone slider spans 0%..40% with DefaultValue = 0");
        Require(rdz != nullptr && !rdz->Hidden && rdz->IsSlider && rdz->Values.size() == 41U &&
                    rdz->Values.front().Name == "0%" && rdz->Values.back().Name == "40%" &&
                    rdz->Current == 0 && rdz->DefaultValue == 0,
                "right_stick_deadzone slider spans 0%..40% with DefaultValue = 0");

        Buttons open; open.Key = true;
        Buttons left; left.Left = true;
        Buttons right; right.Right = true;
        std::optional<Change> ch;

        // Open Display -> test discrete multi-select wrapping on hd_textures (Off=0, Half=1, Full=2)
        // and verify Down reaches separate hud_scale and hide_hud rows.
        Step(m, open); Step(m, none);
        Step(m, right); Step(m, none); // enter Display
        Require(m.Rows()[m.Selected()].Key == "hd_textures", "Display starts on hd_textures");
        // Right at last (2 -> Full) wraps to 0 (Off).
        Step(m, right, &ch); Step(m, none);
        Require(ch.has_value() && m.Find("hd_textures")->Current == 0,
                "discrete multi-select Right at last wraps to 0");
        // Left at 0 (Off) wraps back to last (2 -> Full).
        Step(m, left, &ch); Step(m, none);
        Require(ch.has_value() && m.Find("hd_textures")->Current == 2,
                "discrete multi-select Left at 0 wraps to last");
        // Down steps cleanly through hud_scale -> hide_hud and wraps back to hd_textures.
        Step(m, down); Step(m, none);
        Require(m.Rows()[m.Selected()].Key == "hud_scale", "Display row 1 is separate hud_scale");
        Step(m, down); Step(m, none);
        Require(m.Rows()[m.Selected()].Key == "hide_hud", "Display row 2 is separate visible hide_hud");
        Step(m, down); Step(m, none);
        Require(m.Rows()[m.Selected()].Key == "hd_textures", "Display wraps across all 3 visible rows");

        // Navigate to Controls -> left_stick_deadzone slider (41 steps).
        Step(m, b); Step(m, none);
        Step(m, down); Step(m, none); // Controls
        Step(m, right); Step(m, none); // enter Controls
        Require(m.Rows()[m.Selected()].Key == "left_stick_deadzone", "Controls starts on left_stick_deadzone");
        // Verify Down wraps across only the two deadzone rows (fps60_lead is skipped).
        Step(m, down); Step(m, none);
        Require(m.Rows()[m.Selected()].Key == "right_stick_deadzone", "Controls row 1 is right_stick_deadzone");
        Step(m, down); Step(m, none);
        Require(m.Rows()[m.Selected()].Key == "left_stick_deadzone", "Controls skips hidden fps60_lead");

        // Slider Left at 0 stays 0; A does not jump or wrap slider.
        Step(m, left, &ch); Step(m, none);
        Require(!ch.has_value() && m.Find("left_stick_deadzone")->Current == 0,
                "slider Left at 0 clamps at 0");
        Step(m, a, &ch); Step(m, none);
        Require(!ch.has_value() && m.Find("left_stick_deadzone")->Current == 0,
                "slider A at 0 does not change or wrap");

        // Fast hold-repeat on 41-step slider (kSliderRepeatDelay=0.25, kSliderRepeatPeriod=0.04):
        // At 60 Hz (1/60s), initial press steps to 1, after 0.25s (15 frames) repeats every 0.04s (~25 steps/s),
        // reaching >= 20 steps in 1.05s and clamping cleanly at 40 within 2.0s.
        const auto step60 = [&](Buttons btns) { return m.Update(btns, 1.0 / 60.0); };
        int changesAfterHalfSec = 0;
        for (int f = 0; f < 30; ++f) {
            if (step60(right).has_value()) ++changesAfterHalfSec;
        }
        // Standard repeat (0.4s delay, 0.1s period) would yield only 2 steps in 0.5s;
        // fast slider repeat (0.25s delay, 0.04s period) yields >= 7 steps in 0.5s!
        Require(changesAfterHalfSec >= 7 && m.Find("left_stick_deadzone")->Current == changesAfterHalfSec,
                "41-step slider uses fast hold-repeat (0.25s delay, 0.04s period)");
        for (int f = 0; f < 100; ++f) {
            (void)step60(right);
        }
        Require(m.Find("left_stick_deadzone")->Current == 40,
                "holding Right scrubs 41-step slider smoothly up to 40% and clamps");
        (void)step60(none);
        // Right and A at max (40) both clamp / no-op without wrapping to 0.
        ch = step60(right);
        Require(!ch.has_value() && m.Find("left_stick_deadzone")->Current == 40,
                "slider Right at max clamps at 40");
        (void)step60(none);
        ch = step60(a);
        Require(!ch.has_value() && m.Find("left_stick_deadzone")->Current == 40,
                "slider A at max does not wrap to 0");
        (void)step60(none);

        // ResetAllVisible restores modified deadzone slider and visible hide_hud while skipping hidden fps60_lead.
        const auto resets = m.ResetAllVisible();
        Require(resets.size() == 2U && m.Find("left_stick_deadzone")->Current == 0 &&
                    m.Find("hide_hud")->Current == 0 && m.Find("fps60_lead")->Current == 1,
                "ResetAllVisible resets modified visible rows (deadzone + hide_hud) and skips hidden fps60_lead");
    }

    // RC5 polish tests: IsComboHeld, ShortcutComboUsesLRStartSelect,
    // !AnyComboButtonHeld release wait, Reset Tab vs Reset All,
    // ShowSystemMiiSettings default, Controls/Camera split, and
    // button-mapping conflict auto-swap.
    {
        // 1. IsComboHeld & ShortcutComboUsesLRStartSelect across all 4 combos.
        Require(!ShortcutComboUsesLRStartSelect(ShortcutCombo::L3R3),
                "L3+R3 does not use L/R/Start/Select");
        Require(ShortcutComboUsesLRStartSelect(ShortcutCombo::LRPlus),
                "L+R+Plus uses L/R/Start/Select");
        Require(ShortcutComboUsesLRStartSelect(ShortcutCombo::LRMinus),
                "L+R+Minus uses L/R/Start/Select");
        Require(ShortcutComboUsesLRStartSelect(ShortcutCombo::ZlZrMinus),
                "ZL+ZR+Minus uses L/R/Start/Select");

        {
            Menu m = MakeMenu();
            Buttons lrPlus; lrPlus.L = lrPlus.R = lrPlus.Plus = true;
            Buttons lrMinus; lrMinus.L = lrMinus.R = lrMinus.Minus = true;
            Buttons zlZrMinus; zlZrMinus.ZL = zlZrMinus.ZR = zlZrMinus.Minus = true;

            m.SetShortcutCombo(ShortcutCombo::L3R3);
            Require(!m.ShortcutUsesLRStartSelect(), "Menu::ShortcutUsesLRStartSelect false for L3R3");
            Require(m.IsComboHeld(both) && !m.IsComboHeld(lrPlus), "IsComboHeld matches L3R3 only");

            m.SetShortcutCombo(ShortcutCombo::LRPlus);
            Require(m.ShortcutUsesLRStartSelect(), "Menu::ShortcutUsesLRStartSelect true for LRPlus");
            Require(m.IsComboHeld(lrPlus) && !m.IsComboHeld(both), "IsComboHeld matches LRPlus only");

            // Close with L+R+Plus, release L first, then R, then Plus:
            // HoldsInput must remain true until Plus is also released so Pause never fires!
            for (int i = 0; i < 15; ++i) Step(m, lrPlus);
            Require(m.Open(), "LRPlus opens menu");
            Step(m, none);
            for (int i = 0; i < 15; ++i) Step(m, lrPlus);
            Require(!m.Open() && m.HoldsInput(), "LRPlus closes menu and holds pad");
            Buttons rPlus; rPlus.R = rPlus.Plus = true;
            Require(!m.IsComboHeld(rPlus) && m.AnyComboButtonHeld(rPlus),
                    "releasing L clears IsComboHeld while AnyComboButtonHeld stays true");
            Step(m, rPlus);
            Require(m.HoldsInput(), "releasing L 1 frame before Plus still holds pad");
            Buttons justPlus; justPlus.Plus = true;
            Step(m, justPlus);
            Require(m.HoldsInput(), "Plus alone still held keeps pad guarded from Pause");
            Step(m, none);
            Require(!m.HoldsInput(), "releasing final combo button releases pad");

            m.SetShortcutCombo(ShortcutCombo::LRMinus);
            Require(m.ShortcutUsesLRStartSelect(), "Menu::ShortcutUsesLRStartSelect true for LRMinus");
            Require(m.IsComboHeld(lrMinus) && !m.IsComboHeld(lrPlus), "IsComboHeld matches LRMinus only");
            for (int i = 0; i < 15; ++i) Step(m, lrMinus);
            Step(m, none);
            for (int i = 0; i < 15; ++i) Step(m, lrMinus);
            Require(!m.Open() && m.HoldsInput(), "LRMinus closes menu and holds pad");
            Buttons justMinus; justMinus.Minus = true;
            Step(m, justMinus);
            Require(m.HoldsInput(), "Minus still held after LRMinus close keeps pad held");
            Step(m, none);
            Require(!m.HoldsInput(), "releasing Minus releases pad");

            m.SetShortcutCombo(ShortcutCombo::ZlZrMinus);
            Require(m.ShortcutUsesLRStartSelect(), "Menu::ShortcutUsesLRStartSelect true for ZlZrMinus");
            Require(m.IsComboHeld(zlZrMinus) && !m.IsComboHeld(lrMinus), "IsComboHeld matches ZlZrMinus only");
            for (int i = 0; i < 15; ++i) Step(m, zlZrMinus);
            Step(m, none);
            for (int i = 0; i < 15; ++i) Step(m, zlZrMinus);
            Require(!m.Open() && m.HoldsInput(), "ZlZrMinus closes menu and holds pad");
            Buttons justZr; justZr.ZR = true;
            Step(m, justZr);
            Require(m.HoldsInput(), "ZR still held after ZlZrMinus close keeps pad held");
            Step(m, none);
            Require(!m.HoldsInput(), "releasing ZR releases pad");
        }

        // 2. TitleHooks::ShowSystemMiiSettings defaults to false while ShowMiiSettings and ShowMotionSettings stay true.
        {
            const auto savedHooks = StarboardCtr::GetTitleHooks();
            Require(savedHooks.ShowMiiSettings, "ShowMiiSettings stays true by default for Mii Picker");
            Require(savedHooks.ShowMotionSettings, "ShowMotionSettings stays true by default for gyro titles");
            Require(!savedHooks.ShowSystemMiiSettings,
                    "ShowSystemMiiSettings defaults to false to keep System tab uncluttered");
        }

        // 3. Reset Tab vs Reset All + Controls/Camera split.
        {
            std::vector<Row> rows;
            auto makeBool = [](const char* key, const char* cat, int cur, int defVal) {
                Row r;
                r.Key = r.File = r.Label = key;
                r.Category = cat;
                r.Values = {{"off", std::nullopt, 0U}, {"on", std::string("1"), 0U}};
                r.Configured = r.Current = cur;
                r.DefaultValue = defVal;
                r.Resettable = true;
                return r;
            };
            rows.push_back(makeBool("fxaa", "Display", 1, 0));
            rows.push_back(makeBool("distance_fog", "Display", 0, 1));
            rows.push_back(makeBool("button_hints", "Controls", 0, 1));
            rows.push_back(makeBool("motion_controls", "Camera", 0, 1));
            {
                Row r;
                r.Key = "reset_all_settings";
                r.Label = "Reset all settings";
                r.Category = "System";
                r.Values = {{"Reset", std::nullopt, 0U}};
                r.Resettable = false;
                rows.push_back(std::move(r));
            }
            {
                Row r = makeBool("dev_flag", "Advanced", 1, 0);
                r.Hidden = true;
                rows.push_back(std::move(r));
            }

            Menu m(std::move(rows));
            Require(m.Categories().size() == 4U &&
                        m.Categories()[0] == "Display" &&
                        m.Categories()[1] == "Controls" &&
                        m.Categories()[2] == "Camera" &&
                        m.Categories()[3] == "System",
                    "Controls and Camera are distinct categories alongside Display and System");
            Require(m.HasResettableInActiveCategory(), "Display has resettable rows");

            // Reset Tab on Display: resets ONLY Display rows, leaves Controls & Camera untouched.
            const auto tabResets = m.ResetActiveCategory();
            Require(tabResets.size() == 2U &&
                        m.Find("fxaa")->Current == 0 &&
                        m.Find("distance_fog")->Current == 1 &&
                        m.Find("button_hints")->Current == 0 &&
                        m.Find("motion_controls")->Current == 0 &&
                        m.Find("dev_flag")->Current == 1,
                    "ResetActiveCategory resets only active tab without touching other tabs or hidden rows");

            // System tab with only non-resettable action row reports HasResettableInActiveCategory() == false.
            m.SelectCategory(3U);
            Require(!m.HasResettableInActiveCategory(),
                    "action-only System tab reports HasResettableInActiveCategory == false");

            // Reset All resets every visible resettable row across Controls & Camera while skipping hidden rows.
            const auto allResets = m.ResetAllVisible();
            Require(allResets.size() == 2U &&
                        m.Find("button_hints")->Current == 1 &&
                        m.Find("motion_controls")->Current == 1 &&
                        m.Find("dev_flag")->Current == 1,
                    "ResetAllVisible resets remaining tabs across menu without touching hidden rows");

            // ConfirmModalState supports ConfirmKind::ResetTab distinctly from ResetAll.
            ConfirmModalState modal;
            modal.Show(ConfirmKind::ResetTab, "Reset Display",
                       "Reset all Display settings to defaults?", "Reset tab", true, 0U, 0);
            Require(modal.Open() && modal.Kind == ConfirmKind::ResetTab && modal.TargetSlotIndex == 0,
                    "ConfirmModalState stores ConfirmKind::ResetTab with category slot");
            modal.Close();

            // Camera category disappears automatically when all Camera rows are hidden.
            Require(m.SetRowHidden("motion_controls", true), "hide sole Camera row");
            Require(m.Categories().size() == 3U &&
                        m.Categories()[0] == "Display" &&
                        m.Categories()[1] == "Controls" &&
                        m.Categories()[2] == "System",
                    "empty Camera category is omitted automatically");
        }

        // 4. Button-mapping conflict auto-swap and preset labels.
        {
            Require(std::string(ButtonMappingPresetLabel(ButtonMappingPreset::Default)) == "Default",
                    "Default preset label");
            Require(std::string(ButtonMappingPresetLabel(ButtonMappingPreset::Switch3dWorld)) == "Switch / 3D World",
                    "Switch / 3D World preset label");
            Require(std::string(ButtonMappingPresetLabelForSlug(ButtonMappingPreset::Switch3dWorld, "sm3dl")) ==
                        "Switch / 3D World",
                    "sm3dl slug keeps Switch / 3D World label");
            Require(std::string(ButtonMappingPresetLabelForSlug(ButtonMappingPreset::Switch3dWorld, "other_title")) ==
                        "Switch / Modern",
                    "non-sm3dl slug displays generic Switch / Modern preset label");
            Require(std::string(ButtonMappingPresetLabel(ButtonMappingPreset::Classic)) == "Classic",
                    "Classic preset label");

            enum class PadBtn : int { None = -1, A = 0, B, X, Y, L, R, ZL, ZR, L3, R3 };
            std::array<PadBtn, 8> bindings = {
                PadBtn::A, PadBtn::B, PadBtn::X, PadBtn::Y,
                PadBtn::L, PadBtn::R, PadBtn::ZL, PadBtn::ZR,
            };

            // Binding L (index 4) to ZL (currently at index 6) auto-swaps index 6 -> L!
            const auto swap1 = RebindWithAutoSwap(bindings, 4U, PadBtn::ZL, PadBtn::None);
            Require(swap1.has_value() && *swap1 == 6U &&
                        bindings[4U] == PadBtn::ZL && bindings[6U] == PadBtn::L,
                    "RebindWithAutoSwap swaps conflicting button automatically");

            // Binding R (index 5) to unbound L3 binds cleanly with no swap.
            const auto swap2 = RebindWithAutoSwap(bindings, 5U, PadBtn::L3, PadBtn::None);
            Require(!swap2.has_value() && bindings[5U] == PadBtn::L3 && bindings[7U] == PadBtn::ZR,
                    "RebindWithAutoSwap binds unused button without disturbing other actions");

            // Self-rebind and None/out-of-range are safe no-ops.
            Require(!RebindWithAutoSwap(bindings, 4U, PadBtn::ZL, PadBtn::None).has_value(),
                    "RebindWithAutoSwap ignores self-rebind");
            Require(!RebindWithAutoSwap(bindings, 4U, PadBtn::None, PadBtn::None).has_value() &&
                        bindings[4U] == PadBtn::ZL,
                    "RebindWithAutoSwap ignores None button");
            Require(!RebindWithAutoSwap(bindings, 99U, PadBtn::A, PadBtn::None).has_value(),
                    "RebindWithAutoSwap ignores out-of-range index");

            // Resetting single button L (index 4 -> default L) auto-swaps index 6 back to ZL!
            const auto swap3 = RebindWithAutoSwap(bindings, 4U, PadBtn::L, PadBtn::None);
            Require(swap3.has_value() && *swap3 == 6U &&
                        bindings[4U] == PadBtn::L && bindings[6U] == PadBtn::ZL,
                    "single-button reset auto-swaps conflicting action back cleanly");

            // Verify zero duplicates invariant across all 8 bindings.
            bool hasDuplicate = false;
            for (size_t i = 0U; i < bindings.size(); ++i) {
                for (size_t j = i + 1U; j < bindings.size(); ++j) {
                    if (bindings[i] != PadBtn::None && bindings[i] == bindings[j]) {
                        hasDuplicate = true;
                    }
                }
            }
            Require(!hasDuplicate, "RebindWithAutoSwap preserves zero-duplicate invariant");
        }

        // 5. Shared Starboard UI localisation (all 11 languages + title callback + dynamic patterns + glyph corpus).
        {
            using Sm3dlNativeGame::CollectUiGlyphCorpus;
            using Sm3dlNativeGame::TranslateUiCStr;
            using Sm3dlNativeGame::TranslateUiDynamic;
            using Sm3dlNativeGame::TranslateUiText;
            const std::array<const char*, 11> langs = {
                "de", "fr", "es", "it", "nl", "pt", "ru", "ja", "ko", "zh-Hans", "zh-Hant"};
            for (const char* lang : langs) {
                const char* settingsTr = TranslateUiText("Settings", lang);
                Require(settingsTr != nullptr && settingsTr[0] != '\0',
                        "Settings translates for every supported language");
                const char* displayTr = TranslateUiText("Display", lang);
                Require(displayTr != nullptr && displayTr[0] != '\0',
                        "Display translates for every supported language");
                const char* controlsTr = TranslateUiText("Controls", lang);
                Require(controlsTr != nullptr && controlsTr[0] != '\0',
                        "Controls translates for every supported language");
                const char* dpadTr = TranslateUiText("D-Pad Up", lang);
                Require(dpadTr != nullptr && dpadTr[0] != '\0',
                        "D-Pad direction labels translate for every supported language");
                Require(TranslateUiText("Left stick deadzone", lang) != nullptr &&
                            TranslateUiText("Right stick deadzone", lang) != nullptr,
                        "Deadzone slider labels match shared table keys");
                Require(TranslateUiText("Player 2 joined", lang) != nullptr &&
                            TranslateUiText("Player 2 left", lang) != nullptr &&
                            TranslateUiText("Saving state...", lang) != nullptr &&
                            TranslateUiText("Loading state...", lang) != nullptr &&
                            TranslateUiText("Button mapping reset", lang) != nullptr &&
                            TranslateUiText("Rebind cancelled", lang) != nullptr,
                        "Co-op, savestate, and button-mapping toasts translate in all 11 languages");
                const std::string dynFollow = TranslateUiDynamic("Follow Switch system language (active: English)", lang);
                Require(dynFollow != "Follow Switch system language (active: English)",
                        "Dynamic Follow Switch language translates for every supported language");
                const std::string dynOvrQuick = TranslateUiDynamic("Overwrite Slot 1 with Quick save?", lang);
                Require(dynOvrQuick.find("with Quick save") == std::string::npos,
                        "Overwrite with Quick save pattern takes precedence over generic Overwrite");
                const std::string dynResetBind = TranslateUiDynamic("Reset Jump -> A", lang);
                Require(dynResetBind != "Reset Jump -> A" &&
                            dynResetBind.find(" -> ") != std::string::npos,
                        "Reset action -> button uses its own result pattern instead of Reset <tab>");
                const std::string dynBound = TranslateUiDynamic("Bound Jump -> B", lang);
                Require(dynBound != "Bound Jump -> B",
                        "Bound action -> button translates for every supported language");
                const std::string dynCopied = TranslateUiDynamic("Copied Quick to Slot 1", lang);
                Require(dynCopied != "Copied Quick to Slot 1",
                        "Copied Quick to slot translates for every supported language");
                const std::string dynPreset = TranslateUiDynamic("Preset: Classic", lang);
                Require(dynPreset != "Preset: Classic",
                        "Preset toast translates for every supported language");
            }
            Require(TranslateUiText("Settings", "en") == nullptr, "English returns nullptr (pass-through)");
            Require(std::string(TranslateUiCStr("Settings", "en")) == "Settings", "English CStr passes through");
            Require(std::string(TranslateUiCStr("Display", "de")) == "Anzeige", "German Display lookup");
            Require(std::string(TranslateUiCStr("Controls", "fr")) == "Commandes", "French Controls lookup");
            Require(std::string(TranslateUiCStr("Controls", "es")) == "Controles", "Spanish Controls lookup");
            Require(std::string(TranslateUiCStr("Controls", "it")) == "Comandi", "Italian Controls lookup");
            Require(std::string(TranslateUiCStr("Controls", "nl")) == "Besturing", "Dutch Controls lookup");
            Require(std::string(TranslateUiCStr("Controls", "pt")) == "Controlos", "Portuguese Controls lookup");
            Require(std::string(TranslateUiCStr("Controls", "ru")) == "\xD0\xA3\xD0\xBF\xD1\x80\xD0\xB0\xD0\xB2\xD0\xBB\xD0\xB5\xD0\xBD\xD0\xB8\xD0\xB5", "Russian Controls lookup");
            Require(std::string(TranslateUiCStr("Controls", "ja")) == "\xE6\x93\x8D\xE4\xBD\x9C", "Japanese Controls lookup");
            Require(std::string(TranslateUiCStr("Controls", "ko")) == "\xEC\xA1\xB0\xEC\x9E\x91", "Korean Controls lookup");
            Require(std::string(TranslateUiCStr("Controls", "zh-Hans")) == "\xE6\x93\x8D\xE4\xBD\x9C", "Simplified Chinese Controls lookup");
            Require(std::string(TranslateUiCStr("Controls", "zh-Hant")) == "\xE6\x93\x8D\xE4\xBD\x9C", "Traditional Chinese Controls lookup");
            Require(!CollectUiGlyphCorpus("ko").empty() &&
                        !CollectUiGlyphCorpus("zh-Hans").empty() &&
                        !CollectUiGlyphCorpus("zh-Hant").empty(),
                    "CollectUiGlyphCorpus supplies non-empty CJK glyph corpora");
            Require(std::string(TranslateUiCStr("Close", "fr")) == "Fermer", "French Close verb lookup");
            Require(std::string(TranslateUiCStr("Close (distance)", "fr")) == "Proche", "French Close distance lookup");
            Require(std::string(TranslateUiCStr("Close", "de")) == "Schlie\xC3\x9F""en", "German Close verb lookup");
            Require(std::string(TranslateUiCStr("Close (distance)", "de")) == "Nah", "German Close distance lookup");
            Require(TranslateUiDynamic("Follow Switch system language (active: Deutsch)", "de") ==
                        "Switch-Systemsprache folgen (aktiv: Deutsch)",
                    "Dynamic Follow Switch language translation");
            Require(TranslateUiDynamic("Hold L3 + R3 for 0.5s to open or close Settings", "fr") ==
                        "Maintenir L3 + R3 0,5 s pour ouvrir/fermer",
                    "Dynamic Hold combo translation");
            Require(TranslateUiDynamic("Overwrite Slot 2?", "de") ==
                        "Platz 2 \xC3\xBC""berschreiben?",
                    "Dynamic Overwrite slot translation");
            Require(TranslateUiDynamic("Reset Display", "de") ==
                        "Anzeige zur\xC3\xBC""cksetzen",
                    "Dynamic Reset tab translation");

            // TitleSettingsProvider::TranslateText takes precedence over shared table.
            const auto savedHooks = StarboardCtr::GetTitleHooks();
            auto custom = savedHooks;
            custom.Settings.TranslateText = [](std::string_view key, std::string_view lang) noexcept -> const char* {
                if (key == "Custom Title Row" && lang == "de") return "Eigene Zeile";
                if (key == "Display" && lang == "de") return "Titel-Anzeige";
                return nullptr;
            };
            StarboardCtr::SetTitleHooks(custom);
            Require(std::string(TranslateUiCStr("Custom Title Row", "de")) == "Eigene Zeile",
                    "Title TranslateText resolves title-specific string");
            Require(std::string(TranslateUiCStr("Display", "de")) == "Titel-Anzeige",
                    "Title TranslateText overrides shared table when non-null");
            Require(std::string(TranslateUiCStr("Controls", "de")) == "Steuerung",
                    "Null title TranslateText falls back to shared table");
            StarboardCtr::SetTitleHooks(savedHooks);
        }

        // 6. Camera -> Invert aim (Off / X / Y / Both) visibility gating, persistence, and reset.
        {
            Require(ShowRightStickAimInvertRows(true, true) &&
                        ShowRightStickAimInvertRows(true, false) &&
                        ShowRightStickAimInvertRows(false, true) &&
                        !ShowRightStickAimInvertRows(false, false),
                    "ShowRightStickAimInvertRows must hide row on titles without right-stick/motion aim");

            auto makeAimRow = []() {
                Row r;
                r.Key = r.File = "invert_aim";
                r.Label = "Invert aim";
                r.When = Applies::Now;
                r.Values = {
                    {"Off", std::nullopt, 0U},
                    {"X", std::string("x"), 0U},
                    {"Y", std::string("y"), 0U},
                    {"Both", std::string("both"), 0U},
                };
                r.Configured = r.Current = 0;
                r.DefaultValue = 0;
                r.Resettable = true;
                return r;
            };
            auto buildMenuForAim = [&](bool rightStickCamera, bool motionAim) {
                std::vector<Row> raw;
                raw.push_back(BuildDeadzoneSliderRow("left_stick_deadzone", "Left stick deadzone", 0));
                raw.push_back(makeAimRow());
                std::vector<RowPlacement> placements;
                placements.push_back({"left_stick_deadzone", "Controls", "Left deadzone"});
                if (ShowRightStickAimInvertRows(rightStickCamera, motionAim)) {
                    placements.push_back({"invert_aim", "Camera", "Flip the right-stick aiming axes"});
                }
                return Menu(ApplyRowPlacements(std::move(raw), placements, false));
            };

            // Title without right-stick camera or motion aim: row stays hidden.
            Menu hiddenMenu = buildMenuForAim(false, false);
            Require(hiddenMenu.Find("invert_aim") != nullptr && hiddenMenu.Find("invert_aim")->Hidden,
                    "Invert aim must stay hidden on titles without right-stick/motion aim");

            // Title with right-stick/motion aim: visible under Camera, default Off, persists x/y/both, resets cleanly.
            Menu aimMenu = buildMenuForAim(false, true);
            const Row* aim = aimMenu.Find("invert_aim");
            Require(aim != nullptr && !aim->Hidden && aim->Category == "Camera" && aim->Current == 0,
                    "Invert aim must be visible under Camera with default Off");
            const auto chX = aimMenu.SetRowValue("invert_aim", 1);
            Require(chX.has_value() && aimMenu.FileText(chX->RowIndex) == std::optional<std::string>("x"),
                    "Setting Invert aim to X must persist 'x'");
            const auto chY = aimMenu.SetRowValue("invert_aim", 2);
            Require(chY.has_value() && aimMenu.FileText(chY->RowIndex) == std::optional<std::string>("y"),
                    "Setting Invert aim to Y must persist 'y'");
            const auto chBoth = aimMenu.SetRowValue("invert_aim", 3);
            Require(chBoth.has_value() && aimMenu.FileText(chBoth->RowIndex) == std::optional<std::string>("both"),
                    "Setting Invert aim to Both must persist 'both'");
            aimMenu.SelectCategory(1U); // Camera
            const auto resetRes = aimMenu.ResetActiveCategory();
            Require(resetRes.size() == 1U &&
                        aimMenu.Find("invert_aim")->Current == 0 &&
                        !aimMenu.FileText(chBoth->RowIndex).has_value(),
                    "ResetActiveCategory must reset Invert aim to Off and remove config file");
        }
    }

    {
        // Settings > Display "Soft bloom" / "Depth AO" (config/post_bloom,
        // config/post_ao): read as the deko3d renderer reads them, persisted
        // as "0" / "1", and turned live through the comparison-cycle bits.
        namespace Ab = Fast::PicaAbCycle;
        Require(Ab::kBloom != Ab::kAo && (Ab::kBloom & Ab::kGrade) == 0U && (Ab::kAo & Ab::kGrade) == 0U,
                "remaster: bloom and AO have their own cycle bits");
        const Row noFile = MakeRemasterPartRow("post_ao", "Depth AO", std::nullopt, Ab::kAo, true);
        Require(noFile.File == "post_ao" && noFile.Current == 1 && noFile.Configured == 1 &&
                    noFile.DefaultValue == 1 && noFile.CanReset() && noFile.When == Applies::Now,
                "remaster: no post_ao file is on (renderer default), live, resettable");
        Require(MakeRemasterPartRow("post_ao", "Depth AO", std::string(""), Ab::kAo, true).Current == 1 &&
                    MakeRemasterPartRow("post_ao", "Depth AO", std::string("1\n"), Ab::kAo, true).Current == 1,
                "remaster: empty and '1' files are on");
        // SM3DL ships config/post_ao "0\n" in its default_config.
        const Row sm3dl = MakeRemasterPartRow("post_ao", "Depth AO", std::string("0\n"), Ab::kAo, false);
        Require(sm3dl.Current == 0 && sm3dl.Configured == 0 && sm3dl.DefaultValue == 0,
                "remaster: SM3DL's post_ao 0 reads off and resets to off with DefaultPostAoOff");
        Require(noFile.Values.size() == 2U && noFile.Values[0].FileText == std::optional<std::string>("0") &&
                    noFile.Values[1].FileText == std::optional<std::string>("1") &&
                    noFile.Values[0].CycleState == 0U && noFile.Values[1].CycleState == Ab::kAo,
                "remaster: off writes 0, on writes 1 and carries the AO bit");

        std::vector<Row> rows;
        rows.push_back(MakeRemasterPartRow("post_bloom", "Soft bloom", std::nullopt, Ab::kBloom, true));
        rows.push_back(MakeRemasterPartRow("post_ao", "Depth AO", std::string("0\n"), Ab::kAo, false));
        Menu menu(std::move(rows));
        Require(menu.MenuBits() == 0U, "remaster: no live bits before a change");
        const auto bloomOff = menu.SetRowValue("post_bloom", 0);
        Require(bloomOff.has_value() && menu.FileText(bloomOff->RowIndex) == std::optional<std::string>("0") &&
                    menu.MenuBits() == Ab::kBloom,
                "remaster: Soft bloom off persists 0 and turns the bloom bit");
        const auto aoOn = menu.SetRowValue("post_ao", 1);
        Require(aoOn.has_value() && menu.FileText(aoOn->RowIndex) == std::optional<std::string>("1") &&
                    menu.MenuBits() == (Ab::kBloom | Ab::kAo),
                "remaster: Depth AO on over a '0' file persists 1 and turns the AO bit");

        // The renderer's per-frame view (gfx_deko3d.cpp EnsureFrame): boot
        // values grade on, bloom on, AO off (SM3DL), turned by the menu bits.
        auto sw = Ab::ResolveRemasterSwitches(true, true, false, menu.MenuBits());
        Require(sw.Grade && !sw.Bloom && sw.Ao, "remaster: live bits give bloom off, AO on with the grade");
        sw = Ab::ResolveRemasterSwitches(true, true, false, 0U);
        Require(sw.Grade && sw.Bloom && !sw.Ao, "remaster: boot values without menu changes");
        sw = Ab::ResolveRemasterSwitches(true, true, true, Ab::kGrade | Ab::kAo);
        Require(!sw.Grade && !sw.Bloom && !sw.Ao, "remaster: bloom and AO never run without the grade");
        sw = Ab::ResolveRemasterSwitches(false, true, true, Ab::kGrade);
        Require(sw.Grade && sw.Bloom && sw.Ao, "remaster: Remaster look turned on live brings its parts");

        // Through the global state the renderer reads.
        Ab::gState.MenuBits.store(menu.MenuBits());
        Ab::gState.MenuTouched.store(menu.TouchedBits());
        sw = Ab::CurrentRemasterSwitches(true, true, false);
        Require(sw.Grade && !sw.Bloom && sw.Ao, "remaster: CurrentRemasterSwitches reads the menu's live bits");
        Ab::gState.MenuBits.store(0U);
        Ab::gState.MenuTouched.store(0U);

        // Reset restores the title defaults (bloom on, SM3DL AO off).
        const auto resets = menu.ResetAllVisible();
        Require(!resets.empty() && menu.Find("post_bloom")->Current == 1 && menu.Find("post_ao")->Current == 0 &&
                    menu.MenuBits() == 0U,
                "remaster: Reset all restores bloom on and SM3DL's AO off");
        Require(std::string_view(Ab::kKnownVariants[26].Name) == "bloom" &&
                    std::string_view(Ab::kKnownVariants[27].Name) == "ao" &&
                    Ab::ParseConfig("4 bloom ao").Variants.size() == 2U,
                "remaster: comparison-cycle variants bloom and ao");
    }

    {
        // Fable P2 review (Akokoo rc.9 item 3): bottom-left status toast stack
        // clears Reserve Item ring height without double-adding FPS pill height.
        Require(ComputeStatusToastBottomStack(0.0F, 0.0F, 0.0F, 0.0F, false, false) == 0.0F,
                "toast stack: plain bottom-left corner");
        Require(ComputeStatusToastBottomStack(0.0F, 32.0F, 0.0F, 0.0F, false, false) == 32.0F,
                "toast stack: stacks above FPS pill when no avoid height");
        Require(ComputeStatusToastBottomStack(0.0F, 0.0F, 149.0F, 0.0F, false, false) == 149.0F,
                "toast stack: lifts above in-course Reserve Item ring with FPS off");
        Require(ComputeStatusToastBottomStack(0.0F, 32.0F, 149.0F, 0.0F, false, false) == 149.0F,
                "toast stack: clears Reserve Item ring without redundant extra FPS lift");
        Require(ComputeStatusToastBottomStack(0.0F, 32.0F, 149.0F, 40.0F, false, false) == 189.0F,
                "toast stack: stacks update toast cleanly above lifted base");
        Require(ComputeStatusToastBottomStack(10.0F, 32.0F, 149.0F, 40.0F, false, true) == 10.0F,
                "toast stack: horizontal shift ignores bottom-left vertical lift");
        Require(ComputeStatusToastBottomStack(10.0F, 32.0F, 149.0F, 40.0F, true, false) == 72.0F,
                "toast stack: top-left overlay ignores bottom-left lift");

        // Co-op / status toast clearance above [L3]+[R3] Settings boot hint pill
        // (both direct bottom-left stacking and horizontal shift collision check).
        constexpr float kShortcutStack = 44.0F;
        constexpr float kShortcutRightX = 248.0F;
        constexpr float kGap = 6.0F;
        Require(ComputeStatusToastBottomStack(0.0F, 0.0F, 0.0F, kShortcutStack, false, false,
                                              9.0F, kShortcutRightX, kGap) == 44.0F,
                "toast stack: bottom-left co-op toast stacks cleanly above shortcut hint on Title/World Map");
        Require(ComputeStatusToastBottomStack(0.0F, 32.0F, 0.0F, kShortcutStack, false, false,
                                              9.0F, kShortcutRightX, kGap) == 76.0F,
                "toast stack: stacks above FPS pill + shortcut hint pill");
        Require(ComputeStatusToastBottomStack(0.0F, 32.0F, 149.0F, kShortcutStack, false, false,
                                              9.0F, kShortcutRightX, kGap) == 193.0F,
                "toast stack: clears both BottomLeftAvoidHeight and shortcut hint pill");
        Require(ComputeStatusToastBottomStack(0.0F, 0.0F, 0.0F, kShortcutStack, false, true,
                                              120.0F, kShortcutRightX, kGap) == 44.0F,
                "toast stack: shifted toast that overlaps shortcut hint X-span lifts above shortcut pill");
        Require(ComputeStatusToastBottomStack(0.0F, 32.0F, 0.0F, kShortcutStack, false, true,
                                              250.0F, kShortcutRightX, kGap) == 76.0F,
                "toast stack: shifted toast within gap of shortcut hint right edge lifts above pills");
        Require(ComputeStatusToastBottomStack(0.0F, 32.0F, 0.0F, kShortcutStack, false, true,
                                              260.0F, kShortcutRightX, kGap) == 0.0F,
                "toast stack: shifted toast completely right of shortcut hint stays at bottomHudLift");
        Require(ComputeStatusToastBottomStack(10.0F, 32.0F, 149.0F, kShortcutStack, true, false,
                                              9.0F, 0.0F, kGap) == 76.0F,
                "toast stack: top-left overlay stacks below top-left corner pill + top-left shortcut hint");
    }

    {
        // CJK / TW (zh-Hant) & full GB2312 (zh-Hans) font ranges & Switch pl:u fallback policy.
        using namespace Sm3dlNativeGame;
        const auto validateRangeTable = [](const uint16_t* ranges, size_t& outCodepoints,
                                           size_t& outHanzi) -> bool {
            if (ranges == nullptr) return false;
            outCodepoints = 0U;
            outHanzi = 0U;
            uint32_t prevHi = 0U;
            for (size_t i = 0U; ranges[i] != 0U; i += 2U) {
                const uint16_t lo = ranges[i];
                const uint16_t hi = ranges[i + 1U];
                if (hi == 0U || lo > hi) return false;
                if (prevHi != 0U && lo <= prevHi) return false;
                outCodepoints += static_cast<size_t>(hi - lo) + 1U;
                for (uint32_t cp = lo; cp <= hi; ++cp) {
                    if (cp >= 0x4E00U && cp <= 0x9FFFU) {
                        ++outHanzi;
                    }
                }
                prevHi = hi;
            }
            return outCodepoints > 0U;
        };

        // 1. Full GB2312-80 (zh-Hans): 6,763 hanzi including U+956F and U+7A9F.
        size_t gbTotal = 0U;
        size_t gbHanzi = 0U;
        const uint16_t* gbRanges = Gb2312SimplifiedChineseRanges();
        Require(validateRangeTable(gbRanges, gbTotal, gbHanzi),
                "cjk: GB2312 range table must be strictly sorted, non-overlapping, and zero-terminated");
        Require(gbHanzi >= 6763U, "cjk: GB2312 table must cover all 6,763 Level 1+2 Simplified Chinese hanzi");
        Require(CjkRangeContainsCodepoint(gbRanges, 0x956FU), "cjk: GB2312 must cover U+956F");
        Require(CjkRangeContainsCodepoint(gbRanges, 0x7A9FU), "cjk: GB2312 must cover U+7A9F");
        Require(CjkRangeContainsCodepoint(gbRanges, 0x7B80U) &&
                    CjkRangeContainsCodepoint(gbRanges, 0x4F53U) &&
                    CjkRangeContainsCodepoint(gbRanges, 0x4E2DU) &&
                    CjkRangeContainsCodepoint(gbRanges, 0x6587U) &&
                    CjkRangeContainsCodepoint(gbRanges, 0x3001U) &&
                    CjkRangeContainsCodepoint(gbRanges, 0xFF08U) &&
                    CjkRangeContainsCodepoint(gbRanges, 0xFF09U),
                "cjk: GB2312 must cover Simplified Chinese UI strings and CJK punctuation");

        // 2. Full Big5 Level 1 common Traditional Chinese (zh-Hant): 5,401 common hanzi.
        size_t b5Total = 0U;
        size_t b5Hanzi = 0U;
        const uint16_t* b5Ranges = Big5CommonTraditionalChineseRanges();
        Require(validateRangeTable(b5Ranges, b5Total, b5Hanzi),
                "cjk: Big5 L1 range table must be strictly sorted, non-overlapping, and zero-terminated");
        Require(b5Hanzi >= 5401U, "cjk: Big5 L1 table must cover all 5,401 common Traditional Chinese hanzi");
        const uint32_t kTwRequiredGlyphs[] = {
            0x8A2DU, 0x5B9AU, // Settings
            0x64CDU, 0x4F5CU, // Controls
            0x96D9U, 0x5BE6U, 0x9A57U, // 2P Co-op (Experimental)
            0x9707U, 0x52D5U, // HD Rumble
            0x50B7U, 0x5BB3U, // 2P Damage
            0x6416U, 0x687FU, // Stick
            0x6A94U, 0x9AD4U, 0x88E1U, 0x55CEU, // Common TW UI chars
            0x3001U, 0xFF08U, 0xFF09U, // CJK punctuation
        };
        for (const uint32_t cp : kTwRequiredGlyphs) {
            Require(CjkRangeContainsCodepoint(b5Ranges, cp),
                    "cjk: Big5 L1 table must cover SM3DL TW zh-Hant UI glyphs");
        }

        // 3. Shared UI translation corpora for zh-Hant, zh-Hans, ko, ja are non-empty and covered.
        const auto checkAllNonAsciiCovered = [](std::string_view utf8, const uint16_t* ranges) -> bool {
            const auto* p = reinterpret_cast<const unsigned char*>(utf8.data());
            const auto* end = p + utf8.size();
            size_t checked = 0U;
            while (p < end) {
                uint32_t cp = 0U;
                if (*p < 0x80U) {
                    cp = *p++;
                } else if ((*p & 0xE0U) == 0xC0U && p + 1 < end) {
                    cp = ((static_cast<uint32_t>(p[0]) & 0x1FU) << 6U) | (static_cast<uint32_t>(p[1]) & 0x3FU);
                    p += 2;
                } else if ((*p & 0xF0U) == 0xE0U && p + 2 < end) {
                    cp = ((static_cast<uint32_t>(p[0]) & 0x0FU) << 12U) |
                         ((static_cast<uint32_t>(p[1]) & 0x3FU) << 6U) |
                         (static_cast<uint32_t>(p[2]) & 0x3FU);
                    p += 3;
                } else if ((*p & 0xF8U) == 0xF0U && p + 3 < end) {
                    cp = ((static_cast<uint32_t>(p[0]) & 0x07U) << 18U) |
                         ((static_cast<uint32_t>(p[1]) & 0x3FU) << 12U) |
                         ((static_cast<uint32_t>(p[2]) & 0x3FU) << 6U) |
                         (static_cast<uint32_t>(p[3]) & 0x3FU);
                    p += 4;
                } else {
                    return false;
                }
                if (cp >= 0x4E00U && cp <= 0x9FFFU) {
                    ++checked;
                    if (!CjkRangeContainsCodepoint(ranges, cp)) {
                        return false;
                    }
                }
            }
            return checked > 50U;
        };
        const std::string twCorpus = CollectUiGlyphCorpus("zh-Hant");
        const std::string cnCorpus = CollectUiGlyphCorpus("zh-Hans");
        const std::string koCorpus = CollectUiGlyphCorpus("ko");
        const std::string jaCorpus = CollectUiGlyphCorpus("ja");
        Require(!twCorpus.empty() && !cnCorpus.empty() && !koCorpus.empty() && !jaCorpus.empty(),
                "cjk: UI glyph corpora must be non-empty for zh-Hant, zh-Hans, ko, ja");
        Require(checkAllNonAsciiCovered(twCorpus, b5Ranges),
                "cjk: every hanzi in zh-Hant shared UI corpus must be covered by Big5 L1 ranges");
        Require(checkAllNonAsciiCovered(cnCorpus, gbRanges),
                "cjk: every hanzi in zh-Hans shared UI corpus must be covered by GB2312 ranges");

        // 4. Required body font script detection includes AutoLanguageCode and rejects stale cache.
        {
            const std::array<std::string_view, 1> enOnly{"en"};
            const BodyFontScriptNeeds twAuto =
                ComputeRequiredBodyFontScripts("en", "en", "zh-Hant", enOnly);
            Require(twAuto.ZhHant && twAuto.AnyCjk() && !twAuto.ZhHans && !twAuto.Korean && !twAuto.Japanese,
                    "cjk: AutoLanguageCode=zh-Hant must mark ZhHant required even when boot/selected=en");
            const BodyFontScriptNeeds cachedEn =
                ComputeRequiredBodyFontScripts("en", "en", "en", enOnly);
            Require(!cachedEn.Satisfies(twAuto),
                    "cjk: stale preloaded script set must not satisfy newly required zh-Hant");
            Require(twAuto.Satisfies(cachedEn) && twAuto.Satisfies(twAuto),
                    "cjk: superset preloaded script set satisfies subset requirement");
            const std::array<std::string_view, 4> multiCjk{"ja", "ko", "zh-Hans", "zh-Hant"};
            const BodyFontScriptNeeds allCjk =
                ComputeRequiredBodyFontScripts("en", "zh-Hant", "zh-Hant", multiCjk);
            Require(allCjk.Japanese && allCjk.Korean && allCjk.ZhHans && allCjk.ZhHant,
                    "cjk: AvailableLanguages marks all four CJK scripts required");
            Require(RequiresSystemScriptBodyFont(twAuto, "en"),
                    "cjk: zh-Hant requires Switch system body font");
        }

        // 5. Switch pl:u merge priority and guaranteed Standard trailing fallback rules.
        {
            // Stock Switch TW dump (zh-Hant active): ZhHant -> ZhHansExt -> Standard fallback.
            const BodyFontScriptNeeds twOnly{false, false, false, false, true};
            const BodyFontSlotAvailability stockTw{true, false, false, true, true};
            const auto twPlan = BuildCjkMergePlan(twOnly, "zh-Hant", stockTw);
            Require(twPlan.size() == 3U &&
                        twPlan[0] == BodyFontMergePass{BodyFontSlot::ZhHant, BodyFontRangeGroup::ZhHant} &&
                        twPlan[1] == BodyFontMergePass{BodyFontSlot::ZhHansExt, BodyFontRangeGroup::ZhHant} &&
                        twPlan[2] == BodyFontMergePass{BodyFontSlot::Standard, BodyFontRangeGroup::ZhHant},
                    "cjk: stock Switch TW must merge ZhHant first, then ZhHansExt, then Standard fallback");

            // Missing/corrupt TW font with CN fallback + Standard: ZhHans -> ZhHansExt -> Standard.
            const BodyFontSlotAvailability fallbackTw{true, false, true, true, false};
            const auto twFallbackPlan = BuildCjkMergePlan(twOnly, "zh-Hant", fallbackTw);
            Require(twFallbackPlan.size() == 3U &&
                        twFallbackPlan[0] == BodyFontMergePass{BodyFontSlot::ZhHans, BodyFontRangeGroup::ZhHant} &&
                        twFallbackPlan[1] == BodyFontMergePass{BodyFontSlot::ZhHansExt, BodyFontRangeGroup::ZhHant} &&
                        twFallbackPlan[2] == BodyFontMergePass{BodyFontSlot::Standard, BodyFontRangeGroup::ZhHant},
                    "cjk: missing Switch TW font must fall back through ZhHans -> ZhHansExt -> Standard");

            // Unified TTF (desktop / config/menu_font.ttf): Standard alone still receives ZhHant & ZhHans.
            const BodyFontScriptNeeds cnAndTw{false, false, false, true, true};
            const BodyFontSlotAvailability unifiedOnly{true, false, false, false, false};
            const auto unifiedPlan = BuildCjkMergePlan(cnAndTw, "zh-Hans", unifiedOnly);
            Require(unifiedPlan.size() == 2U &&
                        unifiedPlan[0] == BodyFontMergePass{BodyFontSlot::Standard, BodyFontRangeGroup::ZhHans} &&
                        unifiedPlan[1] == BodyFontMergePass{BodyFontSlot::Standard, BodyFontRangeGroup::ZhHant},
                    "cjk: unified TTF must still receive full GB2312 and Big5 L1 ranges");

            // Stock Switch CN (zh-Hans active): ZhHans -> ZhHansExt -> Standard.
            const BodyFontScriptNeeds cnOnly{false, false, false, true, false};
            const BodyFontSlotAvailability stockCn{true, false, true, true, false};
            const auto cnPlan = BuildCjkMergePlan(cnOnly, "zh-Hans", stockCn);
            Require(cnPlan.size() == 3U &&
                        cnPlan[0] == BodyFontMergePass{BodyFontSlot::ZhHans, BodyFontRangeGroup::ZhHans} &&
                        cnPlan[1] == BodyFontMergePass{BodyFontSlot::ZhHansExt, BodyFontRangeGroup::ZhHans} &&
                        cnPlan[2] == BodyFontMergePass{BodyFontSlot::Standard, BodyFontRangeGroup::ZhHans},
                    "cjk: stock Switch CN must merge ZhHans -> ZhHansExt -> Standard");

            // Multi-language build with ja + zh-Hant while zh-Hant is active: defer ja so TW glyphs win first.
            const BodyFontScriptNeeds jaAndTw{true, false, false, false, true};
            Require(ShouldDeferJapaneseBaseRange(jaAndTw, "zh-Hant") &&
                        !ShouldDeferJapaneseBaseRange(jaAndTw, "ja") &&
                        !ShouldDeferJapaneseBaseRange(jaAndTw, "en"),
                    "cjk: defer Japanese base range only when Chinese UI is active");
            const auto jaTwPlan = BuildCjkMergePlan(jaAndTw, "zh-Hant", stockTw);
            Require(jaTwPlan.size() == 4U &&
                        jaTwPlan[0] == BodyFontMergePass{BodyFontSlot::ZhHant, BodyFontRangeGroup::ZhHant} &&
                        jaTwPlan[2] == BodyFontMergePass{BodyFontSlot::Standard, BodyFontRangeGroup::Japanese} &&
                        jaTwPlan[3] == BodyFontMergePass{BodyFontSlot::Standard, BodyFontRangeGroup::ZhHant},
                    "cjk: active zh-Hant must claim Traditional glyphs before deferred Standard Japanese pass");

            // Stock Switch KR (ko active): Korean -> Standard fallback.
            const BodyFontScriptNeeds koOnly{false, false, true, false, false};
            const BodyFontSlotAvailability stockKo{true, true, false, false, false};
            const auto koPlan = BuildCjkMergePlan(koOnly, "ko", stockKo);
            Require(koPlan.size() == 2U &&
                        koPlan[0] == BodyFontMergePass{BodyFontSlot::Korean, BodyFontRangeGroup::Korean} &&
                        koPlan[1] == BodyFontMergePass{BodyFontSlot::Standard, BodyFontRangeGroup::Korean},
                    "cjk: stock Switch KR must merge Korean -> Standard fallback");

            // Script probe codepoints: non-empty for primary scripts & SystemStandard, empty for ExtChineseSimplified symbol font.
            Require(!ScriptProbeCodepoints(BodyFontSlot::Standard).empty() &&
                        !ScriptProbeCodepoints(BodyFontSlot::Korean).empty() &&
                        !ScriptProbeCodepoints(BodyFontSlot::ZhHans).empty() &&
                        !ScriptProbeCodepoints(BodyFontSlot::ZhHant).empty() &&
                        !ScriptProbeCodepoints(BodyFontSlot::SystemStandard).empty() &&
                        ScriptProbeCodepoints(BodyFontSlot::ZhHansExt).empty(),
                    "cjk: script probe codepoint policy matches Switch shared font contents");

            // Custom Latin config/menu_font.ttf + Switch pl:u CJK shared-font merge policy.
            const BodyFontScriptNeeds latinOnly{};
            Require(!ShouldLoadSwitchSharedFonts(true, latinOnly) &&
                        ShouldLoadSwitchSharedFonts(false, latinOnly) &&
                        ShouldLoadSwitchSharedFonts(true, twOnly) &&
                        ShouldLoadSwitchSharedFonts(true, cnOnly) &&
                        ShouldLoadSwitchSharedFonts(true, koOnly) &&
                        ShouldLoadSwitchSharedFonts(true, BodyFontScriptNeeds{true, false, false, false, false}),
                    "cjk: Switch pl:u CJK shared fonts must still load when custom menu_font.ttf is active");

            // Custom Latin menu_font.ttf in Japanese UI merges SystemStandard (pl:u FontStandard) for Kana/Kanji.
            const BodyFontScriptNeeds jaOnly{true, false, false, false, false};
            const BodyFontSlotAvailability customPlusSysJa{true, false, false, false, false, true};
            const auto customJaPlan = BuildCjkMergePlan(jaOnly, "ja", customPlusSysJa);
            Require(customJaPlan.size() == 1U &&
                        customJaPlan[0] == BodyFontMergePass{BodyFontSlot::SystemStandard, BodyFontRangeGroup::Japanese},
                    "cjk: custom Latin menu_font.ttf in ja UI must merge Switch pl:u SystemStandard Japanese glyphs");

            // Custom Latin menu_font.ttf in multi-CJK (ja + zh-Hant) while zh-Hant active:
            // authentic ZhHant + ZhHansExt win first, then SystemStandard Japanese + ZhHant fallback.
            const BodyFontSlotAvailability customPlusSysTw{true, false, false, true, true, true};
            const auto customJaTwPlan = BuildCjkMergePlan(jaAndTw, "zh-Hant", customPlusSysTw);
            Require(customJaTwPlan.size() >= 4U &&
                        customJaTwPlan[0] == BodyFontMergePass{BodyFontSlot::ZhHant, BodyFontRangeGroup::ZhHant} &&
                        customJaTwPlan[1] == BodyFontMergePass{BodyFontSlot::ZhHansExt, BodyFontRangeGroup::ZhHant} &&
                        customJaTwPlan[2] == BodyFontMergePass{BodyFontSlot::SystemStandard, BodyFontRangeGroup::Japanese} &&
                        customJaTwPlan[3] == BodyFontMergePass{BodyFontSlot::SystemStandard, BodyFontRangeGroup::ZhHant},
                    "cjk: custom menu_font.ttf + pl:u in zh-Hant must merge ZhHant -> ZhHansExt -> SystemStandard");

            // Same custom Latin menu_font.ttf when ja is active puts SystemStandard Japanese before ZhHant.
            const auto customJaActivePlan = BuildCjkMergePlan(jaAndTw, "ja", customPlusSysTw);
            Require(customJaActivePlan.size() >= 3U &&
                        customJaActivePlan[0] == BodyFontMergePass{BodyFontSlot::SystemStandard, BodyFontRangeGroup::Japanese} &&
                        customJaActivePlan[1] == BodyFontMergePass{BodyFontSlot::ZhHant, BodyFontRangeGroup::ZhHant},
                    "cjk: custom menu_font.ttf + pl:u in ja must merge SystemStandard Japanese before ZhHant");
        }

        // 6. Regional game-font archive and message-font fallback candidates.
        {
            const auto configured = StarboardCtr::TitleIdentity{}.GameFontArchives();
            const auto expanded = ExpandGameFontArchiveCandidates(configured);
            Require(expanded.size() == configured.size() + 3U &&
                        expanded[0] == configured[0] &&
                        expanded[expanded.size() - 3U] == "LocalizedData/TwEnglish/LayoutData/Font.szs" &&
                        expanded[expanded.size() - 2U] == "LocalizedData/TwChinese/LayoutData/Font.szs" &&
                        expanded[expanded.size() - 1U] == "LocalizedData/CnChinese/LayoutData/Font.szs",
                    "cjk: SM3DL archive expansion preserves configured order and adds TW/CN regional fallbacks");
            const auto textNames = BuildTextFontNameCandidates("MessageFont18.bcfnt");
            Require(textNames.size() == 5U &&
                        textNames[0] == "MessageFont18.bcfnt" &&
                        textNames[1] == "MessageFont16.bcfnt" &&
                        textNames[2] == "MessageFont20.bcfnt" &&
                        textNames[3] == "MessageFont14.bcfnt" &&
                        textNames[4] == "@largest-font",
                    "cjk: message font candidate chain handles regional MessageFont16/20/14/@largest-font fallbacks");
        }
    }

    // Rolling Auto-Savestate Settings row persistence, reset, and 12-language UI i18n.
    {
        Require(ParseAutoSaveIntervalIndex(std::nullopt) == 0 &&
                    ParseAutoSaveIntervalIndex("0") == 0 &&
                    ParseAutoSaveIntervalIndex("off") == 0 &&
                    ParseAutoSaveIntervalIndex("1") == 1 &&
                    ParseAutoSaveIntervalIndex("3") == 2 &&
                    ParseAutoSaveIntervalIndex("5") == 3 &&
                    ParseAutoSaveIntervalIndex("10") == 4 &&
                    ParseAutoSaveIntervalIndex(" 5\n") == 3 &&
                    ParseAutoSaveIntervalIndex("15") == 4,
                "autosave: ParseAutoSaveIntervalIndex parses config/autosave_interval_min cleanly");
        Require(AutoSaveIntervalMinutesForIndex(0) == 0 &&
                    AutoSaveIntervalMinutesForIndex(1) == 1 &&
                    AutoSaveIntervalMinutesForIndex(2) == 3 &&
                    AutoSaveIntervalMinutesForIndex(3) == 5 &&
                    AutoSaveIntervalMinutesForIndex(4) == 10,
                "autosave: AutoSaveIntervalMinutesForIndex maps Off/1/3/5/10 min");

        std::vector<Row> rows;
        {
            Row r;
            r.Key = r.File = "autosave_interval_min";
            r.Label = "Auto-save interval";
            r.Category = "Save states";
            r.When = Applies::Now;
            r.Values = {
                {"Off", std::nullopt, 0U},
                {"1 min", std::string("1"), 0U},
                {"3 min", std::string("3"), 0U},
                {"5 min", std::string("5"), 0U},
                {"10 min", std::string("10"), 0U},
            };
            r.Configured = r.Current = 0;
            r.DefaultValue = 0;
            r.Resettable = true;
            rows.push_back(std::move(r));
        }
        Menu menu(std::move(rows));
        const auto ch1 = menu.SetRowValue("autosave_interval_min", 1);
        const auto ch2 = menu.SetRowValue("autosave_interval_min", 2);
        const auto ch3 = menu.SetRowValue("autosave_interval_min", 3);
        const auto ch4 = menu.SetRowValue("autosave_interval_min", 4);
        Require(ch1.has_value() && ch2.has_value() && ch3.has_value() && ch4.has_value() &&
                    menu.Find("autosave_interval_min")->Values[1].FileText == std::optional<std::string>("1") &&
                    menu.Find("autosave_interval_min")->Values[2].FileText == std::optional<std::string>("3") &&
                    menu.Find("autosave_interval_min")->Values[3].FileText == std::optional<std::string>("5") &&
                    menu.Find("autosave_interval_min")->Values[4].FileText == std::optional<std::string>("10") &&
                    menu.FileText(ch4->RowIndex) == std::optional<std::string>("10"),
                "autosave: autosave_interval_min row persists 1/3/5/10");
        const auto resetChanges = menu.ResetActiveCategory();
        Require(resetChanges.size() == 1U &&
                    menu.Find("autosave_interval_min")->Current == 0 &&
                    !menu.FileText(ch4->RowIndex).has_value(),
                "autosave: ResetActiveCategory resets autosave_interval_min to Off and deletes config file");

        using namespace Sm3dlNativeGame;
        constexpr std::array<const char*, 11> kNonEnLangs{
            "de", "fr", "es", "it", "nl", "pt", "ru", "ja", "ko", "zh-Hans", "zh-Hant",
        };
        constexpr std::array<const char*, 11> kRequiredKeys{
            "Auto-save interval",
            "Auto-saved",
            "Periodically save in the background to rolling Auto 1-3 slots",
            "Rolling auto-save slot - enable Auto-save interval below",
            "Waiting for next auto-save",
            "Press A or X to load, R to copy to a slot, or Y to delete",
            "Copy Auto save to slot",
            "Copy Auto save",
            "Auto slot is empty",
            "Could not copy Auto save",
            "1 min",
        };
        for (const char* lang : kNonEnLangs) {
            for (const char* key : kRequiredKeys) {
                const char* tr = TranslateUiText(key, lang);
                const std::string msg =
                    std::string("autosave i18n missing static key '") + key + "' for " + lang;
                Require(tr != nullptr && tr[0] != '\0', msg.c_str());
            }
            const std::string copied = TranslateUiDynamic("Copied Auto 1 to Slot 1", lang);
            const std::string overwrite = TranslateUiDynamic("Overwrite Slot 2 with Auto 1?", lang);
            const std::string justNow = TranslateUiDynamic("Just now  14:32", lang);
            const std::string minsAgo = TranslateUiDynamic("3m ago  14:29", lang);
            const std::string hrsAgo = TranslateUiDynamic("2h ago  12:32", lang);
            const std::string dynMsg =
                std::string("autosave i18n dynamic templates must translate for ") + lang;
            Require(copied != "Copied Auto 1 to Slot 1" &&
                        overwrite != "Overwrite Slot 2 with Auto 1?" &&
                        justNow != "Just now  14:32" &&
                        minsAgo != "3m ago  14:29" &&
                        hrsAgo != "2h ago  12:32",
                    dynMsg.c_str());
        }
        Require(TranslateUiText("Auto-save interval", "en") == nullptr &&
                    TranslateUiDynamic("Auto-save interval", "en") == "Auto-save interval",
                "autosave i18n keeps English source text verbatim for en");
    }

    // Settings menu architecture: steady full-height Switch card (~82.4% height at 720p & 1080p),
    // native `>` drill-down sub-pages (Graphics, HUD, Sticks, Updates), zero-scrollbar
    // across every tab and every sub-page, Show HUD backwards-compatible persistence & disabled
    // child state, Camera progressive disclosure, Save states Manual/Rewind, Dev Options unlock,
    // and 12-language CJK i18n.
    {
        namespace Ab = Fast::PicaAbCycle;

        auto makeBoolRow = [](std::string key, std::string label, bool on, uint32_t bit,
                              std::optional<std::string> offText = std::nullopt,
                              std::string onText = "1") {
            Row r;
            r.Key = key;
            r.File = std::move(key);
            r.Label = std::move(label);
            r.When = Applies::Now;
            const bool defaultOn = offText.has_value();
            r.Values = {{"off", std::move(offText), 0U}, {"on", std::move(onText), bit}};
            r.Configured = r.Current = on ? 1 : 0;
            r.DefaultValue = defaultOn ? 1 : 0;
            r.Resettable = true;
            return r;
        };

        auto makeFullRawRows = [&](bool postGradeOn, bool defaultPostAoOff, bool motionOn,
                                   bool devUnlocked) {
            std::vector<Row> rows;
            {
                Row fps;
                fps.Key = fps.File = "fps60";
                fps.Label = "Frame rate";
                fps.When = Applies::NextStart;
                fps.Values = {{"30 FPS", std::string("0"), 0U}, {"60 FPS", std::nullopt, 0U}};
                fps.Configured = fps.Current = 1;
                fps.DefaultValue = 1;
                rows.push_back(std::move(fps));
            }
            rows.push_back(MakeSubPageLinkRow("subpage_graphics", "Graphics", "graphics"));
            rows.push_back(MakeSubPageLinkRow("subpage_hud", "HUD", "hud"));
            rows.push_back(MakeSubPageLinkRow("subpage_controls_tuning", "Sticks", "controls_tuning"));
            rows.push_back(MakeSubPageLinkRow("subpage_updates", "Updates", "updates"));
            rows.push_back(makeBoolRow("ui_upscale", "2D artwork upscale", true, Ab::kUiUpscale, std::string("0")));
            rows.push_back(makeBoolRow("fxaa", "Anti-aliasing (FXAA)", false, Ab::kFxaa));
            rows.push_back(makeBoolRow("post_grade", "Remaster grading", postGradeOn, Ab::kGrade));
            rows.push_back(MakeRemasterPartRow("post_bloom", "Bloom", std::nullopt, Ab::kBloom, true));
            rows.push_back(MakeRemasterPartRow("post_ao", "Ambient occlusion",
                                               defaultPostAoOff ? std::optional<std::string>("0") : std::nullopt,
                                               Ab::kAo, !defaultPostAoOff));
            rows.push_back(makeBoolRow("distance_fog", "Distance fog", true, 0U, std::string("0")));
            rows.push_back(makeBoolRow("hd_textures", "HD textures", true, Ab::kHdTextures, std::string("0")));
            rows.push_back(makeBoolRow("hud_overlay", "HUD relocation", true, 0U, std::string("0")));
            {
                Row hs;
                hs.Key = "hud_scale";
                hs.Label = "HUD size";
                hs.Values = {{"Compact", std::string("compact"), 0U},
                             {"Normal", std::nullopt, 0U},
                             {"Large", std::string("large"), 0U},
                             {"Extra large", std::string("xlarge"), 0U}};
                hs.Configured = hs.Current = 1;
                hs.DefaultValue = 1;
                rows.push_back(std::move(hs));
            }
            {
                // Show HUD (inverted persistence via config/hide_hud: Off writes "1", On deletes file).
                Row sh;
                sh.Key = sh.File = "hide_hud";
                sh.Label = "Show HUD";
                sh.When = Applies::Now;
                sh.Values = {{"off", std::string("1"), 0U}, {"on", std::nullopt, 0U}};
                sh.Configured = sh.Current = 1;
                sh.DefaultValue = 1;
                sh.Resettable = true;
                rows.push_back(std::move(sh));
            }
            rows.push_back(makeBoolRow("bottom_screen_style", "Map display", false, 0U));
            rows.push_back(makeBoolRow("fps_counter", "FPS counter", false, 0U));
            rows.push_back(BuildDeadzoneSliderRow("left_stick_deadzone", "Left stick deadzone", 0));
            rows.push_back(BuildDeadzoneSliderRow("right_stick_deadzone", "Right stick deadzone", 0));
            {
                Row bm;
                bm.Key = "button_mapping";
                bm.Label = "Button mapping";
                bm.Values = {{"Open", std::nullopt, 0U}};
                bm.Resettable = false;
                rows.push_back(std::move(bm));
            }
            rows.push_back(makeBoolRow("rumble", "Rumble", true, 0U, std::string("0")));
            rows.push_back(makeBoolRow("button_hints", "Button hints", true, 0U, std::string("0")));
            {
                Row mc;
                mc.Key = mc.File = "menu_combo";
                mc.Label = "Menu shortcut";
                mc.Values = {{"L3 + R3", std::nullopt, 0U},
                             {"L + R + Plus", std::string("l_r_plus"), 0U}};
                mc.Configured = mc.Current = 0;
                mc.DefaultValue = 0;
                rows.push_back(std::move(mc));
            }
            rows.push_back(makeBoolRow("camera_zoom", "Camera distance", false, 0U));
            rows.push_back(makeBoolRow("invert_camera", "Invert camera", false, 0U));
            rows.push_back(makeBoolRow("invert_aim", "Invert aim", false, 0U));
            rows.push_back(makeBoolRow("motion_controls", "Motion controls", motionOn, 0U, std::string("0")));
            rows.push_back(makeBoolRow("gyro_sensitivity", "Gyro sensitivity", false, 0U));
            rows.push_back(makeBoolRow("invert_gyro", "Invert gyro", false, 0U));
            rows.push_back(makeBoolRow("audio_volume", "Overall volume", true, 0U, std::string("0")));
            rows.push_back(makeBoolRow("audio_music_volume", "Music", true, 0U, std::string("0")));
            rows.push_back(makeBoolRow("audio_sfx_volume", "Sound effects", true, 0U, std::string("0")));
            for (int s = 0; s < 5; ++s) {
                Row slot;
                slot.Key = "savestate_slot_" + std::to_string(s);
                slot.Label = s == 0 ? "Quick" : ("Slot " + std::to_string(s));
                slot.Values = {{"Empty", std::nullopt, 0U}};
                slot.Resettable = false;
                rows.push_back(std::move(slot));
            }
            {
                Row strip;
                strip.Key = "savestate_rewind_strip";
                strip.Label = "Rewind";
                strip.Values = {{"", std::nullopt, 0U}};
                strip.Resettable = false;
                rows.push_back(std::move(strip));
            }
            rows.push_back(makeBoolRow("autosave_interval_sec", "Auto-save interval", false, 0U));
            rows.push_back(makeBoolRow("autosave_max_keep", "Snapshots kept", false, 0U));
            rows.push_back(makeBoolRow("autosave_toast", "Auto-save notice", false, 0U));
            rows.push_back(makeBoolRow("savestate_shortcuts", "Quick slot shortcuts", false, 0U));
            rows.push_back(makeBoolRow("language", "Language", false, 0U));
            rows.push_back(makeBoolRow("mii", "Active Mii", false, 0U));
            {
                Row editMii;
                editMii.Key = "edit_miis";
                editMii.Label = "Switch Mii Editor";
                editMii.Values = {{"Open", std::nullopt, 0U}};
                editMii.Resettable = false;
                rows.push_back(std::move(editMii));
            }
            rows.push_back(makeBoolRow("auto_update_check", "Auto-check on launch", true, 0U, std::string("0")));
            {
                Row chan;
                chan.Key = chan.File = "update_channel";
                chan.Label = "Update channel";
                chan.Values = devUnlocked
                                  ? std::vector<Value>{{"Stable", std::nullopt, 0U}, {"Pre-release", std::string("prerelease"), 0U}}
                                  : std::vector<Value>{{"Stable", std::nullopt, 0U}};
                chan.Resettable = devUnlocked;
                rows.push_back(std::move(chan));
            }
            {
                Row ver;
                ver.Key = "update_version";
                ver.Label = "Version";
                ver.Hidden = !devUnlocked;
                ver.Values = {{"Channel latest", std::nullopt, 0U}};
                ver.Resettable = false;
                rows.push_back(std::move(ver));
            }
            {
                Row upd;
                upd.Key = "check_updates";
                upd.Label = "Check for updates";
                upd.Values = {{"Update", std::nullopt, 0U}};
                upd.Resettable = false;
                rows.push_back(std::move(upd));
            }
            {
                Row rst;
                rst.Key = "reset_all_settings";
                rst.Label = "Reset all settings";
                rst.Values = {{"Reset", std::nullopt, 0U}};
                rst.Resettable = false;
                rows.push_back(std::move(rst));
            }
            return rows;
        };

        auto countInCategory = [](const Menu& menu, std::string_view catName) -> size_t {
            const auto& cats = menu.Categories();
            for (size_t c = 0U; c < cats.size(); ++c) {
                if (cats[c] != catName) continue;
                size_t count = 0U;
                for (size_t i = 0U; i < menu.Rows().size(); ++i) {
                    if (menu.ListedInCategory(i, c)) ++count;
                }
                return count;
            }
            return 0U;
        };

        auto countInSubPage = [](const Menu& menu, std::string_view catName, std::string_view subPageId) -> size_t {
            const auto& cats = menu.Categories();
            for (size_t c = 0U; c < cats.size(); ++c) {
                if (cats[c] != catName) continue;
                size_t count = 0U;
                for (size_t i = 0U; i < menu.Rows().size(); ++i) {
                    if (menu.ListedInSubPage(i, c, subPageId)) ++count;
                }
                return count;
            }
            return 0U;
        };

        // 0. Steady full-height Switch card geometry (~82.4% viewport height at BOTH 720p & 1080p),
        // completely invariant to active tab row count (3..8 rows)!
        {
            const auto ref720 = ComputeMenuLayoutMetrics(1280.0F, 720.0F, true, 5U, 3U);
            const auto ref1080 = ComputeMenuLayoutMetrics(1920.0F, 1080.0F, true, 5U, 3U);
            Require(ref720.SlotCount == 8U && ref1080.SlotCount == 8U &&
                        ref720.PanelHeight >= 720.0F * 0.80F && ref720.PanelHeight <= 720.0F * 0.85F &&
                        ref1080.PanelHeight >= 1080.0F * 0.80F && ref1080.PanelHeight <= 1080.0F * 0.85F,
                    "full-height card: panel sits steadily at ~82% viewport height at 720p and 1080p");
            for (const size_t maxR : {size_t{3U}, size_t{5U}, size_t{6U}, size_t{8U}, size_t{12U}}) {
                for (const size_t tabR : {size_t{2U}, size_t{4U}, size_t{6U}, size_t{8U}}) {
                    const auto m720 = ComputeMenuLayoutMetrics(1280.0F, 720.0F, true, maxR, tabR);
                    const auto m1080 = ComputeMenuLayoutMetrics(1920.0F, 1080.0F, true, maxR, tabR);
                    Require(m720.PanelHeight == ref720.PanelHeight && m720.RowStep == 52.0F &&
                                m1080.PanelHeight == ref1080.PanelHeight && m1080.RowStep == 78.0F,
                            "full-height card: PanelHeight never shrinks when tabs have fewer rows");
                }
            }
            std::printf("sm3dl_native_settings_menu_tests: card geometry 720p=%.0fx%.0f (%.1f%%) 1080p=%.0fx%.0f (%.1f%%)\n",
                        static_cast<double>(ref720.PanelWidth), static_cast<double>(ref720.PanelHeight),
                        static_cast<double>(ref720.PanelHeight / 720.0F * 100.0F),
                        static_cast<double>(ref1080.PanelWidth), static_cast<double>(ref1080.PanelHeight),
                        static_cast<double>(ref1080.PanelHeight / 1080.0F * 100.0F));
        }

        auto requireZeroScrollAllTabsAndSubPages = [&](const Menu& menu, const char* label) {
            const size_t maxRows = menu.MaxCategoryRowCount();
            Require(maxRows <= MenuLayoutMetrics::kMaxVisibleSlots,
                    (std::string(label) + ": MaxCategoryRowCount must fit without scrolling").c_str());
            for (size_t c = 0U; c < menu.Categories().size(); ++c) {
                size_t tabRows = 0U;
                std::vector<std::string> subPages;
                for (size_t i = 0U; i < menu.Rows().size(); ++i) {
                    if (menu.ListedInCategory(i, c)) {
                        ++tabRows;
                        if (menu.Rows()[i].IsSubPageLink()) {
                            subPages.push_back(menu.Rows()[i].OpensSubPage);
                        }
                    }
                }
                const auto checkView = [&](size_t viewRows, const std::string& tag) {
                    const auto m720 = ComputeMenuLayoutMetrics(1280.0F, 720.0F, true, maxRows, viewRows);
                    const auto m1080 = ComputeMenuLayoutMetrics(1920.0F, 1080.0F, true, maxRows, viewRows);
                    Require(!m720.Scrollable && !m720.ShowScrollbar && !m720.ShowHeaderCounter &&
                                m720.RowStep == 52.0F && m720.PanelHeight <= 720.0F * 0.86F,
                            (tag + " 720p: zero scrollbar & full row height").c_str());
                    Require(!m1080.Scrollable && !m1080.ShowScrollbar && !m1080.ShowHeaderCounter &&
                                m1080.RowStep == 78.0F && m1080.PanelHeight <= 1080.0F * 0.86F,
                            (tag + " 1080p: zero scrollbar & full row height").c_str());
                };
                checkView(tabRows, std::string(label) + " " + menu.Categories()[c]);
                for (const std::string& sp : subPages) {
                    size_t spRows = 0U;
                    for (size_t i = 0U; i < menu.Rows().size(); ++i) {
                        if (menu.ListedInSubPage(i, c, sp)) ++spRows;
                    }
                    Require(spRows > 0U && spRows <= MenuLayoutMetrics::kMaxVisibleSlots,
                            (std::string(label) + " " + menu.Categories()[c] + ">" + sp + ": non-empty & <= 8 rows").c_str());
                    checkView(spRows, std::string(label) + " " + menu.Categories()[c] + ">" + sp);
                }
            }
        };

        // 1. Profile A: Single-screen 30Hz (with 1 title Display row + 1 title Controls row).
        {
            StandardPlacementProfile prof{};
            prof.Native60Hz = false;
            prof.SingleScreen = true;
            prof.HasLowerHud = true;
            prof.HasHudOverlay = true;
            prof.ShowDistanceFogSetting = true;
            prof.RightStickTurnsCamera = true;
            prof.ShowMotionSettings = true;
            prof.HasRumble = true;
            prof.ShowSystemMii = false;
            prof.HasSwitchMiiEditor = true;
            prof.HasSwitchUpdater = true;
            prof.HasMultiLanguage = true;

            auto raw = makeFullRawRows(true, true, true, false);
            raw.push_back(makeBoolRow("title_display_opt", "Title display", false, 0U));
            raw.push_back(makeBoolRow("title_coop", "Co-op", false, 0U));
            std::vector<TitleRowPlacement> titleRows{
                {"title_display_opt", "Display", "Title display option", false},
                {"title_coop", "Controls", "Two-player co-op", false},
            };
            const auto placements = BuildStandardRowPlacements(prof, titleRows);
            Menu menu(ApplyRowPlacements(std::move(raw), placements, false));
            SyncHudSubrowState(menu);
            SyncCameraMotionSubrowVisibility(menu);
            ApplySavestateSubViewVisibility(menu, true, SavestateSubView::Manual);

            Require(menu.Find("visual_style") == nullptr, "visual_style is completely removed");
            Require(menu.Find("fps60_lead") == nullptr, "Input latency (fps60_lead) is completely removed from Settings");
            Require(countInCategory(menu, "Display") == 6U, "single-screen: Display has 6 top-level rows (5 built-in + 1 title)");
            Require(countInSubPage(menu, "Display", "graphics") == 6U, "single-screen: Display > Graphics has 6 individually customisable rows");
            Require(countInSubPage(menu, "Display", "hud") == 3U, "single-screen: Display > HUD has 3 rows (Show HUD, HUD size, HUD relocation)");
            Require(countInCategory(menu, "Controls") == 6U,
                    "single-screen: Controls has 6 top-level rows (Button mapping, Rumble, Co-op, Button hints, Menu shortcut, Sticks)");
            Require(menu.Find("menu_combo") != nullptr && menu.Find("menu_combo")->Category == "Controls" &&
                        menu.Find("menu_combo")->SubPage.empty(),
                    "single-screen: Menu shortcut sits cleanly on its own top-level Controls row");
            Require(countInSubPage(menu, "Controls", "controls_tuning") == 2U,
                    "single-screen: Controls > Sticks has 2 rows (Left/Right stick deadzones only)");
            // Verify zero '&' in ANY visible row label or description, and zero 'Input latency' / 'Left/Right to scrub'!
            for (const auto& r : menu.Rows()) {
                Require(r.Label.find('&') == std::string::npos,
                        (std::string("row label contains '&': ") + r.Label).c_str());
                Require(r.Description.find('&') == std::string::npos,
                        (std::string("row description contains '&': ") + r.Description).c_str());
                Require(r.Label != "Input latency", "Input latency must not appear in Settings UI");
                Require(r.Description.find("Left/Right") == std::string::npos,
                        (std::string("redundant Left/Right hint in description: ") + r.Description).c_str());
            }
            Require(countInCategory(menu, "Camera") == 6U, "single-screen: Camera has 6 rows with motion ON");
            Require(countInCategory(menu, "Audio") == 3U, "single-screen: Audio has 3 rows");
            Require(countInCategory(menu, "Save states") == 6U, "single-screen: Save states Manual has 6 rows");
            Require(countInCategory(menu, "System") == 3U, "single-screen: System has 3 top-level rows (Language, Updates >, Reset all)");
            Require(countInSubPage(menu, "System", "updates") == 3U, "single-screen: System > Updates has 3 rows (dev locked)");
            Require(countInCategory(menu, "Advanced") == 0U, "single-screen: Advanced hidden by default");
            requireZeroScrollAllTabsAndSubPages(menu, "single-screen-manual");

            // Sub-page navigation flow: Open menu -> Enter Display -> move to Graphics > -> A enters ->
            // edit FXAA -> B returns to exact Graphics > row -> SelectCategory exits sub-page cleanly!
            Buttons openBtn{}; openBtn.Key = true;
            Buttons rightBtn{}; rightBtn.Right = true;
            Buttons leftBtn{}; leftBtn.Left = true;
            std::optional<Change> ch;
            Step(menu, openBtn); Step(menu, none);
            Require(menu.Open() && menu.SidebarFocused(), "subpage nav: opens in sidebar");
            Step(menu, rightBtn); Step(menu, none);
            Require(!menu.SidebarFocused() && !menu.InSubPage() && menu.Rows()[menu.Selected()].Key == "fps60",
                    "subpage nav: enters Display on Frame rate");
            Step(menu, down); Step(menu, none);
            const size_t graphicsParentIdx = menu.Selected();
            Require(menu.Rows()[graphicsParentIdx].Key == "subpage_graphics" &&
                        menu.Rows()[graphicsParentIdx].IsSubPageLink() &&
                        !menu.Rows()[graphicsParentIdx].CanReset(),
                    "subpage nav: Down focuses Graphics > link row");
            // Left/Right on a sub-page link row must be a no-op.
            Step(menu, rightBtn, &ch); Step(menu, none);
            Step(menu, leftBtn, &ch); Step(menu, none);
            Require(!menu.InSubPage() && !ch.has_value(), "subpage nav: Left/Right on link row does not enter or mutate");
            // A enters Display > Graphics sub-page!
            Step(menu, a, &ch); Step(menu, none);
            Require(menu.InSubPage() && menu.ActiveSubPage() == "graphics" &&
                        menu.ActiveSubPageLabel() == "Graphics" && !ch.has_value() &&
                        menu.Rows()[menu.Selected()].Key == "fxaa",
                    "subpage nav: A enters Display > Graphics focused on FXAA");
            Require(FormatGraphicsSubPageSummary(menu) == "Grade, Bloom",
                    "graphics summary: default shows 'Grade, Bloom'");
            // Toggle FXAA on live inside Graphics sub-page -> MenuBits() & summary update live!
            Step(menu, a, &ch); Step(menu, none);
            Require(ch.has_value() && menu.Find("fxaa")->Current == 1 &&
                        (menu.MenuBits() & Ab::kFxaa) != 0U &&
                        FormatGraphicsSubPageSummary(menu) == "FXAA, Grade, Bloom",
                    "graphics subpage: toggling FXAA updates MenuBits and summary to 'FXAA, Grade, Bloom'");
            // Turn AO on too -> 4 active items collapse cleanly to 'FXAA, Grade, +2'.
            Require(menu.SetRowValue("post_ao", 1).has_value() &&
                        FormatGraphicsSubPageSummary(menu) == "FXAA, Grade, +2",
                    "graphics summary: 4 active items format concisely as 'FXAA, Grade, +2'");
            // Reset Graphics sub-page restores FXAA, Remaster grading, & AO to defaults (leaving 2D upscale On).
            const auto gfxReset = menu.ResetSubPage(menu.ActiveCategory(), "graphics");
            Require(gfxReset.size() == 3U && menu.Find("fxaa")->Current == 0 &&
                        menu.Find("post_grade")->Current == 0 &&
                        menu.Find("post_ao")->Current == 0 &&
                        menu.Find("ui_upscale")->Current == 1 &&
                        FormatGraphicsSubPageSummary(menu) == "2D upscale",
                    "graphics subpage: ResetSubPage resets Graphics rows cleanly");
            // Turning off ui_upscale too leaves all effects off -> 'Off'.
            (void)menu.SetRowValue("ui_upscale", 0);
            Require(FormatGraphicsSubPageSummary(menu) == "Off",
                    "graphics summary: all effects off shows 'Off'");
            (void)menu.ResetSubPage(menu.ActiveCategory(), "graphics");
            Require(FormatGraphicsSubPageSummary(menu) == "2D upscale",
                    "graphics subpage: ResetSubPage restores 2D upscale default");
            // B backs out to EXACT parent row (`subpage_graphics`) in Settings pane!
            Step(menu, b); Step(menu, none);
            Require(!menu.InSubPage() && !menu.SidebarFocused() && menu.Selected() == graphicsParentIdx,
                    "subpage nav: B returns cleanly to exact Graphics > parent row");

            // Enter Display > HUD sub-page and verify Show HUD persistence + disabled HUD size/relocation!
            Step(menu, down); Step(menu, none); // hd_textures
            Step(menu, down); Step(menu, none); // subpage_hud
            const size_t hudParentIdx = menu.Selected();
            Require(menu.Rows()[hudParentIdx].Key == "subpage_hud" &&
                        FormatHudSubPageSummary(menu) == "Normal",
                    "hud summary: default shows 'Normal'");
            Step(menu, a); Step(menu, none);
            Require(menu.InSubPage() && menu.ActiveSubPage() == "hud" &&
                        menu.Rows()[menu.Selected()].Key == "hide_hud",
                    "hud subpage: A enters Display > HUD on Show HUD");
            const size_t showHudIdx = menu.Selected();
            Require(menu.Rows()[showHudIdx].Current == 1 && !menu.FileText(showHudIdx).has_value() &&
                        !menu.Find("hud_scale")->Disabled && !menu.Find("hud_overlay")->Disabled,
                    "Show HUD: defaults On with config/hide_hud deleted and child rows enabled");
            // Toggle Show HUD -> Off (writes "1" to config/hide_hud, disables HUD size & HUD relocation!).
            Step(menu, a, &ch); Step(menu, none);
            Require(ch.has_value() && menu.Rows()[showHudIdx].Current == 0 &&
                        menu.FileText(showHudIdx) == std::optional<std::string>("1"),
                    "Show HUD: Off writes backwards-compatible '1' to config/hide_hud");
            SyncHudSubrowState(menu);
            Require(menu.Find("hud_scale")->Disabled && !menu.Find("hud_scale")->CanReset() &&
                        menu.Find("hud_overlay")->Disabled && !menu.Find("hud_overlay")->CanReset() &&
                        FormatHudSubPageSummary(menu) == "Hidden",
                    "Show HUD Off: dims/disables HUD size & HUD relocation and shows 'Hidden' summary");
            // Disabled HUD size must reject Left/Right/A edits!
            Step(menu, down); Step(menu, none);
            Require(menu.Rows()[menu.Selected()].Key == "hud_scale" && menu.Rows()[menu.Selected()].Disabled,
                    "hud subpage: Down reaches dimmed HUD size");
            Step(menu, rightBtn, &ch); Step(menu, none);
            Step(menu, a, &ch); Step(menu, none);
            Require(!ch.has_value() && menu.Find("hud_scale")->Current == 1,
                    "hud subpage: disabled HUD size ignores Left/Right/A input");
            // ResetSubPage on HUD turns Show HUD back On and re-enables HUD size!
            const auto hudReset = menu.ResetSubPage(menu.ActiveCategory(), "hud");
            SyncHudSubrowState(menu);
            Require(!hudReset.empty() && menu.Find("hide_hud")->Current == 1 &&
                        !menu.Find("hud_scale")->Disabled && !menu.Find("hud_overlay")->Disabled &&
                        FormatHudSubPageSummary(menu) == "Normal",
                    "hud subpage: ResetSubPage restores Show HUD On and re-enables child rows");
            // Switching tabs while inside a sub-page cleanly exits the sub-page!
            menu.SelectCategory(1U); // Controls
            Require(!menu.InSubPage() && menu.Categories()[menu.ActiveCategory()] == "Controls",
                    "subpage nav: tab switch cleanly exits active sub-page");

            // Verify Controls > Sticks summary and individual deadzone editing (no Input latency).
            Require(FormatControlsTuningSubPageSummary(menu) == "Deadzones 0%",
                    "sticks summary: default shows 'Deadzones 0%'");
            (void)menu.SetRowValue("left_stick_deadzone", DeadzoneIndexForPercent(15));
            (void)menu.SetRowValue("right_stick_deadzone", DeadzoneIndexForPercent(15));
            Require(FormatControlsTuningSubPageSummary(menu) == "Deadzones 15%",
                    "sticks summary: reflects equal deadzones cleanly");
            (void)menu.SetRowValue("right_stick_deadzone", DeadzoneIndexForPercent(20));
            Require(FormatControlsTuningSubPageSummary(menu) == "Deadzones 15/20%",
                    "sticks summary: reflects split L/R deadzones cleanly");
            (void)menu.ResetSubPage(menu.ActiveCategory(), "controls_tuning");
            Require(FormatControlsTuningSubPageSummary(menu) == "Deadzones 0%",
                    "sticks subpage: ResetSubPage restores deadzones cleanly");

            // Camera progressive disclosure: turning motion_controls Off hides gyro_sensitivity & invert_gyro.
            Require(menu.SetRowValue("motion_controls", 0).has_value(), "camera: turn motion_controls Off");
            SyncCameraMotionSubrowVisibility(menu);
            Require(countInCategory(menu, "Camera") == 4U &&
                        menu.Find("gyro_sensitivity")->Hidden &&
                        menu.Find("invert_gyro")->Hidden,
                    "camera: motion_controls Off hides gyro_sensitivity and invert_gyro");
            Require(menu.SetRowValue("motion_controls", 1).has_value(), "camera: turn motion_controls back On");
            SyncCameraMotionSubrowVisibility(menu);
            Require(countInCategory(menu, "Camera") == 6U &&
                        !menu.Find("gyro_sensitivity")->Hidden &&
                        !menu.Find("invert_gyro")->Hidden,
                    "camera: motion_controls On reveals gyro_sensitivity and invert_gyro");

            // Save states Manual -> Rewind switch keeps Save states focused with 3 focus stops
            // (filmstrip + Auto-save interval + Snapshots kept) and zero vertical scrollbar!
            size_t saveCatIdx = 0U;
            size_t sysCatIdx = 0U;
            for (size_t c = 0U; c < menu.Categories().size(); ++c) {
                if (menu.Categories()[c] == "Save states") saveCatIdx = c;
                if (menu.Categories()[c] == "System") sysCatIdx = c;
            }
            menu.SelectCategory(saveCatIdx);
            ApplySavestateSubViewVisibility(menu, true, SavestateSubView::Rewind);
            Require(menu.ActiveCategory() == saveCatIdx &&
                        menu.Categories()[menu.ActiveCategory()] == "Save states" &&
                        countInCategory(menu, "Save states") == 4U &&
                        menu.Rows()[menu.Selected()].Key == "savestate_rewind_strip",
                    "savestates: switching to Rewind keeps category active with 4 stops starting at filmstrip");
            requireZeroScrollAllTabsAndSubPages(menu, "single-screen-rewind");

            ApplySavestateSubViewVisibility(menu, true, SavestateSubView::Manual);
            Require(menu.ActiveCategory() == saveCatIdx &&
                        countInCategory(menu, "Save states") == 6U &&
                        menu.Rows()[menu.Selected()].Key == "savestate_slot_0",
                    "savestates: switching back to Manual restores 6 rows starting at Quick");

            // Hiding savestates removes Save states tab cleanly.
            ApplySavestateSubViewVisibility(menu, false, SavestateSubView::Manual);
            Require(countInCategory(menu, "Save states") == 0U,
                    "savestates: hasSavestates=false hides Save states tab cleanly");

            // System > Updates: 7-tap Developer Options unlock reveals update_version right inside Updates!
            for (size_t c = 0U; c < menu.Categories().size(); ++c) {
                if (menu.Categories()[c] == "System") sysCatIdx = c;
            }
            menu.SelectCategory(sysCatIdx);
            menu.SetFocusPane(FocusPane::Settings);
            size_t updatesParentIdx = 0U;
            for (size_t i = 0U; i < menu.Rows().size(); ++i) {
                if (menu.Rows()[i].Key == "subpage_updates") updatesParentIdx = i;
            }
            Require(menu.EnterSubPage("updates", updatesParentIdx) &&
                        menu.ActiveSubPage() == "updates" &&
                        countInSubPage(menu, "System", "updates") == 3U &&
                        FormatUpdatesSubPageSummary(menu, false, false) == "Stable" &&
                        FormatUpdatesSubPageSummary(menu, true, false) == "Update available" &&
                        FormatUpdatesSubPageSummary(menu, false, true) == "Restart ready",
                    "updates subpage: enters cleanly with 3 locked rows and live badge summaries");
            // Simulate 7 taps on locked update_channel (row.Values.size() == 1 -> emits Change each tap!).
            Step(menu, down); Step(menu, none); // auto_update_check
            Step(menu, down); Step(menu, none); // update_channel
            Require(menu.Rows()[menu.Selected()].Key == "update_channel",
                    "updates subpage: Down reaches update_channel");
            int taps = 0;
            for (int k = 0; k < 7; ++k) {
                Step(menu, a, &ch); Step(menu, none);
                if (ch.has_value() && menu.Rows()[ch->RowIndex].Key == "update_channel") {
                    ++taps;
                }
            }
            Require(taps == 7, "updates subpage: 7 A-presses on locked update_channel emit 7 unlock taps");
            Require(menu.ReplaceRowValues("update_channel",
                                          {{"Stable", std::nullopt, 0U}, {"Pre-release", std::string("prerelease"), 0U}}, 1) &&
                        menu.SetRowHidden("update_version", false),
                    "updates subpage: dev unlock reveals update_version inside Updates");
            Require(countInSubPage(menu, "System", "updates") == 4U &&
                        FormatUpdatesSubPageSummary(menu, false, false) == "Pre-release",
                    "updates subpage: shows 4 rows when dev unlocked and 'Pre-release' summary");
            requireZeroScrollAllTabsAndSubPages(menu, "single-screen-dev");
        }

        // 2. Profile B: Native 60Hz dual-screen with lower HUD + corner minimap + Appearance (no fog, no fps60_lead).
        {
            StandardPlacementProfile prof{};
            prof.Native60Hz = true;
            prof.SingleScreen = false;
            prof.HasLowerHud = true;
            prof.HasHudOverlay = true;
            prof.HasNativeOverlay = false;
            prof.BottomScreenCenteredOverlay = true;
            prof.ShowDistanceFogSetting = false;
            prof.RightStickTurnsCamera = false;
            prof.ShowMotionSettings = false;
            prof.HasRumble = true;
            prof.ShowSystemMii = false;
            prof.HasSwitchUpdater = true;
            prof.HasMultiLanguage = true;

            auto raw = makeFullRawRows(false, false, false, false);
            raw.push_back(makeBoolRow("minimap", "Minimap", true, 0U, std::string("0")));
            raw.push_back(makeBoolRow("outfit_tint", "Outfit colour", false, 0U));
            std::vector<TitleRowPlacement> titleRows{
                {"minimap", "Display", "Round minimap", false},
                {"outfit_tint", "Appearance", "Outfit tint", false},
            };
            const auto placements = BuildStandardRowPlacements(prof, titleRows);
            Menu menu(ApplyRowPlacements(std::move(raw), placements, false));
            SyncHudSubrowState(menu);
            ApplySavestateSubViewVisibility(menu, true, SavestateSubView::Manual);

            Require(countInCategory(menu, "Display") == 5U, "native-60: Display has 5 top-level rows");
            Require(countInSubPage(menu, "Display", "graphics") == 5U,
                    "native-60: Display > Graphics omits Distance fog when ShowDistanceFogSetting=false");
            Require(countInSubPage(menu, "Display", "hud") == 4U,
                    "native-60: Display > HUD has 4 rows (Show HUD, HUD size, HUD relocation, Map display)");
            Require(countInCategory(menu, "Appearance") == 1U, "native-60: Appearance has 1 row");
            Require(countInCategory(menu, "Controls") == 4U,
                    "native-60: Controls has 4 rows (Button mapping, Rumble, Menu shortcut, Sticks)");
            Require(countInSubPage(menu, "Controls", "controls_tuning") == 2U &&
                        FormatControlsTuningSubPageSummary(menu) == "Deadzones 0%",
                    "native-60: Controls > Sticks has 2 deadzone rows with 'Deadzones 0%' summary");
            Require(countInCategory(menu, "Camera") == 0U, "native-60: Camera omitted when unused");
            Require(countInCategory(menu, "Audio") == 3U, "native-60: Audio has 3 rows");
            Require(countInCategory(menu, "Save states") == 6U, "native-60: Save states Manual has 6 rows");
            Require(countInCategory(menu, "System") == 3U, "native-60: System has 3 top-level rows");
            requireZeroScrollAllTabsAndSubPages(menu, "native-60");
        }

        // 3. Profile C: Dual-screen 30Hz with title `hud_mode` (merges cleanly into Display > HUD!) + System Mii + Dev unlocked.
        {
            StandardPlacementProfile prof{};
            prof.Native60Hz = false;
            prof.SingleScreen = false;
            prof.HasLowerHud = true;
            prof.HasHudOverlay = true;
            prof.BottomScreenCenteredOverlay = true;
            prof.ShowDistanceFogSetting = true;
            prof.RightStickTurnsCamera = true;
            prof.ShowMotionSettings = true;
            prof.HasRumble = true;
            prof.ShowSystemMii = true;
            prof.HasSwitchMiiEditor = true;
            prof.HasSwitchUpdater = true;
            prof.HasMultiLanguage = true;

            auto raw = makeFullRawRows(true, false, true, true);
            {
                Row hm;
                hm.Key = hm.File = "hud_mode";
                hm.Label = "HUD mode";
                hm.Values = {{"Standard", std::nullopt, 0U},
                             {"Pro", std::string("pro"), 0U},
                             {"Master", std::string("master"), 0U}};
                hm.Configured = hm.Current = 0;
                hm.DefaultValue = 0;
                raw.push_back(std::move(hm));
            }
            std::vector<TitleRowPlacement> titleRows{
                {"hud_mode", "Display", "Choose HUD visibility preset", false},
            };
            const auto placements = BuildStandardRowPlacements(prof, titleRows);
            Menu menu(ApplyRowPlacements(std::move(raw), placements, false));
            SyncHudSubrowState(menu);
            SyncCameraMotionSubrowVisibility(menu);
            ApplySavestateSubViewVisibility(menu, true, SavestateSubView::Manual);

            Require(menu.Find("hide_hud") != nullptr && menu.Find("hide_hud")->Hidden &&
                        menu.Find("hide_hud")->Category == "Advanced",
                    "hud_mode: hide_hud moves to Advanced when title provides hud_mode");
            Require(menu.Find("hud_mode") != nullptr && !menu.Find("hud_mode")->Hidden &&
                        menu.Find("hud_mode")->Category == "Display" &&
                        menu.Find("hud_mode")->SubPage == "hud",
                    "hud_mode: title hud_mode merges cleanly inside Display > HUD");
            Require(countInCategory(menu, "Display") == 5U &&
                        countInSubPage(menu, "Display", "hud") == 4U,
                    "dual-screen hud_mode: Display has 5 top-level rows and 4 HUD sub-page rows");
            Require(FormatHudSubPageSummary(menu) == "Normal",
                    "hud_mode summary: Standard mode shows HUD size 'Normal'");
            (void)menu.SetRowValue("hud_mode", 1);
            Require(FormatHudSubPageSummary(menu) == "Pro",
                    "hud_mode summary: Pro mode shows 'Pro'");
            (void)menu.SetRowValue("hud_mode", 2);
            Require(FormatHudSubPageSummary(menu) == "Master",
                    "hud_mode summary: Master mode shows 'Master'");
            Require(countInCategory(menu, "Camera") == 4U, "dual-screen: Camera has 4 rows with motion ON");
            Require(countInCategory(menu, "System") == 5U, "dual-screen Mii+Updates: System has 5 top-level rows");
            Require(countInSubPage(menu, "System", "updates") == 4U, "dual-screen Dev: System > Updates has 4 rows");
            requireZeroScrollAllTabsAndSubPages(menu, "dual-screen-mii-dev");
        }

        // 4. Unbounded lists (Cheats > 8 entries, Advanced with settings_menu_all) show scrollbar ONLY on that tab.
        {
            StandardPlacementProfile prof{};
            prof.SingleScreen = true;
            prof.HasHudOverlay = true;
            prof.ShowMotionSettings = true;
            prof.HasRumble = true;
            prof.HasSwitchUpdater = true;
            prof.HasMultiLanguage = true;
            prof.GatewayCheatCount = 12U;

            auto raw = makeFullRawRows(true, true, true, false);
            for (size_t idx = 0U; idx < 12U; ++idx) {
                raw.push_back(makeBoolRow("gw_cheat_" + std::to_string(idx),
                                          "Cheat " + std::to_string(idx + 1U), false, 0U));
            }
            for (size_t idx = 0U; idx < 10U; ++idx) {
                raw.push_back(makeBoolRow("dev_adv_" + std::to_string(idx),
                                          "Dev opt " + std::to_string(idx + 1U), false, 0U));
            }
            std::vector<TitleRowPlacement> titleRows;
            const auto placements = BuildStandardRowPlacements(prof, titleRows);
            Menu menu(ApplyRowPlacements(std::move(raw), placements, true)); // listAll = true -> Advanced shown
            SyncCameraMotionSubrowVisibility(menu);
            ApplySavestateSubViewVisibility(menu, true, SavestateSubView::Manual);

            const size_t advRows = countInCategory(menu, "Advanced");
            const size_t cheatRows = countInCategory(menu, "Cheats");
            const size_t dispRows = countInCategory(menu, "Display");
            Require(advRows >= 10U && cheatRows == 12U && dispRows == 5U,
                    "listAll: Advanced exposes remaining developer rows while Display stays 5 rows");

            const size_t maxRows = menu.MaxCategoryRowCount();
            const auto disp720 = ComputeMenuLayoutMetrics(1280.0F, 720.0F, true, maxRows, dispRows);
            const auto cheat720 = ComputeMenuLayoutMetrics(1280.0F, 720.0F, true, maxRows, cheatRows);
            const auto adv1080 = ComputeMenuLayoutMetrics(1920.0F, 1080.0F, true, maxRows, advRows);
            Require(!disp720.Scrollable && !disp720.ShowScrollbar && !disp720.ShowHeaderCounter,
                    "overflow: non-scrolling Display hides scrollbar & header counter even when Cheats/Advanced scroll");
            Require(cheat720.Scrollable && cheat720.ShowScrollbar && cheat720.ShowHeaderCounter &&
                        adv1080.Scrollable && adv1080.ShowScrollbar && adv1080.ShowHeaderCounter,
                    "overflow: Cheats (12) and Advanced (settings_menu_all) show scrollbar & header counter");
        }

        // 5. Complete 12-language i18n coverage + GB2312 / Big5 L1 CJK glyph validation for all new sub-page strings!
        {
            using namespace Sm3dlNativeGame;
            constexpr std::array<const char*, 11> kNonEnLangs{
                "de", "fr", "es", "it", "nl", "pt", "ru", "ja", "ko", "zh-Hans", "zh-Hant",
            };
            constexpr std::array<const char*, 34> kNewKeys{
                "Frame rate",
                "30 FPS",
                "60 FPS",
                "Graphics",
                "HD textures",
                "HUD",
                "FPS counter",
                "Rumble",
                "Sticks",
                "Left and right stick deadzones",
                "Button mapping, rumble, button hints, and sticks",
                "Button mapping, rumble, menu shortcut, and sticks",
                "Updates",
                "Anti-aliasing (FXAA)",
                "Remaster grading",
                "Bloom",
                "Ambient occlusion",
                "2D artwork upscale",
                "Show HUD",
                "HUD relocation",
                "Check for updates",
                "Auto-check on launch",
                "Version",
                "Grade",
                "2D upscale",
                "Hidden",
                "Shown",
                "Update available",
                "Restart ready",
                "Reset section",
                "Deadzones",
                "Turn on Show HUD to adjust this setting",
                "Frame rate, graphics, HD textures, HUD, and overlays",
                "Manage texture packs, quality, and priority",
            };
            for (const char* lang : kNonEnLangs) {
                for (const char* key : kNewKeys) {
                    const char* tr = TranslateUiText(key, lang);
                    const std::string msg =
                        std::string("subpages i18n missing key '") + key + "' for " + lang;
                    Require(tr != nullptr && tr[0] != '\0', msg.c_str());
                    Require(std::string_view(tr).find('&') == std::string_view::npos,
                            (std::string("i18n translation contains '&' for ") + lang + ": " + key).c_str());
                }
                const std::string dzSplit = TranslateUiDynamic("Deadzones 15/20%", lang);
                const std::string dzOnly = TranslateUiDynamic("Deadzones 0%", lang);
                const std::string rstGfx = TranslateUiDynamic("Reset Graphics", lang);
                const std::string rstHudBody = TranslateUiDynamic("Reset all HUD settings to defaults?", lang);
                Require(dzSplit != "Deadzones 15/20%" &&
                            dzOnly != "Deadzones 0%" &&
                            rstGfx != "Reset Graphics" &&
                            rstHudBody != "Reset all HUD settings to defaults?",
                        (std::string("subpages dynamic i18n failed for ") + lang).c_str());
            }
            // Verify dead visual_style, Input latency, '&' combo, and redundant scrub hint keys are removed.
            Require(TranslateUiText("Visual style", "de") == nullptr &&
                        TranslateUiText("Sticks & latency", "de") == nullptr &&
                        TranslateUiText("Input latency", "de") == nullptr &&
                        TranslateUiText("Left/Right to scrub, A to rewind, R to copy to a slot, or Y to delete", "de") == nullptr &&
                        TranslateUiText("Left/Right for presets, or press A for custom minutes & seconds", "de") == nullptr,
                    "dead visual_style, Input latency, '&', and scrub hint i18n keys removed cleanly");
            // Verify EVERY zh-Hans and zh-Hant character in the full UI corpus sits inside GB2312 / Big5 L1!
            auto checkCjkRange = [](const std::string& utf8, const uint16_t* ranges, const char* tag) {
                size_t i = 0U;
                while (i < utf8.size()) {
                    const uint8_t b0 = static_cast<uint8_t>(utf8[i]);
                    uint32_t cp = 0U;
                    if (b0 < 0x80U) {
                        cp = b0;
                        ++i;
                    } else if ((b0 & 0xE0U) == 0xC0U && i + 1U < utf8.size()) {
                        cp = ((b0 & 0x1FU) << 6U) | (static_cast<uint8_t>(utf8[i + 1U]) & 0x3FU);
                        i += 2U;
                    } else if ((b0 & 0xF0U) == 0xE0U && i + 2U < utf8.size()) {
                        cp = ((b0 & 0x0FU) << 12U) |
                             ((static_cast<uint8_t>(utf8[i + 1U]) & 0x3FU) << 6U) |
                             (static_cast<uint8_t>(utf8[i + 2U]) & 0x3FU);
                        i += 3U;
                    } else {
                        ++i;
                        continue;
                    }
                    if (cp >= 0x4E00U && cp <= 0x9FFFU) {
                        Require(CjkRangeContainsCodepoint(ranges, cp), tag);
                    }
                }
            };
            checkCjkRange(CollectUiGlyphCorpus("zh-Hans"), Gb2312SimplifiedChineseRanges(),
                          "subpages i18n: every zh-Hans hanzi must be in GB2312");
            checkCjkRange(CollectUiGlyphCorpus("zh-Hant"), Big5CommonTraditionalChineseRanges(),
                          "subpages i18n: every zh-Hant hanzi must be in Big5 Level 1");
        }
    }

    // Rewind Snapshot Filmstrip: seconds/minutes interval clamping + legacy fallback,
    // maxKeep default=10, Custom Interval modal state machine, 720p & 1080p filmstrip
    // layout zero-overflow verification, timestamps, and 12-language CJK i18n.
    {
        // 1. Clamping, parsing, legacy autosave_interval_min backwards compatibility, and formatting.
        Require(ClampAutoSaveIntervalSeconds(-5) == 0 &&
                    ClampAutoSaveIntervalSeconds(0) == 0 &&
                    ClampAutoSaveIntervalSeconds(1) == 5 &&
                    ClampAutoSaveIntervalSeconds(4) == 5 &&
                    ClampAutoSaveIntervalSeconds(5) == 5 &&
                    ClampAutoSaveIntervalSeconds(90) == 90 &&
                    ClampAutoSaveIntervalSeconds(3600) == 3600 &&
                    ClampAutoSaveIntervalSeconds(9999) == 3600,
                "rewind: ClampAutoSaveIntervalSeconds enforces 0=Off, 5s floor, 3600s max");

        Require(ParseAutoSaveIntervalSeconds(std::nullopt, std::nullopt) == 0 &&
                    ParseAutoSaveIntervalSeconds("0", std::nullopt) == 0 &&
                    ParseAutoSaveIntervalSeconds("off", "5") == 0 &&
                    ParseAutoSaveIntervalSeconds("1", std::nullopt) == 5 &&
                    ParseAutoSaveIntervalSeconds("4", std::nullopt) == 5 &&
                    ParseAutoSaveIntervalSeconds("15", std::nullopt) == 15 &&
                    ParseAutoSaveIntervalSeconds("90", "5") == 90 &&
                    ParseAutoSaveIntervalSeconds("4500", std::nullopt) == 3600 &&
                    ParseAutoSaveIntervalSeconds(std::nullopt, "1") == 60 &&
                    ParseAutoSaveIntervalSeconds(std::nullopt, "3") == 180 &&
                    ParseAutoSaveIntervalSeconds(std::nullopt, "5") == 300 &&
                    ParseAutoSaveIntervalSeconds(std::nullopt, "10") == 600 &&
                    ParseAutoSaveIntervalSeconds(std::nullopt, "0") == 0 &&
                    ParseAutoSaveIntervalSeconds(std::nullopt, "99") == 3600,
                "rewind: ParseAutoSaveIntervalSeconds supports seconds, 5s floor, and legacy autosave_interval_min fallback");

        Require(FormatAutoSaveIntervalShort(0) == "Off" &&
                    FormatAutoSaveIntervalShort(5) == "5s" &&
                    FormatAutoSaveIntervalShort(15) == "15s" &&
                    FormatAutoSaveIntervalShort(60) == "1m" &&
                    FormatAutoSaveIntervalShort(90) == "1m 30s" &&
                    FormatAutoSaveIntervalShort(600) == "10m" &&
                    FormatAutoSaveIntervalShort(3600) == "60m",
                "rewind: FormatAutoSaveIntervalShort formats clean compact labels");

        // Preset table must be strictly monotonic: Off (0), then ascending intervals.
        Require(kAutoSaveIntervalPresetsSec.size() >= 2U &&
                    kAutoSaveIntervalPresetsSec.front() == 0,
                "rewind: kAutoSaveIntervalPresetsSec must start with Off (0)");
        for (size_t i = 1U; i < kAutoSaveIntervalPresetsSec.size(); ++i) {
            Require(kAutoSaveIntervalPresetsSec[i] > kAutoSaveIntervalPresetsSec[i - 1U],
                    "rewind: kAutoSaveIntervalPresetsSec must be strictly monotonically ascending");
        }

        // Preset stepping (including stepping cleanly from custom non-preset intervals).
        Require(StepAutoSaveIntervalPreset(0, 1) == 10 &&
                    StepAutoSaveIntervalPreset(10, 1) == 15 &&
                    StepAutoSaveIntervalPreset(15, 1) == 30 &&
                    StepAutoSaveIntervalPreset(30, 1) == 60 &&
                    StepAutoSaveIntervalPreset(600, 1) == 0 &&
                    StepAutoSaveIntervalPreset(0, -1) == 600 &&
                    StepAutoSaveIntervalPreset(45, 1) == 60 &&
                    StepAutoSaveIntervalPreset(45, -1) == 30 &&
                    StepAutoSaveIntervalPreset(90, 1) == 120 &&
                    StepAutoSaveIntervalPreset(90, -1) == 60,
                "rewind: StepAutoSaveIntervalPreset cycles presets cleanly from both preset and custom values");

        // Multi-frame held Right/Left on autosave_interval_sec must advance by
        // exactly +1/-1 per press (never double-stepping via TheMenu.Update).
        {
            Row intervalRow;
            intervalRow.Key = "autosave_interval_sec";
            intervalRow.Label = "Auto-save interval";
            intervalRow.When = Applies::Now;
            for (const int sec : kAutoSaveIntervalPresetsSec) {
                intervalRow.Values.push_back(Value{
                    FormatAutoSaveIntervalShort(sec),
                    sec > 0 ? std::optional<std::string>(std::to_string(sec)) : std::nullopt,
                    0U,
                });
            }
            intervalRow.Configured = intervalRow.Current = 0;
            Menu intervalMenu({intervalRow});
            // Open menu via hold combo and move focus onto the row.
            Buttons openCombo{};
            openCombo.L3 = true;
            openCombo.R3 = true;
            intervalMenu.Update(openCombo, 1.0);
            intervalMenu.Update(Buttons{}, 1.0 / 60.0);
            Require(intervalMenu.Open(), "rewind: test menu must open");
            int curSec = 0;
            bool prevLeft = false;
            bool prevRight = false;
            std::vector<int> observed;
            observed.push_back(curSec);
            for (size_t step = 0U; step < kAutoSaveIntervalPresetsSec.size(); ++step) {
                for (int holdFrame = 0; holdFrame < 4; ++holdFrame) {
                    Buttons b{};
                    b.Right = true;
                    const bool leftEdge = b.Left && !prevLeft;
                    const bool rightEdge = b.Right && !prevRight;
                    prevLeft = b.Left;
                    prevRight = b.Right;
                    if (leftEdge != rightEdge) {
                        curSec = StepAutoSaveIntervalPreset(curSec, rightEdge ? 1 : -1);
                        const int idx = AutoSaveIntervalPresetIndex(curSec);
                        (void)intervalMenu.SyncRowValue("autosave_interval_sec", idx >= 0 ? idx : 1);
                    }
                    b.Left = false;
                    b.Right = false;
                    b.A = false;
                    const auto change = intervalMenu.Update(b, 1.0 / 60.0);
                    Require(!change.has_value(),
                            "rewind: masked Right hold must never trigger a second change inside Menu::Update");
                }
                // Release for 1 frame before next press.
                prevLeft = false;
                prevRight = false;
                intervalMenu.Update(Buttons{}, 1.0 / 60.0);
                observed.push_back(curSec);
            }
            Require(observed.size() == kAutoSaveIntervalPresetsSec.size() + 1U &&
                        observed.back() == 0,
                    "rewind: full Right cycle visits every preset once and wraps cleanly to Off");
            for (size_t i = 0U; i < kAutoSaveIntervalPresetsSec.size(); ++i) {
                Require(observed[i] == kAutoSaveIntervalPresetsSec[i],
                        "rewind: multi-frame Right stepping must stay strictly monotonic without double-stepping");
            }
        }

        // 2. Max snapshots kept (1..20, default 10).
        Require(ParseAutoSaveMaxKeep(std::nullopt) == 10 &&
                    ParseAutoSaveMaxKeep("") == 10 &&
                    ParseAutoSaveMaxKeep("abc") == 10 &&
                    ParseAutoSaveMaxKeep("0") == 10 &&
                    ParseAutoSaveMaxKeep("1") == 1 &&
                    ParseAutoSaveMaxKeep("3") == 3 &&
                    ParseAutoSaveMaxKeep("10") == 10 &&
                    ParseAutoSaveMaxKeep("20") == 20 &&
                    ParseAutoSaveMaxKeep("99") == 20 &&
                    AutoSaveMaxKeepForChoiceIndex(AutoSaveMaxKeepChoiceIndex(10)) == 10 &&
                    AutoSaveMaxKeepForChoiceIndex(0) == 3 &&
                    AutoSaveMaxKeepForChoiceIndex(4) == 20,
                "rewind: ParseAutoSaveMaxKeep defaults to 10 and clamps cleanly to 1..20");

        // 3. Custom Interval modal state machine (Minutes 0..60, Seconds 0..55 in 5s steps, safe 5s floor).
        {
            AutoSaveCustomModalState modal;
            modal.OpenWithSeconds(0);
            Require(modal.Open() && modal.Minutes == 0 && modal.Seconds == 0 &&
                        modal.TotalSeconds() == 0,
                    "custom modal: opens at 0m 00s (Off)");
            // WaitRelease clears on neutral frame.
            Buttons neutral{};
            Require(modal.Update(neutral, 1.0 / 60.0) == AutoSaveCustomModalState::Action::Pending &&
                        !modal.WaitRelease,
                    "custom modal: clears WaitRelease on neutral sample");
            // Switch to Seconds column (Right) and step Up -> 5s, Up -> 10s, Up -> 15s.
            Buttons rightBtn{}; rightBtn.Right = true;
            (void)modal.Update(rightBtn, 1.0 / 60.0);
            (void)modal.Update(neutral, 1.0 / 60.0);
            Require(modal.FocusedColumn == 1, "custom modal: Right focuses Seconds column");
            Buttons upBtn{}; upBtn.Up = true;
            for (int k = 0; k < 3; ++k) {
                (void)modal.Update(upBtn, 1.0 / 60.0);
                (void)modal.Update(neutral, 1.0 / 60.0);
            }
            Require(modal.Minutes == 0 && modal.Seconds == 15 && modal.TotalSeconds() == 15,
                    "custom modal: Seconds steps in 5s increments (0 -> 5 -> 10 -> 15)");
            // Switch back to Minutes (Left) and step Up -> 1m 15s = 75s.
            Buttons leftBtn{}; leftBtn.Left = true;
            (void)modal.Update(leftBtn, 1.0 / 60.0);
            (void)modal.Update(neutral, 1.0 / 60.0);
            (void)modal.Update(upBtn, 1.0 / 60.0);
            (void)modal.Update(neutral, 1.0 / 60.0);
            Require(modal.Minutes == 1 && modal.Seconds == 15 && modal.TotalSeconds() == 75,
                    "custom modal: Minutes + Seconds combine to 75s (1m 15s)");
            // Wrap down from 1 -> 0 -> 60 forces Seconds = 0 (max 3600s).
            Buttons downBtn{}; downBtn.Down = true;
            (void)modal.Update(downBtn, 1.0 / 60.0);
            (void)modal.Update(neutral, 1.0 / 60.0);
            (void)modal.Update(downBtn, 1.0 / 60.0);
            (void)modal.Update(neutral, 1.0 / 60.0);
            Require(modal.Minutes == 60 && modal.Seconds == 0 && modal.TotalSeconds() == 3600,
                    "custom modal: 60 minutes clamps Seconds to 0 (max 3600s)");
            // Confirm with A.
            Buttons aBtn{}; aBtn.A = true;
            Require(modal.Update(aBtn, 1.0 / 60.0) == AutoSaveCustomModalState::Action::Confirmed,
                    "custom modal: A confirms chosen interval");
            // Open with 90s and cancel with B.
            modal.OpenWithSeconds(90);
            Require(modal.Minutes == 1 && modal.Seconds == 30 && modal.TotalSeconds() == 90,
                    "custom modal: OpenWithSeconds(90) loads 1m 30s");
            (void)modal.Update(neutral, 1.0 / 60.0);
            Buttons bBtn{}; bBtn.B = true;
            Require(modal.Update(bBtn, 1.0 / 60.0) == AutoSaveCustomModalState::Action::Cancelled,
                    "custom modal: B cancels without applying");
        }

        // 4. Rewind filmstrip layout geometry & zero-overflow proof at BOTH 720p and 1080p!
        {
            for (const size_t maxCatRows : {size_t{6U}, size_t{7U}, size_t{8U}}) {
                const auto checkRes = [&](float w, float h, const char* tag) {
                    const auto m = ComputeMenuLayoutMetrics(w, h, true, maxCatRows, 4U);
                    const float contentX = std::round((w - m.PanelWidth) * 0.5F) + m.SidebarWidth;
                    const float contentW = m.PanelWidth - m.SidebarWidth;
                    const float contentPadX = std::round(contentW * 0.042F);
                    const float rowLeft = contentX + contentPadX;
                    const float rowRight = contentX + contentW - contentPadX;
                    const float rowsTop = std::round((h - m.PanelHeight) * 0.5F) + m.HeaderHeight + m.ListPadY;
                    const auto rw = ComputeRewindFilmstripLayout(rowLeft, rowRight, rowsTop, m, h);
                    const float aspect = rw.HeroCardH > 0.0F ? (rw.HeroCardW / rw.HeroCardH) : 0.0F;
                    Require(!m.Scrollable && !m.ShowScrollbar && !m.ShowHeaderCounter &&
                                rw.FitsWithoutOverflow &&
                                aspect > 1.75F && aspect < 1.80F &&
                                rw.HeroBottom <= rw.ControlRowY[0] &&
                                rw.ControlRowY[1] > rw.ControlRowY[0] &&
                                rw.ControlRowY[2] > rw.ControlRowY[1] &&
                                rw.ControlRowY[2] + rw.ControlRowHeight <= rw.ViewportBottom + 1.0F,
                            (std::string("rewind layout ") + tag + " must fit 3 control rows + 16:9 hero & zero scrollbar").c_str());
                    if (maxCatRows == 7U) {
                        std::printf("sm3dl_native_settings_menu_tests: rewind layout %s hero=%.0fx%.0f side=%.0fx%.0f ctrlH=%.0f overflow=0\n",
                                    tag, static_cast<double>(rw.HeroCardW), static_cast<double>(rw.HeroCardH),
                                    static_cast<double>(rw.SideCardW), static_cast<double>(rw.SideCardH),
                                    static_cast<double>(rw.ControlRowHeight));
                    }
                };
                checkRes(1280.0F, 720.0F, "720p");
                checkRes(1920.0F, 1080.0F, "1080p");
            }
        }

        // 5. Rewind timestamp formatter & 12-language translations (including GB2312 / Big5 L1!).
        {
            Require(FormatRewindSnapshotTimestamp(2, 3, 35, 20, 11, 25, true) == "Just now - 03:35:20" &&
                        FormatRewindSnapshotTimestamp(15, 3, 35, 20, 11, 25, true) == "15s ago - 03:35:20" &&
                        FormatRewindSnapshotTimestamp(185, 3, 32, 15, 11, 25, true) == "3m ago - 03:32:15" &&
                        FormatRewindSnapshotTimestamp(7200, 1, 35, 20, 11, 25, true) == "2h ago - 01:35:20",
                    "rewind: FormatRewindSnapshotTimestamp produces exact relative + HH:MM:SS text");

            // Auto-save notice defaults OFF and Rewind timeline starts on newest (rightmost)
            // so Left (-1) rewinds back in time and Right (+1) moves forward in time.
            Require(!ParseAutoSaveToastEnabled(std::nullopt) &&
                        !ParseAutoSaveToastEnabled(std::string_view("")) &&
                        !ParseAutoSaveToastEnabled(std::string_view("0")) &&
                        !ParseAutoSaveToastEnabled(std::string_view("false")) &&
                        ParseAutoSaveToastEnabled(std::string_view("1")) &&
                        ParseAutoSaveToastEnabled(std::string_view(" 1\n")),
                    "autosave_toast defaults OFF and parses explicit opt-in cleanly");
            Require(DefaultRewindSelectedIndex(0U) == 0 &&
                        DefaultRewindSelectedIndex(5U) == 4 &&
                        IsLatestRewindSnapshotIndex(4, 5U) &&
                        !IsLatestRewindSnapshotIndex(0, 5U) &&
                        StepRewindSelectedIndex(4, -1, 5U) == 3 &&
                        StepRewindSelectedIndex(3, -1, 5U) == 2 &&
                        StepRewindSelectedIndex(0, -1, 5U) == 0 &&
                        StepRewindSelectedIndex(3, +1, 5U) == 4 &&
                        StepRewindSelectedIndex(4, +1, 5U) == 4,
                    "rewind timeline: starts on newest (rightmost), Left rewinds back in time, Right goes forward");

            using namespace Sm3dlNativeGame;
            constexpr std::array<const char*, 11> kNonEnLangs{
                "de", "fr", "es", "it", "nl", "pt", "ru", "ja", "ko", "zh-Hans", "zh-Hant",
            };
            constexpr std::array<const char*, 21> kRewindKeys{
                "Rewind",
                "Latest",
                "Custom",
                "Custom interval",
                "Minutes",
                "Seconds",
                "Apply",
                "Minimum 5s when enabled",
                "Snapshots kept",
                "Auto-save notice",
                "How often to capture rewind snapshots",
                "Number of rewind snapshots to keep",
                "Show a brief notice when auto-saving",
                "Choose a snapshot to rewind to",
                "Captured automatically during gameplay",
                "Waiting for next auto-save",
                "Set an auto-save interval below",
                "No rewind snapshots yet",
                "Delete snapshot",
                "Copy Rewind snapshot to slot",
                "Copy Rewind snapshot",
            };
            for (const char* lang : kNonEnLangs) {
                for (const char* key : kRewindKeys) {
                    const char* tr = TranslateUiText(key, lang);
                    const std::string msg =
                        std::string("rewind i18n missing key '") + key + "' for " + lang;
                    Require(tr != nullptr && tr[0] != '\0', msg.c_str());
                }
                const std::string secAgo = TranslateUiDynamic("15s ago - 03:35:20", lang);
                const std::string justDash = TranslateUiDynamic("Just now - 03:35:20", lang);
                const std::string every = TranslateUiDynamic("Every 1m 30s", lang);
                const std::string copiedSnap = TranslateUiDynamic("Copied snapshot to Slot 1", lang);
                const std::string ovrSnap = TranslateUiDynamic("Overwrite Slot 1 with Rewind snapshot?", lang);
                Require(secAgo != "15s ago - 03:35:20" &&
                            justDash != "Just now - 03:35:20" &&
                            every != "Every 1m 30s" &&
                            copiedSnap != "Copied snapshot to Slot 1" &&
                            ovrSnap != "Overwrite Slot 1 with Rewind snapshot?",
                        (std::string("rewind dynamic i18n failed for ") + lang).c_str());
            }
        }

        // 6. Localized manual savestate & older-day Rewind timestamps across all 12 languages.
        {
            using namespace Sm3dlNativeGame;
            const std::string slotSameDay = FormatSavestateSlotTimestamp(14, 32, 11, 22, true);
            const std::string slotOtherDay = FormatSavestateSlotTimestamp(14, 32, 11, 22, false);
            const std::string rewindOlderDay = FormatRewindSnapshotTimestamp(90000, 14, 32, 0, 11, 22, false);
            Require(slotSameDay == "Saved  14:32" &&
                        slotOtherDay == "Saved  Dec 22" &&
                        rewindOlderDay == "Saved - Dec 22 14:32",
                    "savestate i18n: canonical English savestate & older-day rewind timestamps match");

            // English stays untouched.
            Require(TranslateUiDynamic(slotSameDay, "en") == "Saved  14:32" &&
                        TranslateUiDynamic(slotOtherDay, "en") == "Saved  Dec 22" &&
                        TranslateUiDynamic(rewindOlderDay, "en") == "Saved - Dec 22 14:32" &&
                        std::string(TranslateUiCStr("Saved", "en")) == "Saved",
                    "savestate i18n: English timestamps preserve canonical formatting");

            // Exact spot checks across representative European & CJK locales.
            Require(TranslateUiDynamic(slotOtherDay, "fr") == "Enregistr\xC3\xA9  22/12" &&
                        TranslateUiDynamic(slotSameDay, "fr") == "Enregistr\xC3\xA9  14:32" &&
                        TranslateUiDynamic(rewindOlderDay, "fr") == "Enregistr\xC3\xA9 - 22/12 14:32",
                    "savestate i18n: French savestate & rewind timestamps use localized label + DD/MM");
            Require(TranslateUiDynamic(slotOtherDay, "de") == "Gespeichert  22/12" &&
                        TranslateUiDynamic(rewindOlderDay, "de") == "Gespeichert - 22/12 14:32",
                    "savestate i18n: German savestate & rewind timestamps use localized label + DD/MM");
            Require(TranslateUiDynamic(slotOtherDay, "ja") == "\xE4\xBF\x9D\xE5\xAD\x98\xE6\xB8\x88\xE3\x81\xBF  12/22" &&
                        TranslateUiDynamic(slotSameDay, "ja") == "\xE4\xBF\x9D\xE5\xAD\x98\xE6\xB8\x88\xE3\x81\xBF  14:32" &&
                        TranslateUiDynamic(rewindOlderDay, "ja") == "\xE4\xBF\x9D\xE5\xAD\x98\xE6\xB8\x88\xE3\x81\xBF - 12/22 14:32",
                    "savestate i18n: Japanese savestate & rewind timestamps use localized label + MM/DD");
            Require(TranslateUiDynamic(slotOtherDay, "zh-Hans") == "\xE5\xB7\xB2\xE4\xBF\x9D\xE5\xAD\x98  12/22" &&
                        TranslateUiDynamic(rewindOlderDay, "zh-Hans") == "\xE5\xB7\xB2\xE4\xBF\x9D\xE5\xAD\x98 - 12/22 14:32",
                    "savestate i18n: zh-Hans savestate & rewind timestamps use localized label + MM/DD");
            Require(TranslateUiDynamic(slotOtherDay, "zh-Hant") == "\xE5\xB7\xB2\xE5\x84\xB2\xE5\xAD\x98  12/22" &&
                        TranslateUiDynamic(rewindOlderDay, "zh-Hant") == "\xE5\xB7\xB2\xE5\x84\xB2\xE5\xAD\x98 - 12/22 14:32",
                    "savestate i18n: zh-Hant savestate & rewind timestamps use localized label + MM/DD");
            Require(TranslateUiDynamic(slotOtherDay, "ko") == "\xEC\xA0\x80\xEC\x9E\xA5\xEB\x90\xA8  12/22" &&
                        TranslateUiDynamic(rewindOlderDay, "ko") == "\xEC\xA0\x80\xEC\x9E\xA5\xEB\x90\xA8 - 12/22 14:32",
                    "savestate i18n: Korean savestate & rewind timestamps use localized label + MM/DD");

            // Exhaustive check across all 11 non-English languages and all 12 months:
            // zero English "Saved" or English month abbreviations may leak.
            constexpr std::array<const char*, 11> kNonEnLangs{
                "de", "fr", "es", "it", "nl", "pt", "ru", "ja", "ko", "zh-Hans", "zh-Hant",
            };
            constexpr std::array<const char*, 12> kEnMonths{
                "Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
            };
            for (const char* lang : kNonEnLangs) {
                const char* savedWord = TranslateUiText("Saved", lang);
                Require(savedWord != nullptr && savedWord[0] != '\0' && std::string_view(savedWord) != "Saved",
                        (std::string("savestate i18n: missing 'Saved' translation for ") + lang).c_str());
                for (int m = 0; m < 12; ++m) {
                    const std::string slotBadge = FormatSavestateSlotTimestamp(9, 5, m, 7, false);
                    const std::string rewindBadge = FormatRewindSnapshotTimestamp(90000, 9, 5, 0, m, 7, false);
                    const std::string trSlot = TranslateUiDynamic(slotBadge, lang);
                    const std::string trRewind = TranslateUiDynamic(rewindBadge, lang);
                    const bool leakedEnglish =
                        trSlot.find("Saved") != std::string::npos ||
                        trRewind.find("Saved") != std::string::npos ||
                        trSlot.find(kEnMonths[static_cast<size_t>(m)]) != std::string::npos ||
                        trRewind.find(kEnMonths[static_cast<size_t>(m)]) != std::string::npos;
                    Require(!leakedEnglish,
                            (std::string("savestate i18n: English token leaked for ") + lang).c_str());
                }
            }

            // Verify zh-Hans & zh-Hant translated timestamp hanzi are inside GB2312 / Big5 L1 and UI corpus.
            const auto checkHanziInRanges = [](const std::string& utf8, const uint16_t* ranges) -> bool {
                size_t count = 0U;
                for (size_t i = 0U; i < utf8.size();) {
                    const unsigned char b0 = static_cast<unsigned char>(utf8[i]);
                    uint32_t cp = 0U;
                    if (b0 < 0x80U) {
                        cp = b0;
                        ++i;
                    } else if ((b0 & 0xE0U) == 0xC0U && i + 1U < utf8.size()) {
                        cp = ((b0 & 0x1FU) << 6U) | (static_cast<unsigned char>(utf8[i + 1U]) & 0x3FU);
                        i += 2U;
                    } else if ((b0 & 0xF0U) == 0xE0U && i + 2U < utf8.size()) {
                        cp = ((b0 & 0x0FU) << 12U) |
                             ((static_cast<unsigned char>(utf8[i + 1U]) & 0x3FU) << 6U) |
                             (static_cast<unsigned char>(utf8[i + 2U]) & 0x3FU);
                        i += 3U;
                    } else {
                        return false;
                    }
                    if (cp >= 0x4E00U && cp <= 0x9FFFU) {
                        ++count;
                        if (!CjkRangeContainsCodepoint(ranges, cp)) {
                            return false;
                        }
                    }
                }
                return count > 0U;
            };
            const std::string cnTs = TranslateUiDynamic(slotOtherDay, "zh-Hans");
            const std::string twTs = TranslateUiDynamic(slotOtherDay, "zh-Hant");
            Require(checkHanziInRanges(cnTs, Gb2312SimplifiedChineseRanges()) &&
                        checkHanziInRanges(twTs, Big5CommonTraditionalChineseRanges()) &&
                        CollectUiGlyphCorpus("zh-Hans").find(TranslateUiCStr("Saved", "zh-Hans")) != std::string::npos &&
                        CollectUiGlyphCorpus("zh-Hant").find(TranslateUiCStr("Saved", "zh-Hant")) != std::string::npos,
                    "savestate i18n: zh-Hans/zh-Hant timestamp hanzi covered by GB2312, Big5 L1, and UI corpus");
        }
    }

    // Shared cutscene skip provider, controller state machine, input consumption,
    // pill geometry (720p/1080p + bottom-right FPS clearance), and 12-language i18n.
    {
        using StarboardCtr::ApplyCutsceneSkipInputMask;
        using StarboardCtr::ComputeCutsceneSkipPillLayout;
        using StarboardCtr::CutsceneSkipController;
        using StarboardCtr::CutsceneSkipFrameInput;
        using StarboardCtr::CutsceneSkipFrameState;
        using StarboardCtr::CutsceneSkipLabelKey;
        using StarboardCtr::CutsceneSkipProvider;
        using StarboardCtr::CutsceneSkipStatus;
        using StarboardCtr::CutsceneSkipTriggerMode;
        using StarboardCtr::ShouldConsumeCutsceneSkipPlus;

        struct MockCutscene {
            CutsceneSkipStatus Status{};
            int QueryCalls = 0;
            int TriggerCalls = 0;
            bool AcceptTrigger = true;
        };

        const auto makeProvider = [](MockCutscene& mock, bool consumePlus = true) {
            CutsceneSkipProvider provider{};
            provider.UserData = &mock;
            provider.ConsumePlusWhileActive = consumePlus;
            provider.QueryStatus = [](void* ud) -> CutsceneSkipStatus {
                auto& m = *static_cast<MockCutscene*>(ud);
                ++m.QueryCalls;
                return m.Status;
            };
            provider.TriggerSkip = [](void* ud) -> bool {
                auto& m = *static_cast<MockCutscene*>(ud);
                ++m.TriggerCalls;
                return m.AcceptTrigger;
            };
            return provider;
        };

        // 0. Disabled provider is a safe zero-state no-op.
        {
            CutsceneSkipController ctrl;
            CutsceneSkipProvider empty{};
            Require(!empty.Enabled(), "cutscene skip: default provider is disabled");
            const auto st = ctrl.Step(empty, {1.0, false, true, true});
            Require(!st.Active && !st.Visible && !st.ConsumePlus && !st.TriggeredThisFrame,
                    "cutscene skip: disabled provider stays idle");
        }

        // 1. PressPlus rising-edge gating: ignores already-held +, respects Waiting,
        //    fires once on fresh press, never double-fires while held, supports pointer tap.
        {
            MockCutscene mock{};
            mock.Status = {false, false, CutsceneSkipTriggerMode::PressPlus, 0.55F};
            const auto provider = makeProvider(mock, true);
            CutsceneSkipController ctrl;

            double t = 1.0;
            constexpr double kDt = 1.0 / 60.0;
            // Hold + BEFORE cutscene starts.
            auto st = ctrl.Step(provider, {t, false, true, false});
            Require(!st.Active && !st.ConsumePlus && mock.TriggerCalls == 0,
                    "cutscene skip PressPlus: inactive before cutscene");

            // Enter cutscene with Active=true, Waiting=true while + is STILL held.
            mock.Status.Active = true;
            mock.Status.Waiting = true;
            t += kDt;
            st = ctrl.Step(provider, {t, false, true, false});
            Require(st.Active && st.Waiting && st.ConsumePlus && !st.TriggeredThisFrame &&
                        mock.TriggerCalls == 0,
                    "cutscene skip PressPlus: ignores + already held when entering cutscene");

            // Continue holding + for several frames: still must NOT trigger.
            for (int i = 0; i < 6; ++i) {
                t += kDt;
                st = ctrl.Step(provider, {t, false, true, false});
            }
            Require(mock.TriggerCalls == 0,
                    "cutscene skip PressPlus: continued pre-held + never triggers");

            // Waiting=false suppresses trigger even on fresh press.
            mock.Status.Waiting = false;
            t += kDt;
            st = ctrl.Step(provider, {t, false, false, false}); // release
            t += kDt;
            st = ctrl.Step(provider, {t, false, true, false}); // press while Waiting=false
            Require(mock.TriggerCalls == 0 && st.ConsumePlus,
                    "cutscene skip PressPlus: Waiting=false blocks trigger while consuming +");

            // Transition Waiting false -> true while + is held: still ignored!
            mock.Status.Waiting = true;
            t += kDt;
            st = ctrl.Step(provider, {t, false, true, false});
            Require(mock.TriggerCalls == 0,
                    "cutscene skip PressPlus: ignores + held across Waiting false->true");

            // Release +, then fresh press -> fires ONCE and enters Skipping feedback.
            t += kDt;
            st = ctrl.Step(provider, {t, false, false, false});
            Require(std::string_view(CutsceneSkipLabelKey(st)) == "Skip",
                    "cutscene skip PressPlus: label key is 'Skip'");
            t += kDt;
            st = ctrl.Step(provider, {t, false, true, false});
            Require(st.TriggeredThisFrame && st.TriggerAcceptedThisFrame &&
                        mock.TriggerCalls == 1 && st.Skipping &&
                        std::string_view(CutsceneSkipLabelKey(st)) == "Skipping...",
                    "cutscene skip PressPlus: fresh press fires once and switches to 'Skipping...'");

            // Holding + after triggering must never double-fire.
            for (int i = 0; i < 5; ++i) {
                t += kDt;
                st = ctrl.Step(provider, {t, false, true, false});
                Require(!st.TriggeredThisFrame,
                        "cutscene skip PressPlus: holding + after fire never double-fires");
            }
            Require(mock.TriggerCalls == 1, "cutscene skip PressPlus: exact single trigger call");

            // Release + and verify Start swallow stays latched until release after cutscene ends.
            mock.Status.Active = false;
            mock.Status.Waiting = false;
            t += kDt;
            st = ctrl.Step(provider, {t, false, true, false});
            constexpr uint32_t kStartMask = 1U << 3U;
            uint32_t hidBtns = kStartMask | (1U << 0U);
            ApplyCutsceneSkipInputMask(hidBtns, kStartMask, st);
            Require(ShouldConsumeCutsceneSkipPlus(st) && (hidBtns & kStartMask) == 0U &&
                        (hidBtns & (1U << 0U)) != 0U,
                    "cutscene skip PressPlus: swallow stays latched until + is released");
            t += kDt;
            st = ctrl.Step(provider, {t, false, false, false});
            Require(!ShouldConsumeCutsceneSkipPlus(st),
                    "cutscene skip PressPlus: swallow clears immediately after + release");

            // Pointer tap triggers in PressPlus mode when active and waiting.
            mock.Status.Active = true;
            mock.Status.Waiting = true;
            t += kDt;
            st = ctrl.Step(provider, {t, false, false, true});
            Require(st.TriggeredThisFrame && mock.TriggerCalls == 2,
                    "cutscene skip PressPlus: touch tap triggers skip cleanly");
        }

        // 2. HoldPlus: smooth accumulation, early release cancel, single fire at 100%,
        //    re-arm after release, reset on cutscene end, and ConsumePlusWhileActive=false.
        {
            MockCutscene mock{};
            mock.Status = {true, true, CutsceneSkipTriggerMode::HoldPlus, 0.50F};
            const auto provider = makeProvider(mock, true);
            CutsceneSkipController ctrl;

            double t = 10.0;
            constexpr double kDt = 0.05; // 50 ms steps (within 100 ms clamp)
            auto st = ctrl.Step(provider, {t, false, false, false});
            Require(std::string_view(CutsceneSkipLabelKey(st)) == "Hold to skip" &&
                        st.HoldProgress == 0.0F,
                    "cutscene skip HoldPlus: initial state and 'Hold to skip' label");

            // Hold for 0.25s (50%) -> smooth monotonic progress, no trigger yet.
            float prevProg = 0.0F;
            for (int i = 0; i < 5; ++i) {
                t += kDt;
                st = ctrl.Step(provider, {t, false, true, false});
                Require(st.HoldProgress > prevProg && st.HoldProgress < 1.0F && !st.TriggeredThisFrame,
                        "cutscene skip HoldPlus: monotonic progress accumulation before 100%");
                prevProg = st.HoldProgress;
            }
            Require(std::abs(st.HoldProgress - 0.50F) < 0.02F && mock.TriggerCalls == 0,
                    "cutscene skip HoldPlus: ~50% progress after half hold duration");

            // Early release cancels cleanly back to 0.0 without triggering.
            t += kDt;
            st = ctrl.Step(provider, {t, false, false, false});
            Require(st.HoldProgress == 0.0F && mock.TriggerCalls == 0,
                    "cutscene skip HoldPlus: early release resets progress to 0");

            // Full fresh hold (10 * 0.05s = 0.50s) triggers ONCE at 100%.
            for (int i = 0; i < 9; ++i) {
                t += kDt;
                st = ctrl.Step(provider, {t, false, true, false});
                Require(!st.TriggeredThisFrame, "cutscene skip HoldPlus: does not fire before 100%");
            }
            t += kDt;
            st = ctrl.Step(provider, {t, false, true, false});
            Require(st.TriggeredThisFrame && st.TriggerAcceptedThisFrame &&
                        st.HoldProgress == 1.0F && mock.TriggerCalls == 1 && st.Skipping,
                    "cutscene skip HoldPlus: fires once at 100% hold");

            // Keep holding + past 100% for another 1.0s: must NEVER double-fire.
            for (int i = 0; i < 20; ++i) {
                t += kDt;
                st = ctrl.Step(provider, {t, false, true, false});
                Require(!st.TriggeredThisFrame && st.HoldProgress == 0.0F,
                        "cutscene skip HoldPlus: continued hold past 100% never double-fires");
            }
            Require(mock.TriggerCalls == 1, "cutscene skip HoldPlus: still 1 trigger while held");

            // Release + -> cleanly re-armed; another full 0.50s hold triggers a second time.
            t += kDt;
            st = ctrl.Step(provider, {t, false, false, false});
            for (int i = 0; i < 10; ++i) {
                t += kDt;
                st = ctrl.Step(provider, {t, false, true, false});
            }
            Require(mock.TriggerCalls == 2 && st.TriggeredThisFrame,
                    "cutscene skip HoldPlus: release cleanly re-arms for next full hold");

            // Cutscene exit mid-hold resets progress cleanly; dt jump is clamped.
            t += kDt;
            st = ctrl.Step(provider, {t, false, false, false}); // release to re-arm
            t += 5.0; // huge sleep/resume jump while pressing + -> clamped to 0.10s (20%, NOT 100%)
            st = ctrl.Step(provider, {t, false, true, false});
            Require(mock.TriggerCalls == 2 && st.HoldProgress > 0.15F && st.HoldProgress < 0.25F,
                    "cutscene skip HoldPlus: huge dt jump clamped so resume cannot instant-skip");
            mock.Status.Active = false;
            mock.Status.Waiting = false;
            t += kDt;
            st = ctrl.Step(provider, {t, false, true, false});
            Require(st.HoldProgress == 0.0F && !st.Active,
                    "cutscene skip HoldPlus: cutscene end resets hold progress");

            // ConsumePlusWhileActive = false leaves guest Start untouched.
            const auto passthroughProvider = makeProvider(mock, false);
            mock.Status.Active = true;
            mock.Status.Waiting = true;
            t += kDt;
            st = ctrl.Step(passthroughProvider, {t, false, true, false});
            constexpr uint32_t kStartMask = 1U << 3U;
            uint32_t hidBtns = kStartMask;
            ApplyCutsceneSkipInputMask(hidBtns, kStartMask, st);
            Require(!st.ConsumePlus && (hidBtns & kStartMask) == kStartMask,
                    "cutscene skip: ConsumePlusWhileActive=false preserves guest Start bit");
        }

        // 3. Smooth fade-in/fade-out (zero 1-frame pop on scene cuts) & Settings suppression.
        {
            MockCutscene mock{};
            mock.Status = {false, false, CutsceneSkipTriggerMode::HoldPlus, 0.55F};
            const auto provider = makeProvider(mock, true);
            CutsceneSkipController ctrl;

            double t = 20.0;
            constexpr double kDt = 1.0 / 60.0;
            (void)ctrl.Step(provider, {t, false, false, false});

            // 1-frame transient Active && Waiting blip on scene cut -> MUST stay invisible!
            mock.Status.Active = true;
            mock.Status.Waiting = true;
            t += kDt;
            auto st = ctrl.Step(provider, {t, false, false, false});
            Require(st.Alpha == 0.0F && !st.Visible,
                    "cutscene skip fade: 1-frame scene-cut blip never pops visibly");

            mock.Status.Active = false;
            mock.Status.Waiting = false;
            t += kDt;
            st = ctrl.Step(provider, {t, false, false, false});
            Require(st.Alpha == 0.0F && !st.Visible,
                    "cutscene skip fade: returns cleanly to zero after 1-frame blip");

            // Sustained cutscene ramps alpha smoothly 0 -> 1 over ~0.25s.
            mock.Status.Active = true;
            mock.Status.Waiting = true;
            float lastAlpha = 0.0F;
            bool sawPartialAlpha = false;
            for (int i = 0; i < 30; ++i) {
                t += kDt;
                st = ctrl.Step(provider, {t, false, false, false});
                Require(st.Alpha >= lastAlpha, "cutscene skip fade: fade-in alpha is monotonic");
                if (st.Alpha > 0.05F && st.Alpha < 0.95F) sawPartialAlpha = true;
                lastAlpha = st.Alpha;
            }
            Require(sawPartialAlpha && st.Visible && st.Alpha >= 0.99F,
                    "cutscene skip fade: reaches full alpha smoothly with intermediate frames");

            // Cutscene end fades out smoothly 1 -> 0 while preserving mode/label.
            mock.Status.Active = false;
            mock.Status.Waiting = false;
            bool sawPartialFadeOut = false;
            for (int i = 0; i < 20; ++i) {
                t += kDt;
                st = ctrl.Step(provider, {t, false, false, false});
                if (st.Alpha > 0.05F && st.Alpha < 0.95F) {
                    sawPartialFadeOut = true;
                    Require(st.Visible && st.Mode == CutsceneSkipTriggerMode::HoldPlus,
                            "cutscene skip fade: preserves last mode while fading out");
                }
            }
            Require(sawPartialFadeOut && !st.Visible && st.Alpha == 0.0F,
                    "cutscene skip fade: fades out smoothly to 0");

            // Settings / host modal suppression: QueryStatus MUST NOT be called!
            mock.Status.Active = true;
            mock.Status.Waiting = true;
            for (int i = 0; i < 25; ++i) {
                t += kDt;
                st = ctrl.Step(provider, {t, false, false, false});
            }
            Require(st.Visible && st.Alpha >= 0.99F, "cutscene skip suppress: visible before Settings");
            const int queriesBeforeSuppress = mock.QueryCalls;
            t += kDt;
            st = ctrl.Step(provider, {t, true, true, false}); // Suppressed=true, PlusHeld=true
            Require(mock.QueryCalls == queriesBeforeSuppress && !st.Visible && st.Alpha == 0.0F &&
                        !st.ConsumePlus && mock.TriggerCalls == 0,
                    "cutscene skip suppress: Settings open suppresses pill and skips QueryStatus");
            t += kDt;
            st = ctrl.Step(provider, {t, true, true, false});
            Require(mock.QueryCalls == queriesBeforeSuppress,
                    "cutscene skip suppress: QueryStatus stays uncalled while suppressed");
            // Unsuppress while + is still held -> must NOT fire on exit from Settings!
            mock.Status.Mode = CutsceneSkipTriggerMode::PressPlus;
            t += kDt;
            st = ctrl.Step(provider, {t, false, true, false});
            Require(mock.QueryCalls == queriesBeforeSuppress + 1 && mock.TriggerCalls == 0,
                    "cutscene skip suppress: holding + while closing Settings never triggers skip");
        }

        // 3b. Hidden-until-pressed HoldPlus mode & configurable per-game accent color.
        {
            using StarboardCtr::kCutsceneSkipAccentAmber;
            using StarboardCtr::kCutsceneSkipAccentCrimson;
            using StarboardCtr::kCutsceneSkipAccentGold;
            using StarboardCtr::PackCutsceneSkipRgba32;
            using StarboardCtr::ResolveCutsceneSkipAccentRgba32;

            const uint32_t themeRim = PackCutsceneSkipRgba32(100U, 140U, 220U, 255U);
            const uint32_t statusOverride = PackCutsceneSkipRgba32(255U, 96U, 96U, 255U);
            Require(ResolveCutsceneSkipAccentRgba32(statusOverride, kCutsceneSkipAccentGold, themeRim) ==
                        statusOverride,
                    "cutscene skip accent: status override takes highest priority");
            Require(ResolveCutsceneSkipAccentRgba32(0U, kCutsceneSkipAccentGold, themeRim) ==
                        kCutsceneSkipAccentGold,
                    "cutscene skip accent: provider per-game accent overrides theme rim");
            Require(ResolveCutsceneSkipAccentRgba32(0U, 0U, themeRim) == themeRim,
                    "cutscene skip accent: zero accent falls back cleanly to MenuTheme.SelectRim");
            Require(ResolveCutsceneSkipAccentRgba32(0U, 0U, 0U) != 0U &&
                        kCutsceneSkipAccentCrimson != kCutsceneSkipAccentGold &&
                        kCutsceneSkipAccentAmber != kCutsceneSkipAccentGold,
                    "cutscene skip accent: distinct color presets and non-zero fallback");

            MockCutscene mock{};
            mock.Status = {true, true, CutsceneSkipTriggerMode::HoldPlus, 0.50F};
            auto hiddenProvider = makeProvider(mock, true);
            hiddenProvider.HiddenUntilPressed = true;
            hiddenProvider.AccentRgba32 = kCutsceneSkipAccentGold;
            CutsceneSkipController ctrl;

            double t = 40.0;
            constexpr double kDt = 1.0 / 60.0;
            // Stay completely hidden while cutscene is active and + is NOT pressed.
            for (int i = 0; i < 30; ++i) {
                t += kDt;
                const auto st = ctrl.Step(hiddenProvider, {t, false, false, false});
                Require(st.Active && st.Waiting && !st.Visible && st.Alpha == 0.0F &&
                            st.ConsumePlus && st.AccentRgba32 == kCutsceneSkipAccentGold,
                        "cutscene skip hidden-until-pressed: stays invisible while idle");
            }
            // Fresh + press immediately starts revealing the pill on frame 1 with gold accent.
            t += kDt;
            auto st = ctrl.Step(hiddenProvider, {t, false, true, false});
            Require(st.Visible && st.Alpha > 0.0F && st.HoldProgress > 0.0F &&
                        st.AccentRgba32 == kCutsceneSkipAccentGold,
                    "cutscene skip hidden-until-pressed: reveals immediately on + press");
            // Early release fades back out while preserving accent color across fade-out.
            for (int i = 0; i < 20; ++i) {
                t += kDt;
                st = ctrl.Step(hiddenProvider, {t, false, false, false});
                if (st.Visible) {
                    Require(st.AccentRgba32 == kCutsceneSkipAccentGold,
                            "cutscene skip hidden-until-pressed: preserves accent color while fading out");
                }
            }
            Require(!st.Visible && st.Alpha == 0.0F && mock.TriggerCalls == 0,
                    "cutscene skip hidden-until-pressed: fades cleanly back to hidden on release");
            // Full hold reaches 100%, triggers once, and stays visible for "Skipping..." feedback.
            for (int i = 0; i < 35; ++i) {
                t += kDt;
                st = ctrl.Step(hiddenProvider, {t, false, true, false});
                if (st.TriggeredThisFrame) {
                    break;
                }
            }
            Require(mock.TriggerCalls == 1 && st.Skipping && st.Visible,
                    "cutscene skip hidden-until-pressed: triggers at 100% and stays visible for Skipping feedback");
        }

        // 4. Pill geometry at 720p & 1080p: safe margins and bottom-right FPS clearance.
        {
            const auto checkGeom = [&](float w, float h) {
                // Match ComputeCornerHudPillMetrics(h).
                const float fpsFont = std::max(14.0F, std::round(h / 40.0F));
                const float fpsPadY = std::round(fpsFont * 0.22F);
                const float fpsPillH = fpsFont + fpsPadY * 2.0F;
                const float fpsMarginY = std::round(h * 0.010F);
                const float fpsGap = std::round(h * 0.008F);
                const auto plain = ComputeCutsceneSkipPillLayout(w, h, 120.0F * (h / 720.0F), 1.0F, false);
                const auto withFps = ComputeCutsceneSkipPillLayout(
                    w, h, 120.0F * (h / 720.0F), 1.0F, true, fpsPillH, fpsMarginY, fpsGap);
                const auto withFpsDefaults = ComputeCutsceneSkipPillLayout(
                    w, h, 120.0F * (h / 720.0F), 1.0F, true);
                const float fpsTop = h - fpsMarginY - fpsPillH;
                Require(plain.Valid() && plain.X >= 0.0F && plain.Y >= 0.0F &&
                            plain.X + plain.W <= w && plain.Y + plain.H <= h,
                        "cutscene skip layout: pill fits cleanly inside viewport");
                Require(withFps.Valid() && (withFps.Y + withFps.H) < fpsTop &&
                            withFps.Y < plain.Y &&
                            withFpsDefaults.Valid() && (withFpsDefaults.Y + withFpsDefaults.H) < fpsTop,
                        "cutscene skip layout: lifts cleanly above bottom-right FPS pill");
                Require(plain.ContainsPoint(plain.BadgeCenterX, plain.BadgeCenterY) &&
                            !plain.ContainsPoint(plain.X - 2.0F, plain.Y),
                        "cutscene skip layout: ContainsPoint hit-test accurate");
            };
            checkGeom(1280.0F, 720.0F);
            checkGeom(1920.0F, 1080.0F);
        }

        // 5. Complete 12-language pure-ASCII i18n & GB2312 / Big5 L1 CJK coverage.
        {
            using Sm3dlNativeGame::Big5CommonTraditionalChineseRanges;
            using Sm3dlNativeGame::CjkRangeContainsCodepoint;
            using Sm3dlNativeGame::CollectUiGlyphCorpus;
            using Sm3dlNativeGame::Gb2312SimplifiedChineseRanges;
            using Sm3dlNativeGame::TranslateUiCStr;
            using Sm3dlNativeGame::TranslateUiText;

            constexpr std::array<const char*, 3> kSkipKeys = {
                "Skip", "Hold to skip", "Skipping...",
            };
            constexpr std::array<const char*, 11> kNonEnLangs = {
                "de", "fr", "es", "it", "nl", "pt", "ru", "ja", "ko", "zh-Hans", "zh-Hant",
            };
            for (const char* key : kSkipKeys) {
                Require(TranslateUiText(key, "en") == nullptr &&
                            std::string_view(TranslateUiCStr(key, "en")) == key,
                        "cutscene skip i18n: English returns pass-through");
                for (const char* lang : kNonEnLangs) {
                    const char* tr = TranslateUiText(key, lang);
                    Require(tr != nullptr && tr[0] != '\0' && std::string_view(tr) != key,
                            (std::string("cutscene skip i18n: missing translation for '") + key +
                             "' in " + lang).c_str());
                }
            }

            const auto checkHanziCovered = [](const char* utf8, const uint16_t* ranges) -> bool {
                if (utf8 == nullptr) return false;
                const auto* p = reinterpret_cast<const unsigned char*>(utf8);
                size_t hanzi = 0U;
                while (*p != 0U) {
                    uint32_t cp = 0U;
                    if (*p < 0x80U) {
                        cp = *p++;
                    } else if ((*p & 0xE0U) == 0xC0U && p[1] != 0U) {
                        cp = ((static_cast<uint32_t>(p[0]) & 0x1FU) << 6U) |
                             (static_cast<uint32_t>(p[1]) & 0x3FU);
                        p += 2;
                    } else if ((*p & 0xF0U) == 0xE0U && p[1] != 0U && p[2] != 0U) {
                        cp = ((static_cast<uint32_t>(p[0]) & 0x0FU) << 12U) |
                             ((static_cast<uint32_t>(p[1]) & 0x3FU) << 6U) |
                             (static_cast<uint32_t>(p[2]) & 0x3FU);
                        p += 3;
                    } else {
                        return false;
                    }
                    if (cp >= 0x4E00U && cp <= 0x9FFFU) {
                        ++hanzi;
                        if (!CjkRangeContainsCodepoint(ranges, cp)) return false;
                    }
                }
                return hanzi > 0U;
            };

            const std::string cnCorpus = CollectUiGlyphCorpus("zh-Hans");
            const std::string twCorpus = CollectUiGlyphCorpus("zh-Hant");
            for (const char* key : kSkipKeys) {
                const char* cn = TranslateUiText(key, "zh-Hans");
                const char* tw = TranslateUiText(key, "zh-Hant");
                Require(checkHanziCovered(cn, Gb2312SimplifiedChineseRanges()) &&
                            cnCorpus.find(cn) != std::string::npos,
                        "cutscene skip i18n: zh-Hans covered by GB2312 and UI glyph corpus");
                Require(checkHanziCovered(tw, Big5CommonTraditionalChineseRanges()) &&
                            twCorpus.find(tw) != std::string::npos,
                        "cutscene skip i18n: zh-Hant covered by Big5 L1 and UI glyph corpus");
            }
        }
    }

    // CoalescingAsyncFileWriter: background write coalescing, delete, FlushIfPending,
    // clean joinable Shutdown drain, and post-shutdown synchronous fallback.
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path tmpDir = fs::temp_directory_path(ec) / "starboard_async_writer_test";
        fs::remove_all(tmpDir, ec);
        fs::create_directories(tmpDir, ec);
        const std::string pA = (tmpDir / "setting_a").string();
        const std::string pB = (tmpDir / "setting_b").string();
        const auto readAll = [](const std::string& p) -> std::optional<std::string> {
            std::ifstream in(p, std::ios::binary);
            if (!in) return std::nullopt;
            return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        };
        {
            StarboardCtr::CoalescingAsyncFileWriter writer;
            writer.Enqueue(pA, std::string("1"));
            writer.Enqueue(pA, std::string("2"));
            writer.Enqueue(pA, std::string("3"));
            writer.Enqueue(pB, std::string("on"));
            writer.FlushIfPending(pA);
            Require(readAll(pA) == std::optional<std::string>("3"),
                    "async writer: coalesced latest value visible after FlushIfPending");
            writer.Enqueue(pB, std::nullopt);
            writer.Shutdown();
            Require(!readAll(pB).has_value(),
                    "async writer: delete drains cleanly on Shutdown");
            // Post-shutdown fallback writes synchronously so late saves are never dropped.
            writer.Enqueue(pB, std::string("post"));
            Require(readAll(pB) == std::optional<std::string>("post"),
                    "async writer: post-shutdown fallback writes synchronously");
        }
        fs::remove_all(tmpDir, ec);
    }

    // Player 2 (secondary controller / pad1) Settings menu shortcut & navigation:
    // P2 pressing L3 + R3 (or alternate combos) opens, navigates, and closes
    // Settings cleanly; cross-controller half-chords (P1 L3 + P2 R3) are
    // rejected; P2 stray gameplay buttons never leak when closed.
    {
        using namespace Sm3dlNativeGame::SettingsMenu;
        Row r1{"widescreen", "Widescreen", "widescreen", Applies::Now,
               {{"Off", std::string("0"), 0}, {"On", std::nullopt, 0}}, 1, 1};
        r1.Category = "Display";
        Row r2{"hud_overlay", "HUD overlay", "hud_overlay", Applies::Now,
               {{"Off", std::string("0"), 0}, {"On", std::nullopt, 0}}, 1, 1};
        r2.Category = "Controls";
        Menu menu({r1, r2});
        menu.SetShortcutCombo(ShortcutCombo::L3R3);

        auto stepWithPads = [&](const Buttons& p1, const Buttons& p2, double dt) {
            Buttons combined = p1;
            const bool p2Combo = MergeSecondaryMenuButtons(
                combined, p2, menu.ActiveShortcutCombo(), menu.Open(), menu.HoldsInput());
            (void)p2Combo;
            return menu.Update(combined, dt);
        };

        // 1) Cross-controller half-chord (P1 L3 + P2 R3) must NEVER open Settings.
        Buttons p1Half{};
        p1Half.L3 = true;
        Buttons p2Half{};
        p2Half.R3 = true;
        p2Half.A = true;
        p2Half.L = true;
        for (int i = 0; i < 40; ++i) {
            (void)stepWithPads(p1Half, p2Half, 0.02);
        }
        Require(!menu.Open(), "p2 shortcut: cross-controller half-chord (P1 L3 + P2 R3) must not open Settings");

        // 2) P2 stray L3 + L (quick-savestate buttons) must NOT merge into P1 when closed.
        Buttons dstClosed{};
        Buttons p2Stray{};
        p2Stray.L3 = true;
        p2Stray.L = true;
        p2Stray.A = true;
        Require(!MergeSecondaryMenuButtons(dstClosed, p2Stray, ShortcutCombo::L3R3, false, false),
                "p2 shortcut: stray L3+L is not L3+R3 combo");
        Require(!dstClosed.L3 && !dstClosed.L && !dstClosed.A,
                "p2 shortcut: stray P2 buttons must not leak into menuButtons while closed");

        // 3) P2 alone holding L3 + R3 for 0.5s opens Settings while P1 stays idle.
        Buttons idle{};
        Buttons p2Open{};
        p2Open.L3 = true;
        p2Open.R3 = true;
        Require(MergeSecondaryMenuButtons(dstClosed, p2Open, ShortcutCombo::L3R3, false, false) &&
                    dstClosed.L3 && dstClosed.R3,
                "p2 shortcut: complete L3+R3 on P2 merges combo buttons cleanly");
        for (int i = 0; i < 30; ++i) {
            (void)stepWithPads(idle, p2Open, 0.02);
        }
        Require(menu.Open(), "p2 shortcut: P2 holding L3+R3 for 0.5s opens Settings");
        // Release L3+R3.
        (void)stepWithPads(idle, idle, 0.02);
        Require(menu.Open(), "p2 shortcut: Settings stays open after P2 releases L3+R3");

        // 4) While open, P2 can navigate from Categories -> Settings and toggle a row.
        Buttons p2Enter{};
        p2Enter.A = true;
        (void)stepWithPads(idle, p2Enter, 0.02);
        (void)stepWithPads(idle, idle, 0.02);
        Buttons p2Right{};
        p2Right.Right = true;
        const auto change = stepWithPads(idle, p2Right, 0.02);
        Require(change.has_value() && change->RowIndex == 0U && change->Value == 0,
                "p2 shortcut: P2 navigates and toggles settings row while open");
        (void)stepWithPads(idle, idle, 0.02);

        // 5) P2 holding L3 + R3 closes Settings and enters release-wait until P2 releases.
        for (int i = 0; i < 30; ++i) {
            (void)stepWithPads(idle, p2Open, 0.02);
        }
        Require(!menu.Open() && menu.HoldsInput(),
                "p2 shortcut: P2 holding L3+R3 closes Settings and holds input until release");
        // P2 releases L3 one frame before R3: release-wait stays active until R3 is also up.
        Buttons p2PartialRelease{};
        p2PartialRelease.R3 = true;
        (void)stepWithPads(idle, p2PartialRelease, 0.02);
        Require(menu.HoldsInput(),
                "p2 shortcut: release-wait holds while P2 still holds one combo button");
        (void)stepWithPads(idle, idle, 0.02);
        Require(!menu.HoldsInput(),
                "p2 shortcut: release-wait clears once P2 releases all combo buttons");

        // 6) P1 holding L3 + R3 still opens and closes Settings identically.
        Buttons p1Open{};
        p1Open.L3 = true;
        p1Open.R3 = true;
        for (int i = 0; i < 30; ++i) {
            (void)stepWithPads(p1Open, idle, 0.02);
        }
        Require(menu.Open(), "p1 shortcut: P1 L3+R3 still opens Settings");
        (void)stepWithPads(idle, idle, 0.02);
        for (int i = 0; i < 30; ++i) {
            (void)stepWithPads(p1Open, idle, 0.02);
        }
        Require(!menu.Open(), "p1 shortcut: P1 L3+R3 closes Settings");
        (void)stepWithPads(idle, idle, 0.02);

        // 7) Alternate combo (ZL + ZR + Minus): P2 triggers it, cross-pad half-chord rejected.
        menu.SetShortcutCombo(ShortcutCombo::ZlZrMinus);
        Buttons p1ZlZr{};
        p1ZlZr.ZL = true;
        p1ZlZr.ZR = true;
        Buttons p2Minus{};
        p2Minus.Minus = true;
        for (int i = 0; i < 30; ++i) {
            (void)stepWithPads(p1ZlZr, p2Minus, 0.02);
        }
        Require(!menu.Open(), "p2 shortcut: cross-controller ZL+ZR + Minus half-chord rejected");
        Buttons p2Alt{};
        p2Alt.ZL = true;
        p2Alt.ZR = true;
        p2Alt.Minus = true;
        for (int i = 0; i < 30; ++i) {
            (void)stepWithPads(idle, p2Alt, 0.02);
        }
        Require(menu.Open(), "p2 shortcut: P2 complete ZL+ZR+Minus opens Settings");
    }

    // Hardware MSAA (config/deko3d_msaa) & Code Patch (config/code_patch_enabled)
    // setting round-trip, summary tokens, placement visibility, and zero-overflow checks.
    {
        // 1. Hardware MSAA parser / file-text / live-override round-trip across all 7 modes.
        Require(ParseDeko3dMsaaMenuIndex(std::nullopt) == 0 &&
                    !Deko3dMsaaFileTextForMenuIndex(0).has_value() &&
                    Deko3dMsaaOverrideForMenuIndex(0) == -2,
                "deko3d_msaa Default deletes override file and restores title default");
        constexpr std::array<std::pair<const char*, int>, 11> kMsaaCases{{
            {"0", 1}, {"off", 1}, {"2", 2}, {"2x", 2}, {"4", 3}, {"4x", 3},
            {"8", 4}, {"8x", 4}, {"1", 5}, {"auto", 5}, {"9", 6},
        }};
        for (const auto& [text, expectedIdx] : kMsaaCases) {
            Require(ParseDeko3dMsaaMenuIndex(std::string_view(text)) == expectedIdx,
                    "ParseDeko3dMsaaMenuIndex parses valid config tokens");
        }
        Require(ParseDeko3dMsaaMenuIndex(std::string_view("ultra")) == 6 &&
                    ParseDeko3dMsaaMenuIndex(std::string_view("")) == 5 &&
                    ParseDeko3dMsaaMenuIndex(std::string_view("bogus")) == 0,
                "ParseDeko3dMsaaMenuIndex handles ultra, empty-file auto, and fallback default");
        for (int idx = 0; idx <= 6; ++idx) {
            const auto fileText = Deko3dMsaaFileTextForMenuIndex(idx);
            const int roundTrip = ParseDeko3dMsaaMenuIndex(
                fileText.has_value() ? std::optional<std::string_view>(*fileText) : std::nullopt);
            Require(roundTrip == idx, "deko3d_msaa menu index round-trips cleanly via config file text");
        }
        Require(Deko3dMsaaOverrideForMenuIndex(1) == 0 &&
                    Deko3dMsaaOverrideForMenuIndex(2) == 2 &&
                    Deko3dMsaaOverrideForMenuIndex(3) == 4 &&
                    Deko3dMsaaOverrideForMenuIndex(4) == 8 &&
                    Deko3dMsaaOverrideForMenuIndex(5) == 1 &&
                    Deko3dMsaaOverrideForMenuIndex(6) == 9,
                "Deko3dMsaaOverrideForMenuIndex maps all explicit MSAA modes accurately");

        // 2. Placement & zero-overflow verification with BOTH Hardware MSAA in Display > Graphics
        //    and optional Code Patch in System (hidden when HasCodePatch=false, shown when true).
        auto makeRowSet = [](bool includeCodePatch) {
            std::vector<Row> rows;
            rows.push_back(MakeSubPageLinkRow("subpage_graphics", "Graphics", "graphics"));
            auto mkBool = [](std::string key, std::string label) {
                Row r;
                r.Key = r.File = std::move(key);
                r.Label = std::move(label);
                r.Values = {{"off", std::nullopt, 0U}, {"on", std::string("1"), 0U}};
                r.Configured = r.Current = 0;
                r.DefaultValue = 0;
                return r;
            };
            rows.push_back(mkBool("fxaa", "Anti-aliasing (FXAA)"));
            {
                Row msaa;
                msaa.Key = msaa.File = "deko3d_msaa";
                msaa.Label = "Hardware MSAA";
                msaa.When = Applies::Now;
                msaa.Values = {
                    {"Default", std::nullopt, 0U}, {"Off", std::string("0"), 0U},
                    {"2x", std::string("2"), 0U},  {"4x", std::string("4"), 0U},
                    {"8x", std::string("8"), 0U},  {"Auto", std::string("1"), 0U},
                    {"Ultra", std::string("9"), 0U},
                };
                msaa.Configured = msaa.Current = 0;
                msaa.DefaultValue = 0;
                rows.push_back(std::move(msaa));
            }
            rows.push_back(mkBool("post_grade", "Remaster grading"));
            rows.push_back(mkBool("post_bloom", "Bloom"));
            rows.push_back(mkBool("post_ao", "Ambient occlusion"));
            rows.push_back(mkBool("ui_upscale", "2D artwork upscale"));
            rows.push_back(mkBool("distance_fog", "Distance fog"));
            rows.push_back(mkBool("language", "Language"));
            if (includeCodePatch) {
                Row cp;
                cp.Key = cp.File = "code_patch_enabled";
                cp.Label = "Code Patch";
                cp.When = Applies::NextStart;
                cp.Values = {{"Off", std::nullopt, 0U}, {"On", std::string("1"), 0U}};
                cp.Configured = cp.Current = 0;
                cp.DefaultValue = 0;
                rows.push_back(std::move(cp));
            }
            rows.push_back(mkBool("reset_all_settings", "Reset all settings"));
            return rows;
        };

        // Without code patch: Graphics has 7 rows (fits 8-slot card), System has NO code_patch_enabled.
        {
            StandardPlacementProfile prof{};
            prof.ShowDistanceFogSetting = true;
            prof.HasMultiLanguage = true;
            prof.HasCodePatch = false;
            std::vector<TitleRowPlacement> titleRows;
            Menu menu(ApplyRowPlacements(makeRowSet(false), BuildStandardRowPlacements(prof, titleRows), false));
            Require(menu.Find("deko3d_msaa") != nullptr &&
                        menu.Find("deko3d_msaa")->Category == "Display" &&
                        menu.Find("deko3d_msaa")->SubPage == "graphics",
                    "deko3d_msaa placed cleanly inside Display > Graphics");
            Require(menu.Find("code_patch_enabled") == nullptr,
                    "code_patch_enabled omitted when HasCodePatch is false");
            Require(FormatGraphicsSubPageSummary(menu) == "Off",
                    "deko3d_msaa Default does not clutter Graphics summary when other effects off");
            (void)menu.SetRowValue("deko3d_msaa", 3); // 4x
            Require(FormatGraphicsSubPageSummary(menu) == "MSAA",
                    "explicit deko3d_msaa (2x..Ultra) reports MSAA in Graphics summary");
            const auto layout720 = ComputeMenuLayoutMetrics(1280.0F, 720.0F, true, menu.MaxCategoryRowCount(), 7U);
            Require(!layout720.Scrollable, "Display > Graphics with 7 rows fits with zero scrollbar at 720p");
        }
        // With code patch installed: System exposes code_patch_enabled cleanly with Off/On persistence.
        {
            StandardPlacementProfile prof{};
            prof.ShowDistanceFogSetting = true;
            prof.HasMultiLanguage = true;
            prof.HasCodePatch = true;
            std::vector<TitleRowPlacement> titleRows;
            Menu menu(ApplyRowPlacements(makeRowSet(true), BuildStandardRowPlacements(prof, titleRows), false));
            const Row* cp = menu.Find("code_patch_enabled");
            Require(cp != nullptr && !cp->Hidden && cp->Category == "System" &&
                        cp->SubPage.empty() && cp->When == Applies::NextStart,
                    "code_patch_enabled appears under System with NextStart when HasCodePatch is true");
            Require(!menu.FileText(static_cast<size_t>(cp - menu.Rows().data())).has_value(),
                    "code_patch_enabled Off removes config/code_patch_enabled");
            (void)menu.SetRowValue("code_patch_enabled", 1);
            const auto onText = menu.FileText(static_cast<size_t>(cp - menu.Rows().data()));
            Require(onText.has_value() && *onText == "1",
                    "code_patch_enabled On writes '1' to config/code_patch_enabled");
        }
    }

    if (gFailures == 0) std::printf("sm3dl_native_settings_menu_tests: all passed\n");
    return gFailures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
