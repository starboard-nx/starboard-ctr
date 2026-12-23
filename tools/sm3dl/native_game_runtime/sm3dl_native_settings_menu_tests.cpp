// Tests of the in-game settings menu's state machine
// (sm3dl_native_settings_menu.h): opening with the held combination, moving,
// changing a value, the comparison-cycle bits and the file action, closing.
#include "ctr_single_screen_layout.h"
#include "sm3dl_native_settings_menu.h"
#include "starboard_title_hooks.h"
#include "starboard_ui_i18n.h"
#include "../../../runtime/three_ds_recomp/include/fast/backends/gfx_deko3d.h"

#include <array>
#include <cstdio>
#include <cstdlib>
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

    if (gFailures == 0) std::printf("sm3dl_native_settings_menu_tests: all passed\n");
    return gFailures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
