// Tests of the in-game settings menu's state machine
// (sm3dl_native_settings_menu.h): opening with the held combination, moving,
// changing a value, the comparison-cycle bits and the file action, closing.
#include "ctr_single_screen_layout.h"
#include "sm3dl_native_settings_menu.h"
#include "starboard_title_hooks.h"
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

    // The combination closes as it opens.
    for (int i = 0; i < 15; ++i) Step(menu, both);
    Require(menu.Open(), "combination opens again");
    Step(menu, none);
    for (int i = 0; i < 15; ++i) Step(menu, both);
    Require(!menu.Open(), "combination closes");
    Require(menu.HoldsInput(), "both sticks still down after closing: held");
    Buttons one;
    one.L3 = true;
    Step(menu, one);
    Require(!menu.HoldsInput(), "one stick button up: released");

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
        Require(!savedHooks.MenuTheme.BoldGameBodyFont, "default theme does not double-draw body font");
        Require(savedHooks.Cheats.Rows.empty() && savedHooks.Cheats.Update == nullptr,
                "default hooks have no hardcoded game cheats");

        auto custom = savedHooks;
        custom.Identity.Slug = "custom_title";
        custom.Identity.UiProfile = "custom_title";
        custom.Native60Hz = true;
        custom.MenuTheme.UseMarioFontIcons = false;
        custom.MenuTheme.BoldGameBodyFont = false;
        custom.MenuTheme.Panel = StarboardCtr::PackRgba32(22, 54, 34, 246);
        StarboardCtr::SetTitleHooks(custom);
        Require(StarboardCtr::GetTitleHooks().Identity.UiProfile == "custom_title", "custom ui profile stored");
        Require(StarboardCtr::GetTitleHooks().Native60Hz, "custom Native60Hz stored");
        Require(!StarboardCtr::GetTitleHooks().MenuTheme.UseMarioFontIcons, "custom icon flag stored");
        Require(StarboardCtr::GetTitleHooks().MenuTheme.Panel == StarboardCtr::PackRgba32(22, 54, 34, 246),
                "custom menu theme color round-trips");
        StarboardCtr::SetTitleHooks(savedHooks);
    }

    // Left/Right stepping on multi-value rows clamps at bounds, repeats when held,
    // and ignores single-value action rows (such as Update game).
    {
        std::vector<Row> rows;
        rows.push_back(Row{"audio_volume", "Volume", "audio_volume", Applies::Now,
                           {{"off", std::string("0"), 0},
                            {"50%", std::string("50"), 0},
                            {"100%", std::nullopt, 0}},
                           2, 2});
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
        Require(!ch.has_value() && lr.Rows()[0].Current == 2, "Right clamps at max value");
        Step(lr, none);

        // Left steps down one value at a time and clamps at 0.
        Step(lr, left, &ch);
        Require(ch.has_value() && ch->Value == 1 && lr.Rows()[0].Current == 1, "Left steps down from 100% to 50%");
        Step(lr, none);
        Step(lr, left, &ch);
        Require(ch.has_value() && ch->Value == 0 && lr.Rows()[0].Current == 0, "Left steps down from 50% to off");
        Step(lr, none);
        Step(lr, left, &ch);
        Require(!ch.has_value() && lr.Rows()[0].Current == 0, "Left clamps at min value");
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

        // Left at min option clamps and never kicks focus back to sidebar.
        Step(tabs, left, &ch); Step(tabs, none);
        Require(!tabs.SidebarFocused() && tabs.Rows()[0].Current == 0 && !ch.has_value(),
                "Left at min clamps without leaving Settings pane");

        // Right adjusts row 0 inside Settings pane; Down wraps inside Display.
        Step(tabs, right, &ch); Step(tabs, none);
        Require(ch.has_value() && ch->RowIndex == 0U && ch->Value == 1,
                "Right adjusts setting value inside Settings pane");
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
            r.Values = {{"off", std::string("0"), 0U}, {"on", std::string("1"), 0U}};
            r.Configured = r.Current = 1;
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

        // distance_fog: default on -> off ("0") -> on ("1").
        Step(display, down); Step(display, none);
        Require(display.Selected() == 1U && display.Find("distance_fog")->Current == 1,
                "distance_fog defaults to on");
        Step(display, left, &ch); Step(display, none);
        Require(ch.has_value() && display.Find("distance_fog")->Current == 0 &&
                    display.FileText(1U) == std::optional<std::string>("0"),
                "distance_fog off writes 0 so disabled state persists");
        Step(display, right, &ch); Step(display, none);
        Require(ch.has_value() && display.Find("distance_fog")->Current == 1 &&
                    display.FileText(1U) == std::optional<std::string>("1"),
                "distance_fog on writes 1");

        // hd_texture_scale: Full (nullopt) -> Half ("half") -> Quarter ("quarter"), clamps on Left/Right.
        Step(display, down); Step(display, none);
        Require(display.Selected() == 2U && !display.FileText(2U).has_value(),
                "hd_texture_scale Full deletes config file");
        Step(display, left, &ch); Step(display, none);
        Require(!ch.has_value() && display.Find("hd_texture_scale")->Current == 0,
                "hd_texture_scale clamps at Full");
        Step(display, right, &ch); Step(display, none);
        Require(ch.has_value() && display.Find("hd_texture_scale")->Current == 1 &&
                    display.FileText(2U) == std::optional<std::string>("half"),
                "hd_texture_scale steps to Half -> half");
        Step(display, right, &ch); Step(display, none);
        Require(ch.has_value() && display.Find("hd_texture_scale")->Current == 2 &&
                    display.FileText(2U) == std::optional<std::string>("quarter"),
                "hd_texture_scale steps to Quarter -> quarter");
        Step(display, right, &ch); Step(display, none);
        Require(!ch.has_value() && display.Find("hd_texture_scale")->Current == 2,
                "hd_texture_scale clamps at Quarter");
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
        const auto addDeadzone = [&](const char* key, const char* label, int initialIdx) {
            Row r;
            r.Key = key;
            r.Label = label;
            r.Category = "Controls";
            r.When = Applies::Now;
            r.Hidden = true; // Hidden until NativeControlConfigRuntime is injected.
            constexpr std::array<const char*, 9> kPcts{
                "5%", "10%", "15%", "18%", "20%", "25%", "30%", "35%", "40%"};
            for (const char* pct : kPcts) {
                r.Values.push_back({pct, std::nullopt, 0U});
            }
            r.Configured = r.Current = initialIdx;
            rows.push_back(std::move(r));
        };
        addDeadzone("left_stick_deadzone", "Left stick deadzone", 1);
        addDeadzone("right_stick_deadzone", "Right stick deadzone", 4);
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
                "left_stick_deadzone steps down from 10% to 5%");
        Step(m, left, &ch); Step(m, none);
        Require(!ch.has_value() && m.Find("left_stick_deadzone")->Current == 0,
                "left_stick_deadzone clamps at 5%");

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

    if (gFailures == 0) std::printf("sm3dl_native_settings_menu_tests: all passed\n");
    return gFailures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
