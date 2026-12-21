#include "ctr_hud_tune.h"
#include "ctr_msbt.h"
#include "ctr_ui_draw_dumper.h"
#include "starboard_title_overlay.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

void Require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

bool Near(float a, float b) {
    return std::fabs(a - b) < 1.0e-4F;
}

} // namespace

int main() {
    using namespace Sm3dlNativeGame;

    // 1. UiDrawDumpSchedule parsing (list, range, every:N, next).
    {
        UiDrawDumpSchedule sched;
        Require(!sched.Parse(""), "empty spec disabled");
        Require(!sched.Parse("0"), "0 spec disabled");
        Require(sched.Parse("120,240-242"), "list + range");
        Require(!sched.ShouldDumpFrame(119U) && sched.ShouldDumpFrame(120U), "exact 120");
        Require(sched.ShouldDumpFrame(240U) && sched.ShouldDumpFrame(241U) && sched.ShouldDumpFrame(242U), "range");
        Require(!sched.ShouldDumpFrame(243U), "after range");

        Require(sched.Parse("every:60"), "every:60");
        Require(!sched.ShouldDumpFrame(0U) && sched.ShouldDumpFrame(60U) && sched.ShouldDumpFrame(120U), "every 60");
        Require(!sched.ShouldDumpFrame(61U), "not 61");

        Require(sched.Parse("next"), "next");
        Require(sched.ShouldDumpFrame(7U), "next matches first frame");
        sched.ConsumeFrame(7U);
        Require(!sched.Enabled() && !sched.ShouldDumpFrame(8U), "next disables after 1 frame");
    }

    // 2. JSONL formatting & file emission.
    {
        UiDrawDumpRecord rec{};
        rec.Frame = 120U;
        rec.Pass = "upper";
        rec.DrawIdx = 5U;
        rec.Action = "relocate";
        rec.RuleIdx = 2;
        rec.Src = {38.0F, 202.0F, 195.0F, 218.0F};
        rec.HasDst = true;
        rec.Dst = {37.0F, 22.0F, 153.0F, 34.0F};
        rec.WideSide = -1.0F;
        rec.Tex0Width = 64U;
        rec.Tex0Height = 32U;
        rec.Tex0Addr = 0x18123400U;
        rec.VertexCount = 6U;
        rec.AlphaBlend = true;
        rec.ProbesMask = 3U;
        const std::string line = FormatUiDrawDumpJsonLine(rec);
        Require(line.find("\"frame\":120") != std::string::npos, "frame field");
        Require(line.find("\"action\":\"relocate\"") != std::string::npos, "action field");
        Require(line.find("\"dst\":[37.00,22.00,153.00,34.00]") != std::string::npos, "dst field");
        Require(line.find("\"tex0_addr\":\"0x18123400\"") != std::string::npos, "tex0_addr");
    }

    // 3. ApplyHudTuneIniText overrides + HudTuneWatcher reload.
    {
        CtrTitleProfile p = GenericTitleProfile();
        CtrTitleProfile::UpperHudRegion ur{};
        ur.SrcLeft = 2.0F; ur.SrcTop = 144.0F; ur.SrcRight = 39.0F; ur.SrcBottom = 242.0F;
        ur.TargetX = 16.0F; ur.TargetY = 9.0F; ur.Scale = 0.65F;
        p.AddUpperHudRegion(ur);
        CtrTitleProfile::LowerHudRegion lr{};
        lr.SrcLeft = 250.0F; lr.SrcTop = 0.0F; lr.SrcRight = 326.0F; lr.SrcBottom = 35.5F;
        lr.TargetX = 384.0F; lr.TargetY = 40.5F; lr.Scale = 0.65F;
        p.AddLowerHudRegion(lr);
        p.DialogTransform.Enabled = true;
        p.DialogTransform.Scale = 0.66F;

        const char* ini = R"(
# Live tweak
[upper_hud.0]
target_x = 22.5
scale = 0.72

[lower_hud.0]
target_y = 44.0

[dialog]
scale = 0.75
enabled = false
)";
        const size_t applied = ApplyHudTuneIniText(ini, p);
        Require(applied == 5U, "5 fields applied");
        Require(Near(p.UpperHudRegions[0].TargetX, 22.5F), "upper target_x");
        Require(Near(p.UpperHudRegions[0].Scale, 0.72F), "upper scale");
        Require(Near(p.LowerHudRegions[0].TargetY, 44.0F), "lower target_y");
        Require(Near(p.DialogTransform.Scale, 0.75F), "dialog scale");
        Require(!p.DialogTransform.Enabled, "dialog enabled=false");

        const auto tmp = std::filesystem::temp_directory_path() / "starboard_test_hud_tune.ini";
        {
            std::ofstream out(tmp);
            out << "[upper_hud.0]\ntarget_y = 14.25\n";
        }
        CtrTitleProfile base = GenericTitleProfile();
        base.AddUpperHudRegion(ur);
        HudTuneWatcher watcher;
        Require(watcher.Init(tmp.string(), base), "watcher init");
        CtrTitleProfile live = base;
        size_t reloadedN = 0U;
        Require(watcher.PollReload(1U, live, &reloadedN), "initial reload");
        Require(reloadedN == 1U && Near(live.UpperHudRegions[0].TargetY, 14.25F), "reloaded target_y");
        Require(!watcher.PollReload(2U, live, &reloadedN), "unchanged frame skipped");
        std::filesystem::remove(tmp);
    }

    // 4. Universal MSBT + SARC parser (ctr_msbt.h) & RGBA8 alpha trimmer.
    {
        auto pushLe16 = [](std::vector<uint8_t>& v, uint16_t x) {
            v.push_back(static_cast<uint8_t>(x & 0xFFU));
            v.push_back(static_cast<uint8_t>(x >> 8U));
        };
        auto pushLe32 = [](std::vector<uint8_t>& v, uint32_t x) {
            v.push_back(static_cast<uint8_t>(x & 0xFFU));
            v.push_back(static_cast<uint8_t>((x >> 8U) & 0xFFU));
            v.push_back(static_cast<uint8_t>((x >> 16U) & 0xFFU));
            v.push_back(static_cast<uint8_t>((x >> 24U) & 0xFFU));
        };
        // Minimal valid MsgStdBn with LBL1 ("hello" -> 0) and TXT2 ("Hi [A]").
        std::vector<uint8_t> lbl1;
        pushLe32(lbl1, 1U); // 1 bucket
        pushLe32(lbl1, 1U); // 1 entry
        pushLe32(lbl1, 12U); // offset
        lbl1.push_back(5U);
        for (char c : std::string_view("hello")) lbl1.push_back(static_cast<uint8_t>(c));
        pushLe32(lbl1, 0U);

        std::vector<uint8_t> txt2;
        pushLe32(txt2, 1U); // 1 entry
        pushLe32(txt2, 8U); // start offset
        for (uint16_t u : std::array<uint16_t, 5>{'H', 'i', ' ', 0xE000U, 0U}) pushLe16(txt2, u);

        std::vector<uint8_t> msbt{'M', 's', 'g', 'S', 't', 'd', 'B', 'n'};
        pushLe16(msbt, 0xFEFFU);
        pushLe16(msbt, 0U);
        msbt.push_back(1U);
        msbt.push_back(3U);
        pushLe16(msbt, 2U); // 2 sections
        msbt.resize(0x20U, 0U);
        auto appendSec = [&](const char tag[4], const std::vector<uint8_t>& body) {
            for (int i = 0; i < 4; ++i) msbt.push_back(static_cast<uint8_t>(tag[i]));
            pushLe32(msbt, static_cast<uint32_t>(body.size()));
            msbt.resize(msbt.size() + 8U, 0U);
            msbt.insert(msbt.end(), body.begin(), body.end());
            while ((msbt.size() & 15U) != 0U) msbt.push_back(0xABU);
        };
        appendSec("LBL1", lbl1);
        appendSec("TXT2", txt2);

        StarboardCtr::MsbtTable tbl;
        Require(StarboardCtr::ParseMsbt(msbt, tbl), "ParseMsbt succeeds");
        Require(tbl.HasLabel("hello"), "HasLabel hello");
        const auto* entry = tbl.Find("hello");
        Require(entry != nullptr, "Find hello");
        Require(StarboardCtr::DecodePlainMsbtUnits(entry->Units) == "Hi [A]", "DecodePlainMsbtUnits PUA [A]");

        // Wrap that MSBT inside a minimal hash-only SARC and iterate via ForEachSarcEntry.
        std::vector<uint8_t> sarc{'S', 'A', 'R', 'C'};
        pushLe16(sarc, 0x14U); // header size
        pushLe16(sarc, 0xFEFFU); // LE BOM
        pushLe32(sarc, 0U); // file size (unused)
        const uint32_t dataOff = 0x14U + 12U + 16U;
        pushLe32(sarc, dataOff);
        pushLe32(sarc, 0x0100U);
        for (char c : std::string_view("SFAT")) sarc.push_back(static_cast<uint8_t>(c));
        pushLe16(sarc, 12U);
        pushLe16(sarc, 1U); // 1 node
        pushLe32(sarc, 0x65U);
        pushLe32(sarc, 0xDEADBEEFU); // hash
        pushLe32(sarc, 0U); // attrs
        pushLe32(sarc, 0U); // start
        pushLe32(sarc, static_cast<uint32_t>(msbt.size())); // end
        sarc.insert(sarc.end(), msbt.begin(), msbt.end());

        uint32_t seenHash = 0U;
        size_t seenSize = 0U;
        Require(StarboardCtr::ForEachSarcEntry(sarc, [&](uint32_t h, std::span<const uint8_t> p) {
                    seenHash = h;
                    seenSize = p.size();
                }),
                "ForEachSarcEntry succeeds");
        Require(seenHash == 0xDEADBEEFU && seenSize == msbt.size(), "SARC entry matches");

        // Alpha bounds trim: 6x6 image with opaque 2x2 square at (2,3)-(3,4) -> 4x4 with 1px border.
        uint32_t w = 6U, h = 6U;
        std::vector<uint8_t> rgba(w * h * 4U, 0U);
        for (uint32_t y = 3U; y <= 4U; ++y) {
            for (uint32_t x = 2U; x <= 3U; ++x) {
                uint8_t* p = rgba.data() + (y * w + x) * 4U;
                p[0] = 200U; p[1] = 100U; p[2] = 50U; p[3] = 255U;
            }
        }
        StarboardCtr::TrimRgba8AlphaBounds(rgba, w, h);
        Require(w == 4U && h == 4U, "trimmed 4x4");
        Require(rgba[(1U * 4U + 1U) * 4U + 3U] == 255U && rgba[3U] == 0U, "1px pad preserved");
    }

    std::puts("ctr dev diagnostics: PASS");
    return 0;
}
