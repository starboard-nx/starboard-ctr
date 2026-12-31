#include "ctr_game_font.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

void Require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "ctr_game_font_tests: FAIL: " << msg << '\n';
        std::exit(1);
    }
}

void PushLe16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
}

void PushLe32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFU));
}

// Builds a minimal valid 1-glyph ('A') font in either CFNT (NW4C) or FFNT (NW4F v4) layout.
std::vector<uint8_t> MakeSyntheticFont(bool ffnt) {
    std::vector<uint8_t> d;
    if (ffnt) d.insert(d.end(), {'F', 'F', 'N', 'T'});
    else d.insert(d.end(), {'C', 'F', 'N', 'T'});
    PushLe16(d, 0xFEFFU); // BOM
    PushLe16(d, 0x0014U); // header size = FINF offset
    PushLe32(d, ffnt ? 0x04000000U : 0x03000000U);
    PushLe32(d, 0U);      // file size (patched below)
    PushLe32(d, 4U);      // block count

    // FINF at 0x14 (size 0x20 -> TGLP starts at 0x34)
    const uint32_t tglpOff = 0x34U;
    // TGLP: 0x20 header + 32-byte 8x8 A4 sheet = 0x40 -> CWDH at 0x74
    const uint32_t sheetDataOff = tglpOff + 0x20U;
    const uint32_t sheetBytes = 32U; // 8x8 * 4bpp / 8 = 32 bytes
    const uint32_t cwdhOff = sheetDataOff + sheetBytes;
    const uint32_t cmapOff = cwdhOff + 0x14U;

    d.insert(d.end(), {'F', 'I', 'N', 'F'});
    PushLe32(d, 0x20U);
    if (ffnt) {
        d.push_back(2U);  // fontType
        d.push_back(7U);  // height
        d.push_back(7U);  // width
        d.push_back(6U);  // ascent
        PushLe16(d, 10U); // lineFeed
        PushLe16(d, 0U);  // alterCharIndex
        d.push_back(0U); d.push_back(5U); d.push_back(6U); d.push_back(1U);
        PushLe32(d, tglpOff + 8U);
        PushLe32(d, cwdhOff + 8U);
        PushLe32(d, cmapOff + 8U);
    } else {
        d.push_back(1U);  // fontType
        d.push_back(10U); // lineFeed
        PushLe16(d, 0U);  // alterCharIndex
        d.push_back(0U); d.push_back(5U); d.push_back(6U); d.push_back(1U);
        PushLe32(d, tglpOff + 8U);
        PushLe32(d, cwdhOff + 8U);
        PushLe32(d, cmapOff + 8U);
        d.push_back(7U);  // height
        d.push_back(7U);  // width
        d.push_back(6U);  // ascent
        d.push_back(0U);
    }
    Require(d.size() == tglpOff, "FINF size mismatch");

    // TGLP at 0x34
    d.insert(d.end(), {'T', 'G', 'L', 'P'});
    PushLe32(d, 0x20U + sheetBytes);
    d.push_back(7U); // cellWidth
    d.push_back(7U); // cellHeight
    if (ffnt) {
        d.push_back(1U);          // sheetCount
        d.push_back(7U);          // maxCharWidth
        PushLe32(d, sheetBytes);  // sheetBytes
        PushLe16(d, 5U);          // baseline
        PushLe16(d, 11U);         // format = A4
    } else {
        d.push_back(5U);          // baseline
        d.push_back(7U);          // maxCharWidth
        PushLe32(d, sheetBytes);  // sheetBytes
        PushLe16(d, 1U);          // sheetCount
        PushLe16(d, 11U);         // format = A4
    }
    PushLe16(d, 1U);              // columns
    PushLe16(d, 1U);              // rows
    PushLe16(d, 8U);              // sheetWidth
    PushLe16(d, 8U);              // sheetHeight
    PushLe32(d, sheetDataOff);    // sheetData
    Require(d.size() == sheetDataOff, "TGLP header size mismatch");
    // Sheet data: pixel (0,0) has A4 nibble 0xF (alpha 255), rest 0.
    d.push_back(0x0FU);
    for (uint32_t i = 1U; i < sheetBytes; ++i) d.push_back(0U);

    // CWDH at cwdhOff (0x14 bytes)
    Require(d.size() == cwdhOff, "CWDH offset mismatch");
    d.insert(d.end(), {'C', 'W', 'D', 'H'});
    PushLe32(d, 0x14U);
    PushLe16(d, 0U); // first index
    PushLe16(d, 0U); // last index
    PushLe32(d, 0U); // next block
    d.push_back(1U); // left
    d.push_back(5U); // glyph width
    d.push_back(7U); // advance
    d.push_back(0U); // pad

    // CMAP at cmapOff
    Require(d.size() == cmapOff, "CMAP offset mismatch");
    d.insert(d.end(), {'C', 'M', 'A', 'P'});
    PushLe32(d, 0x18U);
    PushLe16(d, 'A');
    PushLe16(d, 'A');
    PushLe16(d, 0U); // direct mapping
    PushLe16(d, 0U);
    PushLe32(d, 0U); // next block
    PushLe16(d, 0U); // base glyph index
    PushLe16(d, 0U); // pad

    const uint32_t totalSize = static_cast<uint32_t>(d.size());
    std::memcpy(d.data() + 0x0CU, &totalSize, 4U);
    return d;
}

std::vector<uint8_t> MakeHashOnlySarc(const std::vector<std::vector<uint8_t>>& entries) {
    std::vector<uint8_t> s;
    s.insert(s.end(), {'S', 'A', 'R', 'C'});
    PushLe16(s, 0x14U);
    PushLe16(s, 0xFEFFU);
    const uint32_t dataOff = static_cast<uint32_t>(0x14U + 0x0CU + entries.size() * 16U + 8U);
    uint32_t totalPayload = 0U;
    for (const auto& e : entries) totalPayload += static_cast<uint32_t>(e.size());
    PushLe32(s, dataOff + totalPayload);
    PushLe32(s, dataOff);
    PushLe32(s, 0x01000000U);
    s.insert(s.end(), {'S', 'F', 'A', 'T'});
    PushLe16(s, 0x0CU);
    PushLe16(s, static_cast<uint16_t>(entries.size()));
    PushLe32(s, 0x65U);
    uint32_t cursor = 0U;
    for (size_t i = 0; i < entries.size(); ++i) {
        PushLe32(s, static_cast<uint32_t>(0x1000U + i));
        PushLe32(s, 0U); // hash-only (no filename attribute bit)
        PushLe32(s, cursor);
        cursor += static_cast<uint32_t>(entries[i].size());
        PushLe32(s, cursor);
    }
    s.insert(s.end(), {'S', 'F', 'N', 'T'});
    PushLe16(s, 0x08U);
    PushLe16(s, 0U);
    for (const auto& e : entries) s.insert(s.end(), e.begin(), e.end());
    return s;
}

std::vector<uint8_t> MakeSyntheticNarc(
    const std::vector<std::pair<std::string, std::vector<uint8_t>>>& files) {
    // Build BTAF (12 + 8*N bytes)
    std::vector<uint8_t> btaf;
    btaf.insert(btaf.end(), {'B', 'T', 'A', 'F'});
    PushLe32(btaf, static_cast<uint32_t>(12U + files.size() * 8U));
    PushLe16(btaf, static_cast<uint16_t>(files.size()));
    PushLe16(btaf, 0U);
    uint32_t dataCursor = 0U;
    std::vector<uint8_t> gmifPayload;
    for (const auto& [name, bytes] : files) {
        (void)name;
        PushLe32(btaf, dataCursor);
        dataCursor += static_cast<uint32_t>(bytes.size());
        PushLe32(btaf, dataCursor);
        gmifPayload.insert(gmifPayload.end(), bytes.begin(), bytes.end());
        while ((dataCursor & 3U) != 0U) {
            gmifPayload.push_back(0U);
            ++dataCursor;
        }
    }

    // Build BTNF (8-byte header + 8-byte root dir entry + subtable)
    std::vector<uint8_t> btnfBody;
    PushLe32(btnfBody, 8U); // subtable offset from fnt start
    PushLe16(btnfBody, 0U); // first file id
    PushLe16(btnfBody, 1U); // total directory count
    for (const auto& [name, bytes] : files) {
        (void)bytes;
        btnfBody.push_back(static_cast<uint8_t>(name.size()));
        btnfBody.insert(btnfBody.end(), name.begin(), name.end());
    }
    btnfBody.push_back(0U); // end of root subtable
    while ((btnfBody.size() & 3U) != 0U) btnfBody.push_back(0U);

    std::vector<uint8_t> btnf;
    btnf.insert(btnf.end(), {'B', 'T', 'N', 'F'});
    PushLe32(btnf, static_cast<uint32_t>(8U + btnfBody.size()));
    btnf.insert(btnf.end(), btnfBody.begin(), btnfBody.end());

    // Build GMIF
    std::vector<uint8_t> gmif;
    gmif.insert(gmif.end(), {'G', 'M', 'I', 'F'});
    PushLe32(gmif, static_cast<uint32_t>(8U + gmifPayload.size()));
    gmif.insert(gmif.end(), gmifPayload.begin(), gmifPayload.end());

    // Assemble NARC header (0x10 bytes) + chunks
    std::vector<uint8_t> narc;
    narc.insert(narc.end(), {'N', 'A', 'R', 'C'});
    PushLe16(narc, 0xFEFFU);
    PushLe16(narc, 0x0100U);
    PushLe32(narc, static_cast<uint32_t>(0x10U + btaf.size() + btnf.size() + gmif.size()));
    PushLe16(narc, 0x0010U); // header size
    PushLe16(narc, 3U);      // chunk count
    narc.insert(narc.end(), btaf.begin(), btaf.end());
    narc.insert(narc.end(), btnf.begin(), btnf.end());
    narc.insert(narc.end(), gmif.begin(), gmif.end());
    return narc;
}

} // namespace

int main() {
    std::string err;
    for (const bool ffnt : {false, true}) {
        const auto raw = MakeSyntheticFont(ffnt);
        const auto parsed = Sm3dlNativeGame::ParseCtrFont(raw, &err);
        Require(parsed.has_value(), (std::string(ffnt ? "FFNT" : "CFNT") + " parse failed: " + err).c_str());
        Require(parsed->LineFeed == 10U && parsed->Ascent == 6U && parsed->Baseline == 5U &&
                    parsed->CellHeight == 7U,
                "font metrics mismatch");
        const auto* glyph = parsed->Find('A');
        Require(glyph != nullptr && glyph->Left == 1 && glyph->Width == 5U && glyph->Height == 7U &&
                    glyph->Advance == 7U,
                "glyph 'A' metrics mismatch");
        Require(glyph->La.size() == 5U * 7U * 2U && glyph->La[0] == 255U && glyph->La[1] == 255U &&
                    glyph->La[3] == 0U,
                "glyph 'A' A4 pixel decode mismatch");
    }

    // Hash-only SARC "@largest-font" lookup picks the larger FFNT entry and ignores non-font blobs.
    const std::vector<uint8_t> junk(512U, 0x42U);
    const auto smallFont = MakeSyntheticFont(true);
    auto largeFont = MakeSyntheticFont(true);
    largeFont.resize(largeFont.size() + 64U, 0U);
    const auto sarc = MakeHashOnlySarc({junk, smallFont, largeFont});
    const auto picked = Sm3dlNativeGame::FindCtrSarcFile(sarc, "@largest-font");
    Require(picked.has_value() && picked->size() == largeFont.size(),
            "@largest-font must pick largest CFNT/FFNT entry from hash-only SARC");
    const auto parsedPicked = Sm3dlNativeGame::ParseCtrFont(*picked, &err);
    Require(parsedPicked.has_value() && parsedPicked->Find('A') != nullptr,
            "picked @largest-font must parse cleanly");

    // NARC named lookup (regional MessageFontAsiaCommon.bcfnt) + "@largest-font" fallback.
    const auto cfntSmall = MakeSyntheticFont(false);
    auto cfntAsia = MakeSyntheticFont(false);
    cfntAsia.resize(cfntAsia.size() + 128U, 0U);
    const auto narc = MakeSyntheticNarc({
        {"NotAFont.bin", junk},
        {"LCFont.bcfnt", cfntSmall},
        {"MessageFontAsiaCommon.bcfnt", cfntAsia},
    });
    const auto namedAsia = Sm3dlNativeGame::FindCtrSarcFile(narc, "MessageFontAsiaCommon.bcfnt");
    Require(namedAsia.has_value() && namedAsia->size() == cfntAsia.size(),
            "NARC named lookup must find MessageFontAsiaCommon.bcfnt");
    Require(!Sm3dlNativeGame::FindCtrSarcFile(narc, "MessageFont18.bcfnt").has_value(),
            "NARC lookup for absent MessageFont18.bcfnt must return nullopt");
    const auto largestNarc = Sm3dlNativeGame::FindCtrSarcFile(narc, "@largest-font");
    Require(largestNarc.has_value() && largestNarc->size() == cfntAsia.size(),
            "NARC @largest-font must ignore larger non-font blobs and pick largest CFNT/FFNT");
    const auto parsedAsia = Sm3dlNativeGame::ParseCtrFont(*largestNarc, &err);
    Require(parsedAsia.has_value() && parsedAsia->Find('A') != nullptr,
            "NARC @largest-font result must parse cleanly");

    // SynthesizeCtrPercentGlyph: matches reference digit ink bounds and outline style.
    {
        Sm3dlNativeGame::CtrFont tiny{};
        tiny.CellHeight = 6U;
        Require(!Sm3dlNativeGame::SynthesizeCtrPercentGlyph(tiny).has_value(),
                "SynthesizeCtrPercentGlyph rejects cell heights below 8px");

        Sm3dlNativeGame::CtrFont msgFont{};
        msgFont.CellHeight = 20U;
        msgFont.Baseline = 18U;
        msgFont.Ascent = 16U;
        Sm3dlNativeGame::CtrFontGlyph zero{};
        zero.Code = '0';
        zero.Left = 1;
        zero.Width = 11U;
        zero.Height = 20U;
        zero.Advance = 13U;
        zero.La.resize(size_t{zero.Width} * zero.Height * 2U, 0U);
        for (uint32_t y = 3U; y <= 17U; ++y) {
            for (uint32_t x = 1U; x <= 9U; ++x) {
                const size_t idx = (size_t{y} * zero.Width + x) * 2U;
                zero.La[idx] = 255U;
                zero.La[idx + 1U] = 255U;
            }
        }
        msgFont.Glyphs.push_back(zero);

        const auto pct = Sm3dlNativeGame::SynthesizeCtrPercentGlyph(msgFont);
        Require(pct.has_value() && pct->Code == '%' && pct->Height == 20U &&
                    pct->Width >= 10U && pct->Advance == pct->Width + 2U &&
                    pct->La.size() == size_t{pct->Width} * pct->Height * 2U,
                "SynthesizeCtrPercentGlyph builds valid LA8 metrics for message font");
        uint32_t minY = pct->Height;
        uint32_t maxY = 0U;
        bool allWhiteLum = true;
        for (uint32_t y = 0U; y < pct->Height; ++y) {
            for (uint32_t x = 0U; x < pct->Width; ++x) {
                const size_t idx = (size_t{y} * pct->Width + x) * 2U;
                if (pct->La[idx + 1U] >= 64U) {
                    minY = std::min(minY, y);
                    maxY = std::max(maxY, y);
                    if (pct->La[idx] != 255U) allWhiteLum = false;
                }
            }
        }
        Require(minY >= 2U && minY <= 4U && maxY >= 16U && maxY <= 18U && allWhiteLum,
                "SynthesizeCtrPercentGlyph aligns vertical ink bounds and luminance with digit '0'");

        // Outlined title-font style preserves both dark outline and white interior fill.
        Sm3dlNativeGame::CtrFont titleFont = msgFont;
        for (uint32_t x = 1U; x <= 9U; ++x) {
            const size_t topIdx = (size_t{3U} * zero.Width + x) * 2U;
            const size_t botIdx = (size_t{17U} * zero.Width + x) * 2U;
            titleFont.Glyphs[0].La[topIdx] = 0U;
            titleFont.Glyphs[0].La[topIdx + 1U] = 255U;
            titleFont.Glyphs[0].La[botIdx] = 0U;
            titleFont.Glyphs[0].La[botIdx + 1U] = 255U;
        }
        const auto outlinedPct = Sm3dlNativeGame::SynthesizeCtrPercentGlyph(titleFont);
        Require(outlinedPct.has_value(), "SynthesizeCtrPercentGlyph succeeds on outlined font");
        bool sawDarkOutline = false;
        bool sawBrightFill = false;
        for (size_t i = 0U; i + 1U < outlinedPct->La.size(); i += 2U) {
            if (outlinedPct->La[i + 1U] >= 128U && outlinedPct->La[i] < 96U) sawDarkOutline = true;
            if (outlinedPct->La[i + 1U] >= 200U && outlinedPct->La[i] >= 220U) sawBrightFill = true;
        }
        Require(sawDarkOutline && sawBrightFill,
                "SynthesizeCtrPercentGlyph preserves dark outline halo and bright interior for outlined fonts");
    }

    std::puts("ctr_game_font_tests: ok");
    return 0;
}
