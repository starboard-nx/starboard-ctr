#pragma once

// Fonts of a 3DS game, read from its own RomFS at run time: a BCFNT file
// (NW4C font: glyph sheets, widths, character map) inside a Yaz0-compressed
// archive (SARC, or NARC as in Super Mario 3D Land). Used to draw the port's own screens (the settings menu) with
// the game's letters. Nothing of the game is stored in the repository: the
// bytes come from the dump on the SD card (or the laptop) when the program
// runs.

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace Sm3dlNativeGame {

struct CtrFontGlyph {
    uint32_t Code = 0;
    int Left = 0;           // pen offset of the image's first column
    uint32_t Width = 0;     // image width (the glyph's width in the cell)
    uint32_t Height = 0;    // image height (the cell's height)
    uint32_t Advance = 0;   // pen advance
    std::vector<uint8_t> La; // Width * Height pairs: luminance, alpha
};

struct CtrFont {
    uint32_t LineFeed = 0;
    uint32_t CellHeight = 0;
    uint32_t Baseline = 0;  // from the cell's top
    uint32_t Ascent = 0;
    std::vector<CtrFontGlyph> Glyphs;

    [[nodiscard]] const CtrFontGlyph* Find(uint32_t code) const noexcept {
        for (const auto& glyph : Glyphs) {
            if (glyph.Code == code) return &glyph;
        }
        return nullptr;
    }
};

// The bytes of the file at `path` ("Dir/Sub/name.ext") of a RomFS image
// (an IVFC image or a bare level 3) that starts at `offset` in `image`.
[[nodiscard]] std::optional<std::vector<uint8_t>> ReadCtrRomFsFile(
    const std::filesystem::path& image, uint64_t offset, uint64_t size,
    std::string_view path, std::string* error = nullptr);

// Yaz0 data decompressed; other data returned as it is.
[[nodiscard]] std::optional<std::vector<uint8_t>> DecompressCtrYaz0(std::span<const uint8_t> data);

// A file of a SARC or NARC archive, by name (a NARC names files by path).
[[nodiscard]] std::optional<std::vector<uint8_t>> FindCtrSarcFile(
    std::span<const uint8_t> sarc, std::string_view name);

// A BCFNT file decoded (glyph sheets in the A4, A8, L4, L8, LA4 or LA8
// formats; others are refused).
[[nodiscard]] std::optional<CtrFont> ParseCtrFont(std::span<const uint8_t> bcfnt,
                                                  std::string* error = nullptr);

// Everything above for one font of a layout font archive, e.g.
// "LocalizedData/EuEnglish/LayoutData/Font.szs" and "MarioFont32.bcfnt".
[[nodiscard]] std::optional<CtrFont> LoadCtrGameFont(
    const std::filesystem::path& image, uint64_t offset, uint64_t size,
    std::string_view archivePath, std::string_view fontName, std::string* error = nullptr);

// Synthesizes an anti-aliased LA8 '%' glyph matched to the vertical ink bounds,
// advance, and outline style of reference digits in `font`. Used when a
// stripped BCFNT lacks '%' so values such as "0%" / "100%" never fall back to
// a tiny misaligned default bitmap glyph.
[[nodiscard]] std::optional<CtrFontGlyph> SynthesizeCtrPercentGlyph(const CtrFont& font) noexcept;

} // namespace Sm3dlNativeGame
