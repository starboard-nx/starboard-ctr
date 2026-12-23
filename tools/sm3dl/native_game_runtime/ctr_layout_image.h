#pragma once

// Decoder for the layout images (FLIM container) a handheld title keeps in
// its layout archives: icons, frames and other interface art. Decoded at run
// time from the user's own game data; nothing is shipped with the runtime.

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace Sm3dlNativeGame {

struct CtrLayoutImageHeader {
    uint32_t Width = 0U;
    uint32_t Height = 0U;
    uint32_t StoredWidth = 0U;
    uint32_t StoredHeight = 0U;
    size_t StoredBytes = 0U;
    uint8_t PicaFormat = 0U;
    uint8_t Orientation = 0U;
};

struct CtrLayoutImage {
    uint32_t Width = 0U;
    uint32_t Height = 0U;
    std::vector<uint8_t> Rgba8; // Width * Height * 4, rows top to bottom
};

// Parses the FLIM footer without decoding pixels.
[[nodiscard]] std::optional<CtrLayoutImageHeader> ParseCtrLayoutImageHeader(std::span<const uint8_t> flim) noexcept;

// Decodes the raw stored (power-of-two, pre-orientation) pixel grid to RGBA8.
[[nodiscard]] std::optional<CtrLayoutImage> DecodeCtrLayoutImageStored(std::span<const uint8_t> flim);

// Crops and un-rotates a stored RGBA8 surface (native or higher-resolution
// replacement / upscaled grid) according to `header`. When `maxExtent > 0`,
// halves the result repeatedly until both dimensions fit within `maxExtent`.
[[nodiscard]] std::optional<CtrLayoutImage> ExtractCtrLayoutImageFromStoredRgba8(
    const CtrLayoutImageHeader& header, std::span<const uint8_t> storedRgba8,
    uint32_t storedWidth, uint32_t storedHeight, uint32_t maxExtent = 0U);

// Null when the data is not a layout image, is truncated, or uses a pixel
// format this decoder does not know. Images larger than 1024 x 1024 are
// refused.
[[nodiscard]] std::optional<CtrLayoutImage> DecodeCtrLayoutImage(std::span<const uint8_t> flim);

// Metadata locating a single glyph cell inside a 3DS BCFNT/BFFNT TGLP sheet so
// callers can query an HD texture pack replacement for the sheet before cropping.
struct CtrFontGlyphSheetInfo {
    uint32_t PicaFormat = 0U;
    uint8_t FlimFormat = 0U;
    uint32_t SheetWidth = 0U;
    uint32_t SheetHeight = 0U;
    size_t SheetDataOffset = 0U;
    size_t SheetByteSize = 0U;
    uint32_t CellX = 0U;
    uint32_t CellY = 0U;
    uint32_t CellWidth = 0U;
    uint32_t CellHeight = 0U;
};

[[nodiscard]] std::optional<CtrFontGlyphSheetInfo> ParseCtrFontGlyphSheet(
    std::span<const uint8_t> bcfnt, uint32_t charCode) noexcept;

[[nodiscard]] std::optional<CtrLayoutImage> ExtractCtrFontGlyphFromSheetRgba8(
    const CtrFontGlyphSheetInfo& info, std::span<const uint8_t> sheetRgba8,
    uint32_t rgbaWidth, uint32_t rgbaHeight);

// Decodes a single glyph cell (colour or greyscale, e.g. RGBA4 PictureFont
// icons or LA8/A4 glyphs) from a 3DS BCFNT (CFNT) or BFFNT (FFNT) file.
[[nodiscard]] std::optional<CtrLayoutImage> DecodeCtrFontGlyphRgba8(std::span<const uint8_t> bcfnt,
                                                                    uint32_t charCode);

} // namespace Sm3dlNativeGame
