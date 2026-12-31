#include "ctr_game_font.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace Sm3dlNativeGame {
namespace {

void SetError(std::string* error, std::string text) {
    if (error != nullptr) *error = std::move(text);
}

uint16_t Le16(std::span<const uint8_t> b, size_t at) {
    return static_cast<uint16_t>(b[at] | (b[at + 1] << 8));
}
uint32_t Le32(std::span<const uint8_t> b, size_t at) {
    return static_cast<uint32_t>(b[at]) | (static_cast<uint32_t>(b[at + 1]) << 8) |
           (static_cast<uint32_t>(b[at + 2]) << 16) | (static_cast<uint32_t>(b[at + 3]) << 24);
}
uint16_t Be16(std::span<const uint8_t> b, size_t at) {
    return static_cast<uint16_t>((b[at] << 8) | b[at + 1]);
}
uint32_t Be32(std::span<const uint8_t> b, size_t at) {
    return (static_cast<uint32_t>(b[at]) << 24) | (static_cast<uint32_t>(b[at + 1]) << 16) |
           (static_cast<uint32_t>(b[at + 2]) << 8) | static_cast<uint32_t>(b[at + 3]);
}
bool Has(std::span<const uint8_t> b, size_t at, size_t count) {
    return at <= b.size() && count <= b.size() - at;
}

// RomFS names are UTF-16; the paths used here are ASCII.
std::string AsciiName(std::span<const uint8_t> b, size_t at, size_t bytes) {
    std::string name;
    for (size_t i = 0; i + 1 < bytes; i += 2) {
        const uint16_t c = Le16(b, at + i);
        name.push_back(c < 128 ? static_cast<char>(c) : '?');
    }
    return name;
}

} // namespace

std::optional<std::vector<uint8_t>> ReadCtrRomFsFile(const std::filesystem::path& image, uint64_t offset,
                                                     uint64_t size, std::string_view path, std::string* error) {
    std::ifstream stream(image, std::ios::binary);
    if (!stream) {
        SetError(error, "cannot open the RomFS image");
        return std::nullopt;
    }
    stream.seekg(0, std::ios::end);
    const uint64_t fileSize = static_cast<uint64_t>(stream.tellg());
    if (offset > fileSize) {
        SetError(error, "RomFS offset outside the file");
        return std::nullopt;
    }
    if (size == 0U || size > fileSize - offset) size = fileSize - offset;
    const auto read = [&](uint64_t at, uint64_t count) -> std::optional<std::vector<uint8_t>> {
        if (at > size || count > size - at || count > 64U * 1024U * 1024U) return std::nullopt;
        std::vector<uint8_t> bytes(static_cast<size_t>(count));
        stream.seekg(static_cast<std::streamoff>(offset + at));
        if (!stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
            return std::nullopt;
        }
        return bytes;
    };
    uint64_t level3 = 0;
    if (const auto head = read(0, 0x60); head.has_value() && std::memcmp(head->data(), "IVFC", 4) == 0) {
        const uint32_t masterHashSize = Le32(*head, 0x08);
        const uint32_t blockBits = Le32(*head, 0x4C);
        if (blockBits > 30U) {
            SetError(error, "bad IVFC block size");
            return std::nullopt;
        }
        const uint64_t block = 1ULL << blockBits;
        level3 = (0x60ULL + masterHashSize + block - 1U) & ~(block - 1U);
    }
    const auto header = read(level3, 40);
    if (!header.has_value() || Le32(*header, 0) != 40U) {
        SetError(error, "bad RomFS level-3 header");
        return std::nullopt;
    }
    const auto dirs = read(level3 + Le32(*header, 12), Le32(*header, 16));
    const auto files = read(level3 + Le32(*header, 28), Le32(*header, 32));
    const uint64_t data = level3 + Le32(*header, 36);
    if (!dirs.has_value() || !files.has_value()) {
        SetError(error, "RomFS tables outside the image");
        return std::nullopt;
    }
    // Walk the directories along the path: entry layout of the level-3
    // tables (parent, sibling, first child, first file, hash next, name).
    std::span<const uint8_t> dirTable(*dirs);
    std::span<const uint8_t> fileTable(*files);
    uint32_t dir = 0U;
    std::string_view rest = path;
    while (true) {
        const size_t slash = rest.find('/');
        const std::string_view part = rest.substr(0, slash);
        if (slash == std::string_view::npos) {
            if (!Has(dirTable, dir, 24)) break;
            uint32_t file = Le32(dirTable, dir + 12);
            while (file != 0xFFFFFFFFU && Has(fileTable, file, 32)) {
                const uint32_t nameBytes = Le32(fileTable, file + 28);
                if (!Has(fileTable, file + 32, nameBytes)) break;
                if (AsciiName(fileTable, file + 32, nameBytes) == part) {
                    const uint64_t at = Le32(fileTable, file + 8) | (uint64_t{Le32(fileTable, file + 12)} << 32);
                    const uint64_t count = Le32(fileTable, file + 16) | (uint64_t{Le32(fileTable, file + 20)} << 32);
                    auto bytes = read(data + at, count);
                    if (!bytes.has_value()) SetError(error, "RomFS file outside the image");
                    return bytes;
                }
                file = Le32(fileTable, file + 4);
            }
            SetError(error, "file not in the RomFS");
            return std::nullopt;
        }
        if (!Has(dirTable, dir, 24)) break;
        uint32_t child = Le32(dirTable, dir + 8);
        bool found = false;
        while (child != 0xFFFFFFFFU && Has(dirTable, child, 24)) {
            const uint32_t nameBytes = Le32(dirTable, child + 20);
            if (!Has(dirTable, child + 24, nameBytes)) break;
            if (AsciiName(dirTable, child + 24, nameBytes) == part) {
                found = true;
                break;
            }
            child = Le32(dirTable, child + 4);
        }
        if (!found) {
            SetError(error, "directory not in the RomFS");
            return std::nullopt;
        }
        dir = child;
        rest = rest.substr(slash + 1);
    }
    SetError(error, "RomFS directory table damaged");
    return std::nullopt;
}

std::optional<std::vector<uint8_t>> DecompressCtrYaz0(std::span<const uint8_t> data) {
    if (data.size() < 16 || std::memcmp(data.data(), "Yaz0", 4) != 0) {
        return std::vector<uint8_t>(data.begin(), data.end());
    }
    const uint32_t size = Be32(data, 4);
    if (size > 64U * 1024U * 1024U) return std::nullopt;
    std::vector<uint8_t> out;
    out.reserve(size);
    size_t in = 16;
    while (out.size() < size) {
        if (in >= data.size()) return std::nullopt;
        const uint8_t code = data[in++];
        for (int bit = 0; bit < 8 && out.size() < size; ++bit) {
            if ((code & (0x80U >> bit)) != 0U) {
                if (in >= data.size()) return std::nullopt;
                out.push_back(data[in++]);
                continue;
            }
            if (in + 1 >= data.size()) return std::nullopt;
            const uint8_t b1 = data[in];
            const uint8_t b2 = data[in + 1];
            in += 2;
            const size_t distance = ((static_cast<size_t>(b1 & 0x0FU) << 8) | b2) + 1U;
            size_t count = b1 >> 4;
            if (count == 0U) {
                if (in >= data.size()) return std::nullopt;
                count = static_cast<size_t>(data[in++]) + 0x12U;
            } else {
                count += 2U;
            }
            if (distance > out.size()) return std::nullopt;
            for (size_t i = 0; i < count && out.size() < size; ++i) {
                out.push_back(out[out.size() - distance]);
            }
        }
    }
    return out;
}

namespace {
// Nitro archive (NARC): BTAF (file extents), BTNF (names with directories),
// GMIF (data). Only the files of the root directory and its subdirectories
// are named; `name` is the path inside the archive.
std::optional<std::vector<uint8_t>> FindNarcFile(std::span<const uint8_t> d, std::string_view name) {
    if (!Has(d, 0, 0x10)) return std::nullopt;
    size_t p = Le16(d, 0x0C);
    if (!Has(d, p, 12) || std::memcmp(d.data() + p, "BTAF", 4) != 0) return std::nullopt;
    const size_t fatSize = Le32(d, p + 4);
    const size_t count = Le16(d, p + 8);
    const size_t fat = p + 12;
    p += fatSize;
    if (!Has(d, p, 8) || std::memcmp(d.data() + p, "BTNF", 4) != 0) return std::nullopt;
    const size_t fntSize = Le32(d, p + 4);
    const size_t fnt = p + 8;
    const size_t gmif = p + fntSize + 8;
    if (name == "@largest-font") {
        size_t bestStart = 0U;
        size_t bestStop = 0U;
        for (size_t fileId = 0U; fileId < count; ++fileId) {
            if (!Has(d, fat + 8U * fileId, 8U)) break;
            const size_t start = gmif + Le32(d, fat + 8U * fileId);
            const size_t stop = gmif + Le32(d, fat + 8U * fileId + 4U);
            if (stop < start || !Has(d, start, stop - start) || (stop - start) < 0x14U) continue;
            if (std::memcmp(d.data() + start, "CFNT", 4U) != 0 &&
                std::memcmp(d.data() + start, "FFNT", 4U) != 0) {
                continue;
            }
            if (stop - start > bestStop - bestStart) {
                bestStart = start;
                bestStop = stop;
            }
        }
        if (bestStop > bestStart) {
            return std::vector<uint8_t>(d.begin() + static_cast<std::ptrdiff_t>(bestStart),
                                        d.begin() + static_cast<std::ptrdiff_t>(bestStop));
        }
        return std::nullopt;
    }
    std::optional<std::vector<uint8_t>> result;
    // Directory ids are 0xF000 + index; entries are 8 bytes (subtable
    // offset, first file id, parent).
    const auto walk = [&](auto&& self, uint32_t dirId, const std::string& prefix, int depth) -> void {
        if (depth > 16 || result.has_value()) return;
        const size_t entry = fnt + 8U * (dirId & 0xFFFU);
        if (!Has(d, entry, 8)) return;
        size_t q = fnt + Le32(d, entry);
        uint32_t fileId = Le16(d, entry + 4);
        while (Has(d, q, 1)) {
            const uint8_t n = d[q++];
            if (n == 0U) break;
            const size_t length = n & 0x7FU;
            if (!Has(d, q, length)) return;
            const std::string entryName = prefix + std::string(reinterpret_cast<const char*>(d.data() + q), length);
            q += length;
            if ((n & 0x80U) != 0U) {
                if (!Has(d, q, 2)) return;
                const uint32_t child = Le16(d, q);
                q += 2;
                self(self, child, entryName + "/", depth + 1);
            } else {
                if (entryName == name && fileId < count && Has(d, fat + 8U * fileId, 8)) {
                    const size_t start = gmif + Le32(d, fat + 8U * fileId);
                    const size_t stop = gmif + Le32(d, fat + 8U * fileId + 4U);
                    if (stop >= start && Has(d, start, stop - start)) {
                        result.emplace(d.begin() + static_cast<std::ptrdiff_t>(start),
                                       d.begin() + static_cast<std::ptrdiff_t>(stop));
                    }
                    return;
                }
                ++fileId;
            }
        }
    };
    walk(walk, 0xF000U, std::string{}, 0);
    return result;
}
} // namespace

std::optional<std::vector<uint8_t>> FindCtrSarcFile(std::span<const uint8_t> d, std::string_view name) {
    if (Has(d, 0, 4) && std::memcmp(d.data(), "NARC", 4) == 0) return FindNarcFile(d, name);
    if (!Has(d, 0, 0x14) || std::memcmp(d.data(), "SARC", 4) != 0) return std::nullopt;
    const bool little = d[6] == 0xFF && d[7] == 0xFE;
    const auto u16 = [&](size_t at) { return little ? Le16(d, at) : Be16(d, at); };
    const auto u32 = [&](size_t at) { return little ? Le32(d, at) : Be32(d, at); };
    const size_t headerLength = u16(4);
    const size_t dataOffset = u32(12);
    const size_t sfat = headerLength;
    if (!Has(d, sfat, 12) || std::memcmp(d.data() + sfat, "SFAT", 4) != 0) return std::nullopt;
    const size_t count = u16(sfat + 6);
    const size_t nodes = sfat + 12;
    const size_t names = nodes + count * 16U + 8U;
    const bool wantLargestFont = (name == "@largest-font");
    size_t bestStart = 0U;
    size_t bestStop = 0U;
    for (size_t k = 0; k < count; ++k) {
        const size_t node = nodes + k * 16U;
        if (!Has(d, node, 16)) return std::nullopt;
        const size_t start = dataOffset + u32(node + 8);
        const size_t stop = dataOffset + u32(node + 12);
        if (wantLargestFont) {
            if (stop < start || !Has(d, start, stop - start) || (stop - start) < 0x14U) continue;
            if (std::memcmp(d.data() + start, "CFNT", 4) != 0 &&
                std::memcmp(d.data() + start, "FFNT", 4) != 0) {
                continue;
            }
            if (stop - start > bestStop - bestStart) {
                bestStart = start;
                bestStop = stop;
            }
            continue;
        }
        const uint32_t attributes = u32(node + 4);
        if ((attributes & 0x01000000U) == 0U) continue;
        const size_t at = names + static_cast<size_t>(attributes & 0xFFFFU) * 4U;
        if (at >= d.size()) continue;
        const auto end = std::find(d.begin() + static_cast<std::ptrdiff_t>(at), d.end(), uint8_t{0});
        const std::string_view entry(reinterpret_cast<const char*>(d.data() + at),
                                     static_cast<size_t>(end - (d.begin() + static_cast<std::ptrdiff_t>(at))));
        if (entry != name) continue;
        if (stop < start || !Has(d, start, stop - start)) return std::nullopt;
        return std::vector<uint8_t>(d.begin() + static_cast<std::ptrdiff_t>(start),
                                    d.begin() + static_cast<std::ptrdiff_t>(stop));
    }
    if (wantLargestFont && bestStop > bestStart) {
        return std::vector<uint8_t>(d.begin() + static_cast<std::ptrdiff_t>(bestStart),
                                    d.begin() + static_cast<std::ptrdiff_t>(bestStop));
    }
    return std::nullopt;
}

std::optional<CtrFont> ParseCtrFont(std::span<const uint8_t> d, std::string* error) {
    const bool isCfnt = Has(d, 0, 0x14) && std::memcmp(d.data(), "CFNT", 4) == 0;
    const bool isFfnt = Has(d, 0, 0x14) && std::memcmp(d.data(), "FFNT", 4) == 0;
    if (!isCfnt && !isFfnt) {
        SetError(error, "not a BCFNT/BFFNT file");
        return std::nullopt;
    }
    const size_t finf = Le16(d, 6);
    if (!Has(d, finf, 0x20) || std::memcmp(d.data() + finf, "FINF", 4) != 0) {
        SetError(error, "no FINF block");
        return std::nullopt;
    }
    CtrFont font;
    uint32_t glyphBlock = 0U;
    uint32_t widthBlock = 0U;
    uint32_t mapBlock = 0U;
    if (isFfnt) {
        // NW4F BFFNT v4 (little-endian on 3DS): FINF has u16 lineFeed at +12,
        // u8 ascent at +11, and TGLP/CWDH/CMAP offsets at +20/+24/+28.
        font.Ascent = d[finf + 11];
        font.LineFeed = Le16(d, finf + 12);
        glyphBlock = Le32(d, finf + 20);
        widthBlock = Le32(d, finf + 24);
        mapBlock = Le32(d, finf + 28);
    } else {
        font.LineFeed = d[finf + 9];
        glyphBlock = Le32(d, finf + 16);
        widthBlock = Le32(d, finf + 20);
        mapBlock = Le32(d, finf + 24);
        font.Ascent = d[finf + 30];
    }
    // The pointers in FINF point 8 bytes into a block (past magic and size).
    if (glyphBlock < 8U) {
        SetError(error, "invalid TGLP block offset");
        return std::nullopt;
    }
    const size_t tglp = glyphBlock - 8U;
    if (!Has(d, tglp, 0x20) || std::memcmp(d.data() + tglp, "TGLP", 4) != 0) {
        SetError(error, "no TGLP block");
        return std::nullopt;
    }
    const uint32_t cellWidth = d[tglp + 8];
    const uint32_t cellHeight = d[tglp + 9];
    font.CellHeight = cellHeight;
    uint32_t sheetBytes = 0U;
    uint32_t sheetCount = 0U;
    uint32_t format = 0U;
    if (isFfnt) {
        sheetCount = d[tglp + 10];
        sheetBytes = Le32(d, tglp + 12);
        font.Baseline = Le16(d, tglp + 16);
        format = Le16(d, tglp + 18);
    } else {
        font.Baseline = d[tglp + 10];
        sheetBytes = Le32(d, tglp + 12);
        sheetCount = Le16(d, tglp + 16);
        format = Le16(d, tglp + 18);
    }
    const uint32_t columns = Le16(d, tglp + 20);
    const uint32_t rows = Le16(d, tglp + 22);
    const uint32_t sheetWidth = Le16(d, tglp + 24);
    const uint32_t sheetHeight = Le16(d, tglp + 26);
    const uint32_t sheetData = Le32(d, tglp + 28);
    uint32_t bitsPerPixel = 0;
    switch (format) {
    case 5: bitsPerPixel = 16; break;  // LA8
    case 7: case 8: case 9: bitsPerPixel = 8; break;  // L8, A8, LA4
    case 10: case 11: bitsPerPixel = 4; break;  // L4, A4
    default:
        SetError(error, "glyph sheet format not supported");
        return std::nullopt;
    }
    if (sheetWidth % 8U != 0U || sheetHeight % 8U != 0U ||
        uint64_t{sheetWidth} * sheetHeight * bitsPerPixel / 8U > sheetBytes ||
        !Has(d, sheetData, size_t{sheetBytes} * sheetCount) || columns == 0U || rows == 0U ||
        (cellWidth + 1U) * columns > sheetWidth + 1U || (cellHeight + 1U) * rows > sheetHeight + 1U) {
        SetError(error, "glyph sheets outside the file");
        return std::nullopt;
    }
    // Widths per glyph index.
    struct Width { int Left; uint32_t Glyph; uint32_t Advance; };
    std::vector<std::optional<Width>> widths;
    for (uint32_t block = widthBlock; block != 0U;) {
        const size_t at = block - 8U;
        if (!Has(d, at, 16) || std::memcmp(d.data() + at, "CWDH", 4) != 0) break;
        const uint32_t first = Le16(d, at + 8);
        const uint32_t last = Le16(d, at + 10);
        for (uint32_t index = first; index <= last && last < 0x10000U; ++index) {
            const size_t entry = at + 16U + size_t{index - first} * 3U;
            if (!Has(d, entry, 3)) break;
            if (widths.size() <= index) widths.resize(index + 1U);
            widths[index] = Width{static_cast<int8_t>(d[entry]), d[entry + 1], d[entry + 2]};
        }
        block = Le32(d, at + 12);
    }
    // Character codes per glyph index.
    std::vector<std::pair<uint32_t, uint32_t>> map; // code, index
    for (uint32_t block = mapBlock; block != 0U;) {
        const size_t at = block - 8U;
        if (!Has(d, at, 20) || std::memcmp(d.data() + at, "CMAP", 4) != 0) break;
        const uint32_t first = Le16(d, at + 8);
        const uint32_t last = Le16(d, at + 10);
        const uint32_t method = Le16(d, at + 12);
        const size_t body = at + 20U;
        if (method == 0U && Has(d, body, 2)) {
            const uint32_t base = Le16(d, body);
            for (uint32_t code = first; code <= last; ++code) map.emplace_back(code, base + code - first);
        } else if (method == 1U) {
            for (uint32_t code = first; code <= last; ++code) {
                const size_t entry = body + size_t{code - first} * 2U;
                if (!Has(d, entry, 2)) break;
                const uint32_t index = Le16(d, entry);
                if (index != 0xFFFFU) map.emplace_back(code, index);
            }
        } else if (method == 2U && Has(d, body, 2)) {
            const uint32_t count = Le16(d, body);
            for (uint32_t k = 0; k < count; ++k) {
                const size_t entry = body + 2U + size_t{k} * 4U;
                if (!Has(d, entry, 4)) break;
                map.emplace_back(Le16(d, entry), Le16(d, entry + 2));
            }
        }
        block = Le32(d, at + 16);
    }
    const uint32_t cellsPerSheet = columns * rows;
    for (const auto& [code, index] : map) {
        if (index >= widths.size() || !widths[index].has_value()) continue;
        const uint32_t sheet = index / cellsPerSheet;
        if (sheet >= sheetCount) continue;
        const uint32_t cell = index % cellsPerSheet;
        // Cells are laid out with a one-pixel gap.
        const uint32_t cellX = (cell % columns) * (cellWidth + 1U);
        const uint32_t cellY = (cell / columns) * (cellHeight + 1U);
        const Width& width = *widths[index];
        CtrFontGlyph glyph;
        glyph.Code = code;
        glyph.Left = width.Left;
        glyph.Width = std::min(width.Glyph, cellWidth);
        glyph.Height = cellHeight;
        glyph.Advance = width.Advance;
        glyph.La.assign(size_t{glyph.Width} * glyph.Height * 2U, 0U);
        const std::span<const uint8_t> pixels = d.subspan(sheetData + size_t{sheet} * sheetBytes, sheetBytes);
        for (uint32_t y = 0; y < glyph.Height; ++y) {
            for (uint32_t x = 0; x < glyph.Width; ++x) {
                const uint32_t px = cellX + x;
                const uint32_t py = cellY + y;
                if (px >= sheetWidth || py >= sheetHeight) continue;
                // 8x8 tiles in rows; inside a tile the pixels go in Morton
                // order (x bit 0, y bit 0, x bit 1, ...).
                const uint32_t tile = (py / 8U) * (sheetWidth / 8U) + px / 8U;
                uint32_t morton = 0;
                for (uint32_t bit = 0; bit < 3U; ++bit) {
                    morton |= ((px >> bit) & 1U) << (2U * bit);
                    morton |= ((py >> bit) & 1U) << (2U * bit + 1U);
                }
                const uint32_t pixel = tile * 64U + morton;
                uint8_t luminance = 255;
                uint8_t alpha = 255;
                if (bitsPerPixel == 4U) {
                    const uint8_t byte = pixels[pixel / 2U];
                    const uint8_t value = static_cast<uint8_t>(((pixel & 1U) != 0U ? byte >> 4 : byte & 0x0FU) * 17U);
                    if (format == 11U) alpha = value; else luminance = value;
                } else if (bitsPerPixel == 8U) {
                    const uint8_t byte = pixels[pixel];
                    if (format == 9U) {
                        luminance = static_cast<uint8_t>((byte >> 4) * 17U);
                        alpha = static_cast<uint8_t>((byte & 0x0FU) * 17U);
                    } else if (format == 8U) {
                        alpha = byte;
                    } else {
                        luminance = byte;
                    }
                } else {
                    alpha = pixels[pixel * 2U];
                    luminance = pixels[pixel * 2U + 1U];
                }
                const size_t out = (size_t{y} * glyph.Width + x) * 2U;
                glyph.La[out] = luminance;
                glyph.La[out + 1U] = alpha;
            }
        }
        font.Glyphs.push_back(std::move(glyph));
    }
    if (font.Glyphs.empty()) {
        SetError(error, "no glyph decoded");
        return std::nullopt;
    }
    return font;
}

std::optional<CtrFont> LoadCtrGameFont(const std::filesystem::path& image, uint64_t offset, uint64_t size,
                                       std::string_view archivePath, std::string_view fontName,
                                       std::string* error) {
    const auto archive = ReadCtrRomFsFile(image, offset, size, archivePath, error);
    if (!archive.has_value()) return std::nullopt;
    const auto sarc = DecompressCtrYaz0(*archive);
    if (!sarc.has_value()) {
        SetError(error, "bad Yaz0 data");
        return std::nullopt;
    }
    const auto file = FindCtrSarcFile(*sarc, fontName);
    if (!file.has_value()) {
        SetError(error, "font not in the archive");
        return std::nullopt;
    }
    return ParseCtrFont(*file, error);
}

std::optional<CtrFontGlyph> SynthesizeCtrPercentGlyph(const CtrFont& font) noexcept {
    if (font.CellHeight < 8U || font.CellHeight > 128U) {
        return std::nullopt;
    }

    float inkTop = static_cast<float>(font.CellHeight) * 0.14F;
    float inkBottom =
        (font.Baseline > 0U && font.Baseline <= font.CellHeight)
            ? static_cast<float>(font.Baseline - 1U)
            : (static_cast<float>(font.CellHeight) * 0.82F);
    float refAdvance = static_cast<float>(font.CellHeight) * 0.56F;
    bool hasDarkOutline = false;

    constexpr uint32_t kRefCodes[] = {'0', '8', 'A', 'M', '9', '1'};
    for (const uint32_t code : kRefCodes) {
        const CtrFontGlyph* ref = font.Find(code);
        if (ref == nullptr || ref->Width == 0U || ref->Height == 0U ||
            ref->La.size() < size_t{ref->Width} * ref->Height * 2U) {
            continue;
        }
        uint32_t minY = ref->Height;
        uint32_t maxY = 0U;
        uint32_t darkOutlineCount = 0U;
        for (uint32_t y = 0U; y < ref->Height; ++y) {
            for (uint32_t x = 0U; x < ref->Width; ++x) {
                const size_t idx = (size_t{y} * ref->Width + x) * 2U;
                const uint8_t lum = ref->La[idx];
                const uint8_t alpha = ref->La[idx + 1U];
                if (alpha >= 64U) {
                    minY = std::min(minY, y);
                    maxY = std::max(maxY, y);
                }
                if (alpha >= 128U && lum < 96U) {
                    ++darkOutlineCount;
                }
            }
        }
        if (minY <= maxY) {
            inkTop = static_cast<float>(minY);
            inkBottom = static_cast<float>(maxY);
            if (ref->Advance > 0U) {
                refAdvance = static_cast<float>(ref->Advance);
            }
            hasDarkOutline = darkOutlineCount >= 4U;
            break;
        }
    }

    inkTop = std::clamp(inkTop, 0.0F, static_cast<float>(font.CellHeight - 2U));
    inkBottom = std::clamp(inkBottom, inkTop + 4.0F, static_cast<float>(font.CellHeight - 1U));
    const float inkHeight = std::max(5.0F, inkBottom - inkTop + 1.0F);
    const uint32_t glyphHeight = font.CellHeight;
    const uint32_t glyphWidth = static_cast<uint32_t>(std::clamp<long>(
        std::lround(std::max(inkHeight * 0.92F, refAdvance * 1.12F)), 8L,
        static_cast<long>(std::min<uint32_t>(128U, font.CellHeight * 2U))));

    const float outlinePad = hasDarkOutline ? std::clamp(inkHeight * 0.065F, 0.85F, 2.0F) : 0.0F;
    const float x0 = 0.65F + outlinePad;
    const float x1 = static_cast<float>(glyphWidth) - 0.65F - outlinePad;
    const float y0 = inkTop + outlinePad;
    const float y1 = (inkBottom + 1.0F) - outlinePad;
    const float w = std::max(4.0F, x1 - x0);
    const float h = std::max(4.0F, y1 - y0);

    const float strokeHalf = std::clamp(h * 0.072F, 0.58F, 2.2F);
    const float ringOut = std::clamp(std::min(w * 0.235F, h * 0.245F), 1.75F, h * 0.28F);
    const float ringIn = std::max(0.55F, ringOut - strokeHalf * 1.85F);
    const float r1x = x0 + ringOut;
    const float r1y = y0 + ringOut;
    const float r2x = x1 - ringOut;
    const float r2y = y1 - ringOut;

    const float sx0 = x0 + w * 0.16F;
    const float sy0 = y1 - h * 0.05F;
    const float sx1 = x1 - w * 0.16F;
    const float sy1 = y0 + h * 0.05F;
    const float sdx = sx1 - sx0;
    const float sdy = sy1 - sy0;
    const float sLenSq = std::max(1.0e-5F, sdx * sdx + sdy * sdy);

    const auto signedDistToGlyph = [&](float px, float py) noexcept -> float {
        const float d1 = std::hypot(px - r1x, py - r1y);
        const float ring1 = std::max(d1 - ringOut, ringIn - d1);
        const float d2 = std::hypot(px - r2x, py - r2y);
        const float ring2 = std::max(d2 - ringOut, ringIn - d2);
        const float t = std::clamp(((px - sx0) * sdx + (py - sy0) * sdy) / sLenSq, 0.0F, 1.0F);
        const float slash = std::hypot(px - (sx0 + t * sdx), py - (sy0 + t * sdy)) - strokeHalf;
        return std::min(slash, std::min(ring1, ring2));
    };

    CtrFontGlyph glyph{};
    glyph.Code = static_cast<uint32_t>('%');
    glyph.Left = 1;
    glyph.Width = glyphWidth;
    glyph.Height = glyphHeight;
    glyph.Advance = glyphWidth + 2U;
    glyph.La.resize(size_t{glyphWidth} * glyphHeight * 2U, 0U);

    constexpr int kSub = 4;
    constexpr float kInvSub = 1.0F / static_cast<float>(kSub);
    constexpr float kInvSamples = 1.0F / static_cast<float>(kSub * kSub);
    for (uint32_t y = 0U; y < glyphHeight; ++y) {
        for (uint32_t x = 0U; x < glyphWidth; ++x) {
            int fillHits = 0;
            int totalHits = 0;
            for (int sy = 0; sy < kSub; ++sy) {
                const float py = static_cast<float>(y) + (static_cast<float>(sy) + 0.5F) * kInvSub;
                for (int sx = 0; sx < kSub; ++sx) {
                    const float px = static_cast<float>(x) + (static_cast<float>(sx) + 0.5F) * kInvSub;
                    const float sd = signedDistToGlyph(px, py);
                    if (sd <= 0.0F) {
                        ++fillHits;
                        ++totalHits;
                    } else if (hasDarkOutline && sd <= outlinePad) {
                        ++totalHits;
                    }
                }
            }
            const size_t out = (size_t{y} * glyphWidth + x) * 2U;
            if (totalHits == 0) {
                glyph.La[out] = 255U;
                glyph.La[out + 1U] = 0U;
            } else {
                const float alphaF = static_cast<float>(totalHits) * kInvSamples;
                const float lumF = hasDarkOutline
                                       ? (static_cast<float>(fillHits) / static_cast<float>(totalHits))
                                       : 1.0F;
                glyph.La[out] = static_cast<uint8_t>(std::clamp(std::lround(lumF * 255.0F), 0L, 255L));
                glyph.La[out + 1U] = static_cast<uint8_t>(std::clamp(std::lround(alphaF * 255.0F), 0L, 255L));
            }
        }
    }
    return glyph;
}

} // namespace Sm3dlNativeGame
