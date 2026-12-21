#pragma once

// Universal Nintendo 3DS / Wii U MsgStdBn (MSBT) & SARC reader for Starboard.
//
// Lets any per-game port repo decode localized game strings directly from the
// user's installed RomFS archives (including hash-only SARCs) without
// duplicating binary parsers or hardcoding filename hashes.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace StarboardCtr {

struct MsbtRawEntry {
    std::string Label;
    std::vector<uint16_t> Units;
};

struct MsbtTable {
    std::vector<MsbtRawEntry> Entries;
    std::unordered_map<std::string, uint32_t> ByLabel;

    [[nodiscard]] bool HasLabel(std::string_view label) const noexcept {
        return ByLabel.find(std::string(label)) != ByLabel.end();
    }

    [[nodiscard]] const MsbtRawEntry* Find(std::string_view label) const noexcept {
        const auto it = ByLabel.find(std::string(label));
        if (it == ByLabel.end() || it->second >= Entries.size()) {
            return nullptr;
        }
        return &Entries[it->second];
    }
};

namespace msbt_detail {

[[nodiscard]] inline uint16_t ReadLe16(std::span<const uint8_t> data, size_t offset) noexcept {
    return static_cast<uint16_t>(data[offset]) | (static_cast<uint16_t>(data[offset + 1U]) << 8U);
}

[[nodiscard]] inline uint32_t ReadLe32(std::span<const uint8_t> data, size_t offset) noexcept {
    return static_cast<uint32_t>(data[offset]) | (static_cast<uint32_t>(data[offset + 1U]) << 8U) |
           (static_cast<uint32_t>(data[offset + 2U]) << 16U) | (static_cast<uint32_t>(data[offset + 3U]) << 24U);
}

[[nodiscard]] inline uint16_t ReadBe16(std::span<const uint8_t> data, size_t offset) noexcept {
    return (static_cast<uint16_t>(data[offset]) << 8U) | static_cast<uint16_t>(data[offset + 1U]);
}

[[nodiscard]] inline uint32_t ReadBe32(std::span<const uint8_t> data, size_t offset) noexcept {
    return (static_cast<uint32_t>(data[offset]) << 24U) | (static_cast<uint32_t>(data[offset + 1U]) << 16U) |
           (static_cast<uint32_t>(data[offset + 2U]) << 8U) | static_cast<uint32_t>(data[offset + 3U]);
}

inline void AppendUtf8(std::string& out, uint32_t cp) {
    if (cp < 0x80U) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800U) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp < 0x10000U) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
}

} // namespace msbt_detail

// Normalizes typography outside Latin-1 and maps standard Nintendo 3DS PUA
// button icons (0xE000..0xE046) into crisp ASCII tags.
inline void AppendNormalizedMsbtUnit(std::string& out, uint16_t unit) {
    switch (unit) {
    case 0x000AU: out.push_back('\n'); return;
    case 0x000DU: return;
    case 0x2014U:
    case 0x2013U: out.append(" - "); return;
    case 0x2018U:
    case 0x2019U: out.push_back('\''); return;
    case 0x201CU:
    case 0x201DU: out.push_back('"'); return;
    case 0x2026U: out.append("..."); return;
    case 0xE000U: out.append("[A]"); return;
    case 0xE001U: out.append("[B]"); return;
    case 0xE002U: out.append("[X]"); return;
    case 0xE003U: out.append("[Y]"); return;
    case 0xE004U: out.append("[L]"); return;
    case 0xE005U: out.append("[R]"); return;
    case 0xE006U: out.append("[D-Pad]"); return;
    case 0xE045U: out.append("[ZR]"); return;
    case 0xE046U: out.append("[ZL]"); return;
    default: break;
    }
    if ((unit >= 0xE000U && unit <= 0xF8FFU) || unit < 0x0020U) {
        return;
    }
    msbt_detail::AppendUtf8(out, unit);
}

// Decodes UTF-16 MSBT code units, skipping standard 0x000E / 0x000F control tags.
[[nodiscard]] inline std::string DecodePlainMsbtUnits(std::span<const uint16_t> units) {
    std::string out;
    out.reserve(units.size());
    for (size_t i = 0U; i < units.size(); ++i) {
        const uint16_t u = units[i];
        if (u == 0x0000U) break;
        if (u == 0x000EU) {
            if (i + 3U >= units.size()) break;
            const uint16_t paramBytes = units[i + 3U];
            i += 3U + (static_cast<size_t>(paramBytes) + 1U) / 2U;
            continue;
        }
        if (u == 0x000FU) {
            i += 2U;
            continue;
        }
        AppendNormalizedMsbtUnit(out, u);
    }
    return out;
}

// Parses a Nintendo MsgStdBn (MSBT) binary (little- or big-endian) into UTF-16
// entries indexed by both entry ID and LBL1 label string.
[[nodiscard]] inline bool ParseMsbt(std::span<const uint8_t> data, MsbtTable& out) {
    out = {};
    if (data.size() < 0x20U || data[0] != 'M' || data[1] != 's' || data[2] != 'g' || data[3] != 'S' ||
        data[4] != 't' || data[5] != 'd' || data[6] != 'B' || data[7] != 'n') {
        return false;
    }
    const uint16_t bom = msbt_detail::ReadLe16(data, 0x08U);
    const bool littleEndian = (bom == 0xFEFFU);
    if (!littleEndian && bom != 0xFFFEU) {
        return false;
    }
    const auto r16 = [&](size_t off) noexcept {
        return littleEndian ? msbt_detail::ReadLe16(data, off) : msbt_detail::ReadBe16(data, off);
    };
    const auto r32 = [&](size_t off) noexcept {
        return littleEndian ? msbt_detail::ReadLe32(data, off) : msbt_detail::ReadBe32(data, off);
    };

    const uint16_t sectionCount = r16(0x0EU);
    std::span<const uint8_t> lbl1{};
    std::span<const uint8_t> txt2{};

    size_t pos = 0x20U;
    for (uint16_t s = 0U; s < sectionCount && pos + 0x10U <= data.size(); ++s) {
        const uint32_t secSize = r32(pos + 4U);
        const size_t bodyStart = pos + 0x10U;
        if (bodyStart + secSize > data.size()) {
            return false;
        }
        const std::span<const uint8_t> body = data.subspan(bodyStart, secSize);
        if (data[pos] == 'L' && data[pos + 1U] == 'B' && data[pos + 2U] == 'L' && data[pos + 3U] == '1') {
            lbl1 = body;
        } else if (data[pos] == 'T' && data[pos + 1U] == 'X' && data[pos + 2U] == 'T' && data[pos + 3U] == '2') {
            txt2 = body;
        }
        const size_t aligned = (static_cast<size_t>(secSize) + 15U) & ~size_t{15U};
        pos = bodyStart + aligned;
    }
    if (txt2.size() < 4U) {
        return false;
    }

    const auto t16 = [&](std::span<const uint8_t> s, size_t off) noexcept {
        return littleEndian ? msbt_detail::ReadLe16(s, off) : msbt_detail::ReadBe16(s, off);
    };
    const auto t32 = [&](std::span<const uint8_t> s, size_t off) noexcept {
        return littleEndian ? msbt_detail::ReadLe32(s, off) : msbt_detail::ReadBe32(s, off);
    };

    const uint32_t entryCount = t32(txt2, 0U);
    if (entryCount == 0U || entryCount > 4096U || 4U + static_cast<size_t>(entryCount) * 4U > txt2.size()) {
        return false;
    }
    out.Entries.resize(entryCount);
    for (uint32_t i = 0U; i < entryCount; ++i) {
        const uint32_t start = t32(txt2, 4U + static_cast<size_t>(i) * 4U);
        const uint32_t end = (i + 1U < entryCount) ? t32(txt2, 4U + static_cast<size_t>(i + 1U) * 4U)
                                                   : static_cast<uint32_t>(txt2.size());
        if (start >= txt2.size() || end > txt2.size() || end < start) {
            continue;
        }
        const size_t unitCount = (end - start) / 2U;
        out.Entries[i].Units.resize(unitCount);
        for (size_t u = 0U; u < unitCount; ++u) {
            out.Entries[i].Units[u] = t16(txt2, start + u * 2U);
        }
    }

    if (lbl1.size() >= 4U) {
        const uint32_t bucketCount = t32(lbl1, 0U);
        if (4U + static_cast<size_t>(bucketCount) * 8U <= lbl1.size()) {
            for (uint32_t b = 0U; b < bucketCount; ++b) {
                const uint32_t count = t32(lbl1, 4U + static_cast<size_t>(b) * 8U);
                size_t cursor = t32(lbl1, 4U + static_cast<size_t>(b) * 8U + 4U);
                for (uint32_t k = 0U; k < count && cursor < lbl1.size(); ++k) {
                    const uint8_t nameLen = lbl1[cursor++];
                    if (cursor + nameLen + 4U > lbl1.size()) {
                        break;
                    }
                    std::string label(reinterpret_cast<const char*>(lbl1.data() + cursor), nameLen);
                    cursor += nameLen;
                    const uint32_t idx = t32(lbl1, cursor);
                    cursor += 4U;
                    if (idx < entryCount) {
                        out.Entries[idx].Label = label;
                        out.ByLabel.emplace(std::move(label), idx);
                    }
                }
            }
        }
    }
    return true;
}

// Visits every entry in a decompressed SARC archive (named or hash-only).
// Callback signature: void(uint32_t nameHash, std::span<const uint8_t> payload).
template <typename Fn>
[[nodiscard]] inline bool ForEachSarcEntry(std::span<const uint8_t> sarc, Fn&& fn) {
    if (sarc.size() < 0x20U || sarc[0] != 'S' || sarc[1] != 'A' || sarc[2] != 'R' || sarc[3] != 'C') {
        return false;
    }
    const uint16_t bom = msbt_detail::ReadLe16(sarc, 0x06U);
    const bool le = (bom == 0xFEFFU);
    if (!le && bom != 0xFFFEU) {
        return false;
    }
    const auto r16 = [&](size_t off) noexcept {
        return le ? msbt_detail::ReadLe16(sarc, off) : msbt_detail::ReadBe16(sarc, off);
    };
    const auto r32 = [&](size_t off) noexcept {
        return le ? msbt_detail::ReadLe32(sarc, off) : msbt_detail::ReadBe32(sarc, off);
    };
    const uint16_t headerSize = r16(0x04U);
    const uint32_t dataOffset = r32(0x0CU);
    if (headerSize + 12U > sarc.size() || dataOffset > sarc.size()) {
        return false;
    }
    if (sarc[headerSize] != 'S' || sarc[headerSize + 1U] != 'F' || sarc[headerSize + 2U] != 'A' ||
        sarc[headerSize + 3U] != 'T') {
        return false;
    }
    const uint16_t nodeCount = r16(headerSize + 6U);
    const size_t nodesBase = static_cast<size_t>(headerSize) + 12U;
    if (nodesBase + static_cast<size_t>(nodeCount) * 16U > sarc.size()) {
        return false;
    }
    for (uint16_t i = 0U; i < nodeCount; ++i) {
        const size_t noff = nodesBase + static_cast<size_t>(i) * 16U;
        const uint32_t nameHash = r32(noff);
        const uint32_t sRel = r32(noff + 8U);
        const uint32_t eRel = r32(noff + 12U);
        const size_t start = static_cast<size_t>(dataOffset) + sRel;
        const size_t end = static_cast<size_t>(dataOffset) + eRel;
        if (start <= end && end <= sarc.size()) {
            fn(nameHash, sarc.subspan(start, end - start));
        }
    }
    return true;
}

} // namespace StarboardCtr
