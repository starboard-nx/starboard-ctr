#pragma once

// Shared 3DS Gateway / Action Replay (.txt) cheat loader and runtime engine.
//
// Compatible with standard Azahar / Citra / Luma3DS / Checkpoint / Sharkive
// cheat files dropped onto the Switch SD card under:
//   sdmc:/switch/<game>/cheats/<TITLE_ID>.txt  (matched automatically by region)
//   sdmc:/switch/<game>/cheats/cheats.txt      (fallback)
//   sdmc:/switch/<game>/cheats.txt             (root fallback)
//
// Zero per-game hardcoding is required: any Starboard port automatically picks
// up user-supplied .txt cheat files, exposes every [Cheat Name] block as an
// On/Off toggle in the in-game Settings -> Cheats tab, shows any {note} text
// in the menu footer, and persists enabled cheat names under
// config/gateway_cheats.
//
// Safety guarantees:
//   - When no cheat file is loaded or zero cheats are enabled, Update() returns
//     immediately without touching guest RAM (zero overhead, deterministic).
//   - Every read and write checks memory.IsMapped(addr, size).
//   - Writes targeting the statically recompiled .text segment are refused
//     safely and mark the entry as HitCodePatch so the UI can flag it clearly.

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace Sm3dlNativeGame {

struct CtrGatewayCheatLine {
    uint32_t Word0 = 0U;
    uint32_t Word1 = 0U;
};

struct CtrGatewayCheatEntry {
    std::string Name;
    std::string Description;
    std::vector<CtrGatewayCheatLine> Lines;
    bool Enabled = false;
    bool StaticCodePatch = false;
    bool HitCodePatch = false;
    uint64_t WritesApplied = 0U;
};

struct CtrGatewayCheatDiscovery {
    std::filesystem::path SelectedFile;
    std::string ExpectedTitleIdHex;
    size_t MismatchedTitleIdFiles = 0U;
};

class CtrGatewayCheats {
  public:
    static constexpr size_t kMaxCheats = 256U;
    static constexpr uint32_t kMaxLoopIterations = 1024U;
    static constexpr uint32_t kMaxExecutedStepsPerCheat = 4096U;

    static std::string FormatTitleIdUpper(uint64_t titleId) {
        char buf[24];
        std::snprintf(buf, sizeof(buf), "%016llX", static_cast<unsigned long long>(titleId));
        return std::string(buf);
    }

    static std::string ToLowerAscii(std::string_view input) {
        std::string out(input.size(), '\0');
        for (size_t i = 0U; i < input.size(); ++i) {
            out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(input[i])));
        }
        return out;
    }

    static bool IsHex16Stem(std::string_view stem) noexcept {
        if (stem.size() != 16U) return false;
        for (const char ch : stem) {
            if (!std::isxdigit(static_cast<unsigned char>(ch))) return false;
        }
        return true;
    }

    // Automatically selects the matching regional <TITLE_ID>.txt file first,
    // then cheats.txt inside cheatsDir, then rootFallbackPath.
    static CtrGatewayCheatDiscovery DiscoverCheatFile(
        const std::filesystem::path& cheatsDir,
        const std::filesystem::path& rootFallbackPath,
        std::optional<uint64_t> titleId) {
        CtrGatewayCheatDiscovery result{};
        std::string expectedLower;
        if (titleId.has_value() && *titleId != 0U) {
            result.ExpectedTitleIdHex = FormatTitleIdUpper(*titleId);
            expectedLower = ToLowerAscii(result.ExpectedTitleIdHex);
        }

        std::error_code ec;
        if (!cheatsDir.empty() && std::filesystem::is_directory(cheatsDir, ec)) {
            std::filesystem::path titleMatch;
            std::filesystem::path genericMatch;
            for (const auto& entry : std::filesystem::directory_iterator(cheatsDir, ec)) {
                if (ec) break;
                if (!entry.is_regular_file(ec)) continue;
                const auto path = entry.path();
                if (ToLowerAscii(path.extension().string()) != ".txt") continue;
                const std::string stemLower = ToLowerAscii(path.stem().string());
                if (!expectedLower.empty() && stemLower == expectedLower) {
                    titleMatch = path;
                    break;
                }
                if (stemLower == "cheats") {
                    genericMatch = path;
                } else if (!expectedLower.empty() && IsHex16Stem(stemLower)) {
                    ++result.MismatchedTitleIdFiles;
                }
            }
            if (!titleMatch.empty()) {
                result.SelectedFile = titleMatch;
                return result;
            }
            if (!genericMatch.empty()) {
                result.SelectedFile = genericMatch;
                return result;
            }
        }

        if (!rootFallbackPath.empty() && std::filesystem::is_regular_file(rootFallbackPath, ec)) {
            result.SelectedFile = rootFallbackPath;
        }
        return result;
    }

    static std::vector<CtrGatewayCheatEntry> ParseText(
        std::string_view text, uint32_t codeStart = 0U, uint32_t codeEnd = 0U) {
        std::vector<CtrGatewayCheatEntry> entries;
        CtrGatewayCheatEntry current{};
        bool hasCurrent = false;
        bool inNote = false;

        const auto flushCurrent = [&]() {
            if (!hasCurrent) return;
            if (!current.Name.empty() && !current.Lines.empty() && entries.size() < kMaxCheats) {
                current.StaticCodePatch = DetectStaticCodePatch(current.Lines, codeStart, codeEnd);
                entries.push_back(std::move(current));
            }
            current = {};
            hasCurrent = false;
            inNote = false;
        };

        size_t pos = 0U;
        while (pos < text.size()) {
            size_t end = text.find('\n', pos);
            if (end == std::string_view::npos) end = text.size();
            std::string_view line = text.substr(pos, end - pos);
            pos = end < text.size() ? end + 1U : text.size();

            line = Trim(line);
            if (line.empty()) continue;

            if (inNote) {
                const size_t closeBrace = line.find('}');
                const std::string_view piece =
                    (closeBrace == std::string_view::npos) ? line : Trim(line.substr(0U, closeBrace));
                AppendNoteText(current.Description, piece);
                if (closeBrace != std::string_view::npos) {
                    inNote = false;
                }
                continue;
            }

            if (line.front() == '[' && line.back() == ']' && line.size() > 2U) {
                flushCurrent();
                std::string_view name = Trim(line.substr(1U, line.size() - 2U));
                if (!name.empty() && name.front() == '*') {
                    name = Trim(name.substr(1U));
                }
                if (!name.empty()) {
                    current.Name = std::string(name);
                    hasCurrent = true;
                }
                continue;
            }

            if (!hasCurrent) continue;

            if (line.front() == '{') {
                const size_t closeBrace = line.find('}', 1U);
                if (closeBrace != std::string_view::npos) {
                    AppendNoteText(current.Description, Trim(line.substr(1U, closeBrace - 1U)));
                } else {
                    AppendNoteText(current.Description, Trim(line.substr(1U)));
                    inNote = true;
                }
                continue;
            }

            if (line.front() == '#' || line.front() == '*' ||
                (line.size() >= 2U && line[0] == '/' && line[1] == '/')) {
                continue;
            }

            CtrGatewayCheatLine parsed{};
            if (ParseHexPair(line, parsed)) {
                current.Lines.push_back(parsed);
            }
        }
        flushCurrent();
        return entries;
    }

    void ConfigureCodeRange(uint32_t codeStart, uint32_t codeEnd) noexcept {
        mCodeStart = codeStart;
        mCodeEnd = codeEnd;
        for (auto& entry : mEntries) {
            entry.StaticCodePatch = DetectStaticCodePatch(entry.Lines, mCodeStart, mCodeEnd);
        }
    }

    bool LoadFromDiscovery(const std::filesystem::path& cheatsDir,
                           const std::filesystem::path& rootFallbackPath,
                           std::optional<uint64_t> titleId,
                           uint32_t codeStart = 0U, uint32_t codeEnd = 0U) {
        mCodeStart = codeStart;
        mCodeEnd = codeEnd;
        mEntries.clear();
        mDiscovery = DiscoverCheatFile(cheatsDir, rootFallbackPath, titleId);
        if (mDiscovery.SelectedFile.empty()) {
            return false;
        }
        std::ifstream in(mDiscovery.SelectedFile, std::ios::binary);
        if (!in) {
            return false;
        }
        std::string content((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
        mEntries = ParseText(content, mCodeStart, mCodeEnd);
        return !mEntries.empty();
    }

    void LoadFromTextForTests(std::string_view text, uint32_t codeStart = 0U, uint32_t codeEnd = 0U) {
        mCodeStart = codeStart;
        mCodeEnd = codeEnd;
        mEntries = ParseText(text, codeStart, codeEnd);
    }

    void ApplyEnabledSet(const std::unordered_set<std::string>& enabledNames) {
        for (auto& entry : mEntries) {
            entry.Enabled = enabledNames.contains(entry.Name);
        }
    }

    void SetEnabled(size_t index, bool enabled) noexcept {
        if (index < mEntries.size()) {
            mEntries[index].Enabled = enabled;
        }
    }

    [[nodiscard]] const std::vector<CtrGatewayCheatEntry>& Entries() const noexcept { return mEntries; }
    [[nodiscard]] const CtrGatewayCheatDiscovery& Discovery() const noexcept { return mDiscovery; }
    [[nodiscard]] bool AnyEnabled() const noexcept {
        for (const auto& entry : mEntries) {
            if (entry.Enabled) return true;
        }
        return false;
    }

    // Runs all enabled Gateway cheats against guest RAM once per frame.
    // Returns immediately with zero guest memory accesses when nothing is enabled.
    template <typename Memory>
    void Update(Memory& memory, uint32_t hidButtons) noexcept {
        if (mEntries.empty()) return;
        for (auto& entry : mEntries) {
            if (!entry.Enabled || entry.Lines.empty()) continue;
            ExecuteCheat(entry, memory, hidButtons, mCodeStart, mCodeEnd);
        }
    }

    template <typename Memory>
    static void ExecuteCheat(CtrGatewayCheatEntry& entry, Memory& memory,
                             uint32_t hidButtons, uint32_t codeStart, uint32_t codeEnd) noexcept {
        uint32_t offset = 0U;
        uint32_t dataReg = 0U;
        uint32_t loopCount = 0U;
        size_t loopStart = 0U;
        bool inLoop = false;
        int ifDepth = 0;
        int skipDepth = 0; // > 0 when inside a false conditional branch
        bool skipUntilD2 = false;
        uint32_t steps = 0U;
        const auto resetBlockState = [&]() noexcept {
            skipUntilD2 = false;
            skipDepth = 0;
            ifDepth = 0;
            inLoop = false;
            loopCount = 0U;
            offset = 0U;
            dataReg = 0U;
        };

        const auto safeRead32 = [&](uint32_t addr, uint32_t& out) noexcept -> bool {
            if (!memory.IsMapped(addr, 4U)) return false;
            return memory.Read32(addr, &out);
        };
        const auto safeRead16 = [&](uint32_t addr, uint16_t& out) noexcept -> bool {
            if (!memory.IsMapped(addr, 2U)) return false;
            return memory.Read16(addr, &out);
        };
        const auto safeRead8 = [&](uint32_t addr, uint8_t& out) noexcept -> bool {
            if (!memory.IsMapped(addr, 1U)) return false;
            return memory.Read8(addr, &out);
        };
        const auto isCodeAddr = [&](uint32_t addr, uint32_t size) noexcept -> bool {
            if (codeEnd <= codeStart) return false;
            const uint64_t a0 = addr;
            const uint64_t a1 = a0 + size;
            return a0 < codeEnd && a1 > codeStart;
        };
        const auto safeWriteBytes = [&](uint32_t addr, std::span<const uint8_t> bytes) noexcept -> bool {
            if (bytes.empty()) return false;
            if (isCodeAddr(addr, static_cast<uint32_t>(bytes.size()))) {
                entry.HitCodePatch = true;
                return false;
            }
            if (!memory.IsMapped(addr, bytes.size())) return false;
            if (memory.WriteHostBytes(addr, bytes)) {
                ++entry.WritesApplied;
                return true;
            }
            return false;
        };
        const auto safeWrite32 = [&](uint32_t addr, uint32_t val) noexcept {
            std::array<uint8_t, 4> b{};
            std::memcpy(b.data(), &val, sizeof(val));
            (void)safeWriteBytes(addr, b);
        };
        const auto safeWrite16 = [&](uint32_t addr, uint16_t val) noexcept {
            std::array<uint8_t, 2> b{};
            std::memcpy(b.data(), &val, sizeof(val));
            (void)safeWriteBytes(addr, b);
        };
        const auto safeWrite8 = [&](uint32_t addr, uint8_t val) noexcept {
            const std::array<uint8_t, 1> b{val};
            (void)safeWriteBytes(addr, b);
        };

        const auto& lines = entry.Lines;
        for (size_t i = 0U; i < lines.size() && steps < kMaxExecutedStepsPerCheat; ++i, ++steps) {
            const uint32_t w0 = lines[i].Word0;
            const uint32_t w1 = lines[i].Word1;
            const uint32_t op = (w0 >> 28U) & 0xFU;
            const uint32_t sub = (w0 >> 24U) & 0xFFU;
            const uint32_t arg = w0 & 0x0FFFFFFFU;

            // Handle skipping after an aborted 0xB pointer load until a D2 block reset.
            if (skipUntilD2) {
                if (sub == 0xD2U) {
                    resetBlockState();
                } else if (op == 0xEU) {
                    // Skip the inline byte payload lines of an E-type block write.
                    i += std::min(EBlockPayloadLines(w1), lines.size() - 1U - i);
                }
                continue;
            }

            // Handle skipping when inside a false conditional block.
            if (skipDepth > 0) {
                if (op >= 0x3U && op <= 0xAU) {
                    ++skipDepth;
                } else if (sub == 0xDDU) {
                    ++skipDepth;
                } else if (sub == 0xD0U) {
                    --skipDepth;
                } else if (sub == 0xD2U) {
                    resetBlockState();
                } else if (op == 0xEU) {
                    // Skip the inline byte payload lines of an E-type block write.
                    i += std::min(EBlockPayloadLines(w1), lines.size() - 1U - i);
                }
                continue;
            }

            switch (op) {
            case 0x0U: // 32-bit write
                safeWrite32(arg + offset, w1);
                break;
            case 0x1U: // 16-bit write
                safeWrite16(arg + offset, static_cast<uint16_t>(w1 & 0xFFFFU));
                break;
            case 0x2U: // 8-bit write
                safeWrite8(arg + offset, static_cast<uint8_t>(w1 & 0xFFU));
                break;
            case 0x3U: // 32-bit if (w1 > [addr])
            case 0x4U: // 32-bit if (w1 < [addr])
            case 0x5U: // 32-bit if (w1 == [addr])
            case 0x6U: { // 32-bit if (w1 != [addr])
                const uint32_t addr = (arg == 0U) ? offset : (arg + offset);
                uint32_t val = 0U;
                bool cond = false;
                if (safeRead32(addr, val)) {
                    if (op == 0x3U) cond = (w1 > val);
                    else if (op == 0x4U) cond = (w1 < val);
                    else if (op == 0x5U) cond = (w1 == val);
                    else cond = (w1 != val);
                }
                if (cond) {
                    ++ifDepth;
                } else {
                    skipDepth = 1;
                }
                break;
            }
            case 0x7U: // 16-bit masked if (low16(w1) > ([addr] & ~high16(w1)))
            case 0x8U: // 16-bit masked if (<)
            case 0x9U: // 16-bit masked if (==)
            case 0xAU: { // 16-bit masked if (!=)
                const uint32_t addr = (arg == 0U) ? offset : (arg + offset);
                const uint16_t mask = static_cast<uint16_t>(~(w1 >> 16U) & 0xFFFFU);
                const uint16_t cmpVal = static_cast<uint16_t>(w1 & 0xFFFFU);
                uint16_t raw = 0U;
                bool cond = false;
                if (safeRead16(addr, raw)) {
                    const uint16_t val = static_cast<uint16_t>(raw & mask);
                    if (op == 0x7U) cond = (cmpVal > val);
                    else if (op == 0x8U) cond = (cmpVal < val);
                    else if (op == 0x9U) cond = (cmpVal == val);
                    else cond = (cmpVal != val);
                }
                if (cond) {
                    ++ifDepth;
                } else {
                    skipDepth = 1;
                }
                break;
            }
            case 0xBU: { // Load pointer into offset: offset = *(u32*)(arg + offset)
                uint32_t ptr = 0U;
                if (!safeRead32(arg + offset, ptr) || ptr == 0U) {
                    // Null/unmapped pointer: abort remaining lines in this D2 block safely.
                    offset = 0U;
                    skipUntilD2 = true;
                } else {
                    offset = ptr;
                }
                break;
            }
            case 0xCU: // Loop start
                loopCount = std::min(w1, kMaxLoopIterations);
                loopStart = i;
                inLoop = true;
                break;
            case 0xDU:
                switch (sub) {
                case 0xD0U: // End one if
                    if (ifDepth > 0) --ifDepth;
                    break;
                case 0xD1U: // Loop repeat
                    if (inLoop && loopCount > 0U) {
                        --loopCount;
                        i = loopStart;
                    } else {
                        inLoop = false;
                    }
                    break;
                case 0xD2U: // Terminator / reset registers
                    resetBlockState();
                    break;
                case 0xD3U: // Set offset
                    offset = w1;
                    break;
                case 0xD4U: // Add to data register
                    dataReg += w1;
                    break;
                case 0xD5U: // Set data register
                    dataReg = w1;
                    break;
                case 0xD6U: // Write dataReg (u32) and increment offset by 4
                    safeWrite32(w1 + offset, dataReg);
                    offset += 4U;
                    break;
                case 0xD7U: // Write dataReg (u16) and increment offset by 2
                    safeWrite16(w1 + offset, static_cast<uint16_t>(dataReg & 0xFFFFU));
                    offset += 2U;
                    break;
                case 0xD8U: // Write dataReg (u8) and increment offset by 1
                    safeWrite8(w1 + offset, static_cast<uint8_t>(dataReg & 0xFFU));
                    offset += 1U;
                    break;
                case 0xD9U: { // Load u32 into dataReg
                    uint32_t v = 0U;
                    if (safeRead32(w1 + offset, v)) dataReg = v;
                    break;
                }
                case 0xDAU: { // Load u16 into dataReg
                    uint16_t v = 0U;
                    if (safeRead16(w1 + offset, v)) dataReg = v;
                    break;
                }
                case 0xDBU: { // Load u8 into dataReg
                    uint8_t v = 0U;
                    if (safeRead8(w1 + offset, v)) dataReg = v;
                    break;
                }
                case 0xDCU: // Add to offset
                    offset += w1;
                    break;
                case 0xDDU: // Keypad conditional: if ((hidButtons & w1) == w1)
                    if ((hidButtons & w1) == w1) {
                        ++ifDepth;
                    } else {
                        skipDepth = 1;
                    }
                    break;
                default:
                    break;
                }
                break;
            case 0xEU: { // Block write of w1 bytes from following lines
                const uint32_t dstBase = arg + offset;
                uint32_t remaining = w1;
                uint32_t written = 0U;
                while (remaining > 0U && (i + 1U) < lines.size()) {
                    ++i;
                    std::array<uint8_t, 8> chunk{};
                    std::memcpy(chunk.data(), &lines[i].Word0, 4U);
                    std::memcpy(chunk.data() + 4U, &lines[i].Word1, 4U);
                    const uint32_t n = std::min<uint32_t>(remaining, 8U);
                    (void)safeWriteBytes(dstBase + written, std::span<const uint8_t>(chunk.data(), n));
                    written += n;
                    remaining -= n;
                }
                break;
            }
            default:
                break;
            }
        }
    }

  private:
    static std::string_view Trim(std::string_view s) noexcept {
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1U);
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1U);
        return s;
    }

    static void AppendNoteText(std::string& dst, std::string_view src) {
        if (src.empty()) return;
        if (!dst.empty() && dst.back() != ' ') dst.push_back(' ');
        for (size_t i = 0U; i < src.size(); ++i) {
            if (src[i] == '\\' && i + 1U < src.size() && src[i + 1U] == 'n') {
                if (!dst.empty() && dst.back() != ' ') dst.push_back(' ');
                ++i;
            } else {
                dst.push_back(src[i]);
            }
        }
        while (!dst.empty() && dst.back() == ' ') dst.pop_back();
    }

    static bool ParseHex8(std::string_view token, uint32_t& out) noexcept {
        if (token.size() != 8U) return false;
        uint32_t val = 0U;
        for (const char ch : token) {
            uint32_t nib = 0U;
            if (ch >= '0' && ch <= '9') nib = static_cast<uint32_t>(ch - '0');
            else if (ch >= 'a' && ch <= 'f') nib = static_cast<uint32_t>(ch - 'a' + 10);
            else if (ch >= 'A' && ch <= 'F') nib = static_cast<uint32_t>(ch - 'A' + 10);
            else return false;
            val = (val << 4U) | nib;
        }
        out = val;
        return true;
    }

    static bool ParseHexPair(std::string_view line, CtrGatewayCheatLine& out) noexcept {
        if (line.size() < 17U) return false;
        uint32_t w0 = 0U;
        if (!ParseHex8(line.substr(0U, 8U), w0)) return false;
        size_t pos = 8U;
        while (pos < line.size() && std::isspace(static_cast<unsigned char>(line[pos]))) ++pos;
        if (pos + 8U > line.size()) return false;
        uint32_t w1 = 0U;
        if (!ParseHex8(line.substr(pos, 8U), w1)) return false;
        const size_t after = pos + 8U;
        if (after < line.size()) {
            const std::string_view rest = Trim(line.substr(after));
            if (!rest.empty() && rest.front() != '#' &&
                !(rest.size() >= 2U && rest[0] == '/' && rest[1] == '/')) {
                return false;
            }
        }
        out.Word0 = w0;
        out.Word1 = w1;
        return true;
    }

    static size_t EBlockPayloadLines(uint32_t byteCount) noexcept {
        return static_cast<size_t>((static_cast<uint64_t>(byteCount) + 7ULL) / 8ULL);
    }

    // Detects cheats that statically target the .text segment (without pointer indirection).
    static bool DetectStaticCodePatch(const std::vector<CtrGatewayCheatLine>& lines,
                                      uint32_t codeStart, uint32_t codeEnd) noexcept {
        if (codeEnd <= codeStart) return false;
        uint32_t offset = 0U;
        bool offsetKnown = true;
        for (size_t i = 0U; i < lines.size(); ++i) {
            const uint32_t w0 = lines[i].Word0;
            const uint32_t w1 = lines[i].Word1;
            const uint32_t op = (w0 >> 28U) & 0xFU;
            const uint32_t sub = (w0 >> 24U) & 0xFFU;
            const uint32_t arg = w0 & 0x0FFFFFFFU;
            if (op == 0xBU) {
                offsetKnown = false;
            } else if (sub == 0xD2U) {
                offset = 0U;
                offsetKnown = true;
            } else if (sub == 0xD3U) {
                offset = w1;
                offsetKnown = true;
            } else if (sub == 0xDCU) {
                if (offsetKnown) offset += w1;
            } else if (op <= 0x2U || op == 0xEU) {
                if (offsetKnown) {
                    const uint64_t size = (op == 0x0U) ? 4ULL
                                        : (op == 0x1U) ? 2ULL
                                        : (op == 0x2U) ? 1ULL
                                                       : static_cast<uint64_t>(w1);
                    if (size > 0ULL) {
                        const uint64_t a0 = static_cast<uint32_t>(arg + offset);
                        const uint64_t a1 = a0 + size;
                        if (a0 < codeEnd && a1 > codeStart) return true;
                    }
                }
                if (op == 0xEU) {
                    i += std::min(EBlockPayloadLines(w1), lines.size() - 1U - i);
                }
            }
        }
        return false;
    }

    uint32_t mCodeStart = 0U;
    uint32_t mCodeEnd = 0U;
    CtrGatewayCheatDiscovery mDiscovery{};
    std::vector<CtrGatewayCheatEntry> mEntries;
};

} // namespace Sm3dlNativeGame
