#include "sm3dl_switch_shader_precompile.h"

#include "fast/backends/gfx_deko3d_shader_cache_stamp.h"
#include "fast/renderer3ds/pica_gl_shader_dialect.h"
#include "pica_dvlb_extract.h"
#include "sm3dl_native_pica_fragment_shader_gen.h"
#include "sm3dl_native_pica_shader_gen.h"
#include "sm3dl_native_pica_tev_expressions.h"
#include "sm3dl_switch_cpu_boost.h"
#include "sm3dl_switch_loading_screen.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#if defined(__SWITCH__)
#include "starboard_title_identity.h"
#include <switch.h>
#endif

namespace Sm3dlNativeGame {
namespace {

constexpr std::array<uint32_t, 6> kStageBases = {0x0C0U, 0x0C8U, 0x0D0U, 0x0D8U, 0x0F0U, 0x0F8U};
constexpr uint32_t kCmdlMaterialsOffset = 0xBCU;
constexpr uint32_t kMtobFlagsOffset = 0x18U;
constexpr uint32_t kMtobTexCoordOffset = 0x1CU;
constexpr uint32_t kMtobMappersOffset = 0x274U;
constexpr uint32_t kMtobProctexOffset = 0x280U;
constexpr uint32_t kMtobFragShaderOffset = 0x288U;
constexpr uint32_t kFsStagesOffset = 0x2CU;
constexpr uint32_t kFsStageSize = 0x1CU;
constexpr uint32_t kFsTailOffset = 0xD4U;

constexpr uint32_t kPartialLogMagic = 0x50334D53U; // "SM3P"
constexpr uint32_t kPartialLogVersion = 1U;

using RegMap = std::vector<std::pair<uint32_t, uint32_t>>;

inline uint16_t ReadLe16(std::span<const uint8_t> d, size_t at) noexcept {
    uint16_t v = 0U;
    std::memcpy(&v, d.data() + at, sizeof(v));
    return v;
}

inline uint32_t ReadLe32(std::span<const uint8_t> d, size_t at) noexcept {
    uint32_t v = 0U;
    std::memcpy(&v, d.data() + at, sizeof(v));
    return v;
}

inline int32_t ReadLeS32(std::span<const uint8_t> d, size_t at) noexcept {
    int32_t v = 0;
    std::memcpy(&v, d.data() + at, sizeof(v));
    return v;
}

inline uint64_t ReadLe64(std::span<const uint8_t> d, size_t at) noexcept {
    uint64_t v = 0U;
    std::memcpy(&v, d.data() + at, sizeof(v));
    return v;
}

inline bool CheckRange(size_t total, size_t offset, size_t count) noexcept {
    return offset <= total && count <= total - offset;
}

inline size_t ReadRelPtr(std::span<const uint8_t> d, size_t at) noexcept {
    if (!CheckRange(d.size(), at, 4U)) return 0U;
    const int32_t rel = ReadLeS32(d, at);
    if (rel == 0) return 0U;
    const int64_t target = static_cast<int64_t>(at) + static_cast<int64_t>(rel);
    if (target <= 0 || static_cast<uint64_t>(target) >= d.size()) return 0U;
    return static_cast<size_t>(target);
}

std::string ReadCStringPtr(std::span<const uint8_t> d, size_t at) {
    const size_t p = ReadRelPtr(d, at);
    if (p == 0U || p >= d.size()) return {};
    size_t end = p;
    while (end < d.size() && d[end] != 0U && (end - p) < 256U) {
        ++end;
    }
    return std::string(reinterpret_cast<const char*>(d.data() + p), end - p);
}

struct DictEntry {
    std::string Name;
    size_t DataOffset = 0U;
};

bool ParseCgfxDict(std::span<const uint8_t> d, size_t at, std::vector<DictEntry>& out) {
    out.clear();
    if (!CheckRange(d.size(), at, 12U) || std::memcmp(d.data() + at, "DICT", 4U) != 0) {
        return false;
    }
    const uint32_t n = ReadLe32(d, at + 8U);
    if (n > 0x10000U) return false;
    const size_t tableEnd = at + 0x0CU + static_cast<size_t>(n + 1U) * 0x10U;
    if (tableEnd > d.size()) return false;
    out.reserve(n);
    for (uint32_t i = 1U; i <= n; ++i) {
        const size_t node = at + 0x0CU + static_cast<size_t>(i) * 0x10U;
        DictEntry entry;
        entry.Name = ReadCStringPtr(d, node + 8U);
        entry.DataOffset = ReadRelPtr(d, node + 0x0CU);
        out.push_back(std::move(entry));
    }
    return true;
}

using LutAbsMap = std::map<std::pair<std::string, std::string>, bool>;

LutAbsMap ParseCgfxLutsAbs(std::span<const uint8_t> d) {
    LutAbsMap out;
    if (d.size() < 0x14U || std::memcmp(d.data(), "CGFX", 4U) != 0) return out;
    const size_t dataOff = ReadLe16(d, 6U);
    if (!CheckRange(d.size(), dataOff, 32U) || std::memcmp(d.data() + dataOff, "DATA", 4U) != 0) {
        return out;
    }
    if (ReadLe32(d, dataOff + 24U) == 0U) return out;
    const size_t dictOff = ReadRelPtr(d, dataOff + 28U);
    if (dictOff == 0U) return out;
    std::vector<DictEntry> tables;
    if (!ParseCgfxDict(d, dictOff, tables)) return out;
    std::vector<DictEntry> curves;
    for (const auto& table : tables) {
        if (table.DataOffset == 0U || !CheckRange(d.size(), table.DataOffset, 0x20U)) continue;
        const size_t sub = ReadRelPtr(d, table.DataOffset + 0x1CU);
        if (sub == 0U || !ParseCgfxDict(d, sub, curves)) continue;
        for (const auto& curve : curves) {
            if (curve.DataOffset == 0U || !CheckRange(d.size(), curve.DataOffset, 12U)) continue;
            const bool isAbs = (ReadLe32(d, curve.DataOffset + 8U) & 1U) != 0U;
            out.emplace(std::make_pair(table.Name, curve.Name), isAbs);
        }
    }
    return out;
}

void SetReg(RegMap& regs, uint32_t reg, uint32_t val) {
    for (auto& kv : regs) {
        if (kv.first == reg) {
            kv.second = val;
            return;
        }
    }
    regs.emplace_back(reg, val);
}

void SortRegs(RegMap& regs) {
    std::sort(regs.begin(), regs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
}

uint64_t HashRegMap(const RegMap& regs) noexcept {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](uint32_t v) {
        for (unsigned shift = 0U; shift < 32U; shift += 8U) {
            h ^= (v >> shift) & 0xFFU;
            h *= 1099511628211ULL;
        }
    };
    for (const auto& [reg, val] : regs) {
        mix(reg);
        mix(val);
    }
    return h;
}

RegMap MakeBlankTev(uint32_t texMask) {
    RegMap regs;
    regs.reserve(32U);
    regs.emplace_back(0x080U, texMask);
    regs.emplace_back(0x0E0U, 0U);
    for (uint32_t base : kStageBases) {
        regs.emplace_back(base + 0U, 0x0FFF0FFFU);
        regs.emplace_back(base + 1U, 0U);
        regs.emplace_back(base + 2U, 0U);
        regs.emplace_back(base + 4U, 0U);
    }
    return regs;
}

bool ExtractCgfxMaterial(std::span<const uint8_t> d, size_t mtob, const LutAbsMap& lutAbs,
                         RegMap& outRegs, bool& outIsLit) {
    outRegs.clear();
    outIsLit = false;
    if (!CheckRange(d.size(), mtob, kMtobFragShaderOffset + 4U) ||
        std::memcmp(d.data() + mtob + 4U, "MTOB", 4U) != 0) {
        return false;
    }
    const uint32_t flags = ReadLe32(d, mtob + kMtobFlagsOffset);
    const size_t fs = ReadRelPtr(d, mtob + kMtobFragShaderOffset);
    if (fs == 0U || !CheckRange(d.size(), fs, kFsTailOffset + 0x20U)) {
        return false;
    }
    outRegs.reserve(36U);
    for (size_t stage = 0U; stage < kStageBases.size(); ++stage) {
        const uint32_t base = kStageBases[stage];
        const size_t at = fs + kFsStagesOffset + stage * kFsStageSize;
        if (!CheckRange(d.size(), at, 28U)) return false;
        const uint32_t source = ReadLe32(d, at + 4U);
        const uint32_t header = ReadLe32(d, at + 8U);
        const uint32_t operand = ReadLe32(d, at + 12U);
        const uint32_t combine = ReadLe32(d, at + 16U);
        const uint32_t scale = ReadLe32(d, at + 24U);
        if (header != (0x804F0000U | base)) return false;
        outRegs.emplace_back(base + 0U, source);
        outRegs.emplace_back(base + 1U, operand);
        outRegs.emplace_back(base + 2U, combine);
        outRegs.emplace_back(base + 4U, scale);
    }
    const uint32_t h0 = ReadLe32(d, fs + kFsTailOffset + 4U);
    const uint32_t h1 = ReadLe32(d, fs + kFsTailOffset + 12U);
    const uint32_t h2 = ReadLe32(d, fs + kFsTailOffset + 20U);
    const uint32_t h3 = ReadLe32(d, fs + kFsTailOffset + 28U);
    if (h0 != 0x000F0104U || h1 != 0x000F00FDU || h2 != 0x000200E0U || h3 != 0x000201C3U) {
        return false;
    }
    const uint32_t alpha = ReadLe32(d, fs + kFsTailOffset + 0U);
    const uint32_t buffer = ReadLe32(d, fs + kFsTailOffset + 16U);
    const uint32_t tail6 = ReadLe32(d, fs + kFsTailOffset + 24U);
    outRegs.emplace_back(0x0E0U, buffer & 0xFF00U);

    uint32_t texture = 0U;
    for (uint32_t unit = 0U; unit < 3U; ++unit) {
        if (ReadLe32(d, mtob + kMtobMappersOffset + unit * 4U) != 0U) {
            texture |= (1U << unit);
        }
    }
    uint32_t tcConfig = ReadLe32(d, mtob + kMtobTexCoordOffset);
    if (tcConfig > 5U) tcConfig = 0U;
    static constexpr std::array<std::pair<bool, uint32_t>, 6> kTexCoordConfig = {{
        {false, 0U}, {true, 0U}, {true, 1U}, {true, 2U}, {false, 1U}, {false, 2U},
    }};
    const auto [tex2Coord1, procCoord] = kTexCoordConfig[tcConfig];
    if (tex2Coord1 && (texture & 4U) != 0U) {
        texture |= (1U << 13U);
    }
    if (ReadLe32(d, mtob + kMtobProctexOffset) != 0U) {
        texture |= (1U << 10U) | (procCoord << 8U);
    }
    outRegs.emplace_back(0x080U, texture);
    if ((alpha & 1U) != 0U) {
        outRegs.emplace_back(0x104U, alpha & 0xFF71U);
    }

    outIsLit = (flags & 1U) != 0U;
    if (outIsLit) {
        const uint32_t fsFl = ReadLe32(d, fs + 0x10U);
        const uint32_t envCfg = ReadLe32(d, fs + 0x14U);
        const uint32_t fresnel = ReadLe32(d, fs + 0x18U);
        const uint32_t bumpTex = ReadLe32(d, fs + 0x1CU);
        const uint32_t bumpMode = ReadLe32(d, fs + 0x20U);
        const uint32_t recalc = ReadLe32(d, fs + 0x24U);
        const uint32_t notRecalc = (bumpMode != 0U && recalc == 0U) ? 1U : 0U;
        outRegs.emplace_back(0x08FU, 1U);
        outRegs.emplace_back(0x1C2U, 0U);
        outRegs.emplace_back(0x1C3U, ((fresnel & 3U) << 2U) | ((envCfg & 0xFU) << 4U) |
                                         ((bumpTex & 3U) << 22U) | ((bumpMode & 3U) << 28U) |
                                         (notRecalc << 30U) | (tail6 & 0xFF00U));
        outRegs.emplace_back(0x149U, 1U | (((fsFl >> 3U) & 1U) << 2U) | (((fsFl >> 4U) & 1U) << 3U));

        uint32_t config1 = 0xFF00FFFFU;
        uint32_t regAbs = 0U;
        uint32_t regInp = 0U;
        uint32_t regScl = 0U;
        const size_t lutP = ReadRelPtr(d, fs + 0x28U);
        static constexpr std::array<std::pair<uint32_t, uint32_t>, 6> kLutSlots = {{
            {6U, 20U}, {5U, 21U}, {4U, 22U}, {0U, 16U}, {1U, 17U}, {3U, 19U},
        }};
        for (size_t slotIdx = 0U; slotIdx < kLutSlots.size(); ++slotIdx) {
            const auto [picaSlot, disableBit] = kLutSlots[slotIdx];
            const bool slotAllowed = (slotIdx == 3U)   ? ((fsFl & 2U) != 0U)
                                     : (slotIdx == 5U) ? (fresnel != 0U)
                                                       : ((fsFl & 4U) != 0U);
            const size_t sp = (lutP != 0U && slotAllowed) ? ReadRelPtr(d, lutP + slotIdx * 4U) : 0U;
            if (sp == 0U || !CheckRange(d.size(), sp, 0x18U)) {
                config1 |= (1U << disableBit);
                continue;
            }
            const uint32_t inp = ReadLe32(d, sp + 0U);
            const uint32_t scl = ReadLe32(d, sp + 4U);
            const std::string tname = ReadCStringPtr(d, sp + 0x10U);
            const std::string cname = ReadCStringPtr(d, sp + 0x14U);
            const auto found = lutAbs.find({tname, cname});
            const bool isAbs = found != lutAbs.end() && found->second;
            const uint32_t shift = picaSlot * 4U;
            regInp |= (inp & 7U) << shift;
            regScl |= (scl & 7U) << shift;
            if (!isAbs) {
                regAbs |= (1U << (shift + 1U));
            }
        }
        outRegs.emplace_back(0x1C4U, config1);
        outRegs.emplace_back(0x1D0U, regAbs);
        outRegs.emplace_back(0x1D1U, regInp);
        outRegs.emplace_back(0x1D2U, regScl);
    }
    SortRegs(outRegs);
    return true;
}

bool ContainsAscii4(std::span<const uint8_t> data, const char tag[4]) noexcept {
    if (data.size() < 4U) return false;
    const uint8_t* p = data.data();
    const uint8_t* const limit = p + (data.size() - 3U);
    const int first = static_cast<unsigned char>(tag[0]);
    while (p < limit) {
        const void* hit = std::memchr(p, first, static_cast<size_t>(limit - p));
        if (hit == nullptr) return false;
        p = static_cast<const uint8_t*>(hit);
        if (std::memcmp(p, tag, 4U) == 0) {
            return true;
        }
        ++p;
    }
    return false;
}

bool ParseNarcBlobs(std::span<const uint8_t> data, std::vector<std::span<const uint8_t>>& outBlobs) {
    outBlobs.clear();
    if (data.size() < 0x10U || std::memcmp(data.data(), "NARC", 4U) != 0) return false;
    const size_t btafOff = ReadLe16(data, 0x0CU);
    if (!CheckRange(data.size(), btafOff, 12U) || std::memcmp(data.data() + btafOff, "BTAF", 4U) != 0) {
        return false;
    }
    const uint32_t btafSize = ReadLe32(data, btafOff + 4U);
    const uint16_t fileCount = ReadLe16(data, btafOff + 8U);
    if (btafSize < 12U || !CheckRange(data.size(), btafOff, btafSize)) return false;
    if (12U + static_cast<size_t>(fileCount) * 8U > btafSize) return false;

    const size_t btnfOff = btafOff + btafSize;
    if (!CheckRange(data.size(), btnfOff, 8U) || std::memcmp(data.data() + btnfOff, "BTNF", 4U) != 0) {
        return false;
    }
    const uint32_t btnfSize = ReadLe32(data, btnfOff + 4U);
    if (btnfSize < 8U || !CheckRange(data.size(), btnfOff, btnfSize)) return false;

    const size_t gmifOff = btnfOff + btnfSize;
    if (!CheckRange(data.size(), gmifOff, 8U) || std::memcmp(data.data() + gmifOff, "GMIF", 4U) != 0) {
        return false;
    }
    const size_t dataBase = gmifOff + 8U;
    outBlobs.reserve(fileCount);
    for (uint16_t i = 0U; i < fileCount; ++i) {
        const uint32_t start = ReadLe32(data, btafOff + 12U + static_cast<size_t>(i) * 8U);
        const uint32_t end = ReadLe32(data, btafOff + 16U + static_cast<size_t>(i) * 8U);
        if (end < start || !CheckRange(data.size(), dataBase + start, end - start)) continue;
        outBlobs.push_back(data.subspan(dataBase + start, end - start));
    }
    return true;
}

bool EndsWithAsciiInsensitiveUtf16Le(std::span<const uint8_t> nameBytes,
                                     std::string_view suffix) noexcept {
    const size_t suffixBytes = suffix.size() * 2U;
    if (nameBytes.size() < suffixBytes || (nameBytes.size() & 1U) != 0U) return false;
    const size_t base = nameBytes.size() - suffixBytes;
    for (size_t i = 0U; i < suffix.size(); ++i) {
        uint16_t ch = ReadLe16(nameBytes, base + i * 2U);
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<uint16_t>(ch + ('a' - 'A'));
        if (ch != static_cast<uint16_t>(static_cast<unsigned char>(suffix[i]))) return false;
    }
    return true;
}

bool ParseSarcBlobs(std::span<const uint8_t> data, std::vector<std::span<const uint8_t>>& outBlobs) {
    outBlobs.clear();
    if (data.size() < 0x14U || std::memcmp(data.data(), "SARC", 4U) != 0) return false;
    const bool little = data[6U] == 0xFFU && data[7U] == 0xFEU;
    const bool big = data[6U] == 0xFEU && data[7U] == 0xFFU;
    if (!little && !big) return false;
    const auto u16 = [&](size_t at) -> uint16_t {
        if (little) return ReadLe16(data, at);
        return static_cast<uint16_t>((static_cast<uint16_t>(data[at]) << 8U) | data[at + 1U]);
    };
    const auto u32 = [&](size_t at) -> uint32_t {
        if (little) return ReadLe32(data, at);
        return (static_cast<uint32_t>(data[at]) << 24U) | (static_cast<uint32_t>(data[at + 1U]) << 16U) |
               (static_cast<uint32_t>(data[at + 2U]) << 8U) | static_cast<uint32_t>(data[at + 3U]);
    };
    const size_t headerLen = u16(4U);
    const size_t dataBase = u32(12U);
    if (!CheckRange(data.size(), headerLen, 12U) || std::memcmp(data.data() + headerLen, "SFAT", 4U) != 0) {
        return false;
    }
    const size_t sfatHeaderLen = u16(headerLen + 4U);
    const size_t nodeCount = u16(headerLen + 6U);
    if (sfatHeaderLen < 12U || !CheckRange(data.size(), headerLen + sfatHeaderLen, nodeCount * 16U)) {
        return false;
    }
    outBlobs.reserve(nodeCount);
    for (size_t i = 0U; i < nodeCount; ++i) {
        const size_t node = headerLen + sfatHeaderLen + i * 16U;
        const uint32_t start = u32(node + 8U);
        const uint32_t end = u32(node + 12U);
        if (end < start || !CheckRange(data.size(), dataBase + start, end - start)) continue;
        outBlobs.push_back(data.subspan(dataBase + start, end - start));
    }
    return true;
}

bool HasPrecompileExtUtf16Le(std::span<const uint8_t> nameBytes) noexcept {
    return EndsWithAsciiInsensitiveUtf16Le(nameBytes, ".szs") ||
           EndsWithAsciiInsensitiveUtf16Le(nameBytes, ".sarc") ||
           EndsWithAsciiInsensitiveUtf16Le(nameBytes, ".bsm") ||
           EndsWithAsciiInsensitiveUtf16Le(nameBytes, ".shbin") ||
           EndsWithAsciiInsensitiveUtf16Le(nameBytes, ".bcsdr") ||
           EndsWithAsciiInsensitiveUtf16Le(nameBytes, ".bcres") ||
           EndsWithAsciiInsensitiveUtf16Le(nameBytes, ".bcmdl") ||
           EndsWithAsciiInsensitiveUtf16Le(nameBytes, ".bch") ||
           EndsWithAsciiInsensitiveUtf16Le(nameBytes, ".arc") ||
           EndsWithAsciiInsensitiveUtf16Le(nameBytes, ".bshdat") ||
           EndsWithAsciiInsensitiveUtf16Le(nameBytes, ".gar") ||
           EndsWithAsciiInsensitiveUtf16Le(nameBytes, ".lzs") ||
           EndsWithAsciiInsensitiveUtf16Le(nameBytes, ".zsi") ||
           EndsWithAsciiInsensitiveUtf16Le(nameBytes, ".cmb");
}

bool HasPrecompileExtPath(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    for (char& c : ext) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
    }
    return ext == ".szs" || ext == ".sarc" || ext == ".bsm" || ext == ".shbin" ||
           ext == ".bcsdr" || ext == ".bcres" || ext == ".bcmdl" ||
           ext == ".bch" || ext == ".arc" || ext == ".bshdat" ||
           ext == ".gar" || ext == ".lzs" || ext == ".zsi" || ext == ".cmb";
}

struct RomfsSzsExtent {
    uint64_t FileOffset = 0U;
    uint64_t Size = 0U;
};

bool CollectIvfcSzsExtents(std::ifstream& img, std::vector<RomfsSzsExtent>& outExtents) {
    outExtents.clear();
    std::array<uint8_t, 0x60> head{};
    img.seekg(0);
    if (!img.read(reinterpret_cast<char*>(head.data()), static_cast<std::streamsize>(head.size()))) {
        return false;
    }
    if (std::memcmp(head.data(), "IVFC", 4U) != 0) return false;
    const uint32_t mhs = ReadLe32(head, 0x08U);
    const uint32_t bb = ReadLe32(head, 0x4CU);
    if (bb >= 31U) return false;
    const uint64_t blockMask = (uint64_t{1} << bb) - 1U;
    const uint64_t l3 = (0x60ULL + mhs + blockMask) & ~blockMask;

    std::array<uint8_t, 40> l3Header{};
    img.seekg(static_cast<std::streamoff>(l3));
    if (!img.read(reinterpret_cast<char*>(l3Header.data()), static_cast<std::streamsize>(l3Header.size()))) {
        return false;
    }
    const uint32_t dmo = ReadLe32(l3Header, 12U);
    const uint32_t dml = ReadLe32(l3Header, 16U);
    const uint32_t fmo = ReadLe32(l3Header, 28U);
    const uint32_t fml = ReadLe32(l3Header, 32U);
    const uint32_t fdo = ReadLe32(l3Header, 36U);
    if (dml > (32U << 20) || fml > (32U << 20)) return false;

    std::vector<uint8_t> dirmeta(dml);
    img.seekg(static_cast<std::streamoff>(l3 + dmo));
    if (!img.read(reinterpret_cast<char*>(dirmeta.data()), static_cast<std::streamsize>(dirmeta.size()))) {
        return false;
    }
    std::vector<uint8_t> filemeta(fml);
    img.seekg(static_cast<std::streamoff>(l3 + fmo));
    if (!img.read(reinterpret_cast<char*>(filemeta.data()), static_cast<std::streamsize>(filemeta.size()))) {
        return false;
    }

    std::vector<uint32_t> dirStack;
    dirStack.push_back(0U);
    size_t visitedDirs = 0U;
    while (!dirStack.empty() && visitedDirs < 65536U) {
        const uint32_t doff = dirStack.back();
        dirStack.pop_back();
        ++visitedDirs;
        if (!CheckRange(dirmeta.size(), doff, 24U)) continue;
        const uint32_t child = ReadLe32(dirmeta, doff + 8U);
        const uint32_t firstFile = ReadLe32(dirmeta, doff + 12U);

        uint32_t f = firstFile;
        size_t visitedFiles = 0U;
        while (f != 0xFFFFFFFFU && visitedFiles < 65536U) {
            ++visitedFiles;
            if (!CheckRange(filemeta.size(), f, 32U)) break;
            const uint32_t fsib = ReadLe32(filemeta, f + 4U);
            const uint64_t dofs = ReadLe64(filemeta, f + 8U);
            const uint64_t fsize = ReadLe64(filemeta, f + 16U);
            const uint32_t fnl = ReadLe32(filemeta, f + 28U);
            if (CheckRange(filemeta.size(), f + 32U, fnl) &&
                HasPrecompileExtUtf16Le(std::span<const uint8_t>(filemeta).subspan(f + 32U, fnl))) {
                outExtents.push_back({l3 + fdo + dofs, fsize});
            }
            f = fsib;
        }
        uint32_t c = child;
        size_t siblingCount = 0U;
        while (c != 0xFFFFFFFFU && siblingCount < 65536U) {
            ++siblingCount;
            dirStack.push_back(c);
            if (!CheckRange(dirmeta.size(), c, 8U)) break;
            c = ReadLe32(dirmeta, c + 4U);
        }
    }
    // Sort by physical offset in romfs.bin for sequential SD-card reads.
    std::sort(outExtents.begin(), outExtents.end(),
              [](const RomfsSzsExtent& a, const RomfsSzsExtent& b) { return a.FileOffset < b.FileOffset; });
    return true;
}

Sm3dlPicaDrawPacket BaseFragmentPacket() {
    Sm3dlPicaDrawPacket packet;
    packet.VertexShader.ProgramWordCount = 1U;
    packet.Registers[0x04FU] = 1U;
    packet.Registers[0x050U] = 0x03020100U;
    packet.Registers[0x080U] = 1U;
    packet.Registers[0x103U] = 0x00000F01U;
    for (const uint32_t stage : kStageBases) {
        packet.Registers[stage + 0U] = 0x000F000FU;
        packet.Registers[stage + 3U] = 0xFFFFFFFFU;
    }
    return packet;
}

Sm3dlPicaDecodedDrawState BaseFragmentState() {
    Sm3dlPicaDecodedDrawState state;
    state.ShaderInterface.OutputMask = 1U;
    state.VertexInput.AttributeCount = 1U;
    state.VertexInput.Attributes[0].Format = Sm3dlPicaVertexFormat::Float;
    state.VertexInput.Attributes[0].ComponentCount = 3U;
    state.VertexInput.Loaders[0].ByteStride = 12U;
    state.VertexInput.Loaders[0].ComponentCount = 1U;
    state.VertexInput.VertexCount = 3U;
    state.Framebuffer.Width = 240U;
    state.Framebuffer.Height = 400U;
    state.OutputMerger.ColorWriteMask = 0x0FU;
    state.Viewport.ZBuffering = true;
    state.Viewport.DepthRange = -1.0F;
    state.Viewport.NearPlane = 0.0F;
    return state;
}

struct RegBucket {
    RegMap Regs;
    uint32_t Weight = 0U;
    bool EmitExplicitDepth = true;
};

class UniqueRegCollector {
  public:
    void Add(RegMap regs, uint32_t weight, bool emitExplicitDepth = true) {
        SortRegs(regs);
        const uint64_t h = HashRegMap(regs);
        auto& bucket = mBuckets[h];
        for (size_t idx : bucket) {
            if (mItems[idx].Regs == regs) {
                mItems[idx].Weight += weight;
                mItems[idx].EmitExplicitDepth = mItems[idx].EmitExplicitDepth || emitExplicitDepth;
                return;
            }
        }
        const size_t next = mItems.size();
        mItems.push_back({std::move(regs), weight, emitExplicitDepth});
        bucket.push_back(next);
    }

    const std::vector<RegBucket>& Items() const noexcept { return mItems; }

  private:
    std::vector<RegBucket> mItems;
    std::unordered_map<uint64_t, std::vector<size_t>> mBuckets;
};

struct DeferredBchMaterial {
    RegMap Regs;
    uint32_t Weight = 0U;
    bool UsesLight = false;
    bool HasMetadata = false;
    bool LightEnabled = false;
    uint32_t Reg1D2 = 0U;
    std::array<std::pair<std::string, std::string>, 6> LutRefs{};
};

std::string ReadBchStringAt(std::span<const uint8_t> blob, size_t strOff, size_t strLen, uint32_t relOff) {
    if (strLen == 0U || relOff >= strLen || !CheckRange(blob.size(), strOff, strLen)) {
        return {};
    }
    const size_t start = strOff + relOff;
    const size_t limit = std::min(strOff + strLen, start + 256U);
    size_t end = start;
    while (end < limit && blob[end] != 0U) {
        ++end;
    }
    return std::string(reinterpret_cast<const char*>(blob.data() + start), end - start);
}

void ParseBchLutsAndLights(std::span<const uint8_t> blob,
                           LutAbsMap& outLutAbs,
                           bool& outHasPointLight,
                           bool& outHasMultiLight) {
    if (blob.size() < 0x38U || std::memcmp(blob.data(), "BCH\0", 4U) != 0) return;
    const uint32_t mainOff = ReadLe32(blob, 0x08U);
    const uint32_t strOff = ReadLe32(blob, 0x0CU);
    const uint32_t mainLen = ReadLe32(blob, 0x20U);
    const uint32_t strLen = ReadLe32(blob, 0x24U);
    if (mainLen < 0x48U || !CheckRange(blob.size(), mainOff, mainLen)) return;

    // BCH ContentHeader entry [4] = H3DLUT table (ptr, count, patriciaPtr).
    const uint32_t lutTblPtr = ReadLe32(blob, static_cast<size_t>(mainOff) + 48U);
    const uint32_t lutTblCnt = ReadLe32(blob, static_cast<size_t>(mainOff) + 52U);
    if (lutTblCnt > 0U && lutTblCnt <= 64U && strLen > 0U && CheckRange(blob.size(), strOff, strLen) &&
        CheckRange(mainLen, lutTblPtr, static_cast<size_t>(lutTblCnt) * 4U)) {
        for (uint32_t i = 0U; i < lutTblCnt; ++i) {
            const uint32_t lutRel = ReadLe32(blob, static_cast<size_t>(mainOff) + lutTblPtr + i * 4U);
            if (!CheckRange(mainLen, lutRel, 16U)) continue;
            const size_t lutBase = static_cast<size_t>(mainOff) + lutRel;
            const uint32_t samplersPtr = ReadLe32(blob, lutBase + 0U);
            const uint32_t samplersCnt = ReadLe32(blob, lutBase + 4U);
            const uint32_t tableNameOff = ReadLe32(blob, lutBase + 12U);
            const std::string resolvedTableName = ReadBchStringAt(blob, strOff, strLen, tableNameOff);
            if (resolvedTableName.empty() || samplersCnt == 0U || samplersCnt > 512U ||
                !CheckRange(mainLen, samplersPtr, static_cast<size_t>(samplersCnt) * 16U)) {
                continue;
            }
            for (uint32_t s = 0U; s < samplersCnt; ++s) {
                const size_t sBase = static_cast<size_t>(mainOff) + samplersPtr + static_cast<size_t>(s) * 16U;
                const uint32_t flags = ReadLe32(blob, sBase + 0U);
                const uint32_t samplerNameOff = ReadLe32(blob, sBase + 12U);
                const std::string samplerName = ReadBchStringAt(blob, strOff, strLen, samplerNameOff);
                if (!samplerName.empty()) {
                    outLutAbs[{resolvedTableName, samplerName}] = (flags & 1U) != 0U;
                }
            }
        }
    }

    // BCH ContentHeader entry [5] = H3DLight table (ptr, count, patriciaPtr).
    const uint32_t lightTblPtr = ReadLe32(blob, static_cast<size_t>(mainOff) + 60U);
    const uint32_t lightTblCnt = ReadLe32(blob, static_cast<size_t>(mainOff) + 64U);
    if (lightTblCnt > 0U && lightTblCnt <= 64U &&
        CheckRange(mainLen, lightTblPtr, static_cast<size_t>(lightTblCnt) * 4U)) {
        if (lightTblCnt >= 2U) {
            outHasMultiLight = true;
        }
        for (uint32_t i = 0U; i < lightTblCnt; ++i) {
            const uint32_t lightRel = ReadLe32(blob, static_cast<size_t>(mainOff) + lightTblPtr + i * 4U);
            if (!CheckRange(mainLen, lightRel, 0x30U)) continue;
            const uint32_t lightHeader = ReadLe32(blob, static_cast<size_t>(mainOff) + lightRel + 0x28U);
            const uint32_t lightFlags = lightHeader & 0xFFU;
            const uint32_t lightType = (lightHeader >> 16U) & 0xFFU;
            // H3DLight: type 2 = FragmentPoint, flags bit 3 = DistanceAttenuation.
            if (lightType == 2U || (lightFlags & 0x08U) != 0U) {
                outHasPointLight = true;
            }
        }
    }
}

void FinalizeBchMaterial(const DeferredBchMaterial& mat,
                         const LutAbsMap& lutAbs,
                         bool hasPointLight,
                         bool hasMultiLight,
                         UniqueRegCollector& fragRegs) {
    RegMap regs = mat.Regs;
    if (mat.UsesLight && mat.HasMetadata && mat.LightEnabled && !lutAbs.empty()) {
        static constexpr std::array<uint32_t, 6> kBchLutPicaSlots = {0U, 1U, 3U, 4U, 5U, 6U};
        uint32_t reg1D0 = 0U;
        for (const auto& [k, v] : regs) {
            if (k == 0x1D0U) {
                reg1D0 = v;
                break;
            }
        }
        bool changed = false;
        for (size_t i = 0U; i < kBchLutPicaSlots.size(); ++i) {
            if (mat.LutRefs[i].first.empty() || mat.LutRefs[i].second.empty()) continue;
            const auto found = lutAbs.find(mat.LutRefs[i]);
            if (found != lutAbs.end() && found->second) {
                const uint32_t absBit = 1U << (kBchLutPicaSlots[i] * 4U + 1U);
                if ((reg1D0 & absBit) != 0U) {
                    reg1D0 &= ~absBit;
                    changed = true;
                }
            }
        }
        if (changed) {
            SetReg(regs, 0x1D0U, reg1D0);
            SortRegs(regs);
        }
    }

    auto emitWithScale = [&](const RegMap& baseRegs, uint32_t w, bool includeFade, bool emitDepth) {
        fragRegs.Add(baseRegs, w, emitDepth);
        auto addScaleVariant = [&](const RegMap& r) {
            if (mat.UsesLight && mat.HasMetadata && mat.LightEnabled && mat.Reg1D2 != 0U) {
                RegMap unitScaleRegs = r;
                SetReg(unitScaleRegs, 0x1D2U, 0U);
                SortRegs(unitScaleRegs);
                fragRegs.Add(std::move(unitScaleRegs), w > 1U ? w - 1U : w, emitDepth);
            }
        };
        addScaleVariant(baseRegs);
        if (includeFade && mat.UsesLight) {
            uint32_t d8Val = 0U;
            uint32_t dAVal = 0U;
            for (const auto& [k, v] : baseRegs) {
                if (k == 0x0D8U) d8Val = v;
                else if (k == 0x0DAU) dAVal = v;
            }
            if (((d8Val >> 16U) & 0xFU) == 0xFU && ((dAVal >> 16U) & 0xFU) == 0U) {
                RegMap fadeAlphaRegs = baseRegs;
                SetReg(fadeAlphaRegs, 0x0D8U, (d8Val & ~0x000F0000U) | 0x000E0000U);
                SortRegs(fadeAlphaRegs);
                fragRegs.Add(fadeAlphaRegs, w > 1U ? w - 1U : w, emitDepth);
                addScaleVariant(fadeAlphaRegs);
            }
        }
    };

    const uint32_t primaryWeight = mat.Weight > 0U ? mat.Weight + 1U : 0U;
    emitWithScale(regs, primaryWeight, true, true);

    // When BCH LightSet assets in the title declare attenuated point lights
    // alongside directional scene lights, emit the matching runtime light-slot
    // combinations (1 point+atten, point+atten + directional, and 2 point+atten).
    if (mat.UsesLight && hasPointLight) {
        uint32_t reg1C4 = 0xFFFFFFFFU;
        bool lightOn = false;
        for (const auto& [k, v] : regs) {
            if (k == 0x1C4U) reg1C4 = v;
            else if (k == 0x08FU && (v & 1U) != 0U) lightOn = true;
        }
        if (lightOn) {
            const uint32_t altWeight = mat.Weight > 0U ? mat.Weight : 0U;
            // 1. Single point light with distance attenuation (L0: PT+ATT).
            {
                RegMap pt1 = regs;
                SetReg(pt1, 0x149U, 0U);
                SetReg(pt1, 0x1C2U, 0U);
                SetReg(pt1, 0x1C4U, reg1C4 & ~(1U << 24U));
                SetReg(pt1, 0x1D9U, 0x76543210U);
                SortRegs(pt1);
                emitWithScale(pt1, altWeight, false, false);
            }
            // 2. Point light (L0: PT+ATT) + directional light (L1: DIR).
            {
                RegMap ptDir = regs;
                SetReg(ptDir, 0x149U, 0U);
                SetReg(ptDir, 0x159U, 1U);
                SetReg(ptDir, 0x1C2U, 1U);
                SetReg(ptDir, 0x1C4U, (reg1C4 & ~(1U << 24U)) | (1U << 25U));
                SetReg(ptDir, 0x1D9U, 0x76543210U);
                SortRegs(ptDir);
                emitWithScale(ptDir, altWeight, false, true);
            }
            // 3. Two point lights with distance attenuation (L0, L1: PT+ATT).
            if (hasMultiLight) {
                {
                    RegMap pt2 = regs;
                    SetReg(pt2, 0x149U, 0U);
                    SetReg(pt2, 0x159U, 0U);
                    SetReg(pt2, 0x1C2U, 1U);
                    SetReg(pt2, 0x1C4U, reg1C4 & ~((1U << 24U) | (1U << 25U)));
                    SetReg(pt2, 0x1D9U, 0x76543210U);
                    SortRegs(pt2);
                    emitWithScale(pt2, altWeight, false, false);
                }
                // 4. Two point lights (L0, L1: PT+ATT) + directional light (L2: DIR).
                {
                    RegMap pt2Dir = regs;
                    SetReg(pt2Dir, 0x149U, 0U);
                    SetReg(pt2Dir, 0x159U, 0U);
                    SetReg(pt2Dir, 0x169U, 1U);
                    SetReg(pt2Dir, 0x1C2U, 2U);
                    SetReg(pt2Dir, 0x1C4U,
                           (reg1C4 & ~((1U << 24U) | (1U << 25U))) | (1U << 26U));
                    SetReg(pt2Dir, 0x1D9U, 0x76543210U);
                    SortRegs(pt2Dir);
                    emitWithScale(pt2Dir, altWeight, false, false);
                }
                // 5. Three point lights with distance attenuation (L0, L1, L2: PT+ATT).
                {
                    RegMap pt3 = regs;
                    SetReg(pt3, 0x149U, 0U);
                    SetReg(pt3, 0x159U, 0U);
                    SetReg(pt3, 0x169U, 0U);
                    SetReg(pt3, 0x1C2U, 2U);
                    SetReg(pt3, 0x1C4U, reg1C4 & ~((1U << 24U) | (1U << 25U) | (1U << 26U)));
                    SetReg(pt3, 0x1D9U, 0x76543210U);
                    SortRegs(pt3);
                    emitWithScale(pt3, altWeight, false, false);
                }
            }
        }
    }
}

bool ExtractBchMaterialRegs(std::span<const uint8_t> blob,
                            std::vector<DeferredBchMaterial>& outMaterials,
                            LutAbsMap& outLutAbs,
                            bool& outHasPointLight,
                            bool& outHasMultiLight,
                            std::unordered_set<uint64_t>& seenInArchive,
                            StaticPrecompileExtractionStats& stats) {
    // Nintendo H3D/BCH binary container (magic "BCH\0", header >= 0x38 bytes).
    if (blob.size() < 0x38U || std::memcmp(blob.data(), "BCH\0", 4U) != 0) return false;
    ParseBchLutsAndLights(blob, outLutAbs, outHasPointLight, outHasMultiLight);
    const uint32_t mainOff = ReadLe32(blob, 0x08U);
    const uint32_t strOff = ReadLe32(blob, 0x0CU);
    const uint32_t gpuOff = ReadLe32(blob, 0x10U);
    const uint32_t mainLen = ReadLe32(blob, 0x20U);
    const uint32_t strLen = ReadLe32(blob, 0x24U);
    const uint32_t gpuLen = ReadLe32(blob, 0x28U);
    if (gpuLen < 8U || (gpuLen & 3U) != 0U || !CheckRange(blob.size(), gpuOff, gpuLen)) return false;

    bool extractedAny = false;

    struct BchLightOverride {
        bool HasMetadata = false;
        bool LightEnabled = false;
        uint32_t Reg1C3 = 0U;
        uint32_t Reg1C4 = 0xFFFFFFFFU;
        uint32_t Reg1D0 = 0U;
        uint32_t Reg1D1 = 0U;
        uint32_t Reg1D2 = 0U;
        uint32_t ExtraTexMask = 0U;
        std::array<std::pair<std::string, std::string>, 6> LutRefs{};
    };

    auto applyMaskedWrite = [](RegMap& map, uint32_t reg, uint32_t val, uint32_t byteMask) {
        uint32_t mask = 0U;
        if ((byteMask & 1U) != 0U) mask |= 0x000000FFU;
        if ((byteMask & 2U) != 0U) mask |= 0x0000FF00U;
        if ((byteMask & 4U) != 0U) mask |= 0x00FF0000U;
        if ((byteMask & 8U) != 0U) mask |= 0xFF000000U;
        if (mask == 0U) return;
        for (auto& [k, v] : map) {
            if (k == reg) {
                v = (v & ~mask) | (val & mask);
                return;
            }
        }
        map.emplace_back(reg, val & mask);
    };

    auto emitMaterial = [&](const RegMap& cur, const BchLightOverride& lightMeta) {
        uint32_t texMask = lightMeta.ExtraTexMask;
        bool usesLight = false;
        for (const auto& [reg, val] : cur) {
            if (reg == 0x080U) {
                texMask |= val;
                continue;
            }
            for (uint32_t base : kStageBases) {
                if (reg == base) {
                    for (unsigned shift : {0U, 4U, 8U, 16U, 20U, 24U}) {
                        const uint32_t src = (val >> shift) & 0xFU;
                        if (src == 1U || src == 2U) usesLight = true;
                        else if (src == 3U) texMask |= 1U;
                        else if (src == 4U) texMask |= 2U;
                        else if (src == 5U) texMask |= 4U;
                        else if (src == 6U) texMask |= (1U << 10U);
                    }
                    break;
                }
            }
        }
        RegMap regs = MakeBlankTev(texMask);
        bool hasExplicitLightRegs = false;
        for (const auto& [reg, val] : cur) {
            if (reg == 0x0E0U) {
                SetReg(regs, 0x0E0U, val & 0xFF07U);
            } else if (reg == 0x104U) {
                if ((val & 1U) != 0U) SetReg(regs, 0x104U, val & 0xFF71U);
            } else if (reg == 0x080U) {
                SetReg(regs, 0x080U, val | texMask);
            } else if (reg == 0x08FU || reg == 0x149U || (reg >= 0x1C2U && reg <= 0x1C4U) ||
                       (reg >= 0x1D0U && reg <= 0x1D2U)) {
                hasExplicitLightRegs = true;
                SetReg(regs, reg, val);
            } else {
                for (uint32_t base : kStageBases) {
                    if (reg == base || reg == base + 1U || reg == base + 2U || reg == base + 4U) {
                        SetReg(regs, reg, val);
                        break;
                    }
                }
            }
        }
        if (usesLight && !hasExplicitLightRegs) {
            if (lightMeta.HasMetadata) {
                if (lightMeta.LightEnabled) {
                    SetReg(regs, 0x08FU, 1U);
                    SetReg(regs, 0x149U, 1U);
                    SetReg(regs, 0x1C2U, 0U);
                    SetReg(regs, 0x1C3U, lightMeta.Reg1C3);
                    SetReg(regs, 0x1C4U, lightMeta.Reg1C4);
                    SetReg(regs, 0x1D0U, lightMeta.Reg1D0);
                    SetReg(regs, 0x1D1U, lightMeta.Reg1D1);
                    SetReg(regs, 0x1D2U, lightMeta.Reg1D2);
                }
            } else {
                SetReg(regs, 0x08FU, 1U);
                SetReg(regs, 0x149U, 1U);
                SetReg(regs, 0x1C2U, 0U);
                SetReg(regs, 0x1C3U, 0U);
                SetReg(regs, 0x1C4U, 0xFF7EFFFFU);
                SetReg(regs, 0x1D0U, 0U);
                SetReg(regs, 0x1D1U, 0U);
                SetReg(regs, 0x1D2U, 0U);
            }
        }
        SortRegs(regs);
        ++stats.MaterialsScanned;
        extractedAny = true;
        const uint64_t archiveHash = HashRegMap(regs);
        const uint32_t weight = seenInArchive.insert(archiveHash).second ? 1U : 0U;
        DeferredBchMaterial deferred;
        deferred.Regs = std::move(regs);
        deferred.Weight = weight;
        deferred.UsesLight = usesLight;
        deferred.HasMetadata = lightMeta.HasMetadata;
        deferred.LightEnabled = lightMeta.LightEnabled;
        deferred.Reg1D2 = lightMeta.Reg1D2;
        deferred.LutRefs = lightMeta.LutRefs;
        outMaterials.push_back(std::move(deferred));
    };

    auto scanGpuSlice = [&](size_t sliceByteOff, size_t sliceWordCount, const BchLightOverride& lightMeta) -> bool {
        if (sliceWordCount < 2U || !CheckRange(blob.size(), sliceByteOff, sliceWordCount * 4U)) return false;
        RegMap cur;
        cur.reserve(32U);
        bool hasTev0 = false;
        bool sliceAny = false;
        size_t idx = 0U;
        while (idx + 1U < sliceWordCount) {
            const uint32_t param = ReadLe32(blob, sliceByteOff + idx * 4U);
            const uint32_t hdr = ReadLe32(blob, sliceByteOff + (idx + 1U) * 4U);
            idx += 2U;
            if (hdr == 0U && param == 0U) continue;
            const uint32_t baseReg = hdr & 0xFFFFU;
            const uint32_t byteMask = (hdr >> 16U) & 0xFU;
            const uint32_t extra = (hdr >> 20U) & 0x7FFU;
            const bool consec = ((hdr >> 31U) & 1U) != 0U;
            for (uint32_t k = 0U; k <= extra; ++k) {
                uint32_t val = param;
                if (k > 0U) {
                    if (idx >= sliceWordCount) break;
                    val = ReadLe32(blob, sliceByteOff + idx * 4U);
                    ++idx;
                }
                const uint32_t reg = baseReg + (consec ? k : 0U);
                if (reg == 0x23DU) {
                    if (hasTev0) {
                        emitMaterial(cur, lightMeta);
                        sliceAny = true;
                    }
                    cur.clear();
                    hasTev0 = false;
                } else if (reg == 0x080U || reg == 0x08FU || (reg >= 0x0C0U && reg <= 0x0FFU) ||
                           reg == 0x104U || reg == 0x149U || (reg >= 0x1C2U && reg <= 0x1C4U) ||
                           (reg >= 0x1D0U && reg <= 0x1D2U)) {
                    if (reg == 0x0C0U) hasTev0 = true;
                    applyMaskedWrite(cur, reg, val, byteMask);
                }
            }
            if ((extra & 1U) != 0U && idx < sliceWordCount) {
                ++idx;
            }
        }
        if (hasTev0) {
            emitMaterial(cur, lightMeta);
            sliceAny = true;
        }
        return sliceAny;
    };

    // Primary path: pair each H3DMaterialParams struct in mainHeader (identified by its
    // embedded PICA 0x1D0/0x1D1/0x1D2 LUT command triplet) with its exact GPU command slice.
    bool foundStructuredParams = false;
    if (mainLen >= 0xD4U && CheckRange(blob.size(), mainOff, mainLen)) {
        const size_t scanLimit = static_cast<size_t>(mainLen) - 0xD4U;
        for (size_t pos = 0U; pos <= scanLimit; pos += 4U) {
            const size_t base = static_cast<size_t>(mainOff) + pos;
            if (ReadLe32(blob, base + 0xACU) != 0x000F01D0U ||
                ReadLe32(blob, base + 0xB4U) != 0x000F01D1U ||
                ReadLe32(blob, base + 0xBCU) != 0x000F01D2U) {
                continue;
            }
            const uint32_t matGpuByteOff = ReadLe32(blob, base + 0xC8U);
            const uint32_t matGpuWords = ReadLe32(blob, base + 0xCCU);
            if (matGpuWords < 2U || matGpuWords > (gpuLen / 4U) ||
                matGpuByteOff > gpuLen || static_cast<uint64_t>(matGpuWords) * 4U > gpuLen - matGpuByteOff) {
                continue;
            }
            const uint32_t matFlags = ReadLe32(blob, base + 0x04U);
            const uint32_t fragCtrl = ReadLe32(blob, base + 0xA4U);
            const uint32_t lutFlags = fragCtrl & 0xFFU;
            const uint32_t fresnelSel = (fragCtrl >> 8U) & 3U;
            // H3DMaterialParams: +0xA6 = BumpMode (0=None, 1=AsBump, 2=AsTangent),
            // +0xA7 = BumpTexture (0..2).
            const uint32_t bumpMode = (fragCtrl >> 16U) & 3U;
            const uint32_t bumpTex = (fragCtrl >> 24U) & 3U;

            const uint32_t envCfg = (matFlags >> 28U) & 0xFU;
            BchLightOverride meta;
            meta.HasMetadata = true;
            meta.LightEnabled = (matFlags & 1U) != 0U;
            meta.Reg1C3 = (fresnelSel << 2U) | (envCfg << 4U) | (bumpTex << 22U) | (bumpMode << 28U);
            if ((matFlags & (1U << 17U)) != 0U) meta.Reg1C3 |= (1U << 27U);
            if (bumpMode != 0U && (matFlags & (1U << 16U)) == 0U) meta.Reg1C3 |= (1U << 30U);
            meta.Reg1C4 = 0xFFFFFFFFU;
            if ((lutFlags & 0x01U) != 0U) meta.Reg1C4 &= ~(1U << 16U); // D0
            if ((lutFlags & 0x02U) != 0U) meta.Reg1C4 &= ~(1U << 17U); // D1
            if (fresnelSel != 0U) meta.Reg1C4 &= ~(1U << 19U);         // FR
            if ((lutFlags & 0x40U) != 0U) meta.Reg1C4 &= ~(1U << 20U); // RB
            if ((lutFlags & 0x20U) != 0U) meta.Reg1C4 &= ~(1U << 21U); // RG
            if ((lutFlags & 0x10U) != 0U) meta.Reg1C4 &= ~(1U << 22U); // RR
            meta.Reg1D0 = ReadLe32(blob, base + 0xA8U);
            meta.Reg1D1 = ReadLe32(blob, base + 0xB0U);
            meta.Reg1D2 = ReadLe32(blob, base + 0xB8U);
            if (bumpMode != 0U && bumpTex < 3U) {
                meta.ExtraTexMask = 1U << bumpTex;
            }
            if (strLen > 0U && CheckRange(blob.size(), base, 0x104U)) {
                for (size_t slot = 0U; slot < 6U; ++slot) {
                    const uint32_t tblOff = ReadLe32(blob, base + 0xD4U + slot * 4U);
                    const uint32_t smpOff = ReadLe32(blob, base + 0xECU + slot * 4U);
                    if (tblOff < strLen && smpOff < strLen) {
                        meta.LutRefs[slot] = {
                            ReadBchStringAt(blob, strOff, strLen, tblOff),
                            ReadBchStringAt(blob, strOff, strLen, smpOff),
                        };
                    }
                }
            }
            if (scanGpuSlice(static_cast<size_t>(gpuOff) + matGpuByteOff, matGpuWords, meta)) {
                foundStructuredParams = true;
            }
        }
    }

    // Fallback for BCH variants without structured H3DMaterialParams: scan gpuCommands sequentially.
    if (!foundStructuredParams) {
        BchLightOverride fallbackMeta;
        (void)scanGpuSlice(gpuOff, gpuLen / 4U, fallbackMeta);
    }
    return extractedAny;
}

void CollectNw4fFlytFragmentRegs(UniqueRegCollector& collector) {
    // Standard NW4F (CTR BFLYT) layout TEV combiners used across 3DS UI layouts:
    // stages 0..1 combine tex0/tex1/const0/const1 -> saved to combiner_buffer ->
    // stage 3 loads const3 -> stage 4 interpolates mix(const4, prev, buffer) ->
    // stage 5 modulates by vertex primary_color.
    auto makeFlytTail = [](uint32_t texMask, uint32_t bufMask) {
        RegMap r = MakeBlankTev(texMask);
        SetReg(r, 0x0E0U, bufMask);
        SetReg(r, 0x0D8U, 0x0EFE0EFEU); // stage 3: const3
        SetReg(r, 0x0F0U, 0x0DEF0DEFU); // stage 4: mix(const4, prev, buffer)
        SetReg(r, 0x0F2U, 0x00040004U); // INTERPOLATE (op=4)
        SetReg(r, 0x0F8U, 0x0FF00FF0U); // stage 5: primary * prev
        SetReg(r, 0x0FAU, 0x00010001U); // MODULATE (op=1)
        return r;
    };
    std::vector<RegMap> templates;
    // 1-texture & 2-texture color/alpha combinations seen in NW4F BFLYT panes & fonts.
    {
        // const0.rgb, tex0.a -> const1.rgb * prev, tex1.a * prev
        RegMap r = makeFlytTail(0x3U, 0x2200U);
        SetReg(r, 0x0C0U, 0x0FF30FFEU);
        SetReg(r, 0x0C8U, 0x0FF40FFEU);
        SetReg(r, 0x0CAU, 0x00010001U);
        templates.push_back(std::move(r));
    }
    {
        // tex0.rgb, tex0.a -> const1.rgb * prev, tex1.a * prev
        RegMap r = makeFlytTail(0x3U, 0x2200U);
        SetReg(r, 0x0C0U, 0x0FF30FF3U);
        SetReg(r, 0x0C8U, 0x0FF40FFEU);
        SetReg(r, 0x0CAU, 0x00010001U);
        templates.push_back(std::move(r));
    }
    {
        // tex0.rgb, tex0.a -> tex1.rgb * prev, tex1.a * prev
        RegMap r = makeFlytTail(0x3U, 0x2200U);
        SetReg(r, 0x0C0U, 0x0FF30FF3U);
        SetReg(r, 0x0C8U, 0x0FF40FF4U);
        SetReg(r, 0x0CAU, 0x00010001U);
        templates.push_back(std::move(r));
    }
    {
        // const0.rgb, tex0.a -> mix(prev, const1, tex1.aaa), tex1.a * prev
        RegMap r = makeFlytTail(0x3U, 0x2200U);
        SetReg(r, 0x0C0U, 0x0FF30FFEU);
        SetReg(r, 0x0C8U, 0x0FF404FEU);
        SetReg(r, 0x0C9U, 0x00000200U); // src2 rgb = tex1.aaa
        SetReg(r, 0x0CAU, 0x00010004U); // rgb INTERPOLATE, alpha MODULATE
        templates.push_back(std::move(r));
    }
    {
        // tex0.rgb, tex0.a -> mix(prev, const1, tex1.aaa), tex1.a * prev
        RegMap r = makeFlytTail(0x3U, 0x2200U);
        SetReg(r, 0x0C0U, 0x0FF30FF3U);
        SetReg(r, 0x0C8U, 0x0FF404FEU);
        SetReg(r, 0x0C9U, 0x00000200U); // src2 rgb = tex1.aaa
        SetReg(r, 0x0CAU, 0x00010004U); // rgb INTERPOLATE, alpha MODULATE
        templates.push_back(std::move(r));
    }
    {
        // tex0.rgb, tex0.a -> mix(prev, tex1.rgb, tex1.aaa), tex1.a * prev
        RegMap r = makeFlytTail(0x3U, 0x2200U);
        SetReg(r, 0x0C0U, 0x0FF30FF3U);
        SetReg(r, 0x0C8U, 0x0FF404F4U);
        SetReg(r, 0x0C9U, 0x00000200U); // src2 rgb = tex1.aaa
        SetReg(r, 0x0CAU, 0x00010004U); // rgb INTERPOLATE, alpha MODULATE
        templates.push_back(std::move(r));
    }
    {
        // tex0 premultiplied + tex1 premultiplied add (Lyt glow/outline overlays, alpha add & modulate)
        for (uint32_t cAU : {0x00020008U, 0x00010008U}) {
            RegMap r = makeFlytTail(0x3U, 0x2200U);
            SetReg(r, 0x0C0U, 0x0FF30F33U);
            SetReg(r, 0x0C1U, 0x00000020U); // src1 rgb = tex0.aaa
            SetReg(r, 0x0C2U, 0x00000001U); // rgb modulate, alpha replace
            SetReg(r, 0x0C8U, 0x0FF40F44U);
            SetReg(r, 0x0C9U, 0x00000020U); // src1 rgb = tex1.aaa
            SetReg(r, 0x0CAU, cAU);
            templates.push_back(std::move(r));
        }
    }
    {
        // Signed-add font/shadow contrast at stage 0: (tex0.aaa + const0 - 0.5) * 2
        RegMap r = makeFlytTail(0x1U, 0x1100U);
        SetReg(r, 0x0C0U, 0x0FF30FE3U);
        SetReg(r, 0x0C1U, 0x00000002U); // src0 rgb = tex0.aaa
        SetReg(r, 0x0C2U, 0x00000003U); // rgb ADD_SIGNED (3), alpha REPLACE
        SetReg(r, 0x0C4U, 0x00010001U); // scale 2x
        templates.push_back(std::move(r));
    }
    {
        // Signed-add font/shadow contrast at stage 1: (tex0.aaa + const1 - 0.5) * 2
        RegMap r = makeFlytTail(0x1U, 0x2200U);
        SetReg(r, 0x0C8U, 0x0FE30FE3U);
        SetReg(r, 0x0C9U, 0x00000002U); // src0 rgb = tex0.aaa
        SetReg(r, 0x0CAU, 0x00030003U); // rgb+alpha ADD_SIGNED (3)
        SetReg(r, 0x0CCU, 0x00010001U); // scale 2x
        templates.push_back(std::move(r));
    }
    {
        // Single-texture / solid pane (stage 0 -> buffer -> mix -> * primary)
        for (uint32_t c0 : {0x0FF30FF3U, 0x0FF30FFEU, 0x0FFE0FFEU}) {
            RegMap r = makeFlytTail(c0 == 0x0FFE0FFEU ? 0x0U : 0x1U, 0x1100U);
            SetReg(r, 0x0C0U, c0);
            templates.push_back(std::move(r));
        }
    }
    {
        // NW4F font/shadow mask: const0.rgb, const0.a * tex0.r -> prev.a * primary.a
        RegMap r = MakeBlankTev(0x1U);
        SetReg(r, 0x0C0U, 0x0F3E0FFEU);
        SetReg(r, 0x0C1U, 0x00020000U); // src1 alpha = tex0.r (operand 2)
        SetReg(r, 0x0C2U, 0x00010000U); // rgb REPLACE, alpha MODULATE
        SetReg(r, 0x0C8U, 0x0F0F0FFFU);
        SetReg(r, 0x0CAU, 0x00010000U); // alpha MODULATE
        templates.push_back(std::move(r));
    }
    {
        // Direct primary_fragment_color.rgb + vertex alpha (unlit flat tint)
        RegMap r = MakeBlankTev(0x0U);
        SetReg(r, 0x0C0U, 0x0FF00FF1U);
        templates.push_back(std::move(r));
    }
    {
        // Simple 1-stage 2D quad modulation: primary * tex0 and tex0 * primary
        // (screen captures, dimmed/blurred overlays, untinted UI sprites).
        for (uint32_t c0 : {0x0F300F30U, 0x0F030F03U}) {
            RegMap r = MakeBlankTev(0x1U);
            SetReg(r, 0x0C0U, c0);
            SetReg(r, 0x0C2U, 0x00010001U);
            templates.push_back(std::move(r));
        }
    }
    for (const auto& tmpl : templates) {
        for (uint32_t atVal : {0U, 0x51U, 0x61U, 0x71U}) {
            RegMap r = tmpl;
            if (atVal != 0U) SetReg(r, 0x104U, atVal);
            collector.Add(std::move(r), 8U);
        }
    }
}

void CollectCodeBinFragmentRegs(std::span<const uint8_t> codeBytes,
                                UniqueRegCollector& collector,
                                bool& foundEftTable) {
    foundEftTable = false;
    // 1. Structural table of 28 nw::eft particle combiners (stride 0x28).
    constexpr size_t kEftCount = 28U;
    constexpr size_t kEftStride = 0x28U;
    if (codeBytes.size() >= kEftCount * kEftStride) {
        for (size_t pos = 0U; pos + kEftCount * kEftStride <= codeBytes.size(); pos += 4U) {
            if (ReadLe32(codeBytes, pos + 4U) != 0x804F00C0U ||
                ReadLe32(codeBytes, pos + 28U) != 0x802F00C8U) {
                continue;
            }
            bool allMatch = true;
            for (size_t i = 1U; i < kEftCount; ++i) {
                if (ReadLe32(codeBytes, pos + i * kEftStride + 4U) != 0x804F00C0U ||
                    ReadLe32(codeBytes, pos + i * kEftStride + 28U) != 0x802F00C8U) {
                    allMatch = false;
                    break;
                }
            }
            if (allMatch) {
                foundEftTable = true;
                for (size_t i = 0U; i < kEftCount; ++i) {
                    const size_t at = pos + i * kEftStride;
                    RegMap base = MakeBlankTev(0x7U);
                    SetReg(base, 0x0C0U, ReadLe32(codeBytes, at + 0U));
                    SetReg(base, 0x0C1U, ReadLe32(codeBytes, at + 8U));
                    SetReg(base, 0x0C2U, ReadLe32(codeBytes, at + 12U));
                    SetReg(base, 0x0C4U, ReadLe32(codeBytes, at + 20U));
                    SetReg(base, 0x0C8U, ReadLe32(codeBytes, at + 24U));
                    SetReg(base, 0x0C9U, ReadLe32(codeBytes, at + 32U));
                    SetReg(base, 0x0CAU, ReadLe32(codeBytes, at + 36U));
                    SetReg(base, 0x0CCU, 0U);
                    for (uint32_t e0 : {0U, 5U}) {
                        for (uint32_t atVal : {0U, 0x51U, 0x61U}) {
                            RegMap r = base;
                            SetReg(r, 0x0E0U, e0);
                            if (atVal != 0U) SetReg(r, 0x104U, atVal);
                            collector.Add(std::move(r), 4U);
                        }
                    }
                }
                break;
            }
        }
    }

    // 2. Fixed nw::lyt UI templates and primitive fills.
    std::vector<RegMap> lytTemplates;
    for (uint32_t d8Src : {0x0EE30EE3U, 0x0FE30FE3U}) {
        for (uint32_t d9 : {0x0U, 0x1U}) {
            for (uint32_t f1 : {0x1001U, 0x1000U}) {
                for (uint32_t f8Src : {0x0FF00FF0U, 0x0EE00EE0U}) {
                    RegMap r = MakeBlankTev(0x7U);
                    SetReg(r, 0x0D8U, d8Src);
                    SetReg(r, 0x0D9U, d9);
                    SetReg(r, 0x0DAU, 0x00010001U);
                    SetReg(r, 0x0F0U, 0x0FE30FE3U);
                    SetReg(r, 0x0F1U, f1);
                    SetReg(r, 0x0F2U, 0x00080008U);
                    SetReg(r, 0x0F8U, f8Src);
                    SetReg(r, 0x0F9U, 0U);
                    SetReg(r, 0x0FAU, 0x00010001U);
                    lytTemplates.push_back(std::move(r));
                }
            }
        }
    }
    for (uint32_t d8Src : {0x0E3E0E3EU, 0x0F3E0F3EU}) {
        for (uint32_t f8Src : {0x0FF00FF0U, 0x0EE00EE0U}) {
            RegMap r = MakeBlankTev(0x7U);
            SetReg(r, 0x0D8U, d8Src);
            SetReg(r, 0x0D9U, 0x00010010U);
            SetReg(r, 0x0DAU, 0x00010001U);
            SetReg(r, 0x0F0U, 0x0F3E0F3EU);
            SetReg(r, 0x0F1U, 0U);
            SetReg(r, 0x0F2U, 0x00080008U);
            SetReg(r, 0x0F8U, f8Src);
            SetReg(r, 0x0F9U, 0U);
            SetReg(r, 0x0FAU, 0x00010001U);
            lytTemplates.push_back(std::move(r));
        }
    }
    for (uint32_t d8Src : {0x0E430E43U, 0x0F430F43U}) {
        RegMap r = MakeBlankTev(0x7U);
        SetReg(r, 0x0D8U, d8Src);
        SetReg(r, 0x0D9U, 0x200U);
        SetReg(r, 0x0DAU, 0x00040004U);
        SetReg(r, 0x0F0U, 0x0FDE0FDEU);
        SetReg(r, 0x0F1U, 0U);
        SetReg(r, 0x0F2U, 0x00040004U);
        SetReg(r, 0x0F8U, 0x0FF00FF0U);
        SetReg(r, 0x0F9U, 0U);
        SetReg(r, 0x0FAU, 0x00010001U);
        lytTemplates.push_back(std::move(r));
    }
    for (uint32_t c8Src : {0x0EE30EE3U, 0x0FE30FE3U}) {
        RegMap r = MakeBlankTev(0x7U);
        SetReg(r, 0x0C8U, c8Src);
        SetReg(r, 0x0C9U, 0x20U);
        SetReg(r, 0x0CAU, 0x00010001U);
        SetReg(r, 0x0D0U, 0x0FE40FE4U);
        SetReg(r, 0x0D1U, 0x000600C0U);
        SetReg(r, 0x0D2U, 0x00080008U);
        SetReg(r, 0x0D8U, 0x0FE50FE5U);
        SetReg(r, 0x0D9U, 0x00040080U);
        SetReg(r, 0x0DAU, 0x00080008U);
        SetReg(r, 0x0F0U, 0x0FDE0FDEU);
        SetReg(r, 0x0F1U, 0U);
        SetReg(r, 0x0F2U, 0x00040004U);
        SetReg(r, 0x0F8U, 0x0FF00FF0U);
        SetReg(r, 0x0F9U, 0U);
        SetReg(r, 0x0FAU, 0x00010001U);
        lytTemplates.push_back(std::move(r));
    }
    for (uint32_t c0Src : {0x0EEE0EEEU, 0x0EE00EEEU, 0x0EEE0EE0U, 0x0FF00FF0U, 0x0FF30FF3U}) {
        for (uint32_t texMask : {0x0U, 0x1U, 0x7U}) {
            RegMap r = MakeBlankTev(texMask);
            SetReg(r, 0x0C0U, c0Src);
            lytTemplates.push_back(std::move(r));
        }
    }
    for (const auto& tmpl : lytTemplates) {
        bool c0IsBlank = false;
        for (const auto& [k, v] : tmpl) {
            if (k == 0x0C0U && v == 0x0FFF0FFFU) {
                c0IsBlank = true;
                break;
            }
        }
        std::vector<RegMap> variants;
        variants.push_back(tmpl);
        if (c0IsBlank) {
            RegMap v2 = tmpl;
            SetReg(v2, 0x0C0U, 0x0FF00FF0U);
            variants.push_back(std::move(v2));
        }
        for (const auto& v : variants) {
            for (uint32_t e0 : {0U, 5U, 0x100U}) {
                for (uint32_t atVal : {0U, 0x51U, 0x61U}) {
                    RegMap r = v;
                    SetReg(r, 0x0E0U, e0);
                    if (atVal != 0U) SetReg(r, 0x104U, atVal);
                    collector.Add(std::move(r), 8U);
                }
            }
        }
    }

    // 3. Mii CFL profile icon shaders.
    struct MiiTemplate {
        RegMap Base;
        uint32_t BaseE0 = 0U;
        std::vector<uint32_t> AlphaTests;
        std::vector<uint32_t> LightModes;
    };
    std::vector<MiiTemplate> miiTemplates;
    {
        RegMap r = MakeBlankTev(0x7U);
        SetReg(r, 0x0C0U, 0x0FF30FF3U);
        SetReg(r, 0x0C8U, 0x0FFF0FE1U);
        SetReg(r, 0x0C9U, 1U);
        SetReg(r, 0x0CAU, 1U);
        SetReg(r, 0x0D0U, 0x0FFF02DFU);
        SetReg(r, 0x0D1U, 1U);
        SetReg(r, 0x0D2U, 8U);
        SetReg(r, 0x0E0U, 0x100U);
        miiTemplates.push_back({std::move(r), 0x100U, {0U, 0x61U}, {1U}});
    }
    {
        RegMap r = MakeBlankTev(0x7U);
        SetReg(r, 0x0C0U, 0x0F300F31U);
        SetReg(r, 0x0C2U, 0x00010001U);
        SetReg(r, 0x0C8U, 0x0FFF0FF2U);
        SetReg(r, 0x0CAU, 2U);
        miiTemplates.push_back({std::move(r), 0U, {0U, 0x61U}, {1U}});
    }
    for (const auto& [c0Src, c2Op, hasD] : std::array<std::tuple<uint32_t, uint32_t, bool>, 3>{{
             {0x0FE00FE2U, 0x00010002U, true},
             {0x0FF00F21U, 0x00000002U, false},
             {0x0F300FFEU, 0x00010000U, false},
         }}) {
        RegMap r = MakeBlankTev(0x7U);
        SetReg(r, 0x0C0U, c0Src);
        SetReg(r, 0x0C2U, c2Op);
        std::vector<uint32_t> modes = {1U};
        if (hasD) modes.push_back(0xDU);
        miiTemplates.push_back({std::move(r), 0U, {0U}, std::move(modes)});
    }
    for (const auto& tmpl : miiTemplates) {
        for (uint32_t e0Low : {0U, 5U}) {
            for (uint32_t atVal : tmpl.AlphaTests) {
                for (uint32_t lmode : tmpl.LightModes) {
                    for (uint32_t d0Abs : {0U, 2U}) {
                        RegMap r = tmpl.Base;
                        SetReg(r, 0x0E0U, (tmpl.BaseE0 & ~7U) | e0Low);
                        if (atVal != 0U) SetReg(r, 0x104U, atVal);
                        SetReg(r, 0x08FU, 1U);
                        SetReg(r, 0x149U, lmode);
                        SetReg(r, 0x1C2U, 0U);
                        SetReg(r, 0x1C3U, 0U);
                        SetReg(r, 0x1C4U, 0xFF7EFFFFU);
                        SetReg(r, 0x1D0U, d0Abs);
                        SetReg(r, 0x1D1U, 0U);
                        SetReg(r, 0x1D2U, 0U);
                        collector.Add(std::move(r), 6U);
                    }
                }
            }
        }
    }
}

void EmitSingleVertexJob(const Sm3dlPicaDrawPacket& packet,
                         const Sm3dlPicaDecodedDrawState& state,
                         bool canonicalizeNormquat,
                         std::unordered_set<uint64_t>& seenVertexKeys,
                         std::vector<StaticPrecompileShaderJob>& outJobs,
                         StaticPrecompileExtractionStats& stats) {
    Sm3dlPicaGeneratedVertexShader generated;
    std::string err;
    if (!GenerateSm3dlPicaVertexShader(
            packet, state, generated, &err, false, true, true,
            canonicalizeNormquat)) {
        return;
    }
    std::string translated;
    if (!Fast::Renderer3ds::TranslatePicaShaderToOpenGl43(
            generated.Source, translated, &err)) {
        ++stats.GenerationFailures;
        return;
    }
    const uint64_t key =
        Fast::Deko3d::ShaderTextKey(Fast::Deko3d::ShaderStage::Vertex, translated);
    if (seenVertexKeys.insert(key).second) {
        outJobs.push_back(
            {Fast::Deko3d::ShaderStage::Vertex, key, 1000000U,
             std::move(translated)});
        ++stats.UniqueVertexJobs;
    }
}

void EmitVertexJobVariants(const Sm3dlPicaDrawPacket& packet,
                           const Sm3dlPicaDecodedDrawState& state,
                           std::unordered_set<uint64_t>& seenVertexKeys,
                           std::vector<StaticPrecompileShaderJob>& outJobs,
                           StaticPrecompileExtractionStats& stats) {
#if defined(__SWITCH__)
    const bool canonicalize =
        StarboardCtr::GetTitleIdentity().CanonicalizeVertexNormalQuaternion;
    EmitSingleVertexJob(packet, state, canonicalize, seenVertexKeys, outJobs,
                        stats);
#else
    // Host shader-pack builds cover titles with and without vertex normquat
    // canonicalization: emit standard v6 VS plus the canonicalized VS variant
    // (automatically deduped by ShaderTextKey when the VS does not output
    // normquat semantics).
    EmitSingleVertexJob(packet, state, false, seenVertexKeys, outJobs, stats);
    EmitSingleVertexJob(packet, state, true, seenVertexKeys, outJobs, stats);
#endif
}

void EmitVertexJobsFromBytes(std::span<const uint8_t> raw,
                             std::unordered_set<uint64_t>& seenVertexKeys,
                             std::vector<StaticPrecompileShaderJob>& outJobs,
                             StaticPrecompileExtractionStats& stats) {
    if (!ContainsAscii4(raw, "DVLB")) return;
    const auto extracted = ExtractPicaDvlbVertexPrograms(raw, true);
    for (const auto& entry : extracted) {
        EmitVertexJobVariants(entry.Packet, entry.State, seenVertexKeys,
                              outJobs, stats);
    }
}

bool ReadFileBytes(const std::filesystem::path& path, std::vector<uint8_t>& out) {
    out.clear();
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const std::streamoff sz = in.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    in.seekg(0);
    if (sz == 0) return true;
    return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), sz));
}

bool AtomicRenameOverwrite(const std::filesystem::path& src, const std::filesystem::path& dst,
                           std::string* error) {
    std::error_code ec;
    std::filesystem::rename(src, dst, ec);
    if (ec == std::errc::file_exists) {
        std::error_code rmEc;
        std::filesystem::remove(dst, rmEc);
        ec.clear();
        std::filesystem::rename(src, dst, ec);
    }
    if (ec) {
        std::error_code rmEc;
        std::filesystem::remove(src, rmEc);
        if (error != nullptr) *error = "rename failed: " + ec.message();
        return false;
    }
    return true;
}

unsigned ExtractWorkerCount(size_t itemCount) noexcept {
#if defined(__SWITCH__)
    (void)itemCount;
    return 1U;
#else
    if (itemCount < 8U) return 1U;
    if (const char* env = std::getenv("SM3DL_SHADER_EXTRACT_JOBS")) {
        const long parsed = std::strtol(env, nullptr, 10);
        if (parsed >= 1L) {
            const size_t capped = std::min<size_t>(static_cast<size_t>(parsed), std::min<size_t>(itemCount, 16U));
            return static_cast<unsigned>(std::max<size_t>(1U, capped));
        }
    }
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned want = hw > 0U ? std::min(hw, 16U) : 1U;
    return static_cast<unsigned>(std::min<size_t>(want, itemCount));
#endif
}

// Extracts pre-baked PICA200 vertex shader command lists (0x000F02CB -> 0x02CC/0x02D6/
// 0x02BA/0x02BD/0x004F..0x0056) and particle fragment TEV + MATC blocks (0x804F00C0..
// 0x000200E0 + "MATC") from Nintendo 3DS SPBD (nw::eft / VFX) effect databases.
void ExtractSpbdShaders(std::span<const uint8_t> blob,
                        std::unordered_set<uint64_t>& seenVertexKeys,
                        std::vector<StaticPrecompileShaderJob>& outVertexJobs,
                        UniqueRegCollector& fragRegs,
                        StaticPrecompileExtractionStats& stats) {
    if (blob.size() < 0x40U || std::memcmp(blob.data(), "SPBD", 4U) != 0) return;

    // 1. Pre-baked PICA200 vertex shader command lists starting with (param=0, hdr=0x000F02CB).
    for (size_t off = 4U; off + 32U <= blob.size(); off += 4U) {
        if (ReadLe32(blob, off) != 0x000F02CBU || ReadLe32(blob, off - 4U) != 0U) {
            continue;
        }
        Sm3dlPicaDrawPacket packet{};
        Sm3dlPicaDecodedDrawState state{};
        packet.VertexShader.ProgramWordCount = 0U;
        packet.VertexShader.SwizzleWordCount = 0U;
        uint32_t codeCursor = 0U;
        uint32_t swizCursor = 0U;
        uint16_t mainOffset = 0U;
        uint16_t outMask = 0U;
        bool sawEntrypoint = false;
        bool sawOutMap = false;

        size_t pos = off + 4U;
        size_t cmds = 0U;
        while (pos + 8U <= blob.size() && cmds < 128U) {
            const uint32_t param = ReadLe32(blob, pos);
            const uint32_t hdr = ReadLe32(blob, pos + 4U);
            if (param == 0xEAD0FEADU || hdr == 0xEAD0FEADU || (param == 0U && hdr == 0U)) {
                break;
            }
            const uint32_t baseReg = hdr & 0xFFFFU;
            const uint32_t extra = (hdr >> 20U) & 0x7FFU;
            const bool consec = ((hdr >> 31U) & 1U) != 0U;
            if (baseReg > 0x02FFU || extra > 512U) break;
            const size_t totalBytes = 8U + static_cast<size_t>(extra + (extra & 1U)) * 4U;
            if (!CheckRange(blob.size(), pos, totalBytes)) break;

            for (uint32_t k = 0U; k <= extra; ++k) {
                const uint32_t val = (k == 0U) ? param : ReadLe32(blob, pos + 8U + static_cast<size_t>(k - 1U) * 4U);
                const uint32_t reg = baseReg + (consec ? k : 0U);
                if (reg == 0x02CBU) {
                    codeCursor = val;
                } else if (reg == 0x02CCU) {
                    if (codeCursor < Sm3dlPicaShaderState::MaximumProgramWords) {
                        packet.VertexShader.Program[codeCursor++] = val;
                        if (codeCursor > packet.VertexShader.ProgramWordCount) {
                            packet.VertexShader.ProgramWordCount = codeCursor;
                        }
                    }
                } else if (reg == 0x02D5U) {
                    swizCursor = val;
                } else if (reg == 0x02D6U) {
                    if (swizCursor < Sm3dlPicaShaderState::MaximumSwizzleWords) {
                        packet.VertexShader.Swizzles[swizCursor++] = val;
                        if (swizCursor > packet.VertexShader.SwizzleWordCount) {
                            packet.VertexShader.SwizzleWordCount = swizCursor;
                        }
                    }
                } else if (reg == 0x02BAU) {
                    mainOffset = static_cast<uint16_t>(val & 0xFFFFU);
                    sawEntrypoint = true;
                } else if (reg == 0x02BDU) {
                    outMask = static_cast<uint16_t>(val & 0xFFFFU);
                } else if (reg == 0x004FU) {
                    packet.Registers[0x004FU] = val;
                    sawOutMap = true;
                } else if (reg >= 0x0050U && reg <= 0x0056U) {
                    packet.Registers[reg] = val;
                } else if (reg == 0x023DU) {
                    cmds = 128U;
                    break;
                }
            }
            pos += totalBytes;
            ++cmds;
        }

        if (packet.VertexShader.ProgramWordCount == 0U || !sawEntrypoint || !sawOutMap ||
            mainOffset >= packet.VertexShader.ProgramWordCount || outMask == 0U) {
            continue;
        }
        state.ShaderInterface.GeometryShaderEnabled = false;
        state.ShaderInterface.VertexMainOffset = mainOffset;
        state.ShaderInterface.OutputMask = outMask;
        packet.Registers[0x02BAU] = mainOffset;
        packet.Registers[0x02BDU] = outMask;
        packet.Registers[0x0280U] = 0U;

        EmitVertexJobVariants(packet, state, seenVertexKeys, outVertexJobs,
                              stats);
    }

    // 2. Pre-baked particle fragment TEV + MATC blocks starting with 0x804F00C0.
    for (size_t off = 4U; off + 64U <= blob.size(); off += 4U) {
        if (ReadLe32(blob, off) != 0x804F00C0U) continue;
        size_t pos = off - 4U;
        RegMap cur;
        cur.reserve(32U);
        bool sawStage5 = false;
        for (size_t cmds = 0U; cmds < 16U && pos + 8U <= blob.size(); ++cmds) {
            const uint32_t param = ReadLe32(blob, pos);
            const uint32_t hdr = ReadLe32(blob, pos + 4U);
            if (param == 0x4354414DU) { // "MATC"
                break;
            }
            const uint32_t baseReg = hdr & 0xFFFFU;
            const uint32_t extra = (hdr >> 20U) & 0x7FFU;
            const bool consec = ((hdr >> 31U) & 1U) != 0U;
            if (baseReg > 0x02FFU || extra > 16U) break;
            const size_t totalBytes = 8U + static_cast<size_t>(extra + (extra & 1U)) * 4U;
            if (!CheckRange(blob.size(), pos, totalBytes)) break;
            for (uint32_t k = 0U; k <= extra; ++k) {
                const uint32_t val = (k == 0U) ? param : ReadLe32(blob, pos + 8U + static_cast<size_t>(k - 1U) * 4U);
                const uint32_t reg = baseReg + (consec ? k : 0U);
                if (reg == 0x00E0U) {
                    SetReg(cur, 0x00E0U, val & 0xFF07U);
                } else {
                    for (uint32_t base : kStageBases) {
                        if (reg == base || reg == base + 1U || reg == base + 2U || reg == base + 4U) {
                            if (base == 0x0F8U) sawStage5 = true;
                            SetReg(cur, reg, val);
                            break;
                        }
                    }
                }
            }
            pos += totalBytes;
        }
        if (!sawStage5) continue;

        uint32_t alphaTest = 0U;
        uint32_t texMask = 0U;
        if (CheckRange(blob.size(), pos, 8U) && ReadLe32(blob, pos) == 0x4354414DU) {
            const uint32_t matcWords = ReadLe32(blob, pos + 4U);
            if (matcWords >= 2U && matcWords <= 256U &&
                CheckRange(blob.size(), pos + 8U, static_cast<size_t>(matcWords) * 4U)) {
                size_t mp = pos + 8U;
                const size_t mEnd = mp + static_cast<size_t>(matcWords) * 4U;
                while (mp + 8U <= mEnd) {
                    const uint32_t p = ReadLe32(blob, mp);
                    const uint32_t h = ReadLe32(blob, mp + 4U);
                    const uint32_t br = h & 0xFFFFU;
                    const uint32_t ex = (h >> 20U) & 0x7FFU;
                    if (br > 0x02FFU || ex > 32U) break;
                    const size_t step = 8U + static_cast<size_t>(ex + (ex & 1U)) * 4U;
                    if (mp + step > mEnd) break;
                    if (br == 0x0104U && (p & 1U) != 0U) {
                        alphaTest = p & 0xFF71U;
                    } else if (br == 0x0080U) {
                        texMask |= p;
                    }
                    mp += step;
                }
            }
        }
        for (const auto& [reg, val] : cur) {
            for (uint32_t base : kStageBases) {
                if (reg == base) {
                    for (unsigned shift : {0U, 4U, 8U, 16U, 20U, 24U}) {
                        const uint32_t src = (val >> shift) & 0xFU;
                        if (src == 3U) texMask |= 1U;
                        else if (src == 4U) texMask |= 2U;
                        else if (src == 5U) texMask |= 4U;
                    }
                    break;
                }
            }
        }
        RegMap regs = MakeBlankTev(texMask);
        for (const auto& [reg, val] : cur) {
            SetReg(regs, reg, val);
        }
        if (alphaTest != 0U) {
            SetReg(regs, 0x0104U, alphaTest);
        }
        SortRegs(regs);
        fragRegs.Add(std::move(regs), 4U, false);
    }
}

inline int16_t ReadLeS16(std::span<const uint8_t> d, size_t at) noexcept {
    int16_t v = 0;
    std::memcpy(&v, d.data() + at, sizeof(v));
    return v;
}

inline float ReadLeF32(std::span<const uint8_t> d, size_t at) noexcept {
    float v = 0.0F;
    std::memcpy(&v, d.data() + at, sizeof(v));
    return v;
}

// Decompresses LzS\x01 compressed containers (e.g. .gar.lzs / .zsi.lzs /
// .cmb.lzs archives), or returns an empty buffer if uncompressed.
std::vector<uint8_t> DecompressLzsIfNeeded(std::span<const uint8_t> data) {
    if (data.size() < 16U || std::memcmp(data.data(), "LzS\x01", 4U) != 0) {
        return {};
    }
    const uint32_t uncompressedSize = ReadLe32(data, 12U);
    if (uncompressedSize == 0U || uncompressedSize > (64U << 20)) {
        return {};
    }
    std::vector<uint8_t> out;
    out.reserve(uncompressedSize);
    size_t pos = 16U;
    while (out.size() < uncompressedSize && pos < data.size()) {
        const uint8_t flags = data[pos++];
        for (int bit = 7; bit >= 0 && out.size() < uncompressedSize; --bit) {
            if ((flags & (1U << bit)) != 0U) {
                if (pos >= data.size()) return out;
                out.push_back(data[pos++]);
            } else {
                if (pos + 2U > data.size()) return out;
                const uint8_t b0 = data[pos++];
                const uint8_t b1 = data[pos++];
                const size_t length = static_cast<size_t>(b0 >> 4U) + 3U;
                const size_t distance = ((static_cast<size_t>(b0 & 0x0FU) << 8U) | b1) + 1U;
                if (distance > out.size()) return out;
                for (size_t i = 0U; i < length && out.size() < uncompressedSize; ++i) {
                    out.push_back(out[out.size() - distance]);
                }
            }
        }
    }
    return out;
}

uint32_t MapCmbGlSource(uint16_t gl) noexcept {
    switch (gl) {
    case 0x8577U: return 0x0U; // PRIMARY_COLOR
    case 0x6210U: return 0x1U; // FRAGMENT_PRIMARY_COLOR
    case 0x6211U: return 0x2U; // FRAGMENT_SECONDARY_COLOR
    case 0x84C0U: return 0x3U; // TEXTURE0
    case 0x84C1U: return 0x4U; // TEXTURE1
    case 0x84C2U: return 0x5U; // TEXTURE2
    case 0x84C3U: return 0x6U; // TEXTURE3 / PROCTEX
    case 0x8579U: return 0xDU; // PREVIOUS_BUFFER
    case 0x8576U: return 0xEU; // CONSTANT
    case 0x8578U: return 0xFU; // PREVIOUS
    default: return 0xFU;
    }
}

uint32_t MapCmbGlColorOperand(uint16_t gl) noexcept {
    switch (gl) {
    case 0x0300U: return 0x0U; // SRC_COLOR
    case 0x0301U: return 0x1U; // ONE_MINUS_SRC_COLOR
    case 0x0302U: return 0x2U; // SRC_ALPHA
    case 0x0303U: return 0x3U; // ONE_MINUS_SRC_ALPHA
    case 0x8580U: return 0x4U; // SRC_R_DMP
    case 0x8583U: return 0x5U; // ONE_MINUS_SRC_R_DMP
    case 0x8581U: return 0x8U; // SRC_G_DMP
    case 0x8584U: return 0x9U; // ONE_MINUS_SRC_G_DMP
    case 0x8582U: return 0xCU; // SRC_B_DMP
    case 0x8585U: return 0xDU; // ONE_MINUS_SRC_B_DMP
    default: return 0x0U;
    }
}

uint32_t MapCmbGlAlphaOperand(uint16_t gl) noexcept {
    switch (gl) {
    case 0x0302U: return 0x0U; // SRC_ALPHA
    case 0x0303U: return 0x1U; // ONE_MINUS_SRC_ALPHA
    case 0x8580U: return 0x2U; // SRC_R_DMP
    case 0x8583U: return 0x3U; // ONE_MINUS_SRC_R_DMP
    case 0x8581U: return 0x4U; // SRC_G_DMP
    case 0x8584U: return 0x5U; // ONE_MINUS_SRC_G_DMP
    case 0x8582U: return 0x6U; // SRC_B_DMP
    case 0x8585U: return 0x7U; // ONE_MINUS_SRC_B_DMP
    default: return 0x0U;
    }
}

uint32_t MapCmbGlCombineOp(uint16_t gl) noexcept {
    switch (gl) {
    case 0x1E01U: return 0U; // REPLACE
    case 0x2100U: return 1U; // MODULATE
    case 0x0104U: return 2U; // ADD
    case 0x8574U: return 3U; // ADD_SIGNED
    case 0x8575U: return 4U; // INTERPOLATE
    case 0x84E7U: return 5U; // SUBTRACT
    case 0x86AEU: return 6U; // DOT3_RGB
    case 0x86AFU: return 7U; // DOT3_RGBA
    case 0x6401U: return 8U; // ADD_MULT_DMP
    case 0x6402U: return 9U; // MULT_ADD_DMP
    default: return 0U;
    }
}

uint32_t MapCmbScale(uint16_t scale) noexcept {
    return scale >= 4U ? 2U : (scale >= 2U ? 1U : 0U);
}

uint32_t MapCmbLutScale(float scale) noexcept {
    if (scale <= 0.375F) return 6U;
    if (scale <= 0.75F) return 7U;
    if (scale <= 1.5F) return 0U;
    if (scale <= 3.0F) return 1U;
    if (scale <= 6.0F) return 2U;
    return 3U;
}

uint32_t MapCmbGlAlphaFunc(uint16_t af) noexcept {
    static constexpr uint32_t kGlToPicaCmp[8] = {0U, 4U, 2U, 5U, 6U, 3U, 7U, 1U};
    return (af >= 0x200U && af <= 0x207U) ? kGlToPicaCmp[af - 0x200U] : 6U;
}

struct DeferredCmbMaterial {
    RegMap Base;
    bool FragLit = false;
    bool UsesFragLightColor = false;
    bool Geo0 = false;
    bool Geo1 = false;
    bool PolyOff = false;
    uint32_t Reg1C3 = 0U;
    uint32_t Reg1C4 = 0xFFFFFFFFU;
    uint32_t Reg1D0 = 0U;
    uint32_t Reg1D1 = 0U;
    uint32_t Reg1D2 = 0U;
    uint32_t BufMask = 0U;
    uint32_t Count = 1U;
};

uint64_t HashDeferredCmbMaterial(const DeferredCmbMaterial& mat) noexcept {
    uint64_t h = HashRegMap(mat.Base);
    h ^= (static_cast<uint64_t>(mat.Reg1C3) << 1U) ^ (static_cast<uint64_t>(mat.Reg1C4) << 7U) ^
         (static_cast<uint64_t>(mat.Reg1D0) << 13U) ^ (static_cast<uint64_t>(mat.Reg1D1) << 19U) ^
         (static_cast<uint64_t>(mat.Reg1D2) << 29U) ^ (static_cast<uint64_t>(mat.BufMask) << 3U);
    h ^= (mat.FragLit ? 1ULL : 0ULL) | (mat.UsesFragLightColor ? 2ULL : 0ULL) |
         (mat.Geo0 ? 4ULL : 0ULL) | (mat.Geo1 ? 8ULL : 0ULL);
    return h;
}

bool ExtractCmbMaterials(std::span<const uint8_t> dec,
                               std::vector<DeferredCmbMaterial>& outMaterials,
                               StaticPrecompileExtractionStats& stats) {
    bool foundAny = false;
    size_t pos = 0U;
    while (pos + 0x48U <= dec.size()) {
        const void* hit = std::memchr(dec.data() + pos, 'c', dec.size() - pos - 3U);
        if (hit == nullptr) break;
        const size_t idx = static_cast<size_t>(static_cast<const uint8_t*>(hit) - dec.data());
        pos = idx + 1U;
        if (idx + 0x48U > dec.size() || std::memcmp(dec.data() + idx, "cmb ", 4U) != 0) continue;
        const uint32_t csz = ReadLe32(dec, idx + 4U);
        const uint32_t ver = ReadLe32(dec, idx + 8U);
        if ((ver != 6U && ver != 10U) || csz < 0x48U || idx + csz > dec.size()) continue;
        const auto cmb = dec.subspan(idx, csz);
        const size_t matsOff = ReadLe32(cmb, ver == 6U ? 0x28U : 0x2CU);
        const size_t texOff = ReadLe32(cmb, ver == 6U ? 0x2CU : 0x30U);
        const size_t matStride = (ver == 6U) ? 0x15CU : 0x16CU;
        if (!CheckRange(cmb.size(), matsOff, 12U) ||
            std::memcmp(cmb.data() + matsOff, "mats", 4U) != 0) {
            continue;
        }
        if (texOff <= matsOff || texOff > cmb.size()) continue;
        const uint32_t mcnt = ReadLe32(cmb, matsOff + 8U);
        if (mcnt > 4096U) continue;
        const size_t cStart = matsOff + 12U + static_cast<size_t>(mcnt) * matStride;
        if (cStart > texOff || ((texOff - cStart) % 0x28U) != 0U) continue;
        const size_t ncomb = (texOff - cStart) / 0x28U;

        foundAny = true;
        ++stats.CgfxFilesScanned;
        ++stats.ModelsScanned;
        for (uint32_t mi = 0U; mi < mcnt; ++mi) {
            const auto m = cmb.subspan(matsOff + 12U + static_cast<size_t>(mi) * matStride, matStride);
            const uint32_t ccnt = ReadLe32(m, 0x120U);
            if (ccnt > 6U) continue;
            ++stats.MaterialsScanned;

            DeferredCmbMaterial mat;
            mat.FragLit = m[0U] != 0U;
            mat.PolyOff = m[5U] != 0U;
            uint32_t texMask = 0U;
            const uint32_t texMapCnt = ReadLe32(m, 0x08U);
            for (uint32_t t = 0U; t < std::min<uint32_t>(texMapCnt, 3U); ++t) {
                if (ReadLeS16(m, 0x10U + t * 0x18U) >= 0) {
                    texMask |= (1U << t);
                }
            }

            mat.Base = MakeBlankTev(texMask);
            SetReg(mat.Base, 0x100U, 0U);
            SetReg(mat.Base, 0x104U, 0U);
            uint32_t bufMask = 0U;
            for (uint32_t s = 0U; s < ccnt; ++s) {
                const int16_t ci = ReadLeS16(m, 0x124U + s * 2U);
                if (ci < 0 || static_cast<size_t>(ci) >= ncomb) continue;
                const auto cb = cmb.subspan(cStart + static_cast<size_t>(ci) * 0x28U, 0x28U);
                const uint32_t opRgb = MapCmbGlCombineOp(ReadLe16(cb, 0U));
                const uint32_t opA = MapCmbGlCombineOp(ReadLe16(cb, 2U));
                const uint32_t scRgb = MapCmbScale(ReadLe16(cb, 4U));
                const uint32_t scA = MapCmbScale(ReadLe16(cb, 6U));
                const uint16_t bufRgb = ReadLe16(cb, 8U);
                const uint16_t bufA = ReadLe16(cb, 10U);
                if (s >= 1U && s <= 4U) {
                    if (bufRgb == 0x8578U) bufMask |= (1U << (s + 7U));
                    if (bufA == 0x8578U) bufMask |= (1U << (s + 11U));
                }
                const uint32_t sr0 = MapCmbGlSource(ReadLe16(cb, 12U));
                const uint32_t sr1 = MapCmbGlSource(ReadLe16(cb, 14U));
                const uint32_t sr2 = MapCmbGlSource(ReadLe16(cb, 16U));
                const uint32_t or0 = MapCmbGlColorOperand(ReadLe16(cb, 18U));
                const uint32_t or1 = MapCmbGlColorOperand(ReadLe16(cb, 20U));
                const uint32_t or2 = MapCmbGlColorOperand(ReadLe16(cb, 22U));
                const uint32_t sa0 = MapCmbGlSource(ReadLe16(cb, 24U));
                const uint32_t sa1 = MapCmbGlSource(ReadLe16(cb, 26U));
                const uint32_t sa2 = MapCmbGlSource(ReadLe16(cb, 28U));
                const uint32_t oa0 = MapCmbGlAlphaOperand(ReadLe16(cb, 30U));
                const uint32_t oa1 = MapCmbGlAlphaOperand(ReadLe16(cb, 32U));
                const uint32_t oa2 = MapCmbGlAlphaOperand(ReadLe16(cb, 34U));
                for (uint32_t src : {sr0, sr1, sr2, sa0, sa1, sa2}) {
                    if (src == 1U || src == 2U) mat.UsesFragLightColor = true;
                    if (src == 3U) texMask |= 1U;
                    if (src == 4U) texMask |= 2U;
                    if (src == 5U) texMask |= 4U;
                }
                const uint32_t rb = kStageBases[s];
                SetReg(mat.Base, rb + 0U,
                       sr0 | (sr1 << 4U) | (sr2 << 8U) | (sa0 << 16U) | (sa1 << 20U) | (sa2 << 24U));
                SetReg(mat.Base, rb + 1U,
                       or0 | (or1 << 4U) | (or2 << 8U) | (oa0 << 12U) | (oa1 << 16U) | (oa2 << 20U));
                SetReg(mat.Base, rb + 2U, opRgb | (opA << 16U));
                SetReg(mat.Base, rb + 4U, scRgb | (scA << 16U));
            }
            SetReg(mat.Base, 0x080U, texMask);
            SetReg(mat.Base, 0x0E0U, bufMask);
            mat.BufMask = bufMask;
            if (m[0x130U] != 0U) {
                SetReg(mat.Base, 0x104U, 1U | (MapCmbGlAlphaFunc(ReadLe16(m, 0x132U)) << 4U));
            }
            if (mat.FragLit && mat.UsesFragLightColor) {
                const uint16_t bumpTexGl = ReadLe16(m, 0xDCU);
                const uint16_t bumpModeGl = ReadLe16(m, 0xDEU);
                const bool bumpRenorm = m[0xE0U] != 0U;
                const uint16_t layerCfgGl = ReadLe16(m, 0xE4U);
                const uint16_t fresnelGl = ReadLe16(m, 0xE8U);
                const bool clampHi = m[0xEAU] != 0U;
                const bool d0En = m[0xEBU] != 0U;
                const bool d1En = m[0xECU] != 0U;
                mat.Geo0 = m[0xEDU] != 0U;
                mat.Geo1 = m[0xEEU] != 0U;
                const bool reflEn = m[0xEFU] != 0U;
                const uint32_t bumpTex =
                    (bumpTexGl >= 0x84C0U && bumpTexGl <= 0x84C2U) ? (bumpTexGl - 0x84C0U) : 0U;
                const uint32_t bumpMode =
                    (bumpModeGl >= 0x62C8U && bumpModeGl <= 0x62CAU) ? (bumpModeGl - 0x62C8U) : 0U;
                const uint32_t envCfg =
                    (layerCfgGl >= 0x62B0U && layerCfgGl <= 0x62B8U) ? (layerCfgGl - 0x62B0U) : 0U;
                const uint32_t fresnel =
                    (fresnelGl >= 0x62C0U && fresnelGl <= 0x62C3U) ? (fresnelGl - 0x62C0U) : 0U;
                if (bumpMode != 0U && bumpTex < 3U) {
                    texMask |= (1U << bumpTex);
                    SetReg(mat.Base, 0x080U, texMask);
                }
                mat.Reg1C3 = (fresnel << 2U) | (envCfg << 4U) | (bumpTex << 22U) | (bumpMode << 28U);
                if (clampHi) mat.Reg1C3 |= (1U << 27U);
                if (bumpMode != 0U && !bumpRenorm) mat.Reg1C3 |= (1U << 30U);

                // CMB LUT sampler slots: D0, D1, RR, RG, RB, FR.
                static constexpr std::array<std::pair<uint32_t, uint32_t>, 6> kSlots = {{
                    {0U, 16U}, {1U, 17U}, {6U, 20U}, {5U, 21U}, {4U, 22U}, {3U, 19U},
                }};
                const bool slotEn[6] = {d0En, d1En, reflEn, reflEn, reflEn, fresnel != 0U};
                for (size_t i = 0U; i < 6U; ++i) {
                    const size_t lo = 0xF0U + i * 8U;
                    const bool isAbs = m[lo] != 0U;
                    const int8_t lidx = static_cast<int8_t>(m[lo + 1U]);
                    const uint16_t linpGl = ReadLe16(m, lo + 2U);
                    const float lsc = ReadLeF32(m, lo + 4U);
                    if (slotEn[i] && lidx >= 0) {
                        const auto [picaSlot, disBit] = kSlots[i];
                        mat.Reg1C4 &= ~(1U << disBit);
                        const uint32_t shift = picaSlot * 4U;
                        const uint32_t inp =
                            (linpGl >= 0x62A0U && linpGl <= 0x62A5U) ? (linpGl - 0x62A0U) : 0U;
                        mat.Reg1D1 |= (inp << shift);
                        mat.Reg1D2 |= (MapCmbLutScale(lsc) << shift);
                        if (!isAbs) mat.Reg1D0 |= (1U << (shift + 1U));
                    }
                }
            }
            SortRegs(mat.Base);
            outMaterials.push_back(std::move(mat));
        }
    }
    return foundAny;
}

void FinalizeCmbMaterials(const std::vector<DeferredCmbMaterial>& materials,
                          UniqueRegCollector& fragRegs) {
    // Deduplicate across all CMBs while accumulating occurrence count and
    // preserving whether any instance uses polygon offset (explicit depth).
    std::unordered_map<uint64_t, size_t> indexByHash;
    std::vector<DeferredCmbMaterial> uniqueMats;
    uniqueMats.reserve(1024U);
    for (const auto& mat : materials) {
        const uint64_t h = HashDeferredCmbMaterial(mat);
        const auto it = indexByHash.find(h);
        if (it == indexByHash.end()) {
            indexByHash.emplace(h, uniqueMats.size());
            uniqueMats.push_back(mat);
        } else {
            uniqueMats[it->second].Count += mat.Count;
            uniqueMats[it->second].PolyOff = uniqueMats[it->second].PolyOff || mat.PolyOff;
        }
    }

    auto emitLitPattern = [&](const DeferredCmbMaterial& ub, const char* pat, bool bothFog, uint32_t weight) {
        const size_t nl = std::strlen(pat);
        const uint32_t geoBits = (ub.Geo0 ? 4U : 0U) | (ub.Geo1 ? 8U : 0U);
        RegMap r = ub.Base;
        SetReg(r, 0x08FU, 1U);
        SetReg(r, 0x1C2U, static_cast<uint32_t>(nl) - 1U);
        SetReg(r, 0x1C3U, ub.Reg1C3);
        uint32_t clearMask = 0U;
        for (size_t i = 0U; i < nl; ++i) {
            const bool isDir = pat[i] == 'D';
            SetReg(r, 0x149U + static_cast<uint32_t>(i) * 0x10U, (isDir ? 1U : 0U) | geoBits);
            if (!isDir) clearMask |= (1U << (24U + i));
        }
        SetReg(r, 0x1C4U, ub.Reg1C4 & ~clearMask);
        SetReg(r, 0x1D0U, ub.Reg1D0);
        SetReg(r, 0x1D1U, ub.Reg1D1);
        SetReg(r, 0x1D2U, ub.Reg1D2);
        SetReg(r, 0x1D9U, 0x76543210U);
        SetReg(r, 0x0E0U, (ub.BufMask & 0xFF00U) | 5U);
        SortRegs(r);
        fragRegs.Add(r, weight + 1U, ub.PolyOff);
        if (bothFog) {
            SetReg(r, 0x0E0U, ub.BufMask & 0xFF00U);
            SortRegs(r);
            fragRegs.Add(std::move(r), weight, ub.PolyOff);
        }
    };

    // Tier 1 patterns cover every CMB material; Tier 2 adds multi-point-light
    // combinations for recurring materials (keeping total pack size compact).
    struct CmbLightPat {
        const char* Pattern;
        bool BothFog;
    };
    static constexpr std::array<CmbLightPat, 6> kTier1Pats = {{
        {"DD", true}, {"PDD", false}, {"PPDD", false}, {"DDPP", false}, {"P", true}, {"D", false},
    }};
    static constexpr std::array<CmbLightPat, 7> kTier2Pats = {{
        {"D", true}, {"PDD", true}, {"PP", true}, {"PPP", true}, {"PPPP", false}, {"DDPP", true}, {"DDP", false},
    }};

    for (const auto& ub : uniqueMats) {
        const uint32_t weight = std::min<uint32_t>(ub.Count, 32U);
        if (ub.FragLit && ub.UsesFragLightColor) {
            for (const auto& lp : kTier1Pats) {
                emitLitPattern(ub, lp.Pattern, lp.BothFog, weight);
            }
            if (ub.Count >= 2U) {
                for (const auto& lp : kTier2Pats) {
                    emitLitPattern(ub, lp.Pattern, lp.BothFog, weight);
                }
            }
        }
        if (!ub.FragLit || !ub.UsesFragLightColor || ub.Count >= 2U) {
            RegMap rf = ub.Base;
            SetReg(rf, 0x0E0U, ub.BufMask & 0xFF00U);
            SortRegs(rf);
            fragRegs.Add(rf, weight, true);
            SetReg(rf, 0x0E0U, (ub.BufMask & 0xFF00U) | 5U);
            SortRegs(rf);
            fragRegs.Add(std::move(rf), weight, true);
        }
    }
}

void CollectCmbCodeBinAndUiFragmentRegs(std::span<const uint8_t> codeBytes,
                                           UniqueRegCollector& collector) {
    // 1. Scan code.bin for hardcoded PICA TEV command blocks starting with 0x804F00C0.
    for (size_t off = 4U; off + 24U <= codeBytes.size(); off += 4U) {
        if (ReadLe32(codeBytes, off) != 0x804F00C0U) continue;
        RegMap base = MakeBlankTev(0U);
        size_t p = off - 4U;
        uint32_t tm = 0U;
        for (size_t st = 0U; st < kStageBases.size() && p + 24U <= codeBytes.size(); ++st) {
            if (ReadLe32(codeBytes, p + 4U) != (0x804F0000U | kStageBases[st])) break;
            const uint32_t src = ReadLe32(codeBytes, p);
            SetReg(base, kStageBases[st] + 0U, src);
            SetReg(base, kStageBases[st] + 1U, ReadLe32(codeBytes, p + 8U));
            SetReg(base, kStageBases[st] + 2U, ReadLe32(codeBytes, p + 12U));
            SetReg(base, kStageBases[st] + 4U, ReadLe32(codeBytes, p + 20U));
            for (unsigned sh : {0U, 4U, 8U, 16U, 20U, 24U}) {
                const uint32_t s = (src >> sh) & 0xFU;
                if (s == 3U) tm |= 1U;
                else if (s == 4U) tm |= 2U;
                else if (s == 5U) tm |= 4U;
            }
            p += 24U;
        }
        for (uint32_t texMask : {tm, tm | 1U, 0x7U}) {
            for (uint32_t atVal : {0U, 0x51U, 0x61U, 0x71U}) {
                for (uint32_t fog : {0U, 5U}) {
                    RegMap r = base;
                    SetReg(r, 0x080U, texMask);
                    SetReg(r, 0x0E0U, fog);
                    if (atVal != 0U) SetReg(r, 0x104U, atVal);
                    SortRegs(r);
                    collector.Add(std::move(r), 8U, true);
                }
            }
        }
    }

    // 2. Canonical CMB-engine 2D UI / HUD / screen-fade / sprite combiners.
    struct CmbUiTemplate {
        uint32_t TexMask;
        uint32_t C0;
        uint32_t Op0;
        uint32_t C1;
        uint32_t Op1;
    };
    static constexpr std::array<CmbUiTemplate, 12> kCmbUiTemplates = {{
        {0U, 0x0FE00FE0U, 0x00010001U, 0x0FFF0FFFU, 0U}, // primary * const0 (solid/fade quad)
        {0U, 0x0FE00FF0U, 0x00010000U, 0x0FFF0FFFU, 0U}, // rgb=primary, a=primary*const0
        {0U, 0x0FF00FF0U, 0x00000000U, 0x0FFF0FFFU, 0U}, // primary pass-through
        {1U, 0x0F300F30U, 0x00010001U, 0x0FFF0FFFU, 0U}, // primary * tex0
        {1U, 0x0FF00F30U, 0x00000001U, 0x0FFF0FFFU, 0U}, // rgb=primary*tex0, a=primary
        {1U, 0x0FFE0FE3U, 0x00000001U, 0x0FFF0FFFU, 0U}, // rgb=tex0*const0, a=const0
        {1U, 0x0F300FF3U, 0x00010000U, 0x0FFF0FFFU, 0U}, // rgb=tex0, a=primary*tex0
        {1U, 0x0F3E0FF3U, 0x00010000U, 0x0FFF0FFFU, 0U}, // rgb=tex0, a=const0*tex0
        {1U, 0x0FFE0FF3U, 0x00000000U, 0x0FFF0FFFU, 0U}, // rgb=tex0, a=const0
        {1U, 0x0F300F3EU, 0x00010001U, 0x0FFF0FFFU, 0U}, // rgb=const0*tex0, a=primary*tex0
        {1U, 0x0F300F30U, 0x00010001U, 0x0FEF0FEFU, 0x00010001U}, // (primary*tex0) * const1
        {1U, 0x0F3E0F3EU, 0x00000001U, 0x0FEF0FEFU, 0x00010000U}, // rgb=const0*tex0, a=const0*const1
    }};
    for (const auto& t : kCmbUiTemplates) {
        for (uint32_t atVal : {0U, 0x61U}) {
            for (uint32_t fog : {0U, 5U}) {
                RegMap r = MakeBlankTev(t.TexMask);
                SetReg(r, 0x0C0U, t.C0);
                SetReg(r, 0x0C2U, t.Op0);
                if (t.C1 != 0x0FFF0FFFU) {
                    SetReg(r, 0x0C8U, t.C1);
                    SetReg(r, 0x0CAU, t.Op1);
                }
                SetReg(r, 0x0E0U, fog);
                if (atVal != 0U) SetReg(r, 0x104U, atVal);
                SortRegs(r);
                collector.Add(std::move(r), 8U, true);
            }
        }
    }
}

struct ArchiveWorkerAccum {
    std::unordered_set<uint64_t> SeenVertexKeys;
    std::vector<StaticPrecompileShaderJob> VertexJobs;
    UniqueRegCollector FragRegs;
    std::vector<DeferredBchMaterial> DeferredBchMaterials;
    std::vector<DeferredCmbMaterial> DeferredCmbMaterials;
    LutAbsMap BchLutAbs;
    StaticPrecompileExtractionStats Stats;
    bool SawFlyt = false;
    bool SawBch = false;
    bool SawCmb = false;
    bool SawBchPointLight = false;
    bool SawBchMultiLight = false;
};

void ProcessArchiveBuffer(std::span<const uint8_t> rawSzs, ArchiveWorkerAccum& acc) {
    ++acc.Stats.SzsArchivesScanned;
    std::vector<uint8_t> dec;
    if (rawSzs.size() >= 16U && std::memcmp(rawSzs.data(), "LzS\x01", 4U) == 0) {
        dec = DecompressLzsIfNeeded(rawSzs);
    } else {
        dec = DecompressYaz0IfNeeded(rawSzs);
    }
    if (dec.empty()) return;
    // MSHD .bshdat shader containers wrap a standard PICA200 DVLB at
    // fixed offset 0x80 after the 128-byte MSHD header.
    if (dec.size() >= 0x84U && std::memcmp(dec.data(), "MSHD", 4U) == 0 &&
        std::memcmp(dec.data() + 0x80U, "DVLB", 4U) == 0) {
        EmitVertexJobsFromBytes(std::span<const uint8_t>(dec).subspan(0x80U),
                                acc.SeenVertexKeys, acc.VertexJobs, acc.Stats);
        return;
    }
    EmitVertexJobsFromBytes(dec, acc.SeenVertexKeys, acc.VertexJobs, acc.Stats);
    if (ExtractCmbMaterials(dec, acc.DeferredCmbMaterials, acc.Stats)) {
        acc.SawCmb = true;
    }
    std::vector<std::span<const uint8_t>> blobs;
    if (!ParseNarcBlobs(dec, blobs) && !ParseSarcBlobs(dec, blobs)) {
        if ((dec.size() >= 0x14U && std::memcmp(dec.data(), "CGFX", 4U) == 0) ||
            (dec.size() >= 0x38U && std::memcmp(dec.data(), "BCH\0", 4U) == 0) ||
            (dec.size() >= 0x40U && std::memcmp(dec.data(), "SPBD", 4U) == 0)) {
            blobs.push_back(dec);
        } else {
            return;
        }
    }

    std::unordered_set<uint64_t> seenInArchive;
    for (const auto& blob : blobs) {
        if (blob.size() >= 0x18U && std::memcmp(blob.data(), "FLYT", 4U) == 0) {
            acc.SawFlyt = true;
            continue;
        }
        if (blob.size() >= 0x40U && std::memcmp(blob.data(), "SPBD", 4U) == 0) {
            ExtractSpbdShaders(blob, acc.SeenVertexKeys, acc.VertexJobs, acc.FragRegs, acc.Stats);
            continue;
        }
        if (blob.size() >= 0x38U && std::memcmp(blob.data(), "BCH\0", 4U) == 0) {
            acc.SawBch = true;
            ++acc.Stats.CgfxFilesScanned;
            (void)ExtractBchMaterialRegs(blob, acc.DeferredBchMaterials, acc.BchLutAbs,
                                         acc.SawBchPointLight, acc.SawBchMultiLight,
                                         seenInArchive, acc.Stats);
            continue;
        }
        if (blob.size() < 0x14U || std::memcmp(blob.data(), "CGFX", 4U) != 0) continue;
        ++acc.Stats.CgfxFilesScanned;
        const size_t dataOff = ReadLe16(blob, 6U);
        if (!CheckRange(blob.size(), dataOff, 0x10U) ||
            std::memcmp(blob.data() + dataOff, "DATA", 4U) != 0) {
            continue;
        }
        if (ReadLe32(blob, dataOff + 8U) == 0U) continue;
        const size_t modelsDict = ReadRelPtr(blob, dataOff + 0x0CU);
        if (modelsDict == 0U) continue;
        const LutAbsMap lutAbs = ParseCgfxLutsAbs(blob);
        std::vector<DictEntry> models;
        if (!ParseCgfxDict(blob, modelsDict, models)) continue;
        std::vector<DictEntry> materials;
        for (const auto& model : models) {
            if (model.DataOffset == 0U ||
                !CheckRange(blob.size(), model.DataOffset, kCmdlMaterialsOffset + 8U) ||
                std::memcmp(blob.data() + model.DataOffset + 4U, "CMDL", 4U) != 0) {
                continue;
            }
            ++acc.Stats.ModelsScanned;
            const uint32_t matCount = ReadLe32(blob, model.DataOffset + kCmdlMaterialsOffset);
            if (matCount == 0U) continue;
            const size_t matDict = ReadRelPtr(blob, model.DataOffset + kCmdlMaterialsOffset + 4U);
            if (matDict == 0U || !ParseCgfxDict(blob, matDict, materials)) continue;
            for (const auto& mat : materials) {
                RegMap regs;
                bool isLit = false;
                if (!ExtractCgfxMaterial(blob, mat.DataOffset, lutAbs, regs, isLit)) continue;
                ++acc.Stats.MaterialsScanned;
                const uint64_t archiveHash = HashRegMap(regs);
                const uint32_t weight = seenInArchive.insert(archiveHash).second ? 1U : 0U;
                RegMap fogRegs = regs;
                for (auto& [k, v] : fogRegs) {
                    if (k == 0x0E0U) {
                        v = (v & ~7U) | 5U;
                        break;
                    }
                }
                acc.FragRegs.Add(std::move(fogRegs), weight > 0U ? weight + 1U : 0U);
                acc.FragRegs.Add(std::move(regs), weight);
            }
        }
    }
}

void MergeWorkerAccums(std::vector<ArchiveWorkerAccum>& accums,
                       std::unordered_set<uint64_t>& seenVertexKeys,
                       std::vector<StaticPrecompileShaderJob>& outJobs,
                       UniqueRegCollector& fragRegs,
                       StaticPrecompileExtractionStats& stats,
                       bool& sawFlyt,
                       bool& sawBch,
                       bool& sawCmb) {
    LutAbsMap mergedBchLuts;
    std::vector<DeferredCmbMaterial> allCmbMaterials;
    bool sawBchPointLight = false;
    bool sawBchMultiLight = false;
    for (auto& acc : accums) {
        stats.SzsArchivesScanned += acc.Stats.SzsArchivesScanned;
        stats.CgfxFilesScanned += acc.Stats.CgfxFilesScanned;
        stats.ModelsScanned += acc.Stats.ModelsScanned;
        stats.MaterialsScanned += acc.Stats.MaterialsScanned;
        stats.GenerationFailures += acc.Stats.GenerationFailures;
        sawFlyt = sawFlyt || acc.SawFlyt;
        sawBch = sawBch || acc.SawBch;
        sawCmb = sawCmb || acc.SawCmb;
        sawBchPointLight = sawBchPointLight || acc.SawBchPointLight;
        sawBchMultiLight = sawBchMultiLight || acc.SawBchMultiLight;
        for (const auto& kv : acc.BchLutAbs) {
            mergedBchLuts[kv.first] = kv.second;
        }
        for (auto& vj : acc.VertexJobs) {
            if (seenVertexKeys.insert(vj.Key).second) {
                outJobs.push_back(std::move(vj));
                ++stats.UniqueVertexJobs;
            }
        }
        for (const auto& item : acc.FragRegs.Items()) {
            fragRegs.Add(item.Regs, item.Weight, item.EmitExplicitDepth);
        }
        for (auto& cmbMat : acc.DeferredCmbMaterials) {
            allCmbMaterials.push_back(std::move(cmbMat));
        }
    }
    for (const auto& acc : accums) {
        for (const auto& mat : acc.DeferredBchMaterials) {
            FinalizeBchMaterial(mat, mergedBchLuts, sawBchPointLight, sawBchMultiLight, fragRegs);
        }
    }
    if (!allCmbMaterials.empty()) {
        FinalizeCmbMaterials(allCmbMaterials, fragRegs);
    }
}

} // namespace

bool ExtractStaticSm3dlShaders(const std::filesystem::path& romfsPath,
                               const std::filesystem::path& codeBinPath,
                               std::vector<StaticPrecompileShaderJob>& outJobs,
                               StaticPrecompileExtractionStats* outStats,
                               std::string* error) {
    return ExtractStaticSm3dlShadersWithOptions(
        romfsPath, codeBinPath, outJobs, StaticPrecompileExtractOptions{}, outStats, error);
}

bool ExtractStaticSm3dlShadersWithOptions(const std::filesystem::path& romfsPath,
                                          const std::filesystem::path& codeBinPath,
                                          std::vector<StaticPrecompileShaderJob>& outJobs,
                                          const StaticPrecompileExtractOptions& options,
                                          StaticPrecompileExtractionStats* outStats,
                                          std::string* error) {
    outJobs.clear();
    StaticPrecompileExtractionStats stats;
    std::unordered_set<uint64_t> seenVertexKeys;
    UniqueRegCollector fragRegs;

    const auto isCancelled = [&]() noexcept -> bool {
        return options.CancelRequested != nullptr &&
               options.CancelRequested->load(std::memory_order_acquire);
    };
    const auto maybeYield = [&](size_t index, size_t stride) {
        if (options.YieldCallback && (index % stride) == 0U) {
            options.YieldCallback();
        }
    };
    if (isCancelled()) {
        if (error != nullptr) *error = "cancelled";
        return false;
    }

    // 1. Scan code.bin (DVLB vertex programs + fixed eft/lyt/Mii fragment combiners).
    std::vector<uint8_t> codeBytes;
    if (!codeBinPath.empty()) {
        if (!ReadFileBytes(codeBinPath, codeBytes)) {
            if (error != nullptr) *error = "could not read code.bin: " + codeBinPath.string();
            return false;
        }
        EmitVertexJobsFromBytes(codeBytes, seenVertexKeys, outJobs, stats);
        CollectCodeBinFragmentRegs(codeBytes, fragRegs, stats.FoundCodeBinEftTable);
    }
    if (isCancelled()) {
        if (error != nullptr) *error = "cancelled";
        return false;
    }

    // 2. Scan romfs.bin (IVFC) or extracted directory for shader/material archives.
    bool sawFlyt = false;
    bool sawBch = false;
    bool sawCmb = false;
    std::error_code ec;
    if (std::filesystem::is_regular_file(romfsPath, ec)) {
        std::vector<char> ioBuf(256U << 10);
        std::ifstream img;
        img.rdbuf()->pubsetbuf(ioBuf.data(), static_cast<std::streamsize>(ioBuf.size()));
        img.open(romfsPath, std::ios::binary);
        if (!img) {
            if (error != nullptr) *error = "could not open romfs.bin: " + romfsPath.string();
            return false;
        }
        std::vector<RomfsSzsExtent> extents;
        if (!CollectIvfcSzsExtents(img, extents)) {
            if (error != nullptr) *error = "invalid IVFC romfs.bin header: " + romfsPath.string();
            return false;
        }
        const unsigned workers = options.SingleThreaded ? 1U : ExtractWorkerCount(extents.size());
        if (workers <= 1U) {
            ArchiveWorkerAccum acc;
            std::vector<uint8_t> buf;
            for (size_t idx = 0U; idx < extents.size(); ++idx) {
                if (isCancelled()) {
                    if (error != nullptr) *error = "cancelled";
                    return false;
                }
                maybeYield(idx, 4U);
                const auto& ext = extents[idx];
                if (ext.Size == 0U || ext.Size > (32ULL << 20)) continue;
                buf.resize(static_cast<size_t>(ext.Size));
                img.seekg(static_cast<std::streamoff>(ext.FileOffset));
                if (!img.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(ext.Size))) {
                    continue;
                }
                ProcessArchiveBuffer(buf, acc);
            }
            std::vector<ArchiveWorkerAccum> one;
            one.push_back(std::move(acc));
            MergeWorkerAccums(one, seenVertexKeys, outJobs, fragRegs, stats, sawFlyt, sawBch, sawCmb);
        } else {
            img.close();
            std::vector<ArchiveWorkerAccum> accums(workers);
            std::atomic<size_t> nextIdx{0U};
            std::vector<std::thread> threads;
            threads.reserve(workers);
            for (unsigned w = 0U; w < workers; ++w) {
                threads.emplace_back([&, w]() {
                    std::vector<char> localIoBuf(64U << 10);
                    std::ifstream localImg;
                    localImg.rdbuf()->pubsetbuf(localIoBuf.data(), static_cast<std::streamsize>(localIoBuf.size()));
                    localImg.open(romfsPath, std::ios::binary);
                    if (!localImg) return;
                    std::vector<uint8_t> buf;
                    auto& acc = accums[w];
                    for (;;) {
                        if (isCancelled()) break;
                        const size_t i = nextIdx.fetch_add(1U, std::memory_order_relaxed);
                        if (i >= extents.size()) break;
                        const auto& ext = extents[i];
                        if (ext.Size == 0U || ext.Size > (32ULL << 20)) continue;
                        buf.resize(static_cast<size_t>(ext.Size));
                        localImg.seekg(static_cast<std::streamoff>(ext.FileOffset));
                        if (!localImg.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(ext.Size))) {
                            continue;
                        }
                        ProcessArchiveBuffer(buf, acc);
                    }
                });
            }
            for (auto& t : threads) {
                t.join();
            }
            if (isCancelled()) {
                if (error != nullptr) *error = "cancelled";
                return false;
            }
            MergeWorkerAccums(accums, seenVertexKeys, outJobs, fragRegs, stats, sawFlyt, sawBch, sawCmb);
        }
    } else if (std::filesystem::is_directory(romfsPath, ec)) {
        std::vector<std::filesystem::path> szsFiles;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(romfsPath, ec)) {
            if (entry.is_regular_file() && HasPrecompileExtPath(entry.path())) {
                szsFiles.push_back(entry.path());
            }
        }
        std::sort(szsFiles.begin(), szsFiles.end());
        const unsigned workers = options.SingleThreaded ? 1U : ExtractWorkerCount(szsFiles.size());
        if (workers <= 1U) {
            ArchiveWorkerAccum acc;
            std::vector<uint8_t> buf;
            for (size_t idx = 0U; idx < szsFiles.size(); ++idx) {
                if (isCancelled()) {
                    if (error != nullptr) *error = "cancelled";
                    return false;
                }
                maybeYield(idx, 4U);
                if (ReadFileBytes(szsFiles[idx], buf)) {
                    ProcessArchiveBuffer(buf, acc);
                }
            }
            std::vector<ArchiveWorkerAccum> one;
            one.push_back(std::move(acc));
            MergeWorkerAccums(one, seenVertexKeys, outJobs, fragRegs, stats, sawFlyt, sawBch, sawCmb);
        } else {
            std::vector<ArchiveWorkerAccum> accums(workers);
            std::atomic<size_t> nextIdx{0U};
            std::vector<std::thread> threads;
            threads.reserve(workers);
            for (unsigned w = 0U; w < workers; ++w) {
                threads.emplace_back([&, w]() {
                    std::vector<uint8_t> buf;
                    auto& acc = accums[w];
                    for (;;) {
                        if (isCancelled()) break;
                        const size_t i = nextIdx.fetch_add(1U, std::memory_order_relaxed);
                        if (i >= szsFiles.size()) break;
                        if (ReadFileBytes(szsFiles[i], buf)) {
                            ProcessArchiveBuffer(buf, acc);
                        }
                    }
                });
            }
            for (auto& t : threads) {
                t.join();
            }
            if (isCancelled()) {
                if (error != nullptr) *error = "cancelled";
                return false;
            }
            MergeWorkerAccums(accums, seenVertexKeys, outJobs, fragRegs, stats, sawFlyt, sawBch, sawCmb);
        }
    } else {
        if (error != nullptr) *error = "romfs path not found: " + romfsPath.string();
        return false;
    }

    if (sawFlyt) {
        CollectNw4fFlytFragmentRegs(fragRegs);
    }
    if (sawCmb) {
        CollectCmbCodeBinAndUiFragmentRegs(codeBytes, fragRegs);
    }
    if (isCancelled()) {
        if (error != nullptr) *error = "cancelled";
        return false;
    }

    // 3. Translate every unique register set into GLSL 4.3 and deduplicate by ShaderTextKey.
    // H3D/BCH, NW4F/FLYT, and CMB titles commonly draw materials and 2D
    // overlays with non-default viewport depth offsets/ranges (e.g. polygon
    // offset, decals, or 2D UI draws with ZBuffering disabled), which triggers
    // the explicit `gl_FragDepth` specialized shader form in addition to
    // fixed-function raster depth. Emit both depth variants when BCH/FLYT/CMB
    // content is present while keeping pure CGFX/NW4C packs unchanged.
    const bool emitExplicitDepth = sawBch || sawFlyt || sawCmb;
    const auto& items = fragRegs.Items();
    struct TranslatedFrag {
        bool Ok = false;
        uint64_t Key = 0U;
        uint32_t Weight = 0U;
        std::string Source;
        bool ExplicitOk = false;
        uint64_t ExplicitKey = 0U;
        std::string ExplicitSource;
    };
    std::vector<TranslatedFrag> translatedFrags(items.size());
    const Sm3dlPicaFastMathDialect fastMathDialect = options.FastMathDialect;
    const auto translateOne = [&](size_t idx) {
        const auto& bucket = items[idx];
        auto packet = BaseFragmentPacket();
        for (const auto& [reg, val] : bucket.Regs) {
            if (reg < packet.Registers.size()) {
                packet.Registers[reg] = val;
            }
        }
        auto state = BaseFragmentState();
        for (unsigned unit = 0U; unit < 3U; ++unit) {
            state.Textures[unit].Enabled = ((packet.Registers[0x080U] >> unit) & 1U) != 0U;
        }
        state.Texture2UsesCoordinate1 = ((packet.Registers[0x080U] >> 13U) & 1U) != 0U;

        Sm3dlPicaGeneratedFragmentShader generated;
        std::string genErr;
        std::string translated;
        if (!GenerateSm3dlPicaFragmentShader(packet, state, generated, &genErr,
                                             Sm3dlPicaShaderBuildPurpose::OfflineSource,
                                             Sm3dlPicaTevMode::Specialized,
                                             fastMathDialect) ||
            !Fast::Renderer3ds::TranslatePicaShaderToOpenGl43(generated.Source, translated, &genErr)) {
            return;
        }
        auto& dst = translatedFrags[idx];
        dst.Ok = true;
        dst.Key = Fast::Deko3d::ShaderTextKey(Fast::Deko3d::ShaderStage::Fragment, translated);
        dst.Weight = bucket.Weight;
        dst.Source = std::move(translated);

        if (emitExplicitDepth && bucket.EmitExplicitDepth) {
            auto explicitState = state;
            explicitState.Viewport.NearPlane = 1.0F;
            Sm3dlPicaGeneratedFragmentShader explicitGen;
            std::string explicitTranslated;
            if (GenerateSm3dlPicaFragmentShader(packet, explicitState, explicitGen, &genErr,
                                                Sm3dlPicaShaderBuildPurpose::OfflineSource,
                                                Sm3dlPicaTevMode::Specialized,
                                                fastMathDialect) &&
                Fast::Renderer3ds::TranslatePicaShaderToOpenGl43(explicitGen.Source, explicitTranslated, &genErr)) {
                dst.ExplicitOk = true;
                dst.ExplicitKey =
                    Fast::Deko3d::ShaderTextKey(Fast::Deko3d::ShaderStage::Fragment, explicitTranslated);
                dst.ExplicitSource = std::move(explicitTranslated);
            }
        }
    };

    const unsigned genWorkers = options.SingleThreaded ? 1U : ExtractWorkerCount(items.size());
    if (genWorkers <= 1U) {
        for (size_t i = 0U; i < items.size(); ++i) {
            if (isCancelled()) {
                if (error != nullptr) *error = "cancelled";
                return false;
            }
            maybeYield(i, 8U);
            translateOne(i);
        }
    } else {
        std::atomic<size_t> nextIdx{0U};
        std::vector<std::thread> threads;
        threads.reserve(genWorkers);
        for (unsigned w = 0U; w < genWorkers; ++w) {
            threads.emplace_back([&]() {
                for (;;) {
                    if (isCancelled()) break;
                    const size_t i = nextIdx.fetch_add(1U, std::memory_order_relaxed);
                    if (i >= items.size()) break;
                    translateOne(i);
                }
            });
        }
        for (auto& t : threads) {
            t.join();
        }
        if (isCancelled()) {
            if (error != nullptr) *error = "cancelled";
            return false;
        }
    }

    std::unordered_map<uint64_t, size_t> fragKeyToIndex;
    fragKeyToIndex.reserve(emitExplicitDepth ? items.size() * 2U : items.size());
    auto pushFragJob = [&](uint64_t key, uint32_t weight, std::string&& source) {
        const auto existing = fragKeyToIndex.find(key);
        if (existing != fragKeyToIndex.end()) {
            outJobs[existing->second].PriorityWeight += weight;
        } else {
            fragKeyToIndex.emplace(key, outJobs.size());
            outJobs.push_back({Fast::Deko3d::ShaderStage::Fragment, key, weight, std::move(source)});
            ++stats.UniqueFragmentJobs;
        }
    };
    for (auto& item : translatedFrags) {
        if (!item.Ok) {
            ++stats.GenerationFailures;
            continue;
        }
        pushFragJob(item.Key, item.Weight, std::move(item.Source));
        if (item.ExplicitOk) {
            const uint32_t explicitWeight = item.Weight > 1U ? (item.Weight / 2U) : item.Weight;
            pushFragJob(item.ExplicitKey, explicitWeight, std::move(item.ExplicitSource));
        }
    }

    // 4. Always emit the 12 parametric (uber) fallback fragment programs used
    // by deko3d whenever a specialized stage is absent at runtime, so fast-pack
    // runs never drop draws even on late-game or procedural TEV combinations.
    for (unsigned index = 0U; index < 12U; ++index) {
        const bool lighting = index >= 8U || (index & 1U) != 0U;
        const bool integerTex0 = index >= 8U ? ((index - 8U) & 1U) != 0U : (index & 2U) != 0U;
        const bool procTex = index >= 8U ? ((index - 8U) & 2U) != 0U : (index & 4U) != 0U;
        const bool usesLuts = index < 8U;
        Sm3dlPicaGeneratedFragmentShader generated;
        std::string uberErr;
        if (!GenerateSm3dlPicaParametricBaseFragmentShader(
                lighting, integerTex0, generated, &uberErr, procTex, usesLuts, fastMathDialect)) {
            ++stats.GenerationFailures;
            continue;
        }
        std::string translated;
        if (!Fast::Renderer3ds::TranslatePicaShaderToOpenGl43(generated.Source, translated, &uberErr)) {
            ++stats.GenerationFailures;
            continue;
        }
        const uint64_t key = Fast::Deko3d::ShaderTextKey(Fast::Deko3d::ShaderStage::Fragment, translated);
        pushFragJob(key, 1000000U, std::move(translated));
    }

    // Deterministic order: Vertex shaders first, then higher-priority fragments first.
    std::sort(outJobs.begin(), outJobs.end(), [](const StaticPrecompileShaderJob& a, const StaticPrecompileShaderJob& b) {
        if (a.Stage != b.Stage) {
            return static_cast<uint32_t>(a.Stage) < static_cast<uint32_t>(b.Stage);
        }
        if (a.PriorityWeight != b.PriorityWeight) {
            return a.PriorityWeight > b.PriorityWeight;
        }
        return a.Key < b.Key;
    });

    if (outStats != nullptr) {
        *outStats = stats;
    }
    return !outJobs.empty();
}

bool WriteDeko3dShaderPack(const std::filesystem::path& packPath,
                           std::vector<CompiledShaderBlob> entries,
                           size_t* writtenCount,
                           std::string* error) {
    if (writtenCount != nullptr) *writtenCount = 0U;
    std::vector<CompiledShaderBlob> valid;
    valid.reserve(entries.size());
    for (auto& item : entries) {
        const auto scratch = Fast::Deko3d::DkshPerWarpScratchBytes(item.Dksh);
        if (!scratch.has_value() || *scratch > Fast::Deko3d::kPerWarpScratchBytes) {
            continue;
        }
        valid.push_back(std::move(item));
    }
    std::sort(valid.begin(), valid.end(), [](const CompiledShaderBlob& a, const CompiledShaderBlob& b) {
        return a.Key < b.Key;
    });
    // Deduplicate identical keys (keep first).
    valid.erase(std::unique(valid.begin(), valid.end(),
                            [](const CompiledShaderBlob& a, const CompiledShaderBlob& b) { return a.Key == b.Key; }),
                valid.end());

    const uint32_t count = static_cast<uint32_t>(valid.size());
    const uint32_t headerBytes = 16U;
    const uint32_t tableBytes = count * static_cast<uint32_t>(sizeof(Fast::Deko3d::ShaderPackEntry));
    uint64_t cursor = static_cast<uint64_t>(headerBytes) + tableBytes;
    std::vector<Fast::Deko3d::ShaderPackEntry> table(count);
    for (size_t i = 0U; i < valid.size(); ++i) {
        if (cursor > UINT32_MAX || valid[i].Dksh.size() > UINT32_MAX) {
            if (error != nullptr) *error = "shader pack exceeds 4 GiB";
            return false;
        }
        table[i].Key = valid[i].Key;
        table[i].Offset = static_cast<uint32_t>(cursor);
        table[i].Size = static_cast<uint32_t>(valid[i].Dksh.size());
        table[i].Stage = static_cast<uint32_t>(valid[i].Stage);
        table[i].Reserved = 0U;
        cursor += valid[i].Dksh.size();
    }

    std::error_code dirEc;
    std::filesystem::create_directories(packPath.parent_path(), dirEc);
    const std::filesystem::path tmpPath = packPath.string() + ".tmp";
    {
        std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
        if (!out) {
            if (error != nullptr) *error = "could not open temp shader pack for write";
            return false;
        }
        const uint32_t header[4] = {Fast::Deko3d::kShaderPackMagic, Fast::Deko3d::kShaderPackVersion, count, 0U};
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        if (!table.empty()) {
            out.write(reinterpret_cast<const char*>(table.data()),
                      static_cast<std::streamsize>(table.size() * sizeof(Fast::Deko3d::ShaderPackEntry)));
        }
        for (const auto& item : valid) {
            out.write(reinterpret_cast<const char*>(item.Dksh.data()),
                      static_cast<std::streamsize>(item.Dksh.size()));
        }
        out.close();
        if (!out) {
            std::error_code rmEc;
            std::filesystem::remove(tmpPath, rmEc);
            if (error != nullptr) *error = "short write on temp shader pack";
            return false;
        }
    }
    if (!AtomicRenameOverwrite(tmpPath, packPath, error)) {
        return false;
    }
    if (writtenCount != nullptr) *writtenCount = valid.size();
    return true;
}

size_t LoadPartialPrecompileLog(const std::filesystem::path& partPath,
                                std::vector<CompiledShaderBlob>& outEntries) {
    outEntries.clear();
    std::ifstream in(partPath, std::ios::binary);
    if (!in) return 0U;
    uint32_t header[2]{};
    if (!in.read(reinterpret_cast<char*>(header), sizeof(header))) return 0U;
    if (header[0] != kPartialLogMagic || header[1] != kPartialLogVersion) return 0U;

    size_t loaded = 0U;
    while (in.good()) {
        uint64_t key = 0U;
        uint32_t stage = 0U;
        uint32_t size = 0U;
        if (!in.read(reinterpret_cast<char*>(&key), sizeof(key)) ||
            !in.read(reinterpret_cast<char*>(&stage), sizeof(stage)) ||
            !in.read(reinterpret_cast<char*>(&size), sizeof(size))) {
            break;
        }
        if (stage > static_cast<uint32_t>(Fast::Deko3d::ShaderStage::Fragment) ||
            size < 24U || size > (4U << 20)) {
            break;
        }
        std::vector<uint8_t> dksh(size);
        if (!in.read(reinterpret_cast<char*>(dksh.data()), static_cast<std::streamsize>(size))) {
            break;
        }
        const auto scratch = Fast::Deko3d::DkshPerWarpScratchBytes(dksh);
        if (!scratch.has_value() || *scratch > Fast::Deko3d::kPerWarpScratchBytes) {
            continue;
        }
        outEntries.push_back({static_cast<Fast::Deko3d::ShaderStage>(stage), key, std::move(dksh)});
        ++loaded;
    }
    return loaded;
}

bool AppendPartialPrecompileLog(const std::filesystem::path& partPath,
                                std::span<const CompiledShaderBlob> entries) {
    if (entries.empty()) return true;
    std::error_code ec;
    std::filesystem::create_directories(partPath.parent_path(), ec);
    const bool exists = std::filesystem::is_regular_file(partPath, ec) &&
                        std::filesystem::file_size(partPath, ec) >= 8U;
    std::ofstream out(partPath, std::ios::binary | std::ios::app);
    if (!out) return false;
    if (!exists) {
        const uint32_t header[2] = {kPartialLogMagic, kPartialLogVersion};
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
    }
    for (const auto& item : entries) {
        const uint32_t stage = static_cast<uint32_t>(item.Stage);
        const uint32_t size = static_cast<uint32_t>(item.Dksh.size());
        out.write(reinterpret_cast<const char*>(&item.Key), sizeof(item.Key));
        out.write(reinterpret_cast<const char*>(&stage), sizeof(stage));
        out.write(reinterpret_cast<const char*>(&size), sizeof(size));
        out.write(reinterpret_cast<const char*>(item.Dksh.data()), static_cast<std::streamsize>(size));
    }
    out.flush();
    return static_cast<bool>(out);
}

bool ParseShaderPrecompileStampRecipeVersion(std::string_view stamp,
                                             uint32_t& outVersion) noexcept {
    outVersion = 0U;
    constexpr std::string_view kPrefix = "recipe=";
    if (!stamp.starts_with(kPrefix)) {
        return false;
    }
    const size_t spacePos = stamp.find(' ', kPrefix.size());
    if (spacePos == std::string_view::npos || spacePos == kPrefix.size()) {
        return false;
    }
    uint32_t existingVersion = 0U;
    for (size_t i = kPrefix.size(); i < spacePos; ++i) {
        const char ch = stamp[i];
        if (ch < '0' || ch > '9') {
            return false;
        }
        const uint32_t digit = static_cast<uint32_t>(ch - '0');
        if (existingVersion > (UINT32_MAX - digit) / 10U) {
            return false;
        }
        existingVersion = existingVersion * 10U + digit;
    }
    outVersion = existingVersion;
    return true;
}

void OrderPendingPrecompileJobs(std::vector<const StaticPrecompileShaderJob*>& pending,
                                bool prioritizeForUpdateCap) noexcept {
    if (!prioritizeForUpdateCap || pending.size() <= 1U) {
        return;
    }
    // Under a bounded update budget, compile parametric uber fallbacks first
    // (12 small stages so zero draws ever drop), then vertex stages (which
    // block on first draw), then specialized fragments by frequency weight.
    auto bucketOf = [](const StaticPrecompileShaderJob* j) noexcept -> uint8_t {
        if (j == nullptr) return 3U;
        if (j->Stage == Fast::Deko3d::ShaderStage::Fragment && j->PriorityWeight >= 1000000U) {
            return 0U;
        }
        if (j->Stage == Fast::Deko3d::ShaderStage::Vertex) {
            return 1U;
        }
        return 2U;
    };
    std::stable_sort(pending.begin(), pending.end(),
                     [&](const StaticPrecompileShaderJob* a, const StaticPrecompileShaderJob* b) noexcept {
                         const uint8_t ba = bucketOf(a);
                         const uint8_t bb = bucketOf(b);
                         if (ba != bb) return ba < bb;
                         if (a != nullptr && b != nullptr) {
                             if (a->PriorityWeight != b->PriorityWeight) {
                                 return a->PriorityWeight > b->PriorityWeight;
                             }
                             return a->Key < b->Key;
                         }
                         return a != nullptr;
                     });
}

std::string BuildShaderPrecompileStamp(std::string_view uamIdentity,
                                       bool fastMath,
                                       uint64_t romfsSize,
                                       uint64_t codeSize,
                                       uint32_t recipeVersion) {
    std::ostringstream oss;
    oss << "recipe=" << recipeVersion
        << " uam=" << (uamIdentity.empty() ? "none" : uamIdentity)
        << " fast=" << (fastMath ? 1 : 0)
        << " romfs=" << romfsSize
        << " code=" << codeSize << "\n";
    return oss.str();
}

bool ShaderPrecompileStampMatchesCompiler(std::string_view stamp,
                                          std::string_view uamIdentity,
                                          bool fastMath) {
    if (uamIdentity.empty()) {
        return false;
    }
    const std::string wantUam = " uam=" + std::string(uamIdentity) + " ";
    const std::string wantFast = fastMath ? " fast=1 " : " fast=0 ";
    return stamp.find(wantUam) != std::string_view::npos &&
           stamp.find(wantFast) != std::string_view::npos;
}

bool ShaderPrecompileStampIsCompatible(std::string_view stamp,
                                       std::string_view uamIdentity,
                                       bool fastMath,
                                       uint64_t romfsSize,
                                       uint64_t codeSize,
                                       uint32_t minCompatibleRecipeVersion,
                                       uint32_t currentRecipeVersion) {
    uint32_t existingVersion = 0U;
    if (!ParseShaderPrecompileStampRecipeVersion(stamp, existingVersion)) {
        return false;
    }
    const uint32_t effectiveMin =
        (minCompatibleRecipeVersion == 0U || minCompatibleRecipeVersion > currentRecipeVersion)
            ? currentRecipeVersion
            : minCompatibleRecipeVersion;
    if (existingVersion < effectiveMin || existingVersion > currentRecipeVersion) {
        return false;
    }
    return stamp == BuildShaderPrecompileStamp(uamIdentity, fastMath, romfsSize, codeSize, existingVersion);
}

double EstimatePrecompileRemainingSeconds(size_t doneVert,
                                          size_t remVert,
                                          double vertElapsedSec,
                                          size_t doneFrag,
                                          size_t remFrag,
                                          double fragElapsedSec) noexcept {
    constexpr double kVertToFragCostRatio = 4.0;
    if (remVert == 0U && remFrag == 0U) {
        return 0.0;
    }
    const bool haveVert = doneVert > 0U && vertElapsedSec > 0.0;
    const bool haveFrag = doneFrag > 0U && fragElapsedSec > 0.0;
    double avgVert = 0.0;
    double avgFrag = 0.0;
    if (haveVert && haveFrag) {
        avgVert = vertElapsedSec / static_cast<double>(doneVert);
        avgFrag = fragElapsedSec / static_cast<double>(doneFrag);
    } else if (haveVert) {
        avgVert = vertElapsedSec / static_cast<double>(doneVert);
        avgFrag = avgVert / kVertToFragCostRatio;
    } else if (haveFrag) {
        avgFrag = fragElapsedSec / static_cast<double>(doneFrag);
        avgVert = avgFrag * kVertToFragCostRatio;
    } else {
        return 0.0;
    }
    return static_cast<double>(remVert) * avgVert + static_cast<double>(remFrag) * avgFrag;
}

namespace {

struct SessionBackgroundUpgradeState {
    std::mutex Mutex;
    bool Armed = false;
    BackgroundShaderUpgradeConfig ArmedConfig{};
    BackgroundShaderPackUpgrader Upgrader;
};

SessionBackgroundUpgradeState& SessionBackgroundUpgrade() noexcept {
    static SessionBackgroundUpgradeState state;
    return state;
}

void ArmPendingBackgroundShaderPackUpgrade(BackgroundShaderUpgradeConfig config) {
    auto& state = SessionBackgroundUpgrade();
    std::lock_guard<std::mutex> lock(state.Mutex);
    state.ArmedConfig = std::move(config);
    state.Armed = true;
}

bool WriteTextFileAtomic(const std::filesystem::path& path, std::string_view text) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    const std::filesystem::path tmp = path.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            return false;
        }
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
        out.close();
        if (!out) {
            std::error_code rmEc;
            std::filesystem::remove(tmp, rmEc);
            return false;
        }
    }
    return AtomicRenameOverwrite(tmp, path, nullptr);
}

bool VerifyDkp1PackFile(const std::filesystem::path& packPath, size_t* outCount = nullptr) {
    if (outCount != nullptr) *outCount = 0U;
    std::vector<uint8_t> bytes;
    if (!ReadFileBytes(packPath, bytes)) {
        return false;
    }
    Fast::Deko3d::ShaderPackIndex index;
    if (!index.Parse(std::move(bytes), nullptr) || index.Count() == 0U) {
        return false;
    }
    if (outCount != nullptr) *outCount = index.Count();
    return true;
}

} // namespace

bool RunSwitchShaderPrecompileIfNeeded(const std::filesystem::path& switchRootDir,
                                       const std::filesystem::path& romfsPath,
                                       const std::filesystem::path& codeBinPath) {
#if !defined(__SWITCH__)
    (void)switchRootDir;
    (void)romfsPath;
    (void)codeBinPath;
    return true;
#else
    const auto readSwitchFlagDefaultOn = [&](const char* name) -> bool {
        if (std::FILE* f = std::fopen((switchRootDir / "config" / name).c_str(), "rb")) {
            const int ch = std::fgetc(f);
            std::fclose(f);
            return ch != '0';
        }
        return true;
    };
    const auto readFastMathV8Override = [&]() -> FastMathV8Override {
        if (std::FILE* f = std::fopen((switchRootDir / "config" / "shader_fast_v8").c_str(), "rb")) {
            const int ch = std::fgetc(f);
            std::fclose(f);
            if (ch == '0') return FastMathV8Override::ForceLegacyV7;
            if (ch == '1') return FastMathV8Override::ForceV8;
        }
        return FastMathV8Override::Auto;
    };

    const bool fastMath = readSwitchFlagDefaultOn("shader_fast");
    const FastMathV8Override v8Override = readFastMathV8Override();
    const std::filesystem::path cacheDir = switchRootDir / "shadercache";
    const std::filesystem::path packPath = cacheDir / (fastMath ? "deko3d-fast.pack" : "deko3d.pack");
    const std::filesystem::path stampPath = cacheDir / (fastMath ? "precompile-fast.stamp" : "precompile-exact.stamp");
    const std::filesystem::path partPath = cacheDir / (fastMath ? "deko3d-fast.pack.part" : "deko3d.pack.part");
    const std::filesystem::path partStampPath =
        cacheDir / (fastMath ? "precompile-fast.part.stamp" : "precompile-exact.part.stamp");
    const std::filesystem::path v8BgPartPath = cacheDir / "deko3d-fast.v8.part";
    const std::filesystem::path v8BgStampPath = cacheDir / "precompile-fast.v8.part.stamp";
    const std::filesystem::path compiledDir = cacheDir / "compiled";

    std::error_code ec;
    bool hasValidExistingPack = false;
    if (std::filesystem::is_regular_file(packPath, ec) && std::filesystem::file_size(packPath, ec) >= 16U) {
        uint32_t magic = 0U;
        std::ifstream pf(packPath, std::ios::binary);
        if (pf.read(reinterpret_cast<char*>(&magic), sizeof(magic)) &&
            magic == Fast::Deko3d::kShaderPackMagic) {
            hasValidExistingPack = true;
        }
    }
    std::string existingStamp;
    uint32_t existingStampRecipe = 0U;
    if (std::ifstream sf(stampPath, std::ios::binary); sf) {
        existingStamp.assign((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
        (void)ParseShaderPrecompileStampRecipeVersion(existingStamp, existingStampRecipe);
    }

    const auto applyExistingPackDialect = [&]() {
        const bool useV8 = ResolveFastMathV8Mode(
            fastMath, hasValidExistingPack, existingStampRecipe, v8Override);
        TevExpressions::SetFragmentFastMathV8Enabled(useV8);
        Fast::Deko3d::SetActiveFragmentFastMathV8(useV8);
        return useV8;
    };

    if (!Fast::Deko3d::ShaderCompilerOnConsole()) {
        (void)applyExistingPackDialect();
        return true;
    }
    if (!readSwitchFlagDefaultOn("shader_precompile")) {
        (void)applyExistingPackDialect();
        std::fprintf(stderr, "SM3DL_SHADER_PRECOMPILE skipped (config/shader_precompile=0)\n");
        return true;
    }
    if (!std::filesystem::exists(romfsPath, ec) || !std::filesystem::exists(codeBinPath, ec)) {
        (void)applyExistingPackDialect();
        return true;
    }
    const uint64_t romfsSize = std::filesystem::is_regular_file(romfsPath, ec)
                                   ? std::filesystem::file_size(romfsPath, ec)
                                   : 0U;
    const uint64_t codeSize = std::filesystem::is_regular_file(codeBinPath, ec)
                                  ? std::filesystem::file_size(codeBinPath, ec)
                                  : 0U;
    const std::string uamIdentity = Fast::Deko3d::ShaderCompilerIdentity();
    const bool forceFastV8Upgrade = (v8Override == FastMathV8Override::ForceV8);
    const uint32_t minCompatibleRecipe = EffectiveMinCompatibleShaderRecipeVersion(
        StarboardCtr::GetTitleIdentity().MinCompatibleShaderRecipeVersion, fastMath, forceFastV8Upgrade);

    // Fast path: stamp matches (or is within the title's compatible recipe range)
    // and pack file exists with a valid DKP1 header.
    bool updatingExistingPack = false;
    if (hasValidExistingPack && !existingStamp.empty()) {
        if (ShaderPrecompileStampIsCompatible(existingStamp, uamIdentity, fastMath, romfsSize, codeSize,
                                              minCompatibleRecipe)) {
            const bool useV8 = applyExistingPackDialect();
            // Clean any leftover boot partial logs from an earlier interrupted upgrade.
            std::error_code rmEc;
            std::filesystem::remove(partPath, rmEc);
            std::filesystem::remove(partStampPath, rmEc);
            if (existingStampRecipe >= kSwitchShaderPrecompileRecipeVersion) {
                std::filesystem::remove(v8BgPartPath, rmEc);
                std::filesystem::remove(v8BgStampPath, rmEc);
            } else if (ShouldStartBackgroundV8Upgrade(
                           true, true, readSwitchFlagDefaultOn("shader_bg_upgrade"), fastMath,
                           hasValidExistingPack, existingStampRecipe, v8Override)) {
                BackgroundShaderUpgradeConfig bgConfig{};
                bgConfig.CacheDir = cacheDir;
                bgConfig.RomfsPath = romfsPath;
                bgConfig.CodeBinPath = codeBinPath;
                bgConfig.UamIdentity = uamIdentity;
                bgConfig.RomfsSize = romfsSize;
                bgConfig.CodeSize = codeSize;
                bgConfig.ExistingRecipeVersion = existingStampRecipe;
                ArmPendingBackgroundShaderPackUpgrade(std::move(bgConfig));
                std::fprintf(stderr,
                             "SM3DL_SHADER_PRECOMPILE armed silent background v%u->v8 upgrade "
                             "(instant boot on legacy v7)\n",
                             existingStampRecipe);
            }
            std::fprintf(stderr, "SM3DL_SHADER_PRECOMPILE up to date (%s, recipe=%u fast_math_v8=%d)\n",
                         packPath.c_str(), existingStampRecipe, useV8 ? 1 : 0);
            return true;
        }
        updatingExistingPack = ShaderPrecompileStampMatchesCompiler(existingStamp, uamIdentity, fastMath);
    }

    const PrecompileBootBudget bootBudget = ComputePrecompileBootBudget(hasValidExistingPack);
    const bool compileV8 = fastMath && (v8Override != FastMathV8Override::ForceLegacyV7);
    const uint32_t targetRecipe = (fastMath && !compileV8) ? 7U : kSwitchShaderPrecompileRecipeVersion;
    TevExpressions::SetFragmentFastMathV8Enabled(compileV8);
    Fast::Deko3d::SetActiveFragmentFastMathV8(compileV8);
    const std::string expectedStamp = BuildShaderPrecompileStamp(
        uamIdentity, fastMath, romfsSize, codeSize, targetRecipe);

    // Remove stale partial log if compiler identity or stamp base changed.
    {
        std::ifstream psf(partStampPath, std::ios::binary);
        const std::string existingPartStamp = psf ? std::string((std::istreambuf_iterator<char>(psf)),
                                                                std::istreambuf_iterator<char>())
                                                  : std::string();
        if (existingPartStamp != expectedStamp) {
            std::error_code rmEc;
            std::filesystem::remove(partPath, rmEc);
            std::filesystem::create_directories(cacheDir, rmEc);
            std::ofstream out(partStampPath, std::ios::binary | std::ios::trunc);
            out << expectedStamp;
        }
    }

    const ScopedSwitchFastLoadBoost boostGuard(true);

    const auto totalStart = std::chrono::steady_clock::now();
    SwitchLoadingScreen::Instance().SetStage(
        "preparing_shaders",
        (updatingExistingPack || bootBudget.IsUpdate)
            ? "Updating shader cache: scanning game data..."
            : "First-time setup: scanning game data...");

    std::vector<StaticPrecompileShaderJob> jobs;
    StaticPrecompileExtractionStats extractStats;
    std::string extractError;
    if (!ExtractStaticSm3dlShaders(romfsPath, codeBinPath, jobs, &extractStats, &extractError)) {
        std::fprintf(stderr, "SM3DL_SHADER_PRECOMPILE scan skipped: %s\n", extractError.c_str());
        if (hasValidExistingPack) {
            (void)applyExistingPackDialect();
        }
        return true;
    }

    const double scanSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - totalStart).count();
    std::fprintf(stderr,
                 "SM3DL_SHADER_PRECOMPILE scanned szs=%zu cgfx=%zu mats=%zu vertex=%zu fragment=%zu (%.2fs)\n",
                 extractStats.SzsArchivesScanned, extractStats.CgfxFilesScanned,
                 extractStats.MaterialsScanned, extractStats.UniqueVertexJobs,
                 extractStats.UniqueFragmentJobs, scanSec);

    // Collect already-compiled shaders from any existing same-compiler pack (for fast
    // incremental OTA recipe upgrades), resumable partial log, and shadercache/compiled/.
    std::vector<CompiledShaderBlob> compiled;
    std::unordered_set<uint64_t> readyKeys;
    readyKeys.reserve(jobs.size());
    const char* compilerId = Fast::Deko3d::ShaderCompilerIdentity();
    if (compilerId != nullptr && compilerId[0] != '\0' &&
        hasValidExistingPack && !existingStamp.empty() &&
        ShaderPrecompileStampMatchesCompiler(existingStamp, compilerId, fastMath)) {
        std::vector<uint8_t> prevBytes;
        Fast::Deko3d::ShaderPackIndex prevIndex;
        if (ReadFileBytes(packPath, prevBytes) && prevIndex.Parse(std::move(prevBytes), nullptr)) {
            for (const auto& job : jobs) {
                Fast::Deko3d::ShaderStage foundStage = job.Stage;
                const auto blob = prevIndex.Find(job.Key, &foundStage);
                if (!blob.empty() && foundStage == job.Stage) {
                    const auto scratch = Fast::Deko3d::DkshPerWarpScratchBytes(blob);
                    if (scratch.has_value() && *scratch <= Fast::Deko3d::kPerWarpScratchBytes &&
                        readyKeys.insert(job.Key).second) {
                        compiled.push_back({job.Stage, job.Key,
                                            std::vector<uint8_t>(blob.begin(), blob.end())});
                    }
                }
            }
        }
    }
    {
        std::vector<CompiledShaderBlob> partial;
        LoadPartialPrecompileLog(partPath, partial);
        for (auto& entry : partial) {
            if (readyKeys.insert(entry.Key).second) {
                compiled.push_back(std::move(entry));
            }
        }
    }
    if (std::filesystem::is_directory(compiledDir, ec)) {
        if (compilerId != nullptr && compilerId[0] != '\0') {
            (void)Fast::Deko3d::ResetCompiledCacheForCompiler(compiledDir, compilerId);
        }
        for (const auto& job : jobs) {
            if (readyKeys.count(job.Key) != 0U) continue;
            char name[32];
            std::snprintf(name, sizeof(name), "%016llx.dksh", static_cast<unsigned long long>(job.Key));
            const std::filesystem::path existingPath = compiledDir / name;
            std::vector<uint8_t> bytes;
            if (ReadFileBytes(existingPath, bytes)) {
                const auto scratch = Fast::Deko3d::DkshPerWarpScratchBytes(bytes);
                if (scratch.has_value() && *scratch <= Fast::Deko3d::kPerWarpScratchBytes) {
                    readyKeys.insert(job.Key);
                    compiled.push_back({job.Stage, job.Key, std::move(bytes)});
                }
            }
        }
    }

    const size_t reusedCount = readyKeys.size();
    std::vector<const StaticPrecompileShaderJob*> pending;
    pending.reserve(jobs.size());
    for (const auto& job : jobs) {
        if (readyKeys.count(job.Key) == 0U) {
            pending.push_back(&job);
        }
    }
    OrderPendingPrecompileJobs(pending, bootBudget.IsUpdate);

    // Run UAM compilation on a dedicated 4 MiB stack thread (libnx main/std::thread
    // stacks are too small for Mesa/uam GLSL recursion) while checking appletMainLoop()
    // so HOME -> Close exits promptly.
    struct CompileCtx {
        const std::vector<const StaticPrecompileShaderJob*>* Pending = nullptr;
        std::vector<CompiledShaderBlob>* Compiled = nullptr;
        const std::filesystem::path* PartPath = nullptr;
        size_t TotalJobs = 0U;
        size_t AlreadyDone = 0U;
        bool UpdatingExistingPack = false;
        PrecompileBootBudget Budget{};
        std::chrono::steady_clock::time_point TotalStart{};
        std::atomic<bool> Cancel{false};
        std::atomic<bool> BudgetReached{false};
        std::atomic<bool> Done{false};
        std::atomic<size_t> CompiledOk{0U};
        std::atomic<size_t> CompiledFailed{0U};
    };

    CompileCtx ctx;
    ctx.Pending = &pending;
    ctx.Compiled = &compiled;
    ctx.PartPath = &partPath;
    ctx.TotalJobs = jobs.size();
    ctx.AlreadyDone = reusedCount;
    ctx.UpdatingExistingPack = updatingExistingPack || bootBudget.IsUpdate;
    ctx.Budget = bootBudget;
    ctx.TotalStart = totalStart;

    if (!pending.empty()) {
        const double preCompileElapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - totalStart).count();
        if (ShouldStopPrecompileForBudget(bootBudget, preCompileElapsed)) {
            ctx.BudgetReached.store(true, std::memory_order_release);
        } else {
            auto workerEntry = [](void* arg) {
                auto* c = static_cast<CompileCtx*>(arg);
                std::vector<CompiledShaderBlob> batch;
                batch.reserve(64U);
                const size_t total = std::max<size_t>(1U, c->TotalJobs);
                const size_t pendingTotal = c->Pending->size();
                size_t pendingVert = 0U;
                size_t pendingFrag = 0U;
                for (const StaticPrecompileShaderJob* j : *c->Pending) {
                    if (j->Stage == Fast::Deko3d::ShaderStage::Vertex) {
                        ++pendingVert;
                    } else {
                        ++pendingFrag;
                    }
                }
                size_t doneVert = 0U;
                size_t doneFrag = 0U;
                double vertElapsedSec = 0.0;
                double fragElapsedSec = 0.0;
                const auto compileStart = std::chrono::steady_clock::now();
                auto lastUiUpdate = compileStart - std::chrono::milliseconds(200);
                for (size_t i = 0U; i < pendingTotal; ++i) {
                    if (c->Cancel.load(std::memory_order_acquire)) break;
                    const auto iterStart = std::chrono::steady_clock::now();
                    const double totalElapsedBefore =
                        std::chrono::duration<double>(iterStart - c->TotalStart).count();
                    if (ShouldStopPrecompileForBudget(c->Budget, totalElapsedBefore)) {
                        c->BudgetReached.store(true, std::memory_order_release);
                        break;
                    }
                    const StaticPrecompileShaderJob* job = (*c->Pending)[i];
                    std::vector<uint8_t> dksh;
                    if (Fast::Deko3d::CompileGlslStageToDksh(job->Stage, job->Glsl, dksh)) {
                        const auto scratch = Fast::Deko3d::DkshPerWarpScratchBytes(dksh);
                        if (scratch.has_value() && *scratch <= Fast::Deko3d::kPerWarpScratchBytes) {
                            batch.push_back({job->Stage, job->Key, dksh});
                            c->Compiled->push_back({job->Stage, job->Key, std::move(dksh)});
                            c->CompiledOk.fetch_add(1U, std::memory_order_relaxed);
                        } else {
                            c->CompiledFailed.fetch_add(1U, std::memory_order_relaxed);
                        }
                    } else {
                        c->CompiledFailed.fetch_add(1U, std::memory_order_relaxed);
                    }
                    const auto now = std::chrono::steady_clock::now();
                    const double stageSec = std::chrono::duration<double>(now - iterStart).count();
                    if (job->Stage == Fast::Deko3d::ShaderStage::Vertex) {
                        ++doneVert;
                        vertElapsedSec += stageSec;
                    } else {
                        ++doneFrag;
                        fragElapsedSec += stageSec;
                    }
                    if (batch.size() >= 64U) {
                        (void)AppendPartialPrecompileLog(*c->PartPath, batch);
                        batch.clear();
                    }
                    const bool isLast = (i + 1U == pendingTotal);
                    if (isLast || (now - lastUiUpdate) >= std::chrono::milliseconds(100)) {
                        lastUiUpdate = now;
                        const size_t doneNow = c->AlreadyDone + i + 1U;
                        const double totalElapsedNow =
                            std::chrono::duration<double>(now - c->TotalStart).count();
                        const float jobRatio = static_cast<float>(doneNow) / static_cast<float>(total);
                        const float progressRatio =
                            c->Budget.MaxWallSeconds > 0.0
                                ? std::max(jobRatio,
                                           static_cast<float>(std::clamp(
                                               totalElapsedNow / c->Budget.MaxWallSeconds, 0.0, 1.0)))
                                : jobRatio;
                        const unsigned pct = static_cast<unsigned>(
                            std::clamp(progressRatio, 0.0F, 1.0F) * 100.0F);
                        const float barFrac = 0.07F + 0.78F * std::clamp(progressRatio, 0.0F, 1.0F);
                        char detail[112];
                        const double elapsed = std::chrono::duration<double>(now - compileStart).count();
                        const size_t remaining = pendingTotal - (i + 1U);
                        const char* phaseLabel =
                            c->UpdatingExistingPack ? "Updating shader cache" : "First-time setup";
                        if (i + 1U >= 12U && remaining > 0U && elapsed >= 0.5) {
                            double remSec = EstimatePrecompileRemainingSeconds(
                                doneVert, pendingVert - doneVert, vertElapsedSec,
                                doneFrag, pendingFrag - doneFrag, fragElapsedSec);
                            if (c->Budget.MaxWallSeconds > 0.0) {
                                const double remCap = std::max(0.0, c->Budget.MaxWallSeconds - totalElapsedNow);
                                remSec = std::min(remSec, remCap);
                            }
                            const unsigned eta = static_cast<unsigned>(std::max(1.0, std::ceil(remSec)));
                            std::snprintf(detail, sizeof(detail),
                                          "%s: %u%% (%zu / %zu) - ~%us left",
                                          phaseLabel, pct, doneNow, total, eta);
                        } else {
                            std::snprintf(detail, sizeof(detail),
                                          "%s: %u%% (%zu / %zu)",
                                          phaseLabel, pct, doneNow, total);
                        }
                        SwitchLoadingScreen::Instance().SetProgress(barFrac, detail);
                    }
                }
                if (!batch.empty()) {
                    (void)AppendPartialPrecompileLog(*c->PartPath, batch);
                    batch.clear();
                }
                c->Done.store(true, std::memory_order_release);
            };

            Thread worker{};
            if (R_SUCCEEDED(threadCreate(&worker, workerEntry, &ctx, nullptr, 4U << 20, 0x2C, -2)) &&
                R_SUCCEEDED(svcSetThreadCoreMask(worker.handle, -1, 0x7)) &&
                R_SUCCEEDED(threadStart(&worker))) {
                while (!ctx.Done.load(std::memory_order_acquire)) {
                    if (!appletMainLoop()) {
                        ctx.Cancel.store(true, std::memory_order_release);
                        break;
                    }
                    svcSleepThread(25'000'000ULL);
                }
                threadWaitForExit(&worker);
                threadClose(&worker);
            } else {
                std::fprintf(stderr, "SM3DL_SHADER_PRECOMPILE failed to start 4 MiB compile thread\n");
                return true;
            }
        }
    }

    if (ctx.Cancel.load(std::memory_order_acquire)) {
        std::fprintf(stderr, "SM3DL_SHADER_PRECOMPILE interrupted by HOME close (progress saved)\n");
        return false;
    }

    const bool budgetCapped = ctx.BudgetReached.load(std::memory_order_acquire);
    if (budgetCapped && compiled.empty() && hasValidExistingPack) {
        (void)applyExistingPackDialect();
        std::fprintf(stderr,
                     "SM3DL_SHADER_PRECOMPILE update budget (%.0fs) reached before first compile; "
                     "keeping existing pack\n",
                     bootBudget.MaxWallSeconds);
        return true;
    }

    SwitchLoadingScreen::Instance().SetProgress(0.86F, "Saving shader cache...");
    size_t packEntries = 0U;
    std::string writeErr;
    if (!WriteDeko3dShaderPack(packPath, std::move(compiled), &packEntries, &writeErr)) {
        std::fprintf(stderr, "SM3DL_SHADER_PRECOMPILE write failed: %s\n", writeErr.c_str());
        return true;
    }

    {
        std::ofstream sf(stampPath, std::ios::binary | std::ios::trunc);
        sf << expectedStamp;
    }
    std::error_code rmEc;
    std::filesystem::remove(partPath, rmEc);
    std::filesystem::remove(partStampPath, rmEc);
    if (targetRecipe >= kSwitchShaderPrecompileRecipeVersion) {
        std::filesystem::remove(v8BgPartPath, rmEc);
        std::filesystem::remove(v8BgStampPath, rmEc);
    }

    const double totalSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - totalStart).count();
    const uint64_t packBytes = std::filesystem::file_size(packPath, ec);
    const size_t compiledNow = ctx.CompiledOk.load(std::memory_order_relaxed);
    const size_t remainingAfterCap =
        pending.size() > compiledNow ? (pending.size() - compiledNow) : 0U;
    std::fprintf(stderr,
                 "SM3DL_SHADER_PRECOMPILE complete: entries=%zu compiled=%zu reused=%zu failed=%zu "
                 "pack_kib=%llu elapsed_s=%.2f update_budget_capped=%d remaining=%zu fast_math_v8=%d\n",
                 packEntries, compiledNow, reusedCount,
                 ctx.CompiledFailed.load(std::memory_order_relaxed),
                 static_cast<unsigned long long>(packBytes >> 10), totalSec,
                 budgetCapped ? 1 : 0, remainingAfterCap, compileV8 ? 1 : 0);
    return true;
#endif
}

BackgroundShaderPackUpgrader::~BackgroundShaderPackUpgrader() {
    Shutdown();
}

bool BackgroundShaderPackUpgrader::Start(BackgroundShaderUpgradeConfig config) {
    Shutdown();
    if (config.CacheDir.empty() || config.RomfsPath.empty()) {
        return false;
    }
    mConfig = std::move(config);
    mPacing = mConfig.Pacing;
    mStartTime = std::chrono::steady_clock::now();
    mCancel.store(false, std::memory_order_release);
    mRunning.store(true, std::memory_order_release);
    mDone.store(false, std::memory_order_release);
    mPendingStartToast.store(false, std::memory_order_release);
    mStarted.store(true, std::memory_order_release);
    mCompleted.store(false, std::memory_order_release);
    mSwappedToV8.store(false, std::memory_order_release);
    mCancelled.store(false, std::memory_order_release);
    mFailed.store(false, std::memory_order_release);
    mTotalJobs.store(0U, std::memory_order_release);
    mReusedFromExistingPack.store(0U, std::memory_order_release);
    mResumedFromPart.store(0U, std::memory_order_release);
    mCompiledThisRun.store(0U, std::memory_order_release);
    mFailedCompiles.store(0U, std::memory_order_release);
    mPacingYields.store(0U, std::memory_order_release);
    mBusyContentionYields.store(0U, std::memory_order_release);
    mHasFrameTiming.store(false, std::memory_order_release);
    mLastDtMicros.store(0U, std::memory_order_release);
    mInTransitionOrLoad.store(false, std::memory_order_release);
    mHdPackOrAutoSaveBusy.store(false, std::memory_order_release);
    mConsecutiveSteadyFrames.store(0U, std::memory_order_release);

#if defined(__SWITCH__)
    auto* thread = new Thread{};
    // Pin strictly off Core 0 (Game) and Core 2 (Render) onto spare/service
    // Core 1 at lowest Horizon priority (0x3B, attempting 0x3C when allowed),
    // with a 4 MiB stack for Mesa/UAM GLSL recursion.
    if (R_SUCCEEDED(threadCreate(thread, &BackgroundShaderPackUpgrader::SwitchWorkerEntry, this, nullptr,
                                 4U << 20, 0x3B, 1))) {
        (void)svcSetThreadPriority(thread->handle, 0x3C);
        if (R_FAILED(svcSetThreadCoreMask(thread->handle, 1, 0x2))) {
            (void)svcSetThreadCoreMask(thread->handle, 1, 0x6);
        }
        if (R_SUCCEEDED(threadStart(thread))) {
            mSwitchThread = thread;
            mSwitchThreadStarted = true;
            return true;
        }
        threadClose(thread);
    }
    delete thread;
    mRunning.store(false, std::memory_order_release);
    mDone.store(true, std::memory_order_release);
    mFailed.store(true, std::memory_order_release);
    return false;
#else
    mHostThread = std::thread([this]() { WorkerMain(); });
    return true;
#endif
}

void BackgroundShaderPackUpgrader::Shutdown() noexcept {
    {
        std::lock_guard<std::mutex> lock(mWakeMutex);
        mCancel.store(true, std::memory_order_release);
    }
    mWakeCv.notify_all();
#if defined(__SWITCH__)
    if (mSwitchThreadStarted && mSwitchThread != nullptr) {
        auto* thread = static_cast<Thread*>(mSwitchThread);
        threadWaitForExit(thread);
        threadClose(thread);
        delete thread;
        mSwitchThread = nullptr;
        mSwitchThreadStarted = false;
    }
#else
    if (mHostThread.joinable()) {
        mHostThread.join();
    }
#endif
    mRunning.store(false, std::memory_order_release);
}

void BackgroundShaderPackUpgrader::NotifyFrameTiming(double dtMs,
                                                     bool inTransitionOrLoad,
                                                     bool hdPackOrAutoSaveBusy) noexcept {
    const double clampedMs = (dtMs >= 0.0 && dtMs < 60000.0) ? dtMs : 60000.0;
    const uint64_t micros = static_cast<uint64_t>(clampedMs * 1000.0);
    mLastDtMicros.store(micros, std::memory_order_release);
    mInTransitionOrLoad.store(inTransitionOrLoad, std::memory_order_release);
    mHdPackOrAutoSaveBusy.store(hdPackOrAutoSaveBusy, std::memory_order_release);
    const bool unsteady = (clampedMs > mPacing.MaxSteadyFrameMs) || inTransitionOrLoad || hdPackOrAutoSaveBusy;
    if (unsteady) {
        mConsecutiveSteadyFrames.store(0U, std::memory_order_release);
    } else {
        const uint32_t cur = mConsecutiveSteadyFrames.load(std::memory_order_relaxed);
        if (cur < 1000000U) {
            mConsecutiveSteadyFrames.store(cur + 1U, std::memory_order_release);
        }
    }
    mHasFrameTiming.store(true, std::memory_order_release);
}

bool BackgroundShaderPackUpgrader::IsRunning() const noexcept {
    return mRunning.load(std::memory_order_acquire);
}

bool BackgroundShaderPackUpgrader::IsDone() const noexcept {
    return mDone.load(std::memory_order_acquire);
}

BackgroundShaderUpgradeStats BackgroundShaderPackUpgrader::SnapshotStats() const noexcept {
    BackgroundShaderUpgradeStats s{};
    s.Started = mStarted.load(std::memory_order_acquire);
    s.Completed = mCompleted.load(std::memory_order_acquire);
    s.SwappedToV8 = mSwappedToV8.load(std::memory_order_acquire);
    s.Cancelled = mCancelled.load(std::memory_order_acquire);
    s.Failed = mFailed.load(std::memory_order_acquire);
    s.TotalJobs = mTotalJobs.load(std::memory_order_acquire);
    s.ReusedFromExistingPack = mReusedFromExistingPack.load(std::memory_order_acquire);
    s.ResumedFromPart = mResumedFromPart.load(std::memory_order_acquire);
    s.CompiledThisRun = mCompiledThisRun.load(std::memory_order_acquire);
    s.FailedCompiles = mFailedCompiles.load(std::memory_order_acquire);
    s.PacingYields = mPacingYields.load(std::memory_order_acquire);
    s.BusyContentionYields = mBusyContentionYields.load(std::memory_order_acquire);
    return s;
}

bool BackgroundShaderPackUpgrader::ConsumePendingStartToast() noexcept {
    return mPendingStartToast.exchange(false, std::memory_order_acq_rel);
}

void BackgroundShaderPackUpgrader::SwitchWorkerEntry(void* arg) {
    static_cast<BackgroundShaderPackUpgrader*>(arg)->WorkerMain();
}

bool BackgroundShaderPackUpgrader::SleepInterruptible(uint32_t ms) {
    if (mCancel.load(std::memory_order_acquire)) {
        return false;
    }
    if (ms == 0U) {
        return true;
    }
    std::unique_lock<std::mutex> lock(mWakeMutex);
    mWakeCv.wait_for(lock, std::chrono::milliseconds(ms), [this]() {
        return mCancel.load(std::memory_order_acquire);
    });
    return !mCancel.load(std::memory_order_acquire);
}

bool BackgroundShaderPackUpgrader::IsPacingBusyNow() const noexcept {
    if (mConfig.RespectLiveUamBusy && Fast::Deko3d::IsLiveShaderCompileBusy()) {
        return true;
    }
    if (!mHasFrameTiming.load(std::memory_order_acquire)) {
        return mPacing.SteadyFramesRequired > 0U;
    }
    const double dtMs = static_cast<double>(mLastDtMicros.load(std::memory_order_acquire)) / 1000.0;
    if (dtMs > mPacing.MaxSteadyFrameMs ||
        mInTransitionOrLoad.load(std::memory_order_acquire) ||
        mHdPackOrAutoSaveBusy.load(std::memory_order_acquire)) {
        return true;
    }
    return mConsecutiveSteadyFrames.load(std::memory_order_acquire) < mPacing.SteadyFramesRequired;
}

bool BackgroundShaderPackUpgrader::WaitUntilPacingAllowsWork() {
    while (!mCancel.load(std::memory_order_acquire)) {
        const double elapsedSec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - mStartTime).count();
        if (mPacing.BootGraceSeconds > 0.0 && elapsedSec < mPacing.BootGraceSeconds) {
            const uint32_t remMs = static_cast<uint32_t>(
                std::max(1.0, (mPacing.BootGraceSeconds - elapsedSec) * 1000.0));
            const uint32_t chunk = std::min(remMs, std::max<uint32_t>(1U, mPacing.BusyBackoffMs));
            if (!SleepInterruptible(chunk)) {
                return false;
            }
            continue;
        }
        if (IsPacingBusyNow()) {
            mPacingYields.fetch_add(1U, std::memory_order_relaxed);
            if (!SleepInterruptible(std::max<uint32_t>(1U, mPacing.BusyBackoffMs))) {
                return false;
            }
            continue;
        }
        return true;
    }
    return false;
}

void BackgroundShaderPackUpgrader::WorkerMain() {
    struct DoneGuard {
        BackgroundShaderPackUpgrader* Self;
        ~DoneGuard() {
            Self->mRunning.store(false, std::memory_order_release);
            Self->mDone.store(true, std::memory_order_release);
        }
    } doneGuard{this};

    const std::filesystem::path packPath = mConfig.CacheDir / "deko3d-fast.pack";
    const std::filesystem::path stampPath = mConfig.CacheDir / "precompile-fast.stamp";
    const std::filesystem::path v8PartPath = mConfig.CacheDir / "deko3d-fast.v8.part";
    const std::filesystem::path v8PartStampPath = mConfig.CacheDir / "precompile-fast.v8.part.stamp";
    const std::filesystem::path v8StagedPackPath = mConfig.CacheDir / "deko3d-fast.v8.dkp1.tmp";
    const std::string expectedV8Stamp = BuildShaderPrecompileStamp(
        mConfig.UamIdentity, true, mConfig.RomfsSize, mConfig.CodeSize, kSwitchShaderPrecompileRecipeVersion);

    if (!WaitUntilPacingAllowsWork()) {
        mCancelled.store(true, std::memory_order_release);
        return;
    }

    // Crash-recovery fast path: if a prior session already finalized a valid
    // DKP1 pack into deko3d-fast.v8.part with a matching v8 stamp and was
    // interrupted before renaming, complete the atomic swap right away.
    {
        std::string existingPartStamp;
        if (std::ifstream psf(v8PartStampPath, std::ios::binary); psf) {
            existingPartStamp.assign((std::istreambuf_iterator<char>(psf)), std::istreambuf_iterator<char>());
        }
        size_t prebuiltCount = 0U;
        if (existingPartStamp == expectedV8Stamp && VerifyDkp1PackFile(v8PartPath, &prebuiltCount)) {
            std::string renameErr;
            if (AtomicRenameOverwrite(v8PartPath, packPath, &renameErr) &&
                AtomicRenameOverwrite(v8PartStampPath, stampPath, &renameErr)) {
                mTotalJobs.store(prebuiltCount, std::memory_order_release);
                mSwappedToV8.store(true, std::memory_order_release);
                mCompleted.store(true, std::memory_order_release);
                std::fprintf(stderr, "SM3DL_SHADER_BG_UPGRADE finalized staged v8 pack (%zu entries)\n",
                             prebuiltCount);
                return;
            }
        }
    }

    // Fire the one-shot compact toast right as the background upgrade begins.
    mPendingStartToast.store(true, std::memory_order_release);
    if (mConfig.OnToast) {
        mConfig.OnToast("Updating shaders");
    }

    // Extract v8 shader set offline with explicit ForceFastV8 dialect so live
    // gameplay threads stay 100% isolated on legacy v7 without touching globals.
    std::vector<StaticPrecompileShaderJob> jobs;
    StaticPrecompileExtractionStats extractStats{};
    std::string extractErr;
    StaticPrecompileExtractOptions extractOpts{};
    extractOpts.FastMathDialect = Sm3dlPicaFastMathDialect::ForceFastV8;
    extractOpts.SingleThreaded = true;
    extractOpts.CancelRequested = &mCancel;
    extractOpts.YieldCallback = [this]() { (void)WaitUntilPacingAllowsWork(); };
    if (!ExtractStaticSm3dlShadersWithOptions(mConfig.RomfsPath, mConfig.CodeBinPath, jobs, extractOpts,
                                              &extractStats, &extractErr)) {
        if (mCancel.load(std::memory_order_acquire)) {
            mCancelled.store(true, std::memory_order_release);
        } else {
            mFailed.store(true, std::memory_order_release);
            std::fprintf(stderr, "SM3DL_SHADER_BG_UPGRADE scan skipped: %s\n", extractErr.c_str());
        }
        return;
    }
    mTotalJobs.store(jobs.size(), std::memory_order_release);

    // Ensure resumable v8 partial stamp matches target v8 stamp; wipe stale part if not.
    {
        std::string existingPartStamp;
        if (std::ifstream psf(v8PartStampPath, std::ios::binary); psf) {
            existingPartStamp.assign((std::istreambuf_iterator<char>(psf)), std::istreambuf_iterator<char>());
        }
        if (existingPartStamp != expectedV8Stamp) {
            std::error_code rmEc;
            std::filesystem::remove(v8PartPath, rmEc);
            if (!WriteTextFileAtomic(v8PartStampPath, expectedV8Stamp)) {
                mFailed.store(true, std::memory_order_release);
                return;
            }
        }
    }

    // Reuse any bit-identical stages (e.g. vertex shaders & 12 parametric ubers)
    // from the existing read-only pack, plus any resumable progress from
    // deko3d-fast.v8.part.
    std::vector<CompiledShaderBlob> compiled;
    compiled.reserve(jobs.size());
    std::unordered_set<uint64_t> readyKeys;
    readyKeys.reserve(jobs.size());
    std::unordered_map<uint64_t, Fast::Deko3d::ShaderStage> jobStages;
    jobStages.reserve(jobs.size());
    for (const auto& j : jobs) {
        jobStages.emplace(j.Key, j.Stage);
    }

    size_t reusedFromPack = 0U;
    {
        std::vector<uint8_t> prevBytes;
        Fast::Deko3d::ShaderPackIndex prevIndex;
        if (ReadFileBytes(packPath, prevBytes) && prevIndex.Parse(std::move(prevBytes), nullptr)) {
            for (const auto& job : jobs) {
                Fast::Deko3d::ShaderStage foundStage = job.Stage;
                const auto blob = prevIndex.Find(job.Key, &foundStage);
                if (!blob.empty() && foundStage == job.Stage) {
                    const auto scratch = Fast::Deko3d::DkshPerWarpScratchBytes(blob);
                    if (scratch.has_value() && *scratch <= Fast::Deko3d::kPerWarpScratchBytes &&
                        readyKeys.insert(job.Key).second) {
                        compiled.push_back({job.Stage, job.Key,
                                            std::vector<uint8_t>(blob.begin(), blob.end())});
                        ++reusedFromPack;
                    }
                }
            }
        }
    }
    mReusedFromExistingPack.store(reusedFromPack, std::memory_order_release);

    size_t resumedFromPart = 0U;
    {
        std::vector<CompiledShaderBlob> partial;
        LoadPartialPrecompileLog(v8PartPath, partial);
        for (auto& entry : partial) {
            const auto it = jobStages.find(entry.Key);
            if (it != jobStages.end() && it->second == entry.Stage && readyKeys.insert(entry.Key).second) {
                compiled.push_back(std::move(entry));
                ++resumedFromPart;
            }
        }
    }
    mResumedFromPart.store(resumedFromPart, std::memory_order_release);

    std::vector<const StaticPrecompileShaderJob*> pending;
    pending.reserve(jobs.size());
    for (const auto& job : jobs) {
        if (readyKeys.count(job.Key) == 0U) {
            pending.push_back(&job);
        }
    }
    OrderPendingPrecompileJobs(pending, true);

    std::vector<CompiledShaderBlob> batch;
    batch.reserve(8U);
    for (size_t i = 0U; i < pending.size(); ++i) {
        if (!WaitUntilPacingAllowsWork()) {
            break;
        }
        const StaticPrecompileShaderJob* job = pending[i];
        std::vector<uint8_t> dksh;
        bool busy = false;
        const bool ok = mConfig.CompileStage
                            ? mConfig.CompileStage(job->Stage, job->Glsl, dksh, busy)
                            : Fast::Deko3d::TryCompileGlslStageToDkshBackground(job->Stage, job->Glsl, dksh, busy);
        if (busy) {
            mBusyContentionYields.fetch_add(1U, std::memory_order_relaxed);
            if (!SleepInterruptible(std::max<uint32_t>(1U, mPacing.BusyBackoffMs))) {
                break;
            }
            --i;
            continue;
        }
        if (ok) {
            const auto scratch = Fast::Deko3d::DkshPerWarpScratchBytes(dksh);
            if (scratch.has_value() && *scratch <= Fast::Deko3d::kPerWarpScratchBytes) {
                batch.push_back({job->Stage, job->Key, dksh});
                compiled.push_back({job->Stage, job->Key, std::move(dksh)});
                mCompiledThisRun.fetch_add(1U, std::memory_order_relaxed);
            } else {
                mFailedCompiles.fetch_add(1U, std::memory_order_relaxed);
            }
        } else {
            mFailedCompiles.fetch_add(1U, std::memory_order_relaxed);
        }
        if (batch.size() >= 8U) {
            (void)AppendPartialPrecompileLog(v8PartPath, batch);
            batch.clear();
        }
        if (i + 1U < pending.size() && mPacing.InterCompilePauseMs > 0U) {
            if (!SleepInterruptible(mPacing.InterCompilePauseMs)) {
                break;
            }
        }
    }

    if (!batch.empty()) {
        (void)AppendPartialPrecompileLog(v8PartPath, batch);
        batch.clear();
    }

    if (mCancel.load(std::memory_order_acquire)) {
        mCancelled.store(true, std::memory_order_release);
        std::fprintf(stderr,
                     "SM3DL_SHADER_BG_UPGRADE paused on exit (compiled=%zu resumed=%zu reused=%zu/%zu saved to %s)\n",
                     mCompiledThisRun.load(std::memory_order_relaxed), resumedFromPart, reusedFromPack, jobs.size(),
                     v8PartPath.c_str());
        return;
    }

    if (compiled.empty()) {
        mFailed.store(true, std::memory_order_release);
        return;
    }
    if (!WaitUntilPacingAllowsWork()) {
        mCancelled.store(true, std::memory_order_release);
        return;
    }

    size_t writtenCount = 0U;
    std::string writeErr;
    if (!WriteDeko3dShaderPack(v8StagedPackPath, std::move(compiled), &writtenCount, &writeErr)) {
        std::fprintf(stderr, "SM3DL_SHADER_BG_UPGRADE pack write failed: %s\n", writeErr.c_str());
        mFailed.store(true, std::memory_order_release);
        return;
    }
    size_t verifiedCount = 0U;
    if (writtenCount == 0U || !VerifyDkp1PackFile(v8StagedPackPath, &verifiedCount) || verifiedCount != writtenCount) {
        std::error_code rmEc;
        std::filesystem::remove(v8StagedPackPath, rmEc);
        std::fprintf(stderr, "SM3DL_SHADER_BG_UPGRADE pack verification failed\n");
        mFailed.store(true, std::memory_order_release);
        return;
    }

    // Atomically stage into deko3d-fast.v8.part (verified DKP1), then swap
    // deko3d-fast.v8.part -> deko3d-fast.pack and
    // precompile-fast.v8.part.stamp -> precompile-fast.stamp.
    std::string renameErr;
    if (!WriteTextFileAtomic(v8PartStampPath, expectedV8Stamp) ||
        !AtomicRenameOverwrite(v8StagedPackPath, v8PartPath, &renameErr) ||
        !AtomicRenameOverwrite(v8PartPath, packPath, &renameErr) ||
        !AtomicRenameOverwrite(v8PartStampPath, stampPath, &renameErr)) {
        std::fprintf(stderr, "SM3DL_SHADER_BG_UPGRADE atomic swap failed: %s\n", renameErr.c_str());
        mFailed.store(true, std::memory_order_release);
        return;
    }

    mSwappedToV8.store(true, std::memory_order_release);
    mCompleted.store(true, std::memory_order_release);
    std::fprintf(stderr,
                 "SM3DL_SHADER_BG_UPGRADE complete: v%u->v8 entries=%zu compiled=%zu resumed=%zu reused=%zu "
                 "failed=%zu yields=%llu\n",
                 mConfig.ExistingRecipeVersion, verifiedCount,
                 mCompiledThisRun.load(std::memory_order_relaxed), resumedFromPart, reusedFromPack,
                 mFailedCompiles.load(std::memory_order_relaxed),
                 static_cast<unsigned long long>(mPacingYields.load(std::memory_order_relaxed)));
}

void StartArmedBackgroundShaderPackUpgradeIfAny() {
    auto& state = SessionBackgroundUpgrade();
    BackgroundShaderUpgradeConfig cfg{};
    {
        std::lock_guard<std::mutex> lock(state.Mutex);
        if (!state.Armed) {
            return;
        }
        cfg = std::move(state.ArmedConfig);
        state.Armed = false;
    }
    (void)state.Upgrader.Start(std::move(cfg));
}

void NotifyBackgroundShaderUpgradeFrameTiming(double dtMs,
                                              bool inTransitionOrLoad,
                                              bool hdPackOrAutoSaveBusy) noexcept {
    SessionBackgroundUpgrade().Upgrader.NotifyFrameTiming(dtMs, inTransitionOrLoad, hdPackOrAutoSaveBusy);
}

bool ConsumePendingBackgroundShaderUpgradeToast() noexcept {
    return SessionBackgroundUpgrade().Upgrader.ConsumePendingStartToast();
}

void ShutdownBackgroundShaderPackUpgrade() noexcept {
    auto& state = SessionBackgroundUpgrade();
    {
        std::lock_guard<std::mutex> lock(state.Mutex);
        state.Armed = false;
    }
    state.Upgrader.Shutdown();
}

} // namespace Sm3dlNativeGame
