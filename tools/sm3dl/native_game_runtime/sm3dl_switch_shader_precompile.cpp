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
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

#if !defined(_WIN32)
#include <dirent.h>
#endif

#if defined(__SWITCH__)
#include "starboard_title_hooks.h"
#include "starboard_title_identity.h"
#include <sys/stat.h>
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
           EndsWithAsciiInsensitiveUtf16Le(nameBytes, ".cmb") ||
           EndsWithAsciiInsensitiveUtf16Le(nameBytes, ".bflyt");
}

bool HasPrecompileExtPath(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    for (char& c : ext) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
    }
    return ext == ".szs" || ext == ".sarc" || ext == ".bsm" || ext == ".shbin" ||
           ext == ".bcsdr" || ext == ".bcres" || ext == ".bcmdl" ||
           ext == ".bch" || ext == ".arc" || ext == ".bshdat" ||
           ext == ".gar" || ext == ".lzs" || ext == ".zsi" || ext == ".cmb" ||
           ext == ".bflyt";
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
    uint8_t Tex0Type = 0U;
    uint8_t ColorWriteMask = 0x0FU;
    uint8_t ColorFormat = 0U;
    bool DepthWriteEnabled = true;
    bool ExtraSeeded = false;
    bool ExtraEmitExplicitDepth = false;
};

class UniqueRegCollector {
  public:
    void Add(RegMap regs, uint32_t weight, bool emitExplicitDepth = true,
             uint8_t tex0Type = 0U, uint8_t colorWriteMask = 0x0FU,
             uint8_t colorFormat = 0U, bool depthWriteEnabled = true,
             bool extraSeeded = false) {
        SortRegs(regs);
        uint64_t h = HashRegMap(regs);
        const uint32_t metaWord =
            static_cast<uint32_t>(tex0Type) |
            (static_cast<uint32_t>(colorWriteMask) << 8U) |
            (static_cast<uint32_t>(colorFormat) << 16U) |
            (depthWriteEnabled ? (1U << 24U) : 0U);
        h ^= static_cast<uint64_t>(metaWord) * 0x9E3779B97F4A7C15ULL;
        const bool extraEmitExplicitDepth = extraSeeded && emitExplicitDepth;
        auto& bucket = mBuckets[h];
        for (size_t idx : bucket) {
            auto& existing = mItems[idx];
            if (existing.Tex0Type == tex0Type &&
                existing.ColorWriteMask == colorWriteMask &&
                existing.ColorFormat == colorFormat &&
                existing.DepthWriteEnabled == depthWriteEnabled &&
                existing.Regs == regs) {
                existing.Weight += weight;
                existing.EmitExplicitDepth = existing.EmitExplicitDepth || emitExplicitDepth;
                existing.ExtraSeeded = existing.ExtraSeeded || extraSeeded;
                existing.ExtraEmitExplicitDepth =
                    existing.ExtraEmitExplicitDepth || extraEmitExplicitDepth;
                return;
            }
        }
        const size_t next = mItems.size();
        mItems.push_back({std::move(regs), weight, emitExplicitDepth,
                          tex0Type, colorWriteMask, colorFormat, depthWriteEnabled,
                          extraSeeded, extraEmitExplicitDepth});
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
            if (!CheckRange(mainLen, lutRel, 12U)) continue;
            const size_t lutBase = static_cast<size_t>(mainOff) + lutRel;
            const uint32_t samplersPtr = ReadLe32(blob, lutBase + 0U);
            const uint32_t samplersCnt = ReadLe32(blob, lutBase + 4U);
            const uint32_t tableNameOff = ReadLe32(blob, lutBase + 8U);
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
                         uint32_t totalArchiveWeight,
                         UniqueRegCollector& fragRegs) {
    RegMap regs = mat.Regs;
    if (mat.UsesLight && mat.HasMetadata && mat.LightEnabled && !lutAbs.empty()) {
        // H3DMaterialParams LutRefs order: D0, D1, FR, RR, RG, RB.
        // PICA 0x1D0..0x1D2 LUT nibbles:   D0=0, D1=1, FR=3, RB=4, RG=5, RR=6.
        static constexpr std::array<uint32_t, 6> kBchLutPicaSlots = {0U, 1U, 3U, 6U, 5U, 4U};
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

    const bool recurringBch = totalArchiveWeight >= 2U;
    uint32_t reg0E0 = 0U;
    uint32_t reg1C4 = 0xFFFFFFFFU;
    bool lightOn = false;
    bool hasAlphaTest = false;
    for (const auto& [k, v] : regs) {
        if (k == 0x0E0U) reg0E0 = v;
        else if (k == 0x1C4U) reg1C4 = v;
        else if (k == 0x08FU && (v & 1U) != 0U) lightOn = true;
        else if (k == 0x104U && (v & 1U) != 0U) hasAlphaTest = true;
    }

    const uint32_t primaryWeight = mat.Weight > 0U ? mat.Weight + 1U : 0U;
    emitWithScale(regs, primaryWeight, true, true);
    if (recurringBch && (reg0E0 & 7U) == 0U) {
        // Recurring BCH materials with fog disabled in static material commands
        // can still render inside fogged rooms/dungeons with 0x0E0 = bufMask | 5.
        RegMap fogRegs = regs;
        SetReg(fogRegs, 0x0E0U, (reg0E0 & 0xFF00U) | 5U);
        SortRegs(fogRegs);
        emitWithScale(fogRegs, mat.Weight > 0U ? mat.Weight : 0U, false, true);
    }

    if (mat.UsesLight && lightOn && (recurringBch || hasAlphaTest)) {
        // Recurring or alpha-tested lit BCH materials can also render in unlit
        // passes (0x08F=0). Strip lighting registers cleanly just like
        // FinalizeCmbMaterials' unlit base pass.
        RegMap unlitRegs;
        unlitRegs.reserve(regs.size());
        for (const auto& [k, v] : regs) {
            if (k == 0x08FU || k == 0x149U || (k >= 0x1C2U && k <= 0x1C4U) ||
                (k >= 0x1D0U && k <= 0x1D2U) || k == 0x1D9U) {
                continue;
            }
            unlitRegs.emplace_back(k, v);
        }
        SortRegs(unlitRegs);
        fragRegs.Add(std::move(unlitRegs), mat.Weight > 0U ? mat.Weight : 0U,
                     /*emitExplicitDepth=*/false);
    }

    // When BCH LightSet assets in the title declare attenuated point lights
    // alongside directional scene lights, emit the matching runtime light-slot
    // combinations (1 point+atten, point+atten + directional, and 2 point+atten).
    if (mat.UsesLight && hasPointLight && lightOn) {
        const uint32_t altWeight = mat.Weight > 0U ? mat.Weight : 0U;
        const bool emitFoggedPointLights = recurringBch && (reg0E0 & 7U) == 0U;
        auto emitPointVariant = [&](RegMap variant, bool emitDepth, bool allowFogged) {
            SortRegs(variant);
            emitWithScale(variant, altWeight, false, emitDepth);
            if (allowFogged && emitFoggedPointLights) {
                RegMap fogged = std::move(variant);
                SetReg(fogged, 0x0E0U, (reg0E0 & 0xFF00U) | 5U);
                SortRegs(fogged);
                emitWithScale(fogged, altWeight, false, true);
            }
        };
        // 1. Single point light with distance attenuation (L0: PT+ATT).
        {
            RegMap pt1 = regs;
            SetReg(pt1, 0x149U, 0U);
            SetReg(pt1, 0x1C2U, 0U);
            SetReg(pt1, 0x1C4U, reg1C4 & ~(1U << 24U));
            SetReg(pt1, 0x1D9U, 0x76543210U);
            emitPointVariant(std::move(pt1), recurringBch, true);
        }
        // 2. Point light (L0: PT+ATT) + directional light (L1: DIR).
        {
            RegMap ptDir = regs;
            SetReg(ptDir, 0x149U, 0U);
            SetReg(ptDir, 0x159U, 1U);
            SetReg(ptDir, 0x1C2U, 1U);
            SetReg(ptDir, 0x1C4U, (reg1C4 & ~(1U << 24U)) | (1U << 25U));
            SetReg(ptDir, 0x1D9U, 0x76543210U);
            emitPointVariant(std::move(ptDir), true, true);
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
                emitPointVariant(std::move(pt2), recurringBch, true);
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
                emitPointVariant(std::move(pt2Dir), recurringBch, false);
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
                emitPointVariant(std::move(pt3), false, false);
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
            // H3DMaterialParams: +0xA4 = LayerConfig (PICA envCfg 0..6 or 8),
            // +0xA5 = FresnelSelector (0..3), +0xA6 = BumpMode (0=None, 1=AsBump,
            // 2=AsTangent), +0xA7 = BumpTexture (0..2).
            uint32_t envCfg = fragCtrl & 0xFU;
            if (envCfg > 6U && envCfg != 8U) {
                envCfg = 3U;
            }
            const uint32_t fresnelSel = (fragCtrl >> 8U) & 3U;
            const uint32_t bumpMode = (fragCtrl >> 16U) & 3U;
            const uint32_t bumpTex = (fragCtrl >> 24U) & 3U;

            BchLightOverride meta;
            meta.HasMetadata = true;
            meta.LightEnabled = (matFlags & 1U) != 0U;
            meta.Reg1C3 = (fresnelSel << 2U) | (envCfg << 4U) | (bumpTex << 22U) | (bumpMode << 28U);
            if ((matFlags & (1U << 17U)) != 0U) meta.Reg1C3 |= (1U << 27U);
            if (bumpMode != 0U && (matFlags & (1U << 16U)) == 0U) meta.Reg1C3 |= (1U << 30U);
            meta.Reg1D0 = ReadLe32(blob, base + 0xA8U);
            meta.Reg1D1 = ReadLe32(blob, base + 0xB0U);
            meta.Reg1D2 = ReadLe32(blob, base + 0xB8U);
            if (bumpMode != 0U && bumpTex < 3U) {
                meta.ExtraTexMask = 1U << bumpTex;
            }
            if (strLen > 0U && CheckRange(mainLen, pos, 0x104U)) {
                for (size_t slot = 0U; slot < 6U; ++slot) {
                    const uint32_t tblOff = ReadLe32(blob, base + 0xD4U + slot * 4U);
                    const uint32_t smpOff = ReadLe32(blob, base + 0xECU + slot * 4U);
                    if ((tblOff != 0U || smpOff != 0U) && tblOff < strLen && smpOff < strLen) {
                        std::string tblName = ReadBchStringAt(blob, strOff, strLen, tblOff);
                        std::string smpName = ReadBchStringAt(blob, strOff, strLen, smpOff);
                        if (!tblName.empty() && !smpName.empty()) {
                            meta.LutRefs[slot] = {std::move(tblName), std::move(smpName)};
                        }
                    }
                }
            }
            const auto hasLut = [&](size_t slot) noexcept {
                return !meta.LutRefs[slot].first.empty() && !meta.LutRefs[slot].second.empty();
            };
            // Enable PICA 0x1C4 LUT bits (0 = enabled) strictly from actual non-null
            // H3DMaterialParams LutRefs bindings (D0, D1, FR, RR, RG, RB):
            // bit 16=D0, 17=D1, 19=FR (gated on fresnelSel), 20=RR (table 6),
            // 21=RG (table 5), 22=RB (table 4).
            meta.Reg1C4 = 0xFFFFFFFFU;
            if (hasLut(0U)) meta.Reg1C4 &= ~(1U << 16U);                     // D0
            if (hasLut(1U)) meta.Reg1C4 &= ~(1U << 17U);                     // D1
            if (fresnelSel != 0U && hasLut(2U)) meta.Reg1C4 &= ~(1U << 19U); // FR
            if (hasLut(3U)) meta.Reg1C4 &= ~(1U << 20U);                     // RR
            if (hasLut(4U)) meta.Reg1C4 &= ~(1U << 21U);                     // RG
            if (hasLut(5U)) meta.Reg1C4 &= ~(1U << 22U);                     // RB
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

RegMap MakeNw4fFlytTail(uint32_t texMask, uint32_t bufMask) {
    // Standard NW4F (CTR BFLYT) layout TEV tail:
    // stage 3 loads const3 -> stage 4 interpolates mix(const4, prev, buffer) ->
    // stage 5 modulates by vertex primary_color.
    RegMap r = MakeBlankTev(texMask);
    SetReg(r, 0x0E0U, bufMask);
    SetReg(r, 0x0D8U, 0x0EFE0EFEU); // stage 3: const3
    SetReg(r, 0x0F0U, 0x0DEF0DEFU); // stage 4: mix(const4, prev, buffer)
    SetReg(r, 0x0F2U, 0x00040004U); // INTERPOLATE (op=4)
    SetReg(r, 0x0F8U, 0x0FF00FF0U); // stage 5: primary * prev
    SetReg(r, 0x0FAU, 0x00010001U); // MODULATE (op=1)
    return r;
}

void ExtractFlytMaterialRegs(std::span<const uint8_t> blob, UniqueRegCollector& collector) {
    // NW4F CTR BFLYT ("FLYT") material section ("mat1") extractor.
    // Parses bounded material flags, TEV stage modes, and alpha-compare ops to
    // cover multi-texture and alpha-tested UI materials omitted by static lists.
    if (blob.size() < 0x14U || std::memcmp(blob.data(), "FLYT", 4U) != 0) return;
    if (ReadLe16(blob, 4U) != 0xFEFFU) return; // little-endian CTR BFLYT only
    const size_t headerSize = ReadLe16(blob, 6U);
    if (headerSize < 0x14U || headerSize > blob.size()) return;
    const size_t sectionCount = std::min<size_t>(ReadLe16(blob, 0x10U), 1024U);

    // NW4F AlphaCompare::Condition (0..7) -> PICA 0x104 compare func (0..7).
    static constexpr std::array<uint32_t, 8> kNw4fToPicaAlphaFunc = {
        0U, // Never
        4U, // Less
        5U, // LEqual
        2U, // Equal
        3U, // NotEqual
        7U, // GEqual
        6U, // Greater
        1U, // Always
    };

    auto addWithAlpha = [&](RegMap r, uint32_t alphaTest) {
        if (alphaTest != 0U) {
            SetReg(r, 0x104U, alphaTest);
        }
        SortRegs(r);
        collector.Add(std::move(r), 8U, /*emitExplicitDepth=*/true);
    };

    size_t off = headerSize;
    for (size_t si = 0U; si < sectionCount; ++si) {
        if (!CheckRange(blob.size(), off, 8U)) break;
        const uint32_t secSize = ReadLe32(blob, off + 4U);
        if (secSize < 8U || !CheckRange(blob.size(), off, secSize)) break;
        if (std::memcmp(blob.data() + off, "mat1", 4U) == 0 && secSize >= 12U) {
            const size_t matCount = ReadLe16(blob, off + 8U);
            if (matCount <= 2048U && CheckRange(secSize, 12U, matCount * 4U)) {
                for (size_t mi = 0U; mi < matCount; ++mi) {
                    const uint32_t matRel = ReadLe32(blob, off + 12U + mi * 4U);
                    if (matRel < 12U || !CheckRange(secSize, matRel, 0x28U)) continue;
                    const uint32_t flags = ReadLe32(blob, off + matRel + 0x24U);
                    const uint32_t texCount = flags & 3U;
                    const uint32_t srtCount = (flags >> 2U) & 3U;
                    const uint32_t tgenCount = (flags >> 4U) & 3U;
                    const uint32_t tevCount = (flags >> 6U) & 7U;
                    const bool hasAlphaCompare = ((flags >> 9U) & 1U) != 0U;
                    const size_t bodyRel =
                        static_cast<size_t>(matRel) + 0x28U +
                        static_cast<size_t>(texCount) * 4U +
                        static_cast<size_t>(srtCount) * 20U +
                        static_cast<size_t>(tgenCount) * 8U;
                    const size_t tevBytes = static_cast<size_t>(tevCount) * 4U;
                    const size_t acBytes = hasAlphaCompare ? 8U : 0U;
                    if (!CheckRange(secSize, bodyRel, tevBytes + acBytes)) continue;

                    uint32_t alphaTest = 0U;
                    if (hasAlphaCompare) {
                        const uint32_t acCond = ReadLe32(blob, off + bodyRel + tevBytes);
                        if (acCond < kNw4fToPicaAlphaFunc.size()) {
                            const uint32_t picaFn = kNw4fToPicaAlphaFunc[acCond];
                            if (picaFn != 1U) { // skip Always
                                alphaTest = (picaFn << 4U) | 1U;
                            }
                        }
                    }

                    if (texCount == 0U) {
                        RegMap r = MakeNw4fFlytTail(0x0U, 0x1100U);
                        SetReg(r, 0x0C0U, 0x0FFE0FFEU);
                        addWithAlpha(std::move(r), alphaTest);
                        continue;
                    }
                    if (texCount == 1U) {
                        for (uint32_t c0 : {0x0FF30FF3U, 0x0FF30FFEU}) {
                            RegMap r = MakeNw4fFlytTail(0x1U, 0x1100U);
                            SetReg(r, 0x0C0U, c0);
                            addWithAlpha(std::move(r), alphaTest);
                        }
                        continue;
                    }

                    const uint8_t colorMode0 =
                        tevCount >= 1U ? blob[off + bodyRel + 0U] : 1U;
                    const uint8_t alphaMode0 =
                        tevCount >= 1U ? blob[off + bodyRel + 1U] : 1U;
                    const uint32_t alphaComb0 = alphaMode0 <= 5U ? static_cast<uint32_t>(alphaMode0) : 1U;

                    auto emitStage1AlphaVariants = [&](const RegMap& base, uint32_t rgbSrc,
                                                       uint32_t c9Val, uint32_t rgbComb) {
                        const std::array<uint32_t, 2> alphaSrcs =
                            (alphaComb0 == 0U)
                                ? std::array<uint32_t, 2>{0x0FF4U, 0x0FFFU}
                                : (alphaComb0 == 4U)
                                      ? std::array<uint32_t, 2>{0x04F4U, 0x04F4U}
                                      : std::array<uint32_t, 2>{0x0FF4U, 0x0FF4U};
                        const size_t nAlpha = (alphaSrcs[0] == alphaSrcs[1]) ? 1U : 2U;
                        for (size_t ai = 0U; ai < nAlpha; ++ai) {
                            RegMap r = base;
                            SetReg(r, 0x0C8U, (alphaSrcs[ai] << 16U) | rgbSrc);
                            if (c9Val != 0U) SetReg(r, 0x0C9U, c9Val);
                            SetReg(r, 0x0CAU, (alphaComb0 << 16U) | rgbComb);
                            addWithAlpha(std::move(r), alphaTest);
                        }
                    };

                    if (texCount == 2U) {
                        if (colorMode0 == 0U) {
                            // Replace (alpha-blend tex1 over prev using tex1.aaa).
                            for (uint32_t c0 : {0x0FF30FF3U, 0x0FF30FFEU}) {
                                for (uint32_t rgb1 : {0x04F4U, 0x04FEU}) {
                                    RegMap r = MakeNw4fFlytTail(0x3U, 0x2200U);
                                    SetReg(r, 0x0C0U, c0);
                                    emitStage1AlphaVariants(r, rgb1, 0x00000200U, 4U);
                                }
                            }
                        } else if (colorMode0 == 1U) {
                            // Modulate (tex1/const1 * prev).
                            for (uint32_t c0 : {0x0FF30FF3U, 0x0FF30FFEU}) {
                                for (uint32_t rgb1 : {0x0FF4U, 0x0FFEU}) {
                                    RegMap r = MakeNw4fFlytTail(0x3U, 0x2200U);
                                    SetReg(r, 0x0C0U, c0);
                                    emitStage1AlphaVariants(r, rgb1, 0U, 1U);
                                }
                            }
                        } else if (colorMode0 == 2U) {
                            // Premultiplied Add (tex0*tex0.a + tex1*tex1.a, plus unpremultiplied stage 0).
                            for (bool premult0 : {true, false}) {
                                RegMap r = MakeNw4fFlytTail(0x3U, 0x2200U);
                                if (premult0) {
                                    SetReg(r, 0x0C0U, 0x0FF30F33U);
                                    SetReg(r, 0x0C1U, 0x00000020U);
                                    SetReg(r, 0x0C2U, 0x00000001U);
                                } else {
                                    SetReg(r, 0x0C0U, 0x0FF30FF3U);
                                }
                                emitStage1AlphaVariants(r, 0x0F44U, 0x00000020U, 8U);
                            }
                        } else if (colorMode0 == 5U) {
                            // Premultiplied Subtract (stage0->buf, stage1=tex1*tex1.a, stage2=buf-prev).
                            for (uint32_t bufMask : {0x4500U, 0x5500U}) {
                                RegMap r = MakeNw4fFlytTail(0x3U, bufMask);
                                SetReg(r, 0x0C0U, 0x0FF30F33U);
                                SetReg(r, 0x0C1U, 0x00000020U);
                                SetReg(r, 0x0C2U, 0x00000001U);
                                SetReg(r, 0x0D0U, 0x0FFF0FFDU);
                                SetReg(r, 0x0D2U, 0x00000005U);
                                emitStage1AlphaVariants(r, 0x0F44U, 0x00000020U, 1U);
                            }
                        } else if (colorMode0 == 3U || colorMode0 == 4U) {
                            // Signed-add / interpolate blend via combiner buffer at stage 2.
                            RegMap r = MakeNw4fFlytTail(0x3U, 0x4500U);
                            SetReg(r, 0x0C0U, 0x0FF30F33U);
                            SetReg(r, 0x0C1U, 0x00000020U);
                            SetReg(r, 0x0C2U, 0x00000001U);
                            SetReg(r, 0x0D0U, 0x0FFF0FDDU);
                            SetReg(r, 0x0D1U, 0x00000001U);
                            SetReg(r, 0x0D2U, 0x00000004U);
                            emitStage1AlphaVariants(r, 0x0F44U, 0x00000020U, 1U);
                        }
                    } else if (texCount == 3U) {
                        const uint8_t colorMode1 =
                            tevCount >= 2U ? blob[off + bodyRel + 4U] : 1U;
                        const uint8_t alphaMode1 =
                            tevCount >= 2U ? blob[off + bodyRel + 5U] : 1U;
                        const uint32_t alphaComb1 = alphaMode1 <= 5U ? static_cast<uint32_t>(alphaMode1) : 1U;
                        RegMap r = MakeNw4fFlytTail(0x7U, 0x4400U);
                        if (colorMode0 == 2U) {
                            SetReg(r, 0x0C0U, 0x0FF30F33U);
                            SetReg(r, 0x0C1U, 0x00000020U);
                            SetReg(r, 0x0C2U, 0x00000001U);
                            SetReg(r, 0x0C8U, 0x0FF40F44U);
                            SetReg(r, 0x0C9U, 0x00000020U);
                            SetReg(r, 0x0CAU, (alphaComb0 << 16U) | 8U);
                        } else if (colorMode0 == 0U) {
                            SetReg(r, 0x0C0U, 0x0FF30FF3U);
                            SetReg(r, 0x0C8U, 0x0FF404F4U);
                            SetReg(r, 0x0C9U, 0x00000200U);
                            SetReg(r, 0x0CAU, (alphaComb0 << 16U) | 4U);
                        } else {
                            SetReg(r, 0x0C0U, 0x0FF30FF3U);
                            SetReg(r, 0x0C8U, 0x0FF40FF4U);
                            SetReg(r, 0x0CAU, (alphaComb0 << 16U) | 1U);
                        }
                        if (colorMode1 == 2U) {
                            SetReg(r, 0x0D0U, 0x0FF50F55U);
                            SetReg(r, 0x0D1U, 0x00000020U);
                            SetReg(r, 0x0D2U, (alphaComb1 << 16U) | 8U);
                        } else if (colorMode1 == 0U) {
                            SetReg(r, 0x0D0U, 0x0FF505F5U);
                            SetReg(r, 0x0D1U, 0x00000200U);
                            SetReg(r, 0x0D2U, (alphaComb1 << 16U) | 4U);
                        } else {
                            SetReg(r, 0x0D0U, 0x0FF50FF5U);
                            SetReg(r, 0x0D2U, (alphaComb1 << 16U) | 1U);
                        }
                        addWithAlpha(std::move(r), alphaTest);
                    }
                }
            }
        }
        off += secSize;
    }
}

void CollectNw4fFlytFragmentRegs(UniqueRegCollector& collector) {
    // Standard NW4F (CTR BFLYT) layout TEV combiners used across 3DS UI layouts:
    // stages 0..1 combine tex0/tex1/const0/const1 -> saved to combiner_buffer ->
    // stage 3 loads const3 -> stage 4 interpolates mix(const4, prev, buffer) ->
    // stage 5 modulates by vertex primary_color.
    auto makeFlytTail = [](uint32_t texMask, uint32_t bufMask) {
        return MakeNw4fFlytTail(texMask, bufMask);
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
        // Font/shadow alpha-replicated const0.aaa + tex0.a at stage 0
        RegMap r = makeFlytTail(0x1U, 0x1100U);
        SetReg(r, 0x0C0U, 0x0FF30FFEU);
        SetReg(r, 0x0C1U, 0x00000002U); // src0 rgb = const0.aaa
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
        // Signed-add font/shadow alpha contrast at stage 1: rgb=tex0, a=(tex0.a + const1.a - 0.5) * 2
        RegMap r = makeFlytTail(0x1U, 0x2200U);
        SetReg(r, 0x0C8U, 0x0FE30FE3U);
        SetReg(r, 0x0CAU, 0x00030000U); // rgb REPLACE, alpha ADD_SIGNED (3)
        SetReg(r, 0x0CCU, 0x00010000U); // alpha scale 2x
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
            collector.Add(std::move(r), 8U, /*emitExplicitDepth=*/true);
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
            for (uint32_t e0 : {0U, 0x100U}) {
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
        for (uint32_t e0Low : {0U}) {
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
                         const Sm3dlPicaVertexShaderGenOptions& options,
                         std::unordered_set<uint64_t>& seenVertexKeys,
                         std::vector<StaticPrecompileShaderJob>& outJobs,
                         StaticPrecompileExtractionStats& stats) {
    Sm3dlPicaGeneratedVertexShader generated;
    std::string err;
    if (!GenerateSm3dlPicaVertexShader(packet, state, generated, options, &err)) {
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
                           StaticPrecompileExtractionStats& stats,
                           const ExtraVertexBoolMaskSet* extraVertexBoolMasks = nullptr,
                           bool fastVertexMul = false,
                           bool slicePositionOnly = false,
                           bool biasTexcoordV = false) {
    Sm3dlPicaVertexShaderGenOptions baseOpts{};
    baseOpts.BuildTemporalSources = false;
    baseOpts.BuildTemporalProgram = false;
#if defined(__SWITCH__)
    const bool effectiveBiasTexcoordV =
        biasTexcoordV || StarboardCtr::GetTitleIdentity().ExactPicaBottomUpTexcoordV;
    baseOpts.BiasTexcoordVForTopDownFlip = effectiveBiasTexcoordV;
    baseOpts.CanonicalizeNormalQuaternion =
        StarboardCtr::GetTitleIdentity().CanonicalizeVertexNormalQuaternion;
    EmitSingleVertexJob(packet, state, baseOpts, seenVertexKeys, outJobs, stats);
#else
    const bool effectiveBiasTexcoordV = biasTexcoordV;
    baseOpts.BiasTexcoordVForTopDownFlip = effectiveBiasTexcoordV;
    // Host shader-pack builds cover titles with and without vertex normquat
    // canonicalization: emit standard v6 VS plus the canonicalized VS variant
    // (automatically deduped by ShaderTextKey when the VS does not output
    // normquat semantics).
    baseOpts.CanonicalizeNormalQuaternion = false;
    EmitSingleVertexJob(packet, state, baseOpts, seenVertexKeys, outJobs, stats);
    baseOpts.CanonicalizeNormalQuaternion = true;
    EmitSingleVertexJob(packet, state, baseOpts, seenVertexKeys, outJobs, stats);
#endif
    // Also emit the lean position-only VS variant (used by depth prepass and
    // color-mask-zero stencil shadow volumes) so fresh packs pre-seed all
    // position-only vertex stages without cold compiles.
    Sm3dlPicaVertexShaderGenOptions posOnlyOpts{};
    posOnlyOpts.BuildTemporalSources = false;
    posOnlyOpts.BuildTemporalProgram = false;
    posOnlyOpts.CanonicalizeNormalQuaternion = false;
    posOnlyOpts.PositionOnly = true;
    EmitSingleVertexJob(packet, state, posOnlyOpts, seenVertexKeys, outJobs, stats);

    if (fastVertexMul || slicePositionOnly) {
        Sm3dlPicaVertexShaderGenOptions optFull{};
        optFull.BuildTemporalSources = false;
        optFull.BuildTemporalProgram = false;
        optFull.FastVertexMul = fastVertexMul;
        optFull.EmitInvariantPosition = slicePositionOnly;
        optFull.BiasTexcoordVForTopDownFlip = effectiveBiasTexcoordV;
#if defined(__SWITCH__)
        optFull.CanonicalizeNormalQuaternion =
            StarboardCtr::GetTitleIdentity().CanonicalizeVertexNormalQuaternion;
        EmitSingleVertexJob(packet, state, optFull, seenVertexKeys, outJobs, stats);
#else
        optFull.CanonicalizeNormalQuaternion = false;
        EmitSingleVertexJob(packet, state, optFull, seenVertexKeys, outJobs, stats);
        optFull.CanonicalizeNormalQuaternion = true;
        EmitSingleVertexJob(packet, state, optFull, seenVertexKeys, outJobs, stats);
#endif
        Sm3dlPicaVertexShaderGenOptions optPos{};
        optPos.BuildTemporalSources = false;
        optPos.BuildTemporalProgram = false;
        optPos.CanonicalizeNormalQuaternion = false;
        optPos.PositionOnly = true;
        optPos.FastVertexMul = fastVertexMul;
        optPos.SlicePositionOnly = slicePositionOnly;
        optPos.EmitInvariantPosition = slicePositionOnly;
        EmitSingleVertexJob(packet, state, optPos, seenVertexKeys, outJobs, stats);
    }

    if (extraVertexBoolMasks == nullptr || extraVertexBoolMasks->Empty()) {
        return;
    }
    const auto vsStats = AnalyzeSm3dlPicaVertexProgramStats(
        packet, state.ShaderInterface.VertexMainOffset);
    if (vsStats.UsedBoolMask == 0U) {
        return;
    }
    std::vector<uint16_t> rawMasks = extraVertexBoolMasks->GlobalMasks;
    if (!extraVertexBoolMasks->PerStateMasks.empty()) {
        const uint64_t stdKey = ComputeSm3dlPicaVertexShaderStateKey(packet, false, false);
        const uint64_t canonKey = ComputeSm3dlPicaVertexShaderStateKey(packet, true, false);
        const uint64_t stdBiasKey = ComputeSm3dlPicaVertexShaderStateKey(packet, false, true);
        const uint64_t canonBiasKey = ComputeSm3dlPicaVertexShaderStateKey(packet, true, true);
        for (const auto& entry : extraVertexBoolMasks->PerStateMasks) {
            if (entry.StateKey == 0U || entry.StateKey == stdKey ||
                entry.StateKey == canonKey || entry.StateKey == stdBiasKey ||
                entry.StateKey == canonBiasKey) {
                rawMasks.push_back(entry.RawMask);
            }
        }
    }
    if (rawMasks.empty()) {
        return;
    }
    std::vector<uint16_t> canonicalMasks;
    canonicalMasks.reserve(rawMasks.size());
    for (const uint16_t rawMask : rawMasks) {
        const uint16_t eff = CanonicalizeSm3dlPicaVertexBoolMask(
            packet, state.ShaderInterface.VertexMainOffset, rawMask,
            vsStats.UsedBoolMask);
        if (std::find(canonicalMasks.begin(), canonicalMasks.end(), eff) ==
            canonicalMasks.end()) {
            canonicalMasks.push_back(eff);
        }
    }
    for (const uint16_t effMask : canonicalMasks) {
        ++stats.ExtraVertexBoolMasksSeeded;
        Sm3dlPicaVertexShaderGenOptions specOpts{};
        specOpts.BuildTemporalSources = false;
        specOpts.BuildTemporalProgram = false;
        specOpts.SpecializedBoolMask = effMask;
        specOpts.FastVertexMul = fastVertexMul;
        specOpts.EmitInvariantPosition = slicePositionOnly;
        specOpts.BiasTexcoordVForTopDownFlip = effectiveBiasTexcoordV;
#if defined(__SWITCH__)
        specOpts.CanonicalizeNormalQuaternion =
            StarboardCtr::GetTitleIdentity().CanonicalizeVertexNormalQuaternion;
        EmitSingleVertexJob(packet, state, specOpts, seenVertexKeys, outJobs, stats);
#else
        specOpts.CanonicalizeNormalQuaternion = false;
        EmitSingleVertexJob(packet, state, specOpts, seenVertexKeys, outJobs, stats);
        specOpts.CanonicalizeNormalQuaternion = true;
        EmitSingleVertexJob(packet, state, specOpts, seenVertexKeys, outJobs, stats);
#endif
        Sm3dlPicaVertexShaderGenOptions specPosOpts{};
        specPosOpts.BuildTemporalSources = false;
        specPosOpts.BuildTemporalProgram = false;
        specPosOpts.CanonicalizeNormalQuaternion = false;
        specPosOpts.PositionOnly = true;
        specPosOpts.SpecializedBoolMask = effMask;
        specPosOpts.FastVertexMul = fastVertexMul;
        specPosOpts.SlicePositionOnly = slicePositionOnly;
        specPosOpts.EmitInvariantPosition = slicePositionOnly;
        EmitSingleVertexJob(packet, state, specPosOpts, seenVertexKeys, outJobs, stats);
    }
}

void EmitVertexJobsFromBytes(std::span<const uint8_t> raw,
                             std::unordered_set<uint64_t>& seenVertexKeys,
                             std::vector<StaticPrecompileShaderJob>& outJobs,
                             StaticPrecompileExtractionStats& stats,
                             const ExtraVertexBoolMaskSet* extraVertexBoolMasks = nullptr,
                             bool fastVertexMul = false,
                             bool slicePositionOnly = false,
                             bool biasTexcoordV = false) {
    if (!ContainsAscii4(raw, "DVLB")) return;
    const auto extracted = ExtractPicaDvlbVertexPrograms(raw, true);
    for (const auto& entry : extracted) {
        EmitVertexJobVariants(entry.Packet, entry.State, seenVertexKeys,
                              outJobs, stats, extraVertexBoolMasks,
                              fastVertexMul, slicePositionOnly, biasTexcoordV);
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
    if (itemCount < 8U) return 1U;
    return static_cast<unsigned>(std::min<size_t>(3U, itemCount));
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

template <typename WorkerFn>
void RunParallelWorkerLoop(unsigned workers, WorkerFn&& fn) {
    if (workers <= 1U) {
        fn(0U);
        return;
    }
#if defined(__SWITCH__)
    using FnType = std::remove_reference_t<WorkerFn>;
    struct SwitchWorkerCtx {
        FnType* Fn = nullptr;
        unsigned WorkerId = 0U;
    };
    auto entry = [](void* arg) {
        auto* ctx = static_cast<SwitchWorkerCtx*>(arg);
        (*ctx->Fn)(ctx->WorkerId);
    };
    std::vector<Thread> threads(workers);
    std::vector<SwitchWorkerCtx> ctxs(workers);
    std::vector<bool> started(workers, false);
    // Spawn (workers - 1) libnx workers with 512 KiB stack across cores 0..2
    // and run worker 0 inline on the 4 MiB scan thread so all 3 Tegra X1 cores
    // decompress and translate archives concurrently during boot FastLoad boost.
    for (unsigned w = 1U; w < workers; ++w) {
        ctxs[w] = {&fn, w};
        const int idealCore = static_cast<int>(w % 3U);
        if (R_SUCCEEDED(threadCreate(&threads[w], entry, &ctxs[w], nullptr,
                                     512U << 10, 0x2D, idealCore))) {
            if (R_FAILED(svcSetThreadCoreMask(threads[w].handle, idealCore, 1U << idealCore))) {
                (void)svcSetThreadCoreMask(threads[w].handle, idealCore, 0x7U);
            }
            if (R_SUCCEEDED(threadStart(&threads[w]))) {
                started[w] = true;
            } else {
                threadClose(&threads[w]);
            }
        }
    }
    fn(0U);
    for (unsigned w = 1U; w < workers; ++w) {
        if (started[w]) {
            threadWaitForExit(&threads[w]);
            threadClose(&threads[w]);
        }
    }
#else
    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (unsigned w = 0U; w < workers; ++w) {
        threads.emplace_back([&, w]() { fn(w); });
    }
    for (auto& t : threads) {
        t.join();
    }
#endif
}

// Extracts pre-baked PICA200 vertex shader command lists (0x000F02CB -> 0x02CC/0x02D6/
// 0x02BA/0x02BD/0x004F..0x0056) and particle fragment TEV + MATC blocks (0x804F00C0..
// 0x000200E0 + "MATC") from Nintendo 3DS SPBD (nw::eft / VFX) effect databases.
void ExtractSpbdShaders(std::span<const uint8_t> blob,
                        std::unordered_set<uint64_t>& seenVertexKeys,
                        std::vector<StaticPrecompileShaderJob>& outVertexJobs,
                        UniqueRegCollector& fragRegs,
                        StaticPrecompileExtractionStats& stats,
                        const ExtraVertexBoolMaskSet* extraVertexBoolMasks = nullptr,
                        bool fastVertexMul = false,
                        bool slicePositionOnly = false,
                        bool biasTexcoordV = false) {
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
                              stats, extraVertexBoolMasks, fastVertexMul,
                              slicePositionOnly, biasTexcoordV);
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
        fragRegs.Add(std::move(regs), 4U, true);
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

// Decompresses LzS\x01 or Yaz0 containers into a caller-owned reusable scratch
// buffer (avoiding per-archive heap alloc/free churn across 1,600+ .szs files),
// or returns a zero-copy view of `raw` directly when uncompressed.
std::span<const uint8_t> DecompressArchiveIntoScratch(std::span<const uint8_t> raw,
                                                      std::vector<uint8_t>& scratch) {
    if (raw.empty()) return {};
    if (raw.size() >= 16U && std::memcmp(raw.data(), "LzS\x01", 4U) == 0) {
        const uint32_t uncompressedSize = ReadLe32(raw, 12U);
        if (uncompressedSize == 0U || uncompressedSize > (64U << 20)) {
            return {};
        }
        scratch.clear();
        if (scratch.capacity() < uncompressedSize) {
            scratch.reserve(uncompressedSize);
        }
        size_t pos = 16U;
        while (scratch.size() < uncompressedSize && pos < raw.size()) {
            const uint8_t flags = raw[pos++];
            for (int bit = 7; bit >= 0 && scratch.size() < uncompressedSize; --bit) {
                if ((flags & (1U << bit)) != 0U) {
                    if (pos >= raw.size()) return scratch;
                    scratch.push_back(raw[pos++]);
                } else {
                    if (pos + 2U > raw.size()) return scratch;
                    const uint8_t b0 = raw[pos++];
                    const uint8_t b1 = raw[pos++];
                    const size_t length = static_cast<size_t>(b0 >> 4U) + 3U;
                    const size_t distance = ((static_cast<size_t>(b0 & 0x0FU) << 8U) | b1) + 1U;
                    if (distance > scratch.size()) return scratch;
                    for (size_t i = 0U; i < length && scratch.size() < uncompressedSize; ++i) {
                        scratch.push_back(scratch[scratch.size() - distance]);
                    }
                }
            }
        }
        return scratch;
    }
    if (raw.size() >= 4U && std::memcmp(raw.data(), "Yaz0", 4U) == 0) {
        if (raw.size() < 16U) {
            return {};
        }
        const uint32_t uncompressedSize =
            (static_cast<uint32_t>(raw[4U]) << 24U) |
            (static_cast<uint32_t>(raw[5U]) << 16U) |
            (static_cast<uint32_t>(raw[6U]) << 8U) |
            static_cast<uint32_t>(raw[7U]);
        if (uncompressedSize == 0U || uncompressedSize > (64U << 20)) {
            return {};
        }
        scratch.resize(uncompressedSize);
        size_t src = 16U;
        size_t dst = 0U;
        while (dst < uncompressedSize) {
            if (src >= raw.size()) {
                return {};
            }
            const uint8_t header = raw[src++];
            for (int bit = 7; bit >= 0 && dst < uncompressedSize; --bit) {
                if ((header & (1U << bit)) != 0U) {
                    if (src >= raw.size()) {
                        return {};
                    }
                    scratch[dst++] = raw[src++];
                } else {
                    if (src + 2U > raw.size()) {
                        return {};
                    }
                    const uint8_t b1 = raw[src++];
                    const uint8_t b2 = raw[src++];
                    const size_t dist =
                        ((static_cast<size_t>(b1 & 0x0FU) << 8U) | b2) + 1U;
                    size_t length = static_cast<size_t>(b1 >> 4U) + 2U;
                    if (length == 2U) {
                        if (src >= raw.size()) {
                            return {};
                        }
                        length = static_cast<size_t>(raw[src++]) + 0x12U;
                    }
                    if (dist > dst || dst + length > uncompressedSize) {
                        return {};
                    }
                    for (size_t copy = 0U; copy < length; ++copy) {
                        scratch[dst] = scratch[dst - dist];
                        ++dst;
                    }
                }
            }
        }
        return scratch;
    }
    return raw;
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

void CollectCodeBinTevBlockFragmentRegs(std::span<const uint8_t> codeBytes,
                                        UniqueRegCollector& collector) {
    // Scan code.bin for hardcoded PICA TEV command blocks starting with 0x804F00C0.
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
}

void CollectCmbUiFragmentRegs(UniqueRegCollector& collector) {
    // Canonical CMB-engine 2D UI / HUD / screen-fade / sprite combiners.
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
    const ExtraVertexBoolMaskSet* ExtraVertexBoolMasks = nullptr;
    bool FastVertexMul = false;
    bool SlicePositionOnly = false;
    bool BiasTexcoordV = false;
    bool SawFlyt = false;
    bool SawBch = false;
    bool SawCmb = false;
    bool SawBchPointLight = false;
    bool SawBchMultiLight = false;
    // Reusable scratch storage across archives to avoid per-file heap
    // alloc/free churn contending on newlib's global __malloc_lock on Switch.
    std::vector<uint8_t> DecompScratch;
    std::vector<std::span<const uint8_t>> BlobsScratch;
    std::unordered_set<uint64_t> SeenInArchiveScratch;
    std::vector<DictEntry> ModelsScratch;
    std::vector<DictEntry> MaterialsScratch;
};

void ProcessArchiveBuffer(std::span<const uint8_t> rawSzs, ArchiveWorkerAccum& acc) {
    ++acc.Stats.SzsArchivesScanned;
    const std::span<const uint8_t> dec = DecompressArchiveIntoScratch(rawSzs, acc.DecompScratch);
    if (dec.empty()) return;
    // MSHD .bshdat shader containers wrap a standard PICA200 DVLB at
    // fixed offset 0x80 after the 128-byte MSHD header.
    if (dec.size() >= 0x84U && std::memcmp(dec.data(), "MSHD", 4U) == 0 &&
        std::memcmp(dec.data() + 0x80U, "DVLB", 4U) == 0) {
        EmitVertexJobsFromBytes(dec.subspan(0x80U),
                                acc.SeenVertexKeys, acc.VertexJobs, acc.Stats,
                                acc.ExtraVertexBoolMasks, acc.FastVertexMul,
                                acc.SlicePositionOnly, acc.BiasTexcoordV);
        return;
    }
    EmitVertexJobsFromBytes(dec, acc.SeenVertexKeys, acc.VertexJobs, acc.Stats,
                            acc.ExtraVertexBoolMasks, acc.FastVertexMul,
                            acc.SlicePositionOnly, acc.BiasTexcoordV);
    if (ExtractCmbMaterials(dec, acc.DeferredCmbMaterials, acc.Stats)) {
        acc.SawCmb = true;
    }
    auto& blobs = acc.BlobsScratch;
    blobs.clear();
    if (!ParseNarcBlobs(dec, blobs) && !ParseSarcBlobs(dec, blobs)) {
        if ((dec.size() >= 0x14U && std::memcmp(dec.data(), "CGFX", 4U) == 0) ||
            (dec.size() >= 0x38U && std::memcmp(dec.data(), "BCH\0", 4U) == 0) ||
            (dec.size() >= 0x40U && std::memcmp(dec.data(), "SPBD", 4U) == 0) ||
            (dec.size() >= 0x18U && std::memcmp(dec.data(), "FLYT", 4U) == 0)) {
            blobs.push_back(dec);
        } else {
            return;
        }
    }

    auto& seenInArchive = acc.SeenInArchiveScratch;
    seenInArchive.clear();
    for (const auto& blob : blobs) {
        if (blob.size() >= 0x18U && std::memcmp(blob.data(), "FLYT", 4U) == 0) {
            acc.SawFlyt = true;
            ExtractFlytMaterialRegs(blob, acc.FragRegs);
            continue;
        }
        if (blob.size() >= 0x40U && std::memcmp(blob.data(), "SPBD", 4U) == 0) {
            ExtractSpbdShaders(blob, acc.SeenVertexKeys, acc.VertexJobs, acc.FragRegs, acc.Stats,
                               acc.ExtraVertexBoolMasks, acc.FastVertexMul,
                               acc.SlicePositionOnly, acc.BiasTexcoordV);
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
        auto& models = acc.ModelsScratch;
        models.clear();
        if (!ParseCgfxDict(blob, modelsDict, models)) continue;
        auto& materials = acc.MaterialsScratch;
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
        stats.ExtraVertexBoolMasksSeeded += acc.Stats.ExtraVertexBoolMasksSeeded;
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
            fragRegs.Add(item.Regs, item.Weight, item.EmitExplicitDepth,
                         item.Tex0Type, item.ColorWriteMask, item.ColorFormat,
                         item.DepthWriteEnabled);
        }
        for (auto& cmbMat : acc.DeferredCmbMaterials) {
            allCmbMaterials.push_back(std::move(cmbMat));
        }
    }
    std::unordered_map<uint64_t, uint32_t> bchArchiveWeights;
    for (const auto& acc : accums) {
        for (const auto& mat : acc.DeferredBchMaterials) {
            if (mat.Weight > 0U) {
                bchArchiveWeights[HashRegMap(mat.Regs)] += mat.Weight;
            }
        }
    }
    for (const auto& acc : accums) {
        for (const auto& mat : acc.DeferredBchMaterials) {
            const auto found = bchArchiveWeights.find(HashRegMap(mat.Regs));
            const uint32_t totalArchiveWeight =
                found != bchArchiveWeights.end() ? found->second : mat.Weight;
            FinalizeBchMaterial(mat, mergedBchLuts, sawBchPointLight, sawBchMultiLight,
                                totalArchiveWeight, fragRegs);
        }
    }
    if (!allCmbMaterials.empty()) {
        FinalizeCmbMaterials(allCmbMaterials, fragRegs);
    }
}

bool ParseHexU32(std::string_view text, uint32_t& out) noexcept {
    if (text.size() >= 2U && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
        text.remove_prefix(2U);
    }
    if (text.empty() || text.size() > 8U) {
        return false;
    }
    uint32_t value = 0U;
    for (const char ch : text) {
        uint32_t digit = 0U;
        if (ch >= '0' && ch <= '9') {
            digit = static_cast<uint32_t>(ch - '0');
        } else if (ch >= 'a' && ch <= 'f') {
            digit = static_cast<uint32_t>(ch - 'a') + 10U;
        } else if (ch >= 'A' && ch <= 'F') {
            digit = static_cast<uint32_t>(ch - 'A') + 10U;
        } else {
            return false;
        }
        value = (value << 4U) | digit;
    }
    out = value;
    return true;
}

bool ParseDecOrHexU32(std::string_view text, uint32_t& out) noexcept {
    if (text.size() >= 2U && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
        return ParseHexU32(text, out);
    }
    if (text.empty() || text.size() > 10U) {
        return false;
    }
    uint64_t value = 0U;
    for (const char ch : text) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        value = value * 10ULL + static_cast<uint64_t>(ch - '0');
        if (value > UINT32_MAX) {
            return false;
        }
    }
    out = static_cast<uint32_t>(value);
    return true;
}

bool EqualsAsciiCaseInsensitive(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0U; i < a.size(); ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb + ('a' - 'A'));
        if (ca != cb) return false;
    }
    return true;
}

bool IsFastMathV9ActiveForDialect(Sm3dlPicaFastMathDialect dialect) noexcept {
    switch (dialect) {
    case Sm3dlPicaFastMathDialect::ForceFastV9:
    case Sm3dlPicaFastMathDialect::ForceFastV10:
    case Sm3dlPicaFastMathDialect::ForceFastV11:
        return true;
    case Sm3dlPicaFastMathDialect::ForceFastV7:
    case Sm3dlPicaFastMathDialect::ForceFastV8:
    case Sm3dlPicaFastMathDialect::ForceExact:
        return false;
    case Sm3dlPicaFastMathDialect::GlobalDefault:
    default:
        return TevExpressions::FragmentFastMathV9();
    }
}

bool IsDeko3dHwActiveForDialect(Sm3dlPicaFastMathDialect dialect) noexcept {
    switch (dialect) {
    case Sm3dlPicaFastMathDialect::ForceFastV9:
    case Sm3dlPicaFastMathDialect::ForceFastV10:
    case Sm3dlPicaFastMathDialect::ForceFastV11:
        return true;
    case Sm3dlPicaFastMathDialect::ForceFastV7:
    case Sm3dlPicaFastMathDialect::ForceFastV8:
    case Sm3dlPicaFastMathDialect::ForceExact:
        return false;
    case Sm3dlPicaFastMathDialect::GlobalDefault:
    default:
        return TevExpressions::FragmentFastMathV9() &&
               TevExpressions::FragmentDeko3dHwFeaturesEnabled();
    }
}

} // namespace

bool ParseExtraFragmentStateLine(std::string_view line,
                                 ExtraFragmentStateRecord& outRecord) {
    outRecord = {};
    const auto trimSpace = [](std::string_view sv) noexcept -> std::string_view {
        while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                               sv.front() == '\r' || sv.front() == '\n')) {
            sv.remove_prefix(1U);
        }
        while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                               sv.back() == '\r' || sv.back() == '\n')) {
            sv.remove_suffix(1U);
        }
        return sv;
    };
    const size_t hashPos = line.find('#');
    if (hashPos != std::string_view::npos) {
        line = line.substr(0U, hashPos);
    }
    const size_t semiPos = line.find(';');
    if (semiPos != std::string_view::npos) {
        line = line.substr(0U, semiPos);
    }
    line = trimSpace(line);
    if (line.empty()) {
        return false;
    }

    RegMap regs = MakeBlankTev(0U);
    bool explicitReg080 = false;
    bool parsedAnyReg = false;
    uint32_t inferredTexMask = 0U;

    size_t pos = 0U;
    bool firstToken = true;
    while (pos < line.size()) {
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) {
            ++pos;
        }
        if (pos >= line.size()) break;
        const size_t start = pos;
        while (pos < line.size() && line[pos] != ' ' && line[pos] != '\t') {
            ++pos;
        }
        const std::string_view tok = line.substr(start, pos - start);
        const size_t eq = tok.find('=');
        if (eq == std::string_view::npos) {
            if (firstToken) {
                firstToken = false;
                continue;
            }
            return false;
        }
        firstToken = false;
        const std::string_view key = tok.substr(0U, eq);
        const std::string_view val = tok.substr(eq + 1U);
        if (key.empty() || val.empty()) {
            return false;
        }
        if (EqualsAsciiCaseInsensitive(key, "weight")) {
            uint32_t w = 0U;
            if (!ParseDecOrHexU32(val, w)) return false;
            outRecord.Weight = w;
            continue;
        }
        if (EqualsAsciiCaseInsensitive(key, "explicit_depth")) {
            uint32_t v = 0U;
            if (!ParseDecOrHexU32(val, v)) return false;
            outRecord.EmitExplicitDepth = (v != 0U);
            continue;
        }
        if (EqualsAsciiCaseInsensitive(key, "tex0_type")) {
            uint32_t v = 0U;
            if (!ParseDecOrHexU32(val, v) || v > 7U) return false;
            outRecord.Tex0Type = static_cast<uint8_t>(v);
            continue;
        }
        if (EqualsAsciiCaseInsensitive(key, "color_mask")) {
            uint32_t v = 0U;
            if (!ParseDecOrHexU32(val, v) || v > 0x0FU) return false;
            outRecord.ColorWriteMask = static_cast<uint8_t>(v);
            continue;
        }
        if (EqualsAsciiCaseInsensitive(key, "color_format")) {
            uint32_t v = 0U;
            if (!ParseDecOrHexU32(val, v) || v > 7U) return false;
            outRecord.ColorFormat = static_cast<uint8_t>(v);
            continue;
        }
        if (EqualsAsciiCaseInsensitive(key, "depth_write")) {
            uint32_t v = 0U;
            if (!ParseDecOrHexU32(val, v)) return false;
            outRecord.DepthWriteEnabled = (v != 0U);
            continue;
        }
        uint32_t regAddr = 0U;
        uint32_t regVal = 0U;
        if (!ParseHexU32(key, regAddr) || !ParseHexU32(val, regVal) ||
            regAddr >= Sm3dlPicaRegisterFile::PageCount * Sm3dlPicaRegisterFile::PageElements) {
            return false;
        }
        if (regAddr == 0x080U) {
            explicitReg080 = true;
        }
        for (const uint32_t base : kStageBases) {
            if (regAddr == base) {
                for (const unsigned shift : {0U, 4U, 8U, 16U, 20U, 24U}) {
                    const uint32_t src = (regVal >> shift) & 0xFU;
                    if (src == 3U) inferredTexMask |= 1U;
                    else if (src == 4U) inferredTexMask |= 2U;
                    else if (src == 5U) inferredTexMask |= 4U;
                }
                break;
            }
        }
        SetReg(regs, regAddr, regVal);
        parsedAnyReg = true;
    }

    if (!parsedAnyReg) {
        return false;
    }
    if (!explicitReg080 && inferredTexMask != 0U) {
        SetReg(regs, 0x080U, inferredTexMask);
    }
    SortRegs(regs);
    outRecord.Regs = std::move(regs);
    return true;
}

std::string FormatSm3dlPicaFragmentStateRegs(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state) {
    std::ostringstream oss;
    char buf[32];
    auto emitReg = [&](uint32_t reg, uint32_t val) {
        std::snprintf(buf, sizeof(buf), "%03x=%x", reg, val);
        if (oss.tellp() > 0) oss << ' ';
        oss << buf;
    };
    uint32_t reg080 = packet.Registers[0x080U] & ~0x2007U;
    for (unsigned unit = 0U; unit < 3U; ++unit) {
        if (state.Textures[unit].Enabled) {
            reg080 |= (1U << unit);
        }
    }
    if (state.Texture2UsesCoordinate1) {
        reg080 |= (1U << 13U);
    }
    emitReg(0x080U, reg080);
    const uint32_t reg08F = packet.Registers[0x08FU] & 1U;
    if (reg08F != 0U) {
        emitReg(0x08FU, reg08F);
    }
    const uint32_t reg0E0 = packet.Registers[0x0E0U] & 0x0001FF07U;
    if (reg0E0 != 0U) {
        emitReg(0x0E0U, reg0E0);
    }
    const uint32_t reg100 = packet.Registers[0x100U] & 3U;
    if (reg100 != 0U) {
        emitReg(0x100U, reg100);
    }
    const uint32_t reg104 = packet.Registers[0x104U] & 0x0000FF71U;
    if ((reg104 & 1U) != 0U) {
        emitReg(0x104U, reg104);
    }
    for (const uint32_t base : kStageBases) {
        emitReg(base + 0U, packet.Registers[base + 0U]);
        if (packet.Registers[base + 1U] != 0U) emitReg(base + 1U, packet.Registers[base + 1U]);
        if (packet.Registers[base + 2U] != 0U) emitReg(base + 2U, packet.Registers[base + 2U]);
        if (packet.Registers[base + 4U] != 0U) emitReg(base + 4U, packet.Registers[base + 4U]);
    }
    if (reg08F != 0U) {
        for (const uint32_t reg : std::array<uint32_t, 8>{
                 0x1C2U, 0x1C3U, 0x1C4U, 0x1C6U, 0x1D0U, 0x1D1U, 0x1D2U, 0x1D9U}) {
            emitReg(reg, packet.Registers[reg]);
        }
        const uint32_t numLights = std::min<uint32_t>((packet.Registers[0x1C2U] & 7U) + 1U, 8U);
        const uint32_t perm = packet.Registers[0x1D9U];
        uint8_t seen = 0U;
        for (uint32_t slot = 0U; slot < numLights; ++slot) {
            const uint32_t idx = (perm >> (slot * 4U)) & 7U;
            if ((seen & (1U << idx)) == 0U) {
                seen |= static_cast<uint8_t>(1U << idx);
                emitReg(0x149U + idx * 0x10U, packet.Registers[0x149U + idx * 0x10U]);
            }
        }
    }
    if (state.Textures[0].Type != 0U) {
        oss << " tex0_type=" << static_cast<unsigned>(state.Textures[0].Type);
    }
    if (state.OutputMerger.ColorWriteMask != 0x0FU) {
        std::snprintf(buf, sizeof(buf), " color_mask=0x%x",
                      static_cast<unsigned>(state.OutputMerger.ColorWriteMask & 0x0FU));
        oss << buf;
    }
    if (state.Framebuffer.ColorFormat != 0U) {
        oss << " color_format=" << static_cast<unsigned>(state.Framebuffer.ColorFormat);
    }
    if (!state.OutputMerger.Depth.WriteEnabled) {
        oss << " depth_write=0";
    }
    return oss.str();
}

bool ExtractStaticSm3dlShaders(const std::filesystem::path& romfsPath,
                               const std::filesystem::path& codeBinPath,
                               std::vector<StaticPrecompileShaderJob>& outJobs,
                               StaticPrecompileExtractionStats* outStats,
                               std::string* error) {
    return ExtractStaticSm3dlShadersWithOptions(
        romfsPath, codeBinPath, outJobs, StaticPrecompileExtractOptions{}, outStats, error);
}

bool ParseExtraVertexBoolMasksText(std::string_view text,
                                   ExtraVertexBoolMaskSet& outSet,
                                   std::string* error) {
    outSet = {};
    auto parseHexU64 = [](std::string_view tok, uint64_t& outVal) noexcept -> bool {
        if (tok.size() >= 2U && tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'X')) {
            tok.remove_prefix(2U);
        }
        if (tok.empty() || tok.size() > 16U) {
            return false;
        }
        uint64_t val = 0U;
        for (const char ch : tok) {
            uint64_t digit = 0U;
            if (ch >= '0' && ch <= '9') {
                digit = static_cast<uint64_t>(ch - '0');
            } else if (ch >= 'a' && ch <= 'f') {
                digit = static_cast<uint64_t>(10 + (ch - 'a'));
            } else if (ch >= 'A' && ch <= 'F') {
                digit = static_cast<uint64_t>(10 + (ch - 'A'));
            } else {
                return false;
            }
            val = (val << 4U) | digit;
        }
        outVal = val;
        return true;
    };
    size_t pos = 0U;
    size_t lineNo = 0U;
    while (pos < text.size()) {
        ++lineNo;
        const size_t eol = text.find('\n', pos);
        std::string_view line = (eol == std::string_view::npos)
                                    ? text.substr(pos)
                                    : text.substr(pos, eol - pos);
        pos = (eol == std::string_view::npos) ? text.size() : (eol + 1U);
        if (const size_t commentPos = line.find_first_of("#;");
            commentPos != std::string_view::npos) {
            line = line.substr(0U, commentPos);
        }
        std::vector<std::string_view> tokens;
        size_t cur = 0U;
        while (cur < line.size()) {
            while (cur < line.size() &&
                   (line[cur] == ' ' || line[cur] == '\t' || line[cur] == '\r')) {
                ++cur;
            }
            if (cur >= line.size()) break;
            const size_t start = cur;
            while (cur < line.size() &&
                   line[cur] != ' ' && line[cur] != '\t' && line[cur] != '\r') {
                ++cur;
            }
            tokens.push_back(line.substr(start, cur - start));
        }
        if (tokens.empty()) {
            continue;
        }
        bool hasState = false;
        uint64_t stateKey = 0U;
        bool hasMask = false;
        uint64_t rawMask = 0U;
        for (const std::string_view tok : tokens) {
            if (tok.rfind("state=", 0U) == 0U) {
                if (!parseHexU64(tok.substr(6U), stateKey) || stateKey == 0U) {
                    if (error != nullptr) {
                        *error = "invalid state key on line " + std::to_string(lineNo);
                    }
                    return false;
                }
                hasState = true;
            } else if (tok.rfind("mask=", 0U) == 0U) {
                if (!parseHexU64(tok.substr(5U), rawMask) || rawMask > 0xFFFFULL) {
                    if (error != nullptr) {
                        *error = "invalid bool mask on line " + std::to_string(lineNo);
                    }
                    return false;
                }
                hasMask = true;
            } else if (tokens.size() == 1U) {
                if (!parseHexU64(tok, rawMask) || rawMask > 0xFFFFULL) {
                    if (error != nullptr) {
                        *error = "invalid bool mask token on line " + std::to_string(lineNo);
                    }
                    return false;
                }
                hasMask = true;
            }
        }
        if (!hasMask) {
            if (error != nullptr) {
                *error = "missing mask= value on line " + std::to_string(lineNo);
            }
            return false;
        }
        const uint16_t mask16 = static_cast<uint16_t>(rawMask);
        if (hasState) {
            outSet.PerStateMasks.push_back({stateKey, mask16});
        } else if (std::find(outSet.GlobalMasks.begin(), outSet.GlobalMasks.end(), mask16) ==
                   outSet.GlobalMasks.end()) {
            outSet.GlobalMasks.push_back(mask16);
        }
    }
    return true;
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

    ExtraVertexBoolMaskSet extraVertexBoolMasks;
    const ExtraVertexBoolMaskSet* extraVertexBoolMasksPtr = nullptr;
    if (!options.ExtraVertexBoolMasksPath.empty()) {
        std::vector<uint8_t> maskBytes;
        if (!ReadFileBytes(options.ExtraVertexBoolMasksPath, maskBytes)) {
            if (error != nullptr) {
                *error = "could not read extra vertex bool masks file: " +
                         options.ExtraVertexBoolMasksPath.string();
            }
            return false;
        }
        const std::string_view maskText(
            reinterpret_cast<const char*>(maskBytes.data()), maskBytes.size());
        std::string parseErr;
        if (!ParseExtraVertexBoolMasksText(maskText, extraVertexBoolMasks, &parseErr)) {
            if (error != nullptr) {
                *error = "failed parsing extra vertex bool masks (" +
                         options.ExtraVertexBoolMasksPath.string() + "): " + parseErr;
            }
            return false;
        }
        if (!extraVertexBoolMasks.Empty()) {
            extraVertexBoolMasksPtr = &extraVertexBoolMasks;
        }
    }

    const auto isCancelled = [&]() noexcept -> bool {
        return options.CancelRequested != nullptr &&
               options.CancelRequested->load(std::memory_order_acquire);
    };
    const auto maybeYield = [&](size_t index, size_t stride) {
        if (options.YieldCallback && (index % stride) == 0U) {
            options.YieldCallback();
        }
    };
    std::mutex progressMutex;
    auto lastProgressAt = std::chrono::steady_clock::now() - std::chrono::milliseconds(200);
    const char* lastProgressStage = nullptr;
    size_t lastProgressDone = 0U;
    const auto reportProgress = [&](size_t done, size_t total, const char* stageLabel, bool force) {
        if (!options.ProgressCallback) return;
        std::lock_guard<std::mutex> lock(progressMutex);
        const bool stageChanged = (lastProgressStage != stageLabel);
        if (stageChanged) {
            lastProgressStage = stageLabel;
            lastProgressDone = 0U;
        }
        const size_t monotonicDone = std::min(total, std::max(done, lastProgressDone));
        const auto now = std::chrono::steady_clock::now();
        if (!force && !stageChanged && (now - lastProgressAt) < std::chrono::milliseconds(80)) {
            return;
        }
        lastProgressAt = now;
        lastProgressDone = monotonicDone;
        options.ProgressCallback(monotonicDone, total, stageLabel);
    };
    if (isCancelled()) {
        if (error != nullptr) *error = "cancelled";
        return false;
    }

    // 1. Scan code.bin (DVLB vertex programs + fixed eft/lyt/Mii fragment combiners).
    std::vector<uint8_t> codeBytes;
    if (!codeBinPath.empty()) {
        reportProgress(0U, 1U, "code", true);
        if (!ReadFileBytes(codeBinPath, codeBytes)) {
            if (error != nullptr) *error = "could not read code.bin: " + codeBinPath.string();
            return false;
        }
        EmitVertexJobsFromBytes(codeBytes, seenVertexKeys, outJobs, stats,
                                extraVertexBoolMasksPtr, options.FastVertexMul,
                                options.SlicePositionOnly, options.BiasTexcoordVForTopDownFlip);
        CollectCodeBinFragmentRegs(codeBytes, fragRegs, stats.FoundCodeBinEftTable);
        reportProgress(1U, 1U, "code", true);
        if (options.YieldCallback) {
            options.YieldCallback();
        }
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
        if (options.YieldCallback) {
            options.YieldCallback();
        }
        const unsigned workers = options.SingleThreaded ? 1U : ExtractWorkerCount(extents.size());
        reportProgress(0U, extents.size(), "files", true);
        if (workers <= 1U) {
            ArchiveWorkerAccum acc;
            acc.ExtraVertexBoolMasks = extraVertexBoolMasksPtr;
            acc.FastVertexMul = options.FastVertexMul;
            acc.SlicePositionOnly = options.SlicePositionOnly;
            acc.BiasTexcoordV = options.BiasTexcoordVForTopDownFlip;
            std::vector<uint8_t> buf;
            for (size_t idx = 0U; idx < extents.size(); ++idx) {
                if (isCancelled()) {
                    if (error != nullptr) *error = "cancelled";
                    return false;
                }
                maybeYield(idx, 4U);
                const auto& ext = extents[idx];
                if (ext.Size > 0U && ext.Size <= (32ULL << 20)) {
                    buf.resize(static_cast<size_t>(ext.Size));
                    img.seekg(static_cast<std::streamoff>(ext.FileOffset));
                    if (img.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(ext.Size))) {
                        ProcessArchiveBuffer(buf, acc);
                    }
                }
                const size_t doneCount = idx + 1U;
                reportProgress(doneCount, extents.size(), "files",
                               doneCount == extents.size() || (doneCount % 8U) == 0U);
            }
            if (options.YieldCallback) {
                options.YieldCallback();
            }
            std::vector<ArchiveWorkerAccum> one;
            one.push_back(std::move(acc));
            MergeWorkerAccums(one, seenVertexKeys, outJobs, fragRegs, stats, sawFlyt, sawBch, sawCmb);
        } else {
            img.close();
            std::vector<ArchiveWorkerAccum> accums(workers);
            for (auto& acc : accums) {
                acc.ExtraVertexBoolMasks = extraVertexBoolMasksPtr;
                acc.FastVertexMul = options.FastVertexMul;
                acc.SlicePositionOnly = options.SlicePositionOnly;
                acc.BiasTexcoordV = options.BiasTexcoordVForTopDownFlip;
            }
            std::atomic<size_t> nextIdx{0U};
            std::atomic<size_t> doneIdx{0U};
            RunParallelWorkerLoop(workers, [&](unsigned w) {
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
                    if (ext.Size > 0U && ext.Size <= (32ULL << 20)) {
                        buf.resize(static_cast<size_t>(ext.Size));
                        localImg.seekg(static_cast<std::streamoff>(ext.FileOffset));
                        if (localImg.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(ext.Size))) {
                            ProcessArchiveBuffer(buf, acc);
                        }
                    }
                    const size_t doneCount = doneIdx.fetch_add(1U, std::memory_order_acq_rel) + 1U;
                    reportProgress(doneCount, extents.size(), "files",
                                   doneCount == extents.size() || (doneCount % 8U) == 0U);
                }
            });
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
        reportProgress(0U, szsFiles.size(), "files", true);
        if (workers <= 1U) {
            ArchiveWorkerAccum acc;
            acc.ExtraVertexBoolMasks = extraVertexBoolMasksPtr;
            acc.FastVertexMul = options.FastVertexMul;
            acc.SlicePositionOnly = options.SlicePositionOnly;
            acc.BiasTexcoordV = options.BiasTexcoordVForTopDownFlip;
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
                const size_t doneCount = idx + 1U;
                reportProgress(doneCount, szsFiles.size(), "files",
                               doneCount == szsFiles.size() || (doneCount % 8U) == 0U);
            }
            if (options.YieldCallback) {
                options.YieldCallback();
            }
            std::vector<ArchiveWorkerAccum> one;
            one.push_back(std::move(acc));
            MergeWorkerAccums(one, seenVertexKeys, outJobs, fragRegs, stats, sawFlyt, sawBch, sawCmb);
        } else {
            std::vector<ArchiveWorkerAccum> accums(workers);
            for (auto& acc : accums) {
                acc.ExtraVertexBoolMasks = extraVertexBoolMasksPtr;
                acc.FastVertexMul = options.FastVertexMul;
                acc.SlicePositionOnly = options.SlicePositionOnly;
                acc.BiasTexcoordV = options.BiasTexcoordVForTopDownFlip;
            }
            std::atomic<size_t> nextIdx{0U};
            std::atomic<size_t> doneIdx{0U};
            RunParallelWorkerLoop(workers, [&](unsigned w) {
                std::vector<uint8_t> buf;
                auto& acc = accums[w];
                for (;;) {
                    if (isCancelled()) break;
                    const size_t i = nextIdx.fetch_add(1U, std::memory_order_relaxed);
                    if (i >= szsFiles.size()) break;
                    if (ReadFileBytes(szsFiles[i], buf)) {
                        ProcessArchiveBuffer(buf, acc);
                    }
                    const size_t doneCount = doneIdx.fetch_add(1U, std::memory_order_acq_rel) + 1U;
                    reportProgress(doneCount, szsFiles.size(), "files",
                                   doneCount == szsFiles.size() || (doneCount % 8U) == 0U);
                }
            });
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
    if (sawCmb || sawBch) {
        CollectCodeBinTevBlockFragmentRegs(codeBytes, fragRegs);
    }
    if (sawCmb) {
        CollectCmbUiFragmentRegs(fragRegs);
    }
    if (!options.ExtraFragmentStatesPath.empty()) {
        std::ifstream extraIn(options.ExtraFragmentStatesPath);
        if (!extraIn) {
            if (error != nullptr) {
                *error = "could not open extra fragment states file: " +
                         options.ExtraFragmentStatesPath.string();
            }
            return false;
        }
        std::string line;
        while (std::getline(extraIn, line)) {
            ExtraFragmentStateRecord rec;
            if (ParseExtraFragmentStateLine(line, rec)) {
                fragRegs.Add(std::move(rec.Regs), rec.Weight, rec.EmitExplicitDepth,
                             rec.Tex0Type, rec.ColorWriteMask, rec.ColorFormat,
                             rec.DepthWriteEnabled, /*extraSeeded=*/true);
                ++stats.ExtraFragmentStatesSeeded;
            }
        }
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
    // fixed-function raster depth. Emit explicit depth for all qualifying
    // buckets when BCH/FLYT/CMB content is present, and strictly per-bucket
    // for extra-seeded states with EmitExplicitDepth enabled on pure CGFX/NW4C
    // titles so seeding extra_fragment_states.txt does not double CGFX jobs.
    const bool titleNeedsExplicitDepth = sawBch || sawFlyt || sawCmb;
    const auto& items = fragRegs.Items();
    struct TranslatedVariant {
        uint64_t Key = 0U;
        uint32_t Weight = 0U;
        std::string Source;
    };
    struct TranslatedFrag {
        bool Ok = false;
        std::vector<TranslatedVariant> Variants;
    };
    std::vector<TranslatedFrag> translatedFrags(items.size());
    const Sm3dlPicaFastMathDialect fastMathDialect = options.FastMathDialect;
    const bool isV9FastMath = IsFastMathV9ActiveForDialect(fastMathDialect);
    const bool isV9Deko3dHw = IsDeko3dHwActiveForDialect(fastMathDialect);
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
        state.Textures[0].Type = bucket.Tex0Type;
        state.Texture2UsesCoordinate1 = ((packet.Registers[0x080U] >> 13U) & 1U) != 0U;
        state.OutputMerger.ColorWriteMask = bucket.ColorWriteMask;
        state.Framebuffer.ColorFormat = bucket.ColorFormat;
        state.OutputMerger.Depth.WriteEnabled = bucket.DepthWriteEnabled;

        auto& dst = translatedFrags[idx];
        auto tryEmitVariant = [&](const Sm3dlPicaDecodedDrawState& variantState,
                                  uint32_t weight) -> bool {
            Sm3dlPicaGeneratedFragmentShader generated;
            std::string genErr;
            std::string translated;
            if (!GenerateSm3dlPicaFragmentShader(packet, variantState, generated, &genErr,
                                                 Sm3dlPicaShaderBuildPurpose::OfflineSource,
                                                 Sm3dlPicaTevMode::Specialized,
                                                 fastMathDialect) ||
                !Fast::Renderer3ds::TranslatePicaShaderToOpenGl43(generated.Source, translated, &genErr)) {
                return false;
            }
            const uint64_t key =
                Fast::Deko3d::ShaderTextKey(Fast::Deko3d::ShaderStage::Fragment, translated);
            for (const auto& existing : dst.Variants) {
                if (existing.Key == key) {
                    return true;
                }
            }
            dst.Variants.push_back({key, weight, std::move(translated)});
            return true;
        };

        if (!tryEmitVariant(state, bucket.Weight)) {
            return;
        }
        dst.Ok = true;

        const uint32_t reg104 = packet.Registers[0x104U];
        const bool hasAlphaTest = (reg104 & 1U) != 0U;
        const uint8_t alphaFn = static_cast<uint8_t>((reg104 >> 4U) & 7U);

        // Wave 13B-2 v9 variants:
        // (a) Read-only-Z/S ROP alpha-test Early-Z vs depth-writing shader-discard
        //     variant for alpha-tested draws (Less/LEqual/Greater/GEqual).
        if (isV9Deko3dHw && hasAlphaTest && alphaFn >= 4U && alphaFn <= 7U) {
            auto altDepthWriteState = state;
            altDepthWriteState.OutputMerger.Depth.WriteEnabled =
                !state.OutputMerger.Depth.WriteEnabled;
            (void)tryEmitVariant(altDepthWriteState, bucket.Weight);
        }
        // (b) Dead opaque alpha variant (RGB-only ColorWriteMask=0x7 / RGB8) for
        //     non-alpha-tested draws so titles rendering opaque passes to RGB8 or
        //     with ColorWriteMask=0x7 hit precompiled dead-alpha shaders.
        if (isV9FastMath && (!hasAlphaTest || alphaFn == 1U)) {
            auto altAlphaMaskState = state;
            const bool currentlyDead =
                Sm3dlPicaFragmentOutputAlphaDead(packet, state, Sm3dlPicaTevMode::Specialized);
            if (currentlyDead) {
                altAlphaMaskState.OutputMerger.ColorWriteMask = 0x0FU;
                altAlphaMaskState.Framebuffer.ColorFormat = 0U;
            } else {
                altAlphaMaskState.OutputMerger.ColorWriteMask = 0x07U;
            }
            (void)tryEmitVariant(altAlphaMaskState, bucket.Weight);
        }

        if ((titleNeedsExplicitDepth && bucket.EmitExplicitDepth) ||
            bucket.ExtraEmitExplicitDepth) {
            // NearPlane=1.0F with DepthRange=-1.0F yields farZ=2.0F (>1.0F),
            // which intentionally selects the out-of-range explicit gl_FragDepth
            // form even when v9 in-range viewport depth folding is active.
            auto explicitState = state;
            explicitState.Viewport.NearPlane = 1.0F;
            const uint32_t explicitWeight =
                bucket.Weight > 1U ? (bucket.Weight / 2U) : bucket.Weight;
            (void)tryEmitVariant(explicitState, explicitWeight);
            if (isV9Deko3dHw && hasAlphaTest && alphaFn >= 4U && alphaFn <= 7U) {
                auto explicitAltDepthWrite = explicitState;
                explicitAltDepthWrite.OutputMerger.Depth.WriteEnabled =
                    !explicitState.OutputMerger.Depth.WriteEnabled;
                (void)tryEmitVariant(explicitAltDepthWrite, explicitWeight);
            }
            if (isV9FastMath && (!hasAlphaTest || alphaFn == 1U) &&
                !Sm3dlPicaFragmentOutputAlphaDead(packet, explicitState, Sm3dlPicaTevMode::Specialized)) {
                auto explicitDeadAlpha = explicitState;
                explicitDeadAlpha.OutputMerger.ColorWriteMask = 0x07U;
                (void)tryEmitVariant(explicitDeadAlpha, explicitWeight);
            }
        }
    };

    const unsigned genWorkers = options.SingleThreaded ? 1U : ExtractWorkerCount(items.size());
    reportProgress(0U, items.size(), "shaders", true);
    if (genWorkers <= 1U) {
        for (size_t i = 0U; i < items.size(); ++i) {
            if (isCancelled()) {
                if (error != nullptr) *error = "cancelled";
                return false;
            }
            maybeYield(i, 8U);
            translateOne(i);
            const size_t doneCount = i + 1U;
            reportProgress(doneCount, items.size(), "shaders",
                           doneCount == items.size() || (doneCount % 16U) == 0U);
        }
    } else {
        std::atomic<size_t> nextIdx{0U};
        std::atomic<size_t> doneIdx{0U};
        RunParallelWorkerLoop(genWorkers, [&](unsigned) {
            for (;;) {
                if (isCancelled()) break;
                const size_t i = nextIdx.fetch_add(1U, std::memory_order_relaxed);
                if (i >= items.size()) break;
                translateOne(i);
                const size_t doneCount = doneIdx.fetch_add(1U, std::memory_order_acq_rel) + 1U;
                reportProgress(doneCount, items.size(), "shaders",
                               doneCount == items.size() || (doneCount % 16U) == 0U);
            }
        });
        if (isCancelled()) {
            if (error != nullptr) *error = "cancelled";
            return false;
        }
    }

    std::unordered_map<uint64_t, size_t> fragKeyToIndex;
    fragKeyToIndex.reserve(titleNeedsExplicitDepth ? items.size() * 2U : items.size());
    auto pushFragJob = [&](uint64_t key, uint32_t weight, std::string&& source, bool hotSeeded) {
        const auto existing = fragKeyToIndex.find(key);
        if (existing != fragKeyToIndex.end()) {
            outJobs[existing->second].PriorityWeight += weight;
            outJobs[existing->second].HotSeeded = outJobs[existing->second].HotSeeded || hotSeeded;
        } else {
            fragKeyToIndex.emplace(key, outJobs.size());
            outJobs.push_back({Fast::Deko3d::ShaderStage::Fragment, key, weight, std::move(source), hotSeeded});
            ++stats.UniqueFragmentJobs;
        }
    };
    for (size_t idx = 0U; idx < translatedFrags.size(); ++idx) {
        auto& item = translatedFrags[idx];
        if (!item.Ok) {
            ++stats.GenerationFailures;
            continue;
        }
        const bool hotSeeded = items[idx].ExtraSeeded;
        for (auto& variant : item.Variants) {
            pushFragJob(variant.Key, variant.Weight, std::move(variant.Source), hotSeeded);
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
        pushFragJob(key, 1000000U, std::move(translated), false);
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

namespace {

bool WriteDeko3dShaderPackInternal(const std::filesystem::path& packPath,
                                   std::vector<CompiledShaderBlob> entries,
                                   size_t* writtenCount,
                                   std::string* error,
                                   const std::function<bool()>& yieldBetweenChunks) {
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
        constexpr size_t kFastChunkBytes = 2U << 20;
        constexpr size_t kWriteYieldBytes = 256U << 10;
        const size_t flushThreshold = yieldBetweenChunks ? kWriteYieldBytes : kFastChunkBytes;
        std::vector<uint8_t> writeBuf;
        writeBuf.reserve(flushThreshold + (64U << 10));
        bool cancelled = false;
        auto flushBuf = [&]() -> bool {
            if (writeBuf.empty()) return true;
            out.write(reinterpret_cast<const char*>(writeBuf.data()),
                      static_cast<std::streamsize>(writeBuf.size()));
            writeBuf.clear();
            if (!out) return false;
            if (yieldBetweenChunks && !yieldBetweenChunks()) {
                out.close();
                std::error_code rmEc;
                std::filesystem::remove(tmpPath, rmEc);
                if (error != nullptr) *error = "cancelled";
                cancelled = true;
                return false;
            }
            return true;
        };
        auto appendBytes = [&](const void* data, size_t len) -> bool {
            if (len == 0U) return true;
            const auto* src = static_cast<const uint8_t*>(data);
            if (writeBuf.size() + len > flushThreshold && !writeBuf.empty()) {
                if (!flushBuf()) return false;
            }
            if (len >= flushThreshold) {
                out.write(reinterpret_cast<const char*>(src), static_cast<std::streamsize>(len));
                if (!out) return false;
                if (yieldBetweenChunks && !yieldBetweenChunks()) {
                    out.close();
                    std::error_code rmEc;
                    std::filesystem::remove(tmpPath, rmEc);
                    if (error != nullptr) *error = "cancelled";
                    cancelled = true;
                    return false;
                }
                return true;
            }
            writeBuf.insert(writeBuf.end(), src, src + len);
            return true;
        };
        const uint32_t header[4] = {Fast::Deko3d::kShaderPackMagic, Fast::Deko3d::kShaderPackVersion, count, 0U};
        bool writeOk = appendBytes(header, sizeof(header));
        if (writeOk && !table.empty()) {
            writeOk = appendBytes(table.data(), table.size() * sizeof(Fast::Deko3d::ShaderPackEntry));
        }
        for (const auto& item : valid) {
            if (!writeOk) break;
            writeOk = appendBytes(item.Dksh.data(), item.Dksh.size());
        }
        if (writeOk) {
            writeOk = flushBuf();
        }
        if (out.is_open()) {
            out.close();
        }
        if (!writeOk || (!cancelled && !out)) {
            std::error_code rmEc;
            std::filesystem::remove(tmpPath, rmEc);
            if (error != nullptr && !cancelled) *error = "short write on temp shader pack";
            return false;
        }
    }
    if (!AtomicRenameOverwrite(tmpPath, packPath, error)) {
        return false;
    }
    if (writtenCount != nullptr) *writtenCount = valid.size();
    return true;
}

} // namespace

bool WriteDeko3dShaderPack(const std::filesystem::path& packPath,
                           std::vector<CompiledShaderBlob> entries,
                           size_t* writtenCount,
                           std::string* error) {
    return WriteDeko3dShaderPackInternal(packPath, std::move(entries), writtenCount, error, {});
}

bool WriteDeko3dShaderPack(const std::filesystem::path& packPath,
                           std::vector<CompiledShaderBlob> entries,
                           size_t* writtenCount,
                           std::string* error,
                           const std::function<bool()>& yieldBetweenChunks) {
    return WriteDeko3dShaderPackInternal(packPath, std::move(entries), writtenCount, error, yieldBetweenChunks);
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
    size_t totalBytes = exists ? 0U : 8U;
    for (const auto& item : entries) {
        totalBytes += sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint32_t) + item.Dksh.size();
    }
    std::vector<uint8_t> buf;
    buf.reserve(totalBytes);
    auto appendRaw = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    };
    if (!exists) {
        const uint32_t header[2] = {kPartialLogMagic, kPartialLogVersion};
        appendRaw(header, sizeof(header));
    }
    for (const auto& item : entries) {
        const uint32_t stage = static_cast<uint32_t>(item.Stage);
        const uint32_t size = static_cast<uint32_t>(item.Dksh.size());
        appendRaw(&item.Key, sizeof(item.Key));
        appendRaw(&stage, sizeof(stage));
        appendRaw(&size, sizeof(size));
        if (size != 0U) {
            appendRaw(item.Dksh.data(), size);
        }
    }
    std::ofstream out(partPath, std::ios::binary | std::ios::app);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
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

size_t LoadPrewarmShaderKeySet(const std::filesystem::path& path,
                               std::unordered_set<uint64_t>& outKeys) {
    outKeys.clear();
    if (path.empty()) return 0U;
    std::ifstream in(path);
    if (!in) return 0U;

    const auto tryParseHex64 = [](std::string_view token, uint64_t& outVal) noexcept -> bool {
        if (token.starts_with("key=")) token.remove_prefix(4U);
        else if (token.starts_with("hash=")) token.remove_prefix(5U);
        if (token.starts_with("0x") || token.starts_with("0X")) token.remove_prefix(2U);
        if (token.ends_with(".dksh")) token.remove_suffix(5U);
        if (token.empty() || token.size() > 16U) return false;
        uint64_t val = 0U;
        for (const char ch : token) {
            uint64_t digit = 0U;
            if (ch >= '0' && ch <= '9') digit = static_cast<uint64_t>(ch - '0');
            else if (ch >= 'a' && ch <= 'f') digit = static_cast<uint64_t>(10 + (ch - 'a'));
            else if (ch >= 'A' && ch <= 'F') digit = static_cast<uint64_t>(10 + (ch - 'A'));
            else return false;
            val = (val << 4U) | digit;
        }
        if (val == 0U) return false;
        outVal = val;
        return true;
    };

    std::string line;
    while (std::getline(in, line)) {
        std::string_view sv(line);
        while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
            sv.remove_prefix(1U);
        }
        if (sv.empty() || sv.front() == '#' || sv.front() == ';') continue;
        size_t pos = 0U;
        while (pos < sv.size()) {
            while (pos < sv.size() && (sv[pos] == ' ' || sv[pos] == '\t' || sv[pos] == ',' || sv[pos] == '\r')) {
                ++pos;
            }
            const size_t start = pos;
            while (pos < sv.size() && sv[pos] != ' ' && sv[pos] != '\t' && sv[pos] != ',' && sv[pos] != '\r') {
                ++pos;
            }
            if (pos > start) {
                uint64_t key = 0U;
                if (tryParseHex64(sv.substr(start, pos - start), key)) {
                    outKeys.insert(key);
                }
            }
        }
    }
    return outKeys.size();
}

void OrderPendingPrecompileJobs(std::vector<const StaticPrecompileShaderJob*>& pending,
                                bool prioritizeForUpdateCap,
                                const std::unordered_set<uint64_t>* prewarmKeys) noexcept {
    if (!prioritizeForUpdateCap || pending.size() <= 1U) {
        return;
    }
    // Under a bounded update budget, compile hot seeded / prewarmed shaders
    // first, then parametric uber fallbacks (12 small stages so zero draws ever
    // drop), then vertex stages (which block on first draw), then specialized
    // fragments by frequency weight.
    auto bucketOf = [&](const StaticPrecompileShaderJob* j) noexcept -> uint8_t {
        if (j == nullptr) return 4U;
        if (j->HotSeeded || (prewarmKeys != nullptr && prewarmKeys->count(j->Key) != 0U)) {
            return 0U;
        }
        if (j->Stage == Fast::Deko3d::ShaderStage::Fragment && j->PriorityWeight >= 1000000U) {
            return 1U;
        }
        if (j->Stage == Fast::Deko3d::ShaderStage::Vertex) {
            return 2U;
        }
        return 3U;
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

void OrderPendingPrecompileJobs(std::vector<const StaticPrecompileShaderJob*>& pending,
                                bool prioritizeForUpdateCap) noexcept {
    OrderPendingPrecompileJobs(pending, prioritizeForUpdateCap, nullptr);
}

void PrioritizeAndCapBackgroundUpgradeJobs(std::vector<const StaticPrecompileShaderJob*>& pending,
                                           const std::unordered_set<uint64_t>& prewarmKeys,
                                           size_t maxTotalNonReused,
                                           size_t alreadyResumed) noexcept {
    OrderPendingPrecompileJobs(pending, /*prioritizeForUpdateCap=*/true, &prewarmKeys);
    if (maxTotalNonReused == 0U) {
        return;
    }
    size_t mustKeepCount = 0U;
    while (mustKeepCount < pending.size() &&
           IsMustKeepUpdatePrecompileJob(pending[mustKeepCount], &prewarmKeys)) {
        ++mustKeepCount;
    }
    const size_t remainingCap =
        maxTotalNonReused > alreadyResumed ? (maxTotalNonReused - alreadyResumed) : 0U;
    const size_t keepCount = std::max(remainingCap, mustKeepCount);
    if (pending.size() > keepCount) {
        pending.resize(keepCount);
    }
}

uint64_t ComputeExtraFragmentStatesFingerprintFromBytes(std::string_view content) noexcept {
    if (content.empty()) {
        return 0ULL;
    }
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned char ch : content) {
        hash ^= static_cast<uint64_t>(ch);
        hash *= 1099511628211ULL;
    }
    const uint64_t size = static_cast<uint64_t>(content.size());
    for (uint32_t shift = 0U; shift < 64U; shift += 8U) {
        hash ^= (size >> shift) & 0xFFULL;
        hash *= 1099511628211ULL;
    }
    return hash == 0ULL ? 1ULL : hash;
}

uint64_t ComputeExtraFragmentStatesFingerprint(
    const std::filesystem::path& extraStatesPath) noexcept {
    if (extraStatesPath.empty()) {
        return 0ULL;
    }
    try {
        std::ifstream input(extraStatesPath, std::ios::binary);
        if (!input) {
            return 0ULL;
        }
        std::string content((std::istreambuf_iterator<char>(input)),
                            std::istreambuf_iterator<char>());
        return ComputeExtraFragmentStatesFingerprintFromBytes(content);
    } catch (...) {
        return 0ULL;
    }
}

std::string BuildShaderPrecompileStamp(std::string_view uamIdentity,
                                       bool fastMath,
                                       uint64_t romfsSize,
                                       uint64_t codeSize,
                                       uint32_t recipeVersion,
                                       uint64_t extraStatesFingerprint) {
    std::ostringstream oss;
    oss << "recipe=" << recipeVersion
        << " uam=" << (uamIdentity.empty() ? "none" : uamIdentity)
        << " fast=" << (fastMath ? 1 : 0)
        << " romfs=" << romfsSize
        << " code=" << codeSize;
    if (extraStatesFingerprint != 0ULL) {
        char extraBuf[24];
        std::snprintf(extraBuf, sizeof(extraBuf), " extra=%016llx",
                      static_cast<unsigned long long>(extraStatesFingerprint));
        oss << extraBuf;
    }
    oss << "\n";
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
                                       uint32_t currentRecipeVersion,
                                       uint64_t extraStatesFingerprint,
                                       bool requireExactExtraStates) {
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
    if (requireExactExtraStates) {
        return stamp == BuildShaderPrecompileStamp(
                            uamIdentity, fastMath, romfsSize, codeSize, existingVersion, extraStatesFingerprint);
    }
    const std::string baseStamp =
        BuildShaderPrecompileStamp(uamIdentity, fastMath, romfsSize, codeSize, existingVersion, 0ULL);
    if (stamp == baseStamp) {
        return true;
    }
    if (baseStamp.empty() || baseStamp.back() != '\n') {
        return false;
    }
    const std::string_view basePrefix(baseStamp.data(), baseStamp.size() - 1U);
    constexpr std::string_view kExtraPrefix = " extra=";
    constexpr size_t kExtraHexDigits = 16U;
    if (stamp.size() != basePrefix.size() + kExtraPrefix.size() + kExtraHexDigits + 1U ||
        stamp.back() != '\n' ||
        stamp.substr(0U, basePrefix.size()) != basePrefix ||
        stamp.substr(basePrefix.size(), kExtraPrefix.size()) != kExtraPrefix) {
        return false;
    }
    const std::string_view hexPart =
        stamp.substr(basePrefix.size() + kExtraPrefix.size(), kExtraHexDigits);
    for (const char ch : hexPart) {
        const bool isHex =
            (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
        if (!isHex) {
            return false;
        }
    }
    return true;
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

double EstimateParallelPrecompileRemainingSeconds(size_t doneVert,
                                                  size_t remVert,
                                                  double vertCpuElapsedSec,
                                                  size_t doneFrag,
                                                  size_t remFrag,
                                                  double fragCpuElapsedSec,
                                                  double wallElapsedSec,
                                                  size_t workerCount) noexcept {
    const double remCpuSec = EstimatePrecompileRemainingSeconds(
        doneVert, remVert, vertCpuElapsedSec, doneFrag, remFrag, fragCpuElapsedSec);
    if (remCpuSec <= 0.0) {
        return 0.0;
    }
    const size_t clampedWorkers = std::max<size_t>(1U, workerCount);
    if (clampedWorkers == 1U || wallElapsedSec <= 0.0) {
        return remCpuSec;
    }
    const double totalCpuSec = std::max(0.0, vertCpuElapsedSec) + std::max(0.0, fragCpuElapsedSec);
    if (totalCpuSec <= 0.0) {
        return remCpuSec;
    }
    const double observedParallelism =
        std::clamp(totalCpuSec / wallElapsedSec, 1.0, static_cast<double>(clampedWorkers));
    return remCpuSec / observedParallelism;
}

ParallelPrecompileWorkPoolResult ExecuteParallelPrecompileWorkPool(
    const std::vector<const StaticPrecompileShaderJob*>& pending,
    const std::unordered_set<uint64_t>* prewarmKeys,
    const PrecompileBootBudget& budget,
    size_t workerCount,
    const std::filesystem::path& partPath,
    std::vector<CompiledShaderBlob>& outCompiled,
    const std::function<bool(Fast::Deko3d::ShaderStage stage,
                             std::string_view glsl,
                             std::vector<uint8_t>& outDksh)>& compileStage,
    std::atomic<bool>* cancelFlag,
    size_t batchFlushSize) {
    ParallelPrecompileWorkPoolResult result{};
    if (pending.empty() || !compileStage) {
        return result;
    }
    const size_t effectiveWorkers =
        std::min<size_t>(std::max<size_t>(1U, workerCount), pending.size());
    const size_t flushThreshold = std::max<size_t>(1U, batchFlushSize);
    const auto compileStart = std::chrono::steady_clock::now();

    std::atomic<size_t> nextIndex{0U};
    std::atomic<size_t> hotFragCompiled{0U};
    std::atomic<bool> budgetReached{false};
    std::atomic<size_t> compiledOk{0U};
    std::atomic<size_t> compiledFailed{0U};
    std::atomic<size_t> doneVert{0U};
    std::atomic<size_t> doneFrag{0U};
    std::mutex sharedMutex;
    std::mutex partFileMutex;
    std::vector<CompiledShaderBlob> sharedBatch;
    sharedBatch.reserve(flushThreshold);

    auto runWorker = [&]() {
        for (;;) {
            if ((cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire)) ||
                budgetReached.load(std::memory_order_acquire)) {
                break;
            }
            const size_t i = nextIndex.fetch_add(1U, std::memory_order_relaxed);
            if (i >= pending.size()) {
                break;
            }
            const StaticPrecompileShaderJob* job = pending[i];
            if (job == nullptr) {
                continue;
            }
            const bool isMustKeep = IsMustKeepUpdatePrecompileJob(job, prewarmKeys);
            const double compileElapsedBefore =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - compileStart).count();
            if (ShouldStopPrecompileForBudget(
                    budget, compileElapsedBefore, isMustKeep,
                    hotFragCompiled.load(std::memory_order_acquire))) {
                budgetReached.store(true, std::memory_order_release);
                break;
            }
            std::vector<uint8_t> dksh;
            bool ok = false;
            if (compileStage(job->Stage, job->Glsl, dksh)) {
                const auto scratch = Fast::Deko3d::DkshPerWarpScratchBytes(dksh);
                ok = scratch.has_value() && *scratch <= Fast::Deko3d::kPerWarpScratchBytes;
            }
            std::vector<CompiledShaderBlob> flushBatch;
            if (ok) {
                {
                    std::lock_guard<std::mutex> lock(sharedMutex);
                    sharedBatch.push_back({job->Stage, job->Key, dksh});
                    outCompiled.push_back({job->Stage, job->Key, std::move(dksh)});
                    if (sharedBatch.size() >= flushThreshold) {
                        flushBatch.swap(sharedBatch);
                        sharedBatch.reserve(flushThreshold);
                    }
                }
                compiledOk.fetch_add(1U, std::memory_order_relaxed);
                if (job->Stage == Fast::Deko3d::ShaderStage::Fragment &&
                    job->PriorityWeight < 1000000U) {
                    hotFragCompiled.fetch_add(1U, std::memory_order_release);
                }
            } else {
                compiledFailed.fetch_add(1U, std::memory_order_relaxed);
            }
            if (job->Stage == Fast::Deko3d::ShaderStage::Vertex) {
                doneVert.fetch_add(1U, std::memory_order_relaxed);
            } else {
                doneFrag.fetch_add(1U, std::memory_order_relaxed);
            }
            if (!flushBatch.empty() && !partPath.empty()) {
                std::lock_guard<std::mutex> fileLock(partFileMutex);
                (void)AppendPartialPrecompileLog(partPath, flushBatch);
            }
        }
    };

    if (effectiveWorkers == 1U) {
        runWorker();
    } else {
        std::vector<std::thread> workers;
        workers.reserve(effectiveWorkers);
        for (size_t w = 0U; w < effectiveWorkers; ++w) {
            workers.emplace_back(runWorker);
        }
        for (auto& t : workers) {
            t.join();
        }
    }

    if (!sharedBatch.empty() && !partPath.empty()) {
        (void)AppendPartialPrecompileLog(partPath, sharedBatch);
        sharedBatch.clear();
    }

    result.CompiledOk = compiledOk.load(std::memory_order_relaxed);
    result.CompiledFailed = compiledFailed.load(std::memory_order_relaxed);
    result.DoneVert = doneVert.load(std::memory_order_relaxed);
    result.DoneFrag = doneFrag.load(std::memory_order_relaxed);
    result.Cancelled = (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire));
    result.BudgetReached = budgetReached.load(std::memory_order_acquire);
    return result;
}

std::string FormatPrecompileEta(double remainingSeconds) {
    const unsigned totalSec = static_cast<unsigned>(std::max(1.0, std::ceil(remainingSeconds)));
    char buf[32];
    if (totalSec >= 60U) {
        const unsigned mins = totalSec / 60U;
        const unsigned secs = totalSec % 60U;
        std::snprintf(buf, sizeof(buf), "~%um %us left", mins, secs);
    } else {
        std::snprintf(buf, sizeof(buf), "~%us left", totalSec);
    }
    return std::string(buf);
}

namespace {

std::atomic<uint32_t>& ActiveShaderPackRecipeStorage() noexcept {
    static std::atomic<uint32_t> recipe{0U};
    return recipe;
}

} // namespace

uint32_t ActiveShaderPackRecipeVersion() noexcept {
    return ActiveShaderPackRecipeStorage().load(std::memory_order_acquire);
}

void SetActiveShaderPackRecipeVersion(uint32_t recipeVersion) noexcept {
    ActiveShaderPackRecipeStorage().store(recipeVersion, std::memory_order_release);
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

} // namespace

void PopulateOnConsolePrecompileExtractOptions(
    const std::filesystem::path& cacheDir,
    bool sawExtraFragmentStates,
    bool sawExtraVertexBoolMasks,
    const SwitchOnConsolePrecompilePolicy& policy,
    StaticPrecompileExtractOptions& outOpts) {
    if (sawExtraFragmentStates) {
        outOpts.ExtraFragmentStatesPath = cacheDir / "extra_fragment_states.txt";
    } else {
        outOpts.ExtraFragmentStatesPath.clear();
    }
    if (sawExtraVertexBoolMasks) {
        outOpts.ExtraVertexBoolMasksPath = cacheDir / "extra_vertex_bool_masks.txt";
    } else {
        outOpts.ExtraVertexBoolMasksPath.clear();
    }
    outOpts.FastVertexMul =
        (policy.FastVertexMulConfigOverride >= 0)
            ? (policy.FastVertexMulConfigOverride != 0)
            : policy.EnableFastVertexMul;
    outOpts.SlicePositionOnly =
        (policy.PositionOnlySliceConfigOverride >= 0)
            ? (policy.PositionOnlySliceConfigOverride != 0)
            : policy.EnablePositionOnlyVertexSlicing;
#if defined(__SWITCH__)
    outOpts.BiasTexcoordVForTopDownFlip =
        StarboardCtr::GetTitleIdentity().ExactPicaBottomUpTexcoordV;
#endif
}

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
        if (!SwitchBootConfigFilePresent(name)) {
            return true;
        }
        if (std::FILE* f = std::fopen((switchRootDir / "config" / name).c_str(), "rb")) {
            const int ch = std::fgetc(f);
            std::fclose(f);
            return ch != '0';
        }
        return true;
    };
    const auto readSwitchFlagDefaultOff = [&](const char* name) -> bool {
        if (!SwitchBootConfigFilePresent(name)) {
            return false;
        }
        if (std::FILE* f = std::fopen((switchRootDir / "config" / name).c_str(), "rb")) {
            const int ch = std::fgetc(f);
            std::fclose(f);
            return ch == '1';
        }
        return false;
    };
    const auto readFastMathV8Override = [&]() -> FastMathV8Override {
        if (!SwitchBootConfigFilePresent(kLegacyShaderFastV8ConfigName)) {
            return FastMathV8Override::Auto;
        }
        if (std::FILE* f = std::fopen((switchRootDir / "config" / kLegacyShaderFastV8ConfigName).c_str(), "rb")) {
            const int ch = std::fgetc(f);
            std::fclose(f);
            if (ch == '0') return FastMathV8Override::ForceLegacyV7;
            if (ch == '1') return FastMathV8Override::ForceV8;
        }
        return FastMathV8Override::Auto;
    };
    const auto readSwitchTriStateFlag = [&](const char* name) -> int {
        if (!SwitchBootConfigFilePresent(name)) {
            return -1;
        }
        std::ifstream file(switchRootDir / "config" / name);
        if (!file.is_open()) {
            return -1;
        }
        std::string line;
        if (!std::getline(file, line)) {
            return 1;
        }
        for (const char ch : line) {
            if (ch == '0' || ch == 'f' || ch == 'F' || ch == 'n' || ch == 'N') {
                return 0;
            }
            if (ch == '1' || ch == 't' || ch == 'T' || ch == 'y' || ch == 'Y') {
                return 1;
            }
        }
        return 1;
    };

    const bool fastMath = readSwitchFlagDefaultOn("shader_fast");
    // config/shader_fast_v8 = "1" left by an older build's Rebuild action no
    // longer forces a boot rebuild: remove it silently. Only the one-shot
    // config/shader_rebuild_once marker requests a rebuild (ForceV8).
    const ShaderBootRebuildRequest rebuildRequest = ResolveShaderBootRebuildRequest(
        readFastMathV8Override(), SwitchBootConfigFilePresent(kShaderRebuildOnceConfigName));
    if (rebuildRequest.RemoveLegacyForceV8File) {
        std::error_code legacyEc;
        std::filesystem::remove(switchRootDir / "config" / kLegacyShaderFastV8ConfigName, legacyEc);
        InvalidateSwitchBootConfigDirIndex();
        std::fprintf(stderr, "SM3DL_SHADER_PRECOMPILE removed legacy config/%s=1\n",
                     kLegacyShaderFastV8ConfigName);
    }
    const FastMathV8Override v8Override = rebuildRequest.Override;
    const auto consumeRebuildOnceMarker = [&](uint32_t packRecipeVersion) {
        if (!ShouldConsumeShaderRebuildOnceMarker(rebuildRequest, fastMath, packRecipeVersion)) return;
        std::error_code markerEc;
        std::filesystem::remove(switchRootDir / "config" / kShaderRebuildOnceConfigName, markerEc);
        InvalidateSwitchBootConfigDirIndex();
    };
    if (rebuildRequest.RebuildOnce && (!fastMath || v8Override != FastMathV8Override::ForceV8)) {
        // The marker cannot take effect this boot: consume it now.
        consumeRebuildOnceMarker(0U);
    }
    const auto& titleHooks = StarboardCtr::GetTitleHooks();
    SwitchOnConsolePrecompilePolicy precompilePolicy{};
    precompilePolicy.EnableFastVertexMul = titleHooks.EnableFastVertexMul;
    precompilePolicy.EnablePositionOnlyVertexSlicing = titleHooks.EnablePositionOnlyVertexSlicing;
    precompilePolicy.FastVertexMulConfigOverride = readSwitchTriStateFlag("vs_fast_mul");
    precompilePolicy.PositionOnlySliceConfigOverride = readSwitchTriStateFlag("vs_pos_slice");
    const std::filesystem::path cacheDir = switchRootDir / "shadercache";
    const char* packFileName = fastMath ? "deko3d-fast.pack" : "deko3d.pack";
    const char* stampFileName = fastMath ? "precompile-fast.stamp" : "precompile-exact.stamp";
    const char* partFileName = fastMath ? "deko3d-fast.pack.part" : "deko3d.pack.part";
    const char* partStampFileName = fastMath ? "precompile-fast.part.stamp" : "precompile-exact.part.stamp";
    const char* v8BgPartFileName = "deko3d-fast.v8.part";
    const char* v8BgStampFileName = "precompile-fast.v8.part.stamp";
    const std::filesystem::path packPath = cacheDir / packFileName;
    const std::filesystem::path stampPath = cacheDir / stampFileName;
    const std::filesystem::path partPath = cacheDir / partFileName;
    const std::filesystem::path partStampPath = cacheDir / partStampFileName;
    const std::filesystem::path v8BgPartPath = cacheDir / v8BgPartFileName;
    const std::filesystem::path v8BgStampPath = cacheDir / v8BgStampFileName;
    const std::filesystem::path extraStatesPath = cacheDir / "extra_fragment_states.txt";
    const std::filesystem::path compiledDir = cacheDir / "compiled";

    // Single readdir sweep of shadercache/ to check pack, stamp, and leftover
    // partial files without per-file stat() or unconditional FAT32 unlink()s.
    bool sawPack = false;
    bool sawStamp = false;
    bool sawPart = false;
    bool sawPartStamp = false;
    bool sawV8BgPart = false;
    bool sawV8BgStamp = false;
    bool sawExtraStates = false;
    bool sawExtraVertexBoolMasks = false;
    if (DIR* dir = ::opendir(cacheDir.c_str())) {
        while (const dirent* ent = ::readdir(dir)) {
            const char* name = ent->d_name;
            if (name == nullptr) continue;
            if (std::strcmp(name, packFileName) == 0) sawPack = true;
            else if (std::strcmp(name, stampFileName) == 0) sawStamp = true;
            else if (std::strcmp(name, partFileName) == 0) sawPart = true;
            else if (std::strcmp(name, partStampFileName) == 0) sawPartStamp = true;
            else if (std::strcmp(name, v8BgPartFileName) == 0) sawV8BgPart = true;
            else if (std::strcmp(name, v8BgStampFileName) == 0) sawV8BgStamp = true;
            else if (std::strcmp(name, "extra_fragment_states.txt") == 0) sawExtraStates = true;
            else if (std::strcmp(name, "extra_vertex_bool_masks.txt") == 0) sawExtraVertexBoolMasks = true;
        }
        ::closedir(dir);
    }

    bool hasValidExistingPack = false;
    if (sawPack) {
        struct stat packSt{};
        if (::stat(packPath.c_str(), &packSt) == 0 && S_ISREG(packSt.st_mode) && packSt.st_size >= 16) {
            if (std::FILE* pf = std::fopen(packPath.c_str(), "rb")) {
                uint32_t magic = 0U;
                if (std::fread(&magic, 1U, sizeof(magic), pf) == sizeof(magic) &&
                    magic == Fast::Deko3d::kShaderPackMagic) {
                    hasValidExistingPack = true;
                }
                std::fclose(pf);
            }
        }
    }
    std::string existingStamp;
    uint32_t existingStampRecipe = 0U;
    if (sawStamp) {
        if (std::ifstream sf(stampPath, std::ios::binary); sf) {
            existingStamp.assign((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
            (void)ParseShaderPrecompileStampRecipeVersion(existingStamp, existingStampRecipe);
        }
    }

    const auto applyExistingPackDialect = [&]() {
        const bool useV8 = ResolveFastMathV8Mode(
            fastMath, hasValidExistingPack, existingStampRecipe, v8Override);
        const bool useV9 = ResolveFastMathV9Mode(
            fastMath, hasValidExistingPack, existingStampRecipe, v8Override);
        const bool useV10 = ResolveFastMathV10Mode(
            fastMath, hasValidExistingPack, existingStampRecipe, v8Override);
        const bool useV11 = ResolveFastMathV11Mode(
            fastMath, hasValidExistingPack, existingStampRecipe, v8Override);
        TevExpressions::SetFragmentFastMathV8Enabled(useV8);
        TevExpressions::SetFragmentFastMathV9Enabled(useV9);
        TevExpressions::SetFragmentFastMathV10Enabled(useV10);
        TevExpressions::SetFragmentFastMathV11Enabled(useV11);
        Fast::Deko3d::SetActiveFragmentFastMathV8(useV8);
        Fast::Deko3d::SetActiveFragmentFastMathV9(useV9);
        Fast::Deko3d::SetActiveFragmentFastMathV10(useV10);
        Fast::Deko3d::SetActiveFragmentFastMathV11(useV11);
        return std::tuple<bool, bool, bool, bool>{useV8, useV9, useV10, useV11};
    };

    if (!Fast::Deko3d::ShaderCompilerOnConsole()) {
        (void)applyExistingPackDialect();
        if (hasValidExistingPack && existingStampRecipe > 0U) {
            SetActiveShaderPackRecipeVersion(existingStampRecipe);
        }
        return true;
    }
    if (!readSwitchFlagDefaultOn("shader_precompile")) {
        (void)applyExistingPackDialect();
        if (hasValidExistingPack && existingStampRecipe > 0U) {
            SetActiveShaderPackRecipeVersion(existingStampRecipe);
        }
        std::fprintf(stderr, "SM3DL_SHADER_PRECOMPILE skipped (config/shader_precompile=0)\n");
        return true;
    }
    struct stat romfsSt{};
    struct stat codeSt{};
    if (::stat(romfsPath.c_str(), &romfsSt) != 0 || ::stat(codeBinPath.c_str(), &codeSt) != 0) {
        (void)applyExistingPackDialect();
        if (hasValidExistingPack && existingStampRecipe > 0U) {
            SetActiveShaderPackRecipeVersion(existingStampRecipe);
        }
        return true;
    }
    const uint64_t romfsSize =
        (S_ISREG(romfsSt.st_mode) && romfsSt.st_size > 0) ? static_cast<uint64_t>(romfsSt.st_size) : 0U;
    const uint64_t codeSize =
        (S_ISREG(codeSt.st_mode) && codeSt.st_size > 0) ? static_cast<uint64_t>(codeSt.st_size) : 0U;
    const std::string uamIdentity = Fast::Deko3d::ShaderCompilerIdentity();
    const bool bgUpgradeOptIn = readSwitchFlagDefaultOff("shader_bg_upgrade");
    const bool forceFastV8Upgrade =
        ShouldForceBootShaderUpgrade(fastMath, v8Override, bgUpgradeOptIn);
    const uint32_t minCompatibleRecipe = EffectiveMinCompatibleShaderRecipeVersion(
        StarboardCtr::GetTitleIdentity().MinCompatibleShaderRecipeVersion, fastMath, forceFastV8Upgrade);

    const uint64_t extraStatesFingerprint =
        sawExtraStates ? ComputeExtraFragmentStatesFingerprint(extraStatesPath) : 0ULL;

    // Fast path: stamp matches (or is within the title's compatible recipe range)
    // and pack file exists with a valid DKP1 header.
    bool updatingExistingPack = false;
    if (hasValidExistingPack && !existingStamp.empty()) {
        if (ShaderPrecompileStampIsCompatible(existingStamp, uamIdentity, fastMath, romfsSize, codeSize,
                                              minCompatibleRecipe, kSwitchShaderPrecompileRecipeVersion,
                                              extraStatesFingerprint, /*requireExactExtraStates=*/false)) {
            const auto [useV8, useV9, useV10, useV11] = applyExistingPackDialect();
            SetActiveShaderPackRecipeVersion(existingStampRecipe);
            // Clean any leftover boot partial logs only when actually present
            // in shadercache/ (avoids 4 unconditional FAT32 unlink IPCs per boot).
            std::error_code rmEc;
            if (sawPart) std::filesystem::remove(partPath, rmEc);
            if (sawPartStamp) std::filesystem::remove(partStampPath, rmEc);
            if (existingStampRecipe >= kSwitchShaderPrecompileRecipeVersion) {
                if (sawV8BgPart) std::filesystem::remove(v8BgPartPath, rmEc);
                if (sawV8BgStamp) std::filesystem::remove(v8BgStampPath, rmEc);
                consumeRebuildOnceMarker(existingStampRecipe);
            } else if (ShouldStartBackgroundV8Upgrade(
                           true, true, bgUpgradeOptIn, fastMath,
                           hasValidExistingPack, existingStampRecipe, v8Override)) {
                BackgroundShaderUpgradeConfig bgConfig{};
                bgConfig.CacheDir = cacheDir;
                bgConfig.RomfsPath = romfsPath;
                bgConfig.CodeBinPath = codeBinPath;
                StaticPrecompileExtractOptions bgExtractOpts{};
                PopulateOnConsolePrecompileExtractOptions(
                    cacheDir, sawExtraStates, sawExtraVertexBoolMasks, precompilePolicy, bgExtractOpts);
                bgConfig.ExtraFragmentStatesPath = std::move(bgExtractOpts.ExtraFragmentStatesPath);
                bgConfig.ExtraVertexBoolMasksPath = std::move(bgExtractOpts.ExtraVertexBoolMasksPath);
                bgConfig.FastVertexMul = bgExtractOpts.FastVertexMul;
                bgConfig.SlicePositionOnly = bgExtractOpts.SlicePositionOnly;
                bgConfig.BiasTexcoordVForTopDownFlip = bgExtractOpts.BiasTexcoordVForTopDownFlip;
                bgConfig.UamIdentity = uamIdentity;
                bgConfig.RomfsSize = romfsSize;
                bgConfig.CodeSize = codeSize;
                bgConfig.ExtraStatesFingerprint = extraStatesFingerprint;
                bgConfig.ExistingRecipeVersion = existingStampRecipe;
                ArmPendingBackgroundShaderPackUpgrade(std::move(bgConfig));
                std::fprintf(stderr,
                             "SM3DL_SHADER_PRECOMPILE armed opt-in background v%u->v%u upgrade "
                             "(instant boot on legacy v%s)\n",
                             existingStampRecipe, kSwitchShaderPrecompileRecipeVersion,
                             useV10 ? "10" : (useV9 ? "9" : (useV8 ? "8" : "7")));
            }
            std::fprintf(stderr,
                         "SM3DL_SHADER_PRECOMPILE up to date (%s, shader_recipe=%u recipe=%u "
                         "fast_math_v8=%d fast_math_v9=%d fast_math_v10=%d fast_math_v11=%d)\n",
                         packPath.c_str(), existingStampRecipe, existingStampRecipe,
                         useV8 ? 1 : 0, useV9 ? 1 : 0, useV10 ? 1 : 0, useV11 ? 1 : 0);
            return true;
        }
        updatingExistingPack = ShaderPrecompileStampMatchesCompiler(existingStamp, uamIdentity, fastMath);
    }

    const PrecompileBootBudget bootBudget = ComputePrecompileBootBudget(hasValidExistingPack);
    const bool compileV8 = fastMath && (v8Override != FastMathV8Override::ForceLegacyV7);
    const bool compileV9 = compileV8;
    const bool compileV10 = compileV8;
    const bool compileV11 = compileV8;
    const uint32_t targetRecipe = (fastMath && !compileV8) ? 7U : kSwitchShaderPrecompileRecipeVersion;
    TevExpressions::SetFragmentFastMathV8Enabled(compileV8);
    TevExpressions::SetFragmentFastMathV9Enabled(compileV9);
    TevExpressions::SetFragmentFastMathV10Enabled(compileV10);
    TevExpressions::SetFragmentFastMathV11Enabled(compileV11);
    Fast::Deko3d::SetActiveFragmentFastMathV8(compileV8);
    Fast::Deko3d::SetActiveFragmentFastMathV9(compileV9);
    Fast::Deko3d::SetActiveFragmentFastMathV10(compileV10);
    Fast::Deko3d::SetActiveFragmentFastMathV11(compileV11);
    const std::string expectedStamp = BuildShaderPrecompileStamp(
        uamIdentity, fastMath, romfsSize, codeSize, targetRecipe, extraStatesFingerprint);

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
    (void)ReassertSwitchFastLoadBoostIfHeld();

    const auto totalStart = std::chrono::steady_clock::now();
    const bool isUpdatePass = updatingExistingPack || bootBudget.IsUpdate;
    const char* scanPhasePrefix = isUpdatePass ? "Updating shaders" : "First-time setup";
    SwitchLoadingScreen::Instance().SetStage(
        "preparing_shaders",
        isUpdatePass ? "Updating shaders: scanning files..." : "First-time setup: scanning files...");

    std::vector<StaticPrecompileShaderJob> jobs;
    StaticPrecompileExtractionStats extractStats;
    std::string extractError;
    std::atomic<bool> scanCancel{false};
    std::atomic<bool> scanDone{false};
    bool extractOk = false;
    {
        struct ScanCtx {
            const std::filesystem::path* RomfsPath = nullptr;
            const std::filesystem::path* CodeBinPath = nullptr;
            const std::filesystem::path* CacheDir = nullptr;
            bool SawExtraStates = false;
            bool SawExtraVertexBoolMasks = false;
            SwitchOnConsolePrecompilePolicy PrecompilePolicy{};
            const char* PhasePrefix = "Updating shaders";
            std::vector<StaticPrecompileShaderJob>* Jobs = nullptr;
            StaticPrecompileExtractionStats* Stats = nullptr;
            std::string* Error = nullptr;
            std::atomic<bool>* Cancel = nullptr;
            std::atomic<bool>* Done = nullptr;
            bool* Ok = nullptr;
        };
        ScanCtx scanCtx{
            &romfsPath, &codeBinPath, &cacheDir, sawExtraStates, sawExtraVertexBoolMasks, precompilePolicy,
            scanPhasePrefix, &jobs, &extractStats, &extractError, &scanCancel, &scanDone, &extractOk};
        auto scanEntry = [](void* arg) {
            auto* s = static_cast<ScanCtx*>(arg);
            StaticPrecompileExtractOptions extractOpts{};
            PopulateOnConsolePrecompileExtractOptions(
                *s->CacheDir, s->SawExtraStates, s->SawExtraVertexBoolMasks, s->PrecompilePolicy, extractOpts);
            extractOpts.CancelRequested = s->Cancel;
            extractOpts.ProgressCallback = [prefix = s->PhasePrefix](size_t done, size_t total,
                                                                     const char* stageLabel) {
                char detail[112];
                if (stageLabel != nullptr && std::strcmp(stageLabel, "files") == 0) {
                    const float ratio = total > 0U
                        ? std::clamp(static_cast<float>(done) / static_cast<float>(total), 0.0F, 1.0F)
                        : 0.0F;
                    // preparing_shaders stage opens at 0.07F; advance smoothly from file 1.
                    const float barFrac = 0.07F + 0.15F * ratio;
                    if (total > 0U) {
                        std::snprintf(detail, sizeof(detail), "%s: scanning files (%zu / %zu)...",
                                      prefix, done, total);
                    } else {
                        std::snprintf(detail, sizeof(detail), "%s: scanning files...", prefix);
                    }
                    SwitchLoadingScreen::Instance().SetProgress(barFrac, detail);
                } else if (stageLabel != nullptr && std::strcmp(stageLabel, "shaders") == 0) {
                    const float ratio = total > 0U
                        ? std::clamp(static_cast<float>(done) / static_cast<float>(total), 0.0F, 1.0F)
                        : 1.0F;
                    const float barFrac = 0.22F + 0.03F * ratio;
                    if (total > 0U) {
                        std::snprintf(detail, sizeof(detail), "%s: preparing shaders (%zu / %zu)...",
                                      prefix, done, total);
                    } else {
                        std::snprintf(detail, sizeof(detail), "%s: preparing shaders...", prefix);
                    }
                    SwitchLoadingScreen::Instance().SetProgress(barFrac, detail);
                } else {
                    std::snprintf(detail, sizeof(detail), "%s: scanning game code...", prefix);
                    SwitchLoadingScreen::Instance().SetProgress(0.07F, detail);
                }
            };
            *s->Ok = ExtractStaticSm3dlShadersWithOptions(
                *s->RomfsPath, *s->CodeBinPath, *s->Jobs, extractOpts, s->Stats, s->Error);
            s->Done->store(true, std::memory_order_release);
        };
        Thread scanThread{};
        const bool scanCreated =
            R_SUCCEEDED(threadCreate(&scanThread, scanEntry, &scanCtx, nullptr, 4U << 20, 0x2D, 0));
        bool scanStarted = false;
        if (scanCreated) {
            if (R_FAILED(svcSetThreadCoreMask(scanThread.handle, 0, 1U << 0))) {
                (void)svcSetThreadCoreMask(scanThread.handle, 0, 0x7U);
            }
            scanStarted = R_SUCCEEDED(threadStart(&scanThread));
        }
        if (scanStarted) {
            auto lastFastLoadRefresh = std::chrono::steady_clock::now();
            while (!scanDone.load(std::memory_order_acquire)) {
                if (!appletMainLoop()) {
                    scanCancel.store(true, std::memory_order_release);
                    break;
                }
                const auto now = std::chrono::steady_clock::now();
                if ((now - lastFastLoadRefresh) >= std::chrono::seconds(1)) {
                    lastFastLoadRefresh = now;
                    (void)ReassertSwitchFastLoadBoostIfHeld();
                }
                svcSleepThread(25'000'000ULL);
            }
            threadWaitForExit(&scanThread);
            threadClose(&scanThread);
        } else {
            if (scanCreated) {
                threadClose(&scanThread);
            }
            scanEntry(&scanCtx);
        }
    }
    if (scanCancel.load(std::memory_order_acquire)) {
        std::fprintf(stderr, "SM3DL_SHADER_PRECOMPILE scan interrupted by HOME close\n");
        return false;
    }
    if (!extractOk) {
        std::fprintf(stderr, "SM3DL_SHADER_PRECOMPILE scan skipped: %s\n", extractError.c_str());
        if (hasValidExistingPack) {
            (void)applyExistingPackDialect();
            if (existingStampRecipe > 0U) {
                SetActiveShaderPackRecipeVersion(existingStampRecipe);
            }
        }
        return true;
    }
    SwitchLoadingScreen::Instance().SetProgress(
        0.25F,
        isUpdatePass ? "Updating shaders: loading cached shaders..."
                     : "First-time setup: loading cached shaders...");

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
    std::error_code ec;
    if (std::filesystem::is_directory(compiledDir, ec)) {
        if (compilerId != nullptr && compilerId[0] != '\0') {
            (void)Fast::Deko3d::ResetCompiledCacheForCompiler(compiledDir, compilerId);
        }
        std::unordered_map<uint64_t, Fast::Deko3d::ShaderStage> wantedStageByKey;
        wantedStageByKey.reserve(jobs.size());
        for (const auto& job : jobs) {
            if (readyKeys.count(job.Key) == 0U) {
                wantedStageByKey.emplace(job.Key, job.Stage);
            }
        }
        if (!wantedStageByKey.empty()) {
            auto tryLoadCandidate = [&](std::string_view fileName) {
                uint64_t key = 0U;
                if (!Fast::Deko3d::ParseCompiledStageFileKey(fileName, key)) {
                    return;
                }
                const auto it = wantedStageByKey.find(key);
                if (it == wantedStageByKey.end() || readyKeys.count(key) != 0U) {
                    return;
                }
                std::vector<uint8_t> bytes;
                if (ReadFileBytes(compiledDir / std::string(fileName), bytes)) {
                    const auto scratch = Fast::Deko3d::DkshPerWarpScratchBytes(bytes);
                    if (scratch.has_value() && *scratch <= Fast::Deko3d::kPerWarpScratchBytes) {
                        readyKeys.insert(key);
                        compiled.push_back({it->second, key, std::move(bytes)});
                    }
                }
            };
#if !defined(_WIN32)
            if (DIR* dir = ::opendir(compiledDir.c_str())) {
                while (const dirent* ent = ::readdir(dir)) {
                    const char* rawName = ent->d_name;
                    if (rawName != nullptr && rawName[0] != '\0') {
                        tryLoadCandidate(rawName);
                    }
                }
                ::closedir(dir);
            }
#else
            for (std::filesystem::directory_iterator it(compiledDir, ec), end; !ec && it != end; it.increment(ec)) {
                tryLoadCandidate(it->path().filename().string());
            }
#endif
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
    std::unordered_set<uint64_t> prewarmKeys;
    (void)LoadPrewarmShaderKeySet(cacheDir / "pack_boot_prewarm.txt", prewarmKeys);
    OrderPendingPrecompileJobs(pending, /*prioritizeForUpdateCap=*/true, &prewarmKeys);
    size_t mustKeepPendingCount = 0U;
    for (const StaticPrecompileShaderJob* job : pending) {
        if (IsMustKeepUpdatePrecompileJob(job, &prewarmKeys)) {
            ++mustKeepPendingCount;
        }
    }

    // Run UAM compilation across 3 dedicated 4 MiB stack worker threads spanning
    // Cores 0, 1, and 2 (libnx main/std::thread stacks are too small for Mesa/UAM
    // GLSL recursion) while the main thread pumps appletMainLoop() every 25ms and
    // updates SwitchLoadingScreen cleanly. Note: the update compile budget starts
    // strictly AFTER extraction & reuse so scanning never starves shader compiles.
    struct CompileCtx {
        const std::vector<const StaticPrecompileShaderJob*>* Pending = nullptr;
        const std::unordered_set<uint64_t>* PrewarmKeys = nullptr;
        std::vector<CompiledShaderBlob>* Compiled = nullptr;
        const std::filesystem::path* PartPath = nullptr;
        size_t TotalJobs = 0U;
        size_t AlreadyDone = 0U;
        size_t MustKeepPending = 0U;
        bool UpdatingExistingPack = false;
        PrecompileBootBudget Budget{};
        std::chrono::steady_clock::time_point CompileStart{};
        std::atomic<bool> Cancel{false};
        std::atomic<bool> BudgetReached{false};
        std::atomic<size_t> NextIndex{0U};
        std::atomic<size_t> RemainingWorkers{0U};
        std::atomic<size_t> HotFragCompiled{0U};
        std::atomic<size_t> CompiledOk{0U};
        std::atomic<size_t> CompiledFailed{0U};
        std::mutex SharedMutex;
        std::mutex PartFileMutex;
        std::vector<CompiledShaderBlob> SharedBatch;
        size_t DoneVert = 0U;
        size_t DoneFrag = 0U;
        double VertCpuElapsedSec = 0.0;
        double FragCpuElapsedSec = 0.0;
    };

    CompileCtx ctx;
    ctx.Pending = &pending;
    ctx.PrewarmKeys = &prewarmKeys;
    ctx.Compiled = &compiled;
    ctx.PartPath = &partPath;
    ctx.TotalJobs = jobs.size();
    ctx.AlreadyDone = reusedCount;
    ctx.MustKeepPending = mustKeepPendingCount;
    ctx.UpdatingExistingPack = isUpdatePass;
    ctx.Budget = bootBudget;
    ctx.SharedBatch.reserve(64U);

    if (!pending.empty()) {
        const size_t total = std::max<size_t>(1U, ctx.TotalJobs);
        const size_t pendingTotal = pending.size();
        size_t pendingVert = 0U;
        size_t pendingFrag = 0U;
        for (const StaticPrecompileShaderJob* j : pending) {
            if (j->Stage == Fast::Deko3d::ShaderStage::Vertex) {
                ++pendingVert;
            } else {
                ++pendingFrag;
            }
        }

        ctx.CompileStart = std::chrono::steady_clock::now();

        auto workerEntry = [](void* arg) {
            auto* c = static_cast<CompileCtx*>(arg);
            const size_t pendingCount = c->Pending->size();
            for (;;) {
                if (c->Cancel.load(std::memory_order_acquire) ||
                    c->BudgetReached.load(std::memory_order_acquire)) {
                    break;
                }
                const size_t i = c->NextIndex.fetch_add(1U, std::memory_order_relaxed);
                if (i >= pendingCount) {
                    break;
                }
                const StaticPrecompileShaderJob* job = (*c->Pending)[i];
                const bool isMustKeep = IsMustKeepUpdatePrecompileJob(job, c->PrewarmKeys);
                const auto iterStart = std::chrono::steady_clock::now();
                const double compileElapsedBefore =
                    std::chrono::duration<double>(iterStart - c->CompileStart).count();
                if (ShouldStopPrecompileForBudget(
                        c->Budget, compileElapsedBefore, isMustKeep,
                        c->HotFragCompiled.load(std::memory_order_acquire))) {
                    c->BudgetReached.store(true, std::memory_order_release);
                    break;
                }
                std::vector<uint8_t> dksh;
                bool ok = false;
                if (Fast::Deko3d::CompileGlslStageToDksh(job->Stage, job->Glsl, dksh)) {
                    const auto scratch = Fast::Deko3d::DkshPerWarpScratchBytes(dksh);
                    ok = scratch.has_value() && *scratch <= Fast::Deko3d::kPerWarpScratchBytes;
                }
                const auto now = std::chrono::steady_clock::now();
                const double stageSec = std::chrono::duration<double>(now - iterStart).count();
                std::vector<CompiledShaderBlob> flushBatch;
                {
                    std::lock_guard<std::mutex> lock(c->SharedMutex);
                    if (ok) {
                        c->SharedBatch.push_back({job->Stage, job->Key, dksh});
                        c->Compiled->push_back({job->Stage, job->Key, std::move(dksh)});
                        if (c->SharedBatch.size() >= 64U) {
                            flushBatch.swap(c->SharedBatch);
                            c->SharedBatch.reserve(64U);
                        }
                    }
                    if (job->Stage == Fast::Deko3d::ShaderStage::Vertex) {
                        ++c->DoneVert;
                        c->VertCpuElapsedSec += stageSec;
                    } else {
                        ++c->DoneFrag;
                        c->FragCpuElapsedSec += stageSec;
                    }
                }
                if (ok) {
                    c->CompiledOk.fetch_add(1U, std::memory_order_relaxed);
                    if (job->Stage == Fast::Deko3d::ShaderStage::Fragment &&
                        job->PriorityWeight < 1000000U) {
                        c->HotFragCompiled.fetch_add(1U, std::memory_order_release);
                    }
                } else {
                    c->CompiledFailed.fetch_add(1U, std::memory_order_relaxed);
                }
                if (!flushBatch.empty()) {
                    std::lock_guard<std::mutex> fileLock(c->PartFileMutex);
                    (void)AppendPartialPrecompileLog(*c->PartPath, flushBatch);
                }
            }
            c->RemainingWorkers.fetch_sub(1U, std::memory_order_acq_rel);
        };

        const size_t targetWorkers = std::min<size_t>(kSwitchPrecompileWorkerCount, pendingTotal);
        std::array<Thread, kSwitchPrecompileWorkerCount> workers{};
        std::array<bool, kSwitchPrecompileWorkerCount> started{};
        size_t startedCount = 0U;
        for (size_t w = 0U; w < targetWorkers; ++w) {
            const int idealCore = static_cast<int>(w % 3U);
            if (R_SUCCEEDED(threadCreate(&workers[w], workerEntry, &ctx, nullptr,
                                         4U << 20, 0x2D, idealCore))) {
                if (R_FAILED(svcSetThreadCoreMask(workers[w].handle, idealCore, 1U << idealCore))) {
                    (void)svcSetThreadCoreMask(workers[w].handle, idealCore, 0x7U);
                }
                ctx.RemainingWorkers.fetch_add(1U, std::memory_order_acq_rel);
                if (R_SUCCEEDED(threadStart(&workers[w]))) {
                    started[w] = true;
                    ++startedCount;
                } else {
                    ctx.RemainingWorkers.fetch_sub(1U, std::memory_order_acq_rel);
                    threadClose(&workers[w]);
                }
            }
        }
        if (startedCount == 0U) {
            std::fprintf(stderr, "SM3DL_SHADER_PRECOMPILE failed to start 4 MiB compile threads\n");
            return true;
        }

        auto updateLoadingProgress = [&](bool forceFinal) {
            size_t doneVert = 0U;
            size_t doneFrag = 0U;
            double vertCpuSec = 0.0;
            double fragCpuSec = 0.0;
            {
                std::lock_guard<std::mutex> lock(ctx.SharedMutex);
                doneVert = ctx.DoneVert;
                doneFrag = ctx.DoneFrag;
                vertCpuSec = ctx.VertCpuElapsedSec;
                fragCpuSec = ctx.FragCpuElapsedSec;
            }
            const size_t compiledThisRun = doneVert + doneFrag;
            const double compileElapsedNow =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - ctx.CompileStart).count();
            const bool isLast = forceFinal || (compiledThisRun >= pendingTotal);
            char detail[112];
            float progressRatio = 0.0F;
            if (ctx.Budget.MaxWallSeconds > 0.0) {
                const size_t minTarget =
                    std::min(pendingTotal, ctx.MustKeepPending + ctx.Budget.MinHotFragments);
                size_t estimatedTarget = std::min(pendingTotal, std::max<size_t>(minTarget, 400U));
                if (compiledThisRun >= 8U && compileElapsedNow >= 0.5) {
                    const double rate = static_cast<double>(compiledThisRun) / compileElapsedNow;
                    const size_t projected = static_cast<size_t>(
                        std::ceil(rate * ctx.Budget.MaxWallSeconds));
                    estimatedTarget = std::min(
                        pendingTotal, std::max({compiledThisRun, minTarget, projected}));
                }
                const float countRatio = estimatedTarget > 0U
                    ? std::clamp(static_cast<float>(compiledThisRun) /
                                     static_cast<float>(estimatedTarget),
                                 0.0F, 1.0F)
                    : 1.0F;
                const float timeRatio = static_cast<float>(
                    std::clamp(compileElapsedNow / ctx.Budget.MaxWallSeconds, 0.0, 1.0));
                const float floorCap =
                    (compiledThisRun < minTarget)
                        ? std::min(0.92F, std::max(countRatio, timeRatio * 0.85F))
                        : std::max(countRatio, timeRatio);
                progressRatio = isLast ? 1.0F : std::clamp(floorCap, 0.0F, 0.99F);
                const size_t remainingTarget =
                    estimatedTarget > compiledThisRun ? (estimatedTarget - compiledThisRun) : 0U;
                if (!isLast && compiledThisRun >= 8U && remainingTarget > 0U && compileElapsedNow >= 0.5) {
                    double remSec = EstimateParallelPrecompileRemainingSeconds(
                        doneVert, pendingVert > doneVert ? (pendingVert - doneVert) : 0U, vertCpuSec,
                        doneFrag, pendingFrag > doneFrag ? (pendingFrag - doneFrag) : 0U, fragCpuSec,
                        compileElapsedNow, startedCount);
                    const double remCap =
                        std::max(0.0, ctx.Budget.MaxWallSeconds - compileElapsedNow);
                    if (compiledThisRun >= minTarget) {
                        remSec = std::min(remSec, remCap);
                    } else if (compileElapsedNow > 0.1) {
                        const double minRem =
                            static_cast<double>(minTarget - compiledThisRun) *
                            (compileElapsedNow / static_cast<double>(compiledThisRun));
                        remSec = std::min(remSec, std::max(remCap, minRem));
                    }
                    const std::string etaText = FormatPrecompileEta(remSec);
                    std::snprintf(detail, sizeof(detail), "Compiling shaders: %zu / %zu (%s)",
                                  compiledThisRun, estimatedTarget, etaText.c_str());
                } else {
                    std::snprintf(detail, sizeof(detail), "Compiling shaders: %zu / %zu",
                                  compiledThisRun, estimatedTarget);
                }
            } else {
                const size_t doneNow = ctx.AlreadyDone + compiledThisRun;
                progressRatio = std::clamp(
                    static_cast<float>(compiledThisRun) /
                        static_cast<float>(std::max<size_t>(1U, pendingTotal)),
                    0.0F, 1.0F);
                const size_t remaining =
                    pendingTotal > compiledThisRun ? (pendingTotal - compiledThisRun) : 0U;
                if (!isLast && compiledThisRun >= 8U && remaining > 0U && compileElapsedNow >= 0.5) {
                    const double remSec = EstimateParallelPrecompileRemainingSeconds(
                        doneVert, pendingVert > doneVert ? (pendingVert - doneVert) : 0U, vertCpuSec,
                        doneFrag, pendingFrag > doneFrag ? (pendingFrag - doneFrag) : 0U, fragCpuSec,
                        compileElapsedNow, startedCount);
                    const std::string etaText = FormatPrecompileEta(remSec);
                    std::snprintf(detail, sizeof(detail), "Compiling shaders: %zu / %zu (%s)",
                                  doneNow, total, etaText.c_str());
                } else {
                    std::snprintf(detail, sizeof(detail), "Compiling shaders: %zu / %zu",
                                  doneNow, total);
                }
            }
            const float barFrac = 0.25F + 0.67F * std::clamp(progressRatio, 0.0F, 1.0F);
            SwitchLoadingScreen::Instance().SetProgress(barFrac, detail);
        };

        auto lastUiUpdate = ctx.CompileStart - std::chrono::milliseconds(200);
        auto lastFastLoadRefresh = ctx.CompileStart;
        while (ctx.RemainingWorkers.load(std::memory_order_acquire) > 0U) {
            if (!appletMainLoop()) {
                ctx.Cancel.store(true, std::memory_order_release);
                break;
            }
            const auto now = std::chrono::steady_clock::now();
            if ((now - lastFastLoadRefresh) >= std::chrono::seconds(1)) {
                lastFastLoadRefresh = now;
                (void)ReassertSwitchFastLoadBoostIfHeld();
            }
            if ((now - lastUiUpdate) >= std::chrono::milliseconds(100)) {
                lastUiUpdate = now;
                updateLoadingProgress(false);
            }
            svcSleepThread(25'000'000ULL);
        }
        for (size_t w = 0U; w < targetWorkers; ++w) {
            if (started[w]) {
                threadWaitForExit(&workers[w]);
                threadClose(&workers[w]);
            }
        }
        if (!ctx.SharedBatch.empty()) {
            (void)AppendPartialPrecompileLog(partPath, ctx.SharedBatch);
            ctx.SharedBatch.clear();
        }
        if (!ctx.Cancel.load(std::memory_order_acquire)) {
            updateLoadingProgress(true);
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

    SwitchLoadingScreen::Instance().SetProgress(0.95F, "Saving shader cache...");
    size_t packEntries = 0U;
    std::string writeErr;
    if (!WriteDeko3dShaderPack(packPath, std::move(compiled), &packEntries, &writeErr)) {
        std::fprintf(stderr, "SM3DL_SHADER_PRECOMPILE write failed: %s\n", writeErr.c_str());
        if (hasValidExistingPack && existingStampRecipe > 0U) {
            (void)applyExistingPackDialect();
            SetActiveShaderPackRecipeVersion(existingStampRecipe);
        }
        return true;
    }

    (void)WriteTextFileAtomic(stampPath, expectedStamp);
    SetActiveShaderPackRecipeVersion(targetRecipe);
    std::error_code rmEc;
    std::filesystem::remove(partPath, rmEc);
    std::filesystem::remove(partStampPath, rmEc);
    if (targetRecipe >= kSwitchShaderPrecompileRecipeVersion) {
        std::filesystem::remove(v8BgPartPath, rmEc);
        std::filesystem::remove(v8BgStampPath, rmEc);
        consumeRebuildOnceMarker(targetRecipe);
    }

    const double totalSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - totalStart).count();
    const uint64_t packBytes = std::filesystem::file_size(packPath, ec);
    const size_t compiledNow = ctx.CompiledOk.load(std::memory_order_relaxed);
    const size_t remainingAfterCap =
        pending.size() > compiledNow ? (pending.size() - compiledNow) : 0U;
    std::fprintf(stderr,
                 "SM3DL_SHADER_PRECOMPILE complete: shader_recipe=%u entries=%zu compiled=%zu reused=%zu "
                 "failed=%zu pack_kib=%llu elapsed_s=%.2f update_budget_capped=%d remaining=%zu "
                 "fast_math_v8=%d\n",
                 targetRecipe, packEntries, compiledNow, reusedCount,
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
    mStartToastFired.store(false, std::memory_order_release);
    mProgressReady.store(false, std::memory_order_release);
    mPendingStartToast.store(false, std::memory_order_release);
    mPendingCompleteToast.store(false, std::memory_order_release);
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
    // Core 1 at Horizon's time-sliced Service priority (0x3B - strictly below
    // Audio 0x2B, Game/Render 0x2C, GX 0x2D, StepPrePrepare 0x2E, Plan 0x2F,
    // while avoiding 0x3C starvation while holding newlib's __malloc_lock),
    // with a 4 MiB stack for Mesa/UAM GLSL recursion.
    if (R_SUCCEEDED(threadCreate(thread, &BackgroundShaderPackUpgrader::SwitchWorkerEntry, this, nullptr,
                                 4U << 20, 0x3B, 1))) {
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

BackgroundShaderUpgradeProgress BackgroundShaderPackUpgrader::SnapshotProgress() const noexcept {
    BackgroundShaderUpgradeProgress p{};
    const bool completed = mCompleted.load(std::memory_order_acquire) &&
                           mSwappedToV8.load(std::memory_order_acquire);
    const bool running = mRunning.load(std::memory_order_acquire) &&
                         !mDone.load(std::memory_order_acquire);
    const bool startedToast = mStartToastFired.load(std::memory_order_acquire);
    const bool progressReady = mProgressReady.load(std::memory_order_acquire);
    const size_t total = mTotalJobs.load(std::memory_order_acquire);
    const size_t reused = mReusedFromExistingPack.load(std::memory_order_acquire);
    const size_t resumed = mResumedFromPart.load(std::memory_order_acquire);
    const size_t compiled = mCompiledThisRun.load(std::memory_order_acquire);
    const size_t failed = mFailedCompiles.load(std::memory_order_acquire);
    const size_t done = std::min(total, reused + resumed + compiled + failed);

    p.Completed = completed;
    p.Active = running && startedToast && !completed;
    p.TotalJobs = total;
    p.CompletedJobs = completed ? total : done;
    if (completed) {
        p.Percent = 100;
    } else if (progressReady && total > 0U) {
        const uint64_t pct = (static_cast<uint64_t>(done) * 100ULL) / static_cast<uint64_t>(total);
        p.Percent = static_cast<int>(std::min<uint64_t>(99ULL, pct));
    } else {
        p.Percent = -1;
    }
    return p;
}

bool BackgroundShaderPackUpgrader::ConsumePendingStartToast() noexcept {
    return mPendingStartToast.exchange(false, std::memory_order_acq_rel);
}

bool BackgroundShaderPackUpgrader::ConsumePendingCompleteToast() noexcept {
    return mPendingCompleteToast.exchange(false, std::memory_order_acq_rel);
}

uint32_t BackgroundShaderPackUpgrader::EffectiveInterCompilePauseMs() const noexcept {
    const bool hasTiming = mHasFrameTiming.load(std::memory_order_acquire);
    const double dtMs = static_cast<double>(mLastDtMicros.load(std::memory_order_acquire)) / 1000.0;
    return ComputeAdaptiveInterCompilePauseMs(mPacing, hasTiming, dtMs);
}

bool BackgroundShaderPackUpgrader::ReadFileBytesChunked(const std::filesystem::path& path,
                                                        std::vector<uint8_t>& out) {
    out.clear();
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return false;
    }
    const std::streamoff sz = in.tellg();
    if (sz <= 0) {
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    in.seekg(0);
    constexpr size_t kChunkBytes = 256U << 10;
    size_t offset = 0U;
    while (offset < out.size()) {
        if (mCancel.load(std::memory_order_acquire)) {
            out.clear();
            return false;
        }
        const size_t toRead = std::min(kChunkBytes, out.size() - offset);
        if (!in.read(reinterpret_cast<char*>(out.data() + offset), static_cast<std::streamsize>(toRead))) {
            out.clear();
            return false;
        }
        offset += toRead;
        if (offset < out.size()) {
            if (mPacing.PackReadChunkPauseMs > 0U) {
                if (!SleepInterruptible(mPacing.PackReadChunkPauseMs)) {
                    out.clear();
                    return false;
                }
            }
            if (!WaitUntilPacingAllowsWork()) {
                out.clear();
                return false;
            }
        }
    }
    return true;
}

bool BackgroundShaderPackUpgrader::VerifyDkp1PackFileChunked(const std::filesystem::path& packPath,
                                                             size_t* outCount) {
    if (outCount != nullptr) *outCount = 0U;
    std::vector<uint8_t> bytes;
    if (!ReadFileBytesChunked(packPath, bytes)) {
        return false;
    }
    Fast::Deko3d::ShaderPackIndex index;
    if (!index.Parse(std::move(bytes), nullptr) || index.Count() == 0U) {
        return false;
    }
    if (outCount != nullptr) *outCount = index.Count();
    return true;
}

size_t BackgroundShaderPackUpgrader::LoadPartialPrecompileLogYielded(
    const std::filesystem::path& partPath,
    std::vector<CompiledShaderBlob>& outEntries) {
    outEntries.clear();
    std::ifstream in(partPath, std::ios::binary);
    if (!in) return 0U;
    uint32_t header[2]{};
    if (!in.read(reinterpret_cast<char*>(header), sizeof(header))) return 0U;
    if (header[0] != kPartialLogMagic || header[1] != kPartialLogVersion) return 0U;

    constexpr size_t kYieldBytes = 256U << 10;
    size_t loaded = 0U;
    size_t bytesSinceYield = 0U;
    while (in.good()) {
        if (mCancel.load(std::memory_order_acquire)) {
            break;
        }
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
        bytesSinceYield += size + 16U;
        const auto scratch = Fast::Deko3d::DkshPerWarpScratchBytes(dksh);
        if (scratch.has_value() && *scratch <= Fast::Deko3d::kPerWarpScratchBytes) {
            outEntries.push_back({static_cast<Fast::Deko3d::ShaderStage>(stage), key, std::move(dksh)});
            ++loaded;
        }
        if (bytesSinceYield >= kYieldBytes) {
            bytesSinceYield = 0U;
            if (mPacing.PackReadChunkPauseMs > 0U && !SleepInterruptible(mPacing.PackReadChunkPauseMs)) {
                break;
            }
            if (!WaitUntilPacingAllowsWork()) {
                break;
            }
        }
    }
    return loaded;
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
    const uint64_t bgExtraFingerprint =
        mConfig.ExtraStatesFingerprint != 0ULL
            ? mConfig.ExtraStatesFingerprint
            : ComputeExtraFragmentStatesFingerprint(mConfig.ExtraFragmentStatesPath);
    const std::string expectedV8Stamp = BuildShaderPrecompileStamp(
        mConfig.UamIdentity, true, mConfig.RomfsSize, mConfig.CodeSize,
        kSwitchShaderPrecompileRecipeVersion, bgExtraFingerprint);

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
        if (existingPartStamp == expectedV8Stamp && VerifyDkp1PackFileChunked(v8PartPath, &prebuiltCount)) {
            std::string renameErr;
            if (AtomicRenameOverwrite(v8PartPath, packPath, &renameErr) &&
                AtomicRenameOverwrite(v8PartStampPath, stampPath, &renameErr)) {
                mTotalJobs.store(prebuiltCount, std::memory_order_release);
                mReusedFromExistingPack.store(prebuiltCount, std::memory_order_release);
                mProgressReady.store(true, std::memory_order_release);
                mSwappedToV8.store(true, std::memory_order_release);
                mCompleted.store(true, std::memory_order_release);
                mPendingCompleteToast.store(true, std::memory_order_release);
                if (mConfig.OnToast) {
                    mConfig.OnToast(kShaderUpgradeCompleteToast);
                }
                std::fprintf(stderr, "SM3DL_SHADER_BG_UPGRADE finalized staged v8 pack (%zu entries)\n",
                             prebuiltCount);
                return;
            }
        }
    }

    // Fire the one-shot compact toast right as the background upgrade begins.
    mStartToastFired.store(true, std::memory_order_release);
    mPendingStartToast.store(true, std::memory_order_release);
    if (mConfig.OnToast) {
        mConfig.OnToast(kShaderUpgradeUpdatingToast);
    }

    // Extract v11 shader set offline with explicit ForceFastV11 dialect so live
    // gameplay threads stay 100% isolated on legacy v7/v8/v9/v10 without touching globals.
    std::vector<StaticPrecompileShaderJob> jobs;
    StaticPrecompileExtractionStats extractStats{};
    std::string extractErr;
    StaticPrecompileExtractOptions extractOpts{};
    extractOpts.FastMathDialect = Sm3dlPicaFastMathDialect::ForceFastV11;
    extractOpts.ExtraFragmentStatesPath = mConfig.ExtraFragmentStatesPath;
    extractOpts.ExtraVertexBoolMasksPath = mConfig.ExtraVertexBoolMasksPath;
    extractOpts.FastVertexMul = mConfig.FastVertexMul;
    extractOpts.SlicePositionOnly = mConfig.SlicePositionOnly;
    extractOpts.BiasTexcoordVForTopDownFlip = mConfig.BiasTexcoordVForTopDownFlip;
    extractOpts.SingleThreaded = true;
    extractOpts.CancelRequested = &mCancel;
    size_t scanYieldTicks = 0U;
    extractOpts.YieldCallback = [this, &scanYieldTicks]() {
        ++scanYieldTicks;
        // Every 4th tick (~every 16 .szs archives) voluntarily yield Core 1
        // and SD bus so steady 60fps gameplay never hits __malloc_lock or I/O bursts.
        if (mPacing.ScanBatchPauseMs > 0U && (scanYieldTicks % 4U) == 0U) {
            if (!SleepInterruptible(mPacing.ScanBatchPauseMs)) {
                return;
            }
        }
        (void)WaitUntilPacingAllowsWork();
    };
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
        if (ReadFileBytesChunked(packPath, prevBytes) && prevIndex.Parse(std::move(prevBytes), nullptr)) {
            for (size_t ji = 0U; ji < jobs.size(); ++ji) {
                if (mCancel.load(std::memory_order_acquire)) {
                    break;
                }
                if (ji > 0U && (ji % 32U) == 0U) {
                    if (mPacing.ScanBatchPauseMs > 0U && !SleepInterruptible(mPacing.ScanBatchPauseMs)) {
                        break;
                    }
                    if (!WaitUntilPacingAllowsWork()) {
                        break;
                    }
                }
                const auto& job = jobs[ji];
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
    if (mCancel.load(std::memory_order_acquire)) {
        mCancelled.store(true, std::memory_order_release);
        return;
    }

    size_t resumedFromPart = 0U;
    {
        std::vector<CompiledShaderBlob> partial;
        LoadPartialPrecompileLogYielded(v8PartPath, partial);
        for (auto& entry : partial) {
            const auto it = jobStages.find(entry.Key);
            if (it != jobStages.end() && it->second == entry.Stage && readyKeys.insert(entry.Key).second) {
                compiled.push_back(std::move(entry));
                ++resumedFromPart;
            }
        }
    }
    mResumedFromPart.store(resumedFromPart, std::memory_order_release);
    if (mCancel.load(std::memory_order_acquire)) {
        mCancelled.store(true, std::memory_order_release);
        return;
    }
    std::vector<const StaticPrecompileShaderJob*> pending;
    pending.reserve(jobs.size());
    for (const auto& job : jobs) {
        if (readyKeys.count(job.Key) == 0U) {
            pending.push_back(&job);
        }
    }
    std::unordered_set<uint64_t> prewarmKeys;
    (void)LoadPrewarmShaderKeySet(mConfig.CacheDir / "pack_boot_prewarm.txt", prewarmKeys);
    PrioritizeAndCapBackgroundUpgradeJobs(pending, prewarmKeys, mConfig.MaxBackgroundCompileJobs,
                                          resumedFromPart);
    mTotalJobs.store(reusedFromPack + resumedFromPart + pending.size(), std::memory_order_release);
    mProgressReady.store(true, std::memory_order_release);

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
        const uint32_t pauseMs = EffectiveInterCompilePauseMs();
        if (i + 1U < pending.size() && pauseMs > 0U) {
            if (!SleepInterruptible(pauseMs)) {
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
    const auto yieldChunkWrite = [this]() -> bool {
        if (mCancel.load(std::memory_order_acquire)) {
            return false;
        }
        if (mPacing.PackReadChunkPauseMs > 0U && !SleepInterruptible(mPacing.PackReadChunkPauseMs)) {
            return false;
        }
        return WaitUntilPacingAllowsWork();
    };
    if (!WriteDeko3dShaderPackInternal(v8StagedPackPath, std::move(compiled), &writtenCount,
                                       &writeErr, yieldChunkWrite)) {
        if (mCancel.load(std::memory_order_acquire)) {
            mCancelled.store(true, std::memory_order_release);
        } else {
            std::fprintf(stderr, "SM3DL_SHADER_BG_UPGRADE pack write failed: %s\n", writeErr.c_str());
            mFailed.store(true, std::memory_order_release);
        }
        return;
    }
    size_t verifiedCount = 0U;
    if (writtenCount == 0U || !VerifyDkp1PackFileChunked(v8StagedPackPath, &verifiedCount) ||
        verifiedCount != writtenCount) {
        std::error_code rmEc;
        std::filesystem::remove(v8StagedPackPath, rmEc);
        if (mCancel.load(std::memory_order_acquire)) {
            mCancelled.store(true, std::memory_order_release);
        } else {
            std::fprintf(stderr, "SM3DL_SHADER_BG_UPGRADE pack verification failed\n");
            mFailed.store(true, std::memory_order_release);
        }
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
    mPendingCompleteToast.store(true, std::memory_order_release);
    if (mConfig.OnToast) {
        mConfig.OnToast(kShaderUpgradeCompleteToast);
    }
    std::fprintf(stderr,
                 "SM3DL_SHADER_BG_UPGRADE complete: v%u->v%u entries=%zu compiled=%zu resumed=%zu reused=%zu "
                 "failed=%zu yields=%llu\n",
                 mConfig.ExistingRecipeVersion, kSwitchShaderPrecompileRecipeVersion, verifiedCount,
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

bool ConsumePendingBackgroundShaderUpgradeCompleteToast() noexcept {
    return SessionBackgroundUpgrade().Upgrader.ConsumePendingCompleteToast();
}

BackgroundShaderUpgradeProgress QueryBackgroundShaderUpgradeProgress() noexcept {
    return SessionBackgroundUpgrade().Upgrader.SnapshotProgress();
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
