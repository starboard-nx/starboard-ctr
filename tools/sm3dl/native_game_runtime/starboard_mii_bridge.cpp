#include "sm3dl_hang_watchdog.h"
#include "starboard_mii_bridge.h"
#include "starboard_mii_model_renderer.h"
#include "starboard_title_hooks.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#if defined(__SWITCH__)
#include <switch.h>
static_assert(sizeof(MiiCharInfo) == StarboardCtr::kSwitchCharInfoSize,
              "libnx MiiCharInfo size must match SwitchCharInfoRaw");
#endif

namespace StarboardCtr {
namespace {

// Standard Switch CommonColor (0..99) / FacelineColor (0..9) / GlassType (0..19)
// -> 3DS Ver3 palette index lookup tables (matching Horizon OS amiibo/Ver3 export).
constexpr std::array<uint8_t, 10> kToVer3FacelineColour{
    0U, 1U, 2U, 3U, 4U, 5U, 0U, 1U, 5U, 5U};

constexpr std::array<uint8_t, 20> kToVer3GlassType{
    0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 1U,
    2U, 1U, 3U, 7U, 7U, 6U, 7U, 8U, 7U, 7U};

constexpr std::array<uint8_t, 100> kToVer3HairColour{
    0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U, 0U, 4U,
    3U, 5U, 4U, 4U, 6U, 2U, 0U, 6U, 4U, 3U,
    2U, 2U, 7U, 3U, 2U, 2U, 2U, 2U, 2U, 2U,
    2U, 2U, 2U, 2U, 2U, 2U, 2U, 2U, 2U, 2U,
    2U, 4U, 4U, 4U, 4U, 4U, 4U, 4U, 0U, 0U,
    4U, 4U, 4U, 4U, 4U, 4U, 0U, 0U, 0U, 4U,
    4U, 4U, 4U, 4U, 4U, 5U, 5U, 5U, 4U, 4U,
    4U, 4U, 4U, 4U, 4U, 5U, 7U, 5U, 7U, 7U,
    7U, 7U, 7U, 6U, 7U, 7U, 7U, 7U, 7U, 3U,
    7U, 7U, 7U, 7U, 7U, 0U, 4U, 4U, 4U, 4U};

constexpr std::array<uint8_t, 100> kToVer3EyeColour{
    0U, 2U, 2U, 2U, 1U, 3U, 2U, 3U, 0U, 1U,
    2U, 3U, 4U, 5U, 2U, 2U, 4U, 2U, 1U, 2U,
    2U, 2U, 2U, 2U, 2U, 2U, 2U, 2U, 2U, 2U,
    2U, 2U, 2U, 2U, 2U, 2U, 2U, 2U, 0U, 0U,
    4U, 4U, 4U, 4U, 4U, 4U, 4U, 1U, 0U, 4U,
    4U, 4U, 4U, 4U, 4U, 4U, 0U, 5U, 5U, 5U,
    5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U,
    5U, 5U, 5U, 5U, 5U, 3U, 3U, 3U, 3U, 3U,
    3U, 3U, 3U, 2U, 2U, 3U, 3U, 3U, 3U, 2U,
    2U, 2U, 2U, 2U, 1U, 1U, 1U, 1U, 1U, 1U};

constexpr std::array<uint8_t, 100> kToVer3MouthColour{
    4U, 4U, 4U, 4U, 4U, 4U, 4U, 3U, 4U, 4U,
    4U, 4U, 4U, 4U, 4U, 1U, 4U, 4U, 4U, 0U,
    1U, 2U, 3U, 4U, 4U, 2U, 3U, 3U, 4U, 4U,
    4U, 4U, 1U, 4U, 4U, 2U, 3U, 3U, 4U, 4U,
    4U, 4U, 4U, 4U, 4U, 3U, 3U, 3U, 4U, 4U,
    4U, 3U, 3U, 3U, 3U, 3U, 4U, 4U, 4U, 4U,
    4U, 3U, 3U, 3U, 3U, 4U, 4U, 4U, 4U, 3U,
    3U, 3U, 3U, 3U, 3U, 4U, 4U, 3U, 3U, 3U,
    3U, 3U, 3U, 4U, 3U, 3U, 3U, 3U, 3U, 4U,
    0U, 3U, 3U, 3U, 3U, 4U, 3U, 3U, 3U, 3U};

constexpr std::array<uint8_t, 100> kToVer3GlassColour{
    0U, 1U, 1U, 1U, 5U, 1U, 1U, 4U, 0U, 5U,
    1U, 1U, 3U, 5U, 1U, 2U, 3U, 4U, 5U, 4U,
    2U, 2U, 4U, 4U, 2U, 2U, 2U, 2U, 2U, 2U,
    2U, 2U, 2U, 2U, 2U, 2U, 2U, 2U, 3U, 3U,
    3U, 3U, 3U, 3U, 3U, 3U, 3U, 3U, 3U, 3U,
    3U, 3U, 3U, 3U, 3U, 3U, 0U, 0U, 0U, 5U,
    5U, 5U, 5U, 5U, 5U, 0U, 5U, 5U, 5U, 5U,
    5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U, 5U,
    5U, 5U, 5U, 1U, 4U, 4U, 4U, 4U, 4U, 4U,
    4U, 4U, 4U, 4U, 5U, 5U, 5U, 5U, 5U, 5U};

constexpr size_t kCflDbSlotBase = 0x0008U;
constexpr size_t kCflDbHiddenMagicOffset = 0x23F8U;
constexpr size_t kCflDbHiddenNodesOffset = 0x2400U;
constexpr size_t kCflDbHiddenNodeCount = 3000U;
constexpr size_t kCflDbHiddenNodeSize = 0x0EU;
constexpr size_t kCflDbOfficialCrcOffset = 0xC81EU;
constexpr size_t kCflDbRecentMagicOffset = 0xC820U;
constexpr size_t kCflDbRecentCrcOffset = 0xE4BEU;

void PutLe16(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFU);
    dst[1] = static_cast<uint8_t>(v >> 8U);
}

void PutLe32(uint8_t* dst, uint32_t v) noexcept {
    PutLe16(dst, static_cast<uint16_t>(v & 0xFFFFU));
    PutLe16(dst + 2U, static_cast<uint16_t>(v >> 16U));
}

void PutBe16(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v >> 8U);
    dst[1] = static_cast<uint8_t>(v & 0xFFU);
}

uint16_t GetBe16(const uint8_t* src) noexcept {
    return static_cast<uint16_t>((static_cast<uint16_t>(src[0]) << 8U) |
                                 static_cast<uint16_t>(src[1]));
}

uint16_t GetLe16(const uint8_t* src) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(src[0]) |
                                 (static_cast<uint16_t>(src[1]) << 8U));
}

uint64_t Fnv1a64(const uint8_t* data, size_t size) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < size; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string HexId64(uint64_t v) {
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

void AppendUtf8(std::string& out, uint16_t cp) {
    if (cp == 0U) return;
    if (cp < 0x80U) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800U) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
}

std::string TrimString(std::string s) {
    while (!s.empty() &&
           (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.pop_back();
    }
    size_t start = 0U;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t')) {
        ++start;
    }
    if (start > 0U) s.erase(0U, start);
    return s;
}

std::string SanitiseDisplayName(std::string name, std::string_view fallback) {
    name = TrimString(std::move(name));
    if (!name.empty()) return name;
    if (!fallback.empty()) return std::string(fallback);
    return "Mii";
}

uint8_t SlotPosByte(uint8_t slotIndex) noexcept {
    const uint8_t page = static_cast<uint8_t>((slotIndex / 10U) & 0x0FU);
    const uint8_t slot = static_cast<uint8_t>((slotIndex % 10U) & 0x0FU);
    return static_cast<uint8_t>(page | (slot << 4U));
}

void RecomputeCfsdChecksum(std::array<uint8_t, kCtrMiiStoreSize>& cfsd) noexcept {
    cfsd[0x5CU] = 0U;
    cfsd[0x5DU] = 0U;
    const uint16_t crc = ComputeCtrMiiCrc16(cfsd.data(), 0x5EU);
    PutBe16(cfsd.data() + 0x5EU, crc);
}

bool HasValidCflDbHeader(std::span<const uint8_t> db) noexcept {
    return db.size() == kCflDatabaseFileSize &&
           std::memcmp(db.data(), "CFOG", 4U) == 0 &&
           std::memcmp(db.data() + kCflDbHiddenMagicOffset, "CFHE", 4U) == 0 &&
           std::memcmp(db.data() + kCflDbRecentMagicOffset, "CFRA", 4U) == 0;
}

void InitialiseEmptyCflDatabase(std::vector<uint8_t>& db) noexcept {
    db.assign(kCflDatabaseFileSize, 0U);
    // Official Mii Maker header ("CFOG", version=0, flag=1).
    std::memcpy(db.data() + 0x0000U, "CFOG", 4U);
    db[0x0004U] = 0x00U;
    db[0x0005U] = 0x01U;
    // Hidden Mii linked list header ("CFHE", head=-1, tail=-1, 3000 empty nodes).
    std::memcpy(db.data() + kCflDbHiddenMagicOffset, "CFHE", 4U);
    db[kCflDbHiddenMagicOffset + 4U] = 0xFFU;
    db[kCflDbHiddenMagicOffset + 5U] = 0xFFU;
    db[kCflDbHiddenMagicOffset + 6U] = 0xFFU;
    db[kCflDbHiddenMagicOffset + 7U] = 0xFFU;
    for (size_t i = 0U; i < kCflDbHiddenNodeCount; ++i) {
        const size_t nodeOff = kCflDbHiddenNodesOffset + i * kCflDbHiddenNodeSize;
        db[nodeOff + 0x0AU] = 0xFFU;
        db[nodeOff + 0x0BU] = 0x7FU;
        db[nodeOff + 0x0CU] = 0xFFU;
        db[nodeOff + 0x0DU] = 0x7FU;
    }
    // Recently used Mii database ("CFRA", num=0) + CRC-16.
    std::memcpy(db.data() + kCflDbRecentMagicOffset, "CFRA", 4U);
    const uint16_t recentCrc = ComputeCtrMiiCrc16(
        db.data() + kCflDbRecentMagicOffset,
        kCflDbRecentCrcOffset - kCflDbRecentMagicOffset);
    PutBe16(db.data() + kCflDbRecentCrcOffset, recentCrc);
}

std::string ReadPersistedMiiSelection() {
#if defined(__SWITCH__)
    std::ifstream in(GetTitleHooks().Identity.SwitchConfigPath("mii"), std::ios::binary);
    if (!in) return {};
    std::string line;
    std::getline(in, line);
    return TrimString(std::move(line));
#else
    const char* env = std::getenv("SM3DL_MII");
    return env != nullptr ? TrimString(std::string(env)) : std::string{};
#endif
}

std::filesystem::path SharedMiiImportDirectory() {
#if defined(__SWITCH__)
    return std::filesystem::path("sdmc:/switch/starboard/miis");
#else
    if (const char* env = std::getenv("STARBOARD_MII_DIR"); env != nullptr && env[0] != '\0') {
        return std::filesystem::path(env);
    }
    return {};
#endif
}

struct MiiRuntimeState {
    std::mutex Mutex;
    std::vector<StarboardMiiEntry> Entries;
    size_t ActiveIndex = 0U;
    uint64_t EntriesRevision = 1U;
    bool InProcessSyncValid = false;
    std::filesystem::path InProcessSyncedPath;
    uint64_t InProcessSyncedRevision = 0U;
    std::filesystem::path KnownCflDbPath;
    bool Refreshed = false;
    bool TestingOverride = false;

    // In-game 64x64 portrait replacement state (Save Slots 0..2 + recent selector pick).
    struct SlotPortraitMii {
        bool Valid = false;
        std::array<uint8_t, kCtrMiiStoreSize> Cfsd{};
        uint64_t Hash = 0ULL;
    };
    std::array<SlotPortraitMii, 3> SaveSlots{};
    bool HasPendingSelectorPick = false;
    std::array<uint8_t, kCtrMiiStoreSize> PendingSelectorCfsd{};
    std::map<uint32_t, uint64_t> LastTargetWriteSerial;
    std::map<uint32_t, SlotPortraitMii> DirectTargetOverride;
    std::map<uint64_t, std::vector<uint8_t>> RenderedPortraitCache;
    std::mutex PrewarmLifecycleMutex;
    std::thread PrewarmThread;
    std::atomic<uint64_t> PrewarmGeneration{0ULL};
};

MiiRuntimeState& State() noexcept {
    static MiiRuntimeState* s = new MiiRuntimeState();
    return *s;
}

void AppendUniqueEntries(std::vector<StarboardMiiEntry>& dst,
                         std::set<std::string>& seenIds,
                         std::vector<StarboardMiiEntry> incoming) {
    for (auto& entry : incoming) {
        if (entry.StableId.empty()) continue;
        if (seenIds.insert(entry.StableId).second) {
            dst.push_back(std::move(entry));
        }
    }
}

bool HasNonZeroCreateId(const SwitchCharInfoRaw& raw) noexcept {
    for (const uint8_t byte : raw.CreateId) {
        if (byte != 0U) return true;
    }
    return false;
}

std::string SwitchCharInfoStableId(const SwitchCharInfoRaw& raw) {
    if (HasNonZeroCreateId(raw)) {
        return HexId64(Fnv1a64(raw.CreateId.data(), raw.CreateId.size()));
    }
    std::array<uint8_t, kSwitchCharInfoSize> rawBytes{};
    std::memcpy(rawBytes.data(), &raw, sizeof(rawBytes));
    return HexId64(Fnv1a64(rawBytes.data(), rawBytes.size()));
}

#if defined(__SWITCH__)
std::vector<StarboardMiiEntry> ReadSwitchDatabaseMiis(MiiSourceFlag flag,
                                                      std::string_view sourceTag) {
    std::vector<StarboardMiiEntry> out;
    if (R_FAILED(miiInitialize(MiiServiceType_User))) {
        return out;
    }
    MiiDatabase db{};
    if (R_SUCCEEDED(miiOpenDatabase(&db, MiiSpecialKeyCode_Normal))) {
        s32 count = 0;
        if (R_SUCCEEDED(miiDatabaseGetCount(&db, &count, flag)) && count > 0) {
            const s32 capped = std::min<s32>(count, static_cast<s32>(kCflDatabaseOwnedSlots));
            std::vector<MiiCharInfo> infos(static_cast<size_t>(capped));
            s32 totalOut = 0;
            if (R_SUCCEEDED(miiDatabaseGet1(&db, flag, infos.data(), capped, &totalOut)) &&
                totalOut > 0) {
                const size_t n = std::min<size_t>(static_cast<size_t>(totalOut), infos.size());
                out.reserve(n);
                for (size_t i = 0; i < n; ++i) {
                    SwitchCharInfoRaw raw{};
                    std::memcpy(&raw, &infos[i], sizeof(raw));
                    StarboardMiiEntry entry;
                    entry.SourceTag = std::string(sourceTag);
                    entry.SwitchInfo = raw;
                    entry.Cfsd = ConvertSwitchCharInfoToCtrMii(raw, static_cast<uint8_t>(i));
                    entry.DisplayName = SanitiseDisplayName(
                        ExtractCtrMiiNameUtf8(entry.Cfsd), "Switch Mii");
                    if (sourceTag == "default" &&
                        (entry.DisplayName == "no name" || entry.DisplayName == "No Name")) {
                        entry.DisplayName = "Default " + std::to_string(i + 1U);
                    }
                    entry.StableId = SwitchCharInfoStableId(raw);
                    out.push_back(std::move(entry));
                }
            }
        }
        miiDatabaseClose(&db);
    }
    miiExit();
    return out;
}
#endif

} // namespace

uint16_t ComputeCtrMiiCrc16(const uint8_t* data, size_t size) noexcept {
    uint16_t crc = 0U;
    if (data == nullptr) return 0U;
    for (size_t i = 0U; i < size; ++i) {
        crc ^= static_cast<uint16_t>(static_cast<uint16_t>(data[i]) << 8U);
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 0x8000U) != 0U
                      ? static_cast<uint16_t>((crc << 1U) ^ 0x1021U)
                      : static_cast<uint16_t>(crc << 1U);
        }
    }
    return crc;
}

bool ValidateCtrMiiStoreData(std::span<const uint8_t> bytes) noexcept {
    if (bytes.size() != kCtrMiiStoreSize) return false;
    if (bytes[0] != 3U) return false;
    const uint16_t expected = ComputeCtrMiiCrc16(bytes.data(), 0x5EU);
    return GetBe16(bytes.data() + 0x5EU) == expected;
}

std::array<uint8_t, kCtrMiiStoreSize> ConvertSwitchCharInfoToCtrMii(
    const SwitchCharInfoRaw& info,
    uint8_t slotIndex) noexcept {
    std::array<uint8_t, kCtrMiiStoreSize> out{};

    out[0x00U] = 3U; // 3DS Ver3 format version
    out[0x01U] = static_cast<uint8_t>(
        0x01U | ((info.FontRegion & 0x03U) << 4U)); // allow copying + charset
    out[0x02U] = SlotPosByte(slotIndex);
    out[0x03U] = 0x30U; // origin_console = 3 (3DS; 3DS CFL rejects Switch's 4)

    // Deterministic Starboard console ID + MAC so 3DS CFL treats local Miis as
    // belonging to this console and keeps save-file Mii links stable across boots.
    static constexpr std::array<uint8_t, 8> kSystemId{
        0x53U, 0x54U, 0x42U, 0x44U, 0x00U, 0xC8U, 0x85U, 0x0AU};
    static constexpr std::array<uint8_t, 6> kMac{
        0x40U, 0xF4U, 0x07U, 0x53U, 0x54U, 0x42U};
    std::memcpy(out.data() + 0x04U, kSystemId.data(), kSystemId.size());

    // Deterministic 32-bit Mii ID from Switch UUID (top nibble 0x9 = normal Mii).
    const uint64_t uuidHash = Fnv1a64(info.CreateId.data(), info.CreateId.size());
    out[0x0CU] = static_cast<uint8_t>((static_cast<uint8_t>(uuidHash >> 24U) & 0x0FU) | 0x90U);
    out[0x0DU] = static_cast<uint8_t>(uuidHash >> 16U);
    out[0x0EU] = static_cast<uint8_t>(uuidHash >> 8U);
    out[0x0FU] = static_cast<uint8_t>(uuidHash);
    if ((out[0x0DU] | out[0x0EU] | out[0x0FU]) == 0U) {
        out[0x0FU] = 1U;
    }
    std::memcpy(out.data() + 0x10U, kMac.data(), kMac.size());

    // mii_details: gender(1), bday_month(4)=1, bday_day(5)=1, shirt_colour(4), fav(1)
    const uint16_t gender = static_cast<uint16_t>(info.Gender & 0x01U);
    const uint16_t shirt = static_cast<uint16_t>(info.FavouriteColour % 12U);
    const uint16_t details = static_cast<uint16_t>(
        gender | (1U << 1U) | (1U << 5U) | (shirt << 10U));
    PutLe16(out.data() + 0x18U, details);

    // Mii display name (up to 10 UTF-16LE code units; zero-filled after null).
    bool ended = false;
    for (size_t i = 0U; i < 10U; ++i) {
        uint16_t ch = info.Name[i];
        if (ch == 0U) ended = true;
        PutLe16(out.data() + 0x1AU + i * 2U, ended ? 0U : ch);
    }

    out[0x2EU] = std::min<uint8_t>(info.Height, 127U);
    out[0x2FU] = std::min<uint8_t>(info.Build, 127U);

    // Face shape & skin tone.
    const uint8_t faceColour = info.FaceColour < kToVer3FacelineColour.size()
                                   ? kToVer3FacelineColour[info.FaceColour]
                                   : 0U;
    out[0x30U] = static_cast<uint8_t>(
        ((info.FaceShape & 0x0FU) << 1U) | ((faceColour & 0x07U) << 5U));
    out[0x31U] = static_cast<uint8_t>(
        (info.Wrinkles & 0x0FU) | ((info.Makeup & 0x0FU) << 4U));

    // Hair style, colour, flip.
    const uint8_t hairColour = info.HairColour < kToVer3HairColour.size()
                                   ? kToVer3HairColour[info.HairColour]
                                   : 0U;
    out[0x32U] = info.HairStyle;
    out[0x33U] = static_cast<uint8_t>((hairColour & 0x07U) | ((info.HairFlip & 0x01U) << 3U));

    // Eyes (32-bit bitfield at 0x34).
    const uint32_t eyeColour = info.EyeColour < kToVer3EyeColour.size()
                                   ? kToVer3EyeColour[info.EyeColour]
                                   : 0U;
    const uint32_t eyeWord =
        (static_cast<uint32_t>(info.EyeStyle & 0x3FU)) |
        ((eyeColour & 0x07U) << 6U) |
        ((static_cast<uint32_t>(info.EyeSize & 0x0FU)) << 9U) |
        ((static_cast<uint32_t>(info.EyeAspect & 0x07U)) << 13U) |
        ((static_cast<uint32_t>(info.EyeAngle & 0x1FU)) << 16U) |
        ((static_cast<uint32_t>(info.EyePosX & 0x0FU)) << 21U) |
        ((static_cast<uint32_t>(info.EyePosY & 0x1FU)) << 25U);
    PutLe32(out.data() + 0x34U, eyeWord);

    // Eyebrows (32-bit bitfield at 0x38). Switch CharInfo already stores [3..18].
    const uint32_t browColour = info.EyebrowColour < kToVer3HairColour.size()
                                    ? kToVer3HairColour[info.EyebrowColour]
                                    : 0U;
    const uint32_t browPosY = std::clamp<uint32_t>(static_cast<uint32_t>(info.EyebrowPosY), 3U, 18U);
    const uint32_t browWord =
        (static_cast<uint32_t>(info.EyebrowStyle & 0x1FU)) |
        ((browColour & 0x07U) << 5U) |
        ((static_cast<uint32_t>(info.EyebrowSize & 0x0FU)) << 8U) |
        ((static_cast<uint32_t>(info.EyebrowAspect & 0x07U)) << 12U) |
        ((static_cast<uint32_t>(info.EyebrowAngle & 0x0FU)) << 16U) |
        ((static_cast<uint32_t>(info.EyebrowPosX & 0x0FU)) << 21U) |
        ((browPosY & 0x1FU) << 25U);
    PutLe32(out.data() + 0x38U, browWord);

    // Nose (16-bit bitfield at 0x3C).
    const uint16_t noseWord = static_cast<uint16_t>(
        (info.NoseStyle & 0x1FU) |
        ((info.NoseSize & 0x0FU) << 5U) |
        ((info.NosePosY & 0x1FU) << 9U));
    PutLe16(out.data() + 0x3CU, noseWord);

    // Mouth (16-bit bitfield at 0x3E) + mouth Y / moustache (0x40).
    const uint16_t mouthColour = info.MouthColour < kToVer3MouthColour.size()
                                     ? kToVer3MouthColour[info.MouthColour]
                                     : 0U;
    const uint16_t mouthWord = static_cast<uint16_t>(
        (info.MouthStyle & 0x3FU) |
        ((mouthColour & 0x07U) << 6U) |
        ((info.MouthSize & 0x0FU) << 9U) |
        ((info.MouthAspect & 0x07U) << 13U));
    PutLe16(out.data() + 0x3EU, mouthWord);

    const uint16_t mustacheWord = static_cast<uint16_t>(
        (info.MouthPosY & 0x1FU) | ((info.MustacheStyle & 0x07U) << 5U));
    PutLe16(out.data() + 0x40U, mustacheWord);

    // Beard (16-bit bitfield at 0x42).
    const uint16_t beardColour = info.FacialHairColour < kToVer3HairColour.size()
                                     ? kToVer3HairColour[info.FacialHairColour]
                                     : 0U;
    const uint16_t beardWord = static_cast<uint16_t>(
        (info.BeardStyle & 0x07U) |
        ((beardColour & 0x07U) << 3U) |
        ((info.MustacheSize & 0x0FU) << 6U) |
        ((info.MustachePosY & 0x1FU) << 10U));
    PutLe16(out.data() + 0x42U, beardWord);

    // Glasses (16-bit bitfield at 0x44).
    const uint16_t glassStyle = info.GlassesStyle < kToVer3GlassType.size()
                                    ? kToVer3GlassType[info.GlassesStyle]
                                    : 0U;
    const uint16_t glassColour = info.GlassesColour < kToVer3GlassColour.size()
                                     ? kToVer3GlassColour[info.GlassesColour]
                                     : 0U;
    const uint16_t glassWord = static_cast<uint16_t>(
        (glassStyle & 0x0FU) |
        ((glassColour & 0x07U) << 4U) |
        ((info.GlassesSize & 0x0FU) << 7U) |
        ((info.GlassesPosY & 0x1FU) << 11U));
    PutLe16(out.data() + 0x44U, glassWord);

    // Mole (16-bit bitfield at 0x46).
    const uint16_t moleWord = static_cast<uint16_t>(
        (info.HasMole & 0x01U) |
        ((info.MoleSize & 0x0FU) << 1U) |
        ((info.MolePosX & 0x1FU) << 5U) |
        ((info.MolePosY & 0x1FU) << 10U));
    PutLe16(out.data() + 0x46U, moleWord);

    // Creator name ("Starboard", UTF-16LE at 0x48..0x5B).
    static constexpr std::string_view kAuthor = "Starboard";
    for (size_t i = 0U; i < kAuthor.size() && i < 10U; ++i) {
        PutLe16(out.data() + 0x48U + i * 2U, static_cast<uint8_t>(kAuthor[i]));
    }

    RecomputeCfsdChecksum(out);
    return out;
}

std::string ExtractCtrMiiNameUtf8(std::span<const uint8_t> miiBytes) {
    if (miiBytes.size() < 0x2EU) return {};
    std::string out;
    out.reserve(20U);
    for (size_t i = 0U; i < 10U; ++i) {
        const uint16_t cp = GetLe16(miiBytes.data() + 0x1AU + i * 2U);
        if (cp == 0U) break;
        AppendUtf8(out, cp);
    }
    return TrimString(std::move(out));
}

std::vector<StarboardMiiEntry> LoadMiisFromBytes(
    std::span<const uint8_t> bytes,
    std::string_view sourceTag,
    std::string_view fallbackName) {
    std::vector<StarboardMiiEntry> out;
    if (bytes.size() == kSwitchCharInfoSize) {
        SwitchCharInfoRaw raw{};
        std::memcpy(&raw, bytes.data(), sizeof(raw));
        StarboardMiiEntry entry;
        entry.SourceTag = std::string(sourceTag);
        entry.SwitchInfo = raw;
        entry.Cfsd = ConvertSwitchCharInfoToCtrMii(raw, 0U);
        entry.DisplayName = SanitiseDisplayName(
            ExtractCtrMiiNameUtf8(entry.Cfsd), fallbackName);
        entry.StableId = SwitchCharInfoStableId(raw);
        out.push_back(std::move(entry));
        return out;
    }
    if (bytes.size() == kCtrMiiStoreSize || bytes.size() == kCtrMiiCoreSize) {
        if (bytes[0] != 3U) return out;
        StarboardMiiEntry entry;
        entry.SourceTag = std::string(sourceTag);
        std::memcpy(entry.Cfsd.data(), bytes.data(), kCtrMiiCoreSize);
        RecomputeCfsdChecksum(entry.Cfsd);
        entry.DisplayName = SanitiseDisplayName(
            ExtractCtrMiiNameUtf8(entry.Cfsd), fallbackName);
        entry.StableId = HexId64(Fnv1a64(entry.Cfsd.data(), kCtrMiiCoreSize));
        out.push_back(std::move(entry));
        return out;
    }
    if (bytes.size() >= kCflDbHiddenMagicOffset &&
        std::memcmp(bytes.data(), "CFOG", 4U) == 0) {
        for (size_t i = 0U; i < kCflDatabaseOwnedSlots; ++i) {
            const uint8_t* slot = bytes.data() + kCflDbSlotBase + i * kCtrMiiCoreSize;
            if (slot[0] != 3U) continue;
            bool nonZeroName = false;
            for (size_t b = 0x1AU; b < 0x2EU; ++b) {
                if (slot[b] != 0U) {
                    nonZeroName = true;
                    break;
                }
            }
            if (!nonZeroName) continue;
            StarboardMiiEntry entry;
            entry.SourceTag = std::string(sourceTag);
            std::memcpy(entry.Cfsd.data(), slot, kCtrMiiCoreSize);
            RecomputeCfsdChecksum(entry.Cfsd);
            entry.DisplayName = SanitiseDisplayName(
                ExtractCtrMiiNameUtf8(entry.Cfsd), fallbackName);
            entry.StableId = HexId64(Fnv1a64(entry.Cfsd.data(), kCtrMiiCoreSize));
            out.push_back(std::move(entry));
        }
    }
    return out;
}

std::vector<StarboardMiiEntry> LoadMiisFromDirectory(
    const std::filesystem::path& directory) {
    std::vector<StarboardMiiEntry> out;
    if (directory.empty()) return out;
    std::error_code ec;
    if (!std::filesystem::is_directory(directory, ec) || ec) return out;

    std::vector<std::filesystem::path> files;
    for (const auto& item : std::filesystem::directory_iterator(directory, ec)) {
        if (ec) break;
        if (!item.is_regular_file(ec) || ec) continue;
        std::string ext = item.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
            return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
        });
        if (ext == ".charinfo" || ext == ".cfsd" || ext == ".ffsd" ||
            ext == ".mii" || ext == ".bin" || ext == ".dat") {
            files.push_back(item.path());
        }
    }
    std::sort(files.begin(), files.end());

    std::set<std::string> seen;
    for (const auto& path : files) {
        const auto size = std::filesystem::file_size(path, ec);
        if (ec || size < kSwitchCharInfoSize || size > kCflDatabaseFileSize + 4096U) {
            continue;
        }
        std::ifstream in(path, std::ios::binary);
        if (!in) continue;
        std::vector<uint8_t> buf(static_cast<size_t>(size));
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (!in) continue;
        AppendUniqueEntries(
            out, seen,
            LoadMiisFromBytes(buf, "file", path.stem().string()));
    }
    return out;
}

bool SyncCtrCflDatabaseBytes(std::vector<uint8_t>& dbBytes,
                             std::span<const StarboardMiiEntry> miis,
                             size_t activeIndex) noexcept {
    if (miis.empty()) return false;
    if (!HasValidCflDbHeader(dbBytes)) {
        InitialiseEmptyCflDatabase(dbBytes);
    }

    const size_t primary = activeIndex < miis.size() ? activeIndex : 0U;
    std::vector<size_t> order;
    order.reserve(std::min<size_t>(miis.size(), kCflDatabaseOwnedSlots));
    order.push_back(primary);
    for (size_t i = 0U; i < miis.size() && order.size() < kCflDatabaseOwnedSlots; ++i) {
        if (i != primary) order.push_back(i);
    }

    // Populate slots 0..order.size()-1, clear trailing slots.
    for (size_t slot = 0U; slot < kCflDatabaseOwnedSlots; ++slot) {
        uint8_t* dst = dbBytes.data() + kCflDbSlotBase + slot * kCtrMiiCoreSize;
        if (slot < order.size()) {
            std::memcpy(dst, miis[order[slot]].Cfsd.data(), kCtrMiiCoreSize);
            dst[0x02U] = SlotPosByte(static_cast<uint8_t>(slot));
        } else {
            std::memset(dst, 0, kCtrMiiCoreSize);
        }
    }

    const uint16_t officialCrc = ComputeCtrMiiCrc16(dbBytes.data(), kCflDbOfficialCrcOffset);
    PutBe16(dbBytes.data() + kCflDbOfficialCrcOffset, officialCrc);
    return true;
}

namespace {

// The last sync of the database file that is known to be on disk.
struct CflSyncMemo {
    std::mutex Mutex;
    bool Valid = false;
    std::filesystem::path Path;
    uint64_t Signature = 0U;
    std::filesystem::file_time_type WriteTime{};
};

CflSyncMemo& SyncMemo() noexcept {
    static CflSyncMemo memo;
    return memo;
}

std::atomic<uint64_t> gCflDatabaseWriteGeneration{0ULL};

std::string NormalizedPathKey(const std::filesystem::path& path) {
    return path.lexically_normal().generic_string();
}

// Identifies the slots a sync would write: the Miis in slot order.
uint64_t CflSyncSignature(std::span<const StarboardMiiEntry> miis, size_t activeIndex) noexcept {
    const size_t primary = activeIndex < miis.size() ? activeIndex : 0U;
    uint64_t hash = Fnv1a64(miis[primary].Cfsd.data(), miis[primary].Cfsd.size());
    size_t placed = 1U;
    for (size_t i = 0U; i < miis.size() && placed < kCflDatabaseOwnedSlots; ++i) {
        if (i == primary) continue;
        hash = (hash * 0x100000001B3ULL) ^ Fnv1a64(miis[i].Cfsd.data(), miis[i].Cfsd.size());
        ++placed;
    }
    return (hash * 0x100000001B3ULL) ^ static_cast<uint64_t>(placed);
}

// The file's size and time when it is a whole database file.
bool ReadCflFileStamp(const std::filesystem::path& path,
                      std::filesystem::file_time_type& outTime) noexcept {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec || size != kCflDatabaseFileSize) return false;
    outTime = std::filesystem::last_write_time(path, ec);
    return !ec;
}

void RememberCflSync(const std::filesystem::path& path, uint64_t signature) {
    auto& memo = SyncMemo();
    std::lock_guard lock(memo.Mutex);
    std::filesystem::file_time_type time{};
    memo.Valid = ReadCflFileStamp(path, time);
    memo.Path = path;
    memo.Signature = signature;
    memo.WriteTime = time;
}

} // namespace

bool SyncCtrCflDatabaseFile(const std::filesystem::path& cflDbPath,
                            std::span<const StarboardMiiEntry> miis,
                            size_t activeIndex,
                            CflDatabaseSyncAction* outAction) {
    const auto finish = [outAction](CflDatabaseSyncAction action) {
        if (outAction != nullptr) *outAction = action;
        return action != CflDatabaseSyncAction::Failed;
    };
    if (cflDbPath.empty() || miis.empty()) return finish(CflDatabaseSyncAction::Failed);
    const uint64_t signature = CflSyncSignature(miis, activeIndex);
    {
        // Same Miis as the last sync, and nothing wrote the file since.
        auto& memo = SyncMemo();
        std::lock_guard lock(memo.Mutex);
        std::filesystem::file_time_type time{};
        if (memo.Valid && memo.Signature == signature && memo.Path == cflDbPath &&
            ReadCflFileStamp(cflDbPath, time) && time == memo.WriteTime) {
            return finish(CflDatabaseSyncAction::UnchangedCached);
        }
    }

    std::error_code ec;
    std::vector<uint8_t> dbBytes;
    if (std::filesystem::exists(cflDbPath, ec) && !ec) {
        const auto sz = std::filesystem::file_size(cflDbPath, ec);
        if (!ec && sz == kCflDatabaseFileSize) {
            std::ifstream in(cflDbPath, std::ios::binary);
            if (in) {
                dbBytes.resize(kCflDatabaseFileSize);
                in.read(reinterpret_cast<char*>(dbBytes.data()),
                        static_cast<std::streamsize>(dbBytes.size()));
                if (!in) dbBytes.clear();
            }
        }
    }
    const std::vector<uint8_t> onDisk = dbBytes;
    if (!SyncCtrCflDatabaseBytes(dbBytes, miis, activeIndex)) {
        return finish(CflDatabaseSyncAction::Failed);
    }
    if (!onDisk.empty() && onDisk == dbBytes) {
        RememberCflSync(cflDbPath, signature);
        return finish(CflDatabaseSyncAction::UnchangedOnDisk);
    }
    std::filesystem::create_directories(cflDbPath.parent_path(), ec);
    if (ec) return finish(CflDatabaseSyncAction::Failed);
    {
        std::ofstream out(cflDbPath, std::ios::binary | std::ios::trunc);
        if (!out) return finish(CflDatabaseSyncAction::Failed);
        out.write(reinterpret_cast<const char*>(dbBytes.data()),
                  static_cast<std::streamsize>(dbBytes.size()));
        out.flush();
        if (!out) return finish(CflDatabaseSyncAction::Failed);
    }
    RememberCflSync(cflDbPath, signature);
    gCflDatabaseWriteGeneration.fetch_add(1ULL, std::memory_order_release);
    return finish(CflDatabaseSyncAction::Written);
}

namespace MiiBridge {

void Refresh() {
    auto& st = State();
    {
        std::lock_guard lock(st.Mutex);
        if (st.TestingOverride) return;

        std::string previousId;
        if (st.ActiveIndex < st.Entries.size()) {
            previousId = st.Entries[st.ActiveIndex].StableId;
        }
        if (previousId.empty()) {
            previousId = ReadPersistedMiiSelection();
        }

        std::vector<StarboardMiiEntry> collected;
        std::set<std::string> seenIds;

#if defined(__SWITCH__)
        // 1. User-created Switch Miis from Horizon OS `mii:u`.
        AppendUniqueEntries(collected, seenIds,
                            ReadSwitchDatabaseMiis(MiiSourceFlag_Database, "switch"));
#endif

        // 2. Optional user-dropped `.charinfo` / `.cfsd` / `.ffsd` files.
        const auto importDir = SharedMiiImportDirectory();
        if (!importDir.empty()) {
            AppendUniqueEntries(collected, seenIds, LoadMiisFromDirectory(importDir));
        }

#if defined(__SWITCH__)
        // 3. Fallback to Switch default console Miis if the user has created none yet.
        if (collected.empty()) {
            AppendUniqueEntries(collected, seenIds,
                                ReadSwitchDatabaseMiis(MiiSourceFlag_Default, "default"));
        }
#endif

        st.Entries = std::move(collected);
        st.ActiveIndex = 0U;
        if (!previousId.empty()) {
            for (size_t i = 0U; i < st.Entries.size(); ++i) {
                if (st.Entries[i].StableId == previousId ||
                    st.Entries[i].DisplayName == previousId) {
                    st.ActiveIndex = i;
                    break;
                }
            }
        }
        ++st.EntriesRevision;
        st.InProcessSyncValid = false;
        st.Refreshed = true;
        // Pre-mount Horizon OS's MiiModel archive on the main thread so the first
        // File Select / Mii Picker portrait renders without mounting on the render thread.
        (void)MiiModelRenderer::IsAvailable();

        std::fprintf(stderr, "STARBOARD_MII refreshed count=%zu active=%zu (%s)\n",
                     st.Entries.size(), st.ActiveIndex,
                     st.ActiveIndex < st.Entries.size()
                         ? st.Entries[st.ActiveIndex].DisplayName.c_str()
                         : "fallback");
        for (size_t i = 0U; i < std::min<size_t>(st.Entries.size(), 8U); ++i) {
            const auto& e = st.Entries[i];
            if (e.SwitchInfo.has_value()) {
                const auto& si = *e.SwitchInfo;
                std::fprintf(stderr,
                             "STARBOARD_MII entry[%zu] name=%s face=%u/%u wr=%u mk=%u hair=%u/%u/%u eye=%u/%u brow=%u/y=%u shirt=%u\n",
                             i, e.DisplayName.c_str(), si.FaceShape, si.FaceColour, si.Wrinkles, si.Makeup,
                             si.HairStyle, si.HairColour, si.HairFlip, si.EyeStyle, si.EyeColour,
                             si.EyebrowStyle, si.EyebrowPosY, si.FavouriteColour);
            }
        }
    }
    PrewarmSaveSlotPortraitsAsync();
}

bool HasBridgeMiis() noexcept {
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    return !st.Entries.empty();
}

std::vector<StarboardMiiEntry> Entries() {
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    return st.Entries;
}

size_t ActiveIndex() noexcept {
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    return st.ActiveIndex;
}

std::string ActiveStableId() {
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    if (st.ActiveIndex < st.Entries.size()) {
        return st.Entries[st.ActiveIndex].StableId;
    }
    return {};
}

void SelectByIndex(size_t index) {
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    if (st.Entries.empty()) {
        st.ActiveIndex = 0U;
        return;
    }
    const size_t next = index < st.Entries.size() ? index : 0U;
    if (next != st.ActiveIndex) {
        st.ActiveIndex = next;
        ++st.EntriesRevision;
        st.InProcessSyncValid = false;
    }
}

void SelectByStableId(std::string_view stableId) {
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    for (size_t i = 0U; i < st.Entries.size(); ++i) {
        if (st.Entries[i].StableId == stableId ||
            st.Entries[i].DisplayName == stableId) {
            if (st.ActiveIndex != i) {
                st.ActiveIndex = i;
                ++st.EntriesRevision;
                st.InProcessSyncValid = false;
            }
            return;
        }
    }
}

std::optional<std::array<uint8_t, kCtrMiiStoreSize>> ActiveMiiStoreData() {
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    if (st.ActiveIndex < st.Entries.size()) {
        auto cfsd = st.Entries[st.ActiveIndex].Cfsd;
        cfsd[0x02U] = 0x00U;
        RecomputeCfsdChecksum(cfsd);
        return cfsd;
    }
    return std::nullopt;
}

bool SyncActiveDatabaseFile(const std::filesystem::path& cflDbPath,
                            CflDatabaseSyncAction* outAction) {
    std::vector<StarboardMiiEntry> entries;
    size_t active = 0U;
    uint64_t revision = 0U;
    const std::string normPath = cflDbPath.empty() ? std::string{} : NormalizedPathKey(cflDbPath);
    {
        auto& st = State();
        std::lock_guard lock(st.Mutex);
        if (!cflDbPath.empty()) {
            st.KnownCflDbPath = cflDbPath;
        }
        if (cflDbPath.empty() || st.Entries.empty()) {
            if (outAction != nullptr) *outAction = CflDatabaseSyncAction::Failed;
            return false;
        }
        if (st.InProcessSyncValid &&
            st.InProcessSyncedRevision == st.EntriesRevision &&
            NormalizedPathKey(st.InProcessSyncedPath) == normPath) {
            if (outAction != nullptr) *outAction = CflDatabaseSyncAction::UnchangedCached;
            return true;
        }
        entries = st.Entries;
        active = st.ActiveIndex;
        revision = st.EntriesRevision;
    }
    CflDatabaseSyncAction action = CflDatabaseSyncAction::Failed;
    const bool ok = SyncCtrCflDatabaseFile(cflDbPath, entries, active, &action);
    if (outAction != nullptr) *outAction = action;
    if (ok) {
        auto& st = State();
        std::lock_guard lock(st.Mutex);
        if (st.EntriesRevision == revision) {
            st.InProcessSyncValid = true;
            st.InProcessSyncedPath = cflDbPath;
            st.InProcessSyncedRevision = revision;
        }
    }
    return ok;
}

uint64_t DatabaseWriteGeneration() noexcept {
    return gCflDatabaseWriteGeneration.load(std::memory_order_acquire);
}

void InvalidateDatabaseSyncCache(const std::filesystem::path& cflDbPath) {
    const std::string targetKey =
        cflDbPath.empty() ? std::string{} : NormalizedPathKey(cflDbPath);
    {
        auto& st = State();
        std::lock_guard lock(st.Mutex);
        if (targetKey.empty() ||
            (st.InProcessSyncValid &&
             NormalizedPathKey(st.InProcessSyncedPath) == targetKey)) {
            st.InProcessSyncValid = false;
            st.InProcessSyncedPath.clear();
            st.InProcessSyncedRevision = 0U;
        }
    }
    {
        auto& memo = SyncMemo();
        std::lock_guard lock(memo.Mutex);
        if (targetKey.empty() ||
            (memo.Valid && NormalizedPathKey(memo.Path) == targetKey)) {
            memo.Valid = false;
            memo.Path.clear();
            memo.Signature = 0U;
        }
    }
}

void SetDatabasePath(const std::filesystem::path& cflDbPath) {
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    st.KnownCflDbPath = cflDbPath;
}

bool SyncKnownDatabaseFile() {
    std::filesystem::path path;
    {
        auto& st = State();
        std::lock_guard lock(st.Mutex);
        path = st.KnownCflDbPath;
    }
    if (path.empty()) return false;
    return SyncActiveDatabaseFile(path);
}

bool LaunchSwitchMiiEditor() {
#if defined(__SWITCH__)
    Sm3dlNativeGame::HangWatch::PauseScope watchdogPause;
    const Result rc = miiLaShowMiiEdit(MiiSpecialKeyCode_Normal);
    std::fprintf(stderr, "STARBOARD_MII miiLaShowMiiEdit rc=0x%x\n", rc);
    Refresh();
    return R_SUCCEEDED(rc);
#else
    return false;
#endif
}

namespace {

constexpr size_t kLegacySm3dlMiiSlot0Offset = 0x2B90U;
constexpr size_t kLegacySm3dlMiiSlotStride = 0x0983U;
constexpr size_t kLegacySm3dlMiiSlotCount = 3U;
constexpr uint32_t kInGameMiiPortraitSize = 128U;

StarboardCtr::MiiSaveSlotLayout ResolveMiiSaveSlotLayout() noexcept {
    const auto& hooks = StarboardCtr::GetTitleHooks();
    if (hooks.MiiSaveSlots.Enabled()) {
        return hooks.MiiSaveSlots;
    }
    if (hooks.Identity.Slug == "sm3dl") {
        return {kLegacySm3dlMiiSlot0Offset, kLegacySm3dlMiiSlotStride, kLegacySm3dlMiiSlotCount};
    }
    return {};
}

uint64_t CfsdPortraitKey(const std::array<uint8_t, kCtrMiiStoreSize>& cfsd) noexcept {
    // Hash facial feature bytes + shirt/gender + Mii ID + name (ignore slot byte 0x02).
    uint64_t h = 14695981039346656037ULL;
    const auto mix = [&](size_t off, size_t len) noexcept {
        for (size_t i = 0U; i < len; ++i) {
            h ^= static_cast<uint64_t>(cfsd[off + i]);
            h *= 1099511628211ULL;
        }
    };
    mix(0x0CU, 4U);  // Mii ID
    mix(0x18U, 22U); // details + name
    mix(0x30U, 24U); // face, hair, eyes, brows, nose, mouth, beard, glasses, mole
    return h != 0ULL ? h : 1ULL;
}

SwitchCharInfoRaw ResolveSwitchInfoLocked(const MiiRuntimeState& st,
                                          const std::array<uint8_t, kCtrMiiStoreSize>& cfsd) noexcept {
    // If this 3DS CFSD corresponds to one of the loaded Switch Miis (matching
    // Mii ID, name, and appearance bytes), use its lossless SwitchCharInfoRaw
    // for full 100-colour fidelity.
    const uint64_t wantKey = CfsdPortraitKey(cfsd);
    for (const auto& entry : st.Entries) {
        if (!entry.SwitchInfo.has_value()) continue;
        if (CfsdPortraitKey(entry.Cfsd) == wantKey) {
            return *entry.SwitchInfo;
        }
    }
    return ConvertCtrMiiToSwitchCharInfo(cfsd);
}

uint64_t SwitchInfoPortraitHash(const SwitchCharInfoRaw& info, uint32_t size, bool realModel) noexcept {
    // Hash all appearance fields (offset 0x26..0x57, skipping CreateId & Name).
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&info);
    uint64_t h = Fnv1a64(bytes + 0x26U, kSwitchCharInfoSize - 0x26U);
    h ^= static_cast<uint64_t>(size) * 1099511628211ULL;
    h ^= realModel ? 0x9E3779B97F4A7C15ULL : 0x517CC1B727220A95ULL;
    return h != 0ULL ? h : 1ULL;
}

bool RenderPortraitBytes(MiiRuntimeState& st,
                         std::unique_lock<std::mutex>& lock,
                         const SwitchCharInfoRaw& info,
                         uint32_t size,
                         std::vector<uint8_t>& outRgba8,
                         bool* outUsedRealModel) {
    if (outUsedRealModel != nullptr) *outUsedRealModel = false;
    if (!MiiModelRenderer::IsAvailable()) {
        return false;
    }
    const uint64_t cacheKey = SwitchInfoPortraitHash(info, size, true);
    if (const auto it = st.RenderedPortraitCache.find(cacheKey);
        it != st.RenderedPortraitCache.end()) {
        outRgba8 = it->second;
        if (outUsedRealModel != nullptr) *outUsedRealModel = true;
        return true;
    }

    // Release MiiBridge mutex during CPU rasterisation so background portrait
    // pre-warming never stalls queries or other callers on the render thread.
    lock.unlock();
    std::vector<uint8_t> pixels;
    const bool rendered =
        MiiModelRenderer::RenderPortraitRgba8(info, size, pixels) &&
        pixels.size() == static_cast<size_t>(size) * size * 4U;
    lock.lock();
    if (!rendered) {
        return false;
    }

    if (st.RenderedPortraitCache.size() >= 32U) {
        st.RenderedPortraitCache.clear();
    }
    st.RenderedPortraitCache[cacheKey] = pixels;
    outRgba8 = std::move(pixels);
    if (outUsedRealModel != nullptr) *outUsedRealModel = true;
    return true;
}

} // namespace

void PrewarmSaveSlotPortraitsAsync() {
    if (!MiiModelRenderer::IsAvailable()) return;
    auto& st = State();
    std::vector<SwitchCharInfoRaw> targets;
    std::set<uint64_t> seenKeys;
    {
        std::lock_guard lock(st.Mutex);
        auto enqueue = [&](const SwitchCharInfoRaw& swInfo) {
            const uint64_t key = SwitchInfoPortraitHash(swInfo, kInGameMiiPortraitSize, true);
            if (st.RenderedPortraitCache.contains(key)) return;
            if (seenKeys.insert(key).second) {
                targets.push_back(swInfo);
            }
        };
        for (const auto& slot : st.SaveSlots) {
            if (!slot.Valid) continue;
            enqueue(ResolveSwitchInfoLocked(st, slot.Cfsd));
        }
        if (targets.empty() && st.ActiveIndex < st.Entries.size()) {
            const auto& entry = st.Entries[st.ActiveIndex];
            enqueue(entry.SwitchInfo.has_value()
                        ? *entry.SwitchInfo
                        : ConvertCtrMiiToSwitchCharInfo(entry.Cfsd));
        }
    }
    if (targets.empty()) return;

    std::lock_guard lifeLock(st.PrewarmLifecycleMutex);
    const uint64_t gen = st.PrewarmGeneration.fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
    if (st.PrewarmThread.joinable()) {
        st.PrewarmThread.join();
    }
    st.PrewarmThread = std::thread([targets = std::move(targets), gen]() {
#if defined(__SWITCH__)
        const Handle self = threadGetCurHandle();
        (void)svcSetThreadCoreMask(self, -1, 0x7U);
        (void)svcSetThreadPriority(self, 0x39);
#endif
        auto& state = State();
        std::vector<uint8_t> scratch;
        for (const auto& swInfo : targets) {
            if (state.PrewarmGeneration.load(std::memory_order_acquire) != gen) {
                return;
            }
            std::unique_lock lock(state.Mutex);
            (void)RenderPortraitBytes(state, lock, swInfo, kInGameMiiPortraitSize, scratch, nullptr);
        }
    });
}

void WaitForPortraitPrewarmForTesting() {
    auto& st = State();
    std::lock_guard lifeLock(st.PrewarmLifecycleMutex);
    if (st.PrewarmThread.joinable()) {
        st.PrewarmThread.join();
    }
}

size_t CachedPortraitCountForTesting() noexcept {
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    return st.RenderedPortraitCache.size();
}

void SyncSaveSlotMiisFromBytes(std::span<const uint8_t> gameDataBytes) {
    const auto layout = ResolveMiiSaveSlotLayout();
    if (!layout.Enabled()) {
        return;
    }
    const size_t slotCount = std::min<size_t>(layout.SlotCount, 3U);
    if (gameDataBytes.size() < layout.Slot0Offset + (slotCount - 1U) * layout.SlotStride + kCtrMiiStoreSize) {
        return;
    }
    auto& st = State();
    {
        std::lock_guard lock(st.Mutex);
        for (size_t slot = 0U; slot < slotCount; ++slot) {
            const size_t off = layout.Slot0Offset + slot * layout.SlotStride;
            const auto slice = gameDataBytes.subspan(off, kCtrMiiStoreSize);
            if (ValidateCtrMiiStoreData(slice)) {
                std::array<uint8_t, kCtrMiiStoreSize> cfsd{};
                std::memcpy(cfsd.data(), slice.data(), kCtrMiiStoreSize);
                st.SaveSlots[slot].Valid = true;
                st.SaveSlots[slot].Cfsd = cfsd;
                st.SaveSlots[slot].Hash = CfsdPortraitKey(cfsd);
            } else {
                st.SaveSlots[slot].Valid = false;
                st.SaveSlots[slot].Hash = 0ULL;
            }
        }
        // Clear stale direct target overrides once GameData.bin itself has synced.
        st.DirectTargetOverride.clear();
    }
    PrewarmSaveSlotPortraitsAsync();
}

void SyncSaveSlotMiisFromFile(const std::filesystem::path& gameDataPath) {
    if (gameDataPath.empty()) return;
    const auto layout = ResolveMiiSaveSlotLayout();
    if (!layout.Enabled()) return;
    const size_t slotCount = std::min<size_t>(layout.SlotCount, 3U);
    std::error_code ec;
    const auto sz = std::filesystem::file_size(gameDataPath, ec);
    if (ec || sz < layout.Slot0Offset + (slotCount - 1U) * layout.SlotStride + kCtrMiiStoreSize ||
        sz > 262144U) {
        return;
    }
    std::ifstream in(gameDataPath, std::ios::binary);
    if (!in) return;
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!in) return;
    SyncSaveSlotMiisFromBytes(buf);
}

void NoteSelectorMiiChosen(const std::array<uint8_t, kCtrMiiStoreSize>& cfsd) {
    if (!ValidateCtrMiiStoreData(cfsd)) return;
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    st.HasPendingSelectorPick = true;
    st.PendingSelectorCfsd = cfsd;
}

bool ResolveDirectRttPortrait(uint32_t colorAddress,
                              uint32_t sortedSlotIndex,
                              uint64_t writeSerial,
                              uint64_t cachedGeneration,
                              uint32_t* outSize,
                              uint64_t* outGeneration,
                              std::vector<uint8_t>* outRgba8) {
    if (outSize == nullptr || outGeneration == nullptr || outRgba8 == nullptr) return false;
    auto& st = State();
    std::unique_lock lock(st.Mutex);

    const auto prevIt = st.LastTargetWriteSerial.find(colorAddress);
    const bool serialAdvanced = (prevIt != st.LastTargetWriteSerial.end() && prevIt->second != writeSerial);
    st.LastTargetWriteSerial[colorAddress] = writeSerial;

    if (st.HasPendingSelectorPick && serialAdvanced) {
        MiiRuntimeState::SlotPortraitMii picked{};
        picked.Valid = true;
        picked.Cfsd = st.PendingSelectorCfsd;
        picked.Hash = CfsdPortraitKey(picked.Cfsd);
        st.DirectTargetOverride[colorAddress] = picked;
        if (sortedSlotIndex < st.SaveSlots.size()) {
            st.SaveSlots[sortedSlotIndex] = picked;
        }
        st.HasPendingSelectorPick = false;
    }

    const MiiRuntimeState::SlotPortraitMii* chosen = nullptr;
    if (const auto ovIt = st.DirectTargetOverride.find(colorAddress);
        ovIt != st.DirectTargetOverride.end() && ovIt->second.Valid) {
        chosen = &ovIt->second;
    } else if (sortedSlotIndex < st.SaveSlots.size() && st.SaveSlots[sortedSlotIndex].Valid) {
        chosen = &st.SaveSlots[sortedSlotIndex];
    }

    std::array<uint8_t, kCtrMiiStoreSize> fallbackCfsd{};
    uint64_t keyHash = 0ULL;
    const std::array<uint8_t, kCtrMiiStoreSize>* cfsdPtr = nullptr;
    if (chosen != nullptr) {
        cfsdPtr = &chosen->Cfsd;
        keyHash = chosen->Hash;
    } else if (st.ActiveIndex < st.Entries.size()) {
        fallbackCfsd = st.Entries[st.ActiveIndex].Cfsd;
        cfsdPtr = &fallbackCfsd;
        keyHash = CfsdPortraitKey(fallbackCfsd);
    } else {
        return false;
    }

    if (!MiiModelRenderer::IsAvailable()) {
        return false;
    }

    const SwitchCharInfoRaw swInfo = ResolveSwitchInfoLocked(st, *cfsdPtr);
    const uint64_t gen =
        SwitchInfoPortraitHash(swInfo, kInGameMiiPortraitSize, true) ^ (keyHash * 1315423911ULL);
    const uint64_t finalGen = gen != 0ULL ? gen : 1ULL;

    *outSize = kInGameMiiPortraitSize;
    *outGeneration = finalGen;
    if (cachedGeneration == finalGen) {
        return true;
    }

    return RenderPortraitBytes(st, lock, swInfo, kInGameMiiPortraitSize, *outRgba8, nullptr);
}

bool RenderEntryPortraitRgba8(const StarboardMiiEntry& entry,
                              uint32_t size,
                              std::vector<uint8_t>& outRgba8,
                              bool* outUsedRealMiiModel) {
    if (size == 0U || size > 512U) return false;
    auto& st = State();
    std::unique_lock lock(st.Mutex);
    const SwitchCharInfoRaw swInfo =
        entry.SwitchInfo.has_value() ? *entry.SwitchInfo : ConvertCtrMiiToSwitchCharInfo(entry.Cfsd);
    return RenderPortraitBytes(st, lock, swInfo, size, outRgba8, outUsedRealMiiModel);
}

void SetEntriesForTesting(std::vector<StarboardMiiEntry> entries, size_t activeIndex) {
    auto& st = State();
    std::lock_guard lock(st.Mutex);
    st.TestingOverride = true;
    st.Refreshed = true;
    // Pre-mount Horizon OS's MiiModel archive on the main thread so the first
    // File Select / Mii Picker portrait renders without mounting on the render thread.
    (void)MiiModelRenderer::IsAvailable();
    st.Entries = std::move(entries);
    st.ActiveIndex = (!st.Entries.empty() && activeIndex < st.Entries.size()) ? activeIndex : 0U;
    ++st.EntriesRevision;
    st.InProcessSyncValid = false;
    st.InProcessSyncedPath.clear();
    st.InProcessSyncedRevision = 0U;
}

void ResetForTesting() {
    auto& st = State();
    {
        std::lock_guard lifeLock(st.PrewarmLifecycleMutex);
        st.PrewarmGeneration.fetch_add(1ULL, std::memory_order_acq_rel);
        if (st.PrewarmThread.joinable()) {
            st.PrewarmThread.join();
        }
    }
    {
        std::lock_guard lock(st.Mutex);
        st.TestingOverride = false;
        st.Refreshed = false;
        st.Entries.clear();
        st.ActiveIndex = 0U;
        ++st.EntriesRevision;
        st.InProcessSyncValid = false;
        st.InProcessSyncedPath.clear();
        st.InProcessSyncedRevision = 0U;
        st.KnownCflDbPath.clear();
        st.SaveSlots = {};
        st.HasPendingSelectorPick = false;
        st.LastTargetWriteSerial.clear();
        st.DirectTargetOverride.clear();
        st.RenderedPortraitCache.clear();
    }
    {
        auto& memo = SyncMemo();
        std::lock_guard lock(memo.Mutex);
        memo.Valid = false;
        memo.Path.clear();
        memo.Signature = 0U;
    }
}

} // namespace MiiBridge
} // namespace StarboardCtr
