// Unit tests for the Switch -> 3DS Mii bridge (starboard_mii_bridge.{h,cpp}).
#include "starboard_mii_bridge.h"
#include "starboard_mii_portrait.h"
#include "sm3dl_native_a32_ctr_host_internal.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void Require(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++gFailures;
    }
}

uint16_t ReadLe16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8U));
}

uint32_t ReadLe32(const uint8_t* p) {
    return static_cast<uint32_t>(ReadLe16(p)) |
           (static_cast<uint32_t>(ReadLe16(p + 2U)) << 16U);
}

uint16_t ReadBe16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8U) | p[1]);
}

StarboardCtr::SwitchCharInfoRaw MakeSampleSwitchMii(std::string_view asciiName, uint8_t seed) {
    StarboardCtr::SwitchCharInfoRaw info{};
    for (size_t i = 0U; i < info.CreateId.size(); ++i) {
        info.CreateId[i] = static_cast<uint8_t>(seed + i * 7U);
    }
    for (size_t i = 0U; i < asciiName.size() && i < 10U; ++i) {
        info.Name[i] = static_cast<uint16_t>(static_cast<unsigned char>(asciiName[i]));
    }
    info.FontRegion = 0U;
    info.FavouriteColour = 3U; // light green
    info.Gender = 1U;          // female
    info.Height = 72U;
    info.Build = 58U;
    info.FaceShape = 2U;
    info.FaceColour = 1U;
    info.Wrinkles = 1U;
    info.Makeup = 2U;
    info.HairStyle = 41U;
    info.HairColour = 1U; // brown
    info.HairFlip = 1U;
    info.EyeStyle = 5U;
    info.EyeColour = 4U; // Ver3 blue
    info.EyeSize = 5U;
    info.EyeAspect = 4U;
    info.EyeAngle = 3U;
    info.EyePosX = 3U;
    info.EyePosY = 11U;
    info.EyebrowStyle = 8U;
    info.EyebrowColour = 1U;
    info.EyebrowSize = 5U;
    info.EyebrowAspect = 2U;
    info.EyebrowAngle = 7U;
    info.EyebrowPosX = 3U;
    info.EyebrowPosY = 9U; // Switch [0..15] -> 3DS [3..18] = 12
    info.NoseStyle = 3U;
    info.NoseSize = 3U;
    info.NosePosY = 10U;
    info.MouthStyle = 19U;
    info.MouthColour = 19U; // Ver3 default orange/pink 0
    info.MouthSize = 5U;
    info.MouthAspect = 4U;
    info.MouthPosY = 14U;
    info.FacialHairColour = 2U;
    info.BeardStyle = 1U;
    info.MustacheStyle = 2U;
    info.MustacheSize = 3U;
    info.MustachePosY = 11U;
    info.GlassesStyle = 2U;
    info.GlassesColour = 8U; // Ver3 black 0
    info.GlassesSize = 5U;
    info.GlassesPosY = 9U;
    info.HasMole = 1U;
    info.MoleSize = 3U;
    info.MolePosX = 6U;
    info.MolePosY = 18U;
    return info;
}

void TestSwitchCharInfoConversion() {
    const auto raw = MakeSampleSwitchMii("Starboard", 0x11U);
    const auto cfsd = StarboardCtr::ConvertSwitchCharInfoToCtrMii(raw, 4U);

    Require(StarboardCtr::ValidateCtrMiiStoreData(cfsd), "converted CFSD has valid version & CRC-16");
    Require(cfsd[0x00U] == 3U, "Ver3 format version == 3");
    Require(cfsd[0x03U] == 0x30U, "origin_console == 3 (3DS)");
    Require(cfsd[0x02U] == 0x40U, "slot 4 encodes page=0, slot=4");
    Require(StarboardCtr::ExtractCtrMiiNameUtf8(cfsd) == "Starboard", "Mii display name round-trips");

    // Verify gender, shirt colour, hair, eyes, eyebrow (+3 Y offset!), glasses, mole.
    const uint16_t details = ReadLe16(cfsd.data() + 0x18U);
    Require((details & 1U) == 1U, "gender preserved");
    Require(((details >> 10U) & 0xFU) == 3U, "favourite colour preserved");
    Require(cfsd[0x2EU] == 72U && cfsd[0x2FU] == 58U, "height & build preserved");
    Require(cfsd[0x32U] == 41U && cfsd[0x33U] == ((1U) | (1U << 3U)), "hair style/colour/flip preserved");

    const uint32_t eyeWord = ReadLe32(cfsd.data() + 0x34U);
    Require((eyeWord & 0x3FU) == 5U, "eye style preserved");
    Require(((eyeWord >> 6U) & 7U) == 1U, "Switch eye colour 4 maps to Ver3 index 1");
    Require(((eyeWord >> 25U) & 0x1FU) == 11U, "eye pos Y preserved");

    const uint32_t browWord = ReadLe32(cfsd.data() + 0x38U);
    Require((browWord & 0x1FU) == 8U, "eyebrow style preserved");
    Require(((browWord >> 25U) & 0x1FU) == 12U, "eyebrow Y applies +3 Switch->3DS offset");

    const uint16_t glassWord = ReadLe16(cfsd.data() + 0x44U);
    Require((glassWord & 0xFU) == 2U, "glasses style preserved");
    Require(((glassWord >> 4U) & 7U) == 0U, "Switch glasses colour 8 maps to Ver3 index 0");

    const uint16_t moleWord = ReadLe16(cfsd.data() + 0x46U);
    Require((moleWord & 1U) == 1U && ((moleWord >> 5U) & 0x1FU) == 6U &&
                ((moleWord >> 10U) & 0x1FU) == 18U,
            "mole bitfield preserved");

    // Corrupting one byte invalidates CRC check.
    auto tampered = cfsd;
    tampered[0x20U] ^= 0x01U;
    Require(!StarboardCtr::ValidateCtrMiiStoreData(tampered), "tampered CFSD fails CRC check");
}

void TestCflDatabaseSyncAndRoundTrip() {
    StarboardCtr::StarboardMiiEntry m0;
    m0.DisplayName = "Alice";
    m0.SourceTag = "switch";
    m0.StableId = "0000000000000001";
    m0.Cfsd = StarboardCtr::ConvertSwitchCharInfoToCtrMii(MakeSampleSwitchMii("Alice", 1U), 0U);

    StarboardCtr::StarboardMiiEntry m1;
    m1.DisplayName = "Bob";
    m1.SourceTag = "file";
    m1.StableId = "0000000000000002";
    m1.Cfsd = StarboardCtr::ConvertSwitchCharInfoToCtrMii(MakeSampleSwitchMii("Bob", 2U), 1U);

    std::vector<StarboardCtr::StarboardMiiEntry> list{m0, m1};
    std::vector<uint8_t> dbBytes;
    Require(StarboardCtr::SyncCtrCflDatabaseBytes(dbBytes, list, 1U), "SyncCtrCflDatabaseBytes succeeds");
    Require(dbBytes.size() == StarboardCtr::kCflDatabaseFileSize, "CFL_DB.dat size == 310,560");
    Require(std::memcmp(dbBytes.data(), "CFOG", 4U) == 0, "CFOG header written");
    Require(std::memcmp(dbBytes.data() + 0x23F8U, "CFHE", 4U) == 0, "CFHE header written");
    Require(std::memcmp(dbBytes.data() + 0xC820U, "CFRA", 4U) == 0, "CFRA header written");

    // Empty CFRA section matches real 3DS CFL_DB.dat CRC-16 = 0x4F53.
    const uint16_t recentCrc = ReadBe16(dbBytes.data() + 0xE4BEU);
    Require(recentCrc == 0x4F53U, "CFRA empty section CRC-16 matches real 3DS CFL_DB.dat (0x4F53)");

    // Official section CRC matches computed CRC-16 over [0..0xC81E).
    const uint16_t officialCrc = ReadBe16(dbBytes.data() + 0xC81EU);
    Require(officialCrc == StarboardCtr::ComputeCtrMiiCrc16(dbBytes.data(), 0xC81EU),
            "CFOG official section CRC-16 is valid");

    // Active index 1 ("Bob") must be placed at slot 0, "Alice" at slot 1.
    const auto parsed = StarboardCtr::LoadMiisFromBytes(dbBytes, "file");
    Require(parsed.size() == 2U, "LoadMiisFromBytes extracts both Miis from CFL_DB.dat");
    if (parsed.size() == 2U) {
        Require(parsed[0].DisplayName == "Bob", "active Mii promoted to slot 0");
        Require(parsed[1].DisplayName == "Alice", "secondary Mii placed at slot 1");
        Require(StarboardCtr::ValidateCtrMiiStoreData(parsed[0].Cfsd), "slot 0 CFSD checksum valid");
    }
}

void TestDirectoryLoadingAndHostIntegration() {
    const auto tmpDir = std::filesystem::temp_directory_path() / "starboard_mii_bridge_test_dir";
    std::error_code ec;
    std::filesystem::remove_all(tmpDir, ec);
    std::filesystem::create_directories(tmpDir, ec);

    // Write a .charinfo file and a .cfsd file into the directory.
    const auto raw = MakeSampleSwitchMii("Captain", 0x33U);
    {
        std::ofstream out(tmpDir / "01_captain.charinfo", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(&raw), sizeof(raw));
    }
    const auto cfsd = StarboardCtr::ConvertSwitchCharInfoToCtrMii(MakeSampleSwitchMii("Matey", 0x55U), 0U);
    {
        std::ofstream out(tmpDir / "02_matey.cfsd", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(cfsd.data()), static_cast<std::streamsize>(cfsd.size()));
    }

    const auto loaded = StarboardCtr::LoadMiisFromDirectory(tmpDir);
    Require(loaded.size() == 2U, "LoadMiisFromDirectory loads .charinfo and .cfsd");
    if (loaded.size() == 2U) {
        Require(loaded[0].DisplayName == "Captain", "charinfo file decoded");
        Require(loaded[1].DisplayName == "Matey", "cfsd file decoded");
    }

    // Verify CtrStandardMiiData() falls back when bridge has no entries, and uses
    // the active bridged Mii when entries are installed.
    StarboardCtr::MiiBridge::ResetForTesting();
    const auto fallback = Sm3dlNativeGame::CtrStandardMiiData();
    Require(fallback.size() == StarboardCtr::kCtrMiiStoreSize, "fallback Mii is 96 bytes");
    Require(StarboardCtr::ExtractCtrMiiNameUtf8(fallback) == "Citra",
            "fallback Mii keeps Azahar default when bridge empty");

    StarboardCtr::MiiBridge::SetEntriesForTesting(loaded, 1U);
    const auto active = Sm3dlNativeGame::CtrStandardMiiData();
    Require(StarboardCtr::ValidateCtrMiiStoreData(active), "bridged CtrStandardMiiData passes CRC");
    Require(StarboardCtr::ExtractCtrMiiNameUtf8(active) == "Matey",
            "CtrStandardMiiData reflects active bridged Mii");

    const auto dbPath = tmpDir / "extdata" / "CFL_DB.dat";
    Require(StarboardCtr::MiiBridge::SyncActiveDatabaseFile(dbPath), "SyncActiveDatabaseFile writes CFL_DB.dat");
    Require(std::filesystem::file_size(dbPath, ec) == StarboardCtr::kCflDatabaseFileSize,
            "written CFL_DB.dat has expected size");

    StarboardCtr::MiiBridge::ResetForTesting();
    std::filesystem::remove_all(tmpDir, ec);
}

void TestCharInfoStableIdAndDeduplication() {
    const auto bytesOf = [](const StarboardCtr::SwitchCharInfoRaw& raw) {
        std::array<uint8_t, StarboardCtr::kSwitchCharInfoSize> out{};
        std::memcpy(out.data(), &raw, sizeof(out));
        return out;
    };

    // Non-zero CreateId: StableId derives solely from CreateId so Switch database
    // Miis and exported .charinfo files deduplicate cleanly even if other fields differ.
    const auto rawA = MakeSampleSwitchMii("Hero", 0x22U);
    auto rawB = MakeSampleSwitchMii("Other", 0x22U);
    rawB.Height = 90U;
    rawB.Padding = 0x7FU;
    const auto rawC = MakeSampleSwitchMii("Hero", 0x44U);

    const auto loadedA = StarboardCtr::LoadMiisFromBytes(bytesOf(rawA), "file");
    const auto loadedB = StarboardCtr::LoadMiisFromBytes(bytesOf(rawB), "file");
    const auto loadedC = StarboardCtr::LoadMiisFromBytes(bytesOf(rawC), "file");
    Require(loadedA.size() == 1U && loadedB.size() == 1U && loadedC.size() == 1U,
            "each .charinfo payload decodes to 1 entry");
    if (loadedA.size() == 1U && loadedB.size() == 1U && loadedC.size() == 1U) {
        Require(loadedA[0].StableId == loadedB[0].StableId,
                "non-zero CreateId determines StableId regardless of other .charinfo bytes");
        Require(loadedA[0].StableId != loadedC[0].StableId,
                "distinct non-zero CreateIds produce distinct StableIds");
    }

    const auto tmpDir = std::filesystem::temp_directory_path() / "starboard_mii_dedup_test_dir";
    std::error_code ec;
    std::filesystem::remove_all(tmpDir, ec);
    std::filesystem::create_directories(tmpDir, ec);
    {
        std::ofstream out(tmpDir / "01_hero.charinfo", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(&rawA), sizeof(rawA));
    }
    {
        std::ofstream out(tmpDir / "02_hero_copy.charinfo", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(&rawB), sizeof(rawB));
    }
    const auto deduped = StarboardCtr::LoadMiisFromDirectory(tmpDir);
    Require(deduped.size() == 1U, "duplicate non-zero CreateId .charinfo files deduplicate");

    // All-zero CreateId: fall back to hashing all 88 bytes so distinct Miis do not collide.
    std::filesystem::remove_all(tmpDir, ec);
    std::filesystem::create_directories(tmpDir, ec);
    auto zeroA = MakeSampleSwitchMii("ZeroOne", 0U);
    zeroA.CreateId.fill(0U);
    auto zeroB = MakeSampleSwitchMii("ZeroTwo", 0U);
    zeroB.CreateId.fill(0U);

    const auto loadedZeroA = StarboardCtr::LoadMiisFromBytes(bytesOf(zeroA), "file");
    const auto loadedZeroB = StarboardCtr::LoadMiisFromBytes(bytesOf(zeroB), "file");
    Require(loadedZeroA.size() == 1U && loadedZeroB.size() == 1U,
            "all-zero CreateId .charinfo payloads decode");
    if (loadedZeroA.size() == 1U && loadedZeroB.size() == 1U) {
        Require(loadedZeroA[0].StableId != loadedZeroB[0].StableId,
                "all-zero CreateId falls back to 88-byte hash");
    }
    {
        std::ofstream out(tmpDir / "01_zero_a.charinfo", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(&zeroA), sizeof(zeroA));
    }
    {
        std::ofstream out(tmpDir / "02_zero_b.charinfo", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(&zeroB), sizeof(zeroB));
    }
    const auto zeroDir = StarboardCtr::LoadMiisFromDirectory(tmpDir);
    Require(zeroDir.size() == 2U, "all-zero CreateId Miis with different bytes remain distinct");
    std::filesystem::remove_all(tmpDir, ec);
}

void TestMiiPortraitRenderingAndDirectRttSync() {
    auto sam = MakeSampleSwitchMii("sam", 0x31U);
    sam.FavouriteColour = 0U; // Red
    sam.FaceColour = 3U;      // Tan
    sam.HairStyle = 87U;
    sam.HairColour = 1U;
    sam.EyeStyle = 49U;
    sam.EyeColour = 5U;

    auto dean = MakeSampleSwitchMii("dean", 0x77U);
    dean.FavouriteColour = 9U; // Brown
    dean.FaceColour = 0U;      // Pale
    dean.HairStyle = 33U;
    dean.HairColour = 6U;      // Blonde
    dean.GlassesStyle = 2U;    // Rectangular glasses

    const auto samSpec = StarboardCtr::DecodeMiiPortraitFromSwitch(sam);
    const auto deanSpec = StarboardCtr::DecodeMiiPortraitFromSwitch(dean);
    std::vector<uint8_t> samPx;
    std::vector<uint8_t> deanPx;
    StarboardCtr::RenderMiiPortraitRgba8(samSpec, 128U, /*transparentBg=*/true, samPx);
    StarboardCtr::RenderMiiPortraitRgba8(deanSpec, 128U, /*transparentBg=*/true, deanPx);
    Require(samPx.size() == 128U * 128U * 4U, "sam portrait is 128x128 RGBA8");
    Require(deanPx.size() == 128U * 128U * 4U, "dean portrait is 128x128 RGBA8");
    Require(samPx[3] == 0U, "transparentBg keeps top-left corner transparent");
    Require(samPx[(64U * 128U + 64U) * 4U + 3U] == 255U, "face centre pixel is opaque");
    Require(samPx != deanPx, "distinct Miis render distinct RGBA8 portraits");

    // Verify GameData.bin save-slot parsing and instant selector override on writeSerial bump.
    StarboardCtr::MiiBridge::ResetForTesting();
    const auto samCfsd = StarboardCtr::ConvertSwitchCharInfoToCtrMii(sam, 0U);
    const auto deanCfsd = StarboardCtr::ConvertSwitchCharInfoToCtrMii(dean, 1U);
    StarboardCtr::StarboardMiiEntry eSam{"sam", "switch", "id_sam", samCfsd, sam};
    StarboardCtr::StarboardMiiEntry eDean{"dean", "switch", "id_dean", deanCfsd, dean};
    StarboardCtr::MiiBridge::SetEntriesForTesting({eSam, eDean}, 0U);

    std::vector<uint8_t> fakeSave(0x480CU, 0U);
    std::memcpy(fakeSave.data() + 0x2B90U, samCfsd.data(), samCfsd.size());
    StarboardCtr::MiiBridge::SyncSaveSlotMiisFromBytes(fakeSave);

    uint32_t outSize = 0U;
    uint64_t gen0 = 0ULL;
    std::vector<uint8_t> rgba0;
    Require(StarboardCtr::MiiBridge::ResolveDirectRttPortrait(0x23502500U, 0U, 1U, 0ULL, &outSize, &gen0, &rgba0),
            "slot 0 resolves portrait from GameData.bin");
    Require(outSize == 128U && gen0 != 0ULL && rgba0.size() == 128U * 128U * 4U,
            "slot 0 returns 128x128 RGBA8 pixels");

    // Cached generation skips copying pixels.
    std::vector<uint8_t> rgbaCached;
    uint64_t genCached = 0ULL;
    Require(StarboardCtr::MiiBridge::ResolveDirectRttPortrait(0x23502500U, 0U, 1U, gen0, &outSize, &genCached, &rgbaCached),
            "cached slot 0 lookup succeeds");
    Require(genCached == gen0 && rgbaCached.empty(),
            "cached generation skips redundant pixel copy");

    // Picking dean via MiiSelector immediately updates slot 0 on the next writeSerial bump.
    StarboardCtr::MiiBridge::NoteSelectorMiiChosen(deanCfsd);
    uint64_t gen1 = 0ULL;
    std::vector<uint8_t> rgba1;
    Require(StarboardCtr::MiiBridge::ResolveDirectRttPortrait(0x23502500U, 0U, 2U, gen0, &outSize, &gen1, &rgba1),
            "slot 0 resolves newly chosen selector Mii on writeSerial bump");
    Require(gen1 != gen0 && rgba1.size() == 128U * 128U * 4U && rgba1 != rgba0,
            "selecting dean changes portrait generation and pixels immediately");

    StarboardCtr::MiiBridge::ResetForTesting();
}

} // namespace

int main() {
    TestSwitchCharInfoConversion();
    TestCflDatabaseSyncAndRoundTrip();
    TestDirectoryLoadingAndHostIntegration();
    TestCharInfoStableIdAndDeduplication();
    TestMiiPortraitRenderingAndDirectRttSync();
    if (gFailures == 0) {
        std::printf("starboard_mii_bridge_tests: all passed\n");
    }
    return gFailures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
