// Unit tests for the Switch -> 3DS Mii bridge (starboard_mii_bridge.{h,cpp}).
#include "starboard_mii_bridge.h"
#include "starboard_mii_model_renderer.h"
#include "sm3dl_native_a32_ctr_host_internal.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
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
    info.EyebrowPosY = 12U; // Switch CharInfo stores [3..18] (same as 3DS)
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
    Require(((browWord >> 25U) & 0x1FU) == 12U, "eyebrow Y preserved in [3..18]");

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

// v0.3.1: the game opens CFL_DB.dat each time it shows Miis (File Select).
// A sync that changes nothing must leave the file alone: rewriting it on an
// SD card stalled the game thread for several frames at every File Select.
void TestCflDatabaseFileSyncSkipsUnchangedWrites() {
    using StarboardCtr::CflDatabaseSyncAction;
    const auto tmpDir = std::filesystem::temp_directory_path() / "starboard_mii_bridge_sync_test_dir";
    std::error_code ec;
    std::filesystem::remove_all(tmpDir, ec);
    const auto dbPath = tmpDir / "ext" / "CFL_DB.dat";

    std::vector<StarboardCtr::StarboardMiiEntry> list(2U);
    list[0].DisplayName = "Alice";
    list[0].Cfsd = StarboardCtr::ConvertSwitchCharInfoToCtrMii(MakeSampleSwitchMii("Alice", 1U), 0U);
    list[1].DisplayName = "Bob";
    list[1].Cfsd = StarboardCtr::ConvertSwitchCharInfoToCtrMii(MakeSampleSwitchMii("Bob", 2U), 1U);

    const auto readAll = [&dbPath] {
        std::ifstream in(dbPath, std::ios::binary);
        return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };

    auto action = CflDatabaseSyncAction::Failed;
    Require(StarboardCtr::SyncCtrCflDatabaseFile(dbPath, list, 0U, &action) &&
                action == CflDatabaseSyncAction::Written,
            "first sync creates the database file");
    const auto first = readAll();
    Require(first.size() == StarboardCtr::kCflDatabaseFileSize, "created database file has the full size");

    Require(StarboardCtr::SyncCtrCflDatabaseFile(dbPath, list, 0U, &action) &&
                action == CflDatabaseSyncAction::UnchangedCached,
            "repeated sync of the same Miis does not touch the disk");
    Require(readAll() == first, "repeated sync leaves the file bytes alone");

    // Another active Mii changes slot order: the file is rewritten once.
    Require(StarboardCtr::SyncCtrCflDatabaseFile(dbPath, list, 1U, &action) &&
                action == CflDatabaseSyncAction::Written,
            "a changed active Mii rewrites the file");
    const auto second = readAll();
    Require(second != first, "changed active Mii changes the file bytes");
    Require(StarboardCtr::SyncCtrCflDatabaseFile(dbPath, list, 1U, &action) &&
                action == CflDatabaseSyncAction::UnchangedCached,
            "repeated sync after the change is cached again");

    // Something else rewrote the file with the old Miis: the memo must not hide it.
    {
        std::ofstream out(dbPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(first.data()), static_cast<std::streamsize>(first.size()));
    }
    std::filesystem::last_write_time(dbPath, std::filesystem::file_time_type::clock::now() +
                                                 std::chrono::seconds(5), ec);
    Require(StarboardCtr::SyncCtrCflDatabaseFile(dbPath, list, 1U, &action) &&
                action == CflDatabaseSyncAction::Written,
            "a file changed behind the bridge is synced again");
    Require(readAll() == second, "resync restores the bridged slots");

    // Same content on disk but an unknown file time (touched): read, compare, no write.
    std::filesystem::last_write_time(dbPath, std::filesystem::file_time_type::clock::now() +
                                                 std::chrono::seconds(9), ec);
    Require(StarboardCtr::SyncCtrCflDatabaseFile(dbPath, list, 1U, &action) &&
                action == CflDatabaseSyncAction::UnchangedOnDisk,
            "a touched file with the same slots is compared and not rewritten");
    Require(StarboardCtr::SyncCtrCflDatabaseFile(dbPath, list, 1U, &action) &&
                action == CflDatabaseSyncAction::UnchangedCached,
            "the comparison refreshes the memo");

    // A truncated file is rebuilt.
    std::filesystem::resize_file(dbPath, 128U, ec);
    Require(StarboardCtr::SyncCtrCflDatabaseFile(dbPath, list, 1U, &action) &&
                action == CflDatabaseSyncAction::Written && readAll() == second,
            "a truncated database file is rebuilt");

    Require(!StarboardCtr::SyncCtrCflDatabaseFile(dbPath, {}, 0U, &action) &&
                action == CflDatabaseSyncAction::Failed,
            "no Miis: nothing is synced");
    std::filesystem::remove_all(tmpDir, ec);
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
    const uint64_t genBefore = StarboardCtr::MiiBridge::DatabaseWriteGeneration();
    StarboardCtr::CflDatabaseSyncAction syncAction = StarboardCtr::CflDatabaseSyncAction::Failed;
    Require(StarboardCtr::MiiBridge::SyncActiveDatabaseFile(dbPath, &syncAction) &&
                syncAction == StarboardCtr::CflDatabaseSyncAction::Written,
            "SyncActiveDatabaseFile writes CFL_DB.dat");
    Require(StarboardCtr::MiiBridge::DatabaseWriteGeneration() > genBefore,
            "SyncActiveDatabaseFile bumps DatabaseWriteGeneration on write");
    Require(std::filesystem::file_size(dbPath, ec) == StarboardCtr::kCflDatabaseFileSize,
            "written CFL_DB.dat has expected size");

    // Once synced in-process for the current selection, repeated SyncActiveDatabaseFile
    // calls must skip SD stat I/O completely (even if the backing file were removed).
    std::filesystem::remove(dbPath, ec);
    Require(!std::filesystem::exists(dbPath, ec), "removed CFL_DB.dat to verify zero-stat cache");
    const uint64_t genAfterFirst = StarboardCtr::MiiBridge::DatabaseWriteGeneration();
    Require(StarboardCtr::MiiBridge::SyncActiveDatabaseFile(dbPath, &syncAction) &&
                syncAction == StarboardCtr::CflDatabaseSyncAction::UnchangedCached &&
                !std::filesystem::exists(dbPath, ec) &&
                StarboardCtr::MiiBridge::DatabaseWriteGeneration() == genAfterFirst,
            "repeated SyncActiveDatabaseFile uses in-process memo without SD stats");

    // InvalidateDatabaseSyncCache forces a fresh sync to disk.
    StarboardCtr::MiiBridge::InvalidateDatabaseSyncCache(dbPath);
    Require(StarboardCtr::MiiBridge::SyncActiveDatabaseFile(dbPath, &syncAction) &&
                syncAction == StarboardCtr::CflDatabaseSyncAction::Written &&
                std::filesystem::exists(dbPath, ec) &&
                StarboardCtr::MiiBridge::DatabaseWriteGeneration() > genAfterFirst,
            "InvalidateDatabaseSyncCache forces re-sync to disk");

    // Selection change invalidates in-process memo and rewrites CFL_DB.dat with the new active Mii.
    const uint64_t genBeforeSelect = StarboardCtr::MiiBridge::DatabaseWriteGeneration();
    StarboardCtr::MiiBridge::SelectByIndex(0U);
    Require(StarboardCtr::MiiBridge::SyncActiveDatabaseFile(dbPath, &syncAction) &&
                syncAction == StarboardCtr::CflDatabaseSyncAction::Written &&
                StarboardCtr::MiiBridge::DatabaseWriteGeneration() > genBeforeSelect,
            "SelectByIndex invalidates in-process sync cache and rewrites CFL_DB.dat");
    {
        std::ifstream in(dbPath, std::ios::binary);
        std::vector<uint8_t> dbBytes((std::istreambuf_iterator<char>(in)),
                                     std::istreambuf_iterator<char>());
        const auto parsed = StarboardCtr::LoadMiisFromBytes(dbBytes, "file");
        Require(!parsed.empty() && parsed[0].DisplayName == "Captain",
                "rewritten CFL_DB.dat promotes newly selected Mii to slot 0");
    }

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

void TestDirectRttUnavailableWithoutMiiModel() {
    auto sam = MakeSampleSwitchMii("sam", 0x31U);
    StarboardCtr::MiiModelRenderer::SetArchiveDirectoryForTesting({});
    StarboardCtr::MiiBridge::ResetForTesting();
    const auto samCfsd = StarboardCtr::ConvertSwitchCharInfoToCtrMii(sam, 0U);
    StarboardCtr::StarboardMiiEntry eSam{"sam", "switch", "id_sam", samCfsd, sam};
    StarboardCtr::MiiBridge::SetEntriesForTesting({eSam}, 0U);

    std::vector<uint8_t> fakeSave(0x480CU, 0U);
    std::memcpy(fakeSave.data() + 0x2B90U, samCfsd.data(), samCfsd.size());
    StarboardCtr::MiiBridge::SyncSaveSlotMiisFromBytes(fakeSave);

    uint32_t outSize = 0U;
    uint64_t gen0 = 0ULL;
    std::vector<uint8_t> rgba0;
    Require(!StarboardCtr::MiiBridge::ResolveDirectRttPortrait(0x23502500U, 0U, 1U, 0ULL, &outSize, &gen0, &rgba0),
            "ResolveDirectRttPortrait returns false when MiiModel archive is absent");
    bool usedReal = true;
    Require(!StarboardCtr::MiiBridge::RenderEntryPortraitRgba8(eSam, 128U, rgba0, &usedReal) && !usedReal,
            "RenderEntryPortraitRgba8 returns false without 2D cartoon fallback when MiiModel archive is absent");

    StarboardCtr::MiiBridge::ResetForTesting();
}

uint16_t FloatToFp16(float f) {
    uint32_t bits = 0U;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16U) & 0x8000U;
    const int32_t exp = static_cast<int32_t>((bits >> 23U) & 0xFFU) - 127 + 15;
    const uint32_t mant = (bits >> 13U) & 0x03FFU;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00U);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10U) | mant);
}

uint32_t PackSnorm10_10_10_2(float x, float y, float z) {
    const auto enc = [](float v) -> uint32_t {
        int32_t iv = static_cast<int32_t>(std::lround(std::clamp(v, -1.0f, 1.0f) * 511.0f));
        return static_cast<uint32_t>(iv) & 0x3FFU;
    };
    return enc(x) | (enc(y) << 10U) | (enc(z) << 20U);
}

std::vector<uint8_t> ZlibStoreBytes(std::span<const uint8_t> src) {
    // Valid RFC 1950 zlib stream with RFC 1951 stored block(s) + Adler-32.
    std::vector<uint8_t> dst;
    dst.push_back(0x78U);
    dst.push_back(0x01U);
    size_t pos = 0U;
    uint32_t s1 = 1U;
    uint32_t s2 = 0U;
    for (uint8_t b : src) {
        s1 = (s1 + b) % 65521U;
        s2 = (s2 + s1) % 65521U;
    }
    do {
        const size_t chunk = std::min<size_t>(src.size() - pos, 65535U);
        const bool last = (pos + chunk == src.size());
        dst.push_back(last ? 0x01U : 0x00U);
        const uint16_t len = static_cast<uint16_t>(chunk);
        const uint16_t nlen = static_cast<uint16_t>(~len);
        dst.push_back(static_cast<uint8_t>(len & 0xFFU));
        dst.push_back(static_cast<uint8_t>(len >> 8U));
        dst.push_back(static_cast<uint8_t>(nlen & 0xFFU));
        dst.push_back(static_cast<uint8_t>(nlen >> 8U));
        dst.insert(dst.end(), src.begin() + static_cast<ptrdiff_t>(pos),
                   src.begin() + static_cast<ptrdiff_t>(pos + chunk));
        pos += chunk;
    } while (pos < src.size());
    const uint32_t adler = (s2 << 16U) | s1;
    dst.push_back(static_cast<uint8_t>((adler >> 24U) & 0xFFU));
    dst.push_back(static_cast<uint8_t>((adler >> 16U) & 0xFFU));
    dst.push_back(static_cast<uint8_t>((adler >> 8U) & 0xFFU));
    dst.push_back(static_cast<uint8_t>(adler & 0xFFU));
    return dst;
}

std::vector<uint8_t> BuildSyntheticQuadMeshBytes(float x0, float y0, float x1, float y1, float z) {
    // 4 vertices: pos (4*8=32B), normal (4*4=16B), uv (4*4=16B), indices (6*2=12B) = 76B
    std::vector<uint8_t> buf(76U, 0U);
    const float pos[4][3] = {
        {x0, y0, z}, {x1, y0, z}, {x1, y1, z}, {x0, y1, z}};
    const float uvs[4][2] = {
        {0.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}};
    for (int i = 0; i < 4; ++i) {
        const uint16_t hp[4] = {
            FloatToFp16(pos[i][0]), FloatToFp16(pos[i][1]), FloatToFp16(pos[i][2]), FloatToFp16(1.0f)};
        std::memcpy(buf.data() + i * 8U, hp, 8U);
        const uint32_t n = PackSnorm10_10_10_2(0.0f, 0.0f, 1.0f);
        std::memcpy(buf.data() + 32U + i * 4U, &n, 4U);
        const uint16_t hu[2] = {FloatToFp16(uvs[i][0]), FloatToFp16(uvs[i][1])};
        std::memcpy(buf.data() + 48U + i * 4U, hu, 4U);
    }
    const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
    std::memcpy(buf.data() + 64U, idx, 12U);
    return buf;
}

void TestReal3dMiiModelPipeline() {
    // 0. Verify RFC 1950/1951 inflater on BOTH fixed (BTYPE=1) and dynamic (BTYPE=2) Huffman streams.
    {
        // Real Python zlib.compress(b"Starboard MiiModel 3D! " * 16) (BTYPE=1 fixed Huffman + LZ77).
        static constexpr uint8_t kZlibFixed[] = {
            0x78, 0x9c, 0x0b, 0x2e, 0x49, 0x2c, 0x4a, 0xca, 0x4f, 0x2c, 0x4a, 0x51,
            0xf0, 0xcd, 0xcc, 0xf4, 0xcd, 0x4f, 0x49, 0xcd, 0x51, 0x30, 0x76, 0x51,
            0x54, 0x08, 0x1e, 0x15, 0xa6, 0x8d, 0x30, 0x00, 0x04, 0x87, 0x7a, 0xa1};
        std::vector<uint8_t> inflated;
        Require(StarboardCtr::InflateZlibOrDeflateBytes(kZlibFixed, 4096U, inflated),
                "InflateZlibOrDeflateBytes decodes real fixed-Huffman zlib stream");
        const std::string expected = [] {
            std::string s;
            for (int i = 0; i < 16; ++i) s += "Starboard MiiModel 3D! ";
            return s;
        }();
        Require(inflated.size() == expected.size() &&
                    std::memcmp(inflated.data(), expected.data(), expected.size()) == 0,
                "fixed-Huffman inflated payload matches original byte-for-byte");

        // Real Python zlib.compress(..., 9) (BTYPE=2 dynamic Huffman + LZ77).
        static constexpr uint8_t kZlibDynamic[] = {
            0x78, 0xda, 0xed, 0xcb, 0xc7, 0x11, 0x80, 0x30, 0x10, 0x43, 0xd1, 0x56, 0xb6, 0x04,
            0x72, 0x28, 0xc7, 0x99, 0x6c, 0x30, 0x36, 0xa9, 0x7a, 0x34, 0xdc, 0x28, 0x80, 0x1b,
            0xef, 0x28, 0xcd, 0xf7, 0x8d, 0xa2, 0x25, 0xb4, 0xa2, 0x27, 0xee, 0xec, 0x3e, 0x91,
            0xb6, 0x07, 0x75, 0x61, 0x9c, 0x57, 0xb2, 0x9b, 0x72, 0xe4, 0x71, 0x0f, 0xec, 0x3a,
            0x49, 0x5a, 0x43, 0x51, 0x9c, 0xa4, 0x59, 0x5e, 0x94, 0x55, 0xfd, 0xec, 0x7f, 0xf6,
            0xca, 0x18, 0x70, 0x10, 0x20, 0x41, 0x81, 0x06, 0x03, 0x0d, 0x7c, 0xfd, 0xdf, 0x7a,
            0x05, 0x9f, 0xe5};
        std::vector<uint8_t> inflatedDyn;
        Require(StarboardCtr::InflateZlibOrDeflateBytes(kZlibDynamic, 4096U, inflatedDyn),
                "InflateZlibOrDeflateBytes decodes real dynamic-Huffman zlib stream");
        const std::string expectedDyn = [] {
            std::string s;
            for (int i = 0; i < 6; ++i) s += "the quick brown fox jumps over the lazy dog 0123456789 ";
            for (int i = 0; i < 4; ++i) s += "aaaabbbbccccddddeeeeffffgggghhhh";
            return s;
        }();
        Require(inflatedDyn.size() == expectedDyn.size() &&
                    std::memcmp(inflatedDyn.data(), expectedDyn.data(), expectedDyn.size()) == 0,
                "dynamic-Huffman inflated payload matches original byte-for-byte");
    }

    // 1. Verify Tegra X1 block-linear block height & deswizzle round-trip.
    Require(StarboardCtr::TegraBlockHeightMip0(4U) == 1U, "bh(4) == 1");
    Require(StarboardCtr::TegraBlockHeightMip0(16U) == 2U, "bh(16) == 2");
    Require(StarboardCtr::TegraBlockHeightMip0(32U) == 4U, "bh(32) == 4");
    Require(StarboardCtr::TegraBlockHeightMip0(64U) == 8U, "bh(64) == 8");
    Require(StarboardCtr::TegraBlockHeightMip0(128U) == 16U, "bh(128) == 16");

    // Swizzle a 16x16 R8 block-linear surface (1 GOB = 512B, bh=1) and deswizzle back.
    std::vector<uint8_t> swizzled(1024U, 0U);
    for (uint32_t y = 0U; y < 16U; ++y) {
        for (uint32_t x = 0U; x < 16U; ++x) {
            const uint32_t gobAddr = (y / 8U) * 512U;
            const uint32_t gobOff = ((x % 64U) / 32U) * 256U + ((y % 8U) / 2U) * 64U +
                                    ((x % 32U) / 16U) * 32U + (y % 2U) * 16U + (x % 16U);
            swizzled[gobAddr + gobOff] = static_cast<uint8_t>((y << 4U) | x);
        }
    }
    std::vector<uint8_t> linear;
    Require(StarboardCtr::TegraDeswizzleBlockLinear(16U, 16U, 1U, swizzled, linear),
            "TegraDeswizzleBlockLinear succeeds on 16x16 R8");
    Require(linear.size() == 256U && linear[0] == 0x00U && linear[0x5AU] == 0x5AU &&
                linear[0xFFU] == 0xFFU,
            "TegraDeswizzleBlockLinear restores exact linear pixel order");

    // 2. Verify lossless 3DS CFSD -> SwitchCharInfoRaw colour mapping.
    const auto samRaw = MakeSampleSwitchMii("sam", 0x31U);
    const auto samCfsd = StarboardCtr::ConvertSwitchCharInfoToCtrMii(samRaw, 0U);
    const auto roundTrip = StarboardCtr::ConvertCtrMiiToSwitchCharInfo(samCfsd);
    Require(roundTrip.HairStyle == samRaw.HairStyle && roundTrip.EyeStyle == samRaw.EyeStyle &&
                roundTrip.EyebrowPosY == samRaw.EyebrowPosY &&
                roundTrip.FavouriteColour == samRaw.FavouriteColour &&
                roundTrip.GlassesStyle == samRaw.GlassesStyle,
            "ConvertCtrMiiToSwitchCharInfo preserves geometry & features");

    // 3. Synthesise a valid NFSR ShapeMid.dat + NFTR NXTextureMidSRGB.dat archive
    //    and exercise the full 3D software rasteriser + MiiBridge integration.
    const auto tmpDir = std::filesystem::temp_directory_path() / "starboard_miimodel_test_dir";
    std::error_code ec;
    std::filesystem::remove_all(tmpDir, ec);
    std::filesystem::create_directories(tmpDir, ec);

    // Header sizes: NFSR = 108 + (4+12+12+132*6+1+18+18)*88 + 132*72 + 12*36 = 85396 bytes.
    // NFTR = 0x2428 = 9256 bytes.
    constexpr size_t kShapeHdrSize = 108U + (4U + 12U + 12U + 132U * 6U + 1U + 18U + 18U) * 88U +
                                     132U * 72U + 12U * 36U;
    std::vector<uint8_t> shapeFile(kShapeHdrSize, 0U);
    std::memcpy(shapeFile.data(), "NFSR", 4U);

    auto appendShape = [&](size_t elemOffset, float x0, float y0, float x1, float y1, float z) {
        const auto meshRaw = BuildSyntheticQuadMeshBytes(x0, y0, x1, y1, z);
        const auto meshComp = ZlibStoreBytes(meshRaw);
        const uint32_t fileOff = static_cast<uint32_t>(shapeFile.size());
        shapeFile.insert(shapeFile.end(), meshComp.begin(), meshComp.end());

        auto putU32 = [&](size_t off, uint32_t v) { std::memcpy(shapeFile.data() + off, &v, 4U); };
        putU32(elemOffset + 0U, fileOff);
        putU32(elemOffset + 4U, static_cast<uint32_t>(meshRaw.size()));
        putU32(elemOffset + 8U, static_cast<uint32_t>(meshComp.size()));
        shapeFile[elemOffset + 12U] = 6U; // Z_DEFAULT_COMPRESSION
        // AttrOffset: pos=0, nrm=32, uv=48
        putU32(elemOffset + 16U + 0U, 0U);
        putU32(elemOffset + 16U + 4U, 32U);
        putU32(elemOffset + 16U + 8U, 48U);
        // AttrSize: pos=32, nrm=16, uv=16
        putU32(elemOffset + 36U + 0U, 32U);
        putU32(elemOffset + 36U + 4U, 16U);
        putU32(elemOffset + 36U + 8U, 16U);
        // IndexOffset=64, IndexSize=12
        putU32(elemOffset + 56U, 64U);
        putU32(elemOffset + 60U, 12U);
    };

    // FaceLine[2] (samRaw.FaceShape == 2), Mask[2], HairNormal[41] (samRaw.HairStyle == 41).
    const size_t faceLineBase = 108U + 4U * 88U;
    const size_t maskBase = faceLineBase + 12U * 88U;
    const size_t hairNormalBase = maskBase + 12U * 88U + (132U * 4U) * 88U;
    appendShape(faceLineBase + 2U * 88U, -26.0f, -20.0f, 26.0f, 36.0f, 0.0f);
    appendShape(maskBase + 2U * 88U, -24.0f, -18.0f, 24.0f, 34.0f, 2.0f);
    appendShape(hairNormalBase + 41U * 88U, -30.0f, 16.0f, 30.0f, 44.0f, 4.0f);

    {
        std::ofstream out(tmpDir / "ShapeMid.dat", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(shapeFile.data()),
                  static_cast<std::streamsize>(shapeFile.size()));
    }

    constexpr size_t kTexHdrSize = 0x2428U;
    std::vector<uint8_t> texFile(kTexHdrSize, 0U);
    std::memcpy(texFile.data(), "NFTR", 4U);
    // Add a linear RGBA8 eye texture (16x16, blue iris B=255, A=255) at Eye[5].
    {
        std::vector<uint8_t> eyeRaw(16U * 16U * 4U, 0U);
        for (size_t i = 0U; i < 16U * 16U; ++i) {
            eyeRaw[i * 4U + 2U] = 255U; // iris channel B
            eyeRaw[i * 4U + 3U] = 255U; // alpha
        }
        const auto eyeComp = ZlibStoreBytes(eyeRaw);
        const uint32_t fileOff = static_cast<uint32_t>(texFile.size());
        texFile.insert(texFile.end(), eyeComp.begin(), eyeComp.end());

        // NFTR layout: 100B header + Hat[132]*28 + Eye[5]*28.
        const size_t eyeElemOff = 100U + 132U * 28U + 5U * 28U;
        auto putU32 = [&](size_t off, uint32_t v) { std::memcpy(texFile.data() + off, &v, 4U); };
        auto putU16 = [&](size_t off, uint16_t v) { std::memcpy(texFile.data() + off, &v, 2U); };
        putU32(eyeElemOff + 0U, fileOff);
        putU32(eyeElemOff + 4U, static_cast<uint32_t>(eyeRaw.size()));
        putU32(eyeElemOff + 8U, static_cast<uint32_t>(eyeComp.size()));
        texFile[eyeElemOff + 12U] = 6U;
        putU16(eyeElemOff + 20U, 16U); // width
        putU16(eyeElemOff + 22U, 16U); // height
        texFile[eyeElemOff + 24U] = 2U; // RGBA8
        texFile[eyeElemOff + 25U] = 1U; // mipCount
        texFile[eyeElemOff + 26U] = 1U; // Linear tile_mode
    }
    {
        std::ofstream out(tmpDir / "NXTextureMidSRGB.dat", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(texFile.data()),
                  static_cast<std::streamsize>(texFile.size()));
    }

    StarboardCtr::MiiModelRenderer::SetArchiveDirectoryForTesting(tmpDir);
    Require(StarboardCtr::MiiModelRenderer::IsAvailable(),
            "MiiModelRenderer detects synthetic NFSR + NFTR archive");

    StarboardCtr::StarboardMiiEntry entryA{"sam", "switch", "id_a", samCfsd, samRaw};
    auto rawB = MakeSampleSwitchMii("dean", 0x77U);
    rawB.FaceShape = 2U;
    rawB.HairStyle = 41U;
    rawB.EyeStyle = 5U;
    rawB.HairColour = 7U; // blonde
    rawB.FavouriteColour = 5U; // blue shirt
    StarboardCtr::StarboardMiiEntry entryB{
        "dean", "switch", "id_b", StarboardCtr::ConvertSwitchCharInfoToCtrMii(rawB, 1U), rawB};

    std::vector<uint8_t> pxA, pxB;
    bool realA = false, realB = false;
    Require(StarboardCtr::MiiBridge::RenderEntryPortraitRgba8(entryA, 128U, pxA, &realA) && realA,
            "MiiBridge renders entryA via real 3D MiiModel pipeline");
    Require(StarboardCtr::MiiBridge::RenderEntryPortraitRgba8(entryB, 128U, pxB, &realB) && realB,
            "MiiBridge renders entryB via real 3D MiiModel pipeline");
    Require(pxA.size() == 128U * 128U * 4U && pxA[3] == 0U,
            "3D MiiModel portrait has transparent corner background");
    Require(pxA[(64U * 128U + 64U) * 4U + 3U] == 255U,
            "3D MiiModel portrait renders opaque face centre");
    Require(pxA != pxB, "distinct hair/shirt colours produce distinct 3D MiiModel renders");

    // Also verify GameData.bin save-slot parsing, background portrait pre-warm,
    // caching, and instant selector override on real 3D MiiModel.
    StarboardCtr::MiiBridge::ResetForTesting();
    StarboardCtr::MiiBridge::SetEntriesForTesting({entryA, entryB}, 0U);
    std::vector<uint8_t> fakeSave(0x480CU, 0U);
    std::memcpy(fakeSave.data() + 0x2B90U, entryA.Cfsd.data(), entryA.Cfsd.size());
    std::memcpy(fakeSave.data() + 0x2B90U + 0x0983U, entryB.Cfsd.data(), entryB.Cfsd.size());
    StarboardCtr::MiiBridge::SyncSaveSlotMiisFromBytes(fakeSave);
    StarboardCtr::MiiBridge::WaitForPortraitPrewarmForTesting();
    Require(StarboardCtr::MiiBridge::CachedPortraitCountForTesting() == 2U,
            "SyncSaveSlotMiisFromBytes pre-warms distinct save-slot 3D portraits asynchronously");

    uint32_t outSize = 0U;
    uint64_t gen0 = 0ULL;
    std::vector<uint8_t> rgba0;
    Require(StarboardCtr::MiiBridge::ResolveDirectRttPortrait(0x23502500U, 0U, 1U, 0ULL, &outSize, &gen0, &rgba0),
            "slot 0 resolves 3D MiiModel portrait from GameData.bin");
    Require(outSize == 128U && gen0 != 0ULL && rgba0.size() == 128U * 128U * 4U,
            "slot 0 returns 128x128 RGBA8 pixels");

    std::vector<uint8_t> rgbaCached;
    uint64_t genCached = 0ULL;
    Require(StarboardCtr::MiiBridge::ResolveDirectRttPortrait(0x23502500U, 0U, 1U, gen0, &outSize, &genCached, &rgbaCached),
            "cached slot 0 lookup succeeds");
    Require(genCached == gen0 && rgbaCached.empty(),
            "cached generation skips redundant pixel copy");

    StarboardCtr::MiiBridge::NoteSelectorMiiChosen(entryB.Cfsd);
    uint64_t gen1 = 0ULL;
    std::vector<uint8_t> rgba1;
    Require(StarboardCtr::MiiBridge::ResolveDirectRttPortrait(0x23502500U, 0U, 2U, gen0, &outSize, &gen1, &rgba1),
            "slot 0 resolves newly chosen selector Mii on writeSerial bump");
    Require(gen1 != gen0 && rgba1.size() == 128U * 128U * 4U && rgba1 != rgba0,
            "selecting entryB changes 3D portrait generation and pixels immediately");

    StarboardCtr::MiiModelRenderer::SetArchiveDirectoryForTesting({});
    StarboardCtr::MiiBridge::ResetForTesting();
    std::filesystem::remove_all(tmpDir, ec);
}

} // namespace

int main() {
    TestSwitchCharInfoConversion();
    TestCflDatabaseSyncAndRoundTrip();
    TestCflDatabaseFileSyncSkipsUnchangedWrites();
    TestDirectoryLoadingAndHostIntegration();
    TestCharInfoStableIdAndDeduplication();
    TestDirectRttUnavailableWithoutMiiModel();
    TestReal3dMiiModelPipeline();
    if (gFailures == 0) {
        std::printf("starboard_mii_bridge_tests: all passed\n");
    }
    return gFailures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
