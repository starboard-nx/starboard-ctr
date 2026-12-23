#pragma once

// Shared Nintendo Switch -> 3DS Mii bridge for starboard-ctr.
//
// Bridges Switch's local offline Mii database (`mii:u`), optional user-supplied
// `.charinfo` / `.cfsd` / `.ffsd` files in `sdmc:/switch/starboard/miis/`, and
// Switch's built-in Mii Editor LibraryApplet (`mii_la`) directly into 3DS Mii
// services (`frd:u GetMyMii`, `APT MiiSelector`, and SharedExtSaveData
// `0xF000000B/CFL_DB.dat`).

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace StarboardCtr {

constexpr size_t kCtrMiiCoreSize = 0x5CU;       // 92 bytes (MiiData / CFLiMiiDataOfficial)
constexpr size_t kCtrMiiStoreSize = 0x60U;      // 96 bytes (CFLStoreData: 92 + 2 pad + 2 BE CRC16)
constexpr size_t kSwitchCharInfoSize = 0x58U;   // 88 bytes (libnx MiiCharInfo)
constexpr size_t kCflDatabaseFileSize = 0x4BD20U; // 310,560 bytes (CFL_DB.dat)
constexpr size_t kCflDatabaseOwnedSlots = 100U;

// Exact 88-byte binary layout of Horizon OS `nn::mii::CharInfo` (`libnx MiiCharInfo`).
struct SwitchCharInfoRaw {
    std::array<uint8_t, 16> CreateId{};
    std::array<uint16_t, 11> Name{};
    uint8_t FontRegion = 0U;
    uint8_t FavouriteColour = 0U;
    uint8_t Gender = 0U;
    uint8_t Height = 64U;
    uint8_t Build = 64U;
    uint8_t Type = 0U;
    uint8_t RegionMove = 0U;
    uint8_t FaceShape = 0U;
    uint8_t FaceColour = 0U;
    uint8_t Wrinkles = 0U;
    uint8_t Makeup = 0U;
    uint8_t HairStyle = 33U;
    uint8_t HairColour = 1U;
    uint8_t HairFlip = 0U;
    uint8_t EyeStyle = 2U;
    uint8_t EyeColour = 0U;
    uint8_t EyeSize = 4U;
    uint8_t EyeAspect = 3U;
    uint8_t EyeAngle = 4U;
    uint8_t EyePosX = 2U;
    uint8_t EyePosY = 12U;
    uint8_t EyebrowStyle = 6U;
    uint8_t EyebrowColour = 1U;
    uint8_t EyebrowSize = 4U;
    uint8_t EyebrowAspect = 3U;
    uint8_t EyebrowAngle = 6U;
    uint8_t EyebrowPosX = 2U;
    uint8_t EyebrowPosY = 10U; // Switch CharInfo stores [3..18] (same as 3DS)
    uint8_t NoseStyle = 1U;
    uint8_t NoseSize = 4U;
    uint8_t NosePosY = 9U;
    uint8_t MouthStyle = 23U;
    uint8_t MouthColour = 19U;
    uint8_t MouthSize = 4U;
    uint8_t MouthAspect = 3U;
    uint8_t MouthPosY = 13U;
    uint8_t FacialHairColour = 1U;
    uint8_t BeardStyle = 0U;
    uint8_t MustacheStyle = 0U;
    uint8_t MustacheSize = 4U;
    uint8_t MustachePosY = 10U;
    uint8_t GlassesStyle = 0U;
    uint8_t GlassesColour = 8U;
    uint8_t GlassesSize = 4U;
    uint8_t GlassesPosY = 10U;
    uint8_t HasMole = 0U;
    uint8_t MoleSize = 4U;
    uint8_t MolePosX = 2U;
    uint8_t MolePosY = 20U;
    uint8_t Padding = 0U;
};
static_assert(sizeof(SwitchCharInfoRaw) == kSwitchCharInfoSize);

struct StarboardMiiEntry {
    std::string DisplayName;
    std::string SourceTag; // "switch", "file", "default"
    std::string StableId;  // Deterministic hex ID persisted in config/mii
    std::array<uint8_t, kCtrMiiStoreSize> Cfsd{};
    std::optional<SwitchCharInfoRaw> SwitchInfo;
};

// CRC-16/XMODEM (poly 0x1021, init 0, no reflection) used by 3DS Mii & CFL_DB.dat.
[[nodiscard]] uint16_t ComputeCtrMiiCrc16(const uint8_t* data, size_t size) noexcept;

// Checks length == 96, version == 3, and big-endian CRC-16 at +0x5E..+0x5F.
[[nodiscard]] bool ValidateCtrMiiStoreData(std::span<const uint8_t> bytes) noexcept;

// Converts a Switch `MiiCharInfo` into a valid 96-byte 3DS `CFLStoreData`
// (mapping Switch's 100-colour palette to the nearest 3DS Ver3 indices).
[[nodiscard]] std::array<uint8_t, kCtrMiiStoreSize> ConvertSwitchCharInfoToCtrMii(
    const SwitchCharInfoRaw& info,
    uint8_t slotIndex = 0U) noexcept;

// Extracts UTF-8 display name from a 92/96-byte 3DS Mii block.
[[nodiscard]] std::string ExtractCtrMiiNameUtf8(std::span<const uint8_t> miiBytes);

// Parses raw bytes from `.charinfo` (88 B), `.cfsd`/`.ffsd` (96 B), raw MiiData
// (92 B), or a `CFL_DB.dat` ("CFOG") archive into one or more entries.
[[nodiscard]] std::vector<StarboardMiiEntry> LoadMiisFromBytes(
    std::span<const uint8_t> bytes,
    std::string_view sourceTag = "file",
    std::string_view fallbackName = {});

// Scans a directory for `.charinfo`, `.cfsd`, `.ffsd`, `.mii`, `.bin`, `.dat`.
[[nodiscard]] std::vector<StarboardMiiEntry> LoadMiisFromDirectory(
    const std::filesystem::path& directory);

// Initialises or updates a 310,560-byte `CFL_DB.dat` buffer with the supplied
// Miis (placing `miis[activeIndex]` at slot 0 and updating the official section
// big-endian CRC-16 at 0xC81E..0xC81F while preserving `CFHE`/`CFRA`).
[[nodiscard]] bool SyncCtrCflDatabaseBytes(
    std::vector<uint8_t>& dbBytes,
    std::span<const StarboardMiiEntry> miis,
    size_t activeIndex) noexcept;

// What a `SyncCtrCflDatabaseFile` call did with the file.
enum class CflDatabaseSyncAction : uint8_t {
    Failed,          // nothing usable was written
    Written,         // the file was created or its slots changed: rewritten
    UnchangedOnDisk, // the file was read and already held these Miis: not written
    UnchangedCached, // same Miis as the last sync of this untouched file: not read
};

// Reads (or creates) `cflDbPath`, syncs slots with `miis`, and writes back
// only when the file does not hold them yet. The game opens this file every
// time it shows Miis, so a sync that changes nothing must not touch the disk:
// rewriting 310 KB on an SD card stalls the game thread for several frames.
[[nodiscard]] bool SyncCtrCflDatabaseFile(
    const std::filesystem::path& cflDbPath,
    std::span<const StarboardMiiEntry> miis,
    size_t activeIndex,
    CflDatabaseSyncAction* outAction = nullptr);

namespace MiiBridge {

// Refreshes the runtime Mii list from Switch `mii:u` (on console), optional
// `sdmc:/switch/starboard/miis/` (or `STARBOARD_MII_DIR` on desktop), and
// persisted selection (`config/mii` / `SM3DL_MII`).
void Refresh();

// True if at least one real Switch Mii or user-supplied Mii file was loaded
// (false when only the built-in fallback Mii is present).
[[nodiscard]] bool HasBridgeMiis() noexcept;

// Snapshot of all discovered Miis (always contains at least 1 entry after Refresh,
// or empty before Refresh if no Switch/file Miis exist).
[[nodiscard]] std::vector<StarboardMiiEntry> Entries();

[[nodiscard]] size_t ActiveIndex() noexcept;
[[nodiscard]] std::string ActiveStableId();
void SelectByIndex(size_t index);
void SelectByStableId(std::string_view stableId);

// Returns the active 96-byte ChecksummedMiiData if bridge Miis are loaded, or
// nullopt to let callers fall back to CtrStandardMiiData().
[[nodiscard]] std::optional<std::array<uint8_t, kCtrMiiStoreSize>> ActiveMiiStoreData();

// Syncs an on-disk `CFL_DB.dat` path with all currently loaded bridge Miis
// (no-op returning false if `HasBridgeMiis()` is false). Also remembers the
// path so later selection/editor updates can re-sync automatically. Once synced
// in-process for the current Mii selection, repeated calls skip disk stat I/O
// until MiiBridge state changes or `InvalidateDatabaseSyncCache` is called.
[[nodiscard]] bool SyncActiveDatabaseFile(const std::filesystem::path& cflDbPath,
                                          CflDatabaseSyncAction* outAction = nullptr);
void SetDatabasePath(const std::filesystem::path& cflDbPath);
[[nodiscard]] bool SyncKnownDatabaseFile();
// Monotonic generation incremented whenever `CFL_DB.dat` is rewritten by the
// bridge so in-RAM extdata caches can invalidate immediately.
[[nodiscard]] uint64_t DatabaseWriteGeneration() noexcept;
// Clears in-process sync memos for `cflDbPath` (or all paths when empty),
// e.g. when the guest writes, resizes, deletes, or renames `CFL_DB.dat`.
void InvalidateDatabaseSyncCache(const std::filesystem::path& cflDbPath = {});

// Launches Nintendo Switch's built-in Mii Editor LibraryApplet (`miiLaShowMiiEdit`)
// and refreshes the Mii list upon return. Returns false on non-Switch hosts or if
// the applet could not be launched.
[[nodiscard]] bool LaunchSwitchMiiEditor();

// Tracks per-save-slot Miis parsed from SM3DL GameData.bin (slots 0..2 at
// 0x2B90 + slot * 0x983, CRC-16 verified) and recent MiiSelector choices so
// in-game 64x64 Mii portrait render targets can display clean-room rendered
// Mii faces instead of the open-source archive's red-slash placeholder.
void SyncSaveSlotMiisFromBytes(std::span<const uint8_t> gameDataBytes);
void SyncSaveSlotMiisFromFile(const std::filesystem::path& gameDataPath);
void NoteSelectorMiiChosen(const std::array<uint8_t, kCtrMiiStoreSize>& cfsd);
[[nodiscard]] bool ResolveDirectRttPortrait(uint32_t colorAddress,
                                            uint32_t sortedSlotIndex,
                                            uint64_t writeSerial,
                                            uint64_t cachedGeneration,
                                            uint32_t* outSize,
                                            uint64_t* outGeneration,
                                            std::vector<uint8_t>* outRgba8);

// Renders (and caches) a 128x128 RGBA8 portrait for a Mii Picker entry using
// Switch's 3D MiiModel archive when available (transparent background A=0).
// Returns false if neither MiiModel nor fallback could render.
[[nodiscard]] bool RenderEntryPortraitRgba8(const StarboardMiiEntry& entry,
                                            uint32_t size,
                                            std::vector<uint8_t>& outRgba8,
                                            bool* outUsedRealMiiModel = nullptr);

// Pre-renders cached save-slot 3D Mii portraits on a low-priority background
// worker so opening Save File Select hits the portrait cache with zero hitch.
void PrewarmSaveSlotPortraitsAsync();
void WaitForPortraitPrewarmForTesting();
[[nodiscard]] size_t CachedPortraitCountForTesting() noexcept;

// Test helper: override loaded entries directly without touching Switch services.
void SetEntriesForTesting(std::vector<StarboardMiiEntry> entries, size_t activeIndex = 0U);
void ResetForTesting();

} // namespace MiiBridge

} // namespace StarboardCtr

namespace Sm3dlNativeGame {

struct CtrMiiSelectorRequest {
    bool EnableCancelButton = true;
    bool EnableGuestMii = false;
    std::string Title;
    uint32_t InitialIndex = 0U;
};

} // namespace Sm3dlNativeGame
