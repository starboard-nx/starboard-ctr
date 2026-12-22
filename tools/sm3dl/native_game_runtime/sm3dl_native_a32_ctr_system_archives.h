#pragma once

// System data archives that any 3DS title can open (shared
// font, Mii resources, country list, NG word), served without
// console files: they are the open source replacements that Citra/Azahar
// embed (tools/sm3dl/third_party/ctr_open_source_archives). Each one is the
// RomFS of an NCCH with only IVFC level 3, as FS delivers it to the title.
//
// The font relocation for APT:GetSharedFont follows
// src/core/hle/service/apt/bcfnt/bcfnt.cpp from Azahar (GPL-2.0-or-later).

#include "sm3dl_native_a32_ctr_host.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace Sm3dlNativeGame {

// NCCH/SystemData archive of fs:USER (OpenFileDirectly/OpenArchive).
constexpr uint32_t kCtrNcchArchiveId = 0x2345678AU;
// Categories (high id) and titles (low id), https://3dbrew.org/wiki/Title_list.
constexpr uint32_t kCtrSharedDataTitleHigh = 0x0004009BU;
constexpr uint32_t kCtrSystemDataTitleHigh = 0x000400DBU;
constexpr uint32_t kCtrMiiDataTitleLow = 0x00010202U;
constexpr uint32_t kCtrRegionManifestTitleLow = 0x00010402U;
constexpr uint32_t kCtrNgWordListTitleLow = 0x00010302U;
constexpr uint32_t kCtrSharedFontTitleLow = 0x00014002U;     // JPN/EUR/USA
constexpr uint32_t kCtrSharedFontChnTitleLow = 0x00014102U;
constexpr uint32_t kCtrSharedFontKorTitleLow = 0x00014202U;
constexpr uint32_t kCtrSharedFontTwnTitleLow = 0x00014302U;

// APT:GetSharedFont. The block has the console's size (3272 KB); the font is
// at +0x80, after a header {status=2, region, decompressed size},
// with the signature changed from CFNT to CFNU and the pointers relocated to the
// returned address (the old linear heap one, as on the console and in Azahar).
constexpr uint32_t kCtrSharedFontMemorySize = 0x332000U;
constexpr uint32_t kCtrSharedFontHeaderSize = 0x80U;
constexpr uint32_t kCtrSharedFontAddress = 0x18000000U;
// Alternate shared font address used when a title expands its linear heap
// beyond 64 MiB (0x18000000): remains inside the 128 MiB FCRAM linear window
// (0x14000000..0x1C000000) so osConvertVirtToPhys and PICA address it normally.
constexpr uint32_t kCtrExpandedSharedFontAddress = 0x1B000000U;
constexpr uint32_t kAptGetSharedFontRequest = 0x00440000U;
constexpr uint32_t kAptGetSharedFontResponse = 0x00440082U;

// File session type (same semantics as "client_session:file:romfs",
// but over the embedded bytes) and the FilePath that identifies the title; the
// savestate stores that path and reopens the same replacement.
inline constexpr std::string_view kCtrSystemArchiveFileType = "client_session:file:system_archive";
std::string CtrSystemArchiveFilePath(uint64_t titleId);  // "system_archive/<id hex>"
std::optional<uint64_t> ParseCtrSystemArchiveFilePath(std::string_view path);

struct CtrSystemArchive {
    uint64_t TitleId = 0;
    std::string_view Name;  // "shared_font", "mii", ...
    std::span<const uint8_t> RomFs;
    // CHN/KOR/TWN receive the JPN/EUR/USA font (without the region's ideographs).
    bool Substitute = false;
};

// Replacement for a system data archive by title id, or nullopt.
std::optional<CtrSystemArchive> FindCtrSystemArchive(uint64_t titleId);

// File in the root folder of a level 3 RomFS (no subfolders).
std::optional<std::span<const uint8_t>> FindCtrRomFsRootFile(
    std::span<const uint8_t> romfs, std::u16string_view name);

// LZ11 (header 0x11 + 24-bit size), like the .bcfnt.lz files.
bool DecompressCtrLz11(std::span<const uint8_t> input, std::vector<uint8_t>* output);

// Relocates FINF/CMAP/CWDH/TGLP of a font in memory[0x80...] so that the
// pointers are valid with the block mapped at targetAddress.
bool RelocateCtrSharedFont(std::span<uint8_t> memory, uint32_t targetAddress);

// Whole content of the shared font memory block.
bool BuildCtrSharedFontMemory(uint32_t targetAddress, std::vector<uint8_t>* memory);

// Read-only file over embedded bytes (RomFS of the replacements).
class NativeA32CtrMemoryFile final : public NativeA32CtrFile {
  public:
    explicit NativeA32CtrMemoryFile(std::span<const uint8_t> bytes) : mBytes(bytes) {}
    bool Read(uint64_t offset, std::span<uint8_t> destination, uint32_t* returnedSize) override;
    bool Write(uint64_t, std::span<const uint8_t>, uint32_t* writtenSize) override {
        if (writtenSize) *writtenSize = 0U;
        return false;
    }
    bool Resize(uint64_t) override { return false; }
    uint64_t Size() const noexcept override { return mBytes.size(); }

  private:
    std::span<const uint8_t> mBytes;
};

// Same read-only file, owning the bytes (ExeFS sections of the title).
class NativeA32CtrOwnedMemoryFile final : public NativeA32CtrFile {
  public:
    explicit NativeA32CtrOwnedMemoryFile(std::vector<uint8_t> bytes)
        : mBytes(std::move(bytes)), mView(mBytes) {}
    bool Read(uint64_t offset, std::span<uint8_t> destination, uint32_t* returnedSize) override {
        return mView.Read(offset, destination, returnedSize);
    }
    bool Write(uint64_t offset, std::span<const uint8_t> data, uint32_t* writtenSize) override {
        return mView.Write(offset, data, writtenSize);
    }
    bool Resize(uint64_t) override { return false; }
    uint64_t Size() const noexcept override { return mBytes.size(); }

  private:
    std::vector<uint8_t> mBytes;
    NativeA32CtrMemoryFile mView;
};

} // namespace Sm3dlNativeGame
