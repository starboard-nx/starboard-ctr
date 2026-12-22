#pragma once

#include "sm3dl_native_a32_process.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace Sm3dlNativeGame {

struct NativeA32ProcessImageSegment {
    std::string Name;
    uint32_t Address = 0;
    size_t MappedSize = 0;
    size_t DeclaredCodeSize = 0;
    size_t FileOffset = 0;
    size_t FileSize = 0;
    bool Writable = false;
    bool Executable = false;
};

struct NativeA32ProcessSystemRegion {
    std::string Name;
    uint32_t Address = 0;
    size_t MappedSize = 0;
    bool Writable = false;
    bool Executable = false;
    std::vector<uint8_t> InitialBytes;
};

struct NativeA32ProcessImageManifest {
    std::filesystem::path ManifestPath;
    std::filesystem::path CodeBinPath;
    std::string CodeBinSha256;
    size_t CodeBinSize = 0;
    std::filesystem::path RomFsImagePath;
    uint64_t RomFsImageFileSize = 0;
    uint64_t RomFsImageOffset = 0;
    uint64_t RomFsImageSize = 0;
    // Optional (source.exefs_directory): ExeFS icon/banner/logo sections for
    // the SelfNCCH archive. Absent in the SM3DL manifests.
    std::filesystem::path ExeFsDirectory;
    std::string ProcessName;
    // ExHeader program id (0x200); absent in the old SM3DL manifests.
    // Selects the title profile (ctr_title_profile.h).
    std::optional<uint64_t> TitleId;
    uint32_t EntryAddress = 0;
    uint32_t PageSize = 0;
    std::vector<NativeA32ProcessImageSegment> Segments;
    std::vector<NativeA32ProcessSystemRegion> SystemRegions;
    std::array<uint64_t, 10> ResourceLimitValues{};
    std::array<uint64_t, 10> ResourceCurrentValues{};
    uint32_t LinearHeapBaseAddress = 0;
    size_t LinearHeapSize = 0;
    uint32_t HeapBaseAddress = 0;
    size_t HeapSize = 0;
    NativeA32PrimaryThreadConfig PrimaryThread;
};

std::optional<NativeA32ProcessImageManifest>
LoadNativeA32ProcessImageManifest(const std::filesystem::path& path,
                                  std::string* error = nullptr);

std::optional<NativeA32ProcessImageManifest>
LoadNativeA32ProcessImageManifest(std::span<const uint8_t> encodedManifest,
                                  std::string* error = nullptr);

// Expands a loaded manifest's application FCRAM allocation (LinearHeapSize,
// ResourceLimitValues[1], and ConfigMem AppMemAlloc at 0x1FF80040) up to
// minAppMemoryBytes (page-aligned, capped at 112 MiB so 0x1B000000 stays free
// for the shared font). Returns true if any manifest field was raised.
bool ApplyMinAppMemoryBytes(NativeA32ProcessImageManifest& manifest,
                            uint32_t minAppMemoryBytes) noexcept;

bool MountNativeA32ProcessImage(
    NativeA32Process& process, const NativeA32ProcessImageManifest& manifest,
    const std::filesystem::path& codeBinOverride = {},
    std::string* error = nullptr);

bool MountNativeA32ProcessImage(NativeA32Process& process,
                                const NativeA32ProcessImageManifest& manifest,
                                std::span<const uint8_t> codeBin,
                                std::string* error = nullptr);

} // namespace Sm3dlNativeGame
