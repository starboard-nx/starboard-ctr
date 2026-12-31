#include "ctr_layered_romfs.h"
#include "sm3dl_native_a32_ctr_host_internal.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <system_error>
#include <unordered_set>
#include <utility>

#include <nlohmann/json.hpp>

#if defined(__SWITCH__)
#include <switch.h>
#endif

namespace Sm3dlNativeGame {
namespace {

constexpr uint32_t kInvalidRomFsOffset = 0xFFFFFFFFU;
constexpr uint32_t kRomFsLevel3HeaderSize = 0x28U;
constexpr uint32_t kRomFsDirEntryFixedSize = 24U;
constexpr uint32_t kRomFsFileEntryFixedSize = 32U;
constexpr uint64_t kMaxRomFsMetadataTableBytes = 32ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMaxPatchBufferBytes = 256ULL * 1024ULL * 1024ULL;
constexpr uint64_t kFnv1a64Basis = 14695981039346656037ULL;
constexpr uint64_t kFnv1a64Prime = 1099511628211ULL;

void SetError(std::string* error, std::string_view message) {
    if (error != nullptr) {
        error->assign(message.data(), message.size());
    }
}

bool Has(std::span<const uint8_t> bytes, size_t at, size_t count) noexcept {
    return at <= bytes.size() && count <= bytes.size() - at;
}

uint16_t Le16(std::span<const uint8_t> bytes, size_t at) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(bytes[at]) |
                                 (static_cast<uint16_t>(bytes[at + 1U]) << 8U));
}

uint32_t Le32(std::span<const uint8_t> bytes, size_t at) noexcept {
    return static_cast<uint32_t>(bytes[at]) |
           (static_cast<uint32_t>(bytes[at + 1U]) << 8U) |
           (static_cast<uint32_t>(bytes[at + 2U]) << 16U) |
           (static_cast<uint32_t>(bytes[at + 3U]) << 24U);
}

uint64_t Le64(std::span<const uint8_t> bytes, size_t at) noexcept {
    return static_cast<uint64_t>(Le32(bytes, at)) |
           (static_cast<uint64_t>(Le32(bytes, at + 4U)) << 32U);
}

uint16_t Be16(std::span<const uint8_t> bytes, size_t at) noexcept {
    return static_cast<uint16_t>((static_cast<uint16_t>(bytes[at]) << 8U) |
                                 static_cast<uint16_t>(bytes[at + 1U]));
}

uint32_t Be24(std::span<const uint8_t> bytes, size_t at) noexcept {
    return (static_cast<uint32_t>(bytes[at]) << 16U) |
           (static_cast<uint32_t>(bytes[at + 1U]) << 8U) |
           static_cast<uint32_t>(bytes[at + 2U]);
}

uint32_t Be32(std::span<const uint8_t> bytes, size_t at) noexcept {
    return (static_cast<uint32_t>(bytes[at]) << 24U) |
           (static_cast<uint32_t>(bytes[at + 1U]) << 16U) |
           (static_cast<uint32_t>(bytes[at + 2U]) << 8U) |
           static_cast<uint32_t>(bytes[at + 3U]);
}

void PushLe16(std::vector<uint8_t>& out, uint16_t value) {
    out.push_back(static_cast<uint8_t>(value & 0xFFU));
    out.push_back(static_cast<uint8_t>((value >> 8U) & 0xFFU));
}

void PushLe32(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value & 0xFFU));
    out.push_back(static_cast<uint8_t>((value >> 8U) & 0xFFU));
    out.push_back(static_cast<uint8_t>((value >> 16U) & 0xFFU));
    out.push_back(static_cast<uint8_t>((value >> 24U) & 0xFFU));
}

void PushLe64(std::vector<uint8_t>& out, uint64_t value) {
    PushLe32(out, static_cast<uint32_t>(value & 0xFFFFFFFFULL));
    PushLe32(out, static_cast<uint32_t>((value >> 32U) & 0xFFFFFFFFULL));
}

void PushUtf16NamePadded4(std::vector<uint8_t>& out, std::u16string_view name) {
    for (const char16_t ch : name) {
        PushLe16(out, static_cast<uint16_t>(ch));
    }
    while ((out.size() & 3U) != 0U) {
        out.push_back(0U);
    }
}

uint64_t AlignUp64(uint64_t value, uint64_t alignment) noexcept {
    return (value + alignment - 1ULL) & ~(alignment - 1ULL);
}

constexpr std::array<uint32_t, 256> MakeCrc32Table() noexcept {
    std::array<uint32_t, 256> table{};
    for (uint32_t i = 0U; i < 256U; ++i) {
        uint32_t c = i;
        for (int bit = 0; bit < 8; ++bit) {
            c = (c & 1U) != 0U ? (0xEDB88320U ^ (c >> 1U)) : (c >> 1U);
        }
        table[i] = c;
    }
    return table;
}

constexpr std::array<uint32_t, 256> kCrc32Table = MakeCrc32Table();

struct Fnv1a64Hasher {
    uint64_t Hash = kFnv1a64Basis;

    void UpdateBytes(std::span<const uint8_t> bytes) noexcept {
        for (const uint8_t b : bytes) {
            Hash ^= static_cast<uint64_t>(b);
            Hash *= kFnv1a64Prime;
        }
    }

    void UpdateString(std::string_view text) noexcept {
        UpdateBytes({reinterpret_cast<const uint8_t*>(text.data()), text.size()});
        const uint8_t sep = 0U;
        UpdateBytes({&sep, 1U});
    }

    void UpdateU64(uint64_t value) noexcept {
        std::array<uint8_t, 8> buf{};
        for (size_t i = 0U; i < 8U; ++i) {
            buf[i] = static_cast<uint8_t>((value >> (i * 8U)) & 0xFFU);
        }
        UpdateBytes(buf);
    }
};

char ToLowerAscii(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool EndsWithIgnoreCase(std::string_view text, std::string_view suffix) noexcept {
    if (text.size() < suffix.size()) {
        return false;
    }
    const std::string_view tail = text.substr(text.size() - suffix.size());
    for (size_t i = 0U; i < suffix.size(); ++i) {
        if (ToLowerAscii(tail[i]) != ToLowerAscii(suffix[i])) {
            return false;
        }
    }
    return true;
}

std::string PathToUtf8(const std::filesystem::path& path) {
    const auto u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::string PathToGenericUtf8(const std::filesystem::path& path) {
    const auto u8 = path.generic_u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::u16string Utf8ToUtf16(std::string_view utf8) {
    std::u16string out;
    out.reserve(utf8.size());
    size_t i = 0U;
    while (i < utf8.size()) {
        const uint8_t c0 = static_cast<uint8_t>(utf8[i]);
        if (c0 < 0x80U) {
            out.push_back(static_cast<char16_t>(c0));
            ++i;
            continue;
        }
        uint32_t cp = 0xFFFDU;
        if ((c0 & 0xE0U) == 0xC0U && i + 1U < utf8.size()) {
            const uint8_t c1 = static_cast<uint8_t>(utf8[i + 1U]);
            if ((c1 & 0xC0U) == 0x80U) {
                const uint32_t candidate =
                    ((static_cast<uint32_t>(c0 & 0x1FU)) << 6U) |
                    static_cast<uint32_t>(c1 & 0x3FU);
                if (candidate >= 0x80U) {
                    cp = candidate;
                    i += 2U;
                } else {
                    ++i;
                }
            } else {
                ++i;
            }
        } else if ((c0 & 0xF0U) == 0xE0U && i + 2U < utf8.size()) {
            const uint8_t c1 = static_cast<uint8_t>(utf8[i + 1U]);
            const uint8_t c2 = static_cast<uint8_t>(utf8[i + 2U]);
            if ((c1 & 0xC0U) == 0x80U && (c2 & 0xC0U) == 0x80U) {
                const uint32_t candidate =
                    ((static_cast<uint32_t>(c0 & 0x0FU)) << 12U) |
                    ((static_cast<uint32_t>(c1 & 0x3FU)) << 6U) |
                    static_cast<uint32_t>(c2 & 0x3FU);
                if (candidate >= 0x800U && (candidate < 0xD800U || candidate > 0xDFFFU)) {
                    cp = candidate;
                    i += 3U;
                } else {
                    ++i;
                }
            } else {
                ++i;
            }
        } else if ((c0 & 0xF8U) == 0xF0U && i + 3U < utf8.size()) {
            const uint8_t c1 = static_cast<uint8_t>(utf8[i + 1U]);
            const uint8_t c2 = static_cast<uint8_t>(utf8[i + 2U]);
            const uint8_t c3 = static_cast<uint8_t>(utf8[i + 3U]);
            if ((c1 & 0xC0U) == 0x80U && (c2 & 0xC0U) == 0x80U && (c3 & 0xC0U) == 0x80U) {
                const uint32_t candidate =
                    ((static_cast<uint32_t>(c0 & 0x07U)) << 18U) |
                    ((static_cast<uint32_t>(c1 & 0x3FU)) << 12U) |
                    ((static_cast<uint32_t>(c2 & 0x3FU)) << 6U) |
                    static_cast<uint32_t>(c3 & 0x3FU);
                if (candidate >= 0x10000U && candidate <= 0x10FFFFU) {
                    cp = candidate;
                    i += 4U;
                } else {
                    ++i;
                }
            } else {
                ++i;
            }
        } else {
            ++i;
        }
        if (cp <= 0xFFFFU) {
            out.push_back(static_cast<char16_t>(cp));
        } else {
            cp -= 0x10000U;
            out.push_back(static_cast<char16_t>(0xD800U + (cp >> 10U)));
            out.push_back(static_cast<char16_t>(0xDC00U + (cp & 0x3FFU)));
        }
    }
    return out;
}

bool ShouldIgnoreHostFilename(std::string_view name) noexcept {
    return name.empty() || name == ".DS_Store" || name == "Thumbs.db" ||
           name == "desktop.ini" || name.starts_with("._");
}

bool IsValidModName(std::string_view name) noexcept {
    if (name.empty() || name == "." || name == "..") {
        return false;
    }
    for (const char c : name) {
        if (c == '/' || c == '\\' || c == '\0') {
            return false;
        }
    }
    return true;
}

bool IsValidExeFsSectionName(std::string_view name) noexcept {
    return name == "icon" || name == "banner" || name == "logo";
}

bool DecodeBpsNumber(std::span<const uint8_t> data, size_t& pos, size_t endPos,
                     uint64_t& valueOut) noexcept {
    uint64_t value = 0U;
    uint64_t shift = 1U;
    for (int iter = 0; iter < 10; ++iter) {
        if (pos >= endPos) {
            return false;
        }
        const uint8_t x = data[pos++];
        const uint64_t low = static_cast<uint64_t>(x & 0x7FU);
        if (low > (std::numeric_limits<uint64_t>::max() - value) / shift) {
            return false;
        }
        value += low * shift;
        if ((x & 0x80U) != 0U) {
            valueOut = value;
            return true;
        }
        if (shift > (std::numeric_limits<uint64_t>::max() >> 7U)) {
            return false;
        }
        shift <<= 7U;
        if (value > std::numeric_limits<uint64_t>::max() - shift) {
            return false;
        }
        value += shift;
    }
    return false;
}

bool ReadWholeHostFile(const std::filesystem::path& path, uint64_t maxBytes,
                       std::vector<uint8_t>* out, std::string* error) {
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(path, ec);
    if (ec) {
        SetError(error, "Cannot stat host file: " + PathToGenericUtf8(path));
        return false;
    }
    if (size > maxBytes) {
        SetError(error, "Host file exceeds size limit: " + PathToGenericUtf8(path));
        return false;
    }
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        SetError(error, "Cannot open host file: " + PathToGenericUtf8(path));
        return false;
    }
    out->resize(static_cast<size_t>(size));
    if (size > 0U) {
        stream.read(reinterpret_cast<char*>(out->data()),
                    static_cast<std::streamsize>(size));
        if (!stream || static_cast<uint64_t>(stream.gcount()) != size) {
            SetError(error, "Short read on host file: " + PathToGenericUtf8(path));
            return false;
        }
    }
    return true;
}

struct BaseRomFsReader {
    static constexpr size_t kReadWindowBytes = 512U * 1024U;

    std::filesystem::path Path;
    std::shared_ptr<NativeA32CtrFile> File;
    std::ifstream Stream;
    uint64_t TotalFileSize = 0;
    std::vector<uint8_t> WindowBuffer;
    uint64_t WindowStart = 0;
    size_t WindowValid = 0;
    uint64_t StreamCursor = std::numeric_limits<uint64_t>::max();

    bool Open(const CtrLayeredRomFsBuildOptions& options, std::string* error) {
        File = options.BaseRomFsFile;
        Path = options.BaseRomFsPath;
        WindowStart = 0U;
        WindowValid = 0U;
        StreamCursor = std::numeric_limits<uint64_t>::max();
        if (File != nullptr) {
            TotalFileSize = File->Size();
            return true;
        }
        if (Path.empty()) {
            SetError(error, "Base RomFS path is empty");
            return false;
        }
        std::error_code ec;
        if (!std::filesystem::is_regular_file(Path, ec) || ec) {
            SetError(error, "Base RomFS path is not a readable regular file");
            return false;
        }
        TotalFileSize = std::filesystem::file_size(Path, ec);
        if (ec) {
            SetError(error, "Cannot inspect base RomFS file size");
            return false;
        }
        // Use a lightweight rolling 512 KiB sequential stream during Build()
        // instead of allocating a 192 MiB CtrRomFsBlockCache: avoids 2x-3x SD
        // read-ahead amplification and duplicate RAM during boot setup.
        Stream.open(Path, std::ios::binary);
        if (!Stream) {
            SetError(error, "Cannot open base RomFS image");
            return false;
        }
        return true;
    }

    bool ReadAt(uint64_t absoluteOffset, std::span<uint8_t> dst) {
        if (dst.empty()) {
            return true;
        }
        if (absoluteOffset > TotalFileSize ||
            dst.size() > TotalFileSize - absoluteOffset) {
            return false;
        }
        if (File != nullptr) {
            uint32_t returned = 0U;
            return File->Read(absoluteOffset, dst, &returned) &&
                   returned == dst.size();
        }
        if (WindowValid != 0U && absoluteOffset >= WindowStart &&
            (absoluteOffset - WindowStart) <= WindowValid &&
            dst.size() <= WindowValid - static_cast<size_t>(absoluteOffset - WindowStart)) {
            const size_t rel = static_cast<size_t>(absoluteOffset - WindowStart);
            std::memcpy(dst.data(), WindowBuffer.data() + rel, dst.size());
            return true;
        }
        if (absoluteOffset >
                static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
            dst.size() >
                static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
            return false;
        }
        if (dst.size() >= kReadWindowBytes) {
            Stream.clear();
            if (StreamCursor != absoluteOffset) {
                Stream.seekg(static_cast<std::streamoff>(absoluteOffset), std::ios::beg);
                if (!Stream) {
                    StreamCursor = std::numeric_limits<uint64_t>::max();
                    return false;
                }
            }
            Stream.read(reinterpret_cast<char*>(dst.data()),
                        static_cast<std::streamsize>(dst.size()));
            const bool ok = static_cast<bool>(Stream) &&
                            static_cast<size_t>(Stream.gcount()) == dst.size();
            StreamCursor = ok ? (absoluteOffset + dst.size())
                              : std::numeric_limits<uint64_t>::max();
            return ok;
        }
        const size_t fillBytes = static_cast<size_t>(
            std::min<uint64_t>(kReadWindowBytes, TotalFileSize - absoluteOffset));
        if (WindowBuffer.size() < fillBytes) {
            WindowBuffer.resize(fillBytes);
        }
        Stream.clear();
        if (StreamCursor != absoluteOffset) {
            Stream.seekg(static_cast<std::streamoff>(absoluteOffset), std::ios::beg);
            if (!Stream) {
                StreamCursor = std::numeric_limits<uint64_t>::max();
                WindowValid = 0U;
                return false;
            }
        }
        Stream.read(reinterpret_cast<char*>(WindowBuffer.data()),
                    static_cast<std::streamsize>(fillBytes));
        const std::streamsize got = Stream.gcount();
        if (Stream.bad() || got < static_cast<std::streamsize>(dst.size())) {
            StreamCursor = std::numeric_limits<uint64_t>::max();
            WindowValid = 0U;
            return false;
        }
        WindowStart = absoluteOffset;
        WindowValid = static_cast<size_t>(got);
        StreamCursor = absoluteOffset + WindowValid;
        std::memcpy(dst.data(), WindowBuffer.data(), dst.size());
        return true;
    }
};

struct VirtualFileNode {
    CtrLayeredRomFs::ExtentSource Source = CtrLayeredRomFs::ExtentSource::BaseRomFs;
    uint64_t BaseAbsoluteOffset = 0;
    uint64_t Size = 0;
    uint64_t BaseFallbackOffset = 0;
    uint64_t BaseFallbackSize = 0;
    std::filesystem::path HostPath;
    std::vector<uint8_t> MemoryData;
    std::function<bool(const StarboardCtr::TitleRomFsReadRangeFn&, std::vector<uint8_t>&)>
        LazyGenerator;
    uint32_t PrefetchGroup = 0U;
    uint32_t PrefetchOrder = 0U;
    std::vector<std::string> PrefetchNeighborPaths;
    bool Modified = false;
    bool Patched = false;
};

struct VirtualDirNode {
    std::u16string Name;
    std::map<std::u16string, std::unique_ptr<VirtualDirNode>> Subdirs;
    std::map<std::u16string, VirtualFileNode> Files;
};

std::optional<std::u16string> ReadRomFsUtf16Name(std::span<const uint8_t> table,
                                                 size_t at,
                                                 uint32_t nameBytes) {
    if ((nameBytes & 1U) != 0U || !Has(table, at, nameBytes)) {
        return std::nullopt;
    }
    std::u16string name;
    name.reserve(nameBytes / 2U);
    for (uint32_t i = 0U; i < nameBytes; i += 2U) {
        name.push_back(static_cast<char16_t>(Le16(table, at + i)));
    }
    return name;
}

bool ParseBaseRomFsTree(BaseRomFsReader& reader, uint64_t baseOffset,
                        uint64_t baseSize, VirtualDirNode& root,
                        std::set<std::u16string>& baseFileKeys,
                        std::string* error) {
    if (baseOffset > reader.TotalFileSize) {
        SetError(error, "Base RomFS offset outside file");
        return false;
    }
    const uint64_t windowSize =
        baseSize == 0U ? (reader.TotalFileSize - baseOffset) : baseSize;
    if (windowSize > reader.TotalFileSize - baseOffset ||
        windowSize < kRomFsLevel3HeaderSize) {
        SetError(error, "Base RomFS window is out of range or truncated");
        return false;
    }

    std::array<uint8_t, 4> magic{};
    if (!reader.ReadAt(baseOffset, magic)) {
        SetError(error, "Cannot read base RomFS header");
        return false;
    }

    uint64_t level3Rel = 0U;
    if (std::memcmp(magic.data(), "IVFC", 4U) == 0) {
        if (windowSize < 0x60U) {
            SetError(error, "Truncated IVFC superblock");
            return false;
        }
        std::array<uint8_t, 0x60> ivfcHead{};
        if (!reader.ReadAt(baseOffset, ivfcHead)) {
            SetError(error, "Cannot read IVFC superblock");
            return false;
        }
        const uint32_t masterHashSize = Le32(ivfcHead, 0x08U);
        const uint32_t blockBits = Le32(ivfcHead, 0x4CU);
        if (blockBits > 30U) {
            SetError(error, "Invalid IVFC Level-3 block size");
            return false;
        }
        const uint64_t block = 1ULL << blockBits;
        level3Rel = AlignUp64(0x60ULL + static_cast<uint64_t>(masterHashSize), block);
        if (level3Rel > windowSize ||
            windowSize - level3Rel < kRomFsLevel3HeaderSize) {
            SetError(error, "IVFC Level-3 header outside RomFS window");
            return false;
        }
    }

    const uint64_t level3Abs = baseOffset + level3Rel;
    const uint64_t level3Size = windowSize - level3Rel;

    std::array<uint8_t, kRomFsLevel3HeaderSize> header{};
    if (!reader.ReadAt(level3Abs, header) || Le32(header, 0U) != kRomFsLevel3HeaderSize) {
        SetError(error, "Invalid CTR RomFS Level-3 header");
        return false;
    }

    const uint64_t dirTableOffset = Le32(header, 12U);
    const uint64_t dirTableLength = Le32(header, 16U);
    const uint64_t fileTableOffset = Le32(header, 28U);
    const uint64_t fileTableLength = Le32(header, 32U);
    const uint64_t fileDataOffset = Le32(header, 36U);

    if (dirTableLength < kRomFsDirEntryFixedSize ||
        dirTableLength > kMaxRomFsMetadataTableBytes ||
        fileTableLength > kMaxRomFsMetadataTableBytes ||
        dirTableOffset > level3Size || dirTableLength > level3Size - dirTableOffset ||
        fileTableOffset > level3Size || fileTableLength > level3Size - fileTableOffset ||
        fileDataOffset > level3Size) {
        SetError(error, "CTR RomFS metadata tables are out of bounds");
        return false;
    }

    std::vector<uint8_t> dirTable(static_cast<size_t>(dirTableLength));
    std::vector<uint8_t> fileTable(static_cast<size_t>(fileTableLength));
    if (!reader.ReadAt(level3Abs + dirTableOffset, dirTable) ||
        !reader.ReadAt(level3Abs + fileTableOffset, fileTable)) {
        SetError(error, "Failed to read CTR RomFS metadata tables");
        return false;
    }

    const uint64_t dataBaseAbs = level3Abs + fileDataOffset;
    const uint64_t dataAreaBytes = level3Size - fileDataOffset;

    std::unordered_set<uint32_t> visitedDirs;
    std::unordered_set<uint32_t> visitedFiles;

    const auto walkDir = [&](auto&& self, uint32_t dirOffset, VirtualDirNode& node,
                             const std::u16string& pathPrefix, int depth) -> bool {
        if (depth > 128) {
            SetError(error, "CTR RomFS directory nesting limit exceeded");
            return false;
        }
        if (!Has(dirTable, dirOffset, kRomFsDirEntryFixedSize)) {
            SetError(error, "CTR RomFS directory entry out of bounds");
            return false;
        }
        if (!visitedDirs.insert(dirOffset).second) {
            SetError(error, "Cycle detected in CTR RomFS directory table");
            return false;
        }

        // Parse files belonging to this directory.
        uint32_t fileOffset = Le32(dirTable, dirOffset + 12U);
        while (fileOffset != kInvalidRomFsOffset) {
            if (!Has(fileTable, fileOffset, kRomFsFileEntryFixedSize)) {
                SetError(error, "CTR RomFS file entry out of bounds");
                return false;
            }
            if (!visitedFiles.insert(fileOffset).second) {
                SetError(error, "Cycle detected in CTR RomFS file table");
                return false;
            }
            const uint32_t sibling = Le32(fileTable, fileOffset + 4U);
            const uint64_t dataRel = Le64(fileTable, fileOffset + 8U);
            const uint64_t dataSize = Le64(fileTable, fileOffset + 16U);
            const uint32_t nameBytes = Le32(fileTable, fileOffset + 28U);
            const auto fileName = ReadRomFsUtf16Name(fileTable, fileOffset + 32U, nameBytes);
            if (!fileName.has_value() || fileName->empty()) {
                SetError(error, "Invalid file name in CTR RomFS metadata");
                return false;
            }
            if (dataRel > dataAreaBytes || dataSize > dataAreaBytes - dataRel) {
                SetError(error, "CTR RomFS file payload extends outside image");
                return false;
            }

            VirtualFileNode fileNode;
            fileNode.Source = CtrLayeredRomFs::ExtentSource::BaseRomFs;
            fileNode.BaseAbsoluteOffset = dataBaseAbs + dataRel;
            fileNode.Size = dataSize;
            fileNode.Modified = false;
            fileNode.Patched = false;
            node.Files[*fileName] = std::move(fileNode);

            std::u16string fullKey = pathPrefix;
            fullKey.push_back(u'/');
            fullKey.append(*fileName);
            baseFileKeys.insert(std::move(fullKey));

            fileOffset = sibling;
        }

        // Parse child directories.
        uint32_t childOffset = Le32(dirTable, dirOffset + 8U);
        while (childOffset != kInvalidRomFsOffset) {
            if (!Has(dirTable, childOffset, kRomFsDirEntryFixedSize)) {
                SetError(error, "CTR RomFS child directory entry out of bounds");
                return false;
            }
            const uint32_t sibling = Le32(dirTable, childOffset + 4U);
            const uint32_t nameBytes = Le32(dirTable, childOffset + 20U);
            const auto childName = ReadRomFsUtf16Name(dirTable, childOffset + 24U, nameBytes);
            if (!childName.has_value() || childName->empty()) {
                SetError(error, "Invalid directory name in CTR RomFS metadata");
                return false;
            }
            auto childNode = std::make_unique<VirtualDirNode>();
            childNode->Name = *childName;
            VirtualDirNode* childPtr = childNode.get();
            node.Subdirs[*childName] = std::move(childNode);

            std::u16string childPrefix = pathPrefix;
            childPrefix.push_back(u'/');
            childPrefix.append(*childName);
            if (!self(self, childOffset, *childPtr, childPrefix, depth + 1)) {
                return false;
            }
            childOffset = sibling;
        }
        return true;
    };

    root.Name.clear();
    return walkDir(walkDir, 0U, root, std::u16string{}, 0);
}

struct ModHostEntry {
    std::string RelativeGenericUtf8;
    std::vector<std::u16string> Components;
    std::filesystem::path HostPath;
    uint64_t FileSize = 0;
    int64_t ModifiedTimeTicks = 0;
};

void CollectModSubtreeFiles(const std::filesystem::path& subtreeRoot,
                            std::vector<ModHostEntry>& out) {
    out.clear();
    if (subtreeRoot.empty()) {
        return;
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(subtreeRoot, ec) || ec) {
        return;
    }

    std::filesystem::recursive_directory_iterator it(
        subtreeRoot, std::filesystem::directory_options::skip_permission_denied, ec);
    const std::filesystem::recursive_directory_iterator end;
    for (; !ec && it != end; it.increment(ec)) {
        std::error_code entryEc;
        const auto& entryPath = it->path();
        const std::string leaf = PathToUtf8(entryPath.filename());
        if (ShouldIgnoreHostFilename(leaf)) {
            if (it->is_directory(entryEc) && !entryEc) {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (!it->is_regular_file(entryEc) || entryEc) {
            continue;
        }

        const std::filesystem::path rel = entryPath.lexically_relative(subtreeRoot);
        if (rel.empty() || rel.is_absolute()) {
            continue;
        }

        std::vector<std::u16string> components;
        bool valid = true;
        for (const auto& part : rel) {
            const std::string partUtf8 = PathToUtf8(part);
            if (partUtf8.empty() || partUtf8 == "." || partUtf8 == ".." ||
                ShouldIgnoreHostFilename(partUtf8)) {
                valid = false;
                break;
            }
            components.push_back(Utf8ToUtf16(partUtf8));
        }
        if (!valid || components.empty()) {
            continue;
        }

        const uint64_t fileSize = it->file_size(entryEc);
        if (entryEc) {
            continue;
        }
        int64_t mtimeTicks = 0;
        const auto mtime = it->last_write_time(entryEc);
        if (!entryEc) {
            mtimeTicks = static_cast<int64_t>(mtime.time_since_epoch().count());
        }

        ModHostEntry collected;
        collected.RelativeGenericUtf8 = PathToGenericUtf8(rel);
        collected.Components = std::move(components);
        collected.HostPath = entryPath;
        collected.FileSize = fileSize;
        collected.ModifiedTimeTicks = mtimeTicks;
        out.push_back(std::move(collected));
    }

    std::sort(out.begin(), out.end(),
              [](const ModHostEntry& a, const ModHostEntry& b) {
                  return a.RelativeGenericUtf8 < b.RelativeGenericUtf8;
              });
}

enum class ModFileAction : uint8_t {
    ReplaceOrAdd,
    IpsPatch,
    BpsPatch,
    DeleteMarker,
};

struct ClassifiedModEntry {
    ModFileAction Action = ModFileAction::ReplaceOrAdd;
    std::vector<std::u16string> TargetComponents;
    const ModHostEntry* HostEntry = nullptr;
};

std::optional<ClassifiedModEntry> ClassifyRomFsEntry(const ModHostEntry& entry) {
    if (entry.Components.empty()) {
        return std::nullopt;
    }
    const std::filesystem::path leafPath = entry.HostPath.filename();
    const std::string leafUtf8 = PathToUtf8(leafPath);

    ClassifiedModEntry result;
    result.TargetComponents = entry.Components;
    result.HostEntry = &entry;

    if (EndsWithIgnoreCase(leafUtf8, ".delete")) {
        if (leafUtf8.size() <= 7U) {
            return std::nullopt;
        }
        result.Action = ModFileAction::DeleteMarker;
        result.TargetComponents.back() =
            Utf8ToUtf16(leafUtf8.substr(0U, leafUtf8.size() - 7U));
        return result;
    }
    if (EndsWithIgnoreCase(leafUtf8, ".ips")) {
        if (leafUtf8.size() <= 4U) {
            return std::nullopt;
        }
        result.Action = ModFileAction::IpsPatch;
        result.TargetComponents.back() =
            Utf8ToUtf16(leafUtf8.substr(0U, leafUtf8.size() - 4U));
        return result;
    }
    if (EndsWithIgnoreCase(leafUtf8, ".bps")) {
        if (leafUtf8.size() <= 4U) {
            return std::nullopt;
        }
        result.Action = ModFileAction::BpsPatch;
        result.TargetComponents.back() =
            Utf8ToUtf16(leafUtf8.substr(0U, leafUtf8.size() - 4U));
        return result;
    }

    result.Action = ModFileAction::ReplaceOrAdd;
    return result;
}

VirtualDirNode* FindDir(VirtualDirNode& root,
                        std::span<const std::u16string> dirComponents) {
    VirtualDirNode* current = &root;
    for (const auto& name : dirComponents) {
        const auto it = current->Subdirs.find(name);
        if (it == current->Subdirs.end()) {
            return nullptr;
        }
        current = it->second.get();
    }
    return current;
}

VirtualDirNode* EnsureDir(VirtualDirNode& root,
                          std::span<const std::u16string> dirComponents) {
    VirtualDirNode* current = &root;
    for (const auto& name : dirComponents) {
        current->Files.erase(name);
        auto& slot = current->Subdirs[name];
        if (!slot) {
            slot = std::make_unique<VirtualDirNode>();
            slot->Name = name;
        }
        current = slot.get();
    }
    return current;
}

bool ReadCurrentVirtualFileBytes(const VirtualFileNode& node,
                                 BaseRomFsReader& baseReader,
                                 std::vector<uint8_t>* out,
                                 std::string* error) {
    if (node.Size > kMaxPatchBufferBytes) {
        SetError(error, "Patch target file exceeds maximum patchable size");
        return false;
    }
    switch (node.Source) {
    case CtrLayeredRomFs::ExtentSource::BaseRomFs: {
        out->resize(static_cast<size_t>(node.Size));
        if (node.Size > 0U && !baseReader.ReadAt(node.BaseAbsoluteOffset, *out)) {
            SetError(error, "Failed to read base RomFS bytes for patch target");
            return false;
        }
        return true;
    }
    case CtrLayeredRomFs::ExtentSource::HostFile:
        return ReadWholeHostFile(node.HostPath, kMaxPatchBufferBytes, out, error);
    case CtrLayeredRomFs::ExtentSource::MemoryBuffer:
        *out = node.MemoryData;
        return true;
    case CtrLayeredRomFs::ExtentSource::LazyMemory: {
        if (!node.LazyGenerator) {
            return false;
        }
        StarboardCtr::TitleRomFsReadRangeFn readRange =
            [&baseReader](uint64_t absOff, std::span<uint8_t> dst) -> bool {
            return baseReader.ReadAt(absOff, dst);
        };
        if (!node.LazyGenerator(readRange, *out) || out->size() != node.Size) {
            SetError(error, "Failed to materialize lazy virtual RomFS file for patch target");
            return false;
        }
        return true;
    }
    }
    return false;
}

bool SplitVirtualRomFsPath(std::string_view path,
                           std::vector<std::u16string>& outComponents) {
    outComponents.clear();
    size_t pos = 0U;
    while (pos < path.size()) {
        while (pos < path.size() && (path[pos] == '/' || path[pos] == '\\')) {
            ++pos;
        }
        if (pos >= path.size()) {
            break;
        }
        size_t end = pos;
        while (end < path.size() && path[end] != '/' && path[end] != '\\') {
            ++end;
        }
        const std::string_view part = path.substr(pos, end - pos);
        if (part.empty() || part == "." || part == "..") {
            return false;
        }
        std::u16string u16;
        u16.reserve(part.size());
        for (const unsigned char ch : part) {
            u16.push_back(static_cast<char16_t>(ch));
        }
        outComponents.push_back(std::move(u16));
        pos = end;
    }
    return !outComponents.empty();
}

std::optional<std::u16string> NormalizeVirtualRomFsKey(std::string_view path) {
    std::vector<std::u16string> parts;
    if (!SplitVirtualRomFsPath(path, parts)) {
        return std::nullopt;
    }
    std::u16string key;
    for (const auto& part : parts) {
        key.push_back(u'/');
        key.append(part);
    }
    return key;
}

void CollectBaseRomFsPaths(const VirtualDirNode& dir, const std::string& prefix,
                           std::string_view filterPrefix,
                           std::vector<std::string>& outPaths) {
    for (const auto& [name, node] : dir.Files) {
        (void)node;
        std::string full = prefix;
        full.push_back('/');
        for (const char16_t ch : name) {
            full.push_back(static_cast<char>(ch & 0x7FU));
        }
        if (filterPrefix.empty() || full.starts_with(filterPrefix)) {
            outPaths.push_back(std::move(full));
        }
    }
    for (const auto& [name, sub] : dir.Subdirs) {
        std::string nextPrefix = prefix;
        nextPrefix.push_back('/');
        for (const char16_t ch : name) {
            nextPrefix.push_back(static_cast<char>(ch & 0x7FU));
        }
        CollectBaseRomFsPaths(*sub, nextPrefix, filterPrefix, outPaths);
    }
}

struct FlatDirRecord {
    VirtualDirNode* Node = nullptr;
    size_t ParentIndex = 0;
    uint32_t TableOffset = 0;
    uint32_t SiblingOffset = kInvalidRomFsOffset;
    uint32_t ChildOffset = kInvalidRomFsOffset;
    uint32_t FirstFileOffset = kInvalidRomFsOffset;
    uint32_t HashSiblingOffset = kInvalidRomFsOffset;
    std::vector<size_t> ChildIndices;
    std::vector<size_t> FileIndices;
};

struct FlatFileRecord {
    std::u16string Name;
    std::u16string FullKey;
    VirtualFileNode* Node = nullptr;
    size_t ParentDirIndex = 0;
    uint32_t TableOffset = 0;
    uint32_t SiblingOffset = kInvalidRomFsOffset;
    uint32_t HashSiblingOffset = kInvalidRomFsOffset;
    uint64_t DataOffset = 0;
};

} // namespace

uint32_t CalcCtrRomFsPathHash(uint32_t parentOffset,
                              std::u16string_view name) noexcept {
    uint32_t hash = parentOffset ^ 123456789U;
    for (const char16_t ch : name) {
        hash = (hash >> 5U) | (hash << 27U);
        hash ^= static_cast<uint32_t>(ch);
    }
    return hash;
}

uint32_t CalcCtrRomFsHashBucketCount(uint32_t entryCount) noexcept {
    if (entryCount < 3U) {
        return 3U;
    }
    if (entryCount < 19U) {
        return entryCount | 1U;
    }
    uint32_t count = entryCount;
    while (count % 2U == 0U || count % 3U == 0U || count % 5U == 0U ||
           count % 7U == 0U || count % 11U == 0U || count % 13U == 0U ||
           count % 17U == 0U) {
        ++count;
    }
    return count;
}

uint32_t CalcCtrCrc32(std::span<const uint8_t> data) noexcept {
    uint32_t crc = 0xFFFFFFFFU;
    for (const uint8_t byte : data) {
        crc = kCrc32Table[(crc ^ byte) & 0xFFU] ^ (crc >> 8U);
    }
    return crc ^ 0xFFFFFFFFU;
}

bool ApplyIpsPatch(std::span<const uint8_t> source, std::span<const uint8_t> patch,
                   std::vector<uint8_t>* output, std::string* error) {
    if (output == nullptr) {
        SetError(error, "IPS output pointer is null");
        return false;
    }
    if (patch.size() < 5U) {
        SetError(error, "IPS patch is truncated");
        return false;
    }
    bool isIps32 = false;
    if (std::memcmp(patch.data(), "PATCH", 5U) == 0) {
        isIps32 = false;
    } else if (std::memcmp(patch.data(), "IPS32", 5U) == 0) {
        isIps32 = true;
    } else {
        SetError(error, "Invalid IPS/IPS32 magic header");
        return false;
    }

    const size_t offsetBytes = isIps32 ? 4U : 3U;
    const uint32_t eofSentinel = isIps32 ? 0x45454F46U : 0x454F46U;

    std::vector<uint8_t> result(source.begin(), source.end());
    size_t pos = 5U;
    while (true) {
        if (!Has(patch, pos, offsetBytes)) {
            SetError(error, "IPS patch ended without EOF marker");
            return false;
        }
        const uint32_t offset = isIps32 ? Be32(patch, pos) : Be24(patch, pos);
        pos += offsetBytes;

        if (offset == eofSentinel) {
            const size_t remaining = patch.size() - pos;
            if (remaining == offsetBytes) {
                const uint32_t truncatedSize =
                    isIps32 ? Be32(patch, pos) : Be24(patch, pos);
                if (truncatedSize > kMaxPatchBufferBytes) {
                    SetError(error, "IPS truncation size exceeds limit");
                    return false;
                }
                result.resize(truncatedSize, 0U);
            } else if (remaining != 0U) {
                SetError(error, "Unexpected trailing bytes after IPS EOF marker");
                return false;
            }
            *output = std::move(result);
            return true;
        }

        if (!Has(patch, pos, 2U)) {
            SetError(error, "Truncated IPS record size");
            return false;
        }
        const uint16_t recordSize = Be16(patch, pos);
        pos += 2U;

        if (recordSize == 0U) {
            if (!Has(patch, pos, 3U)) {
                SetError(error, "Truncated IPS RLE record");
                return false;
            }
            const uint16_t rleCount = Be16(patch, pos);
            const uint8_t fillByte = patch[pos + 2U];
            pos += 3U;

            const uint64_t endOffset =
                static_cast<uint64_t>(offset) + static_cast<uint64_t>(rleCount);
            if (endOffset > kMaxPatchBufferBytes) {
                SetError(error, "IPS RLE record exceeds maximum output size");
                return false;
            }
            if (endOffset > result.size()) {
                result.resize(static_cast<size_t>(endOffset), 0U);
            }
            if (rleCount > 0U) {
                std::memset(result.data() + offset, fillByte, rleCount);
            }
        } else {
            if (!Has(patch, pos, recordSize)) {
                SetError(error, "Truncated IPS literal payload");
                return false;
            }
            const uint64_t endOffset =
                static_cast<uint64_t>(offset) + static_cast<uint64_t>(recordSize);
            if (endOffset > kMaxPatchBufferBytes) {
                SetError(error, "IPS literal record exceeds maximum output size");
                return false;
            }
            if (endOffset > result.size()) {
                result.resize(static_cast<size_t>(endOffset), 0U);
            }
            std::memcpy(result.data() + offset, patch.data() + pos, recordSize);
            pos += recordSize;
        }
    }
}

bool ApplyBpsPatch(std::span<const uint8_t> source, std::span<const uint8_t> patch,
                   std::vector<uint8_t>* output, std::string* error) {
    if (output == nullptr) {
        SetError(error, "BPS output pointer is null");
        return false;
    }
    if (patch.size() < 16U || std::memcmp(patch.data(), "BPS1", 4U) != 0) {
        SetError(error, "Invalid or truncated BPS1 header");
        return false;
    }

    const size_t footerOffset = patch.size() - 12U;
    const uint32_t expectedSourceCrc = Le32(patch, footerOffset);
    const uint32_t expectedTargetCrc = Le32(patch, footerOffset + 4U);
    const uint32_t expectedPatchCrc = Le32(patch, footerOffset + 8U);

    if (CalcCtrCrc32(patch.subspan(0U, patch.size() - 4U)) != expectedPatchCrc) {
        SetError(error, "BPS patch CRC-32 mismatch");
        return false;
    }
    if (CalcCtrCrc32(source) != expectedSourceCrc) {
        SetError(error, "BPS source CRC-32 mismatch");
        return false;
    }

    size_t pos = 4U;
    uint64_t sourceSize = 0U;
    uint64_t targetSize = 0U;
    uint64_t metadataSize = 0U;
    if (!DecodeBpsNumber(patch, pos, footerOffset, sourceSize) ||
        !DecodeBpsNumber(patch, pos, footerOffset, targetSize) ||
        !DecodeBpsNumber(patch, pos, footerOffset, metadataSize)) {
        SetError(error, "Malformed BPS header sizes");
        return false;
    }
    if (sourceSize != source.size()) {
        SetError(error, "BPS source size mismatch");
        return false;
    }
    if (targetSize > kMaxPatchBufferBytes) {
        SetError(error, "BPS target size exceeds limit");
        return false;
    }
    if (metadataSize > footerOffset - pos) {
        SetError(error, "BPS metadata size out of bounds");
        return false;
    }
    pos += static_cast<size_t>(metadataSize);

    std::vector<uint8_t> target(static_cast<size_t>(targetSize), 0U);
    uint64_t outputOffset = 0U;
    int64_t sourceRelativeOffset = 0;
    int64_t targetRelativeOffset = 0;

    while (pos < footerOffset) {
        uint64_t action = 0U;
        if (!DecodeBpsNumber(patch, pos, footerOffset, action)) {
            SetError(error, "Malformed BPS action");
            return false;
        }
        const uint64_t command = action & 3U;
        const uint64_t length = (action >> 2U) + 1U;
        if (length > targetSize - outputOffset) {
            SetError(error, "BPS action writes past target size");
            return false;
        }

        switch (command) {
        case 0U: {  // SourceRead
            if (outputOffset > source.size() || length > source.size() - outputOffset) {
                SetError(error, "BPS SourceRead exceeds source bounds");
                return false;
            }
            std::memcpy(target.data() + outputOffset, source.data() + outputOffset,
                        static_cast<size_t>(length));
            outputOffset += length;
            break;
        }
        case 1U: {  // TargetRead
            if (length > footerOffset - pos) {
                SetError(error, "BPS TargetRead exceeds patch bounds");
                return false;
            }
            std::memcpy(target.data() + outputOffset, patch.data() + pos,
                        static_cast<size_t>(length));
            pos += static_cast<size_t>(length);
            outputOffset += length;
            break;
        }
        case 2U: {  // SourceCopy
            uint64_t encodedDelta = 0U;
            if (!DecodeBpsNumber(patch, pos, footerOffset, encodedDelta)) {
                SetError(error, "Malformed BPS SourceCopy offset");
                return false;
            }
            const bool negative = (encodedDelta & 1U) != 0U;
            const uint64_t magnitude = encodedDelta >> 1U;
            if (magnitude > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                SetError(error, "BPS SourceCopy delta overflow");
                return false;
            }
            const int64_t delta = static_cast<int64_t>(magnitude);
            if ((!negative && sourceRelativeOffset >
                                  std::numeric_limits<int64_t>::max() - delta) ||
                (negative && sourceRelativeOffset <
                                 std::numeric_limits<int64_t>::min() + delta)) {
                SetError(error, "BPS SourceCopy offset overflow");
                return false;
            }
            sourceRelativeOffset += negative ? -delta : delta;
            if (sourceRelativeOffset < 0 ||
                static_cast<uint64_t>(sourceRelativeOffset) > source.size() ||
                length > source.size() - static_cast<uint64_t>(sourceRelativeOffset)) {
                SetError(error, "BPS SourceCopy exceeds source bounds");
                return false;
            }
            std::memcpy(target.data() + outputOffset,
                        source.data() + static_cast<size_t>(sourceRelativeOffset),
                        static_cast<size_t>(length));
            sourceRelativeOffset += static_cast<int64_t>(length);
            outputOffset += length;
            break;
        }
        case 3U: {  // TargetCopy
            uint64_t encodedDelta = 0U;
            if (!DecodeBpsNumber(patch, pos, footerOffset, encodedDelta)) {
                SetError(error, "Malformed BPS TargetCopy offset");
                return false;
            }
            const bool negative = (encodedDelta & 1U) != 0U;
            const uint64_t magnitude = encodedDelta >> 1U;
            if (magnitude > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                SetError(error, "BPS TargetCopy delta overflow");
                return false;
            }
            const int64_t delta = static_cast<int64_t>(magnitude);
            if ((!negative && targetRelativeOffset >
                                  std::numeric_limits<int64_t>::max() - delta) ||
                (negative && targetRelativeOffset <
                                 std::numeric_limits<int64_t>::min() + delta)) {
                SetError(error, "BPS TargetCopy offset overflow");
                return false;
            }
            targetRelativeOffset += negative ? -delta : delta;
            if (targetRelativeOffset < 0 ||
                static_cast<uint64_t>(targetRelativeOffset) >= outputOffset) {
                SetError(error, "BPS TargetCopy reads unwritten target bytes");
                return false;
            }
            // Byte-by-byte copy intentionally supports overlapping RLE runs.
            for (uint64_t i = 0U; i < length; ++i) {
                target[static_cast<size_t>(outputOffset++)] =
                    target[static_cast<size_t>(targetRelativeOffset++)];
            }
            break;
        }
        default:
            SetError(error, "Unknown BPS command");
            return false;
        }
    }

    if (outputOffset != targetSize) {
        SetError(error, "BPS patch did not fill full target size");
        return false;
    }
    if (CalcCtrCrc32(target) != expectedTargetCrc) {
        SetError(error, "BPS target CRC-32 mismatch");
        return false;
    }

    *output = std::move(target);
    return true;
}

std::vector<CtrModDescriptor>
DiscoverCtrMods(const std::filesystem::path& modsRoot,
                const std::filesystem::path& modsConfigPath,
                std::string* error) {
    if (error != nullptr) {
        error->clear();
    }
    std::vector<CtrModDescriptor> result;
    if (modsRoot.empty()) {
        return result;
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(modsRoot, ec) || ec) {
        return result;
    }

    std::vector<std::string> candidateNames;
    bool hasConfig = false;
    if (!modsConfigPath.empty()) {
        ec.clear();
        hasConfig = std::filesystem::is_regular_file(modsConfigPath, ec) && !ec;
    }

    if (hasConfig) {
        std::ifstream input(modsConfigPath);
        if (!input) {
            SetError(error, "Cannot open mods configuration file");
            return result;
        }
        const auto doc = nlohmann::json::parse(input, nullptr, /*allow_exceptions=*/false);
        if (doc.is_discarded() || !doc.is_object()) {
            SetError(error, "Malformed mods configuration JSON");
            return result;
        }
        if (const auto enabledFlag = doc.find("mods_enabled");
            enabledFlag != doc.end() && enabledFlag->is_boolean() &&
            !enabledFlag->get<bool>()) {
            return result;
        }
        if (const auto enabledList = doc.find("enabled");
            enabledList != doc.end() && enabledList->is_array()) {
            for (const auto& item : *enabledList) {
                if (item.is_string()) {
                    candidateNames.push_back(item.get<std::string>());
                }
            }
        } else if (const auto modsList = doc.find("mods");
                   modsList != doc.end() && modsList->is_array()) {
            for (const auto& item : *modsList) {
                if (!item.is_object()) {
                    continue;
                }
                const auto nameIt = item.find("name");
                if (nameIt == item.end() || !nameIt->is_string()) {
                    continue;
                }
                bool isEnabled = true;
                if (const auto enIt = item.find("enabled");
                    enIt != item.end() && enIt->is_boolean()) {
                    isEnabled = enIt->get<bool>();
                }
                if (isEnabled) {
                    candidateNames.push_back(nameIt->get<std::string>());
                }
            }
        }
    } else {
        std::filesystem::directory_iterator it(modsRoot, ec);
        const std::filesystem::directory_iterator end;
        for (; !ec && it != end; it.increment(ec)) {
            std::error_code entryEc;
            if (!it->is_directory(entryEc) || entryEc) {
                continue;
            }
            const std::string name = PathToUtf8(it->path().filename());
            if (name.empty() || name[0] == '.') {
                continue;
            }
            candidateNames.push_back(name);
        }
        std::sort(candidateNames.begin(), candidateNames.end());
    }

    std::set<std::string> seen;
    for (const std::string& name : candidateNames) {
        if (!IsValidModName(name) || !seen.insert(name).second) {
            continue;
        }
        const std::filesystem::path modRoot = modsRoot / std::filesystem::path(name);
        ec.clear();
        if (!std::filesystem::is_directory(modRoot, ec) || ec) {
            continue;
        }
        CtrModDescriptor desc;
        desc.Name = name;
        desc.RootDirectory = modRoot;
        const auto romfsDir = modRoot / "romfs";
        ec.clear();
        if (std::filesystem::is_directory(romfsDir, ec) && !ec) {
            desc.RomFsDirectory = romfsDir;
        }
        const auto exefsDir = modRoot / "exefs";
        ec.clear();
        if (std::filesystem::is_directory(exefsDir, ec) && !ec) {
            desc.ExeFsDirectory = exefsDir;
        }
        result.push_back(std::move(desc));
    }

    return result;
}

std::vector<std::filesystem::path>
CollectCtrExeFsOverrideDirectories(const std::vector<CtrModDescriptor>& enabledMods) {
    std::vector<std::filesystem::path> dirs;
    for (auto it = enabledMods.rbegin(); it != enabledMods.rend(); ++it) {
        if (!it->ExeFsDirectory.empty()) {
            dirs.push_back(it->ExeFsDirectory);
        }
    }
    return dirs;
}

std::shared_ptr<CtrLayeredRomFs>
CtrLayeredRomFs::Build(const CtrLayeredRomFsBuildOptions& options,
                       const std::vector<CtrModDescriptor>& enabledMods,
                       std::string* error) {
    return BuildWithWarmPlan(options, enabledMods, nullptr, nullptr, error);
}

std::shared_ptr<CtrLayeredRomFs>
CtrLayeredRomFs::BuildWithWarmPlan(
    const CtrLayeredRomFsBuildOptions& options,
    const std::vector<CtrModDescriptor>& enabledMods,
    std::vector<StarboardCtr::TitleRomFsWarmRange>* outWarmRanges,
    uint64_t* outWarmSyncPrefixBytes,
    std::string* error) {
    if (error != nullptr) {
        error->clear();
    }
    std::error_code baseOverlayEc;
    const bool hasBaseOverlay =
        !options.BaseOverlayRomFsDirectory.empty() &&
        std::filesystem::is_directory(options.BaseOverlayRomFsDirectory, baseOverlayEc) &&
        !baseOverlayEc;
    if (enabledMods.empty() && !hasBaseOverlay && options.BuildVirtualFiles == nullptr &&
        options.PlanBootWarmRanges == nullptr) {
        return nullptr;
    }

    std::vector<CtrModDescriptor> combinedMods;
    const std::vector<CtrModDescriptor>* effectiveMods = &enabledMods;
    if (hasBaseOverlay) {
        combinedMods.reserve(enabledMods.size() + 1U);
        CtrModDescriptor patchOverlay;
        patchOverlay.Name = "__code_patch_romfs__";
        patchOverlay.RootDirectory = options.BaseOverlayRomFsDirectory.parent_path();
        patchOverlay.RomFsDirectory = options.BaseOverlayRomFsDirectory;
        combinedMods.push_back(std::move(patchOverlay));
        combinedMods.insert(combinedMods.end(), enabledMods.begin(), enabledMods.end());
        effectiveMods = &combinedMods;
    }

    // Phase 1: Scan all enabled mods' romfs/ and exefs/ files and build fingerprint.
    struct ScannedMod {
        const CtrModDescriptor* Descriptor = nullptr;
        std::vector<ModHostEntry> RomFsEntries;
        std::vector<ModHostEntry> ExeFsEntries;
    };

    std::vector<ScannedMod> scannedMods;
    scannedMods.reserve(effectiveMods->size());
    Fnv1a64Hasher hasher;
    hasher.UpdateString("CTR_LAYERED_ROMFS_V1");
    bool hasAnyRomFsEntry = false;

    for (const auto& mod : *effectiveMods) {
        ScannedMod scanned;
        scanned.Descriptor = &mod;
        CollectModSubtreeFiles(mod.RomFsDirectory, scanned.RomFsEntries);
        CollectModSubtreeFiles(mod.ExeFsDirectory, scanned.ExeFsEntries);
        if (!scanned.RomFsEntries.empty()) {
            hasAnyRomFsEntry = true;
        }
        hasher.UpdateString(mod.Name);
        for (const auto& entry : scanned.RomFsEntries) {
            hasher.UpdateString("romfs");
            hasher.UpdateString(entry.RelativeGenericUtf8);
            hasher.UpdateU64(entry.FileSize);
            hasher.UpdateU64(static_cast<uint64_t>(entry.ModifiedTimeTicks));
        }
        for (const auto& entry : scanned.ExeFsEntries) {
            hasher.UpdateString("exefs");
            hasher.UpdateString(entry.RelativeGenericUtf8);
            hasher.UpdateU64(entry.FileSize);
            hasher.UpdateU64(static_cast<uint64_t>(entry.ModifiedTimeTicks));
        }
        scannedMods.push_back(std::move(scanned));
    }

    // Fast-path bypass: zero runtime overhead if no enabled mod touches romfs/
    // and no virtual RomFS overlay builder or warm planner is registered.
    if (!hasAnyRomFsEntry && options.BuildVirtualFiles == nullptr &&
        options.PlanBootWarmRanges == nullptr) {
        return nullptr;
    }

    // Phase 2: Parse base RomFS IVFC Level-3 tree.
    BaseRomFsReader baseReader;
    if (!baseReader.Open(options, error)) {
        return nullptr;
    }
    VirtualDirNode root;
    std::set<std::u16string> baseFileKeys;
    if (!ParseBaseRomFsTree(baseReader, options.BaseRomFsOffset,
                            options.BaseRomFsSize, root, baseFileKeys, error)) {
        return nullptr;
    }

    // Phase 2b: Apply optional title-synthesized virtual RomFS files (derived
    // purely from the user's own base RomFS; user mods below override these)
    // and optionally plan background RomFS warm ranges from the same parsed tree.
    struct BaseViewCtx {
        VirtualDirNode* Root = nullptr;
        BaseRomFsReader* Reader = nullptr;
    } viewCtx{&root, &baseReader};

    StarboardCtr::TitleRomFsReader titleReader{};
    titleReader.Context = &viewCtx;
    titleReader.LocateFile = [](void* rawCtx, std::string_view path,
                                uint64_t* outOffset, uint64_t* outSize) -> bool {
        auto* ctx = static_cast<BaseViewCtx*>(rawCtx);
        std::vector<std::u16string> parts;
        if (!SplitVirtualRomFsPath(path, parts)) {
            return false;
        }
        const std::span<const std::u16string> dirParts(parts.data(), parts.size() - 1U);
        VirtualDirNode* dir = FindDir(*ctx->Root, dirParts);
        if (dir == nullptr) {
            return false;
        }
        const auto it = dir->Files.find(parts.back());
        if (it == dir->Files.end()) {
            return false;
        }
        if (it->second.Source == CtrLayeredRomFs::ExtentSource::BaseRomFs) {
            if (outOffset != nullptr) *outOffset = it->second.BaseAbsoluteOffset;
            if (outSize != nullptr) *outSize = it->second.Size;
            return true;
        }
        if (it->second.Source == CtrLayeredRomFs::ExtentSource::LazyMemory &&
            it->second.BaseFallbackSize > 0U) {
            // Lazy virtual files synthesize on demand from base RomFS bytes, so
            // exposing the shadowed base file range lets PlanBootWarmRanges warm
            // underlying backing blocks into the shared RomFS cache while still
            // omitting RAM-resident MemoryBuffer files.
            if (outOffset != nullptr) *outOffset = it->second.BaseFallbackOffset;
            if (outSize != nullptr) *outSize = it->second.BaseFallbackSize;
            return true;
        }
        return false;
    };
    titleReader.ReadRange = [](void* rawCtx, uint64_t absOffset,
                               std::span<uint8_t> dst) -> bool {
        auto* ctx = static_cast<BaseViewCtx*>(rawCtx);
        return ctx->Reader->ReadAt(absOffset, dst);
    };
    titleReader.ListFiles = [](void* rawCtx, std::string_view dirPrefix,
                               std::vector<std::string>& outPaths) {
        auto* ctx = static_cast<BaseViewCtx*>(rawCtx);
        CollectBaseRomFsPaths(*ctx->Root, {}, dirPrefix, outPaths);
    };

    bool hasAnyVirtualFile = false;
    if (options.BuildVirtualFiles != nullptr) {
        std::vector<StarboardCtr::TitleVirtualRomFsFile> virtualFiles;
        options.BuildVirtualFiles(titleReader, virtualFiles);
        uint32_t virtualOrder = 0U;
        for (auto& vf : virtualFiles) {
            ++virtualOrder;
            std::vector<std::u16string> parts;
            if (!SplitVirtualRomFsPath(vf.Path, parts)) {
                continue;
            }
            const bool isStatic = !vf.StaticData.empty();
            if (!isStatic && (!vf.LazyGenerator || vf.VirtualSize == 0U)) {
                continue;
            }
            const std::span<const std::u16string> dirParts(parts.data(), parts.size() - 1U);
            VirtualDirNode* dir = EnsureDir(root, dirParts);
            const std::u16string& fileName = parts.back();
            dir->Subdirs.erase(fileName);

            uint64_t prevBaseOffset = 0U;
            uint64_t prevBaseSize = 0U;
            if (const auto existingIt = dir->Files.find(fileName); existingIt != dir->Files.end()) {
                if (existingIt->second.Source == ExtentSource::BaseRomFs) {
                    prevBaseOffset = existingIt->second.BaseAbsoluteOffset;
                    prevBaseSize = existingIt->second.Size;
                } else if (existingIt->second.BaseFallbackSize > 0U) {
                    prevBaseOffset = existingIt->second.BaseFallbackOffset;
                    prevBaseSize = existingIt->second.BaseFallbackSize;
                }
            }

            VirtualFileNode fileNode;
            fileNode.Modified = true;
            fileNode.Patched = true;
            if (isStatic) {
                fileNode.Source = ExtentSource::MemoryBuffer;
                fileNode.Size = vf.StaticData.size();
                fileNode.MemoryData = std::move(vf.StaticData);
            } else {
                fileNode.Source = ExtentSource::LazyMemory;
                fileNode.Size = vf.VirtualSize;
                fileNode.BaseFallbackOffset = prevBaseOffset;
                fileNode.BaseFallbackSize = prevBaseSize;
                fileNode.LazyGenerator = std::move(vf.LazyGenerator);
                fileNode.PrefetchGroup = vf.PrefetchGroup;
                fileNode.PrefetchOrder = virtualOrder;
                fileNode.PrefetchNeighborPaths = std::move(vf.PrefetchNeighborPaths);
            }
            hasher.UpdateString("virtual");
            hasher.UpdateString(vf.Path);
            hasher.UpdateU64(fileNode.Size);
            dir->Files[fileName] = std::move(fileNode);
            hasAnyVirtualFile = true;
        }
    }
    if (options.PlanBootWarmRanges != nullptr && outWarmRanges != nullptr) {
        outWarmRanges->clear();
        uint64_t syncPrefixBytes = 0U;
        options.PlanBootWarmRanges(titleReader, *outWarmRanges, &syncPrefixBytes);
        if (outWarmSyncPrefixBytes != nullptr) {
            *outWarmSyncPrefixBytes = syncPrefixBytes;
        }
    }
    if (!hasAnyRomFsEntry && !hasAnyVirtualFile) {
        return nullptr;
    }

    // Phase 3: Apply mods in apply order (lowest -> highest priority).
    for (const auto& scanned : scannedMods) {
        if (scanned.RomFsEntries.empty()) {
            continue;
        }
        std::vector<ClassifiedModEntry> regularEntries;
        std::vector<ClassifiedModEntry> patchEntries;
        std::vector<ClassifiedModEntry> deleteEntries;
        for (const auto& hostEntry : scanned.RomFsEntries) {
            auto classified = ClassifyRomFsEntry(hostEntry);
            if (!classified.has_value()) {
                continue;
            }
            switch (classified->Action) {
            case ModFileAction::ReplaceOrAdd:
                regularEntries.push_back(std::move(*classified));
                break;
            case ModFileAction::IpsPatch:
            case ModFileAction::BpsPatch:
                patchEntries.push_back(std::move(*classified));
                break;
            case ModFileAction::DeleteMarker:
                deleteEntries.push_back(std::move(*classified));
                break;
            }
        }

        // 3a. Regular file replacements & additions.
        for (const auto& item : regularEntries) {
            const std::span<const std::u16string> dirParts(
                item.TargetComponents.data(), item.TargetComponents.size() - 1U);
            VirtualDirNode* dir = EnsureDir(root, dirParts);
            const std::u16string& fileName = item.TargetComponents.back();
            // If a directory previously existed with this exact name, replace cleanly.
            dir->Subdirs.erase(fileName);

            VirtualFileNode fileNode;
            fileNode.Source = ExtentSource::HostFile;
            fileNode.Size = item.HostEntry->FileSize;
            fileNode.HostPath = item.HostEntry->HostPath;
            fileNode.Modified = true;
            fileNode.Patched = false;
            dir->Files[fileName] = std::move(fileNode);
        }

        // 3b. Sidecar .ips / .bps binary patches applied against current bytes.
        for (const auto& item : patchEntries) {
            const std::span<const std::u16string> dirParts(
                item.TargetComponents.data(), item.TargetComponents.size() - 1U);
            VirtualDirNode* dir = FindDir(root, dirParts);
            if (dir == nullptr) {
                SetError(error, "Patch target directory not found in RomFS: " +
                                    item.HostEntry->RelativeGenericUtf8);
                return nullptr;
            }
            const std::u16string& fileName = item.TargetComponents.back();
            const auto fileIt = dir->Files.find(fileName);
            if (fileIt == dir->Files.end()) {
                SetError(error, "Patch target file not found in RomFS: " +
                                    item.HostEntry->RelativeGenericUtf8);
                return nullptr;
            }

            std::vector<uint8_t> sourceBytes;
            if (!ReadCurrentVirtualFileBytes(fileIt->second, baseReader,
                                             &sourceBytes, error)) {
                return nullptr;
            }
            std::vector<uint8_t> patchBytes;
            if (!ReadWholeHostFile(item.HostEntry->HostPath, kMaxPatchBufferBytes,
                                   &patchBytes, error)) {
                return nullptr;
            }

            std::vector<uint8_t> patchedBytes;
            std::string patchError;
            const bool ok =
                (item.Action == ModFileAction::IpsPatch)
                    ? ApplyIpsPatch(sourceBytes, patchBytes, &patchedBytes, &patchError)
                    : ApplyBpsPatch(sourceBytes, patchBytes, &patchedBytes, &patchError);
            if (!ok) {
                SetError(error, "Failed to apply patch " +
                                    item.HostEntry->RelativeGenericUtf8 + ": " +
                                    patchError);
                return nullptr;
            }

            VirtualFileNode patchedNode;
            patchedNode.Source = ExtentSource::MemoryBuffer;
            patchedNode.Size = patchedBytes.size();
            patchedNode.MemoryData = std::move(patchedBytes);
            patchedNode.Modified = true;
            patchedNode.Patched = true;
            fileIt->second = std::move(patchedNode);
        }

        // 3c. Deletion markers (<rel>.delete).
        for (const auto& item : deleteEntries) {
            const std::span<const std::u16string> dirParts(
                item.TargetComponents.data(), item.TargetComponents.size() - 1U);
            VirtualDirNode* dir = FindDir(root, dirParts);
            if (dir == nullptr) {
                continue;
            }
            const std::u16string& targetName = item.TargetComponents.back();
            if (dir->Files.erase(targetName) == 0U) {
                dir->Subdirs.erase(targetName);
            }
        }
    }

    // Phase 4: Flatten surviving tree, compute stats, and build compact Level-3 metadata.
    std::vector<FlatDirRecord> flatDirs;
    std::vector<FlatFileRecord> flatFiles;
    size_t survivingBaseFiles = 0U;
    size_t overriddenCount = 0U;
    size_t addedCount = 0U;
    size_t patchedCount = 0U;

    const auto flatten = [&](auto&& self, VirtualDirNode& dir, size_t parentIndex,
                             const std::u16string& pathPrefix) -> size_t {
        const size_t myIndex = flatDirs.size();
        flatDirs.push_back(FlatDirRecord{});
        flatDirs[myIndex].Node = &dir;
        flatDirs[myIndex].ParentIndex = parentIndex;

        for (auto& [fileName, fileNode] : dir.Files) {
            std::u16string fullKey = pathPrefix;
            fullKey.push_back(u'/');
            fullKey.append(fileName);
            const bool wasInBase = baseFileKeys.contains(fullKey);
            if (wasInBase) {
                ++survivingBaseFiles;
                if (fileNode.Modified) {
                    ++overriddenCount;
                }
            } else {
                ++addedCount;
            }
            if (fileNode.Patched) {
                ++patchedCount;
            }

            const size_t fileIndex = flatFiles.size();
            FlatFileRecord fileRec;
            fileRec.Name = fileName;
            fileRec.FullKey = std::move(fullKey);
            fileRec.Node = &fileNode;
            fileRec.ParentDirIndex = myIndex;
            flatFiles.push_back(std::move(fileRec));
            flatDirs[myIndex].FileIndices.push_back(fileIndex);
        }

        for (auto& [childName, childPtr] : dir.Subdirs) {
            std::u16string childPrefix = pathPrefix;
            childPrefix.push_back(u'/');
            childPrefix.append(childName);
            const size_t childIndex = self(self, *childPtr, myIndex, childPrefix);
            flatDirs[myIndex].ChildIndices.push_back(childIndex);
        }

        return myIndex;
    };

    (void)flatten(flatten, root, 0U, std::u16string{});

    // Assign metadata byte offsets (each entry 4-byte aligned).
    uint64_t dirMetaSize64 = 0U;
    for (auto& dirRec : flatDirs) {
        if (dirMetaSize64 > std::numeric_limits<uint32_t>::max()) {
            SetError(error, "Rebuilt RomFS directory metadata table exceeds 4 GiB");
            return nullptr;
        }
        dirRec.TableOffset = static_cast<uint32_t>(dirMetaSize64);
        const uint64_t nameBytes = static_cast<uint64_t>(dirRec.Node->Name.size()) * 2U;
        dirMetaSize64 += AlignUp64(kRomFsDirEntryFixedSize + nameBytes, 4ULL);
    }

    uint64_t fileMetaSize64 = 0U;
    for (auto& fileRec : flatFiles) {
        if (fileMetaSize64 > std::numeric_limits<uint32_t>::max()) {
            SetError(error, "Rebuilt RomFS file metadata table exceeds 4 GiB");
            return nullptr;
        }
        fileRec.TableOffset = static_cast<uint32_t>(fileMetaSize64);
        const uint64_t nameBytes = static_cast<uint64_t>(fileRec.Name.size()) * 2U;
        fileMetaSize64 += AlignUp64(kRomFsFileEntryFixedSize + nameBytes, 4ULL);
    }

    // Wire parent/child/sibling links.
    for (auto& dirRec : flatDirs) {
        if (!dirRec.ChildIndices.empty()) {
            dirRec.ChildOffset = flatDirs[dirRec.ChildIndices.front()].TableOffset;
            for (size_t i = 0U; i + 1U < dirRec.ChildIndices.size(); ++i) {
                flatDirs[dirRec.ChildIndices[i]].SiblingOffset =
                    flatDirs[dirRec.ChildIndices[i + 1U]].TableOffset;
            }
        }
        if (!dirRec.FileIndices.empty()) {
            dirRec.FirstFileOffset = flatFiles[dirRec.FileIndices.front()].TableOffset;
            for (size_t i = 0U; i + 1U < dirRec.FileIndices.size(); ++i) {
                flatFiles[dirRec.FileIndices[i]].SiblingOffset =
                    flatFiles[dirRec.FileIndices[i + 1U]].TableOffset;
            }
        }
    }

    // Build hash tables (exact CTR RomFS hash + bucket sizing).
    const uint32_t dirBucketCount =
        CalcCtrRomFsHashBucketCount(static_cast<uint32_t>(flatDirs.size()));
    const uint32_t fileBucketCount =
        CalcCtrRomFsHashBucketCount(static_cast<uint32_t>(flatFiles.size()));

    std::vector<uint32_t> dirHashTable(dirBucketCount, kInvalidRomFsOffset);
    for (size_t i = 0U; i < flatDirs.size(); ++i) {
        auto& dirRec = flatDirs[i];
        const uint32_t parentOffset =
            (i == 0U) ? 0U : flatDirs[dirRec.ParentIndex].TableOffset;
        const uint32_t hash = CalcCtrRomFsPathHash(parentOffset, dirRec.Node->Name);
        const uint32_t bucket = hash % dirBucketCount;
        dirRec.HashSiblingOffset = dirHashTable[bucket];
        dirHashTable[bucket] = dirRec.TableOffset;
    }

    std::vector<uint32_t> fileHashTable(fileBucketCount, kInvalidRomFsOffset);
    for (auto& fileRec : flatFiles) {
        const uint32_t parentOffset = flatDirs[fileRec.ParentDirIndex].TableOffset;
        const uint32_t hash = CalcCtrRomFsPathHash(parentOffset, fileRec.Name);
        const uint32_t bucket = hash % fileBucketCount;
        fileRec.HashSiblingOffset = fileHashTable[bucket];
        fileHashTable[bucket] = fileRec.TableOffset;
    }

    // Compute Level-3 header section layout.
    const uint64_t dirHashOffset64 = kRomFsLevel3HeaderSize;
    const uint64_t dirHashLength64 = static_cast<uint64_t>(dirBucketCount) * 4ULL;
    const uint64_t dirMetaOffset64 = dirHashOffset64 + dirHashLength64;
    const uint64_t fileHashOffset64 = dirMetaOffset64 + dirMetaSize64;
    const uint64_t fileHashLength64 = static_cast<uint64_t>(fileBucketCount) * 4ULL;
    const uint64_t fileMetaOffset64 = fileHashOffset64 + fileHashLength64;
    const uint64_t fileDataOffset64 = AlignUp64(fileMetaOffset64 + fileMetaSize64, 16ULL);

    if (fileDataOffset64 > std::numeric_limits<uint32_t>::max()) {
        SetError(error, "Rebuilt RomFS metadata exceeds 32-bit Level-3 header limit");
        return nullptr;
    }

    const uint32_t dirHashOffset = static_cast<uint32_t>(dirHashOffset64);
    const uint32_t dirHashLength = static_cast<uint32_t>(dirHashLength64);
    const uint32_t dirMetaOffset = static_cast<uint32_t>(dirMetaOffset64);
    const uint32_t dirMetaLength = static_cast<uint32_t>(dirMetaSize64);
    const uint32_t fileHashOffset = static_cast<uint32_t>(fileHashOffset64);
    const uint32_t fileHashLength = static_cast<uint32_t>(fileHashLength64);
    const uint32_t fileMetaOffset = static_cast<uint32_t>(fileMetaOffset64);
    const uint32_t fileMetaLength = static_cast<uint32_t>(fileMetaSize64);
    const uint32_t fileDataOffset = static_cast<uint32_t>(fileDataOffset64);

    // Assign 16-byte-aligned virtual extents and compact host paths / patched buffers.
    std::shared_ptr<CtrLayeredRomFs> instance(new CtrLayeredRomFs());
    instance->mBaseRomFsPath = options.BaseRomFsPath;
    if (options.RuntimeBaseRomFsFile != nullptr) {
        instance->mBaseRomFsFile = options.RuntimeBaseRomFsFile;
    } else if (baseReader.File != nullptr) {
        instance->mBaseRomFsFile = baseReader.File;
    } else if (!options.BaseRomFsPath.empty()) {
        instance->mBaseRomFsFile = CreateCachedCtrRomFsBackingFile(options.BaseRomFsPath);
    }
    instance->mFingerprint = hasher.Hash;
    instance->mOverriddenFileCount = overriddenCount;
    instance->mAddedFileCount = addedCount;
    instance->mDeletedFileCount =
        baseFileKeys.size() >= survivingBaseFiles
            ? (baseFileKeys.size() - survivingBaseFiles)
            : 0U;
    instance->mPatchedFileCount = patchedCount;
    instance->mExeFsOverrideDirectories = CollectCtrExeFsOverrideDirectories(enabledMods);
    instance->mActiveModNames.reserve(enabledMods.size());
    for (const auto& mod : enabledMods) {
        instance->mActiveModNames.push_back(mod.Name);
    }

    instance->mLazyBufferCacheMaxBytes =
        (options.LazyBufferCacheMaxBytes != 0U) ? options.LazyBufferCacheMaxBytes
                                                : kDefaultLazyBufferCacheMaxBytes;

    uint64_t dataCursor = 0U;
    instance->mExtents.reserve(flatFiles.size());
    std::map<std::u16string, size_t> lazyIndexByKey;
    std::vector<std::vector<std::string>> rawLazyNeighborPaths;
    for (auto& fileRec : flatFiles) {
        fileRec.DataOffset = dataCursor;
        VirtualFileNode& node = *fileRec.Node;
        if (node.Size > 0U) {
            RomFsExtent ext;
            ext.VirtualOffset = fileDataOffset64 + dataCursor;
            ext.Length = node.Size;
            ext.Source = node.Source;
            switch (node.Source) {
            case ExtentSource::BaseRomFs:
                ext.SourceOffset = node.BaseAbsoluteOffset;
                break;
            case ExtentSource::HostFile:
                ext.SourceIndex = instance->mHostFilePaths.size();
                instance->mHostFilePaths.push_back(std::move(node.HostPath));
                break;
            case ExtentSource::MemoryBuffer:
                ext.SourceIndex = instance->mMemoryBuffers.size();
                instance->mMemoryBuffers.push_back(std::move(node.MemoryData));
                break;
            case ExtentSource::LazyMemory: {
                const size_t genIdx = instance->mLazyGenerators.size();
                ext.SourceIndex = genIdx;
                instance->mLazyGenerators.push_back(std::move(node.LazyGenerator));
                LazyPrefetchMeta pfMeta{};
                pfMeta.ExpectedLength = node.Size;
                pfMeta.Group = node.PrefetchGroup;
                pfMeta.GroupIndex = 0U;
                pfMeta.PositionInGroup = node.PrefetchOrder;
                instance->mLazyPrefetchMeta.push_back(std::move(pfMeta));
                lazyIndexByKey.emplace(fileRec.FullKey, genIdx);
                rawLazyNeighborPaths.push_back(std::move(node.PrefetchNeighborPaths));
                break;
            }
            }
            instance->mExtents.push_back(ext);
            dataCursor = AlignUp64(dataCursor + node.Size, 16ULL);
        }
    }
    instance->mLazyInFlight.assign(instance->mLazyGenerators.size(), 0U);
    if (!instance->mLazyPrefetchMeta.empty()) {
        for (size_t idx = 0U; idx < rawLazyNeighborPaths.size(); ++idx) {
            auto& resolved = instance->mLazyPrefetchMeta[idx].NeighborGenerators;
            for (const std::string& rawPath : rawLazyNeighborPaths[idx]) {
                if (resolved.size() >= kMaxLazyPrefetchNeighbors) {
                    break;
                }
                const auto normKey = NormalizeVirtualRomFsKey(rawPath);
                if (!normKey.has_value()) {
                    continue;
                }
                const auto targetIt = lazyIndexByKey.find(*normKey);
                if (targetIt == lazyIndexByKey.end() || targetIt->second == idx) {
                    continue;
                }
                if (std::find(resolved.begin(), resolved.end(), targetIt->second) != resolved.end()) {
                    continue;
                }
                resolved.push_back(targetIt->second);
            }
        }
        std::map<uint32_t, std::vector<std::pair<uint32_t, size_t>>> grouped;
        for (size_t idx = 0U; idx < instance->mLazyPrefetchMeta.size(); ++idx) {
            const uint32_t grp = instance->mLazyPrefetchMeta[idx].Group;
            if (grp != 0U) {
                grouped[grp].push_back({instance->mLazyPrefetchMeta[idx].PositionInGroup, idx});
            }
        }
        for (auto& [grpId, members] : grouped) {
            (void)grpId;
            std::sort(members.begin(), members.end());
            const uint32_t groupVecIdx = static_cast<uint32_t>(instance->mLazyPrefetchGroups.size());
            std::vector<size_t> ordered;
            ordered.reserve(members.size());
            for (size_t pos = 0U; pos < members.size(); ++pos) {
                const size_t genIdx = members[pos].second;
                ordered.push_back(genIdx);
                instance->mLazyPrefetchMeta[genIdx].GroupIndex = groupVecIdx;
                instance->mLazyPrefetchMeta[genIdx].PositionInGroup = static_cast<uint32_t>(pos);
            }
            instance->mLazyPrefetchGroups.push_back(std::move(ordered));
        }
    }

    // Serialize mMetadata.
    auto& meta = instance->mMetadata;
    meta.reserve(fileDataOffset);

    // 40-byte Level-3 header.
    PushLe32(meta, kRomFsLevel3HeaderSize);
    PushLe32(meta, dirHashOffset);
    PushLe32(meta, dirHashLength);
    PushLe32(meta, dirMetaOffset);
    PushLe32(meta, dirMetaLength);
    PushLe32(meta, fileHashOffset);
    PushLe32(meta, fileHashLength);
    PushLe32(meta, fileMetaOffset);
    PushLe32(meta, fileMetaLength);
    PushLe32(meta, fileDataOffset);

    // Directory hash table.
    for (const uint32_t entry : dirHashTable) {
        PushLe32(meta, entry);
    }

    // Directory metadata table.
    for (size_t i = 0U; i < flatDirs.size(); ++i) {
        const auto& dirRec = flatDirs[i];
        const uint32_t parentOffset =
            (i == 0U) ? 0U : flatDirs[dirRec.ParentIndex].TableOffset;
        PushLe32(meta, parentOffset);
        PushLe32(meta, dirRec.SiblingOffset);
        PushLe32(meta, dirRec.ChildOffset);
        PushLe32(meta, dirRec.FirstFileOffset);
        PushLe32(meta, dirRec.HashSiblingOffset);
        PushLe32(meta, static_cast<uint32_t>(dirRec.Node->Name.size() * 2U));
        PushUtf16NamePadded4(meta, dirRec.Node->Name);
    }

    // File hash table.
    for (const uint32_t entry : fileHashTable) {
        PushLe32(meta, entry);
    }

    // File metadata table.
    for (const auto& fileRec : flatFiles) {
        const uint32_t parentOffset = flatDirs[fileRec.ParentDirIndex].TableOffset;
        PushLe32(meta, parentOffset);
        PushLe32(meta, fileRec.SiblingOffset);
        PushLe64(meta, fileRec.DataOffset);
        PushLe64(meta, fileRec.Node->Size);
        PushLe32(meta, fileRec.HashSiblingOffset);
        PushLe32(meta, static_cast<uint32_t>(fileRec.Name.size() * 2U));
        PushUtf16NamePadded4(meta, fileRec.Name);
    }

    // Pad metadata buffer to 16-byte-aligned FileDataOffset.
    meta.resize(fileDataOffset, 0U);
    instance->mTotalSize = fileDataOffset64 + dataCursor;

    return instance;
}

bool CtrLayeredRomFs::ReadBaseRomFsBytes(uint64_t absoluteOffset,
                                         std::span<uint8_t> dst) {
    if (dst.empty()) {
        return true;
    }
    if (mBaseRomFsFile == nullptr && !mBaseRomFsPath.empty()) {
        std::scoped_lock lock(mBaseStreamMutex);
        if (mBaseRomFsFile == nullptr) {
            mBaseRomFsFile = CreateCachedCtrRomFsBackingFile(mBaseRomFsPath);
        }
    }
    if (mBaseRomFsFile != nullptr) {
        uint32_t returned = 0U;
        return mBaseRomFsFile->Read(absoluteOffset, dst, &returned) &&
               returned == dst.size();
    }
    if (absoluteOffset >
            static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
        dst.size() >
            static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
        return false;
    }
    std::scoped_lock lock(mBaseStreamMutex);
    if (!mBaseStream.is_open()) {
        mBaseStream.clear();
        mBaseStream.open(mBaseRomFsPath, std::ios::binary);
        if (!mBaseStream.is_open()) {
            return false;
        }
    }
    mBaseStream.clear();
    mBaseStream.seekg(static_cast<std::streamoff>(absoluteOffset), std::ios::beg);
    if (!mBaseStream) {
        return false;
    }
    mBaseStream.read(reinterpret_cast<char*>(dst.data()),
                     static_cast<std::streamsize>(dst.size()));
    return static_cast<bool>(mBaseStream) &&
           static_cast<size_t>(mBaseStream.gcount()) == dst.size();
}

bool CtrLayeredRomFs::ReadHostFileBytes(size_t pathIndex, uint64_t fileOffset,
                                        std::span<uint8_t> dst) {
    if (dst.empty()) {
        return true;
    }
    if (pathIndex >= mHostFilePaths.size() ||
        fileOffset >
            static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
        dst.size() >
            static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
        return false;
    }

    std::scoped_lock lock(mHostStreamMutex);
    CachedHostStream* chosen = nullptr;
    for (auto& slot : mHostStreamCache) {
        if (slot.PathIndex == pathIndex && slot.Stream.is_open()) {
            chosen = &slot;
            break;
        }
    }
    if (chosen == nullptr) {
        for (auto& slot : mHostStreamCache) {
            if (!slot.Stream.is_open()) {
                chosen = &slot;
                break;
            }
            if (chosen == nullptr || slot.LastUse < chosen->LastUse) {
                chosen = &slot;
            }
        }
        if (chosen->Stream.is_open()) {
            chosen->Stream.close();
        }
        chosen->Stream.clear();
        chosen->Stream.open(mHostFilePaths[pathIndex], std::ios::binary);
        if (!chosen->Stream.is_open()) {
            chosen->PathIndex = static_cast<size_t>(-1);
            return false;
        }
        chosen->PathIndex = pathIndex;
    }
    chosen->LastUse = ++mHostStreamUseCounter;
    chosen->Stream.clear();
    chosen->Stream.seekg(static_cast<std::streamoff>(fileOffset), std::ios::beg);
    if (!chosen->Stream) {
        return false;
    }
    chosen->Stream.read(reinterpret_cast<char*>(dst.data()),
                        static_cast<std::streamsize>(dst.size()));
    return static_cast<bool>(chosen->Stream) &&
           static_cast<size_t>(chosen->Stream.gcount()) == dst.size();
}

CtrLayeredRomFs::~CtrLayeredRomFs() {
    {
        std::lock_guard<std::mutex> lock(mPrefetchMutex);
        mPrefetchStop = true;
        mPrefetchQueue.clear();
    }
    mPrefetchCv.notify_all();
    if (mPrefetchThread.joinable()) {
        mPrefetchThread.join();
    }
}

uint64_t CtrLayeredRomFs::LazyBufferCacheBytes() const noexcept {
    std::lock_guard<std::mutex> lock(mLazyBufferMutex);
    return mLazyBufferCacheBytes;
}

size_t CtrLayeredRomFs::LazyBufferCacheEntryCount() const noexcept {
    std::lock_guard<std::mutex> lock(mLazyBufferMutex);
    size_t count = 0U;
    for (const auto& slot : mLazyBufferCache) {
        if (slot.GeneratorIndex != static_cast<size_t>(-1)) {
            ++count;
        }
    }
    return count;
}

bool CtrLayeredRomFs::CanAdmitPrefetchLocked(uint64_t incomingBytes,
                                             uint64_t prefetchEpoch) const noexcept {
    if (incomingBytes > mLazyBufferCacheMaxBytes) {
        return false;
    }
    uint64_t protectedBytes = 0U;
    size_t protectedSlots = 0U;
    for (const auto& slot : mLazyBufferCache) {
        if (slot.GeneratorIndex == static_cast<size_t>(-1)) {
            continue;
        }
        const bool isProtected =
            slot.GeneratorIndex == mLastDemandGenerator ||
            (prefetchEpoch != 0U && slot.PrefetchEpoch == prefetchEpoch);
        if (isProtected) {
            protectedBytes += slot.Data.size();
            ++protectedSlots;
        }
    }
    if (protectedSlots >= kLazyBufferCacheSlots) {
        return false;
    }
    return protectedBytes + incomingBytes <= mLazyBufferCacheMaxBytes;
}

void CtrLayeredRomFs::EvictLazyBuffersForLocked(uint64_t incomingBytes,
                                                bool isDemandRead,
                                                uint64_t prefetchEpoch) noexcept {
    const auto pickVictim = [&]() -> CachedLazyBuffer* {
        CachedLazyBuffer* victim = nullptr;
        for (auto& slot : mLazyBufferCache) {
            if (slot.GeneratorIndex == static_cast<size_t>(-1)) {
                continue;
            }
            if (!isDemandRead) {
                if (slot.GeneratorIndex == mLastDemandGenerator ||
                    (prefetchEpoch != 0U && slot.PrefetchEpoch == prefetchEpoch)) {
                    continue;
                }
            }
            if (victim == nullptr || slot.LastUse < victim->LastUse) {
                victim = &slot;
            }
        }
        return victim;
    };

    const auto evictSlot = [&](CachedLazyBuffer* victim) {
        const uint64_t bytes = victim->Data.size();
        mLazyBufferCacheBytes =
            (mLazyBufferCacheBytes >= bytes) ? (mLazyBufferCacheBytes - bytes) : 0U;
        victim->GeneratorIndex = static_cast<size_t>(-1);
        victim->LastUse = 0U;
        victim->PrefetchEpoch = 0U;
        std::vector<uint8_t>().swap(victim->Data);
    };

    while (mLazyBufferCacheBytes > 0U &&
           mLazyBufferCacheBytes + incomingBytes > mLazyBufferCacheMaxBytes) {
        CachedLazyBuffer* victim = pickVictim();
        if (victim == nullptr) {
            break;
        }
        evictSlot(victim);
    }

    bool hasEmpty = false;
    for (const auto& slot : mLazyBufferCache) {
        if (slot.GeneratorIndex == static_cast<size_t>(-1)) {
            hasEmpty = true;
            break;
        }
    }
    if (!hasEmpty) {
        if (CachedLazyBuffer* victim = pickVictim(); victim != nullptr) {
            evictSlot(victim);
        }
    }
}

void CtrLayeredRomFs::SetLazyPrefetchSettleDelay(std::chrono::milliseconds delay) noexcept {
    const auto clamped = delay.count() > 0 ? delay : std::chrono::milliseconds{0};
    {
        std::lock_guard<std::mutex> lock(mPrefetchMutex);
        mPrefetchSettleDelay = clamped;
        if (clamped.count() == 0) {
            mPrefetchNotBefore = {};
        } else if (!mPrefetchQueue.empty()) {
            mPrefetchNotBefore = std::chrono::steady_clock::now() + clamped;
        }
    }
    mPrefetchCv.notify_all();
}

std::chrono::milliseconds CtrLayeredRomFs::LazyPrefetchSettleDelay() const noexcept {
    std::lock_guard<std::mutex> lock(mPrefetchMutex);
    return mPrefetchSettleDelay;
}

void CtrLayeredRomFs::LazyPrefetchWorkerMain() {
#if defined(__SWITCH__)
    (void)svcSetThreadCoreMask(threadGetCurHandle(), 2, 0x6U);
    (void)svcSetThreadPriority(threadGetCurHandle(), 0x3B);
#endif
    for (;;) {
        PrefetchWorkItem item{};
        bool hasMore = false;
        {
            std::unique_lock<std::mutex> lock(mPrefetchMutex);
            for (;;) {
                mPrefetchCv.wait(lock, [this]() { return mPrefetchStop || !mPrefetchQueue.empty(); });
                if (mPrefetchStop) {
                    return;
                }
                if (mPrefetchSettleDelay.count() > 0) {
                    const auto now = std::chrono::steady_clock::now();
                    if (now < mPrefetchNotBefore) {
                        const auto deadline = mPrefetchNotBefore;
                        mPrefetchCv.wait_until(lock, deadline, [this, deadline]() {
                            return mPrefetchStop || mPrefetchQueue.empty() ||
                                   mPrefetchNotBefore != deadline;
                        });
                        if (mPrefetchStop) {
                            return;
                        }
                        continue;
                    }
                }
                break;
            }
            item = mPrefetchQueue.front();
            mPrefetchQueue.pop_front();
            hasMore = !mPrefetchQueue.empty();
        }
        if (item.GeneratorIndex < mLazyPrefetchMeta.size()) {
            (void)ReadOrCacheLazyBuffer(
                item.GeneratorIndex, mLazyPrefetchMeta[item.GeneratorIndex].ExpectedLength,
                0U, {}, /*copyOut=*/false, /*isDemandRead=*/false,
                /*triggerPrefetch=*/false, item.Epoch);
        }
        if (hasMore) {
#if defined(__SWITCH__)
            svcSleepThread(1000000LL);
#else
            std::this_thread::yield();
#endif
        }
    }
}

void CtrLayeredRomFs::EnqueueLazyPrefetchFollowers(size_t generatorIndex) {
    if (generatorIndex >= mLazyPrefetchMeta.size()) {
        return;
    }
    const auto& meta = mLazyPrefetchMeta[generatorIndex];
    const bool hasExplicitNeighbors = !meta.NeighborGenerators.empty();
    constexpr size_t kLookaheadCount = 6U;
    std::array<size_t, kMaxLazyPrefetchNeighbors + kLookaheadCount> candidates{};
    size_t candidateCount = 0U;

    for (const size_t nb : meta.NeighborGenerators) {
        if (candidateCount >= candidates.size()) {
            break;
        }
        if (nb != generatorIndex && nb < mLazyPrefetchMeta.size()) {
            candidates[candidateCount++] = nb;
        }
    }
    if (meta.Group != 0U && meta.GroupIndex < mLazyPrefetchGroups.size()) {
        const auto& group = mLazyPrefetchGroups[meta.GroupIndex];
        for (size_t step = 1U; step <= kLookaheadCount; ++step) {
            const size_t nextPos = static_cast<size_t>(meta.PositionInGroup) + step;
            if (nextPos >= group.size() || candidateCount >= candidates.size()) {
                break;
            }
            const size_t seqCand = group[nextPos];
            if (seqCand == generatorIndex) {
                continue;
            }
            bool dup = false;
            for (size_t k = 0U; k < candidateCount; ++k) {
                if (candidates[k] == seqCand) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                candidates[candidateCount++] = seqCand;
            }
        }
    }
    if (candidateCount == 0U) {
        return;
    }
    bool addedAny = false;
    {
        std::lock_guard<std::mutex> cacheLock(mLazyBufferMutex);
        std::lock_guard<std::mutex> pfLock(mPrefetchMutex);
        if (mPrefetchStop) {
            return;
        }
        uint64_t batchEpoch = 0U;
        if (hasExplicitNeighbors) {
            if (mLastPrefetchSource != generatorIndex) {
                mLastPrefetchSource = generatorIndex;
                ++mPrefetchEpoch;
                mPrefetchQueue.clear();
            }
            batchEpoch = mPrefetchEpoch;
        }
        for (size_t i = 0U; i < candidateCount; ++i) {
            const size_t cand = candidates[i];
            if (cand >= mLazyPrefetchMeta.size()) {
                continue;
            }
            bool hot = (cand < mLazyInFlight.size() && mLazyInFlight[cand] != 0U);
            if (!hot) {
                for (auto& slot : mLazyBufferCache) {
                    if (slot.GeneratorIndex == cand &&
                        slot.Data.size() == mLazyPrefetchMeta[cand].ExpectedLength) {
                        if (batchEpoch != 0U) {
                            slot.PrefetchEpoch = batchEpoch;
                        }
                        hot = true;
                        break;
                    }
                }
            }
            if (hot) {
                continue;
            }
            bool queued = false;
            for (const auto& qItem : mPrefetchQueue) {
                if (qItem.GeneratorIndex == cand) {
                    queued = true;
                    break;
                }
            }
            if (queued) {
                continue;
            }
            mPrefetchQueue.push_back(PrefetchWorkItem{cand, batchEpoch});
            addedAny = true;
        }
        if (mPrefetchSettleDelay.count() > 0 && !mPrefetchQueue.empty()) {
            mPrefetchNotBefore = std::chrono::steady_clock::now() + mPrefetchSettleDelay;
        }
        if (addedAny && !mPrefetchStarted) {
            mPrefetchStarted = true;
            mPrefetchThread = std::thread(&CtrLayeredRomFs::LazyPrefetchWorkerMain, this);
        }
    }
    if (addedAny) {
        mPrefetchCv.notify_one();
    }
}

bool CtrLayeredRomFs::ReadOrCacheLazyBuffer(size_t generatorIndex,
                                            uint64_t expectedLength,
                                            uint64_t fileOffset,
                                            std::span<uint8_t> dst,
                                            bool copyOut,
                                            bool isDemandRead,
                                            bool triggerPrefetch,
                                            uint64_t prefetchEpoch) {
    if (generatorIndex >= mLazyGenerators.size() || !mLazyGenerators[generatorIndex]) {
        return false;
    }
    if (copyOut && (fileOffset > expectedLength || dst.size() > expectedLength - fileOffset)) {
        return false;
    }
    {
        std::unique_lock<std::mutex> lock(mLazyBufferMutex);
        if (isDemandRead) {
            mLastDemandGenerator = generatorIndex;
        }
        for (;;) {
            for (auto& slot : mLazyBufferCache) {
                if (slot.GeneratorIndex == generatorIndex && slot.Data.size() == expectedLength) {
                    if (isDemandRead) {
                        slot.LastUse = ++mLazyBufferUseCounter;
                        slot.PrefetchEpoch = 0U;
                    } else if (prefetchEpoch != 0U && prefetchEpoch > slot.PrefetchEpoch) {
                        slot.PrefetchEpoch = prefetchEpoch;
                    }
                    if (copyOut && !dst.empty()) {
                        std::memcpy(dst.data(),
                                    slot.Data.data() + static_cast<size_t>(fileOffset),
                                    dst.size());
                    }
                    lock.unlock();
                    if (triggerPrefetch) {
                        EnqueueLazyPrefetchFollowers(generatorIndex);
                    }
                    return true;
                }
            }
            if (generatorIndex < mLazyInFlight.size() && mLazyInFlight[generatorIndex] != 0U) {
                if (!isDemandRead) {
                    return true;
                }
                mLazyBufferCv.wait(lock, [this, generatorIndex]() {
                    return mLazyInFlight[generatorIndex] == 0U;
                });
                continue;
            }
            if (!isDemandRead) {
                if (prefetchEpoch != 0U && prefetchEpoch < mPrefetchEpoch) {
                    return true;
                }
                if (!CanAdmitPrefetchLocked(expectedLength, prefetchEpoch)) {
                    return true;
                }
            }
            if (generatorIndex < mLazyInFlight.size()) {
                mLazyInFlight[generatorIndex] = 1U;
            }
            break;
        }
    }
    // Generate outside mLazyBufferMutex so concurrent reads of already-cached
    // lazy files on another thread never wait on background synthesis.
    std::vector<uint8_t> generated;
    StarboardCtr::TitleRomFsReadRangeFn readRange =
        [this](uint64_t absOff, std::span<uint8_t> out) -> bool {
        return ReadBaseRomFsBytes(absOff, out);
    };
    const bool ok = mLazyGenerators[generatorIndex](readRange, generated) &&
                    generated.size() == expectedLength;
    {
        std::lock_guard<std::mutex> lock(mLazyBufferMutex);
        if (generatorIndex < mLazyInFlight.size()) {
            mLazyInFlight[generatorIndex] = 0U;
        }
        if (ok) {
            if (copyOut && !dst.empty()) {
                std::memcpy(dst.data(),
                            generated.data() + static_cast<size_t>(fileOffset),
                            dst.size());
            }
            bool already = false;
            for (auto& slot : mLazyBufferCache) {
                if (slot.GeneratorIndex == generatorIndex && slot.Data.size() == expectedLength) {
                    if (isDemandRead) {
                        slot.LastUse = ++mLazyBufferUseCounter;
                        slot.PrefetchEpoch = 0U;
                    } else if (prefetchEpoch != 0U && prefetchEpoch > slot.PrefetchEpoch) {
                        slot.PrefetchEpoch = prefetchEpoch;
                    }
                    already = true;
                    break;
                }
            }
            if (!already) {
                const bool stalePrefetch =
                    !isDemandRead && prefetchEpoch != 0U && prefetchEpoch < mPrefetchEpoch;
                const bool admit =
                    isDemandRead ||
                    (!stalePrefetch && CanAdmitPrefetchLocked(generated.size(), prefetchEpoch));
                if (admit) {
                    EvictLazyBuffersForLocked(generated.size(), isDemandRead, prefetchEpoch);
                    CachedLazyBuffer* chosen = nullptr;
                    for (auto& slot : mLazyBufferCache) {
                        if (slot.GeneratorIndex == static_cast<size_t>(-1)) {
                            chosen = &slot;
                            break;
                        }
                    }
                    if (chosen != nullptr) {
                        chosen->GeneratorIndex = generatorIndex;
                        chosen->Data = std::move(generated);
                        chosen->LastUse = ++mLazyBufferUseCounter;
                        chosen->PrefetchEpoch = isDemandRead ? 0U : prefetchEpoch;
                        mLazyBufferCacheBytes += chosen->Data.size();
                    }
                }
            }
        }
    }
    mLazyBufferCv.notify_all();
    if (ok && triggerPrefetch) {
        EnqueueLazyPrefetchFollowers(generatorIndex);
    }
    return ok;
}

bool CtrLayeredRomFs::EnsureLazyBufferCached(size_t generatorIndex,
                                             uint64_t expectedLength,
                                             bool triggerPrefetch) {
    return ReadOrCacheLazyBuffer(generatorIndex, expectedLength, 0U, {},
                                 /*copyOut=*/false, /*isDemandRead=*/triggerPrefetch,
                                 triggerPrefetch, 0U);
}

bool CtrLayeredRomFs::ReadLazyMemoryBytes(size_t generatorIndex, uint64_t fileOffset,
                                          uint64_t expectedLength,
                                          std::span<uint8_t> dst) {
    if (dst.empty()) {
        return true;
    }
    return ReadOrCacheLazyBuffer(generatorIndex, expectedLength, fileOffset, dst,
                                 /*copyOut=*/true, /*isDemandRead=*/true,
                                 /*triggerPrefetch=*/true, 0U);
}

bool CtrLayeredRomFs::NeedsAsyncWarm(uint64_t offset, size_t size,
                                     size_t minAsyncBytes) const {
    if (size == 0U || offset >= mTotalSize) {
        return false;
    }
    const size_t toScan = static_cast<size_t>(
        std::min<uint64_t>(size, mTotalSize - offset));
    const size_t baseThreshold = (toScan >= minAsyncBytes) ? 0U : minAsyncBytes;
    size_t done = 0U;
    while (done < toScan) {
        const uint64_t cur = offset + done;
        const size_t remaining = toScan - done;
        if (cur < mMetadata.size()) {
            done += std::min<size_t>(remaining, mMetadata.size() - static_cast<size_t>(cur));
            continue;
        }
        const auto nextIt = std::upper_bound(
            mExtents.begin(), mExtents.end(), cur,
            [](uint64_t pos, const RomFsExtent& ext) {
                return pos < ext.VirtualOffset;
            });
        if (nextIt != mExtents.begin()) {
            const RomFsExtent& ext = *std::prev(nextIt);
            if (cur < ext.VirtualOffset + ext.Length) {
                const uint64_t within = cur - ext.VirtualOffset;
                const size_t chunk = static_cast<size_t>(
                    std::min<uint64_t>(remaining, ext.Length - within));
                switch (ext.Source) {
                case ExtentSource::LazyMemory: {
                    std::lock_guard<std::mutex> lock(mLazyBufferMutex);
                    bool hot = false;
                    for (const auto& slot : mLazyBufferCache) {
                        if (slot.GeneratorIndex == ext.SourceIndex &&
                            slot.Data.size() == ext.Length) {
                            hot = true;
                            break;
                        }
                    }
                    if (!hot) {
                        return true;
                    }
                    break;
                }
                case ExtentSource::BaseRomFs:
                    if (mBaseRomFsFile != nullptr &&
                        mBaseRomFsFile->NeedsAsyncWarm(ext.SourceOffset + within, chunk,
                                                       baseThreshold)) {
                        return true;
                    }
                    break;
                case ExtentSource::HostFile:
                    if (toScan >= minAsyncBytes) {
                        return true;
                    }
                    break;
                case ExtentSource::MemoryBuffer:
                    break;
                }
                done += chunk;
                continue;
            }
        }
        const uint64_t gapEnd =
            (nextIt != mExtents.end()) ? nextIt->VirtualOffset : mTotalSize;
        done += static_cast<size_t>(std::min<uint64_t>(remaining, gapEnd - cur));
    }
    return false;
}

bool CtrLayeredRomFs::WarmRange(uint64_t offset, size_t size) {
    if (size == 0U || offset >= mTotalSize) {
        return true;
    }
    const size_t toWarm = static_cast<size_t>(
        std::min<uint64_t>(size, mTotalSize - offset));
    size_t done = 0U;
    bool allOk = true;
    while (done < toWarm) {
        const uint64_t cur = offset + done;
        const size_t remaining = toWarm - done;
        if (cur < mMetadata.size()) {
            done += std::min<size_t>(remaining, mMetadata.size() - static_cast<size_t>(cur));
            continue;
        }
        const auto nextIt = std::upper_bound(
            mExtents.begin(), mExtents.end(), cur,
            [](uint64_t pos, const RomFsExtent& ext) {
                return pos < ext.VirtualOffset;
            });
        if (nextIt != mExtents.begin()) {
            const RomFsExtent& ext = *std::prev(nextIt);
            if (cur < ext.VirtualOffset + ext.Length) {
                const uint64_t within = cur - ext.VirtualOffset;
                const size_t chunk = static_cast<size_t>(
                    std::min<uint64_t>(remaining, ext.Length - within));
                if (ext.Source == ExtentSource::LazyMemory) {
                    if (!EnsureLazyBufferCached(ext.SourceIndex, ext.Length)) {
                        allOk = false;
                    }
                } else if (ext.Source == ExtentSource::BaseRomFs &&
                           mBaseRomFsFile != nullptr) {
                    if (!mBaseRomFsFile->WarmRange(ext.SourceOffset + within, chunk)) {
                        allOk = false;
                    }
                }
                done += chunk;
                continue;
            }
        }
        const uint64_t gapEnd =
            (nextIt != mExtents.end()) ? nextIt->VirtualOffset : mTotalSize;
        done += static_cast<size_t>(std::min<uint64_t>(remaining, gapEnd - cur));
    }
    return allOk;
}

bool CtrLayeredRomFs::PlanPostReadPrefetch(uint64_t readEnd, uint64_t& outOffset,
                                           size_t& outSize) const {
    if (mBaseRomFsFile == nullptr || readEnd <= mMetadata.size() || readEnd >= mTotalSize) {
        return false;
    }
    const auto nextIt = std::upper_bound(
        mExtents.begin(), mExtents.end(), readEnd,
        [](uint64_t pos, const RomFsExtent& ext) {
            return pos < ext.VirtualOffset;
        });
    if (nextIt == mExtents.begin()) {
        return false;
    }
    const RomFsExtent& ext = *std::prev(nextIt);
    if (ext.Source != ExtentSource::BaseRomFs ||
        readEnd <= ext.VirtualOffset || readEnd >= ext.VirtualOffset + ext.Length) {
        return false;
    }
    const uint64_t within = readEnd - ext.VirtualOffset;
    const uint64_t baseEnd = ext.SourceOffset + within;
    uint64_t basePrefetchOff = 0U;
    size_t basePrefetchSz = 0U;
    if (!mBaseRomFsFile->PlanPostReadPrefetch(baseEnd, basePrefetchOff, basePrefetchSz)) {
        return false;
    }
    if (basePrefetchOff < ext.SourceOffset ||
        basePrefetchOff >= ext.SourceOffset + ext.Length) {
        return false;
    }
    const uint64_t extRem = (ext.SourceOffset + ext.Length) - basePrefetchOff;
    outOffset = ext.VirtualOffset + (basePrefetchOff - ext.SourceOffset);
    outSize = static_cast<size_t>(std::min<uint64_t>(basePrefetchSz, extRem));
    return outSize != 0U;
}

bool CtrLayeredRomFs::Read(uint64_t offset, std::span<uint8_t> destination,
                           uint32_t* returnedSize) {
    if (returnedSize != nullptr) {
        *returnedSize = 0U;
    }
    if (offset >= mTotalSize) {
        return true;
    }
    const uint64_t available = mTotalSize - offset;
    const size_t toRead = static_cast<size_t>(
        std::min<uint64_t>(destination.size(), available));

    size_t done = 0U;
    while (done < toRead) {
        const uint64_t cur = offset + done;
        const size_t remaining = toRead - done;

        if (cur < mMetadata.size()) {
            const size_t chunk = std::min<size_t>(
                remaining, mMetadata.size() - static_cast<size_t>(cur));
            std::memcpy(destination.data() + done,
                        mMetadata.data() + static_cast<size_t>(cur), chunk);
            done += chunk;
            continue;
        }

        const auto nextIt = std::upper_bound(
            mExtents.begin(), mExtents.end(), cur,
            [](uint64_t pos, const RomFsExtent& ext) {
                return pos < ext.VirtualOffset;
            });

        if (nextIt != mExtents.begin()) {
            const RomFsExtent& ext = *std::prev(nextIt);
            if (cur < ext.VirtualOffset + ext.Length) {
                const uint64_t within = cur - ext.VirtualOffset;
                const size_t chunk = static_cast<size_t>(
                    std::min<uint64_t>(remaining, ext.Length - within));
                const std::span<uint8_t> slice = destination.subspan(done, chunk);

                bool ok = false;
                switch (ext.Source) {
                case ExtentSource::BaseRomFs:
                    ok = ReadBaseRomFsBytes(ext.SourceOffset + within, slice);
                    break;
                case ExtentSource::HostFile:
                    ok = ReadHostFileBytes(ext.SourceIndex, within, slice);
                    break;
                case ExtentSource::MemoryBuffer:
                    if (ext.SourceIndex < mMemoryBuffers.size() &&
                        within + chunk <= mMemoryBuffers[ext.SourceIndex].size()) {
                        std::memcpy(
                            slice.data(),
                            mMemoryBuffers[ext.SourceIndex].data() +
                                static_cast<size_t>(within),
                            chunk);
                        ok = true;
                    }
                    break;
                case ExtentSource::LazyMemory:
                    ok = ReadLazyMemoryBytes(ext.SourceIndex, within, ext.Length, slice);
                    break;
                }
                if (!ok) {
                    return false;
                }
                done += chunk;
                continue;
            }
        }

        // Alignment padding gap between extents (or trailing alignment padding).
        const uint64_t gapEnd =
            (nextIt != mExtents.end()) ? nextIt->VirtualOffset : mTotalSize;
        const size_t chunk =
            static_cast<size_t>(std::min<uint64_t>(remaining, gapEnd - cur));
        std::memset(destination.data() + done, 0, chunk);
        done += chunk;
    }

    if (returnedSize != nullptr) {
        *returnedSize = static_cast<uint32_t>(done);
    }
    return true;
}

bool CtrLayeredRomFs::Write(uint64_t, std::span<const uint8_t>,
                            uint32_t* writtenSize) {
    if (writtenSize != nullptr) {
        *writtenSize = 0U;
    }
    return false;
}

bool CtrLayeredRomFs::Resize(uint64_t) {
    return false;
}

std::optional<std::filesystem::path>
CtrLayeredRomFs::ResolveExeFsOverride(std::string_view sectionName) const {
    if (!IsValidExeFsSectionName(sectionName)) {
        return std::nullopt;
    }
    for (const auto& dir : mExeFsOverrideDirectories) {
        const auto candidate = dir / std::string(sectionName);
        std::error_code ec;
        if (std::filesystem::is_regular_file(candidate, ec) && !ec) {
            return candidate;
        }
    }
    return std::nullopt;
}

std::shared_ptr<CtrLayeredRomFs> DiscoverAndBuildCtrLayeredRomFs(
    const std::filesystem::path& baseRomFsPath, uint64_t baseRomFsOffset,
    uint64_t baseRomFsSize, const std::filesystem::path& modsRoot,
    const std::filesystem::path& modsConfigPath, std::string* error,
    std::vector<std::filesystem::path>* exeFsOverrideDirectoriesOut) {
    CtrLayeredRomFsBuildOptions options;
    options.BaseRomFsPath = baseRomFsPath;
    options.BaseRomFsOffset = baseRomFsOffset;
    options.BaseRomFsSize = baseRomFsSize;
    options.ModsDirectory = modsRoot;
    options.ModsConfigPath = modsConfigPath;
    auto discovered = DiscoverAndBuildCtrMods(options, error);
    if (exeFsOverrideDirectoriesOut != nullptr) {
        *exeFsOverrideDirectoriesOut =
            std::move(discovered.ExeFsOverrideDirectories);
    }
    return std::move(discovered.RomFs);
}

CtrLayeredRomFsDiscoveryResult
DiscoverAndBuildCtrMods(const CtrLayeredRomFsBuildOptions& options,
                        std::string* error) {
    CtrLayeredRomFsDiscoveryResult result;
    std::string discoverError;
    const auto enabledMods =
        DiscoverCtrMods(options.ModsDirectory, options.ModsConfigPath, &discoverError);
    if (!discoverError.empty()) {
        SetError(error, discoverError);
        return result;
    }
    result.ExeFsOverrideDirectories = CollectCtrExeFsOverrideDirectories(enabledMods);
    result.ActiveModNames.reserve(enabledMods.size());
    for (const auto& mod : enabledMods) {
        result.ActiveModNames.push_back(mod.Name);
    }
    std::string buildError;
    result.RomFs = CtrLayeredRomFs::BuildWithWarmPlan(
        options, enabledMods, &result.BootWarmRanges,
        &result.BootWarmSyncPrefixBytes, &buildError);
    if (!buildError.empty()) {
        result = {};
        SetError(error, buildError);
        return result;
    }
    if (result.RomFs != nullptr) {
        result.Fingerprint = result.RomFs->Fingerprint();
    } else if (!enabledMods.empty()) {
        // Compute a lightweight fingerprint for ExeFS-only mods as well.
        Fnv1a64Hasher hasher;
        hasher.UpdateString("CTR_LAYERED_ROMFS_V1");
        for (const auto& mod : enabledMods) {
            hasher.UpdateString(mod.Name);
            std::vector<ModHostEntry> exefsEntries;
            CollectModSubtreeFiles(mod.ExeFsDirectory, exefsEntries);
            for (const auto& entry : exefsEntries) {
                hasher.UpdateString("exefs");
                hasher.UpdateString(entry.RelativeGenericUtf8);
                hasher.UpdateU64(entry.FileSize);
                hasher.UpdateU64(static_cast<uint64_t>(entry.ModifiedTimeTicks));
            }
        }
        result.Fingerprint = hasher.Hash;
    }
    return result;
}

bool PlanCtrBootRomFsWarmRanges(
    const CtrLayeredRomFsBuildOptions& options,
    std::vector<StarboardCtr::TitleRomFsWarmRange>& outRanges,
    uint64_t* outSyncPrefixBytes,
    std::string* error) {
    outRanges.clear();
    if (outSyncPrefixBytes != nullptr) {
        *outSyncPrefixBytes = 0U;
    }
    if (error != nullptr) {
        error->clear();
    }
    if (options.PlanBootWarmRanges == nullptr) {
        return true;
    }
    BaseRomFsReader baseReader;
    if (!baseReader.Open(options, error)) {
        return false;
    }
    VirtualDirNode root;
    std::set<std::u16string> baseFileKeys;
    if (!ParseBaseRomFsTree(baseReader, options.BaseRomFsOffset,
                            options.BaseRomFsSize, root, baseFileKeys, error)) {
        return false;
    }
    struct BaseViewCtx {
        VirtualDirNode* Root = nullptr;
        BaseRomFsReader* Reader = nullptr;
    } viewCtx{&root, &baseReader};

    StarboardCtr::TitleRomFsReader titleReader{};
    titleReader.Context = &viewCtx;
    titleReader.LocateFile = [](void* rawCtx, std::string_view path,
                                uint64_t* outOffset, uint64_t* outSize) -> bool {
        auto* ctx = static_cast<BaseViewCtx*>(rawCtx);
        std::vector<std::u16string> parts;
        if (!SplitVirtualRomFsPath(path, parts)) {
            return false;
        }
        const std::span<const std::u16string> dirParts(parts.data(), parts.size() - 1U);
        VirtualDirNode* dir = FindDir(*ctx->Root, dirParts);
        if (dir == nullptr) {
            return false;
        }
        const auto it = dir->Files.find(parts.back());
        if (it == dir->Files.end() ||
            it->second.Source != CtrLayeredRomFs::ExtentSource::BaseRomFs) {
            return false;
        }
        if (outOffset != nullptr) *outOffset = it->second.BaseAbsoluteOffset;
        if (outSize != nullptr) *outSize = it->second.Size;
        return true;
    };
    titleReader.ReadRange = [](void* rawCtx, uint64_t absOffset,
                               std::span<uint8_t> dst) -> bool {
        auto* ctx = static_cast<BaseViewCtx*>(rawCtx);
        return ctx->Reader->ReadAt(absOffset, dst);
    };
    titleReader.ListFiles = [](void* rawCtx, std::string_view dirPrefix,
                               std::vector<std::string>& outPaths) {
        auto* ctx = static_cast<BaseViewCtx*>(rawCtx);
        CollectBaseRomFsPaths(*ctx->Root, {}, dirPrefix, outPaths);
    };

    uint64_t syncPrefixBytes = 0U;
    options.PlanBootWarmRanges(titleReader, outRanges, &syncPrefixBytes);
    if (outSyncPrefixBytes != nullptr) {
        *outSyncPrefixBytes = syncPrefixBytes;
    }
    return true;
}

} // namespace Sm3dlNativeGame
