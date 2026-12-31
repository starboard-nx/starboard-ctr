#include "ctr_code_patch_loader.h"
#include "ctr_layered_romfs.h"
#include "sm3dl_native_a32_ctr_host_internal.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

int gFailures = 0;

void Require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "ctr_layered_romfs_tests: FAIL: %s\n", message);
        ++gFailures;
    }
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

void PushBe16(std::vector<uint8_t>& out, uint16_t value) {
    out.push_back(static_cast<uint8_t>((value >> 8U) & 0xFFU));
    out.push_back(static_cast<uint8_t>(value & 0xFFU));
}

void PushBe24(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>((value >> 16U) & 0xFFU));
    out.push_back(static_cast<uint8_t>((value >> 8U) & 0xFFU));
    out.push_back(static_cast<uint8_t>(value & 0xFFU));
}

void PushBe32(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>((value >> 24U) & 0xFFU));
    out.push_back(static_cast<uint8_t>((value >> 16U) & 0xFFU));
    out.push_back(static_cast<uint8_t>((value >> 8U) & 0xFFU));
    out.push_back(static_cast<uint8_t>(value & 0xFFU));
}

void PutLe32(std::vector<uint8_t>& out, size_t at, uint32_t value) {
    out[at] = static_cast<uint8_t>(value & 0xFFU);
    out[at + 1U] = static_cast<uint8_t>((value >> 8U) & 0xFFU);
    out[at + 2U] = static_cast<uint8_t>((value >> 16U) & 0xFFU);
    out[at + 3U] = static_cast<uint8_t>((value >> 24U) & 0xFFU);
}

uint16_t Le16(std::span<const uint8_t> b, size_t at) {
    return static_cast<uint16_t>(static_cast<uint16_t>(b[at]) |
                                 (static_cast<uint16_t>(b[at + 1U]) << 8U));
}

uint32_t Le32(std::span<const uint8_t> b, size_t at) {
    return static_cast<uint32_t>(b[at]) |
           (static_cast<uint32_t>(b[at + 1U]) << 8U) |
           (static_cast<uint32_t>(b[at + 2U]) << 16U) |
           (static_cast<uint32_t>(b[at + 3U]) << 24U);
}

uint64_t Le64(std::span<const uint8_t> b, size_t at) {
    return static_cast<uint64_t>(Le32(b, at)) |
           (static_cast<uint64_t>(Le32(b, at + 4U)) << 32U);
}

std::u16string AsciiToU16(std::string_view s) {
    std::u16string out;
    out.reserve(s.size());
    for (const char c : s) {
        out.push_back(static_cast<char16_t>(static_cast<uint8_t>(c)));
    }
    return out;
}

void PushUtf16Padded4(std::vector<uint8_t>& out, std::u16string_view name) {
    for (const char16_t c : name) {
        PushLe16(out, static_cast<uint16_t>(c));
    }
    while ((out.size() & 3U) != 0U) {
        out.push_back(0U);
    }
}

void WriteBytes(const std::filesystem::path& path, std::span<const uint8_t> data) {
    std::error_code ec;
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    Require(static_cast<bool>(out), "WriteBytes open failed");
    if (!data.empty()) {
        out.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size()));
    }
    Require(static_cast<bool>(out), "WriteBytes write failed");
}

void WriteText(const std::filesystem::path& path, std::string_view text) {
    WriteBytes(path, {reinterpret_cast<const uint8_t*>(text.data()), text.size()});
}

std::vector<uint8_t> MakePattern(size_t count, uint8_t seed) {
    std::vector<uint8_t> bytes(count);
    for (size_t i = 0U; i < count; ++i) {
        bytes[i] = static_cast<uint8_t>((seed + i * 37U + (i >> 3U)) & 0xFFU);
    }
    return bytes;
}

void EncodeBpsNumber(std::vector<uint8_t>& out, uint64_t data) {
    while (true) {
        const uint8_t x = static_cast<uint8_t>(data & 0x7FU);
        data >>= 7U;
        if (data == 0U) {
            out.push_back(static_cast<uint8_t>(0x80U | x));
            break;
        }
        out.push_back(x);
        --data;
    }
}

// Builds a spec-compliant synthetic CTR RomFS Level-3 image (optionally IVFC-wrapped).
class SyntheticRomFsBuilder {
  public:
    SyntheticRomFsBuilder() { mDirs.push_back(DirNode{}); }

    void AddFile(std::string_view path, std::vector<uint8_t> payload) {
        size_t dirIdx = 0U;
        std::string_view rest = path;
        while (true) {
            const size_t slash = rest.find('/');
            if (slash == std::string_view::npos) {
                mDirs[dirIdx].Files.push_back(
                    FileSpec{AsciiToU16(rest), std::move(payload)});
                return;
            }
            dirIdx = EnsureChildDir(dirIdx, AsciiToU16(rest.substr(0U, slash)));
            rest = rest.substr(slash + 1U);
        }
    }

    std::vector<uint8_t> Build(bool wrapIvfc = true,
                               uint32_t masterHashSize = 0x20U,
                               uint32_t blockBits = 12U,
                               size_t leadingPadding = 0U) const {
        constexpr uint32_t kInvalid = 0xFFFFFFFFU;
        std::vector<uint32_t> dirOffsets(mDirs.size(), 0U);
        uint32_t nextDirOff = 0U;
        for (size_t i = 0U; i < mDirs.size(); ++i) {
            dirOffsets[i] = nextDirOff;
            const uint32_t nameBytes = static_cast<uint32_t>(mDirs[i].Name.size() * 2U);
            nextDirOff += (24U + nameBytes + 3U) & ~3U;
        }

        struct FlatFile {
            size_t ParentDir = 0;
            uint32_t Offset = 0;
            uint32_t Sibling = kInvalid;
            uint32_t HashNext = kInvalid;
            uint64_t DataOffset = 0;
            const FileSpec* Spec = nullptr;
        };

        std::vector<FlatFile> flatFiles;
        std::vector<uint8_t> fileData;
        std::vector<uint32_t> firstFileOffsets(mDirs.size(), kInvalid);
        uint32_t curFileOff = 0U;
        for (size_t d = 0U; d < mDirs.size(); ++d) {
            const auto& files = mDirs[d].Files;
            if (files.empty()) continue;
            const size_t firstIdx = flatFiles.size();
            for (size_t f = 0U; f < files.size(); ++f) {
                FlatFile ff;
                ff.ParentDir = d;
                ff.Offset = curFileOff;
                ff.Spec = &files[f];
                ff.DataOffset = fileData.size();
                fileData.insert(fileData.end(), files[f].Payload.begin(),
                                files[f].Payload.end());
                while ((fileData.size() & 15U) != 0U) {
                    fileData.push_back(0U);
                }
                const uint32_t nameBytes =
                    static_cast<uint32_t>(files[f].Name.size() * 2U);
                curFileOff += (32U + nameBytes + 3U) & ~3U;
                flatFiles.push_back(ff);
            }
            firstFileOffsets[d] = flatFiles[firstIdx].Offset;
            for (size_t f = 0U; f + 1U < files.size(); ++f) {
                flatFiles[firstIdx + f].Sibling = flatFiles[firstIdx + f + 1U].Offset;
            }
        }

        std::vector<uint32_t> dirSiblings(mDirs.size(), kInvalid);
        std::vector<uint32_t> dirFirstChildren(mDirs.size(), kInvalid);
        for (size_t d = 0U; d < mDirs.size(); ++d) {
            const auto& ch = mDirs[d].Children;
            if (ch.empty()) continue;
            dirFirstChildren[d] = dirOffsets[ch.front()];
            for (size_t c = 0U; c + 1U < ch.size(); ++c) {
                dirSiblings[ch[c]] = dirOffsets[ch[c + 1U]];
            }
        }

        const uint32_t dirBuckets = Sm3dlNativeGame::CalcCtrRomFsHashBucketCount(
            static_cast<uint32_t>(mDirs.size()));
        const uint32_t fileBuckets = Sm3dlNativeGame::CalcCtrRomFsHashBucketCount(
            static_cast<uint32_t>(flatFiles.size()));
        std::vector<uint32_t> dirHash(dirBuckets, kInvalid);
        std::vector<uint32_t> dirHashNext(mDirs.size(), kInvalid);
        for (size_t d = 0U; d < mDirs.size(); ++d) {
            const uint32_t parentOff = (d == 0U) ? 0U : dirOffsets[mDirs[d].Parent];
            const uint32_t h =
                Sm3dlNativeGame::CalcCtrRomFsPathHash(parentOff, mDirs[d].Name);
            const uint32_t b = h % dirBuckets;
            dirHashNext[d] = dirHash[b];
            dirHash[b] = dirOffsets[d];
        }
        std::vector<uint32_t> fileHash(fileBuckets, kInvalid);
        for (auto& ff : flatFiles) {
            const uint32_t parentOff = dirOffsets[ff.ParentDir];
            const uint32_t h =
                Sm3dlNativeGame::CalcCtrRomFsPathHash(parentOff, ff.Spec->Name);
            const uint32_t b = h % fileBuckets;
            ff.HashNext = fileHash[b];
            fileHash[b] = ff.Offset;
        }

        std::vector<uint8_t> dirTable;
        for (size_t d = 0U; d < mDirs.size(); ++d) {
            PushLe32(dirTable, d == 0U ? 0U : dirOffsets[mDirs[d].Parent]);
            PushLe32(dirTable, dirSiblings[d]);
            PushLe32(dirTable, dirFirstChildren[d]);
            PushLe32(dirTable, firstFileOffsets[d]);
            PushLe32(dirTable, dirHashNext[d]);
            PushLe32(dirTable, static_cast<uint32_t>(mDirs[d].Name.size() * 2U));
            PushUtf16Padded4(dirTable, mDirs[d].Name);
        }

        std::vector<uint8_t> fileTable;
        for (const auto& ff : flatFiles) {
            PushLe32(fileTable, dirOffsets[ff.ParentDir]);
            PushLe32(fileTable, ff.Sibling);
            PushLe64(fileTable, ff.DataOffset);
            PushLe64(fileTable, ff.Spec->Payload.size());
            PushLe32(fileTable, ff.HashNext);
            PushLe32(fileTable, static_cast<uint32_t>(ff.Spec->Name.size() * 2U));
            PushUtf16Padded4(fileTable, ff.Spec->Name);
        }

        const uint32_t dirHashOff = 40U;
        const uint32_t dirHashLen = dirBuckets * 4U;
        const uint32_t dirTableOff = dirHashOff + dirHashLen;
        const uint32_t dirTableLen = static_cast<uint32_t>(dirTable.size());
        const uint32_t fileHashOff = dirTableOff + dirTableLen;
        const uint32_t fileHashLen = fileBuckets * 4U;
        const uint32_t fileTableOff = fileHashOff + fileHashLen;
        const uint32_t fileTableLen = static_cast<uint32_t>(fileTable.size());
        const uint32_t fileDataOff = (fileTableOff + fileTableLen + 15U) & ~15U;

        std::vector<uint8_t> level3;
        PushLe32(level3, 40U);
        PushLe32(level3, dirHashOff);
        PushLe32(level3, dirHashLen);
        PushLe32(level3, dirTableOff);
        PushLe32(level3, dirTableLen);
        PushLe32(level3, fileHashOff);
        PushLe32(level3, fileHashLen);
        PushLe32(level3, fileTableOff);
        PushLe32(level3, fileTableLen);
        PushLe32(level3, fileDataOff);
        for (const uint32_t v : dirHash) PushLe32(level3, v);
        level3.insert(level3.end(), dirTable.begin(), dirTable.end());
        for (const uint32_t v : fileHash) PushLe32(level3, v);
        level3.insert(level3.end(), fileTable.begin(), fileTable.end());
        level3.resize(fileDataOff, 0U);
        level3.insert(level3.end(), fileData.begin(), fileData.end());

        std::vector<uint8_t> image(leadingPadding, uint8_t{0x3CU});
        if (wrapIvfc) {
            const uint64_t block = uint64_t{1} << blockBits;
            const uint64_t level3Off =
                (0x60ULL + uint64_t{masterHashSize} + block - 1ULL) & ~(block - 1ULL);
            std::vector<uint8_t> ivfc(static_cast<size_t>(level3Off), 0U);
            ivfc[0] = 'I';
            ivfc[1] = 'V';
            ivfc[2] = 'F';
            ivfc[3] = 'C';
            PutLe32(ivfc, 0x04U, 0x00010000U);
            PutLe32(ivfc, 0x08U, masterHashSize);
            PutLe32(ivfc, 0x4CU, blockBits);
            image.insert(image.end(), ivfc.begin(), ivfc.end());
        }
        image.insert(image.end(), level3.begin(), level3.end());
        return image;
    }

  private:
    struct FileSpec {
        std::u16string Name;
        std::vector<uint8_t> Payload;
    };
    struct DirNode {
        std::u16string Name;
        size_t Parent = 0;
        std::vector<size_t> Children;
        std::vector<FileSpec> Files;
    };

    size_t EnsureChildDir(size_t parent, const std::u16string& name) {
        for (const size_t child : mDirs[parent].Children) {
            if (mDirs[child].Name == name) return child;
        }
        const size_t idx = mDirs.size();
        mDirs.push_back(DirNode{name, parent, {}, {}});
        mDirs[parent].Children.push_back(idx);
        return idx;
    }

    std::vector<DirNode> mDirs;
};

// Reads a CTR IVFC Level-3 image exclusively through NativeA32CtrFile::Read()
// and verifies BOTH hash-table lookup (exact CTR SDK lookup) and tree walk.
class Level3RomFsVerifier {
  public:
    explicit Level3RomFsVerifier(Sm3dlNativeGame::NativeA32CtrFile& file)
        : mFile(file) {
        std::array<uint8_t, 40> hdr{};
        uint32_t got = 0U;
        Require(mFile.Read(0U, hdr, &got) && got == 40U, "Read Level-3 header");
        Require(Le32(hdr, 0U) == 40U, "Level-3 header length == 40");

        mDirHashOff = Le32(hdr, 4U);
        mDirHashLen = Le32(hdr, 8U);
        mDirTableOff = Le32(hdr, 12U);
        mDirTableLen = Le32(hdr, 16U);
        mFileHashOff = Le32(hdr, 20U);
        mFileHashLen = Le32(hdr, 24U);
        mFileTableOff = Le32(hdr, 28U);
        mFileTableLen = Le32(hdr, 32U);
        mFileDataOff = Le32(hdr, 36U);

        Require((mFileDataOff & 15U) == 0U, "FileDataOffset is 16-byte aligned");
        Require((mDirHashLen & 3U) == 0U && mDirHashLen >= 12U, "DirHashTable valid");
        Require((mFileHashLen & 3U) == 0U && mFileHashLen >= 12U, "FileHashTable valid");

        mDirHash = ReadSlice(mDirHashOff, mDirHashLen);
        mDirTable = ReadSlice(mDirTableOff, mDirTableLen);
        mFileHash = ReadSlice(mFileHashOff, mFileHashLen);
        mFileTable = ReadSlice(mFileTableOff, mFileTableLen);

        // Verify root directory is hashed into DirHashTable at bucket(hash(0, "")).
        const uint32_t rootBuckets = mDirHashLen / 4U;
        const uint32_t rootBucket =
            Sm3dlNativeGame::CalcCtrRomFsPathHash(0U, u"") % rootBuckets;
        bool foundRootInHash = false;
        uint32_t cur = Le32(mDirHash, rootBucket * 4U);
        while (cur != 0xFFFFFFFFU) {
            if (cur == 0U) {
                foundRootInHash = true;
                break;
            }
            cur = Le32(mDirTable, cur + 16U);
        }
        Require(foundRootInHash, "Root dir present in DirHashTable");
    }

    std::optional<std::vector<uint8_t>> ReadByHash(std::string_view path) {
        const auto parts = SplitPath(path);
        if (parts.empty()) return std::nullopt;

        uint32_t dirOff = 0U;
        const uint32_t dirBuckets = mDirHashLen / 4U;
        for (size_t i = 0U; i + 1U < parts.size(); ++i) {
            const uint32_t h =
                Sm3dlNativeGame::CalcCtrRomFsPathHash(dirOff, parts[i]);
            uint32_t cur = Le32(mDirHash, (h % dirBuckets) * 4U);
            bool found = false;
            while (cur != 0xFFFFFFFFU) {
                const uint32_t parent = Le32(mDirTable, cur);
                const uint32_t nameBytes = Le32(mDirTable, cur + 20U);
                if (parent == dirOff && ReadU16Name(mDirTable, cur + 24U, nameBytes) == parts[i]) {
                    dirOff = cur;
                    found = true;
                    break;
                }
                cur = Le32(mDirTable, cur + 16U);
            }
            if (!found) return std::nullopt;
        }

        const uint32_t fileBuckets = mFileHashLen / 4U;
        const uint32_t fh =
            Sm3dlNativeGame::CalcCtrRomFsPathHash(dirOff, parts.back());
        uint32_t cur = Le32(mFileHash, (fh % fileBuckets) * 4U);
        while (cur != 0xFFFFFFFFU) {
            const uint32_t parent = Le32(mFileTable, cur);
            const uint32_t nameBytes = Le32(mFileTable, cur + 28U);
            if (parent == dirOff && ReadU16Name(mFileTable, cur + 32U, nameBytes) == parts.back()) {
                const uint64_t dataOff = Le64(mFileTable, cur + 8U);
                const uint64_t dataSize = Le64(mFileTable, cur + 16U);
                Require((dataOff & 15ULL) == 0ULL, "File data offset is 16-byte aligned");
                return ReadSlice(mFileDataOff + dataOff, dataSize);
            }
            cur = Le32(mFileTable, cur + 24U);
        }
        return std::nullopt;
    }

    std::optional<std::vector<uint8_t>> ReadByTreeWalk(std::string_view path) {
        const auto parts = SplitPath(path);
        if (parts.empty()) return std::nullopt;

        uint32_t dirOff = 0U;
        for (size_t i = 0U; i + 1U < parts.size(); ++i) {
            uint32_t child = Le32(mDirTable, dirOff + 8U);
            bool found = false;
            while (child != 0xFFFFFFFFU) {
                const uint32_t nameBytes = Le32(mDirTable, child + 20U);
                if (ReadU16Name(mDirTable, child + 24U, nameBytes) == parts[i]) {
                    dirOff = child;
                    found = true;
                    break;
                }
                child = Le32(mDirTable, child + 4U);
            }
            if (!found) return std::nullopt;
        }

        uint32_t fileOff = Le32(mDirTable, dirOff + 12U);
        while (fileOff != 0xFFFFFFFFU) {
            const uint32_t nameBytes = Le32(mFileTable, fileOff + 28U);
            if (ReadU16Name(mFileTable, fileOff + 32U, nameBytes) == parts.back()) {
                const uint64_t dataOff = Le64(mFileTable, fileOff + 8U);
                const uint64_t dataSize = Le64(mFileTable, fileOff + 16U);
                return ReadSlice(mFileDataOff + dataOff, dataSize);
            }
            fileOff = Le32(mFileTable, fileOff + 4U);
        }
        return std::nullopt;
    }

    std::optional<std::vector<uint8_t>> ReadVerified(std::string_view path) {
        auto byHash = ReadByHash(path);
        auto byWalk = ReadByTreeWalk(path);
        Require(byHash.has_value() == byWalk.has_value(),
                "Hash lookup and tree walk presence must agree");
        if (byHash.has_value() && byWalk.has_value()) {
            Require(*byHash == *byWalk, "Hash lookup and tree walk bytes must match");
        }
        return byHash;
    }

  private:
    std::vector<uint8_t> ReadSlice(uint64_t offset, uint64_t size) {
        std::vector<uint8_t> out(static_cast<size_t>(size));
        uint32_t got = 0U;
        const bool ok = mFile.Read(offset, out, &got);
        Require(ok && got == size, "ReadSlice exact read");
        return out;
    }

    static std::vector<std::u16string> SplitPath(std::string_view path) {
        std::vector<std::u16string> parts;
        while (!path.empty() && path.front() == '/') path.remove_prefix(1U);
        while (!path.empty()) {
            const size_t slash = path.find('/');
            const std::string_view seg = path.substr(0U, slash);
            if (!seg.empty()) parts.push_back(AsciiToU16(seg));
            if (slash == std::string_view::npos) break;
            path.remove_prefix(slash + 1U);
        }
        return parts;
    }

    static std::u16string ReadU16Name(std::span<const uint8_t> table,
                                      size_t at, uint32_t nameBytes) {
        std::u16string out;
        for (uint32_t i = 0U; i + 1U < nameBytes; i += 2U) {
            out.push_back(static_cast<char16_t>(Le16(table, at + i)));
        }
        return out;
    }

    Sm3dlNativeGame::NativeA32CtrFile& mFile;
    uint32_t mDirHashOff = 0;
    uint32_t mDirHashLen = 0;
    uint32_t mDirTableOff = 0;
    uint32_t mDirTableLen = 0;
    uint32_t mFileHashOff = 0;
    uint32_t mFileHashLen = 0;
    uint32_t mFileTableOff = 0;
    uint32_t mFileTableLen = 0;
    uint32_t mFileDataOff = 0;
    std::vector<uint8_t> mDirHash;
    std::vector<uint8_t> mDirTable;
    std::vector<uint8_t> mFileHash;
    std::vector<uint8_t> mFileTable;
};

struct TempDirGuard {
    std::filesystem::path Path;
    explicit TempDirGuard(const char* tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        Path = std::filesystem::temp_directory_path() /
               ("starboard_layered_romfs_test_" + std::string(tag) + "_" +
                std::to_string(stamp));
        std::error_code ec;
        std::filesystem::remove_all(Path, ec);
        std::filesystem::create_directories(Path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(Path, ec);
    }
};

// Helper to construct a valid BPS1 patch exercising all 4 commands.
std::vector<uint8_t> BuildExerciseBpsPatch(std::span<const uint8_t> source,
                                           std::vector<uint8_t>* expectedTargetOut) {
    // Source must be at least 32 bytes.
    // Target layout:
    //   [0..8):   SourceRead (8 bytes from source[0..8))
    //   [8..13):  TargetRead ("PATCH" literal 5 bytes)
    //   [13..21): SourceCopy (8 bytes from source[20..28))
    //   [21..33): TargetCopy (overlapping RLE repeat of "PATCH" / last 2 bytes -> 12 bytes)
    //   [33..37): SourceCopy (negative relative delta back to source[4..8))
    std::vector<uint8_t> target;
    target.insert(target.end(), source.begin(), source.begin() + 8);
    const std::array<uint8_t, 5> lit{'P', 'A', 'T', 'C', 'H'};
    target.insert(target.end(), lit.begin(), lit.end());
    target.insert(target.end(), source.begin() + 20, source.begin() + 28);
    // TargetCopy from target[19] (2 bytes behind outputOffset=21) for 12 bytes -> repeats [19],[20] 6 times.
    size_t tcSrc = 19U;
    for (int i = 0; i < 12; ++i) {
        target.push_back(target[tcSrc++]);
    }
    target.insert(target.end(), source.begin() + 4, source.begin() + 8);

    std::vector<uint8_t> patch{'B', 'P', 'S', '1'};
    EncodeBpsNumber(patch, source.size());
    EncodeBpsNumber(patch, target.size());
    const std::string_view meta = "test-meta";
    EncodeBpsNumber(patch, meta.size());
    patch.insert(patch.end(), meta.begin(), meta.end());

    // 1) SourceRead len=8 -> ((8-1)<<2)|0 = 28
    EncodeBpsNumber(patch, ((8ULL - 1ULL) << 2U) | 0ULL);
    // 2) TargetRead len=5 -> ((5-1)<<2)|1 = 17
    EncodeBpsNumber(patch, ((5ULL - 1ULL) << 2U) | 1ULL);
    patch.insert(patch.end(), lit.begin(), lit.end());
    // 3) SourceCopy len=8 from offset 20 (sourceRelativeOffset is currently 0 -> +20 -> encoded 40)
    EncodeBpsNumber(patch, ((8ULL - 1ULL) << 2U) | 2ULL);
    EncodeBpsNumber(patch, 20ULL << 1U);
    // Now sourceRelativeOffset = 28.
    // 4) TargetCopy len=12 from offset 19 (targetRelativeOffset is currently 0 -> +19 -> encoded 38)
    EncodeBpsNumber(patch, ((12ULL - 1ULL) << 2U) | 3ULL);
    EncodeBpsNumber(patch, 19ULL << 1U);
    // 5) SourceCopy len=4 from offset 4 (sourceRelativeOffset is 28 -> delta = -24 -> encoded (24<<1)|1 = 49)
    EncodeBpsNumber(patch, ((4ULL - 1ULL) << 2U) | 2ULL);
    EncodeBpsNumber(patch, (24ULL << 1U) | 1ULL);

    // Footer: source CRC-32, target CRC-32, patch CRC-32.
    PushLe32(patch, Sm3dlNativeGame::CalcCtrCrc32(source));
    PushLe32(patch, Sm3dlNativeGame::CalcCtrCrc32(target));
    const uint32_t patchCrc = Sm3dlNativeGame::CalcCtrCrc32(patch);
    PushLe32(patch, patchCrc);

    if (expectedTargetOut != nullptr) {
        *expectedTargetOut = std::move(target);
    }
    return patch;
}

void TestDirectIpsAndBpsPatchers() {
    // 1. IPS literal + RLE + growth + optional truncation.
    const std::vector<uint8_t> base = MakePattern(32U, 0x10U);
    std::vector<uint8_t> ips{'P', 'A', 'T', 'C', 'H'};
    // Literal 4 bytes at offset 4.
    PushBe24(ips, 4U);
    PushBe16(ips, 4U);
    ips.insert(ips.end(), {0xDE, 0xAD, 0xBE, 0xEF});
    // RLE 6 bytes of 0x77 at offset 30 (extends file to 36 bytes).
    PushBe24(ips, 30U);
    PushBe16(ips, 0U);
    PushBe16(ips, 6U);
    ips.push_back(0x77U);
    // EOF marker.
    ips.insert(ips.end(), {'E', 'O', 'F'});

    std::vector<uint8_t> out;
    std::string err;
    Require(Sm3dlNativeGame::ApplyIpsPatch(base, ips, &out, &err),
            "IPS patch with literal + RLE + growth must succeed");
    Require(out.size() == 36U, "IPS output grew to 36 bytes");
    Require(out[4] == 0xDE && out[5] == 0xAD && out[6] == 0xBE && out[7] == 0xEF,
            "IPS literal bytes applied");
    Require(out[0] == base[0] && out[3] == base[3] && out[8] == base[8],
            "IPS untouched bytes preserved");
    for (size_t i = 30U; i < 36U; ++i) {
        Require(out[i] == 0x77U, "IPS RLE bytes applied");
    }

    // Optional 3-byte Lunar IPS truncation tail to 20 bytes.
    std::vector<uint8_t> ipsTrunc = ips;
    PushBe24(ipsTrunc, 20U);
    Require(Sm3dlNativeGame::ApplyIpsPatch(base, ipsTrunc, &out, &err),
            "IPS truncation patch must succeed");
    Require(out.size() == 20U && out[4] == 0xDE, "IPS truncation resized to 20");

    // IPS32 with 32-bit offsets and EEOF.
    std::vector<uint8_t> ips32{'I', 'P', 'S', '3', '2'};
    PushBe32(ips32, 12U);
    PushBe16(ips32, 3U);
    ips32.insert(ips32.end(), {0xAA, 0xBB, 0xCC});
    ips32.insert(ips32.end(), {'E', 'E', 'O', 'F'});
    Require(Sm3dlNativeGame::ApplyIpsPatch(base, ips32, &out, &err),
            "IPS32 patch must succeed");
    Require(out.size() == 32U && out[12] == 0xAA && out[13] == 0xBB && out[14] == 0xCC,
            "IPS32 bytes applied");

    // Reject bad magic.
    const std::vector<uint8_t> badMagic{'N', 'O', 'P', 'E', '!'};
    Require(!Sm3dlNativeGame::ApplyIpsPatch(base, badMagic, &out, &err),
            "IPS must reject invalid magic");

    // 2. BPS all 4 commands + CRC-32 validation.
    std::vector<uint8_t> expectedBpsTarget;
    const auto bps = BuildExerciseBpsPatch(base, &expectedBpsTarget);
    Require(Sm3dlNativeGame::ApplyBpsPatch(base, bps, &out, &err),
            "Valid BPS1 patch must succeed");
    Require(out == expectedBpsTarget, "BPS1 output matches exact expected bytes");

    // Corrupted patch CRC must fail.
    auto badPatchCrc = bps;
    badPatchCrc.back() ^= 0x01U;
    Require(!Sm3dlNativeGame::ApplyBpsPatch(base, badPatchCrc, &out, &err),
            "BPS must reject corrupted patch CRC-32");

    // Wrong source bytes must fail source CRC check.
    auto wrongSource = base;
    wrongSource[0] ^= 0xFFU;
    Require(!Sm3dlNativeGame::ApplyBpsPatch(wrongSource, bps, &out, &err),
            "BPS must reject source CRC-32 mismatch");

    // Corrupted target CRC (with recomputed patch CRC) must fail target CRC check.
    auto badTargetCrc = bps;
    badTargetCrc[badTargetCrc.size() - 8U] ^= 0x01U;
    const uint32_t recomputedPatchCrc = Sm3dlNativeGame::CalcCtrCrc32(
        std::span<const uint8_t>(badTargetCrc.data(), badTargetCrc.size() - 4U));
    PutLe32(badTargetCrc, badTargetCrc.size() - 4U, recomputedPatchCrc);
    Require(!Sm3dlNativeGame::ApplyBpsPatch(base, badTargetCrc, &out, &err),
            "BPS must reject target CRC-32 mismatch");
}

void TestFastPathBypassAndJunkSkip() {
    TempDirGuard tmp("fastpath");
    SyntheticRomFsBuilder builder;
    builder.AddFile("root.bin", MakePattern(25U, 1U));
    const auto romfsPath = tmp.Path / "romfs.bin";
    WriteBytes(romfsPath, builder.Build(/*wrapIvfc=*/true));

    // Missing mods dir -> nullptr, no error.
    std::string err;
    std::vector<std::filesystem::path> exefsDirs;
    auto layered = Sm3dlNativeGame::DiscoverAndBuildCtrLayeredRomFs(
        romfsPath, 0U, 0U, tmp.Path / "missing_mods", {}, &err, &exefsDirs);
    Require(layered == nullptr && err.empty() && exefsDirs.empty(),
            "Missing mods directory must fast-path bypass cleanly");

    // Mod with ExeFS only + macOS junk inside romfs/ -> still fast-path bypass for RomFS,
    // while ExeFS override directory IS returned!
    const auto modsDir = tmp.Path / "mods";
    WriteText(modsDir / "exefs_only" / "exefs" / "icon", "ICON_BYTES");
    WriteText(modsDir / "exefs_only" / "romfs" / ".DS_Store", "junk");
    WriteText(modsDir / "exefs_only" / "romfs" / "._root.bin", "appledouble");
    layered = Sm3dlNativeGame::DiscoverAndBuildCtrLayeredRomFs(
        romfsPath, 0U, 0U, modsDir, {}, &err, &exefsDirs);
    Require(layered == nullptr && err.empty(),
            "ExeFS-only mod (plus ignored junk files) must bypass LayeredFS");
    Require(exefsDirs.size() == 1U && exefsDirs[0] == modsDir / "exefs_only" / "exefs",
            "ExeFS override directory must still be returned when RomFS bypasses");

    // mods.json explicitly disabling all mods -> bypasses even when a romfs mod exists.
    WriteText(modsDir / "mod_real" / "romfs" / "root.bin", "MODDED");
    const auto cfgPath = tmp.Path / "config" / "mods.json";
    WriteText(cfgPath, R"({"enabled": []})");
    layered = Sm3dlNativeGame::DiscoverAndBuildCtrLayeredRomFs(
        romfsPath, 0U, 0U, modsDir, cfgPath, &err, &exefsDirs);
    Require(layered == nullptr && err.empty() && exefsDirs.empty(),
            "Empty enabled array in mods.json must disable all mods");
}

void TestFullOverlayPatchesDeletesAndCrossExtentReads() {
    TempDirGuard tmp("full");

    const auto rootBytes = MakePattern(19U, 0x01U);       // odd size -> padding gap
    const auto keepBytes = MakePattern(113U, 0x22U);      // unmodified BaseRomFs extent
    const auto replaceBytesBase = MakePattern(45U, 0x33U);
    const auto ipsBase = MakePattern(41U, 0x44U);
    const auto bpsBase = MakePattern(64U, 0x55U);
    const auto deleteBase = MakePattern(27U, 0x66U);
    const std::vector<uint8_t> emptyBytes{};

    SyntheticRomFsBuilder builder;
    builder.AddFile("root.bin", rootBytes);
    builder.AddFile("Empty/zero.dat", emptyBytes);
    builder.AddFile("Data/keep.bin", keepBytes);
    builder.AddFile("Data/replace.bin", replaceBytesBase);
    builder.AddFile("Patch/target_ips.bin", ipsBase);
    builder.AddFile("Patch/target_bps.bin", bpsBase);
    builder.AddFile("Obsolete/remove_me.bin", deleteBase);

    // Test both IVFC-wrapped (with non-zero leading offset!) and bare Level-3.
    const auto ivfcImage = builder.Build(/*wrapIvfc=*/true, 0x20U, 12U, /*leadingPadding=*/128U);
    const auto romfsPath = tmp.Path / "romfs_ivfc.bin";
    WriteBytes(romfsPath, ivfcImage);

    const auto modsDir = tmp.Path / "mods";

    // Mod 1: replacement + nested new dir/file + .ips patch + .bps patch + .delete + exefs.
    const auto replacedPayload = MakePattern(73U, 0xA1U);  // odd size
    const auto addedPayload = MakePattern(51U, 0xB2U);     // odd size
    WriteBytes(modsDir / "01_mod_a" / "romfs" / "Data" / "replace.bin", replacedPayload);
    WriteBytes(modsDir / "01_mod_a" / "romfs" / "Custom" / "Deep" / "Nested" / "added.bin",
               addedPayload);

    // IPS patch for Patch/target_ips.bin (literal + RLE + growth to 47 bytes, odd size).
    std::vector<uint8_t> ipsPatch{'P', 'A', 'T', 'C', 'H'};
    PushBe24(ipsPatch, 2U);
    PushBe16(ipsPatch, 4U);
    ipsPatch.insert(ipsPatch.end(), {0x11, 0x22, 0x33, 0x44});
    PushBe24(ipsPatch, 41U);
    PushBe16(ipsPatch, 0U);
    PushBe16(ipsPatch, 6U);
    ipsPatch.push_back(0x99U);
    ipsPatch.insert(ipsPatch.end(), {'E', 'O', 'F'});
    WriteBytes(modsDir / "01_mod_a" / "romfs" / "Patch" / "target_ips.bin.ips", ipsPatch);

    std::vector<uint8_t> expectedIpsBytes;
    Require(Sm3dlNativeGame::ApplyIpsPatch(ipsBase, ipsPatch, &expectedIpsBytes),
            "Compute expected IPS bytes");

    // BPS patch for Patch/target_bps.bin.
    std::vector<uint8_t> expectedBpsBytes;
    const auto bpsPatch = BuildExerciseBpsPatch(bpsBase, &expectedBpsBytes);
    WriteBytes(modsDir / "01_mod_a" / "romfs" / "Patch" / "target_bps.bin.bps", bpsPatch);

    // Delete marker for Obsolete/remove_me.bin.
    WriteText(modsDir / "01_mod_a" / "romfs" / "Obsolete" / "remove_me.bin.delete", "");

    // ExeFS overrides across 2 mods.
    WriteText(modsDir / "01_mod_a" / "exefs" / "icon", "ICON_FROM_MOD_A");
    WriteText(modsDir / "01_mod_a" / "exefs" / "banner", "BANNER_FROM_MOD_A");

    // Mod 2 (higher priority): overrides banner and overrides Data/replace.bin again.
    const auto replacedPayloadModB = MakePattern(91U, 0xC3U);  // odd size
    WriteBytes(modsDir / "02_mod_b" / "romfs" / "Data" / "replace.bin", replacedPayloadModB);
    WriteText(modsDir / "02_mod_b" / "exefs" / "banner", "BANNER_FROM_MOD_B");

    std::string err;
    auto layered = Sm3dlNativeGame::DiscoverAndBuildCtrLayeredRomFs(
        romfsPath, /*baseRomFsOffset=*/128U, /*baseRomFsSize=*/ivfcImage.size() - 128U,
        modsDir, {}, &err);
    Require(layered != nullptr && err.empty(), "Build layered RomFS over IVFC image");

    // Verify metadata counts.
    Require(layered->ActiveModCount() == 2U, "ActiveModCount == 2");
    Require(layered->OverriddenFileCount() == 3U,
            "OverriddenFileCount == 3 (replace + ips + bps)");
    Require(layered->AddedFileCount() == 1U, "AddedFileCount == 1");
    Require(layered->DeletedFileCount() == 1U, "DeletedFileCount == 1");
    Require(layered->PatchedFileCount() == 2U, "PatchedFileCount == 2");
    Require(layered->Fingerprint() != 0U, "Fingerprint is non-zero");

    // Verify read-only contract.
    uint32_t written = 123U;
    const std::array<uint8_t, 4> dummy{1, 2, 3, 4};
    Require(!layered->Write(0U, dummy, &written) && written == 0U, "Write refused");
    Require(!layered->Resize(100U), "Resize refused");

    // Verify ExeFS override resolution (reverse priority order: 02_mod_b > 01_mod_a).
    const auto bannerPath = layered->ResolveExeFsOverride("banner");
    const auto iconPath = layered->ResolveExeFsOverride("icon");
    const auto logoPath = layered->ResolveExeFsOverride("logo");
    const auto badPath = layered->ResolveExeFsOverride("../icon");
    Require(bannerPath.has_value() &&
                *bannerPath == modsDir / "02_mod_b" / "exefs" / "banner",
            "ResolveExeFsOverride(banner) picks higher-priority mod");
    Require(iconPath.has_value() &&
                *iconPath == modsDir / "01_mod_a" / "exefs" / "icon",
            "ResolveExeFsOverride(icon) falls back to lower-priority mod");
    Require(!logoPath.has_value(), "ResolveExeFsOverride(logo) returns nullopt");
    Require(!badPath.has_value(), "ResolveExeFsOverride rejects traversal name");

    // Verify all files via BOTH hash table and tree walk.
    Level3RomFsVerifier verifier(*layered);
    const auto gotRoot = verifier.ReadVerified("root.bin");
    Require(gotRoot.has_value() && *gotRoot == rootBytes, "Unmodified root.bin parity");
    const auto gotEmpty = verifier.ReadVerified("Empty/zero.dat");
    Require(gotEmpty.has_value() && gotEmpty->empty(), "Unmodified 0-byte file parity");
    const auto gotKeep = verifier.ReadVerified("Data/keep.bin");
    Require(gotKeep.has_value() && *gotKeep == keepBytes, "Unmodified nested file parity");
    const auto gotReplaced = verifier.ReadVerified("Data/replace.bin");
    Require(gotReplaced.has_value() && *gotReplaced == replacedPayloadModB,
            "Multi-mod replacement uses highest-priority mod");
    const auto gotAdded = verifier.ReadVerified("Custom/Deep/Nested/added.bin");
    Require(gotAdded.has_value() && *gotAdded == addedPayload,
            "Newly added nested directory + file readable");
    const auto gotIps = verifier.ReadVerified("Patch/target_ips.bin");
    Require(gotIps.has_value() && *gotIps == expectedIpsBytes,
            "Sidecar .ips patched file readable");
    const auto gotBps = verifier.ReadVerified("Patch/target_bps.bin");
    Require(gotBps.has_value() && *gotBps == expectedBpsBytes,
            "Sidecar .bps patched file readable");
    const auto gotDeleted = verifier.ReadVerified("Obsolete/remove_me.bin");
    Require(!gotDeleted.has_value(), "Deleted file removed from virtual RomFS");

    // Cross-extent read test: read whole virtual RomFS in one call (spanning
    // metadata + padding + BaseRomFs + HostFile + MemoryBuffer + trailing pad),
    // and compare byte-for-byte with prime-sized chunked reads across every boundary.
    const uint64_t totalSize = layered->Size();
    Require(totalSize > layered->MetadataSize(), "Virtual RomFS has payload extents");
    std::vector<uint8_t> fullImage(static_cast<size_t>(totalSize), 0xEEU);
    uint32_t fullGot = 0U;
    Require(layered->Read(0U, fullImage, &fullGot) && fullGot == totalSize,
            "Single full-image Read spanning metadata + all extents + padding");

    for (const size_t stride : {size_t{7U}, size_t{19U}, size_t{61U}, size_t{257U}}) {
        std::vector<uint8_t> stitched(static_cast<size_t>(totalSize), 0xDDU);
        uint64_t pos = 0U;
        while (pos < totalSize) {
            const size_t want = static_cast<size_t>(
                std::min<uint64_t>(stride, totalSize - pos));
            uint32_t got = 0U;
            Require(layered->Read(pos, std::span<uint8_t>(stitched.data() + pos, want), &got) &&
                        got == want,
                    "Straddling cross-extent chunk read");
            pos += got;
        }
        Require(stitched == fullImage, "Straddling reads match full-image read byte-for-byte");
    }

    // EOF & past-EOF short-read behavior.
    std::array<uint8_t, 16> tailBuf{};
    uint32_t tailGot = 99U;
    Require(layered->Read(totalSize, tailBuf, &tailGot) && tailGot == 0U,
            "Read at exact EOF returns 0 bytes");
    Require(layered->Read(totalSize + 4096U, tailBuf, &tailGot) && tailGot == 0U,
            "Read past EOF returns 0 bytes");
    Require(layered->Read(totalSize - 5U, tailBuf, &tailGot) && tailGot == 5U,
            "Read straddling EOF clamps cleanly to remaining bytes");

    // Also test bare Level-3 base image (no IVFC header).
    const auto bareImage = builder.Build(/*wrapIvfc=*/false);
    const auto barePath = tmp.Path / "romfs_bare.bin";
    WriteBytes(barePath, bareImage);
    auto bareLayered = Sm3dlNativeGame::DiscoverAndBuildCtrLayeredRomFs(
        barePath, 0U, 0U, modsDir, {}, &err);
    Require(bareLayered != nullptr && err.empty(), "Build layered RomFS over bare Level-3");
    Level3RomFsVerifier bareVerifier(*bareLayered);
    Require(bareVerifier.ReadVerified("Data/keep.bin") == keepBytes,
            "Bare Level-3 base parity");
    Require(bareVerifier.ReadVerified("Patch/target_bps.bin") == expectedBpsBytes,
            "Bare Level-3 BPS patch parity");
}

void TestModsJsonPriorityFormatsAndFingerprint() {
    TempDirGuard tmp("modsjson");
    SyntheticRomFsBuilder builder;
    builder.AddFile("a.bin", MakePattern(16U, 0x01U));
    const auto romfsPath = tmp.Path / "romfs.bin";
    WriteBytes(romfsPath, builder.Build(/*wrapIvfc=*/false));

    const auto modsDir = tmp.Path / "mods";
    const std::vector<uint8_t> fromA{'M', 'O', 'D', '_', 'A'};
    const std::vector<uint8_t> fromB{'M', 'O', 'D', '_', 'B'};
    const std::vector<uint8_t> fromC{'M', 'O', 'D', '_', 'C'};
    WriteBytes(modsDir / "alpha" / "romfs" / "a.bin", fromA);
    WriteBytes(modsDir / "beta" / "romfs" / "a.bin", fromB);
    WriteBytes(modsDir / "gamma" / "romfs" / "a.bin", fromC);

    // Format 1: {"enabled": ["gamma", "alpha"]} -> alpha applied last and wins; beta excluded.
    const auto cfgPath = tmp.Path / "config" / "mods.json";
    WriteText(cfgPath, R"({"enabled": ["gamma", "alpha"]})");
    std::string err;
    auto layered1 = Sm3dlNativeGame::DiscoverAndBuildCtrLayeredRomFs(
        romfsPath, 0U, 0U, modsDir, cfgPath, &err);
    Require(layered1 != nullptr && err.empty(), "mods.json enabled array builds cleanly");
    Require(layered1->ActiveModCount() == 2U, "Only 2 mods enabled in format 1");
    {
        Level3RomFsVerifier v(*layered1);
        Require(v.ReadVerified("a.bin") == fromA,
                "Later entry in enabled[] overrides earlier entry");
    }

    // Reversing order flips winner AND changes Fingerprint.
    WriteText(cfgPath, R"({"enabled": ["alpha", "gamma"]})");
    auto layered1Rev = Sm3dlNativeGame::DiscoverAndBuildCtrLayeredRomFs(
        romfsPath, 0U, 0U, modsDir, cfgPath, &err);
    Require(layered1Rev != nullptr, "Reversed enabled array builds cleanly");
    {
        Level3RomFsVerifier v(*layered1Rev);
        Require(v.ReadVerified("a.bin") == fromC, "Reversed enabled[] flips winner");
    }
    Require(layered1->Fingerprint() != layered1Rev->Fingerprint(),
            "Fingerprint changes when mod priority order changes");

    // Format 2: {"mods": [{"name": "beta", "enabled": true}, {"name": "gamma", "enabled": false}, {"name": "alpha", "enabled": true}]}
    WriteText(cfgPath, R"({
        "mods": [
            {"name": "beta", "enabled": true},
            {"name": "gamma", "enabled": false},
            {"name": "alpha", "enabled": true}
        ]
    })");
    auto layered2 = Sm3dlNativeGame::DiscoverAndBuildCtrLayeredRomFs(
        romfsPath, 0U, 0U, modsDir, cfgPath, &err);
    Require(layered2 != nullptr && err.empty(), "mods.json objects array builds cleanly");
    Require(layered2->ActiveModCount() == 2U, "Disabled mod excluded in format 2");
    {
        Level3RomFsVerifier v(*layered2);
        Require(v.ReadVerified("a.bin") == fromA, "Last enabled object wins in format 2");
    }
}

void TestHostFileLruCacheEviction() {
    TempDirGuard tmp("lru");
    SyntheticRomFsBuilder builder;
    builder.AddFile("base.bin", MakePattern(20U, 0x05U));
    const auto romfsPath = tmp.Path / "romfs.bin";
    WriteBytes(romfsPath, builder.Build(/*wrapIvfc=*/false));

    const auto modsDir = tmp.Path / "mods";
    std::map<std::string, std::vector<uint8_t>> expected;
    // Create 15 host files (> 8-slot LRU cache) to force evictions and re-opens.
    for (int i = 0; i < 15; ++i) {
        const std::string name = "Many/file_" + std::to_string(i) + ".bin";
        auto payload = MakePattern(static_cast<size_t>(33 + i * 17), static_cast<uint8_t>(i * 11));
        WriteBytes(modsDir / "many_mod" / "romfs" / name, payload);
        expected[name] = std::move(payload);
    }

    std::string err;
    auto layered = Sm3dlNativeGame::DiscoverAndBuildCtrLayeredRomFs(
        romfsPath, 0U, 0U, modsDir, {}, &err);
    Require(layered != nullptr && err.empty(), "LRU test layered RomFS build");

    Level3RomFsVerifier verifier(*layered);
    // Access all 15 files twice in opposite orders to thrash the 8-slot cache.
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < 15; ++i) {
            const int idx = (pass == 0) ? i : (14 - i);
            const std::string name = "Many/file_" + std::to_string(idx) + ".bin";
            const auto got = verifier.ReadVerified(name);
            Require(got.has_value() && *got == expected[name],
                    "Host file readable across 8-slot LRU cache eviction");
        }
    }
}

void TestDeleteOnlyModDoesNotBypass() {
    TempDirGuard tmp("delete_only");
    SyntheticRomFsBuilder builder;
    builder.AddFile("gone.bin", MakePattern(24U, 0x77U));
    builder.AddFile("stay.bin", MakePattern(24U, 0x88U));
    const auto romfsPath = tmp.Path / "romfs.bin";
    WriteBytes(romfsPath, builder.Build(/*wrapIvfc=*/false));

    const auto modsDir = tmp.Path / "mods";
    WriteText(modsDir / "cleaner" / "romfs" / "gone.bin.delete", "");

    std::string err;
    auto layered = Sm3dlNativeGame::DiscoverAndBuildCtrLayeredRomFs(
        romfsPath, 0U, 0U, modsDir, {}, &err);
    Require(layered != nullptr && err.empty(), "Delete-only mod must build LayeredFS");
    Require(layered->DeletedFileCount() == 1U, "DeletedFileCount == 1");
    Level3RomFsVerifier v(*layered);
    Require(!v.ReadVerified("gone.bin").has_value(), "gone.bin deleted");
    Require(v.ReadVerified("stay.bin").has_value(), "stay.bin preserved");
}

void TestChainedPatchesAcrossModsAndBadConfig() {
    TempDirGuard tmp("chained");
    SyntheticRomFsBuilder builder;
    builder.AddFile("chain.bin", MakePattern(40U, 0x03U));
    const auto romfsPath = tmp.Path / "romfs.bin";
    WriteBytes(romfsPath, builder.Build(/*wrapIvfc=*/false));

    const auto modsDir = tmp.Path / "mods";
    // Mod 1 replaces chain.bin with 48-byte HostFile.
    const auto mod1Bytes = MakePattern(48U, 0x5AU);
    WriteBytes(modsDir / "01_replace" / "romfs" / "chain.bin", mod1Bytes);

    // Mod 2 applies a BPS patch on top of Mod 1's replaced HostFile -> MemoryBuffer.
    std::vector<uint8_t> afterMod2;
    const auto mod2Bps = BuildExerciseBpsPatch(mod1Bytes, &afterMod2);
    WriteBytes(modsDir / "02_bps" / "romfs" / "chain.bin.bps", mod2Bps);

    // Mod 3 applies an IPS patch on top of Mod 2's MemoryBuffer -> MemoryBuffer.
    std::vector<uint8_t> mod3Ips{'P', 'A', 'T', 'C', 'H'};
    PushBe24(mod3Ips, 1U);
    PushBe16(mod3Ips, 3U);
    mod3Ips.insert(mod3Ips.end(), {0xFE, 0xED, 0xFA});
    mod3Ips.insert(mod3Ips.end(), {'E', 'O', 'F'});
    WriteBytes(modsDir / "03_ips" / "romfs" / "chain.bin.ips", mod3Ips);

    std::vector<uint8_t> expectedFinal;
    Require(Sm3dlNativeGame::ApplyIpsPatch(afterMod2, mod3Ips, &expectedFinal),
            "Compute expected chained patch output");

    std::string err;
    auto layered = Sm3dlNativeGame::DiscoverAndBuildCtrLayeredRomFs(
        romfsPath, 0U, 0U, modsDir, {}, &err);
    Require(layered != nullptr && err.empty(), "Chained replace->BPS->IPS builds cleanly");
    Require(layered->ActiveModCount() == 3U, "ActiveModCount == 3");
    Require(layered->OverriddenFileCount() == 1U, "OverriddenFileCount == 1");
    Require(layered->PatchedFileCount() == 1U, "PatchedFileCount == 1");
    {
        Level3RomFsVerifier v(*layered);
        Require(v.ReadVerified("chain.bin") == expectedFinal,
                "Chained replace -> BPS -> IPS output matches");
    }

    // Malformed mods.json fails cleanly without throwing.
    const auto badCfg = tmp.Path / "config" / "mods.json";
    WriteText(badCfg, "{not valid json!!!");
    auto failed = Sm3dlNativeGame::DiscoverAndBuildCtrLayeredRomFs(
        romfsPath, 0U, 0U, modsDir, badCfg, &err);
    Require(failed == nullptr && !err.empty(),
            "Malformed mods.json returns nullptr with error");
}

void TestBaseRomFsUsesCachedCoalescedBacking() {
    TempDirGuard tmp("cached_backing");
    const auto bigBaseA = MakePattern(160U * 1024U + 37U, 0x21U);    // spans 3 x 64 KiB blocks
    const auto bigBaseB = MakePattern(100U * 1024U + 19U, 0x63U);    // spans 2 more blocks
    const auto baseOverride = MakePattern(64U, 0x99U);
    const auto modOverride = MakePattern(96U, 0x42U);

    SyntheticRomFsBuilder builder;
    builder.AddFile("Assets/big_a.bin", bigBaseA);
    builder.AddFile("Assets/big_b.bin", bigBaseB);
    builder.AddFile("Assets/override_me.bin", baseOverride);

    const auto romfsPath = tmp.Path / "base_large.romfs";
    WriteBytes(romfsPath, builder.Build(/*wrapIvfc=*/true));

    const auto modsDir = tmp.Path / "mods";
    WriteBytes(modsDir / "01_mod" / "romfs" / "Assets" / "override_me.bin", modOverride);

    // 1. Default path-based build auto-wraps base image with CtrRomFsBlockCache.
    std::string err;
    auto pathLayered = Sm3dlNativeGame::DiscoverAndBuildCtrLayeredRomFs(
        romfsPath, 0U, 0U, modsDir, {}, &err);
    Require(pathLayered != nullptr && err.empty(),
            "Layered RomFS build over large base image failed");
    {
        Level3RomFsVerifier v(*pathLayered);
        Require(v.ReadVerified("Assets/big_a.bin") == bigBaseA,
                "Path-backed layered RomFS big_a.bin mismatch");
        Require(v.ReadVerified("Assets/big_b.bin") == bigBaseB,
                "Path-backed layered RomFS big_b.bin mismatch");
        Require(v.ReadVerified("Assets/override_me.bin") == modOverride,
                "Path-backed layered RomFS override_me.bin mismatch");
        // Second pass exercises pure cache hits across all base extents.
        Require(v.ReadByHash("Assets/big_a.bin") == bigBaseA &&
                    v.ReadByHash("Assets/big_b.bin") == bigBaseB,
                "Repeated cached reads through layered RomFS mismatched");
    }

    // 2. Explicit CtrRomFsBlockCache verifies coalesced reads + zero-I/O cache hits.
    auto blockCache = std::make_shared<Sm3dlNativeGame::CtrRomFsBlockCache>(romfsPath);
    Sm3dlNativeGame::CtrLayeredRomFsBuildOptions opts;
    opts.BaseRomFsPath = romfsPath;
    opts.BaseRomFsFile = Sm3dlNativeGame::WrapCtrRomFsBackingFile(blockCache);
    opts.ModsDirectory = modsDir;
    Require(opts.BaseRomFsFile != nullptr, "WrapCtrRomFsBackingFile failed");
    auto discovered = Sm3dlNativeGame::DiscoverAndBuildCtrMods(opts, &err);
    Require(discovered.RomFs != nullptr && err.empty(),
            "DiscoverAndBuildCtrMods with wrapped CtrRomFsBlockCache failed");

    Level3RomFsVerifier verifier(*discovered.RomFs);
    const uint64_t readsBeforeBigA = blockCache->StreamReadCallCount();
    const auto gotBigA = verifier.ReadByHash("Assets/big_a.bin");
    Require(gotBigA.has_value() && *gotBigA == bigBaseA,
            "Wrapped cached layered RomFS big_a.bin mismatch");
    const uint64_t readsAfterBigA = blockCache->StreamReadCallCount();
    Require(readsAfterBigA <= readsBeforeBigA + 1U,
            "Multi-block base RomFS read through CtrLayeredRomFs was not coalesced");

    // Repeated reads of big_a.bin must hit the block cache with 0 extra disk reads.
    for (int pass = 0; pass < 3; ++pass) {
        const auto repeat = verifier.ReadVerified("Assets/big_a.bin");
        Require(repeat.has_value() && *repeat == bigBaseA,
                "Repeated wrapped cached read mismatch");
    }
    Require(blockCache->StreamReadCallCount() == readsAfterBigA,
            "Repeated base RomFS reads through CtrLayeredRomFs bypassed the block cache");
}

void TestLazyVirtualRomFsAsyncWarmAndCache() {
    TempDirGuard tmp("lazy_async_warm");
    const auto bigBase = MakePattern(192U * 1024U + 13U, 0x3AU);
    const auto origTarget = MakePattern(128U, 0x11U);

    SyntheticRomFsBuilder builder;
    builder.AddFile("Assets/big_base.bin", bigBase);
    builder.AddFile("Archive/area.szs", origTarget);
    const auto romfsPath = tmp.Path / "base_lazy.romfs";
    WriteBytes(romfsPath, builder.Build(/*wrapIvfc=*/true));

    static std::atomic<int> gGenCalls{0};
    gGenCalls.store(0);
    static const auto kExpectedLazy = MakePattern(4096U, 0x7CU);

    auto blockCache = std::make_shared<Sm3dlNativeGame::CtrRomFsBlockCache>(romfsPath);
    Sm3dlNativeGame::CtrLayeredRomFsBuildOptions opts;
    opts.BaseRomFsPath = romfsPath;
    opts.BaseRomFsFile = Sm3dlNativeGame::WrapCtrRomFsBackingFile(blockCache);
    opts.BuildVirtualFiles = [](const StarboardCtr::TitleRomFsReader& reader,
                                std::vector<StarboardCtr::TitleVirtualRomFsFile>& outFiles) {
        uint64_t baseOff = 0U;
        uint64_t baseSz = 0U;
        Require(reader.LocateFile(reader.Context, "/Archive/area.szs", &baseOff, &baseSz) &&
                    baseSz == 128U,
                "Virtual RomFS builder locates base file");
        StarboardCtr::TitleVirtualRomFsFile vf;
        vf.Path = "/Archive/area.szs";
        vf.VirtualSize = kExpectedLazy.size();
        vf.LazyGenerator = [](const StarboardCtr::TitleRomFsReadRangeFn&,
                              std::vector<uint8_t>& out) -> bool {
            gGenCalls.fetch_add(1);
            out = kExpectedLazy;
            return true;
        };
        outFiles.push_back(std::move(vf));
    };

    std::string err;
    auto layered = Sm3dlNativeGame::CtrLayeredRomFs::Build(opts, {}, &err);
    Require(layered != nullptr && err.empty(), "Build layered RomFS with lazy virtual file");

    // Locate the virtual extents for Archive/area.szs and Assets/big_base.bin via Level-3 metadata.
    Level3RomFsVerifier verifier(*layered);
    // Find exact virtual offsets from the Level-3 file table.
    const uint64_t metaSize = layered->MetadataSize();
    std::vector<uint8_t> hdr(0x28U);
    uint32_t hdrGot = 0U;
    Require(layered->Read(0U, hdr, &hdrGot) && hdrGot == hdr.size(), "Read Level-3 header");
    const uint32_t fileMetaOff = Le32(hdr, 28U);
    const uint32_t fileMetaLen = Le32(hdr, 32U);
    const uint32_t fileDataOff = Le32(hdr, 36U);
    Require(fileDataOff == metaSize, "FileDataOffset equals MetadataSize");

    std::vector<uint8_t> fileMeta(fileMetaLen);
    uint32_t fmGot = 0U;
    Require(layered->Read(fileMetaOff, fileMeta, &fmGot) && fmGot == fileMetaLen,
            "Read file metadata table");
    uint64_t lazyVirtOff = 0U;
    uint64_t bigBaseVirtOff = 0U;
    size_t pos = 0U;
    while (pos + 32U <= fileMeta.size()) {
        const uint64_t dataRel = Le64(fileMeta, pos + 8U);
        const uint64_t dataSz = Le64(fileMeta, pos + 16U);
        const uint32_t nameBytes = Le32(fileMeta, pos + 28U);
        std::string asciiName;
        for (uint32_t i = 0U; i < nameBytes; i += 2U) {
            asciiName.push_back(static_cast<char>(fileMeta[pos + 32U + i]));
        }
        if (asciiName == "area.szs" && dataSz == kExpectedLazy.size()) {
            lazyVirtOff = fileDataOff + dataRel;
        } else if (asciiName == "big_base.bin" && dataSz == bigBase.size()) {
            bigBaseVirtOff = fileDataOff + dataRel;
        }
        pos += (32U + nameBytes + 3U) & ~size_t{3U};
    }
    Require(lazyVirtOff != 0U && bigBaseVirtOff != 0U,
            "Located virtual offsets for lazy and base extents");

    // 1. Cold lazy extent must request async warming EVEN for a tiny 16-byte header peek.
    Require(layered->NeedsAsyncWarm(lazyVirtOff, 16U, 65536U),
            "Cold lazy extent must request async warm even below minAsyncBytes");
    Require(gGenCalls.load() == 0, "NeedsAsyncWarm must not run lazy generator");

    // 2. WarmRange materializes and caches the lazy file off the game thread.
    Require(layered->WarmRange(lazyVirtOff, 16U), "WarmRange on lazy extent succeeds");
    Require(gGenCalls.load() == 1, "WarmRange invokes lazy generator once");
    Require(!layered->NeedsAsyncWarm(lazyVirtOff, kExpectedLazy.size(), 65536U),
            "Warm lazy extent no longer needs async warm");

    // 3. Subsequent Read serves exact bytes directly from cache without re-generating.
    const auto gotLazy = verifier.ReadVerified("Archive/area.szs");
    Require(gotLazy.has_value() && *gotLazy == kExpectedLazy,
            "Cached lazy virtual file bytes match");
    Require(gGenCalls.load() == 1, "Hot Read must not re-invoke lazy generator");

    // 4. Cold large base RomFS extent delegates async warm to CtrRomFsBlockCache.
    Require(!layered->NeedsAsyncWarm(bigBaseVirtOff, 16U, 65536U),
            "Small base RomFS read below minAsyncBytes stays synchronous");
    Require(layered->NeedsAsyncWarm(bigBaseVirtOff, 128U * 1024U, 65536U),
            "Large cold base RomFS read requests async warm");
    Require(layered->WarmRange(bigBaseVirtOff, 128U * 1024U),
            "WarmRange warms underlying base RomFS block cache");
    Require(!layered->NeedsAsyncWarm(bigBaseVirtOff, 128U * 1024U, 65536U),
            "Warmed base RomFS range no longer needs async warm");
    const auto gotBase = verifier.ReadVerified("Assets/big_base.bin");
    Require(gotBase.has_value() && *gotBase == bigBase, "Warmed base RomFS bytes match");
}

void TestLazyVirtualRomFsSequentialPrefetchGroup() {
    TempDirGuard tmp("prefetch_group");
    const std::vector<uint8_t> base0(4096U, 0x11U);
    const std::vector<uint8_t> base1(4096U, 0x22U);
    const std::vector<uint8_t> base2(4096U, 0x33U);
    const std::vector<uint8_t> base3(4096U, 0x44U);
    SyntheticRomFsBuilder builder;
    builder.AddFile("Slides/s0.bin", base0);
    builder.AddFile("Slides/s1.bin", base1);
    builder.AddFile("Slides/s2.bin", base2);
    builder.AddFile("Slides/s3.bin", base3);
    const std::filesystem::path baseImg = tmp.Path / "base_prefetch.romfs";
    WriteBytes(baseImg, builder.Build(/*wrapIvfc=*/true));

    std::array<std::atomic<int>, 4> genCalls{};
    for (auto& c : genCalls) c.store(0);

    Sm3dlNativeGame::CtrLayeredRomFsBuildOptions opts;
    opts.BaseRomFsPath = baseImg;
    opts.BuildVirtualFiles = [&genCalls](const StarboardCtr::TitleRomFsReader& reader,
                                         std::vector<StarboardCtr::TitleVirtualRomFsFile>& out) {
        const std::array<const char*, 4> names = {
            "/Slides/s0.bin", "/Slides/s1.bin", "/Slides/s2.bin", "/Slides/s3.bin"
        };
        for (size_t i = 0U; i < names.size(); ++i) {
            uint64_t off = 0U, sz = 0U;
            Require(reader.LocateFile(reader.Context, names[i], &off, &sz),
                    "LocateFile for prefetch member");
            StarboardCtr::TitleVirtualRomFsFile vf{};
            vf.Path = names[i];
            vf.VirtualSize = sz;
            vf.PrefetchGroup = 1U;
            vf.LazyGenerator = [&genCalls, i, off, sz](
                                   const StarboardCtr::TitleRomFsReadRangeFn& readRange,
                                   std::vector<uint8_t>& bytes) -> bool {
                genCalls[i].fetch_add(1);
                bytes.resize(static_cast<size_t>(sz));
                if (!readRange(off, bytes)) return false;
                bytes[0] ^= 0x5AU;
                return true;
            };
            out.push_back(std::move(vf));
        }
    };

    std::string err;
    auto layered = Sm3dlNativeGame::CtrLayeredRomFs::Build(opts, {}, &err);
    Require(layered != nullptr && err.empty(), "Build prefetch layered RomFS");
    Level3RomFsVerifier verifier(*layered);

    const auto got0 = verifier.ReadVerified("Slides/s0.bin");
    Require(got0.has_value() && got0->size() == 4096U && (*got0)[0] == (0x11U ^ 0x5AU),
            "First slide bytes patched correctly");

    // Wait briefly for the background prefetcher to materialize s1, s2, s3.
    for (int iter = 0; iter < 200; ++iter) {
        if (genCalls[1].load() >= 1 && genCalls[2].load() >= 1 && genCalls[3].load() >= 1) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    Require(genCalls[1].load() == 1 && genCalls[2].load() == 1 && genCalls[3].load() == 1,
            "PrefetchGroup warmed follower lazy files exactly once in background");

    const auto got1 = verifier.ReadVerified("Slides/s1.bin");
    const auto got2 = verifier.ReadVerified("Slides/s2.bin");
    const auto got3 = verifier.ReadVerified("Slides/s3.bin");
    Require(got1.has_value() && (*got1)[0] == (0x22U ^ 0x5AU), "Prefetched s1 matches");
    Require(got2.has_value() && (*got2)[0] == (0x33U ^ 0x5AU), "Prefetched s2 matches");
    Require(got3.has_value() && (*got3)[0] == (0x44U ^ 0x5AU), "Prefetched s3 matches");
    Require(genCalls[1].load() == 1 && genCalls[2].load() == 1 && genCalls[3].load() == 1,
            "Subsequent reads hit prefetched cache without regenerating");
}

void TestDualPayloadCodePatchPlannerAndRomFsPrecedence() {
    using namespace Sm3dlNativeGame;
    TempDirGuard tmp("code_patch_dual_payload");
    const std::filesystem::path gameDir = tmp.Path / "game";
    const std::filesystem::path patchDir = gameDir / "patches" / "code_patch";
    const std::filesystem::path patchRomFsDir = patchDir / "romfs";
    const std::filesystem::path modsDir = tmp.Path / "mods";
    std::filesystem::create_directories(gameDir);
    std::filesystem::create_directories(modsDir);

    // 1. Config parser edge cases.
    Require(!ParseCodePatchEnabledConfig(std::nullopt), "missing code_patch_enabled defaults off");
    Require(!ParseCodePatchEnabledConfig(""), "empty code_patch_enabled defaults off");
    Require(!ParseCodePatchEnabledConfig("0\n"), "0 disables code patch");
    Require(!ParseCodePatchEnabledConfig("false"), "false disables code patch");
    Require(!ParseCodePatchEnabledConfig("off"), "off disables code patch");
    Require(ParseCodePatchEnabledConfig("1"), "1 enables code patch");
    Require(ParseCodePatchEnabledConfig(" 1 \r\n"), "whitespace-trimmed 1 enables code patch");
    Require(ParseCodePatchEnabledConfig("TRUE"), "case-insensitive true enables code patch");
    Require(ParseCodePatchEnabledConfig("on"), "on enables code patch");

    // 2. Label resolution precedence.
    Require(ResolveCodePatchSettingLabel("Code Patch", "") == "Code Patch",
            "default label without patch.json falls back to Code Patch");
    Require(ResolveCodePatchSettingLabel("Code Patch", "Custom Enhancement") == "Custom Enhancement",
            "default label adopts patch.json name when present");
    Require(ResolveCodePatchSettingLabel("Title Override Label", "Custom Enhancement") == "Title Override Label",
            "explicit non-default TitleIdentity label overrides patch.json name");

    const std::string manifestName = "title_native_process_manifest.json";
    const std::string pluginName = "title_aot.so";
    const std::vector<uint8_t> dummyManifest{'{', '}'};
    const std::vector<uint8_t> dummyPlugin{'E', 'L', 'F'};
    const std::vector<uint8_t> dummyCode{0x01U, 0x02U};
    WriteBytes(gameDir / manifestName, dummyManifest);
    WriteBytes(gameDir / pluginName, dummyPlugin);
    WriteBytes(gameDir / "code.bin", dummyCode);

    // 3. Unavailable (no patches/code_patch directory): always resolves Vanilla even if config enabled.
    {
        const auto plan = ResolveCtrCodePatchPlan({
            .VanillaGameDir = gameDir,
            .ManifestFilename = manifestName,
            .PluginFilename = pluginName,
            .ConfigEnabled = true,
            .RequirePluginFile = true,
        });
        Require(!plan.Available && !plan.Active, "unavailable patch slot stays inactive");
        Require(plan.ManifestPath == gameDir / manifestName &&
                    plan.PluginPath == gameDir / pluginName &&
                    plan.CodeBinPath == gameDir / "code.bin" &&
                    plan.CompanionRomFsDir.empty(),
                "unavailable patch slot resolves vanilla paths");
    }

    // 4. Incomplete patch slot (manifest present, plugin missing): stays unavailable.
    std::filesystem::create_directories(patchDir);
    WriteBytes(patchDir / manifestName, dummyManifest);
    {
        const auto plan = ResolveCtrCodePatchPlan({
            .VanillaGameDir = gameDir,
            .ManifestFilename = manifestName,
            .PluginFilename = pluginName,
            .ConfigEnabled = true,
            .RequirePluginFile = true,
        });
        Require(!plan.Available && !plan.Active, "patch slot missing plugin stays unavailable");
    }

    // 5. Complete patch slot + patch.json + companion romfs/.
    const std::vector<uint8_t> patchPluginBytes{'E', 'L', 'F', '2'};
    const std::vector<uint8_t> patchCodeBytes{0xAAU, 0xBBU};
    const std::vector<uint8_t> patchSharedBytes{0x22U, 0x22U, 0x22U, 0x22U};
    const std::vector<uint8_t> patchOnlyBytes{0x33U, 0x33U, 0x33U, 0x33U};
    WriteBytes(patchDir / pluginName, patchPluginBytes);
    WriteBytes(patchDir / "code.bin", patchCodeBytes);
    {
        std::ofstream meta(patchDir / "patch.json");
        meta << R"({"name":"Example Patch","variant":"hd_hud","has_romfs":true})";
    }
    std::filesystem::create_directories(patchRomFsDir / "data");
    WriteBytes(patchRomFsDir / "data" / "shared.bin", patchSharedBytes);
    WriteBytes(patchRomFsDir / "data" / "patch_only.bin", patchOnlyBytes);

    // 5a. Available + disabled -> Available=true, Active=false, vanilla paths, no companion RomFS.
    {
        const auto plan = ResolveCtrCodePatchPlan({
            .VanillaGameDir = gameDir,
            .ManifestFilename = manifestName,
            .PluginFilename = pluginName,
            .ConfigEnabled = false,
            .RequirePluginFile = true,
        });
        Require(plan.Available && !plan.Active, "available+disabled exposes toggle but boots vanilla");
        Require(plan.PatchName == "Example Patch" && plan.PatchVariant == "hd_hud" && plan.HasRomFsFlag,
                "patch.json metadata parsed cleanly");
        Require(plan.ManifestPath == gameDir / manifestName &&
                    plan.PluginPath == gameDir / pluginName &&
                    plan.CodeBinPath == gameDir / "code.bin" &&
                    plan.CompanionRomFsDir.empty(),
                "available+disabled keeps vanilla manifest/plugin/code and skips companion RomFS");
    }

    // 5b. Available + enabled -> Active=true, patch manifest/plugin/code, companion RomFS dir populated.
    const auto activePlan = ResolveCtrCodePatchPlan({
        .VanillaGameDir = gameDir,
        .ManifestFilename = manifestName,
        .PluginFilename = pluginName,
        .ConfigEnabled = true,
        .RequirePluginFile = true,
    });
    Require(activePlan.Available && activePlan.Active, "available+enabled activates patch slot");
    Require(activePlan.BaseGameDir == gameDir &&
                activePlan.ManifestPath == patchDir / manifestName &&
                activePlan.PluginPath == patchDir / pluginName &&
                activePlan.CodeBinPath == patchDir / "code.bin" &&
                activePlan.CompanionRomFsDir == patchRomFsDir,
            "available+enabled routes manifest/plugin/code/romfs to patches/code_patch/");

    // 6. End-to-end CtrLayeredRomFs precedence:
    //    Base romfs.bin < patches/code_patch/romfs/ < user mods/.
    SyntheticRomFsBuilder baseBuilder;
    baseBuilder.AddFile("data/base_only.bin", {0x11U, 0x11U, 0x11U, 0x11U});
    baseBuilder.AddFile("data/shared.bin", {0x10U, 0x10U, 0x10U, 0x10U});
    baseBuilder.AddFile("data/patch_only.bin", {0x12U, 0x12U, 0x12U, 0x12U});
    const std::filesystem::path baseImg = gameDir / "romfs.bin";
    WriteBytes(baseImg, baseBuilder.Build(/*wrapIvfc=*/true));

    // User mod overrides data/shared.bin with 0x44, leaving data/patch_only.bin to the code patch!
    std::filesystem::create_directories(modsDir / "user_mod" / "romfs" / "data");
    const std::vector<uint8_t> userSharedBytes{0x44U, 0x44U, 0x44U, 0x44U};
    WriteBytes(modsDir / "user_mod" / "romfs" / "data" / "shared.bin", userSharedBytes);

    CtrLayeredRomFsBuildOptions opts{};
    opts.BaseRomFsPath = baseImg;
    opts.ModsDirectory = modsDir;
    opts.BaseOverlayRomFsDirectory = activePlan.CompanionRomFsDir;
    std::string err;
    const auto discovered = DiscoverAndBuildCtrMods(opts, &err);
    Require(discovered.RomFs != nullptr && err.empty(),
            "DiscoverAndBuildCtrMods builds layered RomFS with companion code patch overlay");
    Require(discovered.ActiveModNames.size() == 1U && discovered.ActiveModNames[0] == "user_mod",
            "companion code patch overlay stays out of user ActiveModNames");

    Level3RomFsVerifier verifier(*discovered.RomFs);
    const auto baseOnly = verifier.ReadVerified("data/base_only.bin");
    const auto patchOnly = verifier.ReadVerified("data/patch_only.bin");
    const auto shared = verifier.ReadVerified("data/shared.bin");
    Require(baseOnly.has_value() && (*baseOnly)[0] == 0x11U,
            "unmodified file served from base romfs.bin");
    Require(patchOnly.has_value() && (*patchOnly)[0] == 0x33U,
            "code patch companion RomFS overrides base romfs.bin");
    Require(shared.has_value() && (*shared)[0] == 0x44U,
            "user mods/ strictly override code patch companion RomFS");

    // 7. Code-patch-scoped textures/ root & dual-variant patches/code_patch_hdhud/ slot.
    const std::filesystem::path patchTexDir = patchDir / "textures";
    std::filesystem::create_directories(patchTexDir / "HD HUD");
    {
        const auto offPlan = ResolveCtrCodePatchPlan({
            .VanillaGameDir = gameDir,
            .ManifestFilename = manifestName,
            .PluginFilename = pluginName,
            .ConfigEnabled = false,
            .RequirePluginFile = true,
            .HdHudConfigEnabled = true,
        });
        Require(offPlan.Available && !offPlan.Active && offPlan.CompanionTextureDirs.empty(),
                "disabled code patch must not expose patches/code_patch/textures/");

        const auto onPlan = ResolveCtrCodePatchPlan({
            .VanillaGameDir = gameDir,
            .ManifestFilename = manifestName,
            .PluginFilename = pluginName,
            .ConfigEnabled = true,
            .RequirePluginFile = true,
        });
        Require(onPlan.Active && onPlan.CompanionTextureDirs.size() == 1U &&
                    onPlan.CompanionTextureDirs[0] == patchTexDir.lexically_normal(),
                "active code patch exposes patches/code_patch/textures/");
    }

    // Add companion dual-variant HD HUD code-patch slot alongside base code_patch/.
    const std::filesystem::path hdHudDir = gameDir / "patches" / "code_patch_hdhud";
    const std::filesystem::path hdHudRomFsDir = hdHudDir / "romfs";
    const std::filesystem::path hdHudTexDir = hdHudDir / "textures";
    std::filesystem::create_directories(hdHudRomFsDir / "layout");
    std::filesystem::create_directories(hdHudTexDir / "HD HUD Bonus");
    WriteBytes(hdHudDir / manifestName, dummyManifest);
    const std::vector<uint8_t> hdHudPluginBytes{'E', 'L', 'F', '3'};
    const std::vector<uint8_t> hdHudCodeBytes{0xCCU, 0xDDU};
    const std::vector<uint8_t> hdHudLayoutBytes{0x55U};
    WriteBytes(hdHudDir / pluginName, hdHudPluginBytes);
    WriteBytes(hdHudDir / "code.bin", hdHudCodeBytes);
    WriteBytes(hdHudRomFsDir / "layout" / "hud.bin", hdHudLayoutBytes);
    {
        std::ofstream meta(patchDir / "patch.json");
        meta << R"({"name":"Example Patch","variant":"base","has_romfs":false})";
    }
    {
        std::ofstream meta(hdHudDir / "patch.json");
        meta << R"({"name":"Example Patch HD HUD","variant":"hd_hud","has_romfs":true})";
    }

    // 7a. Both slots exist + code_patch_enabled=0 -> vanilla, HdHudToggleable=true, no textures.
    {
        const auto plan = ResolveCtrCodePatchPlan({
            .VanillaGameDir = gameDir,
            .ManifestFilename = manifestName,
            .PluginFilename = pluginName,
            .ConfigEnabled = false,
            .RequirePluginFile = true,
            .HdHudConfigEnabled = true,
        });
        Require(plan.Available && !plan.Active && plan.HdHudAvailable && plan.HdHudToggleable &&
                    !plan.HdHudActive && plan.CompanionTextureDirs.empty() &&
                    plan.ManifestPath == gameDir / manifestName,
                "dual-variant disabled code patch boots vanilla and hides patch textures");
    }

    // 7b. Both slots exist + code_patch_enabled=1 + code_patch_hd_hud=0 (default) -> base code_patch/.
    {
        const auto plan = ResolveCtrCodePatchPlan({
            .VanillaGameDir = gameDir,
            .ManifestFilename = manifestName,
            .PluginFilename = pluginName,
            .ConfigEnabled = true,
            .RequirePluginFile = true,
            .HdHudConfigEnabled = false,
        });
        Require(plan.Available && plan.Active && plan.HdHudAvailable && plan.HdHudToggleable &&
                    !plan.HdHudActive && plan.ManifestPath == patchDir / manifestName &&
                    plan.PluginPath == patchDir / pluginName &&
                    plan.CodeBinPath == patchDir / "code.bin" &&
                    plan.CompanionTextureDirs.size() == 1U &&
                    plan.CompanionTextureDirs[0] == patchTexDir.lexically_normal(),
                "dual-variant defaults to base code_patch/ when code_patch_hd_hud is 0");
    }

    // 7c. Both slots exist + code_patch_enabled=1 + code_patch_hd_hud=1 -> code_patch_hdhud/.
    {
        const auto plan = ResolveCtrCodePatchPlan({
            .VanillaGameDir = gameDir,
            .ManifestFilename = manifestName,
            .PluginFilename = pluginName,
            .ConfigEnabled = true,
            .RequirePluginFile = true,
            .HdHudConfigEnabled = true,
        });
        Require(plan.Available && plan.Active && plan.HdHudAvailable && plan.HdHudToggleable &&
                    plan.HdHudActive && plan.ManifestPath == hdHudDir / manifestName &&
                    plan.PluginPath == hdHudDir / pluginName &&
                    plan.CodeBinPath == hdHudDir / "code.bin" &&
                    plan.CompanionRomFsDir == hdHudRomFsDir &&
                    plan.CompanionTextureDirs.size() == 2U &&
                    plan.CompanionTextureDirs[0] == hdHudTexDir.lexically_normal() &&
                    plan.CompanionTextureDirs[1] == patchTexDir.lexically_normal(),
                "dual-variant activates code_patch_hdhud/ when code_patch_hd_hud is 1 and exposes both texture roots");
    }

    // 7d. Standalone code_patch_hdhud/ (base code_patch/ absent): active when code_patch_enabled=1 even if hd_hud=0.
    std::error_code rmEc;
    std::filesystem::remove_all(patchDir, rmEc);
    {
        const auto plan = ResolveCtrCodePatchPlan({
            .VanillaGameDir = gameDir,
            .ManifestFilename = manifestName,
            .PluginFilename = pluginName,
            .ConfigEnabled = true,
            .RequirePluginFile = true,
            .HdHudConfigEnabled = false,
        });
        Require(plan.Available && plan.Active && plan.HdHudAvailable && !plan.HdHudToggleable &&
                    plan.HdHudActive && plan.ManifestPath == hdHudDir / manifestName &&
                    plan.PluginPath == hdHudDir / pluginName &&
                    plan.CompanionRomFsDir == hdHudRomFsDir &&
                    plan.CompanionTextureDirs.size() == 1U &&
                    plan.CompanionTextureDirs[0] == hdHudTexDir.lexically_normal(),
                "standalone code_patch_hdhud/ activates automatically when code_patch_enabled is 1");
    }
}

void TestBootRomFsWarmPlannerAndSharedRuntimeBacking() {
    TempDirGuard tmp("boot_warm_planner");
    const auto hotA = MakePattern(96U * 1024U, 0x31U);
    const auto hotB = MakePattern(80U * 1024U, 0x57U);
    const auto patchedOrig = MakePattern(1024U, 0x12U);
    const auto patchedNew = MakePattern(1024U, 0xA5U);

    SyntheticRomFsBuilder builder;
    builder.AddFile("Core/hot_a.bin", hotA);
    builder.AddFile("Stage/hot_b.bin", hotB);
    builder.AddFile("Patch/override.bin", patchedOrig);

    const auto romfsPath = tmp.Path / "boot_warm.romfs";
    WriteBytes(romfsPath, builder.Build(/*wrapIvfc=*/true));

    auto planFn = [](const StarboardCtr::TitleRomFsReader& reader,
                     std::vector<StarboardCtr::TitleRomFsWarmRange>& outRanges,
                     uint64_t* outSyncPrefixBytes) {
        if (outSyncPrefixBytes != nullptr) {
            *outSyncPrefixBytes = 64U * 1024U;
        }
        for (std::string_view path : {"Core/hot_a.bin", "Patch/override.bin", "Stage/hot_b.bin"}) {
            uint64_t absOff = 0U;
            uint64_t sz = 0U;
            if (reader.LocateFile(reader.Context, path, &absOff, &sz) && sz > 0U) {
                outRanges.push_back(StarboardCtr::TitleRomFsWarmRange{absOff, sz});
            }
        }
    };

    // 1. Standalone metadata-only PlanCtrBootRomFsWarmRanges reads zero payloads.
    {
        Sm3dlNativeGame::CtrLayeredRomFsBuildOptions opts{};
        opts.BaseRomFsPath = romfsPath;
        opts.PlanBootWarmRanges = planFn;
        std::vector<StarboardCtr::TitleRomFsWarmRange> ranges;
        uint64_t syncPrefix = 0U;
        std::string err;
        Require(Sm3dlNativeGame::PlanCtrBootRomFsWarmRanges(opts, ranges, &syncPrefix, &err) && err.empty(),
                "PlanCtrBootRomFsWarmRanges failed");
        Require(syncPrefix == 64U * 1024U && ranges.size() == 3U &&
                    ranges[0].Size == hotA.size() &&
                    ranges[1].Size == patchedOrig.size() &&
                    ranges[2].Size == hotB.size(),
                "PlanCtrBootRomFsWarmRanges returned unexpected ranges or sync prefix");
    }

    // 2. DiscoverAndBuildCtrMods with PlanBootWarmRanges only (no mods/virtual
    //    files) preserves RomFs == nullptr fast-path bypass while populating warm ranges.
    {
        Sm3dlNativeGame::CtrLayeredRomFsBuildOptions opts{};
        opts.BaseRomFsPath = romfsPath;
        opts.PlanBootWarmRanges = planFn;
        std::string err;
        const auto discovered = Sm3dlNativeGame::DiscoverAndBuildCtrMods(opts, &err);
        Require(err.empty() && discovered.RomFs == nullptr,
                "PlanBootWarmRanges-only discovery must keep RomFs nullptr fast-path bypass");
        Require(discovered.BootWarmSyncPrefixBytes == 64U * 1024U &&
                    discovered.BootWarmRanges.size() == 3U,
                "PlanBootWarmRanges-only discovery did not populate BootWarmRanges");
    }

    // 3. Combined BuildVirtualFiles + PlanBootWarmRanges + shared RuntimeBaseRomFsFile:
    //    - Build() uses lightweight sequential stream and leaves runtime block cache empty.
    //    - PlanBootWarmRanges skips files already overridden by BuildVirtualFiles.
    //    - Warming the shared block cache satisfies subsequent CtrLayeredRomFs reads
    //      from RAM with zero extra disk reads.
    {
        auto sharedBlockCache = std::make_shared<Sm3dlNativeGame::CtrRomFsBlockCache>(romfsPath);
        auto runtimeBacking = Sm3dlNativeGame::WrapCtrRomFsBackingFile(sharedBlockCache);
        Require(runtimeBacking != nullptr, "WrapCtrRomFsBackingFile returned null");

        Sm3dlNativeGame::CtrLayeredRomFsBuildOptions opts{};
        opts.BaseRomFsPath = romfsPath;
        opts.RuntimeBaseRomFsFile = runtimeBacking;
        opts.BuildVirtualFiles = [&patchedNew](
                                     const StarboardCtr::TitleRomFsReader&,
                                     std::vector<StarboardCtr::TitleVirtualRomFsFile>& outFiles) {
            StarboardCtr::TitleVirtualRomFsFile vf{};
            vf.Path = "Patch/override.bin";
            vf.VirtualSize = patchedNew.size();
            vf.StaticData = patchedNew;
            outFiles.push_back(std::move(vf));
        };
        opts.PlanBootWarmRanges = planFn;

        std::string err;
        const auto discovered = Sm3dlNativeGame::DiscoverAndBuildCtrMods(opts, &err);
        Require(err.empty() && discovered.RomFs != nullptr,
                "DiscoverAndBuildCtrMods with virtual override + warm planner failed");
        Require(sharedBlockCache->CachedBlockCount() == 0U &&
                    sharedBlockCache->StreamReadCallCount() == 0U,
                "CtrLayeredRomFs::Build polluted shared RuntimeBaseRomFsFile cache during Build()");
        Require(discovered.BootWarmRanges.size() == 2U &&
                    discovered.BootWarmRanges[0].Size == hotA.size() &&
                    discovered.BootWarmRanges[1].Size == hotB.size(),
                "PlanBootWarmRanges did not exclude virtual-overridden file");

        std::vector<Sm3dlNativeGame::CtrRomFsWarmRange> workerRanges;
        for (const auto& r : discovered.BootWarmRanges) {
            workerRanges.push_back(Sm3dlNativeGame::CtrRomFsWarmRange{r.AbsoluteOffset, r.Size});
        }
        {
            Sm3dlNativeGame::CtrRomFsWarmWorker worker;
            worker.SubmitBackgroundWarmRanges(sharedBlockCache, workerRanges, /*maxCachedBlocksCap=*/16U);
            worker.DrainAll();
        }
        const uint64_t diskReadsAfterWarm = sharedBlockCache->StreamReadCallCount();
        Require(diskReadsAfterWarm > 0U && sharedBlockCache->CachedBlockCount() > 0U,
                "background warm did not populate shared block cache");

        Level3RomFsVerifier verifier(*discovered.RomFs);
        Require(verifier.ReadVerified("Core/hot_a.bin") == hotA &&
                    verifier.ReadVerified("Stage/hot_b.bin") == hotB &&
                    verifier.ReadVerified("Patch/override.bin") == patchedNew,
                "CtrLayeredRomFs read mismatch after background warm");
        Require(sharedBlockCache->StreamReadCallCount() == diskReadsAfterWarm,
                "CtrLayeredRomFs base reads missed RAM cache after shared background warm");
    }
}

void TestWarmWorkerPacedBackgroundPreemptedByUrgentRead() {
    TempDirGuard tmp("ctr_warm_worker_pacing_preempt");
    const std::filesystem::path backingPath = tmp.Path / "backing.bin";
    constexpr size_t kFileBytes = 512U * 1024U; // 4 x 128 KiB chunks
    std::vector<uint8_t> payload(kFileBytes);
    for (size_t i = 0U; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 37U + 11U) & 0xFFU);
    }
    WriteBytes(backingPath, payload);

    auto cache = std::make_shared<Sm3dlNativeGame::CtrRomFsBlockCache>(backingPath);
    Sm3dlNativeGame::CtrRomFsWarmWorker worker;
    worker.SetBackgroundPacingForTest(std::chrono::milliseconds(200),
                                      std::chrono::milliseconds(150));

    const std::array<Sm3dlNativeGame::CtrRomFsWarmRange, 1> bgRanges{{
        {0U, 3U * 128U * 1024U},
    }};
    worker.SubmitBackgroundWarmRanges(cache, bgRanges, /*maxCachedBlocksCap=*/64U);

    // Wait for the first 128 KiB background chunk to complete so the worker
    // enters its 200 ms inter-chunk microSD pacing wait.
    const auto waitFirstStart = std::chrono::steady_clock::now();
    while (cache->StreamReadCallCount() == 0U &&
           std::chrono::steady_clock::now() - waitFirstStart < std::chrono::milliseconds(1000)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    Require(cache->StreamReadCallCount() >= 1U && worker.BackgroundWarmPending(),
            "first background warm chunk did not start or enter pacing sleep");

    // Submit an urgent parked guest read on the 4th 128 KiB region while the
    // worker is sleeping in the 200 ms background pacing interval; it must
    // preempt immediately without waiting out the 200 ms sleep.
    const auto urgentStart = std::chrono::steady_clock::now();
    auto urgentJob = worker.Submit(cache, 3U * 128U * 1024U, 64U * 1024U);
    while (!urgentJob->Done.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() - urgentStart < std::chrono::milliseconds(1000)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto urgentMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - urgentStart)
                              .count();
    Require(urgentJob->Done.load(std::memory_order_acquire),
            "urgent read did not complete");
    Require(urgentMs < 120,
            "urgent read waited out background warm pacing sleep instead of preempting immediately");

    // Switch to short pacing so DrainAll finishes the remaining background chunks fast.
    worker.SetBackgroundPacingForTest(std::chrono::milliseconds(1),
                                      std::chrono::milliseconds(1));
    worker.DrainAll();
    Require(!worker.BackgroundWarmPending() && cache->CachedBlockCount() >= 7U,
            "background warm did not finish cleanly after urgent preemption");
}

void TestWarmWorkerColdBootDeferralAllowsUrgentReads() {
    TempDirGuard tmp("ctr_warm_worker_defer");
    const std::filesystem::path backingPath = tmp.Path / "backing.bin";
    constexpr size_t kFileBytes = 384U * 1024U; // 3 x 128 KiB chunks
    std::vector<uint8_t> payload(kFileBytes);
    for (size_t i = 0U; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 19U + 5U) & 0xFFU);
    }
    WriteBytes(backingPath, payload);

    auto cache = std::make_shared<Sm3dlNativeGame::CtrRomFsBlockCache>(backingPath);
    Sm3dlNativeGame::CtrRomFsWarmWorker worker;
    worker.SetBackgroundPacingForTest(std::chrono::milliseconds(1),
                                      std::chrono::milliseconds(1));
    worker.SetBackgroundWarmDeferred(true);
    Require(worker.BackgroundWarmDeferred(), "worker should report deferred state");

    const std::array<Sm3dlNativeGame::CtrRomFsWarmRange, 1> bgRanges{{
        {0U, 2U * 128U * 1024U},
    }};
    worker.SubmitBackgroundWarmRanges(cache, bgRanges, /*maxCachedBlocksCap=*/64U);

    // While deferred, background warm chunks must NOT touch disk.
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    Require(cache->StreamReadCallCount() == 0U && cache->CachedBlockCount() == 0U &&
                worker.BackgroundWarmPending(),
            "deferred background warm must not execute while cold-boot deferral is active");

    // Urgent parked guest reads MUST still execute immediately while deferred!
    const auto urgentStart = std::chrono::steady_clock::now();
    auto urgentJob = worker.Submit(cache, 2U * 128U * 1024U, 64U * 1024U);
    while (!urgentJob->Done.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() - urgentStart < std::chrono::milliseconds(500)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    Require(urgentJob->Done.load(std::memory_order_acquire),
            "urgent read was blocked by background warm deferral");
    const uint64_t readsAfterUrgent = cache->StreamReadCallCount();
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    Require(cache->StreamReadCallCount() == readsAfterUrgent && worker.BackgroundWarmPending(),
            "background warm resumed prematurely while still deferred");

    // Clearing deferral wakes the worker promptly and drains all background ranges.
    worker.SetBackgroundWarmDeferred(false);
    Require(!worker.BackgroundWarmDeferred(), "worker should report cleared deferral");
    worker.DrainAll();
    Require(!worker.BackgroundWarmPending() && cache->CachedBlockCount() >= 5U,
            "background warm did not dispatch promptly after clearing deferral");
}

void TestBootRomFsWarmPlannerIncludesLazyMemoryBaseRanges() {
    TempDirGuard tmp("boot_warm_lazy_base");
    const auto hotA = MakePattern(64U * 1024U, 0x11U);
    const auto staticOrig = MakePattern(4096U, 0x22U);
    const auto staticNew = MakePattern(4096U, 0xA2U);
    const auto lazyTile0 = MakePattern(48U * 1024U, 0x33U);
    const auto lazyTile1 = MakePattern(48U * 1024U, 0x44U);

    SyntheticRomFsBuilder builder;
    builder.AddFile("Core/hot_a.bin", hotA);
    builder.AddFile("Patch/static_override.bin", staticOrig);
    builder.AddFile("World/tile0.bin", lazyTile0);
    builder.AddFile("World/tile1.bin", lazyTile1);

    const auto romfsPath = tmp.Path / "boot_warm_lazy.romfs";
    WriteBytes(romfsPath, builder.Build(/*wrapIvfc=*/true));

    auto sharedBlockCache = std::make_shared<Sm3dlNativeGame::CtrRomFsBlockCache>(romfsPath);
    auto runtimeBacking = Sm3dlNativeGame::WrapCtrRomFsBackingFile(sharedBlockCache);
    Require(runtimeBacking != nullptr, "WrapCtrRomFsBackingFile returned null");

    Sm3dlNativeGame::CtrLayeredRomFsBuildOptions opts{};
    opts.BaseRomFsPath = romfsPath;
    opts.RuntimeBaseRomFsFile = runtimeBacking;
    opts.BuildVirtualFiles = [&staticNew](
                                 const StarboardCtr::TitleRomFsReader& reader,
                                 std::vector<StarboardCtr::TitleVirtualRomFsFile>& outFiles) {
        StarboardCtr::TitleVirtualRomFsFile sf{};
        sf.Path = "/Patch/static_override.bin";
        sf.VirtualSize = staticNew.size();
        sf.StaticData = staticNew;
        outFiles.push_back(std::move(sf));

        for (std::string_view p : {"/World/tile0.bin", "/World/tile1.bin"}) {
            uint64_t off = 0U;
            uint64_t sz = 0U;
            Require(reader.LocateFile(reader.Context, p, &off, &sz),
                    "LocateFile for lazy tile in BuildVirtualFiles");
            StarboardCtr::TitleVirtualRomFsFile lf{};
            lf.Path = std::string(p);
            // Distinct virtual size (> base size) verifies PlanBootWarmRanges
            // exposes the base file size rather than synthesized virtual size.
            lf.VirtualSize = sz + 128U;
            lf.LazyGenerator = [off, sz](const StarboardCtr::TitleRomFsReadRangeFn& readRange,
                                         std::vector<uint8_t>& outBytes) -> bool {
                std::vector<uint8_t> base(static_cast<size_t>(sz));
                if (!readRange(off, base)) return false;
                outBytes.resize(static_cast<size_t>(sz + 128U), 0x7EU);
                std::memcpy(outBytes.data(), base.data(), base.size());
                outBytes[0] ^= 0x5AU;
                return true;
            };
            outFiles.push_back(std::move(lf));
        }

        // Purely virtual lazy file with no underlying base file must NOT emit a warm range.
        StarboardCtr::TitleVirtualRomFsFile vfOnly{};
        vfOnly.Path = "/World/virtual_only.bin";
        vfOnly.VirtualSize = 2048U;
        vfOnly.LazyGenerator = [](const StarboardCtr::TitleRomFsReadRangeFn&,
                                  std::vector<uint8_t>& outBytes) -> bool {
            outBytes.assign(2048U, 0x99U);
            return true;
        };
        outFiles.push_back(std::move(vfOnly));
    };
    opts.PlanBootWarmRanges = [](const StarboardCtr::TitleRomFsReader& reader,
                                 std::vector<StarboardCtr::TitleRomFsWarmRange>& outRanges,
                                 uint64_t* outSyncPrefixBytes) {
        if (outSyncPrefixBytes != nullptr) {
            *outSyncPrefixBytes = 0U;
        }
        for (std::string_view p : {"/Core/hot_a.bin", "/Patch/static_override.bin",
                                   "/World/tile0.bin", "/World/tile1.bin",
                                   "/World/virtual_only.bin"}) {
            uint64_t absOff = 0U;
            uint64_t sz = 0U;
            if (reader.LocateFile(reader.Context, p, &absOff, &sz) && sz > 0U) {
                outRanges.push_back(StarboardCtr::TitleRomFsWarmRange{absOff, sz});
            }
        }
    };

    std::string err;
    const auto discovered = Sm3dlNativeGame::DiscoverAndBuildCtrMods(opts, &err);
    Require(err.empty() && discovered.RomFs != nullptr,
            "DiscoverAndBuildCtrMods with LazyMemory + PlanBootWarmRanges failed");
    Require(discovered.BootWarmRanges.size() == 3U &&
                discovered.BootWarmRanges[0].Size == hotA.size() &&
                discovered.BootWarmRanges[1].Size == lazyTile0.size() &&
                discovered.BootWarmRanges[2].Size == lazyTile1.size(),
            "PlanBootWarmRanges must include LazyMemory shadowed base ranges and omit MemoryBuffer/virtual-only files");

    std::vector<Sm3dlNativeGame::CtrRomFsWarmRange> workerRanges;
    for (const auto& r : discovered.BootWarmRanges) {
        workerRanges.push_back(Sm3dlNativeGame::CtrRomFsWarmRange{r.AbsoluteOffset, r.Size});
    }
    {
        Sm3dlNativeGame::CtrRomFsWarmWorker worker;
        worker.SubmitBackgroundWarmRanges(sharedBlockCache, workerRanges, /*maxCachedBlocksCap=*/32U);
        worker.DrainAll();
    }
    const uint64_t diskReadsAfterWarm = sharedBlockCache->StreamReadCallCount();
    Require(diskReadsAfterWarm > 0U, "warm worker populated shared block cache for lazy backing files");

    Level3RomFsVerifier verifier(*discovered.RomFs);
    const auto gotTile0 = verifier.ReadVerified("World/tile0.bin");
    const auto gotTile1 = verifier.ReadVerified("World/tile1.bin");
    const auto gotStatic = verifier.ReadVerified("Patch/static_override.bin");
    const auto gotVirtualOnly = verifier.ReadVerified("World/virtual_only.bin");
    Require(gotTile0.has_value() && gotTile0->size() == lazyTile0.size() + 128U &&
                (*gotTile0)[0] == static_cast<uint8_t>(lazyTile0[0] ^ 0x5AU),
            "Lazy tile 0 synthesized correctly from warmed base cache");
    Require(gotTile1.has_value() && gotTile1->size() == lazyTile1.size() + 128U &&
                (*gotTile1)[0] == static_cast<uint8_t>(lazyTile1[0] ^ 0x5AU),
            "Lazy tile 1 synthesized correctly from warmed base cache");
    Require(gotStatic.has_value() && *gotStatic == staticNew,
            "Static override bytes intact alongside LazyMemory warm ranges");
    Require(gotVirtualOnly.has_value() && gotVirtualOnly->size() == 2048U && (*gotVirtualOnly)[0] == 0x99U,
            "Virtual-only lazy file reads cleanly");
    Require(sharedBlockCache->StreamReadCallCount() == diskReadsAfterWarm,
            "LazyMemory generators must read shadowed base bytes from warmed RAM cache with zero extra disk I/O");
}

void TestLazyVirtualRomFsSpatialNeighborPrefetch() {
    TempDirGuard tmp("lazy_spatial_neighbors");
    SyntheticRomFsBuilder builder;
    // 10 tiles: center (0), 8 direct 1-hop neighbors (1..8), 1 distant 2-hop tile (9).
    constexpr size_t kTileCount = 10U;
    std::array<std::string, kTileCount> names;
    for (size_t i = 0U; i < kTileCount; ++i) {
        names[i] = "/Grid/tile_" + std::to_string(i) + ".bin";
        builder.AddFile("Grid/tile_" + std::to_string(i) + ".bin",
                        MakePattern(4096U, static_cast<uint8_t>(0x10U + i)));
    }
    const auto romfsPath = tmp.Path / "grid_neighbors.romfs";
    WriteBytes(romfsPath, builder.Build(/*wrapIvfc=*/true));

    std::array<std::atomic<int>, kTileCount> genCalls{};
    for (auto& c : genCalls) c.store(0);

    Sm3dlNativeGame::CtrLayeredRomFsBuildOptions opts{};
    opts.BaseRomFsPath = romfsPath;
    opts.BuildVirtualFiles = [&names, &genCalls](
                                 const StarboardCtr::TitleRomFsReader& reader,
                                 std::vector<StarboardCtr::TitleVirtualRomFsFile>& out) {
        for (size_t i = 0U; i < kTileCount; ++i) {
            uint64_t off = 0U;
            uint64_t sz = 0U;
            Require(reader.LocateFile(reader.Context, names[i], &off, &sz),
                    "LocateFile for grid tile");
            StarboardCtr::TitleVirtualRomFsFile vf{};
            vf.Path = names[i];
            vf.VirtualSize = sz;
            if (i == 0U) {
                // Include self, duplicate, invalid/missing path, all 8 direct
                // neighbors, plus a 9th entry to verify dedup and 8-neighbor cap.
                vf.PrefetchNeighborPaths = {
                    names[0],
                    "/Grid/missing_tile.bin",
                    names[1],
                    names[2],
                    names[1], // duplicate
                    "Grid/tile_3.bin", // without leading slash
                    names[4],
                    names[5],
                    names[6],
                    names[7],
                    names[8],
                    names[9], // 9th unique neighbor -> must be capped off
                };
            } else if (i == 1U) {
                // Neighbor 1 points to 2-hop tile 9; reading tile 0 must NOT
                // recursively trigger prefetch of tile 9!
                vf.PrefetchNeighborPaths = {names[0], names[9]};
            }
            vf.LazyGenerator = [&genCalls, i, off, sz](
                                   const StarboardCtr::TitleRomFsReadRangeFn& readRange,
                                   std::vector<uint8_t>& bytes) -> bool {
                genCalls[i].fetch_add(1);
                bytes.resize(static_cast<size_t>(sz));
                if (!readRange(off, bytes)) return false;
                bytes[0] ^= static_cast<uint8_t>(0x30U + i);
                return true;
            };
            out.push_back(std::move(vf));
        }
    };

    std::string err;
    auto layered = Sm3dlNativeGame::CtrLayeredRomFs::Build(opts, {}, &err);
    Require(layered != nullptr && err.empty(), "Build spatial neighbor layered RomFS");
    Level3RomFsVerifier verifier(*layered);

    // Reading tile 0 twice (simulating multi-chunk reads of the same tile) must
    // trigger background prefetch of neighbors 1..8 without cancelling them.
    const auto got0 = verifier.ReadVerified("Grid/tile_0.bin");
    const auto got0Again = verifier.ReadVerified("Grid/tile_0.bin");
    Require(got0.has_value() && got0Again.has_value() && *got0 == *got0Again &&
                genCalls[0].load() == 1,
            "Repeated reads of center tile hit cache with single synthesis");

    for (int iter = 0; iter < 300; ++iter) {
        bool allDone = true;
        for (size_t i = 1U; i <= 8U; ++i) {
            if (genCalls[i].load() < 1) {
                allDone = false;
                break;
            }
        }
        if (allDone) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    for (size_t i = 1U; i <= 8U; ++i) {
        Require(genCalls[i].load() == 1,
                "Direct spatial neighbor synthesized exactly once in background");
    }
    Require(genCalls[9].load() == 0,
            "9th capped neighbor and 2-hop transitive tile must not be prefetched from center tile");

    // Reading all 8 prefetched neighbors must hit cache with ZERO duplicate synthesis.
    for (size_t i = 1U; i <= 8U; ++i) {
        const auto got = verifier.ReadVerified("Grid/tile_" + std::to_string(i) + ".bin");
        Require(got.has_value() && got->size() == 4096U &&
                    (*got)[0] == static_cast<uint8_t>((0x10U + i) ^ (0x30U + i)),
                "Prefetched spatial neighbor payload matches");
        Require(genCalls[i].load() == 1,
                "Demand read of prefetched neighbor hits cache with zero re-synthesis");
    }
}

void TestLazyBufferCacheByteCapAnd32SlotLru() {
    TempDirGuard tmp("lazy_byte_cap_lru");
    // Part A: Strict byte budget (3 x 4 KiB = 12 KiB) across 6 tiles of 4 KiB each.
    {
        SyntheticRomFsBuilder builder;
        constexpr size_t kCount = 6U;
        for (size_t i = 0U; i < kCount; ++i) {
            builder.AddFile("Cap/t" + std::to_string(i) + ".bin",
                            MakePattern(4096U, static_cast<uint8_t>(0x40U + i)));
        }
        const auto romfsPath = tmp.Path / "cap_6.romfs";
        WriteBytes(romfsPath, builder.Build(/*wrapIvfc=*/true));

        std::array<std::atomic<int>, kCount> genCalls{};
        for (auto& c : genCalls) c.store(0);

        Sm3dlNativeGame::CtrLayeredRomFsBuildOptions opts{};
        opts.BaseRomFsPath = romfsPath;
        opts.LazyBufferCacheMaxBytes = 3U * 4096U;
        opts.BuildVirtualFiles = [&genCalls](
                                     const StarboardCtr::TitleRomFsReader& reader,
                                     std::vector<StarboardCtr::TitleVirtualRomFsFile>& out) {
            for (size_t i = 0U; i < kCount; ++i) {
                const std::string p = "/Cap/t" + std::to_string(i) + ".bin";
                uint64_t off = 0U;
                uint64_t sz = 0U;
                Require(reader.LocateFile(reader.Context, p, &off, &sz), "LocateFile cap tile");
                StarboardCtr::TitleVirtualRomFsFile vf{};
                vf.Path = p;
                vf.VirtualSize = sz;
                // Attach 4 neighbors to t0 to verify background prefetch never evicts
                // the active demand tile or exceeds the byte cap.
                if (i == 0U) {
                    vf.PrefetchNeighborPaths = {
                        "/Cap/t1.bin", "/Cap/t2.bin", "/Cap/t3.bin", "/Cap/t4.bin"
                    };
                }
                vf.LazyGenerator = [&genCalls, i, off, sz](
                                       const StarboardCtr::TitleRomFsReadRangeFn& readRange,
                                       std::vector<uint8_t>& bytes) -> bool {
                    genCalls[i].fetch_add(1);
                    bytes.resize(static_cast<size_t>(sz));
                    return readRange(off, bytes);
                };
                out.push_back(std::move(vf));
            }
        };

        std::string err;
        auto layered = Sm3dlNativeGame::CtrLayeredRomFs::Build(opts, {}, &err);
        Require(layered != nullptr && err.empty() &&
                    layered->LazyBufferCacheMaxBytes() == 3U * 4096U,
                "Build byte-capped layered RomFS");
        Level3RomFsVerifier verifier(*layered);

        // Read t0: t0 + at most 2 prefetched neighbors fit in 12 KiB; t0 itself must stay hot.
        Require(verifier.ReadVerified("Cap/t0.bin").has_value(), "Read cap t0");
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        Require(layered->LazyBufferCacheBytes() <= 3U * 4096U &&
                    layered->LazyBufferCacheEntryCount() <= 3U,
                "Background prefetch respects strict LazyBufferCacheMaxBytes");
        Require(verifier.ReadVerified("Cap/t0.bin").has_value() && genCalls[0].load() == 1,
                "Background prefetch must never evict the active demand tile");

        // Sequentially demand-read t1..t5: only the 3 most recent (t3, t4, t5) remain cached.
        for (size_t i = 1U; i < kCount; ++i) {
            Require(verifier.ReadVerified("Cap/t" + std::to_string(i) + ".bin").has_value(),
                    "Demand read under tight byte cap");
            Require(layered->LazyBufferCacheBytes() <= 3U * 4096U &&
                        layered->LazyBufferCacheEntryCount() <= 3U,
                    "Demand read LRU eviction strictly enforces byte cap");
        }
        const int g3 = genCalls[3].load();
        const int g4 = genCalls[4].load();
        const int g5 = genCalls[5].load();
        const int g0 = genCalls[0].load();
        Require(verifier.ReadVerified("Cap/t3.bin").has_value() &&
                    verifier.ReadVerified("Cap/t4.bin").has_value() &&
                    verifier.ReadVerified("Cap/t5.bin").has_value(),
                "Re-read 3 most recent tiles");
        Require(genCalls[3].load() == g3 && genCalls[4].load() == g4 && genCalls[5].load() == g5,
                "3 most recent tiles remained cache-resident under 12 KiB cap");
        Require(verifier.ReadVerified("Cap/t0.bin").has_value() && genCalls[0].load() == g0 + 1,
                "Evicted oldest tile re-synthesizes cleanly on subsequent read");
    }

    // Part B: 32-slot capacity under default 128 MiB cap keeps 32 hot tiles resident.
    {
        SyntheticRomFsBuilder builder;
        constexpr size_t kSlotTestCount = 34U;
        for (size_t i = 0U; i < kSlotTestCount; ++i) {
            builder.AddFile("Slots/s" + std::to_string(i) + ".bin",
                            MakePattern(1024U, static_cast<uint8_t>(i)));
        }
        const auto romfsPath = tmp.Path / "slots_34.romfs";
        WriteBytes(romfsPath, builder.Build(/*wrapIvfc=*/true));

        std::array<std::atomic<int>, kSlotTestCount> genCalls{};
        for (auto& c : genCalls) c.store(0);

        Sm3dlNativeGame::CtrLayeredRomFsBuildOptions opts{};
        opts.BaseRomFsPath = romfsPath;
        opts.BuildVirtualFiles = [&genCalls](
                                     const StarboardCtr::TitleRomFsReader& reader,
                                     std::vector<StarboardCtr::TitleVirtualRomFsFile>& out) {
            for (size_t i = 0U; i < kSlotTestCount; ++i) {
                const std::string p = "/Slots/s" + std::to_string(i) + ".bin";
                uint64_t off = 0U;
                uint64_t sz = 0U;
                Require(reader.LocateFile(reader.Context, p, &off, &sz), "LocateFile slot tile");
                StarboardCtr::TitleVirtualRomFsFile vf{};
                vf.Path = p;
                vf.VirtualSize = sz;
                vf.LazyGenerator = [&genCalls, i, off, sz](
                                       const StarboardCtr::TitleRomFsReadRangeFn& readRange,
                                       std::vector<uint8_t>& bytes) -> bool {
                    genCalls[i].fetch_add(1);
                    bytes.resize(static_cast<size_t>(sz));
                    return readRange(off, bytes);
                };
                out.push_back(std::move(vf));
            }
        };

        std::string err;
        auto layered = Sm3dlNativeGame::CtrLayeredRomFs::Build(opts, {}, &err);
        Require(layered != nullptr && err.empty() &&
                    layered->LazyBufferCacheMaxBytes() ==
                        Sm3dlNativeGame::CtrLayeredRomFs::kDefaultLazyBufferCacheMaxBytes,
                "Build 32-slot default-cap layered RomFS");
        Level3RomFsVerifier verifier(*layered);

        for (size_t i = 0U; i < kSlotTestCount; ++i) {
            Require(verifier.ReadVerified("Slots/s" + std::to_string(i) + ".bin").has_value(),
                    "Read 34 slot test tiles");
        }
        Require(layered->LazyBufferCacheEntryCount() == 32U &&
                    layered->LazyBufferCacheBytes() == 32U * 1024U,
                "Lazy buffer cache retains 32 hot slots under default 128 MiB byte cap");
        for (size_t i = 2U; i < kSlotTestCount; ++i) {
            Require(verifier.ReadVerified("Slots/s" + std::to_string(i) + ".bin").has_value() &&
                        genCalls[i].load() == 1,
                    "All 32 most recent tiles remain cache-hit without re-synthesis");
        }
    }
}

void TestLazyPrefetchSettleDelayAndWakeOnStop() {
    TempDirGuard tmp("prefetch_settle");
    SyntheticRomFsBuilder builder;
    builder.AddFile("World/a.bin", MakePattern(2048U, 0x11U));
    builder.AddFile("World/b.bin", MakePattern(2048U, 0x22U));
    const auto romfsPath = tmp.Path / "settle.romfs";
    WriteBytes(romfsPath, builder.Build(/*wrapIvfc=*/true));

    // Part A: Configurable settle delay defers follower prefetch during the settle
    // window, then runs it cleanly once the window expires.
    {
        std::atomic<int> genA{0};
        std::atomic<int> genB{0};
        Sm3dlNativeGame::CtrLayeredRomFsBuildOptions opts{};
        opts.BaseRomFsPath = romfsPath;
        opts.BuildVirtualFiles = [&genA, &genB](
                                     const StarboardCtr::TitleRomFsReader& reader,
                                     std::vector<StarboardCtr::TitleVirtualRomFsFile>& out) {
            const std::array<std::pair<const char*, std::atomic<int>*>, 2> specs{{
                {"/World/a.bin", &genA},
                {"/World/b.bin", &genB},
            }};
            for (const auto& [path, counter] : specs) {
                uint64_t off = 0U, sz = 0U;
                Require(reader.LocateFile(reader.Context, path, &off, &sz), "LocateFile settle");
                StarboardCtr::TitleVirtualRomFsFile vf{};
                vf.Path = path;
                vf.VirtualSize = sz;
                vf.PrefetchGroup = 1U;
                if (std::string_view(path) == "/World/a.bin") {
                    vf.PrefetchNeighborPaths = {"/World/b.bin"};
                }
                vf.LazyGenerator = [counter, off, sz](
                                       const StarboardCtr::TitleRomFsReadRangeFn& readRange,
                                       std::vector<uint8_t>& bytes) -> bool {
                    counter->fetch_add(1, std::memory_order_relaxed);
                    bytes.resize(static_cast<size_t>(sz));
                    return readRange(off, bytes);
                };
                out.push_back(std::move(vf));
            }
        };
        std::string err;
        auto layered = Sm3dlNativeGame::CtrLayeredRomFs::Build(opts, {}, &err);
        Require(layered != nullptr && err.empty(), "Build settle-delay layered RomFS");
        Require(layered->LazyPrefetchSettleDelay() == std::chrono::milliseconds{0},
                "Host default prefetch settle delay must be 0 ms");
        layered->SetLazyPrefetchSettleDelay(std::chrono::milliseconds{100});
        Require(layered->LazyPrefetchSettleDelay() == std::chrono::milliseconds{100},
                "SetLazyPrefetchSettleDelay must update delay");
        Level3RomFsVerifier verifier(*layered);
        Require(verifier.ReadVerified("World/a.bin").has_value() && genA.load() == 1,
                "Demand read of a.bin succeeds");
        std::this_thread::sleep_for(std::chrono::milliseconds{30});
        Require(genB.load() == 0,
                "Follower prefetch must remain quiet during active settle window");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds{1000};
        while (genB.load() == 0 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds{10});
        }
        Require(genB.load() == 1,
                "Follower prefetch must run after settle window expires");
    }

    // Part B: Destructor wakes worker immediately out of a long wait_until without stalling.
    {
        std::atomic<int> genB{0};
        Sm3dlNativeGame::CtrLayeredRomFsBuildOptions opts{};
        opts.BaseRomFsPath = romfsPath;
        opts.BuildVirtualFiles = [&genB](
                                     const StarboardCtr::TitleRomFsReader& reader,
                                     std::vector<StarboardCtr::TitleVirtualRomFsFile>& out) {
            for (const char* path : {"/World/a.bin", "/World/b.bin"}) {
                uint64_t off = 0U, sz = 0U;
                Require(reader.LocateFile(reader.Context, path, &off, &sz), "LocateFile wake");
                StarboardCtr::TitleVirtualRomFsFile vf{};
                vf.Path = path;
                vf.VirtualSize = sz;
                vf.PrefetchGroup = 1U;
                const bool isB = (std::string_view(path) == "/World/b.bin");
                if (!isB) {
                    vf.PrefetchNeighborPaths = {"/World/b.bin"};
                }
                vf.LazyGenerator = [&genB, isB, off, sz](
                                       const StarboardCtr::TitleRomFsReadRangeFn& readRange,
                                       std::vector<uint8_t>& bytes) -> bool {
                    if (isB) genB.fetch_add(1, std::memory_order_relaxed);
                    bytes.resize(static_cast<size_t>(sz));
                    return readRange(off, bytes);
                };
                out.push_back(std::move(vf));
            }
        };
        std::string err;
        auto layered = Sm3dlNativeGame::CtrLayeredRomFs::Build(opts, {}, &err);
        Require(layered != nullptr && err.empty(), "Build wake-on-stop layered RomFS");
        layered->SetLazyPrefetchSettleDelay(std::chrono::milliseconds{5000});
        Level3RomFsVerifier verifier(*layered);
        Require(verifier.ReadVerified("World/a.bin").has_value(), "Demand read triggers 5s wait_until");
        std::this_thread::sleep_for(std::chrono::milliseconds{20});
        const auto t0 = std::chrono::steady_clock::now();
        layered.reset();
        const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        Require(elapsedMs < 500 && genB.load() == 0,
                "Destructor must wake prefetch worker immediately out of wait_until without running deferred job");
    }
}

} // namespace

int main() {
    TestDirectIpsAndBpsPatchers();
    TestFastPathBypassAndJunkSkip();
    TestFullOverlayPatchesDeletesAndCrossExtentReads();
    TestModsJsonPriorityFormatsAndFingerprint();
    TestHostFileLruCacheEviction();
    TestDeleteOnlyModDoesNotBypass();
    TestChainedPatchesAcrossModsAndBadConfig();
    TestBaseRomFsUsesCachedCoalescedBacking();
    TestLazyVirtualRomFsAsyncWarmAndCache();
    TestLazyVirtualRomFsSequentialPrefetchGroup();
    TestDualPayloadCodePatchPlannerAndRomFsPrecedence();
    TestBootRomFsWarmPlannerAndSharedRuntimeBacking();
    TestWarmWorkerPacedBackgroundPreemptedByUrgentRead();
    TestWarmWorkerColdBootDeferralAllowsUrgentReads();
    TestBootRomFsWarmPlannerIncludesLazyMemoryBaseRanges();
    TestLazyVirtualRomFsSpatialNeighborPrefetch();
    TestLazyBufferCacheByteCapAnd32SlotLru();
    TestLazyPrefetchSettleDelayAndWakeOnStop();

    if (gFailures != 0) {
        std::fprintf(stderr, "ctr_layered_romfs_tests: %d failure(s)\n", gFailures);
        return 1;
    }
    std::puts("ctr_layered_romfs_tests: PASS");
    return 0;
}
