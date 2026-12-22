// Tests of the game language file, non-throwing RomFS language detection,
// Switch system-language mapping, and language resolution (sm3dl_game_language.h).
#include "sm3dl_game_language.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using Sm3dlNativeGame::CtrLanguageCodeFromSystemId;
using Sm3dlNativeGame::DetectGameLanguages;
using Sm3dlNativeGame::GameLanguage;
using Sm3dlNativeGame::GameLanguageSettings;
using Sm3dlNativeGame::MapSwitchLanguageCodeToCtrSystemId;
using Sm3dlNativeGame::MapSwitchSetLanguageToCtrSystemId;
using Sm3dlNativeGame::NormalizeSupportedLanguageCode;
using Sm3dlNativeGame::QuerySwitchSystemLanguageId;
using Sm3dlNativeGame::ResolveGameLanguage;
using Sm3dlNativeGame::ResolveUiLanguageCode;
using Sm3dlNativeGame::TryDetectGameLanguages;

namespace {
int gFailures = 0;
void Require(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++gFailures;
    }
}
std::string ReadAll(const std::filesystem::path& path) {
    std::ifstream file(path);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}
void WriteAll(const std::filesystem::path& path, const std::string& text) {
    std::ofstream file(path, std::ios::trunc);
    file << text;
}
void WriteBytes(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!bytes.empty()) {
        file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
}
std::string Legacy() {
    static constexpr char kPort[] = {'t', 'r', 'i', 'a', 'e', 'v', 'u', 'm'};
    return std::string(kPort, sizeof(kPort)) + "_game_language_v1";
}
const std::vector<GameLanguage> kLanguages{{"en", "English", 1U}, {"fr", "French", 2U}};
// Constructs the settings and reports any exception as a failure.
bool Construct(const std::filesystem::path& path, GameLanguageSettings** out) {
    try {
        *out = new GameLanguageSettings(path, kLanguages);
        return true;
    } catch (...) {
        return false;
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

void PutLe32(std::vector<uint8_t>& out, size_t at, uint32_t value) {
    out[at] = static_cast<uint8_t>(value & 0xFFU);
    out[at + 1U] = static_cast<uint8_t>((value >> 8U) & 0xFFU);
    out[at + 2U] = static_cast<uint8_t>((value >> 16U) & 0xFFU);
    out[at + 3U] = static_cast<uint8_t>((value >> 24U) & 0xFFU);
}

void PushUtf16NamePadded(std::vector<uint8_t>& out, std::string_view name) {
    for (const char c : name) {
        PushLe16(out, static_cast<uint8_t>(c));
    }
    while ((out.size() & 3U) != 0U) {
        out.push_back(0U);
    }
}

// Builds spec-compliant synthetic 3DS RomFS Level-3 images (bare or IVFC-wrapped).
class SyntheticRomFsBuilder {
public:
    SyntheticRomFsBuilder() { mDirs.push_back(DirNode{}); }

    void AddFile(std::string_view path, size_t payloadSize) {
        size_t dirIndex = 0U;
        std::string_view rest = path;
        while (true) {
            const size_t slash = rest.find('/');
            if (slash == std::string_view::npos) {
                mDirs[dirIndex].Files.push_back(FileSpec{std::string(rest), payloadSize});
                return;
            }
            const std::string_view segment = rest.substr(0U, slash);
            dirIndex = EnsureChildDir(dirIndex, segment);
            rest = rest.substr(slash + 1U);
        }
    }

    std::vector<uint8_t> Build(bool wrapIvfc = true, uint32_t masterHashSize = 0x20U,
                               uint32_t blockBits = 12U, size_t leadingPadding = 0U) const {
        constexpr uint32_t kInvalid = 0xFFFFFFFFU;
        std::vector<uint32_t> dirOffsets(mDirs.size(), 0U);
        uint32_t nextDirOffset = 0U;
        for (size_t i = 0; i < mDirs.size(); ++i) {
            dirOffsets[i] = nextDirOffset;
            const uint32_t nameBytes = static_cast<uint32_t>(mDirs[i].Name.size() * 2U);
            nextDirOffset += (24U + nameBytes + 3U) & ~3U;
        }

        std::vector<uint8_t> fileTable;
        std::vector<uint8_t> fileData;
        std::vector<uint32_t> firstFileOffsets(mDirs.size(), kInvalid);
        for (size_t i = 0; i < mDirs.size(); ++i) {
            const auto& files = mDirs[i].Files;
            if (files.empty()) continue;
            std::vector<uint32_t> offsets(files.size(), 0U);
            uint32_t cur = static_cast<uint32_t>(fileTable.size());
            for (size_t f = 0; f < files.size(); ++f) {
                offsets[f] = cur;
                const uint32_t nameBytes = static_cast<uint32_t>(files[f].Name.size() * 2U);
                cur += (32U + nameBytes + 3U) & ~3U;
            }
            firstFileOffsets[i] = offsets.front();
            for (size_t f = 0; f < files.size(); ++f) {
                const uint32_t sibling = (f + 1U < files.size()) ? offsets[f + 1U] : kInvalid;
                const uint64_t dataOffset = fileData.size();
                const uint64_t dataSize = files[f].PayloadSize;
                fileData.insert(fileData.end(), files[f].PayloadSize, uint8_t{0xA5U});
                PushLe32(fileTable, dirOffsets[i]);
                PushLe32(fileTable, sibling);
                PushLe64(fileTable, dataOffset);
                PushLe64(fileTable, dataSize);
                PushLe32(fileTable, kInvalid);
                PushLe32(fileTable, static_cast<uint32_t>(files[f].Name.size() * 2U));
                PushUtf16NamePadded(fileTable, files[f].Name);
            }
        }

        std::vector<uint32_t> siblingOffsets(mDirs.size(), kInvalid);
        std::vector<uint32_t> firstChildOffsets(mDirs.size(), kInvalid);
        for (size_t i = 0; i < mDirs.size(); ++i) {
            const auto& children = mDirs[i].Children;
            if (children.empty()) continue;
            firstChildOffsets[i] = dirOffsets[children.front()];
            for (size_t c = 0; c + 1U < children.size(); ++c) {
                siblingOffsets[children[c]] = dirOffsets[children[c + 1U]];
            }
        }

        std::vector<uint8_t> dirTable;
        for (size_t i = 0; i < mDirs.size(); ++i) {
            PushLe32(dirTable, dirOffsets[mDirs[i].Parent]);
            PushLe32(dirTable, siblingOffsets[i]);
            PushLe32(dirTable, firstChildOffsets[i]);
            PushLe32(dirTable, firstFileOffsets[i]);
            PushLe32(dirTable, kInvalid);
            PushLe32(dirTable, static_cast<uint32_t>(mDirs[i].Name.size() * 2U));
            PushUtf16NamePadded(dirTable, mDirs[i].Name);
        }

        std::vector<uint8_t> level3;
        const uint32_t dirHashOffset = 40U;
        const uint32_t dirHashLength = 4U;
        const uint32_t dirTableOffset = dirHashOffset + dirHashLength;
        const uint32_t dirTableLength = static_cast<uint32_t>(dirTable.size());
        const uint32_t fileHashOffset = dirTableOffset + dirTableLength;
        const uint32_t fileHashLength = 4U;
        const uint32_t fileTableOffset = fileHashOffset + fileHashLength;
        const uint32_t fileTableLength = static_cast<uint32_t>(fileTable.size());
        const uint32_t fileDataOffset = (fileTableOffset + fileTableLength + 15U) & ~15U;

        PushLe32(level3, 40U);
        PushLe32(level3, dirHashOffset);
        PushLe32(level3, dirHashLength);
        PushLe32(level3, dirTableOffset);
        PushLe32(level3, dirTableLength);
        PushLe32(level3, fileHashOffset);
        PushLe32(level3, fileHashLength);
        PushLe32(level3, fileTableOffset);
        PushLe32(level3, fileTableLength);
        PushLe32(level3, fileDataOffset);
        PushLe32(level3, kInvalid);
        level3.insert(level3.end(), dirTable.begin(), dirTable.end());
        PushLe32(level3, kInvalid);
        level3.insert(level3.end(), fileTable.begin(), fileTable.end());
        level3.resize(fileDataOffset, 0U);
        level3.insert(level3.end(), fileData.begin(), fileData.end());

        std::vector<uint8_t> image(leadingPadding, uint8_t{0x5AU});
        if (wrapIvfc) {
            const uint64_t block = uint64_t{1} << blockBits;
            const uint64_t level3Offset =
                (0x60ULL + uint64_t{masterHashSize} + block - 1ULL) & ~(block - 1ULL);
            std::vector<uint8_t> ivfc(static_cast<size_t>(level3Offset), 0U);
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
        std::string Name;
        size_t PayloadSize = 0;
    };
    struct DirNode {
        std::string Name;
        size_t Parent = 0;
        std::vector<size_t> Children;
        std::vector<FileSpec> Files;
    };

    size_t EnsureChildDir(size_t parentIndex, std::string_view name) {
        for (const size_t child : mDirs[parentIndex].Children) {
            if (mDirs[child].Name == name) return child;
        }
        const size_t index = mDirs.size();
        mDirs.push_back(DirNode{std::string(name), parentIndex, {}, {}});
        mDirs[parentIndex].Children.push_back(index);
        return index;
    }

    std::vector<DirNode> mDirs;
};

bool MatchesExpectedLanguages(const std::vector<GameLanguage>& actual,
                              const std::vector<GameLanguage>& expected) {
    if (actual.size() != expected.size()) return false;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i].Code != expected[i].Code || actual[i].Label != expected[i].Label ||
            actual[i].SystemId != expected[i].SystemId) {
            return false;
        }
    }
    return true;
}

void TestRomFsDetection(const std::filesystem::path& root) {
    {  // EU layout: 8 languages in scrambled order + LocalizedData/Common ignored + empty dir ignored.
        SyntheticRomFsBuilder rom;
        rom.AddFile("LocalizedData/Common/LayoutData/Common.szs", 64U);
        rom.AddFile("LocalizedData/Common/MessageData/CommonMessage.szs", 64U);
        rom.AddFile("LocalizedData/JpJapanese/LayoutData/Font.szs", 0U);
        rom.AddFile("LocalizedData/EuRussian/MessageData/SystemMessage.szs", 32U);
        rom.AddFile("LocalizedData/EuPortuguese/LayoutData/Font.szs", 32U);
        rom.AddFile("LocalizedData/EuDutch/MessageData/StageMessage.szs", 16U);
        rom.AddFile("LocalizedData/EuSpanish/LayoutData/Font.szs", 32U);
        rom.AddFile("LocalizedData/EuItalian/MessageData/SystemMessage.szs", 32U);
        rom.AddFile("LocalizedData/EuGerman/LayoutData/Font.szs", 32U);
        rom.AddFile("LocalizedData/EuFrench/MessageData/SystemMessage.szs", 32U);
        rom.AddFile("LocalizedData/EuEnglish/LayoutData/Font.szs", 32U);
        const auto euPath = root / "eu_romfs.bin";
        WriteBytes(euPath, rom.Build(/*wrapIvfc=*/true));

        std::string error = "stale";
        const auto detected = TryDetectGameLanguages(euPath, 0U, 0U, &error);
        const std::vector<GameLanguage> expected{
            {"en", "English", 1U}, {"fr", "French", 2U},     {"de", "German", 3U},
            {"it", "Italian", 4U}, {"es", "Spanish", 5U},    {"nl", "Dutch", 8U},
            {"pt", "Portuguese", 9U}, {"ru", "Russian", 10U},
        };
        Require(error.empty(), "EU RomFS: unexpected error");
        Require(MatchesExpectedLanguages(detected, expected), "EU RomFS: 8 languages order/labels/ids mismatch");

        bool wrapperThrew = false;
        std::vector<GameLanguage> wrapped;
        try {
            wrapped = DetectGameLanguages(euPath);
        } catch (...) {
            wrapperThrew = true;
        }
        Require(!wrapperThrew && MatchesExpectedLanguages(wrapped, expected),
                "EU RomFS: DetectGameLanguages wrapper mismatch");
    }

    {  // NA layout: 3 languages (UsEnglish, UsFrench, UsSpanish) + Common ignored.
        SyntheticRomFsBuilder rom;
        rom.AddFile("LocalizedData/Common/LayoutData/Common.szs", 16U);
        rom.AddFile("LocalizedData/UsSpanish/MessageData/SystemMessage.szs", 16U);
        rom.AddFile("LocalizedData/UsFrench/LayoutData/Font.szs", 16U);
        rom.AddFile("LocalizedData/UsEnglish/LayoutData/Font.szs", 16U);
        const auto naPath = root / "na_romfs.bin";
        WriteBytes(naPath, rom.Build(/*wrapIvfc=*/true));

        std::string error;
        const auto detected = TryDetectGameLanguages(naPath, 0U, 0U, &error);
        const std::vector<GameLanguage> expected{
            {"en", "English", 1U},
            {"fr", "French", 2U},
            {"es", "Spanish", 5U},
        };
        Require(error.empty(), "NA RomFS: unexpected error");
        Require(MatchesExpectedLanguages(detected, expected), "NA RomFS: 3 languages mismatch");
    }

    {  // JP layout: 1 language in bare Level-3 RomFS (no IVFC header) + Common ignored.
        SyntheticRomFsBuilder rom;
        rom.AddFile("LocalizedData/Common/MessageData/SystemMessage.szs", 24U);
        rom.AddFile("LocalizedData/JpJapanese/LayoutData/Font.szs", 24U);
        const auto jpPath = root / "jp_level3.bin";
        WriteBytes(jpPath, rom.Build(/*wrapIvfc=*/false));

        std::string error;
        const auto detected = TryDetectGameLanguages(jpPath, 0U, 0U, &error);
        const std::vector<GameLanguage> expected{{"ja", "Japanese", 0U}};
        Require(error.empty(), "JP RomFS: unexpected error");
        Require(MatchesExpectedLanguages(detected, expected), "JP RomFS: single ja language mismatch");
    }

    {  // Deduplication by Code + CN/TW/KR localized directories.
        SyntheticRomFsBuilder rom;
        rom.AddFile("LocalizedData/KrKorean/LayoutData/Font.szs", 16U);
        rom.AddFile("LocalizedData/TwTradChinese/MessageData/SystemMessage.szs", 16U);
        rom.AddFile("LocalizedData/CnSimpChinese/LayoutData/Font.szs", 16U);
        rom.AddFile("LocalizedData/UsEnglish/LayoutData/Font.szs", 16U);
        rom.AddFile("LocalizedData/EuEnglish/LayoutData/Font.szs", 16U);
        const auto asianPath = root / "dedup_asian_romfs.bin";
        WriteBytes(asianPath, rom.Build(/*wrapIvfc=*/true));

        std::string error;
        const auto detected = TryDetectGameLanguages(asianPath, 0U, 0U, &error);
        const std::vector<GameLanguage> expected{
            {"en", "English", 1U},
            {"zh-Hans", "Chinese", 6U},
            {"zh-Hant", "Traditional Chinese", 11U},
            {"ko", "Korean", 7U},
        };
        Require(error.empty(), "CN/TW/KR RomFS: unexpected error");
        Require(MatchesExpectedLanguages(detected, expected), "CN/TW/KR RomFS: dedup/order mismatch");
    }

    {  // Generic <Region>/<Region>_<Language> fallback layout.
        SyntheticRomFsBuilder rom;
        rom.AddFile("EU/EU_Common/shared.bin", 32U);
        rom.AddFile("EU/EU_Italian/empty.bin", 0U);
        rom.AddFile("EU/EU_German/Message/sys.msbt", 32U);
        rom.AddFile("EU/EU_English/text.bin", 32U);
        rom.AddFile("US/US_French/data.bin", 32U);
        rom.AddFile("JP/JP_Japanese/voice.bin", 32U);
        const auto genericPath = root / "generic_romfs.bin";
        WriteBytes(genericPath, rom.Build(/*wrapIvfc=*/true));

        std::string error;
        const auto detected = TryDetectGameLanguages(genericPath, 0U, 0U, &error);
        const std::vector<GameLanguage> expected{
            {"en", "English", 1U},
            {"fr", "French", 2U},
            {"de", "German", 3U},
            {"ja", "Japanese", 0U},
        };
        Require(error.empty(), "Generic RomFS: unexpected error");
        Require(MatchesExpectedLanguages(detected, expected), "Generic RomFS: detected languages mismatch");
    }

    {  // Top-level <Region>_<Language> layout at the RomFS root (e.g. EU_English/, EU_German/).
        SyntheticRomFsBuilder rom;
        rom.AddFile("EU/Manual/manual.bcma", 32U);
        rom.AddFile("EU_Common/shared.bin", 32U);
        rom.AddFile("EU_Dutch/empty.bin", 0U);
        rom.AddFile("EU_English/LanguageBoot.szs", 32U);
        rom.AddFile("EU_French/LanguageBoot.szs", 32U);
        rom.AddFile("EU_German/Layout/Hud.szs", 32U);
        rom.AddFile("EU_Italian/LanguageBoot.szs", 32U);
        rom.AddFile("EU_Spanish/LanguageBoot.szs", 32U);
        const auto rootRegionPath = root / "root_region_romfs.bin";
        WriteBytes(rootRegionPath, rom.Build(/*wrapIvfc=*/true));

        std::string error;
        const auto detected = TryDetectGameLanguages(rootRegionPath, 0U, 0U, &error);
        const std::vector<GameLanguage> expected{
            {"en", "English", 1U},
            {"fr", "French", 2U},
            {"de", "German", 3U},
            {"it", "Italian", 4U},
            {"es", "Spanish", 5U},
        };
        Require(error.empty(), "Root <Region>_<Language> RomFS: unexpected error");
        Require(MatchesExpectedLanguages(detected, expected),
                "Root <Region>_<Language> RomFS: detected languages mismatch");
    }

    {  // Non-0x1000 IVFC Level-3 offsets (large masterHashSize, larger blockBits, and non-zero container offset).
        SyntheticRomFsBuilder rom;
        rom.AddFile("LocalizedData/EuGerman/LayoutData/Font.szs", 20U);
        rom.AddFile("LocalizedData/EuEnglish/LayoutData/Font.szs", 20U);
        const std::vector<GameLanguage> expected{{"en", "English", 1U}, {"de", "German", 3U}};

        // masterHashSize = 0x1020, blockBits = 12 -> level3 = 0x2000.
        const auto largeHashPath = root / "ivfc_large_hash.bin";
        WriteBytes(largeHashPath, rom.Build(/*wrapIvfc=*/true, /*masterHashSize=*/0x1020U, /*blockBits=*/12U));
        std::string error;
        Require(MatchesExpectedLanguages(TryDetectGameLanguages(largeHashPath, 0U, 0U, &error), expected) &&
                    error.empty(),
                "IVFC large masterHashSize: failed to locate level3 at 0x2000");

        // masterHashSize = 0x20, blockBits = 13 -> level3 = 0x2000, embedded at file offset 0x200.
        const auto largeBlockPath = root / "ivfc_large_block_embedded.bin";
        const auto embeddedBytes = rom.Build(/*wrapIvfc=*/true, /*masterHashSize=*/0x20U, /*blockBits=*/13U,
                                             /*leadingPadding=*/0x200U);
        WriteBytes(largeBlockPath, embeddedBytes);
        const uint64_t embeddedSize = embeddedBytes.size() - 0x200U;
        Require(MatchesExpectedLanguages(TryDetectGameLanguages(largeBlockPath, 0x200U, embeddedSize, &error),
                                         expected) &&
                    error.empty(),
                "IVFC blockBits=13 + container offset: failed to detect languages");
    }

    {  // Corrupt, missing, truncated, out-of-bounds, and cyclic RomFS files must never throw.
        std::string error;
        Require(TryDetectGameLanguages(root / "does_not_exist.bin", 0U, 0U, &error).empty() && !error.empty(),
                "missing file: expected empty result with error");

        Require(TryDetectGameLanguages(root, 0U, 0U, &error).empty() && !error.empty(),
                "directory path: expected empty result with error");

        const auto emptyPath = root / "empty.bin";
        WriteBytes(emptyPath, {});
        Require(TryDetectGameLanguages(emptyPath, 0U, 0U, &error).empty() && !error.empty(),
                "empty file: expected empty result with error");

        const auto truncIvfcPath = root / "trunc_ivfc.bin";
        WriteBytes(truncIvfcPath, {'I', 'V', 'F', 'C', 0, 0, 1, 0});
        Require(TryDetectGameLanguages(truncIvfcPath, 0U, 0U, &error).empty() && !error.empty(),
                "truncated IVFC: expected empty result with error");

        const auto badBlockBitsPath = root / "bad_ivfc_bits.bin";
        std::vector<uint8_t> badIvfc(0x80U, 0U);
        badIvfc[0] = 'I';
        badIvfc[1] = 'V';
        badIvfc[2] = 'F';
        badIvfc[3] = 'C';
        PutLe32(badIvfc, 0x08U, 0x20U);
        PutLe32(badIvfc, 0x4CU, 31U);
        WriteBytes(badBlockBitsPath, badIvfc);
        Require(TryDetectGameLanguages(badBlockBitsPath, 0U, 0U, &error).empty() && !error.empty(),
                "bad IVFC blockBits: expected empty result with error");

        const auto garbagePath = root / "garbage.bin";
        WriteBytes(garbagePath, std::vector<uint8_t>(256U, 0xEEU));
        Require(TryDetectGameLanguages(garbagePath, 0U, 0U, &error).empty() && !error.empty(),
                "garbage file: expected empty result with error");
        Require(TryDetectGameLanguages(garbagePath, 512U, 0U, &error).empty() && !error.empty(),
                "offset outside file: expected empty result with error");
        Require(TryDetectGameLanguages(garbagePath, 100U, 300U, &error).empty() && !error.empty(),
                "size outside file: expected empty result with error");

        // Cyclic directory sibling pointers and huge name length in bare Level-3 image.
        std::vector<uint8_t> cyclic;
        PushLe32(cyclic, 40U);   // header length
        PushLe32(cyclic, 40U);   // dir hash offset
        PushLe32(cyclic, 4U);    // dir hash length
        PushLe32(cyclic, 44U);   // dir table offset
        PushLe32(cyclic, 72U);   // dir table length (root + 2 cyclic nodes)
        PushLe32(cyclic, 116U);  // file hash offset
        PushLe32(cyclic, 4U);    // file hash length
        PushLe32(cyclic, 120U);  // file table offset
        PushLe32(cyclic, 0U);    // file table length
        PushLe32(cyclic, 120U);  // file data offset
        PushLe32(cyclic, 0xFFFFFFFFU);
        // Root dir at 0 -> firstChild = 24
        PushLe32(cyclic, 0U);
        PushLe32(cyclic, 0xFFFFFFFFU);
        PushLe32(cyclic, 24U);
        PushLe32(cyclic, 0xFFFFFFFFU);
        PushLe32(cyclic, 0xFFFFFFFFU);
        PushLe32(cyclic, 0U);
        // Child A at 24 -> sibling = 48, firstChild = 24 (cycle!), huge nameBytes
        PushLe32(cyclic, 0U);
        PushLe32(cyclic, 48U);
        PushLe32(cyclic, 24U);
        PushLe32(cyclic, 0xFFFFFFFFU);
        PushLe32(cyclic, 0xFFFFFFFFU);
        PushLe32(cyclic, 0x7FFFFFFEU);
        // Child B at 48 -> sibling = 24 (cycle!)
        PushLe32(cyclic, 0U);
        PushLe32(cyclic, 24U);
        PushLe32(cyclic, 0xFFFFFFFFU);
        PushLe32(cyclic, 0xFFFFFFFFU);
        PushLe32(cyclic, 0xFFFFFFFFU);
        PushLe32(cyclic, 0U);
        PushLe32(cyclic, 0xFFFFFFFFU);
        const auto cyclicPath = root / "cyclic_romfs.bin";
        WriteBytes(cyclicPath, cyclic);
        Require(TryDetectGameLanguages(cyclicPath, 0U, 0U, &error).empty() && !error.empty(),
                "cyclic RomFS: expected safe empty result with error");

        // Valid RomFS with no recognized language folders: TryDetect returns empty, Detect throws.
        SyntheticRomFsBuilder noLangRom;
        noLangRom.AddFile("ObjectData/Player.szs", 16U);
        const auto noLangPath = root / "no_lang_romfs.bin";
        WriteBytes(noLangPath, noLangRom.Build(/*wrapIvfc=*/true));
        Require(TryDetectGameLanguages(noLangPath, 0U, 0U, &error).empty() && !error.empty(),
                "no-language RomFS: expected empty result with error");
        bool threwRuntimeError = false;
        try {
            (void)DetectGameLanguages(noLangPath);
        } catch (const std::runtime_error&) {
            threwRuntimeError = true;
        }
        Require(threwRuntimeError, "no-language RomFS: DetectGameLanguages should throw std::runtime_error");
    }
}

void TestSwitchLanguageMapping() {
    struct MappingCase {
        int32_t SwitchSetLanguage;
        uint8_t ExpectedCtrSystemId;
    };
    constexpr std::array<MappingCase, 18> kValidCases{{
        {0, 0U},   // JA -> JP
        {1, 1U},   // ENUS -> EN
        {2, 2U},   // FR -> FR
        {3, 3U},   // DE -> DE
        {4, 4U},   // IT -> IT
        {5, 5U},   // ES -> ES
        {6, 6U},   // ZHCN -> ZH
        {7, 7U},   // KO -> KO
        {8, 8U},   // NL -> NL
        {9, 9U},   // PT -> PT
        {10, 10U}, // RU -> RU
        {11, 11U}, // ZHTW -> TW
        {12, 1U},  // ENGB -> EN
        {13, 2U},  // FRCA -> FR
        {14, 5U},  // ES419 -> ES
        {15, 6U},  // ZHHANS -> ZH
        {16, 11U}, // ZHHANT -> TW
        {17, 9U},  // PTBR -> PT
    }};
    for (const auto& entry : kValidCases) {
        const auto mapped = MapSwitchSetLanguageToCtrSystemId(entry.SwitchSetLanguage);
        Require(mapped.has_value() && *mapped == entry.ExpectedCtrSystemId,
                "MapSwitchSetLanguageToCtrSystemId: valid SetLanguage value mismatch");
    }
    for (const int32_t invalid :
         {std::numeric_limits<int32_t>::min(), -100, -1, 18, 19, 255, std::numeric_limits<int32_t>::max()}) {
        Require(!MapSwitchSetLanguageToCtrSystemId(invalid).has_value(),
                "MapSwitchSetLanguageToCtrSystemId: out-of-range value should return nullopt");
    }
#if !defined(__SWITCH__)
    Require(!QuerySwitchSystemLanguageId().has_value(),
            "QuerySwitchSystemLanguageId: non-Switch build should return nullopt");
#endif
}

void TestResolveGameLanguage() {
    const std::vector<GameLanguage> euLanguages{
        {"en", "English", 1U}, {"fr", "French", 2U}, {"de", "German", 3U}, {"es", "Spanish", 5U},
    };
    const std::vector<GameLanguage> jpOnly{{"ja", "Japanese", 0U}};

    // Auto matches system language (empty, "auto", mixed-case with whitespace/CRLF).
    for (const std::string_view autoConfig : {"", "auto", "AUTO", "  Auto \r\n"}) {
        const auto resolved = ResolveGameLanguage(euLanguages, autoConfig, uint8_t{3U});
        Require(resolved.Code == "de" && resolved.SystemId == 3U, "ResolveGameLanguage: auto match failed");
    }

    // Auto with unsupported system language falls back to English.
    {
        const auto resolved = ResolveGameLanguage(euLanguages, "auto", uint8_t{0U});
        Require(resolved.Code == "en" && resolved.SystemId == 1U,
                "ResolveGameLanguage: auto unsupported should fall back to English");
    }

    // Auto with nullopt system language falls back to English even when English is not first.
    {
        const std::vector<GameLanguage> frThenEn{{"fr", "French", 2U}, {"en", "English", 1U}};
        const auto resolved = ResolveGameLanguage(frThenEn, "auto", std::nullopt);
        Require(resolved.Code == "en" && resolved.SystemId == 1U,
                "ResolveGameLanguage: auto nullopt should prefer English");
    }

    // Auto on single-language JP ROM resolves to ja even when system language is English.
    {
        const auto resolved = ResolveGameLanguage(jpOnly, "auto", uint8_t{1U});
        Require(resolved.Code == "ja" && resolved.SystemId == 0U,
                "ResolveGameLanguage: auto on JP-only ROM should return ja");
    }

    // Explicit override ignores system language and trims whitespace/CRLF.
    {
        const auto resolved = ResolveGameLanguage(euLanguages, "  fr\r\n", uint8_t{3U});
        Require(resolved.Code == "fr" && resolved.SystemId == 2U,
                "ResolveGameLanguage: explicit override should ignore system language");
    }

    // Invalid override falls back to Auto (system language if available, else English).
    {
        const auto matchedSystem = ResolveGameLanguage(euLanguages, "ja", uint8_t{5U});
        Require(matchedSystem.Code == "es" && matchedSystem.SystemId == 5U,
                "ResolveGameLanguage: invalid override should fall back to system language");

        const auto fallbackEnglish = ResolveGameLanguage(euLanguages, "xx", uint8_t{0U});
        Require(fallbackEnglish.Code == "en" && fallbackEnglish.SystemId == 1U,
                "ResolveGameLanguage: invalid override with unsupported system lang should fall back to English");
    }

    // Empty available list falls back to English default.
    {
        const auto fallbackDefault = ResolveGameLanguage({}, "fr", uint8_t{2U});
        Require(fallbackDefault.Code == "en" && fallbackDefault.Label == "English" && fallbackDefault.SystemId == 1U,
                "ResolveGameLanguage: empty available list should return English default");
    }
}

void TestResolveUiLanguage() {
    // Direct 64-bit packed Horizon OS LanguageCode strings (including 4.0.0+/10.1.0+ codes).
    const auto packCode = [](std::string_view s) {
        uint64_t v = 0U;
        for (size_t i = 0U; i < s.size() && i < 8U; ++i) {
            v |= static_cast<uint64_t>(static_cast<unsigned char>(s[i])) << (i * 8U);
        }
        return v;
    };
    Require(MapSwitchLanguageCodeToCtrSystemId(packCode("ja")) == uint8_t{0U}, "code ja -> 0");
    Require(MapSwitchLanguageCodeToCtrSystemId(packCode("en-US")) == uint8_t{1U}, "code en-US -> 1");
    Require(MapSwitchLanguageCodeToCtrSystemId(packCode("en-GB")) == uint8_t{1U}, "code en-GB -> 1");
    Require(MapSwitchLanguageCodeToCtrSystemId(packCode("fr-CA")) == uint8_t{2U}, "code fr-CA -> 2");
    Require(MapSwitchLanguageCodeToCtrSystemId(packCode("es-419")) == uint8_t{5U}, "code es-419 -> 5");
    Require(MapSwitchLanguageCodeToCtrSystemId(packCode("zh-CN")) == uint8_t{6U}, "code zh-CN -> 6");
    Require(MapSwitchLanguageCodeToCtrSystemId(packCode("zh-Hans")) == uint8_t{6U}, "code zh-Hans -> 6");
    Require(MapSwitchLanguageCodeToCtrSystemId(packCode("ko")) == uint8_t{7U}, "code ko -> 7");
    Require(MapSwitchLanguageCodeToCtrSystemId(packCode("pt-BR")) == uint8_t{9U}, "code pt-BR -> 9");
    Require(MapSwitchLanguageCodeToCtrSystemId(packCode("ru")) == uint8_t{10U}, "code ru -> 10");
    Require(MapSwitchLanguageCodeToCtrSystemId(packCode("zh-TW")) == uint8_t{11U}, "code zh-TW -> 11");
    Require(MapSwitchLanguageCodeToCtrSystemId(packCode("zh-Hant")) == uint8_t{11U}, "code zh-Hant -> 11");
    Require(!MapSwitchLanguageCodeToCtrSystemId(0U).has_value(), "code 0 -> nullopt");
    Require(!MapSwitchLanguageCodeToCtrSystemId(packCode("xx-YY")).has_value(), "code unknown -> nullopt");

    // Every 3DS CFG system ID (0..11) maps to its canonical BCP-47 code.
    Require(CtrLanguageCodeFromSystemId(0U) == "ja", "system id 0 -> ja");
    Require(CtrLanguageCodeFromSystemId(1U) == "en", "system id 1 -> en");
    Require(CtrLanguageCodeFromSystemId(6U) == "zh-Hans", "system id 6 -> zh-Hans");
    Require(CtrLanguageCodeFromSystemId(7U) == "ko", "system id 7 -> ko");
    Require(CtrLanguageCodeFromSystemId(10U) == "ru", "system id 10 -> ru");
    Require(CtrLanguageCodeFromSystemId(11U) == "zh-Hant", "system id 11 -> zh-Hant");
    Require(CtrLanguageCodeFromSystemId(12U).empty(), "out-of-range system id -> empty");

    // Case-insensitive whitespace-trimmed normalization.
    Require(NormalizeSupportedLanguageCode("  ZH-HANT\r\n") == "zh-Hant", "normalize zh-Hant");
    Require(NormalizeSupportedLanguageCode("zh-hans") == "zh-Hans", "normalize zh-Hans");
    Require(NormalizeSupportedLanguageCode("KO") == "ko", "normalize ko");
    Require(NormalizeSupportedLanguageCode("xx").empty(), "unknown code -> empty");

    // EU ROM falling back to English for the game still follows Switch CJK/RU UI language.
    const GameLanguage euFallbackEn{"en", "English", 1U};
    Require(ResolveUiLanguageCode(euFallbackEn, "", uint8_t{11U}) == "zh-Hant",
            "auto UI follows zh-Hant console on EU ROM");
    Require(ResolveUiLanguageCode(euFallbackEn, "auto", uint8_t{7U}) == "ko",
            "auto UI follows Korean console on EU ROM");
    Require(ResolveUiLanguageCode(euFallbackEn, "AUTO", uint8_t{6U}) == "zh-Hans",
            "auto UI follows zh-Hans console on EU ROM");
    Require(ResolveUiLanguageCode(euFallbackEn, "", uint8_t{10U}) == "ru",
            "auto UI follows Russian console on EU ROM");

    // Explicit config override wins over console language (even if ROM fell back to English).
    Require(ResolveUiLanguageCode(euFallbackEn, "  ko\n", uint8_t{1U}) == "ko",
            "explicit config UI override wins over console language");
    Require(ResolveUiLanguageCode(euFallbackEn, "fr", uint8_t{11U}) == "fr",
            "explicit fr UI override wins over zh-Hant console");

    // Without system language (e.g. desktop / deterministic run), falls back to active game language.
    const GameLanguage jpGame{"ja", "Japanese", 0U};
    Require(ResolveUiLanguageCode(jpGame, "auto", std::nullopt) == "ja",
            "nullopt system language falls back to active game language");
    Require(ResolveUiLanguageCode(euFallbackEn, "invalid", uint8_t{7U}) == "ko",
            "invalid override falls back to system language");
}

}  // namespace

int main() {
    const auto root = std::filesystem::temp_directory_path() /
                      ("sm3dl_game_language_tests_" + std::to_string(std::rand()));
    std::filesystem::create_directories(root);
    const auto path = root / "game_language.json";

    {  // No file: the first language, and the file is written in the current format.
        GameLanguageSettings* settings = nullptr;
        Require(Construct(path, &settings), "no file: threw");
        if (settings != nullptr) {
            Require(settings->Selected() == "en" && settings->Error().empty(), "no file: not en without error");
            Require(ReadAll(path).find("\"sm3dl_game_language_v1\"") != std::string::npos, "no file: not written");
            delete settings;
        }
    }
    {  // The format of the builds before the rename: accepted and rewritten.
        WriteAll(path, "{\"format\": \"" + Legacy() + "\", \"selected\": \"fr\"}");
        GameLanguageSettings* settings = nullptr;
        Require(Construct(path, &settings), "legacy format: threw");
        if (settings != nullptr) {
            Require(settings->Selected() == "fr" && settings->BootLanguage() == "fr", "legacy format: fr not kept");
            Require(settings->Error().empty(), "legacy format: error reported");
            Require(settings->SystemId() == 2U, "legacy format: system id");
            const auto text = ReadAll(path);
            Require(text.find("\"sm3dl_game_language_v1\"") != std::string::npos && text.find(Legacy()) == std::string::npos,
                    "legacy format: not rewritten in the current format");
            delete settings;
        }
    }
    {  // The current format.
        WriteAll(path, "{\"format\": \"sm3dl_game_language_v1\", \"selected\": \"fr\"}");
        GameLanguageSettings* settings = nullptr;
        Require(Construct(path, &settings), "current format: threw");
        if (settings != nullptr) {
            Require(settings->Selected() == "fr" && settings->Error().empty(), "current format: fr not kept");
            delete settings;
        }
    }
    {  // An unknown format: first language, error, the file left as it is.
        const std::string text = "{\"format\": \"unknown_v1\", \"selected\": \"fr\"}";
        WriteAll(path, text);
        GameLanguageSettings* settings = nullptr;
        Require(Construct(path, &settings), "unknown format: threw");
        if (settings != nullptr) {
            Require(settings->Selected() == "en" && !settings->Error().empty(), "unknown format: no error or not en");
            Require(ReadAll(path) == text, "unknown format: file changed");
            delete settings;
        }
    }
    {  // Broken JSON: first language, error, the file left as it is.
        const std::string text = "{\"format\": ";
        WriteAll(path, text);
        GameLanguageSettings* settings = nullptr;
        Require(Construct(path, &settings), "broken JSON: threw");
        if (settings != nullptr) {
            Require(settings->Selected() == "en" && !settings->Error().empty(), "broken JSON: no error or not en");
            Require(ReadAll(path) == text, "broken JSON: file changed");
            delete settings;
        }
    }
    {  // No selected language, or one that is not a string.
        for (const std::string& text : {std::string("{\"format\": \"sm3dl_game_language_v1\"}"),
                                        std::string("{\"format\": \"sm3dl_game_language_v1\", \"selected\": 7}"),
                                        std::string("[1, 2, 3]")}) {
            WriteAll(path, text);
            GameLanguageSettings* settings = nullptr;
            Require(Construct(path, &settings), "bad selected: threw");
            if (settings != nullptr) {
                Require(settings->Selected() == "en" && !settings->Error().empty(), "bad selected: no error or not en");
                delete settings;
            }
        }
    }
    const auto earlier = root / "game_language_earlier.json";
    {  // The earlier build's file beside a missing new one: read, left exactly as it is,
       // and the selection written to the new file in the current format.
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        const std::string text = "{\"format\": \"" + Legacy() + "\", \"selected\": \"fr\"}";
        WriteAll(earlier, text);
        GameLanguageSettings* settings = nullptr;
        try {
            settings = new GameLanguageSettings(path, kLanguages, earlier);
        } catch (...) {
            Require(false, "earlier file: threw");
        }
        if (settings != nullptr) {
            Require(settings->Selected() == "fr" && settings->Error().empty(), "earlier file: fr not taken");
            Require(ReadAll(earlier) == text, "earlier file: changed");
            Require(ReadAll(path).find("\"sm3dl_game_language_v1\"") != std::string::npos &&
                        ReadAll(path).find("\"fr\"") != std::string::npos,
                    "earlier file: new file not written with fr");
            delete settings;
        }
    }
    {  // Both files: the new one wins and the earlier one is left as it is.
        WriteAll(path, "{\"format\": \"sm3dl_game_language_v1\", \"selected\": \"en\"}");
        const std::string text = "{\"format\": \"" + Legacy() + "\", \"selected\": \"fr\"}";
        WriteAll(earlier, text);
        GameLanguageSettings* settings = nullptr;
        try {
            settings = new GameLanguageSettings(path, kLanguages, earlier);
        } catch (...) {
            Require(false, "both files: threw");
        }
        if (settings != nullptr) {
            Require(settings->Selected() == "en", "both files: the earlier file won");
            Require(ReadAll(earlier) == text, "both files: earlier file changed");
            delete settings;
        }
    }
    {  // An earlier file in an unknown format: the first language, the new file written,
       // the earlier file left as it is.
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        const std::string text = "{\"format\": \"unknown_v1\", \"selected\": \"fr\"}";
        WriteAll(earlier, text);
        GameLanguageSettings* settings = nullptr;
        try {
            settings = new GameLanguageSettings(path, kLanguages, earlier);
        } catch (...) {
            Require(false, "earlier unknown: threw");
        }
        if (settings != nullptr) {
            Require(settings->Selected() == "en", "earlier unknown: not en");
            Require(ReadAll(earlier) == text, "earlier unknown: earlier file changed");
            Require(std::filesystem::exists(path), "earlier unknown: new file not written");
            delete settings;
        }
    }
    {  // Optional defaultSystemId: honored when no saved preference exists, overridden by saved file.
        const auto sysPath = root / "game_language_sys.json";
        GameLanguageSettings settings(sysPath, kLanguages, {}, uint8_t{2U});
        Require(settings.Selected() == "fr" && settings.BootLanguage() == "fr" && settings.SystemId() == 2U &&
                    settings.Error().empty(),
                "defaultSystemId: no saved file should pick matching system language");

        WriteAll(sysPath, "{\"format\": \"sm3dl_game_language_v1\", \"selected\": \"en\"}");
        GameLanguageSettings savedWins(sysPath, kLanguages, {}, uint8_t{2U});
        Require(savedWins.Selected() == "en" && savedWins.SystemId() == 1U,
                "defaultSystemId: saved preference should win over defaultSystemId");

        const auto fallbackPath = root / "game_language_sys_fallback.json";
        GameLanguageSettings unsupportedSys(fallbackPath, kLanguages, {}, uint8_t{10U});
        Require(unsupportedSys.Selected() == "en" && unsupportedSys.SystemId() == 1U,
                "defaultSystemId: unsupported system id should fall back to English");

        const auto emptyAvailPath = root / "game_language_empty_avail.json";
        bool emptyThrew = false;
        try {
            GameLanguageSettings emptyAvail(emptyAvailPath, {}, {}, uint8_t{2U});
            Require(emptyAvail.Selected() == "en" && emptyAvail.SystemId() == 1U,
                    "empty available: should safely fall back to English");
        } catch (...) {
            emptyThrew = true;
        }
        Require(!emptyThrew, "empty available: constructor must not throw");
    }

    TestRomFsDetection(root);
    TestSwitchLanguageMapping();
    TestResolveGameLanguage();
    TestResolveUiLanguage();

    std::error_code error;
    std::filesystem::remove_all(root, error);
    if (gFailures == 0) std::printf("sm3dl_game_language_tests: all passed\n");
    return gFailures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
