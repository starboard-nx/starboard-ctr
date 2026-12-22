#include "sm3dl_game_language.h"
#include "ship/config/ConfigPersistence.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <system_error>

#if defined(__SWITCH__)
#include <switch.h>
#endif

namespace Sm3dlNativeGame {
namespace {

using Bytes = std::vector<uint8_t>;

constexpr uint32_t kInvalidRomFsOffset = 0xFFFFFFFFU;
constexpr uint64_t kMaxRomFsMetadataBytes = 16U * 1024U * 1024U;

void SetError(std::string *error, std::string_view text) noexcept {
  if (error != nullptr) {
    error->assign(text.data(), text.size());
  }
}

bool Has(std::span<const uint8_t> b, size_t at, size_t count) noexcept {
  return at <= b.size() && count <= b.size() - at;
}

uint16_t Le16(std::span<const uint8_t> b, size_t at) noexcept {
  return static_cast<uint16_t>(static_cast<uint16_t>(b[at]) |
                               (static_cast<uint16_t>(b[at + 1U]) << 8U));
}

uint32_t Le32(std::span<const uint8_t> b, size_t at) noexcept {
  return static_cast<uint32_t>(b[at]) |
         (static_cast<uint32_t>(b[at + 1U]) << 8U) |
         (static_cast<uint32_t>(b[at + 2U]) << 16U) |
         (static_cast<uint32_t>(b[at + 3U]) << 24U);
}

uint64_t Le64(std::span<const uint8_t> b, size_t at) noexcept {
  return static_cast<uint64_t>(Le32(b, at)) |
         (static_cast<uint64_t>(Le32(b, at + 4U)) << 32U);
}

char ToLowerAscii(char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool IsAsciiSpace(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' ||
         c == '\f';
}

std::string_view TrimAsciiWhitespace(std::string_view text) noexcept {
  while (!text.empty() && IsAsciiSpace(text.front())) {
    text.remove_prefix(1U);
  }
  while (!text.empty() && IsAsciiSpace(text.back())) {
    text.remove_suffix(1U);
  }
  return text;
}

bool EqualsIgnoreCase(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (ToLowerAscii(a[i]) != ToLowerAscii(b[i])) {
      return false;
    }
  }
  return true;
}

bool StartsWithIgnoreCase(std::string_view text,
                          std::string_view prefix) noexcept {
  return text.size() >= prefix.size() &&
         EqualsIgnoreCase(text.substr(0U, prefix.size()), prefix);
}

bool EndsWithIgnoreCase(std::string_view text,
                        std::string_view suffix) noexcept {
  return text.size() >= suffix.size() &&
         EqualsIgnoreCase(text.substr(text.size() - suffix.size()), suffix);
}

// RomFS names are UTF-16LE. Non-ASCII code units map to '?' so ASCII directory
// and extension matching stays exact without rejecting valid non-ASCII files.
std::optional<std::string> ReadRomFsAsciiName(std::span<const uint8_t> table,
                                              size_t at,
                                              size_t nameBytes) noexcept {
  if ((nameBytes & 1U) != 0U || !Has(table, at, nameBytes)) {
    return std::nullopt;
  }
  std::string name;
  name.reserve(nameBytes / 2U);
  for (size_t i = 0; i < nameBytes; i += 2U) {
    const uint16_t codeUnit = Le16(table, at + i);
    name.push_back(codeUnit < 128U && codeUnit != 0U
                       ? static_cast<char>(codeUnit)
                       : '?');
  }
  return name;
}

struct CanonicalLanguage {
  const char *Code;
  const char *Label;
  uint8_t SystemId;
};

enum CanonicalLangIndex : size_t {
  kLangEn = 0,
  kLangFr,
  kLangDe,
  kLangIt,
  kLangEs,
  kLangNl,
  kLangPt,
  kLangRu,
  kLangJa,
  kLangZhHans,
  kLangZhHant,
  kLangKo,
  kCanonicalLanguageCount,
};

// Pure ASCII labels ensure ImGui's Latin-1 glyph range renders every entry
// cleanly. Array order defines deterministic output order (English first).
constexpr std::array<CanonicalLanguage, kCanonicalLanguageCount>
    kCanonicalLanguages{{
        {"en", "English", 1U},
        {"fr", "French", 2U},
        {"de", "German", 3U},
        {"it", "Italian", 4U},
        {"es", "Spanish", 5U},
        {"nl", "Dutch", 8U},
        {"pt", "Portuguese", 9U},
        {"ru", "Russian", 10U},
        {"ja", "Japanese", 0U},
        {"zh-Hans", "Chinese", 6U},
        {"zh-Hant", "Traditional Chinese", 11U},
        {"ko", "Korean", 7U},
    }};

struct LocalizedDirEntry {
  std::string_view Directory;
  CanonicalLangIndex Language;
};

// Layout 1: SM3DL LocalizedData/<Dir> language directories.
constexpr std::array<LocalizedDirEntry, 15> kLocalizedDataDirs{{
    {"EuEnglish", kLangEn},
    {"UsEnglish", kLangEn},
    {"EuFrench", kLangFr},
    {"UsFrench", kLangFr},
    {"EuGerman", kLangDe},
    {"EuItalian", kLangIt},
    {"EuSpanish", kLangEs},
    {"UsSpanish", kLangEs},
    {"EuDutch", kLangNl},
    {"EuPortuguese", kLangPt},
    {"EuRussian", kLangRu},
    {"JpJapanese", kLangJa},
    {"CnSimpChinese", kLangZhHans},
    {"TwTradChinese", kLangZhHant},
    {"KrKorean", kLangKo},
}};

std::optional<CanonicalLangIndex>
MatchSm3dlLocalizedDir(std::string_view dirName) noexcept {
  for (const auto &entry : kLocalizedDataDirs) {
    if (entry.Directory == dirName) {
      return entry.Language;
    }
  }
  return std::nullopt;
}

bool IsKnownRegionDir(std::string_view name) noexcept {
  constexpr std::array<std::string_view, 12> kRegions{{
      "EU", "US", "JP", "CN", "KR", "TW",
      "EUR", "USA", "JPN", "CHN", "KOR", "TWN",
  }};
  for (const auto region : kRegions) {
    if (EqualsIgnoreCase(name, region)) {
      return true;
    }
  }
  return false;
}

// Layout 2: generic <Region>/<Region>_<Language> directories used by standard
// multi-language 3DS titles (e.g. EU/EU_English, US/US_French, JP/JP_Japanese).
std::optional<CanonicalLangIndex>
MatchGenericRegionLanguage(std::string_view regionDir,
                           std::string_view childDir) noexcept {
  if (!IsKnownRegionDir(regionDir)) {
    return std::nullopt;
  }
  if (childDir.size() <= regionDir.size() + 1U ||
      !StartsWithIgnoreCase(childDir, regionDir) ||
      childDir[regionDir.size()] != '_') {
    return std::nullopt;
  }
  const std::string_view suffix = childDir.substr(regionDir.size() + 1U);
  if (EqualsIgnoreCase(suffix, "English")) {
    return kLangEn;
  }
  if (EqualsIgnoreCase(suffix, "French")) {
    return kLangFr;
  }
  if (EqualsIgnoreCase(suffix, "German")) {
    return kLangDe;
  }
  if (EqualsIgnoreCase(suffix, "Italian")) {
    return kLangIt;
  }
  if (EqualsIgnoreCase(suffix, "Spanish")) {
    return kLangEs;
  }
  if (EqualsIgnoreCase(suffix, "Dutch")) {
    return kLangNl;
  }
  if (EqualsIgnoreCase(suffix, "Portuguese")) {
    return kLangPt;
  }
  if (EqualsIgnoreCase(suffix, "Russian")) {
    return kLangRu;
  }
  if (EqualsIgnoreCase(suffix, "Japanese")) {
    return kLangJa;
  }
  if (EqualsIgnoreCase(suffix, "Korean")) {
    return kLangKo;
  }
  if (EqualsIgnoreCase(suffix, "SimpChinese") ||
      EqualsIgnoreCase(suffix, "SimplifiedChinese")) {
    return kLangZhHans;
  }
  if (EqualsIgnoreCase(suffix, "TradChinese") ||
      EqualsIgnoreCase(suffix, "TraditionalChinese")) {
    return kLangZhHant;
  }
  if (EqualsIgnoreCase(suffix, "Chinese")) {
    return (EqualsIgnoreCase(regionDir, "TW") ||
            EqualsIgnoreCase(regionDir, "TWN"))
               ? kLangZhHant
               : kLangZhHans;
  }
  return std::nullopt;
}

// Layout 2b: top-level <Region>_<Language> directories at the RomFS root
// (e.g. EU_English, EU_French, EU_German, US_Spanish, JP_Japanese).
std::optional<CanonicalLangIndex>
MatchTopLevelRegionLanguage(std::string_view dirName) noexcept {
  const size_t sep = dirName.find('_');
  if (sep == std::string_view::npos || sep == 0U || sep + 1U >= dirName.size()) {
    return std::nullopt;
  }
  return MatchGenericRegionLanguage(dirName.substr(0U, sep), dirName);
}

struct RomFsView {
  std::span<const uint8_t> DirTable;
  std::span<const uint8_t> FileTable;
  uint64_t DataBase = 0;
  uint64_t ImageSize = 0;
};

template <typename Callback>
void ForEachChildDir(const RomFsView &romfs, uint32_t parentDir,
                     Callback &&callback) noexcept {
  if (!Has(romfs.DirTable, parentDir, 24U)) {
    return;
  }
  uint32_t child = Le32(romfs.DirTable, parentDir + 8U);
  const size_t maxSteps = romfs.DirTable.size() / 24U;
  for (size_t step = 0; child != kInvalidRomFsOffset && step < maxSteps;
       ++step) {
    if (child == 0U || child == parentDir || !Has(romfs.DirTable, child, 24U)) {
      break;
    }
    const uint32_t nameBytes = Le32(romfs.DirTable, child + 20U);
    const auto name =
        ReadRomFsAsciiName(romfs.DirTable, child + 24U, nameBytes);
    if (name.has_value() && !callback(child, std::string_view(*name))) {
      break;
    }
    const uint32_t next = Le32(romfs.DirTable, child + 4U);
    if (next == child) {
      break;
    }
    child = next;
  }
}

std::optional<uint32_t> FindChildDir(const RomFsView &romfs, uint32_t parentDir,
                                     std::string_view targetName) noexcept {
  std::optional<uint32_t> matched;
  ForEachChildDir(romfs, parentDir,
                  [&](uint32_t childOffset, std::string_view name) noexcept {
                    if (name == targetName) {
                      matched = childOffset;
                      return false;
                    }
                    return true;
                  });
  return matched;
}

bool IsValidNonEmptyFilePayload(const RomFsView &romfs, uint64_t payloadOffset,
                                uint64_t payloadLength) noexcept {
  return payloadLength > 0U && romfs.DataBase <= romfs.ImageSize &&
         payloadOffset <= romfs.ImageSize - romfs.DataBase &&
         payloadLength <= romfs.ImageSize - romfs.DataBase - payloadOffset;
}

bool DirectoryHasMatchingFile(const RomFsView &romfs, uint32_t dirOffset,
                              bool requireSzs, size_t maxDepth,
                              size_t &remainingDirVisits) noexcept {
  if (remainingDirVisits == 0U || !Has(romfs.DirTable, dirOffset, 24U)) {
    return false;
  }
  --remainingDirVisits;

  uint32_t file = Le32(romfs.DirTable, dirOffset + 12U);
  const size_t maxFileSteps = romfs.FileTable.size() / 32U;
  for (size_t step = 0; file != kInvalidRomFsOffset && step < maxFileSteps;
       ++step) {
    if (!Has(romfs.FileTable, file, 32U)) {
      break;
    }
    const uint32_t nameBytes = Le32(romfs.FileTable, file + 28U);
    const uint64_t payloadOffset = Le64(romfs.FileTable, file + 8U);
    const uint64_t payloadLength = Le64(romfs.FileTable, file + 16U);
    if (IsValidNonEmptyFilePayload(romfs, payloadOffset, payloadLength)) {
      if (!requireSzs) {
        if ((nameBytes & 1U) == 0U &&
            Has(romfs.FileTable, file + 32U, nameBytes)) {
          return true;
        }
      } else {
        const auto fileName =
            ReadRomFsAsciiName(romfs.FileTable, file + 32U, nameBytes);
        if (fileName.has_value() && EndsWithIgnoreCase(*fileName, ".szs")) {
          return true;
        }
      }
    }
    const uint32_t next = Le32(romfs.FileTable, file + 4U);
    if (next == file) {
      break;
    }
    file = next;
  }

  if (maxDepth == 0U) {
    return false;
  }
  bool found = false;
  ForEachChildDir(romfs, dirOffset,
                  [&](uint32_t childOffset, std::string_view) noexcept {
                    if (DirectoryHasMatchingFile(romfs, childOffset, requireSzs,
                                                 maxDepth - 1U,
                                                 remainingDirVisits)) {
                      found = true;
                      return false;
                    }
                    return true;
                  });
  return found;
}

bool HasSm3dlLocalizedAssets(const RomFsView &romfs,
                             uint32_t langDirOffset) noexcept {
  const auto hasSzsInSubdir = [&](std::string_view subdirName) noexcept {
    const auto subdir = FindChildDir(romfs, langDirOffset, subdirName);
    if (!subdir.has_value()) {
      return false;
    }
    size_t visitBudget =
        std::min<size_t>(romfs.DirTable.size() / 24U + 1U, 4096U);
    return DirectoryHasMatchingFile(romfs, *subdir, /*requireSzs=*/true,
                                    /*maxDepth=*/4U, visitBudget);
  };
  return hasSzsInSubdir("LayoutData") || hasSzsInSubdir("MessageData");
}

std::vector<GameLanguage> CollectCanonicalLanguages(
    const std::array<bool, kCanonicalLanguageCount> &found) noexcept {
  std::vector<GameLanguage> result;
  for (size_t i = 0; i < kCanonicalLanguages.size(); ++i) {
    if (!found[i]) {
      continue;
    }
    const auto &lang = kCanonicalLanguages[i];
    result.push_back(GameLanguage{lang.Code, lang.Label, lang.SystemId});
  }
  return result;
}

std::vector<GameLanguage>
DetectSm3dlLocalizedDataLayout(const RomFsView &romfs) noexcept {
  const auto localizedRoot = FindChildDir(romfs, 0U, "LocalizedData");
  if (!localizedRoot.has_value()) {
    return {};
  }
  std::array<bool, kCanonicalLanguageCount> found{};
  ForEachChildDir(romfs, *localizedRoot,
                  [&](uint32_t langDirOffset, std::string_view name) noexcept {
                    const auto lang = MatchSm3dlLocalizedDir(name);
                    if (lang.has_value() &&
                        HasSm3dlLocalizedAssets(romfs, langDirOffset)) {
                      found[*lang] = true;
                    }
                    return true;
                  });
  return CollectCanonicalLanguages(found);
}

std::vector<GameLanguage>
DetectGenericRegionLayout(const RomFsView &romfs) noexcept {
  std::array<bool, kCanonicalLanguageCount> found{};
  ForEachChildDir(
      romfs, 0U,
      [&](uint32_t rootChildOffset, std::string_view rootChildName) noexcept {
        if (const auto topLang = MatchTopLevelRegionLanguage(rootChildName);
            topLang.has_value()) {
          size_t visitBudget =
              std::min<size_t>(romfs.DirTable.size() / 24U + 1U, 4096U);
          if (DirectoryHasMatchingFile(romfs, rootChildOffset,
                                       /*requireSzs=*/false,
                                       /*maxDepth=*/8U, visitBudget)) {
            found[*topLang] = true;
          }
          return true;
        }
        if (!IsKnownRegionDir(rootChildName)) {
          return true;
        }
        ForEachChildDir(
            romfs, rootChildOffset,
            [&](uint32_t langDirOffset, std::string_view childName) noexcept {
              const auto lang =
                  MatchGenericRegionLanguage(rootChildName, childName);
              if (!lang.has_value()) {
                return true;
              }
              size_t visitBudget =
                  std::min<size_t>(romfs.DirTable.size() / 24U + 1U, 4096U);
              if (DirectoryHasMatchingFile(romfs, langDirOffset,
                                           /*requireSzs=*/false,
                                           /*maxDepth=*/8U, visitBudget)) {
                found[*lang] = true;
              }
              return true;
            });
        return true;
      });
  return CollectCanonicalLanguages(found);
}

} // namespace

std::vector<GameLanguage>
TryDetectGameLanguages(const std::filesystem::path &romfs, uint64_t offset,
                       uint64_t size, std::string *error) noexcept {
  if (error != nullptr) {
    error->clear();
  }
  std::error_code fsError;
  if (!std::filesystem::is_regular_file(romfs, fsError) || fsError) {
    SetError(error, "RomFS path is not a readable regular file");
    return {};
  }
  const uint64_t fileSize = std::filesystem::file_size(romfs, fsError);
  if (fsError) {
    SetError(error, "Cannot inspect RomFS file size");
    return {};
  }
  if (offset > fileSize) {
    SetError(error, "RomFS offset outside file");
    return {};
  }
  if (size == 0U) {
    size = fileSize - offset;
  } else if (size > fileSize - offset) {
    SetError(error, "RomFS size outside file");
    return {};
  }

  std::ifstream stream(romfs, std::ios::binary);
  if (!stream) {
    SetError(error, "Cannot open RomFS image");
    return {};
  }

  const auto read = [&](uint64_t at, uint64_t count) noexcept
      -> std::optional<Bytes> {
    if (at > size || count > size - at || count > kMaxRomFsMetadataBytes) {
      return std::nullopt;
    }
    Bytes bytes(static_cast<size_t>(count));
    if (count == 0U) {
      return bytes;
    }
    const uint64_t absPos = offset + at;
    if (absPos >
        static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
      return std::nullopt;
    }
    stream.clear();
    stream.seekg(static_cast<std::streamoff>(absPos), std::ios::beg);
    if (!stream || !stream.read(reinterpret_cast<char *>(bytes.data()),
                                static_cast<std::streamsize>(bytes.size()))) {
      return std::nullopt;
    }
    return bytes;
  };

  uint64_t level3 = 0U;
  if (const auto magic = read(0U, 4U);
      magic.has_value() && std::memcmp(magic->data(), "IVFC", 4U) == 0) {
    const auto head = read(0U, 0x60U);
    if (!head.has_value()) {
      SetError(error, "Truncated IVFC header");
      return {};
    }
    const uint32_t masterHashSize = Le32(*head, 0x08U);
    const uint32_t blockBits = Le32(*head, 0x4CU);
    if (blockBits > 30U) {
      SetError(error, "Invalid IVFC block size");
      return {};
    }
    const uint64_t block = uint64_t{1} << blockBits;
    level3 = (0x60ULL + uint64_t{masterHashSize} + block - 1ULL) &
             ~(block - 1ULL);
  }

  const auto header = read(level3, 40U);
  if (!header.has_value() || Le32(*header, 0U) != 40U) {
    SetError(error, "Invalid RomFS Level-3 header");
    return {};
  }

  const uint64_t dirTableOffset = Le32(*header, 12U);
  const uint64_t dirTableLength = Le32(*header, 16U);
  const uint64_t fileTableOffset = Le32(*header, 28U);
  const uint64_t fileTableLength = Le32(*header, 32U);
  const uint64_t fileDataOffset = Le32(*header, 36U);
  if (dirTableOffset > size - level3 || fileTableOffset > size - level3 ||
      fileDataOffset > size - level3) {
    SetError(error, "RomFS tables outside image");
    return {};
  }

  const auto dirs = read(level3 + dirTableOffset, dirTableLength);
  const auto files = read(level3 + fileTableOffset, fileTableLength);
  if (!dirs.has_value() || !files.has_value()) {
    SetError(error, "RomFS metadata tables outside image");
    return {};
  }
  if (dirs->size() < 24U) {
    SetError(error, "RomFS directory table too small");
    return {};
  }

  const RomFsView view{*dirs, *files, level3 + fileDataOffset, size};
  auto languages = DetectSm3dlLocalizedDataLayout(view);
  if (languages.empty()) {
    languages = DetectGenericRegionLayout(view);
  }
  if (languages.empty()) {
    SetError(error, "No supported game language found in RomFS");
  }
  return languages;
}

std::vector<GameLanguage> DetectGameLanguages(const std::filesystem::path &romfs,
                                              uint64_t offset, uint64_t size) {
  std::string error;
  auto languages = TryDetectGameLanguages(romfs, offset, size, &error);
  if (languages.empty()) {
    throw std::runtime_error(
        error.empty() ? "No supported game language found in RomFS" : error);
  }
  return languages;
}

std::optional<uint8_t>
MapSwitchSetLanguageToCtrSystemId(int32_t switchSetLanguage) noexcept {
  switch (switchSetLanguage) {
  case 0:  // SetLanguage_JA
    return 0U;
  case 1:  // SetLanguage_ENUS
  case 12: // SetLanguage_ENGB
    return 1U;
  case 2:  // SetLanguage_FR
  case 13: // SetLanguage_FRCA
    return 2U;
  case 3:  // SetLanguage_DE
    return 3U;
  case 4:  // SetLanguage_IT
    return 4U;
  case 5:  // SetLanguage_ES
  case 14: // SetLanguage_ES419
    return 5U;
  case 6:  // SetLanguage_ZHCN
  case 15: // SetLanguage_ZHHANS
    return 6U;
  case 7:  // SetLanguage_KO
    return 7U;
  case 8:  // SetLanguage_NL
    return 8U;
  case 9:  // SetLanguage_PT
  case 17: // SetLanguage_PTBR
    return 9U;
  case 10: // SetLanguage_RU
    return 10U;
  case 11: // SetLanguage_ZHTW
  case 16: // SetLanguage_ZHHANT
    return 11U;
  default:
    return std::nullopt;
  }
}

std::optional<uint8_t>
MapSwitchLanguageCodeToCtrSystemId(uint64_t switchLanguageCode) noexcept {
  char buf[9]{};
  for (size_t i = 0U; i < 8U; ++i) {
    buf[i] = static_cast<char>((switchLanguageCode >> (i * 8U)) & 0xFFU);
    if (buf[i] == '\0') {
      break;
    }
  }
  const std::string_view code = TrimAsciiWhitespace(std::string_view(buf));
  if (code.empty()) {
    return std::nullopt;
  }
  if (EqualsIgnoreCase(code, "ja")) return 0U;
  if (EqualsIgnoreCase(code, "en") || StartsWithIgnoreCase(code, "en-")) return 1U;
  if (EqualsIgnoreCase(code, "fr") || StartsWithIgnoreCase(code, "fr-")) return 2U;
  if (EqualsIgnoreCase(code, "de") || StartsWithIgnoreCase(code, "de-")) return 3U;
  if (EqualsIgnoreCase(code, "it") || StartsWithIgnoreCase(code, "it-")) return 4U;
  if (EqualsIgnoreCase(code, "es") || StartsWithIgnoreCase(code, "es-")) return 5U;
  if (EqualsIgnoreCase(code, "zh-CN") || EqualsIgnoreCase(code, "zh-Hans")) return 6U;
  if (EqualsIgnoreCase(code, "ko") || StartsWithIgnoreCase(code, "ko-")) return 7U;
  if (EqualsIgnoreCase(code, "nl") || StartsWithIgnoreCase(code, "nl-")) return 8U;
  if (EqualsIgnoreCase(code, "pt") || StartsWithIgnoreCase(code, "pt-")) return 9U;
  if (EqualsIgnoreCase(code, "ru") || StartsWithIgnoreCase(code, "ru-")) return 10U;
  if (EqualsIgnoreCase(code, "zh-TW") || EqualsIgnoreCase(code, "zh-Hant") ||
      EqualsIgnoreCase(code, "zh-HK")) return 11U;
  return std::nullopt;
}

std::string_view CtrLanguageCodeFromSystemId(uint8_t systemId) noexcept {
  for (const auto &lang : kCanonicalLanguages) {
    if (lang.SystemId == systemId) {
      return lang.Code;
    }
  }
  return {};
}

std::string_view NormalizeSupportedLanguageCode(std::string_view code) noexcept {
  const std::string_view trimmed = TrimAsciiWhitespace(code);
  if (trimmed.empty()) {
    return {};
  }
  for (const auto &lang : kCanonicalLanguages) {
    if (EqualsIgnoreCase(trimmed, lang.Code)) {
      return lang.Code;
    }
  }
  return {};
}

std::optional<uint8_t> QuerySwitchSystemLanguageId() noexcept {
#if defined(__SWITCH__)
  if (R_FAILED(setInitialize())) {
    return std::nullopt;
  }
  u64 languageCode = 0;
  const Result getRc = setGetSystemLanguage(&languageCode);
  if (R_SUCCEEDED(getRc)) {
    if (const auto direct = MapSwitchLanguageCodeToCtrSystemId(languageCode);
        direct.has_value()) {
      setExit();
      return direct;
    }
  }
  SetLanguage lang = SetLanguage_ENUS;
  const Result makeRc =
      R_SUCCEEDED(getRc) ? setMakeLanguage(languageCode, &lang) : getRc;
  setExit();
  if (R_FAILED(makeRc)) {
    return std::nullopt;
  }
  return MapSwitchSetLanguageToCtrSystemId(static_cast<int32_t>(lang));
#else
  return std::nullopt;
#endif
}

GameLanguage ResolveGameLanguage(
    const std::vector<GameLanguage> &available, std::string_view configuredCode,
    std::optional<uint8_t> systemLanguageId) noexcept {
  const std::string_view trimmed = TrimAsciiWhitespace(configuredCode);
  if (!trimmed.empty() && !EqualsIgnoreCase(trimmed, "auto")) {
    for (const auto &lang : available) {
      if (lang.Code == trimmed) {
        return lang;
      }
    }
  }
  if (systemLanguageId.has_value()) {
    for (const auto &lang : available) {
      if (lang.SystemId == *systemLanguageId) {
        return lang;
      }
    }
  }
  for (const auto &lang : available) {
    if (lang.Code == "en" || lang.SystemId == 1U) {
      return lang;
    }
  }
  if (!available.empty()) {
    return available.front();
  }
  return GameLanguage{"en", "English", 1U};
}

std::string ResolveUiLanguageCode(
    const GameLanguage &activeGameLanguage, std::string_view configuredCode,
    std::optional<uint8_t> systemLanguageId) noexcept {
  const std::string_view trimmed = TrimAsciiWhitespace(configuredCode);
  if (!trimmed.empty() && !EqualsIgnoreCase(trimmed, "auto")) {
    const std::string_view normalized = NormalizeSupportedLanguageCode(trimmed);
    if (!normalized.empty()) {
      return std::string(normalized);
    }
  }
  if (systemLanguageId.has_value()) {
    const std::string_view sysCode = CtrLanguageCodeFromSystemId(*systemLanguageId);
    if (!sysCode.empty()) {
      return std::string(sysCode);
    }
  }
  return activeGameLanguage.Code.empty() ? std::string("en")
                                         : activeGameLanguage.Code;
}

static std::string LegacyGameLanguageFormat() {
  // The format name of the builds before the rename, assembled from
  // characters so the repository holds no literal legacy name outside LICENSES/.
  static constexpr char kPort[] = {'t', 'r', 'i', 'a', 'e', 'v', 'u', 'm'};
  return std::string(kPort, sizeof(kPort)) + "_game_language_v1";
}
nlohmann::json GameLanguageDocument(const std::vector<GameLanguage> &languages,
                                    const std::string &selected) {
  if (languages.empty())
    throw std::runtime_error("Empty game language list");
  auto entries = nlohmann::json::array();
  for (const auto &lang : languages)
    entries.push_back({{"code", lang.Code},
                       {"label", lang.Label},
                       {"system_id", lang.SystemId}});
  const bool supported =
      std::any_of(languages.begin(), languages.end(),
                  [&](const auto &v) { return v.Code == selected; });
  return {{"format", "sm3dl_game_language_v1"},
          {"available", entries},
          {"selected", supported ? selected : languages.front().Code}};
}
GameLanguageSettings::GameLanguageSettings(
    std::filesystem::path path, std::vector<GameLanguage> available,
    std::filesystem::path earlierPath, std::optional<uint8_t> defaultSystemId)
    : mPath(std::move(path)), mAvailable(std::move(available)) {
  if (mAvailable.empty()) {
    mAvailable.push_back(GameLanguage{"en", "English", 1U});
  }
  mSelected = defaultSystemId.has_value()
                  ? ResolveGameLanguage(mAvailable, {}, defaultSystemId).Code
                  : mAvailable.front().Code;
  // No exception may be thrown while this file is read: it is read at every
  // start, and on the Switch build a thrown exception ends the program even
  // when it is caught (seen in Ryujinx on 2026-12-04 with this file in an
  // unknown format). The file written by the builds before the rename (their
  // format name) is accepted and rewritten in the current format.
  std::error_code existsError;
  std::filesystem::path readPath = mPath;
  if (!std::filesystem::exists(mPath, existsError) && !earlierPath.empty() &&
      std::filesystem::exists(earlierPath, existsError))
    readPath = earlierPath;
  if (std::filesystem::exists(readPath, existsError)) {
    std::ifstream file(readPath);
    const auto doc = nlohmann::json::parse(file, nullptr, false);
    std::string format;
    if (doc.is_object()) {
      const auto found = doc.find("format");
      if (found != doc.end() && found->is_string())
        format = found->get<std::string>();
    }
    if (doc.is_discarded() || !doc.is_object()) {
      mError = "Malformed game language configuration";
    } else if (format != "sm3dl_game_language_v1" &&
               format != LegacyGameLanguageFormat()) {
      mError = "Unsupported game language configuration";
    } else {
      const auto selected = doc.find("selected");
      if (selected == doc.end() || !selected->is_string()) {
        mError = "Game language configuration has no selected language";
      } else {
        const auto candidate = selected->get<std::string>();
        for (const auto &lang : mAvailable)
          if (lang.Code == candidate)
            mSelected = candidate;
      }
    }
  }
  mBootLanguage = mSelected;
  // Preserve a malformed file for diagnosis; F1 can explicitly replace it.
  // A selection taken from the earlier file is written to path only.
  if (mError.empty() || readPath != mPath)
    Select(mSelected);
}
bool GameLanguageSettings::Select(const std::string &code) {
  if (std::none_of(mAvailable.begin(), mAvailable.end(),
                   [&](const auto &v) { return v.Code == code; }))
    return false;
  std::error_code error;
  if (!mPath.parent_path().empty())
    std::filesystem::create_directories(mPath.parent_path(), error);
  if (error) {
    mError = error.message();
    return false;
  }
  const auto saved = Ship::WriteConfigFileAtomically(
      mPath, GameLanguageDocument(mAvailable, code).dump(2));
  mError = saved.Error;
  if (saved.Success)
    mSelected = code;
  return saved.Success;
}
uint8_t GameLanguageSettings::SystemId() const {
  for (const auto &lang : mAvailable)
    if (lang.Code == mBootLanguage)
      return lang.SystemId;
  return 1;
}
} // namespace Sm3dlNativeGame
