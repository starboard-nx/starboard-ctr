#pragma once

#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Sm3dlNativeGame {
struct GameLanguage {
  std::string Code;
  std::string Label;
  uint8_t SystemId;
};

// Non-throwing RomFS language detector safe to call at boot on Switch.
// Parses IVFC Level-3 (or bare Level-3) RomFS images and returns detected
// languages deduplicated by Code in deterministic order (English first when
// present). Returns an empty vector on failure and populates *error if set.
std::vector<GameLanguage>
TryDetectGameLanguages(const std::filesystem::path &romfs, uint64_t offset = 0,
                       uint64_t size = 0,
                       std::string *error = nullptr) noexcept;

// Throwing wrapper around TryDetectGameLanguages for CLI tools.
std::vector<GameLanguage>
DetectGameLanguages(const std::filesystem::path &romfs, uint64_t offset = 0,
                    uint64_t size = 0);

// Maps a libnx SetLanguage enum value (0..17) to a 3DS CFG language ID (0..11).
std::optional<uint8_t>
MapSwitchSetLanguageToCtrSystemId(int32_t switchSetLanguage) noexcept;

// Maps a raw Horizon OS 64-bit packed ASCII LanguageCode (from
// setGetSystemLanguage, e.g. "zh-Hant", "zh-Hans", "pt-BR", "ko", "en-US")
// directly to a 3DS CFG language ID (0..11), avoiding firmware-table limits in
// setMakeLanguage for 4.0.0+/10.1.0+ language codes.
std::optional<uint8_t>
MapSwitchLanguageCodeToCtrSystemId(uint64_t switchLanguageCode) noexcept;

// Maps a 3DS CFG language ID (0..11) to its canonical BCP-47 code ("en",
// "zh-Hans", "zh-Hant", "ko", etc.), or empty if out of range.
std::string_view CtrLanguageCodeFromSystemId(uint8_t systemId) noexcept;

// Normalizes a trimmed language code to one of the 12 canonical BCP-47 codes
// (case-insensitive), or returns empty if unknown.
std::string_view NormalizeSupportedLanguageCode(std::string_view code) noexcept;

// Queries the Nintendo Switch console system language and maps it to a 3DS CFG
// language ID (0..11). Returns std::nullopt on non-Switch builds or failure.
std::optional<uint8_t> QuerySwitchSystemLanguageId() noexcept;

// Resolves the active language from the detected RomFS language list, an
// optional configured code ("auto" or empty selects automatic resolution), and
// an optional 3DS CFG system language ID.
GameLanguage ResolveGameLanguage(
    const std::vector<GameLanguage> &available, std::string_view configuredCode,
    std::optional<uint8_t> systemLanguageId) noexcept;

// Resolves the active Starboard UI language code. Follows an explicit
// configured language override when valid, otherwise follows the host console's
// system language even when the mounted 3DS ROM lacks that game language, and
// falls back to activeGameLanguage.Code.
std::string ResolveUiLanguageCode(
    const GameLanguage &activeGameLanguage, std::string_view configuredCode,
    std::optional<uint8_t> systemLanguageId) noexcept;

nlohmann::json GameLanguageDocument(const std::vector<GameLanguage> &languages,
                                    const std::string &selected = "en");

class GameLanguageSettings {
public:
  // earlierPath: the file of the builds before the rename. It is read only
  // when path does not exist yet and is never written, so an earlier build
  // started afterwards (the fallback NRO) still finds its own file.
  // defaultSystemId: optional 3DS CFG language ID preferred when no saved
  // preference exists.
  GameLanguageSettings(std::filesystem::path path,
                       std::vector<GameLanguage> available,
                       std::filesystem::path earlierPath = {},
                       std::optional<uint8_t> defaultSystemId = std::nullopt);
  bool Select(const std::string &code);
  uint8_t SystemId() const;
  const std::vector<GameLanguage> &Available() const { return mAvailable; }
  const std::string &Selected() const { return mSelected; }
  const std::string &BootLanguage() const { return mBootLanguage; }
  const std::string &Error() const { return mError; }

private:
  std::filesystem::path mPath;
  std::vector<GameLanguage> mAvailable;
  std::string mSelected, mBootLanguage, mError;
};
} // namespace Sm3dlNativeGame
