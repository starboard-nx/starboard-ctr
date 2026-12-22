#pragma once

#include <string>
#include <string_view>

namespace Sm3dlNativeGame {

// Translates a shared Starboard UI string (English key) into the target ISO
// language code ("de", "fr", "es", "it", "nl", "pt", "ru", "ja", "ko",
// "zh-Hans", "zh-Hant"). Checks the active title's optional
// TitleSettingsProvider::TranslateText callback first, then Starboard's shared
// lookup table. Returns nullptr for "en" or unknown keys.
[[nodiscard]] const char* TranslateUiText(std::string_view enText,
                                          std::string_view langCode) noexcept;

// Returns all UTF-8 text from the shared localisation table (plus dynamic
// phrases) for langCode so font atlas builders can include every needed glyph
// compactly without rasterising tens of thousands of unused CJK codepoints.
[[nodiscard]] std::string CollectUiGlyphCorpus(std::string_view langCode);

// Returns the translated null-terminated UTF-8 string when available, else
// returns enText unchanged (never null if enText is non-null).
[[nodiscard]] const char* TranslateUiCStr(const char* enText,
                                          std::string_view langCode) noexcept;

// Returns the translated string_view when available, else enText unchanged.
[[nodiscard]] std::string_view TranslateUiView(std::string_view enText,
                                               std::string_view langCode) noexcept;

// Translates dynamic/composed Settings phrases (e.g. "Follow Switch system
// language (active: ...)", "Hold <combo> for 0.5s to open or close Settings",
// "No pack found in <path>", "Rebinding <action>", "Selected <ver>, press
// Update game to install", "Overwrite <slot>?").
[[nodiscard]] std::string TranslateUiDynamic(std::string_view enText,
                                             std::string_view langCode);

} // namespace Sm3dlNativeGame
