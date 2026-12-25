#pragma once

// Reusable header-only, zero-allocation 11-language title UI string table
// lookup for starboard-ctr titles (pure 7-bit ASCII, C++20, STL-only).
//
// Canonical non-English language codes match starboard_ui_i18n:
//   de, fr, es, it, nl, pt, ru, ja, ko, zh-Hans, zh-Hant.
// English ("en"), empty inputs, unknown codes, and missing keys return
// nullptr from LookupTitleUiText (matching TitleSettingsProvider::TranslateText)
// or fall back to the English source text via LookupTitleUiTextOrEnglish /
// LookupTitleUiCStrOrEnglish.

#include <array>
#include <cstddef>
#include <span>
#include <string_view>

namespace StarboardCtr {

inline constexpr std::array<std::string_view, 11U> kTitleUiCanonicalLanguages{{
    "de",
    "fr",
    "es",
    "it",
    "nl",
    "pt",
    "ru",
    "ja",
    "ko",
    "zh-Hans",
    "zh-Hant",
}};

struct TitleUiTranslationEntry {
    std::string_view Key{};
    const char* Value = nullptr;
};

struct TitleUiLanguageTables {
    std::span<const TitleUiTranslationEntry> De{};
    std::span<const TitleUiTranslationEntry> Fr{};
    std::span<const TitleUiTranslationEntry> Es{};
    std::span<const TitleUiTranslationEntry> It{};
    std::span<const TitleUiTranslationEntry> Nl{};
    std::span<const TitleUiTranslationEntry> Pt{};
    std::span<const TitleUiTranslationEntry> Ru{};
    std::span<const TitleUiTranslationEntry> Ja{};
    std::span<const TitleUiTranslationEntry> Ko{};
    std::span<const TitleUiTranslationEntry> ZhHans{};
    std::span<const TitleUiTranslationEntry> ZhHant{};
};

// Optional per-language static C-string table (for example, per-language extra
// glyph corpora wired to TitleSettingsProvider::ExtraGlyphText).
struct TitleUiLanguageStrings {
    const char* De = nullptr;
    const char* Fr = nullptr;
    const char* Es = nullptr;
    const char* It = nullptr;
    const char* Nl = nullptr;
    const char* Pt = nullptr;
    const char* Ru = nullptr;
    const char* Ja = nullptr;
    const char* Ko = nullptr;
    const char* ZhHans = nullptr;
    const char* ZhHant = nullptr;
};

[[nodiscard]] constexpr bool IsCanonicalTitleUiLanguage(std::string_view lang) noexcept {
    for (const std::string_view code : kTitleUiCanonicalLanguages) {
        if (code == lang) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] constexpr std::span<const TitleUiTranslationEntry> SelectTitleUiLanguageTable(
    std::string_view lang, const TitleUiLanguageTables& tables) noexcept {
    if (lang.empty() || lang == "en") {
        return {};
    }
    if (lang == "de") {
        return tables.De;
    }
    if (lang == "fr") {
        return tables.Fr;
    }
    if (lang == "es") {
        return tables.Es;
    }
    if (lang == "it") {
        return tables.It;
    }
    if (lang == "nl") {
        return tables.Nl;
    }
    if (lang == "pt") {
        return tables.Pt;
    }
    if (lang == "ru") {
        return tables.Ru;
    }
    if (lang == "ja") {
        return tables.Ja;
    }
    if (lang == "ko") {
        return tables.Ko;
    }
    if (lang == "zh-Hans") {
        return tables.ZhHans;
    }
    if (lang == "zh-Hant") {
        return tables.ZhHant;
    }
    return {};
}

[[nodiscard]] constexpr const char* FindTitleUiEntry(
    std::span<const TitleUiTranslationEntry> table, std::string_view en) noexcept {
    if (en.empty()) {
        return nullptr;
    }
    for (const TitleUiTranslationEntry& entry : table) {
        if (entry.Key == en) {
            return (entry.Value != nullptr && entry.Value[0] != '\0') ? entry.Value : nullptr;
        }
    }
    return nullptr;
}

// Looks up a title-specific translation for an English UI string.
// Returns nullptr for English ("en"), empty inputs, unknown language codes,
// empty language spans, or missing keys so callers can chain into shared UI
// tables or English fallbacks cleanly.
[[nodiscard]] constexpr const char* LookupTitleUiText(
    std::string_view en, std::string_view lang,
    const TitleUiLanguageTables& tables) noexcept {
    if (en.empty() || lang.empty() || lang == "en") {
        return nullptr;
    }
    return FindTitleUiEntry(SelectTitleUiLanguageTable(lang, tables), en);
}

// Same lookup as LookupTitleUiText, falling back directly to `en` when no
// translation is available (including when lang is "en" or empty).
[[nodiscard]] constexpr std::string_view LookupTitleUiTextOrEnglish(
    std::string_view en, std::string_view lang,
    const TitleUiLanguageTables& tables) noexcept {
    if (const char* hit = LookupTitleUiText(en, lang, tables); hit != nullptr) {
        return std::string_view(hit);
    }
    return en;
}

// Null-terminated C-string overload with English fallback. Returns `en`
// unchanged when `en` is null/empty or when no translation matches.
[[nodiscard]] constexpr const char* LookupTitleUiCStrOrEnglish(
    const char* en, std::string_view lang,
    const TitleUiLanguageTables& tables) noexcept {
    if (en == nullptr || en[0] == '\0') {
        return en;
    }
    if (const char* hit = LookupTitleUiText(std::string_view(en), lang, tables); hit != nullptr) {
        return hit;
    }
    return en;
}

// Selects a per-language non-empty static C-string (e.g. extra glyph corpus).
// Returns nullptr for "en", unknown languages, or unset/empty entries.
[[nodiscard]] constexpr const char* LookupTitleUiLanguageString(
    std::string_view lang, const TitleUiLanguageStrings& strings) noexcept {
    const char* hit = nullptr;
    if (lang == "de") {
        hit = strings.De;
    } else if (lang == "fr") {
        hit = strings.Fr;
    } else if (lang == "es") {
        hit = strings.Es;
    } else if (lang == "it") {
        hit = strings.It;
    } else if (lang == "nl") {
        hit = strings.Nl;
    } else if (lang == "pt") {
        hit = strings.Pt;
    } else if (lang == "ru") {
        hit = strings.Ru;
    } else if (lang == "ja") {
        hit = strings.Ja;
    } else if (lang == "ko") {
        hit = strings.Ko;
    } else if (lang == "zh-Hans") {
        hit = strings.ZhHans;
    } else if (lang == "zh-Hant") {
        hit = strings.ZhHant;
    }
    return (hit != nullptr && hit[0] != '\0') ? hit : nullptr;
}

// Compile-time validator for a single language table: ensures every entry has
// a non-empty key, a non-null/non-empty value, and no duplicate keys.
[[nodiscard]] constexpr bool ValidateTitleUiTable(
    std::span<const TitleUiTranslationEntry> table) noexcept {
    for (size_t i = 0U; i < table.size(); ++i) {
        if (table[i].Key.empty() || table[i].Value == nullptr || table[i].Value[0] == '\0') {
            return false;
        }
        for (size_t j = 0U; j < i; ++j) {
            if (table[j].Key == table[i].Key) {
                return false;
            }
        }
    }
    return true;
}

// Compile-time validator across all 11 canonical language tables.
[[nodiscard]] constexpr bool ValidateTitleUiLanguageTables(
    const TitleUiLanguageTables& tables, bool requireAllNonEmpty = false) noexcept {
    const std::array<std::span<const TitleUiTranslationEntry>, 11U> all{{
        tables.De,
        tables.Fr,
        tables.Es,
        tables.It,
        tables.Nl,
        tables.Pt,
        tables.Ru,
        tables.Ja,
        tables.Ko,
        tables.ZhHans,
        tables.ZhHant,
    }};
    for (const auto table : all) {
        if (requireAllNonEmpty && table.empty()) {
            return false;
        }
        if (!ValidateTitleUiTable(table)) {
            return false;
        }
    }
    return true;
}

} // namespace StarboardCtr
