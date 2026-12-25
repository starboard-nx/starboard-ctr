#include "starboard_guest_channel.h"
#include "starboard_title_ui_i18n.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <thread>

namespace {

using namespace StarboardCtr;

void Require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "starboard_shared_primitives_tests: FAIL: " << msg << '\n';
        std::exit(1);
    }
}

// ---------------------------------------------------------------------------
// 1. Title UI 11-Language Lookup Tests (starboard_title_ui_i18n.h)
// ---------------------------------------------------------------------------

inline constexpr TitleUiTranslationEntry kDemoUi_de[] = {
    {"Camera distance", "Kameraabstand"},
    {"Two-player mode", "2-Spieler-Modus"},
};
inline constexpr TitleUiTranslationEntry kDemoUi_fr[] = {
    {"Camera distance", "Distance cam\xC3\xA9ra"},
    {"Two-player mode", "Mode 2 joueurs"},
};
inline constexpr TitleUiTranslationEntry kDemoUi_es[] = {
    {"Camera distance", "Distancia de c\xC3\xA1mara"},
    {"Two-player mode", "Modo de 2 jugadores"},
};
inline constexpr TitleUiTranslationEntry kDemoUi_it[] = {
    {"Camera distance", "Distanza telecamera"},
    {"Two-player mode", "Modalit\xC3\xA0 2 giocatori"},
};
inline constexpr TitleUiTranslationEntry kDemoUi_nl[] = {
    {"Camera distance", "Camera-afstand"},
    {"Two-player mode", "2-spelermodus"},
};
inline constexpr TitleUiTranslationEntry kDemoUi_pt[] = {
    {"Camera distance", "Dist\xC3\xA2ncia da c\xC3\xA2mara"},
    {"Two-player mode", "Modo 2 jogadores"},
};
inline constexpr TitleUiTranslationEntry kDemoUi_ru[] = {
    {"Camera distance", "\xD0\x94\xD0\xB8\xD1\x81\xD1\x82\xD0\xB0\xD0\xBD\xD1\x86\xD0\xB8\xD1\x8F"},
    {"Two-player mode", "\xD0\xA0\xD0\xB5\xD0\xB6\xD0\xB8\xD0\xBC 2 \xD0\xB8\xD0\xB3\xD1\x80\xD0\xBE\xD0\xBA\xD0\xBE\xD0\xB2"},
};
inline constexpr TitleUiTranslationEntry kDemoUi_ja[] = {
    {"Camera distance", "\xE3\x82\xAB\xE3\x83\xA1\xE3\x83\xA9\xE8\xB7\x9D\xE9\x9B\xA2"},
    {"Two-player mode", "2\xE4\xBA\xBA\xE3\x83\x97\xE3\x83\xAC\xE3\x82\xA4"},
};
inline constexpr TitleUiTranslationEntry kDemoUi_ko[] = {
    {"Camera distance", "\xEC\xB9\xB4\xEB\xA9\x94\xEB\x9D\xBC \xEA\xB1\xB0\xEB\xA6\xAC"},
    {"Two-player mode", "2\xEC\x9D\xB8 \xED\x94\x8C\xEB\xA0\x88\xEC\x9D\xB4"},
};
inline constexpr TitleUiTranslationEntry kDemoUi_zh_Hans[] = {
    {"Camera distance", "\xE9\x95\x9C\xE5\xA4\xB4\xE8\xB7\x9D\xE7\xA6\xBB"},
    {"Two-player mode", "\xE5\x8F\x8C\xE4\xBA\xBA\xE6\xA8\xA1\xE5\xBC\x8F"},
};
inline constexpr TitleUiTranslationEntry kDemoUi_zh_Hant[] = {
    {"Camera distance", "\xE9\x8F\xA1\xE9\xA0\xAD\xE8\xB7\x9D\xE9\x9B\xA2"},
    {"Two-player mode", "\xE9\x9B\x99\xE4\xBA\xBA\xE6\xA8\xA1\xE5\xBC\x8F"},
};

inline constexpr TitleUiLanguageTables kDemoTables{
    .De = kDemoUi_de,
    .Fr = kDemoUi_fr,
    .Es = kDemoUi_es,
    .It = kDemoUi_it,
    .Nl = kDemoUi_nl,
    .Pt = kDemoUi_pt,
    .Ru = kDemoUi_ru,
    .Ja = kDemoUi_ja,
    .Ko = kDemoUi_ko,
    .ZhHans = kDemoUi_zh_Hans,
    .ZhHant = kDemoUi_zh_Hant,
};

inline constexpr TitleUiLanguageStrings kDemoGlyphs{
    .De = "de_extra",
    .Fr = "fr_extra",
    .Es = "es_extra",
    .It = "it_extra",
    .Nl = "nl_extra",
    .Pt = "pt_extra",
    .Ru = "\xD0\x90\xD0\x91",
    .Ja = "\xE3\x82\xA2\xE3\x82\xA4",
    .Ko = "\xEC\x95\x84\xEC\x9D\xB4",
    .ZhHans = "\xE9\x81\x93\xE5\x85\xB7",
    .ZhHant = "\xE9\x81\x93\xE5\x85\xB7",
};

// Compile-time invariants (constexpr execution proof).
static_assert(ValidateTitleUiLanguageTables(kDemoTables, true),
              "11-language table must validate at compile time");
static_assert(IsCanonicalTitleUiLanguage("de") && IsCanonicalTitleUiLanguage("zh-Hans") &&
                  IsCanonicalTitleUiLanguage("zh-Hant") && !IsCanonicalTitleUiLanguage("en") &&
                  !IsCanonicalTitleUiLanguage("sv") && !IsCanonicalTitleUiLanguage(""),
              "canonical language check");
static_assert(LookupTitleUiText("Camera distance", "en", kDemoTables) == nullptr,
              "English returns nullptr so host keeps English");
static_assert(LookupTitleUiText("Camera distance", "de", kDemoTables) != nullptr,
              "German lookup works in constexpr");
static_assert(LookupTitleUiTextOrEnglish("Camera distance", "en", kDemoTables) ==
                  "Camera distance",
              "English fallback preserves source text");
static_assert(LookupTitleUiTextOrEnglish("Unknown key", "ja", kDemoTables) == "Unknown key",
              "missing key falls back to English");
static_assert(LookupTitleUiTextOrEnglish("Camera distance", "de", kDemoTables) == "Kameraabstand",
              "matched key returns localized view");
static_assert(LookupTitleUiLanguageString("en", kDemoGlyphs) == nullptr,
              "English glyph corpus returns nullptr");
static_assert(LookupTitleUiLanguageString("ja", kDemoGlyphs) != nullptr,
              "Japanese glyph corpus resolves in constexpr");

const char* DemoTranslateCallback(std::string_view en, std::string_view lang) noexcept {
    return LookupTitleUiText(en, lang, kDemoTables);
}

const char* DemoGlyphCallback(std::string_view lang) noexcept {
    return LookupTitleUiLanguageString(lang, kDemoGlyphs);
}

void TestTitleUiI18nLookup() {
    // Provider callback pointer compatibility check.
    using TranslateFn = const char* (*)(std::string_view, std::string_view) noexcept;
    using GlyphFn = const char* (*)(std::string_view) noexcept;
    const TranslateFn translateFn = &DemoTranslateCallback;
    const GlyphFn glyphFn = &DemoGlyphCallback;

    // All 11 canonical languages resolve both keys and glyph strings.
    for (const std::string_view lang : kTitleUiCanonicalLanguages) {
        Require(IsCanonicalTitleUiLanguage(lang), "canonical language recognized");
        Require(!SelectTitleUiLanguageTable(lang, kDemoTables).empty(), "table selected");

        const char* hit1 = translateFn("Camera distance", lang);
        const char* hit2 = translateFn("Two-player mode", lang);
        Require(hit1 != nullptr && hit1[0] != '\0', "key 1 localized in all 11 languages");
        Require(hit2 != nullptr && hit2[0] != '\0', "key 2 localized in all 11 languages");
        Require(std::string_view(hit1) != "Camera distance", "key 1 translated");
        Require(translateFn("Unregistered key", lang) == nullptr, "unknown key returns nullptr");

        const char* glyphs = glyphFn(lang);
        Require(glyphs != nullptr && glyphs[0] != '\0', "glyph string present for all 11 languages");
    }

    // Exact spot-checks across European, Cyrillic, and CJK scripts.
    Require(std::string_view(LookupTitleUiText("Camera distance", "de", kDemoTables)) ==
                "Kameraabstand",
            "de exact match");
    Require(std::string_view(LookupTitleUiText("Two-player mode", "fr", kDemoTables)) ==
                "Mode 2 joueurs",
            "fr exact match");
    Require(std::string_view(LookupTitleUiText("Camera distance", "zh-Hans", kDemoTables)) ==
                "\xE9\x95\x9C\xE5\xA4\xB4\xE8\xB7\x9D\xE7\xA6\xBB",
            "zh-Hans exact match");
    Require(std::string_view(LookupTitleUiText("Camera distance", "zh-Hant", kDemoTables)) ==
                "\xE9\x8F\xA1\xE9\xA0\xAD\xE8\xB7\x9D\xE9\x9B\xA2",
            "zh-Hant exact match");

    // English, empty, and unknown codes fall back cleanly.
    const std::array<std::string_view, 7U> nonMatchingLangs{
        {"en", "", "sv", "DE", "zh", "zh-CN", "en-US"}};
    for (const std::string_view lang : nonMatchingLangs) {
        Require(!IsCanonicalTitleUiLanguage(lang), "non-canonical language rejected");
        Require(SelectTitleUiLanguageTable(lang, kDemoTables).empty(),
                "non-canonical selects empty span");
        Require(LookupTitleUiText("Camera distance", lang, kDemoTables) == nullptr,
                "non-canonical lookup returns nullptr");
        Require(LookupTitleUiTextOrEnglish("Camera distance", lang, kDemoTables) ==
                    "Camera distance",
                "non-canonical view fallback returns English");
        const char* src = "Camera distance";
        Require(LookupTitleUiCStrOrEnglish(src, lang, kDemoTables) == src,
                "non-canonical C-string fallback returns original pointer");
        Require(LookupTitleUiLanguageString(lang, kDemoGlyphs) == nullptr,
                "non-canonical glyph string returns nullptr");
    }

    // Empty/null key edge cases.
    Require(LookupTitleUiText("", "de", kDemoTables) == nullptr, "empty key returns nullptr");
    Require(LookupTitleUiTextOrEnglish("", "de", kDemoTables).empty(), "empty view fallback");
    Require(LookupTitleUiCStrOrEnglish(nullptr, "de", kDemoTables) == nullptr,
            "null C-string returns nullptr");
    const char* emptyCStr = "";
    Require(LookupTitleUiCStrOrEnglish(emptyCStr, "de", kDemoTables) == emptyCStr,
            "empty C-string returns unchanged pointer");
    Require(std::string_view(LookupTitleUiCStrOrEnglish("Camera distance", "de", kDemoTables)) ==
                "Kameraabstand",
            "C-string overload translates hit");

    // Partial language tables work safely without requiring all 11 spans.
    constexpr TitleUiLanguageTables partialTables{
        .De = kDemoUi_de,
        .Ja = kDemoUi_ja,
    };
    Require(ValidateTitleUiLanguageTables(partialTables, false),
            "partial tables valid when requireAllNonEmpty=false");
    Require(!ValidateTitleUiLanguageTables(partialTables, true),
            "partial tables rejected when requireAllNonEmpty=true");
    Require(LookupTitleUiText("Camera distance", "de", partialTables) != nullptr,
            "populated language resolves in partial table");
    Require(LookupTitleUiText("Camera distance", "fr", partialTables) == nullptr,
            "unpopulated language returns nullptr cleanly");

    // Empty/null entry values inside a table are treated as missing & fail validation.
    constexpr TitleUiTranslationEntry badEmptyVal[] = {{"KeyA", ""}};
    constexpr TitleUiTranslationEntry badNullVal[] = {{"KeyA", nullptr}};
    constexpr TitleUiTranslationEntry badEmptyKey[] = {{"", "Val"}};
    constexpr TitleUiTranslationEntry badDupKey[] = {{"KeyA", "Val1"}, {"KeyA", "Val2"}};
    Require(FindTitleUiEntry(badEmptyVal, "KeyA") == nullptr, "empty value ignored");
    Require(FindTitleUiEntry(badNullVal, "KeyA") == nullptr, "null value ignored");
    Require(!ValidateTitleUiTable(badEmptyVal), "empty value fails validation");
    Require(!ValidateTitleUiTable(badNullVal), "null value fails validation");
    Require(!ValidateTitleUiTable(badEmptyKey), "empty key fails validation");
    Require(!ValidateTitleUiTable(badDupKey), "duplicate key fails validation");

    // Empty C-string inside TitleUiLanguageStrings returns nullptr.
    constexpr TitleUiLanguageStrings emptyGlyphEntry{.Ja = "", .Ko = "ok"};
    Require(LookupTitleUiLanguageString("ja", emptyGlyphEntry) == nullptr,
            "empty language string returns nullptr");
    Require(std::string_view(LookupTitleUiLanguageString("ko", emptyGlyphEntry)) == "ok",
            "non-empty language string returned");
}

// ---------------------------------------------------------------------------
// 2. DoubleBufferedSnapshotChannel Tests (starboard_guest_channel.h)
// ---------------------------------------------------------------------------

// Deliberately odd-sized struct with non-zero default member initializers.
struct OddDefaultSnapshot {
    bool Valid = false;
    uint8_t UsableFlags = 0xFFU;
    uint16_t SceneId = 0xBEEFU;
    uint32_t FrameCounter = 42U;
    std::array<uint8_t, 5U> Slots{{0xFFU, 0xFEU, 0xFDU, 0xFCU, 0xFBU}};
    uint8_t TailByte = 0xA5U;
    uint32_t ExtraWord = 0x13572468U;
};
static_assert(sizeof(OddDefaultSnapshot) % sizeof(uint64_t) != 0U,
              "test struct intentionally tests non-8-byte-aligned trailing bytes");

struct TinySnapshot {
    uint8_t Byte = 0x5AU;
};

struct StressSnapshot {
    uint64_t Seq = 0U;
    std::array<uint64_t, 64U> Payload{};
    uint64_t TailCheck = 0U;
};

void TestSnapshotChannelSingleThread() {
    DoubleBufferedSnapshotChannel<OddDefaultSnapshot> channel;
    Require(channel.Generation() == 0U && !channel.HasValue(), "starts unpublished");

    // TryRead / TryLoad before first Publish returns false and leaves `out` untouched.
    OddDefaultSnapshot sentinel{};
    sentinel.Valid = true;
    sentinel.SceneId = 0x1234U;
    sentinel.FrameCounter = 999U;
    uint64_t gen = 777U;
    Require(!channel.TryRead(sentinel, 8U, &gen), "TryRead false before publish");
    Require(!channel.TryLoad(sentinel, 8U, &gen), "TryLoad false before publish");
    Require(sentinel.Valid && sentinel.SceneId == 0x1234U && sentinel.FrameCounter == 999U &&
                gen == 777U,
            "failed TryRead leaves out and outGeneration untouched");

    // Load() before first Publish returns properly default-constructed object
    // (preserving non-zero default initializers!).
    const OddDefaultSnapshot def = channel.Load(&gen);
    Require(gen == 0U && !def.Valid && def.UsableFlags == 0xFFU && def.SceneId == 0xBEEFU &&
                def.FrameCounter == 42U && def.Slots[0] == 0xFFU && def.Slots[4] == 0xFBU &&
                def.TailByte == 0xA5U,
            "Load before publish preserves non-zero default member initializers");

    // Sequential publishes flip between slots and bump generation monotonically.
    for (uint32_t i = 1U; i <= 10U; ++i) {
        OddDefaultSnapshot pub{};
        pub.Valid = true;
        pub.UsableFlags = static_cast<uint8_t>(i);
        pub.SceneId = static_cast<uint16_t>(0x100U + i);
        pub.FrameCounter = i * 100U;
        pub.Slots = {{static_cast<uint8_t>(i), static_cast<uint8_t>(i + 1U),
                      static_cast<uint8_t>(i + 2U), static_cast<uint8_t>(i + 3U),
                      static_cast<uint8_t>(i + 4U)}};
        pub.TailByte = static_cast<uint8_t>(0x80U + i);

        const uint64_t returnedGen = channel.Publish(pub);
        Require(returnedGen == i && channel.Generation() == i && channel.HasValue(),
                "Publish bumps generation monotonically");

        OddDefaultSnapshot readOut{};
        uint64_t readGen = 0U;
        Require(channel.TryRead(readOut, 8U, &readGen) && readGen == i, "TryRead succeeds");
        Require(readOut.Valid && readOut.UsableFlags == pub.UsableFlags &&
                    readOut.SceneId == pub.SceneId && readOut.FrameCounter == pub.FrameCounter &&
                    readOut.Slots == pub.Slots && readOut.TailByte == pub.TailByte,
                "TryRead matches published payload exactly");

        uint64_t loadGen = 0U;
        const OddDefaultSnapshot loaded = channel.Load(&loadGen);
        Require(loadGen == i && loaded.SceneId == pub.SceneId && loaded.TailByte == pub.TailByte,
                "Load matches published payload exactly");
    }

    // TryRead with 0 maxAttempts cleanly returns false.
    OddDefaultSnapshot untouched{};
    untouched.SceneId = 0x7777U;
    Require(!channel.TryRead(untouched, 0U) && untouched.SceneId == 0x7777U,
            "maxAttempts == 0 returns false without modifying out");

    // Reset publishes default-constructed state and increments generation.
    const uint64_t preResetGen = channel.Generation();
    channel.Reset();
    Require(channel.Generation() == preResetGen + 1U, "Reset increments generation");
    OddDefaultSnapshot afterReset{};
    uint64_t resetGen = 0U;
    Require(channel.TryRead(afterReset, 8U, &resetGen) && resetGen == preResetGen + 1U,
            "TryRead succeeds after Reset");
    Require(!afterReset.Valid && afterReset.UsableFlags == 0xFFU &&
                afterReset.SceneId == 0xBEEFU && afterReset.TailByte == 0xA5U,
            "Reset restores non-zero default initializers");

    // 1-byte snapshot struct round-trip.
    DoubleBufferedSnapshotChannel<TinySnapshot> tiny;
    Require(tiny.Load().Byte == 0x5AU, "1-byte default preserved");
    Require(tiny.Publish(TinySnapshot{0xC3U}) == 1U, "1-byte publish");
    Require(tiny.Load().Byte == 0xC3U, "1-byte load exact");
}

void TestSnapshotChannelMultiThreadStress() {
    DoubleBufferedSnapshotChannel<StressSnapshot> channel;
    constexpr uint64_t kTotalPublishes = 80000U;
    std::atomic<bool> writerDone{false};
    std::atomic<uint64_t> tornCount{0U};
    std::atomic<uint64_t> monotonicityErrors{0U};
    std::atomic<uint64_t> genMismatchErrors{0U};
    std::atomic<uint64_t> totalConsistentReads{0U};

    auto verifyCoherent = [&](const StressSnapshot& snap, uint64_t gen,
                              uint64_t& lastGen) noexcept {
        if (gen < lastGen) {
            monotonicityErrors.fetch_add(1U, std::memory_order_relaxed);
        }
        lastGen = gen;
        if (gen == 0U) {
            if (snap.Seq != 0U || snap.TailCheck != 0U) {
                tornCount.fetch_add(1U, std::memory_order_relaxed);
            }
            return;
        }
        if (snap.Seq != gen) {
            genMismatchErrors.fetch_add(1U, std::memory_order_relaxed);
        }
        if (snap.TailCheck != (snap.Seq ^ 0xA5A55A5AF00DFACEULL)) {
            tornCount.fetch_add(1U, std::memory_order_relaxed);
            return;
        }
        for (size_t i = 0U; i < snap.Payload.size(); ++i) {
            const uint64_t expected =
                snap.Seq ^ (static_cast<uint64_t>(i + 1U) * 0x9E3779B97F4A7C15ULL);
            if (snap.Payload[i] != expected) {
                tornCount.fetch_add(1U, std::memory_order_relaxed);
                return;
            }
        }
        totalConsistentReads.fetch_add(1U, std::memory_order_relaxed);
    };

    std::thread readerTry([&]() {
        uint64_t lastGen = 0U;
        while (!writerDone.load(std::memory_order_acquire)) {
            StressSnapshot snap{};
            uint64_t gen = 0U;
            if (channel.TryRead(snap, 8U, &gen)) {
                verifyCoherent(snap, gen, lastGen);
            }
        }
        StressSnapshot finalSnap{};
        uint64_t finalGen = 0U;
        Require(channel.TryRead(finalSnap, 8U, &finalGen), "final TryRead after writer done");
        verifyCoherent(finalSnap, finalGen, lastGen);
        Require(finalSnap.Seq == kTotalPublishes && finalGen == kTotalPublishes,
                "final TryRead observes last publish");
    });

    std::thread readerLoad([&]() {
        uint64_t lastGen = 0U;
        while (!writerDone.load(std::memory_order_acquire)) {
            uint64_t gen = 0U;
            const StressSnapshot snap = channel.Load(&gen);
            verifyCoherent(snap, gen, lastGen);
        }
        uint64_t finalGen = 0U;
        const StressSnapshot finalSnap = channel.Load(&finalGen);
        verifyCoherent(finalSnap, finalGen, lastGen);
        Require(finalSnap.Seq == kTotalPublishes && finalGen == kTotalPublishes,
                "final Load observes last publish");
    });

    for (uint64_t seq = 1U; seq <= kTotalPublishes; ++seq) {
        StressSnapshot snap{};
        snap.Seq = seq;
        for (size_t i = 0U; i < snap.Payload.size(); ++i) {
            snap.Payload[i] = seq ^ (static_cast<uint64_t>(i + 1U) * 0x9E3779B97F4A7C15ULL);
        }
        snap.TailCheck = seq ^ 0xA5A55A5AF00DFACEULL;
        const uint64_t g = channel.Publish(snap);
        Require(g == seq, "stress publish generation exact");
    }
    writerDone.store(true, std::memory_order_release);

    readerTry.join();
    readerLoad.join();

    Require(tornCount.load() == 0U, "zero torn snapshot reads under multi-threaded stress");
    Require(monotonicityErrors.load() == 0U, "reader generation is monotonic");
    Require(genMismatchErrors.load() == 0U, "outGeneration always matches payload Seq");
    Require(totalConsistentReads.load() > 0U, "readers observed published snapshots");
}

// ---------------------------------------------------------------------------
// 3. SpscRingQueue Tests (starboard_guest_channel.h)
// ---------------------------------------------------------------------------

struct DemoAction {
    uint32_t Kind = 0U;
    uint32_t Seq = 0U;
    uint64_t Tag = 0U;
};

static_assert(SpscRingQueue<DemoAction, 32U>::MaxCapacity() == 32U, "capacity exposed");
static_assert(SpscRingQueue<DemoAction, 2U>::kCapacity == 2U, "minimum power-of-two capacity");

void TestSpscRingQueueSingleThread() {
    SpscRingQueue<DemoAction, 4U> q;
    Require(q.Empty() && !q.Full() && q.Size() == 0U, "starts empty");

    DemoAction sentinel{99U, 88U, 77U};
    Require(!q.Pop(sentinel) && sentinel.Kind == 99U && sentinel.Seq == 88U &&
                sentinel.Tag == 77U,
            "Pop on empty returns false and leaves out untouched");

    // Fill all Capacity (4) slots cleanly.
    for (uint32_t i = 0U; i < 4U; ++i) {
        Require(q.Push(DemoAction{1U, i, static_cast<uint64_t>(i) * 17U}), "push within capacity");
        Require(q.Size() == i + 1U, "size tracks pushes");
    }
    Require(!q.Empty() && q.Full() && q.Size() == 4U, "queue reports full at Capacity");
    Require(!q.Push(DemoAction{1U, 4U, 0U}), "push fails when full");

    // Pop 2, push 2 more (wraparound across power-of-two boundary).
    DemoAction out{};
    Require(q.Pop(out) && out.Seq == 0U && out.Tag == 0U, "pop 0 FIFO");
    Require(q.Pop(out) && out.Seq == 1U && out.Tag == 17U, "pop 1 FIFO");
    Require(!q.Full() && q.Size() == 2U, "size after 2 pops");

    Require(q.Push(DemoAction{2U, 4U, 68U}), "wrap push 4");
    Require(q.Push(DemoAction{2U, 5U, 85U}), "wrap push 5");
    Require(q.Full() && !q.Push(DemoAction{2U, 6U, 0U}), "full again after wrap");

    // Drain up to 3 items.
    std::array<uint32_t, 4U> seen{};
    size_t seenCount = 0U;
    const size_t drained = q.Drain(
        [&](const DemoAction& act) noexcept { seen[seenCount++] = act.Seq; }, 3U);
    Require(drained == 3U && seenCount == 3U && seen[0] == 2U && seen[1] == 3U && seen[2] == 4U,
            "Drain respects maxItems and FIFO order");
    Require(q.Size() == 1U && !q.Empty(), "1 item remains after bounded Drain");

    // Clear drops remaining items and leaves queue reusable.
    q.Clear();
    Require(q.Empty() && !q.Full() && q.Size() == 0U && !q.Pop(out), "Clear empties queue");

    // Repeated wraparound batches (> 25x capacity).
    uint32_t nextPush = 0U;
    uint32_t nextPop = 0U;
    for (uint32_t round = 0U; round < 40U; ++round) {
        for (uint32_t k = 0U; k < 3U; ++k) {
            Require(q.Push(DemoAction{round, nextPush, static_cast<uint64_t>(nextPush) ^ 0x55AAU}),
                    "round push");
            ++nextPush;
        }
        for (uint32_t k = 0U; k < 3U; ++k) {
            Require(q.Pop(out) && out.Seq == nextPop &&
                        out.Tag == (static_cast<uint64_t>(nextPop) ^ 0x55AAU),
                    "round pop FIFO exact");
            ++nextPop;
        }
        Require(q.Empty(), "empty at end of balanced round");
    }

    // Capacity = 2 boundary test.
    SpscRingQueue<uint32_t, 2U> tinyQ;
    uint32_t v = 0U;
    Require(tinyQ.Push(10U) && tinyQ.Push(20U) && !tinyQ.Push(30U), "cap-2 full at 2");
    Require(tinyQ.Pop(v) && v == 10U && tinyQ.Push(30U) && tinyQ.Full(), "cap-2 wraparound");
    Require(tinyQ.Pop(v) && v == 20U && tinyQ.Pop(v) && v == 30U && tinyQ.Empty(),
            "cap-2 FIFO exact");
}

void TestSpscRingQueueMultiThreadStress() {
    SpscRingQueue<DemoAction, 32U> q;
    constexpr uint32_t kTotalItems = 150000U;

    std::thread producer([&]() {
        for (uint32_t i = 0U; i < kTotalItems; ++i) {
            const DemoAction act{
                i & 7U,
                i,
                (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL) ^ 0x123456789ABCDEF0ULL,
            };
            while (!q.Push(act)) {
                std::this_thread::yield();
            }
        }
    });

    uint32_t received = 0U;
    while (received < kTotalItems) {
        DemoAction act{};
        if (!q.Pop(act)) {
            std::this_thread::yield();
            continue;
        }
        const uint64_t expectedTag =
            (static_cast<uint64_t>(received) * 0x9E3779B97F4A7C15ULL) ^ 0x123456789ABCDEF0ULL;
        Require(act.Seq == received && act.Kind == (received & 7U) && act.Tag == expectedTag,
                "SPSC multi-threaded FIFO and payload integrity");
        ++received;
    }

    producer.join();
    Require(q.Empty() && q.Size() == 0U, "SPSC empty after draining all items");
}

} // namespace

int main() {
    TestTitleUiI18nLookup();
    TestSnapshotChannelSingleThread();
    TestSnapshotChannelMultiThreadStress();
    TestSpscRingQueueSingleThread();
    TestSpscRingQueueMultiThreadStress();
    std::cout << "starboard_shared_primitives_tests: all passed\n";
    return 0;
}
