#pragma once

// Reusable title-identity and hook seam for starboard-ctr (3DS-on-Switch runtime).
//
// Keeps game-specific identifiers, Switch SD card paths, updater URLs, font
// archive paths, and title policies out of the shared CTR/PICA/deko3d runtime
// while preserving zero hot-path overhead and 100% ABI compatibility
// (SM3DL_TITLE_WHOLE_AOT_ABI_VERSION = 2, WriteObservationAbiVersion = 3).

#if __has_include("fast/backends/pica_depth_probe.h")
#include "fast/backends/pica_depth_probe.h"
#else
#include "../../../runtime/three_ds_recomp/include/fast/backends/pica_depth_probe.h"
#endif
#include "starboard_cutscene_skip.h"
#include "starboard_hd_rumble.h"
#include "starboard_title_identity.h"
#include "starboard_title_overlay.h"

namespace Sm3dlNativeGame {
struct CtrTitleProfile;
}

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace StarboardCtr {

[[nodiscard]] constexpr uint32_t PackRgba32(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255U) noexcept {
    return static_cast<uint32_t>(r) | (static_cast<uint32_t>(g) << 8U) | (static_cast<uint32_t>(b) << 16U) |
           (static_cast<uint32_t>(a) << 24U);
}

struct SettingsMenuTheme {
    // Packed RGBA8888 (R in low byte, A in high byte - matches IM_COL32).
    // Defaults: neutral Starboard slate-and-cyan palette with the crisp Switch
    // system font; individual game repositories override this with their own
    // themed palette.
    uint32_t Dim = PackRgba32(8, 12, 18, 152);
    uint32_t Shadow = PackRgba32(4, 8, 14, 156);
    uint32_t Rim = PackRgba32(196, 214, 232, 230);
    uint32_t Panel = PackRgba32(246, 249, 252, 253);
    uint32_t PanelLight = PackRgba32(236, 242, 248, 255);
    uint32_t Button = PackRgba32(236, 242, 248, 255);
    uint32_t ButtonSelected = PackRgba32(255, 255, 255, 255);
    uint32_t SelectRim = PackRgba32(0, 168, 214, 255);
    uint32_t TitleText = PackRgba32(248, 252, 255, 255);
    uint32_t Text = PackRgba32(28, 38, 52, 255);
    uint32_t SelectedText = PackRgba32(14, 24, 38, 255);
    uint32_t NoteText = PackRgba32(76, 94, 114, 255);
    uint32_t AccentOn = PackRgba32(34, 174, 92, 255);
    uint32_t AccentOff = PackRgba32(174, 184, 198, 255);
    uint32_t AccentOther = PackRgba32(0, 148, 212, 255);
    uint32_t TabInactive = PackRgba32(32, 46, 66, 235);
    uint32_t TabInactiveText = PackRgba32(198, 214, 230, 235);
    uint32_t Divider = PackRgba32(142, 160, 182, 92);
    // Two-pane layout and native control surface tokens.
    uint32_t Sidebar = PackRgba32(22, 34, 52, 255);
    uint32_t SidebarActive = PackRgba32(246, 249, 252, 255);
    uint32_t SidebarText = PackRgba32(204, 218, 234, 235);
    uint32_t SidebarActiveText = PackRgba32(0, 132, 184, 255);
    uint32_t FooterBg = PackRgba32(232, 239, 246, 255);
    uint32_t ControlSurface = PackRgba32(222, 231, 240, 255);
    uint32_t ControlSurfaceSelected = PackRgba32(228, 244, 252, 255);
    uint32_t ControlText = PackRgba32(28, 40, 56, 255);
    uint32_t BadgeBg = PackRgba32(252, 254, 255, 255);
    uint32_t BadgeBorder = PackRgba32(58, 76, 98, 255);
    uint32_t ThumbFill = PackRgba32(255, 255, 255, 255);
    // Title-specific bitmap font styling (off by default for generic ports).
    bool UseMarioFontIcons = false;
    bool UseGameTitleFont = false;
    // Keeps native title-overlay headings in crisp system body font unless a
    // title explicitly opts in to bitmap title letters for overlay headings too.
    bool UseGameOverlayTitleFont = false;
    bool PreferGameBodyFont = false;
    bool BoldGameBodyFont = false;
    bool TitleDropShadow = false;
};

// Splits [addr, addr + len) at 4 KiB guest page boundaries and calls
// readSlice(sliceAddr, sliceDst, sliceLen) for each slice in order, so no
// single read crosses a page. False on the first failed slice (an unmapped
// byte), a null dst, or a range that wraps past 0xFFFFFFFF.
inline constexpr uint32_t kGuestReadPageSize = 0x1000U;
template <typename SliceReader>
[[nodiscard]] inline bool ReadGuestBytesByPage(uint32_t addr, void* dst, size_t len,
                                               SliceReader&& readSlice) noexcept {
    if (len == 0U) {
        return true;
    }
    if (dst == nullptr || len - 1U > static_cast<size_t>(UINT32_MAX - addr)) {
        return false;
    }
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0U;
    while (done < len) {
        const uint32_t at = addr + static_cast<uint32_t>(done);
        const size_t pageLeft = kGuestReadPageSize - (at & (kGuestReadPageSize - 1U));
        const size_t slice = len - done < pageLeft ? len - done : pageLeft;
        if (!readSlice(at, out + done, slice)) {
            return false;
        }
        done += slice;
    }
    return true;
}

// Generic guest-memory bridge passed to optional per-title cheat hooks so
// game-specific cheat implementations live in their own game repositories
// without depending on starboard-ctr's internal memory classes.
struct TitleCheatMemory {
    void* Context = nullptr;
    bool (*IsMappedFn)(void* ctx, uint32_t addr, size_t size) noexcept = nullptr;
    bool (*Read8Fn)(void* ctx, uint32_t addr, uint8_t* out) noexcept = nullptr;
    bool (*Read16Fn)(void* ctx, uint32_t addr, uint16_t* out) noexcept = nullptr;
    bool (*Read32Fn)(void* ctx, uint32_t addr, uint32_t* out) noexcept = nullptr;
    bool (*Write8Fn)(void* ctx, uint32_t addr, uint8_t value) noexcept = nullptr;
    bool (*Write16Fn)(void* ctx, uint32_t addr, uint16_t value) noexcept = nullptr;
    bool (*Write32Fn)(void* ctx, uint32_t addr, uint32_t value) noexcept = nullptr;
    bool (*WriteHostBytesFn)(void* ctx, uint32_t addr, std::span<const uint8_t> bytes) noexcept = nullptr;
    // Optional bulk read of [addr, addr + len) into dst (any alignment, may
    // cross pages). Returns false when any byte is unmapped; dst is then
    // unspecified. Null: ReadBytes falls back to Read32/Read8.
    bool (*ReadBytesFn)(void* ctx, uint32_t addr, void* dst, size_t len) noexcept = nullptr;

    // Reads a guest struct in one call instead of one Read32 per word. Uses
    // ReadBytesFn when wired; otherwise Read8 up to 4-byte alignment, Read32
    // for whole words (little-endian guest), and Read8 for the tail. False on
    // an unmapped byte, a range that wraps past 0xFFFFFFFF, or no reader.
    [[nodiscard]] bool ReadBytes(uint32_t addr, void* dst, size_t len) const noexcept {
        if (len == 0U) {
            return true;
        }
        if (dst == nullptr || len - 1U > static_cast<size_t>(UINT32_MAX - addr)) {
            return false;
        }
        if (ReadBytesFn != nullptr) {
            return ReadBytesFn(Context, addr, dst, len);
        }
        if (Read8Fn == nullptr && Read32Fn == nullptr) {
            return false;
        }
        auto* out = static_cast<uint8_t*>(dst);
        size_t done = 0U;
        const auto readByte = [&](size_t index) noexcept {
            if (Read8Fn != nullptr) {
                return Read8Fn(Context, addr + static_cast<uint32_t>(index), out + index);
            }
            // Read32-only bridge: read the aligned word holding the byte.
            const uint32_t at = addr + static_cast<uint32_t>(index);
            uint32_t word = 0U;
            if (!Read32Fn(Context, at & ~3U, &word)) {
                return false;
            }
            out[index] = static_cast<uint8_t>(word >> ((at & 3U) * 8U));
            return true;
        };
        while (done < len && ((addr + static_cast<uint32_t>(done)) & 3U) != 0U) {
            if (!readByte(done)) {
                return false;
            }
            ++done;
        }
        if (Read32Fn != nullptr) {
            while (len - done >= 4U) {
                uint32_t word = 0U;
                if (!Read32Fn(Context, addr + static_cast<uint32_t>(done), &word)) {
                    return false;
                }
                out[done + 0U] = static_cast<uint8_t>(word);
                out[done + 1U] = static_cast<uint8_t>(word >> 8U);
                out[done + 2U] = static_cast<uint8_t>(word >> 16U);
                out[done + 3U] = static_cast<uint8_t>(word >> 24U);
                done += 4U;
            }
        }
        while (done < len) {
            if (!readByte(done)) {
                return false;
            }
            ++done;
        }
        return true;
    }

    [[nodiscard]] bool IsMapped(uint32_t addr, size_t size) const noexcept {
        return IsMappedFn != nullptr && IsMappedFn(Context, addr, size);
    }
    [[nodiscard]] bool Read8(uint32_t addr, uint8_t* out) const noexcept {
        return Read8Fn != nullptr && Read8Fn(Context, addr, out);
    }
    [[nodiscard]] bool Read16(uint32_t addr, uint16_t* out) const noexcept {
        return Read16Fn != nullptr && Read16Fn(Context, addr, out);
    }
    [[nodiscard]] bool Read32(uint32_t addr, uint32_t* out) const noexcept {
        return Read32Fn != nullptr && Read32Fn(Context, addr, out);
    }
    [[nodiscard]] bool Write8(uint32_t addr, uint8_t value) const noexcept {
        return Write8Fn != nullptr && Write8Fn(Context, addr, value);
    }
    [[nodiscard]] bool Write16(uint32_t addr, uint16_t value) const noexcept {
        return Write16Fn != nullptr && Write16Fn(Context, addr, value);
    }
    [[nodiscard]] bool Write32(uint32_t addr, uint32_t value) const noexcept {
        return Write32Fn != nullptr && Write32Fn(Context, addr, value);
    }
    [[nodiscard]] bool WriteHostBytes(uint32_t addr, std::span<const uint8_t> bytes) const noexcept {
        return WriteHostBytesFn != nullptr && WriteHostBytesFn(Context, addr, bytes);
    }
};

struct TitleCheatGuestState {
    uint32_t* r = nullptr; // Guest ARM32 registers r[0..15].
};

struct TitleSettingOption {
    std::string_view Name{};
    std::optional<std::string_view> FileValue{};
    // Optional packed RGBA8888 colour swatch rendered in the stepper pill (0 = none).
    uint32_t SwatchRgba32 = 0U;
};

struct TitleSettingRowSpec {
    std::string_view Key{};
    std::string_view File{};
    std::string_view EnvVar{};
    std::string_view Label{};
    std::string_view Description{};
    // Empty = standard Off/On toggle; non-empty = multi-option selector (option 0 = default/off).
    std::span<const TitleSettingOption> Options{};
    // Settings category (e.g. "Display", "Appearance", "Controls", "Audio", "Cheats", "System").
    // Empty defaults to "Display" for TitleHooks::Settings and "Cheats" for TitleHooks::Cheats.
    std::string_view Category{};
    // Off/On toggle only (no Options): on until the player turns it off.
    // Off is stored as "0"; the file is removed again when it goes back on.
    bool DefaultOn = false;
    // Optional sub-page inside Category (e.g. "HUD" or "Graphics" under "Display").
    // nullptr or empty places the row on Category's main page (default).
    const char* SubPage = nullptr;
};

using TitleCheatOption = TitleSettingOption;
using TitleCheatRowSpec = TitleSettingRowSpec;

// One line or shape of a settings category icon: x, y pairs in a square from
// -1 to 1 (y down). A filled path must be convex; any other is a line of the
// menu's own stroke.
struct TitleIconPath {
    std::span<const float> Points{};
    bool Closed = false;
    bool Filled = false;
};

// How this title presents one of the settings categories: another name on
// its tab, another line under it, another icon. An empty field keeps the
// host's.
struct TitleSettingCategoryStyle {
    std::string_view Category{};
    std::string_view Label{};
    std::string_view Note{};
    std::span<const TitleIconPath> Icon{};
};

struct TitleSettingsProvider {
    std::span<const TitleSettingRowSpec> Rows{};
    void (*OnSettingChanged)(std::string_view key, int valueIndex) noexcept = nullptr;
    std::span<const TitleSettingCategoryStyle> CategoryStyles{};
    // Optional per-title UI string translator (English key + ISO language code ->
    // UTF-8 translation, or nullptr to fall back to Starboard's shared table).
    const char* (*TranslateText)(std::string_view enText, std::string_view langCode) noexcept = nullptr;
    // Optional extra UTF-8 glyph corpus (e.g. title native-menu chrome labels)
    // included when building the CJK / Cyrillic Switch font atlas.
    const char* (*ExtraGlyphText)(std::string_view langCode) noexcept = nullptr;
    // Optional short variant/status label for an installed side-by-side code
    // patch (e.g. active patch build variant or companion layout overlay).
    // Receives the raw `variant` string from patches/code_patch/patch.json
    // (empty when absent) and whether the code patch is active in the current
    // boot; return nullptr or "" to omit.
    const char* (*CodePatchVariantLabel)(std::string_view patchJsonVariant,
                                         bool activeAtBoot) noexcept = nullptr;
    // Optional bitmask of course HUD elements to hide without affecting scene
    // classification or shortcuts: bit 0=Lives, 1=Coins, 2=Medals, 3=Timer, 4=ReserveItem.
    uint32_t (*HiddenHudElementsMask)() noexcept = nullptr;
};

[[nodiscard]] constexpr const TitleSettingCategoryStyle* FindTitleSettingCategoryStyle(
    const TitleSettingsProvider& provider, std::string_view category) noexcept {
    for (const TitleSettingCategoryStyle& style : provider.CategoryStyles) {
        if (!style.Category.empty() && style.Category == category) {
            return &style;
        }
    }
    return nullptr;
}

// The name a settings category goes by for this title.
[[nodiscard]] constexpr std::string_view TitleSettingCategoryLabel(const TitleSettingsProvider& provider,
                                                                   std::string_view category) noexcept {
    const TitleSettingCategoryStyle* style = FindTitleSettingCategoryStyle(provider, category);
    return style != nullptr && !style->Label.empty() ? style->Label : category;
}

// The line under a settings category for this title, or `fallback`.
[[nodiscard]] constexpr std::string_view TitleSettingCategoryNote(const TitleSettingsProvider& provider,
                                                                  std::string_view category,
                                                                  std::string_view fallback) noexcept {
    const TitleSettingCategoryStyle* style = FindTitleSettingCategoryStyle(provider, category);
    return style != nullptr && !style->Note.empty() ? style->Note : fallback;
}

// Short variant/status label for an installed code patch, or empty when omitted.
[[nodiscard]] inline std::string_view TitleCodePatchVariantLabel(
    const TitleSettingsProvider& provider,
    std::string_view patchJsonVariant,
    bool activeAtBoot) noexcept {
    if (provider.CodePatchVariantLabel == nullptr) {
        return {};
    }
    const char* label = provider.CodePatchVariantLabel(patchJsonVariant, activeAtBoot);
    return label != nullptr ? std::string_view(label) : std::string_view{};
}

struct TextureHashAlias {
    uint64_t SourceHash = 0;
    uint64_t CanonicalHash = 0;
};

struct BootPrewarmTextureSeed {
    uint64_t Hash = 0;
    bool UseNewHash = true;
    uint16_t Width = 0;
    uint16_t Height = 0;
    uint8_t NativeFormat = 0xFFU;
    bool UiTexture = false;
    bool Blocking = true;
};

// Title-agnostic sub-tile HD pack compositing rule for dynamically rewritten
// VRAM atlases. Matched cells composite directly from a cached HD pack sheet
// on top of the xBRZ-upscaled dynamic atlas (gracefully falling back to xBRZ
// when no matching HD pack texture is installed or ready yet).
struct DynamicAtlasSubTileReplacement {
    uint32_t AtlasWidth = 0U;
    uint32_t AtlasHeight = 0U;
    uint8_t AtlasFormat = 0U;
    uint16_t CellX = 0U;
    uint16_t CellY = 0U;
    uint16_t CellW = 0U;
    uint16_t CellH = 0U;
    uint64_t RawTileHash = 0U;
    uint32_t PackSourceWidth = 0U;
    uint32_t PackSourceHeight = 0U;
    uint8_t PackSourceFormat = 0U;
    uint64_t PackSourceHash = 0U;
    uint16_t PackSrcX = 0U;
    uint16_t PackSrcY = 0U;
    uint16_t PackSrcW = 0U;
    uint16_t PackSrcH = 0U;
    uint64_t FallbackPackSourceHash = 0U;
    float FallbackHueShiftDeg = 0.0F;
    float FallbackSatScale = 1.0F;
    float FallbackValScale = 1.0F;
};

struct TextureColorTransformHooks {
    uint64_t (*Revision)() noexcept = nullptr;
    bool (*MatchesTexture)(uint64_t nativeHash, uint64_t legacyHash) noexcept = nullptr;
    void (*TransformRgba8)(uint64_t nativeHash, uint64_t legacyHash, uint32_t width, uint32_t height,
                           uint8_t* rgba8) noexcept = nullptr;
    bool (*HasActiveTransform)() noexcept = nullptr;
    // Set true only if MatchesTexture requires the legacy detiled hash even when
    // no legacy texture pack is active (avoids extra detiling work otherwise).
    bool NeedsLegacyHash = false;

    [[nodiscard]] constexpr bool Active() const noexcept {
        return Revision != nullptr && MatchesTexture != nullptr && TransformRgba8 != nullptr;
    }
};

struct TitleCheatsProvider {
    std::span<const TitleCheatRowSpec> Rows{};
    void (*OnSettingChanged)(std::string_view key, int valueIndex) noexcept = nullptr;
    bool (*ShouldUpdate)() noexcept = nullptr;
    void (*ResetIdleState)() noexcept = nullptr;
    void (*NoteStateRestored)() noexcept = nullptr;
    // Optional opaque title-hook state persisted inside savestates alongside guest RAM
    // (returns byte count written into `out`, or 0 when nothing to persist).
    size_t (*SaveStateBlob)(uint8_t* out, size_t capacity) noexcept = nullptr;
    // Optional counterpart called on savestate load instead of NoteStateRestored when
    // a matching blob was present in the savestate file.
    void (*NoteStateRestoredWithBlob)(const uint8_t* data, size_t size) noexcept = nullptr;
    void (*Update)(const TitleCheatMemory& memory) noexcept = nullptr;
    bool (*HandlesPc)(uint32_t pc) noexcept = nullptr;
    bool (*ExecuteHook)(uint32_t pc, TitleCheatGuestState& state,
                        const TitleCheatMemory& memory, uint32_t* nextPc) noexcept = nullptr;
    bool (*IsCourseTimerHidden)() noexcept = nullptr;
    // Monotonic packed event for repeat collectible-medal HUD pulse:
    // bits [63:2] = strictly increasing sequence counter (0 = none),
    // bits [1:0] = 0-based slot index (0..2).
    uint64_t (*RepeatStarMedalEvent)() noexcept = nullptr;
    // Optional active stage/scene identifier for diagnostic logs (nullptr or "" when unknown).
    const char* (*CurrentStageName)() noexcept = nullptr;
    // Optional short mode/UI tag for diagnostic timeline markers (e.g. menu, map, co-op state);
    // kept separate from CurrentStageName so UI transitions do not reset scene tuners.
    const char* (*CurrentModeMarker)() noexcept = nullptr;
    // Optional title-specific key=value metrics appended to each periodic perf.txt window
    // (returns bytes written, excluding NUL; 0 omits).
    size_t (*FormatPerfMetrics)(char* out, size_t size) noexcept = nullptr;
    // Optional guest screen-transition fade opacity in [0.0, 1.0] (0.0 when idle,
    // >= 0.99 when the guest fader holds a full-screen opaque transition blackout
    // even if a small corner loading indicator is drawn over the black clear).
    float (*GuestFadeAlpha)() noexcept = nullptr;
    // Optional packed 24-bit fade curtain color R | (G << 8) | (B << 16)
    // (0x000000 = black, 0x00FFFFFF = white) matching GuestFadeAlpha().
    // Latched while opaque blackout is armed and held through curtain lift so
    // white or colored transitions never flash black under the drain curtain.
    uint32_t (*GuestFadeColorRgb)() noexcept = nullptr;
    // Optional count of title-managed asynchronous scene texture-pack prewarm
    // jobs currently pending or in flight (0 when idle). Included in the
    // black-curtain transition drain signal so room transitions wait for both
    // title prewarmers and core pack workers before lifting the black curtain.
    uint32_t (*PendingScenePrewarmJobs)() noexcept = nullptr;
};

// Optional 1-frame-lagged asynchronous GPU depth-probe callbacks for titles
// whose CPU code tests 3D depth occlusion (e.g. lens flare / corona probes)
// against the top-screen 3D depth buffer. Invoked on the Game thread with
// zero GPU pipeline stalls:
//  - OnResultsReady: called immediately before every guest refresh step,
//    delivering the latest completed GPU probe batch into guest memory (or
//    count == 0 when no new GPU fence completed since the previous refresh,
//    so titles can re-apply cached verdicts cleanly without churning guest
//    VRAM).
//  - CollectProbes: gathers up to Fast::kMaxPicaDepthProbes (8) screen-space
//    depth probes for the next rendered top-screen 3D frame.
struct TitleDepthProbeHooks {
    size_t (*CollectProbes)(const TitleCheatMemory& memory,
                            Fast::PicaDepthProbeRequest* outRequests,
                            size_t capacity) noexcept = nullptr;
    void (*OnResultsReady)(const TitleCheatMemory& memory,
                           const Fast::PicaDepthProbeResult* results,
                           size_t count) noexcept = nullptr;

    [[nodiscard]] constexpr bool Enabled() const noexcept {
        return CollectProbes != nullptr && OnResultsReady != nullptr;
    }
};

// Optional save-file layout for titles that embed 3DS CFSD Mii structs inside
// their save archive so Starboard's Mii bridge can prewarm real 3D portraits.
struct MiiSaveSlotLayout {
    size_t Slot0Offset = 0U;
    size_t SlotStride = 0U;
    size_t SlotCount = 0U;

    [[nodiscard]] constexpr bool Enabled() const noexcept {
        return SlotCount > 0U && SlotStride > 0U;
    }
};

struct TitleRomFsReader {
    void* Context = nullptr;
    // Locates a file in the base RomFS image (path with or without leading '/'),
    // returning its absolute offset and byte size inside the base RomFS backing file.
    bool (*LocateFile)(void* ctx, std::string_view path,
                       uint64_t* outAbsoluteOffset, uint64_t* outSize) = nullptr;
    // Reads arbitrary bytes from the base RomFS backing file at absoluteOffset.
    bool (*ReadRange)(void* ctx, uint64_t absoluteOffset,
                      std::span<uint8_t> destination) = nullptr;
    // Lists all base RomFS file paths (with leading '/') under dirPrefix.
    void (*ListFiles)(void* ctx, std::string_view dirPrefix,
                      std::vector<std::string>& outPaths) = nullptr;
};

using TitleRomFsReadRangeFn = std::function<bool(uint64_t absoluteOffset, std::span<uint8_t> dst)>;

#define STARBOARD_CTR_HAS_VIRTUAL_ROMFS_PREFETCH_NEIGHBORS 1

// Virtual RomFS file synthesized purely from the player's own base RomFS at boot
// (either eager StaticData or on-demand LazyGenerator with exact VirtualSize).
struct TitleVirtualRomFsFile {
    std::string Path;
    uint64_t VirtualSize = 0U;
    std::vector<uint8_t> StaticData;
    std::function<bool(const TitleRomFsReadRangeFn& readBaseRange,
                       std::vector<uint8_t>& outBytes)> LazyGenerator;
    // Optional non-zero prefetch group ID for sequential lazy files (e.g.
    // slide-by-slide Prologue art): reading one member warms subsequent
    // members in registration order on a low-priority background worker.
    uint32_t PrefetchGroup = 0U;
    // Optional explicit virtual paths of adjacent lazy files to warm on the
    // low-priority background worker when this lazy file is read (resolved at
    // finalize time, deduplicated, capped per entry). Prioritized ahead of
    // sequential PrefetchGroup lookahead.
    std::vector<std::string> PrefetchNeighborPaths;
};

// Priority-ordered byte range inside the base RomFS image queued for
// non-blocking background warming into the shared CtrRomFsBlockCache.
struct TitleRomFsWarmRange {
    uint64_t AbsoluteOffset = 0U;
    uint64_t Size = 0U;
};

// Load-time AArch64 AOT immediate-constant patch applied within a single
// compiled guest function before RX code mapping. Supports shifted high-16-bit
// immediates (`movz wRd, #(imm >> 16), lsl #16`, low 16 bits must be zero).
struct TitleAotImm32Patch {
    uint32_t OwnerGuestPc = 0U;
    uint32_t OldImm32 = 0U;
    uint32_t NewImm32 = 0U;
    uint32_t MaxMatches = 4U;
};

// Default file seeded into the title's Switch config/ directory on boot only
// when missing (never overwrites an existing user file, including 0-byte flags).
struct TitleDefaultConfigFile {
    std::string_view Filename{};
    std::string_view Contents{};
};

struct TitleHooks {
    TitleIdentity Identity{};
    SettingsMenuTheme MenuTheme{};
    Sm3dlNativeGame::CtrTitleProfile (*SelectProfile)(std::optional<uint64_t>) = nullptr;
    void (*InstallGraphicsDefaults)() = nullptr;
    // Opt in to SM3DL's built-in deko3d/settings grass source rules when
    // Identity.Slug != "sm3dl". Ignored when InstallGraphicsDefaults is set.
    bool EnableDefaultGrassRules = false;
    bool EnableRightEyeSkip = true;
    bool EnableWidescreenFrustum = false;
    bool Native60Hz = false;
    bool UseNw4cViewMatrixUniforms = true;
    // Enable Switch -> 3DS Mii bridge refresh and Mii Picker support.
    bool ShowMiiSettings = true;
    // Show "Distance fog" toggle in Settings -> Display (hide for titles whose
    // PICA shaders never enable hardware distance fog).
    bool ShowDistanceFogSetting = true;
    // Show motion/gyro aiming rows in Settings -> Camera (hide for titles that
    // never read 3DS gyroscope/accelerometer input).
    bool ShowMotionSettings = true;
    // Default config/depth_prepass to Off instead of Auto when the user has not
    // created a config/depth_prepass override file (for low-overdraw titles
    // where doubling opaque draws for a depth prepass always costs CPU time).
    bool DefaultDepthPrepassOff = false;
    // When config/depth_prepass resolves to Auto, start in Hold(ON) from frame 0
    // so fillrate-heavy titles avoid cold-boot GPU overruns before the first
    // auto-prepass trial completes. Explicit config/depth_prepass="0" still
    // forces Off, and the tuner still measures and turns prepass Off whenever
    // plain rendering is faster or GPU load falls below ExitMs.
    bool StartDepthPrepassEnabled = false;
    // Optional initial docked (> 3.0x) dynamic-resolution scale when
    // config/dynamic_resolution is active and not pinned (e.g. 3.75F or 3.0F).
    // 0.0F keeps legacy MaxScale startup; DRS climbs smoothly up to MaxScale
    // whenever GPU headroom exists.
    float InitialDockedDrsScale = 0.0F;
    // Reset defaults of Settings > Display "Soft bloom" (config/post_bloom) and
    // "Depth AO" (config/post_ao) for titles whose default_config ships them
    // off (SM3DL: post_ao 0). Without a file the renderer keeps both on.
    bool DefaultPostBloomOff = false;
    bool DefaultPostAoOff = false;
    // Optional per-title Switch-proportion scale defaults for single-screen
    // upper-screen 2D panels (Title logo and Level Intro/Result counters).
    // 1.0 leaves every panel untouched (default for all titles).
    float DefaultTitleLogoScale = 1.0F;
    float DefaultIntroCounterScale = 1.0F;
    // Optional per-title save-file Mii slot layout (SlotCount == 0 disables save-slot scraping).
    MiiSaveSlotLayout MiiSaveSlots{};
    // Show "Active Mii" and "Switch Mii Editor" rows in Settings -> System.
    // Off by default because titles using APT MiiSelector open the in-game Mii
    // Picker directly; titles that never invoke MiiSelector can opt in with true.
    bool ShowSystemMiiSettings = false;
    // When true, default gamepad bindings place 3DS L/R on Switch ZL/ZR and
    // 3DS ZL/ZR on Switch L/R without secretly crossing SDL2 buttons, so
    // Settings -> Controls -> Button Mapping reflects and rebinds every
    // physical button 1:1.
    bool DefaultTriggersAsShoulders = false;
    // Optional per-title friendly labels for the 14 Button Mapping rows
    // (A, B, X, Y, L, R, ZL, ZR, Start, Select, D-Pad Up/Down/Left/Right).
    // Empty entries keep Starboard's default 3DS button names.
    std::array<std::string_view, 14U> ButtonMapActionLabels{};
    // Optional per-title settings rows and change callbacks.
    TitleSettingsProvider Settings{};
    // Optional game-specific cheat hooks registered by the individual game repo.
    TitleCheatsProvider Cheats{};
    // Optional sorted table of (64-bit DSP waveform hash -> tactile HD Rumble
    // preset) rules for this title. Empty by default.
    std::span<const DspHapticRule> DspHaptics{};
    // Optional callback returning true while gameplay DSP haptics should be
    // suppressed (e.g. non-course scenes like Title, File Select, or World Map).
    // UI presets (HdRumble::TriggerPreset) remain active.
    bool (*IsGameplayHapticsSuppressed)() = nullptr;
    // Optional sorted table of 64-bit DSP waveform hashes for non-streaming
    // WaveSound (CWSD) BGM tracks so they follow the Music volume slider
    // instead of the SFX volume slider. Empty by default.
    std::span<const uint64_t> DspMusicWaveHashes{};
    // Optional alternate -> canonical 64-bit texture pack hash aliases.
    std::span<const TextureHashAlias> TextureHashAliases{};
    // Optional built-in boot/intro/title/menu texture pack hashes to prewarm
    // during the loading screen on the very first boot.
    std::span<const BootPrewarmTextureSeed> BootPrewarmTextures{};
    // Optional upload-time RGBA8 colour transform hooks for matched textures.
    TextureColorTransformHooks TextureColorTransform{};
    // Optional native single-screen overlay (starboard_title_overlay.h).
    TitleNativeOverlayProvider NativeOverlay{};
    // Optional shared cutscene skip overlay and input provider (starboard_cutscene_skip.h).
    CutsceneSkipProvider CutsceneSkip{};
    // Optional edit of every archive the game decompresses, before the game
    // reads it: replace bytes in place (the size is fixed), and return
    // whether any changed. For wording that names hardware the title no
    // longer runs on.
    bool (*PatchDecompressedData)(std::span<uint8_t> data) noexcept = nullptr;
    // Optional callback returning true during known heavy primary-thread bursts
    // (such as overworld region-crossing swaps) to temporarily bypass the
    // pre-step input-frame-delay sleep and give the guest the full VSync budget.
    bool (*SuppressInputFrameDelay)() noexcept = nullptr;
    // Optional virtual RomFS overlay builder invoked once at mount time with
    // read-only access to the user's base RomFS image (user mods override these).
    void (*BuildVirtualRomFsFiles)(const TitleRomFsReader& reader,
                                   std::vector<TitleVirtualRomFsFile>& outFiles) = nullptr;
    // Optional fast metadata-only planner invoked at boot to collect hot base
    // RomFS byte ranges (in priority order) for non-blocking background warming
    // into the shared CtrRomFsBlockCache. Unlike BuildVirtualRomFsFiles, this
    // avoids synchronous multi-second microSD payload reads on the boot critical
    // path: the first *outSyncPrefixBytes (0 = fully async) are warmed before
    // entering the runtime loop, and all remaining ranges stream in paced
    // 128 KiB chunks on the low-priority warm worker while the title screen and
    // menus run (yielding to live guest reads and cancelling cleanly on exit).
    void (*PlanBootRomFsWarmRanges)(const TitleRomFsReader& reader,
                                    std::vector<TitleRomFsWarmRange>& outRanges,
                                    uint64_t* outSyncPrefixBytes) = nullptr;
    // Optional on-demand legacy virtual RomFS builder invoked ONLY when loading
    // a savestate whose recorded virtual RomFS size differs from the active
    // overlay and unmodified base RomFS. Called with candidateIndex = 0, 1, ...
    // until it returns false; the runtime picks the candidate whose built
    // layered RomFS size matches the savestate. Zero cost on normal boot.
    bool (*BuildLegacyVirtualRomFsFiles)(const TitleRomFsReader& reader,
                                         uint32_t candidateIndex,
                                         std::vector<TitleVirtualRomFsFile>& outFiles) = nullptr;
    // Optional RomFS language and 3DS CFG system-region detector invoked before
    // generic directory scanning (for titles using flat file-based localization
    // tables or identical cross-region files disambiguated by TitleId/packs).
    // Returns true when handled and populates outLanguageCodes (canonical BCP-47
    // codes) and optional outSystemRegion (0=JPN, 1=USA, 2=EUR, 4=CHN, 5=KOR,
    // 6=TWN).
    bool (*DetectRomFsLanguages)(const TitleRomFsReader& reader,
                                 std::optional<uint64_t> titleId,
                                 std::vector<std::string>& outLanguageCodes,
                                 std::optional<uint8_t>& outSystemRegion) = nullptr;
    // Optional minimum 3DS application FCRAM size in bytes (e.g. 96 MiB =
    // 0x06000000U, standard CTR Memory Mode 2). When larger than the process
    // manifest's default 64 MiB linear heap, Starboard expands LinearHeapSize,
    // ResourceLimitValues[1], and ConfigMem[0x1FF80040] at boot and relocates
    // the shared font to 0x1B000000 inside the 128 MiB FCRAM linear window.
    // 0 leaves the title's manifest unchanged.
    uint32_t MinAppMemoryBytes = 0U;
    // Optional load-time AArch64 AOT immediate-constant patches applied to
    // validated compiled guest functions before RX mapping.
    std::span<const TitleAotImm32Patch> AotImm32Patches{};
    // Opt in to async built-in upscaling for static unmipmapped (mipLevels == 1)
    // world/background/tileset textures (<= 512x512, capped at 1024x1024) in
    // addition to 2D UI/HUD artwork. Off by default for 3D titles; 2D/2.5D
    // sidescrollers can opt in with true. Active HD texture packs always win,
    // and dynamically rewritten VRAM atlases are excluded automatically.
    bool UpscaleUnmipmappedWorldTextures = false;
    // Opt in to real-time GPU single-pass xBRZ Freescale texture upscaling
    // on deko3d for unreplaced non-UI world/tileset/actor textures (16..1024 px,
    // including dynamically rewritten VRAM atlases) and 1.0x same-resolution
    // texture-pack replacements. Off by default; >= 2x HD pack replacements
    // bypass GPU upscaling untouched, and config/gpu_scaleforce ("0"/"1") can
    // override at runtime.
    bool GpuScaleForceWorldTextures = false;
    // Opt in to one-shot static GPU single-pass xBRZ Freescale upscaling on
    // deko3d for large (128..512 px) unreplaced non-font color 2D artwork
    // (e.g. postcards, illustrations) without touching fonts (A4/A8/L4/L8/LA4/LA8),
    // tiny HUD icons, dynamic textures, render targets, or HD pack replacements.
    // Off by default; runtime config/gpu_scaleforce_2d ("0"/"1") can override.
    bool GpuScaleForceLargeUnreplaced2d = false;
    // Optional sub-tile HD pack compositing rules for dynamically rewritten
    // VRAM atlases. Titles may populate this statically or call
    // Fast::Deko3d::SetDynamicAtlasSubTileReplacements() after RomFS mount.
    std::span<const DynamicAtlasSubTileReplacement> DynamicAtlasSubTileReplacements{};
    // Optional first-boot config/ files seeded when missing so .nro-only
    // upgraders and fresh installs receive title defaults without overwriting
    // existing user edits (handled by starboard_config_defaults.h).
    std::span<const TitleDefaultConfigFile> DefaultConfigFiles{};
    // Optional default pre-filled text for the Switch software keyboard applet
    // when the guest passes an empty initial string (e.g. a title's default name).
    const char* DefaultKeyboardInitialText = nullptr;
    // Default Tegra X1 hardware MSAA mode on deko3d for primary top-screen 3D
    // render targets (0 = off, 1 = auto [4x docked / 2x handheld], 2 = 2x,
    // 4 = 4x, 8 = 8x, 9 = auto-ultra [8x docked / 4x handheld]). Off by default
    // so existing titles stay 100% unchanged unless they opt in. Compatible
    // with depth-sampling post effects (Depth AO / depth-attenuated CAS) via
    // hardware 2DMS -> 2D depth resolve; config/deko3d_msaa overrides at runtime.
    uint8_t DefaultDeko3dMsaa = 0U;
    // Enable runtime PICA vertex-shader boolean specialization
    // (kShaderDialectBoolSpecialized, 0x40). False by default so precompiled
    // generic vertex-shader packs run with zero live UAM compiles or
    // allocator-lock hitches; titles or users can opt in via
    // EnableRuntimeVertexBoolSpec = true or config/vs_bool_spec=1.
    bool EnableRuntimeVertexBoolSpec = false;
    // Opt-in fast IEEE vertex multiplication + guarded RCP/RSQ/LG2/EX2 dialect
    // (kShaderDialectFastVertexMul, 0x200). False by default so existing titles
    // remain 100% bit-identical; draws with non-finite vertex float uniforms
    // automatically fall back to the accurate variant.
    bool EnableFastVertexMul = false;
    // Opt-in PICA bytecode CFG backward-slicing for PositionOnly vertex shaders
    // (kShaderDialectPositionOnlySliced, 0x400), paired with `invariant
    // gl_Position;` on both full and PositionOnly stages. False by default so
    // existing shader packs remain 100% byte-identical.
    bool EnablePositionOnlyVertexSlicing = false;
    // Optional 1-frame-lagged async GPU depth-probe readback (<= 8 probes,
    // 0 GPU stalls, supports 1x & 2x MSAA + CBC-compressed depth on deko3d).
    TitleDepthProbeHooks DepthProbes{};
};

namespace detail {

inline TitleHooks& MutableTitleHooks() noexcept {
    static TitleHooks hooks{};
    return hooks;
}

} // namespace detail

inline void SetTitleHooks(const TitleHooks& hooks) noexcept {
    detail::MutableTitleHooks() = hooks;
    SetTitleIdentity(hooks.Identity);
}

[[nodiscard]] inline const TitleHooks& GetTitleHooks() noexcept {
    return detail::MutableTitleHooks();
}

// Returns true when SM3DL's built-in grass rules apply (either the SM3DL title
// itself by slug, or an explicit opt-in via EnableDefaultGrassRules).
[[nodiscard]] constexpr bool UsesSm3dlDefaultGrassRules(
    const TitleHooks& hooks) noexcept {
    return hooks.InstallGraphicsDefaults == nullptr &&
           (hooks.Identity.Slug == "sm3dl" || hooks.EnableDefaultGrassRules);
}

} // namespace StarboardCtr
