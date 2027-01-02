#include "sm3dl_native_settings_menu_state_internal.h"

#if defined(__SWITCH__)
#include "fast/backends/gfx_deko3d_shader_pack.h"
#include "sm3dl_switch_loading_screen.h"
#endif

#include "ctr_code_patch_loader.h"
#include "ctr_game_font.h"
#include "ctr_layout_image.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "fast/backends/pica_ab_cycle.h"
#include "fast/sm3dl/pica_ui_upscale.h"
#include "sm3dl_host_audio_stream.h"
#include "sm3dl_native_a32_dsp_hle.h"
#include "starboard_async_file_writer.h"
#include "starboard_cjk_font_policy.h"
#include "starboard_hd_rumble.h"
#include "starboard_runtime_toggles.h"
#include "starboard_ui_i18n.h"
#include "starboard_ui_sfx.h"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#define STBTT_STATIC
#define STB_TRUETYPE_IMPLEMENTATION
#include <imstb_truetype.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#if defined(__SWITCH__)
#include <switch.h>
#if defined(SM3DL_ENABLE_SWITCH_UPDATER)
#include "sm3dl_native_a32_memory.h"
#include "sm3dl_title_whole_aot_abi.h"
#endif
#endif

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <fstream>
#include <iterator>
#include <sstream>
#include <utility>
#if !defined(_WIN32)
#include <cerrno>
#include <dirent.h>
#endif

namespace Sm3dlNativeGame::SettingsMenuRuntime {
namespace {

using namespace SettingsMenu;
using namespace Detail;
namespace Ab = Fast::PicaAbCycle;

// Persistent joinable background writer for setting flag files so UI toggles
// never stall Core 0 on Switch FAT32 SD writes (50-90 ms per synchronous write).
StarboardCtr::CoalescingAsyncFileWriter& SettingWriter() {
    static StarboardCtr::CoalescingAsyncFileWriter writer;
    return writer;
}

// What a switch's file (console) or environment variable (desktop) says:
// the first line, or nullopt when there is none.
std::optional<std::string> ReadSetting(const char* file, const char* env) {
#if defined(__SWITCH__)
    (void)env;
    if (file == nullptr || !Sm3dlNativeGame::SwitchBootConfigFilePresent(file)) {
        return std::nullopt;
    }
    const std::string path = StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath(file);
    SettingWriter().FlushIfPending(path);
    const auto snap = Fast::Deko3d::ReadConfigFileSnapshot(file);
    if (!snap.Readable()) {
        return std::nullopt;
    }
    return snap.FirstLine().value_or(std::string{});
#else
    (void)file;
    const char* value = env != nullptr ? std::getenv(env) : nullptr;
    if (value == nullptr) return std::nullopt;
    return std::string(value);
#endif
}

std::optional<std::string> ReadMultilineSetting(const char* file, const char* env) {
#if defined(__SWITCH__)
    (void)env;
    if (file == nullptr || !Sm3dlNativeGame::SwitchBootConfigFilePresent(file)) {
        return std::nullopt;
    }
    const std::string path = StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath(file);
    SettingWriter().FlushIfPending(path);
    const auto snap = Fast::Deko3d::ReadConfigFileSnapshot(file);
    if (!snap.Readable()) {
        return std::nullopt;
    }
    return snap.Content;
#else
    (void)file;
    const char* value = env != nullptr ? std::getenv(env) : nullptr;
    if (value == nullptr) return std::nullopt;
    return std::string(value);
#endif
}

// The usual rule of this port's switches: a file that exists and does not
// start with '0' (an empty file counts as on).
bool OnUnlessZero(const std::optional<std::string>& text) {
    return text.has_value() && (text->empty() || (*text)[0] != '0');
}

bool IsExplicitOff(const std::optional<std::string>& text) {
    if (!text.has_value()) return false;
    std::string trimmed = *text;
    while (!trimmed.empty() &&
           (trimmed.back() == '\r' || trimmed.back() == '\n' ||
            trimmed.back() == ' ' || trimmed.back() == '\t')) {
        trimmed.pop_back();
    }
    size_t start = 0U;
    while (start < trimmed.size() && (trimmed[start] == ' ' || trimmed[start] == '\t')) {
        ++start;
    }
    trimmed.erase(0U, start);
    if (trimmed.empty()) return false;
    for (char& ch : trimmed) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return trimmed[0] == '0' || trimmed == "off" || trimmed == "false";
}

std::filesystem::path SavestateSlotPath(const SavestateLibrary& library, int slotIndex) {
    const int clamped = std::clamp(slotIndex, 0, kSavestateSlotCount - 1);
    if (clamped == 0 && !library.FixedSlot().empty()) {
        return library.FixedSlot();
    }
    return library.Directory() / kSavestateSlotFiles[static_cast<size_t>(clamped)];
}

std::string FormatSavestateTimestamp(std::filesystem::file_time_type ftime) {
    using namespace std::chrono;
    const auto sctp = time_point_cast<system_clock::duration>(
        ftime - std::filesystem::file_time_type::clock::now() + system_clock::now());
    const std::time_t tt = system_clock::to_time_t(sctp);
    const std::time_t nowTt = system_clock::to_time_t(system_clock::now());
    std::tm fileTm{};
    std::tm nowTm{};
#if defined(_WIN32)
    if (localtime_s(&fileTm, &tt) != 0 || localtime_s(&nowTm, &nowTt) != 0) {
        return "Saved";
    }
#else
    if (localtime_r(&tt, &fileTm) == nullptr || localtime_r(&nowTt, &nowTm) == nullptr) {
        return "Saved";
    }
#endif
    const bool sameDay = (fileTm.tm_year == nowTm.tm_year && fileTm.tm_yday == nowTm.tm_yday);
    return FormatSavestateSlotTimestamp(
        fileTm.tm_hour, fileTm.tm_min, fileTm.tm_mon, fileTm.tm_mday, sameDay);
}

std::string FormatAutoSavestateTimestamp(std::filesystem::file_time_type ftime) {
    using namespace std::chrono;
    const auto nowSys = system_clock::now();
    const auto sctp = time_point_cast<system_clock::duration>(
        ftime - std::filesystem::file_time_type::clock::now() + nowSys);
    const std::time_t tt = system_clock::to_time_t(sctp);
    const std::time_t nowTt = system_clock::to_time_t(nowSys);
    std::tm fileTm{};
    std::tm nowTm{};
#if defined(_WIN32)
    if (localtime_s(&fileTm, &tt) != 0 || localtime_s(&nowTm, &nowTt) != 0) {
        return "Saved";
    }
#else
    if (localtime_r(&tt, &fileTm) == nullptr || localtime_r(&nowTt, &nowTm) == nullptr) {
        return "Saved";
    }
#endif
    const int64_t ageSec = static_cast<int64_t>(nowTt - tt);
    const bool sameDay = (fileTm.tm_year == nowTm.tm_year && fileTm.tm_yday == nowTm.tm_yday);
    return FormatRewindSnapshotTimestamp(
        ageSec, fileTm.tm_hour, fileTm.tm_min, fileTm.tm_sec,
        fileTm.tm_mon, fileTm.tm_mday, sameDay);
}

Row OnOff(std::string key, std::string label, Applies when, bool configuredOn, uint32_t bit,
          std::optional<std::string> offText = std::nullopt, std::string onText = "1") {
    Row row;
    row.Key = key;
    row.File = std::move(key);
    row.Label = std::move(label);
    row.When = when;
    const bool defaultOn = offText.has_value();
    row.Values = {{"off", std::move(offText), 0U}, {"on", std::move(onText), bit}};
    row.Configured = row.Current = configuredOn ? 1 : 0;
    row.DefaultValue = defaultOn ? 1 : 0;
    row.Resettable = true;
    return row;
}

// Enqueue a setting flag write or delete on the persistent joinable worker
// (coalescing rapid toggles to the same path; never detached for libnx safety)
// and update the in-memory config index immediately on Core 0.
void WriteSettingFile(const std::string& path, const std::optional<std::string>& text) {
#if defined(__SWITCH__)
    Fast::Deko3d::NoteConfigFileChange(
        path, text.has_value(),
        text.has_value() ? std::optional<std::string_view>(*text) : std::nullopt);
#endif
    SettingWriter().Enqueue(path, text);
}

// Where the running title's game data is (Init), for ReadTitleGameFile.
struct TitleGameDataLocation {
    std::mutex Mutex;
    std::filesystem::path Image;
    uint64_t Offset = 0U;
    uint64_t Size = 0U;
};

TitleGameDataLocation& TitleGameData() noexcept {
    static TitleGameDataLocation* location = new TitleGameDataLocation();
    return *location;
}

#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
void JoinUpdaterThread(State& state) {
    if (state.UpdaterThread.joinable()) {
        state.UpdaterThread.join();
    }
}

void JoinReleaseListThread(State& state) {
    if (state.ReleaseListThread.joinable()) {
        state.ReleaseListThread.join();
    }
}

std::string TrimLine(std::string text) {
    while (!text.empty() &&
           (text.back() == '\n' || text.back() == '\r' || text.back() == ' ' || text.back() == '\t')) {
        text.pop_back();
    }
    size_t start = 0U;
    while (start < text.size() && (text[start] == ' ' || text[start] == '\t')) {
        ++start;
    }
    if (start > 0U) {
        text.erase(0U, start);
    }
    return text;
}
#endif

// Never destroyed (used until the process ends).
State& Get() {
    static State* state = new State;
    return *state;
}

void SetStatusToast(State& state, std::string message, float durationSeconds,
                    SettingsMenuRuntime::StatusToastStyle style =
                        SettingsMenuRuntime::StatusToastStyle::Default) {
    std::lock_guard<std::mutex> lock(state.StatusToastMutex);
    if (message.empty() || durationSeconds <= 0.0F) {
        state.StatusToastText.clear();
        state.StatusToastPlacement = SettingsMenuRuntime::StatusToastStyle::Default;
        state.StatusToastStartedAt = {};
        state.StatusToastExpiresAt = {};
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const float clampedSec = std::clamp(durationSeconds, 0.25F, 30.0F);
    const bool alreadyVisible =
        !state.StatusToastText.empty() && now < state.StatusToastExpiresAt &&
        state.StatusToastPlacement == style;
    state.StatusToastText = std::move(message);
    state.StatusToastPlacement = style;
    if (!alreadyVisible) {
        state.StatusToastStartedAt = now;
    }
    state.StatusToastExpiresAt =
        now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                  std::chrono::duration<float>(clampedSec));
}

bool IsOnSavestatesCategory(const State& state) {
    const auto& cats = state.TheMenu.Categories();
    const size_t activeCat = state.TheMenu.ActiveCategory();
    return activeCat < cats.size() && cats[activeCat] == "Save states";
}

void RefreshSavestateSlotCache(State& state) {
    state.SavestateSlotsDirty.store(false, std::memory_order_release);
    const bool hadSnapshots = !state.RewindSnapshots.empty();
    const bool wasOnNewest =
        hadSnapshots &&
        IsLatestRewindSnapshotIndex(state.RewindSelectedIndex, state.RewindSnapshots.size());
    std::vector<State::AutoSavestateSlotInfo> prevRewindSnapshots = std::move(state.RewindSnapshots);
    state.RewindSnapshots.clear();
    for (auto& info : state.SavestateSlotInfos) {
        info.Occupied = false;
        info.StatusText = "Empty";
    }
    if (state.Savestates == nullptr) {
        if (!prevRewindSnapshots.empty()) {
            state.RewindAtlasDirty = true;
        }
        state.RewindSelectedIndex = 0;
        state.RewindScrollPos = 0.0F;
        return;
    }
    std::unordered_set<std::string> dirFiles;
    bool haveDirListing = false;
#if !defined(_WIN32)
    if (!state.Savestates->Directory().empty()) {
        if (DIR* dir = ::opendir(state.Savestates->Directory().c_str())) {
            while (const dirent* ent = ::readdir(dir)) {
                const char* raw = ent->d_name;
                if (raw == nullptr || (raw[0] == '.' && (raw[1] == '\0' || (raw[1] == '.' && raw[2] == '\0')))) {
                    continue;
                }
                dirFiles.emplace(raw);
            }
            ::closedir(dir);
            haveDirListing = true;
        } else if (errno == ENOENT) {
            // Directory does not exist yet: all non-fixed slots are empty.
            haveDirListing = true;
        }
    }
#endif
    for (int i = 0; i < kSavestateSlotCount; ++i) {
        const bool usesFixedSlot = (i == 0 && !state.Savestates->FixedSlot().empty());
        if (haveDirListing && !usesFixedSlot &&
            !dirFiles.contains(std::string(kSavestateSlotFiles[static_cast<size_t>(i)]))) {
            continue;
        }
        const auto path = SavestateSlotPath(*state.Savestates, i);
        std::error_code ec;
        const bool exists = std::filesystem::is_regular_file(path, ec) && !ec;
        auto& slot = state.SavestateSlotInfos[static_cast<size_t>(i)];
        slot.Occupied = exists;
        if (exists) {
            std::error_code timeEc;
            const auto mtime = std::filesystem::last_write_time(path, timeEc);
            slot.StatusText = timeEc ? std::string("Saved") : FormatSavestateTimestamp(mtime);
        } else {
            slot.StatusText = "Empty";
        }
    }
    bool anyAutoFilePresent = !haveDirListing;
    if (haveDirListing) {
        for (int i = 0; i < kAutoSavestateMaxRingSlotCount; ++i) {
            if (dirFiles.contains(AutoSaveFileNameForRingIndex(i))) {
                anyAutoFilePresent = true;
                break;
            }
        }
    }
    if (anyAutoFilePresent) {
        // Chronological Rewind strip order: oldest on the left (0) -> newest on
        // the right (N - 1), matching Switch Online Rewind so Left scrubs back
        // in time and Right moves forward in time.
        const auto autoEntries = state.Savestates->ListAutoSavesNewestFirst(state.AutoSaveMaxKeep);
        state.RewindSnapshots.reserve(autoEntries.size());
        for (auto it = autoEntries.rbegin(); it != autoEntries.rend(); ++it) {
            const auto& entry = *it;
            if (!entry.Occupied) continue;
            State::AutoSavestateSlotInfo info;
            info.Occupied = true;
            info.RingIndex = entry.RingIndex;
            info.FilePath = entry.Path;
            info.ThumbnailPath = entry.ThumbnailPath;
            info.HasThumbnail = entry.HasThumbnail;
            info.StatusText = FormatAutoSavestateTimestamp(entry.Modified);
            state.RewindSnapshots.push_back(std::move(info));
        }
    }
    bool rewindChanged = (prevRewindSnapshots.size() != state.RewindSnapshots.size());
    if (!rewindChanged) {
        for (size_t i = 0U; i < state.RewindSnapshots.size(); ++i) {
            const auto& a = prevRewindSnapshots[i];
            const auto& b = state.RewindSnapshots[i];
            if (a.RingIndex != b.RingIndex || a.FilePath != b.FilePath ||
                a.ThumbnailPath != b.ThumbnailPath || a.HasThumbnail != b.HasThumbnail ||
                a.StatusText != b.StatusText) {
                rewindChanged = true;
                break;
            }
        }
    }
    if (rewindChanged) {
        state.RewindAtlasDirty = true;
    }
    if (state.RewindSnapshots.empty()) {
        state.RewindSelectedIndex = 0;
        state.RewindScrollPos = 0.0F;
    } else {
        const int newestIdx = DefaultRewindSelectedIndex(state.RewindSnapshots.size());
        if (!hadSnapshots || wasOnNewest) {
            state.RewindSelectedIndex = newestIdx;
            state.RewindScrollPos = static_cast<float>(newestIdx);
        } else {
            state.RewindSelectedIndex = std::clamp(state.RewindSelectedIndex, 0, newestIdx);
            state.RewindScrollPos =
                std::clamp(state.RewindScrollPos, 0.0F, static_cast<float>(newestIdx));
        }
    }
}

void RefreshSavestateSlotCacheIfNeeded(State& state) {
    if (ShouldRefreshSavestateSlotsNow(state.TheMenu.Open(), IsOnSavestatesCategory(state),
                                       state.SavestateSlotsDirty.load(std::memory_order_acquire))) {
        RefreshSavestateSlotCache(state);
    }
}

void PersistAutoSaveIntervalSeconds(State& state, int seconds, bool writeConfig = true) {
    const int clamped = ClampAutoSaveIntervalSeconds(seconds);
    state.AutoSaveIntervalSeconds = clamped;
    if (clamped <= 0) {
        Sm3dlNativeGame::ReleaseAutoSavestateResources();
    }
    const int presetIdx = AutoSaveIntervalPresetIndex(clamped);
    (void)state.TheMenu.SyncRowValue("autosave_interval_sec", presetIdx >= 0 ? presetIdx : 1);
    if (writeConfig && !state.ConfigDirectory.empty()) {
        WriteSettingFile(state.ConfigDirectory + "autosave_interval_sec",
                         clamped > 0 ? std::optional<std::string>(std::to_string(clamped)) : std::nullopt);
        // Remove legacy minute file so seconds preference always takes authority.
        WriteSettingFile(state.ConfigDirectory + "autosave_interval_min", std::nullopt);
    }
    state.LogLines.push_back("autosave_interval_sec=" + std::to_string(clamped));
}

void BumpLiveDisplayRevision(State& state) noexcept {
    state.LiveDisplayRevision.fetch_add(1U, std::memory_order_release);
}

void QueueInteractiveSavestatePath(State& state, SavestateRequestKind kind,
                                   const std::filesystem::path& path,
                                   std::string logTag,
                                   bool fromMenu = true) {
    if (state.Savestates == nullptr || path.empty()) return;
    const bool hotCacheLoad =
        kind == SavestateRequestKind::Load && Sm3dlNativeGame::HasHotSavestateCache(path);
    if (hotCacheLoad) {
        state.PendingSavestateRequest = SavestateRequest{kind, false, path};
        state.PendingSavestateFrames = 1;
        state.SavestateBannerShown.store(false, std::memory_order_release);
    } else {
        SetStatusToast(state,
                       kind == SavestateRequestKind::Save ? "Saving state..." : "Loading state...",
                       10.0F);
        state.PendingSavestateRequest = SavestateRequest{kind, false, path};
        state.PendingSavestateFrames = 2;
        state.SavestateBannerShown.store(true, std::memory_order_release);
    }
    if (fromMenu) {
        state.TheMenu.SetOpen(false);
        state.CloseWaitButtonRelease = true;
        ReleaseRewindAtlas(state);
    }
    state.LogLines.push_back(std::move(logTag));
}

void QueueInteractiveSavestate(State& state, SavestateRequestKind kind, int slotIndex,
                               bool fromMenu = true) {
    if (state.Savestates == nullptr) return;
    const int slot = std::clamp(slotIndex, 0, kSavestateSlotCount - 1);
    const auto path = SavestateSlotPath(*state.Savestates, slot);
    QueueInteractiveSavestatePath(
        state, kind, path,
        std::string(kind == SavestateRequestKind::Save ? "savestate_save=slot_"
                                                       : "savestate_load=slot_") +
            std::to_string(slot),
        fromMenu);
}

bool CopySavestateToManualSlot(State& state, int sourceAutoIdx, int targetSlot) {
    const bool fromAuto = (sourceAutoIdx >= 0 &&
                           static_cast<size_t>(sourceAutoIdx) < state.RewindSnapshots.size());
    const int minTarget = fromAuto ? 0 : 1;
    if (state.Savestates == nullptr || targetSlot < minTarget || targetSlot >= kSavestateSlotCount) {
        return false;
    }
    (void)Sm3dlNativeGame::JoinPendingAsyncSavestate();
    const auto srcPath = fromAuto
                             ? state.RewindSnapshots[static_cast<size_t>(sourceAutoIdx)].FilePath
                             : SavestateSlotPath(*state.Savestates, 0);
    const auto dstPath = SavestateSlotPath(*state.Savestates, targetSlot);
    std::error_code ec;
    if (srcPath.empty() || !std::filesystem::is_regular_file(srcPath, ec) || ec) {
        SetStatusToast(state, fromAuto ? "Auto slot is empty" : "Quick slot is empty", 2.4F);
        return false;
    }
    std::string copyErr;
    if (!SavestateLibrary::CopySavestateFileAtomically(srcPath, dstPath, &copyErr)) {
        SetStatusToast(state,
                       fromAuto ? "Could not copy Auto save" : "Could not copy Quick save",
                       2.6F);
        return false;
    }
    Sm3dlNativeGame::ClearHotSavestateCache();
    RefreshSavestateSlotCache(state);
    StarboardCtr::HdRumble::TriggerPreset(
        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.85F, 0.85F, true);
    const char* dstLabel = kSavestateSlotLabels[static_cast<size_t>(targetSlot)];
    if (fromAuto) {
        SetStatusToast(state, std::string("Copied snapshot to ") + dstLabel, 2.6F);
        state.LogLines.push_back("savestate_copy_rewind_" + std::to_string(sourceAutoIdx) +
                                 "=slot_" + std::to_string(targetSlot));
    } else {
        SetStatusToast(state, std::string("Copied Quick to ") + dstLabel, 2.6F);
        state.LogLines.push_back("savestate_copy_quick=slot_" + std::to_string(targetSlot));
    }
    return true;
}

void SyncControlRowsFromRuntime(State& state) {
    if (state.ControlConfig == nullptr) return;
    const auto cfg = state.ControlConfig->Snapshot().Config;
    (void)state.TheMenu.SyncRowValue(
        "left_stick_deadzone", DeadzoneIndexForPercent(cfg.MovementStickDeadZonePercent));
    (void)state.TheMenu.SyncRowValue(
        "right_stick_deadzone", DeadzoneIndexForPercent(cfg.LookStickDeadZonePercent));
}

bool ApplyControlConfig(State& state, const NativeControlConfig& cfg, const char* context) {
    if (state.ControlConfig == nullptr) return false;
    std::string err;
    if (state.ControlConfig->Persistent()) {
        if (state.ControlConfig->Apply(cfg, &err)) {
            return true;
        }
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU %s save failed: %s\n", context, err.c_str());
        return state.ControlConfig->Preview(cfg, nullptr);
    }
    return state.ControlConfig->Preview(cfg, nullptr);
}

void SetButtonMapFeedback(State& state, std::string message, bool showCornerToast = true) {
    state.ButtonMapFeedbackText = message;
    state.ButtonMapFeedbackExpiresAt =
        std::chrono::steady_clock::now() +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<float>(kButtonMapFeedbackDurationSeconds));
    if (showCornerToast && !state.TheMenu.Open() && !message.empty()) {
        SetStatusToast(state, std::move(message), 2.4F);
    }
}

void CommitCapturedGamepadButton(State& state, NativeGamepadButton captured) {
    if (state.ControlConfig == nullptr || captured == NativeGamepadButton::None) return;
    size_t targetIdx = kButtonMapEntryCount;
    for (size_t i = 0U; i < kButtonMapEntryCount; ++i) {
        if (kButtonMapEntries[i].Action == state.ButtonMapCaptureAction) {
            targetIdx = i;
            break;
        }
    }
    if (targetIdx >= kButtonMapEntryCount) return;

    auto cfg = state.ControlConfig->Snapshot().Config;
    auto mapped = ExtractMappedButtons(cfg);
    if (mapped[targetIdx] == captured) {
        SetButtonMapFeedback(state,
                             std::string(ButtonMapActionLabel(targetIdx)) + " already uses " +
                                 SwitchGamepadButtonLabel(captured),
                             false);
        return;
    }
    const auto swappedWith = RebindWithAutoSwap(mapped, targetIdx, captured, NativeGamepadButton::None);
    WriteMappedButtons(cfg, mapped);
    cfg.Profile = NativeControlProfile::Custom;
    (void)ApplyControlConfig(state, cfg, "button_mapping");
    if (const auto detected = DetectActiveButtonMappingPreset(cfg); detected.has_value()) {
        state.ButtonMapPresetCursor = static_cast<int>(*detected);
    }
    StarboardCtr::HdRumble::TriggerPreset(
        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.75F, 0.75F, true);
    std::string feedback = std::string("Bound ") + ButtonMapActionLabel(targetIdx) + " -> " +
                           SwitchGamepadButtonLabel(captured);
    if (swappedWith.has_value() && *swappedWith < kButtonMapEntryCount) {
        feedback += std::string(" (swapped with ") + ButtonMapActionLabel(*swappedWith) + ")";
    }
    SetButtonMapFeedback(state, std::move(feedback));
    state.LogLines.push_back(
        std::string("button_map_") + NativeControlActionName(state.ButtonMapCaptureAction) +
        "=" + NativeGamepadButtonName(captured));
}

void ApplyButtonMappingPreset(State& state, ButtonMappingPreset preset, bool showResetWord = false) {
    if (state.ControlConfig == nullptr) return;
    auto cfg = state.ControlConfig->Snapshot().Config;
    WriteMappedButtons(cfg, PresetGamepadButtons(preset));
    cfg.Profile = NativeControlProfile::Custom;
    (void)ApplyControlConfig(state, cfg, "button_mapping_preset");
    state.ButtonMapPresetCursor = static_cast<int>(preset);
    StarboardCtr::HdRumble::TriggerPreset(
        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.80F, 0.80F, true);
    const char* presetLabel = ButtonMappingPresetLabelForSlug(
        preset, StarboardCtr::GetTitleHooks().Identity.Slug);
    const std::string msg = showResetWord
                                ? std::string("Button mapping reset")
                                : (std::string("Preset: ") + presetLabel);
    SetButtonMapFeedback(state, msg);
    state.LogLines.push_back(
        showResetWord ? std::string("button_mapping=reset")
                      : (std::string("button_mapping_preset=") + presetLabel));
}

void ResetSingleButtonBinding(State& state, size_t entryIdx) {
    if (state.ControlConfig == nullptr || entryIdx >= kButtonMapEntryCount) return;
    const auto defaults = PresetGamepadButtons(DefaultTitleButtonMappingPreset());
    const NativeGamepadButton defBtn = defaults[entryIdx];
    auto cfg = state.ControlConfig->Snapshot().Config;
    auto mapped = ExtractMappedButtons(cfg);
    if (mapped[entryIdx] == defBtn) {
        SetButtonMapFeedback(state,
                             std::string(ButtonMapActionLabel(entryIdx)) + " is already default",
                             false);
        return;
    }
    const auto swappedWith = RebindWithAutoSwap(mapped, entryIdx, defBtn, NativeGamepadButton::None);
    WriteMappedButtons(cfg, mapped);
    cfg.Profile = NativeControlProfile::Custom;
    (void)ApplyControlConfig(state, cfg, "button_mapping_reset_one");
    if (const auto detected = DetectActiveButtonMappingPreset(cfg); detected.has_value()) {
        state.ButtonMapPresetCursor = static_cast<int>(*detected);
    }
    StarboardCtr::HdRumble::TriggerPreset(
        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.75F, 0.75F, true);
    std::string msg = std::string("Reset ") + ButtonMapActionLabel(entryIdx) + " -> " +
                      SwitchGamepadButtonLabel(defBtn);
    if (swappedWith.has_value() && *swappedWith < kButtonMapEntryCount) {
        msg += std::string(" (swapped with ") + ButtonMapActionLabel(*swappedWith) + ")";
    }
    SetButtonMapFeedback(state, std::move(msg));
    state.LogLines.push_back(
        std::string("button_map_reset=") + NativeControlActionName(kButtonMapEntries[entryIdx].Action));
}

std::string SingleJoyConMappingPath(const State& state) {
    return state.ConfigDirectory.empty()
               ? std::string{}
               : state.ConfigDirectory + StarboardCtr::kSingleJoyConMappingFileName;
}

// Reads the single Joy-Con profile at start-up and makes it active.
void LoadSingleJoyConMapping(State& state) {
    StarboardCtr::SingleJoyConMapping m{};
    (void)StarboardCtr::LoadSingleJoyConMappingFile(SingleJoyConMappingPath(state), m);
    state.SingleJoyConMap = m;
    StarboardCtr::SetActiveSingleJoyConMapping(m);
}

// One edit of the single Joy-Con list. Only the single Joy-Con profile and
// its own file change; the full controller's bindings are never touched.
void ApplySingleJoyConMapEdit(State& state, size_t slot, SingleJoyConMapEdit edit) {
    if (slot >= StarboardCtr::kSingleJoyConSlotCount || edit == SingleJoyConMapEdit::None) return;
    StarboardCtr::SingleJoyConMapping m = state.SingleJoyConMap;
    const StarboardCtr::SingleJoyConMapping before = m;
    size_t swapped = StarboardCtr::kSingleJoyConSlotCount;
    switch (edit) {
    case SingleJoyConMapEdit::Next: swapped = StarboardCtr::CycleSingleJoyConSlot(m, slot, 1); break;
    case SingleJoyConMapEdit::Previous: swapped = StarboardCtr::CycleSingleJoyConSlot(m, slot, -1); break;
    case SingleJoyConMapEdit::ResetSlot: swapped = StarboardCtr::ResetSingleJoyConSlot(m, slot); break;
    case SingleJoyConMapEdit::ResetAll: m = StarboardCtr::DefaultSingleJoyConMapping(); break;
    case SingleJoyConMapEdit::None: break;
    }
    if (m == before) {
        SetButtonMapFeedback(state,
                             edit == SingleJoyConMapEdit::ResetAll
                                 ? std::string("Single Joy-Con mapping is already default")
                                 : std::string(StarboardCtr::kSingleJoyConSlots[slot].Label) + " is already default",
                             false);
        return;
    }
    state.SingleJoyConMap = m;
    StarboardCtr::SetActiveSingleJoyConMapping(m);
    std::string err;
    const std::string path = SingleJoyConMappingPath(state);
    if (!path.empty() && !StarboardCtr::SaveSingleJoyConMappingFile(path, m, &err)) {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU single Joy-Con mapping save failed: %s\n", err.c_str());
    }
    StarboardCtr::HdRumble::TriggerPreset(
        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.75F, 0.75F, true);
    std::string feedback;
    if (edit == SingleJoyConMapEdit::ResetAll) {
        feedback = "Single Joy-Con mapping reset";
        state.LogLines.push_back("button_map_single_joycon=reset");
    } else {
        feedback = std::string(StarboardCtr::kSingleJoyConSlots[slot].Label) + " -> " +
                   StarboardCtr::SingleJoyConTargetLabel(m.Targets[slot]);
        if (swapped < StarboardCtr::kSingleJoyConSlotCount) {
            feedback += std::string(" (swapped with ") + StarboardCtr::kSingleJoyConSlots[swapped].Label + ")";
        }
        state.LogLines.push_back(std::string("button_map_single_joycon_") +
                                 StarboardCtr::kSingleJoyConSlots[slot].Key + "=" +
                                 StarboardCtr::SingleJoyConTargetLabel(m.Targets[slot]));
    }
    SetButtonMapFeedback(state, std::move(feedback));
}

void PollBindingCaptureState(State& state, bool completedOrCancelledHint) {
    if (!state.ButtonMapCapturing || state.ButtonMapPendingB) return;
    if (state.ControlConfig == nullptr) {
        state.ButtonMapCapturing = false;
        state.ButtonMapPendingB = false;
        state.ButtonMapWaitRelease = true;
        return;
    }
    using Phase = ThreeDsRecomp::Input::BindingCapturePhase;
    const auto snap = state.ControlConfig->BindingCaptureStatus();
    if (snap.Phase == Phase::Complete) {
        const NativeGamepadButton captured = snap.Binding.Gamepad;
        state.ControlConfig->CancelBindingCapture();
        if (captured == NativeGamepadButton::B) {
            // Disambiguate tap B (bind B) vs hold B (cancel capture).
            state.ButtonMapPendingB = true;
            state.ButtonMapPendingBHoldSec = 0.0;
            return;
        }
        if (captured != NativeGamepadButton::None) {
            CommitCapturedGamepadButton(state, captured);
        }
        state.ButtonMapCapturing = false;
        state.ButtonMapPendingB = false;
        state.ButtonMapWaitRelease = true;
        return;
    }
    if (snap.Phase == Phase::Cancelled || snap.Phase == Phase::Idle) {
        state.ButtonMapCapturing = false;
        state.ButtonMapPendingB = false;
        state.ButtonMapWaitRelease = true;
        return;
    }
    const float elapsed =
        std::chrono::duration<float>(std::chrono::steady_clock::now() - state.ButtonMapCaptureStartedAt).count();
    if (elapsed >= kButtonMapCaptureTimeoutSeconds || completedOrCancelledHint) {
        state.ControlConfig->CancelBindingCapture();
        state.ButtonMapCapturing = false;
        state.ButtonMapPendingB = false;
        state.ButtonMapWaitRelease = true;
        SetButtonMapFeedback(state, "Rebind cancelled", false);
    }
}

constexpr int kTexturePackWriteQuietFrames = 45;

void FlushPendingTexturePackFile(State& state) {
    if (!state.PendingTexturePackFile.has_value()) return;
    if (!state.ConfigDirectory.empty()) {
        WriteSettingFile(state.ConfigDirectory + "texture_packs", *state.PendingTexturePackFile);
    }
    state.PendingTexturePackFile.reset();
    state.PendingTexturePackFileFrames = 0;
    state.LogLines.push_back("texture_packs_written=1");
}

void TickPendingTexturePackFile(State& state) {
    if (!state.PendingTexturePackFile.has_value()) return;
    if (state.PendingTexturePackFileFrames > 0) --state.PendingTexturePackFileFrames;
    if (state.PendingTexturePackFileFrames == 0 || !state.TexPackOpen) FlushPendingTexturePackFile(state);
}

void SaveAndApplyTexturePackPreferences(State& state) {
    std::vector<Sm3dl::Renderer::AzaharTexturePackPreference> prefs;
    prefs.reserve(state.TexPackItems.size());
    std::string summary;
    for (size_t i = 0U; i < state.TexPackItems.size(); ++i) {
        const auto& item = state.TexPackItems[i];
        prefs.push_back({item.Id, item.Enabled});
        if (i > 0U) summary.push_back(',');
        summary.push_back(item.Enabled ? '+' : '-');
        summary += item.Id;
    }
    Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetPackPreferences(prefs);
    if (!state.ConfigDirectory.empty()) {
        const std::string serialized = Sm3dl::Renderer::SerializeTexturePackPreferences(prefs);
        state.PendingTexturePackFile = serialized.empty() ? std::nullopt : std::optional<std::string>(serialized);
        state.PendingTexturePackFileFrames = kTexturePackWriteQuietFrames;
    }
    BumpLiveDisplayRevision(state);
    StarboardCtr::HdRumble::TriggerPreset(
        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.75F, 0.75F, true);
    state.LogLines.push_back("texture_packs_updated=" + summary);
}

void ResetTexturePackPreferences(State& state, bool updateSubscreenState) {
    state.PendingTexturePackFile.reset();
    state.PendingTexturePackFileFrames = 0;
    if (!state.ConfigDirectory.empty()) {
        WriteSettingFile(state.ConfigDirectory + "texture_packs", std::nullopt);
    }
    Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetPackPreferences({});
    BumpLiveDisplayRevision(state);
    if (updateSubscreenState) {
        std::vector<std::pair<std::string, float>> prevToggleById;
        prevToggleById.reserve(state.TexPackItems.size());
        for (size_t i = 0U; i < state.TexPackItems.size(); ++i) {
            const float pos = (i < state.TexPackTogglePos.size())
                                  ? state.TexPackTogglePos[i]
                                  : (state.TexPackItems[i].Enabled ? 1.0F : 0.0F);
            prevToggleById.emplace_back(state.TexPackItems[i].Id, pos);
            state.TexPackItems[i].Enabled = true;
        }
        std::sort(state.TexPackItems.begin(), state.TexPackItems.end(),
                  [](const Sm3dl::Renderer::AzaharDiscoveredTexturePack& a,
                     const Sm3dl::Renderer::AzaharDiscoveredTexturePack& b) {
                      return a.Id < b.Id;
                  });
        state.TexPackTogglePos.resize(state.TexPackItems.size());
        for (size_t i = 0U; i < state.TexPackItems.size(); ++i) {
            float pos = 1.0F;
            for (const auto& kv : prevToggleById) {
                if (kv.first == state.TexPackItems[i].Id) {
                    pos = kv.second;
                    break;
                }
            }
            state.TexPackTogglePos[i] = pos;
        }
        state.TexPackSelected = 0;
        state.TexPackScroll = 0;
        state.TexPackGrabbed = false;
        state.TexPackPreGrabOrder.clear();
        StarboardCtr::HdRumble::TriggerPreset(
            StarboardCtr::HdRumblePreset::SettingsConfirm, 0.80F, 0.80F, true);
        SetStatusToast(state, "Texture packs reset", 2.4F);
        state.LogLines.push_back("texture_packs_updated=reset");
    }
}

void OpenTexturePacksScreen(State& state,
                            std::vector<Sm3dl::Renderer::AzaharDiscoveredTexturePack> packs) {
    state.TexPackItems = std::move(packs);
    state.TexPackTogglePos.resize(state.TexPackItems.size());
    for (size_t i = 0U; i < state.TexPackItems.size(); ++i) {
        state.TexPackTogglePos[i] = state.TexPackItems[i].Enabled ? 1.0F : 0.0F;
    }
    state.TexPackHdHudTogglePos = state.CodePatchHdHudEnabled ? 1.0F : 0.0F;
    state.TexPackSelected = 0;
    state.TexPackScroll = 0;
    state.TexPackOpen = true;
    state.TexPackWaitRelease = true;
    state.TexPackGrabbed = false;
    state.TexPackPreGrabSelected = 0;
    state.TexPackPreGrabOrder.clear();
    state.TexPackPrevA = true;
    state.TexPackPrevB = false;
    state.TexPackPrevX = false;
    state.TexPackPrevY = false;
    state.TexPackPrevL = false;
    state.TexPackPrevR = false;
    state.TexPackPrevLeft = false;
    state.TexPackPrevRight = false;
    state.TexPackMoveDir = 0;
    state.TexPackMoveSeconds = 0.0;
    state.TexPackMoveRepeats = 0;
    state.LogLines.push_back("texture_packs=open");
}

std::vector<ScriptStep> ParseScript(const std::string& text) {
    std::vector<ScriptStep> steps;
    std::stringstream in(text);
    std::string item;
    while (std::getline(in, item, ',')) {
        const size_t colon = item.find(':');
        if (colon == std::string::npos) continue;
        ScriptStep step;
        step.Frame = std::strtoull(item.substr(0, colon).c_str(), nullptr, 10);
        step.Action = item.substr(colon + 1);
        while (!step.Action.empty() && (step.Action.back() == '\n' || step.Action.back() == '\r' ||
                                        step.Action.back() == ' ')) {
            step.Action.pop_back();
        }
        steps.push_back(step);
    }
    std::stable_sort(steps.begin(), steps.end(),
                     [](const ScriptStep& a, const ScriptStep& b) { return a.Frame < b.Frame; });
    return steps;
}

std::vector<Value> BuildMiiRowValues(int* outCurrent) {
    std::vector<Value> values;
    const auto entries = StarboardCtr::MiiBridge::Entries();
    if (entries.empty()) {
        values.push_back({"Default", std::nullopt, 0U});
        if (outCurrent != nullptr) *outCurrent = 0;
        return values;
    }
    values.reserve(entries.size());
    for (const auto& entry : entries) {
        std::string label = entry.DisplayName;
        if (label.size() > 14U) {
            label.resize(13U);
            label.push_back('.');
        }
        values.push_back({std::move(label), entry.StableId, 0U});
    }
    const size_t active = StarboardCtr::MiiBridge::ActiveIndex();
    if (outCurrent != nullptr) {
        *outCurrent = active < values.size() ? static_cast<int>(active) : 0;
    }
    return values;
}

std::vector<Row> MakeRows() {
    std::vector<Row> rows;
    {
        // Show FPS corner overlay: Off / Bottom left / Bottom right.
        // Backwards compatible with legacy config/fps_counter ("1" or empty = Bottom left,
        // "0" or absent = Off, "2" or "right" = Bottom right).
        Row row;
        row.Key = row.File = "fps_counter";
        row.Label = "FPS counter";
        row.When = Applies::Now;
        row.Values = {
            {"Off", std::nullopt, 0U},
            {"Bottom left", std::string("1"), 0U},
            {"Bottom right", std::string("2"), 0U},
        };
        const auto text = ReadSetting("fps_counter", "SM3DL_FPS_COUNTER");
        int value = 0;
        if (text.has_value()) {
            std::string trimmed = *text;
            while (!trimmed.empty() &&
                   (trimmed.back() == '\r' || trimmed.back() == '\n' || trimmed.back() == ' ')) {
                trimmed.pop_back();
            }
            if (trimmed.empty()) {
                value = 1;
            } else {
                const char c = trimmed[0];
                if (c == '0' || trimmed == "off" || trimmed == "OFF") {
                    value = 0;
                } else if (c == '2' || c == 'r' || c == 'R' || trimmed == "br" || trimmed == "BR") {
                    value = 2;
                } else {
                    value = 1;
                }
            }
        }
        row.Configured = row.Current = value;
        rows.push_back(std::move(row));
    }
    {
        // A file starting with 0 is off too (a staged file can turn off one
        // the menu wrote before the row was taken out of the list).
        const auto text = ReadSetting("gpu_time_overlay", "SM3DL_GPU_TIME_OVERLAY");
        rows.push_back(OnOff("gpu_time_overlay", "Show GPU time", Applies::Now,
                             text.has_value() && (text->empty() || (*text)[0] != '0'), 0U));
    }
    {
        // On by default: no file = on, 0 = off.
        const auto text = ReadSetting("button_hints", "SM3DL_BUTTON_HINTS");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("button_hints", "Button hints", Applies::Now, on, 0U, std::string("0")));
    }
    {
        // Unified Anti-aliasing row (Default / Off / FXAA / SMAA 1x / 2x MSAA / 4x MSAA),
        // backed by config/fxaa + config/deko3d_msaa for 100% backwards compatibility.
        // Live mode switches propagate directly via SetLiveDeko3dPostAaModeOverride
        // and SetLiveDeko3dMsaaModeOverride, while CycleState keeps Ab::kFxaa in sync.
        {
            const auto& titleHooks = StarboardCtr::GetTitleHooks();
            const auto fxaaText = ReadSetting("fxaa", "SM3DL_FXAA");
            const auto msaaText = ReadSetting("deko3d_msaa", "SM3DL_DEKO3D_MSAA");
            const bool bootFxaaOn = ParseFxaaConfigEnabled(
                fxaaText.has_value() ? std::optional<std::string_view>(*fxaaText) : std::nullopt);
            const uint32_t msaaCycleBit = bootFxaaOn ? Ab::kFxaa : 0U;
            const bool dockedNow = Get().DockedMode;
            const int aaIdx = ParseAntiAliasingMenuIndex(
                fxaaText.has_value() ? std::optional<std::string_view>(*fxaaText) : std::nullopt,
                msaaText.has_value() ? std::optional<std::string_view>(*msaaText) : std::nullopt,
                titleHooks.DefaultDeko3dMsaa, dockedNow);

            Row aaRow;
            aaRow.Key = "fxaa";
            aaRow.File.clear(); // Persisted manually to config/fxaa + config/deko3d_msaa in Apply().
            aaRow.Label = "Anti-aliasing";
            aaRow.When = Applies::Now;
            aaRow.Values = {
                {"Default", std::string("default"), Ab::kFxaa},
                {"Off", std::string("0"), 0U},
                {"FXAA", std::string("1"), Ab::kFxaa},
                {"SMAA 1x", std::string("2"), 0U},
                {"2x MSAA", std::string("2"), msaaCycleBit},
                {"4x MSAA", std::string("4"), msaaCycleBit},
            };
            aaRow.Configured = aaRow.Current = aaIdx;
            aaRow.DefaultValue = 0;
            rows.push_back(std::move(aaRow));
        }

        // Independent 3D post effects under the HUD:
        // - Color grading (config/post_grade, default On): filmic tone/color grade only.
        // - Bloom (config/post_bloom, title default via !hooks.DefaultPostBloomOff).
        // - Ambient occlusion (config/post_ao, title default via !hooks.DefaultPostAoOff).
        // - Texture upscaling (config/gpu_scaleforce + config/gpu_scaleforce_2d + config/gpu_scaleforce_scale).
        // Note: config/ui_upscale and config/post_sharpen remain ON by default and
        // continue to honor manual config files on disk if present.
        const auto postGradeText = ReadSetting("post_grade", "SM3DL_POST_GRADE");
        const bool postGradeOn = !postGradeText.has_value() || postGradeText->empty() || (*postGradeText)[0] != '0';
        rows.push_back(OnOff("post_grade", "Color grading", Applies::Now, postGradeOn, Ab::kGrade, std::string("0")));

        const auto& hooks = StarboardCtr::GetTitleHooks();
        Row bloomRow = MakeRemasterPartRow("post_bloom", "Bloom",
                                           ReadSetting("post_bloom", "SM3DL_POST_BLOOM"),
                                           Ab::kBloom, !hooks.DefaultPostBloomOff);
        Row aoRow = MakeRemasterPartRow("post_ao", "Ambient occlusion",
                                        ReadSetting("post_ao", "SM3DL_POST_AO"),
                                        Ab::kAo, !hooks.DefaultPostAoOff);
        rows.push_back(std::move(bloomRow));
        rows.push_back(std::move(aoRow));

        {
            const auto sfText = ReadSetting("gpu_scaleforce", "SM3DL_GPU_SCALEFORCE");
            const auto sfScaleText = ReadSetting("gpu_scaleforce_scale", "SM3DL_GPU_SCALEFORCE_SCALE");
            rows.push_back(BuildTextureUpscalingRow(
                sfText.has_value() ? std::optional<std::string_view>(*sfText) : std::nullopt,
                sfScaleText.has_value() ? std::optional<std::string_view>(*sfScaleText) : std::nullopt,
                hooks.GpuScaleForceWorldTextures));
        }

        // Drill-down sub-page link rows (Display > Graphics, Display > HUD,
        // Controls > Sticks) and universal zero-overhead console Display rows
        // (Brightness, Color profile, Screen size).
        rows.push_back(MakeSubPageLinkRow("subpage_graphics", "Graphics", "graphics"));
        rows.push_back(MakeSubPageLinkRow("subpage_hud", "HUD", "hud"));
        {
            const auto brightText = ReadSetting("display_brightness", "SM3DL_DISPLAY_BRIGHTNESS");
            rows.push_back(BuildDisplayBrightnessRow(
                brightText.has_value() ? std::optional<std::string_view>(*brightText) : std::nullopt));
            const auto profileText = ReadSetting("color_profile", "SM3DL_COLOR_PROFILE");
            rows.push_back(BuildDisplayColorProfileRow(
                profileText.has_value() ? std::optional<std::string_view>(*profileText) : std::nullopt));
            const auto scaleText = ReadSetting("screen_scale", "SM3DL_SCREEN_SCALE");
            rows.push_back(BuildDisplayScreenScaleRow(
                scaleText.has_value() ? std::optional<std::string_view>(*scaleText) : std::nullopt));
        }
        Row sticksLink = MakeSubPageLinkRow("subpage_controls_tuning", "Sticks", "controls_tuning");
        sticksLink.Hidden = (Get().ControlConfig == nullptr);
        rows.push_back(std::move(sticksLink));

        // Determine Developer Options unlock state before building Developer rows
        // (persisted in config/dev_mode or pre-configured prerelease channel).
        {
            const auto devFile = ReadSetting("dev_mode", "SM3DL_DEV_MODE");
            bool devUnlocked = OnUnlessZero(devFile);
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
            const auto chanFile = ReadSetting("update_channel", nullptr);
            const std::string chanTrimmed = chanFile.has_value() ? TrimLine(*chanFile) : std::string{};
            const bool preConfigured = (chanTrimmed == "prerelease" || chanTrimmed == "pre-release" ||
                                        chanTrimmed == "beta" || chanTrimmed == "1");
            devUnlocked = devUnlocked || preConfigured;
#endif
            Get().DevModeUnlocked = devUnlocked;
        }

        // Performance tab: official Horizon OS handheld GPU & RAM clock
        // profiles (config/handheld_gpu + config/handheld_ram, with automatic
        // legacy config/apm_perf=0 -> 307/1331 migration) and live clock overlay.
        // Texture compression cache (`texcache`) lives in Developer Options
        // (hidden from regular players while remaining ON by default).
        {
            const auto gpuText = ReadSetting("handheld_gpu", "SM3DL_HANDHELD_GPU");
            const auto ramText = ReadSetting("handheld_ram", "SM3DL_HANDHELD_RAM");
            const auto legacyApm = ReadSetting("apm_perf", "SM3DL_APM_PERF");
            const auto gpuMode = Sm3dlNativeGame::ParseHandheldGpuMode(
                gpuText.has_value() ? std::optional<std::string_view>(*gpuText) : std::nullopt,
                legacyApm.has_value() ? std::optional<std::string_view>(*legacyApm) : std::nullopt);
            const auto ramMode = Sm3dlNativeGame::ParseHandheldRamMode(
                ramText.has_value() ? std::optional<std::string_view>(*ramText) : std::nullopt,
                legacyApm.has_value() ? std::optional<std::string_view>(*legacyApm) : std::nullopt,
                gpuText.has_value());

            Row gpuRow;
            gpuRow.Key = gpuRow.File = "handheld_gpu";
            gpuRow.Label = "Handheld GPU";
            gpuRow.When = Applies::Now;
            gpuRow.Values = {
                {"Auto", std::string("auto"), 0U},
                {"307 MHz", std::string("307"), 0U},
                {"384 MHz", std::string("384"), 0U},
                {"460 MHz", std::string("460"), 0U},
            };
            gpuRow.Configured = gpuRow.Current = static_cast<int>(gpuMode);
            gpuRow.DefaultValue = 0;
            rows.push_back(std::move(gpuRow));

            Row ramRow;
            ramRow.Key = ramRow.File = "handheld_ram";
            ramRow.Label = "Handheld RAM";
            ramRow.When = Applies::Now;
            ramRow.Values = {
                {"Auto", std::string("auto"), 0U},
                {"1331 MHz", std::string("1331"), 0U},
                {"1600 MHz", std::string("1600"), 0U},
            };
            ramRow.Configured = ramRow.Current = static_cast<int>(ramMode);
            ramRow.DefaultValue = 0;
            rows.push_back(std::move(ramRow));

            const auto texCacheText = ReadSetting("texcache", "SM3DL_TEXCACHE");
            const bool texCacheOn =
                !texCacheText.has_value() || texCacheText->empty() || (*texCacheText)[0] != '0';
            Row texCacheRow =
                OnOff("texcache", "Texture compression cache", Applies::Now, texCacheOn, 0U, std::string("0"));
            texCacheRow.Values[1].FileText = std::nullopt;
            texCacheRow.Hidden = !Get().DevModeUnlocked;
            rows.push_back(std::move(texCacheRow));

            const auto clockOverlayText = ReadSetting("clock_overlay", "SM3DL_CLOCK_OVERLAY");
            const bool clockOverlayOn =
                clockOverlayText.has_value() &&
                (clockOverlayText->empty() || (*clockOverlayText)[0] != '0');
            rows.push_back(OnOff("clock_overlay", "Show clock speeds", Applies::Now, clockOverlayOn, 0U));
        }
    }
    {
        // Unified HD texture packs selector (Off / Half / Full; default Full).
        // Persisted cleanly to config/hd_textures ("0" when Off, deleted when On)
        // and config/hd_texture_scale ("half" when Half, deleted when Full) for
        // 100% backwards compatibility with existing user configs on disk.
        Row row;
        row.Key = "hd_textures";
        row.File.clear(); // Persisted manually in Apply().
        row.Label = "HD textures";
        row.When = Applies::Now;
        row.Values = {
            {"Off", std::string("0"), 0U},
            {"Half", std::string("half"), Ab::kHdTextures},
            {"Full", std::nullopt, Ab::kHdTextures},
        };
        const auto hdText = ReadSetting("hd_textures", "SM3DL_HD_TEXTURES");
        const auto scaleText = ReadSetting("hd_texture_scale", "SM3DL_HD_TEXTURE_SCALE");
        const int mode = ParseHdTexturePackMode(
            hdText.has_value() ? std::optional<std::string_view>(*hdText) : std::nullopt,
            scaleText.has_value() ? std::optional<std::string_view>(*scaleText) : std::nullopt);
        row.Configured = row.Current = mode;
        row.DefaultValue = 2;
        rows.push_back(std::move(row));
    }
    {
        // In-game PICA distance fog strength slider (Off / 10%..100% in 10%
        // steps; 100% default with no file; backward-compatible with legacy
        // "0"/"off"/"false" -> Off and "1"/"on"/"true" -> 100%).
        Row row;
        row.Key = row.File = "distance_fog";
        row.Label = "Distance fog";
        row.When = Applies::Now;
        row.IsSlider = true;
        row.Values = {
            {"Off", std::string("0"), 0U},   {"10%", std::string("10"), 0U},
            {"20%", std::string("20"), 0U},  {"30%", std::string("30"), 0U},
            {"40%", std::string("40"), 0U},  {"50%", std::string("50"), 0U},
            {"60%", std::string("60"), 0U},  {"70%", std::string("70"), 0U},
            {"80%", std::string("80"), 0U},  {"90%", std::string("90"), 0U},
            {"100%", std::nullopt, 0U},
        };
        const auto text = ReadSetting("distance_fog", "SM3DL_DISTANCE_FOG");
        int value = 10;
        if (text.has_value() && !text->empty()) {
            if (IsExplicitOff(text)) {
                value = 0;
            } else {
                char* end = nullptr;
                const long parsed = std::strtol(text->c_str(), &end, 10);
                if (end != text->c_str()) {
                    // Legacy "1" (On) maps to 100%; percentage values 2..100
                    // round to the nearest 10% slider step.
                    if (parsed == 1L) {
                        value = 10;
                    } else {
                        const long clamped = std::clamp<long>(parsed, 0L, 100L);
                        value = static_cast<int>((clamped + 5L) / 10L);
                    }
                }
            }
        }
        row.Configured = row.Current = value;
        row.DefaultValue = 10;
        rows.push_back(std::move(row));
    }
    {
        // Show in-game HUD during gameplay (default On; persisted via
        // backwards-compatible config/hide_hud where absent = On, "1" = Off).
        const auto text = ReadSetting("hide_hud", "SM3DL_HIDE_HUD");
        const bool hideConfigured = text.has_value() && !IsExplicitOff(text);
        Row row;
        row.Key = row.File = "hide_hud";
        row.Label = "Show HUD";
        row.When = Applies::Now;
        row.Values = {{"off", std::string("1"), 0U}, {"on", std::nullopt, 0U}};
        row.Configured = row.Current = hideConfigured ? 0 : 1;
        row.DefaultValue = 1;
        row.Resettable = true;
        rows.push_back(std::move(row));
    }
    {
        // Stick deadzones (0%..40% in 1% steps, default 0%) and interactive
        // controller button mapping (backed by NativeControlConfigRuntime and
        // persisted in sm3dl_controls.json).
        const auto& ctrl = Get().ControlConfig;
        const NativeControlConfig defaultCfg{};
        const NativeControlConfig cfg =
            ctrl != nullptr ? ctrl->Snapshot().Config : defaultCfg;
        rows.push_back(BuildDeadzoneSliderRow("left_stick_deadzone", "Left stick deadzone",
                                              cfg.MovementStickDeadZonePercent, ctrl == nullptr));
        rows.push_back(BuildDeadzoneSliderRow("right_stick_deadzone", "Right stick deadzone",
                                              cfg.LookStickDeadZonePercent, ctrl == nullptr));
        Row mapRow;
        mapRow.Key = "button_mapping";
        mapRow.File.clear();
        mapRow.Label = "Button mapping";
        mapRow.When = Applies::Now;
        mapRow.Hidden = (ctrl == nullptr);
        mapRow.Values = {{"Open", std::nullopt, 0U}};
        mapRow.Resettable = false;
        rows.push_back(std::move(mapRow));
    }
    {
        // Configurable shortcut combo to open/close the Settings menu (persisted
        // in config/menu_combo; default L3 + R3).
        Row row;
        row.Key = row.File = "menu_combo";
        row.Label = "Menu shortcut";
        row.When = Applies::Now;
        row.Values = {
            {ShortcutComboLabel(ShortcutCombo::L3R3), ShortcutComboFileText(ShortcutCombo::L3R3), 0U},
            {ShortcutComboLabel(ShortcutCombo::LRPlus), ShortcutComboFileText(ShortcutCombo::LRPlus), 0U},
            {ShortcutComboLabel(ShortcutCombo::LRMinus), ShortcutComboFileText(ShortcutCombo::LRMinus), 0U},
            {ShortcutComboLabel(ShortcutCombo::ZlZrMinus), ShortcutComboFileText(ShortcutCombo::ZlZrMinus), 0U},
        };
        const auto text = ReadSetting("menu_combo", "SM3DL_MENU_COMBO");
        const ShortcutCombo combo =
            text.has_value() ? ParseShortcutCombo(*text) : ShortcutCombo::L3R3;
        row.Configured = row.Current = static_cast<int>(combo);
        row.DefaultValue = 0;
        rows.push_back(std::move(row));
    }
    {
        // Dedicated Save states tab:
        //  - Manual sub-view: 5 direct slot rows (Quick, Slot 1..4) + Quick slot shortcuts.
        //  - Rewind sub-view: horizontal Rewind snapshot filmstrip + Auto-save interval + Snapshots kept.
        const bool hasSavestates = Get().Savestates != nullptr;
        for (int s = 0; s < kSavestateSlotCount; ++s) {
            Row slotRow;
            slotRow.Key = kSavestateSlotKeys[static_cast<size_t>(s)];
            slotRow.File.clear();
            slotRow.Label = kSavestateSlotLabels[static_cast<size_t>(s)];
            slotRow.When = Applies::Now;
            slotRow.Hidden = !hasSavestates;
            slotRow.Values = {{"Empty", std::nullopt, 0U}};
            slotRow.Resettable = false;
            rows.push_back(std::move(slotRow));
        }
        {
            Row stripRow;
            stripRow.Key = "savestate_rewind_strip";
            stripRow.File.clear();
            stripRow.Label = "Rewind";
            stripRow.When = Applies::Now;
            stripRow.Hidden = !hasSavestates;
            stripRow.Values = {{"", std::nullopt, 0U}};
            stripRow.Resettable = false;
            rows.push_back(std::move(stripRow));
        }
        {
            Row intervalRow;
            intervalRow.Key = "autosave_interval_sec";
            intervalRow.File.clear(); // Persisted via PersistAutoSaveIntervalSeconds (removes legacy min file).
            intervalRow.Label = "Auto-save interval";
            intervalRow.When = Applies::Now;
            intervalRow.Hidden = !hasSavestates;
            intervalRow.Values.reserve(kAutoSaveIntervalPresetsSec.size());
            for (const int sec : kAutoSaveIntervalPresetsSec) {
                intervalRow.Values.push_back(Value{
                    FormatAutoSaveIntervalShort(sec),
                    sec > 0 ? std::optional<std::string>(std::to_string(sec)) : std::nullopt,
                    0U,
                });
            }
            const auto secText = ReadSetting("autosave_interval_sec", "SM3DL_AUTOSAVE_INTERVAL_SEC");
            const auto minText = ReadSetting("autosave_interval_min", "SM3DL_AUTOSAVE_INTERVAL_MIN");
            const int sec = ParseAutoSaveIntervalSeconds(
                secText.has_value() ? std::optional<std::string_view>(*secText) : std::nullopt,
                minText.has_value() ? std::optional<std::string_view>(*minText) : std::nullopt);
            Get().AutoSaveIntervalSeconds = sec;
            const int presetIdx = AutoSaveIntervalPresetIndex(sec);
            intervalRow.Configured = intervalRow.Current = (presetIdx >= 0 ? presetIdx : 1);
            intervalRow.DefaultValue = 0;
            intervalRow.Resettable = true;
            rows.push_back(std::move(intervalRow));
        }
        {
            Row keepRow;
            keepRow.Key = keepRow.File = "autosave_max_keep";
            keepRow.Label = "Snapshots kept";
            keepRow.When = Applies::Now;
            keepRow.Hidden = !hasSavestates;
            keepRow.Values = {
                {"3", std::string("3"), 0U},
                {"5", std::string("5"), 0U},
                {"10", std::nullopt, 0U},
                {"15", std::string("15"), 0U},
                {"20", std::string("20"), 0U},
            };
            const auto keepText = ReadSetting("autosave_max_keep", "SM3DL_AUTOSAVE_MAX_KEEP");
            const int keep = ParseAutoSaveMaxKeep(
                keepText.has_value() ? std::optional<std::string_view>(*keepText) : std::nullopt);
            Get().AutoSaveMaxKeep = keep;
            keepRow.Configured = keepRow.Current = AutoSaveMaxKeepChoiceIndex(keep);
            keepRow.DefaultValue = AutoSaveMaxKeepChoiceIndex(kDefaultAutoSaveMaxKeep);
            keepRow.Resettable = true;
            rows.push_back(std::move(keepRow));
        }
        {
            Row toastRow;
            toastRow.Key = toastRow.File = "autosave_toast";
            toastRow.Label = "Auto-save toast";
            toastRow.When = Applies::Now;
            toastRow.Hidden = !hasSavestates;
            toastRow.Values = {
                {"off", std::nullopt, 0U},
                {"on", std::string("1"), 0U},
            };
            const auto toastText = ReadSetting("autosave_toast", "SM3DL_AUTOSAVE_TOAST");
            const bool toastEnabled = ParseAutoSaveToastEnabled(
                toastText.has_value() ? std::optional<std::string_view>(*toastText) : std::nullopt);
            Get().AutoSaveToast = toastEnabled;
            toastRow.Configured = toastRow.Current = toastEnabled ? 1 : 0;
            toastRow.DefaultValue = 0;
            toastRow.Resettable = true;
            rows.push_back(std::move(toastRow));
        }
        Row shortcutsRow;
        shortcutsRow.Key = shortcutsRow.File = "savestate_shortcuts";
        shortcutsRow.Label = "Quick slot shortcuts";
        shortcutsRow.When = Applies::Now;
        shortcutsRow.Hidden = !hasSavestates;
        shortcutsRow.Values = {
            {"Off", std::nullopt, 0U},
            {"L3 + L / R", std::string("1"), 0U},
        };
        const auto text = ReadSetting("savestate_shortcuts", "SM3DL_SAVESTATE_SHORTCUTS");
        const bool enabled = text.has_value() && !text->empty() && !IsExplicitOff(text);
        shortcutsRow.Configured = shortcutsRow.Current = enabled ? 1 : 0;
        shortcutsRow.DefaultValue = 0;
        rows.push_back(std::move(shortcutsRow));
    }
    {
        // On by default: no file = on, 0 = off.
        const auto text = ReadSetting("motion_controls", "SM3DL_MOTION_CONTROLS");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("motion_controls", "Motion controls", Applies::Now, on, 0U, std::string("0")));
    }
    {
        // Course 3D camera distance: Close (1.15x) / Normal (1.0x, default) / Far (0.88x) / Very far (0.78x).
        // Keeps config file values (closer/wider/wide) backwards compatible with existing saves.
        Row row;
        row.Key = row.File = "camera_zoom";
        row.Label = "Camera distance";
        row.When = Applies::Now;
        row.Values = {
            {"Close", std::string("closer"), 0U},
            {"Normal", std::nullopt, 0U},
            {"Far", std::string("wider"), 0U},
            {"Very far", std::string("wide"), 0U},
        };
        const auto text = ReadSetting("camera_zoom", "SM3DL_CAMERA_ZOOM");
        int value = 1;
        if (text.has_value() && !text->empty()) {
            const char c = (*text)[0];
            if (c == 'c' || c == 'C' || c == '0') {
                value = 0;
            } else if (*text == "wider" || *text == "WIDER" || c == 'f' || c == 'F' || c == '2') {
                value = 2;
            } else if (*text == "wide" || *text == "WIDE" || c == 'v' || c == 'V' || c == '3') {
                value = 3;
            }
        }
        row.Configured = row.Current = value;
        row.DefaultValue = 1;
        rows.push_back(std::move(row));
    }
    {
        // Right-stick vertical camera tilt in courses (on by default; neutral when stick untouched).
        const auto text = ReadSetting("camera_pitch", "SM3DL_CAMERA_PITCH");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("camera_pitch", "Right-stick tilt", Applies::Now, on, 0U, std::string("0")));
    }
    {
        // Right-stick camera mirroring (on by default; config/rstick_camera=0 turns it off).
        const auto text = ReadSetting("rstick_camera", "SM3DL_RSTICK_CAMERA");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("rstick_camera", "Right-stick camera", Applies::Now, on, 0U, std::string("0")));
    }
    {
        // Invert right-stick camera axes: off / X / Y / both.
        Row row;
        row.Key = row.File = "invert_camera";
        row.Label = "Invert camera";
        row.When = Applies::Now;
        row.Values = {
            {"Off", std::nullopt, 0U},
            {"X", std::string("x"), 0U},
            {"Y", std::string("y"), 0U},
            {"Both", std::string("both"), 0U},
        };
        const auto text = ReadSetting("invert_camera", "SM3DL_INVERT_CAMERA");
        int value = 0;
        if (text.has_value() && !text->empty()) {
            const char c = (*text)[0];
            if (c == 'x' || c == 'X' || c == '1') value = 1;
            else if (c == 'y' || c == 'Y' || c == '2') value = 2;
            else if (c == 'b' || c == 'B' || c == '3') value = 3;
        }
        row.Configured = row.Current = value;
        row.DefaultValue = 0;
        rows.push_back(std::move(row));
    }
    {
        // Invert right-stick / first-person aim axes: off / X / Y / both
        // (independent of physical gyro; falls back to legacy invert_aim_x/y).
        Row row;
        row.Key = row.File = "invert_aim";
        row.Label = "Invert aim";
        row.When = Applies::Now;
        row.Values = {
            {"Off", std::nullopt, 0U},
            {"X", std::string("x"), 0U},
            {"Y", std::string("y"), 0U},
            {"Both", std::string("both"), 0U},
        };
        int value = 0;
        const auto text = ReadSetting("invert_aim", "SM3DL_INVERT_AIM");
        if (text.has_value() && !text->empty()) {
            const char c = (*text)[0];
            if (c == 'x' || c == 'X' || c == '1') value = 1;
            else if (c == 'y' || c == 'Y' || c == '2') value = 2;
            else if (c == 'b' || c == 'B' || c == '3') value = 3;
        } else {
            const auto textX = ReadSetting("invert_aim_x", "SM3DL_INVERT_AIM_X");
            const auto textY = ReadSetting("invert_aim_y", "SM3DL_INVERT_AIM_Y");
            const bool onX = textX.has_value() && !IsExplicitOff(textX);
            const bool onY = textY.has_value() && !IsExplicitOff(textY);
            if (onX && onY) value = 3;
            else if (onX) value = 1;
            else if (onY) value = 2;
        }
        row.Configured = row.Current = value;
        row.DefaultValue = 0;
        rows.push_back(std::move(row));
    }
    {
        // Six-axis gyroscope aiming sensitivity: low (0.65x) / normal (1.0x) / high (1.45x).
        Row row;
        row.Key = row.File = "gyro_sensitivity";
        row.Label = "Gyro sensitivity";
        row.When = Applies::Now;
        row.Values = {
            {"Low", std::string("low"), 0U},
            {"Normal", std::nullopt, 0U},
            {"High", std::string("high"), 0U},
        };
        const auto text = ReadSetting("gyro_sensitivity", "SM3DL_GYRO_SENSITIVITY");
        int value = 1;
        if (text.has_value() && !text->empty()) {
            const char c = (*text)[0];
            if (c == 'l' || c == 'L' || c == '0') value = 0;
            else if (c == 'h' || c == 'H' || c == '2') value = 2;
        }
        row.Configured = row.Current = value;
        row.DefaultValue = 1;
        rows.push_back(std::move(row));
    }
    {
        // Invert six-axis gyroscope axes: off / X / Y / both.
        Row row;
        row.Key = row.File = "invert_gyro";
        row.Label = "Invert gyro";
        row.When = Applies::Now;
        row.Values = {
            {"Off", std::nullopt, 0U},
            {"X", std::string("x"), 0U},
            {"Y", std::string("y"), 0U},
            {"Both", std::string("both"), 0U},
        };
        const auto text = ReadSetting("invert_gyro", "SM3DL_INVERT_GYRO");
        int value = 0;
        if (text.has_value() && !text->empty()) {
            const char c = (*text)[0];
            if (c == 'x' || c == 'X' || c == '1') value = 1;
            else if (c == 'y' || c == 'Y' || c == '2') value = 2;
            else if (c == 'b' || c == 'B' || c == '3') value = 3;
        }
        row.Configured = row.Current = value;
        rows.push_back(std::move(row));
    }
    {
        const auto& gw = Get().GatewayCheats;
        const auto& entries = gw.Entries();
        for (size_t idx = 0U; idx < entries.size(); ++idx) {
            const auto& entry = entries[idx];
            const std::string key = "gw_cheat_" + std::to_string(idx);
            Row row = OnOff(key.c_str(), entry.Name.c_str(), Applies::Now, entry.Enabled ? 1 : 0, 0U);
            row.File.clear(); // Persisted jointly in config/gateway_cheats.
            row.Category = "Cheats";
            if (entry.StaticCodePatch) {
                row.Description = "Requires ARM32 code patching (not supported yet)";
            } else if (!entry.Description.empty()) {
                row.Description = entry.Description;
            } else if (!gw.Discovery().SelectedFile.empty()) {
                row.Description = "Custom cheat from " + gw.Discovery().SelectedFile.filename().string();
            }
            rows.push_back(std::move(row));
        }
        if (entries.empty() && gw.Discovery().MismatchedTitleIdFiles > 0U &&
            !gw.Discovery().ExpectedTitleIdHex.empty()) {
            Row row;
            row.Key = "gw_cheat_mismatch";
            row.Label = "Custom cheats";
            row.When = Applies::Now;
            row.Category = "Cheats";
            row.Values = {{"Wrong region", std::nullopt, 0U}};
            row.Resettable = false;
            row.Description = "Expected " + gw.Discovery().ExpectedTitleIdHex + ".txt or cheats.txt in cheats/";
            rows.push_back(std::move(row));
        }
    }
    {
        // Nintendo Switch HD Rumble intensity (config/rumble: off / light / normal / strong;
        // default normal with no file).
        Row row;
        row.Key = row.File = "rumble";
        row.Label = "Rumble";
        row.When = Applies::Now;
        row.Values = {
            {"Off", std::string("0"), 0U},
            {"Light", std::string("light"), 0U},
            {"Normal", std::nullopt, 0U},
            {"Strong", std::string("strong"), 0U},
        };
        const auto text = ReadSetting("rumble", "SM3DL_RUMBLE");
        const auto strength = text.has_value()
                                  ? StarboardCtr::ParseRumbleStrength(*text)
                                  : StarboardCtr::RumbleStrength::Normal;
        row.Configured = row.Current = static_cast<int>(strength);
        row.DefaultValue = static_cast<int>(StarboardCtr::RumbleStrength::Normal);
        rows.push_back(std::move(row));
    }
    {
        // Corner-anchored HUD size multiplier, remembered separately for
        // handheld (config/hud_scale_handheld) and docked
        // (config/hud_scale_docked) with fallback to legacy config/hud_scale.
        auto& st = Get();
        const auto legacy = ReadSetting("hud_scale", "SM3DL_HUD_SCALE");
        const auto hhText = ReadSetting("hud_scale_handheld", "SM3DL_HUD_SCALE_HANDHELD");
        const auto dockedText = ReadSetting("hud_scale_docked", "SM3DL_HUD_SCALE_DOCKED");
        st.HudScaleHandheldIdx = static_cast<int>(
            hhText.has_value() ? ParseCtrHudScaleIndex(*hhText)
                               : (legacy.has_value() ? ParseCtrHudScaleIndex(*legacy)
                                                     : kCtrHudDefaultScaleIndex));
        st.HudScaleDockedIdx = static_cast<int>(
            dockedText.has_value() ? ParseCtrHudScaleIndex(*dockedText)
                                   : (legacy.has_value() ? ParseCtrHudScaleIndex(*legacy)
                                                         : kCtrHudDefaultScaleIndex));
        Row row;
        row.Key = "hud_scale";
        // Persisted manually in Apply() to hud_scale_docked or hud_scale_handheld.
        row.File.clear();
        row.Label = "HUD size";
        row.When = Applies::Now;
        row.Values = {
            {"Compact", std::string("compact"), 0U},
            {"Normal", std::nullopt, 0U},
            {"Large", std::string("large"), 0U},
            {"Extra large", std::string("xlarge"), 0U},
        };
        row.Configured = row.Current = st.DockedMode ? st.HudScaleDockedIdx : st.HudScaleHandheldIdx;
        row.DefaultValue = static_cast<int>(kCtrHudDefaultScaleIndex);
        rows.push_back(std::move(row));
    }
    {
        // Bottom screen layout for dual-screen titles with CenteredOverlay:
        // - Titles with native LowerHudRegions: "Map display" ("Modal only" / "Corner minimap").
        // - Other dual-screen titles: "Bottom screen" ("Overlay" / "Corner").
        // A title that draws a map of its own (a native overlay) and gives no
        // crop for the corner picture has no use for the row: the corner
        // picture would sit over that map. The layout stays at the default.
        const auto& hooks = StarboardCtr::GetTitleHooks();
        const auto styleProfile = hooks.SelectProfile != nullptr
                                      ? hooks.SelectProfile(std::nullopt)
                                      : SelectCtrTitleProfile(std::nullopt);
        const bool nativeHud = styleProfile.HasLowerHudRegions();
        const bool nativeMapOnly = hooks.NativeOverlay.Enabled() && !styleProfile.CornerMinimap.HasCrop();
        Row row;
        row.Key = row.File = "bottom_screen_style";
        row.Label = nativeHud ? "Map display" : "Bottom screen";
        row.When = Applies::Now;
        if (nativeHud) {
            row.Values = {{"Modal only", std::nullopt, 0U}, {"Corner minimap", std::string("corner"), 0U}};
        } else {
            row.Values = {{"Overlay", std::nullopt, 0U}, {"Corner", std::string("corner"), 0U}};
        }
        const auto text = ReadSetting("bottom_screen_style", "SM3DL_BOTTOM_SCREEN_STYLE");
        int value = 0;
        if (text.has_value() && !text->empty()) {
            const char c = (*text)[0];
            if (c == 'c' || c == 'C' || c == '1') {
                value = 1;
            }
        }
        row.Configured = row.Current = value;
        if (!nativeMapOnly) {
            rows.push_back(std::move(row));
        }
    }
    {
        // The fast pack is read when the file says so; the other pack is
        // read the first time the menu turns the mode (gfx_deko3d_shaders.cpp).
        const auto text = ReadSetting("shader_fast", "SM3DL_SHADER_FAST");
#if defined(__SWITCH__)
        // On by default since 2026-12-08: no file = on, 0 = off (as the fragment
        // emitter and the deko3d store read it).
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
#else
        const bool on = text.has_value() && !text->empty() && (*text)[0] == '1';
#endif
        Row row = OnOff("shader_fast", "Fast shaders", Applies::Now, on, Ab::kShader, std::string("0"));
#if !defined(__SWITCH__)
        row.DefaultValue = 0;
#endif
        rows.push_back(std::move(row));
    }
    rows.push_back(OnOff("sky_last", "Sky after solid ground", Applies::Now,
                         OnUnlessZero(ReadSetting("sky_last", "SM3DL_SKY_LAST")), Ab::kSkyLast));
    // Input latency (config/fps60_lead) is intentionally not exposed in Settings:
    // the runtime runs optimal low-latency half-step lead automatically while
    // continuing to parse legacy config/fps60_lead files safely in LeadConfiguredMode().
    {
        const auto text = ReadSetting("input_frame_delay", "SM3DL_INPUT_FRAME_DELAY");
#if defined(__SWITCH__)
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
#else
        const bool on = text.has_value() && !text->empty() && (*text)[0] == '1';
#endif
        Row row = OnOff("input_frame_delay", "Read input later", Applies::Now,
                        on, Ab::kFrameDelay, std::string("0"));
#if !defined(__SWITCH__)
        row.DefaultValue = 0;
#endif
        rows.push_back(std::move(row));
    }
    {
        // No file = auto since 2026-11-29 (the console keeps the pass where it
        // measures it faster): auto removes the file. The row sets the mode
        // itself (three values; the cycle bit only turns it around).
        Row row;
        row.Key = row.File = "depth_prepass";
        row.Label = "Depth-only pass first";
        row.When = Applies::Now;
        row.Values = {{"Auto", std::nullopt, 0U}, {"Off", std::string("0"), 0U}, {"On", std::string("1"), 0U}};
        row.Configured = row.Current = std::clamp(Sm3dlPicaConfiguredDepthPrepassMenuValue(), 0, 2);
        rows.push_back(std::move(row));
    }
    rows.push_back(OnOff("deko3d_alpha_zero_drop", "Skip see-through pixels", Applies::Now,
                         OnUnlessZero(ReadSetting("deko3d_alpha_zero_drop", "SM3DL_GL_ALPHA_ZERO_DROP")),
                         Ab::kAlphaZero));
    {
        Row row;
        row.Key = row.File = "interp_weak_pairs";
        row.Label = "In-between picture rule";
        row.When = Applies::Now;
        row.Values = {{"0 old", std::string("0"), 0U}, {"1 new", std::string("1"), 0U}, {"2 strict", std::string("2"), 0U}};
        row.Configured = row.Current = std::clamp(Sm3dlPicaVisualConfiguredWeakPairPolicy(), 0, 2);
        row.DefaultValue = 1;
        rows.push_back(std::move(row));
    }
    {
        const auto text = ReadSetting("interp_stencil", "SM3DL_INTERP_STENCIL");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("interp_stencil", "Blend shadows", Applies::Now, on, Ab::kStencil, std::string("0")));
    }
    rows.push_back(OnOff("interp_particles", "Blend matching particles", Applies::Now,
                         OnUnlessZero(ReadSetting("interp_particles", "SM3DL_INTERP_PARTICLES")),
                         Ab::kParticles));
    {
        // On by default since 2026-11-29 night: no file = on, 0 = off.
        const auto text = ReadSetting("interp_flat", "SM3DL_INTERP_FLAT");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("interp_flat", "Smooth menus and HUD", Applies::Now, on, Ab::kFlat, std::string("0")));
    }
    {
        // B37: the face fix (bone palettes of the in-between pictures blended
        // as whole turns). On unless its file starts with 0, as in
        // RigidMatrixBlendConfigured (built in since 2026-12-06).
        const auto text = ReadSetting("interp_rigid", "SM3DL_INTERP_RIGID");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        // "off" writes 0: with the file deleted the fix is on (the default), so the row
        // could not turn it off for the next start (2026-12-08 fix).
        rows.push_back(OnOff("interp_rigid", "Face fix when turning", Applies::Now, on, Ab::kRigid,
                             std::string("0")));
    }
    {
        // B42: the texture scroll of the in-between pictures unwrapped (the
        // World 6-1 waterfall). On unless its file starts with '0' (staged at
        // 0 until the owner compares the waterfall with it on and off).
        const auto text = ReadSetting("interp_tex_unwrap", "SM3DL_INTERP_TEX_UNWRAP");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("interp_tex_unwrap", "Waterfall fix", Applies::Now, on, Ab::kTexUnwrap,
                             std::string("0")));
    }
    {
        Row row;
        row.Key = row.File = "title_parallax";
        row.Label = "Title 3D parallax";
        row.When = Applies::NextStart;
        row.Values = {{"Off", std::nullopt, 0U},
                      {"Right stick", std::string("stick"), 0U},
                      {"Gentle sway", std::string("sway"), 0U}};
        const auto text = ReadSetting("title_parallax", "SM3DL_TITLE_PARALLAX");
        const auto cfg = text.has_value() ? ParseCtrTitleParallaxConfig(*text) : CtrTitleParallaxConfig{};
        row.Configured = row.Current = cfg.Mode == CtrTitleParallaxMode::RightStick ? 1
                                     : cfg.Mode == CtrTitleParallaxMode::Sway ? 2
                                                                              : 0;
        rows.push_back(std::move(row));
    }
    {
        Row row;
        row.Key = row.File = "single_screen_clip";
        row.Label = "Clip of lower-screen parts";
        row.When = Applies::Now;
        row.Values = {{"Off", std::string("0"), 0U},
                      {"On", std::nullopt, Ab::kClip},
                      {"Tight", std::string("2"), Ab::kClip | Ab::kTightClip}};
        const auto text = ReadSetting("single_screen_clip", "SM3DL_SINGLE_SCREEN_CLIP");
        int value = 1;
        if (text.has_value() && !text->empty()) value = (*text)[0] == '0' ? 0 : (*text)[0] == '2' ? 2 : 1;
        row.Configured = row.Current = value;
        row.DefaultValue = 1;
        rows.push_back(std::move(row));
    }
    {
        // On by default since 2026-11-29: no file = on, 0 = off.
        const auto text = ReadSetting("gx_hold_early", "SM3DL_GX_HOLD_EARLY");
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("gx_hold_early", "Short worker pause after wipes", Applies::Now, on, Ab::kGxHold,
                             std::string("0")));
    }
    rows.push_back(OnOff("deko3d_fb_compression", "Picture compression", Applies::Now,
                         OnUnlessZero(ReadSetting("deko3d_fb_compression", nullptr)), Ab::kFbCompression));
    // config/deko3d_early_submit (off): the scene goes to the GPU in parts
    // while the render thread records the rest, so the GPU starts a picture
    // several milliseconds sooner (gfx_deko3d_pica_plan.h). Listed: it is off
    // and has not run on a console.
    {
        // Read as the backend reads it (" 0" is off, "0abc" is on with the
        // default part size).
        const auto text = ReadSetting("deko3d_early_submit", nullptr);
        const bool on =
            Fast::Deko3d::ParseEarlySubmitDraws(text.has_value(), text.has_value() ? *text : std::string()) != 0U;
        rows.push_back(OnOff("deko3d_early_submit", "Send work to the GPU sooner", Applies::Now, on, Ab::kEarlySubmit));
    }
    {
        // Master, Music, and SFX output volumes (0..100 in 10% steps; 100% is
        // the default with no file). Music and SFX separate streamed BGM voices
        // from one-shot/looping sound effects directly in the DSP mixer.
        auto makeVolumeRow = [](const char* key, const char* label, const char* env) {
            Row row;
            row.Key = row.File = key;
            row.Label = label;
            row.When = Applies::Now;
            row.IsSlider = true;
            row.Values = {
                {"Off", std::string("0"), 0U},   {"10%", std::string("10"), 0U},
                {"20%", std::string("20"), 0U},  {"30%", std::string("30"), 0U},
                {"40%", std::string("40"), 0U},  {"50%", std::string("50"), 0U},
                {"60%", std::string("60"), 0U},  {"70%", std::string("70"), 0U},
                {"80%", std::string("80"), 0U},  {"90%", std::string("90"), 0U},
                {"100%", std::nullopt, 0U},
            };
            const auto text = ReadSetting(key, env);
            int value = 10;
            if (text.has_value() && !text->empty()) {
                char* end = nullptr;
                const long parsed = std::strtol(text->c_str(), &end, 10);
                if (end != text->c_str()) {
                    const long clamped = std::clamp<long>(parsed, 0L, 100L);
                    value = static_cast<int>((clamped + 5L) / 10L);
                }
            }
            row.Configured = row.Current = value;
            row.DefaultValue = 10;
            return row;
        };
        rows.push_back(makeVolumeRow("audio_volume", "Overall volume", "SM3DL_AUDIO_VOLUME"));
        rows.push_back(makeVolumeRow("audio_music_volume", "Music", "SM3DL_AUDIO_MUSIC_VOLUME"));
        rows.push_back(makeVolumeRow("audio_sfx_volume", "Sound effects", "SM3DL_AUDIO_SFX_VOLUME"));
    }
    {
        // config/audio_target_frames: frames the sound queue is held at
        // (48 kHz). Shorter (2880 frames = 60 ms) is the default on Switch;
        // normal (4800 frames = 100 ms) adds extra headroom for slow cards.
        Row row;
        row.Key = row.File = "audio_target_frames";
        row.Label = "Sound delay";
        row.When = Applies::Now;
        row.Values = {{"Normal", std::string("4800"), 0U}, {"Shorter", std::nullopt, 0U},
                      {"Shortest", std::string("1920"), 0U}};
        const auto text = ReadSetting("audio_target_frames", "SM3DL_AUDIO_TARGET_FRAMES");
        int value = 1;
        if (text.has_value()) {
            const long frames = std::strtol(text->c_str(), nullptr, 10);
            if (frames >= 512 && frames <= 2200) value = 2;
            else if (frames > 3600) value = 0;
            else value = 1;
        }
        row.Configured = row.Current = value;
        row.DefaultValue = 1;
        rows.push_back(std::move(row));
    }
    {
        // Frame rate target (60 FPS default when no file, 30 FPS writes "0").
        const auto text = ReadSetting("fps60", nullptr);
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        Row row;
        row.Key = row.File = "fps60";
        row.Label = "Frame rate";
        row.When = Applies::NextStart;
        row.Values = {{"30 FPS", std::string("0"), 0U}, {"60 FPS", std::nullopt, 0U}};
        row.Configured = row.Current = on ? 1 : 0;
        row.DefaultValue = 1;
        row.Resettable = true;
        rows.push_back(std::move(row));
    }
    // config/dynamic_resolution (off): the scene is drawn up to three steps
    // of 0.25 smaller while a pair of pictures runs over budget (World 3-2
    // docked: 16-18 ms of GPU per picture in the fourth run), and back at the
    // configured scale when it fits (sm3dl_native_dynamic_resolution.h). A
    // trade-off of sharpness for steady 60 pictures; an empty file means the
    // default lowest scale.
    // config/gl_etc2 (off): ETC1 textures uploaded compressed (ETC2) instead
    // of decoded to RGBA8 (deko3d and OpenGL): an eighth of the texture bytes
    // the GPU reads. Not judged on a console yet.
    rows.push_back(OnOff("gl_etc2", "Compressed textures", Applies::NextStart,
                         [] {
                             const auto text = ReadSetting("gl_etc2", "SM3DL_GL_ETC2");
                             return text.has_value() && !text->empty() && (*text)[0] == '1';
                         }(),
                         0U));
    {
        Row dynResRow = OnOff("dynamic_resolution", "Lower resolution when slow", Applies::NextStart,
                              ReadSetting("dynamic_resolution", "SM3DL_DYNAMIC_RESOLUTION").has_value(), 0U,
                              std::nullopt, std::string());
        dynResRow.Hidden = true;
        rows.push_back(std::move(dynResRow));
    }
    // config/interp_scale (off): an in-between picture that would not fit on
    // the GPU at full size is drawn at scale 3.75 (900 lines) instead of being
    // dropped (the step picture shown twice); the step pictures stay at the
    // configured scale. 3.75 lies between the handheld (3) and docked (4.5)
    // scales, so it only acts docked; on-demand mode (only when the full
    // in-between picture does not fit). In the owner's docked run9, World
    // 6-1's bridge with the big jumping fish dropped 30 of 75 in-between
    // pictures in one window. Read at start (sm3dl_native_interpolation_pacing.h).
    rows.push_back(OnOff("interp_scale", "Keep 60 when the GPU is busy", Applies::NextStart,
                         [] {
                             const auto text = ReadSetting("interp_scale", "SM3DL_INTERP_SCALE");
                             return text.has_value() && !text->empty() && (*text)[0] != '0';
                         }(),
                         0U, std::nullopt, std::string("3.75")));
    {
        const auto text = ReadSetting("ab_cycle", "SM3DL_AB_CYCLE");
        rows.push_back(OnOff("ab_cycle", "Comparison cycle", Applies::NextStart, text.has_value(), 0U,
                             std::nullopt, text.has_value() && !text->empty() ? *text : std::string("8")));
    }
    {
        // Multi-language selector (hidden on single-language dumps): Auto follows
        // Switch system language (or falls back to English/first available).
        const auto& available = Get().AvailableLanguages;
        if (available.size() > 1U) {
            Row row;
            row.Key = row.File = "language";
            row.Label = "Language";
            row.When = Applies::NextStart;
            row.Values.reserve(available.size() + 1U);
            row.Values.push_back({"Auto", std::nullopt, 0U});
            for (const auto& lang : available) {
                row.Values.push_back({lang.Label, lang.Code, 0U});
            }
            int current = 0;
            if (const auto text = ReadSetting("language", "SM3DL_LANGUAGE"); text.has_value()) {
                std::string trimmed = *text;
                while (!trimmed.empty() &&
                       (trimmed.back() == '\r' || trimmed.back() == '\n' ||
                        trimmed.back() == ' ' || trimmed.back() == '\t')) {
                    trimmed.pop_back();
                }
                size_t start = 0U;
                while (start < trimmed.size() && (trimmed[start] == ' ' || trimmed[start] == '\t')) {
                    ++start;
                }
                trimmed.erase(0U, start);
                for (size_t i = 0U; i < available.size(); ++i) {
                    if (available[i].Code == trimmed) {
                        current = static_cast<int>(i + 1U);
                        break;
                    }
                }
            }
            row.Configured = row.Current = current;
            rows.push_back(std::move(row));
        }
    }
    if (Get().CodePatchAvailable) {
        const auto text = ReadSetting("code_patch_enabled", "SM3DL_CODE_PATCH_ENABLED");
        const bool enabled = ParseCodePatchEnabledConfig(
            text.has_value() ? std::optional<std::string_view>(*text) : std::nullopt);
        rows.push_back(BuildCodePatchEnabledRow(
            Get().CodePatchLabel, Get().CodePatchActiveAtBoot, enabled));
        if (Get().CodePatchHdHudAvailable) {
            const auto hdHudText = ReadSetting("code_patch_hd_hud", "SM3DL_CODE_PATCH_HD_HUD");
            Get().CodePatchHdHudEnabled = ParseCodePatchEnabledConfig(
                hdHudText.has_value() ? std::optional<std::string_view>(*hdHudText) : std::nullopt);
        } else {
            Get().CodePatchHdHudEnabled = false;
        }
    } else {
        Get().CodePatchHdHudEnabled = false;
    }
    {
        Row row;
        row.Key = row.File = "mii";
        row.Label = "Active Mii";
        row.When = Applies::NextStart;
        int current = 0;
        row.Values = BuildMiiRowValues(&current);
        row.Configured = row.Current = current;
        rows.push_back(std::move(row));
    }
#if defined(__SWITCH__)
    {
        Row row;
        row.Key = "edit_miis";
        row.Label = "Switch Mii Editor";
        row.When = Applies::Now;
        row.Values = {{"Open", std::nullopt, 0U}};
        row.Resettable = false;
        rows.push_back(std::move(row));
    }
#endif
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    rows.push_back(MakeSubPageLinkRow("subpage_updates", "Updates", "updates"));
    {
        // Default on: checks GitHub Releases silently in the background on launch
        // and shows a small notification if a newer version is available.
        const auto text = ReadSetting("auto_update_check", nullptr);
        const bool on = !text.has_value() || text->empty() || (*text)[0] != '0';
        rows.push_back(OnOff("auto_update_check", "Auto-check on launch", Applies::NextStart,
                             on, 0U, std::string("0")));
    }
    {
        // config/update_channel: absent/stable = stable releases (/releases/latest/);
        // "prerelease" = rolling pre-release builds (/releases/download/prerelease/).
        // Pre-release option stays locked until unlocked via the 7-press Easter egg
        // (persisted in config/dev_mode) or pre-configured on SD.
        const auto chanFile = ReadSetting("update_channel", nullptr);
        const std::string chanTrimmed = chanFile.has_value() ? TrimLine(*chanFile) : std::string{};
        const bool preConfigured = (chanTrimmed == "prerelease" || chanTrimmed == "pre-release" ||
                                    chanTrimmed == "beta" || chanTrimmed == "1");
        const bool devUnlocked = Get().DevModeUnlocked;

        Row row;
        row.Key = row.File = "update_channel";
        row.Label = "Update channel";
        row.When = Applies::Now;
        if (devUnlocked) {
            row.Values = {{"Stable", std::nullopt, 0U}, {"Pre-release", std::string("prerelease"), 0U}};
            row.Configured = row.Current = preConfigured ? 1 : 0;
        } else {
            row.Values = {{"Stable", std::nullopt, 0U}};
            row.Configured = row.Current = 0;
        }
        row.DefaultValue = 0;
        row.Resettable = devUnlocked;
        rows.push_back(std::move(row));
    }
    {
        // Developer-only version switcher: hidden until dev_mode is unlocked.
        // Never persisted to disk so a test rollback never pins updates permanently.
        Row row;
        row.Key = "update_version";
        row.Label = "Version";
        row.When = Applies::Now;
        row.Hidden = !Get().DevModeUnlocked;
        row.Values = {{"Channel latest", std::nullopt, 0U}};
        row.Configured = row.Current = 0;
        row.Resettable = false;
        rows.push_back(std::move(row));
    }
    {
        Row row;
        row.Key = "check_updates";
        row.Label = "Check for updates";
        row.When = Applies::Now;
        row.Values = {{"Update", std::nullopt, 0U}};
        row.Resettable = false;
        rows.push_back(std::move(row));
    }
#endif
    rows.push_back(MakeRebuildShaderCacheRow());
    {
        Row row;
        row.Key = "reset_all_settings";
        row.File.clear();
        row.Label = "Reset all settings";
        row.When = Applies::Now;
        row.Values = {{"Reset", std::nullopt, 0U}};
        row.Resettable = false;
        rows.push_back(std::move(row));
    }
    // Categorised player-facing menu: Display, optional Appearance, Controls,
    // Camera, Audio, optional Cheats, Save states, System, plus any custom
    // per-title categories. Every remaining power-user/developer row sits under
    // Advanced (hidden unless config/settings_menu_all is present).
    const auto& titleHooks = StarboardCtr::GetTitleHooks();
    std::vector<TitleRowPlacement> titleRows =
        AppendTitleHookRows(rows, titleHooks, [](const char* file, const char* env) {
            return ReadSetting(file, env);
        });
    const auto profile = titleHooks.SelectProfile != nullptr
                             ? titleHooks.SelectProfile(std::nullopt)
                             : SelectCtrTitleProfile(std::nullopt);
    const auto& gw = Get().GatewayCheats;

    StandardPlacementProfile placeProfile{};
    placeProfile.Native60Hz = titleHooks.Native60Hz;
    placeProfile.SingleScreen = profile.SingleScreen;
    placeProfile.HasLowerHud = profile.HasLowerHudRegions();
    placeProfile.HasHudOverlay = profile.HasLowerHudRegions() || profile.HasUpperHudRegions();
    placeProfile.HasNativeOverlay = titleHooks.NativeOverlay.Enabled();
    placeProfile.HasCornerMinimapCrop = profile.CornerMinimap.HasCrop();
    placeProfile.BottomScreenCenteredOverlay = profile.BottomScreenCenteredOverlay;
    placeProfile.ShowDistanceFogSetting = titleHooks.ShowDistanceFogSetting;
    placeProfile.RightStickTurnsCamera = profile.RightStickTurnsCamera;
    placeProfile.RightStickPansCamera = profile.RightStickPansCamera;
    placeProfile.ShowMotionSettings = titleHooks.ShowMotionSettings;
    placeProfile.HasRumble = !titleHooks.DspHaptics.empty();
    placeProfile.ShowSystemMii = titleHooks.ShowMiiSettings && titleHooks.ShowSystemMiiSettings;
#if defined(__SWITCH__)
    placeProfile.HasSwitchMiiEditor = true;
#if defined(SM3DL_ENABLE_SWITCH_UPDATER)
    placeProfile.HasSwitchUpdater = true;
#endif
#endif
    placeProfile.HasMultiLanguage = Get().AvailableLanguages.size() > 1U;
    placeProfile.HasCodePatch = Get().CodePatchAvailable;
    placeProfile.GatewayCheatCount = gw.Entries().size();
    placeProfile.GatewayCheatMismatch = gw.Entries().empty() && gw.Discovery().MismatchedTitleIdFiles > 0U;

    const std::vector<RowPlacement> placements = BuildStandardRowPlacements(placeProfile, titleRows);
    const bool listAll = ReadSetting("settings_menu_all", "SM3DL_SETTINGS_MENU_ALL").has_value();
    Get().ListAllSettings = listAll;
    return ApplyRowPlacements(std::move(rows), placements, listAll);
}

// --- The game's fonts in ImGui's atlas -------------------------------------

struct PendingGlyph {
    int RectId = -1;
    uint32_t Width = 0;
    uint32_t Height = 0;
    std::vector<uint8_t> La;
};

// A glyph of another font scaled to `scale` (bilinear), for letters the
// first font lacks.
CtrFontGlyph Scaled(const CtrFontGlyph& glyph, float scale) {
    CtrFontGlyph out;
    out.Code = glyph.Code;
    out.Left = static_cast<int>(std::lround(glyph.Left * scale));
    out.Width = std::max<uint32_t>(1U, static_cast<uint32_t>(std::lround(glyph.Width * scale)));
    out.Height = std::max<uint32_t>(1U, static_cast<uint32_t>(std::lround(glyph.Height * scale)));
    out.Advance = static_cast<uint32_t>(std::lround(glyph.Advance * scale));
    out.La.assign(size_t{out.Width} * out.Height * 2U, 0U);
    // A glyph without pixels (a space: width 0) stays transparent; the
    // sampling below reads glyph.La and needs at least one pixel.
    if (glyph.Width == 0U || glyph.Height == 0U || glyph.La.size() < size_t{glyph.Width} * glyph.Height * 2U) {
        return out;
    }
    for (uint32_t y = 0; y < out.Height; ++y) {
        for (uint32_t x = 0; x < out.Width; ++x) {
            const float sx = std::clamp((x + 0.5F) / scale - 0.5F, 0.0F, static_cast<float>(glyph.Width - 1U));
            const float sy = std::clamp((y + 0.5F) / scale - 0.5F, 0.0F, static_cast<float>(glyph.Height - 1U));
            const uint32_t x0 = static_cast<uint32_t>(sx);
            const uint32_t y0 = static_cast<uint32_t>(sy);
            const uint32_t x1 = std::min(x0 + 1U, glyph.Width - 1U);
            const uint32_t y1 = std::min(y0 + 1U, glyph.Height - 1U);
            const float fx = sx - static_cast<float>(x0);
            const float fy = sy - static_cast<float>(y0);
            for (uint32_t c = 0; c < 2U; ++c) {
                const auto at = [&](uint32_t px, uint32_t py) {
                    return static_cast<float>(glyph.La[(size_t{py} * glyph.Width + px) * 2U + c]);
                };
                const float top = at(x0, y0) * (1.0F - fx) + at(x1, y0) * fx;
                const float bottom = at(x0, y1) * (1.0F - fx) + at(x1, y1) * fx;
                out.La[(size_t{y} * out.Width + x) * 2U + c] =
                    static_cast<uint8_t>(std::clamp(top * (1.0F - fy) + bottom * fy + 0.5F, 0.0F, 255.0F));
            }
        }
    }
    return out;
}

ImFont* AddGameFont(const CtrFont& font, const CtrFont* fill, const char* name, std::vector<PendingGlyph>& pending,
                    std::vector<std::vector<ImWchar>>& fallbackRanges) {
    ImGuiIO& io = ImGui::GetIO();
    const bool hasNativePercent =
        font.Find('%') != nullptr || (fill != nullptr && fill->CellHeight != 0U && fill->Find('%') != nullptr);
    const std::optional<CtrFontGlyph> synthPercent =
        hasNativePercent ? std::nullopt : SynthesizeCtrPercentGlyph(font);
    // Keep space plus any printable ASCII codepoints missing from both the
    // game font and its fill font so labels never degrade to '?' when the
    // console system font is unavailable. Missing '%' is synthesized to match
    // the font's digit ink bounds instead of falling back to tiny ProggyClean.
    std::vector<ImWchar> ranges;
    ranges.push_back(0x20);
    ranges.push_back(0x20);
    for (uint32_t code = 0x21; code < 0x7F; ++code) {
        if (code == static_cast<uint32_t>('%') && synthPercent.has_value()) continue;
        if (font.Find(code) != nullptr) continue;
        if (fill != nullptr && fill->CellHeight != 0U && fill->Find(code) != nullptr) continue;
        ranges.push_back(static_cast<ImWchar>(code));
        ranges.push_back(static_cast<ImWchar>(code));
    }
    ranges.push_back(0);
    fallbackRanges.push_back(std::move(ranges));
    ImFontConfig config;
    config.SizePixels = static_cast<float>(font.CellHeight);
    config.GlyphRanges = fallbackRanges.back().data();
    config.OversampleH = config.OversampleV = 1;
    std::snprintf(config.Name, sizeof(config.Name), "%s", name);
    ImFont* imFont = io.Fonts->AddFontDefault(&config);
    const auto add = [&](const CtrFontGlyph& glyph) {
        if (glyph.Code > 0xFFFFU) return;
        PendingGlyph entry;
        entry.Width = std::max<uint32_t>(1U, glyph.Width);
        entry.Height = std::max<uint32_t>(1U, glyph.Height);
        entry.La = glyph.La;
        entry.La.resize(size_t{entry.Width} * entry.Height * 2U, 0U);
        entry.RectId = io.Fonts->AddCustomRectFontGlyph(imFont, static_cast<ImWchar>(glyph.Code),
                                                         static_cast<int>(entry.Width),
                                                         static_cast<int>(entry.Height),
                                                         static_cast<float>(glyph.Advance),
                                                         ImVec2(static_cast<float>(glyph.Left), 0.0F));
        pending.push_back(std::move(entry));
    };
    for (const auto& glyph : font.Glyphs) add(glyph);
    if (fill != nullptr && fill->CellHeight != 0U) {
        const float scale = static_cast<float>(font.CellHeight) / static_cast<float>(fill->CellHeight);
        for (uint32_t code = 0x20; code <= 0xFF; ++code) {
            if (font.Find(code) != nullptr) continue;
            if (const auto* glyph = fill->Find(code); glyph != nullptr) add(Scaled(*glyph, scale));
        }
    }
    if (synthPercent.has_value()) {
        add(*synthPercent);
    }
    return imFont;
}

// The rows' font is baked at two sizes so neither 1080p docked nor 720p
// handheld heavily downsamples the texture atlas without mipmaps: Body (32 px)
// handles headers and 1080p rows, while BodySmall (18 px) handles 720p rows,
// descriptions and footers near 1:1 texel scale.

// The body font's file(s), kept for the whole run: the atlas keeps a pointer
// to them (FontDataOwnedByAtlas = false).
std::vector<unsigned char>& BodyFontData() {
    static auto* data = new std::vector<unsigned char>;
    return *data;
}
std::vector<unsigned char>& BodyFontDataKo() {
    static auto* data = new std::vector<unsigned char>;
    return *data;
}
std::vector<unsigned char>& BodyFontDataZhHans() {
    static auto* data = new std::vector<unsigned char>;
    return *data;
}
std::vector<unsigned char>& BodyFontDataZhHansExt() {
    static auto* data = new std::vector<unsigned char>;
    return *data;
}
std::vector<unsigned char>& BodyFontDataZhHant() {
    static auto* data = new std::vector<unsigned char>;
    return *data;
}
std::vector<unsigned char>& BodyFontDataSystemStandard() {
    static auto* data = new std::vector<unsigned char>;
    return *data;
}

// Persistent ImGui glyph-range tables (ImFontAtlas reads them during Build()).
ImVector<ImWchar>& BaseGlyphRangesStorage() {
    static auto* ranges = new ImVector<ImWchar>;
    return *ranges;
}
ImVector<ImWchar>& JaGlyphRangesStorage() {
    static auto* ranges = new ImVector<ImWchar>;
    return *ranges;
}
ImVector<ImWchar>& KoGlyphRangesStorage() {
    static auto* ranges = new ImVector<ImWchar>;
    return *ranges;
}
ImVector<ImWchar>& ZhHansGlyphRangesStorage() {
    static auto* ranges = new ImVector<ImWchar>;
    return *ranges;
}
ImVector<ImWchar>& ZhHantGlyphRangesStorage() {
    static auto* ranges = new ImVector<ImWchar>;
    return *ranges;
}

void AddCodepointRanges(ImFontGlyphRangesBuilder& builder, const uint16_t* ranges) {
    if (ranges == nullptr) return;
    for (size_t i = 0U; ranges[i] != 0U && ranges[i + 1U] != 0U; i += 2U) {
        const uint32_t lo = ranges[i];
        const uint32_t hi = ranges[i + 1U];
        for (uint32_t cp = lo; cp <= hi; ++cp) {
            builder.AddChar(static_cast<ImWchar>(cp));
        }
    }
}

bool ValidateTtfBufferForSlot(const std::vector<unsigned char>& bytes, BodyFontSlot slot) noexcept {
    if (bytes.size() < 12U) {
        return false;
    }
    const int offset = stbtt_GetFontOffsetForIndex(bytes.data(), 0);
    if (offset < 0) {
        return false;
    }
    stbtt_fontinfo info{};
    if (!stbtt_InitFont(&info, bytes.data(), offset) || info.numGlyphs <= 1) {
        return false;
    }
    const auto probes = ScriptProbeCodepoints(slot);
    if (probes.empty()) {
        return true;
    }
    for (const uint32_t cp : probes) {
        if (stbtt_FindGlyphIndex(&info, static_cast<int>(cp)) != 0) {
            return true;
        }
    }
    return false;
}

// Collects all title-specific translated strings for a given language so compact
// CJK glyph-range builders include every menu/cheat/setting character the title
// displays (not only shared Starboard strings).
void AddTitleTranslatedGlyphs(ImFontGlyphRangesBuilder& builder, std::string_view langCode) {
    const auto& hooks = StarboardCtr::GetTitleHooks();
    const auto addTranslated = [&](std::string_view key) {
        if (key.empty()) return;
        if (const char* tr = TranslateUiText(key, langCode); tr != nullptr && tr[0] != '\0') {
            builder.AddText(tr);
        }
    };
    for (const auto& row : hooks.Settings.Rows) {
        addTranslated(row.Label);
        addTranslated(row.Description);
        addTranslated(row.Category);
        for (const auto& opt : row.Options) {
            addTranslated(opt.Name);
        }
    }
    for (const auto& style : hooks.Settings.CategoryStyles) {
        addTranslated(style.Label);
        addTranslated(style.Note);
    }
    for (const auto& row : hooks.Cheats.Rows) {
        addTranslated(row.Label);
        addTranslated(row.Description);
        addTranslated(row.Category);
        for (const auto& opt : row.Options) {
            addTranslated(opt.Name);
        }
    }
    for (const auto& label : hooks.ButtonMapActionLabels) {
        addTranslated(label);
    }
    if (hooks.Settings.ExtraGlyphText != nullptr) {
        if (const char* extra = hooks.Settings.ExtraGlyphText(langCode);
            extra != nullptr && extra[0] != '\0') {
            builder.AddText(extra);
        }
    }
}

// The console's shared system font (pl:u, Standard plus KO / ChineseSimplified /
// ChineseTraditional when active or present in RomFS), read from the console at
// run time; on the desktop a system font of the PC (SM3DL_SETTINGS_MENU_FONT).
// Null when there is none: the rows then keep the game's message font.
struct PreloadedGameFontCache {
    bool Attempted = false;
    std::string Archive;
    std::optional<CtrFont> Title;
    std::optional<CtrFont> Text;
    std::optional<CtrFont> Small;
    std::string Error;
};

PreloadedGameFontCache& PreloadedGameFonts() {
    static PreloadedGameFontCache cache;
    return cache;
}

bool& PreloadedBodyFontsReady() noexcept {
    static bool ready = false;
    return ready;
}

BodyFontScriptNeeds& PreloadedBodyFontScripts() noexcept {
    static BodyFontScriptNeeds scripts{};
    return scripts;
}

const char*& PreloadedBodyFontSource() noexcept {
    static const char* source = "none";
    return source;
}

BodyFontScriptNeeds ResolveRequiredBodyFontScriptsFromState(const State& langState) {
    std::vector<std::string_view> availCodes;
    availCodes.reserve(langState.AvailableLanguages.size());
    for (const auto& avail : langState.AvailableLanguages) {
        availCodes.push_back(avail.Code);
    }
    return ComputeRequiredBodyFontScripts(langState.ActiveBootLanguageCode,
                                          langState.SelectedUiLanguageCode,
                                          langState.AutoLanguageCode,
                                          availCodes);
}

void PreloadBodyFontBytes(BodyFontScriptNeeds& needed, const char*& source) {
    const auto& langState = Get();
    needed = ResolveRequiredBodyFontScriptsFromState(langState);

    auto& data = BodyFontData();
    auto& koData = BodyFontDataKo();
    auto& zhHansData = BodyFontDataZhHans();
    auto& zhHansExtData = BodyFontDataZhHansExt();
    auto& zhHantData = BodyFontDataZhHant();
    auto& systemStdData = BodyFontDataSystemStandard();
    if (PreloadedBodyFontsReady() && PreloadedBodyFontScripts().Satisfies(needed)) {
        source = PreloadedBodyFontSource();
        return;
    }
    data.clear();
    koData.clear();
    zhHansData.clear();
    zhHansExtData.clear();
    zhHantData.clear();
    systemStdData.clear();
    source = "none";
    const bool requireSystemScriptFont =
        RequiresSystemScriptBodyFont(needed, langState.ActiveBootLanguageCode);
#if defined(__SWITCH__)
    // config/menu_system_font containing 0 forces the game's font; 1 forces
    // the Switch system font. When absent, follow the title theme preference,
    // except when the active UI script requires Switch shared CJK/Cyrillic
    // glyphs absent from Western game BCFNTs.
    const auto& hooks = StarboardCtr::GetTitleHooks();
    bool wanted = !hooks.MenuTheme.PreferGameBodyFont || requireSystemScriptFont;
    const auto& titleId = hooks.Identity;
    if (Sm3dlNativeGame::SwitchBootConfigFilePresent("menu_system_font")) {
        if (std::FILE* file = std::fopen(titleId.SwitchConfigPath("menu_system_font").c_str(), "rb")) {
            wanted = std::fgetc(file) != '0';
            std::fclose(file);
        }
    }
    // Prefer an explicit user/emulator TTF on the SD card (config/menu_font.ttf)
    // before touching pl:u so custom fonts work on console and firmware-less
    // emulators never fault on missing FontStandard archives.
    if (wanted && Sm3dlNativeGame::SwitchBootConfigFilePresent("menu_font.ttf")) {
        if (std::FILE* file = std::fopen(titleId.SwitchConfigPath("menu_font.ttf").c_str(), "rb")) {
            unsigned char buffer[16384];
            size_t got = 0;
            while ((got = std::fread(buffer, 1, sizeof(buffer), file)) > 0) {
                data.insert(data.end(), buffer, buffer + got);
            }
            std::fclose(file);
            if (ValidateTtfBufferForSlot(data, BodyFontSlot::Standard)) {
                source = "config/menu_font.ttf";
            } else {
                data.clear();
            }
        }
    }
    const bool haveCustomMenuFont = !data.empty();
    const bool customCoversNeededCjk =
        haveCustomMenuFont &&
        (!needed.Korean || ValidateTtfBufferForSlot(data, BodyFontSlot::Korean)) &&
        (!needed.ZhHans || ValidateTtfBufferForSlot(data, BodyFontSlot::ZhHans)) &&
        (!needed.ZhHant || ValidateTtfBufferForSlot(data, BodyFontSlot::ZhHant)) &&
        (!needed.Japanese || ValidateTtfBufferForSlot(data, BodyFontSlot::SystemStandard));
    if (wanted && ShouldLoadSwitchSharedFonts(haveCustomMenuFont, needed, customCoversNeededCjk)) {
        std::lock_guard<std::mutex> plLock(Sm3dlNativeGame::SwitchSharedFontServiceMutex());
        if (R_SUCCEEDED(plInitialize(PlServiceType_User))) {
            const auto fetchSharedFont = [](PlSharedFontType type, BodyFontSlot slot,
                                            std::vector<unsigned char>& dst) {
                PlFontData font{};
                if (!R_SUCCEEDED(plGetSharedFontByType(&font, type)) ||
                    font.address == nullptr || font.size < 12U) {
                    return false;
                }
                const auto* bytes = static_cast<const unsigned char*>(font.address);
                dst.assign(bytes, bytes + font.size);
                if (!ValidateTtfBufferForSlot(dst, slot)) {
                    dst.clear();
                    return false;
                }
                return true;
            };
            if (!haveCustomMenuFont) {
                if (fetchSharedFont(PlSharedFontType_Standard, BodyFontSlot::Standard, data)) {
                    source = "system";
                }
            } else if (needed.AnyCjk()) {
                // Keep custom config/menu_font.ttf as the primary base font, and
                // load Switch OS FontStandard into SystemStandard so Japanese Kana/Kanji
                // and shared CJK fallback glyphs still merge cleanly.
                (void)fetchSharedFont(PlSharedFontType_Standard, BodyFontSlot::SystemStandard,
                                      systemStdData);
            }
            if (needed.Korean) {
                (void)fetchSharedFont(PlSharedFontType_KO, BodyFontSlot::Korean, koData);
            }
            if (needed.ZhHant) {
                (void)fetchSharedFont(PlSharedFontType_ChineseTraditional, BodyFontSlot::ZhHant, zhHantData);
            }
            if (needed.ZhHans || (needed.ZhHant && zhHantData.empty())) {
                (void)fetchSharedFont(PlSharedFontType_ChineseSimplified, BodyFontSlot::ZhHans, zhHansData);
            }
            if (needed.ZhHans || needed.ZhHant) {
                (void)fetchSharedFont(PlSharedFontType_ExtChineseSimplified, BodyFontSlot::ZhHansExt, zhHansExtData);
            }
            plExit();
        }
    }
#else
    bool wanted = !StarboardCtr::GetTitleHooks().MenuTheme.PreferGameBodyFont || requireSystemScriptFont;
    const char* wantedText = std::getenv("SM3DL_MENU_SYSTEM_FONT");
    if (wantedText != nullptr && wantedText[0] != '\0') {
        wanted = wantedText[0] != '0';
    }
    if (!wanted) {
        PreloadedBodyFontSource() = "none";
        PreloadedBodyFontScripts() = needed;
        PreloadedBodyFontsReady() = true;
        return;
    }
    const char* candidates[] = {std::getenv("SM3DL_SETTINGS_MENU_FONT"),
                                "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
                                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"};
    for (const char* candidate : candidates) {
        if (candidate == nullptr || candidate[0] == '\0') continue;
        std::ifstream in(candidate, std::ios::binary);
        if (!in) continue;
        data.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        if (ValidateTtfBufferForSlot(data, BodyFontSlot::Standard)) {
            source = candidate;
            break;
        }
        data.clear();
    }
#endif
    PreloadedBodyFontSource() = source;
    PreloadedBodyFontScripts() = needed;
    PreloadedBodyFontsReady() = true;
}

void AddSystemBodyFonts(GameFonts& fonts) {
    fonts.Body = nullptr;
    fonts.BodySmall = nullptr;
    BodyFontScriptNeeds needed{};
    const char* source = "none";
    PreloadBodyFontBytes(needed, source);
    auto& data = BodyFontData();
    auto& koData = BodyFontDataKo();
    auto& zhHansData = BodyFontDataZhHans();
    auto& zhHansExtData = BodyFontDataZhHansExt();
    auto& zhHantData = BodyFontDataZhHant();
    auto& systemStdData = BodyFontDataSystemStandard();
    if (data.empty()) {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU body font: none (the game's message font)\n");
        return;
    }
    ImFontAtlas* atlas = ImGui::GetIO().Fonts;
    const bool anyCjk = needed.AnyCjk();
    if (anyCjk) {
        // Keep full GB2312 / Big5 L1 atlases compact in Switch GPU RAM without
        // rounding a ~2100px tall atlas up to a 64 MiB 4096x4096 allocation.
        atlas->Flags |= ImFontAtlasFlags_NoPowerOfTwoHeight;
        if (atlas->TexDesiredWidth == 0) {
            atlas->TexDesiredWidth = 4096;
        }
    }
    const auto& langState = Get();
    const std::string_view activeUiLang = !langState.SelectedUiLanguageCode.empty()
                                              ? std::string_view(langState.SelectedUiLanguageCode)
                                              : std::string_view(langState.ActiveBootLanguageCode);
    const bool deferJapanese = ShouldDeferJapaneseBaseRange(needed, activeUiLang);

    static constexpr ImWchar kCjkPunctRanges[] = {0x3000, 0x303F, 0xFF00, 0xFFEF, 0};

    auto& jaRanges = JaGlyphRangesStorage();
    jaRanges.clear();
    if (needed.Japanese) {
        ImFontGlyphRangesBuilder builder;
        builder.AddRanges(atlas->GetGlyphRangesJapanese());
        builder.AddText("\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E");
        const std::string jaCorpus = CollectUiGlyphCorpus("ja");
        if (!jaCorpus.empty()) builder.AddText(jaCorpus.c_str());
        AddTitleTranslatedGlyphs(builder, "ja");
        builder.BuildRanges(&jaRanges);
    }

    auto& koRanges = KoGlyphRangesStorage();
    koRanges.clear();
    if (needed.Korean) {
        ImFontGlyphRangesBuilder builder;
        builder.AddRanges(atlas->GetGlyphRangesKorean());
        builder.AddRanges(kCjkPunctRanges);
        builder.AddText("\xED\x95\x9C\xEA\xB5\xAD\xEC\x96\xB4");
        const std::string koCorpus = CollectUiGlyphCorpus("ko");
        if (!koCorpus.empty()) builder.AddText(koCorpus.c_str());
        AddTitleTranslatedGlyphs(builder, "ko");
        builder.BuildRanges(&koRanges);
    }

    auto& zhHansRanges = ZhHansGlyphRangesStorage();
    zhHansRanges.clear();
    if (needed.ZhHans) {
        ImFontGlyphRangesBuilder builder;
        AddCodepointRanges(builder, Gb2312SimplifiedChineseRanges());
        builder.AddRanges(kCjkPunctRanges);
        builder.AddText("\xE7\xAE\x80\xE4\xBD\x93\xE4\xB8\xAD\xE6\x96\x87");
        const std::string zhCorpus = CollectUiGlyphCorpus("zh-Hans");
        if (!zhCorpus.empty()) builder.AddText(zhCorpus.c_str());
        AddTitleTranslatedGlyphs(builder, "zh-Hans");
        builder.BuildRanges(&zhHansRanges);
    }

    auto& zhHantRanges = ZhHantGlyphRangesStorage();
    zhHantRanges.clear();
    if (needed.ZhHant) {
        ImFontGlyphRangesBuilder builder;
        AddCodepointRanges(builder, Big5CommonTraditionalChineseRanges());
        builder.AddRanges(kCjkPunctRanges);
        builder.AddText("\xE7\xB9\x81\xE9\xAB\x94\xE4\xB8\xAD\xE6\x96\x87");
        const std::string twCorpus = CollectUiGlyphCorpus("zh-Hant");
        if (!twCorpus.empty()) builder.AddText(twCorpus.c_str());
        AddTitleTranslatedGlyphs(builder, "zh-Hant");
        builder.BuildRanges(&zhHantRanges);
    }

    auto& baseRanges = BaseGlyphRangesStorage();
    baseRanges.clear();
    {
        ImFontGlyphRangesBuilder builder;
        builder.AddRanges(atlas->GetGlyphRangesDefault());
        if (needed.Cyrillic) {
            builder.AddRanges(atlas->GetGlyphRangesCyrillic());
        }
        if (needed.Japanese && !deferJapanese && jaRanges.Size > 1) {
            builder.AddRanges(jaRanges.Data);
        }
        builder.BuildRanges(&baseRanges);
    }

    const BodyFontSlotAvailability slotAvail{
        !data.empty(),
        !koData.empty(),
        !zhHansData.empty(),
        !zhHansExtData.empty(),
        !zhHantData.empty(),
        !systemStdData.empty(),
    };
    const std::vector<BodyFontMergePass> mergePlan = BuildCjkMergePlan(needed, activeUiLang, slotAvail);

    const auto slotBuffer = [&](BodyFontSlot slot) -> std::vector<unsigned char>& {
        switch (slot) {
        case BodyFontSlot::Standard: return data;
        case BodyFontSlot::Korean: return koData;
        case BodyFontSlot::ZhHans: return zhHansData;
        case BodyFontSlot::ZhHansExt: return zhHansExtData;
        case BodyFontSlot::ZhHant: return zhHantData;
        case BodyFontSlot::SystemStandard: return systemStdData;
        }
        return data;
    };
    const auto rangeStorage = [&](BodyFontRangeGroup group) -> const ImVector<ImWchar>& {
        switch (group) {
        case BodyFontRangeGroup::Japanese: return jaRanges;
        case BodyFontRangeGroup::Korean: return koRanges;
        case BodyFontRangeGroup::ZhHans: return zhHansRanges;
        case BodyFontRangeGroup::ZhHant: return zhHantRanges;
        }
        return zhHantRanges;
    };
    const auto slotName = [](BodyFontSlot slot) -> const char* {
        switch (slot) {
        case BodyFontSlot::Standard: return "MenuBodyStdFallback";
        case BodyFontSlot::Korean: return "MenuBodyKo";
        case BodyFontSlot::ZhHans: return "MenuBodyZhHans";
        case BodyFontSlot::ZhHansExt: return "MenuBodyZhHansExt";
        case BodyFontSlot::ZhHant: return "MenuBodyZhHant";
        case BodyFontSlot::SystemStandard: return "MenuBodySysStdFallback";
        }
        return "MenuBodyFallback";
    };

    const auto mergeCjkIntoLastFont = [&](float pixelSize) {
        for (const BodyFontMergePass& pass : mergePlan) {
            auto& buf = slotBuffer(pass.Slot);
            const auto& ranges = rangeStorage(pass.Range);
            if (buf.empty() || ranges.Size <= 1) continue;
            ImFontConfig cfg;
            cfg.FontDataOwnedByAtlas = false;
            cfg.MergeMode = true;
            cfg.OversampleH = 1;
            cfg.OversampleV = 1;
            cfg.PixelSnapH = true;
            std::snprintf(cfg.Name, sizeof(cfg.Name), "%s", slotName(pass.Slot));
            atlas->AddFontFromMemoryTTF(buf.data(), static_cast<int>(buf.size()), pixelSize, &cfg, ranges.Data);
        }
    };

    ImFontConfig largeConfig;
    largeConfig.FontDataOwnedByAtlas = false;
#if defined(__SWITCH__)
    largeConfig.OversampleH = 1;
    largeConfig.OversampleV = 1;
#else
    largeConfig.OversampleH = anyCjk ? 1 : 2;
    largeConfig.OversampleV = anyCjk ? 1 : 2;
#endif
    largeConfig.PixelSnapH = true;
    std::snprintf(largeConfig.Name, sizeof(largeConfig.Name), "%s", "MenuBody");
    fonts.Body = atlas->AddFontFromMemoryTTF(data.data(), static_cast<int>(data.size()),
                                             kBodyFontLargePixels, &largeConfig, baseRanges.Data);
    if (fonts.Body != nullptr) {
        mergeCjkIntoLastFont(kBodyFontLargePixels);
    }

    ImFontConfig smallConfig;
    smallConfig.FontDataOwnedByAtlas = false;
    smallConfig.OversampleH = anyCjk ? 1 : 3;
    smallConfig.OversampleV = anyCjk ? 1 : 2;
    smallConfig.PixelSnapH = true;
    std::snprintf(smallConfig.Name, sizeof(smallConfig.Name), "%s", "MenuBodySmall");
    fonts.BodySmall = atlas->AddFontFromMemoryTTF(data.data(), static_cast<int>(data.size()),
                                                  kBodyFontSmallPixels, &smallConfig, baseRanges.Data);
    if (fonts.BodySmall != nullptr) {
        mergeCjkIntoLastFont(kBodyFontSmallPixels);
    }
    std::fprintf(stderr, "SM3DL_SETTINGS_MENU body font: %s (%zu bytes, 32px+18px, cjk=ko:%d/zhS:%d+%d/zhT:%d/sys:%d)%s\n",
                 source, data.size(), !koData.empty() ? 1 : 0, !zhHansData.empty() ? 1 : 0,
                 !zhHansExtData.empty() ? 1 : 0, !zhHantData.empty() ? 1 : 0,
                 !systemStdData.empty() ? 1 : 0,
                 fonts.Body != nullptr ? "" : " not added");
}

void ReleaseBodyFontTempData(ImFontAtlas* atlas) noexcept {
    if (atlas != nullptr) {
        for (ImFontConfig& src : atlas->Sources) {
            if (!src.FontDataOwnedByAtlas) {
                src.FontData = nullptr;
                src.FontDataSize = 0;
            }
        }
    }
    auto release = [](std::vector<unsigned char>& buf) {
        std::vector<unsigned char>().swap(buf);
    };
    release(BodyFontData());
    release(BodyFontDataKo());
    release(BodyFontDataZhHans());
    release(BodyFontDataZhHansExt());
    release(BodyFontDataZhHant());
    release(BodyFontDataSystemStandard());
    PreloadedBodyFontsReady() = false;
    PreloadedBodyFontScripts() = {};
    PreloadedBodyFontSource() = "none";
}

void PreloadGameFontsFromRomFs(const std::filesystem::path& image, uint64_t offset, uint64_t size) {
    auto& cache = PreloadedGameFonts();
    if (cache.Attempted) {
        return;
    }
    cache.Attempted = true;
    const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
    const auto& langState = Get();
    const std::string_view activeLang = !langState.SelectedUiLanguageCode.empty()
                                            ? std::string_view(langState.SelectedUiLanguageCode)
                                            : std::string_view(langState.ActiveBootLanguageCode);
    const std::vector<std::string_view> configuredArchives = titleId.GameFontArchives();
    const std::vector<std::string_view> expandedArchives = ExpandGameFontArchiveCandidates(configuredArchives);
    const std::vector<std::string_view> archives =
        PrioritizeGameFontArchiveCandidatesForLanguage(expandedArchives, activeLang);
    const bool looseRomFsFonts =
        configuredArchives.empty() && !titleId.TitleFontName.empty() && !titleId.TextFontName.empty() &&
        (titleId.TitleFontName.find('/') != std::string_view::npos ||
         titleId.TitleFontName.ends_with(".bcfnt"));
    if (image.empty() || (!looseRomFsFonts && archives.empty()) ||
        titleId.TitleFontName.empty() || titleId.TextFontName.empty()) {
        return;
    }
    const std::string titleFontName(titleId.TitleFontName);
    const std::string textFontName(titleId.TextFontName);
    const std::string smallFontName(titleId.SmallFontName);
    if (looseRomFsFonts) {
        const auto loadLoosePath = [&](const std::string& path) -> std::optional<CtrFont> {
            const auto raw = ReadCtrRomFsFile(image, offset, size, path, &cache.Error);
            if (!raw.has_value()) {
                return std::nullopt;
            }
            if (raw->size() >= 4U && raw->data()[0] == 'Y' && raw->data()[1] == 'a' &&
                raw->data()[2] == 'z' && raw->data()[3] == '0') {
                const auto unpacked = DecompressCtrYaz0(*raw);
                if (!unpacked.has_value()) {
                    cache.Error = "bad Yaz0 data";
                    return std::nullopt;
                }
                return ParseCtrFont(*unpacked, &cache.Error);
            }
            return ParseCtrFont(*raw, &cache.Error);
        };
        const auto loadLooseWithFallback = [&](std::string_view configured,
                                               std::string& outLoadedPath) -> std::optional<CtrFont> {
            const std::vector<std::string> candidates = BuildLooseFontPathCandidates(configured, activeLang);
            for (const std::string& candidate : candidates) {
                if (auto parsed = loadLoosePath(candidate); parsed.has_value()) {
                    outLoadedPath = candidate;
                    return parsed;
                }
            }
            return std::nullopt;
        };
        std::string loadedTitlePath;
        cache.Title = loadLooseWithFallback(titleFontName, loadedTitlePath);
        cache.Archive = loadedTitlePath.empty() ? titleFontName : loadedTitlePath;
        if (!cache.Title.has_value()) {
            return;
        }
        std::string loadedTextPath;
        cache.Text = loadLooseWithFallback(textFontName, loadedTextPath);
        if (!smallFontName.empty()) {
            const std::vector<std::string> smallCandidates = BuildLooseFontPathCandidates(smallFontName, activeLang);
            for (const std::string& candidate : smallCandidates) {
                if (!loadedTextPath.empty() && candidate == loadedTextPath && cache.Text.has_value()) {
                    cache.Small = cache.Text;
                    break;
                }
                if (auto parsed = loadLoosePath(candidate); parsed.has_value()) {
                    cache.Small = std::move(parsed);
                    break;
                }
            }
        }
        return;
    }
    // Read and Yaz0-decompress the winning font archive once instead of
    // re-reading RomFS tables and re-decompressing the same SARC 2-3 times.
    std::optional<std::vector<uint8_t>> decompressedArchive;
    const auto parseFromArchive = [&](std::span<const uint8_t> sarc, std::string_view fontName) {
        const auto file = FindCtrSarcFile(sarc, fontName);
        if (!file.has_value()) {
            cache.Error = "font not in the archive";
            return std::optional<CtrFont>{};
        }
        return ParseCtrFont(*file, &cache.Error);
    };
    for (const std::string_view candidate : archives) {
        cache.Archive.assign(candidate);
        const auto packed = ReadCtrRomFsFile(image, offset, size, cache.Archive, &cache.Error);
        if (!packed.has_value()) {
            continue;
        }
        auto sarc = DecompressCtrYaz0(*packed);
        if (!sarc.has_value()) {
            cache.Error = "bad Yaz0 data";
            continue;
        }
        cache.Title = parseFromArchive(*sarc, titleFontName);
        if (cache.Title.has_value()) {
            decompressedArchive = std::move(sarc);
            break;
        }
    }
    if (!cache.Title.has_value() || !decompressedArchive.has_value()) {
        return;
    }
    std::string_view loadedTextCandidate;
    const std::vector<std::string_view> textCandidates = BuildTextFontNameCandidates(textFontName);
    for (const std::string_view textCandidate : textCandidates) {
        if (textCandidate == titleFontName) {
            continue;
        }
        cache.Text = parseFromArchive(*decompressedArchive, textCandidate);
        if (cache.Text.has_value()) {
            loadedTextCandidate = textCandidate;
            break;
        }
    }
    if (!smallFontName.empty()) {
        const std::vector<std::string_view> smallCandidates = BuildTextFontNameCandidates(smallFontName);
        for (const std::string_view smallCandidate : smallCandidates) {
            if (smallCandidate == titleFontName) {
                continue;
            }
            if (!loadedTextCandidate.empty() && smallCandidate == loadedTextCandidate && cache.Text.has_value()) {
                cache.Small = cache.Text;
                break;
            }
            cache.Small = parseFromArchive(*decompressedArchive, smallCandidate);
            if (cache.Small.has_value()) {
                break;
            }
        }
    }
}

void LoadFonts(const std::filesystem::path& image, uint64_t offset, uint64_t size) {
    const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
    const std::vector<std::string_view> archives = titleId.GameFontArchives();
    const bool looseRomFsFonts =
        archives.empty() && !titleId.TitleFontName.empty() && !titleId.TextFontName.empty() &&
        (titleId.TitleFontName.find('/') != std::string_view::npos ||
         titleId.TitleFontName.ends_with(".bcfnt"));
    const auto buildSystemOnlyAtlas = [](bool clearExisting) {
        ImGuiIO& io = ImGui::GetIO();
        if (io.Fonts->Locked) {
            return;
        }
        if (clearExisting) {
            io.Fonts->Clear();
        }
        auto& fonts = Get().Fonts;
        fonts = {};
        AddSystemBodyFonts(fonts);
        if (io.Fonts->Build()) {
            unsigned char* pixels = nullptr;
            int w = 0;
            int h = 0;
            io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
            std::fprintf(stderr, "SM3DL_SETTINGS_MENU system-only font atlas %dx%d (body=%s)\n",
                         w, h, fonts.Body != nullptr ? "system" : "none");
        } else {
            std::fprintf(stderr, "SM3DL_SETTINGS_MENU system-only font atlas build failed\n");
            io.Fonts->Clear();
            fonts = {};
        }
        ReleaseBodyFontTempData(io.Fonts);
    };
    if (image.empty() || (!looseRomFsFonts && archives.empty()) ||
        titleId.TitleFontName.empty() || titleId.TextFontName.empty()) {
        buildSystemOnlyAtlas(false);
        return;
    }
    const std::string titleFontName(titleId.TitleFontName);
    const std::string textFontName(titleId.TextFontName);
    try {
        PreloadGameFontsFromRomFs(image, offset, size);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU game font preload failed: %s\n", error.what());
    }
    auto& cache = PreloadedGameFonts();
    std::string archive = std::move(cache.Archive);
    std::optional<CtrFont> title = std::move(cache.Title);
    std::optional<CtrFont> text = std::move(cache.Text);
    std::optional<CtrFont> small = std::move(cache.Small);
    const std::string error = std::move(cache.Error);
    cache = {};
    if (!title.has_value() && !text.has_value()) {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU font %s not loaded: %s\n", titleFontName.c_str(), error.c_str());
        buildSystemOnlyAtlas(false);
        return;
    }
    if (!looseRomFsFonts && !archive.empty() && archive != titleId.GameFontArchive) {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU font archive %s\n", archive.c_str());
    }
    const bool reuseTitleAsText =
        ShouldReuseTitleFontAsTextFont(title.has_value(), text.has_value(), titleFontName, textFontName);
    if (!text.has_value() && !reuseTitleAsText) {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU font %s not loaded: %s (keeping title + system body fonts)\n",
                     textFontName.c_str(), error.c_str());
    }
    ImGuiIO& io = ImGui::GetIO();
    if (io.Fonts->Locked) {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU fonts not added: atlas in use\n");
        return;
    }
    std::vector<PendingGlyph> pending;
    std::vector<std::vector<ImWchar>> fallbackRanges;
    fallbackRanges.reserve(2U);
    auto& fonts = Get().Fonts;
    fonts = {};
    if (title.has_value()) {
        fonts.Title = AddGameFont(*title, nullptr,
                                  titleFontName.empty() ? "GameTitleFont" : titleFontName.c_str(),
                                  pending, fallbackRanges);
        fonts.TitleNativeGlyphs.reserve(title->Glyphs.size());
        for (const auto& glyph : title->Glyphs) {
            if (glyph.Code <= 0xFFFFU) {
                fonts.TitleNativeGlyphs.push_back(glyph.Code);
            }
        }
        std::sort(fonts.TitleNativeGlyphs.begin(), fonts.TitleNativeGlyphs.end());
        fonts.TitleNativeGlyphs.erase(
            std::unique(fonts.TitleNativeGlyphs.begin(), fonts.TitleNativeGlyphs.end()),
            fonts.TitleNativeGlyphs.end());
    }
    if (text.has_value()) {
        fonts.Text = AddGameFont(*text, small.has_value() ? &*small : nullptr,
                                 textFontName.empty() ? "GameTextFont" : textFontName.c_str(),
                                 pending, fallbackRanges);
    } else if (reuseTitleAsText) {
        if (small.has_value()) {
            fonts.Text = AddGameFont(*title, &*small,
                                     textFontName.empty() ? "GameTextFont" : textFontName.c_str(),
                                     pending, fallbackRanges);
        } else {
            fonts.Text = fonts.Title;
        }
    }
    AddSystemBodyFonts(fonts);
    if (!io.Fonts->Build()) {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU font atlas build failed; rebuilding system-only atlas\n");
        buildSystemOnlyAtlas(true);
        return;
    }
    unsigned char* pixels = nullptr;
    int atlasWidth = 0;
    int atlasHeight = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &atlasWidth, &atlasHeight);
    ReleaseBodyFontTempData(io.Fonts);
    for (const auto& glyph : pending) {
        const ImFontAtlasCustomRect* rect = io.Fonts->GetCustomRectByIndex(glyph.RectId);
        if (rect == nullptr || !rect->IsPacked()) continue;
        for (uint32_t y = 0; y < glyph.Height; ++y) {
            for (uint32_t x = 0; x < glyph.Width; ++x) {
                const size_t source = (size_t{y} * glyph.Width + x) * 2U;
                unsigned char* target =
                    pixels + (static_cast<size_t>(rect->Y + y) * static_cast<size_t>(atlasWidth) + rect->X + x) * 4U;
                // Luminance as colour (the title font's black outline), alpha as alpha.
                target[0] = target[1] = target[2] = glyph.La[source];
                target[3] = glyph.La[source + 1U];
            }
        }
    }
    std::fprintf(stderr, "SM3DL_SETTINGS_MENU fonts title=%zu text=%zu glyphs body=%s, atlas %dx%d\n",
                 title.has_value() ? title->Glyphs.size() : 0U,
                 text.has_value() ? text->Glyphs.size() : (reuseTitleAsText ? title->Glyphs.size() : 0U),
                 fonts.Body != nullptr ? "system" : "game", atlasWidth, atlasHeight);
}

// --- Changes ---------------------------------------------------------------

#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
std::string ResolveUpdaterBaseStableUrl() {
    const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
    std::string stableUrl;
#if defined(SM3DL_SWITCH_UPDATE_MANIFEST_URL)
    stableUrl = SM3DL_SWITCH_UPDATE_MANIFEST_URL;
#endif
    if (stableUrl.empty() && !titleId.DefaultUpdaterManifestUrl.empty()) {
        stableUrl = std::string(titleId.DefaultUpdaterManifestUrl);
    }
    return stableUrl;
}

std::string ResolveUpdaterManifestUrl(bool prereleaseChannel, bool ignoreUrlOverride = false) {
    if (!ignoreUrlOverride) {
        if (const auto configuredUrl = ReadSetting("update_url", nullptr); configuredUrl.has_value()) {
            const std::string trimmed = TrimLine(*configuredUrl);
            if (!trimmed.empty()) return trimmed;
        }
    }
    const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
    const std::string stableUrl = ResolveUpdaterBaseStableUrl();
    if (prereleaseChannel) {
        if (!titleId.DefaultPrereleaseManifestUrl.empty()) {
            return std::string(titleId.DefaultPrereleaseManifestUrl);
        }
        if (const std::string derived = DeriveSwitchPrereleaseManifestUrl(stableUrl); !derived.empty()) {
            return derived;
        }
    }
    return stableUrl;
}

void StartReleaseListFetch(State& state) {
    {
        std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
        if (state.ReleaseListLoading) return;
        state.ReleaseListLoading = true;
        state.ReleaseListError.clear();
        state.ReleaseListPendingApply = false;
    }
    JoinReleaseListThread(state);
    const std::string stableUrl = ResolveUpdaterBaseStableUrl();
    const std::string apiUrl = DeriveSwitchReleasesApiUrl(stableUrl);
    const std::string assetName = ExtractSwitchManifestAssetName(stableUrl);
    if (apiUrl.empty() || assetName.empty()) {
        std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
        state.ReleaseListLoading = false;
        state.ReleaseListError = "No GitHub repository configured";
        state.ReleaseListPendingApply = true;
        return;
    }
    std::atomic<bool>* cancelFlag = &state.UpdaterCancel;
    try {
        state.ReleaseListThread = std::thread([&state, apiUrl, assetName, cancelFlag]() {
            std::vector<SwitchReleaseListEntry> fetched;
            std::string err;
            const bool ok = FetchSwitchReleaseListHttps(apiUrl, assetName, fetched, &err, cancelFlag);
            std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
            state.ReleaseListLoading = false;
            if (ok) {
                state.ReleaseListEntries = std::move(fetched);
                state.ReleaseListLoaded = true;
                state.ReleaseListError.clear();
            } else {
                state.ReleaseListError = err.empty() ? "Could not fetch releases from GitHub" : err;
            }
            state.ReleaseListPendingApply = true;
        });
    } catch (...) {
        std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
        state.ReleaseListLoading = false;
        state.ReleaseListError = "Could not start release fetch thread";
        state.ReleaseListPendingApply = true;
    }
}

void ApplyPendingReleaseList(State& state) {
    std::vector<SwitchReleaseListEntry> entries;
    bool loaded = false;
    {
        std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
        if (!state.ReleaseListPendingApply) return;
        state.ReleaseListPendingApply = false;
        entries = state.ReleaseListEntries;
        loaded = state.ReleaseListLoaded;
    }
    if (!loaded || entries.empty()) return;
    std::vector<Value> values;
    values.reserve(entries.size() + 1U);
    values.push_back({"Channel latest", std::nullopt, 0U});
    int activeIdx = 0;
    for (size_t i = 0U; i < entries.size(); ++i) {
        values.push_back({entries[i].Label, std::nullopt, 0U});
        if (!state.SelectedReleaseManifestUrl.empty() &&
            entries[i].ManifestUrl == state.SelectedReleaseManifestUrl) {
            activeIdx = static_cast<int>(i + 1U);
        }
    }
    (void)state.TheMenu.ReplaceRowValues("update_version", std::move(values), activeIdx);
    if (state.VersionDropdownOpen) {
        const Row* verRow = state.TheMenu.Find("update_version");
        const int count = verRow != nullptr ? static_cast<int>(verRow->Values.size()) : 1;
        state.VersionDropdownCursor = std::clamp(activeIdx, 0, std::max(0, count - 1));
    }
}

void ApplySelectedTargetVersion(State& state, int chosenIndex) {
    if (!state.DevModeUnlocked) return;
    std::string selectedUrl;
    {
        std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
        if (chosenIndex > 0 && static_cast<size_t>(chosenIndex - 1) < state.ReleaseListEntries.size()) {
            selectedUrl = state.ReleaseListEntries[static_cast<size_t>(chosenIndex - 1)].ManifestUrl;
        }
    }
    (void)state.TheMenu.OverrideAtStart("update_version", chosenIndex);
    state.SelectedReleaseManifestUrl = selectedUrl;
    if (state.Updater != nullptr) {
        state.Updater->SetAllowDowngrade(!selectedUrl.empty());
        if (!selectedUrl.empty()) {
            state.Updater->SetManifestUrl(selectedUrl);
        } else {
            const Row* chanRow = state.TheMenu.Find("update_channel");
            const bool prereleaseChannel = chanRow != nullptr && chanRow->Current == 1;
            state.Updater->SetManifestUrl(ResolveUpdaterManifestUrl(prereleaseChannel, true));
        }
    }
    StarboardCtr::HdRumble::TriggerPreset(
        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.75F, 0.75F, true);
}
#endif

void Apply(State& state, const Change& change) {
    const Row& row = state.TheMenu.Rows()[change.RowIndex];
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    if (row.Key == "update_channel") {
        if (!state.DevModeUnlocked) {
            constexpr int kUnlockTaps = 7;
            ++state.DevUnlockTaps;
            if (state.DevUnlockTaps >= kUnlockTaps) {
                state.DevModeUnlocked = true;
                state.DevUnlockTaps = 0;
                state.DevJustUnlocked = true;
                if (!state.ConfigDirectory.empty()) {
                    WriteSettingFile(state.ConfigDirectory + "dev_mode", std::string("1"));
                }
                StarboardCtr::HdRumble::TriggerPreset(
                    StarboardCtr::HdRumblePreset::SettingsConfirm, 1.0F, 1.0F, true);
                state.TheMenu.ReplaceRowValues(
                    "update_channel",
                    {{"Stable", std::nullopt, 0U}, {"Pre-release", std::string("prerelease"), 0U}}, 0);
                state.TheMenu.SetRowHidden("update_version", false);
                state.TheMenu.SetRowHidden("texcache", false);
                if (state.Updater != nullptr) {
                    state.Updater->SetAllowDowngrade(false);
                }
                StartReleaseListFetch(state);
                state.LogLines.push_back("dev_mode=unlocked");
            }
            return;
        }
        state.DevJustUnlocked = false;
        state.SelectedReleaseManifestUrl.clear();
        if (const Row* verRow = state.TheMenu.Find("update_version"); verRow != nullptr && !verRow->Values.empty()) {
            (void)state.TheMenu.OverrideAtStart("update_version", 0);
        }
        if (!state.ConfigDirectory.empty()) {
            WriteSettingFile(state.ConfigDirectory + "update_url", std::nullopt);
        }
        if (state.Updater != nullptr) {
            state.Updater->SetAllowDowngrade(false);
            state.Updater->SetManifestUrl(ResolveUpdaterManifestUrl(row.Current == 1, true));
        }
    }
    if (row.Key == "update_version") {
        if (!state.DevModeUnlocked) return;
        bool needFetch = false;
        std::string selectedUrl;
        {
            std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
            if (!state.ReleaseListLoaded || state.ReleaseListEntries.empty()) {
                needFetch = !state.ReleaseListLoading;
            } else if (row.Current > 0 && static_cast<size_t>(row.Current - 1) < state.ReleaseListEntries.size()) {
                selectedUrl = state.ReleaseListEntries[static_cast<size_t>(row.Current - 1)].ManifestUrl;
            }
        }
        if (needFetch) {
            StartReleaseListFetch(state);
            return;
        }
        state.SelectedReleaseManifestUrl = selectedUrl;
        if (state.Updater != nullptr) {
            state.Updater->SetAllowDowngrade(!selectedUrl.empty());
            if (!selectedUrl.empty()) {
                state.Updater->SetManifestUrl(selectedUrl);
            } else {
                const Row* chanRow = state.TheMenu.Find("update_channel");
                const bool prereleaseChannel = chanRow != nullptr && chanRow->Current == 1;
                state.Updater->SetManifestUrl(ResolveUpdaterManifestUrl(prereleaseChannel, true));
            }
        }
        return;
    }
    if (row.Key == "check_updates") {
        if (state.Updater == nullptr) return;
        if (state.BackgroundCheckRunning.load(std::memory_order_acquire)) {
            state.UpdaterCancel.store(true, std::memory_order_release);
            JoinUpdaterThread(state);
        }
        SwitchReleaseManifest toInstall{};
        const SwitchUpdaterUiAction action = state.Updater->Activate(&toInstall);
        if (action == SwitchUpdaterUiAction::StartCheck) {
            JoinUpdaterThread(state);
            state.UpdaterCancel.store(false, std::memory_order_release);
            state.UpdaterAutoRestartAt.reset();
            const std::string url = state.Updater->ManifestUrl();
            const std::string nroPath = state.SelfNroPath;
            SwitchUpdaterUiController* controller = state.Updater.get();
            std::atomic<bool>* cancelFlag = &state.UpdaterCancel;
            try {
                state.UpdaterThread = std::thread([controller, url, nroPath, cancelFlag]() {
                    SwitchReleaseManifest fetched{};
                    std::string err;
                    const bool ok = FetchSwitchReleaseManifestHttps(url, fetched, &err, cancelFlag);
                    if (cancelFlag->load(std::memory_order_acquire) && !ok) {
                        controller->OnCancelled();
                        return;
                    }
                    controller->OnCheckCompleted(ok, fetched, err);
                    SwitchReleaseManifest autoInstall{};
                    if (controller->TryStartPendingDownload(&autoInstall)) {
                        const auto onProgress = [](uint64_t downloaded, uint64_t total, void* user) {
                            static_cast<SwitchUpdaterUiController*>(user)->OnDownloadProgress(downloaded, total);
                        };
                        std::string dlErr;
                        const bool dlOk = DownloadAndInstallSwitchUpdateHttps(
                            autoInstall, nroPath, onProgress, controller, &dlErr, cancelFlag);
                        if (cancelFlag->load(std::memory_order_acquire) && !dlOk) {
                            controller->OnCancelled();
                            return;
                        }
                        controller->OnInstallCompleted(dlOk, dlErr);
                    }
                });
                state.LogLines.push_back("check_updates=checking");
            } catch (const std::exception& ex) {
                controller->OnCheckCompleted(false, {}, std::string("could not start update thread: ") + ex.what());
                state.LogLines.push_back("check_updates=thread_error");
            } catch (...) {
                controller->OnCheckCompleted(false, {}, "could not start update thread");
                state.LogLines.push_back("check_updates=thread_error");
            }
        } else if (action == SwitchUpdaterUiAction::StartDownloadAndInstall) {
            JoinUpdaterThread(state);
            state.UpdaterCancel.store(false, std::memory_order_release);
            state.UpdaterAutoRestartAt.reset();
            const std::string nroPath = state.SelfNroPath;
            SwitchUpdaterUiController* controller = state.Updater.get();
            std::atomic<bool>* cancelFlag = &state.UpdaterCancel;
            try {
                state.UpdaterThread = std::thread([controller, toInstall, nroPath, cancelFlag]() {
                    const auto onProgress = [](uint64_t downloaded, uint64_t total, void* user) {
                        static_cast<SwitchUpdaterUiController*>(user)->OnDownloadProgress(downloaded, total);
                    };
                    std::string err;
                    const bool ok =
                        DownloadAndInstallSwitchUpdateHttps(toInstall, nroPath, onProgress, controller, &err, cancelFlag);
                    if (cancelFlag->load(std::memory_order_acquire) && !ok) {
                        controller->OnCancelled();
                        return;
                    }
                    controller->OnInstallCompleted(ok, err);
                });
                state.LogLines.push_back("check_updates=downloading_" + toInstall.Version);
            } catch (const std::exception& ex) {
                controller->OnInstallCompleted(false, std::string("could not start download thread: ") + ex.what());
                state.LogLines.push_back("check_updates=thread_error");
            } catch (...) {
                controller->OnInstallCompleted(false, "could not start download thread");
                state.LogLines.push_back("check_updates=thread_error");
            }
        } else if (action == SwitchUpdaterUiAction::RestartApp) {
            JoinUpdaterThread(state);
            state.UpdaterAutoRestartAt.reset();
            std::string err;
            if (ScheduleSwitchNroReload(state.SelfNroPath.c_str(), &err)) {
                state.UpdaterRestartRequested.store(true, std::memory_order_release);
                state.TheMenu.SetOpen(false);
                state.LogLines.push_back("check_updates=restart");
            } else {
                state.Updater->OnReloadUnavailable(err);
                state.LogLines.push_back("check_updates=manual_relaunch");
            }
        }
        return;
    }
#endif
    if (row.Key == "edit_miis") {
        if (state.MiiEditorPendingFrames == 0 && !state.MiiEditorRequested) {
            // Render two frames showing "Opening..." before Horizon OS launches the applet.
            state.MiiEditorPendingFrames = 2;
            state.LogLines.push_back("edit_miis=open");
        }
        return;
    }
    if (row.Key == "hd_textures") {
        const auto packs = Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().DiscoveredPacks();
        if (!HasTexturePacksInstalled(packs)) {
            // Keep the setting untouched until the player installs a texture pack.
            state.TheMenu.OverrideAtStart(row.Key, row.Configured);
            return;
        }
    }
    if (row.Key == "rebuild_shader_cache") {
        if (!state.ConfigDirectory.empty()) {
            // One-shot marker consumed by the next boot's precompile (removed once
            // the rebuilt pack is on the latest recipe). Older builds wrote
            // config/shader_fast_v8 = "1" here and left it behind, which forced a
            // blocking rebuild on every later update; the boot now cleans that up.
            WriteSettingFile(state.ConfigDirectory + "shader_rebuild_once", std::string("1\n"));
        }
        const uint32_t activeRecipe = ActiveShaderPackRecipeVersion();
        // When upgrading an older pack (v2..v9 -> v10), keep both deko3d-fast.pack
        // AND precompile-fast.stamp untouched so boot reuses 100% of compatible stages
        // and pressing HOME mid-rebuild leaves the working pack intact. Only clear
        // the stamp when already on the latest recipe (or unknown) to force a clean
        // full rebuild while still keeping deko3d-fast.pack intact until atomic swap.
        if (activeRecipe == 0U || activeRecipe >= SettingsMenu::kLatestShaderPackRecipeVersion) {
            std::filesystem::path cacheDir;
#if defined(__SWITCH__)
            cacheDir = std::filesystem::path(StarboardCtr::GetTitleHooks().Identity.SwitchRootDir) / "shadercache";
#else
            if (!state.ConfigDirectory.empty()) {
                std::filesystem::path cfgDir(state.ConfigDirectory);
                if (!cfgDir.has_filename()) {
                    cfgDir = cfgDir.parent_path();
                }
                cacheDir = cfgDir.parent_path() / "shadercache";
            }
#endif
            if (!cacheDir.empty()) {
                std::error_code rmEc;
                std::filesystem::remove(cacheDir / "precompile-fast.stamp", rmEc);
                std::filesystem::remove(cacheDir / "precompile-exact.stamp", rmEc);
            }
        }
        StarboardCtr::HdRumble::TriggerPreset(
            StarboardCtr::HdRumblePreset::SettingsConfirm, 0.80F, 0.80F, true);
        SetStatusToast(state, "Restart to rebuild shaders", 4.0F);
        state.LogLines.push_back("rebuild_shader_cache=1");
        return;
    }
    if (row.Key == "reset_all_settings") {
        state.ConfirmModal.Show(
            ConfirmKind::ResetAll, "Reset all settings",
            "Reset every setting across all tabs to defaults?", "Reset all", true);
        return;
    }
    if (row.Key == "button_mapping") {
        if (state.ControlConfig != nullptr) {
            const auto cfg = state.ControlConfig->Snapshot().Config;
            const auto activePreset = DetectActiveButtonMappingPreset(cfg);
            state.ButtonMapOpen = true;
            state.ButtonMapSingleJoyCon = StarboardCtr::IsSingleSidewaysJoyConActive();
            state.SingleJoyConMap = StarboardCtr::ActiveSingleJoyConMapping();
            state.ButtonMapWaitRelease = true;
            state.ButtonMapPresetFocused = false;
            state.ButtonMapPresetCursor = activePreset.has_value() ? static_cast<int>(*activePreset) : 0;
            state.ButtonMapSelected = 0;
            state.ButtonMapScroll = 0;
            state.ButtonMapCapturing = false;
            state.ButtonMapPendingB = false;
            state.ButtonMapPendingBHoldSec = 0.0;
            state.ButtonMapPrevA = true;
            state.ButtonMapPrevB = false;
            state.ButtonMapPrevX = false;
            state.ButtonMapPrevY = false;
            state.ButtonMapPrevL = false;
            state.ButtonMapPrevR = false;
            state.ButtonMapPrevLeft = false;
            state.ButtonMapPrevRight = false;
            state.ButtonMapPrevMinus = false;
            state.ButtonMapShow3dsDiagram = false;
            state.ButtonMapMoveDir = 0;
            state.ButtonMapMoveSeconds = 0.0;
            state.ButtonMapMoveRepeats = 0;
            state.ButtonMapFeedbackText.clear();
        }
        return;
    }
    if (row.Key == "left_stick_deadzone" || row.Key == "right_stick_deadzone") {
        if (state.ControlConfig != nullptr) {
            const int32_t pct = DeadzonePercentForIndex(row.Current);
            auto cfg = state.ControlConfig->Snapshot().Config;
            if (row.Key == "left_stick_deadzone") {
                cfg.MovementStickDeadZonePercent = pct;
            } else {
                cfg.LookStickDeadZonePercent = pct;
            }
            (void)ApplyControlConfig(state, cfg, row.Key.c_str());
            state.LogLines.push_back(row.Key + "=" + std::to_string(pct));
        }
        return;
    }
    if (const int slot = SavestateSlotIndexFromKey(row.Key); slot >= 0) {
        if (state.Savestates != nullptr) {
            const bool occupied = state.SavestateSlotInfos[static_cast<size_t>(slot)].Occupied;
            if (occupied) {
                const char* slotName = kSavestateSlotLabels[static_cast<size_t>(slot)];
                state.ConfirmModal.Show(
                    ConfirmKind::OverwriteSavestate, "Overwrite save state",
                    std::string("Overwrite ") + slotName + "?", "Overwrite", true,
                    state.TheMenu.Selected(), slot);
            } else {
                QueueInteractiveSavestate(state, SavestateRequestKind::Save, slot);
            }
        }
        return;
    }
    if (IsRewindFilmstripRowKey(row.Key)) {
        if (state.Savestates != nullptr && !state.RewindSnapshots.empty()) {
            const int idx = std::clamp(
                state.RewindSelectedIndex, 0,
                static_cast<int>(state.RewindSnapshots.size()) - 1);
            const auto& info = state.RewindSnapshots[static_cast<size_t>(idx)];
            if (info.Occupied && !info.FilePath.empty()) {
                QueueInteractiveSavestatePath(
                    state, SavestateRequestKind::Load, info.FilePath,
                    "savestate_load=rewind_" + std::to_string(idx));
            }
        }
        return;
    }
    if (row.Key == "language") {
        const Value& chosen = row.Values[static_cast<size_t>(row.Current)];
        if (row.Current == 0 || !chosen.FileText.has_value() || chosen.FileText->empty()) {
            state.SelectedUiLanguageCode = state.AutoLanguageCode.empty()
                                               ? state.ActiveBootLanguageCode
                                               : state.AutoLanguageCode;
        } else {
            state.SelectedUiLanguageCode = *chosen.FileText;
        }
    }
    if (row.Key == "autosave_interval_sec") {
        const int sec = (row.Current >= 0 &&
                         static_cast<size_t>(row.Current) < kAutoSaveIntervalPresetsSec.size())
                            ? kAutoSaveIntervalPresetsSec[static_cast<size_t>(row.Current)]
                            : 0;
        PersistAutoSaveIntervalSeconds(state, sec, /*writeConfig=*/true);
    }
    if (row.Key == "autosave_max_keep") {
        state.AutoSaveMaxKeep = AutoSaveMaxKeepForChoiceIndex(row.Current);
        if (state.Savestates != nullptr) {
            (void)Sm3dlNativeGame::JoinPendingAsyncSavestate();
            (void)state.Savestates->PruneAutoSaves(state.AutoSaveMaxKeep);
            RefreshSavestateSlotCache(state);
        }
    }
    if (row.Key == "autosave_toast") {
        state.AutoSaveToast = (row.Current == 1);
    }
    if (row.Key == "savestate_shortcuts") {
        state.SavestateShortcuts = (row.Current == 1);
    }
    if (row.Key == "menu_combo") {
        state.TheMenu.SetShortcutCombo(
            static_cast<ShortcutCombo>(std::clamp(row.Current, 0, 3)));
    }
    if (row.Key == "mii") {
        if (StarboardCtr::MiiBridge::HasBridgeMiis()) {
            StarboardCtr::MiiBridge::SelectByIndex(static_cast<size_t>(std::max(0, row.Current)));
            (void)StarboardCtr::MiiBridge::SyncKnownDatabaseFile();
        }
    }
    Ab::gState.MenuBits.store(state.TheMenu.MenuBits(), std::memory_order_relaxed);
    Ab::gState.MenuTouched.store(state.TheMenu.TouchedBits(), std::memory_order_relaxed);
    if (row.Key == "fps_counter") state.FpsCounterPosition = std::clamp(row.Current, 0, 2);
    if (row.Key == "gpu_time_overlay") state.GpuTime = row.Current == 1;
    if (row.Key == "clock_overlay") state.ClockOverlay = row.Current == 1;
    if (row.Key == "button_hints") state.ButtonHints = row.Current == 1;
    if (row.Key == "hide_hud") {
        state.HideHud = (row.Current == 0);
        SyncHudSubrowState(state.TheMenu);
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "distance_fog") {
        const uint32_t pct = static_cast<uint32_t>(std::clamp(row.Current, 0, 10) * 10);
        state.DistanceFogPercent = pct;
        Sm3dlNativeGame::SetPicaDistanceFogStrengthPercent(pct);
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "fxaa") {
        Fast::Deko3d::SetLiveDeko3dPostAaModeOverride(AntiAliasingDeko3dPostAaOverrideForIndex(row.Current));
        Fast::Deko3d::SetLiveDeko3dMsaaModeOverride(AntiAliasingDeko3dMsaaOverrideForIndex(row.Current));
        if (!state.ConfigDirectory.empty()) {
            const auto files = AntiAliasingConfigFilesForIndex(row.Current);
            WriteSettingFile(state.ConfigDirectory + "fxaa", files.FxaaFileText);
            WriteSettingFile(state.ConfigDirectory + "deko3d_msaa", files.Deko3dMsaaFileText);
        }
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "post_grade" || row.Key == "post_bloom" || row.Key == "post_ao") {
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "texture_upscaling") {
        if (!state.ConfigDirectory.empty()) {
            const auto files = TextureUpscalingConfigFilesForIndex(row.Current, false);
            WriteSettingFile(state.ConfigDirectory + "gpu_scaleforce", files.ScaleForce);
            WriteSettingFile(state.ConfigDirectory + "gpu_scaleforce_2d", files.ScaleForce2d);
            if (files.ScaleForceScale.has_value()) {
                WriteSettingFile(state.ConfigDirectory + "gpu_scaleforce_scale", files.ScaleForceScale);
            }
        }
    }
    if (row.Key == "display_brightness") {
        const int8_t pct = DisplayBrightnessPercentForIndex(row.Current);
        state.DisplayBrightnessPercent = pct;
        Fast::Deko3d::SetDisplayBrightnessPercent(pct);
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "color_profile") {
        const uint8_t profile = static_cast<uint8_t>(std::clamp(row.Current, 0, 3));
        state.DisplayColorProfile = profile;
        Fast::Deko3d::SetDisplayColorProfile(profile);
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "screen_scale") {
        const uint8_t pct = DisplayScreenScalePercentForIndex(row.Current);
        state.DisplayScreenScalePercent = pct;
        Fast::Deko3d::SetDisplayScreenScalePercent(pct);
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "handheld_gpu") {
        state.HandheldGpuMode.store(static_cast<uint8_t>(std::clamp(row.Current, 0, 3)),
                                    std::memory_order_release);
    }
    if (row.Key == "handheld_ram") {
        state.HandheldRamMode.store(static_cast<uint8_t>(std::clamp(row.Current, 0, 2)),
                                    std::memory_order_release);
    }
    if (row.Key == "texcache") {
        Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetTextureCacheEnabled(row.Current == 1);
    }
    if (row.Key == "hd_textures") {
        const uint8_t shift = (row.Current == 1) ? 1U : 0U;
        state.HdTextureScaleShift = shift;
        Fast::Deko3d::SetTexturePackDownscaleShift(shift);
        Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetDownscaleShift(shift);
        if (!state.ConfigDirectory.empty()) {
            if (row.Current == 0) {
                WriteSettingFile(state.ConfigDirectory + "hd_textures", std::string("0"));
            } else if (row.Current == 1) {
                WriteSettingFile(state.ConfigDirectory + "hd_textures", std::nullopt);
                WriteSettingFile(state.ConfigDirectory + "hd_texture_scale", std::string("half"));
            } else {
                WriteSettingFile(state.ConfigDirectory + "hd_textures", std::nullopt);
                WriteSettingFile(state.ConfigDirectory + "hd_texture_scale", std::nullopt);
            }
        }
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "motion_controls") {
        state.MotionControls = row.Current == 1;
        SyncCameraMotionSubrowVisibility(state.TheMenu);
    }
    if (row.Key == "camera_zoom") {
        constexpr std::array<float, 4> kZooms{1.15F, 1.0F, 0.88F, 0.78F};
        state.CameraZoom = kZooms[static_cast<size_t>(std::clamp(row.Current, 0, 3))];
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "camera_pitch") state.CameraPitch = row.Current == 1;
    if (row.Key == "rstick_camera") {
        state.RightStickCamera = row.Current == 1;
        SyncCameraRightStickSubrowState(state.TheMenu);
    }
    if (row.Key == "invert_camera") {
        state.InvertCameraX = (row.Current == 1 || row.Current == 3);
        state.InvertCameraY = (row.Current == 2 || row.Current == 3);
    }
    if (row.Key == "invert_aim") {
        state.InvertAimX = (row.Current == 1 || row.Current == 3);
        state.InvertAimY = (row.Current == 2 || row.Current == 3);
    }
    if (row.Key == "gyro_sensitivity") {
        constexpr std::array<float, 3> kGyro{0.65F, 1.0F, 1.45F};
        state.GyroSensitivity = kGyro[static_cast<size_t>(std::clamp(row.Current, 0, 2))];
    }
    if (row.Key == "invert_gyro") {
        state.InvertGyroX = (row.Current == 1 || row.Current == 3);
        state.InvertGyroY = (row.Current == 2 || row.Current == 3);
    }
    if (DispatchTitleHookSettingChange(row, StarboardCtr::GetTitleHooks()) &&
        row.Source == RowSource::TitleSetting) {
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "rumble") {
        const auto strength = static_cast<StarboardCtr::RumbleStrength>(
            std::clamp(row.Current, 0, 3));
        StarboardCtr::HdRumble::SetStrength(strength);
        if (strength != StarboardCtr::RumbleStrength::Off) {
            StarboardCtr::HdRumble::TriggerPreset(
                StarboardCtr::HdRumblePreset::SettingsConfirm, 1.0F, 1.0F, true);
        }
    }
    if (row.Key == "hud_scale") {
        const int clamped = std::clamp(row.Current, 0, static_cast<int>(kCtrHudScalePresetCount) - 1);
        const char* modeFile = state.DockedMode ? "hud_scale_docked" : "hud_scale_handheld";
        if (state.DockedMode) {
            state.HudScaleDockedIdx = clamped;
        } else {
            state.HudScaleHandheldIdx = clamped;
        }
        if (!state.ConfigDirectory.empty()) {
            WriteSettingFile(state.ConfigDirectory + modeFile, state.TheMenu.FileText(change.RowIndex));
        }
        BumpLiveDisplayRevision(state);
        std::string value = row.Values[static_cast<size_t>(clamped)].Name;
        std::replace(value.begin(), value.end(), ' ', '_');
        state.LogLines.push_back(std::string(modeFile) + "=" + value);
        return;
    }
    if (row.Key == "bottom_screen_style") {
        state.BottomScreenStyle = row.Current;
        BumpLiveDisplayRevision(state);
    }
    if (row.Key == "interp_weak_pairs") SetSm3dlPicaVisualWeakPairPolicy(row.Current);
    if (row.Key == "depth_prepass") SetSm3dlPicaDepthPrepassMenuValue(row.Current);
    if (row.Key == "audio_volume") {
        SetHostAudioVolumePercent(row.Current * 10);
    }
    if (row.Key == "audio_music_volume") {
        SetDspMusicVolumePercent(row.Current * 10);
    }
    if (row.Key == "audio_sfx_volume") {
        SetDspSfxVolumePercent(row.Current * 10);
        SetHostAudioSfxVolumePercent(row.Current * 10);
    }
    if (row.Key == "audio_target_frames") {
        SetHostAudioTargetFramesOverride(row.Current == 0   ? 4800
                                         : row.Current == 1 ? 2880
                                                            : 1920);
    }
    if (row.Key == "gw_cheat_mismatch") {
        return;
    }
    if (row.Key.rfind("gw_cheat_", 0U) == 0U) {
        const size_t idx = static_cast<size_t>(std::strtoull(row.Key.c_str() + 9U, nullptr, 10));
        const auto& entries = state.GatewayCheats.Entries();
        if (idx < entries.size() && (entries[idx].StaticCodePatch || entries[idx].HitCodePatch)) {
            state.TheMenu.OverrideAtStart(row.Key, 0);
            state.GatewayCheats.SetEnabled(idx, false);
            return;
        }
        state.GatewayCheats.SetEnabled(idx, row.Current == 1);
        if (!state.ConfigDirectory.empty()) {
            std::string enabledList;
            for (const auto& entry : state.GatewayCheats.Entries()) {
                if (entry.Enabled) {
                    enabledList += entry.Name;
                    enabledList.push_back('\n');
                }
            }
            WriteSettingFile(state.ConfigDirectory + "gateway_cheats",
                             enabledList.empty() ? std::nullopt : std::optional<std::string>(enabledList));
        }
        state.LogLines.push_back(row.Key + "=" + (row.Current == 1 ? "on" : "off"));
        return;
    }
    if (!state.ConfigDirectory.empty() && !row.File.empty()) {
        WriteSettingFile(state.ConfigDirectory + row.File, state.TheMenu.FileText(change.RowIndex));
    }
    if (row.Key == "code_patch_enabled") {
        state.CodePatchReloadUnavailable = false;
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
        if (row.Current != row.Configured) {
            SetStatusToast(state, "Press X to restart now", 4.0F);
        }
#endif
    }
    std::string value = row.Values[static_cast<size_t>(row.Current)].Name;
    std::replace(value.begin(), value.end(), ' ', '_');
    state.LogLines.push_back(row.Key + "=" + value);
}

void CycleTexturePackQuality(State& state, int delta) {
    const auto& rows = state.TheMenu.Rows();
    for (size_t i = 0U; i < rows.size(); ++i) {
        if (rows[i].Key != "hd_textures" || rows[i].Values.empty()) continue;
        const int count = static_cast<int>(rows[i].Values.size());
        const int nextMode = (rows[i].Current + delta + count) % count;
        if (nextMode == rows[i].Current) return;
        if (!state.TheMenu.OverrideAtStart("hd_textures", nextMode)) return;
        try {
            Apply(state, Change{i, nextMode});
        } catch (const std::exception& error) {
            std::fprintf(stderr, "SM3DL_SETTINGS_MENU hd_textures quality change failed: %s\n", error.what());
        }
        StarboardCtr::HdRumble::TriggerPreset(
            StarboardCtr::HdRumblePreset::SettingsConfirm, 0.75F, 0.75F, true);
        return;
    }
}

void UpdateTexturePacks(State& state, const Buttons& buttons, double seconds) {
    const bool showHdHud = SettingsMenu::ShouldShowCodePatchHdHudInTexturePacks(
        state.TheMenu, state.CodePatchActiveAtBoot, state.CodePatchHdHudAvailable);
    const int packCount = static_cast<int>(state.TexPackItems.size());
    const int itemCount = packCount + (showHdHud ? 1 : 0);
    if (itemCount <= 0) {
        state.TexPackOpen = false;
        state.TexPackWaitRelease = false;
        state.TexPackGrabbed = false;
        state.TexPackPreGrabOrder.clear();
        return;
    }
    if (state.TexPackWaitRelease) {
        const bool anyDown = buttons.A || buttons.B || buttons.X || buttons.Y ||
                             buttons.L || buttons.R || buttons.ZL || buttons.ZR ||
                             buttons.Up || buttons.Down || buttons.Left || buttons.Right ||
                             buttons.Key;
        if (!anyDown) {
            state.TexPackWaitRelease = false;
        }
        state.TexPackPrevA = buttons.A;
        state.TexPackPrevB = buttons.B;
        state.TexPackPrevX = buttons.X;
        state.TexPackPrevY = buttons.Y;
        state.TexPackPrevL = buttons.L;
        state.TexPackPrevR = buttons.R;
        state.TexPackPrevLeft = buttons.Left;
        state.TexPackPrevRight = buttons.Right;
        state.TexPackMoveDir = 0;
        state.TexPackMoveSeconds = 0.0;
        state.TexPackMoveRepeats = 0;
        return;
    }

    const int dir = buttons.Up == buttons.Down ? 0 : (buttons.Up ? -1 : 1);
    bool moveStep = false;
    if (dir == 0 || dir != state.TexPackMoveDir) {
        state.TexPackMoveSeconds = 0.0;
        state.TexPackMoveRepeats = 0;
        moveStep = (dir != 0);
    } else {
        state.TexPackMoveSeconds += std::min(seconds, 0.25);
        const double due = Menu::kRepeatDelay + Menu::kRepeatPeriod * state.TexPackMoveRepeats;
        if (state.TexPackMoveSeconds >= due - 1.0e-6) {
            ++state.TexPackMoveRepeats;
            moveStep = true;
        }
    }
    state.TexPackMoveDir = dir;

    const bool aEdge = buttons.A && !state.TexPackPrevA;
    const bool bEdge = buttons.B && !state.TexPackPrevB;
    const bool xEdge = buttons.X && !state.TexPackPrevX;
    const bool yEdge = buttons.Y && !state.TexPackPrevY;
    const bool lEdge = buttons.L && !state.TexPackPrevL;
    const bool rEdge = buttons.R && !state.TexPackPrevR;
    const bool leftEdge = buttons.Left && !state.TexPackPrevLeft;
    const bool rightEdge = buttons.Right && !state.TexPackPrevRight;
    state.TexPackPrevA = buttons.A;
    state.TexPackPrevB = buttons.B;
    state.TexPackPrevX = buttons.X;
    state.TexPackPrevY = buttons.Y;
    state.TexPackPrevL = buttons.L;
    state.TexPackPrevR = buttons.R;
    state.TexPackPrevLeft = buttons.Left;
    state.TexPackPrevRight = buttons.Right;

    state.TexPackSelected = std::clamp(state.TexPackSelected, 0, itemCount - 1);
    const bool focusedIsHdHud = showHdHud && (state.TexPackSelected == packCount);

    if (state.TexPackGrabbed) {
        if (bEdge || buttons.Key) {
            if (!state.TexPackPreGrabOrder.empty()) {
                state.TexPackItems = state.TexPackPreGrabOrder;
                state.TexPackSelected = std::clamp(
                    state.TexPackPreGrabSelected, 0,
                    std::max(0, static_cast<int>(state.TexPackItems.size()) - 1));
                state.TexPackTogglePos.resize(state.TexPackItems.size());
                for (size_t i = 0U; i < state.TexPackItems.size(); ++i) {
                    state.TexPackTogglePos[i] = state.TexPackItems[i].Enabled ? 1.0F : 0.0F;
                }
            }
            state.TexPackGrabbed = false;
            state.TexPackPreGrabOrder.clear();
        } else if (aEdge || yEdge) {
            const bool orderChanged = (state.TexPackItems != state.TexPackPreGrabOrder);
            state.TexPackGrabbed = false;
            state.TexPackPreGrabOrder.clear();
            if (orderChanged) {
                SaveAndApplyTexturePackPreferences(state);
                SetStatusToast(state, "Texture pack order updated", 2.4F);
            } else {
                StarboardCtr::HdRumble::TriggerPreset(
                    StarboardCtr::HdRumblePreset::SettingsConfirm, 0.55F, 0.55F, true);
            }
        } else if (moveStep && packCount > 1) {
            const int target = state.TexPackSelected + dir;
            if (target >= 0 && target < packCount) {
                const size_t cur = static_cast<size_t>(state.TexPackSelected);
                const size_t dst = static_cast<size_t>(target);
                std::swap(state.TexPackItems[cur], state.TexPackItems[dst]);
                if (state.TexPackTogglePos.size() == state.TexPackItems.size()) {
                    std::swap(state.TexPackTogglePos[cur], state.TexPackTogglePos[dst]);
                }
                state.TexPackSelected = target;
                StarboardCtr::HdRumble::TriggerPreset(
                    StarboardCtr::HdRumblePreset::SettingsConfirm, 0.38F, 0.38F, true);
            }
        }
        return;
    }

    if (bEdge || buttons.Key) {
        state.TexPackOpen = false;
        state.TexPackWaitRelease = true;
        state.TexPackGrabbed = false;
        state.TexPackPreGrabOrder.clear();
        state.PrevMenuHdTexturesA = true;
        state.LogLines.push_back("texture_packs=close");
        FlushPendingTexturePackFile(state);
    } else if ((lEdge || rEdge || leftEdge || rightEdge) && packCount > 0) {
        CycleTexturePackQuality(state, (rEdge || rightEdge) ? 1 : -1);
    } else if (xEdge) {
        const bool pendingHdHudRestart = SettingsMenu::HasPendingCodePatchHdHudRestart(
            state.TheMenu, state.CodePatchActiveAtBoot, state.CodePatchHdHudAvailable,
            state.CodePatchHdHudActiveAtBoot, state.CodePatchHdHudEnabled);
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
        if (pendingHdHudRestart && !state.CodePatchReloadUnavailable) {
            FlushPendingTexturePackFile(state);
            std::string err;
            if (ScheduleSwitchNroReload(state.SelfNroPath.c_str(), &err)) {
                state.UpdaterRestartRequested.store(true, std::memory_order_release);
                state.TexPackOpen = false;
                state.TheMenu.SetOpen(false);
                SetStatusToast(state, "Restarting...", 3.0F);
                state.LogLines.push_back("code_patch_hd_hud=restart");
            } else {
                state.CodePatchReloadUnavailable = true;
                SetStatusToast(state, "Restart manually to apply", 4.0F);
                state.LogLines.push_back("code_patch_hd_hud=manual_relaunch");
            }
            return;
        }
#else
        (void)pendingHdHudRestart;
#endif
        bool anyDisabled = false;
        for (const auto& item : state.TexPackItems) {
            if (!item.Enabled) {
                anyDisabled = true;
                break;
            }
        }
        if (packCount >= 2 || anyDisabled) {
            ResetTexturePackPreferences(state, true);
        }
    } else if (yEdge && !focusedIsHdHud && packCount >= 2) {
        state.TexPackGrabbed = true;
        state.TexPackPreGrabOrder = state.TexPackItems;
        state.TexPackPreGrabSelected = state.TexPackSelected;
        StarboardCtr::HdRumble::TriggerPreset(
            StarboardCtr::HdRumblePreset::SettingsConfirm, 0.45F, 0.45F, true);
    } else if (moveStep && itemCount > 1) {
        state.TexPackSelected =
            (state.TexPackSelected + (dir > 0 ? 1 : (itemCount - 1))) % itemCount;
    } else if (aEdge) {
        if (focusedIsHdHud) {
            state.CodePatchHdHudEnabled = !state.CodePatchHdHudEnabled;
            state.CodePatchReloadUnavailable = false;
            if (!state.ConfigDirectory.empty()) {
                WriteSettingFile(state.ConfigDirectory + "code_patch_hd_hud",
                                 std::string(state.CodePatchHdHudEnabled ? "1" : "0"));
            }
            StarboardCtr::HdRumble::TriggerPreset(
                StarboardCtr::HdRumblePreset::SettingsConfirm, 0.75F, 0.75F, true);
            state.LogLines.push_back(std::string("code_patch_hd_hud=") +
                                     (state.CodePatchHdHudEnabled ? "on" : "off"));
        } else {
            const size_t idx = static_cast<size_t>(state.TexPackSelected);
            state.TexPackItems[idx].Enabled = !state.TexPackItems[idx].Enabled;
            SaveAndApplyTexturePackPreferences(state);
        }
    }
}

} // namespace

void SetGameLanguageContext(std::vector<GameLanguage> available,
                            std::string activeBootCode,
                            std::string activeBootLabel,
                            std::string activeUiCode,
                            std::string autoUiCode) {
    State& state = Get();
    state.AvailableLanguages = std::move(available);
    state.ActiveBootLanguageCode = activeBootCode.empty() ? "en" : std::move(activeBootCode);
    state.ActiveBootLanguageLabel = activeBootLabel.empty() ? "English" : std::move(activeBootLabel);
    if (!autoUiCode.empty()) {
        state.AutoLanguageCode = std::move(autoUiCode);
    } else {
        const GameLanguage bootLang{state.ActiveBootLanguageCode, state.ActiveBootLanguageLabel, 1U};
        state.AutoLanguageCode = ResolveUiLanguageCode(bootLang, "", QuerySwitchSystemLanguageId());
    }
    if (!activeUiCode.empty()) {
        state.SelectedUiLanguageCode = std::move(activeUiCode);
    } else {
        state.SelectedUiLanguageCode = state.ActiveBootLanguageCode;
    }
}

void SetCodePatchContext(bool available, bool activeAtBoot, std::string label,
                         std::string variant, bool hdHudAvailable,
                         bool hdHudActiveAtBoot) {
    State& state = Get();
    state.CodePatchAvailable = available;
    state.CodePatchActiveAtBoot = available && activeAtBoot;
    state.CodePatchHdHudAvailable = available && hdHudAvailable;
    state.CodePatchHdHudActiveAtBoot = available && activeAtBoot && hdHudActiveAtBoot;
    state.CodePatchLabel = label.empty() ? std::string("Code Patch") : std::move(label);
    state.CodePatchVariant = available ? std::move(variant) : std::string{};
}

void SetGatewayCheatContext(std::optional<uint64_t> titleId, uint32_t codeStart, uint32_t codeEnd) {
    State& state = Get();
    state.GatewayTitleId = titleId;
    state.GatewayCodeStart = codeStart;
    state.GatewayCodeEnd = codeEnd;
    state.GatewayCheats.ConfigureCodeRange(codeStart, codeEnd);
}

CtrGatewayCheats& GatewayCheats() { return Get().GatewayCheats; }

void PreloadBeforeWindow(const std::filesystem::path& romfsImage, uint64_t romfsOffset, uint64_t romfsSize) {
    if (!romfsImage.empty()) {
        try {
            PreloadGameFontsFromRomFs(romfsImage, romfsOffset, romfsSize);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "SM3DL_SETTINGS_MENU font preload failed: %s\n", error.what());
        }
    }
    BodyFontScriptNeeds needed{};
    const char* source = "none";
    PreloadBodyFontBytes(needed, source);
}

void Init(const std::filesystem::path& romfsImage, uint64_t romfsOffset, uint64_t romfsSize) {
    State& state = Get();
    if (state.Initialised) return;
    state.Initialised = true;
    {
        std::lock_guard<std::mutex> lock(TitleGameData().Mutex);
        TitleGameData().Image = romfsImage;
        TitleGameData().Offset = romfsOffset;
        TitleGameData().Size = romfsSize;
    }
#if defined(__SWITCH__)
    state.DockedMode = (appletGetOperationMode() == AppletOperationMode_Console);
#else
    state.DockedMode = true;
#endif
    {
        const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
        (void)titleId;
        std::filesystem::path cheatsDir;
        std::filesystem::path rootFallback;
        bool mayHaveCheats = true;
#if defined(__SWITCH__)
        cheatsDir = titleId.SwitchPath("cheats");
        rootFallback = titleId.SwitchPath("cheats.txt");
        mayHaveCheats = Sm3dlNativeGame::SwitchBootRootEntryPresent("cheats") ||
                        Sm3dlNativeGame::SwitchBootRootEntryPresent("cheats.txt");
#else
        if (const char* envDir = std::getenv("STARBOARD_CHEATS_DIR"); envDir != nullptr && envDir[0] != '\0') {
            cheatsDir = envDir;
        } else if (const char* cfgDir = std::getenv("SM3DL_SETTINGS_MENU_CONFIG_DIR");
                   cfgDir != nullptr && cfgDir[0] != '\0') {
            const std::filesystem::path parent = std::filesystem::path(cfgDir).parent_path();
            cheatsDir = parent / "cheats";
            rootFallback = parent / "cheats.txt";
        }
#endif
        if (mayHaveCheats &&
            state.GatewayCheats.LoadFromDiscovery(cheatsDir, rootFallback, state.GatewayTitleId,
                                                  state.GatewayCodeStart, state.GatewayCodeEnd)) {
            if (const auto saved = ReadMultilineSetting("gateway_cheats", "SM3DL_GATEWAY_CHEATS");
                saved.has_value() && !saved->empty()) {
                std::unordered_set<std::string> enabled;
                size_t p = 0U;
                while (p < saved->size()) {
                    size_t e = saved->find('\n', p);
                    if (e == std::string::npos) e = saved->size();
                    std::string line = saved->substr(p, e - p);
                    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
                    if (!line.empty()) enabled.insert(std::move(line));
                    p = e < saved->size() ? e + 1U : saved->size();
                }
                state.GatewayCheats.ApplyEnabledSet(enabled);
            }
            std::fprintf(stderr, "STARBOARD_CHEATS loaded=%zu file=%s\n",
                         state.GatewayCheats.Entries().size(),
                         state.GatewayCheats.Discovery().SelectedFile.string().c_str());
        } else if (state.GatewayCheats.Discovery().MismatchedTitleIdFiles > 0U) {
            std::fprintf(stderr, "STARBOARD_CHEATS mismatched=%zu expected=%s.txt\n",
                         state.GatewayCheats.Discovery().MismatchedTitleIdFiles,
                         state.GatewayCheats.Discovery().ExpectedTitleIdHex.c_str());
        }
    }
    state.TheMenu = Menu(MakeRows());
    {
        const bool deadzoneHidden = (state.ControlConfig == nullptr);
        (void)state.TheMenu.SetRowHidden("left_stick_deadzone", deadzoneHidden);
        (void)state.TheMenu.SetRowHidden("right_stick_deadzone", deadzoneHidden);
    }
    SyncHudSubrowState(state.TheMenu);
    SyncCameraMotionSubrowVisibility(state.TheMenu);
    SyncCameraRightStickSubrowState(state.TheMenu);
    ApplySavestateSubViewVisibility(state.TheMenu, state.Savestates != nullptr, state.ActiveSavestateSubView);
    if (const Row* row = state.TheMenu.Find("fps_counter")) {
        state.FpsCounterPosition = std::clamp(row->Current, 0, 2);
    }
    if (const Row* row = state.TheMenu.Find("gpu_time_overlay")) state.GpuTime = row->Current == 1;
    if (const Row* row = state.TheMenu.Find("clock_overlay")) state.ClockOverlay = row->Current == 1;
    const auto& titleHooks = StarboardCtr::GetTitleHooks();
    if (titleHooks.ShowMotionSettings) {
        if (const Row* row = state.TheMenu.Find("motion_controls")) state.MotionControls = row->Current == 1;
    } else {
        state.MotionControls = false;
    }
    if (const Row* row = state.TheMenu.Find("camera_zoom")) {
        constexpr std::array<float, 4> kZooms{1.15F, 1.0F, 0.88F, 0.78F};
        state.CameraZoom = kZooms[static_cast<size_t>(std::clamp(row->Current, 0, 3))];
    }
    if (const Row* row = state.TheMenu.Find("camera_pitch")) state.CameraPitch = row->Current == 1;
    if (const Row* row = state.TheMenu.Find("rstick_camera")) state.RightStickCamera = row->Current == 1;
    if (const Row* row = state.TheMenu.Find("invert_camera")) {
        state.InvertCameraX = (row->Current == 1 || row->Current == 3);
        state.InvertCameraY = (row->Current == 2 || row->Current == 3);
    }
    {
        const auto initProfile = titleHooks.SelectProfile != nullptr
                                     ? titleHooks.SelectProfile(std::nullopt)
                                     : SelectCtrTitleProfile(std::nullopt);
        if (ShowRightStickAimInvertRows(initProfile.RightStickTurnsCamera,
                                        titleHooks.ShowMotionSettings)) {
            if (const Row* row = state.TheMenu.Find("invert_aim")) {
                state.InvertAimX = (row->Current == 1 || row->Current == 3);
                state.InvertAimY = (row->Current == 2 || row->Current == 3);
            }
        } else {
            state.InvertAimX = false;
            state.InvertAimY = false;
        }
    }
    if (const Row* row = state.TheMenu.Find("gyro_sensitivity")) {
        constexpr std::array<float, 3> kGyro{0.65F, 1.0F, 1.45F};
        state.GyroSensitivity = kGyro[static_cast<size_t>(std::clamp(row->Current, 0, 2))];
    }
    if (const Row* row = state.TheMenu.Find("invert_gyro")) {
        state.InvertGyroX = (row->Current == 1 || row->Current == 3);
        state.InvertGyroY = (row->Current == 2 || row->Current == 3);
    }
    DispatchTitleHookInitialSettings(state.TheMenu, StarboardCtr::GetTitleHooks());
    if (const Row* row = state.TheMenu.Find("rumble")) {
        StarboardCtr::HdRumble::SetStrength(static_cast<StarboardCtr::RumbleStrength>(
            std::clamp(row->Current, 0, 3)));
    }
    {
        // HUD relocation stays ON by default while honoring manual config/hud_overlay=0 on disk.
        const auto hudOverlayText = ReadSetting("hud_overlay", "SM3DL_HUD_OVERLAY");
        state.HudOverlay =
            !hudOverlayText.has_value() || hudOverlayText->empty() || (*hudOverlayText)[0] != '0';
    }
    if (const Row* row = state.TheMenu.Find("hide_hud")) state.HideHud = (row->Current == 0);
    if (titleHooks.ShowDistanceFogSetting) {
        if (const Row* row = state.TheMenu.Find("distance_fog")) {
            const uint32_t pct = static_cast<uint32_t>(std::clamp(row->Current, 0, 10) * 10);
            state.DistanceFogPercent = pct;
            Sm3dlNativeGame::SetPicaDistanceFogStrengthPercent(pct);
        }
    } else {
        state.DistanceFogPercent = 100U;
        Sm3dlNativeGame::SetPicaDistanceFogStrengthPercent(100U);
    }
    if (const Row* row = state.TheMenu.Find("hd_textures")) {
        const uint8_t shift = (row->Current == 1) ? 1U : 0U;
        state.HdTextureScaleShift = shift;
        Fast::Deko3d::SetTexturePackDownscaleShift(shift);
        Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetDownscaleShift(shift);
    }
    if (const Row* row = state.TheMenu.Find("handheld_gpu")) {
        state.HandheldGpuMode.store(static_cast<uint8_t>(std::clamp(row->Current, 0, 3)),
                                    std::memory_order_release);
    }
    if (const Row* row = state.TheMenu.Find("handheld_ram")) {
        state.HandheldRamMode.store(static_cast<uint8_t>(std::clamp(row->Current, 0, 2)),
                                    std::memory_order_release);
    }
    if (const Row* row = state.TheMenu.Find("texcache")) {
        Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetTextureCacheEnabled(row->Current == 1);
    }
    if (const Row* row = state.TheMenu.Find("display_brightness")) {
        const int8_t pct = DisplayBrightnessPercentForIndex(row->Current);
        state.DisplayBrightnessPercent = pct;
        Fast::Deko3d::SetDisplayBrightnessPercent(pct);
    }
    if (const Row* row = state.TheMenu.Find("color_profile")) {
        const uint8_t profile = static_cast<uint8_t>(std::clamp(row->Current, 0, 3));
        state.DisplayColorProfile = profile;
        Fast::Deko3d::SetDisplayColorProfile(profile);
    }
    if (const Row* row = state.TheMenu.Find("screen_scale")) {
        const uint8_t pct = DisplayScreenScalePercentForIndex(row->Current);
        state.DisplayScreenScalePercent = pct;
        Fast::Deko3d::SetDisplayScreenScalePercent(pct);
    }
    if (const auto packPrefsText = ReadMultilineSetting("texture_packs", "SM3DL_TEXTURE_PACKS");
        packPrefsText.has_value()) {
        Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().SetPackPreferences(
            Sm3dl::Renderer::ParseTexturePackPreferences(*packPrefsText));
    }
    // AutoSaveIntervalSeconds and AutoSaveMaxKeep were parsed cleanly in MakeRows().
    if (const Row* row = state.TheMenu.Find("savestate_shortcuts")) {
        state.SavestateShortcuts = row->Current == 1;
    }
    if (const Row* row = state.TheMenu.Find("menu_combo")) {
        state.TheMenu.SetShortcutCombo(
            static_cast<ShortcutCombo>(std::clamp(row->Current, 0, 3)));
    }
    // Defer savestate directory scan until the user opens the Save states tab
    // so neither boot nor opening Settings onto other tabs stalls on microSD.
    state.SavestateSlotsDirty.store(true, std::memory_order_release);
    if (const Row* row = state.TheMenu.Find("bottom_screen_style")) state.BottomScreenStyle = row->Current;
    if (const Row* row = state.TheMenu.Find("audio_volume")) {
        SetHostAudioVolumePercent(row->Current * 10);
    }
    if (const Row* row = state.TheMenu.Find("audio_music_volume")) {
        SetDspMusicVolumePercent(row->Current * 10);
    }
    if (const Row* row = state.TheMenu.Find("audio_sfx_volume")) {
        SetDspSfxVolumePercent(row->Current * 10);
        SetHostAudioSfxVolumePercent(row->Current * 10);
    }
    // Without this a saved "off" showed as off in the menu while the hints
    // were drawn until the row was turned twice.
    if (const Row* row = state.TheMenu.Find("button_hints")) state.ButtonHints = row->Current == 1;
    {
        // On without a file; a file that starts with 0 turns it off.
        const auto pause = ReadSetting("menu_pause", "SM3DL_MENU_PAUSE");
        state.PauseGame = !pause.has_value() || pause->empty() || (*pause)[0] != '0';
    }
#if defined(__SWITCH__)
    // config/shader_fast without shadercache/deko3d-fast.pack drew nothing
    // (every fast fragment stage missing; seen in the emulator, 2026-11-29):
    // the exact shaders are used instead, as if the row had been turned off
    // (the file stays as it is; the deko3d store reads the exact pack when
    // the mode turns).
    const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
    if (const Row* row = state.TheMenu.Find("shader_fast"); row != nullptr && row->Configured == 1) {
        // With the console compiler (Fast::Deko3d::ShaderCompilerOnConsole)
        // the fast texts are compiled when missing, so no pack is needed.
        std::FILE* pack = std::fopen(titleId.SwitchPath("shadercache/deko3d-fast.pack").c_str(), "rb");
        if (pack != nullptr) {
            std::fclose(pack);
        } else if (Fast::Deko3d::ShaderCompilerOnConsole()) {
            std::fprintf(stderr, "SM3DL_SETTINGS_MENU shader_fast without deko3d-fast.pack: compiled on the console\n");
        } else if (state.TheMenu.OverrideAtStart("shader_fast", 0)) {
            Ab::gState.MenuBits.store(state.TheMenu.MenuBits(), std::memory_order_relaxed);
            Ab::gState.MenuTouched.store(state.TheMenu.TouchedBits(), std::memory_order_relaxed);
            std::fprintf(stderr, "SM3DL_SETTINGS_MENU shader_fast is on but deko3d-fast.pack is missing: exact shaders\n");
        }
    }
    state.ConfigDirectory = titleId.SwitchConfigDir();
    LoadSingleJoyConMapping(state);
    if (Sm3dlNativeGame::SwitchBootConfigFilePresent("settings_menu_script")) {
        if (std::ifstream script(titleId.SwitchConfigPath("settings_menu_script")); script) {
            std::stringstream text;
            text << script.rdbuf();
            state.Script = ParseScript(text.str());
        }
    }
#if defined(SM3DL_ENABLE_SWITCH_UPDATER)
    {
        const Row* channelRow = state.TheMenu.Find("update_channel");
        const bool prereleaseChannel =
            state.DevModeUnlocked && channelRow != nullptr && channelRow->Current == 1;
        const std::string manifestUrl = ResolveUpdaterManifestUrl(prereleaseChannel);
        const std::string appVersion =
#if defined(SM3DL_SWITCH_APP_VERSION)
            SM3DL_SWITCH_APP_VERSION;
#else
            "0.1.0";
#endif
        state.Updater = std::make_unique<SwitchUpdaterUiController>(
            SwitchInstalledVersion{appVersion, kSm3dlWholeAotPluginAbiV2,
                                   NativeA32Memory::WriteObservationAbiVersion()},
            manifestUrl);
        // Only allow downgrades when the player explicitly selects an older
        // target release in the developer Release Picker; Stable and Pre-release
        // channels remain strictly upgrade-only.
        state.Updater->SetAllowDowngrade(false);
        // Optional silent background update check at launch (default ON).
        const Row* autoRow = state.TheMenu.Find("auto_update_check");
        const bool autoCheckEnabled = autoRow != nullptr && autoRow->Current == 1;
        const bool explicitUrlOverride = ReadSetting("update_url", nullptr).has_value();
        const bool benchReturnActive = ReadSetting("bench_return_nro", nullptr).has_value();
        if (autoCheckEnabled && ValidateSwitchReleaseUrl(manifestUrl) &&
            ((state.Script.empty() && !benchReturnActive) || explicitUrlOverride)) {
            state.UpdaterCancel.store(false, std::memory_order_release);
            state.BackgroundCheckRunning.store(true, std::memory_order_release);
            SwitchUpdaterUiController* controller = state.Updater.get();
            std::atomic<bool>* cancelFlag = &state.UpdaterCancel;
            std::atomic<bool>* runningFlag = &state.BackgroundCheckRunning;
            State* statePtr = &state;
            try {
                state.UpdaterThread = std::thread([controller, manifestUrl, cancelFlag, runningFlag, statePtr]() {
                    SwitchReleaseManifest fetched{};
                    std::string err;
                    const bool ok =
                        FetchSwitchReleaseManifestHttps(manifestUrl, fetched, &err, cancelFlag, /*silentBackground=*/true);
                    if (!cancelFlag->load(std::memory_order_acquire)) {
                        std::string toastText;
                        if (controller->OnBackgroundCheckCompleted(ok, fetched, &toastText) && !toastText.empty()) {
                            std::lock_guard<std::mutex> lock(statePtr->ToastMutex);
                            statePtr->UpdateToastText = std::move(toastText);
                            statePtr->UpdateToastStarted = std::chrono::steady_clock::now();
                        }
                    }
                    runningFlag->store(false, std::memory_order_release);
                });
            } catch (...) {
                state.BackgroundCheckRunning.store(false, std::memory_order_release);
            }
        }
    }
#endif
#else
    if (const char* directory = std::getenv("SM3DL_SETTINGS_MENU_CONFIG_DIR")) {
        state.ConfigDirectory = std::string(directory) + "/";
    }
    LoadSingleJoyConMapping(state);
    if (const char* script = std::getenv("SM3DL_SETTINGS_MENU_SCRIPT")) state.Script = ParseScript(script);
#endif
    try {
        LoadFonts(romfsImage, romfsOffset, romfsSize);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SM3DL_SETTINGS_MENU fonts not loaded: %s\n", error.what());
    }
    state.LastSample = std::chrono::steady_clock::now();
    std::fprintf(stderr, "SM3DL_SETTINGS_MENU rows=%zu script_steps=%zu config_writes=%d\n",
                 state.TheMenu.Rows().size(), state.Script.size(), state.ConfigDirectory.empty() ? 0 : 1);
}

void BeginGuiOverlayFrame() noexcept {
    Detail::ShortcutHintOverlayMetricsRef() = {};
}

void BeginHostFrame(uint64_t hostFrame) {
    State& state = Get();
    state.HostFrame = hostFrame;
    TickPendingTexturePackFile(state);
}

void RequestOpen() {
    State& state = Get();
    if (!state.Initialised) return;
    state.PendingOpenRequest = true;
}

bool Sample(Buttons buttons) {
    State& state = Get();
    const uint64_t hostFrame = state.HostFrame;
    if (!state.Initialised && !state.MiiPickerOpen) return false;
    if (state.PendingOpenRequest) {
        state.PendingOpenRequest = false;
        if (!state.TheMenu.Open() && !state.MiiPickerOpen) {
            buttons.Key = true;
        }
    }
    // One scripted press per sample; the next sample releases it.
    if (state.ScriptIndex < state.Script.size() && state.Script[state.ScriptIndex].Frame <= hostFrame) {
        const std::string& action = state.Script[state.ScriptIndex].Action;
        if (action == "open") buttons.Key = !state.TheMenu.Open();
        else if (action == "close") buttons.Key = state.TheMenu.Open();
        else if (action == "up") buttons.Up = true;
        else if (action == "down") buttons.Down = true;
        else if (action == "left") buttons.Left = true;
        else if (action == "right") buttons.Right = true;
        else if (action == "l") buttons.L = true;
        else if (action == "r") buttons.R = true;
        else if (action == "zl") buttons.ZL = true;
        else if (action == "zr") buttons.ZR = true;
        else if (action == "a") buttons.A = true;
        else if (action == "b") buttons.B = true;
        else if (action == "x") buttons.X = true;
        else if (action == "y") buttons.Y = true;
        else if (action == "l3") buttons.L3 = true;
        else if (action == "l3_l") { buttons.L3 = true; buttons.L = true; }
        else if (action == "l3_r") { buttons.L3 = true; buttons.R = true; }
        ++state.ScriptIndex;
    }
    if (state.PendingSavestateFrames > 0) {
        --state.PendingSavestateFrames;
        if (state.PendingSavestateFrames == 0 && state.PendingSavestateRequest.has_value()) {
            if (state.Savestates != nullptr) {
                state.Savestates->Request(*state.PendingSavestateRequest);
            }
            state.PendingSavestateRequest.reset();
        }
    }
    const auto now = std::chrono::steady_clock::now();
    const double seconds =
        state.LastSample.time_since_epoch().count() != 0
            ? std::clamp(std::chrono::duration<double>(now - state.LastSample).count(), 0.0, 0.25)
            : 0.0;
    state.LastSample = now;
    const bool wasOpen = state.TheMenu.Open();
    if (state.MiiEditorPendingFrames > 0) {
        --state.MiiEditorPendingFrames;
        if (state.MiiEditorPendingFrames == 0) {
            state.MiiEditorRequested = true;
        }
        return state.TheMenu.HoldsInput() || state.MiiPickerOpen;
    }
    if (state.MiiPickerOpen) {
        const int entryCount = static_cast<int>(state.MiiPickerEntries.size());
        if (state.MiiPickerWaitRelease) {
            if (!buttons.A && !buttons.B && !buttons.Y && !buttons.Up && !buttons.Down &&
                !buttons.Left && !buttons.Right) {
                state.MiiPickerWaitRelease = false;
            }
            state.MiiPickerPrevA = buttons.A;
            state.MiiPickerPrevB = buttons.B;
            state.MiiPickerPrevY = buttons.Y;
            state.MiiPickerMoveDirX = 0;
            state.MiiPickerMoveDirY = 0;
            state.MiiPickerMoveSeconds = 0.0;
            state.MiiPickerMoveRepeats = 0;
            return true;
        }
        const int dirX = buttons.Left == buttons.Right ? 0 : (buttons.Left ? -1 : 1);
        const int dirY = buttons.Up == buttons.Down ? 0 : (buttons.Up ? -1 : 1);
        bool moveStep = false;
        if ((dirX == 0 && dirY == 0) || dirX != state.MiiPickerMoveDirX || dirY != state.MiiPickerMoveDirY) {
            state.MiiPickerMoveSeconds = 0.0;
            state.MiiPickerMoveRepeats = 0;
            moveStep = (dirX != 0 || dirY != 0);
        } else {
            state.MiiPickerMoveSeconds += std::min(seconds, 0.25);
            const double due = Menu::kRepeatDelay + Menu::kRepeatPeriod * state.MiiPickerMoveRepeats;
            if (state.MiiPickerMoveSeconds >= due - 1.0e-6) {
                ++state.MiiPickerMoveRepeats;
                moveStep = true;
            }
        }
        state.MiiPickerMoveDirX = dirX;
        state.MiiPickerMoveDirY = dirY;
        const bool aEdge = buttons.A && !state.MiiPickerPrevA;
        const bool bEdge = buttons.B && !state.MiiPickerPrevB;
        const bool yEdge = buttons.Y && !state.MiiPickerPrevY;
        state.MiiPickerPrevA = buttons.A;
        state.MiiPickerPrevB = buttons.B;
        state.MiiPickerPrevY = buttons.Y;

        if (moveStep && entryCount > 1) {
            int nextSel = std::clamp(state.MiiPickerSelected, 0, entryCount - 1);
            if (dirX != 0) {
                nextSel = (nextSel + (dirX > 0 ? 1 : (entryCount - 1))) % entryCount;
            } else if (dirY != 0) {
                const int target = nextSel + dirY * kMiiPickerCols;
                if (target >= 0 && target < entryCount) {
                    nextSel = target;
                } else if (dirY > 0 && nextSel + 1 < entryCount) {
                    nextSel = entryCount - 1;
                }
            }
            if (nextSel != state.MiiPickerSelected) {
                StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Cursor);
            }
            state.MiiPickerSelected = nextSel;
        } else if (aEdge && entryCount > 0) {
            const size_t idx = static_cast<size_t>(std::clamp(state.MiiPickerSelected, 0, entryCount - 1));
            const auto entry = state.MiiPickerEntries[idx];
            StarboardCtr::MiiBridge::SelectByIndex(idx);
            if (!state.ConfigDirectory.empty() && !entry.StableId.empty()) {
                WriteSettingFile(state.ConfigDirectory + "mii", entry.StableId);
            }
            (void)StarboardCtr::MiiBridge::SyncKnownDatabaseFile();
            state.PendingMiiPickerResult = MiiPickerResult{false, entry.Cfsd};
            state.MiiPickerOpen = false;
            state.CloseWaitButtonRelease = true;
            StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Confirm);
            StarboardCtr::HdRumble::TriggerPreset(
                StarboardCtr::HdRumblePreset::SettingsConfirm, 0.80F, 0.80F, true);
            state.LogLines.push_back("mii_picker=select_" + entry.DisplayName);
        } else if (yEdge) {
#if defined(__SWITCH__)
            if (state.MiiEditorPendingFrames == 0 && !state.MiiEditorRequested) {
                state.MiiEditorPendingFrames = 2;
                state.MiiPickerWaitRelease = true;
                StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Confirm);
                state.LogLines.push_back("mii_picker=edit_miis");
            }
#endif
        } else if ((bEdge || buttons.Key) && state.MiiPickerEnableCancel) {
            state.PendingMiiPickerResult = MiiPickerResult{true, {}};
            state.MiiPickerOpen = false;
            state.CloseWaitButtonRelease = true;
            StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Cancel);
            state.LogLines.push_back("mii_picker=cancel");
        }
        return true;
    }
    if (!wasOpen && state.CloseWaitButtonRelease) {
        if (!buttons.A && !buttons.B && !buttons.X && !buttons.Y &&
            !state.TheMenu.AnyComboButtonHeld(buttons)) {
            state.CloseWaitButtonRelease = false;
        } else {
            return true;
        }
    }
    if (wasOpen && state.ConfirmModal.Open()) {
        const auto action = state.ConfirmModal.Update(buttons);
        if (action == ConfirmModalState::Action::Cancelled) {
            StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Cancel);
            state.ConfirmModal.Close();
            state.ConfirmWaitRelease = true;
        } else if (action == ConfirmModalState::Action::Confirmed) {
            StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Confirm);
            const ConfirmKind kind = state.ConfirmModal.Kind;
            const size_t targetRow = state.ConfirmModal.TargetRowIndex;
            const int targetSlot = state.ConfirmModal.TargetSlotIndex;
            const std::string targetSubPage = state.ConfirmModal.TargetSubPage;
            state.ConfirmModal.Close();
            state.ConfirmWaitRelease = true;
            if (kind == ConfirmKind::ResetRow) {
                if (const auto ch = state.TheMenu.ResetRow(targetRow, true); ch.has_value()) {
                    try {
                        Apply(state, *ch);
                    } catch (const std::exception& error) {
                        std::fprintf(stderr, "SM3DL_SETTINGS_MENU reset row failed: %s\n", error.what());
                    }
                    if (state.TheMenu.Rows()[targetRow].Key == "hd_textures") {
                        ResetTexturePackPreferences(state, false);
                    }
                    if (state.TheMenu.Rows()[targetRow].Key == "texture_upscaling" &&
                        !state.ConfigDirectory.empty()) {
                        WriteSettingFile(state.ConfigDirectory + "gpu_scaleforce", std::nullopt);
                        WriteSettingFile(state.ConfigDirectory + "gpu_scaleforce_2d", std::nullopt);
                        WriteSettingFile(state.ConfigDirectory + "gpu_scaleforce_scale", std::nullopt);
                    }
                    StarboardCtr::HdRumble::TriggerPreset(
                        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.85F, 0.85F, true);
                    SetStatusToast(state, "Reset to default", 2.4F);
                    state.LogLines.push_back("reset_row=" + state.TheMenu.Rows()[targetRow].Key);
                }
            } else if (kind == ConfirmKind::ResetSubPage) {
                const size_t catIdx = static_cast<size_t>(std::max(0, targetSlot));
                const std::string subLabel = state.TheMenu.ActiveSubPage() == targetSubPage
                                                 ? state.TheMenu.ActiveSubPageLabel()
                                                 : targetSubPage;
                bool resetsHudScale = false;
                bool resetsTextureUpscaling = false;
                const auto& menuRows = state.TheMenu.Rows();
                for (size_t i = 0U; i < menuRows.size(); ++i) {
                    if (!state.TheMenu.ListedInSubPage(i, catIdx, targetSubPage)) continue;
                    if (menuRows[i].Key == "hud_scale") resetsHudScale = true;
                    if (menuRows[i].Key == "texture_upscaling") resetsTextureUpscaling = true;
                }
                const auto changes = state.TheMenu.ResetSubPage(catIdx, targetSubPage);
                for (const auto& ch : changes) {
                    try {
                        Apply(state, ch);
                    } catch (const std::exception& error) {
                        std::fprintf(stderr, "SM3DL_SETTINGS_MENU reset subpage failed: %s\n", error.what());
                    }
                }
                if (resetsTextureUpscaling && !state.ConfigDirectory.empty()) {
                    WriteSettingFile(state.ConfigDirectory + "gpu_scaleforce", std::nullopt);
                    WriteSettingFile(state.ConfigDirectory + "gpu_scaleforce_2d", std::nullopt);
                    WriteSettingFile(state.ConfigDirectory + "gpu_scaleforce_scale", std::nullopt);
                }
                if (targetSubPage == "hud") {
                    SyncHudSubrowState(state.TheMenu);
                }
                if (resetsHudScale) {
                    state.HudScaleDockedIdx = static_cast<int>(kCtrHudDefaultScaleIndex);
                    state.HudScaleHandheldIdx = static_cast<int>(kCtrHudDefaultScaleIndex);
                    if (!state.ConfigDirectory.empty()) {
                        WriteSettingFile(state.ConfigDirectory + "hud_scale_docked", std::nullopt);
                        WriteSettingFile(state.ConfigDirectory + "hud_scale_handheld", std::nullopt);
                        WriteSettingFile(state.ConfigDirectory + "hud_scale", std::nullopt);
                    }
                    BumpLiveDisplayRevision(state);
                }
                StarboardCtr::HdRumble::TriggerPreset(
                    StarboardCtr::HdRumblePreset::SettingsConfirm, 0.85F, 0.85F, true);
                SetStatusToast(state, subLabel + " reset to defaults", 2.6F);
                state.LogLines.push_back("reset_subpage=" + targetSubPage);
            } else if (kind == ConfirmKind::ResetTab) {
                const size_t catIdx = static_cast<size_t>(std::max(0, targetSlot));
                const auto& cats = state.TheMenu.Categories();
                const std::string tabName = catIdx < cats.size() ? cats[catIdx] : std::string("Settings");
                bool resetsHudScale = false;
                bool resetsHdTextures = false;
                bool resetsTextureUpscaling = false;
                const auto& menuRows = state.TheMenu.Rows();
                for (size_t i = 0U; i < menuRows.size(); ++i) {
                    if (!state.TheMenu.BelongsToCategory(i, catIdx)) continue;
                    if (menuRows[i].Key == "hud_scale") resetsHudScale = true;
                    if (menuRows[i].Key == "hd_textures") resetsHdTextures = true;
                    if (menuRows[i].Key == "texture_upscaling") resetsTextureUpscaling = true;
                }
                const auto changes = state.TheMenu.ResetCategory(catIdx);
                for (const auto& ch : changes) {
                    try {
                        Apply(state, ch);
                    } catch (const std::exception& error) {
                        std::fprintf(stderr, "SM3DL_SETTINGS_MENU reset tab failed: %s\n", error.what());
                    }
                }
                if (resetsTextureUpscaling && !state.ConfigDirectory.empty()) {
                    WriteSettingFile(state.ConfigDirectory + "gpu_scaleforce", std::nullopt);
                    WriteSettingFile(state.ConfigDirectory + "gpu_scaleforce_2d", std::nullopt);
                    WriteSettingFile(state.ConfigDirectory + "gpu_scaleforce_scale", std::nullopt);
                }
                if (tabName == "Display") {
                    SyncHudSubrowState(state.TheMenu);
                }
                if (tabName == "Camera") {
                    for (const char* subKey : {"gyro_sensitivity", "invert_gyro"}) {
                        const auto& curRows = state.TheMenu.Rows();
                        for (size_t i = 0U; i < curRows.size(); ++i) {
                            if (curRows[i].Key == subKey && curRows[i].Category == "Camera") {
                                if (const auto ch = state.TheMenu.ResetRow(i); ch.has_value()) {
                                    try {
                                        Apply(state, *ch);
                                    } catch (const std::exception& error) {
                                        std::fprintf(stderr, "SM3DL_SETTINGS_MENU reset tab failed: %s\n",
                                                     error.what());
                                    }
                                }
                                break;
                            }
                        }
                    }
                    SyncCameraMotionSubrowVisibility(state.TheMenu);
                    SyncCameraRightStickSubrowState(state.TheMenu);
                }
                if (resetsHudScale) {
                    state.HudScaleDockedIdx = static_cast<int>(kCtrHudDefaultScaleIndex);
                    state.HudScaleHandheldIdx = static_cast<int>(kCtrHudDefaultScaleIndex);
                    if (!state.ConfigDirectory.empty()) {
                        WriteSettingFile(state.ConfigDirectory + "hud_scale_docked", std::nullopt);
                        WriteSettingFile(state.ConfigDirectory + "hud_scale_handheld", std::nullopt);
                        WriteSettingFile(state.ConfigDirectory + "hud_scale", std::nullopt);
                    }
                    BumpLiveDisplayRevision(state);
                }
                if (resetsHdTextures) {
                    ResetTexturePackPreferences(state, false);
                }
                StarboardCtr::HdRumble::TriggerPreset(
                    StarboardCtr::HdRumblePreset::SettingsConfirm, 0.85F, 0.85F, true);
                SetStatusToast(state, tabName + " reset to defaults", 2.6F);
                state.LogLines.push_back("reset_tab=" + tabName);
            } else if (kind == ConfirmKind::ResetAll) {
                const auto changes = state.TheMenu.ResetAllVisible();
                for (const auto& ch : changes) {
                    try {
                        Apply(state, ch);
                    } catch (const std::exception& error) {
                        std::fprintf(stderr, "SM3DL_SETTINGS_MENU reset all failed: %s\n", error.what());
                    }
                }
                // Also reset sub-rows currently hidden by progressive disclosure or
                // inactive Save states sub-views so Reset all leaves zero stale overrides.
                for (const char* hiddenKey :
                     {"gyro_sensitivity", "invert_gyro", "savestate_shortcuts",
                      "autosave_interval_sec", "autosave_max_keep", "autosave_toast"}) {
                    const auto& curRows = state.TheMenu.Rows();
                    for (size_t i = 0U; i < curRows.size(); ++i) {
                        if (curRows[i].Key == hiddenKey) {
                            if (const auto ch = state.TheMenu.ResetRow(i); ch.has_value()) {
                                try {
                                    Apply(state, *ch);
                                } catch (const std::exception& error) {
                                    std::fprintf(stderr, "SM3DL_SETTINGS_MENU reset all failed: %s\n",
                                                 error.what());
                                }
                            }
                            break;
                        }
                    }
                }
                SyncCameraMotionSubrowVisibility(state.TheMenu);
                SyncCameraRightStickSubrowState(state.TheMenu);
                ApplySavestateSubViewVisibility(state.TheMenu, state.Savestates != nullptr,
                                                state.ActiveSavestateSubView);
                // Reset both docked and handheld HUD scales and unhide HUD so neither mode retains an override.
                state.HideHud = false;
                (void)state.TheMenu.SyncRowValue("hide_hud", 1);
                SyncHudSubrowState(state.TheMenu);
                state.HudScaleDockedIdx = static_cast<int>(kCtrHudDefaultScaleIndex);
                state.HudScaleHandheldIdx = static_cast<int>(kCtrHudDefaultScaleIndex);
                if (!state.ConfigDirectory.empty()) {
                    WriteSettingFile(state.ConfigDirectory + "hide_hud", std::nullopt);
                    WriteSettingFile(state.ConfigDirectory + "hud_scale_docked", std::nullopt);
                    WriteSettingFile(state.ConfigDirectory + "hud_scale_handheld", std::nullopt);
                    WriteSettingFile(state.ConfigDirectory + "hud_scale", std::nullopt);
                    WriteSettingFile(state.ConfigDirectory + "gpu_scaleforce", std::nullopt);
                    WriteSettingFile(state.ConfigDirectory + "gpu_scaleforce_2d", std::nullopt);
                    WriteSettingFile(state.ConfigDirectory + "gpu_scaleforce_scale", std::nullopt);
                }
                ResetTexturePackPreferences(state, false);
                // Restore default controller button mapping alongside deadzones.
                if (state.ControlConfig != nullptr) {
                    auto cfg = state.ControlConfig->Snapshot().Config;
                    WriteMappedButtons(cfg, PresetGamepadButtons(DefaultTitleButtonMappingPreset()));
                    cfg.MovementStickDeadZonePercent = kDeadzoneDefaultPercent;
                    cfg.LookStickDeadZonePercent = kDeadzoneDefaultPercent;
                    (void)ApplyControlConfig(state, cfg, "reset_all_controls");
                }
                BumpLiveDisplayRevision(state);
                StarboardCtr::HdRumble::TriggerPreset(
                    StarboardCtr::HdRumblePreset::SettingsConfirm, 0.85F, 0.85F, true);
                SetStatusToast(state, "All settings reset to defaults", 2.8F);
                state.LogLines.push_back("reset_all=1");
            } else if (kind == ConfirmKind::OverwriteSavestate) {
                QueueInteractiveSavestate(state, SavestateRequestKind::Save, targetSlot);
            } else if (kind == ConfirmKind::CopyQuickToSlot) {
                (void)CopySavestateToManualSlot(state, -1, targetSlot);
            } else if (kind == ConfirmKind::CopyAutoToSlot) {
                (void)CopySavestateToManualSlot(state, state.CopyModalSourceAutoIndex, targetSlot);
            } else if (kind == ConfirmKind::DeleteSavestate) {
                if (state.Savestates != nullptr && targetSlot >= 0 && targetSlot < kSavestateSlotCount) {
                    (void)Sm3dlNativeGame::JoinPendingAsyncSavestate();
                    const auto path = SavestateSlotPath(*state.Savestates, targetSlot);
                    std::error_code ec;
                    const bool removed = std::filesystem::remove(path, ec);
                    Sm3dlNativeGame::ClearHotSavestateCache();
                    RefreshSavestateSlotCache(state);
                    StarboardCtr::HdRumble::TriggerPreset(
                        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.85F, 0.85F, true);
                    SetStatusToast(state,
                                   (removed && !ec)
                                       ? (std::string("Deleted ") + kSavestateSlotLabels[static_cast<size_t>(targetSlot)])
                                       : std::string("Could not delete slot"),
                                   2.6F);
                    state.LogLines.push_back("savestate_delete=slot_" + std::to_string(targetSlot));
                }
            } else if (kind == ConfirmKind::DeleteAutoSavestate) {
                if (state.Savestates != nullptr && targetSlot >= 0 &&
                    static_cast<size_t>(targetSlot) < state.RewindSnapshots.size()) {
                    (void)Sm3dlNativeGame::JoinPendingAsyncSavestate();
                    const auto path = state.RewindSnapshots[static_cast<size_t>(targetSlot)].FilePath;
                    const bool removed = state.Savestates->DeleteAutoSave(path);
                    Sm3dlNativeGame::ClearHotSavestateCache();
                    RefreshSavestateSlotCache(state);
                    StarboardCtr::HdRumble::TriggerPreset(
                        StarboardCtr::HdRumblePreset::SettingsConfirm, 0.85F, 0.85F, true);
                    SetStatusToast(state,
                                   removed ? std::string("Deleted snapshot")
                                           : std::string("Could not delete slot"),
                                   2.6F);
                    state.LogLines.push_back("savestate_delete=rewind_" + std::to_string(targetSlot));
                }
            }
        }
        state.PrevMenuX = buttons.X;
        state.PrevMenuY = buttons.Y;
        state.PrevMenuR = buttons.R;
        state.PrevMenuA = buttons.A;
        state.PrevMenuZL = buttons.ZL;
        state.PrevMenuZR = buttons.ZR;
        state.PrevMenuLeft = buttons.Left;
        state.PrevMenuRight = buttons.Right;
        return true;
    }
    if (wasOpen && state.AutoSaveCustomModal.Open()) {
        bool moved = false;
        const auto action = state.AutoSaveCustomModal.Update(buttons, seconds, &moved);
        if (moved) {
            StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Cursor);
        }
        if (action == AutoSaveCustomModalState::Action::Confirmed) {
            StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Confirm);
            StarboardCtr::HdRumble::TriggerPreset(
                StarboardCtr::HdRumblePreset::SettingsConfirm, 0.75F, 0.75F, true);
            const int chosenSec = state.AutoSaveCustomModal.TotalSeconds();
            state.AutoSaveCustomModal.Close();
            state.ConfirmWaitRelease = true;
            PersistAutoSaveIntervalSeconds(state, chosenSec, /*writeConfig=*/true);
        } else if (action == AutoSaveCustomModalState::Action::Cancelled) {
            StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Cancel);
            state.AutoSaveCustomModal.Close();
            state.ConfirmWaitRelease = true;
        }
        state.PrevMenuX = buttons.X;
        state.PrevMenuY = buttons.Y;
        state.PrevMenuR = buttons.R;
        state.PrevMenuA = buttons.A;
        state.PrevMenuZL = buttons.ZL;
        state.PrevMenuZR = buttons.ZR;
        state.PrevMenuLeft = buttons.Left;
        state.PrevMenuRight = buttons.Right;
        return true;
    }
    if (wasOpen && state.CopyQuickModalOpen) {
        if (state.CopyQuickModalWaitRelease) {
            if (!buttons.A && !buttons.B && !buttons.R && !buttons.Up && !buttons.Down) {
                state.CopyQuickModalWaitRelease = false;
            }
            state.CopyQuickModalPrevUp = buttons.Up;
            state.CopyQuickModalPrevDown = buttons.Down;
            state.CopyQuickModalPrevA = buttons.A;
            state.CopyQuickModalPrevB = buttons.B;
            state.PrevMenuX = buttons.X;
            state.PrevMenuY = buttons.Y;
            state.PrevMenuR = buttons.R;
            return true;
        }
        const bool upEdge = buttons.Up && !state.CopyQuickModalPrevUp;
        const bool downEdge = buttons.Down && !state.CopyQuickModalPrevDown;
        const bool aEdge = buttons.A && !state.CopyQuickModalPrevA;
        const bool bEdge = buttons.B && !state.CopyQuickModalPrevB;
        state.CopyQuickModalPrevUp = buttons.Up;
        state.CopyQuickModalPrevDown = buttons.Down;
        state.CopyQuickModalPrevA = buttons.A;
        state.CopyQuickModalPrevB = buttons.B;
        state.PrevMenuX = buttons.X;
        state.PrevMenuY = buttons.Y;
        state.PrevMenuR = buttons.R;
        state.PrevMenuZL = buttons.ZL;
        state.PrevMenuZR = buttons.ZR;
        state.PrevMenuLeft = buttons.Left;
        state.PrevMenuRight = buttons.Right;
        const bool fromAuto =
            (state.CopyModalSourceAutoIndex >= 0 &&
             static_cast<size_t>(state.CopyModalSourceAutoIndex) < state.RewindSnapshots.size());
        const int minTarget = fromAuto ? 0 : 1;
        if (upEdge && !downEdge) {
            state.CopyQuickModalCursor =
                (state.CopyQuickModalCursor <= minTarget) ? (kSavestateSlotCount - 1) : (state.CopyQuickModalCursor - 1);
            StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Cursor);
        } else if (downEdge && !upEdge) {
            state.CopyQuickModalCursor =
                (state.CopyQuickModalCursor >= kSavestateSlotCount - 1) ? minTarget : (state.CopyQuickModalCursor + 1);
            StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Cursor);
        } else if (aEdge) {
            StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Confirm);
            const int targetSlot = std::clamp(state.CopyQuickModalCursor, minTarget, kSavestateSlotCount - 1);
            state.CopyQuickModalOpen = false;
            state.ConfirmWaitRelease = true;
            if (state.SavestateSlotInfos[static_cast<size_t>(targetSlot)].Occupied) {
                const char* slotName = kSavestateSlotLabels[static_cast<size_t>(targetSlot)];
                if (fromAuto) {
                    state.ConfirmModal.Show(
                        ConfirmKind::CopyAutoToSlot, "Copy Rewind snapshot",
                        std::string("Overwrite ") + slotName + " with Rewind snapshot?",
                        "Copy", true, state.TheMenu.Selected(), targetSlot);
                } else {
                    state.ConfirmModal.Show(
                        ConfirmKind::CopyQuickToSlot, "Copy Quick save",
                        std::string("Overwrite ") + slotName + " with Quick save?", "Copy", true,
                        state.TheMenu.Selected(), targetSlot);
                }
            } else {
                (void)CopySavestateToManualSlot(state, state.CopyModalSourceAutoIndex, targetSlot);
            }
        } else if (bEdge || buttons.Key) {
            StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Cancel);
            state.CopyQuickModalOpen = false;
            state.ConfirmWaitRelease = true;
        }
        state.PrevMenuA = buttons.A;
        return true;
    }
    if (state.ConfirmWaitRelease) {
        if (!buttons.A && !buttons.B && !buttons.X && !buttons.Y && !buttons.Key &&
            !buttons.Left && !buttons.Right && !buttons.Up && !buttons.Down) {
            state.ConfirmWaitRelease = false;
        } else {
            buttons.A = false;
            buttons.B = false;
            buttons.X = false;
            buttons.Y = false;
            buttons.Key = false;
            buttons.Left = false;
            buttons.Right = false;
            buttons.Up = false;
            buttons.Down = false;
        }
    }
    if (wasOpen && state.ButtonMapOpen) {
        state.ButtonMapLiveButtons = buttons;
        if (state.ControlConfig == nullptr) {
            state.ButtonMapOpen = false;
            state.ButtonMapShow3dsDiagram = false;
            state.ButtonMapCapturing = false;
            state.ButtonMapPendingB = false;
            state.ButtonMapWaitRelease = false;
            state.ConfirmModal.Close();
            state.ConfirmWaitRelease = false;
            state.CopyQuickModalOpen = false;
            state.CopyQuickModalWaitRelease = false;
            state.AutoSaveCustomModal.Close();
            ReleaseRewindAtlas(state);
        } else if (state.ButtonMapCapturing) {
            if (state.ButtonMapPendingB) {
                if (buttons.B) {
                    state.ButtonMapPendingBHoldSec += std::min(seconds, 0.25);
                    if (state.ButtonMapPendingBHoldSec >= kButtonMapCancelHoldSeconds) {
                        state.ButtonMapCapturing = false;
                        state.ButtonMapPendingB = false;
                        state.ButtonMapWaitRelease = true;
                        SetButtonMapFeedback(state, "Rebind cancelled", false);
                    }
                } else {
                    CommitCapturedGamepadButton(state, NativeGamepadButton::B);
                    state.ButtonMapCapturing = false;
                    state.ButtonMapPendingB = false;
                    state.ButtonMapWaitRelease = true;
                }
            } else {
                if (buttons.Key) {
                    state.ControlConfig->CancelBindingCapture();
                    state.ButtonMapCapturing = false;
                    state.ButtonMapPendingB = false;
                    state.ButtonMapWaitRelease = true;
                    SetButtonMapFeedback(state, "Rebind cancelled", false);
                } else {
                    PollBindingCaptureState(state, false);
                }
            }
            state.ButtonMapPrevA = buttons.A;
            state.ButtonMapPrevB = buttons.B;
            state.ButtonMapPrevX = buttons.X;
            state.ButtonMapPrevY = buttons.Y;
            state.ButtonMapPrevL = buttons.L;
            state.ButtonMapPrevR = buttons.R;
            state.ButtonMapPrevLeft = buttons.Left;
            state.ButtonMapPrevRight = buttons.Right;
            state.ButtonMapPrevMinus = buttons.Minus;
            return true;
        } else if (state.ButtonMapWaitRelease) {
            const bool anyDown = buttons.A || buttons.B || buttons.X || buttons.Y ||
                                 buttons.L || buttons.R || buttons.ZL || buttons.ZR ||
                                 buttons.L3 || buttons.R3 || buttons.Plus || buttons.Minus ||
                                 buttons.Up || buttons.Down || buttons.Left || buttons.Right ||
                                 buttons.SingleJoyConShortcut || buttons.SideStick;
            if (!anyDown) {
                state.ButtonMapWaitRelease = false;
            }
            state.ButtonMapPrevA = buttons.A;
            state.ButtonMapPrevB = buttons.B;
            state.ButtonMapPrevX = buttons.X;
            state.ButtonMapPrevY = buttons.Y;
            state.ButtonMapPrevL = buttons.L;
            state.ButtonMapPrevR = buttons.R;
            state.ButtonMapPrevLeft = buttons.Left;
            state.ButtonMapPrevRight = buttons.Right;
            state.ButtonMapPrevMinus = buttons.Minus;
            state.ButtonMapMoveDir = 0;
            state.ButtonMapMoveSeconds = 0.0;
            state.ButtonMapMoveRepeats = 0;
            return true;
        } else {
            const int dir = buttons.Up == buttons.Down ? 0 : (buttons.Up ? -1 : 1);
            bool moveStep = false;
            if (dir == 0 || dir != state.ButtonMapMoveDir) {
                state.ButtonMapMoveSeconds = 0.0;
                state.ButtonMapMoveRepeats = 0;
                moveStep = (dir != 0);
            } else {
                state.ButtonMapMoveSeconds += std::min(seconds, 0.25);
                const double due = Menu::kRepeatDelay + Menu::kRepeatPeriod * state.ButtonMapMoveRepeats;
                if (state.ButtonMapMoveSeconds >= due - 1.0e-6) {
                    ++state.ButtonMapMoveRepeats;
                    moveStep = true;
                }
            }
            state.ButtonMapMoveDir = dir;
            const bool aEdge = buttons.A && !state.ButtonMapPrevA;
            const bool bEdge = buttons.B && !state.ButtonMapPrevB;
            const bool xEdge = buttons.X && !state.ButtonMapPrevX;
            const bool yEdge = buttons.Y && !state.ButtonMapPrevY;
            const bool leftEdge = buttons.Left && !state.ButtonMapPrevLeft;
            const bool rightEdge = buttons.Right && !state.ButtonMapPrevRight;
            const int entryCount = static_cast<int>(
                state.ButtonMapSingleJoyCon ? StarboardCtr::kSingleJoyConSlotCount : kButtonMapEntryCount);
            state.ButtonMapPresetFocused = false;
            state.ButtonMapShow3dsDiagram = false;

            if (state.ButtonMapSingleJoyCon) {
                const size_t slot = static_cast<size_t>(std::clamp(state.ButtonMapSelected, 0, entryCount - 1));
                const SingleJoyConMapEdit edit =
                    xEdge ? SingleJoyConMapEdit::ResetAll
                    : yEdge ? SingleJoyConMapEdit::ResetSlot
                    : moveStep ? SingleJoyConMapEdit::None
                    : (aEdge || rightEdge) ? SingleJoyConMapEdit::Next
                    : leftEdge ? SingleJoyConMapEdit::Previous
                    : SingleJoyConMapEdit::None;
                if (moveStep) {
                    state.ButtonMapSelected =
                        (state.ButtonMapSelected + (dir > 0 ? 1 : (entryCount - 1))) % entryCount;
                } else if (edit != SingleJoyConMapEdit::None) {
                    ApplySingleJoyConMapEdit(state, slot, edit);
                } else if (bEdge || buttons.Key) {
                    state.ButtonMapOpen = false;
                    state.ButtonMapSingleJoyCon = false;
                    state.ButtonMapWaitRelease = true;
                }
            } else if (xEdge) {
                ApplyButtonMappingPreset(state, DefaultTitleButtonMappingPreset(), true);
            } else if (yEdge) {
                const size_t idx = static_cast<size_t>(std::clamp(state.ButtonMapSelected, 0, entryCount - 1));
                ResetSingleButtonBinding(state, idx);
            } else if (moveStep) {
                state.ButtonMapSelected =
                    (state.ButtonMapSelected + (dir > 0 ? 1 : (entryCount - 1))) % entryCount;
            } else if (aEdge) {
                if (state.ButtonMapSelected >= 0 && state.ButtonMapSelected < entryCount) {
                    state.ButtonMapCaptureAction =
                        kButtonMapEntries[static_cast<size_t>(state.ButtonMapSelected)].Action;
                    state.ButtonMapCapturing = true;
                    state.ButtonMapPendingB = false;
                    state.ButtonMapPendingBHoldSec = 0.0;
                    state.ButtonMapCaptureStartedAt = now;
                    state.ControlConfig->BeginBindingCapture(ThreeDsRecomp::Input::BindingDevice::Gamepad);
                }
            } else if (bEdge || buttons.Key) {
                state.ButtonMapOpen = false;
                state.ButtonMapWaitRelease = true;
            }
            state.ButtonMapPrevA = buttons.A;
            state.ButtonMapPrevB = buttons.B;
            state.ButtonMapPrevX = buttons.X;
            state.ButtonMapPrevY = buttons.Y;
            state.ButtonMapPrevL = buttons.L;
            state.ButtonMapPrevR = buttons.R;
            state.ButtonMapPrevLeft = buttons.Left;
            state.ButtonMapPrevRight = buttons.Right;
            state.ButtonMapPrevMinus = buttons.Minus;
            return true;
        }
    }
    if (state.ButtonMapWaitRelease) {
        if (!buttons.A && !buttons.B && !buttons.X && !buttons.Y && !buttons.Key) {
            state.ButtonMapWaitRelease = false;
        } else {
            buttons.A = false;
            buttons.B = false;
            buttons.X = false;
            buttons.Y = false;
            buttons.Key = false;
        }
    }
    if (wasOpen && state.TexPackOpen) {
        UpdateTexturePacks(state, buttons, seconds);
        return true;
    }
    if (state.TexPackWaitRelease) {
        if (!buttons.A && !buttons.B && !buttons.X && !buttons.Y &&
            !buttons.L && !buttons.R && !buttons.Left && !buttons.Right &&
            !buttons.Up && !buttons.Down && !buttons.Key) {
            state.TexPackWaitRelease = false;
        } else {
            buttons.A = false;
            buttons.B = false;
            buttons.X = false;
            buttons.Y = false;
            buttons.L = false;
            buttons.R = false;
            buttons.Left = false;
            buttons.Right = false;
            buttons.Up = false;
            buttons.Down = false;
            buttons.Key = false;
        }
    }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    ApplyPendingReleaseList(state);
    if (wasOpen && state.VersionDropdownOpen) {
        const Row* verRow = state.TheMenu.Find("update_version");
        const int count = verRow != nullptr ? static_cast<int>(verRow->Values.size()) : 0;
        if (count <= 0) {
            state.VersionDropdownOpen = false;
        } else if (state.VersionDropdownWaitRelease) {
            if (!buttons.A && !buttons.B && !buttons.Up && !buttons.Down) {
                state.VersionDropdownWaitRelease = false;
            }
        } else {
            const bool upEdge = buttons.Up && !state.VersionDropdownPrevUp;
            const bool downEdge = buttons.Down && !state.VersionDropdownPrevDown;
            const bool aEdge = buttons.A && !state.VersionDropdownPrevA;
            const bool bEdge = buttons.B && !state.VersionDropdownPrevB;
            if (upEdge) {
                state.VersionDropdownCursor =
                    (state.VersionDropdownCursor > 0) ? (state.VersionDropdownCursor - 1) : (count - 1);
            } else if (downEdge) {
                state.VersionDropdownCursor =
                    (state.VersionDropdownCursor + 1 < count) ? (state.VersionDropdownCursor + 1) : 0;
            } else if (aEdge) {
                const int chosen = std::clamp(state.VersionDropdownCursor, 0, count - 1);
                ApplySelectedTargetVersion(state, chosen);
                state.VersionDropdownOpen = false;
                state.VersionDropdownWaitRelease = true;
            } else if (bEdge || buttons.Key) {
                state.VersionDropdownOpen = false;
                state.VersionDropdownWaitRelease = true;
            }
        }
        state.VersionDropdownPrevUp = buttons.Up;
        state.VersionDropdownPrevDown = buttons.Down;
        state.VersionDropdownPrevA = buttons.A;
        state.VersionDropdownPrevB = buttons.B;
        return true;
    }
    if (state.VersionDropdownWaitRelease) {
        if (!buttons.A && !buttons.B && !buttons.Key) {
            state.VersionDropdownWaitRelease = false;
        } else {
            buttons.A = false;
            buttons.B = false;
            buttons.Key = false;
        }
    }
    // Opening the Target version dropdown with A (and preventing accidental Left/Right cycling).
    if (wasOpen && !state.TheMenu.SidebarFocused()) {
        const size_t sel = state.TheMenu.Selected();
        const auto& rows = state.TheMenu.Rows();
        if (sel < rows.size() && rows[sel].Key == "update_version") {
            const bool aEdge = buttons.A && !state.VersionDropdownPrevA;
            state.VersionDropdownPrevA = buttons.A;
            if (aEdge) {
                state.VersionDropdownOpen = true;
                state.VersionDropdownCursor = rows[sel].Current;
                state.VersionDropdownScroll = 0;
                state.VersionDropdownWaitRelease = true;
                state.VersionDropdownPrevUp = buttons.Up;
                state.VersionDropdownPrevDown = buttons.Down;
                state.VersionDropdownPrevB = buttons.B;
                bool shouldFetch = false;
                {
                    std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
                    shouldFetch = (!state.ReleaseListLoaded || state.ReleaseListEntries.empty()) &&
                                  !state.ReleaseListLoading;
                }
                if (shouldFetch) {
                    StartReleaseListFetch(state);
                }
                return true;
            }
            buttons.Left = false;
            buttons.Right = false;
            buttons.A = false;
        } else {
            state.VersionDropdownPrevA = buttons.A;
        }
    } else {
        state.VersionDropdownPrevA = buttons.A;
    }
    // Pressing B while an update check/download is active cancels it instead of closing the menu.
    // Keep swallowing B until released so cancelling mid-press never closes the menu on the next frame.
    if (state.UpdaterCancelWaitBRelease) {
        if (buttons.B) {
            buttons.B = false;
        } else {
            state.UpdaterCancelWaitBRelease = false;
        }
    }
    if (wasOpen && buttons.B && state.Updater != nullptr) {
        const auto phase = state.Updater->Snapshot().Phase;
        if (phase == SwitchUpdaterUiPhase::Checking || phase == SwitchUpdaterUiPhase::Downloading) {
            state.UpdaterCancelWaitBRelease = true;
            if (!state.UpdaterCancel.exchange(true, std::memory_order_acq_rel)) {
                state.LogLines.push_back("check_updates=cancel_requested");
            }
            buttons.B = false;
        }
    }
#endif
    if (wasOpen && !state.TheMenu.SidebarFocused()) {
        const size_t sel = state.TheMenu.Selected();
        const auto& rows = state.TheMenu.Rows();
        if (sel < rows.size() && rows[sel].Key == "hd_textures") {
            const bool aEdge = buttons.A && !state.PrevMenuHdTexturesA;
            state.PrevMenuHdTexturesA = buttons.A;
            auto discovered = Sm3dl::Renderer::AzaharTexturePackRuntime::Instance().DiscoveredPacks();
            const bool showHdHud = SettingsMenu::ShouldShowCodePatchHdHudInTexturePacks(
                state.TheMenu, state.CodePatchActiveAtBoot, state.CodePatchHdHudAvailable);
            if (!discovered.empty() || showHdHud) {
                if (aEdge) {
                    OpenTexturePacksScreen(state, std::move(discovered));
                    state.PrevMenuX = buttons.X;
                    state.PrevMenuY = buttons.Y;
                    return true;
                }
                // Keep all Texture packs controls (quality, toggles, priority) inside the modal.
                buttons.Left = false;
                buttons.Right = false;
                buttons.A = false;
            }
        } else {
            state.PrevMenuHdTexturesA = buttons.A;
        }
    } else {
        state.PrevMenuHdTexturesA = buttons.A;
    }
    if (wasOpen && state.Savestates != nullptr) {
        const bool zlEdge = buttons.ZL && !state.PrevMenuZL;
        const bool zrEdge = buttons.ZR && !state.PrevMenuZR;
        const bool leftEdge = buttons.Left && !state.PrevMenuLeft;
        const bool rightEdge = buttons.Right && !state.PrevMenuRight;
        const bool aEdgeMenu = buttons.A && !state.PrevMenuA;
        state.PrevMenuZL = buttons.ZL;
        state.PrevMenuZR = buttons.ZR;
        state.PrevMenuLeft = buttons.Left;
        state.PrevMenuRight = buttons.Right;
        state.PrevMenuA = buttons.A;
        const auto& cats = state.TheMenu.Categories();
        const size_t activeCat = state.TheMenu.ActiveCategory();
        if (activeCat < cats.size() && cats[activeCat] == "Save states") {
            bool onManualSlotRow = false;
            bool onRewindStrip = false;
            bool onIntervalRow = false;
            if (!state.TheMenu.SidebarFocused()) {
                const size_t sel = state.TheMenu.Selected();
                const auto& rows = state.TheMenu.Rows();
                if (sel < rows.size()) {
                    onManualSlotRow = SavestateSlotIndexFromKey(rows[sel].Key) >= 0;
                    onRewindStrip = IsRewindFilmstripRowKey(rows[sel].Key);
                    onIntervalRow = (rows[sel].Key == "autosave_interval_sec");
                }
            }
            const bool switchToManual =
                zlEdge && state.ActiveSavestateSubView != SavestateSubView::Manual;
            const bool switchToRewind =
                (zrEdge || (onManualSlotRow && rightEdge)) &&
                state.ActiveSavestateSubView != SavestateSubView::Rewind;
            if (switchToManual || switchToRewind) {
                state.ActiveSavestateSubView =
                    switchToRewind ? SavestateSubView::Rewind : SavestateSubView::Manual;
                ApplySavestateSubViewVisibility(state.TheMenu, true, state.ActiveSavestateSubView);
                if (switchToRewind) {
                    RefreshSavestateSlotCacheIfNeeded(state);
                    const int newestIdx =
                        DefaultRewindSelectedIndex(state.RewindSnapshots.size());
                    state.RewindSelectedIndex = newestIdx;
                    state.RewindScrollPos = static_cast<float>(newestIdx);
                    state.RewindAtlasDirty = true;
                } else {
                    ReleaseRewindAtlas(state);
                }
                state.RewindMoveDir = 0;
                state.RewindMoveSeconds = 0.0;
                state.RewindMoveRepeats = 0;
                StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Tab);
                state.LogLines.push_back(switchToRewind ? "savestate_view=rewind" : "savestate_view=manual");
                state.PrevMenuX = buttons.X;
                state.PrevMenuY = buttons.Y;
                state.PrevMenuR = buttons.R;
                return true;
            }
            // Horizontal Rewind filmstrip scrubbing (Left/Right with smooth hold-repeat).
            if (onRewindStrip && !buttons.Up && !buttons.Down) {
                const int dir = (buttons.Left == buttons.Right) ? 0 : (buttons.Left ? -1 : 1);
                bool scrub = false;
                if (dir == 0 || dir != state.RewindMoveDir) {
                    state.RewindMoveSeconds = 0.0;
                    state.RewindMoveRepeats = 0;
                    scrub = (dir != 0);
                } else {
                    state.RewindMoveSeconds += seconds;
                    const double due = 0.32 + 0.11 * state.RewindMoveRepeats;
                    if (state.RewindMoveSeconds >= due - 1.0e-6) {
                        ++state.RewindMoveRepeats;
                        scrub = true;
                    }
                }
                state.RewindMoveDir = dir;
                if (scrub && state.RewindSnapshots.size() > 1U) {
                    const int nextIdx = StepRewindSelectedIndex(
                        state.RewindSelectedIndex, dir, state.RewindSnapshots.size());
                    if (nextIdx != state.RewindSelectedIndex) {
                        state.RewindSelectedIndex = nextIdx;
                        StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Cursor);
                    }
                }
                if (dir != 0) {
                    state.PrevMenuX = buttons.X;
                    state.PrevMenuY = buttons.Y;
                    state.PrevMenuR = buttons.R;
                    return true;
                }
            } else {
                state.RewindMoveDir = 0;
                state.RewindMoveSeconds = 0.0;
                state.RewindMoveRepeats = 0;
            }
            // Auto-save interval row: Left/Right steps presets cleanly in
            // strict monotonic order, A opens Custom Interval modal. Always
            // clear Left/Right/A before TheMenu.Update() so holding a button
            // across frames never triggers a second step in TheMenu (+2 mod 9).
            if (onIntervalRow) {
                if (!buttons.Up && !buttons.Down) {
                    if (aEdgeMenu) {
                        state.AutoSaveCustomModal.OpenWithSeconds(state.AutoSaveIntervalSeconds);
                        StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Confirm);
                        state.PrevMenuX = buttons.X;
                        state.PrevMenuY = buttons.Y;
                        state.PrevMenuR = buttons.R;
                        return true;
                    }
                    if (leftEdge != rightEdge) {
                        const int nextSec = StepAutoSaveIntervalPreset(
                            state.AutoSaveIntervalSeconds, rightEdge ? 1 : -1);
                        PersistAutoSaveIntervalSeconds(state, nextSec, /*writeConfig=*/true);
                        StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Tick);
                        StarboardCtr::HdRumble::TriggerPreset(
                            StarboardCtr::HdRumblePreset::SettingsConfirm, 0.45F, 0.45F, true);
                    }
                }
                buttons.Left = false;
                buttons.Right = false;
                buttons.A = false;
            }
        } else {
            state.RewindMoveDir = 0;
            state.RewindMoveSeconds = 0.0;
            state.RewindMoveRepeats = 0;
        }
    } else {
        state.PrevMenuZL = buttons.ZL;
        state.PrevMenuZR = buttons.ZR;
        state.PrevMenuLeft = buttons.Left;
        state.PrevMenuRight = buttons.Right;
        state.PrevMenuA = buttons.A;
        state.RewindMoveDir = 0;
        state.RewindMoveSeconds = 0.0;
        state.RewindMoveRepeats = 0;
    }
    if (wasOpen && !state.TheMenu.SidebarFocused()) {
        const bool xEdge = buttons.X && !state.PrevMenuX;
        const bool yEdge = buttons.Y && !state.PrevMenuY;
        const bool rEdge = buttons.R && !state.PrevMenuR;
        state.PrevMenuX = buttons.X;
        state.PrevMenuY = buttons.Y;
        state.PrevMenuR = buttons.R;
        if (xEdge || yEdge || rEdge) {
            const size_t sel = state.TheMenu.Selected();
            const auto& rows = state.TheMenu.Rows();
            if (sel < rows.size()) {
                if (const int slotIdx = SavestateSlotIndexFromKey(rows[sel].Key); slotIdx >= 0) {
                    const auto& info = state.SavestateSlotInfos[static_cast<size_t>(slotIdx)];
                    if (info.Occupied) {
                        const char* slotName = kSavestateSlotLabels[static_cast<size_t>(slotIdx)];
                        if (xEdge) {
                            QueueInteractiveSavestate(state, SavestateRequestKind::Load, slotIdx);
                            return true;
                        }
                        if (rEdge && slotIdx == 0) {
                            state.CopyQuickModalOpen = true;
                            state.CopyModalSourceAutoIndex = -1;
                            state.CopyQuickModalCursor = 1;
                            // Default-highlight the first empty target slot when available.
                            for (int s = 1; s < kSavestateSlotCount; ++s) {
                                if (!state.SavestateSlotInfos[static_cast<size_t>(s)].Occupied) {
                                    state.CopyQuickModalCursor = s;
                                    break;
                                }
                            }
                            state.CopyQuickModalWaitRelease = true;
                            state.CopyQuickModalPrevUp = buttons.Up;
                            state.CopyQuickModalPrevDown = buttons.Down;
                            state.CopyQuickModalPrevA = buttons.A;
                            state.CopyQuickModalPrevB = buttons.B;
                            return true;
                        }
                        if (yEdge) {
                            state.ConfirmModal.Show(
                                ConfirmKind::DeleteSavestate, "Delete save state",
                                std::string("Delete ") + slotName + "?", "Delete", true, sel, slotIdx);
                            return true;
                        }
                    }
                } else if (IsRewindFilmstripRowKey(rows[sel].Key)) {
                    if (!state.RewindSnapshots.empty()) {
                        const int snapIdx = std::clamp(
                            state.RewindSelectedIndex, 0,
                            static_cast<int>(state.RewindSnapshots.size()) - 1);
                        const auto& info = state.RewindSnapshots[static_cast<size_t>(snapIdx)];
                        if (info.Occupied && !info.FilePath.empty()) {
                            if (xEdge) {
                                QueueInteractiveSavestatePath(
                                    state, SavestateRequestKind::Load, info.FilePath,
                                    "savestate_load=rewind_" + std::to_string(snapIdx));
                                return true;
                            }
                            if (rEdge) {
                                state.CopyQuickModalOpen = true;
                                state.CopyModalSourceAutoIndex = snapIdx;
                                state.CopyQuickModalCursor = 1;
                                // Prefer the first empty permanent slot (Slot 1..4, then Quick).
                                bool foundEmpty = false;
                                for (int s = 1; s < kSavestateSlotCount; ++s) {
                                    if (!state.SavestateSlotInfos[static_cast<size_t>(s)].Occupied) {
                                        state.CopyQuickModalCursor = s;
                                        foundEmpty = true;
                                        break;
                                    }
                                }
                                if (!foundEmpty && !state.SavestateSlotInfos[0].Occupied) {
                                    state.CopyQuickModalCursor = 0;
                                }
                                state.CopyQuickModalWaitRelease = true;
                                state.CopyQuickModalPrevUp = buttons.Up;
                                state.CopyQuickModalPrevDown = buttons.Down;
                                state.CopyQuickModalPrevA = buttons.A;
                                state.CopyQuickModalPrevB = buttons.B;
                                return true;
                            }
                            if (yEdge) {
                                state.ConfirmModal.Show(
                                    ConfirmKind::DeleteAutoSavestate, "Delete snapshot",
                                    "Delete this rewind snapshot?", "Delete", true, sel, snapIdx);
                                return true;
                            }
                        }
                    }
                } else {
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
                    const bool offerSystemCodePatchRestart = ShouldOfferCodePatchQuickRestartInView(
                        state.TheMenu, true, state.CodePatchReloadUnavailable);
                    const bool offerDisplayHdHudRestart = ShouldOfferCodePatchHdHudQuickRestartInView(
                        state.TheMenu, state.CodePatchActiveAtBoot, state.CodePatchHdHudAvailable,
                        state.CodePatchHdHudActiveAtBoot, state.CodePatchHdHudEnabled,
                        true, state.CodePatchReloadUnavailable);
                    if (xEdge && (offerSystemCodePatchRestart || offerDisplayHdHudRestart)) {
                        std::string err;
                        if (ScheduleSwitchNroReload(state.SelfNroPath.c_str(), &err)) {
                            state.UpdaterRestartRequested.store(true, std::memory_order_release);
                            state.TheMenu.SetOpen(false);
                            SetStatusToast(state, "Restarting...", 3.0F);
                            state.LogLines.push_back(
                                offerDisplayHdHudRestart ? "code_patch_hd_hud=restart" : "code_patch_enabled=restart");
                        } else {
                            state.CodePatchReloadUnavailable = true;
                            SetStatusToast(state, "Restart manually to apply", 4.0F);
                            state.LogLines.push_back(offerDisplayHdHudRestart ? "code_patch_hd_hud=manual_relaunch"
                                                                              : "code_patch_enabled=manual_relaunch");
                        }
                        return true;
                    }
#endif
                    if (yEdge && rows[sel].CanReset()) {
                        state.ConfirmModal.Show(
                            ConfirmKind::ResetRow, "Reset setting",
                            "Reset '" + rows[sel].Label + "' to default?", "Reset", false, sel);
                        return true;
                    }
                    if (xEdge && state.TheMenu.HasResettableInActiveView()) {
                        const size_t activeCat = state.TheMenu.ActiveCategory();
                        if (state.TheMenu.InSubPage()) {
                            const std::string subId = state.TheMenu.ActiveSubPage();
                            const std::string subLabel = state.TheMenu.ActiveSubPageLabel();
                            state.ConfirmModal.Show(
                                ConfirmKind::ResetSubPage, "Reset " + subLabel,
                                "Reset all " + subLabel + " settings to defaults?", "Reset", true, 0U,
                                static_cast<int>(activeCat), subId);
                        } else {
                            const auto& cats = state.TheMenu.Categories();
                            const std::string tabName =
                                activeCat < cats.size() ? cats[activeCat] : std::string("tab");
                            state.ConfirmModal.Show(
                                ConfirmKind::ResetTab, "Reset " + tabName,
                                "Reset all " + tabName + " settings to defaults?", "Reset tab", true, 0U,
                                static_cast<int>(activeCat));
                        }
                        return true;
                    }
                }
            }
        }
    } else {
        state.PrevMenuX = buttons.X;
        state.PrevMenuY = buttons.Y;
        state.PrevMenuR = buttons.R;
    }
    const size_t prevCategory = state.TheMenu.ActiveCategory();
    const std::string prevSubPage = state.TheMenu.ActiveSubPage();
    const bool prevSidebarFocused = state.TheMenu.SidebarFocused();
    const size_t prevSelected = state.TheMenu.Selected();
    if (const auto change = state.TheMenu.Update(buttons, std::min(seconds, 0.25)); change.has_value()) {
        // The menu must never end the game: a failure is logged and ignored.
        try {
            Apply(state, *change);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "SM3DL_SETTINGS_MENU change failed: %s\n", error.what());
        }
        // Trigger SFX after Apply() so Volume / Sound effects sliders audition
        // immediately at their newly selected level.
        const bool isSlider = change->RowIndex < state.TheMenu.Rows().size() &&
                              state.TheMenu.Rows()[change->RowIndex].IsSlider;
        StarboardCtr::TriggerUiSfx(isSlider ? StarboardCtr::UiSfxEvent::Tick
                                            : StarboardCtr::UiSfxEvent::Confirm);
    } else if (wasOpen && state.TheMenu.Open()) {
        if (state.TheMenu.ActiveCategory() != prevCategory) {
            StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Tab);
            RefreshSavestateSlotCacheIfNeeded(state);
        } else if (state.TheMenu.ActiveSubPage() != prevSubPage) {
            StarboardCtr::TriggerUiSfx(prevSubPage.empty() ? StarboardCtr::UiSfxEvent::Confirm
                                                           : StarboardCtr::UiSfxEvent::Cancel);
        } else if (state.TheMenu.SidebarFocused() != prevSidebarFocused) {
            StarboardCtr::TriggerUiSfx(prevSidebarFocused ? StarboardCtr::UiSfxEvent::Confirm
                                                          : StarboardCtr::UiSfxEvent::Cancel);
        } else if (state.TheMenu.Selected() != prevSelected) {
            StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Cursor);
        }
    }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    if (!state.TheMenu.Open() || state.TheMenu.SidebarFocused() ||
        state.TheMenu.Selected() >= state.TheMenu.Rows().size() ||
        state.TheMenu.Rows()[state.TheMenu.Selected()].Key != "update_channel") {
        state.DevUnlockTaps = 0;
        state.DevJustUnlocked = false;
    }
#endif
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    // One-tap auto-relaunch: after verified install completes, briefly show
    // "Updated to vX.Y.Z - relaunching game..." and then automatically trigger
    // envSetNextLoad + clean exit so Homebrew Loader relaunches the new version.
    if (state.Updater != nullptr && !state.UpdaterRestartRequested.load(std::memory_order_acquire)) {
        const auto snap = state.Updater->Snapshot();
        if (snap.Phase == SwitchUpdaterUiPhase::InstalledReadyToRestart &&
            snap.ChipText == "relaunching") {
            if (!state.UpdaterAutoRestartAt.has_value()) {
                state.UpdaterAutoRestartAt = now + std::chrono::milliseconds(750);
            } else if (now >= *state.UpdaterAutoRestartAt && state.Updater->ConsumeAutoRestart()) {
                state.UpdaterAutoRestartAt.reset();
                JoinUpdaterThread(state);
                std::string err;
                if (ScheduleSwitchNroReload(state.SelfNroPath.c_str(), &err)) {
                    state.UpdaterRestartRequested.store(true, std::memory_order_release);
                    state.TheMenu.SetOpen(false);
                    state.LogLines.push_back("check_updates=auto_restart");
                } else {
                    state.Updater->OnReloadUnavailable(err);
                    state.LogLines.push_back("check_updates=manual_relaunch");
                }
            }
        } else {
            state.UpdaterAutoRestartAt.reset();
        }
    }
#endif
    if (wasOpen != state.TheMenu.Open()) {
        state.LogLines.push_back(std::string("open=") + (state.TheMenu.Open() ? "1" : "0"));
        StarboardCtr::TriggerUiSfx(state.TheMenu.Open() ? StarboardCtr::UiSfxEvent::Open
                                                        : StarboardCtr::UiSfxEvent::Close);
        if (state.TheMenu.Open()) {
            SyncControlRowsFromRuntime(state);
            RefreshSavestateSlotCacheIfNeeded(state);
        } else {
            if (state.ButtonMapCapturing && state.ControlConfig != nullptr) {
                state.ControlConfig->CancelBindingCapture();
            }
            state.ButtonMapOpen = false;
            state.ButtonMapShow3dsDiagram = false;
            state.ButtonMapCapturing = false;
            state.ButtonMapPendingB = false;
            state.ButtonMapWaitRelease = false;
            state.TexPackOpen = false;
            state.TexPackWaitRelease = false;
            state.TexPackGrabbed = false;
            state.TexPackPreGrabOrder.clear();
            state.ConfirmModal.Close();
            state.ConfirmWaitRelease = false;
            state.CopyQuickModalOpen = false;
            state.CopyQuickModalWaitRelease = false;
            state.AutoSaveCustomModal.Close();
            ReleaseRewindAtlas(state);
        }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
        if (state.TheMenu.Open()) {
            {
                std::lock_guard<std::mutex> lock(state.ToastMutex);
                state.UpdateToastStarted.reset();
            }
            if (state.DevModeUnlocked) {
                bool shouldFetch = false;
                {
                    std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
                    shouldFetch = !state.ReleaseListLoaded && !state.ReleaseListLoading;
                }
                if (shouldFetch) {
                    StartReleaseListFetch(state);
                }
            }
        }
#endif
    }
    // Catch any category change (including touch/scripted switches) or
    // background auto-save completion while viewing the Save states tab.
    if (state.TheMenu.Open()) {
        RefreshSavestateSlotCacheIfNeeded(state);
    }
    // Optional controller quick-save / quick-load shortcuts (L3 + L / L3 + R).
    // OFF by default (config/savestate_shortcuts == 0 or absent) so normal
    // gameplay inputs never accidentally trigger savestates. Require L3 to be
    // pressed BEFORE L/R (with R3 released) so an accidental L3 stick-click
    // while already holding L/ZL to crouch never cancels crouch or triggers a
    // quick save.
    const bool l3Rising = buttons.L3 && !state.PrevSavestateL3;
    if (!state.SavestateShortcuts || !buttons.L3 || buttons.R3 ||
        wasOpen || state.TheMenu.Open() || state.TheMenu.HoldsInput() ||
        state.CloseWaitButtonRelease) {
        state.SavestateShortcutArmed = false;
    } else if (l3Rising && !buttons.L && !buttons.R) {
        state.SavestateShortcutArmed = true;
    }
    const bool quickSaveHeld =
        state.SavestateShortcutArmed && buttons.L3 && buttons.L && !buttons.R3 && !buttons.R;
    const bool quickLoadHeld =
        state.SavestateShortcutArmed && buttons.L3 && buttons.R && !buttons.R3 && !buttons.L;
    if (!buttons.L && !buttons.R) {
        state.SavestateShortcutWaitRelease = false;
    }
    if (!wasOpen && !state.TheMenu.Open() && !state.TheMenu.HoldsInput() &&
        !state.CloseWaitButtonRelease && state.SavestateShortcuts &&
        state.Savestates != nullptr && state.PendingSavestateFrames == 0) {
        if (quickSaveHeld && !state.PrevQuickSaveCombo) {
            state.SavestateShortcutWaitRelease = true;
            QueueInteractiveSavestate(state, SavestateRequestKind::Save, 0, /*fromMenu=*/false);
        } else if (quickLoadHeld && !state.PrevQuickLoadCombo) {
            state.SavestateShortcutWaitRelease = true;
            const auto quickPath = SavestateSlotPath(*state.Savestates, 0);
            if (Sm3dlNativeGame::HasHotSavestateCache(quickPath)) {
                QueueInteractiveSavestate(state, SavestateRequestKind::Load, 0, /*fromMenu=*/false);
            } else {
                (void)Sm3dlNativeGame::JoinPendingAsyncSavestate();
                std::error_code ec;
                if (std::filesystem::is_regular_file(quickPath, ec) && !ec) {
                    QueueInteractiveSavestate(state, SavestateRequestKind::Load, 0, /*fromMenu=*/false);
                } else {
                    SetStatusToast(state, "Quick slot is empty", 2.4F);
                }
            }
        }
    }
    state.SavestateShortcutSuppressActive =
        state.SavestateShortcuts &&
        (state.SavestateShortcutArmed || state.SavestateShortcutWaitRelease);
    state.PrevSavestateL3 = buttons.L3;
    state.PrevQuickSaveCombo = quickSaveHeld;
    state.PrevQuickLoadCombo = quickLoadHeld;
    // Also true just after closing while the closing button is still down
    // (Menu::HoldsInput): the game must not get that press.
    return state.TheMenu.HoldsInput() || state.CloseWaitButtonRelease;
}

bool SuppressesSavestateShortcutButtons() {
    const State& state = Get();
    return state.Initialised && state.SavestateShortcutSuppressActive;
}

bool IsOpen() {
    const State& state = Get();
    return state.Initialised && state.TheMenu.Open();
}

bool AcceptsNavigationInput() {
    const State& state = Get();
    return (state.Initialised &&
            (state.TheMenu.Open() || state.TexPackOpen ||
             state.CopyQuickModalOpen || state.AutoSaveCustomModal.Open())) ||
           state.MiiPickerOpen;
}

bool HoldsInput() {
    const State& state = Get();
    return (state.Initialised &&
            (state.TheMenu.HoldsInput() || state.CloseWaitButtonRelease || state.TexPackOpen ||
             state.CopyQuickModalOpen || state.AutoSaveCustomModal.Open())) ||
           state.MiiPickerOpen;
}

bool HoldsGame() {
    const State& state = Get();
    const bool pendingLoadHold =
        state.Initialised && state.PendingSavestateRequest.has_value() &&
        state.PendingSavestateRequest->Kind == SavestateRequestKind::Load;
    return (state.Initialised && state.PauseGame && state.TheMenu.Open()) ||
           state.MiiPickerOpen || pendingLoadHold;
}

void Draw(uint32_t width, uint32_t height, float bottomHudLift,
          bool overlayTopLeft, float statusToastOffsetX,
          float statusToastAvoidHeight) {
    State& state = Get();
    if (!state.Initialised && !state.MiiPickerOpen) return;
    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    if (state.Initialised && state.GpuTime) {
        // Corner pill stacked cleanly alongside the FPS pill when both are enabled.
        const auto hud = ComputeCornerHudPillMetrics(h);
        char text[32];
        std::snprintf(text, sizeof(text), "GPU %.1f ms", state.GpuMs);
        ImFont* font = ImGui::GetFont();
        const ImVec2 textSz = font != nullptr
                                  ? font->CalcTextSizeA(hud.FontSize, FLT_MAX, 0.0F, text)
                                  : ImVec2(hud.FontSize * 6.0F, hud.FontSize);
        const bool hasBottomLeftPillRow =
            (state.FpsCounterPosition == 1) ||
            ClockOverlayOnBottomLeft(state.ClockOverlay, state.FpsCounterPosition);
        const float stackY = (overlayTopLeft ? 0.0F : bottomHudLift) +
                             (hasBottomLeftPillRow ? (hud.PillHeight + hud.Gap) : 0.0F);
        const float pMinY = overlayTopLeft
            ? std::round(hud.MarginY + stackY)
            : std::round(h - hud.MarginY - stackY - hud.PillHeight);
        const ImVec2 pMin(hud.MarginX, pMinY);
        const ImVec2 pMax(pMin.x + textSz.x + hud.PadX * 2.0F, pMin.y + hud.PillHeight);
        const float radius = hud.PillHeight * 0.35F;
        ImDrawList* list = ImGui::GetForegroundDrawList();
        list->AddRectFilled(pMin, pMax, IM_COL32(16, 22, 34, 196), radius);
        list->AddRect(pMin, pMax, IM_COL32(255, 255, 255, 58), radius, 0, 1.0F);
        const ImVec2 textPos(std::round(pMin.x + hud.PadX), std::round(pMin.y + hud.PadY));
        list->AddText(font, hud.FontSize, ImVec2(textPos.x + 1.0F, textPos.y + 1.0F),
                      IM_COL32(0, 0, 0, 200), text);
        list->AddText(font, hud.FontSize, textPos, IM_COL32(120, 255, 160, 255), text);
    }
    const auto hintMetrics = Detail::ShortcutHintOverlayMetricsRef();
    const float shortcutStack = overlayTopLeft
                                    ? hintMetrics.TopLeftStack
                                    : hintMetrics.BottomLeftStack;
    const float shortcutBottomLeftRightX = overlayTopLeft ? 0.0F : hintMetrics.BottomLeftRightX;
    float extraToastStack = shortcutStack;
    if (state.MiiPickerOpen) {
        state.MenuAnim.Active = false;
        Detail::DrawMiiPicker(state, w, h);
    } else if (state.Initialised && state.TheMenu.Open()) {
        Detail::DrawMenu(state, w, h);
    } else if (state.Initialised) {
        state.MenuAnim.Active = false;
        if (state.RewindAtlasTexId != 0U) {
            Detail::ReleaseRewindAtlas(state);
        }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
        extraToastStack += Detail::DrawUpdateToast(
            state, w, h, bottomHudLift, overlayTopLeft, shortcutStack, statusToastOffsetX,
            shortcutBottomLeftRightX);
#endif
    }
    if (state.Initialised) {
        Detail::DrawStatusToast(state, w, h, bottomHudLift, overlayTopLeft,
                                extraToastStack, statusToastOffsetX, statusToastAvoidHeight,
                                shortcutBottomLeftRightX);
    }
    Detail::ShortcutHintOverlayMetricsRef() = {};
}

int FpsCounterPosition() { return Get().FpsCounterPosition; }
bool FpsCounterOn() { return Get().FpsCounterPosition != 0; }
bool GpuTimeOn() { return Get().GpuTime; }
bool ClockOverlayOn() { return Get().ClockOverlay; }
bool MotionControlsOn() { return Get().MotionControls; }
float CameraZoomFactor() { return Get().CameraZoom; }
bool CameraPitchOn() { return Get().CameraPitch; }
bool RightStickCameraOn() { return Get().RightStickCamera; }
bool InvertCameraX() { return Get().InvertCameraX; }
bool InvertCameraY() { return Get().InvertCameraY; }
bool InvertAimX() { return Get().InvertAimX; }
bool InvertAimY() { return Get().InvertAimY; }
float GyroSensitivityScale() { return Get().GyroSensitivity; }
bool InvertGyroX() { return Get().InvertGyroX; }
bool InvertGyroY() { return Get().InvertGyroY; }
int BottomScreenStyle() { return Get().BottomScreenStyle; }
bool HudOverlayOn() { return Get().HudOverlay; }
bool HideHudOn() { return Get().HideHud; }
bool SetTitleSetting(std::string_view key, int valueIndex) {
    State& state = Get();
    const Row* row = state.TheMenu.Find(key);
    if (row == nullptr || row->Source != RowSource::TitleSetting) {
        return false;
    }
    const auto change = state.TheMenu.SetRowValue(key, valueIndex);
    if (!change.has_value()) {
        return false;
    }
    Apply(state, *change);
    return true;
}
bool DistanceFogOn() { return Get().DistanceFogPercent > 0U; }
uint32_t DistanceFogPercent() { return Get().DistanceFogPercent; }
uint8_t HdTextureScaleShift() { return Get().HdTextureScaleShift; }
int8_t DisplayBrightnessPercent() noexcept { return Get().DisplayBrightnessPercent; }
uint8_t DisplayColorProfile() noexcept { return Get().DisplayColorProfile; }
uint8_t DisplayScreenScalePercent() noexcept { return Get().DisplayScreenScalePercent; }
Sm3dlNativeGame::HandheldGpuMode HandheldGpuModeSetting() noexcept {
    return static_cast<Sm3dlNativeGame::HandheldGpuMode>(
        std::clamp<uint8_t>(Get().HandheldGpuMode.load(std::memory_order_acquire), 0U, 3U));
}
Sm3dlNativeGame::HandheldRamMode HandheldRamModeSetting() noexcept {
    return static_cast<Sm3dlNativeGame::HandheldRamMode>(
        std::clamp<uint8_t>(Get().HandheldRamMode.load(std::memory_order_acquire), 0U, 2U));
}
void SetControlConfigRuntime(std::shared_ptr<NativeControlConfigRuntime> runtime) {
    State& state = Get();
    if (state.ButtonMapCapturing && state.ControlConfig != nullptr && state.ControlConfig != runtime) {
        state.ControlConfig->CancelBindingCapture();
    }
    state.ControlConfig = std::move(runtime);
    if (state.ControlConfig == nullptr) {
        state.ButtonMapOpen = false;
        state.ButtonMapPresetFocused = false;
        state.ButtonMapShow3dsDiagram = false;
        state.ButtonMapCapturing = false;
        state.ButtonMapPendingB = false;
        state.ButtonMapWaitRelease = false;
    }
    if (state.Initialised) {
        const bool hidden = (state.ControlConfig == nullptr);
        (void)state.TheMenu.SetRowHidden("left_stick_deadzone", hidden);
        (void)state.TheMenu.SetRowHidden("right_stick_deadzone", hidden);
        (void)state.TheMenu.SetRowHidden("button_mapping", hidden);
        if (!hidden) {
            SyncControlRowsFromRuntime(state);
        }
    }
}
void SetSavestateLibrary(std::shared_ptr<SavestateLibrary> library) {
    State& state = Get();
    state.Savestates = std::move(library);
    if (state.Initialised) {
        ApplySavestateSubViewVisibility(state.TheMenu, state.Savestates != nullptr,
                                        state.ActiveSavestateSubView);
        state.SavestateSlotsDirty.store(true, std::memory_order_release);
        RefreshSavestateSlotCacheIfNeeded(state);
    }
}
bool SavestateShortcutsOn() { return Get().SavestateShortcuts; }
int AutoSaveIntervalSeconds() noexcept { return Get().AutoSaveIntervalSeconds; }
int AutoSaveIntervalMinutes() noexcept {
    const int sec = Get().AutoSaveIntervalSeconds;
    return sec <= 0 ? 0 : std::max(1, (sec + 59) / 60);
}
int AutoSaveMaxKeep() noexcept { return Get().AutoSaveMaxKeep; }
bool AutoSaveToastOn() noexcept { return Get().AutoSaveToast; }
const char* MenuShortcutLabel() { return ShortcutComboLabel(Get().TheMenu.ActiveShortcutCombo()); }
SettingsMenu::ShortcutCombo ActiveShortcutCombo() { return Get().TheMenu.ActiveShortcutCombo(); }
bool IsShortcutComboHeld(const SettingsMenu::Buttons& buttons) {
    return Get().TheMenu.IsComboHeld(buttons);
}
bool MenuShortcutUsesLRStartSelect() {
    return Get().TheMenu.ShortcutUsesLRStartSelect();
}
uint64_t LiveDisplayRevision() noexcept { return Get().LiveDisplayRevision.load(std::memory_order_acquire); }
void MarkSavestateSlotsDirty() noexcept {
    Get().SavestateSlotsDirty.store(true, std::memory_order_release);
}
void RefreshSavestateSlots() {
    State& state = Get();
    state.SavestateSlotsDirty.store(true, std::memory_order_release);
    if (state.Initialised) {
        RefreshSavestateSlotCacheIfNeeded(state);
    }
}
void MarkSavestateBannerShown() noexcept { Get().SavestateBannerShown.store(true, std::memory_order_release); }
bool ConsumeSavestateBannerShown() noexcept { return Get().SavestateBannerShown.exchange(false, std::memory_order_acq_rel); }
bool BindingCaptureActive() {
    const State& state = Get();
    return state.ButtonMapOpen && state.ButtonMapCapturing && !state.ButtonMapPendingB;
}
void NoteBindingCaptureObserved(bool active, bool completedOrCancelled) {
    State& state = Get();
    (void)active;
    if (!state.ButtonMapCapturing) return;
    PollBindingCaptureState(state, completedOrCancelled);
}
void NotifyStatusToast(std::string message, float durationSeconds,
                       StatusToastStyle style) {
    SetStatusToast(Get(), std::move(message), durationSeconds, style);
}
float HudScale() {
    const State& state = Get();
    const int idx = state.DockedMode ? state.HudScaleDockedIdx : state.HudScaleHandheldIdx;
    return CtrHudScaleForIndex(static_cast<size_t>(std::clamp(idx, 0, static_cast<int>(kCtrHudScalePresetCount) - 1)));
}
void SetDockedMode(bool docked) {
    State& state = Get();
    if (state.DockedMode == docked) {
        return;
    }
    state.DockedMode = docked;
    const int idx = docked ? state.HudScaleDockedIdx : state.HudScaleHandheldIdx;
    (void)state.TheMenu.SyncRowValue("hud_scale", idx);
    BumpLiveDisplayRevision(state);
}

bool HasActiveNotification() {
    State& state = Get();
    if (state.MiiPickerOpen) return true;
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(state.StatusToastMutex);
        if (!state.StatusToastText.empty()) {
            if (now < state.StatusToastExpiresAt) {
                return true;
            }
            state.StatusToastText.clear();
        }
    }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    if (!state.Initialised || state.TheMenu.Open()) return false;
    std::lock_guard<std::mutex> lock(state.ToastMutex);
    if (!state.UpdateToastStarted.has_value()) return false;
    const float elapsed =
        std::chrono::duration<float>(now - *state.UpdateToastStarted).count();
    if (elapsed >= kUpdateToastDurationSeconds) {
        state.UpdateToastStarted.reset();
        return false;
    }
    return true;
#else
    return false;
#endif
}
void SetGpuMsStep(double milliseconds) { Get().GpuMs = milliseconds; }
double GpuMsStep() { return Get().GpuMs; }

std::vector<std::string> TakeLogLines() {
    std::vector<std::string> lines;
    lines.swap(Get().LogLines);
    return lines;
}

void SetSelfNroPath(const char* argv0) {
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    Get().SelfNroPath = ResolveSwitchSelfNroPath(argv0 != nullptr ? argv0 : "");
    CleanupStaleUpdaterArtifacts(Get().SelfNroPath);
#else
    (void)argv0;
#endif
}

bool RestartRequested() {
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    return Get().UpdaterRestartRequested.load(std::memory_order_acquire);
#else
    return false;
#endif
}

bool ConsumeMiiEditorRequest() {
    State& state = Get();
    if (!state.MiiEditorRequested) return false;
    state.MiiEditorRequested = false;
    return true;
}

void RefreshMiiRows() {
    State& state = Get();
    if (state.Initialised) {
        int current = 0;
        auto values = BuildMiiRowValues(&current);
        (void)state.TheMenu.ReplaceRowValues("mii", std::move(values), current);
        if (!state.ConfigDirectory.empty()) {
            const std::string activeId = StarboardCtr::MiiBridge::ActiveStableId();
            if (!activeId.empty()) {
                WriteSettingFile(state.ConfigDirectory + "mii", activeId);
            }
        }
    }
    if (state.MiiPickerOpen) {
        state.MiiPickerEntries = StarboardCtr::MiiBridge::Entries();
        if (state.MiiPickerEntries.empty()) {
            StarboardCtr::StarboardMiiEntry fallback{};
            fallback.DisplayName = "Mii";
            fallback.SourceTag = "default";
            fallback.Cfsd = StarboardCtr::ConvertSwitchCharInfoToCtrMii(StarboardCtr::SwitchCharInfoRaw{}, 0U);
            state.MiiPickerEntries.push_back(std::move(fallback));
        }
        const size_t activeIdx = StarboardCtr::MiiBridge::ActiveIndex();
        state.MiiPickerSelected = activeIdx < state.MiiPickerEntries.size()
                                      ? static_cast<int>(activeIdx)
                                      : std::clamp(state.MiiPickerSelected, 0,
                                                   static_cast<int>(state.MiiPickerEntries.size()) - 1);
        state.MiiPickerWaitRelease = true;
        state.MiiPickerAtlasDirty = true;
    }
}

void OpenMiiPicker(const CtrMiiSelectorRequest& request) {
    State& state = Get();
    if (state.TheMenu.Open()) {
        state.TheMenu.SetOpen(false);
    }
    state.TexPackOpen = false;
    state.TexPackWaitRelease = false;
    state.TexPackGrabbed = false;
    state.TexPackPreGrabOrder.clear();
    state.MiiPickerEntries = StarboardCtr::MiiBridge::Entries();
    if (state.MiiPickerEntries.empty()) {
        StarboardCtr::MiiBridge::Refresh();
        state.MiiPickerEntries = StarboardCtr::MiiBridge::Entries();
    }
    if (state.MiiPickerEntries.empty()) {
        StarboardCtr::StarboardMiiEntry fallback{};
        fallback.DisplayName = "Mii";
        fallback.SourceTag = "default";
        fallback.Cfsd = StarboardCtr::ConvertSwitchCharInfoToCtrMii(StarboardCtr::SwitchCharInfoRaw{}, 0U);
        state.MiiPickerEntries.push_back(std::move(fallback));
    }
    state.MiiPickerOpen = true;
    state.MiiPickerAtlasDirty = true;
    state.MiiPickerEnableCancel = request.EnableCancelButton;
    state.MiiPickerEnableGuest = request.EnableGuestMii;
    state.MiiPickerTitle = request.Title.empty() ? std::string("Select a Mii") : request.Title;
    const size_t entryCount = state.MiiPickerEntries.size();
    const size_t activeIdx = StarboardCtr::MiiBridge::ActiveIndex();
    if (request.InitialIndex > 0U && static_cast<size_t>(request.InitialIndex) < entryCount) {
        state.MiiPickerSelected = static_cast<int>(request.InitialIndex);
    } else if (activeIdx < entryCount) {
        state.MiiPickerSelected = static_cast<int>(activeIdx);
    } else {
        state.MiiPickerSelected = 0;
    }
    state.MiiPickerScroll = 0;
    state.MiiPickerWaitRelease = true;
    state.MiiPickerPrevA = true;
    state.MiiPickerPrevB = true;
    state.MiiPickerPrevY = true;
    state.MiiPickerMoveDirX = 0;
    state.MiiPickerMoveDirY = 0;
    state.MiiPickerMoveSeconds = 0.0;
    state.MiiPickerMoveRepeats = 0;
    state.PendingMiiPickerResult.reset();
    state.LogLines.push_back("mii_picker=open");
}

void CloseMiiPicker() {
    State& state = Get();
    const bool wasOpen = state.MiiPickerOpen;
    state.MiiPickerOpen = false;
    state.MiiPickerWaitRelease = false;
    state.PendingMiiPickerResult.reset();
    if (wasOpen) {
        state.MiiEditorPendingFrames = 0;
        state.MiiEditorRequested = false;
        state.CloseWaitButtonRelease = true;
    }
}

bool MiiPickerOpen() {
    return Get().MiiPickerOpen;
}

std::optional<MiiPickerResult> ConsumeMiiPickerResult() {
    State& state = Get();
    if (!state.PendingMiiPickerResult.has_value()) {
        return std::nullopt;
    }
    auto out = std::move(state.PendingMiiPickerResult);
    state.PendingMiiPickerResult.reset();
    return out;
}

void Shutdown() {
    State& state = Get();
    Sm3dlNativeGame::ReleaseAutoSavestateResources();
    FlushPendingTexturePackFile(state);
    SettingWriter().Shutdown();
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    state.UpdaterCancel.store(true, std::memory_order_release);
    JoinUpdaterThread(state);
    JoinReleaseListThread(state);
#endif
    if (state.ButtonMapCapturing && state.ControlConfig != nullptr) {
        state.ControlConfig->CancelBindingCapture();
    }
    state.ButtonMapOpen = false;
    state.ButtonMapPresetFocused = false;
    state.ButtonMapCapturing = false;
    state.ButtonMapPendingB = false;
    state.ButtonMapWaitRelease = false;
    state.TexPackOpen = false;
    state.TexPackWaitRelease = false;
    state.TexPackGrabbed = false;
    state.TexPackPreGrabOrder.clear();
    state.TexPackItems.clear();
    state.TexPackTogglePos.clear();
    state.MiiPickerOpen = false;
    state.MiiPickerWaitRelease = false;
    state.MiiPickerEntries.clear();
    state.AutoSaveCustomModal.Close();
    ReleaseRewindAtlas(state);
    state.MiiPickerAtlasDirty = false;
    if (state.MiiPickerAtlasTexId != 0U) {
        Fast::Deko3dUnregisterImGuiTexture(state.MiiPickerAtlasTexId);
        state.MiiPickerAtlasTexId = 0U;
    }
    state.MiiPickerAtlasCols = 0U;
    state.MiiPickerAtlasRows = 0U;
    state.MiiPickerAtlasCount = 0U;
    state.PendingMiiPickerResult.reset();
    state.ConfirmModal.Close();
    state.ConfirmWaitRelease = false;
    state.PendingSavestateRequest.reset();
    state.PendingSavestateFrames = 0;
    state.SavestateBannerShown.store(false, std::memory_order_release);
    state.PrevQuickSaveCombo = false;
    state.PrevQuickLoadCombo = false;
    state.PrevSavestateL3 = false;
    state.SavestateShortcutArmed = false;
    state.SavestateShortcutSuppressActive = false;
    state.SavestateShortcutWaitRelease = false;
    state.CloseWaitButtonRelease = false;
    state.ControlConfig.reset();
    state.Savestates.reset();
    {
        std::lock_guard<std::mutex> lock(state.StatusToastMutex);
        state.StatusToastText.clear();
        state.StatusToastStartedAt = {};
        state.StatusToastExpiresAt = {};
    }
}

bool GetTitleGameRomFsLocation(std::filesystem::path& image, uint64_t& offset, uint64_t& size) {
    auto& location = TitleGameData();
    std::lock_guard<std::mutex> lock(location.Mutex);
    if (location.Image.empty()) {
        return false;
    }
    image = location.Image;
    offset = location.Offset;
    size = location.Size;
    return true;
}

std::string ActiveBootLanguageCode() {
    const auto& state = Get();
    return state.ActiveBootLanguageCode.empty() ? std::string("en") : state.ActiveBootLanguageCode;
}

std::string ActiveUiLanguageCode() {
    const auto& state = Get();
    if (!state.SelectedUiLanguageCode.empty()) {
        return state.SelectedUiLanguageCode;
    }
    return ActiveBootLanguageCode();
}

namespace {

std::atomic<uint32_t>& ActiveShaderPackRecipeStorage() noexcept {
    static std::atomic<uint32_t> recipe{0U};
    return recipe;
}

} // namespace

void SetActiveShaderPackRecipeVersion(uint32_t recipeVersion) noexcept {
    ActiveShaderPackRecipeStorage().store(recipeVersion, std::memory_order_release);
}

uint32_t ActiveShaderPackRecipeVersion() noexcept {
    return ActiveShaderPackRecipeStorage().load(std::memory_order_acquire);
}



namespace Detail {

OverlayRuntimeSnapshot SnapshotForOverlay() noexcept {
    const State& state = Get();
    OverlayRuntimeSnapshot snap{};
    snap.Initialised = state.Initialised;
    snap.ButtonHints = state.ButtonHints;
    snap.MenuOpen = state.TheMenu.Open();
    snap.MiiPickerOpen = state.MiiPickerOpen;
    snap.FpsCounterPosition = state.FpsCounterPosition;
    snap.GpuTime = state.GpuTime;
    snap.ClockOverlay = state.ClockOverlay;
    snap.ActiveShortcutCombo = state.TheMenu.ActiveShortcutCombo();
    snap.Fonts = {state.Fonts.Title, state.Fonts.Text, state.Fonts.Body, state.Fonts.BodySmall};
    return snap;
}

} // namespace Detail

} // namespace Sm3dlNativeGame::SettingsMenuRuntime
