#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace Sm3dlNativeGame {

struct SwitchSemver {
    uint32_t Major = 0U;
    uint32_t Minor = 0U;
    uint32_t Patch = 0U;
    std::string PreRelease;
};

struct SwitchReleaseManifest {
    uint32_t SchemaVersion = 0U;
    std::string Version;
    std::string Tag;
    std::string Commit;
    std::string PublishedAt;
    uint32_t TitlePluginAbi = 0U;
    uint32_t MemoryWriteObsAbi = 0U;
    std::string NroUrl;
    std::string NroSha256;
    uint64_t NroSize = 0U;
    std::string Notes;
};

struct SwitchReleaseListEntry {
    std::string Tag;
    std::string Label;
    std::string ManifestUrl;
    bool PreRelease = false;
};

struct SwitchInstalledVersion {
    std::string Version;
    uint32_t TitlePluginAbi = 0U;
    uint32_t MemoryWriteObsAbi = 0U;
};

enum class SwitchUpdateStatus {
    Invalid,
    UpToDate,
    Available,
    RequiresPcRebuild,
};

struct SwitchUpdateEvaluation {
    SwitchUpdateStatus Status = SwitchUpdateStatus::Invalid;
    std::string Message;
};

enum class SwitchUpdaterUiPhase : uint8_t {
    Idle,
    Checking,
    UpToDate,
    UpdateAvailable,
    RequiresPcRebuild,
    Downloading,
    InstalledReadyToRestart,
    Error,
};

enum class SwitchUpdaterUiAction : uint8_t {
    None,
    StartCheck,
    StartDownloadAndInstall,
    RestartApp,
};

struct SwitchUpdaterUiSnapshot {
    SwitchUpdaterUiPhase Phase = SwitchUpdaterUiPhase::Idle;
    std::string ChipText;
    std::string NoteText;
    uint8_t ProgressPercent = 0U;
    bool HasPendingManifest = false;
    SwitchReleaseManifest PendingManifest;
};

// Normalises Switch Homebrew Loader argv[0] to a safe sdmc:/.../*.nro path,
// falling back to "sdmc:/switch/sm3dl/sm3dl.nro" if argv[0] is missing or invalid.
[[nodiscard]] std::string ResolveSwitchSelfNroPath(std::string_view argv0);

// Thread-safe state machine driving the opt-in Switch Settings menu updater row.
// Pure and host-testable: networking and filesystem swap run on a caller-owned
// joined worker thread and report completion through On* callbacks.
class SwitchUpdaterUiController {
  public:
    SwitchUpdaterUiController(SwitchInstalledVersion installed,
                              std::string manifestUrl,
                              bool oneTapAutoInstall = true);

    void SetManifestUrl(std::string manifestUrl);
    [[nodiscard]] std::string ManifestUrl() const;
    void SetAllowDowngrade(bool allow);
    [[nodiscard]] bool AllowDowngrade() const;
    [[nodiscard]] bool OneTapAutoInstall() const noexcept { return mOneTapAutoInstall; }

    // Triggered when the player presses A on the updater row.
    [[nodiscard]] SwitchUpdaterUiAction Activate(
        SwitchReleaseManifest* outManifestToInstall = nullptr);

    void OnCheckCompleted(bool ok, const SwitchReleaseManifest& manifest,
                          std::string_view error = {});
    // Completes a silent background launch check without entering Error state
    // when offline. Returns true and populates outToastText when a newer
    // version is available so the runtime can display a subtle notification.
    [[nodiscard]] bool OnBackgroundCheckCompleted(bool ok,
                                                  const SwitchReleaseManifest& manifest,
                                                  std::string* outToastText = nullptr);
    // In one-tap mode, immediately transitions UpdateAvailable -> Downloading
    // and returns the verified manifest for the same worker thread to download.
    [[nodiscard]] bool TryStartPendingDownload(SwitchReleaseManifest* outManifest);
    void OnDownloadProgress(uint64_t downloadedBytes, uint64_t totalBytes);
    void OnInstallCompleted(bool ok, std::string_view error = {});
    void OnCancelled();
    // Returns true once after install completes in one-tap mode so the UI can
    // automatically schedule envSetNextLoad and relaunch the updated NRO.
    [[nodiscard]] bool ConsumeAutoRestart();
    void OnReloadUnavailable(std::string_view detail = {});

    void SetLaunchedViaForwarder(bool viaForwarder);
    [[nodiscard]] bool LaunchedViaForwarder() const;

    [[nodiscard]] SwitchUpdaterUiSnapshot Snapshot() const;

  private:
    mutable std::mutex mMutex;
    SwitchInstalledVersion mInstalled;
    std::string mManifestUrl;
    bool mOneTapAutoInstall = true;
    bool mAllowDowngrade = false;
    bool mLaunchedViaForwarder = false;
    SwitchUpdaterUiPhase mPhase = SwitchUpdaterUiPhase::Idle;
    SwitchReleaseManifest mPendingManifest;
    bool mHasPendingManifest = false;
    bool mAutoRestartPending = false;
    bool mManualRelaunchNote = false;
    bool mCancelledNote = false;
    uint64_t mDownloadedBytes = 0U;
    uint64_t mTotalBytes = 0U;
    uint8_t mProgressPercent = 0U;
    std::string mErrorMessage;
};

// Returns true on Nintendo Switch when the current process was launched from
// an installed HOME Menu NRO forwarder (detected via /nextNroPath inside the
// forwarder's RomFS). Always returns false on non-Switch hosts.
[[nodiscard]] bool DetectSwitchForwarderLaunch() noexcept;

// Parses a semantic version string such as "0.2.1", "v1.0.0", or "0.2.0-rc1".
[[nodiscard]] bool ParseSwitchSemver(std::string_view text, SwitchSemver& out) noexcept;

// Returns <0 if a < b, 0 if equal, >0 if a > b (pre-release < stable).
[[nodiscard]] int CompareSwitchSemver(const SwitchSemver& a, const SwitchSemver& b) noexcept;

// Longest URL the updater follows. GitHub's signed release-asset redirects
// (release-assets.githubusercontent.com with sig= and jwt= queries) measured
// 933 characters on 2026-12-11, so the cap leaves room for longer tokens.
inline constexpr size_t kSwitchUpdaterMaxUrlChars = 4096U;

// Returns true iff url is an HTTPS GitHub Release asset URL with no whitespace or control bytes.
[[nodiscard]] bool ValidateSwitchReleaseUrl(std::string_view url) noexcept;

// Returns true iff url is an HTTPS GitHub Releases API endpoint URL
// ("https://api.github.com/repos/...") with no whitespace, control bytes, or "..".
[[nodiscard]] bool ValidateSwitchReleasesApiUrl(std::string_view url) noexcept;

// Derives a rolling pre-release manifest URL from a standard GitHub
// "/releases/latest/download/<asset>" stable manifest URL by rewriting it to
// "/releases/download/prerelease/<asset>". Returns an empty string if stableUrl
// does not contain "/releases/latest/download/".
[[nodiscard]] std::string DeriveSwitchPrereleaseManifestUrl(std::string_view stableUrl);

// Derives the GitHub Releases API URL ("https://api.github.com/repos/<owner>/<repo>/releases?per_page=15")
// from a GitHub Release download URL ("https://github.com/<owner>/<repo>/releases/...").
[[nodiscard]] std::string DeriveSwitchReleasesApiUrl(std::string_view releaseUrl);

// Extracts the release manifest filename (final path segment without query string)
// from a GitHub Release download URL.
[[nodiscard]] std::string ExtractSwitchManifestAssetName(std::string_view releaseUrl);

// Parses a GitHub Releases API JSON array into SwitchReleaseListEntry records,
// keeping non-draft releases that contain an asset matching expectedManifestAsset.
[[nodiscard]] bool ParseSwitchReleasesApiJson(std::string_view jsonText,
                                              std::string_view expectedManifestAsset,
                                              std::vector<SwitchReleaseListEntry>& out,
                                              std::string* error = nullptr);

// Total time limit in seconds for downloading an NRO of nroSize bytes: 120 s
// plus 32 KiB/s of transfer, at least 180 s. Stalled transfers end earlier
// through the low-speed limit, and B cancels at any time.
[[nodiscard]] long SwitchUpdateDownloadTimeoutSeconds(uint64_t nroSize) noexcept;

// Short player-facing reason for an HTTP status that ended a request
// (at most 68 characters, the width of the settings menu's error line).
[[nodiscard]] std::string DescribeSwitchHttpFailure(long httpStatus);

// Computes lowercase 64-character hex SHA-256 of bytes.
[[nodiscard]] std::string ComputeSha256Hex(std::span<const uint8_t> bytes);

// Parses and validates a sm3dl-switch-release.json v1 manifest.
[[nodiscard]] bool ParseSwitchReleaseManifestJson(std::string_view jsonText,
                                                  SwitchReleaseManifest& out,
                                                  std::string* error = nullptr);

// True when the release's NRO (the last path part of nroUrl, without a query)
// is named nroFilename, ignoring letter case. A port's updater URL that points
// at another game's releases then can never install that game's NRO.
[[nodiscard]] bool SwitchReleaseNroMatchesTitle(std::string_view nroUrl,
                                                std::string_view nroFilename) noexcept;

// Decides whether an in-console NRO update can be applied directly, is already
// current, or requires a PC rebuild of the user's title plugin (ABI mismatch).
// A release whose NRO is not this title's NroFilename (TitleHooks) is Invalid.
// When allowDowngrade is true (developer mode), older releases with matching
// ABIs also return Available so testers can switch back to earlier builds.
[[nodiscard]] SwitchUpdateEvaluation EvaluateSwitchUpdate(
    const SwitchInstalledVersion& installed,
    const SwitchReleaseManifest& manifest,
    bool allowDowngrade = false);

// Verifies that bytes match manifest.NroSize, contain a valid Switch NRO0
// header (magic at +0x10 and valid embedded size at +0x18), and match manifest.NroSha256.
[[nodiscard]] bool VerifyNroImageBytes(std::span<const uint8_t> bytes,
                                       const SwitchReleaseManifest& manifest,
                                       std::string* error = nullptr);

// Verifies a staged NRO file on disk using streaming 64 KiB reads (size, NRO0
// header, optional ASET magic, and SHA-256) without buffering the full image in RAM.
[[nodiscard]] bool VerifyNroFileOnDisk(const std::filesystem::path& filePath,
                                       const SwitchReleaseManifest& manifest,
                                       std::string* error = nullptr);

// Replaces the trailing ASET Homebrew Menu JPEG icon inside nroPath using the
// locally extracted 3DS icon at iconPath via streaming 64 KiB I/O (< 256 KiB RAM).
// Keeps NRO0 executable bytes, NACP, and RomFS intact. Leaves nroPath untouched
// and returns false if iconPath is missing/invalid or nroPath lacks ASET.
[[nodiscard]] bool PatchNroAsetIconFile(const std::filesystem::path& nroPath,
                                        const std::filesystem::path& iconPath,
                                        std::string* error = nullptr);

// Re-verifies an already-written staged .part file on storage and atomically
// swaps it into targetNroPath via .bak with rollback on rename failure.
// Removes stagedPartPath if verification or swap fails.
[[nodiscard]] bool FinalizeStagedNroFile(const std::filesystem::path& stagedPartPath,
                                         const std::filesystem::path& targetNroPath,
                                         const SwitchReleaseManifest& manifest,
                                         std::string* error = nullptr);

// Atomically stages, re-verifies on disk, and swaps targetNroPath via
// .part/.bak with automatic rollback on rename failure.
[[nodiscard]] bool StageAndSwapNroFile(const std::filesystem::path& targetNroPath,
                                       std::span<const uint8_t> nroBytes,
                                       const SwitchReleaseManifest& manifest,
                                       std::string* error = nullptr);

// Removes stale .part (and .bak only when targetNroPath exists) left behind
// if the console lost power mid-update. Never deletes .bak if targetNroPath is absent.
void CleanupStaleUpdaterArtifacts(const std::filesystem::path& targetNroPath) noexcept;

// Returns true for HTTP 301/302/303/307/308 redirect status codes.
[[nodiscard]] bool IsSwitchHttpsRedirectStatus(long httpStatus) noexcept;

// Validates a redirect target URL returned by libcurl before following the hop.
// Enforces the GitHub HTTPS allowlist so no request is ever sent to another host.
[[nodiscard]] bool ValidateSwitchRedirectTarget(long httpStatus,
                                                std::string_view redirectUrl,
                                                std::string& nextUrl,
                                                std::string* error = nullptr);

// Formats the argv string passed to libnx envSetNextLoad(nroPath, argv),
// quoting paths that contain spaces so Homebrew Loader keeps argv[0] intact.
[[nodiscard]] std::string FormatSwitchNextLoadArgv(std::string_view nroPath);

// Checks whether availableBytes covers requiredNroSize plus 4 MiB safety headroom.
// Returns true if availableBytes is static_cast<uint64_t>(-1) (filesystem space unknown).
[[nodiscard]] bool HasSufficientUpdateSpace(uint64_t availableBytes,
                                            uint64_t requiredNroSize,
                                            std::string* error = nullptr);

// Queries free space on the filesystem holding targetNroPath before downloading.
// If the OS cannot report space, allows the download rather than spuriously failing.
[[nodiscard]] bool CheckSwitchUpdateFreeSpace(const std::filesystem::path& targetNroPath,
                                              uint64_t requiredNroSize,
                                              std::string* error = nullptr);

#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER_CURL)
using SwitchUpdateProgressCallback = void (*)(uint64_t downloadedBytes,
                                              uint64_t totalBytes,
                                              void* userData);

// Fetches and parses sm3dl-switch-release.json over verified HTTPS (libcurl
// backed by Horizon OS native ssl service and system root CAs). Strictly opt-in:
// caller invokes only after explicit user action in the Settings menu.
[[nodiscard]] bool FetchSwitchReleaseManifestHttps(std::string_view manifestUrl,
                                                   SwitchReleaseManifest& out,
                                                   std::string* error = nullptr,
                                                   const std::atomic<bool>* cancelFlag = nullptr,
                                                   bool silentBackground = false);

// Fetches the GitHub Releases API list over verified HTTPS and parses compatible
// releases containing manifestAssetName (developer-mode version switcher).
[[nodiscard]] bool FetchSwitchReleaseListHttps(std::string_view apiUrl,
                                               std::string_view manifestAssetName,
                                               std::vector<SwitchReleaseListEntry>& out,
                                               std::string* error = nullptr,
                                               const std::atomic<bool>* cancelFlag = nullptr);

// Streams the NRO referenced by manifest directly to targetNroPath.part over
// verified HTTPS, re-verifies NRO0/ASET + SHA-256 on storage, and atomically
// swaps targetNroPath with rollback on error.
[[nodiscard]] bool DownloadAndInstallSwitchUpdateHttps(
    const SwitchReleaseManifest& manifest,
    const std::filesystem::path& targetNroPath,
    SwitchUpdateProgressCallback progress = nullptr,
    void* progressUserData = nullptr,
    std::string* error = nullptr,
    const std::atomic<bool>* cancelFlag = nullptr);

// Requests that the Switch Homebrew Loader relaunch nroPath when this process exits.
[[nodiscard]] bool ScheduleSwitchNroReload(const char* nroPath,
                                           std::string* error = nullptr) noexcept;
#endif

} // namespace Sm3dlNativeGame
