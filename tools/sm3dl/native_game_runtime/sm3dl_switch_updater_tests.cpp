// Host tests for sm3dl_switch_updater.{h,cpp}: semver comparison, release URL
// validation, manifest JSON parsing, ABI compatibility gating, NRO0 + SHA-256
// verification, and atomic SD-card file swap.
#include "sm3dl_switch_updater.h"
#include "sm3dl_title_hooks.h"
#include "starboard_title_hooks.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace Sm3dlNativeGame;

int gChecks = 0;

void Require(bool cond, const std::string& msg) {
    ++gChecks;
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

std::vector<uint8_t> BuildFakeNro(size_t size, uint8_t fill) {
    std::vector<uint8_t> buf(size, fill);
    buf[0x10] = 'N';
    buf[0x11] = 'R';
    buf[0x12] = 'O';
    buf[0x13] = '0';
    const uint32_t sz = static_cast<uint32_t>(size);
    std::memcpy(buf.data() + 0x18, &sz, sizeof(sz));
    return buf;
}

} // namespace

int main() {
    try {
        // 1. Semver parsing & ordering.
        SwitchSemver v1{}, v2{}, vPre{}, vRc2{}, vRc10{}, vRcBare{}, vNumPre{};
        Require(ParseSwitchSemver("v0.2.0", v1), "parse v0.2.0");
        Require(ParseSwitchSemver("0.2.1", v2), "parse 0.2.1");
        Require(ParseSwitchSemver("0.2.0-beta.1", vPre), "parse prerelease");
        Require(ParseSwitchSemver("0.2.0-rc.2", vRc2), "parse rc.2");
        Require(ParseSwitchSemver("0.2.0-rc.10", vRc10), "parse rc.10");
        Require(ParseSwitchSemver("0.2.0-rc", vRcBare), "parse rc");
        Require(ParseSwitchSemver("0.2.0-1", vNumPre), "parse numeric prerelease");
        Require(CompareSwitchSemver(vPre, v1) < 0, "prerelease < stable");
        Require(CompareSwitchSemver(vRc2, vRc10) < 0, "numeric prerelease 2 < 10");
        Require(CompareSwitchSemver(vRc10, vRc2) > 0, "numeric prerelease 10 > 2");
        Require(CompareSwitchSemver(vRcBare, vRc2) < 0, "fewer prerelease fields < more fields");
        Require(CompareSwitchSemver(vNumPre, vPre) < 0, "numeric prerelease < alphanumeric");
        Require(CompareSwitchSemver(v1, v2) < 0, "0.2.0 < 0.2.1");
        Require(CompareSwitchSemver(v2, v2) == 0, "equal semver");
        SwitchSemver bad{};
        Require(!ParseSwitchSemver("0.2", bad), "reject 2-part version");
        Require(!ParseSwitchSemver("0.2.0-", bad), "reject empty prerelease");
        Require(!ParseSwitchSemver("abc", bad), "reject non-numeric semver");

        // 2. Release URL allowlist.
        Require(ValidateSwitchReleaseUrl("https://github.com/starboard-nx/sm3dl-switch/releases/download/v0.2.0/sm3dl.nro"),
                "allow github.com release asset URL");
        Require(ValidateSwitchReleaseUrl("https://objects.githubusercontent.com/github-production-release-asset/123/sm3dl.nro"),
                "allow objects.githubusercontent.com URL");
        Require(!ValidateSwitchReleaseUrl("http://github.com/starboard-nx/sm3dl-switch/sm3dl.nro"),
                "reject plain HTTP URL");
        Require(!ValidateSwitchReleaseUrl("https://evil.example.com/sm3dl.nro"),
                "reject non-GitHub host");
        Require(!ValidateSwitchReleaseUrl("https://github.com/starboard-nx/../sm3dl.nro"),
                "reject path traversal");
        Require(ValidateSwitchReleaseUrl(
                    "https://objects.githubusercontent.com/github-production-release-asset/123/sm3dl.nro?token=a..b"),
                "allow dots inside signed redirect query strings");
        Require(!ValidateSwitchReleaseUrl("https://github.com/starboard-nx/sm3dl.nro\n"),
                "reject control characters");
        Require(!ValidateSwitchReleaseUrl("https://github.com/starboard-nx\\sm3dl.nro"),
                "reject backslashes in release URL");

        // 3. NIST SHA-256 test vector ("abc").
        const uint8_t abc[] = {'a', 'b', 'c'};
        Require(ComputeSha256Hex(abc) ==
                    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                "NIST SHA-256('abc') mismatch");

        // 4. Manifest parsing, ABI gating, and NRO verification.
        const auto fakeNro = BuildFakeNro(512U, 0x5AU);
        const std::string nroSha = ComputeSha256Hex(fakeNro);
        const std::string manifestJson =
            std::string("{\"schema_version\":1,\"version\":\"0.3.0\",\"tag\":\"v0.3.0\",") +
            "\"commit\":\"1234abcd\",\"published_at\":\"2026-12-15T00:00:00Z\"," +
            "\"title_plugin_abi\":2,\"memory_write_obs_abi\":3," +
            "\"nro_url\":\"https://github.com/starboard-nx/sm3dl-switch/releases/download/v0.3.0/sm3dl.nro\"," +
            "\"nro_sha256\":\"" + nroSha + "\",\"nro_size\":512,\"notes\":\"Performance update\"}";

        SwitchReleaseManifest manifest{};
        std::string err;
        Require(ParseSwitchReleaseManifestJson(manifestJson, manifest, &err),
                "parse valid manifest: " + err);
        Require(manifest.Version == "0.3.0" && manifest.TitlePluginAbi == 2U &&
                    manifest.MemoryWriteObsAbi == 3U && manifest.NroSize == 512U,
                "manifest fields mismatch");

        // Compatible newer version -> Available.
        const auto evalAvail = EvaluateSwitchUpdate({"0.2.0", 2U, 3U}, manifest);
        Require(evalAvail.Status == SwitchUpdateStatus::Available, "expected Available");

        // Same or newer installed -> UpToDate.
        const auto evalSame = EvaluateSwitchUpdate({"0.3.0", 2U, 3U}, manifest);
        Require(evalSame.Status == SwitchUpdateStatus::UpToDate, "expected UpToDate for same");
        const auto evalNewer = EvaluateSwitchUpdate({"0.4.0", 2U, 3U}, manifest);
        Require(evalNewer.Status == SwitchUpdateStatus::UpToDate, "expected UpToDate for newer");

        // ABI mismatch -> RequiresPcRebuild (never bricks user's working install!).
        const auto evalAbi = EvaluateSwitchUpdate({"0.2.0", 2U, 2U}, manifest);
        Require(evalAbi.Status == SwitchUpdateStatus::RequiresPcRebuild, "expected RequiresPcRebuild");
        Require(evalAbi.Message.find(std::string(StarboardCtr::GetTitleHooks().Identity.PluginFilename)) !=
                    std::string::npos,
                "PC rebuild message names the title's plugin: " + evalAbi.Message);

        // A release of another game (its NRO is not this title's NroFilename) never installs.
        Require(SwitchReleaseNroMatchesTitle(manifest.NroUrl, "sm3dl.nro"), "own NRO name matches");
        Require(SwitchReleaseNroMatchesTitle("https://github.com/a/b/releases/download/v1/SM3DL.NRO", "sm3dl.nro"),
                "NRO name compare ignores letter case");
        Require(SwitchReleaseNroMatchesTitle(
                    "https://release-assets.githubusercontent.com/x/sm3dl.nro?sig=a%2Fb&jwt=c.d", "sm3dl.nro"),
                "query after the NRO name is ignored");
        Require(!SwitchReleaseNroMatchesTitle("https://github.com/a/other-switch/releases/download/v1/other.nro",
                                              "sm3dl.nro"),
                "another game's NRO does not match");
        Require(!SwitchReleaseNroMatchesTitle("https://github.com/a/b/releases/download/v1/xsm3dl.nro", "sm3dl.nro"),
                "a longer name does not match");
        Require(!SwitchReleaseNroMatchesTitle(manifest.NroUrl, ""), "an empty title NRO name never matches");
        SwitchReleaseManifest otherGame = manifest;
        otherGame.NroUrl = "https://github.com/starboard-nx/other-switch/releases/download/v0.3.0/other.nro";
        const auto evalOther = EvaluateSwitchUpdate({"0.2.0", 2U, 3U}, otherGame);
        Require(evalOther.Status == SwitchUpdateStatus::Invalid &&
                    evalOther.Message.find("not for this game") != std::string::npos &&
                    evalOther.Message.size() <= 68U,
                "another game's release is refused: " + evalOther.Message);

        // NRO0 + SHA-256 verification.
        Require(VerifyNroImageBytes(fakeNro, manifest, &err), "verify valid NRO: " + err);
        auto asetNro = fakeNro;
        asetNro.insert(asetNro.end(), {'A', 'S', 'E', 'T', 0, 0, 0, 0});
        SwitchReleaseManifest asetManifest = manifest;
        asetManifest.NroSize = asetNro.size();
        asetManifest.NroSha256 = ComputeSha256Hex(asetNro);
        Require(VerifyNroImageBytes(asetNro, asetManifest, &err), "verify NRO with ASET section: " + err);
        auto badAsetNro = asetNro;
        badAsetNro[512] = 'Z';
        asetManifest.NroSha256 = ComputeSha256Hex(badAsetNro);
        Require(!VerifyNroImageBytes(badAsetNro, asetManifest, &err), "reject NRO with bad trailing asset magic");
        auto corruptNro = fakeNro;
        corruptNro[0x80] ^= 0xFFU;
        Require(!VerifyNroImageBytes(corruptNro, manifest, &err), "reject SHA mismatch");
        auto badMagic = fakeNro;
        badMagic[0x10] = 'X';
        SwitchReleaseManifest badMagicManifest = manifest;
        badMagicManifest.NroSha256 = ComputeSha256Hex(badMagic);
        Require(!VerifyNroImageBytes(badMagic, badMagicManifest, &err), "reject non-NRO0 magic");

        // 5. Atomic stage + disk re-verify + swap.
        const auto tmpDir = std::filesystem::temp_directory_path() / "sm3dl_updater_test_dir";
        std::filesystem::remove_all(tmpDir);
        const auto targetPath = tmpDir / "sm3dl.nro";
        const auto oldNro = BuildFakeNro(512U, 0x11U);
        std::filesystem::create_directories(tmpDir);
        {
            std::ofstream f(targetPath, std::ios::binary);
            f.write(reinterpret_cast<const char*>(oldNro.data()), static_cast<std::streamsize>(oldNro.size()));
        }
        Require(StageAndSwapNroFile(targetPath, fakeNro, manifest, &err), "StageAndSwapNroFile: " + err);
        Require(!std::filesystem::exists(targetPath.string() + ".part"), ".part cleaned up");
        Require(!std::filesystem::exists(targetPath.string() + ".bak"), ".bak cleaned up");
        std::vector<uint8_t> swapped(512U, 0U);
        {
            std::ifstream f(targetPath, std::ios::binary);
            f.read(reinterpret_cast<char*>(swapped.data()), static_cast<std::streamsize>(swapped.size()));
        }
        Require(swapped == fakeNro, "swapped file bytes match new NRO");
        {
            std::ifstream vf(tmpDir / "version.txt");
            std::string verLine;
            std::getline(vf, verLine);
            Require(verLine == "0.3.0-1234abc", "version.txt updated with version-commit7: " + verLine);
        }

        // Bad bytes must NOT touch existing installed NRO or version.txt.
        SwitchReleaseManifest corruptManifest = manifest;
        corruptManifest.Version = "0.9.9";
        corruptManifest.Commit = "deadbeef";
        Require(!StageAndSwapNroFile(targetPath, corruptNro, corruptManifest, &err),
                "corrupt bytes rejected before swap");
        std::vector<uint8_t> stillGood(512U, 0U);
        {
            std::ifstream f(targetPath, std::ios::binary);
            f.read(reinterpret_cast<char*>(stillGood.data()), static_cast<std::streamsize>(stillGood.size()));
        }
        Require(stillGood == fakeNro, "existing NRO intact after rejected update");
        {
            std::ifstream vf(tmpDir / "version.txt");
            std::string verLine;
            std::getline(vf, verLine);
            Require(verLine == "0.3.0-1234abc", "version.txt untouched after rejected update");
        }

        // Commit-less release writes bare semver; prerelease does not double-dash.
        SwitchReleaseManifest noCommitManifest = manifest;
        noCommitManifest.Version = "v0.3.1";
        noCommitManifest.Commit.clear();
        Require(StageAndSwapNroFile(targetPath, fakeNro, noCommitManifest, &err),
                "StageAndSwapNroFile without commit: " + err);
        {
            std::ifstream vf(tmpDir / "version.txt");
            std::string verLine;
            std::getline(vf, verLine);
            Require(verLine == "0.3.1", "commit-less version.txt strips leading v: " + verLine);
        }

        // Startup hygiene: removes .part and .bak when target exists; preserves .bak when target is absent.
        {
            const std::filesystem::path partPath = targetPath.string() + ".part";
            const std::filesystem::path bakPath = targetPath.string() + ".bak";
            {
                std::ofstream(partPath, std::ios::binary) << "partial";
                std::ofstream(bakPath, std::ios::binary) << "backup";
            }
            CleanupStaleUpdaterArtifacts(targetPath);
            Require(!std::filesystem::exists(partPath), "cleanup removed stale .part");
            Require(!std::filesystem::exists(bakPath), "cleanup removed stale .bak when target exists");
            Require(std::filesystem::exists(targetPath), "cleanup kept intact target NRO");

            std::filesystem::remove(targetPath);
            {
                std::ofstream(partPath, std::ios::binary) << "partial";
                std::ofstream(bakPath, std::ios::binary) << "backup";
            }
            CleanupStaleUpdaterArtifacts(targetPath);
            Require(!std::filesystem::exists(partPath), "cleanup removed stale .part when target missing");
            Require(std::filesystem::exists(bakPath), "cleanup preserved .bak when target is missing");

            CleanupStaleUpdaterArtifacts({});
        }
        std::filesystem::remove_all(tmpDir);

        // 6. Self-NRO path normalisation (Switch Homebrew Loader argv[0]).
        Require(ResolveSwitchSelfNroPath("sdmc:/switch/sm3dl/sm3dl.nro") ==
                    "sdmc:/switch/sm3dl/sm3dl.nro",
                "preserve valid sdmc:/ NRO path");
        Require(ResolveSwitchSelfNroPath("/switch/sm3dl/sm3dl.NRO") ==
                    "sdmc:/switch/sm3dl/sm3dl.NRO",
                "prepend sdmc: to absolute /switch/*.NRO path");
        Require(ResolveSwitchSelfNroPath("sdmc://switch/sm3dl/sm3dl.nro") ==
                    "sdmc:/switch/sm3dl/sm3dl.nro",
                "normalize duplicate slashes in sdmc:// path");
        Require(ResolveSwitchSelfNroPath("sdmc:/.nro") == "sdmc:/switch/sm3dl/sm3dl.nro",
                "reject degenerate .nro path without filename");
        Require(ResolveSwitchSelfNroPath("") == "sdmc:/switch/sm3dl/sm3dl.nro",
                "empty argv0 falls back to default");
        Require(ResolveSwitchSelfNroPath("sm3dl.nro") == "sdmc:/switch/sm3dl/sm3dl.nro",
                "relative argv0 falls back to default");
        Require(ResolveSwitchSelfNroPath("sdmc:/switch/../evil.nro") ==
                    "sdmc:/switch/sm3dl/sm3dl.nro",
                "reject path traversal in argv0");
        Require(ResolveSwitchSelfNroPath("sdmc:/switch/sm3dl/not_an_nro.bin") ==
                    "sdmc:/switch/sm3dl/sm3dl.nro",
                "reject non-.nro argv0");

        // 7. SwitchUpdaterUiController full state machine & concurrent snapshot safety.
        const std::string manifestUrl =
            "https://github.com/example/sm3dl-switch/releases/latest/download/sm3dl-switch-release.json";
        {
            // Missing URL refuses network check cleanly.
            SwitchUpdaterUiController unconfigured({"0.2.0", 2U, 3U}, "");
            Require(unconfigured.Activate() == SwitchUpdaterUiAction::None,
                    "empty manifest URL returns None");
            const auto snap = unconfigured.Snapshot();
            Require(snap.Phase == SwitchUpdaterUiPhase::Error && snap.ChipText == "retry" &&
                        snap.NoteText.find("update_url") != std::string::npos,
                    "empty manifest URL sets Error with guidance");
        }
        {
            SwitchUpdaterUiController ui({"0.2.0", 2U, 3U}, manifestUrl, /*oneTapAutoInstall=*/false);
            Require(ui.Snapshot().Phase == SwitchUpdaterUiPhase::Idle &&
                        ui.Snapshot().ChipText == "v0.2.0" &&
                        ui.Snapshot().NoteText.find("press A to check for updates") != std::string::npos,
                    "initial Idle snapshot shows current version and check prompt");
            Require(ui.Activate() == SwitchUpdaterUiAction::StartCheck,
                    "first Activate starts check");
            Require(ui.Snapshot().Phase == SwitchUpdaterUiPhase::Checking &&
                        ui.Snapshot().ChipText == "checking",
                    "Checking state active");
            Require(ui.Activate() == SwitchUpdaterUiAction::None,
                    "double press while Checking ignored");

            // Network error -> Error -> retry starts check again.
            ui.OnCheckCompleted(false, {}, "DNS lookup failed");
            Require(ui.Snapshot().Phase == SwitchUpdaterUiPhase::Error &&
                        ui.Snapshot().ChipText == "retry",
                    "network failure transitions to Error");
            Require(ui.Activate() == SwitchUpdaterUiAction::StartCheck,
                    "retry after Error starts check");

            // Up-to-date -> UpToDate -> can re-check later.
            SwitchReleaseManifest sameManifest = manifest;
            sameManifest.Version = "0.2.0";
            ui.OnCheckCompleted(true, sameManifest);
            Require(ui.Snapshot().Phase == SwitchUpdaterUiPhase::UpToDate &&
                        ui.Snapshot().ChipText == "up to date" &&
                        ui.Snapshot().NoteText.find("latest version") != std::string::npos,
                    "same version transitions to UpToDate");
            Require(ui.Activate() == SwitchUpdaterUiAction::StartCheck,
                    "re-check from UpToDate");

            // ABI mismatch -> RequiresPcRebuild (blocks unsafe NRO swap).
            SwitchReleaseManifest abiManifest = manifest;
            abiManifest.MemoryWriteObsAbi = 4U;
            ui.OnCheckCompleted(true, abiManifest);
            Require(ui.Snapshot().Phase == SwitchUpdaterUiPhase::RequiresPcRebuild &&
                        ui.Snapshot().ChipText == "PC setup",
                    "ABI bump transitions to RequiresPcRebuild");
            Require(ui.Activate() == SwitchUpdaterUiAction::StartCheck,
                    "activating RequiresPcRebuild only re-checks, never downloads");

            // Compatible newer release -> UpdateAvailable -> confirm -> Download -> Restart.
            ui.OnCheckCompleted(true, manifest);
            Require(ui.Snapshot().Phase == SwitchUpdaterUiPhase::UpdateAvailable &&
                        ui.Snapshot().ChipText == "install",
                    "compatible release transitions to UpdateAvailable");
            SwitchReleaseManifest toInstall{};
            Require(ui.Activate(&toInstall) == SwitchUpdaterUiAction::StartDownloadAndInstall &&
                        toInstall.Version == "0.3.0",
                    "confirming UpdateAvailable returns StartDownloadAndInstall");
            Require(ui.Activate() == SwitchUpdaterUiAction::None,
                    "press during Downloading ignored");

            // Threaded progress updates + concurrent UI snapshots (verified under TSan).
            std::thread worker([&] {
                for (uint64_t step = 0U; step <= 100U; step += 10U) {
                    ui.OnDownloadProgress(step * 1024U, 100U * 1024U);
                }
                ui.OnInstallCompleted(true);
            });
            for (int i = 0; i < 64; ++i) {
                const auto s = ui.Snapshot();
                Require(!s.ChipText.empty() && !s.NoteText.empty(),
                        "concurrent Snapshot always coherent");
            }
            worker.join();

            const auto doneSnap = ui.Snapshot();
            Require(doneSnap.Phase == SwitchUpdaterUiPhase::InstalledReadyToRestart &&
                        doneSnap.ChipText == "restart" && doneSnap.ProgressPercent == 100U,
                    "completed install transitions to InstalledReadyToRestart");
            Require(ui.Activate() == SwitchUpdaterUiAction::RestartApp,
                    "pressing A after install returns RestartApp");

            // Graceful note if Homebrew Loader reload is unavailable.
            ui.OnReloadUnavailable("envSetNextLoad unsupported");
            const auto manualSnap = ui.Snapshot();
            Require(manualSnap.Phase == SwitchUpdaterUiPhase::InstalledReadyToRestart &&
                        manualSnap.ChipText == "updated" &&
                        manualSnap.NoteText.find("Homebrew Menu") != std::string::npos,
                    "OnReloadUnavailable shows Homebrew Menu manual relaunch note");
            Require(ui.Activate() == SwitchUpdaterUiAction::None,
                    "Activate after OnReloadUnavailable does not re-trigger RestartApp");
            // When launched via a HOME Menu forwarder, avoid naming Homebrew Menu.
            ui.SetLaunchedViaForwarder(true);
            const auto fwdSnap = ui.Snapshot();
            Require(fwdSnap.NoteText.find("reopen the game") != std::string::npos &&
                        fwdSnap.NoteText.find("Homebrew Menu") == std::string::npos,
                    "forwarder launch shows game-generic manual relaunch note");
        }
        {
            // Default one-tap mode: single Activate -> Check -> TryStartPendingDownload -> Install -> Auto-relaunch.
            SwitchUpdaterUiController oneTap({"0.2.0", 2U, 3U}, manifestUrl);
            Require(oneTap.OneTapAutoInstall(), "one-tap mode is enabled by default");
            Require(oneTap.Snapshot().Phase == SwitchUpdaterUiPhase::Idle &&
                        oneTap.Snapshot().ChipText == "v0.2.0",
                    "one-tap initial Idle chip shows current version");
            Require(oneTap.Activate() == SwitchUpdaterUiAction::StartCheck,
                    "one-tap Activate starts check");
            // Cancel while checking returns cleanly to Idle.
            oneTap.OnCancelled();
            Require(oneTap.Snapshot().Phase == SwitchUpdaterUiPhase::Idle &&
                        oneTap.Snapshot().NoteText.find("cancelled") != std::string::npos,
                    "cancel during Checking resets cleanly to Idle");
            // Second tap: full one-tap check -> auto-download -> install -> auto-relaunch.
            Require(oneTap.Activate() == SwitchUpdaterUiAction::StartCheck,
                    "restart check after cancel");
            oneTap.OnCheckCompleted(true, manifest);
            SwitchReleaseManifest autoDl{};
            Require(oneTap.TryStartPendingDownload(&autoDl) && autoDl.Version == "0.3.0",
                    "one-tap TryStartPendingDownload transitions directly to Downloading");
            Require(oneTap.Snapshot().Phase == SwitchUpdaterUiPhase::Downloading,
                    "one-tap phase is Downloading");
            oneTap.OnDownloadProgress(50U * 1024U, 100U * 1024U);
            Require(oneTap.Snapshot().ChipText == "50%", "one-tap progress shows 50%");
            oneTap.OnDownloadProgress(100U * 1024U, 100U * 1024U);
            Require(oneTap.Snapshot().ChipText == "installing", "one-tap 100% shows installing");
            oneTap.OnInstallCompleted(true);
            const auto relaunchSnap = oneTap.Snapshot();
            Require(relaunchSnap.Phase == SwitchUpdaterUiPhase::InstalledReadyToRestart &&
                        relaunchSnap.ChipText == "relaunching",
                    "one-tap install transitions to relaunching");
            Require(oneTap.ConsumeAutoRestart(), "ConsumeAutoRestart fires once");
            Require(!oneTap.ConsumeAutoRestart(), "ConsumeAutoRestart does not fire twice");
        }
        {
            // Background launch update check: offline stays Idle silently; available sets UpdateAvailable + toast.
            SwitchUpdaterUiController bgOffline({"0.2.0", 2U, 3U}, manifestUrl);
            std::string toast;
            Require(!bgOffline.OnBackgroundCheckCompleted(false, {}, &toast) && toast.empty(),
                    "offline background check returns false without toast");
            Require(bgOffline.Snapshot().Phase == SwitchUpdaterUiPhase::Idle,
                    "offline background check stays Idle silently");

            SwitchReleaseManifest sameManifest = manifest;
            sameManifest.Version = "0.2.0";
            Require(!bgOffline.OnBackgroundCheckCompleted(true, sameManifest, &toast) && toast.empty(),
                    "up-to-date background check produces no toast");
            Require(bgOffline.Snapshot().Phase == SwitchUpdaterUiPhase::UpToDate,
                    "up-to-date background check sets UpToDate");

            SwitchUpdaterUiController bgAvail({"0.2.0", 2U, 3U}, manifestUrl);
            Require(bgAvail.OnBackgroundCheckCompleted(true, manifest, &toast) &&
                        toast == "Update available: v0.3.0" &&
                        toast.find("L3") == std::string::npos &&
                        toast.find("hold") == std::string::npos,
                    "newer compatible release triggers concise notification toast without shortcut hint");
            Require(bgAvail.Snapshot().Phase == SwitchUpdaterUiPhase::UpdateAvailable &&
                        bgAvail.Snapshot().ChipText == "install",
                    "background check transitions directly to UpdateAvailable");
        }

        // 8. Multi-chunk streaming disk verification (including ASET magic
        //    straddling the 64 KiB read boundary) and FinalizeStagedNroFile.
        {
            const auto streamDir = std::filesystem::temp_directory_path() / "sm3dl_updater_stream_dir";
            std::filesystem::remove_all(streamDir);
            std::filesystem::create_directories(streamDir);

            // Header size = 65534 -> ASET at [65534..65538) straddles 64 KiB (65536).
            auto largeNro = BuildFakeNro(65534U, 0x3CU);
            for (size_t i = 0x20U; i < largeNro.size(); ++i) {
                largeNro[i] = static_cast<uint8_t>((i * 131U + 17U) & 0xFFU);
            }
            largeNro.insert(largeNro.end(), {'A', 'S', 'E', 'T'});
            for (size_t i = 0U; i < 70000U; ++i) {
                largeNro.push_back(static_cast<uint8_t>((i * 29U + 7U) & 0xFFU));
            }
            SwitchReleaseManifest largeManifest = manifest;
            largeManifest.NroSize = largeNro.size();
            largeManifest.NroSha256 = ComputeSha256Hex(largeNro);

            const auto targetPath = streamDir / "sm3dl.nro";
            const auto partPath = streamDir / "sm3dl.nro.part";
            const auto origNro = BuildFakeNro(512U, 0x22U);
            {
                std::ofstream f(targetPath, std::ios::binary);
                f.write(reinterpret_cast<const char*>(origNro.data()),
                        static_cast<std::streamsize>(origNro.size()));
            }
            {
                std::ofstream f(partPath, std::ios::binary);
                f.write(reinterpret_cast<const char*>(largeNro.data()),
                        static_cast<std::streamsize>(largeNro.size()));
            }
            Require(VerifyNroFileOnDisk(partPath, largeManifest, &err),
                    "streaming VerifyNroFileOnDisk with boundary-straddling ASET: " + err);
            Require(FinalizeStagedNroFile(partPath, targetPath, largeManifest, &err),
                    "FinalizeStagedNroFile multi-chunk swap: " + err);
            Require(!std::filesystem::exists(partPath), "staged .part removed after finalize");
            Require(std::filesystem::file_size(targetPath) == largeNro.size(),
                    "target NRO has finalized multi-chunk size");

            // Corrupt the boundary-straddling ASET byte ('T' in chunk 1) and ensure
            // FinalizeStagedNroFile rejects, deletes .part, and leaves target intact.
            auto badAsetLarge = largeNro;
            badAsetLarge[65537U] = 'X';
            SwitchReleaseManifest badAsetManifest = largeManifest;
            badAsetManifest.NroSha256 = ComputeSha256Hex(badAsetLarge);
            {
                std::ofstream f(partPath, std::ios::binary);
                f.write(reinterpret_cast<const char*>(badAsetLarge.data()),
                        static_cast<std::streamsize>(badAsetLarge.size()));
            }
            Require(!FinalizeStagedNroFile(partPath, targetPath, badAsetManifest, &err),
                    "reject boundary-straddling bad ASET magic on disk");
            Require(!std::filesystem::exists(partPath),
                    "rejected staged .part cleaned up automatically");
            Require(VerifyNroFileOnDisk(targetPath, largeManifest, &err),
                    "existing target NRO untouched after rejected finalize: " + err);

            // Corrupt trailing payload byte in chunk 2 (SHA-256 mismatch) & oversized file.
            auto badShaLarge = largeNro;
            badShaLarge.back() ^= 0x01U;
            {
                std::ofstream f(partPath, std::ios::binary);
                f.write(reinterpret_cast<const char*>(badShaLarge.data()),
                        static_cast<std::streamsize>(badShaLarge.size()));
            }
            Require(!VerifyNroFileOnDisk(partPath, largeManifest, &err),
                    "reject SHA-256 mismatch in later chunk");

            auto oversized = largeNro;
            oversized.push_back(0U);
            {
                std::ofstream f(partPath, std::ios::binary);
                f.write(reinterpret_cast<const char*>(oversized.data()),
                        static_cast<std::streamsize>(oversized.size()));
            }
            Require(!VerifyNroFileOnDisk(partPath, largeManifest, &err),
                    "reject oversized staged NRO on disk");

            std::filesystem::remove_all(streamDir);
        }

        // 7. Redirect status/target validation & space-safe envSetNextLoad argv formatting.
        {
            Require(IsSwitchHttpsRedirectStatus(301L), "301 is redirect");
            Require(IsSwitchHttpsRedirectStatus(302L), "302 is redirect");
            Require(IsSwitchHttpsRedirectStatus(303L), "303 is redirect");
            Require(IsSwitchHttpsRedirectStatus(307L), "307 is redirect");
            Require(IsSwitchHttpsRedirectStatus(308L), "308 is redirect");
            Require(!IsSwitchHttpsRedirectStatus(200L), "200 is not redirect");
            Require(!IsSwitchHttpsRedirectStatus(304L), "304 is not redirect");
            Require(!IsSwitchHttpsRedirectStatus(404L), "404 is not redirect");

            std::string nextUrl;
            Require(ValidateSwitchRedirectTarget(
                        302L, "https://objects.githubusercontent.com/github-production-release-asset/sm3dl.nro",
                        nextUrl, &err),
                    "accept GitHub CDN redirect: " + err);
            Require(nextUrl == "https://objects.githubusercontent.com/github-production-release-asset/sm3dl.nro",
                    "redirect nextUrl preserved");
            Require(ValidateSwitchRedirectTarget(
                        302L, "https://release-assets.githubusercontent.com/r/sm3dl.nro", nextUrl, &err),
                    "accept release-assets redirect: " + err);
            Require(!ValidateSwitchRedirectTarget(302L, "https://evil.example.com/sm3dl.nro", nextUrl, &err),
                    "reject off-host redirect before connecting");
            Require(nextUrl.empty(), "rejected redirect leaves nextUrl empty");
            Require(!ValidateSwitchRedirectTarget(302L, "http://github.com/a/b/sm3dl.nro", nextUrl, &err),
                    "reject HTTP downgrade redirect");
            Require(!ValidateSwitchRedirectTarget(302L, "", nextUrl, &err),
                    "reject empty Location redirect");
            Require(!ValidateSwitchRedirectTarget(200L, "https://github.com/a/b/sm3dl.nro", nextUrl, &err),
                    "reject non-redirect status");

            Require(FormatSwitchNextLoadArgv("sdmc:/switch/sm3dl/sm3dl.nro") ==
                        "sdmc:/switch/sm3dl/sm3dl.nro",
                    "no spaces left unquoted");
            Require(FormatSwitchNextLoadArgv("sdmc:/switch/Super Mario 3D Land/sm3dl.nro") ==
                        "\"sdmc:/switch/Super Mario 3D Land/sm3dl.nro\"",
                    "spaces wrapped in double quotes for envSetNextLoad");
            Require(ResolveSwitchSelfNroPath("sdmc:/switch/bad\"quote/sm3dl.nro") ==
                        "sdmc:/switch/sm3dl/sm3dl.nro",
                    "reject embedded double quote in argv0");
        }

        // 8. Pre-download SD free-space checks & MiB progress formatting in UI snapshot.
        {
            constexpr uint64_t kMiB = 1024ULL * 1024ULL;
            Require(HasSufficientUpdateSpace(12U * kMiB, 8U * kMiB, &err),
                    "exact 8 MiB + 4 MiB headroom passes: " + err);
            Require(HasSufficientUpdateSpace(64U * kMiB, 8U * kMiB, &err),
                    "ample free space passes: " + err);
            Require(!HasSufficientUpdateSpace(12U * kMiB - 1U, 8U * kMiB, &err),
                    "1 byte short of headroom rejected");
            Require(err.find("free space") != std::string::npos,
                    "free-space error mentions free space");
            Require(HasSufficientUpdateSpace(std::numeric_limits<uint64_t>::max(), 8U * kMiB, &err),
                    "unknown filesystem space (-1) does not spuriously block");
            Require(!HasSufficientUpdateSpace(16U * kMiB, std::numeric_limits<uint64_t>::max() - 1024U, &err),
                    "overflowing required size rejected safely");

            const auto spaceDir = std::filesystem::temp_directory_path() / "sm3dl_updater_space_test";
            std::filesystem::remove_all(spaceDir);
            std::filesystem::create_directories(spaceDir);
            Require(!CheckSwitchUpdateFreeSpace("", 1024U, &err),
                    "empty path rejected by CheckSwitchUpdateFreeSpace");
            Require(CheckSwitchUpdateFreeSpace(spaceDir / "nested" / "sm3dl.nro", 1024U, &err),
                    "CheckSwitchUpdateFreeSpace walks up to existing parent dir: " + err);
            Require(!CheckSwitchUpdateFreeSpace(spaceDir / "sm3dl.nro",
                                                std::numeric_limits<uint64_t>::max() - 1024U, &err),
                    "CheckSwitchUpdateFreeSpace rejects impossible size");
            std::filesystem::remove_all(spaceDir);

            // Verify Downloading snapshot shows both % chip and downloaded/total MiB note.
            SwitchUpdaterUiController ui({ "0.1.0", 2U, 3U },
                                         "https://github.com/starboard-nx/sm3dl-switch/releases/latest/download/sm3dl-switch-release.json");
            Require(ui.Activate() == SwitchUpdaterUiAction::StartCheck, "activate -> check");
            SwitchReleaseManifest m{};
            m.SchemaVersion = 1U;
            m.Version = "0.2.0";
            m.TitlePluginAbi = 2U;
            m.MemoryWriteObsAbi = 3U;
            m.NroUrl = "https://github.com/starboard-nx/sm3dl-switch/releases/download/v0.2.0/sm3dl.nro";
            m.NroSize = 8U * kMiB;
            ui.OnCheckCompleted(true, m);
            Require(ui.Activate() == SwitchUpdaterUiAction::StartDownloadAndInstall, "activate -> download");
            ui.OnDownloadProgress(4U * kMiB, 8U * kMiB);
            const auto dlSnap = ui.Snapshot();
            Require(dlSnap.Phase == SwitchUpdaterUiPhase::Downloading && dlSnap.ChipText == "50%",
                    "downloading chip shows 50%");
            Require(dlSnap.NoteText.find("4.0 MB / 8.0 MB") != std::string::npos,
                    "downloading note shows downloaded/total MB: " + dlSnap.NoteText);
            ui.OnDownloadProgress(8U * kMiB, 8U * kMiB);
            const auto verSnap = ui.Snapshot();
            Require(verSnap.ChipText == "installing", "100% chip shows installing");
        }

        // 9. StarboardCtr::TitleHooks customization (proves generic multi-title reuse).
        {
            const auto saved = StarboardCtr::GetTitleHooks();
            StarboardCtr::TitleHooks custom = saved;
            custom.Identity.Slug = "demo3ds";
            custom.Identity.SwitchRootDir = "sdmc:/switch/demo3ds";
            custom.Identity.NroFilename = "demo3ds.nro";
            custom.Identity.PcSetupToolName = "demo3ds-switch-setup";
            StarboardCtr::SetTitleHooks(custom);
            Require(ResolveSwitchSelfNroPath("") == "sdmc:/switch/demo3ds/demo3ds.nro",
                    "custom TitleHooks overrides default self NRO path");
            SwitchUpdaterUiController customUi(
                {"0.1.0", 2U, 2U},
                "https://github.com/starboard-nx/demo3ds/releases/latest/download/release.json");
            Require(customUi.Activate() == SwitchUpdaterUiAction::StartCheck,
                    "custom title check starts");
            SwitchReleaseManifest demoManifest = manifest;
            demoManifest.NroUrl = "https://github.com/starboard-nx/demo3ds/releases/download/v0.3.0/demo3ds.nro";
            customUi.OnCheckCompleted(true, demoManifest);
            const auto pcSnap = customUi.Snapshot();
            Require(pcSnap.Phase == SwitchUpdaterUiPhase::RequiresPcRebuild &&
                        pcSnap.NoteText.find("demo3ds-switch-setup") != std::string::npos,
                    "custom TitleHooks overrides PC setup tool hint: " + pcSnap.NoteText);
            StarboardCtr::SetTitleHooks(saved);
        }

        // 9b. Game font archives: the configured one first, then the other releases' folders.
        {
            const auto archives = MakeSm3dlTitleHooks().Identity.GameFontArchives();
            Require(archives.size() == 6U && archives[0] == "LocalizedData/EuEnglish/LayoutData/Font.szs" &&
                        archives[1] == "LocalizedData/UsEnglish/LayoutData/Font.szs" &&
                        archives[2] == "LocalizedData/JpJapanese/LayoutData/Font.szs" &&
                        archives[3] == "LocalizedData/KrKorean/LayoutData/Font.szs" &&
                        archives[4] == "LocalizedData/TwTradChinese/LayoutData/Font.szs" &&
                        archives[5] == "LocalizedData/CnSimpChinese/LayoutData/Font.szs",
                    "SM3DL font archives: EU, US, JP, KR, TW, CN");
            Require(StarboardCtr::TitleIdentity{}.GameFontArchives() == archives,
                    "the default identity has the same font archives as the SM3DL hooks");
            StarboardCtr::TitleIdentity single{};
            single.GameFontArchiveFallbacks = {};
            Require(single.GameFontArchives().size() == 1U, "no fallbacks: only the configured archive");
            StarboardCtr::TitleIdentity none{};
            none.GameFontArchive = {};
            none.GameFontArchiveFallbacks = {};
            Require(none.GameFontArchives().empty(), "no archive configured: none");
        }

        // 10. Long signed GitHub redirects, download time limit, failure text.
        {
            // Shape of a release-assets.githubusercontent.com redirect (933
            // characters measured 2026-12-11), padded past the old 1024 cap.
            std::string signedUrl =
                "https://release-assets.githubusercontent.com/github-production-release-asset/"
                "987654321/b21f3efe-3172-47c6-8e84-cda936bf93c3?sp=r&sv=2018-11-09&sr=b&spr=https"
                "&se=2026-12-11T20%3A45%3A48Z&rscd=attachment%3B+filename%3Dsm3dl-switch-release.json"
                "&rsct=application%2Foctet-stream&skoid=96c2d410-5711-43a1-aedd-ab1947aa7ab0"
                "&sktid=398a6654-997b-47e9-b12b-9515b896b4de&skt=2026-12-11T19%3A48%3A11Z"
                "&ske=2026-12-11T20%3A49%3A10Z&sks=b&skv=2018-11-09"
                "&sig=1dVlWyZSGTbO8Bge8kSiy74Ap6ke8rWMRFiaGoQty%2FI%3D&jwt=eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9.";
            signedUrl.append(560U, 'A');
            signedUrl += ".c2lnbmF0dXJl&response-content-disposition=attachment%3B%20filename%3D"
                         "sm3dl-switch-release.json&response-content-type=application%2Foctet-stream";
            Require(signedUrl.size() > 1024U && signedUrl.size() < kSwitchUpdaterMaxUrlChars,
                    "test redirect is longer than the old cap: " + std::to_string(signedUrl.size()));
            Require(ValidateSwitchReleaseUrl(signedUrl), "accept long signed release-assets redirect");
            std::string next;
            std::string redirectErr;
            Require(ValidateSwitchRedirectTarget(302L, signedUrl, next, &redirectErr) && next == signedUrl,
                    "follow long signed release-assets redirect: " + redirectErr);

            std::string atCap = "https://github.com/starboard-nx/sm3dl-switch/releases/download/v1.0.0/";
            atCap.append(kSwitchUpdaterMaxUrlChars - atCap.size(), 'x');
            Require(ValidateSwitchReleaseUrl(atCap), "accept URL at the length cap");
            Require(!ValidateSwitchReleaseUrl(atCap + "x"), "reject URL over the length cap");

            constexpr uint64_t kMiB = 1024ULL * 1024ULL;
            Require(SwitchUpdateDownloadTimeoutSeconds(0U) == 180L, "minimum download time limit");
            Require(SwitchUpdateDownloadTimeoutSeconds(30U * kMiB) == 120L + 960L,
                    "30 MiB allows 32 KiB/s");
            Require(SwitchUpdateDownloadTimeoutSeconds(64U * kMiB) == 120L + 2048L,
                    "64 MiB allows 32 KiB/s");
            Require(SwitchUpdateDownloadTimeoutSeconds(std::numeric_limits<uint64_t>::max()) ==
                        SwitchUpdateDownloadTimeoutSeconds(64U * kMiB),
                    "time limit is bounded by the largest NRO");
            long previous = 0L;
            for (uint64_t size = 0U; size <= 64U * kMiB; size += 3U * kMiB + 12345U) {
                const long seconds = SwitchUpdateDownloadTimeoutSeconds(size);
                Require(seconds >= previous, "time limit grows with size");
                previous = seconds;
            }

            for (long status : {301L, 400L, 401L, 403L, 404L, 410L, 418L, 429L, 500L, 502L, 503L}) {
                const std::string text = DescribeSwitchHttpFailure(status);
                Require(text.size() <= 68U, "HTTP failure text fits the menu: " + text);
                Require(text.find("(HTTP " + std::to_string(status) + ")") != std::string::npos,
                        "HTTP failure text names the status: " + text);
            }
            Require(DescribeSwitchHttpFailure(429L).find("try again later") != std::string::npos,
                    "rate limit text");
            Require(DescribeSwitchHttpFailure(403L).find("limiting") != std::string::npos,
                    "403 is GitHub's rate limit answer");
            Require(DescribeSwitchHttpFailure(404L).find("No release found") != std::string::npos,
                    "404 text");
            Require(DescribeSwitchHttpFailure(503L).find("not responding") != std::string::npos,
                    "server error text");
        }

        // 11. Local 3DS icon re-patching inside FinalizeStagedNroFile (strictly after SHA-256).
        {
            const auto iconDir = std::filesystem::temp_directory_path() / "sm3dl_updater_icon_test";
            std::filesystem::remove_all(iconDir);
            std::filesystem::create_directories(iconDir / "game");

            auto makeJpeg = [](size_t len, uint8_t fill) {
                std::vector<uint8_t> v(len, fill);
                v[0] = 0xFFU;
                v[1] = 0xD8U;
                v[2] = 0xFFU;
                v[3] = 0xE0U;
                v[len - 2U] = 0xFFU;
                v[len - 1U] = 0xD9U;
                return v;
            };
            auto buildAsetNro = [](size_t nroSize, const std::vector<uint8_t>& icon,
                                   const std::vector<uint8_t>& nacp,
                                   const std::vector<uint8_t>& romfs) {
                auto buf = BuildFakeNro(nroSize, 0x42U);
                for (size_t i = 0x20U; i < nroSize; ++i) {
                    buf[i] = static_cast<uint8_t>((i * 73U + 11U) & 0xFFU);
                }
                std::array<uint8_t, 0x38U> hdr{};
                hdr[0] = 'A';
                hdr[1] = 'S';
                hdr[2] = 'E';
                hdr[3] = 'T';
                const uint64_t icoOff = 0x38U;
                const uint64_t icoSz = icon.size();
                uint64_t cur = icoOff + icoSz;
                const uint64_t nacpOff = nacp.empty() ? 0U : cur;
                cur += nacp.size();
                const uint64_t romfsOff = romfs.empty() ? 0U : cur;
                const uint64_t nacpSz = nacp.size();
                const uint64_t romfsSz = romfs.size();
                std::memcpy(hdr.data() + 0x08U, &icoOff, sizeof(icoOff));
                std::memcpy(hdr.data() + 0x10U, &icoSz, sizeof(icoSz));
                std::memcpy(hdr.data() + 0x18U, &nacpOff, sizeof(nacpOff));
                std::memcpy(hdr.data() + 0x20U, &nacpSz, sizeof(nacpSz));
                std::memcpy(hdr.data() + 0x28U, &romfsOff, sizeof(romfsOff));
                std::memcpy(hdr.data() + 0x30U, &romfsSz, sizeof(romfsSz));
                buf.insert(buf.end(), hdr.begin(), hdr.end());
                buf.insert(buf.end(), icon.begin(), icon.end());
                buf.insert(buf.end(), nacp.begin(), nacp.end());
                buf.insert(buf.end(), romfs.begin(), romfs.end());
                return buf;
            };

            const auto defaultIcon = makeJpeg(256U, 0x11U);
            const auto local3dsIcon = makeJpeg(600U, 0x7AU);
            std::vector<uint8_t> nacp(0x4000U, 0U);
            std::memcpy(nacp.data() + 0x3060U, "0.3.0", 5U);
            const std::vector<uint8_t> romfs = {'R', 'O', 'M', 'F', 'S', '1', '2', '3'};
            // Exceed 64 KiB chunk size so streaming copy crosses chunk boundaries.
            const auto releaseNro = buildAsetNro(70000U, defaultIcon, nacp, romfs);

            SwitchReleaseManifest iconManifest = manifest;
            iconManifest.NroSize = releaseNro.size();
            iconManifest.NroSha256 = ComputeSha256Hex(releaseNro);

            {
                std::ofstream f(iconDir / "game" / "icon.jpg", std::ios::binary);
                f.write(reinterpret_cast<const char*>(local3dsIcon.data()),
                        static_cast<std::streamsize>(local3dsIcon.size()));
            }
            const auto targetPath = iconDir / "sm3dl.nro";
            const auto partPath = iconDir / "sm3dl.nro.part";
            {
                std::ofstream f(partPath, std::ios::binary);
                f.write(reinterpret_cast<const char*>(releaseNro.data()),
                        static_cast<std::streamsize>(releaseNro.size()));
            }

            // Valid download passes SHA-256 first, then splices local game/icon.jpg.
            Require(FinalizeStagedNroFile(partPath, targetPath, iconManifest, &err),
                    "FinalizeStagedNroFile with local 3DS icon: " + err);
            std::vector<uint8_t> installed(std::filesystem::file_size(targetPath));
            {
                std::ifstream f(targetPath, std::ios::binary);
                f.read(reinterpret_cast<char*>(installed.data()),
                       static_cast<std::streamsize>(installed.size()));
            }
            const auto expectedPatched = buildAsetNro(70000U, local3dsIcon, nacp, romfs);
            Require(installed == expectedPatched,
                    "OTA finalized NRO matches exact expected ASET with local 3DS icon");
            Require(!std::filesystem::exists(partPath.string() + ".icon.tmp"),
                    "no leftover .icon.tmp after finalize");

            // Tampered download MUST STILL BE REJECTED before icon patching touches anything.
            auto tampered = releaseNro;
            tampered[0x100U] ^= 0xFFU;
            {
                std::ofstream f(partPath, std::ios::binary);
                f.write(reinterpret_cast<const char*>(tampered.data()),
                        static_cast<std::streamsize>(tampered.size()));
            }
            Require(!FinalizeStagedNroFile(partPath, targetPath, iconManifest, &err),
                    "tampered NRO rejected even when game/icon.jpg is present");

            // Bad local icon.jpg degrades gracefully to verified Starboard-icon NRO.
            {
                std::ofstream f(iconDir / "game" / "icon.jpg", std::ios::binary | std::ios::trunc);
                f << "not a jpeg";
            }
            {
                std::ofstream f(partPath, std::ios::binary);
                f.write(reinterpret_cast<const char*>(releaseNro.data()),
                        static_cast<std::streamsize>(releaseNro.size()));
            }
            Require(FinalizeStagedNroFile(partPath, targetPath, iconManifest, &err),
                    "invalid local icon falls back cleanly to verified release NRO: " + err);
            Require(VerifyNroFileOnDisk(targetPath, iconManifest, &err),
                    "fallback NRO retains exact verified release bytes: " + err);

            std::filesystem::remove_all(iconDir);
        }

        // Pre-release OTA manifest derivation, SemVer pre-release upgrade chain,
        // and live SetManifestUrl channel switch state reset.
        {
            const std::string derived = DeriveSwitchPrereleaseManifestUrl(
                "https://github.com/starboard-nx/sm3dl-switch/releases/latest/download/sm3dl-switch-release.json");
            Require(derived ==
                        "https://github.com/starboard-nx/sm3dl-switch/releases/download/prerelease/"
                        "sm3dl-switch-release.json",
                    "DeriveSwitchPrereleaseManifestUrl rewrites /releases/latest/download/");
            Require(ValidateSwitchReleaseUrl(derived),
                    "derived pre-release manifest URL passes ValidateSwitchReleaseUrl");
            Require(DeriveSwitchPrereleaseManifestUrl(
                        "https://github.com/starboard-nx/sm3dl-switch/releases/download/v0.1.3/sm3dl-switch-release.json")
                        .empty(),
                    "DeriveSwitchPrereleaseManifestUrl ignores non-latest tag URLs");

            SwitchSemver v013, v020rc1, v020rc2, v020;
            Require(ParseSwitchSemver("0.1.3", v013) && ParseSwitchSemver("0.2.0-rc.1", v020rc1) &&
                        ParseSwitchSemver("0.2.0-rc.2", v020rc2) && ParseSwitchSemver("0.2.0", v020),
                    "parse pre-release SemVer chain");
            Require(CompareSwitchSemver(v013, v020rc1) < 0 &&
                        CompareSwitchSemver(v020rc1, v020rc2) < 0 &&
                        CompareSwitchSemver(v020rc2, v020) < 0,
                    "SemVer orders 0.1.3 < 0.2.0-rc.1 < 0.2.0-rc.2 < 0.2.0");

            SwitchUpdaterUiController ctrl(
                SwitchInstalledVersion{"0.1.3", 2U, 3U},
                "https://github.com/starboard-nx/sm3dl-switch/releases/latest/download/sm3dl-switch-release.json");
            SwitchReleaseManifest same{};
            same.Version = "0.1.3";
            same.TitlePluginAbi = 2U;
            same.MemoryWriteObsAbi = 3U;
            same.NroUrl = "https://github.com/starboard-nx/sm3dl-switch/releases/download/v0.1.3/sm3dl.nro";
            same.NroSha256 = std::string(64U, 'a');
            same.NroSize = 1024U;
            Require(ctrl.Activate() == SwitchUpdaterUiAction::StartCheck, "initial check starts");
            ctrl.OnCheckCompleted(true, same);
            Require(ctrl.Snapshot().Phase == SwitchUpdaterUiPhase::UpToDate, "stable channel reports UpToDate");

            // Switching to pre-release channel resets UpToDate -> Idle so the user can check immediately.
            ctrl.SetManifestUrl(derived);
            Require(ctrl.ManifestUrl() == derived, "SetManifestUrl updates manifest URL");
            Require(ctrl.Snapshot().Phase == SwitchUpdaterUiPhase::Idle,
                    "SetManifestUrl resets completed check state to Idle");
            Require(ctrl.Activate() == SwitchUpdaterUiAction::StartCheck,
                    "Activate immediately checks new channel");
        }

        // Developer-mode version switcher: GitHub Releases API parsing + rollback/downgrade.
        {
            const std::string apiUrl = DeriveSwitchReleasesApiUrl(
                "https://github.com/starboard-nx/sm3dl-switch/releases/latest/download/sm3dl-switch-release.json");
            Require(apiUrl == "https://api.github.com/repos/starboard-nx/sm3dl-switch/releases?per_page=15",
                    "DeriveSwitchReleasesApiUrl maps GitHub release URL to API endpoint");
            Require(ValidateSwitchReleasesApiUrl(apiUrl), "ValidateSwitchReleasesApiUrl accepts repo releases endpoint");
            Require(!ValidateSwitchReleaseUrl(apiUrl), "ValidateSwitchReleaseUrl keeps API host out of NRO downloads");
            Require(!ValidateSwitchReleasesApiUrl("https://evil.example.com/repos/a/b/releases"),
                    "ValidateSwitchReleasesApiUrl rejects off-host URLs");
            Require(ExtractSwitchManifestAssetName(
                        "https://github.com/starboard-nx/sm3dl-switch/releases/latest/download/sm3dl-switch-release.json") ==
                        "sm3dl-switch-release.json",
                    "ExtractSwitchManifestAssetName extracts manifest asset filename");

            const std::string releasesJson = R"JSON([
                {"tag_name":"draft-tag","name":"Draft","draft":true,"prerelease":false,"assets":[
                    {"name":"sm3dl-switch-release.json","browser_download_url":"https://github.com/starboard-nx/sm3dl-switch/releases/download/draft-tag/sm3dl-switch-release.json"}
                ]},
                {"tag_name":"prerelease","name":"sm3dl-switch Pre-release (0.2.0-rc.2)","draft":false,"prerelease":true,"assets":[
                    {"name":"sm3dl-switch-release.json","browser_download_url":"https://github.com/starboard-nx/sm3dl-switch/releases/download/prerelease/sm3dl-switch-release.json"}
                ]},
                {"tag_name":"v0.1.3","name":"sm3dl-switch v0.1.3","draft":false,"prerelease":false,"assets":[
                    {"name":"sm3dl-switch-release.json","browser_download_url":"https://github.com/starboard-nx/sm3dl-switch/releases/download/v0.1.3/sm3dl-switch-release.json"}
                ]},
                {"tag_name":"v0.1.0-no-manifest","name":"Old","draft":false,"prerelease":false,"assets":[]}
            ])JSON";
            std::vector<SwitchReleaseListEntry> parsedList;
            Require(ParseSwitchReleasesApiJson(releasesJson, "sm3dl-switch-release.json", parsedList, &err),
                    "ParseSwitchReleasesApiJson parses valid GitHub releases array: " + err);
            Require(parsedList.size() == 2U, "skips drafts and releases missing manifest asset");
            Require(parsedList[0].Tag == "prerelease" && parsedList[0].Label == "0.2.0-rc.2" && parsedList[0].PreRelease,
                    "extracts pre-release semver label from release title");
            Require(parsedList[1].Tag == "v0.1.3" && parsedList[1].Label == "v0.1.3" && !parsedList[1].PreRelease,
                    "preserves stable tag label");

            SwitchReleaseManifest oldManifest{};
            oldManifest.Version = "0.1.3";
            oldManifest.TitlePluginAbi = 2U;
            oldManifest.MemoryWriteObsAbi = 3U;
            oldManifest.NroUrl = "https://github.com/starboard-nx/sm3dl-switch/releases/download/v0.1.3/sm3dl.nro";
            oldManifest.NroSha256 = std::string(64U, 'b');
            oldManifest.NroSize = 1024U;

            const SwitchInstalledVersion curRc{"0.2.0-rc.1", 2U, 3U};
            Require(EvaluateSwitchUpdate(curRc, oldManifest, false).Status == SwitchUpdateStatus::UpToDate,
                    "default mode never downgrades 0.2.0-rc.1 -> 0.1.3");
            Require(EvaluateSwitchUpdate(curRc, oldManifest, true).Status == SwitchUpdateStatus::Available,
                    "developer mode allows ABI-compatible downgrade 0.2.0-rc.1 -> 0.1.3");
            SwitchReleaseManifest abiBad = oldManifest;
            abiBad.TitlePluginAbi = 1U;
            Require(EvaluateSwitchUpdate(curRc, abiBad, true).Status == SwitchUpdateStatus::RequiresPcRebuild,
                    "developer mode still blocks ABI-incompatible downgrade");

            SwitchUpdaterUiController devCtrl(
                curRc, "https://github.com/starboard-nx/sm3dl-switch/releases/download/v0.1.3/sm3dl-switch-release.json");
            devCtrl.SetAllowDowngrade(true);
            Require(!devCtrl.OnBackgroundCheckCompleted(true, oldManifest),
                    "background launch check never prompts to downgrade even in dev mode");
            devCtrl.SetManifestUrl(
                "https://github.com/starboard-nx/sm3dl-switch/releases/latest/download/sm3dl-switch-release.json");
            Require(devCtrl.Activate() == SwitchUpdaterUiAction::StartCheck, "manual dev check starts");
            devCtrl.OnCheckCompleted(true, oldManifest);
            Require(devCtrl.Snapshot().Phase == SwitchUpdaterUiPhase::UpdateAvailable,
                    "manual dev check accepts older release for rollback");
        }
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << '\n';
        return 1;
    }
    std::cout << "sm3dl_switch_updater_tests: " << gChecks << " checks ok\n";
    return 0;
}
