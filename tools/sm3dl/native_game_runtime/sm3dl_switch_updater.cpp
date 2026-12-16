#include "sm3dl_switch_updater.h"
#include "starboard_title_hooks.h"

#include "sm3dl/sha256.h"

#include <nlohmann/json.hpp>

#if defined(SM3DL_SWITCH_UPDATER_LOCAL_TEST) && !defined(SM3DL_SWITCH_UPDATER_LOCAL_TEST_PREFIX)
#define SM3DL_SWITCH_UPDATER_LOCAL_TEST_PREFIX "http://127.0.0.1:"
#endif

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER_CURL)
#include <curl/curl.h>
#include <mutex>
#include <switch.h>
#endif

namespace Sm3dlNativeGame {
namespace {

constexpr uint32_t kSupportedSchemaVersion = 1U;
constexpr uint64_t kMinNroSize = 0x80U;
constexpr uint64_t kMaxNroSize = 64ULL * 1024ULL * 1024ULL;
constexpr size_t kNroMagicOffset = 0x10U;
constexpr size_t kNroSizeOffset = 0x18U;

bool SetError(std::string* error, std::string_view message) {
    if (error != nullptr) {
        *error = std::string(message);
    }
    return false;
}

bool ParseUint32Strict(std::string_view text, uint32_t& out) noexcept {
    if (text.empty()) {
        return false;
    }
    uint64_t value = 0U;
    for (char ch : text) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        value = value * 10U + static_cast<uint64_t>(ch - '0');
        if (value > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
    }
    out = static_cast<uint32_t>(value);
    return true;
}

bool IsValidSha256Hex(std::string_view hex, std::string& normalizedLower) {
    if (hex.size() != 64U) {
        return false;
    }
    normalizedLower.resize(64U);
    for (size_t i = 0U; i < 64U; ++i) {
        const unsigned char c = static_cast<unsigned char>(hex[i]);
        if (!std::isxdigit(c)) {
            return false;
        }
        normalizedLower[i] = static_cast<char>(std::tolower(c));
    }
    return true;
}

uint32_t ReadU32Le(std::span<const uint8_t> bytes, size_t offset) noexcept {
    uint32_t value = 0U;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

uint64_t ReadU64Le(std::span<const uint8_t> bytes, size_t offset) noexcept {
    uint64_t value = 0U;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

void WriteU32Le(std::span<uint8_t> bytes, size_t offset, uint32_t value) noexcept {
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
}

void WriteU64Le(std::span<uint8_t> bytes, size_t offset, uint64_t value) noexcept {
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
}

bool CopyStreamRange(std::ifstream& in,
                     uint64_t srcOffset,
                     uint64_t byteCount,
                     std::ofstream& out,
                     std::vector<uint8_t>& chunk) {
    if (byteCount == 0U) {
        return true;
    }
    in.clear();
    in.seekg(static_cast<std::streamoff>(srcOffset), std::ios::beg);
    if (!in) {
        return false;
    }
    uint64_t remaining = byteCount;
    while (remaining > 0U) {
        const size_t toRead = static_cast<size_t>(std::min<uint64_t>(remaining, chunk.size()));
        in.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(toRead));
        if (!in || static_cast<size_t>(in.gcount()) != toRead) {
            return false;
        }
        out.write(reinterpret_cast<const char*>(chunk.data()), static_cast<std::streamsize>(toRead));
        if (!out) {
            return false;
        }
        remaining -= toRead;
    }
    return true;
}

} // namespace

bool ParseSwitchSemver(std::string_view text, SwitchSemver& out) noexcept {
    out = SwitchSemver{};
    if (!text.empty() && (text.front() == 'v' || text.front() == 'V')) {
        text.remove_prefix(1U);
    }
    if (text.empty()) {
        return false;
    }
    const size_t plusPos = text.find('+');
    if (plusPos != std::string_view::npos) {
        text = text.substr(0U, plusPos);
    }
    std::string_view core = text;
    std::string_view pre;
    const size_t dashPos = text.find('-');
    if (dashPos != std::string_view::npos) {
        core = text.substr(0U, dashPos);
        pre = text.substr(dashPos + 1U);
        if (pre.empty()) {
            return false;
        }
    }
    const size_t dot1 = core.find('.');
    if (dot1 == std::string_view::npos) {
        return false;
    }
    const size_t dot2 = core.find('.', dot1 + 1U);
    if (dot2 == std::string_view::npos || core.find('.', dot2 + 1U) != std::string_view::npos) {
        return false;
    }
    if (!ParseUint32Strict(core.substr(0U, dot1), out.Major) ||
        !ParseUint32Strict(core.substr(dot1 + 1U, dot2 - dot1 - 1U), out.Minor) ||
        !ParseUint32Strict(core.substr(dot2 + 1U), out.Patch)) {
        return false;
    }
    out.PreRelease = std::string(pre);
    return true;
}

int ComparePreReleaseStrings(std::string_view a, std::string_view b) noexcept {
    // SemVer 2.0.0 section 11.4: compare dot-separated identifiers left-to-right.
    // Numeric-only identifiers compare numerically and have lower precedence
    // than non-numeric identifiers; fewer fields have lower precedence when
    // all preceding fields are equal.
    size_t posA = 0U;
    size_t posB = 0U;
    while (posA < a.size() && posB < b.size()) {
        const size_t dotA = a.find('.', posA);
        const size_t dotB = b.find('.', posB);
        const std::string_view idA =
            dotA == std::string_view::npos ? a.substr(posA) : a.substr(posA, dotA - posA);
        const std::string_view idB =
            dotB == std::string_view::npos ? b.substr(posB) : b.substr(posB, dotB - posB);
        if (idA != idB) {
            uint32_t numA = 0U;
            uint32_t numB = 0U;
            const bool isNumA = ParseUint32Strict(idA, numA);
            const bool isNumB = ParseUint32Strict(idB, numB);
            if (isNumA && isNumB) {
                return numA < numB ? -1 : 1;
            }
            if (isNumA != isNumB) {
                return isNumA ? -1 : 1;
            }
            return idA < idB ? -1 : 1;
        }
        posA = dotA == std::string_view::npos ? a.size() : dotA + 1U;
        posB = dotB == std::string_view::npos ? b.size() : dotB + 1U;
    }
    if (posA < a.size()) {
        return 1;
    }
    if (posB < b.size()) {
        return -1;
    }
    return 0;
}

int CompareSwitchSemver(const SwitchSemver& a, const SwitchSemver& b) noexcept {
    if (a.Major != b.Major) {
        return a.Major < b.Major ? -1 : 1;
    }
    if (a.Minor != b.Minor) {
        return a.Minor < b.Minor ? -1 : 1;
    }
    if (a.Patch != b.Patch) {
        return a.Patch < b.Patch ? -1 : 1;
    }
    const bool aPre = !a.PreRelease.empty();
    const bool bPre = !b.PreRelease.empty();
    if (aPre != bPre) {
        return aPre ? -1 : 1;
    }
    if (a.PreRelease == b.PreRelease) {
        return 0;
    }
    return ComparePreReleaseStrings(a.PreRelease, b.PreRelease);
}

bool ValidateSwitchReleaseUrl(std::string_view url) noexcept {
    if (url.size() < 24U || url.size() > kSwitchUpdaterMaxUrlChars) {
        return false;
    }
    constexpr std::string_view kAllowedPrefixes[] = {
        "https://github.com/",
        "https://objects.githubusercontent.com/",
        "https://release-assets.githubusercontent.com/",
#if defined(SM3DL_SWITCH_UPDATER_LOCAL_TEST)
        // Test builds only (CMake SM3DL_SWITCH_UPDATER_LOCAL_TEST, never a release): a test server, so the
        // whole update path can run before a public release exists: 127.0.0.1 in the emulator, the test PC's
        // LAN address for a console (CMake SM3DL_SWITCH_UPDATER_LOCAL_TEST_PREFIX, http://<IPv4>: only).
        // Plain HTTP; everything but TLS is exercised.
        SM3DL_SWITCH_UPDATER_LOCAL_TEST_PREFIX,
#endif
    };
    bool prefixOk = false;
    for (std::string_view prefix : kAllowedPrefixes) {
        if (url.starts_with(prefix) && url.size() > prefix.size()) {
            prefixOk = true;
            break;
        }
    }
    if (!prefixOk) {
        return false;
    }
    for (unsigned char c : url) {
        if (c <= 0x20U || c >= 0x7FU || c == '\\') {
            return false;
        }
    }
    // Reject path traversal in the URL path while permitting dots inside
    // signed redirect query strings (e.g. JWT / SAS tokens).
    const size_t queryOrFrag = url.find_first_of("?#");
    const std::string_view pathPart =
        queryOrFrag == std::string_view::npos ? url : url.substr(0U, queryOrFrag);
    if (pathPart.find("..") != std::string_view::npos) {
        return false;
    }
    return true;
}

bool ValidateSwitchReleasesApiUrl(std::string_view url) noexcept {
    if (url.size() < 28U || url.size() > kSwitchUpdaterMaxUrlChars) {
        return false;
    }
    constexpr std::string_view kAllowedPrefixes[] = {
        "https://api.github.com/repos/",
#if defined(SM3DL_SWITCH_UPDATER_LOCAL_TEST)
        SM3DL_SWITCH_UPDATER_LOCAL_TEST_PREFIX,
#endif
    };
    bool prefixOk = false;
    for (std::string_view prefix : kAllowedPrefixes) {
        if (url.starts_with(prefix) && url.size() > prefix.size()) {
            prefixOk = true;
            break;
        }
    }
    if (!prefixOk) {
        return false;
    }
    for (unsigned char c : url) {
        if (c <= 0x20U || c >= 0x7FU || c == '\\') {
            return false;
        }
    }
    const size_t queryOrFrag = url.find_first_of("?#");
    const std::string_view pathPart =
        queryOrFrag == std::string_view::npos ? url : url.substr(0U, queryOrFrag);
    if (pathPart.find("..") != std::string_view::npos) {
        return false;
    }
    return true;
}

std::string DeriveSwitchPrereleaseManifestUrl(std::string_view stableUrl) {
    constexpr std::string_view kLatestSegment = "/releases/latest/download/";
    constexpr std::string_view kPrereleaseSegment = "/releases/download/prerelease/";
    const size_t pos = stableUrl.find(kLatestSegment);
    if (pos == std::string_view::npos) {
        return {};
    }
    std::string out;
    out.reserve(stableUrl.size() - kLatestSegment.size() + kPrereleaseSegment.size());
    out.append(stableUrl.substr(0U, pos));
    out.append(kPrereleaseSegment);
    out.append(stableUrl.substr(pos + kLatestSegment.size()));
    return out;
}

std::string DeriveSwitchReleasesApiUrl(std::string_view releaseUrl) {
    constexpr std::string_view kGithubPrefix = "https://github.com/";
    if (!releaseUrl.starts_with(kGithubPrefix)) {
        return {};
    }
    const std::string_view rest = releaseUrl.substr(kGithubPrefix.size());
    const size_t relPos = rest.find("/releases/");
    if (relPos == std::string_view::npos || relPos == 0U) {
        return {};
    }
    const std::string_view ownerRepo = rest.substr(0U, relPos);
    const size_t slash = ownerRepo.find('/');
    if (slash == std::string_view::npos || slash == 0U || slash + 1U >= ownerRepo.size() ||
        ownerRepo.find('/', slash + 1U) != std::string_view::npos) {
        return {};
    }
    return "https://api.github.com/repos/" + std::string(ownerRepo) + "/releases?per_page=15";
}

std::string ExtractSwitchManifestAssetName(std::string_view releaseUrl) {
    const size_t queryOrFrag = releaseUrl.find_first_of("?#");
    if (queryOrFrag != std::string_view::npos) {
        releaseUrl = releaseUrl.substr(0U, queryOrFrag);
    }
    const size_t slash = releaseUrl.rfind('/');
    if (slash == std::string_view::npos || slash + 1U >= releaseUrl.size()) {
        return {};
    }
    return std::string(releaseUrl.substr(slash + 1U));
}

bool ParseSwitchReleasesApiJson(std::string_view jsonText,
                                std::string_view expectedManifestAsset,
                                std::vector<SwitchReleaseListEntry>& out,
                                std::string* error) {
    out.clear();
    if (expectedManifestAsset.empty()) {
        return SetError(error, "expected manifest asset name is empty");
    }
    nlohmann::json root;
    try {
        root = nlohmann::json::parse(jsonText.begin(), jsonText.end());
    } catch (const std::exception& ex) {
        return SetError(error, std::string("invalid releases JSON: ") + ex.what());
    }
    if (!root.is_array()) {
        return SetError(error, "releases JSON root must be an array");
    }
    auto equalsAsciiIgnoreCase = [](std::string_view a, std::string_view b) noexcept {
        if (a.size() != b.size()) return false;
        for (size_t i = 0U; i < a.size(); ++i) {
            if (std::tolower(static_cast<unsigned char>(a[i])) !=
                std::tolower(static_cast<unsigned char>(b[i]))) {
                return false;
            }
        }
        return true;
    };
    auto deriveLabel = [](std::string_view tag, std::string_view name, bool pre) -> std::string {
        if (pre) {
            const size_t open = name.rfind('(');
            const size_t close = open != std::string_view::npos ? name.find(')', open + 1U) : std::string_view::npos;
            if (open != std::string_view::npos && close != std::string_view::npos && close > open + 1U) {
                const std::string_view inside = name.substr(open + 1U, close - open - 1U);
                SwitchSemver parsed{};
                if (ParseSwitchSemver(inside, parsed)) {
                    return std::string(inside);
                }
            }
        }
        return std::string(tag);
    };
    constexpr size_t kMaxEntries = 15U;
    for (const auto& item : root) {
        if (out.size() >= kMaxEntries) break;
        if (!item.is_object()) continue;
        if (item.contains("draft") && item["draft"].is_boolean() && item["draft"].get<bool>()) {
            continue;
        }
        if (!item.contains("tag_name") || !item["tag_name"].is_string()) continue;
        const std::string tag = item["tag_name"].get<std::string>();
        if (tag.empty()) continue;
        const std::string name =
            (item.contains("name") && item["name"].is_string()) ? item["name"].get<std::string>() : std::string{};
        const bool pre = item.contains("prerelease") && item["prerelease"].is_boolean() &&
                         item["prerelease"].get<bool>();
        if (!item.contains("assets") || !item["assets"].is_array()) continue;
        std::string manifestUrl;
        for (const auto& asset : item["assets"]) {
            if (!asset.is_object()) continue;
            if (!asset.contains("name") || !asset["name"].is_string() ||
                !asset.contains("browser_download_url") || !asset["browser_download_url"].is_string()) {
                continue;
            }
            const std::string assetName = asset["name"].get<std::string>();
            if (!equalsAsciiIgnoreCase(assetName, expectedManifestAsset)) continue;
            const std::string dlUrl = asset["browser_download_url"].get<std::string>();
            if (!ValidateSwitchReleaseUrl(dlUrl)) continue;
            manifestUrl = dlUrl;
            break;
        }
        if (manifestUrl.empty()) continue;
        bool dup = false;
        for (const auto& existing : out) {
            if (existing.ManifestUrl == manifestUrl) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        SwitchReleaseListEntry entry;
        entry.Tag = tag;
        entry.Label = deriveLabel(tag, name, pre);
        entry.ManifestUrl = std::move(manifestUrl);
        entry.PreRelease = pre;
        out.push_back(std::move(entry));
    }
    if (out.empty()) {
        return SetError(error, "no compatible releases found on GitHub");
    }
    return true;
}

namespace {

std::string FormatSha256Hex(const std::array<uint8_t, 32>& digest) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64U, '0');
    for (size_t i = 0U; i < digest.size(); ++i) {
        out[i * 2U] = kHex[(digest[i] >> 4U) & 0x0FU];
        out[i * 2U + 1U] = kHex[digest[i] & 0x0FU];
    }
    return out;
}

} // namespace

std::string ComputeSha256Hex(std::span<const uint8_t> bytes) {
    return FormatSha256Hex(sm3dl::module::detail::Sha256(bytes));
}

bool ParseSwitchReleaseManifestJson(std::string_view jsonText,
                                    SwitchReleaseManifest& out,
                                    std::string* error) {
    out = SwitchReleaseManifest{};
    nlohmann::json root;
    try {
        root = nlohmann::json::parse(jsonText.begin(), jsonText.end());
    } catch (const std::exception& ex) {
        return SetError(error, std::string("invalid release manifest JSON: ") + ex.what());
    }
    if (!root.is_object()) {
        return SetError(error, "release manifest root must be a JSON object");
    }

    auto readUint = [&](const char* key, uint64_t& dst) -> bool {
        if (!root.contains(key) || !root[key].is_number_unsigned()) {
            return SetError(error, std::string("missing or invalid unsigned field: ") + key);
        }
        dst = root[key].get<uint64_t>();
        return true;
    };
    auto readString = [&](const char* key, std::string& dst, bool required) -> bool {
        if (!root.contains(key)) {
            if (required) {
                return SetError(error, std::string("missing required string field: ") + key);
            }
            dst.clear();
            return true;
        }
        if (!root[key].is_string()) {
            return SetError(error, std::string("invalid string field: ") + key);
        }
        dst = root[key].get<std::string>();
        if (required && dst.empty()) {
            return SetError(error, std::string("empty required string field: ") + key);
        }
        return true;
    };

    uint64_t schema = 0U;
    uint64_t pluginAbi = 0U;
    uint64_t writeObsAbi = 0U;
    if (!readUint("schema_version", schema) ||
        !readString("version", out.Version, true) ||
        !readString("tag", out.Tag, false) ||
        !readString("commit", out.Commit, false) ||
        !readString("published_at", out.PublishedAt, false) ||
        !readUint("title_plugin_abi", pluginAbi) ||
        !readUint("memory_write_obs_abi", writeObsAbi) ||
        !readString("nro_url", out.NroUrl, true) ||
        !readString("nro_sha256", out.NroSha256, true) ||
        !readUint("nro_size", out.NroSize) ||
        !readString("notes", out.Notes, false)) {
        return false;
    }

    if (schema != kSupportedSchemaVersion) {
        return SetError(error, "unsupported release manifest schema_version");
    }
    SwitchSemver parsed{};
    if (!ParseSwitchSemver(out.Version, parsed)) {
        return SetError(error, "invalid semantic version in release manifest");
    }
    if (pluginAbi == 0U || pluginAbi > std::numeric_limits<uint32_t>::max() ||
        writeObsAbi == 0U || writeObsAbi > std::numeric_limits<uint32_t>::max()) {
        return SetError(error, "invalid ABI version in release manifest");
    }
    if (!ValidateSwitchReleaseUrl(out.NroUrl)) {
        return SetError(error, "release manifest nro_url is not an allowed GitHub HTTPS URL");
    }
    std::string lowerSha;
    if (!IsValidSha256Hex(out.NroSha256, lowerSha)) {
        return SetError(error, "release manifest nro_sha256 must be 64 hex characters");
    }
    if (out.NroSize < kMinNroSize || out.NroSize > kMaxNroSize) {
        return SetError(error, "release manifest nro_size is out of valid bounds");
    }

    out.SchemaVersion = static_cast<uint32_t>(schema);
    out.TitlePluginAbi = static_cast<uint32_t>(pluginAbi);
    out.MemoryWriteObsAbi = static_cast<uint32_t>(writeObsAbi);
    out.NroSha256 = std::move(lowerSha);
    return true;
}

bool SwitchReleaseNroMatchesTitle(std::string_view nroUrl, std::string_view nroFilename) noexcept {
    if (nroFilename.empty()) {
        return false;
    }
    const size_t queryPos = nroUrl.find_first_of("?#");
    if (queryPos != std::string_view::npos) {
        nroUrl = nroUrl.substr(0U, queryPos);
    }
    const size_t slashPos = nroUrl.rfind('/');
    const std::string_view name = slashPos == std::string_view::npos ? nroUrl : nroUrl.substr(slashPos + 1U);
    if (name.size() != nroFilename.size()) {
        return false;
    }
    for (size_t i = 0U; i < name.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(name[i])) !=
            std::tolower(static_cast<unsigned char>(nroFilename[i]))) {
            return false;
        }
    }
    return true;
}

SwitchUpdateEvaluation EvaluateSwitchUpdate(const SwitchInstalledVersion& installed,
                                            const SwitchReleaseManifest& manifest,
                                            bool allowDowngrade) {
    const std::string_view nroFilename = StarboardCtr::GetTitleHooks().Identity.NroFilename;
    if (!SwitchReleaseNroMatchesTitle(manifest.NroUrl, nroFilename)) {
        return {SwitchUpdateStatus::Invalid,
                "This release is not for this game (expected " + std::string(nroFilename) + ")"};
    }
    SwitchSemver cur{};
    SwitchSemver remote{};
    if (!ParseSwitchSemver(installed.Version, cur) ||
        !ParseSwitchSemver(manifest.Version, remote)) {
        return {SwitchUpdateStatus::Invalid, "Invalid version format."};
    }
    const int cmp = CompareSwitchSemver(remote, cur);
    if (cmp == 0 || (!allowDowngrade && cmp < 0)) {
        return {SwitchUpdateStatus::UpToDate, "Already up to date (" + installed.Version + ")."};
    }
    if (manifest.TitlePluginAbi != installed.TitlePluginAbi ||
        manifest.MemoryWriteObsAbi != installed.MemoryWriteObsAbi) {
        return {
            SwitchUpdateStatus::RequiresPcRebuild,
            "Release " + manifest.Version + " changes the title plugin ABI and requires rebuilding " +
                std::string(StarboardCtr::GetTitleHooks().Identity.PluginFilename) + " on PC."};
    }
    if (cmp < 0) {
        return {
            SwitchUpdateStatus::Available,
            "Version " + manifest.Version + " (older release) is compatible with your installed title plugin."};
    }
    return {
        SwitchUpdateStatus::Available,
        "Update " + manifest.Version + " is available and compatible with your installed title plugin."};
}

bool VerifyNroImageBytes(std::span<const uint8_t> bytes,
                         const SwitchReleaseManifest& manifest,
                         std::string* error) {
    if (bytes.size() < kMinNroSize || bytes.size() != manifest.NroSize) {
        return SetError(error, "downloaded NRO size does not match release manifest");
    }
    if (bytes[kNroMagicOffset + 0U] != 'N' || bytes[kNroMagicOffset + 1U] != 'R' ||
        bytes[kNroMagicOffset + 2U] != 'O' || bytes[kNroMagicOffset + 3U] != '0') {
        return SetError(error, "downloaded file does not contain a valid Switch NRO0 header");
    }
    const uint32_t headerSize = ReadU32Le(bytes, kNroSizeOffset);
    if (headerSize < kMinNroSize || headerSize > bytes.size()) {
        return SetError(error, "NRO0 header reports invalid image size");
    }
    if (headerSize < bytes.size()) {
        if (bytes.size() - headerSize < 4U ||
            bytes[headerSize + 0U] != 'A' || bytes[headerSize + 1U] != 'S' ||
            bytes[headerSize + 2U] != 'E' || bytes[headerSize + 3U] != 'T') {
            return SetError(error, "NRO trailing asset section is missing ASET magic");
        }
    }
    const std::string actualSha = ComputeSha256Hex(bytes);
    if (actualSha != manifest.NroSha256) {
        return SetError(error, "downloaded NRO SHA-256 mismatch (expected " +
                                   manifest.NroSha256 + ", got " + actualSha + ")");
    }
    return true;
}

bool VerifyNroFileOnDisk(const std::filesystem::path& filePath,
                         const SwitchReleaseManifest& manifest,
                         std::string* error) {
    if (manifest.NroSize < kMinNroSize || manifest.NroSize > kMaxNroSize) {
        return SetError(error, "manifest NRO size is out of bounds");
    }
    std::ifstream in(filePath, std::ios::binary);
    if (!in) {
        return SetError(error, "could not open staged NRO for verification");
    }

    constexpr size_t kChunkBytes = 64U * 1024U;
    std::vector<uint8_t> chunk(kChunkBytes);
    std::array<uint8_t, 0x20U> headerBytes{};
    size_t headerCaptured = 0U;
    bool headerChecked = false;
    uint32_t headerSize = 0U;
    std::array<uint8_t, 4U> asetMagic{};
    size_t asetCaptured = 0U;
    uint64_t totalBytes = 0U;
    sm3dl::module::detail::Sha256Hasher hasher;

    while (in) {
        in.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
        const std::streamsize gotSigned = in.gcount();
        if (gotSigned <= 0) {
            break;
        }
        const size_t got = static_cast<size_t>(gotSigned);
        if (got > manifest.NroSize || totalBytes > manifest.NroSize - got) {
            return SetError(error, "staged NRO size mismatch on storage");
        }
        const uint64_t chunkStart = totalBytes;
        const uint64_t chunkEnd = totalBytes + static_cast<uint64_t>(got);
        hasher.Update(std::span<const uint8_t>(chunk.data(), got));

        if (headerCaptured < headerBytes.size() && chunkStart < headerBytes.size()) {
            const size_t copyCount = std::min<size_t>(
                got, headerBytes.size() - static_cast<size_t>(chunkStart));
            std::memcpy(headerBytes.data() + static_cast<size_t>(chunkStart),
                        chunk.data(), copyCount);
            headerCaptured = std::max(headerCaptured,
                                      static_cast<size_t>(chunkStart) + copyCount);
        }
        if (!headerChecked && headerCaptured == headerBytes.size()) {
            if (headerBytes[kNroMagicOffset + 0U] != 'N' ||
                headerBytes[kNroMagicOffset + 1U] != 'R' ||
                headerBytes[kNroMagicOffset + 2U] != 'O' ||
                headerBytes[kNroMagicOffset + 3U] != '0') {
                return SetError(error,
                                "downloaded file does not contain a valid Switch NRO0 header");
            }
            headerSize = ReadU32Le(headerBytes, kNroSizeOffset);
            if (headerSize < kMinNroSize || headerSize > manifest.NroSize) {
                return SetError(error, "NRO0 header reports invalid image size");
            }
            headerChecked = true;
        }
        if (headerChecked && headerSize < manifest.NroSize) {
            const uint64_t asetStart = headerSize;
            const uint64_t asetEnd = asetStart + 4ULL;
            if (chunkEnd > asetStart && chunkStart < asetEnd) {
                const uint64_t overlapStart = std::max(chunkStart, asetStart);
                const uint64_t overlapEnd = std::min(chunkEnd, asetEnd);
                for (uint64_t off = overlapStart; off < overlapEnd; ++off) {
                    asetMagic[static_cast<size_t>(off - asetStart)] =
                        chunk[static_cast<size_t>(off - chunkStart)];
                    ++asetCaptured;
                }
            }
        }
        totalBytes = chunkEnd;
    }

    if (in.bad()) {
        return SetError(error, "failed re-reading staged NRO from storage");
    }
    if (totalBytes < kMinNroSize || totalBytes != manifest.NroSize || !headerChecked) {
        return SetError(error, "staged NRO size mismatch on storage");
    }
    if (headerSize < totalBytes) {
        if (asetCaptured != 4U || asetMagic[0] != 'A' || asetMagic[1] != 'S' ||
            asetMagic[2] != 'E' || asetMagic[3] != 'T') {
            return SetError(error, "NRO trailing asset section is missing ASET magic");
        }
    }
    const std::string actualSha = FormatSha256Hex(hasher.Finalize());
    if (actualSha != manifest.NroSha256) {
        return SetError(error, "downloaded NRO SHA-256 mismatch (expected " +
                                   manifest.NroSha256 + ", got " + actualSha + ")");
    }
    return true;
}

bool PatchNroAsetIconFile(const std::filesystem::path& nroPath,
                          const std::filesystem::path& iconPath,
                          std::string* error) {
    constexpr size_t kAsetHeaderSize = 0x38U;
    constexpr uint64_t kMinIconJpegBytes = 128U;
    constexpr uint64_t kMaxIconJpegBytes = 128ULL * 1024ULL;

    if (nroPath.empty() || iconPath.empty()) {
        return SetError(error, "empty NRO or icon path");
    }

    std::error_code ec;
    if (!std::filesystem::is_regular_file(iconPath, ec) || ec) {
        return SetError(error, "local 3DS icon file not found");
    }
    const uint64_t iconSize = std::filesystem::file_size(iconPath, ec);
    if (ec || iconSize < kMinIconJpegBytes || iconSize > kMaxIconJpegBytes) {
        return SetError(error, "local 3DS icon size is outside valid JPEG bounds");
    }

    std::vector<uint8_t> iconBytes(static_cast<size_t>(iconSize));
    {
        std::ifstream iconIn(iconPath, std::ios::binary);
        if (!iconIn) {
            return SetError(error, "could not open local 3DS icon");
        }
        iconIn.read(reinterpret_cast<char*>(iconBytes.data()),
                    static_cast<std::streamsize>(iconBytes.size()));
        if (!iconIn || static_cast<size_t>(iconIn.gcount()) != iconBytes.size()) {
            return SetError(error, "could not read local 3DS icon");
        }
    }
    if (iconBytes[0] != 0xFFU || iconBytes[1] != 0xD8U ||
        iconBytes[iconBytes.size() - 2U] != 0xFFU ||
        iconBytes[iconBytes.size() - 1U] != 0xD9U) {
        return SetError(error, "local 3DS icon is not a valid JPEG");
    }

    const uint64_t nroFileSize = std::filesystem::file_size(nroPath, ec);
    if (ec || nroFileSize < kMinNroSize || nroFileSize > kMaxNroSize) {
        return SetError(error, "target NRO size is out of valid bounds");
    }

    std::ifstream in(nroPath, std::ios::binary);
    if (!in) {
        return SetError(error, "could not open NRO for icon patching");
    }

    std::array<uint8_t, 0x20U> nroHeader{};
    in.read(reinterpret_cast<char*>(nroHeader.data()),
            static_cast<std::streamsize>(nroHeader.size()));
    if (!in || static_cast<size_t>(in.gcount()) != nroHeader.size()) {
        return SetError(error, "could not read NRO0 header");
    }
    if (nroHeader[kNroMagicOffset + 0U] != 'N' || nroHeader[kNroMagicOffset + 1U] != 'R' ||
        nroHeader[kNroMagicOffset + 2U] != 'O' || nroHeader[kNroMagicOffset + 3U] != '0') {
        return SetError(error, "file does not contain a valid Switch NRO0 header");
    }
    const uint64_t nroSize = ReadU32Le(nroHeader, kNroSizeOffset);
    if (nroSize < kMinNroSize || nroSize > nroFileSize ||
        nroFileSize - nroSize < kAsetHeaderSize) {
        return SetError(error, "NRO does not contain a trailing ASET header");
    }

    std::array<uint8_t, kAsetHeaderSize> asetHeader{};
    in.seekg(static_cast<std::streamoff>(nroSize), std::ios::beg);
    in.read(reinterpret_cast<char*>(asetHeader.data()),
            static_cast<std::streamsize>(asetHeader.size()));
    if (!in || static_cast<size_t>(in.gcount()) != asetHeader.size()) {
        return SetError(error, "could not read NRO ASET header");
    }
    if (asetHeader[0] != 'A' || asetHeader[1] != 'S' ||
        asetHeader[2] != 'E' || asetHeader[3] != 'T') {
        return SetError(error, "NRO trailing asset section is missing ASET magic");
    }

    const uint64_t asetLen = nroFileSize - nroSize;
    const uint32_t asetVersion = ReadU32Le(asetHeader, 0x04U);
    const uint64_t nacpOff = ReadU64Le(asetHeader, 0x18U);
    const uint64_t nacpSz = ReadU64Le(asetHeader, 0x20U);
    const uint64_t romfsOff = ReadU64Le(asetHeader, 0x28U);
    const uint64_t romfsSz = ReadU64Le(asetHeader, 0x30U);

    auto validSection = [asetLen](uint64_t off, uint64_t sz) noexcept -> bool {
        if (sz == 0U) {
            return true;
        }
        return off >= kAsetHeaderSize && sz <= asetLen && off <= asetLen - sz;
    };
    if (!validSection(nacpOff, nacpSz) || !validSection(romfsOff, romfsSz)) {
        return SetError(error, "NRO ASET section bounds are invalid");
    }

    const uint64_t newIconOff = kAsetHeaderSize;
    const uint64_t newIconSz = iconBytes.size();
    uint64_t cursor = newIconOff + newIconSz;
    const uint64_t newNacpOff = (nacpSz > 0U) ? cursor : 0U;
    cursor += nacpSz;
    const uint64_t newRomfsOff = (romfsSz > 0U) ? cursor : 0U;
    cursor += romfsSz;
    if (nroSize > kMaxNroSize || cursor > kMaxNroSize - nroSize) {
        return SetError(error, "patched NRO would exceed maximum size");
    }

    std::array<uint8_t, kAsetHeaderSize> newAset{};
    newAset[0] = 'A';
    newAset[1] = 'S';
    newAset[2] = 'E';
    newAset[3] = 'T';
    WriteU32Le(newAset, 0x04U, asetVersion);
    WriteU64Le(newAset, 0x08U, newIconOff);
    WriteU64Le(newAset, 0x10U, newIconSz);
    WriteU64Le(newAset, 0x18U, newNacpOff);
    WriteU64Le(newAset, 0x20U, nacpSz);
    WriteU64Le(newAset, 0x28U, newRomfsOff);
    WriteU64Le(newAset, 0x30U, romfsSz);

    const std::filesystem::path tmpPath = nroPath.string() + ".icon.tmp";
    std::filesystem::remove(tmpPath, ec);
    {
        std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
        if (!out) {
            return SetError(error, "could not create temporary patched NRO");
        }
        constexpr size_t kChunkBytes = 64U * 1024U;
        std::vector<uint8_t> chunk(kChunkBytes);
        bool ok = CopyStreamRange(in, 0U, nroSize, out, chunk);
        if (ok) {
            out.write(reinterpret_cast<const char*>(newAset.data()),
                      static_cast<std::streamsize>(newAset.size()));
            out.write(reinterpret_cast<const char*>(iconBytes.data()),
                      static_cast<std::streamsize>(iconBytes.size()));
            ok = static_cast<bool>(out);
        }
        if (ok && nacpSz > 0U) {
            ok = CopyStreamRange(in, nroSize + nacpOff, nacpSz, out, chunk);
        }
        if (ok && romfsSz > 0U) {
            ok = CopyStreamRange(in, nroSize + romfsOff, romfsSz, out, chunk);
        }
        out.flush();
        if (!ok || !out) {
            out.close();
            std::filesystem::remove(tmpPath, ec);
            return SetError(error, "failed writing icon-patched NRO");
        }
    }
    in.close();

    const std::filesystem::path bakPath = nroPath.string() + ".icon.bak";
    std::filesystem::remove(bakPath, ec);
    ec.clear();
    std::filesystem::rename(nroPath, bakPath, ec);
    if (ec) {
        std::filesystem::remove(tmpPath, ec);
        return SetError(error, "could not back up staged NRO before icon swap");
    }
    std::filesystem::rename(tmpPath, nroPath, ec);
    if (ec) {
        std::error_code rollbackEc;
        std::filesystem::rename(bakPath, nroPath, rollbackEc);
        std::filesystem::remove(tmpPath, rollbackEc);
        return SetError(error, "could not move icon-patched NRO into place");
    }
    std::filesystem::remove(bakPath, ec);
    return true;
}

namespace {

std::string FormatManifestVersionText(const SwitchReleaseManifest& manifest) {
    std::string_view ver = manifest.Version;
    if (!ver.empty() && (ver.front() == 'v' || ver.front() == 'V')) {
        ver.remove_prefix(1U);
    }
    std::string out(ver);
    if (!manifest.Commit.empty() && out.find('-') == std::string::npos) {
        std::string shortCommit;
        shortCommit.reserve(7U);
        for (char ch : manifest.Commit) {
            if (std::isxdigit(static_cast<unsigned char>(ch))) {
                shortCommit.push_back(
                    static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
                if (shortCommit.size() == 7U) {
                    break;
                }
            }
        }
        if (!shortCommit.empty()) {
            out.push_back('-');
            out.append(shortCommit);
        }
    }
    return out;
}

} // namespace

bool FinalizeStagedNroFile(const std::filesystem::path& stagedPartPath,
                           const std::filesystem::path& targetNroPath,
                           const SwitchReleaseManifest& manifest,
                           std::string* error) {
    if (targetNroPath.empty() || stagedPartPath.empty()) {
        return SetError(error, "empty target or staged NRO path");
    }
    std::error_code ec;
    if (!VerifyNroFileOnDisk(stagedPartPath, manifest, error)) {
        std::filesystem::remove(stagedPartPath, ec);
        return false;
    }

    // Strictly after cryptographic SHA-256 verification succeeds, re-apply the
    // player's locally extracted 3DS game icon (game/icon.jpg) if present so
    // Homebrew Menu keeps the title icon across OTA updates. Best-effort: any
    // failure leaves the verified default-icon NRO untouched.
    if (const auto parent = targetNroPath.parent_path(); !parent.empty()) {
        const auto localIconPath = parent / "game" / "icon.jpg";
        std::error_code iconEc;
        if (std::filesystem::is_regular_file(localIconPath, iconEc) && !iconEc) {
            std::string ignoredErr;
            (void)PatchNroAsetIconFile(stagedPartPath, localIconPath, &ignoredErr);
        }
    }

    const std::filesystem::path bakPath = targetNroPath.string() + ".bak";
    ec.clear();
    const bool hadExisting = std::filesystem::exists(targetNroPath, ec);
    if (hadExisting) {
        std::filesystem::remove(bakPath, ec);
        ec.clear();
        std::filesystem::rename(targetNroPath, bakPath, ec);
        if (ec) {
            std::filesystem::remove(stagedPartPath, ec);
            return SetError(error, "could not back up existing NRO before swap");
        }
    }

    std::filesystem::rename(stagedPartPath, targetNroPath, ec);
    if (ec) {
        const std::string swapErr = ec.message();
        std::error_code rollbackEc;
        if (hadExisting) {
            std::filesystem::rename(bakPath, targetNroPath, rollbackEc);
        }
        std::filesystem::remove(stagedPartPath, rollbackEc);
        return SetError(error, "failed moving staged NRO into place (rolled back): " + swapErr);
    }

    // Remove backup only after the verified replacement is safely in place.
    std::filesystem::remove(bakPath, ec);
    if (const auto parent = targetNroPath.parent_path(); !parent.empty()) {
        const std::string versionText = FormatManifestVersionText(manifest);
        if (!versionText.empty()) {
            try {
                std::ofstream versionFile(parent / "version.txt", std::ios::binary | std::ios::trunc);
                if (versionFile) {
                    versionFile << versionText << '\n';
                }
            } catch (...) {
                // Best-effort metadata update; the NRO swap has already succeeded.
            }
        }
    }
    return true;
}

bool StageAndSwapNroFile(const std::filesystem::path& targetNroPath,
                         std::span<const uint8_t> nroBytes,
                         const SwitchReleaseManifest& manifest,
                         std::string* error) {
    if (targetNroPath.empty()) {
        return SetError(error, "empty target NRO path");
    }
    if (!VerifyNroImageBytes(nroBytes, manifest, error)) {
        return false;
    }

    const std::filesystem::path partPath = targetNroPath.string() + ".part";
    std::error_code ec;
    if (const auto parent = targetNroPath.parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            return SetError(error, "could not create target directory: " + ec.message());
        }
    }

    {
        std::ofstream out(partPath, std::ios::binary | std::ios::trunc);
        if (!out) {
            return SetError(error, "could not open staged file: " + partPath.string());
        }
        out.write(reinterpret_cast<const char*>(nroBytes.data()),
                  static_cast<std::streamsize>(nroBytes.size()));
        out.flush();
        if (!out) {
            out.close();
            std::filesystem::remove(partPath, ec);
            return SetError(error, "failed writing staged NRO file");
        }
    }

    return FinalizeStagedNroFile(partPath, targetNroPath, manifest, error);
}

void CleanupStaleUpdaterArtifacts(const std::filesystem::path& targetNroPath) noexcept {
    if (targetNroPath.empty()) {
        return;
    }
    try {
        std::error_code ec;
        const std::filesystem::path partPath = targetNroPath.string() + ".part";
        std::filesystem::remove(partPath, ec);
        std::filesystem::remove(partPath.string() + ".icon.tmp", ec);
        std::filesystem::remove(partPath.string() + ".icon.bak", ec);
        std::filesystem::remove(targetNroPath.string() + ".icon.tmp", ec);
        ec.clear();
        if (std::filesystem::exists(targetNroPath, ec) && !ec) {
            const std::filesystem::path bakPath = targetNroPath.string() + ".bak";
            std::filesystem::remove(bakPath, ec);
            std::filesystem::remove(targetNroPath.string() + ".icon.bak", ec);
        }
    } catch (...) {
        // Startup hygiene is strictly best-effort and must never abort launch.
    }
}

namespace {

std::string FormatSizeMiB(uint64_t bytes) {
    char buf[32];
    const double mib = static_cast<double>(bytes) / (1024.0 * 1024.0);
    if (mib >= 0.1) {
        std::snprintf(buf, sizeof(buf), "%.1f MB", mib);
    } else {
        const unsigned long long kib =
            static_cast<unsigned long long>((bytes + 1023U) / 1024U);
        std::snprintf(buf, sizeof(buf), "%llu KB", kib);
    }
    return buf;
}

std::string FormatVersionTag(std::string_view version) {
    if (version.empty()) {
        return {};
    }
    if (version.front() == 'v' || version.front() == 'V') {
        return std::string(version);
    }
    return "v" + std::string(version);
}

std::string TruncateUiText(std::string_view text, size_t maxChars) {
    if (text.size() <= maxChars) {
        return std::string(text);
    }
    if (maxChars <= 3U) {
        return std::string(text.substr(0U, maxChars));
    }
    return std::string(text.substr(0U, maxChars - 3U)) + "...";
}

bool EndsWithNroInsensitive(std::string_view text) noexcept {
    if (text.size() < 4U) {
        return false;
    }
    const size_t n = text.size();
    return text[n - 4U] == '.' &&
           std::tolower(static_cast<unsigned char>(text[n - 3U])) == 'n' &&
           std::tolower(static_cast<unsigned char>(text[n - 2U])) == 'r' &&
           std::tolower(static_cast<unsigned char>(text[n - 1U])) == 'o';
}

} // namespace

std::string ResolveSwitchSelfNroPath(std::string_view argv0) {
    const std::string defaultNroPath =
        StarboardCtr::GetTitleHooks().Identity.SwitchDefaultNroPath();
    if (argv0.empty() || argv0.size() > 512U || !EndsWithNroInsensitive(argv0)) {
        return defaultNroPath;
    }
    if (argv0.find("..") != std::string_view::npos) {
        return defaultNroPath;
    }
    for (unsigned char c : argv0) {
        if (c <= 0x1FU || c >= 0x7FU || c == '\\' || c == '"') {
            return defaultNroPath;
        }
    }
    if (argv0.starts_with("sdmc:/")) {
        std::string_view tail = argv0.substr(6U);
        while (!tail.empty() && tail.front() == '/') {
            tail.remove_prefix(1U);
        }
        if (tail.size() > 4U) {
            return std::string("sdmc:/") + std::string(tail);
        }
        return defaultNroPath;
    }
    if (argv0.starts_with("/")) {
        std::string_view tail = argv0;
        while (!tail.empty() && tail.front() == '/') {
            tail.remove_prefix(1U);
        }
        if (tail.size() > 4U) {
            return std::string("sdmc:/") + std::string(tail);
        }
        return defaultNroPath;
    }
    return defaultNroPath;
}

long SwitchUpdateDownloadTimeoutSeconds(uint64_t nroSize) noexcept {
    constexpr uint64_t kBaseSeconds = 120U;
    constexpr uint64_t kMinBytesPerSecond = 32U * 1024U;
    constexpr uint64_t kMinSeconds = 180U;
    const uint64_t bounded = std::min<uint64_t>(nroSize, kMaxNroSize);
    const uint64_t seconds = kBaseSeconds + (bounded + kMinBytesPerSecond - 1U) / kMinBytesPerSecond;
    return static_cast<long>(std::max<uint64_t>(seconds, kMinSeconds));
}

std::string DescribeSwitchHttpFailure(long httpStatus) {
    const std::string code = "(HTTP " + std::to_string(httpStatus) + ")";
    if (httpStatus == 403L || httpStatus == 429L) {
        return "GitHub is limiting downloads - try again later " + code;
    }
    if (httpStatus == 404L || httpStatus == 410L) {
        return "No release found at the update URL " + code;
    }
    if (httpStatus >= 500L && httpStatus <= 599L) {
        return "GitHub is not responding - try again later " + code;
    }
    return "GitHub returned an unexpected answer " + code;
}

bool IsSwitchHttpsRedirectStatus(long httpStatus) noexcept {
    return httpStatus == 301L || httpStatus == 302L || httpStatus == 303L ||
           httpStatus == 307L || httpStatus == 308L;
}

bool ValidateSwitchRedirectTarget(long httpStatus,
                                  std::string_view redirectUrl,
                                  std::string& nextUrl,
                                  std::string* error) {
    nextUrl.clear();
    if (!IsSwitchHttpsRedirectStatus(httpStatus)) {
        return SetError(error, "HTTP status is not a supported redirect");
    }
    if (redirectUrl.empty()) {
        return SetError(error, "HTTPS redirect response had no Location URL");
    }
    if (!ValidateSwitchReleaseUrl(redirectUrl)) {
        return SetError(error, "HTTPS redirect left allowed GitHub release hosts");
    }
    nextUrl.assign(redirectUrl);
    return true;
}

std::string FormatSwitchNextLoadArgv(std::string_view nroPath) {
    if (nroPath.find(' ') == std::string_view::npos &&
        nroPath.find('\t') == std::string_view::npos) {
        return std::string(nroPath);
    }
    std::string quoted;
    quoted.reserve(nroPath.size() + 2U);
    quoted.push_back('"');
    quoted.append(nroPath);
    quoted.push_back('"');
    return quoted;
}

bool HasSufficientUpdateSpace(uint64_t availableBytes,
                              uint64_t requiredNroSize,
                              std::string* error) {
    static constexpr uint64_t kUpdateFreeSpaceHeadroom = 4ULL * 1024ULL * 1024ULL;
    if (availableBytes == std::numeric_limits<uint64_t>::max()) {
        return true;
    }
    if (requiredNroSize > std::numeric_limits<uint64_t>::max() - kUpdateFreeSpaceHeadroom) {
        return SetError(error, "not enough free space on SD card for update");
    }
    const uint64_t needed = requiredNroSize + kUpdateFreeSpaceHeadroom;
    if (availableBytes < needed) {
        return SetError(error, "not enough free space on SD card (need " +
                                   FormatSizeMiB(needed) + ", " +
                                   FormatSizeMiB(availableBytes) + " free)");
    }
    return true;
}

bool CheckSwitchUpdateFreeSpace(const std::filesystem::path& targetNroPath,
                                uint64_t requiredNroSize,
                                std::string* error) {
    if (targetNroPath.empty()) {
        return SetError(error, "empty target NRO path");
    }
    std::filesystem::path probe = targetNroPath.parent_path();
    std::error_code ec;
    while (!probe.empty() && !std::filesystem::exists(probe, ec)) {
        const auto parent = probe.parent_path();
        if (parent == probe) {
            break;
        }
        probe = parent;
        ec.clear();
    }
    if (probe.empty()) {
        probe = std::filesystem::path(".");
    }
    ec.clear();
    const auto info = std::filesystem::space(probe, ec);
    if (ec) {
        return true;
    }
    return HasSufficientUpdateSpace(static_cast<uint64_t>(info.available), requiredNroSize, error);
}

bool DetectSwitchForwarderLaunch() noexcept {
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER_CURL)
    static const bool detected = []() noexcept -> bool {
        // Standalone .nro launches (such as emulators or direct loaders) have
        // no installed title RomFS; calling romfsMountFromCurrentProcess()
        // without an active hbl/forwarder application process can fault in
        // emulators and adds unnecessary FS IPC during boot.
        if (!envHasNextLoad() || appletGetAppletType() != AppletType_Application) {
            return false;
        }
        u64 programId = 0;
        if (R_FAILED(svcGetInfo(&programId, InfoType_ProgramId, CUR_PROCESS_HANDLE, 0)) || programId == 0) {
            return false;
        }
        if (R_FAILED(romfsMountFromCurrentProcess("fwdchk"))) {
            return false;
        }
        bool found = false;
        if (std::FILE* f = std::fopen("fwdchk:/nextNroPath", "rb")) {
            found = true;
            std::fclose(f);
        }
        romfsUnmount("fwdchk");
        return found;
    }();
    return detected;
#else
    return false;
#endif
}

SwitchUpdaterUiController::SwitchUpdaterUiController(SwitchInstalledVersion installed,
                                                     std::string manifestUrl,
                                                     bool oneTapAutoInstall)
    : mInstalled(std::move(installed)),
      mManifestUrl(std::move(manifestUrl)),
      mOneTapAutoInstall(oneTapAutoInstall),
      mLaunchedViaForwarder(DetectSwitchForwarderLaunch()) {}

void SwitchUpdaterUiController::SetLaunchedViaForwarder(bool viaForwarder) {
    std::lock_guard<std::mutex> lock(mMutex);
    mLaunchedViaForwarder = viaForwarder;
}

bool SwitchUpdaterUiController::LaunchedViaForwarder() const {
    std::lock_guard<std::mutex> lock(mMutex);
    return mLaunchedViaForwarder;
}

void SwitchUpdaterUiController::SetManifestUrl(std::string manifestUrl) {
    std::lock_guard<std::mutex> lock(mMutex);
    if (mManifestUrl == manifestUrl) {
        return;
    }
    mManifestUrl = std::move(manifestUrl);
    if (mPhase == SwitchUpdaterUiPhase::UpToDate ||
        mPhase == SwitchUpdaterUiPhase::UpdateAvailable ||
        mPhase == SwitchUpdaterUiPhase::RequiresPcRebuild ||
        mPhase == SwitchUpdaterUiPhase::Error) {
        mPhase = SwitchUpdaterUiPhase::Idle;
        mHasPendingManifest = false;
        mPendingManifest = {};
        mErrorMessage.clear();
        mCancelledNote = false;
    }
}

std::string SwitchUpdaterUiController::ManifestUrl() const {
    std::lock_guard<std::mutex> lock(mMutex);
    return mManifestUrl;
}

void SwitchUpdaterUiController::SetAllowDowngrade(bool allow) {
    std::lock_guard<std::mutex> lock(mMutex);
    if (mAllowDowngrade == allow) {
        return;
    }
    mAllowDowngrade = allow;
    if (mPhase == SwitchUpdaterUiPhase::UpToDate ||
        mPhase == SwitchUpdaterUiPhase::UpdateAvailable ||
        mPhase == SwitchUpdaterUiPhase::RequiresPcRebuild ||
        mPhase == SwitchUpdaterUiPhase::Error) {
        mPhase = SwitchUpdaterUiPhase::Idle;
        mHasPendingManifest = false;
        mPendingManifest = {};
        mErrorMessage.clear();
        mCancelledNote = false;
    }
}

bool SwitchUpdaterUiController::AllowDowngrade() const {
    std::lock_guard<std::mutex> lock(mMutex);
    return mAllowDowngrade;
}

SwitchUpdaterUiAction SwitchUpdaterUiController::Activate(
    SwitchReleaseManifest* outManifestToInstall) {
    std::lock_guard<std::mutex> lock(mMutex);
    if (mPhase == SwitchUpdaterUiPhase::Checking ||
        mPhase == SwitchUpdaterUiPhase::Downloading) {
        return SwitchUpdaterUiAction::None;
    }
    if (mPhase == SwitchUpdaterUiPhase::InstalledReadyToRestart) {
        if (mManualRelaunchNote) {
            return SwitchUpdaterUiAction::None;
        }
        mAutoRestartPending = false;
        return SwitchUpdaterUiAction::RestartApp;
    }
    if (mPhase == SwitchUpdaterUiPhase::UpdateAvailable && mHasPendingManifest) {
        mPhase = SwitchUpdaterUiPhase::Downloading;
        mDownloadedBytes = 0U;
        mTotalBytes = mPendingManifest.NroSize;
        mProgressPercent = 0U;
        mErrorMessage.clear();
        mManualRelaunchNote = false;
        mCancelledNote = false;
        if (outManifestToInstall != nullptr) {
            *outManifestToInstall = mPendingManifest;
        }
        return SwitchUpdaterUiAction::StartDownloadAndInstall;
    }
    if (!ValidateSwitchReleaseUrl(mManifestUrl)) {
        mPhase = SwitchUpdaterUiPhase::Error;
        mHasPendingManifest = false;
        mCancelledNote = false;
        mErrorMessage = mManifestUrl.empty()
                            ? "No update URL configured (config/update_url)"
                            : "Update URL is not an allowed GitHub HTTPS URL";
        return SwitchUpdaterUiAction::None;
    }
    mPhase = SwitchUpdaterUiPhase::Checking;
    mHasPendingManifest = false;
    mAutoRestartPending = false;
    mManualRelaunchNote = false;
    mCancelledNote = false;
    mErrorMessage.clear();
    return SwitchUpdaterUiAction::StartCheck;
}

void SwitchUpdaterUiController::OnCheckCompleted(bool ok,
                                                 const SwitchReleaseManifest& manifest,
                                                 std::string_view error) {
    std::lock_guard<std::mutex> lock(mMutex);
    if (mPhase != SwitchUpdaterUiPhase::Checking) {
        return;
    }
    if (!ok) {
        mPhase = SwitchUpdaterUiPhase::Error;
        mHasPendingManifest = false;
        mErrorMessage = error.empty() ? "Could not reach GitHub Releases" : std::string(error);
        return;
    }
    const SwitchUpdateEvaluation eval = EvaluateSwitchUpdate(mInstalled, manifest, mAllowDowngrade);
    switch (eval.Status) {
    case SwitchUpdateStatus::UpToDate:
        mPhase = SwitchUpdaterUiPhase::UpToDate;
        mPendingManifest = manifest;
        mHasPendingManifest = false;
        mErrorMessage.clear();
        break;
    case SwitchUpdateStatus::Available:
        mPhase = SwitchUpdaterUiPhase::UpdateAvailable;
        mPendingManifest = manifest;
        mHasPendingManifest = true;
        mErrorMessage.clear();
        break;
    case SwitchUpdateStatus::RequiresPcRebuild:
        mPhase = SwitchUpdaterUiPhase::RequiresPcRebuild;
        mPendingManifest = manifest;
        mHasPendingManifest = false;
        mErrorMessage.clear();
        break;
    case SwitchUpdateStatus::Invalid:
        mPhase = SwitchUpdaterUiPhase::Error;
        mHasPendingManifest = false;
        mErrorMessage = eval.Message;
        break;
    }
}

bool SwitchUpdaterUiController::OnBackgroundCheckCompleted(bool ok,
                                                           const SwitchReleaseManifest& manifest,
                                                           std::string* outToastText) {
    if (outToastText != nullptr) {
        outToastText->clear();
    }
    std::lock_guard<std::mutex> lock(mMutex);
    if (mPhase != SwitchUpdaterUiPhase::Idle || !ok) {
        return false;
    }
    const SwitchUpdateEvaluation eval = EvaluateSwitchUpdate(mInstalled, manifest, false);
    switch (eval.Status) {
    case SwitchUpdateStatus::UpToDate:
        mPhase = SwitchUpdaterUiPhase::UpToDate;
        mPendingManifest = manifest;
        mHasPendingManifest = false;
        mErrorMessage.clear();
        return false;
    case SwitchUpdateStatus::Available:
        mPhase = SwitchUpdaterUiPhase::UpdateAvailable;
        mPendingManifest = manifest;
        mHasPendingManifest = true;
        mErrorMessage.clear();
        if (outToastText != nullptr) {
            *outToastText = "Update " + FormatVersionTag(manifest.Version) + " available (hold L3 + R3)";
        }
        return true;
    case SwitchUpdateStatus::RequiresPcRebuild:
        mPhase = SwitchUpdaterUiPhase::RequiresPcRebuild;
        mPendingManifest = manifest;
        mHasPendingManifest = false;
        mErrorMessage.clear();
        if (outToastText != nullptr) {
            *outToastText = "Update " + FormatVersionTag(manifest.Version) + " available (PC setup)";
        }
        return true;
    case SwitchUpdateStatus::Invalid:
        return false;
    }
    return false;
}

bool SwitchUpdaterUiController::TryStartPendingDownload(SwitchReleaseManifest* outManifest) {
    std::lock_guard<std::mutex> lock(mMutex);
    if (!mOneTapAutoInstall || mPhase != SwitchUpdaterUiPhase::UpdateAvailable ||
        !mHasPendingManifest) {
        return false;
    }
    mPhase = SwitchUpdaterUiPhase::Downloading;
    mDownloadedBytes = 0U;
    mTotalBytes = mPendingManifest.NroSize;
    mProgressPercent = 0U;
    mErrorMessage.clear();
    mManualRelaunchNote = false;
    mCancelledNote = false;
    if (outManifest != nullptr) {
        *outManifest = mPendingManifest;
    }
    return true;
}

void SwitchUpdaterUiController::OnDownloadProgress(uint64_t downloadedBytes,
                                                   uint64_t totalBytes) {
    std::lock_guard<std::mutex> lock(mMutex);
    if (mPhase != SwitchUpdaterUiPhase::Downloading) {
        return;
    }
    mDownloadedBytes = downloadedBytes;
    if (totalBytes > 0U) {
        mTotalBytes = totalBytes;
        const uint64_t pct =
            downloadedBytes >= totalBytes ? 100U : (downloadedBytes * 100U) / totalBytes;
        mProgressPercent = static_cast<uint8_t>(std::min<uint64_t>(100U, pct));
    }
}

void SwitchUpdaterUiController::OnInstallCompleted(bool ok, std::string_view error) {
    std::lock_guard<std::mutex> lock(mMutex);
    if (mPhase != SwitchUpdaterUiPhase::Downloading) {
        return;
    }
    if (!ok) {
        mPhase = SwitchUpdaterUiPhase::Error;
        mAutoRestartPending = false;
        mErrorMessage = error.empty() ? "Update install failed" : std::string(error);
        return;
    }
    mInstalled.Version = mPendingManifest.Version;
    mPhase = SwitchUpdaterUiPhase::InstalledReadyToRestart;
    mProgressPercent = 100U;
    mAutoRestartPending = mOneTapAutoInstall;
    mManualRelaunchNote = false;
    mCancelledNote = false;
    mErrorMessage.clear();
}

void SwitchUpdaterUiController::OnCancelled() {
    std::lock_guard<std::mutex> lock(mMutex);
    if (mPhase != SwitchUpdaterUiPhase::Checking &&
        mPhase != SwitchUpdaterUiPhase::Downloading) {
        return;
    }
    mPhase = SwitchUpdaterUiPhase::Idle;
    mHasPendingManifest = false;
    mAutoRestartPending = false;
    mProgressPercent = 0U;
    mDownloadedBytes = 0U;
    mTotalBytes = 0U;
    mCancelledNote = true;
    mErrorMessage.clear();
}

bool SwitchUpdaterUiController::ConsumeAutoRestart() {
    std::lock_guard<std::mutex> lock(mMutex);
    if (mPhase != SwitchUpdaterUiPhase::InstalledReadyToRestart || !mAutoRestartPending) {
        return false;
    }
    mAutoRestartPending = false;
    return true;
}

void SwitchUpdaterUiController::OnReloadUnavailable(std::string_view detail) {
    std::lock_guard<std::mutex> lock(mMutex);
    if (mPhase != SwitchUpdaterUiPhase::InstalledReadyToRestart) {
        return;
    }
    mAutoRestartPending = false;
    mManualRelaunchNote = true;
    mErrorMessage = std::string(detail);
}

SwitchUpdaterUiSnapshot SwitchUpdaterUiController::Snapshot() const {
    std::lock_guard<std::mutex> lock(mMutex);
    SwitchUpdaterUiSnapshot snap;
    snap.Phase = mPhase;
    snap.ProgressPercent = mProgressPercent;
    snap.HasPendingManifest = mHasPendingManifest;
    snap.PendingManifest = mPendingManifest;
    switch (mPhase) {
    case SwitchUpdaterUiPhase::Idle:
        snap.ChipText = FormatVersionTag(mInstalled.Version);
        if (snap.ChipText.empty()) {
            snap.ChipText = "check";
        }
        if (mCancelledNote) {
            snap.NoteText = "Update cancelled - press A to try again";
        } else {
            snap.NoteText = "Current version: " + FormatVersionTag(mInstalled.Version) +
                            " - press A to check for updates";
        }
        break;
    case SwitchUpdaterUiPhase::Checking:
        snap.ChipText = "checking";
        snap.NoteText = "Checking for updates...";
        break;
    case SwitchUpdaterUiPhase::UpToDate:
        snap.ChipText = "up to date";
        snap.NoteText = "You are using the latest version (" + FormatVersionTag(mInstalled.Version) + ").";
        break;
    case SwitchUpdaterUiPhase::UpdateAvailable:
        snap.ChipText = "install";
        snap.NoteText = FormatVersionTag(mPendingManifest.Version) + " (" +
                        FormatSizeMiB(mPendingManifest.NroSize) + ") - press A to install";
        break;
    case SwitchUpdaterUiPhase::RequiresPcRebuild:
        snap.ChipText = "PC setup";
        snap.NoteText =
            "Version " + mPendingManifest.Version + " needs " +
            std::string(StarboardCtr::GetTitleHooks().Identity.PcSetupToolName) +
            " on PC";
        break;
    case SwitchUpdaterUiPhase::Downloading:
        if (mProgressPercent >= 100U) {
            snap.ChipText = "installing";
            snap.NoteText = "Verifying and installing " + mPendingManifest.Version + "...";
        } else {
            snap.ChipText = std::to_string(mProgressPercent) + "%";
            if (mTotalBytes > 0U) {
                snap.NoteText = "Downloading " + mPendingManifest.Version + " - " +
                                FormatSizeMiB(mDownloadedBytes) + " / " +
                                FormatSizeMiB(mTotalBytes) + " - B to cancel";
            } else {
                snap.NoteText = "Downloading " + mPendingManifest.Version + " - " +
                                std::to_string(mProgressPercent) + "% - B to cancel";
            }
        }
        break;
    case SwitchUpdaterUiPhase::InstalledReadyToRestart:
        if (mManualRelaunchNote) {
            snap.ChipText = "updated";
            snap.NoteText = "Updated to " + mInstalled.Version +
                            (mLaunchedViaForwarder
                                 ? " - close and reopen the game"
                                 : " - close and reopen from Homebrew Menu");
        } else if (mAutoRestartPending) {
            snap.ChipText = "relaunching";
            snap.NoteText = "Updated to " + mInstalled.Version + " - relaunching game...";
        } else {
            snap.ChipText = "restart";
            snap.NoteText = "Updated to " + mInstalled.Version + " - press A to restart now";
        }
        break;
    case SwitchUpdaterUiPhase::Error:
        snap.ChipText = "retry";
        snap.NoteText = "Update error: " + TruncateUiText(mErrorMessage, 68U);
        break;
    }
    return snap;
}

#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER_CURL)
namespace {

constexpr uint64_t kMaxManifestBytes = 64ULL * 1024ULL;
constexpr uint64_t kMaxReleaseListBytes = 512ULL * 1024ULL;
constexpr int kMaxHttpsRedirects = 5;

struct CurlBufferState {
    CURL* Curl = nullptr;
    std::vector<uint8_t>* Buffer = nullptr;
    uint64_t MaxBytes = 0U;
    uint64_t ExpectedTotal = 0U;
    SwitchUpdateProgressCallback Progress = nullptr;
    void* ProgressUser = nullptr;
    const std::atomic<bool>* CancelFlag = nullptr;
    bool Overflowed = false;
    bool Cancelled = false;
};

size_t CurlWriteBytesCallback(char* ptr, size_t size, size_t nmemb, void* userdata) noexcept {
    auto* state = static_cast<CurlBufferState*>(userdata);
    if (state == nullptr || state->Buffer == nullptr || state->Curl == nullptr) {
        return 0U;
    }
    if (state->CancelFlag != nullptr && state->CancelFlag->load(std::memory_order_acquire)) {
        state->Cancelled = true;
        return 0U;
    }
    if (size != 0U && nmemb > std::numeric_limits<size_t>::max() / size) {
        state->Overflowed = true;
        return 0U;
    }
    const size_t chunk = size * nmemb;
    // Discard HTTP 3xx redirect bodies (GitHub Releases 302 responses contain HTML)
    // and non-200 error bodies so only the final 200 payload is buffered.
    long httpCode = 0;
    curl_easy_getinfo(state->Curl, CURLINFO_RESPONSE_CODE, &httpCode);
    if (httpCode != 200L) {
        return chunk;
    }
    if (chunk > state->MaxBytes || state->Buffer->size() > state->MaxBytes - chunk) {
        state->Overflowed = true;
        return 0U;
    }
    const auto* bytes = reinterpret_cast<const uint8_t*>(ptr);
    try {
        state->Buffer->insert(state->Buffer->end(), bytes, bytes + chunk);
    } catch (...) {
        state->Overflowed = true;
        return 0U;
    }
    if (state->Progress != nullptr) {
        state->Progress(static_cast<uint64_t>(state->Buffer->size()),
                        state->ExpectedTotal, state->ProgressUser);
    }
    return chunk;
}

struct CurlFileState {
    CURL* Curl = nullptr;
    const std::filesystem::path* DestPath = nullptr;
    std::vector<char> WriteBuf;
    std::ofstream Stream;
    bool Opened = false;
    uint64_t WrittenBytes = 0U;
    uint64_t MaxBytes = 0U;
    uint64_t ExpectedTotal = 0U;
    SwitchUpdateProgressCallback Progress = nullptr;
    void* ProgressUser = nullptr;
    const std::atomic<bool>* CancelFlag = nullptr;
    bool Overflowed = false;
    bool WriteFailed = false;
    bool Cancelled = false;
};

int CurlXferInfoCancelCallback(void* clientp, curl_off_t, curl_off_t, curl_off_t, curl_off_t) noexcept {
    const auto* cancelFlag = static_cast<const std::atomic<bool>*>(clientp);
    if (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire)) {
        return 1;
    }
    return 0;
}

size_t CurlWriteFileCallback(char* ptr, size_t size, size_t nmemb, void* userdata) noexcept {
    auto* state = static_cast<CurlFileState*>(userdata);
    if (state == nullptr || state->Curl == nullptr || state->DestPath == nullptr) {
        return 0U;
    }
    if (state->CancelFlag != nullptr && state->CancelFlag->load(std::memory_order_acquire)) {
        state->Cancelled = true;
        return 0U;
    }
    if (size != 0U && nmemb > std::numeric_limits<size_t>::max() / size) {
        state->Overflowed = true;
        return 0U;
    }
    const size_t chunk = size * nmemb;
    // Ignore HTTP 3xx redirect HTML bodies and non-200 error pages without touching SD.
    long httpCode = 0;
    curl_easy_getinfo(state->Curl, CURLINFO_RESPONSE_CODE, &httpCode);
    if (httpCode != 200L) {
        return chunk;
    }
    if (chunk > state->MaxBytes || state->WrittenBytes > state->MaxBytes - chunk) {
        state->Overflowed = true;
        return 0U;
    }
    if (!state->Opened) {
        try {
            state->WriteBuf.resize(64U * 1024U);
            state->Stream.rdbuf()->pubsetbuf(
                state->WriteBuf.data(), static_cast<std::streamsize>(state->WriteBuf.size()));
            state->Stream.open(*state->DestPath, std::ios::binary | std::ios::trunc);
        } catch (...) {
            state->WriteFailed = true;
            return 0U;
        }
        if (!state->Stream) {
            state->WriteFailed = true;
            return 0U;
        }
        state->Opened = true;
    }
    if (chunk > 0U) {
        state->Stream.write(ptr, static_cast<std::streamsize>(chunk));
        if (!state->Stream) {
            state->WriteFailed = true;
            return 0U;
        }
        state->WrittenBytes += static_cast<uint64_t>(chunk);
    }
    if (state->Progress != nullptr) {
        state->Progress(state->WrittenBytes, state->ExpectedTotal, state->ProgressUser);
    }
    return chunk;
}

struct ScopedSwitchSockets {
    bool Active = false;
    ScopedSwitchSockets() noexcept {
        Active = R_SUCCEEDED(socketInitializeDefault());
    }
    ~ScopedSwitchSockets() noexcept {
        if (Active) {
            socketExit();
        }
    }
};

// Player-facing text for a transfer that curl ended (at most 68 characters).
std::string DescribeSwitchCurlFailure(CURLcode rc, std::string_view fallbackPrefix) {
    switch (rc) {
    case CURLE_COULDNT_RESOLVE_HOST:
        return "No internet connection (github.com was not found)";
    case CURLE_COULDNT_CONNECT:
        return "Could not connect to GitHub - check the internet connection";
    case CURLE_OPERATION_TIMEDOUT:
        return "The connection timed out - check the internet connection";
    case CURLE_PEER_FAILED_VERIFICATION:
    case CURLE_SSL_CONNECT_ERROR:
        // The console's ssl service checks certificate dates against its clock.
        return "Secure connection failed - check the console's date and time";
    case CURLE_PARTIAL_FILE:
    case CURLE_RECV_ERROR:
    case CURLE_SEND_ERROR:
    case CURLE_GOT_NOTHING:
        return "The connection was interrupted - try again";
    default:
        return std::string(fallbackPrefix) + curl_easy_strerror(rc);
    }
}

// Host part of an https:// URL, for logs (the query of a signed GitHub
// redirect holds access tokens and is never written).
std::string_view UrlHostForLog(std::string_view url) noexcept {
    const size_t scheme = url.find("://");
    if (scheme == std::string_view::npos) {
        return {};
    }
    url.remove_prefix(scheme + 3U);
    const size_t end = url.find_first_of("/?#");
    return end == std::string_view::npos ? url : url.substr(0U, end);
}

// One line per request in logs/stderr.log (config/stderr_log): on a console
// the TLS and redirect path can only be checked from here.
void LogSwitchUpdaterHop(const char* what, int hop, std::string_view url, CURLcode rc,
                         long httpStatus, const char* curlDetail) noexcept {
    const std::string_view host = UrlHostForLog(url);
    std::fprintf(stderr, "SM3DL_UPDATER %s hop=%d host=%.*s curl=%d http=%ld detail=%s\n", what, hop,
                 static_cast<int>(host.size()), host.data(), static_cast<int>(rc), httpStatus,
                 curlDetail != nullptr && curlDetail[0] != '\0' ? curlDetail : "-");
}

bool InitSwitchCurlGlobal(std::string* error) {
    static std::once_flag curlInitOnce;
    static CURLcode curlInitResult = CURLE_FAILED_INIT;
    std::call_once(curlInitOnce, []() {
        curlInitResult = curl_global_init(CURL_GLOBAL_DEFAULT);
    });
    if (curlInitResult != CURLE_OK) {
        return SetError(error, "curl_global_init failed");
    }
    return true;
}

void ConfigureGitHubCurl(CURL* curl,
                         const std::string& urlStr,
                         long timeoutSeconds,
                         const std::atomic<bool>* cancelFlag,
                         long connectTimeoutSeconds = 15L) noexcept {
    curl_easy_setopt(curl, CURLOPT_URL, urlStr.c_str());
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "starboard-switch-updater/1");
    // Keep libcurl's socket recv buffer at 16 KiB: larger values (e.g. 64 KiB)
    // exceed bsd:u's recv IPC/buffer limits and cause spurious CURLE_GOT_NOTHING
    // (curl=52). Disk writes are still coalesced in 64 KiB chunks via WriteBuf.
    curl_easy_setopt(curl, CURLOPT_BUFFERSIZE, 16384L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 1L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 2L);
    long protocols = static_cast<long>(CURLPROTO_HTTPS);
#if defined(SM3DL_SWITCH_UPDATER_LOCAL_TEST)
    if (urlStr.rfind(SM3DL_SWITCH_UPDATER_LOCAL_TEST_PREFIX, 0) == 0) {
        protocols = static_cast<long>(CURLPROTO_HTTP);
    }
#endif
    curl_easy_setopt(curl, CURLOPT_PROTOCOLS, protocols);
    curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS, protocols);
    // Follow redirects manually so every hop is validated against the GitHub
    // allowlist BEFORE connecting and 302 HTML bodies can never mix into payloads.
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, connectTimeoutSeconds);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1024L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 30L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, timeoutSeconds);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    if (cancelFlag != nullptr) {
        curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, CurlXferInfoCancelCallback);
        curl_easy_setopt(curl, CURLOPT_XFERINFODATA, const_cast<std::atomic<bool>*>(cancelFlag));
    }
}

bool SwitchHasInternetConnection() noexcept {
    if (R_FAILED(nifmInitialize(NifmServiceType_User))) {
        return true; // fall back to letting curl check if nifm:u is unavailable
    }
    NifmInternetConnectionType connType{};
    u32 wifiStrength = 0U;
    NifmInternetConnectionStatus status{};
    const Result rc = nifmGetInternetConnectionStatus(&connType, &wifiStrength, &status);
    nifmExit();
    return R_SUCCEEDED(rc) && status == NifmInternetConnectionStatus_Connected;
}

bool FetchGitHubHttpsBytes(std::string_view url,
                           uint64_t maxBytes,
                           uint64_t expectedTotal,
                           std::vector<uint8_t>& out,
                           SwitchUpdateProgressCallback progress,
                           void* progressUser,
                           const std::atomic<bool>* cancelFlag,
                           std::string* error,
                           bool silentBackground = false,
                           bool allowApiHost = false) {
    out.clear();
    const auto urlAllowed = [&](std::string_view candidate) noexcept {
        return ValidateSwitchReleaseUrl(candidate) ||
               (allowApiHost && ValidateSwitchReleasesApiUrl(candidate));
    };
    if (!urlAllowed(url)) {
        return SetError(error, "URL is not an allowed GitHub HTTPS release URL");
    }
    if (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire)) {
        return SetError(error, "update cancelled");
    }
    // For silent background launch checks, bail out immediately in <1 ms when
    // the console is offline or in Airplane Mode instead of waking bsd:u / DNS.
    bool isLocalTestUrl = false;
#if defined(SM3DL_SWITCH_UPDATER_LOCAL_TEST)
    isLocalTestUrl = url.starts_with(SM3DL_SWITCH_UPDATER_LOCAL_TEST_PREFIX);
#endif
    if (silentBackground && !isLocalTestUrl && !SwitchHasInternetConnection()) {
        return SetError(error, "offline");
    }
    ScopedSwitchSockets sockets;
    if (!sockets.Active) {
        return SetError(error, "could not initialise Switch network sockets (is Wi-Fi connected?)");
    }
    if (!InitSwitchCurlGlobal(error)) {
        return false;
    }

    std::string currentUrl(url);
    for (int hop = 0; hop <= kMaxHttpsRedirects; ++hop) {
        if (!urlAllowed(currentUrl)) {
            out.clear();
            return SetError(error, "HTTPS redirect left allowed GitHub release hosts");
        }
        if (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire)) {
            out.clear();
            return SetError(error, "update cancelled");
        }
        out.clear();
        if (expectedTotal > 0U && expectedTotal <= maxBytes) {
            out.reserve(static_cast<size_t>(expectedTotal));
        }

        CURL* curl = curl_easy_init();
        if (curl == nullptr) {
            out.clear();
            return SetError(error, "curl_easy_init failed");
        }
        CurlBufferState state{
            curl, &out, maxBytes, expectedTotal, progress, progressUser, cancelFlag, false, false};
        char curlDetail[CURL_ERROR_SIZE] = {};
        ConfigureGitHubCurl(curl, currentUrl, silentBackground ? 10L : 30L, cancelFlag,
                            silentBackground ? 5L : 15L);
        curl_slist* headers = nullptr;
        if (allowApiHost) {
            headers = curl_slist_append(headers, "Accept: application/vnd.github+json");
            if (headers != nullptr) {
                curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
            }
        }
        curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, curlDetail);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, CurlWriteBytesCallback);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &state);

        const CURLcode rc = curl_easy_perform(curl);
        long httpCode = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &httpCode);
        const char* redirectUrl = nullptr;
        curl_easy_getinfo(curl, CURLINFO_REDIRECT_URL, &redirectUrl);
        const std::string redirectCopy = redirectUrl != nullptr ? std::string(redirectUrl) : std::string();
        if (headers != nullptr) {
            curl_slist_free_all(headers);
        }
        curl_easy_cleanup(curl);
        LogSwitchUpdaterHop("fetch", hop, currentUrl, rc, httpCode, curlDetail);

        if (state.Cancelled || rc == CURLE_ABORTED_BY_CALLBACK ||
            (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire))) {
            out.clear();
            return SetError(error, "update cancelled");
        }
        if (state.Overflowed) {
            out.clear();
            return SetError(error, "HTTPS response exceeded maximum allowed size");
        }
        if (rc != CURLE_OK) {
            out.clear();
            return SetError(error, DescribeSwitchCurlFailure(rc, "Update check failed: "));
        }
        if (IsSwitchHttpsRedirectStatus(httpCode)) {
            if (hop == kMaxHttpsRedirects) {
                out.clear();
                return SetError(error, "HTTPS request exceeded maximum redirect count");
            }
            std::string nextUrl;
            if (!ValidateSwitchRedirectTarget(httpCode, redirectCopy, nextUrl, error)) {
                out.clear();
                return false;
            }
            currentUrl = std::move(nextUrl);
            continue;
        }
        if (httpCode != 200L) {
            out.clear();
            return SetError(error, DescribeSwitchHttpFailure(httpCode));
        }
        return true;
    }
    out.clear();
    return SetError(error, "HTTPS request exceeded maximum redirect count");
}

bool DownloadGitHubHttpsToFile(std::string_view url,
                               uint64_t expectedSize,
                               const std::filesystem::path& destPath,
                               SwitchUpdateProgressCallback progress,
                               void* progressUser,
                               const std::atomic<bool>* cancelFlag,
                               std::string* error) {
    if (!ValidateSwitchReleaseUrl(url)) {
        return SetError(error, "URL is not an allowed GitHub HTTPS release URL");
    }
    if (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire)) {
        return SetError(error, "update cancelled");
    }
    ScopedSwitchSockets sockets;
    if (!sockets.Active) {
        return SetError(error, "could not initialise Switch network sockets (is Wi-Fi connected?)");
    }
    if (!InitSwitchCurlGlobal(error)) {
        return false;
    }

    std::error_code ec;
    if (const auto parent = destPath.parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            return SetError(error, "could not create target directory: " + ec.message());
        }
    }

    std::string currentUrl(url);
    for (int hop = 0; hop <= kMaxHttpsRedirects; ++hop) {
        if (!ValidateSwitchReleaseUrl(currentUrl)) {
            return SetError(error, "HTTPS redirect left allowed GitHub release hosts");
        }
        if (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire)) {
            return SetError(error, "update cancelled");
        }

        CURL* curl = curl_easy_init();
        if (curl == nullptr) {
            return SetError(error, "curl_easy_init failed");
        }

        CurlFileState state{};
        state.Curl = curl;
        state.DestPath = &destPath;
        state.MaxBytes = expectedSize;
        state.ExpectedTotal = expectedSize;
        state.Progress = progress;
        state.ProgressUser = progressUser;
        state.CancelFlag = cancelFlag;

        char curlDetail[CURL_ERROR_SIZE] = {};
        ConfigureGitHubCurl(curl, currentUrl, SwitchUpdateDownloadTimeoutSeconds(expectedSize), cancelFlag);
        curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, curlDetail);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, CurlWriteFileCallback);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &state);

        const CURLcode rc = curl_easy_perform(curl);
        long httpCode = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &httpCode);
        const char* redirectUrl = nullptr;
        curl_easy_getinfo(curl, CURLINFO_REDIRECT_URL, &redirectUrl);
        const std::string redirectCopy = redirectUrl != nullptr ? std::string(redirectUrl) : std::string();
        curl_easy_cleanup(curl);
        LogSwitchUpdaterHop("download", hop, currentUrl, rc, httpCode, curlDetail);

        bool streamOk = true;
        if (state.Opened) {
            state.Stream.flush();
            streamOk = static_cast<bool>(state.Stream);
            state.Stream.close();
        }

        auto cleanupPart = [&]() {
            if (state.Opened) {
                std::filesystem::remove(destPath, ec);
            }
        };

        if (state.Cancelled || rc == CURLE_ABORTED_BY_CALLBACK ||
            (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire))) {
            cleanupPart();
            return SetError(error, "update cancelled");
        }
        if (state.WriteFailed || !streamOk) {
            cleanupPart();
            return SetError(error, "failed writing downloaded NRO to SD card");
        }
        if (state.Overflowed) {
            cleanupPart();
            return SetError(error, "downloaded NRO exceeded manifest size");
        }
        if (rc != CURLE_OK) {
            cleanupPart();
            return SetError(error, DescribeSwitchCurlFailure(rc, "Download failed: "));
        }
        if (IsSwitchHttpsRedirectStatus(httpCode)) {
            cleanupPart();
            if (hop == kMaxHttpsRedirects) {
                return SetError(error, "HTTPS download exceeded maximum redirect count");
            }
            std::string nextUrl;
            if (!ValidateSwitchRedirectTarget(httpCode, redirectCopy, nextUrl, error)) {
                return false;
            }
            currentUrl = std::move(nextUrl);
            continue;
        }
        if (httpCode != 200L) {
            cleanupPart();
            return SetError(error, DescribeSwitchHttpFailure(httpCode));
        }
        if (!state.Opened || state.WrittenBytes != expectedSize) {
            cleanupPart();
            return SetError(error, "downloaded NRO size does not match release manifest");
        }
        return true;
    }
    return SetError(error, "HTTPS download exceeded maximum redirect count");
}

} // namespace

bool FetchSwitchReleaseManifestHttps(std::string_view manifestUrl,
                                     SwitchReleaseManifest& out,
                                     std::string* error,
                                     const std::atomic<bool>* cancelFlag,
                                     bool silentBackground) {
    std::vector<uint8_t> body;
    if (!FetchGitHubHttpsBytes(manifestUrl, kMaxManifestBytes, 0U, body, nullptr, nullptr, cancelFlag, error,
                               silentBackground)) {
        return false;
    }
    const std::string_view text(reinterpret_cast<const char*>(body.data()), body.size());
    return ParseSwitchReleaseManifestJson(text, out, error);
}

bool FetchSwitchReleaseListHttps(std::string_view apiUrl,
                                 std::string_view manifestAssetName,
                                 std::vector<SwitchReleaseListEntry>& out,
                                 std::string* error,
                                 const std::atomic<bool>* cancelFlag) {
    out.clear();
    if (!ValidateSwitchReleasesApiUrl(apiUrl)) {
        return SetError(error, "Releases API URL is not an allowed GitHub HTTPS URL");
    }
    std::vector<uint8_t> body;
    if (!FetchGitHubHttpsBytes(apiUrl, kMaxReleaseListBytes, 0U, body, nullptr, nullptr, cancelFlag, error,
                               false, true)) {
        return false;
    }
    const std::string_view text(reinterpret_cast<const char*>(body.data()), body.size());
    return ParseSwitchReleasesApiJson(text, manifestAssetName, out, error);
}

bool DownloadAndInstallSwitchUpdateHttps(const SwitchReleaseManifest& manifest,
                                         const std::filesystem::path& targetNroPath,
                                         SwitchUpdateProgressCallback progress,
                                         void* progressUserData,
                                         std::string* error,
                                         const std::atomic<bool>* cancelFlag) {
    if (targetNroPath.empty()) {
        return SetError(error, "empty target NRO path");
    }
    if (manifest.NroSize < kMinNroSize || manifest.NroSize > kMaxNroSize) {
        return SetError(error, "manifest NRO size is out of bounds");
    }
    if (!CheckSwitchUpdateFreeSpace(targetNroPath, manifest.NroSize, error)) {
        return false;
    }
    const std::filesystem::path partPath = targetNroPath.string() + ".part";
    std::error_code rmEc;
    std::filesystem::remove(partPath, rmEc);
    if (!DownloadGitHubHttpsToFile(manifest.NroUrl, manifest.NroSize, partPath,
                                   progress, progressUserData, cancelFlag, error)) {
        return false;
    }
    return FinalizeStagedNroFile(partPath, targetNroPath, manifest, error);
}

bool ScheduleSwitchNroReload(const char* nroPath, std::string* error) noexcept {
    if (nroPath == nullptr || nroPath[0] == '\0') {
        return SetError(error, "empty reload NRO path");
    }
    if (!envHasNextLoad()) {
        return SetError(error, "Homebrew Loader does not support automatic relaunch; please reopen manually");
    }
    std::string argvStr;
    try {
        argvStr = FormatSwitchNextLoadArgv(nroPath);
    } catch (...) {
        return SetError(error, "out of memory formatting reload arguments");
    }
    const Result rc = envSetNextLoad(nroPath, argvStr.c_str());
    if (R_FAILED(rc)) {
        return SetError(error, "envSetNextLoad failed");
    }
    return true;
}
#endif

} // namespace Sm3dlNativeGame
