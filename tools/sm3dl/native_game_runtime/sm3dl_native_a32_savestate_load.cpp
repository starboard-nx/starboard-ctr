#include "sm3dl_native_a32_savestate_internal.h"
#include "starboard_runtime_toggles.h"

#include "sm3dl_hang_watchdog.h"
#include "sm3dl_switch_cpu_boost.h"
#include "sm3dl_native_a32_ctr_host.h"
#include "sm3dl_native_a32_ctr_save_safety.h"
#include "sm3dl_native_a32_dsp_hle.h"
#include "sm3dl_native_a32_process.h"
#include "sm3dl_native_pica_frontend.h"
#include "sm3dl_native_pica_submission.h"

#include <cmath>
#include <functional>
#include <set>
#include <stdexcept>

#include <zstd.h>

namespace Sm3dlNativeGame {

using namespace SavestateInternal;

namespace {

TopScreenPauseProjectionState DecodeProjection(const nlohmann::json& encoded) {
    const auto word = [](const nlohmann::json& p) {
        if (!p.is_array() || p.size() != 4) throw std::runtime_error("invalid TopScreen position state");
        TopScreenPauseProjectionState::TrackedPosition result{
            p.at(0).get<uint32_t>(), p.at(1).get<uint32_t>(),
            p.at(2).get<uint32_t>(), p.at(3).get<bool>()};
        if (result.Valid && (result.Address == 0 || result.Address % 4))
            throw std::runtime_error("invalid TopScreen position address");
        return result;
    };
    TopScreenPauseProjectionState state;
    state.AlternatePage = encoded.at("visible").get<bool>();
    state.OffsetX = encoded.at("offset_x").get<float>();
    state.OffsetY = encoded.at("offset_y").get<float>();
    if (!std::isfinite(state.OffsetX) || !std::isfinite(state.OffsetY))
        throw std::runtime_error("invalid TopScreen projection offset");
    state.NativeQuestGate = encoded.at("quest_gate").get<bool>();
    state.QuestDrawModelAdjusted = encoded.at("model_adjusted").get<bool>();
    state.MapX = word(encoded.at("map_x"));
    state.MapY = word(encoded.at("map_y"));
    const auto& icons = encoded.at("icons");
    if (!icons.is_array() || icons.size() != state.IconX.size())
        throw std::runtime_error("invalid TopScreen indicator state");
    for (size_t i = 0; i < icons.size(); ++i) state.IconX[i] = word(icons[i]);
    return state;
}

template <typename T>
bool ReadLittleEndian(std::span<const uint8_t> bytes, size_t offset,
                      T& value) {
    static_assert(std::is_unsigned_v<T>);
    if (offset > bytes.size() || bytes.size() - offset < sizeof(T)) {
        return false;
    }
    value = 0;
    for (size_t index = 0; index < sizeof(T); ++index) {
        value |= static_cast<T>(bytes[offset + index]) << (index * 8U);
    }
    return true;
}

struct ZstdDCtxDeleter {
    void operator()(ZSTD_DCtx* ctx) const noexcept {
        if (ctx != nullptr) {
            ZSTD_freeDCtx(ctx);
        }
    }
};

using UniqueZstdDCtx = std::unique_ptr<ZSTD_DCtx, ZstdDCtxDeleter>;

bool ParseStateHeaderV4(std::span<const uint8_t> headerBytes,
                        uint64_t fileBytes, StateContainerHeader& header,
                        std::string* error) {
    if (headerBytes.size() < kStateV4HeaderSize ||
        fileBytes < kStateV4HeaderSize) {
        SetError(error, "savestate file size is invalid");
        return false;
    }
    if (!std::equal(kStateMagic.begin(), kStateMagic.end(),
                    headerBytes.begin())) {
        SetError(error, "savestate file magic is invalid");
        return false;
    }
    header = {};
    if (!ReadLittleEndian(headerBytes, 8U, header.Version) ||
        !ReadLittleEndian(headerBytes, 12U, header.HeaderSize) ||
        !ReadLittleEndian(headerBytes, 16U, header.Flags) ||
        !ReadLittleEndian(headerBytes, 20U, header.PageSize) ||
        !ReadLittleEndian(headerBytes, 24U, header.RamRegionCount) ||
        !ReadLittleEndian(headerBytes, 28U, header.Reserved) ||
        !ReadLittleEndian(headerBytes, 32U, header.MetaRawSize) ||
        !ReadLittleEndian(headerBytes, 40U, header.MetaCompSize) ||
        !ReadLittleEndian(headerBytes, 48U, header.RamCompSize) ||
        !ReadLittleEndian(headerBytes, 56U, header.TotalRawRamBytes) ||
        header.Version != kStateVersionFastStreaming ||
        header.HeaderSize != kStateV4HeaderSize ||
        (header.Flags & kStateV4FlagSparsePages) == 0U ||
        (header.Flags & ~kStateV4SupportedFlagsMask) != 0U ||
        header.PageSize != kStateV4PageSize || header.Reserved != 0U ||
        header.MetaRawSize == 0U ||
        header.MetaRawSize > kMaximumStreamingMetadataBytes ||
        header.MetaCompSize == 0U ||
        header.MetaCompSize > kMaximumStatePayloadBytes ||
        header.RamCompSize == 0U ||
        header.RamCompSize > kMaximumStatePayloadBytes ||
        header.TotalRawRamBytes > kMaximumStatePayloadBytes ||
        header.MetaCompSize > fileBytes - kStateV4HeaderSize ||
        header.RamCompSize !=
            fileBytes - kStateV4HeaderSize - header.MetaCompSize) {
        SetError(error, "savestate container header is invalid");
        return false;
    }
    return true;
}

bool ParseStateHeader(std::span<const uint8_t> headerBytes, uint64_t fileBytes,
                      StateContainerHeader& header, std::string* error) {
    if (headerBytes.size() < kStateHeaderSize) {
        SetError(error, "savestate file size is invalid");
        return false;
    }
    if (!std::equal(kStateMagic.begin(), kStateMagic.end(),
                    headerBytes.begin())) {
        SetError(error, "savestate file magic is invalid");
        return false;
    }
    header = {};
    if (!ReadLittleEndian(headerBytes, 8U, header.Version) ||
        !ReadLittleEndian(headerBytes, 12U, header.HeaderSize) ||
        !ReadLittleEndian(headerBytes, 16U, header.PayloadSize) ||
        !ReadLittleEndian(headerBytes, 24U, header.Checksum) ||
        !ReadLittleEndian(headerBytes, 32U, header.UncompressedSize) ||
        (header.Version != kStateContainerVersion &&
         header.Version != kUncompressedStateContainerVersion &&
         header.Version != kStateVersionStreaming) ||
        header.HeaderSize != kStateHeaderSize || header.PayloadSize == 0U ||
        header.PayloadSize > kMaximumStatePayloadBytes ||
        header.PayloadSize != fileBytes - header.HeaderSize ||
        (header.Version == kStateContainerVersion &&
         (header.UncompressedSize == 0U ||
          header.UncompressedSize > kMaximumStatePayloadBytes)) ||
        (header.Version == kStateVersionStreaming &&
         (header.UncompressedSize < sizeof(uint32_t) ||
          header.UncompressedSize > kMaximumStatePayloadBytes))) {
        SetError(error, "savestate container header is invalid");
        return false;
    }
    return true;
}

bool OpenAndReadStateHeader(const std::filesystem::path& path,
                            std::ifstream& input,
                            StateContainerHeader& header, uint64_t& fileBytes,
                            std::string* error) {
    input.open(path, std::ios::binary | std::ios::ate);
    if (!input) {
        SetError(error, "could not open savestate file: " + path.string());
        return false;
    }
    const std::streamsize fileSize = input.tellg();
    if (fileSize < static_cast<std::streamsize>(kStateHeaderSize) ||
        static_cast<uint64_t>(fileSize) >
            kStateV4HeaderSize + kMaximumStatePayloadBytes) {
        SetError(error, "savestate file size is invalid");
        return false;
    }
    fileBytes = static_cast<uint64_t>(fileSize);
    std::array<uint8_t, kStateV4HeaderSize> headerBytes{};
    input.seekg(0, std::ios::beg);
    if (!input.read(reinterpret_cast<char*>(headerBytes.data()),
                    static_cast<std::streamsize>(kStateHeaderSize))) {
        SetError(error, "could not read savestate file");
        return false;
    }
    uint32_t version = 0U;
    if (std::equal(kStateMagic.begin(), kStateMagic.end(),
                   headerBytes.begin()) &&
        ReadLittleEndian(std::span<const uint8_t>(headerBytes.data(),
                                                  kStateHeaderSize),
                         8U, version) &&
        version == kStateVersionFastStreaming) {
        if (fileBytes < kStateV4HeaderSize) {
            SetError(error, "savestate file size is invalid");
            return false;
        }
        if (!input.read(reinterpret_cast<char*>(headerBytes.data() +
                                                kStateHeaderSize),
                        static_cast<std::streamsize>(kStateV4HeaderSize -
                                                     kStateHeaderSize))) {
            SetError(error, "could not read savestate file");
            return false;
        }
        return ParseStateHeaderV4(headerBytes, fileBytes, header, error);
    }
    if (fileBytes > kStateHeaderSize + kMaximumStatePayloadBytes) {
        SetError(error, "savestate file size is invalid");
        return false;
    }
    return ParseStateHeader(
        std::span<const uint8_t>(headerBytes.data(), kStateHeaderSize),
        fileBytes, header, error);
}

bool StreamDecompressZstdFrameFromSource(
    SavestateByteSource& source, uint64_t compressedSize,
    uint64_t maxDecompressedBytes, ZSTD_DCtx* dctx,
    std::vector<uint8_t>& inStorage, std::vector<uint8_t>& outStorage,
    uint64_t* outTotalDecompressed, uint64_t* runningChecksum,
    const std::function<bool(std::span<const uint8_t>)>& onBytes,
    std::string* error) {
    bool frameEnded = false;
    uint64_t compressedBytesRead = 0U;
    uint64_t totalDecompressed = 0U;
    uint64_t bytesSinceHangTick = 0U;
    ZSTD_inBuffer inBuf{inStorage.data(), 0U, 0U};

    while (!frameEnded) {
        if (inBuf.pos == inBuf.size && compressedBytesRead < compressedSize) {
            const size_t toRead = static_cast<size_t>(std::min<uint64_t>(
                inStorage.size(), compressedSize - compressedBytesRead));
            if (!source.Read(inStorage.data(), toRead)) {
                SetError(error, "could not read savestate compressed stream");
                return false;
            }
            inBuf.src = inStorage.data();
            inBuf.size = toRead;
            inBuf.pos = 0U;
            compressedBytesRead += toRead;
        }

        const size_t prevInPos = inBuf.pos;
        ZSTD_outBuffer outBuf{outStorage.data(), outStorage.size(), 0U};
        const size_t ret = ZSTD_decompressStream(dctx, &outBuf, &inBuf);
        if (ZSTD_isError(ret) != 0U) {
            SetError(error,
                     std::string("savestate payload could not be decompressed: ") +
                         ZSTD_getErrorName(ret));
            return false;
        }
        if (outBuf.pos > 0U) {
            if (outBuf.pos > maxDecompressedBytes - totalDecompressed) {
                SetError(error,
                         "savestate decompressed payload exceeds expected size");
                return false;
            }
            totalDecompressed += outBuf.pos;
            const std::span<const uint8_t> chunk(outStorage.data(), outBuf.pos);
            if (runningChecksum != nullptr) {
                UpdateFnv1a64(*runningChecksum, chunk);
            }
            if (!onBytes(chunk)) {
                return false;
            }
            bytesSinceHangTick += outBuf.pos;
            if (bytesSinceHangTick >= kHangWatchTickIntervalBytes) {
                HangWatch::Advance();
                bytesSinceHangTick = 0U;
            }
        }
        if (ret == 0U) {
            frameEnded = true;
            if (inBuf.pos < inBuf.size || compressedBytesRead < compressedSize) {
                SetError(error,
                         "savestate compressed stream has unexpected trailing data");
                return false;
            }
        } else if (inBuf.pos == prevInPos && outBuf.pos == 0U) {
            SetError(error, "savestate compressed stream is truncated");
            return false;
        }
    }

    if (outTotalDecompressed != nullptr) {
        *outTotalDecompressed = totalDecompressed;
    }
    return true;
}

bool StreamDecompressZstdFrame(
    std::ifstream& input, uint64_t compressedSize,
    uint64_t maxDecompressedBytes, ZSTD_DCtx* dctx,
    std::vector<uint8_t>& inStorage, std::vector<uint8_t>& outStorage,
    uint64_t* outTotalDecompressed, uint64_t* runningChecksum,
    const std::function<bool(std::span<const uint8_t>)>& onBytes,
    std::string* error) {
    SavestateByteSource source{{}, 0U, &input};
    return StreamDecompressZstdFrameFromSource(
        source, compressedSize, maxDecompressedBytes, dctx, inStorage,
        outStorage, outTotalDecompressed, runningChecksum, onBytes, error);
}

bool ParseV4ReadOnlyRegionMetadata(
    const nlohmann::json& memoryJson,
    const StateContainerHeader& header,
    const std::vector<NativeA32MemoryRegionMeta>& memoryRegions,
    std::vector<uint8_t>& outOmitted,
    std::vector<uint64_t>& outHashes,
    std::string* error) {
    outOmitted.assign(memoryRegions.size(), uint8_t{0U});
    outHashes.assign(memoryRegions.size(), 0U);
    const auto& encodedRegions = memoryJson.at("regions");
    if (!encodedRegions.is_array() ||
        encodedRegions.size() != memoryRegions.size()) {
        SetError(error, "savestate memory region metadata count mismatch");
        return false;
    }
    const bool flagAllowsSkip =
        (header.Flags & kStateV4FlagSkipReadOnlyRegions) != 0U;
    for (size_t i = 0U; i < memoryRegions.size(); ++i) {
        const auto& rJson = encodedRegions[i];
        const bool markedOmitted = rJson.value("read_only_omitted", false);
        const bool storedZero =
            rJson.contains("stored_bytes") &&
            rJson.at("stored_bytes").is_number_unsigned() &&
            rJson.at("stored_bytes").get<uint64_t>() == 0U &&
            memoryRegions[i].Size > 0U;
        if (!markedOmitted && !storedZero) {
            continue;
        }
        if (!flagAllowsSkip) {
            SetError(error,
                     "savestate omits read-only region without compact flag");
            return false;
        }
        if (memoryRegions[i].Writable) {
            SetError(error,
                     "savestate cannot omit a writable guest memory region");
            return false;
        }
        if (!rJson.contains("region_hash64") ||
            !rJson.at("region_hash64").is_number_unsigned()) {
            SetError(error,
                     "savestate omitted read-only region is missing hash64");
            return false;
        }
        outOmitted[i] = uint8_t{1U};
        outHashes[i] = rJson.at("region_hash64").get<uint64_t>();
    }
    return true;
}

bool VerifyOmittedReadOnlyRegions(
    const NativeA32Memory& memory,
    const std::vector<NativeA32MemoryRegionMeta>& memoryRegions,
    const std::vector<uint8_t>& omitted,
    const std::vector<uint64_t>& expectedHashes,
    std::string* error) {
    size_t omittedCount = 0U;
    for (const uint8_t flag : omitted) {
        if (flag != 0U) {
            ++omittedCount;
        }
    }
    if (omittedCount == 0U) {
        return true;
    }
    std::vector<uint8_t> matched(memoryRegions.size(), uint8_t{0U});
    bool hashFailed = false;
    std::string failReason;
    const bool visited = memory.ForEachRegionBytes(
        [&](size_t, const NativeA32MemoryRegionInfo& info,
            std::span<const uint8_t> bytes) -> bool {
            if (info.Writable) {
                return true;
            }
            for (size_t i = 0U; i < memoryRegions.size(); ++i) {
                if (omitted[i] == 0U || matched[i] != 0U) {
                    continue;
                }
                const auto& meta = memoryRegions[i];
                if (info.BaseAddress == meta.BaseAddress &&
                    bytes.size() == meta.Size &&
                    info.Executable == meta.Executable) {
                    // Runtime hooks (e.g. widescreen frustum, view distance,
                    // cheats) dynamically patch constants/vtables inside
                    // .rodata, and are re-applied right after load. Keep strict
                    // FNV-1a verification for executable .text segments so
                    // mismatched game builds are still rejected, while allowing
                    // hook-patched .rodata of matching base/size to load cleanly.
                    const bool allowHookPatchedRodata =
                        !info.Executable && meta.Name == "rodata";
                    if (!allowHookPatchedRodata) {
                        const uint64_t actualHash = Fnv1a64(bytes);
                        if (actualHash != expectedHashes[i]) {
                            hashFailed = true;
                            failReason =
                                "savestate read-only region hash mismatch for " +
                                meta.Name;
                            return false;
                        }
                    }
                    matched[i] = uint8_t{1U};
                    break;
                }
            }
            return true;
        });
    if (hashFailed) {
        SetError(error, failReason);
        return false;
    }
    if (!visited) {
        SetError(error, "could not read live memory to verify read-only regions");
        return false;
    }
    for (size_t i = 0U; i < memoryRegions.size(); ++i) {
        if (omitted[i] != 0U && matched[i] == 0U) {
            SetError(error,
                     "savestate omitted read-only region not mounted in process: " +
                         memoryRegions[i].Name);
            return false;
        }
    }
    return true;
}

bool DecodeSparseRamStreamV4(
    SavestateByteSource& source,
    const StateContainerHeader& header,
    const std::vector<NativeA32MemoryRegionMeta>& memoryRegions,
    std::span<const uint8_t> skipRegions,
    ZSTD_DCtx* dctx,
    std::vector<uint8_t>& inStorage,
    std::vector<uint8_t>& outStorage,
    const std::function<bool(size_t, size_t, size_t, std::string*)>&
        writeZeroSlice,
    const std::function<bool(size_t, size_t, std::span<const uint8_t>,
                             std::string*)>& writeDataSlice,
    std::string* error) {
    const size_t pageSize = static_cast<size_t>(header.PageSize);
    uint64_t maxDecompressedBytes = 0U;
    for (size_t idx = 0U; idx < memoryRegions.size(); ++idx) {
        if (idx < skipRegions.size() && skipRegions[idx] != 0U) {
            continue;
        }
        const auto& region = memoryRegions[idx];
        const uint64_t pages =
            region.Size == 0U ? 0U
                              : ((region.Size - 1U) / pageSize) + 1U;
        const uint64_t bitsetBytes = (pages + 7U) / 8U;
        if (bitsetBytes >
                std::numeric_limits<uint64_t>::max() - maxDecompressedBytes ||
            region.Size > std::numeric_limits<uint64_t>::max() -
                              (maxDecompressedBytes + bitsetBytes)) {
            SetError(error, "savestate sparse RAM size overflows");
            return false;
        }
        maxDecompressedBytes += bitsetBytes + region.Size;
    }

    size_t regionIndex = 0U;
    bool readingBitset = true;
    std::vector<uint8_t> regionBitset;
    size_t bitsetFilled = 0U;
    size_t pageCount = 0U;
    size_t pageIndex = 0U;
    size_t pageByteOffset = 0U;

    const auto advanceState = [&]() -> bool {
        while (regionIndex < memoryRegions.size()) {
            if (regionIndex < skipRegions.size() &&
                skipRegions[regionIndex] != 0U) {
                ++regionIndex;
                readingBitset = true;
                bitsetFilled = 0U;
                regionBitset.clear();
                continue;
            }
            const size_t rSize = memoryRegions[regionIndex].Size;
            if (readingBitset) {
                if (rSize == 0U) {
                    ++regionIndex;
                    continue;
                }
                pageCount = ((rSize - 1U) / pageSize) + 1U;
                const size_t expectedBitsetBytes = (pageCount + 7U) / 8U;
                if (bitsetFilled < expectedBitsetBytes) {
                    return true;
                }
                const size_t remBits = pageCount & 7U;
                if (remBits != 0U) {
                    const uint8_t validMask =
                        static_cast<uint8_t>((1U << remBits) - 1U);
                    if ((regionBitset.back() &
                         static_cast<uint8_t>(~validMask)) != 0U) {
                        SetError(
                            error,
                            "savestate sparse page bitset padding is invalid");
                        return false;
                    }
                }
                readingBitset = false;
                pageIndex = 0U;
                pageByteOffset = 0U;
            }
            const size_t zeroStartPage = pageIndex;
            while (pageIndex < pageCount &&
                   ((regionBitset[pageIndex >> 3U] >> (pageIndex & 7U)) & 1U) ==
                       0U) {
                ++pageIndex;
            }
            if (pageIndex > zeroStartPage) {
                const size_t zeroStartByte = zeroStartPage * pageSize;
                const size_t zeroEndByte =
                    std::min(pageIndex * pageSize, rSize);
                if (!writeZeroSlice(regionIndex, zeroStartByte,
                                    zeroEndByte - zeroStartByte, error)) {
                    return false;
                }
            }
            if (pageIndex < pageCount) {
                return true;
            }
            ++regionIndex;
            readingBitset = true;
            bitsetFilled = 0U;
            regionBitset.clear();
        }
        return true;
    };

    if (!advanceState()) {
        return false;
    }

    uint64_t totalDecompressed = 0U;
    const bool streamed = StreamDecompressZstdFrameFromSource(
        source, header.RamCompSize, maxDecompressedBytes, dctx, inStorage,
        outStorage, &totalDecompressed, /*runningChecksum=*/nullptr,
        [&](std::span<const uint8_t> chunk) -> bool {
            size_t pos = 0U;
            while (pos < chunk.size()) {
                if (regionIndex >= memoryRegions.size()) {
                    SetError(
                        error,
                        "savestate sparse RAM stream has unexpected trailing "
                        "bytes");
                    return false;
                }
                const size_t rSize = memoryRegions[regionIndex].Size;
                if (readingBitset) {
                    pageCount = ((rSize - 1U) / pageSize) + 1U;
                    const size_t expectedBitsetBytes = (pageCount + 7U) / 8U;
                    if (regionBitset.size() != expectedBitsetBytes) {
                        regionBitset.resize(expectedBitsetBytes);
                    }
                    const size_t take = std::min(
                        expectedBitsetBytes - bitsetFilled, chunk.size() - pos);
                    std::memcpy(regionBitset.data() + bitsetFilled,
                                chunk.data() + pos, take);
                    bitsetFilled += take;
                    pos += take;
                    if (bitsetFilled == expectedBitsetBytes) {
                        if (!advanceState()) {
                            return false;
                        }
                    }
                } else {
                    const size_t pageStart = pageIndex * pageSize;
                    const size_t pageLen =
                        std::min<size_t>(pageSize, rSize - pageStart);
                    const size_t take = std::min(pageLen - pageByteOffset,
                                                 chunk.size() - pos);
                    if (!writeDataSlice(regionIndex, pageStart + pageByteOffset,
                                        chunk.subspan(pos, take), error)) {
                        return false;
                    }
                    pageByteOffset += take;
                    pos += take;
                    if (pageByteOffset == pageLen) {
                        ++pageIndex;
                        pageByteOffset = 0U;
                        if (!advanceState()) {
                            return false;
                        }
                    }
                }
            }
            return true;
        },
        error);
    if (!streamed) {
        return false;
    }
    if (!advanceState()) {
        return false;
    }
    if (regionIndex != memoryRegions.size()) {
        SetError(error, "savestate sparse RAM stream is truncated");
        return false;
    }
    return true;
}

bool CompatibilityMatches(const nlohmann::json& encoded,
                          const NativeA32SavestateCompatibility& expected,
                          std::string* error) {
    if (!encoded.is_object() ||
        encoded.value("runtime_state_abi", std::string{}) !=
            NativeA32SavestateRuntimeAbi) {
        SetError(error, "savestate runtime ABI is incompatible");
        return false;
    }
    if (encoded.value("code_bin_sha256", std::string{}) !=
        expected.CodeBinSha256) {
        SetError(error, "savestate code.bin identity is incompatible");
        return false;
    }
    if (encoded.value("process_name", std::string{}) !=
        expected.ProcessName) {
        SetError(error, "savestate process identity is incompatible");
        return false;
    }
    if (encoded.value("a32_source_snapshot_id", std::string{}) !=
        expected.A32SourceSnapshotId) {
        SetError(error, "savestate A32 source snapshot is incompatible");
        return false;
    }
    return true;
}

bool DecodeSaveDataSnapshot(const nlohmann::json& encoded,
                            CtrSaveDataSnapshot* out,
                            std::string* error) {
    *out = {};
    if (!encoded.is_object()) {
        SetError(error, "savestate savedata snapshot is invalid");
        return false;
    }
    if (const auto formatIt = encoded.find("format_text");
        formatIt != encoded.end() && !formatIt->is_null()) {
        if (!formatIt->is_string()) {
            SetError(error, "savestate savedata format metadata is invalid");
            return false;
        }
        std::string formatText = formatIt->get<std::string>();
        if (formatText.size() > kMaximumSaveDataFormatTextBytes) {
            SetError(error, "savestate savedata format metadata is too large");
            return false;
        }
        out->FormatText = std::move(formatText);
    }
    const auto filesIt = encoded.find("files");
    if (filesIt == encoded.end() || !filesIt->is_array() ||
        filesIt->size() > kMaximumCtrSaveSnapshotFiles) {
        SetError(error, "savestate savedata snapshot file list is invalid");
        return false;
    }
    std::set<std::string> seenPaths;
    uint64_t totalBytes = 0U;
    out->Files.reserve(filesIt->size());
    for (const auto& fileJson : *filesIt) {
        if (!fileJson.is_object()) {
            SetError(error, "savestate savedata snapshot entry is invalid");
            return false;
        }
        CtrSaveFileEntry entry;
        entry.RelativePath = fileJson.at("path").get<std::string>();
        if (!IsValidCtrSaveSnapshotRelativePath(entry.RelativePath)) {
            SetError(error,
                     "savestate savedata snapshot path is invalid: " +
                         entry.RelativePath);
            return false;
        }
        if (!seenPaths.insert(entry.RelativePath).second) {
            SetError(error,
                     "savestate savedata snapshot contains duplicate path: " +
                         entry.RelativePath);
            return false;
        }
        const auto& bytesJson = fileJson.at("bytes");
        if (!bytesJson.is_binary()) {
            SetError(error,
                     "savestate savedata snapshot bytes payload is invalid");
            return false;
        }
        const auto& raw = bytesJson.get_binary();
        if (raw.size() > kMaximumCtrSaveSnapshotTotalBytes - totalBytes) {
            SetError(error, "savestate savedata snapshot exceeds maximum size");
            return false;
        }
        totalBytes += raw.size();
        entry.Bytes.assign(raw.begin(), raw.end());
        entry.Fnv1a64 = fileJson.at("fnv1a64").get<uint64_t>();
        if (CtrSaveFnv1a64(entry.Bytes) != entry.Fnv1a64) {
            SetError(error,
                     "savestate savedata snapshot checksum mismatch: " +
                         entry.RelativePath);
            return false;
        }
        out->Files.push_back(std::move(entry));
    }
    out->Present = true;
    return true;
}

bool ValidateSavestateSubsystemSections(const nlohmann::json& document,
                                        std::string* error) {
    const auto& hostJson = document.at("ctr_host");
    if (!hostJson.is_object() ||
        hostJson.value("format", std::string{}) !=
            "sm3dl_native_a32_ctr_host_state_v1" ||
        !hostJson.at("kernel_objects").is_array() ||
        !hostJson.at("handles").is_array() ||
        !hostJson.at("arbiter_waiters").is_array() ||
        !hostJson.at("synchronization_waiters").is_array() ||
        !hostJson.at("sleep_waiters").is_array() ||
        !hostJson.at("archives").is_array() ||
        !hostJson.at("gsp_screens").is_array() ||
        !hostJson.at("dsp_interrupt_events").is_array() ||
        !hostJson.at("dsp_pipe_output").is_array() ||
        !hostJson.at("hid_events").is_array() ||
        !hostJson.at("dsp_component").is_binary() ||
        !hostJson.at("hid_runtime_profile").is_object()) {
        SetError(error, "native CTR host state format is invalid");
        return false;
    }
    const uint16_t nextGen = hostJson.at("next_generation").get<uint16_t>();
    if (nextGen == 0U || nextGen >= (1U << 15U)) {
        SetError(error, "native CTR host handle generation is invalid");
        return false;
    }

    const auto& frontendJson = document.at("pica_frontend");
    if (!frontendJson.is_object() ||
        frontendJson.value("format", std::string{}) !=
            "sm3dl_native_pica_frontend_state_v1") {
        SetError(error, "native PICA frontend state format is invalid");
        return false;
    }

    const auto& submissionJson = document.at("pica_submission");
    const std::string submissionFormat =
        submissionJson.is_object() ? submissionJson.value("format", std::string{})
                                   : std::string{};
    if (!submissionJson.is_object() ||
        (submissionFormat != "sm3dl_native_pica_submission_state_v1" &&
         submissionFormat != "sm3dl_native_pica_submission_state_v2" &&
         submissionFormat != "sm3dl_native_pica_submission_state_v3" &&
         submissionFormat != "sm3dl_native_pica_submission_state_v4") ||
        !submissionJson.at("defer_gpu_backed_display_transfers").is_boolean() ||
        submissionJson.at("next_submission_id").get<uint64_t>() == 0U ||
        submissionJson.at("next_completion_id").get<uint64_t>() == 0U) {
        SetError(error, "native PICA submission state format is invalid");
        return false;
    }

    const auto& dspJson = document.at("dsp_hle");
    if (!dspJson.is_object() ||
        dspJson.value("schema", std::string{}) != "sm3dl_native_dsp_hle_v1" ||
        !dspJson.at("physical_regions").is_array() ||
        !dspJson.at("sources").is_array() || !dspJson.contains("mixers")) {
        SetError(error, "invalid native DSP HLE state schema");
        return false;
    }
    return true;
}

bool ValidateSavestateDocumentSections(const nlohmann::json& document,
                                       std::string* error) {
    const auto& processJson = document.at("process");
    if (!processJson.is_object() ||
        processJson.value("format", std::string{}) !=
            "sm3dl_native_a32_process_state_v1") {
        SetError(error, "native A32 process state format is invalid");
        return false;
    }
    const auto& memoryJson = processJson.at("memory");
    if (!memoryJson.is_object() ||
        memoryJson.value("format", std::string{}) !=
            "sm3dl_native_a32_memory_state_v1" ||
        memoryJson.at("write_generation").get<uint64_t>() == 0U ||
        !memoryJson.at("regions").is_array()) {
        SetError(error, "native A32 memory state format is invalid");
        return false;
    }
    for (const auto& region : memoryJson.at("regions")) {
        if (!region.is_object() || !region.contains("bytes") ||
            !region.at("bytes").is_binary() || !region.at("name").is_string() ||
            !region.contains("base_address") || !region.at("writable").is_boolean() ||
            !region.at("executable").is_boolean()) {
            SetError(error, "native A32 memory region state is invalid");
            return false;
        }
    }
    const auto& secondaryThreads = processJson.at("secondary_threads");
    if (!secondaryThreads.is_array() ||
        processJson.at("current_thread_id").get<uint32_t>() >
            secondaryThreads.size() ||
        processJson.at("next_tls_offset").get<size_t>() >
            processJson.at("tls_size").get<size_t>() ||
        !processJson.at("pending_fallback").is_object()) {
        SetError(error, "native A32 process thread state is invalid");
        return false;
    }

    return ValidateSavestateSubsystemSections(document, error);
}

} // namespace

bool ReadNativeA32StateDocument(const std::filesystem::path& path,
                                nlohmann::json& document,
                                NativeA32SavestateIoResult* result,
                                std::string* error) {
    (void)JoinPendingAsyncSavestate();
    try {
        if (result != nullptr) {
            *result = {};
        }
        const auto ioStarted = std::chrono::steady_clock::now();
        HangWatch::Advance();
        std::vector<char> fileIoBuffer(kSavestateIoBufferBytes);
        std::ifstream input;
        input.rdbuf()->pubsetbuf(
            fileIoBuffer.data(),
            static_cast<std::streamsize>(fileIoBuffer.size()));
        StateContainerHeader header;
        uint64_t fileBytes = 0U;
        if (!OpenAndReadStateHeader(path, input, header, fileBytes, error)) {
            return false;
        }
        if (header.Version == kStateVersionFastStreaming) {
            const double ioSeconds = SecondsSince(ioStarted);
            const auto decodeStarted = std::chrono::steady_clock::now();
            UniqueZstdDCtx dctx(ZSTD_createDCtx());
            if (!dctx) {
                SetError(error,
                         "could not allocate savestate decompression context");
                return false;
            }
            std::vector<uint8_t> inStorage(kStreamingChunkBytes);
            std::vector<uint8_t> outStorage(kStreamingChunkBytes);
            std::vector<uint8_t> metadataBytes;
            metadataBytes.reserve(static_cast<size_t>(header.MetaRawSize));
            uint64_t metaDecompressed = 0U;
            const bool metaOk = StreamDecompressZstdFrame(
                input, header.MetaCompSize, header.MetaRawSize, dctx.get(),
                inStorage, outStorage, &metaDecompressed,
                /*runningChecksum=*/nullptr,
                [&](std::span<const uint8_t> chunk) -> bool {
                    metadataBytes.insert(metadataBytes.end(), chunk.begin(),
                                         chunk.end());
                    return true;
                },
                error);
            if (!metaOk || metaDecompressed != header.MetaRawSize) {
                if (metaOk) {
                    SetError(error,
                             "savestate metadata decompressed size does not "
                             "match");
                }
                return false;
            }
            document = nlohmann::json::from_msgpack(metadataBytes);
            std::vector<uint8_t>{}.swap(metadataBytes);
            if (!document.is_object() ||
                document.value("format", std::string{}) !=
                    "sm3dl_native_a32_savestate_v1") {
                document = nlohmann::json();
                SetError(error, "savestate document format is not supported");
                return false;
            }
            if (!document.contains("process") ||
                !document.at("process").is_object() ||
                !document.at("process").contains("memory")) {
                document = nlohmann::json();
                SetError(error, "native A32 process state format is invalid");
                return false;
            }
            std::vector<NativeA32MemoryRegionMeta> memoryRegions;
            uint64_t writeGeneration = 0U;
            if (!NativeA32Memory::ValidateMetadata(
                    document.at("process").at("memory"), &memoryRegions,
                    &writeGeneration, error)) {
                document = nlohmann::json();
                return false;
            }
            uint64_t expectedRamBytes = 0U;
            for (const auto& region : memoryRegions) {
                expectedRamBytes += region.Size;
            }
            if (memoryRegions.size() != header.RamRegionCount ||
                expectedRamBytes != header.TotalRawRamBytes) {
                document = nlohmann::json();
                SetError(error,
                         "savestate header does not match memory region "
                         "metadata");
                return false;
            }
            std::vector<uint8_t> omittedReadOnly;
            std::vector<uint64_t> readOnlyHashes;
            if (!ParseV4ReadOnlyRegionMetadata(
                    document.at("process").at("memory"), header, memoryRegions,
                    omittedReadOnly, readOnlyHashes, error)) {
                document = nlohmann::json();
                return false;
            }
            if (const size_t resetErr =
                    ZSTD_DCtx_reset(dctx.get(), ZSTD_reset_session_only);
                ZSTD_isError(resetErr) != 0U) {
                document = nlohmann::json();
                SetError(error,
                         std::string("savestate decompression reset failed: ") +
                             ZSTD_getErrorName(resetErr));
                return false;
            }
            std::vector<std::vector<uint8_t>> regionBuffers(
                memoryRegions.size());
            for (size_t i = 0U; i < memoryRegions.size(); ++i) {
                regionBuffers[i].assign(memoryRegions[i].Size, 0U);
            }
            SavestateByteSource ramSource{{}, 0U, &input};
            const bool ramOk = DecodeSparseRamStreamV4(
                ramSource, header, memoryRegions, omittedReadOnly, dctx.get(),
                inStorage, outStorage,
                [&](size_t, size_t, size_t, std::string*) -> bool {
                    return true;
                },
                [&](size_t regionIdx, size_t offset,
                    std::span<const uint8_t> data, std::string*) -> bool {
                    std::memcpy(regionBuffers[regionIdx].data() + offset,
                                data.data(), data.size());
                    return true;
                },
                error);
            input.close();
            if (!ramOk) {
                document = nlohmann::json();
                return false;
            }
            auto& memoryJson = document.at("process").at("memory");
            memoryJson["format"] = "sm3dl_native_a32_memory_state_v1";
            auto& regionsJson = memoryJson.at("regions");
            for (size_t i = 0U; i < regionBuffers.size(); ++i) {
                regionsJson[i].erase("size");
                regionsJson[i]["bytes"] =
                    nlohmann::json::binary(std::move(regionBuffers[i]));
            }
            HangWatch::Advance();
            if (result != nullptr) {
                result->FileBytes = fileBytes;
                result->PayloadBytes =
                    header.MetaRawSize + header.TotalRawRamBytes;
                result->IoSeconds = ioSeconds;
                result->DecodeSeconds = SecondsSince(decodeStarted);
            }
            return true;
        }
        if (header.Version == kStateVersionStreaming) {
            const double ioSeconds = SecondsSince(ioStarted);
            const auto decodeStarted = std::chrono::steady_clock::now();
            UniqueZstdDCtx dctx(ZSTD_createDCtx());
            if (!dctx) {
                SetError(error,
                         "could not allocate savestate decompression context");
                return false;
            }
            std::vector<uint8_t> inStorage(kStreamingChunkBytes);
            std::vector<uint8_t> outStorage(kStreamingChunkBytes);
            std::array<uint8_t, sizeof(uint32_t)> metaLenBuf{};
            size_t metaLenFilled = 0U;
            uint32_t metadataByteSize = 0U;
            std::vector<uint8_t> metadataBytes;
            bool metadataParsed = false;
            std::vector<NativeA32MemoryRegionMeta> memoryRegions;
            std::vector<std::vector<uint8_t>> regionBuffers;
            size_t regionIndex = 0U;
            size_t regionOffset = 0U;
            uint64_t runningChecksum = kFnv1a64OffsetBasis;
            uint64_t totalDecompressed = 0U;

            const bool streamed = StreamDecompressZstdFrame(
                input, header.PayloadSize, header.UncompressedSize, dctx.get(),
                inStorage, outStorage, &totalDecompressed, &runningChecksum,
                [&](std::span<const uint8_t> chunk) -> bool {
                    size_t pos = 0U;
                    if (metaLenFilled < metaLenBuf.size()) {
                        const size_t take = std::min(
                            metaLenBuf.size() - metaLenFilled, chunk.size());
                        std::memcpy(metaLenBuf.data() + metaLenFilled,
                                    chunk.data(), take);
                        metaLenFilled += take;
                        pos += take;
                        if (metaLenFilled == metaLenBuf.size()) {
                            if (!ReadLittleEndian(metaLenBuf, 0U,
                                                  metadataByteSize) ||
                                metadataByteSize == 0U ||
                                metadataByteSize >
                                    kMaximumStreamingMetadataBytes ||
                                sizeof(uint32_t) +
                                        static_cast<uint64_t>(metadataByteSize) >
                                    header.UncompressedSize) {
                                SetError(error,
                                         "savestate metadata size is invalid");
                                return false;
                            }
                            metadataBytes.reserve(metadataByteSize);
                        }
                    }
                    if (!metadataParsed && pos < chunk.size()) {
                        const size_t remainingMeta =
                            metadataByteSize - metadataBytes.size();
                        const size_t take =
                            std::min(remainingMeta, chunk.size() - pos);
                        metadataBytes.insert(
                            metadataBytes.end(), chunk.data() + pos,
                            chunk.data() + pos + take);
                        pos += take;
                        if (metadataBytes.size() == metadataByteSize) {
                            document =
                                nlohmann::json::from_msgpack(metadataBytes);
                            std::vector<uint8_t>{}.swap(metadataBytes);
                            if (!document.is_object() ||
                                document.value("format", std::string{}) !=
                                    "sm3dl_native_a32_savestate_v1") {
                                SetError(
                                    error,
                                    "savestate document format is not supported");
                                return false;
                            }
                            if (!document.contains("process") ||
                                !document.at("process").is_object() ||
                                !document.at("process").contains("memory")) {
                                SetError(
                                    error,
                                    "native A32 process state format is invalid");
                                return false;
                            }
                            uint64_t writeGeneration = 0U;
                            if (!NativeA32Memory::ValidateMetadata(
                                    document.at("process").at("memory"),
                                    &memoryRegions, &writeGeneration, error)) {
                                return false;
                            }
                            uint64_t expectedStreamBytes =
                                sizeof(uint32_t) +
                                static_cast<uint64_t>(metadataByteSize);
                            for (const auto& region : memoryRegions) {
                                if (region.Size >
                                    std::numeric_limits<uint64_t>::max() -
                                        expectedStreamBytes) {
                                    SetError(
                                        error,
                                        "savestate memory region sizes "
                                        "overflow stream");
                                    return false;
                                }
                                expectedStreamBytes += region.Size;
                            }
                            if (expectedStreamBytes !=
                                header.UncompressedSize) {
                                SetError(
                                    error,
                                    "savestate stream size does not match "
                                    "memory region metadata");
                                return false;
                            }
                            regionBuffers.resize(memoryRegions.size());
                            for (size_t i = 0U; i < memoryRegions.size(); ++i) {
                                regionBuffers[i].resize(memoryRegions[i].Size);
                            }
                            metadataParsed = true;
                        }
                    }
                    while (pos < chunk.size()) {
                        while (regionIndex < regionBuffers.size() &&
                               regionOffset == regionBuffers[regionIndex].size()) {
                            ++regionIndex;
                            regionOffset = 0U;
                        }
                        if (regionIndex >= regionBuffers.size()) {
                            SetError(error,
                                     "savestate stream exceeded expected "
                                     "memory regions");
                            return false;
                        }
                        const size_t take = std::min(
                            chunk.size() - pos,
                            regionBuffers[regionIndex].size() - regionOffset);
                        std::memcpy(
                            regionBuffers[regionIndex].data() + regionOffset,
                            chunk.data() + pos, take);
                        regionOffset += take;
                        pos += take;
                    }
                    return true;
                },
                error);
            input.close();
            if (!streamed) {
                document = nlohmann::json();
                return false;
            }
            while (regionIndex < regionBuffers.size() &&
                   regionOffset == regionBuffers[regionIndex].size()) {
                ++regionIndex;
                regionOffset = 0U;
            }
            if (!metadataParsed ||
                totalDecompressed != header.UncompressedSize ||
                regionIndex != regionBuffers.size() || regionOffset != 0U) {
                document = nlohmann::json();
                SetError(error,
                         "savestate decompressed payload size does not match");
                return false;
            }
            if (runningChecksum != header.Checksum) {
                document = nlohmann::json();
                SetError(error, "savestate payload checksum does not match");
                return false;
            }
            auto& memoryJson = document.at("process").at("memory");
            memoryJson["format"] = "sm3dl_native_a32_memory_state_v1";
            auto& regionsJson = memoryJson.at("regions");
            for (size_t i = 0U; i < regionBuffers.size(); ++i) {
                regionsJson[i].erase("size");
                regionsJson[i]["bytes"] =
                    nlohmann::json::binary(std::move(regionBuffers[i]));
            }
            HangWatch::Advance();
            if (result != nullptr) {
                result->FileBytes = fileBytes;
                result->PayloadBytes = totalDecompressed;
                result->IoSeconds = ioSeconds;
                result->DecodeSeconds = SecondsSince(decodeStarted);
            }
            return true;
        }

        std::vector<uint8_t> bytes(static_cast<size_t>(header.PayloadSize));
        if (!input.read(reinterpret_cast<char*>(bytes.data()),
                        static_cast<std::streamsize>(bytes.size()))) {
            SetError(error, "could not read savestate file");
            return false;
        }
        input.close();
        HangWatch::Advance();
        const auto payload = std::span<const uint8_t>(bytes);
        if (Fnv1a64(payload) != header.Checksum) {
            SetError(error, "savestate payload checksum does not match");
            return false;
        }
        const double ioSeconds = SecondsSince(ioStarted);
        const auto decodeStarted = std::chrono::steady_clock::now();
        HangWatch::Advance();
        uint64_t decodedPayloadBytes = 0U;
        if (header.Version == kStateContainerVersion) {
            if (ZSTD_getFrameContentSize(payload.data(), payload.size()) !=
                header.UncompressedSize) {
                SetError(error,
                         "savestate compressed payload size does not match");
                return false;
            }
            std::vector<uint8_t> decompressed(
                static_cast<size_t>(header.UncompressedSize));
            const size_t decompressedSize = ZSTD_decompress(
                decompressed.data(), decompressed.size(), payload.data(),
                payload.size());
            // Free compressed file bytes immediately after Zstd decompression
            // so compressed + decompressed + JSON DOM never coexist in RAM.
            std::vector<uint8_t>{}.swap(bytes);
            HangWatch::Advance();
            if (ZSTD_isError(decompressedSize) != 0U ||
                decompressedSize != header.UncompressedSize) {
                SetError(error, "savestate payload could not be decompressed");
                return false;
            }
            decodedPayloadBytes = decompressed.size();
            document = nlohmann::json::from_msgpack(decompressed);
            std::vector<uint8_t>{}.swap(decompressed);
        } else {
            decodedPayloadBytes = payload.size();
            document = nlohmann::json::from_msgpack(payload);
            std::vector<uint8_t>{}.swap(bytes);
        }
        HangWatch::Advance();
        if (!document.is_object() ||
            document.value("format", std::string{}) !=
                "sm3dl_native_a32_savestate_v1") {
            SetError(error, "savestate document format is not supported");
            return false;
        }
        if (result != nullptr) {
            result->FileBytes = fileBytes;
            result->PayloadBytes = decodedPayloadBytes;
            result->IoSeconds = ioSeconds;
            result->DecodeSeconds = SecondsSince(decodeStarted);
        }
        return true;
    } catch (const std::exception& exception) {
        document = nlohmann::json();
        SetError(error, std::string("savestate read failed: ") +
                            exception.what());
        return false;
    }
}

namespace {

bool DecodeAndValidateSavestateRuntime(
    const nlohmann::json& document,
    const NativeA32SavestateCompatibility& compatibility,
    NativeA32SavestateRuntimeState& restoredRuntime,
    std::string* error) {
        restoredRuntime = {};
        const auto& encodedRuntime = document.at("runtime");
        restoredRuntime.FrameCount =
            encodedRuntime.at("frame_count").get<uint32_t>();
        restoredRuntime.RefreshTickRemainder =
            encodedRuntime.at("refresh_tick_remainder").get<uint64_t>();
        restoredRuntime.NextVblankTick =
            encodedRuntime.at("next_vblank_tick").get<uint64_t>();
        restoredRuntime.ProcessRunKind =
            encodedRuntime.at("process_run_kind").get<uint32_t>();
        if (const auto settings = document.find("host_settings");
            settings != document.end()) {
            if (!settings->is_object()) {
                SetError(error, "savestate host settings are invalid");
                return false;
            }
            restoredRuntime.HostSettingsAvailable = true;
            restoredRuntime.HostSettingsJson = settings->dump();
        }
        if (const auto titleState = document.find("title_cheats_state");
            titleState != document.end()) {
            if (!titleState->is_binary() || titleState->get_binary().size() > 4096U) {
                SetError(error, "savestate title_cheats_state is invalid");
                return false;
            }
            restoredRuntime.TitleCheatsStateAvailable = true;
            restoredRuntime.TitleCheatsState = titleState->get_binary();
        }
        if (const auto saveData = document.find("savedata_snapshot");
            saveData != document.end()) {
            if (!DecodeSaveDataSnapshot(*saveData,
                                        &restoredRuntime.SaveDataSnapshot,
                                        error)) {
                return false;
            }
        }
        const auto encodedGameplayClock =
            encodedRuntime.find("gameplay_clock");
        if (encodedGameplayClock != encodedRuntime.end()) {
            restoredRuntime.GameplayClockAvailable =
                encodedGameplayClock->value("available", false);
            const uint32_t timingMode =
                encodedGameplayClock->value("timing_mode", 0U);
            if (timingMode >
                static_cast<uint32_t>(GameplayTimingMode::Enhanced60)) {
                SetError(error,
                         "savestate gameplay timing mode is invalid");
                return false;
            }
            restoredRuntime.GameplayTiming =
                static_cast<GameplayTimingMode>(timingMode);
            const auto simulatesAt60 = [](GameplayTimingMode mode) {
                return mode == GameplayTimingMode::Enhanced60;
            };
            if (restoredRuntime.GameplayClockAvailable &&
                compatibility.GameplayTiming.has_value() &&
                simulatesAt60(restoredRuntime.GameplayTiming) !=
                    simulatesAt60(*compatibility.GameplayTiming)) {
                SetError(error,
                         simulatesAt60(restoredRuntime.GameplayTiming)
                             ? "this state was saved with 60 Hz gameplay; "
                               "start the game with that timing to load it"
                             : "this state was saved with 30 Hz gameplay; "
                               "start the game with that timing to load it");
                return false;
            }
            restoredRuntime.GameplayClock.SimulationTick =
                encodedGameplayClock->value("simulation_tick", 0ULL);
            restoredRuntime.GameplayClock.PreviousLogicalFrame =
                encodedGameplayClock->value(
                    "previous_logical_frame", 0.0);
            restoredRuntime.GameplayClock.CurrentLogicalFrame =
                encodedGameplayClock->value(
                    "current_logical_frame", 0.0);
        }
        const auto encodedPresentationScheduler =
            encodedRuntime.find("presentation_scheduler");
        if (encodedPresentationScheduler != encodedRuntime.end()) {
            restoredRuntime.PresentationSchedulerAvailable =
                encodedPresentationScheduler->value("available", false);
            restoredRuntime.PresentationScheduler.GuestRefreshPhase =
                encodedPresentationScheduler->value(
                    "guest_refresh_phase", 0.0);
            restoredRuntime.PresentationScheduler.VisualSamplePhase =
                encodedPresentationScheduler->value(
                    "visual_sample_phase", 0.0);
            restoredRuntime.PresentationScheduler.Started =
                encodedPresentationScheduler->value("started", false);
        }
        const auto encodedFrameRatePolicyTemporalState =
            encodedRuntime.find("frame_rate_policy_temporal_state");
        if (encodedFrameRatePolicyTemporalState != encodedRuntime.end()) {
            restoredRuntime.FrameRatePolicyTemporalStateAvailable =
                encodedFrameRatePolicyTemporalState->value(
                    "available", false);
            restoredRuntime.FrameRatePolicyTemporalState
                .FramePacingStateAddress =
                encodedFrameRatePolicyTemporalState->value(
                    "frame_pacing_state_address", 0U);
            restoredRuntime.FrameRatePolicyTemporalState
                .FramePacingDecisionPending =
                encodedFrameRatePolicyTemporalState->value(
                    "frame_pacing_decision_pending", true);
        }
        const auto encodedTopScreenTemporalState =
            encodedRuntime.find("topscreen_temporal_state");
        if (encodedTopScreenTemporalState != encodedRuntime.end()) {
            auto& state = restoredRuntime.TopScreenTemporalState;
            const auto projection = encodedTopScreenTemporalState->find("projection");
            if (projection != encodedTopScreenTemporalState->end() && !projection->is_null()) {
                state.Projection = DecodeProjection(*projection);
                state.ProjectionAvailable = true;
            }
            restoredRuntime.TopScreenTemporalStateAvailable =
                encodedTopScreenTemporalState->value("available", false);
            state.ProfileActive = encodedTopScreenTemporalState->value(
                "profile_active", false);
            state.PausePageRedrawActive =
                encodedTopScreenTemporalState->value(
                    "pause_page_redraw_active", false);
            state.PausePageRedrawDelayCalls =
                encodedTopScreenTemporalState->value(
                    "pause_page_redraw_delay_calls", uint16_t{0});
            state.PauseDrawNativeTransitionLatched =
                encodedTopScreenTemporalState->value(
                    "pause_draw_native_transition_latched", false);
            state.PauseDrawSuppressionDelayArmed =
                encodedTopScreenTemporalState->value(
                    "pause_draw_suppression_delay_armed", false);
            state.PauseDrawSuppressionDelayCommands =
                encodedTopScreenTemporalState->value(
                    "pause_draw_suppression_delay_commands", uint16_t{0});
            state.PauseRoutePreviousRuntimeMode =
                encodedTopScreenTemporalState->value(
                    "pause_route_previous_runtime_mode", 0U);
            state.PauseRouteTransitionPhase =
                encodedTopScreenTemporalState->value(
                    "pause_route_transition_phase", uint8_t{0});
            state.PauseRouteRemainingCalls =
                encodedTopScreenTemporalState->value(
                    "pause_route_remaining_calls", uint16_t{0});
            state.AotPauseRoutePreviousRuntimeMode =
                encodedTopScreenTemporalState->value(
                    "aot_pause_route_previous_runtime_mode", 0U);
            state.AotPauseRouteTransitionPhase =
                encodedTopScreenTemporalState->value(
                    "aot_pause_route_transition_phase", uint8_t{0});
            state.AotPauseRouteRemainingCalls =
                encodedTopScreenTemporalState->value(
                    "aot_pause_route_remaining_calls", uint16_t{0});
            state.TouchCoordinateRuntimeSceneLatch =
                encodedTopScreenTemporalState->value(
                    "touch_coordinate_runtime_scene_latch", false);
        }
        const auto encodedPicaVisualReplayState =
            encodedRuntime.find("native_pica_visual_replay_state");
        if (encodedPicaVisualReplayState != encodedRuntime.end()) {
            restoredRuntime.PicaVisualReplayStateAvailable =
                encodedPicaVisualReplayState->value("available", false);
            const auto& payload =
                encodedPicaVisualReplayState->at("payload");
            if (!payload.is_binary() ||
                payload.get_binary().size() >
                    kMaximumPicaVisualReplayStateBytes) {
                SetError(error,
                         "savestate native PICA visual replay payload is invalid");
                return false;
            }
            restoredRuntime.PicaVisualReplayState.assign(
                payload.get_binary().begin(),
                payload.get_binary().end());
            if (restoredRuntime.PicaVisualReplayStateAvailable !=
                    !restoredRuntime.PicaVisualReplayState.empty()) {
                SetError(error,
                         "savestate native PICA visual replay state is incomplete");
                return false;
            }
        }
        const auto encodedPicaTextureCache =
            encodedRuntime.find("native_pica_texture_cache");
        if (encodedPicaTextureCache != encodedRuntime.end()) {
            restoredRuntime.PicaTextureCacheAvailable =
                encodedPicaTextureCache->value("available", false);
            const auto& entries =
                encodedPicaTextureCache->at("entries");
            if (!entries.is_array() ||
                entries.size() > kMaximumPicaTextureCacheEntryCount) {
                SetError(error,
                         "savestate native PICA texture cache list is invalid");
                return false;
            }
            uint64_t totalBytes = 0U;
            std::set<PicaTextureSnapshotIdentity> identities;
            std::set<std::tuple<uint64_t, uint64_t, uint64_t>> producerIdentities;
            for (const auto& encoded : entries) {
                Sm3dl::Renderer::PicaTextureCacheEntrySnapshot texture;
                texture.ContentHash =
                    encoded.at("content_hash").get<uint64_t>();
                texture.ReplacementGeneration = encoded.at(
                    "replacement_generation").get<uint64_t>();
                texture.PhysicalAddress =
                    encoded.at("physical_address").get<uint32_t>();
                texture.SourceWidth =
                    encoded.at("source_width").get<uint16_t>();
                texture.SourceHeight =
                    encoded.at("source_height").get<uint16_t>();
                texture.NativeFormat =
                    encoded.at("native_format").get<uint8_t>();
                texture.NativeType =
                    encoded.at("native_type").get<uint8_t>();
                texture.NativeWrapS =
                    encoded.at("native_wrap_s").get<uint8_t>();
                texture.NativeWrapT =
                    encoded.at("native_wrap_t").get<uint8_t>();
                texture.MinLinear =
                    encoded.at("min_linear").get<bool>();
                texture.MagLinear =
                    encoded.at("mag_linear").get<bool>();
                texture.MipLinear =
                    encoded.value("mip_linear", false);
                texture.LodBiasRaw =
                    encoded.value("lod_bias_raw", int16_t{0});
                texture.MinMipLevel =
                    encoded.value("min_mip_level", uint8_t{0});
                texture.MaxMipLevel =
                    encoded.value("max_mip_level", uint8_t{0});
                texture.CustomReplacement =
                    encoded.at("custom_replacement").get<bool>();
                texture.ImageWidth =
                    encoded.at("image_width").get<uint32_t>();
                texture.ImageHeight =
                    encoded.at("image_height").get<uint32_t>();
                texture.MipLevels =
                    encoded.value("mip_levels", uint8_t{1});
                const uint8_t imageFormat =
                    encoded.at("image_format").get<uint8_t>();
                texture.ImageFormat = static_cast<
                    Sm3dl::Renderer::PicaTextureSnapshotFormat>(
                        imageFormat);
                texture.CustomReplacementHash = encoded.at(
                    "custom_replacement_hash").get<uint64_t>();
                texture.CustomReplacementPending = encoded.at(
                    "custom_replacement_pending").get<bool>();
                texture.CustomReplacementReady = encoded.at(
                    "custom_replacement_ready").get<bool>();
                texture.HasCopyProducer =
                    encoded.value("has_copy_producer", false);
                if (texture.HasCopyProducer) {
                    texture.CopyProducer.RenderTargetNamespace =
                        encoded.at("copy_producer_namespace").get<uint64_t>();
                    texture.CopyProducer.CompletionId =
                        encoded.at("copy_producer_completion_id")
                            .get<uint64_t>();
                    texture.CopyProducer.AfterDrawSubmissionId =
                        encoded.at("copy_producer_after_draw_submission_id")
                            .get<uint64_t>();
                    texture.CopyProducer.SourcePhysicalAddress =
                        encoded.at("copy_producer_source_physical_address")
                            .get<uint32_t>();
                    texture.CopyProducer.SourceWidth =
                        encoded.at("copy_producer_source_width")
                            .get<uint32_t>();
                    texture.CopyProducer.SourceHeight =
                        encoded.at("copy_producer_source_height")
                            .get<uint32_t>();
                    texture.CopyProducer.SourceNativeFormat =
                        encoded.at("copy_producer_source_native_format")
                            .get<uint8_t>();
                    texture.CopyProducer.ColorEncoding =
                        encoded.at("copy_producer_color_encoding")
                            .get<uint8_t>();
                    texture.CopyProducer.SceneEffectsResolved =
                        encoded.at("copy_producer_scene_effects_resolved")
                            .get<bool>();
                    const auto& spans = encoded.at("copy_producer_spans");
                    if (!spans.is_array() || spans.empty() ||
                        spans.size() > 4096U) {
                        SetError(error,
                                 "savestate native PICA copy producer spans are invalid");
                        return false;
                    }
                    for (const auto& encodedSpan : spans) {
                        Fast::Renderer3ds::PicaRawCopySpan span;
                        span.SourceAddress =
                            encodedSpan.at("source_address").get<uint32_t>();
                        span.DestinationAddress =
                            encodedSpan.at("destination_address")
                                .get<uint32_t>();
                        span.ByteCount =
                            encodedSpan.at("byte_count").get<uint32_t>();
                        if (span.ByteCount == 0U) {
                            SetError(error,
                                     "savestate native PICA copy producer span is invalid");
                            return false;
                        }
                        texture.CopyProducer.Spans.push_back(span);
                    }
                }
                const auto& pixels = encoded.at("pixel_bytes");
                if (!pixels.is_binary()) {
                    SetError(error,
                             "savestate native PICA texture payload is invalid");
                    return false;
                }
                texture.PixelBytes.assign(pixels.get_binary().begin(),
                                          pixels.get_binary().end());
                const auto expectedBytes = PicaDecodedMipChainBytes(
                    texture.ImageWidth, texture.ImageHeight,
                    texture.MipLevels);
                totalBytes += texture.PixelBytes.size();
                // A GPU copy version carries its source identity in CopyProducer
                // and leaves the ordinary cache key fields zero.
                if ((!texture.HasCopyProducer &&
                     (texture.SourceWidth == 0U ||
                      texture.SourceHeight == 0U)) ||
                    texture.ImageWidth == 0U ||
                    texture.ImageHeight == 0U ||
                    texture.MipLevels == 0U ||
                    !expectedBytes.has_value() ||
                    imageFormat > static_cast<uint8_t>(
                                      Sm3dl::Renderer::
                                          PicaTextureSnapshotFormat::R32Uint) ||
                    (texture.ImageFormat ==
                             Sm3dl::Renderer::
                                 PicaTextureSnapshotFormat::R32Uint &&
                     (texture.NativeType != 2U ||
                      texture.CustomReplacement)) ||
                    (texture.ImageFormat ==
                             Sm3dl::Renderer::
                                 PicaTextureSnapshotFormat::R32Uint &&
                     texture.MipLevels != 1U) ||
                    *expectedBytes != texture.PixelBytes.size() ||
                    !ValidCopyProducer(texture) ||
                    totalBytes > kMaximumPicaTextureCacheBytes ||
                    (texture.HasCopyProducer
                         ? !producerIdentities.emplace(
                               texture.CopyProducer.RenderTargetNamespace,
                               texture.CopyProducer.CompletionId,
                               texture.CopyProducer.AfterDrawSubmissionId).second
                         : !identities
                         .insert({texture.ContentHash,
                                  texture.ReplacementGeneration,
                                  texture.PhysicalAddress,
                                  texture.SourceWidth,
                                  texture.SourceHeight,
                                  texture.NativeFormat,
                                  texture.NativeType,
                                  texture.NativeWrapS,
                                  texture.NativeWrapT,
                                  texture.MinLinear,
                                  texture.MagLinear,
                                  texture.MipLinear,
                                  texture.LodBiasRaw,
                                  texture.MinMipLevel,
                                  texture.MaxMipLevel,
                                  texture.CustomReplacement})
                         .second)) {
                    SetError(error,
                             "savestate native PICA cached texture is invalid");
                    return false;
                }
                restoredRuntime.PicaTextureCache.push_back(
                    std::move(texture));
            }
        }
        if (const auto framebuffers = encodedRuntime.find("native_pica_guest_framebuffers");
            framebuffers != encodedRuntime.end() && framebuffers->value("available", false)) {
            const auto& targets = framebuffers->at("targets");
            if (!targets.is_array() || targets.size() > kMaximumPicaColorTargetCount) {
                SetError(error, "savestate guest framebuffer list is invalid");
                return false;
            }
            for (const auto& encoded : targets) {
                Sm3dl::Renderer::PicaRenderTargetColorSnapshot target;
                target.RenderTargetNamespace = encoded.at("render_target_namespace").get<uint64_t>();
                target.ColorPhysicalAddress = encoded.at("color_physical_address").get<uint32_t>();
                target.DepthPhysicalAddress = encoded.at("depth_physical_address").get<uint32_t>();
                target.FramebufferWidth = encoded.at("framebuffer_width").get<uint16_t>();
                target.FramebufferHeight = encoded.at("framebuffer_height").get<uint16_t>();
                target.FramebufferColorFormat = encoded.at("framebuffer_color_format").get<uint8_t>();
                target.FramebufferDepthFormat = encoded.at("framebuffer_depth_format").get<uint8_t>();
                target.WBuffering = encoded.value("w_buffering", false);
                target.SceneEffectsResolved = encoded.value("scene_effects_resolved", false);
                // Pixels are decoded from the restored memory by the session.
                target.RenderScalePermille = 0U;
                target.ImageWidth = target.FramebufferWidth;
                target.ImageHeight = target.FramebufferHeight;
                if (target.ColorPhysicalAddress == 0U || target.FramebufferWidth == 0U ||
                    target.FramebufferHeight == 0U || target.FramebufferWidth % 8U != 0U ||
                    target.FramebufferHeight % 8U != 0U || target.FramebufferColorFormat > 4U) {
                    SetError(error, "savestate guest framebuffer is invalid");
                    return false;
                }
                restoredRuntime.PicaGuestFramebuffers.push_back(std::move(target));
            }
            restoredRuntime.PicaGuestFramebuffersAvailable = true;
        }
        const auto encodedPicaColorTargets =
            encodedRuntime.find("native_pica_color_targets");
        if (encodedPicaColorTargets != encodedRuntime.end()) {
            restoredRuntime.PicaColorTargetsAvailable =
                encodedPicaColorTargets->value("available", false);
            const auto& targets = encodedPicaColorTargets->at("targets");
            if (!targets.is_array() ||
                targets.size() > kMaximumPicaColorTargetCount) {
                SetError(error,
                         "savestate native PICA color target list is invalid");
                return false;
            }
            uint64_t totalBytes = 0U;
            std::set<std::tuple<uint64_t, uint32_t, uint32_t, uint16_t,
                                uint16_t, uint8_t, uint8_t, uint16_t>>
                identities;
            for (const auto& encoded : targets) {
                Sm3dl::Renderer::PicaRenderTargetColorSnapshot target;
                target.RenderTargetNamespace = encoded.at(
                    "render_target_namespace").get<uint64_t>();
                target.ColorPhysicalAddress = encoded.at(
                    "color_physical_address").get<uint32_t>();
                target.DepthPhysicalAddress = encoded.at(
                    "depth_physical_address").get<uint32_t>();
                target.FramebufferWidth = encoded.at(
                    "framebuffer_width").get<uint16_t>();
                target.FramebufferHeight = encoded.at(
                    "framebuffer_height").get<uint16_t>();
                target.FramebufferColorFormat = encoded.at(
                    "framebuffer_color_format").get<uint8_t>();
                target.FramebufferDepthFormat = encoded.at(
                    "framebuffer_depth_format").get<uint8_t>();
                target.RenderScalePermille = encoded.at(
                    "render_scale_permille").get<uint16_t>();
                target.ImageWidth =
                    encoded.at("image_width").get<uint32_t>();
                target.ImageHeight =
                    encoded.at("image_height").get<uint32_t>();
                target.SampleCount =
                    encoded.at("sample_count").get<uint8_t>();
                target.WBuffering = encoded.value("w_buffering", false);
                target.SceneEffectsResolved =
                    encoded.value("scene_effects_resolved", false);
                const auto& color = encoded.at("color_rgba8");
                if (!color.is_binary()) {
                    SetError(error,
                             "savestate native PICA color payload is invalid");
                    return false;
                }
                target.ColorRgba8.assign(color.get_binary().begin(),
                                         color.get_binary().end());
                const uint64_t expectedBytes =
                    static_cast<uint64_t>(target.ImageWidth) *
                    target.ImageHeight * 4U;
                const uint64_t expectedPixels =
                    static_cast<uint64_t>(target.ImageWidth) *
                    target.ImageHeight;
                const uint64_t expectedMotionBytes = expectedPixels * 8U;
                const std::array<const char*, 5> guideNames{
                    "normal_guide_rgba8",
                    "material_guide_rgba8",
                    "rigid_motion_guide_rgba16_float_le",
                    "ambient_guide_rgba8",
                    "shadow_r32_uint_le"};
                const size_t guideFieldCount = std::count_if(
                    guideNames.begin(), guideNames.end(),
                    [&](const char* name) {
                        return encoded.contains(name);
                    });
                if (guideFieldCount == 0U &&
                    IsGuestExtentPicaColorTarget(target)) {
                    // Saved at the guest extent: guides start neutral in the
                    // restoring renderer.
                } else if (guideFieldCount == 0U) {
                    target.NormalGuideRgba8.resize(
                        static_cast<size_t>(expectedBytes));
                    target.MaterialGuideRgba8.assign(
                        static_cast<size_t>(expectedBytes), 0U);
                    target.RigidMotionGuideRgba16FloatLe.assign(
                        static_cast<size_t>(expectedMotionBytes), 0U);
                    target.AmbientGuideRgba8.resize(
                        static_cast<size_t>(expectedBytes));
                    target.ShadowR32UintLe.assign(
                        static_cast<size_t>(expectedBytes), 0xFFU);
                    for (size_t index = 0;
                         index < static_cast<size_t>(expectedPixels);
                         ++index) {
                        const size_t offset = index * 4U;
                        target.NormalGuideRgba8[offset + 0U] = 0x80U;
                        target.NormalGuideRgba8[offset + 1U] = 0x80U;
                        target.NormalGuideRgba8[offset + 2U] = 0xFFU;
                        target.NormalGuideRgba8[offset + 3U] = 0U;
                        target.AmbientGuideRgba8[offset + 0U] = 0xFFU;
                        target.AmbientGuideRgba8[offset + 1U] = 0xFFU;
                        target.AmbientGuideRgba8[offset + 2U] = 0xFFU;
                        target.AmbientGuideRgba8[offset + 3U] = 0U;
                    }
                } else if (guideFieldCount != guideNames.size()) {
                    SetError(error,
                             "savestate native PICA guide payload is incomplete");
                    return false;
                } else {
                    const auto loadBinary =
                        [&](const char* name,
                            std::vector<uint8_t>& destination) {
                            const auto& payload = encoded.at(name);
                            if (!payload.is_binary()) {
                                return false;
                            }
                            destination.assign(
                                payload.get_binary().begin(),
                                payload.get_binary().end());
                            return true;
                        };
                    if (!loadBinary("normal_guide_rgba8",
                                    target.NormalGuideRgba8) ||
                        !loadBinary("material_guide_rgba8",
                                    target.MaterialGuideRgba8) ||
                        !loadBinary(
                            "rigid_motion_guide_rgba16_float_le",
                            target.RigidMotionGuideRgba16FloatLe) ||
                        !loadBinary("ambient_guide_rgba8",
                                    target.AmbientGuideRgba8) ||
                        !loadBinary("shadow_r32_uint_le",
                                    target.ShadowR32UintLe)) {
                        SetError(error,
                                 "savestate native PICA guide payload is invalid");
                        return false;
                    }
                }
                bool validDepthValues = true;
                uint64_t depthPayloadBytes = 0U;
                const auto encodedDepth =
                    encoded.find("depth_float32_le");
                const auto encodedStencil = encoded.find("stencil_u8");
                if (encodedDepth == encoded.end() &&
                    encodedStencil == encoded.end()) {
                    target.DepthValues.assign(
                        static_cast<size_t>(expectedPixels), 1.0F);
                } else if (encodedDepth == encoded.end() ||
                           encodedStencil == encoded.end() ||
                           !encodedDepth->is_binary() ||
                           !encodedStencil->is_binary()) {
                    SetError(error,
                             "savestate native PICA depth payload is invalid");
                    return false;
                } else {
                    const auto& depthBytes = encodedDepth->get_binary();
                    const auto& stencilBytes =
                        encodedStencil->get_binary();
                    validDepthValues =
                        depthBytes.size() == expectedBytes;
                    target.DepthValues.resize(
                        static_cast<size_t>(expectedPixels));
                    const std::span<const uint8_t> depthSpan(
                        depthBytes.data(), depthBytes.size());
                    for (size_t index = 0;
                         index < target.DepthValues.size(); ++index) {
                        uint32_t bits = 0U;
                        if (!ReadLittleEndian(
                                depthSpan, index * sizeof(uint32_t),
                                bits)) {
                            validDepthValues = false;
                            break;
                        }
                        std::memcpy(&target.DepthValues[index], &bits,
                                    sizeof(bits));
                        if (!std::isfinite(target.DepthValues[index]) ||
                            target.DepthValues[index] < 0.0F ||
                            target.DepthValues[index] > 1.0F) {
                            validDepthValues = false;
                            break;
                        }
                    }
                    target.StencilValues.assign(stencilBytes.begin(),
                                                stencilBytes.end());
                    depthPayloadBytes = depthBytes.size() +
                                        stencilBytes.size();
                }
                totalBytes += target.ColorRgba8.size() +
                              target.NormalGuideRgba8.size() +
                              target.MaterialGuideRgba8.size() +
                              target.RigidMotionGuideRgba16FloatLe.size() +
                              target.AmbientGuideRgba8.size() +
                              target.ShadowR32UintLe.size() +
                              depthPayloadBytes;
                if (target.ColorPhysicalAddress == 0U ||
                    target.FramebufferWidth == 0U ||
                    target.FramebufferHeight == 0U ||
                    target.ImageWidth == 0U || target.ImageHeight == 0U ||
                    target.SampleCount != 1U ||
                    expectedBytes != target.ColorRgba8.size() ||
                    !PicaColorTargetGuidesValid(target) ||
                    !validDepthValues ||
                    (!target.StencilValues.empty() &&
                     target.StencilValues.size() != expectedPixels) ||
                    totalBytes > kMaximumPicaColorTargetBytes ||
                    !identities
                         .insert({target.RenderTargetNamespace,
                                  target.ColorPhysicalAddress,
                                  target.DepthPhysicalAddress,
                                  target.FramebufferWidth,
                                  target.FramebufferHeight,
                                  target.FramebufferColorFormat,
                                  target.FramebufferDepthFormat,
                                  target.RenderScalePermille})
                         .second) {
                    SetError(error,
                             "savestate native PICA color target is invalid");
                    return false;
                }
                restoredRuntime.PicaColorTargets.push_back(
                    std::move(target));
            }
        }
        const auto encodedPicaPresentationState =
            encodedRuntime.find("native_pica_presentation_state");
        if (encodedPicaPresentationState != encodedRuntime.end()) {
            restoredRuntime.PicaPresentationStateAvailable =
                encodedPicaPresentationState->value("available", false);
            const auto& images =
                encodedPicaPresentationState->at("display_images");
            if (!images.is_array() ||
                images.size() > kMaximumPicaDisplayImageCount) {
                SetError(error,
                         "savestate native PICA display image list is invalid");
                return false;
            }
            std::set<std::tuple<uint64_t, uint32_t, uint32_t, uint16_t,
                                uint16_t, uint8_t, uint8_t, uint16_t>>
                targetIdentities;
            for (const auto& target : restoredRuntime.PicaColorTargets) {
                targetIdentities.insert(
                    {target.RenderTargetNamespace,
                     target.ColorPhysicalAddress,
                     target.DepthPhysicalAddress,
                     target.FramebufferWidth,
                     target.FramebufferHeight,
                     target.FramebufferColorFormat,
                     target.FramebufferDepthFormat,
                     target.RenderScalePermille});
            }
            uint64_t totalBytes = 0U;
            std::set<std::pair<uint64_t, uint32_t>> identities;
            for (const auto& encoded : images) {
                Sm3dl::Renderer::PicaDisplayImageColorSnapshot image;
                image.RenderTargetNamespace = encoded.at(
                    "render_target_namespace").get<uint64_t>();
                image.OutputPhysicalAddress = encoded.at(
                    "output_physical_address").get<uint32_t>();
                image.ImageWidth =
                    encoded.at("image_width").get<uint32_t>();
                image.ImageHeight =
                    encoded.at("image_height").get<uint32_t>();
                image.Initialized =
                    encoded.at("initialized").get<bool>();
                image.SceneEffectsResolved =
                    encoded.value("scene_effects_resolved", false);
                const auto& color = encoded.at("color_rgba8");
                if (!color.is_binary()) {
                    SetError(error,
                             "savestate native PICA display payload is invalid");
                    return false;
                }
                image.ColorRgba8.assign(color.get_binary().begin(),
                                        color.get_binary().end());
                image.HasDepthTarget =
                    encoded.at("has_depth_target").get<bool>();
                image.DepthTargetNamespace = encoded.at(
                    "depth_target_namespace").get<uint64_t>();
                image.DepthTargetColorPhysicalAddress = encoded.at(
                    "depth_target_color_physical_address").get<uint32_t>();
                image.DepthTargetDepthPhysicalAddress = encoded.at(
                    "depth_target_depth_physical_address").get<uint32_t>();
                image.DepthTargetFramebufferWidth = encoded.at(
                    "depth_target_framebuffer_width").get<uint16_t>();
                image.DepthTargetFramebufferHeight = encoded.at(
                    "depth_target_framebuffer_height").get<uint16_t>();
                image.DepthTargetFramebufferColorFormat = encoded.at(
                    "depth_target_framebuffer_color_format").get<uint8_t>();
                image.DepthTargetFramebufferDepthFormat = encoded.at(
                    "depth_target_framebuffer_depth_format").get<uint8_t>();
                image.DepthTargetRenderScalePermille = encoded.at(
                    "depth_target_render_scale_permille").get<uint16_t>();
                const uint64_t expectedBytes =
                    static_cast<uint64_t>(image.ImageWidth) *
                    image.ImageHeight * 4U;
                totalBytes += image.ColorRgba8.size();
                const bool validDepthTarget =
                    !image.HasDepthTarget ||
                    targetIdentities.contains(
                        {image.DepthTargetNamespace,
                         image.DepthTargetColorPhysicalAddress,
                         image.DepthTargetDepthPhysicalAddress,
                         image.DepthTargetFramebufferWidth,
                         image.DepthTargetFramebufferHeight,
                         image.DepthTargetFramebufferColorFormat,
                         image.DepthTargetFramebufferDepthFormat,
                         image.DepthTargetRenderScalePermille});
                if (image.OutputPhysicalAddress == 0U ||
                    image.ImageWidth == 0U || image.ImageHeight == 0U ||
                    (image.Initialized
                         ? expectedBytes != image.ColorRgba8.size()
                         : !image.ColorRgba8.empty()) ||
                    totalBytes > kMaximumPicaDisplayImageBytes ||
                    !validDepthTarget ||
                    !identities
                         .insert({image.RenderTargetNamespace,
                                  image.OutputPhysicalAddress})
                         .second) {
                    SetError(error,
                             "savestate native PICA display image is invalid");
                    return false;
                }
                restoredRuntime.PicaPresentationState.DisplayImages.push_back(
                    std::move(image));
            }
            const auto& encodedLast =
                encodedPicaPresentationState->at(
                    "last_presented_transfer");
            if (encodedLast.value("available", false)) {
                Sm3dl::Renderer::PicaDisplayTransferView transfer;
                transfer.CompletionId =
                    encodedLast.at("completion_id").get<uint64_t>();
                transfer.RenderTargetNamespace = encodedLast.at(
                    "render_target_namespace").get<uint64_t>();
                transfer.InputPhysicalAddress = encodedLast.at(
                    "input_physical_address").get<uint32_t>();
                transfer.OutputPhysicalAddress = encodedLast.at(
                    "output_physical_address").get<uint32_t>();
                transfer.InputWidth =
                    encodedLast.at("input_width").get<uint16_t>();
                transfer.InputHeight =
                    encodedLast.at("input_height").get<uint16_t>();
                transfer.OutputWidth =
                    encodedLast.at("output_width").get<uint16_t>();
                transfer.OutputHeight =
                    encodedLast.at("output_height").get<uint16_t>();
                transfer.Flags = encodedLast.at("flags").get<uint32_t>();
                transfer.Present = encodedLast.at("present").get<bool>();
                const uint8_t presentationMode = encodedLast.at(
                    "presentation_mode").get<uint8_t>();
                transfer.PresentationMode = static_cast<
                    Sm3dl::Renderer::PicaPresentationMode>(
                        presentationMode);
                const auto display = std::find_if(
                    restoredRuntime.PicaPresentationState
                        .DisplayImages.begin(),
                    restoredRuntime.PicaPresentationState
                        .DisplayImages.end(),
                    [&](const auto& image) {
                        return image.RenderTargetNamespace ==
                                   transfer.RenderTargetNamespace &&
                               image.OutputPhysicalAddress ==
                                   transfer.OutputPhysicalAddress &&
                               image.Initialized;
                    });
                if (transfer.CompletionId == 0U ||
                    transfer.InputPhysicalAddress == 0U ||
                    transfer.OutputPhysicalAddress == 0U ||
                    transfer.InputWidth == 0U ||
                    transfer.InputHeight == 0U ||
                    transfer.OutputWidth == 0U ||
                    transfer.OutputHeight == 0U ||
                    presentationMode > 1U ||
                    display == restoredRuntime.PicaPresentationState
                                   .DisplayImages.end()) {
                    SetError(error,
                             "savestate native PICA last presentation is invalid");
                    return false;
                }
                restoredRuntime.PicaPresentationState
                    .LastPresentedTransfer = transfer;
            }
        }
        if (restoredRuntime.RefreshTickRemainder >= 60U ||
            restoredRuntime.ProcessRunKind > 3U ||
            restoredRuntime.TopScreenTemporalState
                    .PauseRouteTransitionPhase > 2U ||
            restoredRuntime.TopScreenTemporalState
                    .AotPauseRouteTransitionPhase > 2U ||
            !std::isfinite(
                restoredRuntime.GameplayClock.PreviousLogicalFrame) ||
            !std::isfinite(
                restoredRuntime.GameplayClock.CurrentLogicalFrame) ||
            restoredRuntime.GameplayClock.PreviousLogicalFrame < 0.0 ||
            restoredRuntime.GameplayClock.CurrentLogicalFrame <
                restoredRuntime.GameplayClock.PreviousLogicalFrame ||
            !std::isfinite(
                restoredRuntime.PresentationScheduler.GuestRefreshPhase) ||
            !std::isfinite(
                restoredRuntime.PresentationScheduler.VisualSamplePhase)) {
            SetError(error, "savestate runtime clock state is invalid");
            return false;
        }
        return true;
}

bool LoadNativeA32StateStreaming(
    std::ifstream& input,
    const StateContainerHeader& header,
    uint64_t fileBytes,
    std::chrono::steady_clock::time_point ioStarted,
    const NativeA32SavestateCompatibility& compatibility,
    NativeA32SavestateRuntimeState& runtime,
    NativeA32Process& process,
    NativeA32CtrHostServices& host,
    Sm3dlNativePicaFrontend& picaFrontend,
    Sm3dlNativePicaSubmissionQueue& submissionQueue,
    NativeA32DspHle& dspHle,
    NativeA32SavestateIoResult* result,
    std::string* error,
    const NativeA32SavestateLoadHooks* hooks) {
    // Pass 1 (Verify & Validate - ZERO live mutation, ~1.5 MiB extra RAM).
    const double ioSeconds = SecondsSince(ioStarted);
    const auto decodeStarted = std::chrono::steady_clock::now();
    UniqueZstdDCtx dctx(ZSTD_createDCtx());
    if (!dctx) {
        SetError(error, "could not allocate savestate decompression context");
        return false;
    }
    std::vector<uint8_t> inStorage(kStreamingChunkBytes);
    std::vector<uint8_t> outStorage(kStreamingChunkBytes);
    std::array<uint8_t, sizeof(uint32_t)> metaLenBuf{};
    size_t metaLenFilled = 0U;
    uint32_t metadataByteSize = 0U;
    std::vector<uint8_t> metadataBytes;
    uint64_t runningChecksum = kFnv1a64OffsetBasis;
    uint64_t totalDecompressed = 0U;

    const bool pass1Ok = StreamDecompressZstdFrame(
        input, header.PayloadSize, header.UncompressedSize, dctx.get(),
        inStorage, outStorage, &totalDecompressed, &runningChecksum,
        [&](std::span<const uint8_t> chunk) -> bool {
            size_t pos = 0U;
            if (metaLenFilled < metaLenBuf.size()) {
                const size_t take = std::min(
                    metaLenBuf.size() - metaLenFilled, chunk.size());
                std::memcpy(metaLenBuf.data() + metaLenFilled, chunk.data(),
                            take);
                metaLenFilled += take;
                pos += take;
                if (metaLenFilled == metaLenBuf.size()) {
                    if (!ReadLittleEndian(metaLenBuf, 0U, metadataByteSize) ||
                        metadataByteSize == 0U ||
                        metadataByteSize > kMaximumStreamingMetadataBytes ||
                        sizeof(uint32_t) +
                                static_cast<uint64_t>(metadataByteSize) >
                            header.UncompressedSize) {
                        SetError(error, "savestate metadata size is invalid");
                        return false;
                    }
                    metadataBytes.reserve(metadataByteSize);
                }
            }
            if (metadataBytes.size() < metadataByteSize && pos < chunk.size()) {
                const size_t remainingMeta =
                    metadataByteSize - metadataBytes.size();
                const size_t take = std::min(remainingMeta, chunk.size() - pos);
                metadataBytes.insert(metadataBytes.end(), chunk.data() + pos,
                                     chunk.data() + pos + take);
            }
            // Region bytes are intentionally discarded during Pass 1 while
            // runningChecksum and totalDecompressed verify full integrity.
            return true;
        },
        error);
    if (!pass1Ok) {
        return false;
    }
    if (totalDecompressed != header.UncompressedSize) {
        SetError(error, "savestate decompressed payload size does not match");
        return false;
    }
    if (runningChecksum != header.Checksum) {
        SetError(error, "savestate payload checksum does not match");
        return false;
    }
    if (metaLenFilled != metaLenBuf.size() ||
        metadataBytes.size() != metadataByteSize) {
        SetError(error, "savestate metadata payload is incomplete");
        return false;
    }

    HangWatch::Advance();
    nlohmann::json document = nlohmann::json::from_msgpack(metadataBytes);
    std::vector<uint8_t>{}.swap(metadataBytes);
    if (!document.is_object() ||
        document.value("format", std::string{}) !=
            "sm3dl_native_a32_savestate_v1") {
        SetError(error, "savestate document format is not supported");
        return false;
    }
    if (!CompatibilityMatches(document.at("compatibility"), compatibility,
                              error)) {
        return false;
    }
    NativeA32SavestateRuntimeState restoredRuntime;
    if (!DecodeAndValidateSavestateRuntime(document, compatibility,
                                           restoredRuntime, error)) {
        return false;
    }
    if (!ValidateSavestateSubsystemSections(document, error)) {
        return false;
    }
    if (!document.contains("process") || !document.at("process").is_object() ||
        !document.at("process").contains("memory")) {
        SetError(error, "native A32 process state format is invalid");
        return false;
    }
    std::vector<NativeA32MemoryRegionMeta> memoryRegions;
    uint64_t writeGeneration = 0U;
    if (!NativeA32Memory::ValidateMetadata(
            document.at("process").at("memory"), &memoryRegions,
            &writeGeneration, error) ||
        !NativeA32Process::ValidateMetadataWithoutMemory(
            document.at("process"), memoryRegions, error)) {
        return false;
    }
    uint64_t expectedStreamBytes =
        sizeof(uint32_t) + static_cast<uint64_t>(metadataByteSize);
    for (const auto& region : memoryRegions) {
        if (region.Size >
            std::numeric_limits<uint64_t>::max() - expectedStreamBytes) {
            SetError(error, "savestate memory region sizes overflow stream");
            return false;
        }
        expectedStreamBytes += region.Size;
    }
    if (expectedStreamBytes != header.UncompressedSize) {
        SetError(error,
                 "savestate stream size does not match memory region metadata");
        return false;
    }
    if (!host.ValidateSavestateCompatibility(document.at("ctr_host"), error)) {
        return false;
    }
    const double decodeSeconds = SecondsSince(decodeStarted);

    // Pass 2 (Commit - ~1.5 MiB extra RAM, zero full-RAM duplicate).
    if (hooks != nullptr && hooks->BeforeRestore) {
        HangWatch::Advance();
        if (!hooks->BeforeRestore(restoredRuntime, error)) {
            return false;
        }
    }

    const auto restoreStarted = std::chrono::steady_clock::now();
    HangWatch::Advance();
    const auto rollbackHost = host.CaptureState();
    const auto rollbackFrontend = picaFrontend.CaptureState();
    const auto rollbackSubmission = submissionQueue.CaptureState();
    const auto rollbackDsp = dspHle.CaptureState(/*binaryCurrentBuffer=*/true);
    if (!picaFrontend.RestoreState(document.at("pica_frontend"), error)) {
        std::string ignored;
        picaFrontend.RestoreState(rollbackFrontend, &ignored);
        return false;
    }
    document.erase("pica_frontend");
    if (!dspHle.RestoreState(document.at("dsp_hle"), error)) {
        std::string ignored;
        picaFrontend.RestoreState(rollbackFrontend, &ignored);
        dspHle.RestoreState(rollbackDsp, &ignored);
        return false;
    }
    document.erase("dsp_hle");
    HangWatch::Advance();

    const auto rollbackSubsystems = [&]() {
        std::string ignored;
        picaFrontend.RestoreState(rollbackFrontend, &ignored);
        dspHle.RestoreState(rollbackDsp, &ignored);
    };

    if (!process.Memory().PrepareInPlaceRestore(memoryRegions, error)) {
        rollbackSubsystems();
        return false;
    }

    input.clear();
    input.seekg(static_cast<std::streamoff>(kStateHeaderSize), std::ios::beg);
    if (!input) {
        SetError(error, "could not rewind savestate file for streaming restore");
        rollbackSubsystems();
        return false;
    }
    if (const size_t resetErr =
            ZSTD_DCtx_reset(dctx.get(), ZSTD_reset_session_only);
        ZSTD_isError(resetErr) != 0U) {
        SetError(error, std::string("savestate decompression reset failed: ") +
                            ZSTD_getErrorName(resetErr));
        rollbackSubsystems();
        return false;
    }

    uint64_t skipRemaining =
        sizeof(uint32_t) + static_cast<uint64_t>(metadataByteSize);
    size_t regionIndex = 0U;
    size_t regionOffset = 0U;
    uint64_t pass2Checksum = kFnv1a64OffsetBasis;
    uint64_t pass2Decompressed = 0U;
    const bool pass2Ok = StreamDecompressZstdFrame(
        input, header.PayloadSize, header.UncompressedSize, dctx.get(),
        inStorage, outStorage, &pass2Decompressed, &pass2Checksum,
        [&](std::span<const uint8_t> chunk) -> bool {
            size_t pos = 0U;
            if (skipRemaining > 0U) {
                const size_t toSkip = static_cast<size_t>(
                    std::min<uint64_t>(skipRemaining, chunk.size()));
                skipRemaining -= toSkip;
                pos += toSkip;
            }
            while (pos < chunk.size()) {
                while (regionIndex < memoryRegions.size() &&
                       regionOffset == memoryRegions[regionIndex].Size) {
                    ++regionIndex;
                    regionOffset = 0U;
                }
                if (regionIndex >= memoryRegions.size()) {
                    SetError(error,
                             "savestate stream exceeded expected memory regions");
                    return false;
                }
                const size_t regionRemaining =
                    memoryRegions[regionIndex].Size - regionOffset;
                const size_t toCopy =
                    std::min(chunk.size() - pos, regionRemaining);
                if (!process.Memory().WriteInPlaceRestoreSlice(
                        regionIndex, regionOffset, chunk.subspan(pos, toCopy),
                        error)) {
                    return false;
                }
                regionOffset += toCopy;
                pos += toCopy;
            }
            return true;
        },
        error);
    input.close();
    std::vector<uint8_t>{}.swap(inStorage);
    std::vector<uint8_t>{}.swap(outStorage);
    dctx.reset();
    if (!pass2Ok) {
        rollbackSubsystems();
        return false;
    }
    while (regionIndex < memoryRegions.size() &&
           regionOffset == memoryRegions[regionIndex].Size) {
        ++regionIndex;
        regionOffset = 0U;
    }
    if (skipRemaining != 0U || regionIndex != memoryRegions.size() ||
        regionOffset != 0U || pass2Decompressed != header.UncompressedSize ||
        pass2Checksum != header.Checksum) {
        SetError(error, "savestate stream changed during streaming restore");
        rollbackSubsystems();
        return false;
    }

    HangWatch::Advance();
    if (!process.Memory().FinishInPlaceRestore(writeGeneration, error) ||
        !process.RestoreStateWithoutMemory(document.at("process"), error)) {
        rollbackSubsystems();
        return false;
    }
    document.erase("process");
    HangWatch::Advance();
    if (!host.RestoreState(document.at("ctr_host"), process, error)) {
        std::string ignored;
        host.RestoreState(rollbackHost, process, &ignored);
        rollbackSubsystems();
        return false;
    }
    document.erase("ctr_host");
    HangWatch::Advance();
    // Restore submissionQueue AFTER process memory regions are mapped so
    // ObservePhysicalWriteSpan() can arm write observation on restored linear
    // heap spans (e.g. cold-boot --load-state or title-screen quick-load).
    if (!submissionQueue.RestoreState(document.at("pica_submission"), error)) {
        std::string ignored;
        host.RestoreState(rollbackHost, process, &ignored);
        submissionQueue.RestoreState(rollbackSubmission, &ignored);
        rollbackSubsystems();
        return false;
    }
    document = nlohmann::json();
    HangWatch::Advance();
    if (hooks != nullptr && hooks->AfterRestore &&
        !hooks->AfterRestore(restoredRuntime, error)) {
        return false;
    }
    runtime = std::move(restoredRuntime);
    HangWatch::Advance();
    if (result != nullptr) {
        result->PayloadBytes = header.UncompressedSize;
        result->FileBytes = fileBytes;
        result->IoSeconds = ioSeconds;
        result->DecodeSeconds = decodeSeconds;
        result->RestoreSeconds = SecondsSince(restoreStarted);
    }
    return true;
}

bool LoadNativeA32StateFastStreaming(
    SavestateByteSource& source,
    const StateContainerHeader& header,
    uint64_t fileBytes,
    bool hotCacheHit,
    std::chrono::steady_clock::time_point ioStarted,
    const NativeA32SavestateCompatibility& compatibility,
    NativeA32SavestateRuntimeState& runtime,
    NativeA32Process& process,
    NativeA32CtrHostServices& host,
    Sm3dlNativePicaFrontend& picaFrontend,
    Sm3dlNativePicaSubmissionQueue& submissionQueue,
    NativeA32DspHle& dspHle,
    NativeA32SavestateIoResult* result,
    std::string* error,
    const NativeA32SavestateLoadHooks* hooks) {
    // Pass 1: Read & decompress ONLY the tiny Frame 1 metadata (~2-5 ms) to
    // validate compatibility, runtime state, savedata snapshot, subsystems,
    // memory layout, and any omitted read-only region hashes BEFORE touching
    // live guest memory or invoking BeforeRestore.
    const double ioSeconds = SecondsSince(ioStarted);
    const auto decodeStarted = std::chrono::steady_clock::now();
    UniqueZstdDCtx dctx(ZSTD_createDCtx());
    if (!dctx) {
        SetError(error, "could not allocate savestate decompression context");
        return false;
    }
    std::vector<uint8_t> inStorage(kStreamingChunkBytes);
    std::vector<uint8_t> outStorage(kStreamingChunkBytes);
    std::vector<uint8_t> metadataBytes;
    metadataBytes.reserve(static_cast<size_t>(header.MetaRawSize));
    uint64_t metaDecompressed = 0U;
    const bool metaOk = StreamDecompressZstdFrameFromSource(
        source, header.MetaCompSize, header.MetaRawSize, dctx.get(), inStorage,
        outStorage, &metaDecompressed, /*runningChecksum=*/nullptr,
        [&](std::span<const uint8_t> chunk) -> bool {
            metadataBytes.insert(metadataBytes.end(), chunk.begin(),
                                 chunk.end());
            return true;
        },
        error);
    if (!metaOk) {
        return false;
    }
    if (metaDecompressed != header.MetaRawSize) {
        SetError(error, "savestate metadata decompressed size does not match");
        return false;
    }

    HangWatch::Advance();
    nlohmann::json document = nlohmann::json::from_msgpack(metadataBytes);
    std::vector<uint8_t>{}.swap(metadataBytes);
    if (!document.is_object() ||
        document.value("format", std::string{}) !=
            "sm3dl_native_a32_savestate_v1") {
        SetError(error, "savestate document format is not supported");
        return false;
    }
    if (!CompatibilityMatches(document.at("compatibility"), compatibility,
                              error)) {
        return false;
    }
    NativeA32SavestateRuntimeState restoredRuntime;
    if (!DecodeAndValidateSavestateRuntime(document, compatibility,
                                           restoredRuntime, error)) {
        return false;
    }
    if (!ValidateSavestateSubsystemSections(document, error)) {
        return false;
    }
    if (!document.contains("process") || !document.at("process").is_object() ||
        !document.at("process").contains("memory")) {
        SetError(error, "native A32 process state format is invalid");
        return false;
    }
    std::vector<NativeA32MemoryRegionMeta> memoryRegions;
    uint64_t writeGeneration = 0U;
    if (!NativeA32Memory::ValidateMetadata(
            document.at("process").at("memory"), &memoryRegions,
            &writeGeneration, error) ||
        !NativeA32Process::ValidateMetadataWithoutMemory(
            document.at("process"), memoryRegions, error)) {
        return false;
    }
    uint64_t expectedRamBytes = 0U;
    for (const auto& region : memoryRegions) {
        if (region.Size > kMaximumStatePayloadBytes - expectedRamBytes) {
            SetError(error, "savestate memory region sizes overflow stream");
            return false;
        }
        expectedRamBytes += region.Size;
    }
    if (memoryRegions.size() != header.RamRegionCount ||
        expectedRamBytes != header.TotalRawRamBytes) {
        SetError(error,
                 "savestate header does not match memory region metadata");
        return false;
    }
    std::vector<uint8_t> omittedReadOnly;
    std::vector<uint64_t> readOnlyHashes;
    if (!ParseV4ReadOnlyRegionMetadata(
            document.at("process").at("memory"), header, memoryRegions,
            omittedReadOnly, readOnlyHashes, error)) {
        return false;
    }
    if (!VerifyOmittedReadOnlyRegions(process.Memory(), memoryRegions,
                                      omittedReadOnly, readOnlyHashes, error)) {
        return false;
    }
    if (!host.ValidateSavestateCompatibility(document.at("ctr_host"), error)) {
        return false;
    }
    const double decodeSeconds = SecondsSince(decodeStarted);

    // Pass 2: Restore independent subsystems (PICA frontend and DSP HLE)
    // before invoking BeforeRestore or touching live guest RAM so any
    // frontend/DSP incompatibility rolls back cleanly without corrupting
    // process.Memory() or on-disk savedata.
    const auto restoreStarted = std::chrono::steady_clock::now();
    HangWatch::Advance();
    const auto rollbackFrontend = picaFrontend.CaptureState();
    const auto rollbackDsp = dspHle.CaptureState(/*binaryCurrentBuffer=*/true);
    if (!picaFrontend.RestoreState(document.at("pica_frontend"), error)) {
        std::string ignored;
        picaFrontend.RestoreState(rollbackFrontend, &ignored);
        return false;
    }
    document.erase("pica_frontend");
    if (!dspHle.RestoreState(document.at("dsp_hle"), error)) {
        std::string ignored;
        picaFrontend.RestoreState(rollbackFrontend, &ignored);
        dspHle.RestoreState(rollbackDsp, &ignored);
        return false;
    }
    document.erase("dsp_hle");
    HangWatch::Advance();

    const auto rollbackSubsystems = [&]() {
        std::string ignored;
        picaFrontend.RestoreState(rollbackFrontend, &ignored);
        dspHle.RestoreState(rollbackDsp, &ignored);
    };

    if (hooks != nullptr && hooks->BeforeRestore) {
        HangWatch::Advance();
        if (!hooks->BeforeRestore(restoredRuntime, error)) {
            rollbackSubsystems();
            return false;
        }
    }

    if (!process.Memory().PrepareInPlaceRestore(memoryRegions, error)) {
        rollbackSubsystems();
        return false;
    }
    if (const size_t resetErr =
            ZSTD_DCtx_reset(dctx.get(), ZSTD_reset_session_only);
        ZSTD_isError(resetErr) != 0U) {
        SetError(error, std::string("savestate decompression reset failed: ") +
                            ZSTD_getErrorName(resetErr));
        rollbackSubsystems();
        return false;
    }

    const bool ramOk = DecodeSparseRamStreamV4(
        source, header, memoryRegions, omittedReadOnly, dctx.get(), inStorage,
        outStorage,
        [&](size_t regionIdx, size_t offset, size_t byteCount,
            std::string* err) -> bool {
            return process.Memory().ZeroInPlaceRestoreSlice(regionIdx, offset,
                                                            byteCount, err);
        },
        [&](size_t regionIdx, size_t offset, std::span<const uint8_t> data,
            std::string* err) -> bool {
            return process.Memory().WriteInPlaceRestoreSlice(regionIdx, offset,
                                                             data, err);
        },
        error);
    std::vector<uint8_t>{}.swap(inStorage);
    std::vector<uint8_t>{}.swap(outStorage);
    dctx.reset();
    if (!ramOk) {
        rollbackSubsystems();
        return false;
    }

    HangWatch::Advance();
    if (!process.Memory().FinishInPlaceRestore(writeGeneration, error) ||
        !process.RestoreStateWithoutMemory(document.at("process"), error)) {
        rollbackSubsystems();
        return false;
    }
    document.erase("process");
    HangWatch::Advance();
    if (!host.RestoreState(document.at("ctr_host"), process, error)) {
        rollbackSubsystems();
        return false;
    }
    document.erase("ctr_host");
    HangWatch::Advance();
    if (!submissionQueue.RestoreState(document.at("pica_submission"), error)) {
        rollbackSubsystems();
        return false;
    }
    document = nlohmann::json();
    HangWatch::Advance();
    if (hooks != nullptr && hooks->AfterRestore &&
        !hooks->AfterRestore(restoredRuntime, error)) {
        rollbackSubsystems();
        return false;
    }
    runtime = std::move(restoredRuntime);
    HangWatch::Advance();
    if (result != nullptr) {
        result->PayloadBytes = header.MetaRawSize + header.TotalRawRamBytes;
        result->FileBytes = fileBytes;
        result->IoSeconds = ioSeconds;
        result->DecodeSeconds = decodeSeconds;
        result->RestoreSeconds = SecondsSince(restoreStarted);
        result->HotCacheHit = hotCacheHit;
    }
    return true;
}

bool LoadNativeA32StateFromRawSnapshot(
    const CapturedV4SavestateSnapshot& snapshot,
    uint64_t fileBytes,
    std::chrono::steady_clock::time_point ioStarted,
    const NativeA32SavestateCompatibility& compatibility,
    NativeA32SavestateRuntimeState& runtime,
    NativeA32Process& process,
    NativeA32CtrHostServices& host,
    Sm3dlNativePicaFrontend& picaFrontend,
    Sm3dlNativePicaSubmissionQueue& submissionQueue,
    NativeA32DspHle& dspHle,
    NativeA32SavestateIoResult* result,
    std::string* error,
    const NativeA32SavestateLoadHooks* hooks) {
    const double ioSeconds = SecondsSince(ioStarted);
    const auto decodeStarted = std::chrono::steady_clock::now();

    nlohmann::json parsedDocument;
    const nlohmann::json* docPtr = nullptr;
    if (!snapshot.DeferredDocument.is_null()) {
        docPtr = &snapshot.DeferredDocument;
    } else if (!snapshot.MetaBytes.empty()) {
        parsedDocument = nlohmann::json::from_msgpack(snapshot.MetaBytes);
        docPtr = &parsedDocument;
    } else {
        SetError(error, "cached savestate snapshot metadata is empty");
        return false;
    }
    const nlohmann::json& document = *docPtr;
    if (!document.is_object() ||
        document.value("format", std::string{}) !=
            "sm3dl_native_a32_savestate_v1") {
        SetError(error, "savestate document format is not supported");
        return false;
    }
    if (!CompatibilityMatches(document.at("compatibility"), compatibility,
                              error)) {
        return false;
    }
    NativeA32SavestateRuntimeState restoredRuntime;
    if (!DecodeAndValidateSavestateRuntime(document, compatibility,
                                           restoredRuntime, error)) {
        return false;
    }
    if (!ValidateSavestateSubsystemSections(document, error)) {
        return false;
    }
    if (!document.contains("process") || !document.at("process").is_object() ||
        !document.at("process").contains("memory")) {
        SetError(error, "native A32 process state format is invalid");
        return false;
    }
    std::vector<NativeA32MemoryRegionMeta> memoryRegions;
    uint64_t writeGeneration = 0U;
    if (!NativeA32Memory::ValidateMetadata(
            document.at("process").at("memory"), &memoryRegions,
            &writeGeneration, error) ||
        !NativeA32Process::ValidateMetadataWithoutMemory(
            document.at("process"), memoryRegions, error)) {
        return false;
    }
    uint64_t expectedRamBytes = 0U;
    for (const auto& region : memoryRegions) {
        if (region.Size > kMaximumStatePayloadBytes - expectedRamBytes) {
            SetError(error, "savestate memory region sizes overflow stream");
            return false;
        }
        expectedRamBytes += region.Size;
    }
    if (memoryRegions.size() != snapshot.RamRegionCount ||
        memoryRegions.size() != snapshot.Regions.size() ||
        expectedRamBytes != snapshot.TotalRawRamBytes) {
        SetError(error,
                 "cached savestate does not match memory region metadata");
        return false;
    }
    std::vector<uint8_t> omittedReadOnly(memoryRegions.size(), 0U);
    std::vector<uint64_t> readOnlyHashes(memoryRegions.size(), 0U);
    for (size_t i = 0U; i < snapshot.Regions.size(); ++i) {
        if (snapshot.Regions[i].RegionSize != memoryRegions[i].Size) {
            SetError(error, "cached savestate region size mismatch");
            return false;
        }
        if (snapshot.Regions[i].ReadOnlyOmitted) {
            omittedReadOnly[i] = 1U;
            readOnlyHashes[i] = snapshot.Regions[i].RegionHash64;
        }
    }
    if (!VerifyOmittedReadOnlyRegions(process.Memory(), memoryRegions,
                                      omittedReadOnly, readOnlyHashes, error)) {
        return false;
    }
    if (!host.ValidateSavestateCompatibility(document.at("ctr_host"), error)) {
        return false;
    }
    const double decodeSeconds = SecondsSince(decodeStarted);

    // Restore independent subsystems (PICA frontend and DSP HLE) before
    // invoking BeforeRestore or touching live guest RAM so any frontend/DSP
    // incompatibility rolls back cleanly without corrupting process.Memory()
    // or on-disk savedata.
    const auto restoreStarted = std::chrono::steady_clock::now();
    HangWatch::Advance();
    const auto rollbackFrontend = picaFrontend.CaptureState();
    const auto rollbackDsp = dspHle.CaptureState(/*binaryCurrentBuffer=*/true);
    if (!picaFrontend.RestoreState(document.at("pica_frontend"), error)) {
        std::string ignored;
        picaFrontend.RestoreState(rollbackFrontend, &ignored);
        return false;
    }
    if (!dspHle.RestoreState(document.at("dsp_hle"), error)) {
        std::string ignored;
        picaFrontend.RestoreState(rollbackFrontend, &ignored);
        dspHle.RestoreState(rollbackDsp, &ignored);
        return false;
    }
    HangWatch::Advance();

    const auto rollbackSubsystems = [&]() {
        std::string ignored;
        picaFrontend.RestoreState(rollbackFrontend, &ignored);
        dspHle.RestoreState(rollbackDsp, &ignored);
    };

    if (hooks != nullptr && hooks->BeforeRestore) {
        HangWatch::Advance();
        if (!hooks->BeforeRestore(restoredRuntime, error)) {
            rollbackSubsystems();
            return false;
        }
    }

    if (!process.Memory().PrepareInPlaceRestore(memoryRegions, error)) {
        rollbackSubsystems();
        return false;
    }
    const size_t pageSize = kStateV4PageSize;
    for (size_t r = 0U; r < snapshot.Regions.size(); ++r) {
        const auto& regSnap = snapshot.Regions[r];
        if (regSnap.ReadOnlyOmitted || regSnap.RegionSize == 0U) {
            continue;
        }
        if (regSnap.RawUnpacked) {
            if (regSnap.NonZeroPageBytes.size() != regSnap.RegionSize) {
                SetError(error, "cached savestate raw region size mismatch");
                rollbackSubsystems();
                return false;
            }
            if (!process.Memory().WriteInPlaceRestoreSlice(
                    r, 0U,
                    std::span<const uint8_t>(regSnap.NonZeroPageBytes.data(),
                                             regSnap.RegionSize),
                    error)) {
                rollbackSubsystems();
                return false;
            }
            continue;
        }
        const size_t pageCount = ((regSnap.RegionSize - 1U) / pageSize) + 1U;
        const size_t expectedBitsetBytes = (pageCount + 7U) / 8U;
        if (regSnap.Bitset.size() != expectedBitsetBytes) {
            SetError(error, "cached savestate bitset size mismatch");
            rollbackSubsystems();
            return false;
        }
        const size_t totalPackedBytes = regSnap.PackedTotalBytes();
        const size_t segCount = regSnap.PackedSegmentCount;
        size_t segIndex = 0U;
        size_t segOffset = 0U;
        size_t srcCursor = 0U;
        size_t p = 0U;
        while (p < pageCount) {
            const bool isNonZero =
                (regSnap.Bitset[p >> 3U] &
                 static_cast<uint8_t>(1U << (p & 7U))) != 0U;
            const size_t runStartPage = p;
            size_t runBytes = 0U;
            while (p < pageCount) {
                const bool bit =
                    (regSnap.Bitset[p >> 3U] &
                     static_cast<uint8_t>(1U << (p & 7U))) != 0U;
                if (bit != isNonZero) {
                    break;
                }
                const size_t pageStart = p * pageSize;
                runBytes += std::min(pageSize, regSnap.RegionSize - pageStart);
                ++p;
            }
            const size_t regionOffset = runStartPage * pageSize;
            if (!isNonZero) {
                if (!process.Memory().ZeroInPlaceRestoreSlice(
                        r, regionOffset, runBytes, error)) {
                    rollbackSubsystems();
                    return false;
                }
            } else {
                if (runBytes > totalPackedBytes - srcCursor) {
                    SetError(error, "cached savestate page data truncated");
                    rollbackSubsystems();
                    return false;
                }
                if (segCount == 0U) {
                    if (!process.Memory().WriteInPlaceRestoreSlice(
                            r, regionOffset,
                            std::span<const uint8_t>(
                                regSnap.NonZeroPageBytes.data() + srcCursor,
                                runBytes),
                            error)) {
                        rollbackSubsystems();
                        return false;
                    }
                    srcCursor += runBytes;
                } else {
                    size_t remaining = runBytes;
                    size_t writeOffset = regionOffset;
                    while (remaining > 0U) {
                        while (segIndex < segCount &&
                               segOffset >= regSnap.PackedSegments[segIndex].Length) {
                            ++segIndex;
                            segOffset = 0U;
                        }
                        if (segIndex >= segCount) {
                            SetError(error, "cached savestate segmented page data truncated");
                            rollbackSubsystems();
                            return false;
                        }
                        const auto& seg = regSnap.PackedSegments[segIndex];
                        const size_t take = std::min(remaining, seg.Length - segOffset);
                        if (!process.Memory().WriteInPlaceRestoreSlice(
                                r, writeOffset,
                                std::span<const uint8_t>(
                                    regSnap.NonZeroPageBytes.data() + seg.Offset + segOffset,
                                    take),
                                error)) {
                            rollbackSubsystems();
                            return false;
                        }
                        segOffset += take;
                        writeOffset += take;
                        srcCursor += take;
                        remaining -= take;
                    }
                }
            }
        }
        if (srcCursor != totalPackedBytes) {
            SetError(error, "cached savestate page data length mismatch");
            rollbackSubsystems();
            return false;
        }
    }

    HangWatch::Advance();
    if (!process.Memory().FinishInPlaceRestore(writeGeneration, error) ||
        !process.RestoreStateWithoutMemory(document.at("process"), error)) {
        rollbackSubsystems();
        return false;
    }
    HangWatch::Advance();
    if (!host.RestoreState(document.at("ctr_host"), process, error)) {
        rollbackSubsystems();
        return false;
    }
    HangWatch::Advance();
    if (!submissionQueue.RestoreState(document.at("pica_submission"), error)) {
        rollbackSubsystems();
        return false;
    }
    HangWatch::Advance();
    if (hooks != nullptr && hooks->AfterRestore &&
        !hooks->AfterRestore(restoredRuntime, error)) {
        rollbackSubsystems();
        return false;
    }
    runtime = std::move(restoredRuntime);
    HangWatch::Advance();
    if (result != nullptr) {
        result->PayloadBytes = snapshot.MetaRawSize + snapshot.TotalRawRamBytes;
        result->FileBytes = fileBytes;
        result->IoSeconds = ioSeconds;
        result->DecodeSeconds = decodeSeconds;
        result->RestoreSeconds = SecondsSince(restoreStarted);
        result->HotCacheHit = true;
    }
    return true;
}

} // namespace

bool HasHotSavestateCache(const std::filesystem::path& path) noexcept {
    if (path.empty()) {
        return false;
    }
    if (GlobalHotRawSavestateCache().LookupPending(path) != nullptr) {
        return true;
    }
    if (GlobalHotRawSavestateCache().Lookup(path) != nullptr) {
        return true;
    }
    return GlobalHotSavestateCache().Lookup(path) != nullptr;
}

bool LoadNativeA32State(
    const std::filesystem::path& path,
    const NativeA32SavestateCompatibility& compatibility,
    NativeA32SavestateRuntimeState& runtime,
    NativeA32Process& process,
    NativeA32CtrHostServices& host,
    Sm3dlNativePicaFrontend& picaFrontend,
    Sm3dlNativePicaSubmissionQueue& submissionQueue,
    NativeA32DspHle& dspHle,
    NativeA32SavestateIoResult* result,
    std::string* error,
    const NativeA32SavestateLoadHooks* hooks) {
    const ScopedSwitchFastLoadBoost fastLoadBoost(true);
    std::shared_ptr<const CapturedV4SavestateSnapshot> pendingRawSnapshot =
        GlobalHotRawSavestateCache().LookupPending(path);
    if (!pendingRawSnapshot) {
        (void)JoinPendingAsyncSavestate();
    }
    // Always invalidate the auto-savestate incremental shadow mirror before
    // restoring guest RAM so the next auto-save never reuses pre-load pages.
    InvalidateAutoSavestateShadowMirror();
    // The rollback copies taken below must not hold a thread that waits for
    // a file read on the host worker.
    host.DrainParkedFileReads();
    try {
        if (result != nullptr) {
            *result = {};
        }
        if (!submissionQueue.IsQuiescent()) {
            SetError(error,
                     "savestate load requires a quiescent native PICA boundary");
            return false;
        }
        const auto ioStarted = std::chrono::steady_clock::now();
        HangWatch::Advance();
        if (pendingRawSnapshot) {
            return LoadNativeA32StateFromRawSnapshot(
                *pendingRawSnapshot, 0U, ioStarted, compatibility, runtime,
                process, host, picaFrontend, submissionQueue, dspHle, result,
                error, hooks);
        }
        uint64_t rawCachedFileBytes = 0U;
        if (auto rawSnapshot = GlobalHotRawSavestateCache().Lookup(
                path, &rawCachedFileBytes)) {
            return LoadNativeA32StateFromRawSnapshot(
                *rawSnapshot, rawCachedFileBytes, ioStarted, compatibility,
                runtime, process, host, picaFrontend, submissionQueue, dspHle,
                result, error, hooks);
        }
        if (auto cachedBytes = GlobalHotSavestateCache().Lookup(path)) {
            StateContainerHeader cachedHeader;
            if (ParseStateHeaderV4(*cachedBytes, cachedBytes->size(),
                                   cachedHeader, nullptr)) {
                SavestateByteSource memSource{
                    std::span<const uint8_t>(*cachedBytes),
                    kStateV4HeaderSize,
                    nullptr,
                };
                return LoadNativeA32StateFastStreaming(
                    memSource, cachedHeader, cachedBytes->size(),
                    /*hotCacheHit=*/true, ioStarted, compatibility, runtime,
                    process, host, picaFrontend, submissionQueue, dspHle,
                    result, error, hooks);
            }
        }
        std::vector<char> fileIoBuffer(kSavestateIoBufferBytes);
        std::ifstream headerInput;
        headerInput.rdbuf()->pubsetbuf(
            fileIoBuffer.data(),
            static_cast<std::streamsize>(fileIoBuffer.size()));
        StateContainerHeader header;
        uint64_t fileBytes = 0U;
        if (!OpenAndReadStateHeader(path, headerInput, header, fileBytes,
                                    error)) {
            return false;
        }
        if (header.Version == kStateVersionFastStreaming) {
            if (fileBytes <= kMaxHotSavestateCacheBytes) {
                auto fileBuf = std::make_shared<std::vector<uint8_t>>(
                    static_cast<size_t>(fileBytes));
                headerInput.clear();
                headerInput.seekg(0, std::ios::beg);
                if (!headerInput.read(
                        reinterpret_cast<char*>(fileBuf->data()),
                        static_cast<std::streamsize>(fileBytes))) {
                    headerInput.close();
                    SetError(error, "could not read savestate file");
                    return false;
                }
                headerInput.close();
                SavestateByteSource memSource{
                    std::span<const uint8_t>(*fileBuf),
                    kStateV4HeaderSize,
                    nullptr,
                };
                const bool loaded = LoadNativeA32StateFastStreaming(
                    memSource, header, fileBytes, /*hotCacheHit=*/false,
                    ioStarted, compatibility, runtime, process, host,
                    picaFrontend, submissionQueue, dspHle, result, error,
                    hooks);
                if (loaded) {
                    GlobalHotSavestateCache().Store(path, std::move(fileBuf));
                }
                return loaded;
            }
            SavestateByteSource streamSource{{}, 0U, &headerInput};
            const bool loaded = LoadNativeA32StateFastStreaming(
                streamSource, header, fileBytes, /*hotCacheHit=*/false,
                ioStarted, compatibility, runtime, process, host, picaFrontend,
                submissionQueue, dspHle, result, error, hooks);
            headerInput.close();
            return loaded;
        }
        if (header.Version == kStateVersionStreaming) {
            return LoadNativeA32StateStreaming(
                headerInput, header, fileBytes, ioStarted, compatibility,
                runtime, process, host, picaFrontend, submissionQueue, dspHle,
                result, error, hooks);
        }
        headerInput.close();

        nlohmann::json document;
        NativeA32SavestateIoResult readResult;
        if (!ReadNativeA32StateDocument(path, document, &readResult, error) ||
            !CompatibilityMatches(document.at("compatibility"),
                                  compatibility, error)) {
            return false;
        }
        NativeA32SavestateRuntimeState restoredRuntime;
        if (!DecodeAndValidateSavestateRuntime(document, compatibility,
                                               restoredRuntime, error)) {
            return false;
        }

        if (!ValidateSavestateDocumentSections(document, error)) {
            return false;
        }
        if (!host.ValidateSavestateCompatibility(document.at("ctr_host"), error)) {
            return false;
        }
        if (hooks != nullptr && hooks->BeforeRestore) {
            HangWatch::Advance();
            if (!hooks->BeforeRestore(restoredRuntime, error)) {
                return false;
            }
        }

        const auto restoreStarted = std::chrono::steady_clock::now();
        HangWatch::Advance();
#if defined(__SWITCH__)
        // On Switch, avoid duplicating the full ~100 MiB guest RAM via
        // process.CaptureState() while the parsed JSON DOM is live. Every
        // section above was validated before touching live state; independent
        // subsystems restore first so process.RestoreState runs as late as
        // possible before ctr_host binding.
        const auto rollbackHost = host.CaptureState();
        const auto rollbackFrontend = picaFrontend.CaptureState();
        const auto rollbackSubmission = submissionQueue.CaptureState();
        const auto rollbackDsp = dspHle.CaptureState(/*binaryCurrentBuffer=*/true);
        if (!picaFrontend.RestoreState(document.at("pica_frontend"), error)) {
            std::string ignored;
            picaFrontend.RestoreState(rollbackFrontend, &ignored);
            return false;
        }
        document.erase("pica_frontend");
        if (!dspHle.RestoreState(document.at("dsp_hle"), error)) {
            std::string ignored;
            picaFrontend.RestoreState(rollbackFrontend, &ignored);
            dspHle.RestoreState(rollbackDsp, &ignored);
            return false;
        }
        document.erase("dsp_hle");
        HangWatch::Advance();
        if (!process.RestoreState(document.at("process"), error)) {
            std::string ignored;
            picaFrontend.RestoreState(rollbackFrontend, &ignored);
            dspHle.RestoreState(rollbackDsp, &ignored);
            return false;
        }
        document.erase("process");
        HangWatch::Advance();
        if (!host.RestoreState(document.at("ctr_host"), process, error)) {
            std::string ignored;
            host.RestoreState(rollbackHost, process, &ignored);
            picaFrontend.RestoreState(rollbackFrontend, &ignored);
            dspHle.RestoreState(rollbackDsp, &ignored);
            return false;
        }
        document.erase("ctr_host");
        HangWatch::Advance();
        // Restore submissionQueue AFTER process memory regions are mapped so
        // ObservePhysicalWriteSpan() can arm write observation on restored
        // linear heap spans.
        if (!submissionQueue.RestoreState(document.at("pica_submission"),
                                          error)) {
            std::string ignored;
            host.RestoreState(rollbackHost, process, &ignored);
            picaFrontend.RestoreState(rollbackFrontend, &ignored);
            submissionQueue.RestoreState(rollbackSubmission, &ignored);
            dspHle.RestoreState(rollbackDsp, &ignored);
            return false;
        }
        document = nlohmann::json();
        HangWatch::Advance();
        if (hooks != nullptr && hooks->AfterRestore &&
            !hooks->AfterRestore(restoredRuntime, error)) {
            return false;
        }
#else
        const auto rollbackProcess = process.CaptureState();
        const auto rollbackHost = host.CaptureState();
        const auto rollbackFrontend = picaFrontend.CaptureState();
        const auto rollbackSubmission = submissionQueue.CaptureState();
        const auto rollbackDsp = dspHle.CaptureState(/*binaryCurrentBuffer=*/true);
        const auto rollback = [&]() {
            std::string ignored;
            process.RestoreState(rollbackProcess, &ignored);
            host.RestoreState(rollbackHost, process, &ignored);
            picaFrontend.RestoreState(rollbackFrontend, &ignored);
            submissionQueue.RestoreState(rollbackSubmission, &ignored);
            dspHle.RestoreState(rollbackDsp, &ignored);
        };

        if (!process.RestoreState(document.at("process"), error)) {
            rollback();
            return false;
        }
        document.erase("process");
        if (!host.RestoreState(document.at("ctr_host"), process, error) ||
            !picaFrontend.RestoreState(document.at("pica_frontend"), error) ||
            !submissionQueue.RestoreState(document.at("pica_submission"),
                                          error) ||
            !dspHle.RestoreState(document.at("dsp_hle"), error)) {
            rollback();
            return false;
        }
        document = nlohmann::json();
        if (hooks != nullptr && hooks->AfterRestore &&
            !hooks->AfterRestore(restoredRuntime, error)) {
            rollback();
            return false;
        }
#endif
        runtime = std::move(restoredRuntime);
        HangWatch::Advance();
        if (result != nullptr) {
            result->PayloadBytes = readResult.PayloadBytes;
            result->FileBytes = readResult.FileBytes;
            result->IoSeconds = readResult.IoSeconds;
            result->DecodeSeconds = readResult.DecodeSeconds;
            result->RestoreSeconds = SecondsSince(restoreStarted);
        }
        return true;
    } catch (const std::exception& exception) {
        SetError(error,
                 std::string("savestate load failed: ") + exception.what());
        return false;
    }
}

} // namespace Sm3dlNativeGame
