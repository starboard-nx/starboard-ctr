#include "sm3dl_native_a32_savestate.h"

#include "sm3dl_hang_watchdog.h"
#include "sm3dl_switch_cpu_boost.h"
#include "sm3dl_native_a32_ctr_host.h"
#include "sm3dl_native_a32_ctr_save_safety.h"
#include "sm3dl_native_a32_dsp_hle.h"
#include "sm3dl_native_a32_process.h"
#include "sm3dl_native_pica_frontend.h"
#include "sm3dl_native_pica_submission.h"
#include "fast/renderer3ds/pica_guest_extent_snapshot.h"

#include <array>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#include <nlohmann/json.hpp>
#include <zstd.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <Windows.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__SWITCH__)
#include <switch.h>
#endif

namespace Sm3dlNativeGame {
namespace {

nlohmann::json EncodeProjection(const TopScreenPauseProjectionState& state) {
    const auto word = [](const TopScreenPauseProjectionState::TrackedPosition& p) {
        return nlohmann::json::array({p.Address, p.OriginalBits, p.LastWrittenBits, p.Valid});
    };
    auto icons = nlohmann::json::array();
    for (const auto& p : state.IconX) icons.push_back(word(p));
    return {{"visible", state.AlternatePage}, {"offset_x", state.OffsetX},
            {"offset_y", state.OffsetY}, {"quest_gate", state.NativeQuestGate},
            {"model_adjusted", state.QuestDrawModelAdjusted},
            {"map_x", word(state.MapX)}, {"map_y", word(state.MapY)},
            {"icons", std::move(icons)}};
}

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

constexpr std::array<uint8_t, 8> kStateMagic{
    'O', 'O', 'T', '3', 'D', 'S', 'V', 0};
// Version 1 stores the msgpack document as is. Version 2 stores it as one
// Zstandard frame; the size and checksum describe the stored bytes and the
// last header word holds the document size. Version 3 stores a streaming
// Zstandard frame of [u32 metaLen][metaMsgpack][region0Bytes]...[regionNBytes];
// the checksum is FNV-1a-64 of the uncompressed stream and the last header word
// holds the total uncompressed stream size. Version 4 stores a 64-byte header
// followed by two independent Zstandard frames (level -4, XXH64 checksum):
// Frame 1 is the msgpack metadata document (validated before touching live
// memory) and Frame 2 is sparse 4 KiB-paged guest RAM (per-region page bitset
// + non-zero pages only), enabling single-pass in-place restore.
constexpr uint32_t kUncompressedStateContainerVersion = 1U;
constexpr uint32_t kStateContainerVersion = 2U;
constexpr uint32_t kStateVersionStreaming = 3U;
constexpr uint32_t kStateVersionFastStreaming = 4U;
constexpr uint32_t kStateHeaderSize = 40U;
constexpr uint32_t kStateV4HeaderSize = 64U;
constexpr uint32_t kStateV4FlagSparsePages = 1U;
constexpr uint32_t kStateV4FlagSkipReadOnlyRegions = 1U << 1U;
constexpr uint32_t kStateV4SupportedFlagsMask =
    kStateV4FlagSparsePages | kStateV4FlagSkipReadOnlyRegions;
constexpr uint32_t kStateV4PageSize = 4096U;
constexpr int kStateFastCompressionLevel = -4;
constexpr size_t kSavestateIoBufferBytes = 2U << 20U;
constexpr uint64_t kMaxHotSavestateCacheBytes = 64ULL << 20U;
#if defined(__SWITCH__)
constexpr int kStateCompressionLevel = 1;
#else
constexpr int kStateCompressionLevel = 3;
#endif
constexpr uint64_t kMaximumStatePayloadBytes = 1ULL << 30U;
constexpr uint64_t kMaximumStreamingMetadataBytes = 64ULL << 20U;
constexpr size_t kStreamingChunkBytes = 256U << 10U;
constexpr uint64_t kHangWatchTickIntervalBytes = 4ULL << 20U;
constexpr uint64_t kMaximumSaveDataFormatTextBytes = 64ULL << 10U;
constexpr uint64_t kMaximumPicaVisualReplayStateBytes = 256ULL << 20U;
constexpr size_t kMaximumPicaTextureCacheEntryCount = 4096U;
constexpr uint64_t kMaximumPicaTextureCacheBytes = 512ULL << 20U;
constexpr size_t kMaximumPicaColorTargetCount = 64U;
constexpr uint64_t kMaximumPicaColorTargetBytes = 512ULL << 20U;
constexpr size_t kMaximumPicaDisplayImageCount = 64U;
constexpr uint64_t kMaximumPicaDisplayImageBytes = 512ULL << 20U;

using PicaTextureSnapshotIdentity =
    std::tuple<uint64_t, uint64_t, uint32_t, uint16_t, uint16_t,
               uint8_t, uint8_t, uint8_t, uint8_t, bool, bool, bool,
               int16_t, uint8_t, uint8_t, bool>;

std::optional<uint64_t> PicaDecodedMipChainBytes(
    uint32_t width, uint32_t height, uint32_t levels) {
    if (width == 0U || height == 0U || levels == 0U || levels > 32U) {
        return std::nullopt;
    }
    uint64_t bytes = 0U;
    for (uint32_t level = 0U; level < levels; ++level) {
        const uint64_t pixels =
            static_cast<uint64_t>(std::max(1U, width >> level)) *
            std::max(1U, height >> level);
        if (pixels > (std::numeric_limits<uint64_t>::max() - bytes) / 4U) {
            return std::nullopt;
        }
        bytes += pixels * 4U;
    }
    return bytes;
}

bool ValidCopyProducer(const Sm3dl::Renderer::PicaTextureCacheEntrySnapshot& texture) {
    if (!texture.HasCopyProducer) return true;
    const auto& producer = texture.CopyProducer;
    if (producer.CompletionId == 0U || producer.SourceWidth == 0U ||
        producer.SourceHeight == 0U || producer.SourceWidth > UINT16_MAX ||
        producer.SourceHeight > UINT16_MAX || producer.SourceNativeFormat > 4U ||
        producer.Spans.empty() || producer.Spans.size() > 4096U ||
        producer.ColorEncoding > 2U || texture.MipLevels != 1U ||
        texture.ImageFormat != Sm3dl::Renderer::PicaTextureSnapshotFormat::Rgba8) {
        return false;
    }
    const uint32_t bytesPerPixel = producer.SourceNativeFormat == 0U ? 4U :
                                  producer.SourceNativeFormat == 1U ? 3U : 2U;
    const uint64_t sourceEnd = uint64_t{producer.SourcePhysicalAddress} +
        uint64_t{producer.SourceWidth} * producer.SourceHeight * bytesPerPixel;
    if (sourceEnd > (uint64_t{1} << 32U)) return false;
    uint64_t previousDestinationEnd = 0U;
    for (const auto& span : producer.Spans) {
        const uint64_t destinationEnd = uint64_t{span.DestinationAddress} + span.ByteCount;
        if (span.ByteCount == 0U || span.SourceAddress < producer.SourcePhysicalAddress ||
            uint64_t{span.SourceAddress} + span.ByteCount > sourceEnd ||
            span.DestinationAddress < previousDestinationEnd ||
            destinationEnd > (uint64_t{1} << 32U)) {
            return false;
        }
        previousDestinationEnd = destinationEnd;
    }
    return true;
}

void SetError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

bool IsGuestExtentPicaColorTarget(
    const Sm3dl::Renderer::PicaRenderTargetColorSnapshot& target) {
    return target.RenderScalePermille ==
           Fast::Renderer3ds::kPicaGuestExtentRenderScalePermille;
}

// A target saved at the guest extent carries no enhancement guides or shadow
// mask (they belong to the restoring renderer's settings); a legacy target
// saved at a renderer's internal extent carries all of them.
bool PicaColorTargetGuidesValid(
    const Sm3dl::Renderer::PicaRenderTargetColorSnapshot& target) {
    if (IsGuestExtentPicaColorTarget(target)) {
        return target.ImageWidth == target.FramebufferWidth &&
               target.ImageHeight == target.FramebufferHeight &&
               target.NormalGuideRgba8.empty() &&
               target.MaterialGuideRgba8.empty() &&
               target.RigidMotionGuideRgba16FloatLe.empty() &&
               target.AmbientGuideRgba8.empty() &&
               target.ShadowR32UintLe.empty();
    }
    const uint64_t pixels =
        static_cast<uint64_t>(target.ImageWidth) * target.ImageHeight;
    return target.NormalGuideRgba8.size() == pixels * 4U &&
           target.MaterialGuideRgba8.size() == pixels * 4U &&
           target.RigidMotionGuideRgba16FloatLe.size() == pixels * 8U &&
           target.AmbientGuideRgba8.size() == pixels * 4U &&
           target.ShadowR32UintLe.size() == pixels * 4U;
}

template <typename T>
void AppendLittleEndian(std::vector<uint8_t>& output, T value) {
    static_assert(std::is_unsigned_v<T>);
    for (size_t index = 0; index < sizeof(T); ++index) {
        output.push_back(static_cast<uint8_t>(value >> (index * 8U)));
    }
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

constexpr uint64_t kFnv1a64OffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnv1a64Prime = 1099511628211ULL;

void UpdateFnv1a64(uint64_t& hash, std::span<const uint8_t> bytes) noexcept {
    for (const uint8_t byte : bytes) {
        hash ^= byte;
        hash *= kFnv1a64Prime;
    }
}

uint64_t Fnv1a64(std::span<const uint8_t> bytes) {
    uint64_t hash = kFnv1a64OffsetBasis;
    UpdateFnv1a64(hash, bytes);
    return hash;
}

struct ZstdCCtxDeleter {
    void operator()(ZSTD_CCtx* ctx) const noexcept {
        if (ctx != nullptr) {
            ZSTD_freeCCtx(ctx);
        }
    }
};

struct ZstdDCtxDeleter {
    void operator()(ZSTD_DCtx* ctx) const noexcept {
        if (ctx != nullptr) {
            ZSTD_freeDCtx(ctx);
        }
    }
};

using UniqueZstdCCtx = std::unique_ptr<ZSTD_CCtx, ZstdCCtxDeleter>;
using UniqueZstdDCtx = std::unique_ptr<ZSTD_DCtx, ZstdDCtxDeleter>;

struct StateContainerHeader {
    uint32_t Version = 0;
    uint32_t HeaderSize = 0;
    // v1/v2/v3 fields:
    uint64_t PayloadSize = 0;
    uint64_t Checksum = 0;
    uint64_t UncompressedSize = 0;
    // v4 fast-streaming fields:
    uint32_t Flags = 0;
    uint32_t PageSize = 0;
    uint32_t RamRegionCount = 0;
    uint32_t Reserved = 0;
    uint64_t MetaRawSize = 0;
    uint64_t MetaCompSize = 0;
    uint64_t RamCompSize = 0;
    uint64_t TotalRawRamBytes = 0;
};

std::array<uint8_t, kStateHeaderSize> EncodeStateHeader(
    const StateContainerHeader& header) {
    std::vector<uint8_t> encoded;
    encoded.reserve(kStateHeaderSize);
    encoded.insert(encoded.end(), kStateMagic.begin(), kStateMagic.end());
    AppendLittleEndian(encoded, header.Version);
    AppendLittleEndian(encoded, header.HeaderSize);
    AppendLittleEndian(encoded, header.PayloadSize);
    AppendLittleEndian(encoded, header.Checksum);
    AppendLittleEndian(encoded, header.UncompressedSize);
    std::array<uint8_t, kStateHeaderSize> result{};
    std::memcpy(result.data(), encoded.data(), result.size());
    return result;
}

std::array<uint8_t, kStateV4HeaderSize> EncodeStateHeaderV4(
    const StateContainerHeader& header) {
    std::vector<uint8_t> encoded;
    encoded.reserve(kStateV4HeaderSize);
    encoded.insert(encoded.end(), kStateMagic.begin(), kStateMagic.end());
    AppendLittleEndian(encoded, header.Version);
    AppendLittleEndian(encoded, header.HeaderSize);
    AppendLittleEndian(encoded, header.Flags);
    AppendLittleEndian(encoded, header.PageSize);
    AppendLittleEndian(encoded, header.RamRegionCount);
    AppendLittleEndian(encoded, header.Reserved);
    AppendLittleEndian(encoded, header.MetaRawSize);
    AppendLittleEndian(encoded, header.MetaCompSize);
    AppendLittleEndian(encoded, header.RamCompSize);
    AppendLittleEndian(encoded, header.TotalRawRamBytes);
    std::array<uint8_t, kStateV4HeaderSize> result{};
    std::memcpy(result.data(), encoded.data(), result.size());
    return result;
}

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

bool IsAllZeroPage(std::span<const uint8_t> page) noexcept {
    const uint8_t* ptr = page.data();
    size_t remaining = page.size();
#if defined(__ARM_NEON) || defined(__aarch64__)
    while (remaining >= 64U) {
        const uint64x2_t v0 = vld1q_u64(reinterpret_cast<const uint64_t*>(ptr));
        const uint64x2_t v1 = vld1q_u64(reinterpret_cast<const uint64_t*>(ptr + 16U));
        const uint64x2_t v2 = vld1q_u64(reinterpret_cast<const uint64_t*>(ptr + 32U));
        const uint64x2_t v3 = vld1q_u64(reinterpret_cast<const uint64_t*>(ptr + 48U));
        const uint64x2_t acc = vorrq_u64(vorrq_u64(v0, v1), vorrq_u64(v2, v3));
        if ((vgetq_lane_u64(acc, 0) | vgetq_lane_u64(acc, 1)) != 0U) {
            return false;
        }
        ptr += 64U;
        remaining -= 64U;
    }
#endif
    while (remaining >= 32U) {
        uint64_t a = 0U;
        uint64_t b = 0U;
        uint64_t c = 0U;
        uint64_t d = 0U;
        std::memcpy(&a, ptr, 8U);
        std::memcpy(&b, ptr + 8U, 8U);
        std::memcpy(&c, ptr + 16U, 8U);
        std::memcpy(&d, ptr + 24U, 8U);
        if ((a | b | c | d) != 0U) {
            return false;
        }
        ptr += 32U;
        remaining -= 32U;
    }
    while (remaining >= 8U) {
        uint64_t v = 0U;
        std::memcpy(&v, ptr, 8U);
        if (v != 0U) {
            return false;
        }
        ptr += 8U;
        remaining -= 8U;
    }
    for (size_t i = 0U; i < remaining; ++i) {
        if (ptr[i] != 0U) {
            return false;
        }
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

struct SavestateByteSource {
    std::span<const uint8_t> Memory;
    size_t MemoryOffset = 0U;
    std::ifstream* Stream = nullptr;

    bool Read(uint8_t* dst, size_t len) {
        if (len == 0U) {
            return true;
        }
        if (!Memory.empty()) {
            if (len > Memory.size() - MemoryOffset) {
                return false;
            }
            std::memcpy(dst, Memory.data() + MemoryOffset, len);
            MemoryOffset += len;
            return true;
        }
        return Stream != nullptr &&
               static_cast<bool>(Stream->read(
                   reinterpret_cast<char*>(dst),
                   static_cast<std::streamsize>(len)));
    }
};

struct HotSavestateCacheEntry {
    std::filesystem::path NormalizedPath;
    uint64_t FileSize = 0U;
    int64_t LastWriteTimeTicks = 0;
    std::shared_ptr<const std::vector<uint8_t>> FileBytes;
};

struct HotSavestateCache {
    std::mutex Mutex;
    std::optional<HotSavestateCacheEntry> Slot;

    static bool StatFileKey(const std::filesystem::path& path,
                            std::filesystem::path& normalized,
                            uint64_t& fileSize,
                            int64_t& mtimeTicks) {
        std::error_code ec;
        const uint64_t sz = std::filesystem::file_size(path, ec);
        if (ec) {
            return false;
        }
        const auto mtime = std::filesystem::last_write_time(path, ec);
        if (ec) {
            return false;
        }
        normalized = path.lexically_normal();
        fileSize = sz;
        mtimeTicks = mtime.time_since_epoch().count();
        return true;
    }

    std::shared_ptr<const std::vector<uint8_t>> Lookup(
        const std::filesystem::path& path) {
        std::filesystem::path norm;
        uint64_t sz = 0U;
        int64_t mtimeTicks = 0;
        if (!StatFileKey(path, norm, sz, mtimeTicks)) {
            return nullptr;
        }
        std::scoped_lock lock(Mutex);
        if (!Slot.has_value() || Slot->NormalizedPath != norm ||
            Slot->FileSize != sz || Slot->LastWriteTimeTicks != mtimeTicks ||
            !Slot->FileBytes || Slot->FileBytes->size() != sz) {
            return nullptr;
        }
        return Slot->FileBytes;
    }

    void Store(const std::filesystem::path& path,
               std::shared_ptr<const std::vector<uint8_t>> bytes) {
        if (!bytes || bytes->empty() ||
            bytes->size() > kMaxHotSavestateCacheBytes) {
            return;
        }
        std::filesystem::path norm;
        uint64_t sz = 0U;
        int64_t mtimeTicks = 0;
        if (!StatFileKey(path, norm, sz, mtimeTicks) || sz != bytes->size()) {
            return;
        }
        std::scoped_lock lock(Mutex);
        Slot = HotSavestateCacheEntry{
            std::move(norm),
            sz,
            mtimeTicks,
            std::move(bytes),
        };
    }

    void Invalidate(const std::filesystem::path& path) {
        const auto norm = path.lexically_normal();
        std::scoped_lock lock(Mutex);
        if (Slot.has_value() && Slot->NormalizedPath == norm) {
            Slot.reset();
        }
    }

    void Clear() {
        std::scoped_lock lock(Mutex);
        Slot.reset();
    }
};

HotSavestateCache& GlobalHotSavestateCache() noexcept {
    static HotSavestateCache cache;
    return cache;
}

void InvalidateHotRawSavestateCache(const std::filesystem::path& path);
void ClearHotRawSavestateCache() noexcept;

struct AsyncSavestateManager {
    std::mutex LifecycleMutex;
    std::thread Worker;
    std::mutex StatusMutex;
    bool LastSuccess = true;
    std::string LastError;
    std::atomic<bool> Active{false};
    std::atomic<bool> CompletedPending{false};
#if defined(__SWITCH__)
    Handle WorkerHandle = INVALID_HANDLE;
#endif

    [[nodiscard]] bool IsPending() const noexcept {
        return Active.load(std::memory_order_acquire);
    }

    ~AsyncSavestateManager() {
        (void)Join(nullptr);
    }

    bool Join(std::string* error) noexcept {
        std::scoped_lock lifeLock(LifecycleMutex);
        if (Worker.joinable()) {
#if defined(__SWITCH__)
            // Boost the background worker to game-thread priority while we
            // synchronously wait for it so a queued save never priority-inverts
            // behind render/GX/pre-prep workers during load or shutdown.
            {
                std::scoped_lock statusLock(StatusMutex);
                if (WorkerHandle != INVALID_HANDLE) {
                    (void)svcSetThreadPriority(WorkerHandle, 0x2C);
                }
            }
#endif
            HangWatch::Advance();
            Worker.join();
            HangWatch::Advance();
        }
        std::scoped_lock statusLock(StatusMutex);
        if (!LastSuccess && error != nullptr && error->empty()) {
            try {
                *error = LastError;
            } catch (...) {
            }
        }
        return LastSuccess;
    }

    void Launch(std::function<bool(std::string*)> task) {
        std::scoped_lock lifeLock(LifecycleMutex);
        if (Worker.joinable()) {
#if defined(__SWITCH__)
            {
                std::scoped_lock statusLock(StatusMutex);
                if (WorkerHandle != INVALID_HANDLE) {
                    (void)svcSetThreadPriority(WorkerHandle, 0x2C);
                }
            }
#endif
            HangWatch::Advance();
            Worker.join();
            HangWatch::Advance();
        }
        {
            std::scoped_lock statusLock(StatusMutex);
            LastSuccess = true;
            LastError.clear();
        }
        CompletedPending.store(false, std::memory_order_release);
        Active.store(true, std::memory_order_release);
        Worker = std::thread([this, task = std::move(task)]() mutable {
#if defined(__SWITCH__)
            // Allow Horizon to schedule async zstd compression and SD writes
            // across all three application cores (including Core 0's idle
            // headroom) at priority 0x39, strictly below game (0x2C), render
            // (0x2D), PICA plan (0x2E), and audio (0x2A).
            const Handle self = threadGetCurHandle();
            (void)svcSetThreadCoreMask(self, -1, 0x7U);
            (void)svcSetThreadPriority(self, 0x39);
            {
                std::scoped_lock statusLock(StatusMutex);
                WorkerHandle = self;
            }
#endif
            std::string workerError;
            bool ok = false;
            try {
                ok = task(&workerError);
            } catch (const std::exception& ex) {
                ok = false;
                workerError = std::string("async savestate failed: ") + ex.what();
            } catch (...) {
                ok = false;
                workerError = "async savestate failed with unknown exception";
            }
            {
                std::scoped_lock statusLock(StatusMutex);
#if defined(__SWITCH__)
                WorkerHandle = INVALID_HANDLE;
#endif
                LastSuccess = ok;
                LastError = std::move(workerError);
            }
            Active.store(false, std::memory_order_release);
            CompletedPending.store(true, std::memory_order_release);
        });
    }

    bool ConsumeCompleted(bool* outSuccess, std::string* outError) noexcept {
        if (!CompletedPending.exchange(false, std::memory_order_acq_rel)) {
            return false;
        }
        std::scoped_lock lifeLock(LifecycleMutex);
        if (Worker.joinable()) {
            Worker.join();
        }
        std::scoped_lock statusLock(StatusMutex);
        if (outSuccess != nullptr) {
            *outSuccess = LastSuccess;
        }
        if (outError != nullptr) {
            try {
                *outError = LastError;
            } catch (...) {
            }
        }
        return true;
    }
};

AsyncSavestateManager& GlobalAsyncSavestate() noexcept {
    static AsyncSavestateManager manager;
    return manager;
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

// Only truly immutable static code/rodata segments from the loaded executable
// may be omitted under kStateV4FlagSkipReadOnlyRegions. Host-updated regions
// mapped read-only to the guest (shared_memory:hid, shared_memory:gsp,
// shared_memory:ir_rst, ctr_shared_page, ctr_config_memory, ctr_vram,
// ctr_dsp_ram) mutate on every frame/input and must always be snapshotted and
// restored.
bool IsImmutableStaticCodeRegion(
    const NativeA32MemoryRegionInfo& info) noexcept {
    if (info.Writable) {
        return false;
    }
    const std::string_view name = info.Name;
    if (name.starts_with("shared_memory:") ||
        name == "ctr_config_memory" ||
        name == "ctr_shared_page" ||
        name == "ctr_vram" ||
        name == "ctr_dsp_ram") {
        return false;
    }
    return name == "text" || name == "rodata" || info.Executable;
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

double SecondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         start)
        .count();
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

bool EncodeSaveDataSnapshot(const CtrSaveDataSnapshot& snapshot,
                            nlohmann::json* out,
                            std::string* error) {
    if (!snapshot.Present) {
        return true;
    }
    if (snapshot.Files.size() > kMaximumCtrSaveSnapshotFiles) {
        SetError(error, "savestate savedata snapshot has too many files");
        return false;
    }
    if (snapshot.FormatText.has_value() &&
        snapshot.FormatText->size() > kMaximumSaveDataFormatTextBytes) {
        SetError(error, "savestate savedata format metadata is too large");
        return false;
    }
    nlohmann::json encodedFiles = nlohmann::json::array();
    std::set<std::string> seenPaths;
    uint64_t totalBytes = 0U;
    for (const auto& entry : snapshot.Files) {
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
        if (entry.Bytes.size() > kMaximumCtrSaveSnapshotTotalBytes - totalBytes) {
            SetError(error, "savestate savedata snapshot exceeds maximum size");
            return false;
        }
        totalBytes += entry.Bytes.size();
        if (CtrSaveFnv1a64(entry.Bytes) != entry.Fnv1a64) {
            SetError(error,
                     "savestate savedata snapshot checksum mismatch: " +
                         entry.RelativePath);
            return false;
        }
        encodedFiles.push_back({
            {"path", entry.RelativePath},
            {"bytes", nlohmann::json::binary(entry.Bytes)},
            {"fnv1a64", entry.Fnv1a64},
        });
    }
    nlohmann::json encoded{
        {"files", std::move(encodedFiles)},
    };
    if (snapshot.FormatText.has_value()) {
        encoded["format_text"] = *snapshot.FormatText;
    }
    *out = std::move(encoded);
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

bool ReplaceStateFile(const std::filesystem::path& temporary,
                      const std::filesystem::path& destination,
                      std::string* error) {
#ifdef _WIN32
    if (!MoveFileExW(temporary.c_str(), destination.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        SetError(error, "could not atomically replace savestate file (Win32 " +
                            std::to_string(GetLastError()) + ")");
        return false;
    }
    return true;
#else
    // Crash-safe replacement: uses rename, and on filesystems where rename over
    // an existing path returns EEXIST (Horizon SD), moves destination aside to
    // <destination>.sm3dl-old before swapping temporary in, restoring .sm3dl-old
    // if the swap fails so the previous savestate is never lost.
    if (!ReplaceCtrSaveFile(temporary, destination)) {
        SetError(error, "could not atomically replace savestate file");
        return false;
    }
    return true;
#endif
}

bool BuildSavestateDocument(
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    bool includeMemoryBytes,
    nlohmann::json& outDocument,
    std::string* error,
    bool includeSubmissionSoftCaches = true) {
        // A thread waiting for a file read that a host worker is making has
        // no wake source inside a state: the caller completes those reads
        // first (NativeA32CtrHostServices::DrainParkedFileReads).
        if (host.ParkedFileReadCount() != 0U) {
            SetError(error, "savestate capture requires no file read in flight");
            return false;
        }
        if (runtime.PicaVisualReplayState.size() >
                kMaximumPicaVisualReplayStateBytes ||
            runtime.PicaVisualReplayStateAvailable !=
                !runtime.PicaVisualReplayState.empty()) {
            SetError(error,
                     "savestate native PICA visual replay state is invalid");
            return false;
        }
        nlohmann::json encodedPicaTextureCache = nlohmann::json::array();
        uint64_t picaTextureCacheBytes = 0U;
        std::set<PicaTextureSnapshotIdentity> picaTextureCacheIdentities;
        std::set<std::tuple<uint64_t, uint64_t, uint64_t>> producerIdentities;
        if (runtime.PicaTextureCache.size() >
            kMaximumPicaTextureCacheEntryCount) {
            SetError(error,
                     "savestate has too many native PICA cached textures");
            return false;
        }
        for (const auto& texture : runtime.PicaTextureCache) {
            const auto expectedBytes = PicaDecodedMipChainBytes(
                texture.ImageWidth, texture.ImageHeight,
                texture.MipLevels);
            const uint8_t imageFormat =
                static_cast<uint8_t>(texture.ImageFormat);
            picaTextureCacheBytes += texture.PixelBytes.size();
            // A GPU copy version carries its source identity in CopyProducer and
            // leaves the ordinary cache key fields zero.
            if ((!texture.HasCopyProducer &&
                 (texture.SourceWidth == 0U || texture.SourceHeight == 0U)) ||
                texture.ImageWidth == 0U || texture.ImageHeight == 0U ||
                texture.MipLevels == 0U || !expectedBytes.has_value() ||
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
                picaTextureCacheBytes > kMaximumPicaTextureCacheBytes ||
                (texture.HasCopyProducer
                     ? !producerIdentities.emplace(
                           texture.CopyProducer.RenderTargetNamespace,
                           texture.CopyProducer.CompletionId,
                           texture.CopyProducer.AfterDrawSubmissionId).second
                     : !picaTextureCacheIdentities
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
                         "savestate native PICA cached texture is invalid: address=" +
                         std::to_string(texture.PhysicalAddress) +
                         " source=" + std::to_string(texture.SourceWidth) + "x" + std::to_string(texture.SourceHeight) +
                         " image=" + std::to_string(texture.ImageWidth) + "x" + std::to_string(texture.ImageHeight) +
                         " mips=" + std::to_string(texture.MipLevels) +
                         " bytes=" + std::to_string(texture.PixelBytes.size()) +
                         " total_bytes=" + std::to_string(picaTextureCacheBytes) +
                         " entries=" + std::to_string(picaTextureCacheIdentities.size()));
                return false;
            }
            nlohmann::json encodedCopySpans = nlohmann::json::array();
            for (const auto& span : texture.CopyProducer.Spans) {
                encodedCopySpans.push_back(
                    {{"source_address", span.SourceAddress},
                     {"destination_address", span.DestinationAddress},
                     {"byte_count", span.ByteCount}});
            }
            encodedPicaTextureCache.push_back(
                {{"content_hash", texture.ContentHash},
                 {"replacement_generation",
                  texture.ReplacementGeneration},
                 {"physical_address", texture.PhysicalAddress},
                 {"source_width", texture.SourceWidth},
                 {"source_height", texture.SourceHeight},
                 {"native_format", texture.NativeFormat},
                 {"native_type", texture.NativeType},
                 {"native_wrap_s", texture.NativeWrapS},
                 {"native_wrap_t", texture.NativeWrapT},
                 {"min_linear", texture.MinLinear},
                 {"mag_linear", texture.MagLinear},
                 {"mip_linear", texture.MipLinear},
                 {"lod_bias_raw", texture.LodBiasRaw},
                 {"min_mip_level", texture.MinMipLevel},
                 {"max_mip_level", texture.MaxMipLevel},
                 {"custom_replacement", texture.CustomReplacement},
                 {"image_width", texture.ImageWidth},
                 {"image_height", texture.ImageHeight},
                 {"mip_levels", texture.MipLevels},
                 {"image_format", imageFormat},
                 {"custom_replacement_hash",
                  texture.CustomReplacementHash},
                 {"custom_replacement_pending",
                  texture.CustomReplacementPending},
                 {"custom_replacement_ready",
                  texture.CustomReplacementReady},
                 {"has_copy_producer", texture.HasCopyProducer},
                 {"copy_producer_namespace",
                  texture.CopyProducer.RenderTargetNamespace},
                 {"copy_producer_completion_id",
                  texture.CopyProducer.CompletionId},
                 {"copy_producer_after_draw_submission_id",
                  texture.CopyProducer.AfterDrawSubmissionId},
                 {"copy_producer_source_physical_address",
                  texture.CopyProducer.SourcePhysicalAddress},
                 {"copy_producer_source_width",
                  texture.CopyProducer.SourceWidth},
                 {"copy_producer_source_height",
                  texture.CopyProducer.SourceHeight},
                 {"copy_producer_source_native_format",
                  texture.CopyProducer.SourceNativeFormat},
                 {"copy_producer_spans", std::move(encodedCopySpans)},
                 {"copy_producer_color_encoding",
                  texture.CopyProducer.ColorEncoding},
                 {"copy_producer_scene_effects_resolved",
                  texture.CopyProducer.SceneEffectsResolved},
                 {"pixel_bytes",
                  nlohmann::json::binary(texture.PixelBytes)}});
        }
        nlohmann::json encodedPicaColorTargets = nlohmann::json::array();
        uint64_t picaColorTargetBytes = 0U;
        std::set<std::tuple<uint64_t, uint32_t, uint32_t, uint16_t,
                            uint16_t, uint8_t, uint8_t, uint16_t>>
            picaColorTargetIdentities;
        if (runtime.PicaColorTargets.size() >
            kMaximumPicaColorTargetCount) {
            SetError(error, "savestate has too many native PICA color targets");
            return false;
        }
        for (const auto& target : runtime.PicaColorTargets) {
            const uint64_t expectedBytes =
                static_cast<uint64_t>(target.ImageWidth) *
                target.ImageHeight * 4U;
            const uint64_t expectedPixels =
                static_cast<uint64_t>(target.ImageWidth) *
                target.ImageHeight;
            std::vector<uint8_t> encodedDepth;
            encodedDepth.reserve(target.DepthValues.size() *
                                 sizeof(float));
            bool validDepthValues = true;
            for (const float value : target.DepthValues) {
                if (!std::isfinite(value) || value < 0.0F ||
                    value > 1.0F) {
                    validDepthValues = false;
                    break;
                }
                uint32_t bits = 0U;
                static_assert(sizeof(bits) == sizeof(value));
                std::memcpy(&bits, &value, sizeof(bits));
                AppendLittleEndian(encodedDepth, bits);
            }
            picaColorTargetBytes +=
                target.ColorRgba8.size() +
                target.NormalGuideRgba8.size() +
                target.MaterialGuideRgba8.size() +
                target.RigidMotionGuideRgba16FloatLe.size() +
                target.AmbientGuideRgba8.size() +
                target.ShadowR32UintLe.size() + encodedDepth.size() +
                target.StencilValues.size();
            const char* invalidReason =
                target.ColorPhysicalAddress == 0U ? "address"
                : target.FramebufferWidth == 0U ||
                        target.FramebufferHeight == 0U ||
                        target.ImageWidth == 0U || target.ImageHeight == 0U
                    ? "extent"
                : target.SampleCount != 1U ? "samples"
                : expectedBytes != target.ColorRgba8.size() ? "color"
                : !PicaColorTargetGuidesValid(target) ? "guides"
                : expectedPixels != target.DepthValues.size() ? "depth"
                : !target.StencilValues.empty() &&
                        expectedPixels != target.StencilValues.size()
                    ? "stencil"
                : !validDepthValues ? "depth range"
                : picaColorTargetBytes > kMaximumPicaColorTargetBytes
                    ? "total bytes"
                : !picaColorTargetIdentities
                       .insert({target.RenderTargetNamespace,
                                target.ColorPhysicalAddress,
                                target.DepthPhysicalAddress,
                                target.FramebufferWidth,
                                target.FramebufferHeight,
                                target.FramebufferColorFormat,
                                target.FramebufferDepthFormat,
                                target.RenderScalePermille})
                       .second
                    ? "duplicate identity"
                    : nullptr;
            if (invalidReason != nullptr) {
                SetError(error,
                         std::string(
                             "savestate native PICA color target is "
                             "invalid (") +
                             invalidReason + ", " +
                             std::to_string(target.ImageWidth) + "x" +
                             std::to_string(target.ImageHeight) + ")");
                return false;
            }
            nlohmann::json encodedTarget{
                {"render_target_namespace",
                  target.RenderTargetNamespace},
                 {"color_physical_address",
                  target.ColorPhysicalAddress},
                 {"depth_physical_address",
                  target.DepthPhysicalAddress},
                 {"framebuffer_width", target.FramebufferWidth},
                 {"framebuffer_height", target.FramebufferHeight},
                 {"framebuffer_color_format",
                  target.FramebufferColorFormat},
                 {"framebuffer_depth_format",
                  target.FramebufferDepthFormat},
                 {"render_scale_permille",
                  target.RenderScalePermille},
                 {"image_width", target.ImageWidth},
                 {"image_height", target.ImageHeight},
                 {"sample_count", target.SampleCount},
                 {"w_buffering", target.WBuffering},
                 {"scene_effects_resolved", target.SceneEffectsResolved},
                 {"color_rgba8",
                  nlohmann::json::binary(target.ColorRgba8)},
                 {"depth_float32_le",
                  nlohmann::json::binary(encodedDepth)},
                 {"stencil_u8",
                  nlohmann::json::binary(target.StencilValues)}};
            // Guest-extent targets carry no guides; the field set itself
            // says so to the loader.
            if (!IsGuestExtentPicaColorTarget(target)) {
                encodedTarget.update(
                    {{"normal_guide_rgba8",
                      nlohmann::json::binary(target.NormalGuideRgba8)},
                     {"material_guide_rgba8",
                      nlohmann::json::binary(target.MaterialGuideRgba8)},
                     {"rigid_motion_guide_rgba16_float_le",
                      nlohmann::json::binary(
                          target.RigidMotionGuideRgba16FloatLe)},
                     {"ambient_guide_rgba8",
                      nlohmann::json::binary(target.AmbientGuideRgba8)},
                     {"shadow_r32_uint_le",
                      nlohmann::json::binary(target.ShadowR32UintLe)}});
            }
            encodedPicaColorTargets.push_back(std::move(encodedTarget));
        }
        const auto& presentation = runtime.PicaPresentationState;
        if (presentation.DisplayImages.size() >
            kMaximumPicaDisplayImageCount) {
            SetError(error,
                     "savestate has too many native PICA display images");
            return false;
        }
        nlohmann::json encodedPicaDisplayImages = nlohmann::json::array();
        uint64_t picaDisplayImageBytes = 0U;
        std::set<std::pair<uint64_t, uint32_t>> picaDisplayIdentities;
        for (const auto& image : presentation.DisplayImages) {
            const uint64_t expectedBytes =
                static_cast<uint64_t>(image.ImageWidth) *
                image.ImageHeight * 4U;
            picaDisplayImageBytes += image.ColorRgba8.size();
            const bool validDepthTarget =
                !image.HasDepthTarget ||
                picaColorTargetIdentities.contains(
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
                picaDisplayImageBytes > kMaximumPicaDisplayImageBytes ||
                !validDepthTarget ||
                !picaDisplayIdentities
                     .insert({image.RenderTargetNamespace,
                              image.OutputPhysicalAddress})
                     .second) {
                SetError(error,
                         "savestate native PICA display image is invalid");
                return false;
            }
            encodedPicaDisplayImages.push_back(
                {{"render_target_namespace",
                  image.RenderTargetNamespace},
                 {"output_physical_address",
                  image.OutputPhysicalAddress},
                 {"image_width", image.ImageWidth},
                 {"image_height", image.ImageHeight},
                 {"initialized", image.Initialized},
                 {"scene_effects_resolved", image.SceneEffectsResolved},
                 {"color_rgba8",
                  nlohmann::json::binary(image.ColorRgba8)},
                 {"has_depth_target", image.HasDepthTarget},
                 {"depth_target_namespace",
                  image.DepthTargetNamespace},
                 {"depth_target_color_physical_address",
                  image.DepthTargetColorPhysicalAddress},
                 {"depth_target_depth_physical_address",
                  image.DepthTargetDepthPhysicalAddress},
                 {"depth_target_framebuffer_width",
                  image.DepthTargetFramebufferWidth},
                 {"depth_target_framebuffer_height",
                  image.DepthTargetFramebufferHeight},
                 {"depth_target_framebuffer_color_format",
                  image.DepthTargetFramebufferColorFormat},
                 {"depth_target_framebuffer_depth_format",
                  image.DepthTargetFramebufferDepthFormat},
                 {"depth_target_render_scale_permille",
                  image.DepthTargetRenderScalePermille}});
        }
        nlohmann::json encodedLastPresentedTransfer{
            {"available",
             presentation.LastPresentedTransfer.has_value()}};
        if (presentation.LastPresentedTransfer.has_value()) {
            const auto& transfer = *presentation.LastPresentedTransfer;
            const auto display = std::find_if(
                presentation.DisplayImages.begin(),
                presentation.DisplayImages.end(),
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
                transfer.InputWidth == 0U || transfer.InputHeight == 0U ||
                transfer.OutputWidth == 0U || transfer.OutputHeight == 0U ||
                static_cast<uint8_t>(transfer.PresentationMode) > 1U ||
                display == presentation.DisplayImages.end()) {
                SetError(error,
                         "savestate native PICA last presentation is invalid");
                return false;
            }
            encodedLastPresentedTransfer.update(
                {{"completion_id", transfer.CompletionId},
                 {"render_target_namespace",
                  transfer.RenderTargetNamespace},
                 {"input_physical_address",
                  transfer.InputPhysicalAddress},
                 {"output_physical_address",
                  transfer.OutputPhysicalAddress},
                 {"input_width", transfer.InputWidth},
                 {"input_height", transfer.InputHeight},
                 {"output_width", transfer.OutputWidth},
                 {"output_height", transfer.OutputHeight},
                 {"flags", transfer.Flags},
                 {"present", transfer.Present},
                 {"presentation_mode",
                  static_cast<uint8_t>(
                      transfer.PresentationMode)}});
        }
        nlohmann::json encodedSaveDataSnapshot;
        if (runtime.SaveDataSnapshot.Present &&
            !EncodeSaveDataSnapshot(runtime.SaveDataSnapshot,
                                    &encodedSaveDataSnapshot, error)) {
            return false;
        }
        HangWatch::Advance();
        nlohmann::json document{
            {"format", "sm3dl_native_a32_savestate_v1"},
            {"compatibility",
             {{"runtime_state_abi", NativeA32SavestateRuntimeAbi},
              {"code_bin_sha256", compatibility.CodeBinSha256},
              {"process_name", compatibility.ProcessName},
              {"a32_source_snapshot_id",
               compatibility.A32SourceSnapshotId}}},
            {"runtime",
             {{"frame_count", runtime.FrameCount},
              {"refresh_tick_remainder", runtime.RefreshTickRemainder},
              {"next_vblank_tick", runtime.NextVblankTick},
              {"process_run_kind", runtime.ProcessRunKind},
              {"gameplay_clock",
               {{"available", runtime.GameplayClockAvailable},
                {"timing_mode",
                 static_cast<uint32_t>(runtime.GameplayTiming)},
                {"simulation_tick",
                 runtime.GameplayClock.SimulationTick},
                {"previous_logical_frame",
                 runtime.GameplayClock.PreviousLogicalFrame},
                {"current_logical_frame",
                 runtime.GameplayClock.CurrentLogicalFrame}}},
              {"presentation_scheduler",
               {{"available", runtime.PresentationSchedulerAvailable},
                {"guest_refresh_phase",
                 runtime.PresentationScheduler.GuestRefreshPhase},
                {"visual_sample_phase",
                 runtime.PresentationScheduler.VisualSamplePhase},
                {"started", runtime.PresentationScheduler.Started}}},
              {"frame_rate_policy_temporal_state",
               {{"available",
                 runtime.FrameRatePolicyTemporalStateAvailable},
                {"frame_pacing_state_address",
                 runtime.FrameRatePolicyTemporalState
                     .FramePacingStateAddress},
                {"frame_pacing_decision_pending",
                 runtime.FrameRatePolicyTemporalState
                     .FramePacingDecisionPending}}},
              {"topscreen_temporal_state",
               {{"available", runtime.TopScreenTemporalStateAvailable},
                {"projection", runtime.TopScreenTemporalState.ProjectionAvailable
                    ? EncodeProjection(runtime.TopScreenTemporalState.Projection)
                    : nlohmann::json(nullptr)},
                {"profile_active",
                 runtime.TopScreenTemporalState.ProfileActive},
                {"pause_page_redraw_active",
                 runtime.TopScreenTemporalState.PausePageRedrawActive},
                {"pause_page_redraw_delay_calls",
                 runtime.TopScreenTemporalState.PausePageRedrawDelayCalls},
                {"pause_draw_native_transition_latched",
                 runtime.TopScreenTemporalState
                     .PauseDrawNativeTransitionLatched},
                {"pause_draw_suppression_delay_armed",
                 runtime.TopScreenTemporalState
                     .PauseDrawSuppressionDelayArmed},
                {"pause_draw_suppression_delay_commands",
                 runtime.TopScreenTemporalState
                     .PauseDrawSuppressionDelayCommands},
                {"pause_route_previous_runtime_mode",
                 runtime.TopScreenTemporalState
                     .PauseRoutePreviousRuntimeMode},
                {"pause_route_transition_phase",
                 runtime.TopScreenTemporalState.PauseRouteTransitionPhase},
                {"pause_route_remaining_calls",
                 runtime.TopScreenTemporalState.PauseRouteRemainingCalls},
                {"aot_pause_route_previous_runtime_mode",
                 runtime.TopScreenTemporalState
                     .AotPauseRoutePreviousRuntimeMode},
                {"aot_pause_route_transition_phase",
                 runtime.TopScreenTemporalState
                     .AotPauseRouteTransitionPhase},
                {"aot_pause_route_remaining_calls",
                 runtime.TopScreenTemporalState
                     .AotPauseRouteRemainingCalls},
                {"touch_coordinate_runtime_scene_latch",
                 runtime.TopScreenTemporalState
                     .TouchCoordinateRuntimeSceneLatch}}},
              {"native_pica_visual_replay_state",
               {{"available", runtime.PicaVisualReplayStateAvailable},
                {"payload", nlohmann::json::binary(
                                runtime.PicaVisualReplayState)}}},
              {"native_pica_texture_cache",
               {{"available", runtime.PicaTextureCacheAvailable},
                {"entries", std::move(encodedPicaTextureCache)}}},
              {"native_pica_color_targets",
               {{"available", runtime.PicaColorTargetsAvailable},
                {"targets", std::move(encodedPicaColorTargets)}}},
              {"native_pica_presentation_state",
               {{"available",
                 runtime.PicaPresentationStateAvailable},
                {"display_images",
                 std::move(encodedPicaDisplayImages)},
                {"last_presented_transfer",
                 std::move(encodedLastPresentedTransfer)}}}}},
            {"process", includeMemoryBytes ? process.CaptureState()
                                           : process.CaptureStateWithoutMemory()},
            {"ctr_host", host.CaptureState()},
            {"pica_frontend", picaFrontend.CaptureState()},
            {"pica_submission",
             submissionQueue.CaptureState(includeSubmissionSoftCaches)},
            {"dsp_hle", dspHle.CaptureState(/*binaryCurrentBuffer=*/true)},
        };
        if (runtime.HostSettingsAvailable) {
            auto settings = nlohmann::json::parse(
                runtime.HostSettingsJson, nullptr, false);
            if (!settings.is_object()) {
                SetError(error, "savestate host settings are invalid");
                return false;
            }
            document["host_settings"] = std::move(settings);
        }
        if (runtime.SaveDataSnapshot.Present) {
            document["savedata_snapshot"] = std::move(encodedSaveDataSnapshot);
        }
        if (runtime.PicaGuestFramebuffersAvailable) {
            nlohmann::json targets = nlohmann::json::array();
            for (const auto& target : runtime.PicaGuestFramebuffers) {
                targets.push_back({
                    {"render_target_namespace", target.RenderTargetNamespace},
                    {"color_physical_address", target.ColorPhysicalAddress},
                    {"depth_physical_address", target.DepthPhysicalAddress},
                    {"framebuffer_width", target.FramebufferWidth},
                    {"framebuffer_height", target.FramebufferHeight},
                    {"framebuffer_color_format", target.FramebufferColorFormat},
                    {"framebuffer_depth_format", target.FramebufferDepthFormat},
                    {"w_buffering", target.WBuffering},
                    {"scene_effects_resolved", target.SceneEffectsResolved},
                });
            }
            document.at("runtime")["native_pica_guest_framebuffers"] = {
                {"available", true}, {"targets", std::move(targets)}};
        }
        if (includeMemoryBytes) {
            // The target pixels belong to emulated memory (VRAM), as on hardware:
            // patched into this document's copy, never into the live process.
            for (const auto& overlay : runtime.GuestMemoryOverlays) {
                bool patched = false;
                for (auto& region : document.at("process").at("memory").at("regions")) {
                    const uint64_t base = region.at("base_address").get<uint64_t>();
                    auto& bytes = region.at("bytes").get_binary();
                    if (overlay.VirtualAddress < base ||
                        overlay.VirtualAddress - base + overlay.Bytes.size() > bytes.size()) {
                        continue;
                    }
                    std::copy(overlay.Bytes.begin(), overlay.Bytes.end(),
                              bytes.begin() + static_cast<std::ptrdiff_t>(overlay.VirtualAddress - base));
                    patched = true;
                    break;
                }
                if (!patched) {
                    SetError(error, "savestate framebuffer lies outside emulated memory");
                    return false;
                }
            }
        }
        outDocument = std::move(document);
        return true;
}

} // namespace

bool SaveNativeA32StateStreaming(
    const std::filesystem::path& path,
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    NativeA32SavestateIoResult* result,
    std::string* error) {
    const ScopedSwitchFastLoadBoost fastLoadBoost(true);
    (void)JoinPendingAsyncSavestate();
    GlobalHotSavestateCache().Invalidate(path);
    InvalidateHotRawSavestateCache(path);
    std::filesystem::path temporary;
    bool temporaryCreated = false;
    const auto cleanupTemporary = [&]() {
        if (temporaryCreated && !temporary.empty()) {
            std::error_code cleanupError;
            std::filesystem::remove(temporary, cleanupError);
            temporaryCreated = false;
        }
    };
    try {
        if (result != nullptr) {
            *result = {};
        }
        if (path.empty()) {
            SetError(error, "savestate output path is empty");
            return false;
        }
        if (!submissionQueue.IsQuiescent()) {
            SetError(error,
                     "savestate requires a quiescent native PICA boundary");
            return false;
        }
        const auto captureStarted = std::chrono::steady_clock::now();
        nlohmann::json document;
        if (!BuildSavestateDocument(compatibility, runtime, process, host,
                                    picaFrontend, submissionQueue, dspHle,
                                    /*includeMemoryBytes=*/false, document,
                                    error)) {
            return false;
        }
        const auto regionsInfo = process.Memory().Regions();
        for (const auto& overlay : runtime.GuestMemoryOverlays) {
            bool covered = false;
            for (const auto& region : regionsInfo) {
                const uint64_t base = region.BaseAddress;
                if (overlay.VirtualAddress < base ||
                    overlay.Bytes.size() > region.Size ||
                    static_cast<uint64_t>(overlay.VirtualAddress) - base >
                        region.Size - overlay.Bytes.size()) {
                    continue;
                }
                covered = true;
                break;
            }
            if (!covered) {
                SetError(error,
                         "savestate framebuffer lies outside emulated memory");
                return false;
            }
        }
        const double captureSeconds = SecondsSince(captureStarted);

        const auto encodeStarted = std::chrono::steady_clock::now();
        // Normalize host-local write_generation so semantic identity is
        // independent of redundant host writes, matching v2 behavior.
        document.at("process").at("memory").at("write_generation") = 1U;
        HangWatch::Advance();
        std::vector<uint8_t> metaBytes = nlohmann::json::to_msgpack(document);
        document = nlohmann::json();
        if (metaBytes.empty() ||
            metaBytes.size() > kMaximumStreamingMetadataBytes ||
            metaBytes.size() > std::numeric_limits<uint32_t>::max()) {
            SetError(error, "savestate metadata exceeds the supported size");
            return false;
        }

        UniqueZstdCCtx cctx(ZSTD_createCCtx());
        if (!cctx) {
            SetError(error, "could not allocate savestate compression context");
            return false;
        }
        if (const size_t levelErr = ZSTD_CCtx_setParameter(
                cctx.get(), ZSTD_c_compressionLevel, kStateCompressionLevel);
            ZSTD_isError(levelErr) != 0U) {
            SetError(error, std::string("savestate compression setup failed: ") +
                                ZSTD_getErrorName(levelErr));
            return false;
        }
        if (const size_t checksumErr = ZSTD_CCtx_setParameter(
                cctx.get(), ZSTD_c_checksumFlag, 1);
            ZSTD_isError(checksumErr) != 0U) {
            SetError(error, std::string("savestate compression setup failed: ") +
                                ZSTD_getErrorName(checksumErr));
            return false;
        }

        std::error_code directoryError;
        if (!path.parent_path().empty()) {
            std::filesystem::create_directories(path.parent_path(),
                                                directoryError);
        }
        if (directoryError) {
            SetError(error, "could not create savestate directory: " +
                                directoryError.message());
            return false;
        }

        temporary = path;
        temporary += ".tmp";
        std::vector<uint8_t> outStorage(
            std::max<size_t>(kStreamingChunkBytes, ZSTD_CStreamOutSize()));
        std::vector<uint8_t> overlayScratch;
        uint64_t runningChecksum = kFnv1a64OffsetBasis;
        uint64_t totalUncompressedBytes = 0U;
        uint64_t totalCompressedBytes = 0U;
        uint64_t bytesSinceHangTick = 0U;
        double ioSeconds = 0.0;
        {
            std::vector<char> fileIoBuffer(kSavestateIoBufferBytes);
            std::ofstream output;
            output.rdbuf()->pubsetbuf(
                fileIoBuffer.data(),
                static_cast<std::streamsize>(fileIoBuffer.size()));
            output.open(temporary, std::ios::binary | std::ios::trunc);
            temporaryCreated = true;
            StateContainerHeader placeholder{};
            placeholder.Version = kStateVersionStreaming;
            placeholder.HeaderSize = kStateHeaderSize;
            const auto placeholderHeader = EncodeStateHeader(placeholder);
            const auto headerWriteStart = std::chrono::steady_clock::now();
            if (!output ||
                !output.write(
                    reinterpret_cast<const char*>(placeholderHeader.data()),
                    static_cast<std::streamsize>(placeholderHeader.size()))) {
                output.close();
                cleanupTemporary();
                SetError(error, "could not write savestate file");
                return false;
            }
            ioSeconds += SecondsSince(headerWriteStart);

            const auto streamChunk = [&](std::span<const uint8_t> chunk,
                                         ZSTD_EndDirective mode) -> bool {
                if (!chunk.empty()) {
                    if (chunk.size() >
                        kMaximumStatePayloadBytes - totalUncompressedBytes) {
                        SetError(error,
                                 "savestate payload exceeds the supported size");
                        return false;
                    }
                    totalUncompressedBytes += chunk.size();
                    UpdateFnv1a64(runningChecksum, chunk);
                    bytesSinceHangTick += chunk.size();
                    if (bytesSinceHangTick >= kHangWatchTickIntervalBytes) {
                        HangWatch::Advance();
                        bytesSinceHangTick = 0U;
                    }
                }
                ZSTD_inBuffer inBuf{
                    chunk.empty() ? nullptr : chunk.data(),
                    chunk.size(),
                    0U,
                };
                bool finished = false;
                do {
                    ZSTD_outBuffer outBuf{
                        outStorage.data(), outStorage.size(), 0U};
                    const size_t remaining = ZSTD_compressStream2(
                        cctx.get(), &outBuf, &inBuf, mode);
                    if (ZSTD_isError(remaining) != 0U) {
                        SetError(error,
                                 std::string("savestate compression failed: ") +
                                     ZSTD_getErrorName(remaining));
                        return false;
                    }
                    if (outBuf.pos > 0U) {
                        if (outBuf.pos >
                            kMaximumStatePayloadBytes - totalCompressedBytes) {
                            SetError(error,
                                     "savestate compressed payload exceeds the "
                                     "supported size");
                            return false;
                        }
                        const auto writeStart =
                            std::chrono::steady_clock::now();
                        if (!output.write(
                                reinterpret_cast<const char*>(outStorage.data()),
                                static_cast<std::streamsize>(outBuf.pos))) {
                            SetError(error, "could not write savestate file");
                            return false;
                        }
                        ioSeconds += SecondsSince(writeStart);
                        totalCompressedBytes += outBuf.pos;
                    }
                    finished = (mode == ZSTD_e_end) ? (remaining == 0U)
                                                    : (inBuf.pos == inBuf.size);
                } while (!finished);
                return true;
            };

            // 1. Stream [u32 metadataByteSize] + metadataBytes.
            std::array<uint8_t, sizeof(uint32_t)> metaLenBytes{};
            const uint32_t metaLen = static_cast<uint32_t>(metaBytes.size());
            for (size_t index = 0U; index < metaLenBytes.size(); ++index) {
                metaLenBytes[index] =
                    static_cast<uint8_t>(metaLen >> (index * 8U));
            }
            if (!streamChunk(metaLenBytes, ZSTD_e_continue)) {
                output.close();
                cleanupTemporary();
                return false;
            }
            for (size_t offset = 0U; offset < metaBytes.size();
                 offset += kStreamingChunkBytes) {
                const size_t chunkLen =
                    std::min(kStreamingChunkBytes, metaBytes.size() - offset);
                if (!streamChunk(
                        std::span<const uint8_t>(metaBytes.data() + offset,
                                                 chunkLen),
                        ZSTD_e_continue)) {
                    output.close();
                    cleanupTemporary();
                    return false;
                }
            }
            std::vector<uint8_t>{}.swap(metaBytes);

            // 2. Stream each guest RAM region directly in 256 KiB slices.
            bool visitorFailed = false;
            size_t streamedRegionCount = 0U;
            const bool regionsOk = process.Memory().ForEachRegionBytes(
                [&](size_t index, const NativeA32MemoryRegionInfo& info,
                    std::span<const uint8_t> bytes) -> bool {
                    if (index >= regionsInfo.size() ||
                        regionsInfo[index].BaseAddress != info.BaseAddress ||
                        regionsInfo[index].Size != bytes.size()) {
                        SetError(error,
                                 "guest memory layout changed during savestate "
                                 "capture");
                        visitorFailed = true;
                        return false;
                    }
                    ++streamedRegionCount;
                    const uint64_t regionBase = info.BaseAddress;
                    const uint64_t regionEnd = regionBase + bytes.size();
                    bool regionHasOverlay = false;
                    for (const auto& overlay : runtime.GuestMemoryOverlays) {
                        if (overlay.Bytes.empty()) {
                            continue;
                        }
                        const uint64_t ovBegin = overlay.VirtualAddress;
                        const uint64_t ovEnd = ovBegin + overlay.Bytes.size();
                        if (ovBegin < regionEnd && ovEnd > regionBase) {
                            regionHasOverlay = true;
                            break;
                        }
                    }
                    for (size_t offset = 0U; offset < bytes.size();
                         offset += kStreamingChunkBytes) {
                        const size_t chunkLen =
                            std::min(kStreamingChunkBytes, bytes.size() - offset);
                        std::span<const uint8_t> slice =
                            bytes.subspan(offset, chunkLen);
                        if (regionHasOverlay) {
                            const uint64_t chunkBegin = regionBase + offset;
                            const uint64_t chunkEnd = chunkBegin + chunkLen;
                            bool chunkHasOverlay = false;
                            for (const auto& overlay :
                                 runtime.GuestMemoryOverlays) {
                                if (overlay.Bytes.empty()) {
                                    continue;
                                }
                                const uint64_t ovBegin = overlay.VirtualAddress;
                                const uint64_t ovEnd =
                                    ovBegin + overlay.Bytes.size();
                                if (ovBegin < chunkEnd && ovEnd > chunkBegin) {
                                    if (!chunkHasOverlay) {
                                        overlayScratch.resize(chunkLen);
                                        std::memcpy(overlayScratch.data(),
                                                    slice.data(), chunkLen);
                                        chunkHasOverlay = true;
                                    }
                                    const uint64_t clipBegin =
                                        std::max(chunkBegin, ovBegin);
                                    const uint64_t clipEnd =
                                        std::min(chunkEnd, ovEnd);
                                    std::memcpy(
                                        overlayScratch.data() +
                                            static_cast<size_t>(
                                                clipBegin - chunkBegin),
                                        overlay.Bytes.data() +
                                            static_cast<size_t>(
                                                clipBegin - ovBegin),
                                        static_cast<size_t>(
                                            clipEnd - clipBegin));
                                }
                            }
                            if (chunkHasOverlay) {
                                slice = std::span<const uint8_t>(
                                    overlayScratch.data(), chunkLen);
                            }
                        }
                        if (!streamChunk(slice, ZSTD_e_continue)) {
                            visitorFailed = true;
                            return false;
                        }
                    }
                    return true;
                });
            if (!regionsOk) {
                output.close();
                cleanupTemporary();
                if (!visitorFailed) {
                    SetError(error,
                             "could not materialize guest memory for savestate");
                }
                return false;
            }
            if (streamedRegionCount != regionsInfo.size()) {
                output.close();
                cleanupTemporary();
                SetError(error,
                         "guest memory region count changed during savestate "
                         "capture");
                return false;
            }

            // 3. Finalize the Zstd frame and overwrite the 40-byte header.
            if (!streamChunk({}, ZSTD_e_end)) {
                output.close();
                cleanupTemporary();
                return false;
            }
            if (totalCompressedBytes == 0U) {
                output.close();
                cleanupTemporary();
                SetError(error, "savestate compressed stream is empty");
                return false;
            }
            StateContainerHeader finalHdr{};
            finalHdr.Version = kStateVersionStreaming;
            finalHdr.HeaderSize = kStateHeaderSize;
            finalHdr.PayloadSize = totalCompressedBytes;
            finalHdr.Checksum = runningChecksum;
            finalHdr.UncompressedSize = totalUncompressedBytes;
            const auto finalHeader = EncodeStateHeader(finalHdr);
            const auto finalizeIoStart = std::chrono::steady_clock::now();
            output.seekp(0, std::ios::beg);
            if (!output ||
                !output.write(reinterpret_cast<const char*>(finalHeader.data()),
                              static_cast<std::streamsize>(finalHeader.size()))) {
                output.close();
                cleanupTemporary();
                SetError(error, "could not write final savestate header");
                return false;
            }
            output.flush();
            if (!output) {
                output.close();
                cleanupTemporary();
                SetError(error, "could not flush savestate file");
                return false;
            }
            output.close();
            ioSeconds += SecondsSince(finalizeIoStart);
        }
        const double totalEncodeAndIoSeconds = SecondsSince(encodeStarted);
        const double encodeSeconds =
            std::max(0.0, totalEncodeAndIoSeconds - ioSeconds);
        const auto replaceStart = std::chrono::steady_clock::now();
        HangWatch::Advance();
        if (!ReplaceStateFile(temporary, path, error)) {
            cleanupTemporary();
            return false;
        }
        temporaryCreated = false;
        ioSeconds += SecondsSince(replaceStart);
        HangWatch::Advance();
        if (result != nullptr) {
            result->PayloadBytes = totalUncompressedBytes;
            result->FileBytes = kStateHeaderSize + totalCompressedBytes;
            result->SemanticFingerprint = runningChecksum;
            result->CaptureSeconds = captureSeconds;
            result->EncodeSeconds = encodeSeconds;
            result->IoSeconds = ioSeconds;
        }
        return true;
    } catch (const std::exception& exception) {
        cleanupTemporary();
        SetError(error,
                 std::string("savestate capture failed: ") +
                     exception.what());
        return false;
    }
}

namespace {

// Uninitialized byte slab (malloc/free) so sparse RAM capture never pays a
// 70+ MiB zero-fill memset before memcpy overwrites every single byte.
struct UninitializedByteSlab {
    uint8_t* Ptr = nullptr;
    size_t Size = 0U;

    UninitializedByteSlab() noexcept = default;
    ~UninitializedByteSlab() noexcept { Reset(); }
    UninitializedByteSlab(const UninitializedByteSlab&) = delete;
    UninitializedByteSlab& operator=(const UninitializedByteSlab&) = delete;
    UninitializedByteSlab(UninitializedByteSlab&& other) noexcept
        : Ptr(other.Ptr), Size(other.Size) {
        other.Ptr = nullptr;
        other.Size = 0U;
    }
    UninitializedByteSlab& operator=(UninitializedByteSlab&& other) noexcept {
        if (this != &other) {
            Reset();
            Ptr = other.Ptr;
            Size = other.Size;
            other.Ptr = nullptr;
            other.Size = 0U;
        }
        return *this;
    }

    bool Allocate(size_t bytes) noexcept {
        Reset();
        if (bytes == 0U) {
            return true;
        }
        Ptr = static_cast<uint8_t*>(std::malloc(bytes));
        if (Ptr == nullptr) {
            return false;
        }
        Size = bytes;
        return true;
    }

    void Truncate(size_t usedBytes) noexcept {
        if (usedBytes == 0U) {
            Reset();
            return;
        }
        if (usedBytes < Size && Ptr != nullptr) {
            if (void* shrunk = std::realloc(Ptr, usedBytes); shrunk != nullptr) {
                Ptr = static_cast<uint8_t*>(shrunk);
            }
            Size = usedBytes;
        }
    }

    void Reset() noexcept {
        if (Ptr != nullptr) {
            std::free(Ptr);
            Ptr = nullptr;
        }
        Size = 0U;
    }

    [[nodiscard]] const uint8_t* data() const noexcept { return Ptr; }
    [[nodiscard]] uint8_t* data() noexcept { return Ptr; }
    [[nodiscard]] size_t size() const noexcept { return Size; }
};

uint64_t CachedImmutableCodeHash(const NativeA32MemoryRegionInfo& info,
                                 std::span<const uint8_t> bytes) noexcept {
    // Only cache strictly executable .text segments (guaranteed immutable for
    // the life of the process). .rodata may be hook-patched, so hash directly
    // or skip re-hashing unchanged pointer+length executable images.
    if (info.Executable) {
        struct Entry {
            const uint8_t* Data = nullptr;
            uint32_t BaseAddress = 0U;
            size_t Size = 0U;
            uint64_t FirstWord = 0U;
            uint64_t LastWord = 0U;
            uint64_t Hash = 0U;
        };
        static std::mutex cacheMutex;
        static std::vector<Entry> cache;
        uint64_t firstWord = 0U;
        uint64_t lastWord = 0U;
        if (bytes.size() >= 8U) {
            std::memcpy(&firstWord, bytes.data(), 8U);
            std::memcpy(&lastWord, bytes.data() + bytes.size() - 8U, 8U);
        }
        {
            std::scoped_lock lock(cacheMutex);
            for (const auto& entry : cache) {
                if (entry.Data == bytes.data() &&
                    entry.BaseAddress == info.BaseAddress &&
                    entry.Size == bytes.size() &&
                    entry.FirstWord == firstWord &&
                    entry.LastWord == lastWord) {
                    return entry.Hash;
                }
            }
        }
        const uint64_t computed = Fnv1a64(bytes);
        {
            std::scoped_lock lock(cacheMutex);
            if (cache.size() < 16U) {
                cache.push_back({bytes.data(), info.BaseAddress, bytes.size(),
                                 firstWord, lastWord, computed});
            }
        }
        return computed;
    }
    return Fnv1a64(bytes);
}

struct CapturedV4RegionSnapshot {
    bool ReadOnlyOmitted = false;
    uint64_t RegionHash64 = 0U;
    size_t RegionSize = 0U;
    std::vector<uint8_t> Bitset;
    UninitializedByteSlab NonZeroPageBytes;
};

struct CapturedV4SavestateSnapshot {
    nlohmann::json DeferredDocument;
    std::vector<uint8_t> MetaBytes;
    uint64_t MetaRawSize = 0U;
    uint64_t MetaHash64 = 0U;
    uint64_t TotalRawRamBytes = 0U;
    uint32_t RamRegionCount = 0U;
    bool AnyReadOnlyOmitted = false;
    std::vector<CapturedV4RegionSnapshot> Regions;
};

constexpr size_t kMaxHotRawSavestateBytes = size_t{72U} << 20U;

size_t SnapshotStoredRamBytes(
    const CapturedV4SavestateSnapshot& snapshot) noexcept {
    size_t total = snapshot.MetaBytes.size();
    for (const auto& region : snapshot.Regions) {
        total += region.Bitset.size() + region.NonZeroPageBytes.size();
    }
    return total;
}

struct HotRawSavestateCacheEntry {
    std::filesystem::path NormalizedPath;
    bool FlushPending = false;
    uint64_t FileSize = 0U;
    int64_t LastWriteTimeTicks = 0;
    std::shared_ptr<const CapturedV4SavestateSnapshot> Snapshot;
};

struct HotRawSavestateCache {
    std::mutex Mutex;
    std::optional<HotRawSavestateCacheEntry> Slot;

    bool StorePending(
        const std::filesystem::path& path,
        std::shared_ptr<const CapturedV4SavestateSnapshot> snapshot) {
        if (!snapshot ||
            SnapshotStoredRamBytes(*snapshot) > kMaxHotRawSavestateBytes) {
            return false;
        }
        auto norm = path.lexically_normal();
        std::scoped_lock lock(Mutex);
        Slot = HotRawSavestateCacheEntry{
            std::move(norm),
            true,
            0U,
            0,
            std::move(snapshot),
        };
        return true;
    }

    bool StoreFlushed(
        const std::filesystem::path& path,
        std::shared_ptr<const CapturedV4SavestateSnapshot> snapshot,
        bool onlyIfMatchingPending) {
        if (!snapshot ||
            SnapshotStoredRamBytes(*snapshot) > kMaxHotRawSavestateBytes) {
            return false;
        }
        std::filesystem::path norm;
        uint64_t sz = 0U;
        int64_t mtimeTicks = 0;
        if (!HotSavestateCache::StatFileKey(path, norm, sz, mtimeTicks)) {
            return false;
        }
        std::scoped_lock lock(Mutex);
        if (onlyIfMatchingPending) {
            if (!Slot.has_value() || Slot->Snapshot.get() != snapshot.get() ||
                Slot->NormalizedPath != norm) {
                return false;
            }
        }
        Slot = HotRawSavestateCacheEntry{
            std::move(norm),
            false,
            sz,
            mtimeTicks,
            std::move(snapshot),
        };
        return true;
    }

    void InvalidateIfMatching(
        const std::filesystem::path& path,
        const std::shared_ptr<const CapturedV4SavestateSnapshot>& snapshot) {
        const auto norm = path.lexically_normal();
        std::scoped_lock lock(Mutex);
        if (Slot.has_value() && Slot->NormalizedPath == norm &&
            Slot->Snapshot.get() == snapshot.get()) {
            Slot.reset();
        }
    }

    std::shared_ptr<const CapturedV4SavestateSnapshot> LookupPending(
        const std::filesystem::path& path) {
        const auto norm = path.lexically_normal();
        std::scoped_lock lock(Mutex);
        if (!Slot.has_value() || !Slot->FlushPending ||
            Slot->NormalizedPath != norm || !Slot->Snapshot) {
            return nullptr;
        }
        return Slot->Snapshot;
    }

    std::shared_ptr<const CapturedV4SavestateSnapshot> Lookup(
        const std::filesystem::path& path, uint64_t* outFileSize = nullptr) {
        std::filesystem::path norm;
        uint64_t sz = 0U;
        int64_t mtimeTicks = 0;
        if (!HotSavestateCache::StatFileKey(path, norm, sz, mtimeTicks)) {
            return nullptr;
        }
        std::scoped_lock lock(Mutex);
        if (!Slot.has_value() || Slot->FlushPending ||
            Slot->NormalizedPath != norm || Slot->FileSize != sz ||
            Slot->LastWriteTimeTicks != mtimeTicks || !Slot->Snapshot) {
            return nullptr;
        }
        if (outFileSize != nullptr) {
            *outFileSize = sz;
        }
        return Slot->Snapshot;
    }

    void Invalidate(const std::filesystem::path& path) {
        const auto norm = path.lexically_normal();
        std::scoped_lock lock(Mutex);
        if (Slot.has_value() && Slot->NormalizedPath == norm) {
            Slot.reset();
        }
    }

    void Clear() {
        std::scoped_lock lock(Mutex);
        Slot.reset();
    }
};

HotRawSavestateCache& GlobalHotRawSavestateCache() noexcept {
    static HotRawSavestateCache cache;
    return cache;
}

void InvalidateHotRawSavestateCache(const std::filesystem::path& path) {
    GlobalHotRawSavestateCache().Invalidate(path);
}

void ClearHotRawSavestateCache() noexcept {
    GlobalHotRawSavestateCache().Clear();
}

// Pages per unit of work: a multiple of 8, so that every unit owns whole
// bytes of the page bitset and no two threads write the same byte.
constexpr size_t kParallelCaptureChunkPages = 256U;
#if !defined(__SWITCH__)
// Regions at least this large are scanned and copied by the calling thread
// plus helper threads (CaptureNonZeroPagesParallel). Smaller ones keep the
// single L1-hot pass: starting threads would cost more than it saves.
constexpr size_t kParallelCaptureMinimumBytes = size_t{8U} * 1024U * 1024U;
constexpr unsigned kParallelCaptureHelperThreads = 3U;
#endif

// Runs work() on the calling thread and on up to `helpers` more threads, and
// returns once all of them are done. A thread that cannot be started is
// simply not used: work() claims its units from a shared counter, so the
// threads that do run finish everything.
template <typename Work>
void RunOnCallerAndHelpers(unsigned helpers, const Work& work) {
    std::vector<std::thread> threads;
    threads.reserve(helpers);
    for (unsigned index = 0U; index < helpers; ++index) {
        try {
            threads.emplace_back([&work]() { work(); });
        } catch (const std::exception&) {
            break;
        }
    }
    work();
    for (auto& thread : threads) {
        thread.join();
    }
}

// The page bitset and the packed non-zero pages of `bytes`, exactly as the
// serial pass produces them: bit p of `bitset` is set when page p has a
// non-zero byte, and `out` holds those pages in order (the last page of the
// region may be short). `out` must hold bytes.size() bytes. Pass 1 marks the
// pages and counts each unit's packed size; pass 2 copies every unit to the
// offset its predecessors add up to.
size_t CaptureNonZeroPagesParallel(std::span<const uint8_t> bytes,
                                   std::vector<uint8_t>& bitset,
                                   uint8_t* out, unsigned helpers) {
    const size_t pageSize = kStateV4PageSize;
    const size_t pageCount = bytes.empty() ? 0U : ((bytes.size() - 1U) / pageSize) + 1U;
    bitset.assign((pageCount + 7U) / 8U, 0U);
    if (pageCount == 0U) {
        return 0U;
    }
    const size_t chunkCount = ((pageCount - 1U) / kParallelCaptureChunkPages) + 1U;
    std::vector<size_t> chunkOffsets(chunkCount + 1U, 0U);
    std::atomic<size_t> nextChunk{0U};
    const auto markChunks = [&]() {
        for (;;) {
            const size_t chunk = nextChunk.fetch_add(1U, std::memory_order_relaxed);
            if (chunk >= chunkCount) {
                return;
            }
            const size_t firstPage = chunk * kParallelCaptureChunkPages;
            const size_t endPage = std::min(pageCount, firstPage + kParallelCaptureChunkPages);
            size_t packed = 0U;
            for (size_t page = firstPage; page < endPage; ++page) {
                const size_t pageStart = page * pageSize;
                const size_t pageLen = std::min(pageSize, bytes.size() - pageStart);
                if (!IsAllZeroPage(bytes.subspan(pageStart, pageLen))) {
                    bitset[page >> 3U] |= static_cast<uint8_t>(1U << (page & 7U));
                    packed += pageLen;
                }
            }
            chunkOffsets[chunk + 1U] = packed;
        }
    };
    RunOnCallerAndHelpers(helpers, markChunks);
    for (size_t chunk = 0U; chunk < chunkCount; ++chunk) {
        chunkOffsets[chunk + 1U] += chunkOffsets[chunk];
    }
    nextChunk.store(0U, std::memory_order_relaxed);
    const auto copyChunks = [&]() {
        for (;;) {
            const size_t chunk = nextChunk.fetch_add(1U, std::memory_order_relaxed);
            if (chunk >= chunkCount) {
                return;
            }
            const size_t firstPage = chunk * kParallelCaptureChunkPages;
            const size_t endPage = std::min(pageCount, firstPage + kParallelCaptureChunkPages);
            size_t cursor = chunkOffsets[chunk];
            for (size_t page = firstPage; page < endPage; ++page) {
                if ((bitset[page >> 3U] & static_cast<uint8_t>(1U << (page & 7U))) == 0U) {
                    continue;
                }
                const size_t pageStart = page * pageSize;
                const size_t pageLen = std::min(pageSize, bytes.size() - pageStart);
                std::memcpy(out + cursor, bytes.data() + pageStart, pageLen);
                cursor += pageLen;
            }
        }
    };
    RunOnCallerAndHelpers(helpers, copyChunks);
    return chunkOffsets[chunkCount];
}

bool CaptureV4SavestateSnapshot(
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    CapturedV4SavestateSnapshot& outSnapshot,
    std::string* error,
    bool deferMetaEncode = false) {
    outSnapshot = {};
    nlohmann::json document;
#if defined(__SWITCH__)
    constexpr bool kIncludeSubmissionSoftCaches = false;
#else
    constexpr bool kIncludeSubmissionSoftCaches = true;
#endif
    if (!BuildSavestateDocument(compatibility, runtime, process, host,
                                picaFrontend, submissionQueue, dspHle,
                                /*includeMemoryBytes=*/false, document, error,
                                kIncludeSubmissionSoftCaches)) {
        return false;
    }
    const auto regionsInfo = process.Memory().Regions();
    if (regionsInfo.size() > std::numeric_limits<uint32_t>::max()) {
        SetError(error, "savestate has too many guest memory regions");
        return false;
    }
    uint64_t totalRawRamBytes = 0U;
    for (const auto& region : regionsInfo) {
        if (region.Size > kMaximumStatePayloadBytes - totalRawRamBytes) {
            SetError(error, "savestate RAM exceeds the supported size");
            return false;
        }
        totalRawRamBytes += region.Size;
    }
    for (const auto& overlay : runtime.GuestMemoryOverlays) {
        bool covered = false;
        for (const auto& region : regionsInfo) {
            const uint64_t base = region.BaseAddress;
            if (overlay.VirtualAddress < base ||
                overlay.Bytes.size() > region.Size ||
                static_cast<uint64_t>(overlay.VirtualAddress) - base >
                    region.Size - overlay.Bytes.size()) {
                continue;
            }
            covered = true;
            break;
        }
        if (!covered) {
            SetError(error,
                     "savestate framebuffer lies outside emulated memory");
            return false;
        }
    }

    outSnapshot.TotalRawRamBytes = totalRawRamBytes;
    outSnapshot.RamRegionCount = static_cast<uint32_t>(regionsInfo.size());
    outSnapshot.Regions.resize(regionsInfo.size());

    auto& encodedRegions = document.at("process").at("memory").at("regions");
    std::array<uint8_t, kStateV4PageSize> pageScratch{};
    bool visitorFailed = false;
    size_t capturedRegionCount = 0U;
    const bool regionsOk = process.Memory().ForEachRegionBytes(
        [&](size_t index, const NativeA32MemoryRegionInfo& info,
            std::span<const uint8_t> bytes) -> bool {
            if (index >= regionsInfo.size() ||
                regionsInfo[index].BaseAddress != info.BaseAddress ||
                regionsInfo[index].Size != bytes.size()) {
                SetError(error,
                         "guest memory layout changed during savestate capture");
                visitorFailed = true;
                return false;
            }
            ++capturedRegionCount;
            auto& dst = outSnapshot.Regions[index];
            dst.RegionSize = bytes.size();
            if (bytes.empty()) {
                return true;
            }
            const uint64_t regionBase = info.BaseAddress;
            const uint64_t regionEnd = regionBase + bytes.size();
            bool regionHasOverlay = false;
            for (const auto& overlay : runtime.GuestMemoryOverlays) {
                if (overlay.Bytes.empty()) {
                    continue;
                }
                const uint64_t ovBegin = overlay.VirtualAddress;
                const uint64_t ovEnd = ovBegin + overlay.Bytes.size();
                if (ovBegin < regionEnd && ovEnd > regionBase) {
                    regionHasOverlay = true;
                    break;
                }
            }

            // Skip truly immutable static code/rodata segments when no overlay
            // targets them: store FNV-1a-64 hash in metadata and verify on load.
            // Host-updated read-only regions (shared_memory:hid, ctr_shared_page,
            // etc.) are always serialized so live input/clock ticks never cause
            // a read-only hash mismatch on load.
            if (IsImmutableStaticCodeRegion(info) && !regionHasOverlay) {
                dst.ReadOnlyOmitted = true;
                // Skip byte-by-byte FNV-1a on hook-patched .rodata during fast
                // async saves (verified by base/size on load); cache immutable
                // executable .text hash once per process.
                dst.RegionHash64 =
                    (!info.Executable && info.Name == "rodata")
                        ? uint64_t{0U}
                        : CachedImmutableCodeHash(info, bytes);
                encodedRegions[index]["stored_bytes"] = uint64_t{0U};
                encodedRegions[index]["region_hash64"] = dst.RegionHash64;
                encodedRegions[index]["read_only_omitted"] = true;
                outSnapshot.AnyReadOnlyOmitted = true;
                return true;
            }

            const size_t pageSize = kStateV4PageSize;
            const size_t pageCount = ((bytes.size() - 1U) / pageSize) + 1U;
            const size_t bitsetBytes = (pageCount + 7U) / 8U;
            dst.Bitset.assign(bitsetBytes, 0U);

            const auto pageSpanWithOverlays =
                [&](size_t pageStart,
                    size_t pageLen) -> std::span<const uint8_t> {
                std::span<const uint8_t> slice =
                    bytes.subspan(pageStart, pageLen);
                if (!regionHasOverlay) {
                    return slice;
                }
                const uint64_t pgBegin = regionBase + pageStart;
                const uint64_t pgEnd = pgBegin + pageLen;
                bool patched = false;
                for (const auto& overlay : runtime.GuestMemoryOverlays) {
                    if (overlay.Bytes.empty()) {
                        continue;
                    }
                    const uint64_t ovBegin = overlay.VirtualAddress;
                    const uint64_t ovEnd = ovBegin + overlay.Bytes.size();
                    if (ovBegin < pgEnd && ovEnd > pgBegin) {
                        if (!patched) {
                            std::memcpy(pageScratch.data(), slice.data(),
                                        pageLen);
                            patched = true;
                        }
                        const uint64_t clipBegin = std::max(pgBegin, ovBegin);
                        const uint64_t clipEnd = std::min(pgEnd, ovEnd);
                        std::memcpy(
                            pageScratch.data() +
                                static_cast<size_t>(clipBegin - pgBegin),
                            overlay.Bytes.data() +
                                static_cast<size_t>(clipBegin - ovBegin),
                            static_cast<size_t>(clipEnd - clipBegin));
                    }
                }
                return patched
                           ? std::span<const uint8_t>(pageScratch.data(),
                                                      pageLen)
                           : slice;
            };

            // Single-pass L1-hot scan + uninitialized copy: allocate once
            // without zero-fill, test each 4 KiB page with NEON, and copy
            // non-zero pages immediately while still resident in L1 cache.
            if (!dst.NonZeroPageBytes.Allocate(bytes.size())) {
                SetError(error, "out of memory capturing savestate region");
                visitorFailed = true;
                return false;
            }
            size_t writeCursor = 0U;
#if !defined(__SWITCH__)
            if (!regionHasOverlay && bytes.size() >= kParallelCaptureMinimumBytes) {
                // On desktop, split large non-overlaid regions across helper
                // cores. On Switch, spawning 0x3B pthreads allocates 4 MiB
                // stacks and priority-inverts the 0x2C game thread in join(),
                // while the single-pass L1-hot NEON scan+copy below runs in a
                // single DRAM read pass.
                writeCursor = CaptureNonZeroPagesParallel(
                    bytes, dst.Bitset, dst.NonZeroPageBytes.data(),
                    kParallelCaptureHelperThreads);
                dst.NonZeroPageBytes.Truncate(writeCursor);
                return true;
            }
#endif
            for (size_t p = 0U; p < pageCount; ++p) {
#if defined(__GNUC__) || defined(__clang__)
                if (p + 1U < pageCount) {
                    const size_t nextStart = (p + 1U) * pageSize;
                    __builtin_prefetch(bytes.data() + nextStart, 0, 0);
                    if (nextStart + 512U < bytes.size()) {
                        __builtin_prefetch(bytes.data() + nextStart + 512U, 0, 0);
                    }
                }
#endif
                const size_t pageStart = p * pageSize;
                const size_t pageLen =
                    std::min(pageSize, bytes.size() - pageStart);
                const auto pageSpan = pageSpanWithOverlays(pageStart, pageLen);
                if (!IsAllZeroPage(pageSpan)) {
                    dst.Bitset[p >> 3U] |= static_cast<uint8_t>(1U << (p & 7U));
                    std::memcpy(dst.NonZeroPageBytes.data() + writeCursor,
                                pageSpan.data(), pageLen);
                    writeCursor += pageLen;
                }
            }
            dst.NonZeroPageBytes.Truncate(writeCursor);
            return true;
        });
    if (!regionsOk) {
        if (!visitorFailed) {
            SetError(error,
                     "could not materialize guest memory for savestate");
        }
        return false;
    }
    if (capturedRegionCount != regionsInfo.size()) {
        SetError(error,
                 "guest memory region count changed during savestate capture");
        return false;
    }

    document.at("process").at("memory").at("write_generation") = 1U;
    if (deferMetaEncode) {
        outSnapshot.DeferredDocument = std::move(document);
        outSnapshot.MetaRawSize = 0U;
        outSnapshot.MetaHash64 = 0U;
        return true;
    }
    HangWatch::Advance();
    outSnapshot.MetaBytes = nlohmann::json::to_msgpack(document);
    if (outSnapshot.MetaBytes.empty() ||
        outSnapshot.MetaBytes.size() > kMaximumStreamingMetadataBytes) {
        SetError(error, "savestate metadata exceeds the supported size");
        return false;
    }
    outSnapshot.DeferredDocument = std::move(document);
    outSnapshot.MetaRawSize = outSnapshot.MetaBytes.size();
    outSnapshot.MetaHash64 = Fnv1a64(outSnapshot.MetaBytes);
    return true;
}

bool FlushV4SavestateSnapshotToDisk(
    const std::filesystem::path& path,
    const CapturedV4SavestateSnapshot& snapshot,
    bool tickHangWatch,
    bool cacheCompressedFile,
    uint64_t* outFileBytes,
    uint64_t* outSemanticFingerprint,
    double* outEncodeSeconds,
    double* outIoSeconds,
    std::string* error) {
    std::filesystem::path temporary;
    bool temporaryCreated = false;
    const auto cleanupTemporary = [&]() {
        if (temporaryCreated && !temporary.empty()) {
            std::error_code cleanupError;
            std::filesystem::remove(temporary, cleanupError);
            temporaryCreated = false;
        }
    };
    const auto encodeStarted = std::chrono::steady_clock::now();

    std::vector<uint8_t> encodedMetaStorage;
    std::span<const uint8_t> metaSpan = snapshot.MetaBytes;
    uint64_t metaRawSize = snapshot.MetaRawSize;
    uint64_t metaHash64 = snapshot.MetaHash64;
    if (metaSpan.empty() && !snapshot.DeferredDocument.is_null()) {
        encodedMetaStorage = nlohmann::json::to_msgpack(snapshot.DeferredDocument);
        if (encodedMetaStorage.empty() ||
            encodedMetaStorage.size() > kMaximumStreamingMetadataBytes) {
            SetError(error, "savestate metadata exceeds the supported size");
            return false;
        }
        metaSpan = encodedMetaStorage;
        metaRawSize = encodedMetaStorage.size();
        metaHash64 = Fnv1a64(encodedMetaStorage);
    }

    UniqueZstdCCtx cctx(ZSTD_createCCtx());
    if (!cctx) {
        SetError(error, "could not allocate savestate compression context");
        return false;
    }
    if (const size_t levelErr = ZSTD_CCtx_setParameter(
            cctx.get(), ZSTD_c_compressionLevel, kStateFastCompressionLevel);
        ZSTD_isError(levelErr) != 0U) {
        SetError(error, std::string("savestate compression setup failed: ") +
                            ZSTD_getErrorName(levelErr));
        return false;
    }
    if (const size_t checksumErr =
            ZSTD_CCtx_setParameter(cctx.get(), ZSTD_c_checksumFlag, 1);
        ZSTD_isError(checksumErr) != 0U) {
        SetError(error, std::string("savestate compression setup failed: ") +
                            ZSTD_getErrorName(checksumErr));
        return false;
    }
    // Enable 2 Zstd worker threads when supported; single-threaded builds
    // ignore this cleanly and stay on the caller/background worker thread.
    (void)ZSTD_CCtx_setParameter(cctx.get(), ZSTD_c_nbWorkers, 2);

    auto compressedFile = std::make_shared<std::vector<uint8_t>>();
    compressedFile->reserve(kStateV4HeaderSize + (2U << 20U));
    compressedFile->resize(kStateV4HeaderSize, 0U);

    std::vector<uint8_t> outStorage(
        std::max<size_t>(kStreamingChunkBytes, ZSTD_CStreamOutSize()));
    uint64_t metaCompSize = 0U;
    uint64_t ramCompSize = 0U;
    uint64_t bytesSinceHangTick = 0U;
    std::array<uint8_t, 4> ramTrailer{};

    const auto streamToBuffer = [&](std::span<const uint8_t> chunk,
                                    ZSTD_EndDirective mode,
                                    uint64_t& frameCompBytes,
                                    bool trackTrailer) -> bool {
        if (tickHangWatch && !chunk.empty()) {
            bytesSinceHangTick += chunk.size();
            if (bytesSinceHangTick >= kHangWatchTickIntervalBytes) {
                HangWatch::Advance();
                bytesSinceHangTick = 0U;
            }
        }
        ZSTD_inBuffer inBuf{
            chunk.empty() ? nullptr : chunk.data(),
            chunk.size(),
            0U,
        };
        bool finished = false;
        do {
            ZSTD_outBuffer outBuf{outStorage.data(), outStorage.size(), 0U};
            const size_t remaining =
                ZSTD_compressStream2(cctx.get(), &outBuf, &inBuf, mode);
            if (ZSTD_isError(remaining) != 0U) {
                SetError(error, std::string("savestate compression failed: ") +
                                    ZSTD_getErrorName(remaining));
                return false;
            }
            if (outBuf.pos > 0U) {
                if (outBuf.pos > kMaximumStatePayloadBytes - frameCompBytes) {
                    SetError(error,
                             "savestate compressed payload exceeds the "
                             "supported size");
                    return false;
                }
                if (trackTrailer) {
                    if (outBuf.pos >= 4U) {
                        std::memcpy(ramTrailer.data(),
                                    outStorage.data() + outBuf.pos - 4U, 4U);
                    } else {
                        const size_t keep = 4U - outBuf.pos;
                        std::memmove(ramTrailer.data(),
                                     ramTrailer.data() + outBuf.pos, keep);
                        std::memcpy(ramTrailer.data() + keep, outStorage.data(),
                                    outBuf.pos);
                    }
                }
                compressedFile->insert(compressedFile->end(), outStorage.data(),
                                       outStorage.data() + outBuf.pos);
                frameCompBytes += outBuf.pos;
            }
            finished = (mode == ZSTD_e_end) ? (remaining == 0U)
                                            : (inBuf.pos == inBuf.size);
        } while (!finished);
        return true;
    };

    // Frame 1: independent Zstd frame for metadata (with XXH64 checksum).
    for (size_t offset = 0U; offset < metaSpan.size();
         offset += kStreamingChunkBytes) {
        const size_t chunkLen =
            std::min(kStreamingChunkBytes, metaSpan.size() - offset);
        if (!streamToBuffer(metaSpan.subspan(offset, chunkLen),
                            ZSTD_e_continue, metaCompSize, false)) {
            return false;
        }
    }
    if (!streamToBuffer({}, ZSTD_e_end, metaCompSize, false)) {
        return false;
    }
    std::vector<uint8_t>{}.swap(encodedMetaStorage);

    if (const size_t resetErr =
            ZSTD_CCtx_reset(cctx.get(), ZSTD_reset_session_only);
        ZSTD_isError(resetErr) != 0U) {
        SetError(error, std::string("savestate compression reset failed: ") +
                            ZSTD_getErrorName(resetErr));
        return false;
    }

    // Frame 2: sparse 4 KiB-paged writable guest RAM (skipping verified RO).
    for (const auto& region : snapshot.Regions) {
        if (region.ReadOnlyOmitted || region.RegionSize == 0U) {
            continue;
        }
        if (!streamToBuffer(region.Bitset, ZSTD_e_continue, ramCompSize,
                            true)) {
            return false;
        }
        for (size_t off = 0U; off < region.NonZeroPageBytes.size();
             off += kStreamingChunkBytes) {
            const size_t chunkLen = std::min(
                kStreamingChunkBytes, region.NonZeroPageBytes.size() - off);
            if (!streamToBuffer(
                    std::span<const uint8_t>(
                        region.NonZeroPageBytes.data() + off, chunkLen),
                    ZSTD_e_continue, ramCompSize, true)) {
                return false;
            }
        }
    }

    if (!streamToBuffer({}, ZSTD_e_end, ramCompSize, true)) {
        return false;
    }
    std::vector<uint8_t>{}.swap(outStorage);
    cctx.reset();

    if (metaCompSize == 0U || ramCompSize == 0U) {
        SetError(error, "savestate compressed stream is empty");
        return false;
    }

    StateContainerHeader finalHdr{};
    finalHdr.Version = kStateVersionFastStreaming;
    finalHdr.HeaderSize = kStateV4HeaderSize;
    finalHdr.Flags =
        kStateV4FlagSparsePages |
        (snapshot.AnyReadOnlyOmitted ? kStateV4FlagSkipReadOnlyRegions : 0U);
    finalHdr.PageSize = kStateV4PageSize;
    finalHdr.RamRegionCount = snapshot.RamRegionCount;
    finalHdr.Reserved = 0U;
    finalHdr.MetaRawSize = metaRawSize;
    finalHdr.MetaCompSize = metaCompSize;
    finalHdr.RamCompSize = ramCompSize;
    finalHdr.TotalRawRamBytes = snapshot.TotalRawRamBytes;
    const auto finalHeaderBytes = EncodeStateHeaderV4(finalHdr);
    std::memcpy(compressedFile->data(), finalHeaderBytes.data(),
                finalHeaderBytes.size());

    const double encodeSeconds = SecondsSince(encodeStarted);
    const auto ioStarted = std::chrono::steady_clock::now();

    std::error_code directoryError;
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path(), directoryError);
    }
    if (directoryError) {
        SetError(error, "could not create savestate directory: " +
                            directoryError.message());
        return false;
    }

    temporary = path;
    temporary += ".tmp";
    {
        std::vector<char> fileIoBuffer(kSavestateIoBufferBytes);
        std::ofstream output;
        output.rdbuf()->pubsetbuf(
            fileIoBuffer.data(),
            static_cast<std::streamsize>(fileIoBuffer.size()));
        output.open(temporary, std::ios::binary | std::ios::trunc);
        temporaryCreated = true;
        if (!output ||
            !output.write(
                reinterpret_cast<const char*>(compressedFile->data()),
                static_cast<std::streamsize>(compressedFile->size()))) {
            output.close();
            cleanupTemporary();
            SetError(error, "could not write savestate file");
            return false;
        }
        output.flush();
        if (!output) {
            output.close();
            cleanupTemporary();
            SetError(error, "could not flush savestate file");
            return false;
        }
        output.close();
    }
    if (tickHangWatch) {
        HangWatch::Advance();
    }
    if (!ReplaceStateFile(temporary, path, error)) {
        cleanupTemporary();
        return false;
    }
    temporaryCreated = false;
    const double ioSeconds = SecondsSince(ioStarted);

    const uint64_t finalFileBytes = compressedFile->size();
    if (cacheCompressedFile) {
        GlobalHotSavestateCache().Store(path, std::move(compressedFile));
    }

    uint64_t semanticFingerprint = metaHash64;
    UpdateFnv1a64(semanticFingerprint, ramTrailer);
    if (outFileBytes != nullptr) {
        *outFileBytes = finalFileBytes;
    }
    if (outSemanticFingerprint != nullptr) {
        *outSemanticFingerprint = semanticFingerprint;
    }
    if (outEncodeSeconds != nullptr) {
        *outEncodeSeconds = encodeSeconds;
    }
    if (outIoSeconds != nullptr) {
        *outIoSeconds = ioSeconds;
    }
    return true;
}

} // namespace

bool IsAsyncSavestatePending() noexcept {
    return GlobalAsyncSavestate().IsPending();
}

bool JoinPendingAsyncSavestate(std::string* error) noexcept {
    return GlobalAsyncSavestate().Join(error);
}

bool ConsumeAsyncSavestateCompleted(bool* outSuccess,
                                    std::string* outError) noexcept {
    return GlobalAsyncSavestate().ConsumeCompleted(outSuccess, outError);
}

void ClearHotSavestateCache() noexcept {
    GlobalHotSavestateCache().Clear();
    ClearHotRawSavestateCache();
}

size_t CaptureSavestateNonZeroPagesForTest(std::span<const uint8_t> bytes,
                                           bool parallel, unsigned helpers,
                                           std::vector<uint8_t>& bitset,
                                           std::vector<uint8_t>& packed) {
    packed.assign(bytes.size(), 0xA5U);
    size_t written = 0U;
    if (parallel) {
        written = CaptureNonZeroPagesParallel(bytes, bitset, packed.data(), helpers);
    } else {
        const size_t pageSize = kStateV4PageSize;
        const size_t pageCount = bytes.empty() ? 0U : ((bytes.size() - 1U) / pageSize) + 1U;
        bitset.assign((pageCount + 7U) / 8U, 0U);
        for (size_t page = 0U; page < pageCount; ++page) {
            const size_t pageStart = page * pageSize;
            const size_t pageLen = std::min(pageSize, bytes.size() - pageStart);
            if (!IsAllZeroPage(bytes.subspan(pageStart, pageLen))) {
                bitset[page >> 3U] |= static_cast<uint8_t>(1U << (page & 7U));
                std::memcpy(packed.data() + written, bytes.data() + pageStart, pageLen);
                written += pageLen;
            }
        }
    }
    packed.resize(written);
    return written;
}

bool SaveNativeA32StateFastStreaming(
    const std::filesystem::path& path,
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    NativeA32SavestateIoResult* result,
    std::string* error) {
    const ScopedSwitchFastLoadBoost fastLoadBoost(true);
    (void)JoinPendingAsyncSavestate();
    GlobalHotSavestateCache().Invalidate(path);
    InvalidateHotRawSavestateCache(path);
    try {
        if (result != nullptr) {
            *result = {};
        }
        if (path.empty()) {
            SetError(error, "savestate output path is empty");
            return false;
        }
        if (!submissionQueue.IsQuiescent()) {
            SetError(error,
                     "savestate requires a quiescent native PICA boundary");
            return false;
        }
        const auto captureStarted = std::chrono::steady_clock::now();
        CapturedV4SavestateSnapshot snapshot;
        if (!CaptureV4SavestateSnapshot(compatibility, runtime, process, host,
                                        picaFrontend, submissionQueue, dspHle,
                                        snapshot, error)) {
            return false;
        }
        const double captureSeconds = SecondsSince(captureStarted);
        const uint64_t payloadBytes =
            snapshot.MetaRawSize + snapshot.TotalRawRamBytes;

        auto sharedSnapshot = std::make_shared<const CapturedV4SavestateSnapshot>(
            std::move(snapshot));
        const bool canRawCache =
            SnapshotStoredRamBytes(*sharedSnapshot) <= kMaxHotRawSavestateBytes;

        uint64_t fileBytes = 0U;
        uint64_t semanticFingerprint = 0U;
        double encodeSeconds = 0.0;
        double ioSeconds = 0.0;
        if (!FlushV4SavestateSnapshotToDisk(
                path, *sharedSnapshot, /*tickHangWatch=*/true,
                /*cacheCompressedFile=*/!canRawCache, &fileBytes,
                &semanticFingerprint, &encodeSeconds, &ioSeconds, error)) {
            return false;
        }
        if (canRawCache) {
            GlobalHotRawSavestateCache().StoreFlushed(
                path, std::move(sharedSnapshot),
                /*onlyIfMatchingPending=*/false);
            GlobalHotSavestateCache().Invalidate(path);
        }
        HangWatch::Advance();
        if (result != nullptr) {
            result->PayloadBytes = payloadBytes;
            result->FileBytes = fileBytes;
            result->SemanticFingerprint = semanticFingerprint;
            result->CaptureSeconds = captureSeconds;
            result->EncodeSeconds = encodeSeconds;
            result->IoSeconds = ioSeconds;
        }
        return true;
    } catch (const std::exception& exception) {
        SetError(error,
                 std::string("savestate capture failed: ") + exception.what());
        return false;
    }
}

bool SaveNativeA32StateFastStreamingAsync(
    const std::filesystem::path& path,
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    NativeA32SavestateIoResult* result,
    std::string* error) {
    const ScopedSwitchFastLoadBoost fastLoadBoost(true);
    (void)JoinPendingAsyncSavestate();
    GlobalHotSavestateCache().Invalidate(path);
    InvalidateHotRawSavestateCache(path);
    try {
        if (result != nullptr) {
            *result = {};
        }
        if (path.empty()) {
            SetError(error, "savestate output path is empty");
            return false;
        }
        if (!submissionQueue.IsQuiescent()) {
            SetError(error,
                     "savestate requires a quiescent native PICA boundary");
            return false;
        }
        const auto captureStarted = std::chrono::steady_clock::now();
        CapturedV4SavestateSnapshot snapshot;
        if (!CaptureV4SavestateSnapshot(compatibility, runtime, process, host,
                                        picaFrontend, submissionQueue, dspHle,
                                        snapshot, error,
                                        /*deferMetaEncode=*/true)) {
            return false;
        }
        const double captureSeconds = SecondsSince(captureStarted);
        const uint64_t payloadBytes =
            snapshot.MetaRawSize + snapshot.TotalRawRamBytes;
        const uint64_t initialFingerprint = snapshot.MetaHash64;

        auto sharedSnapshot = std::make_shared<const CapturedV4SavestateSnapshot>(
            std::move(snapshot));
        const bool rawCached =
            GlobalHotRawSavestateCache().StorePending(path, sharedSnapshot);
        GlobalAsyncSavestate().Launch(
            [path, sharedSnapshot, rawCached](std::string* workerError) -> bool {
                const bool flushed = FlushV4SavestateSnapshotToDisk(
                    path, *sharedSnapshot, /*tickHangWatch=*/false,
                    /*cacheCompressedFile=*/!rawCached, nullptr, nullptr,
                    nullptr, nullptr, workerError);
                if (flushed) {
                    if (rawCached) {
                        (void)GlobalHotRawSavestateCache().StoreFlushed(
                            path, sharedSnapshot,
                            /*onlyIfMatchingPending=*/true);
                        GlobalHotSavestateCache().Invalidate(path);
                    }
                } else if (rawCached) {
                    GlobalHotRawSavestateCache().InvalidateIfMatching(
                        path, sharedSnapshot);
                }
                return flushed;
            });
        if (result != nullptr) {
            result->PayloadBytes = payloadBytes;
            result->FileBytes = 0U;
            result->SemanticFingerprint = initialFingerprint;
            result->CaptureSeconds = captureSeconds;
        }
        return true;
    } catch (const std::exception& exception) {
        SetError(error,
                 std::string("savestate async capture failed: ") +
                     exception.what());
        return false;
    }
}

bool SaveNativeA32State(
    const std::filesystem::path& path,
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    NativeA32SavestateIoResult* result,
    std::string* error) {
#if defined(__SWITCH__)
    return SaveNativeA32StateFastStreaming(
        path, compatibility, runtime, process, host, picaFrontend,
        submissionQueue, dspHle, result, error);
#else
    (void)JoinPendingAsyncSavestate();
    GlobalHotSavestateCache().Invalidate(path);
    InvalidateHotRawSavestateCache(path);
    try {
        if (result != nullptr) {
            *result = {};
        }
        if (path.empty()) {
            SetError(error, "savestate output path is empty");
            return false;
        }
        if (!submissionQueue.IsQuiescent()) {
            SetError(error,
                     "savestate requires a quiescent native PICA boundary");
            return false;
        }
        const auto captureStarted = std::chrono::steady_clock::now();
        nlohmann::json document;
        if (!BuildSavestateDocument(compatibility, runtime, process, host,
                                    picaFrontend, submissionQueue, dspHle,
                                    /*includeMemoryBytes=*/true, document,
                                    error)) {
            return false;
        }
        const double captureSeconds = SecondsSince(captureStarted);
        const auto encodeStarted = std::chrono::steady_clock::now();
        // Normalize host-local write_generation before the single msgpack pass
        // so semanticFingerprint is computed directly from documentBytes
        // without encoding a second ~100 MiB buffer.
        document.at("process").at("memory").at("write_generation") = 1U;
        HangWatch::Advance();
        std::vector<uint8_t> documentBytes =
            nlohmann::json::to_msgpack(document);
        // Release the full JSON DOM immediately before allocating the Zstd
        // compression buffer so both never stay live simultaneously.
        document = nlohmann::json();
        if (documentBytes.empty() ||
            documentBytes.size() > kMaximumStatePayloadBytes) {
            SetError(error, "savestate payload exceeds the supported size");
            return false;
        }
        const uint64_t uncompressedPayloadBytes = documentBytes.size();
        const uint64_t semanticFingerprint = Fnv1a64(documentBytes);
        HangWatch::Advance();
        std::vector<uint8_t> payload(ZSTD_compressBound(documentBytes.size()));
        const size_t compressedSize = ZSTD_compress(
            payload.data(), payload.size(), documentBytes.data(),
            documentBytes.size(), kStateCompressionLevel);
        std::vector<uint8_t>{}.swap(documentBytes);
        HangWatch::Advance();
        if (ZSTD_isError(compressedSize) != 0U) {
            SetError(error, std::string("savestate compression failed: ") +
                                ZSTD_getErrorName(compressedSize));
            return false;
        }
        payload.resize(compressedSize);
        payload.shrink_to_fit();
        const double encodeSeconds = SecondsSince(encodeStarted);

        std::vector<uint8_t> header;
        header.reserve(kStateHeaderSize);
        header.insert(header.end(), kStateMagic.begin(), kStateMagic.end());
        AppendLittleEndian(header, kStateContainerVersion);
        AppendLittleEndian(header, kStateHeaderSize);
        AppendLittleEndian(header, static_cast<uint64_t>(payload.size()));
        AppendLittleEndian(header, Fnv1a64(payload));
        AppendLittleEndian(header, uncompressedPayloadBytes);
        if (header.size() != kStateHeaderSize) {
            SetError(error, "internal savestate header size mismatch");
            return false;
        }

        const auto ioStarted = std::chrono::steady_clock::now();
        HangWatch::Advance();
        std::error_code directoryError;
        if (!path.parent_path().empty()) {
            std::filesystem::create_directories(path.parent_path(),
                                                directoryError);
        }
        if (directoryError) {
            SetError(error, "could not create savestate directory: " +
                                directoryError.message());
            return false;
        }
        auto temporary = path;
        temporary += ".tmp";
        {
            std::ofstream output(temporary,
                                 std::ios::binary | std::ios::trunc);
            if (!output ||
                !output.write(reinterpret_cast<const char*>(header.data()),
                              static_cast<std::streamsize>(header.size())) ||
                !output.write(reinterpret_cast<const char*>(payload.data()),
                              static_cast<std::streamsize>(payload.size()))) {
                SetError(error, "could not write savestate file");
                return false;
            }
            output.flush();
            if (!output) {
                SetError(error, "could not flush savestate file");
                return false;
            }
        }
        HangWatch::Advance();
        if (!ReplaceStateFile(temporary, path, error)) {
            std::error_code cleanupError;
            std::filesystem::remove(temporary, cleanupError);
            return false;
        }
        HangWatch::Advance();
        if (result != nullptr) {
            result->PayloadBytes = uncompressedPayloadBytes;
            result->FileBytes = header.size() + payload.size();
            result->SemanticFingerprint = semanticFingerprint;
            result->CaptureSeconds = captureSeconds;
            result->EncodeSeconds = encodeSeconds;
            result->IoSeconds = SecondsSince(ioStarted);
        }
        return true;
    } catch (const std::exception& exception) {
        SetError(error,
                 std::string("savestate capture failed: ") +
                     exception.what());
        return false;
    }
#endif
}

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
    const double decodeSeconds = SecondsSince(decodeStarted);

    // Pass 2: Single-pass direct sparse RAM restore into process.Memory().
    // Pass 1 already validated metadata, XXH64 checksums, subsystem sections,
    // and read-only region hashes, so skip constructing four throwaway JSON
    // rollback snapshots (~250-350 ms saved on Switch).
    if (hooks != nullptr && hooks->BeforeRestore) {
        HangWatch::Advance();
        if (!hooks->BeforeRestore(restoredRuntime, error)) {
            return false;
        }
    }

    const auto restoreStarted = std::chrono::steady_clock::now();
    HangWatch::Advance();
    if (!process.Memory().PrepareInPlaceRestore(memoryRegions, error)) {
        return false;
    }
    if (const size_t resetErr =
            ZSTD_DCtx_reset(dctx.get(), ZSTD_reset_session_only);
        ZSTD_isError(resetErr) != 0U) {
        SetError(error, std::string("savestate decompression reset failed: ") +
                            ZSTD_getErrorName(resetErr));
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
        return false;
    }

    HangWatch::Advance();
    if (!process.Memory().FinishInPlaceRestore(writeGeneration, error) ||
        !process.RestoreStateWithoutMemory(document.at("process"), error)) {
        return false;
    }
    document.erase("process");
    HangWatch::Advance();
    if (!picaFrontend.RestoreState(document.at("pica_frontend"), error)) {
        return false;
    }
    document.erase("pica_frontend");
    if (!dspHle.RestoreState(document.at("dsp_hle"), error)) {
        return false;
    }
    document.erase("dsp_hle");
    HangWatch::Advance();
    if (!host.RestoreState(document.at("ctr_host"), process, error)) {
        return false;
    }
    document.erase("ctr_host");
    HangWatch::Advance();
    if (!submissionQueue.RestoreState(document.at("pica_submission"), error)) {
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
    const double decodeSeconds = SecondsSince(decodeStarted);

    if (hooks != nullptr && hooks->BeforeRestore) {
        HangWatch::Advance();
        if (!hooks->BeforeRestore(restoredRuntime, error)) {
            return false;
        }
    }

    const auto restoreStarted = std::chrono::steady_clock::now();
    HangWatch::Advance();
    if (!process.Memory().PrepareInPlaceRestore(memoryRegions, error)) {
        return false;
    }
    const size_t pageSize = kStateV4PageSize;
    for (size_t r = 0U; r < snapshot.Regions.size(); ++r) {
        const auto& regSnap = snapshot.Regions[r];
        if (regSnap.ReadOnlyOmitted || regSnap.RegionSize == 0U) {
            continue;
        }
        const size_t pageCount = ((regSnap.RegionSize - 1U) / pageSize) + 1U;
        const size_t expectedBitsetBytes = (pageCount + 7U) / 8U;
        if (regSnap.Bitset.size() != expectedBitsetBytes) {
            SetError(error, "cached savestate bitset size mismatch");
            return false;
        }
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
                    return false;
                }
            } else {
                if (runBytes > regSnap.NonZeroPageBytes.size() - srcCursor) {
                    SetError(error, "cached savestate page data truncated");
                    return false;
                }
                if (!process.Memory().WriteInPlaceRestoreSlice(
                        r, regionOffset,
                        std::span<const uint8_t>(
                            regSnap.NonZeroPageBytes.data() + srcCursor,
                            runBytes),
                        error)) {
                    return false;
                }
                srcCursor += runBytes;
            }
        }
        if (srcCursor != regSnap.NonZeroPageBytes.size()) {
            SetError(error, "cached savestate page data length mismatch");
            return false;
        }
    }

    HangWatch::Advance();
    if (!process.Memory().FinishInPlaceRestore(writeGeneration, error) ||
        !process.RestoreStateWithoutMemory(document.at("process"), error)) {
        return false;
    }
    HangWatch::Advance();
    if (!picaFrontend.RestoreState(document.at("pica_frontend"), error)) {
        return false;
    }
    if (!dspHle.RestoreState(document.at("dsp_hle"), error)) {
        return false;
    }
    HangWatch::Advance();
    if (!host.RestoreState(document.at("ctr_host"), process, error)) {
        return false;
    }
    HangWatch::Advance();
    if (!submissionQueue.RestoreState(document.at("pica_submission"), error)) {
        return false;
    }
    HangWatch::Advance();
    if (hooks != nullptr && hooks->AfterRestore &&
        !hooks->AfterRestore(restoredRuntime, error)) {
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
