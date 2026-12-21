#pragma once

// Cold-boot acceleration helpers:
//   1. BootProloguePatchCache: persists discovered CtrYaz0Functions and
//      CtrFastLibcFunctions addresses in shadercache/aot_patches.v1.cache,
//      validated by code.bin size + 192 KiB sampled FNV-1a fingerprint +
//      struct-size/checksum checks so warm boots skip scanning ~7 MiB of
//      ARM/Thumb code on every launch.
//   2. BootCodeBinHandoff: ensures code.bin is read from SD at most ONCE per
//      boot (with a 512 KiB stream buffer), overlapping the read on a worker
//      thread with Switch title-plugin loading on warm boots.

#include "ctr_fast_libc_hle.h"
#include "ctr_yaz0_hle.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace Sm3dlNativeGame {

namespace detail {

inline constexpr uint32_t kBootPatchCacheMagic = 0x43504253U; // "SBPC"
inline constexpr uint32_t kBootPatchCacheVersion = 1U;
inline constexpr size_t kFingerprintSampleChunkBytes = 64U * 1024U;

inline uint64_t Fnv1a64Update(uint64_t hash, const uint8_t* data, size_t size) noexcept {
    for (size_t i = 0U; i < size; ++i) {
        hash ^= data[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

struct BootProloguePatchCacheDisk {
    uint32_t Magic = kBootPatchCacheMagic;
    uint32_t Version = kBootPatchCacheVersion;
    uint32_t Yaz0StructBytes = static_cast<uint32_t>(sizeof(CtrYaz0Functions));
    uint32_t LibcStructBytes = static_cast<uint32_t>(sizeof(CtrFastLibcFunctions));
    uint64_t CodeSize = 0U;
    uint64_t CodeFingerprint = 0U;
    uint8_t Yaz0Enabled = 0U;
    uint8_t LibcEnabled = 0U;
    uint16_t Reserved = 0U;
    uint32_t Padding = 0U;
    CtrYaz0Functions Yaz0{};
    CtrFastLibcFunctions Libc{};
    uint64_t PayloadChecksum = 0U;
};

static_assert(std::is_trivially_copyable_v<CtrYaz0Functions>,
              "CtrYaz0Functions must be trivially copyable for boot patch cache");
static_assert(std::is_trivially_copyable_v<CtrFastLibcFunctions>,
              "CtrFastLibcFunctions must be trivially copyable for boot patch cache");
static_assert(std::is_trivially_copyable_v<BootProloguePatchCacheDisk>,
              "BootProloguePatchCacheDisk must be trivially copyable");

inline uint64_t ComputeBootPatchCacheChecksum(const BootProloguePatchCacheDisk& rec) noexcept {
    constexpr size_t kCheckedBytes = offsetof(BootProloguePatchCacheDisk, PayloadChecksum);
    return Fnv1a64Update(14695981039346656037ULL,
                         reinterpret_cast<const uint8_t*>(&rec), kCheckedBytes);
}

} // namespace detail

// Compute a fast deterministic fingerprint of `code.bin` by sampling up to
// three 64 KiB windows (start, middle, end) plus the exact byte length.
[[nodiscard]] inline bool ComputeFastCodeBinFingerprint(const std::filesystem::path& path,
                                                        uint64_t& sizeOut,
                                                        uint64_t& fingerprintOut) noexcept {
    sizeOut = 0U;
    fingerprintOut = 0U;
    try {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) {
            return false;
        }
        const std::streamoff sz = file.tellg();
        if (sz <= 0) {
            return false;
        }
        const uint64_t fileSize = static_cast<uint64_t>(sz);
        uint64_t hash = 14695981039346656037ULL;
        hash = detail::Fnv1a64Update(hash, reinterpret_cast<const uint8_t*>(&fileSize),
                                     sizeof(fileSize));

        std::vector<uint8_t> buf(std::min<size_t>(
            static_cast<size_t>(fileSize), detail::kFingerprintSampleChunkBytes));
        auto sampleAt = [&](uint64_t offset) -> bool {
            const size_t n = static_cast<size_t>(
                std::min<uint64_t>(buf.size(), fileSize - offset));
            if (n == 0U) {
                return true;
            }
            file.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
            if (!file.read(reinterpret_cast<char*>(buf.data()),
                           static_cast<std::streamsize>(n))) {
                return false;
            }
            hash = detail::Fnv1a64Update(hash, buf.data(), n);
            return true;
        };

        if (!sampleAt(0U)) {
            return false;
        }
        if (fileSize > detail::kFingerprintSampleChunkBytes) {
            const uint64_t mid = (fileSize - buf.size()) / 2U;
            if (!sampleAt(mid)) {
                return false;
            }
            const uint64_t tail = fileSize - buf.size();
            if (!sampleAt(tail)) {
                return false;
            }
        }
        sizeOut = fileSize;
        fingerprintOut = hash;
        return true;
    } catch (...) {
        return false;
    }
}

// Compute the identical fast fingerprint directly from an in-memory buffer.
[[nodiscard]] inline uint64_t ComputeFastCodeBinFingerprintFromBytes(
    const uint8_t* data, size_t size) noexcept {
    const uint64_t fileSize = static_cast<uint64_t>(size);
    uint64_t hash = 14695981039346656037ULL;
    hash = detail::Fnv1a64Update(hash, reinterpret_cast<const uint8_t*>(&fileSize),
                                 sizeof(fileSize));
    if (data == nullptr || size == 0U) {
        return hash;
    }
    const size_t chunk = std::min<size_t>(size, detail::kFingerprintSampleChunkBytes);
    hash = detail::Fnv1a64Update(hash, data, chunk);
    if (size > detail::kFingerprintSampleChunkBytes) {
        const size_t mid = (size - chunk) / 2U;
        hash = detail::Fnv1a64Update(hash, data + mid, chunk);
        const size_t tail = size - chunk;
        hash = detail::Fnv1a64Update(hash, data + tail, chunk);
    }
    return hash;
}

[[nodiscard]] inline bool LoadBootProloguePatchCache(
    const std::filesystem::path& cachePath,
    uint64_t codeSize,
    uint64_t codeFingerprint,
    bool yaz0Enabled,
    bool libcEnabled,
    CtrYaz0Functions& yaz0Out,
    CtrFastLibcFunctions& libcOut) noexcept {
    yaz0Out = {};
    libcOut = {};
    try {
        std::ifstream in(cachePath, std::ios::binary);
        if (!in) {
            return false;
        }
        detail::BootProloguePatchCacheDisk rec{};
        if (!in.read(reinterpret_cast<char*>(&rec), sizeof(rec)) ||
            in.gcount() != static_cast<std::streamsize>(sizeof(rec))) {
            return false;
        }
        if (rec.Magic != detail::kBootPatchCacheMagic ||
            rec.Version != detail::kBootPatchCacheVersion ||
            rec.Yaz0StructBytes != static_cast<uint32_t>(sizeof(CtrYaz0Functions)) ||
            rec.LibcStructBytes != static_cast<uint32_t>(sizeof(CtrFastLibcFunctions)) ||
            rec.CodeSize != codeSize ||
            rec.CodeFingerprint != codeFingerprint ||
            rec.Yaz0Enabled != (yaz0Enabled ? 1U : 0U) ||
            rec.LibcEnabled != (libcEnabled ? 1U : 0U) ||
            rec.PayloadChecksum != detail::ComputeBootPatchCacheChecksum(rec)) {
            return false;
        }
        yaz0Out = rec.Yaz0;
        libcOut = rec.Libc;
        return true;
    } catch (...) {
        return false;
    }
}

inline bool SaveBootProloguePatchCache(
    const std::filesystem::path& cachePath,
    uint64_t codeSize,
    uint64_t codeFingerprint,
    bool yaz0Enabled,
    bool libcEnabled,
    const CtrYaz0Functions& yaz0,
    const CtrFastLibcFunctions& libc) noexcept {
    try {
        detail::BootProloguePatchCacheDisk rec{};
        rec.CodeSize = codeSize;
        rec.CodeFingerprint = codeFingerprint;
        rec.Yaz0Enabled = yaz0Enabled ? 1U : 0U;
        rec.LibcEnabled = libcEnabled ? 1U : 0U;
        rec.Yaz0 = yaz0;
        rec.Libc = libc;
        rec.PayloadChecksum = detail::ComputeBootPatchCacheChecksum(rec);

        std::filesystem::path tmp = cachePath;
        tmp += ".tmp";
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out) {
                return false;
            }
            out.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
            out.close();
            if (!out) {
                std::error_code ec;
                std::filesystem::remove(tmp, ec);
                return false;
            }
        }
        std::error_code ec;
        std::filesystem::remove(cachePath, ec);
        ec.clear();
        std::filesystem::rename(tmp, cachePath, ec);
        if (ec) {
            std::error_code rmEc;
            std::filesystem::remove(tmp, rmEc);
            return false;
        }
        return true;
    } catch (...) {
        return false;
    }
}

// Reads a whole file into `outBytes` using a 512 KiB stream buffer for fast
// sequential microSD transfers on Switch.
[[nodiscard]] inline bool ReadFileBuffered512K(const std::filesystem::path& path,
                                               std::vector<uint8_t>& outBytes,
                                               size_t maxBytes = 32U * 1024U * 1024U) noexcept {
    outBytes.clear();
    try {
        std::vector<char> ioBuf(512U * 1024U);
        std::ifstream file;
        file.rdbuf()->pubsetbuf(ioBuf.data(), static_cast<std::streamsize>(ioBuf.size()));
        file.open(path, std::ios::binary | std::ios::ate);
        if (!file) {
            return false;
        }
        const std::streamoff sz = file.tellg();
        if (sz <= 0 || static_cast<size_t>(sz) > maxBytes) {
            return false;
        }
        file.seekg(0, std::ios::beg);
        std::vector<uint8_t> bytes(static_cast<size_t>(sz));
        if (!file.read(reinterpret_cast<char*>(bytes.data()),
                       static_cast<std::streamsize>(bytes.size()))) {
            return false;
        }
        outBytes = std::move(bytes);
        return true;
    } catch (...) {
        outBytes.clear();
        return false;
    }
}

namespace detail {

struct PreloadedCodeBinState {
    std::mutex Mutex;
    std::filesystem::path Path;
    std::vector<uint8_t> Bytes;
    bool Ready = false;
    std::thread Worker;

    ~PreloadedCodeBinState() {
        if (Worker.joinable()) {
            Worker.join();
        }
    }
};

inline PreloadedCodeBinState& PreloadedCodeBin() noexcept {
    static PreloadedCodeBinState state;
    return state;
}

} // namespace detail

inline void SetPreloadedCodeBin(const std::filesystem::path& path,
                                std::vector<uint8_t> bytes) noexcept {
    auto& state = detail::PreloadedCodeBin();
    std::thread prev;
    {
        std::lock_guard lock(state.Mutex);
        prev = std::move(state.Worker);
    }
    if (prev.joinable()) {
        prev.join();
    }
    std::lock_guard lock(state.Mutex);
    state.Path = path.lexically_normal();
    state.Bytes = std::move(bytes);
    state.Ready = !state.Bytes.empty();
}

inline void BeginAsyncPreloadCodeBin(const std::filesystem::path& path) noexcept {
    if (path.empty()) {
        return;
    }
    auto& state = detail::PreloadedCodeBin();
    std::thread prev;
    {
        std::lock_guard lock(state.Mutex);
        prev = std::move(state.Worker);
        state.Path = path.lexically_normal();
        state.Bytes.clear();
        state.Ready = false;
    }
    if (prev.joinable()) {
        prev.join();
    }
    const std::filesystem::path target = path;
    std::lock_guard lock(state.Mutex);
    state.Worker = std::thread([&state, target] {
        std::vector<uint8_t> bytes;
        const bool ok = ReadFileBuffered512K(target, bytes);
        std::lock_guard innerLock(state.Mutex);
        if (ok) {
            state.Bytes = std::move(bytes);
            state.Ready = true;
        }
    });
}

[[nodiscard]] inline bool TakePreloadedCodeBin(const std::filesystem::path& expectedPath,
                                               std::vector<uint8_t>& outBytes) noexcept {
    outBytes.clear();
    auto& state = detail::PreloadedCodeBin();
    std::thread worker;
    {
        std::lock_guard lock(state.Mutex);
        worker = std::move(state.Worker);
    }
    if (worker.joinable()) {
        worker.join();
    }
    std::lock_guard lock(state.Mutex);
    if (!state.Ready || state.Bytes.empty()) {
        return false;
    }
    const std::filesystem::path normExpected = expectedPath.lexically_normal();
    if (!normExpected.empty() && state.Path != normExpected) {
        return false;
    }
    outBytes = std::move(state.Bytes);
    state.Bytes.clear();
    state.Ready = false;
    return true;
}

inline void ClearPreloadedCodeBin() noexcept {
    auto& state = detail::PreloadedCodeBin();
    std::thread worker;
    {
        std::lock_guard lock(state.Mutex);
        worker = std::move(state.Worker);
    }
    if (worker.joinable()) {
        worker.join();
    }
    std::lock_guard lock(state.Mutex);
    state.Path.clear();
    state.Bytes.clear();
    state.Ready = false;
}

} // namespace Sm3dlNativeGame
