#include "fast/sm3dl/pica_texture_predecode.h"
#include "sm3dl/renderer/pica_texture_decode.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace {

void Require(bool condition, const char *message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::exit(1);
  }
}

std::vector<uint8_t> Pattern(size_t size, uint8_t seed) {
  std::vector<uint8_t> bytes(size);
  for (size_t i = 0; i < size; ++i)
    bytes[i] = static_cast<uint8_t>(seed + i * 37U);
  return bytes;
}

// The single-pass decode (DecodePicaTextureRgba8) gives the reference
// path's bytes for every format and size, and fails exactly where it fails.
void TestFastDecodeMatchesReference() {
  uint64_t state = 0x9E3779B97F4A7C15ULL;
  const auto next = [&state] {
    state ^= state << 13U;
    state ^= state >> 7U;
    state ^= state << 17U;
    return static_cast<uint8_t>(state >> 24U);
  };
  const uint16_t sizes[][2] = {{8, 8},   {16, 8},  {8, 16},  {32, 8},  {8, 32},   {64, 64},
                               {128, 32}, {32, 128}, {256, 256}, {12, 8}, {8, 12}, {4, 4}};
  for (uint8_t format = 0; format <= 14U; ++format) {
    for (const auto& size : sizes) {
      const size_t full = static_cast<size_t>(size[0] + 7U) / 8U * 8U * ((size[1] + 7U) / 8U * 8U) * 4U;
      for (const size_t length : {full, full / 2U, full / 3U}) {
        std::vector<uint8_t> bytes(length);
        for (auto& byte : bytes) byte = next();
        std::vector<uint8_t> fast, reference;
        const bool fastOk = ::Sm3dl::Renderer::DecodePicaTextureRgba8(format, size[0], size[1], bytes, fast);
        const bool referenceOk =
            ::Sm3dl::Renderer::DecodePicaTextureRgba8Reference(format, size[0], size[1], bytes, reference);
        if (fastOk != referenceOk || fast != reference) {
          std::fprintf(stderr, "format %u size %ux%u bytes %zu: ok %d/%d, %zu/%zu bytes\n", format, size[0], size[1],
                       length, fastOk ? 1 : 0, referenceOk ? 1 : 0, fast.size(), reference.size());
          Require(false, "the fast decode differs from the reference");
        }
      }
    }
  }
}

// Prints the time of both paths for a 256x256 texture of a few formats.
void ReportDecodeSpeed() {
  for (const uint8_t format : {uint8_t{12}, uint8_t{13}, uint8_t{4}, uint8_t{0}}) {
    const std::vector<uint8_t> bytes = Pattern(256U * 256U * 4U, format);
    std::vector<uint8_t> out;
    double times[2] = {};
    for (int path = 0; path < 2; ++path) {
      const auto start = std::chrono::steady_clock::now();
      for (int repeat = 0; repeat < 20; ++repeat) {
        if (path == 0) (void)::Sm3dl::Renderer::DecodePicaTextureRgba8Reference(format, 256, 256, bytes, out);
        else (void)::Sm3dl::Renderer::DecodePicaTextureRgba8(format, 256, 256, bytes, out);
      }
      times[path] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 20.0;
    }
    std::printf("decode 256x256 format %u: reference %.3f ms, fast %.3f ms (%.1fx)\n", format, times[0], times[1],
                times[0] / std::max(times[1], 1e-6));
  }
}

} // namespace

int main() {
  using namespace Fast::Sm3dl;
  TestFastDecodeMatchesReference();
  ReportDecodeSpeed();
  {
    // Mip count/size equal to those of the GL backend (64x32 RGBA8: 64x32, 32x16, 16x8).
    Require(PicaTextureMipCount(64, 32, 7) == 3U, "3 levels");
    Require(PicaTextureMipCount(64, 32, 0) == 1U, "max level 0");
    Require(PicaTextureMipCount(0, 32, 7) == 0U, "no size");
    Require(PicaTextureEncodedMipSize(0, 64, 32) == size_t{64 * 32 * 4}, "RGBA8");
    Require(PicaTextureEncodedMipSize(12, 4, 4) == size_t{8 * 8 / 2}, "ETC1 minimum 8x8");
    Require(!PicaTextureEncodedMipSize(14, 8, 8), "invalid format");
  }
  {
    // The pre-decoded mips are exactly those of the per-level decode
    // that the render thread did.
    constexpr uint8_t kFormat = 0U; // RGBA8
    const auto bytes = Pattern(64 * 32 * 4 + 32 * 16 * 4 + 16 * 8 * 4, 3);
    auto decoded = DecodePicaTextureMips(kFormat, 64, 32, 7, bytes);
    Require(decoded && decoded->Mips.size() == 3U, "3 mips decoded");
    size_t offset = 0;
    for (uint32_t level = 0; level < 3; ++level) {
      const uint32_t w = 64U >> level, h = 32U >> level;
      const size_t encoded = *PicaTextureEncodedMipSize(kFormat, w, h);
      std::vector<uint8_t> reference;
      Require(::Sm3dl::Renderer::DecodePicaTextureRgba8(
                  kFormat, static_cast<uint16_t>(w), static_cast<uint16_t>(h),
                  std::span<const uint8_t>(bytes).subspan(offset, encoded), reference),
              "reference decode");
      Require(decoded->Mips[level] == reference, "mip equal to the render thread one");
      offset += encoded;
    }
    Require(decoded->Bytes == (64 * 32 + 32 * 16 + 16 * 8) * 4U, "bytes counted");
    // Truncated chain: nothing is stored (the render thread reports the error).
    Require(!DecodePicaTextureMips(kFormat, 64, 32, 7,
                                   std::span<const uint8_t>(bytes).first(64 * 32 * 4)),
            "truncated");
  }
  {
    // Each content is decoded once and delivered once.
    PicaPredecodeCache cache(1U << 20U);
    const PicaPredecodeKey key{0x1234, 8, 8, 0, 1};
    Require(cache.Claim(key), "first claim");
    Require(!cache.Claim(key), "repeated claim");
    cache.Put(key, DecodePicaTextureMips(0, 8, 8, 0, Pattern(256, 1)));
    auto taken = cache.Take(key);
    Require(taken && taken->Mips[0].size() == 256U, "take hits");
    Require(!cache.Take(key), "delivered only once");
    // The same content with another format is another texture.
    Require(cache.Claim({0x1234, 8, 8, 1, 1}), "format is part of the key");
    // A texture that the render thread created by itself is not decoded afterwards.
    const PicaPredecodeKey late{0x9999, 8, 8, 0, 1};
    Require(!cache.Take(late), "take without a worker misses");
    Require(!cache.Claim(late), "worker does not redo what was already uploaded");
    const auto stats = cache.Snapshot();
    Require(stats.Hits == 1U && stats.Misses == 2U && stats.Entries == 0U && stats.Bytes == 0U,
            "statistics");
    // A texture evicted on the GPU can be pre-decoded by the worker again.
    Require(!cache.Claim(key), "still seen before forget");
    cache.Forget(key);
    Require(cache.Claim(key), "claim accepts again after forget");
    cache.Put(key, DecodePicaTextureMips(0, 8, 8, 0, Pattern(256, 2)));
    auto retaken = cache.Take(key);
    Require(retaken && retaken->Mips[0].size() == 256U, "take hits after forget");
    // Render-thread miss while worker job is queued cancels pending decode
    // and rejects a late Put so dead bytes never pollute the cache budget.
    const PicaPredecodeKey raced{0x5678, 8, 8, 0, 1};
    Require(cache.Claim(raced) && cache.IsClaimedPending(raced), "claim marks in-flight");
    Require(!cache.Take(raced), "render miss while worker pending");
    Require(!cache.IsClaimedPending(raced), "render miss cancels worker pending state");
    cache.Put(raced, DecodePicaTextureMips(0, 8, 8, 0, Pattern(256, 3)));
    Require(cache.Snapshot().Entries == 0U && cache.Snapshot().Bytes == 0U,
            "late Put after render miss must not retain unreachable bytes");
  }
  {
    // Memory ceiling: the oldest leave first and the accounting adds up.
    PicaPredecodeCache cache(3U * 256U);
    for (uint64_t hash = 1; hash <= 5; ++hash)
      cache.Put({hash, 8, 8, 0, 1}, DecodePicaTextureMips(0, 8, 8, 0, Pattern(256, uint8_t(hash))));
    const auto stats = cache.Snapshot();
    Require(stats.Entries == 3U && stats.Bytes == 3U * 256U && stats.Evicted == 2U, "ceiling");
    Require(!cache.Take({1, 8, 8, 0, 1}) && cache.Take({5, 8, 8, 0, 1}), "FIFO");
    // Larger than the whole ceiling: does not enter at all.
    cache.Put({7, 16, 16, 0, 1}, DecodePicaTextureMips(0, 16, 16, 0, Pattern(1024, 7)));
    Require(!cache.Take({7, 16, 16, 0, 1}), "too large");
  }
  {
    // The order queue does not grow without limit when everything is consumed.
    PicaPredecodeCache cache(1U << 20U);
    for (uint64_t hash = 1; hash <= 20000; ++hash) {
      cache.Put({hash, 8, 8, 0, 1}, DecodePicaTextureMips(0, 8, 8, 0, Pattern(256, 0)));
      Require(cache.Take({hash, 8, 8, 0, 1}) != nullptr, "consumed");
    }
    Require(cache.Snapshot().Bytes == 0U, "nothing left over");
  }
  {
    // Worker and render thread at the same time (run with TSan to check).
    PicaPredecodeCache cache(64U * 256U);
    std::thread worker([&] {
      for (uint64_t hash = 1; hash <= 2000; ++hash)
        if (cache.Claim({hash, 8, 8, 0, 1}))
          cache.Put({hash, 8, 8, 0, 1}, DecodePicaTextureMips(0, 8, 8, 0, Pattern(256, 0)));
    });
    uint64_t hits = 0;
    for (uint64_t hash = 1; hash <= 2000; ++hash)
      hits += cache.Take({hash, 8, 8, 0, 1}) != nullptr;
    worker.join();
    const auto stats = cache.Snapshot();
    Require(stats.Hits == hits && stats.Hits + stats.Misses == 2000U, "concurrent count");
  }
  std::puts("pica texture predecode: PASS");
  return 0;
}
