#pragma once

// Burst frame recorder: the pure, host-testable parts.
//
// A burst capture copies a short run of presented frames (640x360 or
// 1280x720, RGBA8) into a small ring of GPU-readable staging slots and lets
// a low-priority worker copy each slot out once its fence has signalled.
// The render thread must never wait for that worker: when all staging slots
// are still in flight the frame is dropped and counted instead.
//
// This header holds everything that does not need a GPU:
//   - BurstCaptureSpec + ParseBurstCaptureSpec ("start:count[:half|full]:outpath")
//   - BurstStagingRingState, the 4-slot fenced staging ring state machine
//   - the SBURST01 file format encoder / decoder
//
// Nothing here locks or blocks. BurstStagingRingState is a plain state
// machine: the caller serialises access (one short mutex shared by the
// render thread and the copy worker is enough).
//
// SBURST01 layout (all fields little endian):
//   0   char[8]  magic "SBURST01"
//   8   u32      version (1)
//   12  u32      width
//   16  u32      height
//   20  u32      pixelFormat (1 = RGBA8)
//   24  u32      frameCount   (frames stored in the file)
//   28  u32      droppedCount (capture frames that found no free slot)
//   32  u32      metaCapacity (entries reserved in the meta table, >= frameCount)
//   36  u32      reserved (0)
//   40  BurstFrameMeta[metaCapacity] {u64 frameIndex, f32 busyMs, u32 flags};
//       entries past frameCount are zero
//   40 + 16 * metaCapacity
//       frameCount raw RGBA8 frames, width * height * 4 bytes each, top row first
//
// metaCapacity lets a streaming writer reserve the table for the requested
// frame count, append frames as they arrive and patch only the header and
// the table at the end, even when frames were dropped.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace Fast::Deko3d {

inline constexpr uint32_t kBurstStagingSlots = 4U;
inline constexpr uint32_t kBurstFullWidth = 1280U;
inline constexpr uint32_t kBurstFullHeight = 720U;
inline constexpr uint32_t kBurstHalfWidth = 640U;
inline constexpr uint32_t kBurstHalfHeight = 360U;
inline constexpr uint32_t kBurstBytesPerPixel = 4U;
// 10 seconds at 60 frames per second; full-scale that is about 2.2 GiB.
inline constexpr uint32_t kBurstMaxFrameCount = 600U;
inline constexpr size_t kBurstMaxPathBytes = 255U;
// GPU memory blocks are page aligned.
inline constexpr uint64_t kBurstStagingAlignment = 0x1000U;

// BurstFrameMeta::Flags bits. Bits 8 and up are free for the caller.
inline constexpr uint32_t kBurstFrameFlagHalfScale = 1U << 0;
// One or more capture frames were dropped right before this one.
inline constexpr uint32_t kBurstFrameFlagAfterDrop = 1U << 1;

struct BurstCaptureSpec {
  uint64_t StartFrame = 0;
  uint32_t FrameCount = 0;
  // true: 640x360, false: 1280x720.
  bool HalfScale = true;
  std::string OutPath;
};

struct BurstFrameMeta {
  uint64_t FrameIndex = 0;
  float BusyMs = 0.0F;
  uint32_t Flags = 0;

  friend bool operator==(const BurstFrameMeta&, const BurstFrameMeta&) = default;
};

constexpr uint32_t BurstFrameWidth(bool halfScale) {
  return halfScale ? kBurstHalfWidth : kBurstFullWidth;
}

constexpr uint32_t BurstFrameHeight(bool halfScale) {
  return halfScale ? kBurstHalfHeight : kBurstFullHeight;
}

constexpr uint64_t BurstFrameBytes(bool halfScale) {
  return uint64_t{BurstFrameWidth(halfScale)} * BurstFrameHeight(halfScale) * kBurstBytesPerPixel;
}

// True for the frames [StartFrame, StartFrame + FrameCount). Timing
// benchmarks use this to leave capture frames out of their statistics.
constexpr bool IsBurstFrame(uint64_t startFrame, uint32_t frameCount, uint64_t frameIdx) {
  return frameIdx >= startFrame && frameIdx - startFrame < frameCount;
}

inline bool IsBurstFrame(const BurstCaptureSpec& spec, uint64_t frameIdx) {
  return IsBurstFrame(spec.StartFrame, spec.FrameCount, frameIdx);
}

namespace BurstDetail {

// Plain decimal digits only: no sign, no blanks, no leading zeros.
inline bool ParseDecimal(std::string_view text, uint64_t maxValue, uint64_t& out) {
  if (text.empty() || text.size() > 20U) {
    return false;
  }
  if (text.size() > 1U && text.front() == '0') {
    return false;
  }
  uint64_t value = 0;
  for (const char ch : text) {
    if (ch < '0' || ch > '9') {
      return false;
    }
    const uint64_t digit = static_cast<uint64_t>(ch - '0');
    if (digit > maxValue || value > (maxValue - digit) / 10U) {
      return false;
    }
    value = value * 10U + digit;
  }
  out = value;
  return true;
}

// Printable 7-bit ASCII without blanks. At most one ':' and only as a device
// prefix ("dev:/dir/file"), so a mistyped mode never turns into a file name.
inline bool IsValidOutPath(std::string_view path) {
  if (path.empty() || path.size() > kBurstMaxPathBytes) {
    return false;
  }
  for (const char ch : path) {
    if (ch < 0x21 || ch > 0x7E) {
      return false;
    }
  }
  const size_t colon = path.find(':');
  if (colon != std::string_view::npos) {
    if (colon == 0U || colon + 1U >= path.size() || path[colon + 1U] != '/') {
      return false;
    }
    if (path.find(':', colon + 1U) != std::string_view::npos) {
      return false;
    }
  }
  return true;
}

inline void PutU32(uint8_t* out, uint32_t value) {
  for (uint32_t i = 0; i < 4U; ++i) {
    out[i] = static_cast<uint8_t>(value >> (8U * i));
  }
}

inline void PutU64(uint8_t* out, uint64_t value) {
  for (uint32_t i = 0; i < 8U; ++i) {
    out[i] = static_cast<uint8_t>(value >> (8U * i));
  }
}

inline uint32_t GetU32(const uint8_t* in) {
  uint32_t value = 0;
  for (uint32_t i = 0; i < 4U; ++i) {
    value |= uint32_t{in[i]} << (8U * i);
  }
  return value;
}

inline uint64_t GetU64(const uint8_t* in) {
  uint64_t value = 0;
  for (uint32_t i = 0; i < 8U; ++i) {
    value |= uint64_t{in[i]} << (8U * i);
  }
  return value;
}

constexpr uint64_t AlignUp(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1U) / alignment * alignment;
}

} // namespace BurstDetail

// Strict parser for "start:count[:half|full]:outpath".
//   start    first captured frame index, decimal
//   count    1..kBurstMaxFrameCount, decimal
//   mode     "half" (640x360, the default) or "full" (1280x720)
//   outpath  printable ASCII without blanks, e.g. "dev:/captures/a.sburst"
// Anything else (signs, blanks, leading zeros, empty fields, unknown modes,
// overflow) yields nullopt.
inline std::optional<BurstCaptureSpec> ParseBurstCaptureSpec(std::string_view text) {
  const size_t firstColon = text.find(':');
  if (firstColon == std::string_view::npos) {
    return std::nullopt;
  }
  const size_t secondColon = text.find(':', firstColon + 1U);
  if (secondColon == std::string_view::npos) {
    return std::nullopt;
  }
  uint64_t start = 0;
  uint64_t count = 0;
  if (!BurstDetail::ParseDecimal(text.substr(0, firstColon), std::numeric_limits<uint64_t>::max(), start)) {
    return std::nullopt;
  }
  if (!BurstDetail::ParseDecimal(text.substr(firstColon + 1U, secondColon - firstColon - 1U), kBurstMaxFrameCount,
                                 count) ||
      count == 0U) {
    return std::nullopt;
  }
  std::string_view rest = text.substr(secondColon + 1U);
  bool halfScale = true;
  if (rest.starts_with("half:")) {
    rest.remove_prefix(5U);
  } else if (rest.starts_with("full:")) {
    halfScale = false;
    rest.remove_prefix(5U);
  }
  // A mode with no path after it, not a file called "half".
  if (rest == "half" || rest == "full") {
    return std::nullopt;
  }
  if (!BurstDetail::IsValidOutPath(rest)) {
    return std::nullopt;
  }
  BurstCaptureSpec spec;
  spec.StartFrame = start;
  spec.FrameCount = static_cast<uint32_t>(count);
  spec.HalfScale = halfScale;
  spec.OutPath = std::string(rest);
  return spec;
}

enum class BurstSlotPhase : uint8_t {
  // Nothing in the slot; the render thread may take it.
  Free = 0,
  // The render thread took the slot and is issuing the copy into it.
  Acquired,
  // The copy is queued behind a fence; the copy worker owns the slot now.
  Submitted,
};

struct BurstStagingSlot {
  BurstSlotPhase Phase = BurstSlotPhase::Free;
  BurstFrameMeta Meta{};
};

// The 4-slot fenced staging ring.
//
//   render thread:  TryAcquireSlot -> (issue the GPU copy) -> MarkSlotSubmitted
//   copy worker:    ReadySlot -> (copy the pixels out) -> CompleteSlot
//
// slotBusyMask is the caller's view of the GPU side: bit N set means the
// fence that guards slot N has not signalled yet. No call here ever waits;
// a frame that finds no usable slot is dropped and counted.
struct BurstStagingRingState {
  uint64_t StartFrame = 0;
  uint32_t FrameCount = 0;
  std::array<BurstStagingSlot, kBurstStagingSlots> Slots{};
  // Where the next acquisition starts looking, so slots are used in turn.
  uint32_t NextSlot = 0;
  uint32_t AcquiredFrames = 0;
  uint32_t SubmittedFrames = 0;
  uint32_t CompletedFrames = 0;
  uint32_t DroppedFrames = 0;
  uint64_t LastOfferedFrame = 0;
  bool HasOfferedFrame = false;
  bool DropSinceLastAcquire = false;
  bool Closed = false;

  BurstStagingRingState() = default;
  BurstStagingRingState(uint64_t startFrame, uint32_t frameCount)
      : StartFrame(startFrame), FrameCount(frameCount) {}
  explicit BurstStagingRingState(const BurstCaptureSpec& spec)
      : StartFrame(spec.StartFrame), FrameCount(spec.FrameCount) {}

  // Bytes of pixel data the ring holds when every slot is full.
  static constexpr uint64_t RingCapacityBytes(bool halfScale) {
    return uint64_t{kBurstStagingSlots} * BurstFrameBytes(halfScale);
  }

  // Bytes to allocate for the ring: every slot rounded up to a page.
  static constexpr uint64_t SlotAllocationBytes(bool halfScale) {
    return BurstDetail::AlignUp(BurstFrameBytes(halfScale), kBurstStagingAlignment);
  }

  static constexpr uint64_t AllocationBytes(bool halfScale) {
    return uint64_t{kBurstStagingSlots} * SlotAllocationBytes(halfScale);
  }

  static uint64_t RingCapacityBytes(const BurstCaptureSpec& spec) { return RingCapacityBytes(spec.HalfScale); }
  static uint64_t AllocationBytes(const BurstCaptureSpec& spec) { return AllocationBytes(spec.HalfScale); }

  constexpr bool IsBurstFrame(uint64_t frameIdx) const {
    return Fast::Deko3d::IsBurstFrame(StartFrame, FrameCount, frameIdx);
  }

  // True once frameIdx is past the last frame of the capture window.
  constexpr bool IsWindowOver(uint64_t frameIdx) const {
    return frameIdx >= StartFrame && frameIdx - StartFrame >= FrameCount;
  }

  // Render thread, once per presented frame. Returns the slot to copy the
  // frame into, or nullopt. Never blocks:
  //   - outside the capture window, after Close(), or for a frame index that
  //     was already offered: nullopt, nothing counted;
  //   - inside the window with every slot in flight (state not Free, or its
  //     bit set in slotBusyMask): nullopt and DroppedFrames goes up by one.
  std::optional<uint32_t> TryAcquireSlot(uint64_t frameIdx, uint32_t slotBusyMask) {
    if (Closed || !IsBurstFrame(frameIdx)) {
      return std::nullopt;
    }
    if (HasOfferedFrame && frameIdx <= LastOfferedFrame) {
      return std::nullopt;
    }
    HasOfferedFrame = true;
    LastOfferedFrame = frameIdx;
    for (uint32_t i = 0; i < kBurstStagingSlots; ++i) {
      const uint32_t slot = (NextSlot + i) % kBurstStagingSlots;
      if (Slots[slot].Phase != BurstSlotPhase::Free || ((slotBusyMask >> slot) & 1U) != 0U) {
        continue;
      }
      Slots[slot].Phase = BurstSlotPhase::Acquired;
      Slots[slot].Meta = BurstFrameMeta{frameIdx, 0.0F, DropSinceLastAcquire ? kBurstFrameFlagAfterDrop : 0U};
      DropSinceLastAcquire = false;
      NextSlot = (slot + 1U) % kBurstStagingSlots;
      ++AcquiredFrames;
      return slot;
    }
    ++DroppedFrames;
    DropSinceLastAcquire = true;
    return std::nullopt;
  }

  // Render thread, after the copy into the slot was queued. False (and no
  // change) unless the slot was acquired for exactly this frame.
  bool MarkSlotSubmitted(uint32_t slot, uint64_t frameIdx, float busyMs, uint32_t flags) {
    if (slot >= kBurstStagingSlots) {
      return false;
    }
    BurstStagingSlot& entry = Slots[slot];
    if (entry.Phase != BurstSlotPhase::Acquired || entry.Meta.FrameIndex != frameIdx) {
      return false;
    }
    entry.Meta.BusyMs = busyMs;
    entry.Meta.Flags = flags | (entry.Meta.Flags & kBurstFrameFlagAfterDrop);
    entry.Phase = BurstSlotPhase::Submitted;
    ++SubmittedFrames;
    return true;
  }

  // Render thread: the copy for an acquired slot could not be issued after
  // all. The slot is free again and the frame counts as dropped.
  bool ReleaseSlot(uint32_t slot) {
    if (slot >= kBurstStagingSlots || Slots[slot].Phase != BurstSlotPhase::Acquired) {
      return false;
    }
    Slots[slot] = BurstStagingSlot{};
    ++DroppedFrames;
    DropSinceLastAcquire = true;
    return true;
  }

  // The submitted slot holding the oldest frame, if any.
  std::optional<uint32_t> OldestSubmittedSlot() const {
    std::optional<uint32_t> oldest;
    for (uint32_t slot = 0; slot < kBurstStagingSlots; ++slot) {
      if (Slots[slot].Phase != BurstSlotPhase::Submitted) {
        continue;
      }
      if (!oldest || Slots[slot].Meta.FrameIndex < Slots[*oldest].Meta.FrameIndex) {
        oldest = slot;
      }
    }
    return oldest;
  }

  // Copy worker: the slot to copy out next. Frames leave in frame order, so
  // this is the oldest submitted slot, and only once its fence signalled.
  std::optional<uint32_t> ReadySlot(uint32_t slotBusyMask) const {
    const std::optional<uint32_t> oldest = OldestSubmittedSlot();
    if (!oldest || ((slotBusyMask >> *oldest) & 1U) != 0U) {
      return std::nullopt;
    }
    return oldest;
  }

  // Copy worker, after the pixels of a submitted slot were copied out.
  // Returns the frame's metadata and frees the slot. A slot that is not
  // Submitted (free, only acquired, already completed, out of range) is left
  // alone and yields nullopt, so a late or repeated call is harmless.
  std::optional<BurstFrameMeta> CompleteSlot(uint32_t slot) {
    if (slot >= kBurstStagingSlots || Slots[slot].Phase != BurstSlotPhase::Submitted) {
      return std::nullopt;
    }
    const BurstFrameMeta meta = Slots[slot].Meta;
    Slots[slot] = BurstStagingSlot{};
    ++CompletedFrames;
    return meta;
  }

  // Teardown, step 1: no further acquisitions. Slots that were acquired but
  // never submitted are freed and counted as dropped. Submitted slots stay
  // so the worker can still drain them (or DiscardSubmitted() drops them).
  void Close() {
    Closed = true;
    for (uint32_t slot = 0; slot < kBurstStagingSlots; ++slot) {
      (void)ReleaseSlot(slot);
    }
  }

  // Teardown, step 2 when the worker cannot drain: submitted frames are
  // counted as dropped. Returns how many were discarded.
  uint32_t DiscardSubmitted() {
    uint32_t discarded = 0;
    for (BurstStagingSlot& entry : Slots) {
      if (entry.Phase == BurstSlotPhase::Submitted) {
        entry = BurstStagingSlot{};
        ++discarded;
      }
    }
    DroppedFrames += discarded;
    if (discarded != 0U) {
      DropSinceLastAcquire = true;
    }
    return discarded;
  }

  uint32_t PendingSlots() const {
    uint32_t pending = 0;
    for (const BurstStagingSlot& entry : Slots) {
      pending += entry.Phase != BurstSlotPhase::Free ? 1U : 0U;
    }
    return pending;
  }

  bool IsDrained() const { return PendingSlots() == 0U; }

  // Nothing more will be captured and nothing is in flight: the file can be
  // finalised and the staging memory released.
  bool IsFinished(uint64_t frameIdx) const { return (Closed || IsWindowOver(frameIdx)) && IsDrained(); }
};

// ---------------------------------------------------------------------------
// SBURST01 file format.

inline constexpr std::array<uint8_t, 8> kBurstFileMagic{'S', 'B', 'U', 'R', 'S', 'T', '0', '1'};
inline constexpr uint32_t kBurstFileVersion = 1U;
inline constexpr uint32_t kBurstPixelFormatRgba8 = 1U;
inline constexpr size_t kBurstFileHeaderBytes = 40U;
inline constexpr size_t kBurstFrameMetaBytes = 16U;
inline constexpr uint32_t kBurstFileMaxDimension = 8192U;
inline constexpr uint32_t kBurstFileMaxFrames = 65536U;

struct BurstFileHeader {
  uint32_t Version = kBurstFileVersion;
  uint32_t Width = 0;
  uint32_t Height = 0;
  uint32_t PixelFormat = kBurstPixelFormatRgba8;
  uint32_t FrameCount = 0;
  uint32_t DroppedCount = 0;
  uint32_t MetaCapacity = 0;

  friend bool operator==(const BurstFileHeader&, const BurstFileHeader&) = default;
};

constexpr bool IsValidBurstFileHeader(const BurstFileHeader& header) {
  return header.Version == kBurstFileVersion && header.PixelFormat == kBurstPixelFormatRgba8 &&
         header.Width != 0U && header.Width <= kBurstFileMaxDimension && header.Height != 0U &&
         header.Height <= kBurstFileMaxDimension && header.MetaCapacity <= kBurstFileMaxFrames &&
         header.FrameCount <= header.MetaCapacity;
}

constexpr uint64_t BurstFileFrameBytes(const BurstFileHeader& header) {
  return uint64_t{header.Width} * header.Height * kBurstBytesPerPixel;
}

constexpr uint64_t BurstFileMetaOffset(uint32_t metaIdx) {
  return kBurstFileHeaderBytes + uint64_t{kBurstFrameMetaBytes} * metaIdx;
}

constexpr uint64_t BurstFileFrameDataOffset(const BurstFileHeader& header) {
  return BurstFileMetaOffset(header.MetaCapacity);
}

constexpr uint64_t BurstFileFrameOffset(const BurstFileHeader& header, uint32_t frame) {
  return BurstFileFrameDataOffset(header) + BurstFileFrameBytes(header) * frame;
}

constexpr uint64_t BurstFileTotalBytes(const BurstFileHeader& header) {
  return BurstFileFrameOffset(header, header.FrameCount);
}

inline std::array<uint8_t, kBurstFileHeaderBytes> EncodeBurstFileHeader(const BurstFileHeader& header) {
  std::array<uint8_t, kBurstFileHeaderBytes> out{};
  std::memcpy(out.data(), kBurstFileMagic.data(), kBurstFileMagic.size());
  BurstDetail::PutU32(out.data() + 8, header.Version);
  BurstDetail::PutU32(out.data() + 12, header.Width);
  BurstDetail::PutU32(out.data() + 16, header.Height);
  BurstDetail::PutU32(out.data() + 20, header.PixelFormat);
  BurstDetail::PutU32(out.data() + 24, header.FrameCount);
  BurstDetail::PutU32(out.data() + 28, header.DroppedCount);
  BurstDetail::PutU32(out.data() + 32, header.MetaCapacity);
  BurstDetail::PutU32(out.data() + 36, 0U);
  return out;
}

// Strict: wrong magic, version, pixel format, sizes or a non-zero reserved
// field all yield nullopt. Only the first kBurstFileHeaderBytes are read.
inline std::optional<BurstFileHeader> DecodeBurstFileHeader(std::span<const uint8_t> bytes) {
  if (bytes.size() < kBurstFileHeaderBytes ||
      std::memcmp(bytes.data(), kBurstFileMagic.data(), kBurstFileMagic.size()) != 0) {
    return std::nullopt;
  }
  BurstFileHeader header;
  header.Version = BurstDetail::GetU32(bytes.data() + 8);
  header.Width = BurstDetail::GetU32(bytes.data() + 12);
  header.Height = BurstDetail::GetU32(bytes.data() + 16);
  header.PixelFormat = BurstDetail::GetU32(bytes.data() + 20);
  header.FrameCount = BurstDetail::GetU32(bytes.data() + 24);
  header.DroppedCount = BurstDetail::GetU32(bytes.data() + 28);
  header.MetaCapacity = BurstDetail::GetU32(bytes.data() + 32);
  if (BurstDetail::GetU32(bytes.data() + 36) != 0U || !IsValidBurstFileHeader(header)) {
    return std::nullopt;
  }
  return header;
}

inline std::array<uint8_t, kBurstFrameMetaBytes> EncodeBurstFrameMeta(const BurstFrameMeta& meta) {
  std::array<uint8_t, kBurstFrameMetaBytes> out{};
  uint32_t busyBits = 0;
  static_assert(sizeof(busyBits) == sizeof(meta.BusyMs), "BusyMs is stored as IEEE-754 binary32");
  std::memcpy(&busyBits, &meta.BusyMs, sizeof(busyBits));
  BurstDetail::PutU64(out.data(), meta.FrameIndex);
  BurstDetail::PutU32(out.data() + 8, busyBits);
  BurstDetail::PutU32(out.data() + 12, meta.Flags);
  return out;
}

inline std::optional<BurstFrameMeta> DecodeBurstFrameMeta(std::span<const uint8_t> bytes) {
  if (bytes.size() < kBurstFrameMetaBytes) {
    return std::nullopt;
  }
  BurstFrameMeta meta;
  meta.FrameIndex = BurstDetail::GetU64(bytes.data());
  const uint32_t busyBits = BurstDetail::GetU32(bytes.data() + 8);
  std::memcpy(&meta.BusyMs, &busyBits, sizeof(busyBits));
  meta.Flags = BurstDetail::GetU32(bytes.data() + 12);
  return meta;
}

// Whole-file encoder for small captures and tests. metas.size() is the
// stored frame count; frames holds that many RGBA8 frames back to back.
// metaCapacity 0 means "exactly metas.size()".
inline std::optional<std::vector<uint8_t>> SerializeBurstFile(uint32_t width, uint32_t height, uint32_t droppedCount,
                                                              uint32_t metaCapacity,
                                                              std::span<const BurstFrameMeta> metas,
                                                              std::span<const uint8_t> frames) {
  if (metas.size() > kBurstFileMaxFrames) {
    return std::nullopt;
  }
  BurstFileHeader header;
  header.Width = width;
  header.Height = height;
  header.FrameCount = static_cast<uint32_t>(metas.size());
  header.DroppedCount = droppedCount;
  header.MetaCapacity = metaCapacity == 0U ? header.FrameCount : metaCapacity;
  if (!IsValidBurstFileHeader(header) || frames.size() != BurstFileFrameBytes(header) * header.FrameCount) {
    return std::nullopt;
  }
  for (size_t i = 1; i < metas.size(); ++i) {
    if (metas[i].FrameIndex <= metas[i - 1U].FrameIndex) {
      return std::nullopt;
    }
  }
  std::vector<uint8_t> out(static_cast<size_t>(BurstFileTotalBytes(header)), uint8_t{0});
  const auto headerBytes = EncodeBurstFileHeader(header);
  std::memcpy(out.data(), headerBytes.data(), headerBytes.size());
  for (uint32_t i = 0; i < header.FrameCount; ++i) {
    const auto metaBytes = EncodeBurstFrameMeta(metas[i]);
    std::memcpy(out.data() + BurstFileMetaOffset(i), metaBytes.data(), metaBytes.size());
  }
  if (!frames.empty()) {
    std::memcpy(out.data() + BurstFileFrameDataOffset(header), frames.data(), frames.size());
  }
  return out;
}

struct BurstFileView {
  BurstFileHeader Header{};
  std::vector<BurstFrameMeta> Metas;
  // All stored frames back to back; points into the parsed buffer.
  std::span<const uint8_t> Frames;

  std::span<const uint8_t> Frame(uint32_t frame) const {
    const size_t frameBytes = static_cast<size_t>(BurstFileFrameBytes(Header));
    return Frames.subspan(frameBytes * frame, frameBytes);
  }
};

// Whole-file reader. Strict: the buffer must be exactly one well-formed
// file (no truncation, no trailing bytes), frame indices must rise and the
// unused part of the meta table must be zero.
inline std::optional<BurstFileView> ParseBurstFile(std::span<const uint8_t> bytes) {
  const std::optional<BurstFileHeader> header = DecodeBurstFileHeader(bytes);
  if (!header || bytes.size() != BurstFileTotalBytes(*header)) {
    return std::nullopt;
  }
  BurstFileView view;
  view.Header = *header;
  view.Metas.reserve(header->FrameCount);
  for (uint32_t i = 0; i < header->FrameCount; ++i) {
    const auto meta = DecodeBurstFrameMeta(bytes.subspan(static_cast<size_t>(BurstFileMetaOffset(i))));
    if (!meta || (i != 0U && meta->FrameIndex <= view.Metas.back().FrameIndex)) {
      return std::nullopt;
    }
    view.Metas.push_back(*meta);
  }
  const size_t dataOffset = static_cast<size_t>(BurstFileFrameDataOffset(*header));
  for (size_t i = static_cast<size_t>(BurstFileMetaOffset(header->FrameCount)); i < dataOffset; ++i) {
    if (bytes[i] != 0U) {
      return std::nullopt;
    }
  }
  view.Frames = bytes.subspan(dataOffset);
  return view;
}

} // namespace Fast::Deko3d
