#pragma once

// Page-checked bulk guest read over NativeA32Memory, wired as
// TitleCheatMemory::ReadBytesFn so a title hook reads a guest struct in one
// call instead of one Read32 per word.

#include "sm3dl_native_a32_memory.h"
#include "starboard_title_hooks.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace StarboardCtr {

// Copies [addr, addr + len) into dst. A range inside one mapped region (the
// usual guest struct) is one bounds-checked copy; otherwise the range is read
// page by page, each page slice checked on its own. False when any byte is
// unmapped (dst is then unspecified) or the range wraps past 0xFFFFFFFF.
[[nodiscard]] inline bool ReadNativeGuestBytes(const Sm3dlNativeGame::NativeA32Memory& memory,
                                               uint32_t addr, void* dst, size_t len) noexcept {
    if (len == 0U) {
        return true;
    }
    if (dst == nullptr || len - 1U > static_cast<size_t>(UINT32_MAX - addr)) {
        return false;
    }
    auto* out = static_cast<uint8_t*>(dst);
    if (memory.ReadBytes(addr, std::span<uint8_t>(out, len))) {
        return true;
    }
    return ReadGuestBytesByPage(addr, out, len,
                                [&memory](uint32_t at, uint8_t* to, size_t count) noexcept {
                                    return memory.ReadBytes(at, std::span<uint8_t>(to, count));
                                });
}

} // namespace StarboardCtr
