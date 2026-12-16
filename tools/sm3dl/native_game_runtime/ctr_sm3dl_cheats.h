#pragma once

// Optional, opt-in Super Mario 3D Land gameplay cheats (off by default).
//
// Activated only when a title explicitly sets TitleHooks::EnableSm3dlCheats
// AND the player enables one or more rows under the Settings -> Cheats tab.
// When every cheat is off, Update() returns immediately without reading or
// writing guest RAM, keeping default gameplay and determinism bit-identical.
//
// Memory layout verified from ARM32 disassembly of Europe v0 (CTR-P-AREP),
// Japan v0 (CTR-P-AREJ), and North America v0.3.0 (CTR-P-AREE, -8 code delta):
//   app        = *(uint32_t*)0x003E23C4
//   gameSys    = *(*(*(*(app + 0x14) + 0x1C) + 0x90) + 0x1B0)
//   holder     = *(gameSys + 0x20)   // GameDataHolder
//   fileArray  = *(holder + 0x04)
//   slot       = *(holder + 0x08)    // active save slot 0..2
//   file       = fileArray + slot * 0x60
//   sceneState = *(gameSys + 0x24)   // GameDataSceneState
//
// Verified fields:
//   file       + 0x04 : uint8_t  coins (0..99)
//   file       + 0x08 : uint8_t  reserve item ID
//   file       + 0x3E : int16_t  lives (0..1110)
//   sceneState + 0x00 : int32_t  course coins
//   sceneState + 0x08 : int32_t  course reserve item ID
//   sceneState + 0x18 : int32_t  remaining course timer ticks (22 ticks/s, max 0x55DA)
//   sceneState + 0x20 : int32_t  in-course flag (non-zero inside a course)
//
// Unknown builds fail signature verification and are left untouched.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <span>

namespace Sm3dlNativeGame {

struct CtrSm3dlCheatConfig {
    bool InfiniteLives = false;
    bool FreezeTimer = false;
    bool InfiniteCoins = false;
    // 0 = off; 1..5 = reserve item ID applied to both active file and course state.
    uint8_t ReserveItem = 0U;

    [[nodiscard]] constexpr bool AnyEnabled() const noexcept {
        return InfiniteLives || FreezeTimer || InfiniteCoins || ReserveItem != 0U;
    }
};

class CtrSm3dlCheats {
  public:
    static constexpr uint32_t kAppGlobalPtr = 0x003E23C4U;
    static constexpr uint32_t kFileStride = 0x60U;
    static constexpr uint32_t kMaxSaveSlots = 3U;
    static constexpr int16_t kMinInfiniteLives = 99;
    static constexpr int16_t kMaxLives = 1110;
    static constexpr int32_t kMaxCoins = 99;
    static constexpr int32_t kMaxTimerTicks = 0x55DA;

    // Guest heap bounds (linear heap + application heap).
    static constexpr uint32_t kHeapMin = 0x08000000U;
    static constexpr uint32_t kHeapMax = 0x1C000000U;

    struct BuildSignature {
        std::array<std::array<uint32_t, 2>, 8> Words{};
    };

    static constexpr std::array<BuildSignature, 2> kKnownBuilds{{
        // Europe v0 (CTR-P-AREP) and Japan v0 (CTR-P-AREJ).
        {{{
            {0x0028E694U, 0x003E23C4U}, // getApplication global pointer
            {0x002913D8U, 0xE59001B0U}, // ldr r0, [r0, #0x1B0] (GameSystem)
            {0x002913DCU, 0xE5900020U}, // ldr r0, [r0, #0x20]  (GameDataHolder)
            {0x0025BB70U, 0xE5900024U}, // ldr r0, [r0, #0x24]  (GameDataSceneState)
            {0x0025BB50U, 0xE1C000D4U}, // ldrd r0, [r0, #4]    (fileArray, slot)
            {0x0025B858U, 0xE5900018U}, // ldr r0, [r0, #0x18]  (remaining course timer)
            {0x0025B5E4U, 0xE3A02063U}, // mov r2, #99          (coin clamp)
            {0x00138C54U, 0xE1D013FEU}, // ldrsh r1, [r0, #0x3E] (lives)
        }}},
        // North America v0.3.0 (CTR-P-AREE): code 8 bytes lower, identical globals/offsets.
        {{{
            {0x0028E68CU, 0x003E23C4U},
            {0x002913D0U, 0xE59001B0U},
            {0x002913D4U, 0xE5900020U},
            {0x0025BB68U, 0xE5900024U},
            {0x0025BB48U, 0xE1C000D4U},
            {0x0025B850U, 0xE5900018U},
            {0x0025B5DCU, 0xE3A02063U},
            {0x00138C4CU, 0xE1D013FEU},
        }}},
    }};

    struct Stats {
        bool SignatureChecked = false;
        bool SignatureMatches = false;
        uint64_t LivesWrites = 0;
        uint64_t TimerWrites = 0;
        uint64_t CoinWrites = 0;
        uint64_t ReserveItemWrites = 0;
    };

    [[nodiscard]] const Stats& GetStats() const noexcept { return mStats; }

    void ResetTimerLatch() noexcept { mLatchedTimerTicks = 0; }
    void NoteStateRestored() noexcept {
        mStats.SignatureChecked = false;
        mStats.SignatureMatches = false;
        mLatchedTimerTicks = 0;
    }

    template <typename Memory>
    void Update(Memory& memory, const CtrSm3dlCheatConfig& config) noexcept {
        if (!config.FreezeTimer) {
            mLatchedTimerTicks = 0;
        }
        if (!config.AnyEnabled()) {
            return;
        }
        if (!EnsureSignatureChecked(memory)) {
            return;
        }

        uint32_t app = 0U;
        uint32_t a1 = 0U;
        uint32_t a2 = 0U;
        uint32_t a3 = 0U;
        uint32_t gameSys = 0U;
        if (!ReadU32(memory, kAppGlobalPtr, app) || !IsValidHeapPtr(app) ||
            !ReadU32(memory, app + 0x14U, a1) || !IsValidHeapPtr(a1) ||
            !ReadU32(memory, a1 + 0x1CU, a2) || !IsValidHeapPtr(a2) ||
            !ReadU32(memory, a2 + 0x90U, a3) || !IsValidHeapPtr(a3) ||
            !ReadU32(memory, a3 + 0x1B0U, gameSys) || !IsValidHeapPtr(gameSys)) {
            mLatchedTimerTicks = 0;
            return;
        }

        uint32_t holder = 0U;
        uint32_t sceneState = 0U;
        const bool hasHolder = ReadU32(memory, gameSys + 0x20U, holder) && IsValidHeapPtr(holder);
        const bool hasScene = ReadU32(memory, gameSys + 0x24U, sceneState) && IsValidHeapPtr(sceneState);

        uint32_t activeFile = 0U;
        if (hasHolder) {
            uint32_t fileArray = 0U;
            uint32_t slot = 0U;
            if (ReadU32(memory, holder + 0x04U, fileArray) &&
                ReadU32(memory, holder + 0x08U, slot) &&
                IsValidHeapPtr(fileArray) && slot < kMaxSaveSlots) {
                const uint32_t candidate = fileArray + slot * kFileStride;
                if (memory.IsMapped(candidate, kFileStride)) {
                    activeFile = candidate;
                }
            }
        }

        int32_t inCourse = 0;
        if (hasScene && memory.IsMapped(sceneState, 0x28U)) {
            ReadS32(memory, sceneState + 0x20U, inCourse);
        }

        if (config.InfiniteLives && activeFile != 0U) {
            int16_t lives = 0;
            if (ReadS16(memory, activeFile + 0x3EU, lives) &&
                lives >= 0 && lives <= kMaxLives && lives < kMinInfiniteLives) {
                if (WriteS16(memory, activeFile + 0x3EU, kMinInfiniteLives)) {
                    ++mStats.LivesWrites;
                }
            }
        }

        if (config.InfiniteCoins) {
            if (activeFile != 0U) {
                uint8_t fileCoins = 0U;
                if (ReadU8(memory, activeFile + 0x04U, fileCoins) &&
                    fileCoins != static_cast<uint8_t>(kMaxCoins)) {
                    if (WriteU8(memory, activeFile + 0x04U, static_cast<uint8_t>(kMaxCoins))) {
                        ++mStats.CoinWrites;
                    }
                }
            }
            if (hasScene && inCourse != 0) {
                int32_t sceneCoins = 0;
                if (ReadS32(memory, sceneState + 0x00U, sceneCoins) &&
                    sceneCoins >= 0 && sceneCoins != kMaxCoins) {
                    if (WriteS32(memory, sceneState + 0x00U, kMaxCoins)) {
                        ++mStats.CoinWrites;
                    }
                }
            }
        }

        if (config.FreezeTimer) {
            if (hasScene && inCourse != 0) {
                int32_t ticks = 0;
                if (ReadS32(memory, sceneState + 0x18U, ticks) &&
                    ticks > 0 && ticks <= kMaxTimerTicks) {
                    if (ticks > mLatchedTimerTicks) {
                        mLatchedTimerTicks = ticks;
                    } else if (ticks < mLatchedTimerTicks) {
                        if (WriteS32(memory, sceneState + 0x18U, mLatchedTimerTicks)) {
                            ++mStats.TimerWrites;
                        }
                    }
                } else {
                    mLatchedTimerTicks = 0;
                }
            } else {
                mLatchedTimerTicks = 0;
            }
        }

        if (config.ReserveItem != 0U) {
            const uint8_t itemByte = config.ReserveItem;
            const int32_t itemWord = static_cast<int32_t>(config.ReserveItem);
            if (activeFile != 0U) {
                uint8_t curFileItem = 0U;
                if (ReadU8(memory, activeFile + 0x08U, curFileItem) && curFileItem != itemByte) {
                    if (WriteU8(memory, activeFile + 0x08U, itemByte)) {
                        ++mStats.ReserveItemWrites;
                    }
                }
            }
            if (hasScene && inCourse != 0) {
                int32_t curSceneItem = 0;
                if (ReadS32(memory, sceneState + 0x08U, curSceneItem) && curSceneItem != itemWord) {
                    if (WriteS32(memory, sceneState + 0x08U, itemWord)) {
                        ++mStats.ReserveItemWrites;
                    }
                }
            }
        }
    }

  private:
    static constexpr bool IsValidHeapPtr(uint32_t addr) noexcept {
        return (addr & 3U) == 0U && addr >= kHeapMin && addr < kHeapMax;
    }

    template <typename Memory>
    static bool ReadU32(Memory& memory, uint32_t addr, uint32_t& out) noexcept {
        if (!memory.IsMapped(addr, 4U)) return false;
        return memory.Read32(addr, &out);
    }

    template <typename Memory>
    static bool ReadS32(Memory& memory, uint32_t addr, int32_t& out) noexcept {
        uint32_t raw = 0U;
        if (!ReadU32(memory, addr, raw)) return false;
        std::memcpy(&out, &raw, sizeof(out));
        return true;
    }

    template <typename Memory>
    static bool WriteS32(Memory& memory, uint32_t addr, int32_t value) noexcept {
        if (!memory.IsMapped(addr, 4U)) return false;
        std::array<uint8_t, 4> bytes{};
        std::memcpy(bytes.data(), &value, sizeof(value));
        return memory.WriteHostBytes(addr, bytes);
    }

    template <typename Memory>
    static bool ReadS16(Memory& memory, uint32_t addr, int16_t& out) noexcept {
        if (!memory.IsMapped(addr, 2U)) return false;
        uint16_t raw = 0U;
        if (!memory.Read16(addr, &raw)) return false;
        std::memcpy(&out, &raw, sizeof(out));
        return true;
    }

    template <typename Memory>
    static bool WriteS16(Memory& memory, uint32_t addr, int16_t value) noexcept {
        if (!memory.IsMapped(addr, 2U)) return false;
        std::array<uint8_t, 2> bytes{};
        std::memcpy(bytes.data(), &value, sizeof(value));
        return memory.WriteHostBytes(addr, bytes);
    }

    template <typename Memory>
    static bool ReadU8(Memory& memory, uint32_t addr, uint8_t& out) noexcept {
        if (!memory.IsMapped(addr, 1U)) return false;
        return memory.Read8(addr, &out);
    }

    template <typename Memory>
    static bool WriteU8(Memory& memory, uint32_t addr, uint8_t value) noexcept {
        if (!memory.IsMapped(addr, 1U)) return false;
        const std::array<uint8_t, 1> bytes{value};
        return memory.WriteHostBytes(addr, bytes);
    }

    template <typename Memory>
    bool EnsureSignatureChecked(Memory& memory) noexcept {
        if (mStats.SignatureChecked) {
            return mStats.SignatureMatches;
        }
        mStats.SignatureChecked = true;
        for (const auto& build : kKnownBuilds) {
            bool matched = true;
            for (const auto& [addr, expected] : build.Words) {
                uint32_t actual = 0U;
                if (!ReadU32(memory, addr, actual) || actual != expected) {
                    matched = false;
                    break;
                }
            }
            if (matched) {
                mStats.SignatureMatches = true;
                return true;
            }
        }
        mStats.SignatureMatches = false;
        return false;
    }

    Stats mStats{};
    int32_t mLatchedTimerTicks = 0;
};

} // namespace Sm3dlNativeGame
