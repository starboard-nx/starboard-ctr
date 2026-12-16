#pragma once

// Optional, opt-in Super Mario 3D Land gameplay cheats (off by default).
//
// Activated only when a title explicitly sets TitleHooks::EnableSm3dlCheats
// AND the player enables one or more rows under the Settings -> Cheats tab.
// When every cheat is off (and no custom reserve hooks are currently patched),
// Update() returns immediately without reading or writing guest RAM, keeping
// default gameplay and determinism bit-identical.
//
// Memory layout and symbol addresses verified from ARM32 disassembly of
// Europe v0 (CTR-P-AREP), Japan v0 (CTR-P-AREJ), and North America v0.3.0
// (CTR-P-AREE, exact -8 code delta with identical data/vtable addresses):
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
// Custom reserve items (6 = Super Star, 7 = Propeller Box):
//   1. No precompiled title AOT plugin changes are needed: two signature-verified
//      vtable slots are redirected only while ReserveItem != 0:
//        - PartsModel::vtable[6] (makeActorDead) inside ItemStockLayout::ctor
//          pre-declares the stage's SuperStar pool in ItemGenerator (SceneObj 10)
//          and initialises two dead BlockPropeller actors so both work on every
//          course, even stages that never normally contain them.
//        - KinokoSuper::ItemActor vtable[1] (appearFromStock), guarded by the
//          exact return address inside ItemStock::useStockItem, redirects the
//          reserve drop to appearSuperStar() (with an immediate PlayerSuperStar
//          fallback if toggled mid-course) or spawns and equips one of the
//          stage's BlockPropeller actors directly onto Mario.
//   2. ItemStockLayout plays a dedicated "Stock" animation on PartsModel[0]
//      that SuperStar.szs / BlockPropeller.szs do not contain, so the HUD
//      reserve box keeps the native slot-1 icon while dropping the genuine 3D
//      Super Star / Propeller Box in-world.
//
// Unknown builds fail signature verification and are left untouched.

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>

namespace Sm3dlNativeGame {

struct CtrSm3dlCheatConfig {
    bool InfiniteLives = false;
    bool FreezeTimer = false;
    bool InfiniteCoins = false;
    // 0 = off; 1..5 = native reserve item IDs; 6 = Super Star; 7 = Propeller Box.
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

    static constexpr uint8_t kReserveMushroom = 1U;
    static constexpr uint8_t kReserveSuperStar = 6U;
    static constexpr uint8_t kReservePropellerBox = 7U;
    static constexpr uint8_t kMaxReserveItem = kReservePropellerBox;

    // Guest heap bounds (linear heap + application heap).
    static constexpr uint32_t kHeapMin = 0x08000000U;
    static constexpr uint32_t kHeapMax = 0x1C000000U;

    // Synthetic hook PCs outside valid 3DS code/RAM ranges (distinct from
    // CtrWidescreenFrustum's 0xFFFF0100..0xFFFF0104 range).
    static constexpr uint32_t kStageInitPrePc = 0xFFFF0200U;
    static constexpr uint32_t kStageInitAfterDeadPc = 0xFFFF0204U;
    static constexpr uint32_t kStageInitAfterGetGenPc = 0xFFFF0208U;
    static constexpr uint32_t kStageInitAfterGetStockPc = 0xFFFF020CU;
    static constexpr uint32_t kStageInitAfterDeclStarPc = 0xFFFF0210U;
    static constexpr uint32_t kStageInitAfterNewPropPc = 0xFFFF0214U;
    static constexpr uint32_t kStageInitAfterCtorPropPc = 0xFFFF0218U;
    static constexpr uint32_t kStageInitAfterInitPropPc = 0xFFFF021CU;

    static constexpr uint32_t kReserveDropPrePc = 0xFFFF0220U;
    static constexpr uint32_t kReserveDropPostPc = 0xFFFF0224U;
    static constexpr uint32_t kReserveDropAfterSetTransPc = 0xFFFF0228U;
    static constexpr uint32_t kReserveDropAfterGetPlayerPc = 0xFFFF022CU;
    static constexpr uint32_t kReserveDropAfterPropAppearPc = 0xFFFF0230U;
    static constexpr uint32_t kReserveDropAfterPropPlayerPc = 0xFFFF0234U;

    static constexpr uint32_t kStageFrameMagic = 0x53425349U; // "SBSI"
    static constexpr uint32_t kStageFrameBytes = 48U;
    static constexpr uint32_t kDropFrameMagic = 0x53425244U; // "SBRD"
    static constexpr uint32_t kDropFrameBytes = 32U;
    static constexpr uint32_t kBlockPropellerSize = 124U;
    static constexpr size_t kBlockPropellerPoolCount = 2U;

    struct BuildInfo {
        std::array<std::array<uint32_t, 2>, 8> Words{};
        uint32_t PartsMakeActorDeadSlot = 0U;
        uint32_t PartsMakeActorDeadPc = 0U;
        uint32_t ItemStockLayoutPartsDeadRetPc = 0U;
        uint32_t KinokoAppearFromStockSlot = 0U;
        uint32_t KinokoAppearFromStockPc = 0U;
        uint32_t UseStockItemAfterMushroomPc = 0U;
        uint32_t GetSceneObjPc = 0U;
        uint32_t DeclareSuperStarPc = 0U;
        uint32_t AppearSuperStarPc = 0U;
        uint32_t OperatorNewPc = 0U;
        uint32_t BlockPropellerCtorPc = 0U;
        uint32_t InitActorPc = 0U;
        uint32_t SetTransPc = 0U;
        uint32_t BlockPropellerAppearPc = 0U;
        uint32_t BlockPropellerReceiveMsgPc = 0U;
        uint32_t BlockPropellerVtable = 0U;
        uint32_t GetPlayerActorPc = 0U;
        uint32_t PlayerSuperStarStartPc = 0U;
        uint32_t SafeStringVtable = 0U;
        uint32_t ItemStockNameStr = 0U;
        uint32_t BlockPropellerStr = 0U;
        uint32_t SuperStarStr = 0U;
        uint32_t KinokoSuperStr = 0U;
        uint32_t ItemStockModelTableSlot0 = 0U;
    };

    static constexpr std::array<BuildInfo, 2> kKnownBuilds{{
        // Europe v0 (CTR-P-AREP) and Japan v0 (CTR-P-AREJ).
        {
            {{
                {0x0028E694U, 0x003E23C4U}, // getApplication global pointer
                {0x002913D8U, 0xE59001B0U}, // ldr r0, [r0, #0x1B0] (GameSystem)
                {0x002913DCU, 0xE5900020U}, // ldr r0, [r0, #0x20]  (GameDataHolder)
                {0x0025BB70U, 0xE5900024U}, // ldr r0, [r0, #0x24]  (GameDataSceneState)
                {0x0025BB50U, 0xE1C000D4U}, // ldrd r0, [r0, #4]    (fileArray, slot)
                {0x0025B858U, 0xE5900018U}, // ldr r0, [r0, #0x18]  (remaining course timer)
                {0x0025B5E4U, 0xE3A02063U}, // mov r2, #99          (coin clamp)
                {0x00138C54U, 0xE1D013FEU}, // ldrsh r1, [r0, #0x3E] (lives)
            }},
            0x003D7994U, // PartsModel::vtable[6] (makeActorDead)
            0x0027D250U, // LiveActor::makeActorDead
            0x00158B0CU, // return PC inside ItemStockLayout::ctor loop
            0x003C62C0U, // KinokoSuper::ItemActor vtable[1] (appearFromStock)
            0x00376C0CU, // KinokoSuper::appearFromStock thunk
            0x0018ACA0U, // return PC inside ItemStock::useStockItem after appearMushroom
            0x002775C0U, // al::getSceneObj
            0x0011C008U, // ItemGenerator::declareSuperStar
            0x002CF4ECU, // appearSuperStar wrapper
            0x002932B0U, // operator new(size_t)
            0x001534F0U, // BlockPropeller::BlockPropeller(const sead::SafeString&)
            0x0027EE64U, // al::initActor(LiveActor*, const ActorInitInfo&)
            0x0027F394U, // al::setTrans(LiveActor*, const Vector3f&)
            0x00152AD4U, // BlockPropeller::appear
            0x0015282CU, // BlockPropeller::receiveMsg
            0x003C9364U, // BlockPropeller primary vtable
            0x00189160U, // getPlayerActor
            0x0019F84CU, // PlayerSuperStar::start
            0x003D9C3CU, // sead::SafeStringBase<char> vtable
            0x0018A9ACU, // ItemStock Shift-JIS owner name
            0x00152A7CU, // "BlockPropeller"
            0x003E03B4U, // "SuperStar"
            0x003DB5B2U, // "KinokoSuper"
            0x003E29C8U, // ItemStock model name table [0]
        },
        // North America v0.3.0 (CTR-P-AREE): code 8 bytes lower, identical globals/vtables.
        {
            {{
                {0x0028E68CU, 0x003E23C4U},
                {0x002913D0U, 0xE59001B0U},
                {0x002913D4U, 0xE5900020U},
                {0x0025BB68U, 0xE5900024U},
                {0x0025BB48U, 0xE1C000D4U},
                {0x0025B850U, 0xE5900018U},
                {0x0025B5DCU, 0xE3A02063U},
                {0x00138C4CU, 0xE1D013FEU},
            }},
            0x003D7994U,
            0x0027D248U,
            0x00158B04U,
            0x003C62C0U,
            0x00376C04U,
            0x0018AC98U,
            0x002775B8U,
            0x0011C000U,
            0x002CF4E4U,
            0x002932A8U,
            0x001534E8U,
            0x0027EE5CU,
            0x0027F38CU,
            0x00152ACCU,
            0x00152824U,
            0x003C9364U,
            0x00189158U,
            0x0019F844U,
            0x003D9C3CU,
            0x0018A9A4U,
            0x00152A74U,
            0x003E03B4U,
            0x003DB5B2U,
            0x003E29C8U,
        },
    }};

    struct Stats {
        bool SignatureChecked = false;
        bool SignatureMatches = false;
        bool StageInitHookPatched = false;
        bool ReserveDropHookPatched = false;
        uint64_t LivesWrites = 0;
        uint64_t TimerWrites = 0;
        uint64_t CoinWrites = 0;
        uint64_t ReserveItemWrites = 0;
        uint64_t PatchWrites = 0;
        uint64_t StageCustomInits = 0;
        uint64_t CustomSuperStarDrops = 0;
        uint64_t CustomSuperStarFallbacks = 0;
        uint64_t CustomPropellerDrops = 0;
    };

    [[nodiscard]] const Stats& GetStats() const noexcept { return mStats; }
    [[nodiscard]] bool HasPatchedHooks() const noexcept {
        return mStats.StageInitHookPatched || mStats.ReserveDropHookPatched || mModelIconPatched;
    }

    void ResetTimerLatch() noexcept { mLatchedTimerTicks = 0; }
    void NoteStateRestored() noexcept {
        mStats.SignatureChecked = false;
        mStats.SignatureMatches = false;
        mStats.StageInitHookPatched = false;
        mStats.ReserveDropHookPatched = false;
        mModelIconPatched = false;
        mBuild = nullptr;
        mLatchedTimerTicks = 0;
        mActiveReserveItem = 0U;
        mStageItemStock = 0U;
        mStageSuperStarReady = false;
        mStageBlockPropellers = {};
        mInStageInitHook = false;
    }

    [[nodiscard]] bool HandlesPc(uint32_t pc) const noexcept {
        return pc >= kStageInitPrePc && pc <= kReserveDropAfterPropPlayerPc && (pc & 3U) == 0U;
    }

    template <typename Memory>
    void Update(Memory& memory, const CtrSm3dlCheatConfig& config) noexcept {
        if (!config.FreezeTimer) {
            mLatchedTimerTicks = 0;
        }
        const uint8_t clampedReserve =
            config.ReserveItem <= kMaxReserveItem ? config.ReserveItem : uint8_t{0U};
        mActiveReserveItem = clampedReserve;

        // Fast zero-touch path when all cheats are off and no hooks were ever patched.
        if (!config.AnyEnabled() && !HasPatchedHooks()) {
            return;
        }
        if (!EnsureSignatureChecked(memory) || mBuild == nullptr) {
            return;
        }

        // Sync vtable hooks and HUD model slot for custom reserve items.
        SyncCustomReserveHooks(memory, clampedReserve);

        if (!config.AnyEnabled()) {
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

        if (clampedReserve != 0U) {
            // Custom reserve items (6 = Super Star, 7 = Propeller Box) ride on native
            // slot 1 (Mushroom) so ItemStock handles HUD display, permissions, sound
            // effects, and drop coordinates natively before our vtable trampoline runs.
            const uint8_t nativeSlot =
                (clampedReserve >= kReserveSuperStar) ? kReserveMushroom : clampedReserve;
            const int32_t itemWord = static_cast<int32_t>(nativeSlot);
            if (activeFile != 0U) {
                uint8_t curFileItem = 0U;
                if (ReadU8(memory, activeFile + 0x08U, curFileItem) && curFileItem != nativeSlot) {
                    if (WriteU8(memory, activeFile + 0x08U, nativeSlot)) {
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

    // Executes synthetic trampoline PCs on the guest thread.
    template <typename GuestState, typename Memory>
    bool ExecuteHook(uint32_t pc, GuestState& state, Memory& memory, uint32_t* nextPc) noexcept {
        if (!HandlesPc(pc) || mBuild == nullptr) {
            return false;
        }
        const auto branchTo = [&](uint32_t target) noexcept {
            state.r[15] = target;
            if (nextPc != nullptr) *nextPc = target;
            return true;
        };

        // --- Stage Init Trampoline (PartsModel::vtable[6] -> makeActorDead) ---
        if (pc == kStageInitPrePc) {
            const uint32_t sp = state.r[13];
            const uint32_t actorInitInfo = state.r[8];
            if (mInStageInitHook || mActiveReserveItem == 0U ||
                state.r[14] != mBuild->ItemStockLayoutPartsDeadRetPc ||
                state.r[4] != 0U ||
                sp < 0x00100000U || (sp & 3U) != 0U ||
                actorInitInfo < 0x00100000U || (actorInitInfo & 3U) != 0U) {
                return branchTo(mBuild->PartsMakeActorDeadPc);
            }

            const uint32_t frameSp = sp - kStageFrameBytes;
            if (!memory.Write32(frameSp + 0x00U, state.r[14]) ||
                !memory.Write32(frameSp + 0x04U, actorInitInfo) ||
                !memory.Write32(frameSp + 0x08U, 0U) ||
                !memory.Write32(frameSp + 0x0CU, 0U) ||
                !memory.Write32(frameSp + 0x10U, 0U) ||
                !memory.Write32(frameSp + 0x14U, 0U) ||
                !memory.Write32(frameSp + 0x18U, mBuild->SafeStringVtable) ||
                !memory.Write32(frameSp + 0x1CU, mBuild->BlockPropellerStr) ||
                !memory.Write32(frameSp + 0x20U, state.r[4]) ||
                !memory.Write32(frameSp + 0x24U, state.r[5]) ||
                !memory.Write32(frameSp + 0x28U, kStageFrameMagic) ||
                !memory.Write32(frameSp + 0x2CU, 0U)) {
                return branchTo(mBuild->PartsMakeActorDeadPc);
            }

            mInStageInitHook = true;
            state.r[13] = frameSp;
            state.r[14] = kStageInitAfterDeadPc;
            return branchTo(mBuild->PartsMakeActorDeadPc);
        }

        const auto finishStageInit = [&]() noexcept -> bool {
            const uint32_t frameSp = state.r[13];
            uint32_t savedLr = 0U, savedR4 = 0U, savedR5 = 0U, magic = 0U;
            if (!memory.Read32(frameSp + 0x00U, &savedLr) ||
                !memory.Read32(frameSp + 0x20U, &savedR4) ||
                !memory.Read32(frameSp + 0x24U, &savedR5) ||
                !memory.Read32(frameSp + 0x28U, &magic) ||
                magic != kStageFrameMagic) {
                mInStageInitHook = false;
                return false;
            }
            mInStageInitHook = false;
            state.r[4] = savedR4;
            state.r[5] = savedR5;
            state.r[13] = frameSp + kStageFrameBytes;
            return branchTo(savedLr);
        };

        if (pc == kStageInitAfterDeadPc) {
            mStageItemStock = 0U;
            mStageSuperStarReady = false;
            mStageBlockPropellers = {};
            state.r[0] = 10U; // SceneObj 10 = ItemGenerator
            state.r[14] = kStageInitAfterGetGenPc;
            return branchTo(mBuild->GetSceneObjPc);
        }

        if (pc == kStageInitAfterGetGenPc) {
            const uint32_t frameSp = state.r[13];
            const uint32_t itemGen = state.r[0];
            if (!IsValidHeapPtr(itemGen) || !memory.Write32(frameSp + 0x08U, itemGen)) {
                return finishStageInit();
            }
            state.r[0] = 18U; // SceneObj 18 = ItemStock (+8 offset)
            state.r[14] = kStageInitAfterGetStockPc;
            return branchTo(mBuild->GetSceneObjPc);
        }

        if (pc == kStageInitAfterGetStockPc) {
            const uint32_t frameSp = state.r[13];
            const uint32_t rawStock = state.r[0];
            uint32_t itemGen = 0U, actorInitInfo = 0U;
            if (rawStock <= 8U || !IsValidHeapPtr(rawStock - 8U) ||
                !memory.Read32(frameSp + 0x08U, &itemGen) ||
                !memory.Read32(frameSp + 0x04U, &actorInitInfo)) {
                return finishStageInit();
            }
            const uint32_t itemStock = rawStock - 8U;
            (void)memory.Write32(frameSp + 0x0CU, itemStock);
            mStageItemStock = itemStock;

            // Declare SuperStar pool in ItemGenerator owned by ItemStock.
            state.r[0] = itemGen;
            state.r[1] = itemStock;
            state.r[2] = mBuild->ItemStockNameStr;
            state.r[3] = actorInitInfo;
            state.r[14] = kStageInitAfterDeclStarPc;
            return branchTo(mBuild->DeclareSuperStarPc);
        }

        if (pc == kStageInitAfterDeclStarPc) {
            mStageSuperStarReady = true;
            state.r[0] = kBlockPropellerSize;
            state.r[14] = kStageInitAfterNewPropPc;
            return branchTo(mBuild->OperatorNewPc);
        }

        if (pc == kStageInitAfterNewPropPc) {
            const uint32_t frameSp = state.r[13];
            const uint32_t propPtr = state.r[0];
            if (!IsValidHeapPtr(propPtr) || !memory.Write32(frameSp + 0x10U, propPtr)) {
                ++mStats.StageCustomInits;
                return finishStageInit();
            }
            state.r[0] = propPtr;
            state.r[1] = frameSp + 0x18U; // sead::SafeString{"BlockPropeller"}
            state.r[14] = kStageInitAfterCtorPropPc;
            return branchTo(mBuild->BlockPropellerCtorPc);
        }

        if (pc == kStageInitAfterCtorPropPc) {
            const uint32_t frameSp = state.r[13];
            uint32_t propPtr = 0U, actorInitInfo = 0U;
            if (!memory.Read32(frameSp + 0x10U, &propPtr) ||
                !memory.Read32(frameSp + 0x04U, &actorInitInfo)) {
                return finishStageInit();
            }
            state.r[0] = propPtr;
            state.r[1] = actorInitInfo;
            state.r[14] = kStageInitAfterInitPropPc;
            return branchTo(mBuild->InitActorPc);
        }

        if (pc == kStageInitAfterInitPropPc) {
            const uint32_t frameSp = state.r[13];
            uint32_t propPtr = 0U, propIdx = 0U;
            if (memory.Read32(frameSp + 0x10U, &propPtr) &&
                memory.Read32(frameSp + 0x14U, &propIdx) &&
                propIdx < kBlockPropellerPoolCount) {
                mStageBlockPropellers[propIdx] = propPtr;
                ++propIdx;
                (void)memory.Write32(frameSp + 0x14U, propIdx);
                if (propIdx < kBlockPropellerPoolCount) {
                    state.r[0] = kBlockPropellerSize;
                    state.r[14] = kStageInitAfterNewPropPc;
                    return branchTo(mBuild->OperatorNewPc);
                }
            }
            ++mStats.StageCustomInits;
            return finishStageInit();
        }

        // --- Reserve Drop Trampoline (KinokoSuper::ItemActor vtable[1]) ---
        if (pc == kReserveDropPrePc) {
            const uint32_t sp = state.r[13];
            const bool fromUseStockItem = (state.r[14] == mBuild->UseStockItemAfterMushroomPc);
            const bool wantStar = (mActiveReserveItem == kReserveSuperStar);
            const bool wantProp = (mActiveReserveItem == kReservePropellerBox);
            if (!fromUseStockItem || (!wantStar && !wantProp) ||
                sp < 0x00100000U || (sp & 3U) != 0U) {
                return branchTo(mBuild->KinokoAppearFromStockPc);
            }

            const uint32_t frameSp = sp - kDropFrameBytes;
            if (!memory.Write32(frameSp + 0x00U, state.r[14]) ||
                !memory.Write32(frameSp + 0x04U, 0U) ||
                !memory.Write32(frameSp + 0x18U, kDropFrameMagic) ||
                !memory.Write32(frameSp + 0x1CU, 0U)) {
                return branchTo(mBuild->KinokoAppearFromStockPc);
            }

            if (wantStar) {
                const uint32_t itemStock = state.r[5];
                if (mStageSuperStarReady && IsValidHeapPtr(itemStock) && itemStock == mStageItemStock) {
                    // Drop a genuine 3D Super Star at the exact ItemStock drop pose.
                    state.r[0] = itemStock;
                    // r1 (pos) and r2 (quat) already hold ItemStock::useStockItem's values.
                    state.r[13] = frameSp;
                    state.r[14] = kReserveDropPostPc;
                    ++mStats.CustomSuperStarDrops;
                    return branchTo(mBuild->AppearSuperStarPc);
                }
                // Mid-course toggle before stage pool declaration: grant genuine
                // PlayerSuperStar invincibility directly so the cheat still works
                // immediately without forcing a course reload.
                state.r[13] = frameSp;
                state.r[14] = kReserveDropAfterGetPlayerPc;
                return branchTo(mBuild->GetPlayerActorPc);
            }

            // wantProp: select a dead or idle BlockPropeller from our 2-actor pool.
            const uint32_t prop = SelectReadyBlockPropeller(memory);
            if (prop == 0U) {
                return branchTo(mBuild->KinokoAppearFromStockPc);
            }

            // Copy ItemStock's drop position (Head + (0, +50, 0)) into our stack
            // frame and lower Y (-75 units, right onto Mario's torso/head) so
            // Mario immediately equips the Propeller Box when it spawns.
            uint32_t pxBits = 0U, pyBits = 0U, pzBits = 0U;
            const uint32_t posAddr = state.r[1];
            uint32_t targetPosAddr = posAddr;
            if (posAddr >= 0x00100000U && (posAddr & 3U) == 0U &&
                memory.Read32(posAddr + 0U, &pxBits) &&
                memory.Read32(posAddr + 4U, &pyBits) &&
                memory.Read32(posAddr + 8U, &pzBits)) {
                const float adjustedY = std::bit_cast<float>(pyBits) - 75.0F;
                if (memory.Write32(frameSp + 0x08U, pxBits) &&
                    memory.Write32(frameSp + 0x0CU, std::bit_cast<uint32_t>(adjustedY)) &&
                    memory.Write32(frameSp + 0x10U, pzBits)) {
                    targetPosAddr = frameSp + 0x08U;
                }
            }

            (void)memory.Write32(frameSp + 0x04U, prop);
            state.r[0] = prop;
            state.r[1] = targetPosAddr;
            state.r[13] = frameSp;
            state.r[14] = kReserveDropAfterSetTransPc;
            return branchTo(mBuild->SetTransPc);
        }

        if (pc == kReserveDropAfterSetTransPc) {
            const uint32_t frameSp = state.r[13];
            uint32_t prop = 0U, magic = 0U;
            if (!memory.Read32(frameSp + 0x04U, &prop) ||
                !memory.Read32(frameSp + 0x18U, &magic) ||
                magic != kDropFrameMagic || !IsValidHeapPtr(prop)) {
                return false;
            }
            state.r[0] = prop;
            state.r[14] = kReserveDropAfterPropAppearPc;
            ++mStats.CustomPropellerDrops;
            return branchTo(mBuild->BlockPropellerAppearPc);
        }

        if (pc == kReserveDropAfterPropAppearPc) {
            const uint32_t frameSp = state.r[13];
            uint32_t magic = 0U;
            if (!memory.Read32(frameSp + 0x18U, &magic) || magic != kDropFrameMagic) {
                return false;
            }
            state.r[14] = kReserveDropAfterPropPlayerPc;
            return branchTo(mBuild->GetPlayerActorPc);
        }

        if (pc == kReserveDropAfterPropPlayerPc) {
            const uint32_t frameSp = state.r[13];
            uint32_t savedLr = 0U, prop = 0U, magic = 0U;
            if (!memory.Read32(frameSp + 0x00U, &savedLr) ||
                !memory.Read32(frameSp + 0x04U, &prop) ||
                !memory.Read32(frameSp + 0x18U, &magic) ||
                magic != kDropFrameMagic) {
                return false;
            }
            const uint32_t player = state.r[0];
            const uint32_t playerSensor = FindHitSensor(memory, player, true, nullptr);
            const uint32_t propSensor = FindHitSensor(memory, prop, false, "Body");
            if (IsValidHeapPtr(prop) && IsValidHeapPtr(playerSensor) && IsValidHeapPtr(propSensor)) {
                // Deliver SM3DL's native PlayerTouch message (msg=3) to the freshly
                // appeared BlockPropeller so Mario immediately wears it if he isn't
                // already wearing a box.
                state.r[0] = prop;
                state.r[1] = 3U;
                state.r[2] = playerSensor;
                state.r[3] = propSensor;
                state.r[14] = kReserveDropPostPc;
                return branchTo(mBuild->BlockPropellerReceiveMsgPc);
            }
            state.r[13] = frameSp + kDropFrameBytes;
            return branchTo(savedLr);
        }

        if (pc == kReserveDropAfterGetPlayerPc) {
            const uint32_t frameSp = state.r[13];
            uint32_t savedLr = 0U, magic = 0U;
            if (!memory.Read32(frameSp + 0x00U, &savedLr) ||
                !memory.Read32(frameSp + 0x18U, &magic) ||
                magic != kDropFrameMagic) {
                return false;
            }
            const uint32_t player = state.r[0];
            uint32_t pCore = 0U, starCtrl = 0U;
            if (IsValidHeapPtr(player) &&
                memory.Read32(player + 0x74U, &pCore) && IsValidHeapPtr(pCore) &&
                memory.Read32(pCore + 0x54U, &starCtrl) && IsValidHeapPtr(starCtrl)) {
                state.r[0] = starCtrl;
                state.r[14] = kReserveDropPostPc;
                ++mStats.CustomSuperStarFallbacks;
                return branchTo(mBuild->PlayerSuperStarStartPc);
            }
            state.r[13] = frameSp + kDropFrameBytes;
            return branchTo(savedLr);
        }

        if (pc == kReserveDropPostPc) {
            const uint32_t frameSp = state.r[13];
            uint32_t savedLr = 0U, magic = 0U;
            if (!memory.Read32(frameSp + 0x00U, &savedLr) ||
                !memory.Read32(frameSp + 0x18U, &magic) ||
                magic != kDropFrameMagic) {
                return false;
            }
            state.r[13] = frameSp + kDropFrameBytes;
            return branchTo(savedLr);
        }

        return false;
    }

  private:
    static constexpr bool IsValidHeapPtr(uint32_t addr) noexcept {
        return (addr & 3U) == 0U && addr >= kHeapMin && addr < kHeapMax;
    }

    template <typename Memory>
    static uint32_t FindHitSensor(Memory& memory, uint32_t actor, bool wantPlayerSensor,
                                  const char* wantName) noexcept {
        uint32_t keeper = 0U;
        if (!IsValidHeapPtr(actor) || !memory.Read32(actor + 0x30U, &keeper) ||
            !IsValidHeapPtr(keeper)) {
            return 0U;
        }
        uint32_t countU = 0U, arr = 0U;
        if (!memory.Read32(keeper + 0x04U, &countU) ||
            !memory.Read32(keeper + 0x08U, &arr) || !IsValidHeapPtr(arr)) {
            return 0U;
        }
        const uint32_t count = std::min<uint32_t>(countU, 64U);
        uint32_t firstValid = 0U;
        for (uint32_t i = 0U; i < count; ++i) {
            uint32_t sensor = 0U;
            if (!memory.Read32(arr + i * 4U, &sensor) || !IsValidHeapPtr(sensor)) continue;
            if (firstValid == 0U) firstValid = sensor;
            if (wantPlayerSensor) {
                uint32_t type = 0U;
                if (memory.Read32(sensor + 0x04U, &type) && (type == 1U || type == 15U)) {
                    return sensor;
                }
            }
            if (wantName != nullptr) {
                uint32_t namePtr = 0U;
                if (!memory.Read32(sensor + 0x00U, &namePtr) || namePtr < 0x00100000U) continue;
                bool match = true;
                for (size_t j = 0U;; ++j) {
                    uint8_t ch = 0U;
                    if (!memory.Read8(namePtr + static_cast<uint32_t>(j), &ch) ||
                        ch != static_cast<uint8_t>(wantName[j])) {
                        match = false;
                        break;
                    }
                    if (wantName[j] == '\0') break;
                }
                if (match) return sensor;
            }
        }
        // Match HitSensorKeeper::getSensor's single-sensor fast path.
        if (!wantPlayerSensor && count == 1U) return firstValid;
        return 0U;
    }

    template <typename Memory>
    uint32_t SelectReadyBlockPropeller(Memory& memory) const noexcept {
        uint32_t fallbackAlive = 0U;
        for (const uint32_t prop : mStageBlockPropellers) {
            if (!IsValidHeapPtr(prop)) continue;
            uint32_t vt = 0U;
            if (!memory.Read32(prop, &vt) || vt != mBuild->BlockPropellerVtable) continue;
            uint32_t flagsWord = 0U;
            if (memory.Read32(prop + 0x54U, &flagsWord) && (flagsWord & 0xFFU) != 0U) {
                return prop; // Dead and ready to appear cleanly.
            }
            // Prefer an idle (uncarried) live box over one currently on Mario's head.
            uint32_t carrier = 0U;
            if (memory.Read32(prop + 0x60U, &carrier) && carrier == 0U && fallbackAlive == 0U) {
                fallbackAlive = prop;
            }
        }
        return fallbackAlive;
    }

    template <typename Memory>
    void SyncCustomReserveHooks(Memory& memory, uint8_t reserveItem) noexcept {
        const bool wantStageHook = (reserveItem != 0U);
        const bool wantDropHook =
            (reserveItem == kReserveSuperStar || reserveItem == kReservePropellerBox);

        PatchSlotIfMatched(memory, mBuild->PartsMakeActorDeadSlot, mBuild->PartsMakeActorDeadPc,
                           kStageInitPrePc, wantStageHook, mStats.StageInitHookPatched);
        PatchSlotIfMatched(memory, mBuild->KinokoAppearFromStockSlot, mBuild->KinokoAppearFromStockPc,
                           kReserveDropPrePc, wantDropHook, mStats.ReserveDropHookPatched);

        // ItemStockLayout plays a dedicated "Stock" animation on PartsModel[0]
        // that SuperStar.szs / BlockPropeller.szs do not contain, so keep the
        // native slot-1 HUD model pointer untouched.
        (void)mModelIconPatched;
    }

    template <typename Memory>
    void PatchSlotIfMatched(Memory& memory, uint32_t slotAddr, uint32_t origPc, uint32_t hookPc,
                            bool wantHook, bool& patchedFlag) noexcept {
        uint32_t cur = 0U;
        if (!ReadU32(memory, slotAddr, cur) || (cur != origPc && cur != hookPc)) {
            patchedFlag = false;
            return;
        }
        const uint32_t wanted = wantHook ? hookPc : origPc;
        if (cur != wanted) {
            if (!WriteHostU32(memory, slotAddr, wanted)) {
                return;
            }
            ++mStats.PatchWrites;
        }
        patchedFlag = wantHook;
    }

    template <typename Memory>
    static bool ReadU32(Memory& memory, uint32_t addr, uint32_t& out) noexcept {
        if (!memory.IsMapped(addr, 4U)) return false;
        return memory.Read32(addr, &out);
    }

    template <typename Memory>
    static bool WriteHostU32(Memory& memory, uint32_t addr, uint32_t value) noexcept {
        if (!memory.IsMapped(addr, 4U)) return false;
        std::array<uint8_t, 4> bytes{};
        std::memcpy(bytes.data(), &value, sizeof(value));
        return memory.WriteHostBytes(addr, bytes);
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
                mBuild = &build;
                mStats.SignatureMatches = true;
                return true;
            }
        }
        mBuild = nullptr;
        mStats.SignatureMatches = false;
        return false;
    }

    const BuildInfo* mBuild = nullptr;
    Stats mStats{};
    int32_t mLatchedTimerTicks = 0;
    uint8_t mActiveReserveItem = 0U;
    bool mModelIconPatched = false;
    bool mInStageInitHook = false;
    uint32_t mStageItemStock = 0U;
    bool mStageSuperStarReady = false;
    std::array<uint32_t, kBlockPropellerPoolCount> mStageBlockPropellers{};
};

} // namespace Sm3dlNativeGame
