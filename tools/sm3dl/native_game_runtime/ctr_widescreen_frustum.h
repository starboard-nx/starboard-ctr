#pragma once

// Super Mario 3D Land culls actors and their shadow volumes on the CPU against
// the native 5:3 (400x240) top screen aspect ratio inside
// al::ClippingDirector::execute() -> al::ClippingJudge::update() ->
// getTopScreenAspect(). When 16:9 widescreen is enabled, the renderer widens
// the top render target and 3D projection by 16/15 (~3.3% extra on each side),
// so actors and shadows entering those side margins disappear abruptly while
// still visible on screen.
//
// al::ClippingDirector::execute() is invoked exclusively through slot 0 of its
// vtable (0x003D6600 on Europe v0, Japan v0, and North America v0.3.0). When
// widescreen is active on a signature-verified build, this hook redirects that
// vtable slot to a synthetic trampoline PC (kPreHookPc) handled once per frame
// by the runtime:
//   1. kPreHookPc saves {lr, topDisplay, savedRightBits, magic} on the guest
//      stack (16-byte aligned), widens TopDisplay.right from 400.0 to
//      400.0 * wideFactor * kShadowOverscanFactor, sets lr = kPostHookPc, and
//      branches to the real ClippingDirector::execute() in the title AOT module.
//   2. ClippingDirector::execute() runs natively with getTopScreenAspect()
//      returning the widened 16:9 aspect (plus a small horizontal overscan
//      margin so vertical drop shadows cast by elevated actors like swinging
//      spiky balls never pop out while still visible at the screen edge).
//   3. kPostHookPc restores the exact original TopDisplay.right bits, pops the
//      16-byte frame, and returns to the saved lr.
//
// Zero changes to the precompiled title AOT plugin are required, zero host
// side-state is held across guest execution (the saved frame lives on the
// guest stack), and unknown builds are left completely untouched.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>

namespace Sm3dlNativeGame {

// Decides whether a scene is light enough for the vertical shadow margin
// (CtrWidescreenFrustum::kVerticalShadowOverscanFactor). The margin makes the
// game draw actors just above and below the screen, which costs render-thread
// time in proportion to the draws it adds. Heavy opening vistas already sit
// close to the frame budget on the console (~595 draws per 30 Hz step = ~297
// draws per 60 Hz refresh), so above 220 draws/refresh (440 draws/step) the
// margin is dropped and culling is the game's own; normal gameplay (~70-140
// draws/refresh) keeps floor shadows of actors just off screen drawn.
//
// Fed once per 60 Hz guest refresh with the running total of captured draws.
// It looks at the mean over a short window and switches with a 2:1 ratio
// between the two thresholds (220 vs 110) and a minimum hold time so vistas
// whose 6.5x far-clip doubles draws (~128 -> ~259) never even probe sm=1.
class CtrShadowMarginGate {
public:
    static constexpr uint32_t kWindowRefreshes = 8U;
    static constexpr uint32_t kMinimumHoldRefreshes = 60U;
    static constexpr uint32_t kCourseEntryHoldRefreshes = 24U;
    static constexpr uint32_t kFlapWindowRefreshes = 180U;
    static constexpr uint32_t kMaxDisableHoldRefreshes = 360U;
    static constexpr float kDisableAboveDrawsPerRefresh = 220.0F;
    static constexpr float kEnableBelowDrawsPerRefresh = 110.0F;
    static constexpr float kCourseGameplayMinDrawsPerRefresh = 60.0F;
    static constexpr float kFlapLatchFactor = 0.75F;
    void Reset() noexcept { *this = CtrShadowMarginGate{}; }

    // Called when transitioning into a course so heavy opening flyovers (like
    // W1-1 FirstStage at ~600 draws/step) start lean on frame 0 instead of
    // paying +14% vertical overscan for the first 8 refreshes. The gate only
    // decides the vertical shadow margin: the course far-clip is never capped
    // by it (CtrCourseFarFactor), whatever the draw pressure.
    // The opening hold waits for real gameplay draws (>= 60/refresh) before
    // counting down so dark fades, title cards, and low-draw intros never burn
    // the hold before gameplay frame 1.
    void NotifyCourseEntry() noexcept {
        mEnabled = false;
        mConfirmedHeavyVista = false;
        mHold = kCourseEntryHoldRefreshes;
        mDisableHold = kMinimumHoldRefreshes;
        mRefreshesSinceEnable = kFlapWindowRefreshes;
        mEnableBaselineDraws = 0.0F;
        mFlapLatchThreshold = kEnableBelowDrawsPerRefresh;
        mAwaitingCourseGameplay = true;
        mWindowDraws = 0U;
        mWindowRefreshes = 0U;
    }

    // `totalDraws`: draws captured since launch (monotonic; a smaller value
    // than the last one restarts the window, e.g. after a state load).
    void Observe(uint64_t totalDraws) noexcept {
        if (!mHasLast || totalDraws < mLastTotal) {
            mHasLast = true;
            mLastTotal = totalDraws;
            mWindowDraws = 0U;
            mWindowRefreshes = 0U;
            return;
        }
        mWindowDraws += totalDraws - mLastTotal;
        mLastTotal = totalDraws;
        if (!mAwaitingCourseGameplay && mHold != 0U) {
            --mHold;
        }
        if (mEnabled && mRefreshesSinceEnable < kFlapWindowRefreshes) {
            ++mRefreshesSinceEnable;
            if (mRefreshesSinceEnable >= kFlapWindowRefreshes) {
                mDisableHold = kMinimumHoldRefreshes;
                mFlapLatchThreshold = kEnableBelowDrawsPerRefresh;
            }
        }
        if (++mWindowRefreshes < kWindowRefreshes) return;
        const float mean = static_cast<float>(mWindowDraws) / static_cast<float>(kWindowRefreshes);
        mWindowDraws = 0U;
        mWindowRefreshes = 0U;
        mLastMean = mean;
        if (mAwaitingCourseGameplay) {
            if (mean < kCourseGameplayMinDrawsPerRefresh) {
                return;
            }
            mAwaitingCourseGameplay = false;
            mHold = (mHold > kWindowRefreshes) ? (mHold - kWindowRefreshes) : 0U;
        }
        if (!mEnabled && mean >= kEnableBelowDrawsPerRefresh) {
            mConfirmedHeavyVista = true;
        }
        if (mHold != 0U) return;
        if (mEnabled && mean > kDisableAboveDrawsPerRefresh) {
            mEnabled = false;
            mConfirmedHeavyVista = true;
            // If re-enabling the margin + far-clip immediately blew past the
            // draw budget (e.g. a 128 <-> 259 vista delta), tighten the enable
            // latch below the baseline that triggered the flap and back off the
            // disable hold so stationary vistas never oscillate again.
            if (mRefreshesSinceEnable < kFlapWindowRefreshes) {
                const float tightened = std::min(kEnableBelowDrawsPerRefresh,
                                                 mEnableBaselineDraws * kFlapLatchFactor);
                mFlapLatchThreshold = std::min(mFlapLatchThreshold, tightened);
                mDisableHold = std::min(kMaxDisableHoldRefreshes,
                                        mDisableHold < kFlapWindowRefreshes
                                            ? kFlapWindowRefreshes
                                            : mDisableHold * 2U);
            } else {
                mDisableHold = kMinimumHoldRefreshes;
            }
            mHold = mDisableHold;
            ++mSwitches;
        } else if (!mEnabled && mean < mFlapLatchThreshold) {
            mEnabled = true;
            mConfirmedHeavyVista = false;
            mEnableBaselineDraws = mean;
            // Do not lock mHold against disabling on false -> true so an
            // immediate >220 blow-up aborts in 1 window (~0.13s) instead of
            // stalling for 64 refreshes (~1.07s).
            mHold = 0U;
            mRefreshesSinceEnable = 0U;
            ++mSwitches;
        }
    }

    [[nodiscard]] bool Enabled() const noexcept { return mEnabled; }
    // Diagnostic only: a window observed heavy draw pressure while the margin
    // was off. It no longer changes the far-clip (CtrCourseFarFactor).
    [[nodiscard]] bool HeavyVistaConfirmed() const noexcept { return mConfirmedHeavyVista; }
    [[nodiscard]] float LastMeanDraws() const noexcept { return mLastMean; }
    [[nodiscard]] float FlapLatchThreshold() const noexcept { return mFlapLatchThreshold; }
    [[nodiscard]] uint64_t Switches() const noexcept { return mSwitches; }

private:
    bool mEnabled = true;
    bool mConfirmedHeavyVista = false;
    bool mHasLast = false;
    bool mAwaitingCourseGameplay = false;
    uint64_t mLastTotal = 0U;
    uint64_t mWindowDraws = 0U;
    uint32_t mWindowRefreshes = 0U;
    uint32_t mHold = 0U;
    uint32_t mDisableHold = kMinimumHoldRefreshes;
    uint32_t mRefreshesSinceEnable = kFlapWindowRefreshes;
    float mEnableBaselineDraws = 0.0F;
    float mFlapLatchThreshold = kEnableBelowDrawsPerRefresh;
    float mLastMean = 0.0F;
    uint64_t mSwitches = 0U;
};

// Far-clip factor of the CPU actor cull (stock far distance 2000 units). In a
// course it is never under kCourseFarFactor (6.5x, 13000 units) and grows to
// kMaxFarFactor (8.5x) when the camera is zoomed out or tilted, so distant
// coins, blocks and enemies of long open views never pop in as the player
// walks towards them. Outside a course it is 1 (stock) unless the camera is
// zoomed out or tilted. It does not depend on CtrShadowMarginGate: the gate
// drops only the vertical shadow margin on heavy scenes.
inline constexpr float kCourseFarFactor = 6.5F;
inline constexpr float kMaxFarFactor = 8.5F;

[[nodiscard]] constexpr float CtrCourseFarFactor(bool enabled, bool inCourseCamera, float vertFactor,
                                                 float zoomOut, float absPitch) noexcept {
    if (!enabled || !(inCourseCamera || zoomOut > 1.0F || absPitch > 0.001F)) {
        return 1.0F;
    }
    const float minFar = inCourseCamera ? kCourseFarFactor : 1.0F;
    return std::clamp(vertFactor * vertFactor * vertFactor * kCourseFarFactor, minFar, kMaxFarFactor);
}

class CtrWidescreenFrustum {
  public:
    // Synthetic hook PCs far outside valid 3DS code/RAM ranges.
    static constexpr uint32_t kPreHookPc = 0xFFFF0100U;
    static constexpr uint32_t kPostHookPc = 0xFFFF0104U;
    // Direct FrustumPyramid patch hook on sead::FrustumProjection::vtable[3]
    // (invoked inside al::ClippingJudge::update right after FrustumPyramid::update
    // writes tanHalfFovX/Y and mFar, and right before stereo frustum derivation
    // and ClippingActorHolder/ClippingGroupHolder culling). Used whenever vertical
    // FOV or far-clip expansion is active (Far / Very far camera distance or
    // vertical tilt); stays completely unpatched at Normal/Close (pitch == 0).
    static constexpr uint32_t kAfterFrustumUpdatePc = 0xFFFF0108U;
    static constexpr uint32_t kFrameMagic = 0x53424652U; // "SBFR"
    static constexpr uint32_t kFrameBytes = 16U;

    // Extra horizontal / vertical half-extent margin applied on top of view
    // widening inside ClippingDirector::execute(). Elevated actors cast drop
    // shadows onto the floor that project slightly further inward than the
    // actor's clipping sphere under downward-pitched cameras; 1.12x gives +6%
    // headroom on each side so shadows never pop out at the screen edge.
    static constexpr float kShadowOverscanFactor = 1.12F;
    // A margin above and below the view, applied whenever the frustum hook is
    // active (every course: the far plane is always pushed out there). A
    // floating block seen from a steep overhead camera leaves the top edge of
    // the screen before the shadow it draws on the floor does, and the game
    // stops drawing both when the block's clipping sphere leaves the view.
    // Without this the vertical extent was the native one whenever the camera
    // sat at its normal distance with no tilt, so those shadows blinked out
    // while still on screen. Measured on a 720p capture: a row of blocks 62 px
    // above its shadow (of 180 px half height) needs 1.11x for the shadow to
    // stay until it leaves the screen. Kept small on purpose: every extra
    // percent also draws more of the distant course above the screen (+14%
    // draws at the widest vista with 1.18), so it is only applied while the
    // scene is light enough (CtrShadowMarginGate).
    static constexpr float kVerticalShadowOverscanFactor = 1.18F;

    // Offsets inside the TopDisplay / GraphicsSystem singleton (*TopDisplayGlobalPtr):
    //   +0x1C = viewport rect base
    //   +0x20 = left (0.0f), +0x24 = bottom (0.0f),
    //   +0x28 = right (400.0f), +0x2C = top (240.0f)
    //   +0x54 -> SceneHolder -> +0x20 -> CameraHolder -> +0x10 -> stereoCam
    //     (sead::FrustumProjection: +0x00 = vtable, +0x05 = mDeviceDirty)
    static constexpr uint32_t kTopDisplayLeftOffset = 0x20U;
    static constexpr uint32_t kTopDisplayBottomOffset = 0x24U;
    static constexpr uint32_t kTopDisplayRightOffset = 0x28U;
    static constexpr uint32_t kTopDisplayTopOffset = 0x2CU;
    static constexpr uint32_t kAppSceneHolderOffset = 0x54U;
    static constexpr uint32_t kSceneCameraHolderOffset = 0x20U;
    static constexpr uint32_t kCameraHolderStereoCamOffset = 0x10U;
    static constexpr uint32_t kFrustumTanHalfFovXOffset = 0x30U;
    static constexpr uint32_t kFrustumSecHalfFovXOffset = 0x34U;
    static constexpr uint32_t kFrustumTanHalfFovYOffset = 0x38U;
    static constexpr uint32_t kFrustumSecHalfFovYOffset = 0x3CU;
    static constexpr uint32_t kFrustumNearOffset = 0x54U;
    static constexpr uint32_t kFrustumFarOffset = 0x58U;

    struct BuildInfo {
        uint32_t ExecutePc = 0;
        uint32_t VtableSlot = 0;
        uint32_t VtableSlot1 = 0;
        uint32_t TopDisplayGlobalPtr = 0;
        uint32_t FrustumProjVtable = 0;
        uint32_t FrustumProjVtableSlot3 = 0;
        uint32_t DoUpdateDeviceMatrixPc = 0;
        uint32_t GetDeviceProjRetPc = 0;
        uint32_t JudgeUpdateAfterProjPc = 0;
        std::array<std::array<uint32_t, 2>, 12> Signature{};
    };

    static constexpr std::array<BuildInfo, 3> kKnownBuilds{{
        // Europe (CTR-P-AREP) and Japan (CTR-P-AREJ).
        {
            0x001DC2F8U,
            0x003D6600U,
            0x00330450U,
            0x003E23C4U,
            0x003D9F44U,
            0x003D9F50U,
            0x0036DB8CU,
            0x0024DDF4U,
            0x001C59ACU,
            {{
                {0x001DC2F8U, 0xE92D4010U}, // ClippingDirector::execute: push {r4, lr}
                {0x001DC300U, 0xE5900004U}, // ldr r0, [r0, #4] (mClippingJudge)
                {0x001DC304U, 0xEBFFA596U}, // bl ClippingJudge::update
                {0x003D6604U, 0x00330450U}, // ClippingDirector vtable[1] (bx lr)
                {0x00276774U, 0xE92D4010U}, // getTopScreenAspect: push {r4, lr}
                {0x00276778U, 0xEB005FC2U}, // bl getTopDisplay
                {0x0027677CU, 0xE280001CU}, // add r0, r0, #28
                {0x00276798U, 0xEE800A81U}, // vdiv.f32 s0, s1, s2
                {0x0028E694U, 0x003E23C4U}, // getTopDisplay global pointer
                {0x0024DDF0U, 0xE12FFF3CU}, // getDeviceProjMatrix: blx r12 (vtable[3])
                {0x0024DDF4U, 0xE5C45005U}, // strb r5, [r4, #5] (clear mDeviceDirty)
                {0x001C59ACU, 0xE5943000U}, // ClippingJudge::update: ldr r3, [r4, #0] (mFrustum)
            }},
        },
        // North America (CTR-P-AREE): code 8 bytes lower, same vtables & global.
        {
            0x001DC2F0U,
            0x003D6600U,
            0x00330448U,
            0x003E23C4U,
            0x003D9F44U,
            0x003D9F50U,
            0x0036DB84U,
            0x0024DDECU,
            0x001C59A4U,
            {{
                {0x001DC2F0U, 0xE92D4010U},
                {0x001DC2F8U, 0xE5900004U},
                {0x001DC2FCU, 0xEBFFA596U},
                {0x003D6604U, 0x00330448U},
                {0x0027676CU, 0xE92D4010U},
                {0x00276770U, 0xEB005FC2U},
                {0x00276774U, 0xE280001CU},
                {0x00276790U, 0xEE800A81U},
                {0x0028E68CU, 0x003E23C4U},
                {0x0024DDE8U, 0xE12FFF3CU},
                {0x0024DDECU, 0xE5C45005U},
                {0x001C59A4U, 0xE5943000U},
            }},
        },
        // Korea (CTR-P-AREK), Taiwan (CTR-P-AREW) and China (CTR-N-JREC).
        {
            0x001DCAD4U,
            0x003D5838U,
            0x0032EC24U,
            0x003E8D30U,
            0x003D91E4U,
            0x003D91F0U,
            0x0036C158U,
            0x0024D3ACU,
            0x001C612CU,
            {{
                {0x001DCAD4U, 0xE92D4010U}, // ClippingDirector::execute: push {r4, lr}
                {0x001DCADCU, 0xE5900004U}, // ldr r0, [r0, #4] (mClippingJudge)
                {0x001DCAE0U, 0xEBFFA57FU}, // bl ClippingJudge::update
                {0x003D583CU, 0x0032EC24U}, // ClippingDirector vtable[1] (bx lr)
                {0x00275DA0U, 0xE92D4010U}, // getTopScreenAspect: push {r4, lr}
                {0x00275DA4U, 0xEB005E44U}, // bl getTopDisplay
                {0x00275DA8U, 0xE280001CU}, // add r0, r0, #28
                {0x00275DC4U, 0xEE800A81U}, // vdiv.f32 s0, s1, s2
                {0x0028D6C8U, 0x003E8D30U}, // getTopDisplay global pointer
                {0x0024D3A8U, 0xE12FFF3CU}, // getDeviceProjMatrix: blx r12 (vtable[3])
                {0x0024D3ACU, 0xE5C45005U}, // strb r5, [r4, #5] (clear mDeviceDirty)
                {0x001C612CU, 0xE5943000U}, // ClippingJudge::update: ldr r3, [r4, #0] (mFrustum)
            }},
        },
    }};

    struct Stats {
        bool SignatureChecked = false;
        bool SignatureMatches = false;
        bool Patched = false;
        bool FrustumHookPatched = false;
        uint32_t ExecutePc = 0;
        uint32_t VtableSlot = 0;
        float WideFactor = 1.0F;
        float VertFactor = 1.0F;
        float FarFactor = 1.0F;
        uint64_t PatchWrites = 0;
        uint64_t HookCalls = 0;
        uint64_t HookReturns = 0;
        uint64_t FrustumPatchCalls = 0;
        uint64_t PassthroughCalls = 0;
    };

    // Finds which known SM3DL build matches the mapped code/rodata image.
    template <typename Memory>
    [[nodiscard]] static const BuildInfo* MatchKnownBuild(Memory& memory) {
        for (const BuildInfo& build : kKnownBuilds) {
            bool matches = true;
            for (const auto& [address, expected] : build.Signature) {
                uint32_t word = 0U;
                if (!memory.Read32(address, &word) || word != expected) {
                    matches = false;
                    break;
                }
            }
            if (!matches) {
                continue;
            }
            // Slot 0 must currently hold either the original ExecutePc or our own
            // kPreHookPc (e.g., after a savestate load from a patched session).
            uint32_t slot0 = 0U;
            if (!memory.Read32(build.VtableSlot, &slot0) ||
                (slot0 != build.ExecutePc && slot0 != kPreHookPc)) {
                continue;
            }
            uint32_t projSlot3 = 0U;
            if (!memory.Read32(build.FrustumProjVtableSlot3, &projSlot3) ||
                (projSlot3 != build.DoUpdateDeviceMatrixPc && projSlot3 != kAfterFrustumUpdatePc)) {
                continue;
            }
            return &build;
        }
        return nullptr;
    }

    void NoteStateRestored() noexcept {
        mStats.SignatureChecked = false;
        mStats.SignatureMatches = false;
        mStats.Patched = false;
        mStats.FrustumHookPatched = false;
        mBuild = nullptr;
    }

    // Enables or disables the vtable hooks according to horizontal, vertical, and
    // far-clip expansion factors (> 1.0 enables). When `vertFactor == 1.0` and
    // `farFactor == 1.0`, only the lightweight `TopDisplay.right` path is active.
    // `verticalShadowMargin` off keeps the vertical extent the game's own at
    // normal camera distance (see CtrShadowMarginGate: heavy scenes).
    template <typename Memory>
    void Update(Memory& memory, float wideFactor, float vertFactor = 1.0F, float farFactor = 1.0F,
                bool verticalShadowMargin = true) {
        const bool wantHoriz = std::isfinite(wideFactor) && wideFactor > 1.0F && wideFactor <= 2.5F;
        const bool wantVert = std::isfinite(vertFactor) && vertFactor > 1.0F && vertFactor <= 2.5F;
        const bool wantFar = std::isfinite(farFactor) && farFactor > 1.0F && farFactor <= 10.0F;
        const bool wantActive = wantHoriz || wantVert || wantFar;
        const bool wantFrustumHook = wantVert || wantFar;

        mStats.WideFactor = wantHoriz ? (wideFactor * kShadowOverscanFactor) : 1.0F;
        // The camera's own vertical growth (zoomed out, tilted) always keeps
        // its small margin; the shadow margin is added on top when allowed.
        const float cameraVert = wantVert ? (vertFactor * kShadowOverscanFactor) : 1.0F;
        const float marginVert = (wantVert ? vertFactor : 1.0F) * kVerticalShadowOverscanFactor;
        mStats.VertFactor =
            (wantFrustumHook && verticalShadowMargin) ? std::max(cameraVert, marginVert) : cameraVert;
        mStats.FarFactor = wantFar ? farFactor : 1.0F;

        if (!mStats.SignatureChecked) {
            mStats.SignatureChecked = true;
            mBuild = MatchKnownBuild(memory);
            mStats.SignatureMatches = (mBuild != nullptr);
            if (mBuild != nullptr) {
                mStats.ExecutePc = mBuild->ExecutePc;
                mStats.VtableSlot = mBuild->VtableSlot;
            }
        }
        if (mBuild == nullptr) {
            mStats.Patched = false;
            mStats.FrustumHookPatched = false;
            return;
        }

        uint32_t currentSlot = 0U;
        if (!memory.Read32(mBuild->VtableSlot, &currentSlot) ||
            (currentSlot != mBuild->ExecutePc && currentSlot != kPreHookPc)) {
            mStats.Patched = false;
            mStats.FrustumHookPatched = false;
            return;
        }

        const uint32_t wantedSlot = wantActive ? kPreHookPc : mBuild->ExecutePc;
        if (currentSlot != wantedSlot) {
            std::array<uint8_t, 4> bytes{};
            std::memcpy(bytes.data(), &wantedSlot, sizeof(wantedSlot));
            if (!memory.WriteHostBytes(mBuild->VtableSlot, bytes)) {
                return;
            }
            ++mStats.PatchWrites;
        }
        mStats.Patched = wantActive;

        uint32_t currentProjSlot = 0U;
        if (memory.Read32(mBuild->FrustumProjVtableSlot3, &currentProjSlot) &&
            (currentProjSlot == mBuild->DoUpdateDeviceMatrixPc ||
             currentProjSlot == kAfterFrustumUpdatePc)) {
            const uint32_t wantedProjSlot =
                wantFrustumHook ? kAfterFrustumUpdatePc : mBuild->DoUpdateDeviceMatrixPc;
            if (currentProjSlot != wantedProjSlot) {
                std::array<uint8_t, 4> bytes{};
                std::memcpy(bytes.data(), &wantedProjSlot, sizeof(wantedProjSlot));
                if (memory.WriteHostBytes(mBuild->FrustumProjVtableSlot3, bytes)) {
                    ++mStats.PatchWrites;
                    currentProjSlot = wantedProjSlot;
                }
            }
            mStats.FrustumHookPatched = (currentProjSlot == kAfterFrustumUpdatePc);
        } else {
            mStats.FrustumHookPatched = false;
        }
    }

    [[nodiscard]] bool HandlesPc(uint32_t pc) const noexcept {
        return pc == kPreHookPc || pc == kPostHookPc || pc == kAfterFrustumUpdatePc;
    }

    // Runs kPreHookPc, kPostHookPc, or kAfterFrustumUpdatePc on the guest thread.
    // Returns true and populates `nextPc` when handled.
    template <typename GuestState, typename Memory>
    bool ExecuteHook(uint32_t pc, GuestState& state, Memory& memory,
                     uint32_t* nextPc) {
        if (!HandlesPc(pc)) {
            return false;
        }
        if (mBuild == nullptr && !mStats.SignatureChecked) {
            mStats.SignatureChecked = true;
            mBuild = MatchKnownBuild(memory);
            mStats.SignatureMatches = (mBuild != nullptr);
            if (mBuild != nullptr) {
                mStats.ExecutePc = mBuild->ExecutePc;
                mStats.VtableSlot = mBuild->VtableSlot;
            }
        }
        if (mBuild == nullptr) {
            return false;
        }

        const auto isHeapPtr = [](uint32_t ptr) noexcept {
            return ptr >= 0x08000000U && ptr < 0x1C000000U && (ptr & 3U) == 0U;
        };

        if (pc == kAfterFrustumUpdatePc) {
            // Invoked via sead::FrustumProjection::vtable[3]. Only patch mFrustum
            // when called specifically from ClippingJudge::update -> getDeviceProjMatrix
            // (which pushes {r4=mClippingJudge, r5, r6, lr=JudgeUpdateAfterProjPc}).
            const uint32_t sp = state.r[13];
            uint32_t mClippingJudge = 0U;
            uint32_t callerLr = 0U;
            if (mStats.FrustumHookPatched &&
                state.r[14] == mBuild->GetDeviceProjRetPc &&
                sp >= 0x00100000U && (sp & 3U) == 0U &&
                memory.Read32(sp + 0U, &mClippingJudge) &&
                memory.Read32(sp + 12U, &callerLr) &&
                callerLr == mBuild->JudgeUpdateAfterProjPc &&
                isHeapPtr(mClippingJudge)) {
                uint32_t mFrustum = 0U;
                if (memory.Read32(mClippingJudge + 0U, &mFrustum) && isHeapPtr(mFrustum)) {
                    uint32_t tanXBits = 0U, tanYBits = 0U, nearBits = 0U, farBits = 0U;
                    if (memory.Read32(mFrustum + kFrustumTanHalfFovXOffset, &tanXBits) &&
                        memory.Read32(mFrustum + kFrustumTanHalfFovYOffset, &tanYBits) &&
                        memory.Read32(mFrustum + kFrustumNearOffset, &nearBits) &&
                        memory.Read32(mFrustum + kFrustumFarOffset, &farBits)) {
                        const float tanX = std::bit_cast<float>(tanXBits);
                        const float tanY = std::bit_cast<float>(tanYBits);
                        const float nearVal = std::bit_cast<float>(nearBits);
                        const float farVal = std::bit_cast<float>(farBits);
                        if (std::isfinite(tanX) && std::isfinite(tanY) &&
                            std::isfinite(nearVal) && std::isfinite(farVal) &&
                            tanX > 0.05F && tanX < 10.0F &&
                            tanY > 0.05F && tanY < 10.0F &&
                            nearVal >= 1.0F && farVal >= 500.0F && farVal <= 50000.0F) {
                            const float newTanX = tanX * mStats.WideFactor;
                            const float newSecX = std::sqrt(1.0F + newTanX * newTanX);
                            const float newTanY = tanY * mStats.VertFactor;
                            const float newSecY = std::sqrt(1.0F + newTanY * newTanY);
                            const float newFar = std::min(farVal * mStats.FarFactor, 100000.0F);
                            (void)memory.Write32(mFrustum + kFrustumTanHalfFovXOffset,
                                                 std::bit_cast<uint32_t>(newTanX));
                            (void)memory.Write32(mFrustum + kFrustumSecHalfFovXOffset,
                                                 std::bit_cast<uint32_t>(newSecX));
                            (void)memory.Write32(mFrustum + kFrustumTanHalfFovYOffset,
                                                 std::bit_cast<uint32_t>(newTanY));
                            (void)memory.Write32(mFrustum + kFrustumSecHalfFovYOffset,
                                                 std::bit_cast<uint32_t>(newSecY));
                            (void)memory.Write32(mFrustum + kFrustumFarOffset,
                                                 std::bit_cast<uint32_t>(newFar));
                            ++mStats.FrustumPatchCalls;
                        }
                    }
                }
            }
            // Tail-branch to the real sead::Projection::doUpdateDeviceMatrix.
            state.r[15] = mBuild->DoUpdateDeviceMatrixPc;
            if (nextPc != nullptr) *nextPc = mBuild->DoUpdateDeviceMatrixPc;
            return true;
        }

        if (pc == kPreHookPc) {
            const float wideFactor = mStats.WideFactor;
            if (!mStats.Patched || (!(wideFactor > 1.0F) && !mStats.FrustumHookPatched)) {
                ++mStats.PassthroughCalls;
                state.r[15] = mBuild->ExecutePc;
                if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
                return true;
            }

            uint32_t topDisplay = 0U;
            if (!memory.Read32(mBuild->TopDisplayGlobalPtr, &topDisplay) ||
                !isHeapPtr(topDisplay)) {
                ++mStats.PassthroughCalls;
                state.r[15] = mBuild->ExecutePc;
                if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
                return true;
            }

            // When vertical/far-clip frustum patching is enabled, mark stereoCam's
            // mDeviceDirty (+0x05) so ClippingJudge::update's getDeviceProjMatrix
            // call unconditionally invokes kAfterFrustumUpdatePc and patches all
            // 3 axes directly (leaving TopDisplay.right untouched to avoid double-
            // scaling tanHalfFovX).
            if (mStats.FrustumHookPatched) {
                uint32_t sceneHolder = 0U, camHolder = 0U, stereoCam = 0U, vtable = 0U, flagsWord = 0U;
                if (memory.Read32(topDisplay + kAppSceneHolderOffset, &sceneHolder) &&
                    isHeapPtr(sceneHolder) &&
                    memory.Read32(sceneHolder + kSceneCameraHolderOffset, &camHolder) &&
                    isHeapPtr(camHolder) &&
                    memory.Read32(camHolder + kCameraHolderStereoCamOffset, &stereoCam) &&
                    isHeapPtr(stereoCam) &&
                    memory.Read32(stereoCam + 0U, &vtable) &&
                    vtable == mBuild->FrustumProjVtable &&
                    memory.Read32(stereoCam + 4U, &flagsWord) &&
                    memory.Write32(stereoCam + 4U, flagsWord | 0x00000100U)) {
                    ++mStats.HookCalls;
                    state.r[15] = mBuild->ExecutePc;
                    if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
                    return true;
                }
                if (!(wideFactor > 1.0F)) {
                    ++mStats.PassthroughCalls;
                    state.r[15] = mBuild->ExecutePc;
                    if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
                    return true;
                }
            }

            uint32_t leftBits = 0U, bottomBits = 0U, rightBits = 0U, topBits = 0U;
            if (!memory.Read32(topDisplay + kTopDisplayLeftOffset, &leftBits) ||
                !memory.Read32(topDisplay + kTopDisplayBottomOffset, &bottomBits) ||
                !memory.Read32(topDisplay + kTopDisplayRightOffset, &rightBits) ||
                !memory.Read32(topDisplay + kTopDisplayTopOffset, &topBits)) {
                ++mStats.PassthroughCalls;
                state.r[15] = mBuild->ExecutePc;
                if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
                return true;
            }

            const float left = std::bit_cast<float>(leftBits);
            const float bottom = std::bit_cast<float>(bottomBits);
            const float right = std::bit_cast<float>(rightBits);
            const float top = std::bit_cast<float>(topBits);
            const float width = right - left;
            const float height = top - bottom;
            if (!std::isfinite(width) || !std::isfinite(height) ||
                width < 399.0F || width > 401.0F ||
                height < 239.0F || height > 241.0F) {
                ++mStats.PassthroughCalls;
                state.r[15] = mBuild->ExecutePc;
                if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
                return true;
            }

            const uint32_t sp = state.r[13];
            if (sp < 0x00100000U || (sp & 3U) != 0U) {
                ++mStats.PassthroughCalls;
                state.r[15] = mBuild->ExecutePc;
                if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
                return true;
            }
            const uint32_t frameSp = sp - kFrameBytes;
            const uint32_t savedLr = state.r[14];
            if (!memory.Write32(frameSp + 0U, savedLr) ||
                !memory.Write32(frameSp + 4U, topDisplay) ||
                !memory.Write32(frameSp + 8U, rightBits) ||
                !memory.Write32(frameSp + 12U, kFrameMagic)) {
                ++mStats.PassthroughCalls;
                state.r[15] = mBuild->ExecutePc;
                if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
                return true;
            }

            const float widenedRight = left + width * wideFactor;
            const uint32_t widenedRightBits = std::bit_cast<uint32_t>(widenedRight);
            if (!memory.Write32(topDisplay + kTopDisplayRightOffset, widenedRightBits)) {
                ++mStats.PassthroughCalls;
                state.r[15] = mBuild->ExecutePc;
                if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
                return true;
            }

            state.r[13] = frameSp;
            state.r[14] = kPostHookPc;
            state.r[15] = mBuild->ExecutePc;
            ++mStats.HookCalls;
            if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
            return true;
        }

        // kPostHookPc: restore original TopDisplay.right and return to savedLr.
        const uint32_t frameSp = state.r[13];
        uint32_t savedLr = 0U, topDisplay = 0U, savedRightBits = 0U, magic = 0U;
        if (!memory.Read32(frameSp + 0U, &savedLr) ||
            !memory.Read32(frameSp + 4U, &topDisplay) ||
            !memory.Read32(frameSp + 8U, &savedRightBits) ||
            !memory.Read32(frameSp + 12U, &magic) ||
            magic != kFrameMagic) {
            return false;
        }
        (void)memory.Write32(topDisplay + kTopDisplayRightOffset, savedRightBits);
        state.r[13] = frameSp + kFrameBytes;
        state.r[15] = savedLr;
        ++mStats.HookReturns;
        if (nextPc != nullptr) *nextPc = savedLr;
        return true;
    }

    [[nodiscard]] const Stats& GetStats() const noexcept { return mStats; }

  private:
    const BuildInfo* mBuild = nullptr;
    Stats mStats{};
};

} // namespace Sm3dlNativeGame
