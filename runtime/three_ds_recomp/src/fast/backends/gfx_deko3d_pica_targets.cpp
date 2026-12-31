// deko3d PICA render targets and display images (Switch). See
// gfx_deko3d_pica_targets.h.
#if defined(__SWITCH__)
#include "gfx_deko3d_pica_targets.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_pica_pipeline.h"
#include "fast/backends/pica_ab_cycle.h"
#include "fast/renderer3ds/pica_framebuffer_encode.h"

#include "fast/backends/gl_pica_dynamic_scale.h"
#include "fast/sm3dl/scene_presentation_policy.h"
#include "fast/sm3dl/pica_texture_predecode.h"
#include "gfx_opengl_pica_residency.h"
#include "gfx_opengl_pica_scale.h"
#include "sm3dl/renderer/pica_texture_decode.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>

namespace Fast::Deko3d {
namespace {

const char* FbCompressionReason(bool active, Deko3dFbCompressionMode mode, bool docked,
                                uint8_t msaaSamples) noexcept {
    if (!active) {
        return "off";
    }
    if (mode == Deko3dFbCompressionMode::ForceAll) {
        return "on (force)";
    }
    if (docked) {
        return "on (docked)";
    }
    if (msaaSamples > 1U) {
        return "on (handheld msaa)";
    }
    return "on (handheld 1x)";
}

struct ImagePlacement {
    DkImageLayout Layout{};
    uint32_t Offset = 0;
};

DkImageLayout MakeLayout(DkDevice device, DkImageFormat format, uint32_t flags, uint32_t width, uint32_t height) {
    DkImageLayoutMaker maker;
    dkImageLayoutMakerDefaults(&maker, device);
    maker.flags = flags;
    maker.format = format;
    maker.dimensions[0] = width;
    maker.dimensions[1] = height;
    // Heights 6 to 8: the block deko3d sizes the image with (PicaDekoTileHeightShift).
    if (PicaDekoTileHeightShift(height) != PicaDekoDefaultTileHeightShift(height)) {
        maker.flags |= DkImageFlags_CustomTileSize;
        maker.tileSize = static_cast<DkTileSize>(PicaDekoTileHeightShift(height));
    }
    DkImageLayout layout;
    dkImageLayoutInitialize(&layout, &maker);
    return layout;
}

DkImageLayout MakeMsaaLayout(DkDevice device, DkImageFormat format, uint32_t flags, uint32_t width, uint32_t height,
                             uint8_t samples) {
    DkImageLayoutMaker maker;
    dkImageLayoutMakerDefaults(&maker, device);
    maker.type = DkImageType_2DMS;
    maker.flags = flags;
    maker.format = format;
    maker.msMode = (samples == 8U) ? DkMsMode_8x : ((samples == 4U) ? DkMsMode_4x : DkMsMode_2x);
    maker.dimensions[0] = width;
    maker.dimensions[1] = height;
    DkImageLayout layout;
    dkImageLayoutInitialize(&layout, &maker);
    return layout;
}

void BindTargetMsaaState(DkCmdBuf cmd, uint8_t samples) noexcept {
    if (cmd == nullptr) {
        return;
    }
    const DkMultisampleState ms = MakeDkMultisampleState(samples);
    dkCmdBufBindMultisampleState(cmd, &ms);
}

// Lays images out one after the other in a block; false when it overflows.
bool Place(std::initializer_list<ImagePlacement*> images, uint64_t& total) {
    uint64_t offset = 0U;
    for (ImagePlacement* image : images) {
        const uint32_t alignment = dkImageLayoutGetAlignment(&image->Layout);
        offset = (offset + alignment - 1U) / alignment * alignment;
        image->Offset = static_cast<uint32_t>(offset);
        offset += dkImageLayoutGetSize(&image->Layout);
        if (offset > 0x7FFFFFFFULL) {
            return false;
        }
    }
    total = offset;
    return true;
}

constexpr uint32_t kDefaultRenderFlags = DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine;
} // namespace

bool PicaTargets::Init(Device& device, PicaResources& resources, float scale, float widescreenFactor) {
    mDevice = &device;
    mResources = &resources;
    // Maxwell ROP lossless CBC compression defaults to enabled on dedicated
    // top-screen Color, FxaaAlt, and non-sampled Depth targets across docked,
    // handheld MSAA, and handheld 1x (shared mImageSlabs and non-top targets
    // stay strictly uncompressed).
    // config/deko3d_fb_compression = "0" disables; "1" = default top-screen;
    // "2"/"force" also forces MailboxImage compression on handheld 1x.
    mCompressionMode = Deko3dFbCompressionMode::DockedOnly;
    if (ConfigFilePresent("deko3d_fb_compression")) {
        if (std::FILE* comp = std::fopen(SwitchPath("config/deko3d_fb_compression").c_str(), "rb")) {
            char buf[32]{};
            const size_t n = std::fread(buf, 1U, sizeof(buf) - 1U, comp);
            std::fclose(comp);
            mCompressionMode = ParseDeko3dFbCompressionMode(true, std::string_view(buf, n));
        }
    }
    if (ConfigFilePresent("deko3d_blit_barrier")) {
        if (std::FILE* blitBar = std::fopen(SwitchPath("config/deko3d_blit_barrier").c_str(), "rb")) {
            const int first = std::fgetc(blitBar);
            std::fclose(blitBar);
            mBlitBarrier = first != '0';
        }
    }
    if (ConfigFilePresent("deko3d_target_cap")) {
        if (std::FILE* cap = std::fopen(SwitchPath("config/deko3d_target_cap").c_str(), "rb")) {
            mTargetCap = std::fgetc(cap) != '0';
            std::fclose(cap);
        }
    }
    {
        const auto policy = PicaGlResidency::RenderTargetPolicy();
        Log("targets: idle cap %s (above %llu MiB or %llu targets, idle %llu frames or more)",
            mTargetCap ? "on" : "off (config/deko3d_target_cap)",
            static_cast<unsigned long long>(policy.BudgetBytes >> 20),
            static_cast<unsigned long long>(policy.MaxEntries),
            static_cast<unsigned long long>(policy.MinIdleFrames));
    }
    mCompressionActive = ResolveDeko3dSurfaceHwCompression(
        mCompressionMode, mDocked, false, Deko3dImageSurfaceRole::TopScreenDedicatedTarget, mMsaaSamples);
    mScale = std::max(scale, 1.0F);
    mWidescreenFactor = std::max(widescreenFactor, 1.0F);
    const char* modeText =
        mCompressionMode == Deko3dFbCompressionMode::ForceAll
            ? "force"
            : (mCompressionMode == Deko3dFbCompressionMode::DockedOnly ? "top-screen" : "off");
    Log("targets: resolution scale %.2f, widescreen factor %.3f, fb compression %s (%s)",
        static_cast<double>(mScale), static_cast<double>(mWidescreenFactor), modeText,
        FbCompressionReason(mCompressionActive, mCompressionMode, mDocked, mMsaaSamples));
    // Dynamic resolution lowers the configured scale, never raises it (no
    // SMAA/FXAA here, whose images would have the source's extent).
    PicaGlDynamicScale::gState.MaxScale = mScale;
    PicaGlDynamicScale::gState.Supported = mScale > 1.0F;
    return true;
}

float PicaTargets::NamespaceScale(uint64_t targetNamespace) const noexcept {
    if (const auto found = mNamespaceScales.find(targetNamespace); found != mNamespaceScales.end()) {
        return found->second;
    }
    return mScale;
}

bool PicaTargets::SetNamespaceScale(uint64_t targetNamespace, float scale) {
    const float clamped = std::clamp(scale, 1.0F, 16.0F);
    if (std::fabs(NamespaceScale(targetNamespace) - clamped) < 1.0e-4F) {
        return true;
    }
    if (std::fabs(clamped - mScale) < 1.0e-4F) {
        mNamespaceScales.erase(targetNamespace);
    } else {
        mNamespaceScales[targetNamespace] = clamped;
    }
    InvalidateTargetL1();
    for (auto it = mTargets.begin(); it != mTargets.end();) {
        if (it->first.Namespace == targetNamespace) {
            (void)RetireTarget(it->second);
            it = mTargets.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = mDepthTargets.begin(); it != mDepthTargets.end();) {
        if (it->first.Namespace == targetNamespace) {
            (void)RetireDepthTarget(it->second);
            it = mDepthTargets.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = mCarriedRttTargets.begin(); it != mCarriedRttTargets.end();) {
        if (it->first.Namespace == targetNamespace) {
            (void)RetireTarget(it->second);
            it = mCarriedRttTargets.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = mDirectRttSnapshots.begin(); it != mDirectRttSnapshots.end();) {
        if (it->first.Namespace == targetNamespace) {
            if (it->second.Allocation.Valid()) {
                mRetired.push_back({it->second.Allocation, it->second.ImageSlot, mFrame});
            }
            it = mDirectRttSnapshots.erase(it);
        } else {
            ++it;
        }
    }
    RebuildColorAddressFilter();
    for (auto it = mDisplays.begin(); it != mDisplays.end();) {
        if (it->first.first == targetNamespace) {
            if (it->second.Allocation.Valid()) {
                mRetired.push_back({it->second.Allocation, it->second.ImageSlot, mFrame});
            }
            it = mDisplays.erase(it);
        } else {
            ++it;
        }
    }
    return true;
}

void PicaTargets::SetDocked(bool docked) {
    mDocked = docked;
    const bool wantCompression = ResolveDeko3dSurfaceHwCompression(
        mCompressionMode, mDocked, PicaAbCycle::Toggled(PicaAbCycle::kFbCompression),
        Deko3dImageSurfaceRole::TopScreenDedicatedTarget, mMsaaSamples);
    if (wantCompression != mCompressionActive) {
        mCompressionActive = wantCompression;
        InvalidateTargetL1();
        for (auto it = mTargets.begin(); it != mTargets.end();) {
            if (IsPicaTopScreenTargetExtent(it->first.Width, it->first.Height,
                                            Sm3dl::NativeTopScreenTargetWidth(), kTopScreenPhysicalHeight)) {
                (void)RetireTarget(it->second);
                it = mTargets.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = mDepthTargets.begin(); it != mDepthTargets.end();) {
            const bool isTop = IsPicaTopScreenTargetExtent(
                it->first.Width, it->first.Height, Sm3dl::NativeTopScreenTargetWidth(), kTopScreenPhysicalHeight);
            const bool wantDepthComp = ResolveDeko3dDepthHwCompression(
                mCompressionMode, mDocked, PicaAbCycle::Toggled(PicaAbCycle::kFbCompression),
                mDepthSamplingEnabled, isTop, mMsaaSamples);
            if (it->second.HwCompressed != wantDepthComp ||
                (it->second.MsaaSamples > 1U && it->second.MsaaHwCompressed != wantDepthComp)) {
                (void)RetireDepthTarget(it->second);
                it = mDepthTargets.erase(it);
            } else {
                ++it;
            }
        }
        if (mSmaa.Allocated() && mSmaa.HwCompressed != mCompressionActive) {
            DestroySmaa(true);
        }
        RebuildColorAddressFilter();
        Log("targets: dock state %s -> fb compression %s (top-screen targets only)",
            mDocked ? "docked" : "handheld",
            FbCompressionReason(mCompressionActive, mCompressionMode, mDocked, mMsaaSamples));
    }
}

bool PicaTargets::SetMsaaSamples(uint8_t samples) {
    const uint8_t normalized = (samples == 8U || samples == 4U || samples == 2U) ? samples : 1U;
    if (normalized == mMsaaSamples) {
        return false;
    }
    mMsaaSamples = normalized;
    const bool wantCompression = ResolveDeko3dSurfaceHwCompression(
        mCompressionMode, mDocked, PicaAbCycle::Toggled(PicaAbCycle::kFbCompression),
        Deko3dImageSurfaceRole::TopScreenDedicatedTarget, mMsaaSamples);
    const bool compressionChanged = (wantCompression != mCompressionActive);
    mCompressionActive = wantCompression;
    InvalidateTargetL1();
    bool retiredAny = false;
    for (auto it = mTargets.begin(); it != mTargets.end();) {
        const bool msaaChanged =
            IsPicaTargetMsaaEligible(it->first.Width, it->first.Height, Sm3dl::NativeTopScreenTargetWidth(),
                                     kTopScreenPhysicalHeight, it->second.SecondaryLowerScreen) &&
            it->second.MsaaSamples != mMsaaSamples;
        const bool isTop = IsPicaTopScreenTargetExtent(
            it->first.Width, it->first.Height, Sm3dl::NativeTopScreenTargetWidth(), kTopScreenPhysicalHeight);
        if (msaaChanged || (compressionChanged && isTop)) {
            (void)RetireTarget(it->second);
            it = mTargets.erase(it);
            retiredAny = true;
        } else {
            ++it;
        }
    }
    for (auto it = mDepthTargets.begin(); it != mDepthTargets.end();) {
        const bool isTop = IsPicaTopScreenTargetExtent(
            it->first.Width, it->first.Height, Sm3dl::NativeTopScreenTargetWidth(), kTopScreenPhysicalHeight);
        const bool wantDepthComp = ResolveDeko3dDepthHwCompression(
            mCompressionMode, mDocked, PicaAbCycle::Toggled(PicaAbCycle::kFbCompression),
            mDepthSamplingEnabled, isTop, mMsaaSamples);
        const bool msaaChanged =
            IsPicaTargetMsaaEligible(it->first.Width, it->first.Height, Sm3dl::NativeTopScreenTargetWidth(),
                                     kTopScreenPhysicalHeight) &&
            it->second.MsaaSamples != mMsaaSamples;
        if (msaaChanged || it->second.HwCompressed != wantDepthComp ||
            (it->second.MsaaSamples > 1U && it->second.MsaaHwCompressed != wantDepthComp)) {
            (void)RetireDepthTarget(it->second);
            it = mDepthTargets.erase(it);
            retiredAny = true;
        } else {
            ++it;
        }
    }
    if (compressionChanged && mSmaa.Allocated() && mSmaa.HwCompressed != mCompressionActive) {
        DestroySmaa(true);
    }
    if (retiredAny) {
        RebuildColorAddressFilter();
    }
    Log("targets: msaa %s (%s, fb compression %s%s)",
        mMsaaSamples == 8U ? "8x" : (mMsaaSamples == 4U ? "4x" : (mMsaaSamples == 2U ? "2x" : "off")),
        mDocked ? "docked" : "handheld",
        FbCompressionReason(mCompressionActive, mCompressionMode, mDocked, mMsaaSamples),
        retiredAny ? ", recreated top-screen targets" : "");
    return true;
}

bool PicaTargets::SetDepthSamplingEnabled(bool enabled) {
    if (enabled == mDepthSamplingEnabled) {
        return false;
    }
    mDepthSamplingEnabled = enabled;
    InvalidateTargetL1();
    bool retiredAny = false;
    for (auto it = mDepthTargets.begin(); it != mDepthTargets.end();) {
        const bool isTop = IsPicaTopScreenTargetExtent(
            it->first.Width, it->first.Height, Sm3dl::NativeTopScreenTargetWidth(), kTopScreenPhysicalHeight);
        const bool wantDepthComp = ResolveDeko3dDepthHwCompression(
            mCompressionMode, mDocked, PicaAbCycle::Toggled(PicaAbCycle::kFbCompression),
            mDepthSamplingEnabled, isTop, mMsaaSamples);
        if (it->second.HwCompressed != wantDepthComp ||
            (it->second.MsaaSamples > 1U && it->second.MsaaHwCompressed != wantDepthComp)) {
            (void)RetireDepthTarget(it->second);
            it = mDepthTargets.erase(it);
            retiredAny = true;
        } else {
            ++it;
        }
    }
    if (retiredAny) {
        Log("targets: depth sampling %s -> recreated depth targets (cbc %s)",
            mDepthSamplingEnabled ? "on" : "off",
            (!mDepthSamplingEnabled && mCompressionActive) ? "on" : "off");
    }
    return retiredAny;
}

bool PicaTargets::ResolveMsaaIfDirty(PicaTarget& target, bool fullExtent, bool* targetRebound, bool foldZcull) {
    (void)fullExtent;
    if (mDevice == nullptr) {
        target.MsaaColorDirty = false;
        return false;
    }
    DkCmdBuf cmd = mDevice->Cmd();
    if (cmd == nullptr) {
        return false;
    }
    if (target.MsaaColorDirty && target.MsaaSamples > 1U &&
        target.MsaaMemory != nullptr && target.Memory != nullptr) {
        // GPU-only Maxwell barrier: drain Subch 0 3D ROP writes to ColorMsaa before
        // Subch 3 2D-engine hardware resolve (dkCmdBufResolveImage), then drain
        // Subch 3 writes to 1x Color before subsequent 3D/TEX reads.
        // Using dkCmdBufResolveImage (OriginCenter, full-surface) instead of
        // dkCmdBufBlitImage(2DMS->2D) ensures 100% compliance on both Tegra X1
        // GM20B (including HwCompression CBC) and Vulkan/MoltenVK.
        dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();
        dkCmdBufResolveImage(cmd, &target.ColorMsaaView, &target.ColorView);
        dkCmdBufBarrier(cmd, DkBarrier_Full,
                        DkInvalidateFlags_Image | (foldZcull ? DkInvalidateFlags_Zcull : 0U));
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();
        target.MsaaColorDirty = false;
        target.Pending1xColorClear = false;
        ++mStats.MsaaResolves;
        mDevice->Checkpoint("msaa.resolve", target.Alloc.Width, target.Alloc.Height);
        return true;
    }
    target.MsaaColorDirty = false;
    if (target.Pending1xColorClear && target.Memory != nullptr) {
        const PicaRect clearRect = PlanPicaColorClearRect(
            target.HwCompressed, target.Extent.Width, target.Extent.Height, target.Alloc.Width, target.Alloc.Height);
        BindTargetMsaaState(cmd, 1U);
        const DkImageView* colors[] = {&target.ColorView};
        dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
        const DkScissor scissor = {static_cast<uint32_t>(clearRect.X), static_cast<uint32_t>(clearRect.Y),
                                   static_cast<uint32_t>(clearRect.Width), static_cast<uint32_t>(clearRect.Height)};
        dkCmdBufSetScissors(cmd, 0, &scissor, 1);
        dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, target.Pending1xColorClearRgba[0],
                                target.Pending1xColorClearRgba[1], target.Pending1xColorClearRgba[2],
                                target.Pending1xColorClearRgba[3]);
        dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
        mDevice->NoteRenderTargetWrite();
        if (target.HwCompressed) {
            mDevice->NoteCompressedTargetWrite();
        }
        target.Pending1xColorClear = false;
        target.ColorClearValid = true;
        target.ColorClearRgba = target.Pending1xColorClearRgba;
        target.ColorClearWidth = static_cast<uint32_t>(clearRect.Width);
        target.ColorClearHeight = static_cast<uint32_t>(clearRect.Height);
        if (targetRebound != nullptr) {
            *targetRebound = true;
        }
    }
    return false;
}

void PicaTargets::ReleaseTargetMsaa(PicaTarget& target) {
    if (target.MsaaMemory == nullptr && target.MsaaSamples <= 1U) {
        target.MsaaActive = false;
        target.MsaaPendingActivation = false;
        target.MsaaColorDirty = false;
        target.MsaaPendingColorClear = false;
        target.MsaaHas1xBackdrop = false;
        target.MsaaDrawnBoundsValid = false;
        return;
    }
    (void)ResolveMsaaIfDirty(target);
    if (target.MsaaMemory != nullptr || target.MsaaSampleSlot < PicaResources::kMaxImages) {
        mRetired.push_back({{target.MsaaMemory, {}}, target.MsaaSampleSlot, mFrame});
        target.MsaaMemory = nullptr;
        target.MsaaSampleSlot = PicaResources::kMaxImages;
    }
    mStats.LiveTargetBytes -= std::min(mStats.LiveTargetBytes, target.MsaaBytes);
    target.MsaaBytes = 0U;
    target.MsaaSamples = 1U;
    target.MsaaActive = false;
    target.MsaaPendingActivation = false;
    target.MsaaColorDirty = false;
    target.MsaaPendingColorClear = false;
    target.MsaaHas1xBackdrop = false;
    target.MsaaDrawnBoundsValid = false;
    target.PresentedSinceLastRearm = false;
    target.Saw1xColorDrawSinceMsaaExit = false;
    target.RawCopy1xPending = false;
}

bool PicaTargets::EnsureTargetMsaa(const PicaColorTargetKey& key, PicaTarget& target) {
    if (mMsaaSamples <= 1U || target.MsaaMemory != nullptr || mDevice == nullptr ||
        !IsPicaTargetMsaaEligible(key.Width, key.Height, Sm3dl::NativeTopScreenTargetWidth(),
                                  kTopScreenPhysicalHeight, target.SecondaryLowerScreen)) {
        return false;
    }
    const uint32_t msaaFlags =
        kDefaultRenderFlags | (target.HwCompressed ? static_cast<uint32_t>(DkImageFlags_HwCompression) : 0U);
    ImagePlacement msaaColor{MakeMsaaLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, msaaFlags,
                                            target.Alloc.Width, target.Alloc.Height, mMsaaSamples)};
    uint64_t msaaBytes = 0U;
    if (!Place({&msaaColor}, msaaBytes) ||
        (target.MsaaMemory = mDevice->MakeBlock(static_cast<uint32_t>(msaaBytes),
                                                DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image,
                                                "render target msaa")) == nullptr) {
        if (mStats.RecordOomFailure() < 10U) {
            Log("targets: no memory for %ux%u %ux MSAA colour target, falling back to 1x",
                target.Alloc.Width, target.Alloc.Height, static_cast<unsigned>(mMsaaSamples));
        }
        return false;
    }
    dkImageInitialize(&target.ColorMsaa, &msaaColor.Layout, target.MsaaMemory, msaaColor.Offset);
    dkImageViewDefaults(&target.ColorMsaaView, &target.ColorMsaa);
    target.MsaaBytes = msaaBytes;
    target.MsaaSamples = mMsaaSamples;
    target.MsaaActive = false;
    target.MsaaPendingActivation = true;
    target.MsaaColorDirty = false;
    target.MsaaPendingColorClear = false;
    target.MsaaHas1xBackdrop = false;
    target.MsaaDrawnBoundsValid = false;
    target.PresentedSinceLastRearm = false;
    target.Saw1xColorDrawSinceMsaaExit = false;
    target.RawCopy1xPending = false;
    mStats.TargetBytes += msaaBytes;
    mStats.LiveTargetBytes += msaaBytes;
    mStats.PeakLiveTargetBytes = std::max(mStats.PeakLiveTargetBytes, mStats.LiveTargetBytes);
    DkCmdBuf cmd = mDevice->Cmd();
    BindTargetMsaaState(cmd, target.MsaaSamples);
    const DkImageView* msaaColors[] = {&target.ColorMsaaView};
    dkCmdBufBindRenderTargets(cmd, msaaColors, 1, nullptr);
    const DkScissor fullScissor = {0, 0, target.Alloc.Width, target.Alloc.Height};
    dkCmdBufSetScissors(cmd, 0, &fullScissor, 1);
    dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 0.0F);
    dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
    BindTargetMsaaState(cmd, 1U);
    mDevice->NoteRenderTargetWrite();
    if (target.HwCompressed) {
        mDevice->NoteCompressedTargetWrite();
    }
    return true;
}

void PicaTargets::ReconfigureScale(float scale, float widescreenFactor, bool preserveDisplays) {
    mScale = std::max(scale, 1.0F);
    mWidescreenFactor = std::max(widescreenFactor, 1.0F);
    PicaGlDynamicScale::gState.MaxScale = mScale;
    PicaGlDynamicScale::gState.Supported = mScale > 1.0F;
    Reset(preserveDisplays);
}

void PicaTargets::DestroyTarget(PicaTarget& target) noexcept {
    if (target.Memory != nullptr) {
        Device::DestroyBlock(target.Memory);
        target.Memory = nullptr;
    }
    if (mResources != nullptr) {
        mResources->FreeImageSlot(target.ColorSlot);
    }
    target.ColorSlot = PicaResources::kMaxImages;
    if (target.FxaaAltMemory != nullptr) {
        Device::DestroyBlock(target.FxaaAltMemory);
        target.FxaaAltMemory = nullptr;
    }
    if (mResources != nullptr) {
        mResources->FreeImageSlot(target.FxaaAltSlot);
    }
    target.FxaaAltSlot = PicaResources::kMaxImages;
    if (target.MsaaMemory != nullptr) {
        Device::DestroyBlock(target.MsaaMemory);
        target.MsaaMemory = nullptr;
    }
    if (mResources != nullptr && target.MsaaSampleSlot < PicaResources::kMaxImages) {
        mResources->FreeImageSlot(target.MsaaSampleSlot);
    }
    target.MsaaSampleSlot = PicaResources::kMaxImages;
    const uint64_t totalBytes = target.Bytes + target.FxaaAltBytes + target.MsaaBytes;
    mStats.LiveTargetBytes -= std::min(mStats.LiveTargetBytes, totalBytes);
    target.Bytes = 0U;
    target.FxaaAltBytes = 0U;
    target.FxaaAltWidth = 0U;
    target.FxaaAltHeight = 0U;
    target.MsaaBytes = 0U;
    target.MsaaSamples = 1U;
    target.MsaaActive = false;
    target.MsaaPendingActivation = false;
    target.MsaaColorDirty = false;
    target.MsaaPendingColorClear = false;
    target.Pending1xColorClear = false;
    target.MsaaHas1xBackdrop = false;
    target.MsaaDrawnBoundsValid = false;
    target.PrimaryTransferRectValid = false;
    target.PresentedSinceLastRearm = false;
    target.Saw1xColorDrawSinceMsaaExit = false;
    target.RawCopy1xPending = false;
}

uint64_t PicaTargets::RetireTarget(PicaTarget& target) {
    if (target.Memory != nullptr || target.ColorSlot < PicaResources::kMaxImages) {
        mRetired.push_back({{target.Memory, {}}, target.ColorSlot, mFrame});
        target.Memory = nullptr;
        target.ColorSlot = PicaResources::kMaxImages;
    }
    if (target.FxaaAltMemory != nullptr || target.FxaaAltSlot < PicaResources::kMaxImages) {
        mRetired.push_back({{target.FxaaAltMemory, {}}, target.FxaaAltSlot, mFrame});
        target.FxaaAltMemory = nullptr;
        target.FxaaAltSlot = PicaResources::kMaxImages;
    }
    if (target.MsaaMemory != nullptr || target.MsaaSampleSlot < PicaResources::kMaxImages) {
        mRetired.push_back({{target.MsaaMemory, {}}, target.MsaaSampleSlot, mFrame});
        target.MsaaMemory = nullptr;
        target.MsaaSampleSlot = PicaResources::kMaxImages;
    }
    const uint64_t totalBytes = target.Bytes + target.FxaaAltBytes + target.MsaaBytes;
    mStats.LiveTargetBytes -= std::min(mStats.LiveTargetBytes, totalBytes);
    target.Bytes = 0U;
    target.FxaaAltBytes = 0U;
    target.FxaaAltWidth = 0U;
    target.FxaaAltHeight = 0U;
    target.MsaaBytes = 0U;
    target.MsaaSamples = 1U;
    target.MsaaActive = false;
    target.MsaaPendingActivation = false;
    target.MsaaColorDirty = false;
    target.MsaaPendingColorClear = false;
    target.Pending1xColorClear = false;
    target.MsaaHas1xBackdrop = false;
    target.MsaaDrawnBoundsValid = false;
    target.PrimaryTransferRectValid = false;
    return totalBytes;
}

void PicaTargets::DestroyDepthTarget(PicaDepthTarget& depth) noexcept {
    if (depth.SampleSlot != PicaResources::kMaxImages && mResources != nullptr) {
        mResources->FreeImageSlot(depth.SampleSlot);
    }
    depth.SampleSlot = PicaResources::kMaxImages;
    if (depth.MsaaSampleSlot != PicaResources::kMaxImages && mResources != nullptr) {
        mResources->FreeImageSlot(depth.MsaaSampleSlot);
    }
    depth.MsaaSampleSlot = PicaResources::kMaxImages;
    if (depth.Memory != nullptr) {
        Device::DestroyBlock(depth.Memory);
        depth.Memory = nullptr;
    }
    if (depth.MsaaMemory != nullptr) {
        Device::DestroyBlock(depth.MsaaMemory);
        depth.MsaaMemory = nullptr;
    }
    depth.Bytes = 0U;
    depth.MsaaBytes = 0U;
    depth.MsaaSamples = 1U;
    depth.HwCompressed = false;
    depth.MsaaHwCompressed = false;
    depth.PendingMsaaClear = false;
    depth.Pending1xClear = false;
    depth.MsaaAuthoritative = false;
}

uint64_t PicaTargets::RetireDepthTarget(PicaDepthTarget& depth) {
    if (depth.Memory != nullptr || depth.SampleSlot < PicaResources::kMaxImages) {
        mRetired.push_back({{depth.Memory, {}}, depth.SampleSlot, mFrame});
        depth.Memory = nullptr;
        depth.SampleSlot = PicaResources::kMaxImages;
    }
    if (depth.MsaaMemory != nullptr || depth.MsaaSampleSlot < PicaResources::kMaxImages) {
        mRetired.push_back({{depth.MsaaMemory, {}}, depth.MsaaSampleSlot, mFrame});
        depth.MsaaMemory = nullptr;
        depth.MsaaSampleSlot = PicaResources::kMaxImages;
    }
    const uint64_t totalBytes = depth.Bytes + depth.MsaaBytes;
    mStats.LiveTargetBytes -= std::min(mStats.LiveTargetBytes, totalBytes);
    depth.Bytes = 0U;
    depth.MsaaBytes = 0U;
    depth.MsaaSamples = 1U;
    depth.HwCompressed = false;
    depth.MsaaHwCompressed = false;
    depth.PendingMsaaClear = false;
    depth.Pending1xClear = false;
    depth.MsaaAuthoritative = false;
    return totalBytes;
}

uint32_t PicaTargets::EnsureDepthSampleSlot(PicaDepthTarget& depth) {
    if (depth.SampleSlot != PicaResources::kMaxImages) {
        return depth.SampleSlot;
    }
    if (mResources == nullptr || depth.Memory == nullptr || depth.HwCompressed) {
        return PicaResources::kMaxImages;
    }
    const uint32_t slot = mResources->AllocateImageSlot();
    if (slot >= PicaResources::kMaxImages) {
        return PicaResources::kMaxImages;
    }
    // Z24S8 sampled as a colour texture: .r is the depth in [0, 1].
    mResources->WriteImageDescriptor(slot, depth.DepthStencil);
    depth.SampleSlot = slot;
    return slot;
}

uint32_t PicaTargets::EnsureDepthMsaaSampleSlot(PicaDepthTarget& depth) {
    if (depth.MsaaSampleSlot != PicaResources::kMaxImages) {
        return depth.MsaaSampleSlot;
    }
    if (mResources == nullptr || depth.MsaaMemory == nullptr || depth.MsaaSamples <= 1U || depth.MsaaHwCompressed) {
        return PicaResources::kMaxImages;
    }
    const uint32_t slot = mResources->AllocateImageSlot();
    if (slot >= PicaResources::kMaxImages) {
        return PicaResources::kMaxImages;
    }
    // Uncompressed Z24S8 2DMS sampled via texelFetch(sampler2DMS, ...): .r is depth in [0, 1].
    mResources->WriteImageDescriptor(slot, depth.DepthMsaa);
    depth.MsaaSampleSlot = slot;
    return slot;
}

uint32_t PicaTargets::EnsureColorMsaaSampleSlot(PicaTarget& target) {
    if (target.MsaaSampleSlot != PicaResources::kMaxImages) {
        return target.MsaaSampleSlot;
    }
    if (mResources == nullptr || target.MsaaMemory == nullptr || target.MsaaSamples <= 1U) {
        return PicaResources::kMaxImages;
    }
    const uint32_t slot = mResources->AllocateImageSlot();
    if (slot >= PicaResources::kMaxImages) {
        return PicaResources::kMaxImages;
    }
    // RGBA8 2DMS sampled via texelFetch(sampler2DMS, ...) in sub-rect colour resolve.
    mResources->WriteImageDescriptor(slot, target.ColorMsaa);
    target.MsaaSampleSlot = slot;
    return slot;
}

bool PicaTargets::HasPrimaryTopTargetInNamespace(uint64_t targetNamespace) const noexcept {
    for (const auto& [key, target] : mTargets) {
        if (key.Namespace == targetNamespace && target.HasPrimaryTopTransfer) {
            return true;
        }
    }
    return false;
}

void PicaTargets::RebuildColorAddressFilter() noexcept {
    uint64_t mask = 0U;
    for (const auto& [key, target] : mTargets) {
        if (key.ColorAddress != 0U) {
            mask |= PicaColorAddressBloomMask(key.ColorAddress);
        }
    }
    for (const auto& [key, target] : mCarriedRttTargets) {
        if (key.ColorAddress != 0U) {
            mask |= PicaColorAddressBloomMask(key.ColorAddress);
        }
    }
    mColorAddressFilter = mask;
}

bool PicaTargets::AcquireCopyImage(uint32_t width, uint32_t height, bool opaqueAlpha, const char* label,
                                   PicaResources::ImageSlabBlock& allocOut, DkImage& imageOut, uint32_t& slotOut,
                                   uint32_t& bytesOut, PicaCopyImagePoolMeta* reusedMetaOut) {
    if (reusedMetaOut != nullptr) {
        *reusedMetaOut = {};
    }
    size_t bestIndex = mCopyImagePool.size();
    for (size_t i = 0U; i < mCopyImagePool.size(); ++i) {
        const auto& entry = mCopyImagePool[i];
        if (!CanReusePooledCopyImage(entry.Meta, width, height, opaqueAlpha, mFrame, kFramesInFlight)) {
            continue;
        }
        bestIndex = i;
        if (reusedMetaOut == nullptr || entry.Meta.CleanBackground) {
            break;
        }
    }
    if (bestIndex < mCopyImagePool.size()) {
        PooledCopyImage pooled = mCopyImagePool[bestIndex];
        mCopyImagePoolBytes -= std::min<uint64_t>(mCopyImagePoolBytes, pooled.Meta.Bytes);
        mCopyImagePool[bestIndex] = mCopyImagePool.back();
        mCopyImagePool.pop_back();
        allocOut = pooled.Allocation;
        imageOut = pooled.Image;
        slotOut = pooled.ImageSlot;
        bytesOut = pooled.Meta.Bytes;
        if (reusedMetaOut != nullptr) {
            *reusedMetaOut = pooled.Meta;
        }
        return true;
    }

    const DkImageLayout layout =
        MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, kDefaultRenderFlags, width, height);
    const uint64_t bytes = dkImageLayoutGetSize(&layout);
    const uint32_t alignment = dkImageLayoutGetAlignment(&layout);
    const uint32_t slot = mResources->AllocateImageSlot();
    PicaResources::ImageSlabBlock alloc;
    if (slot >= PicaResources::kMaxImages || bytes > 0x7FFFFFFFULL ||
        !(alloc = mResources->AllocateImageBlock(static_cast<uint32_t>(bytes), alignment, label)).Valid()) {
        if (slot < PicaResources::kMaxImages) {
            mResources->FreeImageSlot(slot);
        }
        (void)mStats.RecordOomFailure();
        return false;
    }
    dkImageInitialize(&imageOut, &layout, alloc.Memory, alloc.Offset());
    mResources->WriteImageDescriptor(slot, imageOut, opaqueAlpha);
    allocOut = alloc;
    slotOut = slot;
    bytesOut = static_cast<uint32_t>(bytes);
    return true;
}

void PicaTargets::ReleaseCopyImageToPool(const PicaResources::ImageSlabBlock& alloc, const DkImage& image,
                                         uint32_t slot, const PicaCopyImagePoolMeta& meta) {
    if (!alloc.Valid() || slot >= PicaResources::kMaxImages || meta.Bytes == 0U ||
        meta.Bytes > kPicaCopyImagePoolMaxBytes) {
        mRetired.push_back({alloc, slot, meta.RetiredFrame});
        return;
    }
    while (mCopyImagePool.size() >= kPicaCopyImagePoolMaxEntries ||
           mCopyImagePoolBytes + meta.Bytes > kPicaCopyImagePoolMaxBytes) {
        size_t evictIdx = mCopyImagePool.size();
        for (size_t i = 0U; i < mCopyImagePool.size(); ++i) {
            if (mCopyImagePool[i].Meta.RetiredFrame + kFramesInFlight <= mFrame) {
                if (evictIdx == mCopyImagePool.size() ||
                    mCopyImagePool[i].Meta.RetiredFrame < mCopyImagePool[evictIdx].Meta.RetiredFrame) {
                    evictIdx = i;
                }
            }
        }
        if (evictIdx == mCopyImagePool.size()) {
            // All pooled images are still in flight on GPU; fall back to
            // standard retirement so memory stays strictly bounded.
            mRetired.push_back({alloc, slot, meta.RetiredFrame});
            return;
        }
        const PooledCopyImage victim = mCopyImagePool[evictIdx];
        mCopyImagePoolBytes -= std::min<uint64_t>(mCopyImagePoolBytes, victim.Meta.Bytes);
        mCopyImagePool[evictIdx] = mCopyImagePool.back();
        mCopyImagePool.pop_back();
        mResources->FreeImageBlock(victim.Allocation);
        mResources->FreeImageSlot(victim.ImageSlot);
    }
    mCopyImagePool.push_back({alloc, image, slot, meta});
    mCopyImagePoolBytes += meta.Bytes;
}

void PicaTargets::RetireCopySurface(uint64_t identity) {
    const auto found = mCopySurfaces.find(identity);
    if (found == mCopySurfaces.end()) {
        return;
    }
    for (auto derived = mDerivedCopies.begin(); derived != mDerivedCopies.end();) {
        const auto& producers = derived->second.ProducerIdentities;
        if (std::find(producers.begin(), producers.end(), identity) != producers.end()) {
            const auto& d = derived->second;
            ReleaseCopyImageToPool(
                d.Allocation, d.Image, d.ImageSlot,
                {d.ImageWidth, d.ImageHeight, d.OpaqueAlpha, d.AllocationBytes, d.LastUsedFrame,
                 d.CleanBackground, d.CleanBackgroundOpaqueAlpha, d.WrittenMinX, d.WrittenMinY,
                 d.WrittenMaxX, d.WrittenMaxY});
            derived = mDerivedCopies.erase(derived);
        } else {
            ++derived;
        }
    }
    const auto& s = found->second;
    const uint64_t lastFrame = std::max(s.Meta.CapturedFrame, s.Meta.LastUsedFrame);
    ReleaseCopyImageToPool(
        s.Allocation, s.Image, s.ImageSlot,
        {s.Meta.ImageWidth, s.Meta.ImageHeight, s.OpaqueAlpha, s.AllocationBytes, lastFrame,
         s.CleanBackground, s.CleanBackgroundOpaqueAlpha, s.WrittenMinX, s.WrittenMinY,
         s.WrittenMaxX, s.WrittenMaxY});
    for (auto producer = mCopyProducers.begin(); producer != mCopyProducers.end();) {
        if (producer->second == identity) {
            producer = mCopyProducers.erase(producer);
        } else {
            ++producer;
        }
    }
    mCopySurfaces.erase(found);
}

void PicaTargets::Reset(bool preserveDisplays) noexcept {
    DestroyBloom(false);
    DestroyAo(false);
    DestroySmaa(false);
    uint64_t carriedBytes = 0U;
    if (!preserveDisplays) {
        for (auto& [key, target] : mCarriedRttTargets) {
            DestroyTarget(target);
        }
        mCarriedRttTargets.clear();
        for (auto& [key, target] : mTargets) {
            DestroyTarget(target);
        }
        mTargets.clear();
    } else {
        // Live targets supersede any carried target at the exact same key.
        for (const auto& [key, target] : mTargets) {
            if (const auto old = mCarriedRttTargets.find(key); old != mCarriedRttTargets.end()) {
                DestroyTarget(old->second);
                mCarriedRttTargets.erase(old);
            }
        }
        struct EntryRef {
            PicaColorTargetKey Key{};
            bool FromLive = false;
        };
        std::vector<EntryRef> refs;
        std::vector<PicaCarriedRttCandidate> candidates;
        refs.reserve(mTargets.size() + mCarriedRttTargets.size());
        candidates.reserve(mTargets.size() + mCarriedRttTargets.size());
        auto pushCandidates = [&](const auto& map, bool fromLive) {
            for (const auto& [key, target] : map) {
                const size_t idx = refs.size();
                refs.push_back({key, fromLive});
                candidates.push_back({
                    idx,
                    key.Width,
                    key.Height,
                    target.WriteSerial,
                    target.Memory != nullptr,
                    target.Bytes + target.FxaaAltBytes + target.MsaaBytes,
                    target.LastUsedFrame,
                });
            }
        };
        pushCandidates(mTargets, true);
        pushCandidates(mCarriedRttTargets, false);

        const std::vector<size_t> selected = SelectPicaCarriedRttCandidates(candidates, mFrame);
        std::vector<uint8_t> keepMask(refs.size(), 0U);
        for (const size_t idx : selected) {
            keepMask[idx] = 1U;
        }

        // Move selected nodes into a fresh map via node extract so every kept
        // element keeps its address and ColorView's image pointer stays valid.
        std::unordered_map<PicaColorTargetKey, PicaTarget, PicaColorTargetKeyHash> nextCarried;
        nextCarried.reserve(selected.size());
        for (size_t i = 0U; i < refs.size(); ++i) {
            if (keepMask[i] == 0U) {
                continue;
            }
            auto& src = refs[i].FromLive ? mTargets : mCarriedRttTargets;
            if (auto it = src.find(refs[i].Key); it != src.end()) {
                carriedBytes += it->second.Bytes + it->second.FxaaAltBytes + it->second.MsaaBytes;
                nextCarried.insert(src.extract(it));
            }
        }
        for (auto& [key, target] : mTargets) {
            DestroyTarget(target);
        }
        mTargets.clear();
        for (auto& [key, target] : mCarriedRttTargets) {
            DestroyTarget(target);
        }
        mCarriedRttTargets = std::move(nextCarried);
    }
    mCarriedHitLogged = false;
    if (preserveDisplays && !mCarriedRttTargets.empty()) {
        Log("targets: scale change keeps %zu written RTTs readable (%llu KiB)", mCarriedRttTargets.size(),
            static_cast<unsigned long long>(carriedBytes >> 10U));
    }
    for (auto& [key, depth] : mDepthTargets) {
        DestroyDepthTarget(depth);
    }
    mDepthTargets.clear();
    InvalidateTargetL1();
    if (preserveDisplays) {
        for (auto& [key, display] : mDisplays) {
            display.LastCopy = {};
        }
    } else {
        for (auto& [key, display] : mDisplays) {
            if (mResources != nullptr) {
                mResources->FreeImageBlock(display.Allocation);
                mResources->FreeImageSlot(display.ImageSlot);
            }
        }
        mDisplays.clear();
    }
    if (!PicaResetShouldPreserveCopySurfaces(preserveDisplays)) {
        for (auto& [identity, surface] : mCopySurfaces) {
            if (mResources != nullptr) {
                mResources->FreeImageBlock(surface.Allocation);
                mResources->FreeImageSlot(surface.ImageSlot);
            }
        }
        mCopySurfaces.clear();
        mCopyProducers.clear();
        mHandledRawCopies.clear();
        mCopyPins.Clear();
    }
    for (auto& [identity, derived] : mDerivedCopies) {
        if (mResources != nullptr) {
            mResources->FreeImageBlock(derived.Allocation);
            mResources->FreeImageSlot(derived.ImageSlot);
        }
    }
    mDerivedCopies.clear();
    for (auto it = mDirectRttSnapshots.begin(); it != mDirectRttSnapshots.end();) {
        const bool keySurvived = mCarriedRttTargets.find(it->first) != mCarriedRttTargets.end();
        if (PicaResetShouldPreserveDirectRttSnapshot(preserveDisplays, keySurvived)) {
            it->second.LastUsedFrame = mFrame;
            ++it;
        } else {
            if (mResources != nullptr) {
                mResources->FreeImageBlock(it->second.Allocation);
                mResources->FreeImageSlot(it->second.ImageSlot);
            }
            it = mDirectRttSnapshots.erase(it);
        }
    }
    RebuildColorAddressFilter();
    for (const Retired& retired : mRetired) {
        if (mResources != nullptr) {
            mResources->FreeImageBlock(retired.Allocation);
            mResources->FreeImageSlot(retired.ImageSlot);
        }
    }
    mRetired.clear();
    for (const PooledCopyImage& pooled : mCopyImagePool) {
        if (mResources != nullptr) {
            mResources->FreeImageBlock(pooled.Allocation);
            mResources->FreeImageSlot(pooled.ImageSlot);
        }
    }
    mCopyImagePool.clear();
    mCopyImagePoolBytes = 0U;
    mStats.TargetBytes = carriedBytes;
    mStats.LiveTargetBytes = carriedBytes;
}

void PicaTargets::Shutdown() noexcept {
    Reset();
    mNamespaceScales.clear();
    mDevice = nullptr;
    mResources = nullptr;
}

void PicaTargets::ReclaimRetiredCopies() {
    if (mFrame >= kFramesInFlight && !mCopySurfaces.empty()) {
        std::vector<uint64_t> retiredCopies;
        PicaRawCopy::CollectRetiredCopySurfaces(mCopySurfaces, mCopyPins, mHandledRawCopies, mFrame - kFramesInFlight,
                                                retiredCopies);
        for (const uint64_t identity : retiredCopies) {
            RetireCopySurface(identity);
        }
    }
    for (auto derived = mDerivedCopies.begin(); derived != mDerivedCopies.end();) {
        if (derived->second.LastUsedFrame + kFramesInFlight + 4U < mFrame) {
            const auto& d = derived->second;
            ReleaseCopyImageToPool(
                d.Allocation, d.Image, d.ImageSlot,
                {d.ImageWidth, d.ImageHeight, d.OpaqueAlpha, d.AllocationBytes, d.LastUsedFrame,
                 d.CleanBackground, d.CleanBackgroundOpaqueAlpha, d.WrittenMinX, d.WrittenMinY,
                 d.WrittenMaxX, d.WrittenMaxY});
            derived = mDerivedCopies.erase(derived);
        } else {
            ++derived;
        }
    }
    auto keepPool = mCopyImagePool.begin();
    for (auto it = mCopyImagePool.begin(); it != mCopyImagePool.end(); ++it) {
        if (ShouldAgeOutPooledCopyImage(it->Meta, mFrame, kFramesInFlight)) {
            mCopyImagePoolBytes -= std::min<uint64_t>(mCopyImagePoolBytes, it->Meta.Bytes);
            mResources->FreeImageBlock(it->Allocation);
            mResources->FreeImageSlot(it->ImageSlot);
        } else {
            *keepPool++ = *it;
        }
    }
    mCopyImagePool.erase(keepPool, mCopyImagePool.end());
    auto keep = mRetired.begin();
    for (auto it = mRetired.begin(); it != mRetired.end(); ++it) {
        if (it->Frame + kFramesInFlight <= mFrame) {
            mResources->FreeImageBlock(it->Allocation);
            mResources->FreeImageSlot(it->ImageSlot);
        } else {
            *keep++ = *it;
        }
    }
    mRetired.erase(keep, mRetired.end());
}

bool PicaTargets::WillBeginFrameRecreateTopTargets() const noexcept {
    const bool wantCompression = ResolveDeko3dSurfaceHwCompression(
        mCompressionMode, mDocked, PicaAbCycle::Toggled(PicaAbCycle::kFbCompression),
        Deko3dImageSurfaceRole::TopScreenDedicatedTarget, mMsaaSamples);
    return wantCompression != mCompressionActive;
}

void PicaTargets::BeginFrame(uint64_t frame) {
    mFrame = frame;
    for (auto snap = mDirectRttSnapshots.begin(); snap != mDirectRttSnapshots.end();) {
        if (mCarriedRttTargets.find(snap->first) != mCarriedRttTargets.end()) {
            ++snap;
            continue;
        }
        if (snap->second.LastUsedFrame + kFramesInFlight + 4U < frame) {
            mRetired.push_back({snap->second.Allocation, snap->second.ImageSlot, snap->second.LastUsedFrame});
            snap = mDirectRttSnapshots.erase(snap);
        } else {
            ++snap;
        }
    }
    // Age out stale carried RTTs past kPicaCarriedRttMaxIdleFrames, keeping
    // small protected RTTs (<= 128x128 or <= 256 KiB, e.g. 64x64 Mii faces)
    // alive indefinitely while total carried bytes <= 24 MiB and count <= 64.
    if (!mCarriedRttTargets.empty()) {
        uint64_t totalCarriedBytes = 0U;
        for (const auto& [key, target] : mCarriedRttTargets) {
            totalCarriedBytes += target.Bytes + target.FxaaAltBytes + target.MsaaBytes;
        }
        size_t totalCarriedCount = mCarriedRttTargets.size();
        bool agedOutAny = false;
        for (auto it = mCarriedRttTargets.begin(); it != mCarriedRttTargets.end();) {
            const uint64_t entryBytes = it->second.Bytes + it->second.FxaaAltBytes + it->second.MsaaBytes;
            if (PicaCarriedRttShouldAgeOutForTarget(it->first.Width, it->first.Height, entryBytes, frame,
                                                    it->second.LastUsedFrame, totalCarriedBytes, totalCarriedCount)) {
                totalCarriedBytes -= std::min(totalCarriedBytes, entryBytes);
                if (totalCarriedCount > 0U) {
                    --totalCarriedCount;
                }
                if (const auto snap = mDirectRttSnapshots.find(it->first); snap != mDirectRttSnapshots.end()) {
                    mRetired.push_back({snap->second.Allocation, snap->second.ImageSlot, snap->second.LastUsedFrame});
                    mDirectRttSnapshots.erase(snap);
                }
                (void)RetireTarget(it->second);
                it = mCarriedRttTargets.erase(it);
                agedOutAny = true;
            } else {
                ++it;
            }
        }
        if (agedOutAny) {
            RebuildColorAddressFilter();
        }
    }
    // BeginFrame waited for the slot of frame - kFramesInFlight: anything
    // retired at or before it is no longer read.
    ReclaimRetiredCopies();
    EvictIdleTargets();
    // Comparison cycle / policy gating: HwCompression applies strictly to
    // dedicated-DkMemBlock top-screen Color + FxaaAlt + non-sampled Depth
    // targets (never shared mImageSlabs or non-top targets).
    const bool wantCompression = ResolveDeko3dSurfaceHwCompression(
        mCompressionMode, mDocked, PicaAbCycle::Toggled(PicaAbCycle::kFbCompression),
        Deko3dImageSurfaceRole::TopScreenDedicatedTarget, mMsaaSamples);
    if (wantCompression != mCompressionActive) {
        mCompressionActive = wantCompression;
        InvalidateTargetL1();
        for (auto it = mTargets.begin(); it != mTargets.end();) {
            if (IsPicaTopScreenTargetExtent(it->first.Width, it->first.Height,
                                            Sm3dl::NativeTopScreenTargetWidth(), kTopScreenPhysicalHeight)) {
                (void)RetireTarget(it->second);
                it = mTargets.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = mDepthTargets.begin(); it != mDepthTargets.end();) {
            const bool isTop = IsPicaTopScreenTargetExtent(
                it->first.Width, it->first.Height, Sm3dl::NativeTopScreenTargetWidth(), kTopScreenPhysicalHeight);
            const bool wantDepthComp = ResolveDeko3dDepthHwCompression(
                mCompressionMode, mDocked, PicaAbCycle::Toggled(PicaAbCycle::kFbCompression),
                mDepthSamplingEnabled, isTop, mMsaaSamples);
            if (it->second.HwCompressed != wantDepthComp ||
                (it->second.MsaaSamples > 1U && it->second.MsaaHwCompressed != wantDepthComp)) {
                (void)RetireDepthTarget(it->second);
                it = mDepthTargets.erase(it);
            } else {
                ++it;
            }
        }
        if (mSmaa.Allocated() && mSmaa.HwCompressed != mCompressionActive) {
            DestroySmaa(true);
        }
        RebuildColorAddressFilter();
        Log("targets: fb compression %s (top-screen targets made again)",
            FbCompressionReason(mCompressionActive, mCompressionMode, mDocked, mMsaaSamples));
    }
}

void PicaTargets::EvictIdleTargets() {
    const auto policy = PicaGlResidency::RenderTargetPolicy();
    const bool overBudget = mStats.LiveTargetBytes > policy.BudgetBytes;
    if (!mTargetCap || (!overBudget && mTargets.size() <= policy.MaxEntries && mDepthTargets.size() <= policy.MaxEntries)) {
        return;
    }
    mTargetEvictions.clear();
    mDepthEvictions.clear();
    if (overBudget || mTargets.size() > policy.MaxEntries) {
        PicaGlResidency::CollectEvictions(mTargets, mFrame, mStats.LiveTargetBytes, policy, mTargetEvictions);
    }
    if (overBudget || mDepthTargets.size() > policy.MaxEntries) {
        PicaGlResidency::CollectEvictions(mDepthTargets, mFrame, mStats.LiveTargetBytes, policy, mDepthEvictions);
    }
    if (mTargetEvictions.empty() && mDepthEvictions.empty()) {
        return;
    }
    InvalidateTargetL1();
    uint64_t freedBytes = 0U;
    for (const PicaColorTargetKey& key : mTargetEvictions) {
        const auto found = mTargets.find(key);
        if (found == mTargets.end()) {
            continue;
        }
        // Released once the frames in flight that may read it are done.
        freedBytes += RetireTarget(found->second);
        mTargets.erase(found);
        ++mStats.TargetsEvicted;
    }
    for (const PicaDepthTargetKey& key : mDepthEvictions) {
        const auto found = mDepthTargets.find(key);
        if (found == mDepthTargets.end()) {
            continue;
        }
        freedBytes += RetireDepthTarget(found->second);
        mDepthTargets.erase(found);
        ++mStats.TargetsEvicted;
    }
    if (!mTargetEvictions.empty()) {
        RebuildColorAddressFilter();
    }
    Log("targets: idle cap released %zu colour + %zu depth targets (%llu MiB), %zu colour + %zu depth live (%llu MiB)",
        mTargetEvictions.size(), mDepthEvictions.size(), static_cast<unsigned long long>(freedBytes >> 20),
        mTargets.size(), mDepthTargets.size(), static_cast<unsigned long long>(mStats.LiveTargetBytes >> 20));
}

PicaTarget* PicaTargets::Get(const PicaColorTargetKey& key, bool* created) {
    if (created != nullptr) {
        *created = false;
    }
    if (mLastTargetValid && mLastTargetKey == key) {
        mLastTarget->LastUsedFrame = mFrame;
        return mLastTarget;
    }
    if (const auto found = mTargets.find(key); found != mTargets.end()) {
        mLastTargetKey = key;
        mLastTarget = &found->second;
        mLastTargetValid = true;
        mLastTarget->LastUsedFrame = mFrame;
        return mLastTarget;
    }
    PicaTarget target;
    const float nsScale = NamespaceScale(key.Namespace);
    target.Extent = PlanPicaTargetExtent(key.Width, key.Height, nsScale, mWidescreenFactor,
                                         Sm3dl::NativeTopScreenTargetWidth(), kTopScreenPhysicalHeight);
    const bool isTopTarget =
        IsPicaTopScreenTargetExtent(key.Width, key.Height, Sm3dl::NativeTopScreenTargetWidth(),
                                    kTopScreenPhysicalHeight);
    const bool useHwCompression = ResolveDeko3dSurfaceHwCompression(
        mCompressionMode, mDocked, PicaAbCycle::Toggled(PicaAbCycle::kFbCompression),
        isTopTarget ? Deko3dImageSurfaceRole::TopScreenDedicatedTarget
                    : Deko3dImageSurfaceRole::NonTopDedicatedTarget,
        mMsaaSamples);
    const uint32_t colorFlags =
        kDefaultRenderFlags | (useHwCompression ? static_cast<uint32_t>(DkImageFlags_HwCompression) : 0U);
    ImagePlacement color{MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, colorFlags, target.Extent.Width,
                                    target.Extent.Height)};
    uint64_t bytes = 0U;
    if (!Place({&color}, bytes) ||
        (target.Memory = mDevice->MakeBlock(static_cast<uint32_t>(bytes),
                                            DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "render target")) ==
            nullptr) {
        if (mStats.RecordOomFailure() < 10U) {
            Log("targets: no memory for a %ux%u colour target (%zu live, %llu MiB)", target.Extent.Width,
                target.Extent.Height, mTargets.size(), static_cast<unsigned long long>(mStats.LiveTargetBytes >> 20));
        }
        return nullptr;
    }
    target.Alloc = target.Extent;
    target.NativeWidth = key.Width;
    target.NativeHeight = key.Height;
    target.DynamicEligible = isTopTarget;
    target.HwCompressed = useHwCompression;
    target.Id = mNextId++;
    target.Bytes = bytes;
    target.LastUsedFrame = mFrame;
    mStats.TargetBytes += bytes;
    mStats.LiveTargetBytes += bytes;
    mStats.PeakLiveTargetBytes = std::max(mStats.PeakLiveTargetBytes, mStats.LiveTargetBytes);
    ++mStats.TargetsCreated;
    auto& stored = mTargets.emplace(key, target).first->second;
    if (key.ColorAddress != 0U) {
        mColorAddressFilter |= PicaColorAddressBloomMask(key.ColorAddress);
    }
    // Images and views only after the copy into the map: a DkImageView keeps a
    // pointer to its DkImage, and views built on the local pointed at the stack
    // (p5/p5b: Data Abort in dkCmdBufBindRenderTargets on the first draw).
    dkImageInitialize(&stored.Color, &color.Layout, stored.Memory, color.Offset);
    dkImageViewDefaults(&stored.ColorView, &stored.Color);
    stored.ColorSlot = mResources->AllocateImageSlot();
    if (stored.ColorSlot < PicaResources::kMaxImages) {
        mResources->WriteImageDescriptor(stored.ColorSlot, stored.Color);
    }
    // GL: a new target starts cleared (colour 0).
    DkCmdBuf cmd = mDevice->Cmd();
    BindTargetMsaaState(cmd, 1U);
    const DkImageView* colors[] = {&stored.ColorView};
    dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
    const DkScissor scissor = {0, 0, stored.Extent.Width, stored.Extent.Height};
    dkCmdBufSetScissors(cmd, 0, &scissor, 1);
    dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 0.0F);
    mDevice->NoteRenderTargetWrite();
    if (stored.HwCompressed) {
        mDevice->NoteCompressedTargetWrite();
    }
    (void)EnsureTargetMsaa(key, stored);
    BumpTargetWrite(stored);
    if (mStats.TargetsCreated <= 32U) {
        if (stored.MsaaSamples > 1U) {
            Log("targets: colour %ux%u (native %ux%u, ns %llu, colour %08x%s, msaa %ux), %llu KiB (+%llu KiB msaa)",
                stored.Extent.Width, stored.Extent.Height, key.Width, key.Height,
                static_cast<unsigned long long>(key.Namespace), key.ColorAddress,
                stored.Extent.Wide ? ", wide" : "", static_cast<unsigned>(stored.MsaaSamples),
                static_cast<unsigned long long>(bytes >> 10),
                static_cast<unsigned long long>(stored.MsaaBytes >> 10));
        } else {
            Log("targets: colour %ux%u (native %ux%u, ns %llu, colour %08x%s), %llu KiB", stored.Extent.Width,
                stored.Extent.Height, key.Width, key.Height, static_cast<unsigned long long>(key.Namespace),
                key.ColorAddress, stored.Extent.Wide ? ", wide" : "", static_cast<unsigned long long>(bytes >> 10));
        }
    }
    mLastTargetKey = key;
    mLastTarget = &stored;
    mLastTargetValid = true;
    if (created != nullptr) {
        *created = true;
    }
    return &stored;
}

void PicaTargets::DestroyBloomWideSlot(size_t frameSlot, bool retire) noexcept {
    PicaBloomImages& bloom = mBloom[frameSlot];
    for (size_t i = 0U; i < PicaBloomImages::kWideImageCount; ++i) {
        if (retire) {
            if (bloom.WideMemory[i] != nullptr || bloom.WideSlot[i] < PicaResources::kMaxImages) {
                mRetired.push_back({{bloom.WideMemory[i], {}}, bloom.WideSlot[i], mFrame});
            }
        } else {
            if (bloom.WideMemory[i] != nullptr) {
                Device::DestroyBlock(bloom.WideMemory[i]);
            }
            if (mResources != nullptr) {
                mResources->FreeImageSlot(bloom.WideSlot[i]);
            }
        }
        bloom.WideMemory[i] = nullptr;
        bloom.WideSlot[i] = PicaResources::kMaxImages;
    }
    ReleasePicaGroupBytes(mStats.LiveTargetBytes, bloom.WideBytes);
    bloom.WideWidth = 0U;
    bloom.WideHeight = 0U;
}

void PicaTargets::DestroyBloomSlot(size_t frameSlot, bool retire) noexcept {
    DestroyBloomWideSlot(frameSlot, retire);
    PicaBloomImages& bloom = mBloom[frameSlot];
    for (size_t i = 0U; i < PicaBloomImages::kImageCount; ++i) {
        if (retire) {
            if (bloom.Memory[i] != nullptr || bloom.Slot[i] < PicaResources::kMaxImages) {
                mRetired.push_back({{bloom.Memory[i], {}}, bloom.Slot[i], mFrame});
            }
        } else {
            if (bloom.Memory[i] != nullptr) {
                Device::DestroyBlock(bloom.Memory[i]);
            }
            if (mResources != nullptr) {
                mResources->FreeImageSlot(bloom.Slot[i]);
            }
        }
        bloom.Memory[i] = nullptr;
        bloom.Slot[i] = PicaResources::kMaxImages;
    }
    ReleasePicaGroupBytes(mStats.LiveTargetBytes, bloom.Bytes);
    bloom.Width = 0U;
    bloom.Height = 0U;
}

void PicaTargets::DestroyBloom(bool retire) noexcept {
    for (size_t slot = 0U; slot < kFramesInFlight; ++slot) {
        DestroyBloomSlot(slot, retire);
    }
}

bool PicaTargets::EnsureBloomSlot(size_t frameSlot, uint32_t width, uint32_t height) {
    if (mDevice == nullptr || mResources == nullptr || width == 0U || height == 0U) {
        return false;
    }
    PicaBloomImages& bloom = mBloom[frameSlot];
    if (bloom.Ready(width, height)) {
        return true;
    }
    DestroyBloomSlot(frameSlot, true);
    // Counted into LiveTargetBytes only when all three images exist (CommitPicaGroupBytes).
    uint64_t pendingBytes = 0U;
    for (size_t i = 0U; i < PicaBloomImages::kImageCount; ++i) {
        // Keep the 3x per-slot RGBA16F bloom images uncompressed:
        // Tegra X1 HW delta compression on RGBA16F bloom targets produced 8x8
        // screen-pixel corrupt glow blocks and additive banded ghost flashes.
        ImagePlacement image{MakeLayout(mDevice->Handle(), DkImageFormat_RGBA16_Float, kDefaultRenderFlags, width,
                                        height)};
        uint64_t bytes = 0U;
        if (!Place({&image}, bytes)) {
            DestroyBloomSlot(frameSlot, true);
            (void)mStats.RecordOomFailure();
            return false;
        }
        const uint32_t slot = mResources->AllocateImageSlot();
        DkMemBlock memory = slot < PicaResources::kMaxImages
                                ? mDevice->MakeBlock(static_cast<uint32_t>(bytes),
                                                     DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "bloom")
                                : nullptr;
        if (memory == nullptr) {
            mResources->FreeImageSlot(slot);
            DestroyBloomSlot(frameSlot, true);
            if (mStats.RecordOomFailure() < 10U) {
                Log("targets: no memory or slot for a %ux%u bloom image", width, height);
            }
            return false;
        }
        bloom.Memory[i] = memory;
        bloom.Slot[i] = slot;
        dkImageInitialize(&bloom.Image[i], &image.Layout, memory, image.Offset);
        dkImageViewDefaults(&bloom.View[i], &bloom.Image[i]);
        mResources->WriteImageDescriptor(slot, bloom.Image[i]);
        pendingBytes += bytes;
    }
    bloom.Width = width;
    bloom.Height = height;
    if (DkCmdBuf cmd = mDevice->Cmd(); cmd != nullptr) {
        BindTargetMsaaState(cmd, 1U);
        const DkScissor scissor = {0, 0, width, height};
        dkCmdBufSetScissors(cmd, 0, &scissor, 1);
        for (size_t i = 0U; i < PicaBloomImages::kImageCount; ++i) {
            const DkImageView* colors[] = {&bloom.View[i]};
            dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
            dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 0.0F);
        }
        dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
        // Drain ROP clears to L2 before Subch-6 invalidates CPU-written descriptor lines.
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
        dkCmdBufBarrier(cmd, DkBarrier_Full,
                        DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache | DkInvalidateFlags_Descriptors);
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();
    }
    CommitPicaGroupBytes(mStats.LiveTargetBytes, mStats.PeakLiveTargetBytes, bloom.Bytes, pendingBytes);
    Log("targets: bloom slot %zu 3x %ux%u RGBA16F (%llu KiB)", frameSlot, width, height,
        static_cast<unsigned long long>(bloom.Bytes >> 10));
    return true;
}

bool PicaTargets::EnsureBloom(uint32_t width, uint32_t height) {
    if (mDevice == nullptr) {
        return false;
    }
    return EnsureBloomSlot(mDevice->Slot() % kFramesInFlight, width, height);
}

bool PicaTargets::EnsureBloomWideSlot(size_t frameSlot, uint32_t width, uint32_t height) {
    if (mDevice == nullptr || mResources == nullptr || width == 0U || height == 0U) {
        return false;
    }
    PicaBloomImages& bloom = mBloom[frameSlot];
    if (bloom.WideReady(width, height)) {
        return true;
    }
    DestroyBloomWideSlot(frameSlot, true);
    uint64_t pendingBytes = 0U;
    for (size_t i = 0U; i < PicaBloomImages::kWideImageCount; ++i) {
        ImagePlacement image{MakeLayout(mDevice->Handle(), DkImageFormat_RGBA16_Float, kDefaultRenderFlags, width,
                                        height)};
        uint64_t bytes = 0U;
        if (!Place({&image}, bytes)) {
            DestroyBloomWideSlot(frameSlot, true);
            (void)mStats.RecordOomFailure();
            return false;
        }
        const uint32_t slot = mResources->AllocateImageSlot();
        DkMemBlock memory = slot < PicaResources::kMaxImages
                                ? mDevice->MakeBlock(static_cast<uint32_t>(bytes),
                                                     DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "bloom wide")
                                : nullptr;
        if (memory == nullptr) {
            mResources->FreeImageSlot(slot);
            DestroyBloomWideSlot(frameSlot, true);
            if (mStats.RecordOomFailure() < 10U) {
                Log("targets: no memory or slot for a %ux%u wide bloom image", width, height);
            }
            return false;
        }
        bloom.WideMemory[i] = memory;
        bloom.WideSlot[i] = slot;
        dkImageInitialize(&bloom.WideImage[i], &image.Layout, memory, image.Offset);
        dkImageViewDefaults(&bloom.WideView[i], &bloom.WideImage[i]);
        mResources->WriteImageDescriptor(slot, bloom.WideImage[i]);
        pendingBytes += bytes;
    }
    bloom.WideWidth = width;
    bloom.WideHeight = height;
    if (DkCmdBuf cmd = mDevice->Cmd(); cmd != nullptr) {
        BindTargetMsaaState(cmd, 1U);
        const DkScissor scissor = {0, 0, width, height};
        dkCmdBufSetScissors(cmd, 0, &scissor, 1);
        for (size_t i = 0U; i < PicaBloomImages::kWideImageCount; ++i) {
            const DkImageView* colors[] = {&bloom.WideView[i]};
            dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
            dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 0.0F);
        }
        dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
        // Drain ROP clears to L2 before Subch-6 invalidates CPU-written descriptor lines.
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
        dkCmdBufBarrier(cmd, DkBarrier_Full,
                        DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache | DkInvalidateFlags_Descriptors);
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();
    }
    CommitPicaGroupBytes(mStats.LiveTargetBytes, mStats.PeakLiveTargetBytes, bloom.WideBytes, pendingBytes);
    Log("targets: bloom wide slot %zu 2x %ux%u RGBA16F (%llu KiB)", frameSlot, width, height,
        static_cast<unsigned long long>(bloom.WideBytes >> 10));
    return true;
}

bool PicaTargets::EnsureBloomWide(uint32_t width, uint32_t height) {
    if (mDevice == nullptr) {
        return false;
    }
    return EnsureBloomWideSlot(mDevice->Slot() % kFramesInFlight, width, height);
}

void PicaTargets::DestroyAo(bool retire) noexcept {
    if (retire) {
        if (mAo.Memory != nullptr || mAo.Slot < PicaResources::kMaxImages) {
            mRetired.push_back({{mAo.Memory, {}}, mAo.Slot, mFrame});
        }
    } else {
        if (mAo.Memory != nullptr) {
            Device::DestroyBlock(mAo.Memory);
        }
        if (mResources != nullptr) {
            mResources->FreeImageSlot(mAo.Slot);
        }
    }
    mAo.Memory = nullptr;
    mAo.Slot = PicaResources::kMaxImages;
    ReleasePicaGroupBytes(mStats.LiveTargetBytes, mAo.Bytes);
    mAo.Width = 0U;
    mAo.Height = 0U;
}

bool PicaTargets::EnsureAo(uint32_t width, uint32_t height) {
    if (mDevice == nullptr || mResources == nullptr || width == 0U || height == 0U) {
        return false;
    }
    if (mAo.Memory != nullptr && mAo.Slot < PicaResources::kMaxImages && mAo.Width == width &&
        mAo.Height == height) {
        return true;
    }
    DestroyAo(true);
    // Keep the half-res AO target strictly uncompressed in proven-safe
    // RGBA16_Float (matching EnsureBloom) and cleared on creation with a full
    // Image+L2+Descriptors barrier for Tegra X1 Maxwell cross-pass safety.
    ImagePlacement image{
        MakeLayout(mDevice->Handle(), DkImageFormat_RGBA16_Float, kDefaultRenderFlags, width, height)};
    uint64_t bytes = 0U;
    if (!Place({&image}, bytes)) {
        (void)mStats.RecordOomFailure();
        return false;
    }
    const uint32_t slot = mResources->AllocateImageSlot();
    DkMemBlock memory = slot < PicaResources::kMaxImages
                            ? mDevice->MakeBlock(static_cast<uint32_t>(bytes),
                                                 DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "half-res ao")
                            : nullptr;
    if (memory == nullptr) {
        mResources->FreeImageSlot(slot);
        if (mStats.RecordOomFailure() < 10U) {
            Log("targets: no memory or slot for a %ux%u half-res AO image", width, height);
        }
        return false;
    }
    mAo.Memory = memory;
    mAo.Slot = slot;
    dkImageInitialize(&mAo.Image, &image.Layout, memory, image.Offset);
    dkImageViewDefaults(&mAo.View, &mAo.Image);
    mResources->WriteImageDescriptor(slot, mAo.Image);
    mAo.Width = width;
    mAo.Height = height;
    if (DkCmdBuf cmd = mDevice->Cmd(); cmd != nullptr) {
        BindTargetMsaaState(cmd, 1U);
        const DkScissor scissor = {0, 0, width, height};
        dkCmdBufSetScissors(cmd, 0, &scissor, 1);
        const DkImageView* colors[] = {&mAo.View};
        dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
        dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 1.0F);
        dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
        dkCmdBufBarrier(cmd, DkBarrier_Full,
                        DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache | DkInvalidateFlags_Descriptors);
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();
    }
    CommitPicaGroupBytes(mStats.LiveTargetBytes, mStats.PeakLiveTargetBytes, mAo.Bytes, bytes);
    Log("targets: half-res AO image %ux%u RGBA16F (%llu KiB)", width, height,
        static_cast<unsigned long long>(mAo.Bytes >> 10));
    return true;
}

void PicaTargets::DestroySmaa(bool retire) noexcept {
    if (retire) {
        if (mSmaa.EdgesMemory != nullptr || mSmaa.EdgesSlot < PicaResources::kMaxImages) {
            mRetired.push_back({{mSmaa.EdgesMemory, {}}, mSmaa.EdgesSlot, mFrame});
        }
        if (mSmaa.WeightsMemory != nullptr || mSmaa.WeightsSlot < PicaResources::kMaxImages) {
            mRetired.push_back({{mSmaa.WeightsMemory, {}}, mSmaa.WeightsSlot, mFrame});
        }
        if (mSmaa.StencilMemory != nullptr) {
            mRetired.push_back({{mSmaa.StencilMemory, {}}, PicaResources::kMaxImages, mFrame});
        }
    } else {
        if (mSmaa.EdgesMemory != nullptr) {
            Device::DestroyBlock(mSmaa.EdgesMemory);
        }
        if (mSmaa.WeightsMemory != nullptr) {
            Device::DestroyBlock(mSmaa.WeightsMemory);
        }
        if (mSmaa.StencilMemory != nullptr) {
            Device::DestroyBlock(mSmaa.StencilMemory);
        }
        if (mResources != nullptr) {
            mResources->FreeImageSlot(mSmaa.EdgesSlot);
            mResources->FreeImageSlot(mSmaa.WeightsSlot);
        }
    }
    mSmaa.EdgesMemory = nullptr;
    mSmaa.EdgesSlot = PicaResources::kMaxImages;
    mSmaa.WeightsMemory = nullptr;
    mSmaa.WeightsSlot = PicaResources::kMaxImages;
    mSmaa.StencilMemory = nullptr;
    ReleasePicaGroupBytes(mStats.LiveTargetBytes, mSmaa.Bytes);
    mSmaa.Width = 0U;
    mSmaa.Height = 0U;
    mSmaa.HwCompressed = false;
}

void PicaTargets::ReleaseSmaaIfAllocated() noexcept {
    if (mSmaa.Allocated()) {
        DestroySmaa(true);
    }
}

bool PicaTargets::EnsureSmaa(uint32_t width, uint32_t height) {
    if (mDevice == nullptr || mResources == nullptr || width == 0U || height == 0U) {
        return false;
    }
    const bool useHwCompression = ResolveDeko3dSurfaceHwCompression(
        mCompressionMode, mDocked, PicaAbCycle::Toggled(PicaAbCycle::kFbCompression),
        Deko3dImageSurfaceRole::TopScreenDedicatedTarget, mMsaaSamples);
    if (mSmaa.Ready(width, height, useHwCompression)) {
        return true;
    }
    DestroySmaa(true);
    // Dedicated-DkMemBlock SMAA working surfaces enable Maxwell lossless CBC
    // compression when FB compression is active (RGBA8 Weights -> C32_2CRA,
    // S8 Stencil -> S8_2S, RG8 Edges falls back safely to Generic_16BX2 in
    // libdeko3d), matching top-screen Color/FxaaAlt/Depth invariants.
    const uint32_t colorFlags =
        kDefaultRenderFlags | (useHwCompression ? static_cast<uint32_t>(DkImageFlags_HwCompression) : 0U);
    const uint32_t stencilFlags =
        DkImageFlags_UsageRender | (useHwCompression ? static_cast<uint32_t>(DkImageFlags_HwCompression) : 0U);
    ImagePlacement edgesPlacement{
        MakeLayout(mDevice->Handle(), DkImageFormat_RG8_Unorm, colorFlags, width, height)};
    ImagePlacement weightsPlacement{
        MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, colorFlags, width, height)};
    ImagePlacement stencilPlacement{
        MakeLayout(mDevice->Handle(), DkImageFormat_S8, stencilFlags, width, height)};
    uint64_t edgesBytes = 0U;
    uint64_t weightsBytes = 0U;
    uint64_t stencilBytes = 0U;
    if (!Place({&edgesPlacement}, edgesBytes) || !Place({&weightsPlacement}, weightsBytes) ||
        !Place({&stencilPlacement}, stencilBytes)) {
        (void)mStats.RecordOomFailure();
        return false;
    }
    const uint32_t edgesSlot = mResources->AllocateImageSlot();
    const uint32_t weightsSlot = mResources->AllocateImageSlot();
    DkMemBlock edgesMem =
        (edgesSlot < PicaResources::kMaxImages && weightsSlot < PicaResources::kMaxImages)
            ? mDevice->MakeBlock(static_cast<uint32_t>(edgesBytes),
                                 DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "smaa edges")
            : nullptr;
    DkMemBlock weightsMem =
        (edgesMem != nullptr)
            ? mDevice->MakeBlock(static_cast<uint32_t>(weightsBytes),
                                 DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "smaa weights")
            : nullptr;
    DkMemBlock stencilMem =
        (weightsMem != nullptr)
            ? mDevice->MakeBlock(static_cast<uint32_t>(stencilBytes),
                                 DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "smaa stencil")
            : nullptr;
    if (edgesMem == nullptr || weightsMem == nullptr || stencilMem == nullptr) {
        if (edgesMem != nullptr) {
            Device::DestroyBlock(edgesMem);
        }
        if (weightsMem != nullptr) {
            Device::DestroyBlock(weightsMem);
        }
        if (stencilMem != nullptr) {
            Device::DestroyBlock(stencilMem);
        }
        mResources->FreeImageSlot(edgesSlot);
        mResources->FreeImageSlot(weightsSlot);
        if (mStats.RecordOomFailure() < 10U) {
            Log("targets: no memory or slot for %ux%u SMAA working images", width, height);
        }
        return false;
    }
    mSmaa.EdgesMemory = edgesMem;
    mSmaa.EdgesSlot = edgesSlot;
    dkImageInitialize(&mSmaa.EdgesImage, &edgesPlacement.Layout, edgesMem, edgesPlacement.Offset);
    dkImageViewDefaults(&mSmaa.EdgesView, &mSmaa.EdgesImage);
    mResources->WriteImageDescriptor(edgesSlot, mSmaa.EdgesImage);

    mSmaa.WeightsMemory = weightsMem;
    mSmaa.WeightsSlot = weightsSlot;
    dkImageInitialize(&mSmaa.WeightsImage, &weightsPlacement.Layout, weightsMem, weightsPlacement.Offset);
    dkImageViewDefaults(&mSmaa.WeightsView, &mSmaa.WeightsImage);
    mResources->WriteImageDescriptor(weightsSlot, mSmaa.WeightsImage);

    mSmaa.StencilMemory = stencilMem;
    dkImageInitialize(&mSmaa.StencilImage, &stencilPlacement.Layout, stencilMem, stencilPlacement.Offset);
    dkImageViewDefaults(&mSmaa.StencilView, &mSmaa.StencilImage);

    mSmaa.Width = width;
    mSmaa.Height = height;
    mSmaa.HwCompressed = useHwCompression;
    if (DkCmdBuf cmd = mDevice->Cmd(); cmd != nullptr) {
        BindTargetMsaaState(cmd, 1U);
        const DkScissor scissor = {0, 0, width, height};
        dkCmdBufSetScissors(cmd, 0, &scissor, 1);
        const DkImageView* edgesRt[] = {&mSmaa.EdgesView};
        dkCmdBufBindRenderTargets(cmd, edgesRt, 1, &mSmaa.StencilView);
        dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 0.0F);
        dkCmdBufClearDepthStencil(cmd, false, 1.0F, 0xFF, 0);
        const DkImageView* weightsRt[] = {&mSmaa.WeightsView};
        dkCmdBufBindRenderTargets(cmd, weightsRt, 1, nullptr);
        dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 0.0F);
        dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
        dkCmdBufBarrier(cmd, DkBarrier_Full,
                        DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache | DkInvalidateFlags_Descriptors |
                            (mDevice->ZcullEnabled() ? static_cast<uint32_t>(DkInvalidateFlags_Zcull) : 0U));
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();
    }
    const uint64_t totalBytes = edgesBytes + weightsBytes + stencilBytes;
    CommitPicaGroupBytes(mStats.LiveTargetBytes, mStats.PeakLiveTargetBytes, mSmaa.Bytes, totalBytes);
    Log("targets: smaa %ux%u RG8+RGBA8+S8%s (%llu KiB)", width, height,
        useHwCompression ? " (cbc)" : "",
        static_cast<unsigned long long>(mSmaa.Bytes >> 10));
    return true;
}

uint32_t PicaTargets::EnsureColorSlot(PicaTarget& target) {
    if (target.ColorSlot < PicaResources::kMaxImages) {
        return target.ColorSlot;
    }
    if (mResources == nullptr || target.Memory == nullptr) {
        return PicaResources::kMaxImages;
    }
    const uint32_t colorSlot = mResources->AllocateImageSlot();
    if (colorSlot >= PicaResources::kMaxImages) {
        if (mStats.RecordOomFailure() < 10U) {
            Log("targets: no descriptor slot for colour target");
        }
        return PicaResources::kMaxImages;
    }
    target.ColorSlot = colorSlot;
    mResources->WriteImageDescriptor(target.ColorSlot, target.Color);
    return target.ColorSlot;
}

bool PicaTargets::EnsureFxaaAlt(PicaTarget& target) {
    if (mDevice == nullptr || mResources == nullptr || target.Memory == nullptr ||
        target.Alloc.Width == 0U || target.Alloc.Height == 0U) {
        return false;
    }
    if (EnsureColorSlot(target) >= PicaResources::kMaxImages) {
        return false;
    }
    if (target.FxaaAltMemory != nullptr && target.FxaaAltSlot < PicaResources::kMaxImages &&
        target.FxaaAltWidth == target.Alloc.Width && target.FxaaAltHeight == target.Alloc.Height) {
        return true;
    }
    if (target.FxaaAltMemory != nullptr || target.FxaaAltSlot < PicaResources::kMaxImages) {
        mRetired.push_back({{target.FxaaAltMemory, {}}, target.FxaaAltSlot, mFrame});
        target.FxaaAltMemory = nullptr;
        target.FxaaAltSlot = PicaResources::kMaxImages;
        mStats.LiveTargetBytes -= std::min(mStats.LiveTargetBytes, target.FxaaAltBytes);
        target.FxaaAltBytes = 0U;
        target.FxaaAltWidth = 0U;
        target.FxaaAltHeight = 0U;
    }
    // Match target.HwCompressed strictly so Color <-> FxaaAlt ping-pong swaps
    // keep dedicated-block compression invariants identical.
    const uint32_t altFlags =
        kDefaultRenderFlags | (target.HwCompressed ? static_cast<uint32_t>(DkImageFlags_HwCompression) : 0U);
    ImagePlacement alt{MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, altFlags,
                                  target.Alloc.Width, target.Alloc.Height)};
    uint64_t bytes = 0U;
    if (!Place({&alt}, bytes)) {
        (void)mStats.RecordOomFailure();
        return false;
    }
    const uint32_t altSlot = mResources->AllocateImageSlot();
    if (altSlot >= PicaResources::kMaxImages) {
        if (mStats.RecordOomFailure() < 10U) {
            Log("targets: no descriptor slot for %ux%u FXAA target", target.Alloc.Width, target.Alloc.Height);
        }
        return false;
    }
    DkMemBlock memory = mDevice->MakeBlock(static_cast<uint32_t>(bytes),
                                           DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "fxaa alt target");
    if (memory == nullptr) {
        mResources->FreeImageSlot(altSlot);
        if (mStats.RecordOomFailure() < 10U) {
            Log("targets: no memory for a %ux%u FXAA alt target (%zu live, %llu MiB)", target.Alloc.Width,
                target.Alloc.Height, mTargets.size(),
                static_cast<unsigned long long>(mStats.LiveTargetBytes >> 20));
        }
        return false;
    }
    target.FxaaAltMemory = memory;
    dkImageInitialize(&target.FxaaAltColor, &alt.Layout, target.FxaaAltMemory, alt.Offset);
    dkImageViewDefaults(&target.FxaaAltView, &target.FxaaAltColor);
    target.FxaaAltSlot = altSlot;
    mResources->WriteImageDescriptor(target.FxaaAltSlot, target.FxaaAltColor);
    if (DkCmdBuf cmd = mDevice->Cmd(); cmd != nullptr) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
        BindTargetMsaaState(cmd, 1U);
        const DkImageView* colors[] = {&target.FxaaAltView};
        dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
        const DkScissor scissor = {0, 0, target.Alloc.Width, target.Alloc.Height};
        dkCmdBufSetScissors(cmd, 0, &scissor, 1);
        dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 1.0F);
        dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
        dkCmdBufBarrier(cmd, DkBarrier_Full,
                        DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache | DkInvalidateFlags_Descriptors);
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();
    }
    target.FxaaAltBytes = bytes;
    target.FxaaAltWidth = target.Alloc.Width;
    target.FxaaAltHeight = target.Alloc.Height;
    mStats.TargetBytes += bytes;
    mStats.LiveTargetBytes += bytes;
    mStats.PeakLiveTargetBytes = std::max(mStats.PeakLiveTargetBytes, mStats.LiveTargetBytes);
    Log("targets: fxaa alt %ux%u, %llu KiB", target.Alloc.Width, target.Alloc.Height,
        static_cast<unsigned long long>(bytes >> 10));
    return true;
}

void PicaTargets::PrewarmOnePostImage(bool wantFxaa, bool wantBloom, bool wantAo) {
    if (mDevice == nullptr || mResources == nullptr || (!wantFxaa && !wantBloom && !wantAo)) {
        return;
    }
    PicaTarget* topTarget = nullptr;
    for (auto& [key, target] : mTargets) {
        (void)key;
        if (!target.DynamicEligible || target.Memory == nullptr ||
            target.Alloc.Width == 0U || target.Alloc.Height == 0U) {
            continue;
        }
        if (wantFxaa &&
            (target.FxaaAltMemory == nullptr || target.FxaaAltSlot >= PicaResources::kMaxImages ||
             target.FxaaAltWidth != target.Alloc.Width || target.FxaaAltHeight != target.Alloc.Height)) {
            (void)EnsureFxaaAlt(target);
            return;
        }
        if (topTarget == nullptr) {
            topTarget = &target;
        }
    }
    if (wantBloom && topTarget != nullptr) {
        const PicaBloomPlan plan = PlanPicaBloom(
            topTarget->Alloc.Width, topTarget->Alloc.Height,
            topTarget->Alloc.Width, topTarget->Alloc.Height);
        if (plan.AllocWidth > 0U && plan.AllocHeight > 0U) {
            for (size_t slot = 0U; slot < kFramesInFlight; ++slot) {
                if (!mBloom[slot].Ready(plan.AllocWidth, plan.AllocHeight)) {
                    (void)EnsureBloomSlot(slot, plan.AllocWidth, plan.AllocHeight);
                    return;
                }
            }
        }
    }
    if (wantAo && topTarget != nullptr && (mAo.Memory == nullptr || mAo.Slot >= PicaResources::kMaxImages)) {
        const PicaAoPlan plan = PlanPicaHalfResAo(
            topTarget->Alloc.Width, topTarget->Alloc.Height,
            topTarget->Alloc.Width, topTarget->Alloc.Height);
        if (plan.AllocWidth > 0U && plan.AllocHeight > 0U) {
            (void)EnsureAo(plan.AllocWidth, plan.AllocHeight);
        }
    }
}

PicaDepthTarget* PicaTargets::GetDepth(const PicaDepthTargetKey& key, bool* created) {
    if (created != nullptr) {
        *created = false;
    }
    if (mLastDepthValid && mLastDepthKey == key) {
        mLastDepth->LastUsedFrame = mFrame;
        return mLastDepth;
    }
    if (const auto found = mDepthTargets.find(key); found != mDepthTargets.end()) {
        mLastDepthKey = key;
        mLastDepth = &found->second;
        mLastDepthValid = true;
        mLastDepth->LastUsedFrame = mFrame;
        return mLastDepth;
    }
    PicaDepthTarget depth;
    const float nsScale = NamespaceScale(key.Namespace);
    depth.Alloc = PlanPicaTargetExtent(key.Width, key.Height, nsScale, mWidescreenFactor,
                                       Sm3dl::NativeTopScreenTargetWidth(), kTopScreenPhysicalHeight);
    const bool isTopDepth = IsPicaTopScreenTargetExtent(
        key.Width, key.Height, Sm3dl::NativeTopScreenTargetWidth(), kTopScreenPhysicalHeight);
    // Enable Maxwell CBC depth compression (Z24S8_2CZ / Z24S8_MS4_2CZ) whenever
    // FB compression is active and depth sampling (AO / depth-CAS) is off.
    const bool useDepthHwComp = ResolveDeko3dDepthHwCompression(
        mCompressionMode, mDocked, PicaAbCycle::Toggled(PicaAbCycle::kFbCompression),
        mDepthSamplingEnabled, isTopDepth, mMsaaSamples);
    const uint32_t depthFlags =
        DkImageFlags_UsageRender | (useDepthHwComp ? static_cast<uint32_t>(DkImageFlags_HwCompression) : 0U);
    ImagePlacement depthPlacement{
        MakeLayout(mDevice->Handle(), DkImageFormat_Z24S8, depthFlags, depth.Alloc.Width,
                   depth.Alloc.Height)};
    uint64_t bytes = 0U;
    if (!Place({&depthPlacement}, bytes) ||
        (depth.Memory = mDevice->MakeBlock(static_cast<uint32_t>(bytes),
                                           DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "depth target")) ==
            nullptr) {
        if (mStats.RecordOomFailure() < 10U) {
            Log("targets: no memory for a %ux%u depth target (%zu live, %llu MiB)", depth.Alloc.Width,
                depth.Alloc.Height, mDepthTargets.size(),
                static_cast<unsigned long long>(mStats.LiveTargetBytes >> 20));
        }
        return nullptr;
    }
    depth.ImageId = mNextId++;
    depth.MsaaImageId = 0U;
    depth.HwCompressed = useDepthHwComp;
    depth.Bytes = bytes;
    depth.LastUsedFrame = mFrame;
    mStats.TargetBytes += bytes;
    mStats.LiveTargetBytes += bytes;
    mStats.PeakLiveTargetBytes = std::max(mStats.PeakLiveTargetBytes, mStats.LiveTargetBytes);
    auto& stored = mDepthTargets.emplace(key, depth).first->second;
    dkImageInitialize(&stored.DepthStencil, &depthPlacement.Layout, stored.Memory, depthPlacement.Offset);
    dkImageViewDefaults(&stored.DepthView, &stored.DepthStencil);
    // GL: a new depth target starts cleared (depth 1, stencil 0).
    DkCmdBuf cmd = mDevice->Cmd();
    BindTargetMsaaState(cmd, 1U);
    dkCmdBufBindRenderTargets(cmd, nullptr, 0, &stored.DepthView);
    const DkScissor scissor = {0, 0, stored.Alloc.Width, stored.Alloc.Height};
    dkCmdBufSetScissors(cmd, 0, &scissor, 1);
    dkCmdBufClearDepthStencil(cmd, true, 1.0F, 0xFF, 0);
    mDevice->NoteRenderTargetWrite();
    if (stored.HwCompressed) {
        mDevice->NoteCompressedTargetWrite();
    }
    const bool msaaEligible =
        mMsaaSamples > 1U &&
        IsPicaTargetMsaaEligible(key.Width, key.Height, Sm3dl::NativeTopScreenTargetWidth(),
                                 kTopScreenPhysicalHeight);
    if (msaaEligible) {
        const uint32_t msaaDepthFlags =
            DkImageFlags_UsageRender | (useDepthHwComp ? static_cast<uint32_t>(DkImageFlags_HwCompression) : 0U);
        ImagePlacement msaaDepth{MakeMsaaLayout(mDevice->Handle(), DkImageFormat_Z24S8, msaaDepthFlags,
                                                stored.Alloc.Width, stored.Alloc.Height, mMsaaSamples)};
        uint64_t msaaBytes = 0U;
        if (Place({&msaaDepth}, msaaBytes) &&
            (stored.MsaaMemory = mDevice->MakeBlock(static_cast<uint32_t>(msaaBytes),
                                                    DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image,
                                                    "depth target msaa")) != nullptr) {
            dkImageInitialize(&stored.DepthMsaa, &msaaDepth.Layout, stored.MsaaMemory, msaaDepth.Offset);
            dkImageViewDefaults(&stored.DepthMsaaView, &stored.DepthMsaa);
            stored.MsaaImageId = mNextId++;
            stored.MsaaHwCompressed = useDepthHwComp;
            stored.MsaaBytes = msaaBytes;
            stored.MsaaSamples = mMsaaSamples;
            mStats.TargetBytes += msaaBytes;
            mStats.LiveTargetBytes += msaaBytes;
            mStats.PeakLiveTargetBytes = std::max(mStats.PeakLiveTargetBytes, mStats.LiveTargetBytes);
            BindTargetMsaaState(cmd, stored.MsaaSamples);
            dkCmdBufBindRenderTargets(cmd, nullptr, 0, &stored.DepthMsaaView);
            dkCmdBufSetScissors(cmd, 0, &scissor, 1);
            dkCmdBufClearDepthStencil(cmd, true, 1.0F, 0xFF, 0);
            dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
            BindTargetMsaaState(cmd, 1U);
            mDevice->NoteRenderTargetWrite();
            if (stored.MsaaHwCompressed) {
                mDevice->NoteCompressedTargetWrite();
            }
        } else if (mStats.RecordOomFailure() < 10U) {
            Log("targets: no memory for %ux%u %ux MSAA depth target, falling back to 1x",
                stored.Alloc.Width, stored.Alloc.Height, static_cast<unsigned>(mMsaaSamples));
        }
    }
    stored.ActiveWidth = stored.Alloc.Width;
    stored.ActiveHeight = stored.Alloc.Height;
    stored.DepthClearValid = true;
    stored.DepthClearDepth = 1.0F;
    stored.DepthClearStencilMask = 0xFF;
    stored.DepthClearStencil = 0;
    stored.DepthClearWidth = stored.Alloc.Width;
    stored.DepthClearHeight = stored.Alloc.Height;
    if (mDepthTargets.size() <= 32U) {
        if (stored.MsaaSamples > 1U) {
            Log("targets: depth %ux%u (native %ux%u, ns %llu, depth %08x%s%s, msaa %ux), %llu KiB (+%llu KiB msaa)",
                stored.Alloc.Width, stored.Alloc.Height, key.Width, key.Height,
                static_cast<unsigned long long>(key.Namespace), key.DepthAddress,
                stored.Alloc.Wide ? ", wide" : "", stored.MsaaHwCompressed ? ", cbc" : "",
                static_cast<unsigned>(stored.MsaaSamples),
                static_cast<unsigned long long>(bytes >> 10),
                static_cast<unsigned long long>(stored.MsaaBytes >> 10));
        } else {
            Log("targets: depth %ux%u (native %ux%u, ns %llu, depth %08x%s%s), %llu KiB", stored.Alloc.Width,
                stored.Alloc.Height, key.Width, key.Height, static_cast<unsigned long long>(key.Namespace),
                key.DepthAddress, stored.Alloc.Wide ? ", wide" : "", stored.HwCompressed ? ", cbc" : "",
                static_cast<unsigned long long>(bytes >> 10));
        }
    }
    mLastDepthKey = key;
    mLastDepth = &stored;
    mLastDepthValid = true;
    if (created != nullptr) {
        *created = true;
    }
    return &stored;
}

PicaDepthTarget* PicaTargets::FindDepth(const PicaDepthTargetKey& key) {
    if (mLastDepthValid && mLastDepthKey == key) {
        return mLastDepth;
    }
    if (const auto found = mDepthTargets.find(key); found != mDepthTargets.end()) {
        return &found->second;
    }
    return nullptr;
}

std::pair<const PicaColorTargetKey*, PicaTarget*> PicaTargets::FindColor(uint64_t targetNamespace,
                                                                         uint32_t colorAddress, uint32_t inputWidth,
                                                                         uint32_t inputHeight, uint32_t inputLineOffset,
                                                                         uint32_t outputHeight, uint32_t scaling) {
    const PicaColorTargetKey* bestKey = nullptr;
    PicaTarget* best = nullptr;
    uint32_t bestTier = 0U;
    const bool matchDimensions = inputWidth != 0U && inputHeight != 0U;
    const auto order = [](const PicaColorTargetKey& key) {
        return std::tie(key.Namespace, key.ColorAddress, key.Width, key.Height, key.ColorFormat);
    };
    for (auto& [key, target] : mTargets) {
        if (key.Namespace != targetNamespace || key.ColorAddress != colorAddress) {
            continue;
        }
        const uint32_t tier = matchDimensions
                                  ? PicaTransferTargetMatchTier(key.Width, key.Height, inputWidth, inputHeight,
                                                                inputLineOffset, outputHeight, scaling)
                                  : 0U;
        const bool better =
            bestKey == nullptr || tier > bestTier ||
            (tier == bestTier &&
             (target.WriteSerial > best->WriteSerial ||
              (target.WriteSerial == best->WriteSerial && order(key) < order(*bestKey))));
        if (better) {
            bestKey = &key;
            best = &target;
            bestTier = tier;
        }
    }
    if (best != nullptr) {
        best->LastUsedFrame = mFrame;
    }
    return {bestKey, best};
}

bool PicaTargets::ApplyDynamicScale(const PicaColorTargetKey& key, PicaTarget& target) {
    if (!target.DynamicEligible) {
        return false;
    }
    const auto& dynamic = PicaGlDynamicScale::gState;
    const float allocNominal = PicaTargetNominalScale(target.Alloc);
    float desired = allocNominal;
    if (dynamic.Supported && dynamic.Requested > 0.0F) {
        desired = std::clamp(std::round(dynamic.Requested * 4.0F) / 4.0F, 1.0F, allocNominal);
    }
    PicaGlDynamicScale::TargetPhase phase{PicaTargetNominalScale(target.Extent), target.ScaleSerial};
    const bool moved = PicaGlDynamicScale::ScaleAtDraw(phase, dynamic.FrameSerial, desired);
    target.ScaleSerial = phase.Serial;
    if (!moved) {
        return false;
    }
    if (desired == allocNominal) {
        target.Extent = target.Alloc;
    } else if (target.Alloc.SsaaHalfX) {
        const PicaTargetExtent planned =
            PlanPicaTargetExtent(key.Width, key.Height, desired, target.Alloc.Wide ? target.Alloc.WideFactor : 1.0F,
                                 Sm3dl::NativeTopScreenTargetWidth(), kTopScreenPhysicalHeight);
        target.Extent.Width = std::min(planned.Width, target.Alloc.Width);
        target.Extent.Height = std::min(planned.Height, target.Alloc.Height);
        target.Extent.Scale = planned.Scale;
        target.Extent.ScaleY = static_cast<float>(target.Extent.Height) / static_cast<float>(key.Height);
        target.Extent.SsaaHalfX = planned.SsaaHalfX;
    } else {
        const auto extent = PicaGlScale::DynamicSubRectangle(key.Width, key.Height, desired, target.Alloc.Width,
                                                             target.Alloc.Height, target.Alloc.Wide,
                                                             target.Alloc.WideFactor);
        target.Extent.Width = extent.Width;
        target.Extent.Height = extent.Height;
        target.Extent.Scale = desired;
        target.Extent.ScaleY = static_cast<float>(extent.Height) / static_cast<float>(key.Height);
    }
    DkCmdBuf cmd = mDevice->Cmd();
    // Drain prior-frame TEX/scanout reads before fast-clearing HwCompression
    // render targets on a DRS transition so Maxwell CBC tags cannot desync
    // against in-flight scanout/FXAA samples (128x128 tile blowouts on X1).
    dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
    BindTargetMsaaState(cmd, 1U);
    const DkScissor scissor = {0, 0, target.Alloc.Width, target.Alloc.Height};
    dkCmdBufSetScissors(cmd, 0, &scissor, 1);
    if (target.FxaaAltMemory != nullptr) {
        const DkImageView* altColors[] = {&target.FxaaAltView};
        dkCmdBufBindRenderTargets(cmd, altColors, 1, nullptr);
        dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 1.0F);
    }
    const DkImageView* colors[] = {&target.ColorView};
    dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
    dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 1.0F);
    target.PrimaryTransferRectValid = false;
    target.MsaaDrawnBoundsValid = false;
    target.Pending1xColorClear = false;
    target.MsaaHas1xBackdrop = false;
    if (target.MsaaMemory != nullptr && target.MsaaSamples > 1U) {
        target.MsaaColorDirty = false;
        target.MsaaActive = false;
        target.MsaaPendingActivation = true;
        target.MsaaPendingColorClear = true;
        target.MsaaPendingColorClearRgba = {0.0F, 0.0F, 0.0F, 1.0F};
    }
    dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
    dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
    mDevice->ClearRenderTargetDirty();
    mDevice->ClearCompressedTargetDirty();
    if (target.LastDepthKey.has_value()) {
        if (PicaDepthTarget* depth = FindDepth(*target.LastDepthKey); depth != nullptr) {
            depth->ActiveWidth = target.Extent.Width;
            depth->ActiveHeight = target.Extent.Height;
        }
    }
    BumpTargetWrite(target);
    PicaGlDynamicScale::gState.Applied.fetch_add(1U, std::memory_order_relaxed);
    PicaGlDynamicScale::gState.AppliedAtDraw.fetch_add(1U, std::memory_order_relaxed);
    return true;
}

bool PicaTargets::ApplyDynamicScaleAtColorClear(const PicaColorTargetKey& key, PicaTarget& target) {
    if (!target.DynamicEligible) {
        return false;
    }
    const auto& dynamic = PicaGlDynamicScale::gState;
    const float allocNominal = PicaTargetNominalScale(target.Alloc);
    float desired = allocNominal;
    if (dynamic.Supported && dynamic.Requested > 0.0F) {
        desired = std::clamp(std::round(dynamic.Requested * 4.0F) / 4.0F, 1.0F, allocNominal);
    }
    const float previous = PicaTargetNominalScale(target.Extent);
    PicaGlDynamicScale::TargetPhase phase{previous, target.ScaleSerial};
    const float chosen = PicaGlDynamicScale::ScaleAtColourClear(phase, dynamic.FrameSerial, desired);
    target.ScaleSerial = phase.Serial;
    if (chosen == previous) {
        return false;
    }
    if (chosen == allocNominal) {
        target.Extent = target.Alloc;
    } else if (target.Alloc.SsaaHalfX) {
        const PicaTargetExtent planned =
            PlanPicaTargetExtent(key.Width, key.Height, chosen, target.Alloc.Wide ? target.Alloc.WideFactor : 1.0F,
                                 Sm3dl::NativeTopScreenTargetWidth(), kTopScreenPhysicalHeight);
        target.Extent.Width = std::min(planned.Width, target.Alloc.Width);
        target.Extent.Height = std::min(planned.Height, target.Alloc.Height);
        target.Extent.Scale = planned.Scale;
        target.Extent.ScaleY = static_cast<float>(target.Extent.Height) / static_cast<float>(key.Height);
        target.Extent.SsaaHalfX = planned.SsaaHalfX;
    } else {
        const auto extent = PicaGlScale::DynamicSubRectangle(key.Width, key.Height, chosen, target.Alloc.Width,
                                                             target.Alloc.Height, target.Alloc.Wide,
                                                             target.Alloc.WideFactor);
        target.Extent.Width = extent.Width;
        target.Extent.Height = extent.Height;
        target.Extent.Scale = chosen;
        target.Extent.ScaleY = static_cast<float>(extent.Height) / static_cast<float>(key.Height);
    }
    target.ColorClearValid = false;
    target.PrimaryTransferRectValid = false;
    target.MsaaDrawnBoundsValid = false;
    PicaGlDynamicScale::gState.Applied.fetch_add(1U, std::memory_order_relaxed);
    if (target.LastDepthKey.has_value()) {
        if (PicaDepthTarget* depth = FindDepth(*target.LastDepthKey); depth != nullptr) {
            depth->ActiveWidth = target.Extent.Width;
            depth->ActiveHeight = target.Extent.Height;
        }
    }
    // On ANY DRS change (shrink OR grow), full-clear the ping-pong FXAA/post
    // alternate buffer behind DkBarrier_Full so compressed CBC tags and
    // unaligned edge bands stay coherent across Color <-> FxaaAlt swaps.
    if (ShouldClearFxaaAltOnDrsChange(chosen, previous, target.FxaaAltMemory != nullptr)) {
        if (DkCmdBuf cmd = mDevice->Cmd(); cmd != nullptr) {
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
            BindTargetMsaaState(cmd, 1U);
            const DkImageView* altColors[] = {&target.FxaaAltView};
            dkCmdBufBindRenderTargets(cmd, altColors, 1, nullptr);
            const DkScissor scissor = {0, 0, target.Alloc.Width, target.Alloc.Height};
            dkCmdBufSetScissors(cmd, 0, &scissor, 1);
            dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 1.0F);
            dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
            mDevice->ClearRenderTargetDirty();
            mDevice->ClearCompressedTargetDirty();
            return true;
        }
    }
    return false;
}

bool PicaTargets::ApplySecondaryScale(const PicaColorTargetKey& key, PicaTarget& target) {
    if (!target.SecondaryLowerScreen || !(target.SecondaryDesiredScale > 0.0F)) {
        return false;
    }
    const float desired = std::clamp(std::round(target.SecondaryDesiredScale * 4.0F) / 4.0F, 1.0F, target.Alloc.Scale);
    if (std::abs(desired - target.Extent.Scale) < 0.01F) {
        return false;
    }
    if (desired >= target.Alloc.Scale - 0.01F) {
        target.Extent = target.Alloc;
    } else {
        const auto extent = PicaGlScale::DynamicSubRectangle(key.Width, key.Height, desired, target.Alloc.Width,
                                                             target.Alloc.Height, target.Alloc.Wide,
                                                             target.Alloc.WideFactor);
        target.Extent.Width = extent.Width;
        target.Extent.Height = extent.Height;
        target.Extent.Scale = desired;
        target.Extent.ScaleY = static_cast<float>(extent.Height) / static_cast<float>(key.Height);
    }
    DkCmdBuf cmd = mDevice->Cmd();
    dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
    mDevice->ClearRenderTargetDirty();
    mDevice->ClearCompressedTargetDirty();
    BindTargetMsaaState(cmd, 1U);
    const DkScissor scissor = {0, 0, target.Alloc.Width, target.Alloc.Height};
    dkCmdBufSetScissors(cmd, 0, &scissor, 1);
    if (target.FxaaAltMemory != nullptr) {
        const DkImageView* altColors[] = {&target.FxaaAltView};
        dkCmdBufBindRenderTargets(cmd, altColors, 1, nullptr);
        dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 0.0F);
    }
    const DkImageView* colors[] = {&target.ColorView};
    dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
    dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 0.0F);
    dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
    dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
    mDevice->ClearRenderTargetDirty();
    mDevice->ClearCompressedTargetDirty();
    if (target.LastDepthKey.has_value()) {
        if (PicaDepthTarget* depth = FindDepth(*target.LastDepthKey); depth != nullptr) {
            depth->ActiveWidth = target.Extent.Width;
            depth->ActiveHeight = target.Extent.Height;
        }
    }
    BumpTargetWrite(target);
    return true;
}

PicaDisplay* PicaTargets::GetDisplay(uint64_t targetNamespace, uint32_t outputAddress, uint32_t width,
                                     uint32_t height, uint32_t allocWidth, uint32_t allocHeight) {
    auto [found, inserted] = mDisplays.try_emplace({targetNamespace, outputAddress});
    PicaDisplay& display = found->second;
    if (!inserted && display.Allocation.Valid() && display.Width == width && display.Height == height &&
        display.AllocWidth == allocWidth && display.AllocHeight == allocHeight) {
        return &display;
    }
    if (display.Allocation.Valid()) {
        mRetired.push_back({display.Allocation, display.ImageSlot, mFrame});
        display = PicaDisplay{};
    }
    // Keep shared-slab PicaDisplay images strictly uncompressed (never
    // HwCompression) so mImageSlabs never mixes 0xDB (C32_2CRA) and 0xFE
    // (Generic_16BX2) physical pages via nvAddressSpaceModify.
    const DkImageLayout layout =
        MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, kDefaultRenderFlags, allocWidth, allocHeight);
    const uint64_t bytes = dkImageLayoutGetSize(&layout);
    const uint32_t alignment = dkImageLayoutGetAlignment(&layout);
    const uint32_t slot = mResources->AllocateImageSlot();
    if (slot >= PicaResources::kMaxImages || bytes > 0x7FFFFFFFULL ||
        !(display.Allocation = mResources->AllocateImageBlock(static_cast<uint32_t>(bytes), alignment, "display image"))
             .Valid()) {
        if (slot < PicaResources::kMaxImages) {
            mResources->FreeImageSlot(slot);
        }
        (void)mStats.RecordOomFailure();
        mDisplays.erase(found);
        return nullptr;
    }
    dkImageInitialize(&display.Image, &layout, display.Allocation.Memory, display.Allocation.Offset());
    dkImageViewDefaults(&display.View, &display.Image);
    display.ImageSlot = slot;
    mResources->WriteImageDescriptor(slot, display.Image, /*forceAlphaOne=*/true);
    display.Width = width;
    display.Height = height;
    display.AllocWidth = allocWidth;
    display.AllocHeight = allocHeight;
    ++mStats.DisplaysCreated;
    Log("targets: display image %ux%u (native %ux%u, ns %llu, output %08x)", allocWidth, allocHeight, width, height,
        static_cast<unsigned long long>(targetNamespace), outputAddress);
    return &display;
}

PicaDisplay* PicaTargets::FindDisplay(uint64_t targetNamespace, uint32_t outputAddress) noexcept {
    const auto found = mDisplays.find({targetNamespace, outputAddress});
    if (found == mDisplays.end() || !found->second.Allocation.Valid()) {
        return nullptr;
    }
    return &found->second;
}

bool PicaTargets::ColorAddressShared(uint64_t targetNamespace, uint32_t colorAddress) const noexcept {
    if (colorAddress == 0U) {
        return false;
    }
    uint32_t matches = 0U;
    for (const auto& [key, target] : mTargets) {
        if (key.Namespace == targetNamespace && key.ColorAddress == colorAddress &&
            IsPicaColorAddressSiblingActive(mFrame, target.LastUsedFrame)) {
            if (++matches > 1U) {
                return true;
            }
        }
    }
    return false;
}

void PicaTargets::SetPinnedCopies(std::span<const Renderer3ds::PicaTextureCopyReference> copies) {
    mCopyPins.Declare(copies);
    // BeginFrame(mFrame) already waited for mFrame - kFramesInFlight, so any
    // copy surfaces released by the updated pin set can return to the slab
    // pool immediately before this frame allocates new copies.
    ReclaimRetiredCopies();
}

bool PicaTargets::PlanRawCopy(const GfxNativePicaDisplayTransferView& transfer, PicaRawCopyTargets& targets,
                              PicaRawCopy::RawCopyPlan& plan, bool& alreadyHandled, bool& needsGuestComplete,
                              std::string* error) {
    targets = {};
    alreadyHandled = false;
    needsGuestComplete = false;

    const PicaRawCopy::ProducerKey producerKey{
        transfer.RenderTargetNamespace,
        transfer.CompletionId,
        transfer.AfterDrawSubmissionId,
    };
    const auto previous = mHandledRawCopies.find({transfer.RenderTargetNamespace, transfer.OutputPhysicalAddress});
    const auto existingProducer = mCopyProducers.find(producerKey);
    if (previous != mHandledRawCopies.end() && previous->second.first == transfer.CompletionId &&
        existingProducer != mCopyProducers.end()) {
        const auto hit = mCopySurfaces.find(existingProducer->second);
        const bool surfaceFound = hit != mCopySurfaces.end();
        const auto liveSrc = surfaceFound ? mTargets.find(hit->second.SourceKey) : mTargets.end();
        if (ShouldSkipRawCopyForSourceVersion(
                surfaceFound, liveSrc != mTargets.end(),
                liveSrc != mTargets.end() ? liveSrc->second.Version : 0U,
                surfaceFound ? hit->second.SourceVersion : 0U)) {
            hit->second.Meta.LastUsedFrame = mFrame;
            if (transfer.MaterializeGuest && !previous->second.second) {
                needsGuestComplete = true;
                previous->second.second = true;
            }
            alreadyHandled = true;
            return true;
        }
    }

    std::vector<PicaRawCopy::TargetCandidate> candidates;
    std::vector<std::unordered_map<PicaColorTargetKey, PicaTarget, PicaColorTargetKeyHash>::iterator> iterators;
    candidates.reserve(mTargets.size());
    iterators.reserve(mTargets.size());
    for (auto entry = mTargets.begin(); entry != mTargets.end(); ++entry) {
        candidates.push_back({
            iterators.size(),
            entry->first.Namespace,
            entry->first.ColorAddress,
            entry->first.Width,
            entry->first.Height,
            entry->first.ColorFormat,
            entry->second.WriteSerial,
        });
        iterators.push_back(entry);
    }

    if (!PicaRawCopy::PlanRawTextureCopy(transfer, candidates, transfer.MaterializeGuest, plan, error)) {
        return false;
    }
    auto sourceEntry = iterators.at(plan.SourceTargetIndex);
    targets.SourceKey = &sourceEntry->first;
    targets.SourceTarget = &sourceEntry->second;
    sourceEntry->second.LastUsedFrame = mFrame;
    targets.DestinationUpdates.reserve(plan.DestinationUpdates.size());
    for (const auto& update : plan.DestinationUpdates) {
        auto dstEntry = iterators.at(update.TargetIndex);
        targets.DestinationUpdates.emplace_back(&dstEntry->first, &dstEntry->second);
    }
    targets.RetiredTargets.reserve(plan.RetiredTargetIndices.size());
    for (const size_t retiredIndex : plan.RetiredTargetIndices) {
        auto retiredEntry = iterators.at(retiredIndex);
        targets.RetiredTargets.emplace_back(retiredEntry->first, &retiredEntry->second);
    }
    return true;
}

bool PicaTargets::CaptureRawCopy(const GfxNativePicaDisplayTransferView& transfer, const PicaRawCopyTargets& targets,
                                 PicaRawCopy::RawCopyPlan&& plan, bool* targetRebound, std::string* error) {
    if (targetRebound != nullptr) {
        *targetRebound = false;
    }
    if (targets.SourceKey == nullptr || targets.SourceTarget == nullptr ||
        targets.SourceTarget->Extent.Width == 0U || targets.SourceTarget->Extent.Height == 0U ||
        targets.SourceTarget->Memory == nullptr) {
        if (error != nullptr) {
            *error = "raw PICA copy source target has no image";
        }
        return false;
    }
    const PicaColorTargetKey sourceKey = *targets.SourceKey;
    PicaTarget& sourceTarget = *targets.SourceTarget;
    (void)ResolveMsaaIfDirty(sourceTarget, true);
    const bool carriesAlpha = PicaRawCopy::FramebufferFormatCarriesAlpha(sourceKey.ColorFormat);
    const bool opaqueAlpha = !carriesAlpha;
    const uint32_t contentW = sourceTarget.Extent.Width;
    const uint32_t contentH = sourceTarget.Extent.Height;
    const PicaRawCopy::RawCopyPoTPaddingPlan potPlan = PicaRawCopy::PlanRawCopyPoTPadding(
        transfer, sourceKey.ColorAddress, sourceKey.Width, sourceKey.Height, sourceKey.ColorFormat,
        contentW, contentH, !plan.DestinationUpdates.empty());
    const uint32_t allocImgW = potPlan.Enabled ? potPlan.PaddedImageWidth : contentW;
    const uint32_t allocImgH = potPlan.Enabled ? potPlan.PaddedImageHeight : contentH;

    PicaResources::ImageSlabBlock alloc;
    DkImage image{};
    uint32_t slot = PicaResources::kMaxImages;
    uint32_t allocBytes = 0U;
    PicaCopyImagePoolMeta reusedMeta{};
    if (!AcquireCopyImage(allocImgW, allocImgH, opaqueAlpha, "copy surface",
                          alloc, image, slot, allocBytes, potPlan.Enabled ? &reusedMeta : nullptr)) {
        if (error != nullptr) {
            *error = "deko3d copy surface memory";
        }
        return false;
    }

    const uint64_t identity = mNextCopyIdentity++;
    PicaCopySurface local;
    local.Allocation = alloc;
    local.Image = image;
    local.ImageSlot = slot;
    local.OpaqueAlpha = opaqueAlpha;
    local.AllocationBytes = allocBytes;
    local.SourceKey = sourceKey;
    local.SourceVersion = sourceTarget.Version;
    local.Meta.Identity = identity;
    local.Meta.Namespace = transfer.RenderTargetNamespace;
    local.Meta.CompletionId = transfer.CompletionId;
    local.Meta.AfterDrawSubmissionId = transfer.AfterDrawSubmissionId;
    local.Meta.DestinationAddress = transfer.OutputPhysicalAddress;
    local.Meta.SourceAddress = sourceKey.ColorAddress;
    local.Meta.SourceWidth = sourceKey.Width;
    local.Meta.SourceHeight = sourceKey.Height;
    local.Meta.SourceFormat = sourceKey.ColorFormat;
    local.Meta.ImageWidth = allocImgW;
    local.Meta.ImageHeight = allocImgH;
    if (potPlan.Enabled) {
        local.Meta.ContentImageWidth = contentW;
        local.Meta.ContentImageHeight = contentH;
        local.Meta.PaddedTextureWidth = potPlan.PaddedTextureWidth;
        local.Meta.PaddedTextureHeight = potPlan.PaddedTextureHeight;
    }
    local.Meta.Unprocessed3d = sourceTarget.Saw3dDrawSinceClear && !sourceTarget.FxaaAppliedSinceClear;
    local.Meta.CapturedFrame = mFrame;
    local.Meta.LastUsedFrame = mFrame;
    local.Meta.Spans = std::move(plan.Spans);

    auto& stored = mCopySurfaces.emplace(identity, std::move(local)).first->second;
    dkImageViewDefaults(&stored.View, &stored.Image);

    DkCmdBuf cmd = mDevice->Cmd();
    uint32_t padRight = 0U;
    uint32_t padBottom = 0U;
    if (potPlan.Enabled) {
        constexpr uint32_t kPadNativeTexels = 8U;
        const uint32_t padTexelsX = std::max<uint32_t>(
            kPadNativeTexels,
            (kPadNativeTexels * allocImgW + potPlan.PaddedTextureWidth - 1U) / potPlan.PaddedTextureWidth);
        const uint32_t padTexelsY = std::max<uint32_t>(
            kPadNativeTexels,
            (kPadNativeTexels * allocImgH + potPlan.PaddedTextureHeight - 1U) / potPlan.PaddedTextureHeight);
        padRight = allocImgW > contentW ? std::min<uint32_t>(padTexelsX, allocImgW - contentW) : 0U;
        padBottom = allocImgH > contentH ? std::min<uint32_t>(padTexelsY, allocImgH - contentH) : 0U;
        const uint32_t writeMaxX = contentW + padRight;
        const uint32_t writeMaxY = contentH + padBottom;
        const bool canSkipClear = CanSkipPooledDerivedCopyClear(
            reusedMeta, opaqueAlpha, true, 0U, 0U, writeMaxX, writeMaxY);
        if (!canSkipClear) {
            if (targetRebound != nullptr) {
                *targetRebound = true;
            }
            BindTargetMsaaState(cmd, 1U);
            const DkImageView* colors[] = {&stored.View};
            dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
            const DkScissor scissor = {0U, 0U, allocImgW, allocImgH};
            dkCmdBufSetScissors(cmd, 0, &scissor, 1);
            dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, carriesAlpha ? 0.0F : 1.0F);
            dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
            mDevice->ClearRenderTargetDirty();
            mDevice->ClearCompressedTargetDirty();
        } else if (ShouldEmit2dBlitPreBarrier(sourceTarget.HwCompressed, mBlitBarrier)) {
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
            mDevice->ClearRenderTargetDirty();
            mDevice->ClearCompressedTargetDirty();
        }
        stored.CleanBackground = true;
        stored.CleanBackgroundOpaqueAlpha = opaqueAlpha;
        stored.WrittenMinX = 0U;
        stored.WrittenMinY = 0U;
        stored.WrittenMaxX = writeMaxX;
        stored.WrittenMaxY = writeMaxY;
    } else if (ShouldEmit2dBlitPreBarrier(sourceTarget.HwCompressed, mBlitBarrier)) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();
    }
    const DkImageRect srcRect = {0U, 0U, 0U, contentW, contentH, 1U};
    const DkImageRect dstRect = {0U, 0U, 0U, contentW, contentH, 1U};
    dkCmdBufBlitImage(cmd, &sourceTarget.ColorView, &srcRect, &stored.View, &dstRect,
                      DkBlitFlag_FlipY | DkBlitFlag_FilterNearest, 0);
    if (potPlan.Enabled) {
        if (padRight > 0U) {
            const DkImageRect sR = {contentW - 1U, 0U, 0U, 1U, contentH, 1U};
            const DkImageRect dR = {contentW, 0U, 0U, padRight, contentH, 1U};
            dkCmdBufBlitImage(cmd, &sourceTarget.ColorView, &sR, &stored.View, &dR,
                              DkBlitFlag_FlipY | DkBlitFlag_FilterNearest, 0);
        }
        if (padBottom > 0U) {
            const DkImageRect sB = {0U, 0U, 0U, contentW, 1U, 1U};
            const DkImageRect dB = {0U, contentH, 0U, contentW, padBottom, 1U};
            dkCmdBufBlitImage(cmd, &sourceTarget.ColorView, &sB, &stored.View, &dB,
                              DkBlitFlag_FilterNearest, 0);
        }
        if (padRight > 0U && padBottom > 0U) {
            const DkImageRect sRB = {contentW - 1U, 0U, 0U, 1U, 1U, 1U};
            const DkImageRect dRB = {contentW, contentH, 0U, padRight, padBottom, 1U};
            dkCmdBufBlitImage(cmd, &sourceTarget.ColorView, &sRB, &stored.View, &dRB,
                              DkBlitFlag_FilterNearest, 0);
        }
    }

    // If the raw TextureCopy writes into an existing compatible render target,
    // update that GPU attachment in-place from the immutable snapshot so
    // subsequent draws or transfers see the copied image (including self-copies).
    const bool hasDestinationUpdates =
        !plan.DestinationUpdates.empty() && !targets.DestinationUpdates.empty();
    if (hasDestinationUpdates) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();
    } else {
        const PicaPostFxBarrierPlan post = PlanPicaPostFxBarrier(mResources->TakeDescriptorWritten(), false);
        if (post.EmitPreWfi) {
            dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
        }
        dkCmdBufBarrier(cmd, static_cast<DkBarrier>(post.Mode), post.Flags);
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();
    }
    for (size_t i = 0U; i < plan.DestinationUpdates.size() && i < targets.DestinationUpdates.size(); ++i) {
        const PicaColorTargetKey* dstKey = targets.DestinationUpdates[i].first;
        PicaTarget* dstTarget = targets.DestinationUpdates[i].second;
        if (dstKey == nullptr || dstTarget == nullptr || dstTarget->Extent.Width == 0U ||
            dstTarget->Extent.Height == 0U || dstTarget->Memory == nullptr) {
            continue;
        }
        for (const auto& region : plan.DestinationUpdates[i].Regions) {
            const auto rect = PicaRawCopy::ScaleCopyRegionToRenderTarget(
                region, stored.Meta, dstKey->Width, dstKey->Height, dstTarget->Extent.Width,
                dstTarget->Extent.Height);
            if (rect.SourceX1 <= rect.SourceX0 || rect.SourceY1 <= rect.SourceY0 ||
                rect.DestinationX1 <= rect.DestinationX0 || rect.DestinationY1 <= rect.DestinationY0) {
                continue;
            }
            const DkImageRect uSrcRect = {rect.SourceX0, rect.SourceY0, 0U, rect.SourceX1 - rect.SourceX0,
                                          rect.SourceY1 - rect.SourceY0, 1U};
            const DkImageRect uDstRect = {rect.DestinationX0, rect.DestinationY0, 0U,
                                          rect.DestinationX1 - rect.DestinationX0,
                                          rect.DestinationY1 - rect.DestinationY0, 1U};
            dkCmdBufBlitImage(cmd, &stored.View, &uSrcRect, &dstTarget->ColorView, &uDstRect,
                              DkBlitFlag_FlipY | DkBlitFlag_FilterNearest, 0);
        }
        dstTarget->LastUsedFrame = mFrame;
        dstTarget->FxaaAppliedSinceClear = false;
        dstTarget->MsaaActive = false;
        dstTarget->MsaaPendingActivation = false;
        dstTarget->MsaaColorDirty = false;
        dstTarget->MsaaPendingColorClear = false;
        dstTarget->Pending1xColorClear = false;
        dstTarget->MsaaHas1xBackdrop = false;
        dstTarget->MsaaDrawnBoundsValid = false;
        dstTarget->RawCopy1xPending = true;
        BumpTargetWrite(*dstTarget);
    }
    if (hasDestinationUpdates) {
        const PicaPostFxBarrierPlan post = PlanPicaPostFxBarrier(mResources->TakeDescriptorWritten(), false);
        if (post.EmitPreWfi) {
            dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
        }
        dkCmdBufBarrier(cmd, static_cast<DkBarrier>(post.Mode), post.Flags);
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();
    }
    // Retire stale or layout-incompatible targets overwritten by this raw copy
    // (for example an earlier offscreen RTT whose VRAM/FCRAM address was reused).
    if (!targets.RetiredTargets.empty()) {
        InvalidateTargetL1();
        for (const auto& [retiredKey, _] : targets.RetiredTargets) {
            if (const auto it = mTargets.find(retiredKey); it != mTargets.end()) {
                (void)RetireTarget(it->second);
                mTargets.erase(it);
                ++mStats.TargetsEvicted;
            }
            if (const auto snap = mDirectRttSnapshots.find(retiredKey); snap != mDirectRttSnapshots.end()) {
                if (snap->second.Allocation.Valid()) {
                    mRetired.push_back({snap->second.Allocation, snap->second.ImageSlot, mFrame});
                }
                mDirectRttSnapshots.erase(snap);
            }
        }
        RebuildColorAddressFilter();
    }
    mDevice->Checkpoint("rawcopy", stored.Meta.ImageWidth, stored.Meta.ImageHeight);

    RegisterCopyProducer({transfer.RenderTargetNamespace, transfer.CompletionId, transfer.AfterDrawSubmissionId},
                         identity);
    mHandledRawCopies.insert_or_assign({transfer.RenderTargetNamespace, transfer.OutputPhysicalAddress},
                                       std::pair{transfer.CompletionId, transfer.MaterializeGuest});
    ++mStats.RawCopiesCaptured;
    if (mStats.RawCopiesCaptured <= 8U || !targets.DestinationUpdates.empty() || !targets.RetiredTargets.empty()) {
        static uint32_t aliasLogs = 0U;
        if (mStats.RawCopiesCaptured <= 8U || aliasLogs++ < 8U) {
            Log("targets: raw copy %llu (%ux%u, native %ux%u, ns %llu, %08x -> %08x, dst_updates=%zu, retired=%zu)",
                static_cast<unsigned long long>(transfer.CompletionId), stored.Meta.ImageWidth, stored.Meta.ImageHeight,
                sourceKey.Width, sourceKey.Height, static_cast<unsigned long long>(transfer.RenderTargetNamespace),
                transfer.InputPhysicalAddress, transfer.OutputPhysicalAddress, targets.DestinationUpdates.size(),
                targets.RetiredTargets.size());
        }
    }
    return true;
}

void PicaTargets::RegisterCopyProducer(const PicaRawCopy::ProducerKey& producerKey, uint64_t identity) {
    if (const auto existing = mCopyProducers.find(producerKey);
        existing != mCopyProducers.end() && existing->second != identity) {
        const uint64_t oldIdentity = existing->second;
        mCopyProducers[producerKey] = identity;
        bool stillReferenced = false;
        for (const auto& [k, v] : mCopyProducers) {
            (void)k;
            if (v == oldIdentity) {
                stillReferenced = true;
                break;
            }
        }
        if (!stillReferenced) {
            RetireCopySurface(oldIdentity);
        }
    } else {
        mCopyProducers[producerKey] = identity;
    }
}

bool PicaTargets::CaptureCopyDisplayTransfer(const GfxNativePicaDisplayTransferView& transfer, bool* targetRebound,
                                             std::string* error) {
    const auto fail = [&](const std::string& message) {
        (void)mStats.RecordCopyRejection();
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    PicaRawCopy::CopyDisplayTransferPlan plan;
    std::string why;
    if (!PicaRawCopy::PlanCopyDisplayTransfer(transfer, plan, &why)) {
        return fail(why);
    }
    PicaRawCopy::CopyConsumerResolution resolution;
    uint64_t resolvedNamespace = transfer.RenderTargetNamespace;
    if (!PicaRawCopy::ResolveCopyConsumerWithNamespaceFallback(
            plan.Source, transfer.RenderTargetNamespace, 1U, mCopyProducers, mCopySurfaces, resolution,
            resolvedNamespace, &why)) {
        return fail("copy display transfer source: " + why);
    }
    const bool isDownsample = (plan.HorizontalShift > 0U || plan.VerticalShift > 0U);
    const bool directFromProducer =
        !resolution.DirectBind && resolution.Groups.size() == 1U &&
        mCopySurfaces.find(resolution.Groups.front().SurfaceIdentity) != mCopySurfaces.end() &&
        (isDownsample || resolution.CoversDeclaredLayout);
    const DkImageView* sourceView = nullptr;
    uint32_t sourceImageWidth = 0U;
    uint32_t sourceImageHeight = 0U;
    if (!directFromProducer) {
        // Builds (or reuses) the derived source picture, edge-padded like a
        // sampled bloom source; a direct bind reuses the producer surface itself.
        if (ResolveCopyTexture(plan.Source, resolvedNamespace, targetRebound) == 0U) {
            return fail("copy display transfer source image");
        }
        if (resolution.DirectBind) {
            const auto hit = mCopySurfaces.find(resolution.DirectSurfaceIdentity);
            if (hit == mCopySurfaces.end()) {
                return fail("copy display transfer lost its direct source");
            }
            sourceView = &hit->second.View;
            sourceImageWidth = hit->second.Meta.ImageWidth;
            sourceImageHeight = hit->second.Meta.ImageHeight;
        } else {
            const auto hit = mDerivedCopies.find(resolution.ReferenceIdentity);
            if (hit == mDerivedCopies.end()) {
                return fail("copy display transfer lost its derived source");
            }
            sourceView = &hit->second.View;
            sourceImageWidth = resolution.ImageWidth;
            sourceImageHeight = resolution.ImageHeight;
        }
    } else {
        auto& producer = mCopySurfaces.at(resolution.Groups.front().SurfaceIdentity);
        producer.Meta.LastUsedFrame = mFrame;
        sourceImageWidth = resolution.ImageWidth;
        sourceImageHeight = resolution.ImageHeight;
    }
    // Cap 2:1 box-filter downsample chains (bloom mips) to native PICA
    // output dimensions so 256x512 -> 128x256 -> 64x128 -> 32x64 stays
    // 1x instead of allocating upscaled multi-megapixel surfaces every frame.
    const uint32_t scaledWidth = std::max<uint32_t>(1U, sourceImageWidth >> plan.HorizontalShift);
    const uint32_t scaledHeight = std::max<uint32_t>(1U, sourceImageHeight >> plan.VerticalShift);
    const uint32_t imageWidth = isDownsample
                                    ? std::min(scaledWidth, std::max<uint32_t>(1U, plan.OutputWidth))
                                    : scaledWidth;
    const uint32_t imageHeight = isDownsample
                                     ? std::min(scaledHeight, std::max<uint32_t>(1U, plan.OutputHeight))
                                     : scaledHeight;

    const bool opaqueAlpha = !PicaRawCopy::FramebufferFormatCarriesAlpha(plan.FramebufferFormat);
    PicaResources::ImageSlabBlock alloc;
    DkImage image{};
    uint32_t slot = PicaResources::kMaxImages;
    uint32_t allocBytes = 0U;
    PicaCopyImagePoolMeta reusedMeta{};
    if (!AcquireCopyImage(imageWidth, imageHeight, opaqueAlpha, "copy transfer",
                          alloc, image, slot, allocBytes,
                          (directFromProducer && !resolution.CoversDeclaredLayout) ? &reusedMeta : nullptr)) {
        if (error != nullptr) {
            *error = "deko3d copy transfer memory";
        }
        return false;
    }
    const uint64_t identity = mNextCopyIdentity++;
    PicaCopySurface local;
    local.Allocation = alloc;
    local.Image = image;
    local.ImageSlot = slot;
    local.OpaqueAlpha = opaqueAlpha;
    local.AllocationBytes = allocBytes;
    local.Meta.Identity = identity;
    local.Meta.Namespace = transfer.RenderTargetNamespace;
    local.Meta.CompletionId = transfer.CompletionId;
    local.Meta.AfterDrawSubmissionId = transfer.AfterDrawSubmissionId;
    local.Meta.DestinationAddress = transfer.OutputPhysicalAddress;
    local.Meta.SourceAddress = transfer.OutputPhysicalAddress;
    local.Meta.SourceWidth = plan.OutputWidth;
    local.Meta.SourceHeight = plan.OutputHeight;
    local.Meta.SourceFormat = plan.FramebufferFormat;
    local.Meta.ImageWidth = imageWidth;
    local.Meta.ImageHeight = imageHeight;
    local.Meta.CapturedFrame = mFrame;
    local.Meta.LastUsedFrame = mFrame;
    local.Meta.Spans.push_back(plan.OutputSpan);
    local.Meta.Unprocessed3d = PicaRawCopy::CopyResolutionCarriesUnprocessed3d(resolution, mCopySurfaces);
    local.Meta.OutputLinear = plan.OutputLinear;
    auto& stored = mCopySurfaces.emplace(identity, std::move(local)).first->second;
    dkImageViewDefaults(&stored.View, &stored.Image);

    // The 2:1 linear blit samples each output texel between a 2x2 (or 2x1)
    // source quad, i.e. the PICA box filter. For single-producer downsamples
    // inside a padded PoT source, blit directly from the producer into the
    // compact native-resolution target without materializing an upscaled
    // intermediate derived copy.
    DkCmdBuf cmd = mDevice->Cmd();
    if (directFromProducer) {
        const auto& group = resolution.Groups.front();
        const auto& producer = mCopySurfaces.at(group.SurfaceIdentity);
        bool singleSolidRegion = false;
        uint32_t writeMinX = imageWidth;
        uint32_t writeMinY = imageHeight;
        uint32_t writeMaxX = 0U;
        uint32_t writeMaxY = 0U;
        if (!resolution.CoversDeclaredLayout && group.Regions.size() == 1U) {
            const auto rect = PicaRawCopy::ScaleCopyRegion(group.Regions.front(), producer.Meta, plan.Source.Width,
                                                           plan.Source.Height, imageWidth, imageHeight);
            if (rect.SourceX1 > rect.SourceX0 && rect.SourceY1 > rect.SourceY0 &&
                rect.DestinationX1 > rect.DestinationX0 && rect.DestinationY1 > rect.DestinationY0) {
                const uint32_t padL = std::min<uint32_t>(4U, rect.DestinationX0);
                const uint32_t padR = (rect.DestinationX1 < imageWidth)
                                          ? std::min<uint32_t>(4U, imageWidth - rect.DestinationX1)
                                          : 0U;
                const uint32_t padT = std::min<uint32_t>(4U, rect.DestinationY0);
                const uint32_t padB = (rect.DestinationY1 < imageHeight)
                                          ? std::min<uint32_t>(4U, imageHeight - rect.DestinationY1)
                                          : 0U;
                singleSolidRegion = true;
                writeMinX = rect.DestinationX0 - padL;
                writeMinY = rect.DestinationY0 - padT;
                writeMaxX = rect.DestinationX1 + padR;
                writeMaxY = rect.DestinationY1 + padB;
            }
        }
        if (!resolution.CoversDeclaredLayout) {
            const bool canSkipClear = CanSkipPooledDerivedCopyClear(
                reusedMeta, opaqueAlpha, singleSolidRegion, writeMinX, writeMinY, writeMaxX, writeMaxY);
            if (!canSkipClear) {
                if (targetRebound != nullptr) {
                    *targetRebound = true;
                }
                BindTargetMsaaState(cmd, 1U);
                const DkImageView* colors[] = {&stored.View};
                dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
                const DkScissor scissor = {0U, 0U, imageWidth, imageHeight};
                dkCmdBufSetScissors(cmd, 0, &scissor, 1);
                dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F,
                                        PicaRawCopy::FramebufferFormatCarriesAlpha(plan.FramebufferFormat) ? 0.0F : 1.0F);
                dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
                dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
                mDevice->ClearRenderTargetDirty();
                mDevice->ClearCompressedTargetDirty();
            }
            if (singleSolidRegion) {
                stored.CleanBackground = true;
                stored.CleanBackgroundOpaqueAlpha = opaqueAlpha;
                stored.WrittenMinX = writeMinX;
                stored.WrittenMinY = writeMinY;
                stored.WrittenMaxX = writeMaxX;
                stored.WrittenMaxY = writeMaxY;
            }
        }
        const uint32_t blitFlags = plan.Linear ? DkBlitFlag_FilterLinear : DkBlitFlag_FilterNearest;
        for (const auto& region : group.Regions) {
            const auto rect = PicaRawCopy::ScaleCopyRegion(region, producer.Meta, plan.Source.Width,
                                                           plan.Source.Height, imageWidth, imageHeight);
            if (rect.SourceX1 <= rect.SourceX0 || rect.SourceY1 <= rect.SourceY0 ||
                rect.DestinationX1 <= rect.DestinationX0 || rect.DestinationY1 <= rect.DestinationY0) {
                continue;
            }
            const DkImageRect srcR = {rect.SourceX0, rect.SourceY0, 0U,
                                      rect.SourceX1 - rect.SourceX0, rect.SourceY1 - rect.SourceY0, 1U};
            const DkImageRect dstR = {rect.DestinationX0, rect.DestinationY0, 0U,
                                      rect.DestinationX1 - rect.DestinationX0,
                                      rect.DestinationY1 - rect.DestinationY0, 1U};
            dkCmdBufBlitImage(cmd, &producer.View, &srcR, &stored.View, &dstR, blitFlags, 0);
            const uint32_t padL = std::min<uint32_t>(4U, rect.DestinationX0);
            const uint32_t padR = (rect.DestinationX1 < imageWidth)
                                      ? std::min<uint32_t>(4U, imageWidth - rect.DestinationX1)
                                      : 0U;
            const uint32_t padT = std::min<uint32_t>(4U, rect.DestinationY0);
            const uint32_t padB = (rect.DestinationY1 < imageHeight)
                                      ? std::min<uint32_t>(4U, imageHeight - rect.DestinationY1)
                                      : 0U;
            if (padL > 0U) {
                const DkImageRect sL = {rect.SourceX0, rect.SourceY0, 0U, 1U,
                                        rect.SourceY1 - rect.SourceY0, 1U};
                const DkImageRect dL = {rect.DestinationX0 - padL, rect.DestinationY0, 0U, padL,
                                        rect.DestinationY1 - rect.DestinationY0, 1U};
                dkCmdBufBlitImage(cmd, &producer.View, &sL, &stored.View, &dL, DkBlitFlag_FilterNearest, 0);
            }
            if (padR > 0U) {
                const DkImageRect sR = {rect.SourceX1 - 1U, rect.SourceY0, 0U, 1U,
                                        rect.SourceY1 - rect.SourceY0, 1U};
                const DkImageRect dR = {rect.DestinationX1, rect.DestinationY0, 0U, padR,
                                        rect.DestinationY1 - rect.DestinationY0, 1U};
                dkCmdBufBlitImage(cmd, &producer.View, &sR, &stored.View, &dR, DkBlitFlag_FilterNearest, 0);
            }
            if (padT > 0U) {
                const DkImageRect sT = {rect.SourceX0, rect.SourceY0, 0U,
                                        rect.SourceX1 - rect.SourceX0, 1U, 1U};
                const DkImageRect dT = {rect.DestinationX0, rect.DestinationY0 - padT, 0U,
                                        rect.DestinationX1 - rect.DestinationX0, padT, 1U};
                dkCmdBufBlitImage(cmd, &producer.View, &sT, &stored.View, &dT, DkBlitFlag_FilterNearest, 0);
            }
            if (padB > 0U) {
                const DkImageRect sB = {rect.SourceX0, rect.SourceY1 - 1U, 0U,
                                        rect.SourceX1 - rect.SourceX0, 1U, 1U};
                const DkImageRect dB = {rect.DestinationX0, rect.DestinationY1, 0U,
                                        rect.DestinationX1 - rect.DestinationX0, padB, 1U};
                dkCmdBufBlitImage(cmd, &producer.View, &sB, &stored.View, &dB, DkBlitFlag_FilterNearest, 0);
            }
            if (padR > 0U && padB > 0U) {
                const DkImageRect sRB = {rect.SourceX1 - 1U, rect.SourceY1 - 1U, 0U, 1U, 1U, 1U};
                const DkImageRect dRB = {rect.DestinationX1, rect.DestinationY1, 0U, padR, padB, 1U};
                dkCmdBufBlitImage(cmd, &producer.View, &sRB, &stored.View, &dRB, DkBlitFlag_FilterNearest, 0);
            }
        }
    } else {
        dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();
        const DkImageRect srcRect = {0U, 0U, 0U, sourceImageWidth, sourceImageHeight, 1U};
        const DkImageRect dstRect = {0U, 0U, 0U, imageWidth, imageHeight, 1U};
        dkCmdBufBlitImage(cmd, sourceView, &srcRect, &stored.View, &dstRect,
                          plan.Linear ? DkBlitFlag_FilterLinear : DkBlitFlag_FilterNearest, 0);
    }
    const PicaPostFxBarrierPlan postCopyTransfer = PlanPicaPostFxBarrier(mResources->TakeDescriptorWritten(), false);
    if (postCopyTransfer.EmitPreWfi) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
    }
    dkCmdBufBarrier(cmd, static_cast<DkBarrier>(postCopyTransfer.Mode), postCopyTransfer.Flags);
    mDevice->ClearRenderTargetDirty();
    mDevice->ClearCompressedTargetDirty();
    mDevice->Checkpoint("copytransfer", imageWidth, imageHeight);

    RegisterCopyProducer({transfer.RenderTargetNamespace, transfer.CompletionId, transfer.AfterDrawSubmissionId},
                         identity);
    mHandledRawCopies.insert_or_assign({transfer.RenderTargetNamespace, transfer.OutputPhysicalAddress},
                                       std::pair{transfer.CompletionId, transfer.MaterializeGuest});
    ++mStats.RawCopiesCaptured;
    static uint32_t logs = 0U;
    if (logs++ < 4U) {
        Log("targets: copy transfer %llu (%08x %ux%u -> %08x %ux%u, image %ux%u -> %ux%u, %s)",
            static_cast<unsigned long long>(transfer.CompletionId), transfer.InputPhysicalAddress,
            static_cast<unsigned>(plan.Source.Width), static_cast<unsigned>(plan.Source.Height),
            transfer.OutputPhysicalAddress, static_cast<unsigned>(plan.OutputWidth),
            static_cast<unsigned>(plan.OutputHeight), sourceImageWidth, sourceImageHeight, imageWidth, imageHeight,
            resolution.DirectBind ? "direct" : "derived");
    }
    return true;
}

bool PicaTargets::CheckHandledDirectTargetCopy(const GfxNativePicaDisplayTransferView& transfer,
                                               bool& needsGuestComplete) {
    needsGuestComplete = false;
    const PicaRawCopy::ProducerKey producerKey{
        transfer.RenderTargetNamespace,
        transfer.CompletionId,
        transfer.AfterDrawSubmissionId,
    };
    const auto previous = mHandledRawCopies.find({transfer.RenderTargetNamespace, transfer.OutputPhysicalAddress});
    const auto existingProducer = mCopyProducers.find(producerKey);
    if (previous == mHandledRawCopies.end() || previous->second.first != transfer.CompletionId ||
        existingProducer == mCopyProducers.end()) {
        return false;
    }
    const auto hit = mCopySurfaces.find(existingProducer->second);
    const bool surfaceFound = hit != mCopySurfaces.end();
    const auto liveSrc = surfaceFound ? mTargets.find(hit->second.SourceKey) : mTargets.end();
    if (!ShouldSkipRawCopyForSourceVersion(
            surfaceFound, liveSrc != mTargets.end(),
            liveSrc != mTargets.end() ? liveSrc->second.Version : 0U,
            surfaceFound ? hit->second.SourceVersion : 0U)) {
        return false;
    }
    hit->second.Meta.LastUsedFrame = mFrame;
    if (transfer.MaterializeGuest && !previous->second.second) {
        needsGuestComplete = true;
        previous->second.second = true;
    }
    return true;
}

bool PicaTargets::CaptureDirectTargetCopyDisplayTransfer(
    const GfxNativePicaDisplayTransferView& transfer, const PicaColorTargetKey& sourceKey, PicaTarget& sourceTarget,
    const PicaRawCopy::DirectTargetCopyDisplayTransferPlan& plan, bool* targetRebound, std::string* error,
    const DirectCopyMsaaShader* msaaShader) {
    if (targetRebound != nullptr) {
        *targetRebound = false;
    }
    if (sourceTarget.Extent.Width == 0U || sourceTarget.Extent.Height == 0U || sourceTarget.Memory == nullptr) {
        if (error != nullptr) {
            *error = "direct target copy source target has no image";
        }
        return false;
    }
    sourceTarget.LastUsedFrame = mFrame;
    const uint32_t srcExtentW = sourceTarget.Extent.Width;
    const uint32_t srcExtentH = sourceTarget.Extent.Height;
    uint32_t srcX = 0U;
    uint32_t srcY = 0U;
    uint32_t srcW = srcExtentW;
    uint32_t srcH = srcExtentH;
    if (plan.InputWidth != sourceKey.Width || plan.InputHeight != sourceKey.Height) {
        const uint32_t copyNativeW = std::min<uint32_t>(plan.InputWidth, sourceKey.Width);
        const uint32_t copyNativeH = std::min<uint32_t>(plan.InputHeight, sourceKey.Height);
        srcW = std::clamp<uint32_t>(
            static_cast<uint32_t>((uint64_t{copyNativeW} * srcExtentW + sourceKey.Width / 2U) / sourceKey.Width),
            1U, srcExtentW);
        srcH = std::clamp<uint32_t>(
            static_cast<uint32_t>((uint64_t{copyNativeH} * srcExtentH + sourceKey.Height / 2U) / sourceKey.Height),
            1U, srcExtentH);
        srcY = srcExtentH - srcH;
    }

    const PicaRawCopy::RawCopyPoTPaddingPlan layout =
        PicaRawCopy::PlanDirectTargetCopyImageLayout(plan, srcW, srcH);
    const uint32_t contentW = layout.ContentImageWidth;
    const uint32_t contentH = layout.ContentImageHeight;
    const uint32_t allocImgW = layout.PaddedImageWidth;
    const uint32_t allocImgH = layout.PaddedImageHeight;
    if (contentW == 0U || contentH == 0U || allocImgW == 0U || allocImgH == 0U) {
        if (error != nullptr) {
            *error = "direct target copy image layout has zero extent";
        }
        return false;
    }

    const bool carriesAlpha = PicaRawCopy::FramebufferFormatCarriesAlpha(plan.FramebufferFormat);
    const bool opaqueAlpha = !carriesAlpha;
    PicaResources::ImageSlabBlock alloc;
    DkImage image{};
    uint32_t slot = PicaResources::kMaxImages;
    uint32_t allocBytes = 0U;
    PicaCopyImagePoolMeta reusedMeta{};
    if (!AcquireCopyImage(allocImgW, allocImgH, opaqueAlpha, "direct target copy",
                          alloc, image, slot, allocBytes, layout.Enabled ? &reusedMeta : nullptr)) {
        if (error != nullptr) {
            *error = "deko3d direct target copy memory";
        }
        return false;
    }

    const uint64_t identity = mNextCopyIdentity++;
    PicaCopySurface local;
    local.Allocation = alloc;
    local.Image = image;
    local.ImageSlot = slot;
    local.OpaqueAlpha = opaqueAlpha;
    local.AllocationBytes = allocBytes;
    local.SourceKey = sourceKey;
    local.SourceVersion = sourceTarget.Version;
    local.Meta.Identity = identity;
    local.Meta.Namespace = transfer.RenderTargetNamespace;
    local.Meta.CompletionId = transfer.CompletionId;
    local.Meta.AfterDrawSubmissionId = transfer.AfterDrawSubmissionId;
    local.Meta.DestinationAddress = transfer.OutputPhysicalAddress;
    local.Meta.SourceAddress = transfer.OutputPhysicalAddress;
    local.Meta.SourceWidth = plan.OutputWidth;
    local.Meta.SourceHeight = plan.OutputHeight;
    local.Meta.SourceFormat = plan.FramebufferFormat;
    local.Meta.ImageWidth = allocImgW;
    local.Meta.ImageHeight = allocImgH;
    if (layout.Enabled) {
        local.Meta.ContentImageWidth = contentW;
        local.Meta.ContentImageHeight = contentH;
        local.Meta.PaddedTextureWidth = layout.PaddedTextureWidth;
        local.Meta.PaddedTextureHeight = layout.PaddedTextureHeight;
    }
    local.Meta.CapturedFrame = mFrame;
    local.Meta.LastUsedFrame = mFrame;
    local.Meta.Spans.push_back(plan.OutputSpan);
    local.Meta.Unprocessed3d = sourceTarget.Saw3dDrawSinceClear && !sourceTarget.FxaaAppliedSinceClear;
    local.Meta.OutputLinear = false;
    local.Meta.DirectTargetCopy = true;

    auto& stored = mCopySurfaces.emplace(identity, std::move(local)).first->second;
    dkImageViewDefaults(&stored.View, &stored.Image);

    const bool useMsaaShader =
        msaaShader != nullptr && msaaShader->Vertex != nullptr && msaaShader->Fragment != nullptr &&
        msaaShader->MsaaImageSlot < PicaResources::kMaxImages && sourceTarget.MsaaMemory != nullptr &&
        sourceTarget.MsaaSamples > 1U;
    StreamSpan msaaUbo{};
    if (useMsaaShader) {
        msaaUbo = mDevice->Stream(DK_UNIFORM_BUF_ALIGNMENT, DK_UNIFORM_BUF_ALIGNMENT);
        if (msaaUbo.Cpu == nullptr) {
            if (error != nullptr) {
                *error = "deko3d direct target copy msaa ubo stream";
            }
            return false;
        }
        const PicaDirectCopyMsaaParams msaaParams = BuildPicaDirectCopyMsaaParams(
            srcX, srcY, srcW, srcH, contentW, contentH, plan.FlipVertically, plan.Linear, opaqueAlpha);
        std::memcpy(msaaUbo.Cpu, &msaaParams, sizeof(msaaParams));
    }

    DkCmdBuf cmd = mDevice->Cmd();
    uint32_t padBottom = 0U;
    bool needClear = false;
    if (layout.Enabled) {
        constexpr uint32_t kPadNativeTexels = 8U;
        const uint32_t padTexelsY = std::max<uint32_t>(
            kPadNativeTexels,
            (kPadNativeTexels * allocImgH + layout.PaddedTextureHeight - 1U) / layout.PaddedTextureHeight);
        padBottom = allocImgH > contentH ? std::min<uint32_t>(padTexelsY, allocImgH - contentH) : 0U;
        const uint32_t writeMaxY = contentH + padBottom;
        needClear = !CanSkipPooledDerivedCopyClear(
            reusedMeta, opaqueAlpha, true, 0U, 0U, contentW, writeMaxY);
        stored.CleanBackground = true;
        stored.CleanBackgroundOpaqueAlpha = opaqueAlpha;
        stored.WrittenMinX = 0U;
        stored.WrittenMinY = 0U;
        stored.WrittenMaxX = contentW;
        stored.WrittenMaxY = writeMaxY;
    }

    if (useMsaaShader) {
        if (targetRebound != nullptr) {
            *targetRebound = true;
        }
        const PicaPostFxBarrierPlan prePass =
            PlanPicaPostFxBarrier(mResources->TakeDescriptorWritten(), msaaShader->CodeWritten);
        if (prePass.EmitPreWfi) {
            dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
        }
        dkCmdBufBarrier(cmd, static_cast<DkBarrier>(prePass.Mode), prePass.Flags);
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();

        BindTargetMsaaState(cmd, 1U);
        const DkImageView* colors[] = {&stored.View};
        dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
        if (needClear) {
            const DkScissor clearScissor = {0U, 0U, allocImgW, allocImgH};
            dkCmdBufSetScissors(cmd, 0, &clearScissor, 1);
            dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, carriesAlpha ? 0.0F : 1.0F);
        }
        const uint32_t drawH = contentH + padBottom;
        const DkScissor drawScissor = {0U, 0U, contentW, drawH};
        dkCmdBufSetScissors(cmd, 0, &drawScissor, 1);
        const DkViewport drawViewport = {0.0F, 0.0F, static_cast<float>(contentW), static_cast<float>(drawH), 0.0F,
                                         1.0F};
        dkCmdBufSetViewports(cmd, 0, &drawViewport, 1);
        DkRasterizerState rasterizer;
        dkRasterizerStateDefaults(&rasterizer);
        rasterizer.cullMode = DkFace_None;
        dkCmdBufBindRasterizerState(cmd, &rasterizer);
        DkDepthStencilState depthStencil;
        dkDepthStencilStateDefaults(&depthStencil);
        depthStencil.depthTestEnable = 0;
        depthStencil.depthWriteEnable = 0;
        depthStencil.stencilTestEnable = 0;
        dkCmdBufBindDepthStencilState(cmd, &depthStencil);
        DkColorState colorState;
        dkColorStateDefaults(&colorState);
        dkCmdBufBindColorState(cmd, &colorState);
        DkColorWriteState writeState;
        dkColorWriteStateDefaults(&writeState);
        dkCmdBufBindColorWriteState(cmd, &writeState);
        dkCmdBufBindVtxAttribState(cmd, nullptr, 0);
        dkCmdBufBindVtxBufferState(cmd, nullptr, 0);
        const DkShader* shaders[] = {msaaShader->Vertex, msaaShader->Fragment};
        dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
        dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 0, msaaUbo.Gpu, DK_UNIFORM_BUF_ALIGNMENT);
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 0,
                            dkMakeTextureHandle(msaaShader->MsaaImageSlot, msaaShader->NearestSampler));
        dkCmdBufDraw(cmd, DkPrimitive_Triangles, 3, 1, 0, 0);
        dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
    } else {
        if (needClear) {
            if (targetRebound != nullptr) {
                *targetRebound = true;
            }
            BindTargetMsaaState(cmd, 1U);
            const DkImageView* colors[] = {&stored.View};
            dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
            const DkScissor scissor = {0U, 0U, allocImgW, allocImgH};
            dkCmdBufSetScissors(cmd, 0, &scissor, 1);
            dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, carriesAlpha ? 0.0F : 1.0F);
            dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
            mDevice->ClearRenderTargetDirty();
            mDevice->ClearCompressedTargetDirty();
        } else if (ShouldEmit2dBlitPreBarrier(sourceTarget.HwCompressed, mBlitBarrier)) {
            dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
            mDevice->ClearRenderTargetDirty();
            mDevice->ClearCompressedTargetDirty();
        }

        const uint32_t filterFlag = plan.Linear ? DkBlitFlag_FilterLinear : DkBlitFlag_FilterNearest;
        const uint32_t flipFlag = plan.FlipVertically ? 0U : DkBlitFlag_FlipY;
        const DkImageRect srcRect = {srcX, srcY, 0U, srcW, srcH, 1U};
        const DkImageRect dstRect = {0U, 0U, 0U, contentW, contentH, 1U};
        dkCmdBufBlitImage(cmd, &sourceTarget.ColorView, &srcRect, &stored.View, &dstRect,
                          filterFlag | flipFlag, 0);
        if (layout.Enabled && padBottom > 0U) {
            const uint32_t edgeSrcY = plan.FlipVertically ? (srcY + srcH - 1U) : srcY;
            const DkImageRect sB = {srcX, edgeSrcY, 0U, srcW, 1U, 1U};
            const DkImageRect dB = {0U, contentH, 0U, contentW, padBottom, 1U};
            dkCmdBufBlitImage(cmd, &sourceTarget.ColorView, &sB, &stored.View, &dB, filterFlag, 0);
        }
    }

    const PicaPostFxBarrierPlan postDirectCopy = PlanPicaPostFxBarrier(mResources->TakeDescriptorWritten(), false);
    if (postDirectCopy.EmitPreWfi) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
    }
    dkCmdBufBarrier(cmd, static_cast<DkBarrier>(postDirectCopy.Mode), postDirectCopy.Flags);
    mDevice->ClearRenderTargetDirty();
    mDevice->ClearCompressedTargetDirty();
    mDevice->Checkpoint(useMsaaShader ? "directcopy.msaa" : "directcopy", allocImgW, allocImgH);

    RegisterCopyProducer({transfer.RenderTargetNamespace, transfer.CompletionId, transfer.AfterDrawSubmissionId},
                         identity);
    mHandledRawCopies.insert_or_assign({transfer.RenderTargetNamespace, transfer.OutputPhysicalAddress},
                                       std::pair{transfer.CompletionId, transfer.MaterializeGuest});
    ++mStats.RawCopiesCaptured;
    static uint32_t directLogs = 0U;
    if (directLogs++ < 4U) {
        Log("targets: direct target copy %llu (%08x %ux%u -> %08x %ux%u, img %ux%u -> %ux%u%s%s)",
            static_cast<unsigned long long>(transfer.CompletionId), transfer.InputPhysicalAddress,
            static_cast<unsigned>(plan.InputWidth), static_cast<unsigned>(plan.InputHeight),
            transfer.OutputPhysicalAddress, static_cast<unsigned>(plan.OutputWidth),
            static_cast<unsigned>(plan.OutputHeight), srcW, srcH, allocImgW, allocImgH,
            layout.Enabled ? " pot" : "", useMsaaShader ? " msaa2d" : "");
    }
    return true;
}

bool PicaTargets::ReadRawCopyBytes(uint64_t renderTargetNamespace, uint64_t completionId,
                                   uint64_t afterDrawSubmissionId, uint32_t physicalAddress,
                                   std::span<uint8_t> bytes, std::string* error) {
    if (bytes.empty()) {
        return true;
    }
    const PicaRawCopy::ProducerKey key{renderTargetNamespace, completionId, afterDrawSubmissionId};
    const auto identity = PicaRawCopy::FindCopyProducerIdentity(mCopyProducers, mCopySurfaces, key);
    if (!identity.has_value()) {
        if (error != nullptr) {
            *error = "raw PICA copy surface not found for readback";
        }
        return false;
    }
    auto& surface = mCopySurfaces.at(*identity);
    surface.Meta.LastUsedFrame = mFrame;
    if (surface.MaterializedNativeBytes.empty()) {
        const auto& meta = surface.Meta;
        if (meta.SourceWidth == 0U || meta.SourceHeight == 0U || meta.ImageWidth == 0U || meta.ImageHeight == 0U) {
            if (error != nullptr) {
                *error = "raw PICA copy surface has zero extent";
            }
            return false;
        }
        // Downscale and decompress on the GPU 2D engine to native SourceWidth x SourceHeight
        // with FlipY so rows match attachment order expected by EncodePicaFramebuffer.
        const DkImageLayout scratchLayout =
            MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, DkImageFlags_Usage2DEngine,
                       meta.SourceWidth, meta.SourceHeight);
        const uint64_t scratchBytes = dkImageLayoutGetSize(&scratchLayout);
        const uint32_t scratchAlign = dkImageLayoutGetAlignment(&scratchLayout);
        if (scratchBytes > 0x7FFFFFFFULL) {
            if (error != nullptr) {
                *error = "raw PICA copy readback scratch exceeds slab limit";
            }
            return false;
        }
        const auto scratchAlloc =
            mResources->AllocateImageBlock(static_cast<uint32_t>(scratchBytes), scratchAlign, "raw copy readback");
        if (!scratchAlloc.Valid()) {
            (void)mStats.RecordOomFailure();
            if (error != nullptr) {
                *error = "deko3d raw copy readback scratch memory";
            }
            return false;
        }
        DkImage scratchImage{};
        DkImageView scratchView{};
        dkImageInitialize(&scratchImage, &scratchLayout, scratchAlloc.Memory, scratchAlloc.Offset());
        dkImageViewDefaults(&scratchView, &scratchImage);

        DkCmdBuf cmd = mDevice->Cmd();
        dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();
        const DkImageRect srcRect = {0U, 0U, 0U, meta.EffectiveContentImageWidth(),
                                     meta.EffectiveContentImageHeight(), 1U};
        const DkImageRect dstRect = {0U, 0U, 0U, meta.SourceWidth, meta.SourceHeight, 1U};
        dkCmdBufBlitImage(cmd, &surface.View, &srcRect, &scratchView, &dstRect,
                          DkBlitFlag_FlipY | DkBlitFlag_FilterLinear, 0);
        std::vector<uint8_t> rgba;
        const bool readOk = mDevice->ReadImageRgba8(scratchView, meta.SourceWidth, meta.SourceHeight, rgba);
        mRetired.push_back({scratchAlloc, PicaResources::kMaxImages, mFrame});
        if (!readOk) {
            if (error != nullptr) {
                *error = "deko3d raw copy GPU->CPU image readback failed";
            }
            return false;
        }
        surface.MaterializedNativeBytes =
            meta.OutputLinear
                ? Fast::Renderer3ds::EncodePicaLinearFramebuffer(
                      rgba, meta.SourceWidth, meta.SourceHeight, meta.SourceWidth, meta.SourceHeight, meta.SourceFormat)
                : Fast::Renderer3ds::EncodePicaFramebuffer(
                      rgba, meta.SourceWidth, meta.SourceHeight, meta.SourceWidth, meta.SourceHeight, meta.SourceFormat);
    }
    if (!PicaRawCopy::ReadMaterializedCopySpanBytes(surface.Meta, surface.MaterializedNativeBytes,
                                                    physicalAddress, bytes)) {
        if (error != nullptr) {
            *error = "raw PICA copy readback address outside producer spans";
        }
        return false;
    }
    return true;
}

bool PicaTargets::ReadViewAsPicaFramebuffer(const DkImageView& sourceView, const DkImageRect& sourceRect,
                                            uint32_t outputWidth, uint32_t outputHeight, uint8_t outputFormat,
                                            bool outputTiled, bool flipVertically, std::vector<uint8_t>& outEncoded,
                                            std::string* error) {
    outEncoded.clear();
    if (outputWidth == 0U || outputHeight == 0U || outputFormat > 4U ||
        sourceRect.width == 0U || sourceRect.height == 0U ||
        (outputTiled && ((outputWidth & 7U) != 0U || (outputHeight & 7U) != 0U))) {
        if (error != nullptr) {
            *error = "invalid PICA display transfer readback extent or format";
        }
        return false;
    }
    const DkImageLayout scratchLayout =
        MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, DkImageFlags_Usage2DEngine,
                   outputWidth, outputHeight);
    const uint64_t scratchBytes = dkImageLayoutGetSize(&scratchLayout);
    const uint32_t scratchAlign = dkImageLayoutGetAlignment(&scratchLayout);
    if (scratchBytes > 0x7FFFFFFFULL) {
        if (error != nullptr) {
            *error = "PICA display transfer readback scratch exceeds slab limit";
        }
        return false;
    }
    const auto scratchAlloc =
        mResources->AllocateImageBlock(static_cast<uint32_t>(scratchBytes), scratchAlign, "display readback");
    if (!scratchAlloc.Valid()) {
        (void)mStats.RecordOomFailure();
        if (error != nullptr) {
            *error = "deko3d display transfer readback scratch memory";
        }
        return false;
    }
    DkImage scratchImage{};
    DkImageView scratchView{};
    dkImageInitialize(&scratchImage, &scratchLayout, scratchAlloc.Memory, scratchAlloc.Offset());
    dkImageViewDefaults(&scratchView, &scratchImage);

    DkCmdBuf cmd = mDevice->Cmd();
    dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
    mDevice->ClearRenderTargetDirty();
    mDevice->ClearCompressedTargetDirty();
    const DkImageRect dstRect = {0U, 0U, 0U, outputWidth, outputHeight, 1U};
    // Both PicaTarget::ColorView and PicaDisplay::View keep attachment row order
    // (row 0 = NDC y = -1). EncodePica{Linear,}Framebuffer flips attachment row
    // (height - 1 - y) into native memory row y, matching DisplayTransfer with
    // flipVertically == false; setting DkBlitFlag_FlipY when flipVertically == true
    // produces the vertically flipped output.
    const uint32_t blitFlags = DkBlitFlag_FilterLinear | (flipVertically ? DkBlitFlag_FlipY : 0U);
    dkCmdBufBlitImage(cmd, &sourceView, &sourceRect, &scratchView, &dstRect, blitFlags, 0);
    std::vector<uint8_t> rgba;
    const bool readOk = mDevice->ReadImageRgba8(scratchView, outputWidth, outputHeight, rgba);
    mRetired.push_back({scratchAlloc, PicaResources::kMaxImages, mFrame});
    if (!readOk) {
        if (error != nullptr) {
            *error = "deko3d display transfer GPU->CPU image readback failed";
        }
        return false;
    }
    outEncoded =
        outputTiled
            ? Fast::Renderer3ds::EncodePicaFramebuffer(
                  rgba, outputWidth, outputHeight, outputWidth, outputHeight, outputFormat)
            : Fast::Renderer3ds::EncodePicaLinearFramebuffer(
                  rgba, outputWidth, outputHeight, outputWidth, outputHeight, outputFormat);
    return true;
}

DkResHandle PicaTargets::ResolveCopyTexture(const GfxNativePicaTextureView& texture, uint64_t renderTargetNamespace,
                                            bool* targetRebound, bool* unprocessed3d, bool* opaqueAlphaOut) {
    if (opaqueAlphaOut != nullptr) {
        *opaqueAlphaOut = false;
    }
    const auto copySamplerSlot = [&](uint32_t backingW, uint32_t backingH, bool unprocessed) noexcept {
        PicaSamplerKey key = MakePicaSamplerKey(texture, 1U);
        if (backingW > texture.Width || backingH > texture.Height || unprocessed) {
            key.MinLinear = true;
            key.MagLinear = true;
        }
        return mResources->SamplerSlot(key);
    };
    const uint32_t mipLevels = Sm3dl::PicaTextureMipCount(texture.Width, texture.Height, texture.MaxMipLevel);
    if (mipLevels == 1U && !texture.CopyReferences.empty() && !mDerivedCopies.empty()) {
        const uint64_t refId = PicaRawCopy::ComputeCopyReferenceIdentity(texture, renderTargetNamespace);
        if (const auto cached = mDerivedCopies.find(refId); cached != mDerivedCopies.end()) {
            cached->second.LastUsedFrame = mFrame;
            for (const uint64_t producerId : cached->second.ProducerIdentities) {
                if (const auto hit = mCopySurfaces.find(producerId); hit != mCopySurfaces.end()) {
                    hit->second.Meta.LastUsedFrame = mFrame;
                }
            }
            if (unprocessed3d != nullptr) {
                *unprocessed3d = cached->second.Unprocessed3d;
            }
            if (opaqueAlphaOut != nullptr) {
                *opaqueAlphaOut = cached->second.OpaqueAlpha;
            }
            const uint32_t samplerSlot =
                copySamplerSlot(cached->second.ImageWidth, cached->second.ImageHeight, cached->second.Unprocessed3d);
            return dkMakeTextureHandle(cached->second.ImageSlot, samplerSlot);
        }
    }
    PicaRawCopy::CopyConsumerResolution resolution;
    std::string resolveError;
    const auto findSurface = [&](const PicaRawCopy::ProducerKey& key) -> const PicaRawCopy::CopySurfaceMeta* {
        return PicaRawCopy::FindCopyProducerSurface(mCopyProducers, mCopySurfaces, key);
    };
    if (!PicaRawCopy::ResolveCopyConsumer(texture, renderTargetNamespace, mipLevels, findSurface, resolution,
                                          &resolveError)) {
        static bool reported = false;
        if (!reported) {
            reported = true;
            Log("targets: copy consumer miss: %s", resolveError.c_str());
        }
        return 0U;
    }
    const bool carriesUnprocessed3d = PicaRawCopy::CopyResolutionCarriesUnprocessed3d(resolution, mCopySurfaces);
    if (unprocessed3d != nullptr) {
        *unprocessed3d = carriesUnprocessed3d;
    }

    uint32_t backingW = resolution.ImageWidth;
    uint32_t backingH = resolution.ImageHeight;
    if (resolution.DirectBind) {
        const auto& directMeta = mCopySurfaces.at(resolution.DirectSurfaceIdentity).Meta;
        backingW = std::max(backingW, directMeta.ImageWidth);
        backingH = std::max(backingH, directMeta.ImageHeight);
    }
    const uint32_t samplerSlot = copySamplerSlot(backingW, backingH, carriesUnprocessed3d);
    if (resolution.DirectBind) {
        auto& surface = mCopySurfaces.at(resolution.DirectSurfaceIdentity);
        bool canDirectBind = true;
        if (!resolution.CoversDeclaredLayout && !texture.NativeBytes.empty() &&
            !PicaRawCopy::ShouldSkipCopyBaseNonZeroCheck(surface.Meta)) {
            if (!surface.BaseChecked) {
                surface.BaseChecked = true;
                surface.BaseHasNonZero = false;
                const auto encoded =
                    Sm3dl::PicaTextureEncodedMipSize(texture.NativeFormat, texture.Width, texture.Height);
                if (encoded.has_value() && *encoded <= texture.NativeBytes.size()) {
                    auto baseBytes = texture.NativeBytes.first(*encoded);
                    if (surface.Meta.SourceWidth == texture.Width && surface.Meta.Spans.size() == 1U &&
                        surface.Meta.Spans[0].DestinationAddress == texture.PhysicalAddress &&
                        surface.Meta.Spans[0].ByteCount <= baseBytes.size()) {
                        baseBytes = baseBytes.subspan(surface.Meta.Spans[0].ByteCount);
                    }
                    const uint8_t* ptr = baseBytes.data();
                    size_t rem = baseBytes.size();
                    while (rem >= 8U) {
                        uint64_t word = 0U;
                        std::memcpy(&word, ptr, 8U);
                        if (word != 0U) {
                            surface.BaseHasNonZero = true;
                            break;
                        }
                        ptr += 8U;
                        rem -= 8U;
                    }
                    while (!surface.BaseHasNonZero && rem > 0U) {
                        if (*ptr++ != 0U) {
                            surface.BaseHasNonZero = true;
                            break;
                        }
                        --rem;
                    }
                }
            }
            canDirectBind = !surface.BaseHasNonZero;
        }
        if (canDirectBind) {
            surface.Meta.LastUsedFrame = mFrame;
            if (opaqueAlphaOut != nullptr) {
                *opaqueAlphaOut = surface.OpaqueAlpha;
            }
            return dkMakeTextureHandle(surface.ImageSlot, samplerSlot);
        }
    }

    for (const auto& group : resolution.Groups) {
        if (const auto hit = mCopySurfaces.find(group.SurfaceIdentity); hit != mCopySurfaces.end()) {
            hit->second.Meta.LastUsedFrame = mFrame;
        }
    }
    if (const auto cached = mDerivedCopies.find(resolution.ReferenceIdentity); cached != mDerivedCopies.end()) {
        cached->second.LastUsedFrame = mFrame;
        if (opaqueAlphaOut != nullptr) {
            *opaqueAlphaOut = cached->second.OpaqueAlpha;
        }
        return dkMakeTextureHandle(cached->second.ImageSlot, samplerSlot);
    }

    const bool carriesAlpha = PicaRawCopy::TextureFormatCarriesAlpha(texture.NativeFormat);
    const bool opaqueAlpha = !carriesAlpha;
    PicaResources::ImageSlabBlock alloc;
    DkImage image{};
    uint32_t slot = PicaResources::kMaxImages;
    uint32_t allocBytes = 0U;
    PicaCopyImagePoolMeta reusedMeta{};
    if (!AcquireCopyImage(resolution.ImageWidth, resolution.ImageHeight, opaqueAlpha, "derived copy",
                          alloc, image, slot, allocBytes, &reusedMeta)) {
        return 0U;
    }

    PicaDerivedCopy local;
    local.Allocation = alloc;
    local.Image = image;
    local.ImageSlot = slot;
    local.ImageWidth = resolution.ImageWidth;
    local.ImageHeight = resolution.ImageHeight;
    local.OpaqueAlpha = opaqueAlpha;
    local.AllocationBytes = allocBytes;
    local.LastUsedFrame = mFrame;
    local.Unprocessed3d = carriesUnprocessed3d;
    local.ProducerIdentities.reserve(resolution.Groups.size());
    for (const auto& group : resolution.Groups) {
        local.ProducerIdentities.push_back(group.SurfaceIdentity);
    }
    auto& stored = mDerivedCopies.emplace(resolution.ReferenceIdentity, std::move(local)).first->second;
    dkImageViewDefaults(&stored.View, &stored.Image);

    DkCmdBuf cmd = mDevice->Cmd();
    bool uploadedBase = false;
    if (!resolution.CoversDeclaredLayout) {
        const auto encoded = Sm3dl::PicaTextureEncodedMipSize(texture.NativeFormat, texture.Width, texture.Height);
        if (encoded.has_value() && *encoded <= texture.NativeBytes.size()) {
            const auto baseBytes = texture.NativeBytes.first(*encoded);
            bool anyNonZero = false;
            {
                const uint8_t* ptr = baseBytes.data();
                size_t rem = baseBytes.size();
                while (rem >= 8U) {
                    uint64_t word = 0U;
                    std::memcpy(&word, ptr, 8U);
                    if (word != 0U) {
                        anyNonZero = true;
                        break;
                    }
                    ptr += 8U;
                    rem -= 8U;
                }
                while (!anyNonZero && rem > 0U) {
                    if (*ptr++ != 0U) {
                        anyNonZero = true;
                        break;
                    }
                    --rem;
                }
            }
            if (anyNonZero) {
                std::vector<uint8_t> rgba8;
                if (::Sm3dl::Renderer::DecodePicaTextureRgba8(texture.NativeFormat, texture.Width, texture.Height,
                                                              baseBytes, rgba8, nullptr)) {
                    const StreamSpan staging = mDevice->Stream(static_cast<uint32_t>(rgba8.size()), 256U);
                    if (staging.Cpu != nullptr) {
                        std::memcpy(staging.Cpu, rgba8.data(), rgba8.size());
                        const DkCopyBuf copyBuf = {staging.Gpu, 0U, 0U};
                        if (resolution.ImageWidth == texture.Width && resolution.ImageHeight == texture.Height) {
                            const DkImageRect fullRect = {0U, 0U, 0U, texture.Width, texture.Height, 1U};
                            dkCmdBufCopyBufferToImage(cmd, &copyBuf, &stored.View, &fullRect, 0U);
                            uploadedBase = true;
                        } else {
                            const DkImageLayout baseLayout = MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm,
                                                                        DkImageFlags_Usage2DEngine, texture.Width,
                                                                        texture.Height);
                            const uint64_t baseImageBytes = dkImageLayoutGetSize(&baseLayout);
                            const uint32_t baseAlign = dkImageLayoutGetAlignment(&baseLayout);
                            if (baseImageBytes <= 0x7FFFFFFFULL) {
                                const auto baseAlloc = mResources->AllocateImageBlock(
                                    static_cast<uint32_t>(baseImageBytes), baseAlign, "derived base");
                                if (baseAlloc.Valid()) {
                                    DkImage baseImage{};
                                    DkImageView baseView{};
                                    dkImageInitialize(&baseImage, &baseLayout, baseAlloc.Memory, baseAlloc.Offset());
                                    dkImageViewDefaults(&baseView, &baseImage);
                                    const DkImageRect srcFull = {0U, 0U, 0U, texture.Width, texture.Height, 1U};
                                    const DkImageRect dstFull = {0U, 0U, 0U, resolution.ImageWidth,
                                                                 resolution.ImageHeight, 1U};
                                    dkCmdBufCopyBufferToImage(cmd, &copyBuf, &baseView, &srcFull, 0U);
                                    const PicaPostFxBarrierPlan postBase = PlanPicaPostFxBarrier(false, false, true);
                                    if (postBase.EmitPreWfi) {
                                        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
                                    }
                                    dkCmdBufBarrier(cmd, static_cast<DkBarrier>(postBase.Mode), postBase.Flags);
                                    mDevice->ClearRenderTargetDirty();
                                    mDevice->ClearCompressedTargetDirty();
                                    dkCmdBufBlitImage(cmd, &baseView, &srcFull, &stored.View, &dstFull,
                                                      DkBlitFlag_FilterNearest, 0);
                                    mRetired.push_back({baseAlloc, PicaResources::kMaxImages, mFrame});
                                    uploadedBase = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    const bool clampUnusedPadding = !resolution.CoversDeclaredLayout && !uploadedBase;
    uint32_t unionMinX = resolution.ImageWidth;
    uint32_t unionMinY = resolution.ImageHeight;
    uint32_t unionMaxX = 0U;
    uint32_t unionMaxY = 0U;
    size_t totalRegions = 0U;
    if (clampUnusedPadding) {
        for (const auto& group : resolution.Groups) {
            const auto& producer = mCopySurfaces.at(group.SurfaceIdentity);
            for (const auto& region : group.Regions) {
                const auto rect = PicaRawCopy::ScaleCopyRegion(region, producer.Meta, texture.Width, texture.Height,
                                                               resolution.ImageWidth, resolution.ImageHeight);
                if (rect.SourceX1 <= rect.SourceX0 || rect.SourceY1 <= rect.SourceY0 ||
                    rect.DestinationX1 <= rect.DestinationX0 || rect.DestinationY1 <= rect.DestinationY0) {
                    continue;
                }
                unionMinX = std::min(unionMinX, rect.DestinationX0);
                unionMinY = std::min(unionMinY, rect.DestinationY0);
                unionMaxX = std::max(unionMaxX, rect.DestinationX1);
                unionMaxY = std::max(unionMaxY, rect.DestinationY1);
                ++totalRegions;
            }
        }
    }
    const bool hasValidUnion = clampUnusedPadding && totalRegions > 0U &&
                               unionMaxX > unionMinX && unionMaxY > unionMinY;
    // Scale border clamp margin with the resolution multiplier so multi-tap
    // post-process bloom filters stay padded across both handheld (3x) and docked (4.5x).
    constexpr uint32_t kPadNativeTexels = 8U;
    const uint32_t padTexelsX =
        texture.Width > 0U
            ? std::max<uint32_t>(kPadNativeTexels,
                                 (kPadNativeTexels * resolution.ImageWidth + texture.Width - 1U) / texture.Width)
            : kPadNativeTexels;
    const uint32_t padTexelsY =
        texture.Height > 0U
            ? std::max<uint32_t>(kPadNativeTexels,
                                 (kPadNativeTexels * resolution.ImageHeight + texture.Height - 1U) / texture.Height)
            : kPadNativeTexels;
    const uint32_t padLeft = hasValidUnion ? std::min<uint32_t>(padTexelsX, unionMinX) : 0U;
    const uint32_t padRight =
        (hasValidUnion && unionMaxX < resolution.ImageWidth)
            ? std::min<uint32_t>(padTexelsX, resolution.ImageWidth - unionMaxX)
            : 0U;
    const uint32_t padTop = hasValidUnion ? std::min<uint32_t>(padTexelsY, unionMinY) : 0U;
    const uint32_t padBottom =
        (hasValidUnion && unionMaxY < resolution.ImageHeight)
            ? std::min<uint32_t>(padTexelsY, resolution.ImageHeight - unionMaxY)
            : 0U;
    const uint32_t writeMinX = hasValidUnion ? (unionMinX - padLeft) : 0U;
    const uint32_t writeMinY = hasValidUnion ? (unionMinY - padTop) : 0U;
    const uint32_t writeMaxX = hasValidUnion ? (unionMaxX + padRight) : 0U;
    const uint32_t writeMaxY = hasValidUnion ? (unionMaxY + padBottom) : 0U;
    const bool singleSolidRegion = hasValidUnion && totalRegions == 1U;
    const bool canSkipClear =
        clampUnusedPadding &&
        CanSkipPooledDerivedCopyClear(reusedMeta, opaqueAlpha, singleSolidRegion,
                                      writeMinX, writeMinY, writeMaxX, writeMaxY);
    if (clampUnusedPadding && !canSkipClear) {
        if (targetRebound != nullptr) {
            *targetRebound = true;
        }
        BindTargetMsaaState(cmd, 1U);
        const DkImageView* colors[] = {&stored.View};
        dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
        const DkScissor scissor = {0U, 0U, resolution.ImageWidth, resolution.ImageHeight};
        dkCmdBufSetScissors(cmd, 0, &scissor, 1);
        dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, carriesAlpha ? 0.0F : 1.0F);
        dkCmdBufBindRenderTargets(cmd, nullptr, 0, nullptr);
    }
    if (clampUnusedPadding && singleSolidRegion) {
        stored.CleanBackground = true;
        stored.CleanBackgroundOpaqueAlpha = opaqueAlpha;
        stored.WrittenMinX = writeMinX;
        stored.WrittenMinY = writeMinY;
        stored.WrittenMaxX = writeMaxX;
        stored.WrittenMaxY = writeMaxY;
    }
    if (uploadedBase || (clampUnusedPadding && !canSkipClear)) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();
    }
    for (const auto& group : resolution.Groups) {
        const auto& producer = mCopySurfaces.at(group.SurfaceIdentity);
        for (const auto& region : group.Regions) {
            const auto rect = PicaRawCopy::ScaleCopyRegion(region, producer.Meta, texture.Width, texture.Height,
                                                           resolution.ImageWidth, resolution.ImageHeight);
            if (rect.SourceX1 <= rect.SourceX0 || rect.SourceY1 <= rect.SourceY0 ||
                rect.DestinationX1 <= rect.DestinationX0 || rect.DestinationY1 <= rect.DestinationY0) {
                continue;
            }
            const uint32_t srcW = rect.SourceX1 - rect.SourceX0;
            const uint32_t srcH = rect.SourceY1 - rect.SourceY0;
            const uint32_t dstW = rect.DestinationX1 - rect.DestinationX0;
            const uint32_t dstH = rect.DestinationY1 - rect.DestinationY0;
            const DkImageRect srcRect = {rect.SourceX0, rect.SourceY0, 0U, srcW, srcH, 1U};
            const DkImageRect dstRect = {rect.DestinationX0, rect.DestinationY0, 0U, dstW, dstH, 1U};
            const uint32_t blitFilter =
                (srcW == dstW && srcH == dstH) ? DkBlitFlag_FilterNearest : DkBlitFlag_FilterLinear;
            dkCmdBufBlitImage(cmd, &producer.View, &srcRect, &stored.View, &dstRect, blitFilter, 0);
            if (hasValidUnion) {
                const bool atLeft = padLeft > 0U && rect.DestinationX0 == unionMinX;
                const bool atRight = padRight > 0U && rect.DestinationX1 == unionMaxX;
                const bool atTop = padTop > 0U && rect.DestinationY0 == unionMinY;
                const bool atBottom = padBottom > 0U && rect.DestinationY1 == unionMaxY;
                if (atLeft) {
                    const DkImageRect sL = {rect.SourceX0, rect.SourceY0, 0U, 1U, srcH, 1U};
                    const DkImageRect dL = {rect.DestinationX0 - padLeft, rect.DestinationY0, 0U, padLeft, dstH, 1U};
                    dkCmdBufBlitImage(cmd, &producer.View, &sL, &stored.View, &dL, DkBlitFlag_FilterNearest, 0);
                }
                if (atRight) {
                    const DkImageRect sR = {rect.SourceX1 - 1U, rect.SourceY0, 0U, 1U, srcH, 1U};
                    const DkImageRect dR = {rect.DestinationX1, rect.DestinationY0, 0U, padRight, dstH, 1U};
                    dkCmdBufBlitImage(cmd, &producer.View, &sR, &stored.View, &dR, DkBlitFlag_FilterNearest, 0);
                }
                if (atTop) {
                    const DkImageRect sT = {rect.SourceX0, rect.SourceY0, 0U, srcW, 1U, 1U};
                    const DkImageRect dT = {rect.DestinationX0, rect.DestinationY0 - padTop, 0U, dstW, padTop, 1U};
                    dkCmdBufBlitImage(cmd, &producer.View, &sT, &stored.View, &dT, DkBlitFlag_FilterNearest, 0);
                }
                if (atBottom) {
                    const DkImageRect sB = {rect.SourceX0, rect.SourceY1 - 1U, 0U, srcW, 1U, 1U};
                    const DkImageRect dB = {rect.DestinationX0, rect.DestinationY1, 0U, dstW, padBottom, 1U};
                    dkCmdBufBlitImage(cmd, &producer.View, &sB, &stored.View, &dB, DkBlitFlag_FilterNearest, 0);
                }
                if (atLeft && atTop) {
                    const DkImageRect sLT = {rect.SourceX0, rect.SourceY0, 0U, 1U, 1U, 1U};
                    const DkImageRect dLT = {rect.DestinationX0 - padLeft, rect.DestinationY0 - padTop, 0U, padLeft, padTop, 1U};
                    dkCmdBufBlitImage(cmd, &producer.View, &sLT, &stored.View, &dLT, DkBlitFlag_FilterNearest, 0);
                }
                if (atRight && atTop) {
                    const DkImageRect sRT = {rect.SourceX1 - 1U, rect.SourceY0, 0U, 1U, 1U, 1U};
                    const DkImageRect dRT = {rect.DestinationX1, rect.DestinationY0 - padTop, 0U, padRight, padTop, 1U};
                    dkCmdBufBlitImage(cmd, &producer.View, &sRT, &stored.View, &dRT, DkBlitFlag_FilterNearest, 0);
                }
                if (atLeft && atBottom) {
                    const DkImageRect sLB = {rect.SourceX0, rect.SourceY1 - 1U, 0U, 1U, 1U, 1U};
                    const DkImageRect dLB = {rect.DestinationX0 - padLeft, rect.DestinationY1, 0U, padLeft, padBottom, 1U};
                    dkCmdBufBlitImage(cmd, &producer.View, &sLB, &stored.View, &dLB, DkBlitFlag_FilterNearest, 0);
                }
                if (atRight && atBottom) {
                    const DkImageRect sRB = {rect.SourceX1 - 1U, rect.SourceY1 - 1U, 0U, 1U, 1U, 1U};
                    const DkImageRect dRB = {rect.DestinationX1, rect.DestinationY1, 0U, padRight, padBottom, 1U};
                    dkCmdBufBlitImage(cmd, &producer.View, &sRB, &stored.View, &dRB, DkBlitFlag_FilterNearest, 0);
                }
            }
        }
    }
    const PicaPostFxBarrierPlan postDerived = PlanPicaPostFxBarrier(mResources->TakeDescriptorWritten(), false);
    if (postDerived.EmitPreWfi) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
    }
    dkCmdBufBarrier(cmd, static_cast<DkBarrier>(postDerived.Mode), postDerived.Flags);
    mDevice->ClearRenderTargetDirty();
    mDevice->ClearCompressedTargetDirty();
    mDevice->Checkpoint("derivedcopy", resolution.ImageWidth, resolution.ImageHeight);
    ++mStats.RawCopiesDerived;
    if (opaqueAlphaOut != nullptr) {
        *opaqueAlphaOut = stored.OpaqueAlpha;
    }
    return dkMakeTextureHandle(stored.ImageSlot, samplerSlot);
}

DkResHandle PicaTargets::ResolveDirectTargetTexture(const GfxNativePicaTextureView& texture,
                                                    uint64_t renderTargetNamespace, bool* unprocessed3d,
                                                    bool* targetRebound) {
    const PicaColorTargetKey* bestKey = nullptr;
    PicaTarget* best = nullptr;
    const auto order = [](const PicaColorTargetKey& key) {
        return std::tie(key.Namespace, key.ColorAddress, key.Width, key.Height, key.ColorFormat);
    };
    for (auto& [key, target] : mTargets) {
        if (!PicaDirectRttTargetMatches(key.Namespace, key.ColorAddress, key.Width, key.Height, key.ColorFormat,
                                        target.WriteSerial, renderTargetNamespace, texture.PhysicalAddress,
                                        texture.Width, texture.Height, texture.NativeFormat)) {
            continue;
        }
        if (bestKey == nullptr || target.WriteSerial > best->WriteSerial ||
            (target.WriteSerial == best->WriteSerial && order(key) < order(*bestKey))) {
            bestKey = &key;
            best = &target;
        }
    }
    if (best != nullptr) {
        // The game wrote this address again after a dock change: the live
        // target wins and the carried copy is no longer needed.
        if (const auto carried = mCarriedRttTargets.find(*bestKey); carried != mCarriedRttTargets.end()) {
            (void)RetireTarget(carried->second);
            mCarriedRttTargets.erase(carried);
            RebuildColorAddressFilter();
        }
    } else {
        for (auto& [key, target] : mCarriedRttTargets) {
            if (!PicaDirectRttTargetMatches(key.Namespace, key.ColorAddress, key.Width, key.Height,
                                            key.ColorFormat, target.WriteSerial, renderTargetNamespace,
                                            texture.PhysicalAddress, texture.Width, texture.Height,
                                            texture.NativeFormat)) {
                continue;
            }
            if (bestKey == nullptr || target.WriteSerial > best->WriteSerial ||
                (target.WriteSerial == best->WriteSerial && order(key) < order(*bestKey))) {
                bestKey = &key;
                best = &target;
            }
        }
        if (best != nullptr && !mCarriedHitLogged) {
            mCarriedHitLogged = true;
            Log("targets: carried RTT %08x %ux%u sampled after a scale change", bestKey->ColorAddress,
                static_cast<unsigned>(bestKey->Width), static_cast<unsigned>(bestKey->Height));
        }
    }
    if (best == nullptr || best->Extent.Width == 0U || best->Extent.Height == 0U || best->Memory == nullptr) {
        return 0U;
    }
    if (unprocessed3d != nullptr) {
        *unprocessed3d = best->Saw3dDrawSinceClear && !best->FxaaAppliedSinceClear;
    }
    best->LastUsedFrame = mFrame;
    const uint32_t width = best->Extent.Width;
    const uint32_t height = best->Extent.Height;
    auto& snapshot = mDirectRttSnapshots[*bestKey];

    // Optional clean-room portrait replacement for 64x64 Mii icon RTTs (replaces
    // the open-source archive's red-slash placeholder without affecting gameplay).
    if (bestKey->Width == 64U && bestKey->Height == 64U) {
        if (const auto overrideFn = GetDirectRttPortraitOverride(); overrideFn != nullptr) {
            std::vector<uint32_t> addrs64;
            addrs64.reserve(4U);
            const auto collect64 = [&](const auto& targets) {
                for (const auto& [k, t] : targets) {
                    if (k.Width == 64U && k.Height == 64U && k.Namespace == bestKey->Namespace &&
                        t.WriteSerial != 0U) {
                        const uint32_t dist = (k.ColorAddress >= bestKey->ColorAddress)
                                                  ? (k.ColorAddress - bestKey->ColorAddress)
                                                  : (bestKey->ColorAddress - k.ColorAddress);
                        if (dist <= 0x10000U &&
                            std::find(addrs64.begin(), addrs64.end(), k.ColorAddress) == addrs64.end()) {
                            addrs64.push_back(k.ColorAddress);
                        }
                    }
                }
            };
            collect64(mTargets);
            collect64(mCarriedRttTargets);
            std::sort(addrs64.begin(), addrs64.end());
            uint32_t sortedSlot = 0U;
            for (size_t i = 0U; i < addrs64.size(); ++i) {
                if (addrs64[i] == bestKey->ColorAddress) {
                    sortedSlot = static_cast<uint32_t>(i);
                    break;
                }
            }
            uint32_t overrideSize = 0U;
            uint64_t overrideGen = 0ULL;
            std::vector<uint8_t> overrideRgba;
            const uint64_t cachedGen =
                (snapshot.IsOverride && snapshot.Allocation.Valid() && snapshot.ImageSlot < PicaResources::kMaxImages)
                    ? snapshot.OverrideGeneration
                    : 0ULL;
            if (overrideFn(bestKey->ColorAddress, sortedSlot, best->WriteSerial, cachedGen,
                           &overrideSize, &overrideGen, &overrideRgba) &&
                overrideSize > 0U && overrideGen != 0ULL) {
                const bool needsAlloc = !snapshot.IsOverride || !snapshot.Allocation.Valid() ||
                                        snapshot.ImageSlot >= PicaResources::kMaxImages ||
                                        snapshot.Width != overrideSize || snapshot.Height != overrideSize;
                if (needsAlloc) {
                    if (snapshot.Allocation.Valid()) {
                        mRetired.push_back({snapshot.Allocation, snapshot.ImageSlot, mFrame});
                        snapshot.Allocation = {};
                        snapshot.ImageSlot = PicaResources::kMaxImages;
                    }
                    // Plain uncompressed sampled RGBA8 image for dkCmdBufCopyBufferToImage.
                    const DkImageLayout layout =
                        MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, 0U, overrideSize, overrideSize);
                    const uint64_t bytes = dkImageLayoutGetSize(&layout);
                    const uint32_t alignment = dkImageLayoutGetAlignment(&layout);
                    const uint32_t slot = mResources->AllocateImageSlot();
                    PicaResources::ImageSlabBlock alloc;
                    if (slot >= PicaResources::kMaxImages || bytes > 0x7FFFFFFFULL ||
                        !(alloc = mResources->AllocateImageBlock(static_cast<uint32_t>(bytes), alignment,
                                                                 "mii portrait rtt"))
                             .Valid()) {
                        if (slot < PicaResources::kMaxImages) {
                            mResources->FreeImageSlot(slot);
                        }
                        (void)mStats.RecordOomFailure();
                        return 0U;
                    }
                    snapshot.Allocation = alloc;
                    snapshot.ImageSlot = slot;
                    snapshot.Width = overrideSize;
                    snapshot.Height = overrideSize;
                    snapshot.TargetId = best->Id;
                    snapshot.WriteSerial = best->WriteSerial;
                    snapshot.IsOverride = true;
                    snapshot.OverrideGeneration = 0ULL;
                    dkImageInitialize(&snapshot.Image, &layout, snapshot.Allocation.Memory,
                                      snapshot.Allocation.Offset());
                    dkImageViewDefaults(&snapshot.View, &snapshot.Image);
                    mResources->WriteImageDescriptor(slot, snapshot.Image, /*opaqueAlpha=*/false);
                }
                const uint64_t uploadBytes = static_cast<uint64_t>(overrideSize) * overrideSize * 4ULL;
                if (snapshot.OverrideGeneration != overrideGen && overrideRgba.size() >= uploadBytes &&
                    uploadBytes <= UINT32_MAX) {
                    const StreamSpan staging = mDevice->Stream(static_cast<uint32_t>(uploadBytes), 256U);
                    if (staging.Cpu != nullptr) {
                        std::memcpy(staging.Cpu, overrideRgba.data(), static_cast<size_t>(uploadBytes));
                        DkCmdBuf cmd = mDevice->Cmd();
                        const DkCopyBuf copyBuf = {staging.Gpu, 0U, 0U};
                        const DkImageRect dstRect = {0U, 0U, 0U, overrideSize, overrideSize, 1U};
                        dkCmdBufCopyBufferToImage(cmd, &copyBuf, &snapshot.View, &dstRect, 0);
                        const PicaPostFxBarrierPlan postPortrait =
                            PlanPicaPostFxBarrier(mResources->TakeDescriptorWritten(), false, true);
                        if (postPortrait.EmitPreWfi) {
                            dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
                        }
                        dkCmdBufBarrier(cmd, static_cast<DkBarrier>(postPortrait.Mode), postPortrait.Flags);
                        mDevice->ClearRenderTargetDirty();
                        mDevice->ClearCompressedTargetDirty();
                        snapshot.OverrideGeneration = overrideGen;
                        snapshot.TargetId = best->Id;
                        snapshot.WriteSerial = best->WriteSerial;
                    }
                }
                snapshot.LastUsedFrame = mFrame;
                PicaSamplerKey linearKey = MakePicaSamplerKey(texture, 1U);
                linearKey.MagLinear = true;
                linearKey.MinLinear = true;
                const uint32_t samplerSlot = mResources->SamplerSlot(linearKey);
                return dkMakeTextureHandle(snapshot.ImageSlot, samplerSlot);
            }
        }
    }

    const bool needsAlloc = snapshot.IsOverride || !snapshot.Allocation.Valid() ||
                            snapshot.ImageSlot >= PicaResources::kMaxImages ||
                            snapshot.Width != width || snapshot.Height != height;
    if (needsAlloc) {
        snapshot.IsOverride = false;
        snapshot.OverrideGeneration = 0ULL;
        if (snapshot.Allocation.Valid()) {
            mRetired.push_back({snapshot.Allocation, snapshot.ImageSlot, mFrame});
            snapshot.Allocation = {};
            snapshot.ImageSlot = PicaResources::kMaxImages;
        }
        // Keep shared-slab direct RTT snapshots strictly uncompressed so
        // mImageSlabs never aliases 0xDB (C32_2CRA) and 0xFE physical pages.
        const DkImageLayout layout =
            MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, kDefaultRenderFlags, width, height);
        const uint64_t bytes = dkImageLayoutGetSize(&layout);
        const uint32_t alignment = dkImageLayoutGetAlignment(&layout);
        const uint32_t slot = mResources->AllocateImageSlot();
        PicaResources::ImageSlabBlock alloc;
        if (slot >= PicaResources::kMaxImages || bytes > 0x7FFFFFFFULL ||
            !(alloc = mResources->AllocateImageBlock(static_cast<uint32_t>(bytes), alignment, "direct rtt")).Valid()) {
            if (slot < PicaResources::kMaxImages) {
                mResources->FreeImageSlot(slot);
            }
            (void)mStats.RecordOomFailure();
            return 0U;
        }
        snapshot.Allocation = alloc;
        snapshot.ImageSlot = slot;
        snapshot.Width = width;
        snapshot.Height = height;
        snapshot.TargetId = 0U;
        snapshot.WriteSerial = 0U;
        dkImageInitialize(&snapshot.Image, &layout, snapshot.Allocation.Memory, snapshot.Allocation.Offset());
        dkImageViewDefaults(&snapshot.View, &snapshot.Image);
        mResources->WriteImageDescriptor(slot, snapshot.Image,
                                         !PicaRawCopy::FramebufferFormatCarriesAlpha(bestKey->ColorFormat));
    }
    if (snapshot.TargetId != best->Id || snapshot.WriteSerial != best->WriteSerial) {
        (void)ResolveMsaaIfDirty(*best, true, targetRebound);
        DkCmdBuf cmd = mDevice->Cmd();
        // 2D-engine dkCmdBufBlitImage runs on Subch 3 (FERMI_TWOD_A): drain
        // prior 3D ROP writes with GPU-only DkBarrier_Full + Image (never
        // raw L2Cache without pre-WFI), then emit PlanPicaPostFxBarrier after
        // the blit so any new CPU image descriptor gets pre-WFI + Descriptors | L2Cache.
        dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image);
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();
        const DkImageRect srcRect = {0U, 0U, 0U, width, height, 1U};
        const DkImageRect dstRect = {0U, 0U, 0U, width, height, 1U};
        dkCmdBufBlitImage(cmd, &best->ColorView, &srcRect, &snapshot.View, &dstRect,
                          DkBlitFlag_FlipY | DkBlitFlag_FilterNearest, 0);
        const PicaPostFxBarrierPlan postDirect = PlanPicaPostFxBarrier(mResources->TakeDescriptorWritten(), false);
        if (postDirect.EmitPreWfi) {
            dkCmdBufBarrier(cmd, DkBarrier_Full, 0U);
        }
        dkCmdBufBarrier(cmd, static_cast<DkBarrier>(postDirect.Mode), postDirect.Flags);
        mDevice->ClearRenderTargetDirty();
        mDevice->ClearCompressedTargetDirty();
        mDevice->Checkpoint("directrtt", width, height);
        snapshot.TargetId = best->Id;
        snapshot.WriteSerial = best->WriteSerial;
    }
    snapshot.LastUsedFrame = mFrame;
    const uint32_t samplerSlot = mResources->SamplerSlot(MakePicaSamplerKey(texture, 1U));
    return dkMakeTextureHandle(snapshot.ImageSlot, samplerSlot);
}

} // namespace Fast::Deko3d
#endif
