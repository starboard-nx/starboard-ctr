// deko3d UI path, package 6 (docs/DEKO3D_PROGRESSO.md): what the window gets
// on top of the PICA scanout.
// - TopScreen UI (sm3dl_legacy_ui_adapters.cpp): RGBA8 textures with their
//   sampler, and triangle lists in the layout of its two Fast3D programs
//   (solid = shade, textured = TEXEL0 * shade), drawn with embedded DKSH
//   (tools/sm3dl/deko3d_ui).
// - ImGui (Fast3dGui, the config/fps_counter text): the same textured
//   program over the font atlas.
// GL rects and clip space are converted in gfx_deko3d_ui_plan.h.
#include "fast/backends/gfx_deko3d.h"

#if defined(__SWITCH__)

#include "gfx_deko3d_api.h"
#include "gfx_deko3d_ui_dksh.h"

#include <imgui.h>
#include <switch.h>

#include <atomic>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace Fast {

using namespace Deko3d;

namespace {

constexpr uint64_t kUiSolidVertexKey = 0xDE0C3D5C0B000001ULL;
constexpr uint64_t kUiSolidFragmentKey = 0xDE0C3D5C0B000002ULL;
constexpr uint64_t kUiTexturedVertexKey = 0xDE0C3D5C0B000003ULL;
constexpr uint64_t kUiTexturedFragmentKey = 0xDE0C3D5C0B000004ULL;
constexpr uint32_t kUiParamsBytes = 20U * sizeof(float); // mat4 + vec4

// The backend ImGui draws on (one window, one backend).
GfxRenderingAPIDeko3d* sImGuiBackend = nullptr;

// Thread-safe custom ImGui RGBA8 texture staging (keys live in 0x40000001..).
struct CustomImGuiTexEntry {
    uint32_t Width = 0U;
    uint32_t Height = 0U;
    std::vector<uint8_t> PendingRgba8;
    bool Dirty = false;
    bool Deleted = false;
};

struct CustomImGuiTexStore {
    std::mutex Mutex;
    std::atomic<uint64_t> DirtyGeneration{1U};
    uint32_t NextKey = 0x40000001U;
    std::unordered_map<uint32_t, CustomImGuiTexEntry> Entries;
};

CustomImGuiTexStore& CustomImGuiTextures() noexcept {
    static CustomImGuiTexStore* s = new CustomImGuiTexStore();
    return *s;
}

} // namespace

uint32_t Deko3dRegisterImGuiRgba8Texture(uint32_t existingKey,
                                         const uint8_t* rgba8,
                                         uint32_t width,
                                         uint32_t height) {
    if (rgba8 == nullptr || width == 0U || height == 0U || width > 2048U || height > 2048U) {
        return 0U;
    }
    auto& store = CustomImGuiTextures();
    std::lock_guard<std::mutex> lock(store.Mutex);
    uint32_t key = existingKey;
    if (key == 0U || store.Entries.find(key) == store.Entries.end()) {
        key = store.NextKey++;
        if (key == 0U) key = store.NextKey++;
    }
    auto& entry = store.Entries[key];
    entry.Width = width;
    entry.Height = height;
    const size_t bytes = static_cast<size_t>(width) * height * 4U;
    entry.PendingRgba8.assign(rgba8, rgba8 + bytes);
    entry.Dirty = true;
    entry.Deleted = false;
    store.DirtyGeneration.fetch_add(1U, std::memory_order_release);
    return key;
}

uint32_t Deko3dRegisterImGuiRgba8TextureMove(uint32_t existingKey,
                                             std::vector<uint8_t>&& rgba8,
                                             uint32_t width,
                                             uint32_t height) {
    const size_t bytes = static_cast<size_t>(width) * height * 4U;
    if (width == 0U || height == 0U || width > 2048U || height > 2048U || rgba8.size() < bytes) {
        return 0U;
    }
    auto& store = CustomImGuiTextures();
    std::lock_guard<std::mutex> lock(store.Mutex);
    uint32_t key = existingKey;
    if (key == 0U || store.Entries.find(key) == store.Entries.end()) {
        key = store.NextKey++;
        if (key == 0U) key = store.NextKey++;
    }
    auto& entry = store.Entries[key];
    entry.Width = width;
    entry.Height = height;
    entry.PendingRgba8 = std::move(rgba8);
    entry.Dirty = true;
    entry.Deleted = false;
    store.DirtyGeneration.fetch_add(1U, std::memory_order_release);
    return key;
}

void Deko3dUnregisterImGuiTexture(uint32_t key) {
    if (key == 0U) return;
    auto& store = CustomImGuiTextures();
    std::lock_guard<std::mutex> lock(store.Mutex);
    if (const auto it = store.Entries.find(key); it != store.Entries.end()) {
        it->second.PendingRgba8.clear();
        it->second.Dirty = false;
        it->second.Deleted = true;
        store.DirtyGeneration.fetch_add(1U, std::memory_order_release);
    }
}

void Deko3dRenderImGuiDrawData(const ImDrawData* data) {
    if (sImGuiBackend != nullptr) {
        sImGuiBackend->RenderImGui(data);
    }
}

void GfxRenderingAPIDeko3d::SyncCustomImGuiTextures() {
    auto& store = CustomImGuiTextures();
    const uint64_t currentGen = store.DirtyGeneration.load(std::memory_order_acquire);
    if (currentGen == mCustomImGuiSyncedGen) {
        return;
    }
    struct PendingUpload {
        uint32_t Key = 0U;
        uint32_t Width = 0U;
        uint32_t Height = 0U;
        std::vector<uint8_t> Rgba8;
    };
    std::vector<uint32_t> deletedKeys;
    std::vector<PendingUpload> uploads;
    uint64_t snapshotGen = currentGen;
    {
        std::lock_guard<std::mutex> lock(store.Mutex);
        snapshotGen = store.DirtyGeneration.load(std::memory_order_acquire);
        for (auto it = store.Entries.begin(); it != store.Entries.end();) {
            auto& entry = it->second;
            if (entry.Deleted) {
                deletedKeys.push_back(it->first);
                it = store.Entries.erase(it);
                continue;
            }
            if (entry.Dirty && !entry.PendingRgba8.empty()) {
                uploads.push_back({it->first, entry.Width, entry.Height, std::move(entry.PendingRgba8)});
                entry.PendingRgba8.clear();
                entry.Dirty = false;
            }
            ++it;
        }
    }
    // Perform all GPU allocation, staging copy, and descriptor updates outside
    // store.Mutex so Core 0 never blocks inside RegisterTitleOverlayTextureMove
    // while large UI atlases upload on the render thread.
    for (const uint32_t key : deletedKeys) {
        mCustomImGuiHandles.erase(key);
        if (const auto idIt = mCustomImGuiTexIds.find(key); idIt != mCustomImGuiTexIds.end()) {
            DeleteTexture(idIt->second);
            mCustomImGuiTexIds.erase(idIt);
        }
    }
    bool allUploaded = true;
    std::vector<PendingUpload> failedUploads;
    for (auto& pending : uploads) {
        uint32_t& uiTexId = mCustomImGuiTexIds[pending.Key];
        if (uiTexId == 0U) {
            uiTexId = NewTexture();
        }
        UiTexture& tex = mUiTextures[uiTexId];
        tex.Sampler.MinLinear = true;
        tex.Sampler.MagLinear = true;
        if (UploadUiTexture(tex, pending.Rgba8.data(), pending.Width, pending.Height)) {
            mCustomImGuiHandles[pending.Key] =
                dkMakeTextureHandle(tex.ImageSlot, mResources.SamplerSlot(tex.Sampler));
        } else {
            allUploaded = false;
            failedUploads.push_back(std::move(pending));
        }
    }
    if (!failedUploads.empty()) {
        std::lock_guard<std::mutex> lock(store.Mutex);
        for (auto& failed : failedUploads) {
            if (const auto it = store.Entries.find(failed.Key);
                it != store.Entries.end() && !it->second.Deleted && !it->second.Dirty) {
                it->second.PendingRgba8 = std::move(failed.Rgba8);
                it->second.Width = failed.Width;
                it->second.Height = failed.Height;
                it->second.Dirty = true;
            }
        }
    } else if (allUploaded) {
        mCustomImGuiSyncedGen = snapshotGen;
    }
}

void GfxRenderingAPIDeko3d::InitUi() {
    mUiSolidVertex = mShaders.Embedded(kUiSolidVertexKey, std::span<const uint8_t>(kUiSolidVertexDksh));
    mUiSolidFragment = mShaders.Embedded(kUiSolidFragmentKey, std::span<const uint8_t>(kUiSolidFragmentDksh));
    mUiTexturedVertex = mShaders.Embedded(kUiTexturedVertexKey, std::span<const uint8_t>(kUiTexturedVertexDksh));
    mUiTexturedFragment =
        mShaders.Embedded(kUiTexturedFragmentKey, std::span<const uint8_t>(kUiTexturedFragmentDksh));
    const bool ready = mUiSolidVertex != nullptr && mUiSolidFragment != nullptr && mUiTexturedVertex != nullptr &&
                       mUiTexturedFragment != nullptr;
    sImGuiBackend = this;
    Log("ui: shaders %s", ready ? "ready" : "MISSING");
}

void GfxRenderingAPIDeko3d::ShutdownUi() {
    if (sImGuiBackend == this) {
        sImGuiBackend = nullptr;
    }
    // After WaitIdle: nothing in flight.
    for (auto& [id, texture] : mUiTextures) {
        if (texture.Allocation.Valid()) {
            mResources.FreeImageBlock(texture.Allocation);
            mResources.FreeImageSlot(texture.ImageSlot);
        }
    }
    mUiTextures.clear();
    for (const UiRetired& retired : mUiRetired) {
        mResources.FreeImageBlock(retired.Allocation);
        mResources.FreeImageSlot(retired.ImageSlot);
    }
    mUiRetired.clear();
    mImGuiVertices.clear();
    mImGuiVertices.shrink_to_fit();
    mImGuiFontTexture = 0;
    mCustomImGuiSyncedGen = 0U;
    mCustomImGuiTexIds.clear();
    mCustomImGuiHandles.clear();
    {
        auto& store = CustomImGuiTextures();
        std::lock_guard<std::mutex> lock(store.Mutex);
        for (auto& [key, entry] : store.Entries) {
            if (!entry.PendingRgba8.empty()) entry.Dirty = true;
        }
        store.DirtyGeneration.fetch_add(1U, std::memory_order_release);
    }
}

void GfxRenderingAPIDeko3d::RetireUi(const PicaResources::ImageSlabBlock& allocation, uint32_t imageSlot) {
    if (allocation.Valid()) {
        mUiRetired.push_back({allocation, imageSlot, mDevice.Frame()});
    }
}

void GfxRenderingAPIDeko3d::CollectUiRetired() {
    const uint64_t frame = mDevice.Frame();
    auto keep = mUiRetired.begin();
    for (auto it = mUiRetired.begin(); it != mUiRetired.end(); ++it) {
        if (it->Frame + kFramesInFlight <= frame) {
            mResources.FreeImageBlock(it->Allocation);
            mResources.FreeImageSlot(it->ImageSlot);
        } else {
            *keep++ = *it;
        }
    }
    mUiRetired.erase(keep, mUiRetired.end());
}

// ---- textures ---------------------------------------------------------------

uint32_t GfxRenderingAPIDeko3d::NewTexture() {
    const uint32_t id = mNextTextureId++;
    mUiTextures.emplace(id, UiTexture{});
    return id;
}

void GfxRenderingAPIDeko3d::SelectTexture(int tile, uint32_t textureId) {
    mUiActiveTile = tile & 1;
    mUiSelected[static_cast<size_t>(mUiActiveTile)] = textureId;
}

GfxRenderingAPIDeko3d::UiTexture* GfxRenderingAPIDeko3d::SelectedUiTexture() {
    const auto found = mUiTextures.find(mUiSelected[static_cast<size_t>(mUiActiveTile)]);
    return found != mUiTextures.end() ? &found->second : nullptr;
}

bool GfxRenderingAPIDeko3d::UploadUiTexture(UiTexture& texture, const uint8_t* rgba8, uint32_t width,
                                            uint32_t height) {
    if (!mDeviceReady || rgba8 == nullptr || width == 0U || height == 0U) {
        ++mCounters.UiTextureFailures;
        return false;
    }
    EnsureFrame();
    if (!texture.Allocation.Valid() || texture.Width != width || texture.Height != height) {
        // A new size: the old image may still be read by frames in flight.
        RetireUi(texture.Allocation, texture.ImageSlot);
        texture.Allocation = {};
        texture.ImageSlot = PicaResources::kMaxImages;
        DkImageLayoutMaker maker;
        dkImageLayoutMakerDefaults(&maker, mDevice.Handle());
        maker.format = DkImageFormat_RGBA8_Unorm;
        maker.dimensions[0] = width;
        maker.dimensions[1] = height;
        // Heights 6 to 8: the block deko3d sizes the image with (PicaDekoTileHeightShift).
        if (PicaDekoTileHeightShift(height) != PicaDekoDefaultTileHeightShift(height)) {
            maker.flags |= DkImageFlags_CustomTileSize;
            maker.tileSize = static_cast<DkTileSize>(PicaDekoTileHeightShift(height));
        }
        DkImageLayout layout;
        dkImageLayoutInitialize(&layout, &maker);
        // Sub-allocate from PicaResources' pre-warmed image slabs to eliminate
        // mid-frame Horizon dkMemBlockCreate syscalls for UI/overlay atlases.
        texture.Allocation = mResources.AllocateImageBlock(
            static_cast<uint32_t>(dkImageLayoutGetSize(&layout)),
            static_cast<uint32_t>(dkImageLayoutGetAlignment(&layout)), "ui texture");
        if (!texture.Allocation.Valid()) {
            ++mCounters.UiTextureFailures;
            return false;
        }
        dkImageInitialize(&texture.Image, &layout, texture.Allocation.Memory, texture.Allocation.Offset());
        texture.ImageSlot = mResources.AllocateImageSlot();
        if (texture.ImageSlot >= PicaResources::kMaxImages) {
            mResources.FreeImageBlock(texture.Allocation);
            texture.Allocation = {};
            ++mCounters.UiTextureFailures;
            return false;
        }
        texture.Width = width;
        texture.Height = height;
        ++mCounters.UiTexturesCreated;
    }
    // Small UI textures (<= 512 KiB, icons/chrome/font atlas) stream directly
    // through the per-frame ring buffer with zero dkMemBlockCreate syscalls.
    // Large textures (> 512 KiB, e.g. 2048x1024 icon atlas) reuse PicaResources'
    // CPU-cached large staging pool for full Cortex-A57 memcpy bandwidth.
    const uint32_t bytes = width * height * 4U;
    constexpr uint32_t kMaxStreamUiUploadBytes = 512U << 10;
    DkGpuAddr srcGpu = DK_GPU_ADDR_INVALID;
    DkMemBlock dedicatedStaging = nullptr;
    if (bytes <= kMaxStreamUiUploadBytes) {
        const StreamSpan stream = mDevice.Stream(bytes, 256U);
        if (stream.Cpu != nullptr) {
            std::memcpy(stream.Cpu, rgba8, bytes);
            srcGpu = stream.Gpu;
        }
    }
    if (srcGpu == DK_GPU_ADDR_INVALID) {
        void* stagingCpu = nullptr;
        DkGpuAddr stagingGpu = DK_GPU_ADDR_INVALID;
        DkMemBlock stagingBlock = nullptr;
        if (mResources.AcquireLargeStaging(bytes, "ui texture staging", stagingCpu, stagingGpu, stagingBlock)) {
            std::memcpy(stagingCpu, rgba8, bytes);
            const uint32_t flushBytes = std::min<uint32_t>(AlignUp(bytes, 64U), dkMemBlockGetSize(stagingBlock));
            dkMemBlockFlushCpuCache(stagingBlock, 0U, flushBytes);
            srcGpu = stagingGpu;
        } else {
            dedicatedStaging =
                mDevice.MakeBlock(bytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, "ui texture staging");
            if (dedicatedStaging == nullptr) {
                ++mCounters.UiTextureFailures;
                return false;
            }
            std::memcpy(dkMemBlockGetCpuAddr(dedicatedStaging), rgba8, bytes);
            srcGpu = dkMemBlockGetGpuAddr(dedicatedStaging);
        }
    }
    DkImageView view;
    dkImageViewDefaults(&view, &texture.Image);
    const DkCopyBuf copy = {srcGpu, 0U, 0U};
    const DkImageRect rect = {0U, 0U, 0U, width, height, 1U};
    dkCmdBufCopyBufferToImage(mDevice.Cmd(), &copy, &view, &rect, 0U);
    // Ask for a full image+L2+descriptor barrier before the next draw samples it.
    mResources.NoteImageUploaded();
    mResources.WriteImageDescriptor(texture.ImageSlot, texture.Image);
    if (dedicatedStaging != nullptr) {
        RetireUi({dedicatedStaging, {}}, PicaResources::kMaxImages);
    }
    return true;
}

void GfxRenderingAPIDeko3d::UploadTexture(const uint8_t* rgba32Buf, uint32_t width, uint32_t height) {
    UiTexture* texture = SelectedUiTexture();
    if (texture == nullptr) {
        ++mCounters.UiTextureFailures;
        return;
    }
    UploadUiTexture(*texture, rgba32Buf, width, height);
}

void GfxRenderingAPIDeko3d::SetSamplerParameters(int sampler, bool linear_filter, uint32_t cms, uint32_t cmt) {
    const auto found = mUiTextures.find(mUiSelected[static_cast<size_t>(sampler & 1)]);
    if (found != mUiTextures.end()) {
        found->second.Sampler = UiLegacySamplerKey(linear_filter, cms, cmt);
    }
}

bool GfxRenderingAPIDeko3d::SetNativeSamplerParameters(int sampler, const GfxNativeSamplerState& state) {
    if (sampler < 0 || sampler > 1) {
        return false;
    }
    const auto found = mUiTextures.find(mUiSelected[static_cast<size_t>(sampler)]);
    if (found != mUiTextures.end()) {
        found->second.Sampler = UiSamplerKey(state);
    }
    return true;
}

void GfxRenderingAPIDeko3d::DeleteTexture(uint32_t texId) {
    const auto found = mUiTextures.find(texId);
    if (found == mUiTextures.end()) {
        return;
    }
    RetireUi(found->second.Allocation, found->second.ImageSlot);
    mUiTextures.erase(found);
}

// ---- state ------------------------------------------------------------------

void GfxRenderingAPIDeko3d::SetViewport(int x, int y, int width, int height) {
    mUiViewport = {x, y, width, height};
    mUiViewportSet = true;
}

void GfxRenderingAPIDeko3d::SetScissor(int x, int y, int width, int height) {
    mUiScissor = {x, y, width, height};
    mUiScissorSet = true;
}

void GfxRenderingAPIDeko3d::SetUseAlpha(bool useAlpha) {
    mUiUseAlpha = useAlpha;
}

bool GfxRenderingAPIDeko3d::SetSm3dlNativeTransform(const float* row_major_matrix) {
    if (row_major_matrix == nullptr) {
        return false;
    }
    std::memcpy(mUiTransform.data(), row_major_matrix, sizeof(float) * mUiTransform.size());
    return true;
}

// ---- drawing ------------------------------------------------------------------

void GfxRenderingAPIDeko3d::DrawTriangles(float buf_vbo[], size_t buf_vbo_len, size_t buf_vbo_num_tris) {
    if (!mDeviceReady) {
        return;
    }
    const UiVertexLayout layout = ClassifyUiVertices(buf_vbo_len, buf_vbo_num_tris);
    if (mCurrentFramebuffer != 0 || layout == UiVertexLayout::Unsupported) {
        if (layout == UiVertexLayout::Unsupported && mCounters.UiDrawsSkipped == 0U) {
            Log("ui: unsupported triangle list (%zu floats, %zu triangles, framebuffer %d)", buf_vbo_len,
                buf_vbo_num_tris, mCurrentFramebuffer);
        }
        ++mCounters.UiDrawsSkipped;
        return;
    }
    const UiTexture* texture = nullptr;
    if (layout == UiVertexLayout::Textured) {
        const auto found = mUiTextures.find(mUiSelected[0]);
        if (found == mUiTextures.end() || !found->second.Allocation.Valid()) {
            ++mCounters.UiDrawsSkipped;
            return;
        }
        texture = &found->second;
    }
    const bool invertY = !mFramebuffers.empty() && mFramebuffers[0].InvertY;
    const uint32_t width = mDevice.Width();
    const uint32_t height = mDevice.Height();
    const UiRect whole = {0U, 0U, width, height};
    const UiRect viewport = mUiViewportSet ? GlRectToUpperLeft(mUiViewport[0], mUiViewport[1], mUiViewport[2],
                                                               mUiViewport[3], width, height, invertY)
                                           : whole;
    const UiRect scissor = mUiScissorSet ? GlRectToUpperLeft(mUiScissor[0], mUiScissor[1], mUiScissor[2],
                                                             mUiScissor[3], width, height, invertY)
                                         : whole;
    if (RecordUiDraw(buf_vbo, buf_vbo_len, buf_vbo_num_tris * 3U, layout, texture, viewport, scissor,
                     UiClipYScale(invertY), mUiUseAlpha, mUiTransform.data())) {
        ++mCounters.UiDraws;
    } else {
        ++mCounters.UiDrawsSkipped;
    }
}

bool GfxRenderingAPIDeko3d::RecordUiDraw(const float* vertices, size_t floats, size_t vertexCount,
                                         UiVertexLayout layout, const UiTexture* texture, const UiRect& viewport,
                                         const UiRect& scissor, float clipYScale, bool blend,
                                         const float* transform) {
    const bool textured = layout == UiVertexLayout::Textured;
    const DkShader* vertexShader = textured ? mUiTexturedVertex : mUiSolidVertex;
    const DkShader* fragmentShader = textured ? mUiTexturedFragment : mUiSolidFragment;
    if (vertexShader == nullptr || fragmentShader == nullptr || (textured && texture == nullptr) ||
        viewport.Width == 0U || viewport.Height == 0U || scissor.Width == 0U || scissor.Height == 0U) {
        return false;
    }
    BindWindowTarget();
    if (!mWindowBound) {
        return false;
    }
    const uint32_t vertexBytes = static_cast<uint32_t>(floats * sizeof(float));
    const StreamSpan params = mDevice.Stream(AlignUp(kUiParamsBytes, DK_UNIFORM_BUF_ALIGNMENT),
                                             DK_UNIFORM_BUF_ALIGNMENT);
    const StreamSpan stream = mDevice.Stream(vertexBytes, 16U);
    if (params.Cpu == nullptr || stream.Cpu == nullptr) {
        return false;
    }
    float values[20];
    std::memcpy(values, transform, 16U * sizeof(float));
    values[16] = clipYScale;
    values[17] = 0.0F;
    values[18] = 0.0F;
    values[19] = 0.0F;
    std::memcpy(params.Cpu, values, sizeof(values));
    std::memcpy(stream.Cpu, vertices, vertexBytes);

    DkCmdBuf cmd = mDevice.Cmd();
    FlushPicaInvalidations();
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
    if (blend) {
        // GL Fast3D: glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA).
        dkColorStateSetBlendEnable(&colorState, 0, true);
        DkBlendState blendState;
        dkBlendStateDefaults(&blendState);
        dkBlendStateSetOps(&blendState, DkBlendOp_Add, DkBlendOp_Add);
        dkBlendStateSetFactors(&blendState, DkBlendFactor_SrcAlpha, DkBlendFactor_InvSrcAlpha,
                               DkBlendFactor_SrcAlpha, DkBlendFactor_InvSrcAlpha);
        dkCmdBufBindBlendState(cmd, 0, &blendState);
    }
    dkCmdBufBindColorState(cmd, &colorState);
    DkColorWriteState writeState;
    dkColorWriteStateDefaults(&writeState);
    dkCmdBufBindColorWriteState(cmd, &writeState);

    ApplyDkViewport(cmd, static_cast<float>(viewport.X), static_cast<float>(viewport.Y),
                    static_cast<float>(viewport.Width), static_cast<float>(viewport.Height));
    const DkScissor dkScissor = {scissor.X, scissor.Y, scissor.Width, scissor.Height};
    dkCmdBufSetScissors(cmd, 0, &dkScissor, 1);

    // xyzw, [uv], rgba from one interleaved buffer.
    const uint32_t stride = (textured ? kUiTexturedFloats : kUiSolidFloats) * sizeof(float);
    DkVtxAttribState attributes[3] = {};
    const auto attribute = [](uint32_t offset, DkVtxAttribSize size) {
        DkVtxAttribState state{};
        state.bufferId = 0;
        state.isFixed = 0;
        state.offset = offset;
        state.size = size;
        state.type = DkVtxAttribType_Float;
        state.isBgra = 0;
        return state;
    };
    uint32_t attributeCount = 0U;
    attributes[attributeCount++] = attribute(0U, DkVtxAttribSize_4x32);
    if (textured) {
        attributes[attributeCount++] = attribute(16U, DkVtxAttribSize_2x32);
        attributes[attributeCount++] = attribute(24U, DkVtxAttribSize_4x32);
    } else {
        attributes[attributeCount++] = attribute(16U, DkVtxAttribSize_4x32);
    }
    const DkVtxBufferState buffer = {stride, 0U};
    const DkBufExtents extent = {stream.Gpu, vertexBytes};
    dkCmdBufBindVtxAttribState(cmd, attributes, attributeCount);
    dkCmdBufBindVtxBufferState(cmd, &buffer, 1);
    dkCmdBufBindVtxBuffers(cmd, 0, &extent, 1);

    const DkShader* shaders[] = {vertexShader, fragmentShader};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 0, params.Gpu,
                              AlignUp(kUiParamsBytes, DK_UNIFORM_BUF_ALIGNMENT));
    if (textured) {
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 0,
                            dkMakeTextureHandle(texture->ImageSlot, mResources.SamplerSlot(texture->Sampler)));
    }
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, static_cast<uint32_t>(vertexCount), 1, 0, 0);
    mDevice.NoteRenderTargetWrite();
    const bool swizzleSet = mDrawState.ViewportSwizzleSet;
    mDrawState.Reset();
    mDrawState.ViewportSwizzleSet = swizzleSet;
    mDevice.Checkpoint("ui", vertexCount, textured ? texture->ImageSlot : 0U);
    return true;
}

// ---- ImGui ----------------------------------------------------------------------

void GfxRenderingAPIDeko3d::RenderImGui(const ImDrawData* data) {
    if (!mDeviceReady || data == nullptr || data->TotalVtxCount <= 0 || data->TotalIdxCount <= 0) {
        return;
    }
    if (mUiTexturedVertex == nullptr || mUiTexturedFragment == nullptr) {
        return;
    }
    if (mImGuiFontTexture == 0U) {
        // The atlas is built by ImGui::NewFrame on the game thread; its pixels
        // stay put afterwards (the GL backend reads them on this thread too).
        unsigned char* pixels = nullptr;
        int atlasWidth = 0;
        int atlasHeight = 0;
        ImGui::GetIO().Fonts->GetTexDataAsRGBA32(&pixels, &atlasWidth, &atlasHeight);
        const uint32_t id = NewTexture();
        UiTexture& atlas = mUiTextures[id];
        atlas.Sampler.MinLinear = true;
        atlas.Sampler.MagLinear = true;
        if (pixels == nullptr || atlasWidth <= 0 || atlasHeight <= 0 ||
            !UploadUiTexture(atlas, pixels, static_cast<uint32_t>(atlasWidth), static_cast<uint32_t>(atlasHeight))) {
            DeleteTexture(id);
            return;
        }
        mImGuiFontTexture = id;
        Log("ui: imgui font atlas %dx%d", atlasWidth, atlasHeight);
    }
    const auto atlas = mUiTextures.find(mImGuiFontTexture);
    if (atlas == mUiTextures.end() || !atlas->second.Allocation.Valid()) {
        return;
    }
    SyncCustomImGuiTextures();

    const auto resolveCmdHandle = [&](uintptr_t texture, DkResHandle defaultHandle) -> DkResHandle {
        if (texture == 0U || texture == mImGuiFontTexture) {
            return defaultHandle;
        }
        if (texture <= UINT32_MAX) {
            if (const auto it = mCustomImGuiHandles.find(static_cast<uint32_t>(texture));
                it != mCustomImGuiHandles.end()) {
                return it->second;
            }
        }
        return ~0U;
    };
    ++mCounters.ImGuiFrames;
    const uint32_t width = mDevice.Width();
    const uint32_t height = mDevice.Height();
    if (width == 0U || height == 0U) {
        return;
    }
    const float displayWidth = data->DisplaySize.x > 0.0F ? data->DisplaySize.x : static_cast<float>(width);
    const float displayHeight = data->DisplaySize.y > 0.0F ? data->DisplaySize.y : static_cast<float>(height);
    const float scaleX = static_cast<float>(width) / displayWidth;
    const float scaleY = static_cast<float>(height) / displayHeight;

    // Pre-scan draw lists to compute combined vertex/index buffer sizes and
    // avoid binding/uploading when all commands are clipped or empty.
    uint64_t totalVtx = 0U;
    uint64_t totalIdx = 0U;
    uint64_t skippedCommands = 0U;
    bool hasDrawableCommand = false;
    for (const ImDrawList* list : data->CmdLists) {
        if (list == nullptr) {
            continue;
        }
        const bool hasGeometry = list->VtxBuffer.Size > 0 && list->IdxBuffer.Size > 0;
        if (hasGeometry) {
            totalVtx += static_cast<uint64_t>(list->VtxBuffer.Size);
            totalIdx += static_cast<uint64_t>(list->IdxBuffer.Size);
        }
        const uint32_t vtxCount = hasGeometry ? static_cast<uint32_t>(list->VtxBuffer.Size) : 0U;
        const uint32_t idxCount = hasGeometry ? static_cast<uint32_t>(list->IdxBuffer.Size) : 0U;
        for (const ImDrawCmd& command : list->CmdBuffer) {
            if (command.UserCallback != nullptr || command.ElemCount == 0U) {
                continue;
            }
            // Font atlas (TexID 0 or mImGuiFontTexture) or registered custom RGBA8 texture.
            const auto texture = (uintptr_t)command.GetTexID();
            if (resolveCmdHandle(texture, 0U) == ~0U) {
                ++skippedCommands;
                continue;
            }
            if (!hasGeometry || command.IdxOffset > idxCount || command.ElemCount > idxCount - command.IdxOffset ||
                command.VtxOffset >= vtxCount) {
                continue;
            }
            const UiRect scissor =
                ImGuiClipToScissor(command.ClipRect.x * scaleX, command.ClipRect.y * scaleY,
                                   command.ClipRect.z * scaleX, command.ClipRect.w * scaleY,
                                   data->DisplayPos.x * scaleX, data->DisplayPos.y * scaleY, width, height);
            if (scissor.Width == 0U || scissor.Height == 0U) {
                continue;
            }
            hasDrawableCommand = true;
        }
    }
    mCounters.ImGuiCommandsSkipped += skippedCommands;
    if (!hasDrawableCommand || totalVtx == 0U || totalIdx == 0U) {
        return;
    }

    static_assert(sizeof(ImDrawVert) == 20U &&
                  offsetof(ImDrawVert, pos) == 0U &&
                  offsetof(ImDrawVert, uv) == 8U &&
                  offsetof(ImDrawVert, col) == 16U);
    static_assert(sizeof(ImDrawIdx) == 2U || sizeof(ImDrawIdx) == 4U);
    constexpr DkIdxFormat kImGuiIdxFormat = sizeof(ImDrawIdx) == 2U ? DkIdxFormat_Uint16 : DkIdxFormat_Uint32;

    const uint64_t vtxBytes64 = totalVtx * sizeof(ImDrawVert);
    const uint64_t idxBytes64 = totalIdx * sizeof(ImDrawIdx);
    if (vtxBytes64 > UINT32_MAX || idxBytes64 > UINT32_MAX) {
        return;
    }
    BindWindowTarget();
    if (!mWindowBound) {
        return;
    }

    const uint32_t paramsAligned = AlignUp(kUiParamsBytes, DK_UNIFORM_BUF_ALIGNMENT);
    const StreamSpan params = mDevice.Stream(paramsAligned, DK_UNIFORM_BUF_ALIGNMENT);
    const StreamSpan vtxStream = mDevice.Stream(static_cast<uint32_t>(vtxBytes64), 16U);
    const StreamSpan idxStream = mDevice.Stream(static_cast<uint32_t>(idxBytes64), 4U);
    if (params.Cpu == nullptr || vtxStream.Cpu == nullptr || idxStream.Cpu == nullptr) {
        return;
    }

    const std::array<float, 16> ortho =
        MakeImGuiOrthoTransform(data->DisplayPos.x, data->DisplayPos.y, displayWidth, displayHeight);
    float values[20];
    std::memcpy(values, ortho.data(), sizeof(ortho));
    values[16] = UiClipYScale(false);
    values[17] = 0.0F;
    values[18] = 0.0F;
    values[19] = 0.0F;
    std::memcpy(params.Cpu, values, sizeof(values));

    // Resolve the sampler slot before FlushPicaInvalidations so any freshly
    // written sampler descriptor is visible to the GPU before drawing.
    const DkResHandle atlasHandle =
        dkMakeTextureHandle(atlas->second.ImageSlot, mResources.SamplerSlot(atlas->second.Sampler));

    // Hoist all invariant Deko3D pipeline state once for the entire ImGui frame
    // and stream native 20-byte ImDrawVert + index buffers directly for indexed
    // draws (avoiding per-index CPU expansion and per-command state rebinds).
    DkCmdBuf cmd = mDevice.Cmd();
    FlushPicaInvalidations();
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
    dkColorStateSetBlendEnable(&colorState, 0, true);
    DkBlendState blendState;
    dkBlendStateDefaults(&blendState);
    dkBlendStateSetOps(&blendState, DkBlendOp_Add, DkBlendOp_Add);
    dkBlendStateSetFactors(&blendState, DkBlendFactor_SrcAlpha, DkBlendFactor_InvSrcAlpha,
                           DkBlendFactor_SrcAlpha, DkBlendFactor_InvSrcAlpha);
    dkCmdBufBindBlendState(cmd, 0, &blendState);
    dkCmdBufBindColorState(cmd, &colorState);
    DkColorWriteState writeState;
    dkColorWriteStateDefaults(&writeState);
    dkCmdBufBindColorWriteState(cmd, &writeState);

    ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(width), static_cast<float>(height));

    DkVtxAttribState attributes[3] = {};
    attributes[0].bufferId = 0;
    attributes[0].isFixed = 0;
    attributes[0].offset = static_cast<uint32_t>(offsetof(ImDrawVert, pos));
    attributes[0].size = DkVtxAttribSize_2x32;
    attributes[0].type = DkVtxAttribType_Float;
    attributes[0].isBgra = 0;

    attributes[1].bufferId = 0;
    attributes[1].isFixed = 0;
    attributes[1].offset = static_cast<uint32_t>(offsetof(ImDrawVert, uv));
    attributes[1].size = DkVtxAttribSize_2x32;
    attributes[1].type = DkVtxAttribType_Float;
    attributes[1].isBgra = 0;

    attributes[2].bufferId = 0;
    attributes[2].isFixed = 0;
    attributes[2].offset = static_cast<uint32_t>(offsetof(ImDrawVert, col));
    attributes[2].size = DkVtxAttribSize_4x8;
    attributes[2].type = DkVtxAttribType_Unorm;
    attributes[2].isBgra = 0;

    const DkVtxBufferState buffer = {sizeof(ImDrawVert), 0U};
    const DkBufExtents extent = {vtxStream.Gpu, static_cast<uint32_t>(vtxBytes64)};
    dkCmdBufBindVtxAttribState(cmd, attributes, 3);
    dkCmdBufBindVtxBufferState(cmd, &buffer, 1);
    dkCmdBufBindVtxBuffers(cmd, 0, &extent, 1);
    dkCmdBufBindIdxBuffer(cmd, kImGuiIdxFormat, idxStream.Gpu);

    const DkShader* shaders[] = {mUiTexturedVertex, mUiTexturedFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 0, params.Gpu, paramsAligned);

    auto* vtxDst = static_cast<ImDrawVert*>(vtxStream.Cpu);
    auto* idxDst = static_cast<ImDrawIdx*>(idxStream.Cpu);
    uint32_t listVtxBase = 0U;
    uint32_t listIdxBase = 0U;
    bool textureBound = false;
    DkResHandle boundTexture = 0U;
    bool scissorBound = false;
    UiRect lastScissor{};

    for (const ImDrawList* list : data->CmdLists) {
        if (list == nullptr || list->VtxBuffer.Size <= 0 || list->IdxBuffer.Size <= 0) {
            continue;
        }
        const uint32_t vtxCount = static_cast<uint32_t>(list->VtxBuffer.Size);
        const uint32_t idxCount = static_cast<uint32_t>(list->IdxBuffer.Size);
        std::memcpy(vtxDst + listVtxBase, list->VtxBuffer.Data, static_cast<size_t>(vtxCount) * sizeof(ImDrawVert));
        std::memcpy(idxDst + listIdxBase, list->IdxBuffer.Data, static_cast<size_t>(idxCount) * sizeof(ImDrawIdx));

        for (const ImDrawCmd& command : list->CmdBuffer) {
            if (command.UserCallback != nullptr || command.ElemCount == 0U) {
                continue;
            }
            const auto texture = (uintptr_t)command.GetTexID();
            const DkResHandle cmdHandle = resolveCmdHandle(texture, atlasHandle);
            if (cmdHandle == ~0U) {
                continue;
            }
            if (command.IdxOffset > idxCount || command.ElemCount > idxCount - command.IdxOffset ||
                command.VtxOffset >= vtxCount) {
                continue;
            }
            const UiRect scissor =
                ImGuiClipToScissor(command.ClipRect.x * scaleX, command.ClipRect.y * scaleY,
                                   command.ClipRect.z * scaleX, command.ClipRect.w * scaleY,
                                   data->DisplayPos.x * scaleX, data->DisplayPos.y * scaleY, width, height);
            if (scissor.Width == 0U || scissor.Height == 0U) {
                continue;
            }
            if (!textureBound || boundTexture != cmdHandle) {
                dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, cmdHandle);
                boundTexture = cmdHandle;
                textureBound = true;
            }
            if (!scissorBound || !(lastScissor == scissor)) {
                const DkScissor dkScissor = {scissor.X, scissor.Y, scissor.Width, scissor.Height};
                dkCmdBufSetScissors(cmd, 0, &dkScissor, 1);
                lastScissor = scissor;
                scissorBound = true;
            }
            const uint32_t firstIndex = listIdxBase + command.IdxOffset;
            const int32_t vertexOffset = static_cast<int32_t>(listVtxBase + command.VtxOffset);
            dkCmdBufDrawIndexed(cmd, DkPrimitive_Triangles, command.ElemCount, 1U, firstIndex, vertexOffset, 0U);
            mDevice.NoteRenderTargetWrite();
            ++mCounters.ImGuiCommands;
        }
        listVtxBase += vtxCount;
        listIdxBase += idxCount;
    }

    const bool swizzleSet = mDrawState.ViewportSwizzleSet;
    mDrawState.Reset();
    mDrawState.ViewportSwizzleSet = swizzleSet;
    mDevice.Checkpoint("imgui", totalIdx, atlas->second.ImageSlot);
}

void GfxRenderingAPIDeko3d::LogUiCounters(const char* when) {
    Log("ui (%s): draws=%llu skipped=%llu textures=%llu live=%zu failures=%llu; imgui frames=%llu commands=%llu "
        "skipped=%llu",
        when, static_cast<unsigned long long>(mCounters.UiDraws),
        static_cast<unsigned long long>(mCounters.UiDrawsSkipped),
        static_cast<unsigned long long>(mCounters.UiTexturesCreated), mUiTextures.size(),
        static_cast<unsigned long long>(mCounters.UiTextureFailures),
        static_cast<unsigned long long>(mCounters.ImGuiFrames),
        static_cast<unsigned long long>(mCounters.ImGuiCommands),
        static_cast<unsigned long long>(mCounters.ImGuiCommandsSkipped));
}

} // namespace Fast

#endif
