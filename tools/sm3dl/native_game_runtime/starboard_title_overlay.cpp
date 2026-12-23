#include "starboard_title_overlay.h"

#include "ctr_game_font.h"
#include "ctr_layout_image.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/sm3dl/pica_ui_upscale.h"
#include "sm3dl/renderer/azahar_texture_pack.h"
#include "sm3dl_native_settings_menu_runtime.h"

#include <algorithm>
#include <filesystem>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace StarboardCtr {

uint32_t RegisterTitleOverlayTexture(uint32_t existingKey, std::span<const uint8_t> rgba8, uint32_t width,
                                     uint32_t height) {
    if (width == 0U || height == 0U || rgba8.size() < static_cast<size_t>(width) * height * 4U) {
        return 0U;
    }
    return Fast::Deko3dRegisterImGuiRgba8Texture(existingKey, rgba8.data(), width, height);
}

uint32_t RegisterTitleOverlayTextureMove(uint32_t existingKey, std::vector<uint8_t>&& rgba8, uint32_t width,
                                         uint32_t height) {
    if (width == 0U || height == 0U || rgba8.size() < static_cast<size_t>(width) * height * 4U) {
        return 0U;
    }
    return Fast::Deko3dRegisterImGuiRgba8TextureMove(existingKey, std::move(rgba8), width, height);
}

void UnregisterTitleOverlayTexture(uint32_t key) {
    if (key != 0U) {
        Fast::Deko3dUnregisterImGuiTexture(key);
    }
}

std::optional<std::vector<uint8_t>> ReadTitleGameFile(std::string_view path) {
    std::filesystem::path image;
    uint64_t offset = 0U;
    uint64_t size = 0U;
    if (path.empty() || !Sm3dlNativeGame::SettingsMenuRuntime::GetTitleGameRomFsLocation(image, offset, size)) {
        return std::nullopt;
    }
    return Sm3dlNativeGame::ReadCtrRomFsFile(image, offset, size, path);
}

std::optional<std::vector<uint8_t>> ReadTitleGameArchive(std::string_view path) {
    const auto packed = ReadTitleGameFile(path);
    if (!packed.has_value() || packed->empty()) {
        return std::nullopt;
    }
    return Sm3dlNativeGame::DecompressCtrYaz0(*packed);
}

std::string TitleActiveLanguageCode() {
    return Sm3dlNativeGame::SettingsMenuRuntime::ActiveUiLanguageCode();
}

uint64_t TitleOverlayAssetGeneration() noexcept {
    const auto& pack = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
    const uint64_t gen = pack.PackGeneration();
    const uint64_t ready = pack.IsIndexReady() ? 1ULL : 0ULL;
    const uint64_t upscale = Fast::Sm3dl::PicaUiUpscaleConfigured() ? 1ULL : 0ULL;
    return (gen << 2U) | (ready << 1U) | upscale;
}

float TitleOverlayVisualAlpha() noexcept {
    return Sm3dlNativeGame::SettingsMenuRuntime::TitleOverlayVisualAlphaValue();
}

namespace {

struct TitleLayoutArchiveCache {
    std::mutex Mutex;
    std::string Path;
    std::vector<uint8_t> Archive;
};

TitleLayoutArchiveCache& TitleLayoutArchive() noexcept {
    static TitleLayoutArchiveCache* cache = new TitleLayoutArchiveCache();
    return *cache;
}

bool EnsureLayoutArchiveCached(TitleLayoutArchiveCache& cache, std::string_view archivePath) {
    if (cache.Path == archivePath && !cache.Archive.empty()) {
        return true;
    }
    cache.Path.clear();
    cache.Archive.clear();
    const auto packed = ReadTitleGameFile(archivePath);
    if (!packed.has_value()) {
        return false;
    }
    auto archive = Sm3dlNativeGame::DecompressCtrYaz0(*packed);
    if (!archive.has_value() || archive->empty()) {
        return false;
    }
    cache.Archive = std::move(*archive);
    cache.Path.assign(archivePath);
    return true;
}

} // namespace

std::optional<TitleOverlayPixels> ReadTitleLayoutImage(std::string_view archivePath,
                                                       std::string_view imageName,
                                                       uint32_t maxExtent) {
    auto& cache = TitleLayoutArchive();
    std::lock_guard<std::mutex> lock(cache.Mutex);
    if (!EnsureLayoutArchiveCached(cache, archivePath)) {
        return std::nullopt;
    }
    const auto file = Sm3dlNativeGame::FindCtrSarcFile(cache.Archive, imageName);
    if (!file.has_value()) {
        return std::nullopt;
    }
    if (maxExtent > 0U) {
        if (const auto header = Sm3dlNativeGame::ParseCtrLayoutImageHeader(*file); header.has_value()) {
            const auto& pack = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
            std::optional<Sm3dlNativeGame::CtrLayoutImage> storedNative;
            if (pack.IsIndexReady() && pack.HasIndexedTextures()) {
                ::Sm3dl::Renderer::AzaharTextureRequest req{};
                req.Width = static_cast<uint16_t>(header->StoredWidth);
                req.Height = static_cast<uint16_t>(header->StoredHeight);
                req.NativeFormat = header->PicaFormat;
                req.NativeBytes = std::span<const uint8_t>(file->data(), header->StoredBytes);
                if (pack.PackHasLegacyTextures() && header->PicaFormat >= 5U) {
                    storedNative = Sm3dlNativeGame::DecodeCtrLayoutImageStored(*file);
                    if (storedNative.has_value()) {
                        req.NativeRgba8 = storedNative->Rgba8;
                    }
                }
                if (const auto rep = pack.ResolveOverlayRgba8(req);
                    rep != nullptr && rep->Width > 0U && rep->Height > 0U &&
                    rep->Rgba8 != nullptr && !rep->Rgba8->empty()) {
                    if (auto extracted = Sm3dlNativeGame::ExtractCtrLayoutImageFromStoredRgba8(
                            *header, *rep->Rgba8, rep->Width, rep->Height, maxExtent);
                        extracted.has_value()) {
                        TitleOverlayPixels pixels;
                        pixels.Width = extracted->Width;
                        pixels.Height = extracted->Height;
                        pixels.Rgba8 = std::move(extracted->Rgba8);
                        return pixels;
                    }
                }
            }
            if (!storedNative.has_value()) {
                storedNative = Sm3dlNativeGame::DecodeCtrLayoutImageStored(*file);
            }
            if (storedNative.has_value()) {
                const uint32_t maxStored = std::max(storedNative->Width, storedNative->Height);
                if (Fast::Sm3dl::PicaUiUpscaleConfigured() && maxStored < maxExtent && maxStored <= 128U) {
                    const uint32_t scale = (maxStored * 4U <= maxExtent * 2U && maxStored <= 64U) ? 4U : 2U;
                    Fast::Sm3dl::PicaUiUpscaleResult upscaled;
                    if (Fast::Sm3dl::UpscalePicaUiRgba8(storedNative->Rgba8, storedNative->Width, storedNative->Height,
                                                        scale, false, false, upscaled) &&
                        !upscaled.Rgba8.empty()) {
                        if (auto extracted = Sm3dlNativeGame::ExtractCtrLayoutImageFromStoredRgba8(
                                *header, upscaled.Rgba8, upscaled.Width, upscaled.Height, maxExtent);
                            extracted.has_value()) {
                            TitleOverlayPixels pixels;
                            pixels.Width = extracted->Width;
                            pixels.Height = extracted->Height;
                            pixels.Rgba8 = std::move(extracted->Rgba8);
                            return pixels;
                        }
                    }
                }
                if (auto extracted = Sm3dlNativeGame::ExtractCtrLayoutImageFromStoredRgba8(
                        *header, storedNative->Rgba8, storedNative->Width, storedNative->Height, maxExtent);
                    extracted.has_value()) {
                    TitleOverlayPixels pixels;
                    pixels.Width = extracted->Width;
                    pixels.Height = extracted->Height;
                    pixels.Rgba8 = std::move(extracted->Rgba8);
                    return pixels;
                }
            }
        }
    }
    auto image = Sm3dlNativeGame::DecodeCtrLayoutImage(*file);
    if (!image.has_value()) {
        return std::nullopt;
    }
    TitleOverlayPixels pixels;
    pixels.Width = image->Width;
    pixels.Height = image->Height;
    pixels.Rgba8 = std::move(image->Rgba8);
    return pixels;
}

std::optional<TitleOverlayPixels> ReadTitleFontGlyph(std::string_view archivePath,
                                                     std::string_view fontName,
                                                     uint32_t charCode,
                                                     uint32_t maxExtent) {
    auto& cache = TitleLayoutArchive();
    std::lock_guard<std::mutex> lock(cache.Mutex);
    if (!EnsureLayoutArchiveCached(cache, archivePath)) {
        return std::nullopt;
    }
    const auto file = Sm3dlNativeGame::FindCtrSarcFile(cache.Archive, fontName);
    if (!file.has_value()) {
        return std::nullopt;
    }
    if (maxExtent > 0U) {
        if (const auto sheetInfo = Sm3dlNativeGame::ParseCtrFontGlyphSheet(*file, charCode);
            sheetInfo.has_value()) {
            const auto& pack = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
            if (pack.IsIndexReady() && pack.HasIndexedTextures() &&
                sheetInfo->SheetDataOffset + sheetInfo->SheetByteSize <= file->size()) {
                ::Sm3dl::Renderer::AzaharTextureRequest req{};
                req.Width = static_cast<uint16_t>(sheetInfo->SheetWidth);
                req.Height = static_cast<uint16_t>(sheetInfo->SheetHeight);
                req.NativeFormat = sheetInfo->PicaFormat;
                req.NativeBytes = std::span<const uint8_t>(
                    file->data() + sheetInfo->SheetDataOffset, sheetInfo->SheetByteSize);
                if (const auto rep = pack.ResolveOverlayRgba8(req);
                    rep != nullptr && rep->Width > 0U && rep->Height > 0U &&
                    rep->Rgba8 != nullptr && !rep->Rgba8->empty()) {
                    if (auto extracted = Sm3dlNativeGame::ExtractCtrFontGlyphFromSheetRgba8(
                            *sheetInfo, *rep->Rgba8, rep->Width, rep->Height);
                        extracted.has_value()) {
                        TitleOverlayPixels pixels;
                        pixels.Width = extracted->Width;
                        pixels.Height = extracted->Height;
                        pixels.Rgba8 = std::move(extracted->Rgba8);
                        return pixels;
                    }
                }
            }
        }
    }
    auto image = Sm3dlNativeGame::DecodeCtrFontGlyphRgba8(*file, charCode);
    if (!image.has_value()) {
        return std::nullopt;
    }
    if (maxExtent > 0U) {
        const uint32_t maxDim = std::max(image->Width, image->Height);
        // Always upscale tiny native font icons (<= 32 px, e.g. PictureFont20)
        // cleanly so partner HUD icons stay crisp at 1080p even when global 3D
        // UI upscaling is disabled or an HD pack omits the font sheet.
        if (maxDim < maxExtent && maxDim <= 128U &&
            (Fast::Sm3dl::PicaUiUpscaleConfigured() || maxDim <= 32U)) {
            const uint32_t scale = (maxDim * 4U <= maxExtent * 2U && maxDim <= 64U) ? 4U : 2U;
            Fast::Sm3dl::PicaUiUpscaleResult upscaled;
            if (Fast::Sm3dl::UpscalePicaUiRgba8(image->Rgba8, image->Width, image->Height,
                                                scale, false, false, upscaled) &&
                !upscaled.Rgba8.empty()) {
                TitleOverlayPixels pixels;
                pixels.Width = upscaled.Width;
                pixels.Height = upscaled.Height;
                pixels.Rgba8 = std::move(upscaled.Rgba8);
                return pixels;
            }
        }
    }
    TitleOverlayPixels pixels;
    pixels.Width = image->Width;
    pixels.Height = image->Height;
    pixels.Rgba8 = std::move(image->Rgba8);
    return pixels;
}

void ReleaseTitleLayoutArchive() {
    auto& cache = TitleLayoutArchive();
    std::lock_guard<std::mutex> lock(cache.Mutex);
    cache.Path.clear();
    cache.Archive.clear();
    cache.Archive.shrink_to_fit();
}

} // namespace StarboardCtr
