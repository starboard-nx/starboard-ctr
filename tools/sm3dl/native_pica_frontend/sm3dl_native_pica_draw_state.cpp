#include "sm3dl_native_pica_draw_state.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <utility>

namespace Sm3dlNativeGame {
namespace {

constexpr uint16_t kVertexBaseRegister = 0x200U;
constexpr uint16_t kVertexFormatLowRegister = 0x201U;
constexpr uint16_t kVertexFormatHighRegister = 0x202U;
constexpr uint16_t kVertexLoaderBeginRegister = 0x203U;
constexpr uint16_t kIndexArrayRegister = 0x227U;
constexpr uint16_t kVertexCountRegister = 0x228U;
constexpr uint16_t kUseGeometryShaderRegister = 0x229U;
constexpr uint16_t kVertexOffsetRegister = 0x22AU;
constexpr uint16_t kTriangleTopologyRegister = 0x25EU;
constexpr uint16_t kTextureMainConfigRegister = 0x080U;
constexpr uint16_t kCullModeRegister = 0x040U;
constexpr uint16_t kViewportHalfWidthRegister = 0x041U;
constexpr uint16_t kViewportHalfHeightRegister = 0x043U;
constexpr uint16_t kViewportDepthRangeRegister = 0x04DU;
constexpr uint16_t kViewportNearPlaneRegister = 0x04EU;
constexpr uint16_t kScissorModeRegister = 0x065U;
constexpr uint16_t kScissorBeginRegister = 0x066U;
constexpr uint16_t kScissorEndRegister = 0x067U;
constexpr uint16_t kViewportCornerRegister = 0x068U;
constexpr uint16_t kDepthMapRegister = 0x06DU;
constexpr uint16_t kFragmentOperationRegister = 0x100U;
constexpr uint16_t kBlendFunctionRegister = 0x101U;
constexpr uint16_t kLogicOperationRegister = 0x102U;
constexpr uint16_t kBlendConstantRegister = 0x103U;
constexpr uint16_t kStencilFunctionRegister = 0x105U;
constexpr uint16_t kStencilOperationRegister = 0x106U;
constexpr uint16_t kDepthColorMaskRegister = 0x107U;
constexpr uint16_t kFramebufferAllowColorWriteRegister = 0x113U;
constexpr uint16_t kFramebufferAllowDepthWriteRegister = 0x115U;
constexpr uint16_t kFramebufferDepthFormatRegister = 0x116U;
constexpr uint16_t kFramebufferColorFormatRegister = 0x117U;
constexpr uint16_t kFramebufferDepthAddressRegister = 0x11CU;
constexpr uint16_t kFramebufferColorAddressRegister = 0x11DU;
constexpr uint16_t kFramebufferDimensionsRegister = 0x11EU;
constexpr uint16_t kVertexShaderInputConfigRegister = 0x2B9U;
constexpr uint16_t kVertexShaderMainOffsetRegister = 0x2BAU;
constexpr uint16_t kVertexShaderInputMapLowRegister = 0x2BBU;
constexpr uint16_t kVertexShaderInputMapHighRegister = 0x2BCU;
constexpr uint16_t kVertexShaderOutputMaskRegister = 0x2BDU;

void SetError(std::string* error, const char* message) {
    if (error != nullptr) {
        *error = message;
    }
}

bool AddAddress(uint32_t base, uint32_t offset, uint32_t& result) {
    if (offset > std::numeric_limits<uint32_t>::max() - base) {
        return false;
    }
    result = base + offset;
    return true;
}

uint32_t DecodeScaledAddress(uint32_t value) {
    return (value & 0x0FFFFFFFU) * 8U;
}

inline float DecodeFloat24(uint32_t raw) noexcept {
    const uint32_t body = raw & 0x7FFFFFU;
    const uint32_t sign = (raw & 0x800000U) << 8U;
    const uint32_t bias =
        body >= 0x7F0000U ? 0x40000000U : 0x20000000U;
    const uint32_t bits =
        body == 0U ? sign : (sign | ((body << 7U) + bias));
    return std::bit_cast<float>(bits);
}

int16_t DecodeSigned10(uint32_t value) {
    value &= 0x3FFU;
    return static_cast<int16_t>((value & 0x200U) != 0U
                                    ? static_cast<int32_t>(value) - 0x400
                                    : static_cast<int32_t>(value));
}

int16_t DecodeSigned13(uint32_t value) {
    value &= 0x1FFFU;
    return static_cast<int16_t>((value & 0x1000U) != 0U
                                    ? static_cast<int32_t>(value) - 0x2000
                                    : static_cast<int32_t>(value));
}

constexpr std::array<float, 256> kByteToNormalizedFloat = []() constexpr {
    std::array<float, 256> table{};
    for (size_t i = 0; i < table.size(); ++i) {
        table[i] = static_cast<float>(i) / 255.0F;
    }
    return table;
}();

inline std::array<float, 4> DecodeColor(uint32_t value) noexcept {
    return {
        kByteToNormalizedFloat[value & 0xFFU],
        kByteToNormalizedFloat[(value >> 8U) & 0xFFU],
        kByteToNormalizedFloat[(value >> 16U) & 0xFFU],
        kByteToNormalizedFloat[value >> 24U],
    };
}

inline const uint32_t* RegisterPagePtr(const std::array<uint32_t, 0x300>& registers,
                                       size_t page) noexcept {
    return registers.data() + (page << 5U);
}

inline const uint32_t* RegisterPagePtr(Fast::Renderer3ds::PicaPagedRegisterView registers,
                                       size_t page) noexcept {
    return registers.Base +
           (static_cast<size_t>(registers.Slots[page])
            << Fast::Renderer3ds::PicaPagedRegisterView::PageShift);
}

inline void Unpack8Nibbles(uint32_t word, uint8_t* dst) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        uint64_t v = word;
        v = (v | (v << 16U)) & 0x0000FFFF0000FFFFULL;
        v = (v | (v << 8U)) & 0x00FF00FF00FF00FFULL;
        const uint64_t packed =
            (v & 0x0F0F0F0F0F0F0F0FULL) | (((v >> 4U) & 0x0F0F0F0F0F0F0F0FULL) << 8U);
        std::memcpy(dst, &packed, 8U);
    } else {
        for (size_t i = 0; i < 8U; ++i) {
            dst[i] = static_cast<uint8_t>((word >> (i * 4U)) & 0xFU);
        }
    }
}

inline void Unpack4Nibbles(uint32_t word, uint8_t* dst) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        uint32_t v = word & 0xFFFFU;
        v = (v | (v << 8U)) & 0x00FF00FFU;
        const uint32_t packed =
            (v & 0x0F0F0F0FU) | (((v >> 4U) & 0x0F0F0F0FU) << 8U);
        std::memcpy(dst, &packed, 4U);
    } else {
        for (size_t i = 0; i < 4U; ++i) {
            dst[i] = static_cast<uint8_t>((word >> (i * 4U)) & 0xFU);
        }
    }
}

inline void PopulateTextureFromPage4(const uint32_t* page4,
                                     uint32_t mainConfig,
                                     size_t textureIndex,
                                     Sm3dlPicaTextureState& result) noexcept {
    static constexpr std::array<uint8_t, 3> kTextureConfigOffsets{
        0x01U, 0x11U, 0x19U};
    static constexpr std::array<uint8_t, 3> kTextureFormatOffsets{
        0x0EU, 0x16U, 0x1EU};
    const uint8_t base = kTextureConfigOffsets[textureIndex];
    const uint32_t dimensions = page4[base + 1U];
    const uint32_t configuration = page4[base + 2U];
    const uint32_t lod = page4[base + 3U];
    result.Enabled = (mainConfig & (1U << textureIndex)) != 0U;
    result.Height = static_cast<uint16_t>(dimensions & 0x7FFU);
    result.Width = static_cast<uint16_t>((dimensions >> 16U) & 0x7FFU);
    result.PhysicalAddress = DecodeScaledAddress(page4[base + 4U]);
    result.Format =
        static_cast<uint8_t>(page4[kTextureFormatOffsets[textureIndex]] & 0xFU);
    result.MagLinear = (configuration & (1U << 1U)) != 0U;
    result.MinLinear = (configuration & (1U << 2U)) != 0U;
    result.MipLinear = (configuration & (1U << 24U)) != 0U;
    result.WrapT = static_cast<uint8_t>((configuration >> 8U) & 7U);
    result.WrapS = static_cast<uint8_t>((configuration >> 12U) & 7U);
    // On PICA200, only texture unit 0 (0x083) carries a 3-bit texture type in
    // bits 28..30; units 1 (0x093) and 2 (0x09B) only sample 2D textures.
    result.Type = textureIndex == 0U
                      ? static_cast<uint8_t>((configuration >> 28U) & 7U)
                      : 0U;
    result.LodBiasRaw = DecodeSigned13(lod);
    result.MaxMipLevel = static_cast<uint8_t>((lod >> 16U) & 0xFU);
    result.MinMipLevel = static_cast<uint8_t>((lod >> 24U) & 0xFU);
    // GPUREG_TEXUNIT{0,1,2}_BORDER_COLOR (0x081, 0x091, 0x099): RGBA8 packed
    // with R in [0..7], G in [8..15], B in [16..23], A in [24..31].
    result.BorderColor = page4[base + 0U];
}

} // namespace

uint8_t Sm3dlPicaTextureMipLevelCount(
    const Sm3dlPicaTextureState& texture) noexcept {
    if (texture.Width == 0U || texture.Height == 0U) {
        return 0U;
    }
    if (texture.Type == 2U) {
        return 1U;
    }
    uint32_t width = texture.Width;
    uint32_t height = texture.Height;
    uint8_t levels = 1U;
    while (width > 8U && height > 8U) {
        ++levels;
        width >>= 1U;
        height >>= 1U;
    }
    return std::min<uint8_t>(
        levels, static_cast<uint8_t>(texture.MaxMipLevel + 1U));
}

std::optional<size_t> Sm3dlPicaTextureMipLevelByteSize(
    const Sm3dlPicaTextureState& texture, uint8_t level) noexcept {
    static constexpr std::array<uint8_t, 14> kNibblesPerPixel{
        8, 6, 4, 4, 4, 4, 4, 2, 2, 2, 1, 1, 1, 2};
    if (texture.Width == 0U || texture.Height == 0U || level >= 8U) {
        return std::nullopt;
    }
    if (texture.Type == 2U) {
        if (level != 0U) {
            return std::nullopt;
        }
        const size_t tiledWidth =
            (static_cast<size_t>(texture.Width) + 7U) & ~size_t{7U};
        const size_t tiledHeight =
            (static_cast<size_t>(texture.Height) + 7U) & ~size_t{7U};
        return tiledWidth * tiledHeight * sizeof(uint32_t);
    }
    if (texture.Format >= kNibblesPerPixel.size()) {
        return std::nullopt;
    }
    const size_t width = std::max<size_t>(8U, texture.Width >> level);
    const size_t height = std::max<size_t>(8U, texture.Height >> level);
    const size_t tiledWidth = (width + 7U) & ~size_t{7U};
    const size_t tiledHeight = (height + 7U) & ~size_t{7U};
    const size_t texels = tiledWidth * tiledHeight;
    return (texels * kNibblesPerPixel[texture.Format] + 1U) / 2U;
}

std::optional<size_t> Sm3dlPicaTextureMipChainByteSize(
    const Sm3dlPicaTextureState& texture) noexcept {
    const uint8_t levels = Sm3dlPicaTextureMipLevelCount(texture);
    if (levels == 0U) {
        return std::nullopt;
    }
    size_t total = 0U;
    for (uint8_t level = 0U; level < levels; ++level) {
        const auto bytes = Sm3dlPicaTextureMipLevelByteSize(texture, level);
        if (!bytes.has_value() ||
            total > std::numeric_limits<size_t>::max() - *bytes) {
            return std::nullopt;
        }
        total += *bytes;
    }
    return total;
}

namespace {
template <typename RegisterSource>
bool DecodeSm3dlPicaDrawStateImpl(const RegisterSource& registers,
                                  bool indexed,
                                  uint8_t dirtyGroups,
                                  Sm3dlPicaDecodedDrawState& state,
                                  std::string* error) {
    using namespace Sm3dlPicaDrawStateDirtyGroup;
    const bool dirtyVertex16 = (dirtyGroups & kVertexPage16) != 0U;
    const bool dirtyVertex17 =
        dirtyVertex16 || ((dirtyGroups & kVertexPage17) != 0U);
    const bool dirtyFbOut = (dirtyGroups & kFramebufferOutput) != 0U;
    const bool dirtyVpScissor = (dirtyGroups & kViewportScissor) != 0U;

    const uint32_t* page2 = nullptr;
    const uint32_t* page3 = nullptr;
    const uint32_t* page8 = nullptr;
    const uint32_t* page16 = nullptr;
    const uint32_t* page17 = nullptr;

    uint32_t physicalBaseAddress = 0U;
    uint32_t indexArrayReg = 0U;
    uint32_t indexPhysicalAddress = 0U;

    if (dirtyVertex17) {
        page16 = RegisterPagePtr(registers, 0x200U >> 5U);
        page17 = RegisterPagePtr(registers, 0x220U >> 5U);
        physicalBaseAddress =
            dirtyVertex16
                ? (((page16[kVertexBaseRegister & 31U] >> 1U) & 0x0FFFFFFFU) *
                   16U)
                : state.VertexInput.PhysicalBaseAddress;
        const bool baseCanOverflow = physicalBaseAddress > 0xF0000000U;
        if (!baseCanOverflow) [[likely]] {
            if (dirtyVertex16) {
                const uint32_t* p = page16 + 5U;
                for (size_t i = 0; i < 9U; ++i, p += 3U) {
                    if ((*p >> 28U) > 12U) [[unlikely]] {
                        SetError(
                            error,
                            "PICA vertex loader component count exceeds hardware limit");
                        return false;
                    }
                }
            }
            if ((page17[0U] >> 28U) > 12U || (page17[3U] >> 28U) > 12U ||
                (page17[6U] >> 28U) > 12U) [[unlikely]] {
                SetError(
                    error,
                    "PICA vertex loader component count exceeds hardware limit");
                return false;
            }
        } else {
            const auto validateLoader = [&](uint32_t w0, uint32_t w2) -> bool {
                uint32_t dummy = 0U;
                if (!AddAddress(physicalBaseAddress, w0 & 0x0FFFFFFFU, dummy)) {
                    SetError(error, "PICA vertex loader address overflows");
                    return false;
                }
                if ((w2 >> 28U) > 12U) {
                    SetError(
                        error,
                        "PICA vertex loader component count exceeds hardware limit");
                    return false;
                }
                return true;
            };
            if (dirtyVertex16) {
                const uint32_t* p = page16 + 3U;
                for (size_t i = 0; i < 9U; ++i, p += 3U) {
                    if (!validateLoader(p[0], p[2])) return false;
                }
            }
            if (!validateLoader(page16[30U], page17[0U]) ||
                !validateLoader(page17[1U], page17[3U]) ||
                !validateLoader(page17[4U], page17[6U])) {
                return false;
            }
        }
        indexArrayReg = page17[kIndexArrayRegister & 31U];
        if (!AddAddress(physicalBaseAddress,
                        indexArrayReg & 0x0FFFFFFFU,
                        indexPhysicalAddress)) {
            SetError(error, "PICA index buffer address overflows");
            return false;
        }
    }

    uint8_t colorFormat = 0U;
    uint8_t depthFormat = 0U;
    uint32_t fragmentOperation = 0U;
    uint8_t fragmentOperationMode = 0U;
    uint8_t colorEquation = 0U;
    uint8_t alphaEquation = 0U;
    uint8_t srcColor = 0U;
    uint8_t dstColor = 0U;
    uint8_t srcAlpha = 0U;
    uint8_t dstAlpha = 0U;
    if (dirtyFbOut) {
        page8 = RegisterPagePtr(registers, 0x100U >> 5U);
        colorFormat = static_cast<uint8_t>(
            (page8[kFramebufferColorFormatRegister & 31U] >> 16U) & 7U);
        depthFormat = static_cast<uint8_t>(
            page8[kFramebufferDepthFormatRegister & 31U] & 3U);
        if (colorFormat > 4U ||
            (depthFormat != 0U && depthFormat != 2U && depthFormat != 3U)) {
            SetError(error, "PICA framebuffer uses an invalid native format");
            return false;
        }
    }

    uint8_t cullMode = 0U;
    uint8_t scissorMode = 0U;
    if (dirtyVpScissor) {
        page2 = RegisterPagePtr(registers, 0x040U >> 5U);
        page3 = RegisterPagePtr(registers, 0x060U >> 5U);
        cullMode = static_cast<uint8_t>(
            page2[kCullModeRegister & 31U] & 3U);
        if (cullMode > 2U) {
            SetError(error, "PICA rasterizer uses an unknown cull mode");
            return false;
        }
        scissorMode = static_cast<uint8_t>(
            page3[kScissorModeRegister & 31U] & 3U);
        if (scissorMode == 2U) {
            SetError(error, "PICA rasterizer uses an unknown scissor mode");
            return false;
        }
    }

    if (dirtyFbOut) {
        fragmentOperation = page8[kFragmentOperationRegister & 31U];
        fragmentOperationMode = static_cast<uint8_t>(fragmentOperation & 3U);
        if (fragmentOperationMode == 2U) {
            SetError(error, "PICA output merger uses an unknown fragment mode");
            return false;
        }
        const uint32_t blendFunction = page8[kBlendFunctionRegister & 31U];
        colorEquation = static_cast<uint8_t>(blendFunction & 7U);
        alphaEquation = static_cast<uint8_t>((blendFunction >> 8U) & 7U);
        srcColor = static_cast<uint8_t>((blendFunction >> 16U) & 0xFU);
        dstColor = static_cast<uint8_t>((blendFunction >> 20U) & 0xFU);
        srcAlpha = static_cast<uint8_t>((blendFunction >> 24U) & 0xFU);
        dstAlpha = static_cast<uint8_t>((blendFunction >> 28U) & 0xFU);
        if (colorEquation > 4U || alphaEquation > 4U || srcColor > 14U ||
            dstColor > 14U || srcAlpha > 14U || dstAlpha > 14U) {
            SetError(error, "PICA output merger uses an invalid blend state");
            return false;
        }
    }

    if (dirtyVertex17) {
        auto& vertex = state.VertexInput;
        const auto decodeLoader = [&](Sm3dlPicaVertexLoaderState& loader,
                                      uint32_t word0, uint32_t word1,
                                      uint32_t word2) noexcept {
            if ((word0 | word1 | word2) == 0U) {
                loader.DataOffset = 0U;
                loader.PhysicalAddress = physicalBaseAddress;
                std::memset(&loader.ByteStride, 0, 14U);
                return;
            }
            const uint32_t dataOffset = word0 & 0x0FFFFFFFU;
            loader.DataOffset = dataOffset;
            loader.PhysicalAddress = physicalBaseAddress + dataOffset;
            loader.ByteStride = static_cast<uint8_t>((word2 >> 16U) & 0xFFU);
            loader.ComponentCount =
                static_cast<uint8_t>((word2 >> 28U) & 0xFU);
            const uint32_t mapHi = word2 & 0xFFFFU;
            if ((word1 | mapHi) == 0U) {
                std::memset(loader.Components.data(), 0, 12U);
            } else {
                Unpack8Nibbles(word1, loader.Components.data());
                Unpack4Nibbles(mapHi, loader.Components.data() + 8U);
            }
        };
        if (dirtyVertex16) {
            vertex.PhysicalBaseAddress = physicalBaseAddress;
            const uint32_t vertexFormatLow =
                page16[kVertexFormatLowRegister & 31U];
            const uint32_t vertexFormatHigh =
                page16[kVertexFormatHighRegister & 31U];
            vertex.AttributeCount = static_cast<uint8_t>(
                ((vertexFormatHigh >> 28U) & 0xFU) + 1U);
            const uint32_t attributeMask = (vertexFormatHigh >> 16U) & 0xFFFU;
            for (size_t index = 0; index < 8U; ++index) {
                const uint32_t descriptor = vertexFormatLow >> (index * 4U);
                auto& attribute = vertex.Attributes[index];
                attribute.Format =
                    static_cast<Sm3dlPicaVertexFormat>(descriptor & 3U);
                attribute.ComponentCount =
                    static_cast<uint8_t>(((descriptor >> 2U) & 3U) + 1U);
                attribute.Default = (attributeMask & (1U << index)) != 0U;
            }
            for (size_t index = 8U; index < 16U; ++index) {
                const uint32_t descriptor =
                    vertexFormatHigh >> ((index - 8U) * 4U);
                auto& attribute = vertex.Attributes[index];
                attribute.Format =
                    static_cast<Sm3dlPicaVertexFormat>(descriptor & 3U);
                attribute.ComponentCount =
                    static_cast<uint8_t>(((descriptor >> 2U) & 3U) + 1U);
                attribute.Default =
                    index >= 12U || (attributeMask & (1U << index)) != 0U;
            }
            const uint32_t* p = page16 + 3U;
            for (size_t loaderIndex = 0; loaderIndex < 9U;
                 ++loaderIndex, p += 3U) {
                decodeLoader(vertex.Loaders[loaderIndex], p[0], p[1], p[2]);
            }
        }
        decodeLoader(vertex.Loaders[9], page16[30U], page16[31U], page17[0U]);
        decodeLoader(vertex.Loaders[10], page17[1U], page17[2U], page17[3U]);
        decodeLoader(vertex.Loaders[11], page17[4U], page17[5U], page17[6U]);
        vertex.Indexed = indexed;
        vertex.IndicesAre16Bit = (indexArrayReg & 0x80000000U) != 0U;
        vertex.IndexPhysicalAddress = indexPhysicalAddress;
        vertex.VertexCount = page17[kVertexCountRegister & 31U];
        vertex.VertexOffset = page17[kVertexOffsetRegister & 31U];
        state.ShaderInterface.GeometryShaderEnabled =
            (page17[kUseGeometryShaderRegister & 31U] & 3U) == 2U;
    } else {
        state.VertexInput.Indexed = indexed;
    }

    if ((dirtyGroups & kTextures) != 0U) {
        const uint32_t* page4 = RegisterPagePtr(registers, 0x080U >> 5U);
        const uint32_t textureMainConfig = page4[kTextureMainConfigRegister & 31U];
        PopulateTextureFromPage4(page4, textureMainConfig, 0U, state.Textures[0]);
        PopulateTextureFromPage4(page4, textureMainConfig, 1U, state.Textures[1]);
        PopulateTextureFromPage4(page4, textureMainConfig, 2U, state.Textures[2]);
        state.Texture2UsesCoordinate1 = (textureMainConfig & (1U << 13U)) != 0U;
    }

    if (dirtyFbOut) {
        auto& framebuffer = state.Framebuffer;
        framebuffer.ColorPhysicalAddress =
            DecodeScaledAddress(page8[kFramebufferColorAddressRegister & 31U]);
        framebuffer.DepthPhysicalAddress =
            DecodeScaledAddress(page8[kFramebufferDepthAddressRegister & 31U]);
        const uint32_t dimensions = page8[kFramebufferDimensionsRegister & 31U];
        framebuffer.Width = static_cast<uint16_t>(dimensions & 0x7FFU);
        framebuffer.Height =
            static_cast<uint16_t>(((dimensions >> 12U) & 0x3FFU) + 1U);
        framebuffer.Flipped = (dimensions & (1U << 24U)) == 0U;
        framebuffer.ColorFormat = colorFormat;
        framebuffer.DepthFormat = depthFormat;
        framebuffer.ColorWriteEnabled =
            (page8[kFramebufferAllowColorWriteRegister & 31U] & 0xFU) != 0U;
        framebuffer.DepthStencilWriteEnabled =
            (page8[kFramebufferAllowDepthWriteRegister & 31U] & 3U) != 0U;

        auto& output = state.OutputMerger;
        output.FragmentOperationMode = fragmentOperationMode;
        output.Blend.Enabled = (fragmentOperation & (1U << 8U)) != 0U;
        output.Blend.ColorEquation =
            static_cast<Sm3dlPicaBlendEquation>(colorEquation);
        output.Blend.AlphaEquation =
            static_cast<Sm3dlPicaBlendEquation>(alphaEquation);
        output.Blend.SourceColor = static_cast<Sm3dlPicaBlendFactor>(srcColor);
        output.Blend.DestinationColor =
            static_cast<Sm3dlPicaBlendFactor>(dstColor);
        output.Blend.SourceAlpha = static_cast<Sm3dlPicaBlendFactor>(srcAlpha);
        output.Blend.DestinationAlpha =
            static_cast<Sm3dlPicaBlendFactor>(dstAlpha);
        output.Blend.ConstantColor =
            DecodeColor(page8[kBlendConstantRegister & 31U]);
        output.LogicOperation = static_cast<Sm3dlPicaLogicOperation>(
            page8[kLogicOperationRegister & 31U] & 0xFU);
        const uint32_t depthColorMask = page8[kDepthColorMaskRegister & 31U];
        output.ColorWriteMask = framebuffer.ColorWriteEnabled
                                    ? static_cast<uint8_t>(
                                          (depthColorMask >> 8U) & 0xFU)
                                    : 0U;

        const bool requestedDepthTest = (depthColorMask & 1U) != 0U;
        const bool requestedDepthWrite = (depthColorMask & (1U << 12U)) != 0U;
        output.Depth.TestEnabled = requestedDepthTest || requestedDepthWrite;
        output.Depth.WriteEnabled =
            framebuffer.DepthStencilWriteEnabled && requestedDepthWrite;
        output.Depth.Compare =
            requestedDepthTest
                ? static_cast<Sm3dlPicaCompareFunction>(
                      (depthColorMask >> 4U) & 7U)
                : Sm3dlPicaCompareFunction::Always;

        const uint32_t stencilFunction = page8[kStencilFunctionRegister & 31U];
        const uint32_t stencilOperation = page8[kStencilOperationRegister & 31U];
        auto& stencil = output.Stencil;
        stencil.Enabled = (stencilFunction & 1U) != 0U &&
                          framebuffer.DepthFormat == 3U;
        stencil.Compare = static_cast<Sm3dlPicaCompareFunction>(
            (stencilFunction >> 4U) & 7U);
        stencil.WriteMask = framebuffer.DepthStencilWriteEnabled
                                ? static_cast<uint8_t>(
                                      (stencilFunction >> 8U) & 0xFFU)
                                : 0U;
        stencil.Reference = static_cast<uint8_t>(
            (stencilFunction >> 16U) & 0xFFU);
        stencil.CompareMask = static_cast<uint8_t>(
            (stencilFunction >> 24U) & 0xFFU);
        stencil.Fail = static_cast<Sm3dlPicaStencilAction>(
            stencilOperation & 7U);
        stencil.DepthFail = static_cast<Sm3dlPicaStencilAction>(
            (stencilOperation >> 4U) & 7U);
        stencil.Pass = static_cast<Sm3dlPicaStencilAction>(
            (stencilOperation >> 8U) & 7U);
    }

    if (dirtyVpScissor) {
        state.CullMode = static_cast<Sm3dlPicaCullMode>(cullMode);
        auto& viewport = state.Viewport;
        viewport.HalfWidth =
            DecodeFloat24(page2[kViewportHalfWidthRegister & 31U] & 0xFFFFFFU);
        viewport.HalfHeight =
            DecodeFloat24(page2[kViewportHalfHeightRegister & 31U] & 0xFFFFFFU);
        viewport.DepthRange =
            DecodeFloat24(page2[kViewportDepthRangeRegister & 31U] & 0xFFFFFFU);
        viewport.NearPlane =
            DecodeFloat24(page2[kViewportNearPlaneRegister & 31U] & 0xFFFFFFU);
        const uint32_t viewportCorner = page3[kViewportCornerRegister & 31U];
        viewport.CornerX = DecodeSigned10(viewportCorner);
        viewport.CornerY = DecodeSigned10(viewportCorner >> 16U);
        viewport.ZBuffering = (page3[kDepthMapRegister & 31U] & 1U) != 0U;
        viewport.WidePlacement = 0U;
        viewport.NoPlacementGlide = false;
        viewport.WideCanvasShift = 0.0F;
        viewport.BottomScrimAlpha = 0.0F;
        viewport.BottomScrimHeightFrac = 0.0F;
        viewport.GlyphOutline = 0.0F;
        viewport.GlyphOutlineGain = 1.0F;
        viewport.SubpixelShiftX = 0.0F;
        viewport.SubpixelShiftY = 0.0F;

        auto& scissor = state.Scissor;
        scissor.Mode = static_cast<Sm3dlPicaScissorMode>(scissorMode);
        const uint32_t scissorBegin = page3[kScissorBeginRegister & 31U];
        const uint32_t scissorEnd = page3[kScissorEndRegister & 31U];
        scissor.X1 = static_cast<uint16_t>(scissorBegin & 0x3FFU);
        scissor.Y1 = static_cast<uint16_t>((scissorBegin >> 16U) & 0x3FFU);
        scissor.X2 = static_cast<uint16_t>(scissorEnd & 0x3FFU);
        scissor.Y2 = static_cast<uint16_t>((scissorEnd >> 16U) & 0x3FFU);
    }

    if ((dirtyGroups & kShaderInterface) != 0U) {
        const uint32_t* page21 = RegisterPagePtr(registers, 0x2A0U >> 5U);
        auto& shader = state.ShaderInterface;
        shader.VertexMainOffset = static_cast<uint16_t>(
            page21[kVertexShaderMainOffsetRegister & 31U] & 0xFFFFU);
        shader.MaximumInputAttribute = static_cast<uint8_t>(
            page21[kVertexShaderInputConfigRegister & 31U] & 0xFU);
        Unpack8Nibbles(page21[kVertexShaderInputMapLowRegister & 31U],
                       shader.InputRegisterByAttribute.data());
        Unpack8Nibbles(page21[kVertexShaderInputMapHighRegister & 31U],
                       shader.InputRegisterByAttribute.data() + 8U);
        shader.OutputMask = static_cast<uint16_t>(
            page21[kVertexShaderOutputMaskRegister & 31U] & 0xFFFFU);
    }

    if ((dirtyGroups & kTopology) != 0U) {
        const uint32_t* page18 = RegisterPagePtr(registers, 0x240U >> 5U);
        state.Topology = static_cast<Sm3dlPicaPrimitiveTopology>(
            (page18[kTriangleTopologyRegister & 31U] >> 8U) & 3U);
    }

    state.FlatRows = {};
    return true;
}
} // namespace

bool DecodeSm3dlPicaDrawState(const std::array<uint32_t, 0x300>& registers,
                              bool indexed,
                              Sm3dlPicaDecodedDrawState& state,
                              std::string* error) {
    return DecodeSm3dlPicaDrawStateImpl(
        registers, indexed, Sm3dlPicaDrawStateDirtyGroup::kAll, state, error);
}

bool DecodeSm3dlPicaDrawState(Fast::Renderer3ds::PicaPagedRegisterView registers,
                              bool indexed,
                              Sm3dlPicaDecodedDrawState& state,
                              std::string* error) {
    if (!registers.Valid()) {
        SetError(error, "PICA register view is invalid");
        return false;
    }
    return DecodeSm3dlPicaDrawStateImpl(
        registers, indexed, Sm3dlPicaDrawStateDirtyGroup::kAll, state, error);
}

bool DecodeSm3dlPicaDrawState(const Sm3dlPicaDrawPacket& packet,
                              Sm3dlPicaDecodedDrawState& state,
                              std::string* error) {
    return DecodeSm3dlPicaDrawState(
        static_cast<Fast::Renderer3ds::PicaPagedRegisterView>(packet.Registers),
        packet.Indexed, state, error);
}

bool DecodeSm3dlPicaDrawStatePartial(
    const std::array<uint32_t, 0x300>& registers, bool indexed,
    uint8_t dirtyGroups, Sm3dlPicaDecodedDrawState& state,
    std::string* error) {
    return DecodeSm3dlPicaDrawStateImpl(
        registers, indexed, dirtyGroups, state, error);
}

bool DecodeSm3dlPicaDrawStatePartial(
    Fast::Renderer3ds::PicaPagedRegisterView registers, bool indexed,
    uint8_t dirtyGroups, Sm3dlPicaDecodedDrawState& state,
    std::string* error) {
    if (!registers.Valid()) {
        SetError(error, "PICA register view is invalid");
        return false;
    }
    return DecodeSm3dlPicaDrawStateImpl(
        registers, indexed, dirtyGroups, state, error);
}

} // namespace Sm3dlNativeGame
