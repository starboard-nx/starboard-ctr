#pragma once

#include "sm3dl_native_pica_frontend.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace Sm3dlNativeGame {

enum class Sm3dlPicaVertexFormat : uint8_t {
    SignedByte = 0,
    UnsignedByte = 1,
    SignedShort = 2,
    Float = 3,
};

enum class Sm3dlPicaPrimitiveTopology : uint8_t {
    TriangleList = 0,
    TriangleStrip = 1,
    TriangleFan = 2,
    GeometryShader = 3,
};

enum class Sm3dlPicaCullMode : uint8_t {
    KeepAll = 0,
    KeepClockwise = 1,
    KeepCounterClockwise = 2,
};

enum class Sm3dlPicaScissorMode : uint8_t {
    Disabled = 0,
    Exclude = 1,
    Include = 3,
};

enum class Sm3dlPicaCompareFunction : uint8_t {
    Never = 0,
    Always = 1,
    Equal = 2,
    NotEqual = 3,
    Less = 4,
    LessOrEqual = 5,
    Greater = 6,
    GreaterOrEqual = 7,
};

enum class Sm3dlPicaStencilAction : uint8_t {
    Keep = 0,
    Zero = 1,
    Replace = 2,
    Increment = 3,
    Decrement = 4,
    Invert = 5,
    IncrementWrap = 6,
    DecrementWrap = 7,
};

enum class Sm3dlPicaBlendEquation : uint8_t {
    Add = 0,
    Subtract = 1,
    ReverseSubtract = 2,
    Minimum = 3,
    Maximum = 4,
};

enum class Sm3dlPicaBlendFactor : uint8_t {
    Zero = 0,
    One = 1,
    SourceColor = 2,
    OneMinusSourceColor = 3,
    DestinationColor = 4,
    OneMinusDestinationColor = 5,
    SourceAlpha = 6,
    OneMinusSourceAlpha = 7,
    DestinationAlpha = 8,
    OneMinusDestinationAlpha = 9,
    ConstantColor = 10,
    OneMinusConstantColor = 11,
    ConstantAlpha = 12,
    OneMinusConstantAlpha = 13,
    SourceAlphaSaturate = 14,
};

enum class Sm3dlPicaLogicOperation : uint8_t {
    Clear = 0,
    And = 1,
    AndReverse = 2,
    Copy = 3,
    Set = 4,
    CopyInverted = 5,
    NoOp = 6,
    Invert = 7,
    Nand = 8,
    Or = 9,
    Nor = 10,
    Xor = 11,
    Equivalent = 12,
    AndInverted = 13,
    OrReverse = 14,
    OrInverted = 15,
};

inline constexpr Sm3dlPicaUninitializedTag kSm3dlPicaUninitialized{};

struct Sm3dlPicaVertexAttributeState {
    constexpr Sm3dlPicaVertexAttributeState() noexcept
        : Format(Sm3dlPicaVertexFormat::SignedByte),
          ComponentCount(1),
          Default(true) {}
    constexpr Sm3dlPicaVertexAttributeState(Sm3dlPicaVertexFormat format,
                                            uint8_t componentCount,
                                            bool isDefault) noexcept
        : Format(format), ComponentCount(componentCount), Default(isDefault) {}
    explicit Sm3dlPicaVertexAttributeState(Sm3dlPicaUninitializedTag) noexcept {}

    Sm3dlPicaVertexFormat Format;
    uint8_t ComponentCount;
    bool Default;
};

struct Sm3dlPicaVertexLoaderState {
    uint32_t DataOffset;
    uint32_t PhysicalAddress;
    uint8_t ByteStride;
    uint8_t ComponentCount;
    std::array<uint8_t, 12> Components;
};

struct Sm3dlPicaVertexInputState {
    Sm3dlPicaVertexInputState() noexcept
        : PhysicalBaseAddress(0),
          AttributeCount(0),
          Attributes{},
          Loaders{},
          Indexed(false),
          IndicesAre16Bit(false),
          IndexPhysicalAddress(0),
          VertexCount(0),
          VertexOffset(0) {}
    explicit Sm3dlPicaVertexInputState(Sm3dlPicaUninitializedTag tag) noexcept
        : Attributes{
              Sm3dlPicaVertexAttributeState(tag), Sm3dlPicaVertexAttributeState(tag),
              Sm3dlPicaVertexAttributeState(tag), Sm3dlPicaVertexAttributeState(tag),
              Sm3dlPicaVertexAttributeState(tag), Sm3dlPicaVertexAttributeState(tag),
              Sm3dlPicaVertexAttributeState(tag), Sm3dlPicaVertexAttributeState(tag),
              Sm3dlPicaVertexAttributeState(tag), Sm3dlPicaVertexAttributeState(tag),
              Sm3dlPicaVertexAttributeState(tag), Sm3dlPicaVertexAttributeState(tag),
              Sm3dlPicaVertexAttributeState(tag), Sm3dlPicaVertexAttributeState(tag),
              Sm3dlPicaVertexAttributeState(tag), Sm3dlPicaVertexAttributeState(tag)} {}

    uint32_t PhysicalBaseAddress;
    uint8_t AttributeCount;
    std::array<Sm3dlPicaVertexAttributeState, 16> Attributes;
    std::array<Sm3dlPicaVertexLoaderState, 12> Loaders;
    bool Indexed;
    bool IndicesAre16Bit;
    uint32_t IndexPhysicalAddress;
    uint32_t VertexCount;
    uint32_t VertexOffset;
};

struct Sm3dlPicaTextureState {
    constexpr Sm3dlPicaTextureState() noexcept
        : Enabled(false),
          Width(0),
          Height(0),
          PhysicalAddress(0),
          Format(0),
          Type(0),
          WrapS(0),
          WrapT(0),
          MinLinear(false),
          MagLinear(false),
          MipLinear(false),
          LodBiasRaw(0),
          MinMipLevel(0),
          MaxMipLevel(0),
          BorderColor(0) {}
    explicit Sm3dlPicaTextureState(Sm3dlPicaUninitializedTag) noexcept {}

    bool Enabled;
    uint16_t Width;
    uint16_t Height;
    uint32_t PhysicalAddress;
    uint8_t Format;
    uint8_t Type;
    uint8_t WrapS;
    uint8_t WrapT;
    bool MinLinear;
    bool MagLinear;
    bool MipLinear;
    int16_t LodBiasRaw;
    uint8_t MinMipLevel;
    uint8_t MaxMipLevel;
    uint32_t BorderColor;
};

uint8_t Sm3dlPicaTextureMipLevelCount(
    const Sm3dlPicaTextureState& texture) noexcept;

std::optional<size_t> Sm3dlPicaTextureMipLevelByteSize(
    const Sm3dlPicaTextureState& texture, uint8_t level) noexcept;

std::optional<size_t> Sm3dlPicaTextureMipChainByteSize(
    const Sm3dlPicaTextureState& texture) noexcept;

struct Sm3dlPicaFramebufferState {
    Sm3dlPicaFramebufferState() noexcept
        : ColorPhysicalAddress(0),
          DepthPhysicalAddress(0),
          Width(0),
          Height(0),
          ColorFormat(0),
          DepthFormat(0),
          Flipped(false),
          ColorWriteEnabled(false),
          DepthStencilWriteEnabled(false) {}
    explicit Sm3dlPicaFramebufferState(Sm3dlPicaUninitializedTag) noexcept {}

    uint32_t ColorPhysicalAddress;
    uint32_t DepthPhysicalAddress;
    uint16_t Width;
    uint16_t Height;
    uint8_t ColorFormat;
    uint8_t DepthFormat;
    bool Flipped;
    bool ColorWriteEnabled;
    bool DepthStencilWriteEnabled;
};

struct Sm3dlPicaViewportState {
    Sm3dlPicaViewportState() noexcept
        : HalfWidth(0.0F),
          HalfHeight(0.0F),
          DepthRange(0.0F),
          NearPlane(0.0F),
          CornerX(0),
          CornerY(0),
          ZBuffering(false),
          WidePlacement(0),
          NoPlacementGlide(false),
          WideCanvasShift(0.0F),
          BottomScrimAlpha(0.0F),
          BottomScrimHeightFrac(0.0F),
          GlyphOutline(0.0F),
          GlyphOutlineGain(1.0F),
          SubpixelShiftX(0.0F),
          SubpixelShiftY(0.0F) {}
    explicit Sm3dlPicaViewportState(Sm3dlPicaUninitializedTag) noexcept {}

    float HalfWidth;
    float HalfHeight;
    float DepthRange;
    float NearPlane;
    int16_t CornerX;
    int16_t CornerY;
    bool ZBuffering;
    // Placement on a widened (widescreen) top-screen target, chosen by the
    // single-screen composer (PicaDrawView::WidescreenPlacement): 0 = the
    // backend's rules, 1 = stretched like the scene, 2 = native proportions
    // on a canvas moved along the target's Y by WideCanvasShift (-1 = at
    // Y 0, 0 = centred, +1 = at the end). Not PICA state.
    uint8_t WidePlacement;
    // When true, 60 Hz visual-frame interpolation snaps viewport placement
    // (CornerX/CornerY/WideCanvasShift) directly to the current step rather
    // than gliding halfway on in-between frames (used for atomic bottom-aligned
    // multi-line subtitle blocks so existing lines never split from new lines).
    bool NoPlacementGlide;
    float WideCanvasShift;
    // Optional pre-draw bottom cinema gradient scrim rendered directly into
    // the active PICA color target strictly before this draw executes (used
    // behind lifted lower-screen caption strips so glyphs stay full brightness).
    float BottomScrimAlpha;
    float BottomScrimHeightFrac;
    // Width, in guest pixels, of a dark outline drawn under this draw from
    // its own coverage (0 = none): the draw is repeated around its position
    // darkening the target by its alpha. For alpha-blended text lifted onto
    // a picture it was not designed to sit on.
    float GlyphOutline;
    float GlyphOutlineGain;
    // Fractional native-pixel viewport origin adjustment (added to CornerX /
    // CornerY when converting to float draw viewports) so fullscreen quads
    // pre-shifted by <=0.5 native pixels for 1x PICA rasterization still cover
    // every outer pixel at high internal resolution scales.
    float SubpixelShiftX;
    float SubpixelShiftY;
};

struct Sm3dlPicaScissorState {
    Sm3dlPicaScissorState() noexcept
        : Mode(Sm3dlPicaScissorMode::Disabled), X1(0), Y1(0), X2(0), Y2(0) {}
    explicit Sm3dlPicaScissorState(Sm3dlPicaUninitializedTag) noexcept {}

    Sm3dlPicaScissorMode Mode;
    uint16_t X1;
    uint16_t Y1;
    uint16_t X2;
    uint16_t Y2;
};

// The scissor of a draw whose viewport `from` was replaced by `to` (an
// element of the lower screen that the single-screen composer moves to the
// upper image): the same rectangle relative to the viewport, with its edges
// rounded outwards and cut to the PICA range. On a 3DS the game's scissor
// (the lower screen's part of the target) clips what such a draw puts
// outside its screen; the moved rectangle clips the same on the upper image.
// Only an Include scissor is moved; anything else stays disabled, and so
// does a rectangle that ends up empty (the draw is then entirely outside).
[[nodiscard]] inline Sm3dlPicaScissorState MoveSm3dlPicaScissor(const Sm3dlPicaScissorState& guest,
                                                                const Sm3dlPicaViewportState& from,
                                                                const Sm3dlPicaViewportState& to) noexcept {
    Sm3dlPicaScissorState moved;
    if (guest.Mode != Sm3dlPicaScissorMode::Include || guest.X2 < guest.X1 || guest.Y2 < guest.Y1 ||
        !(from.HalfWidth > 0.0F) || !(from.HalfHeight > 0.0F) || !(to.HalfWidth > 0.0F) || !(to.HalfHeight > 0.0F)) {
        return moved;
    }
    const auto map = [](float edge, float fromCorner, float fromHalf, float toCorner, float toHalf) {
        return toCorner + (edge - fromCorner) * (toHalf / fromHalf);
    };
    const float left = map(static_cast<float>(guest.X1), static_cast<float>(from.CornerX), from.HalfWidth,
                           static_cast<float>(to.CornerX), to.HalfWidth);
    const float right = map(static_cast<float>(guest.X2) + 1.0F, static_cast<float>(from.CornerX), from.HalfWidth,
                            static_cast<float>(to.CornerX), to.HalfWidth);
    const float top = map(static_cast<float>(guest.Y1), static_cast<float>(from.CornerY), from.HalfHeight,
                          static_cast<float>(to.CornerY), to.HalfHeight);
    const float bottom = map(static_cast<float>(guest.Y2) + 1.0F, static_cast<float>(from.CornerY), from.HalfHeight,
                             static_cast<float>(to.CornerY), to.HalfHeight);
    constexpr float kLast = 1023.0F;
    const float x1 = left <= 0.0F ? 0.0F : static_cast<float>(static_cast<int32_t>(left));
    const float y1 = top <= 0.0F ? 0.0F : static_cast<float>(static_cast<int32_t>(top));
    // The last included line: one before the outward-rounded far edge.
    const auto lastLine = [](float edge) {
        const float whole = static_cast<float>(static_cast<int32_t>(edge));
        return (whole < edge ? whole + 1.0F : whole) - 1.0F;
    };
    const float x2 = right > kLast + 1.0F ? kLast : lastLine(right);
    const float y2 = bottom > kLast + 1.0F ? kLast : lastLine(bottom);
    if (x2 < x1 || y2 < y1 || x1 > kLast || y1 > kLast) {
        return moved;
    }
    moved.Mode = Sm3dlPicaScissorMode::Include;
    moved.X1 = static_cast<uint16_t>(x1);
    moved.Y1 = static_cast<uint16_t>(y1);
    moved.X2 = static_cast<uint16_t>(x2);
    moved.Y2 = static_cast<uint16_t>(y2);
    return moved;
}

struct Sm3dlPicaStencilState {
    Sm3dlPicaStencilState() noexcept
        : Enabled(false),
          Compare(Sm3dlPicaCompareFunction::Always),
          Reference(0),
          CompareMask(0),
          WriteMask(0),
          Fail(Sm3dlPicaStencilAction::Keep),
          DepthFail(Sm3dlPicaStencilAction::Keep),
          Pass(Sm3dlPicaStencilAction::Keep) {}
    explicit Sm3dlPicaStencilState(Sm3dlPicaUninitializedTag) noexcept {}

    bool Enabled;
    Sm3dlPicaCompareFunction Compare;
    uint8_t Reference;
    uint8_t CompareMask;
    uint8_t WriteMask;
    Sm3dlPicaStencilAction Fail;
    Sm3dlPicaStencilAction DepthFail;
    Sm3dlPicaStencilAction Pass;
};

struct Sm3dlPicaDepthState {
    Sm3dlPicaDepthState() noexcept
        : TestEnabled(false),
          WriteEnabled(false),
          Compare(Sm3dlPicaCompareFunction::Always) {}
    explicit Sm3dlPicaDepthState(Sm3dlPicaUninitializedTag) noexcept {}

    bool TestEnabled;
    bool WriteEnabled;
    Sm3dlPicaCompareFunction Compare;
};

struct Sm3dlPicaBlendState {
    Sm3dlPicaBlendState() noexcept
        : Enabled(false),
          ColorEquation(Sm3dlPicaBlendEquation::Add),
          AlphaEquation(Sm3dlPicaBlendEquation::Add),
          SourceColor(Sm3dlPicaBlendFactor::One),
          DestinationColor(Sm3dlPicaBlendFactor::Zero),
          SourceAlpha(Sm3dlPicaBlendFactor::One),
          DestinationAlpha(Sm3dlPicaBlendFactor::Zero),
          ConstantColor{} {}
    explicit Sm3dlPicaBlendState(Sm3dlPicaUninitializedTag) noexcept {}

    bool Enabled;
    Sm3dlPicaBlendEquation ColorEquation;
    Sm3dlPicaBlendEquation AlphaEquation;
    Sm3dlPicaBlendFactor SourceColor;
    Sm3dlPicaBlendFactor DestinationColor;
    Sm3dlPicaBlendFactor SourceAlpha;
    Sm3dlPicaBlendFactor DestinationAlpha;
    std::array<float, 4> ConstantColor;
};

struct Sm3dlPicaOutputMergerState {
    Sm3dlPicaOutputMergerState() noexcept
        : FragmentOperationMode(0),
          ColorWriteMask(0),
          LogicOperation(Sm3dlPicaLogicOperation::Copy),
          Depth(),
          Stencil(),
          Blend() {}
    explicit Sm3dlPicaOutputMergerState(Sm3dlPicaUninitializedTag tag) noexcept
        : Depth(tag), Stencil(tag), Blend(tag) {}

    uint8_t FragmentOperationMode;
    uint8_t ColorWriteMask;
    Sm3dlPicaLogicOperation LogicOperation;
    Sm3dlPicaDepthState Depth;
    Sm3dlPicaStencilState Stencil;
    Sm3dlPicaBlendState Blend;
};

struct Sm3dlPicaShaderInterfaceState {
    Sm3dlPicaShaderInterfaceState() noexcept
        : GeometryShaderEnabled(false),
          VertexMainOffset(0),
          MaximumInputAttribute(0),
          InputRegisterByAttribute{},
          OutputMask(0) {}
    explicit Sm3dlPicaShaderInterfaceState(Sm3dlPicaUninitializedTag) noexcept {}

    bool GeometryShaderEnabled;
    uint16_t VertexMainOffset;
    uint8_t MaximumInputAttribute;
    std::array<uint8_t, 16> InputRegisterByAttribute;
    uint16_t OutputMask;
};

// Facts the single-screen composer measured for a draw of the 2D layer
// (config/interp_flat), not PICA state: the vertex program was run on the
// CPU for every vertex of the draw with row tracking
// (PicaVertexProgramCpuTaint). Bit n of word n / 64 = float uniform row n.
struct Sm3dlPicaFlatRowFacts {
    Sm3dlPicaFlatRowFacts() noexcept
        : PositionOnly{},
          ColorOnly{},
          Read{},
          Discrete{},
          IndexedRead{},
          DiscreteComponentMasks{},
          ComponentMasksKnown(false),
          Known(false) {}
    explicit Sm3dlPicaFlatRowFacts(Sm3dlPicaUninitializedTag) noexcept {}

    // Rows the clip position of every vertex is computed from (the draw's
    // transform, not the rows of one glyph or corner) that feed nothing
    // else: no other output, no address register, no branch condition.
    std::array<uint64_t, 2> PositionOnly;
    // Rows that feed only vertex colour / alpha outputs (semantics 8-11) and
    // never feed position, texture coordinates, address registers, or branches.
    std::array<uint64_t, 2> ColorOnly;
    // Every row the program read.
    std::array<uint64_t, 2> Read;
    // Rows that reached an address register or a branch condition.
    std::array<uint64_t, 2> Discrete;
    // Rows read through an address register (MOVA-indexed 2D pane transform
    // table such as nw::lyt c32..c95 in PICA WZYX [t, m2, m1, m0] order).
    std::array<uint64_t, 2> IndexedRead;
    // Optional per-component masks for rows in Discrete (low nibble = discrete
    // components 0..3, high nibble = color-only components 0..3).
    std::array<uint8_t, 96> DiscreteComponentMasks;
    bool ComponentMasksKnown;
    bool Known;
};

struct Sm3dlPicaDecodedDrawState {
    Sm3dlPicaDecodedDrawState() noexcept
        : VertexInput(),
          Textures{},
          Texture2UsesCoordinate1(false),
          Framebuffer(),
          Viewport(),
          Scissor(),
          CullMode(Sm3dlPicaCullMode::KeepAll),
          OutputMerger(),
          ShaderInterface(),
          Topology(Sm3dlPicaPrimitiveTopology::TriangleList),
          FlatRows() {}
    explicit Sm3dlPicaDecodedDrawState(Sm3dlPicaUninitializedTag tag) noexcept
        : VertexInput(tag),
          Textures{Sm3dlPicaTextureState(tag), Sm3dlPicaTextureState(tag),
                   Sm3dlPicaTextureState(tag)},
          Framebuffer(tag),
          Viewport(tag),
          Scissor(tag),
          OutputMerger(tag),
          ShaderInterface(tag),
          FlatRows(tag) {}

    Sm3dlPicaVertexInputState VertexInput;
    std::array<Sm3dlPicaTextureState, 3> Textures;
    bool Texture2UsesCoordinate1;
    Sm3dlPicaFramebufferState Framebuffer;
    Sm3dlPicaViewportState Viewport;
    Sm3dlPicaScissorState Scissor;
    Sm3dlPicaCullMode CullMode;
    Sm3dlPicaOutputMergerState OutputMerger;
    Sm3dlPicaShaderInterfaceState ShaderInterface;
    Sm3dlPicaPrimitiveTopology Topology;
    Sm3dlPicaFlatRowFacts FlatRows;
};

namespace Sm3dlPicaDrawStateDirtyGroup {
inline constexpr uint8_t kViewportScissor = 1U << 0U;   // pages 2, 3
inline constexpr uint8_t kTextures = 1U << 1U;          // page 4
inline constexpr uint8_t kFramebufferOutput = 1U << 2U; // page 8
inline constexpr uint8_t kVertexPage16 = 1U << 3U;      // page 16
inline constexpr uint8_t kVertexPage17 = 1U << 4U;      // page 17
inline constexpr uint8_t kVertexInput = kVertexPage16 | kVertexPage17;
inline constexpr uint8_t kTopology = 1U << 5U;          // page 18
inline constexpr uint8_t kShaderInterface = 1U << 6U;   // page 21
inline constexpr uint8_t kAll = 0x7FU;
} // namespace Sm3dlPicaDrawStateDirtyGroup

bool DecodeSm3dlPicaDrawState(const std::array<uint32_t, 0x300>& registers,
                              bool indexed,
                              Sm3dlPicaDecodedDrawState& state,
                              std::string* error = nullptr);

bool DecodeSm3dlPicaDrawState(Fast::Renderer3ds::PicaPagedRegisterView registers,
                              bool indexed,
                              Sm3dlPicaDecodedDrawState& state,
                              std::string* error = nullptr);

bool DecodeSm3dlPicaDrawState(const Sm3dlPicaDrawPacket& packet,
                              Sm3dlPicaDecodedDrawState& state,
                              std::string* error = nullptr);

bool DecodeSm3dlPicaDrawStatePartial(
    const std::array<uint32_t, 0x300>& registers, bool indexed,
    uint8_t dirtyGroups, Sm3dlPicaDecodedDrawState& state,
    std::string* error = nullptr);

bool DecodeSm3dlPicaDrawStatePartial(
    Fast::Renderer3ds::PicaPagedRegisterView registers, bool indexed,
    uint8_t dirtyGroups, Sm3dlPicaDecodedDrawState& state,
    std::string* error = nullptr);

} // namespace Sm3dlNativeGame
