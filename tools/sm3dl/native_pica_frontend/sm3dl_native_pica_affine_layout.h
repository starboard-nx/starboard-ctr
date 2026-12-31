#pragma once

#include "sm3dl_native_pica_draw_state.h"
#include "fast/renderer3ds/pica_affine_uniform_layout.h"
#include "fast/renderer3ds/pica_vertex_program.h"

namespace Sm3dlNativeGame {

inline constexpr Fast::Renderer3ds::PicaAffineUniformLayout kSm3dlCmbAffineLayout{
    {4U, 1U}, {20U, 10U}};

// Tangent-extended 507-word, 75-swizzle CMB vertex shader: c4..c6 model-view,
// c20..c67 16-slot bone palette, v7 bone indices, c91.w influence count.
inline constexpr Fast::Renderer3ds::PicaAffineUniformLayout kSm3dlCmbExtendedAffineLayout{
    {4U, 1U}, {20U, 16U}};

inline constexpr bool IsSm3dlCmbAffineLayout(
    const Fast::Renderer3ds::PicaAffineUniformLayout& layout) noexcept {
    return layout == kSm3dlCmbAffineLayout || layout == kSm3dlCmbExtendedAffineLayout;
}

inline constexpr bool IsSm3dlCmbExtendedAffineLayout(
    const Fast::Renderer3ds::PicaAffineUniformLayout& layout) noexcept {
    return layout == kSm3dlCmbExtendedAffineLayout;
}

// Original CmbVShader.shbin, SHA256
// 1125cfb9193e6c605ae4a3f8a80accdae948af2fb35bbaf432ef426e66de076a,
// plus its tangent-extended 507-word, 75-swizzle CMB sibling.
// All entry-0 branches/calls end inside these prefixes; unused upload tails
// may retain another program. Entry, code AND operands are mandatory.
inline Fast::Renderer3ds::PicaAffineUniformLayout DescribeSm3dlAffineUniforms(
    const Sm3dlPicaDrawPacket& packet, const Sm3dlPicaDecodedDrawState& state) {
    using namespace Fast::Renderer3ds;
    constexpr PicaShaderSourceIdentity code{305449005829121044ULL, 5924619242408287756ULL, 1240ULL};
    constexpr PicaShaderSourceIdentity operands{12282991529206199656ULL, 3035664946662145040ULL, 216ULL};
    constexpr PicaShaderSourceIdentity extCode{16409897063030600279ULL, 10771426951278110499ULL, 2028ULL};
    constexpr PicaShaderSourceIdentity extOperands{16118985823656470646ULL, 983198199795142074ULL, 300ULL};
    const auto& shader = packet.VertexShader;
    if (state.ShaderInterface.GeometryShaderEnabled || state.ShaderInterface.VertexMainOffset != 0U ||
        shader.ProgramWordCount > shader.Program.size() ||
        shader.SwizzleWordCount > shader.Swizzles.size()) {
        return {};
    }
    if (shader.ProgramWordCount >= 310U && shader.SwizzleWordCount >= 54U &&
        IdentifyPicaProgramWords({shader.Program.data(), 310U}) == code &&
        IdentifyPicaProgramWords({shader.Swizzles.data(), 54U}) == operands) {
        return kSm3dlCmbAffineLayout;
    }
    if (shader.ProgramWordCount >= 507U && shader.SwizzleWordCount >= 75U &&
        IdentifyPicaProgramWords({shader.Program.data(), 507U}) == extCode &&
        IdentifyPicaProgramWords({shader.Swizzles.data(), 75U}) == extOperands) {
        return kSm3dlCmbExtendedAffineLayout;
    }
    return {};
}

} // namespace Sm3dlNativeGame
