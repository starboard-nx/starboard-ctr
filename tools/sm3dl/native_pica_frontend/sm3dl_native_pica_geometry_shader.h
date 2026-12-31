#pragma once

// Generic CPU lowering of PICA200 geometry-shader draws into standard
// TriangleList draws with a cached passthrough vertex shader.
//
// PICA200 geometry pipelines execute the vertex shader first, buffer the
// compacted vertex outputs into either GS input registers (Point mode) or GS
// float uniform registers (FixedPrimitive / VariablePrimitive modes), run the
// geometry program (handling SETEMIT / EMIT with triangle winding inversion),
// and feed the compacted GS outputs through GPUREG_SH_OUTMAP_O0..O6 into the
// rasterizer and fragment shader.

#include "pica_vertex_program_cpu.h"
#include "sm3dl_native_pica_draw_state.h"
#include "sm3dl_native_pica_shader_gen.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace Sm3dlNativeGame {

enum class Sm3dlPicaGeometryPipelineMode : uint8_t {
    Point = 0,
    VariablePrimitive = 1,
    FixedPrimitive = 2,
};

struct Sm3dlPicaGeometryPipelineConfig {
    bool UseGeometryShader = false;
    bool VariablePrimitiveFlag = false;
    uint32_t VsOutputCount = 1;
    Sm3dlPicaGeometryPipelineMode Mode = Sm3dlPicaGeometryPipelineMode::Point;
    uint32_t FixedVertexCount = 1;
    uint32_t FixedStride = 1;
    uint32_t FixedStartIndex = 0;
    uint32_t VariableMainVertexCount = 1;
    uint32_t GsInputAttrCount = 1;
    bool GsInputToUniform = false;
    uint32_t GsMainOffset = 0;
    uint64_t GsInputPermutation = 0xFEDCBA9876543210ULL;
    uint16_t GsOutputMask = 0;
    uint16_t VsOutputMask = 0;
    uint32_t OutmapTotal = 0;
    std::array<uint32_t, 7> OutmapRegs{};

    [[nodiscard]] uint32_t CompactGsOutputCount() const noexcept {
        const uint32_t maskCount = static_cast<uint32_t>(std::popcount(GsOutputMask));
        const uint32_t count = OutmapTotal != 0U ? std::min<uint32_t>(std::max(maskCount, OutmapTotal), 7U)
                                                 : std::min<uint32_t>(maskCount, 7U);
        return std::clamp<uint32_t>(count, 1U, 7U);
    }

    [[nodiscard]] uint8_t GsRegisterForAttribute(uint32_t attr) const noexcept {
        return static_cast<uint8_t>((GsInputPermutation >> ((attr & 15U) * 4U)) & 0xFU);
    }
};

struct Sm3dlPicaGeometryLoaderSlice {
    std::span<const uint8_t> Bytes;
    uint32_t FirstElement = 0;
};

[[nodiscard]] inline Sm3dlPicaGeometryPipelineConfig DecodeSm3dlPicaGeometryPipelineConfig(
    const Sm3dlPicaRegisterFile& regs) noexcept {
    Sm3dlPicaGeometryPipelineConfig cfg;
    const uint32_t r229 = regs[0x229U];
    const uint32_t r251 = regs[0x251U];
    const uint32_t r252 = regs[0x252U];
    const uint32_t r254 = regs[0x254U];
    const uint32_t r289 = regs[0x289U];
    cfg.UseGeometryShader = (r229 & 3U) == 2U;
    cfg.VariablePrimitiveFlag = (r229 >> 31U) != 0U;
    cfg.VsOutputCount = (r251 & 0xFU) + 1U;
    cfg.Mode = static_cast<Sm3dlPicaGeometryPipelineMode>(r252 & 0xFFU);
    cfg.FixedVertexCount = ((r252 >> 8U) & 0xFU) + 1U;
    cfg.FixedStride = ((r252 >> 12U) & 0xFU) + 1U;
    cfg.FixedStartIndex = (r252 >> 16U) & 0xFFU;
    cfg.VariableMainVertexCount = r254 + 1U;
    cfg.GsInputAttrCount = (r289 & 0xFU) + 1U;
    cfg.GsInputToUniform = ((r289 >> 8U) & 0xFFU) != 0U;
    cfg.GsMainOffset = regs[0x28AU] & 0xFFFFU;
    cfg.GsInputPermutation = (static_cast<uint64_t>(regs[0x28CU]) << 32U) | regs[0x28BU];
    cfg.GsOutputMask = static_cast<uint16_t>(regs[0x28DU] & 0xFFFFU);
    cfg.VsOutputMask = static_cast<uint16_t>(regs[0x2BDU] & 0xFFFFU);
    cfg.OutmapTotal = std::min<uint32_t>(regs[0x04FU] & 0xFU, 7U);
    for (size_t i = 0U; i < cfg.OutmapRegs.size(); ++i) {
        cfg.OutmapRegs[i] = regs[0x050U + static_cast<uint32_t>(i)];
    }
    return cfg;
}

[[nodiscard]] inline uint64_t ComputeSm3dlPicaGeometryPassthroughVertexKey(
    const Sm3dlPicaGeometryPipelineConfig& cfg,
    bool canonicalizeNormalQuaternion = false,
    bool biasTexcoordV = false) noexcept {
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    uint64_t hash = 0x6773506173733031ULL; // distinct passthrough domain
    const auto mix32 = [&](uint32_t v) noexcept {
        for (unsigned b = 0U; b < 4U; ++b) {
            hash ^= static_cast<uint8_t>(v >> (b * 8U));
            hash *= kFnvPrime;
        }
    };
    const uint32_t compactCount = cfg.CompactGsOutputCount();
    mix32(compactCount);
    for (uint32_t i = 0U; i < compactCount; ++i) {
        mix32(cfg.OutmapRegs[i]);
    }
    if (canonicalizeNormalQuaternion) {
        mix32(0x434E5131U); // "CNQ1"
    }
    if (biasTexcoordV) {
        mix32(0x42545631U); // "BTV1"
    }
    return hash;
}

// Generates a lightweight GLSL 450 passthrough vertex shader that forwards
// compacted CPU-evaluated GS outputs (in pica_input0..K) directly into the
// standard PICA rasterizer varyings and gl_Position.
inline bool GenerateSm3dlPicaGeometryPassthroughVertexShader(
    const Sm3dlPicaGeometryPipelineConfig& cfg,
    bool framebufferFlipped,
    Sm3dlPicaGeneratedVertexShader& shader,
    bool canonicalizeNormalQuaternion = false,
    bool biasTexcoordV = false) {
    struct SemanticSlot {
        bool Present = false;
        uint8_t InputIndex = 0;
        uint8_t Component = 0;
    };
    std::array<SemanticSlot, 24> semantics{};
    const uint32_t compactCount = cfg.CompactGsOutputCount();
    for (uint32_t slot = 0U; slot < compactCount; ++slot) {
        const uint32_t map = cfg.OutmapRegs[slot];
        for (uint32_t c = 0U; c < 4U; ++c) {
            const uint8_t sem = static_cast<uint8_t>((map >> (c * 8U)) & 0x1FU);
            if (sem < semantics.size()) {
                semantics[sem] = {true, static_cast<uint8_t>(slot), static_cast<uint8_t>(c)};
            }
        }
    }

    auto temporalProgram = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
    for (size_t s = 0U; s < semantics.size(); ++s) {
        if (semantics[s].Present) {
            temporalProgram->OutputSemantics[s] = {semantics[s].InputIndex, semantics[s].Component};
        }
    }

    const auto componentExpr = [&](size_t semantic, const char* fallback) -> std::string {
        if (!semantics[semantic].Present) return std::string(fallback);
        return "pica_input" + std::to_string(semantics[semantic].InputIndex) + "." +
               "xyzw"[semantics[semantic].Component];
    };

    const bool emitCanonicalizeNormquat =
        canonicalizeNormalQuaternion &&
        (semantics[4].Present || semantics[5].Present ||
         semantics[6].Present || semantics[7].Present);

    std::ostringstream source;
    source << "#version 450\n";
    for (size_t i = 0U; i < 16U; ++i) {
        source << "layout(location=" << i << ") in vec4 pica_input" << i << ";\n";
    }
    source << "layout(location=0) out vec4 pica_primary_color;\n"
              "layout(location=1) out vec2 pica_texcoord0;\n"
              "layout(location=2) out vec2 pica_texcoord1;\n"
              "layout(location=3) out vec2 pica_texcoord2;\n"
              "layout(location=4) out float pica_texcoord0_w;\n"
              "layout(location=5) out vec4 pica_normquat;\n"
              "layout(location=6) out vec3 pica_view;\n"
              "layout(set=0,binding=0,std140) uniform PicaVertexUniforms {\n"
              "    uint b;\n"
              "    int flip_viewport;\n";
    if (emitCanonicalizeNormquat) {
        source << "    int canonicalize_normquat;\n";
    }
    source << "    uvec4 i[4];\n"
              "    vec4 f[96];\n"
              "} uniforms;\n"
              "void main() {\n"
           << "    vec4 pica_position = vec4(" << componentExpr(0, "1.0") << ", "
           << componentExpr(1, "1.0") << ", " << componentExpr(2, "1.0") << ", "
           << componentExpr(3, "1.0") << ");\n"
              "    float pica_ndc_z = pica_position.z / pica_position.w;\n"
              "    if (pica_ndc_z > 0.0 && pica_ndc_z < 0.000001) pica_position.z = 0.0;\n"
              "    if (pica_ndc_z < -1.0 && pica_ndc_z > -1.00001) pica_position.z = -pica_position.w;\n"
              "    if (uniforms.flip_viewport != 0) pica_position.y = -pica_position.y;\n"
              "    gl_Position = vec4(pica_position.x, pica_position.y, -pica_position.z, pica_position.w);\n"
           << "    pica_normquat = vec4(" << componentExpr(4, "1.0") << ", "
           << componentExpr(5, "1.0") << ", " << componentExpr(6, "1.0") << ", "
           << componentExpr(7, "1.0") << ");\n";
    if (emitCanonicalizeNormquat) {
        source << "    if (uniforms.canonicalize_normquat != 0) {\n"
                  "        float pica_nq_len2 = dot(pica_normquat, pica_normquat);\n"
                  "        vec4 pica_nq = (pica_nq_len2 > 1.0e-12) ? (pica_normquat * inversesqrt(pica_nq_len2)) : vec4(0.0, 0.0, 0.0, 1.0);\n"
                  "        vec3 pica_n = vec3(\n"
                  "            2.0 * (pica_nq.x * pica_nq.z + pica_nq.w * pica_nq.y),\n"
                  "            2.0 * (pica_nq.y * pica_nq.z - pica_nq.w * pica_nq.x),\n"
                  "            1.0 - 2.0 * (pica_nq.x * pica_nq.x + pica_nq.y * pica_nq.y));\n"
                  "        float pica_nz = max(pica_n.z, -0.999);\n"
                  "        pica_normquat = normalize(vec4(-pica_n.y, pica_n.x, 0.0, 1.0 + pica_nz));\n"
                  "    }\n";
    }
    source << "    vec4 pica_raw_primary_color = vec4(" << componentExpr(8, "1.0") << ", "
           << componentExpr(9, "1.0") << ", " << componentExpr(10, "1.0") << ", "
           << componentExpr(11, "1.0") << ");\n"
              "    pica_primary_color = min(abs(pica_raw_primary_color), vec4(1.0));\n"
           << "    pica_texcoord0 = vec2(" << componentExpr(12, "1.0") << ", "
           << componentExpr(13, "1.0") << ");\n"
           << "    pica_texcoord1 = vec2(" << componentExpr(14, "1.0") << ", "
           << componentExpr(15, "1.0") << ");\n"
           << "    pica_texcoord0_w = " << componentExpr(16, "1.0") << ";\n"
           << "    pica_view = vec3(" << componentExpr(18, "1.0") << ", "
           << componentExpr(19, "1.0") << ", " << componentExpr(20, "1.0") << ");\n"
           << "    pica_texcoord2 = vec2(" << componentExpr(22, "1.0") << ", "
           << componentExpr(23, "1.0") << ");\n";
    if (biasTexcoordV) {
        if (semantics[13].Present) {
            source << "    pica_texcoord0.y += 3.0517578125e-5;\n";
        }
        if (semantics[15].Present) {
            source << "    pica_texcoord1.y += 3.0517578125e-5;\n";
        }
        if (semantics[23].Present) {
            source << "    pica_texcoord2.y += 3.0517578125e-5;\n";
        }
    }
    source << "}\n";

    shader.StateKey = ComputeSm3dlPicaGeometryPassthroughVertexKey(
        cfg, canonicalizeNormalQuaternion, biasTexcoordV);
    shader.Source = source.str();
    shader.SourceIdentity = Sm3dl::Renderer::IdentifyPicaShaderSource(shader.Source);
    shader.TemporalProgram = std::move(temporalProgram);
    shader.Uniforms = {};
    shader.Uniforms.FlipViewport = framebufferFlipped ? 1 : 0;
    return true;
}

// Evaluates the full PICA200 VS -> Geometry Pipeline -> GS stages on the CPU,
// outputting tightly packed TriangleList vertex bytes (`outCompactOutputCount`
// vec4 floats per vertex). If the GS emits 0 triangles, emits 1 degenerate
// zero-w triangle so downstream GPU backends clip it with zero fragments.
inline bool ExecuteSm3dlPicaGeometryPipelineOnCpu(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    const Sm3dlPicaGeometryPipelineConfig& cfg,
    std::span<const uint8_t> indexBytes,
    const std::array<Sm3dlPicaGeometryLoaderSlice, 12>& loaderSlices,
    std::vector<uint8_t>& outVertexBytes,
    uint32_t& outVertexCount,
    uint32_t& outCompactOutputCount,
    std::string* error = nullptr) {
    outVertexBytes.clear();
    outVertexCount = 0U;
    outCompactOutputCount = cfg.CompactGsOutputCount();

    const auto setErr = [&](const char* msg) {
        if (error != nullptr) *error = msg;
    };

    const auto& vs = packet.VertexShader;
    const auto& gs = packet.GeometryShaderView();
    if (vs.ProgramWordCount == 0U || vs.ProgramWordCount > vs.Program.size() ||
        state.ShaderInterface.VertexMainOffset >= vs.ProgramWordCount) {
        setErr("PICA geometry pipeline vertex shader program is invalid");
        return false;
    }
    if (gs.ProgramWordCount == 0U || gs.ProgramWordCount > gs.Program.size() ||
        cfg.GsMainOffset >= gs.ProgramWordCount) {
        setErr("PICA geometry shader program or entry point is invalid");
        return false;
    }

    std::array<std::array<float, 4>, 96> vsFloatUniforms{};
    vs.FloatUniforms.CopyTo(vsFloatUniforms);
    PicaVertexProgramCpuInput vsCpuIn;
    vsCpuIn.Program = std::span<const uint32_t>(vs.Program.data(), vs.ProgramWordCount);
    vsCpuIn.Swizzles = std::span<const uint32_t>(
        vs.Swizzles.data(), std::min<size_t>(vs.SwizzleWordCount, vs.Swizzles.size()));
    vsCpuIn.FloatUniforms = &vsFloatUniforms;
    vsCpuIn.IntegerUniforms = &vs.IntegerUniforms;
    vsCpuIn.BooleanUniforms = &vs.BooleanUniforms;
    vsCpuIn.EntryPoint = state.ShaderInterface.VertexMainOffset;
    vsCpuIn.ProgramIdentity = vs.Program.MutationIdentity();
    vsCpuIn.SwizzleIdentity = vs.Swizzles.MutationIdentity();

    std::array<std::array<float, 4>, 96> gsFloatUniforms{};
    gs.FloatUniforms.CopyTo(gsFloatUniforms);
    PicaVertexProgramCpuInput gsCpuIn;
    gsCpuIn.Program = std::span<const uint32_t>(gs.Program.data(), gs.ProgramWordCount);
    gsCpuIn.Swizzles = std::span<const uint32_t>(
        gs.Swizzles.data(), std::min<size_t>(gs.SwizzleWordCount, gs.Swizzles.size()));
    gsCpuIn.FloatUniforms = &gsFloatUniforms;
    gsCpuIn.IntegerUniforms = &gs.IntegerUniforms;
    gsCpuIn.BooleanUniforms = &gs.BooleanUniforms;
    gsCpuIn.EntryPoint = cfg.GsMainOffset;
    gsCpuIn.ProgramIdentity = gs.Program.MutationIdentity();
    gsCpuIn.SwizzleIdentity = gs.Swizzles.MutationIdentity();

    // Compact GS output register indices selected by GPUREG_GSH_OUTMAP_MASK (0x28D).
    std::array<uint8_t, 7> gsOutRegs{};
    uint32_t gsOutRegCount = 0U;
    for (uint32_t r = 0U; r < 16U && gsOutRegCount < outCompactOutputCount; ++r) {
        if ((cfg.GsOutputMask & (1U << r)) != 0U) {
            gsOutRegs[gsOutRegCount++] = static_cast<uint8_t>(r);
        }
    }
    // Compact VS output register indices selected by GPUREG_VSH_OUTMAP_MASK (0x2BD).
    std::array<uint8_t, 16> vsOutRegs{};
    uint32_t vsOutRegCount = 0U;
    for (uint32_t r = 0U; r < 16U; ++r) {
        if ((cfg.VsOutputMask & (1U << r)) != 0U) {
            vsOutRegs[vsOutRegCount++] = static_cast<uint8_t>(r);
        }
    }

    // Emitter state persists across GS invocations within a single draw.
    constexpr uint32_t kMaxEmittedTriangles = 65536U;
    const size_t vertexStrideBytes = static_cast<size_t>(outCompactOutputCount) * 16U;
    std::array<std::array<std::array<float, 4>, 7>, 3> emitBuf{};
    PicaGeometryEmitState emitState{};
    uint32_t emittedTriangles = 0U;

    const auto appendEmittedVertex = [&](const std::array<std::array<float, 4>, 7>& v) {
        const size_t oldSize = outVertexBytes.size();
        outVertexBytes.resize(oldSize + vertexStrideBytes);
        std::memcpy(outVertexBytes.data() + oldSize, v.data(), vertexStrideBytes);
    };

    const auto onEmit = [&](const std::array<std::array<float, 4>, 16>& outputs,
                            const PicaGeometryEmitState& st) {
        if (st.VertexId < 3U) {
            auto& slot = emitBuf[st.VertexId];
            for (uint32_t k = 0U; k < gsOutRegCount; ++k) {
                slot[k] = outputs[gsOutRegs[k]];
            }
            for (uint32_t k = gsOutRegCount; k < outCompactOutputCount; ++k) {
                slot[k] = {0.0F, 0.0F, 0.0F, 1.0F};
            }
        }
        if (st.PrimEmit && emittedTriangles < kMaxEmittedTriangles) {
            if (st.Winding) {
                appendEmittedVertex(emitBuf[1]);
                appendEmittedVertex(emitBuf[0]);
                appendEmittedVertex(emitBuf[2]);
            } else {
                appendEmittedVertex(emitBuf[0]);
                appendEmittedVertex(emitBuf[1]);
                appendEmittedVertex(emitBuf[2]);
            }
            ++emittedTriangles;
        }
    };

    const auto& vertexInput = state.VertexInput;
    const auto& defaultAttrs = packet.DefaultAttributes.Values();
    const uint32_t vsOutputNum = std::min<uint32_t>(cfg.VsOutputCount, 16U);

    // Fetch and evaluate one input vertex through VS -> compacted `vsCompacted`.
    std::array<std::array<float, 4>, 16> vsCompacted{};
    const auto evalInputVertex = [&](uint32_t vtxIndex) -> bool {
        std::array<std::array<float, 4>, 16> attrs{};
        for (auto& a : attrs) a = {0.0F, 0.0F, 0.0F, 1.0F};
        const uint32_t attrCount = std::min<uint32_t>(vertexInput.AttributeCount, 12U);
        for (uint32_t a = 0U; a < attrCount; ++a) {
            if (vertexInput.Attributes[a].Default) {
                attrs[a] = defaultAttrs[a];
            }
        }
        for (size_t l = 0U; l < vertexInput.Loaders.size(); ++l) {
            const auto& loader = vertexInput.Loaders[l];
            if (loader.ComponentCount == 0U || loader.ByteStride == 0U) continue;
            const auto& slice = loaderSlices[l];
            if (vtxIndex < slice.FirstElement) {
                setErr("PICA geometry shader vertex index precedes loader snapshot");
                return false;
            }
            const size_t relOffset =
                static_cast<size_t>(vtxIndex - slice.FirstElement) * loader.ByteStride;
            if (relOffset + loader.ByteStride > slice.Bytes.size()) {
                setErr("PICA geometry shader vertex index exceeds loader snapshot");
                return false;
            }
            const uint8_t* base = slice.Bytes.data() + relOffset;
            size_t off = 0U;
            for (size_t c = 0U; c < loader.ComponentCount; ++c) {
                const uint8_t id = loader.Components[c];
                if (id >= 12U) {
                    off = (off + 3U) & ~size_t{3U};
                    off += static_cast<size_t>(id - 11U) * 4U;
                    continue;
                }
                const auto& attr = vertexInput.Attributes[id];
                const size_t esz = attr.Format == Sm3dlPicaVertexFormat::Float ? 4U
                                 : (attr.Format == Sm3dlPicaVertexFormat::SignedShort ? 2U : 1U);
                off = (off + esz - 1U) & ~(esz - 1U);
                const uint32_t ec = std::min<uint32_t>(attr.ComponentCount, 4U);
                if (off + ec * esz > loader.ByteStride) {
                    setErr("PICA geometry shader vertex loader exceeds stride");
                    return false;
                }
                for (uint32_t e = 0U; e < ec; ++e) {
                    const uint8_t* p = base + off + e * esz;
                    float val = 0.0F;
                    if (attr.Format == Sm3dlPicaVertexFormat::Float) {
                        std::memcpy(&val, p, 4U);
                    } else if (attr.Format == Sm3dlPicaVertexFormat::SignedShort) {
                        int16_t raw = 0;
                        std::memcpy(&raw, p, 2U);
                        val = static_cast<float>(raw);
                    } else if (attr.Format == Sm3dlPicaVertexFormat::UnsignedByte) {
                        val = static_cast<float>(p[0]);
                    } else {
                        val = static_cast<float>(static_cast<int8_t>(p[0]));
                    }
                    attrs[id][e] = val;
                }
                off += esz * attr.ComponentCount;
            }
        }
        std::array<std::array<float, 4>, 16> vsInputs{};
        for (auto& in : vsInputs) in = {0.0F, 0.0F, 0.0F, 1.0F};
        const uint32_t totalAttrs = std::min<uint32_t>(vertexInput.AttributeCount, 16U);
        for (uint32_t a = 0U; a < totalAttrs; ++a) {
            vsInputs[state.ShaderInterface.InputRegisterByAttribute[a] & 0xFU] = attrs[a];
        }
        const auto vsRes = EvaluatePicaVertexProgramOnCpu(vsCpuIn, vsInputs);
        if (!vsRes.Completed) {
            setErr("PICA geometry pipeline vertex program did not complete");
            return false;
        }
        for (uint32_t k = 0U; k < vsOutputNum; ++k) {
            vsCompacted[k] = (k < vsOutRegCount) ? vsRes.Outputs[vsOutRegs[k]]
                                                 : std::array<float, 4>{0.0F, 0.0F, 0.0F, 1.0F};
        }
        return true;
    };

    const auto readIndex = [&](uint32_t i, uint32_t& outIdx) -> bool {
        if (!vertexInput.Indexed) {
            outIdx = vertexInput.VertexOffset + i;
            return true;
        }
        if (vertexInput.IndicesAre16Bit) {
            const size_t off = static_cast<size_t>(i) * 2U;
            if (off + 2U > indexBytes.size()) return false;
            uint16_t raw = 0U;
            std::memcpy(&raw, indexBytes.data() + off, 2U);
            outIdx = raw;
            return true;
        }
        if (i >= indexBytes.size()) return false;
        outIdx = indexBytes[i];
        return true;
    };

    const uint32_t inputCount = vertexInput.VertexCount;
    const size_t initialReserveVertices =
        std::min<size_t>(static_cast<size_t>(std::max<uint32_t>(inputCount, 1U)) * 6U, 4096U);
    outVertexBytes.reserve(initialReserveVertices * vertexStrideBytes);

    if (cfg.Mode == Sm3dlPicaGeometryPipelineMode::Point) {
        const uint32_t gsInputNum = std::min<uint32_t>(cfg.GsInputAttrCount, 16U);
        std::array<std::array<float, 4>, 16> attrBuf{};
        uint32_t cursor = 0U;
        for (uint32_t i = 0U; i < inputCount; ++i) {
            uint32_t vtxIndex = 0U;
            if (!readIndex(i, vtxIndex)) {
                setErr("PICA geometry shader index out of range");
                return false;
            }
            if (!evalInputVertex(vtxIndex)) return false;
            const uint32_t copyCount = std::min<uint32_t>(vsOutputNum, gsInputNum - cursor);
            for (uint32_t k = 0U; k < copyCount; ++k) {
                attrBuf[cursor + k] = vsCompacted[k];
            }
            cursor += copyCount;
            if (cursor >= gsInputNum) {
                cursor = 0U;
                std::array<std::array<float, 4>, 16> gsInputs{};
                for (auto& g : gsInputs) g = {0.0F, 0.0F, 0.0F, 1.0F};
                for (uint32_t a = 0U; a < gsInputNum; ++a) {
                    gsInputs[cfg.GsRegisterForAttribute(a)] = attrBuf[a];
                }
                if (!EvaluatePicaGeometryProgramOnCpu(gsCpuIn, gsInputs, emitState, onEmit)) {
                    setErr("PICA geometry shader program did not complete");
                    return false;
                }
            }
        }
    } else if (cfg.Mode == Sm3dlPicaGeometryPipelineMode::FixedPrimitive) {
        const uint32_t startIdx = cfg.FixedStartIndex;
        const uint32_t vertPerPrim = cfg.FixedVertexCount;
        const uint32_t endIdx = startIdx + vsOutputNum * vertPerPrim;
        uint32_t cursor = startIdx;
        std::array<std::array<float, 4>, 16> gsInputs{};
        for (auto& g : gsInputs) g = {0.0F, 0.0F, 0.0F, 1.0F};
        for (uint32_t i = 0U; i < inputCount; ++i) {
            uint32_t vtxIndex = 0U;
            if (!readIndex(i, vtxIndex)) {
                setErr("PICA geometry shader index out of range");
                return false;
            }
            if (!evalInputVertex(vtxIndex)) return false;
            for (uint32_t k = 0U; k < vsOutputNum; ++k) {
                if (cursor < 96U) gsFloatUniforms[cursor] = vsCompacted[k];
                ++cursor;
            }
            if (cursor >= endIdx) {
                cursor = startIdx;
                if (!EvaluatePicaGeometryProgramOnCpu(gsCpuIn, gsInputs, emitState, onEmit)) {
                    setErr("PICA geometry shader program did not complete");
                    return false;
                }
            }
        }
    } else if (cfg.Mode == Sm3dlPicaGeometryPipelineMode::VariablePrimitive) {
        bool needIndex = true;
        uint32_t mainRemaining = 0U;
        uint32_t totalRemaining = 0U;
        uint32_t cursor = 1U;
        std::array<std::array<float, 4>, 16> gsInputs{};
        for (auto& g : gsInputs) g = {0.0F, 0.0F, 0.0F, 1.0F};
        for (uint32_t i = 0U; i < inputCount; ++i) {
            uint32_t rawVal = 0U;
            if (!readIndex(i, rawVal)) {
                setErr("PICA geometry shader index out of range");
                return false;
            }
            if (needIndex) {
                const float fCount = static_cast<float>(rawVal);
                gsFloatUniforms[0] = {fCount, fCount, fCount, fCount};
                cursor = 1U;
                mainRemaining = cfg.VariableMainVertexCount;
                totalRemaining = rawVal;
                needIndex = (totalRemaining == 0U);
                continue;
            }
            if (!evalInputVertex(rawVal)) return false;
            if (mainRemaining != 0U) {
                for (uint32_t k = 0U; k < vsOutputNum; ++k) {
                    if (cursor < 96U) gsFloatUniforms[cursor] = vsCompacted[k];
                    ++cursor;
                }
                --mainRemaining;
            } else {
                if (cursor < 96U) gsFloatUniforms[cursor] = vsCompacted[0];
                ++cursor;
            }
            --totalRemaining;
            if (totalRemaining == 0U) {
                needIndex = true;
                if (!EvaluatePicaGeometryProgramOnCpu(gsCpuIn, gsInputs, emitState, onEmit)) {
                    setErr("PICA geometry shader program did not complete");
                    return false;
                }
            }
        }
    } else {
        setErr("PICA geometry pipeline mode is unsupported");
        return false;
    }

    if (emittedTriangles == 0U) {
        // Emit one degenerate zero-w triangle so downstream GPU backends
        // accept the draw and clip it with zero rasterized fragments.
        outVertexBytes.assign(3U * vertexStrideBytes, 0U);
        outVertexCount = 3U;
    } else {
        outVertexCount = emittedTriangles * 3U;
    }
    return true;
}

} // namespace Sm3dlNativeGame
