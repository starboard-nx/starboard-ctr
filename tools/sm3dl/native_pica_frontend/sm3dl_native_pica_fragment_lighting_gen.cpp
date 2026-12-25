#include "sm3dl_native_pica_fragment_lighting_gen.h"
#include "sm3dl_native_pica_source_builder.h"

#include "fast/sm3dl/pica_fragment_lighting.h"
#include "fast/renderer3ds/pica_lighting_program.h"

#include <array>
#include <charconv>
#include <cstddef>
#include <cstring>
#include <sstream>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace Sm3dlNativeGame {
namespace {

void SetError(std::string *error, const std::string &message) {
  if (error != nullptr) {
    *error = message;
  }
}

std::array<float, 4> ColorVector(const Fast::Sm3dl::PicaLightingColor &color) {
  return {color.Rgb[0], color.Rgb[1], color.Rgb[2], 0.0F};
}

// Exact GLSL literals: shortest round-trip decimal.
std::string FloatLiteral(float value) {
  std::array<char, 32> buffer{};
  const auto result = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
  std::string literal(buffer.data(), result.ptr);
  if (literal.find_first_of(".e") == std::string::npos) literal += ".0";
  return literal;
}

std::string LightingProgramLiteral(const Fast::Renderer3ds::PicaLightingProgram &program) {
  std::string out;
  out.reserve(512U);
  const auto appendU32 = [&out](uint32_t v) {
    char buf[16];
    const auto res = std::to_chars(buf, buf + sizeof(buf), v);
    out.append(buf, static_cast<size_t>(res.ptr - buf));
  };
  const auto appendFloat = [&out](float v) {
    char buf[32];
    const auto res = std::to_chars(buf, buf + sizeof(buf), v);
    const std::string_view sv(buf, static_cast<size_t>(res.ptr - buf));
    out.append(sv);
    if (sv.find_first_of(".e") == std::string_view::npos) {
      out.append(".0", 2U);
    }
  };
  const auto unsignedVector = [&](const std::array<uint32_t, 4> &value) {
    out.append("uvec4(");
    appendU32(value[0]);
    out.append("u, ");
    appendU32(value[1]);
    out.append("u, ");
    appendU32(value[2]);
    out.append("u, ");
    appendU32(value[3]);
    out.append("u)");
  };
  out.append("PicaLightingProgram(");
  unsignedVector(program.Control);
  out.append(", uvec4[8](");
  for (size_t i = 0; i < program.Lights.size(); ++i) {
    if (i != 0) out.append(", ");
    unsignedVector(program.Lights[i]);
  }
  out.append("), vec4[7](");
  for (size_t i = 0; i < program.Luts.size(); ++i) {
    const auto &lut = program.Luts[i];
    if (i != 0) out.append(", ");
    out.append("vec4(");
    appendFloat(lut[0]);
    out.append(", ");
    appendFloat(lut[1]);
    out.append(", ");
    appendFloat(lut[2]);
    out.append(", ");
    appendFloat(lut[3]);
    out.push_back(')');
  }
  out.append("))");
  return out;
}

uint8_t LutTable(Fast::Sm3dl::PicaLightingLutTable table) {
  return static_cast<uint8_t>(table);
}

bool StandardLutEnabled(const Fast::Sm3dl::PicaFragmentLightingState &lighting,
                        uint32_t disableBit, uint8_t table) {
  return (lighting.Config1 & (1U << disableBit)) == 0U &&
         Fast::Sm3dl::IsPicaLightingLutSamplerSupported(
             lighting.EnvironmentConfiguration, table);
}

bool LightingUsesLuts(
    const Fast::Sm3dl::PicaFragmentLightingState &lighting) {
  if (!lighting.Enabled) return false;
  const uint8_t environment = lighting.EnvironmentConfiguration;
  if (StandardLutEnabled(lighting, 16U,
                         LutTable(Fast::Sm3dl::PicaLightingLutTable::Distribution0)) ||
      StandardLutEnabled(lighting, 17U,
                         LutTable(Fast::Sm3dl::PicaLightingLutTable::Distribution1)) ||
      StandardLutEnabled(lighting, 19U,
                         LutTable(Fast::Sm3dl::PicaLightingLutTable::Fresnel)) ||
      StandardLutEnabled(lighting, 20U,
                         LutTable(Fast::Sm3dl::PicaLightingLutTable::ReflectRed)) ||
      StandardLutEnabled(lighting, 21U,
                         LutTable(Fast::Sm3dl::PicaLightingLutTable::ReflectGreen)) ||
      StandardLutEnabled(lighting, 22U,
                         LutTable(Fast::Sm3dl::PicaLightingLutTable::ReflectBlue))) {
    return true;
  }
  for (size_t slot = 0; slot < lighting.ActiveLightCount; ++slot) {
    const uint8_t lightIndex = lighting.LightPermutation[slot];
    const auto &light = lighting.Lights[lightIndex];
    if (light.DistanceAttenuationEnabled ||
        (light.SpotAttenuationEnabled &&
         Fast::Sm3dl::IsPicaLightingLutSamplerSupported(
             environment, static_cast<uint8_t>(8U + lightIndex)))) {
      return true;
    }
  }
  return false;
}

std::string LightingLutLookupDeclaration() {
  return
      "layout(set=0,binding=13) uniform usampler2D pica_lighting_lut;\n"
      "float pica_lighting_lut_lookup(int table_index, int entry_index, float delta) {\n"
      "    uint raw = texelFetch(pica_lighting_lut, ivec2(entry_index, table_index), 0).r;\n"
      "    float value = float(raw & 0xFFFu) / 4095.0;\n"
      "    float difference = float((raw >> 12u) & 0x7FFu) / 2047.0;\n"
      "    if ((raw & 0x800000u) != 0u) difference = -difference;\n"
      "    precise float result = value + difference * delta;\n"
      "    return result;\n"
      "}\n";
}

std::string LightingLutUnsignedDeclaration() {
  return
      "float pica_lighting_lut_unsigned(int table_index, float position) {\n"
      "    int entry_index = int(clamp(floor(position * 256.0), 0.0, 255.0));\n"
      "    precise float delta = position * 256.0 - float(entry_index);\n"
      "    return pica_lighting_lut_lookup(table_index, entry_index, delta);\n"
      "}\n";
}

std::string LightingLutSignedDeclaration() {
  return
      "float pica_lighting_lut_signed(int table_index, float position) {\n"
      "    int signed_index = int(clamp(floor(position * 128.0), -128.0, 127.0));\n"
      "    precise float delta = position * 128.0 - float(signed_index);\n"
      "    int entry_index = signed_index < 0 ? signed_index + 256 : signed_index;\n"
      "    return pica_lighting_lut_lookup(table_index, entry_index, delta);\n"
      "}\n";
}

std::string LightingLutDeclarations() {
  return LightingLutLookupDeclaration() + LightingLutUnsignedDeclaration() +
         LightingLutSignedDeclaration();
}

// Fast-math Maxwell lighting helpers (used only when FragmentFastMath() is on
// for specialized shaders; exact mode and parametric ubers stay bit-identical).
// Eliminates `precise` FMA-blocking qualifiers, uses branchless vec3 normalize,
// branchless IEEE-754 sign-bit LUT difference decode, and bitmask signed wrap.
std::string LightingFastArithmeticDeclarations(bool needQuaternionRotate) {
  std::string out =
      "vec3 pica_lighting_normalize(vec3 value) {\n"
      "    return value * inversesqrt(max(dot(value, value), 1.0e-30));\n"
      "}\n"
      "vec4 pica_lighting_normalize(vec4 value) {\n"
      "    float length_sq = dot(value, value);\n"
      "    return length_sq > 0.0 ? value * inversesqrt(length_sq) : vec4(0.0, 0.0, 0.0, 1.0);\n"
      "}\n";
  if (needQuaternionRotate) {
    out +=
        "vec3 pica_quaternion_rotate(vec4 q, vec3 v) {\n"
        "    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);\n"
        "}\n";
  }
  return out;
}

std::string LightingLutLookupDeclarationFast() {
  return
      "layout(set=0,binding=13) uniform usampler2D pica_lighting_lut;\n"
      "float pica_lighting_lut_lookup(int table_index, int entry_index, float delta) {\n"
      "    uint raw = texelFetch(pica_lighting_lut, ivec2(entry_index, table_index), 0).r;\n"
      "    float value = float(raw & 0xFFFu) * (1.0 / 4095.0);\n"
      "    float mag = float((raw >> 12u) & 0x7FFu) * (1.0 / 2047.0);\n"
      "    float difference = uintBitsToFloat(floatBitsToUint(mag) | ((raw & 0x800000u) << 8u));\n"
      "    return fma(difference, delta, value);\n"
      "}\n";
}

std::string LightingLutUnsignedDeclarationFast() {
  return
      "float pica_lighting_lut_unsigned(int table_index, float position) {\n"
      "    float scaled = position * 256.0;\n"
      "    float idx_f = clamp(floor(scaled), 0.0, 255.0);\n"
      "    return pica_lighting_lut_lookup(table_index, int(idx_f), scaled - idx_f);\n"
      "}\n";
}

std::string LightingLutSignedDeclarationFast() {
  return
      "float pica_lighting_lut_signed(int table_index, float position) {\n"
      "    float scaled = position * 128.0;\n"
      "    float idx_f = clamp(floor(scaled), -128.0, 127.0);\n"
      "    return pica_lighting_lut_lookup(table_index, int(idx_f) & 255, scaled - idx_f);\n"
      "}\n";
}

} // namespace

bool Sm3dlPicaFragmentLightingEnabled(const Sm3dlPicaDrawPacket &packet) {
  return Fast::Sm3dl::IsPicaFragmentLightingEnabled(packet.Registers);
}

bool Sm3dlPicaFragmentLightingUsesLuts(const Sm3dlPicaDrawPacket &packet) {
  if (!Fast::Sm3dl::IsPicaFragmentLightingEnabled(packet.Registers)) {
    return false;
  }
  return LightingUsesLuts(
      Fast::Sm3dl::DecodePicaFragmentLighting(packet.Registers));
}

bool Sm3dlPicaFragmentLightingConfigurationSupported(
    const Sm3dlPicaDrawPacket &packet, std::string *error,
    Sm3dlPicaShaderBuildPurpose purpose) {
  if (!Fast::Sm3dl::IsPicaFragmentLightingEnabled(packet.Registers)) {
    return true;
  }
  const auto &lighting =
      Fast::Sm3dl::DecodePicaFragmentLighting(packet.Registers);
  switch (lighting.BumpMode) {
  case Fast::Sm3dl::PicaLightingBumpMode::None:
  case Fast::Sm3dl::PicaLightingBumpMode::NormalMap:
  case Fast::Sm3dl::PicaLightingBumpMode::TangentMap:
    break;
  default:
    SetError(error, "PICA fragment-lighting bump mode is invalid");
    return false;
  }
  if (lighting.BumpMode != Fast::Sm3dl::PicaLightingBumpMode::None &&
      lighting.BumpTextureUnit >= 3U) {
    SetError(error, "PICA fragment-lighting bump texture unit is invalid");
    return false;
  }
  if (lighting.EnvironmentConfiguration > 6U &&
      lighting.EnvironmentConfiguration != 8U) {
    SetError(error, "PICA fragment-lighting environment configuration is invalid");
    return false;
  }
  if (purpose == Sm3dlPicaShaderBuildPurpose::RuntimeDraw &&
      LightingUsesLuts(lighting) &&
      (packet.LightingLuts == nullptr ||
       !packet.LightingLuts->ContentHashAvailable ||
       packet.LightingLuts->ContentHash == 0U)) {
    SetError(error, "PICA fragment-lighting LUT state is unavailable");
    return false;
  }
  return true;
}

uint64_t ComputeSm3dlPicaFragmentLightingStructuralKey(
    const Sm3dlPicaDrawPacket &packet) {
  return Fast::Sm3dl::ComputePicaFragmentLightingStructuralKey(
      packet.Registers);
}

Sm3dl::Renderer::PicaFragmentLightingLayout
BuildSm3dlPicaFragmentLightingLayout(const Sm3dlPicaDrawPacket &packet) {
  Sm3dl::Renderer::PicaFragmentLightingLayout result;
  result.SchemaVersion =
      Sm3dl::Renderer::kPicaFragmentLightingLayoutSchemaVersion;
  if (!Fast::Sm3dl::IsPicaFragmentLightingEnabled(packet.Registers)) {
    return result;
  }
  const auto &native =
      Fast::Sm3dl::DecodePicaFragmentLighting(packet.Registers);

  result.ActiveLightCount = native.ActiveLightCount;
  result.LightPermutation = native.LightPermutation;
  result.EnvironmentConfiguration = native.EnvironmentConfiguration;
  result.FresnelSelector = native.FresnelSelector;
  result.BumpTextureUnit = native.BumpTextureUnit;
  result.ShadowTextureUnit = native.ShadowTextureUnit;
  result.BumpMode =
      static_cast<Sm3dl::Renderer::PicaFragmentLightingBumpMode>(
          native.BumpMode);
  result.ClampHighlights = native.ClampHighlights;
  result.RecalculateBumpVectors = native.RecalculateBumpVectors;
  result.ShadowFactorEnabled = native.ShadowFactorEnabled;
  result.ShadowPrimary = native.ShadowPrimary;
  result.ShadowSecondary = native.ShadowSecondary;
  result.ShadowAlpha = native.ShadowAlpha;
  result.InvertShadow = native.InvertShadow;
  for (size_t index = 0U; index < result.Lights.size(); ++index) {
    const auto &source = native.Lights[index];
    result.Lights[index] = {
        source.Directional,
        source.TwoSidedDiffuse,
        source.GeometricFactor0,
        source.GeometricFactor1,
        source.ShadowEnabled,
        source.SpotAttenuationEnabled,
        source.DistanceAttenuationEnabled,
    };
  }
  for (size_t index = 0U; index < result.LutSamplers.size(); ++index) {
    const auto &source = native.LutSamplers[index];
    result.LutSamplers[index] = {
        static_cast<Sm3dl::Renderer::PicaFragmentLightingLutInput>(
            source.Input),
        source.Scale,
        source.AbsoluteInput,
    };
  }
  return result;
}

void PopulateSm3dlPicaFragmentLightingUniformState(
    const Fast::Sm3dl::PicaFragmentLightingState &lighting,
    Sm3dlPicaFragmentLightingUniformState &uniforms) noexcept {
  uniforms.GlobalAmbient = ColorVector(lighting.GlobalAmbient);
#if (defined(__aarch64__) && defined(__ARM_NEON)) || defined(__SSE2__)
  // All six vec3 fields are followed by initialized floats inside
  // PicaFragmentLight, so a 16-byte load masked to xyz is in-bounds and exact.
  static_assert(offsetof(Fast::Sm3dl::PicaFragmentLight, SpotDirection) + 16U <=
                sizeof(Fast::Sm3dl::PicaFragmentLight));
  static_assert(offsetof(Fast::Sm3dl::PicaFragmentLight, DistanceAttenuationScale) ==
                offsetof(Fast::Sm3dl::PicaFragmentLight, DistanceAttenuationBias) + 4U);
#if defined(__aarch64__) && defined(__ARM_NEON)
  const uint32x4_t maskXyz = {0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0U};
  const float32x2_t zero2 = vdup_n_f32(0.0F);
  const auto storeVec3 = [&](std::array<float, 4> &dst, const float *src) noexcept {
    const uint32x4_t v = vandq_u32(
        vreinterpretq_u32_f32(vld1q_f32(src)), maskXyz);
    vst1q_f32(dst.data(), vreinterpretq_f32_u32(v));
  };
  const auto storeVec2 = [&](std::array<float, 4> &dst, const float *src) noexcept {
    vst1q_f32(dst.data(), vcombine_f32(vld1_f32(src), zero2));
  };
#else
  const __m128i maskXyz = _mm_set_epi32(0, -1, -1, -1);
  const auto storeVec3 = [&](std::array<float, 4> &dst, const float *src) noexcept {
    const __m128i v = _mm_and_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(src)), maskXyz);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst.data()), v);
  };
  const auto storeVec2 = [&](std::array<float, 4> &dst, const float *src) noexcept {
    const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst.data()), v);
  };
#endif
  for (size_t index = 0; index < lighting.Lights.size(); ++index) {
    const auto &light = lighting.Lights[index];
    storeVec3(uniforms.Specular0[index], light.Specular0.Rgb.data());
    storeVec3(uniforms.Specular1[index], light.Specular1.Rgb.data());
    storeVec3(uniforms.Diffuse[index], light.Diffuse.Rgb.data());
    storeVec3(uniforms.Ambient[index], light.Ambient.Rgb.data());
    storeVec3(uniforms.Position[index], light.Position.data());
    storeVec3(uniforms.SpotDirection[index], light.SpotDirection.data());
    storeVec2(uniforms.Attenuation[index], &light.DistanceAttenuationBias);
  }
#else
  for (size_t index = 0; index < lighting.Lights.size(); ++index) {
    const auto &light = lighting.Lights[index];
    uniforms.Specular0[index] = ColorVector(light.Specular0);
    uniforms.Specular1[index] = ColorVector(light.Specular1);
    uniforms.Diffuse[index] = ColorVector(light.Diffuse);
    uniforms.Ambient[index] = ColorVector(light.Ambient);
    uniforms.Position[index] = {light.Position[0], light.Position[1],
                                light.Position[2], 0.0F};
    uniforms.SpotDirection[index] = {light.SpotDirection[0],
                                     light.SpotDirection[1],
                                     light.SpotDirection[2], 0.0F};
    uniforms.Attenuation[index] = {light.DistanceAttenuationBias,
                                   light.DistanceAttenuationScale, 0.0F, 0.0F};
  }
#endif
}

Sm3dlPicaFragmentLightingUniformState
BuildSm3dlPicaFragmentLightingUniformState(const Sm3dlPicaDrawPacket &packet) {
  Sm3dlPicaFragmentLightingUniformState uniforms(Sm3dlPicaUninitializedTag{});
  PopulateSm3dlPicaFragmentLightingUniformState(
      Fast::Sm3dl::DecodePicaFragmentLighting(packet.Registers), uniforms);
  return uniforms;
}

bool GenerateSm3dlPicaFragmentLightingSource(const Sm3dlPicaDrawPacket &packet,
                                             std::string_view bumpTextureSample,
                                             std::string_view shadowTextureSample,
                                             std::string &declarations,
                                             std::string &mainBody,
                                             std::string *error,
                                             Sm3dlPicaShaderBuildPurpose purpose,
                                             bool parametric,
                                             bool fastMath) {
  declarations.clear();
  mainBody.clear();
  if (!Fast::Sm3dl::IsPicaFragmentLightingEnabled(packet.Registers)) {
    return true;
  }
  const auto &lighting =
      Fast::Sm3dl::DecodePicaFragmentLighting(packet.Registers);
  if (!Sm3dlPicaFragmentLightingConfigurationSupported(packet, error, purpose)) {
    return false;
  }
  if (lighting.BumpMode != Fast::Sm3dl::PicaLightingBumpMode::None &&
      bumpTextureSample.empty()) {
    SetError(error, "PICA fragment-lighting bump texture sample is unavailable");
    return false;
  }
  if (lighting.ShadowFactorEnabled && shadowTextureSample.empty()) {
    SetError(error,
             "PICA fragment-lighting shadow texture sample is unavailable");
    return false;
  }

  // One lighting text for both programs: the specialized program runs it with
  // its program as a constant (the compiler folds every branch), the
  // always-available program reads the same program from the draw's uniforms.
  // Both evaluate the same operations in the same order and produce the same
  // bits, so a draw can swap between them.
  const std::string program = parametric ? "fragment_uniforms.lighting_program"
                                         : "pica_lighting_constant_program";
  if (parametric) {
    declarations = std::string(Fast::Renderer3ds::PicaLightingArithmeticFunctions) +
        "vec3 pica_quaternion_rotate(vec4 q, vec3 v) {\n"
        "    precise vec3 rotated = v + 2.0 * pica_lighting_cross(q.xyz, "
        "pica_lighting_cross(q.xyz, v) + q.w * v);\n"
        "    return rotated;\n"
        "}\n";
    if (LightingUsesLuts(lighting)) {
      declarations += LightingLutDeclarations();
    } else {
      declarations += "float pica_lighting_lut_unsigned(int t, float p) { return 1.0; }\n"
                      "float pica_lighting_lut_signed(int t, float p) { return 1.0; }\n";
    }
    declarations += Fast::Renderer3ds::PicaLightingUniformProgramFunctions;
    PicaShaderSourceBuilder source(4096U);
    source << "    precise vec4 pica_diffuse_sum = vec4(0.0, 0.0, 0.0, 1.0);\n"
              "    precise vec4 pica_specular_sum = vec4(0.0, 0.0, 0.0, 1.0);\n"
              "    vec3 pica_surface_normal, pica_surface_tangent;\n"
              "    vec4 pica_shadow_factor;\n"
              "    pica_program_surface_uniform("
           << (bumpTextureSample.empty() ? "vec4(0.0)" : bumpTextureSample) << ", "
           << (shadowTextureSample.empty() ? "vec4(1.0)" : shadowTextureSample)
           << ", pica_surface_normal, pica_surface_tangent, pica_shadow_factor);\n"
              "    precise vec4 pica_normal_quaternion = pica_lighting_normalize(pica_normquat);\n"
              "    precise vec3 pica_lighting_normal = pica_quaternion_rotate("
              "pica_normal_quaternion, pica_surface_normal);\n"
              "    precise vec3 pica_lighting_tangent = pica_quaternion_rotate("
              "pica_normal_quaternion, pica_surface_tangent);\n"
              "    vec3 normal = pica_lighting_normal;\n"
              "    vec3 tangent = pica_lighting_tangent;\n"
              "    precise vec3 pica_normalized_view = pica_lighting_normalize(pica_view);\n"
           << Fast::Renderer3ds::PicaLightingUniformProgramBody
           << "    pica_diffuse_sum.rgb += "
              "fragment_uniforms.lighting_global_ambient.rgb;\n"
              "    primary_fragment_color = clamp(pica_diffuse_sum, vec4(0.0), "
              "vec4(1.0));\n"
              "    secondary_fragment_color = clamp(pica_specular_sum, "
              "vec4(0.0), vec4(1.0));\n";
    mainBody = source.Take();
    return true;
  }

  // Specialized lighting: unroll only active lights and enabled LUT samplers
  // directly from the canonical BuildPicaLightingProgram state. Exact mode
  // preserves strict `precise` IEEE-754 order; fast-math mode unlocks Maxwell
  // FFMA fusion, branchless LUT decode, and direct unit-quaternion Z-axis rotation.
  (void)&LightingProgramLiteral;
  const auto prog = Fast::Sm3dl::BuildPicaLightingProgram(lighting);
  const uint32_t lightCount = prog.Control[0];
  const uint32_t envConfig = prog.Control[1];
  const uint32_t fresnelSel = prog.Control[2];
  const uint32_t ctrlFlags = prog.Control[3];
  const uint32_t bumpMode = (ctrlFlags >> 4U) & 3U;
  const bool recalcBumpZ = (ctrlFlags & 64U) != 0U;
  const bool shadowFactorEnabled = (ctrlFlags & 128U) != 0U;
  const bool invertShadow = (ctrlFlags & 256U) != 0U;
  const bool clampHighlights = (ctrlFlags & 1U) != 0U;
  const bool shadowPrimary = (ctrlFlags & 2U) != 0U;
  const bool shadowSecondary = (ctrlFlags & 4U) != 0U;
  const bool shadowAlpha = (ctrlFlags & 8U) != 0U && (fresnelSel & 3U) != 0U;

  const bool d0Enabled = prog.Luts[0][3] != 0.0F;
  const bool d1Enabled = prog.Luts[1][3] != 0.0F;
  const bool fresnelEnabled = prog.Luts[3][3] != 0.0F && (fresnelSel & 3U) != 0U && lightCount > 0U;
  const bool blueEnabled = prog.Luts[4][3] != 0.0F;
  const bool greenEnabled = prog.Luts[5][3] != 0.0F;
  const bool redEnabled = prog.Luts[6][3] != 0.0F;

  bool anySpot = false;
  bool anyDist = false;
  bool anyShadowLight = false;
  for (uint32_t slot = 0U; slot < lightCount; ++slot) {
    const uint32_t lf = prog.Lights[slot][1];
    anySpot |= (lf & 32U) != 0U;
    anyDist |= (lf & 64U) != 0U;
    anyShadowLight |= (lf & 16U) != 0U;
  }

  bool anyUnsignedLut = anyDist;
  bool anySignedLut = false;
  uint32_t globalInputMask = 0U;
  const auto noteSampler = [&](size_t s, bool enabled) {
    if (!enabled) return;
    const uint32_t inp = static_cast<uint32_t>(prog.Luts[s][0]);
    if (inp < 8U) globalInputMask |= (1U << inp);
    if (prog.Luts[s][1] != 0.0F) anyUnsignedLut = true;
    else anySignedLut = true;
  };
  noteSampler(0U, d0Enabled && lightCount > 0U);
  noteSampler(1U, d1Enabled && lightCount > 0U);
  noteSampler(2U, anySpot);
  noteSampler(3U, fresnelEnabled);
  noteSampler(4U, blueEnabled && lightCount > 0U);
  noteSampler(5U, greenEnabled && lightCount > 0U);
  noteSampler(6U, redEnabled && lightCount > 0U);

  const bool needTangent = envConfig == 8U && (globalInputMask & (1U << 5U)) != 0U;
  const bool needShadowFactor = shadowFactorEnabled &&
      (((shadowPrimary || shadowSecondary) && anyShadowLight) || shadowAlpha);

  if (fastMath) {
    declarations = LightingFastArithmeticDeclarations(bumpMode == 1U || needTangent);
    if (anyUnsignedLut || anySignedLut) {
      declarations += LightingLutLookupDeclarationFast();
      if (anyUnsignedLut) declarations += LightingLutUnsignedDeclarationFast();
      if (anySignedLut) declarations += LightingLutSignedDeclarationFast();
    }
  } else {
    declarations = std::string(Fast::Renderer3ds::PicaLightingArithmeticFunctions) +
        "vec3 pica_quaternion_rotate(vec4 q, vec3 v) {\n"
        "    precise vec3 rotated = v + 2.0 * pica_lighting_cross(q.xyz, "
        "pica_lighting_cross(q.xyz, v) + q.w * v);\n"
        "    return rotated;\n"
        "}\n";
    if (anyUnsignedLut || anySignedLut) {
      declarations += LightingLutLookupDeclaration();
      if (anyUnsignedLut) declarations += LightingLutUnsignedDeclaration();
      if (anySignedLut) declarations += LightingLutSignedDeclaration();
    }
  }

  const char *prec = fastMath ? "" : "precise ";
  const char *dotFn = fastMath ? "dot" : "pica_lighting_dot";
  const char *lenFn = fastMath ? "length" : "pica_lighting_length";

  PicaShaderSourceBuilder source(4096U);
  if (fastMath) {
    source << "    vec4 pica_diffuse_sum = vec4(fragment_uniforms.lighting_global_ambient.rgb, 1.0);\n"
              "    vec4 pica_specular_sum = vec4(0.0, 0.0, 0.0, 1.0);\n";
  } else {
    source << "    precise vec4 pica_diffuse_sum = vec4(0.0, 0.0, 0.0, 1.0);\n"
              "    precise vec4 pica_specular_sum = vec4(0.0, 0.0, 0.0, 1.0);\n";
  }
  if (bumpMode == 1U) {
    source << "    vec4 pica_bump_sample = " << bumpTextureSample << ";\n"
           << "    " << prec << "vec3 pica_surface_normal = 2.0 * pica_bump_sample.rgb - vec3(1.0);\n";
    if (recalcBumpZ) {
      source << "    pica_surface_normal.z = sqrt(max(1.0 - " << dotFn
             << "(pica_surface_normal.xy, pica_surface_normal.xy), 0.0));\n";
    }
  } else if (!fastMath) {
    source << "    vec3 pica_surface_normal = vec3(0.0, 0.0, 1.0);\n";
  }
  if (bumpMode == 2U) {
    source << "    vec4 pica_bump_sample = " << bumpTextureSample << ";\n"
           << "    " << prec << "vec3 pica_surface_tangent = 2.0 * pica_bump_sample.rgb - vec3(1.0);\n";
  } else if (needTangent) {
    source << "    vec3 pica_surface_tangent = vec3(1.0, 0.0, 0.0);\n";
  }
  if (needShadowFactor) {
    if (invertShadow) {
      source << "    vec4 pica_shadow_sample = " << shadowTextureSample << ";\n"
                "    vec4 pica_shadow_factor = vec4(1.0) - pica_shadow_sample;\n";
    } else {
      source << "    vec4 pica_shadow_factor = " << shadowTextureSample << ";\n";
    }
  }
  source << "    " << prec << "vec4 pica_normal_quaternion = pica_lighting_normalize(pica_normquat);\n";
  if (fastMath && bumpMode != 1U) {
    // Direct rotation of (0, 0, 1) by unit quaternion avoids two 3D cross products.
    source << "    vec3 pica_lighting_normal = vec3("
              "2.0 * (pica_normal_quaternion.x * pica_normal_quaternion.z + "
              "pica_normal_quaternion.w * pica_normal_quaternion.y), "
              "2.0 * (pica_normal_quaternion.y * pica_normal_quaternion.z - "
              "pica_normal_quaternion.w * pica_normal_quaternion.x), "
              "1.0 - 2.0 * (pica_normal_quaternion.x * pica_normal_quaternion.x + "
              "pica_normal_quaternion.y * pica_normal_quaternion.y));\n";
  } else {
    source << "    " << prec << "vec3 pica_lighting_normal = pica_quaternion_rotate("
              "pica_normal_quaternion, pica_surface_normal);\n";
  }
  if (needTangent) {
    source << "    " << prec << "vec3 pica_lighting_tangent = pica_quaternion_rotate("
              "pica_normal_quaternion, pica_surface_tangent);\n";
  }
  source << "    vec3 normal = pica_lighting_normal;\n"
         << "    " << prec << "vec3 pica_normalized_view = pica_lighting_normalize(pica_view);\n";
  if ((globalInputMask & (1U << 2U)) != 0U) {
    source << "    " << prec << "float pica_lut_nv = " << dotFn
           << "(pica_lighting_normal, pica_normalized_view);\n";
  }

  for (uint32_t slot = 0U; slot < lightCount; ++slot) {
    const uint32_t i = prog.Lights[slot][0];
    const uint32_t flags = prog.Lights[slot][1];
    const bool directional = (flags & 1U) != 0U;
    const bool twoSided = (flags & 2U) != 0U;
    const bool geo0 = (flags & 4U) != 0U;
    const bool geo1 = (flags & 8U) != 0U;
    const bool shadowLight = (flags & 16U) != 0U;
    const bool spotAtten = (flags & 32U) != 0U;
    const bool distAtten = (flags & 64U) != 0U;
    const bool isLastSlot = (slot + 1U == lightCount);

    uint32_t slotInputMask = 0U;
    const auto addSlotInput = [&](size_t s, bool en) {
      if (!en) return;
      const uint32_t inp = static_cast<uint32_t>(prog.Luts[s][0]);
      if (inp < 8U) slotInputMask |= (1U << inp);
    };
    addSlotInput(0U, d0Enabled);
    addSlotInput(1U, d1Enabled);
    addSlotInput(2U, spotAtten);
    addSlotInput(3U, isLastSlot && fresnelEnabled);
    addSlotInput(4U, blueEnabled);
    addSlotInput(5U, greenEnabled);
    addSlotInput(6U, redEnabled);

    const bool needHNorm = (slotInputMask & ((1U << 0U) | (1U << 1U) | (1U << 5U))) != 0U;
    const bool needH = geo0 || geo1 || needHNorm;
    const bool needSpotVec = (slotInputMask & (1U << 4U)) != 0U;

    source << "    {\n";
    source << "        vec3 l = fragment_uniforms.lighting_position[" << i << "].xyz"
           << (directional ? ";\n" : " + pica_view;\n");
    if (distAtten) {
      source << "        float distance_to_light = " << lenFn << "(l);\n";
    }
    source << "        l = pica_lighting_normalize(l);\n";
    if (needSpotVec) {
      source << "        vec3 spot = fragment_uniforms.lighting_spot_direction[" << i << "].xyz;\n";
    }
    if (needH) {
      source << "        vec3 h = pica_normalized_view + l;\n";
    }
    if (needHNorm) {
      source << "        vec3 h_norm = pica_lighting_normalize(h);\n";
    }
    source << "        float raw_ndotl = " << dotFn << "(l, pica_lighting_normal);\n"
              "        float ndotl = "
           << (twoSided ? "abs(raw_ndotl)" : "max(raw_ndotl, 0.0)") << ";\n";
    if ((slotInputMask & (1U << 0U)) != 0U) {
      source << "        " << prec << "float lut_nh = " << dotFn
             << "(pica_lighting_normal, h_norm);\n";
    }
    if ((slotInputMask & (1U << 1U)) != 0U) {
      source << "        " << prec << "float lut_vh = " << dotFn
             << "(pica_normalized_view, h_norm);\n";
    }
    if ((slotInputMask & (1U << 4U)) != 0U) {
      source << "        " << prec << "float lut_ls = " << dotFn << "(l, spot);\n";
    }
    if ((slotInputMask & (1U << 5U)) != 0U && envConfig == 8U) {
      source << "        " << prec << "float lut_cp = " << dotFn
             << "(h_norm - pica_lighting_normal * " << dotFn
             << "(pica_lighting_normal, h_norm), pica_lighting_tangent);\n";
    }
    if (geo0 || geo1) {
      source << "        float hlength = " << dotFn << "(h, h);\n"
                "        float geo = hlength == 0.0 ? 0.0 : min(ndotl / hlength, 1.0);\n";
    }

    const auto emitLut = [&](const char* varName, size_t samplerIdx, uint32_t tableIdx) {
      const auto& cfg = prog.Luts[samplerIdx];
      const uint32_t inp = static_cast<uint32_t>(cfg[0]);
      std::string xExpr = "0.0";
      switch (inp) {
      case 0U: xExpr = "lut_nh"; break;
      case 1U: xExpr = "lut_vh"; break;
      case 2U: xExpr = "pica_lut_nv"; break;
      case 3U: xExpr = "raw_ndotl"; break;
      case 4U: xExpr = "lut_ls"; break;
      case 5U: xExpr = envConfig == 8U ? "lut_cp" : "0.0"; break;
      default: break;
      }
      const bool unitScale = fastMath && cfg[2] == 1.0F;
      source << "        " << prec << "float " << varName << " = ";
      if (!unitScale) {
        source << FloatLiteral(cfg[2]) << " * ";
      }
      if (cfg[1] != 0.0F) {
        const std::string posExpr = twoSided ? ("abs(" + xExpr + ")") : ("max(" + xExpr + ", 0.0)");
        source << "pica_lighting_lut_unsigned(" << tableIdx << ", " << posExpr << ");\n";
      } else {
        source << "pica_lighting_lut_signed(" << tableIdx << ", " << xExpr << ");\n";
      }
    };

    if (spotAtten) {
      emitLut("spot_attenuation", 2U, 8U + i);
    }
    if (distAtten) {
      source << "        float distance_attenuation = pica_lighting_lut_unsigned(" << (16U + i)
             << ", clamp(fragment_uniforms.lighting_attenuation[" << i
             << "].y * distance_to_light + fragment_uniforms.lighting_attenuation[" << i
             << "].x, 0.0, 1.0));\n";
    }
    const bool hasAtten = spotAtten || distAtten;
    if (spotAtten && distAtten) {
      source << "        float attenuation = spot_attenuation * distance_attenuation;\n";
    } else if (spotAtten) {
      source << "        float attenuation = spot_attenuation;\n";
    } else if (distAtten) {
      source << "        float attenuation = distance_attenuation;\n";
    }

    if (d0Enabled) {
      emitLut("d0", 0U, 0U);
      source << "        vec3 s0 = fragment_uniforms.lighting_specular0[" << i << "].rgb * d0;\n";
    } else {
      source << "        vec3 s0 = fragment_uniforms.lighting_specular0[" << i << "].rgb;\n";
    }
    if (geo0) {
      source << "        s0 *= geo;\n";
    }

    if (redEnabled) {
      emitLut("red", 6U, 6U);
    }
    if (greenEnabled) {
      emitLut("green", 5U, 5U);
    }
    if (blueEnabled) {
      emitLut("blue", 4U, 4U);
    }
    const std::string rComp = redEnabled ? "red" : "1.0";
    const std::string gComp = greenEnabled ? "green" : rComp;
    const std::string bComp = blueEnabled ? "blue" : rComp;
    const bool hasRefl = redEnabled || greenEnabled || blueEnabled;
    if (d1Enabled) {
      emitLut("d1", 1U, 1U);
    }
    source << "        vec3 s1 = fragment_uniforms.lighting_specular1[" << i << "].rgb";
    if (hasRefl) {
      source << " * vec3(" << rComp << ", " << gComp << ", " << bComp << ")";
    }
    if (d1Enabled) {
      source << " * d1";
    }
    source << ";\n";
    if (geo1) {
      source << "        s1 *= geo;\n";
    }

    if (isLastSlot && fresnelEnabled) {
      emitLut("f", 3U, 3U);
      if ((fresnelSel & 1U) != 0U) source << "        pica_diffuse_sum.a = f;\n";
      if ((fresnelSel & 2U) != 0U) source << "        pica_specular_sum.a = f;\n";
    }

    source << "        vec3 diffuse = fragment_uniforms.lighting_diffuse[" << i << "].rgb * ndotl;\n";
    if (shadowFactorEnabled && shadowPrimary && shadowLight) {
      source << "        diffuse *= pica_shadow_factor.rgb;\n";
    }
    if (hasAtten) {
      if (fastMath) {
        source << "        pica_diffuse_sum.rgb += (diffuse + "
                  "fragment_uniforms.lighting_ambient[" << i << "].rgb) * attenuation;\n";
      } else {
        source << "        pica_diffuse_sum.rgb += diffuse * attenuation + "
                  "fragment_uniforms.lighting_ambient[" << i << "].rgb * attenuation;\n";
      }
    } else {
      source << "        pica_diffuse_sum.rgb += diffuse + "
                "fragment_uniforms.lighting_ambient[" << i << "].rgb;\n";
    }

    source << "        vec3 specular = (s0 + s1)";
    if (clampHighlights) {
      source << " * sign(ndotl)";
    }
    if (hasAtten) {
      source << " * attenuation";
    }
    source << ";\n";
    if (shadowFactorEnabled && shadowSecondary && shadowLight) {
      source << "        specular *= pica_shadow_factor.rgb;\n";
    }
    source << "        pica_specular_sum.rgb += specular;\n"
              "    }\n";
  }
  if (shadowFactorEnabled && shadowAlpha) {
    if ((fresnelSel & 1U) != 0U) source << "    pica_diffuse_sum.a *= pica_shadow_factor.a;\n";
    if ((fresnelSel & 2U) != 0U) source << "    pica_specular_sum.a *= pica_shadow_factor.a;\n";
  }
  if (!fastMath) {
    source << "    pica_diffuse_sum.rgb += "
              "fragment_uniforms.lighting_global_ambient.rgb;\n";
  }
  source << "    primary_fragment_color = clamp(pica_diffuse_sum, vec4(0.0), "
            "vec4(1.0));\n"
            "    secondary_fragment_color = clamp(pica_specular_sum, "
            "vec4(0.0), vec4(1.0));\n";
  mainBody = source.Take();
  return true;
}

} // namespace Sm3dlNativeGame
