#pragma once

#include "sm3dl_native_pica_draw_state.h"
#include "fast/renderer3ds/pica_tev_program.h"
#include "fast/renderer3ds/pica_lighting_program.h"
#include "fast/renderer3ds/pica_proctex_program.h"
#include "sm3dl_native_pica_fragment_lighting_gen.h"
#include "sm3dl_native_pica_proctex.h"
#include "sm3dl/renderer/pica_shader_hooks.h"
#include "sm3dl/renderer/pica_shader_source_identity.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace Sm3dlNativeGame {

enum class Sm3dlPicaTevMode { Specialized, Parametric };

// Explicit thread-safe dialect selector for fragment shader codegen.
// GlobalDefault follows the active process/thread TevExpressions configuration;
// Force* variants ignore global state so background shader upgrades never
// collide with a live gameplay session running a different dialect.
enum class Sm3dlPicaFastMathDialect : uint8_t {
    GlobalDefault = 0,
    ForceFastV7 = 1,
    ForceFastV8 = 2,
    ForceExact = 3,
};

struct Sm3dlPicaFragmentUniformState {
    using FogLutArray = std::array<std::array<float, 2>, 128>;
    using FogLutType = Sm3dlPicaZeroDefaultArray<std::array<float, 2>, 128>;

    Sm3dlPicaFragmentUniformState()
        : FogLut{}, LightingRevision(0U), ProgramRevision(0U),
          ProcTexProgram{}, TevConstants{}, CombinerBufferColor{},
          AlphaReference(0), FogColor{}, TextureLodBias{}, Lighting{},
          ShadowTextureBias(0), ShadowOrthographic(0),
          ShadowBiasConstant(0.0F), ShadowBiasLinear(0.0F),
          TevProgram{}, LightingProgram{}, FragmentControl{} {}
    explicit Sm3dlPicaFragmentUniformState(
        Sm3dlPicaUninitializedTag tag) noexcept
        : LightingRevision(0U),
          ProgramRevision(0U),
          ProcTexProgram(tag),
          Lighting(tag),
          TevProgram(Fast::Renderer3ds::PicaUninitializedTag{}),
          LightingProgram(Fast::Renderer3ds::PicaUninitializedTag{}) {}
    FogLutType FogLut;
    // Globally unique revision of Lighting when populated from cached decode
    // (0 when manually constructed, restored from savestate or interpolated).
    // Bit 63 (kSm3dlPicaLightingRevisionCleanBit) is set only when the packed
    // lighting floats contain neither NaN nor -0.0f, allowing O(1) equality
    // checks across transitions.
    uint64_t LightingRevision;
    // Globally unique revision of TevProgram + LightingProgram when populated
    // from cached structural decode (0 when uncached or restored from savestate).
    uint64_t ProgramRevision;
    Sm3dlPicaProcTexUniformState ProcTexProgram;
    std::array<std::array<float, 4>, 6> TevConstants;
    std::array<float, 4> CombinerBufferColor;
    int32_t AlphaReference;
    std::array<float, 4> FogColor;
    std::array<float, 4> TextureLodBias;
    Sm3dlPicaFragmentLightingUniformState Lighting;
    int32_t ShadowTextureBias;
    int32_t ShadowOrthographic;
    float ShadowBiasConstant;
    float ShadowBiasLinear;
    Fast::Renderer3ds::PicaTevProgram TevProgram;
    Fast::Renderer3ds::PicaLightingProgram LightingProgram;
    std::array<uint32_t, 4> FragmentControl; // native fog, alpha-test, texture main/config0
};

inline constexpr uint64_t kSm3dlPicaLightingRevisionCleanBit = 1ULL << 63U;
// Sentinel LightingRevision when fragment lighting is disabled for the draw
// and the shader never reads uniforms.Lighting (carries CleanBit so frame
// interpolation treats matching unlit draws as identically clean).
inline constexpr uint64_t kSm3dlPicaLightingDisabledRevision =
    (1ULL << 63U) | (1ULL << 62U);
// Sentinel ProgramRevision when a specialized draw has no parametric/uber
// shader attached and never reads TevProgram, LightingProgram, FragmentControl,
// or ProcTexProgram (offsets >= 2112).
inline constexpr uint64_t kSm3dlPicaProgramUnusedRevision = 1ULL << 62U;

struct Sm3dlPicaGeneratedFragmentShader {
    Sm3dlPicaGeneratedFragmentShader()
        : Source(),
          Uniforms(),
          StateKey(0),
          PrewarmedDkshKey(0),
          PrewarmedUsedUniformBytes(0),
          DialectFlags(0),
          PrewarmedStageFlags(0),
          SourceIdentity(),
          Hooks() {}
    explicit Sm3dlPicaGeneratedFragmentShader(Sm3dlPicaUninitializedTag tag) noexcept
        : Source(),
          Uniforms(tag),
          PrewarmedDkshKey(0),
          PrewarmedUsedUniformBytes(0),
          DialectFlags(0),
          PrewarmedStageFlags(0),
          SourceIdentity(
              Sm3dl::Renderer::PicaShaderSourceIdentity::UninitializedTag{}),
          Hooks(Sm3dl::Renderer::PicaShaderHookLayout::UninitializedTag{}) {}
    std::string Source;
    Sm3dlPicaFragmentUniformState Uniforms;
    uint64_t StateKey;
    uint64_t PrewarmedDkshKey;
    uint32_t PrewarmedUsedUniformBytes;
    uint16_t DialectFlags;
    uint8_t PrewarmedStageFlags;
    Sm3dl::Renderer::PicaShaderSourceIdentity SourceIdentity;
    Sm3dl::Renderer::PicaShaderHookLayout Hooks;
};

// True when a specialized program's PICA depth equals the rasterized depth
// exactly, so it leaves depth to fixed function.
bool Sm3dlPicaFragmentDepthIsRasterDepth(const Sm3dlPicaDecodedDrawState& state,
                                         Sm3dlPicaTevMode mode = Sm3dlPicaTevMode::Specialized);

uint64_t ComputeSm3dlPicaFragmentShaderStateKey(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    Sm3dlPicaTevMode mode = Sm3dlPicaTevMode::Specialized);

void PopulateSm3dlPicaFragmentUniformState(
    const Sm3dlPicaDrawPacket& packet,
    Sm3dlPicaFragmentUniformState& uniforms);

void PopulateSm3dlPicaFragmentUniformState(
    const Sm3dlPicaDrawPacket& packet,
    Sm3dlPicaFragmentUniformState& uniforms,
    const Fast::Renderer3ds::PicaTevProgram* cachedTevProgram,
    const Fast::Renderer3ds::PicaLightingProgram* cachedLightingProgram,
    uint64_t cachedProgramRevision = 0U,
    bool skipDisabledLighting = false,
    bool skipProgramUniforms = false);

Sm3dlPicaFragmentUniformState BuildSm3dlPicaFragmentUniformState(
    const Sm3dlPicaDrawPacket& packet);

// OfflineSource emits identical code without draw-time uniforms or resident
// lighting LUTs. It rejects missing data that would be embedded into source.
bool GenerateSm3dlPicaFragmentShader(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    Sm3dlPicaGeneratedFragmentShader& shader,
    std::string* error = nullptr,
    Sm3dlPicaShaderBuildPurpose purpose = Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
    Sm3dlPicaTevMode mode = Sm3dlPicaTevMode::Specialized,
    Sm3dlPicaFastMathDialect dialect = Sm3dlPicaFastMathDialect::GlobalDefault);

// The parametric program of one structural configuration. Its text depends
// only on native fragment lighting, an integer (shadow) texture 0 and the
// procedural texture unit; every parametric draw program is one of these,
// with draw-specific hooks.
bool GenerateSm3dlPicaParametricBaseFragmentShader(
    bool fragmentLighting, bool integerTexture0,
    Sm3dlPicaGeneratedFragmentShader& shader, std::string* error = nullptr,
    bool procTex = true, bool lightingUsesLuts = true,
    Sm3dlPicaFastMathDialect dialect = Sm3dlPicaFastMathDialect::GlobalDefault);

// Cached immutable template for one of the 128 structural parametric fragment
// variants (7 boolean flags: fragmentLighting, lightingUsesLuts,
// integerTexture0, procTexEnabled, shadowOutput, rasterDepth, fastMath).
struct Sm3dlPicaParametricFragmentTemplate {
    bool Valid = false;
    std::shared_ptr<const std::string> Source;
    Sm3dl::Renderer::PicaShaderSourceIdentity Identity{};
    Sm3dl::Renderer::PicaShaderHookLayout BaseHooks{};
};

// Builds or reuses a cached parametric fragment program template for the draw,
// returning shared Source + SourceIdentity + draw-specific StateKey and Hooks
// without regenerating or rehashing GLSL text or populating unused uniforms.
bool BuildSm3dlPicaParametricFragmentShaderCached(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    std::array<Sm3dlPicaParametricFragmentTemplate, 128>& templateCache,
    uint64_t& outStateKey,
    std::shared_ptr<const std::string>& outSource,
    Sm3dl::Renderer::PicaShaderSourceIdentity& outIdentity,
    Sm3dl::Renderer::PicaShaderHookLayout& outHooks,
    std::string* error = nullptr,
    Sm3dlPicaShaderBuildPurpose purpose = Sm3dlPicaShaderBuildPurpose::RuntimeDraw);

} // namespace Sm3dlNativeGame
