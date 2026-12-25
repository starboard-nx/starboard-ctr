#pragma once

#include "sm3dl_native_pica_frontend.h"
#include "sm3dl/renderer/pica_render_backend.h"

#include <array>
#include <string>
#include <string_view>

#include "fast/sm3dl/pica_fragment_lighting.h"

namespace Sm3dlNativeGame {

enum class Sm3dlPicaShaderBuildPurpose { RuntimeDraw, OfflineSource };

struct Sm3dlPicaFragmentLightingUniformState {
  Sm3dlPicaFragmentLightingUniformState()
      : Specular0{}, Specular1{}, Diffuse{}, Ambient{}, Position{},
        SpotDirection{}, Attenuation{}, GlobalAmbient{} {}
  explicit Sm3dlPicaFragmentLightingUniformState(
      Sm3dlPicaUninitializedTag) noexcept {}
  std::array<std::array<float, 4>, 8> Specular0;
  std::array<std::array<float, 4>, 8> Specular1;
  std::array<std::array<float, 4>, 8> Diffuse;
  std::array<std::array<float, 4>, 8> Ambient;
  std::array<std::array<float, 4>, 8> Position;
  std::array<std::array<float, 4>, 8> SpotDirection;
  std::array<std::array<float, 4>, 8> Attenuation;
  std::array<float, 4> GlobalAmbient;

  bool operator==(
      const Sm3dlPicaFragmentLightingUniformState &) const = default;
};

bool Sm3dlPicaFragmentLightingEnabled(const Sm3dlPicaDrawPacket &packet);

bool Sm3dlPicaFragmentLightingUsesLuts(const Sm3dlPicaDrawPacket &packet);

bool Sm3dlPicaFragmentLightingConfigurationSupported(
    const Sm3dlPicaDrawPacket &packet, std::string *error = nullptr,
    Sm3dlPicaShaderBuildPurpose purpose = Sm3dlPicaShaderBuildPurpose::RuntimeDraw);

uint64_t ComputeSm3dlPicaFragmentLightingStructuralKey(
    const Sm3dlPicaDrawPacket &packet);

Sm3dl::Renderer::PicaFragmentLightingLayout
BuildSm3dlPicaFragmentLightingLayout(const Sm3dlPicaDrawPacket &packet);

void PopulateSm3dlPicaFragmentLightingUniformState(
    const Fast::Sm3dl::PicaFragmentLightingState &lighting,
    Sm3dlPicaFragmentLightingUniformState &uniforms) noexcept;

Sm3dlPicaFragmentLightingUniformState
BuildSm3dlPicaFragmentLightingUniformState(const Sm3dlPicaDrawPacket &packet);

bool GenerateSm3dlPicaFragmentLightingSource(const Sm3dlPicaDrawPacket &packet,
                                             std::string_view bumpTextureSample,
                                             std::string_view shadowTextureSample,
                                             std::string &declarations,
                                             std::string &mainBody,
                                             std::string *error = nullptr,
                                             Sm3dlPicaShaderBuildPurpose purpose = Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                                             bool parametric = false,
                                             bool fastMath = false);

} // namespace Sm3dlNativeGame
