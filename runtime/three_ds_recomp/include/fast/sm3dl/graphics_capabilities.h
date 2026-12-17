#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace Fast::Sm3dl {

enum class GraphicsCapability : uint8_t {
    NriInterop,
    NriDirectionalShadows,
    SampledSceneColor,
    SampledDepth,
    ValidViewMetadata,
    WorldOverlayBoundary,
    WorldGeometryInsertionPoint,
    DecodedStaticMesh,
    GrassSceneInstances,
    StableTextureIdentity,
    TexturePixelsOnDemand,
    PlayerGrassInteractor,
    GrassComputeInteraction,
    NormalGuide,
    MaterialGuide,
    Msaa2x,
    Msaa4x,
    Msaa8x,
    MultisampledDepthResolve,
    MotionVectors,
    LinearHdrWorkingColor,
    TemporalHistory,
    Smaa1x,
    FidelityFxSssr,
    FidelityFxCacao,
    NriNisUpscaler,
    NriFsrUpscaler,
    NriXessUpscaler,
    NriDlssUpscaler,
    PresentTearing,
    ExclusiveFullscreen,
    NativeSurfaceLighting,
    BrixelizerGlobalIllumination,
    ImmerseMxao,
    // Screen-space diffuse GI (fast/renderer/diffuse_gi_pass.h on this device).
    ScreenSpaceGlobalIllumination,
};

// Last enumerator, for code that visits every capability.
inline constexpr GraphicsCapability kLastGraphicsCapability =
    GraphicsCapability::ScreenSpaceGlobalIllumination;

struct GraphicsCapabilityState {
    bool Available = false;
    std::string Reason;
};

class GraphicsCapabilities {
  public:
    void Set(GraphicsCapability capability, bool available,
             std::string reason = {});
    [[nodiscard]] bool Has(GraphicsCapability capability) const;
    [[nodiscard]] const GraphicsCapabilityState&
    Get(GraphicsCapability capability) const;

  private:
    std::unordered_map<GraphicsCapability, GraphicsCapabilityState> mStates;
};

} // namespace Fast::Sm3dl
