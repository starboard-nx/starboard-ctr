#include "ctr_widescreen_filter.h"
#include "ctr_widescreen_measure.h"

namespace Sm3dlNativeGame {

CtrWidescreenFilter::CtrWidescreenFilter(Sm3dlNativePicaSubmissionQueue& queue,
                                         const Sm3dlPicaPhysicalMemoryView& memory,
                                         float wideFactor) noexcept
    : mQueue(queue),
      mMemory(memory),
      mWideFactor(wideFactor > 1.0F ? wideFactor : 1.0F),
      mMeasureMemo(std::make_unique<CtrWidescreenMeasureDetail::NdcBoundsMemoCache>()) {
    mCurrentSubtitleRawMinTop.fill(kCtrLowerScreenHeight);
}

CtrWidescreenFilter::~CtrWidescreenFilter() = default;

const CtrWidescreenMeasureDetail::MemoStats& CtrWidescreenFilter::MeasureMemoStats() const noexcept {
    return mMeasureMemo->Stats();
}

void CtrWidescreenFilter::BeginCommandListBatch() {
    mMeasureMemo->BeginBatch();
    mQueue.BeginCommandListBatch();
}

void CtrWidescreenFilter::ClearMeasureMemo() noexcept {
    mMeasureMemo->Clear();
}

bool CtrWidescreenFilter::MeasureDrawNdcBounds(const std::array<uint32_t, 0x300>& registers,
                              const Sm3dlPicaShaderState& shader,
                              const std::array<std::array<float, 4>, 96>& floatUniforms,
                              const std::array<std::array<float, 4>, 16>& defaultAttrs,
                              bool indexed,
                              const Sm3dlPicaRegisterFile* pagedRegisters,
                              const PositionRegInfo& posInfo,
                              float& outMinX, float& outMaxX,
                              float& outMinY, float& outMaxY,
                              bool* outConstantW,
                              bool requireConstantW) {
    const uint32_t rawVertexCount = registers[0x228U];
    if (rawVertexCount == 0U ||
        rawVertexCount > CtrWidescreenMeasureDetail::kMaxMeasuredVertices) {
        return false;
    }
    constexpr uint8_t kMeasureGroups =
        CtrWidescreenMeasureDetail::kDirtyVertexInput |
        CtrWidescreenMeasureDetail::kDirtyShaderInterface;
    if (!EnsureScratchGroupsDecoded(kMeasureGroups, registers, indexed, pagedRegisters)) {
        return false;
    }
    const auto& state = mDecodedTracker.State();
    const uint32_t vertexCount = state.VertexInput.VertexCount;
    if (vertexCount == 0U || vertexCount > CtrWidescreenMeasureDetail::kMaxMeasuredVertices) {
        return false;
    }

    CtrWidescreenMeasureDetail::ShaderProgramView shaderView{};
    shaderView.Program = std::span<const uint32_t>(
        shader.Program.data(),
        std::min<size_t>(shader.ProgramWordCount, shader.Program.size()));
    shaderView.Swizzles = std::span<const uint32_t>(
        shader.Swizzles.data(),
        std::min<size_t>(shader.SwizzleWordCount, shader.Swizzles.size()));
    shaderView.ProgramIdentity = shader.Program.MutationIdentity();
    shaderView.SwizzleIdentity = shader.Swizzles.MutationIdentity();
    shaderView.FloatUniforms = &floatUniforms;
    shaderView.IntegerUniforms = &shader.IntegerUniforms;
    shaderView.BooleanUniforms = &shader.BooleanUniforms;

    const auto bounds = mMeasureMemo->Measure(
        registers, state, mMemory, shaderView, defaultAttrs, posInfo, mMemoFrameCounter,
        nullptr, requireConstantW);
    if (!bounds.Valid) {
        return false;
    }
    outMinX = bounds.MinX;
    outMaxX = bounds.MaxX;
    outMinY = bounds.MinY;
    outMaxY = bounds.MaxY;
    if (outConstantW != nullptr) {
        *outConstantW = bounds.ConstantW;
    }
    return true;
}

bool CtrWidescreenFilter::MeasureDrawNdcPoints(const std::array<uint32_t, 0x300>& registers,
                              const Sm3dlPicaShaderState& shader,
                              const std::array<std::array<float, 4>, 96>& floatUniforms,
                              const std::array<std::array<float, 4>, 16>& defaultAttrs,
                              bool indexed,
                              const Sm3dlPicaRegisterFile* pagedRegisters,
                              const PositionRegInfo& posInfo,
                              std::vector<std::array<float, 2>>& points) {
    points.clear();
    constexpr uint8_t kMeasureGroups =
        CtrWidescreenMeasureDetail::kDirtyVertexInput |
        CtrWidescreenMeasureDetail::kDirtyShaderInterface;
    if (!EnsureScratchGroupsDecoded(kMeasureGroups, registers, indexed, pagedRegisters)) {
        return false;
    }
    const auto& state = mDecodedTracker.State();
    CtrWidescreenMeasureDetail::ShaderProgramView shaderView{};
    shaderView.Program = std::span<const uint32_t>(
        shader.Program.data(),
        std::min<size_t>(shader.ProgramWordCount, shader.Program.size()));
    shaderView.Swizzles = std::span<const uint32_t>(
        shader.Swizzles.data(),
        std::min<size_t>(shader.SwizzleWordCount, shader.Swizzles.size()));
    shaderView.ProgramIdentity = shader.Program.MutationIdentity();
    shaderView.SwizzleIdentity = shader.Swizzles.MutationIdentity();
    shaderView.FloatUniforms = &floatUniforms;
    shaderView.IntegerUniforms = &shader.IntegerUniforms;
    shaderView.BooleanUniforms = &shader.BooleanUniforms;
    return CtrWidescreenMeasureDetail::MeasureNdcPointsUncached(
        state, mMemory, shaderView, defaultAttrs, posInfo, points);
}

bool CtrWidescreenFilter::MeasureDrawVertexColor(const std::array<uint32_t, 0x300>& registers,
                                                 const Sm3dlPicaShaderState& shader,
                                                 const std::array<std::array<float, 4>, 96>& floatUniforms,
                                                 const std::array<std::array<float, 4>, 16>& defaultAttrs,
                                                 bool indexed,
                                                 const Sm3dlPicaRegisterFile* pagedRegisters,
                                                 std::array<float, 4>& outColor) {
    const PositionRegInfo colorInfo = FindColorOutput(registers);
    if (!colorInfo.Found) {
        return false;
    }
    constexpr uint8_t kMeasureGroups =
        CtrWidescreenMeasureDetail::kDirtyVertexInput |
        CtrWidescreenMeasureDetail::kDirtyShaderInterface;
    if (!EnsureScratchGroupsDecoded(kMeasureGroups, registers, indexed, pagedRegisters)) {
        return false;
    }
    const auto& state = mDecodedTracker.State();
    CtrWidescreenMeasureDetail::ShaderProgramView shaderView{};
    shaderView.Program = std::span<const uint32_t>(
        shader.Program.data(),
        std::min<size_t>(shader.ProgramWordCount, shader.Program.size()));
    shaderView.Swizzles = std::span<const uint32_t>(
        shader.Swizzles.data(),
        std::min<size_t>(shader.SwizzleWordCount, shader.Swizzles.size()));
    shaderView.ProgramIdentity = shader.Program.MutationIdentity();
    shaderView.SwizzleIdentity = shader.Swizzles.MutationIdentity();
    shaderView.FloatUniforms = &floatUniforms;
    shaderView.IntegerUniforms = &shader.IntegerUniforms;
    shaderView.BooleanUniforms = &shader.BooleanUniforms;
    return CtrWidescreenMeasureDetail::MeasureVertexColorMaxAlphaUncached(
        state, mMemory, shaderView, defaultAttrs, colorInfo, outColor);
}

} // namespace Sm3dlNativeGame
