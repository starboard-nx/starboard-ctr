#include "ctr_widescreen_filter.h"
#include "ctr_flat_rows_classifier.h"
#include "ctr_widescreen_measure.h"

#include "fast/backends/pica_ab_cycle.h"

namespace Sm3dlNativeGame {

CtrWidescreenFilter::CtrWidescreenFilter(Sm3dlNativePicaSubmissionQueue& queue,
                                         const Sm3dlPicaPhysicalMemoryView& memory,
                                         float wideFactor) noexcept
    : mQueue(queue),
      mMemory(memory),
      mWideFactor(wideFactor > 1.0F ? wideFactor : 1.0F),
      mMeasureMemo(std::make_unique<CtrWidescreenMeasureDetail::NdcBoundsMemoCache>()),
      mFlatRows(CtrFlatRowsDetail::FlatRowsConfigured()),
      mFlatRowsClassifier(std::make_unique<CtrFlatRowsClassifier>()) {
    mCurrentSubtitleRawMinTop.fill(kCtrLowerScreenHeight);
}

CtrWidescreenFilter::~CtrWidescreenFilter() = default;

const CtrWidescreenMeasureDetail::MemoStats& CtrWidescreenFilter::MeasureMemoStats() const noexcept {
    return mMeasureMemo->Stats();
}

void CtrWidescreenFilter::PublishMeasureMemoStatsAtomic() noexcept {
    const auto& s = mMeasureMemo->Stats();
    mMeasureMemoStatsAtomic[0].store(s.Hits, std::memory_order_relaxed);
    mMeasureMemoStatsAtomic[1].store(s.VersionHits, std::memory_order_relaxed);
    mMeasureMemoStatsAtomic[2].store(s.ContentHits, std::memory_order_relaxed);
    mMeasureMemoStatsAtomic[3].store(s.Misses, std::memory_order_relaxed);
    mMeasureMemoStatsAtomic[4].store(s.LargeDraws, std::memory_order_relaxed);
    mMeasureMemoStatsAtomic[5].store(s.LargeDrawEvals, std::memory_order_relaxed);
    mMeasureMemoStatsAtomic[6].store(s.MaxLargeDrawVerts, std::memory_order_relaxed);
    mMeasureMemoStatsAtomic[7].store(s.LargeDrawPathMask, std::memory_order_relaxed);
    mMeasureMemoStatsAtomic[8].store(s.MaxLargeDrawVsHash, std::memory_order_relaxed);
    mMeasureMemoStatsAtomic[9].store(s.LargeRawHits, std::memory_order_relaxed);
}

bool CtrWidescreenFilter::FlatRowsActive() const noexcept {
    return mFlatRows != Fast::PicaAbCycle::Toggled(Fast::PicaAbCycle::kFlat);
}

uint64_t CtrWidescreenFilter::FlatRowsMemoHits() const noexcept {
    const auto& s = mFlatRowsClassifier->GetStats();
    return s.StaticHits + s.DynamicMemoHits;
}

uint64_t CtrWidescreenFilter::FlatRowsMemoMisses() const noexcept {
    return mFlatRowsClassifier->GetStats().DynamicMemoMisses;
}

uint64_t CtrWidescreenFilter::FlatRowsVertexEvaluations() const noexcept {
    return mFlatRowsClassifier->GetStats().VertexEvaluations;
}

void CtrWidescreenFilter::BeginCommandListBatch() {
    mMeasureMemo->BeginBatch();
    mQueue.BeginCommandListBatch();
}

void CtrWidescreenFilter::ClearMeasureMemo() noexcept {
    mMeasureMemo->Clear();
    mFlatRowsClassifier->Clear();
}

void CtrWidescreenFilter::NoteFlatRows(const std::array<uint32_t, 0x300>& registers,
                                       const Sm3dlPicaShaderState& shader,
                                       const std::array<std::array<float, 4>, 96>& floatUniforms,
                                       const std::array<std::array<float, 4>, 16>& defaultAttrs,
                                       bool indexed,
                                       const Sm3dlPicaRegisterFile* pagedRegisters) {
    const uint32_t rawVertexCount = registers[0x228U];
    if (rawVertexCount == 0U) {
        return;
    }
    const PositionRegInfo posInfo = FindPositionOutput(registers);
    if (!posInfo.Found) {
        return;
    }
    uint32_t positionComponents = 0U;
    for (const uint8_t component : posInfo.Component) {
        positionComponents |= 1U << (component & 3U);
    }

    Sm3dlPicaFlatRowFacts facts{};
    if (mFlatRowsClassifier->TryClassifyStatic(registers, shader, posInfo.Register, positionComponents, facts)) {
        mQueue.SetNextDrawFlatRows(facts);
        ++mStats.FlatRowsTaggedDraws;
        return;
    }

    if (rawVertexCount > CtrFlatRowsDetail::kMaximumFlatRowVertices) {
        return;
    }
    constexpr uint8_t kFlatDynamicGroups =
        CtrWidescreenMeasureDetail::kDirtyVertexInput |
        CtrWidescreenMeasureDetail::kDirtyShaderInterface;
    if (!EnsureScratchGroupsDecoded(kFlatDynamicGroups, registers, indexed, pagedRegisters)) {
        return;
    }
    if (mFlatRowsClassifier->ClassifyDynamic<CtrWidescreenMeasureDetail::DrawVertexFetcher>(
            registers, shader, floatUniforms, defaultAttrs, mDecodedTracker.State(), mMemory,
            posInfo.Register, positionComponents, facts)) {
        mQueue.SetNextDrawFlatRows(facts);
        ++mStats.FlatRowsTaggedDraws;
    }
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
