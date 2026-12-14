#pragma once

// Generic 16:9 widescreen PICA packet filter for 3DS titles that keep a
// separate lower-screen presentation (non-SM3DL dual-screen titles).
//
// Sits between Sm3dlNativePicaFrontend and Sm3dlNativePicaSubmissionQueue:
//  - Upper-screen 3D perspective draws (240x400 viewport, perspective w row)
//    stretch over the widened 16:9 top target while shrinking the horizontal
//    clip axis (uniform row FirstRow + 1) by 1 / wideFactor so 3D geometry
//    keeps exact proportions and reveals more world on the left and right.
//  - Upper-screen 2D orthographic draws keep 1:1 native proportions on the
//    widened target: full-width fades/wipes stretch edge-to-edge, corner HUD
//    widgets anchor to the 16:9 left/right edge, and dialogue boxes / logos
//    stay centered.
//  - Lower-screen draws into a shared 240x400 target (viewport height <= 322)
//    scale linearly across the target so sub-rectangle display transfers blit
//    a clean 4:3 lower-screen display texture, while tracking whether the
//    lower screen currently has visible content (used to auto-hide boot menus).

#include "ctr_single_screen.h"
#include "pica_vertex_program_cpu.h"
#include "sm3dl_native_pica_draw_state.h"
#include "sm3dl_native_pica_frontend.h"
#include "sm3dl_native_pica_submission.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace Sm3dlNativeGame {

struct CtrWidescreenFilterStats {
    uint64_t UpperPerspectiveDraws = 0;
    uint64_t UpperOrthoStretchedDraws = 0;
    uint64_t UpperOrthoLeftDraws = 0;
    uint64_t UpperOrthoRightDraws = 0;
    uint64_t UpperOrthoCenteredDraws = 0;
    uint64_t LowerSharedTargetDraws = 0;
    uint64_t UnknownProjectionDraws = 0;
};

class CtrWidescreenFilter final : public Sm3dlPicaPacketSink {
  public:
    CtrWidescreenFilter(Sm3dlNativePicaSubmissionQueue& queue,
                        const Sm3dlPicaPhysicalMemoryView& memory,
                        float wideFactor) noexcept
        : mQueue(queue), mMemory(memory), mWideFactor(wideFactor > 1.0F ? wideFactor : 1.0F) {}

    [[nodiscard]] float WidescreenFactor() const noexcept { return mWideFactor; }
    [[nodiscard]] const CtrWidescreenFilterStats& Stats() const noexcept { return mStats; }
    // True once the title has drawn visible content onto the lower screen in
    // the most recently transferred lower-screen frame.
    [[nodiscard]] bool LowerScreenHasContent() const noexcept {
        return mLowerHasContent.load(std::memory_order_relaxed);
    }
    // Consecutive lower-screen transfers that had zero textured draws (used to
    // detect cleanly when File Select transitions into gameplay / cutscenes).
    [[nodiscard]] uint32_t EmptyLowerTransferStreak() const noexcept {
        return mEmptyLowerTransferStreak.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool SawNonEmptyLowerTransfer() const noexcept {
        return mSawNonEmptyLowerTransfer.load(std::memory_order_relaxed);
    }
    // Number of textured draws submitted to the lower screen before the most
    // recent lower-screen display transfer (used to distinguish a minimal
    // title prompt from a full interactive menu such as File Select).
    [[nodiscard]] uint32_t LastLowerTexturedDraws() const noexcept {
        return mLastLowerTexturedDraws.load(std::memory_order_relaxed);
    }

    bool SubmitHardwareRegisterWrite(const Sm3dlPicaHardwareRegisterWrite& write,
                                     std::string* error = nullptr) override {
        return mQueue.SubmitHardwareRegisterWrite(write, error);
    }

    bool SubmitDrawPacket(const Sm3dlPicaDrawPacket& packet,
                          std::string* error = nullptr) override {
        packet.Registers.CopyTo(mScratchRegisters);
        packet.VertexShader.FloatUniforms.CopyTo(mScratchFloatUniforms);
        PrepareDraw(mScratchRegisters, packet.VertexShader, mScratchFloatUniforms,
                    packet.DefaultAttributes, packet.Indexed, &packet.Registers);
        return mQueue.SubmitDrawPacket(packet, error);
    }

    bool SubmitDrawPacketSource(const Sm3dlPicaDrawPacketSource& source,
                                std::string* error = nullptr) override {
        if (source.Registers != nullptr && source.VertexShader != nullptr &&
            source.VertexFloatUniforms != nullptr && source.DefaultAttributes != nullptr) {
            PrepareDraw(*source.Registers, *source.VertexShader, *source.VertexFloatUniforms,
                        *source.DefaultAttributes, source.Indexed, source.PagedRegisters);
        }
        return mQueue.SubmitDrawPacketSource(source, error);
    }

    bool SubmitInterruptAfterGpuWork(Sm3dlPicaInterruptId interrupt,
                                     std::string* error = nullptr) override {
        return mQueue.SubmitInterruptAfterGpuWork(interrupt, error);
    }

    bool SubmitDisplayTransfer(const Sm3dlPicaDisplayTransfer& transfer, bool* deferredToGpu,
                               std::string* error = nullptr,
                               bool* cpuCopySuppressed = nullptr) override {
        const uint32_t outHeight = transfer.OutputSize >> 16U;
        const bool isLowerTransfer = (outHeight > 0U && outHeight <= 320U);
        if (isLowerTransfer) {
            const uint32_t draws = mCurrentLowerTexturedDraws;
            mLastLowerTexturedDraws.store(draws, std::memory_order_relaxed);
            const bool hasContent = draws > 0U;
            mLowerHasContent.store(hasContent, std::memory_order_relaxed);
            if (hasContent) {
                mSawNonEmptyLowerTransfer.store(true, std::memory_order_relaxed);
                mEmptyLowerTransferStreak.store(0U, std::memory_order_relaxed);
            } else {
                const uint32_t prev = mEmptyLowerTransferStreak.load(std::memory_order_relaxed);
                mEmptyLowerTransferStreak.store(prev < 10000U ? prev + 1U : prev,
                                                std::memory_order_relaxed);
            }
            mCurrentLowerTexturedDraws = 0U;
        }
        return mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed);
    }

    bool SubmitMemoryFill(const Sm3dlPicaMemoryFillCommand& command, bool* deferredToGpu,
                          std::string* error = nullptr) override {
        return mQueue.SubmitMemoryFill(command, deferredToGpu, error);
    }

    void BeginCommandListBatch() override { mQueue.BeginCommandListBatch(); }
    void EndCommandListBatch() override { mQueue.EndCommandListBatch(); }

  private:
    struct CachedProjection {
        uint64_t ProgramIdentity = 0;
        uint64_t SwizzleIdentity = 0;
        uint32_t ProgramWordCount = 0;
        uint32_t SwizzleWordCount = 0;
        uint8_t PositionReg = 0;
        CtrProjectionRows Rows{};
    };

    struct PositionRegInfo {
        uint8_t Register = 0;
        std::array<uint8_t, 4> Component{0, 1, 2, 3};
        bool Found = false;
    };

    static inline float Float24(uint32_t raw) noexcept {
        const uint32_t body = raw & 0x7FFFFFU;
        if (body == 0U) return 0.0F;
        const uint32_t sign = (raw & 0x800000U) << 8U;
        return std::bit_cast<float>(sign | ((body << 7U) + 0x20000000U));
    }

    static inline bool IsFiniteBits(float v) noexcept {
        return (std::bit_cast<uint32_t>(v) & 0x7F800000U) != 0x7F800000U;
    }

    static PositionRegInfo FindPositionOutput(const std::array<uint32_t, 0x300>& registers) noexcept {
        PositionRegInfo result;
        uint32_t mask = registers[0x2BDU] & 0xFFFFU;
        unsigned mapIndex = 0U;
        while (mask != 0U && mapIndex < 7U) {
            const unsigned reg = static_cast<unsigned>(std::countr_zero(mask));
            mask &= mask - 1U;
            const uint32_t map = registers[0x050U + mapIndex++];
            if ((map & 0x1F1F1F1FU) == 0x03020100U) {
                result.Register = static_cast<uint8_t>(reg);
                result.Found = true;
                return result;
            }
            bool any = false;
            for (unsigned c = 0U; c < 4U; ++c) {
                const uint32_t semantic = (map >> (c * 8U)) & 0x1FU;
                if (semantic < 4U) {
                    result.Component[semantic] = static_cast<uint8_t>(c);
                    any = true;
                }
            }
            if (any) {
                result.Register = static_cast<uint8_t>(reg);
                result.Found = true;
                return result;
            }
        }
        return result;
    }

    static uint64_t HashWords(const uint32_t* words, size_t count) noexcept {
        uint64_t h = 1469598103934665603ULL;
        for (size_t i = 0U; i < count; ++i) {
            h ^= words[i];
            h *= 1099511628211ULL;
        }
        return h | 1ULL;
    }

    const CtrProjectionRows& LookupProjectionRows(const Sm3dlPicaShaderState& shader,
                                                  uint8_t positionReg) {
        const size_t progCount = std::min<size_t>(shader.ProgramWordCount, shader.Program.size());
        const size_t swizCount = std::min<size_t>(shader.SwizzleWordCount, shader.Swizzles.size());
        uint64_t progId = shader.Program.MutationIdentity();
        if (progId == 0U) progId = HashWords(shader.Program.data(), progCount);
        uint64_t swizId = shader.Swizzles.MutationIdentity();
        if (swizId == 0U) swizId = HashWords(shader.Swizzles.data(), swizCount);
        for (const auto& entry : mProjectionCache) {
            if (entry.ProgramIdentity == progId && entry.SwizzleIdentity == swizId &&
                entry.ProgramWordCount == shader.ProgramWordCount &&
                entry.SwizzleWordCount == shader.SwizzleWordCount &&
                entry.PositionReg == positionReg) {
                return entry.Rows;
            }
        }
        CachedProjection entry;
        entry.ProgramIdentity = progId;
        entry.SwizzleIdentity = swizId;
        entry.ProgramWordCount = static_cast<uint32_t>(shader.ProgramWordCount);
        entry.SwizzleWordCount = static_cast<uint32_t>(shader.SwizzleWordCount);
        entry.PositionReg = positionReg;
        entry.Rows = FindCtrProjectionRows(
            std::span<const uint32_t>(shader.Program.data(), progCount),
            std::span<const uint32_t>(shader.Swizzles.data(), swizCount),
            positionReg);
        if (mProjectionCache.size() >= 64U) {
            mProjectionCache.erase(mProjectionCache.begin());
        }
        mProjectionCache.push_back(entry);
        return mProjectionCache.back().Rows;
    }

    // Measures presented horizontal bounds [outLeft, outRight] in native 0..400
    // upper-screen pixels for a 2D orthographic draw.
    bool MeasureOrthoHorizontalBounds(const std::array<uint32_t, 0x300>& registers,
                                      const Sm3dlPicaShaderState& shader,
                                      const std::array<std::array<float, 4>, 96>& floatUniforms,
                                      const std::array<std::array<float, 4>, 16>& defaultAttrs,
                                      bool indexed,
                                      const Sm3dlPicaRegisterFile* pagedRegisters,
                                      const PositionRegInfo& posInfo,
                                      float& outLeft, float& outRight) {
        if (pagedRegisters != nullptr) {
            DecodeSm3dlPicaDrawState(*pagedRegisters, indexed, mScratchState);
        } else {
            DecodeSm3dlPicaDrawState(registers, indexed, mScratchState);
        }
        const auto& input = mScratchState.VertexInput;
        const uint32_t vertexCount = input.VertexCount;
        if (vertexCount == 0U || vertexCount > 1536U) return false;

        PicaVertexProgramCpuInput cpuIn;
        cpuIn.Program = std::span<const uint32_t>(
            shader.Program.data(),
            std::min<size_t>(shader.ProgramWordCount, shader.Program.size()));
        cpuIn.Swizzles = std::span<const uint32_t>(
            shader.Swizzles.data(),
            std::min<size_t>(shader.SwizzleWordCount, shader.Swizzles.size()));
        cpuIn.FloatUniforms = &floatUniforms;
        cpuIn.IntegerUniforms = &shader.IntegerUniforms;
        cpuIn.BooleanUniforms = &shader.BooleanUniforms;
        cpuIn.EntryPoint = mScratchState.ShaderInterface.VertexMainOffset;
        cpuIn.ProgramIdentity = shader.Program.MutationIdentity();
        cpuIn.SwizzleIdentity = shader.Swizzles.MutationIdentity();

        const uint32_t stride = vertexCount > 48U ? 6U : 1U;
        float minY = 1e9F;
        float maxY = -1e9F;
        uint32_t measured = 0U;

        auto evalVertexIndex = [&](uint32_t vtx) -> bool {
            std::array<std::array<float, 4>, 16> attrs{};
            for (auto& a : attrs) a = {0.0F, 0.0F, 0.0F, 1.0F};
            for (size_t idx = 0U; idx < input.AttributeCount && idx < 12U; ++idx) {
                if (input.Attributes[idx].Default) attrs[idx] = defaultAttrs[idx];
            }
            for (const auto& loader : input.Loaders) {
                if (loader.ComponentCount == 0U || loader.ByteStride == 0U) continue;
                const uint32_t base = loader.PhysicalAddress + loader.ByteStride * vtx;
                const auto view = mMemory.View(base, loader.ByteStride);
                if (!view.has_value() || view->size() != loader.ByteStride) return false;
                const uint8_t* bytes = view->data();
                uint32_t off = 0U;
                for (size_t c = 0U; c < loader.ComponentCount; ++c) {
                    const uint8_t id = loader.Components[c];
                    if (id >= 12U) {
                        off = (off + 3U) & ~3U;
                        off += (static_cast<uint32_t>(id) - 11U) * 4U;
                        continue;
                    }
                    const auto& attr = input.Attributes[id];
                    const uint32_t esz = attr.Format == Sm3dlPicaVertexFormat::Float ? 4U
                                       : (attr.Format == Sm3dlPicaVertexFormat::SignedShort ? 2U : 1U);
                    off = (off + esz - 1U) & ~(esz - 1U);
                    const uint32_t ec = std::min<uint32_t>(attr.ComponentCount, 4U);
                    if (off + ec * esz > loader.ByteStride) return false;
                    for (uint32_t e = 0U; e < ec; ++e) {
                        const uint8_t* p = bytes + off + e * esz;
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
            std::array<std::array<float, 4>, 16> inputs{};
            for (auto& in : inputs) in = {0.0F, 0.0F, 0.0F, 1.0F};
            for (size_t idx = 0U; idx < input.AttributeCount && idx < 16U; ++idx) {
                inputs[mScratchState.ShaderInterface.InputRegisterByAttribute[idx] & 0xFU] = attrs[idx];
            }
            std::array<float, 4> outPos{};
            if (!EvaluatePicaVertexProgramOutputOnCpu(cpuIn, inputs, posInfo.Register, outPos)) {
                return false;
            }
            const float w = outPos[posInfo.Component[3]];
            const float y = outPos[posInfo.Component[1]];
            if (!IsFiniteBits(w) || !IsFiniteBits(y) || std::fabs(w) < 1e-6F) return false;
            const float ndcY = y / w;
            minY = std::min(minY, ndcY);
            maxY = std::max(maxY, ndcY);
            ++measured;
            return true;
        };

        for (uint32_t i = 0U; i < vertexCount; i += stride) {
            uint32_t vtx = input.VertexOffset + i;
            if (indexed) {
                const uint32_t idxBytes = input.IndicesAre16Bit ? 2U : 1U;
                const auto iv = mMemory.View(input.IndexPhysicalAddress + i * idxBytes, idxBytes);
                if (!iv.has_value() || iv->size() != idxBytes) return false;
                if (input.IndicesAre16Bit) {
                    uint16_t raw = 0U;
                    std::memcpy(&raw, iv->data(), 2U);
                    vtx = raw;
                } else {
                    vtx = (*iv)[0];
                }
            }
            if (!evalVertexIndex(vtx)) return false;
        }
        if (measured == 0U) return false;
        outLeft = (1.0F - maxY) * 200.0F;
        outRight = (1.0F - minY) * 200.0F;
        return true;
    }

    void PrepareDraw(const std::array<uint32_t, 0x300>& registers,
                     const Sm3dlPicaShaderState& shader,
                     const std::array<std::array<float, 4>, 96>& floatUniforms,
                     const std::array<std::array<float, 4>, 16>& defaultAttrs,
                     bool indexed,
                     const Sm3dlPicaRegisterFile* pagedRegisters) {
        const uint32_t fbDims = registers[0x11EU];
        const uint32_t fbW = fbDims & 0x7FFU;
        const uint32_t fbH = ((fbDims >> 12U) & 0x3FFU) + 1U;
        const float vpHeight = Float24(registers[0x043U]) * 2.0F;

        // Track lower-screen draws whether into a dedicated 240x320 target or
        // a shared 240x400 target (viewport height <= 322).
        const bool isLowerDraw = (fbW == 240U && fbH == 320U) ||
                                 (fbW == 240U && fbH == 400U && vpHeight > 0.0F && vpHeight <= 322.0F);
        if (isLowerDraw) {
            if ((registers[0x080U] & 0x7U) != 0U) {
                ++mCurrentLowerTexturedDraws;
            }
            if (mWideFactor > 1.0F && fbH == 400U) {
                // Keep lower-screen draws scaled proportionally across the widened
                // shared target so sub-rect display transfers blit exact 4:3.
                mQueue.SetNextDrawWidescreen(1U, 0.0F);
                ++mStats.LowerSharedTargetDraws;
            }
            return;
        }

        if (mWideFactor <= 1.0F || fbW != 240U || fbH != 400U) {
            return;
        }

        const PositionRegInfo posInfo = FindPositionOutput(registers);
        if (!posInfo.Found) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            ++mStats.UnknownProjectionDraws;
            return;
        }
        const CtrProjectionRows& rows = LookupProjectionRows(shader, posInfo.Register);
        if (!rows.Found || static_cast<size_t>(rows.FirstRow) + 3U >= floatUniforms.size()) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            ++mStats.UnknownProjectionDraws;
            return;
        }

        const auto& wRow = floatUniforms[rows.FirstRow + 3U];
        const bool isPerspective =
            (wRow[0] != 0.0F) || (wRow[1] != 0.0F) || (wRow[2] != 0.0F);
        if (isPerspective) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
            mQueue.ScaleNextDrawVertexUniformRow(static_cast<uint8_t>(rows.FirstRow + 1U),
                                                 1.0F / mWideFactor);
            ++mStats.UpperPerspectiveDraws;
            return;
        }

        // 2D orthographic upper-screen draw: full-width fades/wipes stretch
        // edge-to-edge; corner HUD elements anchor to 16:9 sides; dialogue
        // boxes and centered UI keep native 1:1 proportions centered.
        float left = 0.0F;
        float right = 400.0F;
        if (MeasureOrthoHorizontalBounds(registers, shader, floatUniforms, defaultAttrs,
                                         indexed, pagedRegisters, posInfo, left, right)) {
            if (left <= 6.0F && right >= 394.0F) {
                mQueue.SetNextDrawWidescreen(1U, 0.0F);
                ++mStats.UpperOrthoStretchedDraws;
            } else if (right <= 170.0F && left >= -20.0F) {
                // High-Y end of rotated 240x400 target = presented left edge (+1).
                mQueue.SetNextDrawWidescreen(2U, 1.0F);
                ++mStats.UpperOrthoLeftDraws;
            } else if (left >= 230.0F && right <= 420.0F) {
                // Low-Y end of rotated 240x400 target = presented right edge (-1).
                mQueue.SetNextDrawWidescreen(2U, -1.0F);
                ++mStats.UpperOrthoRightDraws;
            } else {
                mQueue.SetNextDrawWidescreen(2U, 0.0F);
                ++mStats.UpperOrthoCenteredDraws;
            }
        } else {
            mQueue.SetNextDrawWidescreen(2U, 0.0F);
            ++mStats.UpperOrthoCenteredDraws;
        }
    }

    Sm3dlNativePicaSubmissionQueue& mQueue;
    const Sm3dlPicaPhysicalMemoryView& mMemory;
    float mWideFactor = 1.0F;
    CtrWidescreenFilterStats mStats{};
    std::vector<CachedProjection> mProjectionCache;
    Sm3dlPicaDecodedDrawState mScratchState{};
    std::array<uint32_t, 0x300> mScratchRegisters{};
    std::array<std::array<float, 4>, 96> mScratchFloatUniforms{};
    uint32_t mCurrentLowerTexturedDraws = 0U;
    std::atomic<uint32_t> mLastLowerTexturedDraws{0U};
    std::atomic<bool> mLowerHasContent{false};
    std::atomic<bool> mSawNonEmptyLowerTransfer{false};
    std::atomic<uint32_t> mEmptyLowerTransferStreak{0U};
};

} // namespace Sm3dlNativeGame
