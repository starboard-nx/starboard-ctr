// Unit tests for the 16:9 widescreen CPU frustum hook (ctr_widescreen_frustum.h)
// and the widescreen filter fast NDC bounds / memoization / decoded-state
// forwarding engine (ctr_widescreen_filter.h).

#define CTR_WIDESCREEN_FILTER_DETAIL_ONLY 1
#include "ctr_widescreen_filter.h"
#include "ctr_widescreen_frustum.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace {

using Sm3dlNativeGame::CtrWidescreenFrustum;

int gFailures = 0;

void Require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++gFailures;
    }
}

struct FakeMemory {
    std::unordered_map<uint32_t, uint32_t> Words;
    bool FailWrites = false;

    bool Read32(uint32_t address, uint32_t* out) const {
        const auto it = Words.find(address);
        if (it == Words.end()) return false;
        *out = it->second;
        return true;
    }

    bool Write32(uint32_t address, uint32_t value) {
        if (FailWrites) return false;
        Words[address] = value;
        return true;
    }

    bool WriteHostBytes(uint32_t address, std::span<const uint8_t> bytes) {
        if (FailWrites || bytes.size() != 4U) return false;
        uint32_t word = 0U;
        std::memcpy(&word, bytes.data(), 4U);
        Words[address] = word;
        return true;
    }
};

struct FakeGuestState {
    std::array<uint32_t, 16> r{};
};

constexpr uint32_t kTopDisplay = 0x15901000U;
constexpr uint32_t kStackTop = 0x10004000U;
constexpr uint32_t kCallerLr = 0x001CF500U;

FakeMemory MakeBuildImage(size_t buildIndex) {
    FakeMemory mem;
    const auto& build = CtrWidescreenFrustum::kKnownBuilds[buildIndex];
    for (const auto& [addr, word] : build.Signature) {
        mem.Words[addr] = word;
    }
    mem.Words[build.VtableSlot] = build.ExecutePc;
    mem.Words[build.FrustumProjVtableSlot3] = build.DoUpdateDeviceMatrixPc;
    mem.Words[build.TopDisplayGlobalPtr] = kTopDisplay;
    mem.Words[kTopDisplay + CtrWidescreenFrustum::kTopDisplayLeftOffset] = std::bit_cast<uint32_t>(0.0F);
    mem.Words[kTopDisplay + CtrWidescreenFrustum::kTopDisplayBottomOffset] = std::bit_cast<uint32_t>(0.0F);
    mem.Words[kTopDisplay + CtrWidescreenFrustum::kTopDisplayRightOffset] = std::bit_cast<uint32_t>(400.0F);
    mem.Words[kTopDisplay + CtrWidescreenFrustum::kTopDisplayTopOffset] = std::bit_cast<uint32_t>(240.0F);
    return mem;
}

// ---------------------------------------------------------------------------
// Synthetic PICA fixtures for CtrWidescreenMeasureDetail unit tests
// ---------------------------------------------------------------------------

namespace WidescreenMeasureTests {

using namespace Sm3dlNativeGame;
using namespace Sm3dlNativeGame::CtrWidescreenMeasureDetail;

struct TestVertexAttributeState {
    uint8_t Format = kVertexFmtSignedByte;
    uint8_t ComponentCount = 1U;
    bool Default = true;
};

struct TestVertexLoaderState {
    uint32_t DataOffset = 0U;
    uint32_t PhysicalAddress = 0U;
    uint8_t ByteStride = 0U;
    uint8_t ComponentCount = 0U;
    std::array<uint8_t, 12> Components{};
};

struct TestVertexInputState {
    uint32_t PhysicalBaseAddress = 0U;
    uint8_t AttributeCount = 0U;
    std::array<TestVertexAttributeState, 16> Attributes{};
    std::array<TestVertexLoaderState, 12> Loaders{};
    bool Indexed = false;
    bool IndicesAre16Bit = false;
    uint32_t IndexPhysicalAddress = 0U;
    uint32_t VertexCount = 0U;
    uint32_t VertexOffset = 0U;
};

struct TestShaderInterfaceState {
    bool GeometryShaderEnabled = false;
    uint16_t VertexMainOffset = 0U;
    uint8_t MaximumInputAttribute = 0U;
    std::array<uint8_t, 16> InputRegisterByAttribute{};
    uint16_t OutputMask = 0U;
};

struct TestDrawState {
    TestVertexInputState VertexInput{};
    TestShaderInterfaceState ShaderInterface{};
    uint32_t Tag = 0U;
};

// Minimal PICA register decoder matching DecodeSm3dlPicaDrawState for vertex
// input and shader interface registers so memo register keys stay consistent.
void DecodeTestDrawState(const std::array<uint32_t, 0x300>& regs, bool indexed,
                         TestDrawState& out) {
    auto& vi = out.VertexInput;
    vi = {};
    vi.PhysicalBaseAddress = ((regs[0x200U] >> 1U) & 0x0FFFFFFFU) * 16U;
    const uint32_t fmtLo = regs[0x201U];
    const uint32_t fmtHi = regs[0x202U];
    vi.AttributeCount = static_cast<uint8_t>(((fmtHi >> 28U) & 0xFU) + 1U);
    const uint32_t defMask = (fmtHi >> 16U) & 0xFFFU;
    for (size_t i = 0U; i < 8U; ++i) {
        const uint32_t d = fmtLo >> (i * 4U);
        vi.Attributes[i].Format = static_cast<uint8_t>(d & 3U);
        vi.Attributes[i].ComponentCount = static_cast<uint8_t>(((d >> 2U) & 3U) + 1U);
        vi.Attributes[i].Default = (defMask & (1U << i)) != 0U;
    }
    for (size_t i = 8U; i < 16U; ++i) {
        const uint32_t d = fmtHi >> ((i - 8U) * 4U);
        vi.Attributes[i].Format = static_cast<uint8_t>(d & 3U);
        vi.Attributes[i].ComponentCount = static_cast<uint8_t>(((d >> 2U) & 3U) + 1U);
        vi.Attributes[i].Default = i >= 12U || (defMask & (1U << i)) != 0U;
    }
    for (size_t l = 0U; l < 12U; ++l) {
        const uint32_t w0 = regs[0x203U + l * 3U + 0U];
        const uint32_t w1 = regs[0x203U + l * 3U + 1U];
        const uint32_t w2 = regs[0x203U + l * 3U + 2U];
        auto& ld = vi.Loaders[l];
        ld.DataOffset = w0 & 0x0FFFFFFFU;
        ld.PhysicalAddress = vi.PhysicalBaseAddress + ld.DataOffset;
        ld.ByteStride = static_cast<uint8_t>((w2 >> 16U) & 0xFFU);
        ld.ComponentCount = static_cast<uint8_t>((w2 >> 28U) & 0xFU);
        for (size_t c = 0U; c < 8U; ++c) {
            ld.Components[c] = static_cast<uint8_t>((w1 >> (c * 4U)) & 0xFU);
        }
        for (size_t c = 0U; c < 4U; ++c) {
            ld.Components[8U + c] = static_cast<uint8_t>((w2 >> (c * 4U)) & 0xFU);
        }
    }
    const uint32_t idxReg = regs[0x227U];
    vi.Indexed = indexed;
    vi.IndicesAre16Bit = (idxReg & 0x80000000U) != 0U;
    vi.IndexPhysicalAddress = vi.PhysicalBaseAddress + (idxReg & 0x0FFFFFFFU);
    vi.VertexCount = regs[0x228U];
    vi.VertexOffset = regs[0x22AU];

    auto& si = out.ShaderInterface;
    si = {};
    si.VertexMainOffset = static_cast<uint16_t>(regs[0x2BAU] & 0xFFFFU);
    si.MaximumInputAttribute = static_cast<uint8_t>(regs[0x2B9U] & 0xFU);
    for (size_t i = 0U; i < 8U; ++i) {
        si.InputRegisterByAttribute[i] = static_cast<uint8_t>((regs[0x2BBU] >> (i * 4U)) & 0xFU);
        si.InputRegisterByAttribute[8U + i] = static_cast<uint8_t>((regs[0x2BCU] >> (i * 4U)) & 0xFU);
    }
    si.OutputMask = static_cast<uint16_t>(regs[0x2BDU] & 0xFFFFU);
}

// Physical memory mock supporting segmented views, per-page write generations,
// global write certificates, alias simulation, and View() call counting.
struct TestPhysicalMemory {
    struct Segment {
        uint32_t Base = 0U;
        std::vector<uint8_t> Bytes;
    };

    static constexpr uint32_t kPageShift = 12U;

    std::vector<Segment> Segments;
    bool NativeMemory = true;
    bool PhysicalAliases = false;
    uint64_t GlobalCert = 1U;
    std::unordered_map<uint32_t, uint64_t> PageGens;
    mutable uint64_t ViewCalls = 0U;

    void AddSegment(uint32_t base, size_t size) {
        Segments.push_back({base, std::vector<uint8_t>(size, 0U)});
    }

    void WriteRaw(uint32_t physAddr, const void* src, size_t size, bool bumpGeneration = true) {
        for (auto& seg : Segments) {
            if (physAddr >= seg.Base &&
                static_cast<uint64_t>(physAddr - seg.Base) + size <= seg.Bytes.size()) {
                std::memcpy(seg.Bytes.data() + (physAddr - seg.Base), src, size);
                if (bumpGeneration) {
                    ++GlobalCert;
                    const uint32_t firstPage = physAddr >> kPageShift;
                    const uint32_t lastPage = (physAddr + static_cast<uint32_t>(size - 1U)) >> kPageShift;
                    for (uint32_t p = firstPage; p <= lastPage; ++p) {
                        PageGens[p] = GlobalCert;
                    }
                }
                return;
            }
        }
        Require(false, "TestPhysicalMemory::WriteRaw out of mapped segments");
    }

    [[nodiscard]] bool HasNativeMemory() const noexcept { return NativeMemory; }
    [[nodiscard]] bool HasPhysicalAliases() const noexcept { return PhysicalAliases; }

    [[nodiscard]] uint64_t GlobalWriteCertificate() const noexcept {
        return (NativeMemory && !PhysicalAliases) ? GlobalCert : 0U;
    }

    [[nodiscard]] uint64_t GlobalWriteCertificateAcquire() const noexcept {
        return (NativeMemory && !PhysicalAliases) ? GlobalCert : 0U;
    }

    [[nodiscard]] std::optional<uint64_t> RangeWriteGeneration(uint32_t physAddr,
                                                               size_t size) const noexcept {
        if (!NativeMemory || PhysicalAliases || size == 0U) return std::nullopt;
        bool found = false;
        for (const auto& seg : Segments) {
            if (physAddr >= seg.Base &&
                static_cast<uint64_t>(physAddr - seg.Base) + size <= seg.Bytes.size()) {
                found = true;
                break;
            }
        }
        if (!found) return std::nullopt;
        const uint32_t firstPage = physAddr >> kPageShift;
        const uint32_t lastPage = (physAddr + static_cast<uint32_t>(size - 1U)) >> kPageShift;
        uint64_t h = 1469598103934665603ULL;
        for (uint32_t p = firstPage; p <= lastPage; ++p) {
            const auto it = PageGens.find(p);
            const uint64_t g = it != PageGens.end() ? it->second : 1ULL;
            h = (h ^ g) * 1099511628211ULL;
        }
        return h | 1ULL;
    }

    [[nodiscard]] std::optional<std::span<const uint8_t>> View(uint32_t physAddr,
                                                               size_t size) const noexcept {
        ++ViewCalls;
        for (const auto& seg : Segments) {
            if (physAddr >= seg.Base &&
                static_cast<uint64_t>(physAddr - seg.Base) + size <= seg.Bytes.size()) {
                return std::span<const uint8_t>(seg.Bytes.data() + (physAddr - seg.Base), size);
            }
        }
        return std::nullopt;
    }
};

// Tiny PICA200 vertex shader assembler for test programs.
namespace PicaAsm {

constexpr uint32_t kAdd = 0x00U;
constexpr uint32_t kDp4 = 0x02U;
constexpr uint32_t kMul = 0x08U;
constexpr uint32_t kMova = 0x12U;
constexpr uint32_t kMov = 0x13U;
constexpr uint32_t kEnd = 0x22U;
constexpr uint32_t kIfu = 0x27U;
constexpr uint32_t kIfc = 0x28U;
constexpr uint32_t kLoop = 0x29U;
constexpr uint32_t kCmp = 0x2EU;

constexpr uint32_t O(uint32_t idx) { return idx; }
constexpr uint32_t V(uint32_t idx) { return idx; }
constexpr uint32_t R(uint32_t idx) { return 0x10U + idx; }
constexpr uint32_t C(uint32_t idx) { return 0x20U + idx; }

constexpr uint32_t Swz(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    return (x << 6U) | (y << 4U) | (z << 2U) | w;
}

constexpr uint32_t kIdSwz = Swz(0U, 1U, 2U, 3U);

constexpr uint32_t Desc(uint32_t mask,
                        uint32_t s0 = kIdSwz, bool neg0 = false,
                        uint32_t s1 = kIdSwz, bool neg1 = false,
                        uint32_t s2 = kIdSwz, bool neg2 = false) {
    return (mask & 0xFU) |
           ((neg0 ? 1U : 0U) << 4U) | ((s0 & 0xFFU) << 5U) |
           ((neg1 ? 1U : 0U) << 13U) | ((s1 & 0xFFU) << 14U) |
           ((neg2 ? 1U : 0U) << 22U) | ((s2 & 0xFFU) << 23U);
}

constexpr uint32_t F1(uint32_t op, uint32_t dst, uint32_t s1, uint32_t s2,
                      uint32_t descId, uint32_t addr = 0U) {
    return (op << 26U) | ((dst & 0x1FU) << 21U) | ((addr & 3U) << 19U) |
           ((s1 & 0x7FU) << 12U) | ((s2 & 0x1FU) << 7U) | (descId & 0x7FU);
}

constexpr uint32_t Cmp(uint32_t cmpX, uint32_t cmpY, uint32_t s1, uint32_t s2,
                       uint32_t descId) {
    return (kCmp << 26U) | ((cmpX & 7U) << 24U) | ((cmpY & 7U) << 21U) |
           ((s1 & 0x7FU) << 12U) | ((s2 & 0x1FU) << 7U) | (descId & 0x7FU);
}

constexpr uint32_t Ifu(uint32_t boolId, uint32_t elsePc, uint32_t elseLen) {
    return (kIfu << 26U) | ((boolId & 0xFU) << 22U) |
           ((elsePc & 0xFFFU) << 10U) | (elseLen & 0xFFU);
}

constexpr uint32_t Ifc(uint32_t condOp, bool refX, bool refY, uint32_t elsePc, uint32_t elseLen) {
    return (kIfc << 26U) | ((refX ? 1U : 0U) << 25U) | ((refY ? 1U : 0U) << 24U) |
           ((condOp & 3U) << 22U) | ((elsePc & 0xFFFU) << 10U) | (elseLen & 0xFFU);
}

constexpr uint32_t Loop(uint32_t intId, uint32_t lastBodyPc) {
    return (kLoop << 26U) | ((intId & 3U) << 22U) | ((lastBodyPc & 0xFFFU) << 10U);
}

constexpr uint32_t End() { return kEnd << 26U; }

} // namespace PicaAsm

// Reference implementation mirroring the original per-vertex
// EvaluatePicaVertexProgramOutputOnCpu loop for bit-exact equivalence checks.
NdcBoundsResult ReferenceMeasureDrawNdcBounds(
    const TestDrawState& state,
    const TestPhysicalMemory& memory,
    const ShaderProgramView& shaderView,
    const std::array<std::array<float, 4>, 16>& defaultAttrs,
    const PositionRegInfo& posInfo) {
    NdcBoundsResult empty{};
    const auto& input = state.VertexInput;
    const uint32_t vertexCount = input.VertexCount;
    if (!posInfo.Found || vertexCount == 0U || vertexCount > kMaxMeasuredVertices) {
        return empty;
    }
    PicaVertexProgramCpuInput cpuIn{};
    cpuIn.Program = shaderView.Program;
    cpuIn.Swizzles = shaderView.Swizzles;
    cpuIn.FloatUniforms = shaderView.FloatUniforms;
    cpuIn.IntegerUniforms = shaderView.IntegerUniforms;
    cpuIn.BooleanUniforms = shaderView.BooleanUniforms;
    cpuIn.EntryPoint = state.ShaderInterface.VertexMainOffset;
    cpuIn.ProgramIdentity = shaderView.ProgramIdentity;
    cpuIn.SwizzleIdentity = shaderView.SwizzleIdentity;

    NdcBoundsResult out{};
    bool any = false;
    float minW = 0.0F;
    float maxW = 0.0F;
    for (uint32_t i = 0U; i < vertexCount; ++i) {
        uint32_t vtx = input.VertexOffset + i;
        if (input.Indexed) {
            const uint32_t idxBytes = input.IndicesAre16Bit ? 2U : 1U;
            const auto iv = memory.View(input.IndexPhysicalAddress + i * idxBytes, idxBytes);
            if (!iv.has_value() || iv->size() != idxBytes) return empty;
            if (input.IndicesAre16Bit) {
                uint16_t raw = 0U;
                std::memcpy(&raw, iv->data(), 2U);
                vtx = raw;
            } else {
                vtx = (*iv)[0];
            }
        }
        std::array<std::array<float, 4>, 16> inputs{};
        if (!FetchVertexSlow(defaultAttrs, state, memory, vtx, inputs)) {
            return empty;
        }
        std::array<float, 4> outPos{};
        if (!EvaluatePicaVertexProgramOutputOnCpu(cpuIn, inputs, posInfo.Register, outPos)) {
            return empty;
        }
        const float w = outPos[posInfo.Component[3]];
        const float x = outPos[posInfo.Component[0]];
        const float y = outPos[posInfo.Component[1]];
        if (!IsFiniteBits(w) || !IsFiniteBits(x) || !IsFiniteBits(y) || !(w > 1.0e-6F)) {
            return empty;
        }
        const float ndcX = x / w;
        const float ndcY = y / w;
        if (!IsFiniteBits(ndcX) || !IsFiniteBits(ndcY)) {
            return empty;
        }
        if (!any) {
            out.MinX = out.MaxX = ndcX;
            out.MinY = out.MaxY = ndcY;
            minW = maxW = w;
            any = true;
        } else {
            out.MinX = std::min(out.MinX, ndcX);
            out.MaxX = std::max(out.MaxX, ndcX);
            out.MinY = std::min(out.MinY, ndcY);
            out.MaxY = std::max(out.MaxY, ndcY);
            minW = std::min(minW, w);
            maxW = std::max(maxW, w);
        }
    }
    out.Valid = any;
    out.ConstantW = any && ((maxW - minW) <= 1.0e-3F * std::max(1.0F, maxW));
    return out;
}

bool BitExactBounds(const NdcBoundsResult& a, const NdcBoundsResult& b) {
    if (a.Valid != b.Valid) return false;
    if (!a.Valid) return true;
#if defined(__FAST_MATH__)
    return std::fabs(a.MinX - b.MinX) <= 1.0e-6F &&
           std::fabs(a.MaxX - b.MaxX) <= 1.0e-6F &&
           std::fabs(a.MinY - b.MinY) <= 1.0e-6F &&
           std::fabs(a.MaxY - b.MaxY) <= 1.0e-6F;
#else
    return std::bit_cast<uint32_t>(a.MinX) == std::bit_cast<uint32_t>(b.MinX) &&
           std::bit_cast<uint32_t>(a.MaxX) == std::bit_cast<uint32_t>(b.MaxX) &&
           std::bit_cast<uint32_t>(a.MinY) == std::bit_cast<uint32_t>(b.MinY) &&
           std::bit_cast<uint32_t>(a.MaxY) == std::bit_cast<uint32_t>(b.MaxY);
#endif
}

void RunFastNdcEquivalenceTests() {
    constexpr uint32_t kPhysBase = 0x20000000U;
    constexpr uint32_t kVtxOff = 0x00001000U;
    constexpr uint32_t kVtxOff2 = 0x00008000U;
    constexpr uint32_t kIdxOff = 0x0000C000U;

    TestPhysicalMemory mem;
    mem.AddSegment(kPhysBase, 0x00020000U);

    // Program 1: standard 4x4 DP4 matrix transform (c86..c89 * v0 -> o0).
    const std::array<uint32_t, 5> dp4Prog{
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(86U), PicaAsm::V(0U), 0U),
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(87U), PicaAsm::V(0U), 1U),
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(88U), PicaAsm::V(0U), 2U),
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(89U), PicaAsm::V(0U), 3U),
        PicaAsm::End(),
    };
    const std::array<uint32_t, 4> dp4Swz{
        PicaAsm::Desc(0x8U),
        PicaAsm::Desc(0x4U),
        PicaAsm::Desc(0x2U),
        PicaAsm::Desc(0x1U),
    };

    std::array<std::array<float, 4>, 96> floats{};
    std::array<std::array<uint8_t, 4>, 4> ints{};
    std::array<bool, 16> bools{};
    std::array<std::array<float, 4>, 16> defaults{};
    for (auto& d : defaults) d = {0.0F, 0.0F, 0.0F, 1.0F};

    PositionRegInfo pos0{};
    pos0.Register = 0U;
    pos0.Component = {0U, 1U, 2U, 3U};
    pos0.Found = true;

    auto makeSingleLoaderRegs = [&](uint32_t vtxCount, uint32_t vtxOffset,
                                    bool indexed, bool idx16, uint32_t idxOff) {
        std::array<uint32_t, 0x300> regs{};
        regs[0x200U] = (kPhysBase / 16U) << 1U;
        regs[0x201U] = 0x0000000FU; // attr 0: 4x float
        regs[0x202U] = 0U;          // 1 attribute
        regs[0x203U] = kVtxOff;
        regs[0x204U] = 0U;          // component 0 = attr 0
        regs[0x205U] = (16U << 16U) | (1U << 28U);
        regs[0x227U] = (idx16 ? 0x80000000U : 0U) | (indexed ? idxOff : 0U);
        regs[0x228U] = vtxCount;
        regs[0x22AU] = vtxOffset;
        regs[0x2BAU] = 0U;
        regs[0x2BBU] = 0U;          // attr 0 -> v0
        regs[0x2BDU] = 1U;
        return regs;
    };

    // 6a. Axis-aligned 2D affine DP4 on a 180-vertex text-strip draw (> 96 verts):
    // must match reference bit-for-bit and run <= 4 shader evals.
    {
        std::vector<float> verts(180U * 4U);
        for (uint32_t q = 0U; q < 30U; ++q) {
            const float x0 = -0.85F + static_cast<float>(q) * 0.05F;
            const float x1 = x0 + 0.04F;
            const float y0 = -0.60F + static_cast<float>(q % 5U) * 0.25F;
            const float y1 = y0 + 0.18F;
            const float quad[6][4] = {
                {x0, y0, 0.25F, 1.0F}, {x1, y0, 0.25F, 1.0F}, {x1, y1, 0.25F, 1.0F},
                {x0, y0, 0.25F, 1.0F}, {x1, y1, 0.25F, 1.0F}, {x0, y1, 0.25F, 1.0F},
            };
            std::memcpy(&verts[q * 24U], quad, sizeof(quad));
        }
        mem.WriteRaw(kPhysBase + kVtxOff, verts.data(), verts.size() * sizeof(float));

        floats[86] = {1.15F, 0.0F, 0.0F, 0.12F};
        floats[87] = {0.0F, -0.92F, 0.0F, -0.08F};
        floats[88] = {0.0F, 0.0F, 1.0F, 0.0F};
        floats[89] = {0.0F, 0.0F, -0.25F, 2.0F}; // stereo perspective w constant at z=0.25!

        const auto regs = makeSingleLoaderRegs(180U, 0U, false, false, 0U);
        TestDrawState st{};
        DecodeTestDrawState(regs, false, st);
        ShaderProgramView sv{dp4Prog, dp4Swz, 101U, 201U, &floats, &ints, &bools};

        const auto ref = ReferenceMeasureDrawNdcBounds(st, mem, sv, defaults, pos0);
        uint32_t evals = 0U;
        const auto fast = MeasureNdcFastUncached(st, mem, sv, defaults, pos0,
                                                 nullptr, nullptr, nullptr, nullptr, &evals);
        Require(ref.Valid && BitExactBounds(ref, fast),
                "2D axis-aligned affine fast path must be bit-exact with reference");
        Require(evals <= 4U, "2D axis-aligned affine shortcut must evaluate <= 4 vertices for 180-vertex draw");
    }

    // 6b. Rotated 2D affine DP4 (w constant, x/y coupled, 48 vertices) including
    // negative constant w: must match reference bit-for-bit with few evals.
    for (const float wScale : {1.5F, -2.25F}) {
        std::vector<float> verts(48U * 4U);
        for (uint32_t i = 0U; i < 48U; ++i) {
            const float a = static_cast<float>(i) * 0.23F;
            verts[i * 4U + 0U] = std::cos(a) * (0.2F + static_cast<float>(i % 7U) * 0.11F);
            verts[i * 4U + 1U] = std::sin(a) * (0.3F + static_cast<float>(i % 5U) * 0.13F);
            verts[i * 4U + 2U] = 0.5F;
            verts[i * 4U + 3U] = 1.0F;
        }
        mem.WriteRaw(kPhysBase + kVtxOff, verts.data(), verts.size() * sizeof(float));

        const float cs = 0.8660254F;
        const float sn = 0.5F;
        floats[86] = {cs, -sn, 0.0F, 0.05F};
        floats[87] = {sn, cs, 0.0F, -0.15F};
        floats[88] = {0.0F, 0.0F, 1.0F, 0.0F};
        floats[89] = {0.0F, 0.0F, 0.0F, wScale};

        const auto regs = makeSingleLoaderRegs(48U, 0U, false, false, 0U);
        TestDrawState st{};
        DecodeTestDrawState(regs, false, st);
        ShaderProgramView sv{dp4Prog, dp4Swz, 102U, 202U, &floats, &ints, &bools};

        const auto ref = ReferenceMeasureDrawNdcBounds(st, mem, sv, defaults, pos0);
        uint32_t evals = 0U;
        const auto fast = MeasureNdcFastUncached(st, mem, sv, defaults, pos0,
                                                 nullptr, nullptr, nullptr, nullptr, &evals);
        if (wScale > 0.0F) {
            Require(ref.Valid && BitExactBounds(ref, fast),
                    "rotated 2D affine fast path must be bit-exact with reference");
            Require(evals <= 16U, "rotated 2D affine shortcut must avoid evaluating all 48 vertices");
        } else {
            Require(!ref.Valid && !fast.Valid,
                    "behind-camera negative constant w must be rejected by both reference and fast path");
        }
    }

    // 6c. Rigid 3D perspective DP4 (varying x, y, z AND varying clip.w, 120 vertices):
    // must match reference bit-for-bit using projective affine shortcut, and reject near-zero w.
    {
        std::vector<float> verts(120U * 4U);
        for (uint32_t i = 0U; i < 120U; ++i) {
            const float t = static_cast<float>(i) * 0.17F;
            verts[i * 4U + 0U] = std::sin(t) * 3.5F + static_cast<float>(i % 9U) * 0.25F;
            verts[i * 4U + 1U] = std::cos(t * 1.3F) * 2.1F - 0.4F;
            verts[i * 4U + 2U] = -2.0F - static_cast<float>(i % 13U) * 0.65F;
            verts[i * 4U + 3U] = 1.0F;
        }
        mem.WriteRaw(kPhysBase + kVtxOff, verts.data(), verts.size() * sizeof(float));

        floats[86] = {1.35F, 0.12F, -0.05F, 0.25F};
        floats[87] = {-0.08F, 1.80F, 0.04F, -0.10F};
        floats[88] = {0.0F, 0.0F, -1.01F, -0.2F};
        floats[89] = {0.03F, -0.02F, -1.0F, 0.5F}; // w varies with x, y, z

        const auto regs = makeSingleLoaderRegs(120U, 0U, false, false, 0U);
        TestDrawState st{};
        DecodeTestDrawState(regs, false, st);
        ShaderProgramView sv{dp4Prog, dp4Swz, 103U, 203U, &floats, &ints, &bools};

        const auto ref = ReferenceMeasureDrawNdcBounds(st, mem, sv, defaults, pos0);
        uint32_t evals = 0U;
        const auto fast = MeasureNdcFastUncached(st, mem, sv, defaults, pos0,
                                                 nullptr, nullptr, nullptr, nullptr, &evals);
        Require(ref.Valid && BitExactBounds(ref, fast),
                "rigid 3D perspective affine fast path must be bit-exact with reference");
        Require(evals <= 18U, "rigid 3D projective affine shortcut must evaluate far fewer than 120 vertices");

        // Inject a near-zero w vertex in the middle of the mesh -> must reject cleanly.
        verts[60U * 4U + 0U] = 0.0F;
        verts[60U * 4U + 1U] = 0.0F;
        verts[60U * 4U + 2U] = 0.5F; // w = -1.0 * 0.5 + 0.5 = 0.0!
        mem.WriteRaw(kPhysBase + kVtxOff, verts.data(), verts.size() * sizeof(float));
        const auto refZeroW = ReferenceMeasureDrawNdcBounds(st, mem, sv, defaults, pos0);
        const auto fastZeroW = MeasureNdcFastUncached(st, mem, sv, defaults, pos0);
        Require(!refZeroW.Valid && !fastZeroW.Valid,
                "rigid 3D mesh with near-zero clip.w vertex must fail matching reference");
    }

    // 6d. Input-driven MOVA sprite shader (canFixedAddrAffine): 4 quad groups x 6 verts.
    // v0.xy = quad corner coordinates, v1.x = uniform slot index for MOVA a0.x.
    // Shader: mova a0.x, v1.x; add o0, v0, c10[a0.x]; end.
    {
        const std::array<uint32_t, 3> movaProg{
            PicaAsm::F1(PicaAsm::kMova, 0U, PicaAsm::V(1U), 0U, 0U),
            PicaAsm::F1(PicaAsm::kAdd, PicaAsm::O(0U), PicaAsm::C(10U), PicaAsm::V(0U), 1U, 1U),
            PicaAsm::End(),
        };
        const std::array<uint32_t, 2> movaSwz{
            PicaAsm::Desc(0x8U),
            PicaAsm::Desc(0xFU),
        };
        floats[10] = {-0.40F, -0.30F, 0.0F, 0.0F};
        floats[11] = {0.10F, -0.20F, 0.0F, 0.0F};
        floats[12] = {-0.25F, 0.35F, 0.0F, 0.0F};
        floats[13] = {0.45F, 0.25F, 0.0F, 0.0F};

        struct MovaVtx {
            float x, y, z, w;
            float idx;
        };
        std::vector<MovaVtx> verts(24U);
        for (uint32_t g = 0U; g < 4U; ++g) {
            const float x0 = -0.10F - 0.02F * static_cast<float>(g);
            const float x1 = 0.12F + 0.03F * static_cast<float>(g);
            const float y0 = -0.08F;
            const float y1 = 0.09F + 0.01F * static_cast<float>(g);
            const float gi = static_cast<float>(g);
            const MovaVtx q[6] = {
                {x0, y0, 0.0F, 1.0F, gi}, {x1, y0, 0.0F, 1.0F, gi}, {x1, y1, 0.0F, 1.0F, gi},
                {x0, y0, 0.0F, 1.0F, gi}, {x1, y1, 0.0F, 1.0F, gi}, {x0, y1, 0.0F, 1.0F, gi},
            };
            std::memcpy(&verts[g * 6U], q, sizeof(q));
        }
        mem.WriteRaw(kPhysBase + kVtxOff, verts.data(), verts.size() * sizeof(MovaVtx));

        std::array<uint32_t, 0x300> regs{};
        regs[0x200U] = (kPhysBase / 16U) << 1U;
        // attr 0: 4x float (0xF), attr 1: 1x float (0x3) -> 0x3F
        regs[0x201U] = 0x0000003FU;
        regs[0x202U] = 1U << 28U; // 2 attributes
        regs[0x203U] = kVtxOff;
        regs[0x204U] = 0x00000010U; // comp 0 = attr 0, comp 1 = attr 1
        regs[0x205U] = (20U << 16U) | (2U << 28U);
        regs[0x228U] = 24U;
        regs[0x2BBU] = 0x00000010U; // attr 0 -> v0, attr 1 -> v1
        regs[0x2BDU] = 1U;

        TestDrawState st{};
        DecodeTestDrawState(regs, false, st);
        ShaderProgramView sv{movaProg, movaSwz, 104U, 204U, &floats, &ints, &bools};

        const auto ref = ReferenceMeasureDrawNdcBounds(st, mem, sv, defaults, pos0);
        uint32_t evals = 0U;
        const auto fast = MeasureNdcFastUncached(st, mem, sv, defaults, pos0,
                                                 nullptr, nullptr, nullptr, nullptr, &evals);
        Require(ref.Valid && BitExactBounds(ref, fast),
                "grouped MOVA affine fast path must be bit-exact with reference");
        Require(evals <= 12U, "grouped MOVA affine shortcut must evaluate <= 12 of 24 vertices");
    }

    // 6e. General non-affine shader (quadratic MUL + dynamic CMP/IFC branch) with
    // repeated shared vertices: must match reference bit-for-bit and deduplicate.
    {
        // r0 = v0 * v0; cmp r0.x > c0.x; ifc (x==true) { add o0, r0, c1 } else { mov o0, v0 }; end
        const std::array<uint32_t, 6> nonAffProg{
            PicaAsm::F1(PicaAsm::kMul, PicaAsm::R(0U), PicaAsm::V(0U), PicaAsm::V(0U), 0U),
            PicaAsm::Cmp(4U, 4U, PicaAsm::R(0U), PicaAsm::C(0U), 0U),
            PicaAsm::Ifc(2U, true, false, 4U, 1U),
            PicaAsm::F1(PicaAsm::kAdd, PicaAsm::O(0U), PicaAsm::C(1U), PicaAsm::R(0U), 0U),
            PicaAsm::F1(PicaAsm::kMov, PicaAsm::O(0U), PicaAsm::V(0U), 0U, 0U),
            PicaAsm::End(),
        };
        const std::array<uint32_t, 1> nonAffSwz{PicaAsm::Desc(0xFU)};
        floats[0] = {0.20F, 0.20F, 0.0F, 0.0F};
        floats[1] = {0.15F, -0.25F, 0.0F, 1.0F};

        // 4 unique vertices repeated 6 times = 24 vertices.
        const std::array<std::array<float, 4>, 4> baseVerts{{
            {-0.7F, -0.3F, 0.0F, 1.0F},
            {0.2F, 0.5F, 0.0F, 1.0F},
            {0.6F, -0.8F, 0.0F, 1.0F},
            {-0.1F, 0.4F, 0.0F, 1.0F},
        }};
        std::vector<std::array<float, 4>> verts(24U);
        for (uint32_t i = 0U; i < 24U; ++i) {
            verts[i] = baseVerts[i & 3U];
        }
        mem.WriteRaw(kPhysBase + kVtxOff, verts.data(), verts.size() * sizeof(verts[0]));

        const auto regs = makeSingleLoaderRegs(24U, 0U, false, false, 0U);
        TestDrawState st{};
        DecodeTestDrawState(regs, false, st);
        ShaderProgramView sv{nonAffProg, nonAffSwz, 105U, 205U, &floats, &ints, &bools};

        const auto ref = ReferenceMeasureDrawNdcBounds(st, mem, sv, defaults, pos0);
        uint32_t evals = 0U;
        const auto fast = MeasureNdcFastUncached(st, mem, sv, defaults, pos0,
                                                 nullptr, nullptr, nullptr, nullptr, &evals);
        Require(ref.Valid && BitExactBounds(ref, fast),
                "general non-affine session path must be bit-exact with reference");
        Require(evals == 4U, "live-register deduplication must evaluate only 4 unique vertices");
    }

    // 6f. Multi-loader + mixed formats (Float, SignedShort, UnsignedByte, SignedByte)
    // + padding component (>= 12) + DefaultAttribute + indexed (8-bit and 16-bit) +
    // non-indexed with non-zero VertexOffset + swizzled output o1.zwxy.
    {
        // o1 = (v0 + v1) + v2 + v3 (where v0=float2 from loader0, v1=s16x2 from loader0
        // after 4-byte padding, v2=u8+s8 from loader1, v3=default attribute).
        const std::array<uint32_t, 5> multiProg{
            PicaAsm::F1(PicaAsm::kAdd, PicaAsm::R(0U), PicaAsm::V(0U), PicaAsm::V(1U), 0U),
            PicaAsm::F1(PicaAsm::kAdd, PicaAsm::R(1U), PicaAsm::V(2U), PicaAsm::V(3U), 0U),
            PicaAsm::F1(PicaAsm::kAdd, PicaAsm::R(2U), PicaAsm::R(0U), PicaAsm::R(1U), 0U),
            PicaAsm::F1(PicaAsm::kMov, PicaAsm::O(1U), PicaAsm::R(2U), 0U, 0U),
            PicaAsm::End(),
        };
        const std::array<uint32_t, 1> multiSwz{PicaAsm::Desc(0xFU)};

        struct Loader0Vtx {
            float fx, fy;
            uint32_t pad4;
            int16_t sx, sy;
        };
        static_assert(sizeof(Loader0Vtx) == 16U);
        struct Loader1Vtx {
            uint8_t ux, uy;
            int8_t bx, by;
        };
        static_assert(sizeof(Loader1Vtx) == 4U);

        std::array<Loader0Vtx, 16> l0{};
        std::array<Loader1Vtx, 16> l1{};
        for (size_t i = 0U; i < 16U; ++i) {
            l0[i] = {static_cast<float>(i) * 0.25F - 1.5F,
                     static_cast<float>(15U - i) * 0.125F,
                     0xDEADBEEFU,
                     static_cast<int16_t>(-40 + static_cast<int>(i) * 7),
                     static_cast<int16_t>(120 - static_cast<int>(i) * 9)};
            l1[i] = {static_cast<uint8_t>(i * 3U),
                     static_cast<uint8_t>(20U + i),
                     static_cast<int8_t>(-8 + static_cast<int>(i)),
                     static_cast<int8_t>(5 - static_cast<int>(i / 2U))};
        }
        mem.WriteRaw(kPhysBase + kVtxOff, l0.data(), sizeof(l0));
        mem.WriteRaw(kPhysBase + kVtxOff2, l1.data(), sizeof(l1));

        const std::array<uint8_t, 12> idx8{15U, 2U, 9U, 0U, 11U, 4U, 15U, 7U, 3U, 12U, 1U, 6U};
        const std::array<uint16_t, 12> idx16{14U, 1U, 10U, 3U, 12U, 5U, 14U, 8U, 2U, 13U, 0U, 7U};
        mem.WriteRaw(kPhysBase + kIdxOff, idx8.data(), sizeof(idx8));
        mem.WriteRaw(kPhysBase + kIdxOff + 0x100U, idx16.data(), sizeof(idx16));

        defaults[3] = {0.5F, -0.25F, 2.0F, 4.0F};

        // Attributes:
        // attr 0: 2x Float        -> ((1<<2)|3) = 0x7
        // attr 1: 2x SignedShort  -> ((1<<2)|2) = 0x6
        // attr 2: 2x UnsignedByte -> ((1<<2)|1) = 0x5
        // attr 3: 4x Float (Def)  -> ((3<<2)|3) = 0xF, default bit 3 set
        // attr 4: 2x SignedByte   -> ((1<<2)|0) = 0x4
        // Map: attr0->v0, attr1->v1, attr2->v2, attr3->v3, attr4->v4 (unused by shader).
        PositionRegInfo posSwz{};
        posSwz.Register = 1U;
        posSwz.Component = {1U, 0U, 2U, 3U}; // swapped x/y semantics
        posSwz.Found = true;

        auto makeMultiRegs = [&](bool indexed, bool idx16, uint32_t vtxCount, uint32_t vtxOff) {
            std::array<uint32_t, 0x300> regs{};
            regs[0x200U] = (kPhysBase / 16U) << 1U;
            regs[0x201U] = 0x0004F567U;
            regs[0x202U] = (4U << 28U) | ((1U << 3U) << 16U); // 5 attrs, attr 3 default
            // Loader 0: [attr 0, pad4 (id=12 -> 0xC), attr 1], stride 16, 3 comps
            regs[0x203U] = kVtxOff;
            regs[0x204U] = 0x000001C0U;
            regs[0x205U] = (16U << 16U) | (3U << 28U);
            // Loader 1: [attr 2, attr 4], stride 4, 2 comps
            regs[0x206U] = kVtxOff2;
            regs[0x207U] = 0x00000042U;
            regs[0x208U] = (4U << 16U) | (2U << 28U);
            regs[0x227U] = (idx16 ? 0x80000000U : 0U) |
                           (indexed ? (idx16 ? (kIdxOff + 0x100U) : kIdxOff) : 0U);
            regs[0x228U] = vtxCount;
            regs[0x22AU] = vtxOff;
            regs[0x2BBU] = 0x00043210U;
            regs[0x2BDU] = 2U; // output reg 1
            return regs;
        };

        ShaderProgramView sv{multiProg, multiSwz, 106U, 206U, &floats, &ints, &bools};
        for (int mode = 0; mode < 3; ++mode) {
            const bool indexed = (mode != 0);
            const bool idx16 = (mode == 2);
            const uint32_t vtxCount = indexed ? 12U : 10U;
            const uint32_t vtxOff = indexed ? 0U : 4U;
            const auto regs = makeMultiRegs(indexed, idx16, vtxCount, vtxOff);
            TestDrawState st{};
            DecodeTestDrawState(regs, indexed, st);
            const auto ref = ReferenceMeasureDrawNdcBounds(st, mem, sv, defaults, posSwz);
            const auto fast = MeasureNdcFastUncached(st, mem, sv, defaults, posSwz);
            Require(ref.Valid && BitExactBounds(ref, fast),
                    "multi-loader / mixed-format / indexed / offset fast path must be bit-exact");
        }
    }

    // 6g. Segment-boundary fallback (batch View fails across disjoint segments),
    // duplicate input register fallback (FastLayout == false), and NaN/invalid layout.
    {
        TestPhysicalMemory splitMem;
        // Two disjoint 4 KiB segments separated by a 4 KiB unmapped gap:
        // vertices 0..1 live in segment 0, vertices 1000..1001 live in segment 1.
        // Indexed draw referencing {0, 1, 1000, 1001} cannot batch-map [0..1001]
        // in one contiguous span, forcing clean per-vertex View fallback.
        splitMem.AddSegment(kPhysBase, 0x1000U);
        splitMem.AddSegment(kPhysBase + 1000U * 16U, 0x1000U);
        // Split index buffer across two 2-byte segments (4 bytes total for 2x16-bit).
        constexpr uint32_t kSplitIdxBase = kPhysBase + 0x80000U;
        splitMem.AddSegment(kSplitIdxBase, 2U);
        splitMem.AddSegment(kSplitIdxBase + 2U, 2U);

        const float vLow[2][4] = {{-0.5F, -0.25F, 0.0F, 1.0F}, {0.25F, 0.5F, 0.0F, 1.0F}};
        const float vHigh[2][4] = {{0.8F, -0.75F, 0.0F, 1.0F}, {-0.9F, 0.6F, 0.0F, 1.0F}};
        splitMem.WriteRaw(kPhysBase, vLow, sizeof(vLow));
        splitMem.WriteRaw(kPhysBase + 1000U * 16U, vHigh, sizeof(vHigh));
        const uint16_t i0 = 0U;
        const uint16_t i1 = 1001U;
        splitMem.WriteRaw(kSplitIdxBase, &i0, 2U);
        splitMem.WriteRaw(kSplitIdxBase + 2U, &i1, 2U);

        floats[86] = {1.0F, 0.0F, 0.0F, 0.0F};
        floats[87] = {0.0F, 1.0F, 0.0F, 0.0F};
        floats[88] = {0.0F, 0.0F, 1.0F, 0.0F};
        floats[89] = {0.0F, 0.0F, 0.0F, 1.0F};

        std::array<uint32_t, 0x300> regs{};
        regs[0x200U] = (kPhysBase / 16U) << 1U;
        regs[0x201U] = 0x0000000FU;
        regs[0x202U] = 0U;
        regs[0x203U] = 0U;
        regs[0x204U] = 0U;
        regs[0x205U] = (16U << 16U) | (1U << 28U);
        regs[0x227U] = 0x80000000U | (kSplitIdxBase - kPhysBase);
        regs[0x228U] = 2U;
        regs[0x2BBU] = 0U;
        regs[0x2BDU] = 1U;
        TestDrawState st{};
        DecodeTestDrawState(regs, true, st);
        ShaderProgramView sv{dp4Prog, dp4Swz, 107U, 207U, &floats, &ints, &bools};
        const auto ref = ReferenceMeasureDrawNdcBounds(st, splitMem, sv, defaults, pos0);
        const auto fast = MeasureNdcFastUncached(st, splitMem, sv, defaults, pos0);
        Require(ref.Valid && BitExactBounds(ref, fast),
                "segment-boundary index + vertex span fallback must be bit-exact");

        // Duplicate input register mapping (attr 0 and attr 1 both map to v0 -> attr 1 wins).
        std::array<uint32_t, 0x300> dupRegs = makeSingleLoaderRegs(4U, 0U, false, false, 0U);
        dupRegs[0x201U] = 0x000000FFU; // attr0=4f, attr1=4f
        dupRegs[0x202U] = (1U << 28U) | ((1U << 1U) << 16U); // 2 attrs, attr 1 default
        dupRegs[0x2BBU] = 0x00000000U; // both attr 0 and attr 1 -> v0!
        defaults[1] = {0.33F, -0.44F, 0.0F, 1.0F};
        TestDrawState dupSt{};
        DecodeTestDrawState(dupRegs, false, dupSt);
        const auto refDup = ReferenceMeasureDrawNdcBounds(dupSt, mem, sv, defaults, pos0);
        const auto fastDup = MeasureNdcFastUncached(dupSt, mem, sv, defaults, pos0);
        Require(refDup.Valid && BitExactBounds(refDup, fastDup),
                "duplicate input register mapping fallback must be bit-exact");

        // NaN vertex coordinate -> must fail matching reference.
        const float nanQuad[4][4] = {
            {-0.5F, -0.5F, 0.0F, 1.0F},
            {std::bit_cast<float>(0x7FC00000U), 0.5F, 0.0F, 1.0F},
            {0.5F, 0.5F, 0.0F, 1.0F},
            {0.5F, -0.5F, 0.0F, 1.0F},
        };
        mem.WriteRaw(kPhysBase + kVtxOff, nanQuad, sizeof(nanQuad));
        const auto nanRegs = makeSingleLoaderRegs(4U, 0U, false, false, 0U);
        TestDrawState nanSt{};
        DecodeTestDrawState(nanRegs, false, nanSt);
        const auto refNan = ReferenceMeasureDrawNdcBounds(nanSt, mem, sv, defaults, pos0);
        const auto fastNan = MeasureNdcFastUncached(nanSt, mem, sv, defaults, pos0);
        Require(!refNan.Valid && !fastNan.Valid, "NaN vertex must fail matching reference");

        // Attribute overflowing loader ByteStride -> must fail cleanly.
        auto badStrideRegs = makeSingleLoaderRegs(4U, 0U, false, false, 0U);
        badStrideRegs[0x205U] = (8U << 16U) | (1U << 28U); // stride 8 < 4 floats (16 bytes)
        TestDrawState badSt{};
        DecodeTestDrawState(badStrideRegs, false, badSt);
        const auto refBad = ReferenceMeasureDrawNdcBounds(badSt, mem, sv, defaults, pos0);
        const auto fastBad = MeasureNdcFastUncached(badSt, mem, sv, defaults, pos0);
        Require(!refBad.Valid && !fastBad.Valid, "attribute exceeding ByteStride must fail");
    }
}

void RunMemoCacheAndInvalidationTests() {
    constexpr uint32_t kPhysBase = 0x20000000U;
    constexpr uint32_t kVtxOff = 0x00002000U;
    constexpr uint32_t kIdxOff = 0x00006000U;

    // Program with IFU (b0), LOOP (i0), and DP4 (c86..c89):
    //   if (b0) { r1 = dp4(c86..c89, v0); } else { r1 = dp4(c80..c83, v0); }
    //   loop (i0) { r1.x = r1.x + c12.x; }
    //   o0 = r1;
    //   end
    const std::array<uint32_t, 13> prog{
        PicaAsm::Ifu(0U, 5U, 4U),                                                          // 0
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::R(1U), PicaAsm::C(86U), PicaAsm::V(0U), 0U),   // 1
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::R(1U), PicaAsm::C(87U), PicaAsm::V(0U), 1U),   // 2
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::R(1U), PicaAsm::C(88U), PicaAsm::V(0U), 2U),   // 3
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::R(1U), PicaAsm::C(89U), PicaAsm::V(0U), 3U),   // 4
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::R(1U), PicaAsm::C(80U), PicaAsm::V(0U), 0U),   // 5
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::R(1U), PicaAsm::C(81U), PicaAsm::V(0U), 1U),   // 6
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::R(1U), PicaAsm::C(82U), PicaAsm::V(0U), 2U),   // 7
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::R(1U), PicaAsm::C(83U), PicaAsm::V(0U), 3U),   // 8
        PicaAsm::Loop(0U, 10U),                                                            // 9
        PicaAsm::F1(PicaAsm::kAdd, PicaAsm::R(1U), PicaAsm::C(12U), PicaAsm::R(1U), 5U),   // 10 (x only)
        PicaAsm::F1(PicaAsm::kMov, PicaAsm::O(0U), PicaAsm::R(1U), 0U, 4U),                // 11
        PicaAsm::End(),                                                                    // 12
    };
    const std::array<uint32_t, 6> swz{
        PicaAsm::Desc(0x8U),
        PicaAsm::Desc(0x4U),
        PicaAsm::Desc(0x2U),
        PicaAsm::Desc(0x1U),
        PicaAsm::Desc(0xFU),
        PicaAsm::Desc(0x8U),
    };

    std::array<std::array<float, 4>, 96> floats{};
    floats[86] = {1.0F, 0.0F, 0.0F, 0.0F};
    floats[87] = {0.0F, 1.0F, 0.0F, 0.0F};
    floats[88] = {0.0F, 0.0F, 1.0F, 0.0F};
    floats[89] = {0.0F, 0.0F, 0.0F, 1.0F};
    floats[80] = {0.5F, 0.0F, 0.0F, 0.1F};
    floats[81] = {0.0F, 0.5F, 0.0F, -0.1F};
    floats[82] = {0.0F, 0.0F, 1.0F, 0.0F};
    floats[83] = {0.0F, 0.0F, 0.0F, 1.0F};
    floats[12] = {0.05F, 0.0F, 0.0F, 0.0F};
    floats[42] = {99.0F, 99.0F, 99.0F, 99.0F}; // unread uniform

    std::array<std::array<uint8_t, 4>, 4> ints{};
    ints[0] = {0U, 0U, 1U, 0U}; // 1 loop iteration
    std::array<bool, 16> bools{};
    bools[0] = true;
    std::array<std::array<float, 4>, 16> defaults{};
    for (auto& d : defaults) d = {0.0F, 0.0F, 0.0F, 1.0F};

    PositionRegInfo pos0{};
    pos0.Register = 0U;
    pos0.Component = {0U, 1U, 2U, 3U};
    pos0.Found = true;

    TestPhysicalMemory mem;
    mem.AddSegment(kPhysBase, 0x00010000U);

    const float quadA[6][4] = {
        {-0.4F, -0.3F, 0.0F, 1.0F}, {0.2F, -0.3F, 0.0F, 1.0F}, {0.2F, 0.5F, 0.0F, 1.0F},
        {-0.4F, -0.3F, 0.0F, 1.0F}, {0.2F, 0.5F, 0.0F, 1.0F}, {-0.4F, 0.5F, 0.0F, 1.0F},
    };
    const uint16_t indicesA[6] = {0U, 1U, 2U, 3U, 4U, 5U};
    mem.WriteRaw(kPhysBase + kVtxOff, quadA, sizeof(quadA));
    mem.WriteRaw(kPhysBase + kIdxOff, indicesA, sizeof(indicesA));

    std::array<uint32_t, 0x300> regs{};
    regs[0x200U] = (kPhysBase / 16U) << 1U;
    regs[0x201U] = 0x0000000FU;
    regs[0x202U] = 0U;
    regs[0x203U] = kVtxOff;
    regs[0x204U] = 0U;
    regs[0x205U] = (16U << 16U) | (1U << 28U);
    regs[0x227U] = 0x80000000U | kIdxOff;
    regs[0x228U] = 6U;
    regs[0x2BBU] = 0U;
    regs[0x2BDU] = 1U;

    TestDrawState st{};
    DecodeTestDrawState(regs, true, st);
    ShaderProgramView sv{prog, swz, 301U, 401U, &floats, &ints, &bools};

    NdcBoundsMemoCache cache;
    uint32_t evals = 0U;
    const auto b0 = cache.Measure(regs, st, mem, sv, defaults, pos0, 1U, &evals);
    const auto ref0 = ReferenceMeasureDrawNdcBounds(st, mem, sv, defaults, pos0);
    Require(b0.Valid && BitExactBounds(b0, ref0), "memo initial miss matches reference");
    Require(cache.Stats().Misses == 1U && cache.Stats().Hits == 0U && evals > 0U,
            "first draw must miss memo and evaluate");

    // Identical draw -> zero-gather version hit (0 evals, 0 memory.View calls!).
    evals = 0U;
    const uint64_t viewsBeforeHit = mem.ViewCalls;
    const auto b1 = cache.Measure(regs, st, mem, sv, defaults, pos0, 2U, &evals);
    Require(BitExactBounds(b1, ref0) && cache.Stats().VersionHits == 1U &&
                evals == 0U && mem.ViewCalls == viewsBeforeHit,
            "identical draw must hit zero-gather version cache with 0 memory views and 0 evals");

    // Mutate UNREAD float uniform (c42) -> must still hit!
    floats[42] = {-1234.0F, 5678.0F, 0.0F, 0.0F};
    evals = 0U;
    const auto bUnread = cache.Measure(regs, st, mem, sv, defaults, pos0, 3U, &evals);
    Require(BitExactBounds(bUnread, ref0) && cache.Stats().VersionHits == 2U && evals == 0U,
            "modifying unread float uniform must stay a version cache hit");

    // Mutate vertex bytes at the SAME physical address -> MUST invalidate & return updated bounds!
    const float quadB[6][4] = {
        {-0.8F, -0.7F, 0.0F, 1.0F}, {0.9F, -0.7F, 0.0F, 1.0F}, {0.9F, 0.85F, 0.0F, 1.0F},
        {-0.8F, -0.7F, 0.0F, 1.0F}, {0.9F, 0.85F, 0.0F, 1.0F}, {-0.8F, 0.85F, 0.0F, 1.0F},
    };
    mem.WriteRaw(kPhysBase + kVtxOff, quadB, sizeof(quadB));
    const auto refB = ReferenceMeasureDrawNdcBounds(st, mem, sv, defaults, pos0);
    const auto bVtxMut = cache.Measure(regs, st, mem, sv, defaults, pos0, 4U, &evals);
    Require(bVtxMut.Valid && BitExactBounds(bVtxMut, refB) && !BitExactBounds(bVtxMut, ref0),
            "mutating vertex bytes at same address must invalidate cache and update bounds");

    // Rewrite IDENTICAL bytes at same address (bumps page write gen without changing content):
    // Layer 1 misses, Layer 2 gets a content hit with 0 evals and refreshes version cert.
    mem.WriteRaw(kPhysBase + kVtxOff, quadB, sizeof(quadB));
    evals = 0U;
    const uint64_t contentHitsBefore = cache.Stats().ContentHits;
    const auto bRewrite = cache.Measure(regs, st, mem, sv, defaults, pos0, 5U, &evals);
    Require(BitExactBounds(bRewrite, refB) &&
                cache.Stats().ContentHits == contentHitsBefore + 1U && evals == 0U,
            "same-byte rewrite must take content hit with 0 shader evals");
    // Next draw must take zero-gather version hit again!
    const uint64_t verHitsBefore = cache.Stats().VersionHits;
    const uint64_t viewsBeforeRefresh = mem.ViewCalls;
    const auto bRefreshed = cache.Measure(regs, st, mem, sv, defaults, pos0, 6U, &evals);
    Require(BitExactBounds(bRefreshed, refB) &&
                cache.Stats().VersionHits == verHitsBefore + 1U &&
                mem.ViewCalls == viewsBeforeRefresh,
            "content hit must refresh version certificate for subsequent zero-gather hits");

    // Mutate index buffer at SAME address -> MUST invalidate & return updated bounds!
    const uint16_t indicesSub[6] = {0U, 0U, 0U, 0U, 0U, 0U};
    mem.WriteRaw(kPhysBase + kIdxOff, indicesSub, sizeof(indicesSub));
    const auto refIdxMut = ReferenceMeasureDrawNdcBounds(st, mem, sv, defaults, pos0);
    const auto bIdxMut = cache.Measure(regs, st, mem, sv, defaults, pos0, 7U, &evals);
    Require(bIdxMut.Valid && BitExactBounds(bIdxMut, refIdxMut) && !BitExactBounds(bIdxMut, refB),
            "mutating index bytes at same address must invalidate cache and update bounds");
    mem.WriteRaw(kPhysBase + kIdxOff, indicesA, sizeof(indicesA));

    // Mutate READ float uniform (c86) -> MUST miss & update bounds!
    floats[86][0] = 0.5F;
    const auto refFloatMut = ReferenceMeasureDrawNdcBounds(st, mem, sv, defaults, pos0);
    const auto bFloatMut = cache.Measure(regs, st, mem, sv, defaults, pos0, 8U, &evals);
    Require(bFloatMut.Valid && BitExactBounds(bFloatMut, refFloatMut),
            "mutating read float uniform must update NDC bounds");

    // Mutate boolean uniform (b0 = false switches to c80..c83) -> MUST miss & update bounds!
    bools[0] = false;
    const auto refBoolMut = ReferenceMeasureDrawNdcBounds(st, mem, sv, defaults, pos0);
    const auto bBoolMut = cache.Measure(regs, st, mem, sv, defaults, pos0, 9U, &evals);
    Require(bBoolMut.Valid && BitExactBounds(bBoolMut, refBoolMut) &&
                !BitExactBounds(bBoolMut, refFloatMut),
            "mutating boolean uniform must update NDC bounds");

    // Mutate integer uniform (loop runs 4 iterations instead of 1) -> MUST miss & update bounds!
    ints[0] = {3U, 0U, 1U, 0U};
    const auto refIntMut = ReferenceMeasureDrawNdcBounds(st, mem, sv, defaults, pos0);
    const auto bIntMut = cache.Measure(regs, st, mem, sv, defaults, pos0, 10U, &evals);
    Require(bIntMut.Valid && BitExactBounds(bIntMut, refIntMut) &&
                !BitExactBounds(bIntMut, refBoolMut),
            "mutating integer uniform must update NDC bounds");

    // Mutate shader program with Identity == 0 (word-compared content fallback) -> MUST update!
    std::array<uint32_t, 5> progNoIdA{
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(86U), PicaAsm::V(0U), 0U),
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(87U), PicaAsm::V(0U), 1U),
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(88U), PicaAsm::V(0U), 2U),
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(89U), PicaAsm::V(0U), 3U),
        PicaAsm::End(),
    };
    std::array<uint32_t, 5> progNoIdB{
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(80U), PicaAsm::V(0U), 0U),
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(81U), PicaAsm::V(0U), 1U),
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(82U), PicaAsm::V(0U), 2U),
        PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(83U), PicaAsm::V(0U), 3U),
        PicaAsm::End(),
    };
    ShaderProgramView svNoIdA{progNoIdA, swz, 0U, 0U, &floats, &ints, &bools};
    ShaderProgramView svNoIdB{progNoIdB, swz, 0U, 0U, &floats, &ints, &bools};
    const auto bNoIdA = cache.Measure(regs, st, mem, svNoIdA, defaults, pos0, 11U, &evals);
    const auto refNoIdA = ReferenceMeasureDrawNdcBounds(st, mem, svNoIdA, defaults, pos0);
    Require(BitExactBounds(bNoIdA, refNoIdA), "identity-0 program A must match reference");
    evals = 0U;
    const auto bNoIdA2 = cache.Measure(regs, st, mem, svNoIdA, defaults, pos0, 12U, &evals);
    Require(BitExactBounds(bNoIdA2, refNoIdA) && evals == 0U,
            "identity-0 repeated draw must content-hit");
    const auto bNoIdB = cache.Measure(regs, st, mem, svNoIdB, defaults, pos0, 13U, &evals);
    const auto refNoIdB = ReferenceMeasureDrawNdcBounds(st, mem, svNoIdB, defaults, pos0);
    Require(BitExactBounds(bNoIdB, refNoIdB) && !BitExactBounds(bNoIdB, refNoIdA),
            "identity-0 modified program words must not collide with cached program");

    // Large draw (> 64 vertices = 120 vertices): version-only caching + write invalidation!
    {
        std::vector<float> bigVerts(120U * 4U);
        for (uint32_t i = 0U; i < 120U; ++i) {
            bigVerts[i * 4U + 0U] = -0.5F + static_cast<float>(i) * 0.008F;
            bigVerts[i * 4U + 1U] = -0.4F + static_cast<float>(i % 10U) * 0.08F;
            bigVerts[i * 4U + 2U] = 0.0F;
            bigVerts[i * 4U + 3U] = 1.0F;
        }
        mem.WriteRaw(kPhysBase + kVtxOff, bigVerts.data(), bigVerts.size() * sizeof(float));
        auto bigRegs = regs;
        bigRegs[0x228U] = 120U;
        TestDrawState bigSt{};
        DecodeTestDrawState(bigRegs, false, bigSt);

        const auto refBig1 = ReferenceMeasureDrawNdcBounds(bigSt, mem, sv, defaults, pos0);
        const auto resBig1 = cache.Measure(bigRegs, bigSt, mem, sv, defaults, pos0, 14U, &evals);
        Require(BitExactBounds(resBig1, refBig1), "large draw first measure matches reference");

        evals = 0U;
        const uint64_t bigViewsBefore = mem.ViewCalls;
        const uint64_t bigVerBefore = cache.Stats().VersionHits;
        const auto resBig2 = cache.Measure(bigRegs, bigSt, mem, sv, defaults, pos0, 15U, &evals);
        Require(BitExactBounds(resBig2, refBig1) &&
                    cache.Stats().VersionHits == bigVerBefore + 1U &&
                    evals == 0U && mem.ViewCalls == bigViewsBefore,
                "large draw repeat must take zero-gather version hit");

        // Modify one vertex in-place at the same address -> MUST invalidate!
        bigVerts[119U * 4U + 0U] = 0.95F;
        mem.WriteRaw(kPhysBase + kVtxOff, bigVerts.data(), bigVerts.size() * sizeof(float));
        const auto refBigMut = ReferenceMeasureDrawNdcBounds(bigSt, mem, sv, defaults, pos0);
        const auto resBigMut = cache.Measure(bigRegs, bigSt, mem, sv, defaults, pos0, 16U, &evals);
        Require(BitExactBounds(resBigMut, refBigMut) && !BitExactBounds(resBigMut, refBig1),
                "large draw vertex write at same address must invalidate version cache");
    }

    // Aliased / untracked memory mode: even when write generation does NOT bump
    // (bumpGeneration = false), modifying vertex bytes at the SAME address must
    // NEVER return stale bounds!
    {
        mem.PhysicalAliases = true;
        mem.WriteRaw(kPhysBase + kVtxOff, quadA, sizeof(quadA), /*bumpGeneration=*/false);
        TestDrawState aliasSt{};
        DecodeTestDrawState(regs, false, aliasSt);
        const auto refAliasA = ReferenceMeasureDrawNdcBounds(aliasSt, mem, sv, defaults, pos0);
        const auto resAliasA1 = cache.Measure(regs, aliasSt, mem, sv, defaults, pos0, 17U, &evals);
        Require(BitExactBounds(resAliasA1, refAliasA), "aliased draw A matches reference");

        evals = 0U;
        const auto resAliasA2 = cache.Measure(regs, aliasSt, mem, sv, defaults, pos0, 18U, &evals);
        Require(BitExactBounds(resAliasA2, refAliasA) && evals == 0U,
                "aliased identical draw must content-hit with 0 shader evals");

        // Overwrite same address WITHOUT bumping generation -> content check catches it!
        mem.WriteRaw(kPhysBase + kVtxOff, quadB, sizeof(quadB), /*bumpGeneration=*/false);
        const auto refAliasB = ReferenceMeasureDrawNdcBounds(aliasSt, mem, sv, defaults, pos0);
        const auto resAliasB = cache.Measure(regs, aliasSt, mem, sv, defaults, pos0, 19U, &evals);
        Require(BitExactBounds(resAliasB, refAliasB) && !BitExactBounds(resAliasB, refAliasA),
                "aliased memory write at same address without gen bump must never return stale bounds");
        mem.PhysicalAliases = false;
    }

    // Phase 54A Rank 6 ws_memo exact speedups + soundness tests:
    // (1) kMaxContentMemoVertices == 128U: 120-vertex draw hits Layer 2 ContentHits on identical rewrite.
    {
        static_assert(kMaxContentMemoVertices == 128U);
        NdcBoundsMemoCache c128;
        std::vector<float> v120(120U * 4U);
        for (uint32_t i = 0U; i < 120U; ++i) {
            v120[i * 4U + 0U] = -0.6F + static_cast<float>(i) * 0.01F;
            v120[i * 4U + 1U] = -0.3F + static_cast<float>(i % 12U) * 0.05F;
            v120[i * 4U + 2U] = 0.0F;
            v120[i * 4U + 3U] = 1.0F;
        }
        mem.WriteRaw(kPhysBase + kVtxOff, v120.data(), v120.size() * sizeof(float));
        auto r120 = regs;
        r120[0x228U] = 120U;
        TestDrawState s120{};
        DecodeTestDrawState(r120, false, s120);
        const auto ref120 = ReferenceMeasureDrawNdcBounds(s120, mem, sv, defaults, pos0);
        const auto b120a = c128.Measure(r120, s120, mem, sv, defaults, pos0, 1U, &evals);
        Require(BitExactBounds(b120a, ref120) && c128.Stats().LargeDraws == 0U,
                "Phase 54A: 120-vertex draw must be classified as smallDraw (<= 128) with content memo");
        // Rewrite identical bytes to bump write generation -> Layer 2 ContentHit with 0 evals!
        mem.WriteRaw(kPhysBase + kVtxOff, v120.data(), v120.size() * sizeof(float));
        evals = 0U;
        const auto b120b = c128.Measure(r120, s120, mem, sv, defaults, pos0, 2U, &evals);
        Require(BitExactBounds(b120b, ref120) && c128.Stats().ContentHits == 1U && evals == 0U,
                "Phase 54A: 120-vertex same-byte rewrite must take Layer 2 ContentHit with 0 evals");
    }

    // (2) Spread 5-vertex probe (0, n/4, n/2, 3n/4, n-1) + deferred PrepareBatch + non-memoized probe rejection.
    {
        NdcBoundsMemoCache cLarge;
        constexpr uint32_t kN = 200U;
        std::vector<float> v200(kN * 4U);
        std::vector<uint16_t> idx200(kN);
        for (uint32_t i = 0U; i < kN; ++i) {
            v200[i * 4U + 0U] = -0.5F + static_cast<float>(i) * 0.005F;
            v200[i * 4U + 1U] = 0.25F;
            v200[i * 4U + 2U] = 0.0F;
            // All vertices w=1.0 EXCEPT index n/4 = 50 has w=2.0 (missed by old {0,1,2,n/2,n-1} probe!).
            v200[i * 4U + 3U] = (i == 50U) ? 2.0F : 1.0F;
            idx200[i] = static_cast<uint16_t>(i);
        }
        mem.WriteRaw(kPhysBase + kVtxOff, v200.data(), v200.size() * sizeof(float));
        mem.WriteRaw(kPhysBase + kIdxOff, idx200.data(), idx200.size() * sizeof(uint16_t));
        auto r200 = regs;
        r200[0x228U] = kN;
        TestDrawState s200{};
        DecodeTestDrawState(r200, true, s200);
        // Simple identity pass-through shader so o0 = v0.
        const std::array<uint32_t, 2> passProg{
            PicaAsm::F1(PicaAsm::kMov, PicaAsm::O(0U), PicaAsm::V(0U), 0U, 4U),
            PicaAsm::End(),
        };
        ShaderProgramView svPass{passProg, swz, 901U, 401U, &floats, &ints, &bools};

        evals = 0U;
        uint32_t pathBit = 0U;
        const auto directProbe = MeasureNdcFastUncached(
            s200, mem, svPass, defaults, pos0, nullptr, nullptr, nullptr, nullptr,
            &evals, nullptr, /*requireConstantW=*/true, &pathBit);
        Require(!directProbe.Valid && directProbe.NonConstantW && evals == 2U &&
                    pathBit == kMeasurePathProbeNonConstantW,
                "Phase 54A: spread probe (0, n/4, ...) must reject w-variation at n/4 in 2 evals");

        // Through NdcBoundsMemoCache with requireConstantW=true: defers PrepareBatch & does NOT memoize
        // probe rejection, and populates LargeDraw diagnostics cleanly.
        evals = 0U;
        const auto memoReject = cLarge.Measure(
            r200, s200, mem, svPass, defaults, pos0, 1U, &evals, /*requireConstantW=*/true);
        Require(!memoReject.Valid && memoReject.NonConstantW && evals == 2U &&
                    cLarge.Stats().LargeDraws == 1U && cLarge.Stats().LargeDrawEvals == 2U &&
                    cLarge.Stats().MaxLargeDrawVerts == kN &&
                    (cLarge.Stats().LargeDrawPathMask & kMeasurePathProbeNonConstantW) != 0U &&
                    cLarge.Stats().MaxLargeDrawVsHash == 901U,
                "Phase 54A: large requireConstantW probe rejection must record diagnostics accurately");
        // Overwrite vertex 50 to w=1.0 WITHOUT bumping generation: because probe rejection was NOT
        // memoized, the next call must re-evaluate and return valid bit-exact constant-W bounds!
        v200[50U * 4U + 3U] = 1.0F;
        mem.WriteRaw(kPhysBase + kVtxOff, v200.data(), v200.size() * sizeof(float),
                     /*bumpGeneration=*/false);
        const auto refNowConst = ReferenceMeasureDrawNdcBounds(s200, mem, svPass, defaults, pos0);
        const auto memoNowConst = cLarge.Measure(
            r200, s200, mem, svPass, defaults, pos0, 2U, &evals, /*requireConstantW=*/true);
        Require(memoNowConst.Valid && memoNowConst.ConstantW && BitExactBounds(memoNowConst, refNowConst),
                "Phase 54A: deferred probe rejection must NOT be memoized without data write generations");
    }

    // (3) Fast Path 3 monotonic requireConstantW early-exit + FlushReads + bit-exact equivalence
    //     against ReferenceMeasureDrawNdcBounds.
    {
        constexpr uint32_t kN = 200U;
        // Non-affine shader (RCP on v0.w -> c86.x * rcp(v0.w) in w) forces Fast Path 3.
        const std::array<uint32_t, 5> nonAffineProg{
            PicaAsm::F1(0x0EU, PicaAsm::R(0U), PicaAsm::V(0U), 0U, 6U),                // RCP r0.x, v0.w
            PicaAsm::F1(PicaAsm::kMul, PicaAsm::R(1U), PicaAsm::C(86U), PicaAsm::V(0U), 4U),
            PicaAsm::F1(PicaAsm::kMul, PicaAsm::R(1U), PicaAsm::C(89U), PicaAsm::R(0U), 7U),
            PicaAsm::F1(PicaAsm::kMov, PicaAsm::O(0U), PicaAsm::R(1U), 0U, 4U),
            PicaAsm::End(),
        };
        std::array<uint32_t, 8> swz8{};
        for (size_t i = 0U; i < swz.size(); ++i) swz8[i] = swz[i];
        swz8[6] = PicaAsm::Desc(0x8U, 0xFFU);
        swz8[7] = PicaAsm::Desc(0x1U, 0xFFU, false, 0x00U);
        auto flt3 = floats;
        flt3[86] = {1.0F, 1.0F, 1.0F, 1.0F};
        flt3[89] = {0.0F, 0.0F, 0.0F, 1.0F};
        ShaderProgramView svFp3{nonAffineProg, swz8, 902U, 402U, &flt3, &ints, &bools};

        // Case A: probe indices {0, 50, 100, 150, 199} all have w=1.0, vertex 60 has w=0.5 (rcp=2.0) ->
        // survives 5-vertex probe, hits Fast Path 3 early-exit at vertex 60, flushes reads!
        std::vector<float> vFp3(kN * 4U);
        for (uint32_t i = 0U; i < kN; ++i) {
            vFp3[i * 4U + 0U] = -0.5F + static_cast<float>(i) * 0.005F;
            vFp3[i * 4U + 1U] = -0.25F + static_cast<float>(i % 7U) * 0.07F;
            vFp3[i * 4U + 2U] = 0.0F;
            vFp3[i * 4U + 3U] = (i == 60U) ? 0.5F : 1.0F;
        }
        mem.WriteRaw(kPhysBase + kVtxOff, vFp3.data(), vFp3.size() * sizeof(float));
        auto rFp3 = regs;
        rFp3[0x228U] = kN;
        TestDrawState sFp3{};
        DecodeTestDrawState(rFp3, false, sFp3);
        const auto refFp3NonConst = ReferenceMeasureDrawNdcBounds(sFp3, mem, svFp3, defaults, pos0);
        std::array<uint64_t, 2> readsFp3{};
        uint32_t evalsFp3 = 0U;
        uint32_t pathFp3 = 0U;
        const auto fastFp3NonConst = MeasureNdcFastUncached(
            sFp3, mem, svFp3, defaults, pos0, &readsFp3, nullptr, nullptr, nullptr,
            &evalsFp3, nullptr, /*requireConstantW=*/true, &pathFp3);
        Require(!refFp3NonConst.ConstantW && !fastFp3NonConst.Valid && fastFp3NonConst.NonConstantW &&
                    pathFp3 == kMeasurePathFastDedup3 && evalsFp3 < 80U &&
                    (readsFp3[1] & (1ULL << (86U - 64U))) != 0ULL &&
                    (readsFp3[1] & (1ULL << (89U - 64U))) != 0ULL,
                "Phase 54A: Fast Path 3 early-exit must match reference NonConstantW, exit early, and flush reads");

        // Case B: near-constant W within 1e-3 tolerance -> Fast Path 3 matches Reference bit-exact!
        vFp3[60U * 4U + 3U] = 0.9995F; // rcp ~ 1.0005003, maxW-minW = 0.0005 <= 0.001*1.0005
        mem.WriteRaw(kPhysBase + kVtxOff, vFp3.data(), vFp3.size() * sizeof(float));
        const auto refFp3Const = ReferenceMeasureDrawNdcBounds(sFp3, mem, svFp3, defaults, pos0);
        pathFp3 = 0U;
        const auto fastFp3Const = MeasureNdcFastUncached(
            sFp3, mem, svFp3, defaults, pos0, nullptr, nullptr, nullptr, nullptr,
            &evalsFp3, nullptr, /*requireConstantW=*/true, &pathFp3);
        Require(refFp3Const.Valid && refFp3Const.ConstantW &&
                    pathFp3 == kMeasurePathFastDedup3 && BitExactBounds(fastFp3Const, refFp3Const),
                "Phase 54A: Fast Path 3 near-constant-W draw must match ReferenceMeasureDrawNdcBounds bit-exact");
    }

    // (4) kMaxAddrGroups = 32U: 24-group fixed-address MOVA draw takes Fast Path 2 (kMeasurePathFixedAddrAffine)
    //     and matches ReferenceMeasureDrawNdcBounds bit-for-bit!
    {
        const std::array<uint32_t, 6> movaProg{
            PicaAsm::F1(0x12U, 0U, PicaAsm::V(0U), 0U, 6U),                                        // MOVA a0.x, v0.z
            PicaAsm::F1(PicaAsm::kAdd, PicaAsm::R(0U), PicaAsm::C(0U), PicaAsm::V(0U), 0U, 1U),    // ADD r0.x, c0[a0.x], v0
            PicaAsm::F1(PicaAsm::kAdd, PicaAsm::R(0U), PicaAsm::C(0U), PicaAsm::V(0U), 1U, 1U),    // ADD r0.y, c0[a0.x], v0
            PicaAsm::F1(PicaAsm::kMov, PicaAsm::R(0U), PicaAsm::C(89U), 0U, 7U),                   // MOV r0.zw, c89
            PicaAsm::F1(PicaAsm::kMov, PicaAsm::O(0U), PicaAsm::R(0U), 0U, 4U),                    // MOV o0, r0
            PicaAsm::End(),
        };
        std::array<uint32_t, 8> swzMova{};
        for (size_t i = 0U; i < swz.size(); ++i) swzMova[i] = swz[i];
        swzMova[6] = PicaAsm::Desc(0x8U, 0xAAU); // dst x, src1 zzzz
        swzMova[7] = PicaAsm::Desc(0x3U);               // dst zw, src1 xyzw
        auto fltMova = floats;
        for (uint32_t g = 0U; g < 24U; ++g) {
            fltMova[g] = {static_cast<float>(g) * 0.02F - 0.24F, static_cast<float>(g % 6U) * 0.05F, 0.0F, 0.0F};
        }
        fltMova[89] = {0.0F, 0.0F, 0.0F, 1.0F};
        ShaderProgramView svMova{movaProg, swzMova, 903U, 403U, &fltMova, &ints, &bools};
        constexpr uint32_t kMovaVerts = 24U * 6U; // 24 sprite quads (144 verts > 128, 24 groups > old 16 cap)
        std::vector<float> vMova(kMovaVerts * 4U);
        for (uint32_t g = 0U; g < 24U; ++g) {
            for (uint32_t q = 0U; q < 6U; ++q) {
                const uint32_t idx = g * 6U + q;
                vMova[idx * 4U + 0U] = (q == 1U || q == 2U || q == 4U) ? 0.03F : -0.03F;
                vMova[idx * 4U + 1U] = (q == 2U || q == 4U || q == 5U) ? 0.04F : -0.04F;
                vMova[idx * 4U + 2U] = static_cast<float>(g);
                vMova[idx * 4U + 3U] = 1.0F;
            }
        }
        mem.WriteRaw(kPhysBase + kVtxOff, vMova.data(), vMova.size() * sizeof(float));
        auto rMova = regs;
        rMova[0x228U] = kMovaVerts;
        TestDrawState sMova{};
        DecodeTestDrawState(rMova, false, sMova);
        const auto refMova = ReferenceMeasureDrawNdcBounds(sMova, mem, svMova, defaults, pos0);
        uint32_t evalsMova = 0U;
        uint32_t pathMova = 0U;
        const auto fastMova = MeasureNdcFastUncached(
            sMova, mem, svMova, defaults, pos0, nullptr, nullptr, nullptr, nullptr,
            &evalsMova, nullptr, /*requireConstantW=*/true, &pathMova);
        Require(refMova.Valid && pathMova == kMeasurePathFixedAddrAffine &&
                    evalsMova < kMovaVerts && BitExactBounds(fastMova, refMova),
                "Phase 54A: 24-group MOVA sprite draw must take kMeasurePathFixedAddrAffine and match reference bit-exact");
    }

    // LiveInputMask filtering & direct Layer-1 gen-mismatch in-place refresh:
    // Loader 0 supplies v0 (position, read by shader), Loader 1 supplies v1 (unused UV/color).
    {
        constexpr uint32_t kUvOff = 0x3000U;
        const float uvA[6][4] = {
            {0.0F, 0.0F, 1.0F, 1.0F}, {1.0F, 0.0F, 1.0F, 1.0F}, {1.0F, 1.0F, 1.0F, 1.0F},
            {0.0F, 0.0F, 1.0F, 1.0F}, {1.0F, 1.0F, 1.0F, 1.0F}, {0.0F, 1.0F, 1.0F, 1.0F},
        };
        const float uvB[6][4] = {
            {0.5F, 0.5F, 0.2F, 0.8F}, {0.9F, 0.1F, 0.2F, 0.8F}, {0.9F, 0.9F, 0.2F, 0.8F},
            {0.5F, 0.5F, 0.2F, 0.8F}, {0.9F, 0.9F, 0.2F, 0.8F}, {0.5F, 0.9F, 0.2F, 0.8F},
        };
        mem.WriteRaw(kPhysBase + kVtxOff, quadA, sizeof(quadA));
        mem.WriteRaw(kPhysBase + kUvOff, uvA, sizeof(uvA));

        std::array<uint32_t, 5> simpleProg{
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(86U), PicaAsm::V(0U), 0U),
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(87U), PicaAsm::V(0U), 1U),
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(88U), PicaAsm::V(0U), 2U),
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(89U), PicaAsm::V(0U), 3U),
            PicaAsm::End(),
        };
        ShaderProgramView simpleSv{simpleProg, swz, 0xCAFE55AAU, 0xBEEF66BBU, &floats, &ints, &bools};

        auto twoLoaderRegs = regs;
        // Two attributes: attr0 (float4, loader 0) and attr1 (float4, loader 1).
        twoLoaderRegs[0x201U] = 0x000000FFU; // attr0 = float4, attr1 = float4
        twoLoaderRegs[0x202U] = (1U << 28U);  // 2 attributes total
        twoLoaderRegs[0x203U] = kVtxOff;
        twoLoaderRegs[0x204U] = 0x0U;
        twoLoaderRegs[0x205U] = (16U << 16U) | (1U << 28U);
        twoLoaderRegs[0x206U] = kUvOff;
        twoLoaderRegs[0x207U] = 0x1U; // attr 1
        twoLoaderRegs[0x208U] = (16U << 16U) | (1U << 28U);
        twoLoaderRegs[0x2BBU] = 0x00000010U; // reg0 = attr0, reg1 = attr1
        twoLoaderRegs[0x2B9U] = 1U;          // max input index = 1

        TestDrawState twoSt{};
        DecodeTestDrawState(twoLoaderRegs, false, twoSt);
        const auto refTwoA = ReferenceMeasureDrawNdcBounds(twoSt, mem, simpleSv, defaults, pos0);

        evals = 0U;
        const auto resTwo1 = cache.Measure(twoLoaderRegs, twoSt, mem, simpleSv, defaults, pos0, 20U, &evals);
        Require(BitExactBounds(resTwo1, refTwoA) && evals > 0U,
                "two-loader first draw must evaluate and match reference");

        // Now modify UNUSED v1 (loader 1) -> must STILL take zero-eval cache hit!
        // Because LiveInputMask excludes v1, loader 1 is neither fetched nor hashed.
        mem.WriteRaw(kPhysBase + kUvOff, uvB, sizeof(uvB));
        evals = 0U;
        const uint64_t viewsBeforeUnusedMut = mem.ViewCalls;
        const uint64_t contentBeforeUnusedMut = cache.Stats().ContentHits;
        const auto resTwoUnused = cache.Measure(twoLoaderRegs, twoSt, mem, simpleSv, defaults, pos0, 21U, &evals);
        Require(BitExactBounds(resTwoUnused, refTwoA) && evals == 0U &&
                    cache.Stats().ContentHits == contentBeforeUnusedMut + 1U,
                "modifying unused v1 loader bytes must stay a 0-eval in-place content hit");
        // Verify loader 1 was skipped (only 1 View call for loader 0, not 2!).
        Require(mem.ViewCalls <= viewsBeforeUnusedMut + 2U,
                "LiveInputMask must skip mapping unused loader 1 during content verify");

        // Direct Layer-1 gen-mismatch in-place refresh: bump loader 0's page gen
        // with identical bytes -> 0 evals, followed by 0-view VersionHit!
        mem.WriteRaw(kPhysBase + kVtxOff, quadA, sizeof(quadA));
        evals = 0U;
        const uint64_t contentBeforeGenBump = cache.Stats().ContentHits;
        const auto resGenSame = cache.Measure(twoLoaderRegs, twoSt, mem, simpleSv, defaults, pos0, 22U, &evals);
        Require(BitExactBounds(resGenSame, refTwoA) && evals == 0U &&
                    cache.Stats().ContentHits == contentBeforeGenBump + 1U,
                "in-place gen mismatch with identical v0 bytes must refresh with 0 evals");
        const uint64_t verBeforeAfterRefresh = cache.Stats().VersionHits;
        const uint64_t viewsBeforeAfterRefresh = mem.ViewCalls;
        const auto resGenVerHit = cache.Measure(twoLoaderRegs, twoSt, mem, simpleSv, defaults, pos0, 23U, &evals);
        Require(BitExactBounds(resGenVerHit, refTwoA) &&
                    cache.Stats().VersionHits == verBeforeAfterRefresh + 1U &&
                    mem.ViewCalls == viewsBeforeAfterRefresh,
                "in-place refreshed gen must yield a 0-view version hit on the next draw");

        // Now mutate v0 bytes on the SAME address -> direct gen-mismatch must NOT
        // falsely hit and must return exact new bounds!
        mem.WriteRaw(kPhysBase + kVtxOff, quadB, sizeof(quadB));
        const auto refTwoB = ReferenceMeasureDrawNdcBounds(twoSt, mem, simpleSv, defaults, pos0);
        const auto resGenDiff = cache.Measure(twoLoaderRegs, twoSt, mem, simpleSv, defaults, pos0, 24U, &evals);
        Require(BitExactBounds(resGenDiff, refTwoB) && !BitExactBounds(resGenDiff, refTwoA),
                "in-place gen mismatch with modified v0 bytes must re-measure exact new bounds");
    }

    // Bounded capacity eviction stress (> kMemoEntries = 256 distinct draws) + Clear().
    {
        cache.Clear();
        TestDrawState evSt{};
        DecodeTestDrawState(regs, false, evSt);
        for (uint32_t i = 0U; i < 320U; ++i) {
            const float shift = -0.9F + static_cast<float>(i) * 0.005F;
            const float q[6][4] = {
                {shift, -0.2F, 0.0F, 1.0F}, {shift + 0.1F, -0.2F, 0.0F, 1.0F},
                {shift + 0.1F, 0.3F, 0.0F, 1.0F}, {shift, -0.2F, 0.0F, 1.0F},
                {shift + 0.1F, 0.3F, 0.0F, 1.0F}, {shift, 0.3F, 0.0F, 1.0F},
            };
            mem.WriteRaw(kPhysBase + kVtxOff, q, sizeof(q));
            const auto expected = ReferenceMeasureDrawNdcBounds(evSt, mem, sv, defaults, pos0);
            const auto actual = cache.Measure(regs, evSt, mem, sv, defaults, pos0, 20U + i / 4U);
            Require(BitExactBounds(actual, expected),
                    "eviction stress draw must stay bit-exact with reference");
        }
        cache.Clear();
        const auto postClear = cache.Measure(regs, evSt, mem, sv, defaults, pos0, 200U);
        const auto expected = ReferenceMeasureDrawNdcBounds(evSt, mem, sv, defaults, pos0);
        Require(BitExactBounds(postClear, expected), "post-Clear() measure must match reference");
    }

    // Dynamic-branch (IFC) large perspective / behind-camera NonConstantW memoization
    // + uniform mutation invalidation + requireConstantW=false isolation.
    {
        cache.Clear();
        // Dynamic-branch shader: cmp(v0.x < c0.x); ifc(cond.x) { o0 = dp4(c80..c83, v0) }
        // else { o0 = dp4(c86..c89, v0) }; end. Forces !HasStraightLineSlice().
        const std::array<uint32_t, 11> branchProg{
            PicaAsm::Cmp(2U, 0U, PicaAsm::V(0U), PicaAsm::C(0U), 4U),                          // 0: v0.x < c0.x
            PicaAsm::Ifc(2U, true, false, 6U, 4U),                                              // 1: if (cond.x) [2..5] else [6..9]
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(80U), PicaAsm::V(0U), 0U),    // 2
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(81U), PicaAsm::V(0U), 1U),    // 3
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(82U), PicaAsm::V(0U), 2U),    // 4
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(83U), PicaAsm::V(0U), 3U),    // 5
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(86U), PicaAsm::V(0U), 0U),    // 6
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(87U), PicaAsm::V(0U), 1U),    // 7
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(88U), PicaAsm::V(0U), 2U),    // 8
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(89U), PicaAsm::V(0U), 3U),    // 9
            PicaAsm::End(),                                                                     // 10
        };
        auto branchFloats = floats;
        branchFloats[0] = {0.0F, 0.0F, 0.0F, 0.0F};
        branchFloats[80] = {1.0F, 0.0F, 0.0F, 0.0F};
        branchFloats[81] = {0.0F, 1.0F, 0.0F, 0.0F};
        branchFloats[82] = {0.0F, 0.0F, 1.0F, 0.0F};
        branchFloats[83] = {0.0F, 0.0F, 0.5F, 1.0F}; // perspective W = 0.5*z + 1.0
        branchFloats[86] = {1.0F, 0.0F, 0.0F, 0.0F};
        branchFloats[87] = {0.0F, 1.0F, 0.0F, 0.0F};
        branchFloats[88] = {0.0F, 0.0F, 1.0F, 0.0F};
        branchFloats[89] = {0.0F, 0.0F, 0.5F, 1.0F}; // perspective W = 0.5*z + 1.0

        constexpr uint32_t kLargeVerts = 96U;
        std::array<std::array<float, 4>, kLargeVerts> largeVerts{};
        for (uint32_t i = 0U; i < kLargeVerts; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kLargeVerts - 1U);
            largeVerts[i] = {-0.5F + t, -0.25F + 0.5F * t, 0.2F + 2.0F * t, 1.0F};
        }
        mem.WriteRaw(kPhysBase + kVtxOff, largeVerts.data(), sizeof(largeVerts));

        auto largeRegs = regs;
        largeRegs[0x228U] = kLargeVerts;
        TestDrawState largeSt{};
        DecodeTestDrawState(largeRegs, false, largeSt);
        ShaderProgramView branchSv{branchProg, swz, 0xB1001U, 0xB2001U, &branchFloats, &ints, &bools};

        // 1) First call with requireConstantW=true detects varying W via early probe
        //    and caches NonConstantW under Layer 1.
        evals = 0U;
        const auto persp1 = cache.Measure(
            largeRegs, largeSt, mem, branchSv, defaults, pos0, 300U, &evals, /*requireConstantW=*/true);
        Require(!persp1.Valid && persp1.NonConstantW && evals > 0U && evals <= 5U,
                "large branched perspective draw must early-exit NonConstantW in <= 5 probe evals");

        // 2) Repeat call on next frame must take zero-gather, zero-eval VersionHit!
        evals = 0U;
        const uint64_t verBefore = cache.Stats().VersionHits;
        const uint64_t viewsBefore = mem.ViewCalls;
        const auto persp2 = cache.Measure(
            largeRegs, largeSt, mem, branchSv, defaults, pos0, 301U, &evals, /*requireConstantW=*/true);
        Require(!persp2.Valid && persp2.NonConstantW && evals == 0U &&
                    cache.Stats().VersionHits == verBefore + 1U &&
                    mem.ViewCalls == viewsBefore,
                "branched NonConstantW large draw must hit Layer-1 version cache with 0 evals and 0 views");

        // 3) Negative check: requireConstantW=false MUST NOT reuse NonConstantW entry.
        evals = 0U;
        const auto refFull = ReferenceMeasureDrawNdcBounds(largeSt, mem, branchSv, defaults, pos0);
        const auto fullRes = cache.Measure(
            largeRegs, largeSt, mem, branchSv, defaults, pos0, 302U, &evals, /*requireConstantW=*/false);
        Require(fullRes.Valid && !fullRes.ConstantW && BitExactBounds(fullRes, refFull) && evals > 0U,
                "requireConstantW=false must ignore cached NonConstantW entry and match reference");

        // 4) Negative check: mutating perspective W rows to orthographic MUST invalidate
        //    cached NonConstantW and return valid constant-W bounds.
        branchFloats[83] = {0.0F, 0.0F, 0.0F, 1.0F};
        branchFloats[89] = {0.0F, 0.0F, 0.0F, 1.0F};
        const auto refOrtho = ReferenceMeasureDrawNdcBounds(largeSt, mem, branchSv, defaults, pos0);
        const auto orthoRes = cache.Measure(
            largeRegs, largeSt, mem, branchSv, defaults, pos0, 303U, &evals, /*requireConstantW=*/true);
        Require(orthoRes.Valid && orthoRes.ConstantW && BitExactBounds(orthoRes, refOrtho),
                "mutating read perspective uniforms to ortho must invalidate cached NonConstantW");

        // 5) Behind-camera vertex (w <= 0) under requireConstantW=true sets InvalidClip
        //    (keeping NonConstantW=false), hits on repeat frames for both requireConstantW=true
        //    and false, and invalidates when W row becomes positive again.
        branchFloats[83] = {0.0F, 0.0F, 0.0F, -1.0F};
        branchFloats[89] = {0.0F, 0.0F, 0.0F, -1.0F};
        evals = 0U;
        const auto behind1 = cache.Measure(
            largeRegs, largeSt, mem, branchSv, defaults, pos0, 304U, &evals, /*requireConstantW=*/true);
        Require(!behind1.Valid && !behind1.NonConstantW && behind1.InvalidClip && evals == 1U,
                "behind-camera w <= 0 probe must return InvalidClip (not NonConstantW) on vertex 0");
        evals = 0U;
        const uint64_t verBehind = cache.Stats().VersionHits;
        const uint64_t viewsBehind = mem.ViewCalls;
        const auto behind2 = cache.Measure(
            largeRegs, largeSt, mem, branchSv, defaults, pos0, 305U, &evals, /*requireConstantW=*/true);
        Require(!behind2.Valid && !behind2.NonConstantW && behind2.InvalidClip && evals == 0U &&
                    cache.Stats().VersionHits == verBehind + 1U &&
                    mem.ViewCalls == viewsBehind,
                "behind-camera InvalidClip large draw must hit Layer-1 cache with 0 evals and 0 views");
        const auto behind3 = cache.Measure(
            largeRegs, largeSt, mem, branchSv, defaults, pos0, 305U, &evals, /*requireConstantW=*/false);
        Require(!behind3.Valid && !behind3.NonConstantW && behind3.InvalidClip && evals == 0U &&
                    cache.Stats().VersionHits == verBehind + 2U,
                "behind-camera InvalidClip entry must also hit when requireConstantW=false");
        branchFloats[83] = {0.0F, 0.0F, 0.0F, 1.0F};
        branchFloats[89] = {0.0F, 0.0F, 0.0F, 1.0F};
        const auto recovered = cache.Measure(
            largeRegs, largeSt, mem, branchSv, defaults, pos0, 306U, &evals, /*requireConstantW=*/true);
        Require(recovered.Valid && recovered.ConstantW && !recovered.InvalidClip &&
                    BitExactBounds(recovered, refOrtho),
                "restoring positive W uniforms must invalidate cached behind-camera InvalidClip");
    }

    // Clock-hand hot-entry protection: streaming > kMemoEntries animated misses across
    // frames must never evict a contiguous 48-entry static working set that hits every frame.
    {
        cache.Clear();
        constexpr uint32_t kStaticDraws = 48U;
        constexpr uint32_t kAnimMissesPerFrame = 12U;
        constexpr uint32_t kFrames = 64U; // 768 animated misses > 512 kMemoEntries
        std::array<std::array<uint32_t, 0x300>, kStaticDraws> staticRegs{};
        std::array<TestDrawState, kStaticDraws> staticStates{};
        for (uint32_t s = 0U; s < kStaticDraws; ++s) {
            const uint32_t off = kVtxOff + s * 256U;
            const float x0 = -0.8F + static_cast<float>(s) * 0.02F;
            const float q[6][4] = {
                {x0, -0.2F, 0.0F, 1.0F}, {x0 + 0.05F, -0.2F, 0.0F, 1.0F},
                {x0 + 0.05F, 0.2F, 0.0F, 1.0F}, {x0, -0.2F, 0.0F, 1.0F},
                {x0 + 0.05F, 0.2F, 0.0F, 1.0F}, {x0, 0.2F, 0.0F, 1.0F},
            };
            mem.WriteRaw(kPhysBase + off, q, sizeof(q));
            staticRegs[s] = regs;
            staticRegs[s][0x203U] = off;
            staticRegs[s][0x228U] = 6U;
            DecodeTestDrawState(staticRegs[s], false, staticStates[s]);
        }

        const uint32_t animOff = kVtxOff + kStaticDraws * 256U;
        auto animRegs = regs;
        animRegs[0x203U] = animOff;
        animRegs[0x228U] = 6U;
        TestDrawState animState{};
        DecodeTestDrawState(animRegs, false, animState);

        for (uint32_t f = 1U; f <= kFrames; ++f) {
            for (uint32_t s = 0U; s < kStaticDraws; ++s) {
                evals = 0U;
                const auto res = cache.Measure(
                    staticRegs[s], staticStates[s], mem, sv, defaults, pos0, f, &evals);
                Require(res.Valid, "hot static draw must stay valid");
                if (f >= 2U) {
                    Require(evals == 0U,
                            "clock-hand victim selection must keep all 48 hot static entries resident across >512 animated misses");
                }
            }
            for (uint32_t a = 0U; a < kAnimMissesPerFrame; ++a) {
                const float dx = -0.9F + static_cast<float>(f * kAnimMissesPerFrame + a) * 0.001F;
                const float aq[6][4] = {
                    {dx, 0.1F, 0.0F, 1.0F}, {dx + 0.04F, 0.1F, 0.0F, 1.0F},
                    {dx + 0.04F, 0.3F, 0.0F, 1.0F}, {dx, 0.1F, 0.0F, 1.0F},
                    {dx + 0.04F, 0.3F, 0.0F, 1.0F}, {dx, 0.3F, 0.0F, 1.0F},
                };
                mem.WriteRaw(kPhysBase + animOff, aq, sizeof(aq));
                const auto animRes = cache.Measure(animRegs, animState, mem, sv, defaults, pos0, f);
                Require(animRes.Valid, "streaming animated draw must remain valid");
            }
        }
    }

    // Phase 54B Rank 6B-1: Uniform-only CMP+IFC (shader-mode switch) folds into
    // Fast Path 1 Affine on large (>128 vert) draws and invalidates cleanly when
    // the branch uniform changes.
    {
        cache.Clear();
        // Swizzle 5: dst=xyzw, src1=wwww, src2=xxxx (compare c89.w == c93.x).
        std::array<uint32_t, 6> modeSwz{};
        for (size_t i = 0U; i < swz.size(); ++i) modeSwz[i] = swz[i];
        modeSwz[5] = PicaAsm::Desc(0xFU, PicaAsm::Swz(3U, 3U, 3U, 3U), false, PicaAsm::Swz(0U, 0U, 0U, 0U));
        const std::array<uint32_t, 12> modeProg{
            PicaAsm::F1(PicaAsm::kMov, PicaAsm::R(2U), PicaAsm::C(93U), 0U, 4U),              // 0: r2 = c93
            PicaAsm::Cmp(0U, 0U, PicaAsm::C(89U), PicaAsm::R(2U), 5U),                        // 1: c89.w == r2.x (c93.x)
            PicaAsm::Ifc(2U, true, false, 7U, 4U),                                            // 2: if (cond.x) [3..6] else [7..10]
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(80U), PicaAsm::V(0U), 0U),  // 3
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(81U), PicaAsm::V(0U), 1U),  // 4
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(82U), PicaAsm::V(0U), 2U),  // 5
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(83U), PicaAsm::V(0U), 3U),  // 6
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(86U), PicaAsm::V(0U), 0U),  // 7
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(87U), PicaAsm::V(0U), 1U),  // 8
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(88U), PicaAsm::V(0U), 2U),  // 9
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(89U), PicaAsm::V(0U), 3U),  // 10
            PicaAsm::End(),                                                                   // 11
        };
        auto modeFloats = floats;
        modeFloats[80] = {0.5F, 0.0F, 0.0F, 0.1F};
        modeFloats[81] = {0.0F, 0.5F, 0.0F, -0.1F};
        modeFloats[82] = {0.0F, 0.0F, 1.0F, 0.0F};
        modeFloats[83] = {0.0F, 0.0F, 0.0F, 1.0F};
        modeFloats[86] = {-0.25F, 0.0F, 0.0F, 0.2F};
        modeFloats[87] = {0.0F, 0.25F, 0.0F, 0.3F};
        modeFloats[88] = {0.0F, 0.0F, 1.0F, 0.0F};
        modeFloats[89] = {0.0F, 0.0F, 0.0F, 1.0F}; // w=1.0 -> matches c93.x=1.0
        modeFloats[93] = {1.0F, 0.0F, 0.0F, 0.0F};

        constexpr uint32_t kModeVerts = 192U;
        std::array<std::array<float, 4>, kModeVerts> modeVerts{};
        for (uint32_t i = 0U; i < kModeVerts; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kModeVerts - 1U);
            modeVerts[i] = {-0.8F + 1.6F * t, -0.5F + 1.0F * t, 0.1F, 1.0F};
        }
        mem.WriteRaw(kPhysBase + kVtxOff, modeVerts.data(), sizeof(modeVerts));
        auto modeRegs = regs;
        modeRegs[0x228U] = kModeVerts;
        TestDrawState modeSt{};
        DecodeTestDrawState(modeRegs, false, modeSt);
        ShaderProgramView modeSv{modeProg, modeSwz, 0x54B01U, 0x54B02U, &modeFloats, &ints, &bools};

        evals = 0U;
        const auto refThen = ReferenceMeasureDrawNdcBounds(modeSt, mem, modeSv, defaults, pos0);
        const auto resThen = cache.Measure(modeRegs, modeSt, mem, modeSv, defaults, pos0, 400U, &evals);
        Require(resThen.Valid && BitExactBounds(resThen, refThen) && evals <= 8U,
                "Phase 54B: uniform-only IFC large draw must take Fast Path 1 Affine (<= 8 evals)");

        // Switch c89.w from 1.0 -> 2.0 (else arm): must invalidate & match reference!
        modeFloats[89][3] = 2.0F;
        evals = 0U;
        const auto refElse = ReferenceMeasureDrawNdcBounds(modeSt, mem, modeSv, defaults, pos0);
        const auto resElse = cache.Measure(modeRegs, modeSt, mem, modeSv, defaults, pos0, 401U, &evals);
        Require(resElse.Valid && BitExactBounds(resElse, refElse) && evals <= 8U &&
                    !BitExactBounds(resElse, resThen),
                "Phase 54B: changing folded branch uniform c89.w must invalidate cache and match else arm");
    }

    // Phase 54B Rank 6B-2: Bounded <= 64 KiB LargeRawSpanMemo exact memcmp cache
    // recovers hits when a shared 4 KiB page write-gen bumps without changing the
    // draw's own bytes, and misses on any 1-byte index/vertex/uniform mutation.
    {
        cache.Clear();
        const std::array<uint32_t, 12> nonAffProg{
            PicaAsm::F1(PicaAsm::kMov, PicaAsm::R(3U), PicaAsm::C(0U), 0U, 4U),               // 0: r3 = c0
            PicaAsm::Cmp(2U, 0U, PicaAsm::V(0U), PicaAsm::R(3U), 4U),                         // 1: v0.x < c0.x
            PicaAsm::Ifc(2U, true, false, 7U, 4U),                                            // 2
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(80U), PicaAsm::V(0U), 0U),  // 3
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(81U), PicaAsm::V(0U), 1U),  // 4
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(82U), PicaAsm::V(0U), 2U),  // 5
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(83U), PicaAsm::V(0U), 3U),  // 6
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(86U), PicaAsm::V(0U), 0U),  // 7
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(87U), PicaAsm::V(0U), 1U),  // 8
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(88U), PicaAsm::V(0U), 2U),  // 9
            PicaAsm::F1(PicaAsm::kDp4, PicaAsm::O(0U), PicaAsm::C(89U), PicaAsm::V(0U), 3U),  // 10
            PicaAsm::End(),                                                                   // 11
        };
        auto lgFloats = floats;
        lgFloats[0] = {0.0F, 0.0F, 0.0F, 0.0F};
        lgFloats[80] = {0.8F, 0.0F, 0.0F, 0.0F};
        lgFloats[81] = {0.0F, 0.8F, 0.0F, 0.0F};
        lgFloats[82] = {0.0F, 0.0F, 1.0F, 0.0F};
        lgFloats[83] = {0.0F, 0.0F, 0.0F, 1.0F};
        lgFloats[86] = {0.6F, 0.0F, 0.0F, 0.05F};
        lgFloats[87] = {0.0F, 0.6F, 0.0F, -0.05F};
        lgFloats[88] = {0.0F, 0.0F, 1.0F, 0.0F};
        lgFloats[89] = {0.0F, 0.0F, 0.0F, 1.0F};

        constexpr uint32_t kNumUnique = 192U;
        constexpr uint32_t kNumIdx = 256U;
        constexpr uint32_t kLgVtxOff = 0x4000U;
        constexpr uint32_t kLgIdxOff = 0x6000U;
        std::array<std::array<float, 4>, kNumUnique> lgVerts{};
        for (uint32_t i = 0U; i < kNumUnique; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kNumUnique - 1U);
            lgVerts[i] = {-0.7F + 1.4F * t, -0.4F + 0.8F * t, 0.25F, 1.0F};
        }
        std::array<uint16_t, kNumIdx> lgIdx{};
        for (uint32_t i = 0U; i < kNumIdx; ++i) {
            lgIdx[i] = static_cast<uint16_t>(i % kNumUnique);
        }
        mem.WriteRaw(kPhysBase + kLgVtxOff, lgVerts.data(), sizeof(lgVerts));
        mem.WriteRaw(kPhysBase + kLgIdxOff, lgIdx.data(), sizeof(lgIdx));

        auto lgRegs = regs;
        lgRegs[0x203U] = kLgVtxOff;
        lgRegs[0x227U] = 0x80000000U | kLgIdxOff;
        lgRegs[0x228U] = kNumIdx;
        TestDrawState lgSt{};
        DecodeTestDrawState(lgRegs, true, lgSt);
        ShaderProgramView lgSv{nonAffProg, swz, 0x54B10U, 0x54B11U, &lgFloats, &ints, &bools};

        // Cold fill -> evaluates vertices and stores in LargeRawSpanMemo.
        evals = 0U;
        const auto refLg = ReferenceMeasureDrawNdcBounds(lgSt, mem, lgSv, defaults, pos0);
        const auto lg1 = cache.Measure(lgRegs, lgSt, mem, lgSv, defaults, pos0, 500U, &evals);
        Require(lg1.Valid && BitExactBounds(lg1, refLg) && evals > 0U,
                "Phase 54B: large indexed draw cold measure must match reference");

        // Bump page write-gen on an unrelated byte in the SAME 4 KiB page as kLgVtxOff
        // (after vertex data) -> VersionHits misses, LargeRawSpanMemo hits with 0 evals!
        const uint8_t scratchByte = 0x5AU;
        mem.WriteRaw(kPhysBase + kLgVtxOff + sizeof(lgVerts) + 16U, &scratchByte, 1U);
        evals = 0U;
        const uint64_t largeHitsBefore = cache.Stats().LargeRawHits;
        const auto lg2 = cache.Measure(lgRegs, lgSt, mem, lgSv, defaults, pos0, 501U, &evals);
        Require(lg2.Valid && BitExactBounds(lg2, refLg) && evals == 0U &&
                    cache.Stats().LargeRawHits == largeHitsBefore + 1U,
                "Phase 54B: unrelated same-page write-gen bump must hit LargeRawSpanMemo with 0 evals");

        // Negative 1: mutate 1 index entry -> MUST miss LargeRawSpanMemo and match reference.
        lgIdx[128] = 0U;
        mem.WriteRaw(kPhysBase + kLgIdxOff, lgIdx.data(), sizeof(lgIdx));
        evals = 0U;
        const auto refIdxMut = ReferenceMeasureDrawNdcBounds(lgSt, mem, lgSv, defaults, pos0);
        const auto lgIdxMut = cache.Measure(lgRegs, lgSt, mem, lgSv, defaults, pos0, 502U, &evals);
        Require(lgIdxMut.Valid && BitExactBounds(lgIdxMut, refIdxMut) && evals > 0U &&
                    cache.Stats().LargeRawHits == largeHitsBefore + 1U,
                "Phase 54B: 1-index mutation must miss LargeRawSpanMemo and re-evaluate");

        // Negative 2: mutate 1 vertex float -> MUST miss LargeRawSpanMemo and match reference.
        lgVerts[191][0] = 0.95F;
        mem.WriteRaw(kPhysBase + kLgVtxOff, lgVerts.data(), sizeof(lgVerts));
        evals = 0U;
        const auto refVtxMut = ReferenceMeasureDrawNdcBounds(lgSt, mem, lgSv, defaults, pos0);
        const auto lgVtxMut = cache.Measure(lgRegs, lgSt, mem, lgSv, defaults, pos0, 503U, &evals);
        Require(lgVtxMut.Valid && BitExactBounds(lgVtxMut, refVtxMut) && evals > 0U &&
                    cache.Stats().LargeRawHits == largeHitsBefore + 1U,
                "Phase 54B: 1-vertex mutation must miss LargeRawSpanMemo and re-evaluate");

        // Negative 3: mutate 1 read uniform -> MUST miss LargeRawSpanMemo and match reference.
        lgFloats[80][0] = 0.9F;
        evals = 0U;
        const auto refUniMut = ReferenceMeasureDrawNdcBounds(lgSt, mem, lgSv, defaults, pos0);
        const auto lgUniMut = cache.Measure(lgRegs, lgSt, mem, lgSv, defaults, pos0, 504U, &evals);
        Require(lgUniMut.Valid && BitExactBounds(lgUniMut, refUniMut) && evals > 0U &&
                    cache.Stats().LargeRawHits == largeHitsBefore + 1U,
                "Phase 54B: 1-uniform mutation must miss LargeRawSpanMemo and re-evaluate");
    }
}

void RunDecodedStateForwardingTests() {
    struct FakePagedRegs {
        uint64_t SlabId = 1U;
        std::array<uint16_t, 24> Slots{};
        [[nodiscard]] uint64_t ImmutableSlabId() const noexcept { return SlabId; }
        [[nodiscard]] uint16_t PageSlot(size_t page) const noexcept {
            return page < Slots.size() ? Slots[page] : 0U;
        }
    };

    struct FakeQueue {
        const TestDrawState* NextState = nullptr;
        uint32_t PredecodedSubmits = 0U;
        uint32_t FreshSubmits = 0U;
        uint32_t LastSubmittedTag = 0U;

        void SetNextDrawDecodedState(const TestDrawState* st) noexcept {
            NextState = st;
        }

        void SubmitDraw(uint32_t fallbackTag) noexcept {
            const TestDrawState* consumed = NextState;
            NextState = nullptr;
            if (consumed != nullptr) {
                ++PredecodedSubmits;
                LastSubmittedTag = consumed->Tag;
            } else {
                ++FreshSubmits;
                LastSubmittedTag = fallbackTag;
            }
        }
    };

    DecodedStateTracker<TestDrawState> tracker;
    FakeQueue queue;
    FakePagedRegs paged{};
    for (size_t i = 0U; i < paged.Slots.size(); ++i) {
        paged.Slots[i] = static_cast<uint16_t>(i + 1U);
    }

    uint8_t lastDirtyMask = 0U;
    uint32_t decodeCalls = 0U;
    bool failNextDecode = false;
    uint32_t nextTag = 100U;

    auto decodeFull = [&](TestDrawState& st) -> bool {
        ++decodeCalls;
        lastDirtyMask = kDirtyAll;
        if (failNextDecode) return false;
        st.Tag = nextTag;
        return true;
    };
    auto decodePartial = [&](uint8_t dirty, TestDrawState& st) -> bool {
        ++decodeCalls;
        lastDirtyMask = dirty;
        if (failNextDecode) return false;
        st.Tag = nextTag;
        return true;
    };

    // 1. Unmeasured draw: tracker never decoded -> queue receives nullptr (fresh decode).
    tracker.BeginDraw();
    tracker.ApplyForNextSubmit(queue);
    queue.SubmitDraw(1U);
    Require(queue.FreshSubmits == 1U && queue.PredecodedSubmits == 0U &&
                queue.LastSubmittedTag == 1U,
            "unmeasured draw must not pass predecoded state");

    // 2. Measured unmodified draw (cold): decodes kDirtyAll and forwards &state.
    tracker.BeginDraw();
    nextTag = 101U;
    Require(tracker.EnsureDecoded(&paged, false, decodeFull, decodePartial),
            "first paged decode succeeds");
    Require(lastDirtyMask == kDirtyAll && decodeCalls == 1U,
            "first decode must mark all dirty groups");
    tracker.ApplyForNextSubmit(queue);
    queue.SubmitDraw(999U);
    Require(queue.PredecodedSubmits == 1U && queue.LastSubmittedTag == 101U &&
                queue.NextState == nullptr,
            "measured unmodified draw must forward SetNextDrawDecodedState(&state)");

    // 3. Identical pages with Indexed changed -> 0 decode calls, Indexed updated, forwards &state.
    tracker.BeginDraw();
    Require(tracker.EnsureDecoded(&paged, true, decodeFull, decodePartial),
            "unchanged pages reuse cached decoded state");
    Require(decodeCalls == 1U && tracker.State().VertexInput.Indexed,
            "unchanged pages must skip partial decode while updating Indexed flag");
    tracker.ApplyForNextSubmit(queue);
    queue.SubmitDraw(999U);
    Require(queue.PredecodedSubmits == 2U && queue.LastSubmittedTag == 101U,
            "reused decoded state must still forward cleanly");

    // 4. Only page 17 changed -> only kDirtyVertexPage17 decoded.
    tracker.BeginDraw();
    paged.Slots[17U] = 99U;
    nextTag = 102U;
    Require(tracker.EnsureDecoded(&paged, true, decodeFull, decodePartial),
            "page-17 partial decode succeeds");
    Require(decodeCalls == 2U && lastDirtyMask == kDirtyVertexPage17,
            "page-17 change must decode only kDirtyVertexPage17");
    // Page 16 change implies both page 16 and page 17 (kDirtyVertexInput).
    tracker.BeginDraw();
    paged.Slots[16U] = 88U;
    nextTag = 103U;
    Require(tracker.EnsureDecoded(&paged, false, decodeFull, decodePartial),
            "page-16 partial decode succeeds");
    Require(decodeCalls == 3U && lastDirtyMask == kDirtyVertexInput,
            "page-16 change must decode full kDirtyVertexInput");
    tracker.ApplyForNextSubmit(queue);
    queue.SubmitDraw(999U);
    Require(queue.PredecodedSubmits == 3U && queue.LastSubmittedTag == 103U,
            "partial-decoded state must forward cleanly");

    // 5. Dropped/skipped draw: decoded then cancelled -> MUST NOT leak into next draw!
    tracker.BeginDraw();
    paged.Slots[4U] = 77U;
    nextTag = 104U;
    Require(tracker.EnsureDecoded(&paged, false, decodeFull, decodePartial),
            "dropped draw decode succeeds");
    Require(lastDirtyMask == kDirtyTextures, "page-4 change must decode kDirtyTextures");
    tracker.CancelDraw(queue);
    Require(queue.NextState == nullptr && !tracker.CurrentValid(),
            "CancelDraw must clear queued decoded state pointer");
    // Following unmeasured draw must decode fresh (not receive tag 104!).
    tracker.BeginDraw();
    tracker.ApplyForNextSubmit(queue);
    queue.SubmitDraw(200U);
    Require(queue.FreshSubmits == 2U && queue.LastSubmittedTag == 200U,
            "dropped draw must never leak decoded state into subsequent draw");

    // 6. Mutated / invalidated draw: InvalidateCurrentDraw prevents forwarding corrupted state.
    tracker.BeginDraw();
    Require(tracker.EnsureDecoded(&paged, false, decodeFull, decodePartial),
            "mutated draw decode succeeds");
    tracker.InvalidateCurrentDraw();
    tracker.ApplyForNextSubmit(queue);
    queue.SubmitDraw(201U);
    Require(queue.FreshSubmits == 3U && queue.LastSubmittedTag == 201U,
            "invalidated draw must not forward decoded state");

    // 7. Failed decode invalidates both current draw and partial cache (next decode is kDirtyAll).
    tracker.BeginDraw();
    paged.Slots[8U] = 66U;
    failNextDecode = true;
    Require(!tracker.EnsureDecoded(&paged, false, decodeFull, decodePartial),
            "failing decode returns false");
    Require(!tracker.CurrentValid() && !tracker.CacheValid(),
            "failed decode must invalidate both current draw and page-id cache");
    tracker.ApplyForNextSubmit(queue);
    queue.SubmitDraw(202U);
    Require(queue.FreshSubmits == 4U && queue.LastSubmittedTag == 202U,
            "failed decode must not forward predecoded state");
    failNextDecode = false;
    tracker.BeginDraw();
    nextTag = 105U;
    Require(tracker.EnsureDecoded(&paged, false, decodeFull, decodePartial),
            "decode after failure recovers cleanly");
    Require(lastDirtyMask == kDirtyAll,
            "decode after failure must perform full kDirtyAll decode");

    // 8. Reset() clears both current draw validity and page-id cache.
    tracker.Reset();
    Require(!tracker.CurrentValid() && !tracker.CacheValid(),
            "Reset() must clear decoded state tracker");
    tracker.BeginDraw();
    nextTag = 106U;
    Require(tracker.EnsureDecoded(&paged, false, decodeFull, decodePartial),
            "decode after Reset() succeeds");
    Require(lastDirtyMask == kDirtyAll, "decode after Reset() must decode kDirtyAll");
}

} // namespace WidescreenMeasureTests

} // namespace

int main() {
    // 1. EUR/JPN and USA builds both patch vtable[0], widen right during
    //    ClippingDirector::execute, and restore exact 400.0f bits on return.
    for (size_t idx = 0; idx < CtrWidescreenFrustum::kKnownBuilds.size(); ++idx) {
        const auto& build = CtrWidescreenFrustum::kKnownBuilds[idx];
        FakeMemory mem = MakeBuildImage(idx);
        CtrWidescreenFrustum hook;

        const float factor = 16.0F / 15.0F;
        hook.Update(mem, factor);
        Require(hook.GetStats().SignatureMatches, "known build signature matched");
        Require(hook.GetStats().Patched, "vtable patched when wideFactor > 1");
        Require(hook.GetStats().PatchWrites == 1U, "exactly one patch write");
        Require(mem.Words[build.VtableSlot] == CtrWidescreenFrustum::kPreHookPc,
                "vtable slot redirected to kPreHookPc");

        // Second Update with same factor is a no-op.
        hook.Update(mem, factor);
        Require(hook.GetStats().PatchWrites == 1U, "idempotent update does not rewrite vtable");

        // Pre-hook execution.
        FakeGuestState state{};
        state.r[0] = 0x15920000U; // ClippingDirector*
        state.r[13] = kStackTop;
        state.r[14] = kCallerLr;
        state.r[15] = CtrWidescreenFrustum::kPreHookPc;

        uint32_t nextPc = 0U;
        Require(hook.ExecuteHook(CtrWidescreenFrustum::kPreHookPc, state, mem, &nextPc),
                "pre-hook handled");
        Require(nextPc == build.ExecutePc && state.r[15] == build.ExecutePc,
                "pre-hook branches to real ClippingDirector::execute");
        Require(state.r[14] == CtrWidescreenFrustum::kPostHookPc,
                "pre-hook sets lr to kPostHookPc");
        Require(state.r[13] == kStackTop - CtrWidescreenFrustum::kFrameBytes,
                "pre-hook pushes 16-byte aligned guest frame");
        Require((state.r[13] & 7U) == 0U, "guest stack stays 8-byte AAPCS aligned");

        const float widenedRight = std::bit_cast<float>(
            mem.Words[kTopDisplay + CtrWidescreenFrustum::kTopDisplayRightOffset]);
        const float expectedRight =
            400.0F * factor * CtrWidescreenFrustum::kShadowOverscanFactor;
        Require(std::fabs(widenedRight - expectedRight) < 1.0e-3F,
                "TopDisplay.right widened by wideFactor * kShadowOverscanFactor inside ClippingDirector::execute");
        Require(widenedRight > 400.0F * factor,
                "TopDisplay.right includes horizontal shadow overscan beyond exact 16:9");

        // Post-hook execution (simulates ClippingDirector::execute returning via lr).
        state.r[15] = CtrWidescreenFrustum::kPostHookPc;
        Require(hook.ExecuteHook(CtrWidescreenFrustum::kPostHookPc, state, mem, &nextPc),
                "post-hook handled");
        Require(nextPc == kCallerLr && state.r[15] == kCallerLr,
                "post-hook returns to original caller lr");
        Require(state.r[13] == kStackTop, "post-hook restores original sp");
        Require(mem.Words[kTopDisplay + CtrWidescreenFrustum::kTopDisplayRightOffset] ==
                    std::bit_cast<uint32_t>(400.0F),
                "post-hook restores exact 400.0f bits");
        Require(hook.GetStats().HookCalls == 1U && hook.GetStats().HookReturns == 1U,
                "hook call and return counters incremented");

        // Disabling widescreen restores the original vtable slot.
        hook.Update(mem, 1.0F);
        Require(!hook.GetStats().Patched, "unpatched when wideFactor == 1");
        Require(mem.Words[build.VtableSlot] == build.ExecutePc,
                "original vtable slot restored");
    }

    // 2. Savestate reload: restored memory containing kPreHookPc is recognized
    //    and cleanly restored if widescreen is now off.
    {
        FakeMemory mem = MakeBuildImage(0U);
        const auto& build = CtrWidescreenFrustum::kKnownBuilds[0];
        mem.Words[build.VtableSlot] = CtrWidescreenFrustum::kPreHookPc;
        CtrWidescreenFrustum hook;
        hook.Update(mem, 1.0F);
        Require(hook.GetStats().SignatureMatches, "already-patched image still matches build");
        Require(mem.Words[build.VtableSlot] == build.ExecutePc,
                "stale kPreHookPc restored to ExecutePc when widescreen is off");
    }

    // 3. Unknown / other-game image is never modified.
    {
        FakeMemory mem;
        mem.Words[0x003D6600U] = 0xDEADBEEFU;
        CtrWidescreenFrustum hook;
        hook.Update(mem, 16.0F / 15.0F);
        Require(!hook.GetStats().SignatureMatches && !hook.GetStats().Patched,
                "unknown title stays unpatched");
        Require(mem.Words[0x003D6600U] == 0xDEADBEEFU, "unknown title memory untouched");
    }

    // 4. Null TopDisplay pointer (early boot) passes straight through without stack push.
    {
        FakeMemory mem = MakeBuildImage(0U);
        const auto& build = CtrWidescreenFrustum::kKnownBuilds[0];
        mem.Words[build.TopDisplayGlobalPtr] = 0U;
        CtrWidescreenFrustum hook;
        hook.Update(mem, 16.0F / 15.0F);
        FakeGuestState state{};
        state.r[13] = kStackTop;
        state.r[14] = kCallerLr;
        uint32_t nextPc = 0U;
        Require(hook.ExecuteHook(CtrWidescreenFrustum::kPreHookPc, state, mem, &nextPc),
                "passthrough handled");
        Require(nextPc == build.ExecutePc && state.r[13] == kStackTop && state.r[14] == kCallerLr,
                "passthrough preserves sp and lr");
        Require(hook.GetStats().PassthroughCalls == 1U, "passthrough counter incremented");
    }

    // 5. Zoomed-out (Far / Very far) 3-axis frustum expansion via
    //    sead::FrustumProjection::vtable[3] (kAfterFrustumUpdatePc): widens
    //    tanHalfFovX, tanHalfFovY, recomputes secants, scales mFar, ignores
    //    unrelated callers, and restores both vtables cleanly on disable.
    for (size_t idx = 0; idx < CtrWidescreenFrustum::kKnownBuilds.size(); ++idx) {
        const auto& build = CtrWidescreenFrustum::kKnownBuilds[idx];
        FakeMemory mem = MakeBuildImage(idx);
        constexpr uint32_t kSceneHolder = 0x15902000U;
        constexpr uint32_t kCamHolder = 0x15903000U;
        constexpr uint32_t kStereoCam = 0x15904000U;
        constexpr uint32_t kClippingJudge = 0x15905000U;
        constexpr uint32_t kFrustum = 0x15906000U;
        mem.Words[kTopDisplay + CtrWidescreenFrustum::kAppSceneHolderOffset] = kSceneHolder;
        mem.Words[kSceneHolder + CtrWidescreenFrustum::kSceneCameraHolderOffset] = kCamHolder;
        mem.Words[kCamHolder + CtrWidescreenFrustum::kCameraHolderStereoCamOffset] = kStereoCam;
        mem.Words[kStereoCam + 0U] = build.FrustumProjVtable;
        mem.Words[kStereoCam + 4U] = 0U;
        mem.Words[kClippingJudge + 0U] = kFrustum;
        mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumTanHalfFovXOffset] = std::bit_cast<uint32_t>(0.55F);
        mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumSecHalfFovXOffset] = std::bit_cast<uint32_t>(std::sqrt(1.0F + 0.55F * 0.55F));
        mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumTanHalfFovYOffset] = std::bit_cast<uint32_t>(0.33F);
        mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumSecHalfFovYOffset] = std::bit_cast<uint32_t>(std::sqrt(1.0F + 0.33F * 0.33F));
        mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumNearOffset] = std::bit_cast<uint32_t>(300.0F);
        mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumFarOffset] = std::bit_cast<uint32_t>(2000.0F);

        CtrWidescreenFrustum hook;
        const float horiz = (16.0F / 15.0F) / 0.78F;
        const float vert = 1.0F / 0.78F;
        const float farMul = 1.84F;
        hook.Update(mem, horiz, vert, farMul);
        Require(hook.GetStats().Patched && hook.GetStats().FrustumHookPatched,
                "both vtables patched when zoomed out");
        Require(mem.Words[build.FrustumProjVtableSlot3] == CtrWidescreenFrustum::kAfterFrustumUpdatePc,
                "FrustumProjection::vtable[3] redirected to kAfterFrustumUpdatePc");

        // Pre-hook marks stereoCam->mDeviceDirty (+0x05) without touching TopDisplay.right.
        FakeGuestState state{};
        state.r[13] = kStackTop;
        state.r[14] = kCallerLr;
        uint32_t nextPc = 0U;
        Require(hook.ExecuteHook(CtrWidescreenFrustum::kPreHookPc, state, mem, &nextPc),
                "zoomed-out pre-hook handled");
        Require(nextPc == build.ExecutePc && state.r[13] == kStackTop && state.r[14] == kCallerLr,
                "zoomed-out pre-hook tail-branches without stack frame");
        Require((mem.Words[kStereoCam + 4U] & 0x00000100U) != 0U,
                "zoomed-out pre-hook marks stereoCam mDeviceDirty");
        Require(mem.Words[kTopDisplay + CtrWidescreenFrustum::kTopDisplayRightOffset] ==
                    std::bit_cast<uint32_t>(400.0F),
                "TopDisplay.right stays untouched to avoid double-scaling tanHalfFovX");

        // Unrelated caller of vtable[3] passes straight through without mutating mFrustum.
        FakeGuestState other{};
        other.r[13] = kStackTop - 16U;
        other.r[14] = 0x00123456U;
        mem.Words[other.r[13] + 0U] = kClippingJudge;
        mem.Words[other.r[13] + 12U] = 0x00123456U;
        Require(hook.ExecuteHook(CtrWidescreenFrustum::kAfterFrustumUpdatePc, other, mem, &nextPc),
                "unrelated vtable[3] caller handled");
        Require(nextPc == build.DoUpdateDeviceMatrixPc && hook.GetStats().FrustumPatchCalls == 0U,
                "unrelated caller tail-branches without patching mFrustum");

        // ClippingJudge::update -> getDeviceProjMatrix caller patches tanX/secX/tanY/secY/mFar.
        FakeGuestState judge{};
        judge.r[13] = kStackTop - 16U;
        judge.r[14] = build.GetDeviceProjRetPc;
        mem.Words[judge.r[13] + 0U] = kClippingJudge;
        mem.Words[judge.r[13] + 12U] = build.JudgeUpdateAfterProjPc;
        Require(hook.ExecuteHook(CtrWidescreenFrustum::kAfterFrustumUpdatePc, judge, mem, &nextPc),
                "ClippingJudge vtable[3] caller handled");
        Require(nextPc == build.DoUpdateDeviceMatrixPc && hook.GetStats().FrustumPatchCalls == 1U,
                "ClippingJudge caller patches mFrustum and tail-branches to DoUpdateDeviceMatrix");
        const float expectedTanX = 0.55F * horiz * CtrWidescreenFrustum::kShadowOverscanFactor;
        const float expectedTanY = 0.33F * vert * CtrWidescreenFrustum::kVerticalShadowOverscanFactor;
        Require(std::fabs(std::bit_cast<float>(mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumTanHalfFovXOffset]) - expectedTanX) < 1e-4F,
                "tanHalfFovX scaled");
        Require(std::fabs(std::bit_cast<float>(mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumSecHalfFovXOffset]) - std::sqrt(1.0F + expectedTanX * expectedTanX)) < 1e-4F,
                "secHalfFovX recomputed");
        Require(std::fabs(std::bit_cast<float>(mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumTanHalfFovYOffset]) - expectedTanY) < 1e-4F,
                "tanHalfFovY scaled");
        Require(std::fabs(std::bit_cast<float>(mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumSecHalfFovYOffset]) - std::sqrt(1.0F + expectedTanY * expectedTanY)) < 1e-4F,
                "secHalfFovY recomputed");
        Require(std::fabs(std::bit_cast<float>(mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumFarOffset]) - 2000.0F * farMul) < 1e-2F,
                "mFar scaled");

        // Returning to Normal (vert=1, far=1) unpatches vtable[3] while keeping 16:9 vtable[0].
        hook.Update(mem, 16.0F / 15.0F, 1.0F, 1.0F);
        Require(hook.GetStats().Patched && !hook.GetStats().FrustumHookPatched,
                "vtable[3] unpatched when vert/far return to 1.0");
        Require(mem.Words[build.FrustumProjVtableSlot3] == build.DoUpdateDeviceMatrixPc,
                "original FrustumProjection::vtable[3] restored");

        // Course extended far-clip (4.5x Normal -> 9000, 6.0x zoomed -> 12000) patches mFar cleanly.
        for (const float extFar : {4.5F, 6.0F}) {
            mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumFarOffset] = std::bit_cast<uint32_t>(2000.0F);
            mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumTanHalfFovYOffset] = std::bit_cast<uint32_t>(0.33F);
            hook.Update(mem, 16.0F / 15.0F, 1.0F, extFar);
            Require(hook.GetStats().FrustumHookPatched &&
                        std::fabs(hook.GetStats().FarFactor - extFar) < 1e-4F,
                    "extended course farFactor accepted");
            FakeGuestState extJudge{};
            extJudge.r[13] = kStackTop - 16U;
            extJudge.r[14] = build.GetDeviceProjRetPc;
            mem.Words[extJudge.r[13] + 0U] = kClippingJudge;
            mem.Words[extJudge.r[13] + 12U] = build.JudgeUpdateAfterProjPc;
            Require(hook.ExecuteHook(CtrWidescreenFrustum::kAfterFrustumUpdatePc, extJudge, mem, &nextPc),
                    "extended farFactor ClippingJudge call handled");
            Require(std::fabs(std::bit_cast<float>(mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumFarOffset]) -
                              2000.0F * extFar) < 1e-1F,
                    "extended farFactor writes expected mFar");
            // Normal camera distance, no tilt: the view still gets the margin
            // above and below that keeps floor shadows of actors just off the
            // top or bottom edge drawn.
            const float overscanTanY = 0.33F * CtrWidescreenFrustum::kVerticalShadowOverscanFactor;
            Require(std::fabs(std::bit_cast<float>(mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumTanHalfFovYOffset]) -
                              overscanTanY) < 1e-4F,
                    "course frustum hook applies the vertical shadow overscan at vertFactor 1");
            Require(std::fabs(std::bit_cast<float>(mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumSecHalfFovYOffset]) -
                              std::sqrt(1.0F + overscanTanY * overscanTanY)) < 1e-4F,
                    "vertical shadow overscan recomputes secHalfFovY");
        }
        // Outside the frustum hook (menus, world map) the vertical extent is native.
        hook.Update(mem, 16.0F / 15.0F, 1.0F, 1.0F);
        Require(hook.GetStats().VertFactor == 1.0F, "no vertical overscan without the frustum hook");
        // Heavy scene (shadow margin gate closed): exactly the v0.3.0 extents.
        hook.Update(mem, 16.0F / 15.0F, 1.0F, 6.5F, false);
        Require(hook.GetStats().FrustumHookPatched && hook.GetStats().VertFactor == 1.0F,
                "gate closed: native vertical extent at normal camera distance");
        hook.Update(mem, 16.0F / 15.0F, 1.25F, 6.5F, false);
        Require(std::fabs(hook.GetStats().VertFactor - 1.25F * CtrWidescreenFrustum::kShadowOverscanFactor) < 1e-5F,
                "gate closed: a zoomed-out camera keeps its own margin");
        hook.Update(mem, 16.0F / 15.0F, 1.25F, 6.5F, true);
        Require(std::fabs(hook.GetStats().VertFactor - 1.25F * CtrWidescreenFrustum::kVerticalShadowOverscanFactor) < 1e-5F,
                "gate open: the larger shadow margin applies to a zoomed-out camera");
        hook.Update(mem, 16.0F / 15.0F, 1.0F, 1.0F);
    }

    // v0.3.1 shadow margin gate: on in light scenes, off in heavy vistas, no flutter.
    {
        using Sm3dlNativeGame::CtrShadowMarginGate;
        CtrShadowMarginGate gate;
        Require(gate.Enabled(), "shadow margin starts enabled");
        uint64_t total = 0U;
        const auto run = [&](uint32_t refreshes, uint32_t drawsPerRefresh) {
            for (uint32_t i = 0U; i < refreshes; ++i) {
                total += drawsPerRefresh;
                gate.Observe(total);
            }
        };
        run(240U, 120U);
        Require(gate.Enabled() && gate.Switches() == 0U, "light scene keeps the margin");
        // 30 fps game: draws arrive every other 60 Hz refresh; the window mean is what counts.
        // 360 draws/step = 180 draws/refresh stays under the 220/refresh disable threshold.
        for (uint32_t i = 0U; i < 240U; ++i) {
            total += (i & 1U) != 0U ? 360U : 0U;
            gate.Observe(total);
        }
        Require(gate.Enabled(), "180 draws per refresh on average stays under the off threshold");
        // World 1-1 opening vista (~595 draws/step = 297.5 draws/refresh) drops the margin.
        for (uint32_t i = 0U; i < 64U; ++i) {
            total += (i & 1U) != 0U ? 595U : 0U;
            gate.Observe(total);
        }
        Require(!gate.Enabled() && gate.Switches() == 1U, "heavy 595-draw/step vista drops the margin");
        // Without the margin the same view draws ~14% less (~255/refresh): still above 110/refresh.
        run(600U, 255U);
        Require(!gate.Enabled() && gate.Switches() == 1U, "no flutter: the lighter picture does not re-enable it");
        run(16U, 100U);
        Require(gate.Enabled() && gate.Switches() == 2U, "a light picture (<110) re-enables the margin");
        // An immediate >220 blow-up aborts in the first full 8-refresh window (well below 60) and tightens the flap latch.
        run(16U, 300U);
        Require(!gate.Enabled() && gate.Switches() == 3U && gate.FlapLatchThreshold() <= 75.5F,
                "immediate >220 blow-up aborts in 1 window and tightens the flap latch");
        // While latched at 75.0, 100 stays disabled even past the 180-refresh hold.
        run(240U, 100U);
        Require(!gate.Enabled() && gate.Switches() == 3U, "latched vista does not re-enable above tightened threshold");
        // Dropping below 75 re-enables once hold has cleared, and 180 stable refreshes clear the latch back to 110.0.
        run(16U, 70U);
        Require(gate.Enabled(), "light room below latch re-enables smoothly");
        run(180U, 70U);
        Require(gate.Enabled() && std::fabs(gate.FlapLatchThreshold() - CtrShadowMarginGate::kEnableBelowDrawsPerRefresh) < 1e-4F,
                "180 stable refreshes clear latch back to default 110.0");
        const uint64_t switchesBefore = gate.Switches();
        // With the margin the same view draws ~14% more (~160->182/refresh): still under 220/refresh.
        run(600U, 182U);
        Require(gate.Enabled() && gate.Switches() == switchesBefore, "no flutter after re-enabling");
        // A state load rewinds the counter: the window restarts, nothing switches.
        gate.Observe(5U);
        run(7U, 9000U);
        Require(gate.Enabled(), "a rewound counter restarts the window");
        gate.Reset();
        Require(gate.Enabled() && gate.Switches() == 0U, "reset returns to the initial state");

        // Course entry starts lean on frame 0 so heavy opening vistas never pay
        // +14% vertical shadow overscan or 6.5x far-clip during the first 8 refreshes.
        total = 1000U;
        gate.Observe(total);
        gate.NotifyCourseEntry();
        Require(!gate.Enabled() && gate.Switches() == 0U,
                "course entry disables shadow margin immediately without counting a switch");
        run(16U, 100U);
        Require(!gate.Enabled(), "course entry stays lean during the brief opening hold");
        run(24U, 100U);
        Require(gate.Enabled(), "light course (<110) smoothly re-enables shadow margin after opening hold");
        gate.NotifyCourseEntry();
        run(48U, 280U);
        Require(!gate.Enabled(), "heavy opening vista stays lean past the course-entry hold");

        // (a) Course-entry intro guard: 11s (660 refreshes) of dark fade / title card / flyover
        // at 45 draws/refresh (< 60) must NOT burn NotifyCourseEntry()'s hold before gameplay frame 1!
        gate.Reset();
        total = 0U;
        gate.Observe(total);
        gate.NotifyCourseEntry();
        run(660U, 45U);
        Require(!gate.Enabled() && gate.Switches() == 0U,
                "11s low-draw intro (<60 draws/refresh) must not burn course-entry hold or enable sm=1");
        // Gameplay frame 1 jumps to 128 draws/refresh (5-Castle): with kEnableBelow=110.0F
        // (exact 2:1 ratio with 220), 5-Castle NEVER even probes sm=1 (0 switches, 0 enabled refreshes)!
        uint32_t castleEnabledRefreshes = 0U;
        for (uint32_t i = 0U; i < 1800U; ++i) {
            total += gate.Enabled() ? 259U : 128U;
            gate.Observe(total);
            if (gate.Enabled()) {
                ++castleEnabledRefreshes;
            }
        }
        Require(!gate.Enabled() && gate.Switches() == 0U && castleEnabledRefreshes == 0U,
                "5-Castle 128<->259 vista stays sm=0 with zero initial probe and zero oscillation");

        // (b) Borderline vista below 110 (100 off <-> 240 on): latches cleanly at 100*0.75=75.0
        // after at most 1 short 8-refresh probe and NEVER oscillates again over 30s (1800 refreshes).
        gate.Reset();
        total = 0U;
        gate.Observe(total);
        gate.NotifyCourseEntry();
        uint32_t enabledRefreshes = 0U;
        for (uint32_t i = 0U; i < 1800U; ++i) {
            total += gate.Enabled() ? 240U : 100U;
            gate.Observe(total);
            if (gate.Enabled()) {
                ++enabledRefreshes;
            }
        }
        Require(!gate.Enabled() && gate.Switches() == 2U && enabledRefreshes <= 8U &&
                    std::fabs(gate.FlapLatchThreshold() - 75.0F) < 0.5F,
                "borderline 100<->240 vista latches at ~75 draws/refresh after 1 short 8-refresh probe with zero oscillation");

        // (c) Walking from the latched vista to a light room (< 75, e.g. 65 draws/refresh)
        // re-enables smoothly and clears the latch back to 110 after 180 stable refreshes.
        run(200U, 65U);
        Require(gate.Enabled(), "walking into <75 light room re-enables shadow margin");
        run(180U, 80U);
        Require(gate.Enabled() &&
                    std::fabs(gate.FlapLatchThreshold() - CtrShadowMarginGate::kEnableBelowDrawsPerRefresh) < 1e-4F,
                "180 stable refreshes clear the flap latch back to default 110.0");

        // Flap backoff + latch: 104 off <-> 250 on must never oscillate at 1 Hz.
        gate.Reset();
        total = 0U;
        uint32_t maxConsecutiveDisabled = 0U;
        uint32_t curDisabled = 0U;
        for (uint32_t i = 0U; i < 900U; ++i) {
            total += gate.Enabled() ? 250U : 104U;
            gate.Observe(total);
            if (!gate.Enabled()) {
                ++curDisabled;
                if (curDisabled > maxConsecutiveDisabled) maxConsecutiveDisabled = curDisabled;
            } else {
                curDisabled = 0U;
            }
        }
        Require(gate.Switches() <= 3U &&
                    maxConsecutiveDisabled >= CtrShadowMarginGate::kMaxDisableHoldRefreshes,
                "flapping vista (104 off <-> 250 on) latches after one 8-refresh probe and never flaps");

        // Wave 22-GlassLightTree Fix 2: HeavyVistaConfirmed() stays false on
        // light course entries (< 110 draws/refresh) and normal gameplay, turns
        // true only on observed heavy draw pressure (> 220 while enabled, or
        // >= 110 on a heavy opening vista), and clears when returning to light play.
        gate.Reset();
        total = 0U;
        Require(!gate.HeavyVistaConfirmed(), "HeavyVistaConfirmed starts false after Reset");
        gate.Observe(total);
        // Light & medium normal play (120 and 180 draws/refresh while enabled) never caps far-clip.
        run(120U, 120U);
        Require(gate.Enabled() && !gate.HeavyVistaConfirmed(),
                "HeavyVistaConfirmed stays false during 120 draws/refresh normal play");
        run(120U, 180U);
        Require(gate.Enabled() && !gate.HeavyVistaConfirmed(),
                "HeavyVistaConfirmed stays false during 180 draws/refresh medium play");
        // Light course entry (< 110 draws/refresh, e.g. Night Forest at 90 draws/refresh):
        // low-draw intro + opening hold + re-enable never engage HeavyVistaConfirmed().
        gate.NotifyCourseEntry();
        Require(!gate.Enabled() && !gate.HeavyVistaConfirmed(),
                "NotifyCourseEntry resets HeavyVistaConfirmed to false");
        run(120U, 45U);
        Require(!gate.Enabled() && !gate.HeavyVistaConfirmed(),
                "low-draw intro (<60) keeps HeavyVistaConfirmed false");
        run(16U, 90U);
        Require(!gate.Enabled() && !gate.HeavyVistaConfirmed(),
                "light course entry (<110) keeps HeavyVistaConfirmed false throughout opening hold");
        run(16U, 90U);
        Require(gate.Enabled() && !gate.HeavyVistaConfirmed(),
                "light course entry smoothly enables shadow margin with HeavyVistaConfirmed still false");

        // Heavy opening vista (>= 110 draws/refresh on entry, e.g. 128 draws/refresh):
        // caps on the first 8-refresh gameplay window and clears when returning to light play.
        gate.NotifyCourseEntry();
        Require(!gate.HeavyVistaConfirmed(), "HeavyVistaConfirmed starts false on new course entry");
        run(8U, 128U);
        Require(!gate.Enabled() && gate.HeavyVistaConfirmed(),
                "heavy opening vista (>=110 draws/refresh) sets HeavyVistaConfirmed on first 8-refresh window");
        run(40U, 128U);
        Require(!gate.Enabled() && gate.HeavyVistaConfirmed(),
                "heavy opening vista stays far-capped while >=110 draws/refresh");
        run(16U, 90U);
        Require(gate.Enabled() && !gate.HeavyVistaConfirmed(),
                "returning to light play (<110) clears HeavyVistaConfirmed when shadow margin re-enables");

        // Mid-course transition after stable light play into a heavy vista
        // (> 220 draws/refresh while enabled) sets HeavyVistaConfirmed, and
        // returning to light play (< 110) clears it once the 60-refresh hold ends.
        run(180U, 90U);
        run(16U, 280U);
        Require(!gate.Enabled() && gate.HeavyVistaConfirmed(),
                "mid-course >220 draws/refresh vista engages HeavyVistaConfirmed");
        run(64U, 200U);
        Require(!gate.Enabled() && gate.HeavyVistaConfirmed(),
                "HeavyVistaConfirmed remains true while hold/load keeps shadow margin off");
        run(16U, 90U);
        Require(gate.Enabled() && !gate.HeavyVistaConfirmed(),
                "HeavyVistaConfirmed clears once light play re-enables shadow margin");

        // Borderline flapping vista (100 off <-> 240 on) stays far-capped while latched at ~75,
        // and clears when walking into a <75 light room.
        gate.Reset();
        total = 0U;
        gate.Observe(total);
        gate.NotifyCourseEntry();
        for (uint32_t i = 0U; i < 120U; ++i) {
            total += gate.Enabled() ? 240U : 100U;
            gate.Observe(total);
        }
        Require(!gate.Enabled() && gate.HeavyVistaConfirmed(),
                "latched 100<->240 vista stays HeavyVistaConfirmed even at 100 draws/refresh");
        run(200U, 65U);
        Require(gate.Enabled() && !gate.HeavyVistaConfirmed(),
                "walking from latched vista to <75 light room clears HeavyVistaConfirmed");
        gate.Reset();
        Require(!gate.HeavyVistaConfirmed(), "Reset clears HeavyVistaConfirmed");

        // The course far-clip never depends on the shadow margin gate: a normal
        // open course (110-160 draws/refresh, which confirms a heavy vista after
        // course entry) and a heavy scene (> 220 draws/refresh, which drops the
        // margin) both keep the full 6.5x far-clip at Normal zoom.
        using Sm3dlNativeGame::CtrCourseFarFactor;
        const auto approx = [](float a, float b) { return std::fabs(a - b) < 1.0e-4F; };
        Require(approx(Sm3dlNativeGame::kCourseFarFactor, 6.5F) && approx(Sm3dlNativeGame::kMaxFarFactor, 8.5F),
                "course far-clip constants are 6.5x (13000 units) and 8.5x (17000 units)");
        gate.Reset();
        total = 0U;
        run(16U, 90U);
        gate.NotifyCourseEntry();
        bool sawMarginOff = false;
        bool sawHeavyVista = false;
        bool farAlwaysFull = true;
        for (uint32_t r = 0U; r < 240U; ++r) {
            run(1U, 130U);
            sawMarginOff = sawMarginOff || !gate.Enabled();
            sawHeavyVista = sawHeavyVista || gate.HeavyVistaConfirmed();
            farAlwaysFull = farAlwaysFull && approx(CtrCourseFarFactor(true, true, 1.0F, 1.0F, 0.0F), 6.5F);
        }
        Require(sawMarginOff && sawHeavyVista,
                "normal open course at 130 draws/refresh confirms a heavy vista with the margin off");
        Require(farAlwaysFull, "course far-clip stays 6.5x while the gate confirms a heavy vista");
        gate.Reset();
        total = 0U;
        run(16U, 100U);
        Require(gate.Enabled(), "light course keeps the shadow margin on before the heavy scene");
        run(64U, 300U);
        Require(!gate.Enabled() && gate.HeavyVistaConfirmed(),
                "heavy scene (> 220 draws/refresh) drops the vertical shadow margin");
        Require(approx(CtrCourseFarFactor(true, true, 1.0F, 1.0F, 0.0F), 6.5F),
                "course far-clip stays 6.5x while the heavy scene has the margin off");
        run(120U, 60U);
        Require(gate.Enabled(), "the margin comes back on light play");
        Require(approx(CtrCourseFarFactor(true, true, 1.0F, 1.0F, 0.0F), 6.5F),
                "course far-clip stays 6.5x after the margin comes back");
        // Zoomed out or tilted views reach 8.5x; a slight tilt lies between.
        const float zoomOut = 1.0F / 0.8F;
        Require(approx(CtrCourseFarFactor(true, true, zoomOut, zoomOut, 0.0F), 8.5F),
                "zoomed-out course far-clip grows to 8.5x");
        Require(approx(CtrCourseFarFactor(true, true, 1.2F, 1.0F, 0.2F), 8.5F),
                "tilted course far-clip grows to 8.5x");
        const float slight = CtrCourseFarFactor(true, true, 1.05F, 1.0F, 0.05F);
        Require(slight > 6.5F && slight < 8.5F && approx(slight, 1.05F * 1.05F * 1.05F * 6.5F),
                "slightly tilted course far-clip lies between 6.5x and 8.5x");
        Require(approx(CtrCourseFarFactor(true, true, 0.5F, 1.0F, 0.0F), 6.5F),
                "course far-clip never drops under 6.5x");
        Require(approx(CtrCourseFarFactor(true, false, 1.0F, 1.0F, 0.0F), 1.0F),
                "outside a course the far-clip stays stock at Normal zoom");
        Require(approx(CtrCourseFarFactor(true, false, zoomOut, zoomOut, 0.0F), 8.5F),
                "outside a course a zoomed-out camera still widens the far-clip");
        Require(approx(CtrCourseFarFactor(false, true, 1.0F, 1.0F, 0.0F), 1.0F),
                "frustum expansion off keeps the stock far-clip");
    }

    WidescreenMeasureTests::RunFastNdcEquivalenceTests();
    WidescreenMeasureTests::RunMemoCacheAndInvalidationTests();
    WidescreenMeasureTests::RunDecodedStateForwardingTests();

    if (gFailures == 0) {
        std::printf("ctr_widescreen_frustum_tests: all passed\n");
    }
    return gFailures == 0 ? 0 : 1;
}
