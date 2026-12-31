#pragma once

// CPU evaluation of a PICA200 vertex program, for the few draws whose screen
// position the host needs before the GPU runs them (2D interface sprites of a
// title's lower screen: tens of vertices per frame). The GPU still draws every
// vertex with the translated shader; nothing here feeds rasterization.
//
// Encodings and behaviour follow 3dbrew's "Shader Instruction Set" page and
// were compared with Azahar's shader_interpreter.cpp:
//  - instruction formats 1, 1i, 1u, 1c, 2, 3, 5 and 5i, operand descriptors;
//  - relative addressing of float uniforms through a0.x, a0.y and aL: an
//    offset outside [-128, 127] is not applied, the sum is masked with 0x7F
//    and an index above 95 reads (1, 1, 1, 1);
//  - control flow with the three hardware stacks (CALL 4 deep, IF 8 deep,
//    LOOP 4 deep, the oldest entry is discarded on overflow), checked after
//    every instruction with the priority LOOP, IF, CALL, jump;
//  - inf * 0 = 0 in MUL, DP3, DP4, DPH and MAD.
// Where the two sources differ, 3dbrew's hardware observations are used:
// DST/DSTI are implemented (Azahar's interpreter leaves them out) and the
// comparison operators 6 and 7 are always true (Azahar leaves the flag as it
// was).
//
// Not modelled: the 24-bit float format (values are host floats, so results
// can differ in the last bits and subnormals are not flushed), LITP, the
// geometry shader opcodes EMIT and SETEMIT, and opcodes 3dbrew lists as
// unknown. Those opcodes, a program counter outside the program, BREAK with
// no LOOP open and a program that does not reach END within the step budget
// end the evaluation with Completed = false.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace Sm3dlNativeGame {

// Optional row tracking (the in-between sampler's 2D layer rule): for every
// register component, the float uniform rows its value was computed from.
// A uniform read through an address register also depends on the rows the
// address came from. A compare result used by a conditional branch, call,
// jump or break makes every later write depend on its rows as well (a
// conservative stand-in for the code it chose). After the run:
//  - Outputs: the rows of each output register component;
//  - Discrete: rows that reached an address register or a branch condition
//    (an index or a choice; blending such a row has no meaning);
//  - Read: every row the program read.
struct PicaVertexProgramCpuTaint {
    using Rows = std::array<uint64_t, 2>;
    std::array<std::array<Rows, 4>, 16> Outputs{};
    Rows Discrete{};
    Rows MovaDiscrete{};
    Rows Read{};
    Rows IndexedRead{};
    // Optional per-component row tracking (filled when TrackComponentMasks is set):
    // 4-bit masks per float uniform row 0..95 (bit c = component c in 0..3).
    // DiscreteComponents tracks MOVA address-register dependencies only;
    // PositionComponents / ColorComponents / NonColorComponents track pure
    // data-flow output dependencies without control-flow taint propagation.
    std::array<uint8_t, 96> DiscreteComponents{};
    std::array<uint8_t, 96> PositionComponents{};
    std::array<uint8_t, 96> ColorComponents{};
    std::array<uint8_t, 96> NonColorComponents{};
    bool ComponentMasksKnown = false;
    [[nodiscard]] bool operator==(const PicaVertexProgramCpuTaint&) const noexcept = default;
};

enum class PicaOutputComponentProvenanceKind : uint8_t {
    Unknown = 0,
    Unmapped = 1,
    Uniform = 2,
    Input = 3,
    InputTimesUniform = 4,
    UniformTimesUniform = 5,
    InputTimesTwoUniforms = 6,
    MinOfTwo = 7,
    MaxOfTwo = 8,
    UniformSum = 9,
    InputTimesUniformSum = 10,
};

enum class PicaOutputComponentUnknownWhy : uint8_t {
    None = 0,
    Gs = 1,
    Loop = 2,
    Branch = 3,
    Op = 4,
    Out = 5,
    NoFlat = 6,
};

struct PicaOutputGuard {
    uint8_t RowA = 0U;
    uint8_t CompA = 0U;
    uint8_t RowB = 0U;
    uint8_t CompB = 0U;
    uint8_t CmpOp = 0U;
    uint8_t Flags = 0U; // bit0: NegA, bit1: NegB, bit2: ExpectTrue

    [[nodiscard]] constexpr bool operator==(const PicaOutputGuard&) const noexcept = default;
};

struct PicaOutputSumTerm {
    uint8_t Row0 = 0U;
    uint8_t Comp0 = 0U;
    uint8_t Row1 = 0U;
    uint8_t Comp1 = 0U; // bits 0..1 = comp1, bit 7 = HasSecondFactor

    [[nodiscard]] constexpr bool operator==(const PicaOutputSumTerm&) const noexcept = default;
};

inline constexpr uint8_t kPicaOutputMaxGuards = 8U;
inline constexpr uint8_t kPicaOutputMaxSumTerms = 5U;

struct PicaOutputProvenanceValue {
    PicaOutputComponentProvenanceKind Kind =
        PicaOutputComponentProvenanceKind::Unknown;
    uint8_t InputReg = 0U;
    uint8_t InputComp = 0U;
    uint8_t UniformRow = 0U;
    uint8_t UniformComp = 0U;
    uint8_t Uniform2Row = 0U;
    uint8_t Uniform2Comp = 0U;
    PicaOutputComponentProvenanceKind Term0Kind =
        PicaOutputComponentProvenanceKind::Unknown;
    PicaOutputComponentProvenanceKind Term1Kind =
        PicaOutputComponentProvenanceKind::Unknown;
    uint8_t Term1InputReg = 0U;
    uint8_t Term1InputComp = 0U;
    uint8_t Term1UniformRow = 0U;
    uint8_t Term1UniformComp = 0U;
    uint8_t Term1Uniform2Row = 0U;
    uint8_t Term1Uniform2Comp = 0U;
    uint8_t FloorUniformRow = 0U;
    uint8_t FloorUniformComp = 0U;
    uint8_t CeilUniformRow = 0U;
    uint8_t CeilUniformComp = 0U;
    bool HasFloorUniform = false;
    bool HasCeilUniform = false;
    bool RequirePositive = false;
    PicaOutputComponentUnknownWhy UnknownWhy = PicaOutputComponentUnknownWhy::None;
    uint8_t SumTermCount = 0U;
    std::array<PicaOutputSumTerm, kPicaOutputMaxSumTerms> SumTerms{};

    [[nodiscard]] constexpr bool operator==(
        const PicaOutputProvenanceValue&) const noexcept = default;
};

struct PicaOutputComponentProvenance : PicaOutputProvenanceValue {
    uint8_t GuardCount = 0U;
    std::array<PicaOutputGuard, kPicaOutputMaxGuards> Guards{};

    [[nodiscard]] constexpr bool operator==(
        const PicaOutputComponentProvenance&) const noexcept = default;
};

struct PicaVertexProgramCpuInput {
    std::span<const uint32_t> Program;
    std::span<const uint32_t> Swizzles;
    const std::array<std::array<float, 4>, 96>* FloatUniforms = nullptr;
    const std::array<std::array<uint8_t, 4>, 4>* IntegerUniforms = nullptr;
    const std::array<bool, 16>* BooleanUniforms = nullptr;
    uint32_t EntryPoint = 0;
    // Optional: bit n is set when the program reads float uniform n (a
    // caller that keeps results can then compare only the uniforms a result
    // depends on). Bits are only ever added.
    std::array<uint64_t, 2>* FloatUniformReads = nullptr;
    // Optional: row tracking (PicaVertexProgramCpuTaint), cleared by the
    // evaluation.
    PicaVertexProgramCpuTaint* Taint = nullptr;
    // Optional exact mutation identities (for example
    // Sm3dlPicaSharedArray::MutationIdentity()). When non-zero, a decoded
    // cache slot with the same identities and word counts skips memcmp.
    uint64_t ProgramIdentity = 0;
    uint64_t SwizzleIdentity = 0;
    // Optional per-PC filter for Taint->MovaDiscrete: when active, conditional
    // branches (IFC/CALLC/JMPC/BREAKC) add their compare rows to MovaDiscrete
    // only when `pc` matches one of IndexedBranchPcs[0..IndexedBranchPcCount-1].
    const uint16_t* IndexedBranchPcs = nullptr;
    uint8_t IndexedBranchPcCount = 0;
    bool IndexedBranchFilterActive = false;
    // Optional per-component taint masks (bit reg*4 + comp) for active vertex
    // position / color / other outputs when TrackComponentMasks is true.
    uint64_t PositionOutputComponentMask = 0ULL;
    uint64_t ColorOutputComponentMask = 0ULL;
    uint64_t NonColorOutputComponentMask = 0ULL;
    bool TrackComponentMasks = false;
};

struct PicaVertexProgramCpuResult {
    std::array<std::array<float, 4>, 16> Outputs{};
    bool Completed = false;
};

struct PicaGeometryEmitState {
    uint8_t VertexId = 0;
    bool PrimEmit = false;
    bool Winding = false;
};

namespace PicaVertexProgramCpuDetail {

using Vector = std::array<float, 4>;
using Rows = PicaVertexProgramCpuTaint::Rows;
using RowVector = std::array<Rows, 4>;
using CompRows = std::array<uint64_t, 6>;
using CompRowVector = std::array<CompRows, 4>;

// Instructions one vertex may execute before the evaluation gives up.
inline constexpr uint32_t kMaximumSteps = 20000U;
inline constexpr Vector kOnesVector{1.0F, 1.0F, 1.0F, 1.0F};

// The PICA multiplies infinity by zero to zero; NaN operands stay NaN.
[[nodiscard]] inline float Multiply(float a, float b) noexcept {
    const float product = a * b;
    if (!std::isnan(product)) [[likely]] return product;
    return (!std::isnan(a) && !std::isnan(b)) ? 0.0F : product;
}

[[nodiscard]]
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline Vector MulSlow(const Vector& a, const Vector& b) noexcept {
    return {Multiply(a[0], b[0]), Multiply(a[1], b[1]), Multiply(a[2], b[2]), Multiply(a[3], b[3])};
}

[[nodiscard]]
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline Vector MadSlow(const Vector& a, const Vector& b, const Vector& c) noexcept {
    return {Multiply(a[0], b[0]) + c[0], Multiply(a[1], b[1]) + c[1],
            Multiply(a[2], b[2]) + c[2], Multiply(a[3], b[3]) + c[3]};
}

[[nodiscard]]
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline float Dp4Slow(const Vector& a, const Vector& b) noexcept {
    return Multiply(a[0], b[0]) + Multiply(a[1], b[1]) + Multiply(a[2], b[2]) + Multiply(a[3], b[3]);
}

[[nodiscard]]
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline float Dp3Slow(const Vector& a, const Vector& b) noexcept {
    return Multiply(a[0], b[0]) + Multiply(a[1], b[1]) + Multiply(a[2], b[2]);
}

[[nodiscard]]
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline float DphSlow(const Vector& a, const Vector& b) noexcept {
    return Multiply(a[0], b[0]) + Multiply(a[1], b[1]) + Multiply(a[2], b[2]) + b[3];
}

[[nodiscard]] inline Rows Union(const Rows& a, const Rows& b) noexcept {
    return {a[0] | b[0], a[1] | b[1]};
}

[[nodiscard]] inline CompRows Union(const CompRows& a, const CompRows& b) noexcept {
    return {a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3], a[4] | b[4], a[5] | b[5]};
}

[[nodiscard]] inline bool NonZeroCompRows(const CompRows& a) noexcept {
    return (a[0] | a[1] | a[2] | a[3] | a[4] | a[5]) != 0ULL;
}

[[nodiscard]] inline Rows CollapseCompRows(const CompRows& comp) noexcept {
    Rows rows{};
    for (size_t row = 0U; row < 96U; ++row) {
        const size_t bitIdx = row * 4U;
        if (((comp[bitIdx >> 6U] >> (bitIdx & 63U)) & 0xFULL) != 0ULL) {
            rows[row >> 6U] |= uint64_t{1} << (row & 63U);
        }
    }
    return rows;
}

inline void UnpackCompRowsMasks(const CompRows& comp, std::array<uint8_t, 96>& outMasks) noexcept {
    for (size_t row = 0U; row < 96U; ++row) {
        const size_t bitIdx = row * 4U;
        outMasks[row] = static_cast<uint8_t>((comp[bitIdx >> 6U] >> (bitIdx & 63U)) & 0xFULL);
    }
}

// A hardware control-flow stack: pushing onto a full stack discards the
// oldest entry.
template <typename Entry, size_t Capacity>
class RingStack {
  public:
    void Push(const Entry& entry) noexcept {
        if (mCount == Capacity) {
            for (size_t index = 1; index < Capacity; ++index) mEntries[index - 1U] = mEntries[index];
            mEntries[Capacity - 1U] = entry;
            return;
        }
        mEntries[mCount++] = entry;
    }
    void Pop() noexcept { --mCount; }
    [[nodiscard]] bool Empty() const noexcept { return mCount == 0U; }
    [[nodiscard]] size_t Size() const noexcept { return mCount; }
    [[nodiscard]] Entry& Top() noexcept { return mEntries[mCount - 1U]; }
    [[nodiscard]] const Entry& Top() const noexcept { return mEntries[mCount - 1U]; }
    [[nodiscard]] const Entry& At(size_t index) const noexcept { return mEntries[index]; }

  private:
    std::array<Entry, Capacity> mEntries;
    size_t mCount = 0;
};

struct CallEntry {
    uint32_t EndAddress = 0;
    uint32_t ReturnAddress = 0;
    [[nodiscard]] constexpr bool operator==(const CallEntry&) const noexcept = default;
};

struct IfEntry {
    uint32_t ElseAddress = 0;
    uint32_t EndAddress = 0;
    [[nodiscard]] constexpr bool operator==(const IfEntry&) const noexcept = default;
};

struct LoopEntry {
    uint32_t EntryAddress = 0;
    uint32_t EndAddress = 0;
    uint8_t Remaining = 0;
    uint8_t Increment = 0;
    uint8_t PreviousCounter = 0;
    [[nodiscard]] constexpr bool operator==(const LoopEntry&) const noexcept = default;
};

enum class DecodedOp : uint8_t {
    // Binary ops taking OperandRef(Src[0]) and OperandRef(Src[1]):
    Dp4,
    Dp3,
    Dph,
    Mul,
    Add,
    Max,
    Min,
    Sge,
    Slt,
    Dst,
    // Ternary / unary / special data ops:
    Mad,
    MovFast, // WriteMask == 0xF && Src[0].IdentityPos
    Mov,
    Mova,
    Flr,
    Ex2,
    Lg2,
    Rcp,
    Rsq,
    Cmp,
    Nop,
    // Control flow / invalid:
    End,
    Break,
    Breakc,
    Call,
    Callc,
    Callu,
    Ifu,
    Ifc,
    Loop,
    Jmpc,
    Jmpu,
    Emit,
    SetEmit,
    Invalid,
};

struct DecodedOperand {
    uint8_t Reg = 0;         // 0..15 input, 16..31 temp, 32..127 float uniform
    uint8_t AddrReg = 0;     // 0 none, 1 a0.x, 2 a0.y, 3 aL (0 whenever Reg < 32)
    uint8_t Negate = 0;      // 0 or 1
    uint8_t IdentityPos = 0; // 1 iff !Negate && Swz == {0, 1, 2, 3}
    std::array<uint8_t, 4> Swz{0, 1, 2, 3};
};

struct DecodedInst {
    DecodedOp Op = DecodedOp::Invalid;
    uint8_t Dst = 0;         // 0..15 out, 16..31 temp; for Cmp: cmpOpX
    uint8_t WriteMask = 0;   // 0..0xF; for Cmp: cmpOpY; for Cond: condOp|(refX<<2)|(refY<<3); for Jmpu: expected
    uint8_t UniformId = 0;   // bool uniform 0..15 or int uniform 0..3
    uint16_t Target = 0;     // 12-bit branch/call target
    uint16_t EndOrCount = 0; // destination + count (or destination + 1 for LOOP)
    std::array<DecodedOperand, 3> Src{};
};
static_assert(sizeof(DecodedInst) == 32U);

enum class PicaSliceValueClass : uint8_t {
    Zero = 0,
    Uniform = 1,
    Affine = 2,
    NonAffine = 3,
};

struct CondUniformSnap {
    uint8_t Row = 0U;
    Vector Value{};
};

[[nodiscard]] inline bool MatchesCondUniformSnapshot(
    const std::vector<CondUniformSnap>& snapshot,
    const std::array<Vector, 96>& floats) noexcept {
    for (const auto& entry : snapshot) {
        if (std::memcmp(entry.Value.data(), floats[entry.Row].data(), 16U) != 0) {
            return false;
        }
    }
    return true;
}

inline void PopulateCondUniformSnapshot(
    const Rows& condReads,
    const std::array<Vector, 96>& floats,
    std::vector<CondUniformSnap>& out) {
    out.clear();
    for (size_t half = 0U; half < condReads.size(); ++half) {
        for (uint64_t bits = condReads[half]; bits != 0U; bits &= bits - 1U) {
            const size_t row = half * 64U + static_cast<size_t>(std::countr_zero(bits));
            if (row < 96U) {
                out.push_back({static_cast<uint8_t>(row), floats[row]});
            }
        }
    }
}

struct OutputSlice {
    uint8_t OutputReg = 0;
    bool Valid = false;
    bool HasStraightLine = false;
    bool NeedsTargetZero = true;
    bool HasMova = false;
    bool MovaIsUniformOnly = true;
    bool HasDynamicBranch = false;
    bool UsesLoopInts = false;
    bool HitUnunrolledLoop = false;
    bool BuiltWithFloatUniforms = false;
    bool UsesFoldedFloatConds = false;
    bool OutputProvenanceReady = false;
    std::array<PicaOutputComponentProvenance, 4> OutputProvenance{};
    uint16_t TempZeroMask = 0;
    uint16_t InputRegMask = 0;
    Rows StaticUniformReads{};
    Rows CondUniformReads{};
    std::vector<CondUniformSnap> CondUniformSnapshot;
    std::array<PicaSliceValueClass, 4> OutputClass{
        PicaSliceValueClass::NonAffine, PicaSliceValueClass::NonAffine,
        PicaSliceValueClass::NonAffine, PicaSliceValueClass::NonAffine};
    std::array<uint64_t, 4> CompDepMask{};
    std::array<uint64_t, 4> CompDupMask{};
    uint64_t AddrDepMask = 0;
    bool FixedAddrValid = false;
    std::array<PicaSliceValueClass, 4> FixedAddrClass{
        PicaSliceValueClass::NonAffine, PicaSliceValueClass::NonAffine,
        PicaSliceValueClass::NonAffine, PicaSliceValueClass::NonAffine};
    std::array<uint64_t, 4> FixedAddrDepMask{};
    std::array<uint64_t, 4> FixedAddrDupMask{};
    std::vector<DecodedInst> Insts;
};

struct FlatVariant {
    uint32_t EntryPoint = 0;
    uint16_t BoolMask = 0;
    bool Valid = false;
    bool StraightLine = false;
    bool HasMova = false;
    bool BuiltWithFloatUniforms = false;
    bool UsesFoldedFloatConds = false;
    bool StaticTaintReady = false;
    bool StaticOutputProvenanceReady = false;
    bool CfgAlphaProvenanceValid = false;
    bool CfgAlphaLoopIntDependent = false;
    bool CfgAlphaGuardedUnsolvable = false;
    bool CfgAlphaGuardedEverSolved = false;
    uint8_t CfgAlphaGuardedUnknownMisses = 0;
    uint8_t CfgAlphaReg = 0;
    uint8_t CfgAlphaComp = 0;
    PicaOutputComponentProvenance CfgAlphaProvenance{};
    bool CfgTaintChecked = false;
    bool CfgTaintValid = false;
    bool CfgTaintUsesLoopInts = false;
    bool ExecutedLoop = false;
    bool HitUnunrolledLoop = false;
    bool HitDynamicBranch = false;
    bool HasLoopInts = false;
    std::array<uint32_t, 4> LoopInts{};
    uint16_t TempZeroMask = 0;
    uint16_t OutputZeroMask = 0xFFFFU;
    std::vector<DecodedInst> Insts;
    std::array<OutputSlice, 8> Slices{};
    uint8_t SliceMru = 0;
    uint8_t SliceNext = 0;
    Rows StaticReadMask{};
    Rows CondUniformReads{};
    std::vector<CondUniformSnap> CondUniformSnapshot;
    std::unique_ptr<PicaVertexProgramCpuTaint> StaticTaint;
    std::unique_ptr<PicaVertexProgramCpuTaint> CfgTaint;
    using OutputProvenanceTable =
        std::array<std::array<PicaOutputProvenanceValue, 4>, 16>;
    std::unique_ptr<OutputProvenanceTable> StaticOutputProvenance;
};

struct DecodedProgram {
    std::vector<uint32_t> CodeWords;
    std::vector<uint32_t> SwizzleWords;
    std::vector<DecodedInst> Insts;
    std::vector<uint32_t> ReachableOutWrites;
    std::vector<uint32_t> MaxRemainingSteps;
    uint64_t QuickKey = 0;
    uint64_t ProgramIdentity = 0;
    uint64_t SwizzleIdentity = 0;
    uint8_t TempInitCount = 0;
    uint8_t UsedLoopIntMask = 0;
    uint16_t UsedBoolMask = 0;
    bool HasBranches = false;
    bool HasDynamicBranches = false;
    bool HasMova = false;
    bool CanEarlyExitOutput = false;
    static constexpr size_t kFlatCacheSize = 64U;
    std::vector<FlatVariant> FlatCache;
    uint8_t FlatMru = 0;
    uint8_t FlatNext = 0;
};

[[nodiscard]] inline DecodedOperand MakeOperand(uint32_t reg, uint32_t addrReg, uint32_t descriptor,
                                                unsigned operandIndex, int& maxTemp) noexcept {
    DecodedOperand op;
    op.Reg = static_cast<uint8_t>(reg);
    op.AddrReg = reg >= 0x20U ? static_cast<uint8_t>(addrReg) : 0U;
    if (reg >= 0x10U && reg < 0x20U) {
        maxTemp = std::max(maxTemp, static_cast<int>(reg - 0x10U));
    }
    const uint32_t base = 4U + 9U * operandIndex;
    op.Negate = static_cast<uint8_t>((descriptor >> base) & 1U);
    const uint32_t selectors = (descriptor >> (base + 1U)) & 0xFFU;
    for (unsigned c = 0; c < 4U; ++c) {
        op.Swz[c] = static_cast<uint8_t>((selectors >> ((3U - c) * 2U)) & 3U);
    }
    op.IdentityPos = (op.Negate == 0U && selectors == 0x1BU) ? 1U : 0U;
    return op;
}

[[nodiscard]] inline uint8_t ScalarWriteLane(uint8_t mask) noexcept {
    switch (mask) {
    case 0x8U: return 0U;
    case 0x4U: return 1U;
    case 0x2U: return 2U;
    case 0x1U: return 3U;
    default: return 4U;
    }
}

inline void DecodeProgramInto(std::span<const uint32_t> code, std::span<const uint32_t> swizzles,
                              uint64_t quickKey, uint64_t programIdentity, uint64_t swizzleIdentity,
                              DecodedProgram& out) {
    out.CodeWords.assign(code.begin(), code.end());
    out.SwizzleWords.assign(swizzles.begin(), swizzles.end());
    out.Insts.resize(code.size());
    out.QuickKey = quickKey;
    out.ProgramIdentity = programIdentity;
    out.SwizzleIdentity = swizzleIdentity;
    int maxTemp = -1;
    bool hasBranches = false;
    bool hasDynamicBranches = false;
    bool hasMova = false;
    uint8_t usedLoopIntMask = 0U;
    uint16_t usedBoolMask = 0U;

    const auto swzDesc = [&](uint32_t id) noexcept -> uint32_t {
        return id < swizzles.size() ? swizzles[id] : 0U;
    };
    const auto noteDstTemp = [&](uint32_t dst) noexcept {
        if (dst >= 0x10U && dst < 0x20U) {
            maxTemp = std::max(maxTemp, static_cast<int>(dst - 0x10U));
        }
    };
    const auto packCond = [](uint32_t word) noexcept -> uint8_t {
        return static_cast<uint8_t>(((word >> 22U) & 3U) | (((word >> 25U) & 1U) << 2U) |
                                    (((word >> 24U) & 1U) << 3U));
    };

    for (size_t pc = 0; pc < code.size(); ++pc) {
        const uint32_t word = code[pc];
        const uint32_t opcode = word >> 26U;
        DecodedInst inst{};
        if (opcode >= 0x30U) {
            const bool inverted = opcode < 0x38U;
            const uint32_t desc = swzDesc(word & 0x1FU);
            const uint32_t dst = (word >> 24U) & 0x1FU;
            const uint32_t addr = (word >> 22U) & 3U;
            const uint32_t s1 = (word >> 17U) & 0x1FU;
            const uint32_t s2 = inverted ? (word >> 12U) & 0x1FU : (word >> 10U) & 0x7FU;
            const uint32_t s3 = inverted ? (word >> 5U) & 0x7FU : (word >> 5U) & 0x1FU;
            inst.Op = DecodedOp::Mad;
            inst.Dst = static_cast<uint8_t>(dst);
            inst.WriteMask = static_cast<uint8_t>(desc & 0xFU);
            inst.Src[0] = MakeOperand(s1, 0U, desc, 0U, maxTemp);
            inst.Src[1] = MakeOperand(s2, inverted ? 0U : addr, desc, 1U, maxTemp);
            inst.Src[2] = MakeOperand(s3, inverted ? addr : 0U, desc, 2U, maxTemp);
            noteDstTemp(dst);
        } else if (opcode == 0x2EU || opcode == 0x2FU) {
            const uint32_t desc = swzDesc(word & 0x7FU);
            const uint32_t addr = (word >> 19U) & 3U;
            inst.Op = DecodedOp::Cmp;
            inst.Dst = static_cast<uint8_t>((word >> 24U) & 7U);
            inst.WriteMask = static_cast<uint8_t>((word >> 21U) & 7U);
            inst.Src[0] = MakeOperand((word >> 12U) & 0x7FU, addr, desc, 0U, maxTemp);
            inst.Src[1] = MakeOperand((word >> 7U) & 0x1FU, 0U, desc, 1U, maxTemp);
        } else if (opcode >= 0x20U) {
            const uint32_t destination = (word >> 10U) & 0xFFFU;
            const uint32_t count = word & 0xFFU;
            const uint32_t uniformId = (word >> 22U) & 0xFU;
            switch (opcode) {
            case 0x20:
                inst.Op = DecodedOp::Break;
                hasBranches = true;
                hasDynamicBranches = true;
                break;
            case 0x21:
                inst.Op = DecodedOp::Nop;
                break;
            case 0x22:
                inst.Op = DecodedOp::End;
                break;
            case 0x23:
                inst.Op = DecodedOp::Breakc;
                inst.WriteMask = packCond(word);
                hasBranches = true;
                hasDynamicBranches = true;
                break;
            case 0x24:
                inst.Op = DecodedOp::Call;
                inst.Target = static_cast<uint16_t>(destination);
                inst.EndOrCount = static_cast<uint16_t>(destination + count);
                hasBranches = true;
                break;
            case 0x25:
                inst.Op = DecodedOp::Callc;
                inst.WriteMask = packCond(word);
                inst.Target = static_cast<uint16_t>(destination);
                inst.EndOrCount = static_cast<uint16_t>(destination + count);
                hasBranches = true;
                hasDynamicBranches = true;
                break;
            case 0x26:
                inst.Op = DecodedOp::Callu;
                inst.UniformId = static_cast<uint8_t>(uniformId);
                inst.Target = static_cast<uint16_t>(destination);
                inst.EndOrCount = static_cast<uint16_t>(destination + count);
                hasBranches = true;
                usedBoolMask |= static_cast<uint16_t>(1U << (inst.UniformId & 15U));
                break;
            case 0x27:
                inst.Op = DecodedOp::Ifu;
                inst.UniformId = static_cast<uint8_t>(uniformId);
                inst.Target = static_cast<uint16_t>(destination);
                inst.EndOrCount = static_cast<uint16_t>(destination + count);
                hasBranches = true;
                usedBoolMask |= static_cast<uint16_t>(1U << (inst.UniformId & 15U));
                break;
            case 0x28:
                inst.Op = DecodedOp::Ifc;
                inst.WriteMask = packCond(word);
                inst.Target = static_cast<uint16_t>(destination);
                inst.EndOrCount = static_cast<uint16_t>(destination + count);
                hasBranches = true;
                hasDynamicBranches = true;
                break;
            case 0x29:
                inst.Op = DecodedOp::Loop;
                inst.UniformId = static_cast<uint8_t>(uniformId & 3U);
                inst.EndOrCount = static_cast<uint16_t>(destination + 1U);
                hasBranches = true;
                hasDynamicBranches = true;
                usedLoopIntMask |= static_cast<uint8_t>(1U << inst.UniformId);
                break;
            case 0x2A:
                inst.Op = DecodedOp::Emit;
                hasBranches = true;
                hasDynamicBranches = true;
                break;
            case 0x2B:
                inst.Op = DecodedOp::SetEmit;
                inst.Dst = static_cast<uint8_t>((word >> 24U) & 3U);
                inst.WriteMask = static_cast<uint8_t>((word >> 22U) & 3U);
                hasBranches = true;
                hasDynamicBranches = true;
                break;
            case 0x2C:
                inst.Op = DecodedOp::Jmpc;
                inst.WriteMask = packCond(word);
                inst.Target = static_cast<uint16_t>(destination);
                hasBranches = true;
                hasDynamicBranches = true;
                break;
            case 0x2D:
                inst.Op = DecodedOp::Jmpu;
                inst.UniformId = static_cast<uint8_t>(uniformId);
                inst.WriteMask = static_cast<uint8_t>((count & 1U) == 0U ? 1U : 0U);
                inst.Target = static_cast<uint16_t>(destination);
                hasBranches = true;
                usedBoolMask |= static_cast<uint16_t>(1U << (inst.UniformId & 15U));
                break;
            default:
                inst.Op = DecodedOp::Invalid;
                break;
            }
        } else {
            const uint32_t desc = swzDesc(word & 0x7FU);
            const uint32_t dst = (word >> 21U) & 0x1FU;
            const uint32_t addr = (word >> 19U) & 3U;
            const bool inverted = opcode >= 0x18U && opcode <= 0x1BU;
            const uint32_t s1 = inverted ? (word >> 14U) & 0x1FU : (word >> 12U) & 0x7FU;
            const uint32_t s2 = inverted ? (word >> 7U) & 0x7FU : (word >> 7U) & 0x1FU;
            inst.Dst = static_cast<uint8_t>(dst);
            inst.WriteMask = static_cast<uint8_t>(desc & 0xFU);
            inst.Src[0] = MakeOperand(s1, inverted ? 0U : addr, desc, 0U, maxTemp);
            switch (opcode) {
            case 0x00: inst.Op = DecodedOp::Add; break;
            case 0x01:
                inst.Op = DecodedOp::Dp3;
                inst.UniformId = ScalarWriteLane(inst.WriteMask);
                break;
            case 0x02:
                inst.Op = DecodedOp::Dp4;
                inst.UniformId = ScalarWriteLane(inst.WriteMask);
                break;
            case 0x03: case 0x18:
                inst.Op = DecodedOp::Dph;
                inst.UniformId = ScalarWriteLane(inst.WriteMask);
                break;
            case 0x04: case 0x19: inst.Op = DecodedOp::Dst; break;
            case 0x05:
                inst.Op = DecodedOp::Ex2;
                inst.UniformId = ScalarWriteLane(inst.WriteMask);
                break;
            case 0x06:
                inst.Op = DecodedOp::Lg2;
                inst.UniformId = ScalarWriteLane(inst.WriteMask);
                break;
            case 0x08: inst.Op = DecodedOp::Mul; break;
            case 0x09: case 0x1A: inst.Op = DecodedOp::Sge; break;
            case 0x0A: case 0x1B: inst.Op = DecodedOp::Slt; break;
            case 0x0B: inst.Op = DecodedOp::Flr; break;
            case 0x0C: inst.Op = DecodedOp::Max; break;
            case 0x0D: inst.Op = DecodedOp::Min; break;
            case 0x0E:
                inst.Op = DecodedOp::Rcp;
                inst.UniformId = ScalarWriteLane(inst.WriteMask);
                break;
            case 0x0F:
                inst.Op = DecodedOp::Rsq;
                inst.UniformId = ScalarWriteLane(inst.WriteMask);
                break;
            case 0x12:
                inst.Op = DecodedOp::Mova;
                hasMova = true;
                break;
            case 0x13:
                inst.Op = (inst.WriteMask == 0xFU && inst.Src[0].IdentityPos != 0U) ? DecodedOp::MovFast
                                                                                    : DecodedOp::Mov;
                break;
            default:
                inst.Op = DecodedOp::Invalid;
                break;
            }
            const bool binary = opcode == 0x00U || opcode == 0x01U || opcode == 0x02U || opcode == 0x03U ||
                                opcode == 0x04U || opcode == 0x08U || opcode == 0x09U || opcode == 0x0AU ||
                                opcode == 0x0CU || opcode == 0x0DU || inverted;
            if (binary) {
                inst.Src[1] = MakeOperand(s2, inverted ? addr : 0U, desc, 1U, maxTemp);
            }
            if (inst.Op != DecodedOp::Invalid && inst.Op != DecodedOp::Mova) {
                noteDstTemp(dst);
            }
        }
        out.Insts[pc] = inst;
    }
    out.TempInitCount = static_cast<uint8_t>(maxTemp + 1);
    out.UsedLoopIntMask = usedLoopIntMask;
    out.UsedBoolMask = usedBoolMask;
    out.HasBranches = hasBranches;
    out.HasDynamicBranches = hasDynamicBranches;
    out.HasMova = hasMova;
    out.CanEarlyExitOutput = false;
    out.ReachableOutWrites.clear();
    out.MaxRemainingSteps.clear();
    if (hasDynamicBranches && !out.Insts.empty()) {
        const size_t n = out.Insts.size();
        out.ReachableOutWrites.assign(n, 0U);
        out.MaxRemainingSteps.assign(n, 0U);
        constexpr uint32_t kFailBit = uint32_t{1U} << 16U;
        constexpr uint32_t kStepOverflow = kMaximumSteps + 1U;
        // Summarises a bounded subroutine [startPc, endPc) without falling past
        // endPc into unrelated shaders packed in the same uber-program.
        // Requires strict forward progress, bounded call/if nesting, and no
        // branch escaping endPc - 1 or jumping over an enclosing IF's else PC.
        const auto summarizeCallRange = [&](auto&& self, uint32_t startPc, uint32_t endPc,
                                            uint32_t callDepth, uint32_t ifBudget,
                                            uint32_t& outWrites, uint32_t& outSteps) noexcept -> bool {
            if (startPc >= endPc || endPc > n || callDepth >= 3U) {
                return false;
            }
            uint32_t writes = 0U;
            uint32_t steps = 0U;
            std::array<uint32_t, 8> ifElseStack{};
            std::array<uint32_t, 8> ifEndStack{};
            size_t ifDepth = 0U;
            for (uint32_t sp = startPc; sp < endPc; ++sp) {
                while (ifDepth > 0U && sp == ifEndStack[ifDepth - 1U]) {
                    --ifDepth;
                }
                if (++steps > kMaximumSteps) {
                    return false;
                }
                const DecodedInst& si = out.Insts[sp];
                if (si.Op == DecodedOp::End) {
                    continue;
                }
                if (si.Op <= DecodedOp::Nop) {
                    if (si.Op != DecodedOp::Mova && si.Op != DecodedOp::Cmp &&
                        si.Op != DecodedOp::Nop && si.Dst < 0x10U && si.WriteMask != 0U) {
                        writes |= uint32_t{1U} << si.Dst;
                    }
                    continue;
                }
                if (si.Op == DecodedOp::Ifu || si.Op == DecodedOp::Ifc) {
                    if (sp + 1U >= endPc || si.Target < sp + 1U || si.Target >= endPc ||
                        si.EndOrCount < si.Target || si.EndOrCount >= endPc) {
                        return false;
                    }
                    if (ifDepth >= ifBudget) {
                        return false;
                    }
                    if (ifDepth > 0U) {
                        const uint32_t parentBound =
                            sp < ifElseStack[ifDepth - 1U] ? ifElseStack[ifDepth - 1U]
                                                           : ifEndStack[ifDepth - 1U];
                        if (si.EndOrCount >= parentBound) {
                            return false;
                        }
                    }
                    ifElseStack[ifDepth] = si.Target;
                    ifEndStack[ifDepth] = si.EndOrCount;
                    ++ifDepth;
                    continue;
                }
                if (si.Op == DecodedOp::Jmpu || si.Op == DecodedOp::Jmpc) {
                    if (si.Target <= sp || si.Target >= endPc) {
                        return false;
                    }
                    if (ifDepth > 0U) {
                        const uint32_t parentBound =
                            sp < ifElseStack[ifDepth - 1U] ? ifElseStack[ifDepth - 1U]
                                                           : ifEndStack[ifDepth - 1U];
                        if (si.Target >= parentBound) {
                            return false;
                        }
                    }
                    continue;
                }
                if (si.Op == DecodedOp::Call || si.Op == DecodedOp::Callu ||
                    si.Op == DecodedOp::Callc) {
                    if (sp + 1U >= endPc || si.Target >= n || si.EndOrCount > n ||
                        si.EndOrCount <= si.Target) {
                        return false;
                    }
                    uint32_t nestedWrites = 0U;
                    uint32_t nestedSteps = 0U;
                    if (!self(self, si.Target, si.EndOrCount, callDepth + 1U,
                              ifBudget - static_cast<uint32_t>(ifDepth),
                              nestedWrites, nestedSteps)) {
                        return false;
                    }
                    writes |= nestedWrites;
                    steps = std::min<uint32_t>(kStepOverflow, steps + nestedSteps);
                    if (steps > kMaximumSteps) {
                        return false;
                    }
                    continue;
                }
                return false;
            }
            while (ifDepth > 0U && endPc == ifEndStack[ifDepth - 1U]) {
                --ifDepth;
            }
            if (ifDepth != 0U) {
                return false;
            }
            outWrites = writes;
            outSteps = steps;
            return true;
        };
        // Single exact backward pass: every rule depends strictly on pc' > pc
        // (and summarizeCallRange is self-contained on out.Insts), so this
        // always converges in O(n) even when trailing dead code contains cycles.
        for (size_t pc = n; pc-- > 0U;) {
            const DecodedInst& inst = out.Insts[pc];
            uint32_t newReach = 0U;
            uint32_t newSteps = kStepOverflow;
            if (inst.Op == DecodedOp::End) {
                newReach = 0U;
                newSteps = 1U;
            } else if (inst.Op <= DecodedOp::Nop) {
                uint32_t local = 0U;
                if (inst.Op != DecodedOp::Mova && inst.Op != DecodedOp::Cmp &&
                    inst.Op != DecodedOp::Nop && inst.Dst < 0x10U && inst.WriteMask != 0U) {
                    local = uint32_t{1U} << inst.Dst;
                }
                if (pc + 1U < n) {
                    newReach = local | out.ReachableOutWrites[pc + 1U];
                    newSteps = std::min<uint32_t>(kStepOverflow, 1U + out.MaxRemainingSteps[pc + 1U]);
                } else {
                    newReach = local | kFailBit;
                    newSteps = kStepOverflow;
                }
            } else if (inst.Op == DecodedOp::Ifu || inst.Op == DecodedOp::Ifc) {
                if (pc + 1U < n && inst.Target < n && inst.Target >= pc + 1U &&
                    inst.EndOrCount <= n && inst.EndOrCount >= inst.Target) {
                    const uint32_t afterReach =
                        inst.EndOrCount < n ? out.ReachableOutWrites[inst.EndOrCount] : kFailBit;
                    const uint32_t afterSteps =
                        inst.EndOrCount < n ? out.MaxRemainingSteps[inst.EndOrCount] : kStepOverflow;
                    newReach = out.ReachableOutWrites[pc + 1U] |
                               out.ReachableOutWrites[inst.Target] | afterReach;
                    const uint32_t branchMax = std::max(
                        std::max(out.MaxRemainingSteps[pc + 1U], out.MaxRemainingSteps[inst.Target]),
                        afterSteps);
                    newSteps = std::min<uint32_t>(kStepOverflow, 1U + branchMax);
                } else {
                    newReach = kFailBit;
                }
            } else if (inst.Op == DecodedOp::Jmpu || inst.Op == DecodedOp::Jmpc) {
                if (pc + 1U < n && inst.Target < n && inst.Target > pc) {
                    newReach = out.ReachableOutWrites[pc + 1U] | out.ReachableOutWrites[inst.Target];
                    newSteps = std::min<uint32_t>(
                        kStepOverflow,
                        1U + std::max(out.MaxRemainingSteps[pc + 1U], out.MaxRemainingSteps[inst.Target]));
                } else {
                    newReach = kFailBit;
                }
            } else if (inst.Op == DecodedOp::Call || inst.Op == DecodedOp::Callu ||
                       inst.Op == DecodedOp::Callc) {
                if (pc + 1U < n && inst.Target < n && inst.EndOrCount <= n &&
                    inst.EndOrCount > inst.Target) {
                    uint32_t subOut = 0U;
                    uint32_t subSteps = 0U;
                    if (summarizeCallRange(summarizeCallRange, inst.Target, inst.EndOrCount,
                                           0U, 8U, subOut, subSteps)) {
                        newReach = subOut | out.ReachableOutWrites[pc + 1U];
                        newSteps = std::min<uint32_t>(
                            kStepOverflow,
                            1U + subSteps + out.MaxRemainingSteps[pc + 1U]);
                    } else {
                        newReach = kFailBit;
                    }
                } else {
                    newReach = kFailBit;
                }
            } else {
                newReach = kFailBit;
            }
            if (newSteps > kMaximumSteps) {
                newReach |= kFailBit;
            }
            out.ReachableOutWrites[pc] = newReach;
            out.MaxRemainingSteps[pc] = newSteps;
        }
        out.CanEarlyExitOutput = true;
    }
    out.FlatMru = 0U;
    out.FlatNext = 0U;
    if (out.FlatCache.size() != DecodedProgram::kFlatCacheSize) {
        out.FlatCache.resize(DecodedProgram::kFlatCacheSize);
    }
    for (auto& variant : out.FlatCache) {
        variant.Valid = false;
        variant.StraightLine = false;
        variant.HasMova = false;
        variant.BuiltWithFloatUniforms = false;
        variant.UsesFoldedFloatConds = false;
        variant.StaticTaintReady = false;
        variant.HasLoopInts = false;
        variant.LoopInts = {};
        variant.StaticReadMask = {};
        variant.CondUniformReads = {};
        variant.CondUniformSnapshot.clear();
        variant.Insts.clear();
        for (auto& slice : variant.Slices) {
            slice.Valid = false;
            slice.HasStraightLine = false;
            slice.BuiltWithFloatUniforms = false;
            slice.UsesFoldedFloatConds = false;
            slice.CondUniformReads = {};
            slice.CondUniformSnapshot.clear();
            slice.Insts.clear();
        }
    }
}

[[nodiscard]] inline uint16_t PackBooleanUniformMask(const std::array<bool, 16>& bools) noexcept {
    uint16_t mask = 0U;
    for (unsigned b = 0; b < 16U; ++b) {
        if (bools[b]) mask |= static_cast<uint16_t>(1U << b);
    }
    return mask;
}

[[nodiscard]] inline unsigned DataOpSourceCount(DecodedOp op) noexcept {
    if (op <= DecodedOp::Dst || op == DecodedOp::Cmp) return 2U;
    if (op == DecodedOp::Mad) return 3U;
    if (op >= DecodedOp::MovFast && op <= DecodedOp::Rsq) return 1U;
    return 0U;
}

inline void ComputeZeroMasks(const std::vector<DecodedInst>& insts, uint16_t& tempZeroMask,
                             uint16_t& outZeroMask) noexcept {
    std::array<uint8_t, 16> tempWritten{};
    std::array<uint8_t, 16> outWritten{};
    tempZeroMask = 0U;
    size_t condBodyRemaining = 0U;
    for (const DecodedInst& inst : insts) {
        if (inst.Op == DecodedOp::End || inst.Op == DecodedOp::Nop) {
            if (condBodyRemaining > 0U) --condBodyRemaining;
            continue;
        }
        if (inst.Op == DecodedOp::Jmpc || inst.Op == DecodedOp::Ifc) {
            condBodyRemaining = inst.Target;
            continue;
        }
        const unsigned srcCount = DataOpSourceCount(inst.Op);
        for (unsigned s = 0; s < srcCount; ++s) {
            const DecodedOperand& src = inst.Src[s];
            if (src.Reg < 0x10U || src.Reg >= 0x20U) continue;
            const uint8_t t = static_cast<uint8_t>(src.Reg - 0x10U);
            uint8_t readLanes = 0U;
            if (inst.Op == DecodedOp::Ex2 || inst.Op == DecodedOp::Lg2 ||
                inst.Op == DecodedOp::Rcp || inst.Op == DecodedOp::Rsq) {
                readLanes = static_cast<uint8_t>(0x8U >> src.Swz[0]);
            } else if (inst.Op == DecodedOp::Mova) {
                if ((inst.WriteMask & 0x8U) != 0U) readLanes |= static_cast<uint8_t>(0x8U >> src.Swz[0]);
                if ((inst.WriteMask & 0x4U) != 0U) readLanes |= static_cast<uint8_t>(0x8U >> src.Swz[1]);
            } else if (inst.Op == DecodedOp::Cmp) {
                readLanes = static_cast<uint8_t>((0x8U >> src.Swz[0]) | (0x8U >> src.Swz[1]));
            } else {
                // OperandRef loads all 4 swizzled lanes into a Vector.
                readLanes = static_cast<uint8_t>((0x8U >> src.Swz[0]) | (0x8U >> src.Swz[1]) |
                                                 (0x8U >> src.Swz[2]) | (0x8U >> src.Swz[3]));
            }
            if ((readLanes & static_cast<uint8_t>(~tempWritten[t])) != 0U) {
                tempZeroMask |= static_cast<uint16_t>(1U << t);
            }
        }
        if (condBodyRemaining == 0U && inst.Op != DecodedOp::Mova && inst.Op != DecodedOp::Cmp) {
            if (inst.Dst < 0x10U) {
                outWritten[inst.Dst] |= inst.WriteMask;
            } else {
                tempWritten[(inst.Dst - 0x10U) & 0xFU] |= inst.WriteMask;
            }
        }
        if (condBodyRemaining > 0U) {
            --condBodyRemaining;
        }
    }
    outZeroMask = 0U;
    for (unsigned o = 0; o < 16U; ++o) {
        if (outWritten[o] != 0xFU) {
            outZeroMask |= static_cast<uint16_t>(1U << o);
        }
    }
}

[[nodiscard]] inline std::array<uint32_t, 4> PackLoopIntUniforms(
    uint8_t usedLoopIntMask, const std::array<std::array<uint8_t, 4>, 4>* ints) noexcept {
    std::array<uint32_t, 4> packed{};
    if (usedLoopIntMask == 0U || ints == nullptr) return packed;
    for (unsigned k = 0U; k < 4U; ++k) {
        if ((usedLoopIntMask & (1U << k)) != 0U) {
            const auto& u = (*ints)[k];
            packed[k] = static_cast<uint32_t>(u[0]) |
                        (static_cast<uint32_t>(u[1]) << 8U) |
                        (static_cast<uint32_t>(u[2]) << 16U);
        }
    }
    return packed;
}

[[nodiscard]] inline bool ResolveAlOperands(DecodedInst& inst, int32_t curAL) noexcept {
    const unsigned srcCount = DataOpSourceCount(inst.Op);
    for (unsigned s = 0U; s < srcCount; ++s) {
        auto& src = inst.Src[s];
        if (src.AddrReg != 3U) continue;
        int32_t offset = curAL;
        if (offset < -128 || offset > 127) offset = 0;
        const uint32_t idx =
            static_cast<uint32_t>((static_cast<int32_t>(src.Reg - 0x20U) + offset) & 0x7F);
        if (idx >= 96U) return false;
        src.Reg = static_cast<uint8_t>(0x20U + idx);
        src.AddrReg = 0U;
    }
    return true;
}

[[nodiscard]] inline bool EvalCompareOp(uint8_t op, float a, float b) noexcept {
    switch (op) {
    case 0: return a == b;
    case 1: return a != b;
    case 2: return a < b;
    case 3: return a <= b;
    case 4: return a > b;
    case 5: return a >= b;
    default: return true;
    }
}

[[nodiscard]] inline bool EvalCondition(uint8_t condPacked, const std::array<bool, 2>& cmp) noexcept {
    const bool x = cmp[0] == (((condPacked >> 2U) & 1U) != 0U);
    const bool y = cmp[1] == (((condPacked >> 3U) & 1U) != 0U);
    switch (condPacked & 3U) {
    case 0: return x || y;
    case 1: return x && y;
    case 2: return x;
    default: return y;
    }
}

// Tracks values known to depend purely on float uniforms (never vertex inputs)
// along a straight-line execution prefix so uniform-only CMP + IFC/CALLC/JMPC/
// BREAKC branches (such as shader-mode dispatch uniforms) can be folded into
// straight-line FlatVariant / OutputSlice programs while recording exact float
// uniform row dependencies for cache invalidation.
struct UniformCondTracker {
    const std::array<Vector, 96>* Floats = nullptr;
    std::array<Vector, 16> TempVal{};
    std::array<uint8_t, 16> TempKnown{};
    std::array<std::array<Rows, 4>, 16> TempDeps{};
    std::array<int32_t, 2> AddrVal{};
    std::array<Rows, 2> AddrDeps{};
    uint8_t AddrKnown = 0x3U;
    std::array<bool, 2> CmpVal{};
    std::array<Rows, 2> CmpDeps{};
    uint8_t CmpKnown = 0x3U;
    Rows FoldedCondReads{};
    bool AnyFolded = false;

    explicit UniformCondTracker(const std::array<Vector, 96>* floats) noexcept : Floats(floats) {
        TempKnown.fill(0xFU);
    }

    [[nodiscard]] bool ReadLane(const DecodedOperand& op, unsigned comp, float& valOut,
                                Rows& depsOut) const noexcept {
        const unsigned swz = op.Swz[comp];
        if (op.Reg < 0x10U) {
            return false;
        }
        if (op.Reg < 0x20U) {
            const unsigned t = op.Reg - 0x10U;
            if ((TempKnown[t] & (0x8U >> swz)) == 0U) {
                return false;
            }
            const float v = TempVal[t][swz];
            valOut = op.Negate != 0U ? -v : v;
            depsOut = TempDeps[t][swz];
            return true;
        }
        uint32_t idx = static_cast<uint32_t>(op.Reg - 0x20U);
        Rows deps{};
        if (op.AddrReg != 0U) {
            if (op.AddrReg > 2U || (AddrKnown & (1U << (op.AddrReg - 1U))) == 0U) {
                return false;
            }
            int32_t offset = AddrVal[op.AddrReg - 1U];
            if (offset < -128 || offset > 127) offset = 0;
            idx = static_cast<uint32_t>((static_cast<int32_t>(idx) + offset) & 0x7F);
            deps = AddrDeps[op.AddrReg - 1U];
        }
        float v = 1.0F;
        if (idx < 96U) {
            v = (*Floats)[idx][swz];
            deps[idx >> 6U] |= uint64_t{1} << (idx & 63U);
        }
        valOut = op.Negate != 0U ? -v : v;
        depsOut = deps;
        return true;
    }

    void KillAll() noexcept {
        TempKnown.fill(0U);
        AddrKnown = 0U;
        CmpKnown = 0U;
    }

    void KillRegion(const std::array<uint8_t, 16>& tempMasks, uint8_t addrMask, bool writesCmp) noexcept {
        for (size_t t = 0U; t < 16U; ++t) {
            TempKnown[t] = static_cast<uint8_t>(TempKnown[t] & ~tempMasks[t]);
        }
        AddrKnown = static_cast<uint8_t>(AddrKnown & ~addrMask);
        if (writesCmp) {
            CmpKnown = 0U;
        }
    }

    void StepDataInst(const DecodedInst& inst) noexcept {
        if (Floats == nullptr || inst.Op == DecodedOp::Nop) return;
        if (inst.Op == DecodedOp::Cmp) {
            float a0 = 0.0F, b0 = 0.0F, a1 = 0.0F, b1 = 0.0F;
            Rows da0{}, db0{}, da1{}, db1{};
            if (ReadLane(inst.Src[0], 0U, a0, da0) && ReadLane(inst.Src[1], 0U, b0, db0)) {
                CmpVal[0] = EvalCompareOp(inst.Dst, a0, b0);
                CmpDeps[0] = Union(da0, db0);
                CmpKnown |= 1U;
            } else {
                CmpKnown = static_cast<uint8_t>(CmpKnown & ~1U);
            }
            if (ReadLane(inst.Src[0], 1U, a1, da1) && ReadLane(inst.Src[1], 1U, b1, db1)) {
                CmpVal[1] = EvalCompareOp(inst.WriteMask, a1, b1);
                CmpDeps[1] = Union(da1, db1);
                CmpKnown |= 2U;
            } else {
                CmpKnown = static_cast<uint8_t>(CmpKnown & ~2U);
            }
            return;
        }
        if (inst.Op == DecodedOp::Mova) {
            if ((inst.WriteMask & 0x8U) != 0U) {
                float v0 = 0.0F;
                Rows d0{};
                if (ReadLane(inst.Src[0], 0U, v0, d0) && std::isfinite(v0) &&
                    v0 >= -2147483648.0F && v0 < 2147483648.0F) {
                    AddrVal[0] = static_cast<int32_t>(v0);
                    AddrDeps[0] = d0;
                    AddrKnown |= 1U;
                } else {
                    AddrKnown = static_cast<uint8_t>(AddrKnown & ~1U);
                }
            }
            if ((inst.WriteMask & 0x4U) != 0U) {
                float v1 = 0.0F;
                Rows d1{};
                if (ReadLane(inst.Src[0], 1U, v1, d1) && std::isfinite(v1) &&
                    v1 >= -2147483648.0F && v1 < 2147483648.0F) {
                    AddrVal[1] = static_cast<int32_t>(v1);
                    AddrDeps[1] = d1;
                    AddrKnown |= 2U;
                } else {
                    AddrKnown = static_cast<uint8_t>(AddrKnown & ~2U);
                }
            }
            return;
        }
        if (inst.Dst < 0x10U || inst.Dst >= 0x20U || inst.WriteMask == 0U) {
            return;
        }
        const unsigned t = static_cast<unsigned>(inst.Dst - 0x10U);
        const auto writeLane = [&](unsigned c, bool known, float v, const Rows& d) noexcept {
            const uint8_t bit = static_cast<uint8_t>(0x8U >> c);
            if ((inst.WriteMask & bit) == 0U) return;
            if (known) {
                TempVal[t][c] = v;
                TempDeps[t][c] = d;
                TempKnown[t] |= bit;
            } else {
                TempKnown[t] = static_cast<uint8_t>(TempKnown[t] & ~bit);
            }
        };
        if (inst.Op == DecodedOp::Dp4 || inst.Op == DecodedOp::Dp3 || inst.Op == DecodedOp::Dph) {
            const unsigned kCount = inst.Op == DecodedOp::Dp4 ? 4U : 3U;
            bool ok = true;
            float acc = 0.0F;
            Rows d{};
            for (unsigned k = 0U; k < kCount; ++k) {
                float a = 0.0F, b = 0.0F;
                Rows da{}, db{};
                if (!ReadLane(inst.Src[0], k, a, da) || !ReadLane(inst.Src[1], k, b, db)) {
                    ok = false;
                    break;
                }
                acc += Multiply(a, b);
                d = Union(d, Union(da, db));
            }
            if (ok && inst.Op == DecodedOp::Dph) {
                float b3 = 0.0F;
                Rows db3{};
                if (!ReadLane(inst.Src[1], 3U, b3, db3)) {
                    ok = false;
                } else {
                    acc += b3;
                    d = Union(d, db3);
                }
            }
            for (unsigned c = 0U; c < 4U; ++c) writeLane(c, ok, acc, d);
            return;
        }
        if (inst.Op == DecodedOp::Ex2 || inst.Op == DecodedOp::Lg2 ||
            inst.Op == DecodedOp::Rcp || inst.Op == DecodedOp::Rsq) {
            float a = 0.0F;
            Rows da{};
            const bool ok = ReadLane(inst.Src[0], 0U, a, da);
            float res = 0.0F;
            if (ok) {
                if (inst.Op == DecodedOp::Ex2) res = std::exp2(a);
                else if (inst.Op == DecodedOp::Lg2) res = std::log2(a);
                else if (inst.Op == DecodedOp::Rcp) res = 1.0F / a;
                else res = 1.0F / std::sqrt(a);
            }
            for (unsigned c = 0U; c < 4U; ++c) writeLane(c, ok, res, da);
            return;
        }
        if (inst.Op == DecodedOp::Dst) {
            writeLane(0U, true, 1.0F, {});
            {
                float a = 0.0F, b = 0.0F;
                Rows da{}, db{};
                const bool ok = ReadLane(inst.Src[0], 1U, a, da) && ReadLane(inst.Src[1], 1U, b, db);
                writeLane(1U, ok, ok ? Multiply(a, b) : 0.0F, Union(da, db));
            }
            {
                float a = 0.0F;
                Rows da{};
                const bool ok = ReadLane(inst.Src[0], 2U, a, da);
                writeLane(2U, ok, a, da);
            }
            {
                float b = 0.0F;
                Rows db{};
                const bool ok = ReadLane(inst.Src[1], 3U, b, db);
                writeLane(3U, ok, b, db);
            }
            return;
        }
        for (unsigned c = 0U; c < 4U; ++c) {
            if ((inst.WriteMask & (0x8U >> c)) == 0U) continue;
            float a = 0.0F, b = 0.0F, s3 = 0.0F;
            Rows da{}, db{}, dc{};
            if (inst.Op == DecodedOp::MovFast || inst.Op == DecodedOp::Mov) {
                const bool ok = ReadLane(inst.Src[0], c, a, da);
                writeLane(c, ok, a, da);
            } else if (inst.Op == DecodedOp::Flr) {
                const bool ok = ReadLane(inst.Src[0], c, a, da);
                writeLane(c, ok, ok ? std::floor(a) : 0.0F, da);
            } else if (inst.Op == DecodedOp::Mad) {
                const bool ok = ReadLane(inst.Src[0], c, a, da) &&
                                ReadLane(inst.Src[1], c, b, db) &&
                                ReadLane(inst.Src[2], c, s3, dc);
                writeLane(c, ok, ok ? (Multiply(a, b) + s3) : 0.0F, Union(Union(da, db), dc));
            } else {
                const bool ok = ReadLane(inst.Src[0], c, a, da) && ReadLane(inst.Src[1], c, b, db);
                float res = 0.0F;
                if (ok) {
                    switch (inst.Op) {
                    case DecodedOp::Mul: res = Multiply(a, b); break;
                    case DecodedOp::Add: res = a + b; break;
                    case DecodedOp::Max: res = (a > b) ? a : b; break;
                    case DecodedOp::Min: res = (a < b) ? a : b; break;
                    case DecodedOp::Sge: res = (a >= b) ? 1.0F : 0.0F; break;
                    case DecodedOp::Slt: res = (a < b) ? 1.0F : 0.0F; break;
                    default: writeLane(c, false, 0.0F, {}); continue;
                    }
                }
                writeLane(c, ok, res, Union(da, db));
            }
        }
    }

    void TryResolveUniformMovaOperands(DecodedInst& inst) noexcept {
        if (Floats == nullptr || inst.Op == DecodedOp::Nop) return;
        const unsigned srcCount = DataOpSourceCount(inst.Op);
        for (unsigned s = 0U; s < srcCount; ++s) {
            auto& src = inst.Src[s];
            if (src.Reg < 0x20U || src.AddrReg == 0U || src.AddrReg > 2U) continue;
            const unsigned addrIdx = static_cast<unsigned>(src.AddrReg - 1U);
            if ((AddrKnown & (1U << addrIdx)) == 0U) continue;
            int32_t offset = AddrVal[addrIdx];
            if (offset < -128 || offset > 127) offset = 0;
            const uint32_t idx =
                static_cast<uint32_t>((static_cast<int32_t>(src.Reg - 0x20U) + offset) & 0x7F);
            if (idx >= 96U) continue;
            src.Reg = static_cast<uint8_t>(0x20U + idx);
            src.AddrReg = 0U;
            if ((AddrDeps[addrIdx][0] | AddrDeps[addrIdx][1]) != 0ULL) {
                FoldedCondReads = Union(FoldedCondReads, AddrDeps[addrIdx]);
                AnyFolded = true;
            }
        }
    }

    [[nodiscard]] bool TryEvalUniformCondition(uint8_t condPacked, bool& resultOut) noexcept {
        if (Floats == nullptr) return false;
        const uint8_t op = condPacked & 3U;
        const bool needX = (op != 3U);
        const bool needY = (op != 2U);
        if ((needX && (CmpKnown & 1U) == 0U) || (needY && (CmpKnown & 2U) == 0U)) {
            return false;
        }
        resultOut = EvalCondition(condPacked, CmpVal);
        if (needX) {
            FoldedCondReads = Union(FoldedCondReads, CmpDeps[0]);
        }
        if (needY) {
            FoldedCondReads = Union(FoldedCondReads, CmpDeps[1]);
        }
        AnyFolded = true;
        return true;
    }
};

inline void BuildFlatVariant(const DecodedProgram& prog, uint32_t entryPoint, uint16_t boolMask,
                             const std::array<std::array<uint8_t, 4>, 4>* intUniforms,
                             const std::array<uint32_t, 4>& loopInts, bool hasLoopInts,
                             FlatVariant& out,
                             const std::array<Vector, 96>* floatUniforms = nullptr) {
    out.EntryPoint = entryPoint;
    out.BoolMask = boolMask;
    out.HasLoopInts = hasLoopInts;
    out.LoopInts = loopInts;
    out.Valid = true;
    out.StraightLine = false;
    out.HasMova = false;
    out.BuiltWithFloatUniforms = (floatUniforms != nullptr);
    out.UsesFoldedFloatConds = false;
    out.StaticTaintReady = false;
    out.StaticOutputProvenanceReady = false;
    out.CfgAlphaProvenanceValid = false;
    out.CfgAlphaLoopIntDependent = false;
    out.CfgAlphaGuardedUnsolvable = false;
    out.CfgAlphaGuardedEverSolved = false;
    out.CfgAlphaGuardedUnknownMisses = 0U;
    out.CfgTaintChecked = false;
    out.CfgTaintValid = false;
    out.CfgTaintUsesLoopInts = false;
    out.ExecutedLoop = false;
    out.HitUnunrolledLoop = false;
    out.HitDynamicBranch = false;
    out.StaticReadMask = {};
    out.CondUniformReads = {};
    out.CondUniformSnapshot.clear();
    out.TempZeroMask = 0xFFFFU;
    out.OutputZeroMask = 0xFFFFU;
    out.Insts.clear();
    out.SliceMru = 0U;
    out.SliceNext = 0U;
    for (auto& slice : out.Slices) {
        slice.Valid = false;
        slice.HasStraightLine = false;
        slice.BuiltWithFloatUniforms = false;
        slice.UsesFoldedFloatConds = false;
        slice.CondUniformReads = {};
        slice.CondUniformSnapshot.clear();
        slice.Insts.clear();
    }

    const DecodedInst* const base = prog.Insts.data();
    const uint32_t codeSize = static_cast<uint32_t>(prog.Insts.size());
    if (entryPoint >= codeSize) return;

    const bool trackUniformConds = (floatUniforms != nullptr && (prog.HasDynamicBranches || prog.HasMova));
    UniformCondTracker condTracker(trackUniformConds ? floatUniforms : nullptr);
    bool anyUnresolvedMovaUse = false;

    RingStack<CallEntry, 4> calls;
    RingStack<IfEntry, 8> ifs;
    RingStack<LoopEntry, 4> loops;
    uint8_t activeScopes = 0U;
    int32_t curAL = 0;
    uint32_t pc = entryPoint;
    constexpr uint32_t kMaxFlatSteps = 512U;

    for (uint32_t step = 0; step < kMaxFlatSteps; ++step) {
        if (pc >= codeSize) {
            out.Insts.clear();
            return;
        }
        const DecodedInst& inst = base[pc];
        const uint32_t next = pc + 1U;
        if (inst.Op == DecodedOp::End) {
            if (!anyUnresolvedMovaUse) {
                out.Insts.erase(
                    std::remove_if(out.Insts.begin(), out.Insts.end(),
                                   [](const DecodedInst& di) noexcept { return di.Op == DecodedOp::Mova; }),
                    out.Insts.end());
            }
            out.Insts.push_back(inst);
            out.StraightLine = true;
            if (condTracker.AnyFolded) {
                out.UsesFoldedFloatConds = true;
                out.CondUniformReads = condTracker.FoldedCondReads;
                PopulateCondUniformSnapshot(out.CondUniformReads, *floatUniforms,
                                            out.CondUniformSnapshot);
            }
            ComputeZeroMasks(out.Insts, out.TempZeroMask, out.OutputZeroMask);
            return;
        }
        uint32_t target = next;
        bool breakLoop = false;
        if (inst.Op <= DecodedOp::Nop) {
            if (inst.Op != DecodedOp::Nop) {
                DecodedInst emitted = inst;
                if (!ResolveAlOperands(emitted, curAL)) {
                    out.Insts.clear();
                    return;
                }
                if (trackUniformConds) {
                    condTracker.TryResolveUniformMovaOperands(emitted);
                    condTracker.StepDataInst(emitted);
                }
                bool instUsesAddr = false;
                const unsigned srcCount = DataOpSourceCount(emitted.Op);
                for (unsigned s = 0U; s < srcCount; ++s) {
                    if (emitted.Src[s].AddrReg != 0U) {
                        instUsesAddr = true;
                        break;
                    }
                }
                if (instUsesAddr || (emitted.Op == DecodedOp::Mova && !trackUniformConds)) {
                    anyUnresolvedMovaUse = true;
                    out.HasMova = true;
                }
                out.Insts.push_back(emitted);
            }
        } else {
            switch (inst.Op) {
            case DecodedOp::Break:
                if ((activeScopes & 4U) == 0U) {
                    out.Insts.clear();
                    return;
                }
                breakLoop = true;
                break;
            case DecodedOp::Breakc: {
                bool condTrue = false;
                if (trackUniformConds &&
                    condTracker.TryEvalUniformCondition(inst.WriteMask, condTrue)) {
                    if (condTrue) {
                        if ((activeScopes & 4U) == 0U) {
                            out.Insts.clear();
                            return;
                        }
                        breakLoop = true;
                    }
                    break;
                }
                out.HitDynamicBranch = true;
                out.Insts.clear();
                return;
            }
            case DecodedOp::Call:
                calls.Push({inst.EndOrCount, next});
                activeScopes |= 1U;
                target = inst.Target;
                break;
            case DecodedOp::Callc: {
                bool condTrue = false;
                if (trackUniformConds &&
                    condTracker.TryEvalUniformCondition(inst.WriteMask, condTrue)) {
                    if (condTrue) {
                        calls.Push({inst.EndOrCount, next});
                        activeScopes |= 1U;
                        target = inst.Target;
                    }
                    break;
                }
                out.HitDynamicBranch = true;
                out.Insts.clear();
                return;
            }
            case DecodedOp::Callu:
                if (((boolMask >> inst.UniformId) & 1U) != 0U) {
                    calls.Push({inst.EndOrCount, next});
                    activeScopes |= 1U;
                    target = inst.Target;
                }
                break;
            case DecodedOp::Ifu:
                if (((boolMask >> inst.UniformId) & 1U) != 0U) {
                    ifs.Push({inst.Target, inst.EndOrCount});
                    activeScopes |= 2U;
                } else {
                    target = inst.Target;
                }
                break;
            case DecodedOp::Ifc: {
                bool condTrue = false;
                if (trackUniformConds &&
                    condTracker.TryEvalUniformCondition(inst.WriteMask, condTrue)) {
                    if (condTrue) {
                        ifs.Push({inst.Target, inst.EndOrCount});
                        activeScopes |= 2U;
                    } else {
                        target = inst.Target;
                    }
                    break;
                }
                out.HitDynamicBranch = true;
                out.Insts.clear();
                return;
            }
            case DecodedOp::Loop: {
                out.ExecutedLoop = true;
                if (intUniforms == nullptr) {
                    out.HitUnunrolledLoop = true;
                    out.Insts.clear();
                    return;
                }
                const auto& parameters = (*intUniforms)[inst.UniformId];
                loops.Push({next, inst.EndOrCount, parameters[0], parameters[2],
                            static_cast<uint8_t>(curAL)});
                activeScopes |= 4U;
                curAL = parameters[1];
                break;
            }
            case DecodedOp::Jmpc: {
                bool condTrue = false;
                if (trackUniformConds &&
                    condTracker.TryEvalUniformCondition(inst.WriteMask, condTrue)) {
                    if (condTrue) {
                        target = inst.Target;
                    }
                    break;
                }
                out.HitDynamicBranch = true;
                out.Insts.clear();
                return;
            }
            case DecodedOp::Jmpu:
                if ((((boolMask >> inst.UniformId) & 1U) != 0U) == (inst.WriteMask != 0U)) {
                    target = inst.Target;
                }
                break;
            default:
                out.Insts.clear();
                return;
            }
        }
        pc = target;
        if (activeScopes != 0U) {
            if ((activeScopes & 1U) != 0U && calls.Top().EndAddress == next) {
                uint32_t callPc = next;
                for (unsigned popped = 0; popped < 4U; ++popped) {
                    if (calls.Empty() || calls.Top().EndAddress != callPc) break;
                    if (popped < 3U) {
                        pc = calls.Top().ReturnAddress;
                        callPc = pc;
                    }
                    calls.Pop();
                }
                if (calls.Empty()) activeScopes &= ~1U;
            }
            if ((activeScopes & 2U) != 0U && ifs.Top().ElseAddress == next) {
                pc = ifs.Top().EndAddress;
                ifs.Pop();
                if (ifs.Empty()) activeScopes &= ~2U;
            }
            if ((activeScopes & 4U) != 0U && (loops.Top().EndAddress == next || breakLoop)) {
                auto& loop = loops.Top();
                curAL += loop.Increment;
                if (!breakLoop && loop.Remaining-- != 0U) {
                    pc = loop.EntryAddress;
                } else {
                    pc = loop.EndAddress;
                    if (loops.Size() > 1U) curAL = loop.PreviousCounter;
                    loops.Pop();
                    if (loops.Empty()) activeScopes &= ~4U;
                }
            }
        }
    }
    if (out.ExecutedLoop) {
        out.HitUnunrolledLoop = true;
    }
    out.Insts.clear();
}

[[nodiscard]] inline FlatVariant& GetFlatVariant(
    DecodedProgram& prog, uint32_t entryPoint, uint16_t boolMask,
    const std::array<std::array<uint8_t, 4>, 4>* intUniforms = nullptr,
    const std::array<Vector, 96>* floatUniforms = nullptr) {
    boolMask &= prog.UsedBoolMask;
    const bool hasLoopInts = (prog.UsedLoopIntMask != 0U) && (intUniforms != nullptr);
    const std::array<uint32_t, 4> loopInts =
        hasLoopInts ? PackLoopIntUniforms(prog.UsedLoopIntMask, intUniforms) : std::array<uint32_t, 4>{};
    const auto matches = [&](const FlatVariant& entry) noexcept {
        if (!entry.Valid || entry.EntryPoint != entryPoint || entry.BoolMask != boolMask ||
            entry.HasLoopInts != hasLoopInts || (hasLoopInts && entry.LoopInts != loopInts)) {
            return false;
        }
        if (entry.UsesFoldedFloatConds) {
            return floatUniforms != nullptr &&
                   MatchesCondUniformSnapshot(entry.CondUniformSnapshot, *floatUniforms);
        }
        if (((!entry.StraightLine && entry.HitDynamicBranch) || entry.HasMova) &&
            !entry.BuiltWithFloatUniforms && floatUniforms != nullptr) {
            return false;
        }
        return true;
    };
    if (prog.FlatCache.empty()) {
        prog.FlatCache.resize(DecodedProgram::kFlatCacheSize);
        prog.FlatMru = 0U;
        prog.FlatNext = 0U;
    }
    auto& mruEntry = prog.FlatCache[prog.FlatMru];
    if (matches(mruEntry)) [[likely]] {
        return mruEntry;
    }
    for (size_t i = 0; i < prog.FlatCache.size(); ++i) {
        if (i == prog.FlatMru) continue;
        auto& entry = prog.FlatCache[i];
        if (matches(entry)) {
            prog.FlatMru = static_cast<uint8_t>(i);
            return entry;
        }
    }
    const uint8_t slot = prog.FlatNext;
    prog.FlatNext = static_cast<uint8_t>((slot + 1U) % prog.FlatCache.size());
    BuildFlatVariant(prog, entryPoint, boolMask,
                     prog.UsedLoopIntMask != 0U ? intUniforms : nullptr,
                     loopInts, hasLoopInts, prog.FlatCache[slot], floatUniforms);
    prog.FlatMru = slot;
    return prog.FlatCache[slot];
}

struct AffineLane {
    PicaSliceValueClass Class = PicaSliceValueClass::Zero;
    uint64_t DepMask = 0U;
    uint64_t DupMask = 0U;
};

template <bool WithFloatUniforms, bool AssumeMovaFixed = false>
[[nodiscard]] inline bool AnalyzeAffineSliceImpl(
    const std::vector<DecodedInst>& insts, uint8_t targetOutReg,
    const std::array<Vector, 96>* floatUniforms,
    std::array<PicaSliceValueClass, 4>& outClass,
    std::array<uint64_t, 4>& outDepMask,
    std::array<uint64_t, 4>& outDupMask,
    bool* hasMovaOut = nullptr,
    bool* movaUniformOnlyOut = nullptr,
    uint16_t* inputRegMaskOut = nullptr,
    Rows* staticUniformReadsOut = nullptr,
    uint64_t* addrDepMaskOut = nullptr) noexcept {
    std::array<std::array<AffineLane, 4>, 16> temp;
    uint16_t tempValidMask = 0U;
    std::array<AffineLane, 4> target{};
    std::array<bool, 2> addrUniformOnly{true, true};
    std::array<uint64_t, 2> addrDep{0U, 0U};
    bool hasMova = false;
    bool movaUniformOnly = true;
    uint16_t inputRegMask = 0U;
    Rows staticReads{};
    uint64_t totalAddrDep = 0U;

    const auto noteOperandMeta = [&](const DecodedOperand& op) noexcept {
        if constexpr (!WithFloatUniforms && !AssumeMovaFixed) {
            if (op.Reg < 0x10U) {
                inputRegMask |= static_cast<uint16_t>(1U << op.Reg);
            } else if (op.Reg >= 0x20U && op.AddrReg == 0U) {
                const uint32_t idx = static_cast<uint32_t>(op.Reg - 0x20U);
                if (idx < 96U) {
                    staticReads[idx >> 6U] |= uint64_t{1} << (idx & 63U);
                }
            }
        }
    };

    bool uniformFinite = true;
    const auto readLane = [&](const DecodedOperand& op, unsigned comp) noexcept -> AffineLane {
        if (op.Reg < 0x10U) {
            const unsigned scalar = static_cast<unsigned>(op.Reg) * 4U + op.Swz[comp];
            return {PicaSliceValueClass::Affine, uint64_t{1} << scalar, 0U};
        }
        if (op.Reg < 0x20U) {
            const unsigned t = op.Reg - 0x10U;
            if (((tempValidMask >> t) & 1U) == 0U) {
                return {PicaSliceValueClass::Zero, 0U, 0U};
            }
            return temp[t][op.Swz[comp]];
        }
        if (op.AddrReg == 0U) {
            if constexpr (WithFloatUniforms) {
                const uint32_t idx = static_cast<uint32_t>(op.Reg - 0x20U);
                if (idx < 96U) {
                    const float val = (*floatUniforms)[idx][op.Swz[comp]];
                    if (!std::isfinite(val)) {
                        uniformFinite = false;
                        return {PicaSliceValueClass::NonAffine, 0U, 0U};
                    }
                    if (val == 0.0F) {
                        return {PicaSliceValueClass::Zero, 0U, 0U};
                    }
                }
            }
            return {PicaSliceValueClass::Uniform, 0U, 0U};
        }
        if (op.AddrReg == 1U || op.AddrReg == 2U) {
            if constexpr (AssumeMovaFixed) {
                return {PicaSliceValueClass::Uniform, 0U, 0U};
            }
            if (addrUniformOnly[op.AddrReg - 1U]) {
                return {PicaSliceValueClass::Uniform, 0U, 0U};
            }
            const uint64_t dep = addrDep[op.AddrReg - 1U];
            return {PicaSliceValueClass::NonAffine, dep, dep};
        }
        return {PicaSliceValueClass::NonAffine, ~uint64_t{0ULL}, ~uint64_t{0ULL}};
    };

    const auto combineAdd = [](const AffineLane& a, const AffineLane& b) noexcept -> AffineLane {
        if (a.Class == PicaSliceValueClass::Zero) return b;
        if (b.Class == PicaSliceValueClass::Zero) return a;
        const uint64_t dep = a.DepMask | b.DepMask;
        const uint64_t dup = a.DupMask | b.DupMask | (a.DepMask & b.DepMask);
        if (a.Class == PicaSliceValueClass::NonAffine || b.Class == PicaSliceValueClass::NonAffine) {
            return {PicaSliceValueClass::NonAffine, dep, dup};
        }
        const auto cls = a.Class > b.Class ? a.Class : b.Class;
        return {cls, dep, dup};
    };

    const auto combineMul = [](const AffineLane& a, const AffineLane& b) noexcept -> AffineLane {
        if (a.Class == PicaSliceValueClass::Zero || b.Class == PicaSliceValueClass::Zero) {
            return {PicaSliceValueClass::Zero, 0U, 0U};
        }
        if (a.Class == PicaSliceValueClass::Uniform && b.Class == PicaSliceValueClass::Uniform) {
            return {PicaSliceValueClass::Uniform, 0U, 0U};
        }
        if (a.Class == PicaSliceValueClass::Uniform && b.Class == PicaSliceValueClass::Affine) {
            return b;
        }
        if (a.Class == PicaSliceValueClass::Affine && b.Class == PicaSliceValueClass::Uniform) {
            return a;
        }
        const uint64_t dep = a.DepMask | b.DepMask;
        const uint64_t dup = a.DupMask | b.DupMask | (a.DepMask & b.DepMask);
        return {PicaSliceValueClass::NonAffine, dep, dup};
    };

    bool cmpUniform = true;
    bool inBranch = false;
    bool branchCmpUniform = true;
    size_t branchEndIdx = 0U;
    std::array<std::array<AffineLane, 4>, 16> savedTemp{};
    uint16_t savedTempValidMask = 0U;
    std::array<AffineLane, 4> savedTarget{};
    std::array<bool, 2> savedAddrUniformOnly{true, true};
    std::array<uint64_t, 2> savedAddrDep{0U, 0U};
    std::array<uint8_t, 16> branchWrittenTemp{};
    uint8_t branchWrittenTarget = 0U;

    const auto joinBranchLane = [&](const AffineLane& taken, const AffineLane& fall,
                                    bool uniformCond) noexcept -> AffineLane {
        const uint64_t dep = taken.DepMask | fall.DepMask;
        const uint64_t dup = taken.DupMask | fall.DupMask;
        if (!uniformCond) {
            return {PicaSliceValueClass::NonAffine, dep, dep};
        }
        const auto cls = taken.Class > fall.Class ? taken.Class : fall.Class;
        return {cls, dep, dup};
    };

    const auto finishBranchIfAt = [&](size_t idx) noexcept {
        if (!inBranch || idx != branchEndIdx) return;
        inBranch = false;
        const uint16_t unionMask = savedTempValidMask | tempValidMask;
        for (uint16_t bits = unionMask; bits != 0U; bits &= static_cast<uint16_t>(bits - 1U)) {
            const unsigned t = static_cast<unsigned>(std::countr_zero(bits));
            const uint8_t written = branchWrittenTemp[t];
            if (written == 0U) continue;
            const bool hadSaved = ((savedTempValidMask >> t) & 1U) != 0U;
            const bool hadCur = ((tempValidMask >> t) & 1U) != 0U;
            for (unsigned c = 0U; c < 4U; ++c) {
                if ((written & (0x8U >> c)) == 0U) continue;
                const AffineLane s = hadSaved ? savedTemp[t][c] : AffineLane{};
                const AffineLane cur = hadCur ? temp[t][c] : AffineLane{};
                temp[t][c] = joinBranchLane(s, cur, branchCmpUniform);
            }
        }
        tempValidMask = unionMask;
        if (branchWrittenTarget != 0U) {
            for (unsigned c = 0U; c < 4U; ++c) {
                if ((branchWrittenTarget & (0x8U >> c)) == 0U) continue;
                target[c] = joinBranchLane(savedTarget[c], target[c], branchCmpUniform);
            }
        }
        for (unsigned a = 0U; a < 2U; ++a) {
            addrUniformOnly[a] = addrUniformOnly[a] && savedAddrUniformOnly[a];
            addrDep[a] |= savedAddrDep[a];
            if (!addrUniformOnly[a]) movaUniformOnly = false;
        }
    };

    for (size_t instIdx = 0U; instIdx < insts.size(); ++instIdx) {
        finishBranchIfAt(instIdx);
        const DecodedInst& inst = insts[instIdx];
        if (inst.Op == DecodedOp::End) break;
        if (inst.Op == DecodedOp::Nop) continue;
        if (inst.Op == DecodedOp::Jmpc || inst.Op == DecodedOp::Ifc) {
            if (inBranch) {
                // Nested inline branches are never emitted; conservatively fail.
                return false;
            }
            inBranch = true;
            branchCmpUniform = cmpUniform;
            branchEndIdx = instIdx + 1U + inst.Target;
            savedTemp = temp;
            savedTempValidMask = tempValidMask;
            savedTarget = target;
            savedAddrUniformOnly = addrUniformOnly;
            savedAddrDep = addrDep;
            branchWrittenTemp = {};
            branchWrittenTarget = 0U;
            continue;
        }
        const unsigned srcCount = DataOpSourceCount(inst.Op);
        for (unsigned s = 0U; s < srcCount; ++s) {
            noteOperandMeta(inst.Src[s]);
        }
        if (inst.Op == DecodedOp::Cmp) {
            const AffineLane a0 = readLane(inst.Src[0], 0U);
            const AffineLane a1 = readLane(inst.Src[0], 1U);
            const AffineLane b0 = readLane(inst.Src[1], 0U);
            const AffineLane b1 = readLane(inst.Src[1], 1U);
            cmpUniform = (a0.Class <= PicaSliceValueClass::Uniform) &&
                         (a1.Class <= PicaSliceValueClass::Uniform) &&
                         (b0.Class <= PicaSliceValueClass::Uniform) &&
                         (b1.Class <= PicaSliceValueClass::Uniform);
            continue;
        }
        if (inst.Op == DecodedOp::Mova) {
            hasMova = true;
            if ((inst.WriteMask & 0x8U) != 0U) {
                const AffineLane l0 = readLane(inst.Src[0], 0U);
                addrUniformOnly[0] = l0.Class <= PicaSliceValueClass::Uniform;
                addrDep[0] = l0.DepMask;
                totalAddrDep |= l0.DepMask;
                if (!addrUniformOnly[0]) movaUniformOnly = false;
            }
            if ((inst.WriteMask & 0x4U) != 0U) {
                const AffineLane l1 = readLane(inst.Src[0], 1U);
                addrUniformOnly[1] = l1.Class <= PicaSliceValueClass::Uniform;
                addrDep[1] = l1.DepMask;
                totalAddrDep |= l1.DepMask;
                if (!addrUniformOnly[1]) movaUniformOnly = false;
            }
            continue;
        }
        std::array<AffineLane, 4> res;
        switch (inst.Op) {
        case DecodedOp::MovFast:
        case DecodedOp::Mov:
            for (unsigned c = 0U; c < 4U; ++c) res[c] = readLane(inst.Src[0], c);
            break;
        case DecodedOp::Add:
            for (unsigned c = 0U; c < 4U; ++c) {
                res[c] = combineAdd(readLane(inst.Src[0], c), readLane(inst.Src[1], c));
            }
            break;
        case DecodedOp::Mul:
            for (unsigned c = 0U; c < 4U; ++c) {
                res[c] = combineMul(readLane(inst.Src[0], c), readLane(inst.Src[1], c));
            }
            break;
        case DecodedOp::Mad:
            for (unsigned c = 0U; c < 4U; ++c) {
                res[c] = combineAdd(combineMul(readLane(inst.Src[0], c), readLane(inst.Src[1], c)),
                                    readLane(inst.Src[2], c));
            }
            break;
        case DecodedOp::Dp4: {
            AffineLane acc = combineMul(readLane(inst.Src[0], 0U), readLane(inst.Src[1], 0U));
            for (unsigned k = 1U; k < 4U; ++k) {
                acc = combineAdd(acc, combineMul(readLane(inst.Src[0], k), readLane(inst.Src[1], k)));
            }
            res.fill(acc);
            break;
        }
        case DecodedOp::Dp3: {
            AffineLane acc = combineMul(readLane(inst.Src[0], 0U), readLane(inst.Src[1], 0U));
            for (unsigned k = 1U; k < 3U; ++k) {
                acc = combineAdd(acc, combineMul(readLane(inst.Src[0], k), readLane(inst.Src[1], k)));
            }
            res.fill(acc);
            break;
        }
        case DecodedOp::Dph: {
            AffineLane acc = combineMul(readLane(inst.Src[0], 0U), readLane(inst.Src[1], 0U));
            for (unsigned k = 1U; k < 3U; ++k) {
                acc = combineAdd(acc, combineMul(readLane(inst.Src[0], k), readLane(inst.Src[1], k)));
            }
            acc = combineAdd(acc, readLane(inst.Src[1], 3U));
            res.fill(acc);
            break;
        }
        case DecodedOp::Dst:
            res[0] = {PicaSliceValueClass::Uniform, 0U, 0U};
            res[1] = combineMul(readLane(inst.Src[0], 1U), readLane(inst.Src[1], 1U));
            res[2] = readLane(inst.Src[0], 2U);
            res[3] = readLane(inst.Src[1], 3U);
            break;
        case DecodedOp::Ex2:
        case DecodedOp::Lg2:
        case DecodedOp::Rcp:
        case DecodedOp::Rsq: {
            const AffineLane a0 = readLane(inst.Src[0], 0U);
            const AffineLane lane = a0.Class <= PicaSliceValueClass::Uniform
                                        ? AffineLane{PicaSliceValueClass::Uniform, 0U, 0U}
                                        : AffineLane{PicaSliceValueClass::NonAffine, a0.DepMask, a0.DepMask};
            res.fill(lane);
            break;
        }
        case DecodedOp::Flr:
            for (unsigned c = 0U; c < 4U; ++c) {
                const AffineLane a = readLane(inst.Src[0], c);
                res[c] = a.Class <= PicaSliceValueClass::Uniform
                             ? AffineLane{PicaSliceValueClass::Uniform, 0U, 0U}
                             : AffineLane{PicaSliceValueClass::NonAffine, a.DepMask, a.DepMask};
            }
            break;
        default: // Max, Min, Sge, Slt
            for (unsigned c = 0U; c < 4U; ++c) {
                const AffineLane a = readLane(inst.Src[0], c);
                const AffineLane b = readLane(inst.Src[1], c);
                if (a.Class <= PicaSliceValueClass::Uniform && b.Class <= PicaSliceValueClass::Uniform) {
                    res[c] = {PicaSliceValueClass::Uniform, 0U, 0U};
                } else {
                    const uint64_t dep = a.DepMask | b.DepMask;
                    res[c] = {PicaSliceValueClass::NonAffine, dep, dep};
                }
            }
            break;
        }
        if (inst.Dst < 0x10U) {
            if (inst.Dst == targetOutReg) {
                if (inBranch) branchWrittenTarget |= inst.WriteMask;
                for (unsigned c = 0U; c < 4U; ++c) {
                    if ((inst.WriteMask & (0x8U >> c)) != 0U) target[c] = res[c];
                }
            }
        } else {
            const unsigned t = (inst.Dst - 0x10U) & 0xFU;
            if (inBranch) branchWrittenTemp[t] |= inst.WriteMask;
            auto& dstTemp = temp[t];
            if (((tempValidMask >> t) & 1U) == 0U) {
                tempValidMask |= static_cast<uint16_t>(1U << t);
                if (inst.WriteMask != 0xFU) {
                    dstTemp = {};
                }
            }
            for (unsigned c = 0U; c < 4U; ++c) {
                if ((inst.WriteMask & (0x8U >> c)) != 0U) dstTemp[c] = res[c];
            }
        }
    }
    finishBranchIfAt(insts.size());

    if constexpr (WithFloatUniforms) {
        if (!uniformFinite) return false;
        if (hasMova) {
            // Ensure any uniform row reachable through MOVA is also finite.
            for (const auto& row : *floatUniforms) {
                if (!std::isfinite(row[0]) || !std::isfinite(row[1]) ||
                    !std::isfinite(row[2]) || !std::isfinite(row[3])) {
                    return false;
                }
            }
        }
    }
    for (unsigned c = 0U; c < 4U; ++c) {
        outClass[c] = target[c].Class;
        outDepMask[c] = target[c].DepMask;
        outDupMask[c] = target[c].DupMask;
    }
    if (hasMovaOut != nullptr) *hasMovaOut = hasMova;
    if (movaUniformOnlyOut != nullptr) *movaUniformOnlyOut = movaUniformOnly;
    if (inputRegMaskOut != nullptr) *inputRegMaskOut = inputRegMask;
    if (staticUniformReadsOut != nullptr) *staticUniformReadsOut = staticReads;
    if (addrDepMaskOut != nullptr) *addrDepMaskOut = totalAddrDep;
    return true;
}

struct SkippedControlRegion {
    size_t EmitPos = 0;
    uint8_t WrittenTargetLanes = 0;
    uint8_t WritesAddr = 0;
    bool WritesCmp = false;
    std::array<uint8_t, 16> WrittenTempLanes{};
};

[[nodiscard]] inline bool OuterScopeEndsInRange(const RingStack<CallEntry, 4>& calls,
                                                const RingStack<IfEntry, 8>& ifs,
                                                const RingStack<LoopEntry, 4>& loops,
                                                uint8_t activeScopes, uint32_t lo,
                                                uint32_t hi) noexcept {
    if ((activeScopes & 1U) != 0U) {
        for (size_t i = 0; i < calls.Size(); ++i) {
            const uint32_t endAddr = calls.At(i).EndAddress;
            if (endAddr >= lo && endAddr <= hi) return true;
        }
    }
    if ((activeScopes & 2U) != 0U) {
        for (size_t i = 0; i < ifs.Size(); ++i) {
            const uint32_t elseAddr = ifs.At(i).ElseAddress;
            if (elseAddr >= lo && elseAddr <= hi) return true;
        }
    }
    if ((activeScopes & 4U) != 0U) {
        for (size_t i = 0; i < loops.Size(); ++i) {
            const uint32_t endAddr = loops.At(i).EndAddress;
            if (endAddr >= lo && endAddr <= hi) return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool ScanPureDataRegion(const DecodedInst* base, uint32_t codeSize,
                                             uint32_t startPc, uint32_t endPc, uint8_t targetOutReg,
                                             bool insideCall, size_t callDepth, size_t ifBudget,
                                             SkippedControlRegion& region, uint32_t& maxSteps) noexcept {
    if (startPc > endPc || endPc > codeSize || callDepth > 4U) return false;
    size_t localIfCount = 0U;
    for (uint32_t p = startPc; p < endPc; ++p) {
        if (++maxSteps > 4096U) return false;
        const DecodedInst& di = base[p];
        if (di.Op <= DecodedOp::Nop) {
            if (di.Op == DecodedOp::Mova) {
                if ((di.WriteMask & 0x8U) != 0U) region.WritesAddr |= 1U;
                if ((di.WriteMask & 0x4U) != 0U) region.WritesAddr |= 2U;
            } else if (di.Op == DecodedOp::Cmp) {
                region.WritesCmp = true;
            } else if (di.Op != DecodedOp::Nop && di.WriteMask != 0U) {
                if (di.Dst < 0x10U) {
                    if (di.Dst == targetOutReg) region.WrittenTargetLanes |= di.WriteMask;
                } else {
                    region.WrittenTempLanes[(di.Dst - 0x10U) & 0xFU] |= di.WriteMask;
                }
            }
        } else if (di.Op == DecodedOp::Ifu || di.Op == DecodedOp::Ifc) {
            ++localIfCount;
            if (localIfCount > ifBudget) return false;
            const uint32_t limit = insideCall ? (endPc - 1U) : endPc;
            if (di.Target < p + 1U || di.Target > limit || di.EndOrCount < di.Target ||
                di.EndOrCount > limit) {
                return false;
            }
        } else if (di.Op == DecodedOp::Call || di.Op == DecodedOp::Callu ||
                   di.Op == DecodedOp::Callc) {
            if (callDepth >= 4U || di.Target >= codeSize || di.EndOrCount > codeSize ||
                di.EndOrCount <= di.Target) {
                return false;
            }
            if (insideCall && p + 1U == endPc) return false;
            if (!ScanPureDataRegion(base, codeSize, di.Target, di.EndOrCount, targetOutReg, true,
                                    callDepth + 1U, ifBudget - localIfCount, region, maxSteps)) {
                return false;
            }
        } else if (di.Op == DecodedOp::Jmpu || di.Op == DecodedOp::Jmpc) {
            const uint32_t limit = insideCall ? (endPc - 1U) : endPc;
            if (di.Target <= p || di.Target > limit) return false;
        } else {
            return false;
        }
    }
    return true;
}

struct InlineBranchRegion {
    size_t StartPos = 0; // index of Jmpc or Ifc header in sourceInsts
    size_t EndPos = 0;   // one past last body instruction in sourceInsts
};

[[nodiscard]] inline bool BuildOutputSliceFromInsts(
    const std::vector<DecodedInst>& sourceInsts,
    const std::vector<SkippedControlRegion>& skippedRegions,
    uint8_t targetOutReg, OutputSlice& slice,
    const std::vector<InlineBranchRegion>* inlineBranches = nullptr,
    bool usesLoopInts = false) {
    slice.OutputReg = targetOutReg;
    slice.Valid = true;
    slice.HasStraightLine = false;
    slice.NeedsTargetZero = true;
    slice.HasMova = false;
    slice.MovaIsUniformOnly = true;
    slice.HasDynamicBranch = false;
    slice.UsesLoopInts = usesLoopInts;
    slice.HitUnunrolledLoop = false;
    slice.OutputProvenanceReady = false;
    slice.OutputProvenance = {};
    slice.TempZeroMask = 0xFFFFU;
    slice.InputRegMask = 0xFFFFU;
    slice.StaticUniformReads = {};
    slice.OutputClass.fill(PicaSliceValueClass::NonAffine);
    slice.CompDepMask = {};
    slice.CompDupMask = {};
    slice.AddrDepMask = 0U;
    slice.FixedAddrValid = false;
    slice.FixedAddrClass.fill(PicaSliceValueClass::NonAffine);
    slice.FixedAddrDepMask = {};
    slice.FixedAddrDupMask = {};
    slice.Insts.clear();
    if (sourceInsts.empty()) return false;

    std::array<uint8_t, 16> liveTemp{};
    uint8_t liveTarget = 0xFU;
    uint8_t liveAddr = 0U; // bit 0: a0.x, bit 1: a0.y
    bool liveCmp = false;
    const auto swzLanes = [](const DecodedOperand& src, uint8_t componentMask) noexcept -> uint8_t {
        uint8_t lanes = 0U;
        for (unsigned c = 0; c < 4U; ++c) {
            if ((componentMask & (0x8U >> c)) != 0U) {
                lanes |= static_cast<uint8_t>(0x8U >> src.Swz[c]);
            }
        }
        return lanes;
    };
    const auto markSrcInto = [](const DecodedOperand& src, uint8_t usedLanes,
                                std::array<uint8_t, 16>& lt, uint8_t& la) noexcept {
        if (src.AddrReg == 1U) la |= 1U;
        else if (src.AddrReg == 2U) la |= 2U;
        if (src.Reg >= 0x10U && src.Reg < 0x20U) {
            lt[src.Reg - 0x10U] |= usedLanes;
        }
    };
    const auto processDataInst = [&](const DecodedInst& inst,
                                     std::array<uint8_t, 16>& lt,
                                     uint8_t& ltarget,
                                     uint8_t& la) noexcept {
        if (inst.Op == DecodedOp::Mova) {
            const uint8_t writesAddr = static_cast<uint8_t>(((inst.WriteMask & 0x8U) != 0U ? 1U : 0U) |
                                                            ((inst.WriteMask & 0x4U) != 0U ? 2U : 0U));
            const uint8_t usedAddr = la & writesAddr;
            if (usedAddr != 0U) {
                la &= static_cast<uint8_t>(~writesAddr);
                uint8_t compMask = 0U;
                if ((usedAddr & 1U) != 0U) compMask |= 0x8U;
                if ((usedAddr & 2U) != 0U) compMask |= 0x4U;
                markSrcInto(inst.Src[0], swzLanes(inst.Src[0], compMask), lt, la);
                slice.Insts.push_back(inst);
            }
            return;
        }
        uint8_t usedMask = 0U;
        if (inst.Dst < 0x10U) {
            if (inst.Dst == targetOutReg) {
                usedMask = ltarget & inst.WriteMask;
                if (usedMask != 0U) {
                    ltarget &= static_cast<uint8_t>(~inst.WriteMask);
                }
            }
        } else {
            const uint8_t t = static_cast<uint8_t>((inst.Dst - 0x10U) & 0xFU);
            usedMask = lt[t] & inst.WriteMask;
            if (usedMask != 0U) {
                lt[t] &= static_cast<uint8_t>(~inst.WriteMask);
            }
        }
        if (usedMask != 0U) {
            switch (inst.Op) {
            case DecodedOp::Dp4:
                markSrcInto(inst.Src[0], swzLanes(inst.Src[0], 0xFU), lt, la);
                markSrcInto(inst.Src[1], swzLanes(inst.Src[1], 0xFU), lt, la);
                break;
            case DecodedOp::Dp3:
                markSrcInto(inst.Src[0], swzLanes(inst.Src[0], 0xEU), lt, la);
                markSrcInto(inst.Src[1], swzLanes(inst.Src[1], 0xEU), lt, la);
                break;
            case DecodedOp::Dph:
                markSrcInto(inst.Src[0], swzLanes(inst.Src[0], 0xEU), lt, la);
                markSrcInto(inst.Src[1], swzLanes(inst.Src[1], 0xFU), lt, la);
                break;
            case DecodedOp::Dst:
                markSrcInto(inst.Src[0], swzLanes(inst.Src[0], static_cast<uint8_t>(usedMask & 0x6U)), lt, la);
                markSrcInto(inst.Src[1], swzLanes(inst.Src[1], static_cast<uint8_t>(usedMask & 0x5U)), lt, la);
                break;
            case DecodedOp::Ex2:
            case DecodedOp::Lg2:
            case DecodedOp::Rcp:
            case DecodedOp::Rsq:
                markSrcInto(inst.Src[0], swzLanes(inst.Src[0], 0x8U), lt, la);
                break;
            case DecodedOp::Mad:
                markSrcInto(inst.Src[0], swzLanes(inst.Src[0], usedMask), lt, la);
                markSrcInto(inst.Src[1], swzLanes(inst.Src[1], usedMask), lt, la);
                markSrcInto(inst.Src[2], swzLanes(inst.Src[2], usedMask), lt, la);
                break;
            case DecodedOp::MovFast:
            case DecodedOp::Mov:
            case DecodedOp::Flr:
                markSrcInto(inst.Src[0], swzLanes(inst.Src[0], usedMask), lt, la);
                break;
            default: // Mul, Add, Max, Min, Sge, Slt
                markSrcInto(inst.Src[0], swzLanes(inst.Src[0], usedMask), lt, la);
                markSrcInto(inst.Src[1], swzLanes(inst.Src[1], usedMask), lt, la);
                break;
            }
            slice.Insts.push_back(inst);
        }
    };

    size_t skipIdx = skippedRegions.size();
    const auto checkSkippedAt = [&](size_t emitPos) noexcept -> bool {
        while (skipIdx > 0U && skippedRegions[skipIdx - 1U].EmitPos == emitPos) {
            const auto& region = skippedRegions[--skipIdx];
            if ((region.WrittenTargetLanes & liveTarget) != 0U ||
                (region.WritesAddr & liveAddr) != 0U ||
                (region.WritesCmp && liveCmp)) {
                return false;
            }
            for (unsigned t = 0U; t < 16U; ++t) {
                if ((region.WrittenTempLanes[t] & liveTemp[t]) != 0U) {
                    return false;
                }
            }
        }
        return true;
    };

    size_t branchIdx = inlineBranches != nullptr ? inlineBranches->size() : 0U;
    const size_t n = sourceInsts.size();
    for (size_t i = n; i-- > 0U;) {
        if (branchIdx > 0U && i + 1U == (*inlineBranches)[branchIdx - 1U].EndPos) {
            const auto& br = (*inlineBranches)[--branchIdx];
            const size_t beforeCount = slice.Insts.size();
            std::array<uint8_t, 16> bodyLiveTemp = liveTemp;
            uint8_t bodyLiveTarget = liveTarget;
            uint8_t bodyLiveAddr = liveAddr;
            for (size_t j = br.EndPos; j-- > br.StartPos + 1U;) {
                const DecodedInst& bi = sourceInsts[j];
                if (bi.Op == DecodedOp::End || bi.Op == DecodedOp::Nop || bi.Op == DecodedOp::Cmp) {
                    continue;
                }
                processDataInst(bi, bodyLiveTemp, bodyLiveTarget, bodyLiveAddr);
            }
            const size_t keptBody = slice.Insts.size() - beforeCount;
            if (keptBody > 0U) {
                for (unsigned t = 0U; t < 16U; ++t) {
                    liveTemp[t] |= bodyLiveTemp[t];
                }
                liveTarget |= bodyLiveTarget;
                liveAddr |= bodyLiveAddr;
                DecodedInst hdr = sourceInsts[br.StartPos];
                hdr.Target = static_cast<uint16_t>(keptBody);
                slice.Insts.push_back(hdr);
                slice.HasDynamicBranch = true;
                liveCmp = true;
            }
            i = br.StartPos;
            if (!checkSkippedAt(i)) {
                slice.Insts.clear();
                return false;
            }
            continue;
        }
        const DecodedInst& inst = sourceInsts[i];
        if (inst.Op == DecodedOp::End || inst.Op == DecodedOp::Nop) {
            if (!checkSkippedAt(i)) {
                slice.Insts.clear();
                return false;
            }
            continue;
        }
        if (inst.Op == DecodedOp::Cmp) {
            if (liveCmp) {
                markSrcInto(inst.Src[0], swzLanes(inst.Src[0], 0xCU), liveTemp, liveAddr);
                markSrcInto(inst.Src[1], swzLanes(inst.Src[1], 0xCU), liveTemp, liveAddr);
                slice.Insts.push_back(inst);
                liveCmp = false;
            }
            if (!checkSkippedAt(i)) {
                slice.Insts.clear();
                return false;
            }
            continue;
        }
        processDataInst(inst, liveTemp, liveTarget, liveAddr);
        if (!checkSkippedAt(i)) {
            slice.Insts.clear();
            return false;
        }
    }
    if (skipIdx != 0U || branchIdx != 0U) {
        slice.Insts.clear();
        return false;
    }

    std::reverse(slice.Insts.begin(), slice.Insts.end());
    DecodedInst endInst{};
    endInst.Op = DecodedOp::End;
    slice.Insts.push_back(endInst);
    uint16_t sliceOutZeroMask = 0xFFFFU;
    ComputeZeroMasks(slice.Insts, slice.TempZeroMask, sliceOutZeroMask);
    slice.NeedsTargetZero = ((sliceOutZeroMask >> targetOutReg) & 1U) != 0U;
    (void)AnalyzeAffineSliceImpl<false>(slice.Insts, targetOutReg, nullptr, slice.OutputClass,
                                        slice.CompDepMask, slice.CompDupMask, &slice.HasMova,
                                        &slice.MovaIsUniformOnly, &slice.InputRegMask,
                                        &slice.StaticUniformReads, &slice.AddrDepMask);
    if (slice.HasMova && !slice.MovaIsUniformOnly && slice.AddrDepMask != 0ULL &&
        std::popcount(slice.AddrDepMask) <= 2) {
        slice.FixedAddrValid = AnalyzeAffineSliceImpl<false, true>(
            slice.Insts, targetOutReg, nullptr, slice.FixedAddrClass,
            slice.FixedAddrDepMask, slice.FixedAddrDupMask);
    }
    slice.HasStraightLine = true;
    return true;
}

inline void BuildOutputFlatSlice(const DecodedProgram& prog, uint32_t entryPoint, uint16_t boolMask,
                                 const std::array<std::array<uint8_t, 4>, 4>* intUniforms,
                                 uint8_t targetOutReg, OutputSlice& slice,
                                 const std::array<Vector, 96>* floatUniforms = nullptr) {
    slice.OutputReg = targetOutReg;
    slice.Valid = true;
    slice.HasStraightLine = false;
    slice.NeedsTargetZero = true;
    slice.HitUnunrolledLoop = false;
    slice.BuiltWithFloatUniforms = (floatUniforms != nullptr);
    slice.UsesFoldedFloatConds = false;
    slice.CondUniformReads = {};
    slice.CondUniformSnapshot.clear();
    slice.OutputProvenanceReady = false;
    slice.OutputProvenance = {};
    slice.TempZeroMask = 0xFFFFU;
    slice.InputRegMask = 0xFFFFU;
    slice.Insts.clear();

    const DecodedInst* const base = prog.Insts.data();
    const uint32_t codeSize = static_cast<uint32_t>(prog.Insts.size());
    if (entryPoint >= codeSize) return;

    const bool trackUniformConds = (floatUniforms != nullptr && (prog.HasDynamicBranches || prog.HasMova));
    UniformCondTracker condTracker(trackUniformConds ? floatUniforms : nullptr);

    std::vector<DecodedInst> emitted;
    emitted.reserve(64U);
    std::vector<SkippedControlRegion> skipped;
    std::vector<InlineBranchRegion> inlineBranches;
    bool usesLoopInts = false;

    const auto finishSlice = [&]() {
        if (BuildOutputSliceFromInsts(emitted, skipped, targetOutReg, slice,
                                      &inlineBranches, usesLoopInts) &&
            condTracker.AnyFolded) {
            slice.UsesFoldedFloatConds = true;
            slice.CondUniformReads = condTracker.FoldedCondReads;
            slice.StaticUniformReads = Union(slice.StaticUniformReads, slice.CondUniformReads);
            PopulateCondUniformSnapshot(slice.CondUniformReads, *floatUniforms,
                                        slice.CondUniformSnapshot);
        }
    };

    const auto tryEmitInlinePureBlock = [&](const DecodedInst& branchInst, uint32_t bodyStart,
                                            uint32_t bodyEnd, int32_t alVal) -> bool {
        if (bodyEnd <= bodyStart || bodyEnd - bodyStart > 16U) {
            return false;
        }
        for (uint32_t p = bodyStart; p < bodyEnd; ++p) {
            const DecodedInst& di = base[p];
            if (di.Op > DecodedOp::Nop || di.Op == DecodedOp::Cmp) {
                return false;
            }
        }
        const size_t startPos = emitted.size();
        DecodedInst hdr = branchInst;
        hdr.Target = 0U;
        emitted.push_back(hdr);
        for (uint32_t p = bodyStart; p < bodyEnd; ++p) {
            const DecodedInst& di = base[p];
            if (di.Op == DecodedOp::Nop) continue;
            DecodedInst resolved = di;
            if (!ResolveAlOperands(resolved, alVal)) {
                emitted.resize(startPos);
                return false;
            }
            emitted.push_back(resolved);
        }
        const size_t endPos = emitted.size();
        if (endPos == startPos + 1U) {
            // Body had only NOPs.
            emitted.resize(startPos);
        } else {
            inlineBranches.push_back({startPos, endPos});
        }
        return true;
    };

    RingStack<CallEntry, 4> calls;
    RingStack<IfEntry, 8> ifs;
    RingStack<LoopEntry, 4> loops;
    uint8_t activeScopes = 0U;
    int32_t curAL = 0;
    uint32_t pc = entryPoint;
    uint32_t worstCaseSteps = 0U;
    constexpr uint32_t kMaxFlatSteps = 512U;

    for (uint32_t step = 0; step < kMaxFlatSteps; ++step) {
        if (pc >= codeSize) return;
        if (++worstCaseSteps >= kMaximumSteps) return;
        if (activeScopes == 0U && prog.CanEarlyExitOutput &&
            (prog.ReachableOutWrites[pc] &
             ((uint32_t{1U} << targetOutReg) | (uint32_t{1U} << 16U))) == 0U &&
            worstCaseSteps + prog.MaxRemainingSteps[pc] <= kMaximumSteps) {
            DecodedInst endInst{};
            endInst.Op = DecodedOp::End;
            emitted.push_back(endInst);
            finishSlice();
            return;
        }
        const DecodedInst& inst = base[pc];
        const uint32_t next = pc + 1U;
        if (inst.Op == DecodedOp::End) {
            emitted.push_back(inst);
            finishSlice();
            return;
        }
        uint32_t target = next;
        bool breakLoop = false;
        if (inst.Op <= DecodedOp::Nop) {
            if (inst.Op != DecodedOp::Nop) {
                DecodedInst resolved = inst;
                if (!ResolveAlOperands(resolved, curAL)) return;
                if (trackUniformConds) {
                    condTracker.TryResolveUniformMovaOperands(resolved);
                    condTracker.StepDataInst(resolved);
                }
                emitted.push_back(resolved);
            }
        } else {
            switch (inst.Op) {
            case DecodedOp::Break:
                if ((activeScopes & 4U) == 0U) return;
                breakLoop = true;
                break;
            case DecodedOp::Breakc: {
                bool condTrue = false;
                if (trackUniformConds &&
                    condTracker.TryEvalUniformCondition(inst.WriteMask, condTrue)) {
                    if (condTrue) {
                        if ((activeScopes & 4U) == 0U) return;
                        breakLoop = true;
                    }
                    break;
                }
                return;
            }
            case DecodedOp::Call:
                calls.Push({inst.EndOrCount, next});
                activeScopes |= 1U;
                target = inst.Target;
                break;
            case DecodedOp::Callu:
                if (((boolMask >> inst.UniformId) & 1U) != 0U) {
                    calls.Push({inst.EndOrCount, next});
                    activeScopes |= 1U;
                    target = inst.Target;
                }
                break;
            case DecodedOp::Ifu:
                if (((boolMask >> inst.UniformId) & 1U) != 0U) {
                    ifs.Push({inst.Target, inst.EndOrCount});
                    activeScopes |= 2U;
                } else {
                    target = inst.Target;
                }
                break;
            case DecodedOp::Loop: {
                usesLoopInts = true;
                if (intUniforms == nullptr) {
                    slice.UsesLoopInts = true;
                    slice.HitUnunrolledLoop = true;
                    return;
                }
                const auto& parameters = (*intUniforms)[inst.UniformId];
                loops.Push({next, inst.EndOrCount, parameters[0], parameters[2],
                            static_cast<uint8_t>(curAL)});
                activeScopes |= 4U;
                curAL = parameters[1];
                break;
            }
            case DecodedOp::Jmpu:
                if ((((boolMask >> inst.UniformId) & 1U) != 0U) == (inst.WriteMask != 0U)) {
                    target = inst.Target;
                }
                break;
            case DecodedOp::Ifc: {
                bool condTrue = false;
                if (trackUniformConds &&
                    condTracker.TryEvalUniformCondition(inst.WriteMask, condTrue)) {
                    if (condTrue) {
                        ifs.Push({inst.Target, inst.EndOrCount});
                        activeScopes |= 2U;
                    } else {
                        target = inst.Target;
                    }
                    break;
                }
                if (inst.Target < next || inst.EndOrCount < inst.Target || inst.EndOrCount > codeSize ||
                    ifs.Size() >= 8U ||
                    OuterScopeEndsInRange(calls, ifs, loops, activeScopes, next, inst.EndOrCount)) {
                    return;
                }
                if (inst.Target == inst.EndOrCount &&
                    tryEmitInlinePureBlock(inst, next, inst.Target, curAL)) {
                    if (trackUniformConds) condTracker.KillAll();
                    worstCaseSteps += (inst.Target - next);
                    if (worstCaseSteps >= kMaximumSteps) return;
                    pc = inst.EndOrCount;
                    continue;
                }
                SkippedControlRegion region;
                region.EmitPos = emitted.size();
                uint32_t blockSteps = 0U;
                if (!ScanPureDataRegion(base, codeSize, next, inst.EndOrCount, targetOutReg, false,
                                        calls.Size(), 7U - ifs.Size(), region, blockSteps)) {
                    return;
                }
                if (trackUniformConds) {
                    condTracker.KillRegion(region.WrittenTempLanes, region.WritesAddr, region.WritesCmp);
                }
                worstCaseSteps += blockSteps;
                if (worstCaseSteps >= kMaximumSteps) return;
                skipped.push_back(region);
                pc = inst.EndOrCount;
                continue;
            }
            case DecodedOp::Callc: {
                bool condTrue = false;
                if (trackUniformConds &&
                    condTracker.TryEvalUniformCondition(inst.WriteMask, condTrue)) {
                    if (condTrue) {
                        calls.Push({inst.EndOrCount, next});
                        activeScopes |= 1U;
                        target = inst.Target;
                    }
                    break;
                }
                if (calls.Size() >= 4U || inst.Target >= codeSize || inst.EndOrCount > codeSize ||
                    inst.EndOrCount <= inst.Target ||
                    OuterScopeEndsInRange(calls, ifs, loops, activeScopes, next, next)) {
                    return;
                }
                SkippedControlRegion region;
                region.EmitPos = emitted.size();
                uint32_t blockSteps = 0U;
                if (!ScanPureDataRegion(base, codeSize, inst.Target, inst.EndOrCount, targetOutReg, true,
                                        calls.Size() + 1U, 8U - ifs.Size(), region, blockSteps)) {
                    return;
                }
                if (trackUniformConds) {
                    condTracker.KillRegion(region.WrittenTempLanes, region.WritesAddr, region.WritesCmp);
                }
                worstCaseSteps += blockSteps;
                if (worstCaseSteps >= kMaximumSteps) return;
                skipped.push_back(region);
                pc = next;
                continue;
            }
            case DecodedOp::Jmpc: {
                bool condTrue = false;
                if (trackUniformConds &&
                    condTracker.TryEvalUniformCondition(inst.WriteMask, condTrue)) {
                    if (condTrue) {
                        target = inst.Target;
                    }
                    break;
                }
                if (inst.Target <= next || inst.Target > codeSize ||
                    OuterScopeEndsInRange(calls, ifs, loops, activeScopes, next, inst.Target)) {
                    return;
                }
                if (tryEmitInlinePureBlock(inst, next, inst.Target, curAL)) {
                    if (trackUniformConds) condTracker.KillAll();
                    worstCaseSteps += (inst.Target - next);
                    if (worstCaseSteps >= kMaximumSteps) return;
                    pc = inst.Target;
                    continue;
                }
                SkippedControlRegion region;
                region.EmitPos = emitted.size();
                uint32_t blockSteps = 0U;
                if (!ScanPureDataRegion(base, codeSize, next, inst.Target, targetOutReg, false,
                                        calls.Size(), 8U - ifs.Size(), region, blockSteps)) {
                    return;
                }
                if (trackUniformConds) {
                    condTracker.KillRegion(region.WrittenTempLanes, region.WritesAddr, region.WritesCmp);
                }
                worstCaseSteps += blockSteps;
                if (worstCaseSteps >= kMaximumSteps) return;
                skipped.push_back(region);
                pc = inst.Target;
                continue;
            }
            default:
                return;
            }
        }
        pc = target;
        if (activeScopes != 0U) {
            if ((activeScopes & 1U) != 0U && calls.Top().EndAddress == next) {
                uint32_t callPc = next;
                for (unsigned popped = 0; popped < 4U; ++popped) {
                    if (calls.Empty() || calls.Top().EndAddress != callPc) break;
                    if (popped < 3U) {
                        pc = calls.Top().ReturnAddress;
                        callPc = pc;
                    }
                    calls.Pop();
                }
                if (calls.Empty()) activeScopes &= ~1U;
            }
            if ((activeScopes & 2U) != 0U && ifs.Top().ElseAddress == next) {
                pc = ifs.Top().EndAddress;
                ifs.Pop();
                if (ifs.Empty()) activeScopes &= ~2U;
            }
            if ((activeScopes & 4U) != 0U && (loops.Top().EndAddress == next || breakLoop)) {
                auto& loop = loops.Top();
                curAL += loop.Increment;
                if (!breakLoop && loop.Remaining-- != 0U) {
                    pc = loop.EntryAddress;
                } else {
                    pc = loop.EndAddress;
                    if (loops.Size() > 1U) curAL = loop.PreviousCounter;
                    loops.Pop();
                    if (loops.Empty()) activeScopes &= ~4U;
                }
            }
        }
    }
    if (usesLoopInts) {
        slice.UsesLoopInts = true;
        slice.HitUnunrolledLoop = true;
    }
}

inline void BuildOutputSlice(const DecodedProgram& prog, const FlatVariant& variant,
                             const std::array<std::array<uint8_t, 4>, 4>* intUniforms,
                             uint8_t targetOutReg, OutputSlice& slice,
                             const std::array<Vector, 96>* floatUniforms = nullptr) {
    if (variant.StraightLine && !variant.Insts.empty()) {
        static const std::vector<SkippedControlRegion> kNoSkipped;
        (void)BuildOutputSliceFromInsts(variant.Insts, kNoSkipped, targetOutReg, slice,
                                        nullptr, variant.HasLoopInts);
        slice.BuiltWithFloatUniforms = variant.BuiltWithFloatUniforms;
        slice.UsesFoldedFloatConds = variant.UsesFoldedFloatConds;
        slice.CondUniformReads = variant.CondUniformReads;
        slice.CondUniformSnapshot = variant.CondUniformSnapshot;
        if (variant.UsesFoldedFloatConds) {
            slice.StaticUniformReads = Union(slice.StaticUniformReads, variant.CondUniformReads);
        }
        return;
    }
    BuildOutputFlatSlice(prog, variant.EntryPoint, variant.BoolMask, intUniforms, targetOutReg,
                         slice, floatUniforms);
}

[[nodiscard]] inline const OutputSlice& GetOutputSlice(
    const DecodedProgram& prog, FlatVariant& variant,
    const std::array<std::array<uint8_t, 4>, 4>* intUniforms, uint8_t targetOutReg,
    const std::array<Vector, 96>* floatUniforms = nullptr) {
    const auto matchesSlice = [&](const OutputSlice& s) noexcept -> bool {
        if (!s.Valid || s.OutputReg != targetOutReg) return false;
        if (s.UsesFoldedFloatConds) {
            return floatUniforms != nullptr &&
                   MatchesCondUniformSnapshot(s.CondUniformSnapshot, *floatUniforms);
        }
        if ((!s.HasStraightLine || s.HasMova) && !s.BuiltWithFloatUniforms && floatUniforms != nullptr) {
            return false;
        }
        return true;
    };
    auto& mruSlice = variant.Slices[variant.SliceMru];
    if (matchesSlice(mruSlice)) [[likely]] {
        return mruSlice;
    }
    for (size_t i = 0; i < variant.Slices.size(); ++i) {
        if (i == variant.SliceMru) continue;
        if (matchesSlice(variant.Slices[i])) {
            variant.SliceMru = static_cast<uint8_t>(i);
            return variant.Slices[i];
        }
    }
    const uint8_t slot = variant.SliceNext;
    variant.SliceNext = static_cast<uint8_t>((slot + 1U) % variant.Slices.size());
    BuildOutputSlice(prog, variant, intUniforms, targetOutReg, variant.Slices[slot], floatUniforms);
    variant.SliceMru = slot;
    return variant.Slices[slot];
}

struct DecodedProgramCache {
    static constexpr size_t kCacheSize = 64U;
    std::array<DecodedProgram, kCacheSize> Entries{};
    size_t Mru = 0U;
    size_t NextSlot = 0U;
};

[[nodiscard]] inline DecodedProgram& GetDecodedProgram(std::span<const uint32_t> code,
                                                       std::span<const uint32_t> swizzles,
                                                       uint64_t programIdentity = 0U,
                                                       uint64_t swizzleIdentity = 0U) {
    thread_local std::unique_ptr<DecodedProgramCache> cachePtr;
    if (cachePtr == nullptr) [[unlikely]] {
        cachePtr = std::make_unique<DecodedProgramCache>();
    }
    auto& cache = cachePtr->Entries;
    auto& mru = cachePtr->Mru;
    auto& nextSlot = cachePtr->NextSlot;
    constexpr size_t kCacheSize = DecodedProgramCache::kCacheSize;

    const size_t codeBytes = code.size_bytes();
    const size_t swzBytes = swizzles.size_bytes();
    const bool hasIdentity = programIdentity != 0U && (swzBytes == 0U || swizzleIdentity != 0U);
    if (hasIdentity) {
        const auto matchesId = [&](const DecodedProgram& entry) noexcept {
            return entry.ProgramIdentity == programIdentity &&
                   entry.CodeWords.size() == code.size() &&
                   entry.SwizzleWords.size() == swizzles.size() &&
                   (swzBytes == 0U || entry.SwizzleIdentity == swizzleIdentity);
        };
        if (matchesId(cache[mru])) [[likely]] {
            return cache[mru];
        }
        for (size_t i = 0; i < kCacheSize; ++i) {
            if (i == mru) continue;
            if (matchesId(cache[i])) {
                mru = i;
                return cache[i];
            }
        }
    }

    const auto matches = [&](const DecodedProgram& entry) noexcept {
        return entry.CodeWords.size() == code.size() && entry.SwizzleWords.size() == swizzles.size() &&
               (codeBytes == 0U || std::memcmp(entry.CodeWords.data(), code.data(), codeBytes) == 0) &&
               (swzBytes == 0U || std::memcmp(entry.SwizzleWords.data(), swizzles.data(), swzBytes) == 0);
    };
    const uint64_t storedProgId = hasIdentity ? programIdentity : 0U;
    const uint64_t storedSwzId = (hasIdentity && swzBytes != 0U) ? swizzleIdentity : 0U;

    if (matches(cache[mru])) [[likely]] {
        if (hasIdentity) {
            cache[mru].ProgramIdentity = storedProgId;
            cache[mru].SwizzleIdentity = storedSwzId;
        }
        return cache[mru];
    }

    const uint64_t quickKey =
        (static_cast<uint64_t>(code.size()) << 32U) ^
        (static_cast<uint64_t>(swizzles.size()) << 48U) ^
        (code.empty() ? 0ULL
                      : (static_cast<uint64_t>(code.front()) ^
                         (static_cast<uint64_t>(code.back()) << 16U))) ^
        (swizzles.empty() ? 0ULL : (static_cast<uint64_t>(swizzles.front()) << 7U));
    for (size_t i = 0; i < kCacheSize; ++i) {
        if (i == mru) continue;
        if (cache[i].QuickKey == quickKey && matches(cache[i])) {
            if (hasIdentity) {
                cache[i].ProgramIdentity = storedProgId;
                cache[i].SwizzleIdentity = storedSwzId;
            }
            mru = i;
            return cache[i];
        }
    }

    size_t slot = nextSlot;
    if (slot == mru && !cache[slot].CodeWords.empty()) {
        slot = (slot + 1U) % kCacheSize;
    }
    nextSlot = (slot + 1U) % kCacheSize;
    DecodeProgramInto(code, swizzles, quickKey, storedProgId, storedSwzId, cache[slot]);
    mru = slot;
    return cache[slot];
}

inline void StoreVector(Vector& dest, uint8_t mask, const Vector& value) noexcept {
    if (mask == 0xFU) [[likely]] {
        dest = value;
        return;
    }
    if ((mask & 0x8U) != 0U) dest[0] = value[0];
    if ((mask & 0x4U) != 0U) dest[1] = value[1];
    if ((mask & 0x2U) != 0U) dest[2] = value[2];
    if ((mask & 0x1U) != 0U) dest[3] = value[3];
}

inline void StoreScalar(Vector& dest, uint8_t mask, float value) noexcept {
    if (mask == 0xFU) {
        dest = {value, value, value, value};
        return;
    }
    if ((mask & 0x8U) != 0U) dest[0] = value;
    if ((mask & 0x4U) != 0U) dest[1] = value;
    if ((mask & 0x2U) != 0U) dest[2] = value;
    if ((mask & 0x1U) != 0U) dest[3] = value;
}

inline void StoreScalarFast(Vector& dest, uint8_t lane, uint8_t mask, float value) noexcept {
    if (lane < 4U) [[likely]] {
        dest[lane] = value;
        return;
    }
    StoreScalar(dest, mask, value);
}

template <bool WithReads, bool DynamicReadsOnly = false>
struct FastContext {
    const std::array<Vector, 16>& Inputs;
    const std::array<Vector, 96>& FloatUniforms;
    const std::array<std::array<uint8_t, 4>, 4>& IntegerUniforms;
    const std::array<bool, 16>& BooleanUniforms;
    std::array<Vector, 16>& Outputs;
    std::array<Vector, 16> Temps;
    std::array<int32_t, 3> Address{};
    std::array<bool, 2> Compare{};
    uint64_t Read0 = 0;
    uint64_t Read1 = 0;

    [[nodiscard]] static constexpr uint16_t TempMaskFromCount(uint8_t count) noexcept {
        return count >= 16U ? uint16_t{0xFFFFU} : static_cast<uint16_t>((1U << count) - 1U);
    }

    FastContext(const std::array<Vector, 16>& in, const std::array<Vector, 96>& floats,
                const std::array<std::array<uint8_t, 4>, 4>& ints, const std::array<bool, 16>& bools,
                std::array<Vector, 16>& outs, uint16_t tempZeroMask) noexcept
        : Inputs(in), FloatUniforms(floats), IntegerUniforms(ints), BooleanUniforms(bools), Outputs(outs) {
        for (uint16_t m = tempZeroMask; m != 0U; m &= static_cast<uint16_t>(m - 1U)) {
            Temps[static_cast<size_t>(std::countr_zero(m))] = {};
        }
    }

    [[nodiscard]] Vector& Dest(uint8_t dst) noexcept {
        return dst < 0x10U ? Outputs[dst] : Temps[(dst - 0x10U) & 0xFU];
    }

    [[nodiscard]] const Vector& RegisterRef(const DecodedOperand& op) noexcept {
        if (op.Reg < 0x10U) return Inputs[op.Reg];
        if (op.Reg < 0x20U) return Temps[op.Reg - 0x10U];
        uint32_t idx = static_cast<uint32_t>(op.Reg - 0x20U);
        if (op.AddrReg != 0U) {
            int32_t offset = Address[op.AddrReg - 1U];
            if (offset < -128 || offset > 127) [[unlikely]] offset = 0;
            idx = static_cast<uint32_t>((static_cast<int32_t>(idx) + offset) & 0x7F);
            if (idx >= 96U) [[unlikely]] return kOnesVector;
            if constexpr (WithReads && DynamicReadsOnly) {
                const uint64_t bit = uint64_t{1} << (idx & 63U);
                if (idx < 64U) Read0 |= bit;
                else Read1 |= bit;
            }
        }
        if constexpr (WithReads && !DynamicReadsOnly) {
            const uint64_t bit = uint64_t{1} << (idx & 63U);
            if (idx < 64U) Read0 |= bit;
            else Read1 |= bit;
        }
        return FloatUniforms[idx];
    }

    [[nodiscard]] const Vector& OperandRef(const DecodedOperand& op, Vector& scratch) noexcept {
        const Vector& raw = RegisterRef(op);
        if (op.IdentityPos != 0U) [[likely]] return raw;
        const float c0 = raw[op.Swz[0]];
        const float c1 = raw[op.Swz[1]];
        const float c2 = raw[op.Swz[2]];
        const float c3 = raw[op.Swz[3]];
        if (op.Negate == 0U) [[likely]] {
            scratch = {c0, c1, c2, c3};
        } else {
            scratch = {-c0, -c1, -c2, -c3};
        }
        return scratch;
    }

    [[nodiscard]] float OperandComp0(const DecodedOperand& op) noexcept {
        const Vector& raw = RegisterRef(op);
        const float c0 = raw[op.Swz[0]];
        return op.Negate != 0U ? -c0 : c0;
    }

    // Executes any non-control-flow instruction (plus End -> 0); returns 1 on
    // normal completion, 0 on End, -1 on Invalid/control-flow. Compact form
    // sharing binary operand loads and vector/scalar store tails so compilers
    // inline it directly into RunStraightLine and RunGeneral.
    [[nodiscard]]
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((always_inline))
#endif
    inline int ExecDataOpInline(const DecodedInst& inst) noexcept {
        Vector sa, sb, sc, r;
        float scalar;
        if (inst.Op <= DecodedOp::Dst) {
            const Vector& a = OperandRef(inst.Src[0], sa);
            const Vector& b = OperandRef(inst.Src[1], sb);
            switch (inst.Op) {
            case DecodedOp::Dp4:
                scalar = ((a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]) + a[3] * b[3];
                if (std::isnan(scalar)) [[unlikely]] scalar = Dp4Slow(a, b);
                goto store_scalar;
            case DecodedOp::Dp3:
                scalar = (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
                if (std::isnan(scalar)) [[unlikely]] scalar = Dp3Slow(a, b);
                goto store_scalar;
            case DecodedOp::Dph:
                scalar = ((a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]) + b[3];
                if (std::isnan(scalar)) [[unlikely]] scalar = DphSlow(a, b);
                goto store_scalar;
            case DecodedOp::Mul:
                r = {a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]};
                if ((static_cast<int>(r[0] == r[0]) & static_cast<int>(r[1] == r[1]) & static_cast<int>(r[2] == r[2]) & static_cast<int>(r[3] == r[3])) == 0) [[unlikely]] {
                    r = MulSlow(a, b);
                }
                goto store_vec;
            case DecodedOp::Add:
                r = {a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]};
                goto store_vec;
            case DecodedOp::Max:
                // Exactly these forms: max(0, NaN) = NaN and max(NaN, 0) = 0 on the PICA.
                r = {a[0] > b[0] ? a[0] : b[0], a[1] > b[1] ? a[1] : b[1],
                     a[2] > b[2] ? a[2] : b[2], a[3] > b[3] ? a[3] : b[3]};
                goto store_vec;
            case DecodedOp::Min:
                r = {a[0] < b[0] ? a[0] : b[0], a[1] < b[1] ? a[1] : b[1],
                     a[2] < b[2] ? a[2] : b[2], a[3] < b[3] ? a[3] : b[3]};
                goto store_vec;
            case DecodedOp::Sge:
                r = {a[0] >= b[0] ? 1.0F : 0.0F, a[1] >= b[1] ? 1.0F : 0.0F,
                     a[2] >= b[2] ? 1.0F : 0.0F, a[3] >= b[3] ? 1.0F : 0.0F};
                goto store_vec;
            case DecodedOp::Slt:
                r = {a[0] < b[0] ? 1.0F : 0.0F, a[1] < b[1] ? 1.0F : 0.0F,
                     a[2] < b[2] ? 1.0F : 0.0F, a[3] < b[3] ? 1.0F : 0.0F};
                goto store_vec;
            default: // DecodedOp::Dst
                r = {1.0F, Multiply(a[1], b[1]), a[2], b[3]};
                goto store_vec;
            }
        }
        switch (inst.Op) {
        case DecodedOp::Mad: {
            const Vector& a = OperandRef(inst.Src[0], sa);
            const Vector& b = OperandRef(inst.Src[1], sb);
            const Vector& c = OperandRef(inst.Src[2], sc);
            r = {a[0] * b[0] + c[0], a[1] * b[1] + c[1], a[2] * b[2] + c[2], a[3] * b[3] + c[3]};
            if ((static_cast<int>(r[0] == r[0]) & static_cast<int>(r[1] == r[1]) & static_cast<int>(r[2] == r[2]) & static_cast<int>(r[3] == r[3])) == 0) [[unlikely]] {
                r = MadSlow(a, b, c);
            }
            goto store_vec;
        }
        case DecodedOp::MovFast:
            Dest(inst.Dst) = RegisterRef(inst.Src[0]);
            return 1;
        case DecodedOp::Mov:
            StoreVector(Dest(inst.Dst), inst.WriteMask, OperandRef(inst.Src[0], sa));
            return 1;
        case DecodedOp::Mova: {
            const Vector& raw = RegisterRef(inst.Src[0]);
            if ((inst.WriteMask & 0x8U) != 0U) {
                const float v0 = raw[inst.Src[0].Swz[0]];
                Address[0] = static_cast<int32_t>(inst.Src[0].Negate != 0U ? -v0 : v0);
            }
            if ((inst.WriteMask & 0x4U) != 0U) {
                const float v1 = raw[inst.Src[0].Swz[1]];
                Address[1] = static_cast<int32_t>(inst.Src[0].Negate != 0U ? -v1 : v1);
            }
            return 1;
        }
        case DecodedOp::Flr: {
            const Vector& a = OperandRef(inst.Src[0], sa);
            r = {std::floor(a[0]), std::floor(a[1]), std::floor(a[2]), std::floor(a[3])};
            goto store_vec;
        }
        case DecodedOp::Ex2:
            scalar = std::exp2(OperandComp0(inst.Src[0]));
            goto store_scalar;
        case DecodedOp::Lg2:
            scalar = std::log2(OperandComp0(inst.Src[0]));
            goto store_scalar;
        case DecodedOp::Rcp:
            scalar = 1.0F / OperandComp0(inst.Src[0]);
            goto store_scalar;
        case DecodedOp::Rsq:
            scalar = 1.0F / std::sqrt(OperandComp0(inst.Src[0]));
            goto store_scalar;
        case DecodedOp::Cmp: {
            const Vector& rawA = RegisterRef(inst.Src[0]);
            const Vector& rawB = RegisterRef(inst.Src[1]);
            float a0 = rawA[inst.Src[0].Swz[0]];
            float a1 = rawA[inst.Src[0].Swz[1]];
            if (inst.Src[0].Negate != 0U) {
                a0 = -a0;
                a1 = -a1;
            }
            float b0 = rawB[inst.Src[1].Swz[0]];
            float b1 = rawB[inst.Src[1].Swz[1]];
            if (inst.Src[1].Negate != 0U) {
                b0 = -b0;
                b1 = -b1;
            }
            Compare[0] = EvalCompareOp(inst.Dst, a0, b0);
            Compare[1] = EvalCompareOp(inst.WriteMask, a1, b1);
            return 1;
        }
        case DecodedOp::Nop:
            return 1;
        case DecodedOp::End:
            return 0;
        default:
            return -1;
        }
    store_vec:
        StoreVector(Dest(inst.Dst), inst.WriteMask, r);
        return 1;
    store_scalar:
        StoreScalarFast(Dest(inst.Dst), inst.UniformId, inst.WriteMask, scalar);
        return 1;
    }

    [[nodiscard]] bool ExecDataOp(const DecodedInst& inst) noexcept {
        return ExecDataOpInline(inst) > 0;
    }

    [[nodiscard]] bool RunStraightLineSlice(const DecodedInst* insts, size_t count) noexcept {
        const DecodedInst* ip = insts;
        const DecodedInst* const endIp = insts + count;
        for (; ip < endIp; ++ip) {
            const int status = ExecDataOpInline(*ip);
            if (status <= 0) [[unlikely]] {
                if (status == 0) return true;
                if (ip->Op == DecodedOp::Jmpc) {
                    if (EvalCondition(ip->WriteMask, Compare)) {
                        ip += ip->Target;
                    }
                    continue;
                }
                if (ip->Op == DecodedOp::Ifc) {
                    if (!EvalCondition(ip->WriteMask, Compare)) {
                        ip += ip->Target;
                    }
                    continue;
                }
                return false;
            }
        }
        return false;
    }

    [[nodiscard]] bool RunStraightLine(const DecodedProgram& prog, uint32_t entryPoint) noexcept {
        if (entryPoint >= prog.Insts.size()) return false;
        const size_t limit = std::min<size_t>(prog.Insts.size(),
                                              static_cast<size_t>(entryPoint) + kMaximumSteps);
        return RunStraightLineSlice(prog.Insts.data() + entryPoint, limit - entryPoint);
    }

    template <bool SingleOutput, typename EmitFn = std::nullptr_t>
    [[nodiscard]] bool RunGeneralImpl(const DecodedProgram& prog, uint32_t entryPoint,
                                      uint8_t targetOutReg,
                                      PicaGeometryEmitState* emitState = nullptr,
                                      EmitFn&& onEmit = nullptr) noexcept {
        RingStack<CallEntry, 4> calls;
        RingStack<IfEntry, 8> ifs;
        RingStack<LoopEntry, 4> loops;
        uint8_t activeScopes = 0U; // bit 0: calls, bit 1: ifs, bit 2: loops
        const DecodedInst* const base = prog.Insts.data();
        const uint32_t codeSize = static_cast<uint32_t>(prog.Insts.size());
        uint32_t pc = entryPoint;
        const uint32_t earlyExitMask =
            SingleOutput ? ((uint32_t{1U} << targetOutReg) | (uint32_t{1U} << 16U)) : 0U;
        const bool canEarlyExit = SingleOutput && prog.CanEarlyExitOutput;

        for (uint32_t step = 0; step < kMaximumSteps; ++step) {
            if (pc >= codeSize) [[unlikely]] return false;
            if constexpr (SingleOutput) {
                if (activeScopes == 0U && canEarlyExit &&
                    (prog.ReachableOutWrites[pc] & earlyExitMask) == 0U &&
                    step + prog.MaxRemainingSteps[pc] <= kMaximumSteps) {
                    return true;
                }
            }
            const DecodedInst& inst = base[pc];
            const uint32_t next = pc + 1U;
            if (inst.Op <= DecodedOp::Nop) [[likely]] {
                (void)ExecDataOpInline(inst);
                if (activeScopes == 0U) {
                    pc = next;
                    continue;
                }
                pc = next;
                if ((activeScopes & 1U) != 0U && calls.Top().EndAddress == next) {
                    uint32_t callPc = next;
                    for (unsigned popped = 0; popped < 4U; ++popped) {
                        if (calls.Empty() || calls.Top().EndAddress != callPc) break;
                        if (popped < 3U) {
                            pc = calls.Top().ReturnAddress;
                            callPc = pc;
                        }
                        calls.Pop();
                    }
                    if (calls.Empty()) activeScopes &= ~1U;
                }
                if ((activeScopes & 2U) != 0U && ifs.Top().ElseAddress == next) {
                    pc = ifs.Top().EndAddress;
                    ifs.Pop();
                    if (ifs.Empty()) activeScopes &= ~2U;
                }
                if ((activeScopes & 4U) != 0U && loops.Top().EndAddress == next) {
                    auto& loop = loops.Top();
                    Address[2] += loop.Increment;
                    if (loop.Remaining-- != 0U) {
                        pc = loop.EntryAddress;
                    } else {
                        pc = loop.EndAddress;
                        if (loops.Size() > 1U) Address[2] = loop.PreviousCounter;
                        loops.Pop();
                        if (loops.Empty()) activeScopes &= ~4U;
                    }
                }
                continue;
            }
            if (inst.Op == DecodedOp::End) return true;

            uint32_t target = next;
            bool breakLoop = false;
            switch (inst.Op) {
            case DecodedOp::Break:
                breakLoop = true;
                break;
            case DecodedOp::Breakc:
                breakLoop = EvalCondition(inst.WriteMask, Compare);
                break;
            case DecodedOp::Call:
                calls.Push({inst.EndOrCount, next});
                activeScopes |= 1U;
                target = inst.Target;
                break;
            case DecodedOp::Callc:
                if (EvalCondition(inst.WriteMask, Compare)) {
                    calls.Push({inst.EndOrCount, next});
                    activeScopes |= 1U;
                    target = inst.Target;
                }
                break;
            case DecodedOp::Callu:
                if (BooleanUniforms[inst.UniformId]) {
                    calls.Push({inst.EndOrCount, next});
                    activeScopes |= 1U;
                    target = inst.Target;
                }
                break;
            case DecodedOp::Ifu:
                if (BooleanUniforms[inst.UniformId]) {
                    ifs.Push({inst.Target, inst.EndOrCount});
                    activeScopes |= 2U;
                } else {
                    target = inst.Target;
                }
                break;
            case DecodedOp::Ifc:
                if (EvalCondition(inst.WriteMask, Compare)) {
                    ifs.Push({inst.Target, inst.EndOrCount});
                    activeScopes |= 2U;
                } else {
                    target = inst.Target;
                }
                break;
            case DecodedOp::Loop: {
                const auto& parameters = IntegerUniforms[inst.UniformId];
                loops.Push({next, inst.EndOrCount, parameters[0], parameters[2],
                            static_cast<uint8_t>(Address[2])});
                activeScopes |= 4U;
                Address[2] = parameters[1];
                break;
            }
            case DecodedOp::Jmpc:
                if (EvalCondition(inst.WriteMask, Compare)) target = inst.Target;
                break;
            case DecodedOp::Jmpu:
                if (BooleanUniforms[inst.UniformId] == (inst.WriteMask != 0U)) target = inst.Target;
                break;
            case DecodedOp::SetEmit:
                if constexpr (!std::is_same_v<std::decay_t<EmitFn>, std::nullptr_t>) {
                    emitState->VertexId = inst.Dst;
                    emitState->Winding = (inst.WriteMask & 1U) != 0U;
                    emitState->PrimEmit = (inst.WriteMask & 2U) != 0U;
                    break;
                } else {
                    return false;
                }
            case DecodedOp::Emit:
                if constexpr (!std::is_same_v<std::decay_t<EmitFn>, std::nullptr_t>) {
                    onEmit(Outputs, *emitState);
                    break;
                } else {
                    return false;
                }
            default:
                return false;
            }

            if (breakLoop && (activeScopes & 4U) == 0U) {
                return false;
            }

            pc = target;
            if (activeScopes != 0U) {
                if ((activeScopes & 1U) != 0U && calls.Top().EndAddress == next) {
                    uint32_t callPc = next;
                    for (unsigned popped = 0; popped < 4U; ++popped) {
                        if (calls.Empty() || calls.Top().EndAddress != callPc) break;
                        if (popped < 3U) {
                            pc = calls.Top().ReturnAddress;
                            callPc = pc;
                        }
                        calls.Pop();
                    }
                    if (calls.Empty()) activeScopes &= ~1U;
                }
                if ((activeScopes & 2U) != 0U && ifs.Top().ElseAddress == next) {
                    pc = ifs.Top().EndAddress;
                    ifs.Pop();
                    if (ifs.Empty()) activeScopes &= ~2U;
                }
                if ((activeScopes & 4U) != 0U && (loops.Top().EndAddress == next || breakLoop)) {
                    auto& loop = loops.Top();
                    Address[2] += loop.Increment;
                    if (!breakLoop && loop.Remaining-- != 0U) {
                        pc = loop.EntryAddress;
                    } else {
                        pc = loop.EndAddress;
                        if (loops.Size() > 1U) Address[2] = loop.PreviousCounter;
                        loops.Pop();
                        if (loops.Empty()) activeScopes &= ~4U;
                    }
                }
            }
        }
        return false;
    }

    [[nodiscard]] bool RunGeneral(const DecodedProgram& prog, uint32_t entryPoint) noexcept {
        return RunGeneralImpl<false>(prog, entryPoint, 0U);
    }

    [[nodiscard]] bool RunGeneralForOutput(const DecodedProgram& prog, uint32_t entryPoint,
                                           uint8_t targetOutReg) noexcept {
        return RunGeneralImpl<true>(prog, entryPoint, targetOutReg);
    }

    template <typename EmitFn>
    [[nodiscard]] bool RunGeometryGeneral(const DecodedProgram& prog, uint32_t entryPoint,
                                          PicaGeometryEmitState& emitState, EmitFn&& onEmit) noexcept {
        return RunGeneralImpl<false>(prog, entryPoint, 0U, &emitState, std::forward<EmitFn>(onEmit));
    }
};

// Cold-path evaluator with row-taint tracking (kept out of line so plain
// evaluations do not allocate TaintState on their stack frame).
template <bool TrackComponents>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline bool EvaluateWithTaintImpl(const PicaVertexProgramCpuInput& input, const DecodedProgram& prog,
                                  const std::array<Vector, 16>& inputs, PicaVertexProgramCpuResult& result) noexcept {
    using Bits = std::conditional_t<TrackComponents, CompRows, Rows>;
    using BitVec = std::array<Bits, 4>;
    PicaVertexProgramCpuTaint& outTaint = *input.Taint;
    outTaint = {};
    std::array<BitVec, 16> tempRows;
    for (uint8_t t = 0; t < prog.TempInitCount; ++t) tempRows[t] = {};
    std::array<BitVec, 16> outCompRows{};
    std::array<RowVector, 16> outCtrlRows{};
    std::array<Bits, 3> addrRows{};
    std::array<Bits, 2> cmpRows{};
    Bits controlRows{};
    Bits discreteBits{};
    Bits movaDiscreteBits{};
    Bits readBits{};

    FastContext<true> ctx(inputs, *input.FloatUniforms, *input.IntegerUniforms, *input.BooleanUniforms,
                          result.Outputs, FastContext<true>::TempMaskFromCount(prog.TempInitCount));

    const auto sourceRows = [&](const DecodedOperand& op) noexcept -> BitVec {
        if (op.Reg < 0x10U) return {};
        if (op.Reg < 0x20U) {
            const BitVec& tr = tempRows[op.Reg - 0x10U];
            return {tr[op.Swz[0]], tr[op.Swz[1]], tr[op.Swz[2]], tr[op.Swz[3]]};
        }
        Bits baseRows = op.AddrReg != 0U ? addrRows[op.AddrReg - 1U] : Bits{};
        int32_t index = static_cast<int32_t>(op.Reg - 0x20U);
        if (op.AddrReg != 0U) {
            int32_t offset = ctx.Address[op.AddrReg - 1U];
            if (offset < -128 || offset > 127) offset = 0;
            index = (index + offset) & 0x7F;
            if (index < 96) {
                outTaint.IndexedRead[static_cast<size_t>(index) >> 6U] |=
                    uint64_t{1} << (static_cast<size_t>(index) & 63U);
            }
        }
        if constexpr (TrackComponents) {
            BitVec out{baseRows, baseRows, baseRows, baseRows};
            if (index < 96) {
                for (unsigned c = 0U; c < 4U; ++c) {
                    const size_t bitIdx = static_cast<size_t>(index) * 4U + (op.Swz[c] & 3U);
                    out[c][bitIdx >> 6U] |= uint64_t{1} << (bitIdx & 63U);
                }
            }
            return out;
        } else {
            if (index < 96) {
                baseRows[static_cast<size_t>(index) >> 6U] |= uint64_t{1} << (static_cast<size_t>(index) & 63U);
            }
            return {baseRows, baseRows, baseRows, baseRows};
        }
    };

    const auto storeRows = [&](uint8_t dst, uint8_t mask, const BitVec& rows) noexcept {
        BitVec& destination = [&]() -> BitVec& {
            if (dst < 0x10U) {
                if constexpr (TrackComponents) {
                    return outCompRows[dst];
                } else {
                    return outTaint.Outputs[dst];
                }
            }
            return tempRows[(dst - 0x10U) & 0xFU];
        }();
        for (unsigned c = 0; c < 4U; ++c) {
            if ((mask & (0x8U >> c)) == 0U) continue;
            if constexpr (TrackComponents) {
                destination[c] = rows[c];
                if (dst < 0x10U && NonZeroCompRows(controlRows)) {
                    outCtrlRows[dst][c] = CollapseCompRows(controlRows);
                }
            } else {
                destination[c] = Union(rows[c], controlRows);
            }
            readBits = Union(readBits, rows[c]);
        }
    };

    const auto conditionUsed = [&](uint32_t branchPc) noexcept {
        const Bits rows = Union(cmpRows[0], cmpRows[1]);
        controlRows = Union(controlRows, rows);
        discreteBits = Union(discreteBits, rows);
        if (input.IndexedBranchFilterActive && input.IndexedBranchPcs != nullptr) {
            for (uint8_t bi = 0U; bi < input.IndexedBranchPcCount; ++bi) {
                if (input.IndexedBranchPcs[bi] == branchPc) {
                    movaDiscreteBits = Union(movaDiscreteBits, rows);
                    break;
                }
            }
        }
    };

    RingStack<CallEntry, 4> calls;
    RingStack<IfEntry, 8> ifs;
    RingStack<LoopEntry, 4> loops;
    uint8_t activeScopes = 0U;
    const DecodedInst* const base = prog.Insts.data();
    const uint32_t codeSize = static_cast<uint32_t>(prog.Insts.size());
    uint32_t pc = input.EntryPoint;
    bool completed = false;

    for (uint32_t step = 0; step < kMaximumSteps; ++step) {
        if (pc >= codeSize) break;
        const DecodedInst& inst = base[pc];
        if (inst.Op == DecodedOp::End) {
            completed = true;
            break;
        }
        const uint32_t next = pc + 1U;
        uint32_t target = next;
        bool breakLoop = false;

        if (inst.Op == DecodedOp::Mova) {
            // Compute sourceRows BEFORE ctx.ExecDataOp mutates ctx.Address!
            const BitVec ra = sourceRows(inst.Src[0]);
            (void)ctx.ExecDataOp(inst);
            for (unsigned i = 0; i < 2U; ++i) {
                if ((inst.WriteMask & (0x8U >> i)) == 0U) continue;
                if constexpr (TrackComponents) {
                    addrRows[i] = ra[i];
                    movaDiscreteBits = Union(movaDiscreteBits, ra[i]);
                    discreteBits = Union(discreteBits, Union(ra[i], controlRows));
                } else {
                    addrRows[i] = Union(ra[i], controlRows);
                    discreteBits = Union(discreteBits, addrRows[i]);
                    movaDiscreteBits = Union(movaDiscreteBits, addrRows[i]);
                }
                readBits = Union(readBits, ra[i]);
            }
        } else if (inst.Op == DecodedOp::Cmp) {
            (void)ctx.ExecDataOp(inst);
            const BitVec ra = sourceRows(inst.Src[0]);
            const BitVec rb = sourceRows(inst.Src[1]);
            for (unsigned i = 0; i < 2U; ++i) {
                cmpRows[i] = Union(ra[i], rb[i]);
                readBits = Union(readBits, cmpRows[i]);
            }
        } else if (inst.Op == DecodedOp::Mad) {
            (void)ctx.ExecDataOp(inst);
            const BitVec ra = sourceRows(inst.Src[0]);
            const BitVec rb = sourceRows(inst.Src[1]);
            const BitVec rc = sourceRows(inst.Src[2]);
            BitVec rows{};
            for (unsigned i = 0; i < 4U; ++i) rows[i] = Union(Union(ra[i], rb[i]), rc[i]);
            storeRows(inst.Dst, inst.WriteMask, rows);
        } else if (inst.Op <= DecodedOp::Nop) {
            if (!ctx.ExecDataOp(inst)) break;
            if (inst.Op != DecodedOp::Nop) {
                const BitVec ra = sourceRows(inst.Src[0]);
                BitVec rows{};
                const auto mergeAll = [&](unsigned countA, bool withB, unsigned countB) {
                    Bits merged{};
                    for (unsigned i = 0; i < countA; ++i) merged = Union(merged, ra[i]);
                    if (withB) {
                        const BitVec rb = sourceRows(inst.Src[1]);
                        for (unsigned i = 0; i < countB; ++i) merged = Union(merged, rb[i]);
                    }
                    rows.fill(merged);
                };
                switch (inst.Op) {
                case DecodedOp::Dp3: mergeAll(3U, true, 3U); break;
                case DecodedOp::Dp4: mergeAll(4U, true, 4U); break;
                case DecodedOp::Dph: mergeAll(3U, true, 4U); break;
                case DecodedOp::Dst: {
                    const BitVec rb = sourceRows(inst.Src[1]);
                    rows = {Bits{}, Union(ra[1], rb[1]), ra[2], rb[3]};
                    break;
                }
                case DecodedOp::Ex2:
                case DecodedOp::Lg2:
                case DecodedOp::Rcp:
                case DecodedOp::Rsq:
                    mergeAll(1U, false, 0U);
                    break;
                case DecodedOp::Mov:
                case DecodedOp::MovFast:
                    rows = ra;
                    break;
                case DecodedOp::Flr:
                    rows = ra;
                    break;
                default: {
                    const BitVec rb = sourceRows(inst.Src[1]);
                    for (unsigned i = 0; i < 4U; ++i) rows[i] = Union(ra[i], rb[i]);
                    break;
                }
                }
                storeRows(inst.Dst, inst.WriteMask, rows);
            }
        } else {
            switch (inst.Op) {
            case DecodedOp::Break:
                breakLoop = true;
                break;
            case DecodedOp::Breakc:
                breakLoop = EvalCondition(inst.WriteMask, ctx.Compare);
                conditionUsed(pc);
                break;
            case DecodedOp::Call:
                calls.Push({inst.EndOrCount, next});
                activeScopes |= 1U;
                target = inst.Target;
                break;
            case DecodedOp::Callc:
                conditionUsed(pc);
                if (EvalCondition(inst.WriteMask, ctx.Compare)) {
                    calls.Push({inst.EndOrCount, next});
                    activeScopes |= 1U;
                    target = inst.Target;
                }
                break;
            case DecodedOp::Callu:
                if (ctx.BooleanUniforms[inst.UniformId]) {
                    calls.Push({inst.EndOrCount, next});
                    activeScopes |= 1U;
                    target = inst.Target;
                }
                break;
            case DecodedOp::Ifu:
                if (ctx.BooleanUniforms[inst.UniformId]) {
                    ifs.Push({inst.Target, inst.EndOrCount});
                    activeScopes |= 2U;
                } else {
                    target = inst.Target;
                }
                break;
            case DecodedOp::Ifc:
                conditionUsed(pc);
                if (EvalCondition(inst.WriteMask, ctx.Compare)) {
                    ifs.Push({inst.Target, inst.EndOrCount});
                    activeScopes |= 2U;
                } else {
                    target = inst.Target;
                }
                break;
            case DecodedOp::Loop: {
                const auto& parameters = ctx.IntegerUniforms[inst.UniformId];
                loops.Push({next, inst.EndOrCount, parameters[0], parameters[2],
                            static_cast<uint8_t>(ctx.Address[2])});
                activeScopes |= 4U;
                ctx.Address[2] = parameters[1];
                break;
            }
            case DecodedOp::Jmpc:
                conditionUsed(pc);
                if (EvalCondition(inst.WriteMask, ctx.Compare)) target = inst.Target;
                break;
            case DecodedOp::Jmpu:
                if (ctx.BooleanUniforms[inst.UniformId] == (inst.WriteMask != 0U)) target = inst.Target;
                break;
            default:
                goto finish_taint_eval;
            }
        }

        if (breakLoop && (activeScopes & 4U) == 0U) {
            break;
        }

        pc = target;
        if (activeScopes != 0U) {
            if ((activeScopes & 1U) != 0U && calls.Top().EndAddress == next) {
                uint32_t callPc = next;
                for (unsigned popped = 0; popped < 4U; ++popped) {
                    if (calls.Empty() || calls.Top().EndAddress != callPc) break;
                    if (popped < 3U) {
                        pc = calls.Top().ReturnAddress;
                        callPc = pc;
                    }
                    calls.Pop();
                }
                if (calls.Empty()) activeScopes &= ~1U;
            }
            if ((activeScopes & 2U) != 0U && ifs.Top().ElseAddress == next) {
                pc = ifs.Top().EndAddress;
                ifs.Pop();
                if (ifs.Empty()) activeScopes &= ~2U;
            }
            if ((activeScopes & 4U) != 0U && (loops.Top().EndAddress == next || breakLoop)) {
                auto& loop = loops.Top();
                ctx.Address[2] += loop.Increment;
                if (!breakLoop && loop.Remaining-- != 0U) {
                    pc = loop.EntryAddress;
                } else {
                    pc = loop.EndAddress;
                    if (loops.Size() > 1U) ctx.Address[2] = loop.PreviousCounter;
                    loops.Pop();
                    if (loops.Empty()) activeScopes &= ~4U;
                }
            }
        }
    }
finish_taint_eval:

    if constexpr (TrackComponents) {
        outTaint.Discrete = CollapseCompRows(discreteBits);
        outTaint.MovaDiscrete = CollapseCompRows(movaDiscreteBits);
        outTaint.Read = CollapseCompRows(readBits);
        CompRows posComp{};
        CompRows colorComp{};
        CompRows nonColorComp{};
        for (unsigned reg = 0U; reg < 16U; ++reg) {
            for (unsigned c = 0U; c < 4U; ++c) {
                const CompRows& cell = outCompRows[reg][c];
                const bool hasData = NonZeroCompRows(cell);
                const Rows& ctrl = outCtrlRows[reg][c];
                const bool hasCtrl = (ctrl[0] | ctrl[1]) != 0ULL;
                if (!hasData && !hasCtrl) continue;
                outTaint.Outputs[reg][c] = hasData ? Union(CollapseCompRows(cell), ctrl) : ctrl;
                if (!hasData) continue;
                const uint64_t bit = uint64_t{1} << (reg * 4U + c);
                if ((input.PositionOutputComponentMask & bit) != 0ULL) {
                    posComp = Union(posComp, cell);
                }
                if ((input.ColorOutputComponentMask & bit) != 0ULL) {
                    colorComp = Union(colorComp, cell);
                } else if ((input.NonColorOutputComponentMask & bit) != 0ULL) {
                    nonColorComp = Union(nonColorComp, cell);
                }
            }
        }
        UnpackCompRowsMasks(movaDiscreteBits, outTaint.DiscreteComponents);
        UnpackCompRowsMasks(posComp, outTaint.PositionComponents);
        UnpackCompRowsMasks(colorComp, outTaint.ColorComponents);
        UnpackCompRowsMasks(nonColorComp, outTaint.NonColorComponents);
        outTaint.ComponentMasksKnown = true;
    } else {
        outTaint.Discrete = discreteBits;
        outTaint.MovaDiscrete = movaDiscreteBits;
        outTaint.Read = readBits;
    }

    if (input.FloatUniformReads != nullptr) {
        (*input.FloatUniformReads)[0] |= ctx.Read0;
        (*input.FloatUniformReads)[1] |= ctx.Read1;
    }
    return completed;
}

inline bool EvaluateWithTaint(const PicaVertexProgramCpuInput& input, const DecodedProgram& prog,
                              const std::array<Vector, 16>& inputs, PicaVertexProgramCpuResult& result) noexcept {
    if (input.TrackComponentMasks) {
        return EvaluateWithTaintImpl<true>(input, prog, inputs, result);
    }
    return EvaluateWithTaintImpl<false>(input, prog, inputs, result);
}

inline void BuildStaticTaint(FlatVariant& variant) {
    if (variant.StaticTaint == nullptr) {
        variant.StaticTaint = std::make_unique<PicaVertexProgramCpuTaint>();
    }
    PicaVertexProgramCpuTaint& outTaint = *variant.StaticTaint;
    outTaint = {};
    Rows staticReadMask{};
    std::array<RowVector, 16> tempRows{};

    const auto noteRead = [&](const DecodedOperand& op) noexcept {
        if (op.Reg >= 0x20U) {
            const uint32_t idx = static_cast<uint32_t>(op.Reg - 0x20U) & 0x7FU;
            if (idx < 96U) {
                staticReadMask[idx >> 6U] |= uint64_t{1} << (idx & 63U);
            }
        }
    };

    const auto sourceRows = [&](const DecodedOperand& op) noexcept -> RowVector {
        if (op.Reg < 0x10U) return {};
        if (op.Reg < 0x20U) {
            const RowVector& tr = tempRows[op.Reg - 0x10U];
            return {tr[op.Swz[0]], tr[op.Swz[1]], tr[op.Swz[2]], tr[op.Swz[3]]};
        }
        Rows rows{};
        const uint32_t idx = static_cast<uint32_t>(op.Reg - 0x20U) & 0x7FU;
        if (idx < 96U) {
            rows[idx >> 6U] |= uint64_t{1} << (idx & 63U);
        }
        return {rows, rows, rows, rows};
    };

    const auto storeRows = [&](uint8_t dst, uint8_t mask, const RowVector& rows) noexcept {
        RowVector& destination = dst < 0x10U ? outTaint.Outputs[dst] : tempRows[(dst - 0x10U) & 0xFU];
        for (unsigned c = 0; c < 4U; ++c) {
            if ((mask & (0x8U >> c)) == 0U) continue;
            destination[c] = rows[c];
            outTaint.Read = Union(outTaint.Read, rows[c]);
        }
    };

    for (const DecodedInst& inst : variant.Insts) {
        if (inst.Op == DecodedOp::End) break;
        if (inst.Op == DecodedOp::Nop) continue;
        const unsigned srcCount = DataOpSourceCount(inst.Op);
        for (unsigned s = 0; s < srcCount; ++s) {
            noteRead(inst.Src[s]);
        }
        if (inst.Op == DecodedOp::Cmp) {
            const RowVector ra = sourceRows(inst.Src[0]);
            const RowVector rb = sourceRows(inst.Src[1]);
            for (unsigned i = 0; i < 2U; ++i) {
                outTaint.Read = Union(outTaint.Read, Union(ra[i], rb[i]));
            }
        } else if (inst.Op == DecodedOp::Mad) {
            const RowVector ra = sourceRows(inst.Src[0]);
            const RowVector rb = sourceRows(inst.Src[1]);
            const RowVector rc = sourceRows(inst.Src[2]);
            RowVector rows{};
            for (unsigned i = 0; i < 4U; ++i) rows[i] = Union(Union(ra[i], rb[i]), rc[i]);
            storeRows(inst.Dst, inst.WriteMask, rows);
        } else {
            const RowVector ra = sourceRows(inst.Src[0]);
            RowVector rows{};
            const auto mergeAll = [&](unsigned countA, bool withB, unsigned countB) {
                Rows merged{};
                for (unsigned i = 0; i < countA; ++i) merged = Union(merged, ra[i]);
                if (withB) {
                    const RowVector rb = sourceRows(inst.Src[1]);
                    for (unsigned i = 0; i < countB; ++i) merged = Union(merged, rb[i]);
                }
                rows.fill(merged);
            };
            switch (inst.Op) {
            case DecodedOp::Dp3: mergeAll(3U, true, 3U); break;
            case DecodedOp::Dp4: mergeAll(4U, true, 4U); break;
            case DecodedOp::Dph: mergeAll(3U, true, 4U); break;
            case DecodedOp::Dst: {
                const RowVector rb = sourceRows(inst.Src[1]);
                rows = {Rows{}, Union(ra[1], rb[1]), ra[2], rb[3]};
                break;
            }
            case DecodedOp::Ex2:
            case DecodedOp::Lg2:
            case DecodedOp::Rcp:
            case DecodedOp::Rsq:
                mergeAll(1U, false, 0U);
                break;
            case DecodedOp::Mov:
            case DecodedOp::MovFast:
            case DecodedOp::Flr:
                rows = ra;
                break;
            default: {
                const RowVector rb = sourceRows(inst.Src[1]);
                for (unsigned i = 0; i < 4U; ++i) rows[i] = Union(ra[i], rb[i]);
                break;
            }
            }
            storeRows(inst.Dst, inst.WriteMask, rows);
        }
    }
    variant.StaticReadMask = staticReadMask;
    variant.StaticTaintReady = true;
}

// Conservative monotone-join CFG taint over all reachable paths for
// (variant.EntryPoint, variant.BoolMask) when dynamic branches (IFC/JMPC/
// CALLC/BREAKC) prevent straight-line flattening. Bails cleanly on MOVA or
// a0-indexed uniform reads, backward dynamic jumps, ununrolled loops, or
// exceeding bounded step/node budgets. Any uniform row influencing a CMP
// consumed by a dynamic branch is marked in Discrete; outputs and temps join
// via bitwise union across both arms of every dynamic branch.
inline void BuildCfgTaint(const DecodedProgram& prog, FlatVariant& variant,
                          const std::array<std::array<uint8_t, 4>, 4>* intUniforms) {
    variant.CfgTaintChecked = true;
    variant.CfgTaintValid = false;
    variant.CfgTaintUsesLoopInts = false;

    const DecodedInst* const base = prog.Insts.data();
    const uint32_t codeSize = static_cast<uint32_t>(prog.Insts.size());
    if (variant.EntryPoint >= codeSize || codeSize > 4096U) {
        return;
    }

    // Mark branch target / rejoin PCs so sequential dynamic branches merge in
    // linear time instead of exploring 2^K redundant paths.
    std::array<uint64_t, 64> mergePcBits{};
    const auto markMergePc = [&](uint32_t p) noexcept {
        if (p < codeSize) {
            mergePcBits[p >> 6U] |= uint64_t{1} << (p & 63U);
        }
    };
    const auto isMergePc = [&](uint32_t p) noexcept -> bool {
        return p < codeSize && ((mergePcBits[p >> 6U] >> (p & 63U)) & 1U) != 0U;
    };
    for (uint32_t i = 0U; i < codeSize; ++i) {
        const auto& ins = base[i];
        switch (ins.Op) {
        case DecodedOp::Ifc:
            markMergePc(ins.Target);
            markMergePc(ins.EndOrCount);
            break;
        case DecodedOp::Jmpc:
            markMergePc(ins.Target);
            break;
        case DecodedOp::Callc:
            markMergePc(ins.Target);
            markMergePc(i + 1U);
            break;
        case DecodedOp::Loop:
            markMergePc(ins.EndOrCount);
            break;
        default:
            break;
        }
    }

    struct ScopeKey {
        uint32_t Pc = 0;
        uint8_t ActiveScopes = 0;
        uint8_t CallCount = 0;
        uint8_t IfCount = 0;
        uint8_t LoopCount = 0;
        int32_t CurAL = 0;
        std::array<CallEntry, 4> Calls{};
        std::array<IfEntry, 8> Ifs{};
        std::array<LoopEntry, 4> Loops{};

        [[nodiscard]] bool operator==(const ScopeKey& o) const noexcept {
            if (Pc != o.Pc || ActiveScopes != o.ActiveScopes ||
                CallCount != o.CallCount || IfCount != o.IfCount ||
                LoopCount != o.LoopCount || CurAL != o.CurAL) {
                return false;
            }
            for (uint8_t i = 0U; i < CallCount; ++i) {
                if (Calls[i].EndAddress != o.Calls[i].EndAddress ||
                    Calls[i].ReturnAddress != o.Calls[i].ReturnAddress) {
                    return false;
                }
            }
            for (uint8_t i = 0U; i < IfCount; ++i) {
                if (Ifs[i].ElseAddress != o.Ifs[i].ElseAddress ||
                    Ifs[i].EndAddress != o.Ifs[i].EndAddress) {
                    return false;
                }
            }
            for (uint8_t i = 0U; i < LoopCount; ++i) {
                if (Loops[i].EntryAddress != o.Loops[i].EntryAddress ||
                    Loops[i].EndAddress != o.Loops[i].EndAddress ||
                    Loops[i].Remaining != o.Loops[i].Remaining ||
                    Loops[i].Increment != o.Loops[i].Increment ||
                    Loops[i].PreviousCounter != o.Loops[i].PreviousCounter) {
                    return false;
                }
            }
            return true;
        }
    };

    struct CfgDataState {
        std::array<RowVector, 16> Temp{};
        std::array<RowVector, 16> Out{};
        std::array<Rows, 2> CmpRows{};

        bool MergeFrom(const CfgDataState& src) noexcept {
            bool changed = false;
            for (size_t r = 0U; r < 16U; ++r) {
                for (size_t c = 0U; c < 4U; ++c) {
                    const uint64_t t0 = Temp[r][c][0] | src.Temp[r][c][0];
                    const uint64_t t1 = Temp[r][c][1] | src.Temp[r][c][1];
                    if (t0 != Temp[r][c][0] || t1 != Temp[r][c][1]) {
                        Temp[r][c][0] = t0;
                        Temp[r][c][1] = t1;
                        changed = true;
                    }
                    const uint64_t o0 = Out[r][c][0] | src.Out[r][c][0];
                    const uint64_t o1 = Out[r][c][1] | src.Out[r][c][1];
                    if (o0 != Out[r][c][0] || o1 != Out[r][c][1]) {
                        Out[r][c][0] = o0;
                        Out[r][c][1] = o1;
                        changed = true;
                    }
                }
            }
            for (size_t i = 0U; i < 2U; ++i) {
                const uint64_t c0 = CmpRows[i][0] | src.CmpRows[i][0];
                const uint64_t c1 = CmpRows[i][1] | src.CmpRows[i][1];
                if (c0 != CmpRows[i][0] || c1 != CmpRows[i][1]) {
                    CmpRows[i][0] = c0;
                    CmpRows[i][1] = c1;
                    changed = true;
                }
            }
            return changed;
        }
    };

    struct MergeNode {
        ScopeKey Key;
        CfgDataState State;
        bool Queued = false;
    };

    struct PendingPath {
        ScopeKey Key;
        CfgDataState State;
    };

    const auto makeScopeKey = [](uint32_t pc, uint8_t activeScopes, int32_t curAL,
                                 const RingStack<CallEntry, 4>& calls,
                                 const RingStack<IfEntry, 8>& ifs,
                                 const RingStack<LoopEntry, 4>& loops) noexcept -> ScopeKey {
        ScopeKey k{};
        k.Pc = pc;
        k.ActiveScopes = activeScopes;
        k.CurAL = curAL;
        k.CallCount = static_cast<uint8_t>(calls.Size());
        k.IfCount = static_cast<uint8_t>(ifs.Size());
        k.LoopCount = static_cast<uint8_t>(loops.Size());
        for (uint8_t i = 0U; i < k.CallCount; ++i) k.Calls[i] = calls.At(i);
        for (uint8_t i = 0U; i < k.IfCount; ++i) k.Ifs[i] = ifs.At(i);
        for (uint8_t i = 0U; i < k.LoopCount; ++i) k.Loops[i] = loops.At(i);
        return k;
    };

    const auto restoreScopes = [](const ScopeKey& k, uint32_t& pc, uint8_t& activeScopes,
                                  int32_t& curAL, RingStack<CallEntry, 4>& calls,
                                  RingStack<IfEntry, 8>& ifs,
                                  RingStack<LoopEntry, 4>& loops) noexcept {
        pc = k.Pc;
        activeScopes = k.ActiveScopes;
        curAL = k.CurAL;
        calls = {};
        for (uint8_t i = 0U; i < k.CallCount; ++i) calls.Push(k.Calls[i]);
        ifs = {};
        for (uint8_t i = 0U; i < k.IfCount; ++i) ifs.Push(k.Ifs[i]);
        loops = {};
        for (uint8_t i = 0U; i < k.LoopCount; ++i) loops.Push(k.Loops[i]);
    };

    constexpr size_t kMaxMergeNodes = 64U;
    constexpr uint32_t kMaxCfgSteps = 2048U;
    std::vector<MergeNode> mergeNodes;
    mergeNodes.reserve(16U);
    std::vector<size_t> mergeQueue;
    mergeQueue.reserve(16U);
    std::vector<PendingPath> directQueue;
    directQueue.reserve(16U);

    bool bailed = false;
    bool hasExit = false;
    bool usedLoopInts = false;
    uint32_t totalSteps = 0U;
    PicaVertexProgramCpuTaint outTaint{};
    const uint16_t boolMask = variant.BoolMask;

    const auto enqueuePath = [&](const ScopeKey& key, const CfgDataState& state) {
        if (bailed) return;
        if (isMergePc(key.Pc)) {
            for (size_t idx = 0U; idx < mergeNodes.size(); ++idx) {
                if (mergeNodes[idx].Key == key) {
                    if (mergeNodes[idx].State.MergeFrom(state) && !mergeNodes[idx].Queued) {
                        mergeNodes[idx].Queued = true;
                        mergeQueue.push_back(idx);
                    }
                    return;
                }
            }
            if (mergeNodes.size() >= kMaxMergeNodes) {
                bailed = true;
                return;
            }
            const size_t idx = mergeNodes.size();
            mergeNodes.push_back({key, state, true});
            mergeQueue.push_back(idx);
            return;
        }
        if (directQueue.size() >= kMaxMergeNodes) {
            bailed = true;
            return;
        }
        directQueue.push_back({key, state});
    };

    const auto applyScopePops = [](uint32_t next, bool breakLoop, uint32_t& pc,
                                   uint8_t& activeScopes, int32_t& curAL,
                                   RingStack<CallEntry, 4>& calls,
                                   RingStack<IfEntry, 8>& ifs,
                                   RingStack<LoopEntry, 4>& loops) noexcept {
        if (activeScopes == 0U) return;
        if ((activeScopes & 1U) != 0U && calls.Top().EndAddress == next) {
            uint32_t callPc = next;
            for (unsigned popped = 0U; popped < 4U; ++popped) {
                if (calls.Empty() || calls.Top().EndAddress != callPc) break;
                if (popped < 3U) {
                    pc = calls.Top().ReturnAddress;
                    callPc = pc;
                }
                calls.Pop();
            }
            if (calls.Empty()) activeScopes &= ~1U;
        }
        if ((activeScopes & 2U) != 0U && ifs.Top().ElseAddress == next) {
            pc = ifs.Top().EndAddress;
            ifs.Pop();
            if (ifs.Empty()) activeScopes &= ~2U;
        }
        if ((activeScopes & 4U) != 0U && (loops.Top().EndAddress == next || breakLoop)) {
            auto& loop = loops.Top();
            curAL += loop.Increment;
            if (!breakLoop && loop.Remaining-- != 0U) {
                pc = loop.EntryAddress;
            } else {
                pc = loop.EndAddress;
                if (loops.Size() > 1U) curAL = loop.PreviousCounter;
                loops.Pop();
                if (loops.Empty()) activeScopes &= ~4U;
            }
        }
    };

    {
        ScopeKey initKey{};
        initKey.Pc = variant.EntryPoint;
        directQueue.push_back({initKey, CfgDataState{}});
    }

    while (!bailed && (!directQueue.empty() || !mergeQueue.empty())) {
        ScopeKey startKey{};
        CfgDataState state{};
        if (!directQueue.empty()) {
            startKey = directQueue.back().Key;
            state = directQueue.back().State;
            directQueue.pop_back();
        } else {
            const size_t idx = mergeQueue.back();
            mergeQueue.pop_back();
            mergeNodes[idx].Queued = false;
            startKey = mergeNodes[idx].Key;
            state = mergeNodes[idx].State;
        }

        uint32_t pc = 0U;
        uint8_t activeScopes = 0U;
        int32_t curAL = 0;
        RingStack<CallEntry, 4> calls;
        RingStack<IfEntry, 8> ifs;
        RingStack<LoopEntry, 4> loops;
        restoreScopes(startKey, pc, activeScopes, curAL, calls, ifs, loops);

        const auto sourceRows = [&](const DecodedOperand& op) noexcept -> RowVector {
            if (op.Reg < 0x10U) return {};
            if (op.Reg < 0x20U) {
                const RowVector& tr = state.Temp[op.Reg - 0x10U];
                return {tr[op.Swz[0]], tr[op.Swz[1]], tr[op.Swz[2]], tr[op.Swz[3]]};
            }
            Rows rows{};
            const uint32_t idx = static_cast<uint32_t>(op.Reg - 0x20U) & 0x7FU;
            if (idx < 96U) {
                rows[idx >> 6U] |= uint64_t{1} << (idx & 63U);
            }
            return {rows, rows, rows, rows};
        };

        const auto storeRows = [&](uint8_t dst, uint8_t mask, const RowVector& rows) noexcept {
            RowVector& destination = dst < 0x10U ? state.Out[dst] : state.Temp[(dst - 0x10U) & 0xFU];
            for (unsigned c = 0U; c < 4U; ++c) {
                if ((mask & (0x8U >> c)) == 0U) continue;
                destination[c] = rows[c];
                outTaint.Read = Union(outTaint.Read, rows[c]);
            }
        };

        bool firstInstOfRun = true;
        while (!bailed) {
            if (pc >= codeSize || ++totalSteps > kMaxCfgSteps) {
                bailed = true;
                break;
            }
            if (!firstInstOfRun && isMergePc(pc)) {
                enqueuePath(makeScopeKey(pc, activeScopes, curAL, calls, ifs, loops), state);
                break;
            }
            firstInstOfRun = false;

            const DecodedInst& rawInst = base[pc];
            const uint32_t next = pc + 1U;
            if (rawInst.Op == DecodedOp::End) {
                for (size_t r = 0U; r < 16U; ++r) {
                    for (size_t c = 0U; c < 4U; ++c) {
                        outTaint.Outputs[r][c] = Union(outTaint.Outputs[r][c], state.Out[r][c]);
                    }
                }
                hasExit = true;
                break;
            }
            if (rawInst.Op <= DecodedOp::Nop) {
                if (rawInst.Op == DecodedOp::Mova) {
                    bailed = true;
                    break;
                }
                if (rawInst.Op != DecodedOp::Nop) {
                    DecodedInst inst = rawInst;
                    const unsigned srcCount = DataOpSourceCount(inst.Op);
                    bool addrOk = true;
                    for (unsigned s = 0U; s < srcCount; ++s) {
                        if (inst.Src[s].AddrReg == 1U || inst.Src[s].AddrReg == 2U) {
                            addrOk = false;
                            break;
                        }
                    }
                    if (!addrOk || !ResolveAlOperands(inst, curAL)) {
                        bailed = true;
                        break;
                    }
                    if (inst.Op == DecodedOp::Cmp) {
                        const RowVector ra = sourceRows(inst.Src[0]);
                        const RowVector rb = sourceRows(inst.Src[1]);
                        for (unsigned i = 0U; i < 2U; ++i) {
                            state.CmpRows[i] = Union(ra[i], rb[i]);
                            outTaint.Read = Union(outTaint.Read, state.CmpRows[i]);
                        }
                    } else if (inst.Op == DecodedOp::Mad) {
                        const RowVector ra = sourceRows(inst.Src[0]);
                        const RowVector rb = sourceRows(inst.Src[1]);
                        const RowVector rc = sourceRows(inst.Src[2]);
                        RowVector rows{};
                        for (unsigned i = 0U; i < 4U; ++i) {
                            rows[i] = Union(Union(ra[i], rb[i]), rc[i]);
                        }
                        storeRows(inst.Dst, inst.WriteMask, rows);
                    } else {
                        const RowVector ra = sourceRows(inst.Src[0]);
                        RowVector rows{};
                        const auto mergeAll = [&](unsigned countA, bool withB, unsigned countB) {
                            Rows merged{};
                            for (unsigned i = 0U; i < countA; ++i) merged = Union(merged, ra[i]);
                            if (withB) {
                                const RowVector rb = sourceRows(inst.Src[1]);
                                for (unsigned i = 0U; i < countB; ++i) merged = Union(merged, rb[i]);
                            }
                            rows.fill(merged);
                        };
                        switch (inst.Op) {
                        case DecodedOp::Dp3: mergeAll(3U, true, 3U); break;
                        case DecodedOp::Dp4: mergeAll(4U, true, 4U); break;
                        case DecodedOp::Dph: mergeAll(3U, true, 4U); break;
                        case DecodedOp::Dst: {
                            const RowVector rb = sourceRows(inst.Src[1]);
                            rows = {Rows{}, Union(ra[1], rb[1]), ra[2], rb[3]};
                            break;
                        }
                        case DecodedOp::Ex2:
                        case DecodedOp::Lg2:
                        case DecodedOp::Rcp:
                        case DecodedOp::Rsq:
                            mergeAll(1U, false, 0U);
                            break;
                        case DecodedOp::Mov:
                        case DecodedOp::MovFast:
                        case DecodedOp::Flr:
                            rows = ra;
                            break;
                        default: {
                            const RowVector rb = sourceRows(inst.Src[1]);
                            for (unsigned i = 0U; i < 4U; ++i) rows[i] = Union(ra[i], rb[i]);
                            break;
                        }
                        }
                        storeRows(inst.Dst, inst.WriteMask, rows);
                    }
                }
                pc = next;
                applyScopePops(next, false, pc, activeScopes, curAL, calls, ifs, loops);
                continue;
            }

            uint32_t target = next;
            bool breakLoop = false;
            switch (rawInst.Op) {
            case DecodedOp::Break:
                if ((activeScopes & 4U) == 0U) {
                    bailed = true;
                    break;
                }
                breakLoop = true;
                break;
            case DecodedOp::Call:
                if (calls.Size() >= 4U || rawInst.Target >= codeSize) {
                    bailed = true;
                    break;
                }
                calls.Push({rawInst.EndOrCount, next});
                activeScopes |= 1U;
                target = rawInst.Target;
                break;
            case DecodedOp::Callu:
                if (((boolMask >> rawInst.UniformId) & 1U) != 0U) {
                    if (calls.Size() >= 4U || rawInst.Target >= codeSize) {
                        bailed = true;
                        break;
                    }
                    calls.Push({rawInst.EndOrCount, next});
                    activeScopes |= 1U;
                    target = rawInst.Target;
                }
                break;
            case DecodedOp::Ifu:
                if (((boolMask >> rawInst.UniformId) & 1U) != 0U) {
                    if (ifs.Size() >= 8U) {
                        bailed = true;
                        break;
                    }
                    ifs.Push({rawInst.Target, rawInst.EndOrCount});
                    activeScopes |= 2U;
                } else {
                    target = rawInst.Target;
                }
                break;
            case DecodedOp::Jmpu:
                if ((((boolMask >> rawInst.UniformId) & 1U) != 0U) == (rawInst.WriteMask != 0U)) {
                    target = rawInst.Target;
                }
                break;
            case DecodedOp::Loop: {
                usedLoopInts = true;
                if (intUniforms == nullptr || loops.Size() >= 4U) {
                    bailed = true;
                    break;
                }
                const auto& parameters = (*intUniforms)[rawInst.UniformId];
                if (parameters[0] > 32U) {
                    bailed = true;
                    break;
                }
                loops.Push({next, rawInst.EndOrCount, parameters[0], parameters[2],
                            static_cast<uint8_t>(curAL)});
                activeScopes |= 4U;
                curAL = parameters[1];
                break;
            }
            case DecodedOp::Ifc: {
                outTaint.Discrete = Union(outTaint.Discrete, Union(state.CmpRows[0], state.CmpRows[1]));
                if (ifs.Size() >= 8U || rawInst.Target >= codeSize) {
                    bailed = true;
                    break;
                }
                auto ifsTrue = ifs;
                auto callsTrue = calls;
                auto loopsTrue = loops;
                uint8_t scopesTrue = static_cast<uint8_t>(activeScopes | 2U);
                int32_t alTrue = curAL;
                uint32_t pcTrue = next;
                ifsTrue.Push({rawInst.Target, rawInst.EndOrCount});
                applyScopePops(next, false, pcTrue, scopesTrue, alTrue, callsTrue, ifsTrue, loopsTrue);
                enqueuePath(makeScopeKey(pcTrue, scopesTrue, alTrue, callsTrue, ifsTrue, loopsTrue), state);

                auto ifsFalse = ifs;
                auto callsFalse = calls;
                auto loopsFalse = loops;
                uint8_t scopesFalse = activeScopes;
                int32_t alFalse = curAL;
                uint32_t pcFalse = rawInst.Target;
                applyScopePops(next, false, pcFalse, scopesFalse, alFalse, callsFalse, ifsFalse, loopsFalse);
                enqueuePath(makeScopeKey(pcFalse, scopesFalse, alFalse, callsFalse, ifsFalse, loopsFalse), state);
                goto end_run;
            }
            case DecodedOp::Jmpc: {
                outTaint.Discrete = Union(outTaint.Discrete, Union(state.CmpRows[0], state.CmpRows[1]));
                if (rawInst.Target <= pc || rawInst.Target >= codeSize) {
                    bailed = true;
                    break;
                }
                auto callsTaken = calls;
                auto ifsTaken = ifs;
                auto loopsTaken = loops;
                uint8_t scopesTaken = activeScopes;
                int32_t alTaken = curAL;
                uint32_t pcTaken = rawInst.Target;
                applyScopePops(next, false, pcTaken, scopesTaken, alTaken, callsTaken, ifsTaken, loopsTaken);
                enqueuePath(makeScopeKey(pcTaken, scopesTaken, alTaken, callsTaken, ifsTaken, loopsTaken), state);

                auto callsFall = calls;
                auto ifsFall = ifs;
                auto loopsFall = loops;
                uint8_t scopesFall = activeScopes;
                int32_t alFall = curAL;
                uint32_t pcFall = next;
                applyScopePops(next, false, pcFall, scopesFall, alFall, callsFall, ifsFall, loopsFall);
                enqueuePath(makeScopeKey(pcFall, scopesFall, alFall, callsFall, ifsFall, loopsFall), state);
                goto end_run;
            }
            case DecodedOp::Callc: {
                outTaint.Discrete = Union(outTaint.Discrete, Union(state.CmpRows[0], state.CmpRows[1]));
                if (calls.Size() >= 4U || rawInst.Target >= codeSize) {
                    bailed = true;
                    break;
                }
                auto callsTaken = calls;
                auto ifsTaken = ifs;
                auto loopsTaken = loops;
                uint8_t scopesTaken = static_cast<uint8_t>(activeScopes | 1U);
                int32_t alTaken = curAL;
                uint32_t pcTaken = rawInst.Target;
                callsTaken.Push({rawInst.EndOrCount, next});
                applyScopePops(next, false, pcTaken, scopesTaken, alTaken, callsTaken, ifsTaken, loopsTaken);
                enqueuePath(makeScopeKey(pcTaken, scopesTaken, alTaken, callsTaken, ifsTaken, loopsTaken), state);

                auto callsSkip = calls;
                auto ifsSkip = ifs;
                auto loopsSkip = loops;
                uint8_t scopesSkip = activeScopes;
                int32_t alSkip = curAL;
                uint32_t pcSkip = next;
                applyScopePops(next, false, pcSkip, scopesSkip, alSkip, callsSkip, ifsSkip, loopsSkip);
                enqueuePath(makeScopeKey(pcSkip, scopesSkip, alSkip, callsSkip, ifsSkip, loopsSkip), state);
                goto end_run;
            }
            case DecodedOp::Breakc: {
                outTaint.Discrete = Union(outTaint.Discrete, Union(state.CmpRows[0], state.CmpRows[1]));
                if ((activeScopes & 4U) == 0U) {
                    bailed = true;
                    break;
                }
                auto callsBrk = calls;
                auto ifsBrk = ifs;
                auto loopsBrk = loops;
                uint8_t scopesBrk = activeScopes;
                int32_t alBrk = curAL;
                uint32_t pcBrk = next;
                applyScopePops(next, true, pcBrk, scopesBrk, alBrk, callsBrk, ifsBrk, loopsBrk);
                enqueuePath(makeScopeKey(pcBrk, scopesBrk, alBrk, callsBrk, ifsBrk, loopsBrk), state);

                auto callsCont = calls;
                auto ifsCont = ifs;
                auto loopsCont = loops;
                uint8_t scopesCont = activeScopes;
                int32_t alCont = curAL;
                uint32_t pcCont = next;
                applyScopePops(next, false, pcCont, scopesCont, alCont, callsCont, ifsCont, loopsCont);
                enqueuePath(makeScopeKey(pcCont, scopesCont, alCont, callsCont, ifsCont, loopsCont), state);
                goto end_run;
            }
            default:
                bailed = true;
                break;
            }
            if (bailed) break;
            pc = target;
            applyScopePops(next, breakLoop, pc, activeScopes, curAL, calls, ifs, loops);
        }
    end_run:
        ;
    }

    if (bailed || !hasExit) {
        return;
    }
    if (variant.CfgTaint == nullptr) {
        variant.CfgTaint = std::make_unique<PicaVertexProgramCpuTaint>();
    }
    *variant.CfgTaint = outTaint;
    variant.CfgTaintUsesLoopInts = usedLoopInts;
    variant.CfgTaintValid = true;
}

namespace AlphaProvOps {

using PicaOutputComponentProvenance = PicaOutputProvenanceValue;
using Kind = PicaOutputComponentProvenanceKind;
using Why = PicaOutputComponentUnknownWhy;

[[nodiscard]] constexpr PicaOutputComponentProvenance MakeUnknown(Why why) noexcept {
    PicaOutputComponentProvenance p{};
    p.Kind = Kind::Unknown;
    p.UnknownWhy = why;
    return p;
}

[[nodiscard]] constexpr bool IsSimpleProduct(const PicaOutputComponentProvenance& p) noexcept {
    return p.Kind == Kind::Uniform || p.Kind == Kind::Input ||
           p.Kind == Kind::InputTimesUniform || p.Kind == Kind::UniformTimesUniform ||
           p.Kind == Kind::InputTimesTwoUniforms;
}

[[nodiscard]] constexpr Why CombineUnknownWhy(const PicaOutputComponentProvenance& a,
                                              const PicaOutputComponentProvenance& b) noexcept {
    if ((a.Kind == Kind::Unknown && a.UnknownWhy == Why::Branch) ||
        (b.Kind == Kind::Unknown && b.UnknownWhy == Why::Branch)) {
        return Why::Branch;
    }
    return Why::Op;
}

[[nodiscard]] constexpr PicaOutputComponentProvenance ExtractTerm0(
    const PicaOutputComponentProvenance& src) noexcept {
    PicaOutputComponentProvenance t{};
    t.Kind = src.Term0Kind;
    t.InputReg = src.InputReg;
    t.InputComp = src.InputComp;
    t.UniformRow = src.UniformRow;
    t.UniformComp = src.UniformComp;
    t.Uniform2Row = src.Uniform2Row;
    t.Uniform2Comp = src.Uniform2Comp;
    return t;
}

[[nodiscard]] constexpr PicaOutputComponentProvenance ExtractTerm1(
    const PicaOutputComponentProvenance& src) noexcept {
    PicaOutputComponentProvenance t{};
    t.Kind = src.Term1Kind;
    t.InputReg = src.Term1InputReg;
    t.InputComp = src.Term1InputComp;
    t.UniformRow = src.Term1UniformRow;
    t.UniformComp = src.Term1UniformComp;
    t.Uniform2Row = src.Term1Uniform2Row;
    t.Uniform2Comp = src.Term1Uniform2Comp;
    return t;
}

[[nodiscard]] constexpr PicaOutputComponentProvenance StripBounds(
    const PicaOutputComponentProvenance& src) noexcept {
    PicaOutputComponentProvenance t = src;
    t.FloorUniformRow = 0U;
    t.FloorUniformComp = 0U;
    t.CeilUniformRow = 0U;
    t.CeilUniformComp = 0U;
    t.HasFloorUniform = false;
    t.HasCeilUniform = false;
    t.RequirePositive = false;
    return t;
}

[[nodiscard]] constexpr bool SameBaseSimple(const PicaOutputComponentProvenance& a,
                                            const PicaOutputComponentProvenance& b) noexcept {
    return IsSimpleProduct(a) && IsSimpleProduct(b) && StripBounds(a) == StripBounds(b);
}

[[nodiscard]] constexpr bool SameBinaryTerms(const PicaOutputComponentProvenance& a,
                                             const PicaOutputComponentProvenance& b) noexcept {
    const auto a0 = ExtractTerm0(a);
    const auto a1 = ExtractTerm1(a);
    const auto b0 = ExtractTerm0(b);
    const auto b1 = ExtractTerm1(b);
    return (a0 == b0 && a1 == b1) || (a0 == b1 && a1 == b0);
}

[[nodiscard]] constexpr bool MergeBounds(const PicaOutputComponentProvenance& a,
                                         const PicaOutputComponentProvenance& b,
                                         bool& hasFloorOut, uint8_t& fRowOut, uint8_t& fCompOut,
                                         bool& hasCeilOut, uint8_t& cRowOut, uint8_t& cCompOut) noexcept {
    if (a.HasFloorUniform && b.HasFloorUniform) {
        if (a.FloorUniformRow != b.FloorUniformRow || a.FloorUniformComp != b.FloorUniformComp) {
            return false;
        }
        hasFloorOut = true;
        fRowOut = a.FloorUniformRow;
        fCompOut = a.FloorUniformComp;
    } else if (a.HasFloorUniform) {
        hasFloorOut = true;
        fRowOut = a.FloorUniformRow;
        fCompOut = a.FloorUniformComp;
    } else if (b.HasFloorUniform) {
        hasFloorOut = true;
        fRowOut = b.FloorUniformRow;
        fCompOut = b.FloorUniformComp;
    } else {
        hasFloorOut = false;
        fRowOut = 0U;
        fCompOut = 0U;
    }
    if (a.HasCeilUniform && b.HasCeilUniform) {
        if (a.CeilUniformRow != b.CeilUniformRow || a.CeilUniformComp != b.CeilUniformComp) {
            return false;
        }
        hasCeilOut = true;
        cRowOut = a.CeilUniformRow;
        cCompOut = a.CeilUniformComp;
    } else if (a.HasCeilUniform) {
        hasCeilOut = true;
        cRowOut = a.CeilUniformRow;
        cCompOut = a.CeilUniformComp;
    } else if (b.HasCeilUniform) {
        hasCeilOut = true;
        cRowOut = b.CeilUniformRow;
        cCompOut = b.CeilUniformComp;
    } else {
        hasCeilOut = false;
        cRowOut = 0U;
        cCompOut = 0U;
    }
    return true;
}

[[nodiscard]] constexpr PicaOutputComponentProvenance MakeMinOrMax(
    Kind opKind, const PicaOutputComponentProvenance& a, const PicaOutputComponentProvenance& b,
    bool hasFloor = false, uint8_t floorRow = 0U, uint8_t floorComp = 0U,
    bool hasCeil = false, uint8_t ceilRow = 0U, uint8_t ceilComp = 0U) noexcept {
    PicaOutputComponentProvenance p{};
    p.Kind = opKind;
    p.Term0Kind = a.Kind;
    p.InputReg = a.InputReg;
    p.InputComp = a.InputComp;
    p.UniformRow = a.UniformRow;
    p.UniformComp = a.UniformComp;
    p.Uniform2Row = a.Uniform2Row;
    p.Uniform2Comp = a.Uniform2Comp;
    p.Term1Kind = b.Kind;
    p.Term1InputReg = b.InputReg;
    p.Term1InputComp = b.InputComp;
    p.Term1UniformRow = b.UniformRow;
    p.Term1UniformComp = b.UniformComp;
    p.Term1Uniform2Row = b.Uniform2Row;
    p.Term1Uniform2Comp = b.Uniform2Comp;
    p.FloorUniformRow = floorRow;
    p.FloorUniformComp = floorComp;
    p.CeilUniformRow = ceilRow;
    p.CeilUniformComp = ceilComp;
    p.HasFloorUniform = hasFloor;
    p.HasCeilUniform = hasCeil;
    p.RequirePositive = true;
    return p;
}

[[nodiscard]] constexpr PicaOutputComponentProvenance MulSimple(
    const PicaOutputComponentProvenance& a, const PicaOutputComponentProvenance& b) noexcept {
    if (a.HasFloorUniform || a.HasCeilUniform || b.HasFloorUniform || b.HasCeilUniform) {
        return MakeUnknown(CombineUnknownWhy(a, b));
    }
    if (a.Kind == Kind::Input && b.Kind == Kind::Uniform) {
        PicaOutputComponentProvenance p{};
        p.Kind = Kind::InputTimesUniform;
        p.InputReg = a.InputReg;
        p.InputComp = a.InputComp;
        p.UniformRow = b.UniformRow;
        p.UniformComp = b.UniformComp;
        return p;
    }
    if (a.Kind == Kind::Uniform && b.Kind == Kind::Input) {
        PicaOutputComponentProvenance p{};
        p.Kind = Kind::InputTimesUniform;
        p.InputReg = b.InputReg;
        p.InputComp = b.InputComp;
        p.UniformRow = a.UniformRow;
        p.UniformComp = a.UniformComp;
        return p;
    }
    if (a.Kind == Kind::Uniform && b.Kind == Kind::Uniform) {
        PicaOutputComponentProvenance p{};
        p.Kind = Kind::UniformTimesUniform;
        p.UniformRow = a.UniformRow;
        p.UniformComp = a.UniformComp;
        p.Uniform2Row = b.UniformRow;
        p.Uniform2Comp = b.UniformComp;
        return p;
    }
    if (a.Kind == Kind::InputTimesUniform && b.Kind == Kind::Uniform) {
        PicaOutputComponentProvenance p{};
        p.Kind = Kind::InputTimesTwoUniforms;
        p.InputReg = a.InputReg;
        p.InputComp = a.InputComp;
        p.UniformRow = a.UniformRow;
        p.UniformComp = a.UniformComp;
        p.Uniform2Row = b.UniformRow;
        p.Uniform2Comp = b.UniformComp;
        return p;
    }
    if (a.Kind == Kind::Uniform && b.Kind == Kind::InputTimesUniform) {
        PicaOutputComponentProvenance p{};
        p.Kind = Kind::InputTimesTwoUniforms;
        p.InputReg = b.InputReg;
        p.InputComp = b.InputComp;
        p.UniformRow = b.UniformRow;
        p.UniformComp = b.UniformComp;
        p.Uniform2Row = a.UniformRow;
        p.Uniform2Comp = a.UniformComp;
        return p;
    }
    if (a.Kind == Kind::Input && b.Kind == Kind::UniformTimesUniform) {
        PicaOutputComponentProvenance p{};
        p.Kind = Kind::InputTimesTwoUniforms;
        p.InputReg = a.InputReg;
        p.InputComp = a.InputComp;
        p.UniformRow = b.UniformRow;
        p.UniformComp = b.UniformComp;
        p.Uniform2Row = b.Uniform2Row;
        p.Uniform2Comp = b.Uniform2Comp;
        return p;
    }
    if (a.Kind == Kind::UniformTimesUniform && b.Kind == Kind::Input) {
        PicaOutputComponentProvenance p{};
        p.Kind = Kind::InputTimesTwoUniforms;
        p.InputReg = b.InputReg;
        p.InputComp = b.InputComp;
        p.UniformRow = a.UniformRow;
        p.UniformComp = a.UniformComp;
        p.Uniform2Row = a.Uniform2Row;
        p.Uniform2Comp = a.Uniform2Comp;
        return p;
    }
    return MakeUnknown(CombineUnknownWhy(a, b));
}

[[nodiscard]] constexpr bool ExtractPureUniformSumTerms(
    const PicaOutputComponentProvenance& p,
    std::array<PicaOutputSumTerm, kPicaOutputMaxSumTerms>& out,
    uint8_t& countOut) noexcept {
    if (p.HasFloorUniform || p.HasCeilUniform) {
        return false;
    }
    if (p.Kind == Kind::Uniform) {
        out[0] = {p.UniformRow, p.UniformComp, 0U, 0U};
        countOut = 1U;
        return true;
    }
    if (p.Kind == Kind::UniformTimesUniform) {
        out[0] = {p.UniformRow, p.UniformComp, p.Uniform2Row,
                  static_cast<uint8_t>((p.Uniform2Comp & 3U) | 0x80U)};
        countOut = 1U;
        return true;
    }
    if (p.Kind == Kind::UniformSum && p.SumTermCount > 0U &&
        p.SumTermCount <= kPicaOutputMaxSumTerms) {
        for (uint8_t i = 0U; i < p.SumTermCount; ++i) {
            out[i] = p.SumTerms[i];
        }
        countOut = p.SumTermCount;
        return true;
    }
    return false;
}

[[nodiscard]] constexpr PicaOutputComponentProvenance ApplyAdd(
    const PicaOutputComponentProvenance& a, const PicaOutputComponentProvenance& b) noexcept {
    std::array<PicaOutputSumTerm, kPicaOutputMaxSumTerms> termsA{};
    std::array<PicaOutputSumTerm, kPicaOutputMaxSumTerms> termsB{};
    uint8_t countA = 0U;
    uint8_t countB = 0U;
    if (!ExtractPureUniformSumTerms(a, termsA, countA) ||
        !ExtractPureUniformSumTerms(b, termsB, countB) ||
        static_cast<unsigned>(countA) + countB > kPicaOutputMaxSumTerms) {
        return MakeUnknown(CombineUnknownWhy(a, b));
    }
    PicaOutputComponentProvenance out{};
    out.Kind = Kind::UniformSum;
    out.RequirePositive = true;
    out.SumTermCount = static_cast<uint8_t>(countA + countB);
    for (uint8_t i = 0U; i < countA; ++i) {
        out.SumTerms[i] = termsA[i];
    }
    for (uint8_t i = 0U; i < countB; ++i) {
        out.SumTerms[countA + i] = termsB[i];
    }
    return out;
}

[[nodiscard]] constexpr PicaOutputComponentProvenance ApplyMul(
    const PicaOutputComponentProvenance& a, const PicaOutputComponentProvenance& b) noexcept {
    if (IsSimpleProduct(a) && IsSimpleProduct(b)) {
        return MulSimple(a, b);
    }
    // Multiply a pure-uniform sum by an input, input*uniform, or uniform.
    const auto mulUniformSum = [](const PicaOutputComponentProvenance& sum,
                                  const PicaOutputComponentProvenance& other) noexcept
        -> PicaOutputComponentProvenance {
        if (sum.HasFloorUniform || sum.HasCeilUniform ||
            other.HasFloorUniform || other.HasCeilUniform ||
            sum.SumTermCount == 0U || sum.SumTermCount > kPicaOutputMaxSumTerms) {
            return MakeUnknown(CombineUnknownWhy(sum, other));
        }
        if (other.Kind == Kind::Input) {
            PicaOutputComponentProvenance out = sum;
            out.Kind = Kind::InputTimesUniformSum;
            out.InputReg = other.InputReg;
            out.InputComp = other.InputComp;
            out.UniformRow = 0xFFU;
            out.UniformComp = 0U;
            out.RequirePositive = true;
            return out;
        }
        if (other.Kind == Kind::InputTimesUniform) {
            PicaOutputComponentProvenance out = sum;
            out.Kind = Kind::InputTimesUniformSum;
            out.InputReg = other.InputReg;
            out.InputComp = other.InputComp;
            out.UniformRow = other.UniformRow;
            out.UniformComp = other.UniformComp;
            out.RequirePositive = true;
            return out;
        }
        if (other.Kind == Kind::Uniform) {
            for (uint8_t i = 0U; i < sum.SumTermCount; ++i) {
                if ((sum.SumTerms[i].Comp1 & 0x80U) != 0U) {
                    return MakeUnknown(CombineUnknownWhy(sum, other));
                }
            }
            PicaOutputComponentProvenance out = sum;
            for (uint8_t i = 0U; i < out.SumTermCount; ++i) {
                out.SumTerms[i].Row1 = other.UniformRow;
                out.SumTerms[i].Comp1 = static_cast<uint8_t>((other.UniformComp & 3U) | 0x80U);
            }
            out.RequirePositive = true;
            return out;
        }
        return MakeUnknown(CombineUnknownWhy(sum, other));
    };
    if (a.Kind == Kind::UniformSum) {
        return mulUniformSum(a, b);
    }
    if (b.Kind == Kind::UniformSum) {
        return mulUniformSum(b, a);
    }
    // Positive-factor distribution over MinOfTwo: for s > 0 and t0, t1 >= 0,
    // min(t0, t1) * s == min(t0 * s, t1 * s) (MinOfTwo enforces RequirePositive).
    if (a.Kind == Kind::MinOfTwo && !a.HasFloorUniform && !a.HasCeilUniform &&
        IsSimpleProduct(b) && !b.HasFloorUniform && !b.HasCeilUniform) {
        const auto m0 = MulSimple(ExtractTerm0(a), b);
        const auto m1 = MulSimple(ExtractTerm1(a), b);
        if (IsSimpleProduct(m0) && IsSimpleProduct(m1)) {
            return MakeMinOrMax(Kind::MinOfTwo, m0, m1);
        }
    }
    if (b.Kind == Kind::MinOfTwo && !b.HasFloorUniform && !b.HasCeilUniform &&
        IsSimpleProduct(a) && !a.HasFloorUniform && !a.HasCeilUniform) {
        const auto m0 = MulSimple(a, ExtractTerm0(b));
        const auto m1 = MulSimple(a, ExtractTerm1(b));
        if (IsSimpleProduct(m0) && IsSimpleProduct(m1)) {
            return MakeMinOrMax(Kind::MinOfTwo, m0, m1);
        }
    }
    return MakeUnknown(CombineUnknownWhy(a, b));
}

[[nodiscard]] constexpr PicaOutputComponentProvenance ApplyMin(
    const PicaOutputComponentProvenance& a, const PicaOutputComponentProvenance& b) noexcept {
    if (IsSimpleProduct(a) && IsSimpleProduct(b)) {
        bool hasF = false;
        uint8_t fR = 0U;
        uint8_t fC = 0U;
        bool hasC = false;
        uint8_t cR = 0U;
        uint8_t cC = 0U;
        if (MergeBounds(a, b, hasF, fR, fC, hasC, cR, cC)) {
            if (SameBaseSimple(a, b)) {
                auto out = a;
                out.HasFloorUniform = hasF;
                out.FloorUniformRow = fR;
                out.FloorUniformComp = fC;
                out.HasCeilUniform = hasC;
                out.CeilUniformRow = cR;
                out.CeilUniformComp = cC;
                out.RequirePositive = a.RequirePositive || b.RequirePositive || hasF || hasC;
                return out;
            }
            return MakeMinOrMax(Kind::MinOfTwo, a, b, hasF, fR, fC, hasC, cR, cC);
        }
    }
    if (a.Kind == Kind::MaxOfTwo && !a.HasFloorUniform &&
        IsSimpleProduct(b) && !b.HasFloorUniform) {
        bool hasF = false;
        uint8_t fR = 0U;
        uint8_t fC = 0U;
        bool hasC = false;
        uint8_t cR = 0U;
        uint8_t cC = 0U;
        if (MergeBounds(a, b, hasF, fR, fC, hasC, cR, cC)) {
            if (a.Term1Kind == Kind::Uniform) {
                return MakeMinOrMax(Kind::MinOfTwo, ExtractTerm0(a), b,
                                    true, a.Term1UniformRow, a.Term1UniformComp,
                                    hasC, cR, cC);
            }
            if (a.Term0Kind == Kind::Uniform) {
                return MakeMinOrMax(Kind::MinOfTwo, ExtractTerm1(a), b,
                                    true, a.UniformRow, a.UniformComp,
                                    hasC, cR, cC);
            }
        }
    }
    if (b.Kind == Kind::MaxOfTwo && !b.HasFloorUniform &&
        IsSimpleProduct(a) && !a.HasFloorUniform) {
        bool hasF = false;
        uint8_t fR = 0U;
        uint8_t fC = 0U;
        bool hasC = false;
        uint8_t cR = 0U;
        uint8_t cC = 0U;
        if (MergeBounds(a, b, hasF, fR, fC, hasC, cR, cC)) {
            if (b.Term1Kind == Kind::Uniform) {
                return MakeMinOrMax(Kind::MinOfTwo, ExtractTerm0(b), a,
                                    true, b.Term1UniformRow, b.Term1UniformComp,
                                    hasC, cR, cC);
            }
            if (b.Term0Kind == Kind::Uniform) {
                return MakeMinOrMax(Kind::MinOfTwo, ExtractTerm1(b), a,
                                    true, b.UniformRow, b.UniformComp,
                                    hasC, cR, cC);
            }
        }
    }
    if (a.Kind == Kind::MinOfTwo && IsSimpleProduct(b)) {
        bool hasF = false;
        uint8_t fR = 0U;
        uint8_t fC = 0U;
        bool hasC = false;
        uint8_t cR = 0U;
        uint8_t cC = 0U;
        if ((SameBaseSimple(b, ExtractTerm0(a)) || SameBaseSimple(b, ExtractTerm1(a))) &&
            MergeBounds(a, b, hasF, fR, fC, hasC, cR, cC)) {
            auto out = a;
            out.HasFloorUniform = hasF;
            out.FloorUniformRow = fR;
            out.FloorUniformComp = fC;
            out.HasCeilUniform = hasC;
            out.CeilUniformRow = cR;
            out.CeilUniformComp = cC;
            out.RequirePositive = true;
            return out;
        }
        if (b.Kind == Kind::Uniform && !b.HasFloorUniform && !b.HasCeilUniform) {
            if (!a.HasCeilUniform ||
                (a.CeilUniformRow == b.UniformRow && a.CeilUniformComp == b.UniformComp)) {
                auto out = a;
                out.HasCeilUniform = true;
                out.CeilUniformRow = b.UniformRow;
                out.CeilUniformComp = b.UniformComp;
                out.RequirePositive = true;
                return out;
            }
        }
    }
    if (b.Kind == Kind::MinOfTwo && IsSimpleProduct(a)) {
        bool hasF = false;
        uint8_t fR = 0U;
        uint8_t fC = 0U;
        bool hasC = false;
        uint8_t cR = 0U;
        uint8_t cC = 0U;
        if ((SameBaseSimple(a, ExtractTerm0(b)) || SameBaseSimple(a, ExtractTerm1(b))) &&
            MergeBounds(a, b, hasF, fR, fC, hasC, cR, cC)) {
            auto out = b;
            out.HasFloorUniform = hasF;
            out.FloorUniformRow = fR;
            out.FloorUniformComp = fC;
            out.HasCeilUniform = hasC;
            out.CeilUniformRow = cR;
            out.CeilUniformComp = cC;
            out.RequirePositive = true;
            return out;
        }
        if (a.Kind == Kind::Uniform && !a.HasFloorUniform && !a.HasCeilUniform) {
            if (!b.HasCeilUniform ||
                (b.CeilUniformRow == a.UniformRow && b.CeilUniformComp == a.UniformComp)) {
                auto out = b;
                out.HasCeilUniform = true;
                out.CeilUniformRow = a.UniformRow;
                out.CeilUniformComp = a.UniformComp;
                out.RequirePositive = true;
                return out;
            }
        }
    }
    if (a.Kind == Kind::MaxOfTwo && b.Kind == Kind::Uniform && !b.HasFloorUniform && !b.HasCeilUniform) {
        if (!a.HasCeilUniform || (a.CeilUniformRow == b.UniformRow && a.CeilUniformComp == b.UniformComp)) {
            auto out = a;
            out.HasCeilUniform = true;
            out.CeilUniformRow = b.UniformRow;
            out.CeilUniformComp = b.UniformComp;
            out.RequirePositive = true;
            return out;
        }
    }
    if (b.Kind == Kind::MaxOfTwo && a.Kind == Kind::Uniform && !a.HasFloorUniform && !a.HasCeilUniform) {
        if (!b.HasCeilUniform || (b.CeilUniformRow == a.UniformRow && b.CeilUniformComp == a.UniformComp)) {
            auto out = b;
            out.HasCeilUniform = true;
            out.CeilUniformRow = a.UniformRow;
            out.CeilUniformComp = a.UniformComp;
            out.RequirePositive = true;
            return out;
        }
    }
    return MakeUnknown(CombineUnknownWhy(a, b));
}

[[nodiscard]] constexpr PicaOutputComponentProvenance ApplyMax(
    const PicaOutputComponentProvenance& a, const PicaOutputComponentProvenance& b) noexcept {
    if (a.Kind == Kind::MinOfTwo && b.Kind == Kind::Uniform && !b.HasFloorUniform && !b.HasCeilUniform) {
        if (!a.HasFloorUniform ||
            (a.FloorUniformRow == b.UniformRow && a.FloorUniformComp == b.UniformComp)) {
            auto out = a;
            out.HasFloorUniform = true;
            out.FloorUniformRow = b.UniformRow;
            out.FloorUniformComp = b.UniformComp;
            out.RequirePositive = true;
            return out;
        }
    }
    if (b.Kind == Kind::MinOfTwo && a.Kind == Kind::Uniform && !a.HasFloorUniform && !a.HasCeilUniform) {
        if (!b.HasFloorUniform ||
            (b.FloorUniformRow == a.UniformRow && b.FloorUniformComp == a.UniformComp)) {
            auto out = b;
            out.HasFloorUniform = true;
            out.FloorUniformRow = a.UniformRow;
            out.FloorUniformComp = a.UniformComp;
            out.RequirePositive = true;
            return out;
        }
    }
    if (IsSimpleProduct(a) && IsSimpleProduct(b)) {
        if (SameBaseSimple(a, b)) {
            bool hasF = false;
            uint8_t fR = 0U;
            uint8_t fC = 0U;
            bool hasC = false;
            uint8_t cR = 0U;
            uint8_t cC = 0U;
            if (MergeBounds(a, b, hasF, fR, fC, hasC, cR, cC)) {
                auto out = a;
                out.HasFloorUniform = hasF;
                out.FloorUniformRow = fR;
                out.FloorUniformComp = fC;
                out.HasCeilUniform = hasC;
                out.CeilUniformRow = cR;
                out.CeilUniformComp = cC;
                out.RequirePositive = a.RequirePositive || b.RequirePositive || hasF || hasC;
                return out;
            }
        }
        if (!a.HasFloorUniform && !a.HasCeilUniform && !b.HasFloorUniform && !b.HasCeilUniform) {
            return MakeMinOrMax(Kind::MaxOfTwo, a, b);
        }
        if (a.HasCeilUniform && !a.HasFloorUniform &&
            b.Kind == Kind::Uniform && !b.HasFloorUniform && !b.HasCeilUniform) {
            auto out = a;
            out.HasFloorUniform = true;
            out.FloorUniformRow = b.UniformRow;
            out.FloorUniformComp = b.UniformComp;
            out.RequirePositive = true;
            return out;
        }
        if (b.HasCeilUniform && !b.HasFloorUniform &&
            a.Kind == Kind::Uniform && !a.HasFloorUniform && !a.HasCeilUniform) {
            auto out = b;
            out.HasFloorUniform = true;
            out.FloorUniformRow = a.UniformRow;
            out.FloorUniformComp = a.UniformComp;
            out.RequirePositive = true;
            return out;
        }
    }
    if (a.Kind == Kind::MaxOfTwo && !a.HasFloorUniform &&
        IsSimpleProduct(b) && !b.HasFloorUniform) {
        bool hasF = false;
        uint8_t fR = 0U;
        uint8_t fC = 0U;
        bool hasC = false;
        uint8_t cR = 0U;
        uint8_t cC = 0U;
        if ((SameBaseSimple(b, ExtractTerm0(a)) || SameBaseSimple(b, ExtractTerm1(a))) &&
            MergeBounds(a, b, hasF, fR, fC, hasC, cR, cC)) {
            auto out = a;
            out.HasCeilUniform = hasC;
            out.CeilUniformRow = cR;
            out.CeilUniformComp = cC;
            out.RequirePositive = true;
            return out;
        }
    }
    if (b.Kind == Kind::MaxOfTwo && !b.HasFloorUniform &&
        IsSimpleProduct(a) && !a.HasFloorUniform) {
        bool hasF = false;
        uint8_t fR = 0U;
        uint8_t fC = 0U;
        bool hasC = false;
        uint8_t cR = 0U;
        uint8_t cC = 0U;
        if ((SameBaseSimple(a, ExtractTerm0(b)) || SameBaseSimple(a, ExtractTerm1(b))) &&
            MergeBounds(a, b, hasF, fR, fC, hasC, cR, cC)) {
            auto out = b;
            out.HasCeilUniform = hasC;
            out.CeilUniformRow = cR;
            out.CeilUniformComp = cC;
            out.RequirePositive = true;
            return out;
        }
    }
    return MakeUnknown(CombineUnknownWhy(a, b));
}

// Monotone, commutative, idempotent finite-height Meet operator for CFG joins.
// Guarantees that if Meet(a, b) proves opaque at draw time, BOTH a and b
// independently evaluate to >= 1.0 (finite, non-negative).
[[nodiscard]] constexpr PicaOutputComponentProvenance Meet(
    const PicaOutputComponentProvenance& a, const PicaOutputComponentProvenance& b) noexcept {
    if (a == b) {
        return a;
    }
    if (a.Kind == Kind::Unknown || b.Kind == Kind::Unknown) {
        return MakeUnknown(Why::Branch);
    }
    bool hasF = false;
    uint8_t fR = 0U;
    uint8_t fC = 0U;
    bool hasC = false;
    uint8_t cR = 0U;
    uint8_t cC = 0U;
    if (IsSimpleProduct(a) && IsSimpleProduct(b)) {
        if (!MergeBounds(a, b, hasF, fR, fC, hasC, cR, cC)) {
            return MakeUnknown(Why::Branch);
        }
        if (SameBaseSimple(a, b)) {
            auto out = a;
            out.HasFloorUniform = hasF;
            out.FloorUniformRow = fR;
            out.FloorUniformComp = fC;
            out.HasCeilUniform = hasC;
            out.CeilUniformRow = cR;
            out.CeilUniformComp = cC;
            out.RequirePositive = a.RequirePositive || b.RequirePositive || hasF || hasC;
            return out;
        }
        return MakeMinOrMax(Kind::MinOfTwo, a, b, hasF, fR, fC, hasC, cR, cC);
    }
    if (a.Kind == Kind::MinOfTwo && b.Kind == Kind::MinOfTwo) {
        if (SameBinaryTerms(a, b) && MergeBounds(a, b, hasF, fR, fC, hasC, cR, cC)) {
            auto out = a;
            out.HasFloorUniform = hasF;
            out.FloorUniformRow = fR;
            out.FloorUniformComp = fC;
            out.HasCeilUniform = hasC;
            out.CeilUniformRow = cR;
            out.CeilUniformComp = cC;
            out.RequirePositive = true;
            return out;
        }
        return MakeUnknown(Why::Branch);
    }
    if (a.Kind == Kind::MaxOfTwo && b.Kind == Kind::MaxOfTwo) {
        if (SameBinaryTerms(a, b) && MergeBounds(a, b, hasF, fR, fC, hasC, cR, cC)) {
            auto out = a;
            out.HasFloorUniform = hasF;
            out.FloorUniformRow = fR;
            out.FloorUniformComp = fC;
            out.HasCeilUniform = hasC;
            out.CeilUniformRow = cR;
            out.CeilUniformComp = cC;
            out.RequirePositive = true;
            return out;
        }
        return MakeUnknown(Why::Branch);
    }
    if (a.Kind == Kind::MinOfTwo && IsSimpleProduct(b)) {
        if ((SameBaseSimple(b, ExtractTerm0(a)) || SameBaseSimple(b, ExtractTerm1(a))) &&
            MergeBounds(a, b, hasF, fR, fC, hasC, cR, cC)) {
            auto out = a;
            out.HasFloorUniform = hasF;
            out.FloorUniformRow = fR;
            out.FloorUniformComp = fC;
            out.HasCeilUniform = hasC;
            out.CeilUniformRow = cR;
            out.CeilUniformComp = cC;
            out.RequirePositive = true;
            return out;
        }
        return MakeUnknown(Why::Branch);
    }
    if (b.Kind == Kind::MinOfTwo && IsSimpleProduct(a)) {
        if ((SameBaseSimple(a, ExtractTerm0(b)) || SameBaseSimple(a, ExtractTerm1(b))) &&
            MergeBounds(a, b, hasF, fR, fC, hasC, cR, cC)) {
            auto out = b;
            out.HasFloorUniform = hasF;
            out.FloorUniformRow = fR;
            out.FloorUniformComp = fC;
            out.HasCeilUniform = hasC;
            out.CeilUniformRow = cR;
            out.CeilUniformComp = cC;
            out.RequirePositive = true;
            return out;
        }
        return MakeUnknown(Why::Branch);
    }
    // Joining MaxOfTwo(x, uFloor) with x: min(max(x, uFloor), x) is >= 1.0
    // whenever x >= 1.0 (positive, finite) and uFloor is finite.
    const auto meetMaxWithSimple = [&](const PicaOutputComponentProvenance& mx,
                                       const PicaOutputComponentProvenance& sm) noexcept
        -> PicaOutputComponentProvenance {
        if (mx.HasFloorUniform) {
            return MakeUnknown(Why::Branch);
        }
        uint8_t floorR = 0U;
        uint8_t floorC = 0U;
        if (SameBaseSimple(sm, ExtractTerm0(mx)) && mx.Term1Kind == Kind::Uniform) {
            floorR = mx.Term1UniformRow;
            floorC = mx.Term1UniformComp;
        } else if (SameBaseSimple(sm, ExtractTerm1(mx)) && mx.Term0Kind == Kind::Uniform) {
            floorR = mx.UniformRow;
            floorC = mx.UniformComp;
        } else {
            return MakeUnknown(Why::Branch);
        }
        if (sm.HasFloorUniform && (sm.FloorUniformRow != floorR || sm.FloorUniformComp != floorC)) {
            return MakeUnknown(Why::Branch);
        }
        bool dummyF = false;
        uint8_t dummyFR = 0U;
        uint8_t dummyFC = 0U;
        if (!MergeBounds(mx, sm, dummyF, dummyFR, dummyFC, hasC, cR, cC)) {
            return MakeUnknown(Why::Branch);
        }
        auto out = sm;
        out.HasFloorUniform = true;
        out.FloorUniformRow = floorR;
        out.FloorUniformComp = floorC;
        out.HasCeilUniform = hasC;
        out.CeilUniformRow = cR;
        out.CeilUniformComp = cC;
        out.RequirePositive = true;
        return out;
    };
    if (a.Kind == Kind::MaxOfTwo && IsSimpleProduct(b)) {
        return meetMaxWithSimple(a, b);
    }
    if (b.Kind == Kind::MaxOfTwo && IsSimpleProduct(a)) {
        return meetMaxWithSimple(b, a);
    }
    return MakeUnknown(Why::Branch);
}

} // namespace AlphaProvOps

inline void AnalyzeStaticOutputProvenanceInsts(
    std::span<const DecodedInst> insts,
    FlatVariant::OutputProvenanceTable& outTable) {
    using Kind = PicaOutputComponentProvenanceKind;
    using Why = PicaOutputComponentUnknownWhy;

    for (auto& reg : outTable) {
        for (auto& lane : reg) {
            lane = AlphaProvOps::MakeUnknown(Why::Out);
        }
    }
    FlatVariant::OutputProvenanceTable tempTable{};
    for (auto& reg : tempTable) {
        for (auto& lane : reg) {
            lane = AlphaProvOps::MakeUnknown(Why::Op);
        }
    }

    const auto readLane = [&](const DecodedOperand& op,
                              unsigned lane) noexcept -> PicaOutputProvenanceValue {
        // Reject operand negation so a positive value cannot flip negative
        // and clamp to 0 inside Min/Max or UNORM conversion.
        if (op.Negate != 0U) {
            return AlphaProvOps::MakeUnknown(Why::Op);
        }
        const uint8_t sc = op.Swz[lane];
        if (op.Reg < 0x10U) {
            PicaOutputProvenanceValue p{};
            p.Kind = Kind::Input;
            p.InputReg = op.Reg;
            p.InputComp = sc;
            return p;
        }
        if (op.Reg < 0x20U) {
            return tempTable[op.Reg - 0x10U][sc];
        }
        if (op.AddrReg != 0U) {
            return AlphaProvOps::MakeUnknown(Why::Op);
        }
        const uint8_t row = static_cast<uint8_t>(op.Reg - 0x20U);
        if (row < 96U) {
            PicaOutputProvenanceValue p{};
            p.Kind = Kind::Uniform;
            p.UniformRow = row;
            p.UniformComp = sc;
            return p;
        }
        return AlphaProvOps::MakeUnknown(Why::Op);
    };

    const auto storeLane = [&](uint8_t dst, uint8_t mask,
                               const std::array<PicaOutputProvenanceValue, 4>& vals) noexcept {
        if (dst < 0x10U) {
            for (unsigned c = 0U; c < 4U; ++c) {
                if ((mask & (0x8U >> c)) != 0U) {
                    outTable[dst][c] = vals[c];
                }
            }
        } else if (dst < 0x20U) {
            for (unsigned c = 0U; c < 4U; ++c) {
                if ((mask & (0x8U >> c)) != 0U) {
                    tempTable[dst - 0x10U][c] = vals[c];
                }
            }
        }
    };

    const size_t n = insts.size();
    for (size_t idx = 0U; idx < n; ++idx) {
        const DecodedInst& inst = insts[idx];
        if (inst.Op == DecodedOp::End) {
            break;
        }
        if (inst.Op == DecodedOp::Nop || inst.Op == DecodedOp::Cmp ||
            inst.Op == DecodedOp::Mova) {
            continue;
        }
        // Inline pure conditional branch emitted by BuildOutputFlatSlice:
        // poison every output/temp lane written inside its body as Branch,
        // leaving untouched lanes (such as an unconditional o1.w) intact.
        if (inst.Op == DecodedOp::Ifc || inst.Op == DecodedOp::Jmpc) {
            const size_t bodyEnd = std::min<size_t>(n, idx + 1U + static_cast<size_t>(inst.Target));
            std::array<PicaOutputProvenanceValue, 4> poisoned;
            poisoned.fill(AlphaProvOps::MakeUnknown(Why::Branch));
            for (size_t j = idx + 1U; j < bodyEnd; ++j) {
                const DecodedInst& bi = insts[j];
                if (bi.Op <= DecodedOp::Nop && bi.Op != DecodedOp::Nop &&
                    bi.Op != DecodedOp::Cmp && bi.Op != DecodedOp::Mova) {
                    storeLane(bi.Dst, bi.WriteMask, poisoned);
                }
            }
            idx = bodyEnd - 1U;
            continue;
        }
        if (inst.Op > DecodedOp::Nop) {
            for (auto& reg : outTable) {
                for (auto& lane : reg) {
                    lane = AlphaProvOps::MakeUnknown(Why::Branch);
                }
            }
            break;
        }
        std::array<PicaOutputProvenanceValue, 4> computed;
        computed.fill(AlphaProvOps::MakeUnknown(Why::Op));
        if (inst.Op == DecodedOp::Mov || inst.Op == DecodedOp::MovFast) {
            for (unsigned c = 0U; c < 4U; ++c) {
                if ((inst.WriteMask & (0x8U >> c)) != 0U) {
                    computed[c] = readLane(inst.Src[0], c);
                }
            }
        } else if (inst.Op == DecodedOp::Mul) {
            for (unsigned c = 0U; c < 4U; ++c) {
                if ((inst.WriteMask & (0x8U >> c)) != 0U) {
                    computed[c] = AlphaProvOps::ApplyMul(readLane(inst.Src[0], c), readLane(inst.Src[1], c));
                }
            }
        } else if (inst.Op == DecodedOp::Add) {
            for (unsigned c = 0U; c < 4U; ++c) {
                if ((inst.WriteMask & (0x8U >> c)) != 0U) {
                    computed[c] = AlphaProvOps::ApplyAdd(readLane(inst.Src[0], c), readLane(inst.Src[1], c));
                }
            }
        } else if (inst.Op == DecodedOp::Min) {
            for (unsigned c = 0U; c < 4U; ++c) {
                if ((inst.WriteMask & (0x8U >> c)) != 0U) {
                    computed[c] = AlphaProvOps::ApplyMin(readLane(inst.Src[0], c), readLane(inst.Src[1], c));
                }
            }
        } else if (inst.Op == DecodedOp::Max) {
            for (unsigned c = 0U; c < 4U; ++c) {
                if ((inst.WriteMask & (0x8U >> c)) != 0U) {
                    computed[c] = AlphaProvOps::ApplyMax(readLane(inst.Src[0], c), readLane(inst.Src[1], c));
                }
            }
        }
        storeLane(inst.Dst, inst.WriteMask, computed);
    }
}

inline void BuildStaticOutputProvenance(FlatVariant& variant) {
    if (variant.StaticOutputProvenance == nullptr) {
        variant.StaticOutputProvenance =
            std::make_unique<FlatVariant::OutputProvenanceTable>();
    }
    AnalyzeStaticOutputProvenanceInsts(variant.Insts, *variant.StaticOutputProvenance);
    variant.StaticOutputProvenanceReady = true;
}

// 100% sound monotone worklist fixpoint CFG abstract interpreter for a single
// output component (targetOutReg, targetOutComp) over DecodedProgram.
// - Resolves IFU / CALLU / JMPU / CALL / END / BREAK exactly via boolMask.
// - Unrolls executed LOOPs exactly via intUniforms (or returns Unknown(Loop)
//   if a LOOP is reached without intUniforms).
// - Joins dynamic branches (IFC / CALLC / JMPC / BREAKC, including deep
//   multi-branch chains, scope-boundary branches, loop breaks, and backward
//   JMPC cycles) via the finite-height monotone Meet lattice with O(codeSize)
//   worklist convergence and zero exponential path-forking.
// - Recognizes 1-instruction software CMP + IFC/JMPC min/max clamps soundly.
[[nodiscard]] inline PicaOutputComponentProvenance AnalyzePrimaryColorAlphaCfg(
    const DecodedProgram& prog, uint32_t entryPoint, uint16_t boolMask,
    const std::array<std::array<uint8_t, 4>, 4>* intUniforms,
    uint8_t targetOutReg, uint8_t targetOutComp, bool& loopIntDependentOut,
    const std::array<std::array<float, 4>, 96>* floatUniforms = nullptr,
    bool* usedFloatGuardsOut = nullptr,
    bool* sawNonFiniteUniformCmpOut = nullptr) {
    using Kind = PicaOutputComponentProvenanceKind;
    using Why = PicaOutputComponentUnknownWhy;
    loopIntDependentOut = false;
    if (usedFloatGuardsOut != nullptr) {
        *usedFloatGuardsOut = false;
    }
    if (sawNonFiniteUniformCmpOut != nullptr) {
        *sawNonFiniteUniformCmpOut = false;
    }

    const auto wrapValue = [](const PicaOutputProvenanceValue& val) noexcept
        -> PicaOutputComponentProvenance {
        PicaOutputComponentProvenance out{};
        static_cast<PicaOutputProvenanceValue&>(out) = val;
        return out;
    };

    const DecodedInst* const base = prog.Insts.data();
    const uint32_t codeSize = static_cast<uint32_t>(prog.Insts.size());
    if (entryPoint >= codeSize || targetOutReg >= 16U || targetOutComp >= 4U) {
        return wrapValue(AlphaProvOps::MakeUnknown(Why::NoFlat));
    }

    bool sawNonFiniteUniformCmp = false;

    struct CmpPredicate {
        bool Valid = false;
        uint8_t OpX = 0U;
        uint8_t OpY = 0U;
        uint8_t LhsReg = 0U;
        uint8_t RhsReg = 0U;
        std::array<uint8_t, 2> LhsSwz{};
        std::array<uint8_t, 2> RhsSwz{};
        [[nodiscard]] constexpr bool operator==(const CmpPredicate&) const noexcept = default;
    };

    struct UniformCmpLane {
        bool Valid = false;
        uint8_t RowA = 0U;
        uint8_t CompA = 0U;
        uint8_t RowB = 0U;
        uint8_t CompB = 0U;
        uint8_t CmpOp = 0U;
        bool NegA = false;
        bool NegB = false;
        bool Value = false;
        [[nodiscard]] constexpr bool operator==(const UniformCmpLane&) const noexcept = default;
    };

    struct CfgState {
        std::array<std::array<PicaOutputProvenanceValue, 4>, 16> Temp{};
        PicaOutputProvenanceValue TargetOut{};
        int32_t ALValue = 0;
        bool ALKnown = true;
        uint8_t PrevALKnownMask = 0U;
        CmpPredicate LastCmp{};
        std::array<UniformCmpLane, 2> UniformCmp{};
        [[nodiscard]] constexpr bool operator==(const CfgState&) const noexcept = default;
    };

    const auto makeInitialState = [&]() noexcept -> CfgState {
        CfgState st{};
        for (auto& reg : st.Temp) {
            for (auto& lane : reg) {
                lane = AlphaProvOps::MakeUnknown(Why::Op);
            }
        }
        st.TargetOut = AlphaProvOps::MakeUnknown(Why::Out);
        st.ALValue = 0;
        st.ALKnown = true;
        st.PrevALKnownMask = 0U;
        st.LastCmp = {};
        st.UniformCmp = {};
        return st;
    };

    const auto meetState = [&](const CfgState& a, const CfgState& b) noexcept -> CfgState {
        CfgState out{};
        for (size_t r = 0U; r < 16U; ++r) {
            for (size_t c = 0U; c < 4U; ++c) {
                out.Temp[r][c] = AlphaProvOps::Meet(a.Temp[r][c], b.Temp[r][c]);
            }
        }
        out.TargetOut = AlphaProvOps::Meet(a.TargetOut, b.TargetOut);
        out.ALKnown = a.ALKnown && b.ALKnown && (a.ALValue == b.ALValue);
        out.ALValue = out.ALKnown ? a.ALValue : 0;
        out.PrevALKnownMask = static_cast<uint8_t>(a.PrevALKnownMask & b.PrevALKnownMask);
        out.LastCmp = (a.LastCmp.Valid && a.LastCmp == b.LastCmp) ? a.LastCmp : CmpPredicate{};
        for (size_t lane = 0U; lane < 2U; ++lane) {
            out.UniformCmp[lane] =
                (a.UniformCmp[lane].Valid && a.UniformCmp[lane] == b.UniformCmp[lane])
                    ? a.UniformCmp[lane]
                    : UniformCmpLane{};
        }
        return out;
    };

    const auto applyPureInst = [&](const DecodedInst& rawInst, CfgState& st) noexcept {
        if (rawInst.Op == DecodedOp::Nop || rawInst.Op == DecodedOp::Mova) {
            return;
        }
        if (rawInst.Op == DecodedOp::Cmp) {
            DecodedInst inst = rawInst;
            bool alResolved = true;
            for (unsigned s = 0U; s < 2U; ++s) {
                if (inst.Src[s].AddrReg == 3U && !st.ALKnown) {
                    alResolved = false;
                    break;
                }
            }
            if (alResolved) {
                alResolved = ResolveAlOperands(inst, st.ALValue);
            }
            if (alResolved && inst.Src[0].Negate == 0U && inst.Src[1].Negate == 0U &&
                inst.Src[0].AddrReg == 0U && inst.Src[1].AddrReg == 0U) {
                st.LastCmp = {
                    true,
                    inst.Dst,
                    inst.WriteMask,
                    inst.Src[0].Reg,
                    inst.Src[1].Reg,
                    {inst.Src[0].Swz[0], inst.Src[0].Swz[1]},
                    {inst.Src[1].Swz[0], inst.Src[1].Swz[1]},
                };
            } else {
                st.LastCmp = {};
            }
            st.UniformCmp = {};
            if (alResolved && floatUniforms != nullptr) {
                const auto resolveUniformOperand = [&](const DecodedOperand& op, unsigned lane,
                                                       uint8_t& rowOut, uint8_t& compOut,
                                                       bool& negOut) noexcept -> bool {
                    if (op.AddrReg != 0U) {
                        return false;
                    }
                    const uint8_t sc = op.Swz[lane];
                    if (op.Reg >= 0x20U) {
                        const uint8_t row = static_cast<uint8_t>(op.Reg - 0x20U);
                        if (row >= 96U) {
                            return false;
                        }
                        rowOut = row;
                        compOut = sc;
                        negOut = (op.Negate != 0U);
                        return true;
                    }
                    if (op.Reg >= 0x10U && op.Reg < 0x20U) {
                        const auto& tp = st.Temp[op.Reg - 0x10U][sc];
                        if (tp.Kind == Kind::Uniform && !tp.HasFloorUniform &&
                            !tp.HasCeilUniform && tp.UniformRow < 96U) {
                            rowOut = tp.UniformRow;
                            compOut = tp.UniformComp;
                            negOut = (op.Negate != 0U);
                            return true;
                        }
                    }
                    return false;
                };
                const uint8_t ops[2] = {inst.Dst, inst.WriteMask};
                for (unsigned lane = 0U; lane < 2U; ++lane) {
                    uint8_t rA = 0U, cA = 0U, rB = 0U, cB = 0U;
                    bool nA = false, nB = false;
                    if (!resolveUniformOperand(inst.Src[0], lane, rA, cA, nA) ||
                        !resolveUniformOperand(inst.Src[1], lane, rB, cB, nB)) {
                        continue;
                    }
                    float a = (*floatUniforms)[rA][cA];
                    float b = (*floatUniforms)[rB][cB];
                    if (nA) a = -a;
                    if (nB) b = -b;
                    if (!std::isfinite(a) || !std::isfinite(b)) {
                        sawNonFiniteUniformCmp = true;
                        continue;
                    }
                    st.UniformCmp[lane] = {
                        true,
                        rA,
                        cA,
                        rB,
                        cB,
                        static_cast<uint8_t>(ops[lane] & 7U),
                        nA,
                        nB,
                        EvalCompareOp(static_cast<uint8_t>(ops[lane] & 7U), a, b),
                    };
                }
            }
            return;
        }
        if (rawInst.WriteMask == 0U) {
            return;
        }
        // Invalidate LastCmp whenever a register referenced by the comparison is overwritten.
        if (st.LastCmp.Valid && rawInst.Dst >= 0x10U && rawInst.Dst < 0x20U &&
            (rawInst.Dst == st.LastCmp.LhsReg || rawInst.Dst == st.LastCmp.RhsReg)) {
            st.LastCmp = {};
        }
        // Fast skip for writes to unrelated output registers or unrelated output lanes.
        if (rawInst.Dst < 0x10U) {
            if (rawInst.Dst != targetOutReg ||
                (rawInst.WriteMask & (0x8U >> targetOutComp)) == 0U) {
                return;
            }
        }
        DecodedInst inst = rawInst;
        bool alResolved = true;
        const unsigned srcCount = DataOpSourceCount(inst.Op);
        for (unsigned s = 0U; s < srcCount; ++s) {
            if (inst.Src[s].AddrReg == 3U && !st.ALKnown) {
                alResolved = false;
                break;
            }
        }
        if (alResolved) {
            alResolved = ResolveAlOperands(inst, st.ALValue);
        }

        const auto readLane = [&](const DecodedOperand& op,
                                  unsigned lane) noexcept -> PicaOutputProvenanceValue {
            if (!alResolved || op.Negate != 0U) {
                return AlphaProvOps::MakeUnknown(Why::Op);
            }
            const uint8_t sc = op.Swz[lane];
            if (op.Reg < 0x10U) {
                PicaOutputProvenanceValue p{};
                p.Kind = Kind::Input;
                p.InputReg = op.Reg;
                p.InputComp = sc;
                return p;
            }
            if (op.Reg < 0x20U) {
                return st.Temp[op.Reg - 0x10U][sc];
            }
            if (op.AddrReg != 0U) {
                return AlphaProvOps::MakeUnknown(Why::Op);
            }
            const uint8_t row = static_cast<uint8_t>(op.Reg - 0x20U);
            if (row < 96U) {
                PicaOutputProvenanceValue p{};
                p.Kind = Kind::Uniform;
                p.UniformRow = row;
                p.UniformComp = sc;
                return p;
            }
            return AlphaProvOps::MakeUnknown(Why::Op);
        };

        std::array<PicaOutputProvenanceValue, 4> computed;
        computed.fill(AlphaProvOps::MakeUnknown(Why::Op));
        if (alResolved) {
            if (inst.Op == DecodedOp::Mov || inst.Op == DecodedOp::MovFast) {
                for (unsigned c = 0U; c < 4U; ++c) {
                    if ((inst.WriteMask & (0x8U >> c)) != 0U) {
                        computed[c] = readLane(inst.Src[0], c);
                    }
                }
            } else if (inst.Op == DecodedOp::Mul) {
                for (unsigned c = 0U; c < 4U; ++c) {
                    if ((inst.WriteMask & (0x8U >> c)) != 0U) {
                        computed[c] = AlphaProvOps::ApplyMul(readLane(inst.Src[0], c), readLane(inst.Src[1], c));
                    }
                }
            } else if (inst.Op == DecodedOp::Add) {
                for (unsigned c = 0U; c < 4U; ++c) {
                    if ((inst.WriteMask & (0x8U >> c)) != 0U) {
                        computed[c] = AlphaProvOps::ApplyAdd(readLane(inst.Src[0], c), readLane(inst.Src[1], c));
                    }
                }
            } else if (inst.Op == DecodedOp::Min) {
                for (unsigned c = 0U; c < 4U; ++c) {
                    if ((inst.WriteMask & (0x8U >> c)) != 0U) {
                        computed[c] = AlphaProvOps::ApplyMin(readLane(inst.Src[0], c), readLane(inst.Src[1], c));
                    }
                }
            } else if (inst.Op == DecodedOp::Max) {
                for (unsigned c = 0U; c < 4U; ++c) {
                    if ((inst.WriteMask & (0x8U >> c)) != 0U) {
                        computed[c] = AlphaProvOps::ApplyMax(readLane(inst.Src[0], c), readLane(inst.Src[1], c));
                    }
                }
            }
        }
        if (inst.Dst < 0x10U) {
            if (inst.Dst == targetOutReg && (inst.WriteMask & (0x8U >> targetOutComp)) != 0U) {
                st.TargetOut = computed[targetOutComp];
            }
        } else if (inst.Dst < 0x20U) {
            for (unsigned c = 0U; c < 4U; ++c) {
                if ((inst.WriteMask & (0x8U >> c)) != 0U) {
                    st.Temp[inst.Dst - 0x10U][c] = computed[c];
                }
            }
        }
    };

    const auto applyScopePops = [](uint32_t next, bool breakLoop, uint32_t& pc,
                                   RingStack<CallEntry, 4>& calls, RingStack<IfEntry, 8>& ifs,
                                   RingStack<LoopEntry, 4>& loops, uint8_t& activeScopes,
                                   CfgState& st) noexcept -> bool {
        if (breakLoop && (activeScopes & 4U) == 0U) {
            return false;
        }
        if (activeScopes != 0U) {
            if ((activeScopes & 1U) != 0U && calls.Top().EndAddress == next) {
                uint32_t callPc = next;
                for (unsigned popped = 0U; popped < 4U; ++popped) {
                    if (calls.Empty() || calls.Top().EndAddress != callPc) break;
                    if (popped < 3U) {
                        pc = calls.Top().ReturnAddress;
                        callPc = pc;
                    }
                    calls.Pop();
                }
                if (calls.Empty()) activeScopes &= ~1U;
            }
            if ((activeScopes & 2U) != 0U && ifs.Top().ElseAddress == next) {
                pc = ifs.Top().EndAddress;
                ifs.Pop();
                if (ifs.Empty()) activeScopes &= ~2U;
            }
            if ((activeScopes & 4U) != 0U && (loops.Top().EndAddress == next || breakLoop)) {
                auto& loop = loops.Top();
                if (st.ALKnown) {
                    st.ALValue += loop.Increment;
                }
                if (!breakLoop && loop.Remaining-- != 0U) {
                    pc = loop.EntryAddress;
                } else {
                    pc = loop.EndAddress;
                    const size_t poppedIdx = loops.Size() - 1U;
                    if (loops.Size() > 1U) {
                        const bool prevKnown = ((st.PrevALKnownMask >> poppedIdx) & 1U) != 0U;
                        st.ALValue = prevKnown ? loop.PreviousCounter : 0;
                        st.ALKnown = prevKnown;
                    }
                    st.PrevALKnownMask &= static_cast<uint8_t>(~(1U << poppedIdx));
                    loops.Pop();
                    if (loops.Empty()) activeScopes &= ~4U;
                }
            }
        }
        return true;
    };

    const auto hasScopePopAt = [](uint32_t next, const RingStack<CallEntry, 4>& calls,
                                  const RingStack<IfEntry, 8>& ifs,
                                  const RingStack<LoopEntry, 4>& loops,
                                  uint8_t activeScopes) noexcept -> bool {
        if (activeScopes == 0U) {
            return false;
        }
        if ((activeScopes & 1U) != 0U && calls.Top().EndAddress == next) {
            return true;
        }
        if ((activeScopes & 2U) != 0U && ifs.Top().ElseAddress == next) {
            return true;
        }
        if ((activeScopes & 4U) != 0U && loops.Top().EndAddress == next) {
            return true;
        }
        return false;
    };

    // Attempt to fold a 1-instruction software clamp:
    //   CMP r.c, LT/LE/GT/GE, u  ->  IFC/JMPC { MOV r.c, u }
    // into exact ApplyMax(r.c, u) or ApplyMin(r.c, u) when no enclosing scope
    // ends inside [pc + 1, pc + 2].
    const auto tryFoldSingleInstClamp = [&](uint32_t pc, const DecodedInst& branchInst,
                                            bool execWhenCondTrue,
                                            const RingStack<CallEntry, 4>& calls,
                                            const RingStack<IfEntry, 8>& ifs,
                                            const RingStack<LoopEntry, 4>& loops,
                                            uint8_t activeScopes, CfgState& st) noexcept -> bool {
        if (!st.LastCmp.Valid || pc + 2U > codeSize) {
            return false;
        }
        if (OuterScopeEndsInRange(calls, ifs, loops, activeScopes, pc + 1U, pc + 2U)) {
            return false;
        }
        const uint8_t condSel = branchInst.WriteMask & 3U;
        if (condSel != 2U && condSel != 3U) {
            return false;
        }
        const unsigned cmpLane = (condSel == 2U) ? 0U : 1U;
        const uint8_t rawCmpOp = (condSel == 2U) ? st.LastCmp.OpX : st.LastCmp.OpY;
        if (rawCmpOp < 2U || rawCmpOp > 5U) {
            return false;
        }
        const bool refBit = ((branchInst.WriteMask >> (condSel == 2U ? 2U : 3U)) & 1U) != 0U;
        const bool execWhenRawCmpTrue = execWhenCondTrue ? refBit : !refBit;

        const DecodedInst& body = base[pc + 1U];
        if ((body.Op != DecodedOp::Mov && body.Op != DecodedOp::MovFast) ||
            body.Dst < 0x10U || body.Dst >= 0x20U || body.WriteMask == 0U) {
            return false;
        }
        DecodedInst resolvedBody = body;
        if (resolvedBody.Src[0].AddrReg == 3U && !st.ALKnown) {
            return false;
        }
        if (!ResolveAlOperands(resolvedBody, st.ALValue)) {
            return false;
        }
        if (resolvedBody.Src[0].Negate != 0U || resolvedBody.Src[0].AddrReg != 0U ||
            resolvedBody.Src[0].Reg < 0x20U) {
            return false;
        }
        const uint8_t srcRow = static_cast<uint8_t>(resolvedBody.Src[0].Reg - 0x20U);
        if (srcRow >= 96U) {
            return false;
        }

        // Find whether one lane written by `body` matches the compared (temp, uniform) pair.
        int matchedComp = -1;
        bool swapped = false;
        const uint8_t lhsReg = st.LastCmp.LhsReg;
        const uint8_t lhsComp = st.LastCmp.LhsSwz[cmpLane];
        const uint8_t rhsReg = st.LastCmp.RhsReg;
        const uint8_t rhsComp = st.LastCmp.RhsSwz[cmpLane];
        for (unsigned c = 0U; c < 4U; ++c) {
            if ((resolvedBody.WriteMask & (0x8U >> c)) == 0U) {
                continue;
            }
            const uint8_t uComp = resolvedBody.Src[0].Swz[c];
            if (lhsReg == resolvedBody.Dst && lhsComp == c &&
                rhsReg == resolvedBody.Src[0].Reg && rhsComp == uComp) {
                matchedComp = static_cast<int>(c);
                swapped = false;
                break;
            }
            if (rhsReg == resolvedBody.Dst && rhsComp == c &&
                lhsReg == resolvedBody.Src[0].Reg && lhsComp == uComp) {
                matchedComp = static_cast<int>(c);
                swapped = true;
                break;
            }
        }
        if (matchedComp < 0) {
            return false;
        }

        // Normalize comparison to (dst <effOp> uniform) when `body` executes.
        uint8_t effOp = rawCmpOp;
        if (swapped) {
            switch (effOp) {
            case 2U: effOp = 4U; break; // u < d  <=> d > u
            case 3U: effOp = 5U; break; // u <= d <=> d >= u
            case 4U: effOp = 2U; break; // u > d  <=> d < u
            case 5U: effOp = 3U; break; // u >= d <=> d <= u
            default: return false;
            }
        }
        if (!execWhenRawCmpTrue) {
            switch (effOp) {
            case 2U: effOp = 5U; break; // !(d < u)  <=> d >= u
            case 3U: effOp = 4U; break; // !(d <= u) <=> d > u
            case 4U: effOp = 3U; break; // !(d > u)  <=> d <= u
            case 5U: effOp = 2U; break; // !(d >= u) <=> d < u
            default: return false;
            }
        }
        const bool isMaxClamp = (effOp == 2U || effOp == 3U);
        const unsigned tIdx = static_cast<unsigned>(resolvedBody.Dst - 0x10U);
        for (unsigned c = 0U; c < 4U; ++c) {
            if ((resolvedBody.WriteMask & (0x8U >> c)) == 0U) {
                continue;
            }
            PicaOutputProvenanceValue uProv{};
            uProv.Kind = Kind::Uniform;
            uProv.UniformRow = srcRow;
            uProv.UniformComp = resolvedBody.Src[0].Swz[c];
            if (static_cast<int>(c) == matchedComp) {
                st.Temp[tIdx][c] = isMaxClamp ? AlphaProvOps::ApplyMax(st.Temp[tIdx][c], uProv)
                                              : AlphaProvOps::ApplyMin(st.Temp[tIdx][c], uProv);
            } else {
                st.Temp[tIdx][c] = AlphaProvOps::Meet(st.Temp[tIdx][c], uProv);
            }
        }
        st.LastCmp = {};
        return true;
    };

    struct CfgNodeKey {
        uint32_t Pc = 0U;
        uint8_t CallCount = 0U;
        uint8_t IfCount = 0U;
        uint8_t LoopCount = 0U;
        std::array<CallEntry, 4> Calls{};
        std::array<IfEntry, 8> Ifs{};
        std::array<LoopEntry, 4> Loops{};
        [[nodiscard]] bool operator==(const CfgNodeKey&) const noexcept = default;
    };

    struct CfgNodeKeyHash {
        [[nodiscard]] size_t operator()(const CfgNodeKey& k) const noexcept {
            uint64_t h = static_cast<uint64_t>(k.Pc) * 0x9E3779B97F4A7C15ULL;
            auto mix = [&](uint64_t v) noexcept {
                h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
            };
            mix((static_cast<uint64_t>(k.CallCount) << 16U) |
                (static_cast<uint64_t>(k.IfCount) << 8U) |
                static_cast<uint64_t>(k.LoopCount));
            for (uint8_t i = 0U; i < k.CallCount; ++i) {
                mix((static_cast<uint64_t>(k.Calls[i].EndAddress) << 32U) | k.Calls[i].ReturnAddress);
            }
            for (uint8_t i = 0U; i < k.IfCount; ++i) {
                mix((static_cast<uint64_t>(k.Ifs[i].ElseAddress) << 32U) | k.Ifs[i].EndAddress);
            }
            for (uint8_t i = 0U; i < k.LoopCount; ++i) {
                mix((static_cast<uint64_t>(k.Loops[i].EntryAddress) << 32U) |
                    (static_cast<uint64_t>(k.Loops[i].EndAddress) << 16U) |
                    (static_cast<uint64_t>(k.Loops[i].Remaining) << 8U) |
                    static_cast<uint64_t>(k.Loops[i].PreviousCounter));
            }
            return static_cast<size_t>(h);
        }
    };

    const auto makeNodeKey = [](uint32_t pc, const RingStack<CallEntry, 4>& calls,
                                const RingStack<IfEntry, 8>& ifs,
                                const RingStack<LoopEntry, 4>& loops) noexcept -> CfgNodeKey {
        CfgNodeKey key{};
        key.Pc = pc;
        key.CallCount = static_cast<uint8_t>(calls.Size());
        key.IfCount = static_cast<uint8_t>(ifs.Size());
        key.LoopCount = static_cast<uint8_t>(loops.Size());
        for (size_t i = 0U; i < calls.Size(); ++i) key.Calls[i] = calls.At(i);
        for (size_t i = 0U; i < ifs.Size(); ++i) key.Ifs[i] = ifs.At(i);
        for (size_t i = 0U; i < loops.Size(); ++i) key.Loops[i] = loops.At(i);
        return key;
    };

    struct CfgNode {
        CfgNodeKey Key{};
        uint8_t ActiveScopes = 0U;
        CfgState State{};
        bool InQueue = false;
    };

    // Precompute CFG merge/entry points and direct writes to (targetOutReg, targetOutComp).
    std::vector<uint8_t> isMergePoint(codeSize, 0U);
    std::vector<uint8_t> writesTarget(codeSize, 0U);
    isMergePoint[entryPoint] = 1U;
    for (uint32_t i = 0U; i < codeSize; ++i) {
        const DecodedInst& di = base[i];
        if (di.Op <= DecodedOp::Nop) {
            if (di.Op != DecodedOp::Nop && di.Op != DecodedOp::Cmp &&
                di.Op != DecodedOp::Mova && di.Dst == targetOutReg &&
                (di.WriteMask & (0x8U >> targetOutComp)) != 0U) {
                writesTarget[i] = 1U;
            }
        } else {
            if (i + 1U < codeSize) isMergePoint[i + 1U] = 1U;
            if (di.Target < codeSize) isMergePoint[di.Target] = 1U;
            if (di.EndOrCount < codeSize) isMergePoint[di.EndOrCount] = 1U;
        }
    }

    // Sound dead-suffix check for a CALL body [startPc, callEnd): returns true
    // iff no instruction reachable inside [startPc, callEnd) (transitively
    // through nested forward CALLs) writes (targetOutReg, targetOutComp), and
    // all control flow stays acyclic and bounded inside the range.
    const auto canFastForwardCallSuffix =
        [&](uint32_t startPc, const RingStack<CallEntry, 4>& calls,
            const RingStack<IfEntry, 8>& ifs, const RingStack<LoopEntry, 4>& loops,
            bool& mayEndOut) -> bool {
        mayEndOut = false;
        if (calls.Empty()) {
            return false;
        }
        const uint32_t callEnd = calls.Top().EndAddress;
        if (startPc >= callEnd || callEnd > codeSize) {
            return false;
        }
        for (size_t i = 0U; i + 1U < calls.Size(); ++i) {
            if (calls.At(i).EndAddress > startPc && calls.At(i).EndAddress < callEnd) {
                return false;
            }
        }
        for (size_t i = 0U; i < ifs.Size(); ++i) {
            const auto& e = ifs.At(i);
            if ((e.ElseAddress >= startPc && e.ElseAddress <= callEnd) ||
                (e.EndAddress >= startPc && e.EndAddress <= callEnd)) {
                return false;
            }
        }
        for (size_t i = 0U; i < loops.Size(); ++i) {
            const auto& e = loops.At(i);
            if ((e.EntryAddress >= startPc && e.EntryAddress <= callEnd) ||
                (e.EndAddress >= startPc && e.EndAddress <= callEnd)) {
                return false;
            }
        }
        uint32_t visits = 0U;
        constexpr uint32_t kMaxSuffixVisits = 1024U;
        auto checkRange = [&](auto&& self, uint32_t rStart, uint32_t rStop,
                              uint32_t depth) -> bool {
            if (rStart >= rStop || rStop > codeSize || depth > 4U) {
                return false;
            }
            std::vector<uint8_t> seen(rStop - rStart, 0U);
            std::vector<uint32_t> stack;
            stack.reserve(16U);
            stack.push_back(rStart);
            seen[0U] = 1U;
            const auto pushPc = [&](uint32_t target) -> bool {
                if (target == rStop) {
                    return true;
                }
                if (target < rStart || target > rStop) {
                    return false;
                }
                if (seen[target - rStart] == 0U) {
                    seen[target - rStart] = 1U;
                    stack.push_back(target);
                }
                return true;
            };
            while (!stack.empty()) {
                if (++visits > kMaxSuffixVisits) {
                    return false;
                }
                const uint32_t cur = stack.back();
                stack.pop_back();
                if (writesTarget[cur] != 0U) {
                    return false;
                }
                const DecodedInst& di = base[cur];
                if (di.Op == DecodedOp::End) {
                    mayEndOut = true;
                    continue;
                }
                if (di.Op <= DecodedOp::Nop) {
                    if (!pushPc(cur + 1U)) return false;
                    continue;
                }
                switch (di.Op) {
                case DecodedOp::Call:
                case DecodedOp::Callu:
                case DecodedOp::Callc:
                    if (!self(self, di.Target, di.EndOrCount, depth + 1U)) {
                        return false;
                    }
                    if (!pushPc(cur + 1U)) return false;
                    break;
                case DecodedOp::Ifu:
                case DecodedOp::Ifc:
                    if (di.Target <= cur || di.Target > rStop ||
                        di.EndOrCount < di.Target || di.EndOrCount > rStop) {
                        return false;
                    }
                    if (!pushPc(cur + 1U) || !pushPc(di.Target) || !pushPc(di.EndOrCount)) {
                        return false;
                    }
                    break;
                case DecodedOp::Jmpu:
                case DecodedOp::Jmpc:
                    if (di.Target <= cur || di.Target > rStop) {
                        return false;
                    }
                    if (!pushPc(cur + 1U) || !pushPc(di.Target)) {
                        return false;
                    }
                    break;
                default:
                    return false;
                }
            }
            return true;
        };
        return checkRange(checkRange, startPc, callEnd, 0U);
    };

    std::array<PicaOutputGuard, kPicaOutputMaxGuards> guards{};
    uint8_t guardCount = 0U;
    const auto tryResolveUniformGuardBranch =
        [&](uint8_t condPacked, const std::array<UniformCmpLane, 2>& cmp,
            bool& takenOut) noexcept -> bool {
        if (floatUniforms == nullptr) {
            return false;
        }
        const uint8_t condSel = condPacked & 3U;
        std::array<uint8_t, 2> lanes{};
        uint8_t laneCount = 0U;
        if (condSel == 2U) {
            lanes[laneCount++] = 0U;
        } else if (condSel == 3U) {
            lanes[laneCount++] = 1U;
        } else {
            lanes[laneCount++] = 0U;
            lanes[laneCount++] = 1U;
        }
        std::array<PicaOutputGuard, 2> pending{};
        uint8_t pendingCount = 0U;
        for (uint8_t li = 0U; li < laneCount; ++li) {
            const auto& cl = cmp[lanes[li]];
            if (!cl.Valid) {
                return false;
            }
            PicaOutputGuard g{};
            g.RowA = cl.RowA;
            g.CompA = cl.CompA;
            g.RowB = cl.RowB;
            g.CompB = cl.CompB;
            g.CmpOp = cl.CmpOp;
            g.Flags = static_cast<uint8_t>((cl.NegA ? 1U : 0U) | (cl.NegB ? 2U : 0U) |
                                           (cl.Value ? 4U : 0U));
            bool dup = false;
            for (uint8_t gi = 0U; gi < guardCount; ++gi) {
                if (guards[gi] == g) {
                    dup = true;
                    break;
                }
                if (guards[gi].RowA == g.RowA && guards[gi].CompA == g.CompA &&
                    guards[gi].RowB == g.RowB && guards[gi].CompB == g.CompB &&
                    guards[gi].CmpOp == g.CmpOp &&
                    ((guards[gi].Flags & 3U) == (g.Flags & 3U))) {
                    return false;
                }
            }
            for (uint8_t pi = 0U; pi < pendingCount && !dup; ++pi) {
                if (pending[pi] == g) {
                    dup = true;
                }
            }
            if (!dup) {
                pending[pendingCount++] = g;
            }
        }
        if (static_cast<unsigned>(guardCount) + pendingCount > kPicaOutputMaxGuards) {
            return false;
        }
        for (uint8_t pi = 0U; pi < pendingCount; ++pi) {
            guards[guardCount++] = pending[pi];
        }
        takenOut = EvalCondition(condPacked, {cmp[0].Value, cmp[1].Value});
        return true;
    };

    constexpr size_t kMaxCfgNodes = 512U;
    constexpr uint32_t kMaxCfgSteps = 8192U;

    std::vector<CfgNode> nodes;
    nodes.reserve(64U);
    std::unordered_map<CfgNodeKey, uint32_t, CfgNodeKeyHash> nodeIndex;
    nodeIndex.reserve(64U);
    std::deque<uint32_t> worklist;

    bool hasExit = false;
    PicaOutputProvenanceValue exitProv{};
    bool executedLoop = false;
    bool hitUnunrolledLoop = false;
    bool hitDynamicBranch = false;
    bool bailed = false;
    Why bailWhy = Why::None;
    uint32_t stepsUsed = 0U;

    const auto noteBailout = [&](Why why) noexcept {
        if (!bailed) {
            bailed = true;
            bailWhy = why;
        } else if (why == Why::Loop) {
            bailWhy = Why::Loop;
        }
    };

    const auto recordExit = [&](const PicaOutputProvenanceValue& prov) noexcept {
        if (!hasExit) {
            hasExit = true;
            exitProv = prov;
        } else {
            exitProv = AlphaProvOps::Meet(exitProv, prov);
        }
    };

    const auto enqueueState = [&](uint32_t targetPc, const RingStack<CallEntry, 4>& calls,
                                  const RingStack<IfEntry, 8>& ifs,
                                  const RingStack<LoopEntry, 4>& loops,
                                  uint8_t activeScopes, const CfgState& st) {
        if (bailed) {
            return;
        }
        if (targetPc >= codeSize) {
            noteBailout(Why::NoFlat);
            return;
        }
        const CfgNodeKey key = makeNodeKey(targetPc, calls, ifs, loops);
        const auto it = nodeIndex.find(key);
        if (it == nodeIndex.end()) {
            if (nodes.size() >= kMaxCfgNodes) {
                noteBailout(hitDynamicBranch ? Why::Branch : Why::NoFlat);
                return;
            }
            const uint32_t idx = static_cast<uint32_t>(nodes.size());
            nodes.push_back({key, activeScopes, st, true});
            nodeIndex.emplace(key, idx);
            worklist.push_back(idx);
            return;
        }
        CfgNode& existing = nodes[it->second];
        const CfgState joined = meetState(existing.State, st);
        if (!(joined == existing.State)) {
            existing.State = joined;
            if (!existing.InQueue) {
                existing.InQueue = true;
                worklist.push_back(it->second);
            }
        }
    };

    const auto enqueueAfterScopePops = [&](uint32_t nextAfterInst, bool breakLoop, uint32_t targetPc,
                                           RingStack<CallEntry, 4> calls, RingStack<IfEntry, 8> ifs,
                                           RingStack<LoopEntry, 4> loops, uint8_t activeScopes,
                                           CfgState st) {
        if (bailed) {
            return;
        }
        if (!applyScopePops(nextAfterInst, breakLoop, targetPc, calls, ifs, loops, activeScopes, st)) {
            noteBailout(Why::NoFlat);
            return;
        }
        enqueueState(targetPc, calls, ifs, loops, activeScopes, st);
    };

    {
        RingStack<CallEntry, 4> initCalls;
        RingStack<IfEntry, 8> initIfs;
        RingStack<LoopEntry, 4> initLoops;
        enqueueState(entryPoint, initCalls, initIfs, initLoops, uint8_t{0U}, makeInitialState());
    }

    while (!worklist.empty() && !bailed) {
        const uint32_t nodeIdx = worklist.front();
        worklist.pop_front();
        nodes[nodeIdx].InQueue = false;

        uint32_t pc = nodes[nodeIdx].Key.Pc;
        uint8_t activeScopes = nodes[nodeIdx].ActiveScopes;
        CfgState st = nodes[nodeIdx].State;
        RingStack<CallEntry, 4> calls;
        for (uint8_t i = 0U; i < nodes[nodeIdx].Key.CallCount; ++i) {
            calls.Push(nodes[nodeIdx].Key.Calls[i]);
        }
        RingStack<IfEntry, 8> ifs;
        for (uint8_t i = 0U; i < nodes[nodeIdx].Key.IfCount; ++i) {
            ifs.Push(nodes[nodeIdx].Key.Ifs[i]);
        }
        RingStack<LoopEntry, 4> loops;
        for (uint8_t i = 0U; i < nodes[nodeIdx].Key.LoopCount; ++i) {
            loops.Push(nodes[nodeIdx].Key.Loops[i]);
        }

        for (;;) {
            if (pc >= codeSize) {
                noteBailout(Why::NoFlat);
                break;
            }
            if (++stepsUsed > kMaxCfgSteps) {
                noteBailout(hitDynamicBranch ? Why::Branch : Why::NoFlat);
                break;
            }
            const DecodedInst& inst = base[pc];
            const uint32_t next = pc + 1U;
            if (inst.Op == DecodedOp::End) {
                recordExit(st.TargetOut);
                break;
            }
            if (inst.Op <= DecodedOp::Nop) {
                const bool wroteTarget = (writesTarget[pc] != 0U);
                applyPureInst(inst, st);
                if (hasScopePopAt(next, calls, ifs, loops, activeScopes)) {
                    enqueueAfterScopePops(next, false, next, calls, ifs, loops, activeScopes, st);
                    break;
                }
                if (wroteTarget && st.TargetOut.Kind != Kind::Unknown && !calls.Empty()) {
                    bool suffixMayEnd = false;
                    if (canFastForwardCallSuffix(next, calls, ifs, loops, suffixMayEnd)) {
                        if (suffixMayEnd) {
                            recordExit(st.TargetOut);
                        }
                        for (auto& reg : st.Temp) {
                            for (auto& lane : reg) {
                                lane = AlphaProvOps::MakeUnknown(Why::Op);
                            }
                        }
                        st.ALKnown = false;
                        st.ALValue = 0;
                        st.LastCmp = {};
                        st.UniformCmp = {};
                        const uint32_t callEnd = calls.Top().EndAddress;
                        enqueueAfterScopePops(callEnd, false, callEnd, calls, ifs, loops,
                                              activeScopes, st);
                        break;
                    }
                }
                pc = next;
                if (pc >= codeSize || isMergePoint[pc] != 0U) {
                    enqueueState(pc, calls, ifs, loops, activeScopes, st);
                    break;
                }
                continue;
            }

            switch (inst.Op) {
            case DecodedOp::Break:
                if ((activeScopes & 4U) == 0U) {
                    noteBailout(Why::NoFlat);
                    break;
                }
                enqueueAfterScopePops(next, true, next, calls, ifs, loops, activeScopes, st);
                break;
            case DecodedOp::Call:
                calls.Push({inst.EndOrCount, next});
                activeScopes |= 1U;
                enqueueAfterScopePops(next, false, inst.Target, calls, ifs, loops, activeScopes, st);
                break;
            case DecodedOp::Callu: {
                uint32_t target = next;
                if (((boolMask >> inst.UniformId) & 1U) != 0U) {
                    calls.Push({inst.EndOrCount, next});
                    activeScopes |= 1U;
                    target = inst.Target;
                }
                enqueueAfterScopePops(next, false, target, calls, ifs, loops, activeScopes, st);
                break;
            }
            case DecodedOp::Ifu: {
                uint32_t target = next;
                if (((boolMask >> inst.UniformId) & 1U) != 0U) {
                    ifs.Push({inst.Target, inst.EndOrCount});
                    activeScopes |= 2U;
                } else {
                    target = inst.Target;
                }
                enqueueAfterScopePops(next, false, target, calls, ifs, loops, activeScopes, st);
                break;
            }
            case DecodedOp::Loop: {
                executedLoop = true;
                if (intUniforms == nullptr) {
                    hitUnunrolledLoop = true;
                    noteBailout(Why::Loop);
                    break;
                }
                const auto& parameters = (*intUniforms)[inst.UniformId];
                const bool prevKnown = st.ALKnown;
                const uint8_t prevCounter = static_cast<uint8_t>(prevKnown ? st.ALValue : 0);
                if (loops.Size() == 4U) {
                    st.PrevALKnownMask = static_cast<uint8_t>((st.PrevALKnownMask >> 1U) & 0x7U);
                }
                loops.Push({next, inst.EndOrCount, parameters[0], parameters[2], prevCounter});
                const size_t topIdx = loops.Size() - 1U;
                if (prevKnown) {
                    st.PrevALKnownMask |= static_cast<uint8_t>(1U << topIdx);
                } else {
                    st.PrevALKnownMask &= static_cast<uint8_t>(~(1U << topIdx));
                }
                activeScopes |= 4U;
                st.ALValue = parameters[1];
                st.ALKnown = true;
                enqueueAfterScopePops(next, false, next, calls, ifs, loops, activeScopes, st);
                break;
            }
            case DecodedOp::Jmpu: {
                uint32_t target = next;
                if ((((boolMask >> inst.UniformId) & 1U) != 0U) == (inst.WriteMask != 0U)) {
                    target = inst.Target;
                }
                enqueueAfterScopePops(next, false, target, calls, ifs, loops, activeScopes, st);
                break;
            }
            case DecodedOp::Ifc: {
                bool guardTaken = false;
                if (tryResolveUniformGuardBranch(inst.WriteMask, st.UniformCmp, guardTaken)) {
                    if (guardTaken) {
                        auto ifsTrue = ifs;
                        ifsTrue.Push({inst.Target, inst.EndOrCount});
                        enqueueAfterScopePops(next, false, next, calls, ifsTrue, loops,
                                              static_cast<uint8_t>(activeScopes | 2U), st);
                    } else {
                        enqueueAfterScopePops(next, false, inst.Target, calls, ifs, loops,
                                              activeScopes, st);
                    }
                    break;
                }
                hitDynamicBranch = true;
                if (inst.Target == pc + 2U && inst.EndOrCount == inst.Target &&
                    tryFoldSingleInstClamp(pc, inst, /*execWhenCondTrue=*/true,
                                           calls, ifs, loops, activeScopes, st)) {
                    enqueueState(pc + 2U, calls, ifs, loops, activeScopes, st);
                    break;
                }
                auto ifsTrue = ifs;
                ifsTrue.Push({inst.Target, inst.EndOrCount});
                enqueueAfterScopePops(next, false, next, calls, ifsTrue, loops,
                                      static_cast<uint8_t>(activeScopes | 2U), st);
                enqueueAfterScopePops(next, false, inst.Target, calls, ifs, loops, activeScopes, st);
                break;
            }
            case DecodedOp::Callc: {
                bool guardTaken = false;
                if (tryResolveUniformGuardBranch(inst.WriteMask, st.UniformCmp, guardTaken)) {
                    if (guardTaken) {
                        auto callsTaken = calls;
                        callsTaken.Push({inst.EndOrCount, next});
                        enqueueAfterScopePops(next, false, inst.Target, callsTaken, ifs, loops,
                                              static_cast<uint8_t>(activeScopes | 1U), st);
                    } else {
                        enqueueAfterScopePops(next, false, next, calls, ifs, loops,
                                              activeScopes, st);
                    }
                    break;
                }
                hitDynamicBranch = true;
                auto callsTaken = calls;
                callsTaken.Push({inst.EndOrCount, next});
                enqueueAfterScopePops(next, false, inst.Target, callsTaken, ifs, loops,
                                      static_cast<uint8_t>(activeScopes | 1U), st);
                enqueueAfterScopePops(next, false, next, calls, ifs, loops, activeScopes, st);
                break;
            }
            case DecodedOp::Jmpc: {
                bool guardTaken = false;
                if (tryResolveUniformGuardBranch(inst.WriteMask, st.UniformCmp, guardTaken)) {
                    enqueueAfterScopePops(next, false, guardTaken ? inst.Target : next,
                                          calls, ifs, loops, activeScopes, st);
                    break;
                }
                hitDynamicBranch = true;
                if (inst.Target == pc + 2U &&
                    tryFoldSingleInstClamp(pc, inst, /*execWhenCondTrue=*/false,
                                           calls, ifs, loops, activeScopes, st)) {
                    enqueueState(pc + 2U, calls, ifs, loops, activeScopes, st);
                    break;
                }
                enqueueAfterScopePops(next, false, inst.Target, calls, ifs, loops, activeScopes, st);
                enqueueAfterScopePops(next, false, next, calls, ifs, loops, activeScopes, st);
                break;
            }
            case DecodedOp::Breakc: {
                if ((activeScopes & 4U) == 0U) {
                    noteBailout(Why::NoFlat);
                    break;
                }
                bool guardTaken = false;
                if (tryResolveUniformGuardBranch(inst.WriteMask, st.UniformCmp, guardTaken)) {
                    enqueueAfterScopePops(next, guardTaken, next, calls, ifs, loops,
                                          activeScopes, st);
                    break;
                }
                hitDynamicBranch = true;
                enqueueAfterScopePops(next, true, next, calls, ifs, loops, activeScopes, st);
                enqueueAfterScopePops(next, false, next, calls, ifs, loops, activeScopes, st);
                break;
            }
            default:
                noteBailout(Why::NoFlat);
                break;
            }
            break;
        }
    }

    loopIntDependentOut = executedLoop || hitUnunrolledLoop;
    if (usedFloatGuardsOut != nullptr) {
        *usedFloatGuardsOut = (guardCount > 0U);
    }
    if (sawNonFiniteUniformCmpOut != nullptr) {
        *sawNonFiniteUniformCmpOut = sawNonFiniteUniformCmp;
    }
    const auto attachGuards = [&](const PicaOutputProvenanceValue& val) noexcept {
        PicaOutputComponentProvenance p = wrapValue(val);
        p.GuardCount = guardCount;
        p.Guards = guards;
        return p;
    };
    if (!bailed && hasExit) {
        return attachGuards(exitProv);
    }
    if (hitUnunrolledLoop || bailWhy == Why::Loop) {
        return attachGuards(AlphaProvOps::MakeUnknown(Why::Loop));
    }
    if (hitDynamicBranch || bailWhy == Why::Branch) {
        return attachGuards(AlphaProvOps::MakeUnknown(Why::Branch));
    }
    return attachGuards(AlphaProvOps::MakeUnknown(Why::NoFlat));
}

template <bool TrackComponents>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline bool EvaluateWithTaintStraightLineImpl(const PicaVertexProgramCpuInput& input, const DecodedProgram& prog,
                                              const FlatVariant& variant, const std::array<Vector, 16>& inputs,
                                              PicaVertexProgramCpuResult& result) noexcept {
    using Bits = std::conditional_t<TrackComponents, CompRows, Rows>;
    using BitVec = std::array<Bits, 4>;
    PicaVertexProgramCpuTaint& outTaint = *input.Taint;
    outTaint = {};
    std::array<BitVec, 16> tempRows;
    for (uint8_t t = 0; t < prog.TempInitCount; ++t) tempRows[t] = {};
    std::array<BitVec, 16> outCompRows{};
    std::array<RowVector, 16> outCtrlRows{};
    std::array<Bits, 3> addrRows{};
    Bits discreteBits{};
    Bits movaDiscreteBits{};
    Bits readBits{};

    FastContext<true> ctx(inputs, *input.FloatUniforms, *input.IntegerUniforms, *input.BooleanUniforms,
                          result.Outputs, variant.TempZeroMask);

    const auto sourceRows = [&](const DecodedOperand& op) noexcept -> BitVec {
        if (op.Reg < 0x10U) return {};
        if (op.Reg < 0x20U) {
            const BitVec& tr = tempRows[op.Reg - 0x10U];
            return {tr[op.Swz[0]], tr[op.Swz[1]], tr[op.Swz[2]], tr[op.Swz[3]]};
        }
        Bits baseRows = op.AddrReg != 0U ? addrRows[op.AddrReg - 1U] : Bits{};
        int32_t index = static_cast<int32_t>(op.Reg - 0x20U);
        if (op.AddrReg != 0U) {
            int32_t offset = ctx.Address[op.AddrReg - 1U];
            if (offset < -128 || offset > 127) offset = 0;
            index = (index + offset) & 0x7F;
            if (index < 96) {
                outTaint.IndexedRead[static_cast<size_t>(index) >> 6U] |=
                    uint64_t{1} << (static_cast<size_t>(index) & 63U);
            }
        }
        if constexpr (TrackComponents) {
            BitVec out{baseRows, baseRows, baseRows, baseRows};
            if (index < 96) {
                for (unsigned c = 0U; c < 4U; ++c) {
                    const size_t bitIdx = static_cast<size_t>(index) * 4U + (op.Swz[c] & 3U);
                    out[c][bitIdx >> 6U] |= uint64_t{1} << (bitIdx & 63U);
                }
            }
            return out;
        } else {
            if (index < 96) {
                baseRows[static_cast<size_t>(index) >> 6U] |= uint64_t{1} << (static_cast<size_t>(index) & 63U);
            }
            return {baseRows, baseRows, baseRows, baseRows};
        }
    };

    const auto storeRows = [&](uint8_t dst, uint8_t mask, const BitVec& rows) noexcept {
        BitVec& destination = [&]() -> BitVec& {
            if (dst < 0x10U) {
                if constexpr (TrackComponents) {
                    return outCompRows[dst];
                } else {
                    return outTaint.Outputs[dst];
                }
            }
            return tempRows[(dst - 0x10U) & 0xFU];
        }();
        for (unsigned c = 0; c < 4U; ++c) {
            if ((mask & (0x8U >> c)) == 0U) continue;
            destination[c] = rows[c];
            readBits = Union(readBits, rows[c]);
        }
    };

    bool completed = false;
    for (const DecodedInst& inst : variant.Insts) {
        if (inst.Op == DecodedOp::End) {
            completed = true;
            break;
        }
        if (inst.Op == DecodedOp::Mova) {
            const BitVec ra = sourceRows(inst.Src[0]);
            (void)ctx.ExecDataOp(inst);
            for (unsigned i = 0; i < 2U; ++i) {
                if ((inst.WriteMask & (0x8U >> i)) == 0U) continue;
                addrRows[i] = ra[i];
                discreteBits = Union(discreteBits, addrRows[i]);
                movaDiscreteBits = Union(movaDiscreteBits, addrRows[i]);
                readBits = Union(readBits, ra[i]);
            }
        } else if (inst.Op == DecodedOp::Cmp) {
            (void)ctx.ExecDataOp(inst);
            const BitVec ra = sourceRows(inst.Src[0]);
            const BitVec rb = sourceRows(inst.Src[1]);
            for (unsigned i = 0; i < 2U; ++i) {
                readBits = Union(readBits, Union(ra[i], rb[i]));
            }
        } else if (inst.Op == DecodedOp::Mad) {
            (void)ctx.ExecDataOp(inst);
            const BitVec ra = sourceRows(inst.Src[0]);
            const BitVec rb = sourceRows(inst.Src[1]);
            const BitVec rc = sourceRows(inst.Src[2]);
            BitVec rows{};
            for (unsigned i = 0; i < 4U; ++i) rows[i] = Union(Union(ra[i], rb[i]), rc[i]);
            storeRows(inst.Dst, inst.WriteMask, rows);
        } else if (inst.Op != DecodedOp::Nop) {
            if (!ctx.ExecDataOp(inst)) break;
            const BitVec ra = sourceRows(inst.Src[0]);
            BitVec rows{};
            const auto mergeAll = [&](unsigned countA, bool withB, unsigned countB) {
                Bits merged{};
                for (unsigned i = 0; i < countA; ++i) merged = Union(merged, ra[i]);
                if (withB) {
                    const BitVec rb = sourceRows(inst.Src[1]);
                    for (unsigned i = 0; i < countB; ++i) merged = Union(merged, rb[i]);
                }
                rows.fill(merged);
            };
            switch (inst.Op) {
            case DecodedOp::Dp3: mergeAll(3U, true, 3U); break;
            case DecodedOp::Dp4: mergeAll(4U, true, 4U); break;
            case DecodedOp::Dph: mergeAll(3U, true, 4U); break;
            case DecodedOp::Dst: {
                const BitVec rb = sourceRows(inst.Src[1]);
                rows = {Bits{}, Union(ra[1], rb[1]), ra[2], rb[3]};
                break;
            }
            case DecodedOp::Ex2:
            case DecodedOp::Lg2:
            case DecodedOp::Rcp:
            case DecodedOp::Rsq:
                mergeAll(1U, false, 0U);
                break;
            case DecodedOp::Mov:
            case DecodedOp::MovFast:
            case DecodedOp::Flr:
                rows = ra;
                break;
            default: {
                const BitVec rb = sourceRows(inst.Src[1]);
                for (unsigned i = 0; i < 4U; ++i) rows[i] = Union(ra[i], rb[i]);
                break;
            }
            }
            storeRows(inst.Dst, inst.WriteMask, rows);
        }
    }

    if constexpr (TrackComponents) {
        outTaint.Discrete = CollapseCompRows(discreteBits);
        outTaint.MovaDiscrete = CollapseCompRows(movaDiscreteBits);
        outTaint.Read = CollapseCompRows(readBits);
        CompRows posComp{};
        CompRows colorComp{};
        CompRows nonColorComp{};
        for (unsigned reg = 0U; reg < 16U; ++reg) {
            for (unsigned c = 0U; c < 4U; ++c) {
                const CompRows& cell = outCompRows[reg][c];
                const bool hasData = NonZeroCompRows(cell);
                const Rows& ctrl = outCtrlRows[reg][c];
                const bool hasCtrl = (ctrl[0] | ctrl[1]) != 0ULL;
                if (!hasData && !hasCtrl) continue;
                outTaint.Outputs[reg][c] = hasData ? Union(CollapseCompRows(cell), ctrl) : ctrl;
                if (!hasData) continue;
                const uint64_t bit = uint64_t{1} << (reg * 4U + c);
                if ((input.PositionOutputComponentMask & bit) != 0ULL) {
                    posComp = Union(posComp, cell);
                }
                if ((input.ColorOutputComponentMask & bit) != 0ULL) {
                    colorComp = Union(colorComp, cell);
                } else if ((input.NonColorOutputComponentMask & bit) != 0ULL) {
                    nonColorComp = Union(nonColorComp, cell);
                }
            }
        }
        UnpackCompRowsMasks(movaDiscreteBits, outTaint.DiscreteComponents);
        UnpackCompRowsMasks(posComp, outTaint.PositionComponents);
        UnpackCompRowsMasks(colorComp, outTaint.ColorComponents);
        UnpackCompRowsMasks(nonColorComp, outTaint.NonColorComponents);
        outTaint.ComponentMasksKnown = true;
    } else {
        outTaint.Discrete = discreteBits;
        outTaint.MovaDiscrete = movaDiscreteBits;
        outTaint.Read = readBits;
    }

    if (input.FloatUniformReads != nullptr) {
        (*input.FloatUniformReads)[0] |= ctx.Read0;
        (*input.FloatUniformReads)[1] |= ctx.Read1;
    }
    return completed;
}

inline bool EvaluateWithTaintStraightLine(const PicaVertexProgramCpuInput& input, const DecodedProgram& prog,
                                          const FlatVariant& variant, const std::array<Vector, 16>& inputs,
                                          PicaVertexProgramCpuResult& result) noexcept {
    if (input.TrackComponentMasks) {
        return EvaluateWithTaintStraightLineImpl<true>(input, prog, variant, inputs, result);
    }
    return EvaluateWithTaintStraightLineImpl<false>(input, prog, variant, inputs, result);
}

} // namespace PicaVertexProgramCpuDetail

// Returns cached static row taint when the program's control flow flattens
// statically for (EntryPoint, BooleanUniforms) with zero executed loops and no
// MOVA instructions, meaning the taint is independent of vertex inputs, integer
// uniforms, and float uniform values. Returns nullptr otherwise.
[[nodiscard]] inline const PicaVertexProgramCpuTaint* TryGetStaticPicaVertexProgramTaint(
    const PicaVertexProgramCpuInput& input) {
    if (input.BooleanUniforms == nullptr || input.Program.empty()) {
        return nullptr;
    }
    auto& prog = PicaVertexProgramCpuDetail::GetDecodedProgram(
        input.Program, input.Swizzles, input.ProgramIdentity, input.SwizzleIdentity);
    const uint16_t boolMask =
        prog.HasBranches ? PicaVertexProgramCpuDetail::PackBooleanUniformMask(*input.BooleanUniforms) : uint16_t{0U};
    auto& variant = PicaVertexProgramCpuDetail::GetFlatVariant(prog, input.EntryPoint, boolMask, nullptr);
    if (!variant.StraightLine || variant.HasMova) {
        return nullptr;
    }
    if (!variant.StaticTaintReady) [[unlikely]] {
        PicaVertexProgramCpuDetail::BuildStaticTaint(variant);
    }
    return variant.StaticTaint.get();
}

// Returns cached conservative static row taint for (EntryPoint, BooleanUniforms,
// optional IntegerUniforms) across both straight-line and dynamically branched
// (IFC/JMPC/CALLC/BREAKC) programs without MOVA or a0-indexed reads. Sets
// *outUsesLoopInts true iff a LOOP instruction was actually reached/unrolled.
[[nodiscard]] inline const PicaVertexProgramCpuTaint* TryGetStaticPicaCfgTaint(
    const PicaVertexProgramCpuInput& input, bool* outUsesLoopInts = nullptr) {
    if (outUsesLoopInts != nullptr) *outUsesLoopInts = false;
    if (const auto* straight = TryGetStaticPicaVertexProgramTaint(input); straight != nullptr) {
        return straight;
    }
    if (input.BooleanUniforms == nullptr || input.Program.empty()) {
        return nullptr;
    }
    auto& prog = PicaVertexProgramCpuDetail::GetDecodedProgram(
        input.Program, input.Swizzles, input.ProgramIdentity, input.SwizzleIdentity);
    const uint16_t boolMask =
        prog.HasBranches ? PicaVertexProgramCpuDetail::PackBooleanUniformMask(*input.BooleanUniforms) : uint16_t{0U};
    auto& variant = PicaVertexProgramCpuDetail::GetFlatVariant(prog, input.EntryPoint, boolMask, input.IntegerUniforms);
    if (variant.StraightLine) {
        if (variant.HasMova) {
            return nullptr;
        }
        if (!variant.StaticTaintReady) [[unlikely]] {
            PicaVertexProgramCpuDetail::BuildStaticTaint(variant);
        }
        if (outUsesLoopInts != nullptr) *outUsesLoopInts = variant.ExecutedLoop;
        return variant.StaticTaint.get();
    }
    if (!variant.CfgTaintChecked) [[unlikely]] {
        PicaVertexProgramCpuDetail::BuildCfgTaint(prog, variant, input.IntegerUniforms);
    }
    if (!variant.CfgTaintValid) {
        return nullptr;
    }
    if (outUsesLoopInts != nullptr) *outUsesLoopInts = variant.CfgTaintUsesLoopInts;
    return variant.CfgTaint.get();
}

struct PicaFoldedStaticTaintResult {
    const PicaVertexProgramCpuTaint* Taint = nullptr;
    std::array<uint64_t, 2> CondUniformReads{};
    std::array<PicaVertexProgramCpuDetail::CondUniformSnap, 8> CondSnapshot{};
    uint8_t CondSnapshotCount = 0U;
    bool UsesLoopInts = false;
    bool OtherUniformMismatch = false;
};

// Like TryGetStaticPicaCfgTaint, but when dynamic branches (CMP+IFC/JMPC/CALLC)
// prevented static flattening, retries GetFlatVariant with input.FloatUniforms
// (UniformCondTracker) so constant-uniform mode switches fold into a straight-line
// zero-MOVA variant. Succeeds only when the folded condition snapshot has <= 8 rows
// and (if otherFloatUniforms is supplied) matches otherFloatUniforms verbatim.
// Callers MUST union CondUniformReads into Discrete / non-isolated rows and verify
// CondSnapshot before reusing cached taint on subsequent uniform blocks.
[[nodiscard]] inline PicaFoldedStaticTaintResult TryGetStaticPicaFoldedTaint(
    const PicaVertexProgramCpuInput& input,
    const std::array<std::array<float, 4>, 96>* otherFloatUniforms = nullptr) {
    PicaFoldedStaticTaintResult result{};
    if (const auto* cfg = TryGetStaticPicaCfgTaint(input, &result.UsesLoopInts); cfg != nullptr) {
        result.Taint = cfg;
        return result;
    }
    if (input.BooleanUniforms == nullptr || input.FloatUniforms == nullptr || input.Program.empty()) {
        return result;
    }
    auto& prog = PicaVertexProgramCpuDetail::GetDecodedProgram(
        input.Program, input.Swizzles, input.ProgramIdentity, input.SwizzleIdentity);
    const uint16_t boolMask =
        prog.HasBranches ? PicaVertexProgramCpuDetail::PackBooleanUniformMask(*input.BooleanUniforms) : uint16_t{0U};
    auto& variant = PicaVertexProgramCpuDetail::GetFlatVariant(
        prog, input.EntryPoint, boolMask, input.IntegerUniforms, input.FloatUniforms);
    if (!variant.StraightLine || variant.HasMova) {
        return result;
    }
    if (variant.UsesFoldedFloatConds) {
        if (variant.CondUniformSnapshot.size() > result.CondSnapshot.size()) {
            return result;
        }
        if (otherFloatUniforms != nullptr &&
            !PicaVertexProgramCpuDetail::MatchesCondUniformSnapshot(
                variant.CondUniformSnapshot, *otherFloatUniforms)) {
            result.OtherUniformMismatch = true;
            return result;
        }
        result.CondUniformReads = variant.CondUniformReads;
        result.CondSnapshotCount = static_cast<uint8_t>(variant.CondUniformSnapshot.size());
        for (size_t i = 0U; i < variant.CondUniformSnapshot.size(); ++i) {
            result.CondSnapshot[i] = variant.CondUniformSnapshot[i];
        }
    }
    if (!variant.StaticTaintReady) [[unlikely]] {
        PicaVertexProgramCpuDetail::BuildStaticTaint(variant);
    }
    result.Taint = variant.StaticTaint.get();
    result.UsesLoopInts = variant.ExecutedLoop;
    return result;
}

// Decodes the vertex output register and component mapped to semantic 11
// (pica_primary_color.a) from GPUREG_VSH_OUTMAP_MASK (0x2BD) and
// GPUREG_SH_OUTMAP_O0..O6 (0x050..0x056), matching DecodeOutputSemantics.
[[nodiscard]] inline bool DecodePicaPrimaryColorAlphaOutputSlot(
    uint32_t outputMask, const uint32_t* outputMapRegs,
    uint8_t& outReg, uint8_t& outComp) noexcept {
    bool present = false;
    size_t packedOutput = 0U;
    for (size_t outputRegister = 0U; outputRegister < 16U; ++outputRegister) {
        if ((outputMask & (1U << outputRegister)) == 0U) {
            continue;
        }
        if (packedOutput < 7U && outputMapRegs != nullptr) {
            const uint32_t map = outputMapRegs[packedOutput];
            for (size_t component = 0U; component < 4U; ++component) {
                const uint8_t semantic =
                    static_cast<uint8_t>((map >> (component * 8U)) & 0x1FU);
                if (semantic == 11U) {
                    present = true;
                    outReg = static_cast<uint8_t>(outputRegister);
                    outComp = static_cast<uint8_t>(component);
                }
            }
        }
        ++packedOutput;
    }
    return present;
}

// Classifies output semantic 11 (pica_primary_color.a) on a cached FlatVariant
// or per-output straight-line slice (BuildOutputFlatSlice when unrelated
// dynamic branches exist). Unrolls executed LOOP instructions when intUniforms
// are supplied and ignores unreached LOOPs in other entry points.
[[nodiscard]] inline PicaOutputComponentProvenance
ClassifyPicaPrimaryColorAlphaProvenance(
    std::span<const uint32_t> program,
    std::span<const uint32_t> swizzles,
    uint32_t entryPoint,
    uint16_t boolMask,
    bool geometryShaderEnabled,
    bool semantic11Present,
    uint8_t semantic11Reg,
    uint8_t semantic11Comp,
    uint64_t programIdentity = 0U,
    uint64_t swizzleIdentity = 0U,
    bool* boolDependentOut = nullptr,
    const std::array<std::array<uint8_t, 4>, 4>* intUniforms = nullptr,
    bool* loopIntDependentOut = nullptr,
    const std::array<std::array<float, 4>, 96>* floatUniforms = nullptr,
    bool* floatGuardDependentOut = nullptr,
    uint16_t* usedBoolMaskOut = nullptr) {
    using Why = PicaOutputComponentUnknownWhy;
    const auto makeUnknown = [](Why why) noexcept -> PicaOutputComponentProvenance {
        PicaOutputComponentProvenance p{};
        p.Kind = PicaOutputComponentProvenanceKind::Unknown;
        p.UnknownWhy = why;
        return p;
    };
    if (boolDependentOut != nullptr) {
        *boolDependentOut = false;
    }
    if (loopIntDependentOut != nullptr) {
        *loopIntDependentOut = false;
    }
    if (floatGuardDependentOut != nullptr) {
        *floatGuardDependentOut = false;
    }
    if (usedBoolMaskOut != nullptr) {
        *usedBoolMaskOut = 0U;
    }
    if (geometryShaderEnabled) {
        return makeUnknown(Why::Gs);
    }
    if (!semantic11Present) {
        PicaOutputComponentProvenance p{};
        p.Kind = PicaOutputComponentProvenanceKind::Unmapped;
        return p;
    }
    if (semantic11Reg >= 16U || semantic11Comp >= 4U) {
        return makeUnknown(Why::Out);
    }
    if (program.empty() || swizzles.empty()) {
        return makeUnknown(Why::NoFlat);
    }
    auto& prog = PicaVertexProgramCpuDetail::GetDecodedProgram(
        program, swizzles, programIdentity, swizzleIdentity);
    if (boolDependentOut != nullptr) {
        *boolDependentOut = (prog.UsedBoolMask != 0U);
    }
    if (usedBoolMaskOut != nullptr) {
        *usedBoolMaskOut = prog.UsedBoolMask;
    }
    const uint16_t effBoolMask = static_cast<uint16_t>(boolMask & prog.UsedBoolMask);
    auto& variant = PicaVertexProgramCpuDetail::GetFlatVariant(
        prog, entryPoint, effBoolMask, intUniforms);
    if (!variant.Valid) {
        return makeUnknown(Why::NoFlat);
    }
    if (variant.StraightLine) {
        if (loopIntDependentOut != nullptr) {
            *loopIntDependentOut = variant.ExecutedLoop;
        }
        if (!variant.StaticOutputProvenanceReady) [[unlikely]] {
            PicaVertexProgramCpuDetail::BuildStaticOutputProvenance(variant);
        }
        PicaOutputComponentProvenance out{};
        static_cast<PicaOutputProvenanceValue&>(out) =
            (*variant.StaticOutputProvenance)[semantic11Reg][semantic11Comp];
        return out;
    }
    // Full program did not flatten (e.g. dynamic branch in lighting/skinning):
    // run our sound path-conservative static CFG abstract interpreter directly
    // on DecodedProgram for (semantic11Reg, semantic11Comp) and cache the result
    // on FlatVariant.
    bool staticCacheHit = (variant.CfgAlphaProvenanceValid &&
                           variant.CfgAlphaReg == semantic11Reg &&
                           variant.CfgAlphaComp == semantic11Comp);
    if (!staticCacheHit) {
        bool cfgLoopIntDep = false;
        const PicaOutputComponentProvenance cfgProv =
            PicaVertexProgramCpuDetail::AnalyzePrimaryColorAlphaCfg(
                prog, entryPoint, effBoolMask, intUniforms,
                semantic11Reg, semantic11Comp, cfgLoopIntDep);
        variant.CfgAlphaProvenanceValid = true;
        variant.CfgAlphaLoopIntDependent = cfgLoopIntDep;
        variant.CfgAlphaGuardedUnsolvable = false;
        variant.CfgAlphaGuardedEverSolved = false;
        variant.CfgAlphaGuardedUnknownMisses = 0U;
        variant.CfgAlphaReg = semantic11Reg;
        variant.CfgAlphaComp = semantic11Comp;
        variant.CfgAlphaProvenance = cfgProv;
    }
    const PicaOutputComponentProvenance& staticProv = variant.CfgAlphaProvenance;
    if (staticProv.Kind != PicaOutputComponentProvenanceKind::Unknown ||
        floatUniforms == nullptr || variant.CfgAlphaGuardedUnsolvable ||
        (staticProv.UnknownWhy != Why::Branch && staticProv.UnknownWhy != Why::Op)) {
        if (loopIntDependentOut != nullptr) {
            *loopIntDependentOut = variant.ExecutedLoop || variant.HitUnunrolledLoop ||
                                   variant.CfgAlphaLoopIntDependent;
        }
        return staticProv;
    }
    // Static float-agnostic CFG could not merge a multi-way uniform-dispatched
    // branch (e.g. an uber-shader selecting 3+ color paths via float uniform
    // CMP+IFC): re-run CFG resolving pure-uniform CMPs with recorded guards
    // verified against live draw VertexUniformBytes at render time.
    bool guardedLoopIntDep = false;
    bool usedFloatGuards = false;
    bool sawNonFiniteCmp = false;
    const PicaOutputComponentProvenance guardedProv =
        PicaVertexProgramCpuDetail::AnalyzePrimaryColorAlphaCfg(
            prog, entryPoint, effBoolMask, intUniforms,
            semantic11Reg, semantic11Comp, guardedLoopIntDep,
            floatUniforms, &usedFloatGuards, &sawNonFiniteCmp);
    if (loopIntDependentOut != nullptr) {
        *loopIntDependentOut = variant.ExecutedLoop || variant.HitUnunrolledLoop ||
                               variant.CfgAlphaLoopIntDependent || guardedLoopIntDep;
    }
    if (guardedProv.Kind != PicaOutputComponentProvenanceKind::Unknown) {
        variant.CfgAlphaGuardedEverSolved = true;
    } else if (!sawNonFiniteCmp) {
        if (!usedFloatGuards || guardedProv.GuardCount == 0U ||
            (!variant.CfgAlphaGuardedEverSolved &&
             ++variant.CfgAlphaGuardedUnknownMisses >= 4U)) {
            variant.CfgAlphaGuardedUnsolvable = true;
            if (floatGuardDependentOut != nullptr) {
                *floatGuardDependentOut = false;
            }
            return staticProv;
        }
    }
    if (floatGuardDependentOut != nullptr) {
        *floatGuardDependentOut = usedFloatGuards;
    }
    return guardedProv;
}

// inputs: the 16 shader input registers of one vertex.
[[nodiscard]] inline PicaVertexProgramCpuResult EvaluatePicaVertexProgramOnCpu(
    const PicaVertexProgramCpuInput& input, const std::array<std::array<float, 4>, 16>& inputs) {
    PicaVertexProgramCpuResult result;
    if (input.FloatUniforms == nullptr || input.IntegerUniforms == nullptr ||
        input.BooleanUniforms == nullptr || input.Program.empty()) {
        return result;
    }
    auto& prog = PicaVertexProgramCpuDetail::GetDecodedProgram(
        input.Program, input.Swizzles, input.ProgramIdentity, input.SwizzleIdentity);
    if (input.Taint != nullptr) [[unlikely]] {
        const uint16_t boolMask =
            prog.HasBranches ? PicaVertexProgramCpuDetail::PackBooleanUniformMask(*input.BooleanUniforms)
                             : uint16_t{0U};
        auto& variant = PicaVertexProgramCpuDetail::GetFlatVariant(
            prog, input.EntryPoint, boolMask, input.IntegerUniforms);
        if (variant.StraightLine) [[likely]] {
            if (!variant.HasMova) {
                if (!variant.StaticTaintReady) [[unlikely]] {
                    PicaVertexProgramCpuDetail::BuildStaticTaint(variant);
                }
                *input.Taint = *variant.StaticTaint;
                if (input.FloatUniformReads != nullptr) {
                    (*input.FloatUniformReads)[0] |= variant.StaticReadMask[0];
                    (*input.FloatUniformReads)[1] |= variant.StaticReadMask[1];
                }
                PicaVertexProgramCpuDetail::FastContext<false> ctx(
                    inputs, *input.FloatUniforms, *input.IntegerUniforms, *input.BooleanUniforms,
                    result.Outputs, variant.TempZeroMask);
                result.Completed = ctx.RunStraightLineSlice(variant.Insts.data(), variant.Insts.size());
                return result;
            }
            result.Completed =
                PicaVertexProgramCpuDetail::EvaluateWithTaintStraightLine(input, prog, variant, inputs, result);
            return result;
        }
        result.Completed = PicaVertexProgramCpuDetail::EvaluateWithTaint(input, prog, inputs, result);
        return result;
    }
    if (!prog.HasBranches) {
        const uint16_t tempMask =
            PicaVertexProgramCpuDetail::FastContext<false>::TempMaskFromCount(prog.TempInitCount);
        if (input.FloatUniformReads == nullptr) {
            PicaVertexProgramCpuDetail::FastContext<false> ctx(
                inputs, *input.FloatUniforms, *input.IntegerUniforms, *input.BooleanUniforms,
                result.Outputs, tempMask);
            result.Completed = ctx.RunStraightLine(prog, input.EntryPoint);
        } else {
            PicaVertexProgramCpuDetail::FastContext<true> ctx(
                inputs, *input.FloatUniforms, *input.IntegerUniforms, *input.BooleanUniforms,
                result.Outputs, tempMask);
            result.Completed = ctx.RunStraightLine(prog, input.EntryPoint);
            (*input.FloatUniformReads)[0] |= ctx.Read0;
            (*input.FloatUniformReads)[1] |= ctx.Read1;
        }
        return result;
    }
    const uint16_t boolMask = PicaVertexProgramCpuDetail::PackBooleanUniformMask(*input.BooleanUniforms);
    const auto& variant = PicaVertexProgramCpuDetail::GetFlatVariant(
        prog, input.EntryPoint, boolMask, input.IntegerUniforms, input.FloatUniforms);
    if (variant.StraightLine) [[likely]] {
        if (input.FloatUniformReads == nullptr) {
            PicaVertexProgramCpuDetail::FastContext<false> ctx(
                inputs, *input.FloatUniforms, *input.IntegerUniforms, *input.BooleanUniforms,
                result.Outputs, variant.TempZeroMask);
            result.Completed = ctx.RunStraightLineSlice(variant.Insts.data(), variant.Insts.size());
        } else {
            PicaVertexProgramCpuDetail::FastContext<true> ctx(
                inputs, *input.FloatUniforms, *input.IntegerUniforms, *input.BooleanUniforms,
                result.Outputs, variant.TempZeroMask);
            result.Completed = ctx.RunStraightLineSlice(variant.Insts.data(), variant.Insts.size());
            (*input.FloatUniformReads)[0] |= ctx.Read0 | variant.CondUniformReads[0];
            (*input.FloatUniformReads)[1] |= ctx.Read1 | variant.CondUniformReads[1];
        }
        return result;
    }
    const uint16_t tempMask =
        PicaVertexProgramCpuDetail::FastContext<false>::TempMaskFromCount(prog.TempInitCount);
    if (input.FloatUniformReads == nullptr) {
        PicaVertexProgramCpuDetail::FastContext<false> ctx(
            inputs, *input.FloatUniforms, *input.IntegerUniforms, *input.BooleanUniforms,
            result.Outputs, tempMask);
        result.Completed = ctx.RunGeneral(prog, input.EntryPoint);
    } else {
        PicaVertexProgramCpuDetail::FastContext<true> ctx(
            inputs, *input.FloatUniforms, *input.IntegerUniforms, *input.BooleanUniforms,
            result.Outputs, tempMask);
        result.Completed = ctx.RunGeneral(prog, input.EntryPoint);
        (*input.FloatUniformReads)[0] |= ctx.Read0;
        (*input.FloatUniformReads)[1] |= ctx.Read1;
    }
    return result;
}

// Executes a PICA200 geometry program on the CPU, invoking `onEmit(outputs, emitState)`
// on each EMIT instruction. `emitState` persists across invocations within a draw.
template <typename EmitFn>
[[nodiscard]] inline bool EvaluatePicaGeometryProgramOnCpu(
    const PicaVertexProgramCpuInput& input,
    const std::array<std::array<float, 4>, 16>& inputs,
    PicaGeometryEmitState& emitState,
    EmitFn&& onEmit) {
    if (input.FloatUniforms == nullptr || input.IntegerUniforms == nullptr ||
        input.BooleanUniforms == nullptr || input.Program.empty()) {
        return false;
    }
    const auto& prog = PicaVertexProgramCpuDetail::GetDecodedProgram(
        input.Program, input.Swizzles, input.ProgramIdentity, input.SwizzleIdentity);
    std::array<std::array<float, 4>, 16> outputs{};
    const uint16_t tempMask =
        PicaVertexProgramCpuDetail::FastContext<false>::TempMaskFromCount(prog.TempInitCount);
    PicaVertexProgramCpuDetail::FastContext<false> ctx(
        inputs, *input.FloatUniforms, *input.IntegerUniforms, *input.BooleanUniforms,
        outputs, tempMask);
    return ctx.RunGeometryGeneral(prog, input.EntryPoint, emitState, std::forward<EmitFn>(onEmit));
}

// Draw-scoped single-output evaluator: resolves DecodedProgram, FlatVariant
// (including LOOP unrolling) and OutputSlice (including dead-IFC/CALLC/JMPC
// pruning and static affine analysis) once per draw instead of once per vertex.
// When the output slice has no MOVA, uniform read bits are folded once so each
// vertex executes via FastContext<false>.
class PicaVertexProgramOutputSession {
  public:
    PicaVertexProgramOutputSession() noexcept = default;
    ~PicaVertexProgramOutputSession() noexcept { FlushReads(); }

    PicaVertexProgramOutputSession(const PicaVertexProgramOutputSession&) = delete;
    PicaVertexProgramOutputSession& operator=(const PicaVertexProgramOutputSession&) = delete;

    [[nodiscard]] bool Init(const PicaVertexProgramCpuInput& input, uint8_t outputReg) {
        FlushReads();
        mProg = nullptr;
        mSlice = nullptr;
        mFloatUniforms = nullptr;
        mIntegerUniforms = nullptr;
        mBooleanUniforms = nullptr;
        mFloatUniformReads = nullptr;
        mRead0 = 0U;
        mRead1 = 0U;
        mStaticReadsPending = false;
        mTrackDynamicReads = false;
        if (outputReg >= 16U || input.FloatUniforms == nullptr || input.IntegerUniforms == nullptr ||
            input.BooleanUniforms == nullptr || input.Program.empty() || input.Taint != nullptr) {
            return false;
        }
        auto& prog = PicaVertexProgramCpuDetail::GetDecodedProgram(
            input.Program, input.Swizzles, input.ProgramIdentity, input.SwizzleIdentity);
        const uint16_t boolMask =
            prog.HasBranches ? PicaVertexProgramCpuDetail::PackBooleanUniformMask(*input.BooleanUniforms)
                             : uint16_t{0U};
        auto& variant = PicaVertexProgramCpuDetail::GetFlatVariant(
            prog, input.EntryPoint, boolMask, input.IntegerUniforms, input.FloatUniforms);
        const auto& slice = PicaVertexProgramCpuDetail::GetOutputSlice(
            prog, variant, input.IntegerUniforms, outputReg, input.FloatUniforms);
        mProg = &prog;
        mVariant = &variant;
        mSlice = &slice;
        mHasFoldedFloatConds = variant.UsesFoldedFloatConds || slice.UsesFoldedFloatConds;
        mFloatUniforms = input.FloatUniforms;
        mIntegerUniforms = input.IntegerUniforms;
        mBooleanUniforms = input.BooleanUniforms;
        mFloatUniformReads = input.FloatUniformReads;
        mEntryPoint = input.EntryPoint;
        mOutputReg = outputReg;
        mGeneralTempMask =
            PicaVertexProgramCpuDetail::FastContext<false>::TempMaskFromCount(prog.TempInitCount);
        if (mFloatUniformReads != nullptr) {
            if (slice.HasStraightLine) {
                mStaticReadsPending = true;
                mTrackDynamicReads = slice.HasMova;
            } else {
                mStaticReadsPending = false;
                mTrackDynamicReads = true;
            }
        }
        return true;
    }

    [[nodiscard]] bool Eval(const std::array<std::array<float, 4>, 16>& inputs,
                            std::array<float, 4>& outValue) noexcept {
        if (mProg == nullptr || mSlice == nullptr) return false;
        if (mHasFoldedFloatConds) [[unlikely]] {
            EnsureFoldedFloatCondsValid();
        }
        bool completed = false;
        if (mSlice->HasStraightLine) [[likely]] {
            if (mSlice->NeedsTargetZero) {
                mOutputs[mOutputReg] = {};
            }
            if (mStaticReadsPending) {
                mRead0 |= mSlice->StaticUniformReads[0];
                mRead1 |= mSlice->StaticUniformReads[1];
                mStaticReadsPending = false;
            }
            if (!mTrackDynamicReads) [[likely]] {
                PicaVertexProgramCpuDetail::FastContext<false> ctx(
                    inputs, *mFloatUniforms, *mIntegerUniforms, *mBooleanUniforms,
                    mOutputs, mSlice->TempZeroMask);
                completed = ctx.RunStraightLineSlice(mSlice->Insts.data(), mSlice->Insts.size());
            } else {
                PicaVertexProgramCpuDetail::FastContext<true, true> ctx(
                    inputs, *mFloatUniforms, *mIntegerUniforms, *mBooleanUniforms,
                    mOutputs, mSlice->TempZeroMask);
                completed = ctx.RunStraightLineSlice(mSlice->Insts.data(), mSlice->Insts.size());
                mRead0 |= ctx.Read0;
                mRead1 |= ctx.Read1;
                if (completed && mSlice->MovaIsUniformOnly && !mSlice->HasDynamicBranch) {
                    mTrackDynamicReads = false;
                }
            }
        } else {
            mOutputs[mOutputReg] = {};
            if (!mTrackDynamicReads) {
                PicaVertexProgramCpuDetail::FastContext<false> ctx(
                    inputs, *mFloatUniforms, *mIntegerUniforms, *mBooleanUniforms,
                    mOutputs, mGeneralTempMask);
                completed = ctx.RunGeneralForOutput(*mProg, mEntryPoint, mOutputReg);
            } else {
                PicaVertexProgramCpuDetail::FastContext<true> ctx(
                    inputs, *mFloatUniforms, *mIntegerUniforms, *mBooleanUniforms,
                    mOutputs, mGeneralTempMask);
                completed = ctx.RunGeneralForOutput(*mProg, mEntryPoint, mOutputReg);
                mRead0 |= ctx.Read0;
                mRead1 |= ctx.Read1;
            }
        }
        if (completed) {
            outValue = mOutputs[mOutputReg];
        }
        return completed;
    }

    void FlushReads() noexcept {
        if (mFloatUniformReads != nullptr && (mRead0 | mRead1) != 0U) {
            (*mFloatUniformReads)[0] |= mRead0;
            (*mFloatUniformReads)[1] |= mRead1;
            mRead0 = 0U;
            mRead1 = 0U;
        }
    }

    [[nodiscard]] bool HasStraightLineSlice() const noexcept {
        return mSlice != nullptr && mSlice->HasStraightLine;
    }

    [[nodiscard]] uint16_t LiveInputRegMask() const noexcept {
        return HasStraightLineSlice() ? mSlice->InputRegMask : uint16_t{0xFFFFU};
    }

    [[nodiscard]] bool SliceUsesLoopInts() const noexcept {
        return !HasStraightLineSlice() || mSlice->UsesLoopInts;
    }

    [[nodiscard]] bool CanUseAffineBounds(const std::array<uint8_t, 4>& posComp) const noexcept {
        if (!HasStraightLineSlice()) return false;
        if (mSlice->HasMova && !mSlice->MovaIsUniformOnly) return false;
        return mSlice->OutputClass[posComp[0]] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine &&
               mSlice->OutputClass[posComp[1]] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine &&
               mSlice->OutputClass[posComp[3]] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine;
    }

    [[nodiscard]] bool CanUseFixedAddrAffineBounds(const std::array<uint8_t, 4>& posComp) const noexcept {
        if (!HasStraightLineSlice() || !mSlice->FixedAddrValid) return false;
        return mSlice->FixedAddrClass[posComp[0]] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine &&
               mSlice->FixedAddrClass[posComp[1]] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine &&
               mSlice->FixedAddrClass[posComp[3]] <= PicaVertexProgramCpuDetail::PicaSliceValueClass::Affine;
    }

    [[nodiscard]] bool RefineAffineForDraw(
        std::array<PicaVertexProgramCpuDetail::PicaSliceValueClass, 4>& outClass,
        std::array<uint64_t, 4>& outDepMask,
        std::array<uint64_t, 4>& outDupMask) const noexcept {
        if (!HasStraightLineSlice() || mFloatUniforms == nullptr) return false;
        return PicaVertexProgramCpuDetail::AnalyzeAffineSliceImpl<true, false>(
            mSlice->Insts, mOutputReg, mFloatUniforms, outClass, outDepMask, outDupMask);
    }

    [[nodiscard]] bool RefineFixedAddrAffineForDraw(
        std::array<PicaVertexProgramCpuDetail::PicaSliceValueClass, 4>& outClass,
        std::array<uint64_t, 4>& outDepMask,
        std::array<uint64_t, 4>& outDupMask) const noexcept {
        if (!HasStraightLineSlice() || !mSlice->FixedAddrValid || mFloatUniforms == nullptr) return false;
        return PicaVertexProgramCpuDetail::AnalyzeAffineSliceImpl<true, true>(
            mSlice->Insts, mOutputReg, mFloatUniforms, outClass, outDepMask, outDupMask);
    }

    [[nodiscard]] const PicaVertexProgramCpuDetail::OutputSlice* Slice() const noexcept {
        return mSlice;
    }

    void SetFloatUniforms(const std::array<std::array<float, 4>, 96>* floatUniforms) noexcept {
        mFloatUniforms = floatUniforms;
        if (mProg == nullptr || mSlice == nullptr) return;
        if (mHasFoldedFloatConds) {
            EnsureFoldedFloatCondsValid();
        }
    }

  private:
    void EnsureFoldedFloatCondsValid() noexcept {
        if (mProg == nullptr || mSlice == nullptr) return;
        const bool needRebind =
            (mVariant != nullptr && mVariant->UsesFoldedFloatConds &&
             (mFloatUniforms == nullptr ||
              !PicaVertexProgramCpuDetail::MatchesCondUniformSnapshot(
                  mVariant->CondUniformSnapshot, *mFloatUniforms))) ||
            (mSlice->UsesFoldedFloatConds &&
             (mFloatUniforms == nullptr ||
              !PicaVertexProgramCpuDetail::MatchesCondUniformSnapshot(
                  mSlice->CondUniformSnapshot, *mFloatUniforms)));
        if (!needRebind) {
            return;
        }
        const uint16_t boolMask =
            mProg->HasBranches && mBooleanUniforms != nullptr
                ? PicaVertexProgramCpuDetail::PackBooleanUniformMask(*mBooleanUniforms)
                : uint16_t{0U};
        auto& variant = PicaVertexProgramCpuDetail::GetFlatVariant(
            *mProg, mEntryPoint, boolMask, mIntegerUniforms, mFloatUniforms);
        const auto& slice = PicaVertexProgramCpuDetail::GetOutputSlice(
            *mProg, variant, mIntegerUniforms, mOutputReg, mFloatUniforms);
        mVariant = &variant;
        mSlice = &slice;
        mHasFoldedFloatConds = variant.UsesFoldedFloatConds || slice.UsesFoldedFloatConds;
        if (mFloatUniformReads != nullptr) {
            if (slice.HasStraightLine) {
                mStaticReadsPending = true;
                mTrackDynamicReads = slice.HasMova;
            } else {
                mStaticReadsPending = false;
                mTrackDynamicReads = true;
            }
        }
    }

    PicaVertexProgramCpuDetail::DecodedProgram* mProg = nullptr;
    const PicaVertexProgramCpuDetail::FlatVariant* mVariant = nullptr;
    const PicaVertexProgramCpuDetail::OutputSlice* mSlice = nullptr;
    bool mHasFoldedFloatConds = false;
    const std::array<std::array<float, 4>, 96>* mFloatUniforms = nullptr;
    const std::array<std::array<uint8_t, 4>, 4>* mIntegerUniforms = nullptr;
    const std::array<bool, 16>* mBooleanUniforms = nullptr;
    std::array<uint64_t, 2>* mFloatUniformReads = nullptr;
    uint32_t mEntryPoint = 0;
    uint16_t mGeneralTempMask = 0xFFFFU;
    uint8_t mOutputReg = 0;
    bool mStaticReadsPending = false;
    bool mTrackDynamicReads = false;
    uint64_t mRead0 = 0;
    uint64_t mRead1 = 0;
    std::array<std::array<float, 4>, 16> mOutputs;
};

// Single-output specialization (for callers such as MeasureNdcUncached that
// only read the position output register): runs the backward-sliced straight-line
// instruction sequence for `outputReg` when control flow flattens or dynamic
// branches are proven dead for `outputReg`, skipping dead outputs and unused
// 256-byte zero-initializations. When FloatUniformReads is non-null, records
// the float uniform rows read by the slice that computes `outputReg` (exact
// for any caller whose result only depends on `outputReg`).
[[nodiscard]] inline bool EvaluatePicaVertexProgramOutputOnCpu(
    const PicaVertexProgramCpuInput& input, const std::array<std::array<float, 4>, 16>& inputs,
    uint8_t outputReg, std::array<float, 4>& outValue) {
    if (outputReg >= 16U || input.FloatUniforms == nullptr || input.IntegerUniforms == nullptr ||
        input.BooleanUniforms == nullptr || input.Program.empty() || input.Taint != nullptr) {
        return false;
    }
    auto& prog = PicaVertexProgramCpuDetail::GetDecodedProgram(
        input.Program, input.Swizzles, input.ProgramIdentity, input.SwizzleIdentity);
    const uint16_t boolMask =
        prog.HasBranches ? PicaVertexProgramCpuDetail::PackBooleanUniformMask(*input.BooleanUniforms) : uint16_t{0U};
    auto& variant = PicaVertexProgramCpuDetail::GetFlatVariant(
        prog, input.EntryPoint, boolMask, input.IntegerUniforms, input.FloatUniforms);
    const auto& slice = PicaVertexProgramCpuDetail::GetOutputSlice(
        prog, variant, input.IntegerUniforms, outputReg, input.FloatUniforms);
    std::array<std::array<float, 4>, 16> outputs;
    if (slice.HasStraightLine) [[likely]] {
        if (slice.NeedsTargetZero) {
            outputs[outputReg] = {};
        }
        bool completed = false;
        if (input.FloatUniformReads == nullptr || !slice.HasMova) {
            if (input.FloatUniformReads != nullptr) {
                (*input.FloatUniformReads)[0] |= slice.StaticUniformReads[0];
                (*input.FloatUniformReads)[1] |= slice.StaticUniformReads[1];
            }
            PicaVertexProgramCpuDetail::FastContext<false> ctx(
                inputs, *input.FloatUniforms, *input.IntegerUniforms, *input.BooleanUniforms,
                outputs, slice.TempZeroMask);
            completed = ctx.RunStraightLineSlice(slice.Insts.data(), slice.Insts.size());
        } else {
            (*input.FloatUniformReads)[0] |= slice.StaticUniformReads[0];
            (*input.FloatUniformReads)[1] |= slice.StaticUniformReads[1];
            PicaVertexProgramCpuDetail::FastContext<true, true> ctx(
                inputs, *input.FloatUniforms, *input.IntegerUniforms, *input.BooleanUniforms,
                outputs, slice.TempZeroMask);
            completed = ctx.RunStraightLineSlice(slice.Insts.data(), slice.Insts.size());
            (*input.FloatUniformReads)[0] |= ctx.Read0;
            (*input.FloatUniformReads)[1] |= ctx.Read1;
        }
        if (completed) {
            outValue = outputs[outputReg];
        }
        return completed;
    }
    outputs[outputReg] = {};
    const uint16_t tempMask =
        PicaVertexProgramCpuDetail::FastContext<false>::TempMaskFromCount(prog.TempInitCount);
    bool completed = false;
    if (input.FloatUniformReads == nullptr) {
        PicaVertexProgramCpuDetail::FastContext<false> ctx(
            inputs, *input.FloatUniforms, *input.IntegerUniforms, *input.BooleanUniforms,
            outputs, tempMask);
        completed = ctx.RunGeneralForOutput(prog, input.EntryPoint, outputReg);
    } else {
        PicaVertexProgramCpuDetail::FastContext<true> ctx(
            inputs, *input.FloatUniforms, *input.IntegerUniforms, *input.BooleanUniforms,
            outputs, tempMask);
        completed = ctx.RunGeneralForOutput(prog, input.EntryPoint, outputReg);
        (*input.FloatUniformReads)[0] |= ctx.Read0;
        (*input.FloatUniformReads)[1] |= ctx.Read1;
    }
    if (completed) {
        outValue = outputs[outputReg];
    }
    return completed;
}

} // namespace Sm3dlNativeGame
