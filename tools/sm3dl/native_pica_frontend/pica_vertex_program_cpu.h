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
#include <memory>
#include <span>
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
    [[nodiscard]] const Entry& At(size_t index) const noexcept { return mEntries[index]; }

  private:
    std::array<Entry, Capacity> mEntries;
    size_t mCount = 0;
};

struct CallEntry {
    uint32_t EndAddress = 0;
    uint32_t ReturnAddress = 0;
};

struct IfEntry {
    uint32_t ElseAddress = 0;
    uint32_t EndAddress = 0;
};

struct LoopEntry {
    uint32_t EntryAddress = 0;
    uint32_t EndAddress = 0;
    uint8_t Remaining = 0;
    uint8_t Increment = 0;
    uint8_t PreviousCounter = 0;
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

struct OutputSlice {
    uint8_t OutputReg = 0;
    bool Valid = false;
    bool HasStraightLine = false;
    bool NeedsTargetZero = true;
    bool HasMova = false;
    bool MovaIsUniformOnly = true;
    bool HasDynamicBranch = false;
    bool UsesLoopInts = false;
    uint16_t TempZeroMask = 0;
    uint16_t InputRegMask = 0;
    Rows StaticUniformReads{};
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
    bool StaticTaintReady = false;
    bool HasLoopInts = false;
    std::array<uint32_t, 4> LoopInts{};
    uint16_t TempZeroMask = 0;
    uint16_t OutputZeroMask = 0xFFFFU;
    std::vector<DecodedInst> Insts;
    std::array<OutputSlice, 4> Slices{};
    uint8_t SliceMru = 0;
    uint8_t SliceNext = 0;
    Rows StaticReadMask{};
    std::unique_ptr<PicaVertexProgramCpuTaint> StaticTaint;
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
    bool HasBranches = false;
    bool HasDynamicBranches = false;
    bool CanEarlyExitOutput = false;
    std::array<FlatVariant, 16> FlatCache{};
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
    uint8_t usedLoopIntMask = 0U;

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
                break;
            case 0x27:
                inst.Op = DecodedOp::Ifu;
                inst.UniformId = static_cast<uint8_t>(uniformId);
                inst.Target = static_cast<uint16_t>(destination);
                inst.EndOrCount = static_cast<uint16_t>(destination + count);
                hasBranches = true;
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
            case 0x12: inst.Op = DecodedOp::Mova; break;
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
    out.HasBranches = hasBranches;
    out.HasDynamicBranches = hasDynamicBranches;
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
    for (auto& variant : out.FlatCache) {
        variant.Valid = false;
        variant.StraightLine = false;
        variant.HasMova = false;
        variant.StaticTaintReady = false;
        variant.HasLoopInts = false;
        variant.LoopInts = {};
        variant.StaticReadMask = {};
        variant.Insts.clear();
        for (auto& slice : variant.Slices) {
            slice.Valid = false;
            slice.HasStraightLine = false;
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

inline void BuildFlatVariant(const DecodedProgram& prog, uint32_t entryPoint, uint16_t boolMask,
                             const std::array<std::array<uint8_t, 4>, 4>* intUniforms,
                             const std::array<uint32_t, 4>& loopInts, bool hasLoopInts,
                             FlatVariant& out) {
    out.EntryPoint = entryPoint;
    out.BoolMask = boolMask;
    out.HasLoopInts = hasLoopInts;
    out.LoopInts = loopInts;
    out.Valid = true;
    out.StraightLine = false;
    out.HasMova = false;
    out.StaticTaintReady = false;
    out.StaticReadMask = {};
    out.TempZeroMask = 0xFFFFU;
    out.OutputZeroMask = 0xFFFFU;
    out.Insts.clear();
    out.SliceMru = 0U;
    out.SliceNext = 0U;
    for (auto& slice : out.Slices) {
        slice.Valid = false;
        slice.HasStraightLine = false;
        slice.Insts.clear();
    }

    const DecodedInst* const base = prog.Insts.data();
    const uint32_t codeSize = static_cast<uint32_t>(prog.Insts.size());
    if (entryPoint >= codeSize) return;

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
            out.Insts.push_back(inst);
            out.StraightLine = true;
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
                if (emitted.Op == DecodedOp::Mova) {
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
                if (intUniforms == nullptr) {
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
            case DecodedOp::Jmpu:
                if ((((boolMask >> inst.UniformId) & 1U) != 0U) == (inst.WriteMask != 0U)) {
                    target = inst.Target;
                }
                break;
            default:
                // Dynamic conditional control flow (IFC, CALLC, JMPC, BREAKC)
                // or Invalid opcode: let BuildOutputFlatSlice or RunGeneral handle it.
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
    out.Insts.clear();
}

[[nodiscard]] inline FlatVariant& GetFlatVariant(
    DecodedProgram& prog, uint32_t entryPoint, uint16_t boolMask,
    const std::array<std::array<uint8_t, 4>, 4>* intUniforms = nullptr) {
    if (prog.UsedLoopIntMask == 0U) [[likely]] {
        auto& mruEntry = prog.FlatCache[prog.FlatMru];
        if (mruEntry.Valid && mruEntry.EntryPoint == entryPoint && mruEntry.BoolMask == boolMask) [[likely]] {
            return mruEntry;
        }
        for (size_t i = 0; i < prog.FlatCache.size(); ++i) {
            if (i == prog.FlatMru) continue;
            auto& entry = prog.FlatCache[i];
            if (entry.Valid && entry.EntryPoint == entryPoint && entry.BoolMask == boolMask) {
                prog.FlatMru = static_cast<uint8_t>(i);
                return entry;
            }
        }
        const uint8_t slot = prog.FlatNext;
        prog.FlatNext = static_cast<uint8_t>((slot + 1U) % prog.FlatCache.size());
        static constexpr std::array<uint32_t, 4> kZeroLoopInts{};
        BuildFlatVariant(prog, entryPoint, boolMask, nullptr, kZeroLoopInts, false, prog.FlatCache[slot]);
        prog.FlatMru = slot;
        return prog.FlatCache[slot];
    }
    const bool hasLoopInts = intUniforms != nullptr;
    const std::array<uint32_t, 4> loopInts =
        hasLoopInts ? PackLoopIntUniforms(prog.UsedLoopIntMask, intUniforms) : std::array<uint32_t, 4>{};
    const auto matches = [&](const FlatVariant& entry) noexcept {
        return entry.Valid && entry.EntryPoint == entryPoint && entry.BoolMask == boolMask &&
               entry.HasLoopInts == hasLoopInts && entry.LoopInts == loopInts;
    };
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
    BuildFlatVariant(prog, entryPoint, boolMask, intUniforms, loopInts, hasLoopInts, prog.FlatCache[slot]);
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
                                 uint8_t targetOutReg, OutputSlice& slice) {
    slice.OutputReg = targetOutReg;
    slice.Valid = true;
    slice.HasStraightLine = false;
    slice.NeedsTargetZero = true;
    slice.TempZeroMask = 0xFFFFU;
    slice.InputRegMask = 0xFFFFU;
    slice.Insts.clear();

    const DecodedInst* const base = prog.Insts.data();
    const uint32_t codeSize = static_cast<uint32_t>(prog.Insts.size());
    if (entryPoint >= codeSize) return;

    std::vector<DecodedInst> emitted;
    emitted.reserve(64U);
    std::vector<SkippedControlRegion> skipped;
    std::vector<InlineBranchRegion> inlineBranches;
    bool usesLoopInts = false;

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
            (void)BuildOutputSliceFromInsts(emitted, skipped, targetOutReg, slice,
                                            &inlineBranches, usesLoopInts);
            return;
        }
        const DecodedInst& inst = base[pc];
        const uint32_t next = pc + 1U;
        if (inst.Op == DecodedOp::End) {
            emitted.push_back(inst);
            (void)BuildOutputSliceFromInsts(emitted, skipped, targetOutReg, slice,
                                            &inlineBranches, usesLoopInts);
            return;
        }
        uint32_t target = next;
        bool breakLoop = false;
        if (inst.Op <= DecodedOp::Nop) {
            if (inst.Op != DecodedOp::Nop) {
                DecodedInst resolved = inst;
                if (!ResolveAlOperands(resolved, curAL)) return;
                emitted.push_back(resolved);
            }
        } else {
            switch (inst.Op) {
            case DecodedOp::Break:
                if ((activeScopes & 4U) == 0U) return;
                breakLoop = true;
                break;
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
                if (intUniforms == nullptr) return;
                usesLoopInts = true;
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
                if (inst.Target < next || inst.EndOrCount < inst.Target || inst.EndOrCount > codeSize ||
                    ifs.Size() >= 8U ||
                    OuterScopeEndsInRange(calls, ifs, loops, activeScopes, next, inst.EndOrCount)) {
                    return;
                }
                if (inst.Target == inst.EndOrCount &&
                    tryEmitInlinePureBlock(inst, next, inst.Target, curAL)) {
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
                worstCaseSteps += blockSteps;
                if (worstCaseSteps >= kMaximumSteps) return;
                skipped.push_back(region);
                pc = inst.EndOrCount;
                continue;
            }
            case DecodedOp::Callc: {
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
                worstCaseSteps += blockSteps;
                if (worstCaseSteps >= kMaximumSteps) return;
                skipped.push_back(region);
                pc = next;
                continue;
            }
            case DecodedOp::Jmpc: {
                if (inst.Target <= next || inst.Target > codeSize ||
                    OuterScopeEndsInRange(calls, ifs, loops, activeScopes, next, inst.Target)) {
                    return;
                }
                if (tryEmitInlinePureBlock(inst, next, inst.Target, curAL)) {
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
}

inline void BuildOutputSlice(const DecodedProgram& prog, const FlatVariant& variant,
                             const std::array<std::array<uint8_t, 4>, 4>* intUniforms,
                             uint8_t targetOutReg, OutputSlice& slice) {
    if (variant.StraightLine && !variant.Insts.empty()) {
        static const std::vector<SkippedControlRegion> kNoSkipped;
        (void)BuildOutputSliceFromInsts(variant.Insts, kNoSkipped, targetOutReg, slice,
                                        nullptr, variant.HasLoopInts);
        return;
    }
    BuildOutputFlatSlice(prog, variant.EntryPoint, variant.BoolMask, intUniforms, targetOutReg, slice);
}

[[nodiscard]] inline const OutputSlice& GetOutputSlice(
    const DecodedProgram& prog, FlatVariant& variant,
    const std::array<std::array<uint8_t, 4>, 4>* intUniforms, uint8_t targetOutReg) {
    auto& mruSlice = variant.Slices[variant.SliceMru];
    if (mruSlice.Valid && mruSlice.OutputReg == targetOutReg) [[likely]] {
        return mruSlice;
    }
    for (size_t i = 0; i < variant.Slices.size(); ++i) {
        if (i == variant.SliceMru) continue;
        if (variant.Slices[i].Valid && variant.Slices[i].OutputReg == targetOutReg) {
            variant.SliceMru = static_cast<uint8_t>(i);
            return variant.Slices[i];
        }
    }
    const uint8_t slot = variant.SliceNext;
    variant.SliceNext = static_cast<uint8_t>((slot + 1U) % variant.Slices.size());
    BuildOutputSlice(prog, variant, intUniforms, targetOutReg, variant.Slices[slot]);
    variant.SliceMru = slot;
    return variant.Slices[slot];
}

struct DecodedProgramCache {
    static constexpr size_t kCacheSize = 16U;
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
               std::memcmp(entry.CodeWords.data(), code.data(), codeBytes) == 0 &&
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

    const uint64_t quickKey = (static_cast<uint64_t>(code.size()) << 32U) ^
                              (static_cast<uint64_t>(swizzles.size()) << 48U) ^
                              code.front() ^ (static_cast<uint64_t>(code.back()) << 16U) ^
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

    const size_t slot = nextSlot;
    nextSlot = (nextSlot + 1U) % kCacheSize;
    DecodeProgramInto(code, swizzles, quickKey, storedProgId, storedSwzId, cache[slot]);
    mru = slot;
    return cache[slot];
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
                if (!((r[0] == r[0]) & (r[1] == r[1]) & (r[2] == r[2]) & (r[3] == r[3]))) [[unlikely]] {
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
            if (!((r[0] == r[0]) & (r[1] == r[1]) & (r[2] == r[2]) & (r[3] == r[3]))) [[unlikely]] {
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
                if (input.FloatUniformReads != nullptr) {
                    (*input.FloatUniformReads)[0] |= ctx.Read0;
                    (*input.FloatUniformReads)[1] |= ctx.Read1;
                }
                return false;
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
// statically for (EntryPoint, BooleanUniforms) and contains no MOVA
// instructions, meaning the taint is independent of vertex inputs and float
// uniform values. Returns nullptr otherwise.
[[nodiscard]] inline const PicaVertexProgramCpuTaint* TryGetStaticPicaVertexProgramTaint(
    const PicaVertexProgramCpuInput& input) {
    if (input.BooleanUniforms == nullptr || input.Program.empty()) {
        return nullptr;
    }
    auto& prog = PicaVertexProgramCpuDetail::GetDecodedProgram(
        input.Program, input.Swizzles, input.ProgramIdentity, input.SwizzleIdentity);
    if (prog.UsedLoopIntMask != 0U) {
        return nullptr;
    }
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
        prog, input.EntryPoint, boolMask, input.IntegerUniforms);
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
            (*input.FloatUniformReads)[0] |= ctx.Read0;
            (*input.FloatUniformReads)[1] |= ctx.Read1;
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
            prog, input.EntryPoint, boolMask, input.IntegerUniforms);
        const auto& slice = PicaVertexProgramCpuDetail::GetOutputSlice(
            prog, variant, input.IntegerUniforms, outputReg);
        mProg = &prog;
        mSlice = &slice;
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
    }

  private:
    const PicaVertexProgramCpuDetail::DecodedProgram* mProg = nullptr;
    const PicaVertexProgramCpuDetail::OutputSlice* mSlice = nullptr;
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
        prog, input.EntryPoint, boolMask, input.IntegerUniforms);
    const auto& slice = PicaVertexProgramCpuDetail::GetOutputSlice(
        prog, variant, input.IntegerUniforms, outputReg);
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
