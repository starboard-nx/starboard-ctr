// Copyright Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the license.txt file included.

#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include <spdlog/fmt/fmt.h>
#include <nihstro/shader_bytecode.h>
#include "common/assert.h"
#include "common/common_types.h"
#include "video_core/shader/generator/glsl_shader_decompiler.h"

namespace Pica::Shader::Generator::GLSL {

using nihstro::DestRegister;
using nihstro::Instruction;
using nihstro::OpCode;
using nihstro::RegisterType;
using nihstro::SourceRegister;
using nihstro::SwizzlePattern;

constexpr u32 PROGRAM_END = MAX_PROGRAM_CODE_LENGTH;

constexpr bool EvalSpecializedBool(u16 mask, u32 index, bool invert_test) noexcept {
    const bool bit_set = (index < 16U) && (((mask >> index) & 1U) != 0U);
    return invert_test ? !bit_set : bit_set;
}

class DecompileFail : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// Describes the behaviour of code path of a given entry point and a return point.
enum class ExitMethod {
    Undetermined, ///< Internal value. Only occur when analyzing JMP loop.
    AlwaysReturn, ///< All code paths reach the return point.
    Conditional,  ///< Code path reaches the return point or an END instruction conditionally.
    AlwaysEnd,    ///< All code paths reach a END instruction.
};

/// A subroutine is a range of code refereced by a CALL, IF or LOOP instruction.
struct Subroutine {
    /// Generates a name suitable for GLSL source code.
    std::string GetName() const {
        return "sub_" + std::to_string(begin) + "_" + std::to_string(end);
    }

    u32 begin = 0U;                                 ///< Entry point of the subroutine.
    u32 end = 0U;                                   ///< Return point of the subroutine.
    ExitMethod exit_method = ExitMethod::Undetermined; ///< Exit method of the subroutine.
    std::set<u32> labels{};                         ///< Addresses refereced by JMP instructions.

    bool operator<(const Subroutine& rhs) const {
        return std::tie(begin, end) < std::tie(rhs.begin, rhs.end);
    }
};

/// Analyzes shader code and produces a set of subroutines.
class ControlFlowAnalyzer {
public:
    ControlFlowAnalyzer(const ProgramCode& program_code, u32 main_offset,
                        std::optional<u16> specialized_bool_mask = std::nullopt)
        : program_code(program_code), specialized_bool_mask(specialized_bool_mask) {

        // Recursively finds all subroutines.
        const Subroutine& program_main = AddSubroutine(main_offset, PROGRAM_END);
        if (program_main.exit_method != ExitMethod::AlwaysEnd)
            throw DecompileFail("Program does not always end");
    }

    std::set<Subroutine> MoveSubroutines() {
        return std::move(subroutines);
    }

private:
    const ProgramCode& program_code;
    const std::optional<u16> specialized_bool_mask;
    std::set<Subroutine> subroutines;
    std::map<std::pair<u32, u32>, ExitMethod> exit_method_map;

    /// Adds and analyzes a new subroutine if it is not added yet.
    const Subroutine& AddSubroutine(u32 begin, u32 end) {
        auto iter = subroutines.find(Subroutine{begin, end});
        if (iter != subroutines.end())
            return *iter;

        Subroutine subroutine{begin, end};
        subroutine.exit_method = Scan(begin, end, subroutine.labels);
        if (subroutine.exit_method == ExitMethod::Undetermined)
            throw DecompileFail("Recursive function detected");
        return *subroutines.insert(std::move(subroutine)).first;
    }

    /// Merges exit method of two parallel branches.
    static ExitMethod ParallelExit(ExitMethod a, ExitMethod b) {
        if (a == ExitMethod::Undetermined) {
            return b;
        }
        if (b == ExitMethod::Undetermined) {
            return a;
        }
        if (a == b) {
            return a;
        }
        return ExitMethod::Conditional;
    }

    /// Cascades exit method of two blocks of code.
    static ExitMethod SeriesExit(ExitMethod a, ExitMethod b) {
        // This should be handled before evaluating b.
        DEBUG_ASSERT(a != ExitMethod::AlwaysEnd);

        if (a == ExitMethod::Undetermined) {
            return ExitMethod::Undetermined;
        }

        if (a == ExitMethod::AlwaysReturn) {
            return b;
        }

        if (b == ExitMethod::Undetermined || b == ExitMethod::AlwaysEnd) {
            return ExitMethod::AlwaysEnd;
        }

        return ExitMethod::Conditional;
    }

    /// Scans a range of code for labels and determines the exit method.
    ExitMethod Scan(u32 begin, u32 end, std::set<u32>& labels) {
        auto [iter, inserted] =
            exit_method_map.emplace(std::make_pair(begin, end), ExitMethod::Undetermined);
        ExitMethod& exit_method = iter->second;
        if (!inserted)
            return exit_method;

        for (u32 offset = begin; offset != end && offset != PROGRAM_END; ++offset) {
            const Instruction instr = {program_code[offset]};
            switch (instr.opcode.Value()) {
            case OpCode::Id::END: {
                return exit_method = ExitMethod::AlwaysEnd;
            }
            case OpCode::Id::JMPC:
            case OpCode::Id::JMPU: {
                if (instr.opcode.Value() == OpCode::Id::JMPU &&
                    specialized_bool_mask.has_value()) {
                    const bool invert_test = (instr.flow_control.num_instructions & 1) != 0;
                    if (EvalSpecializedBool(*specialized_bool_mask,
                                            instr.flow_control.bool_uniform_id, invert_test)) {
                        labels.insert(instr.flow_control.dest_offset);
                        return exit_method = Scan(instr.flow_control.dest_offset, end, labels);
                    }
                    break;
                }
                labels.insert(instr.flow_control.dest_offset);
                ExitMethod no_jmp = Scan(offset + 1, end, labels);
                ExitMethod jmp = Scan(instr.flow_control.dest_offset, end, labels);
                return exit_method = ParallelExit(no_jmp, jmp);
            }
            case OpCode::Id::CALL: {
                auto& call = AddSubroutine(instr.flow_control.dest_offset,
                                           instr.flow_control.dest_offset +
                                               instr.flow_control.num_instructions);
                if (call.exit_method == ExitMethod::AlwaysEnd)
                    return exit_method = ExitMethod::AlwaysEnd;
                ExitMethod after_call = Scan(offset + 1, end, labels);
                return exit_method = SeriesExit(call.exit_method, after_call);
            }
            case OpCode::Id::LOOP: {
                auto& loop = AddSubroutine(offset + 1, instr.flow_control.dest_offset + 1);
                if (loop.exit_method == ExitMethod::AlwaysEnd)
                    return exit_method = ExitMethod::AlwaysEnd;
                ExitMethod after_loop = Scan(instr.flow_control.dest_offset + 1, end, labels);
                return exit_method = SeriesExit(loop.exit_method, after_loop);
            }
            case OpCode::Id::CALLC:
            case OpCode::Id::CALLU: {
                if (instr.opcode.Value() == OpCode::Id::CALLU &&
                    specialized_bool_mask.has_value()) {
                    if (!EvalSpecializedBool(*specialized_bool_mask,
                                             instr.flow_control.bool_uniform_id, false)) {
                        break;
                    }
                    auto& call = AddSubroutine(instr.flow_control.dest_offset,
                                               instr.flow_control.dest_offset +
                                                   instr.flow_control.num_instructions);
                    if (call.exit_method == ExitMethod::AlwaysEnd)
                        return exit_method = ExitMethod::AlwaysEnd;
                    ExitMethod after_call = Scan(offset + 1, end, labels);
                    return exit_method = SeriesExit(call.exit_method, after_call);
                }
                auto& call = AddSubroutine(instr.flow_control.dest_offset,
                                           instr.flow_control.dest_offset +
                                               instr.flow_control.num_instructions);
                ExitMethod after_call = Scan(offset + 1, end, labels);
                return exit_method = SeriesExit(
                           ParallelExit(call.exit_method, ExitMethod::AlwaysReturn), after_call);
            }
            case OpCode::Id::IFU:
            case OpCode::Id::IFC: {
                if (instr.opcode.Value() == OpCode::Id::IFU &&
                    specialized_bool_mask.has_value()) {
                    const u32 else_offset = instr.flow_control.dest_offset;
                    const u32 endif_offset = else_offset + instr.flow_control.num_instructions;
                    if (EvalSpecializedBool(*specialized_bool_mask,
                                            instr.flow_control.bool_uniform_id, false)) {
                        auto& if_sub = AddSubroutine(offset + 1, else_offset);
                        if (if_sub.exit_method == ExitMethod::AlwaysEnd)
                            return exit_method = ExitMethod::AlwaysEnd;
                        ExitMethod after_call = Scan(endif_offset, end, labels);
                        return exit_method = SeriesExit(if_sub.exit_method, after_call);
                    }
                    if (instr.flow_control.num_instructions != 0) {
                        auto& else_sub = AddSubroutine(else_offset, endif_offset);
                        if (else_sub.exit_method == ExitMethod::AlwaysEnd)
                            return exit_method = ExitMethod::AlwaysEnd;
                        ExitMethod after_call = Scan(endif_offset, end, labels);
                        return exit_method = SeriesExit(else_sub.exit_method, after_call);
                    }
                    return exit_method = Scan(else_offset, end, labels);
                }
                auto& if_sub = AddSubroutine(offset + 1, instr.flow_control.dest_offset);
                ExitMethod else_method;
                if (instr.flow_control.num_instructions != 0) {
                    auto& else_sub = AddSubroutine(instr.flow_control.dest_offset,
                                                   instr.flow_control.dest_offset +
                                                       instr.flow_control.num_instructions);
                    else_method = else_sub.exit_method;
                } else {
                    else_method = ExitMethod::AlwaysReturn;
                }

                ExitMethod both = ParallelExit(if_sub.exit_method, else_method);
                if (both == ExitMethod::AlwaysEnd)
                    return exit_method = ExitMethod::AlwaysEnd;
                ExitMethod after_call =
                    Scan(instr.flow_control.dest_offset + instr.flow_control.num_instructions, end,
                         labels);
                return exit_method = SeriesExit(both, after_call);
            }
            default:
                break;
            }
        }
        return exit_method = ExitMethod::AlwaysReturn;
    }
};

class ShaderWriter {
public:
    // Forwards all arguments directly to libfmt.
    // Note that all formatting requirements for fmt must be
    // obeyed when using this function. (e.g. {{ must be used
    // printing the character '{' is desirable. Ditto for }} and '}',
    // etc).
    template <typename... Args>
    void AddLine(fmt::format_string<Args...> text, Args&&... args) {
        AddExpression(fmt::format(text, std::forward<Args>(args)...));
        AddNewLine();
    }

    void AddNewLine() {
        DEBUG_ASSERT(scope >= 0);
        shader_source += '\n';
    }

    std::string MoveResult() {
        return std::move(shader_source);
    }

    int scope = 0;

private:
    void AddExpression(std::string_view text) {
        if (!text.empty()) {
            shader_source.append(static_cast<std::size_t>(scope) * 4, ' ');
        }
        shader_source += text;
    }

    std::string shader_source;
};

/// An adaptor for getting swizzle pattern string from nihstro interfaces.
template <SwizzlePattern::Selector (SwizzlePattern::*getter)(int) const>
std::string GetSelectorSrc(const SwizzlePattern& pattern) {
    std::string out;
    for (int i = 0; i < 4; ++i) {
        switch ((pattern.*getter)(i)) {
        case SwizzlePattern::Selector::x:
            out += 'x';
            break;
        case SwizzlePattern::Selector::y:
            out += 'y';
            break;
        case SwizzlePattern::Selector::z:
            out += 'z';
            break;
        case SwizzlePattern::Selector::w:
            out += 'w';
            break;
        default:
            UNREACHABLE();
            return "";
        }
    }
    return out;
}

constexpr auto GetSelectorSrc1 = GetSelectorSrc<&SwizzlePattern::GetSelectorSrc1>;
constexpr auto GetSelectorSrc2 = GetSelectorSrc<&SwizzlePattern::GetSelectorSrc2>;
constexpr auto GetSelectorSrc3 = GetSelectorSrc<&SwizzlePattern::GetSelectorSrc3>;

class GLSLGenerator {
public:
    GLSLGenerator(const std::set<Subroutine>& subroutines, const ProgramCode& program_code,
                  const SwizzleData& swizzle_data, u32 main_offset,
                  const RegGetter& inputreg_getter, const RegGetter& outputreg_getter,
                  const DecompileOptions& options)
        : subroutines(subroutines), program_code(program_code), swizzle_data(swizzle_data),
          main_offset(main_offset), inputreg_getter(inputreg_getter),
          outputreg_getter(outputreg_getter), sanitize_mul(options.sanitize_mul),
          specialized_bool_mask(options.specialized_bool_mask),
          slice_outputs(options.slice_outputs), live_output_mask(options.live_output_mask) {

        // Always compute may-be-inf on the FULL unsliced program first so any
        // surviving position instruction uses identical sanitize_mul decisions
        // to the full paired vertex shader (prevents 1-ULP depth-prepass holes).
        if (sanitize_mul) {
            AnalyzeMayBeInf();
        }
        if (slice_outputs) {
            AnalyzeOutputLiveness();
        }
        Generate();
    }

    std::string MoveShaderCode() {
        return shader.MoveResult();
    }

private:
    struct InfState {
        std::uint64_t out = 0;
        std::uint64_t tmp = 0;

        bool operator==(const InfState& rhs) const noexcept {
            return out == rhs.out && tmp == rhs.tmp;
        }
        bool Merge(const InfState& rhs) noexcept {
            const std::uint64_t next_out = out | rhs.out;
            const std::uint64_t next_tmp = tmp | rhs.tmp;
            const bool changed = (next_out != out) || (next_tmp != tmp);
            out = next_out;
            tmp = next_tmp;
            return changed;
        }
    };

    static bool RegCompMayBeInf(const InfState& st, RegisterType type, u32 index, u32 comp) noexcept {
        if (comp >= 4 || index >= 16) {
            return false;
        }
        const u32 bit = index * 4 + comp;
        if (type == RegisterType::Output) {
            return ((st.out >> bit) & 1ULL) != 0ULL;
        }
        if (type == RegisterType::Temporary) {
            return ((st.tmp >> bit) & 1ULL) != 0ULL;
        }
        return false;
    }

    static void SetRegCompMayBeInf(InfState& st, RegisterType type, u32 index, u32 comp, bool inf) noexcept {
        if (comp >= 4 || index >= 16) {
            return;
        }
        const std::uint64_t mask = 1ULL << (index * 4 + comp);
        if (type == RegisterType::Output) {
            if (inf) st.out |= mask;
            else st.out &= ~mask;
        } else if (type == RegisterType::Temporary) {
            if (inf) st.tmp |= mask;
            else st.tmp &= ~mask;
        }
    }

    static u32 SelectorComp(const SwizzlePattern& swiz, int src_num, u32 lane) noexcept {
        const auto sel = src_num == 1 ? swiz.GetSelectorSrc1(static_cast<int>(lane))
                       : src_num == 2 ? swiz.GetSelectorSrc2(static_cast<int>(lane))
                                      : swiz.GetSelectorSrc3(static_cast<int>(lane));
        switch (sel) {
        case SwizzlePattern::Selector::x: return 0;
        case SwizzlePattern::Selector::y: return 1;
        case SwizzlePattern::Selector::z: return 2;
        case SwizzlePattern::Selector::w: return 3;
        default: return 0;
        }
    }

    static bool SwizzledSrcMayBeInf(const InfState& st, const SourceRegister& reg,
                                    const SwizzlePattern& swiz, int src_num, u32 lanes) noexcept {
        const auto type = reg.GetRegisterType();
        if (type != RegisterType::Output && type != RegisterType::Temporary) {
            return false;
        }
        const u32 idx = static_cast<u32>(reg.GetIndex());
        for (u32 c = 0; c < lanes; ++c) {
            if (RegCompMayBeInf(st, type, idx, SelectorComp(swiz, src_num, c))) {
                return true;
            }
        }
        return false;
    }

    InfState StepInstructionInf(u32 offset, InfState st) const noexcept {
        if (offset >= PROGRAM_END) {
            return st;
        }
        const Instruction instr = {program_code[offset]};
        const auto info = instr.opcode.Value().GetInfo();
        const std::size_t swizzle_offset =
            info.type == OpCode::Type::MultiplyAdd ? instr.mad.operand_desc_id
                                                   : instr.common.operand_desc_id;
        if (swizzle_offset >= swizzle_data.size()) {
            return st;
        }
        const SwizzlePattern swiz = {swizzle_data[swizzle_offset]};

        if (info.type == OpCode::Type::Arithmetic) {
            const bool inv = (0 != (info.subtype & OpCode::Info::SrcInversed));
            const SourceRegister s1 = instr.common.GetSrc1(inv);
            const SourceRegister s2 = instr.common.GetSrc2(inv);
            const DestRegister dst = instr.common.dest.Value();
            const auto dst_type = dst.GetRegisterType();
            const u32 dst_idx = static_cast<u32>(dst.GetIndex());
            const OpCode::Id op = instr.opcode.Value().EffectiveOpCode();

            switch (op) {
            case OpCode::Id::RCP:
            case OpCode::Id::RSQ:
            case OpCode::Id::EX2:
            case OpCode::Id::LG2:
                for (u32 c = 0; c < 4; ++c) {
                    if (swiz.DestComponentEnabled(static_cast<int>(c))) {
                        SetRegCompMayBeInf(st, dst_type, dst_idx, c, true);
                    }
                }
                break;
            case OpCode::Id::MOV:
            case OpCode::Id::FLR: {
                InfState next = st;
                for (u32 c = 0; c < 4; ++c) {
                    if (swiz.DestComponentEnabled(static_cast<int>(c))) {
                        const bool inf = RegCompMayBeInf(
                            st, s1.GetRegisterType(), static_cast<u32>(s1.GetIndex()),
                            SelectorComp(swiz, 1, c));
                        SetRegCompMayBeInf(next, dst_type, dst_idx, c, inf);
                    }
                }
                st = next;
                break;
            }
            case OpCode::Id::ADD:
            case OpCode::Id::MUL:
            case OpCode::Id::MAX:
            case OpCode::Id::MIN: {
                InfState next = st;
                for (u32 c = 0; c < 4; ++c) {
                    if (swiz.DestComponentEnabled(static_cast<int>(c))) {
                        const bool inf =
                            RegCompMayBeInf(st, s1.GetRegisterType(), static_cast<u32>(s1.GetIndex()),
                                            SelectorComp(swiz, 1, c)) ||
                            RegCompMayBeInf(st, s2.GetRegisterType(), static_cast<u32>(s2.GetIndex()),
                                            SelectorComp(swiz, 2, c));
                        SetRegCompMayBeInf(next, dst_type, dst_idx, c, inf);
                    }
                }
                st = next;
                break;
            }
            case OpCode::Id::DP3: {
                const bool inf = SwizzledSrcMayBeInf(st, s1, swiz, 1, 3) ||
                                 SwizzledSrcMayBeInf(st, s2, swiz, 2, 3);
                for (u32 c = 0; c < 4; ++c) {
                    if (swiz.DestComponentEnabled(static_cast<int>(c))) {
                        SetRegCompMayBeInf(st, dst_type, dst_idx, c, inf);
                    }
                }
                break;
            }
            case OpCode::Id::DP4: {
                const bool inf = SwizzledSrcMayBeInf(st, s1, swiz, 1, 4) ||
                                 SwizzledSrcMayBeInf(st, s2, swiz, 2, 4);
                for (u32 c = 0; c < 4; ++c) {
                    if (swiz.DestComponentEnabled(static_cast<int>(c))) {
                        SetRegCompMayBeInf(st, dst_type, dst_idx, c, inf);
                    }
                }
                break;
            }
            case OpCode::Id::DPH:
            case OpCode::Id::DPHI: {
                const bool inf = SwizzledSrcMayBeInf(st, s1, swiz, 1, 3) ||
                                 SwizzledSrcMayBeInf(st, s2, swiz, 2, 4);
                for (u32 c = 0; c < 4; ++c) {
                    if (swiz.DestComponentEnabled(static_cast<int>(c))) {
                        SetRegCompMayBeInf(st, dst_type, dst_idx, c, inf);
                    }
                }
                break;
            }
            case OpCode::Id::SGE:
            case OpCode::Id::SGEI:
            case OpCode::Id::SLT:
            case OpCode::Id::SLTI:
                for (u32 c = 0; c < 4; ++c) {
                    if (swiz.DestComponentEnabled(static_cast<int>(c))) {
                        SetRegCompMayBeInf(st, dst_type, dst_idx, c, false);
                    }
                }
                break;
            default:
                break;
            }
        } else if (info.type == OpCode::Type::MultiplyAdd) {
            const OpCode::Id op = instr.opcode.Value().EffectiveOpCode();
            if ((op == OpCode::Id::MAD || op == OpCode::Id::MADI) && instr.mad.dest.Value() < 0x20) {
                const bool inv = (op == OpCode::Id::MADI);
                const SourceRegister s1 = instr.mad.GetSrc1(inv);
                const SourceRegister s2 = instr.mad.GetSrc2(inv);
                const SourceRegister s3 = instr.mad.GetSrc3(inv);
                const DestRegister dst = instr.mad.dest.Value();
                const auto dst_type = dst.GetRegisterType();
                const u32 dst_idx = static_cast<u32>(dst.GetIndex());
                InfState next = st;
                for (u32 c = 0; c < 4; ++c) {
                    if (swiz.DestComponentEnabled(static_cast<int>(c))) {
                        const bool inf =
                            RegCompMayBeInf(st, s1.GetRegisterType(), static_cast<u32>(s1.GetIndex()),
                                            SelectorComp(swiz, 1, c)) ||
                            RegCompMayBeInf(st, s2.GetRegisterType(), static_cast<u32>(s2.GetIndex()),
                                            SelectorComp(swiz, 2, c)) ||
                            RegCompMayBeInf(st, s3.GetRegisterType(), static_cast<u32>(s3.GetIndex()),
                                            SelectorComp(swiz, 3, c));
                        SetRegCompMayBeInf(next, dst_type, dst_idx, c, inf);
                    }
                }
                st = next;
            }
        }
        return st;
    }

    void AnalyzeMayBeInf() {
        std::map<std::pair<u32, u32>, InfState> sub_in;
        std::map<std::pair<u32, u32>, InfState> sub_out;
        sub_in[{main_offset, PROGRAM_END}] = InfState{};

        bool changed = true;
        while (changed) {
            changed = false;
            for (const auto& sub : subroutines) {
                const auto key = std::make_pair(sub.begin, sub.end);
                auto in_it = sub_in.find(key);
                if (in_it == sub_in.end()) {
                    continue;
                }
                const u32 limit = sub.begin > sub.end ? PROGRAM_END : sub.end;
                changed |= pc_inf_state[sub.begin].Merge(in_it->second);

                for (u32 pc = sub.begin; pc < limit;) {
                    const InfState cur = pc_inf_state[pc];
                    const Instruction instr = {program_code[pc]};
                    const OpCode::Id op = instr.opcode.Value();
                    if (op == OpCode::Id::END) {
                        break;
                    }
                    if (op == OpCode::Id::JMPC || op == OpCode::Id::JMPU) {
                        const u32 target = instr.flow_control.dest_offset.Value();
                        if (op == OpCode::Id::JMPU && specialized_bool_mask.has_value()) {
                            const bool invert_test = (instr.flow_control.num_instructions & 1) != 0;
                            if (EvalSpecializedBool(*specialized_bool_mask,
                                                    instr.flow_control.bool_uniform_id,
                                                    invert_test)) {
                                if (target < PROGRAM_END) {
                                    changed |= pc_inf_state[target].Merge(cur);
                                }
                            } else {
                                if (pc + 1 < limit) {
                                    changed |= pc_inf_state[pc + 1].Merge(cur);
                                } else {
                                    changed |= sub_out[key].Merge(cur);
                                }
                            }
                            ++pc;
                            continue;
                        }
                        if (target < PROGRAM_END) {
                            changed |= pc_inf_state[target].Merge(cur);
                        }
                        if (pc + 1 < limit) {
                            changed |= pc_inf_state[pc + 1].Merge(cur);
                        } else {
                            changed |= sub_out[key].Merge(cur);
                        }
                        ++pc;
                        continue;
                    }
                    if (op == OpCode::Id::CALL || op == OpCode::Id::CALLC || op == OpCode::Id::CALLU) {
                        bool unconditional_call = (op == OpCode::Id::CALL);
                        if (op == OpCode::Id::CALLU && specialized_bool_mask.has_value()) {
                            if (!EvalSpecializedBool(*specialized_bool_mask,
                                                     instr.flow_control.bool_uniform_id, false)) {
                                if (pc + 1 < limit) {
                                    changed |= pc_inf_state[pc + 1].Merge(cur);
                                } else {
                                    changed |= sub_out[key].Merge(cur);
                                }
                                ++pc;
                                continue;
                            }
                            unconditional_call = true;
                        }
                        const u32 cb = instr.flow_control.dest_offset.Value();
                        const u32 ce = cb + instr.flow_control.num_instructions.Value();
                        const auto* callee = FindSubroutine(cb, ce);
                        if (callee == nullptr) {
                            ++pc;
                            continue;
                        }
                        const auto ckey = std::make_pair(cb, ce);
                        const auto [cit, cinserted] = sub_in.try_emplace(ckey, cur);
                        changed |= cinserted || cit->second.Merge(cur);
                        InfState after = sub_out[ckey];
                        if (!unconditional_call) {
                            after.Merge(cur);
                        }
                        if (unconditional_call && callee->exit_method == ExitMethod::AlwaysEnd) {
                            ++pc;
                            continue;
                        }
                        if (pc + 1 < limit) {
                            changed |= pc_inf_state[pc + 1].Merge(after);
                        } else {
                            changed |= sub_out[key].Merge(after);
                        }
                        ++pc;
                        continue;
                    }
                    if (op == OpCode::Id::IFC || op == OpCode::Id::IFU) {
                        const u32 if_b = pc + 1;
                        const u32 else_b = instr.flow_control.dest_offset.Value();
                        const u32 endif_b = else_b + instr.flow_control.num_instructions.Value();
                        if (op == OpCode::Id::IFU && specialized_bool_mask.has_value()) {
                            if (EvalSpecializedBool(*specialized_bool_mask,
                                                    instr.flow_control.bool_uniform_id, false)) {
                                const auto* if_sub = FindSubroutine(if_b, else_b);
                                if (if_sub != nullptr) {
                                    const auto tkey = std::make_pair(if_b, else_b);
                                    const auto [tit, tinserted] = sub_in.try_emplace(tkey, cur);
                                    changed |= tinserted || tit->second.Merge(cur);
                                    if (if_sub->exit_method != ExitMethod::AlwaysEnd) {
                                        if (endif_b < limit) {
                                            changed |= pc_inf_state[endif_b].Merge(sub_out[tkey]);
                                        } else {
                                            changed |= sub_out[key].Merge(sub_out[tkey]);
                                        }
                                    }
                                }
                            } else if (instr.flow_control.num_instructions != 0) {
                                const auto* else_sub = FindSubroutine(else_b, endif_b);
                                if (else_sub != nullptr) {
                                    const auto ekey = std::make_pair(else_b, endif_b);
                                    const auto [eit, einserted] = sub_in.try_emplace(ekey, cur);
                                    changed |= einserted || eit->second.Merge(cur);
                                    if (else_sub->exit_method != ExitMethod::AlwaysEnd) {
                                        if (endif_b < limit) {
                                            changed |= pc_inf_state[endif_b].Merge(sub_out[ekey]);
                                        } else {
                                            changed |= sub_out[key].Merge(sub_out[ekey]);
                                        }
                                    }
                                }
                            } else {
                                if (endif_b < limit) {
                                    changed |= pc_inf_state[endif_b].Merge(cur);
                                } else {
                                    changed |= sub_out[key].Merge(cur);
                                }
                            }
                            pc = endif_b;
                            continue;
                        }
                        const auto* if_sub = FindSubroutine(if_b, else_b);
                        if (if_sub == nullptr) {
                            pc = endif_b;
                            continue;
                        }
                        const auto tkey = std::make_pair(if_b, else_b);
                        const auto [tit, tinserted] = sub_in.try_emplace(tkey, cur);
                        changed |= tinserted || tit->second.Merge(cur);
                        InfState after{};
                        if (if_sub->exit_method != ExitMethod::AlwaysEnd) {
                            after.Merge(sub_out[tkey]);
                        }
                        bool both_end = (if_sub->exit_method == ExitMethod::AlwaysEnd);
                        if (instr.flow_control.num_instructions != 0) {
                            const auto* else_sub = FindSubroutine(else_b, endif_b);
                            if (else_sub != nullptr) {
                                const auto ekey = std::make_pair(else_b, endif_b);
                                const auto [eit, einserted] = sub_in.try_emplace(ekey, cur);
                                changed |= einserted || eit->second.Merge(cur);
                                if (else_sub->exit_method != ExitMethod::AlwaysEnd) {
                                    after.Merge(sub_out[ekey]);
                                    both_end = false;
                                }
                            }
                        } else {
                            after.Merge(cur);
                            both_end = false;
                        }
                        if (both_end) {
                            pc = endif_b;
                            continue;
                        }
                        if (endif_b < limit) {
                            changed |= pc_inf_state[endif_b].Merge(after);
                        } else {
                            changed |= sub_out[key].Merge(after);
                        }
                        pc = endif_b;
                        continue;
                    }
                    if (op == OpCode::Id::LOOP) {
                        const u32 lb = pc + 1;
                        const u32 le = instr.flow_control.dest_offset.Value() + 1;
                        const auto* loop_sub = FindSubroutine(lb, le);
                        if (loop_sub == nullptr) {
                            pc = le;
                            continue;
                        }
                        const auto lkey = std::make_pair(lb, le);
                        const auto [lit, linserted] = sub_in.try_emplace(lkey, cur);
                        changed |= linserted || lit->second.Merge(cur);
                        if (loop_sub->exit_method != ExitMethod::AlwaysEnd) {
                            // Loop body output feeds back into next iteration AND loop exit
                            changed |= sub_in[lkey].Merge(sub_out[lkey]);
                            if (le < limit) {
                                changed |= pc_inf_state[le].Merge(sub_out[lkey]);
                            } else {
                                changed |= sub_out[key].Merge(sub_out[lkey]);
                            }
                        } else {
                            pc = le;
                            continue;
                        }
                        pc = le;
                        continue;
                    }
                    const InfState next = StepInstructionInf(pc, cur);
                    if (pc + 1 < limit) {
                        changed |= pc_inf_state[pc + 1].Merge(next);
                    } else {
                        changed |= sub_out[key].Merge(next);
                    }
                    ++pc;
                }
            }
        }
    }

    struct LiveState {
        std::uint64_t out = 0;
        std::uint64_t tmp = 0;
        // Bit 0: a0.x, Bit 1: a0.y, Bit 2: aL (loop counter), Bit 3: cmp.x, Bit 4: cmp.y
        std::uint8_t extra = 0;

        static constexpr std::uint8_t kAddrX = 0x01U;
        static constexpr std::uint8_t kAddrY = 0x02U;
        static constexpr std::uint8_t kAddrL = 0x04U;
        static constexpr std::uint8_t kCmpX = 0x08U;
        static constexpr std::uint8_t kCmpY = 0x10U;

        bool operator==(const LiveState& rhs) const noexcept {
            return out == rhs.out && tmp == rhs.tmp && extra == rhs.extra;
        }
        bool Merge(const LiveState& rhs) noexcept {
            const std::uint64_t no = out | rhs.out;
            const std::uint64_t nt = tmp | rhs.tmp;
            const std::uint8_t ne = static_cast<std::uint8_t>(extra | rhs.extra);
            const bool changed = (no != out) || (nt != tmp) || (ne != extra);
            out = no;
            tmp = nt;
            extra = ne;
            return changed;
        }
    };

    struct StmtInfo {
        u32 pc = 0U;
        u32 fallthrough_pc = 0U;
        bool has_fallthrough = false;
    };

    struct SubLiveness {
        std::vector<StmtInfo> stmts;
        std::map<u32, std::size_t> pc_to_stmt;
        std::vector<LiveState> stmt_live_in;
        std::vector<bool> stmt_live;
        LiveState live_out{};
        LiveState live_in{};
        bool has_live_work = false;
    };

    static void AddSourceUse(LiveState& st, const SourceRegister& reg, u32 addr_reg_idx,
                             const SwizzlePattern& swiz, int src_num, u8 lane_mask) noexcept {
        if (lane_mask == 0U) {
            return;
        }
        const auto type = reg.GetRegisterType();
        if (type == RegisterType::Temporary) {
            const u32 idx = static_cast<u32>(reg.GetIndex());
            if (idx < 16U) {
                for (u32 c = 0U; c < 4U; ++c) {
                    if ((lane_mask & (1U << c)) != 0U) {
                        const u32 comp = SelectorComp(swiz, src_num, c);
                        st.tmp |= std::uint64_t{1} << (idx * 4U + comp);
                    }
                }
            }
        } else if (type == RegisterType::FloatUniform && addr_reg_idx != 0U) {
            if (addr_reg_idx == 1U) {
                st.extra |= LiveState::kAddrX;
            } else if (addr_reg_idx == 2U) {
                st.extra |= LiveState::kAddrY;
            } else if (addr_reg_idx == 3U) {
                st.extra |= LiveState::kAddrL;
            }
        }
    }

    static std::uint8_t ConditionReadBits(Instruction::FlowControlType flow_control,
                                          bool& bail_out) noexcept {
        using Op = Instruction::FlowControlType::Op;
        switch (flow_control.op) {
        case Op::JustX:
            return LiveState::kCmpX;
        case Op::JustY:
            return LiveState::kCmpY;
        case Op::Or:
        case Op::And:
            return static_cast<std::uint8_t>(LiveState::kCmpX | LiveState::kCmpY);
        default:
            bail_out = true;
            return static_cast<std::uint8_t>(LiveState::kCmpX | LiveState::kCmpY);
        }
    }

    static u8 DestLiveLanesAndKill(LiveState& st, const DestRegister& dst,
                                   const SwizzlePattern& swiz) noexcept {
        const auto type = dst.GetRegisterType();
        const u32 idx = static_cast<u32>(dst.GetIndex());
        if (idx >= 16U || (type != RegisterType::Output && type != RegisterType::Temporary)) {
            return 0U;
        }
        std::uint64_t& word = (type == RegisterType::Output) ? st.out : st.tmp;
        u8 live_lanes = 0U;
        std::uint64_t kill_mask = 0ULL;
        for (u32 c = 0U; c < 4U; ++c) {
            if (swiz.DestComponentEnabled(static_cast<int>(c))) {
                const std::uint64_t bit = std::uint64_t{1} << (idx * 4U + c);
                if ((word & bit) != 0ULL) {
                    live_lanes |= static_cast<u8>(1U << c);
                }
                kill_mask |= bit;
            }
        }
        if (live_lanes != 0U) {
            word &= ~kill_mask;
        }
        return live_lanes;
    }

    LiveState TransferSimpleInstrBack(u32 offset, const LiveState& live_out, bool& is_live,
                                      bool& bail_out) const noexcept {
        is_live = false;
        if (offset >= PROGRAM_END) {
            bail_out = true;
            return live_out;
        }
        const Instruction instr = {program_code[offset]};
        const auto& info = instr.opcode.Value().GetInfo();
        if (info.type == OpCode::Type::Arithmetic) {
            const std::size_t swiz_off = instr.common.operand_desc_id;
            if (swiz_off >= swizzle_data.size()) {
                bail_out = true;
                return live_out;
            }
            const SwizzlePattern swiz = {swizzle_data[swiz_off]};
            const bool inv = (0 != (info.subtype & OpCode::Info::SrcInversed));
            const bool has_src2 = (0 != (info.subtype & OpCode::Info::Src2));
            const SourceRegister s1 = instr.common.GetSrc1(inv);
            const SourceRegister s2 = instr.common.GetSrc2(inv);
            const u32 s1_addr = (!inv) ? static_cast<u32>(instr.common.address_register_index) : 0U;
            const u32 s2_addr = inv ? static_cast<u32>(instr.common.address_register_index) : 0U;
            const DestRegister dst = instr.common.dest.Value();
            const OpCode::Id op = instr.opcode.Value().EffectiveOpCode();

            LiveState live_in = live_out;
            switch (op) {
            case OpCode::Id::ADD:
            case OpCode::Id::MUL:
            case OpCode::Id::FLR:
            case OpCode::Id::MAX:
            case OpCode::Id::MIN:
            case OpCode::Id::MOV:
            case OpCode::Id::SGE:
            case OpCode::Id::SGEI:
            case OpCode::Id::SLT:
            case OpCode::Id::SLTI: {
                const u8 lanes = DestLiveLanesAndKill(live_in, dst, swiz);
                if (lanes == 0U) {
                    return live_out;
                }
                is_live = true;
                AddSourceUse(live_in, s1, s1_addr, swiz, 1, lanes);
                if (has_src2) {
                    AddSourceUse(live_in, s2, s2_addr, swiz, 2, lanes);
                }
                return live_in;
            }
            case OpCode::Id::DP3:
            case OpCode::Id::DP4:
            case OpCode::Id::DPH:
            case OpCode::Id::DPHI: {
                const u8 lanes = DestLiveLanesAndKill(live_in, dst, swiz);
                if (lanes == 0U) {
                    return live_out;
                }
                is_live = true;
                const u8 s1_lanes = (op == OpCode::Id::DP4) ? 0x0FU : 0x07U;
                const u8 s2_lanes = (op == OpCode::Id::DP3) ? 0x07U : 0x0FU;
                AddSourceUse(live_in, s1, s1_addr, swiz, 1, s1_lanes);
                AddSourceUse(live_in, s2, s2_addr, swiz, 2, s2_lanes);
                return live_in;
            }
            case OpCode::Id::RCP:
            case OpCode::Id::RSQ:
            case OpCode::Id::EX2:
            case OpCode::Id::LG2: {
                const u8 lanes = DestLiveLanesAndKill(live_in, dst, swiz);
                if (lanes == 0U) {
                    return live_out;
                }
                is_live = true;
                AddSourceUse(live_in, s1, s1_addr, swiz, 1, 0x01U);
                return live_in;
            }
            case OpCode::Id::MOVA: {
                const std::uint8_t write_a0 =
                    static_cast<std::uint8_t>((swiz.DestComponentEnabled(0) ? LiveState::kAddrX : 0U) |
                                              (swiz.DestComponentEnabled(1) ? LiveState::kAddrY : 0U));
                const std::uint8_t live_a0 = static_cast<std::uint8_t>(write_a0 & live_out.extra);
                if (live_a0 == 0U) {
                    return live_out;
                }
                is_live = true;
                live_in.extra = static_cast<std::uint8_t>(live_in.extra & ~write_a0);
                AddSourceUse(live_in, s1, s1_addr, swiz, 1, live_a0);
                return live_in;
            }
            case OpCode::Id::CMP: {
                using CompareOp = Instruction::Common::CompareOpType::Op;
                const auto valid_cmp = [](CompareOp c) noexcept {
                    return c == CompareOp::Equal || c == CompareOp::NotEqual ||
                           c == CompareOp::LessThan || c == CompareOp::LessEqual ||
                           c == CompareOp::GreaterThan || c == CompareOp::GreaterEqual;
                };
                if (!valid_cmp(instr.common.compare_op.x.Value()) ||
                    !valid_cmp(instr.common.compare_op.y.Value())) {
                    bail_out = true;
                    return live_out;
                }
                const std::uint8_t live_cmp =
                    static_cast<std::uint8_t>(live_out.extra & (LiveState::kCmpX | LiveState::kCmpY));
                if (live_cmp == 0U) {
                    return live_out;
                }
                is_live = true;
                live_in.extra =
                    static_cast<std::uint8_t>(live_in.extra & ~(LiveState::kCmpX | LiveState::kCmpY));
                const u8 lanes = static_cast<u8>(
                    ((live_cmp & LiveState::kCmpX) != 0U ? 0x01U : 0U) |
                    ((live_cmp & LiveState::kCmpY) != 0U ? 0x02U : 0U));
                AddSourceUse(live_in, s1, s1_addr, swiz, 1, lanes);
                AddSourceUse(live_in, s2, s2_addr, swiz, 2, lanes);
                return live_in;
            }
            default:
                bail_out = true;
                return live_out;
            }
        }
        if (info.type == OpCode::Type::MultiplyAdd) {
            const OpCode::Id op = instr.opcode.Value().EffectiveOpCode();
            if (op != OpCode::Id::MAD && op != OpCode::Id::MADI) {
                bail_out = true;
                return live_out;
            }
            const std::size_t swiz_off = instr.mad.operand_desc_id;
            if (swiz_off >= swizzle_data.size()) {
                bail_out = true;
                return live_out;
            }
            if (instr.mad.dest.Value() >= 0x20U) {
                return live_out;
            }
            const SwizzlePattern swiz = {swizzle_data[swiz_off]};
            const bool inv = (op == OpCode::Id::MADI);
            const SourceRegister s1 = instr.mad.GetSrc1(inv);
            const SourceRegister s2 = instr.mad.GetSrc2(inv);
            const SourceRegister s3 = instr.mad.GetSrc3(inv);
            const u32 s2_addr = (!inv) ? static_cast<u32>(instr.mad.address_register_index) : 0U;
            const u32 s3_addr = inv ? static_cast<u32>(instr.mad.address_register_index) : 0U;
            LiveState live_in = live_out;
            const u8 lanes = DestLiveLanesAndKill(live_in, instr.mad.dest.Value(), swiz);
            if (lanes == 0U) {
                return live_out;
            }
            is_live = true;
            AddSourceUse(live_in, s1, 0U, swiz, 1, lanes);
            AddSourceUse(live_in, s2, s2_addr, swiz, 2, lanes);
            AddSourceUse(live_in, s3, s3_addr, swiz, 3, lanes);
            return live_in;
        }
        if (instr.opcode.Value() == OpCode::Id::NOP) {
            return live_out;
        }
        // Any other unhandled opcode (EMIT, SETEMIT, BREAK, BREAKC, unknown): bail out cleanly.
        bail_out = true;
        return live_out;
    }

    void AnalyzeOutputLiveness() {
        sub_liveness.clear();
        slicing_active = false;
        if (live_output_mask == 0ULL) {
            return;
        }
        bool bail_out = false;
        // 1. Validate all subroutines and partition each subroutine's reachable
        //    top-level segments (starting at sub.begin and each jump label in
        //    sub.labels, stopping each segment at END / unconditional AlwaysEnd /
        //    unconditional specialized JMPU so we never walk past END into
        //    unrelated program memory or zero padding).
        for (const auto& sub : subroutines) {
            if (sub.exit_method == ExitMethod::Undetermined || sub.begin > sub.end ||
                sub.end > PROGRAM_END) {
                bail_out = true;
                break;
            }
            for (const u32 label : sub.labels) {
                if (label < sub.begin || label > sub.end) {
                    bail_out = true;
                    break;
                }
            }
            if (bail_out) {
                break;
            }
            std::set<u32> seg_starts = sub.labels;
            seg_starts.erase(sub.end);
            seg_starts.insert(sub.begin);
            auto& sl = sub_liveness[std::make_pair(sub.begin, sub.end)];
            for (auto seg_it = seg_starts.begin(); seg_it != seg_starts.end(); ++seg_it) {
                const u32 seg_begin = *seg_it;
                auto next_seg_it = std::next(seg_it);
                const u32 seg_end = (next_seg_it == seg_starts.end()) ? sub.end : *next_seg_it;
                for (u32 pc = seg_begin; pc < seg_end && pc < PROGRAM_END;) {
                    const Instruction instr = {program_code[pc]};
                    const OpCode::Id op = instr.opcode.Value();
                    if (op == OpCode::Id::EMIT || op == OpCode::Id::SETEMIT ||
                        op == OpCode::Id::BREAK || op == OpCode::Id::BREAKC) {
                        bail_out = true;
                        break;
                    }
                    u32 next_pc = pc + 1U;
                    bool falls_through = true;
                    if (op == OpCode::Id::END) {
                        falls_through = false;
                    } else if (op == OpCode::Id::JMPU && specialized_bool_mask.has_value()) {
                        const bool invert = (instr.flow_control.num_instructions & 1U) != 0U;
                        if (EvalSpecializedBool(*specialized_bool_mask,
                                                instr.flow_control.bool_uniform_id, invert)) {
                            falls_through = false;
                        }
                    } else if (op == OpCode::Id::CALL ||
                               (op == OpCode::Id::CALLU && specialized_bool_mask.has_value() &&
                                EvalSpecializedBool(*specialized_bool_mask,
                                                    instr.flow_control.bool_uniform_id, false))) {
                        const u32 cb = instr.flow_control.dest_offset.Value();
                        const u32 ce = cb + instr.flow_control.num_instructions.Value();
                        const auto* callee = FindSubroutine(cb, ce);
                        if (callee == nullptr) {
                            bail_out = true;
                            break;
                        }
                        if (callee->exit_method == ExitMethod::AlwaysEnd) {
                            falls_through = false;
                        }
                    } else if (op == OpCode::Id::IFC || op == OpCode::Id::IFU) {
                        const u32 else_b = instr.flow_control.dest_offset.Value();
                        const u32 endif_b = else_b + instr.flow_control.num_instructions.Value();
                        if (else_b <= pc || endif_b > sub.end) {
                            bail_out = true;
                            break;
                        }
                        auto lit = sub.labels.upper_bound(pc);
                        if (lit != sub.labels.end() && *lit < endif_b) {
                            bail_out = true;
                            break;
                        }
                        next_pc = endif_b;
                        if (op == OpCode::Id::IFU && specialized_bool_mask.has_value()) {
                            if (EvalSpecializedBool(*specialized_bool_mask,
                                                    instr.flow_control.bool_uniform_id, false)) {
                                const auto* if_sub = FindSubroutine(pc + 1U, else_b);
                                if (if_sub == nullptr) {
                                    bail_out = true;
                                    break;
                                }
                                if (if_sub->exit_method == ExitMethod::AlwaysEnd) {
                                    falls_through = false;
                                }
                            } else if (instr.flow_control.num_instructions.Value() != 0U) {
                                const auto* else_sub = FindSubroutine(else_b, endif_b);
                                if (else_sub == nullptr) {
                                    bail_out = true;
                                    break;
                                }
                                if (else_sub->exit_method == ExitMethod::AlwaysEnd) {
                                    falls_through = false;
                                }
                            }
                        } else if (instr.flow_control.num_instructions.Value() != 0U) {
                            const auto* if_sub = FindSubroutine(pc + 1U, else_b);
                            const auto* else_sub = FindSubroutine(else_b, endif_b);
                            if (if_sub == nullptr || else_sub == nullptr) {
                                bail_out = true;
                                break;
                            }
                            if (if_sub->exit_method == ExitMethod::AlwaysEnd &&
                                else_sub->exit_method == ExitMethod::AlwaysEnd) {
                                falls_through = false;
                            }
                        }
                    } else if (op == OpCode::Id::LOOP) {
                        const u32 le = instr.flow_control.dest_offset.Value() + 1U;
                        if (le <= pc || le > sub.end) {
                            bail_out = true;
                            break;
                        }
                        auto lit = sub.labels.upper_bound(pc);
                        if (lit != sub.labels.end() && *lit < le) {
                            bail_out = true;
                            break;
                        }
                        const auto* loop_sub = FindSubroutine(pc + 1U, le);
                        if (loop_sub == nullptr) {
                            bail_out = true;
                            break;
                        }
                        next_pc = le;
                        if (loop_sub->exit_method == ExitMethod::AlwaysEnd) {
                            falls_through = false;
                        }
                    }
                    const std::size_t stmt_idx = sl.stmts.size();
                    sl.stmts.push_back(StmtInfo{pc, next_pc, falls_through});
                    sl.pc_to_stmt.emplace(pc, stmt_idx);
                    if (!falls_through) {
                        break;
                    }
                    pc = next_pc;
                }
                if (bail_out) {
                    break;
                }
            }
            if (bail_out) {
                break;
            }
            sl.stmt_live_in.assign(sl.stmts.size(), LiveState{});
            sl.stmt_live.assign(sl.stmts.size(), false);
        }
        if (bail_out) {
            sub_liveness.clear();
            return;
        }

        // 2. Fixed-point interprocedural backward liveness per subroutine instance.
        const LiveState exit_seed{live_output_mask, 0ULL, 0U};
        bool changed = true;
        constexpr u32 kMaxFixpointIters = 128U;
        u32 iter = 0U;
        while (changed && !bail_out && iter < kMaxFixpointIters) {
            changed = false;
            ++iter;
            for (const auto& sub : subroutines) {
                const auto key = std::make_pair(sub.begin, sub.end);
                auto& sl = sub_liveness.at(key);
                bool any_live = false;
                for (std::size_t si = sl.stmts.size(); si > 0U; --si) {
                    const std::size_t s = si - 1U;
                    const StmtInfo& stmt = sl.stmts[s];
                    const u32 pc = stmt.pc;
                    LiveState live_after{};
                    if (stmt.has_fallthrough) {
                        if (stmt.fallthrough_pc == sub.end) {
                            live_after = sl.live_out;
                        } else {
                            const auto fit = sl.pc_to_stmt.find(stmt.fallthrough_pc);
                            if (fit == sl.pc_to_stmt.end()) {
                                bail_out = true;
                                break;
                            }
                            live_after = sl.stmt_live_in[fit->second];
                        }
                    }
                    const Instruction instr = {program_code[pc]};
                    const OpCode::Id op = instr.opcode.Value();
                    LiveState in_st = live_after;
                    bool is_live = false;

                    if (op == OpCode::Id::END) {
                        in_st = exit_seed;
                        is_live = true;
                    } else if (op == OpCode::Id::JMPC || op == OpCode::Id::JMPU) {
                        const u32 target = instr.flow_control.dest_offset.Value();
                        LiveState target_live{};
                        auto lookup_target = [&](LiveState& out_target) -> bool {
                            if (target == sub.end) {
                                out_target = sl.live_out;
                                return true;
                            }
                            const auto tit = sl.pc_to_stmt.find(target);
                            if (tit == sl.pc_to_stmt.end()) {
                                return false;
                            }
                            out_target = sl.stmt_live_in[tit->second];
                            return true;
                        };
                        if (op == OpCode::Id::JMPU && specialized_bool_mask.has_value()) {
                            const bool invert = (instr.flow_control.num_instructions & 1U) != 0U;
                            if (EvalSpecializedBool(*specialized_bool_mask,
                                                    instr.flow_control.bool_uniform_id, invert)) {
                                if (!lookup_target(target_live)) {
                                    bail_out = true;
                                    break;
                                }
                                in_st = target_live;
                                is_live = true;
                            } else {
                                in_st = live_after;
                                is_live = false;
                            }
                        } else {
                            if (!lookup_target(target_live)) {
                                bail_out = true;
                                break;
                            }
                            in_st = live_after;
                            in_st.Merge(target_live);
                            if (op == OpCode::Id::JMPC) {
                                in_st.extra |= ConditionReadBits(instr.flow_control, bail_out);
                            }
                            is_live = true;
                        }
                    } else if (op == OpCode::Id::CALL || op == OpCode::Id::CALLC ||
                               op == OpCode::Id::CALLU) {
                        bool unconditional = (op == OpCode::Id::CALL);
                        bool skipped_const = false;
                        if (op == OpCode::Id::CALLU && specialized_bool_mask.has_value()) {
                            if (!EvalSpecializedBool(*specialized_bool_mask,
                                                     instr.flow_control.bool_uniform_id, false)) {
                                skipped_const = true;
                            } else {
                                unconditional = true;
                            }
                        }
                        if (!skipped_const) {
                            const u32 cb = instr.flow_control.dest_offset.Value();
                            const u32 ce = cb + instr.flow_control.num_instructions.Value();
                            const auto* callee = FindSubroutine(cb, ce);
                            if (callee == nullptr) {
                                bail_out = true;
                                break;
                            }
                            auto& csl = sub_liveness.at(std::make_pair(cb, ce));
                            if (callee->exit_method != ExitMethod::AlwaysEnd) {
                                changed |= csl.live_out.Merge(live_after);
                            }
                            const bool callee_live =
                                callee->exit_method != ExitMethod::AlwaysReturn || csl.has_live_work;
                            if (callee_live) {
                                is_live = true;
                                if (unconditional) {
                                    in_st = csl.live_in;
                                } else {
                                    in_st = live_after;
                                    in_st.Merge(csl.live_in);
                                    if (op == OpCode::Id::CALLC) {
                                        in_st.extra |= ConditionReadBits(instr.flow_control, bail_out);
                                    }
                                }
                            } else {
                                is_live = false;
                                in_st = live_after;
                            }
                        }
                    } else if (op == OpCode::Id::IFC || op == OpCode::Id::IFU) {
                        const u32 if_b = pc + 1U;
                        const u32 else_b = instr.flow_control.dest_offset.Value();
                        const u32 endif_b = else_b + instr.flow_control.num_instructions.Value();
                        const bool has_else = instr.flow_control.num_instructions.Value() != 0U;
                        if (op == OpCode::Id::IFU && specialized_bool_mask.has_value()) {
                            if (EvalSpecializedBool(*specialized_bool_mask,
                                                    instr.flow_control.bool_uniform_id, false)) {
                                const auto* if_sub = FindSubroutine(if_b, else_b);
                                if (if_sub == nullptr) {
                                    bail_out = true;
                                    break;
                                }
                                auto& isl = sub_liveness.at(std::make_pair(if_b, else_b));
                                if (if_sub->exit_method != ExitMethod::AlwaysEnd) {
                                    changed |= isl.live_out.Merge(live_after);
                                }
                                if (if_sub->exit_method != ExitMethod::AlwaysReturn || isl.has_live_work) {
                                    is_live = true;
                                    in_st = isl.live_in;
                                } else {
                                    is_live = false;
                                    in_st = live_after;
                                }
                            } else if (has_else) {
                                const auto* else_sub = FindSubroutine(else_b, endif_b);
                                if (else_sub == nullptr) {
                                    bail_out = true;
                                    break;
                                }
                                auto& esl = sub_liveness.at(std::make_pair(else_b, endif_b));
                                if (else_sub->exit_method != ExitMethod::AlwaysEnd) {
                                    changed |= esl.live_out.Merge(live_after);
                                }
                                if (else_sub->exit_method != ExitMethod::AlwaysReturn || esl.has_live_work) {
                                    is_live = true;
                                    in_st = esl.live_in;
                                } else {
                                    is_live = false;
                                    in_st = live_after;
                                }
                            } else {
                                is_live = false;
                                in_st = live_after;
                            }
                        } else {
                            const auto* if_sub = FindSubroutine(if_b, else_b);
                            if (if_sub == nullptr) {
                                bail_out = true;
                                break;
                            }
                            auto& isl = sub_liveness.at(std::make_pair(if_b, else_b));
                            if (if_sub->exit_method != ExitMethod::AlwaysEnd) {
                                changed |= isl.live_out.Merge(live_after);
                            }
                            const bool then_live =
                                if_sub->exit_method != ExitMethod::AlwaysReturn || isl.has_live_work;
                            bool else_live = false;
                            const SubLiveness* esl_ptr = nullptr;
                            if (has_else) {
                                const auto* else_sub = FindSubroutine(else_b, endif_b);
                                if (else_sub == nullptr) {
                                    bail_out = true;
                                    break;
                                }
                                auto& esl = sub_liveness.at(std::make_pair(else_b, endif_b));
                                if (else_sub->exit_method != ExitMethod::AlwaysEnd) {
                                    changed |= esl.live_out.Merge(live_after);
                                }
                                else_live =
                                    else_sub->exit_method != ExitMethod::AlwaysReturn || esl.has_live_work;
                                esl_ptr = &esl;
                            }
                            if (!then_live && !else_live) {
                                is_live = false;
                                in_st = live_after;
                            } else {
                                is_live = true;
                                in_st = then_live ? isl.live_in : live_after;
                                if (has_else) {
                                    in_st.Merge(else_live ? esl_ptr->live_in : live_after);
                                } else {
                                    in_st.Merge(live_after);
                                }
                                if (op == OpCode::Id::IFC) {
                                    in_st.extra |= ConditionReadBits(instr.flow_control, bail_out);
                                }
                            }
                        }
                    } else if (op == OpCode::Id::LOOP) {
                        const u32 lb = pc + 1U;
                        const u32 le = instr.flow_control.dest_offset.Value() + 1U;
                        const auto* loop_sub = FindSubroutine(lb, le);
                        if (loop_sub == nullptr) {
                            bail_out = true;
                            break;
                        }
                        auto& lsl = sub_liveness.at(std::make_pair(lb, le));
                        if (loop_sub->exit_method != ExitMethod::AlwaysEnd) {
                            changed |= lsl.live_out.Merge(live_after);
                            changed |= lsl.live_out.Merge(lsl.live_in);
                        }
                        const bool loop_live =
                            loop_sub->exit_method != ExitMethod::AlwaysReturn || lsl.has_live_work;
                        if (loop_live) {
                            is_live = true;
                            in_st = lsl.live_in;
                            // LOOP unconditionally initializes address_registers.z from uniforms.i[id].y.
                            in_st.extra = static_cast<std::uint8_t>(in_st.extra & ~LiveState::kAddrL);
                        } else {
                            is_live = false;
                            in_st = live_after;
                        }
                    } else {
                        in_st = TransferSimpleInstrBack(pc, live_after, is_live, bail_out);
                    }
                    if (bail_out) {
                        break;
                    }
                    if (sl.stmt_live_in[s].Merge(in_st)) {
                        changed = true;
                    }
                    if (is_live && !sl.stmt_live[s]) {
                        sl.stmt_live[s] = true;
                        changed = true;
                    }
                    if (sl.stmt_live[s]) {
                        any_live = true;
                    }
                }
                if (bail_out) {
                    break;
                }
                if (any_live && !sl.has_live_work) {
                    sl.has_live_work = true;
                    changed = true;
                }
                const LiveState new_in = sl.stmts.empty() ? sl.live_out : sl.stmt_live_in[0];
                if (sl.live_in.Merge(new_in)) {
                    changed = true;
                }
            }
        }
        if (bail_out || changed) {
            sub_liveness.clear();
            slicing_active = false;
            return;
        }
        slicing_active = true;
    }

    bool IsSubroutineEmitted(const Subroutine& sub) const noexcept {
        if (!slicing_active) {
            return true;
        }
        if (sub.begin == main_offset && sub.end == PROGRAM_END) {
            return true;
        }
        if (sub.exit_method != ExitMethod::AlwaysReturn) {
            return true;
        }
        const auto it = sub_liveness.find(std::make_pair(sub.begin, sub.end));
        return it == sub_liveness.end() || it->second.has_live_work;
    }

    bool IsCurrentStmtLive(u32 offset) const noexcept {
        if (!slicing_active || current_sub_liveness == nullptr) {
            return true;
        }
        const auto it = current_sub_liveness->pc_to_stmt.find(offset);
        if (it == current_sub_liveness->pc_to_stmt.end()) {
            return true;
        }
        return current_sub_liveness->stmt_live[it->second];
    }

    bool IsForwardJumpDag(const Subroutine& subroutine) const {
        if (subroutine.begin > subroutine.end) {
            return false;
        }
        const u32 end = subroutine.end;
        for (u32 label : subroutine.labels) {
            if (label < subroutine.begin || label > end) {
                return false;
            }
        }
        for (u32 pc = subroutine.begin; pc < end && pc < PROGRAM_END; ++pc) {
            const Instruction instr = {program_code[pc]};
            const OpCode::Id op = instr.opcode.Value();
            if (op == OpCode::Id::JMPC || op == OpCode::Id::JMPU) {
                if (op == OpCode::Id::JMPU && specialized_bool_mask.has_value()) {
                    const bool invert_test = (instr.flow_control.num_instructions & 1) != 0;
                    if (!EvalSpecializedBool(*specialized_bool_mask,
                                             instr.flow_control.bool_uniform_id, invert_test)) {
                        continue;
                    }
                }
                const u32 dest = instr.flow_control.dest_offset.Value();
                if (dest <= pc || dest > end) {
                    return false;
                }
            } else if (op == OpCode::Id::IFC || op == OpCode::Id::IFU) {
                const u32 block_end =
                    instr.flow_control.dest_offset.Value() + instr.flow_control.num_instructions.Value();
                auto it = subroutine.labels.upper_bound(pc);
                if (it != subroutine.labels.end() && *it < block_end) {
                    return false;
                }
            } else if (op == OpCode::Id::LOOP) {
                const u32 block_end = instr.flow_control.dest_offset.Value() + 1;
                auto it = subroutine.labels.upper_bound(pc);
                if (it != subroutine.labels.end() && *it < block_end) {
                    return false;
                }
            }
        }
        return true;
    }
    const Subroutine* FindSubroutine(u32 begin, u32 end) const {
        auto iter = subroutines.find(Subroutine{begin, end});
        return iter != subroutines.end() ? &*iter : nullptr;
    }

    /// Gets the Subroutine object corresponding to the specified address.
    const Subroutine& GetSubroutine(u32 begin, u32 end) const {
        auto iter = subroutines.find(Subroutine{begin, end});
        ASSERT(iter != subroutines.end());
        return *iter;
    }

    /// Generates condition evaluation code for the flow control instruction.
    static std::string EvaluateCondition(Instruction::FlowControlType flow_control) {
        using Op = Instruction::FlowControlType::Op;

        const std::string_view result_x =
            flow_control.refx.Value() ? "conditional_code.x" : "!conditional_code.x";
        const std::string_view result_y =
            flow_control.refy.Value() ? "conditional_code.y" : "!conditional_code.y";

        switch (flow_control.op) {
        case Op::JustX:
            return std::string(result_x);
        case Op::JustY:
            return std::string(result_y);
        case Op::Or:
        case Op::And: {
            const std::string_view and_or = flow_control.op == Op::Or ? "any" : "all";
            std::string bvec;
            if (flow_control.refx.Value() && flow_control.refy.Value()) {
                bvec = "conditional_code";
            } else if (!flow_control.refx.Value() && !flow_control.refy.Value()) {
                bvec = "not(conditional_code)";
            } else {
                bvec = fmt::format("bvec2({}, {})", result_x, result_y);
            }
            return fmt::format("{}({})", and_or, bvec);
        }
        default:
            UNREACHABLE();
            return "";
        }
    }

    /// Generates code representing a source register, reusing basic-block offset register reads.
    std::string GetSourceRegister(const SourceRegister& source_reg,
                                  u32 address_register_index, u32 offset, u32 operand_slot) {
        const u32 index = static_cast<u32>(source_reg.GetIndex());

        switch (source_reg.GetRegisterType()) {
        case RegisterType::Input:
            return inputreg_getter(index);
        case RegisterType::Temporary:
            return fmt::format("reg_tmp{}", index);
        case RegisterType::FloatUniform:
            if (address_register_index != 0) {
                const auto cache_key = std::make_pair(index, address_register_index);
                auto it = offset_reg_cache.find(cache_key);
                if (it != offset_reg_cache.end()) {
                    return it->second;
                }
                std::string var_name = fmt::format("pica_off_{}_{}", offset, operand_slot);
                shader.AddLine("vec4 {} = get_offset_register({}, address_registers.{});",
                               var_name, index, "xyz"[address_register_index - 1]);
                offset_reg_cache.emplace(cache_key, var_name);
                return var_name;
            }
            return fmt::format("uniforms.f[{}]", index);
        default:
            UNREACHABLE();
            return "";
        }
    }

    /// Generates code representing a destination register.
    std::string GetDestRegister(const DestRegister& dest_reg) const {
        const u32 index = static_cast<u32>(dest_reg.GetIndex());

        switch (dest_reg.GetRegisterType()) {
        case RegisterType::Output:
            return outputreg_getter(index);
        case RegisterType::Temporary:
            return fmt::format("reg_tmp{}", index);
        default:
            UNREACHABLE();
            return "";
        }
    }

    /// Generates code representing a bool uniform
    std::string GetUniformBool(u32 index, bool invert_test = false) const {
        if (specialized_bool_mask.has_value()) {
            return EvalSpecializedBool(*specialized_bool_mask, index, invert_test) ? "true"
                                                                                   : "false";
        }
        return fmt::format("(uniforms.b & {}u) {} 0u", 1 << index, invert_test ? "==" : "!=");
    }

    /**
     * Adds code that calls a subroutine.
     * @param subroutine the subroutine to call.
     */
    void CallSubroutine(const Subroutine& subroutine) {
        if (subroutine.exit_method == ExitMethod::AlwaysEnd) {
            shader.AddLine("{}();", subroutine.GetName());
            shader.AddLine("return true;");
        } else if (subroutine.exit_method == ExitMethod::Conditional) {
            shader.AddLine("if ({}()) {{ return true; }}", subroutine.GetName());
        } else {
            shader.AddLine("{}();", subroutine.GetName());
        }
    }

    /**
     * Writes code that does an assignment operation.
     * @param swizzle the swizzle data of the current instruction.
     * @param reg the destination register code.
     * @param value the code representing the value to assign.
     * @param dest_num_components number of components of the destination register.
     * @param value_num_components number of components of the value to assign.
     */
    void SetDest(const SwizzlePattern& swizzle, std::string_view reg, std::string_view value,
                 u32 dest_num_components, u32 value_num_components) {
        u32 dest_mask_num_components = 0;
        std::string dest_mask_swizzle = ".";

        for (u32 i = 0; i < dest_num_components; ++i) {
            if (swizzle.DestComponentEnabled(static_cast<int>(i))) {
                dest_mask_swizzle += "xyzw"[i];
                ++dest_mask_num_components;
            }
        }

        if (reg.empty() || dest_mask_num_components == 0) {
            return;
        }
        DEBUG_ASSERT(value_num_components >= dest_num_components || value_num_components == 1);

        const std::string dest =
            fmt::format("{}{}", reg, dest_num_components != 1 ? dest_mask_swizzle : "");

        std::string src{value};
        if (value_num_components == 1) {
            if (dest_mask_num_components != 1) {
                src = fmt::format("vec{}({})", dest_mask_num_components, value);
            }
        } else if (value_num_components != dest_mask_num_components) {
            src = fmt::format("({}){}", value, dest_mask_swizzle);
        }

        shader.AddLine("{} = {};", dest, src);
    }

    /**
     * Compiles a single instruction from PICA to GLSL.
     * @param offset the offset of the PICA shader instruction.
     * @return the offset of the next instruction to execute. Usually it is the current offset + 1.
     * If the current instruction is IF or LOOP, the next instruction is after the IF or LOOP block.
     * If the current instruction always terminates the program, returns PROGRAM_END.
     */
    u32 CompileInstr(u32 offset) {
        const Instruction instr = {program_code[offset]};

        if (slicing_active && !IsCurrentStmtLive(offset)) {
            const OpCode::Id dead_op = instr.opcode.Value();
            if (dead_op == OpCode::Id::IFC || dead_op == OpCode::Id::IFU) {
                offset_reg_cache.clear();
                return instr.flow_control.dest_offset.Value() +
                       instr.flow_control.num_instructions.Value();
            }
            if (dead_op == OpCode::Id::LOOP) {
                offset_reg_cache.clear();
                return instr.flow_control.dest_offset.Value() + 1U;
            }
            if (dead_op == OpCode::Id::CALL || dead_op == OpCode::Id::CALLC ||
                dead_op == OpCode::Id::CALLU) {
                offset_reg_cache.clear();
            }
            return offset + 1U;
        }

        std::size_t swizzle_offset =
            instr.opcode.Value().GetInfo().type == OpCode::Type::MultiplyAdd
                ? instr.mad.operand_desc_id
                : instr.common.operand_desc_id;
        const SwizzlePattern swizzle = {swizzle_data[swizzle_offset]};

        shader.AddLine("// {}: {}", offset, instr.opcode.Value().GetInfo().name);

        switch (instr.opcode.Value().GetInfo().type) {
        case OpCode::Type::Arithmetic: {
            const auto& op_info = instr.opcode.Value().GetInfo();
            const bool is_inverted = (0 != (op_info.subtype & OpCode::Info::SrcInversed));
            const bool has_src2 = (0 != (op_info.subtype & OpCode::Info::Src2));
            const SourceRegister raw_src1 = instr.common.GetSrc1(is_inverted);
            const SourceRegister raw_src2 = instr.common.GetSrc2(is_inverted);

            std::string src1 = swizzle.negate_src1 ? "-" : "";
            src1 += GetSourceRegister(raw_src1, !is_inverted * instr.common.address_register_index,
                                      offset, 1);
            src1 += "." + GetSelectorSrc1(swizzle);

            std::string src2;
            if (has_src2) {
                src2 = swizzle.negate_src2 ? "-" : "";
                src2 += GetSourceRegister(
                    raw_src2, is_inverted * instr.common.address_register_index, offset, 2);
                src2 += "." + GetSelectorSrc2(swizzle);
            }

            std::string dest_reg = GetDestRegister(instr.common.dest.Value());
            const InfState inf_st = pc_inf_state[offset];

            switch (instr.opcode.Value().EffectiveOpCode()) {
            case OpCode::Id::ADD: {
                SetDest(swizzle, dest_reg, fmt::format("{} + {}", src1, src2), 4, 4);
                break;
            }

            case OpCode::Id::MUL: {
                bool need_sanitize = false;
                if (sanitize_mul) {
                    for (u32 c = 0; c < 4; ++c) {
                        if (swizzle.DestComponentEnabled(static_cast<int>(c)) &&
                            (RegCompMayBeInf(inf_st, raw_src1.GetRegisterType(),
                                             static_cast<u32>(raw_src1.GetIndex()),
                                             SelectorComp(swizzle, 1, c)) ||
                             RegCompMayBeInf(inf_st, raw_src2.GetRegisterType(),
                                             static_cast<u32>(raw_src2.GetIndex()),
                                             SelectorComp(swizzle, 2, c)))) {
                            need_sanitize = true;
                            break;
                        }
                    }
                }
                if (need_sanitize) {
                    SetDest(swizzle, dest_reg, fmt::format("sanitize_mul({}, {})", src1, src2), 4,
                            4);
                } else {
                    SetDest(swizzle, dest_reg, fmt::format("{} * {}", src1, src2), 4, 4);
                }
                break;
            }

            case OpCode::Id::FLR: {
                SetDest(swizzle, dest_reg, fmt::format("floor({})", src1), 4, 4);
                break;
            }

            case OpCode::Id::MAX: {
                if (sanitize_mul) {
                    SetDest(swizzle, dest_reg,
                            fmt::format("mix({1}, {0}, greaterThan({0}, {1}))", src1, src2), 4, 4);
                } else {
                    SetDest(swizzle, dest_reg, fmt::format("max({}, {})", src1, src2), 4, 4);
                }
                break;
            }

            case OpCode::Id::MIN: {
                if (sanitize_mul) {
                    SetDest(swizzle, dest_reg,
                            fmt::format("mix({1}, {0}, lessThan({0}, {1}))", src1, src2), 4, 4);
                } else {
                    SetDest(swizzle, dest_reg, fmt::format("min({}, {})", src1, src2), 4, 4);
                }
                break;
            }

            case OpCode::Id::DP3:
            case OpCode::Id::DP4:
            case OpCode::Id::DPH:
            case OpCode::Id::DPHI: {
                OpCode::Id opcode = instr.opcode.Value().EffectiveOpCode();
                std::string dot;
                if (opcode == OpCode::Id::DP3) {
                    const bool need_sanitize =
                        sanitize_mul && (SwizzledSrcMayBeInf(inf_st, raw_src1, swizzle, 1, 3) ||
                                         SwizzledSrcMayBeInf(inf_st, raw_src2, swizzle, 2, 3));
                    if (need_sanitize) {
                        dot = fmt::format("dot(vec3(sanitize_mul({}, {})), vec3(1.0))", src1, src2);
                    } else {
                        dot = fmt::format("dot(vec3({}), vec3({}))", src1, src2);
                    }
                } else {
                    const bool is_dph = (opcode == OpCode::Id::DPH || opcode == OpCode::Id::DPHI);
                    const bool need_sanitize =
                        sanitize_mul &&
                        (SwizzledSrcMayBeInf(inf_st, raw_src1, swizzle, 1, is_dph ? 3 : 4) ||
                         SwizzledSrcMayBeInf(inf_st, raw_src2, swizzle, 2, is_dph ? 3 : 4));
                    const std::string src1_ =
                        is_dph ? fmt::format("vec4({}.xyz, 1.0)", src1) : std::move(src1);
                    if (need_sanitize) {
                        dot = fmt::format("dot(sanitize_mul({}, {}), vec4(1.0))", src1_, src2);
                    } else {
                        dot = fmt::format("dot({}, {})", src1_, src2);
                    }
                }

                SetDest(swizzle, dest_reg, dot, 4, 1);
                break;
            }

            case OpCode::Id::RCP: {
                if (!sanitize_mul) {
                    // Guarded IEEE reciprocal (zero-safe without leaving stale dst lanes).
                    SetDest(swizzle, dest_reg,
                            fmt::format("(({0}.x != 0.0) ? (1.0 / {0}.x) : 0.0)", src1), 4, 1);
                } else {
                    SetDest(swizzle, dest_reg, fmt::format("(1.0 / {}.x)", src1), 4, 1);
                }
                break;
            }

            case OpCode::Id::RSQ: {
                if (!sanitize_mul) {
                    // Guarded IEEE inverse sqrt (zero/negative-safe without leaving stale dst lanes).
                    SetDest(swizzle, dest_reg,
                            fmt::format("(({0}.x > 0.0) ? inversesqrt({0}.x) : 0.0)", src1), 4, 1);
                } else {
                    SetDest(swizzle, dest_reg, fmt::format("inversesqrt({}.x)", src1), 4, 1);
                }
                break;
            }

            case OpCode::Id::MOVA: {
                SetDest(swizzle, "address_registers", fmt::format("ivec2({})", src1), 2, 2);
                offset_reg_cache.clear();
                break;
            }

            case OpCode::Id::MOV: {
                SetDest(swizzle, dest_reg, src1, 4, 4);
                break;
            }

            case OpCode::Id::SGE:
            case OpCode::Id::SGEI: {
                SetDest(swizzle, dest_reg,
                        fmt::format("vec4(greaterThanEqual({}, {}))", src1, src2), 4, 4);
                break;
            }

            case OpCode::Id::SLT:
            case OpCode::Id::SLTI: {
                SetDest(swizzle, dest_reg, fmt::format("vec4(lessThan({}, {}))", src1, src2), 4, 4);
                break;
            }

            case OpCode::Id::CMP: {
                using CompareOp = Instruction::Common::CompareOpType::Op;
                const std::map<CompareOp, std::pair<std::string_view, std::string_view>> cmp_ops{
                    {CompareOp::Equal, {"==", "equal"}},
                    {CompareOp::NotEqual, {"!=", "notEqual"}},
                    {CompareOp::LessThan, {"<", "lessThan"}},
                    {CompareOp::LessEqual, {"<=", "lessThanEqual"}},
                    {CompareOp::GreaterThan, {">", "greaterThan"}},
                    {CompareOp::GreaterEqual, {">=", "greaterThanEqual"}},
                };

                const CompareOp op_x = instr.common.compare_op.x.Value();
                const CompareOp op_y = instr.common.compare_op.y.Value();

                if (cmp_ops.find(op_x) == cmp_ops.end()) {
                    LOG_ERROR(HW_GPU, "Unknown compare mode {:x}", op_x);
                } else if (cmp_ops.find(op_y) == cmp_ops.end()) {
                    LOG_ERROR(HW_GPU, "Unknown compare mode {:x}", op_y);
                } else if (op_x != op_y) {
                    shader.AddLine("conditional_code.x = {}.x {} {}.x;", src1,
                                   cmp_ops.find(op_x)->second.first, src2);
                    shader.AddLine("conditional_code.y = {}.y {} {}.y;", src1,
                                   cmp_ops.find(op_y)->second.first, src2);
                } else {
                    shader.AddLine("conditional_code = {}(vec2({}), vec2({}));",
                                   cmp_ops.find(op_x)->second.second, src1, src2);
                }
                break;
            }

            case OpCode::Id::EX2: {
                if (!sanitize_mul) {
                    // Clamp only the top so exp2(+big) stays finite while exp2(-inf) / exp2(-1e30) == 0.0.
                    SetDest(swizzle, dest_reg, fmt::format("exp2(min({}.x, 126.0))", src1), 4, 1);
                } else {
                    SetDest(swizzle, dest_reg, fmt::format("exp2({}.x)", src1), 4, 1);
                }
                break;
            }

            case OpCode::Id::LG2: {
                if (!sanitize_mul) {
                    // Return a large finite negative sentinel for x <= 0 so EX2(n * LG2(0))
                    // still evaluates to pow(0, n) = 0 for n > 0 and pow(0, 0) = 1.
                    SetDest(swizzle, dest_reg,
                            fmt::format("(({0}.x > 0.0) ? log2({0}.x) : -1.0e30)", src1), 4, 1);
                } else {
                    SetDest(swizzle, dest_reg, fmt::format("log2({}.x)", src1), 4, 1);
                }
                break;
            }

            default: {
                LOG_ERROR(HW_GPU, "Unhandled arithmetic instruction: 0x{:02x} ({}): 0x{:08x}",
                          (int)instr.opcode.Value().EffectiveOpCode(),
                          instr.opcode.Value().GetInfo().name, instr.hex);
                throw DecompileFail("Unhandled instruction");
                break;
            }
            }

            break;
        }

        case OpCode::Type::MultiplyAdd: {
            if ((instr.opcode.Value().EffectiveOpCode() == OpCode::Id::MAD) ||
                (instr.opcode.Value().EffectiveOpCode() == OpCode::Id::MADI)) {
                bool is_inverted = (instr.opcode.Value().EffectiveOpCode() == OpCode::Id::MADI);
                const SourceRegister raw_src1 = instr.mad.GetSrc1(is_inverted);
                const SourceRegister raw_src2 = instr.mad.GetSrc2(is_inverted);
                const SourceRegister raw_src3 = instr.mad.GetSrc3(is_inverted);

                std::string src1 = swizzle.negate_src1 ? "-" : "";
                src1 += GetSourceRegister(raw_src1, 0, offset, 1);
                src1 += "." + GetSelectorSrc1(swizzle);

                std::string src2 = swizzle.negate_src2 ? "-" : "";
                src2 += GetSourceRegister(
                    raw_src2, !is_inverted * instr.mad.address_register_index, offset, 2);
                src2 += "." + GetSelectorSrc2(swizzle);

                std::string src3 = swizzle.negate_src3 ? "-" : "";
                src3 += GetSourceRegister(
                    raw_src3, is_inverted * instr.mad.address_register_index, offset, 3);
                src3 += "." + GetSelectorSrc3(swizzle);

                std::string dest_reg =
                    (instr.mad.dest.Value() < 0x10)
                        ? outputreg_getter(static_cast<u32>(instr.mad.dest.Value().GetIndex()))
                    : (instr.mad.dest.Value() < 0x20)
                        ? "reg_tmp" + std::to_string(instr.mad.dest.Value().GetIndex())
                        : "";

                const InfState inf_st = pc_inf_state[offset];
                bool need_sanitize = false;
                if (sanitize_mul) {
                    for (u32 c = 0; c < 4; ++c) {
                        if (swizzle.DestComponentEnabled(static_cast<int>(c)) &&
                            (RegCompMayBeInf(inf_st, raw_src1.GetRegisterType(),
                                             static_cast<u32>(raw_src1.GetIndex()),
                                             SelectorComp(swizzle, 1, c)) ||
                             RegCompMayBeInf(inf_st, raw_src2.GetRegisterType(),
                                             static_cast<u32>(raw_src2.GetIndex()),
                                             SelectorComp(swizzle, 2, c)))) {
                            need_sanitize = true;
                            break;
                        }
                    }
                }
                if (need_sanitize) {
                    SetDest(swizzle, dest_reg,
                            fmt::format("sanitize_mul({}, {}) + {}", src1, src2, src3), 4, 4);
                } else {
                    SetDest(swizzle, dest_reg, fmt::format("{} * {} + {}", src1, src2, src3), 4, 4);
                }
            } else {
                LOG_ERROR(HW_GPU, "Unhandled multiply-add instruction: 0x{:02x} ({}): 0x{:08x}",
                          (int)instr.opcode.Value().EffectiveOpCode(),
                          instr.opcode.Value().GetInfo().name, instr.hex);
                throw DecompileFail("Unhandled instruction");
            }
            break;
        }

        default: {
            if (instr.opcode.Value() != OpCode::Id::NOP) {
                offset_reg_cache.clear();
            }
            switch (instr.opcode.Value()) {
            case OpCode::Id::END: {
                shader.AddLine("return true;");
                offset = PROGRAM_END - 1;
                break;
            }

            case OpCode::Id::JMPC:
            case OpCode::Id::JMPU: {
                if (instr.opcode.Value() == OpCode::Id::JMPU &&
                    specialized_bool_mask.has_value()) {
                    const bool invert_test = (instr.flow_control.num_instructions & 1) != 0;
                    if (EvalSpecializedBool(*specialized_bool_mask,
                                            instr.flow_control.bool_uniform_id, invert_test)) {
                        shader.AddLine("{{ jmp_to = {}u; break; }}",
                                       instr.flow_control.dest_offset.Value());
                        offset = PROGRAM_END - 1;
                    }
                    break;
                }
                std::string condition;
                if (instr.opcode.Value() == OpCode::Id::JMPC) {
                    condition = EvaluateCondition(instr.flow_control);
                } else {
                    const bool invert_test = instr.flow_control.num_instructions & 1;
                    condition = GetUniformBool(instr.flow_control.bool_uniform_id, invert_test);
                }

                shader.AddLine("if ({}) {{", condition);
                ++shader.scope;
                shader.AddLine("{{ jmp_to = {}u; break; }}",
                               instr.flow_control.dest_offset.Value());

                --shader.scope;
                shader.AddLine("}}");
                break;
            }

            case OpCode::Id::CALL:
            case OpCode::Id::CALLC:
            case OpCode::Id::CALLU: {
                bool unconditional_call = (instr.opcode.Value() == OpCode::Id::CALL);
                std::string condition;
                if (instr.opcode.Value() == OpCode::Id::CALLC) {
                    condition = EvaluateCondition(instr.flow_control);
                } else if (instr.opcode.Value() == OpCode::Id::CALLU) {
                    if (specialized_bool_mask.has_value()) {
                        if (!EvalSpecializedBool(*specialized_bool_mask,
                                                 instr.flow_control.bool_uniform_id, false)) {
                            break;
                        }
                        unconditional_call = true;
                    } else {
                        condition = GetUniformBool(instr.flow_control.bool_uniform_id);
                    }
                }

                if (condition.empty()) {
                    shader.AddLine("{{");
                } else {
                    shader.AddLine("if ({}) {{", condition);
                }
                ++shader.scope;

                auto& call_sub = GetSubroutine(instr.flow_control.dest_offset,
                                               instr.flow_control.dest_offset +
                                                   instr.flow_control.num_instructions);

                CallSubroutine(call_sub);
                if (unconditional_call && call_sub.exit_method == ExitMethod::AlwaysEnd) {
                    offset = PROGRAM_END - 1;
                }

                --shader.scope;
                shader.AddLine("}}");
                break;
            }

            case OpCode::Id::NOP: {
                break;
            }

            case OpCode::Id::IFC:
            case OpCode::Id::IFU: {
                const u32 if_offset = offset + 1;
                const u32 else_offset = instr.flow_control.dest_offset;
                const u32 endif_offset =
                    instr.flow_control.dest_offset + instr.flow_control.num_instructions;

                if (instr.opcode.Value() == OpCode::Id::IFU &&
                    specialized_bool_mask.has_value()) {
                    if (EvalSpecializedBool(*specialized_bool_mask,
                                            instr.flow_control.bool_uniform_id, false)) {
                        auto& if_sub = GetSubroutine(if_offset, else_offset);
                        CallSubroutine(if_sub);
                        offset = (if_sub.exit_method == ExitMethod::AlwaysEnd) ? (PROGRAM_END - 1)
                                                                               : (endif_offset - 1);
                    } else if (instr.flow_control.num_instructions != 0) {
                        auto& else_sub = GetSubroutine(else_offset, endif_offset);
                        CallSubroutine(else_sub);
                        offset = (else_sub.exit_method == ExitMethod::AlwaysEnd)
                                     ? (PROGRAM_END - 1)
                                     : (endif_offset - 1);
                    } else {
                        offset = endif_offset - 1;
                    }
                    break;
                }

                std::string condition;
                if (instr.opcode.Value() == OpCode::Id::IFC) {
                    condition = EvaluateCondition(instr.flow_control);
                } else {
                    condition = GetUniformBool(instr.flow_control.bool_uniform_id);
                }

                auto& if_sub = GetSubroutine(if_offset, else_offset);
                const bool then_live = IsSubroutineEmitted(if_sub);
                const bool has_else = instr.flow_control.num_instructions != 0;
                const Subroutine* else_sub_ptr =
                    has_else ? &GetSubroutine(else_offset, endif_offset) : nullptr;
                const bool else_live = else_sub_ptr != nullptr && IsSubroutineEmitted(*else_sub_ptr);

                if (slicing_active && !then_live && !else_live) {
                    offset = endif_offset - 1;
                    break;
                }
                if (slicing_active && !then_live && else_live) {
                    shader.AddLine("if (!({})) {{", condition);
                    ++shader.scope;
                    CallSubroutine(*else_sub_ptr);
                    --shader.scope;
                    shader.AddLine("}}");
                    offset = endif_offset - 1;
                    break;
                }

                shader.AddLine("if ({}) {{", condition);
                ++shader.scope;

                CallSubroutine(if_sub);
                offset = has_else ? (endif_offset - 1) : (else_offset - 1);

                if (has_else && (!slicing_active || else_live)) {
                    --shader.scope;
                    shader.AddLine("}} else {{");
                    ++shader.scope;

                    CallSubroutine(*else_sub_ptr);
                    offset = endif_offset - 1;

                    if (if_sub.exit_method == ExitMethod::AlwaysEnd &&
                        else_sub_ptr->exit_method == ExitMethod::AlwaysEnd) {
                        offset = PROGRAM_END - 1;
                    }
                }

                --shader.scope;
                shader.AddLine("}}");
                break;
            }

            case OpCode::Id::LOOP: {
                const std::string int_uniform =
                    fmt::format("uniforms.i[{}]", instr.flow_control.int_uniform_id.Value());

                shader.AddLine("address_registers.z = int({}.y);", int_uniform);

                const std::string loop_var = fmt::format("loop{}", offset);
                shader.AddLine(
                    "for (uint {} = 0u; {} <= {}.x; address_registers.z += int({}.z), ++{}) {{",
                    loop_var, loop_var, int_uniform, int_uniform, loop_var);
                ++shader.scope;

                auto& loop_sub = GetSubroutine(offset + 1, instr.flow_control.dest_offset + 1);
                CallSubroutine(loop_sub);
                offset = instr.flow_control.dest_offset;

                --shader.scope;
                shader.AddLine("}}");

                if (loop_sub.exit_method == ExitMethod::AlwaysEnd) {
                    offset = PROGRAM_END - 1;
                }

                break;
            }

            case OpCode::Id::EMIT:
            case OpCode::Id::SETEMIT:
                LOG_ERROR(HW_GPU, "Geometry shader operation detected in vertex shader");
                break;

            default: {
                LOG_ERROR(HW_GPU, "Unhandled instruction: 0x{:02x} ({}): 0x{:08x}",
                          (int)instr.opcode.Value().EffectiveOpCode(),
                          instr.opcode.Value().GetInfo().name, instr.hex);
                throw DecompileFail("Unhandled instruction");
                break;
            }
            }

            break;
        }
        }
        return offset + 1;
    }

    /**
     * Compiles a range of instructions from PICA to GLSL.
     * @param begin the offset of the starting instruction.
     * @param end the offset where the compilation should stop (exclusive).
     * @return the offset of the next instruction to compile. PROGRAM_END if the program terminates.
     */
    u32 CompileRange(u32 begin, u32 end) {
        offset_reg_cache.clear();
        u32 program_counter;
        for (program_counter = begin; program_counter < (begin > end ? PROGRAM_END : end);) {
            program_counter = CompileInstr(program_counter);
        }
        offset_reg_cache.clear();
        return program_counter;
    }

    void CompileForwardDagSubroutine(const Subroutine& subroutine) {
        std::set<u32> labels = subroutine.labels;
        labels.erase(subroutine.end);
        labels.insert(subroutine.begin);
        shader.AddLine("uint jmp_to = {}u;", subroutine.begin);

        for (auto it = labels.begin(); it != labels.end(); ++it) {
            const u32 seg_begin = *it;
            auto next_it = std::next(it);
            const u32 seg_end = next_it == labels.end() ? subroutine.end : *next_it;
            const bool guarded_seg = (seg_begin != subroutine.begin);
            if (guarded_seg) {
                shader.AddLine("if (jmp_to <= {}u) {{", seg_begin);
                ++shader.scope;
            }
            offset_reg_cache.clear();
            u32 inner_guards = 0;
            for (u32 pc = seg_begin; pc < seg_end && pc < PROGRAM_END;) {
                const Instruction instr = {program_code[pc]};
                const OpCode::Id op = instr.opcode.Value();
                if (op == OpCode::Id::JMPC || op == OpCode::Id::JMPU) {
                    offset_reg_cache.clear();
                    shader.AddLine("// {}: {}", pc, instr.opcode.Value().GetInfo().name);
                    if (op == OpCode::Id::JMPU && specialized_bool_mask.has_value()) {
                        const bool invert_test = (instr.flow_control.num_instructions & 1) != 0;
                        if (EvalSpecializedBool(*specialized_bool_mask,
                                                instr.flow_control.bool_uniform_id, invert_test)) {
                            shader.AddLine("jmp_to = {}u;", instr.flow_control.dest_offset.Value());
                            break;
                        }
                        ++pc;
                        continue;
                    }
                    std::string condition;
                    if (op == OpCode::Id::JMPC) {
                        condition = EvaluateCondition(instr.flow_control);
                    } else {
                        const bool invert_test = instr.flow_control.num_instructions & 1;
                        condition = GetUniformBool(instr.flow_control.bool_uniform_id, invert_test);
                    }
                    shader.AddLine("if ({}) {{ jmp_to = {}u; }}", condition,
                                   instr.flow_control.dest_offset.Value());
                    ++pc;
                    if (pc < seg_end && pc < PROGRAM_END) {
                        shader.AddLine("if (jmp_to <= {}u) {{", seg_begin);
                        ++shader.scope;
                        ++inner_guards;
                    }
                } else {
                    pc = CompileInstr(pc);
                }
            }
            offset_reg_cache.clear();
            while (inner_guards > 0) {
                --shader.scope;
                shader.AddLine("}}");
                --inner_guards;
            }
            if (guarded_seg) {
                --shader.scope;
                shader.AddLine("}}");
            }
        }
        shader.AddLine("return false;");
    }

    void Generate() {
        if (sanitize_mul) {
            shader.AddLine("vec4 sanitize_mul(vec4 lhs, vec4 rhs) {{");
            ++shader.scope;
            shader.AddLine("vec4 product = lhs * rhs;");
            shader.AddLine("return mix(product, mix(mix(vec4(0.0), product, isnan(rhs)), product, "
                           "isnan(lhs)), isnan(product));");
            --shader.scope;
            shader.AddLine("}}\n");
        }

        shader.AddLine("vec4 get_offset_register(int base_index, int offset) {{");
        ++shader.scope;
        shader.AddLine("int fixed_offset = offset >= -128 && offset <= 127 ? offset : 0;");
        shader.AddLine("uint index = uint((base_index + fixed_offset) & 0x7F);");
        shader.AddLine("return index < 96u ? uniforms.f[index] : vec4(1.0);");
        --shader.scope;
        shader.AddLine("}}\n");

        // Add declarations for registers
        shader.AddLine("bvec2 conditional_code = bvec2(false);");
        shader.AddLine("ivec3 address_registers = ivec3(0);");
        for (int i = 0; i < 16; ++i) {
            shader.AddLine("vec4 reg_tmp{} = vec4(0.0, 0.0, 0.0, 1.0);", i);
        }
        shader.AddNewLine();

        // Add declarations for all subroutines
        for (const auto& subroutine : subroutines) {
            if (!IsSubroutineEmitted(subroutine)) {
                continue;
            }
            shader.AddLine("bool {}();", subroutine.GetName());
        }
        shader.AddNewLine();

        // Add the main entry point
        shader.AddLine("bool exec_shader() {{");
        ++shader.scope;
        CallSubroutine(GetSubroutine(main_offset, PROGRAM_END));
        --shader.scope;
        shader.AddLine("}}\n");

        // Add definitions for all subroutines
        for (const auto& subroutine : subroutines) {
            if (!IsSubroutineEmitted(subroutine)) {
                continue;
            }
            const auto slit = sub_liveness.find(std::make_pair(subroutine.begin, subroutine.end));
            current_sub_liveness = (slicing_active && slit != sub_liveness.end()) ? &slit->second : nullptr;
            std::set<u32> labels = subroutine.labels;

            shader.AddLine("bool {}() {{", subroutine.GetName());
            ++shader.scope;

            if (labels.empty()) {
                if (CompileRange(subroutine.begin, subroutine.end) != PROGRAM_END) {
                    shader.AddLine("return false;");
                }
            } else if (IsForwardJumpDag(subroutine)) {
                CompileForwardDagSubroutine(subroutine);
            } else {
                labels.insert(subroutine.begin);
                shader.AddLine("uint jmp_to = {}u;", subroutine.begin);
                shader.AddLine("while (true) {{");
                ++shader.scope;

                shader.AddLine("switch (jmp_to) {{");

                for (auto label : labels) {
                    shader.AddLine("case {}u: {{", label);
                    ++shader.scope;

                    auto next_it = labels.lower_bound(label + 1);
                    u32 next_label = next_it == labels.end() ? subroutine.end : *next_it;

                    u32 compile_end = CompileRange(label, next_label);
                    if (compile_end > next_label && compile_end != PROGRAM_END) {
                        // This happens only when there is a label inside a IF/LOOP block
                        shader.AddLine("{{ jmp_to = {}u; break; }}", compile_end);
                        labels.emplace(compile_end);
                    }

                    --shader.scope;
                    shader.AddLine("}}");
                }

                shader.AddLine("default: return false;");
                shader.AddLine("}}");

                --shader.scope;
                shader.AddLine("}}");

                shader.AddLine("return false;");
            }

            --shader.scope;
            shader.AddLine("}}\n");

            DEBUG_ASSERT(shader.scope == 0);
        }
    }

private:
    const std::set<Subroutine>& subroutines;
    const ProgramCode& program_code;
    const SwizzleData& swizzle_data;
    const u32 main_offset;
    const RegGetter& inputreg_getter;
    const RegGetter& outputreg_getter;
    const bool sanitize_mul;
    const std::optional<u16> specialized_bool_mask;
    const bool slice_outputs;
    const u64 live_output_mask;
    bool slicing_active = false;
    std::map<std::pair<u32, u32>, SubLiveness> sub_liveness;
    const SubLiveness* current_sub_liveness = nullptr;
    std::array<InfState, PROGRAM_END> pc_inf_state{};
    std::map<std::pair<u32, u32>, std::string> offset_reg_cache;

    ShaderWriter shader;
};

std::string DecompileProgram(const ProgramCode& program_code, const SwizzleData& swizzle_data,
                             u32 main_offset, const RegGetter& inputreg_getter,
                             const RegGetter& outputreg_getter,
                             const DecompileOptions& options) {

    try {
        auto subroutines =
            ControlFlowAnalyzer(program_code, main_offset, options.specialized_bool_mask)
                .MoveSubroutines();
        GLSLGenerator generator(subroutines, program_code, swizzle_data, main_offset,
                                inputreg_getter, outputreg_getter, options);
        return generator.MoveShaderCode();
    } catch (const DecompileFail& exception) {
        LOG_INFO(HW_GPU, "Shader decompilation failed: {}", exception.what());
        return "";
    }
}

std::string DecompileProgram(const ProgramCode& program_code, const SwizzleData& swizzle_data,
                             u32 main_offset, const RegGetter& inputreg_getter,
                             const RegGetter& outputreg_getter, bool sanitize_mul,
                             std::optional<u16> specialized_bool_mask) {
    DecompileOptions options{};
    options.sanitize_mul = sanitize_mul;
    options.specialized_bool_mask = specialized_bool_mask;
    return DecompileProgram(program_code, swizzle_data, main_offset, inputreg_getter,
                            outputreg_getter, options);
}

} // namespace Pica::Shader::Generator::GLSL
