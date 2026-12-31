#include "sm3dl_native_pica_shader_gen.h"
#include "sm3dl_native_pica_source_builder.h"
#include "sm3dl_native_pica_affine_layout.h"

#include "nihstro/shader_bytecode.h"
#include "video_core/shader/generator/glsl_shader_decompiler.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <optional>
#include <sstream>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace Sm3dlNativeGame {
namespace {

// Preserve the PICA multiplication semantics for NaN/zero combinations. This
// is part of the translated program identity because it changes generated
// shader code, not a runtime presentation preference.
constexpr bool kAccuratePicaMultiplication = true;

void SetError(std::string* error, const char* message) {
    if (error != nullptr) {
        *error = message;
    }
}

uint64_t HashWords(uint64_t hash, const uint32_t* words, size_t count) {
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    for (size_t index = 0; index < count; ++index) {
        uint32_t word = words[index];
        for (size_t byte = 0; byte < sizeof(word); ++byte) {
            hash ^= static_cast<uint8_t>(word >> (byte * 8U));
            hash *= kFnvPrime;
        }
    }
    return hash;
}

std::string InputRegisterName(uint32_t index) {
    return "pica_input" + std::to_string(index);
}

std::string OutputRegisterName(uint32_t index) {
    return "pica_output" + std::to_string(index);
}

size_t StreamOffset(const PicaShaderSourceBuilder& stream) noexcept {
    return stream.Offset();
}

bool PreviousScopedIdentifier(std::string_view token) {
    return token == "uniforms" || token == "conditional_code" ||
           token == "address_registers" ||
           token == "get_offset_register" || token == "exec_shader" ||
           token == "sanitize_mul" || token == "pica_position" ||
           token == "pica_ndc_z" || token == "pica_raw_primary_color" ||
           token.starts_with("pica_output") ||
           token.starts_with("reg_tmp") || token.starts_with("sub_");
}

std::string PreviousScopedSource(std::string_view source) {
    std::string result;
    result.reserve(source.size() + source.size() / 8U);
    for (size_t index = 0; index < source.size();) {
        const unsigned char value =
            static_cast<unsigned char>(source[index]);
        if (std::isalpha(value) || source[index] == '_') {
            const size_t start = index++;
            while (index < source.size()) {
                const unsigned char next =
                    static_cast<unsigned char>(source[index]);
                if (!std::isalnum(next) && source[index] != '_') {
                    break;
                }
                ++index;
            }
            const std::string_view token =
                source.substr(start, index - start);
            result.append(token);
            if (PreviousScopedIdentifier(token)) {
                result.append("_previous");
            }
        } else {
            result.push_back(source[index++]);
        }
    }
    return result;
}

struct SemanticSource {
    bool Present = false;
    uint8_t Register = 0;
    uint8_t Component = 0;
};

struct ArithmeticInstructionView {
    nihstro::OpCode::Id Opcode = nihstro::OpCode::Id::NOP;
    nihstro::Instruction Instruction{0U};
    nihstro::SwizzlePattern Swizzle{0U};
    nihstro::DestRegister Destination{0U};
    nihstro::SourceRegister Source1{0U};
    nihstro::SourceRegister Source2{0U};
    bool HasSource2 = false;
    uint8_t AddressRegister = 0U;
};

std::optional<ArithmeticInstructionView> DecodeArithmeticInstruction(
    const Sm3dlPicaDrawPacket& packet, size_t offset) {
    if (offset >= packet.VertexShader.ProgramWordCount) {
        return std::nullopt;
    }
    const nihstro::Instruction instruction{
        packet.VertexShader.Program[offset]};
    const auto opcode = instruction.opcode.Value();
    const auto& info = opcode.GetInfo();
    if (info.type != nihstro::OpCode::Type::Arithmetic) {
        return std::nullopt;
    }
    const size_t swizzleOffset =
        instruction.common.operand_desc_id.Value();
    if (swizzleOffset >= packet.VertexShader.SwizzleWordCount) {
        return std::nullopt;
    }
    const bool inverted =
        (info.subtype & nihstro::OpCode::Info::SrcInversed) != 0U;
    return ArithmeticInstructionView{
        opcode.EffectiveOpCode(),
        instruction,
        nihstro::SwizzlePattern{
            packet.VertexShader.Swizzles[swizzleOffset]},
        instruction.common.dest.Value(),
        instruction.common.GetSrc1(inverted),
        instruction.common.GetSrc2(inverted),
        (info.subtype & nihstro::OpCode::Info::Src2) != 0U,
        static_cast<uint8_t>(
            instruction.common.address_register_index.Value())};
}

uint8_t SourceComponent(const ArithmeticInstructionView& instruction,
                        uint8_t source, uint8_t component) {
    const auto selector =
        source == 1U
            ? instruction.Swizzle.GetSelectorSrc1(component)
            : instruction.Swizzle.GetSelectorSrc2(component);
    return static_cast<uint8_t>(selector);
}

bool SourceNegated(const ArithmeticInstructionView& instruction,
                   uint8_t source) {
    return source == 1U ? instruction.Swizzle.negate_src1.Value()
                        : instruction.Swizzle.negate_src2.Value();
}

bool SourceIdentity(const ArithmeticInstructionView& instruction,
                    uint8_t source) {
    for (uint8_t component = 0U; component < 4U; ++component) {
        if (SourceComponent(instruction, source, component) != component) {
            return false;
        }
    }
    return true;
}

bool IsRegister(const nihstro::SourceRegister& source,
                nihstro::RegisterType type, uint8_t index) {
    return source.GetRegisterType() == type &&
           source.GetIndex() == static_cast<int>(index);
}

bool IsRegister(const nihstro::DestRegister& destination,
                nihstro::RegisterType type, uint8_t index) {
    return destination.GetRegisterType() == type &&
           destination.GetIndex() == static_cast<int>(index);
}

struct CoordinateFeed {
    uint8_t Temporary = 0xffU;
    uint8_t Component = 0xffU;
    bool Present = false;
};

std::optional<std::array<CoordinateFeed, 2U>> ResolveCoordinateOutputFeed(
    const Sm3dlPicaDrawPacket& packet,
    const std::array<SemanticSource, 24U>& semantics) {
    if (!semantics[12U].Present || !semantics[13U].Present) {
        return std::nullopt;
    }
    std::array<CoordinateFeed, 2U> result{};
    for (size_t offset = 0U;
         offset < packet.VertexShader.ProgramWordCount; ++offset) {
        const auto instruction =
            DecodeArithmeticInstruction(packet, offset);
        if (!instruction.has_value() ||
            instruction->Opcode != nihstro::OpCode::Id::MOV ||
            instruction->AddressRegister != 0U ||
            SourceNegated(*instruction, 1U) ||
            instruction->Source1.GetRegisterType() !=
                nihstro::RegisterType::Temporary) {
            continue;
        }
        for (uint8_t coordinateComponent = 0U;
             coordinateComponent < result.size(); ++coordinateComponent) {
            const auto& semantic = semantics[12U + coordinateComponent];
            if (!IsRegister(instruction->Destination,
                            nihstro::RegisterType::Output,
                            semantic.Register) ||
                !instruction->Swizzle.DestComponentEnabled(
                    semantic.Component)) {
                continue;
            }
            const CoordinateFeed candidate{
                static_cast<uint8_t>(instruction->Source1.GetIndex()),
                SourceComponent(*instruction, 1U, semantic.Component),
                true};
            if (result[coordinateComponent].Present &&
                (result[coordinateComponent].Temporary !=
                     candidate.Temporary ||
                 result[coordinateComponent].Component !=
                     candidate.Component)) {
                return std::nullopt;
            }
            result[coordinateComponent] = candidate;
        }
    }
    if (!result[0].Present || !result[1].Present ||
        result[0].Temporary != result[1].Temporary ||
        result[0].Component == result[1].Component) {
        return std::nullopt;
    }
    return result;
}

struct MatrixFeed {
    uint8_t Uniform = 0xffU;
    uint8_t WorkingTemporary = 0xffU;
    bool Present = false;
};

std::optional<MatrixFeed> DecodeMatrixFeed(
    const Sm3dlPicaDrawPacket& packet, size_t offset,
    const CoordinateFeed& coordinate) {
    const auto instruction = DecodeArithmeticInstruction(packet, offset);
    if (!instruction.has_value() ||
        instruction->Opcode != nihstro::OpCode::Id::DP4 ||
        instruction->AddressRegister != 0U ||
        !IsRegister(instruction->Destination,
                    nihstro::RegisterType::Temporary,
                    coordinate.Temporary) ||
        !instruction->Swizzle.DestComponentEnabled(
            coordinate.Component) ||
        SourceNegated(*instruction, 1U) ||
        SourceNegated(*instruction, 2U) ||
        !SourceIdentity(*instruction, 1U) ||
        !SourceIdentity(*instruction, 2U)) {
        return std::nullopt;
    }
    const auto source1Type = instruction->Source1.GetRegisterType();
    const auto source2Type = instruction->Source2.GetRegisterType();
    const bool source1Uniform =
        source1Type == nihstro::RegisterType::FloatUniform;
    const bool source2Uniform =
        source2Type == nihstro::RegisterType::FloatUniform;
    const bool source1Temporary =
        source1Type == nihstro::RegisterType::Temporary;
    const bool source2Temporary =
        source2Type == nihstro::RegisterType::Temporary;
    if (!((source1Uniform && source2Temporary) ||
          (source2Uniform && source1Temporary))) {
        return std::nullopt;
    }
    const auto& uniform =
        source1Uniform ? instruction->Source1 : instruction->Source2;
    const auto& temporary =
        source1Temporary ? instruction->Source1 : instruction->Source2;
    if (uniform.GetIndex() < 0 || uniform.GetIndex() >= 96 ||
        temporary.GetIndex() < 0 || temporary.GetIndex() >= 16) {
        return std::nullopt;
    }
    return MatrixFeed{
        static_cast<uint8_t>(uniform.GetIndex()),
        static_cast<uint8_t>(temporary.GetIndex()), true};
}

std::optional<MatrixFeed> ResolveMatrixFeed(
    const Sm3dlPicaDrawPacket& packet,
    const CoordinateFeed& coordinate) {
    MatrixFeed result{};
    for (size_t offset = 0U;
         offset < packet.VertexShader.ProgramWordCount; ++offset) {
        const auto candidate =
            DecodeMatrixFeed(packet, offset, coordinate);
        if (!candidate.has_value()) {
            continue;
        }
        if (result.Present &&
            (result.Uniform != candidate->Uniform ||
             result.WorkingTemporary !=
                 candidate->WorkingTemporary)) {
            return std::nullopt;
        }
        result = *candidate;
    }
    return result.Present ? std::optional<MatrixFeed>{result}
                          : std::nullopt;
}

struct UniformMove {
    uint8_t DestinationTemporary = 0xffU;
    uint8_t Uniform = 0xffU;
    uint8_t Component = 0xffU;
};

std::optional<UniformMove> DecodeUniformBroadcastMove(
    const Sm3dlPicaDrawPacket& packet, size_t offset,
    uint8_t firstDestinationComponent,
    uint8_t secondDestinationComponent) {
    const auto instruction = DecodeArithmeticInstruction(packet, offset);
    if (!instruction.has_value() ||
        instruction->Opcode != nihstro::OpCode::Id::MOV ||
        instruction->AddressRegister != 0U ||
        SourceNegated(*instruction, 1U) ||
        instruction->Destination.GetRegisterType() !=
            nihstro::RegisterType::Temporary ||
        instruction->Source1.GetRegisterType() !=
            nihstro::RegisterType::FloatUniform ||
        !instruction->Swizzle.DestComponentEnabled(
            firstDestinationComponent) ||
        !instruction->Swizzle.DestComponentEnabled(
            secondDestinationComponent)) {
        return std::nullopt;
    }
    const uint8_t first = SourceComponent(
        *instruction, 1U, firstDestinationComponent);
    const uint8_t second = SourceComponent(
        *instruction, 1U, secondDestinationComponent);
    if (first != second || instruction->Source1.GetIndex() < 0 ||
        instruction->Source1.GetIndex() >= 96 ||
        instruction->Destination.GetIndex() < 0 ||
        instruction->Destination.GetIndex() >= 16) {
        return std::nullopt;
    }
    return UniformMove{
        static_cast<uint8_t>(instruction->Destination.GetIndex()),
        static_cast<uint8_t>(instruction->Source1.GetIndex()), first};
}

struct UniformComparison {
    uint8_t Uniform = 0xffU;
    std::array<uint8_t, 2U> Components{0xffU, 0xffU};
};

std::optional<UniformComparison> DecodeEqualUniformComparison(
    const Sm3dlPicaDrawPacket& packet, size_t offset,
    uint8_t temporary) {
    const auto instruction = DecodeArithmeticInstruction(packet, offset);
    if (!instruction.has_value() ||
        instruction->Opcode != nihstro::OpCode::Id::CMP ||
        instruction->AddressRegister != 0U ||
        SourceNegated(*instruction, 1U) ||
        SourceNegated(*instruction, 2U) ||
        instruction->Instruction.common.compare_op.x.Value() !=
            nihstro::Instruction::Common::CompareOpType::Equal ||
        instruction->Instruction.common.compare_op.y.Value() !=
            nihstro::Instruction::Common::CompareOpType::Equal) {
        return std::nullopt;
    }
    const auto source1Type = instruction->Source1.GetRegisterType();
    const auto source2Type = instruction->Source2.GetRegisterType();
    const bool source1Uniform =
        source1Type == nihstro::RegisterType::FloatUniform;
    const bool source2Uniform =
        source2Type == nihstro::RegisterType::FloatUniform;
    const bool source1Temporary =
        source1Type == nihstro::RegisterType::Temporary &&
        instruction->Source1.GetIndex() == temporary;
    const bool source2Temporary =
        source2Type == nihstro::RegisterType::Temporary &&
        instruction->Source2.GetIndex() == temporary;
    if (!((source1Uniform && source2Temporary) ||
          (source2Uniform && source1Temporary))) {
        return std::nullopt;
    }
    const uint8_t uniformSource = source1Uniform ? 1U : 2U;
    const auto& uniform =
        source1Uniform ? instruction->Source1 : instruction->Source2;
    if (uniform.GetIndex() < 0 || uniform.GetIndex() >= 96) {
        return std::nullopt;
    }
    return UniformComparison{
        static_cast<uint8_t>(uniform.GetIndex()),
        {SourceComponent(*instruction, uniformSource, 0U),
         SourceComponent(*instruction, uniformSource, 1U)}};
}

bool IsConditionalBranch(const Sm3dlPicaDrawPacket& packet,
                         size_t offset, bool referenceX,
                         bool referenceY) {
    if (offset >= packet.VertexShader.ProgramWordCount) {
        return false;
    }
    const nihstro::Instruction instruction{
        packet.VertexShader.Program[offset]};
    return instruction.opcode.Value().EffectiveOpCode() ==
               nihstro::OpCode::Id::IFC &&
           instruction.flow_control.op.Value() ==
               nihstro::Instruction::FlowControlType::And &&
           instruction.flow_control.refx.Value() == referenceX &&
           instruction.flow_control.refy.Value() == referenceY;
}

std::optional<uint8_t> FindEnclosingBooleanUniform(
    const Sm3dlPicaDrawPacket& packet, size_t enclosedOffset,
    size_t beginOffset = 0U) {
    std::optional<uint8_t> result;
    for (size_t offset = beginOffset; offset < enclosedOffset; ++offset) {
        const nihstro::Instruction instruction{
            packet.VertexShader.Program[offset]};
        if (instruction.opcode.Value().EffectiveOpCode() !=
                nihstro::OpCode::Id::IFU ||
            instruction.flow_control.dest_offset.Value() <=
                enclosedOffset) {
            continue;
        }
        const uint32_t booleanUniform =
            instruction.flow_control.bool_uniform_id.Value();
        if (booleanUniform < 16U) {
            result = static_cast<uint8_t>(booleanUniform);
        }
    }
    return result;
}

struct CoordinateSourceRoute {
    Sm3dl::Renderer::PicaVertexTextureCoordinateSourceLayout Layout;
    uint8_t HomogeneousUniform = 0xffU;
    uint8_t HomogeneousComponent = 0xffU;
};

std::optional<CoordinateSourceRoute> DecodeCoordinateSourceRoute(
    const Sm3dlPicaDrawPacket& packet, size_t beginOffset,
    size_t endOffset, uint8_t workingTemporary) {
    for (size_t offset = beginOffset; offset < endOffset; ++offset) {
        const auto instruction =
            DecodeArithmeticInstruction(packet, offset);
        if (!instruction.has_value() ||
            instruction->Opcode != nihstro::OpCode::Id::MUL ||
            instruction->AddressRegister != 0U ||
            !IsRegister(instruction->Destination,
                        nihstro::RegisterType::Temporary,
                        workingTemporary) ||
            !instruction->Swizzle.DestComponentEnabled(0U) ||
            !instruction->Swizzle.DestComponentEnabled(1U) ||
            SourceNegated(*instruction, 1U) ||
            SourceNegated(*instruction, 2U)) {
            continue;
        }
        const auto source1Type = instruction->Source1.GetRegisterType();
        const auto source2Type = instruction->Source2.GetRegisterType();
        const bool source1Uniform =
            source1Type == nihstro::RegisterType::FloatUniform;
        const bool source2Uniform =
            source2Type == nihstro::RegisterType::FloatUniform;
        const bool source1Input =
            source1Type == nihstro::RegisterType::Input;
        const bool source2Input =
            source2Type == nihstro::RegisterType::Input;
        if (!((source1Uniform && source2Input) ||
              (source2Uniform && source1Input))) {
            continue;
        }
        const uint8_t uniformSource = source1Uniform ? 1U : 2U;
        const uint8_t inputSource = source1Input ? 1U : 2U;
        const auto& uniform =
            source1Uniform ? instruction->Source1 : instruction->Source2;
        const auto& input =
            source1Input ? instruction->Source1 : instruction->Source2;
        const uint8_t scaleComponent0 =
            SourceComponent(*instruction, uniformSource, 0U);
        const uint8_t scaleComponent1 =
            SourceComponent(*instruction, uniformSource, 1U);
        if (scaleComponent0 != scaleComponent1 ||
            SourceComponent(*instruction, inputSource, 0U) != 0U ||
            SourceComponent(*instruction, inputSource, 1U) != 1U ||
            uniform.GetIndex() < 0 || uniform.GetIndex() >= 96 ||
            input.GetIndex() < 0 || input.GetIndex() >= 16) {
            continue;
        }
        const auto enabled = FindEnclosingBooleanUniform(
            packet, offset, beginOffset);
        const auto homogeneous = DecodeUniformBroadcastMove(
            packet, offset + 1U, 2U, 3U);
        if (!enabled.has_value() || !homogeneous.has_value() ||
            homogeneous->DestinationTemporary != workingTemporary) {
            continue;
        }
        return CoordinateSourceRoute{
            {static_cast<uint8_t>(input.GetIndex()),
             static_cast<uint8_t>(uniform.GetIndex()),
             scaleComponent0, *enabled},
            homogeneous->Uniform, homogeneous->Component};
    }
    return std::nullopt;
}

std::optional<Sm3dl::Renderer::PicaVertexTextureCoordinateLayout>
DecodeCmbTextureCoordinate0Layout(
    const Sm3dlPicaDrawPacket& packet,
    const std::array<SemanticSource, 24U>& semantics) {
    const auto outputFeed =
        ResolveCoordinateOutputFeed(packet, semantics);
    if (!outputFeed.has_value()) {
        return std::nullopt;
    }
    const auto matrixU = ResolveMatrixFeed(packet, (*outputFeed)[0]);
    const auto matrixV = ResolveMatrixFeed(packet, (*outputFeed)[1]);
    if (!matrixU.has_value() || !matrixV.has_value() ||
        matrixU->WorkingTemporary != matrixV->WorkingTemporary) {
        return std::nullopt;
    }

    for (size_t matrixOffset = 5U;
         matrixOffset + 1U < packet.VertexShader.ProgramWordCount;
         ++matrixOffset) {
        const auto directU = DecodeMatrixFeed(
            packet, matrixOffset, (*outputFeed)[0]);
        const auto directV = DecodeMatrixFeed(
            packet, matrixOffset + 1U, (*outputFeed)[1]);
        if (!directU.has_value() || !directV.has_value() ||
            directU->Uniform != matrixU->Uniform ||
            directV->Uniform != matrixV->Uniform ||
            directU->WorkingTemporary !=
                matrixU->WorkingTemporary ||
            directV->WorkingTemporary !=
                matrixV->WorkingTemporary) {
            continue;
        }

        const auto selector = DecodeUniformBroadcastMove(
            packet, matrixOffset - 2U, 0U, 1U);
        const nihstro::Instruction resolverCall{
            packet.VertexShader.Program[matrixOffset - 1U]};
        const auto mode = DecodeUniformBroadcastMove(
            packet, matrixOffset - 5U, 0U, 1U);
        const auto modeComparison = DecodeEqualUniformComparison(
            packet, matrixOffset - 4U,
            mode.has_value() ? mode->DestinationTemporary : 0xffU);
        if (!selector.has_value() || !mode.has_value() ||
            !modeComparison.has_value() ||
            resolverCall.opcode.Value().EffectiveOpCode() !=
                nihstro::OpCode::Id::CALL ||
            !IsConditionalBranch(packet, matrixOffset - 3U, false,
                                 false)) {
            continue;
        }
        const auto coordinateEnable = FindEnclosingBooleanUniform(
            packet, matrixOffset - 5U);
        if (!coordinateEnable.has_value()) {
            continue;
        }

        const size_t resolverBegin =
            resolverCall.flow_control.dest_offset.Value();
        const size_t resolverEnd =
            resolverBegin +
            resolverCall.flow_control.num_instructions.Value();
        if (resolverEnd > packet.VertexShader.ProgramWordCount ||
            resolverBegin + 3U >= resolverEnd) {
            continue;
        }
        const auto sourceComparison = DecodeEqualUniformComparison(
            packet, resolverBegin,
            selector->DestinationTemporary);
        if (!sourceComparison.has_value() ||
            !IsConditionalBranch(packet, resolverBegin + 2U, true,
                                 false)) {
            continue;
        }
        const nihstro::Instruction firstBranch{
            packet.VertexShader.Program[resolverBegin + 2U]};
        const size_t secondBranchOffset =
            firstBranch.flow_control.dest_offset.Value();
        if (secondBranchOffset >= resolverEnd ||
            !IsConditionalBranch(packet, secondBranchOffset, false,
                                 true)) {
            continue;
        }
        const nihstro::Instruction secondBranch{
            packet.VertexShader.Program[secondBranchOffset]};
        const size_t thirdRouteOffset =
            secondBranch.flow_control.dest_offset.Value();
        const size_t thirdRouteEnd =
            thirdRouteOffset +
            secondBranch.flow_control.num_instructions.Value();
        if (thirdRouteOffset >= resolverEnd ||
            thirdRouteEnd > resolverEnd) {
            continue;
        }

        const std::array<std::optional<CoordinateSourceRoute>, 3U>
            routes{
                DecodeCoordinateSourceRoute(
                    packet, resolverBegin + 3U,
                    secondBranchOffset,
                    matrixU->WorkingTemporary),
                DecodeCoordinateSourceRoute(
                    packet, secondBranchOffset + 1U,
                    thirdRouteOffset,
                    matrixU->WorkingTemporary),
                DecodeCoordinateSourceRoute(
                    packet, thirdRouteOffset, thirdRouteEnd,
                    matrixU->WorkingTemporary)};
        if (!routes[0].has_value() || !routes[1].has_value() ||
            !routes[2].has_value() ||
            routes[0]->HomogeneousUniform !=
                routes[1]->HomogeneousUniform ||
            routes[0]->HomogeneousUniform !=
                routes[2]->HomogeneousUniform ||
            routes[0]->HomogeneousComponent !=
                routes[1]->HomogeneousComponent ||
            routes[0]->HomogeneousComponent !=
                routes[2]->HomogeneousComponent) {
            continue;
        }

        Sm3dl::Renderer::PicaVertexTextureCoordinateLayout layout;
        layout.Operation = Sm3dl::Renderer::
            PicaVertexTextureCoordinateOperation::CmbAffine;
        layout.EnableBooleanUniform = *coordinateEnable;
        layout.SourceSelectorUniform = selector->Uniform;
        layout.SourceSelectorComponent = selector->Component;
        layout.SourceSelectorConstantUniform =
            sourceComparison->Uniform;
        layout.SourceSelectorConstantComponents =
            sourceComparison->Components;
        layout.CoordinateModeUniform = mode->Uniform;
        layout.CoordinateModeComponent = mode->Component;
        layout.CoordinateModeConstantUniform =
            modeComparison->Uniform;
        layout.CoordinateModeConstantComponents =
            modeComparison->Components;
        layout.MatrixRowUUniform = matrixU->Uniform;
        layout.MatrixRowVUniform = matrixV->Uniform;
        layout.HomogeneousUniform =
            routes[0]->HomogeneousUniform;
        layout.HomogeneousComponent =
            routes[0]->HomogeneousComponent;
        layout.SourceCount = 3U;
        for (size_t route = 0U; route < routes.size(); ++route) {
            layout.Sources[route] = routes[route]->Layout;
        }
        if (layout.Available()) {
            return layout;
        }
    }
    return std::nullopt;
}

bool SameRegister(const nihstro::SourceRegister& left, const nihstro::SourceRegister& right) {
    return left.GetRegisterType() == right.GetRegisterType() && left.GetIndex() == right.GetIndex();
}

bool SameRegister(const nihstro::DestRegister& left, const nihstro::DestRegister& right) {
    return left.GetRegisterType() == right.GetRegisterType() && left.GetIndex() == right.GetIndex();
}

struct DotMatrixChain {
    size_t Offset = 0U;
    uint8_t FirstUniform = 0xffU;
    uint8_t AddressRegister = 0U;
    nihstro::DestRegister Destination{ 0U };
    nihstro::SourceRegister Value{ 0U };
};

std::optional<uint8_t> SingleDestinationComponent(const ArithmeticInstructionView& instruction) {
    std::optional<uint8_t> result;
    for (uint8_t component = 0U; component < 4U; ++component) {
        if (!instruction.Swizzle.DestComponentEnabled(component)) {
            continue;
        }
        if (result.has_value()) {
            return std::nullopt;
        }
        result = component;
    }
    return result;
}

std::optional<DotMatrixChain> DecodeDotMatrixChain(const Sm3dlPicaDrawPacket& packet, size_t offset,
                                                   nihstro::OpCode::Id opcode, uint8_t rowCount) {
    DotMatrixChain result;
    result.Offset = offset;
    for (uint8_t row = 0U; row < rowCount; ++row) {
        const auto instruction = DecodeArithmeticInstruction(packet, offset + row);
        if (!instruction.has_value() || instruction->Opcode != opcode || SourceNegated(*instruction, 1U) ||
            SourceNegated(*instruction, 2U) || !SourceIdentity(*instruction, 1U) || !SourceIdentity(*instruction, 2U)) {
            return std::nullopt;
        }
        const auto destinationComponent = SingleDestinationComponent(*instruction);
        if (!destinationComponent.has_value() || *destinationComponent != row) {
            return std::nullopt;
        }
        const bool source1Uniform = instruction->Source1.GetRegisterType() == nihstro::RegisterType::FloatUniform;
        const bool source2Uniform = instruction->Source2.GetRegisterType() == nihstro::RegisterType::FloatUniform;
        if (source1Uniform == source2Uniform) {
            return std::nullopt;
        }
        const auto& uniform = source1Uniform ? instruction->Source1 : instruction->Source2;
        const auto& value = source1Uniform ? instruction->Source2 : instruction->Source1;
        if (uniform.GetIndex() < 0 || uniform.GetIndex() >= 96) {
            return std::nullopt;
        }
        if (row == 0U) {
            result.FirstUniform = static_cast<uint8_t>(uniform.GetIndex());
            result.AddressRegister = instruction->AddressRegister;
            result.Destination = instruction->Destination;
            result.Value = value;
        } else if (uniform.GetIndex() != static_cast<int>(result.FirstUniform + row) ||
                   instruction->AddressRegister != result.AddressRegister ||
                   !SameRegister(instruction->Destination, result.Destination) || !SameRegister(value, result.Value)) {
            return std::nullopt;
        }
    }
    return result;
}

template <typename Predicate>
std::optional<DotMatrixChain> FindConsistentDotMatrixChain(const Sm3dlPicaDrawPacket& packet,
                                                           nihstro::OpCode::Id opcode, uint8_t rowCount,
                                                           Predicate&& predicate) {
    std::optional<DotMatrixChain> result;
    for (size_t offset = 0U; offset + rowCount <= packet.VertexShader.ProgramWordCount; ++offset) {
        const auto candidate = DecodeDotMatrixChain(packet, offset, opcode, rowCount);
        if (!candidate.has_value() || !predicate(*candidate)) {
            continue;
        }
        if (result.has_value() &&
            (result->FirstUniform != candidate->FirstUniform || result->AddressRegister != candidate->AddressRegister ||
             !SameRegister(result->Destination, candidate->Destination) ||
             !SameRegister(result->Value, candidate->Value))) {
            return std::nullopt;
        }
        if (!result.has_value()) {
            result = candidate;
        }
    }
    return result;
}

std::optional<uint8_t> DecodeMovaTemporary(const Sm3dlPicaDrawPacket& packet, size_t offset) {
    const auto instruction = DecodeArithmeticInstruction(packet, offset);
    if (!instruction.has_value() || instruction->Opcode != nihstro::OpCode::Id::MOVA ||
        instruction->Source1.GetRegisterType() != nihstro::RegisterType::Temporary || SourceNegated(*instruction, 1U) ||
        instruction->Source1.GetIndex() < 0 || instruction->Source1.GetIndex() >= 16) {
        return std::nullopt;
    }
    return static_cast<uint8_t>(instruction->Source1.GetIndex());
}

struct InputMultiplyFeed {
    uint8_t InputRegister = 0xffU;
    uint8_t InputComponent = 0xffU;
    uint8_t DestinationMask = 0U;
};

std::optional<InputMultiplyFeed> DecodeInputMultiplyFeed(const Sm3dlPicaDrawPacket& packet, size_t offset,
                                                         uint8_t destinationTemporary) {
    const auto instruction = DecodeArithmeticInstruction(packet, offset);
    if (!instruction.has_value() || instruction->Opcode != nihstro::OpCode::Id::MUL ||
        instruction->AddressRegister != 0U ||
        !IsRegister(instruction->Destination, nihstro::RegisterType::Temporary, destinationTemporary) ||
        SourceNegated(*instruction, 1U) || SourceNegated(*instruction, 2U)) {
        return std::nullopt;
    }
    const bool source1Input = instruction->Source1.GetRegisterType() == nihstro::RegisterType::Input;
    const bool source2Input = instruction->Source2.GetRegisterType() == nihstro::RegisterType::Input;
    const bool source1Uniform = instruction->Source1.GetRegisterType() == nihstro::RegisterType::FloatUniform;
    const bool source2Uniform = instruction->Source2.GetRegisterType() == nihstro::RegisterType::FloatUniform;
    if (!((source1Input && source2Uniform) || (source2Input && source1Uniform))) {
        return std::nullopt;
    }
    const uint8_t inputSource = source1Input ? 1U : 2U;
    const auto& input = source1Input ? instruction->Source1 : instruction->Source2;
    uint8_t destinationMask = 0U;
    std::optional<uint8_t> inputComponent;
    for (uint8_t component = 0U; component < 4U; ++component) {
        if (!instruction->Swizzle.DestComponentEnabled(component)) {
            continue;
        }
        destinationMask |= static_cast<uint8_t>(1U << component);
        const uint8_t sourceComponent = SourceComponent(*instruction, inputSource, component);
        if (inputComponent.has_value() && *inputComponent != sourceComponent) {
            return std::nullopt;
        }
        inputComponent = sourceComponent;
    }
    if (!inputComponent.has_value() || input.GetIndex() < 0 || input.GetIndex() >= 16) {
        return std::nullopt;
    }
    return InputMultiplyFeed{ static_cast<uint8_t>(input.GetIndex()), *inputComponent, destinationMask };
}

struct UniformBranch {
    size_t Offset = 0U;
    size_t ThenBegin = 0U;
    size_t ElseBegin = 0U;
    size_t End = 0U;
    uint8_t BooleanUniform = 0xffU;
};

std::optional<UniformBranch> DecodeUniformBranch(const Sm3dlPicaDrawPacket& packet, size_t offset) {
    if (offset >= packet.VertexShader.ProgramWordCount) {
        return std::nullopt;
    }
    const nihstro::Instruction instruction{ packet.VertexShader.Program[offset] };
    if (instruction.opcode.Value().EffectiveOpCode() != nihstro::OpCode::Id::IFU) {
        return std::nullopt;
    }
    const size_t elseBegin = instruction.flow_control.dest_offset.Value();
    const size_t end = elseBegin + instruction.flow_control.num_instructions.Value();
    const uint32_t booleanUniform = instruction.flow_control.bool_uniform_id.Value();
    if (offset + 1U > elseBegin || elseBegin > end || end > packet.VertexShader.ProgramWordCount ||
        booleanUniform >= 16U) {
        return std::nullopt;
    }
    return UniformBranch{ offset, offset + 1U, elseBegin, end, static_cast<uint8_t>(booleanUniform) };
}

bool Contains(size_t begin, size_t end, size_t offset) {
    return begin <= offset && offset < end;
}

struct CmbTransformPrograms {
    std::optional<Sm3dl::Renderer::PicaVertexTransformLayout> Transform;
    std::optional<Sm3dl::Renderer::PicaVertexSkeletonLayout> Skeleton;
};

CmbTransformPrograms DecodeCmbTransformPrograms(const Sm3dlPicaDrawPacket& packet,
                                                const std::array<SemanticSource, 24U>& semantics) {
    CmbTransformPrograms result;
    if (!semantics[0U].Present || !semantics[1U].Present || !semantics[2U].Present || !semantics[3U].Present) {
        return result;
    }
    const auto projection =
        FindConsistentDotMatrixChain(packet, nihstro::OpCode::Id::DP4, 4U, [&](const DotMatrixChain& chain) {
            if (chain.AddressRegister != 0U || chain.Destination.GetRegisterType() != nihstro::RegisterType::Output) {
                return false;
            }
            for (uint8_t component = 0U; component < 4U; ++component) {
                if (semantics[component].Register != chain.Destination.GetIndex() ||
                    semantics[component].Component != component) {
                    return false;
                }
            }
            return true;
        });
    if (!projection.has_value() || projection->Value.GetRegisterType() != nihstro::RegisterType::Temporary) {
        return result;
    }
    const auto view =
        FindConsistentDotMatrixChain(packet, nihstro::OpCode::Id::DP4, 3U, [&](const DotMatrixChain& chain) {
            return chain.AddressRegister == 0U &&
                   chain.Destination.GetRegisterType() == nihstro::RegisterType::Temporary &&
                   chain.Destination.GetIndex() == projection->Value.GetIndex() &&
                   chain.Value.GetRegisterType() == nihstro::RegisterType::Temporary;
        });
    if (!view.has_value()) {
        return result;
    }
    const auto model =
        FindConsistentDotMatrixChain(packet, nihstro::OpCode::Id::DP4, 3U, [&](const DotMatrixChain& chain) {
            return chain.AddressRegister == 0U &&
                   chain.Destination.GetRegisterType() == nihstro::RegisterType::Temporary &&
                   chain.Destination.GetIndex() == view->Value.GetIndex() &&
                   chain.Value.GetRegisterType() == nihstro::RegisterType::Input;
        });
    if (!model.has_value()) {
        return result;
    }
    const auto normal =
        FindConsistentDotMatrixChain(packet, nihstro::OpCode::Id::DP3, 3U, [&](const DotMatrixChain& chain) {
            return chain.AddressRegister == 0U && chain.FirstUniform == model->FirstUniform &&
                   chain.Value.GetRegisterType() == nihstro::RegisterType::Input;
        });
    if (!normal.has_value()) {
        return result;
    }

    Sm3dl::Renderer::PicaVertexTransformLayout transform;
    transform.Operation = Sm3dl::Renderer::PicaVertexTransformOperation::ModelViewProjection3x4;
    transform.ProjectionFirstUniform = projection->FirstUniform;
    transform.ProjectionRowCount = 4U;
    transform.ViewFirstUniform = view->FirstUniform;
    transform.ViewRowCount = 3U;
    transform.ModelFirstUniform = model->FirstUniform;
    transform.ModelRowCount = 3U;
    transform.PositionInputRegister = static_cast<uint8_t>(model->Value.GetIndex());
    transform.NormalInputRegister = static_cast<uint8_t>(normal->Value.GetIndex());
    if (!transform.Available()) {
        return result;
    }
    result.Transform = transform;

    const auto indexedPosition =
        FindConsistentDotMatrixChain(packet, nihstro::OpCode::Id::DP4, 3U, [&](const DotMatrixChain& chain) {
            return chain.AddressRegister != 0U && chain.FirstUniform == model->FirstUniform &&
                   chain.Value.GetRegisterType() == nihstro::RegisterType::Temporary;
        });
    if (!indexedPosition.has_value() || indexedPosition->Offset == 0U) {
        return result;
    }
    const auto indexedNormal =
        FindConsistentDotMatrixChain(packet, nihstro::OpCode::Id::DP3, 3U, [&](const DotMatrixChain& chain) {
            return chain.AddressRegister != 0U && chain.FirstUniform == model->FirstUniform &&
                   chain.Value.GetRegisterType() == nihstro::RegisterType::Temporary;
        });
    const auto addressTemporary = DecodeMovaTemporary(packet, indexedPosition->Offset - 1U);
    if (!indexedNormal.has_value() || !addressTemporary.has_value()) {
        return result;
    }
    const size_t paletteRoutine = indexedPosition->Offset - 1U;
    std::vector<size_t> paletteCalls;
    std::array<bool, 4U> influenceComponents{};
    std::optional<uint8_t> boneIndexInput;
    std::optional<uint8_t> boneWeightInput;
    for (size_t offset = 0U; offset < packet.VertexShader.ProgramWordCount; ++offset) {
        const nihstro::Instruction instruction{ packet.VertexShader.Program[offset] };
        if (instruction.opcode.Value().EffectiveOpCode() != nihstro::OpCode::Id::CALL ||
            instruction.flow_control.dest_offset.Value() != paletteRoutine) {
            continue;
        }
        paletteCalls.push_back(offset);
        const size_t begin = offset > 3U ? offset - 3U : 0U;
        for (size_t feedOffset = begin; feedOffset < offset; ++feedOffset) {
            const auto feed = DecodeInputMultiplyFeed(packet, feedOffset, *addressTemporary);
            if (!feed.has_value()) {
                continue;
            }
            if ((feed->DestinationMask & 0x3U) != 0U) {
                if (boneIndexInput.has_value() && *boneIndexInput != feed->InputRegister) {
                    return result;
                }
                boneIndexInput = feed->InputRegister;
                if (feed->InputComponent < influenceComponents.size()) {
                    influenceComponents[feed->InputComponent] = true;
                }
            }
            if ((feed->DestinationMask & (1U << 3U)) != 0U) {
                if (boneWeightInput.has_value() && *boneWeightInput != feed->InputRegister) {
                    return result;
                }
                boneWeightInput = feed->InputRegister;
            }
        }
    }
    if (paletteCalls.empty() || !boneIndexInput.has_value() || !boneWeightInput.has_value()) {
        return result;
    }

    std::optional<uint8_t> skeletonEnable;
    std::optional<uint8_t> multipleInfluenceEnable;
    uint8_t maximumInfluences =
        static_cast<uint8_t>(std::count(influenceComponents.begin(), influenceComponents.end(), true));
    for (size_t offset = 0U; offset < packet.VertexShader.ProgramWordCount; ++offset) {
        const auto branch = DecodeUniformBranch(packet, offset);
        if (!branch.has_value()) {
            continue;
        }
        const auto countCalls = [&](size_t begin, size_t end) {
            return static_cast<uint8_t>(std::count_if(paletteCalls.begin(), paletteCalls.end(),
                                                      [&](size_t call) { return Contains(begin, end, call); }));
        };
        const uint8_t thenCalls = countCalls(branch->ThenBegin, branch->ElseBegin);
        const uint8_t elseCalls = countCalls(branch->ElseBegin, branch->End);
        const bool modelInThen = Contains(branch->ThenBegin, branch->ElseBegin, model->Offset);
        const bool modelInElse = Contains(branch->ElseBegin, branch->End, model->Offset);
        if ((modelInThen && elseCalls != 0U) || (modelInElse && thenCalls != 0U)) {
            skeletonEnable = branch->BooleanUniform;
        }
        if ((thenCalls > 1U && elseCalls == 1U) || (elseCalls > 1U && thenCalls == 1U)) {
            multipleInfluenceEnable = branch->BooleanUniform;
            maximumInfluences = std::max(maximumInfluences, std::max(thenCalls, elseCalls));
        }
    }
    if (!skeletonEnable.has_value() || maximumInfluences == 0U || maximumInfluences > 4U) {
        return result;
    }

    Sm3dl::Renderer::PicaVertexSkeletonLayout skeleton;
    skeleton.Operation = Sm3dl::Renderer::PicaVertexSkeletonOperation::MatrixPalette3x4;
    skeleton.EnableBooleanUniform = *skeletonEnable;
    skeleton.MultipleInfluenceBooleanUniform =
        multipleInfluenceEnable.value_or(Sm3dl::Renderer::PicaVertexSkeletonLayout::Unavailable);
    skeleton.PaletteFirstUniform = model->FirstUniform;
    skeleton.RowsPerMatrix = 3U;
    skeleton.BoneIndexInputRegister = *boneIndexInput;
    skeleton.BoneWeightInputRegister = *boneWeightInput;
    skeleton.MaximumInfluences = maximumInfluences;
    if (skeleton.Available()) {
        result.Skeleton = skeleton;
    }
    return result;
}

std::optional<Fast::Renderer3ds::PicaVertexUniformComponent> DecodeScalarUniform(
    const ArithmeticInstructionView& instruction, uint8_t source) {
    const auto& reg = source == 1U ? instruction.Source1 : instruction.Source2;
    if (reg.GetRegisterType() != nihstro::RegisterType::FloatUniform ||
        reg.GetIndex() < 0 || reg.GetIndex() >= 96 ||
        instruction.AddressRegister != 0U || SourceNegated(instruction, source)) return std::nullopt;
    std::optional<uint8_t> component;
    for (uint8_t output = 0; output < 4U; ++output) {
        if (!instruction.Swizzle.DestComponentEnabled(output)) continue;
        const auto value = SourceComponent(instruction, source, output);
        if (component && *component != value) return std::nullopt;
        component = value;
    }
    if (!component) return std::nullopt;
    return Fast::Renderer3ds::PicaVertexUniformComponent{
        static_cast<uint8_t>(reg.GetIndex()), *component};
}

std::optional<Fast::Renderer3ds::PicaVertexUniformComponent> DecodeInputScale(
    const ArithmeticInstructionView& instruction, uint8_t input) {
    if (instruction.Opcode != nihstro::OpCode::Id::MUL) return std::nullopt;
    if (IsRegister(instruction.Source1, nihstro::RegisterType::Input, input) &&
        !SourceNegated(instruction, 1U)) return DecodeScalarUniform(instruction, 2U);
    if (IsRegister(instruction.Source2, nihstro::RegisterType::Input, input) &&
        !SourceNegated(instruction, 2U)) return DecodeScalarUniform(instruction, 1U);
    return std::nullopt;
}

std::optional<Fast::Renderer3ds::PicaVertexSurfaceLayout> DecodeCmbSurface(
    const Sm3dlPicaDrawPacket& packet, const CmbTransformPrograms& transforms) {
    using namespace Fast::Renderer3ds;
    using Op = nihstro::OpCode::Id;
    using Reg = nihstro::RegisterType;
    if (!transforms.Transform) return std::nullopt;
    const auto& transform = *transforms.Transform;
    const auto modelNormal = FindConsistentDotMatrixChain(packet, Op::DP3, 3U,
        [&](const DotMatrixChain& chain) {
            return chain.AddressRegister == 0U &&
                   chain.FirstUniform == transform.ModelFirstUniform &&
                   IsRegister(chain.Value, Reg::Input, transform.NormalInputRegister);
        });
    if (!modelNormal || modelNormal->Destination.GetRegisterType() != Reg::Temporary) return std::nullopt;
    const auto viewNormal = FindConsistentDotMatrixChain(packet, Op::DP3, 3U,
        [&](const DotMatrixChain& chain) {
            return chain.AddressRegister == 0U && chain.FirstUniform == transform.ViewFirstUniform &&
                   IsRegister(chain.Value, Reg::Temporary, static_cast<uint8_t>(modelNormal->Destination.GetIndex())) &&
                   chain.Destination.GetRegisterType() == Reg::Temporary;
        });
    if (!viewNormal) return std::nullopt;
    PicaVertexSurfaceLayout surface;
    surface.ViewNormalTemporary = static_cast<uint8_t>(viewNormal->Destination.GetIndex());
    // A temporary exported at main-end must not have a later writer. Reject
    // unsupported programs rather than guessing a register from generated text.
    for (size_t offset = viewNormal->Offset + 3U; offset < packet.VertexShader.ProgramWordCount; ++offset) {
        const auto arithmetic = DecodeArithmeticInstruction(packet, offset);
        if (arithmetic && arithmetic->Opcode != Op::CMP && arithmetic->Opcode != Op::MOVA &&
            IsRegister(arithmetic->Destination, Reg::Temporary, surface.ViewNormalTemporary)) return std::nullopt;
        const nihstro::Instruction instruction{packet.VertexShader.Program[offset]};
        const auto op = instruction.opcode.Value().EffectiveOpCode();
        if ((op == Op::MAD || op == Op::MADI) &&
            IsRegister(instruction.mad.dest.Value(), Reg::Temporary, surface.ViewNormalTemporary)) return std::nullopt;
    }

    std::optional<UniformBranch> lighting;
    for (size_t offset = 0; offset < packet.VertexShader.ProgramWordCount; ++offset) {
        const auto branch = DecodeUniformBranch(packet, offset);
        if (!branch || branch->ThenBegin + 11U >= branch->ElseBegin) continue;
        const auto diffuse = DecodeArithmeticInstruction(packet, branch->ThenBegin);
        const auto ambient = DecodeArithmeticInstruction(packet, branch->ThenBegin + 1U);
        if (!diffuse || !ambient || diffuse->Opcode != Op::MOV || ambient->Opcode != Op::MOV ||
            diffuse->Source1.GetRegisterType() != Reg::FloatUniform ||
            ambient->Source1.GetRegisterType() != Reg::FloatUniform ||
            diffuse->AddressRegister != 0U || ambient->AddressRegister != 0U ||
            SourceNegated(*diffuse, 1U) || SourceNegated(*ambient, 1U) ||
            !SourceIdentity(*diffuse, 1U) || !SourceIdentity(*ambient, 1U)) continue;
        auto candidate = surface;
        bool valid = true;
        for (uint8_t slot = 0; slot < 3U; ++slot) {
            const auto dot = DecodeArithmeticInstruction(packet, branch->ThenBegin + 2U + slot);
            const auto flag = DecodeArithmeticInstruction(packet, branch->ThenBegin + 7U + slot);
            if (!dot || !flag || dot->Opcode != Op::DP3 || flag->Opcode != Op::MOV ||
                dot->AddressRegister != 0U || flag->AddressRegister != 0U ||
                dot->Source1.GetRegisterType() != Reg::FloatUniform ||
                !IsRegister(dot->Source2, Reg::Temporary, surface.ViewNormalTemporary) ||
                !SourceNegated(*dot, 1U) || SourceNegated(*dot, 2U) ||
                !SourceIdentity(*dot, 1U) || !SourceIdentity(*dot, 2U) ||
                !IsRegister(flag->Source1, Reg::FloatUniform, static_cast<uint8_t>(dot->Source1.GetIndex())) ||
                SourceComponent(*flag, 1U, slot) != 3U) {
                valid = false;
                break;
            }
            candidate.LightDirectionUniforms[slot] = static_cast<uint8_t>(dot->Source1.GetIndex());
        }
        const auto compare = DecodeArithmeticInstruction(packet, branch->ThenBegin + 10U);
        if (!valid || !compare || compare->Opcode != Op::CMP ||
            compare->Source1.GetRegisterType() != Reg::FloatUniform ||
            SourceComponent(*compare, 1U, 0U) != SourceComponent(*compare, 1U, 1U) ||
            compare->Instruction.common.compare_op.x.Value() != nihstro::Instruction::Common::CompareOpType::Equal ||
            compare->Instruction.common.compare_op.y.Value() != nihstro::Instruction::Common::CompareOpType::Equal)
            continue;
        if (lighting) return std::nullopt;
        lighting = branch;
        candidate.LightingBooleanUniform = branch->BooleanUniform;
        candidate.DiffuseUniform = static_cast<uint8_t>(diffuse->Source1.GetIndex());
        candidate.AmbientUniform = static_cast<uint8_t>(ambient->Source1.GetIndex());
        candidate.LightEnabledValue = {static_cast<uint8_t>(compare->Source1.GetIndex()),
                                       SourceComponent(*compare, 1U, 0U)};
        surface = candidate;
    }
    if (!lighting) return std::nullopt;
    for (size_t offset = lighting->ThenBegin; offset < lighting->ElseBegin; ++offset) {
        const auto branch = DecodeUniformBranch(packet, offset);
        if (!branch || branch->ThenBegin >= branch->ElseBegin) continue;
        const auto multiply = DecodeArithmeticInstruction(packet, branch->ThenBegin);
        if (!multiply || multiply->Opcode != Op::MUL) continue;
        const uint8_t inputSource = multiply->Source1.GetRegisterType() == Reg::Input ? 1U : 2U;
        const auto& input = inputSource == 1U ? multiply->Source1 : multiply->Source2;
        if (input.GetRegisterType() != Reg::Input || !SourceIdentity(*multiply, inputSource)) continue;
        const auto scale = DecodeInputScale(*multiply, static_cast<uint8_t>(input.GetIndex()));
        if (!scale || surface.TintScale.Available()) return std::nullopt;
        surface.TintScale = *scale;
        surface.TintBooleanUniform = branch->BooleanUniform;
        surface.TintInputRegister = static_cast<uint8_t>(input.GetIndex());
    }
    if (!surface.Available()) return std::nullopt;

    if (transforms.Skeleton) {
        const auto& skeleton = *transforms.Skeleton;
        bool positionScaleAmbiguous = false;
        const auto merge = [](PicaVertexUniformComponent& target,
                              const std::optional<PicaVertexUniformComponent>& value) {
            if (!value) return true;
            if (target.Available() && target != *value) return false;
            target = *value;
            return true;
        };
        for (size_t offset = 0; offset < packet.VertexShader.ProgramWordCount; ++offset) {
            const auto instruction = DecodeArithmeticInstruction(packet, offset);
            if (!instruction) continue;
            if (!merge(surface.BoneIndexScale, DecodeInputScale(*instruction, skeleton.BoneIndexInputRegister)) ||
                !merge(surface.BoneWeightScale, DecodeInputScale(*instruction, skeleton.BoneWeightInputRegister)) ||
                !merge(surface.SkinnedNormalScale, DecodeInputScale(*instruction, transform.NormalInputRegister)))
                return std::nullopt;
            if (const auto scale = DecodeInputScale(*instruction, transform.PositionInputRegister)) {
                if (surface.SkinnedPositionScale.Available() && surface.SkinnedPositionScale != *scale)
                    positionScaleAmbiguous = true;
                surface.SkinnedPositionScale = *scale;
            }
            if (instruction->Opcode != Op::MOV || offset + 1U >= packet.VertexShader.ProgramWordCount) continue;
            const auto count = DecodeScalarUniform(*instruction, 1U);
            const auto compare = DecodeArithmeticInstruction(packet, offset + 1U);
            if (!count || !compare || compare->Opcode != Op::CMP ||
                compare->Source1.GetRegisterType() != Reg::FloatUniform ||
                instruction->Destination.GetRegisterType() != Reg::Temporary ||
                !IsRegister(compare->Source2, Reg::Temporary, static_cast<uint8_t>(instruction->Destination.GetIndex())) ||
                compare->Instruction.common.compare_op.x.Value() != nihstro::Instruction::Common::CompareOpType::LessEqual ||
                compare->Instruction.common.compare_op.y.Value() != nihstro::Instruction::Common::CompareOpType::LessEqual)
                continue;
            if (!merge(surface.InfluenceCount, count)) return std::nullopt;
            for (uint8_t axis = 0; axis < 2U; ++axis) {
                const PicaVertexUniformComponent threshold{
                    static_cast<uint8_t>(compare->Source1.GetIndex()), SourceComponent(*compare, 1U, axis)};
                if (!merge(surface.AdditionalInfluenceThresholds[axis], threshold)) return std::nullopt;
            }
        }
        if (!surface.SkinnedNormalsAvailable()) return std::nullopt;
        if (positionScaleAmbiguous) surface.SkinnedPositionScale = {};
    }
    return surface;
}

std::array<SemanticSource, 24> DecodeOutputSemantics(
    uint32_t outputMask,
    const std::array<uint32_t, 7>& outputMapRegisters) noexcept {
    std::array<SemanticSource, 24> semantics{};
    size_t packedOutput = 0U;
    for (size_t outputRegister = 0U; outputRegister < 16U; ++outputRegister) {
        if ((outputMask & (1U << outputRegister)) == 0U) {
            continue;
        }
        if (packedOutput < outputMapRegisters.size()) {
            const uint32_t map = outputMapRegisters[packedOutput];
            for (size_t component = 0U; component < 4U; ++component) {
                const uint8_t semantic =
                    static_cast<uint8_t>((map >> (component * 8U)) & 0x1FU);
                if (semantic < semantics.size()) {
                    semantics[semantic] = {
                        true, static_cast<uint8_t>(outputRegister),
                        static_cast<uint8_t>(component)};
                }
            }
        }
        ++packedOutput;
    }
    return semantics;
}

uint64_t ComputePositionLiveOutputMask(
    const std::array<SemanticSource, 24>& semantics) noexcept {
    uint64_t mask = 0ULL;
    for (size_t s = 0U; s < 4U; ++s) {
        if (semantics[s].Present && semantics[s].Register < 16U &&
            semantics[s].Component < 4U) {
            mask |= uint64_t{1} << (static_cast<uint32_t>(semantics[s].Register) * 4U +
                                    static_cast<uint32_t>(semantics[s].Component));
        }
    }
    return mask;
}

std::string AssembleVertexShaderGlsl(
    const std::string& body,
    const std::array<SemanticSource, 24>& semantics,
    bool positionOnly,
    bool canonicalizeNormalQuaternion,
    Sm3dlPicaTemporalVertexProgram* temporalProgram,
    size_t* registerStateBeginOut = nullptr,
    bool emitInvariantPosition = false,
    bool biasTexcoordV = false) {
    using Sm3dl::Renderer::PicaVertexShaderHook;
    const auto setHook = [&](PicaVertexShaderHook hook, size_t offset) {
        if (temporalProgram != nullptr) {
            temporalProgram->Hooks.Offsets[static_cast<size_t>(hook)] = offset;
        }
    };

    const bool emitCanonicalizeNormquat =
        !positionOnly &&
        canonicalizeNormalQuaternion &&
        (semantics[4].Present || semantics[5].Present ||
         semantics[6].Present || semantics[7].Present);

    PicaShaderSourceBuilder source(body.size() + 4096U);
    source << "#version 450\n";
    if (emitInvariantPosition) {
        source << "invariant gl_Position;\n";
    }
    for (size_t index = 0; index < 16U; ++index) {
        source << "layout(location=" << index << ") in vec4 "
               << InputRegisterName(static_cast<uint32_t>(index)) << ";\n";
    }
    if (!positionOnly) {
        source << "layout(location=0) out vec4 pica_primary_color;\n"
                  "layout(location=1) out vec2 pica_texcoord0;\n"
                  "layout(location=2) out vec2 pica_texcoord1;\n"
                  "layout(location=3) out vec2 pica_texcoord2;\n"
                  "layout(location=4) out float pica_texcoord0_w;\n"
                  "layout(location=5) out vec4 pica_normquat;\n"
                  "layout(location=6) out vec3 pica_view;\n";
    }
    source << "layout(set=0,binding=0,std140) uniform PicaVertexUniforms {\n"
              "    uint b;\n"
              "    int flip_viewport;\n";
    if (emitCanonicalizeNormquat) {
        source << "    int canonicalize_normquat;\n";
    }
    source << "    uvec4 i[4];\n"
              "    vec4 f[96];\n"
              "} uniforms;\n";
    const size_t registerStateBegin = StreamOffset(source);
    if (registerStateBeginOut != nullptr) {
        *registerStateBeginOut = registerStateBegin;
    }
    setHook(PicaVertexShaderHook::GlobalDeclarations,
            registerStateBegin);
    setHook(PicaVertexShaderHook::RegisterStateBegin,
            registerStateBegin);
    for (size_t index = 0; index < 16U; ++index) {
        source << "vec4 " << OutputRegisterName(static_cast<uint32_t>(index))
               << " = vec4(0.0);\n";
    }
    source << body << '\n';
    setHook(PicaVertexShaderHook::RegisterStateEnd,
            StreamOffset(source));

    const auto component = [&](size_t semantic, const char* fallback) {
        if (!semantics[semantic].Present) {
            return std::string(fallback);
        }
        return OutputRegisterName(semantics[semantic].Register) + "." +
               "xyzw"[semantics[semantic].Component];
    };
    source << "void main() {";
    setHook(PicaVertexShaderHook::MainBodyBegin,
            StreamOffset(source));
    source << "\n"
              "    exec_shader();\n"
           << "    vec4 pica_position = vec4(" << component(0, "1.0") << ", "
           << component(1, "1.0") << ", " << component(2, "1.0") << ", "
           << component(3, "1.0") << ");\n"
              "    float pica_ndc_z = pica_position.z / pica_position.w;\n"
              "    if (pica_ndc_z > 0.0 && pica_ndc_z < 0.000001) "
              "pica_position.z = 0.0;\n"
              "    if (pica_ndc_z < -1.0 && pica_ndc_z > -1.00001) "
              "pica_position.z = -pica_position.w;\n"
              "    if (uniforms.flip_viewport != 0) pica_position.y = "
              "-pica_position.y;\n"
              "    gl_Position = vec4(pica_position.x, pica_position.y, "
              "-pica_position.z, pica_position.w);\n";
    if (!positionOnly) {
        source << "    pica_normquat = vec4(" << component(4, "1.0") << ", "
               << component(5, "1.0") << ", " << component(6, "1.0") << ", "
               << component(7, "1.0") << ");\n";
        if (emitCanonicalizeNormquat) {
            source << "    if (uniforms.canonicalize_normquat != 0) {\n"
                      "        float pica_nq_len2 = dot(pica_normquat, pica_normquat);\n"
                      "        vec4 pica_nq = (pica_nq_len2 > 1.0e-12) ? (pica_normquat * inversesqrt(pica_nq_len2)) : vec4(0.0, 0.0, 0.0, 1.0);\n"
                      "        vec3 pica_n = vec3(\n"
                      "            2.0 * (pica_nq.x * pica_nq.z + pica_nq.w * pica_nq.y),\n"
                      "            2.0 * (pica_nq.y * pica_nq.z - pica_nq.w * pica_nq.x),\n"
                      "            1.0 - 2.0 * (pica_nq.x * pica_nq.x + pica_nq.y * pica_nq.y));\n"
                      "        float pica_nz = max(pica_n.z, -0.999);\n"
                      "        pica_normquat = normalize(vec4(-pica_n.y, pica_n.x, 0.0, 1.0 + pica_nz));\n"
                      "    }\n";
        }
        source << "    vec4 pica_raw_primary_color = vec4(" << component(8, "1.0") << ", "
               << component(9, "1.0") << ", " << component(10, "1.0") << ", "
               << component(11, "1.0") << ");\n"
                  "    pica_primary_color = min(abs(pica_raw_primary_color), "
                  "vec4(1.0));\n"
               << "    pica_texcoord0 = vec2(" << component(12, "1.0") << ", "
               << component(13, "1.0") << ");\n"
               << "    pica_texcoord1 = vec2(" << component(14, "1.0") << ", "
               << component(15, "1.0") << ");\n"
               << "    pica_texcoord0_w = " << component(16, "1.0") << ";\n"
               << "    pica_view = vec3(" << component(18, "1.0") << ", "
               << component(19, "1.0") << ", " << component(20, "1.0") << ");\n"
               << "    pica_texcoord2 = vec2(" << component(22, "1.0") << ", "
               << component(23, "1.0") << ");\n";
        if (biasTexcoordV) {
            if (semantics[13].Present) {
                source << "    pica_texcoord0.y += 3.0517578125e-5;\n";
            }
            if (semantics[15].Present) {
                source << "    pica_texcoord1.y += 3.0517578125e-5;\n";
            }
            if (semantics[23].Present) {
                source << "    pica_texcoord2.y += 3.0517578125e-5;\n";
            }
        }
    }
    setHook(PicaVertexShaderHook::MainBodyEnd,
            StreamOffset(source));
    source << "}\n";
    return source.Take();
}

} // namespace

Sm3dlPicaVertexProgramStats AnalyzeSm3dlPicaVertexProgramStats(
    const Sm3dlPicaDrawPacket& packet,
    uint32_t mainOffset) noexcept {
    Sm3dlPicaVertexProgramStats stats{};
    const size_t progWords = std::min<size_t>(
        packet.VertexShader.ProgramWordCount, packet.VertexShader.Program.size());
    if (progWords == 0U || mainOffset >= progWords) {
        return stats;
    }
    const auto inspectWord = [&](uint32_t word) noexcept {
        const nihstro::Instruction instr{word};
        const auto opcode = instr.opcode.Value();
        const auto& info = opcode.GetInfo();
        const auto id = opcode.EffectiveOpCode();
        if (id == nihstro::OpCode::Id::MOVA) {
            stats.UsesAddressRegister = true;
        } else if (info.type == nihstro::OpCode::Type::Arithmetic) {
            if (instr.common.address_register_index.Value() != 0U) {
                stats.UsesAddressRegister = true;
            }
        } else if (info.type == nihstro::OpCode::Type::MultiplyAdd) {
            if (instr.mad.address_register_index.Value() != 0U) {
                stats.UsesAddressRegister = true;
            }
        } else if (id == nihstro::OpCode::Id::IFU ||
                   id == nihstro::OpCode::Id::CALLU ||
                   id == nihstro::OpCode::Id::JMPU) {
            const uint32_t boolId = instr.flow_control.bool_uniform_id.Value();
            if (boolId < 16U) {
                stats.UsedBoolMask |= static_cast<uint16_t>(1U << boolId);
            }
        }
    };

    if (progWords <= 512U) {
        std::array<uint16_t, 512> maxLimit{};
        std::array<uint64_t, 8> visitedBits{};
        struct Range {
            uint16_t Start;
            uint16_t Limit;
        };
        std::array<Range, 256> stack{};
        size_t sp = 0U;
        const auto pushRange = [&](size_t start, size_t limit) noexcept {
            if (start >= progWords) return;
            const size_t clampedLimit = std::min(limit, progWords);
            if (start >= clampedLimit) return;
            if (maxLimit[start] >= clampedLimit) return;
            if (sp < stack.size()) {
                stack[sp++] = {static_cast<uint16_t>(start),
                               static_cast<uint16_t>(clampedLimit)};
            }
        };
        pushRange(mainOffset, progWords);
        bool stackOverflow = false;
        while (sp > 0U) {
            const Range range = stack[--sp];
            for (size_t pc = range.Start; pc < range.Limit; ++pc) {
                if (maxLimit[pc] >= range.Limit) break;
                maxLimit[pc] = range.Limit;
                const uint64_t bit = 1ULL << (pc & 63U);
                const uint32_t word = packet.VertexShader.Program[pc];
                if ((visitedBits[pc >> 6U] & bit) == 0U) {
                    visitedBits[pc >> 6U] |= bit;
                    ++stats.CodeWords;
                    inspectWord(word);
                }
                const nihstro::Instruction instr{word};
                const auto id = instr.opcode.Value().EffectiveOpCode();
                if (id == nihstro::OpCode::Id::END) {
                    break;
                }
                if (id == nihstro::OpCode::Id::JMPC ||
                    id == nihstro::OpCode::Id::JMPU) {
                    if (sp + 1U >= stack.size()) {
                        stackOverflow = true;
                        break;
                    }
                    pushRange(instr.flow_control.dest_offset.Value(), range.Limit);
                } else if (id == nihstro::OpCode::Id::CALL ||
                           id == nihstro::OpCode::Id::CALLC ||
                           id == nihstro::OpCode::Id::CALLU) {
                    if (sp + 1U >= stack.size()) {
                        stackOverflow = true;
                        break;
                    }
                    const size_t target = instr.flow_control.dest_offset.Value();
                    const size_t count = instr.flow_control.num_instructions.Value();
                    pushRange(target, target + count);
                } else if (id == nihstro::OpCode::Id::LOOP) {
                    if (sp + 2U >= stack.size()) {
                        stackOverflow = true;
                        break;
                    }
                    const size_t loopEnd =
                        static_cast<size_t>(instr.flow_control.dest_offset.Value()) + 1U;
                    pushRange(loopEnd, range.Limit);
                    pushRange(pc + 1U, std::min(loopEnd, static_cast<size_t>(range.Limit)));
                    break;
                } else if (id == nihstro::OpCode::Id::IFU ||
                           id == nihstro::OpCode::Id::IFC) {
                    if (sp + 2U >= stack.size()) {
                        stackOverflow = true;
                        break;
                    }
                    const size_t elseStart = instr.flow_control.dest_offset.Value();
                    const size_t elseCount = instr.flow_control.num_instructions.Value();
                    const size_t afterElse = elseStart + elseCount;
                    pushRange(afterElse, range.Limit);
                    if (elseCount > 0U) {
                        pushRange(elseStart, afterElse);
                    }
                    pushRange(pc + 1U, std::min(elseStart, static_cast<size_t>(range.Limit)));
                    break;
                }
            }
            if (stackOverflow) break;
        }
        if (!stackOverflow) {
            return stats;
        }
        stats = {};
    }
    stats.CodeWords = static_cast<uint32_t>(progWords);
    for (size_t pc = 0U; pc < progWords; ++pc) {
        inspectWord(packet.VertexShader.Program[pc]);
    }
    return stats;
}

uint16_t CanonicalizeSm3dlPicaVertexBoolMask(
    std::span<const uint32_t> programWords,
    uint32_t mainOffset,
    uint16_t rawMask,
    uint16_t usedBoolMaskFallback) noexcept {
    const size_t progWords = programWords.size();
    if (progWords == 0U || mainOffset >= progWords || progWords > 512U) {
        return static_cast<uint16_t>(rawMask & usedBoolMaskFallback);
    }
    uint16_t reachedBools = 0U;
    std::array<uint16_t, 512> maxLimit{};
    struct Range {
        uint16_t Start;
        uint16_t Limit;
    };
    std::array<Range, 256> stack{};
    size_t sp = 0U;
    const auto pushRange = [&](size_t start, size_t limit) noexcept {
        if (start >= progWords) return;
        const size_t clampedLimit = std::min(limit, progWords);
        if (start >= clampedLimit) return;
        if (maxLimit[start] >= clampedLimit) return;
        if (sp < stack.size()) {
            stack[sp++] = {static_cast<uint16_t>(start),
                           static_cast<uint16_t>(clampedLimit)};
        }
    };
    pushRange(mainOffset, progWords);
    bool stackOverflow = false;
    while (sp > 0U) {
        const Range range = stack[--sp];
        for (size_t pc = range.Start; pc < range.Limit; ++pc) {
            if (maxLimit[pc] >= range.Limit) break;
            maxLimit[pc] = range.Limit;
            const nihstro::Instruction instr{programWords[pc]};
            const auto id = instr.opcode.Value().EffectiveOpCode();
            if (id == nihstro::OpCode::Id::END) {
                break;
            }
            if (id == nihstro::OpCode::Id::JMPU) {
                const uint32_t boolId = instr.flow_control.bool_uniform_id.Value();
                if (boolId < 16U) {
                    reachedBools |= static_cast<uint16_t>(1U << boolId);
                    const bool bitSet = (rawMask & (1U << boolId)) != 0U;
                    const bool invert = (instr.flow_control.num_instructions.Value() & 1U) != 0U;
                    if (bitSet != invert) {
                        if (sp + 1U >= stack.size()) {
                            stackOverflow = true;
                            break;
                        }
                        pushRange(instr.flow_control.dest_offset.Value(), range.Limit);
                        break;
                    }
                    continue;
                }
            }
            if (id == nihstro::OpCode::Id::JMPC) {
                if (sp + 1U >= stack.size()) {
                    stackOverflow = true;
                    break;
                }
                pushRange(instr.flow_control.dest_offset.Value(), range.Limit);
            } else if (id == nihstro::OpCode::Id::CALLU) {
                const uint32_t boolId = instr.flow_control.bool_uniform_id.Value();
                if (boolId < 16U) {
                    reachedBools |= static_cast<uint16_t>(1U << boolId);
                    if ((rawMask & (1U << boolId)) != 0U) {
                        if (sp + 1U >= stack.size()) {
                            stackOverflow = true;
                            break;
                        }
                        const size_t target = instr.flow_control.dest_offset.Value();
                        const size_t count = instr.flow_control.num_instructions.Value();
                        pushRange(target, target + count);
                    }
                }
            } else if (id == nihstro::OpCode::Id::CALL ||
                       id == nihstro::OpCode::Id::CALLC) {
                if (sp + 1U >= stack.size()) {
                    stackOverflow = true;
                    break;
                }
                const size_t target = instr.flow_control.dest_offset.Value();
                const size_t count = instr.flow_control.num_instructions.Value();
                pushRange(target, target + count);
            } else if (id == nihstro::OpCode::Id::LOOP) {
                if (sp + 2U >= stack.size()) {
                    stackOverflow = true;
                    break;
                }
                const size_t loopEnd =
                    static_cast<size_t>(instr.flow_control.dest_offset.Value()) + 1U;
                pushRange(loopEnd, range.Limit);
                pushRange(pc + 1U, std::min(loopEnd, static_cast<size_t>(range.Limit)));
                break;
            } else if (id == nihstro::OpCode::Id::IFU) {
                const uint32_t boolId = instr.flow_control.bool_uniform_id.Value();
                if (boolId < 16U) {
                    reachedBools |= static_cast<uint16_t>(1U << boolId);
                    if (sp + 2U >= stack.size()) {
                        stackOverflow = true;
                        break;
                    }
                    const size_t elseStart = instr.flow_control.dest_offset.Value();
                    const size_t elseCount = instr.flow_control.num_instructions.Value();
                    const size_t afterElse = elseStart + elseCount;
                    pushRange(afterElse, range.Limit);
                    if ((rawMask & (1U << boolId)) != 0U) {
                        pushRange(pc + 1U, std::min(elseStart, static_cast<size_t>(range.Limit)));
                    } else if (elseCount > 0U) {
                        pushRange(elseStart, afterElse);
                    }
                    break;
                }
            } else if (id == nihstro::OpCode::Id::IFC) {
                if (sp + 2U >= stack.size()) {
                    stackOverflow = true;
                    break;
                }
                const size_t elseStart = instr.flow_control.dest_offset.Value();
                const size_t elseCount = instr.flow_control.num_instructions.Value();
                const size_t afterElse = elseStart + elseCount;
                pushRange(afterElse, range.Limit);
                if (elseCount > 0U) {
                    pushRange(elseStart, afterElse);
                }
                pushRange(pc + 1U, std::min(elseStart, static_cast<size_t>(range.Limit)));
                break;
            }
        }
        if (stackOverflow) break;
    }
    if (stackOverflow) {
        return static_cast<uint16_t>(rawMask & usedBoolMaskFallback);
    }
    return static_cast<uint16_t>(rawMask & reachedBools);
}

std::shared_ptr<const Sm3dlPicaVertexShaderBlueprint>
BuildSm3dlPicaVertexShaderBlueprint(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    uint64_t baseStateKey,
    uint16_t baseDialectFlags,
    bool canonicalizeNormalQuaternion,
    bool biasTexcoordV) {
    const size_t progWords = std::min<size_t>(
        packet.VertexShader.ProgramWordCount, packet.VertexShader.Program.size());
    const size_t swizWords = std::min<size_t>(
        packet.VertexShader.SwizzleWordCount, packet.VertexShader.Swizzles.size());
    if (progWords == 0U || state.ShaderInterface.VertexMainOffset >= progWords) {
        return nullptr;
    }
    auto bp = std::make_shared<Sm3dlPicaVertexShaderBlueprint>();
    bp->BaseStateKey = baseStateKey;
    bp->BaseDialectFlags = baseDialectFlags;
    bp->CanonicalizeNormquat = canonicalizeNormalQuaternion;
    bp->BiasTexcoordV = biasTexcoordV;
    bp->VertexMainOffset = state.ShaderInterface.VertexMainOffset;
    bp->OutputMask = state.ShaderInterface.OutputMask;
    for (size_t i = 0U; i < bp->OutputMapRegisters.size(); ++i) {
        bp->OutputMapRegisters[i] = packet.Registers[0x50U + i];
    }
    bp->ProgramWords.assign(packet.VertexShader.Program.data(),
                            packet.VertexShader.Program.data() + progWords);
    bp->SwizzleWords.assign(packet.VertexShader.Swizzles.data(),
                            packet.VertexShader.Swizzles.data() + swizWords);
    bp->Stats = AnalyzeSm3dlPicaVertexProgramStats(
        packet, state.ShaderInterface.VertexMainOffset);
    return bp;
}

uint64_t ComputeSm3dlPicaVertexShaderStateKey(
    const Sm3dlPicaDrawPacket& packet,
    bool canonicalizeNormalQuaternion,
    bool biasTexcoordV) {
    constexpr uint64_t kFnvOffset = 1469598103934665603ULL;
    const size_t progWords = packet.VertexShader.ProgramWordCount;
    const size_t swizWords = packet.VertexShader.SwizzleWordCount;
    const uint32_t mainOffset = packet.Registers[0x2BAU] & 0xFFFU;
    uint64_t key = kFnvOffset;
    // Hash only the instructions and swizzle descriptors reachable from
    // VertexMainOffset when the entrypoint is valid. PICA program RAM holds
    // multiple vertex shaders simultaneously; hashing unreachable slots caused
    // full vertex shader cache invalidation storms (20-38 ms shgen_ms) when a
    // game uploaded a new shader into an unrelated region of program memory.
    if (progWords > 0U && progWords <= 512U && mainOffset < progWords) {
        std::array<uint16_t, 512> maxLimit{};
        std::array<uint64_t, 8> visitedBits{};
        std::array<uint64_t, 2> swizzleBits{};
        struct Range {
            uint16_t Start;
            uint16_t Limit;
        };
        std::array<Range, 256> stack{};
        size_t sp = 0U;
        const auto pushRange = [&](size_t start, size_t limit) noexcept {
            if (start >= progWords) return;
            const size_t clampedLimit = std::min(limit, progWords);
            if (start >= clampedLimit) return;
            if (maxLimit[start] >= clampedLimit) return;
            if (sp < stack.size()) {
                stack[sp++] = {static_cast<uint16_t>(start),
                               static_cast<uint16_t>(clampedLimit)};
            }
        };
        pushRange(mainOffset, progWords);
        bool stackOverflow = false;
        while (sp > 0U) {
            const Range range = stack[--sp];
            for (size_t pc = range.Start; pc < range.Limit; ++pc) {
                if (maxLimit[pc] >= range.Limit) break;
                maxLimit[pc] = range.Limit;
                visitedBits[pc >> 6U] |= 1ULL << (pc & 63U);
                const nihstro::Instruction instr{packet.VertexShader.Program[pc]};
                const auto opcode = instr.opcode.Value();
                const auto& info = opcode.GetInfo();
                if (info.type == nihstro::OpCode::Type::Arithmetic) {
                    const size_t swiz = instr.common.operand_desc_id.Value();
                    if (swiz < swizWords && swiz < 128U) {
                        swizzleBits[swiz >> 6U] |= 1ULL << (swiz & 63U);
                    }
                } else if (info.type == nihstro::OpCode::Type::MultiplyAdd) {
                    const size_t swiz = instr.mad.operand_desc_id.Value();
                    if (swiz < swizWords && swiz < 128U) {
                        swizzleBits[swiz >> 6U] |= 1ULL << (swiz & 63U);
                    }
                }
                const auto id = opcode.EffectiveOpCode();
                if (id == nihstro::OpCode::Id::END) {
                    break;
                }
                if (id == nihstro::OpCode::Id::JMPC ||
                    id == nihstro::OpCode::Id::JMPU) {
                    if (sp + 1U >= stack.size()) {
                        stackOverflow = true;
                        break;
                    }
                    pushRange(instr.flow_control.dest_offset.Value(), range.Limit);
                } else if (id == nihstro::OpCode::Id::CALL ||
                           id == nihstro::OpCode::Id::CALLC ||
                           id == nihstro::OpCode::Id::CALLU) {
                    if (sp + 1U >= stack.size()) {
                        stackOverflow = true;
                        break;
                    }
                    const size_t target = instr.flow_control.dest_offset.Value();
                    const size_t count = instr.flow_control.num_instructions.Value();
                    pushRange(target, target + count);
                } else if (id == nihstro::OpCode::Id::LOOP) {
                    if (sp + 2U >= stack.size()) {
                        stackOverflow = true;
                        break;
                    }
                    const size_t loopEnd =
                        static_cast<size_t>(instr.flow_control.dest_offset.Value()) + 1U;
                    pushRange(loopEnd, range.Limit);
                    pushRange(pc + 1U, std::min(loopEnd, static_cast<size_t>(range.Limit)));
                    break;
                } else if (id == nihstro::OpCode::Id::IFU ||
                           id == nihstro::OpCode::Id::IFC) {
                    if (sp + 2U >= stack.size()) {
                        stackOverflow = true;
                        break;
                    }
                    const size_t elseStart = instr.flow_control.dest_offset.Value();
                    const size_t elseCount = instr.flow_control.num_instructions.Value();
                    const size_t afterElse = elseStart + elseCount;
                    pushRange(afterElse, range.Limit);
                    if (elseCount > 0U) {
                        pushRange(elseStart, afterElse);
                    }
                    pushRange(pc + 1U, std::min(elseStart, static_cast<size_t>(range.Limit)));
                    break;
                }
            }
            if (stackOverflow) break;
        }
        if (!stackOverflow) {
            constexpr uint32_t kReachableTag = 0x56535231U;
            key = HashWords(key, &kReachableTag, 1U);
            for (size_t wordIdx = 0U; wordIdx < visitedBits.size(); ++wordIdx) {
                uint64_t bits = visitedBits[wordIdx];
                while (bits != 0U) {
                    const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= bits - 1U;
                    const uint32_t pc = static_cast<uint32_t>((wordIdx << 6U) | bit);
                    const std::array<uint32_t, 2> pair{pc, packet.VertexShader.Program[pc]};
                    key = HashWords(key, pair.data(), pair.size());
                }
            }
            for (size_t wordIdx = 0U; wordIdx < swizzleBits.size(); ++wordIdx) {
                uint64_t bits = swizzleBits[wordIdx];
                while (bits != 0U) {
                    const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= bits - 1U;
                    const uint32_t swiz = static_cast<uint32_t>((wordIdx << 6U) | bit);
                    const std::array<uint32_t, 2> pair{swiz, packet.VertexShader.Swizzles[swiz]};
                    key = HashWords(key, pair.data(), pair.size());
                }
            }
        } else {
            key = HashWords(kFnvOffset, packet.VertexShader.Program.data(), progWords);
            key = HashWords(key, packet.VertexShader.Swizzles.data(), swizWords);
        }
    } else {
        key = HashWords(kFnvOffset, packet.VertexShader.Program.data(), progWords);
        key = HashWords(key, packet.VertexShader.Swizzles.data(), swizWords);
    }
    const std::array<uint32_t, 11> interfaceWords{
        packet.Registers[0x4FU], packet.Registers[0x50U],
        packet.Registers[0x51U], packet.Registers[0x52U],
        packet.Registers[0x53U], packet.Registers[0x54U],
        packet.Registers[0x55U], packet.Registers[0x56U],
        packet.Registers[0x2BAU], packet.Registers[0x2BDU],
        packet.Registers[0x229U]};
    key = HashWords(key, interfaceWords.data(), interfaceWords.size());
    const uint32_t arithmeticSemantics =
        kAccuratePicaMultiplication ? 1U : 0U;
    key = HashWords(key, &arithmeticSemantics, 1U);
    if (canonicalizeNormalQuaternion) {
        constexpr uint32_t kCanonicalizeNormquatTag = 0x434E5131U; // "CNQ1"
        key = HashWords(key, &kCanonicalizeNormquatTag, 1U);
    }
    if (biasTexcoordV) {
        constexpr uint32_t kBiasTexcoordVTag = 0x42545631U; // "BTV1"
        key = HashWords(key, &kBiasTexcoordVTag, 1U);
    }
    return key;
}

void PopulateSm3dlPicaVertexUniformState(
    const Sm3dlPicaDrawPacket& packet,
    Sm3dlPicaVertexUniformState& uniforms,
    int32_t flipViewport,
    uint32_t* nonZeroFloatPageMask,
    bool prevFloatPageMaskValid,
    uint32_t usedUniformBytes) noexcept {
    static_assert(sizeof(packet.VertexShader.BooleanUniforms) == 16U);
    static_assert(sizeof(packet.VertexShader.IntegerUniforms) == 16U);
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint8x16_t rawBools = vld1q_u8(
        reinterpret_cast<const uint8_t*>(
            packet.VertexShader.BooleanUniforms.data()));
    const uint8x16_t nonZeroBools =
        vmvnq_u8(vceqq_u8(rawBools, vdupq_n_u8(0U)));
    static constexpr uint8_t kBitWeights[16] = {
        1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U,
        1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U};
    const uint8x16_t weightedBools =
        vandq_u8(nonZeroBools, vld1q_u8(kBitWeights));
    const uint32_t loMask = vaddv_u8(vget_low_u8(weightedBools));
    const uint32_t hiMask = vaddv_u8(vget_high_u8(weightedBools));
    uniforms.BooleanMask = loMask | (hiMask << 8U);
    uniforms.FlipViewport = flipViewport;
    uniforms.CanonicalizeNormquat = 0;
    uniforms.PaddingZero = 0U;

    const uint8x16_t rawInts = vld1q_u8(
        reinterpret_cast<const uint8_t*>(
            packet.VertexShader.IntegerUniforms.data()));
    const uint16x8_t u16Lo = vmovl_u8(vget_low_u8(rawInts));
    const uint16x8_t u16Hi = vmovl_u8(vget_high_u8(rawInts));
    auto* intDst = reinterpret_cast<uint32_t*>(uniforms.Integers.data());
    vst1q_u32(intDst + 0U, vmovl_u16(vget_low_u16(u16Lo)));
    vst1q_u32(intDst + 4U, vmovl_u16(vget_high_u16(u16Lo)));
    vst1q_u32(intDst + 8U, vmovl_u16(vget_low_u16(u16Hi)));
    vst1q_u32(intDst + 12U, vmovl_u16(vget_high_u16(u16Hi)));
#elif defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128();
    const __m128i rawBools = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(
            packet.VertexShader.BooleanUniforms.data()));
    const int zeroMask = _mm_movemask_epi8(_mm_cmpeq_epi8(rawBools, zero));
    uniforms.BooleanMask = static_cast<uint32_t>(zeroMask ^ 0xFFFF);
    uniforms.FlipViewport = flipViewport;
    uniforms.CanonicalizeNormquat = 0;
    uniforms.PaddingZero = 0U;

    const __m128i rawInts = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(
            packet.VertexShader.IntegerUniforms.data()));
    const __m128i u16Lo = _mm_unpacklo_epi8(rawInts, zero);
    const __m128i u16Hi = _mm_unpackhi_epi8(rawInts, zero);
    auto* intDst = reinterpret_cast<__m128i*>(uniforms.Integers.data());
    _mm_storeu_si128(intDst + 0, _mm_unpacklo_epi16(u16Lo, zero));
    _mm_storeu_si128(intDst + 1, _mm_unpackhi_epi16(u16Lo, zero));
    _mm_storeu_si128(intDst + 2, _mm_unpacklo_epi16(u16Hi, zero));
    _mm_storeu_si128(intDst + 3, _mm_unpackhi_epi16(u16Hi, zero));
#else
    uint64_t boolLo = 0U;
    uint64_t boolHi = 0U;
    std::memcpy(&boolLo, packet.VertexShader.BooleanUniforms.data(), 8U);
    std::memcpy(&boolHi, packet.VertexShader.BooleanUniforms.data() + 8U, 8U);
    uint32_t booleanMask = 0U;
    if ((boolLo | boolHi) != 0U) {
        for (size_t index = 0;
             index < packet.VertexShader.BooleanUniforms.size(); ++index) {
            if (packet.VertexShader.BooleanUniforms[index]) {
                booleanMask |= 1U << index;
            }
        }
    }
    uniforms.BooleanMask = booleanMask;
    uniforms.FlipViewport = flipViewport;
    uniforms.CanonicalizeNormquat = 0;
    uniforms.PaddingZero = 0U;
    uint64_t intLo = 0U;
    uint64_t intHi = 0U;
    std::memcpy(&intLo, packet.VertexShader.IntegerUniforms.data(), 8U);
    std::memcpy(&intHi,
                reinterpret_cast<const uint8_t*>(
                    packet.VertexShader.IntegerUniforms.data()) + 8U,
                8U);
    if ((intLo | intHi) == 0U) {
        uniforms.Integers = {};
    } else {
        for (size_t row = 0; row < uniforms.Integers.size(); ++row) {
            for (size_t component = 0;
                 component < uniforms.Integers[row].size(); ++component) {
                uniforms.Integers[row][component] =
                    packet.VertexShader.IntegerUniforms[row][component];
            }
        }
    }
#endif
    constexpr size_t kFloatOffsetBytes =
        offsetof(Sm3dlPicaVertexUniformState, Floats);
    constexpr size_t kFloatPageCount = Sm3dlPicaFloatUniformTable::PageCount;
    constexpr size_t kFloatPageBytes =
        Sm3dlPicaFloatUniformTable::PageElements * sizeof(std::array<float, 4>);
    static_assert(kFloatOffsetBytes == 80U);
    static_assert(kFloatPageCount == 24U && kFloatPageBytes == 64U);
    size_t activeFloatPages = kFloatPageCount;
    if (usedUniformBytes != 0U &&
        usedUniformBytes != ~uint32_t{0U}) {
        if (usedUniformBytes <= kFloatOffsetBytes) {
            activeFloatPages = 0U;
        } else {
            const size_t usedFloatBytes =
                static_cast<size_t>(usedUniformBytes) - kFloatOffsetBytes;
            activeFloatPages = std::min<size_t>(
                kFloatPageCount,
                (usedFloatBytes + kFloatPageBytes - 1U) / kFloatPageBytes);
        }
    }
    if (nonZeroFloatPageMask != nullptr) {
        packet.VertexShader.FloatUniforms.CopyToTrackingZeroPages(
            uniforms.Floats, *nonZeroFloatPageMask, prevFloatPageMaskValid,
            activeFloatPages);
    } else {
        packet.VertexShader.FloatUniforms.CopyTo(uniforms.Floats,
                                                 activeFloatPages);
    }
}

Sm3dlPicaVertexUniformState BuildSm3dlPicaVertexUniformState(
    const Sm3dlPicaDrawPacket& packet) {
    Sm3dlPicaVertexUniformState uniforms(Sm3dlPicaUninitializedTag{});
    PopulateSm3dlPicaVertexUniformState(packet, uniforms);
    return uniforms;
}

bool GenerateSm3dlPicaVertexShader(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    Sm3dlPicaGeneratedVertexShader& shader,
    const Sm3dlPicaVertexShaderGenOptions& options,
    std::string* error) {
    shader.StateKey = 0U;
    shader.Source.clear();
    shader.SourceIdentity = {};
    shader.TemporalProgram.reset();
    if (packet.VertexShader.ProgramWordCount == 0U ||
        packet.VertexShader.ProgramWordCount > packet.VertexShader.Program.size() ||
        packet.VertexShader.SwizzleWordCount > packet.VertexShader.Swizzles.size() ||
        state.ShaderInterface.VertexMainOffset >=
            packet.VertexShader.ProgramWordCount) {
        shader.Uniforms = {};
        SetError(error, "PICA vertex program or entrypoint is invalid");
        return false;
    }
    if (options.RequireTranslatedProgram) {
        shader.Uniforms = {};
        SetError(error, "native vertex program is not in the translated title family; runtime translation is disabled");
        return false;
    }
    std::array<uint32_t, 7> outputMapRegs{};
    for (size_t i = 0U; i < outputMapRegs.size(); ++i) {
        outputMapRegs[i] = packet.Registers[0x50U + i];
    }
    const auto semantics = DecodeOutputSemantics(
        state.ShaderInterface.OutputMask, outputMapRegs);

    Pica::Shader::Generator::GLSL::DecompileOptions decompileOptions{};
    decompileOptions.sanitize_mul =
        kAccuratePicaMultiplication && !options.FastVertexMul;
    decompileOptions.specialized_bool_mask = options.SpecializedBoolMask;
    if (options.PositionOnly && options.SlicePositionOnly) {
        decompileOptions.slice_outputs = true;
        decompileOptions.live_output_mask = ComputePositionLiveOutputMask(semantics);
    }

    std::string body = Pica::Shader::Generator::GLSL::DecompileProgram(
        packet.VertexShader.Program.Values(),
        packet.VertexShader.Swizzles.Values(),
        state.ShaderInterface.VertexMainOffset, InputRegisterName,
        OutputRegisterName, decompileOptions);
    if (body.empty()) {
        shader.Uniforms = {};
        SetError(error, "PICA vertex program could not be decompiled");
        return false;
    }

    using Sm3dl::Renderer::PicaVertexShaderHook;
    using Sm3dl::Renderer::PicaVertexShaderSemantic;
    std::shared_ptr<Sm3dlPicaTemporalVertexProgram> temporalProgram;
    if (options.BuildTemporalProgram && !options.PositionOnly) {
        temporalProgram = std::make_shared<Sm3dlPicaTemporalVertexProgram>();
        temporalProgram->AffineLayout = DescribeSm3dlAffineUniforms(packet, state);
        temporalProgram->CmbTextureCoordinates =
            DescribeSm3dlCmbTextureCoordinates(packet, state);
        {
            // DP4 (opcode 0x02) with source 1 a float uniform of c86..c89
            // (register indices 0x20 + 86 .. 0x20 + 89), in the code reachable
            // from this draw's entry point: program memory holds several
            // shaders at once (and words left from earlier uploads).
            const size_t words = std::min<size_t>(packet.VertexShader.ProgramWordCount,
                                                  packet.VertexShader.Program.size());
            std::vector<uint8_t> visited(words, 0U);
            std::vector<std::pair<size_t, size_t>> ranges;
            ranges.emplace_back(state.ShaderInterface.VertexMainOffset, words);
            bool found = false;
            bool viewRows = false;
            bool addressRegister = false;
            uint32_t reachable = 0U;
            while (!ranges.empty()) {
                const auto [start, limit] = ranges.back();
                ranges.pop_back();
                for (size_t offset = start; offset < std::min(limit, words); ++offset) {
                    if (visited[offset] != 0U) break;
                    visited[offset] = 1U;
                    const uint32_t word = packet.VertexShader.Program[offset];
                    const uint32_t opcode = word >> 26U;
                    if (opcode == 0x22U) break;  // END
                    ++reachable;
                    const uint32_t source1 = (word >> 12U) & 0x7FU;
                    if (opcode == 0x02U && source1 >= 0x20U + 86U && source1 <= 0x20U + 89U) {
                        found = true;
                    }
                    // DP4 or DP3 with a view row c90-c92; MOVA (indexed uniform reads).
                    if ((opcode == 0x02U || opcode == 0x01U) && source1 >= 0x20U + 90U && source1 <= 0x20U + 92U) {
                        viewRows = true;
                    }
                    if (opcode == 0x12U) {
                        addressRegister = true;
                    }
                    const size_t target = (word >> 10U) & 0xFFFU;
                    if (opcode >= 0x24U && opcode <= 0x26U) {  // CALL, CALLC, CALLU
                        ranges.emplace_back(target, target + (word & 0xFFU));
                    } else if (opcode == 0x2CU || opcode == 0x2DU) {  // JMPC, JMPU
                        ranges.emplace_back(target, words);
                    }
                }
            }
            temporalProgram->UsesWorldProjectionRows = found;
            temporalProgram->UsesViewRows = viewRows;
            temporalProgram->UsesAddressRegister = addressRegister;
            temporalProgram->ReachableWords = reachable;
            temporalProgram->MainOffset = static_cast<uint32_t>(state.ShaderInterface.VertexMainOffset);
            temporalProgram->ProgramWords = std::make_shared<const std::vector<uint32_t>>(
                packet.VertexShader.Program.data(), packet.VertexShader.Program.data() + words);
            const size_t swizzleWords = std::min<size_t>(packet.VertexShader.SwizzleWordCount,
                                                         packet.VertexShader.Swizzles.size());
            temporalProgram->SwizzleWords = std::make_shared<const std::vector<uint32_t>>(
                packet.VertexShader.Swizzles.data(), packet.VertexShader.Swizzles.data() + swizzleWords);
        }
        auto& hooks = temporalProgram->Hooks;
        hooks.SchemaVersion =
            Sm3dl::Renderer::kPicaShaderHookSchemaVersion;
        hooks.Semantics =
            PicaVertexShaderSemantic::PicaRegisterState |
            PicaVertexShaderSemantic::VertexUniformState |
            PicaVertexShaderSemantic::ClipPositionOutput;
        for (size_t s = 0; s < semantics.size(); ++s) {
            if (semantics[s].Present) {
                temporalProgram->OutputSemantics[s] = {
                    semantics[s].Register, semantics[s].Component};
            }
        }
        PopulateSm3dlPicaDp4CameraLayout(*temporalProgram);
        if (semantics[18U].Present && semantics[19U].Present &&
            semantics[20U].Present) {
            hooks.Semantics |=
                PicaVertexShaderSemantic::ViewPositionOutput;
        }
        const auto textureCoordinate0 =
            DecodeCmbTextureCoordinate0Layout(packet, semantics);
        if (textureCoordinate0.has_value()) {
            hooks.TextureCoordinates[0U] = *textureCoordinate0;
            hooks.Semantics |=
                PicaVertexShaderSemantic::TextureCoordinateProgram;
        }
        const auto transformPrograms = DecodeCmbTransformPrograms(packet, semantics);
        if (transformPrograms.Transform.has_value()) {
            hooks.Transform = *transformPrograms.Transform;
            hooks.Semantics |= PicaVertexShaderSemantic::TransformProgram;
        }
        if (transformPrograms.Skeleton.has_value()) {
            hooks.Skeleton = *transformPrograms.Skeleton;
            hooks.Semantics |= PicaVertexShaderSemantic::SkeletonProgram;
        }
        if (const auto surface = DecodeCmbSurface(packet, transformPrograms)) {
            hooks.Surface = *surface;
            hooks.Semantics |= PicaVertexShaderSemantic::SurfaceProgram;
        }
    }

    size_t registerStateBegin = 0U;
    std::string generatedSource = AssembleVertexShaderGlsl(
        body, semantics, options.PositionOnly,
        options.CanonicalizeNormalQuaternion, temporalProgram.get(),
        &registerStateBegin, options.EmitInvariantPosition,
        !options.PositionOnly && options.BiasTexcoordVForTopDownFlip);

    const uint64_t baseStateKey = ComputeSm3dlPicaVertexShaderStateKey(
        packet, options.CanonicalizeNormalQuaternion,
        options.BiasTexcoordVForTopDownFlip);
    shader.StateKey = options.SpecializedBoolMask.has_value()
                          ? DeriveSm3dlPicaBoolSpecializedVertexStateKey(
                                baseStateKey, *options.SpecializedBoolMask)
                          : baseStateKey;
    shader.Source = std::move(generatedSource);
    shader.SourceIdentity =
        Sm3dl::Renderer::IdentifyPicaShaderSource(shader.Source);
    if (temporalProgram != nullptr) {
        auto& hooks = temporalProgram->Hooks;
        hooks.SourceSize = shader.Source.size();
        const std::string_view sourceView = shader.Source;
        if (!hooks.ValidFor(sourceView)) {
            shader.Uniforms = {};
            SetError(error, "generated PICA vertex hook layout is invalid");
            return false;
        }
        if (options.BuildTemporalSources) {
            const size_t registerStateEnd = hooks.Offset(
                PicaVertexShaderHook::RegisterStateEnd);
            const size_t mainBodyBegin = hooks.Offset(
                PicaVertexShaderHook::MainBodyBegin);
            const size_t mainBodyEnd = hooks.Offset(
                PicaVertexShaderHook::MainBodyEnd);
            temporalProgram->PreviousRegisterState = PreviousScopedSource(
                sourceView.substr(registerStateBegin,
                                  registerStateEnd - registerStateBegin));
            temporalProgram->PreviousMainBody = PreviousScopedSource(
                sourceView.substr(mainBodyBegin,
                                  mainBodyEnd - mainBodyBegin));
        }
        shader.TemporalProgram = std::move(temporalProgram);
    }
    PopulateSm3dlPicaVertexUniformState(
        packet, shader.Uniforms, state.Framebuffer.Flipped ? 1 : 0);
    return true;
}

bool GenerateSm3dlPicaVertexShaderFromBlueprint(
    const Sm3dlPicaVertexShaderBlueprint& blueprint,
    const Sm3dlPicaVertexBlueprintGenOptions& options,
    Sm3dlPicaGeneratedVertexShader& shader,
    std::string* error) {
    shader.StateKey = 0U;
    shader.Source.clear();
    shader.SourceIdentity = {};
    shader.TemporalProgram.reset();
    if (blueprint.ProgramWords.empty() ||
        blueprint.ProgramWords.size() > Pica::MAX_PROGRAM_CODE_LENGTH ||
        blueprint.SwizzleWords.size() > Pica::MAX_SWIZZLE_DATA_LENGTH ||
        blueprint.VertexMainOffset >= blueprint.ProgramWords.size()) {
        SetError(error, "PICA vertex shader blueprint is invalid");
        return false;
    }
    auto programCode = std::make_unique<Pica::ProgramCode>();
    programCode->fill(0U);
    std::copy(blueprint.ProgramWords.begin(), blueprint.ProgramWords.end(),
              programCode->begin());
    auto swizzleData = std::make_unique<Pica::SwizzleData>();
    swizzleData->fill(0U);
    std::copy(blueprint.SwizzleWords.begin(), blueprint.SwizzleWords.end(),
              swizzleData->begin());

    const auto semantics = DecodeOutputSemantics(
        blueprint.OutputMask, blueprint.OutputMapRegisters);
    Pica::Shader::Generator::GLSL::DecompileOptions decompileOptions{};
    decompileOptions.sanitize_mul =
        kAccuratePicaMultiplication && !options.FastVertexMul;
    decompileOptions.specialized_bool_mask = options.SpecializedBoolMask;
    if (options.PositionOnly && options.SlicePositionOnly) {
        decompileOptions.slice_outputs = true;
        decompileOptions.live_output_mask = ComputePositionLiveOutputMask(semantics);
    }

    std::string body = Pica::Shader::Generator::GLSL::DecompileProgram(
        *programCode, *swizzleData, blueprint.VertexMainOffset,
        InputRegisterName, OutputRegisterName, decompileOptions);
    if (body.empty()) {
        SetError(error, "PICA vertex shader blueprint could not be decompiled");
        return false;
    }
    shader.Source = AssembleVertexShaderGlsl(
        body, semantics, options.PositionOnly,
        !options.PositionOnly && blueprint.CanonicalizeNormquat, nullptr,
        nullptr, options.EmitInvariantPosition,
        !options.PositionOnly && blueprint.BiasTexcoordV);
    shader.StateKey = options.SpecializedBoolMask.has_value()
                          ? DeriveSm3dlPicaBoolSpecializedVertexStateKey(
                                blueprint.BaseStateKey,
                                *options.SpecializedBoolMask)
                          : blueprint.BaseStateKey;
    shader.SourceIdentity =
        Sm3dl::Renderer::IdentifyPicaShaderSource(shader.Source);
    return true;
}

bool GenerateSm3dlPicaVertexShaderFromBlueprint(
    const Sm3dlPicaVertexShaderBlueprint& blueprint,
    bool positionOnly,
    std::optional<uint16_t> specializedBoolMask,
    Sm3dlPicaGeneratedVertexShader& shader,
    std::string* error) {
    Sm3dlPicaVertexBlueprintGenOptions options{};
    options.PositionOnly = positionOnly;
    options.SpecializedBoolMask = specializedBoolMask;
    return GenerateSm3dlPicaVertexShaderFromBlueprint(
        blueprint, options, shader, error);
}

bool GenerateSm3dlPicaVertexShader(
    const Sm3dlPicaDrawPacket& packet,
    const Sm3dlPicaDecodedDrawState& state,
    Sm3dlPicaGeneratedVertexShader& shader, std::string* error,
    bool requireTranslatedProgram, bool buildTemporalSources,
    bool buildTemporalProgram, bool canonicalizeNormalQuaternion,
    bool biasTexcoordV) {
    Sm3dlPicaVertexShaderGenOptions options{};
    options.RequireTranslatedProgram = requireTranslatedProgram;
    options.BuildTemporalSources = buildTemporalSources;
    options.BuildTemporalProgram = buildTemporalProgram;
    options.CanonicalizeNormalQuaternion = canonicalizeNormalQuaternion;
    options.BiasTexcoordVForTopDownFlip = biasTexcoordV;
    return GenerateSm3dlPicaVertexShader(packet, state, shader, options, error);
}

} // namespace Sm3dlNativeGame
