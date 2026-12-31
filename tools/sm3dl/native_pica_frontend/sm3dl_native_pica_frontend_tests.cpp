#include "nihstro/shader_bytecode.h"
#include "sm3dl_native_pica_draw_state.h"
#include "sm3dl_native_pica_fragment_shader_gen.h"
#include "sm3dl_native_pica_tev_expressions.h"
#include "sm3dl_native_pica_frontend.h"
#include "sm3dl_native_pica_program_descriptor.h"
#include "sm3dl_native_pica_shader_gen.h"
#include "sm3dl_native_pica_geometry_shader.h"
#include "sm3dl_native_pica_affine_layout.h"
#include "pica_dvlb_extract.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace {

[[noreturn]] void Fail(std::string_view message) {
    std::cerr << "sm3dl_native_pica_frontend_tests: " << message << '\n';
    std::exit(1);
}

void Require(bool condition, std::string_view message) {
    if (!condition) {
        Fail(message);
    }
}

uint32_t ArithmeticInstruction(nihstro::OpCode::Id opcode, nihstro::DestRegister destination,
                               nihstro::SourceRegister source1, nihstro::SourceRegister source2, uint8_t swizzle,
                               uint8_t addressRegister = 0U) {
    nihstro::Instruction instruction{ 0U };
    instruction.opcode = opcode;
    instruction.common.operand_desc_id = swizzle;
    instruction.common.src1 = source1;
    instruction.common.src2 = source2;
    instruction.common.address_register_index = addressRegister;
    instruction.common.dest = destination;
    return instruction.hex;
}

uint32_t MovaInstruction(nihstro::SourceRegister source, uint8_t swizzle) {
    nihstro::Instruction instruction{ 0U };
    instruction.opcode = nihstro::OpCode::Id::MOVA;
    instruction.common.operand_desc_id = swizzle;
    instruction.common.src1 = source;
    return instruction.hex;
}

uint32_t UniformBranchInstruction(uint8_t booleanUniform, uint16_t elseOffset, uint8_t elseInstructionCount) {
    nihstro::Instruction instruction{ 0U };
    instruction.opcode = nihstro::OpCode::Id::IFU;
    instruction.flow_control.bool_uniform_id = booleanUniform;
    instruction.flow_control.dest_offset = elseOffset;
    instruction.flow_control.num_instructions = elseInstructionCount;
    return instruction.hex;
}

uint32_t CallInstruction(uint16_t target, uint8_t instructionCount) {
    nihstro::Instruction instruction{ 0U };
    instruction.opcode = nihstro::OpCode::Id::CALL;
    instruction.flow_control.dest_offset = target;
    instruction.flow_control.num_instructions = instructionCount;
    return instruction.hex;
}

uint32_t TrivialInstruction(nihstro::OpCode::Id opcode) {
    nihstro::Instruction instruction{ 0U };
    instruction.opcode = opcode;
    return instruction.hex;
}

uint32_t Swizzle(uint8_t destinationMask, std::optional<uint8_t> source1Broadcast = std::nullopt,
                 std::optional<uint8_t> source2Broadcast = std::nullopt) {
    nihstro::SwizzlePattern pattern{ 0U };
    pattern.dest_mask = destinationMask;
    for (uint8_t component = 0U; component < 4U; ++component) {
        pattern.SetSelectorSrc1(component,
                                static_cast<nihstro::SwizzlePattern::Selector>(source1Broadcast.value_or(component)));
        pattern.SetSelectorSrc2(component,
                                static_cast<nihstro::SwizzlePattern::Selector>(source2Broadcast.value_or(component)));
    }
    return pattern.hex;
}

Sm3dlNativeGame::Sm3dlPicaDrawPacket BuildCmbTransformPacket() {
    using nihstro::DestRegister;
    using nihstro::OpCode;
    using nihstro::SourceRegister;
    Sm3dlNativeGame::Sm3dlPicaDrawPacket packet{};
    packet.Registers[0x4FU] = 2U;
    packet.Registers[0x50U] = 0x03020100U;
    packet.Registers[0x51U] = 0x1F141312U;
    packet.Registers[0x2B9U] = 7U;
    packet.Registers[0x2BDU] = 3U;

    std::array<uint8_t, 4U> matrixSwizzles{};
    for (uint8_t component = 0U; component < 4U; ++component) {
        matrixSwizzles[component] = component;
        packet.VertexShader.Swizzles[component] = Swizzle(static_cast<uint8_t>(0x8U >> component));
    }
    for (uint8_t component = 0U; component < 4U; ++component) {
        packet.VertexShader.Swizzles[4U + component] = Swizzle(0xCU, 3U, component);
        packet.VertexShader.Swizzles[8U + component] = Swizzle(0x1U, 3U, component);
    }
    packet.VertexShader.Swizzles[12U] = Swizzle(0xCU);
    packet.VertexShader.SwizzleWordCount = 13U;

    auto& program = packet.VertexShader.Program;
    program[0] = UniformBranchInstruction(2U, 17U, 6U);
    program[1] = UniformBranchInstruction(3U, 14U, 3U);
    const std::array<uint8_t, 5U> influenceComponents{ 0U, 1U, 2U, 3U, 0U };
    size_t offset = 2U;
    for (uint8_t component : influenceComponents) {
        program[offset++] =
            ArithmeticInstruction(OpCode::Id::MUL, DestRegister::MakeTemporary(1), SourceRegister::MakeFloat(93),
                                  SourceRegister::MakeInput(6), static_cast<uint8_t>(4U + component));
        program[offset++] =
            ArithmeticInstruction(OpCode::Id::MUL, DestRegister::MakeTemporary(1), SourceRegister::MakeFloat(94),
                                  SourceRegister::MakeInput(7), static_cast<uint8_t>(8U + component));
        program[offset++] = CallInstruction(31U, 7U);
    }
    for (uint8_t row = 0U; row < 3U; ++row) {
        program[17U + row] =
            ArithmeticInstruction(OpCode::Id::DP3, DestRegister::MakeTemporary(11), SourceRegister::MakeFloat(20 + row),
                                  SourceRegister::MakeInput(1), matrixSwizzles[row]);
        program[20U + row] =
            ArithmeticInstruction(OpCode::Id::DP4, DestRegister::MakeTemporary(8), SourceRegister::MakeFloat(20 + row),
                                  SourceRegister::MakeInput(0), matrixSwizzles[row]);
        program[23U + row] =
            ArithmeticInstruction(OpCode::Id::DP4, DestRegister::MakeTemporary(15), SourceRegister::MakeFloat(4 + row),
                                  SourceRegister::MakeTemporary(8), matrixSwizzles[row]);
    }
    for (uint8_t row = 0U; row < 4U; ++row) {
        program[26U + row] =
            ArithmeticInstruction(OpCode::Id::DP4, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(row),
                                  SourceRegister::MakeTemporary(15), matrixSwizzles[row]);
    }
    program[30U] = TrivialInstruction(OpCode::Id::END);
    program[31U] = MovaInstruction(SourceRegister::MakeTemporary(1), 12U);
    for (uint8_t row = 0U; row < 3U; ++row) {
        program[32U + row] =
            ArithmeticInstruction(OpCode::Id::DP4, DestRegister::MakeTemporary(3), SourceRegister::MakeFloat(20 + row),
                                  SourceRegister::MakeTemporary(15), matrixSwizzles[row], 1U);
        program[35U + row] =
            ArithmeticInstruction(OpCode::Id::DP3, DestRegister::MakeTemporary(4), SourceRegister::MakeFloat(20 + row),
                                  SourceRegister::MakeTemporary(14), matrixSwizzles[row], 2U);
    }
    packet.VertexShader.ProgramWordCount = 38U;
    return packet;
}

class MemoryFillSink final : public Sm3dlNativeGame::Sm3dlPicaPacketSink {
  public:
    bool SubmitHardwareRegisterWrite(
        const Sm3dlNativeGame::Sm3dlPicaHardwareRegisterWrite&,
        std::string*) override {
        return true;
    }
    bool SubmitDrawPacket(const Sm3dlNativeGame::Sm3dlPicaDrawPacket&,
                          std::string*) override {
        ++DrawCount;
        return true;
    }
    bool SubmitDisplayTransfer(
        const Sm3dlNativeGame::Sm3dlPicaDisplayTransfer&,
        bool*, std::string*, bool*) override {
        ++TransferCount;
        return true;
    }
    bool SubmitMemoryFill(
        const Sm3dlNativeGame::Sm3dlPicaMemoryFillCommand& command,
        bool* deferredToGpu, std::string*) override {
        Fill = command;
        *deferredToGpu = true;
        return true;
    }
    Sm3dlNativeGame::Sm3dlPicaMemoryFillCommand Fill;
    size_t DrawCount = 0;
    size_t TransferCount = 0;
};

} // namespace

int main(int argc, char** argv) {
    // Optional private SHBIN inputs exercise translated title code without
    // publishing original binaries or requiring assets for the normal suite.
    size_t translatedCases = 0;
    for (int arg = 1; arg < argc; ++arg) {
        std::ifstream input(argv[arg], std::ios::binary);
        Require(bool(input), "cannot open vertex test SHBIN");
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(input)), {});
        const auto word = [&](size_t p) {
            Require(p <= bytes.size() && bytes.size() - p >= 4, "truncated vertex test SHBIN");
            return uint32_t(bytes[p]) | uint32_t(bytes[p+1]) << 8 |
                   uint32_t(bytes[p+2]) << 16 | uint32_t(bytes[p+3]) << 24;
        };
        Require(word(0) == 0x424c5644, "not DVLB");
        const size_t count = word(4), p = 8 + count * 4;
        Require(word(p) == 0x504c5644, "not DVLP");
        Sm3dlNativeGame::Sm3dlPicaDrawPacket packet{};
        packet.VertexShader.ProgramWordCount = word(p+12);
        packet.VertexShader.SwizzleWordCount = word(p+20);
        Require(packet.VertexShader.ProgramWordCount <= packet.VertexShader.Program.size() &&
                packet.VertexShader.SwizzleWordCount <= packet.VertexShader.Swizzles.size(), "program capacity");
        for (size_t i = 0; i < packet.VertexShader.ProgramWordCount; ++i)
            packet.VertexShader.Program[i] = word(p + word(p+8) + i*4);
        for (size_t i = 0; i < packet.VertexShader.SwizzleWordCount; ++i)
            packet.VertexShader.Swizzles[i] = word(p + word(p+16) + i*8);
        for (size_t entry = 0; entry < count; ++entry) {
            Sm3dlNativeGame::Sm3dlPicaDecodedDrawState state{};
            state.ShaderInterface.VertexMainOffset = word(word(8 + entry*4) + 8);
            const auto layout = Sm3dlNativeGame::DescribeSm3dlAffineUniforms(packet,state);
            const bool cmb = packet.VertexShader.ProgramWordCount == 310 &&
                             packet.VertexShader.SwizzleWordCount == 54;
            Require((layout == Sm3dlNativeGame::kSm3dlCmbAffineLayout) == cmb,
                    "original shader layout identity mismatch");
            const auto entryOffset = state.ShaderInterface.VertexMainOffset;
            state.ShaderInterface.VertexMainOffset = 1;
            Require(!Sm3dlNativeGame::DescribeSm3dlAffineUniforms(packet,state).Palette.Valid(),
                    "unproven entrypoint acquired a palette");
            state.ShaderInterface.VertexMainOffset = entryOffset;
            packet.VertexShader.Program[0] ^= 1;
            Require(!Sm3dlNativeGame::DescribeSm3dlAffineUniforms(packet,state).Palette.Valid(),
                    "changed code acquired a palette");
            packet.VertexShader.Program[0] ^= 1;
            packet.VertexShader.Swizzles[0] ^= 1;
            Require(!Sm3dlNativeGame::DescribeSm3dlAffineUniforms(packet,state).Palette.Valid(),
                    "changed operand descriptor acquired a palette");
            packet.VertexShader.Swizzles[0] ^= 1;
            state.ShaderInterface.OutputMask = 0x7f;
            const std::array<uint32_t,7> canonicalOutputMap{
                0x03020100U,0x0b0a0908U,0x1f100d0cU,0x1f1f0f0eU,
                0x1f1f1716U,0x07060504U,0x1f141312U};
            for (size_t i=0;i<canonicalOutputMap.size();++i) packet.Registers[0x50+i]=canonicalOutputMap[i];
            const Sm3dlNativeGame::Sm3dlCmbTextureCoordinates expectedCoordinates{cmb,cmb,cmb};
            Require(Sm3dlNativeGame::DescribeSm3dlCmbTextureCoordinates(packet,state)==expectedCoordinates,
                    "original CMB texture coordinate outputs were not proven");
            {
                Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader shader;
                std::string error;
                Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(packet,state,shader,&error),error);
                Require(shader.TemporalProgram->CmbTextureCoordinates==expectedCoordinates,
                        "generated program lost the source-proven texture coordinates");
            }
            const Sm3dlNativeGame::Sm3dlCmbTextureCoordinates unknownCoordinates{};
            packet.VertexShader.Program[0] ^= 1;
            Require(Sm3dlNativeGame::DescribeSm3dlCmbTextureCoordinates(packet,state)==unknownCoordinates,
                    "changed code acquired periodic texture semantics");
            packet.VertexShader.Program[0] ^= 1;
            packet.VertexShader.Swizzles[0] ^= 1;
            Require(Sm3dlNativeGame::DescribeSm3dlCmbTextureCoordinates(packet,state)==unknownCoordinates,
                    "changed operands acquired periodic texture semantics");
            packet.VertexShader.Swizzles[0] ^= 1;
            state.ShaderInterface.VertexMainOffset=1;
            Require(Sm3dlNativeGame::DescribeSm3dlCmbTextureCoordinates(packet,state)==unknownCoordinates,
                    "unproven entry acquired periodic texture semantics");
            state.ShaderInterface.VertexMainOffset=entryOffset;
            state.ShaderInterface.GeometryShaderEnabled=true;
            Require(Sm3dlNativeGame::DescribeSm3dlCmbTextureCoordinates(packet,state)==unknownCoordinates,
                    "geometry program acquired CMB texture semantics");
            state.ShaderInterface.GeometryShaderEnabled=false;
            // An output-map permutation is part of shader identity, not a
            // license to assume c10/c11 still feed final texture coordinate 0.
            packet.Registers[0x52]=0x1f100c0dU; // swap U/V
            auto mapped=Sm3dlNativeGame::DescribeSm3dlCmbTextureCoordinates(packet,state);
            Require(!mapped[0] && mapped[1]==cmb && mapped[2]==cmb,
                    "swapped output components acquired canonical texture semantics");
            packet.Registers[0x52]=0x1f100908U; // color instead of UV
            mapped=Sm3dlNativeGame::DescribeSm3dlCmbTextureCoordinates(packet,state);
            Require(!mapped[0], "color output acquired periodic texture semantics");
            packet.Registers[0x52]=canonicalOutputMap[2];
            for (uint32_t variant = 0; variant < 8; ++variant) {
                for (uint32_t row = 0; row < 7; ++row) {
                    const uint32_t s = (row * 4 + variant) % 24;
                    packet.Registers[0x50 + row] = s | ((s+1)%24)<<8 | ((s+2)%24)<<16 | ((s+3)%24)<<24;
                }
                packet.VertexShader.BooleanUniforms[variant] = true;
                packet.VertexShader.FloatUniforms[variant] = {1.f, float(variant), -2.f, .5f};
                packet.VertexShader.IntegerUniforms[variant%4] = {static_cast<uint8_t>(variant), 1, 2, 3};
                Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader reference, translated;
                std::string error;
                Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(packet, state, reference, &error), error);
                Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(packet, state, translated, &error, true), error);
                Require(reference.TemporalProgram->AffineLayout == layout &&
                        translated.TemporalProgram->AffineLayout == layout &&
                        reference.TemporalProgram->CmbTextureCoordinates ==
                            Sm3dlNativeGame::DescribeSm3dlCmbTextureCoordinates(packet,state) &&
                        translated.TemporalProgram->CmbTextureCoordinates == reference.TemporalProgram->CmbTextureCoordinates,
                        "shader generation dropped the proven affine layout");
                Require(reference.Source == translated.Source && reference.StateKey == translated.StateKey &&
                        reference.TemporalProgram->PreviousRegisterState == translated.TemporalProgram->PreviousRegisterState &&
                        reference.TemporalProgram->PreviousMainBody == translated.TemporalProgram->PreviousMainBody &&
                        reference.TemporalProgram->Hooks.Offsets == translated.TemporalProgram->Hooks.Offsets &&
                        reference.Uniforms.BooleanMask == translated.Uniforms.BooleanMask &&
                        reference.Uniforms.Floats == translated.Uniforms.Floats &&
                        reference.Uniforms.Integers == translated.Uniforms.Integers,
                        "offline vertex differs from legacy translation or temporal/uniform contract");
                ++translatedCases;
            }
            std::string error;
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader rejected;
            packet.VertexShader.Program[0] ^= 1;
            Require(!Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(packet, state, rejected, &error, true),
                    "changed program must not fall back to runtime translation");
            // Outside parametric mode (the PC Vulkan executable, which is how
            // another title runs: Super Mario 3D Land) a program outside the
            // translated SM3DL family is translated at runtime.
            {
                Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader runtimeTranslated;
                Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(packet, state, runtimeTranslated, &error),
                        "a program outside the translated family was not translated at runtime: " + error);
                Require(!runtimeTranslated.Source.empty() && runtimeTranslated.StateKey != 0U,
                        "runtime-translated vertex program has no source");
            }
            packet.VertexShader.Program[0] ^= 1;
            packet.VertexShader.Swizzles[0] ^= 1;
            Require(!Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(packet, state, rejected, &error, true),
                    "changed swizzle must not match translated program");
            packet.VertexShader.Swizzles[0] ^= 1;
            const auto savedCount = packet.VertexShader.ProgramWordCount;
            packet.VertexShader.ProgramWordCount = 1;
            Require(!Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(packet, state, rejected, &error, true),
                    "truncated upload must not match translated program");
            packet.VertexShader.ProgramWordCount = savedCount;
        }
    }
    if (translatedCases) std::cout << "translated_vertex_differential_cases=" << translatedCases << '\n';
    auto frontendStorage =
        std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>();
    auto& frontend = *frontendStorage;
    constexpr std::array<uint32_t, 3> values{
        0x11223344U, 0x55667788U, 0xAABBCCDDU};
    std::string error;
    Require(frontend.WriteHardwareRegisters(0x400000U, values, &error),
            error);
    Require(frontend.HardwareWriteCount() == values.size(),
            "hardware write count is wrong");
    Require(frontend.ReadHardwareRegister(0x400004U) == values[1],
            "register state was not retained");
    Require(frontend.PendingWrites().size() == values.size() &&
                frontend.PendingWrites()[0].PhysicalAddress == 0x1EF00000U,
            "backend-neutral write packet is wrong");
    const auto writes = frontend.TakePendingWrites();
    Require(writes.size() == values.size() && frontend.PendingWrites().empty(),
            "pending writes were not drained");
    Require(!frontend.WriteHardwareRegisters(3U, values, &error),
            "misaligned register write was accepted");
    constexpr std::array<uint32_t, 33> oversized{};
    Require(!frontend.WriteHardwareRegisters(0U, oversized, &error),
            "oversized register write was accepted");
    constexpr std::array<uint32_t, 1> maskedValue{0xFFFF0000U};
    constexpr std::array<uint32_t, 1> maskedBits{0x00FF00FFU};
    Require(frontend.WriteHardwareRegistersWithMask(
                0x400004U, maskedValue, maskedBits, &error),
            error);
    Require(frontend.ReadHardwareRegister(0x400004U) == 0x55FF7700U,
            "masked register write did not preserve unmasked bits");

    MemoryFillSink fillSink;
    auto fillFrontendStorage =
        std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>(&fillSink);
    auto& fillFrontend = *fillFrontendStorage;
    Sm3dlNativeGame::Sm3dlGspCommandPacket fillPacket{};
    fillPacket.Control = 2U;
    fillPacket.Parameters = {0x14000100U, 0x11223344U, 0x14000200U,
                             0x14000300U, 0x55667788U, 0x14000400U,
                             0x02010101U};
    bool fillDeferred = false;
    Require(fillFrontend.SubmitGspCommand(fillPacket, {}, &error, nullptr,
                                          &fillDeferred) &&
                fillDeferred &&
                fillSink.Fill.Fills[0].StartAddress == 0x14000100U &&
                fillSink.Fill.Fills[0].EndAddress == 0x14000200U &&
                fillSink.Fill.Fills[0].Value == 0x11223344U &&
                fillSink.Fill.Fills[0].Control == 0x0101U &&
                fillSink.Fill.Fills[1].StartAddress == 0x14000300U &&
                fillSink.Fill.Fills[1].EndAddress == 0x14000400U &&
                fillSink.Fill.Fills[1].Value == 0x55667788U &&
                fillSink.Fill.Fills[1].Control == 0x0201U,
            "GSP memory fill packet was not decoded in native field order");

    Sm3dlNativeGame::Sm3dlGspCommandPacket submit{};
    submit.Control = 1;
    submit.Parameters[0] = 0x14001000U;
    submit.Parameters[1] = 8U;
    constexpr std::array<uint32_t, 2> commandList{
        0x12345678U, 0x000F0042U};
    Require(frontend.SubmitGspCommand(submit, commandList, &error), error);
    Require(frontend.PendingGspCommands().size() == 1 &&
                frontend.PendingRegisterWrites().size() == 1,
            "submit command list did not produce typed packets");
    const auto& registerWrite = frontend.PendingRegisterWrites()[0];
    Require(registerWrite.CommandListAddress == 0x14001000U &&
                registerWrite.RegisterId == 0x42U &&
                registerWrite.ParameterMask == 0xFU &&
                registerWrite.FinalValue == 0x12345678U &&
                frontend.ReadPicaRegister(0x42U) == 0x12345678U,
            "PICA command-list register write was decoded incorrectly");

    Sm3dlNativeGame::Sm3dlGspCommandPacket drawSubmit{};
    drawSubmit.Control = 1;
    drawSubmit.Parameters[0] = 0x14002000U;
    drawSubmit.Parameters[1] = 16U;
    constexpr std::array<uint32_t, 4> drawCommandList{
        3U, 0x000F0228U, 1U, 0x000F022EU};
    frontend.SetCommandListCompositionDomain(
        Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Ui);
    Require(frontend.SubmitGspCommand(drawSubmit, drawCommandList, &error),
            error);
    Require(frontend.PendingDrawPackets().size() == 1 &&
                !frontend.PendingDrawPackets()[0].Indexed &&
                frontend.PendingDrawPackets()[0].Registers[0x228] == 3U &&
                frontend.PendingDrawPackets()[0].CompositionDomain ==
                    Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Ui &&
                frontend.PendingDrawPackets()[0].Composition.Layer ==
                    Sm3dlNativeGame::Sm3dlPicaCompositionLayer::Ui &&
                frontend.PendingDrawPackets()[0].Composition.Provenance ==
                    Sm3dlNativeGame::Sm3dlPicaCompositionProvenance::
                        NativeUiLifecycle,
            "non-indexed PICA draw snapshot is wrong");

    auto compositionFrontendStorage =
        std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>();
    auto& compositionFrontend = *compositionFrontendStorage;
    compositionFrontend.SetCommandListCompositionDomain(
        Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene);
    Sm3dlNativeGame::Sm3dlGspCommandPacket compositionSubmit{};
    compositionSubmit.Control = 1U;
    compositionSubmit.Parameters[0] = 0x14002800U;
    constexpr std::array<uint32_t, 6> compositionCommandList{
        1U, 0x000F022EU, 1U, 0x000F022EU, 1U, 0x000F022EU};
    compositionSubmit.Parameters[1] = static_cast<uint32_t>(
        compositionCommandList.size() * sizeof(uint32_t));
    // const, not constexpr: the span carries a light binding, not a literal type.
    const std::array<Sm3dlNativeGame::
                         Sm3dlPicaCommandListCompositionSpan,
                     2>
        compositionSpans{{
            {0x14002800U,
             0x14002808U,
             {Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld,
              Sm3dlNativeGame::Sm3dlPicaCompositionProvenance::
                  NativeCmbDrawPass,
              0x0030F4D0U, 0U}},
            {0x14002810U,
             0x14002818U,
             {Sm3dlNativeGame::Sm3dlPicaCompositionLayer::TransparentWorld,
              Sm3dlNativeGame::Sm3dlPicaCompositionProvenance::
                  NativeCmbDrawPass,
              0x0030F4D0U, 1U}},
        }};
    Require(compositionFrontend.SetNextCommandListCompositionSpans(
                compositionSubmit.Parameters[0],
                compositionSubmit.Parameters[1], compositionSpans, &error),
            error);
    Require(compositionFrontend.SubmitGspCommand(
                compositionSubmit, compositionCommandList, &error),
            error);
    const auto& compositionDraws =
        compositionFrontend.PendingDrawPackets();
    Require(compositionDraws.size() == 3U &&
                compositionDraws[0].Composition.Layer ==
                    Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld &&
                compositionDraws[0].Composition.NativeValue == 0U &&
                compositionDraws[1].Composition.Layer ==
                    Sm3dlNativeGame::Sm3dlPicaCompositionLayer::Unknown &&
                compositionDraws[2].Composition.Layer ==
                    Sm3dlNativeGame::Sm3dlPicaCompositionLayer::
                        TransparentWorld &&
                compositionDraws[2].Composition.NativeValue == 1U,
            "native command-list spans did not classify individual draws");
    Require(compositionFrontend.SubmitGspCommand(
                compositionSubmit, compositionCommandList, &error),
            error);
    Require(compositionFrontend.PendingDrawPackets().back()
                .Composition.Layer ==
                Sm3dlNativeGame::Sm3dlPicaCompositionLayer::Unknown,
            "command-list composition spans were not one-shot");

    auto mixedSpans = compositionSpans;
    mixedSpans[1].Attribution.Layer =
        Sm3dlNativeGame::Sm3dlPicaCompositionLayer::Ui;
    mixedSpans[1].Attribution.Provenance =
        Sm3dlNativeGame::Sm3dlPicaCompositionProvenance::NativeUiLifecycle;
    const auto mixedBegin = compositionFrontend.PendingDrawPackets().size();
    Require(compositionFrontend.SetNextCommandListCompositionSpans(
                compositionSubmit.Parameters[0], compositionSubmit.Parameters[1],
                mixedSpans, &error), error);
    Require(compositionFrontend.SubmitGspCommand(
                compositionSubmit, compositionCommandList, &error), error);
    Require(compositionFrontend.PendingDrawPackets()[mixedBegin].CompositionDomain ==
                Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene &&
                compositionFrontend.PendingDrawPackets()[mixedBegin + 1].CompositionDomain ==
                Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene &&
                compositionFrontend.PendingDrawPackets()[mixedBegin + 2].CompositionDomain ==
                Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Ui,
            "UI command span changed the domain of adjacent world draws");

    // Non-gameplay lists have no scene-wide hint; typed spans still own draws.
    compositionFrontend.SetCommandListCompositionDomain(
        Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Unknown);
    for (const auto layer : {
             Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld,
             Sm3dlNativeGame::Sm3dlPicaCompositionLayer::TransparentWorld,
             Sm3dlNativeGame::Sm3dlPicaCompositionLayer::Atmosphere}) {
        mixedSpans[0].Attribution.Layer = layer;
        const auto begin = compositionFrontend.PendingDrawPackets().size();
        Require(compositionFrontend.SetNextCommandListCompositionSpans(
                    compositionSubmit.Parameters[0], compositionSubmit.Parameters[1],
                    mixedSpans, &error), error);
        Require(compositionFrontend.SubmitGspCommand(
                    compositionSubmit, compositionCommandList, &error), error);
        const auto& draws = compositionFrontend.PendingDrawPackets();
        Require(draws[begin].CompositionDomain ==
                    Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene &&
                    draws[begin].Composition.Layer == layer &&
                    draws[begin + 1].CompositionDomain ==
                    Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Unknown &&
                    draws[begin + 2].CompositionDomain ==
                    Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Ui,
                "typed spans must resolve domains without a gameplay hint");
    }

    compositionFrontend.SetCommandListCompositionDomain(
        Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Ui);
    const auto uiBegin = compositionFrontend.PendingDrawPackets().size();
    Require(compositionFrontend.SetNextCommandListCompositionSpans(
                compositionSubmit.Parameters[0], compositionSubmit.Parameters[1],
                compositionSpans, &error), error);
    Require(compositionFrontend.SubmitGspCommand(
                compositionSubmit, compositionCommandList, &error), error);
    for (size_t index = uiBegin;
         index < compositionFrontend.PendingDrawPackets().size(); ++index) {
        const auto& draw = compositionFrontend.PendingDrawPackets()[index];
        Require(draw.CompositionDomain ==
                    Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Ui &&
                    draw.Composition.Layer ==
                    Sm3dlNativeGame::Sm3dlPicaCompositionLayer::Ui,
                "native UI lifecycle must preserve UI ownership of its list");
    }

    Sm3dlNativeGame::Sm3dlGspCommandPacket shaderSubmit{};
    shaderSubmit.Control = 1;
    shaderSubmit.Parameters[0] = 0x14002400U;
    constexpr std::array<uint32_t, 20> shaderCommandList{
        3U, 0x000F02CBU,
        0xAABBCCDDU, 0x000F02CCU,
        0x11223344U, 0x000F02CCU,
        0x00008001U, 0x000F02B0U,
        0x44332211U, 0x000F02B1U,
        0x80000005U, 0x000F02C0U,
        std::bit_cast<uint32_t>(1.0F), 0x000F02C1U,
        std::bit_cast<uint32_t>(2.0F), 0x000F02C1U,
        std::bit_cast<uint32_t>(3.0F), 0x000F02C1U,
        std::bit_cast<uint32_t>(4.0F), 0x000F02C1U,
    };
    shaderSubmit.Parameters[1] =
        static_cast<uint32_t>(shaderCommandList.size() * sizeof(uint32_t));
    Require(frontend.SubmitGspCommand(shaderSubmit, shaderCommandList, &error),
            error);

    Sm3dlNativeGame::Sm3dlGspCommandPacket shaderDraw{};
    shaderDraw.Control = 1;
    shaderDraw.Parameters[0] = 0x14002600U;
    shaderDraw.Parameters[1] = 8U;
    constexpr std::array<uint32_t, 2> shaderDrawCommandList{
        1U, 0x000F022EU};
    Require(frontend.SubmitGspCommand(shaderDraw, shaderDrawCommandList,
                                      &error),
            error);
    const auto& shaderDrawPacket = frontend.PendingDrawPackets().back();
    Require(shaderDrawPacket.VertexShader.ProgramWordCount == 5U &&
                shaderDrawPacket.VertexShader.Program[3] == 0xAABBCCDDU &&
                shaderDrawPacket.VertexShader.Program[4] == 0x11223344U &&
                shaderDrawPacket.VertexShader.BooleanUniforms[0] &&
                shaderDrawPacket.VertexShader.BooleanUniforms[15] &&
                shaderDrawPacket.VertexShader.IntegerUniforms[0][0] == 0x11U &&
                shaderDrawPacket.VertexShader.IntegerUniforms[0][3] == 0x44U &&
                shaderDrawPacket.VertexShader.FloatUniforms[5] ==
                    std::array<float, 4>{4.0F, 3.0F, 2.0F, 1.0F},
            "PICA vertex shader upload state was not retained by the draw");
    Require(shaderDrawPacket.GeometryShaderView().Program[3] == 0xAABBCCDDU &&
                shaderDrawPacket.GeometryShaderView().FloatUniforms[5] ==
                    shaderDrawPacket.VertexShader.FloatUniforms[5],
            "shared shader unit did not mirror native vertex state");

    Sm3dlNativeGame::Sm3dlGspCommandPacket defaultAttributeSubmit{};
    defaultAttributeSubmit.Control = 1;
    defaultAttributeSubmit.Parameters[0] = 0x14002500U;
    constexpr std::array<uint32_t, 8> defaultAttributeCommandList{
        2U, 0x000F0232U,
        0x3F00003FU, 0x000F0233U,
        0x00003F00U, 0x000F0234U,
        0x003F0000U, 0x000F0235U,
    };
    defaultAttributeSubmit.Parameters[1] = static_cast<uint32_t>(
        defaultAttributeCommandList.size() * sizeof(uint32_t));
    Require(frontend.SubmitGspCommand(defaultAttributeSubmit,
                                      defaultAttributeCommandList, &error),
            error);
    Require(frontend.ReadPicaRegister(0x232U) == 3U,
            "PICA default attribute index did not autoincrement");

    Sm3dlNativeGame::Sm3dlGspCommandPacket defaultAttributeDraw{};
    defaultAttributeDraw.Control = 1;
    defaultAttributeDraw.Parameters[0] = 0x14002580U;
    defaultAttributeDraw.Parameters[1] = 8U;
    constexpr std::array<uint32_t, 2> defaultAttributeDrawCommandList{
        1U, 0x000F022EU};
    Require(frontend.SubmitGspCommand(defaultAttributeDraw,
                                      defaultAttributeDrawCommandList, &error),
            error);
    Require(frontend.PendingDrawPackets().back().DefaultAttributes[2] ==
                std::array<float, 4>{1.0F, 1.0F, 1.0F, 1.0F},
            "PICA default vertex attribute was not retained by the draw");

    Sm3dlNativeGame::Sm3dlPicaDrawPacket capturedDraw{};
    capturedDraw.Indexed = true;
    capturedDraw.Registers[0x040] = 0x00000002U;
    capturedDraw.Registers[0x041] = 0x0045E000U;
    capturedDraw.Registers[0x043] = 0x00469000U;
    capturedDraw.Registers[0x080] = 1U;
    capturedDraw.Registers[0x081] = 0xAA553311U;
    capturedDraw.Registers[0x091] = 0x12345678U;
    capturedDraw.Registers[0x099] = 0xDEADBEEFU;
    capturedDraw.Registers[0x082] = (64U << 16U) | 64U;
    capturedDraw.Registers[0x083] =
        (1U << 1U) | (1U << 2U) | (1U << 8U) | (1U << 12U) | (1U << 24U);
    capturedDraw.Registers[0x084] =
        0x1F00U | (3U << 16U) | (1U << 24U);
    capturedDraw.Registers[0x085] = 0x04000140U;
    capturedDraw.Registers[0x08E] = 12U;
    capturedDraw.Registers[0x100] = 0x00E40100U;
    capturedDraw.Registers[0x101] = 0x01010000U;
    capturedDraw.Registers[0x102] = 0x00000003U;
    capturedDraw.Registers[0x104] = 0x00000060U;
    capturedDraw.Registers[0x105] = 0xFF00FF10U;
    capturedDraw.Registers[0x107] = 0x00001F11U;
    capturedDraw.Registers[0x113] = 0x0000000FU;
    capturedDraw.Registers[0x115] = 0x00000002U;
    capturedDraw.Registers[0x200] = 0x03000000U;
    capturedDraw.Registers[0x201] = 0x000000FBU;
    capturedDraw.Registers[0x202] = 0x70FC0000U;
    capturedDraw.Registers[0x203] = 0x08670210U;
    capturedDraw.Registers[0x205] = 0x100C0000U;
    capturedDraw.Registers[0x206] = 0x08670240U;
    capturedDraw.Registers[0x207] = 1U;
    capturedDraw.Registers[0x208] = 0x10100000U;
    capturedDraw.Registers[0x227] = 0x886702C0U;
    capturedDraw.Registers[0x228] = 4U;
    capturedDraw.Registers[0x2B9] = 0xA0000007U;
    capturedDraw.Registers[0x2BB] = 0x13456720U;
    Sm3dlNativeGame::Sm3dlPicaDecodedDrawState decodedDraw;
    Require(Sm3dlNativeGame::DecodeSm3dlPicaDrawState(
                capturedDraw, decodedDraw, &error),
            error);
    Sm3dlNativeGame::Sm3dlPicaTextureState mipSizeTexture;
    mipSizeTexture.Enabled = true;
    mipSizeTexture.Width = 16U;
    mipSizeTexture.Height = 16U;
    mipSizeTexture.Format = 0U;
    mipSizeTexture.MaxMipLevel = 1U;
    Require(Sm3dlNativeGame::Sm3dlPicaTextureMipLevelByteSize(
                mipSizeTexture, 0U) == 1024U &&
                Sm3dlNativeGame::Sm3dlPicaTextureMipLevelByteSize(
                    mipSizeTexture, 1U) == 256U &&
                Sm3dlNativeGame::Sm3dlPicaTextureMipChainByteSize(
                    mipSizeTexture) == 1280U,
            "PICA native mip byte layout was not preserved");
    Require(decodedDraw.VertexInput.PhysicalBaseAddress == 0x18000000U &&
                decodedDraw.VertexInput.AttributeCount == 8U &&
                decodedDraw.VertexInput.Attributes[0].Format ==
                    Sm3dlNativeGame::Sm3dlPicaVertexFormat::Float &&
                decodedDraw.VertexInput.Attributes[0].ComponentCount == 3U &&
                decodedDraw.VertexInput.Attributes[2].Default &&
                decodedDraw.VertexInput.Loaders[0].PhysicalAddress ==
                    0x20670210U &&
                decodedDraw.VertexInput.Loaders[0].ByteStride == 12U &&
                decodedDraw.VertexInput.Loaders[1].Components[0] == 1U &&
                decodedDraw.VertexInput.IndexPhysicalAddress == 0x206702C0U &&
                decodedDraw.VertexInput.IndicesAre16Bit &&
                decodedDraw.VertexInput.VertexCount == 4U &&
                decodedDraw.ShaderInterface.MaximumInputAttribute == 7U &&
                decodedDraw.ShaderInterface.InputRegisterByAttribute[0] == 0U &&
                decodedDraw.ShaderInterface.InputRegisterByAttribute[1] == 2U &&
                decodedDraw.CullMode ==
                    Sm3dlNativeGame::Sm3dlPicaCullMode::KeepCounterClockwise &&
                decodedDraw.Viewport.HalfWidth == 120.0F &&
                decodedDraw.Viewport.HalfHeight == 200.0F &&
                decodedDraw.Scissor.Mode ==
                    Sm3dlNativeGame::Sm3dlPicaScissorMode::Disabled &&
                decodedDraw.Textures[0].Enabled &&
                decodedDraw.Textures[0].WrapS == 1U &&
                decodedDraw.Textures[0].WrapT == 1U &&
                decodedDraw.Textures[0].BorderColor == 0xAA553311U &&
                decodedDraw.Textures[1].BorderColor == 0x12345678U &&
                decodedDraw.Textures[2].BorderColor == 0xDEADBEEFU &&
                decodedDraw.Textures[0].MipLinear &&
                decodedDraw.Textures[0].LodBiasRaw == -256 &&
                decodedDraw.Textures[0].MinMipLevel == 1U &&
                decodedDraw.Textures[0].MaxMipLevel == 3U &&
                Sm3dlNativeGame::Sm3dlPicaTextureMipLevelCount(
                    decodedDraw.Textures[0]) == 4U &&
                decodedDraw.OutputMerger.ColorWriteMask == 0xFU &&
                decodedDraw.OutputMerger.Blend.Enabled &&
                decodedDraw.OutputMerger.Blend.SourceColor ==
                    Sm3dlNativeGame::Sm3dlPicaBlendFactor::One &&
                decodedDraw.OutputMerger.LogicOperation ==
                    Sm3dlNativeGame::Sm3dlPicaLogicOperation::Copy &&
                decodedDraw.OutputMerger.Depth.TestEnabled &&
                decodedDraw.OutputMerger.Depth.WriteEnabled &&
                decodedDraw.OutputMerger.Depth.Compare ==
                    Sm3dlNativeGame::Sm3dlPicaCompareFunction::Always &&
                !decodedDraw.OutputMerger.Stencil.Enabled,
            "captured native SM3DL draw state decoded incorrectly");

    Sm3dlNativeGame::Sm3dlPicaDrawPacket endShaderPacket{};
    endShaderPacket.VertexShader.Program[0] = 0x88000000U;
    endShaderPacket.VertexShader.ProgramWordCount = 1U;
    endShaderPacket.VertexShader.SwizzleWordCount = 1U;
    endShaderPacket.Registers[0x4F] = 1U;
    endShaderPacket.Registers[0x50] = 0x03020100U;
    endShaderPacket.Registers[0x2BD] = 1U;
    endShaderPacket.VertexShader.BooleanUniforms[3] = true;
    endShaderPacket.VertexShader.IntegerUniforms[1] = {5U, 6U, 7U, 8U};
    endShaderPacket.VertexShader.FloatUniforms[2] =
        {1.0F, 2.0F, 3.0F, 4.0F};
    Sm3dlNativeGame::Sm3dlPicaDecodedDrawState endShaderState;
    Require(Sm3dlNativeGame::DecodeSm3dlPicaDrawState(
                endShaderPacket, endShaderState, &error),
            error);
    Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader generatedShader;
    Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(
                endShaderPacket, endShaderState, generatedShader, &error),
            error);
    Require(generatedShader.StateKey != 0U &&
                generatedShader.Source.find("bool exec_shader()") !=
                    std::string::npos &&
                generatedShader.Source.find("vec4 sanitize_mul(") !=
                    std::string::npos &&
                generatedShader.Source.find("gl_Position = vec4(") !=
                    std::string::npos &&
                generatedShader.Source.find("pica_primary_color = min(abs(pica_raw_primary_color), "
                                            "vec4(1.0))") !=
                    std::string::npos &&
                generatedShader.Source.find(
                    "pica_ndc_z = pica_position.z / pica_position.w") !=
                    std::string::npos &&
                generatedShader.TemporalProgram != nullptr &&
                generatedShader.TemporalProgram->Hooks.ValidFor(
                    generatedShader.Source) &&
                generatedShader.TemporalProgram->PreviousRegisterState.find(
                    "sanitize_mul_previous") != std::string::npos &&
                generatedShader.TemporalProgram->PreviousMainBody.find(
                    "pica_ndc_z_previous") != std::string::npos &&
                generatedShader.TemporalProgram->PreviousMainBody.find(
                    "pica_raw_primary_color_previous") !=
                    std::string::npos &&
                generatedShader.Uniforms.BooleanMask == (1U << 3U) &&
                generatedShader.Uniforms.Integers[1] ==
                    std::array<uint32_t, 4>{5U, 6U, 7U, 8U} &&
                generatedShader.Uniforms.Floats[2] ==
                    std::array<float, 4>{1.0F, 2.0F, 3.0F, 4.0F},
            "native PICA vertex GLSL was not generated");

    auto transformPacket = BuildCmbTransformPacket();
    Sm3dlNativeGame::Sm3dlPicaDecodedDrawState transformState;
    Require(Sm3dlNativeGame::DecodeSm3dlPicaDrawState(transformPacket, transformState, &error), error);
    Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader transformShader;
    Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(transformPacket, transformState, transformShader, &error),
            error);
    const auto& transformHooks = transformShader.TemporalProgram->Hooks;
    Require(transformHooks.Has(
                Sm3dl::Renderer::PicaVertexShaderSemantic::
                    ViewPositionOutput),
            "CMB view-position output was not structurally published");
    Require(transformHooks.TransformProgram() != nullptr && transformHooks.Transform.ProjectionFirstUniform == 0U &&
                transformHooks.Transform.ViewFirstUniform == 4U && transformHooks.Transform.ModelFirstUniform == 20U &&
                transformHooks.Transform.PositionInputRegister == 0U &&
                transformHooks.Transform.NormalInputRegister == 1U,
            "CMB transform program was not structurally decoded");
    Require(transformHooks.SkeletonProgram() != nullptr && transformHooks.Skeleton.EnableBooleanUniform == 2U &&
                transformHooks.Skeleton.MultipleInfluenceBooleanUniform == 3U &&
                transformHooks.Skeleton.PaletteFirstUniform == 20U &&
                transformHooks.Skeleton.BoneIndexInputRegister == 6U &&
                transformHooks.Skeleton.BoneWeightInputRegister == 7U &&
                transformHooks.Skeleton.MaximumInfluences == 4U,
            "CMB matrix-palette program was not structurally decoded");
    Sm3dlNativeGame::Sm3dlPicaDrawPacket fragmentPacket{};
    fragmentPacket.Registers[0x0C0] = 0x0E300E30U;
    fragmentPacket.Registers[0x0C2] = 0x00010001U;
    for (uint16_t base :
         std::array<uint16_t, 5>{0x0C8U, 0x0D0U, 0x0D8U, 0x0F0U,
                                 0x0F8U}) {
        fragmentPacket.Registers[base] = 0x0FFF0FFFU;
        fragmentPacket.Registers[base + 3U] = 0xFFFFFFFFU;
    }
    fragmentPacket.Registers[0x104] = 0x60U;
    Sm3dlNativeGame::Sm3dlPicaDecodedDrawState fragmentState;
    Require(Sm3dlNativeGame::DecodeSm3dlPicaDrawState(
                fragmentPacket, fragmentState, &error),
            error);
    Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader generatedFragment;
    Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                fragmentPacket, fragmentState, generatedFragment, &error),
            error);
    Require(generatedFragment.StateKey != 0U &&
                generatedFragment.Hooks.ValidFor(
                    generatedFragment.Source) &&
                generatedFragment.Hooks.Outputs.CanonicalNative() &&
                generatedFragment.Hooks.Outputs.ColorLocationMask == 1U &&
                generatedFragment.Hooks.Outputs.NativeColorLocation == 0U &&
                generatedFragment.Hooks.Outputs.Depth ==
                    Sm3dl::Renderer::
                        PicaFragmentDepthOutput::ExplicitNative &&
                generatedFragment.Hooks.Has(
                    Sm3dl::Renderer::PicaShaderSemantic::
                        NativeColorOutput) &&
                generatedFragment.Hooks.Has(
                    Sm3dl::Renderer::PicaShaderSemantic::
                        NormalQuaternion) &&
                generatedFragment.Hooks.Has(
                    Sm3dl::Renderer::PicaShaderSemantic::
                        PrimaryColorInput) &&
                generatedFragment.Hooks.Has(
                    Sm3dl::Renderer::PicaShaderSemantic::ViewVector) &&
                generatedFragment.Hooks.Has(
                    Sm3dl::Renderer::PicaShaderSemantic::CombinerOutput) &&
                generatedFragment.Source.substr(
                    generatedFragment.Hooks.Offset(
                        Sm3dl::Renderer::PicaShaderHook::
                            GlobalDeclarations),
                    std::string_view("void main()").size()) ==
                    "void main()" &&
                generatedFragment.Source.substr(
                    generatedFragment.Hooks.Offset(
                        Sm3dl::Renderer::PicaShaderHook::BeforeDepth),
                    std::string_view(
                        "    float pica_z_over_w").size()) ==
                    "    float pica_z_over_w" &&
                generatedFragment.Source.find("combiner_output = vec4") !=
                    std::string::npos &&
                generatedFragment.Source.find("pica_color = vec4") !=
                    std::string::npos,
            "native PICA TEV fragment GLSL was not generated");
    auto secondaryColorPacket = fragmentPacket;
    secondaryColorPacket.Registers[0x0C0U] = 0x00020002U;
    Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                secondaryColorPacket, fragmentState,
                generatedFragment, &error),
            error);
    Require(generatedFragment.Hooks.Has(
                Sm3dl::Renderer::PicaShaderSemantic::
                    SecondaryFragmentColorConsumed),
            "PICA TEV secondary-color consumption was not published");
    fragmentPacket.Registers[0x080] = (1U << 2U) | (1U << 13U);
    fragmentPacket.Registers[0x09C] = 0x1F00U;
    fragmentPacket.Registers[0x0C0] = 0x00050005U;
    Require(Sm3dlNativeGame::DecodeSm3dlPicaDrawState(
                fragmentPacket, fragmentState, &error),
            error);
    Require(fragmentState.Texture2UsesCoordinate1,
            "PICA texture-coordinate routing was not decoded");
    Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                fragmentPacket, fragmentState, generatedFragment, &error),
            error);
    Require(generatedFragment.Source.find(
                "pica_sample_texture2(vec2(pica_texcoord1.x, 1.0 - "
                "pica_texcoord1.y))") !=
                std::string::npos &&
                generatedFragment.Hooks.SamplesTexture(2U) &&
                !generatedFragment.Hooks.SamplesTexture(0U) &&
                generatedFragment.Hooks.TextureSample(2U) != nullptr &&
                generatedFragment.Hooks.TextureSample(2U)->Coordinate == 1U &&
                generatedFragment.Hooks.TextureSample(2U)->Operation ==
                    Sm3dl::Renderer::
                        PicaTextureCoordinateOperation::NativeVFlip &&
                generatedFragment.Uniforms.TextureLodBias[2] == -1.0F,
            "PICA texture 2 ignored native coordinate 1 routing");

    auto fogFrontendStorage =
        std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>();
    auto& fogFrontend = *fogFrontendStorage;
    Sm3dlNativeGame::Sm3dlGspCommandPacket fogUpload{};
    fogUpload.Control = 1;
    fogUpload.Parameters[0] = 0x14004000U;
    constexpr uint32_t fogValue0 = (1024U << 13U) | 0x1E00U;
    constexpr uint32_t fogValue1 = (1536U << 13U) | 0x0100U;
    constexpr std::array<uint32_t, 5> fogUploadCommands{
        126U, 0x000F00E6U, fogValue0, 0x801F00E8U, fogValue1};
    fogUpload.Parameters[1] = static_cast<uint32_t>(
        fogUploadCommands.size() * sizeof(uint32_t));
    Require(fogFrontend.SubmitGspCommand(
                fogUpload, fogUploadCommands, &error),
            error);
    Sm3dlNativeGame::Sm3dlGspCommandPacket fogDraw{};
    fogDraw.Control = 1;
    fogDraw.Parameters[0] = 0x14004100U;
    fogDraw.Parameters[1] = 8U;
    constexpr std::array<uint32_t, 2> fogDrawCommands{
        1U, 0x000F022EU};
    Require(fogFrontend.SubmitGspCommand(fogDraw, fogDrawCommands, &error),
            error);
    const auto& fogPacket = fogFrontend.PendingDrawPackets().back();
    Require(fogFrontend.ReadPicaRegister(0x0E6U) == 128U &&
                fogPacket.FogLut[126] == fogValue0 &&
                fogPacket.FogLut[127] == fogValue1,
            "PICA fog LUT upload did not preserve native autoincrement state");
    auto fogShaderPacket = fogPacket;
    fogShaderPacket.Registers[0x0E0U] = 5U | (1U << 16U);
    fogShaderPacket.Registers[0x0E1U] = 0x00332211U;
    Require(Sm3dlNativeGame::DecodeSm3dlPicaDrawState(
                fogShaderPacket, fragmentState, &error) &&
                Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                    fogShaderPacket, fragmentState, generatedFragment, &error),
            error);
    Require(generatedFragment.Source.find(
                "fragment_uniforms.fog_lut[fog_entry_index >> 1]") !=
                    std::string::npos &&
                generatedFragment.Source.find("(1.0 - pica_depth)") !=
                    std::string::npos &&
                generatedFragment.Uniforms.FogLut[126][0] ==
                    1024.0F / 2047.0F &&
                generatedFragment.Uniforms.FogLut[126][1] ==
                    -512.0F / 2047.0F,
            "native PICA fog shader or signed LUT decoding is wrong");

    auto lightingLutFrontend =
        std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>();
    Sm3dlNativeGame::Sm3dlGspCommandPacket lightingLutUpload{};
    lightingLutUpload.Control = 1;
    lightingLutUpload.Parameters[0] = 0x14004180U;
    constexpr uint32_t lightingLutValue255 = 0x00123456U;
    constexpr uint32_t lightingLutValue0 = 0x00876543U;
    constexpr std::array<uint32_t, 5> lightingLutUploadCommands{
        255U, 0x000F01C5U, lightingLutValue255,
        0x801F01C8U, lightingLutValue0};
    lightingLutUpload.Parameters[1] = static_cast<uint32_t>(
        lightingLutUploadCommands.size() * sizeof(uint32_t));
    Require(lightingLutFrontend->SubmitGspCommand(
                lightingLutUpload, lightingLutUploadCommands, &error) &&
                lightingLutFrontend->SubmitGspCommand(
                    fogDraw, fogDrawCommands, &error),
            error);
    const auto firstLightingLuts =
        lightingLutFrontend->PendingDrawPackets().back().LightingLuts;
    Require(firstLightingLuts != nullptr &&
                firstLightingLuts->Entry(0U, 255U) ==
                    lightingLutValue255 &&
                firstLightingLuts->Entry(0U, 0U) == lightingLutValue0 &&
                firstLightingLuts->ContentHashAvailable &&
                lightingLutFrontend->ReadPicaRegister(0x1C5U) == 1U,
            "PICA lighting LUT upload did not preserve table/index state");
    constexpr uint32_t changedLightingLutValue0 = 0x00000FFFU;
    constexpr std::array<uint32_t, 4> changedLightingLutCommands{
        0U, 0x000F01C5U, changedLightingLutValue0, 0x000F01C8U};
    lightingLutUpload.Parameters[1] = static_cast<uint32_t>(
        changedLightingLutCommands.size() * sizeof(uint32_t));
    Require(lightingLutFrontend->SubmitGspCommand(
                lightingLutUpload, changedLightingLutCommands, &error) &&
                lightingLutFrontend->SubmitGspCommand(
                    fogDraw, fogDrawCommands, &error),
            error);
    const auto secondLightingLuts =
        lightingLutFrontend->PendingDrawPackets().back().LightingLuts;
    Require(secondLightingLuts != nullptr &&
                secondLightingLuts != firstLightingLuts &&
                firstLightingLuts->Entry(0U, 0U) == lightingLutValue0 &&
                secondLightingLuts->Entry(0U, 0U) ==
                    changedLightingLutValue0 &&
                secondLightingLuts->ContentHash !=
                    firstLightingLuts->ContentHash,
            "PICA lighting LUT draw snapshots are not immutable");
    // Rewriting an entry with the value it already holds (most SM3DL uploads)
    // must keep the draw snapshot and its content hash, as Azahar only marks a
    // lighting LUT dirty when the value changes.
    constexpr std::array<uint32_t, 4> repeatedLightingLutCommands{
        0U, 0x000F01C5U, changedLightingLutValue0, 0x000F01C8U};
    lightingLutUpload.Parameters[1] = static_cast<uint32_t>(
        repeatedLightingLutCommands.size() * sizeof(uint32_t));
    Require(lightingLutFrontend->SubmitGspCommand(
                lightingLutUpload, repeatedLightingLutCommands, &error) &&
                lightingLutFrontend->SubmitGspCommand(
                    fogDraw, fogDrawCommands, &error),
            error);
    const auto repeatedLightingLuts =
        lightingLutFrontend->PendingDrawPackets().back().LightingLuts;
    Require(repeatedLightingLuts == secondLightingLuts &&
                repeatedLightingLuts->ContentHashAvailable &&
                lightingLutFrontend->ReadPicaRegister(0x1C5U) == 1U,
            "PICA lighting LUT write of an unchanged value copied the "
            "snapshot or did not advance the index");
    // Content seen before gets its hash from the frontend's memo of recent
    // snapshots (and the memo's quick hash is updated per write, for even
    // and odd entries): every hash must equal the full hash of the content.
    const auto submitLightingLutWrite = [&](uint32_t index, uint32_t value) {
        const std::array<uint32_t, 4> commands{
            index, 0x000F01C5U, value, 0x000F01C8U};
        lightingLutUpload.Parameters[1] =
            static_cast<uint32_t>(commands.size() * sizeof(uint32_t));
        Require(lightingLutFrontend->SubmitGspCommand(
                    lightingLutUpload, commands, &error) &&
                    lightingLutFrontend->SubmitGspCommand(
                        fogDraw, fogDrawCommands, &error),
                error);
        const auto snapshot =
            lightingLutFrontend->PendingDrawPackets().back().LightingLuts;
        Require(snapshot != nullptr && snapshot->ContentHashAvailable &&
                    snapshot->ContentHash ==
                        Sm3dlNativeGame::ComputeSm3dlPicaLightingLutContentHash(
                            *snapshot),
                "PICA lighting LUT hash differs from the full content hash");
        return snapshot;
    };
    const auto restoredLightingLuts =
        submitLightingLutWrite(0U, lightingLutValue0);
    Require(restoredLightingLuts->ContentHash ==
                firstLightingLuts->ContentHash,
            "PICA lighting LUT content seen before got another hash");
    const auto oddLightingLuts = submitLightingLutWrite(255U, 0x00ABCDEFU);
    Require(oddLightingLuts->ContentHash != firstLightingLuts->ContentHash,
            "PICA lighting LUT odd-entry change kept the hash");
    Require(submitLightingLutWrite(255U, lightingLutValue255)->ContentHash ==
                firstLightingLuts->ContentHash,
            "PICA lighting LUT odd entry written back got another hash");
    Require(submitLightingLutWrite(0U, changedLightingLutValue0)
                    ->ContentHash == secondLightingLuts->ContentHash,
            "PICA lighting LUT second content seen again got another hash");

    // Float-uniform and lighting-table data runs take fast paths when
    // diagnostic history is off: the frontend state must equal the per-word
    // path's (history on).
    {
        std::vector<uint32_t> words;
        uint32_t next = 0x3F800000U;
        const auto command = [&](uint16_t reg, uint32_t extra, bool grouped,
                                 uint32_t firstValue, bool counted,
                                 uint32_t mask = 0xFU) {
            words.push_back(counted ? next++ : firstValue);
            words.push_back(reg | (mask << 16U) | (extra << 20U) |
                            (grouped ? 0x80000000U : 0U));
            for (uint32_t index = 0; index < extra; ++index) {
                words.push_back(next++);
            }
            if ((words.size() & 1U) != 0U) {
                words.push_back(0U);
            }
        };
        command(0x2C0U, 0U, false, 0x80000005U, false); // float32, index 5
        command(0x2C1U, 13U, false, 0U, true);          // 3 vec4 + 2 queued
        command(0x2C0U, 0U, false, 90U, false);         // float24, index 90
        command(0x2C1U, 7U, true, 0U, true);            // 0x2C1-0x2C8
        command(0x2C0U, 0U, false, 0x8000005EU, false); // float32, index 94
        command(0x2C1U, 11U, false, 0U, true);          // past the last
        command(0x2C4U, 2U, true, 0U, true);            // 0x2C4-0x2C6
        // Lighting-table data runs: index wraps, grouped, table 30 ignored.
        command(0x1C5U, 0U, false, (2U << 8U) | 250U, false);
        command(0x1C8U, 9U, false, 0U, true);
        command(0x1C5U, 0U, false, 23U << 8U, false);
        command(0x1C8U, 7U, true, 0U, true);            // 0x1C8-0x1CF
        command(0x1C5U, 0U, false, 30U << 8U, false);
        command(0x1C8U, 3U, false, 0U, true);
        command(0x1C5U, 0U, false, (2U << 8U) | 252U, false);
        command(0x1CAU, 1U, true, 0x3F800003U, false);  // one value again
        // The same table and position again with the same words (nothing
        // changes), then with one word different.
        command(0x1C5U, 0U, false, 23U << 8U, false);
        command(0x1C8U, 7U, true, 0U, true);
        command(0x1C5U, 0U, false, 23U << 8U, false);
        next -= 8U;
        command(0x1C8U, 7U, true, 0U, true);
        command(0x1C5U, 0U, false, (23U << 8U) | 3U, false);
        command(0x1C8U, 0U, false, 0x00ABCDEFU, false);
        // Plain registers (stores only): whole and partial masks, grouped
        // and repeated, and a masked write to a lookup-table register.
        command(0x100U, 0U, false, 0x12345678U, false);
        command(0x100U, 0U, false, 0xAABBCCDDU, false, 0x5U);
        command(0x080U, 3U, true, 0U, true);
        command(0x0E0U, 2U, false, 0U, true, 0x3U);
        command(0x1C5U, 0U, false, 5U << 8U, false);
        command(0x1C8U, 2U, false, 0U, true, 0x7U);
        // Fixed attributes: the index with its three data words in one
        // grouped command (index 3, 14 and 15, which sets nothing), and the
        // same registers written in other shapes.
        command(0x232U, 3U, true, 3U, false);           // 0x232-0x235
        command(0x232U, 3U, true, 14U, false);
        command(0x232U, 3U, true, 15U, false);
        command(0x232U, 0U, false, 5U, false);
        command(0x233U, 2U, true, 0U, true);            // 0x233-0x235
        command(0x232U, 2U, true, 6U, false);           // two data words only
        command(0x235U, 0U, false, 0x00112233U, false);
        command(0x232U, 4U, true, 7U, false);           // 0x232-0x236
        command(0x233U, 5U, false, 0U, true);           // six words to 0x233
        command(0x232U, 3U, true, 2U, false, 0x7U);     // partial mask
        // The index advances: the next vector, sent without the index,
        // goes to the following attribute.
        command(0x232U, 3U, true, 9U, false);
        command(0x233U, 2U, true, 0U, true);
        command(0x232U, 3U, true, 14U, false);
        command(0x233U, 2U, true, 0U, true);            // index 15: nothing
        // Shader stage registers that only store (entry point, uniform
        // index, offsets, maps), both stages, whole and partial masks; and
        // float uniform uploads that start at a data register.
        command(0x2BAU, 0U, false, 0x7FFF0010U, false);
        command(0x2B9U, 3U, true, 0U, true);            // 0x2B9-0x2BC
        command(0x2BBU, 1U, true, 0x76543210U, false, 0x3U);
        command(0x28AU, 2U, true, 0U, true);
        command(0x290U, 0U, false, 0x80000007U, false);
        command(0x2C0U, 0U, false, 0x80000020U, false, 0xCU);
        command(0x2C0U, 0U, false, 12U, false);
        command(0x2C1U, 5U, false, 0U, true);           // six words, float24
        command(0x2C3U, 5U, true, 0U, true);            // 0x2C3-0x2C8
        command(0x2C6U, 3U, true, 0U, true);            // past 0x2C8: per word
        command(0x2B0U, 4U, true, 0x0000A5A5U, false);  // booleans, integers
        command(0x2C0U, 8U, true, 0x80000040U, false);  // index, then data
        // Vertex program and operand-descriptor data runs: ungrouped and
        // grouped, the same words again, one word different, across the end
        // of the table, an offset outside it, and with the geometry shader
        // on its own (no mirror).
        command(0x2CBU, 0U, false, 10U, false);
        command(0x2CCU, 20U, false, 0U, true);
        command(0x2CBU, 0U, false, 10U, false);
        next -= 21U;
        command(0x2CCU, 20U, false, 0U, true);
        command(0x2CBU, 0U, false, 17U, false);
        command(0x2CCU, 0U, false, 0x4E000000U, false);
        command(0x2CBU, 0U, false, 4090U, false);
        command(0x2CCU, 7U, true, 0U, true);            // 0x2CC-0x2D3
        command(0x2CBU, 0U, false, 4093U, false);
        command(0x2CDU, 5U, false, 0U, true);
        command(0x2CBU, 0U, false, 5000U, false);
        command(0x2CCU, 3U, false, 0U, true);
        command(0x2D5U, 0U, false, 3U, false);
        command(0x2D6U, 7U, true, 0U, true);            // 0x2D6-0x2DD
        command(0x2D5U, 0U, false, 3U, false);
        next -= 8U;
        command(0x2D6U, 7U, true, 0U, true);
        command(0x2D5U, 0U, false, 4094U, false);
        command(0x2D8U, 4U, false, 0U, true);
        command(0x244U, 0U, false, 1U, false);
        command(0x2CBU, 0U, false, 40U, false);
        command(0x2CCU, 9U, false, 0U, true);
        command(0x2D5U, 0U, false, 40U, false);
        command(0x2D6U, 5U, false, 0U, true);
        command(0x244U, 0U, false, 0U, false);
        // A run that mixes data registers with their neighbours (grouped
        // from the offset register) takes the per-word path.
        command(0x2CBU, 4U, true, 100U, false);         // 0x2CB-0x2CF
        command(0x2D3U, 4U, true, 0U, true);            // 0x2D3-0x2D7
        Sm3dlNativeGame::Sm3dlGspCommandPacket upload{};
        upload.Control = 1;
        upload.Parameters[0] = 0x14004400U;
        upload.Parameters[1] =
            static_cast<uint32_t>(words.size() * sizeof(uint32_t));
        auto perWord =
            std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>();
        auto fast =
            std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>();
        fast->SetDiagnosticHistoryEnabled(false);
        Require(perWord->SubmitGspCommand(upload, words, &error) &&
                    fast->SubmitGspCommand(upload, words, &error),
                error);
        auto perWordState = perWord->CaptureState();
        auto fastState = fast->CaptureState();
        perWordState.erase("diagnostic_history_enabled");
        fastState.erase("diagnostic_history_enabled");
        Require(perWordState.dump() == fastState.dump(),
                "PICA register-run fast paths left another frontend state");
    }

    // Lighting-table uploads between draws, alternating between contents:
    // with history off the frontend keeps the uploads and resolves them at
    // the draw (a transition seen before, an earlier snapshot, or a new
    // hash). Every draw must carry the tables and the hash that applying
    // each word at once gives (the frontend with history on).
    {
        struct LutSink final : Sm3dlNativeGame::Sm3dlPicaPacketSink {
            bool SubmitHardwareRegisterWrite(const Sm3dlNativeGame::Sm3dlPicaHardwareRegisterWrite&,
                                             std::string*) override {
                return true;
            }
            bool SubmitDrawPacket(const Sm3dlNativeGame::Sm3dlPicaDrawPacket& packet, std::string*) override {
                Draws.push_back(packet.LightingLuts);
                return true;
            }
            std::vector<std::shared_ptr<const Sm3dlNativeGame::Sm3dlPicaLightingLutState>> Draws;
        };
        auto reference = std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>();
        auto fast = std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>();
        LutSink sink;
        fast->SetDiagnosticHistoryEnabled(false);
        fast->SetPacketSink(&sink);
        Sm3dlNativeGame::Sm3dlGspCommandPacket upload{};
        upload.Control = 1;
        upload.Parameters[0] = 0x14004800U;
        // One upload: table and position, then `count` words derived from seed.
        const auto step = [&](uint32_t table, uint32_t position, uint32_t count, uint32_t seed, bool draw) {
            std::vector<uint32_t> words{(table << 8U) | position, 0x000F01C5U, seed,
                                        0x000F01C8U | ((count - 1U) << 20U)};
            for (uint32_t index = 1; index < count; ++index) words.push_back(seed + index * 0x101U);
            if ((words.size() & 1U) != 0U) words.push_back(0U);
            upload.Parameters[1] = static_cast<uint32_t>(words.size() * sizeof(uint32_t));
            Require(reference->SubmitGspCommand(upload, words, &error) &&
                        fast->SubmitGspCommand(upload, words, &error),
                    error);
            if (!draw) return;
            Require(reference->SubmitGspCommand(fogDraw, fogDrawCommands, &error) &&
                        fast->SubmitGspCommand(fogDraw, fogDrawCommands, &error),
                    error);
            const auto expected = reference->PendingDrawPackets().back().LightingLuts;
            Require(!sink.Draws.empty() && sink.Draws.back() != nullptr && expected != nullptr &&
                        sink.Draws.back()->PackedEntries == expected->PackedEntries &&
                        sink.Draws.back()->ContentHashAvailable &&
                        sink.Draws.back()->ContentHash ==
                            Sm3dlNativeGame::ComputeSm3dlPicaLightingLutContentHash(*expected),
                    "lighting tables or hash of a draw differ from the per-word path");
        };
        for (uint32_t round = 0; round < 4U; ++round) {
            step(0U, 0U, 200U, 0x100U, true);          // content A
            step(0U, 0U, 200U, 0x900U, true);          // content B
            step(3U, 250U, 20U, 0x333U, false);        // two uploads, one draw
            step(1U, 10U, 30U, 0x444U, true);
            step(0U, 0U, 200U, 0x900U, true);          // unchanged table 0
            step(3U, 250U, 20U, 0x555U, true);
        }
        // Content never seen, from a state seen often.
        step(1U, 10U, 30U, 0x999U, true);
        step(0U, 0U, 200U, 0x100U, true);
        // The state with uploads not applied yet equals the reference's.
        step(2U, 5U, 40U, 0x777U, false);
        auto referenceState = reference->CaptureState();
        auto fastState = fast->CaptureState();
        referenceState.erase("diagnostic_history_enabled");
        fastState.erase("diagnostic_history_enabled");
        Require(referenceState.dump() == fastState.dump(),
                "frontend state with lighting-table uploads pending differs");
        Require(fast->RestoreState(fast->CaptureState(), &error), error);
        step(2U, 5U, 40U, 0x778U, true);
    }

    // A vertex program uploaded again with the same words between two draws
    // is one table for both draws (not copied, same mutation identity). A
    // changed word gives the later draw another table and leaves the table
    // the earlier draws hold as it was.
    {
        struct ProgramSink final : Sm3dlNativeGame::Sm3dlPicaPacketSink {
            bool SubmitHardwareRegisterWrite(const Sm3dlNativeGame::Sm3dlPicaHardwareRegisterWrite&,
                                             std::string*) override {
                return true;
            }
            bool SubmitDrawPacket(const Sm3dlNativeGame::Sm3dlPicaDrawPacket& packet, std::string*) override {
                Programs.push_back(packet.VertexShader.Program);
                Swizzles.push_back(packet.VertexShader.Swizzles);
                return true;
            }
            std::vector<Sm3dlNativeGame::Sm3dlPicaSharedArray<uint32_t, 4096>> Programs;
            std::vector<Sm3dlNativeGame::Sm3dlPicaSharedArray<uint32_t, 4096>> Swizzles;
        };
        auto frontend = std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>();
        // The per-word path (history on) says what each draw must carry.
        auto reference = std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>();
        ProgramSink sink;
        frontend->SetDiagnosticHistoryEnabled(false);
        frontend->SetPacketSink(&sink);
        Sm3dlNativeGame::Sm3dlGspCommandPacket upload{};
        upload.Control = 1;
        upload.Parameters[0] = 0x14004C00U;
        const auto uploadAndDraw = [&](uint32_t changedWord) {
            constexpr uint32_t kCount = 40U;
            std::vector<uint32_t> words;
            for (const uint32_t base : {0x2CBU, 0x2D5U}) {
                words.insert(words.end(), {3U, 0x000F0000U | base, 0x08000000U + base,
                                           (0x000F0000U | (base + 1U)) | ((kCount - 1U) << 20U)});
                for (uint32_t index = 1; index < kCount; ++index) {
                    words.push_back(0x08000000U + base + index * 0x11U + (index == 7U ? changedWord : 0U));
                }
                if ((words.size() & 1U) != 0U) words.push_back(0U);
            }
            upload.Parameters[1] = static_cast<uint32_t>(words.size() * sizeof(uint32_t));
            Require(frontend->SubmitGspCommand(upload, words, &error) &&
                        reference->SubmitGspCommand(upload, words, &error),
                    error);
            Require(frontend->SubmitGspCommand(fogDraw, fogDrawCommands, &error) &&
                        reference->SubmitGspCommand(fogDraw, fogDrawCommands, &error),
                    error);
            const auto& expected = reference->PendingDrawPackets().back().VertexShader;
            Require(!sink.Programs.empty() && sink.Programs.back().Values() == expected.Program.Values() &&
                        sink.Swizzles.back().Values() == expected.Swizzles.Values(),
                    "vertex program tables of a draw differ from the per-word path");
        };
        uploadAndDraw(0U);
        uploadAndDraw(0U);
        uploadAndDraw(0x100U);
        uploadAndDraw(0x100U);
        // Back and forth between the two programs: each content keeps its
        // one table (a change seen before, or a content seen before).
        uploadAndDraw(0U);
        uploadAndDraw(0x100U);
        uploadAndDraw(0U);
        uploadAndDraw(0x100U);
        uploadAndDraw(0x200U);
        uploadAndDraw(0U);
        Require(sink.Programs.size() == 10U, "program upload test did not get its ten draws");
        for (const size_t draw : {4U, 6U, 9U}) {
            Require(sink.Programs[draw].Values().data() == sink.Programs[0].Values().data() &&
                        sink.Programs[draw].MutationIdentity() == sink.Programs[0].MutationIdentity() &&
                        sink.Swizzles[draw].Values().data() == sink.Swizzles[0].Values().data(),
                    "a vertex program seen before got another table");
        }
        for (const size_t draw : {5U, 7U}) {
            Require(sink.Programs[draw].Values().data() == sink.Programs[2].Values().data() &&
                        sink.Swizzles[draw].Values().data() == sink.Swizzles[2].Values().data(),
                    "the second vertex program seen before got another table");
        }
        Require(sink.Programs[8].Values().data() != sink.Programs[0].Values().data() &&
                    sink.Programs[8].Values().data() != sink.Programs[2].Values().data(),
                "a third vertex program took the table of another one");
        {
            auto referenceState = reference->CaptureState();
            auto state = frontend->CaptureState();
            referenceState.erase("diagnostic_history_enabled");
            state.erase("diagnostic_history_enabled");
            Require(referenceState.dump() == state.dump(),
                    "frontend state after program uploads differs from the per-word path");
        }
        Require(sink.Programs[0].MutationIdentity() == sink.Programs[1].MutationIdentity() &&
                    sink.Programs[0].Values().data() == sink.Programs[1].Values().data() &&
                    sink.Swizzles[0].Values().data() == sink.Swizzles[1].Values().data(),
                "a vertex program uploaded again unchanged became another table");
        Require(sink.Programs[2].MutationIdentity() != sink.Programs[1].MutationIdentity() &&
                    sink.Programs[2].Values().data() != sink.Programs[1].Values().data() &&
                    sink.Programs[2].Values().data() == sink.Programs[3].Values().data() &&
                    sink.Swizzles[2].Values().data() != sink.Swizzles[1].Values().data(),
                "a changed vertex program kept the table of the earlier draws");
        Require(sink.Programs[1].Values()[3U + 7U] == 0x08000000U + 0x2CBU + 7U * 0x11U &&
                    sink.Programs[3].Values()[3U + 7U] == 0x08000000U + 0x2CBU + 7U * 0x11U + 0x100U &&
                    sink.Programs[3].Values()[3U + 8U] == 0x08000000U + 0x2CBU + 8U * 0x11U &&
                    sink.Swizzles[3].Values()[3U + 7U] == 0x08000000U + 0x2D5U + 7U * 0x11U + 0x100U,
                "vertex program words of a draw are not the uploaded ones");
    }

    auto procTexFrontend =
        std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>();
    Sm3dlNativeGame::Sm3dlGspCommandPacket procTexUpload{};
    procTexUpload.Control = 1;
    procTexUpload.Parameters[0] = 0x14004200U;
    constexpr uint32_t procTexValue127 = 0x00123045U;
    constexpr uint32_t procTexValue0 = 0x00ABC678U;
    constexpr std::array<uint32_t, 5> procTexUploadCommands{
        (2U << 8U) | 127U, 0x000F00AFU, procTexValue127,
        0x801F00B0U, procTexValue0};
    procTexUpload.Parameters[1] = static_cast<uint32_t>(
        procTexUploadCommands.size() * sizeof(uint32_t));
    Require(procTexFrontend->SubmitGspCommand(
                procTexUpload, procTexUploadCommands, &error),
            error);
    Sm3dlNativeGame::Sm3dlGspCommandPacket procTexDraw{};
    procTexDraw.Control = 1;
    procTexDraw.Parameters[0] = 0x14004300U;
    procTexDraw.Parameters[1] = 8U;
    Require(procTexFrontend->SubmitGspCommand(
                procTexDraw, fogDrawCommands, &error),
            error);
    const auto& procTexUploadedPacket =
        procTexFrontend->PendingDrawPackets().back();
    Require((procTexFrontend->ReadPicaRegister(0x0AFU).value_or(0U) & 0xFFU) ==
                129U &&
                procTexUploadedPacket.ProcTexLuts.ColorMap[127] ==
                    procTexValue127 &&
                procTexUploadedPacket.ProcTexLuts.ColorMap[0] == procTexValue0,
            "PICA procedural texture LUT upload did not preserve native "
            "index and table modulo semantics");

    auto procTexPacket = fragmentPacket;
    procTexPacket.Registers[0x080U] = (1U << 10U) | (1U << 8U);
    procTexPacket.Registers[0x0A8U] = 1U | (1U << 3U);
    procTexPacket.Registers[0x0ACU] = 128U << 11U;
    procTexPacket.Registers[0x0ADU] = 0U;
    procTexPacket.Registers[0x0C0U] = 0x00060006U;
    for (size_t index = 0; index < procTexPacket.ProcTexLuts.ColorMap.size();
         ++index) {
        const uint32_t value = static_cast<uint32_t>(index * 4095U / 127U);
        procTexPacket.ProcTexLuts.ColorMap[index] = value;
        procTexPacket.ProcTexLuts.AlphaMap[index] = value;
    }
    for (size_t index = 0; index < procTexPacket.ProcTexLuts.Color.size();
         ++index) {
        const uint32_t value = static_cast<uint32_t>(index);
        procTexPacket.ProcTexLuts.Color[index] =
            value | (value << 8U) | (value << 16U) | 0xFF000000U;
    }
    Require(Sm3dlNativeGame::DecodeSm3dlPicaDrawState(
                procTexPacket, fragmentState, &error) &&
                Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                    procTexPacket, fragmentState, generatedFragment, &error),
            error);
    const auto procTexFeatures =
        Sm3dlNativeGame::AnalyzeSm3dlPicaFragmentFeatures(
            procTexPacket, fragmentState);
    const auto procTexIdentity =
        Sm3dlNativeGame::BuildSm3dlPicaCanonicalDrawIdentity(
            procTexPacket, fragmentState);
    const uint64_t procTexStateKey = generatedFragment.StateKey;
    Require(procTexFeatures.ProceduralTextureEnabled &&
                procTexFeatures.ProceduralTextureReferenced &&
                procTexFeatures.FullySupported() &&
                generatedFragment.Source.find("pica_sample_proctex()") !=
                    std::string::npos &&
                generatedFragment.Source.find(
                    "pica_proctex_color_lut[256]") != std::string::npos,
            "native PICA procedural texture shader was not generated");
    procTexPacket.ProcTexLuts.ColorMap[0] ^= 1U;
    Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                procTexPacket, fragmentState, generatedFragment, &error),
            error);
    const auto changedProcTexIdentity =
        Sm3dlNativeGame::BuildSm3dlPicaCanonicalDrawIdentity(
            procTexPacket, fragmentState);
    Require(generatedFragment.StateKey != procTexStateKey &&
                changedProcTexIdentity.FragmentProgramId !=
                    procTexIdentity.FragmentProgramId,
            "procedural texture LUT data was omitted from shader identity");
    {
        // Depth left to fixed function is another specialized program: two
        // draws differing only in their depth mapping are two pipelines.
        auto rasterState = fragmentState;
        rasterState.OutputMerger.FragmentOperationMode = 0;
        rasterState.Viewport.ZBuffering = true;
        rasterState.Viewport.DepthRange = -1.0F;
        rasterState.Viewport.NearPlane = 0.0F;
        auto explicitState = rasterState;
        explicitState.Viewport.DepthRange = -0.5F;
        Require(Sm3dlNativeGame::Sm3dlPicaFragmentDepthIsRasterDepth(rasterState) &&
                    !Sm3dlNativeGame::Sm3dlPicaFragmentDepthIsRasterDepth(explicitState) &&
                    Sm3dlNativeGame::BuildSm3dlPicaCanonicalDrawIdentity(procTexPacket, rasterState)
                            .FragmentProgramId !=
                        Sm3dlNativeGame::BuildSm3dlPicaCanonicalDrawIdentity(procTexPacket, explicitState)
                            .FragmentProgramId,
                "fixed-function depth was omitted from the fragment program identity");
    }

    Sm3dlNativeGame::Sm3dlGspCommandPacket irqSubmit{};
    irqSubmit.Control = 1;
    irqSubmit.Parameters[0] = 0x14003000U;
    irqSubmit.Parameters[1] = 8U;
    constexpr std::array<uint32_t, 2> irqCommandList{
        0x12345678U, 0x000F0010U};
    Require(frontend.SubmitGspCommand(irqSubmit, irqCommandList, &error),
            error);
    const auto interrupts = frontend.TakePendingInterrupts();
    Require(interrupts.size() == 1 &&
                interrupts[0] ==
                    Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d,
            "PICA IRQ request did not produce the native P3D interrupt");

    // CMDBUF_JUMP0/1 (0x23C/0x23D): the list sent by the GSP jumps to another
    // buffer (physical address = CMDBUF_ADDRn * 8, size = CMDBUF_SIZEn * 8)
    // and the rest of the current buffer does not run. SM3DL calls a
    // subroutine this way (jump 0 to the subroutine, which returns with jump
    // 1) and the end-of-list IRQ (0x010) exists only in the return buffer:
    // without the jump there is no P3D and the list never completes.
    {
        Sm3dlNativeGame::Sm3dlNativePicaFrontend jumpFrontend;
        // Subroutine (physical 0x18001000, 3 pairs): marks 0x041, jumps to the
        // return buffer (CMDBUF_JUMP1) and the write after the jump must not run.
        const std::vector<uint32_t> subroutine{
            0x00000041U, 0x000F0041U,
            0x00000001U, 0x000F023DU,
            0xDEADBEEFU, 0x000F0043U};
        // Return buffer (physical 0x20002000, 3 pairs): marks 0x042 and requests the IRQ.
        const std::vector<uint32_t> returnBuffer{
            0x00000042U, 0x000F0042U,
            0x12345678U, 0x000F0020U,
            0x12345678U, 0x000F0010U};
        uint32_t reads = 0;
        jumpFrontend.SetCommandBufferReader(
            [&](uint32_t physicalAddress, uint32_t byteSize,
                std::vector<uint32_t>& words, uint32_t& guestAddress) {
                ++reads;
                const std::vector<uint32_t>* source =
                    physicalAddress == 0x18001000U   ? &subroutine
                    : physicalAddress == 0x20002000U ? &returnBuffer
                                                     : nullptr;
                if (source == nullptr || byteSize > source->size() * 4U)
                    return false;
                words.assign(source->begin(),
                             source->begin() + byteSize / 4U);
                guestAddress = physicalAddress == 0x18001000U ? 0x1F001000U
                                                              : 0x14002000U;
                return true;
            });
        // GSP list: CMDBUF_SIZE0/1, ADDR0/1 and JUMP0 in one grouped write
        // (as SM3DL builds it) and a write after the jump that does not run.
        const std::array<uint32_t, 8> callList{
            static_cast<uint32_t>(subroutine.size() * 4U / 8U), 0x804F0238U,
            static_cast<uint32_t>(returnBuffer.size() * 4U / 8U), 0x18001000U / 8U,
            0x20002000U / 8U, 0x00000001U,
            0xDEADBEEFU, 0x000F0044U};
        Sm3dlNativeGame::Sm3dlGspCommandPacket callSubmit{};
        callSubmit.Control = 1;
        callSubmit.Parameters[0] = 0x14004000U;
        callSubmit.Parameters[1] = static_cast<uint32_t>(callList.size() * 4U);
        Require(jumpFrontend.SubmitGspCommand(callSubmit, callList, &error),
                "PICA command buffer jump failed: " + error);
        const auto jumpInterrupts = jumpFrontend.TakePendingInterrupts();
        Require(reads == 2U &&
                    jumpFrontend.ReadPicaRegister(0x41U) == 0x41U &&
                    jumpFrontend.ReadPicaRegister(0x42U) == 0x42U,
                "PICA CMDBUF_JUMP0/1 did not run the subroutine and the "
                "return buffer");
        Require(jumpFrontend.ReadPicaRegister(0x43U) == 0U &&
                    jumpFrontend.ReadPicaRegister(0x44U) == 0U,
                "PICA ran the words after a command buffer jump");
        Require(jumpInterrupts.size() == 1U &&
                    jumpInterrupts[0] ==
                        Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d,
                "the IRQ request in the return buffer gave no P3D");
        const auto jumpWrite = std::find_if(
            jumpFrontend.PendingRegisterWrites().begin(),
            jumpFrontend.PendingRegisterWrites().end(),
            [](const auto& write) { return write.RegisterId == 0x42U; });
        Require(jumpWrite != jumpFrontend.PendingRegisterWrites().end() &&
                    jumpWrite->CommandListAddress == 0x14002000U,
                "a jumped buffer write is not attributed to its own address");

        // Unfinalized nngx streaming-submitted command list: AddSubJump wrote
        // 0x804F0238 with SIZE1 == 0 and ADDR1 pointing to the continuation
        // inside the same unsplit submitted buffer. CMDBUF_JUMP1 must resume
        // the remaining words of the submitted buffer (including trailing
        // draws and the P3D IRQ) on both slow and fast paths.
        {
            const std::vector<uint32_t> sub1{
                0x00000045U, 0x000F0045U,
                0x00000001U, 0x000F023DU,
                0xDEADBEEFU, 0x000F0046U};
            const std::vector<uint32_t> sub2{
                0x00000048U, 0x000F0048U,
                0x00000001U, 0x000F023DU,
                0xDEADBEEFU, 0x000F0049U};
            // Primary unsplit list at 0x14500D18 (PA 0x20500D18):
            //   [0..5]   AddSubJump #1 -> sub1, return to 0x20500D30 (SIZE1=0)
            //   [6..7]   reg 0x47 = 0x47 (between sub1 and sub2)
            //   [8..13]  AddSubJump #2 -> sub2, return to 0x20500D50 (SIZE1=0)
            //   [14..15] reg 0x4A = 0x4A (after sub2)
            //   [16..17] P3D IRQ (0x12345678 / 0x000F0010)
            const std::array<uint32_t, 18> unsplitReturnCall{
                static_cast<uint32_t>(sub1.size() * 4U / 8U), 0x804F0238U,
                0U, 0x22EF3180U / 8U,
                0x20500D30U / 8U, 0x00000001U,
                0x00000047U, 0x000F0047U,
                static_cast<uint32_t>(sub2.size() * 4U / 8U), 0x804F0238U,
                0U, 0x22EF4180U / 8U,
                0x20500D50U / 8U, 0x00000001U,
                0x0000004AU, 0x000F004AU,
                0x12345678U, 0x000F0010U};
            Sm3dlNativeGame::Sm3dlGspCommandPacket unsplitSubmit{};
            unsplitSubmit.Control = 1;
            unsplitSubmit.Parameters[0] = 0x14500D18U;
            unsplitSubmit.Parameters[1] =
                static_cast<uint32_t>(unsplitReturnCall.size() * 4U);

            auto makeSubReader = [&](uint32_t& readsOut) {
                return [&](uint32_t physicalAddress, uint32_t byteSize,
                           std::vector<uint32_t>& words, uint32_t& guestAddress) {
                    ++readsOut;
                    if (physicalAddress == 0x22EF3180U &&
                        byteSize == sub1.size() * 4U) {
                        words = sub1;
                        guestAddress = 0x16EF3180U;
                        return true;
                    }
                    if (physicalAddress == 0x22EF4180U &&
                        byteSize == sub2.size() * 4U) {
                        words = sub2;
                        guestAddress = 0x16EF4180U;
                        return true;
                    }
                    return false;
                };
            };

            // Slow diagnostic path
            {
                Sm3dlNativeGame::Sm3dlNativePicaFrontend slowResume;
                uint32_t subReads = 0U;
                slowResume.SetCommandBufferReader(makeSubReader(subReads));
                Require(slowResume.SubmitGspCommand(unsplitSubmit,
                                                    unsplitReturnCall, &error),
                        "unsplit zero-size CMDBUF_JUMP1 resume failed on slow path: " +
                            error);
                const auto irqs = slowResume.TakePendingInterrupts();
                Require(subReads == 2U &&
                            slowResume.ReadPicaRegister(0x45U) == 0x45U &&
                            slowResume.ReadPicaRegister(0x46U) == 0U &&
                            slowResume.ReadPicaRegister(0x47U) == 0x47U &&
                            slowResume.ReadPicaRegister(0x48U) == 0x48U &&
                            slowResume.ReadPicaRegister(0x49U) == 0U &&
                            slowResume.ReadPicaRegister(0x4AU) == 0x4AU &&
                            irqs.size() == 1U &&
                            irqs[0] == Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d,
                        "unsplit zero-size CMDBUF_JUMP1 slow path did not resume "
                        "through both sub-buffers and P3D IRQ");
            }

            // Fast in-place path (ExecuteCommandListFast)
            {
                struct NullSink final : Sm3dlNativeGame::Sm3dlPicaPacketSink {
                    bool SubmitHardwareRegisterWrite(
                        const Sm3dlNativeGame::Sm3dlPicaHardwareRegisterWrite&,
                        std::string*) override {
                        return true;
                    }
                    bool SubmitDrawPacket(
                        const Sm3dlNativeGame::Sm3dlPicaDrawPacket&,
                        std::string*) override {
                        return true;
                    }
                } sink;
                Sm3dlNativeGame::Sm3dlNativePicaFrontend fastResume;
                fastResume.SetDiagnosticHistoryEnabled(false);
                fastResume.SetInPlaceDrawPackets(true);
                fastResume.SetPacketSink(&sink);
                uint32_t subReads = 0U;
                fastResume.SetCommandBufferReader(makeSubReader(subReads));
                Require(fastResume.SubmitGspCommand(unsplitSubmit,
                                                    unsplitReturnCall, &error),
                        "unsplit zero-size CMDBUF_JUMP1 resume failed on fast path: " +
                            error);
                const auto irqs = fastResume.TakePendingInterrupts();
                Require(subReads == 2U &&
                            fastResume.ReadPicaRegister(0x45U) == 0x45U &&
                            fastResume.ReadPicaRegister(0x46U) == 0U &&
                            fastResume.ReadPicaRegister(0x47U) == 0x47U &&
                            fastResume.ReadPicaRegister(0x48U) == 0x48U &&
                            fastResume.ReadPicaRegister(0x49U) == 0U &&
                            fastResume.ReadPicaRegister(0x4AU) == 0x4AU &&
                            irqs.size() == 1U &&
                            irqs[0] == Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d,
                        "unsplit zero-size CMDBUF_JUMP1 fast path did not resume "
                        "through both sub-buffers and P3D IRQ");
            }
        }

        // SplitReq-before-PatchSize1 race recovery: submitted list already
        // ended at 0x14500D30 with SIZE1 == 0 in the snapshot, while live
        // guest RAM at 0x20500D20 now holds the patched SIZE1.
        {
            const std::vector<uint32_t> subBuf{
                0x00000045U, 0x000F0045U,
                0x00000001U, 0x000F023DU};
            const std::vector<uint32_t> liveTail{
                0x0000004BU, 0x000F004BU,
                0x12345678U, 0x000F0010U};
            const std::array<uint32_t, 6> splitPacket{
                static_cast<uint32_t>(subBuf.size() * 4U / 8U), 0x804F0238U,
                0U, 0x22EF3180U / 8U,
                0x20500D30U / 8U, 0x00000001U};
            const std::array<uint32_t, 4> livePatchedSlot{
                0x804F0238U,
                static_cast<uint32_t>(liveTail.size() * 4U / 8U),
                0x22EF3180U / 8U,
                0x20500D30U / 8U};
            Sm3dlNativeGame::Sm3dlGspCommandPacket splitSubmit{};
            splitSubmit.Control = 1;
            splitSubmit.Parameters[0] = 0x14500D18U;
            splitSubmit.Parameters[1] =
                static_cast<uint32_t>(splitPacket.size() * 4U);

            Sm3dlNativeGame::Sm3dlNativePicaFrontend liveFrontend;
            liveFrontend.SetCommandBufferViewReader(
                [&](uint32_t physicalAddress, uint32_t byteSize,
                    std::span<const uint32_t>& words, uint32_t& guestAddress) {
                    if (physicalAddress == 0x22EF3180U &&
                        byteSize == subBuf.size() * 4U) {
                        words = subBuf;
                        guestAddress = 0x16EF3180U;
                        return true;
                    }
                    if (physicalAddress == 0x20500D1CU && byteSize == 16U) {
                        words = livePatchedSlot;
                        guestAddress = 0x14500D1CU;
                        return true;
                    }
                    if (physicalAddress == 0x20500D30U &&
                        byteSize == liveTail.size() * 4U) {
                        words = liveTail;
                        guestAddress = 0x14500D30U;
                        return true;
                    }
                    return false;
                });
            Require(liveFrontend.SubmitGspCommand(splitSubmit, splitPacket, &error),
                    "live SIZE1 recovery failed: " + error);
            const auto irqs = liveFrontend.TakePendingInterrupts();
            Require(liveFrontend.ReadPicaRegister(0x45U) == 0x45U &&
                        liveFrontend.ReadPicaRegister(0x4BU) == 0x4BU &&
                        irqs.size() == 1U &&
                        irqs[0] == Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d,
                    "live SIZE1 recovery did not run continuation and P3D IRQ");
        }

        // Backward/stale ADDR1 inside the submitted buffer must not loop when
        // SIZE1 == 0; forward-progress floor terminates cleanly instead of
        // replaying draws to the 16384 jump limit.
        {
            const std::vector<uint32_t> staleSub{
                0x0000004CU, 0x000F004CU,
                0x00000001U, 0x000F023DU};
            const std::array<uint32_t, 12> staleList{
                static_cast<uint32_t>(staleSub.size() * 4U / 8U), 0x804F0238U,
                0U, 0x22EF5180U / 8U,
                0x20500D30U / 8U, 0x00000001U,
                // At 0x14500D30: second jump with stale ADDR1 == 0x20500D30 (not > floor)
                static_cast<uint32_t>(staleSub.size() * 4U / 8U), 0x804F0238U,
                0U, 0x22EF5180U / 8U,
                0x20500D30U / 8U, 0x00000001U};
            Sm3dlNativeGame::Sm3dlGspCommandPacket staleSubmit{};
            staleSubmit.Control = 1;
            staleSubmit.Parameters[0] = 0x14500D18U;
            staleSubmit.Parameters[1] =
                static_cast<uint32_t>(staleList.size() * 4U);
            Sm3dlNativeGame::Sm3dlNativePicaFrontend staleFrontend;
            uint32_t subHits = 0U;
            staleFrontend.SetCommandBufferReader(
                [&](uint32_t physicalAddress, uint32_t byteSize,
                    std::vector<uint32_t>& words, uint32_t& guestAddress) {
                    if (physicalAddress == 0x22EF5180U &&
                        byteSize == staleSub.size() * 4U) {
                        ++subHits;
                        words = staleSub;
                        guestAddress = 0x16EF5180U;
                        return true;
                    }
                    return false;
                });
            Require(staleFrontend.SubmitGspCommand(staleSubmit, staleList, &error),
                    "stale zero-size ADDR1 should terminate cleanly, not hit jump limit: " +
                        error);
            Require(subHits == 2U,
                    "stale zero-size ADDR1 replayed sub-buffer unexpectedly");
        }

        // Genuine zero-size CMDBUF_JUMP1 whose target is at/outside the end of
        // the submitted buffer and has no live patched SIZE1 terminates cleanly
        // as end-of-list on both slow and fast paths.
        {
            const std::vector<uint32_t> subToZero{
                0x00000045U, 0x000F0045U,
                0x00000001U, 0x000F023DU,
                0xDEADBEEFU, 0x000F0046U};
            const std::array<uint32_t, 6> terminalZeroCall{
                static_cast<uint32_t>(subToZero.size() * 4U / 8U), 0x804F0238U,
                0U, 0x18001000U / 8U,
                0x20500D30U / 8U, 0x00000001U};
            Sm3dlNativeGame::Sm3dlGspCommandPacket zeroSubmit{};
            zeroSubmit.Control = 1;
            zeroSubmit.Parameters[0] = 0x14500D18U;
            zeroSubmit.Parameters[1] =
                static_cast<uint32_t>(terminalZeroCall.size() * 4U);

            // Slow diagnostic path
            {
                Sm3dlNativeGame::Sm3dlNativePicaFrontend slowZero;
                slowZero.SetCommandBufferReader(
                    [&](uint32_t physicalAddress, uint32_t byteSize,
                        std::vector<uint32_t>& words, uint32_t& guestAddress) {
                        if (physicalAddress != 0x18001000U ||
                            byteSize != subToZero.size() * 4U) {
                            return false;
                        }
                        words = subToZero;
                        guestAddress = 0x16EF3180U;
                        return true;
                    });
                Require(slowZero.SubmitGspCommand(zeroSubmit, terminalZeroCall,
                                                  &error),
                        "terminal zero-size CMDBUF_JUMP1 must terminate cleanly on slow path: " +
                            error);
                Require(slowZero.ReadPicaRegister(0x45U) == 0x45U &&
                            slowZero.ReadPicaRegister(0x46U) == 0U,
                        "terminal zero-size CMDBUF_JUMP1 slow path ran trailing words");
            }

            // Fast in-place path (ExecuteCommandListFast)
            {
                struct NullSink final : Sm3dlNativeGame::Sm3dlPicaPacketSink {
                    bool SubmitHardwareRegisterWrite(
                        const Sm3dlNativeGame::Sm3dlPicaHardwareRegisterWrite&,
                        std::string*) override {
                        return true;
                    }
                    bool SubmitDrawPacket(
                        const Sm3dlNativeGame::Sm3dlPicaDrawPacket&,
                        std::string*) override {
                        return true;
                    }
                } sink;
                Sm3dlNativeGame::Sm3dlNativePicaFrontend fastZero;
                fastZero.SetDiagnosticHistoryEnabled(false);
                fastZero.SetInPlaceDrawPackets(true);
                fastZero.SetPacketSink(&sink);
                fastZero.SetCommandBufferReader(
                    [&](uint32_t physicalAddress, uint32_t byteSize,
                        std::vector<uint32_t>& words, uint32_t& guestAddress) {
                        if (physicalAddress != 0x18001000U ||
                            byteSize != subToZero.size() * 4U) {
                            return false;
                        }
                        words = subToZero;
                        guestAddress = 0x16EF3180U;
                        return true;
                    });
                Require(fastZero.SubmitGspCommand(zeroSubmit, terminalZeroCall,
                                                  &error),
                        "terminal zero-size CMDBUF_JUMP1 must terminate cleanly on fast path: " +
                            error);
                Require(fastZero.ReadPicaRegister(0x45U) == 0x45U &&
                            fastZero.ReadPicaRegister(0x46U) == 0U,
                        "terminal zero-size CMDBUF_JUMP1 fast path ran trailing words");
            }
        }

        // Without a reader the jump is an explicit error (before: silently
        // ignored, and the game waited forever for a P3D that never came).
        Sm3dlNativeGame::Sm3dlNativePicaFrontend noReader;
        Require(!noReader.SubmitGspCommand(callSubmit, callList, &error) &&
                    error.find("jump") != std::string::npos,
                "a PICA command buffer jump without a reader was ignored");
        // Buffer that jumps to itself: the jump limit ends it.
        Sm3dlNativeGame::Sm3dlNativePicaFrontend loopFrontend;
        const std::vector<uint32_t> selfJump{
            0x00000001U, 0x000F023CU};
        loopFrontend.SetCommandBufferReader(
            [&](uint32_t, uint32_t byteSize, std::vector<uint32_t>& words,
                uint32_t& guestAddress) {
                if (byteSize != selfJump.size() * 4U) return false;
                words = selfJump;
                guestAddress = 0x14005000U;
                return true;
            });
        const std::array<uint32_t, 6> loopList{
            1U, 0x000F0238U, 0x20005000U / 8U, 0x000F023AU,
            0x00000001U, 0x000F023CU};
        callSubmit.Parameters[1] = static_cast<uint32_t>(loopList.size() * 4U);
        Require(!loopFrontend.SubmitGspCommand(callSubmit, loopList, &error) &&
                    error.find("jump") != std::string::npos,
                "a self-jumping PICA command buffer did not stop");

        // Benign hardware edge cases: a TextureCopy with zero 16-byte blocks
        // is a no-op, and a trailing odd word cannot form an 8-byte (value,
        // header) pair and terminates cleanly in both slow and fast paths.
        MemoryFillSink edgeSink;
        Sm3dlNativeGame::Sm3dlNativePicaFrontend edgeSlow(&edgeSink);
        Sm3dlNativeGame::Sm3dlGspCommandPacket zeroCopy{};
        zeroCopy.Control =
            static_cast<uint32_t>(Sm3dlNativeGame::Sm3dlGspCommandId::TextureCopy);
        zeroCopy.Parameters[2] = 12U;  // aligns down to 0 bytes
        Require(edgeSlow.SubmitGspCommand(zeroCopy, {}, &error) &&
                    edgeSink.TransferCount == 0U,
                "zero-aligned-length TextureCopy should be a benign no-op: " + error);

        const std::array<uint32_t, 3> oddList{0x00000055U, 0x000F0041U, 0xDEADBEEFU};
        Sm3dlNativeGame::Sm3dlGspCommandPacket oddSubmit{};
        oddSubmit.Control =
            static_cast<uint32_t>(Sm3dlNativeGame::Sm3dlGspCommandId::SubmitCommandList);
        oddSubmit.Parameters[0] = 0x14006000U;
        oddSubmit.Parameters[1] = static_cast<uint32_t>(oddList.size() * 4U);
        Require(edgeSlow.SubmitGspCommand(oddSubmit, oddList, &error) &&
                    edgeSlow.ReadPicaRegister(0x41U) == 0x55U,
                "slow PICA command list with trailing odd word should succeed: " + error);

        Sm3dlNativeGame::Sm3dlNativePicaFrontend edgeFast(&edgeSink);
        edgeFast.SetDiagnosticHistoryEnabled(false);
        Require(edgeFast.SubmitGspCommand(oddSubmit, oddList, &error) &&
                    edgeFast.ReadPicaRegister(0x41U) == 0x55U,
                "fast PICA command list with trailing odd word should succeed: " + error);
    }

    MemoryFillSink runtimeSink;
    auto runtimeFrontendStorage =
        std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>(
            &runtimeSink);
    auto& runtimeFrontend = *runtimeFrontendStorage;
    runtimeFrontend.SetDiagnosticHistoryEnabled(false);
    Require(runtimeFrontend.SubmitGspCommand(
                drawSubmit, drawCommandList, &error) &&
                runtimeSink.DrawCount == 1U &&
                runtimeFrontend.PendingGspCommands().empty() &&
                runtimeFrontend.PendingRegisterWrites().empty() &&
                runtimeFrontend.PendingDrawPackets().empty() &&
                runtimeFrontend.ReadPicaRegister(0x228U) == 3U,
            "history-free PICA runtime changed draw submission state");

    const auto runtimeStateBytes = nlohmann::json::to_msgpack(
        runtimeFrontend.CaptureState());
    auto restoredFrontendStorage =
        std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>(
            &runtimeSink);
    auto& restoredFrontend = *restoredFrontendStorage;
    Require(restoredFrontend.RestoreState(
                nlohmann::json::from_msgpack(runtimeStateBytes), &error) &&
                restoredFrontend.ReadPicaRegister(0x228U) == 3U &&
                restoredFrontend.PendingGspCommands().empty() &&
                restoredFrontend.PendingDrawPackets().empty(),
            "native PICA frontend state did not survive binary round-trip");

    {
        // Offline DVLB/DVLE + Yaz0 vertex program extractor test (synthetic SHBIN).
        std::vector<uint8_t> dvlb;
        const auto push16 = [&](uint16_t v) {
            dvlb.push_back(static_cast<uint8_t>(v & 0xFFU));
            dvlb.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
        };
        const auto push32 = [&](uint32_t v) {
            for (unsigned shift = 0U; shift < 32U; shift += 8U) {
                dvlb.push_back(static_cast<uint8_t>((v >> shift) & 0xFFU));
            }
        };
        // DVLB header: 2 DVLEs (1 vertex, 1 geometry which must be skipped).
        dvlb.insert(dvlb.end(), {'D', 'V', 'L', 'B'});
        push32(2U);
        const size_t dvle0PtrPos = dvlb.size();
        push32(0U);
        const size_t dvle1PtrPos = dvlb.size();
        push32(0U);
        // DVLP header (28 bytes) + 2 code words (MOV o0, v0; END) + 2 8-byte opdescs.
        const size_t dvlpPos = dvlb.size();
        (void)dvlpPos;
        dvlb.insert(dvlb.end(), {'D', 'V', 'L', 'P'});
        push32(0U);
        push32(28U); // code offset
        push32(2U);  // code words
        push32(36U); // opdesc offset
        push32(2U);  // opdesc count (8 bytes each: opdesc + mask)
        push32(0U);
        nihstro::SwizzlePattern idSwiz{0U};
        idSwiz.SetSelectorSrc1(0, nihstro::SwizzlePattern::Selector::x);
        idSwiz.SetSelectorSrc1(1, nihstro::SwizzlePattern::Selector::y);
        idSwiz.SetSelectorSrc1(2, nihstro::SwizzlePattern::Selector::z);
        idSwiz.SetSelectorSrc1(3, nihstro::SwizzlePattern::Selector::w);
        idSwiz.dest_mask = 0xFU;
        const uint32_t movInst = ArithmeticInstruction(
            nihstro::OpCode::Id::MOV,
            nihstro::DestRegister::FromTypeAndIndex(nihstro::RegisterType::Output, 0),
            nihstro::SourceRegister::FromTypeAndIndex(nihstro::RegisterType::Input, 0),
            nihstro::SourceRegister{0U}, 1U); // opdesc[1] tests 8-byte stride
        nihstro::Instruction endInst{0U};
        endInst.opcode = nihstro::OpCode::Id::END;
        push32(movInst);
        push32(endInst.hex);
        push32(0U);
        push32(0xDEADBEEFU); // opdesc[0] trailing mask word (must be skipped)
        push32(idSwiz.hex);
        push32(0xFU);
        // DVLE 0: vertex (isGeo=0), o0=pos, o1=tc0.xy+tc1.zw, o2=tc2.xy.
        const uint32_t dvle0Off = static_cast<uint32_t>(dvlb.size());
        std::memcpy(dvlb.data() + dvle0PtrPos, &dvle0Off, 4U);
        dvlb.insert(dvlb.end(), {'D', 'V', 'L', 'E'});
        push16(0U);
        dvlb.push_back(0U); // vertex
        dvlb.push_back(0U);
        push32(0U); // main
        push32(2U); // end
        push16(0x1U);
        push16(0x7U); // outMask = o0|o1|o2
        for (int i = 0; i < 5; ++i) push32(0U);
        push32(0x40U); // outTblOffset
        push32(4U);    // outTblCount
        push32(0U); push32(0U); push32(0U); push32(0U);
        // 4 out entries (8 bytes each): pos@o0, tc0@o1.xy, tc1@o1.zw, tc2@o2.xy
        push16(0U); push16(0U); push16(0xFU); push16(0U);
        push16(3U); push16(1U); push16(0x3U); push16(0U);
        push16(5U); push16(1U); push16(0xCU); push16(0U);
        push16(6U); push16(2U); push16(0x3U); push16(0U);
        // DVLE 1: geometry (isGeo=1), must be ignored.
        const uint32_t dvle1Off = static_cast<uint32_t>(dvlb.size());
        std::memcpy(dvlb.data() + dvle1PtrPos, &dvle1Off, 4U);
        dvlb.insert(dvlb.end(), {'D', 'V', 'L', 'E'});
        push16(0U);
        dvlb.push_back(1U); // geometry
        dvlb.push_back(0U);
        for (int i = 0; i < 12; ++i) push32(0U);

        // Wrap in trivial all-literal Yaz0 stream to test DecompressYaz0IfNeeded.
        std::vector<uint8_t> yaz0{'Y', 'a', 'z', '0'};
        const uint32_t sz = static_cast<uint32_t>(dvlb.size());
        yaz0.push_back(static_cast<uint8_t>((sz >> 24U) & 0xFFU));
        yaz0.push_back(static_cast<uint8_t>((sz >> 16U) & 0xFFU));
        yaz0.push_back(static_cast<uint8_t>((sz >> 8U) & 0xFFU));
        yaz0.push_back(static_cast<uint8_t>(sz & 0xFFU));
        for (int i = 0; i < 8; ++i) yaz0.push_back(0U);
        for (size_t pos = 0U; pos < dvlb.size(); pos += 8U) {
            yaz0.push_back(0xFFU);
            for (size_t b = 0U; b < 8U && pos + b < dvlb.size(); ++b) {
                yaz0.push_back(dvlb[pos + b]);
            }
        }
        const auto decompressed = Sm3dlNativeGame::DecompressYaz0IfNeeded(yaz0);
        Require(decompressed == dvlb, "Yaz0 literal decompression mismatch");
        const auto extracted =
            Sm3dlNativeGame::ExtractPicaDvlbVertexPrograms(decompressed, true);
        // Primary mask 0x7 + subsets 0x3 (drop tc2@o2) and 0x1 (drop tc0/tc1@o1).
        Require(extracted.size() == 3U && !extracted[0].SubsetVariant &&
                    extracted[0].OutputMask == 0x7U &&
                    extracted[1].OutputMask == 0x3U &&
                    extracted[2].OutputMask == 0x1U,
                "DVLB extractor did not emit expected vertex masks or failed to skip geo DVLE");
        Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader vsh;
        Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(
                    extracted[0].Packet, extracted[0].State, vsh, &error) &&
                    vsh.Source.find("pica_texcoord1 = vec2(pica_output1.z, pica_output1.w);") !=
                        std::string::npos &&
                    vsh.Source.find("pica_texcoord2 = vec2(pica_output2.x, pica_output2.y);") !=
                        std::string::npos,
                "DVLB extractor generated unexpected semantic wiring");
    }

    {
        // Verify all 12 parametric fragment bases cover every runtime parametric draw variant
        // (including lit draws with all LUTs disabled in 0x1C3 / 0x1C4).
        std::vector<std::string> twelveBases;
        for (unsigned index = 0U; index < 12U; ++index) {
            const bool lighting = index >= 8U || (index & 1U) != 0U;
            const bool integerTex0 = index >= 8U ? ((index - 8U) & 1U) != 0U : (index & 2U) != 0U;
            const bool procTex = index >= 8U ? ((index - 8U) & 2U) != 0U : (index & 4U) != 0U;
            const bool usesLuts = index < 8U;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader base;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaParametricBaseFragmentShader(
                        lighting, integerTex0, base, &error, procTex, usesLuts),
                    "failed to build parametric base shader");
            Require(base.Source.find("switch (") == std::string::npos &&
                        base.Source.find("switch(") == std::string::npos,
                    "parametric base shader must not contain GLSL switch statements (uam Maxwell PCNT/PBK hazard)");
            twelveBases.push_back(std::move(base.Source));
        }
        Require(Fast::Renderer3ds::PicaTevProgramGlsl().find("switch (") == std::string_view::npos &&
                    Fast::Renderer3ds::PicaTevProgramGlsl().find("switch(") == std::string_view::npos &&
                    Fast::Renderer3ds::PicaTevFragmentUniformGlsl().find("switch (") == std::string_view::npos &&
                    Fast::Renderer3ds::PicaTevFragmentUniformGlsl().find("switch(") == std::string_view::npos,
                "TEV parametric GLSL helpers must not contain GLSL switch statements");
        Require(std::set<std::string>(twelveBases.begin(), twelveBases.end()).size() == 12U,
                "12 parametric offline bases are not all distinct");
        std::set<std::string> seenRuntimeBases;
        auto lutState = std::make_shared<Sm3dlNativeGame::Sm3dlPicaLightingLutState>();
        lutState->ContentHashAvailable = true;
        lutState->ContentHash = 0x12345678ULL;
        for (unsigned mask = 0U; mask < 64U; ++mask) {
            auto pkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>();
            Sm3dlNativeGame::Sm3dlPicaDecodedDrawState st{};
            const bool lit = (mask & 1U) != 0U;
            const bool noLuts = (mask & 2U) != 0U;
            const bool intTex = (mask & 4U) != 0U;
            const bool ptex = (mask & 8U) != 0U;
            const bool fog = (mask & 16U) != 0U;
            const bool zbuf = (mask & 32U) != 0U;
            pkt->Registers[0x08FU] = lit ? 1U : 0U;
            pkt->Registers[0x1C2U] = 2U;
            pkt->Registers[0x1C3U] = 0x00000011U;
            pkt->Registers[0x1C4U] = noLuts ? 0xFFFFFFFFU : 0x00000100U;
            pkt->Registers[0x1D9U] = 0x01234567U;
            pkt->Registers[0x080U] = ptex ? (1U | (1U << 10U)) : 7U;
            pkt->Registers[0x083U] = intTex ? (2U << 28U) : 0U;
            pkt->Registers[0x0E0U] = fog ? 5U : 0U;
            pkt->Registers[0x104U] = (mask & 8U) != 0U ? 0x71U : 0U;
            pkt->Registers[0x0C0U] = 0x000F0F03U;
            pkt->LightingLuts = lutState;
            st.Textures[0].Enabled = (mask & 3U) != 0U;
            st.Textures[0].Type = intTex ? 2U : 0U;
            st.Textures[1].Enabled = true;
            st.Viewport.ZBuffering = zbuf;
            st.Viewport.DepthRange = -1.0F;
            st.Viewport.NearPlane = 0.0F;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader runtimeUber;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *pkt, st, runtimeUber, &error,
                        Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Parametric),
                    "runtime parametric shader failed");
            Require(std::find(twelveBases.begin(), twelveBases.end(), runtimeUber.Source) !=
                        twelveBases.end(),
                    "runtime parametric shader text missing from 12 offline bases");
            seenRuntimeBases.insert(runtimeUber.Source);
        }
        Require(seenRuntimeBases.size() == 12U,
                "runtime parametric matrix did not exercise all 12 bases");
    }

    {
        // Verify MayBeInf taint analysis, unsanitized DPH w=1, MOVA offset CSE invalidation,
        // and forward-DAG jump lowering in DecompileProgram.
        using nihstro::DestRegister;
        using nihstro::OpCode;
        using nihstro::RegisterType;
        using nihstro::SourceRegister;
        Sm3dlNativeGame::Sm3dlPicaDrawPacket pkt{};
        pkt.Registers[0x4FU] = 1U;
        pkt.Registers[0x50U] = 0x00000000U;
        pkt.Registers[0x2B9U] = 3U;
        pkt.Registers[0x2BDU] = 3U;
        pkt.VertexShader.Swizzles[0] = Swizzle(0xFU);
        pkt.VertexShader.SwizzleWordCount = 1U;
        auto& prog = pkt.VertexShader.Program;
        // 0: DPH r0, v0, c10        -> finite, must NOT emit sanitize_mul, must use vec4(..., 1.0)
        // 1: MOVA v0
        // 2: DP4 r1, c25[a0.x], r0  -> finite + CSE var
        // 3: DP3 r2, c25[a0.x], r0  -> reuses CSE var
        // 4: MOVA v1                -> invalidates CSE cache
        // 5: DP4 r3, c25[a0.x], r0  -> fresh CSE var
        // 6: RSQ r4, r0             -> seeds MayBeInf on r4
        // 7: JMPU b0, -> 9          -> forward DAG jump
        // 8: MUL r5, v0, r4         -> tainted by r4, MUST emit sanitize_mul
        // 9: MOV o0, r5
        // 10: MOV o1, r3
        // 11: END
        const auto v0 = SourceRegister::FromTypeAndIndex(RegisterType::Input, 0);
        const auto v1 = SourceRegister::FromTypeAndIndex(RegisterType::Input, 1);
        const auto c10 = SourceRegister::FromTypeAndIndex(RegisterType::FloatUniform, 10);
        const auto c25 = SourceRegister::FromTypeAndIndex(RegisterType::FloatUniform, 25);
        const auto r0s = SourceRegister::FromTypeAndIndex(RegisterType::Temporary, 0);
        const auto r3s = SourceRegister::FromTypeAndIndex(RegisterType::Temporary, 3);
        const auto r4s = SourceRegister::FromTypeAndIndex(RegisterType::Temporary, 4);
        const auto r5s = SourceRegister::FromTypeAndIndex(RegisterType::Temporary, 5);
        const auto r0d = DestRegister::FromTypeAndIndex(RegisterType::Temporary, 0);
        const auto r1d = DestRegister::FromTypeAndIndex(RegisterType::Temporary, 1);
        const auto r2d = DestRegister::FromTypeAndIndex(RegisterType::Temporary, 2);
        const auto r3d = DestRegister::FromTypeAndIndex(RegisterType::Temporary, 3);
        const auto r4d = DestRegister::FromTypeAndIndex(RegisterType::Temporary, 4);
        const auto r5d = DestRegister::FromTypeAndIndex(RegisterType::Temporary, 5);
        const auto o0d = DestRegister::FromTypeAndIndex(RegisterType::Output, 0);
        const auto o1d = DestRegister::FromTypeAndIndex(RegisterType::Output, 1);
        prog[0] = ArithmeticInstruction(OpCode::Id::DPH, r0d, c10, v0, 0U);
        prog[1] = MovaInstruction(v0, 0U);
        prog[2] = ArithmeticInstruction(OpCode::Id::DP4, r1d, c25, r0s, 0U, 1U);
        prog[3] = ArithmeticInstruction(OpCode::Id::DP3, r2d, c25, r0s, 0U, 1U);
        prog[4] = MovaInstruction(v1, 0U);
        prog[5] = ArithmeticInstruction(OpCode::Id::DP4, r3d, c25, r0s, 0U, 1U);
        prog[6] = ArithmeticInstruction(OpCode::Id::RSQ, r4d, r0s, SourceRegister{0U}, 0U);
        nihstro::Instruction jmpu{0U};
        jmpu.opcode = OpCode::Id::JMPU;
        jmpu.flow_control.bool_uniform_id = 0U;
        jmpu.flow_control.dest_offset = 9U;
        prog[7] = jmpu.hex;
        prog[8] = ArithmeticInstruction(OpCode::Id::MUL, r5d, v0, r4s, 0U);
        prog[9] = ArithmeticInstruction(OpCode::Id::MOV, o0d, r5s, SourceRegister{0U}, 0U);
        prog[10] = ArithmeticInstruction(OpCode::Id::MOV, o1d, r3s, SourceRegister{0U}, 0U);
        prog[11] = TrivialInstruction(OpCode::Id::END);
        pkt.VertexShader.ProgramWordCount = 12U;

        Sm3dlNativeGame::Sm3dlPicaDecodedDrawState vst{};
        Require(Sm3dlNativeGame::DecodeSm3dlPicaDrawState(pkt, vst, &error),
                "failed to decode synthetic vertex draw state");
        Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader vsh;
        Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(pkt, vst, vsh, &error),
                "failed to generate synthetic vertex shader");
        Require(vsh.Source.find("dot(vec4(uniforms.f[10].xyzw.xyz, 1.0), pica_input0.xyzw)") !=
                    std::string::npos,
                "unsanitized DPH did not force homogeneous w=1.0");
        Require(vsh.Source.find("pica_off_2_1") != std::string::npos &&
                    vsh.Source.find("pica_off_3_1") == std::string::npos &&
                    vsh.Source.find("pica_off_5_1") != std::string::npos,
                "get_offset_register CSE failed to reuse within block or invalidate on MOVA");
        Require(vsh.Source.find("while (true)") == std::string::npos &&
                    vsh.Source.find("if (jmp_to <= ") != std::string::npos,
                "forward jump DAG was not lowered without while(true) switch");
        Require(vsh.Source.find("sanitize_mul(pica_input0.xyzw, reg_tmp4.xyzw)") !=
                    std::string::npos,
                "RSQ taint did not guard downstream MUL with sanitize_mul");
    }

    // Lighting LUT (>48) and vertex program (>192) transition-index wraparound +
    // fast non-diagnostic vs diagnostic SubmitGspCommand parity.
    {
        struct CollectorSink final : Sm3dlNativeGame::Sm3dlPicaPacketSink {
            std::vector<Sm3dlNativeGame::Sm3dlPicaDrawPacket> Packets;
            bool SubmitHardwareRegisterWrite(
                const Sm3dlNativeGame::Sm3dlPicaHardwareRegisterWrite&,
                std::string*) override {
                return true;
            }
            bool SubmitDrawPacket(const Sm3dlNativeGame::Sm3dlPicaDrawPacket& p,
                                  std::string*) override {
                Packets.push_back(p);
                return true;
            }
            bool SubmitDrawPacketSource(
                const Sm3dlNativeGame::Sm3dlPicaDrawPacketSource& src,
                std::string*) override {
                Packets.emplace_back(src);
                return true;
            }
        };

        CollectorSink fastSink;
        CollectorSink refSink;
        Sm3dlNativeGame::Sm3dlNativePicaFrontend fastFe(&fastSink);
        Sm3dlNativeGame::Sm3dlNativePicaFrontend refFe(&refSink);
        fastFe.SetDiagnosticHistoryEnabled(false);
        fastFe.SetInPlaceDrawPackets(true);
        refFe.SetDiagnosticHistoryEnabled(true);
        refFe.SetInPlaceDrawPackets(false);

        auto appendCmd = [](std::vector<uint32_t>& w, uint16_t reg, uint32_t val,
                            uint8_t mask = 0xFU, bool grouped = false,
                            std::span<const uint32_t> extras = {}) {
            const uint32_t header =
                static_cast<uint32_t>(reg) | (static_cast<uint32_t>(mask) << 16U) |
                (static_cast<uint32_t>(extras.size()) << 20U) |
                (grouped ? (1U << 31U) : 0U);
            w.push_back(val);
            w.push_back(header);
            w.insert(w.end(), extras.begin(), extras.end());
            if ((w.size() & 1U) != 0U) w.push_back(0U);
        };

        std::vector<uint32_t> list;
        // Exercise 64 distinct LUT transitions (>48 ring size) and 210 distinct
        // vertex program transitions (>192 ring size), mixed with pure-store bursts.
        for (uint32_t step = 0U; step < 210U; ++step) {
            appendCmd(list, 0x0C3U, 0x10203000U + step);
            appendCmd(list, 0x2CBU, 0U);
            std::array<uint32_t, 5> progWords{
                0x88000000U + step, 0x88000001U + step * 3U,
                0x88000002U + step * 5U, 0x88000003U + step * 7U,
                0x88000004U + step * 11U};
            appendCmd(list, 0x2CCU, progWords[0], 0xFU, false,
                      std::span<const uint32_t>(progWords).subspan(1U));
            if (step < 64U) {
                appendCmd(list, 0x1C5U, (step & 3U) << 8U);
                std::array<uint32_t, 8> lutWords{};
                for (size_t k = 0; k < lutWords.size(); ++k) {
                    lutWords[k] = ((step * 17U + static_cast<uint32_t>(k)) & 0xFFFU) |
                                  ((k * 3U) << 12U);
                }
                appendCmd(list, 0x1C8U, lutWords[0], 0xFU, false,
                          std::span<const uint32_t>(lutWords).subspan(1U));
            }
            // Also re-hit recent transitions to test post-eviction hash lookups.
            if (step >= 50U && step < 58U) {
                appendCmd(list, 0x1C5U, ((step - 10U) & 3U) << 8U);
                std::array<uint32_t, 8> lutWords{};
                for (size_t k = 0; k < lutWords.size(); ++k) {
                    lutWords[k] =
                        (((step - 10U) * 17U + static_cast<uint32_t>(k)) & 0xFFFU) |
                        ((k * 3U) << 12U);
                }
                appendCmd(list, 0x1C8U, lutWords[0], 0xFU, false,
                          std::span<const uint32_t>(lutWords).subspan(1U));
            }
            appendCmd(list, 0x22EU, 1U);
        }

        Sm3dlNativeGame::Sm3dlGspCommandPacket cmd{};
        cmd.Control = static_cast<uint32_t>(Sm3dlNativeGame::Sm3dlGspCommandId::SubmitCommandList);
        cmd.Parameters[0] = 0x14010000U;
        cmd.Parameters[1] = static_cast<uint32_t>(list.size() * sizeof(uint32_t));
        Require(fastFe.SubmitGspCommand(cmd, list, &error), error);
        Require(refFe.SubmitGspCommand(cmd, list, &error), error);
        Require(fastSink.Packets.size() == refSink.Packets.size() &&
                    fastSink.Packets.size() == 210U,
                "transition wraparound draw count mismatch");
        for (size_t i = 0; i < fastSink.Packets.size(); ++i) {
            const auto& a = fastSink.Packets[i];
            const auto& b = refSink.Packets[i];
            Require(a.Registers[0x0C3U] == b.Registers[0x0C3U] &&
                        a.VertexShader.Program.Values() == b.VertexShader.Program.Values() &&
                        a.LightingLuts->ContentHashAvailable &&
                        b.LightingLuts->ContentHashAvailable &&
                        a.LightingLuts->ContentHash == b.LightingLuts->ContentHash &&
                        a.LightingLuts->PackedEntries == b.LightingLuts->PackedEntries,
                    "fast vs diagnostic transition wraparound parity mismatch");
        }
    }

    // Packed float24 vertex uniform bulk decode (lead peel, aligned 4-vector
    // NEON pages, tail peel, dirty-page detection, and edge float24 encodings)
    // plus default attribute float24 parity against scalar reference.
    {
        auto refDecodeF24Bits = [](uint32_t raw) -> uint32_t {
            const uint32_t body = raw & 0x7FFFFFU;
            const uint32_t sign = (raw & 0x800000U) << 8U;
            const uint32_t bias = body >= 0x7F0000U ? 0x40000000U : 0x20000000U;
            return body == 0U ? sign : (sign | ((body << 7U) + bias));
        };
        auto packF24Vec = [](std::array<uint32_t, 4> xyzw) -> std::array<uint32_t, 3> {
            // PICA packed float24 order: w0 = [w<<8 | z_hi8], w1 = [z_lo16<<16 | y_hi16], w2 = [y_lo8<<24 | x]
            const uint32_t x = xyzw[0] & 0xFFFFFFU;
            const uint32_t y = xyzw[1] & 0xFFFFFFU;
            const uint32_t z = xyzw[2] & 0xFFFFFFU;
            const uint32_t w = xyzw[3] & 0xFFFFFFU;
            return {
                (w << 8U) | (z >> 16U),
                ((z & 0xFFFFU) << 16U) | (y >> 8U),
                ((y & 0xFFU) << 24U) | x,
            };
        };
        auto appendCmd = [](std::vector<uint32_t>& w, uint16_t reg, uint32_t val,
                            std::span<const uint32_t> extras = {},
                            bool grouped = false) {
            const uint32_t header =
                static_cast<uint32_t>(reg) | (0xFU << 16U) |
                (static_cast<uint32_t>(extras.size()) << 20U) |
                (grouped ? (1U << 31U) : 0U);
            w.push_back(val);
            w.push_back(header);
            w.insert(w.end(), extras.begin(), extras.end());
            if ((w.size() & 1U) != 0U) w.push_back(0U);
        };

        // 15 vectors starting at index 1 -> wroteDirectFirst(1), lead peel(2,3),
        // aligned x4 pages (4..7, 8..11), tail peel(12..15).
        constexpr size_t kStartIdx = 1U;
        constexpr size_t kVecCount = 15U;
        constexpr std::array<uint32_t, 12> kEdgeVals{
            0x000000U, // +0.0
            0x800000U, // -0.0
            0x000001U, // +min subnormal
            0x800001U, // -min subnormal
            0x3F0000U, // +1.0
            0xBF0000U, // -1.0
            0x412345U, // +normal
            0xC23456U, // -normal
            0x7EFFFFU, // +max finite
            0xFEFFFFU, // -max finite
            0x7F0000U, // +Inf
            0xFF5678U, // -NaN
        };
        std::array<std::array<uint32_t, 4>, kVecCount> rawVecs{};
        std::vector<uint32_t> packedWords;
        packedWords.reserve(kVecCount * 3U);
        for (size_t v = 0; v < kVecCount; ++v) {
            for (size_t c = 0; c < 4U; ++c) {
                rawVecs[v][c] = kEdgeVals[(v * 5U + c * 3U) % kEdgeVals.size()] ^
                                ((v > 4U && (c == 1U || c == 2U)) ? (static_cast<uint32_t>(v) << 4U) : 0U);
            }
            const auto triple = packF24Vec(rawVecs[v]);
            packedWords.insert(packedWords.end(), triple.begin(), triple.end());
        }

        struct F24Sink final : Sm3dlNativeGame::Sm3dlPicaPacketSink {
            std::vector<Sm3dlNativeGame::Sm3dlPicaDrawPacket> Packets;
            bool SubmitHardwareRegisterWrite(
                const Sm3dlNativeGame::Sm3dlPicaHardwareRegisterWrite&,
                std::string*) override {
                return true;
            }
            bool SubmitDrawPacket(const Sm3dlNativeGame::Sm3dlPicaDrawPacket& p,
                                  std::string*) override {
                Packets.push_back(p);
                return true;
            }
            bool SubmitDrawPacketSource(
                const Sm3dlNativeGame::Sm3dlPicaDrawPacketSource& src,
                std::string*) override {
                Packets.emplace_back(src);
                return true;
            }
        };
        F24Sink f24Sink;
        auto f24FeStorage = std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>(&f24Sink);
        auto& f24Fe = *f24FeStorage;
        f24Fe.SetDiagnosticHistoryEnabled(false);
        f24Fe.SetInPlaceDrawPackets(true);

        std::vector<uint32_t> list;
        // First upload + draw (sets all touched pages dirty)
        appendCmd(list, 0x2C0U, static_cast<uint32_t>(kStartIdx)); // float24 mode (bit31 = 0)
        appendCmd(list, 0x2C1U, packedWords[0],
                  std::span<const uint32_t>(packedWords).subspan(1U));
        // Also test default attribute 5 with edge float24 values (grouped 0x232..0x235)
        const std::array<uint32_t, 4> attrRaw{0x800000U, 0x7F0000U, 0xBF0000U, 0x7F1234U};
        const auto attrTriple = packF24Vec(attrRaw);
        appendCmd(list, 0x232U, 5U, attrTriple, true);
        appendCmd(list, 0x22EU, 1U);

        // Second upload: identical data -> draw 1 must match draw 0 (clean pages stay clean)
        appendCmd(list, 0x2C0U, static_cast<uint32_t>(kStartIdx));
        appendCmd(list, 0x2C1U, packedWords[0],
                  std::span<const uint32_t>(packedWords).subspan(1U));
        appendCmd(list, 0x22EU, 1U);

        // Third upload: mutate only the 4th vector (index 11) of aligned page 2 (8..11)
        // on a clean page to verify DecodeAndStorePackedFloat24x4 detects single-lane diffs.
        auto mutatedRaw = rawVecs;
        mutatedRaw[10][2] = 0x408000U; // index 1 + 10 = 11 (last vector in aligned page 8..11)
        std::vector<uint32_t> mutatedWords;
        mutatedWords.reserve(kVecCount * 3U);
        for (size_t v = 0; v < kVecCount; ++v) {
            const auto triple = packF24Vec(mutatedRaw[v]);
            mutatedWords.insert(mutatedWords.end(), triple.begin(), triple.end());
        }
        appendCmd(list, 0x2C0U, static_cast<uint32_t>(kStartIdx));
        appendCmd(list, 0x2C1U, mutatedWords[0],
                  std::span<const uint32_t>(mutatedWords).subspan(1U));
        appendCmd(list, 0x22EU, 1U);

        Sm3dlNativeGame::Sm3dlGspCommandPacket cmd{};
        cmd.Control = static_cast<uint32_t>(Sm3dlNativeGame::Sm3dlGspCommandId::SubmitCommandList);
        cmd.Parameters[0] = 0x14020000U;
        cmd.Parameters[1] = static_cast<uint32_t>(list.size() * sizeof(uint32_t));
        Require(f24Fe.SubmitGspCommand(cmd, list, &error), error);
        const auto& pkts = f24Sink.Packets;
        Require(pkts.size() == 3U, "float24 test expected 3 draw packets");

        for (size_t v = 0; v < kVecCount; ++v) {
            const auto& got0 = pkts[0].VertexShader.FloatUniforms[kStartIdx + v];
            const auto& got1 = pkts[1].VertexShader.FloatUniforms[kStartIdx + v];
            const auto& got2 = pkts[2].VertexShader.FloatUniforms[kStartIdx + v];
            for (size_t c = 0; c < 4U; ++c) {
                const uint32_t exp0 = refDecodeF24Bits(rawVecs[v][c]);
                const uint32_t exp2 = refDecodeF24Bits(mutatedRaw[v][c]);
                Require(std::bit_cast<uint32_t>(got0[c]) == exp0,
                        "float24 bulk decode bit mismatch vs scalar reference");
                Require(std::bit_cast<uint32_t>(got1[c]) == exp0,
                        "float24 clean re-upload changed decoded bits");
                Require(std::bit_cast<uint32_t>(got2[c]) == exp2,
                        "float24 aligned x4 dirty-page detection missed lane mutation");
            }
        }
        for (size_t c = 0; c < 4U; ++c) {
            Require(std::bit_cast<uint32_t>(pkts[0].DefaultAttributes[5][c]) ==
                        refDecodeF24Bits(attrRaw[c]),
                    "default attribute float24 decode bit mismatch");
        }
    }

    {
        // Fast command-list handlers for vertex bool/int uniforms (0x2B0..0x2B4),
        // Fog LUT batch + unchanged MutationIdentity preservation, ProcTex LUT
        // batch, and ShouldDropDrawEarly skipping draw packet submission.
        struct FastCmdSink final : Sm3dlNativeGame::Sm3dlPicaPacketSink {
            std::vector<Sm3dlNativeGame::Sm3dlPicaDrawPacket> Packets;
            bool DropNext = false;
            size_t EarlyDropCalls = 0U;
            bool ShouldDropDrawEarly(const std::array<uint32_t, 0x300>&) noexcept override {
                if (DropNext) {
                    ++EarlyDropCalls;
                    return true;
                }
                return false;
            }
            bool SubmitHardwareRegisterWrite(
                const Sm3dlNativeGame::Sm3dlPicaHardwareRegisterWrite&,
                std::string*) override {
                return true;
            }
            bool SubmitDrawPacket(const Sm3dlNativeGame::Sm3dlPicaDrawPacket& p,
                                  std::string*) override {
                Packets.push_back(p);
                return true;
            }
            bool SubmitDrawPacketSource(
                const Sm3dlNativeGame::Sm3dlPicaDrawPacketSource& src,
                std::string*) override {
                Packets.emplace_back(src);
                return true;
            }
        };

        auto appendFastCmd = [](std::vector<uint32_t>& out, uint16_t reg, uint32_t first,
                                std::span<const uint32_t> extras = {}, bool grouped = false) {
            if ((out.size() & 1U) != 0U) out.push_back(0U);
            const uint32_t header = uint32_t{reg} | (0xFU << 16U) |
                                    (static_cast<uint32_t>(extras.size()) << 20U) |
                                    (grouped ? (1U << 31U) : 0U);
            out.push_back(first);
            out.push_back(header);
            for (uint32_t w : extras) out.push_back(w);
        };

        FastCmdSink sink;
        auto feStorage = std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>(&sink);
        auto& fe = *feStorage;
        fe.SetDiagnosticHistoryEnabled(false);
        fe.SetInPlaceDrawPackets(true);

        std::vector<uint32_t> list;
        // Grouped 0x2B0..0x2B4 (bool mask + 4 int uniforms).
        const std::array<uint32_t, 4> ints{0x04030201U, 0x14131211U, 0x24232221U, 0x34333231U};
        appendFastCmd(list, 0x2B0U, 0xA55AU, ints, true);
        // Fog LUT upload of 4 entries starting at offset 2.
        const std::array<uint32_t, 3> fogRest{0x00112233U, 0x00445566U, 0x00778899U};
        appendFastCmd(list, 0x0E6U, 2U);
        appendFastCmd(list, 0x0E8U, 0x00AABBCCU, fogRest, false);
        // ProcTex LUT upload to Color table (table 4, index 1).
        const std::array<uint32_t, 2> ptRest{0xDEADBEEFU, 0xCAFEBABEU};
        appendFastCmd(list, 0x0AFU, (4U << 8U) | 1U);
        appendFastCmd(list, 0x0B0U, 0x11223344U, ptRest, false);
        appendFastCmd(list, 0x22EU, 1U);

        // Second draw re-uploads identical Fog & ProcTex LUTs (must preserve MutationIdentity!).
        appendFastCmd(list, 0x0E6U, 2U);
        appendFastCmd(list, 0x0E8U, 0x00AABBCCU, fogRest, false);
        appendFastCmd(list, 0x0AFU, (4U << 8U) | 1U);
        appendFastCmd(list, 0x0B0U, 0x11223344U, ptRest, false);
        appendFastCmd(list, 0x22EU, 1U);

        Sm3dlNativeGame::Sm3dlGspCommandPacket cmd{};
        cmd.Control = static_cast<uint32_t>(Sm3dlNativeGame::Sm3dlGspCommandId::SubmitCommandList);
        cmd.Parameters[0] = 0x14030000U;
        cmd.Parameters[1] = static_cast<uint32_t>(list.size() * sizeof(uint32_t));
        Require(fe.SubmitGspCommand(cmd, list, &error), error);
        Require(sink.Packets.size() == 2U, "fast cmdlist test expected 2 packets");
        const auto& p0 = sink.Packets[0];
        const auto& p1 = sink.Packets[1];
        for (size_t b = 0; b < 16U; ++b) {
            Require(p0.VertexShader.BooleanUniforms[b] == ((0xA55AU & (1U << b)) != 0U),
                    "fast 0x2B0 boolean uniform mismatch");
        }
        Require(p0.VertexShader.IntegerUniforms[0] == std::array<uint8_t, 4>{1, 2, 3, 4} &&
                    p0.VertexShader.IntegerUniforms[3] == std::array<uint8_t, 4>{0x31, 0x32, 0x33, 0x34},
                "fast 0x2B1..0x2B4 integer uniform mismatch");
        Require(p0.FogLut.Values()[2] == 0x00AABBCCU && p0.FogLut.Values()[5] == 0x00778899U &&
                    p0.FogLut.MutationIdentity() == p1.FogLut.MutationIdentity(),
                "fast Fog LUT batch upload or unchanged MutationIdentity mismatch");
        Require(p0.ProcTexLuts.Color.Values()[1] == 0x11223344U &&
                    p0.ProcTexLuts.Color.Values()[3] == 0xCAFEBABEU &&
                    p0.ProcTexLuts.Color.MutationIdentity() == p1.ProcTexLuts.Color.MutationIdentity(),
                "fast ProcTex LUT batch upload or unchanged MutationIdentity mismatch");

        // Early drop must drop the draw without calling SubmitDrawPacketSource.
        sink.DropNext = true;
        std::vector<uint32_t> dropList;
        appendFastCmd(dropList, 0x22EU, 1U);
        cmd.Parameters[1] = static_cast<uint32_t>(dropList.size() * sizeof(uint32_t));
        Require(fe.SubmitGspCommand(cmd, dropList, &error), error);
        Require(sink.EarlyDropCalls == 1U && sink.Packets.size() == 2U,
                "ShouldDropDrawEarly failed to bypass draw submission");
    }

    // Verify SubmitLazyDrawPacketSource skips float-uniform page snapshots on
    // dropped draws while coalescing accumulated dirty float uniform writes
    // cleanly into the next kept draw, and supports idempotent MaterializeSource.
    {
        struct LazyDropSink final : Sm3dlNativeGame::Sm3dlPicaPacketSink {
            bool DropLazy = false;
            bool DoubleMaterialize = false;
            size_t LazyCalls = 0U;
            std::vector<Sm3dlNativeGame::Sm3dlPicaDrawPacket> Packets;

            bool SubmitHardwareRegisterWrite(const Sm3dlNativeGame::Sm3dlPicaHardwareRegisterWrite&,
                                             std::string*) override {
                return true;
            }
            bool SubmitDrawPacket(const Sm3dlNativeGame::Sm3dlPicaDrawPacket& packet,
                                  std::string*) override {
                Packets.push_back(packet);
                return true;
            }
            bool SubmitDrawPacketSource(const Sm3dlNativeGame::Sm3dlPicaDrawPacketSource& source,
                                        std::string*) override {
                Packets.emplace_back(source);
                return true;
            }
            bool SubmitLazyDrawPacketSource(const Sm3dlNativeGame::Sm3dlPicaLazyDrawSource& lazy,
                                            std::string* error) override {
                ++LazyCalls;
                Require(lazy.Registers != nullptr && lazy.PagedRegisters != nullptr &&
                            lazy.VertexShader != nullptr && lazy.VertexFloatUniforms != nullptr &&
                            lazy.DefaultAttributes != nullptr,
                        "lazy draw source pointers must be populated");
                if (DropLazy) {
                    return true;
                }
                const auto& first = lazy.MaterializeSource();
                if (DoubleMaterialize) {
                    const auto& second = lazy.MaterializeSource();
                    Require(&first == &second, "MaterializeSource must be idempotent");
                }
                return SubmitDrawPacketSource(first, error);
            }
        };

        LazyDropSink lazySink;
        Sm3dlNativeGame::Sm3dlNativePicaFrontend lazyFe(&lazySink);
        lazyFe.SetDiagnosticHistoryEnabled(false);
        lazyFe.SetInPlaceDrawPackets(true);

        const auto appendWord = [](std::vector<uint32_t>& list, uint16_t reg, uint32_t value) {
            list.push_back(value);
            list.push_back(static_cast<uint32_t>(reg) | (0xFU << 16U));
        };
        const auto appendFloatUniform = [&](std::vector<uint32_t>& list, uint32_t slot,
                                            float x, float y, float z, float w) {
            // 32-bit float uniform mode: bit 31 = 1, bits 0..7 = slot index.
            appendWord(list, 0x2C0U, 0x80000000U | (slot & 0xFFU));
            uint32_t wBits = 0U, zBits = 0U, yBits = 0U, xBits = 0U;
            std::memcpy(&wBits, &w, 4U);
            std::memcpy(&zBits, &z, 4U);
            std::memcpy(&yBits, &y, 4U);
            std::memcpy(&xBits, &x, 4U);
            // PICA float32 uniform upload order is W, Z, Y, X.
            appendWord(list, 0x2C1U, wBits);
            appendWord(list, 0x2C1U, zBits);
            appendWord(list, 0x2C1U, yBits);
            appendWord(list, 0x2C1U, xBits);
        };

        // Drop a draw after writing float uniform c0: zero vertex float page copy bytes.
        lazySink.DropLazy = true;
        lazyFe.ResetPagedStateCopyBytes();
        std::vector<uint32_t> list1;
        appendFloatUniform(list1, 0U, 1.5F, 2.5F, 3.5F, 4.5F);
        appendWord(list1, 0x22EU, 1U); // TriggerDraw
        Sm3dlNativeGame::Sm3dlGspCommandPacket cmd{};
        cmd.Control = static_cast<uint32_t>(Sm3dlNativeGame::Sm3dlGspCommandId::SubmitCommandList);
        cmd.Parameters[0] = 0x14000000U;
        cmd.Parameters[1] = static_cast<uint32_t>(list1.size() * sizeof(uint32_t));
        std::string error;
        Require(lazyFe.SubmitGspCommand(cmd, list1, &error), error);
        Require(lazySink.LazyCalls == 1U && lazySink.Packets.empty(),
                "lazy dropped draw must invoke sink without emitting a packet");
        Require(lazyFe.PagedVertexFloatCopyBytes() == 0U,
                "lazy dropped draw must copy 0 vertex float uniform page bytes");

        // Keep the next draw after writing c8; both dirty c0 (from dropped draw)
        // and c8 must be snapshotted cleanly, with idempotent MaterializeSource.
        lazySink.DropLazy = false;
        lazySink.DoubleMaterialize = true;
        std::vector<uint32_t> list2;
        appendFloatUniform(list2, 8U, -1.0F, 0.25F, 5.0F, 9.0F);
        appendWord(list2, 0x22EU, 1U);
        cmd.Parameters[1] = static_cast<uint32_t>(list2.size() * sizeof(uint32_t));
        Require(lazyFe.SubmitGspCommand(cmd, list2, &error), error);
        Require(lazySink.LazyCalls == 2U && lazySink.Packets.size() == 1U,
                "kept lazy draw must emit exactly one packet");
        Require(lazyFe.PagedVertexFloatCopyBytes() > 0U,
                "kept lazy draw must snapshot accumulated dirty float pages");
        const auto c0 = lazySink.Packets[0].VertexShader.FloatUniforms[0];
        const auto c8 = lazySink.Packets[0].VertexShader.FloatUniforms[8];
        Require(c0[0] == 1.5F && c0[1] == 2.5F && c0[2] == 3.5F && c0[3] == 4.5F,
                "accumulated dirty float uniform from dropped draw must survive into kept draw");
        Require(c8[0] == -1.0F && c8[1] == 0.25F && c8[2] == 5.0F && c8[3] == 9.0F,
                "new float uniform on kept draw mismatch");
    }

    // Parametric fragment template cache parity: cached builds must produce
    // byte-exact Source, SourceIdentity, StateKey, and Hooks across distinct
    // TEV/lighting/texture variants while sharing the immutable template string.
    {
        std::array<Sm3dlNativeGame::Sm3dlPicaParametricFragmentTemplate, 128> tmplCache{};
        const auto checkCase = [&](uint32_t reg80, uint32_t reg8f, uint32_t reg1c4,
                                   uint32_t tev0Src, uint32_t tev0Op, uint8_t tex0Type,
                                   uint8_t fragOpMode, bool tex2Uses1) {
            auto pkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>();
            pkt->Registers[0x080U] = reg80;
            pkt->Registers[0x08FU] = reg8f;
            pkt->Registers[0x0ACU] = 16U << 11U;
            pkt->Registers[0x1C4U] = reg1c4;
            pkt->Registers[0x0C0U] = tev0Src;
            pkt->Registers[0x0C2U] = tev0Op;
            pkt->Registers[0x0E0U] = 0U;
            pkt->Registers[0x104U] = 0x00000011U;
            Sm3dlNativeGame::Sm3dlPicaDecodedDrawState st{};
            st.Textures[0].Enabled = (reg80 & 1U) != 0U;
            st.Textures[0].Type = tex0Type;
            st.Textures[1].Enabled = (reg80 & 2U) != 0U;
            st.Textures[2].Enabled = (reg80 & 4U) != 0U;
            st.Texture2UsesCoordinate1 = tex2Uses1;
            st.OutputMerger.FragmentOperationMode = fragOpMode;

            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader ref{};
            std::string refErr;
            const bool refOk = Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                *pkt, st, ref, &refErr,
                Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::OfflineSource,
                Sm3dlNativeGame::Sm3dlPicaTevMode::Parametric);
            uint64_t cachedKey = 0U;
            std::shared_ptr<const std::string> cachedSrc;
            Sm3dl::Renderer::PicaShaderSourceIdentity cachedId{};
            Sm3dl::Renderer::PicaShaderHookLayout cachedHooks{};
            std::string cachedErr;
            const bool cachedOk = Sm3dlNativeGame::BuildSm3dlPicaParametricFragmentShaderCached(
                *pkt, st, tmplCache, cachedKey, cachedSrc, cachedId, cachedHooks, &cachedErr,
                Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::OfflineSource);
            Require(refOk && cachedOk, "parametric template parity build failed: " + refErr + " / " + cachedErr);
            Require(cachedKey == ref.StateKey && cachedSrc != nullptr && *cachedSrc == ref.Source &&
                        cachedId == ref.SourceIdentity &&
                        cachedHooks.SchemaVersion == ref.Hooks.SchemaVersion &&
                        cachedHooks.Semantics == ref.Hooks.Semantics &&
                        cachedHooks.SampledTextureMask == ref.Hooks.SampledTextureMask &&
                        cachedHooks.SourceSize == ref.Hooks.SourceSize &&
                        cachedHooks.Offsets == ref.Hooks.Offsets &&
                        cachedHooks.Outputs.Depth == ref.Hooks.Outputs.Depth &&
                        cachedHooks.TextureSamples == ref.Hooks.TextureSamples,
                    "parametric template build diverged from GenerateSm3dlPicaFragmentShader");
            return cachedSrc;
        };

        // Two distinct TEV materials sharing the same structural variant must
        // share the exact same std::string allocation (zero regeneration!).
        const auto sA = checkCase(0x1U, 0U, 0U, 0x00030003U, 0x00000000U, 0U, 0U, false);
        const auto sB = checkCase(0x3U, 0U, 0U, 0x00040000U, 0x00010001U, 0U, 0U, true);
        Require(sA.get() == sB.get(),
                "distinct TEV materials with same parametric structural flags must share template Source");
        // Fragment lighting with LUTs vs without LUTs, procTex on, shadow2D, shadow write.
        const auto sLitLuts = checkCase(0x1U, 1U, 0U, 0x00030001U, 0x00010001U, 0U, 0U, false);
        const auto sLitNoLuts = checkCase(0x1U, 1U, 0xFFFFFFFFU, 0x00030002U, 0x00010001U, 0U, 0U, false);
        const auto sProc = checkCase(0x401U, 0U, 0U, 0x00060006U, 0x00000000U, 0U, 0U, false);
        const auto sShadow2d = checkCase(0x1U, 0U, 0U, 0x00030003U, 0x00000000U, 2U, 0U, false);
        const auto sShadowOut = checkCase(0x1U, 0U, 0U, 0x00000000U, 0x00000000U, 0U, 3U, false);
        Require(sLitLuts.get() != sLitNoLuts.get() && sProc.get() != sA.get() &&
                    sShadow2d.get() != sA.get() && sShadowOut.get() != sA.get(),
                "distinct structural parametric variants must not alias templates");
    }

    // Reachable-only vertex shader state key: modifying unrelated words/swizzles
    // in PICA's shared 512-word program RAM must preserve StateKey, while changing
    // any reachable instruction or referenced swizzle must alter StateKey.
    {
        using Sm3dlNativeGame::ComputeSm3dlPicaVertexShaderStateKey;
        using Sm3dlNativeGame::Sm3dlPicaDrawPacket;
        auto pkt = std::make_unique<Sm3dlPicaDrawPacket>();
        pkt->VertexShader.ProgramWordCount = 32U;
        pkt->VertexShader.SwizzleWordCount = 16U;
        pkt->Registers[0x2BAU] = 4U; // mainOffset = 4
        // pc=4: MOV o0, v0 using swizzle 2 (opcode 0x13, dest=0, src1=0, desc=2)
        const uint32_t movInstr = (0x13U << 26U) | (0U << 21U) | (0U << 12U) | 2U;
        const uint32_t endInstr = (0x22U << 26U);
        pkt->VertexShader.Program[4U] = movInstr;
        pkt->VertexShader.Program[5U] = endInstr;
        pkt->VertexShader.Swizzles[2U] = 0x000001B0U;
        const uint64_t baseKey = ComputeSm3dlPicaVertexShaderStateKey(*pkt);

        // Mutate unreachable instructions and unreferenced swizzles: key must stay identical.
        pkt->VertexShader.Program[0U] = 0x12345678U;
        pkt->VertexShader.Program[12U] = 0xDEADBEEFU;
        pkt->VertexShader.Swizzles[0U] = 0x00001234U;
        pkt->VertexShader.Swizzles[9U] = 0x00005678U;
        Require(ComputeSm3dlPicaVertexShaderStateKey(*pkt) == baseKey,
                "unreachable program/swizzle slots must not invalidate vertex shader StateKey");

        // Mutate referenced swizzle: key must change.
        pkt->VertexShader.Swizzles[2U] = 0x000001B1U;
        Require(ComputeSm3dlPicaVertexShaderStateKey(*pkt) != baseKey,
                "referenced swizzle change must invalidate vertex shader StateKey");
        pkt->VertexShader.Swizzles[2U] = 0x000001B0U;
        Require(ComputeSm3dlPicaVertexShaderStateKey(*pkt) == baseKey,
                "restored swizzle must restore vertex shader StateKey");

        // Mutate reachable instruction: key must change.
        pkt->VertexShader.Program[4U] = movInstr | (1U << 12U);
        Require(ComputeSm3dlPicaVertexShaderStateKey(*pkt) != baseKey,
                "reachable instruction change must invalidate vertex shader StateKey");
    }

    // Vertex-only canonical normal quaternion math & GLSL generation tests.
    {
        // 1. Mathematical invariants: q and -q map to the exact same canonical
        // quaternion with q_canon.w > 0, and rotating (0,0,1) by q_canon
        // recovers rotate(q, (0,0,1)) to < 1e-5 without antipodal mid-triangle
        // cancellation.
        const auto rotateZ = [](const std::array<float, 4>& q) -> std::array<float, 3> {
            const float len2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
            const float inv = len2 > 1.0e-12F ? (1.0F / std::sqrt(len2)) : 1.0F;
            const float x = len2 > 1.0e-12F ? q[0] * inv : 0.0F;
            const float y = len2 > 1.0e-12F ? q[1] * inv : 0.0F;
            const float z = len2 > 1.0e-12F ? q[2] * inv : 0.0F;
            const float w = len2 > 1.0e-12F ? q[3] * inv : 1.0F;
            return {
                2.0F * (x * z + w * y),
                2.0F * (y * z - w * x),
                1.0F - 2.0F * (x * x + y * y),
            };
        };
        const auto canonicalize = [&](const std::array<float, 4>& q) -> std::array<float, 4> {
            const float len2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
            std::array<float, 4> nq = {0.0F, 0.0F, 0.0F, 1.0F};
            if (len2 > 1.0e-12F) {
                const float inv = 1.0F / std::sqrt(len2);
                nq = {q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv};
            }
            const float nx = 2.0F * (nq[0] * nq[2] + nq[3] * nq[1]);
            const float ny = 2.0F * (nq[1] * nq[2] - nq[3] * nq[0]);
            const float nzRaw = 1.0F - 2.0F * (nq[0] * nq[0] + nq[1] * nq[1]);
            const float nz = nzRaw > -0.999F ? nzRaw : -0.999F;
            const std::array<float, 4> raw = {-ny, nx, 0.0F, 1.0F + nz};
            const float rlen = std::sqrt(raw[0] * raw[0] + raw[1] * raw[1] +
                                         raw[2] * raw[2] + raw[3] * raw[3]);
            return {raw[0] / rlen, raw[1] / rlen, raw[2] / rlen, raw[3] / rlen};
        };

        const std::vector<std::array<float, 4>> sampleQuats = {
            {0.0F, 0.0F, 0.0F, 1.0F},
            {0.70710678F, 0.0F, 0.70710678F, 0.0F},       // w == 0 seam
            {0.5F, 0.5F, 0.70710678F, 1.0e-5F},           // azimuth ~90 deg, w ~= 0
            {0.5F, -0.5F, 0.70710678F, -1.0e-5F},         // opposite sign near w ~= 0
            {0.31F, -0.42F, 0.67F, 0.5276362F},           // arbitrary rotation
            {-0.63F, 0.28F, -0.51F, 0.5144900F},          // arbitrary rotation 2
            {0.18F, 0.89F, -0.22F, 0.3563706F},           // steep tilt
            {2.5F * 0.31F, -2.5F * 0.42F, 2.5F * 0.67F, 2.5F * 0.5276362F}, // non-unit
        };
        for (const auto& q : sampleQuats) {
            const std::array<float, 4> negQ = {-q[0], -q[1], -q[2], -q[3]};
            const auto qc = canonicalize(q);
            const auto qnc = canonicalize(negQ);
            Require(qc[3] > 0.0F && qnc[3] > 0.0F,
                    "canonical normal quaternion must have strictly positive w");
            const float cLen = std::sqrt(qc[0] * qc[0] + qc[1] * qc[1] +
                                         qc[2] * qc[2] + qc[3] * qc[3]);
            Require(std::fabs(cLen - 1.0F) < 1.0e-5F,
                    "canonical normal quaternion must be unit length");
            for (size_t k = 0U; k < 4U; ++k) {
                Require(std::fabs(qc[k] - qnc[k]) < 1.0e-6F,
                        "canonicalize(q) and canonicalize(-q) must match identically");
            }
            const auto nOrig = rotateZ(q);
            const auto nCanon = rotateZ(qc);
            for (size_t k = 0U; k < 3U; ++k) {
                Require(std::fabs(nOrig[k] - nCanon[k]) < 1.0e-5F,
                        "canonical normal quaternion must preserve rotated +Z normal");
            }
        }
        // Degenerate zero quaternion and back-facing n.z == -1 must stay finite.
        const auto qZero = canonicalize({0.0F, 0.0F, 0.0F, 0.0F});
        Require(qZero[3] > 0.999F && std::isfinite(qZero[0]) && std::isfinite(qZero[3]),
                "zero quaternion fallback must produce identity canonical quaternion");
        const auto qFlip = canonicalize({1.0F, 0.0F, 0.0F, 0.0F}); // n = (0, 0, -1)
        Require(qFlip[3] > 0.0F && std::isfinite(qFlip[0]) && std::isfinite(qFlip[3]),
                "n.z == -1 must remain clamped and finite");

        // Adjacent vertices across the Shepperd sign-flip seam (q1 vs -q2):
        // linear interpolation of canonicalized quaternions stays near unit length.
        const std::array<float, 4> seamA = {0.5F, 0.5F, 0.70710678F, 1.0e-4F};
        const std::array<float, 4> seamB = {-0.502F, -0.498F, -0.70710678F, 1.0e-4F};
        const auto cA = canonicalize(seamA);
        const auto cB = canonicalize(seamB);
        const std::array<float, 4> mid = {
            0.5F * (cA[0] + cB[0]), 0.5F * (cA[1] + cB[1]),
            0.5F * (cA[2] + cB[2]), 0.5F * (cA[3] + cB[3])};
        const float midLen = std::sqrt(mid[0] * mid[0] + mid[1] * mid[1] +
                                       mid[2] * mid[2] + mid[3] * mid[3]);
        Require(midLen > 0.99F,
                "midpoint of canonicalized seam-crossing quaternions must not collapse");

        // 2. GLSL generation invariants:
        //    - canonicalize=false -> exact v6 GLSL (no canonicalize_normquat)
        //    - canonicalize=true without normquat semantics -> bit-for-bit identical v6 GLSL
        //    - canonicalize=true with normquat semantics -> uniform + canonicalization block
        //    - fragment shaders remain 100% unchanged
        auto makeTestPacket = [](bool withNormquat) {
            auto pkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>();
            pkt->VertexShader.ProgramWordCount = 2U;
            pkt->VertexShader.SwizzleWordCount = 1U;
            // pc=0: MOV o0, v0; pc=1: END
            pkt->VertexShader.Program[0U] = (0x13U << 26U) | (0U << 21U) | (0U << 12U) | 0U;
            pkt->VertexShader.Program[1U] = (0x22U << 26U);
            pkt->VertexShader.Swizzles[0U] = 0x000001B0U;
            pkt->Registers[0x2BAU] = 0U;
            pkt->Registers[0x2BDU] = withNormquat ? 0x3U : 0x1U;
            pkt->Registers[0x4FU] = withNormquat ? 2U : 1U;
            pkt->Registers[0x50U] = 0x03020100U; // o0 -> position xyzw (semantics 0..3)
            pkt->Registers[0x51U] = withNormquat ? 0x07060504U : 0x1F1F1F1FU; // o1 -> normquat (4..7)
            return pkt;
        };
        auto makeTestState = [](bool withNormquat) {
            Sm3dlNativeGame::Sm3dlPicaDecodedDrawState st{};
            st.ShaderInterface.VertexMainOffset = 0U;
            st.ShaderInterface.OutputMask = withNormquat ? 0x3U : 0x1U;
            return st;
        };

        // 2a. VS WITHOUT normquat semantics: canonicalize=true MUST match v6 bit-for-bit.
        {
            const auto pkt = makeTestPacket(false);
            const auto st = makeTestState(false);
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader vsOff, vsOn;
            std::string err;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(
                        *pkt, st, vsOff, &err, false, true, true, false),
                    err);
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(
                        *pkt, st, vsOn, &err, false, true, true, true),
                    err);
            Require(vsOff.Source == vsOn.Source &&
                        vsOff.SourceIdentity == vsOn.SourceIdentity,
                    "VS without normquat semantics must emit bit-for-bit identical v6 GLSL");
            Require(vsOn.Source.find("canonicalize_normquat") == std::string::npos,
                    "VS without normquat semantics must not declare canonicalize_normquat");
            Require(vsOff.StateKey != vsOn.StateKey,
                    "StateKey must distinguish canonicalizeNormalQuaternion flag to prevent cache mixing");
            Require(Sm3dlNativeGame::BuildSm3dlPicaNonCanonicalizedVertexFallbackSource(vsOn.Source).empty(),
                    "VS without normquat semantics must produce empty OTA fallback source");
        }

        // 2b. VS WITH normquat semantics: false -> exact v6; true -> uniform + canonicalization.
        {
            const auto pkt = makeTestPacket(true);
            const auto st = makeTestState(true);
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader vsOff, vsOn;
            std::string err;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(
                        *pkt, st, vsOff, &err, false, true, true, false),
                    err);
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(
                        *pkt, st, vsOn, &err, false, true, true, true),
                    err);
            Require(vsOff.Source.find("canonicalize_normquat") == std::string::npos,
                    "canonicalize=false VS must not contain canonicalize_normquat");
            const size_t flipDecl = vsOn.Source.find("    int flip_viewport;\n");
            const size_t canonDecl = vsOn.Source.find("    int canonicalize_normquat;\n");
            const size_t iDecl = vsOn.Source.find("    uvec4 i[4];\n");
            Require(flipDecl != std::string::npos &&
                        canonDecl != std::string::npos &&
                        iDecl != std::string::npos &&
                        flipDecl < canonDecl && canonDecl < iDecl,
                    "canonicalize_normquat must appear between flip_viewport and i[4] at std140 offset 8");
            const size_t nqAssign = vsOn.Source.find("    pica_normquat = vec4(");
            const size_t canonBlock = vsOn.Source.find("    if (uniforms.canonicalize_normquat != 0) {\n");
            Require(nqAssign != std::string::npos &&
                        canonBlock != std::string::npos &&
                        nqAssign < canonBlock,
                    "canonicalization block must appear right after pica_normquat assignment");
            Require(vsOn.Source.find("pica_normquat = normalize(vec4(-pica_n.y, pica_n.x, 0.0, 1.0 + pica_nz));") !=
                        std::string::npos,
                    "canonicalization block must emit single-hemisphere normal quaternion formula");
            Require(vsOff.StateKey != vsOn.StateKey &&
                        vsOff.SourceIdentity != vsOn.SourceIdentity,
                    "canonicalized normquat VS must have distinct StateKey and SourceIdentity");
            Require(Sm3dlNativeGame::BuildSm3dlPicaNonCanonicalizedVertexFallbackSource(vsOn.Source) == vsOff.Source,
                    "canonicalized VS OTA fallback helper must recover byte-identical v6 GLSL");

            // Fragment shader remains 100% untouched (reads pica_normquat at location=5 as in v6).
            pkt->Registers[0x08FU] = 1U; // enable lighting
            pkt->Registers[0x1C2U] = 0U; // 1 light
            pkt->Registers[0x1C4U] = 0xFFFFFFFFU; // no LUTs needed
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fs;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, st, fs, &err), err);
            Require(fs.Source.find("layout(location=5) in vec4 pica_normquat;\n") != std::string::npos &&
                        fs.Source.find("canonicalize_normquat") == std::string::npos,
                    "fragment shader must remain exact v6 GLSL");
        }

        // 2c. Geometry passthrough vertex shader respects canonicalizeNormalQuaternion identically.
        {
            Sm3dlNativeGame::Sm3dlPicaGeometryPipelineConfig gsNoNq{};
            gsNoNq.GsOutputMask = 0x1U;
            gsNoNq.OutmapTotal = 1U;
            gsNoNq.OutmapRegs[0] = 0x03020100U;
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader gsOff, gsOn;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaGeometryPassthroughVertexShader(
                        gsNoNq, false, gsOff, false) &&
                        Sm3dlNativeGame::GenerateSm3dlPicaGeometryPassthroughVertexShader(
                            gsNoNq, false, gsOn, true),
                    "geometry passthrough VS generation failed");
            Require(gsOff.Source == gsOn.Source,
                    "geometry passthrough VS without normquat must emit identical v6 GLSL");

            Sm3dlNativeGame::Sm3dlPicaGeometryPipelineConfig gsWithNq = gsNoNq;
            gsWithNq.GsOutputMask = 0x3U;
            gsWithNq.OutmapTotal = 2U;
            gsWithNq.OutmapRegs[1] = 0x07060504U;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaGeometryPassthroughVertexShader(
                        gsWithNq, false, gsOff, false) &&
                        Sm3dlNativeGame::GenerateSm3dlPicaGeometryPassthroughVertexShader(
                            gsWithNq, false, gsOn, true),
                    "geometry passthrough VS with normquat generation failed");
            Require(gsOff.Source.find("canonicalize_normquat") == std::string::npos &&
                        gsOn.Source.find("    int canonicalize_normquat;\n") != std::string::npos &&
                        gsOn.Source.find("if (uniforms.canonicalize_normquat != 0)") != std::string::npos,
                    "geometry passthrough VS with normquat must honor canonicalizeNormalQuaternion");
            Require(Sm3dlNativeGame::BuildSm3dlPicaNonCanonicalizedVertexFallbackSource(gsOn.Source) == gsOff.Source,
                    "geometry passthrough VS OTA fallback helper must recover byte-identical v6 GLSL");
        }

        // 2d. ExactPicaBottomUpTexcoordV (BiasTexcoordVForTopDownFlip):
        //     adds +2^-15 (3.0517578125e-5) only to mapped V outputs so
        //     top-down floor((1.0 - v) * H) matches bottom-up H - 1 - floor(v * H)
        //     at exact texel boundaries k/H, with distinct StateKey and
        //     byte-exact OTA fallback helper.
        {
            auto pktNoTc = makeTestPacket(false);
            auto stNoTc = makeTestState(false);
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader vNoTcOff, vNoTcOn;
            std::string err;
            Sm3dlNativeGame::Sm3dlPicaVertexShaderGenOptions optOff{};
            optOff.CanonicalizeNormalQuaternion = false;
            optOff.BiasTexcoordVForTopDownFlip = false;
            Sm3dlNativeGame::Sm3dlPicaVertexShaderGenOptions optOn = optOff;
            optOn.BiasTexcoordVForTopDownFlip = true;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(*pktNoTc, stNoTc, vNoTcOff, optOff, &err) &&
                        Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(*pktNoTc, stNoTc, vNoTcOn, optOn, &err),
                    err);
            Require(vNoTcOff.Source == vNoTcOn.Source,
                    "VS without mapped texcoord V must stay byte-identical under BiasTexcoordVForTopDownFlip");
            Require(vNoTcOff.StateKey != vNoTcOn.StateKey,
                    "BiasTexcoordVForTopDownFlip must separate vertex StateKey");
            Require(Sm3dlNativeGame::BuildSm3dlPicaUnbiasedTexcoordVVertexFallbackSource(vNoTcOn.Source).empty(),
                    "VS without texcoord V bias must produce empty unbiased fallback");

            // Map texcoord0 (12, 13) and texcoord1 (14, 15) on output reg 1.
            auto pktTc = makeTestPacket(false);
            pktTc->Registers[0x4FU] = 1U; // 2 outputs (pos + tc0/tc1)
            pktTc->Registers[0x51U] = 0x0F0E0D0CU; // x=tc0.u(12), y=tc0.v(13), z=tc1.u(14), w=tc1.v(15)
            auto stTc = makeTestState(false);
            stTc.ShaderInterface.OutputMask = 0x3U;
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader vTcOff, vTcOn, vTcPosOnly;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(*pktTc, stTc, vTcOff, optOff, &err) &&
                        Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(*pktTc, stTc, vTcOn, optOn, &err),
                    err);
            Require(vTcOff.Source.find("3.0517578125e-5") == std::string::npos &&
                        vTcOn.Source.find("    pica_texcoord0.y += 3.0517578125e-5;\n") != std::string::npos &&
                        vTcOn.Source.find("    pica_texcoord1.y += 3.0517578125e-5;\n") != std::string::npos &&
                        vTcOn.Source.find("    pica_texcoord2.y += 3.0517578125e-5;\n") == std::string::npos,
                    "BiasTexcoordVForTopDownFlip must bias only mapped texcoord V channels");
            Require(Sm3dlNativeGame::BuildSm3dlPicaUnbiasedTexcoordVVertexFallbackSource(vTcOn.Source) == vTcOff.Source,
                    "unbiased texcoord V fallback helper must recover byte-identical pre-bias VS");

            auto optPosOn = optOn;
            optPosOn.PositionOnly = true;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(*pktTc, stTc, vTcPosOnly, optPosOn, &err), err);
            Require(vTcPosOnly.Source.find("3.0517578125e-5") == std::string::npos,
                    "PositionOnly VS must never emit texcoord V bias");

            // Blueprint generation preserves BiasTexcoordV.
            const auto bpBias = Sm3dlNativeGame::BuildSm3dlPicaVertexShaderBlueprint(
                *pktTc, stTc, vTcOn.StateKey, 0U, false, true);
            Require(bpBias != nullptr && bpBias->BiasTexcoordV,
                    "vertex blueprint must preserve BiasTexcoordV");
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader bpOut;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShaderFromBlueprint(
                        *bpBias, false, std::nullopt, bpOut, &err),
                    err);
            Require(bpOut.Source == vTcOn.Source,
                    "blueprint VS with BiasTexcoordV must match direct VS generation");

            // Geometry passthrough VS also honors biasTexcoordV.
            Sm3dlNativeGame::Sm3dlPicaGeometryPipelineConfig gsTc{};
            gsTc.GsOutputMask = 0x3U;
            gsTc.OutmapTotal = 2U;
            gsTc.OutmapRegs[0] = 0x03020100U;
            gsTc.OutmapRegs[1] = 0x17160D0CU; // tc0.u(12), tc0.v(13), tc2.u(22), tc2.v(23)
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader gsTcOff, gsTcOn;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaGeometryPassthroughVertexShader(
                        gsTc, false, gsTcOff, false, false) &&
                        Sm3dlNativeGame::GenerateSm3dlPicaGeometryPassthroughVertexShader(
                            gsTc, false, gsTcOn, false, true),
                    "geometry passthrough VS with biasTexcoordV generation failed");
            Require(gsTcOff.StateKey != gsTcOn.StateKey &&
                        gsTcOn.Source.find("    pica_texcoord0.y += 3.0517578125e-5;\n") != std::string::npos &&
                        gsTcOn.Source.find("    pica_texcoord1.y += 3.0517578125e-5;\n") == std::string::npos &&
                        gsTcOn.Source.find("    pica_texcoord2.y += 3.0517578125e-5;\n") != std::string::npos &&
                        Sm3dlNativeGame::BuildSm3dlPicaUnbiasedTexcoordVVertexFallbackSource(gsTcOn.Source) == gsTcOff.Source,
                    "geometry passthrough VS must bias only mapped V channels with byte-exact fallback");
        }
    }

    // 0-draw command list P3D ordering (e.g. right-eye-skipped stereo pass):
    // when the sink queues interrupts after GPU work and accepts P3D (GPU work
    // has started), 0-draw P3D MUST route through SubmitInterruptAfterGpuWork
    // instead of mPendingInterrupts so it cannot overtake queued PPF/P3D work.
    {
        struct QueuedIrqSink final : Sm3dlNativeGame::Sm3dlPicaPacketSink {
            bool Accept = false;
            std::vector<Sm3dlNativeGame::Sm3dlPicaInterruptId> Queued;
            bool SubmitHardwareRegisterWrite(
                const Sm3dlNativeGame::Sm3dlPicaHardwareRegisterWrite&,
                std::string*) override {
                return true;
            }
            bool SubmitDrawPacket(const Sm3dlNativeGame::Sm3dlPicaDrawPacket&,
                                  std::string*) override {
                return true;
            }
            bool QueuesInterruptsAfterGpuWork() const noexcept override {
                return true;
            }
            bool SubmitInterruptAfterGpuWork(
                Sm3dlNativeGame::Sm3dlPicaInterruptId interrupt,
                std::string*) override {
                if (!Accept) return false;
                Queued.push_back(interrupt);
                return true;
            }
        } sink;
        Sm3dlNativeGame::Sm3dlNativePicaFrontend orderedFe(&sink);
        const std::array<uint32_t, 4> zeroDrawIrqList{
            0x12345678U, 0x000F0020U,
            0x12345678U, 0x000F0010U};
        Sm3dlNativeGame::Sm3dlGspCommandPacket pkt{};
        pkt.Control = 1U;
        pkt.Parameters[0] = 0x14006000U;
        pkt.Parameters[1] = static_cast<uint32_t>(zeroDrawIrqList.size() * 4U);
        // Before GPU work starts (Accept=false): falls back cleanly to inline interrupts.
        Require(orderedFe.SubmitGspCommand(pkt, zeroDrawIrqList, &error), error);
        const auto preDrawIrqs = orderedFe.TakePendingInterrupts();
        Require(preDrawIrqs.size() == 1U &&
                    preDrawIrqs[0] == Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d &&
                    sink.Queued.empty(),
                "0-draw P3D before first GPU draw must fall back to inline pending interrupts");
        // After GPU work starts (Accept=true): routes through SubmitInterruptAfterGpuWork.
        sink.Accept = true;
        Require(orderedFe.SubmitGspCommand(pkt, zeroDrawIrqList, &error), error);
        const auto postDrawIrqs = orderedFe.TakePendingInterrupts();
        Require(postDrawIrqs.empty() && sink.Queued.size() == 1U &&
                    sink.Queued[0] == Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d,
                "0-draw P3D after GPU work starts must queue through SubmitInterruptAfterGpuWork, not inline");
    }

    // Fast-math Maxwell fragment shader codegen (v8):
    // - layout(early_fragment_tests) in; emitted for opaque raster-depth draws
    //   and when alpha_test is enabled with ALWAYS (folding out discard),
    //   omitted when real alpha-test discard or explicit gl_FragDepth is active.
    // - Fast-math lighting drops precise, uses branchless LUT sign-bit decode,
    //   direct Z-axis quaternion normal when bumpMode != 1, and translates to GL 4.3.
    {
        auto pkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>();
        auto luts = std::make_shared<Sm3dlNativeGame::Sm3dlPicaLightingLutState>();
        luts->ContentHash = 1ULL;
        luts->ContentHashAvailable = true;
        pkt->LightingLuts = luts;
        pkt->Registers[0x08FU] = 1U;          // enable fragment lighting
        pkt->Registers[0x1C2U] = 1U;          // 2 lights
        pkt->Registers[0x1C3U] = 0x00000100U; // light0=0, light1=1
        pkt->Registers[0x1C4U] = 0x00000000U; // enable LUTs (D0/D1)
        pkt->Registers[0x1C6U] = 0x00000000U; // bumpMode = 0
        pkt->Registers[0x1D0U] = 0x02222222U; // D0/D1 LUT signed mode
        pkt->Registers[0x0C0U] = 0x00010012U; // TEV stage 0 reads Primary + Secondary fragment lighting
        pkt->Registers[0x0C2U] = 0x00000001U; // color op = Modulate, alpha op = Replace
        for (uint16_t passBase : {uint16_t{0x0C8U}, uint16_t{0x0D0U}, uint16_t{0x0D8U},
                                  uint16_t{0x0F0U}, uint16_t{0x0F8U}}) {
            pkt->Registers[passBase] = 0x000F000FU; // stages 1..5 pass Previous through
        }
        pkt->Registers[0x104U] = 0x00000000U; // alpha test disabled
        Sm3dlNativeGame::Sm3dlPicaDecodedDrawState st{};
        st.Viewport.ZBuffering = true;
        st.Viewport.DepthRange = -1.0F;
        st.Viewport.NearPlane = 0.0F;
        std::string err;

        // Exact mode (fastMath == false): unchanged (precise present, no early_fragment_tests).
        Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsExact;
        Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, st, fsExact, &err), err);
        Require(fsExact.Source.find("layout(early_fragment_tests) in;") == std::string::npos &&
                    fsExact.Source.find("precise ") != std::string::npos,
                "exact mode fragment shader must remain unchanged");

        struct ScopedFastMathToggle {
            uint32_t PrevBits = 0U;
            ScopedFastMathToggle() {
                PrevBits = Fast::PicaAbCycle::gState.Bits.load(std::memory_order_relaxed);
                Fast::PicaAbCycle::gState.Bits.store(PrevBits ^ Fast::PicaAbCycle::kShader,
                                                     std::memory_order_relaxed);
            }
            ~ScopedFastMathToggle() {
                Fast::PicaAbCycle::gState.Bits.store(PrevBits, std::memory_order_relaxed);
            }
        } fastGuard;
        Require(Sm3dlNativeGame::TevExpressions::FragmentFastMath(),
                "ScopedFastMathToggle must enable FragmentFastMath");

        // Fast-math v9 opaque draw: early_fragment_tests on, branchless usampler2D LUT & quat normal, no precise.
        Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsFast;
        {
            Sm3dlNativeGame::TevExpressions::ScopedFragmentFastMathV10Override pinV9(false);
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, st, fsFast, &err), err);
            Require(fsFast.Source.find("layout(early_fragment_tests) in;") != std::string::npos,
                    "fast-math opaque lit fragment shader missing layout(early_fragment_tests) in;");
            Require(fsFast.Source.find("precise ") == std::string::npos,
                    "fast-math opaque lit fragment shader still contains precise");
            Require(fsFast.Source.find("uintBitsToFloat(") != std::string::npos,
                    "v9 fast-math opaque lit fragment shader missing branchless uintBitsToFloat LUT decode");
            Require(fsFast.Source.find("& 255") != std::string::npos,
                    "fast-math opaque lit fragment shader missing branchless & 255 signed LUT wrap");
            Require(fsFast.Source.find("pica_quaternion_rotate") == std::string::npos,
                    "fast-math opaque lit fragment shader without bump must not emit pica_quaternion_rotate");
            Require(fsFast.Source.find("discard;") == std::string::npos,
                    "fast-math opaque lit fragment shader must not emit discard");
        }

        // Alpha test enabled with function ALWAYS (1): folded out -> no discard, keeps early_fragment_tests.
        pkt->Registers[0x104U] = 1U | (1U << 4U) | (0x80U << 8U);
        Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsAlways;
        Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, st, fsAlways, &err), err);
        Require(fsAlways.Source.find("layout(early_fragment_tests) in;") != std::string::npos &&
                    fsAlways.Source.find("discard;") == std::string::npos,
                "fast-math fragment shader must fold trivial alpha_test=ALWAYS and keep early_fragment_tests");

        // Alpha test enabled with real compare GREATER (6):
        // - Depth-writing cutout MUST omit early_fragment_tests and emit discard.
        // - Read-only-Z/S cutout in v9 Deko3D uses fixed-function ROP alpha test:
        //   omits discard, keeps early_fragment_tests, keeps alpha TEV live, and
        //   gets a distinct StateKey so depth-writing cutouts NEVER share it!
        pkt->Registers[0x104U] = 1U | (6U << 4U) | (0x80U << 8U);
        auto depthWriteSt = st;
        depthWriteSt.OutputMerger.Depth.WriteEnabled = true;
        Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsAlphaCutDepthWrite;
        Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, depthWriteSt, fsAlphaCutDepthWrite, &err), err);
        Require(fsAlphaCutDepthWrite.Source.find("layout(early_fragment_tests) in;") == std::string::npos &&
                    fsAlphaCutDepthWrite.Source.find("discard;") != std::string::npos,
                "depth-writing alpha-tested fragment shader must omit early_fragment_tests and keep discard");

        auto readOnlyZsSt = st;
        readOnlyZsSt.OutputMerger.Depth.WriteEnabled = false;
        readOnlyZsSt.OutputMerger.Stencil.Enabled = false;
        Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsAlphaCutRop;
        Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, readOnlyZsSt, fsAlphaCutRop, &err), err);
        Require(fsAlphaCutRop.Source.find("layout(early_fragment_tests) in;") != std::string::npos &&
                    fsAlphaCutRop.Source.find("discard;") == std::string::npos &&
                    fsAlphaCutRop.Source.find("combiner_output.a") != std::string::npos &&
                    fsAlphaCutRop.StateKey != fsAlphaCutDepthWrite.StateKey,
                "v9 read-only-Z/S alpha-tested shader must use ROP early_fragment_tests without discard and distinct key");

        auto stencilWriteSt = readOnlyZsSt;
        stencilWriteSt.OutputMerger.Stencil.Enabled = true;
        stencilWriteSt.OutputMerger.Stencil.WriteMask = 0xFFU;
        stencilWriteSt.OutputMerger.Stencil.Pass = Sm3dlNativeGame::Sm3dlPicaStencilAction::Replace;
        Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsAlphaCutStencilWrite;
        Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, stencilWriteSt, fsAlphaCutStencilWrite, &err), err);
        Require(fsAlphaCutStencilWrite.Source.find("layout(early_fragment_tests) in;") == std::string::npos &&
                    fsAlphaCutStencilWrite.Source.find("discard;") != std::string::npos &&
                    fsAlphaCutStencilWrite.StateKey == fsAlphaCutDepthWrite.StateKey,
                "stencil-writing alpha-tested shader must omit early_fragment_tests and keep discard");

        // In v8 (FastMathV9=false), even read-only-Z/S cutouts still emit discard and omit early_fragment_tests.
        {
            Sm3dlNativeGame::TevExpressions::ScopedFragmentFastMathV9Override pinV8(false);
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsAlphaCutV8;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, readOnlyZsSt, fsAlphaCutV8, &err), err);
            Require(fsAlphaCutV8.Source.find("layout(early_fragment_tests) in;") == std::string::npos &&
                        fsAlphaCutV8.Source.find("discard;") != std::string::npos,
                    "v8 dialect must preserve shader discard for read-only-Z/S alpha-tested draws");
        }

        // Wave 31A: Calibrated GM20B hardware depth-bias fold is enabled by default
        // (mode=1, scale=0.5F), so small polygon-offset NearPlane draws fold to
        // raster depth + early_fragment_tests while out-of-range offsets (>1/64),
        // non-unit DepthRange, shadow, W-buf, and BeforeDepth stay explicit.
        pkt->Registers[0x104U] = 0U;
        {
            Require(Fast::Renderer3ds::PicaDepthBiasFoldEnabled() &&
                        Fast::Renderer3ds::PicaDepthBiasFoldMode() == 1U,
                    "Wave 31A: PicaDepthBiasFoldEnabled must default to true (mode 1)");

            auto polyBiasNegSt = st;
            polyBiasNegSt.Viewport.DepthRange = -1.0F;
            polyBiasNegSt.Viewport.NearPlane = -3.0517578125e-05F;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsPolyBiasNeg;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, polyBiasNegSt, fsPolyBiasNeg, &err), err);
            Require(Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(*pkt, polyBiasNegSt) &&
                        fsPolyBiasNeg.Source.find("layout(early_fragment_tests) in;") != std::string::npos &&
                        fsPolyBiasNeg.Source.find("gl_FragDepth") == std::string::npos &&
                        fsPolyBiasNeg.StateKey == fsFast.StateKey,
                    "Wave 31A: default-on polygon-offset NearPlane=-3.05e-5 with DepthRange=-1 must fold to raster depth");

            auto polyBiasBoundPosSt = st;
            polyBiasBoundPosSt.Viewport.DepthRange = -1.0F;
            polyBiasBoundPosSt.Viewport.NearPlane = Sm3dlNativeGame::kSm3dlPicaMaxFoldedDepthBiasNearPlane;
            auto polyBiasBoundNegSt = st;
            polyBiasBoundNegSt.Viewport.DepthRange = -1.0F;
            polyBiasBoundNegSt.Viewport.NearPlane = -Sm3dlNativeGame::kSm3dlPicaMaxFoldedDepthBiasNearPlane;
            Require(Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(*pkt, polyBiasBoundPosSt) &&
                        Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(*pkt, polyBiasBoundNegSt),
                    "Wave 31A: default-on polygon-offset boundary +/-kSm3dlPicaMaxFoldedDepthBiasNearPlane must fold");

            // Out-of-range explicit depth writes MUST keep gl_FragDepth and omit early_fragment_tests.
            auto explicitNegSt = st;
            explicitNegSt.Viewport.DepthRange = -1.0F;
            explicitNegSt.Viewport.NearPlane = -0.25F;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsDepthWriteNeg;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, explicitNegSt, fsDepthWriteNeg, &err), err);
            Require(fsDepthWriteNeg.Source.find("layout(early_fragment_tests) in;") == std::string::npos &&
                        fsDepthWriteNeg.Source.find("gl_FragDepth") != std::string::npos,
                    "out-of-range NearPlane=-0.25 must write gl_FragDepth and omit early_fragment_tests");

            auto explicitFarSt = st;
            explicitFarSt.Viewport.DepthRange = -1.0F;
            explicitFarSt.Viewport.NearPlane = 1.0F;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsDepthWriteFar;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, explicitFarSt, fsDepthWriteFar, &err), err);
            Require(fsDepthWriteFar.Source.find("layout(early_fragment_tests) in;") == std::string::npos &&
                        fsDepthWriteFar.Source.find("gl_FragDepth") != std::string::npos,
                    "out-of-range NearPlane=1.0 DepthRange=-1.0 (farZ=2.0) must write gl_FragDepth");

            auto nonUnitRangeNegSt = st;
            nonUnitRangeNegSt.Viewport.DepthRange = -0.5F;
            nonUnitRangeNegSt.Viewport.NearPlane = -3.0517578125e-05F;
            Require(!Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(*pkt, nonUnitRangeNegSt),
                    "negative NearPlane with DepthRange != -1.0F must NOT fold to depth bias");
        }

        // Wave 13B-2 + Wave 28D-2 + Wave 31A: Safe in-range affine viewport & polygon-offset depth folding
        // (including fogged draws; still rejected for BeforeDepth hook, W-buffer, and shadow mode).
        {
            auto foldedSt = st;
            foldedSt.Viewport.DepthRange = -0.5F;
            foldedSt.Viewport.NearPlane = 0.25F;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsFolded;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, foldedSt, fsFolded, &err), err);
            Require(fsFolded.Source.find("layout(early_fragment_tests) in;") != std::string::npos &&
                        fsFolded.Source.find("gl_FragDepth") == std::string::npos &&
                        fsFolded.StateKey == fsFast.StateKey,
                    "v9 in-range affine depth (-0.5, 0.25) must fold to viewport and share raster-depth key");

            auto revFoldedSt = st;
            revFoldedSt.Viewport.DepthRange = 1.0F;
            revFoldedSt.Viewport.NearPlane = 1.0F;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsRevFolded;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, revFoldedSt, fsRevFolded, &err), err);
            Require(fsRevFolded.Source.find("layout(early_fragment_tests) in;") != std::string::npos &&
                        fsRevFolded.Source.find("gl_FragDepth") == std::string::npos,
                    "v9 reversed-Z in-range depth (+1.0, 1.0) must fold to viewport");

            // Fogged in-range affine depth AND fogged polygon-offset depth BOTH fold cleanly:
            // PICA fog reads pica_depth = gl_FragCoord.z directly after HW viewport/depth-bias.
            auto fogPkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*pkt);
            fogPkt->Registers[0x0E0U] = 5U;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsFogInRange;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*fogPkt, foldedSt, fsFogInRange, &err), err);
            Require(fsFogInRange.Source.find("layout(early_fragment_tests) in;") != std::string::npos &&
                        fsFogInRange.Source.find("gl_FragDepth") == std::string::npos &&
                        fsFogInRange.Source.find("float pica_depth = gl_FragCoord.z;") != std::string::npos,
                    "fogged in-range affine depth must fold to viewport");

            // Default-on fogged polygon-offset draw folds cleanly to gl_FragCoord.z without gl_FragDepth.
            auto fogBiasSt = st;
            fogBiasSt.Viewport.DepthRange = -1.0F;
            fogBiasSt.Viewport.NearPlane = -3.0517578125e-05F;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsFogBias;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*fogPkt, fogBiasSt, fsFogBias, &err), err);
            Require(fsFogBias.Source.find("layout(early_fragment_tests) in;") != std::string::npos &&
                        fsFogBias.Source.find("gl_FragDepth") == std::string::npos &&
                        fsFogBias.Source.find("float pica_depth = gl_FragCoord.z;") != std::string::npos,
                    "Wave 31A: default-on fogged polygon-offset draw must use gl_FragCoord.z without gl_FragDepth");

            // BeforeDepth hook still forces explicit depth for non-default viewport/bias,
            // while default (-1.0, 0.0) always folds.
            Require(Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(
                        *fogPkt, st, Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized, true) &&
                        !Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(
                            *fogPkt, foldedSt, Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized, true) &&
                        !Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(
                            *fogPkt, fogBiasSt, Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized, true),
                    "BeforeDepth hook must prevent non-default viewport/depth-bias folding");

            // W-buffering MUST keep explicit gl_FragDepth!
            auto wBufSt = foldedSt;
            wBufSt.Viewport.ZBuffering = false;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsWBuf;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, wBufSt, fsWBuf, &err), err);
            Require(fsWBuf.Source.find("layout(early_fragment_tests) in;") == std::string::npos &&
                        fsWBuf.Source.find("gl_FragDepth") != std::string::npos,
                    "W-buffering must never fold to viewport depth");

            // Wave 31A: Verify default-on bounds AND opt-out (mode=0) fallback.
            struct ScopedDepthBiasFold {
                uint8_t Prev = 1U;
                explicit ScopedDepthBiasFold(uint8_t mode) : Prev(Fast::Renderer3ds::PicaDepthBiasFoldMode()) {
                    Fast::Renderer3ds::SetPicaDepthBiasFoldMode(mode);
                }
                ~ScopedDepthBiasFold() { Fast::Renderer3ds::SetPicaDepthBiasFoldMode(Prev); }
            };
            {
                auto biasNegSt = st;
                biasNegSt.Viewport.DepthRange = -1.0F;
                biasNegSt.Viewport.NearPlane = -3.0517578125e-05F;
                auto biasBoundPos = st;
                biasBoundPos.Viewport.DepthRange = -1.0F;
                biasBoundPos.Viewport.NearPlane = Sm3dlNativeGame::kSm3dlPicaMaxFoldedDepthBiasNearPlane;
                auto biasBoundNeg = st;
                biasBoundNeg.Viewport.DepthRange = -1.0F;
                biasBoundNeg.Viewport.NearPlane = -Sm3dlNativeGame::kSm3dlPicaMaxFoldedDepthBiasNearPlane;
                auto biasTooLarge = st;
                biasTooLarge.Viewport.DepthRange = -1.0F;
                biasTooLarge.Viewport.NearPlane = -0.02F;
                auto biasNonUnitRange = st;
                biasNonUnitRange.Viewport.DepthRange = -0.5F;
                biasNonUnitRange.Viewport.NearPlane = -3.0517578125e-05F;
                auto biasShadow = biasNegSt;
                biasShadow.OutputMerger.FragmentOperationMode = 3U;
                auto biasWBuf = biasNegSt;
                biasWBuf.Viewport.ZBuffering = false;
                Require(Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(*pkt, biasBoundPos) &&
                            Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(*pkt, biasBoundNeg) &&
                            !Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(*pkt, biasTooLarge) &&
                            !Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(*pkt, biasNonUnitRange) &&
                            !Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(*pkt, biasShadow) &&
                            !Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(*pkt, biasWBuf) &&
                            !Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(
                                *pkt, biasNegSt, Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized, true),
                        "Wave 31A: default-on depth-bias fold must honor +/-1/64 bound and reject >1/64, non-unit range, shadow, W-buf, and BeforeDepth");

                // Explicit opt-out (mode=0) restores explicit gl_FragDepth for polygon-offset draws.
                ScopedDepthBiasFold disableFold(0U);
                Require(!Fast::Renderer3ds::PicaDepthBiasFoldEnabled(),
                        "Wave 31A: SetPicaDepthBiasFoldMode(0) must disable fold");
                Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsOptOutBias;
                Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, biasNegSt, fsOptOutBias, &err), err);
                Require(!Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(*pkt, biasNegSt) &&
                            !Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(*pkt, biasBoundPos) &&
                            !Sm3dlNativeGame::Sm3dlPicaFragmentDepthCanFoldToViewport(*pkt, biasBoundNeg) &&
                            fsOptOutBias.Source.find("layout(early_fragment_tests) in;") == std::string::npos &&
                            fsOptOutBias.Source.find("gl_FragDepth") != std::string::npos &&
                            fsOptOutBias.StateKey != fsFast.StateKey,
                        "Wave 31A: opt-out mode 0 must keep explicit gl_FragDepth for polygon-offset draws");

                Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsFogOptOutBias;
                Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*fogPkt, biasNegSt, fsFogOptOutBias, &err), err);
                Require(fsFogOptOutBias.Source.find("layout(early_fragment_tests) in;") == std::string::npos &&
                            fsFogOptOutBias.Source.find("gl_FragDepth =") != std::string::npos,
                        "Wave 31A: opt-out mode 0 must keep explicit gl_FragDepth for fogged polygon-offset draws");
            }
            Require(Fast::Renderer3ds::PicaDepthBiasFoldEnabled() &&
                        Fast::Renderer3ds::PicaDepthBiasFoldMode() == 1U,
                    "Wave 31A: ScopedDepthBiasFold must restore default on (mode 1) state");
        }

        // Wave 31A: DescribeSm3dlTextureTranslations must NOT abort unit 1/2
        // periodic 2D UV unwrap when unit 0 is a non-2D sampler (cube/shadow/projection).
        {
            const Sm3dlNativeGame::Sm3dlCmbTextureCoordinates allProven{true, true, true};
            std::array<std::array<float, 4>, 96> prevFloats{};
            std::array<std::array<float, 4>, 96> currFloats{};
            for (auto* fl : {&prevFloats, &currFloats}) {
                (*fl)[89] = {0.0F, 1.0F, 2.0F, 0.0F}; // selectors 0,1,2; model mode=0
                (*fl)[91] = {1.0F, 1.0F, 1.0F, 1.0F}; // input scales
                (*fl)[92] = {0.0F, 0.0F, 0.0F, 0.0F}; // UV resolver mode (not 3 or 4)
                (*fl)[93] = {0.0F, 1.0F, 2.0F, 3.0F};
                (*fl)[95] = {3.0F, 4.0F, 0.0F, 0.0F};
                (*fl)[10] = {1.0F, 0.0F, 0.0F, 0.90F};
                (*fl)[11] = {0.0F, 1.0F, 0.0F, 0.10F};
                (*fl)[14] = {1.0F, 0.0F, 0.0F, 0.95F};
                (*fl)[15] = {0.0F, 1.0F, 0.0F, 0.25F};
                (*fl)[17] = {1.0F, 0.0F, 0.0F, 1.90F};
                (*fl)[18] = {0.0F, 1.0F, 0.0F, 0.50F};
            }
            // Wrap across period boundary on unit 1 S (row 14: 0.95 -> 0.05, Repeat period 1.0)
            // and unit 2 S (row 17: 1.90 -> 0.10, MirroredRepeat period 2.0).
            currFloats[10][3] = 0.05F;
            currFloats[14][3] = 0.05F;
            currFloats[17][3] = 0.10F;
            const uint32_t booleans = (1U << 1U) | (1U << 6U) | (1U << 7U) | (1U << 8U);

            Sm3dlNativeGame::Sm3dlPicaDecodedDrawState non2dState{};
            non2dState.ShaderInterface.GeometryShaderEnabled = false;
            non2dState.Texture2UsesCoordinate1 = false;
            non2dState.Textures[0].Enabled = true;
            non2dState.Textures[0].Type = 1U; // Cube (non-2D)
            non2dState.Textures[0].WrapS = 2U;
            non2dState.Textures[0].WrapT = 2U;
            non2dState.Textures[1].Enabled = true;
            non2dState.Textures[1].Type = 0U; // 2D
            non2dState.Textures[1].WrapS = 2U; // Repeat
            non2dState.Textures[1].WrapT = 2U;
            non2dState.Textures[2].Enabled = true;
            non2dState.Textures[2].Type = 0U; // 2D
            non2dState.Textures[2].WrapS = 3U; // MirroredRepeat
            non2dState.Textures[2].WrapT = 2U;

            for (uint8_t non2dType : {uint8_t{1U}, uint8_t{2U}, uint8_t{3U}}) {
                non2dState.Textures[0].Type = non2dType;
                const auto prevDesc = Sm3dlNativeGame::DescribeSm3dlTextureTranslations(
                    allProven, prevFloats, booleans, non2dState, 0U);
                const auto currDesc = Sm3dlNativeGame::DescribeSm3dlTextureTranslations(
                    allProven, currFloats, booleans, non2dState, 0U);
                Require(!prevDesc[0].Available() && !prevDesc[1].Available() &&
                            prevDesc[2].Available() && prevDesc[2].UniformRow == 14U &&
                            prevDesc[2].Wrap == Fast::Renderer3ds::PicaTextureWrap::Repeat &&
                            prevDesc[3].Available() && prevDesc[3].UniformRow == 15U &&
                            prevDesc[4].Available() && prevDesc[4].UniformRow == 17U &&
                            prevDesc[4].Wrap == Fast::Renderer3ds::PicaTextureWrap::MirroredRepeat &&
                            prevDesc[5].Available() && prevDesc[5].UniformRow == 18U,
                        "Wave 31A: non-2D sampler on unit 0 must skip only unit 0 and keep units 1 and 2 periodic");

                auto outFloats = prevFloats;
                for (size_t r = 0; r < 96U; ++r) {
                    for (size_t c = 0; c < 4U; ++c) {
                        outFloats[r][c] = 0.5F * (prevFloats[r][c] + currFloats[r][c]);
                    }
                }
                Fast::Renderer3ds::InterpolatePicaTextureTranslations(
                    prevFloats, currFloats, prevDesc, currDesc, 0.5F, outFloats);
                // Unit 0 (row 10) must remain naive linear average (0.475);
                // Unit 1 (row 14) must unwrap 0.95 -> 1.05 midpoint = 1.00;
                // Unit 2 (row 17) must unwrap 1.90 -> 2.10 midpoint = 2.00.
                Require(std::fabs(outFloats[10][3] - 0.475F) < 1e-4F &&
                            std::fabs(outFloats[14][3] - 1.00F) < 1e-4F &&
                            std::fabs(outFloats[17][3] - 2.00F) < 1e-4F,
                        "Wave 31A: units 1 and 2 must unwrap periodic scrolls while non-2D unit 0 stays untouched");
            }

            // Shared coordinate 1 guard: if unit 1 is non-2D and unit 2 shares coordinate 1,
            // neither unit 1 nor unit 2 may unwrap coordinate 1 (do not hide an aliased consumer).
            auto aliasState = non2dState;
            aliasState.Textures[0].Type = 0U;
            aliasState.Textures[1].Type = 1U;
            aliasState.Textures[2].Type = 0U;
            aliasState.Texture2UsesCoordinate1 = true;
            const auto aliasDesc = Sm3dlNativeGame::DescribeSm3dlTextureTranslations(
                allProven, prevFloats, booleans, aliasState, 0U);
            Require(aliasDesc[0].Available() && aliasDesc[1].Available() &&
                        !aliasDesc[2].Available() && !aliasDesc[3].Available() &&
                        !aliasDesc[4].Available() && !aliasDesc[5].Available(),
                    "Wave 31A: non-2D unit 1 aliased by Texture2UsesCoordinate1 must suppress coordinate 1 on both units");
        }

        // Wave 13B-2: Split diffuse / specular / Fresnel lighting liveness.
        {
            auto diffOnlyPkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*pkt);
            // Enable D0, D1, Fresnel, RR, RG, RB and geo0/geo1 in lighting regs,
            // but TEV stage 0 reads ONLY primary_fragment_color.rgb (src=1, color op=Replace)
            // and alpha reads vertex primary_color.a (src=0).
            diffOnlyPkt->Registers[0x1C3U] = (3U << 2U) | (6U << 4U); // envCfg=6 (D0/D1/FR/RR/RG/RB) + Fresnel primary+secondary alpha
            diffOnlyPkt->Registers[0x1C4U] = 0xFF00FFFFU; // D0/D1/Fresnel/RR/RG/RB enabled; spot/dist/shadow disabled
            diffOnlyPkt->Registers[0x149U] = 1U | 4U | 8U; // directional + geo0 + geo1
            diffOnlyPkt->Registers[0x0C0U] = 0x00000001U; // color src0=1 (primary frag), alpha src0=0 (vertex)
            diffOnlyPkt->Registers[0x0C2U] = 0x00000000U; // color Replace, alpha Replace
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsDiffOnly;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*diffOnlyPkt, st, fsDiffOnly, &err), err);
            Require(fsDiffOnly.Source.find("pica_normalized_view") == std::string::npos &&
                        fsDiffOnly.Source.find("vec3 h =") == std::string::npos &&
                        fsDiffOnly.Source.find("pica_specular_sum") == std::string::npos &&
                        fsDiffOnly.Source.find("pica_lighting_lut") == std::string::npos &&
                        fsDiffOnly.Source.find("pica_diffuse_sum") != std::string::npos,
                    "v9 diffuse-only lit draw must skip view vector, half-vector, specular LUTs, and Fresnel");

            // Specular-only lit draw: skips diffuse, keeps view/half-vector and binding=13
            // (usampler2D in v9, sampler2D RG16F in v10).
            auto specOnlyPkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*diffOnlyPkt);
            specOnlyPkt->Registers[0x0C0U] = 0x00000002U; // color src0=2 (secondary frag), alpha src0=0
            {
                Sm3dlNativeGame::TevExpressions::ScopedFragmentFastMathV10Override pinV9(false);
                Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsSpecOnlyV9;
                Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*specOnlyPkt, st, fsSpecOnlyV9, &err), err);
                Require(fsSpecOnlyV9.Source.find("pica_diffuse_sum") == std::string::npos &&
                            fsSpecOnlyV9.Source.find("vec3 diffuse =") == std::string::npos &&
                            fsSpecOnlyV9.Source.find("pica_normalized_view") != std::string::npos &&
                            fsSpecOnlyV9.Source.find("pica_specular_sum") != std::string::npos &&
                            fsSpecOnlyV9.Source.find("layout(set=0,binding=13) uniform usampler2D pica_lighting_lut;") != std::string::npos,
                        "v9 specular-only lit draw must skip diffuse while keeping specular LUTs and usampler2D binding=13");
            }
            {
                Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsSpecOnlyV10;
                Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*specOnlyPkt, st, fsSpecOnlyV10, &err), err);
                Require(fsSpecOnlyV10.Source.find("pica_diffuse_sum") == std::string::npos &&
                            fsSpecOnlyV10.Source.find("vec3 diffuse =") == std::string::npos &&
                            fsSpecOnlyV10.Source.find("pica_normalized_view") != std::string::npos &&
                            fsSpecOnlyV10.Source.find("pica_specular_sum") != std::string::npos &&
                            fsSpecOnlyV10.Source.find("layout(set=0,binding=13) uniform sampler2D pica_lighting_lut;") != std::string::npos &&
                            fsSpecOnlyV10.Source.find("usampler2D pica_lighting_lut") == std::string::npos,
                        "v10 specular-only lit draw must skip diffuse while using RG16F sampler2D binding=13");
            }

            // Fresnel-only lit draw (alpha reads primary_fragment_color.a, Fresnel input = NV):
            // skips diffuse RGB, specular RGB, and light vector l!
            auto fresnelOnlyPkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*diffOnlyPkt);
            fresnelOnlyPkt->Registers[0x0C0U] = 0x00010000U; // color src0=0 (vertex), alpha src0=1 (primary frag)
            fresnelOnlyPkt->Registers[0x1D1U] = 2U << 12U;   // Fresnel (slot 3) input = NV (2)
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsFresnelOnly;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*fresnelOnlyPkt, st, fsFresnelOnly, &err), err);
            Require(fsFresnelOnly.Source.find("pica_specular_sum") == std::string::npos &&
                        fsFresnelOnly.Source.find("vec3 diffuse =") == std::string::npos &&
                        fsFresnelOnly.Source.find("vec3 l =") == std::string::npos &&
                        fsFresnelOnly.Source.find("pica_lut_nv") != std::string::npos &&
                        fsFresnelOnly.Source.find("pica_lighting_lut") != std::string::npos,
                    "v9 Fresnel-NV-only lit draw must skip diffuse/specular/light-dir and keep Fresnel LUT");

            // v8 dialect preserves full diffuse+specular for diffuse-only draw (pack compatibility).
            Sm3dlNativeGame::TevExpressions::ScopedFragmentFastMathV9Override pinV8(false);
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsDiffV8;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*diffOnlyPkt, st, fsDiffV8, &err), err);
            Require(fsDiffV8.Source.find("pica_specular_sum") != std::string::npos &&
                        fsDiffV8.Source.find("pica_normalized_view") != std::string::npos,
                    "v8 dialect must keep full lighting codegen for existing v8 shader pack compatibility");
        }

        // Wave 13B-2: Dead opaque alpha TEV elimination.
        {
            auto opaquePkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*pkt);
            opaquePkt->Registers[0x08FU] = 0U; // unlit
            opaquePkt->Registers[0x0C0U] = 0x00000000U; // primary vertex color rgb + a
            opaquePkt->Registers[0x0C2U] = 0x00000000U;
            auto rgbaSt = st;
            rgbaSt.OutputMerger.ColorWriteMask = 0x0FU;
            rgbaSt.Framebuffer.ColorFormat = 0U; // RGBA8
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsRgba;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*opaquePkt, rgbaSt, fsRgba, &err), err);
            Require(fsRgba.Source.find("alpha_output_0") != std::string::npos &&
                        fsRgba.Source.find("pica_color = vec4(combiner_output.rgb, combiner_output.a);") != std::string::npos,
                    "RGBA8 with ColorWriteMask=0xF must keep alpha TEV");

            auto rgbMaskSt = rgbaSt;
            rgbMaskSt.OutputMerger.ColorWriteMask = 0x07U; // RGB-only mask
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsRgbMask;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*opaquePkt, rgbMaskSt, fsRgbMask, &err), err);
            Require(fsRgbMask.Source.find("alpha_output_0") == std::string::npos &&
                        fsRgbMask.Source.find("pica_color = vec4(combiner_output.rgb, 1.0);") != std::string::npos &&
                        fsRgbMask.StateKey != fsRgba.StateKey,
                    "v9 opaque RGB-only draw (ColorWriteMask=0x7) must eliminate dead alpha TEV and distinct StateKey");

            auto rgb8FbSt = rgbaSt;
            rgb8FbSt.Framebuffer.ColorFormat = 1U; // RGB8 (no alpha channel)
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsRgb8;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*opaquePkt, rgb8FbSt, fsRgb8, &err), err);
            Require(fsRgb8.Source.find("alpha_output_0") == std::string::npos &&
                        fsRgb8.StateKey == fsRgbMask.StateKey,
                    "v9 opaque RGB8 framebuffer draw must eliminate dead alpha TEV and share dead-alpha key");

            auto srcAlphaBlendSt = rgbMaskSt;
            srcAlphaBlendSt.OutputMerger.Blend.Enabled = true;
            srcAlphaBlendSt.OutputMerger.Blend.SourceColor = Sm3dlNativeGame::Sm3dlPicaBlendFactor::SourceAlpha;
            srcAlphaBlendSt.OutputMerger.Blend.DestinationColor = Sm3dlNativeGame::Sm3dlPicaBlendFactor::OneMinusSourceAlpha;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsBlendAlpha;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*opaquePkt, srcAlphaBlendSt, fsBlendAlpha, &err), err);
            Require(fsBlendAlpha.Source.find("alpha_output_0") != std::string::npos &&
                        fsBlendAlpha.StateKey == fsRgba.StateKey,
                    "SrcAlpha blend must keep alpha TEV live even when ColorWriteMask=0x7");

            auto rgba5551St = rgbaSt;
            rgba5551St.Framebuffer.ColorFormat = 2U; // RGBA5551 carries alpha!
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsRgba5551;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*opaquePkt, rgba5551St, fsRgba5551, &err), err);
            Require(fsRgba5551.Source.find("alpha_output_0") != std::string::npos,
                    "RGBA5551 (ColorFormat=2) carries alpha and must keep alpha TEV live");
        }

        // Legacy v2..v7 fast-math dialect (FragmentFastMathV8 == false): matches
        // pre-v8 deko3d-fast.pack keys bit-for-bit (uses fast texture() sampling
        // and no-op byteround3, keeps precise + legacy byteround1 + no early_fragment_tests).
        {
            Sm3dlNativeGame::TevExpressions::ScopedFragmentFastMathV8Override legacyV7(false);
            Require(Sm3dlNativeGame::TevExpressions::FragmentFastMath() &&
                        !Sm3dlNativeGame::TevExpressions::FragmentFastMathV8(),
                    "ScopedFragmentFastMathV8Override(false) must keep fastMath on while disabling v8 dialect");
            pkt->Registers[0x104U] = 1U | (1U << 4U) | (0x80U << 8U); // alpha_test=ALWAYS
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsLegacyV7;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, st, fsLegacyV7, &err), err);
            Require(fsLegacyV7.Source.find("layout(early_fragment_tests) in;") == std::string::npos &&
                        fsLegacyV7.Source.find("precise ") != std::string::npos &&
                        fsLegacyV7.Source.find("return floor(biased)/255.0;") != std::string::npos &&
                        fsLegacyV7.Source.find("vec3 byteround3(vec3 value) { return value; }") != std::string::npos &&
                        fsLegacyV7.Source.find("return texture(pica_texture0, coord") != std::string::npos &&
                        fsLegacyV7.Source.find("uintBitsToFloat(") == std::string::npos,
                    "legacy v2..v7 fast-math dialect must preserve pre-v8 GLSL text for 100% pack compatibility");

            // Parametric uber shaders stay bit-identical between v7 and v8 fast-math.
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader uberV7;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *pkt, st, uberV7, &err, Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Parametric),
                    err);
            Sm3dlNativeGame::TevExpressions::ScopedFragmentFastMathV8Override v8Mode(true);
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader uberV8;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *pkt, st, uberV8, &err, Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Parametric),
                    err);
            Require(uberV7.Source == uberV8.Source,
                    "parametric uber shaders must remain bit-identical across v7 and v8 fast-math dialects");
        }

        // Wave 23 Pillar 2 (v10): pre-decoded RG16F combined lighting+fog LUT,
        // compact fragment UBO (-1,024 B without fog_lut[64]), and CPU-normalized
        // directional lights (only when Directional && !DistanceAttenuationEnabled).
        {
            // (a) Lit + fogged v10 shader: single sampler2D binding=13 declaration,
            //     RG16F texelFetch for both lighting LUT and fog row 24, no fog_lut[64],
            //     no uintBitsToFloat, and clean GLSL 4.30 translation.
            auto v10Pkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*pkt);
            v10Pkt->Registers[0x0E0U] = 5U;          // fog enabled
            v10Pkt->Registers[0x104U] = 0U;          // no alpha test
            v10Pkt->Registers[0x1D9U] = 0x00000010U; // permutation: slot0=light0, slot1=light1
            v10Pkt->Registers[0x1C4U] = 0xFF00FFFFU; // D0/D1 LUTs enabled; shadow/spot/distAtten disabled
            v10Pkt->Registers[0x149U] = 1U;          // light 0: directional, no distAtten
            v10Pkt->Registers[0x159U] = 0U;          // light 1: point light (not directional)
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsV10;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *v10Pkt, st, fsV10, &err, Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10),
                    err);
            constexpr std::string_view kFloatLutDecl =
                "layout(set=0,binding=13) uniform sampler2D pica_lighting_lut;";
            const size_t lutDeclPos = fsV10.Source.find(kFloatLutDecl);
            Require(lutDeclPos != std::string::npos &&
                        fsV10.Source.find("pica_lighting_lut;", lutDeclPos + kFloatLutDecl.size()) ==
                            std::string::npos,
                    "v10 lit+fogged shader must declare sampler2D pica_lighting_lut exactly once");
            Require(fsV10.Source.find("usampler2D pica_lighting_lut") == std::string::npos &&
                        fsV10.Source.find("uintBitsToFloat(") == std::string::npos &&
                        fsV10.Source.find("vec4 fog_lut[64];") == std::string::npos &&
                        fsV10.Source.find("fragment_uniforms.fog_lut[") == std::string::npos &&
                        fsV10.Source.find("texelFetch(pica_lighting_lut, ivec2(entry_index, table_index), 0).rg;") !=
                            std::string::npos &&
                        fsV10.Source.find("fma(entry.g, delta, entry.r)") != std::string::npos &&
                        fsV10.Source.find("texelFetch(pica_lighting_lut, ivec2(fog_entry_index, 24), 0).rg;") !=
                            std::string::npos &&
                        fsV10.Source.find("clamp(fma(fog_entry.y, fog_index - fog_i, fog_entry.x), 0.0, 1.0)") !=
                            std::string::npos,
                    "v10 lit+fogged shader must use compact UBO and RG16F lighting+fog texelFetch");
            // Light 0 (directional, no distAtten) skips pica_lighting_normalize(l);
            // Light 1 (point light) keeps + pica_view and pica_lighting_normalize(l).
            const size_t l0Pos = fsV10.Source.find("vec3 l = fragment_uniforms.lighting_position[0].xyz;");
            const size_t l1Pos = fsV10.Source.find("vec3 l = fragment_uniforms.lighting_position[1].xyz + pica_view;");
            Require(l0Pos != std::string::npos && l1Pos != std::string::npos && l0Pos < l1Pos,
                    "v10 shader must emit directional light 0 and point light 1");
            const std::string_view l0Block(fsV10.Source.data() + l0Pos, l1Pos - l0Pos);
            Require(l0Block.find("l = pica_lighting_normalize(l);") == std::string_view::npos,
                    "v10 directional light without distAtten must omit GPU normalize(l)");
            const std::string_view l1Tail(fsV10.Source.data() + l1Pos);
            Require(l1Tail.find("l = pica_lighting_normalize(l);") != std::string_view::npos,
                    "v10 point light must keep GPU normalize(l)");

            // (b) Directional light WITH distance attenuation MUST keep GPU length(l) and normalize(l)!
            auto dirDistPkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*v10Pkt);
            dirDistPkt->Registers[0x1C2U] = 0U;          // 1 light (light 0)
            dirDistPkt->Registers[0x149U] = 1U;          // directional
            dirDistPkt->Registers[0x1C4U] = 0xFE00FFFFU; // bit 24 clear -> light 0 distAtten enabled!
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsDirDist;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *dirDistPkt, st, fsDirDist, &err, Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10),
                    err);
            Require(fsDirDist.Source.find("float distance_to_light = length(l);") != std::string::npos &&
                        fsDirDist.Source.find("l = pica_lighting_normalize(l);") != std::string::npos,
                    "v10 directional light with distance attenuation must keep length(l) and normalize(l)");

            // (c) Unlit + fogged v10 shader: still emits sampler2D binding=13 for fog row 24!
            auto unlitFogPkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*v10Pkt);
            unlitFogPkt->Registers[0x08FU] = 0U;
            unlitFogPkt->Registers[0x0C0U] = 0x00000000U;
            unlitFogPkt->Registers[0x0C2U] = 0x00000000U;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsUnlitFog;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *unlitFogPkt, st, fsUnlitFog, &err, Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10),
                    err);
            Require(fsUnlitFog.Source.find("layout(set=0,binding=13) uniform sampler2D pica_lighting_lut;") !=
                            std::string::npos &&
                        fsUnlitFog.Source.find("texelFetch(pica_lighting_lut, ivec2(fog_entry_index, 24), 0).rg;") !=
                            std::string::npos &&
                        fsUnlitFog.Source.find("vec4 fog_lut[64];") == std::string::npos,
                    "v10 unlit+fogged shader must declare sampler2D binding=13 and sample row 24");

            // (d) Unlit + unfogged v10 shader: omits fog_lut[64] and does not declare pica_lighting_lut.
            auto unlitPlainPkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*unlitFogPkt);
            unlitPlainPkt->Registers[0x0E0U] = 0U;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsUnlitPlain;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *unlitPlainPkt, st, fsUnlitPlain, &err,
                        Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10),
                    err);
            Require(fsUnlitPlain.Source.find("vec4 fog_lut[64];") == std::string::npos &&
                        fsUnlitPlain.Source.find("pica_lighting_lut") == std::string::npos,
                    "v10 unlit+unfogged shader must omit fog_lut[64] and pica_lighting_lut");

            // (e) Exact, v9, non-Deko3D (GL/VK), and Parametric uber paths MUST keep
            //     legacy usampler2D + fog_lut[64] + GPU normalize(l).
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsExactFog;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *v10Pkt, st, fsExactFog, &err, Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceExact),
                    err);
            Require(fsExactFog.Source.find("usampler2D pica_lighting_lut;") != std::string::npos &&
                        fsExactFog.Source.find("vec4 fog_lut[64];") != std::string::npos &&
                        fsExactFog.Source.find("fragment_uniforms.fog_lut[") != std::string::npos &&
                        fsExactFog.Source.find("l = pica_lighting_normalize(l);") != std::string::npos,
                    "Exact mode must keep usampler2D, fog_lut[64], and GPU normalize");

            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsUberV10;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *v10Pkt, st, fsUberV10, &err, Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Parametric,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10),
                    err);
            Require(fsUberV10.Source.find("usampler2D pica_lighting_lut;") != std::string::npos &&
                        fsUberV10.Source.find("vec4 fog_lut[64];") != std::string::npos,
                    "Parametric uber must remain on usampler2D and full UBO even under ForceFastV10");

            {
                Sm3dlNativeGame::TevExpressions::SetFragmentDeko3dHwFeaturesEnabled(false);
                Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsNonDeko;
                Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*v10Pkt, st, fsNonDeko, &err), err);
                Sm3dlNativeGame::TevExpressions::ResetFragmentDeko3dHwFeaturesOverride();
                Require(fsNonDeko.Source.find("usampler2D pica_lighting_lut;") != std::string::npos &&
                            fsNonDeko.Source.find("vec4 fog_lut[64];") != std::string::npos,
                        "non-Deko3D (OpenGL/Vulkan) backend must stay on usampler2D and legacy UBO");
            }

            // (f) CPU directional light normalization + zero-length / distAtten / point safety.
            Fast::Sm3dl::PicaFragmentLightingState litState{};
            litState.Enabled = true;
            litState.ActiveLightCount = 5U;
            // Light 0: directional, no distAtten -> normalized (3, 4, 0) -> (0.6, 0.8, 0.0)
            litState.Lights[0].Directional = true;
            litState.Lights[0].DistanceAttenuationEnabled = false;
            litState.Lights[0].Position = {3.0F, 4.0F, 0.0F};
            // Light 1: directional, no distAtten, zero-length -> safe (0, 0, 0) with no NaN/Inf
            litState.Lights[1].Directional = true;
            litState.Lights[1].DistanceAttenuationEnabled = false;
            litState.Lights[1].Position = {0.0F, 0.0F, 0.0F};
            // Light 2: directional, WITH distAtten -> preserved unnormalized (3, 4, 0)
            litState.Lights[2].Directional = true;
            litState.Lights[2].DistanceAttenuationEnabled = true;
            litState.Lights[2].Position = {3.0F, 4.0F, 0.0F};
            // Light 3: point light -> preserved unnormalized (3, 4, 0)
            litState.Lights[3].Directional = false;
            litState.Lights[3].DistanceAttenuationEnabled = false;
            litState.Lights[3].Position = {3.0F, 4.0F, 0.0F};
            // Light 4: directional with -0.0f component -> no negative zero emitted
            litState.Lights[4].Directional = true;
            litState.Lights[4].DistanceAttenuationEnabled = false;
            litState.Lights[4].Position = {-0.0F, 2.0F, 0.0F};

            Sm3dlNativeGame::Sm3dlPicaFragmentLightingUniformState packedLit{};
            Sm3dlNativeGame::PopulateSm3dlPicaFragmentLightingUniformState(litState, packedLit);
            Require(std::abs(packedLit.Position[0][0] - 0.6F) < 1.0e-6F &&
                        std::abs(packedLit.Position[0][1] - 0.8F) < 1.0e-6F &&
                        packedLit.Position[0][2] == 0.0F && packedLit.Position[0][3] == 0.0F,
                    "CPU directional light normalization must normalize (3,4,0) to (0.6,0.8,0)");
            Require(packedLit.Position[1][0] == 0.0F && packedLit.Position[1][1] == 0.0F &&
                        packedLit.Position[1][2] == 0.0F && packedLit.Position[1][3] == 0.0F &&
                        std::isfinite(packedLit.Position[1][0]),
                    "zero-length directional light must normalize safely to (0,0,0) with no NaN/Inf");
            Require(packedLit.Position[2][0] == 3.0F && packedLit.Position[2][1] == 4.0F &&
                        packedLit.Position[2][2] == 0.0F,
                    "directional light with distance attenuation must NOT be normalized on CPU");
            Require(packedLit.Position[3][0] == 3.0F && packedLit.Position[3][1] == 4.0F &&
                        packedLit.Position[3][2] == 0.0F,
                    "point light position must NOT be normalized on CPU");
            uint32_t negZeroCheckBits = 0U;
            std::memcpy(&negZeroCheckBits, &packedLit.Position[4][0], sizeof(negZeroCheckBits));
            Require(negZeroCheckBits == 0U && std::abs(packedLit.Position[4][1] - 1.0F) < 1.0e-6F,
                    "CPU normalized directional light must scrub -0.0f components");
        }

        // Wave 28D-2: Pre-lighting early alpha-kill (hoisted discard) for depth-writing
        // lit cutouts under v10 Deko3D, with strict derivative and TEV-dependency safety.
        {
            auto makeLitCutout = [&]() {
                auto cutoutPkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*pkt);
                cutoutPkt->Registers[0x080U] = 1U;          // tex0 enabled
                cutoutPkt->Registers[0x08FU] = 1U;          // fragment lighting enabled
                cutoutPkt->Registers[0x0E0U] = 5U;          // fog enabled
                cutoutPkt->Registers[0x104U] = 1U | (6U << 4U) | (0x80U << 8U); // alpha > 128
                cutoutPkt->Registers[0x1C2U] = 1U;          // 2 lights
                cutoutPkt->Registers[0x1D9U] = 0x00000010U; // light0, light1
                cutoutPkt->Registers[0x1C4U] = 0xFF00FFFFU; // D0/D1 LUTs enabled
                cutoutPkt->Registers[0x149U] = 1U;
                cutoutPkt->Registers[0x159U] = 1U;
                // Stage 0: RGB = tex0(3) * FragmentPrimary(1), Alpha = tex0(3) * VertexPrimary(0)
                cutoutPkt->Registers[0x0C0U] = 0x00030013U;
                cutoutPkt->Registers[0x0C1U] = 0x00000000U;
                cutoutPkt->Registers[0x0C2U] = 0x00010001U; // Modulate RGB, Modulate Alpha
                // Stage 1: RGB = Previous(F) + FragmentSecondary(2), Alpha = Previous(F) passthrough
                cutoutPkt->Registers[0x0C8U] = 0x000F002FU;
                cutoutPkt->Registers[0x0C9U] = 0x00000000U;
                cutoutPkt->Registers[0x0CAU] = 0x00000002U; // Add RGB, Replace Alpha
                for (uint16_t passBase : {uint16_t{0x0D0U}, uint16_t{0x0D8U},
                                          uint16_t{0x0F0U}, uint16_t{0x0F8U}}) {
                    cutoutPkt->Registers[passBase] = 0x000F000FU;
                    cutoutPkt->Registers[passBase + 1U] = 0U;
                    cutoutPkt->Registers[passBase + 2U] = 0U;
                }
                return cutoutPkt;
            };
            auto cutoutSt = st;
            cutoutSt.Textures[0].Enabled = true;
            cutoutSt.Textures[0].Type = 0U;
            cutoutSt.OutputMerger.Depth.WriteEnabled = true;

            // (a) Standard lit cutout under ForceFastV10: tex0 fetch, alpha TEV, and
            //     discard MUST hoist strictly BEFORE lighting and RGB TEV, without
            //     duplicating discard or alpha_output_0, while preserving hook validity.
            auto cutoutPkt = makeLitCutout();
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsHoisted;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *cutoutPkt, cutoutSt, fsHoisted, &err,
                        Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10),
                    err);
            const size_t tex0Pos = fsHoisted.Source.find("vec4 pica_tex_sample0 = ");
            const size_t alphaPos = fsHoisted.Source.find("float alpha_output_0 = ");
            const size_t discardPos = fsHoisted.Source.find("discard;");
            const size_t lightStartPos = fsHoisted.Source.find("pica_diffuse_sum");
            const size_t lightHookPos = fsHoisted.Source.find("SM3DL_PICA_LIGHTING_EXTENSION_POINT");
            const size_t rgbPos = fsHoisted.Source.find("vec3 color_output_0 = ");
            const size_t earlyAssignPos = fsHoisted.Source.find("combiner_output.a = pica_early_alpha;");
            Require(tex0Pos != std::string::npos && alphaPos != std::string::npos &&
                        discardPos != std::string::npos && lightStartPos != std::string::npos &&
                        lightHookPos != std::string::npos && rgbPos != std::string::npos &&
                        earlyAssignPos != std::string::npos &&
                        tex0Pos < alphaPos && alphaPos < discardPos &&
                        discardPos < lightStartPos && lightStartPos < lightHookPos &&
                        lightHookPos < rgbPos && rgbPos < earlyAssignPos,
                    "v10 lit cutout must hoist tex0 + alpha TEV + discard strictly before lighting and RGB TEV");
            Require(fsHoisted.Source.find("discard;", discardPos + 8U) == std::string::npos &&
                        fsHoisted.Source.find("alpha_output_0", alphaPos + 20U) != std::string::npos &&
                        fsHoisted.Source.find("float alpha_output_0", alphaPos + 1U) == std::string::npos &&
                        fsHoisted.Source.find("layout(early_fragment_tests) in;") == std::string::npos,
                    "hoisted lit cutout must emit discard and alpha_output_0 once and omit early_fragment_tests");
            Require(fsHoisted.Hooks.ValidFor(fsHoisted.Source) &&
                        fsHoisted.Hooks.Offset(Sm3dl::Renderer::PicaShaderHook::PicaLighting) < earlyAssignPos &&
                        earlyAssignPos < fsHoisted.Hooks.Offset(Sm3dl::Renderer::PicaShaderHook::AfterNativeTev) &&
                        fsHoisted.Hooks.Offset(Sm3dl::Renderer::PicaShaderHook::AfterNativeTev) <=
                            fsHoisted.Hooks.Offset(Sm3dl::Renderer::PicaShaderHook::BeforeDepth),
                    "hoisted lit cutout must maintain valid monotonic hook offsets with combiner_output.a inside TEV region");

            // (b) Bump-mapped lit cutout (tex1 sampled ONLY by bump lighting): tex1 MUST
            //     also hoist BEFORE discard so 2x2 quad mip gradients stay bit-exact!
            auto bumpCutoutPkt = makeLitCutout();
            bumpCutoutPkt->Registers[0x080U] = 3U; // tex0 + tex1 enabled
            bumpCutoutPkt->Registers[0x1C3U] = (1U << 28U) | (1U << 22U); // BumpMode=NormalMap(1), BumpUnit=1
            auto bumpCutoutSt = cutoutSt;
            bumpCutoutSt.Textures[1].Enabled = true;
            bumpCutoutSt.Textures[1].Type = 0U;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsBumpHoisted;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *bumpCutoutPkt, bumpCutoutSt, fsBumpHoisted, &err,
                        Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10),
                    err);
            const size_t bumpTex1Pos = fsBumpHoisted.Source.find("vec4 pica_tex_sample1 = pica_sample_texture1(");
            const size_t bumpDiscardPos = fsBumpHoisted.Source.find("discard;");
            const size_t bumpUsePos = fsBumpHoisted.Source.find("vec4 pica_bump_sample = pica_tex_sample1;");
            Require(bumpTex1Pos != std::string::npos && bumpDiscardPos != std::string::npos &&
                        bumpUsePos != std::string::npos &&
                        bumpTex1Pos < bumpDiscardPos && bumpDiscardPos < bumpUsePos &&
                        fsBumpHoisted.Source.find("pica_sample_texture", bumpDiscardPos) == std::string::npos &&
                        fsBumpHoisted.Hooks.SamplesTexture(0U) && fsBumpHoisted.Hooks.SamplesTexture(1U),
                    "bump-mapped lit cutout must hoist bump texture fetch before discard with zero post-discard texture fetches");

            // (c) RGB reading stage-0 Previous.a when stages 1..5 pass alpha through: safe to hoist!
            auto rgbReadsFinalAlphaPkt = makeLitCutout();
            // Stage 1 RGB = mix(Previous(F).rgb, Const1(E).rgb, Previous(F).aaa) (mod2 = 2 -> .aaa)
            rgbReadsFinalAlphaPkt->Registers[0x0C8U] = 0x000F0FEFU;
            rgbReadsFinalAlphaPkt->Registers[0x0C9U] = 0x00000200U;
            rgbReadsFinalAlphaPkt->Registers[0x0CAU] = 0x00000004U; // Interpolate RGB, Replace Alpha (passthrough)
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsRgbFinalAlpha;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *rgbReadsFinalAlphaPkt, cutoutSt, fsRgbFinalAlpha, &err,
                        Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10),
                    err);
            Require(fsRgbFinalAlpha.Source.find("discard;") <
                        fsRgbFinalAlpha.Source.find("SM3DL_PICA_LIGHTING_EXTENSION_POINT") &&
                        fsRgbFinalAlpha.Source.find("combiner_output = vec4(rounded_primary_color.a * 0.0);") ==
                            std::string::npos,
                    "RGB reading unchanged Previous.a in later stage must still hoist early alpha-kill without clobbering combiner_output.a");

            // (d) Strict negative guards: MUST NOT hoist when alpha depends on lighting,
            //     Previous/Buffer RGB, DOT3_RGBA, procedural texture, mutated Previous.a,
            //     or non-v10/non-Deko3D/Parametric dialects.
            auto assertNotHoisted = [&](const Sm3dlNativeGame::Sm3dlPicaDrawPacket& p,
                                        const Sm3dlNativeGame::Sm3dlPicaDecodedDrawState& s,
                                        Sm3dlNativeGame::Sm3dlPicaTevMode m,
                                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect d,
                                        std::string_view label) {
                Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsNeg;
                Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                            p, s, fsNeg, &err,
                            Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::RuntimeDraw, m, d),
                        err);
                const size_t dPos = fsNeg.Source.find("discard;");
                const size_t lPos = fsNeg.Source.find("SM3DL_PICA_LIGHTING_EXTENSION_POINT");
                Require(dPos != std::string::npos && lPos != std::string::npos && dPos > lPos, label);
            };

            // Alpha reads FragmentPrimaryColor (0x1)
            auto alphaLit1Pkt = makeLitCutout();
            alphaLit1Pkt->Registers[0x0C0U] = 0x00010013U;
            assertNotHoisted(*alphaLit1Pkt, cutoutSt, Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                             Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10,
                             "alpha reading FragmentPrimaryColor must NOT hoist discard before lighting");

            // Alpha reads FragmentSecondaryColor (0x2)
            auto alphaLit2Pkt = makeLitCutout();
            alphaLit2Pkt->Registers[0x0C0U] = 0x00020013U;
            assertNotHoisted(*alphaLit2Pkt, cutoutSt, Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                             Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10,
                             "alpha reading FragmentSecondaryColor must NOT hoist discard before lighting");

            // Alpha reads Previous.r (src=0xF, alpha mod=2)
            auto alphaPrevRgbPkt = makeLitCutout();
            alphaPrevRgbPkt->Registers[0x0C8U] = 0x000F002FU;
            alphaPrevRgbPkt->Registers[0x0C9U] = 0x00002000U; // alpha input 0 modifier = 2 (.r)
            assertNotHoisted(*alphaPrevRgbPkt, cutoutSt, Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                             Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10,
                             "alpha reading Previous.r must NOT hoist discard before lighting");

            // Stage uses DOT3_RGBA (color op = 7)
            auto dot3RgbaPkt = makeLitCutout();
            dot3RgbaPkt->Registers[0x0C2U] = 0x00000007U;
            assertNotHoisted(*dot3RgbaPkt, cutoutSt, Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                             Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10,
                             "DOT3_RGBA stage must NOT hoist discard before lighting");

            // Procedural texture (tex3) enabled and referenced in RGB
            auto procTexCutoutPkt = makeLitCutout();
            procTexCutoutPkt->Registers[0x080U] = 1U | (1U << 10U) | (1U << 8U);
            procTexCutoutPkt->Registers[0x0A8U] = 1U | (1U << 3U);
            procTexCutoutPkt->Registers[0x0ACU] = 128U << 11U;
            procTexCutoutPkt->Registers[0x0ADU] = 0U;
            procTexCutoutPkt->Registers[0x0C8U] = 0x000F006FU; // RGB stage 1 reads tex3 (0x6)
            assertNotHoisted(*procTexCutoutPkt, cutoutSt, Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                             Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10,
                             "cutout sampling procedural texture tex3 must NOT hoist discard before lighting");

            // Stage 1 RGB reads Previous.a while stage 2 mutates alpha
            auto rgbMutatedAlphaPkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*rgbReadsFinalAlphaPkt);
            rgbMutatedAlphaPkt->Registers[0x0D0U] = 0x00EF000FU; // stage 2 alpha = Previous * Const2
            rgbMutatedAlphaPkt->Registers[0x0D2U] = 0x00010000U;
            assertNotHoisted(*rgbMutatedAlphaPkt, cutoutSt, Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                             Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10,
                             "RGB reading Previous.a before a later alpha stage mutates it must NOT hoist");

            // ForceFastV9, ForceExact, Parametric, and non-Deko3D must NOT hoist
            assertNotHoisted(*cutoutPkt, cutoutSt, Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                             Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV9,
                             "ForceFastV9 must preserve legacy post-TEV discard");
            assertNotHoisted(*cutoutPkt, cutoutSt, Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                             Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceExact,
                             "ForceExact must preserve post-TEV discard");
            assertNotHoisted(*cutoutPkt, cutoutSt, Sm3dlNativeGame::Sm3dlPicaTevMode::Parametric,
                             Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10,
                             "Parametric uber must preserve post-TEV discard");
            {
                Sm3dlNativeGame::TevExpressions::SetFragmentDeko3dHwFeaturesEnabled(false);
                assertNotHoisted(*cutoutPkt, cutoutSt, Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                                 Sm3dlNativeGame::Sm3dlPicaFastMathDialect::GlobalDefault,
                                 "non-Deko3D backend must NOT hoist early alpha-kill");
                Sm3dlNativeGame::TevExpressions::ResetFragmentDeko3dHwFeaturesOverride();
            }
        }

        // Wave 30A (v11): Maxwell fragment lighting & TEV codegen optimizations
        // gated strictly behind ForceFastV11 / FragmentFastMathV11 so exact,
        // parametric, and v7..v10 dialects stay 100% bit-identical.
        {
            // (a) Multi-light lit+fogged shader exercising scalar-first FMA
            //     accumulation, half-vector algebra without h_norm, hoisted
            //     light-invariant N.V LUT taps, min(floor(scaled), 255.0),
            //     rational quaternion-to-normal, and live-range sinking.
            auto v11Pkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*pkt);
            v11Pkt->Registers[0x080U] = 1U;
            v11Pkt->Registers[0x08FU] = 1U;
            v11Pkt->Registers[0x0E0U] = 5U; // fog enabled
            v11Pkt->Registers[0x104U] = 0U; // no alpha test
            v11Pkt->Registers[0x1C2U] = 2U; // 3 lights
            v11Pkt->Registers[0x1C3U] = (1U << 27U) | (3U << 2U) | (6U << 4U); // clampHighlights + Fresnel + envCfg=6
            v11Pkt->Registers[0x1C4U] = 0xFD00FFFFU; // D0, D1, FR, RR, RG, RB + L1 distAtten
            v11Pkt->Registers[0x1D9U] = 0x76543210U;
            v11Pkt->Registers[0x1D0U] = 0U; // unsigned LUTs ([0, 1])
            v11Pkt->Registers[0x1D2U] = 0U; // 1.0x LUT scale
            // D0=NH(0), D1=VH(1), FR=NV(2), RB=NV(2), RG=NV(2), RR=NV(2)
            v11Pkt->Registers[0x1D1U] = (0U << 0U) | (1U << 4U) | (2U << 12U) |
                                        (2U << 16U) | (2U << 20U) | (2U << 24U);
            v11Pkt->Registers[0x149U] = 1U | 4U | 8U; // L0: dir + geo0 + geo1
            v11Pkt->Registers[0x159U] = 0U | 4U | 8U; // L1: point + geo0 + geo1
            v11Pkt->Registers[0x169U] = 1U;           // L2: dir
            // Stage 0: RGB = tex0 * (1 - const0), Alpha = tex0 * primary
            v11Pkt->Registers[0x0C0U] = 0x000300E3U;
            v11Pkt->Registers[0x0C1U] = 0x00000010U;
            v11Pkt->Registers[0x0C2U] = 0x00010001U;
            // Stage 1: RGB = mix(prev, frag_pri, 1 - const1.aaa), Alpha = (1 - prev) * const1
            v11Pkt->Registers[0x0C8U] = 0x00EF0E1FU;
            v11Pkt->Registers[0x0C9U] = 0x00001300U; // color mod2=3 (1-aaa), alpha mod0=1 (1-a)
            v11Pkt->Registers[0x0CAU] = 0x00010004U;
            // Stage 2: RGB = min(prev + frag_sec, 1) * const2, Alpha = mix(prev, const2, 1 - prev)
            v11Pkt->Registers[0x0D0U] = 0x0FEF0E2FU;
            v11Pkt->Registers[0x0D1U] = 0x00100000U; // alpha mod2=1 (1-a)
            v11Pkt->Registers[0x0D2U] = 0x00040009U;
            for (uint16_t passBase : {uint16_t{0x0D8U}, uint16_t{0x0F0U}, uint16_t{0x0F8U}}) {
                v11Pkt->Registers[passBase] = 0x000F000FU;
                v11Pkt->Registers[passBase + 1U] = 0U;
                v11Pkt->Registers[passBase + 2U] = 0U;
            }
            auto v11St = st;
            v11St.Textures[0].Enabled = true;

            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsV11;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsV10Ref;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *v11Pkt, v11St, fsV11, &err,
                        Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::OfflineSource,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV11),
                    err);
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *v11Pkt, v11St, fsV10Ref, &err,
                        Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::OfflineSource,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10),
                    err);

            // Rational quaternion-to-normal (no pica_normal_quaternion, keeps normal alias).
            Require(fsV11.Source.find("float pica_qq = dot(pica_normquat, pica_normquat);") != std::string::npos &&
                        fsV11.Source.find("float pica_q2 = 2.0 / max(pica_qq, 1.0e-30);") != std::string::npos &&
                        fsV11.Source.find("vec3 normal = pica_lighting_normal;") != std::string::npos &&
                        fsV11.Source.find("pica_normal_quaternion") == std::string::npos,
                    "v11 unbumped non-tangent shader must use rational quaternion-to-normal and keep normal alias");
            // Half-vector algebra without h_norm + safe lut_vh + reused hh for geo.
            Require(fsV11.Source.find("float hh = dot(h, h);") != std::string::npos &&
                        fsV11.Source.find("float inv_h = inversesqrt(max(hh, 1.0e-30));") != std::string::npos &&
                        fsV11.Source.find("float lut_nh = clamp((pica_lut_nv + raw_ndotl) * inv_h, 0.0, 1.0);") !=
                            std::string::npos &&
                        fsV11.Source.find("float lut_vh = dot(pica_normalized_view, h) * inv_h;") !=
                            std::string::npos &&
                        fsV11.Source.find("float geo = hh == 0.0 ? 0.0 : min(ndotl / hh, 1.0);") !=
                            std::string::npos &&
                        fsV11.Source.find("h_norm") == std::string::npos,
                    "v11 half-vector algebra must eliminate h_norm while keeping safe lut_vh and reused hh");
            // Hoisted light-invariant N.V LUT taps (table 6 appears ONCE before light loop)
            // and min(floor(scaled), 255.0) in unsigned LUT helper.
            const size_t nvTap6 = fsV11.Source.find("pica_lighting_lut_unsigned(6, max(pica_lut_nv, 0.0));");
            const size_t firstLightOpen = fsV11.Source.find("    {\n        vec3 l =");
            Require(nvTap6 != std::string::npos && firstLightOpen != std::string::npos &&
                        nvTap6 < firstLightOpen &&
                        fsV11.Source.find("pica_lighting_lut_unsigned(6,", nvTap6 + 10U) == std::string::npos &&
                        fsV11.Source.find("float idx_f = min(floor(scaled), 255.0);") != std::string::npos,
                    "v11 must hoist light-invariant N.V LUT taps once before light loop and use min(floor(scaled), 255.0)");
            // Scalar-first specular & diffuse accumulation + float(ndotl > 0.0) without sign().
            Require(fsV11.Source.find("float(ndotl > 0.0)") != std::string::npos &&
                        fsV11.Source.find("sign(ndotl)") == std::string::npos &&
                        fsV11.Source.find("vec3 s0 =") == std::string::npos &&
                        fsV11.Source.find("vec3 s1 =") == std::string::npos &&
                        fsV11.Source.find("vec3 specular =") == std::string::npos &&
                        fsV11.Source.find("vec3 diffuse =") == std::string::npos &&
                        fsV11.Source.find("pica_specular_sum.rgb = fma(") != std::string::npos &&
                        fsV11.Source.find("pica_diffuse_sum.rgb = fma(") != std::string::npos &&
                        fsV11.Source.find("fragment_uniforms.lighting_global_ambient.rgb") != std::string::npos,
                    "v11 must emit scalar-first FMA diffuse/specular accumulation with float(ndotl > 0.0)");
            // Operand-aware TEV templates (fma(-a, b, a), mix(a, b, c), clamp(a + b, 0, 1) * c).
            Require(fsV11.Source.find("fma(-pica_tex_sample0.rgb, fragment_uniforms.tev_constants[0].rgb, pica_tex_sample0.rgb)") !=
                            std::string::npos &&
                        fsV11.Source.find("mix(combiner_output.rgb, primary_fragment_color.rgb, fragment_uniforms.tev_constants[1].aaa)") !=
                            std::string::npos &&
                        fsV11.Source.find("clamp(combiner_output.rgb + secondary_fragment_color.rgb, vec3(0.0), vec3(1.0)) * fragment_uniforms.tev_constants[2].rgb") !=
                            std::string::npos &&
                        fsV11.Source.find("fma(-fragment_uniforms.tev_constants[1].a, combiner_output.a, fragment_uniforms.tev_constants[1].a)") !=
                            std::string::npos &&
                        fsV11.Source.find("mix(combiner_output.a, fragment_uniforms.tev_constants[2].a, combiner_output.a)") !=
                            std::string::npos,
                    "v11 must emit operand-aware TEV templates for MODULATE, INTERPOLATE, and ADD_MULT");
            // Live-range sinking: rounded_primary_color and next_combiner_buffer sit
            // AFTER lighting and BEFORE SM3DL_PICA_LIGHTING_EXTENSION_POINT.
            const size_t primaryColorDecl = fsV11.Source.find("vec4 rounded_primary_color =");
            const size_t nextBufDecl = fsV11.Source.find("vec4 next_combiner_buffer =");
            const size_t lightEndAssign = fsV11.Source.find("secondary_fragment_color = vec4(clamp(");
            const size_t extPoint = fsV11.Source.find("SM3DL_PICA_LIGHTING_EXTENSION_POINT");
            Require(primaryColorDecl != std::string::npos && nextBufDecl != std::string::npos &&
                        lightEndAssign != std::string::npos && extPoint != std::string::npos &&
                        lightEndAssign < primaryColorDecl && primaryColorDecl < nextBufDecl &&
                        nextBufDecl < extPoint && fsV11.Hooks.ValidFor(fsV11.Source),
                    "v11 must sink rounded_primary_color and next_combiner_buffer past lighting before PicaLighting hook");
            // v10 dialect stays completely untouched (zero v11 constructs leak into v10).
            Require(fsV10Ref.Source.find("pica_normal_quaternion") != std::string::npos &&
                        fsV10Ref.Source.find("sign(ndotl)") != std::string::npos &&
                        fsV10Ref.Source.find("vec3 h_norm = pica_lighting_normalize(h);") != std::string::npos &&
                        fsV10Ref.Source.find("float idx_f = clamp(floor(scaled), 0.0, 255.0);") != std::string::npos &&
                        fsV10Ref.Source.find("pica_qq") == std::string::npos,
                    "ForceFastV10 must remain 100% bit-identical with zero v11 changes");

            // (b) Bump NormalMap + recalcBumpZ keeps pica_normal_quaternion and uses sqrt(clamp(...)).
            auto bumpV11Pkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*v11Pkt);
            bumpV11Pkt->Registers[0x080U] = 3U;
            bumpV11Pkt->Registers[0x1C3U] = (1U << 27U) | (3U << 4U) | (1U << 28U) | (1U << 22U);
            auto bumpV11St = v11St;
            bumpV11St.Textures[1].Enabled = true;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsBumpV11;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *bumpV11Pkt, bumpV11St, fsBumpV11, &err,
                        Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::OfflineSource,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV11),
                    err);
            Require(fsBumpV11.Source.find("pica_normal_quaternion") != std::string::npos &&
                        fsBumpV11.Source.find("sqrt(clamp(1.0 - dot(pica_surface_normal.xy, pica_surface_normal.xy), 0.0, 1.0))") !=
                            std::string::npos &&
                        fsBumpV11.Source.find("pica_qq") == std::string::npos,
                    "v11 normal-mapped bump shader must keep pica_normal_quaternion and fold recalcBumpZ clamp");

            // (c) Anisotropic envConfig=8 with CP (input 5) keeps h_norm = h * inv_h and pica_normal_quaternion.
            auto cpV11Pkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*v11Pkt);
            cpV11Pkt->Registers[0x1C3U] = (1U << 27U) | (8U << 4U);
            cpV11Pkt->Registers[0x1C4U] = 0xFFFCFFFFU;
            cpV11Pkt->Registers[0x1D1U] = (5U << 0U) | (0U << 4U);
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsCpV11;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *cpV11Pkt, v11St, fsCpV11, &err,
                        Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::OfflineSource,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV11),
                    err);
            Require(fsCpV11.Source.find("vec3 h_norm = h * inv_h;") != std::string::npos &&
                        fsCpV11.Source.find("pica_lighting_tangent") != std::string::npos &&
                        fsCpV11.Source.find("pica_normal_quaternion") != std::string::npos,
                    "v11 anisotropic CP shader must keep h_norm = h * inv_h and normalized tangent quaternion");

            // (d) Specular-only without clampHighlights (dead raw_ndotl) uses dot(normal, h) * inv_h.
            auto deadNdotlPkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*pkt);
            deadNdotlPkt->Registers[0x08FU] = 1U;
            deadNdotlPkt->Registers[0x1C2U] = 0U;
            deadNdotlPkt->Registers[0x1C3U] = (3U << 4U); // no clampHighlights
            deadNdotlPkt->Registers[0x1C4U] = 0xFFFEFFFFU; // D0 (NH)
            deadNdotlPkt->Registers[0x149U] = 1U;
            deadNdotlPkt->Registers[0x0C0U] = 0x00000002U; // secondary frag only
            deadNdotlPkt->Registers[0x0C2U] = 0x00000000U;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsDeadNdotl;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *deadNdotlPkt, st, fsDeadNdotl, &err,
                        Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::OfflineSource,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV11),
                    err);
            Require(fsDeadNdotl.Source.find("raw_ndotl") == std::string::npos &&
                        fsDeadNdotl.Source.find("pica_lut_nv") == std::string::npos &&
                        fsDeadNdotl.Source.find("dot(pica_lighting_normal, h) * inv_h") != std::string::npos,
                    "v11 N.H with dead raw_ndotl must use dot(pica_lighting_normal, h) * inv_h without pica_lut_nv");

            // (e) Early alpha-kill under ForceFastV11 emits direct byte compare
            //     and `{ discard; return; }` before lighting, while parametric stays untouched.
            auto cutoutV11Pkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*pkt);
            cutoutV11Pkt->Registers[0x080U] = 1U;
            cutoutV11Pkt->Registers[0x08FU] = 1U;
            cutoutV11Pkt->Registers[0x0E0U] = 5U;
            cutoutV11Pkt->Registers[0x104U] = 1U | (6U << 4U) | (0x80U << 8U); // alpha > 128
            cutoutV11Pkt->Registers[0x1C2U] = 1U;
            cutoutV11Pkt->Registers[0x1D9U] = 0x00000010U;
            cutoutV11Pkt->Registers[0x1C4U] = 0xFF00FFFFU;
            cutoutV11Pkt->Registers[0x149U] = 1U;
            cutoutV11Pkt->Registers[0x159U] = 1U;
            cutoutV11Pkt->Registers[0x0C0U] = 0x00030013U;
            cutoutV11Pkt->Registers[0x0C1U] = 0x00000000U;
            cutoutV11Pkt->Registers[0x0C2U] = 0x00010001U;
            cutoutV11Pkt->Registers[0x0C8U] = 0x000F002FU;
            cutoutV11Pkt->Registers[0x0C9U] = 0x00000000U;
            cutoutV11Pkt->Registers[0x0CAU] = 0x00000002U;
            for (uint16_t passBase : {uint16_t{0x0D0U}, uint16_t{0x0D8U},
                                      uint16_t{0x0F0U}, uint16_t{0x0F8U}}) {
                cutoutV11Pkt->Registers[passBase] = 0x000F000FU;
                cutoutV11Pkt->Registers[passBase + 1U] = 0U;
                cutoutV11Pkt->Registers[passBase + 2U] = 0U;
            }
            auto cutoutV11St = st;
            cutoutV11St.Textures[0].Enabled = true;
            cutoutV11St.Textures[0].Type = 0U;
            cutoutV11St.OutputMerger.Depth.WriteEnabled = true;

            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsCutoutV11;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *cutoutV11Pkt, cutoutV11St, fsCutoutV11, &err,
                        Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV11),
                    err);
            const size_t v11BytePos = fsCutoutV11.Source.find("float pica_early_alpha_byte = floor(fma(");
            const size_t v11KillPos = fsCutoutV11.Source.find("int alpha_byte = int(pica_early_alpha_byte);\n");
            const size_t v11RetPos = fsCutoutV11.Source.find(") { discard; return; }\n");
            const size_t v11LitPos = fsCutoutV11.Source.find("pica_diffuse_sum");
            Require(v11BytePos != std::string::npos && v11KillPos != std::string::npos &&
                        v11RetPos != std::string::npos && v11LitPos != std::string::npos &&
                        v11BytePos < v11KillPos && v11KillPos < v11RetPos && v11RetPos < v11LitPos &&
                        fsCutoutV11.Source.find("int(pica_early_alpha * 255.0)") == std::string::npos &&
                        fsCutoutV11.Hooks.ValidFor(fsCutoutV11.Source),
                    "v11 hoisted lit cutout must compare pica_early_alpha_byte directly and emit { discard; return; } before lighting");

            // Also verify non-hoisted late alpha test under v11 skips the 1/255 * 255 round-trip.
            auto lateCutoutV11Pkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>(*cutoutV11Pkt);
            lateCutoutV11Pkt->Registers[0x0C0U] = 0x00010013U; // alpha reads FragmentPrimaryColor -> cannot hoist
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsLateCutoutV11;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *lateCutoutV11Pkt, cutoutV11St, fsLateCutoutV11, &err,
                        Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::RuntimeDraw,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV11),
                    err);
            Require(fsLateCutoutV11.Source.find("float pica_alpha_byte = floor(fma(") != std::string::npos &&
                        fsLateCutoutV11.Source.find("int alpha_byte = int(pica_alpha_byte);\n") != std::string::npos &&
                        fsLateCutoutV11.Source.find(") { discard; return; }\n") != std::string::npos &&
                        fsLateCutoutV11.Hooks.ValidFor(fsLateCutoutV11.Source),
                    "v11 non-hoisted alpha test must compare pica_alpha_byte directly and emit { discard; return; }");

            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsUberV10Check;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsUberV11Check;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *v11Pkt, v11St, fsUberV10Check, &err,
                        Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::OfflineSource,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Parametric,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10),
                    err);
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *v11Pkt, v11St, fsUberV11Check, &err,
                        Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::OfflineSource,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Parametric,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV11),
                    err);
            Require(fsUberV10Check.Source == fsUberV11Check.Source,
                    "parametric uber shader must stay 100% bit-identical between ForceFastV10 and ForceFastV11");
        }
    }

    // Wave 22-PosVS: Position-only vertex shader codegen, static UsedBoolMask
    // analysis, and decompile-time uniforms.b constant folding (IFU/CALLU/JMPU).
    {
        auto makeFlowInstr = [](nihstro::OpCode::Id op, uint32_t destOffset,
                                uint32_t numInstrs, uint32_t boolId) -> uint32_t {
            nihstro::Instruction instr{0U};
            instr.opcode = op;
            instr.flow_control.dest_offset = destOffset;
            instr.flow_control.num_instructions = numInstrs;
            instr.flow_control.bool_uniform_id = boolId;
            return instr.hex;
        };
        auto makeMov = [](nihstro::DestRegister dst,
                          nihstro::SourceRegister src) -> uint32_t {
            return ArithmeticInstruction(nihstro::OpCode::Id::MOV, dst, src,
                                         nihstro::SourceRegister::MakeInput(0), 0U);
        };

        // 1. Position-only VS strips all 7 varyings and canonicalize_normquat
        //    while keeping exact gl_Position epilogue and untouched normal VS.
        {
            auto pkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>();
            pkt->VertexShader.ProgramWordCount = 6U;
            pkt->VertexShader.SwizzleWordCount = 1U;
            pkt->VertexShader.Swizzles[0U] = Swizzle(0xFU); // identity swizzle, full xyzw mask
            pkt->VertexShader.Program[0U] = makeMov(
                nihstro::DestRegister::MakeOutput(0),
                nihstro::SourceRegister::MakeInput(0));
            pkt->VertexShader.Program[1U] = makeMov(
                nihstro::DestRegister::MakeOutput(1),
                nihstro::SourceRegister::MakeInput(1));
            pkt->VertexShader.Program[2U] = makeMov(
                nihstro::DestRegister::MakeOutput(2),
                nihstro::SourceRegister::MakeInput(2));
            pkt->VertexShader.Program[3U] = makeMov(
                nihstro::DestRegister::MakeOutput(3),
                nihstro::SourceRegister::MakeInput(3));
            pkt->VertexShader.Program[4U] = makeMov(
                nihstro::DestRegister::MakeOutput(4),
                nihstro::SourceRegister::MakeInput(4));
            pkt->VertexShader.Program[5U] = (0x22U << 26U); // END
            pkt->Registers[0x2BAU] = 0U;
            pkt->Registers[0x2BDU] = 0x1FU;
            pkt->Registers[0x4FU] = 5U;
            pkt->Registers[0x50U] = 0x03020100U; // o0 -> position
            pkt->Registers[0x51U] = 0x07060504U; // o1 -> normquat
            pkt->Registers[0x52U] = 0x0B0A0908U; // o2 -> primary color
            pkt->Registers[0x53U] = 0x1F1F0D0CU; // o3 -> texcoord0
            pkt->Registers[0x54U] = 0x1F141312U; // o4 -> view
            Sm3dlNativeGame::Sm3dlPicaDecodedDrawState st{};
            st.ShaderInterface.VertexMainOffset = 0U;
            st.ShaderInterface.OutputMask = 0x1FU;

            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader legacyVs;
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader optsDefaultVs;
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader posOnlyVs;
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader posOnlyCanonFlagVs;
            std::string err;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(
                        *pkt, st, legacyVs, &err, false, true, true, true),
                    err);
            Sm3dlNativeGame::Sm3dlPicaVertexShaderGenOptions defaultOpts{};
            defaultOpts.CanonicalizeNormalQuaternion = true;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(
                        *pkt, st, optsDefaultVs, defaultOpts, &err),
                    err);
            Require(legacyVs.Source == optsDefaultVs.Source &&
                        legacyVs.StateKey == optsDefaultVs.StateKey &&
                        legacyVs.SourceIdentity == optsDefaultVs.SourceIdentity,
                    "default options VS must remain 100% bit-identical to legacy overload");

            Sm3dlNativeGame::Sm3dlPicaVertexShaderGenOptions posOpts{};
            posOpts.PositionOnly = true;
            posOpts.BuildTemporalProgram = false;
            posOpts.BuildTemporalSources = false;
            posOpts.CanonicalizeNormalQuaternion = false;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(
                        *pkt, st, posOnlyVs, posOpts, &err),
                    err);
            posOpts.CanonicalizeNormalQuaternion = true;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(
                        *pkt, st, posOnlyCanonFlagVs, posOpts, &err),
                    err);
            Require(posOnlyVs.Source == posOnlyCanonFlagVs.Source,
                    "PositionOnly VS source must omit canonicalize_normquat regardless of flag");
            Require(posOnlyVs.Source.find("layout(location=0) out") == std::string::npos &&
                        posOnlyVs.Source.find("pica_primary_color") == std::string::npos &&
                        posOnlyVs.Source.find("pica_texcoord0") == std::string::npos &&
                        posOnlyVs.Source.find("pica_texcoord1") == std::string::npos &&
                        posOnlyVs.Source.find("pica_texcoord2") == std::string::npos &&
                        posOnlyVs.Source.find("pica_texcoord0_w") == std::string::npos &&
                        posOnlyVs.Source.find("pica_normquat") == std::string::npos &&
                        posOnlyVs.Source.find("pica_view") == std::string::npos &&
                        posOnlyVs.Source.find("canonicalize_normquat") == std::string::npos,
                    "PositionOnly VS must strip all 7 varyings and canonicalize_normquat");
            Require(posOnlyVs.Source.find("    uint b;\n    int flip_viewport;\n    uvec4 i[4];\n    vec4 f[96];\n} uniforms;\n") !=
                            std::string::npos &&
                        posOnlyVs.Source.find("gl_Position = vec4(pica_position.x, pica_position.y, -pica_position.z, pica_position.w);") !=
                            std::string::npos &&
                        posOnlyVs.Source.find("pica_ndc_z > 0.0 && pica_ndc_z < 0.000001") !=
                            std::string::npos &&
                        posOnlyVs.Source.find("pica_ndc_z < -1.0 && pica_ndc_z > -1.00001") !=
                            std::string::npos &&
                        posOnlyVs.Source.find("if (uniforms.flip_viewport != 0)") !=
                            std::string::npos,
                    "PositionOnly VS must preserve std140 UBO layout and exact gl_Position epilogue");

            const auto bp = Sm3dlNativeGame::BuildSm3dlPicaVertexShaderBlueprint(
                *pkt, st, legacyVs.StateKey, 0U, true);
            Require(bp != nullptr, "BuildSm3dlPicaVertexShaderBlueprint failed");
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader fromBp;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShaderFromBlueprint(
                        *bp, true, std::nullopt, fromBp, &err),
                    err);
            Require(fromBp.Source == posOnlyVs.Source &&
                        fromBp.SourceIdentity == posOnlyVs.SourceIdentity,
                    "blueprint PositionOnly VS must match direct generation bit-for-bit");
        }

        // 2. AnalyzeSm3dlPicaVertexProgramStats + SpecializedBoolMask constant
        //    folding across IFU (with else), CALLU, and JMPU (normal + inverted).
        {
            auto pkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>();
            pkt->VertexShader.SwizzleWordCount = 1U;
            pkt->VertexShader.Swizzles[0U] = Swizzle(0xFU);
            // Program layout:
            //   0: IFU b0, else=3, num=1
            //   1:   MOV o0, v0
            //   2:   MOVA a0, r0
            //   3:   MOV o0, v1         (else branch of IFU b0)
            //   4: CALLU b2, dest=10, num=1
            //   5: JMPU b5 (normal, num=0), dest=7
            //   6:   MOV o2, v3
            //   7: JMPU !b7 (inverted, num=1), dest=9
            //   8:   MOV o3, v4
            //   9: END
            //  10: MOV o1, v2           (subroutine for CALLU b2)
            //  11: IFU b15, else=12, num=0 (unreachable dead tail!)
            pkt->VertexShader.ProgramWordCount = 12U;
            pkt->VertexShader.Program[0U] = makeFlowInstr(nihstro::OpCode::Id::IFU, 3U, 1U, 0U);
            pkt->VertexShader.Program[1U] = makeMov(
                nihstro::DestRegister::MakeOutput(0),
                nihstro::SourceRegister::MakeInput(0));
            pkt->VertexShader.Program[2U] = ArithmeticInstruction(
                nihstro::OpCode::Id::MOVA, nihstro::DestRegister::MakeTemporary(0),
                nihstro::SourceRegister::MakeTemporary(0),
                nihstro::SourceRegister::MakeInput(0), 0U);
            pkt->VertexShader.Program[3U] = makeMov(
                nihstro::DestRegister::MakeOutput(0),
                nihstro::SourceRegister::MakeInput(1));
            pkt->VertexShader.Program[4U] = makeFlowInstr(nihstro::OpCode::Id::CALLU, 10U, 1U, 2U);
            pkt->VertexShader.Program[5U] = makeFlowInstr(nihstro::OpCode::Id::JMPU, 7U, 0U, 5U);
            pkt->VertexShader.Program[6U] = makeMov(
                nihstro::DestRegister::MakeOutput(2),
                nihstro::SourceRegister::MakeInput(3));
            pkt->VertexShader.Program[7U] = makeFlowInstr(nihstro::OpCode::Id::JMPU, 9U, 1U, 7U);
            pkt->VertexShader.Program[8U] = makeMov(
                nihstro::DestRegister::MakeOutput(3),
                nihstro::SourceRegister::MakeInput(4));
            pkt->VertexShader.Program[9U] = (0x22U << 26U); // END
            pkt->VertexShader.Program[10U] = makeMov(
                nihstro::DestRegister::MakeOutput(1),
                nihstro::SourceRegister::MakeInput(2));
            pkt->VertexShader.Program[11U] = makeFlowInstr(nihstro::OpCode::Id::IFU, 12U, 0U, 15U);

            pkt->Registers[0x2BAU] = 0U;
            pkt->Registers[0x2BDU] = 0xFU;
            pkt->Registers[0x4FU] = 4U;
            pkt->Registers[0x50U] = 0x03020100U;
            pkt->Registers[0x51U] = 0x07060504U;
            pkt->Registers[0x52U] = 0x0B0A0908U;
            pkt->Registers[0x53U] = 0x1F1F0D0CU;
            Sm3dlNativeGame::Sm3dlPicaDecodedDrawState st{};
            st.ShaderInterface.VertexMainOffset = 0U;
            st.ShaderInterface.OutputMask = 0xFU;

            const auto stats = Sm3dlNativeGame::AnalyzeSm3dlPicaVertexProgramStats(*pkt, 0U);
            const uint16_t expectedMask =
                static_cast<uint16_t>((1U << 0U) | (1U << 2U) | (1U << 5U) | (1U << 7U));
            Require(stats.UsedBoolMask == expectedMask &&
                        stats.UsesAddressRegister &&
                        stats.CodeWords == 11U,
                    "AnalyzeSm3dlPicaVertexProgramStats must report exact reachable bool mask, MOVA, and code words");

            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader fullVs;
            std::string err;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(*pkt, st, fullVs, &err), err);
            Require(fullVs.Source.find("uniforms.b") != std::string::npos,
                    "unspecialized VS must retain dynamic uniforms.b tests");

            // Mask A = 0x0005 (b0=1, b2=1, b5=0, b7=0):
            //   IFU b0 -> then (pica_input0 live, pica_input1 dead)
            //   CALLU b2 -> taken (pica_input2 live)
            //   JMPU b5 -> not taken (pica_input3 live)
            //   JMPU !b7 -> taken (pica_input4 dead!)
            Sm3dlNativeGame::Sm3dlPicaVertexShaderGenOptions optA{};
            optA.BuildTemporalProgram = false;
            optA.BuildTemporalSources = false;
            optA.SpecializedBoolMask = uint16_t{0x0005U};
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader specA;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(*pkt, st, specA, optA, &err), err);
            Require(specA.Source.find("uniforms.b") == std::string::npos,
                    "bool-specialized VS (mask A) must eliminate all uniforms.b checks");
            Require(specA.Source.find("pica_input0.") != std::string::npos &&
                        specA.Source.find("pica_input1.") == std::string::npos &&
                        specA.Source.find("pica_input2.") != std::string::npos &&
                        specA.Source.find("pica_input3.") != std::string::npos &&
                        specA.Source.find("pica_input4.") == std::string::npos,
                    "bool-specialized VS (mask A) must keep live branches and drop dead branches");

            // Mask B = 0x00A0 (b0=0, b2=0, b5=1, b7=1):
            //   IFU b0 -> else (pica_input0 dead, pica_input1 live)
            //   CALLU b2 -> skipped (pica_input2 dead)
            //   JMPU b5 -> taken (pica_input3 dead)
            //   JMPU !b7 -> not taken (pica_input4 live!)
            Sm3dlNativeGame::Sm3dlPicaVertexShaderGenOptions optB{};
            optB.BuildTemporalProgram = false;
            optB.BuildTemporalSources = false;
            optB.SpecializedBoolMask = uint16_t{0x00A0U};
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader specB;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(*pkt, st, specB, optB, &err), err);
            Require(specB.Source.find("uniforms.b") == std::string::npos,
                    "bool-specialized VS (mask B) must eliminate all uniforms.b checks");
            Require(specB.Source.find("pica_input0.") == std::string::npos &&
                        specB.Source.find("pica_input1.") != std::string::npos &&
                        specB.Source.find("pica_input2.") == std::string::npos &&
                        specB.Source.find("pica_input3.") == std::string::npos &&
                        specB.Source.find("pica_input4.") != std::string::npos,
                    "bool-specialized VS (mask B) must keep live branches and drop dead branches");
            Require(specA.StateKey != specB.StateKey &&
                        specA.StateKey != fullVs.StateKey &&
                        specB.StateKey != fullVs.StateKey,
                    "bool-specialized VS variants must produce distinct StateKeys");

            // Blueprint generation matches bit-for-bit for full + posOnly + bool-specialized.
            const auto bp = Sm3dlNativeGame::BuildSm3dlPicaVertexShaderBlueprint(
                *pkt, st, fullVs.StateKey, 0U, false);
            Require(bp != nullptr && bp->Stats.UsedBoolMask == expectedMask,
                    "blueprint must preserve UsedBoolMask");
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader bpSpecA;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShaderFromBlueprint(
                        *bp, false, uint16_t{0x0005U}, bpSpecA, &err),
                    err);
            Require(bpSpecA.Source == specA.Source &&
                        bpSpecA.StateKey == specA.StateKey &&
                        bpSpecA.SourceIdentity == specA.SourceIdentity,
                    "blueprint bool-specialized VS must match direct generation bit-for-bit");

            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader bpPosSpecB;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShaderFromBlueprint(
                        *bp, true, uint16_t{0x00A0U}, bpPosSpecB, &err),
                    err);
            Require(bpPosSpecB.Source.find("layout(location=0) out") == std::string::npos &&
                        bpPosSpecB.Source.find("uniforms.b") == std::string::npos &&
                        bpPosSpecB.Source.find("pica_input1.") != std::string::npos &&
                        bpPosSpecB.Source.find("pica_input0.") == std::string::npos,
                    "combined PositionOnly + BoolSpecialized VS must strip varyings and fold bools");
        }
    }

    // Grouped 0x2C0+/0x2CB+/0x2D5+ config+data runs, 0x238+ sub-buffer jumps,
    // and Page 14/22 FIFO side-table isolation: writing FIFO config/data ports
    // must NOT dirty Page 14 or Page 22 in paged register snapshots, while
    // ReadPicaRegister() and CaptureState()/RestoreState() still return the
    // exact last written / auto-incremented values and match the slow path.
    {
        struct CaptureSink final : Sm3dlNativeGame::Sm3dlPicaPacketSink {
            bool SubmitHardwareRegisterWrite(
                const Sm3dlNativeGame::Sm3dlPicaHardwareRegisterWrite&,
                std::string*) override {
                return true;
            }
            bool SubmitDrawPacket(const Sm3dlNativeGame::Sm3dlPicaDrawPacket& pkt,
                                  std::string*) override {
                Draws.push_back(pkt);
                return true;
            }
            std::vector<Sm3dlNativeGame::Sm3dlPicaDrawPacket> Draws;
        };
        CaptureSink fastSink;
        CaptureSink refSink;
        auto fastFe = std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>(&fastSink);
        auto refFe = std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>(&refSink);
        fastFe->SetDiagnosticHistoryEnabled(false);
        fastFe->SetInPlaceDrawPackets(true);

        // Sub-buffer target reached via grouped 0x238+ jump (SIZE0..JUMP0).
        std::vector<uint32_t> subBuf{
            0x00000007U, 0x000F01C2U, // real Page 14 register (outside FIFO)
            1U, 0x000F022EU,          // draw 0 (initial snapshot)
        };
        auto installJumpReader = [&](Sm3dlNativeGame::Sm3dlNativePicaFrontend& fe) {
            fe.SetCommandBufferViewReader(
                [&](uint32_t physAddr, uint32_t byteSize,
                    std::span<const uint32_t>& outWords, uint32_t& outGuest) {
                    if (physAddr != 0x20004000U ||
                        byteSize != subBuf.size() * sizeof(uint32_t)) {
                        return false;
                    }
                    outWords = subBuf;
                    outGuest = 0x14004000U;
                    return true;
                });
        };
        installJumpReader(*fastFe);
        installJumpReader(*refFe);

        // Kick list with grouped 0x238+ (0x238..0x23C = SIZE0, SIZE1, ADDR0, ADDR1, JUMP0).
        const std::vector<uint32_t> jumpKick{
            static_cast<uint32_t>((subBuf.size() * sizeof(uint32_t)) / 8U),
            0x804F0238U,
            0U,
            0x20004000U >> 3U,
            0U,
            1U,
        };
        Sm3dlNativeGame::Sm3dlGspCommandPacket jumpCmd{};
        jumpCmd.Control = 1U;
        jumpCmd.Parameters[0] = 0x14001000U;
        jumpCmd.Parameters[1] = static_cast<uint32_t>(jumpKick.size() * sizeof(uint32_t));
        std::string err;
        Require(fastFe->SubmitGspCommand(jumpCmd, jumpKick, &err) &&
                    refFe->SubmitGspCommand(jumpCmd, jumpKick, &err),
                err);
        Require(fastSink.Draws.size() == 1U && refSink.Draws.size() == 1U,
                "grouped 0x238+ jump did not execute sub-buffer draw");

        const uint64_t regCopyBytesBefore = fastFe->PagedRegisterCopyBytes();
        const uint16_t page14Before = fastSink.Draws[0].Registers.PageSlot(14U);
        const uint16_t page22Before = fastSink.Draws[0].Registers.PageSlot(22U);
        Require(page14Before != 0U && page22Before == 0U,
                "initial draw should have Page 14 live (0x1C2) and Page 22 empty");

        // Now upload grouped 0x2C0+ (float32 uniform config + 8 data words = 2 vec4s),
        // grouped 0x2CB+ (program config + 4 data words), grouped 0x2D5+ (swizzle config
        // + 4 data words), and Page 14 lighting LUT config 0x1C5 + data 0x1C8..0x1CB,
        // then trigger draw 1 with the same 0x22E value (1U).
        std::vector<uint32_t> fifoList;
        // Grouped 0x2C0..0x2C8 (extra = 8, 2 float32 vec4s at rows 10 and 11).
        fifoList.push_back(0x8000000AU);
        fifoList.push_back(0x808F02C0U);
        const std::array<uint32_t, 8> floatWords{
            std::bit_cast<uint32_t>(4.0F), std::bit_cast<uint32_t>(3.0F),
            std::bit_cast<uint32_t>(2.0F), std::bit_cast<uint32_t>(1.0F),
            std::bit_cast<uint32_t>(8.0F), std::bit_cast<uint32_t>(7.0F),
            std::bit_cast<uint32_t>(6.0F), std::bit_cast<uint32_t>(5.0F)};
        fifoList.insert(fifoList.end(), floatWords.begin(), floatWords.end());
        // Grouped 0x2CB..0x2CF (extra = 4, program words at offset 20).
        fifoList.push_back(20U);
        fifoList.push_back(0x804F02CBU);
        fifoList.insert(fifoList.end(), {0x11111111U, 0x22222222U, 0x33333333U, 0x44444444U});
        // Grouped 0x2D5..0x2D9 (extra = 4, swizzle words at offset 30).
        fifoList.push_back(30U);
        fifoList.push_back(0x804F02D5U);
        fifoList.insert(fifoList.end(), {0x55555555U, 0x66666666U, 0x77777777U, 0x88888888U});
        // Page 14 lighting LUT config 0x1C5 + grouped data 0x1C8..0x1CB.
        fifoList.push_back((2U << 8U) | 5U);
        fifoList.push_back(0x000F01C5U);
        fifoList.push_back(0x00000A01U);
        fifoList.push_back(0x803F01C8U);
        fifoList.insert(fifoList.end(), {0x00000A02U, 0x00000A03U, 0x00000A04U});
        fifoList.push_back(0U); // align to 8-byte command boundary
        // Trigger draw 1 with unchanged value 1U.
        fifoList.push_back(1U);
        fifoList.push_back(0x000F022EU);

        Sm3dlNativeGame::Sm3dlGspCommandPacket fifoCmd{};
        fifoCmd.Control = 1U;
        fifoCmd.Parameters[0] = 0x14002000U;
        fifoCmd.Parameters[1] = static_cast<uint32_t>(fifoList.size() * sizeof(uint32_t));
        Require(fastFe->SubmitGspCommand(fifoCmd, fifoList, &err) &&
                    refFe->SubmitGspCommand(fifoCmd, fifoList, &err),
                err);
        Require(fastSink.Draws.size() == 2U && refSink.Draws.size() == 2U,
                "FIFO upload test did not submit draw 1");
        Require(fastFe->PagedRegisterCopyBytes() == regCopyBytesBefore &&
                    fastSink.Draws[1].Registers.PageSlot(14U) == page14Before &&
                    fastSink.Draws[1].Registers.PageSlot(22U) == 0U,
                "grouped 0x2C0+/0x2CB+/0x2D5+ and Page 14 FIFO writes must not dirty Page 14 or Page 22");
        Require(fastFe->ReadPicaRegister(0x2C0U) == (0x80000000U | 12U) &&
                    fastFe->ReadPicaRegister(0x2C1U) == floatWords[0] &&
                    fastFe->ReadPicaRegister(0x2C8U) == floatWords[7] &&
                    fastFe->ReadPicaRegister(0x2CBU) == 24U &&
                    fastFe->ReadPicaRegister(0x2CCU) == 0x11111111U &&
                    fastFe->ReadPicaRegister(0x2CFU) == 0x44444444U &&
                    fastFe->ReadPicaRegister(0x2D5U) == 34U &&
                    fastFe->ReadPicaRegister(0x2D6U) == 0x55555555U &&
                    fastFe->ReadPicaRegister(0x2D9U) == 0x88888888U &&
                    fastFe->ReadPicaRegister(0x1C5U) == ((2U << 8U) | 9U) &&
                    fastFe->ReadPicaRegister(0x1C8U) == 0x00000A01U &&
                    fastFe->ReadPicaRegister(0x1CBU) == 0x00000A04U,
                "ReadPicaRegister() must return exact last written and auto-incremented FIFO words");
        Require(fastSink.Draws[1].Registers.BitEquals(refSink.Draws[1].Registers) &&
                    fastSink.Draws[1].VertexShader.FloatUniforms.BitEquals(
                        refSink.Draws[1].VertexShader.FloatUniforms) &&
                    fastSink.Draws[1].VertexShader.Program.Values() ==
                        refSink.Draws[1].VertexShader.Program.Values() &&
                    fastSink.Draws[1].VertexShader.Swizzles.Values() ==
                        refSink.Draws[1].VertexShader.Swizzles.Values() &&
                    fastSink.Draws[1].LightingLuts->PackedEntries ==
                        refSink.Draws[1].LightingLuts->PackedEntries,
                "grouped fast FIFO/jump path diverged from slow reference path");
        auto fastState = fastFe->CaptureState();
        auto refState = refFe->CaptureState();
        fastState.erase("diagnostic_history_enabled");
        refState.erase("diagnostic_history_enabled");
        Require(fastState.dump() == refState.dump(),
                "CaptureState() after FIFO side-table writes must match reference state");
        auto restoredFe = std::make_unique<Sm3dlNativeGame::Sm3dlNativePicaFrontend>();
        Require(restoredFe->RestoreState(fastFe->CaptureState(), &err), err);
        Require(restoredFe->ReadPicaRegister(0x2C0U) == (0x80000000U | 12U) &&
                    restoredFe->ReadPicaRegister(0x2C8U) == floatWords[7] &&
                    restoredFe->ReadPicaRegister(0x1C5U) == ((2U << 8U) | 9U) &&
                    restoredFe->ReadPicaRegister(0x1CBU) == 0x00000A04U,
                "RestoreState() must preserve FIFO side-table registers");
    }

    // Phase 54B: Opt-in FastVertexMul (exact RCP/RSQ/LG2/EX2 guards + default
    // byte-identity) and PositionOnly CFG backward-slicer + invariant gl_Position.
    {
        using nihstro::DestRegister;
        using nihstro::OpCode;
        using nihstro::RegisterType;
        using nihstro::SourceRegister;

        const auto v0 = SourceRegister::FromTypeAndIndex(RegisterType::Input, 0);
        const auto v1 = SourceRegister::FromTypeAndIndex(RegisterType::Input, 1);
        const auto c0 = SourceRegister::FromTypeAndIndex(RegisterType::FloatUniform, 0);
        const auto c1 = SourceRegister::FromTypeAndIndex(RegisterType::FloatUniform, 1);
        const auto c40 = SourceRegister::FromTypeAndIndex(RegisterType::FloatUniform, 40);
        const auto c50 = SourceRegister::FromTypeAndIndex(RegisterType::FloatUniform, 50);
        const auto c51 = SourceRegister::FromTypeAndIndex(RegisterType::FloatUniform, 51);
        const auto r0s = SourceRegister::FromTypeAndIndex(RegisterType::Temporary, 0);
        const auto r1s = SourceRegister::FromTypeAndIndex(RegisterType::Temporary, 1);
        const auto r2s = SourceRegister::FromTypeAndIndex(RegisterType::Temporary, 2);
        const auto r4s = SourceRegister::FromTypeAndIndex(RegisterType::Temporary, 4);
        const auto r9s = SourceRegister::FromTypeAndIndex(RegisterType::Temporary, 9);
        const auto r0d = DestRegister::FromTypeAndIndex(RegisterType::Temporary, 0);
        const auto r1d = DestRegister::FromTypeAndIndex(RegisterType::Temporary, 1);
        const auto r2d = DestRegister::FromTypeAndIndex(RegisterType::Temporary, 2);
        const auto r4d = DestRegister::FromTypeAndIndex(RegisterType::Temporary, 4);
        const auto r9d = DestRegister::FromTypeAndIndex(RegisterType::Temporary, 9);
        const auto o0d = DestRegister::FromTypeAndIndex(RegisterType::Output, 0);
        const auto o1d = DestRegister::FromTypeAndIndex(RegisterType::Output, 1);
        const auto o2d = DestRegister::FromTypeAndIndex(RegisterType::Output, 2);

        // (1) FastVertexMul exact transcendental guards + default byte-identity.
        {
            Sm3dlNativeGame::Sm3dlPicaDrawPacket pkt{};
            pkt.Registers[0x4FU] = 1U;
            pkt.Registers[0x50U] = 0x03020100U; // o0 = position.xyzw
            pkt.Registers[0x2B9U] = 1U;
            pkt.Registers[0x2BDU] = 1U;
            pkt.VertexShader.Swizzles[0] = Swizzle(0xFU);
            pkt.VertexShader.SwizzleWordCount = 1U;
            auto& p = pkt.VertexShader.Program;
            p[0] = ArithmeticInstruction(OpCode::Id::RCP, r0d, v0, SourceRegister{0U}, 0U);
            p[1] = ArithmeticInstruction(OpCode::Id::RSQ, r1d, v0, SourceRegister{0U}, 0U);
            p[2] = ArithmeticInstruction(OpCode::Id::LG2, r2d, r0s, SourceRegister{0U}, 0U);
            p[3] = ArithmeticInstruction(OpCode::Id::EX2, r4d, r2s, SourceRegister{0U}, 0U);
            p[4] = ArithmeticInstruction(OpCode::Id::MIN, r0d, r0s, r1s, 0U);
            p[5] = ArithmeticInstruction(OpCode::Id::MAX, r1d, r0s, r4s, 0U);
            p[6] = ArithmeticInstruction(OpCode::Id::MUL, r2d, r1s, c0, 0U);
            p[7] = ArithmeticInstruction(OpCode::Id::DP4, o0d, c1, r2s, 0U);
            p[8] = TrivialInstruction(OpCode::Id::END);
            pkt.VertexShader.ProgramWordCount = 9U;

            Sm3dlNativeGame::Sm3dlPicaDecodedDrawState st{};
            Require(Sm3dlNativeGame::DecodeSm3dlPicaDrawState(pkt, st, &error), error);

            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader legacyVs;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(pkt, st, legacyVs, &error), error);
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader defaultOptVs;
            Sm3dlNativeGame::Sm3dlPicaVertexShaderGenOptions defOpts{};
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(pkt, st, defaultOptVs, defOpts, &error),
                    error);
            Require(legacyVs.Source == defaultOptVs.Source && legacyVs.StateKey == defaultOptVs.StateKey,
                    "Phase 54B: default VertexShaderGenOptions must stay 100% byte-identical to legacy");
            Require(legacyVs.Source.find("sanitize_mul(") != std::string::npos &&
                        legacyVs.Source.find("invariant gl_Position;") == std::string::npos,
                    "Phase 54B: legacy vertex shader must keep sanitize_mul and omit invariant gl_Position");

            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader fastVs;
            Sm3dlNativeGame::Sm3dlPicaVertexShaderGenOptions fastOpts{};
            fastOpts.FastVertexMul = true;
            fastOpts.EmitInvariantPosition = true;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(pkt, st, fastVs, fastOpts, &error),
                    error);
            Require(fastVs.Source.find("sanitize_mul(") == std::string::npos,
                    "Phase 54B: FastVertexMul must replace sanitize_mul with IEEE multiply");
            Require(fastVs.Source.find("invariant gl_Position;") != std::string::npos,
                    "Phase 54B: EmitInvariantPosition must emit invariant gl_Position;");
            Require(fastVs.Source.find("!= 0.0) ? (1.0 / ") != std::string::npos &&
                        fastVs.Source.find("> 0.0) ? inversesqrt(") != std::string::npos &&
                        fastVs.Source.find("> 0.0) ? log2(") != std::string::npos &&
                        fastVs.Source.find(": -1.0e30)") != std::string::npos &&
                        fastVs.Source.find("exp2(min(") != std::string::npos &&
                        fastVs.Source.find("126.0))") != std::string::npos,
                    "Phase 54B: FastVertexMul must emit exact RCP/RSQ/LG2(-1e30)/EX2(min(x,126)) guards");
            Require(fastVs.SourceIdentity != legacyVs.SourceIdentity && fastVs.SourceIdentity.Available(),
                    "Phase 54B: FastVertexMul must produce a distinct SourceIdentity");
        }

        // (2) PositionOnly CFG backward-slicer: strips dead color/texcoord/IFU/CALL/RSQ
        //     while preserving MOVA, LOOP, live CALL, live IFU, live IFC, and full-program
        //     AnalyzeMayBeInf taint on live RSQ -> MUL; paired with invariant gl_Position;.
        {
            Sm3dlNativeGame::Sm3dlPicaDrawPacket pkt{};
            pkt.Registers[0x4FU] = 3U;
            pkt.Registers[0x50U] = 0x03020100U; // o0 = position.xyzw
            pkt.Registers[0x51U] = 0x0B0A0908U; // o1 = color.rgba
            pkt.Registers[0x52U] = 0x1F1F0D0CU; // o2 = texcoord0.xy
            pkt.Registers[0x2B9U] = 2U;
            pkt.Registers[0x2BDU] = 7U;
            pkt.VertexShader.Swizzles[0] = Swizzle(0xFU);
            pkt.VertexShader.SwizzleWordCount = 1U;
            auto& p = pkt.VertexShader.Program;
            // 0: MOVA v0 (live for addr-indexed DP4 at 2)
            p[0] = MovaInstruction(v0, 0U);
            // 1: LOOP i0 -> end pc 2
            nihstro::Instruction loopInsn{0U};
            loopInsn.opcode = OpCode::Id::LOOP;
            loopInsn.flow_control.dest_offset = 2U;
            loopInsn.flow_control.int_uniform_id = 0U;
            p[1] = loopInsn.hex;
            // 2: DP4 r0, c0[a0.x], v0 (live)
            p[2] = ArithmeticInstruction(OpCode::Id::DP4, r0d, c0, v0, 0U, 1U);
            // 3: IFU b0 else=5 num=0 (live for r0 -> o0)
            p[3] = UniformBranchInstruction(0U, 5U, 0U);
            // 4: CALL 15 len=2 (live position helper: RSQ r4, r0; MUL r0, r0, r4)
            p[4] = CallInstruction(15U, 2U);
            // 5: CMP c1, r0 (live for IFC at 6; c1 in 7-bit src1, r0 in 5-bit src2)
            nihstro::Instruction cmpInsn{0U};
            cmpInsn.opcode = OpCode::Id::CMP;
            cmpInsn.common.src1 = c1;
            cmpInsn.common.src2 = r0s;
            cmpInsn.common.operand_desc_id = 0U;
            cmpInsn.common.compare_op.x = nihstro::Instruction::Common::CompareOpType::LessThan;
            cmpInsn.common.compare_op.y = nihstro::Instruction::Common::CompareOpType::Equal;
            p[5] = cmpInsn.hex;
            // 6: IFC cond.x else=8 num=0 (live for o0)
            nihstro::Instruction ifcInsn{0U};
            ifcInsn.opcode = OpCode::Id::IFC;
            ifcInsn.flow_control.dest_offset = 8U;
            ifcInsn.flow_control.num_instructions = 0U;
            ifcInsn.flow_control.op = nihstro::Instruction::FlowControlType::JustX;
            ifcInsn.flow_control.refx = 1U;
            p[6] = ifcInsn.hex;
            // 7: ADD r0, c1, r0 (live; c1 in 7-bit src1)
            p[7] = ArithmeticInstruction(OpCode::Id::ADD, r0d, c1, r0s, 0U);
            // 8: MOV o0, r0 (live position output!)
            p[8] = ArithmeticInstruction(OpCode::Id::MOV, o0d, r0s, SourceRegister{0U}, 0U);
            // 9: dead RSQ + MUL writing o1 using c40 (c40 in 7-bit src1)
            p[9] = ArithmeticInstruction(OpCode::Id::RSQ, r9d, v1, SourceRegister{0U}, 0U);
            p[10] = ArithmeticInstruction(OpCode::Id::MUL, o1d, c40, r9s, 0U);
            // 11: dead CALL to color-only helper at 17 (reads c50)
            p[11] = CallInstruction(17U, 1U);
            // 12: dead IFU b1 else=14 num=0 writing only o2 using c51 (c51 in 7-bit src1)
            p[12] = UniformBranchInstruction(1U, 14U, 0U);
            p[13] = ArithmeticInstruction(OpCode::Id::MUL, o2d, c51, v1, 0U);
            // 14: END
            p[14] = TrivialInstruction(OpCode::Id::END);
            // 15..16: live position helper (RSQ r4, r0; MUL r0, r0, r4)
            p[15] = ArithmeticInstruction(OpCode::Id::RSQ, r4d, r0s, SourceRegister{0U}, 0U);
            p[16] = ArithmeticInstruction(OpCode::Id::MUL, r0d, r0s, r4s, 0U);
            // 17: dead color helper (MOV o1, c50)
            p[17] = ArithmeticInstruction(OpCode::Id::MOV, o1d, c50, SourceRegister{0U}, 0U);
            pkt.VertexShader.ProgramWordCount = 18U;

            Sm3dlNativeGame::Sm3dlPicaDecodedDrawState st{};
            Require(Sm3dlNativeGame::DecodeSm3dlPicaDrawState(pkt, st, &error), error);

            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader unslicedPos;
            Sm3dlNativeGame::Sm3dlPicaVertexShaderGenOptions unslicedOpts{};
            unslicedOpts.PositionOnly = true;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(pkt, st, unslicedPos, unslicedOpts, &error),
                    error);
            Require(unslicedPos.Source.find("uniforms.f[40]") != std::string::npos &&
                        unslicedPos.Source.find("uniforms.f[50]") != std::string::npos &&
                        unslicedPos.Source.find("uniforms.f[51]") != std::string::npos,
                    "Phase 54B baseline: unsliced PositionOnly keeps dead uniform fetches");

            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader slicedAcc;
            Sm3dlNativeGame::Sm3dlPicaVertexShaderGenOptions slicedAccOpts{};
            slicedAccOpts.PositionOnly = true;
            slicedAccOpts.SlicePositionOnly = true;
            slicedAccOpts.EmitInvariantPosition = true;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(pkt, st, slicedAcc, slicedAccOpts, &error),
                    error);
            Require(slicedAcc.Source.find("invariant gl_Position;") != std::string::npos,
                    "Phase 54B: sliced PositionOnly must emit invariant gl_Position;");
            Require(slicedAcc.Source.find("uniforms.f[40]") == std::string::npos &&
                        slicedAcc.Source.find("uniforms.f[50]") == std::string::npos &&
                        slicedAcc.Source.find("uniforms.f[51]") == std::string::npos &&
                        slicedAcc.Source.find("(uniforms.b & 2u)") == std::string::npos,
                    "Phase 54B: PositionOnly CFG slicer must strip dead color/texcoord ops, CALL, and IFU b1");
            Require(slicedAcc.Source.find("(uniforms.b & 1u)") != std::string::npos &&
                        slicedAcc.Source.find("address_registers") != std::string::npos &&
                        slicedAcc.Source.find("uniforms.i[0]") != std::string::npos &&
                        slicedAcc.Source.find("sanitize_mul(") != std::string::npos,
                    "Phase 54B: PositionOnly CFG slicer must preserve MOVA, LOOP, live IFU/CALL, and live RSQ sanitize_mul");

            // Blueprint generation path must match direct generation path byte-for-byte.
            auto bp = Sm3dlNativeGame::BuildSm3dlPicaVertexShaderBlueprint(pkt, st, 0U, 0U, false);
            Require(bp != nullptr, "Phase 54B: blueprint build failed");
            Sm3dlNativeGame::Sm3dlPicaVertexBlueprintGenOptions bpOpts{};
            bpOpts.PositionOnly = true;
            bpOpts.SlicePositionOnly = true;
            bpOpts.EmitInvariantPosition = true;
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader bpSliced;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShaderFromBlueprint(*bp, bpOpts, bpSliced, &error),
                    error);
            Require(bpSliced.Source == slicedAcc.Source,
                    "Phase 54B: blueprint sliced PositionOnly GLSL must match direct generator");

            // FastVertexMul + SlicePositionOnly together drop sanitize_mul too and stay distinct.
            bpOpts.FastVertexMul = true;
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader bpFastSliced;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShaderFromBlueprint(*bp, bpOpts, bpFastSliced, &error),
                    error);
            Require(bpFastSliced.Source.find("sanitize_mul(") == std::string::npos &&
                        bpFastSliced.Source.find("uniforms.f[40]") == std::string::npos &&
                        bpFastSliced.Source.find("invariant gl_Position;") != std::string::npos &&
                        bpFastSliced.SourceIdentity != bpSliced.SourceIdentity,
                    "Phase 54B: combined FastVertexMul + SlicePositionOnly must strip both sanitize_mul and dead ops");

            // (3) Clean bail-out on SETEMIT: slicer must fall back cleanly to unsliced.
            Sm3dlNativeGame::Sm3dlPicaDrawPacket brkPkt = pkt;
            nihstro::Instruction setEmitInsn{0U};
            setEmitInsn.opcode = OpCode::Id::SETEMIT;
            brkPkt.VertexShader.Program[2] = setEmitInsn.hex;
            Sm3dlNativeGame::Sm3dlPicaDecodedDrawState brkSt{};
            Require(Sm3dlNativeGame::DecodeSm3dlPicaDrawState(brkPkt, brkSt, &error), error);
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader brkSliced;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(brkPkt, brkSt, brkSliced, slicedAccOpts, &error),
                    error);
            Require(brkSliced.Source.find("uniforms.f[40]") != std::string::npos &&
                        brkSliced.Source.find("invariant gl_Position;") != std::string::npos,
                    "Phase 54B: SETEMIT bail-out must fall back cleanly to unsliced body while keeping invariant gl_Position;");
        }
    }

    std::cout << "sm3dl_native_pica_frontend_tests: ok\n";
    return 0;
}
