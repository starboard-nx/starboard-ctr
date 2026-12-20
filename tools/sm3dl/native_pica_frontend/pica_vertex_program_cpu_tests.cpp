// Host test of the CPU PICA vertex program evaluator with hand-assembled
// programs (pica_vertex_program_test_assembler.h). No game data is involved.

#include "pica_vertex_program_cpu.h"
#include "pica_vertex_program_test_assembler.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace PicaVertexProgramTestAssembler;
using Sm3dlNativeGame::EvaluatePicaVertexProgramOnCpu;
using Sm3dlNativeGame::PicaVertexProgramCpuInput;
using Sm3dlNativeGame::PicaVertexProgramCpuResult;
using Vec4 = std::array<float, 4>;

std::string gSection;

[[noreturn]] void Fail(std::string_view message) {
    std::cerr << "sm3dl_pica_vertex_program_cpu_tests: [" << gSection << "] " << message << '\n';
    std::exit(1);
}

void Require(bool condition, std::string_view message) {
    if (!condition) Fail(message);
}

void RequireVector(const Vec4& actual, const Vec4& expected, std::string_view message) {
    for (size_t index = 0; index < 4U; ++index) {
        const bool same = actual[index] == expected[index] ||
                          (std::isnan(actual[index]) && std::isnan(expected[index]));
        if (!same) {
            std::cerr << "  got (" << actual[0] << ", " << actual[1] << ", " << actual[2] << ", " << actual[3]
                      << ") expected (" << expected[0] << ", " << expected[1] << ", " << expected[2] << ", "
                      << expected[3] << ")\n";
            Fail(message);
        }
    }
}

struct Shader {
    std::vector<uint32_t> Code;
    std::vector<uint32_t> Descriptors;
    std::array<Vec4, 96> Floats{};
    std::array<std::array<uint8_t, 4>, 4> Integers{};
    std::array<bool, 16> Booleans{};
    std::array<Vec4, 16> Inputs{};
    uint32_t EntryPoint = 0;

    uint32_t Desc(std::string_view mask, std::string_view source1 = "xyzw", std::string_view source2 = "xyzw",
                  std::string_view source3 = "xyzw") {
        Descriptors.push_back(Descriptor(mask, source1, source2, source3));
        return static_cast<uint32_t>(Descriptors.size() - 1U);
    }

    [[nodiscard]] PicaVertexProgramCpuResult Run() const {
        PicaVertexProgramCpuInput input;
        input.Program = Code;
        input.Swizzles = Descriptors;
        input.FloatUniforms = &Floats;
        input.IntegerUniforms = &Integers;
        input.BooleanUniforms = &Booleans;
        input.EntryPoint = EntryPoint;
        return EvaluatePicaVertexProgramOnCpu(input, Inputs);
    }
};

constexpr Vec4 kOnes{1.0F, 1.0F, 1.0F, 1.0F};
constexpr Vec4 kZeros{0.0F, 0.0F, 0.0F, 0.0F};

void TestEncoders() {
    gSection = "encoders";
    // The two selector examples 3dbrew gives.
    Require(Selector("xyzw") == 0x1BU, "selector xyzw is not 0x1B");
    Require(Selector("yyyy") == 0x55U, "selector yyyy is not 0x55");
    // Well-known words of real shader binaries.
    Require(F2(END, 0, 0) == 0x88000000U, "END is not 0x88000000");
    Require(F2(NOP, 0, 0) == 0x84000000U, "NOP is not 0x84000000");
    // Identity descriptor writing all components: mask 0xF, three xyzw selectors.
    Require(Descriptor("xyzw") == (0xFU | (0x1BU << 5U) | (0x1BU << 14U) | (0x1BU << 23U)),
            "identity descriptor encoding is wrong");
}

void TestBinaryArithmetic() {
    gSection = "binary arithmetic";
    Shader shader;
    shader.Inputs[0] = {1.0F, 2.0F, 3.0F, 4.0F};
    shader.Inputs[1] = {0.5F, -2.0F, 8.0F, 0.25F};
    shader.Floats[0] = {10.0F, 20.0F, 30.0F, 40.0F};
    shader.Floats[1] = {1.0F, 3.0F, 3.0F, 0.0F};
    const uint32_t all = shader.Desc("xyzw");
    shader.Code = {
        F1(ADD, O(0), V(0), V(1), all),
        F1(MUL, O(1), V(0), V(1), all),
        F1(DP3, O(2), V(0), V(1), all),
        F1(DP4, O(3), V(0), V(1), all),
        F1(DPH, O(4), V(0), V(1), all),
        F1i(DPHI, O(5), V(0), C(0), all),
        F1(DST, O(6), V(0), V(1), all),
        F1i(DSTI, O(7), V(0), C(0), all),
        F1(SGE, O(8), V(0), V(1), all),
        F1(SLT, O(9), V(0), V(1), all),
        F1i(SGEI, O(10), V(0), C(1), all),
        F1i(SLTI, O(11), V(0), C(1), all),
        F1(MAX, O(12), V(0), V(1), all),
        F1(MIN, O(13), V(0), V(1), all),
        Mad(O(14), V(0), C(0), V(1), all),
        Madi(O(15), V(0), V(1), C(0), all),
        F2(END, 0, 0),
    };
    const auto result = shader.Run();
    Require(result.Completed, "program did not complete");
    RequireVector(result.Outputs[0], {1.5F, 0.0F, 11.0F, 4.25F}, "ADD");
    RequireVector(result.Outputs[1], {0.5F, -4.0F, 24.0F, 1.0F}, "MUL");
    RequireVector(result.Outputs[2], {20.5F, 20.5F, 20.5F, 20.5F}, "DP3");
    RequireVector(result.Outputs[3], {21.5F, 21.5F, 21.5F, 21.5F}, "DP4");
    RequireVector(result.Outputs[4], {20.75F, 20.75F, 20.75F, 20.75F}, "DPH");
    RequireVector(result.Outputs[5], {180.0F, 180.0F, 180.0F, 180.0F}, "DPHI");
    RequireVector(result.Outputs[6], {1.0F, -4.0F, 3.0F, 0.25F}, "DST");
    RequireVector(result.Outputs[7], {1.0F, 40.0F, 3.0F, 40.0F}, "DSTI");
    RequireVector(result.Outputs[8], {1.0F, 1.0F, 0.0F, 1.0F}, "SGE");
    RequireVector(result.Outputs[9], {0.0F, 0.0F, 1.0F, 0.0F}, "SLT");
    RequireVector(result.Outputs[10], {1.0F, 0.0F, 1.0F, 1.0F}, "SGEI");
    RequireVector(result.Outputs[11], {0.0F, 1.0F, 0.0F, 0.0F}, "SLTI");
    RequireVector(result.Outputs[12], {1.0F, 2.0F, 8.0F, 4.0F}, "MAX");
    RequireVector(result.Outputs[13], {0.5F, -2.0F, 3.0F, 0.25F}, "MIN");
    RequireVector(result.Outputs[14], {10.5F, 38.0F, 98.0F, 160.25F}, "MAD");
    RequireVector(result.Outputs[15], {10.5F, 16.0F, 54.0F, 41.0F}, "MADI");
}

void TestUnaryArithmetic() {
    gSection = "unary arithmetic";
    Shader shader;
    shader.Inputs[0] = {3.0F, 2.75F, -1.5F, 16.0F};
    shader.Inputs[1] = {16.0F, 99.0F, 99.0F, 99.0F};
    shader.Inputs[2] = {4.0F, 99.0F, 99.0F, 99.0F};
    const uint32_t all = shader.Desc("xyzw");
    shader.Code = {
        F1(EX2, O(0), V(0), 0, all),
        F1(LG2, O(1), V(1), 0, all),
        F1(FLR, O(2), V(0), 0, all),
        F1(RCP, O(3), V(2), 0, all),
        F1(RSQ, O(4), V(1), 0, all),
        F1(MOV, O(5), V(0), 0, all),
        F2(NOP, 0, 0),
        F1(MOV, R(7), V(0), 0, all),
        F1(MOV, O(6), R(7), 0, all),
        F2(END, 0, 0),
    };
    const auto result = shader.Run();
    Require(result.Completed, "program did not complete");
    RequireVector(result.Outputs[0], {8.0F, 8.0F, 8.0F, 8.0F}, "EX2 uses the first component for all");
    RequireVector(result.Outputs[1], {4.0F, 4.0F, 4.0F, 4.0F}, "LG2 uses the first component for all");
    RequireVector(result.Outputs[2], {3.0F, 2.0F, -2.0F, 16.0F}, "FLR");
    RequireVector(result.Outputs[3], {0.25F, 0.25F, 0.25F, 0.25F}, "RCP uses the first component for all");
    RequireVector(result.Outputs[4], {0.25F, 0.25F, 0.25F, 0.25F}, "RSQ uses the first component for all");
    RequireVector(result.Outputs[5], shader.Inputs[0], "MOV to an output");
    RequireVector(result.Outputs[6], shader.Inputs[0], "MOV through a temporary");
}

void TestOperandDescriptors() {
    gSection = "operand descriptors";
    Shader shader;
    shader.Inputs[0] = {1.0F, 2.0F, 3.0F, 4.0F};
    shader.Inputs[1] = {0.5F, -2.0F, 8.0F, 0.25F};
    shader.Floats[0] = {10.0F, 20.0F, 30.0F, 40.0F};
    const uint32_t all = shader.Desc("xyzw");
    const std::array<std::string_view, 7> masks{"x", "y", "z", "w", "xz", "yw", ""};
    for (uint32_t index = 0; index < masks.size(); ++index) {
        shader.Code.push_back(F1(MOV, O(index), C(0), 0, all));
        shader.Code.push_back(F1(MOV, O(index), V(0), 0, shader.Desc(masks[index])));
    }
    shader.Code.push_back(F1(MOV, O(7), V(0), 0, shader.Desc("xyzw", "-xyzw")));
    shader.Code.push_back(F1(ADD, O(8), V(0), V(1), shader.Desc("xyzw", "xyzw", "-xyzw")));
    shader.Code.push_back(Mad(O(9), V(0), C(0), V(1), shader.Desc("xyzw", "xyzw", "xyzw", "-xyzw")));
    shader.Code.push_back(F1(MOV, O(10), V(0), 0, shader.Desc("xyzw", "wzyx")));
    shader.Code.push_back(F1(ADD, O(11), V(0), V(1), shader.Desc("xyzw", "xxxx", "zxwy")));
    shader.Code.push_back(Mad(O(12), V(0), C(0), V(1), shader.Desc("xyzw", "yyyy", "xyzw", "wzyx")));
    shader.Code.push_back(Mad(O(13), V(0), C(0), V(1), shader.Desc("xyzw", "xyzw", "-zzzz", "xyzw")));
    // A selector also applies to the operands of a dot product, whatever the mask.
    shader.Code.push_back(F1(DP3, O(14), V(0), V(1), shader.Desc("y", "wzyx", "xyzw")));
    shader.Code.push_back(F1(ADD, O(15), V(0), V(1), shader.Desc("xw", "-yzwx", "-wwxx")));
    shader.Code.push_back(F2(END, 0, 0));
    const auto result = shader.Run();
    Require(result.Completed, "program did not complete");
    RequireVector(result.Outputs[0], {1.0F, 20.0F, 30.0F, 40.0F}, "mask x");
    RequireVector(result.Outputs[1], {10.0F, 2.0F, 30.0F, 40.0F}, "mask y");
    RequireVector(result.Outputs[2], {10.0F, 20.0F, 3.0F, 40.0F}, "mask z");
    RequireVector(result.Outputs[3], {10.0F, 20.0F, 30.0F, 4.0F}, "mask w");
    RequireVector(result.Outputs[4], {1.0F, 20.0F, 3.0F, 40.0F}, "mask xz");
    RequireVector(result.Outputs[5], {10.0F, 2.0F, 30.0F, 4.0F}, "mask yw");
    RequireVector(result.Outputs[6], {10.0F, 20.0F, 30.0F, 40.0F}, "empty mask");
    RequireVector(result.Outputs[7], {-1.0F, -2.0F, -3.0F, -4.0F}, "source 1 negation");
    RequireVector(result.Outputs[8], {0.5F, 4.0F, -5.0F, 3.75F}, "source 2 negation");
    RequireVector(result.Outputs[9], {9.5F, 42.0F, 82.0F, 159.75F}, "source 3 negation");
    RequireVector(result.Outputs[10], {4.0F, 3.0F, 2.0F, 1.0F}, "source 1 selector");
    RequireVector(result.Outputs[11], {9.0F, 1.5F, 1.25F, -1.0F}, "source 2 selector");
    RequireVector(result.Outputs[12], {20.25F, 48.0F, 58.0F, 80.5F}, "source 3 selector");
    RequireVector(result.Outputs[13], {-29.5F, -62.0F, -82.0F, -119.75F}, "source 2 selector with negation in MAD");
    // (4, 3, 2) . (0.5, -2, 8) = 2 - 6 + 16
    RequireVector(result.Outputs[14], {0.0F, 12.0F, 0.0F, 0.0F}, "DP3 with a selector and a one-component mask");
    // -(2, 3, 4, 1) + -(0.25, 0.25, 0.5, 0.5), written to x and w only
    RequireVector(result.Outputs[15], {-2.25F, 0.0F, 0.0F, -1.5F}, "selectors, negations and mask together");
}

void TestDescriptorIdWidth() {
    gSection = "descriptor id width";
    // Format 1 has a 7-bit descriptor id, format 5 a 5-bit one.
    Shader shader;
    shader.Inputs[0] = {1.0F, 2.0F, 3.0F, 4.0F};
    shader.Floats[0] = {10.0F, 20.0F, 30.0F, 40.0F};
    shader.Descriptors.assign(128U, Descriptor(""));
    shader.Descriptors[127] = Descriptor("xyzw", "wzyx");
    shader.Descriptors[31] = Descriptor("xyzw", "xyzw", "xyzw", "xxxx");
    shader.Code = {
        F1(MOV, O(0), V(0), 0, 127U),
        Mad(O(1), V(0), C(0), V(0), 31U),
        F2(END, 0, 0),
    };
    const auto result = shader.Run();
    Require(result.Completed, "program did not complete");
    RequireVector(result.Outputs[0], {4.0F, 3.0F, 2.0F, 1.0F}, "format 1 descriptor id 127");
    RequireVector(result.Outputs[1], {11.0F, 41.0F, 91.0F, 161.0F}, "format 5 descriptor id 31");
}

std::array<Vec4, 96> NumberedUniforms() {
    std::array<Vec4, 96> uniforms{};
    for (size_t index = 0; index < uniforms.size(); ++index) {
        const float value = static_cast<float>(index);
        uniforms[index] = {value, value + 0.5F, -value, 100.0F + value};
    }
    return uniforms;
}

void TestRelativeAddressing() {
    gSection = "relative addressing";
    const auto uniforms = NumberedUniforms();
    {
        Shader shader;
        shader.Floats = uniforms;
        shader.Inputs[0] = {3.0F, 5.0F, 0.0F, 0.0F};
        shader.Inputs[1] = {2.9F, -1.9F, 0.0F, 0.0F};
        shader.Inputs[5] = {23.0F, 23.0F, 0.0F, 200.0F};
        shader.Inputs[6] = kOnes;
        const uint32_t all = shader.Desc("xyzw");
        const uint32_t xy = shader.Desc("xy");
        const uint32_t xOnly = shader.Desc("x");
        const uint32_t yOnly = shader.Desc("y");
        shader.Code = {
            F1(MOVA, 0, V(0), 0, xy),
            F1(MOV, O(0), C(10), 0, all, A0X),
            F1(MOV, O(1), C(10), 0, all, A0Y),
            F1(MOV, O(2), C(10), 0, all, NoIndex),
            // The index only applies to float uniforms.
            F1(MOV, O(3), V(0), 0, all, A0X),
            // Format 1i: the index applies to source 2.
            F1i(SGEI, O(4), V(5), C(20), all, A0X),
            // Format 5: source 2. Format 5i: source 3.
            Mad(O(5), V(6), C(30), R(0), all, A0X),
            Madi(O(6), V(6), R(0), C(30), all, A0Y),
            // MOVA truncates and respects the mask.
            F1(MOVA, 0, V(1), 0, xOnly),
            F1(MOV, O(7), C(10), 0, all, A0X),
            F1(MOV, O(8), C(10), 0, all, A0Y),
            F1(MOVA, 0, V(1), 0, yOnly),
            F1(MOV, O(9), C(10), 0, all, A0X),
            F1(MOV, O(10), C(10), 0, all, A0Y),
            F2(END, 0, 0),
        };
        const auto result = shader.Run();
        Require(result.Completed, "program did not complete");
        RequireVector(result.Outputs[0], uniforms[13], "c10[a0.x], a0.x = 3");
        RequireVector(result.Outputs[1], uniforms[15], "c10[a0.y], a0.y = 5");
        RequireVector(result.Outputs[2], uniforms[10], "c10 without an index");
        RequireVector(result.Outputs[3], shader.Inputs[0], "an input register ignores the index");
        RequireVector(result.Outputs[4], {1.0F, 0.0F, 1.0F, 1.0F}, "SGEI with c20[a0.x] = c23");
        RequireVector(result.Outputs[5], uniforms[33], "MAD source 2 c30[a0.x]");
        RequireVector(result.Outputs[6], uniforms[35], "MADI source 3 c30[a0.y]");
        RequireVector(result.Outputs[7], uniforms[12], "MOVA truncates 2.9 to 2");
        RequireVector(result.Outputs[8], uniforms[15], "MOVA with mask x keeps a0.y");
        RequireVector(result.Outputs[9], uniforms[12], "MOVA with mask y keeps a0.x");
        RequireVector(result.Outputs[10], uniforms[9], "MOVA truncates -1.9 to -1");
    }
    {
        // Out-of-range behaviour (3dbrew, "Relative addressing").
        Shader shader;
        shader.Floats = uniforms;
        shader.Inputs[0] = {200.0F, -300.0F, 0.0F, 0.0F};
        shader.Inputs[1] = {100.0F, -20.0F, 0.0F, 0.0F};
        shader.Inputs[2] = {127.0F, -128.0F, 0.0F, 0.0F};
        const uint32_t all = shader.Desc("xyzw");
        const uint32_t xy = shader.Desc("xy");
        shader.Code = {
            F1(MOVA, 0, V(0), 0, xy),
            F1(MOV, O(0), C(10), 0, all, A0X),
            F1(MOV, O(1), C(10), 0, all, A0Y),
            F1(MOVA, 0, V(1), 0, xy),
            F1(MOV, O(2), C(10), 0, all, A0X),
            F1(MOV, O(3), C(10), 0, all, A0Y),
            F1(MOVA, 0, V(2), 0, xy),
            F1(MOV, O(4), C(5), 0, all, A0X),
            F1(MOV, O(5), C(40), 0, all, A0Y),
            F2(END, 0, 0),
        };
        const auto result = shader.Run();
        Require(result.Completed, "program did not complete");
        RequireVector(result.Outputs[0], uniforms[10], "offset 200 is outside a byte and is not applied");
        RequireVector(result.Outputs[1], uniforms[10], "offset -300 is outside a byte and is not applied");
        RequireVector(result.Outputs[2], kOnes, "index 110 reads ones");
        RequireVector(result.Outputs[3], kOnes, "index -10 masks to 118 and reads ones");
        RequireVector(result.Outputs[4], uniforms[4], "index 132 masks to 4");
        RequireVector(result.Outputs[5], uniforms[40], "index -88 masks to 40");
    }
}

void TestLoops() {
    gSection = "loops";
    const auto uniforms = NumberedUniforms();
    {
        Shader shader;
        shader.Floats = uniforms;
        shader.Integers[2] = {3U, 2U, 4U, 0U};   // 4 iterations, aL = 2, 6, 10, 14
        shader.Integers[1] = {0U, 7U, 9U, 0U};   // 1 iteration, aL = 7
        const uint32_t all = shader.Desc("xyzw");
        shader.Code = {
            F3(LOOP, 1, 0, 2),
            F1(ADD, R(0), C(0), R(0), all, AL),
            F1(MOV, O(0), R(0), 0, all),
            F1(MOV, O(1), C(0), 0, all, AL),
            F3(LOOP, 5, 0, 1),
            F1(ADD, R(1), C(0), R(1), all, AL),
            F1(MOV, O(2), R(1), 0, all),
            F1(MOV, O(3), C(0), 0, all, AL),
            F2(END, 0, 0),
        };
        const auto result = shader.Run();
        Require(result.Completed, "program did not complete");
        // c2 + c6 + c10 + c14
        RequireVector(result.Outputs[0], {32.0F, 34.0F, -32.0F, 432.0F}, "LOOP runs INT.x + 1 times from INT.y by INT.z");
        RequireVector(result.Outputs[1], uniforms[18], "aL is valid after the loop (14 + 4)");
        RequireVector(result.Outputs[2], uniforms[7], "a count of 0 runs the body once");
        RequireVector(result.Outputs[3], uniforms[16], "aL after the second loop (7 + 9)");
    }
    {
        // Nested: the outer counter is back after the inner loop. Azahar's
        // interpreter comment says the same ("restore previous value"), but
        // its code saves the inner start value instead; this follows the
        // comment. Not confirmed on hardware by either source.
        Shader shader;
        shader.Floats = uniforms;
        shader.Integers[0] = {1U, 0U, 10U, 0U};   // outer: aL = 0, 10
        shader.Integers[1] = {2U, 1U, 1U, 0U};    // inner: aL = 1, 2, 3
        const uint32_t all = shader.Desc("xyzw");
        shader.Code = {
            F3(LOOP, 3, 0, 0),
            F3(LOOP, 2, 0, 1),
            F1(ADD, R(0), C(0), R(0), all, AL),
            F1(ADD, R(1), C(0), R(1), all, AL),
            F1(MOV, O(0), R(0), 0, all),
            F1(MOV, O(1), R(1), 0, all),
            F2(END, 0, 0),
        };
        const auto result = shader.Run();
        Require(result.Completed, "nested program did not complete");
        // 2 * (c1 + c2 + c3)
        RequireVector(result.Outputs[0], {12.0F, 15.0F, -12.0F, 612.0F}, "inner loop body ran 3 times per outer iteration");
        // c0 + c10
        RequireVector(result.Outputs[1], {10.0F, 11.0F, -10.0F, 210.0F}, "outer aL restored after the inner loop");
    }
}

void TestBreak() {
    gSection = "break";
    const auto uniforms = NumberedUniforms();
    {
        Shader shader;
        shader.Floats = uniforms;
        shader.Integers[0] = {9U, 0U, 1U, 0U};
        shader.Inputs[0] = kOnes;
        shader.Inputs[1] = {3.0F, 3.0F, 3.0F, 3.0F};
        const uint32_t all = shader.Desc("xyzw");
        shader.Code = {
            F3(LOOP, 3, 0, 0),
            F1(ADD, R(0), R(0), V(0), all),
            Cmp(R(0), V(1), GE, GE, all),
            F2(BREAKC, 0, 0, CondX, true, false),
            F1(MOV, O(0), R(0), 0, all),
            F1(MOV, O(1), C(0), 0, all, AL),
            F2(END, 0, 0),
        };
        const auto result = shader.Run();
        Require(result.Completed, "BREAKC program did not complete");
        RequireVector(result.Outputs[0], {3.0F, 3.0F, 3.0F, 3.0F}, "BREAKC left the loop in the third iteration");
        RequireVector(result.Outputs[1], uniforms[3], "aL is incremented once more when a loop is left by BREAKC");
    }
    {
        Shader shader;
        shader.Integers[0] = {9U, 0U, 1U, 0U};
        shader.Inputs[0] = kOnes;
        const uint32_t all = shader.Desc("xyzw");
        shader.Code = {
            F3(LOOP, 3, 0, 0),
            F1(ADD, R(0), R(0), V(0), all),
            F2(BREAK, 0, 0),
            F1(ADD, R(0), R(0), V(0), all),
            F1(MOV, O(0), R(0), 0, all),
            F2(END, 0, 0),
        };
        const auto result = shader.Run();
        Require(result.Completed, "BREAK program did not complete");
        RequireVector(result.Outputs[0], kOnes, "BREAK left the loop before the rest of the body");
    }
    {
        Shader shader;
        shader.Code = {F2(BREAK, 0, 0), F2(END, 0, 0)};
        Require(!shader.Run().Completed, "BREAK with no LOOP open must not complete");
    }
}

bool CompareOperator(uint32_t op, float a, float b) {
    switch (op) {
    case EQ: return a == b;
    case NE: return a != b;
    case LT: return a < b;
    case LE: return a <= b;
    case GT: return a > b;
    case GE: return a >= b;
    default: return true;   // 6 and 7: always true (3dbrew)
    }
}

void TestCompareOperators() {
    gSection = "compare operators";
    const std::array<float, 3> samples{1.0F, 2.0F, 3.0F};
    for (uint32_t opX = 0; opX < 8U; ++opX) {
        for (uint32_t opY = 0; opY < 8U; ++opY) {
            for (const float x : samples) {
                for (const float y : samples) {
                    Shader shader;
                    shader.Inputs[0] = {x, y, 0.0F, 0.0F};
                    shader.Inputs[1] = {2.0F, 2.0F, 0.0F, 0.0F};
                    shader.Inputs[2] = kOnes;
                    shader.Inputs[3] = {2.0F, 2.0F, 2.0F, 2.0F};
                    const uint32_t all = shader.Desc("xyzw");
                    shader.Code = {
                        Cmp(V(0), V(1), opX, opY, all),
                        F2(IFC, 3, 1, CondX, true, false),
                        F1(MOV, O(0), V(2), 0, all),
                        F1(MOV, O(0), V(3), 0, all),
                        F2(IFC, 6, 1, CondY, false, true),
                        F1(MOV, O(1), V(2), 0, all),
                        F1(MOV, O(1), V(3), 0, all),
                        F2(END, 0, 0),
                    };
                    const auto result = shader.Run();
                    Require(result.Completed, "program did not complete");
                    Require(result.Outputs[0][0] == (CompareOperator(opX, x, 2.0F) ? 1.0F : 2.0F),
                            "CMPX operator " + std::to_string(opX));
                    Require(result.Outputs[1][0] == (CompareOperator(opY, y, 2.0F) ? 1.0F : 2.0F),
                            "CMPY operator " + std::to_string(opY));
                }
            }
        }
    }
    {
        // CMP reads its operands through the descriptor and the index.
        Shader shader;
        shader.Floats = NumberedUniforms();
        shader.Inputs[0] = {2.0F, 0.0F, 0.0F, 0.0F};
        shader.Inputs[1] = {7.0F, -7.0F, 0.0F, 0.0F};
        shader.Inputs[2] = kOnes;
        const uint32_t all = shader.Desc("xyzw");
        shader.Code = {
            F1(MOVA, 0, V(0), 0, shader.Desc("x")),
            // c5[a0.x] = c7 = (7, 7.5, -7, 107): .xz == (7, -7)
            Cmp(C(5), V(1), EQ, EQ, shader.Desc("xyzw", "xzyw", "xyzw"), A0X),
            F2(IFC, 4, 0, CondAnd, true, true),
            F1(MOV, O(0), V(2), 0, all),
            F2(END, 0, 0),
        };
        const auto result = shader.Run();
        Require(result.Completed, "program did not complete");
        RequireVector(result.Outputs[0], kOnes, "CMP with a selector and an indexed uniform");
    }
}

bool ConditionValue(uint32_t condOp, bool refX, bool refY, bool cmpX, bool cmpY) {
    const bool x = cmpX == refX;
    const bool y = cmpY == refY;
    switch (condOp) {
    case CondOr: return x || y;
    case CondAnd: return x && y;
    case CondX: return x;
    default: return y;
    }
}

void TestConditionalFlow() {
    gSection = "IFC, CALLC, JMPC";
    for (uint32_t condOp = 0; condOp < 4U; ++condOp) {
        for (uint32_t bits = 0; bits < 16U; ++bits) {
            const bool refX = (bits & 1U) != 0U;
            const bool refY = (bits & 2U) != 0U;
            const bool cmpX = (bits & 4U) != 0U;
            const bool cmpY = (bits & 8U) != 0U;
            Shader shader;
            shader.Inputs[0] = {cmpX ? 1.0F : 0.0F, cmpY ? 1.0F : 0.0F, 0.0F, 0.0F};
            shader.Inputs[1] = kOnes;
            shader.Inputs[2] = {2.0F, 2.0F, 2.0F, 2.0F};
            const uint32_t all = shader.Desc("xyzw");
            shader.Code = {
                Cmp(V(0), V(1), EQ, EQ, all),
                F2(IFC, 3, 1, condOp, refX, refY),
                F1(MOV, O(0), V(1), 0, all),
                F1(MOV, O(0), V(2), 0, all),
                F2(CALLC, 9, 1, condOp, refX, refY),
                F2(JMPC, 7, 0, condOp, refX, refY),
                F1(MOV, O(2), V(1), 0, all),
                F2(END, 0, 0),
                F2(NOP, 0, 0),
                F1(MOV, O(1), V(1), 0, all),
            };
            const auto result = shader.Run();
            const bool expected = ConditionValue(condOp, refX, refY, cmpX, cmpY);
            const std::string label = "condop " + std::to_string(condOp) + " bits " + std::to_string(bits);
            Require(result.Completed, "program did not complete: " + label);
            Require(result.Outputs[0][0] == (expected ? 1.0F : 2.0F), "IFC " + label);
            Require(result.Outputs[1][0] == (expected ? 1.0F : 0.0F), "CALLC " + label);
            Require(result.Outputs[2][0] == (expected ? 0.0F : 1.0F), "JMPC " + label);
        }
    }
}

void TestUniformFlow() {
    gSection = "IFU, CALLU, JMPU";
    for (const bool value : {false, true}) {
        Shader shader;
        shader.Booleans[11] = value;
        shader.Booleans[3] = !value;
        shader.Inputs[1] = kOnes;
        shader.Inputs[2] = {2.0F, 2.0F, 2.0F, 2.0F};
        const uint32_t all = shader.Desc("xyzw");
        shader.Code = {
            F3(IFU, 2, 1, 11),
            F1(MOV, O(0), V(1), 0, all),
            F1(MOV, O(0), V(2), 0, all),
            F3(CALLU, 12, 1, 11),
            F3(JMPU, 6, 0, 11),          // jumps when b11 is true
            F1(MOV, O(2), V(1), 0, all),
            F3(JMPU, 8, 1, 11),          // bit 0 of NUM: jumps when b11 is false
            F1(MOV, O(3), V(1), 0, all),
            // An IFU with no else part.
            F3(IFU, 10, 0, 11),
            F1(MOV, O(4), V(1), 0, all),
            F2(END, 0, 0),
            F2(NOP, 0, 0),
            F1(MOV, O(1), V(1), 0, all),
        };
        const auto result = shader.Run();
        Require(result.Completed, "program did not complete");
        Require(result.Outputs[0][0] == (value ? 1.0F : 2.0F), "IFU");
        Require(result.Outputs[1][0] == (value ? 1.0F : 0.0F), "CALLU");
        Require(result.Outputs[2][0] == (value ? 0.0F : 1.0F), "JMPU");
        Require(result.Outputs[3][0] == (value ? 1.0F : 0.0F), "JMPU with the inverted test");
        Require(result.Outputs[4][0] == (value ? 1.0F : 0.0F), "IFU without else");
    }
}

void TestCalls() {
    gSection = "calls";
    {
        // Three nested calls, each with instructions after the inner call.
        Shader shader;
        shader.Inputs[1] = kOnes;
        const uint32_t all = shader.Desc("xyzw");
        shader.Code = {
            F2(CALL, 4, 3),
            F1(MOV, O(3), V(1), 0, all),
            F2(END, 0, 0),
            F2(NOP, 0, 0),
            F1(MOV, O(0), V(1), 0, all),      // 4: A
            F2(CALL, 8, 3),
            F1(MOV, O(4), V(1), 0, all),
            F2(NOP, 0, 0),
            F1(MOV, O(1), V(1), 0, all),      // 8: B
            F2(CALL, 12, 1),
            F1(MOV, O(5), V(1), 0, all),
            F2(NOP, 0, 0),
            F1(MOV, O(2), V(1), 0, all),      // 12: C
            F1(MOV, O(6), V(1), 0, all),      // 13: outside C, never reached
        };
        const auto result = shader.Run();
        Require(result.Completed, "nested calls did not complete");
        for (size_t index = 0; index < 6U; ++index) {
            Require(result.Outputs[index][0] == 1.0F, "nested call output " + std::to_string(index));
        }
        Require(result.Outputs[6][0] == 0.0F, "a call ran past its instruction count");
    }
    {
        // END inside the innermost call stops everything.
        Shader shader;
        shader.Inputs[1] = kOnes;
        const uint32_t all = shader.Desc("xyzw");
        shader.Code = {
            F2(CALL, 4, 3),
            F1(MOV, O(3), V(1), 0, all),
            F2(END, 0, 0),
            F2(NOP, 0, 0),
            F1(MOV, O(0), V(1), 0, all),      // 4: A
            F2(CALL, 8, 3),
            F1(MOV, O(4), V(1), 0, all),
            F2(NOP, 0, 0),
            F1(MOV, O(1), V(1), 0, all),      // 8: B
            F2(CALL, 12, 2),
            F1(MOV, O(5), V(1), 0, all),
            F2(NOP, 0, 0),
            F1(MOV, O(2), V(1), 0, all),      // 12: C
            F2(END, 0, 0),
        };
        const auto result = shader.Run();
        Require(result.Completed, "END in a nested call must complete the program");
        Require(result.Outputs[0][0] == 1.0F && result.Outputs[1][0] == 1.0F && result.Outputs[2][0] == 1.0F,
                "instructions before the nested END did not run");
        Require(result.Outputs[3][0] == 0.0F && result.Outputs[4][0] == 0.0F && result.Outputs[5][0] == 0.0F,
                "instructions after the nested END ran");
    }
    {
        // Calls that end on a call: two scopes close on the same instruction.
        Shader shader;
        shader.Inputs[1] = kOnes;
        const uint32_t all = shader.Desc("xyzw");
        shader.Code = {
            F2(CALL, 4, 2),
            F1(MOV, O(2), V(1), 0, all),
            F2(END, 0, 0),
            F2(NOP, 0, 0),
            F1(MOV, O(0), V(1), 0, all),      // 4: A
            F2(CALL, 8, 1),                   // last instruction of A
            F2(END, 0, 0),
            F2(NOP, 0, 0),
            F1(MOV, O(1), V(1), 0, all),      // 8: B
            F2(END, 0, 0),
        };
        const auto result = shader.Run();
        Require(result.Completed, "program did not complete");
        Require(result.Outputs[0][0] == 1.0F && result.Outputs[1][0] == 1.0F && result.Outputs[2][0] == 1.0F,
                "two call scopes closing together did not return to the first caller");
    }
    {
        // Four scopes closing on the same instruction: the fourth return is
        // lost and execution continues after the outermost range (3dbrew and
        // Azahar describe this as a hardware bug).
        Shader shader;
        shader.Inputs[1] = kOnes;
        const uint32_t all = shader.Desc("xyzw");
        shader.Code = {
            F2(CALL, 4, 1),                   // A = [4, 5)
            F1(MOV, O(0), V(1), 0, all),      // the lost return address
            F2(END, 0, 0),
            F2(NOP, 0, 0),
            F2(CALL, 8, 1),                   // 4: A, B = [8, 9)
            F1(MOV, O(1), V(1), 0, all),      // 5: after A's range
            F2(END, 0, 0),
            F2(NOP, 0, 0),
            F2(CALL, 12, 1),                  // 8: B, C = [12, 13)
            F2(END, 0, 0),
            F2(NOP, 0, 0),
            F2(NOP, 0, 0),
            F2(CALL, 16, 1),                  // 12: C, D = [16, 17)
            F2(END, 0, 0),
            F2(NOP, 0, 0),
            F2(NOP, 0, 0),
            F1(MOV, O(2), V(1), 0, all),      // 16: D
            F2(END, 0, 0),
        };
        const auto result = shader.Run();
        Require(result.Completed, "program did not complete");
        Require(result.Outputs[2][0] == 1.0F, "innermost call did not run");
        Require(result.Outputs[0][0] == 0.0F && result.Outputs[1][0] == 1.0F,
                "the fourth simultaneous return must be lost");
    }
}

void TestJumpsAndScopes() {
    gSection = "jumps and scopes";
    {
        // A jump out of an IF body goes where it says.
        Shader shader;
        shader.Inputs[0] = kOnes;
        const uint32_t all = shader.Desc("xyzw");
        shader.Code = {
            Cmp(V(0), V(0), EQ, EQ, all),
            F2(IFC, 5, 1, CondX, true, false),
            F1(MOV, O(0), V(0), 0, all),
            F2(JMPC, 7, 0, CondX, true, false),
            F1(MOV, O(1), V(0), 0, all),
            F1(MOV, O(2), V(0), 0, all),      // 5: else
            F1(MOV, O(3), V(0), 0, all),
            F1(MOV, O(4), V(0), 0, all),      // 7
            F2(END, 0, 0),
        };
        const auto result = shader.Run();
        Require(result.Completed, "program did not complete");
        Require(result.Outputs[0][0] == 1.0F && result.Outputs[4][0] == 1.0F, "jump target did not run");
        Require(result.Outputs[1][0] == 0.0F && result.Outputs[2][0] == 0.0F && result.Outputs[3][0] == 0.0F,
                "instructions skipped by the jump ran");
    }
    {
        // A jump on the last instruction of an IF body loses to the end of
        // the IF scope.
        Shader shader;
        shader.Inputs[0] = kOnes;
        const uint32_t all = shader.Desc("xyzw");
        shader.Code = {
            Cmp(V(0), V(0), EQ, EQ, all),
            F2(IFC, 4, 1, CondX, true, false),
            F1(MOV, O(0), V(0), 0, all),
            F2(JMPC, 6, 0, CondX, true, false),
            F1(MOV, O(1), V(0), 0, all),      // 4: else
            F1(MOV, O(2), V(0), 0, all),      // 5: after the IF
            F2(END, 0, 0),
        };
        const auto result = shader.Run();
        Require(result.Completed, "program did not complete");
        Require(result.Outputs[0][0] == 1.0F && result.Outputs[1][0] == 0.0F && result.Outputs[2][0] == 1.0F,
                "the end of an IF scope must win over a jump on its last instruction");
    }
    {
        // A backwards jump: a counted loop without LOOP.
        Shader shader;
        shader.Inputs[0] = kOnes;
        shader.Inputs[1] = {5.0F, 5.0F, 5.0F, 5.0F};
        const uint32_t all = shader.Desc("xyzw");
        shader.Code = {
            F1(ADD, R(0), R(0), V(0), all),
            Cmp(R(0), V(1), LT, LT, all),
            F2(JMPC, 0, 0, CondAnd, true, true),
            F1(MOV, O(0), R(0), 0, all),
            F2(END, 0, 0),
        };
        const auto result = shader.Run();
        Require(result.Completed, "program did not complete");
        RequireVector(result.Outputs[0], {5.0F, 5.0F, 5.0F, 5.0F}, "backwards JMPC");
    }
}

void TestEntryPointAndFailures() {
    gSection = "entry point and failures";
    {
        Shader shader;
        shader.Inputs[0] = kOnes;
        const uint32_t all = shader.Desc("xyzw");
        shader.Code = {
            F1(MOV, O(1), V(0), 0, all),
            F2(END, 0, 0),
            F1(MOV, O(0), V(0), 0, all),
            F2(END, 0, 0),
        };
        shader.EntryPoint = 2;
        const auto result = shader.Run();
        Require(result.Completed, "program did not complete");
        Require(result.Outputs[0][0] == 1.0F && result.Outputs[1][0] == 0.0F, "entry point was not used");
    }
    const auto notCompleted = [](std::vector<uint32_t> code, std::string_view message) {
        Shader shader;
        shader.Desc("xyzw");
        shader.Code = std::move(code);
        Require(!shader.Run().Completed, message);
    };
    notCompleted({F1(MOV, O(0), V(0), 0, 0)}, "a program without END must not complete");
    notCompleted({F1(LITP, O(0), V(0), 0, 0), F2(END, 0, 0)}, "LITP must not complete");
    notCompleted({F2(EMIT, 0, 0), F2(END, 0, 0)}, "EMIT must not complete");
    notCompleted({0x10U << 26U, F2(END, 0, 0)}, "unknown opcode 0x10 must not complete");
    notCompleted({0x1CU << 26U, F2(END, 0, 0)}, "unknown opcode 0x1C must not complete");
    notCompleted({F3(JMPU, 0, 1, 0)}, "an endless program must stop at the step budget");
    notCompleted({F2(JMPC, 100, 0, CondOr, false, false)}, "a jump outside the program must not complete");
    {
        Shader shader;
        shader.Code = {F2(END, 0, 0)};
        PicaVertexProgramCpuInput input;
        input.Program = shader.Code;
        Require(!EvaluatePicaVertexProgramOnCpu(input, shader.Inputs).Completed,
                "missing uniform tables must not complete");
        input.FloatUniforms = &shader.Floats;
        input.IntegerUniforms = &shader.Integers;
        input.BooleanUniforms = &shader.Booleans;
        Require(EvaluatePicaVertexProgramOnCpu(input, shader.Inputs).Completed, "END alone must complete");
        input.Program = {};
        Require(!EvaluatePicaVertexProgramOnCpu(input, shader.Inputs).Completed, "an empty program must not complete");
    }
    {
        // A descriptor id outside the table reads as 0: nothing is written.
        Shader shader;
        shader.Inputs[0] = kOnes;
        shader.Code = {F1(MOV, O(0), V(0), 0, 5), F2(END, 0, 0)};
        const auto result = shader.Run();
        Require(result.Completed, "program did not complete");
        RequireVector(result.Outputs[0], kZeros, "a missing descriptor must write nothing");
    }
}

void TestFloatRules() {
    gSection = "float rules";
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Shader shader;
    shader.Inputs[0] = {inf, 0.0F, nan, 0.0F};
    shader.Inputs[1] = {0.0F, -inf, 0.0F, nan};
    shader.Inputs[2] = {0.0F, nan, 0.0F, nan};
    shader.Inputs[3] = {nan, 0.0F, inf, 2.0F};
    shader.Inputs[4] = {1.0F, 2.0F, 3.0F, 4.0F};
    shader.Inputs[5] = {inf, 1.0F, 1.0F, 1.0F};
    shader.Inputs[6] = {0.0F, 1.0F, 1.0F, 1.0F};
    const uint32_t all = shader.Desc("xyzw");
    shader.Code = {
        F1(MUL, O(0), V(0), V(1), all),
        F1(MAX, O(1), V(2), V(3), all),
        F1(MIN, O(2), V(2), V(3), all),
        Madi(O(3), V(5), V(6), V(4), all),
        F1(DP4, O(4), V(5), V(6), all),
        F1(DP3, O(5), V(5), V(6), all),
        F1(RCP, O(6), V(6), 0, all),
        F2(END, 0, 0),
    };
    const auto result = shader.Run();
    Require(result.Completed, "program did not complete");
    RequireVector(result.Outputs[0], {0.0F, 0.0F, nan, nan}, "inf * 0 = 0, NaN * 0 = NaN");
    // max(0, NaN) = NaN, max(NaN, 0) = 0, max(0, inf) = inf, max(NaN, 2) = 2
    RequireVector(result.Outputs[1], {nan, 0.0F, inf, 2.0F}, "MAX operand order with NaN");
    RequireVector(result.Outputs[2], {nan, 0.0F, 0.0F, 2.0F}, "MIN operand order with NaN");
    RequireVector(result.Outputs[3], {1.0F, 3.0F, 4.0F, 5.0F}, "MAD with inf * 0");
    RequireVector(result.Outputs[4], {3.0F, 3.0F, 3.0F, 3.0F}, "DP4 with inf * 0");
    RequireVector(result.Outputs[5], {2.0F, 2.0F, 2.0F, 2.0F}, "DP3 with inf * 0");
    RequireVector(result.Outputs[6], {inf, inf, inf, inf}, "RCP of 0");
}

} // namespace

// Row tracking (PicaVertexProgramCpuTaint), in the shape of the 2D layer's
// program: an index row chosen by the vertex, a pane matrix, a per-element
// row read through a0.y, a projection, a texture coordinate and a branch.
void TestRowTracking() {
    gSection = "row tracking";
    using Rows = Sm3dlNativeGame::PicaVertexProgramCpuTaint::Rows;
    const auto rows = [](std::initializer_list<unsigned> list) {
        Rows result{};
        for (const unsigned row : list) result[row / 64U] |= uint64_t{1} << (row % 64U);
        return result;
    };
    const auto text = [](const Rows& value) {
        return std::to_string(value[1]) + ":" + std::to_string(value[0]);
    };
    for (const bool taken : {false, true}) {
        Shader shader;
        shader.Floats[7] = {0.0F, 3.0F, 0.0F, 0.0F};       // c6[a0.x] with a0.x = 1: element 3
        shader.Floats[10] = {taken ? 5.0F : -5.0F, 0.0F, 0.0F, 0.0F};
        shader.Inputs[0] = {1.0F, 0.0F, 0.0F, 0.0F};
        shader.Inputs[1] = {0.5F, 0.5F, 0.0F, 1.0F};
        const uint32_t all = shader.Desc("xyzw");
        const uint32_t xOnly = shader.Desc("x");
        const uint32_t yOnly = shader.Desc("y");
        const uint32_t zw = shader.Desc("zw");
        const uint32_t xy = shader.Desc("xy");
        const uint32_t ay = shader.Desc("y", "yyyy");
        shader.Code = {
            F1(MOVA, 0, V(0), 0, xOnly),                 // 0
            F1(MOV, R(0), C(6), 0, all, A0X),            // 1: r0 = c7
            F1(MOVA, 0, R(0), 0, ay),                    // 2: a0.y = 3
            F1(DP4, R(1), C(32), V(1), xOnly),           // 3
            F1(DP4, R(1), C(33), V(1), yOnly),           // 4
            F1(MOV, R(1), V(1), 0, zw),                  // 5
            F1(ADD, R(1), C(64), R(1), xy, A0Y),         // 6: + c67
            F1(DP4, O(0), C(0), R(1), xOnly),            // 7
            F1(DP4, O(0), C(1), R(1), yOnly),            // 8
            F1(DP4, O(0), C(2), R(1), shader.Desc("z")), // 9
            F1(DP4, O(0), C(3), R(1), shader.Desc("w")), // 10
            F1(MOV, O(1), C(65), 0, all, A0Y),           // 11: c68
            Cmp(C(10), V(2), GT, GT, all),               // 12: c10.x > 0
            F2(IFC, 15, 0, CondX, true, false),          // 13
            F1(MOV, O(2), C(11), 0, all),                // 14
            F1(MOV, O(3), C(12), 0, all),                // 15
            F2(END, 0, 0),
        };
        PicaVertexProgramCpuInput input;
        input.Program = shader.Code;
        input.Swizzles = shader.Descriptors;
        input.FloatUniforms = &shader.Floats;
        input.IntegerUniforms = &shader.Integers;
        input.BooleanUniforms = &shader.Booleans;
        Sm3dlNativeGame::PicaVertexProgramCpuTaint taint;
        input.Taint = &taint;
        const auto result = EvaluatePicaVertexProgramOnCpu(input, shader.Inputs);
        Require(result.Completed, "program did not complete");
        const Rows position = rows({0, 7, 32, 33, 67});
        Require(taint.Outputs[0][0] == position, "o0.x rows " + text(taint.Outputs[0][0]));
        Require(taint.Outputs[0][1] == rows({1, 7, 32, 33, 67}), "o0.y rows " + text(taint.Outputs[0][1]));
        Require(taint.Outputs[0][3] == rows({3, 7, 32, 33, 67}), "o0.w rows " + text(taint.Outputs[0][3]));
        Require(taint.Outputs[1][0] == rows({7, 68}), "o1 rows: the element row through a0.y and the index row");
        Require(taint.Discrete == rows({7, 10}), "discrete rows: the index row and the condition " + text(taint.Discrete));
        // A write after the branch depends on its condition, taken or not.
        Require(taint.Outputs[3][0] == rows({10, 12}), "o3 rows after the branch " + text(taint.Outputs[3][0]));
        Require(taint.Outputs[2][0] == (taken ? rows({10, 11}) : Rows{}), "o2 rows inside the branch");
        Require(taint.Read == (taken ? rows({0, 1, 2, 3, 7, 10, 11, 12, 32, 33, 67, 68})
                                     : rows({0, 1, 2, 3, 7, 10, 12, 32, 33, 67, 68})),
                "read rows " + text(taint.Read));
        // Without row tracking the results are the same.
        const auto plain = shader.Run();
        for (size_t reg = 0; reg < 4U; ++reg) RequireVector(plain.Outputs[reg], result.Outputs[reg], "same outputs");
    }
}

void TestIndexedBranchFilter() {
    gSection = "indexed branch filter";
    using Rows = Sm3dlNativeGame::PicaVertexProgramCpuTaint::Rows;
    const auto rows = [](std::initializer_list<unsigned> list) {
        Rows result{};
        for (const unsigned row : list) result[row / 64U] |= uint64_t{1} << (row % 64U);
        return result;
    };
    for (const bool preTaken : {false, true}) {
        Shader shader;
        shader.Floats[7] = {0.0F, 3.0F, 0.0F, 0.0F};
        shader.Floats[10] = {preTaken ? 5.0F : -5.0F, 0.0F, 0.0F, 0.0F};
        shader.Floats[25] = {5.0F, 0.0F, 0.0F, 0.0F};
        shader.Inputs[0] = {1.0F, 0.0F, 0.0F, 0.0F};
        const uint32_t all = shader.Desc("xyzw");
        const uint32_t xOnly = shader.Desc("x");
        const uint32_t ay = shader.Desc("y", "yyyy");
        shader.Code = {
            Cmp(C(10), V(2), GT, GT, all),       // 0: pre-MOVA compare
            F2(IFC, 6, 0, CondX, true, false),   // 1: branch guarding MOVA + indexed reads
            F1(MOVA, 0, V(0), 0, xOnly),         // 2: a0.x = 1
            F1(MOV, R(0), C(6), 0, all, A0X),    // 3: r0 = c7 (indexed)
            F1(MOVA, 0, R(0), 0, ay),            // 4: a0.y = 3
            F1(MOV, O(0), C(64), 0, all, A0Y),   // 5: o0 = c67 (indexed)
            Cmp(C(25), V(2), GT, GT, all),       // 6: post-MOVA unrelated lighting compare
            F2(IFC, 9, 0, CondX, true, false),   // 7: unrelated branch
            F1(MOV, O(1), C(11), 0, all),        // 8
            F2(END, 0, 0),                       // 9
        };
        PicaVertexProgramCpuInput input;
        input.Program = shader.Code;
        input.Swizzles = shader.Descriptors;
        input.FloatUniforms = &shader.Floats;
        input.IntegerUniforms = &shader.Integers;
        input.BooleanUniforms = &shader.Booleans;
        const uint16_t indexedPcs[1] = {1U};
        input.IndexedBranchFilterActive = true;
        input.IndexedBranchPcs = indexedPcs;
        input.IndexedBranchPcCount = 1U;
        Sm3dlNativeGame::PicaVertexProgramCpuTaint taint;
        input.Taint = &taint;
        const auto result = EvaluatePicaVertexProgramOnCpu(input, shader.Inputs);
        Require(result.Completed, "filtered program did not complete");
        Require(taint.Discrete == (preTaken ? rows({7, 10, 25}) : rows({10, 25})),
                "full Discrete must still record both branch conditions");
        Require(taint.MovaDiscrete == (preTaken ? rows({7, 10}) : rows({10})),
                "MovaDiscrete must include pre-MOVA IFC (c10) and exclude unrelated post-MOVA IFC (c25)");
        Require(taint.IndexedRead == (preTaken ? rows({7, 67}) : Rows{}),
                "IndexedRead must record only dynamically indexed uniform reads");
    }
}

#include <optional>
#include "pica_vertex_program_cpu_bench_programs.h"

namespace ReferenceEvaluator {

using Vector = std::array<float, 4>;
using Rows = Sm3dlNativeGame::PicaVertexProgramCpuTaint::Rows;
using RowVector = std::array<Rows, 4>;
constexpr uint32_t kMaximumSteps = 20000U;

[[nodiscard]] inline float Multiply(float a, float b) noexcept {
    const float product = a * b;
    if (std::isnan(product) && !std::isnan(a) && !std::isnan(b)) return 0.0F;
    return product;
}

[[nodiscard]] inline Rows Union(const Rows& a, const Rows& b) noexcept { return {a[0] | b[0], a[1] | b[1]}; }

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

  private:
    std::array<Entry, Capacity> mEntries{};
    size_t mCount = 0;
};

struct CallEntry { uint32_t EndAddress = 0; uint32_t ReturnAddress = 0; };
struct IfEntry { uint32_t ElseAddress = 0; uint32_t EndAddress = 0; };
struct LoopEntry {
    uint32_t EntryAddress = 0;
    uint32_t EndAddress = 0;
    uint8_t Remaining = 0;
    uint8_t Increment = 0;
    uint8_t PreviousCounter = 0;
};

struct TaintState {
    std::array<RowVector, 16> Temporaries{};
    std::array<RowVector, 16> Outputs{};
    std::array<Rows, 3> Address{};
    std::array<Rows, 2> Compare{};
    Rows Control{};
    Rows Discrete{};
    Rows MovaDiscrete{};
    Rows Read{};
    Rows IndexedRead{};
};

struct Machine {
    const PicaVertexProgramCpuInput& In;
    std::array<Vector, 16> Inputs{};
    std::array<Vector, 16> Temporaries{};
    std::array<Vector, 16> Outputs{};
    std::array<int32_t, 3> Address{};
    std::array<bool, 2> Compare{};
    bool Failed = false;
    bool Ended = false;
    TaintState* Taint = nullptr;

    [[nodiscard]] Rows RegisterRows(uint32_t reg, uint32_t addressRegister, unsigned component) const noexcept {
        if (reg < 0x10U) return {};
        if (reg < 0x20U) return Taint->Temporaries[reg - 0x10U][component];
        Rows rows = addressRegister != 0U ? Taint->Address[addressRegister - 1U] : Rows{};
        int32_t index = static_cast<int32_t>(reg - 0x20U);
        if (addressRegister != 0U) {
            int32_t offset = Address[addressRegister - 1U];
            if (offset < -128 || offset > 127) offset = 0;
            index = (index + offset) & 0x7F;
            if (index < 96) {
                Taint->IndexedRead[static_cast<size_t>(index) >> 6U] |=
                    uint64_t{1} << (static_cast<size_t>(index) & 63U);
            }
        }
        if (index < 96) rows[static_cast<size_t>(index) >> 6U] |= uint64_t{1} << (static_cast<size_t>(index) & 63U);
        return rows;
    }

    [[nodiscard]] RowVector SourceRows(uint32_t reg, uint32_t addressRegister, uint32_t descriptor,
                                       unsigned operand) const noexcept {
        RowVector raw{};
        for (unsigned component = 0; component < 4U; ++component)
            raw[component] = RegisterRows(reg, addressRegister, component);
        const uint32_t selectors = (descriptor >> (5U + 9U * operand)) & 0xFFU;
        RowVector value{};
        for (unsigned component = 0; component < 4U; ++component)
            value[component] = raw[(selectors >> ((3U - component) * 2U)) & 3U];
        return value;
    }

    void StoreRows(uint32_t reg, uint32_t descriptor, const RowVector& rows) noexcept {
        auto& destination = reg < 0x10U ? Taint->Outputs[reg] : Taint->Temporaries[(reg - 0x10U) & 0xFU];
        for (unsigned component = 0; component < 4U; ++component) {
            if ((descriptor & (0x8U >> component)) == 0U) continue;
            destination[component] = Union(rows[component], Taint->Control);
            Taint->Read = Union(Taint->Read, rows[component]);
        }
    }

    void ConditionUsed() noexcept {
        if (Taint == nullptr) return;
        const Rows rows = Union(Taint->Compare[0], Taint->Compare[1]);
        Taint->Control = Union(Taint->Control, rows);
        Taint->Discrete = Union(Taint->Discrete, rows);
    }

    [[nodiscard]] uint32_t Descriptor(uint32_t id) const noexcept {
        return id < In.Swizzles.size() ? In.Swizzles[id] : 0U;
    }

    [[nodiscard]] Vector Register(uint32_t reg, uint32_t addressRegister) const noexcept {
        if (reg < 0x10U) return Inputs[reg];
        if (reg < 0x20U) return Temporaries[reg - 0x10U];
        int32_t index = static_cast<int32_t>(reg - 0x20U);
        if (addressRegister != 0U) {
            int32_t offset = Address[addressRegister - 1U];
            if (offset < -128 || offset > 127) offset = 0;
            index = (index + offset) & 0x7F;
            if (index >= 96) return {1.0F, 1.0F, 1.0F, 1.0F};
        }
        if (index >= 96) return {};
        if (In.FloatUniformReads != nullptr) {
            (*In.FloatUniformReads)[static_cast<size_t>(index) >> 6U] |=
                uint64_t{1} << (static_cast<size_t>(index) & 63U);
        }
        return (*In.FloatUniforms)[static_cast<size_t>(index)];
    }

    [[nodiscard]] Vector Source(uint32_t reg, uint32_t addressRegister, uint32_t descriptor,
                                unsigned operand) const noexcept {
        const Vector raw = Register(reg, addressRegister);
        const uint32_t base = 4U + 9U * operand;
        const bool negate = ((descriptor >> base) & 1U) != 0U;
        const uint32_t selectors = (descriptor >> (base + 1U)) & 0xFFU;
        Vector value{};
        for (unsigned component = 0; component < 4U; ++component) {
            const float selected = raw[(selectors >> ((3U - component) * 2U)) & 3U];
            value[component] = negate ? -selected : selected;
        }
        return value;
    }

    void Store(uint32_t reg, uint32_t descriptor, const Vector& value) noexcept {
        auto& destination = reg < 0x10U ? Outputs[reg] : Temporaries[(reg - 0x10U) & 0xFU];
        for (unsigned component = 0; component < 4U; ++component) {
            if ((descriptor & (0x8U >> component)) != 0U) destination[component] = value[component];
        }
    }

    [[nodiscard]] bool Condition(uint32_t word) const noexcept {
        const bool referenceX = ((word >> 25U) & 1U) != 0U;
        const bool referenceY = ((word >> 24U) & 1U) != 0U;
        const bool x = Compare[0] == referenceX;
        const bool y = Compare[1] == referenceY;
        switch ((word >> 22U) & 3U) {
        case 0: return x || y;
        case 1: return x && y;
        case 2: return x;
        default: return y;
        }
    }

    void MultiplyAdd(uint32_t word, bool inverted) noexcept {
        const uint32_t descriptor = Descriptor(word & 0x1FU);
        const uint32_t addressRegister = (word >> 22U) & 3U;
        const uint32_t source1 = (word >> 17U) & 0x1FU;
        const uint32_t source2 = inverted ? (word >> 12U) & 0x1FU : (word >> 10U) & 0x7FU;
        const uint32_t source3 = inverted ? (word >> 5U) & 0x7FU : (word >> 5U) & 0x1FU;
        const Vector a = Source(source1, 0U, descriptor, 0U);
        const Vector b = Source(source2, inverted ? 0U : addressRegister, descriptor, 1U);
        const Vector c = Source(source3, inverted ? addressRegister : 0U, descriptor, 2U);
        Vector result{};
        for (unsigned i = 0; i < 4U; ++i) result[i] = Multiply(a[i], b[i]) + c[i];
        Store((word >> 24U) & 0x1FU, descriptor, result);
        if (Taint != nullptr) {
            const RowVector ra = SourceRows(source1, 0U, descriptor, 0U);
            const RowVector rb = SourceRows(source2, inverted ? 0U : addressRegister, descriptor, 1U);
            const RowVector rc = SourceRows(source3, inverted ? addressRegister : 0U, descriptor, 2U);
            RowVector rows{};
            for (unsigned i = 0; i < 4U; ++i) rows[i] = Union(Union(ra[i], rb[i]), rc[i]);
            StoreRows((word >> 24U) & 0x1FU, descriptor, rows);
        }
    }

    void CompareOperands(uint32_t word) noexcept {
        const uint32_t descriptor = Descriptor(word & 0x7FU);
        const Vector a = Source((word >> 12U) & 0x7FU, (word >> 19U) & 3U, descriptor, 0U);
        const Vector b = Source((word >> 7U) & 0x1FU, 0U, descriptor, 1U);
        const std::array<uint32_t, 2> operations{(word >> 24U) & 7U, (word >> 21U) & 7U};
        if (Taint != nullptr) {
            const RowVector ra = SourceRows((word >> 12U) & 0x7FU, (word >> 19U) & 3U, descriptor, 0U);
            const RowVector rb = SourceRows((word >> 7U) & 0x1FU, 0U, descriptor, 1U);
            for (unsigned i = 0; i < 2U; ++i) {
                Taint->Compare[i] = Union(ra[i], rb[i]);
                Taint->Read = Union(Taint->Read, Taint->Compare[i]);
            }
        }
        for (unsigned i = 0; i < 2U; ++i) {
            switch (operations[i]) {
            case 0: Compare[i] = a[i] == b[i]; break;
            case 1: Compare[i] = a[i] != b[i]; break;
            case 2: Compare[i] = a[i] < b[i]; break;
            case 3: Compare[i] = a[i] <= b[i]; break;
            case 4: Compare[i] = a[i] > b[i]; break;
            case 5: Compare[i] = a[i] >= b[i]; break;
            default: Compare[i] = true; break;
            }
        }
    }

    [[nodiscard]] bool Arithmetic(uint32_t opcode, uint32_t word) noexcept {
        const uint32_t descriptor = Descriptor(word & 0x7FU);
        const uint32_t destination = (word >> 21U) & 0x1FU;
        const uint32_t addressRegister = (word >> 19U) & 3U;
        const bool inverted = opcode >= 0x18U && opcode <= 0x1BU;
        const uint32_t source1 = inverted ? (word >> 14U) & 0x1FU : (word >> 12U) & 0x7FU;
        const uint32_t source2 = inverted ? (word >> 7U) & 0x7FU : (word >> 7U) & 0x1FU;
        const Vector a = Source(source1, inverted ? 0U : addressRegister, descriptor, 0U);
        const Vector b = Source(source2, inverted ? addressRegister : 0U, descriptor, 1U);
        Vector r{};
        switch (opcode) {
        case 0x00: for (unsigned i = 0; i < 4U; ++i) r[i] = a[i] + b[i]; break;
        case 0x01: r.fill(Multiply(a[0], b[0]) + Multiply(a[1], b[1]) + Multiply(a[2], b[2])); break;
        case 0x02:
            r.fill(Multiply(a[0], b[0]) + Multiply(a[1], b[1]) + Multiply(a[2], b[2]) + Multiply(a[3], b[3]));
            break;
        case 0x03: case 0x18:
            r.fill(Multiply(a[0], b[0]) + Multiply(a[1], b[1]) + Multiply(a[2], b[2]) + b[3]);
            break;
        case 0x04: case 0x19: r = {1.0F, Multiply(a[1], b[1]), a[2], b[3]}; break;
        case 0x05: r.fill(std::exp2(a[0])); break;
        case 0x06: r.fill(std::log2(a[0])); break;
        case 0x08: for (unsigned i = 0; i < 4U; ++i) r[i] = Multiply(a[i], b[i]); break;
        case 0x09: case 0x1A: for (unsigned i = 0; i < 4U; ++i) r[i] = a[i] >= b[i] ? 1.0F : 0.0F; break;
        case 0x0A: case 0x1B: for (unsigned i = 0; i < 4U; ++i) r[i] = a[i] < b[i] ? 1.0F : 0.0F; break;
        case 0x0B: for (unsigned i = 0; i < 4U; ++i) r[i] = std::floor(a[i]); break;
        case 0x0C: for (unsigned i = 0; i < 4U; ++i) r[i] = a[i] > b[i] ? a[i] : b[i]; break;
        case 0x0D: for (unsigned i = 0; i < 4U; ++i) r[i] = a[i] < b[i] ? a[i] : b[i]; break;
        case 0x0E: r.fill(1.0F / a[0]); break;
        case 0x0F: r.fill(1.0F / std::sqrt(a[0])); break;
        case 0x12:
            if ((descriptor & 0x8U) != 0U) Address[0] = static_cast<int32_t>(a[0]);
            if ((descriptor & 0x4U) != 0U) Address[1] = static_cast<int32_t>(a[1]);
            if (Taint != nullptr) {
                const RowVector ra = SourceRows(source1, inverted ? 0U : addressRegister, descriptor, 0U);
                for (unsigned i = 0; i < 2U; ++i) {
                    if ((descriptor & (0x8U >> i)) == 0U) continue;
                    Taint->Address[i] = Union(ra[i], Taint->Control);
                    Taint->Discrete = Union(Taint->Discrete, Taint->Address[i]);
                    Taint->MovaDiscrete = Union(Taint->MovaDiscrete, Taint->Address[i]);
                    Taint->Read = Union(Taint->Read, ra[i]);
                }
            }
            return true;
        case 0x13: r = a; break;
        default: return false;
        }
        Store(destination, descriptor, r);
        if (Taint != nullptr) {
            const RowVector ra = SourceRows(source1, inverted ? 0U : addressRegister, descriptor, 0U);
            const RowVector rb = SourceRows(source2, inverted ? addressRegister : 0U, descriptor, 1U);
            RowVector rows{};
            const auto all = [&](unsigned count, bool withB, unsigned countB) {
                Rows merged{};
                for (unsigned i = 0; i < count; ++i) merged = Union(merged, ra[i]);
                if (withB)
                    for (unsigned i = 0; i < countB; ++i) merged = Union(merged, rb[i]);
                rows.fill(merged);
            };
            switch (opcode) {
            case 0x01: all(3U, true, 3U); break;
            case 0x02: all(4U, true, 4U); break;
            case 0x03: case 0x18: all(3U, true, 4U); break;
            case 0x04: case 0x19: rows = {Rows{}, Union(ra[1], rb[1]), ra[2], rb[3]}; break;
            case 0x05: case 0x06: case 0x0E: case 0x0F: all(1U, false, 0U); break;
            case 0x13: rows = ra; break;
            default:
                for (unsigned i = 0; i < 4U; ++i) rows[i] = Union(ra[i], rb[i]);
                break;
            }
            StoreRows(destination, descriptor, rows);
        }
        return true;
    }

    void Run(uint32_t entryPoint) noexcept {
        RingStack<CallEntry, 4> calls;
        RingStack<IfEntry, 8> ifs;
        RingStack<LoopEntry, 4> loops;
        uint32_t pc = entryPoint;
        for (uint32_t step = 0; step < kMaximumSteps; ++step) {
            if (pc >= In.Program.size()) break;
            const uint32_t word = In.Program[pc];
            const uint32_t opcode = word >> 26U;
            const uint32_t next = pc + 1U;
            uint32_t target = next;
            bool breakLoop = false;
            const uint32_t destination = (word >> 10U) & 0xFFFU;
            const uint32_t count = word & 0xFFU;
            const uint32_t uniformId = (word >> 22U) & 0xFU;
            const auto call = [&] {
                calls.Push({destination + count, next});
                target = destination;
            };
            const auto branch = [&](bool taken) {
                if (taken) ifs.Push({destination, destination + count});
                else target = destination;
            };
            if (opcode >= 0x38U) {
                MultiplyAdd(word, false);
            } else if (opcode >= 0x30U) {
                MultiplyAdd(word, true);
            } else if (opcode == 0x2EU || opcode == 0x2FU) {
                CompareOperands(word);
            } else {
                switch (opcode) {
                case 0x20: breakLoop = true; break;
                case 0x21: break;
                case 0x22: Ended = true; return;
                case 0x23: breakLoop = Condition(word); ConditionUsed(); break;
                case 0x24: call(); break;
                case 0x25: ConditionUsed(); if (Condition(word)) call(); break;
                case 0x26: if ((*In.BooleanUniforms)[uniformId]) call(); break;
                case 0x27: branch((*In.BooleanUniforms)[uniformId]); break;
                case 0x28: ConditionUsed(); branch(Condition(word)); break;
                case 0x29: {
                    const auto& parameters = (*In.IntegerUniforms)[uniformId & 3U];
                    loops.Push({next, destination + 1U, parameters[0], parameters[2],
                                static_cast<uint8_t>(Address[2])});
                    Address[2] = parameters[1];
                    break;
                }
                case 0x2C: ConditionUsed(); if (Condition(word)) target = destination; break;
                case 0x2D:
                    if ((*In.BooleanUniforms)[uniformId] == ((count & 1U) == 0U)) target = destination;
                    break;
                case 0x2A: case 0x2B:
                    Failed = true;
                    return;
                default:
                    if (!Arithmetic(opcode, word)) {
                        Failed = true;
                        return;
                    }
                    break;
                }
            }
            if (breakLoop && loops.Empty()) {
                Failed = true;
                return;
            }
            pc = target;
            uint32_t callProgramCounter = next;
            for (unsigned popped = 0; popped < 4U; ++popped) {
                if (calls.Empty() || calls.Top().EndAddress != callProgramCounter) break;
                if (popped < 3U) {
                    pc = calls.Top().ReturnAddress;
                    callProgramCounter = pc;
                }
                calls.Pop();
            }
            if (!ifs.Empty() && ifs.Top().ElseAddress == next) {
                pc = ifs.Top().EndAddress;
                ifs.Pop();
            }
            if (!loops.Empty() && (loops.Top().EndAddress == next || breakLoop)) {
                auto& loop = loops.Top();
                Address[2] += loop.Increment;
                if (!breakLoop && loop.Remaining-- != 0U) {
                    pc = loop.EntryAddress;
                } else {
                    pc = loop.EndAddress;
                    if (loops.Size() > 1U) Address[2] = loop.PreviousCounter;
                    loops.Pop();
                }
            }
        }
        Failed = true;
    }
};

[[nodiscard]] PicaVertexProgramCpuResult EvaluatePicaVertexProgramOnCpuReference(
    const PicaVertexProgramCpuInput& input, const std::array<std::array<float, 4>, 16>& inputs) {
    PicaVertexProgramCpuResult result;
    if (input.FloatUniforms == nullptr || input.IntegerUniforms == nullptr ||
        input.BooleanUniforms == nullptr || input.Program.empty()) {
        return result;
    }
    Machine machine{input};
    machine.Inputs = inputs;
    std::optional<TaintState> taint;
    if (input.Taint != nullptr) machine.Taint = &taint.emplace();
    machine.Run(input.EntryPoint);
    result.Outputs = machine.Outputs;
    result.Completed = !machine.Failed && machine.Ended;
    if (input.Taint != nullptr) {
        input.Taint->Outputs = taint->Outputs;
        input.Taint->Discrete = taint->Discrete;
        input.Taint->MovaDiscrete = taint->MovaDiscrete;
        input.Taint->Read = taint->Read;
        input.Taint->IndexedRead = taint->IndexedRead;
    }
    return result;
}

} // namespace ReferenceEvaluator

void TestRandomEquivalenceAgainstReference() {
    gSection = "random equivalence vs reference (B28)";
    using PicaVertexProgramBenchPrograms::BenchShader;
    using ReferenceEvaluator::EvaluatePicaVertexProgramOnCpuReference;

    std::vector<BenchShader> programs;
    programs.push_back(PicaVertexProgramBenchPrograms::MakeSpriteBenchShader());
    programs.push_back(PicaVertexProgramBenchPrograms::MakeMatrixLoopConditionalBenchShader());

    // Program 3: all binary/unary arithmetic opcodes, negations, swizzles, masks, and partial writes.
    {
        BenchShader arith;
        arith.Descriptors = {
            Descriptor("xyzw"),
            Descriptor("x", "-yzwx", "wzyx"),
            Descriptor("yz", "xyzw", "-zzzz", "wzyx"),
            Descriptor("xw", "-xyzw", "-xyzw"),
            Descriptor(""),
        };
        arith.Code = {
            F1(ADD, R(0), V(0), V(1), 0),
            F1(MUL, R(1), R(0), C(0), 2),
            F1(DP3, R(2), R(1), V(2), 1),
            F1(DP4, R(2), R(0), C(1), 3),
            F1(DPH, O(0), R(2), V(3), 0),
            F1i(DPHI, O(1), R(0), C(2), 2),
            F1(DST, O(2), V(0), V(1), 0),
            F1i(DSTI, O(3), R(1), C(3), 3),
            F1(SGE, O(4), V(0), V(1), 0),
            F1i(SGEI, O(5), R(0), C(4), 1),
            F1(SLT, O(6), V(0), V(1), 0),
            F1i(SLTI, O(7), R(0), C(5), 3),
            F1(FLR, O(8), V(0), 0, 2),
            F1(MAX, O(9), V(0), V(1), 0),
            F1(MIN, O(10), V(0), V(1), 3),
            F1(EX2, O(11), V(4), 0, 1),
            F1(LG2, O(12), V(5), 0, 0),
            F1(RCP, O(13), V(5), 0, 0),
            F1(RSQ, O(14), V(5), 0, 0),
            Mad(R(3), V(0), C(6), R(0), 2),
            Madi(O(15), R(3), R(1), C(7), 0),
            F1(MOV, O(15), C(8), 0, 4), // empty mask: still marks c8 read
            F1(MOV, O(15), C(9), 0, 99), // out-of-range descriptor id -> 0: still marks c9 read
            F2(END, 0, 0),
        };
        arith.Floats = NumberedUniforms();
        programs.push_back(std::move(arith));
    }

    // Program 4: nested CALL/CALLC/CALLU, IFU/IFC, nested LOOP with BREAKC, JMPC/JMPU.
    {
        BenchShader flow;
        flow.Descriptors = {
            Descriptor("xyzw"),
            Descriptor("xy"),
            Descriptor("zw", "wzyx"),
        };
        flow.Floats = NumberedUniforms();
        flow.Integers[0] = {2U, 4U, 3U, 0U};
        flow.Integers[1] = {3U, 10U, 2U, 0U};
        flow.Code = {
            F1(MOVA, 0, V(2), 0, 1),                      // 0: a0.xy from v2 (finite range)
            F1(MOV, O(0), C(10), 0, 0, A0X),              // 1
            F1(MOV, O(1), C(40), 0, 2, A0Y),              // 2
            F3(LOOP, 8, 0, 0),                            // 3: outer loop 4..8
            F3(LOOP, 7, 0, 1),                            // 4: inner loop 5..7
            F1(ADD, R(0), R(0), C(0), 0, AL),             // 5
            Cmp(R(0), V(0), GT, LE, 0),                   // 6
            F2(BREAKC, 0, 0, CondOr, true, false),        // 7
            F1(ADD, O(2), O(2), C(0), 0, AL),             // 8
            F3(IFU, 12, 1, 0),                            // 9: then 10..11, else 12, end 13
            F2(CALL, 18, 2),                              // 10
            F1(MOV, O(3), R(0), 0, 0),                    // 11
            F3(CALLU, 20, 1, 1),                          // 12
            Cmp(V(1), C(5), LT, GE, 0),                   // 13
            F2(JMPC, 16, 0, CondAnd, true, true),         // 14
            F1(ADD, O(4), V(0), V(1), 0),                 // 15
            F3(JMPU, 17, 1, 2),                           // 16
            F2(END, 0, 0),                                // 17
            F1(ADD, O(5), R(0), C(2), 0),                 // 18: subroutine A (2 insts)
            F1(MUL, R(0), R(0), C(1), 0),                 // 19
            F1(MIN, O(6), R(0), C(3), 0),                 // 20: subroutine B (1 inst)
        };
        programs.push_back(std::move(flow));
    }

    // Program 5: non-completing shader (missing END / LITP) to verify failed state + reads/taint match.
    {
        BenchShader failProg;
        failProg.Descriptors = {Descriptor("xyzw")};
        failProg.Floats = NumberedUniforms();
        failProg.Code = {
            F1(MOV, O(0), C(12), 0, 0),
            F1(LITP, O(1), V(0), 0, 0),
            F2(END, 0, 0),
        };
        programs.push_back(std::move(failProg));
    }

    uint32_t rng = 0x9E3779B9U;
    const auto nextU32 = [&]() noexcept {
        rng ^= rng << 13U;
        rng ^= rng >> 17U;
        rng ^= rng << 5U;
        return rng;
    };
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::array<float, 12> specials{
        0.0F, -0.0F, 1.0F, -1.0F, 0.5F, -2.5F, 127.0F, -128.0F, 200.0F, inf, -inf, nan};

    for (size_t progIdx = 0; progIdx < programs.size(); ++progIdx) {
        BenchShader shader = programs[progIdx];
        const size_t trials = progIdx < 2U ? 4000U : 1500U;
        for (size_t trial = 0; trial < trials; ++trial) {
            // Periodically mutate uniforms/booleans/integers as well.
            if ((trial & 31U) == 0U) {
                for (size_t b = 0; b < 16U; ++b) shader.Booleans[b] = ((nextU32() >> b) & 1U) != 0U;
                shader.Integers[0][0] = static_cast<uint8_t>(nextU32() & 3U);
                shader.Integers[0][1] = static_cast<uint8_t>(nextU32() % 80U);
                shader.Integers[0][2] = static_cast<uint8_t>(1U + (nextU32() & 7U));
            }
            std::array<Vec4, 16> v{};
            for (size_t r = 0; r < 8U; ++r) {
                for (size_t c = 0; c < 4U; ++c) {
                    const uint32_t pick = nextU32();
                    if ((pick & 7U) == 0U && r != 2U && !(progIdx == 0U && r == 0U && c == 2U)) {
                        // Keep MOVA source components finite and within int32_t range so static_cast<int32_t>
                        // never invokes C++ float-to-int UB in either evaluator.
                        v[r][c] = specials[(pick >> 4U) % specials.size()];
                    } else {
                        v[r][c] = static_cast<float>(static_cast<int32_t>(pick % 601U) - 300) * 0.5F;
                    }
                }
            }
            // Keep v5 positive when testing LG2/RSQ/EX2, except occasional edge values.
            if (progIdx == 2U && (trial & 7U) != 0U) {
                v[4][0] = static_cast<float>(static_cast<int32_t>(nextU32() % 25U) - 12) * 0.5F;
                v[5][0] = 0.125F + static_cast<float>(nextU32() % 64U) * 0.25F;
            }

            PicaVertexProgramCpuInput inFast;
            inFast.Program = shader.Code;
            inFast.Swizzles = shader.Descriptors;
            inFast.FloatUniforms = &shader.Floats;
            inFast.IntegerUniforms = &shader.Integers;
            inFast.BooleanUniforms = &shader.Booleans;
            inFast.EntryPoint = shader.EntryPoint;
            PicaVertexProgramCpuInput inRef = inFast;

            auto sameFloatBits = [](float a, float b) noexcept -> bool {
                if (std::isnan(a) && std::isnan(b)) return true;
                return std::memcmp(&a, &b, sizeof(float)) == 0;
            };
            auto sameOutputs = [&](const std::array<Vec4, 16>& a, const std::array<Vec4, 16>& b) noexcept -> bool {
                for (size_t reg = 0; reg < 16U; ++reg) {
                    for (size_t comp = 0; comp < 4U; ++comp) {
                        if (!sameFloatBits(a[reg][comp], b[reg][comp])) return false;
                    }
                }
                return true;
            };

            // 1. Plain evaluation.
            const auto resFast = EvaluatePicaVertexProgramOnCpu(inFast, v);
            const auto resRef = EvaluatePicaVertexProgramOnCpuReference(inRef, v);
            Require(resFast.Completed == resRef.Completed,
                    "Completed mismatch on plain run (prog " + std::to_string(progIdx) + ")");
            Require(sameOutputs(resFast.Outputs, resRef.Outputs),
                    "Outputs bit-for-bit mismatch on plain run (prog " + std::to_string(progIdx) + ")");

            // 2. FloatUniformReads evaluation (seeded with non-zero bits to test additive OR).
            std::array<uint64_t, 2> readsFast{0x0100000000000001ULL, 0x0000000000000008ULL};
            std::array<uint64_t, 2> readsRef = readsFast;
            inFast.FloatUniformReads = &readsFast;
            inRef.FloatUniformReads = &readsRef;
            const auto resReadsFast = EvaluatePicaVertexProgramOnCpu(inFast, v);
            const auto resReadsRef = EvaluatePicaVertexProgramOnCpuReference(inRef, v);
            Require(resReadsFast.Completed == resReadsRef.Completed && readsFast == readsRef &&
                        sameOutputs(resReadsFast.Outputs, resReadsRef.Outputs),
                    "FloatUniformReads or Outputs mismatch (prog " + std::to_string(progIdx) + ")");

            // 3. Single-output session & EvaluatePicaVertexProgramOutputOnCpu equivalence.
            {
                const uint8_t targetReg = static_cast<uint8_t>(trial & 7U);
                std::array<uint64_t, 2> outReads{};
                PicaVertexProgramCpuInput outIn = inFast;
                outIn.Taint = nullptr;
                outIn.FloatUniformReads = &outReads;
                Sm3dlNativeGame::PicaVertexProgramOutputSession session;
                Require(session.Init(outIn, targetReg), "output session init failed");
                Vec4 sessVal{};
                const bool sessOk = session.Eval(v, sessVal);
                session.FlushReads();
                Require(sessOk == resRef.Completed,
                        "OutputSession Completed mismatch (prog " + std::to_string(progIdx) + ")");
                if (sessOk) {
                    for (size_t c = 0; c < 4U; ++c) {
                        Require(sameFloatBits(sessVal[c], resRef.Outputs[targetReg][c]),
                                "OutputSession value mismatch (prog " + std::to_string(progIdx) +
                                    " reg " + std::to_string(targetReg) + ")");
                    }
                    // Slice reads must be a subset of full-program reads.
                    Require((outReads[0] & ~readsRef[0]) == 0U && (outReads[1] & ~readsRef[1]) == 0U,
                            "OutputSession recorded unread uniform bit (prog " + std::to_string(progIdx) + ")");
                }
                Vec4 directVal{};
                outIn.FloatUniformReads = nullptr;
                const bool directOk = Sm3dlNativeGame::EvaluatePicaVertexProgramOutputOnCpu(
                    outIn, v, targetReg, directVal);
                Require(directOk == resRef.Completed,
                        "EvaluatePicaVertexProgramOutputOnCpu Completed mismatch");
                if (directOk) {
                    for (size_t c = 0; c < 4U; ++c) {
                        Require(sameFloatBits(directVal[c], resRef.Outputs[targetReg][c]),
                                "EvaluatePicaVertexProgramOutputOnCpu value mismatch");
                    }
                }
            }

            // 4. Taint + FloatUniformReads evaluation (every 4th trial to keep test runtime ~0.2 s).
            if ((trial & 3U) == 0U) {
                Sm3dlNativeGame::PicaVertexProgramCpuTaint taintFast;
                Sm3dlNativeGame::PicaVertexProgramCpuTaint taintRef;
                taintFast.Discrete = {~uint64_t{0}, ~uint64_t{0}}; // verify evaluation clears Taint
                inFast.Taint = &taintFast;
                inRef.Taint = &taintRef;
                const auto resTaintFast = EvaluatePicaVertexProgramOnCpu(inFast, v);
                const auto resTaintRef = EvaluatePicaVertexProgramOnCpuReference(inRef, v);
                Require(resTaintFast.Completed == resTaintRef.Completed && readsFast == readsRef &&
                            sameOutputs(resTaintFast.Outputs, resTaintRef.Outputs) &&
                            std::memcmp(&taintFast, &taintRef, sizeof(taintFast)) == 0,
                        "Taint bit-for-bit mismatch (prog " + std::to_string(progIdx) + ")");
            }
        }
    }
}

void TestProgramIdentityCache() {
    gSection = "program identity cache";
    using namespace PicaVertexProgramTestAssembler;
    std::array<std::array<float, 4>, 96> floats{};
    floats[0] = {1.0F, 2.0F, 3.0F, 4.0F};
    floats[1] = {10.0F, 20.0F, 30.0F, 40.0F};
    std::array<std::array<uint8_t, 4>, 4> ints{};
    std::array<bool, 16> bools{};
    std::array<std::array<float, 4>, 16> v{};

    const std::vector<uint32_t> swzNormal{Descriptor("xyzw")};
    const std::vector<uint32_t> swzRev{Descriptor("xyzw", "wzyx")};
    const std::vector<uint32_t> progA{F1(MOV, O(0), C(0), 0, 0), F2(END, 0, 0)};
    const std::vector<uint32_t> progB{F1(MOV, O(0), C(1), 0, 0), F2(END, 0, 0)};
    const std::vector<uint32_t> progLong{
        F1(MOV, O(0), C(0), 0, 0), F2(END, 0, 0),
        F1(MOV, O(0), C(1), 0, 0), F2(END, 0, 0),
    };

    auto eval = [&](std::span<const uint32_t> code, std::span<const uint32_t> swz,
                    uint64_t progId, uint64_t swzId, uint32_t entry = 0U) {
        PicaVertexProgramCpuInput in;
        in.Program = code;
        in.Swizzles = swz;
        in.ProgramIdentity = progId;
        in.SwizzleIdentity = swzId;
        in.FloatUniforms = &floats;
        in.IntegerUniforms = &ints;
        in.BooleanUniforms = &bools;
        in.EntryPoint = entry;
        return EvaluatePicaVertexProgramOnCpu(in, v);
    };

    // 1. Identity 0 -> non-zero upgrade -> repeated non-zero hit.
    const auto r0 = eval(progA, swzNormal, 0U, 0U);
    Require(r0.Completed && r0.Outputs[0][0] == 1.0F, "progA identity=0");
    const auto r1 = eval(progA, swzNormal, 1001U, 2001U);
    Require(r1.Completed && r1.Outputs[0][0] == 1.0F, "progA identity upgrade");
    const auto r2 = eval(progA, swzNormal, 1001U, 2001U);
    Require(r2.Completed && r2.Outputs[0][0] == 1.0F, "progA identity hit");

    // 2. Different identity with different code/swizzle must not false-hit.
    const auto rB = eval(progB, swzNormal, 1002U, 2001U);
    Require(rB.Completed && rB.Outputs[0][0] == 10.0F, "progB new progId");
    const auto rRev = eval(progA, swzRev, 1001U, 2002U);
    Require(rRev.Completed && rRev.Outputs[0][0] == 4.0F && rRev.Outputs[0][3] == 1.0F,
            "progA new swzId");
    // Re-hitting earlier slot in the 8-entry cache by identity.
    const auto rA2 = eval(progA, swzNormal, 1001U, 2001U);
    Require(rA2.Completed && rA2.Outputs[0][0] == 1.0F, "progA non-MRU identity hit");

    // 3. Same ProgramIdentity with different word count (prefix vs full slice).
    const auto rFull = eval(progLong, swzNormal, 1003U, 2001U, 2U);
    Require(rFull.Completed && rFull.Outputs[0][0] == 10.0F, "progLong full slice");
    const auto rShort = eval(std::span<const uint32_t>(progLong.data(), 2U), swzNormal, 1003U, 2001U, 2U);
    Require(!rShort.Completed, "shorter slice with same progId must not reuse longer entry");

    // 4. Non-zero ProgramIdentity with SwizzleIdentity == 0 and non-empty swizzles falls back to memcmp.
    const auto rFallback1 = eval(progA, swzNormal, 1004U, 0U);
    const auto rFallback2 = eval(progA, swzRev, 1004U, 0U);
    Require(rFallback1.Completed && rFallback1.Outputs[0][0] == 1.0F &&
                rFallback2.Completed && rFallback2.Outputs[0][0] == 4.0F,
            "zero SwizzleIdentity with non-empty swizzles must compare swizzle bytes");

    // 5. Empty swizzles with non-zero ProgramIdentity and zero SwizzleIdentity.
    const std::vector<uint32_t> progEmptySwz{F2(END, 0, 0)};
    const auto rEmpty1 = eval(progEmptySwz, {}, 1005U, 0U);
    const auto rEmpty2 = eval(progEmptySwz, {}, 1005U, 0U);
    Require(rEmpty1.Completed && rEmpty2.Completed, "empty swizzles with non-zero progId");
}

void TestStaticFlatteningAndOutputSlice() {
    gSection = "static flattening and output slice";
    // 1. NW4C-style boolean-branched ubershader with IFU, CALLU, JMPU, CALL,
    // MOVA relative addressing, partial write masks, read-before-write temp,
    // and multiple outputs (o0 position, o1 color, o2 uv, o3 unused):
    // verify all 16 combinations of (b0, b1, b2, b3) match bit-for-bit between
    // EvaluatePicaVertexProgramOnCpu, EvaluatePicaVertexProgramOutputOnCpu,
    // and taint-mode full execution (which always runs the unflattened path).
    Shader shader;
    shader.Inputs[0] = {1.5F, -2.25F, 3.0F, 1.0F};
    shader.Inputs[1] = {0.25F, 0.5F, 0.75F, 1.0F};
    shader.Inputs[2] = {2.0F, 1.0F, 0.0F, 0.0F}; // MOVA offsets: a0.x = 2, a0.y = 1
    for (size_t r = 0; r < 16U; ++r) {
        shader.Floats[r] = {0.5F + 0.1F * static_cast<float>(r),
                            -0.25F + 0.05F * static_cast<float>(r),
                            0.125F * static_cast<float>(r + 1U),
                            1.0F + 0.02F * static_cast<float>(r)};
    }
    const uint32_t all = shader.Desc("xyzw");
    const uint32_t maskX = shader.Desc("x");
    const uint32_t maskY = shader.Desc("y");
    const uint32_t maskZ = shader.Desc("z");
    const uint32_t maskW = shader.Desc("w");
    const uint32_t maskXY = shader.Desc("xy");
    const uint32_t maskZW = shader.Desc("zw");
    const uint32_t swzYZXW = shader.Desc("xyzw", "yzxw", "xyzw");
    shader.Code = {
        // 0: r5 is read before write (must be zero-initialized!)
        F1(ADD, R(0), V(0), R(5), all),
        // 1: b0 selects MOVA offset vs fixed matrix row for o0.xy
        F3(IFU, 5, 2, 0),
        // 2 (then): a0.x = v2.x (2), DP4 o0.x = r0 . c[0 + a0.x]
        F1(MOVA, 0, V(2), 0, maskXY),
        F1(DP4, O(0), C(0), R(0), maskX, 1), // addrReg=1 (a0.x)
        F1(DP4, O(0), C(1), R(0), maskY, 2), // addrReg=2 (a0.y)
        // 5 (else): fixed rows c[4], c[5]
        F1(DP4, O(0), C(4), R(0), maskX),
        F1(DP4, O(0), C(5), R(0), maskY),
        // 7: always compute o0.z, o0.w via subroutine at 15
        F2(CALL, 15, 2),
        // 8: b1 computes o1 color (dead for o0 slice!)
        F3(CALLU, 17, 2, 1),
        // 9: b2 skips o2 UV computation via JMPU
        F3(JMPU, 12, 0, 2),
        F1(MUL, R(3), V(1), C(8), swzYZXW),
        F1(ADD, O(2), R(3), C(9), all),
        // 12: b3 partially overwrites o0.zw via r1
        F3(IFU, 14, 0, 3),
        F1(ADD, O(0), R(1), C(10), maskZW),
        // 14: END
        F2(END, 0, 0),
        // 15: subroutine A (o0.z, o0.w + r1)
        F1(DP4, O(0), C(6), R(0), maskZ),
        F1(MOV, R(1), C(7), 0, all),
        // 17: subroutine B (o1 color — reads c11, c12)
        F1(MUL, R(4), V(1), C(11), all),
        F1(ADD, O(1), R(4), C(12), all),
    };
    for (unsigned bits = 0; bits < 16U; ++bits) {
        for (unsigned b = 0; b < 4U; ++b) shader.Booleans[b] = ((bits >> b) & 1U) != 0U;
        Sm3dlNativeGame::PicaVertexProgramCpuTaint refTaint{};
        std::array<uint64_t, 2> refReads{};
        PicaVertexProgramCpuInput refInput;
        refInput.Program = shader.Code;
        refInput.Swizzles = shader.Descriptors;
        refInput.FloatUniforms = &shader.Floats;
        refInput.IntegerUniforms = &shader.Integers;
        refInput.BooleanUniforms = &shader.Booleans;
        refInput.EntryPoint = 0U;
        refInput.FloatUniformReads = &refReads;
        refInput.Taint = &refTaint;
        // Reference: run general interpreter directly (bypasses static taint / straight-line shortcuts).
        Sm3dlNativeGame::PicaVertexProgramCpuResult ref{};
        auto& decoded = Sm3dlNativeGame::PicaVertexProgramCpuDetail::GetDecodedProgram(
            refInput.Program, refInput.Swizzles, 0U, 0U);
        ref.Completed = Sm3dlNativeGame::PicaVertexProgramCpuDetail::EvaluateWithTaint(
            refInput, decoded, shader.Inputs, ref);
        Require(ref.Completed, "reference general taint evaluation failed");

        Sm3dlNativeGame::PicaVertexProgramCpuTaint fastTaint{};
        std::array<uint64_t, 2> fastTaintReads{};
        PicaVertexProgramCpuInput fastTaintInput = refInput;
        fastTaintInput.Taint = &fastTaint;
        fastTaintInput.FloatUniformReads = &fastTaintReads;
        const auto fastTaintRes = EvaluatePicaVertexProgramOnCpu(fastTaintInput, shader.Inputs);
        Require(fastTaintRes.Completed, "fast taint evaluation failed");
        Require(fastTaintReads == refReads, "fast taint FloatUniformReads mismatch");
        Require(fastTaint.Outputs == refTaint.Outputs && fastTaint.Discrete == refTaint.Discrete &&
                    fastTaint.Read == refTaint.Read,
                "fast taint struct mismatch against general interpreter");
        for (size_t o = 0; o < 16U; ++o) {
            RequireVector(fastTaintRes.Outputs[o], ref.Outputs[o],
                          "fast taint output mismatch for reg " + std::to_string(o));
        }

        const auto* staticTaint = Sm3dlNativeGame::TryGetStaticPicaVertexProgramTaint(refInput);
        if ((bits & 1U) != 0U) {
            // b0 == true executes MOVA: taint depends on vertex inputs and cannot be static.
            Require(staticTaint == nullptr, "TryGetStaticPicaVertexProgramTaint must reject MOVA variant");
        } else {
            Require(staticTaint != nullptr, "TryGetStaticPicaVertexProgramTaint should succeed without MOVA");
            Require(staticTaint->Outputs == refTaint.Outputs && staticTaint->Discrete == refTaint.Discrete &&
                        staticTaint->Read == refTaint.Read,
                    "static taint mismatch against general interpreter");
        }

        std::array<uint64_t, 2> flatReads{};
        PicaVertexProgramCpuInput flatInput = refInput;
        flatInput.Taint = nullptr;
        flatInput.FloatUniformReads = &flatReads;
        const auto flat = EvaluatePicaVertexProgramOnCpu(flatInput, shader.Inputs);
        Require(flat.Completed, "flattened evaluation failed");
        Require(flatReads == refReads, "flattened FloatUniformReads mismatch");
        for (size_t o = 0; o < 16U; ++o) {
            RequireVector(flat.Outputs[o], ref.Outputs[o],
                          "flattened output mismatch for reg " + std::to_string(o));
        }

        // Single-output sliced evaluation must match every output register bit-for-bit,
        // and for o0 must NOT read c11/c12 (which only feed o1!).
        for (uint8_t o = 0; o < 6U; ++o) {
            std::array<uint64_t, 2> sliceReads{};
            PicaVertexProgramCpuInput sliceInput = flatInput;
            sliceInput.FloatUniformReads = &sliceReads;
            Vec4 sliced{};
            Require(Sm3dlNativeGame::EvaluatePicaVertexProgramOutputOnCpu(
                        sliceInput, shader.Inputs, o, sliced),
                    "single-output slice failed");
            RequireVector(sliced, ref.Outputs[o],
                          "single-output slice mismatch for reg " + std::to_string(o));
            if (o == 0U) {
                // c11 and c12 only feed o1; c8 and c9 only feed o2.
                Require((sliceReads[0] & ((uint64_t{1} << 8U) | (uint64_t{1} << 9U) |
                                          (uint64_t{1} << 11U) | (uint64_t{1} << 12U))) == 0U,
                        "o0 slice unexpectedly read dead uniform rows");
            }
        }
    }

    // 2. Masked-out write + CMP: FloatUniformReads records c20 even though mask is empty (taint.Read does not).
    {
        Shader masked;
        masked.Inputs[0] = {1.0F, 2.0F, 3.0F, 4.0F};
        masked.Floats[5] = {2.0F, 0.0F, 0.0F, 0.0F};
        masked.Floats[20] = {7.0F, 8.0F, 9.0F, 10.0F};
        masked.Floats[21] = {3.0F, 4.0F, 5.0F, 6.0F};
        const uint32_t dAll = masked.Desc("xyzw");
        const uint32_t dEmpty = masked.Desc("");
        masked.Code = {
            F1(ADD, O(0), V(0), C(5), dAll),
            F1(MOV, O(1), C(20), 0, dEmpty), // empty write mask: read by Fetch, not written to taint.Read
            Cmp(C(21), V(0), EQ, LT, dAll),  // CMP marks c21 in both taint.Read and FloatUniformReads
            F2(END, 0, 0),
        };
        Sm3dlNativeGame::PicaVertexProgramCpuTaint refTaint{}, fastTaint{};
        std::array<uint64_t, 2> refReads{}, fastReads{};
        PicaVertexProgramCpuInput inp;
        inp.Program = masked.Code;
        inp.Swizzles = masked.Descriptors;
        inp.FloatUniforms = &masked.Floats;
        inp.IntegerUniforms = &masked.Integers;
        inp.BooleanUniforms = &masked.Booleans;
        inp.FloatUniformReads = &refReads;
        inp.Taint = &refTaint;
        Sm3dlNativeGame::PicaVertexProgramCpuResult ref{};
        auto& decoded = Sm3dlNativeGame::PicaVertexProgramCpuDetail::GetDecodedProgram(
            inp.Program, inp.Swizzles, 0U, 0U);
        ref.Completed = Sm3dlNativeGame::PicaVertexProgramCpuDetail::EvaluateWithTaint(
            inp, decoded, masked.Inputs, ref);
        Require(ref.Completed, "masked reference failed");
        inp.FloatUniformReads = &fastReads;
        inp.Taint = &fastTaint;
        const auto fast = EvaluatePicaVertexProgramOnCpu(inp, masked.Inputs);
        Require(fast.Completed && fastReads == refReads, "masked FloatUniformReads mismatch");
        Require(fastTaint.Outputs == refTaint.Outputs && fastTaint.Read == refTaint.Read &&
                    fastTaint.Discrete == refTaint.Discrete,
                "masked static taint mismatch");
        Require((fastReads[0] & (uint64_t{1} << 20U)) != 0U && (fastTaint.Read[0] & (uint64_t{1} << 20U)) == 0U,
                "empty write mask must keep Fetch read distinct from taint.Read");
        Require((fastTaint.Read[0] & (uint64_t{1} << 21U)) != 0U, "CMP must record c21 in taint.Read");
    }

    // 3. Dynamic LOOP/IFC fallback in EvaluatePicaVertexProgramOutputOnCpu and TryGetStaticPicaVertexProgramTaint.
    {
        Shader dyn;
        dyn.Inputs[0] = {1.0F, 2.0F, 3.0F, 4.0F};
        dyn.Integers[0] = {2U, 0U, 1U, 0U}; // 3 iterations: aL = 0, 1, 2
        dyn.Floats[0] = {1.0F, 0.0F, 0.0F, 0.0F};
        dyn.Floats[1] = {0.0F, 2.0F, 0.0F, 0.0F};
        dyn.Floats[2] = {0.0F, 0.0F, 3.0F, 0.0F};
        const uint32_t dAll = dyn.Desc("xyzw");
        dyn.Code = {
            F1(MOV, R(0), V(0), 0, dAll),
            F3(LOOP, 2, 0, 0),
            F1(ADD, R(0), C(0), R(0), dAll, 3), // addrReg=3 (aL)
            F1(MOV, O(0), R(0), 0, dAll),
            F2(END, 0, 0),
        };
        const auto full = dyn.Run();
        Require(full.Completed, "dynamic loop full run failed");
        PicaVertexProgramCpuInput inp;
        inp.Program = dyn.Code;
        inp.Swizzles = dyn.Descriptors;
        inp.FloatUniforms = &dyn.Floats;
        inp.IntegerUniforms = &dyn.Integers;
        inp.BooleanUniforms = &dyn.Booleans;
        Require(Sm3dlNativeGame::TryGetStaticPicaVertexProgramTaint(inp) == nullptr,
                "dynamic LOOP must not return static taint");
        Vec4 out0{};
        Require(Sm3dlNativeGame::EvaluatePicaVertexProgramOutputOnCpu(inp, dyn.Inputs, 0U, out0),
                "dynamic loop single-output failed");
        RequireVector(out0, full.Outputs[0], "dynamic loop single-output mismatch");
        Vec4 out3{};
        Require(Sm3dlNativeGame::EvaluatePicaVertexProgramOutputOnCpu(inp, dyn.Inputs, 3U, out3),
                "dynamic loop unwritten single-output failed");
        RequireVector(out3, kZeros, "dynamic loop unwritten output was not zero");
    }
}

void TestLoopUnrollingDeadBranchSlicingAndAffine() {
    using namespace PicaVertexProgramTestAssembler;
    using Sm3dlNativeGame::PicaVertexProgramCpuDetail::PicaSliceValueClass;

    auto verifyAllOutputsAgainstRef = [](const Shader& sh, std::string_view label,
                                         uint8_t checkCount = 4U) {
        std::array<uint64_t, 2> refReads{};
        PicaVertexProgramCpuInput refInp;
        refInp.Program = sh.Code;
        refInp.Swizzles = sh.Descriptors;
        refInp.FloatUniforms = &sh.Floats;
        refInp.IntegerUniforms = &sh.Integers;
        refInp.BooleanUniforms = &sh.Booleans;
        refInp.EntryPoint = sh.EntryPoint;
        refInp.FloatUniformReads = &refReads;
        const auto ref = ReferenceEvaluator::EvaluatePicaVertexProgramOnCpuReference(refInp, sh.Inputs);
        std::array<uint64_t, 2> fastReads{};
        PicaVertexProgramCpuInput inp = refInp;
        inp.FloatUniformReads = &fastReads;
        const auto fast = EvaluatePicaVertexProgramOnCpu(inp, sh.Inputs);
        Require(fast.Completed == ref.Completed, std::string(label) + ": completion mismatch");
        if (!ref.Completed) return;
        Require(fastReads == refReads, std::string(label) + ": full-eval read mask mismatch");
        for (uint8_t o = 0U; o < checkCount; ++o) {
            RequireVector(fast.Outputs[o], ref.Outputs[o],
                          std::string(label) + ": full output mismatch o" + std::to_string(o));
            std::array<uint64_t, 2> singleReads{};
            inp.FloatUniformReads = &singleReads;
            Vec4 singleOut{};
            Require(Sm3dlNativeGame::EvaluatePicaVertexProgramOutputOnCpu(inp, sh.Inputs, o, singleOut),
                    std::string(label) + ": single-output failed");
            RequireVector(singleOut, ref.Outputs[o],
                          std::string(label) + ": single-output mismatch o" + std::to_string(o));
            std::array<uint64_t, 2> sessReads{};
            inp.FloatUniformReads = &sessReads;
            Sm3dlNativeGame::PicaVertexProgramOutputSession session;
            Require(session.Init(inp, o), std::string(label) + ": session init failed");
            Vec4 sessOut{};
            Require(session.Eval(sh.Inputs, sessOut), std::string(label) + ": session eval failed");
            session.FlushReads();
            RequireVector(sessOut, ref.Outputs[o],
                          std::string(label) + ": session output mismatch o" + std::to_string(o));
            Require(sessReads == singleReads,
                    std::string(label) + ": session read mask diverged from single-output");
        }
    };

    // 1. LOOP unrolling with multiple IntegerUniforms, nested LOOP, unconditional BREAK,
    //    aL >= 128 wrap, and out-of-range resolvedIdx >= 96 fallback.
    {
        Shader sh;
        sh.Inputs[0] = {1.0F, 2.0F, 3.0F, 1.0F};
        for (uint32_t i = 0; i < 16U; ++i) {
            sh.Floats[i] = {static_cast<float>(i + 1U), -0.5F * static_cast<float>(i), 0.25F, 1.0F};
        }
        const uint32_t dAll = sh.Desc("xyzw");
        sh.Code = {
            F1(MOV, R(0), V(0), 0, dAll),
            F3(LOOP, 3, 0, 0),
            F1(ADD, R(0), C(0), R(0), dAll, 3), // c[0 + aL]
            F2(NOP, 0, 0),
            F1(MOV, O(0), R(0), 0, dAll),
            F2(END, 0, 0),
        };
        // Cache keying across different i0 count/start/step values.
        const std::array<std::array<uint8_t, 4>, 4> intCases{{
            {0U, 0U, 1U, 0U},
            {3U, 1U, 2U, 0U},
            {2U, 127U, 1U, 0U}, // wraps aL across 128 -> offset clamped to 0 in hardware
            {2U, 95U, 1U, 0U},  // hits idx == 96 -> clean fallback to RunGeneral
        }};
        for (size_t c = 0; c < intCases.size(); ++c) {
            sh.Integers[0] = intCases[c];
            verifyAllOutputsAgainstRef(sh, "loop-unroll-case-" + std::to_string(c), 2U);
        }
    }
    // Nested LOOP + unconditional BREAK.
    {
        Shader sh;
        sh.Inputs[0] = {0.5F, -1.0F, 2.0F, 1.0F};
        sh.Integers[0] = {2U, 0U, 1U, 0U};
        sh.Integers[1] = {3U, 4U, 1U, 0U};
        for (uint32_t i = 0; i < 12U; ++i) sh.Floats[i] = {0.1F * static_cast<float>(i + 1U), 0.2F, 0.3F, 0.4F};
        const uint32_t dAll = sh.Desc("xyzw");
        sh.Code = {
            F1(MOV, R(0), V(0), 0, dAll),
            F3(LOOP, 6, 0, 0),                     // outer i0: pc 2..6
            F1(ADD, R(0), C(0), R(0), dAll, 3),    // c[0 + outer_aL]
            F3(LOOP, 5, 0, 1),                     // inner i1: pc 4..5
            F1(ADD, R(0), C(0), R(0), dAll, 3),    // c[0 + inner_aL]
            F2(BREAK, 0, 0),                       // breaks inner loop immediately
            F1(ADD, R(0), C(1), R(0), dAll, 3),    // outer_aL restored after inner pop
            F1(MOV, O(0), R(0), 0, dAll),
            F2(END, 0, 0),
        };
        verifyAllOutputsAgainstRef(sh, "nested-loop-break", 2U);
    }

    // 2. Dead IFC / CALLC / JMPC pruning for o0 slice, plus live-IFC rejection and
    //    outer-CALL scope-boundary collision safety.
    {
        Shader sh;
        sh.Inputs[0] = {10.0F, 20.0F, 0.0F, 1.0F};
        sh.Inputs[1] = {-1.0F, 2.0F, 0.5F, 1.0F};
        sh.Floats[0] = {0.0F, 0.0F, 0.0F, 1.0F};
        sh.Floats[1] = {1.0F, 2.0F, 3.0F, 4.0F};
        sh.Floats[2] = {5.0F, 6.0F, 7.0F, 8.0F};
        const uint32_t dAll = sh.Desc("xyzw");
        // o0 only depends on v0 + c0; dead IFC, CALLC, and JMPC only write o1/r5.
        sh.Code = {
            F1(ADD, O(0), C(0), V(0), dAll),             // 0: o0 = c0 + v0
            Cmp(C(0), V(1), LT, EQ, dAll),               // 1
            F2(IFC, 5, 2, CondX, true, false),           // 2: then 3..4, else 5..6 -> end 7
            F1(MOV, R(5), C(1), 0, dAll),                // 3
            F1(MOV, O(1), R(5), 0, dAll),                // 4
            F1(MOV, R(5), C(2), 0, dAll),                // 5
            F1(MOV, O(1), R(5), 0, dAll),                // 6
            F2(CALLC, 12, 2, CondX, true, false),        // 7: calls 12..13 (writes r6, o2)
            F2(JMPC, 10, 0, CondX, true, false),         // 8: skips 9 (writes o1)
            F1(ADD, O(1), C(1), R(5), dAll),             // 9
            F2(END, 0, 0),                               // 10
            F2(NOP, 0, 0),                               // 11
            F1(MOV, R(6), C(2), 0, dAll),                // 12
            F1(MOV, O(2), R(6), 0, dAll),                // 13
        };
        verifyAllOutputsAgainstRef(sh, "dead-ifc-callc-jmpc-true", 3U);
        sh.Inputs[1] = {5.0F, 2.0F, 0.5F, 1.0F};
        verifyAllOutputsAgainstRef(sh, "dead-ifc-callc-jmpc-false", 3U);

        PicaVertexProgramCpuInput inp;
        inp.Program = sh.Code;
        inp.Swizzles = sh.Descriptors;
        inp.FloatUniforms = &sh.Floats;
        inp.IntegerUniforms = &sh.Integers;
        inp.BooleanUniforms = &sh.Booleans;
        Sm3dlNativeGame::PicaVertexProgramOutputSession s0;
        Require(s0.Init(inp, 0U) && s0.HasStraightLineSlice(),
                "dead IFC/CALLC/JMPC must produce a straight-line o0 slice");
        Sm3dlNativeGame::PicaVertexProgramOutputSession s1;
        Require(s1.Init(inp, 1U) && !s1.HasStraightLineSlice(),
                "live IFC writing o1 must not flatten into a straight-line slice");
    }

    // Outer CALL scope-boundary collision: IFC inside CALL ends at exact CALL EndAddress (pc 5).
    // Hardware pops IFC on then-branch without closing CALL, continuing to pc 5 instead of returning!
    {
        Shader sh;
        sh.Inputs[0] = {1.0F, 2.0F, 3.0F, 1.0F};
        sh.Floats[0] = {0.0F, 0.0F, 0.0F, 0.0F};
        sh.Floats[1] = {9.0F, 8.0F, 7.0F, 6.0F};
        sh.Floats[2] = {3.0F, 4.0F, 5.0F, 6.0F};
        const uint32_t dAll = sh.Desc("xyzw");
        sh.Code = {
            F2(CALL, 3, 3),                              // 0: call 3..5, return to 1
            F1(MOV, O(0), C(1), 0, dAll),                // 1
            F2(END, 0, 0),                               // 2
            Cmp(C(0), V(0), LT, EQ, dAll),               // 3: inside CALL (3..5)
            F2(IFC, 6, 0, CondX, true, false),           // 4: then 5..5, else=6, end=6 (touches CALL end=6!)
            F1(MOV, O(1), C(0), 0, dAll),                // 5: last inst of CALL
            F1(MOV, O(0), C(2), 0, dAll),                // 6: reached if CALL wasn't popped
            F2(END, 0, 0),                               // 7
        };
        verifyAllOutputsAgainstRef(sh, "ifc-outer-call-boundary-true", 2U);
        sh.Inputs[0] = {-1.0F, 2.0F, 3.0F, 1.0F};
        verifyAllOutputsAgainstRef(sh, "ifc-outer-call-boundary-false", 2U);
    }

    // 3. RunGeneralForOutput early exit: live IFC writes o0 early, followed by heavy
    //    trailing IFC/LOOP only writing o1.
    {
        Shader sh;
        sh.Inputs[0] = {2.0F, 3.0F, 4.0F, 1.0F};
        sh.Floats[0] = {0.0F, 0.0F, 0.0F, 1.0F};
        sh.Floats[1] = {1.0F, 1.0F, 1.0F, 1.0F};
        sh.Floats[2] = {2.0F, 2.0F, 2.0F, 1.0F};
        const uint32_t dAll = sh.Desc("xyzw");
        sh.Code = {
            Cmp(C(0), V(0), LT, EQ, dAll),               // 0
            F2(IFC, 3, 1, CondX, true, false),           // 1: live IFC writing o0
            F1(ADD, O(0), C(1), V(0), dAll),             // 2
            F1(ADD, O(0), C(2), V(0), dAll),             // 3
            F2(IFC, 6, 1, CondX, true, false),           // 4: trailing dead IFC for o0
            F1(MOV, O(1), C(1), 0, dAll),                // 5
            F1(MOV, O(1), C(2), 0, dAll),                // 6
            F2(END, 0, 0),                               // 7
        };
        verifyAllOutputsAgainstRef(sh, "general-early-exit-true", 2U);
        sh.Inputs[0] = {-2.0F, 3.0F, 4.0F, 1.0F};
        verifyAllOutputsAgainstRef(sh, "general-early-exit-false", 2U);
    }

    // 4. Affine + Draw-time zero refinement + FixedAddr analysis + DynamicReadsOnly MOVA session.
    {
        // 4a: DP4 4x4 projection (ortho vs perspective refinement).
        Shader dp4;
        dp4.Inputs[0] = {10.0F, 20.0F, 0.5F, 1.0F};
        dp4.Floats[0] = {0.0F, -1.0F / 120.0F, 0.0F, 1.0F};
        dp4.Floats[1] = {-1.0F / 160.0F, 0.0F, 0.0F, 1.0F};
        dp4.Floats[2] = {0.0F, 0.0F, 1.0F, 0.0F};
        dp4.Floats[3] = {0.0F, 0.0F, 0.0F, 1.0F};
        const uint32_t dx = dp4.Desc("x", "xyzw", "xyzw");
        const uint32_t dy = dp4.Desc("y", "xyzw", "xyzw");
        const uint32_t dz = dp4.Desc("z", "xyzw", "xyzw");
        const uint32_t dw = dp4.Desc("w", "xyzw", "xyzw");
        dp4.Code = {
            F1(DP4, O(0), C(0), V(0), dx),
            F1(DP4, O(0), C(1), V(0), dy),
            F1(DP4, O(0), C(2), V(0), dz),
            F1(DP4, O(0), C(3), V(0), dw),
            F2(END, 0, 0),
        };
        PicaVertexProgramCpuInput inp;
        inp.Program = dp4.Code;
        inp.Swizzles = dp4.Descriptors;
        inp.FloatUniforms = &dp4.Floats;
        inp.IntegerUniforms = &dp4.Integers;
        inp.BooleanUniforms = &dp4.Booleans;
        Sm3dlNativeGame::PicaVertexProgramOutputSession sess;
        Require(sess.Init(inp, 0U) && sess.CanUseAffineBounds({0U, 1U, 2U, 3U}),
                "DP4 projection must be statically affine-eligible");
        std::array<PicaSliceValueClass, 4> cls{};
        std::array<uint64_t, 4> dep{}, dup{};
        Require(sess.RefineAffineForDraw(cls, dep, dup), "ortho DP4 refinement failed");
        Require(cls[3] == PicaSliceValueClass::Affine && dep[3] == (uint64_t{1} << 3U),
                "ortho DP4 w must refine to depend solely on v0.w");
        Require(dep[0] == ((uint64_t{1} << 1U) | (uint64_t{1} << 3U)) &&
                    dep[1] == ((uint64_t{1} << 0U) | (uint64_t{1} << 3U)),
                "ortho DP4 x/y must refine to single separable input axis plus v0.w");
        // Perspective c3 = (0, 0, -1, 0): w stays Affine depending on v0.z.
        dp4.Floats[3] = {0.0F, 0.0F, -1.0F, 0.0F};
        Require(sess.RefineAffineForDraw(cls, dep, dup), "persp DP4 refinement failed");
        Require(cls[3] == PicaSliceValueClass::Affine && dep[3] == (uint64_t{1} << 2U),
                "perspective DP4 w must stay Affine depending on v0.z");

        // 4b: Quadratic MUL (v0.x * v0.x) must be classified NonAffine.
        Shader quad;
        const uint32_t dAll = quad.Desc("xyzw");
        quad.Code = {
            F1(MUL, O(0), V(0), V(0), dAll),
            F2(END, 0, 0),
        };
        inp.Program = quad.Code;
        inp.Swizzles = quad.Descriptors;
        inp.FloatUniforms = &quad.Floats;
        Require(sess.Init(inp, 0U) && !sess.CanUseAffineBounds({0U, 1U, 2U, 3U}),
                "quadratic MUL must not be classified Affine");

        // 4c: Input-driven MOVA sprite shader (MakeDraw shape) -> CanUseFixedAddrAffineBounds +
        //     DynamicReadsOnly exact read mask across multiple vertices.
        Shader mova;
        mova.Floats[1] = {-1.0F / 120.0F, 1.0F, -1.0F / 160.0F, 1.0F};
        mova.Floats[2] = {0.0F, 0.0F, 0.5F, 1.0F};
        mova.Floats[8] = {10.0F, 20.0F, 80.0F, 40.0F};
        mova.Floats[9] = {100.0F, 50.0F, 60.0F, 30.0F};
        const uint32_t dm0 = mova.Desc("x", "zzzz");
        const uint32_t dm1 = mova.Desc("xyzw");
        const uint32_t dm2 = mova.Desc("xy", "xyzw", "zwzw", "xyzw");
        const uint32_t dm3 = mova.Desc("xy", "yxyx", "xzxz", "ywyw");
        const uint32_t dm4 = mova.Desc("zw");
        mova.Code = {
            F1(MOVA, 0, V(0), 0, dm0),
            F1(MOV, R(1), C(8), 0, dm1, A0X),
            Mad(R(0), V(0), R(1), R(1), dm2),
            F1(MOV, R(3), C(1), 0, dm1),
            Mad(O(0), R(0), C(1), R(3), dm3),
            F1(MOV, O(0), C(2), 0, dm4),
            F2(END, 0, 0),
        };
        std::array<uint64_t, 2> sessReads{};
        inp.Program = mova.Code;
        inp.Swizzles = mova.Descriptors;
        inp.FloatUniforms = &mova.Floats;
        inp.FloatUniformReads = &sessReads;
        Require(sess.Init(inp, 0U) && !sess.CanUseAffineBounds({0U, 1U, 2U, 3U}) &&
                    sess.CanUseFixedAddrAffineBounds({0U, 1U, 2U, 3U}),
                "MOVA sprite shader must be FixedAddr affine-eligible");
        Vec4 outA{}, outB{};
        mova.Inputs[0] = {0.0F, 0.0F, 0.0F, 1.0F};
        Require(sess.Eval(mova.Inputs, outA), "MOVA session eval A failed");
        mova.Inputs[0] = {1.0F, 1.0F, 1.0F, 1.0F};
        Require(sess.Eval(mova.Inputs, outB), "MOVA session eval B failed");
        sess.FlushReads();
        const uint64_t expectedReads =
            (uint64_t{1} << 1U) | (uint64_t{1} << 2U) | (uint64_t{1} << 8U) | (uint64_t{1} << 9U);
        Require(sessReads[0] == expectedReads && sessReads[1] == 0ULL,
                "DynamicReadsOnly MOVA session recorded wrong read mask");
    }
}

void TestBoundedCallEarlyExitAndInlineConditionalSlices() {
    gSection = "bounded call early exit and inline conditional slices";
    using Sm3dlNativeGame::PicaVertexProgramOutputSession;

    // 1. Uber-shader with nested CALL and dead trailing cyclic/unbounded code
    //    after END: early-exit analysis must stay bounded to each CALL range
    //    and ignore dead code past END.
    {
        Shader sh;
        const uint32_t all = sh.Desc("xyzw");
        sh.Floats[0] = {1.0F, 0.0F, 0.0F, 0.25F};
        sh.Floats[1] = {0.0F, 1.0F, 0.0F, -0.5F};
        sh.Floats[2] = {0.0F, 0.0F, 1.0F, 0.0F};
        sh.Floats[3] = {0.0F, 0.0F, 0.0F, 1.0F};
        sh.Floats[4] = {0.5F, 0.5F, 0.0F, 0.0F};
        // Entry = 0:
        // 0: CALL 4, num=2 (outer subroutine: PC 4..5)
        // 1: MOV o1, v1 (after o0 complete -> early exit!)
        // 2: END
        // 3: NOP
        // 4: CALL 7, num=4 (inner subroutine: PC 7..10)
        // 5: ADD o0, r0, c4
        // 6: NOP
        // 7: DP4 r0.x, c0, v0
        // 8: DP4 r0.y, c1, v0
        // 9: DP4 r0.z, c2, v0
        // 10: DP4 r0.w, c3, v0
        // 11: END
        // 12..14: dead trailing unrelated shader with a LOOP and backward JMP
        //         (must NOT poison CanEarlyExitOutput for Entry=0!)
        const uint32_t dx = sh.Desc("x");
        const uint32_t dy = sh.Desc("y");
        const uint32_t dz = sh.Desc("z");
        const uint32_t dw = sh.Desc("w");
        sh.Code = {
            F2(CALL, 4, 2),
            F1(MOV, O(1), V(1), 0, all),
            F2(END, 0, 0),
            F2(NOP, 0, 0),
            F2(CALL, 7, 4),
            F1(ADD, O(0), C(4), R(0), all),
            F2(NOP, 0, 0),
            F1(DP4, R(0), C(0), V(0), dx),
            F1(DP4, R(0), C(1), V(0), dy),
            F1(DP4, R(0), C(2), V(0), dz),
            F1(DP4, R(0), C(3), V(0), dw),
            F2(END, 0, 0),
            F3(LOOP, 13, 0, 0),
            F1(ADD, R(2), R(2), C(0), all),
            F2(JMPC, 12, 0, CondOr, true, true),
        };
        PicaVertexProgramCpuInput inp;
        inp.Program = sh.Code;
        inp.Swizzles = sh.Descriptors;
        inp.FloatUniforms = &sh.Floats;
        inp.IntegerUniforms = &sh.Integers;
        inp.BooleanUniforms = &sh.Booleans;
        inp.EntryPoint = 0U;

        PicaVertexProgramOutputSession sess;
        Require(sess.Init(inp, 0U) && sess.HasStraightLineSlice(),
                "nested CALL with dead trailing loop must build straight-line output slice");
        Require(sess.CanUseAffineBounds({0U, 1U, 2U, 3U}),
                "nested CALL DP4+ADD shader must be affine-eligible");
        Require(sess.LiveInputRegMask() == 0x1U,
                "early exit after o0 must exclude unused v1 from LiveInputMask");
        sh.Inputs[0] = {0.2F, -0.4F, 0.6F, 1.0F};
        sh.Inputs[1] = {9.0F, 9.0F, 9.0F, 9.0F};
        Vec4 out{};
        Require(sess.Eval(sh.Inputs, out), "nested CALL session eval failed");
        const auto ref = sh.Run();
        Require(ref.Completed, "nested CALL reference failed");
        RequireVector(out, ref.Outputs[0], "nested CALL slice output mismatch");
    }

    // 2. MOVA + uniform/fixed-addr CMP + forward JMPC modifying live reg:
    //    must keep HasStraightLineSlice=true and CanUseFixedAddrAffineBounds=true,
    //    matching reference on both taken and untaken branches.
    {
        Shader sh;
        const uint32_t all = sh.Desc("xyzw");
        const uint32_t dm0 = sh.Desc("x", "zzzz");
        const uint32_t dCmp = sh.Desc("xyzw", "xxxx", "xxxx");
        sh.Floats[0] = {0.0F, 0.0F, 0.0F, 0.0F};
        sh.Floats[1] = {10.0F, 20.0F, 0.0F, 1.0F};
        sh.Floats[2] = {0.5F, 0.25F, 0.0F, 0.0F};
        sh.Floats[8] = {1.0F, 2.0F, 0.0F, 0.0F}; // c8.x = 1.0 (> 0 -> skip override)
        sh.Floats[9] = {0.0F, 3.0F, 0.0F, 0.0F}; // c9.x = 0.0 (== 0 -> apply override)
        sh.Code = {
            F1(MOVA, 0, V(0), 0, dm0),
            F1(MOV, R(1), C(8), 0, all, A0X),
            Cmp(C(0), R(1), LT, LT, dCmp),
            F2(JMPC, 5, 0, CondX, true, false), // if 0 < r1.x (r1.x > 0) jump to PC 5
            F1(ADD, R(1), C(1), R(1), all),      // override when r1.x <= 0
            F1(ADD, O(0), V(0), R(1), all),
            F1(MOV, O(1), V(2), 0, all),         // dead for o0
            F2(END, 0, 0),
        };
        PicaVertexProgramCpuInput inp;
        inp.Program = sh.Code;
        inp.Swizzles = sh.Descriptors;
        inp.FloatUniforms = &sh.Floats;
        inp.IntegerUniforms = &sh.Integers;
        inp.BooleanUniforms = &sh.Booleans;
        inp.EntryPoint = 0U;

        PicaVertexProgramOutputSession sess;
        Require(sess.Init(inp, 0U) && sess.HasStraightLineSlice(),
                "MOVA + forward JMPC shader must build inline output slice");
        Require(!sess.CanUseAffineBounds({0U, 1U, 2U, 3U}) &&
                    sess.CanUseFixedAddrAffineBounds({0U, 1U, 2U, 3U}),
                "MOVA + fixed-addr CMP/JMPC must be FixedAddr affine-eligible");
        Require(sess.LiveInputRegMask() == 0x1U,
                "MOVA + forward JMPC slice must only keep live v0 in LiveInputMask");

        // Test both a0.x = 0 (JMPC taken -> skips ADD c1) and a0.x = 1 (JMPC not taken -> adds c1).
        for (const float zAddr : {0.0F, 1.0F}) {
            sh.Inputs[0] = {0.25F, -0.75F, zAddr, 1.0F};
            sh.Inputs[2] = {42.0F, 43.0F, 44.0F, 45.0F};
            Vec4 out{};
            Require(sess.Eval(sh.Inputs, out), "MOVA + JMPC eval failed");
            const auto ref = sh.Run();
            Require(ref.Completed, "MOVA + JMPC reference failed");
            RequireVector(out, ref.Outputs[0], "MOVA + JMPC output mismatch");
        }
    }

    // 3. Vertex-varying CMP + forward JMPC modifying live reg:
    //    must build inline slice (HasStraightLineSlice=true) and match reference,
    //    but MUST NOT be classified Affine or FixedAddrAffine!
    {
        Shader sh;
        const uint32_t all = sh.Desc("xyzw");
        sh.Floats[0] = {0.0F, 0.0F, 0.0F, 0.0F};
        sh.Floats[1] = {5.0F, 0.0F, 0.0F, 0.0F};
        sh.Code = {
            F1(MOV, R(0), V(0), 0, all),
            Cmp(C(0), V(0), GT, GT, all),
            F2(JMPC, 4, 0, CondX, true, false),
            F1(ADD, R(0), C(1), R(0), all),
            F1(MOV, O(0), R(0), 0, all),
            F2(END, 0, 0),
        };
        PicaVertexProgramCpuInput inp;
        inp.Program = sh.Code;
        inp.Swizzles = sh.Descriptors;
        inp.FloatUniforms = &sh.Floats;
        inp.IntegerUniforms = &sh.Integers;
        inp.BooleanUniforms = &sh.Booleans;
        inp.EntryPoint = 0U;

        PicaVertexProgramOutputSession sess;
        Require(sess.Init(inp, 0U) && sess.HasStraightLineSlice(),
                "vertex-varying CMP/JMPC must still build inline slice");
        Require(!sess.CanUseAffineBounds({0U, 1U, 2U, 3U}) &&
                    !sess.CanUseFixedAddrAffineBounds({0U, 1U, 2U, 3U}),
                "vertex-varying CMP/JMPC modifying live reg must not be affine");
        for (const float vx : {-1.0F, 1.0F}) {
            sh.Inputs[0] = {vx, 0.5F, 0.0F, 1.0F};
            Vec4 out{};
            Require(sess.Eval(sh.Inputs, out), "vertex-varying JMPC eval failed");
            const auto ref = sh.Run();
            Require(ref.Completed, "vertex-varying JMPC reference failed");
            RequireVector(out, ref.Outputs[0], "vertex-varying JMPC output mismatch");
        }
    }

    // 4. Forward no-else IFC modifying live reg + WritesCmp guard on a
    //    skipped dynamic IFC region whose CMP affects a later live JMPC.
    {
        Shader sh;
        const uint32_t all = sh.Desc("xyzw");
        sh.Floats[0] = {0.0F, 0.0F, 0.0F, 0.0F};
        sh.Floats[1] = {2.0F, -1.0F, 0.0F, 0.0F};
        sh.Floats[2] = {10.0F, 0.0F, 0.0F, 0.0F};
        sh.Code = {
            F1(MOV, R(0), V(0), 0, all),
            F1(MOV, R(2), C(0), 0, all),
            Cmp(C(1), R(2), GT, GT, all),       // c1.x > 0 (true), c1.y > 0 (false)
            F2(IFC, 5, 0, CondX, true, false),  // no-else IFC (dst=5, num=0): body is PC 4
            F1(ADD, R(0), C(2), R(0), all),     // executed when c1.x > 0
            F1(MOV, O(0), R(0), 0, all),
            F2(END, 0, 0),
        };
        PicaVertexProgramCpuInput inp;
        inp.Program = sh.Code;
        inp.Swizzles = sh.Descriptors;
        inp.FloatUniforms = &sh.Floats;
        inp.IntegerUniforms = &sh.Integers;
        inp.BooleanUniforms = &sh.Booleans;
        inp.EntryPoint = 0U;

        PicaVertexProgramOutputSession sess;
        Require(sess.Init(inp, 0U) && sess.HasStraightLineSlice() &&
                    sess.CanUseAffineBounds({0U, 1U, 2U, 3U}),
                "uniform CMP + no-else IFC must build affine inline slice");
        for (const float c1x : {2.0F, -2.0F}) {
            sh.Floats[1][0] = c1x;
            sh.Inputs[0] = {0.5F, 0.25F, 0.0F, 1.0F};
            Vec4 out{};
            Require(sess.Eval(sh.Inputs, out), "no-else IFC eval failed");
            const auto ref = sh.Run();
            Require(ref.Completed, "no-else IFC reference failed");
            RequireVector(out, ref.Outputs[0], "no-else IFC output mismatch");
        }

        // Skipped IFC region that writes ONLY CMP (no live reg writes) followed
        // by a live JMPC depending on CMP: WritesCmp guard must keep the slice
        // sound (never silently drop the CMP inside the skipped IFC!).
        Shader cmpGuard;
        const uint32_t gAll = cmpGuard.Desc("xyzw");
        cmpGuard.Floats[0] = {0.0F, 0.0F, 0.0F, 0.0F};
        cmpGuard.Floats[1] = {1.0F, 0.0F, 0.0F, 0.0F};
        cmpGuard.Floats[2] = {7.0F, 0.0F, 0.0F, 0.0F};
        cmpGuard.Code = {
            F1(MOV, R(0), V(0), 0, gAll),
            F1(MOV, R(2), C(1), 0, gAll),
            Cmp(C(0), V(0), LT, LT, gAll),         // cmp.x = (0 < v0.x) = (v0.x > 0)
            F2(IFC, 5, 0, CondX, true, false),     // if (v0.x > 0) {
            Cmp(C(0), R(2), GT, GT, gAll),         //   cmp.x = (0 > c1.x) = false (modifies CMP!)
            // } (PC 5)
            F2(JMPC, 7, 0, CondX, true, false),    // if (cmp.x) jump to PC 7
            F1(ADD, R(0), C(2), R(0), gAll),       // runs when cmp.x == false
            F1(MOV, O(0), R(0), 0, gAll),
            F2(END, 0, 0),
        };
        inp.Program = cmpGuard.Code;
        inp.Swizzles = cmpGuard.Descriptors;
        inp.FloatUniforms = &cmpGuard.Floats;
        Require(sess.Init(inp, 0U), "WritesCmp guard session init failed");
        for (const float vx : {-1.0F, 1.0F}) {
            cmpGuard.Inputs[0] = {vx, 0.0F, 0.0F, 1.0F};
            Vec4 out{};
            Require(sess.Eval(cmpGuard.Inputs, out), "WritesCmp guard eval failed");
            const auto ref = cmpGuard.Run();
            Require(ref.Completed, "WritesCmp guard reference failed");
            RequireVector(out, ref.Outputs[0], "WritesCmp guard output mismatch");
        }
    }
}

void TestGeometryEmitAndSetEmit() {
    gSection = "geometry emit and setemit";
    constexpr uint32_t kOpEmit = 0x2AU;
    constexpr uint32_t kOpSetEmit = 0x2BU;
    const auto setEmit = [](uint32_t vtxId, bool primEmit, bool winding) -> uint32_t {
        return (kOpSetEmit << 26U) | ((vtxId & 3U) << 24U) | (primEmit ? (1U << 23U) : 0U) |
               (winding ? (1U << 22U) : 0U);
    };
    const auto emit = []() -> uint32_t { return kOpEmit << 26U; };

    Shader gs;
    const uint32_t all = gs.Desc("xyzw");
    gs.Floats[0] = {1.0F, 0.0F, 0.0F, 1.0F};
    gs.Floats[1] = {0.0F, 1.0F, 0.0F, 1.0F};
    gs.Floats[2] = {-1.0F, 0.0F, 0.0F, 1.0F};
    gs.Floats[3] = {0.0F, -1.0F, 0.0F, 1.0F};
    gs.Inputs[0] = {0.25F, 0.5F, 0.75F, 1.0F};
    gs.Code = {
        F1(MOV, O(0), C(0), 0, all),
        F1(MOV, O(1), V(0), 0, all),
        setEmit(0U, false, false),
        emit(),
        F1(MOV, O(0), C(1), 0, all),
        setEmit(1U, false, false),
        emit(),
        F1(MOV, O(0), C(2), 0, all),
        setEmit(2U, true, false),
        emit(),
        F1(MOV, O(0), C(3), 0, all),
        setEmit(0U, true, true),
        emit(),
        F2(END, 0, 0),
    };

    // Vertex-only evaluator must reject EMIT / SETEMIT cleanly.
    Require(!gs.Run().Completed, "vertex evaluator must reject geometry emit ops");

    struct CapturedEmit {
        uint8_t VertexId;
        bool PrimEmit;
        bool Winding;
        Vec4 Pos;
        Vec4 Color;
    };
    std::vector<CapturedEmit> captured;
    Sm3dlNativeGame::PicaGeometryEmitState emitState{};
    PicaVertexProgramCpuInput inp;
    inp.Program = gs.Code;
    inp.Swizzles = gs.Descriptors;
    inp.FloatUniforms = &gs.Floats;
    inp.IntegerUniforms = &gs.Integers;
    inp.BooleanUniforms = &gs.Booleans;
    inp.EntryPoint = 0U;

    const bool ok = Sm3dlNativeGame::EvaluatePicaGeometryProgramOnCpu(
        inp, gs.Inputs, emitState,
        [&](const std::array<Vec4, 16>& outputs, const Sm3dlNativeGame::PicaGeometryEmitState& st) {
            captured.push_back({st.VertexId, st.PrimEmit, st.Winding, outputs[0], outputs[1]});
        });
    Require(ok && captured.size() == 4U, "geometry program did not emit 4 vertices");
    Require(captured[0].VertexId == 0U && !captured[0].PrimEmit && !captured[0].Winding,
            "emit 0 state mismatch");
    RequireVector(captured[0].Pos, gs.Floats[0], "emit 0 pos");
    RequireVector(captured[0].Color, gs.Inputs[0], "emit 0 color");
    Require(captured[1].VertexId == 1U && !captured[1].PrimEmit && !captured[1].Winding,
            "emit 1 state mismatch");
    RequireVector(captured[1].Pos, gs.Floats[1], "emit 1 pos");
    Require(captured[2].VertexId == 2U && captured[2].PrimEmit && !captured[2].Winding,
            "emit 2 state mismatch");
    RequireVector(captured[2].Pos, gs.Floats[2], "emit 2 pos");
    Require(captured[3].VertexId == 0U && captured[3].PrimEmit && captured[3].Winding,
            "emit 3 state mismatch");
    RequireVector(captured[3].Pos, gs.Floats[3], "emit 3 pos");
    // Emit state persists across invocations within a draw.
    Require(emitState.VertexId == 0U && emitState.PrimEmit && emitState.Winding,
            "emit state did not persist after invocation");
}

int main() {
    TestEncoders();
    TestBinaryArithmetic();
    TestUnaryArithmetic();
    TestOperandDescriptors();
    TestDescriptorIdWidth();
    TestRelativeAddressing();
    TestLoops();
    TestBreak();
    TestCompareOperators();
    TestConditionalFlow();
    TestUniformFlow();
    TestCalls();
    TestJumpsAndScopes();
    TestEntryPointAndFailures();
    TestFloatRules();
    TestRowTracking();
    TestIndexedBranchFilter();
    TestRandomEquivalenceAgainstReference();
    TestProgramIdentityCache();
    TestStaticFlatteningAndOutputSlice();
    TestLoopUnrollingDeadBranchSlicingAndAffine();
    TestBoundedCallEarlyExitAndInlineConditionalSlices();
    TestGeometryEmitAndSetEmit();
    std::cout << "sm3dl_pica_vertex_program_cpu_tests: ok\n";
    return 0;
}
