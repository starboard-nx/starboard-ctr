#include "sm3dl_switch_shader_precompile.h"

#include "fast/backends/gfx_deko3d_shader_pack.h"
#include "fast/backends/pica_ab_cycle.h"
#include "fast/renderer3ds/pica_gl_shader_dialect.h"
#include "sm3dl_native_pica_fragment_shader_gen.h"
#include "sm3dl_native_pica_tev_expressions.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

void Require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

std::vector<uint8_t> MakeSyntheticDksh(uint32_t scratchBytes, uint8_t tag) {
    // Minimal valid DKSH layout accepted by DkshLayoutValid & DkshPerWarpScratchBytes:
    // header[6] = {magic, header_sz=24, control_sz=64, code_sz=32, programs_off=24, num_programs=1}
    // program header at offset 24: per_warp_scratch_sz at +20 (offset 44).
    std::vector<uint8_t> dksh(96U, tag);
    const uint32_t header[6] = {
        Fast::Deko3d::kDkshMagic,
        24U,
        64U,
        32U,
        24U,
        1U,
    };
    std::memcpy(dksh.data(), header, sizeof(header));
    std::memcpy(dksh.data() + 24U + 20U, &scratchBytes, sizeof(scratchBytes));
    return dksh;
}

void RunSyntheticTests() {
    const std::filesystem::path tmpDir =
        std::filesystem::temp_directory_path() / "sm3dl_switch_shader_precompile_tests";
    std::error_code ec;
    std::filesystem::remove_all(tmpDir, ec);
    std::filesystem::create_directories(tmpDir, ec);

    // 1. Stamp determinism and sensitivity to every input field.
    const std::string s1 = Sm3dlNativeGame::BuildShaderPrecompileStamp("abcd1234abcd1234", true, 300000000ULL, 3000000ULL, 1U);
    const std::string s2 = Sm3dlNativeGame::BuildShaderPrecompileStamp("abcd1234abcd1234", true, 300000000ULL, 3000000ULL, 1U);
    Require(s1 == s2, "precompile stamp must be deterministic");
    Require(s1 != Sm3dlNativeGame::BuildShaderPrecompileStamp("deadbeef00000000", true, 300000000ULL, 3000000ULL, 1U),
            "stamp must change when UAM identity changes");
    Require(s1 != Sm3dlNativeGame::BuildShaderPrecompileStamp("abcd1234abcd1234", false, 300000000ULL, 3000000ULL, 1U),
            "stamp must change when fast-math mode changes");
    Require(s1 != Sm3dlNativeGame::BuildShaderPrecompileStamp("abcd1234abcd1234", true, 300000001ULL, 3000000ULL, 1U),
            "stamp must change when romfs size changes");

    // 2. WriteDeko3dShaderPack: sorting, dedup, oversized-scratch rejection, atomic overwrite, ShaderPackIndex::Parse.
    const auto dkshA = MakeSyntheticDksh(1024U, 0x11U);
    const auto dkshB = MakeSyntheticDksh(4096U, 0x22U);
    const auto dkshTooBigScratch = MakeSyntheticDksh(Fast::Deko3d::kPerWarpScratchBytes + 512U, 0x33U);
    const std::filesystem::path packPath = tmpDir / "deko3d-fast.pack";
    std::vector<Sm3dlNativeGame::CompiledShaderBlob> entries = {
        {Fast::Deko3d::ShaderStage::Fragment, 0x9000ULL, dkshB},
        {Fast::Deko3d::ShaderStage::Vertex, 0x1000ULL, dkshA},
        {Fast::Deko3d::ShaderStage::Vertex, 0x1000ULL, dkshA}, // duplicate key
        {Fast::Deko3d::ShaderStage::Fragment, 0x5000ULL, dkshTooBigScratch}, // rejected scratch
    };
    size_t written = 0U;
    std::string err;
    Require(Sm3dlNativeGame::WriteDeko3dShaderPack(packPath, entries, &written, &err),
            "WriteDeko3dShaderPack failed");
    Require(written == 2U, "WriteDeko3dShaderPack should deduplicate and drop excessive-scratch shaders");

    // Overwrite existing pack atomically (verifies Horizon EEXIST path too).
    Require(Sm3dlNativeGame::WriteDeko3dShaderPack(packPath, entries, &written, &err),
            "WriteDeko3dShaderPack overwrite failed");
    Require(written == 2U, "overwrite count mismatch");

    std::ifstream in(packPath, std::ios::binary | std::ios::ate);
    Require(static_cast<bool>(in), "could not reopen written DKP1 pack");
    std::vector<uint8_t> rawPack(static_cast<size_t>(in.tellg()));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(rawPack.data()), static_cast<std::streamsize>(rawPack.size()));
    Fast::Deko3d::ShaderPackIndex index;
    Require(index.Parse(std::move(rawPack), &err), "ShaderPackIndex::Parse rejected written pack");
    Require(index.Count() == 2U, "parsed pack count mismatch");
    Fast::Deko3d::ShaderStage stageOut = Fast::Deko3d::ShaderStage::Fragment;
    const auto foundV = index.Find(0x1000ULL, &stageOut);
    Require(foundV.size() == dkshA.size() && stageOut == Fast::Deko3d::ShaderStage::Vertex,
            "vertex entry lookup mismatch");
    const auto foundF = index.Find(0x9000ULL, &stageOut);
    Require(foundF.size() == dkshB.size() && stageOut == Fast::Deko3d::ShaderStage::Fragment,
            "fragment entry lookup mismatch");
    Require(index.Find(0x5000ULL).empty(), "excessive-scratch shader must not be in pack");

    // 3. Resumable partial log: append, truncate mid-record, and verify clean partial recovery.
    const std::filesystem::path partPath = tmpDir / "deko3d-fast.pack.part";
    std::vector<Sm3dlNativeGame::CompiledShaderBlob> batch1 = {
        {Fast::Deko3d::ShaderStage::Vertex, 0x1000ULL, dkshA},
        {Fast::Deko3d::ShaderStage::Fragment, 0x9000ULL, dkshB},
    };
    Require(Sm3dlNativeGame::AppendPartialPrecompileLog(partPath, batch1), "append batch1 failed");
    // Simulate power loss / HOME close writing half of a third record.
    {
        std::ofstream corrupt(partPath, std::ios::binary | std::ios::app);
        const uint8_t garbage[11] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
        corrupt.write(reinterpret_cast<const char*>(garbage), sizeof(garbage));
    }
    std::vector<Sm3dlNativeGame::CompiledShaderBlob> recovered;
    const size_t nRecovered = Sm3dlNativeGame::LoadPartialPrecompileLog(partPath, recovered);
    Require(nRecovered == 2U && recovered.size() == 2U,
            "LoadPartialPrecompileLog must recover valid prefix and ignore truncated tail");
    Require(recovered[0].Key == 0x1000ULL && recovered[1].Key == 0x9000ULL,
            "recovered partial log keys mismatch");

    // Verify incremental-upgrade stamp matching (same UAM + fast-math across recipe versions).
    const std::string v1Fast = Sm3dlNativeGame::BuildShaderPrecompileStamp("abc123", true, 300U, 100U, 1U);
    const std::string v1Exact = Sm3dlNativeGame::BuildShaderPrecompileStamp("abc123", false, 300U, 100U, 1U);
    const std::string v1Other = Sm3dlNativeGame::BuildShaderPrecompileStamp("def456", true, 300U, 100U, 1U);
    Require(Sm3dlNativeGame::ShaderPrecompileStampMatchesCompiler(v1Fast, "abc123", true),
            "v1 fast stamp must match same compiler + fastMath=true for incremental reuse");
    Require(!Sm3dlNativeGame::ShaderPrecompileStampMatchesCompiler(v1Fast, "abc123", false),
            "fast stamp must not match fastMath=false");
    Require(Sm3dlNativeGame::ShaderPrecompileStampMatchesCompiler(v1Exact, "abc123", false),
            "exact stamp must match fastMath=false");
    Require(!Sm3dlNativeGame::ShaderPrecompileStampMatchesCompiler(v1Other, "abc123", true),
            "different UAM compiler must not reuse previous pack");
    Require(!Sm3dlNativeGame::ShaderPrecompileStampMatchesCompiler(v1Fast, "", true),
            "empty compiler identity must not match");

    // Verify compatible-recipe stamp checks for zero-wait OTA upgrades.
    const std::string v2Fast = Sm3dlNativeGame::BuildShaderPrecompileStamp("abc123", true, 300U, 100U, 2U);
    const std::string v6Fast = Sm3dlNativeGame::BuildShaderPrecompileStamp("abc123", true, 300U, 100U, 6U);
    Require(Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(v6Fast, "abc123", true, 300U, 100U, 0U, 6U),
            "exact recipe version must match when minCompatible is 0");
    Require(!Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(v2Fast, "abc123", true, 300U, 100U, 0U, 6U),
            "older recipe version must not match when minCompatible is 0");
    Require(Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(v2Fast, "abc123", true, 300U, 100U, 2U, 6U),
            "older recipe version at minCompatible must skip re-scan");
    Require(!Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(v1Fast, "abc123", true, 300U, 100U, 2U, 6U),
            "recipe version below minCompatible must trigger upgrade");
    Require(!Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(v2Fast, "def456", true, 300U, 100U, 2U, 6U),
            "different UAM compiler must not be treated as compatible");
    Require(!Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(v2Fast, "abc123", true, 301U, 100U, 2U, 6U),
            "changed romfs size must invalidate compatible stamp");

    // 4. BCH material TEV extraction from standalone .bch and SARC-wrapped .szs.
    {
        auto pushLe16 = [](std::vector<uint8_t>& buf, uint16_t v) {
            buf.push_back(static_cast<uint8_t>(v & 0xFFU));
            buf.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
        };
        auto pushLe32 = [](std::vector<uint8_t>& buf, uint32_t v) {
            for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFU));
        };
        // Minimal valid BCH with a single TEV stage 0 material command sublist ending in 0x23D.
        std::vector<uint8_t> bch;
        bch.insert(bch.end(), {'B', 'C', 'H', '\0', 0x21, 0x21, 0xE1, 0xA2});
        // mainOff, strOff, gpuOff (0x38), rawOff, rawExtOff, relocOff
        pushLe32(bch, 0x38U);
        pushLe32(bch, 0x38U);
        pushLe32(bch, 0x38U);
        pushLe32(bch, 0x78U);
        pushLe32(bch, 0x78U);
        pushLe32(bch, 0x78U);
        // mainLen, strLen, gpuLen (64 bytes = 16 words), rawLen, rawExtLen, relocLen
        pushLe32(bch, 0U);
        pushLe32(bch, 0U);
        pushLe32(bch, 64U);
        pushLe32(bch, 0U);
        pushLe32(bch, 0U);
        pushLe32(bch, 0U);
        // PICA GPU commands: reg 0x0C0 (tex0 * primary), 0x0C2 (modulate), 0x0E0, 0x23D end
        pushLe32(bch, 0x00000030U); pushLe32(bch, 0x000F00C0U);
        pushLe32(bch, 0x00000000U); pushLe32(bch, 0x000F00C1U);
        pushLe32(bch, 0x00010001U); pushLe32(bch, 0x000F00C2U);
        pushLe32(bch, 0x00000000U); pushLe32(bch, 0x000F00C4U);
        pushLe32(bch, 0x00000000U); pushLe32(bch, 0x000F00E0U);
        pushLe32(bch, 0x00000001U); pushLe32(bch, 0x000F023DU);
        pushLe32(bch, 0x00000000U); pushLe32(bch, 0x00000000U);
        pushLe32(bch, 0x00000000U); pushLe32(bch, 0x00000000U);

        // Wrap BCH inside a minimal hash-only little-endian SARC saved as test.szs.
        std::vector<uint8_t> sarc;
        sarc.insert(sarc.end(), {'S', 'A', 'R', 'C'});
        pushLe16(sarc, 0x14U); pushLe16(sarc, 0xFEFFU);
        const uint32_t dataOff = 0x40U;
        pushLe32(sarc, static_cast<uint32_t>(dataOff + bch.size()));
        pushLe32(sarc, dataOff);
        pushLe32(sarc, 0x01000000U);
        // SFAT (12 byte header + 1 node of 16 bytes = 28 bytes -> offset 0x30)
        sarc.insert(sarc.end(), {'S', 'F', 'A', 'T'});
        pushLe16(sarc, 0x0CU); pushLe16(sarc, 1U); pushLe32(sarc, 0x65U);
        pushLe32(sarc, 0x12345678U); pushLe32(sarc, 0U); pushLe32(sarc, 0U); pushLe32(sarc, static_cast<uint32_t>(bch.size()));
        // SFNT (8 bytes -> 0x38) + 8 pad -> 0x40
        sarc.insert(sarc.end(), {'S', 'F', 'N', 'T'});
        pushLe16(sarc, 0x08U); pushLe16(sarc, 0U);
        while (sarc.size() < dataOff) sarc.push_back(0U);
        sarc.insert(sarc.end(), bch.begin(), bch.end());

        const std::filesystem::path romDir = tmpDir / "bch_romfs";
        std::filesystem::create_directories(romDir, ec);
        {
            std::ofstream out(romDir / "test.szs", std::ios::binary);
            out.write(reinterpret_cast<const char*>(sarc.data()), static_cast<std::streamsize>(sarc.size()));
        }
        {
            std::ofstream out(romDir / "direct.bch", std::ios::binary);
            out.write(reinterpret_cast<const char*>(bch.data()), static_cast<std::streamsize>(bch.size()));
        }
        std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> bchJobs;
        Sm3dlNativeGame::StaticPrecompileExtractionStats bchStats;
        Require(Sm3dlNativeGame::ExtractStaticSm3dlShaders(romDir, {}, bchJobs, &bchStats, &err),
                "ExtractStaticSm3dlShaders must extract shaders from BCH and SARC-wrapped BCH");
        Require(bchStats.MaterialsScanned == 2U, "expected 2 BCH materials scanned (SARC + standalone)");
        Require(bchStats.UniqueFragmentJobs >= 2U,
                "expected both raster-depth and explicit-depth fragment shader jobs from BCH");
        bool sawRaster = false;
        bool sawExplicit = false;
        for (const auto& j : bchJobs) {
            if (j.Stage != Fast::Deko3d::ShaderStage::Fragment) continue;
            if (j.Glsl.find("gl_FragDepth = pica_depth;") != std::string::npos) {
                sawExplicit = true;
            } else {
                sawRaster = true;
            }
        }
        Require(sawRaster && sawExplicit,
                "BCH extraction must emit both fixed-function raster depth and explicit gl_FragDepth variants");
    }

    // 4b. BCH H3DMaterialParams bumpMode (+0xA6) vs bumpTex (+0xA7), cross-file H3DLUT IsAbsolute,
    // H3DLight point+multi-light expansion, and SPBD pre-baked PICA200 vertex+fragment command lists.
    {
        auto pushLe16 = [](std::vector<uint8_t>& buf, uint16_t v) {
            buf.push_back(static_cast<uint8_t>(v & 0xFFU));
            buf.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
        };
        auto pushLe32 = [](std::vector<uint8_t>& buf, uint32_t v) {
            for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFU));
        };
        auto makeBchFile = [&](const std::vector<uint8_t>& mainSec,
                               const std::vector<uint8_t>& strSec,
                               const std::vector<uint8_t>& gpuSec) {
            std::vector<uint8_t> bch;
            bch.insert(bch.end(), {'B', 'C', 'H', '\0', 0x21, 0x21, 0xE1, 0xA2});
            const uint32_t mainOff = 0x38U;
            const uint32_t strOff = mainOff + static_cast<uint32_t>(mainSec.size());
            const uint32_t gpuOff = strOff + static_cast<uint32_t>(strSec.size());
            const uint32_t endOff = gpuOff + static_cast<uint32_t>(gpuSec.size());
            pushLe32(bch, mainOff); pushLe32(bch, strOff); pushLe32(bch, gpuOff);
            pushLe32(bch, endOff);  pushLe32(bch, endOff); pushLe32(bch, endOff);
            pushLe32(bch, static_cast<uint32_t>(mainSec.size()));
            pushLe32(bch, static_cast<uint32_t>(strSec.size()));
            pushLe32(bch, static_cast<uint32_t>(gpuSec.size()));
            pushLe32(bch, 0U); pushLe32(bch, 0U); pushLe32(bch, 0U);
            bch.insert(bch.end(), mainSec.begin(), mainSec.end());
            bch.insert(bch.end(), strSec.begin(), strSec.end());
            bch.insert(bch.end(), gpuSec.begin(), gpuSec.end());
            return bch;
        };

        // (a) Separate LUT + LightSet BCH (gpuLen == 0) declaring unsigned D0 LUT "LutTbl"/"SpecAbs"
        //     and 2 lights including an attenuated point light.
        std::vector<uint8_t> lutStr;
        const char lutStrings[] = "LutTbl\0SpecAbs\0";
        lutStr.insert(lutStr.end(), lutStrings, lutStrings + sizeof(lutStrings));
        while ((lutStr.size() & 3U) != 0U) lutStr.push_back(0U);

        std::vector<uint8_t> lutMain(0x140U, 0U);
        auto writeU32At = [](std::vector<uint8_t>& buf, size_t off, uint32_t v) {
            std::memcpy(buf.data() + off, &v, 4U);
        };
        // ContentHeader [4] LUTs: ptr=0x50, cnt=1
        writeU32At(lutMain, 48U, 0x50U);
        writeU32At(lutMain, 52U, 1U);
        // ContentHeader [5] Lights: ptr=0x80, cnt=2
        writeU32At(lutMain, 60U, 0x80U);
        writeU32At(lutMain, 64U, 2U);
        // LUT ptr table @ 0x50 -> H3DLUT @ 0x54
        writeU32At(lutMain, 0x50U, 0x54U);
        writeU32At(lutMain, 0x54U, 0x64U); // samplersPtr
        writeU32At(lutMain, 0x58U, 1U);    // samplersCnt
        writeU32At(lutMain, 0x60U, 0U);    // tableNameOff = "LutTbl"
        // Sampler[0] @ 0x64: flags=1 (IsAbsolute=true), nameOff=7 ("SpecAbs")
        writeU32At(lutMain, 0x64U, 1U);
        writeU32At(lutMain, 0x70U, 7U);
        // Lights ptr table @ 0x80 -> light0 @ 0x90 (Point+Atten), light1 @ 0xD0 (Directional)
        writeU32At(lutMain, 0x80U, 0x90U);
        writeU32At(lutMain, 0x84U, 0xD0U);
        writeU32At(lutMain, 0x90U + 0x28U, 0x0002010AU); // type=2 (Point), flags=0x0A (DistAtten)
        writeU32At(lutMain, 0xD0U + 0x28U, 0x00000102U); // type=0 (Directional)

        // (b) Model BCH with structured H3DMaterialParams:
        //     bumpMode=1 (+0xA6), bumpTex=0 (+0xA7), lutFlags=D0(0x01), fresnel=0,
        //     referencing ("LutTbl", "SpecAbs") on D0 slot (+0xD4 / +0xEC).
        std::vector<uint8_t> matGpu;
        // Stage 0: primary_fragment_color (src=1) * tex1 (src=4) -> lit material using tex1 while tex0 is bump
        pushLe32(matGpu, 0x00000041U); pushLe32(matGpu, 0x000F00C0U);
        pushLe32(matGpu, 0x00000000U); pushLe32(matGpu, 0x000F00C1U);
        pushLe32(matGpu, 0x00010001U); pushLe32(matGpu, 0x000F00C2U);
        pushLe32(matGpu, 0x00000000U); pushLe32(matGpu, 0x000F00C4U);
        pushLe32(matGpu, 0x00000000U); pushLe32(matGpu, 0x000F00E0U);
        pushLe32(matGpu, 0x00000001U); pushLe32(matGpu, 0x000F023DU);

        std::vector<uint8_t> matMain(0x160U, 0U);
        const size_t mp = 0x50U;
        writeU32At(matMain, mp + 0x04U, 0x00010001U); // LightEnabled=1, bumpRenorm=1
        writeU32At(matMain, mp + 0xA4U, 0x00010001U); // lutFlags=D0(1), fresnel=0, bumpMode=1 (+A6), bumpTex=0 (+A7)
        writeU32At(matMain, mp + 0xA8U, 0x02222222U); // placeholder all-signed 0x1D0
        writeU32At(matMain, mp + 0xACU, 0x000F01D0U);
        writeU32At(matMain, mp + 0xB0U, 0x00000000U);
        writeU32At(matMain, mp + 0xB4U, 0x000F01D1U);
        writeU32At(matMain, mp + 0xB8U, 0x00000000U);
        writeU32At(matMain, mp + 0xBCU, 0x000F01D2U);
        writeU32At(matMain, mp + 0xC8U, 0U);
        writeU32At(matMain, mp + 0xCCU, static_cast<uint32_t>(matGpu.size() / 4U));
        writeU32At(matMain, mp + 0xD4U, 0U); // D0 table = "LutTbl" (offset 0)
        writeU32At(matMain, mp + 0xECU, 7U); // D0 sampler = "SpecAbs" (offset 7)

        // (c) Minimal SPBD blob inside a SARC containing a pre-baked PICA200 VSH (0x000F02CB)
        //     and a 6-stage particle TEV + MATC alpha-test block.
        std::vector<uint8_t> spbd(0x40U, 0U);
        std::memcpy(spbd.data(), "SPBD", 4U);
        // Pre-baked VSH: 1-instruction `end` (0x88000000) with output0 = position
        pushLe32(spbd, 0U);           pushLe32(spbd, 0x000F02CBU);
        pushLe32(spbd, 0x88000000U);  pushLe32(spbd, 0x000F02CCU);
        pushLe32(spbd, 0U);           pushLe32(spbd, 0x000F02D5U);
        pushLe32(spbd, 0U);           pushLe32(spbd, 0x000F02D6U);
        pushLe32(spbd, 0x7FFF0000U);  pushLe32(spbd, 0x000F02BAU);
        pushLe32(spbd, 0x00000001U);  pushLe32(spbd, 0x000F02BDU);
        pushLe32(spbd, 0x00000001U);  pushLe32(spbd, 0x000F004FU);
        pushLe32(spbd, 0x03020100U);  pushLe32(spbd, 0x000F0050U);
        pushLe32(spbd, 0xEAD0FEADU);  pushLe32(spbd, 0xEAD0FEADU);
        // Pre-baked particle TEV (stages 0..5) + MATC alpha-test (> ref)
        const uint32_t stageRegs[6] = {0x0C0U, 0x0C8U, 0x0D0U, 0x0D8U, 0x0F0U, 0x0F8U};
        for (size_t s = 0U; s < 6U; ++s) {
            pushLe32(spbd, s == 0U ? 0x0EE30EE3U : 0x0FFF0FFFU);
            pushLe32(spbd, 0x804F0000U | stageRegs[s]);
            pushLe32(spbd, s == 0U ? 0x00002000U : 0U); // tex0.r alpha on stage 0
            pushLe32(spbd, 0U);
            pushLe32(spbd, 0U);
            pushLe32(spbd, 0U);
        }
        pushLe32(spbd, 0U); pushLe32(spbd, 0x000200E0U);
        spbd.insert(spbd.end(), {'M', 'A', 'T', 'C'});
        pushLe32(spbd, 2U); // 2 words in MATC
        pushLe32(spbd, 0x00008061U); pushLe32(spbd, 0x00030104U);

        std::vector<uint8_t> spbdSarc;
        spbdSarc.insert(spbdSarc.end(), {'S', 'A', 'R', 'C'});
        pushLe16(spbdSarc, 0x14U); pushLe16(spbdSarc, 0xFEFFU);
        const uint32_t spbdDataOff = 0x40U;
        pushLe32(spbdSarc, static_cast<uint32_t>(spbdDataOff + spbd.size()));
        pushLe32(spbdSarc, spbdDataOff);
        pushLe32(spbdSarc, 0x01000000U);
        spbdSarc.insert(spbdSarc.end(), {'S', 'F', 'A', 'T'});
        pushLe16(spbdSarc, 0x0CU); pushLe16(spbdSarc, 1U); pushLe32(spbdSarc, 0x65U);
        pushLe32(spbdSarc, 0xAABBCCDDU); pushLe32(spbdSarc, 0U); pushLe32(spbdSarc, 0U);
        pushLe32(spbdSarc, static_cast<uint32_t>(spbd.size()));
        spbdSarc.insert(spbdSarc.end(), {'S', 'F', 'N', 'T'});
        pushLe16(spbdSarc, 0x08U); pushLe16(spbdSarc, 0U);
        while (spbdSarc.size() < spbdDataOff) spbdSarc.push_back(0U);
        spbdSarc.insert(spbdSarc.end(), spbd.begin(), spbd.end());

        const std::filesystem::path advDir = tmpDir / "bch_spbd_romfs";
        std::filesystem::create_directories(advDir, ec);
        const auto lutBch = makeBchFile(lutMain, lutStr, {});
        const auto matBch = makeBchFile(matMain, lutStr, matGpu);
        {
            std::ofstream out(advDir / "lut_and_lights.bch", std::ios::binary);
            out.write(reinterpret_cast<const char*>(lutBch.data()), static_cast<std::streamsize>(lutBch.size()));
        }
        {
            std::ofstream out(advDir / "model.bch", std::ios::binary);
            out.write(reinterpret_cast<const char*>(matBch.data()), static_cast<std::streamsize>(matBch.size()));
        }
        {
            std::ofstream out(advDir / "effects.szs", std::ios::binary);
            out.write(reinterpret_cast<const char*>(spbdSarc.data()), static_cast<std::streamsize>(spbdSarc.size()));
        }

        std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> advJobs;
        Sm3dlNativeGame::StaticPrecompileExtractionStats advStats;
        Require(Sm3dlNativeGame::ExtractStaticSm3dlShaders(advDir, {}, advJobs, &advStats, &err),
                "ExtractStaticSm3dlShaders failed on BCH LUT/light + SPBD fixture");
        Require(advStats.UniqueVertexJobs >= 1U, "SPBD pre-baked VSH command list must emit vertex shader job");
        bool sawBumpTex0UnsignedD0 = false;
        bool sawPtAndDir = false;
        bool sawPt2AndDir = false;
        bool sawPt3 = false;
        bool sawSpbdAlphaTest = false;
        for (const auto& j : advJobs) {
            if (j.Stage != Fast::Deko3d::ShaderStage::Fragment) continue;
            if (j.Glsl.find("pica_bump_sample = pica_sample_texture0(") != std::string::npos &&
                j.Glsl.find("pica_lighting_lut_unsigned(0,") != std::string::npos) {
                sawBumpTex0UnsignedD0 = true;
                if (j.Glsl.find("lighting_position[0].xyz + pica_view") != std::string::npos &&
                    j.Glsl.find("lighting_position[1].xyz;") != std::string::npos) {
                    sawPtAndDir = true;
                }
                if (j.Glsl.find("lighting_position[0].xyz + pica_view") != std::string::npos &&
                    j.Glsl.find("lighting_position[1].xyz + pica_view") != std::string::npos &&
                    j.Glsl.find("lighting_position[2].xyz;") != std::string::npos) {
                    sawPt2AndDir = true;
                }
                if (j.Glsl.find("lighting_position[0].xyz + pica_view") != std::string::npos &&
                    j.Glsl.find("lighting_position[1].xyz + pica_view") != std::string::npos &&
                    j.Glsl.find("lighting_position[2].xyz + pica_view") != std::string::npos &&
                    j.Glsl.find("pica_lighting_lut_unsigned(18,") != std::string::npos) {
                    sawPt3 = true;
                }
            }
            if (j.Glsl.find("pica_tex_sample0.r") != std::string::npos &&
                j.Glsl.find("alpha_reference) discard;") != std::string::npos) {
                sawSpbdAlphaTest = true;
            }
        }
        Require(sawBumpTex0UnsignedD0,
                "BCH must decode bumpMode(+0xA6)/bumpTex(+0xA7) on tex0 and apply cross-file H3DLUT IsAbsolute");
        Require(sawPtAndDir,
                "BCH with LightSet point lights must emit attenuated point + directional 2-light shader variant");
        Require(sawPt2AndDir,
                "BCH with multi-light LightSets must emit 2 attenuated point + directional 3-light shader variant");
        Require(sawPt3,
                "BCH with multi-light LightSets must emit 3 attenuated point-light shader variant");
        Require(sawSpbdAlphaTest,
                "SPBD TEV + MATC extraction must emit particle fragment shader with alpha test");
    }

    // 5. Stage-weighted ETA avoids 4x inflation during the opening vertex batch.
    {
        const double etaDuringVert = Sm3dlNativeGame::EstimatePrecompileRemainingSeconds(
            24U, 27U, 13.2, 0U, 1566U, 0.0);
        // 27 * 0.55 + 1566 * (0.55 / 4.0) = 14.85 + 215.325 = 230.175s (vs ~876s unweighted).
        Require(etaDuringVert > 220.0 && etaDuringVert < 240.0,
                "vertex-only ETA must scale fragment remainder rather than using raw vertex rate");
        const double etaWithBoth = Sm3dlNativeGame::EstimatePrecompileRemainingSeconds(
            51U, 0U, 28.05, 100U, 1466U, 13.0);
        // 1466 * 0.13 = 190.58s
        Require(etaWithBoth > 188.0 && etaWithBoth < 193.0,
                "measured fragment rate must drive fragment remainder directly");
        Require(Sm3dlNativeGame::EstimatePrecompileRemainingSeconds(51U, 0U, 28.0, 1566U, 0U, 200.0) == 0.0,
                "zero remaining work must report 0s ETA");
    }

    // 6. Static extraction always includes all 12 parametric (uber) fallback
    // fragment shaders so offline fast packs never drop draws on cache miss.
    {
        const std::filesystem::path emptyRomfs = tmpDir / "empty_romfs";
        const std::filesystem::path emptyCode = tmpDir / "empty_code.bin";
        std::filesystem::create_directories(emptyRomfs, ec);
        {
            std::ofstream out(emptyCode, std::ios::binary | std::ios::trunc);
            out.write("0000", 4);
        }
        std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> jobs;
        Sm3dlNativeGame::StaticPrecompileExtractionStats stats;
        std::string extErr;
        Require(Sm3dlNativeGame::ExtractStaticSm3dlShaders(emptyRomfs, emptyCode, jobs, &stats, &extErr),
                ("ExtractStaticSm3dlShaders failed on empty romfs: " + extErr).c_str());
        Require(stats.GenerationFailures == 0U, "expected zero generation failures on empty romfs");
        std::unordered_set<uint64_t> jobKeys;
        size_t uberJobs = 0U;
        for (const auto& j : jobs) {
            if (j.Stage == Fast::Deko3d::ShaderStage::Fragment) {
                jobKeys.insert(j.Key);
                if (j.PriorityWeight >= 1000000U) {
                    ++uberJobs;
                }
            }
        }
        Require(uberJobs == 12U, "expected all 12 parametric uber fragment shaders to be emitted");
        for (unsigned index = 0U; index < 12U; ++index) {
            const bool lighting = index >= 8U || (index & 1U) != 0U;
            const bool integerTex0 = index >= 8U ? ((index - 8U) & 1U) != 0U : (index & 2U) != 0U;
            const bool procTex = index >= 8U ? ((index - 8U) & 2U) != 0U : (index & 4U) != 0U;
            const bool usesLuts = index < 8U;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader generated;
            std::string uberErr;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaParametricBaseFragmentShader(
                        lighting, integerTex0, generated, &uberErr, procTex, usesLuts),
                    "GenerateSm3dlPicaParametricBaseFragmentShader failed");
            std::string translated;
            Require(Fast::Renderer3ds::TranslatePicaShaderToOpenGl43(generated.Source, translated, &uberErr),
                    "TranslatePicaShaderToOpenGl43 failed for parametric uber shader");
            const uint64_t key = Fast::Deko3d::ShaderTextKey(Fast::Deko3d::ShaderStage::Fragment, translated);
            Require(jobKeys.count(key) == 1U, "missing parametric uber shader key in extracted job list");
        }
    }

    // 7. Host extraction emits both v6 and canonicalized VS variants for normquat
    //    vertex shaders (deduped to 1 when no normquat semantics are output),
    //    keeps kSwitchShaderPrecompileRecipeVersion at 8U for fresh/v8 Maxwell
    //    fast-math packs, NEVER invalidates existing recipe 2..7 user packs
    //    into a 300s blocking boot wait, aligns runtime v7/v8 fast-math dialect
    //    to the on-disk pack, and caps any update recompile at <= 15s.
    {
        Require(Sm3dlNativeGame::kSwitchShaderPrecompileRecipeVersion == 8U,
                "kSwitchShaderPrecompileRecipeVersion must be 8U");
        Require(Sm3dlNativeGame::kSwitchShaderPrecompileFastCodegenMinVersion == 2U &&
                    Sm3dlNativeGame::kSwitchShaderPrecompileMinCompatibleRecipeVersion == 2U &&
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(2U, true) == 2U &&
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(0U, true) == 2U &&
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(6U, true) == 6U &&
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(2U, true, true) == 8U &&
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(0U, true, true) == 8U &&
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(9U, true, true) == 9U &&
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(2U, false) == 2U &&
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(0U, false) == 2U,
                "EffectiveMinCompatibleShaderRecipeVersion must preserve recipe >= 2 compatibility by default");

        // Regression guard: existing recipe=2 and recipe=6 SD packs MUST remain
        // 100% compatible on boot for both fastMath=true and fastMath=false
        // so updating .nro NEVER triggers a blocking shader recompile wait.
        const std::string titleR2Fast =
            Sm3dlNativeGame::BuildShaderPrecompileStamp("e876af5a8ae43fb2", true, 300000000ULL, 3000000ULL, 2U);
        const std::string titleR6Fast =
            Sm3dlNativeGame::BuildShaderPrecompileStamp("e876af5a8ae43fb2", true, 650000000ULL, 4000000ULL, 6U);
        const std::string titleR2Exact =
            Sm3dlNativeGame::BuildShaderPrecompileStamp("e876af5a8ae43fb2", false, 300000000ULL, 3000000ULL, 2U);
        const std::string titleR6Exact =
            Sm3dlNativeGame::BuildShaderPrecompileStamp("e876af5a8ae43fb2", false, 650000000ULL, 4000000ULL, 6U);
        const std::string freshR8Fast =
            Sm3dlNativeGame::BuildShaderPrecompileStamp("e876af5a8ae43fb2", true, 300000000ULL, 3000000ULL, 8U);
        Require(Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(
                    titleR2Fast, "e876af5a8ae43fb2", true, 300000000ULL, 3000000ULL,
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(2U, true)),
                "existing recipe=2 fast-math stamp must stay compatible with zero boot recompile");
        Require(Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(
                    titleR6Fast, "e876af5a8ae43fb2", true, 650000000ULL, 4000000ULL,
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(2U, true)),
                "existing recipe=6 fast-math stamp must stay compatible with zero boot recompile");
        Require(Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(
                    titleR2Fast, "e876af5a8ae43fb2", true, 300000000ULL, 3000000ULL,
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(0U, true)),
                "titles with default MinCompatibleShaderRecipeVersion=0 must still accept recipe=2 packs");
        Require(Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(
                    titleR2Exact, "e876af5a8ae43fb2", false, 300000000ULL, 3000000ULL,
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(2U, false)) &&
                    Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(
                        titleR6Exact, "e876af5a8ae43fb2", false, 650000000ULL, 4000000ULL,
                        Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(2U, false)) &&
                    Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(
                        freshR8Fast, "e876af5a8ae43fb2", true, 300000000ULL, 3000000ULL,
                        Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(2U, true)),
                "exact recipe 2/6 and fresh recipe 8 stamps must remain compatible");

        // Recipe parser + runtime fast-math dialect matching.
        uint32_t parsedVer = 0U;
        Require(Sm3dlNativeGame::ParseShaderPrecompileStampRecipeVersion(titleR2Fast, parsedVer) && parsedVer == 2U &&
                    Sm3dlNativeGame::ParseShaderPrecompileStampRecipeVersion(titleR6Fast, parsedVer) && parsedVer == 6U &&
                    Sm3dlNativeGame::ParseShaderPrecompileStampRecipeVersion(freshR8Fast, parsedVer) && parsedVer == 8U &&
                    !Sm3dlNativeGame::ParseShaderPrecompileStampRecipeVersion("bad=1 ", parsedVer),
                "ParseShaderPrecompileStampRecipeVersion must parse recipe numbers cleanly");
        Require(!Sm3dlNativeGame::ResolveFastMathV8Mode(true, true, 2U) &&
                    !Sm3dlNativeGame::ResolveFastMathV8Mode(true, true, 6U) &&
                    !Sm3dlNativeGame::ResolveFastMathV8Mode(true, true, 0U) &&
                    Sm3dlNativeGame::ResolveFastMathV8Mode(true, true, 8U) &&
                    Sm3dlNativeGame::ResolveFastMathV8Mode(true, false, 0U) &&
                    !Sm3dlNativeGame::ResolveFastMathV8Mode(false, false, 0U) &&
                    Sm3dlNativeGame::ResolveFastMathV8Mode(
                        true, true, 6U, Sm3dlNativeGame::FastMathV8Override::ForceV8) &&
                    !Sm3dlNativeGame::ResolveFastMathV8Mode(
                        true, true, 8U, Sm3dlNativeGame::FastMathV8Override::ForceLegacyV7),
                "ResolveFastMathV8Mode must match existing pre-v8 packs to legacy v7 dialect and fresh/v8 packs to v8");

        // Regression guard: ANY update precompile when an existing pack is present
        // MUST be hard-capped at <= 15s (well under the 20s user ceiling), while
        // fresh first-time setups remain uncapped and resumable.
        const auto updateBudget = Sm3dlNativeGame::ComputePrecompileBootBudget(/*hasValidExistingPack=*/true);
        const auto freshBudget = Sm3dlNativeGame::ComputePrecompileBootBudget(/*hasValidExistingPack=*/false);
        Require(updateBudget.IsUpdate &&
                    updateBudget.MaxWallSeconds > 0.0 &&
                    updateBudget.MaxWallSeconds <= 15.0 &&
                    !Sm3dlNativeGame::ShouldStopPrecompileForBudget(updateBudget, 14.99) &&
                    Sm3dlNativeGame::ShouldStopPrecompileForBudget(updateBudget, 15.0) &&
                    Sm3dlNativeGame::ShouldStopPrecompileForBudget(updateBudget, 20.0) &&
                    !freshBudget.IsUpdate &&
                    freshBudget.MaxWallSeconds == 0.0 &&
                    !Sm3dlNativeGame::ShouldStopPrecompileForBudget(freshBudget, 300.0),
                "update precompile budget must hard-cap blocking boot wait at <= 15s");

        // Update-cap priority ordering must place parametric uber fallbacks first,
        // then vertex shaders, then specialized fragments by frequency weight.
        Sm3dlNativeGame::StaticPrecompileShaderJob fragLow{
            Fast::Deko3d::ShaderStage::Fragment, 10ULL, 5U, "fragLow"};
        Sm3dlNativeGame::StaticPrecompileShaderJob fragHigh{
            Fast::Deko3d::ShaderStage::Fragment, 20ULL, 250U, "fragHigh"};
        Sm3dlNativeGame::StaticPrecompileShaderJob vertJob{
            Fast::Deko3d::ShaderStage::Vertex, 30ULL, 10U, "vert"};
        Sm3dlNativeGame::StaticPrecompileShaderJob uberJob{
            Fast::Deko3d::ShaderStage::Fragment, 40ULL, 1000000U, "uber"};
        std::vector<const Sm3dlNativeGame::StaticPrecompileShaderJob*> orderTest{
            &fragLow, &vertJob, &fragHigh, &uberJob};
        Sm3dlNativeGame::OrderPendingPrecompileJobs(orderTest, /*prioritizeForUpdateCap=*/true);
        Require(orderTest.size() == 4U &&
                    orderTest[0] == &uberJob &&
                    orderTest[1] == &vertJob &&
                    orderTest[2] == &fragHigh &&
                    orderTest[3] == &fragLow,
                "OrderPendingPrecompileJobs must prioritize ubers -> vertex -> weighted fragments under update cap");

        // Verify fast-math specialized lit fragment shader translates cleanly to GL 4.3 with early_fragment_tests.
        {
            struct ScopedFastMath {
                uint32_t Prev = 0U;
                ScopedFastMath() {
                    Prev = Fast::PicaAbCycle::gState.Bits.load(std::memory_order_relaxed);
                    Fast::PicaAbCycle::gState.Bits.store(Prev ^ Fast::PicaAbCycle::kShader,
                                                         std::memory_order_relaxed);
                }
                ~ScopedFastMath() {
                    Fast::PicaAbCycle::gState.Bits.store(Prev, std::memory_order_relaxed);
                }
            } fastScope;
            auto pkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>();
            auto luts = std::make_shared<Sm3dlNativeGame::Sm3dlPicaLightingLutState>();
            luts->ContentHash = 1ULL;
            luts->ContentHashAvailable = true;
            pkt->LightingLuts = luts;
            pkt->Registers[0x08FU] = 1U;
            pkt->Registers[0x0C0U] = 0x00010012U;
            pkt->Registers[0x0C2U] = 0x00000001U;
            for (uint16_t passBase : {uint16_t{0x0C8U}, uint16_t{0x0D0U}, uint16_t{0x0D8U},
                                      uint16_t{0x0F0U}, uint16_t{0x0F8U}}) {
                pkt->Registers[passBase] = 0x000F000FU;
            }
            pkt->Registers[0x1C2U] = 1U;
            pkt->Registers[0x1C3U] = 0x00000000U;
            pkt->Registers[0x1C4U] = 0U;
            pkt->Registers[0x1D0U] = 0x02222222U;
            Sm3dlNativeGame::Sm3dlPicaDecodedDrawState st{};
            st.Viewport.ZBuffering = true;
            st.Viewport.DepthRange = -1.0F;
            st.Viewport.NearPlane = 0.0F;
            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader fsFast;
            std::string fsErr;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*pkt, st, fsFast, &fsErr),
                    ("fast-math fragment shader generation failed: " + fsErr).c_str());
            std::string gl43;
            Require(Fast::Renderer3ds::TranslatePicaShaderToOpenGl43(fsFast.Source, gl43, &fsErr),
                    ("TranslatePicaShaderToOpenGl43 failed on fast-math fragment shader: " + fsErr).c_str());
            Require(gl43.find("layout(early_fragment_tests) in;") != std::string::npos,
                    "GL 4.3 translated fast-math opaque fragment shader must preserve layout(early_fragment_tests) in;");
        }
        const auto pushLe32Local = [](std::vector<uint8_t>& out, uint32_t v) {
            out.push_back(static_cast<uint8_t>(v & 0xFFU));
            out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
            out.push_back(static_cast<uint8_t>((v >> 16U) & 0xFFU));
            out.push_back(static_cast<uint8_t>((v >> 24U) & 0xFFU));
        };
        const auto makeSpbdVs = [&](bool withNormquat) {
            std::vector<uint8_t> spbd(0x40U, 0U);
            std::memcpy(spbd.data(), "SPBD", 4U);
            pushLe32Local(spbd, 0U); pushLe32Local(spbd, 0x000F02CBU);
            pushLe32Local(spbd, 0x88000000U); pushLe32Local(spbd, 0x000F02CCU);
            pushLe32Local(spbd, 0U); pushLe32Local(spbd, 0x000F02D5U);
            pushLe32Local(spbd, 0U); pushLe32Local(spbd, 0x000F02D6U);
            pushLe32Local(spbd, 0x7FFF0000U); pushLe32Local(spbd, 0x000F02BAU);
            pushLe32Local(spbd, withNormquat ? 3U : 1U); pushLe32Local(spbd, 0x000F02BDU);
            pushLe32Local(spbd, withNormquat ? 2U : 1U); pushLe32Local(spbd, 0x000F004FU);
            pushLe32Local(spbd, 0x03020100U); pushLe32Local(spbd, 0x000F0050U);
            if (withNormquat) {
                pushLe32Local(spbd, 0x07060504U); pushLe32Local(spbd, 0x000F0051U);
            }
            pushLe32Local(spbd, 0xEAD0FEADU); pushLe32Local(spbd, 0xEAD0FEADU);
            return spbd;
        };

        const std::filesystem::path nqDir = tmpDir / "normquat_vs_romfs";
        std::filesystem::create_directories(nqDir, ec);
        {
            const auto blob = makeSpbdVs(false);
            std::ofstream out(nqDir / "plain.szs", std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
        }
        std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> plainJobs;
        Sm3dlNativeGame::StaticPrecompileExtractionStats plainStats;
        std::string nqErr;
        Require(Sm3dlNativeGame::ExtractStaticSm3dlShaders(nqDir, {}, plainJobs, &plainStats, &nqErr),
                ("ExtractStaticSm3dlShaders failed on plain SPBD VS: " + nqErr).c_str());
        Require(plainStats.UniqueVertexJobs == 1U,
                "VS without normquat semantics must emit exactly 1 deduplicated v6 vertex job");

        {
            const auto blob = makeSpbdVs(true);
            std::ofstream out(nqDir / "normquat.szs", std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
        }
        std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> bothJobs;
        Sm3dlNativeGame::StaticPrecompileExtractionStats bothStats;
        Require(Sm3dlNativeGame::ExtractStaticSm3dlShaders(nqDir, {}, bothJobs, &bothStats, &nqErr),
                ("ExtractStaticSm3dlShaders failed on normquat SPBD VS: " + nqErr).c_str());
        size_t canonicalizedVertCount = 0U;
        size_t plainVertCount = 0U;
        for (const auto& j : bothJobs) {
            if (j.Stage != Fast::Deko3d::ShaderStage::Vertex) continue;
            if (j.Glsl.find("canonicalize_normquat") != std::string::npos) {
                ++canonicalizedVertCount;
            } else {
                ++plainVertCount;
            }
        }
        Require(bothStats.UniqueVertexJobs == 3U && plainVertCount == 2U && canonicalizedVertCount == 1U,
                "host extraction must emit both v6 and canonicalized variants for normquat VS");
    }

    // 8. LzS\x01 + CMB v10 extraction.
    {
        const auto putLe16 = [](std::vector<uint8_t>& buf, size_t off, uint16_t v) {
            buf[off] = static_cast<uint8_t>(v & 0xFFU);
            buf[off + 1U] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
        };
        const auto putLe32 = [](std::vector<uint8_t>& buf, size_t off, uint32_t v) {
            buf[off] = static_cast<uint8_t>(v & 0xFFU);
            buf[off + 1U] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
            buf[off + 2U] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
            buf[off + 3U] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
        };
        // Build a synthetic CMB v10 with 1 lit material (alpha test GL_GREATER, polygon offset) + 1 unlit material.
        constexpr size_t kMatsOff = 0x50U;
        constexpr size_t kMatCount = 2U;
        constexpr size_t kMatStride = 0x16CU;
        constexpr size_t kCombOff = kMatsOff + 12U + kMatCount * kMatStride;
        constexpr size_t kTexOff = kCombOff + 0x28U;
        constexpr size_t kCmbSize = kTexOff + 0x10U;
        std::vector<uint8_t> cmb(kCmbSize, 0U);
        std::memcpy(cmb.data(), "cmb ", 4U);
        putLe32(cmb, 4U, static_cast<uint32_t>(kCmbSize));
        putLe32(cmb, 8U, 10U);
        putLe32(cmb, 0x2CU, static_cast<uint32_t>(kMatsOff));
        putLe32(cmb, 0x30U, static_cast<uint32_t>(kTexOff));
        std::memcpy(cmb.data() + kMatsOff, "mats", 4U);
        putLe32(cmb, kMatsOff + 4U, static_cast<uint32_t>(kTexOff - kMatsOff));
        putLe32(cmb, kMatsOff + 8U, static_cast<uint32_t>(kMatCount));

        // Material 0: lit, polygon offset on, 1 texmapper (idx 0), 1 combiner (idx 0), alpha test GL_GREATER (0x204).
        const size_t m0 = kMatsOff + 12U;
        cmb[m0 + 0U] = 1U;
        cmb[m0 + 5U] = 1U;
        putLe32(cmb, m0 + 0x08U, 1U);
        putLe16(cmb, m0 + 0x10U, 0U);
        putLe16(cmb, m0 + 0xDCU, 0x84C0U);
        putLe16(cmb, m0 + 0xDEU, 0x62C8U);
        putLe16(cmb, m0 + 0xE4U, 0x62B0U);
        putLe16(cmb, m0 + 0xE8U, 0x62C0U);
        for (size_t i = 0U; i < 6U; ++i) {
            cmb[m0 + 0xF0U + i * 8U] = 1U;
            cmb[m0 + 0xF0U + i * 8U + 1U] = 0xFFU;
        }
        putLe32(cmb, m0 + 0x120U, 1U);
        putLe16(cmb, m0 + 0x124U, 0U);
        cmb[m0 + 0x130U] = 1U;
        putLe16(cmb, m0 + 0x132U, 0x0204U);

        // Material 1: unlit, 1 texmapper (idx 0), 1 combiner (idx 0).
        const size_t m1 = m0 + kMatStride;
        cmb[m1 + 0U] = 0U;
        putLe32(cmb, m1 + 0x08U, 1U);
        putLe16(cmb, m1 + 0x10U, 0U);
        putLe32(cmb, m1 + 0x120U, 1U);
        putLe16(cmb, m1 + 0x124U, 0U);

        // Combiner 0: RGB = MODULATE(TEX0, FRAG_PRIMARY), A = REPLACE(TEX0).
        putLe16(cmb, kCombOff + 0U, 0x2100U);
        putLe16(cmb, kCombOff + 2U, 0x1E01U);
        putLe16(cmb, kCombOff + 4U, 1U);
        putLe16(cmb, kCombOff + 6U, 1U);
        putLe16(cmb, kCombOff + 8U, 0x8579U);
        putLe16(cmb, kCombOff + 10U, 0x8579U);
        putLe16(cmb, kCombOff + 12U, 0x84C0U);
        putLe16(cmb, kCombOff + 14U, 0x6210U);
        putLe16(cmb, kCombOff + 16U, 0x8578U);
        putLe16(cmb, kCombOff + 18U, 0x0300U);
        putLe16(cmb, kCombOff + 20U, 0x0300U);
        putLe16(cmb, kCombOff + 22U, 0x0300U);
        putLe16(cmb, kCombOff + 24U, 0x84C0U);
        putLe16(cmb, kCombOff + 26U, 0x8578U);
        putLe16(cmb, kCombOff + 28U, 0x8578U);
        putLe16(cmb, kCombOff + 30U, 0x0302U);
        putLe16(cmb, kCombOff + 32U, 0x0302U);
        putLe16(cmb, kCombOff + 34U, 0x0302U);

        // Wrap in valid LzS\x01 stream (all literal bytes, flag=0xFF per 8 bytes).
        std::vector<uint8_t> lzs(16U, 0U);
        std::memcpy(lzs.data(), "LzS\x01", 4U);
        putLe32(lzs, 12U, static_cast<uint32_t>(cmb.size()));
        for (size_t i = 0U; i < cmb.size(); i += 8U) {
            lzs.push_back(0xFFU);
            for (size_t b = 0U; b < 8U && i + b < cmb.size(); ++b) {
                lzs.push_back(cmb[i + b]);
            }
        }
        putLe32(lzs, 8U, static_cast<uint32_t>(lzs.size() - 16U));

        const std::filesystem::path cmbDir = tmpDir / "cmb_lzs_romfs";
        std::filesystem::create_directories(cmbDir, ec);
        {
            std::ofstream out(cmbDir / "clock_town.gar.lzs", std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(lzs.data()), static_cast<std::streamsize>(lzs.size()));
        }
        std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> cmbJobs;
        Sm3dlNativeGame::StaticPrecompileExtractionStats cmbStats;
        std::string cmbErr;
        Require(Sm3dlNativeGame::ExtractStaticSm3dlShaders(cmbDir, {}, cmbJobs, &cmbStats, &cmbErr),
                ("ExtractStaticSm3dlShaders failed on LzS+CMB v10: " + cmbErr).c_str());
        Require(cmbStats.ModelsScanned == 1U && cmbStats.MaterialsScanned == 2U,
                "expected 1 CMB v10 model and 2 materials extracted from .gar.lzs");
        Require(cmbStats.UniqueFragmentJobs > 20U,
                "expected lit + polygon-offset + unlit + UI fragment jobs extracted from CMB v10");

        // 9. Silent low-priority background recipe 2..7 -> v8 shader pack upgrader:
        //    - trigger gating on recipe 2..7, no-op on recipe 8 / disabled / exact
        //    - active frame-pacing yield gate (>15 ms, transition/load, HD pack/auto-save)
        //    - thread-safe dual-dialect isolation (live thread stays v7 while bg emits v8)
        //    - one-shot "Updating shaders" toast
        //    - resumable deko3d-fast.v8.part + clean cancel/join on Shutdown()
        //    - atomic swap to verified DKP1 recipe=8 on completion
        {
            using Sm3dlNativeGame::BackgroundShaderPackUpgrader;
            using Sm3dlNativeGame::BackgroundShaderUpgradeConfig;
            using Sm3dlNativeGame::FastMathV8Override;
            using Sm3dlNativeGame::ShouldStartBackgroundV8Upgrade;

            // (a) Trigger matrix: recipe 2..7 only, no-op on recipe 8 or disabled modes.
            for (uint32_t r = 2U; r <= 7U; ++r) {
                Require(ShouldStartBackgroundV8Upgrade(true, true, true, true, true, r, FastMathV8Override::Auto),
                        "background v8 upgrade must trigger for recipe 2..7 fast-math packs");
            }
            Require(!ShouldStartBackgroundV8Upgrade(true, true, true, true, true, 8U, FastMathV8Override::Auto),
                    "background v8 upgrade must be a no-op when already on recipe=8");
            Require(!ShouldStartBackgroundV8Upgrade(true, true, true, true, true, 1U, FastMathV8Override::Auto),
                    "background v8 upgrade must not trigger below min compatible recipe");
            Require(!ShouldStartBackgroundV8Upgrade(false, true, true, true, true, 6U, FastMathV8Override::Auto),
                    "background v8 upgrade requires console compiler");
            Require(!ShouldStartBackgroundV8Upgrade(true, false, true, true, true, 6U, FastMathV8Override::Auto),
                    "background v8 upgrade respects shader_precompile=0");
            Require(!ShouldStartBackgroundV8Upgrade(true, true, false, true, true, 6U, FastMathV8Override::Auto),
                    "background v8 upgrade respects shader_bg_upgrade=0");
            Require(!ShouldStartBackgroundV8Upgrade(true, true, true, false, true, 6U, FastMathV8Override::Auto),
                    "background v8 upgrade must not trigger for exact (fastMath=false) packs");
            Require(!ShouldStartBackgroundV8Upgrade(true, true, true, true, false, 6U, FastMathV8Override::Auto),
                    "background v8 upgrade requires an existing compatible pack");
            Require(!ShouldStartBackgroundV8Upgrade(true, true, true, true, true, 6U, FastMathV8Override::ForceLegacyV7),
                    "background v8 upgrade respects shader_fast_v8=0 (ForceLegacyV7)");

            // (b) End-to-end resumable upgrade with live v7 dialect isolation,
            //     active pacing yield gate, one-shot toast, cancel+join, and atomic v8 swap.
            struct ScopedGlobalV7FastMath {
                uint32_t PrevBits = 0U;
                ScopedGlobalV7FastMath() {
                    PrevBits = Fast::PicaAbCycle::gState.Bits.load(std::memory_order_relaxed);
                    // Ensure FragmentFastMath() is true globally while v8 is OFF (legacy v7 live session).
                    if (!Sm3dlNativeGame::TevExpressions::FragmentFastMath()) {
                        Fast::PicaAbCycle::gState.Bits.store(
                            PrevBits ^ Fast::PicaAbCycle::kShader, std::memory_order_relaxed);
                    }
                    Sm3dlNativeGame::TevExpressions::SetFragmentFastMathV8Enabled(false);
                }
                ~ScopedGlobalV7FastMath() {
                    Sm3dlNativeGame::TevExpressions::ResetFragmentFastMathV8Override();
                    Fast::PicaAbCycle::gState.Bits.store(PrevBits, std::memory_order_relaxed);
                }
            } globalV7Scope;

            Require(Sm3dlNativeGame::TevExpressions::FragmentFastMath() &&
                        !Sm3dlNativeGame::TevExpressions::FragmentFastMathV8(),
                    "test precondition: live session must be in legacy v7 fast-math dialect");

            const std::filesystem::path bgCacheDir = tmpDir / "bg_v8_cache";
            std::filesystem::create_directories(bgCacheDir, ec);
            const std::filesystem::path packPath = bgCacheDir / "deko3d-fast.pack";
            const std::filesystem::path stampPath = bgCacheDir / "precompile-fast.stamp";
            const std::filesystem::path partPath = bgCacheDir / "deko3d-fast.v8.part";
            const std::filesystem::path partStampPath = bgCacheDir / "precompile-fast.v8.part.stamp";
            const std::string uamId = "bgtestuam0123456";
            const uint64_t fakeRomfsSize = 123456ULL;
            const uint64_t fakeCodeSize = 654321ULL;
            const std::string v6Stamp =
                Sm3dlNativeGame::BuildShaderPrecompileStamp(uamId, true, fakeRomfsSize, fakeCodeSize, 6U);

            // Seed a valid existing recipe=6 pack on disk (1 synthetic v6 entry).
            {
                std::vector<Sm3dlNativeGame::CompiledShaderBlob> seedEntries{
                    {Fast::Deko3d::ShaderStage::Fragment, 0x1111222233334444ULL, MakeSyntheticDksh(0U, 0x66U)},
                };
                std::string packErr;
                Require(Sm3dlNativeGame::WriteDeko3dShaderPack(packPath, std::move(seedEntries), nullptr, &packErr),
                        ("failed to write seed v6 pack: " + packErr).c_str());
                std::ofstream sf(stampPath, std::ios::binary | std::ios::trunc);
                sf << v6Stamp << "\n";
            }

            // Build a lit fragment draw packet to exercise live v7 generation concurrently.
            auto livePkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>();
            auto liveLuts = std::make_shared<Sm3dlNativeGame::Sm3dlPicaLightingLutState>();
            liveLuts->ContentHash = 7ULL;
            liveLuts->ContentHashAvailable = true;
            livePkt->LightingLuts = liveLuts;
            livePkt->Registers[0x08FU] = 1U;
            livePkt->Registers[0x0C0U] = 0x00010012U;
            livePkt->Registers[0x0C2U] = 0x00000001U;
            for (uint16_t passBase : {uint16_t{0x0C8U}, uint16_t{0x0D0U}, uint16_t{0x0D8U},
                                      uint16_t{0x0F0U}, uint16_t{0x0F8U}}) {
                livePkt->Registers[passBase] = 0x000F000FU;
            }
            livePkt->Registers[0x1C2U] = 1U;
            livePkt->Registers[0x1C3U] = 0x00000000U;
            livePkt->Registers[0x1C4U] = 0U;
            livePkt->Registers[0x1D0U] = 0x02222222U;
            Sm3dlNativeGame::Sm3dlPicaDecodedDrawState liveSt{};
            liveSt.Viewport.ZBuffering = true;
            liveSt.Viewport.DepthRange = -1.0F;
            liveSt.Viewport.NearPlane = 0.0F;

            // Phase 1: Start background upgrader, verify pacing yield gate holds
            // it completely idle while frames > 15 ms / busy, then allow steady
            // frames, verify concurrent v7 vs v8 dialect isolation + one-shot
            // "Updating shaders" toast, then cancel & join cleanly mid-upgrade.
            std::atomic<size_t> bgCompiledCalls{0U};
            std::atomic<size_t> bgV8EarlyZSeen{0U};
            std::atomic<size_t> bgV8FmaSeen{0U};
            std::atomic<bool> simulatedBusyOnce{false};
            std::mutex toastMutex;
            std::vector<std::string> toasts;
            {
                BackgroundShaderPackUpgrader upgrader;
                BackgroundShaderUpgradeConfig cfg;
                cfg.CacheDir = bgCacheDir;
                cfg.RomfsPath = cmbDir;
                cfg.CodeBinPath.clear();
                cfg.UamIdentity = uamId;
                cfg.RomfsSize = fakeRomfsSize;
                cfg.CodeSize = fakeCodeSize;
                cfg.ExistingRecipeVersion = 6U;
                cfg.RespectLiveUamBusy = false;
                cfg.Pacing.BootGraceSeconds = 0.0;
                cfg.Pacing.MaxSteadyFrameMs = 15.0;
                cfg.Pacing.BusyBackoffMs = 5U;
                cfg.Pacing.InterCompilePauseMs = 1U;
                cfg.Pacing.SteadyFramesRequired = 2U;
                cfg.OnToast = [&](std::string_view text) {
                    std::lock_guard lock(toastMutex);
                    toasts.emplace_back(text);
                };
                cfg.CompileStage = [&](Fast::Deko3d::ShaderStage stage, std::string_view glsl,
                                       std::vector<uint8_t>& outDksh, bool& outBusy) -> bool {
                    if (!simulatedBusyOnce.exchange(true, std::memory_order_acq_rel)) {
                        outBusy = true;
                        return false;
                    }
                    outBusy = false;
                    if (stage == Fast::Deko3d::ShaderStage::Fragment) {
                        if (glsl.find("layout(early_fragment_tests) in;") != std::string_view::npos) {
                            bgV8EarlyZSeen.fetch_add(1U, std::memory_order_relaxed);
                        }
                        if (glsl.find("fma(") != std::string_view::npos) {
                            bgV8FmaSeen.fetch_add(1U, std::memory_order_relaxed);
                        }
                    }
                    const size_t n = bgCompiledCalls.fetch_add(1U, std::memory_order_acq_rel) + 1U;
                    outDksh = MakeSyntheticDksh(0U, static_cast<uint8_t>(0x80U + (n & 0x3FU)));
                    return true;
                };

                Require(upgrader.Start(std::move(cfg)), "BackgroundShaderPackUpgrader::Start failed");

                // Hold pacing busy (>15 ms, transition/load, HD pack/auto-save) and verify 0 compiles proceed
                // and the start toast does not fire prematurely while paused.
                for (int i = 0; i < 6; ++i) {
                    upgrader.NotifyFrameTiming(18.5, false, false);
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    upgrader.NotifyFrameTiming(8.0, true, false);
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    upgrader.NotifyFrameTiming(8.0, false, true);
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                const auto pausedStats = upgrader.SnapshotStats();
                Require(pausedStats.CompiledThisRun == 0U && pausedStats.PacingYields > 0U,
                        "upgrader must yield and compile 0 shaders while frame pacing >15ms or busy");
                Require(!upgrader.ConsumePendingStartToast(),
                        "start toast must not fire while pacing gate holds upgrade idle");

                // Now feed steady 60 FPS frames while simultaneously generating live v7 shaders
                // on the main thread to prove strict thread-local dual-dialect isolation.
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                size_t liveV7Checked = 0U;
                size_t startToastsConsumed = 0U;
                while (bgCompiledCalls.load(std::memory_order_acquire) < 4U &&
                       std::chrono::steady_clock::now() < deadline) {
                    upgrader.NotifyFrameTiming(7.5, false, false);
                    if (upgrader.ConsumePendingStartToast()) {
                        ++startToastsConsumed;
                    }
                    Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader liveFs;
                    std::string liveErr;
                    Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(*livePkt, liveSt, liveFs, &liveErr),
                            ("live v7 fragment shader generation failed: " + liveErr).c_str());
                    Require(liveFs.Source.find("layout(early_fragment_tests) in;") == std::string::npos,
                            "live gameplay thread must NEVER inherit v8 early_fragment_tests from bg upgrader");
                    Require(!Sm3dlNativeGame::TevExpressions::FragmentFastMathV8(),
                            "global FragmentFastMathV8 must remain false during bg v8 upgrade");
                    ++liveV7Checked;
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                if (upgrader.ConsumePendingStartToast()) {
                    ++startToastsConsumed;
                }
                Require(startToastsConsumed == 1U && !upgrader.ConsumePendingStartToast(),
                        "ConsumePendingStartToast must return true exactly once when upgrade begins");
                Require(bgCompiledCalls.load(std::memory_order_acquire) >= 4U && liveV7Checked > 0U,
                        "bg upgrader did not make steady-frame progress before cancel test");

                // Cancel and join cleanly mid-upgrade (must persist resumable .v8.part and keep v6 pack intact).
                upgrader.Shutdown();
                Require(!upgrader.IsRunning(), "upgrader thread must be joined after Shutdown()");
                const auto phase1Stats = upgrader.SnapshotStats();
                Require(phase1Stats.Cancelled && !phase1Stats.SwappedToV8 && !phase1Stats.Failed,
                        "mid-upgrade Shutdown() must cancel cleanly without swapping incomplete pack");
                Require(phase1Stats.BusyContentionYields >= 1U,
                        "simulated live-UAM busy contention must be retried cleanly");
                Require(bgV8FmaSeen.load(std::memory_order_relaxed) > 0U,
                        "background upgrader phase 1 must compile v8 fast-math shaders (FMA byteround)");
                Require(std::filesystem::exists(partPath) && std::filesystem::exists(partStampPath),
                        "interrupted upgrade must leave resumable deko3d-fast.v8.part and stamp");
                {
                    std::lock_guard lock(toastMutex);
                    Require(toasts.size() == 1U && toasts[0] == "Updating shaders",
                            "one-shot toast must fire exactly once with exact text 'Updating shaders'");
                }
                // Existing v6 stamp must still be completely untouched on disk.
                std::ifstream origStamp(stampPath);
                std::string origStampLine;
                std::getline(origStamp, origStampLine);
                uint32_t origRecipe = 0U;
                Require(Sm3dlNativeGame::ParseShaderPrecompileStampRecipeVersion(origStampLine, origRecipe) &&
                            origRecipe == 6U,
                        "cancelled background upgrade must leave existing recipe=6 stamp untouched");
            }

            // Phase 2: Resume in a second session -> must load .v8.part entries,
            // finish remaining shaders, verify DKP1, and atomically swap to recipe=8!
            {
                BackgroundShaderPackUpgrader upgrader2;
                BackgroundShaderUpgradeConfig cfg2;
                cfg2.CacheDir = bgCacheDir;
                cfg2.RomfsPath = cmbDir;
                cfg2.CodeBinPath.clear();
                cfg2.UamIdentity = uamId;
                cfg2.RomfsSize = fakeRomfsSize;
                cfg2.CodeSize = fakeCodeSize;
                cfg2.ExistingRecipeVersion = 6U;
                cfg2.RespectLiveUamBusy = false;
                cfg2.Pacing.BootGraceSeconds = 0.0;
                cfg2.Pacing.MaxSteadyFrameMs = 15.0;
                cfg2.Pacing.BusyBackoffMs = 5U;
                cfg2.Pacing.InterCompilePauseMs = 0U;
                cfg2.Pacing.SteadyFramesRequired = 1U;
                cfg2.CompileStage = [&](Fast::Deko3d::ShaderStage stage, std::string_view glsl,
                                        std::vector<uint8_t>& outDksh, bool& outBusy) -> bool {
                    outBusy = false;
                    if (stage == Fast::Deko3d::ShaderStage::Fragment) {
                        if (glsl.find("layout(early_fragment_tests) in;") != std::string_view::npos) {
                            bgV8EarlyZSeen.fetch_add(1U, std::memory_order_relaxed);
                        }
                        if (glsl.find("fma(") != std::string_view::npos) {
                            bgV8FmaSeen.fetch_add(1U, std::memory_order_relaxed);
                        }
                    }
                    outDksh = MakeSyntheticDksh(0U, 0x99U);
                    return true;
                };

                Require(upgrader2.Start(std::move(cfg2)), "resumed BackgroundShaderPackUpgrader::Start failed");
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
                while (!upgrader2.IsDone() && std::chrono::steady_clock::now() < deadline) {
                    upgrader2.NotifyFrameTiming(6.0, false, false);
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                upgrader2.Shutdown();
                const auto phase2Stats = upgrader2.SnapshotStats();
                Require(phase2Stats.Completed && phase2Stats.SwappedToV8 && !phase2Stats.Failed &&
                            !phase2Stats.Cancelled,
                        "resumed background v8 upgrade must complete and atomically swap to recipe=8");
                Require(bgV8EarlyZSeen.load(std::memory_order_relaxed) > 0U,
                        "background upgrader must emit v8 specialized shaders with early_fragment_tests");
                Require(phase2Stats.ResumedFromPart >= 4U,
                        "resumed background v8 upgrade must reuse shaders saved in deko3d-fast.v8.part");
                Require(!std::filesystem::exists(partPath) && !std::filesystem::exists(partStampPath),
                        "completed atomic swap must clean up .v8.part and .v8.part.stamp");

                // Verify swapped precompile-fast.stamp is now recipe=8.
                std::ifstream newStamp(stampPath);
                std::string newStampLine;
                std::getline(newStamp, newStampLine);
                uint32_t newRecipe = 0U;
                Require(Sm3dlNativeGame::ParseShaderPrecompileStampRecipeVersion(newStampLine, newRecipe) &&
                            newRecipe == Sm3dlNativeGame::kSwitchShaderPrecompileRecipeVersion,
                        "swapped precompile-fast.stamp must be recipe=8");

                // Verify swapped deko3d-fast.pack is a valid DKP1 pack with all jobs.
                std::ifstream pf(packPath, std::ios::binary | std::ios::ate);
                Require(static_cast<bool>(pf), "swapped deko3d-fast.pack must exist");
                const std::streamoff sz = pf.tellg();
                pf.seekg(0);
                std::vector<uint8_t> packBytes(static_cast<size_t>(sz));
                pf.read(reinterpret_cast<char*>(packBytes.data()), sz);
                Fast::Deko3d::ShaderPackIndex idx;
                std::string parseErr;
                Require(idx.Parse(std::move(packBytes), &parseErr),
                        ("swapped v8 DKP1 pack failed validation: " + parseErr).c_str());
                Require(idx.Count() == phase2Stats.TotalJobs && idx.Count() > 20U,
                        "swapped v8 DKP1 pack must contain all compiled v8 shaders");
            }
        }
    }

    std::filesystem::remove_all(tmpDir, ec);
}

void RunRealRomfsVerification(const std::filesystem::path& romfsPath,
                              const std::filesystem::path& codeBinPath,
                              const std::filesystem::path& ryuHashesPath) {
    std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> jobs;
    Sm3dlNativeGame::StaticPrecompileExtractionStats stats;
    std::string err;
    Require(Sm3dlNativeGame::ExtractStaticSm3dlShaders(romfsPath, codeBinPath, jobs, &stats, &err),
            ("ExtractStaticSm3dlShaders failed: " + err).c_str());

    std::unordered_set<std::string> vertKeys;
    std::unordered_set<std::string> fragKeys;
    char hexBuf[24];
    for (const auto& j : jobs) {
        std::snprintf(hexBuf, sizeof(hexBuf), "%016llx", static_cast<unsigned long long>(j.Key));
        if (j.Stage == Fast::Deko3d::ShaderStage::Vertex) {
            vertKeys.insert(hexBuf);
        } else {
            fragKeys.insert(hexBuf);
        }
    }

    std::ifstream hf(ryuHashesPath);
    Require(static_cast<bool>(hf), "could not open runtime hashes file");
    size_t ryuTotal = 0U, vHit = 0U, fHit = 0U;
    std::string line;
    while (std::getline(hf, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
            line.pop_back();
        }
        if (line.empty()) continue;
        ++ryuTotal;
        if (vertKeys.count(line) != 0U) ++vHit;
        if (fragKeys.count(line) != 0U) ++fHit;
    }

    std::printf("Extracted: szs=%zu cgfx=%zu models=%zu mats=%zu vert=%zu frag=%zu failures=%zu eft=%d\n",
                stats.SzsArchivesScanned, stats.CgfxFilesScanned, stats.ModelsScanned,
                stats.MaterialsScanned, stats.UniqueVertexJobs, stats.UniqueFragmentJobs,
                stats.GenerationFailures, stats.FoundCodeBinEftTable ? 1 : 0);
    std::printf("Runtime hits: vert=%zu frag=%zu total=%zu/%zu (%.1f%%)\n",
                vHit, fHit, vHit + fHit, ryuTotal,
                ryuTotal ? 100.0 * static_cast<double>(vHit + fHit) / static_cast<double>(ryuTotal) : 0.0);
    Require(stats.FoundCodeBinEftTable, "expected code.bin nw::eft combiner table");
    Require(vHit == 9U, "expected 9/9 runtime vertex shader hits (100%)");
    Require(fHit == 200U, "expected 200/200 runtime fragment shader hits (100%)");
}

} // namespace

int main(int argc, char** argv) {
    try {
        RunSyntheticTests();
        if (argc == 5 && std::string_view(argv[1]) == "--verify-romfs") {
            RunRealRomfsVerification(argv[2], argv[3], argv[4]);
        } else if (argc == 4 && std::string_view(argv[1]) == "--scan-romfs") {
            std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> jobs;
            Sm3dlNativeGame::StaticPrecompileExtractionStats stats;
            std::string err;
            Require(Sm3dlNativeGame::ExtractStaticSm3dlShaders(argv[2], argv[3], jobs, &stats, &err),
                    ("ExtractStaticSm3dlShaders failed: " + err).c_str());
            std::printf("Scanned: szs=%zu cgfx=%zu models=%zu mats=%zu vert=%zu frag=%zu total=%zu failures=%zu eft=%d\n",
                        stats.SzsArchivesScanned, stats.CgfxFilesScanned, stats.ModelsScanned,
                        stats.MaterialsScanned, stats.UniqueVertexJobs, stats.UniqueFragmentJobs,
                        jobs.size(), stats.GenerationFailures, stats.FoundCodeBinEftTable ? 1 : 0);
        }
        std::printf("sm3dl_switch_shader_precompile_tests passed\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FAIL: %s\n", ex.what());
        return 1;
    }
}
