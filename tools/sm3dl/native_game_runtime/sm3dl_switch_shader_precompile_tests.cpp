#include "sm3dl_switch_shader_precompile.h"

#include "ctr_code_patch_loader.h"
#include "fast/backends/gfx_deko3d_shader_pack.h"
#include "fast/backends/pica_ab_cycle.h"
#include "fast/renderer3ds/pica_gl_shader_dialect.h"
#include "sm3dl_native_pica_fragment_shader_gen.h"
#include "sm3dl_native_pica_shader_gen.h"
#include "sm3dl_native_pica_tev_expressions.h"

#include <atomic>
#include <chrono>
#include <cmath>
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
        // LUT ptr table @ 0x50 -> H3DLUT @ 0x54 (12-byte header: +0 ptr, +4 cnt, +8 tableNameOff)
        writeU32At(lutMain, 0x50U, 0x54U);
        writeU32At(lutMain, 0x54U, 0x64U); // samplersPtr
        writeU32At(lutMain, 0x58U, 1U);    // samplersCnt
        writeU32At(lutMain, 0x5CU, 0U);    // tableNameOff = "LutTbl" (+8U)
        // Sampler[0] @ 0x64: flags=1 (IsAbsolute=true), nameOff=7 ("SpecAbs")
        writeU32At(lutMain, 0x64U, 1U);
        writeU32At(lutMain, 0x70U, 7U);
        // Lights ptr table @ 0x80 -> light0 @ 0x90 (Point+Atten), light1 @ 0xD0 (Directional)
        writeU32At(lutMain, 0x80U, 0x90U);
        writeU32At(lutMain, 0x84U, 0xD0U);
        writeU32At(lutMain, 0x90U + 0x28U, 0x0002010AU); // type=2 (Point), flags=0x0A (DistAtten)
        writeU32At(lutMain, 0xD0U + 0x28U, 0x00000102U); // type=0 (Directional)

        // (b) Model BCH with structured H3DMaterialParams:
        //     envCfg=3 (+0xA4), fresnel=0 (+0xA5), bumpMode=1 (+0xA6), bumpTex=0 (+0xA7),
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
        writeU32At(matMain, mp + 0xA4U, 0x00010003U); // envCfg=3 (+A4), fresnel=0 (+A5), bumpMode=1 (+A6), bumpTex=0 (+A7)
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

        // 4c. Wave 25C BCH scanner completeness (v9/v10 Deko3dHw dialect):
        //     - Explicit gl_FragDepth + alpha test emits BOTH flags=0x1c (discard + gl_FragDepth)
        //       and flags=0x1d (ROP alpha-test + gl_FragDepth).
        //     - Recurring BCH materials (appearing in >= 2 archives) with fogMode=0 emit a
        //       fog=5 variant AND explicit-depth variants for pt1, pt2, and pt2Dir.
        //     - Single-archive one-off BCH materials do not explode with pt1/pt2/pt2Dir
        //       explicit-depth or extra fog=5 variants.
        //     - code.bin 0x804F00C0 TEV blocks are scanned when sawBch is true (without CMB).
        {
            std::vector<uint8_t> alphaMatGpu;
            // Lit stage 0 + alpha test Greater (0x61 = enable | fn=6) + fog=0 (0x0E0=0).
            pushLe32(alphaMatGpu, 0x00000041U); pushLe32(alphaMatGpu, 0x000F00C0U);
            pushLe32(alphaMatGpu, 0x00000000U); pushLe32(alphaMatGpu, 0x000F00C1U);
            pushLe32(alphaMatGpu, 0x00010001U); pushLe32(alphaMatGpu, 0x000F00C2U);
            pushLe32(alphaMatGpu, 0x00000000U); pushLe32(alphaMatGpu, 0x000F00C4U);
            pushLe32(alphaMatGpu, 0x00000000U); pushLe32(alphaMatGpu, 0x000F00E0U);
            pushLe32(alphaMatGpu, 0x00008061U); pushLe32(alphaMatGpu, 0x000F0104U);
            pushLe32(alphaMatGpu, 0x00000001U); pushLe32(alphaMatGpu, 0x000F023DU);

            std::vector<uint8_t> alphaMatMain = matMain;
            writeU32At(alphaMatMain, mp + 0xCCU, static_cast<uint32_t>(alphaMatGpu.size() / 4U));
            const auto alphaMatBch = makeBchFile(alphaMatMain, lutStr, alphaMatGpu);

            // Synthetic code.bin containing a distinct 0x804F00C0 TEV block (stage 0: tex2 * const0).
            std::vector<uint8_t> fakeCodeBin(64U, 0U);
            std::vector<uint8_t> codeBlock;
            pushLe32(codeBlock, 0x000E005EU); // src0: tex2 (5) * const0 (E)
            pushLe32(codeBlock, 0x804F00C0U);
            pushLe32(codeBlock, 0x00000000U); // op
            pushLe32(codeBlock, 0x00010001U); // combine: modulate
            pushLe32(codeBlock, 0xFFFFFFFFU); // const color
            pushLe32(codeBlock, 0x00000000U); // scale
            fakeCodeBin.insert(fakeCodeBin.end(), codeBlock.begin(), codeBlock.end());
            fakeCodeBin.resize(fakeCodeBin.size() + 16U, 0U);

            // (i) Single-archive BCH: should emit explicit alpha-test toggle (0x1c + 0x1d) on
            //     primary material and scan code.bin 0x804F00C0, without recurring fog/pt1 depth.
            const std::filesystem::path singleDir = tmpDir / "bch_wave25c_single";
            std::filesystem::create_directories(singleDir, ec);
            const std::filesystem::path fakeCodePath = tmpDir / "bch_wave25c_code.bin";
            {
                std::ofstream out(singleDir / "lut_and_lights.bch", std::ios::binary);
                out.write(reinterpret_cast<const char*>(lutBch.data()), static_cast<std::streamsize>(lutBch.size()));
            }
            {
                std::ofstream out(singleDir / "model_only.bch", std::ios::binary);
                out.write(reinterpret_cast<const char*>(alphaMatBch.data()),
                          static_cast<std::streamsize>(alphaMatBch.size()));
            }
            {
                std::ofstream out(fakeCodePath, std::ios::binary);
                out.write(reinterpret_cast<const char*>(fakeCodeBin.data()),
                          static_cast<std::streamsize>(fakeCodeBin.size()));
            }

            Sm3dlNativeGame::StaticPrecompileExtractOptions v10Opts{};
            v10Opts.FastMathDialect = Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10;
            v10Opts.SingleThreaded = true;
            std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> singleJobs;
            Require(Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
                        singleDir, fakeCodePath, singleJobs, v10Opts, nullptr, &err),
                    ("Wave 25C single BCH extract failed: " + err).c_str());

            bool singleSaw0x1c = false;
            bool singleSaw0x1d = false;
            bool singleSawCodeBinTev = false;
            bool singleSawBchFog = false;
            bool singleSawPt1Explicit = false;
            for (const auto& j : singleJobs) {
                if (j.Stage != Fast::Deko3d::ShaderStage::Fragment) continue;
                const uint8_t flags = Fast::Deko3d::ComputeCanonicalShaderStageFlags(j.Stage, j.Glsl);
                const bool isBchMat =
                    j.Glsl.find("pica_bump_sample = pica_sample_texture0(") != std::string::npos ||
                    j.Glsl.find("pica_bump_sample = pica_tex_sample0;") != std::string::npos;
                if (isBchMat) {
                    if (flags == 0x1cU) singleSaw0x1c = true;
                    if (flags == 0x1dU) singleSaw0x1d = true;
                    if (j.Glsl.find("float fog_factor") != std::string::npos) singleSawBchFog = true;
                    const bool isPt1 = j.Glsl.find("lighting_position[0].xyz + pica_view") != std::string::npos &&
                                       j.Glsl.find("lighting_position[1]") == std::string::npos;
                    if (isPt1 && j.Glsl.find("gl_FragDepth =") != std::string::npos) {
                        singleSawPt1Explicit = true;
                    }
                }
                if (j.Glsl.find("pica_tex_sample2") != std::string::npos &&
                    j.Glsl.find("tev_constants[0]") != std::string::npos) {
                    singleSawCodeBinTev = true;
                }
            }
            Require(singleSaw0x1c && singleSaw0x1d,
                    "Wave 25C: explicit gl_FragDepth alpha-test toggle must emit both flags=0x1c and flags=0x1d");
            Require(singleSawCodeBinTev,
                    "Wave 25C: sawBch titles must scan code.bin 0x804F00C0 TEV blocks");
            Require(!singleSawBchFog && !singleSawPt1Explicit,
                    "Wave 25C: single-archive BCH materials must stay bounded without extra fog=5 or pt1 explicit-depth");

            // (ii) Recurring BCH material (2 distinct archive files -> totalArchiveWeight == 2):
            //      emits fog=5 variant AND explicit gl_FragDepth for pt1, pt2, and pt2Dir!
            const std::filesystem::path recurDir = tmpDir / "bch_wave25c_recurring";
            std::filesystem::create_directories(recurDir, ec);
            {
                std::ofstream out(recurDir / "lut_and_lights.bch", std::ios::binary);
                out.write(reinterpret_cast<const char*>(lutBch.data()), static_cast<std::streamsize>(lutBch.size()));
            }
            {
                std::ofstream out(recurDir / "model_a.bch", std::ios::binary);
                out.write(reinterpret_cast<const char*>(alphaMatBch.data()),
                          static_cast<std::streamsize>(alphaMatBch.size()));
            }
            {
                std::ofstream out(recurDir / "model_b.bch", std::ios::binary);
                out.write(reinterpret_cast<const char*>(alphaMatBch.data()),
                          static_cast<std::streamsize>(alphaMatBch.size()));
            }

            std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> recurJobs;
            Require(Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
                        recurDir, {}, recurJobs, v10Opts, nullptr, &err),
                    ("Wave 25C recurring BCH extract failed: " + err).c_str());

            bool recurSawFog = false;
            bool recurSawPt1Explicit = false;
            bool recurSawPt2Explicit = false;
            bool recurSawPt2DirExplicit = false;
            bool recurSawPt1FogExplicit = false;
            bool recurSawPtDirFogExplicit = false;
            bool recurSawPt2FogExplicit = false;
            for (const auto& j : recurJobs) {
                if (j.Stage != Fast::Deko3d::ShaderStage::Fragment) continue;
                if (j.Glsl.find("pica_bump_sample = pica_sample_texture0(") == std::string::npos &&
                    j.Glsl.find("pica_bump_sample = pica_tex_sample0;") == std::string::npos) continue;
                const bool hasFog = j.Glsl.find("float fog_factor") != std::string::npos;
                if (hasFog) {
                    recurSawFog = true;
                }
                const bool hasExplicit = j.Glsl.find("gl_FragDepth =") != std::string::npos;
                if (!hasExplicit) continue;
                const bool pt0 = j.Glsl.find("lighting_position[0].xyz + pica_view") != std::string::npos;
                const bool pt1 = j.Glsl.find("lighting_position[1].xyz + pica_view") != std::string::npos;
                const bool dir1 = j.Glsl.find("lighting_position[1].xyz;") != std::string::npos;
                const bool hasL1 = j.Glsl.find("lighting_position[1]") != std::string::npos;
                const bool dir2 = j.Glsl.find("lighting_position[2].xyz;") != std::string::npos;
                const bool hasL2 = j.Glsl.find("lighting_position[2]") != std::string::npos;
                if (pt0 && !hasL1) {
                    recurSawPt1Explicit = true;
                    if (hasFog) recurSawPt1FogExplicit = true;
                }
                if (pt0 && dir1 && !hasL2 && hasFog) {
                    recurSawPtDirFogExplicit = true;
                }
                if (pt0 && pt1 && !hasL2) {
                    recurSawPt2Explicit = true;
                    if (hasFog) recurSawPt2FogExplicit = true;
                }
                if (pt0 && pt1 && dir2) recurSawPt2DirExplicit = true;
            }
            Require(recurSawFog,
                    "Wave 25C: recurring BCH materials with fogMode==0 must emit a fog=5 variant");
            Require(recurSawPt1Explicit && recurSawPt2Explicit && recurSawPt2DirExplicit,
                    "Wave 25C: recurring BCH materials must emit explicit gl_FragDepth variants for pt1, pt2, and pt2Dir");
            Require(recurSawPt1FogExplicit && recurSawPtDirFogExplicit && recurSawPt2FogExplicit,
                    "Wave 25D: recurring BCH materials must emit fogged explicit-depth variants for pt1, ptDir, and pt2");
        }

        // 4d. Wave 25D SPBD explicit-depth + NW4F FLYT mat1 extraction & malformed-input safety.
        {
            // SPBD explicit depth: the earlier advJobs fixture (which includes SPBD with
            // MATC alpha-test) must emit explicit gl_FragDepth for SPBD particles (flags=0x15 / 0x14).
            bool sawSpbdExplicitDepth = false;
            for (const auto& j : advJobs) {
                if (j.Stage != Fast::Deko3d::ShaderStage::Fragment) continue;
                if (j.Glsl.find("pica_tex_sample0.r") != std::string::npos &&
                    j.Glsl.find("gl_FragDepth =") != std::string::npos) {
                    sawSpbdExplicitDepth = true;
                    break;
                }
            }
            Require(sawSpbdExplicitDepth,
                    "Wave 25D: SPBD particle shaders must emit explicit gl_FragDepth variants");

            // Synthetic NW4F CTR BFLYT ("FLYT") with mat1 containing:
            //   mat0: 2-texture colorMode=5 (SUBTRACT), alphaMode=1 (MODULATE), hasAlphaCompare (GEQUAL)
            //   mat1: 2-texture colorMode=2 (ADD), alphaMode=0 (REPLACE)
            // Plus a truncated/malformed FLYT file to verify safe rejection without crashing.
            std::vector<uint8_t> mat0(0x28U, 0U);
            std::memcpy(mat0.data(), "sub_mat", 7U);
            // flags: tex=2 (2), srt=2 (2<<2), tgen=2 (2<<4), tev=1 (1<<6), hasAlphaCompare (1<<9)
            const uint32_t mat0Flags = 2U | (2U << 2U) | (2U << 4U) | (1U << 6U) | (1U << 9U);
            writeU32At(mat0, 0x24U, mat0Flags);
            mat0.resize(0x28U + 2U * 4U + 2U * 20U + 2U * 8U, 0U);
            mat0.push_back(5U); mat0.push_back(1U); mat0.push_back(0U); mat0.push_back(0U); // tev[0]: SUBTRACT, MODULATE
            pushLe32(mat0, 5U); // AlphaCompare::Condition = 5 (GEqual -> PICA 0x71)
            pushLe32(mat0, 0x3E800000U); // ref = 0.25f

            std::vector<uint8_t> mat1(0x28U, 0U);
            std::memcpy(mat1.data(), "add_rep", 7U);
            const uint32_t mat1Flags = 2U | (2U << 2U) | (2U << 4U) | (1U << 6U);
            writeU32At(mat1, 0x24U, mat1Flags);
            mat1.resize(0x28U + 2U * 4U + 2U * 20U + 2U * 8U, 0U);
            mat1.push_back(2U); mat1.push_back(0U); mat1.push_back(0U); mat1.push_back(0U); // tev[0]: ADD, REPLACE

            const uint32_t mat0Rel = 12U + 2U * 4U;
            const uint32_t mat1Rel = mat0Rel + static_cast<uint32_t>(mat0.size());
            const uint32_t mat1SecSize = mat1Rel + static_cast<uint32_t>(mat1.size());

            std::vector<uint8_t> flyt;
            flyt.insert(flyt.end(), {'F', 'L', 'Y', 'T'});
            pushLe16(flyt, 0xFEFFU); // BOM
            pushLe16(flyt, 0x14U);   // headerSize
            pushLe32(flyt, 0x03000000U); // version
            pushLe32(flyt, 0x14U + mat1SecSize); // fileSize
            pushLe16(flyt, 1U); // sectionCount
            pushLe16(flyt, 0U); // pad
            flyt.insert(flyt.end(), {'m', 'a', 't', '1'});
            pushLe32(flyt, mat1SecSize);
            pushLe16(flyt, 2U); // matCount
            pushLe16(flyt, 0U);
            pushLe32(flyt, mat0Rel);
            pushLe32(flyt, mat1Rel);
            flyt.insert(flyt.end(), mat0.begin(), mat0.end());
            flyt.insert(flyt.end(), mat1.begin(), mat1.end());

            // Malformed FLYT with bogus section size / out-of-range material offset.
            std::vector<uint8_t> badFlyt;
            badFlyt.insert(badFlyt.end(), {'F', 'L', 'Y', 'T'});
            pushLe16(badFlyt, 0xFEFFU);
            pushLe16(badFlyt, 0x14U);
            pushLe32(badFlyt, 0x03000000U);
            pushLe32(badFlyt, 0x20U);
            pushLe16(badFlyt, 5U);
            pushLe16(badFlyt, 0U);
            badFlyt.insert(badFlyt.end(), {'m', 'a', 't', '1'});
            pushLe32(badFlyt, 0x10U);
            pushLe16(badFlyt, 4U);
            pushLe16(badFlyt, 0U);
            pushLe32(badFlyt, 0xFFFFU);

            const std::filesystem::path flytDir = tmpDir / "flyt_wave25d";
            std::filesystem::create_directories(flytDir, ec);
            {
                std::ofstream out(flytDir / "ui_layout.bflyt", std::ios::binary);
                out.write(reinterpret_cast<const char*>(flyt.data()), static_cast<std::streamsize>(flyt.size()));
            }
            {
                std::ofstream out(flytDir / "bad_layout.bflyt", std::ios::binary);
                out.write(reinterpret_cast<const char*>(badFlyt.data()), static_cast<std::streamsize>(badFlyt.size()));
            }

            Sm3dlNativeGame::StaticPrecompileExtractOptions flytV10Opts{};
            flytV10Opts.FastMathDialect = Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10;
            flytV10Opts.SingleThreaded = true;
            std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> flytJobs;
            Require(Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
                        flytDir, {}, flytJobs, flytV10Opts, nullptr, &err),
                    ("Wave 25D FLYT extract failed: " + err).c_str());

            bool sawSubtractMat = false;
            bool sawSubtractExplicit0x15 = false;
            bool sawFlag0x15 = false;
            bool sawFlag0x16 = false;
            bool sawFlag0x17 = false;
            for (const auto& j : flytJobs) {
                if (j.Stage != Fast::Deko3d::ShaderStage::Fragment) continue;
                const uint8_t flags = Fast::Deko3d::ComputeCanonicalShaderStageFlags(j.Stage, j.Glsl);
                if (flags == 0x15U) sawFlag0x15 = true;
                if (flags == 0x16U) sawFlag0x16 = true;
                if (flags == 0x17U) sawFlag0x17 = true;
                if (j.Glsl.find("combiner_buffer.rgb - combiner_output.rgb") != std::string::npos) {
                    sawSubtractMat = true;
                    if (flags == 0x15U) sawSubtractExplicit0x15 = true;
                }
            }
            Require(sawSubtractMat && sawSubtractExplicit0x15,
                    "Wave 25D: FLYT mat1 SUBTRACT + GEqual alpha-compare material must emit explicit-depth flags=0x15 shader");
            Require(sawFlag0x15 && sawFlag0x16 && sawFlag0x17,
                    "Wave 25D: FLYT extraction must cover unlit flags=0x15, 0x16, and 0x17 variants");
        }

        // 4e. Wave 27C BCH precompiler zero-compile fixes:
        //     - ParseBchLutsAndLights reads H3DLUT tableNameOff at +8U (12-byte header)
        //       even when samplers[0] sits directly at +12U with flags=1.
        //     - ExtractBchMaterialRegs decodes envCfg from fragCtrl & 0xFU (falling back
        //       to 3U when > 6 and != 8) and enables Reg1C4 LUT bits strictly from non-null
        //       LutRefs bindings (so envCfg=3 with null D1 keeps D1 disabled, fresnelSel!=0
        //       + non-null FR enables FR, and RR slot 3 maps to bit 20 / PICA table 6).
        //     - FinalizeBchMaterial emits an unlit (0x08F=0, emitExplicitDepth=false) pass
        //       variant for recurring or alpha-tested lit BCH materials, and omits it for
        //       single-archive non-alpha-tested lit BCH materials.
        {
            // String table with non-zero offsets so +8U vs +12U and null (0,0) are unambiguous.
            std::vector<uint8_t> w27Str;
            const char w27Strings[] = "Unused0\0MyLutTbl\0MySpecAbs\0MyReflAbs\0";
            w27Str.insert(w27Str.end(), w27Strings, w27Strings + sizeof(w27Strings));
            while ((w27Str.size() & 3U) != 0U) w27Str.push_back(0U);
            constexpr uint32_t kTblOff = 8U;      // "MyLutTbl"
            constexpr uint32_t kSpecSmpOff = 17U; // "MySpecAbs"
            constexpr uint32_t kReflSmpOff = 27U; // "MyReflAbs"

            // LUT BCH with H3DLUT @ 0x54 (12-byte header) and samplers[0] directly @ 0x60 (+0x0C):
            // if ParseBchLutsAndLights mistakenly read +0x0C, it would read flags=1 ("nused0")
            // instead of tableNameOff=8 ("MyLutTbl") and miss IsAbsolute!
            // Also place a 2nd 12-byte H3DLUT at the exact tail of mainSec (size - 12) to prove
            // CheckRange(mainLen, lutRel, 12U) accepts 12-byte tail entries.
            std::vector<uint8_t> w27LutMain(0x90U, 0U);
            writeU32At(w27LutMain, 48U, 0x48U); // ContentHeader[4] LUT table ptr
            writeU32At(w27LutMain, 52U, 2U);    // LUT count = 2
            writeU32At(w27LutMain, 0x48U, 0x54U); // lut[0] @ 0x54
            writeU32At(w27LutMain, 0x4CU, 0x84U); // lut[1] @ 0x84 (exact 12-byte tail of 0x90)
            // lut[0] @ 0x54: samplersPtr=0x60 (+12), samplersCnt=2, tableNameOff=kTblOff (+8)
            writeU32At(w27LutMain, 0x54U, 0x60U);
            writeU32At(w27LutMain, 0x58U, 2U);
            writeU32At(w27LutMain, 0x5CU, kTblOff);
            // samplers[0] @ 0x60: flags=1 (IsAbsolute), nameOff="MySpecAbs"
            writeU32At(w27LutMain, 0x60U, 1U);
            writeU32At(w27LutMain, 0x6CU, kSpecSmpOff);
            // samplers[1] @ 0x70: flags=1 (IsAbsolute), nameOff="MyReflAbs"
            writeU32At(w27LutMain, 0x70U, 1U);
            writeU32At(w27LutMain, 0x7CU, kReflSmpOff);
            // lut[1] @ 0x84 (exact 12 bytes to end of mainSec): reuses sampler[1]
            writeU32At(w27LutMain, 0x84U, 0x70U);
            writeU32At(w27LutMain, 0x88U, 1U);
            writeU32At(w27LutMain, 0x8CU, kTblOff);
            const auto w27LutBch = makeBchFile(w27LutMain, w27Str, {});

            // Material A: envCfg=3 (+0xA4=3), matFlags upper nibble=0, D0 bound, D1/FR/RR/RG/RB null (0,0).
            // Stage 0: primary_frag(1) + secondary_frag(2) on RGB, primary_frag(1) on A,
            // so both D0 and D1 would appear in GLSL if enabled in Reg1C4.
            std::vector<uint8_t> matAGpu;
            pushLe32(matAGpu, 0x00010021U); pushLe32(matAGpu, 0x000F00C0U); // rgb: src1+src2, a: src1
            pushLe32(matAGpu, 0x00000000U); pushLe32(matAGpu, 0x000F00C1U);
            pushLe32(matAGpu, 0x00000002U); pushLe32(matAGpu, 0x000F00C2U); // rgb: ADD, a: REPLACE
            pushLe32(matAGpu, 0x00000000U); pushLe32(matAGpu, 0x000F00C4U);
            pushLe32(matAGpu, 0x00000000U); pushLe32(matAGpu, 0x000F00E0U);
            pushLe32(matAGpu, 0x00000001U); pushLe32(matAGpu, 0x000F023DU);

            auto makeStructMatMain = [&](uint32_t matFlagsVal, uint32_t fragCtrlVal,
                                         size_t gpuBytes,
                                         const std::array<std::pair<uint32_t, uint32_t>, 6>& lutOffs) {
                std::vector<uint8_t> m(0x160U, 0U);
                const size_t base = 0x50U;
                writeU32At(m, base + 0x04U, matFlagsVal);
                writeU32At(m, base + 0xA4U, fragCtrlVal);
                writeU32At(m, base + 0xA8U, 0x02222222U); // all-signed placeholder 0x1D0
                writeU32At(m, base + 0xACU, 0x000F01D0U);
                writeU32At(m, base + 0xB0U, 0x00000000U);
                writeU32At(m, base + 0xB4U, 0x000F01D1U);
                writeU32At(m, base + 0xB8U, 0x00000000U);
                writeU32At(m, base + 0xBCU, 0x000F01D2U);
                writeU32At(m, base + 0xC8U, 0U);
                writeU32At(m, base + 0xCCU, static_cast<uint32_t>(gpuBytes / 4U));
                for (size_t s = 0U; s < 6U; ++s) {
                    writeU32At(m, base + 0xD4U + s * 4U, lutOffs[s].first);
                    writeU32At(m, base + 0xECU + s * 4U, lutOffs[s].second);
                }
                return m;
            };

            std::array<std::pair<uint32_t, uint32_t>, 6> onlyD0{};
            onlyD0[0] = {kTblOff, kSpecSmpOff};
            const auto matABch = makeBchFile(
                makeStructMatMain(0x00000001U, 0x00000003U, matAGpu.size(), onlyD0),
                w27Str, matAGpu);

            // Material B: invalid envCfg=7 -> fallback to 3U, fresnelSel=1 (+0xA5=1), FR slot 2 bound.
            // Stage 0: tex0 * primary_frag (uses primary_frag alpha so Fresnel is live).
            std::vector<uint8_t> matBGpu;
            pushLe32(matBGpu, 0x00310031U); pushLe32(matBGpu, 0x000F00C0U);
            pushLe32(matBGpu, 0x00000000U); pushLe32(matBGpu, 0x000F00C1U);
            pushLe32(matBGpu, 0x00010001U); pushLe32(matBGpu, 0x000F00C2U);
            pushLe32(matBGpu, 0x00000000U); pushLe32(matBGpu, 0x000F00C4U);
            pushLe32(matBGpu, 0x00000000U); pushLe32(matBGpu, 0x000F00E0U);
            pushLe32(matBGpu, 0x00000001U); pushLe32(matBGpu, 0x000F023DU);
            std::array<std::pair<uint32_t, uint32_t>, 6> onlyFr{};
            onlyFr[2] = {kTblOff, kSpecSmpOff};
            const auto matBBch = makeBchFile(
                makeStructMatMain(0x00000001U, 0x00000107U, matBGpu.size(), onlyFr),
                w27Str, matBGpu);

            // Material C: envCfg=0 (supports RR table 6, NOT RB table 4), RR slot 3 bound to MyReflAbs.
            // Stage 0: tex1 * secondary_frag so ReflectRed is live.
            std::vector<uint8_t> matCGpu;
            pushLe32(matCGpu, 0x00040042U); pushLe32(matCGpu, 0x000F00C0U);
            pushLe32(matCGpu, 0x00000000U); pushLe32(matCGpu, 0x000F00C1U);
            pushLe32(matCGpu, 0x00000001U); pushLe32(matCGpu, 0x000F00C2U);
            pushLe32(matCGpu, 0x00000000U); pushLe32(matCGpu, 0x000F00C4U);
            pushLe32(matCGpu, 0x00000000U); pushLe32(matCGpu, 0x000F00E0U);
            pushLe32(matCGpu, 0x00000001U); pushLe32(matCGpu, 0x000F023DU);
            std::array<std::pair<uint32_t, uint32_t>, 6> onlyRr{};
            onlyRr[3] = {kTblOff, kReflSmpOff};
            const auto matCBch = makeBchFile(
                makeStructMatMain(0x00000001U, 0x00000000U, matCGpu.size(), onlyRr),
                w27Str, matCGpu);

            const std::filesystem::path w27LutDir = tmpDir / "bch_wave27c_luts";
            std::filesystem::create_directories(w27LutDir, ec);
            {
                std::ofstream out(w27LutDir / "luts.bch", std::ios::binary);
                out.write(reinterpret_cast<const char*>(w27LutBch.data()),
                          static_cast<std::streamsize>(w27LutBch.size()));
            }
            {
                std::ofstream out(w27LutDir / "mat_a.bch", std::ios::binary);
                out.write(reinterpret_cast<const char*>(matABch.data()),
                          static_cast<std::streamsize>(matABch.size()));
            }
            {
                std::ofstream out(w27LutDir / "mat_b.bch", std::ios::binary);
                out.write(reinterpret_cast<const char*>(matBBch.data()),
                          static_cast<std::streamsize>(matBBch.size()));
            }
            {
                std::ofstream out(w27LutDir / "mat_c.bch", std::ios::binary);
                out.write(reinterpret_cast<const char*>(matCBch.data()),
                          static_cast<std::streamsize>(matCBch.size()));
            }

            Sm3dlNativeGame::StaticPrecompileExtractOptions w27Opts{};
            w27Opts.FastMathDialect = Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10;
            w27Opts.SingleThreaded = true;
            std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> w27Jobs;
            Require(Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
                        w27LutDir, {}, w27Jobs, w27Opts, nullptr, &err),
                    ("Wave 27C BCH LUT/envCfg extract failed: " + err).c_str());

            bool sawMatAUnsignedD0NoD1 = false;
            bool sawMatAD1Leak = false;
            bool sawMatBFresnelUnsigned = false;
            bool sawMatCRrUnsigned = false;
            for (const auto& j : w27Jobs) {
                if (j.Stage != Fast::Deko3d::ShaderStage::Fragment) continue;
                const bool hasD0U = j.Glsl.find("pica_lighting_lut_unsigned(0,") != std::string::npos;
                const bool hasD1 = j.Glsl.find("pica_lighting_lut_unsigned(1,") != std::string::npos ||
                                   j.Glsl.find("pica_lighting_lut_signed(1,") != std::string::npos;
                const bool hasFrU = j.Glsl.find("pica_lighting_lut_unsigned(3,") != std::string::npos;
                const bool hasRrU = j.Glsl.find("pica_lighting_lut_unsigned(6,") != std::string::npos;
                const bool hasTex0 = j.Glsl.find("pica_tex_sample0") != std::string::npos;
                const bool hasTex1 = j.Glsl.find("pica_tex_sample1") != std::string::npos;
                if (!hasTex0 && !hasTex1 && hasD0U) {
                    if (hasD1) sawMatAD1Leak = true;
                    else sawMatAUnsignedD0NoD1 = true;
                }
                if (hasTex0 && !hasTex1 && hasFrU) {
                    sawMatBFresnelUnsigned = true;
                }
                if (!hasTex0 && hasTex1 && hasRrU) {
                    sawMatCRrUnsigned = true;
                }
            }
            Require(sawMatAUnsignedD0NoD1 && !sawMatAD1Leak,
                    "Wave 27C: H3DLUT +8U tableNameOff + envCfg=3 with null D1 must emit unsigned D0 and keep D1 disabled");
            Require(sawMatBFresnelUnsigned,
                    "Wave 27C: invalid envCfg=7 must fall back to 3U and enable unsigned FR LUT when fresnelSel!=0 and LutRefs[2] bound");
            Require(sawMatCRrUnsigned,
                    "Wave 27C: RR slot 3 must enable Reg1C4 bit 20 (table 6) and apply IsAbsolute to 0x1D0 nibble 6");

            // Unlit (0x08F=0) pass variant tests: distinct TEV using tex2 * primary_frag.
            auto makeTex2LitBch = [&](bool withAlphaTest) {
                std::vector<uint8_t> g;
                pushLe32(g, 0x00050051U); pushLe32(g, 0x000F00C0U); // rgb: tex2*primary_frag, a: tex2
                pushLe32(g, 0x00000000U); pushLe32(g, 0x000F00C1U);
                pushLe32(g, 0x00000001U); pushLe32(g, 0x000F00C2U); // rgb: MODULATE, a: REPLACE
                pushLe32(g, 0x00000000U); pushLe32(g, 0x000F00C4U);
                pushLe32(g, 0x00000000U); pushLe32(g, 0x000F00E0U);
                if (withAlphaTest) {
                    pushLe32(g, 0x00008061U); pushLe32(g, 0x000F0104U);
                }
                pushLe32(g, 0x00000001U); pushLe32(g, 0x000F023DU);
                return makeBchFile(
                    makeStructMatMain(0x00000001U, 0x00000003U, g.size(), onlyD0),
                    w27Str, g);
            };
            const auto tex2LitPlain = makeTex2LitBch(false);
            const auto tex2LitAlpha = makeTex2LitBch(true);

            auto inspectTex2Unlit = [&](const std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob>& jobs,
                                        bool& outLit, bool& outUnlitRaster, bool& outUnlitExplicit) {
                outLit = false;
                outUnlitRaster = false;
                outUnlitExplicit = false;
                for (const auto& j : jobs) {
                    if (j.Stage != Fast::Deko3d::ShaderStage::Fragment) continue;
                    if (j.Glsl.find("pica_tex_sample2") == std::string::npos) continue;
                    const bool isLit = j.Glsl.find("pica_diffuse_sum") != std::string::npos;
                    const bool isExplicit = j.Glsl.find("gl_FragDepth =") != std::string::npos;
                    if (isLit) {
                        outLit = true;
                    } else if (isExplicit) {
                        outUnlitExplicit = true;
                    } else {
                        outUnlitRaster = true;
                    }
                }
            };

            // (1) Single-archive non-alpha-tested lit BCH: must NOT emit unlit variant.
            {
                const std::filesystem::path dir1 = tmpDir / "bch_wave27c_unlit_single_plain";
                std::filesystem::create_directories(dir1, ec);
                std::ofstream out(dir1 / "m0.bch", std::ios::binary);
                out.write(reinterpret_cast<const char*>(tex2LitPlain.data()),
                          static_cast<std::streamsize>(tex2LitPlain.size()));
                out.close();
                std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> jobs1;
                Require(Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
                            dir1, {}, jobs1, w27Opts, nullptr, &err),
                        ("Wave 27C single plain BCH extract failed: " + err).c_str());
                bool sawLit = false, sawUnlitRaster = false, sawUnlitExplicit = false;
                inspectTex2Unlit(jobs1, sawLit, sawUnlitRaster, sawUnlitExplicit);
                Require(sawLit && !sawUnlitRaster && !sawUnlitExplicit,
                        "Wave 27C: single-archive non-alpha-tested lit BCH must not emit unlit variant");
            }
            // (2) Single-archive alpha-tested lit BCH: MUST emit unlit (0x08F=0) raster-only variant.
            {
                const std::filesystem::path dir2 = tmpDir / "bch_wave27c_unlit_single_alpha";
                std::filesystem::create_directories(dir2, ec);
                std::ofstream out(dir2 / "m0.bch", std::ios::binary);
                out.write(reinterpret_cast<const char*>(tex2LitAlpha.data()),
                          static_cast<std::streamsize>(tex2LitAlpha.size()));
                out.close();
                std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> jobs2;
                Require(Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
                            dir2, {}, jobs2, w27Opts, nullptr, &err),
                        ("Wave 27C alpha-tested BCH extract failed: " + err).c_str());
                bool sawLit = false, sawUnlitRaster = false, sawUnlitExplicit = false;
                inspectTex2Unlit(jobs2, sawLit, sawUnlitRaster, sawUnlitExplicit);
                Require(sawLit && sawUnlitRaster && !sawUnlitExplicit,
                        "Wave 27C: alpha-tested lit BCH must emit raster-only unlit (0x08F=0) variant");
            }
            // (3) Recurring (2-archive) non-alpha-tested lit BCH: MUST emit unlit raster-only variant.
            {
                const std::filesystem::path dir3 = tmpDir / "bch_wave27c_unlit_recurring";
                std::filesystem::create_directories(dir3, ec);
                for (const char* fname : {"m0.bch", "m1.bch"}) {
                    std::ofstream out(dir3 / fname, std::ios::binary);
                    out.write(reinterpret_cast<const char*>(tex2LitPlain.data()),
                              static_cast<std::streamsize>(tex2LitPlain.size()));
                }
                std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> jobs3;
                Require(Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
                            dir3, {}, jobs3, w27Opts, nullptr, &err),
                        ("Wave 27C recurring BCH extract failed: " + err).c_str());
                bool sawLit = false, sawUnlitRaster = false, sawUnlitExplicit = false;
                inspectTex2Unlit(jobs3, sawLit, sawUnlitRaster, sawUnlitExplicit);
                Require(sawLit && sawUnlitRaster && !sawUnlitExplicit,
                        "Wave 27C: recurring lit BCH must emit raster-only unlit (0x08F=0) variant");
            }
        }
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
    //    keeps kSwitchShaderPrecompileRecipeVersion at 9U for fresh/v9 Maxwell
    //    fast-math packs, NEVER invalidates existing recipe 2..8 user packs
    //    into a 300s blocking boot wait, aligns runtime v7/v8/v9 fast-math dialect
    //    to the on-disk pack, and caps any update recompile at <= 15s.
    {
        Require(Sm3dlNativeGame::kSwitchShaderPrecompileRecipeVersion == 13U &&
                    Sm3dlNativeGame::kSwitchShaderPrecompileFastV8RecipeVersion == 8U &&
                    Sm3dlNativeGame::kSwitchShaderPrecompileFastV9RecipeVersion == 9U &&
                    Sm3dlNativeGame::kSwitchShaderPrecompileFastV10RecipeVersion == 10U &&
                    Sm3dlNativeGame::kSwitchShaderPrecompileFastV11RecipeVersion == 13U,
                "kSwitchShaderPrecompileRecipeVersion must be 13U with FastV11 at 13U");
        Require(Sm3dlNativeGame::kSwitchShaderPrecompileFastCodegenMinVersion == 2U &&
                    Sm3dlNativeGame::kSwitchShaderPrecompileMinCompatibleRecipeVersion == 2U &&
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(2U, true) == 2U &&
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(0U, true) == 2U &&
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(6U, true) == 6U &&
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(2U, true, true) == 13U &&
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(0U, true, true) == 13U &&
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(14U, true, true) == 14U &&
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
        const std::string freshR10Fast =
            Sm3dlNativeGame::BuildShaderPrecompileStamp("e876af5a8ae43fb2", true, 300000000ULL, 3000000ULL, 10U);
        Require(Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(
                    titleR2Fast, "e876af5a8ae43fb2", true, 300000000ULL, 3000000ULL,
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(2U, true)),
                "existing recipe=2 fast-math stamp must stay compatible with zero boot recompile");
        Require(Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(
                    freshR10Fast, "e876af5a8ae43fb2", true, 300000000ULL, 3000000ULL,
                    Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(2U, true)) &&
                    !Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(
                        freshR10Fast, "e876af5a8ae43fb2", true, 300000000ULL, 3000000ULL,
                        Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(2U, true, true)),
                "existing recipe=10 pack must stay compatible on boot yet upgrade on explicit ForceV8 rebuild");
        // Wave H5B-2: a leftover legacy config/shader_fast_v8 = "1" from an older
        // build's Rebuild action must not force a boot rebuild of a recipe=12 pack.
        {
            namespace G = Sm3dlNativeGame;
            const std::string r12Fast =
                G::BuildShaderPrecompileStamp("e876af5a8ae43fb2", true, 300000000ULL, 3000000ULL, 12U);
            const auto leftover = G::ResolveShaderBootRebuildRequest(G::FastMathV8Override::ForceV8, false);
            const bool leftoverForces = G::ShouldForceBootShaderUpgrade(true, leftover.Override, false);
            Require(leftover.Override == G::FastMathV8Override::Auto && !leftover.RebuildOnce &&
                        leftover.RemoveLegacyForceV8File && !leftoverForces &&
                        G::ShaderPrecompileStampIsCompatible(
                            r12Fast, "e876af5a8ae43fb2", true, 300000000ULL, 3000000ULL,
                            G::EffectiveMinCompatibleShaderRecipeVersion(2U, true, leftoverForces)) &&
                        !G::ShouldConsumeShaderRebuildOnceMarker(leftover, true, 12U),
                    "legacy shader_fast_v8=1 + recipe=12 pack: no forced rebuild, instant boot, legacy file removed");
            // Same leftover on its own never turns on the newest dialect for an old pack.
            Require(!G::ResolveFastMathV8Mode(true, true, 7U, leftover.Override) &&
                        !G::ResolveFastMathV11Mode(true, true, 12U, leftover.Override),
                    "legacy shader_fast_v8=1 leaves an old pack on its own dialect (Auto)");
            // Explicit one-shot marker: forced rebuild of the recipe=12 pack, consumed on completion.
            const auto once = G::ResolveShaderBootRebuildRequest(G::FastMathV8Override::Auto, true);
            const bool onceForces = G::ShouldForceBootShaderUpgrade(true, once.Override, false);
            Require(once.Override == G::FastMathV8Override::ForceV8 && once.RebuildOnce &&
                        !once.RemoveLegacyForceV8File && onceForces &&
                        !G::ShaderPrecompileStampIsCompatible(
                            r12Fast, "e876af5a8ae43fb2", true, 300000000ULL, 3000000ULL,
                            G::EffectiveMinCompatibleShaderRecipeVersion(2U, true, onceForces)) &&
                        !G::ShouldConsumeShaderRebuildOnceMarker(once, true, 12U) &&
                        G::ShouldConsumeShaderRebuildOnceMarker(
                            once, true, G::kSwitchShaderPrecompileRecipeVersion),
                    "shader_rebuild_once: one-shot forced rebuild, marker kept until the latest recipe is written");
            // Marker plus leftover "1": one rebuild, and the stale file is still cleaned up.
            const auto both = G::ResolveShaderBootRebuildRequest(G::FastMathV8Override::ForceV8, true);
            Require(both.Override == G::FastMathV8Override::ForceV8 && both.RebuildOnce &&
                        both.RemoveLegacyForceV8File,
                    "shader_rebuild_once + legacy shader_fast_v8=1: rebuild once and remove the legacy file");
            // Legacy "0" opt-out stays intact (kept on disk, honoured) even with the marker.
            const auto optOut = G::ResolveShaderBootRebuildRequest(G::FastMathV8Override::ForceLegacyV7, true);
            Require(optOut.Override == G::FastMathV8Override::ForceLegacyV7 && optOut.RebuildOnce &&
                        !optOut.RemoveLegacyForceV8File &&
                        !G::ShouldForceBootShaderUpgrade(true, optOut.Override, false) &&
                        G::ShouldConsumeShaderRebuildOnceMarker(optOut, true, 7U) &&
                        G::ResolveShaderBootRebuildRequest(G::FastMathV8Override::ForceLegacyV7, false).Override ==
                            G::FastMathV8Override::ForceLegacyV7,
                    "legacy shader_fast_v8=0 opt-out is kept and honoured; the marker is consumed");
            // No files: Auto, nothing to do; fast math off consumes a marker at once.
            const auto none = G::ResolveShaderBootRebuildRequest(G::FastMathV8Override::Auto, false);
            Require(none.Override == G::FastMathV8Override::Auto && !none.RebuildOnce &&
                        !none.RemoveLegacyForceV8File && !G::ShouldConsumeShaderRebuildOnceMarker(none, true, 13U) &&
                        G::ShouldConsumeShaderRebuildOnceMarker(once, false, 0U) &&
                        std::string_view(G::kShaderRebuildOnceConfigName) == "shader_rebuild_once" &&
                        std::string_view(G::kLegacyShaderFastV8ConfigName) == "shader_fast_v8",
                    "no override files: Auto boot; fast math off consumes the one-shot marker");
        }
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
                    Sm3dlNativeGame::ResolveFastMathV8Mode(true, true, 9U) &&
                    Sm3dlNativeGame::ResolveFastMathV8Mode(true, false, 0U) &&
                    !Sm3dlNativeGame::ResolveFastMathV8Mode(false, false, 0U) &&
                    Sm3dlNativeGame::ResolveFastMathV8Mode(
                        true, true, 6U, Sm3dlNativeGame::FastMathV8Override::ForceV8) &&
                    !Sm3dlNativeGame::ResolveFastMathV8Mode(
                        true, true, 8U, Sm3dlNativeGame::FastMathV8Override::ForceLegacyV7),
                "ResolveFastMathV8Mode must match existing pre-v8 packs to legacy v7 dialect and fresh/v8+ packs to v8+");
        Require(!Sm3dlNativeGame::ResolveFastMathV9Mode(true, true, 6U) &&
                    !Sm3dlNativeGame::ResolveFastMathV9Mode(true, true, 8U) &&
                    Sm3dlNativeGame::ResolveFastMathV9Mode(true, true, 9U) &&
                    Sm3dlNativeGame::ResolveFastMathV9Mode(true, true, 10U) &&
                    Sm3dlNativeGame::ResolveFastMathV9Mode(true, false, 0U) &&
                    !Sm3dlNativeGame::ResolveFastMathV9Mode(false, false, 0U) &&
                    Sm3dlNativeGame::ResolveFastMathV9Mode(
                        true, true, 8U, Sm3dlNativeGame::FastMathV8Override::ForceV8) &&
                    !Sm3dlNativeGame::ResolveFastMathV9Mode(
                        true, true, 9U, Sm3dlNativeGame::FastMathV8Override::ForceLegacyV7),
                "ResolveFastMathV9Mode must keep existing recipe=8 packs on v8 dialect and fresh/v9+ packs on v9+");
        Require(!Sm3dlNativeGame::ResolveFastMathV10Mode(true, true, 6U) &&
                    !Sm3dlNativeGame::ResolveFastMathV10Mode(true, true, 8U) &&
                    !Sm3dlNativeGame::ResolveFastMathV10Mode(true, true, 9U) &&
                    Sm3dlNativeGame::ResolveFastMathV10Mode(true, true, 10U) &&
                    Sm3dlNativeGame::ResolveFastMathV10Mode(true, true, 11U) &&
                    Sm3dlNativeGame::ResolveFastMathV10Mode(true, true, 12U) &&
                    Sm3dlNativeGame::ResolveFastMathV10Mode(true, true, 13U) &&
                    Sm3dlNativeGame::ResolveFastMathV10Mode(true, false, 0U) &&
                    !Sm3dlNativeGame::ResolveFastMathV10Mode(false, false, 0U) &&
                    Sm3dlNativeGame::ResolveFastMathV10Mode(
                        true, true, 9U, Sm3dlNativeGame::FastMathV8Override::ForceV8) &&
                    !Sm3dlNativeGame::ResolveFastMathV10Mode(
                        true, true, 10U, Sm3dlNativeGame::FastMathV8Override::ForceLegacyV7),
                "ResolveFastMathV10Mode must keep existing recipe=9 packs on v9 dialect and fresh/v10+ packs on v10");
        Require(!Sm3dlNativeGame::ResolveFastMathV11Mode(true, true, 6U) &&
                    !Sm3dlNativeGame::ResolveFastMathV11Mode(true, true, 8U) &&
                    !Sm3dlNativeGame::ResolveFastMathV11Mode(true, true, 9U) &&
                    !Sm3dlNativeGame::ResolveFastMathV11Mode(true, true, 10U) &&
                    !Sm3dlNativeGame::ResolveFastMathV11Mode(true, true, 11U) &&
                    !Sm3dlNativeGame::ResolveFastMathV11Mode(true, true, 12U) &&
                    Sm3dlNativeGame::ResolveFastMathV11Mode(true, true, 13U) &&
                    Sm3dlNativeGame::ResolveFastMathV11Mode(true, false, 0U) &&
                    !Sm3dlNativeGame::ResolveFastMathV11Mode(false, false, 0U) &&
                    Sm3dlNativeGame::ResolveFastMathV11Mode(
                        true, true, 12U, Sm3dlNativeGame::FastMathV8Override::ForceV8) &&
                    !Sm3dlNativeGame::ResolveFastMathV11Mode(
                        true, true, 13U, Sm3dlNativeGame::FastMathV8Override::ForceLegacyV7),
                "ResolveFastMathV11Mode must keep existing recipe 2..12 packs on v7..v10 dialect and fresh/recipe=13 packs on v11");

        // Regression guard: both fresh installs and explicit rebuilds compile the
        // complete shader set without truncating or overwriting a valid pack with
        // an incomplete partial pack (MaxWallSeconds == 0.0). Custom bounded
        // budgets (if ever constructed) still honor must-keep + MinHotFragments.
        const auto updateBudget = Sm3dlNativeGame::ComputePrecompileBootBudget(/*hasValidExistingPack=*/true);
        const auto freshBudget = Sm3dlNativeGame::ComputePrecompileBootBudget(/*hasValidExistingPack=*/false);
        const Sm3dlNativeGame::PrecompileBootBudget customCappedBudget{true, 20.0, 250U};
        Require(updateBudget.IsUpdate &&
                    updateBudget.MaxWallSeconds == 0.0 &&
                    updateBudget.MinHotFragments == 0U &&
                    !Sm3dlNativeGame::ShouldStopPrecompileForBudget(updateBudget, 300.0) &&
                    !Sm3dlNativeGame::ShouldStopPrecompileForBudget(updateBudget, 300.0, false, 999U) &&
                    !freshBudget.IsUpdate &&
                    freshBudget.MaxWallSeconds == 0.0 &&
                    freshBudget.MinHotFragments == 0U &&
                    !Sm3dlNativeGame::ShouldStopPrecompileForBudget(freshBudget, 300.0) &&
                    !Sm3dlNativeGame::ShouldStopPrecompileForBudget(customCappedBudget, 19.99) &&
                    Sm3dlNativeGame::ShouldStopPrecompileForBudget(customCappedBudget, 20.0) &&
                    !Sm3dlNativeGame::ShouldStopPrecompileForBudget(customCappedBudget, 30.0, true, 500U) &&
                    !Sm3dlNativeGame::ShouldStopPrecompileForBudget(customCappedBudget, 30.0, false, 249U) &&
                    Sm3dlNativeGame::ShouldStopPrecompileForBudget(customCappedBudget, 20.0, false, 250U),
                "ComputePrecompileBootBudget must be uncapped for complete non-destructive rebuilds and fresh setups");

        // Seamless zero-wait update policy: existing recipe 2..9 packs stay instant
        // on Auto (no forced boot rebuild, no auto background rebuild). Boot rebuild
        // runs ONLY on explicit ForceV8 (Settings -> Rebuild Shader Cache).
        Require(!Sm3dlNativeGame::ShouldForceBootShaderUpgrade(true, Sm3dlNativeGame::FastMathV8Override::Auto, false) &&
                    !Sm3dlNativeGame::ShouldForceBootShaderUpgrade(true, Sm3dlNativeGame::FastMathV8Override::Auto, true) &&
                    Sm3dlNativeGame::ShouldForceBootShaderUpgrade(true, Sm3dlNativeGame::FastMathV8Override::ForceV8, false) &&
                    Sm3dlNativeGame::ShouldForceBootShaderUpgrade(true, Sm3dlNativeGame::FastMathV8Override::ForceV8, true) &&
                    !Sm3dlNativeGame::ShouldForceBootShaderUpgrade(true, Sm3dlNativeGame::FastMathV8Override::ForceLegacyV7, false) &&
                    !Sm3dlNativeGame::ShouldForceBootShaderUpgrade(false, Sm3dlNativeGame::FastMathV8Override::ForceV8, false),
                "ShouldForceBootShaderUpgrade must trigger only on explicit ForceV8 with fastMath enabled");

        // ETA formatter & active shader pack recipe version tracker.
        Require(Sm3dlNativeGame::FormatPrecompileEta(0.2) == "~1s left" &&
                    Sm3dlNativeGame::FormatPrecompileEta(45.2) == "~46s left" &&
                    Sm3dlNativeGame::FormatPrecompileEta(59.1) == "~1m 0s left" &&
                    Sm3dlNativeGame::FormatPrecompileEta(135.0) == "~2m 15s left",
                "FormatPrecompileEta must format seconds and minutes cleanly");
        Sm3dlNativeGame::SetActiveShaderPackRecipeVersion(9U);
        Require(Sm3dlNativeGame::ActiveShaderPackRecipeVersion() == 9U,
                "ActiveShaderPackRecipeVersion must record active recipe");
        Sm3dlNativeGame::SetActiveShaderPackRecipeVersion(13U);
        Require(Sm3dlNativeGame::ActiveShaderPackRecipeVersion() == 13U,
                "ActiveShaderPackRecipeVersion must update to latest recipe after rebuild");
        Sm3dlNativeGame::SetActiveShaderPackRecipeVersion(0U);

        // Update-cap priority ordering must place hot extra_fragment_states /
        // pack_boot_prewarm shaders first, then parametric uber fallbacks,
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

        // Prewarm key manifest parsing + hot-first prioritization + background cap.
        {
            const std::filesystem::path prewarmPath = tmpDir / "pack_boot_prewarm.txt";
            {
                std::ofstream pf(prewarmPath, std::ios::trunc);
                pf << "# comment line\n"
                   << "0x0000000000000055\n"
                   << "key=0000000000000066.dksh non_hex_label\n"
                   << "texture_name_ignored.png\n";
            }
            std::unordered_set<uint64_t> prewarmKeys;
            const size_t parsedKeys = Sm3dlNativeGame::LoadPrewarmShaderKeySet(prewarmPath, prewarmKeys);
            Require(parsedKeys == 2U && prewarmKeys.count(0x55ULL) == 1U && prewarmKeys.count(0x66ULL) == 1U,
                    "LoadPrewarmShaderKeySet must parse hex shader keys and ignore comments/non-hex tokens");

            Sm3dlNativeGame::StaticPrecompileShaderJob prewarmJob{
                Fast::Deko3d::ShaderStage::Fragment, 0x55ULL, 1U, "prewarmFrag", false};
            Sm3dlNativeGame::StaticPrecompileShaderJob extraSeededJob{
                Fast::Deko3d::ShaderStage::Fragment, 0x77ULL, 2U, "extraSeeded", true};
            std::vector<const Sm3dlNativeGame::StaticPrecompileShaderJob*> hotOrder{
                &fragLow, &vertJob, &prewarmJob, &fragHigh, &uberJob, &extraSeededJob};
            Sm3dlNativeGame::OrderPendingPrecompileJobs(hotOrder, true, &prewarmKeys);
            Require(hotOrder.size() == 6U &&
                        hotOrder[0] == &extraSeededJob &&
                        hotOrder[1] == &prewarmJob &&
                        hotOrder[2] == &uberJob &&
                        hotOrder[3] == &vertJob &&
                        hotOrder[4] == &fragHigh &&
                        hotOrder[5] == &fragLow,
                    "OrderPendingPrecompileJobs with prewarm keys must place extra/prewarm -> ubers -> vertex -> weighted fragments");

            // Capping at 3 jobs must STILL retain all 4 must-keep jobs (extra, prewarm, uber, vertex)
            // while trimming only the low-priority static tail.
            auto capped = hotOrder;
            Sm3dlNativeGame::PrioritizeAndCapBackgroundUpgradeJobs(capped, prewarmKeys, 3U);
            Require(capped.size() == 4U &&
                        capped[0] == &extraSeededJob &&
                        capped[1] == &prewarmJob &&
                        capped[2] == &uberJob &&
                        capped[3] == &vertJob,
                    "PrioritizeAndCapBackgroundUpgradeJobs must retain all must-keep jobs even when exceeding cap");

            // Capping at 5 jobs retains all 4 must-keep jobs + highest-weight fragment (dropping fragLow).
            auto capped5 = hotOrder;
            Sm3dlNativeGame::PrioritizeAndCapBackgroundUpgradeJobs(capped5, prewarmKeys, 5U);
            Require(capped5.size() == 5U && capped5[4] == &fragHigh,
                    "PrioritizeAndCapBackgroundUpgradeJobs must fill remaining slots with highest-weight fragments");

            // Adaptive inter-compile pacing: 0ms test, <11ms fast (2ms), moderate (15ms), warm (>12ms -> 30ms).
            Sm3dlNativeGame::BackgroundShaderUpgradePacingConfig pacing{};
            Require(Sm3dlNativeGame::ComputeAdaptiveInterCompilePauseMs(pacing, true, 8.0) == 2U &&
                        Sm3dlNativeGame::ComputeAdaptiveInterCompilePauseMs(pacing, true, 11.5) == 15U &&
                        Sm3dlNativeGame::ComputeAdaptiveInterCompilePauseMs(pacing, true, 13.5) == 30U &&
                        Sm3dlNativeGame::ComputeAdaptiveInterCompilePauseMs(pacing, false, 8.0) == 15U,
                    "ComputeAdaptiveInterCompilePauseMs must speed up under light load and back off under warm frames");
            pacing.InterCompilePauseMs = 0U;
            Require(Sm3dlNativeGame::ComputeAdaptiveInterCompilePauseMs(pacing, true, 13.5) == 0U,
                    "ComputeAdaptiveInterCompilePauseMs must honor InterCompilePauseMs == 0 for instant host tests");
        }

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
        size_t plainFullVerts = 0U;
        size_t plainPosOnlyVerts = 0U;
        for (const auto& j : plainJobs) {
            if (j.Stage != Fast::Deko3d::ShaderStage::Vertex) continue;
            if (j.Glsl.find("pica_primary_color") == std::string::npos) {
                ++plainPosOnlyVerts;
                Require(j.Glsl.find("gl_Position = vec4(pica_position.x, pica_position.y, -2.0 * pica_position.z - pica_position.w, pica_position.w);") !=
                            std::string::npos,
                        "extracted position-only VS must translate clip-space Z identically to full VS");
            } else {
                ++plainFullVerts;
            }
        }
        Require(plainStats.UniqueVertexJobs == 2U && plainFullVerts == 1U && plainPosOnlyVerts == 1U,
                "VS without normquat semantics must emit 1 deduplicated v6 full job + 1 position-only job");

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
        size_t plainFullVertCount = 0U;
        size_t posOnlyVertCount = 0U;
        for (const auto& j : bothJobs) {
            if (j.Stage != Fast::Deko3d::ShaderStage::Vertex) continue;
            if (j.Glsl.find("pica_primary_color") == std::string::npos) {
                ++posOnlyVertCount;
            } else if (j.Glsl.find("canonicalize_normquat") != std::string::npos) {
                ++canonicalizedVertCount;
            } else {
                ++plainFullVertCount;
            }
        }
        // Both SPBD programs have identical bytecode and position output mapping
        // (differing only in o1=normquat), so their position-only GLSL deduplicates
        // to 1 shared ShaderTextKey alongside the 2 v6 + 1 canonicalized full jobs.
        Require(bothStats.UniqueVertexJobs == 4U && plainFullVertCount == 2U &&
                    canonicalizedVertCount == 1U && posOnlyVertCount == 1U,
                "host extraction must emit v6, canonicalized, and deduplicated position-only variants for VS");

        // Verify Wave 22-PosVS dialect flag bit assignments and zero hash change
        // to normal VS ShaderTextKey, plus ShaderStateMapCache isolation.
        {
            static_assert(Fast::Deko3d::kShaderDialectPositionOnly == (1U << 5U));
            static_assert(Fast::Deko3d::kShaderDialectBoolSpecialized == (1U << 6U));
            Sm3dlNativeGame::Sm3dlPicaDrawPacket refPkt;
            refPkt.VertexShader.ProgramWordCount = 1U;
            refPkt.VertexShader.SwizzleWordCount = 1U;
            refPkt.VertexShader.Program[0U] = 0x88000000U;
            refPkt.Registers[0x2BAU] = 0U;
            refPkt.Registers[0x2BDU] = 1U;
            refPkt.Registers[0x4FU] = 1U;
            refPkt.Registers[0x50U] = 0x03020100U;
            Sm3dlNativeGame::Sm3dlPicaDecodedDrawState refSt{};
            refSt.ShaderInterface.VertexMainOffset = 0U;
            refSt.ShaderInterface.OutputMask = 1U;

            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader normalVs;
            Sm3dlNativeGame::Sm3dlPicaGeneratedVertexShader posOnlyVs;
            std::string vsErr;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(refPkt, refSt, normalVs, &vsErr),
                    vsErr.c_str());
            Sm3dlNativeGame::Sm3dlPicaVertexShaderGenOptions posOpts{};
            posOpts.PositionOnly = true;
            posOpts.BuildTemporalProgram = false;
            posOpts.BuildTemporalSources = false;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaVertexShader(
                        refPkt, refSt, posOnlyVs, posOpts, &vsErr),
                    vsErr.c_str());
            std::string normalGl43;
            std::string posOnlyGl43;
            Require(Fast::Renderer3ds::TranslatePicaShaderToOpenGl43(normalVs.Source, normalGl43, &vsErr) &&
                        Fast::Renderer3ds::TranslatePicaShaderToOpenGl43(posOnlyVs.Source, posOnlyGl43, &vsErr),
                    vsErr.c_str());
            const uint64_t normalKey =
                Fast::Deko3d::ShaderTextKey(Fast::Deko3d::ShaderStage::Vertex, normalGl43);
            const uint64_t posOnlyKey =
                Fast::Deko3d::ShaderTextKey(Fast::Deko3d::ShaderStage::Vertex, posOnlyGl43);
            Require(normalKey != posOnlyKey,
                    "position-only VS must have a distinct ShaderTextKey from normal VS");
            bool foundNormal = false;
            bool foundPosOnly = false;
            for (const auto& j : plainJobs) {
                if (j.Stage != Fast::Deko3d::ShaderStage::Vertex) continue;
                if (j.Key == normalKey) foundNormal = true;
                if (j.Key == posOnlyKey) foundPosOnly = true;
            }
            Require(foundNormal && foundPosOnly,
                    "extracted vertex jobs must preserve exact normal VS ShaderTextKey and seed position-only key");

            Fast::Deko3d::ShaderStateMapCache stateMap;
            Require(stateMap.Insert(Fast::Deko3d::ShaderStage::Vertex, normalVs.StateKey, 0U,
                                    normalKey, 80U, 0U),
                    "insert normal VS state map entry failed");
            Require(stateMap.Insert(Fast::Deko3d::ShaderStage::Vertex, normalVs.StateKey,
                                    Fast::Deko3d::kShaderDialectPositionOnly, posOnlyKey, 64U, 0U),
                    "insert position-only VS state map entry failed");
            const uint64_t boolSpecKey =
                Sm3dlNativeGame::DeriveSm3dlPicaBoolSpecializedVertexStateKey(normalVs.StateKey, 0x0003U);
            Require(stateMap.Insert(Fast::Deko3d::ShaderStage::Vertex, boolSpecKey,
                                    Fast::Deko3d::kShaderDialectBoolSpecialized, posOnlyKey ^ 0x55ULL, 48U, 0U),
                    "insert bool-specialized VS state map entry failed");
            uint64_t outDksh = 0U;
            uint32_t outUsed = 0U;
            uint8_t outFlags = 0U;
            Require(stateMap.Find(Fast::Deko3d::ShaderStage::Vertex, normalVs.StateKey, 0U,
                                  outDksh, outUsed, outFlags) &&
                        outDksh == normalKey && outUsed == 80U,
                    "normal VS state map entry must resolve cleanly without colliding with position-only");
            Require(stateMap.Find(Fast::Deko3d::ShaderStage::Vertex, normalVs.StateKey,
                                  Fast::Deko3d::kShaderDialectPositionOnly,
                                  outDksh, outUsed, outFlags) &&
                        outDksh == posOnlyKey && outUsed == 64U,
                    "position-only VS state map entry must resolve cleanly via kShaderDialectPositionOnly");
        }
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

            // (a) Trigger matrix: recipe 2..12 upgrade to recipe=13; no-op on recipe 13 or disabled modes.
            for (uint32_t r = 2U; r <= 12U; ++r) {
                Require(ShouldStartBackgroundV8Upgrade(true, true, true, true, true, r, FastMathV8Override::Auto),
                        "background upgrade must trigger for recipe 2..12 fast-math packs");
            }
            Require(!ShouldStartBackgroundV8Upgrade(true, true, true, true, true, 13U, FastMathV8Override::Auto),
                    "background upgrade must be a no-op when already on recipe=13");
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
                cfg.Pacing.ScanBatchPauseMs = 0U;
                cfg.Pacing.PackReadChunkPauseMs = 0U;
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
                Require(!upgrader.ConsumePendingCompleteToast(),
                        "ConsumePendingCompleteToast must remain false while upgrade is still running");
                const auto midProg = upgrader.SnapshotProgress();
                Require(midProg.TotalJobs > 0U && midProg.Percent >= 0 && midProg.Percent <= 99,
                        "SnapshotProgress must report 0..99% progress once jobs are queued");
                Require(bgCompiledCalls.load(std::memory_order_acquire) >= 4U && liveV7Checked > 0U,
                        "bg upgrader did not make steady-frame progress before cancel test");

                // Cancel and join cleanly mid-upgrade (must persist resumable .v8.part and keep v6 pack intact).
                upgrader.Shutdown();
                Require(!upgrader.IsRunning(), "upgrader thread must be joined after Shutdown()");
                Require(!upgrader.ConsumePendingCompleteToast(),
                        "cancelled mid-upgrade must never fire ConsumePendingCompleteToast");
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
                cfg2.Pacing.ScanBatchPauseMs = 0U;
                cfg2.Pacing.PackReadChunkPauseMs = 0U;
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
                Require(upgrader2.ConsumePendingCompleteToast() && !upgrader2.ConsumePendingCompleteToast(),
                        "ConsumePendingCompleteToast must return true exactly once after swap completion");
                const auto doneProg = upgrader2.SnapshotProgress();
                Require(doneProg.Completed && !doneProg.Active && doneProg.Percent == 100 &&
                            Sm3dlNativeGame::FormatBackgroundShaderUpgradeToastText(doneProg) ==
                                Sm3dlNativeGame::kShaderUpgradeCompleteToast,
                        "SnapshotProgress after swap completion must report Completed=true and 100%");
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
                        "swapped v9 DKP1 pack must contain all compiled v9 shaders");
            }
        }

        // 8. Generic external captured fragment-state seeding (--extra-fragment-states)
        //    and canonical register formatting round-trip.
        {
            Sm3dlNativeGame::ExtraFragmentStateRecord rec;
            Require(!Sm3dlNativeGame::ParseExtraFragmentStateLine("   # comment only", rec) &&
                        !Sm3dlNativeGame::ParseExtraFragmentStateLine("   ", rec) &&
                        !Sm3dlNativeGame::ParseExtraFragmentStateLine("bad_token_without_eq second", rec),
                    "ParseExtraFragmentStateLine must ignore comments/blank lines and reject malformed lines");

            Require(Sm3dlNativeGame::ParseExtraFragmentStateLine(
                        "42 080=1 0c0=0f3e0f3e 0c1=00000010 0c2=00040008 104=00008061 weight=25 color_mask=0x7 depth_write=0",
                        rec),
                    "ParseExtraFragmentStateLine must parse labeled register + metadata lines");
            Require(rec.Weight == 25U && rec.ColorWriteMask == 0x07U && !rec.DepthWriteEnabled,
                    "ParseExtraFragmentStateLine must decode weight, color_mask, and depth_write");

            auto samplePkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>();
            samplePkt->Registers[0x080U] = 0x3U;
            samplePkt->Registers[0x0C0U] = 0x0F430F43U;
            samplePkt->Registers[0x0C2U] = 0x00010008U;
            samplePkt->Registers[0x104U] = 0x00004061U;
            for (uint16_t base : {uint16_t{0x0C8U}, uint16_t{0x0D0U}, uint16_t{0x0D8U},
                                  uint16_t{0x0F0U}, uint16_t{0x0F8U}}) {
                samplePkt->Registers[base] = 0x0FFF0FFFU;
            }
            Sm3dlNativeGame::Sm3dlPicaDecodedDrawState sampleSt{};
            sampleSt.Textures[0].Enabled = true;
            sampleSt.Textures[1].Enabled = true;
            sampleSt.OutputMerger.ColorWriteMask = 0x07U;
            sampleSt.Framebuffer.ColorFormat = 1U;
            sampleSt.OutputMerger.Depth.WriteEnabled = false;
            const std::string formatted =
                Sm3dlNativeGame::FormatSm3dlPicaFragmentStateRegs(*samplePkt, sampleSt);
            Sm3dlNativeGame::ExtraFragmentStateRecord roundTrip;
            Require(Sm3dlNativeGame::ParseExtraFragmentStateLine(formatted, roundTrip) &&
                        roundTrip.ColorWriteMask == 0x07U &&
                        roundTrip.ColorFormat == 1U &&
                        !roundTrip.DepthWriteEnabled,
                    "FormatSm3dlPicaFragmentStateRegs must round-trip cleanly through ParseExtraFragmentStateLine");

            const std::filesystem::path extraPath = tmpDir / "extra_fragment_states.txt";
            {
                std::ofstream ef(extraPath, std::ios::trunc);
                ef << "# Generic captured fragment state seed\n"
                   << "seed_0 " << formatted << " weight=33\n";
            }
            std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> seededJobs;
            Sm3dlNativeGame::StaticPrecompileExtractionStats seededStats;
            Sm3dlNativeGame::StaticPrecompileExtractOptions seededOpts;
            seededOpts.FastMathDialect = Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV9;
            seededOpts.ExtraFragmentStatesPath = extraPath;
            std::string seededErr;
            Require(Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
                        cmbDir, {}, seededJobs, seededOpts, &seededStats, &seededErr),
                    ("ExtractStaticSm3dlShadersWithOptions with ExtraFragmentStatesPath failed: " + seededErr).c_str());
            Require(seededStats.ExtraFragmentStatesSeeded == 1U,
                    "ExtraFragmentStatesSeeded must report seeded state count");

            Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader expectedFs;
            sampleSt.Viewport.ZBuffering = true;
            sampleSt.Viewport.DepthRange = -1.0F;
            sampleSt.Viewport.NearPlane = 0.0F;
            Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                        *samplePkt, sampleSt, expectedFs, &seededErr,
                        Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::OfflineSource,
                        Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                        Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV9),
                    ("expected seeded shader gen failed: " + seededErr).c_str());
            std::string expectedGl43;
            Require(Fast::Renderer3ds::TranslatePicaShaderToOpenGl43(expectedFs.Source, expectedGl43, &seededErr),
                    "TranslatePicaShaderToOpenGl43 failed for expected seeded shader");
            const uint64_t expectedKey =
                Fast::Deko3d::ShaderTextKey(Fast::Deko3d::ShaderStage::Fragment, expectedGl43);
            bool foundSeededKey = false;
            bool seededMarkedHot = false;
            for (const auto& j : seededJobs) {
                if (j.Stage == Fast::Deko3d::ShaderStage::Fragment && j.Key == expectedKey) {
                    foundSeededKey = true;
                    seededMarkedHot = j.HotSeeded;
                    break;
                }
            }
            Require(foundSeededKey && seededMarkedHot,
                    "seeded extra fragment state key must be present and marked HotSeeded in extracted v9 job list");
        }

        // 9. Silent Core-1 background pack upgrade v9 -> v10 keeping
        //    kMinCompatibleVersion == 2U, live v9 dialect isolation, compact v10
        //    specialized shaders, and untouched parametric usampler2D ubers.
        {
            using Sm3dlNativeGame::BackgroundShaderPackUpgrader;
            using Sm3dlNativeGame::BackgroundShaderUpgradeConfig;

            struct ScopedGlobalV9Session {
                uint32_t PrevBits = 0U;
                ScopedGlobalV9Session() {
                    PrevBits = Fast::PicaAbCycle::gState.Bits.load(std::memory_order_relaxed);
                    if (!Sm3dlNativeGame::TevExpressions::FragmentFastMath()) {
                        Fast::PicaAbCycle::gState.Bits.store(
                            PrevBits ^ Fast::PicaAbCycle::kShader, std::memory_order_relaxed);
                    }
                    Sm3dlNativeGame::TevExpressions::SetFragmentFastMathV8Enabled(true);
                    Sm3dlNativeGame::TevExpressions::SetFragmentFastMathV9Enabled(true);
                    Sm3dlNativeGame::TevExpressions::SetFragmentFastMathV10Enabled(false);
                }
                ~ScopedGlobalV9Session() {
                    Sm3dlNativeGame::TevExpressions::ResetFragmentFastMathV10Override();
                    Sm3dlNativeGame::TevExpressions::ResetFragmentFastMathV9Override();
                    Sm3dlNativeGame::TevExpressions::ResetFragmentFastMathV8Override();
                    Fast::PicaAbCycle::gState.Bits.store(PrevBits, std::memory_order_relaxed);
                }
            } liveV9Session;

            const std::filesystem::path bgV10Dir = tmpDir / "bg_v9_to_v10_cache";
            std::filesystem::create_directories(bgV10Dir, ec);
            const std::filesystem::path packPath = bgV10Dir / "deko3d-fast.pack";
            const std::filesystem::path stampPath = bgV10Dir / "precompile-fast.stamp";
            const std::string uamId = "bgv10testuam1234";
            const uint64_t fakeRomfsSize = 222222ULL;
            const uint64_t fakeCodeSize = 333333ULL;
            const std::string v9Stamp =
                Sm3dlNativeGame::BuildShaderPrecompileStamp(uamId, true, fakeRomfsSize, fakeCodeSize, 9U);
            Require(Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(
                        v9Stamp, uamId, true, fakeRomfsSize, fakeCodeSize,
                        Sm3dlNativeGame::kSwitchShaderPrecompileMinCompatibleRecipeVersion),
                    "recipe=9 stamp must remain compatible under kMinCompatibleVersion == 2U");

            // Seed a valid v9 pack containing the 12 bit-identical parametric ubers
            // to prove v9->v10 background upgrade reuses parametric ubers directly.
            {
                std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> v9Jobs;
                Sm3dlNativeGame::StaticPrecompileExtractOptions v9Opts;
                v9Opts.FastMathDialect = Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV9;
                std::string extractErr;
                Require(Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
                            cmbDir, {}, v9Jobs, v9Opts, nullptr, &extractErr),
                        extractErr.c_str());
                std::vector<Sm3dlNativeGame::CompiledShaderBlob> seedV9;
                seedV9.reserve(v9Jobs.size());
                for (const auto& j : v9Jobs) {
                    seedV9.push_back({j.Stage, j.Key, MakeSyntheticDksh(0U, 0x90U)});
                }
                std::string packErr;
                Require(Sm3dlNativeGame::WriteDeko3dShaderPack(packPath, std::move(seedV9), nullptr, &packErr),
                        packErr.c_str());
                std::ofstream sf(stampPath, std::ios::binary | std::ios::trunc);
                sf << v9Stamp;
            }

            std::atomic<size_t> seenCompactV10{0U};
            std::atomic<size_t> seenFloatLutV10{0U};
            std::atomic<size_t> seenLegacyUber{0U};
            BackgroundShaderPackUpgrader upgrader;
            BackgroundShaderUpgradeConfig cfg;
            cfg.CacheDir = bgV10Dir;
            cfg.RomfsPath = cmbDir;
            cfg.CodeBinPath.clear();
            cfg.UamIdentity = uamId;
            cfg.RomfsSize = fakeRomfsSize;
            cfg.CodeSize = fakeCodeSize;
            cfg.ExistingRecipeVersion = 9U;
            cfg.RespectLiveUamBusy = false;
            cfg.Pacing.BootGraceSeconds = 0.0;
            cfg.Pacing.MaxSteadyFrameMs = 15.0;
            cfg.Pacing.BusyBackoffMs = 5U;
            cfg.Pacing.InterCompilePauseMs = 0U;
            cfg.Pacing.ScanBatchPauseMs = 0U;
            cfg.Pacing.PackReadChunkPauseMs = 0U;
            cfg.Pacing.SteadyFramesRequired = 1U;
            std::mutex v10ToastMutex;
            std::vector<std::string> v10Toasts;
            cfg.OnToast = [&](std::string_view text) {
                std::lock_guard lock(v10ToastMutex);
                v10Toasts.emplace_back(text);
            };
            cfg.CompileStage = [&](Fast::Deko3d::ShaderStage stage, std::string_view glsl,
                                   std::vector<uint8_t>& outDksh, bool& outBusy) -> bool {
                outBusy = false;
                if (stage == Fast::Deko3d::ShaderStage::Fragment) {
                    const uint8_t flags = Fast::Deko3d::ComputeCanonicalShaderStageFlags(stage, glsl);
                    if ((flags & Fast::Deko3d::kShaderStageFlagCompactFragmentUbo) != 0U) {
                        seenCompactV10.fetch_add(1U, std::memory_order_relaxed);
                    }
                    if ((flags & Fast::Deko3d::kShaderStageFlagFloatLut) != 0U) {
                        seenFloatLutV10.fetch_add(1U, std::memory_order_relaxed);
                    }
                    if (glsl.find("PicaTevProgram") != std::string_view::npos &&
                        glsl.find("usampler2D pica_lighting_lut") != std::string_view::npos) {
                        seenLegacyUber.fetch_add(1U, std::memory_order_relaxed);
                    }
                }
                outDksh = MakeSyntheticDksh(0U, 0xA0U);
                return true;
            };
            Require(upgrader.Start(std::move(cfg)), "v9->v10 BackgroundShaderPackUpgrader::Start failed");
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
            while (!upgrader.IsDone() && std::chrono::steady_clock::now() < deadline) {
                // Live gameplay thread must stay strictly on v9 while Core-1 upgrades to v10.
                Require(Sm3dlNativeGame::TevExpressions::FragmentFastMathV9() &&
                            !Sm3dlNativeGame::TevExpressions::FragmentFastMathV10(),
                        "live gameplay thread dialect must remain pinned on v9 during v9->v10 background upgrade");
                upgrader.NotifyFrameTiming(6.0, false, false);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            upgrader.Shutdown();
            const auto stats = upgrader.SnapshotStats();
            Require(stats.Completed && stats.SwappedToV8 && !stats.Failed && !stats.Cancelled,
                    "v9->v10 background upgrade must complete and swap atomically");
            Require(upgrader.ConsumePendingCompleteToast() && !upgrader.ConsumePendingCompleteToast(),
                    "v9->v10 completion must fire ConsumePendingCompleteToast exactly once");
            {
                std::lock_guard lock(v10ToastMutex);
                Require(v10Toasts.size() == 2U &&
                            v10Toasts[0] == Sm3dlNativeGame::kShaderUpgradeUpdatingToast &&
                            v10Toasts[1] == Sm3dlNativeGame::kShaderUpgradeCompleteToast,
                        "v9->v10 OnToast must fire Updating shaders on start and Shaders updated on completion");
            }
            Require(stats.ReusedFromExistingPack >= 12U,
                    "v9->v10 background upgrade must reuse bit-identical parametric ubers and VS from v9 pack");
            Require(seenCompactV10.load(std::memory_order_relaxed) > 0U,
                    "v9->v10 background upgrade must emit compact v10 specialized fragments");
            std::ifstream newStamp(stampPath);
            std::string newStampLine;
            std::getline(newStamp, newStampLine);
            uint32_t newRecipe = 0U;
            Require(Sm3dlNativeGame::ParseShaderPrecompileStampRecipeVersion(newStampLine, newRecipe) &&
                        newRecipe == Sm3dlNativeGame::kSwitchShaderPrecompileRecipeVersion,
                    "swapped stamp after v9->v13 background upgrade must be recipe=13");

            // 10. Crash-recovery swap path + chunked >256 KiB pack read + progress text formatting.
            {
                Sm3dlNativeGame::BackgroundShaderUpgradeProgress scanP{};
                scanP.Active = true;
                scanP.TotalJobs = 0U;
                scanP.Percent = -1;
                Require(Sm3dlNativeGame::FormatBackgroundShaderUpgradeToastText(scanP) == "Updating shaders",
                        "initial scan toast text must be 'Updating shaders' without percentage");
                Sm3dlNativeGame::BackgroundShaderUpgradeProgress midP{};
                midP.Active = true;
                midP.TotalJobs = 100U;
                midP.CompletedJobs = 42U;
                midP.Percent = 42;
                Require(Sm3dlNativeGame::FormatBackgroundShaderUpgradeToastText(midP) ==
                            "Updating shaders (42%)",
                        "active compile toast text must include rounded live percentage");
                Sm3dlNativeGame::BackgroundShaderUpgradeProgress capP{};
                capP.Active = true;
                capP.TotalJobs = 100U;
                capP.CompletedJobs = 100U;
                capP.Percent = 100;
                Require(Sm3dlNativeGame::FormatBackgroundShaderUpgradeToastText(capP) ==
                            "Updating shaders (99%)",
                        "pre-swap active toast must cap at 99% until atomic swap finishes");
                Sm3dlNativeGame::BackgroundShaderUpgradeProgress doneP{};
                doneP.Completed = true;
                doneP.TotalJobs = 100U;
                doneP.CompletedJobs = 100U;
                doneP.Percent = 100;
                Require(Sm3dlNativeGame::FormatBackgroundShaderUpgradeToastText(doneP) ==
                            "Shaders updated (restart to apply)",
                        "completed toast text must match kShaderUpgradeCompleteToast");

                // Stage a >256 KiB verified DKP1 pack in deko3d-fast.v8.part with matching
                // v10 stamp to exercise BOTH chunked 256 KiB ReadFileBytesChunked AND
                // crash-recovery ConsumePendingCompleteToast().
                const std::filesystem::path recoveryDir = tmpDir / "bg_recovery_chunked";
                std::filesystem::create_directories(recoveryDir, ec);
                const std::filesystem::path recPartPack = recoveryDir / "deko3d-fast.v8.part";
                const std::filesystem::path recPartStamp = recoveryDir / "precompile-fast.v8.part.stamp";
                const std::filesystem::path recLivePack = recoveryDir / "deko3d-fast.pack";
                const std::filesystem::path recLiveStamp = recoveryDir / "precompile-fast.stamp";
                std::vector<Sm3dlNativeGame::CompiledShaderBlob> bigEntries;
                bigEntries.reserve(8U);
                for (uint64_t k = 1U; k <= 8U; ++k) {
                    // 40 KiB synthetic DKSH each -> ~320 KiB total (> 256 KiB chunk boundary).
                    auto bigDksh = MakeSyntheticDksh(0U, static_cast<uint8_t>(0x30U + k));
                    bigDksh.resize(40U * 1024U, static_cast<uint8_t>(0x30U + k));
                    const uint32_t header[6] = {
                        Fast::Deko3d::kDkshMagic, 24U, 64U,
                        static_cast<uint32_t>(bigDksh.size() - 88U), 24U, 1U,
                    };
                    std::memcpy(bigDksh.data(), header, sizeof(header));
                    bigEntries.push_back({Fast::Deko3d::ShaderStage::Fragment, 0xABC000ULL + k,
                                          std::move(bigDksh)});
                }
                std::string recErr;
                Require(Sm3dlNativeGame::WriteDeko3dShaderPack(recPartPack, std::move(bigEntries), nullptr,
                                                               &recErr),
                        ("failed to stage >256 KiB recovery pack: " + recErr).c_str());
                const std::string targetStamp = Sm3dlNativeGame::BuildShaderPrecompileStamp(
                    uamId, true, fakeRomfsSize, fakeCodeSize,
                    Sm3dlNativeGame::kSwitchShaderPrecompileRecipeVersion);
                {
                    std::ofstream sf(recPartStamp, std::ios::binary | std::ios::trunc);
                    sf << targetStamp;
                }

                std::vector<std::string> recToasts;
                std::mutex recToastMutex;
                BackgroundShaderPackUpgrader recUpgrader;
                BackgroundShaderUpgradeConfig recCfg;
                recCfg.CacheDir = recoveryDir;
                recCfg.RomfsPath = cmbDir;
                recCfg.UamIdentity = uamId;
                recCfg.RomfsSize = fakeRomfsSize;
                recCfg.CodeSize = fakeCodeSize;
                recCfg.ExistingRecipeVersion = 9U;
                recCfg.RespectLiveUamBusy = false;
                recCfg.Pacing.BootGraceSeconds = 0.0;
                recCfg.Pacing.BusyBackoffMs = 5U;
                recCfg.Pacing.InterCompilePauseMs = 0U;
                recCfg.Pacing.ScanBatchPauseMs = 0U;
                recCfg.Pacing.PackReadChunkPauseMs = 1U; // exercise inter-chunk sleep on >256 KiB pack
                recCfg.Pacing.SteadyFramesRequired = 1U;
                recCfg.OnToast = [&](std::string_view text) {
                    std::lock_guard lock(recToastMutex);
                    recToasts.emplace_back(text);
                };
                Require(recUpgrader.Start(std::move(recCfg)),
                        "crash-recovery BackgroundShaderPackUpgrader::Start failed");
                const auto recDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                while (!recUpgrader.IsDone() && std::chrono::steady_clock::now() < recDeadline) {
                    recUpgrader.NotifyFrameTiming(6.0, false, false);
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                recUpgrader.Shutdown();
                const auto recStats = recUpgrader.SnapshotStats();
                Require(recStats.Completed && recStats.SwappedToV8 && recStats.TotalJobs == 8U &&
                            !recStats.Failed && !recStats.Cancelled,
                        "crash-recovery chunked swap must verify >256 KiB pack and finalize cleanly");
                Require(!recUpgrader.ConsumePendingStartToast(),
                        "crash-recovery instant swap must not emit Updating shaders start toast");
                Require(recUpgrader.ConsumePendingCompleteToast() && !recUpgrader.ConsumePendingCompleteToast(),
                        "crash-recovery swap must fire ConsumePendingCompleteToast exactly once");
                Require(std::filesystem::exists(recLivePack) && std::filesystem::exists(recLiveStamp) &&
                            !std::filesystem::exists(recPartPack) && !std::filesystem::exists(recPartStamp),
                        "crash-recovery swap must atomically promote .v8.part and stamp");
                {
                    std::lock_guard lock(recToastMutex);
                    Require(recToasts.size() == 1U &&
                                recToasts[0] == Sm3dlNativeGame::kShaderUpgradeCompleteToast,
                            "crash-recovery OnToast must emit Shaders updated (restart to apply)");
                }
            }

            // 11. Scan ProgressCallback fires monotonically across files and shaders stages.
            {
                std::filesystem::path sampleArchive;
                for (const auto& ent : std::filesystem::directory_iterator(cmbDir, ec)) {
                    if (ent.is_regular_file(ec) && ent.path().extension() == ".lzs") {
                        sampleArchive = ent.path();
                        break;
                    }
                }
                Require(!sampleArchive.empty(), "synthetic archive fixture must exist for scan progress test");
                const std::filesystem::path multiDir = tmpDir / "scan_progress_romfs";
                std::filesystem::create_directories(multiDir, ec);
                for (int idx = 0; idx < 12; ++idx) {
                    const std::filesystem::path dst =
                        multiDir / ("archive_" + std::to_string(idx) + ".gar.lzs");
                    std::filesystem::copy_file(
                        sampleArchive, dst, std::filesystem::copy_options::overwrite_existing, ec);
                }
                std::vector<std::pair<size_t, size_t>> fileProg;
                std::vector<std::pair<size_t, size_t>> shaderProg;
                Sm3dlNativeGame::StaticPrecompileExtractOptions progOpts{};
                progOpts.FastMathDialect = Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV10;
                progOpts.ProgressCallback = [&](size_t done, size_t total, const char* stage) {
                    if (stage != nullptr && std::strcmp(stage, "files") == 0) {
                        fileProg.emplace_back(done, total);
                    } else if (stage != nullptr && std::strcmp(stage, "shaders") == 0) {
                        shaderProg.emplace_back(done, total);
                    }
                };
                std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> progJobs;
                std::string progErr;
                Require(Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
                            multiDir, {}, progJobs, progOpts, nullptr, &progErr),
                        ("ExtractStaticSm3dlShadersWithOptions progress test failed: " + progErr).c_str());
                Require(fileProg.size() >= 3U && fileProg.front().first == 0U &&
                            fileProg.back().first == 12U && fileProg.back().second == 12U,
                        "scan ProgressCallback must report monotonic 0..N progress across archives");
                for (size_t k = 1U; k < fileProg.size(); ++k) {
                    Require(fileProg[k].first >= fileProg[k - 1U].first &&
                                fileProg[k].first <= fileProg[k].second,
                            "files scan ProgressCallback must be monotonically non-decreasing");
                }
                Require(!shaderProg.empty() && shaderProg.back().first == shaderProg.back().second &&
                            shaderProg.back().second > 0U,
                        "shaders scan ProgressCallback must reach completion cleanly");
                for (size_t k = 1U; k < shaderProg.size(); ++k) {
                    Require(shaderProg[k].first >= shaderProg[k - 1U].first &&
                                shaderProg[k].first <= shaderProg[k].second,
                            "shaders scan ProgressCallback must be monotonically non-decreasing");
                }
            }
        }
    }

    // 25. Multi-worker parallel ETA scaling and work-stealing batch execution tests.
    {
        // 1-worker parallel ETA matches single-worker ETA identically.
        const double singleEta = Sm3dlNativeGame::EstimatePrecompileRemainingSeconds(
            10U, 20U, 1.0, 100U, 300U, 2.5);
        const double par1Eta = Sm3dlNativeGame::EstimateParallelPrecompileRemainingSeconds(
            10U, 20U, 1.0, 100U, 300U, 2.5, 3.5, 1U);
        Require(std::abs(singleEta - par1Eta) < 1e-6,
                "1-worker parallel ETA must match single-worker ETA");

        // 3 workers achieving 2.8x CPU-to-wall throughput must scale remaining ETA by 1/2.8.
        // totalCpu = 1.0 + 2.5 = 3.5s, wall = 1.25s => observedParallelism = 2.8.
        const double par3Eta = Sm3dlNativeGame::EstimateParallelPrecompileRemainingSeconds(
            10U, 20U, 1.0, 100U, 300U, 2.5, 1.25, 3U);
        const double expectedPar3 = singleEta / 2.8;
        Require(std::abs(par3Eta - expectedPar3) < 1e-6,
                "3-worker parallel ETA must divide CPU ETA by observed parallelism");

        // Observed parallelism must clamp to [1.0, workerCount].
        const double parClampedHigh = Sm3dlNativeGame::EstimateParallelPrecompileRemainingSeconds(
            10U, 20U, 1.0, 100U, 300U, 2.5, 0.1, 3U);
        Require(std::abs(parClampedHigh - (singleEta / 3.0)) < 1e-6,
                "parallel ETA must clamp observed parallelism to workerCount");
        const double parClampedLow = Sm3dlNativeGame::EstimateParallelPrecompileRemainingSeconds(
            10U, 20U, 1.0, 100U, 300U, 2.5, 10.0, 3U);
        Require(std::abs(parClampedLow - singleEta) < 1e-6,
                "parallel ETA must not drop below 1.0x parallelism");
        Require(Sm3dlNativeGame::EstimateParallelPrecompileRemainingSeconds(
                    10U, 0U, 1.0, 100U, 0U, 2.5, 1.25, 3U) == 0.0,
                "parallel ETA with 0 remaining jobs must be 0.0");

        // 3-worker work-stealing batch execution: exact completeness, zero duplicates,
        // decoupled 64-entry partial-log flushing, and exact recovery.
        std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> poolJobs;
        std::vector<const Sm3dlNativeGame::StaticPrecompileShaderJob*> poolPtrs;
        poolJobs.reserve(200U);
        poolPtrs.reserve(200U);
        for (size_t i = 0U; i < 200U; ++i) {
            Sm3dlNativeGame::StaticPrecompileShaderJob job{};
            job.Stage = (i < 20U) ? Fast::Deko3d::ShaderStage::Vertex
                                  : Fast::Deko3d::ShaderStage::Fragment;
            job.Key = 0x50000000ULL + static_cast<uint64_t>(i);
            job.PriorityWeight = static_cast<uint32_t>(200U - i);
            job.Glsl = "// synthetic job " + std::to_string(i);
            poolJobs.push_back(std::move(job));
        }
        for (const auto& j : poolJobs) {
            poolPtrs.push_back(&j);
        }
        const std::filesystem::path parPartPath = tmpDir / "parallel_pool.part";
        std::filesystem::remove(parPartPath, ec);
        std::vector<Sm3dlNativeGame::CompiledShaderBlob> parCompiled;
        std::atomic<size_t> invocations{0U};
        const auto res = Sm3dlNativeGame::ExecuteParallelPrecompileWorkPool(
            poolPtrs, nullptr, Sm3dlNativeGame::PrecompileBootBudget{false, 0.0, 0U},
            Sm3dlNativeGame::kSwitchPrecompileWorkerCount, parPartPath, parCompiled,
            [&](Fast::Deko3d::ShaderStage, std::string_view glsl, std::vector<uint8_t>& outDksh) {
                invocations.fetch_add(1U, std::memory_order_relaxed);
                outDksh = MakeSyntheticDksh(1024U, static_cast<uint8_t>(glsl.size() & 0xFFU));
                return true;
            },
            nullptr, 64U);
        Require(!res.Cancelled && !res.BudgetReached, "parallel pool must complete normally");
        Require(res.CompiledOk == 200U && res.CompiledFailed == 0U && invocations.load() == 200U,
                "parallel pool must execute every job exactly once");
        Require(res.DoneVert == 20U && res.DoneFrag == 180U,
                "parallel pool stage counters mismatch");
        Require(parCompiled.size() == 200U, "parallel pool compiled vector size mismatch");
        std::unordered_set<uint64_t> seenPoolKeys;
        for (const auto& b : parCompiled) {
            Require(seenPoolKeys.insert(b.Key).second, "parallel pool produced duplicate key");
        }
        std::vector<Sm3dlNativeGame::CompiledShaderBlob> recoveredPool;
        const size_t recCount =
            Sm3dlNativeGame::LoadPartialPrecompileLog(parPartPath, recoveredPool);
        Require(recCount == 200U && recoveredPool.size() == 200U,
                "parallel pool partial log must recover all 200 batched entries");

        // Cancellation test: cancel mid-run from compiler callback and ensure clean stop + saved prefix.
        const std::filesystem::path cancelPartPath = tmpDir / "parallel_cancel.part";
        std::filesystem::remove(cancelPartPath, ec);
        std::vector<Sm3dlNativeGame::CompiledShaderBlob> cancelCompiled;
        std::atomic<bool> cancelFlag{false};
        std::atomic<size_t> cancelCount{0U};
        const auto cancelRes = Sm3dlNativeGame::ExecuteParallelPrecompileWorkPool(
            poolPtrs, nullptr, Sm3dlNativeGame::PrecompileBootBudget{false, 0.0, 0U},
            3U, cancelPartPath, cancelCompiled,
            [&](Fast::Deko3d::ShaderStage, std::string_view, std::vector<uint8_t>& outDksh) {
                const size_t n = cancelCount.fetch_add(1U, std::memory_order_relaxed) + 1U;
                if (n >= 15U) {
                    cancelFlag.store(true, std::memory_order_release);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                outDksh = MakeSyntheticDksh(1024U, 0x42U);
                return true;
            },
            &cancelFlag, 8U);
        Require(cancelRes.Cancelled, "parallel pool must report cancellation");
        Require(cancelRes.CompiledOk < 200U && cancelRes.CompiledOk >= 15U,
                "parallel pool cancellation must stop promptly after cancel flag");
        std::vector<Sm3dlNativeGame::CompiledShaderBlob> cancelRecovered;
        const size_t cancelRec =
            Sm3dlNativeGame::LoadPartialPrecompileLog(cancelPartPath, cancelRecovered);
        Require(cancelRec == cancelRes.CompiledOk,
                "parallel pool cancellation must flush all completed shaders to partial log");
    }

    // Wave 30B: extra_fragment_states.txt stamp fingerprinting & code-patch base code.bin invariance.
    {
        const std::filesystem::path missingExtra = tmpDir / "no_such_extra_fragment_states.txt";
        const std::filesystem::path emptyExtra = tmpDir / "empty_extra_fragment_states.txt";
        const std::filesystem::path extraA = tmpDir / "extra_a.txt";
        const std::filesystem::path extraB = tmpDir / "extra_b.txt";
        {
            std::ofstream f(emptyExtra, std::ios::binary | std::ios::trunc);
        }
        {
            std::ofstream f(extraA, std::ios::binary | std::ios::trunc);
            f << "080=1 0e0=5 explicit_depth=1\n";
        }
        {
            std::ofstream f(extraB, std::ios::binary | std::ios::trunc);
            f << "080=3 0e0=5 explicit_depth=1\n";
        }
        Require(Sm3dlNativeGame::ComputeExtraFragmentStatesFingerprintFromBytes("") == 0ULL &&
                    Sm3dlNativeGame::ComputeExtraFragmentStatesFingerprint(missingExtra) == 0ULL &&
                    Sm3dlNativeGame::ComputeExtraFragmentStatesFingerprint(emptyExtra) == 0ULL,
                "Wave 30B: absent or empty extra_fragment_states.txt must fingerprint to 0");
        const uint64_t fpA = Sm3dlNativeGame::ComputeExtraFragmentStatesFingerprint(extraA);
        const uint64_t fpA2 = Sm3dlNativeGame::ComputeExtraFragmentStatesFingerprint(extraA);
        const uint64_t fpB = Sm3dlNativeGame::ComputeExtraFragmentStatesFingerprint(extraB);
        Require(fpA != 0ULL && fpA == fpA2 && fpB != 0ULL && fpA != fpB,
                "Wave 30B: non-empty extra_fragment_states.txt must produce deterministic distinct fingerprints");

        const std::string baseStamp =
            Sm3dlNativeGame::BuildShaderPrecompileStamp("abc123", true, 300U, 100U, 13U);
        const std::string zeroExtraStamp =
            Sm3dlNativeGame::BuildShaderPrecompileStamp("abc123", true, 300U, 100U, 13U, 0ULL);
        const std::string stampA =
            Sm3dlNativeGame::BuildShaderPrecompileStamp("abc123", true, 300U, 100U, 13U, fpA);
        const std::string stampB =
            Sm3dlNativeGame::BuildShaderPrecompileStamp("abc123", true, 300U, 100U, 13U, fpB);
        Require(baseStamp == zeroExtraStamp && baseStamp.find("extra=") == std::string::npos,
                "Wave 30B: zero extra fingerprint must keep precompile stamp byte-identical");
        Require(stampA != baseStamp && stampA != stampB &&
                    stampA.find(" extra=") != std::string::npos,
                "Wave 30B: non-zero extra fingerprint must append extra=<hex> and vary with content");
        Require(Sm3dlNativeGame::ShaderPrecompileStampMatchesCompiler(stampA, "abc123", true),
                "Wave 30B: stamps with extra= must still match compiler for incremental pack reuse");
        // Normal boot (requireExactExtraStates=false, default): legacy stamps without
        // extra=, differing extra= fingerprints, and absent extra_fragment_states.txt
        // must all stay compatible across recipes 2..13 so updates never force a
        // blocking shader rebuild.
        Require(Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(stampA, "abc123", true, 300U, 100U, 2U, 13U, fpA) &&
                    Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(stampA, "abc123", true, 300U, 100U, 2U, 13U, fpB) &&
                    Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(stampA, "abc123", true, 300U, 100U, 2U, 13U, 0ULL) &&
                    Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(baseStamp, "abc123", true, 300U, 100U, 2U, 13U, fpA) &&
                    Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(baseStamp, "abc123", true, 300U, 100U, 2U, 13U, 0ULL),
                "Wave H1: normal boot compatibility must ignore optional extra= suffix differences");
        for (uint32_t r = 2U; r <= 13U; ++r) {
            const std::string legacyR =
                Sm3dlNativeGame::BuildShaderPrecompileStamp("abc123", true, 300U, 100U, r, 0ULL);
            const std::string extraR =
                Sm3dlNativeGame::BuildShaderPrecompileStamp("abc123", true, 300U, 100U, r, fpA);
            Require(Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(legacyR, "abc123", true, 300U, 100U, 2U, 13U, fpB) &&
                        Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(extraR, "abc123", true, 300U, 100U, 2U, 13U, fpB),
                    "Wave H1: recipes 2..13 must stay compatible regardless of extra= state");
        }
        const std::string stampR1 =
            Sm3dlNativeGame::BuildShaderPrecompileStamp("abc123", true, 300U, 100U, 1U, fpA);
        const std::string stampR14 =
            Sm3dlNativeGame::BuildShaderPrecompileStamp("abc123", true, 300U, 100U, 14U, fpA);
        Require(!Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(stampR1, "abc123", true, 300U, 100U, 2U, 13U, fpA) &&
                    !Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(stampR14, "abc123", true, 300U, 100U, 2U, 13U, fpA),
                "Wave H1: out-of-range recipes (<2 or >13) must remain incompatible");

        // Strict offline mode (requireExactExtraStates=true) still enforces exact extra=.
        Require(Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(stampA, "abc123", true, 300U, 100U, 2U, 13U, fpA, true) &&
                    !Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(stampA, "abc123", true, 300U, 100U, 2U, 13U, fpB, true) &&
                    !Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(stampA, "abc123", true, 300U, 100U, 2U, 13U, 0ULL, true) &&
                    !Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(baseStamp, "abc123", true, 300U, 100U, 2U, 13U, fpA, true) &&
                    Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(baseStamp, "abc123", true, 300U, 100U, 2U, 13U, 0ULL, true),
                "Wave H1: requireExactExtraStates=true must enforce exact extra fingerprint match");

        // Explicit user-triggered Rebuild Shader Cache (forceFastV8Upgrade=true)
        // must still reject pre-latest recipes while accepting latest recipe.
        const uint32_t forcedMin = Sm3dlNativeGame::EffectiveMinCompatibleShaderRecipeVersion(
            2U, /*fastMath=*/true, /*forceFastV8Upgrade=*/true);
        const std::string stampR12 =
            Sm3dlNativeGame::BuildShaderPrecompileStamp("abc123", true, 300U, 100U, 12U, fpA);
        Require(forcedMin == Sm3dlNativeGame::kSwitchShaderPrecompileRecipeVersion &&
                    !Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(stampR12, "abc123", true, 300U, 100U, forcedMin, 13U, fpA) &&
                    Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(stampA, "abc123", true, 300U, 100U, forcedMin, 13U, fpA),
                "Wave H1: forceFastV8Upgrade=true must still require latest recipe");

        // Mismatched core fields or malformed/garbage trailing suffixes must always be rejected.
        const std::string baseNoNl = baseStamp.substr(0U, baseStamp.size() - 1U);
        Require(!Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(stampA, "other9", true, 300U, 100U, 2U, 13U, fpA) &&
                    !Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(stampA, "abc123", false, 300U, 100U, 2U, 13U, fpA) &&
                    !Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(stampA, "abc123", true, 301U, 100U, 2U, 13U, fpA) &&
                    !Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(stampA, "abc123", true, 300U, 101U, 2U, 13U, fpA) &&
                    !Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(baseNoNl + " extra=0123456789abcdef garbage\n", "abc123", true, 300U, 100U, 2U, 13U, fpA) &&
                    !Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(baseNoNl + " extra=0123456789abcde\n", "abc123", true, 300U, 100U, 2U, 13U, fpA) &&
                    !Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(baseNoNl + " extra=0123456789abcdef0\n", "abc123", true, 300U, 100U, 2U, 13U, fpA) &&
                    !Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(baseNoNl + " extra=0123456789abcdeg\n", "abc123", true, 300U, 100U, 2U, 13U, fpA) &&
                    !Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(baseNoNl + " extra=0123456789abcdef", "abc123", true, 300U, 100U, 2U, 13U, fpA) &&
                    !Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(baseNoNl + " other=0123456789abcdef\n", "abc123", true, 300U, 100U, 2U, 13U, fpA) &&
                    !Sm3dlNativeGame::ShaderPrecompileStampIsCompatible(baseNoNl + " trailing\n", "abc123", true, 300U, 100U, 2U, 13U, fpA),
                "Wave H1: mismatched uam/fast/romfs/code or malformed/garbage extra= suffix must be rejected");

        // Code-patch shader precompile stamp invariance: ResolveShaderPrecompileCodeBinPath
        // always resolves vanilla baseGameDir/code.bin even when manifestDir is patches/code_patch.
        const std::filesystem::path baseGameDir = tmpDir / "game_base";
        const std::filesystem::path patchDir = baseGameDir / "patches" / "code_patch";
        std::filesystem::create_directories(patchDir, ec);
        {
            std::ofstream f(baseGameDir / "code.bin", std::ios::binary | std::ios::trunc);
            f << "vanilla_code_bin";
        }
        {
            std::ofstream f(patchDir / "code.bin", std::ios::binary | std::ios::trunc);
            f << "patched_code_bin_with_different_size";
        }
        const auto resolvedVanilla =
            Sm3dlNativeGame::ResolveShaderPrecompileCodeBinPath(baseGameDir, baseGameDir);
        const auto resolvedPatched =
            Sm3dlNativeGame::ResolveShaderPrecompileCodeBinPath(baseGameDir, patchDir);
        Require(resolvedVanilla == baseGameDir / "code.bin" && resolvedPatched == baseGameDir / "code.bin",
                "Wave 30B: shader precompile code.bin must resolve vanilla baseGameDir/code.bin across code-patch toggles");
        const std::filesystem::path missingBaseDir = tmpDir / "game_no_base_code";
        std::filesystem::create_directories(missingBaseDir, ec);
        Require(Sm3dlNativeGame::ResolveShaderPrecompileCodeBinPath(missingBaseDir, patchDir) ==
                    patchDir / "code.bin",
                "Wave 30B: ResolveShaderPrecompileCodeBinPath must fall back to manifestDir/code.bin if base is absent");
    }

    // Wave 31A: ExtractStaticSm3dlShadersWithOptions must produce identical
    // StateKeys / translated job keys and GLSL regardless of PicaDepthBiasFoldMode 0 vs 1.
    {
        const std::filesystem::path foldInvDir = tmpDir / "depth_bias_fold_inv";
        std::filesystem::create_directories(foldInvDir, ec);
        const std::filesystem::path extraStatesFile = tmpDir / "depth_bias_fold_inv_extra.txt";
        {
            std::ofstream f(extraStatesFile, std::ios::binary | std::ios::trunc);
            f << "080=1 0c0=1 0c2=0\n"
              << "080=1 0e0=5 0c0=1 0c2=0 explicit_depth=1\n"
              << "080=3 104=61 0c0=1 0c2=0 depth_write=0\n";
        }
        const uint8_t prevMode = Fast::Renderer3ds::PicaDepthBiasFoldMode();
        std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> jobsMode0;
        std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> jobsMode1;
        Sm3dlNativeGame::StaticPrecompileExtractOptions opts{};
        opts.FastMathDialect = Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV11;
        opts.ExtraFragmentStatesPath = extraStatesFile;
        opts.SingleThreaded = true;
        std::string extractErr;
        Fast::Renderer3ds::SetPicaDepthBiasFoldMode(0U);
        const bool ok0 = Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
            foldInvDir, {}, jobsMode0, opts, nullptr, &extractErr);
        Fast::Renderer3ds::SetPicaDepthBiasFoldMode(1U);
        const bool ok1 = Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
            foldInvDir, {}, jobsMode1, opts, nullptr, &extractErr);
        Fast::Renderer3ds::SetPicaDepthBiasFoldMode(prevMode);
        Require(ok0 && ok1 && !jobsMode0.empty() && jobsMode0.size() == jobsMode1.size(),
                "Wave 31A: ExtractStaticSm3dlShadersWithOptions must succeed with identical job counts across fold mode 0 vs 1");
        for (size_t i = 0U; i < jobsMode0.size(); ++i) {
            Require(jobsMode0[i].Stage == jobsMode1[i].Stage &&
                        jobsMode0[i].Key == jobsMode1[i].Key &&
                        jobsMode0[i].Glsl == jobsMode1[i].Glsl,
                    "Wave 31A: ExtractStaticSm3dlShadersWithOptions must emit identical shader keys and GLSL across fold mode 0 vs 1");
        }
    }

    // Phase 54A: --extra-vertex-bool-masks parser + zero-diff omission + canonicalized deduped extraction.
    {
        // 1. ParseExtraVertexBoolMasksText unit checks.
        Sm3dlNativeGame::ExtraVertexBoolMaskSet parsed;
        std::string parseErr;
        Require(Sm3dlNativeGame::ParseExtraVertexBoolMasksText(
                    "# comment line\n"
                    "; another comment\n"
                    "\n"
                    "mask=0x0442\n"
                    "0x0001 # inline comment\n"
                    "mask=0x0442\n"
                    "state=0123456789abcdef mask=0x0003\n"
                    "state=0xfeedface00000001 mask=0x00ff\n",
                    parsed, &parseErr),
                ("Phase 54A: ParseExtraVertexBoolMasksText failed: " + parseErr).c_str());
        Require(parsed.GlobalMasks.size() == 2U &&
                    parsed.GlobalMasks[0] == 0x0442U &&
                    parsed.GlobalMasks[1] == 0x0001U,
                "Phase 54A: global masks must parse and deduplicate cleanly");
        Require(parsed.PerStateMasks.size() == 2U &&
                    parsed.PerStateMasks[0].StateKey == 0x0123456789abcdefULL &&
                    parsed.PerStateMasks[0].RawMask == 0x0003U &&
                    parsed.PerStateMasks[1].StateKey == 0xfeedface00000001ULL &&
                    parsed.PerStateMasks[1].RawMask == 0x00ffU,
                "Phase 54A: per-state masks must parse 64-bit hex state keys cleanly");
        Sm3dlNativeGame::ExtraVertexBoolMaskSet badParsed;
        Require(!Sm3dlNativeGame::ParseExtraVertexBoolMasksText("mask=0x10000\n", badParsed, &parseErr),
                "Phase 54A: out-of-range 17-bit bool mask must fail parsing");
        Require(!Sm3dlNativeGame::ParseExtraVertexBoolMasksText("state=0x0 mask=0x1\n", badParsed, &parseErr),
                "Phase 54A: zero state key must fail parsing");

        // 2. Build a synthetic DVLB inside a minimal code.bin with nested IFU b0 { IFU b1 { ... } }
        //    so bool specialization emits distinct GLSL and canonicalization collapses mask 0x0002 -> 0x0000.
        auto makeFlow = [](uint32_t op, uint32_t dest, uint32_t num, uint32_t boolId) noexcept -> uint32_t {
            return (op << 26U) | ((boolId & 0xFU) << 22U) | ((dest & 0xFFFU) << 10U) | (num & 0xFFU);
        };
        auto putLe32 = [](std::vector<uint8_t>& buf, size_t off, uint32_t v) {
            buf[off + 0U] = static_cast<uint8_t>(v & 0xFFU);
            buf[off + 1U] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
            buf[off + 2U] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
            buf[off + 3U] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
        };
        auto putLe16 = [](std::vector<uint8_t>& buf, size_t off, uint16_t v) {
            buf[off + 0U] = static_cast<uint8_t>(v & 0xFFU);
            buf[off + 1U] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
        };
        // Program:
        // 0: MOV o0, v0 (desc 0)
        // 1: IFU b0 (else=5, num=0)
        // 2:   ADD o0, c0, v0 (desc 0)
        // 3:   IFU b1 (else=5, num=0)
        // 4:     ADD o1, c1, v0 (desc 0)
        // 5: END
        const std::array<uint32_t, 6> codeWords{
            (0x13U << 26U), // MOV o0, v0
            makeFlow(0x27U, 5U, 0U, 0U), // IFU b0 -> else 5
            (0x00U << 26U) | (0U << 21U) | (0x20U << 12U) | (0U << 7U), // ADD o0, c0, v0
            makeFlow(0x27U, 5U, 0U, 1U), // IFU b1 -> else 5
            (0x00U << 26U) | (1U << 21U) | (0x21U << 12U) | (0U << 7U), // ADD o1, c1, v0
            (0x22U << 26U), // END
        };
        // Construct minimal valid DVLB + DVLP + DVLE (1 program, 2 outputs: pos + color),
        // matching the exact PICA DVLB binary layout (8+4*N DVLB header, 28-byte DVLP header).
        const uint32_t dvlpOff = 12U;
        const uint32_t dvlpCodeOff = 28U;
        const uint32_t dvlpSwizOff = dvlpCodeOff + static_cast<uint32_t>(codeWords.size() * 4U);
        const uint32_t dvlpSize = dvlpSwizOff + 8U; // 1 swizzle entry (8 bytes: opdesc + mask)
        const uint32_t dvleOff = dvlpOff + dvlpSize;
        const uint32_t outTblOff = 0x40U; // relative to DVLE
        const uint32_t dvleSize = outTblOff + 2U * 8U;
        std::vector<uint8_t> dvlb(dvleOff + dvleSize, 0U);
        std::memcpy(dvlb.data(), "DVLB", 4U);
        putLe32(dvlb, 4U, 1U); // 1 DVLE
        putLe32(dvlb, 8U, dvleOff);
        // DVLP header at dvlpOff (28 bytes)
        std::memcpy(dvlb.data() + dvlpOff, "DVLP", 4U);
        putLe32(dvlb, dvlpOff + 8U, dvlpCodeOff);
        putLe32(dvlb, dvlpOff + 12U, static_cast<uint32_t>(codeWords.size()));
        putLe32(dvlb, dvlpOff + 16U, dvlpSwizOff);
        putLe32(dvlb, dvlpOff + 20U, 1U); // 1 swizzle desc
        for (size_t i = 0U; i < codeWords.size(); ++i) {
            putLe32(dvlb, dvlpOff + dvlpCodeOff + i * 4U, codeWords[i]);
        }
        // Identity xyzw swizzle for src1 and src2 (0x1B = (0<<6)|(1<<4)|(2<<2)|3), dest_mask=0xF.
        const uint32_t idSwiz = 0x0FU | (0x1BU << 5U) | (0x1BU << 14U);
        putLe32(dvlb, dvlpOff + dvlpSwizOff, idSwiz);
        putLe32(dvlb, dvlpOff + dvlpSwizOff + 4U, 0x0FU);
        // DVLE header at dvleOff
        std::memcpy(dvlb.data() + dvleOff, "DVLE", 4U);
        putLe32(dvlb, dvleOff + 8U, 0U); // main_offset = 0
        putLe32(dvlb, dvleOff + 12U, static_cast<uint32_t>(codeWords.size()));
        putLe16(dvlb, dvleOff + 16U, 0x01U); // inMask = v0
        putLe16(dvlb, dvleOff + 18U, 0x03U); // outMask = o0|o1
        putLe32(dvlb, dvleOff + 40U, outTblOff);
        putLe32(dvlb, dvleOff + 44U, 2U); // 2 outputs
        // Output 0: Position (type 0), reg 0, mask 0xF
        putLe16(dvlb, dvleOff + outTblOff + 0U, 0U);
        putLe16(dvlb, dvleOff + outTblOff + 2U, 0U);
        putLe16(dvlb, dvleOff + outTblOff + 4U, 0x0FU);
        // Output 1: Color (type 2), reg 1, mask 0xF
        putLe16(dvlb, dvleOff + outTblOff + 8U, 2U);
        putLe16(dvlb, dvleOff + outTblOff + 10U, 1U);
        putLe16(dvlb, dvleOff + outTblOff + 12U, 0x0FU);

        const std::filesystem::path maskRomDir = tmpDir / "bool_mask_romfs";
        std::filesystem::create_directories(maskRomDir, ec);
        const std::filesystem::path maskCodePath = tmpDir / "bool_mask_code.bin";
        {
            std::ofstream f(maskCodePath, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(dvlb.data()), static_cast<std::streamsize>(dvlb.size()));
        }
        const std::filesystem::path maskFilePath = tmpDir / "extra_vertex_bool_masks.txt";
        {
            std::ofstream f(maskFilePath, std::ios::binary | std::ios::trunc);
            f << "# 0x0002 canonicalizes to 0x0000 since b1 is inside IFU b0\n";
            f << "mask=0x0000\n";
            f << "mask=0x0002\n";
            f << "mask=0x0003\n";
        }

        Sm3dlNativeGame::StaticPrecompileExtractOptions baseOpts{};
        baseOpts.FastMathDialect = Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV11;
        baseOpts.SingleThreaded = true;
        std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> baseJobs;
        Sm3dlNativeGame::StaticPrecompileExtractionStats baseStats{};
        std::string maskErr;
        Require(Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
                    maskRomDir, maskCodePath, baseJobs, baseOpts, &baseStats, &maskErr),
                ("Phase 54A baseline extract failed: " + maskErr).c_str());
        Require(baseStats.UniqueVertexJobs >= 2U && baseStats.ExtraVertexBoolMasksSeeded == 0U,
                "Phase 54A: omitted --extra-vertex-bool-masks must emit zero extra bool-spec jobs");

        Sm3dlNativeGame::StaticPrecompileExtractOptions maskedOpts = baseOpts;
        maskedOpts.ExtraVertexBoolMasksPath = maskFilePath;
        std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> maskedJobs;
        Sm3dlNativeGame::StaticPrecompileExtractionStats maskedStats{};
        Require(Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
                    maskRomDir, maskCodePath, maskedJobs, maskedOpts, &maskedStats, &maskErr),
                ("Phase 54A masked extract failed: " + maskErr).c_str());
        Require(maskedStats.ExtraVertexBoolMasksSeeded == 2U,
                "Phase 54A: mask 0x0002 must canonicalize/dedup with 0x0000 leaving exactly 2 canonical masks (0x0000 and 0x0003)");
        Require(maskedStats.UniqueVertexJobs > baseStats.UniqueVertexJobs,
                "Phase 54A: --extra-vertex-bool-masks must emit additional specialized vertex jobs");

        // Phase 54B: opt-in FastVertexMul + SlicePositionOnly preserve 100% of default
        // baseline vertex keys while adding paired invariant-Position + fast-mul variants.
        Sm3dlNativeGame::StaticPrecompileExtractOptions opt54B = baseOpts;
        opt54B.FastVertexMul = true;
        opt54B.SlicePositionOnly = true;
        std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> opt54BJobs;
        Sm3dlNativeGame::StaticPrecompileExtractionStats opt54BStats{};
        Require(Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
                    maskRomDir, maskCodePath, opt54BJobs, opt54B, &opt54BStats, &maskErr),
                ("Phase 54B opt-in extract failed: " + maskErr).c_str());
        std::unordered_set<uint64_t> opt54BKeys;
        bool sawInvariantFull = false;
        bool sawInvariantPos = false;
        for (const auto& j : opt54BJobs) {
            if (j.Stage != Fast::Deko3d::ShaderStage::Vertex) continue;
            opt54BKeys.insert(j.Key);
            if (j.Glsl.find("invariant gl_Position;") != std::string::npos) {
                if (j.Glsl.find("pica_color") != std::string::npos ||
                    j.Glsl.find("pica_texcoord") != std::string::npos ||
                    j.Glsl.find("pica_output0") != std::string::npos) {
                    sawInvariantFull = true;
                }
                if (j.Glsl.find("PositionOnly") != std::string::npos ||
                    j.Glsl.find("pica_color") == std::string::npos) {
                    sawInvariantPos = true;
                }
            }
        }
        for (const auto& j : baseJobs) {
            if (j.Stage != Fast::Deko3d::ShaderStage::Vertex) continue;
            Require(opt54BKeys.count(j.Key) == 1U,
                    "Phase 54B: opt-in FastVertexMul+SlicePositionOnly must preserve every generic fallback key");
        }
        Require(opt54BStats.UniqueVertexJobs > baseStats.UniqueVertexJobs &&
                    sawInvariantFull && sawInvariantPos,
                "Phase 54B: opt-in FastVertexMul+SlicePositionOnly must emit paired invariant gl_Position jobs");

        // On-console precompile option wiring: matches offline shader pack flags
        // (extra_fragment_states.txt, extra_vertex_bool_masks.txt, title hooks,
        // and config/vs_fast_mul / config/vs_pos_slice overrides) in both
        // foreground PopulateOnConsolePrecompileExtractOptions and BackgroundShaderPackUpgrader.
        {
            const std::filesystem::path fakeCacheDir = tmpDir / "on_console_cache";
            Sm3dlNativeGame::StaticPrecompileExtractOptions opts{};
            Sm3dlNativeGame::SwitchOnConsolePrecompilePolicy defaultPolicy{};
            Sm3dlNativeGame::PopulateOnConsolePrecompileExtractOptions(
                fakeCacheDir, false, false, defaultPolicy, opts);
            Require(opts.ExtraFragmentStatesPath.empty() &&
                        opts.ExtraVertexBoolMasksPath.empty() &&
                        !opts.FastVertexMul && !opts.SlicePositionOnly,
                    "On-console policy default must leave extra paths empty and Phase 54B vertex opts off");

            Sm3dlNativeGame::SwitchOnConsolePrecompilePolicy optInPolicy{};
            optInPolicy.EnableFastVertexMul = true;
            optInPolicy.EnablePositionOnlyVertexSlicing = true;
            Sm3dlNativeGame::PopulateOnConsolePrecompileExtractOptions(
                fakeCacheDir, true, true, optInPolicy, opts);
            Require(opts.ExtraFragmentStatesPath == fakeCacheDir / "extra_fragment_states.txt" &&
                        opts.ExtraVertexBoolMasksPath == fakeCacheDir / "extra_vertex_bool_masks.txt" &&
                        opts.FastVertexMul && opts.SlicePositionOnly,
                    "On-console policy must wire extra_fragment_states, extra_vertex_bool_masks, and title hooks");

            Sm3dlNativeGame::SwitchOnConsolePrecompilePolicy overridePolicy = optInPolicy;
            overridePolicy.FastVertexMulConfigOverride = 0;
            overridePolicy.PositionOnlySliceConfigOverride = 0;
            Sm3dlNativeGame::PopulateOnConsolePrecompileExtractOptions(
                fakeCacheDir, false, true, overridePolicy, opts);
            Require(opts.ExtraFragmentStatesPath.empty() &&
                        opts.ExtraVertexBoolMasksPath == fakeCacheDir / "extra_vertex_bool_masks.txt" &&
                        !opts.FastVertexMul && !opts.SlicePositionOnly,
                    "On-console policy config=0 overrides must override title hooks cleanly");

            overridePolicy.EnableFastVertexMul = false;
            overridePolicy.EnablePositionOnlyVertexSlicing = false;
            overridePolicy.FastVertexMulConfigOverride = 1;
            overridePolicy.PositionOnlySliceConfigOverride = 1;
            Sm3dlNativeGame::PopulateOnConsolePrecompileExtractOptions(
                fakeCacheDir, false, false, overridePolicy, opts);
            Require(opts.FastVertexMul && opts.SlicePositionOnly,
                    "On-console policy config=1 overrides must enable Phase 54B vertex opts cleanly");

            // End-to-end BackgroundShaderPackUpgrader parity: verify it propagates
            // ExtraVertexBoolMasksPath + FastVertexMul + SlicePositionOnly to extraction.
            const std::filesystem::path bgParityDir = tmpDir / "bg_parity_cache";
            std::filesystem::create_directories(bgParityDir, ec);
            {
                std::vector<Sm3dlNativeGame::CompiledShaderBlob> seed{
                    {Fast::Deko3d::ShaderStage::Fragment, 0x54B00001ULL, MakeSyntheticDksh(0U, 0x11U)},
                };
                size_t wrote = 0U;
                std::string packErr;
                Require(Sm3dlNativeGame::WriteDeko3dShaderPack(
                            bgParityDir / "deko3d-fast.pack", std::move(seed), &wrote, &packErr),
                        packErr.c_str());
                std::ofstream sf(bgParityDir / "precompile-fast.stamp", std::ios::binary | std::ios::trunc);
                sf << Sm3dlNativeGame::BuildShaderPrecompileStamp("test-uam-54b", true, 123U, 456U, 6U);
            }
            std::atomic<size_t> bgVertexJobsCompiled{0U};
            std::atomic<size_t> bgInvariantVertexJobs{0U};
            {
                Sm3dlNativeGame::BackgroundShaderPackUpgrader upgrader;
                Sm3dlNativeGame::BackgroundShaderUpgradeConfig cfg{};
                cfg.CacheDir = bgParityDir;
                cfg.RomfsPath = maskRomDir;
                cfg.CodeBinPath = maskCodePath;
                cfg.ExtraVertexBoolMasksPath = maskFilePath;
                cfg.FastVertexMul = true;
                cfg.SlicePositionOnly = true;
                cfg.UamIdentity = "test-uam-54b";
                cfg.RomfsSize = 123U;
                cfg.CodeSize = 456U;
                cfg.ExistingRecipeVersion = 6U;
                cfg.RespectLiveUamBusy = false;
                cfg.Pacing.BootGraceSeconds = 0.0;
                cfg.Pacing.MaxSteadyFrameMs = 20.0;
                cfg.Pacing.BusyBackoffMs = 1U;
                cfg.Pacing.InterCompilePauseMs = 0U;
                cfg.Pacing.ScanBatchPauseMs = 0U;
                cfg.Pacing.PackReadChunkPauseMs = 0U;
                cfg.Pacing.SteadyFramesRequired = 1U;
                cfg.CompileStage = [&](Fast::Deko3d::ShaderStage stage, std::string_view glsl,
                                       std::vector<uint8_t>& outDksh, bool& outBusy) -> bool {
                    outBusy = false;
                    if (stage == Fast::Deko3d::ShaderStage::Vertex) {
                        const size_t n = bgVertexJobsCompiled.fetch_add(1U, std::memory_order_relaxed) + 1U;
                        if (glsl.find("invariant gl_Position;") != std::string_view::npos) {
                            bgInvariantVertexJobs.fetch_add(1U, std::memory_order_relaxed);
                        }
                        outDksh = MakeSyntheticDksh(0U, static_cast<uint8_t>(0x30U + (n & 0x3FU)));
                    } else {
                        outDksh = MakeSyntheticDksh(0U, 0x22U);
                    }
                    return true;
                };
                Require(upgrader.Start(std::move(cfg)), "Phase 54B bg upgrader Start failed");
                for (int i = 0; i < 400 && !upgrader.IsDone(); ++i) {
                    upgrader.NotifyFrameTiming(16.0, false, false);
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                const auto bgStats = upgrader.SnapshotStats();
                upgrader.Shutdown();
                Require(bgStats.Completed && bgStats.SwappedToV8,
                        "Phase 54B bg upgrader must complete and swap cleanly");
                Require(bgVertexJobsCompiled.load() > opt54BStats.UniqueVertexJobs &&
                            bgInvariantVertexJobs.load() >= 2U,
                        "Phase 54B bg upgrader must compile extra_vertex_bool_masks + invariant FastVertexMul/SlicePositionOnly jobs");
            }
        }
    }

    // Wave H6B-1: Shader rebuild speedup guardrails, P1 ExtraEmitExplicitDepth,
    // lyt/mii e0=5 fog drop, buffered WriteDeko3dShaderPack, and coalesced AppendPartialPrecompileLog.
    {
        // 1. Recipe version must stay pinned at 13U (zero forced shader rebuilds).
        Require(Sm3dlNativeGame::kSwitchShaderPrecompileRecipeVersion == 13U,
                "Wave H6B-1: kSwitchShaderPrecompileRecipeVersion must remain 13U");

        // 2. Static lyt and mii buckets must NOT emit e0=5 3D fog variants.
        {
            const std::filesystem::path emptyRomDir = tmpDir / "h6b1_empty_romfs";
            std::filesystem::create_directories(emptyRomDir, ec);
            const std::filesystem::path stubCodePath = tmpDir / "h6b1_stub_code.bin";
            {
                std::ofstream cf(stubCodePath, std::ios::binary | std::ios::trunc);
                const uint8_t zeros[16]{};
                cf.write(reinterpret_cast<const char*>(zeros), sizeof(zeros));
            }
            std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> staticJobs;
            Sm3dlNativeGame::StaticPrecompileExtractOptions staticOpts{};
            staticOpts.FastMathDialect = Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV11;
            staticOpts.SingleThreaded = true;
            std::string staticErr;
            Require(Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
                        emptyRomDir, stubCodePath, staticJobs, staticOpts, nullptr, &staticErr),
                    ("Wave H6B-1 empty static extract failed: " + staticErr).c_str());
            size_t specializedFrags = 0U;
            for (const auto& j : staticJobs) {
                if (j.Stage != Fast::Deko3d::ShaderStage::Fragment || j.PriorityWeight >= 1000000U) {
                    continue;
                }
                ++specializedFrags;
                Require(j.Glsl.find("float fog_factor") == std::string::npos,
                        "Wave H6B-1: static lyt/mii buckets must not emit e0=5 3D fog variants");
                Require(j.Glsl.find("gl_FragDepth =") == std::string::npos,
                        "Wave H6B-1: pure static extraction without BCH/FLYT/CMB or extra states must not emit gl_FragDepth");
            }
            Require(specializedFrags > 0U, "Wave H6B-1: expected non-zero static lyt/mii fragment jobs");
        }

        // 3. P1 ExtraEmitExplicitDepth policy on pure CGFX + extra_fragment_states.txt:
        //    - Ordinary CGFX RomFS material buckets emit NO explicit gl_FragDepth.
        //    - An extra_fragment_states.txt entry with explicit_depth=0 colliding with a RomFS
        //      CGFX bucket (which defaults EmitExplicitDepth=true) must NOT emit gl_FragDepth.
        //    - Extra-seeded entries with omitted explicit_depth= (default true) or explicit_depth=1
        //      MUST emit explicit gl_FragDepth, while explicit_depth=0 must NOT.
        {
            auto writeU16At = [](std::vector<uint8_t>& buf, size_t off, uint16_t v) {
                std::memcpy(buf.data() + off, &v, sizeof(v));
            };
            auto writeU32At = [](std::vector<uint8_t>& buf, size_t off, uint32_t v) {
                std::memcpy(buf.data() + off, &v, sizeof(v));
            };
            auto writeRelPtr = [&](std::vector<uint8_t>& buf, size_t fieldOff, size_t targetOff) {
                const int32_t rel = static_cast<int32_t>(targetOff) - static_cast<int32_t>(fieldOff);
                std::memcpy(buf.data() + fieldOff, &rel, sizeof(rel));
            };

            const size_t dataOff = 0x14U;
            const size_t modelsDictOff = 0x40U;
            const size_t cmdlOff = 0x70U;
            const size_t matDictOff = 0x140U;
            const size_t mtobOff = 0x170U;
            const size_t fsOff = 0x400U;
            const size_t totalSize = fsOff + 0x100U;
            std::vector<uint8_t> cgfx(totalSize, 0U);

            std::memcpy(cgfx.data(), "CGFX", 4U);
            writeU16At(cgfx, 6U, static_cast<uint16_t>(dataOff));
            std::memcpy(cgfx.data() + dataOff, "DATA", 4U);
            writeU32At(cgfx, dataOff + 8U, 1U); // 1 model
            writeRelPtr(cgfx, dataOff + 0x0CU, modelsDictOff);

            std::memcpy(cgfx.data() + modelsDictOff, "DICT", 4U);
            writeU32At(cgfx, modelsDictOff + 8U, 1U);
            writeRelPtr(cgfx, modelsDictOff + 0x0CU + 0x10U + 0x0CU, cmdlOff);

            std::memcpy(cgfx.data() + cmdlOff + 4U, "CMDL", 4U);
            writeU32At(cgfx, cmdlOff + 0xBCU, 1U);
            writeRelPtr(cgfx, cmdlOff + 0xC0U, matDictOff);

            std::memcpy(cgfx.data() + matDictOff, "DICT", 4U);
            writeU32At(cgfx, matDictOff + 8U, 1U);
            writeRelPtr(cgfx, matDictOff + 0x0CU + 0x10U + 0x0CU, mtobOff);

            std::memcpy(cgfx.data() + mtobOff + 4U, "MTOB", 4U);
            writeU32At(cgfx, mtobOff + 0x274U, 1U); // tex0 mapper enabled
            writeRelPtr(cgfx, mtobOff + 0x288U, fsOff);

            const uint32_t stageBases[6] = {0x0C0U, 0x0C8U, 0x0D0U, 0x0D8U, 0x0F0U, 0x0F8U};
            for (size_t s = 0U; s < 6U; ++s) {
                const size_t at = fsOff + 0x2CU + s * 0x1CU;
                writeU32At(cgfx, at + 4U, s == 0U ? 0x00000030U : 0x0FFF0FFFU);
                writeU32At(cgfx, at + 8U, 0x804F0000U | stageBases[s]);
                writeU32At(cgfx, at + 12U, 0U);
                writeU32At(cgfx, at + 16U, s == 0U ? 0x00010001U : 0U);
                writeU32At(cgfx, at + 24U, 0U);
            }
            const size_t tail = fsOff + 0xD4U;
            writeU32At(cgfx, tail + 4U, 0x000F0104U);
            writeU32At(cgfx, tail + 12U, 0x000F00FDU);
            writeU32At(cgfx, tail + 20U, 0x000200E0U);
            writeU32At(cgfx, tail + 28U, 0x000201C3U);

            const std::filesystem::path cgfxRomDir = tmpDir / "h6b1_pure_cgfx_romfs";
            std::filesystem::create_directories(cgfxRomDir, ec);
            {
                std::ofstream out(cgfxRomDir / "stage.bcmdl", std::ios::binary | std::ios::trunc);
                out.write(reinterpret_cast<const char*>(cgfx.data()),
                          static_cast<std::streamsize>(cgfx.size()));
            }
            const std::filesystem::path cgfxExtraPath = tmpDir / "h6b1_cgfx_extra.txt";
            {
                // Line 1 collides with the RomFS CGFX material (080=1 0e0=0 0c0=30 0c2=10001) with explicit_depth=0.
                // Line 2 omits explicit_depth= (defaults to true) -> must emit explicit depth.
                // Line 3 explicitly sets explicit_depth=1 -> must emit explicit depth.
                // Line 4 explicitly sets explicit_depth=0 -> must NOT emit explicit depth.
                std::ofstream ef(cgfxExtraPath, std::ios::binary | std::ios::trunc);
                ef << "collide_no_depth 080=1 0e0=0 0c0=30 0c2=10001 explicit_depth=0\n"
                   << "default_explicit 080=1 0e0=0 0c0=3e 0c2=10001\n"
                   << "opt_in_explicit 080=3 0e0=0 0c0=43 0c2=10001 explicit_depth=1\n"
                   << "opt_out_explicit 080=3 0e0=0 0c0=4e 0c2=10001 explicit_depth=0\n";
            }

            Sm3dlNativeGame::StaticPrecompileExtractOptions cgfxOpts{};
            cgfxOpts.FastMathDialect = Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV11;
            cgfxOpts.ExtraFragmentStatesPath = cgfxExtraPath;
            cgfxOpts.SingleThreaded = true;
            std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> cgfxJobs;
            Sm3dlNativeGame::StaticPrecompileExtractionStats cgfxStats{};
            std::string cgfxErr;
            Require(Sm3dlNativeGame::ExtractStaticSm3dlShadersWithOptions(
                        cgfxRomDir, tmpDir / "h6b1_stub_code.bin", cgfxJobs, cgfxOpts, &cgfxStats, &cgfxErr),
                    ("Wave H6B-1 pure CGFX extract failed: " + cgfxErr).c_str());
            Require(cgfxStats.CgfxFilesScanned == 1U && cgfxStats.MaterialsScanned == 1U &&
                        cgfxStats.ExtraFragmentStatesSeeded == 4U,
                    "Wave H6B-1: expected 1 CGFX material and 4 seeded extra fragment states");

            auto makeExpectedExplicitKey = [&](uint32_t reg080, uint32_t reg0c0) -> uint64_t {
                auto pkt = std::make_unique<Sm3dlNativeGame::Sm3dlPicaDrawPacket>();
                pkt->Registers[0x080U] = reg080;
                pkt->Registers[0x0E0U] = 0U;
                pkt->Registers[0x0C0U] = reg0c0;
                pkt->Registers[0x0C2U] = 0x00010001U;
                for (uint16_t base : {uint16_t{0x0C8U}, uint16_t{0x0D0U}, uint16_t{0x0D8U},
                                      uint16_t{0x0F0U}, uint16_t{0x0F8U}}) {
                    pkt->Registers[base] = 0x0FFF0FFFU;
                }
                Sm3dlNativeGame::Sm3dlPicaDecodedDrawState st{};
                st.VertexInput.VertexCount = 3U;
                st.Framebuffer.Width = 240U;
                st.Framebuffer.Height = 400U;
                st.OutputMerger.ColorWriteMask = 0x0FU;
                st.OutputMerger.Depth.WriteEnabled = true;
                st.Viewport.ZBuffering = true;
                st.Viewport.DepthRange = -1.0F;
                st.Viewport.NearPlane = 1.0F;
                for (unsigned u = 0U; u < 3U; ++u) {
                    st.Textures[u].Enabled = ((reg080 >> u) & 1U) != 0U;
                }
                Sm3dlNativeGame::Sm3dlPicaGeneratedFragmentShader gen;
                std::string gErr;
                std::string gl43;
                Require(Sm3dlNativeGame::GenerateSm3dlPicaFragmentShader(
                            *pkt, st, gen, &gErr,
                            Sm3dlNativeGame::Sm3dlPicaShaderBuildPurpose::OfflineSource,
                            Sm3dlNativeGame::Sm3dlPicaTevMode::Specialized,
                            Sm3dlNativeGame::Sm3dlPicaFastMathDialect::ForceFastV11),
                        ("Wave H6B-1 explicit shader gen failed: " + gErr).c_str());
                Require(Fast::Renderer3ds::TranslatePicaShaderToOpenGl43(gen.Source, gl43, &gErr),
                        "Wave H6B-1 TranslatePicaShaderToOpenGl43 failed");
                return Fast::Deko3d::ShaderTextKey(Fast::Deko3d::ShaderStage::Fragment, gl43);
            };

            const uint64_t keyCollideExplicit = makeExpectedExplicitKey(0x1U, 0x30U);
            const uint64_t keyDefaultExplicit = makeExpectedExplicitKey(0x1U, 0x3EU);
            const uint64_t keyOptInExplicit = makeExpectedExplicitKey(0x3U, 0x43U);
            const uint64_t keyOptOutExplicit = makeExpectedExplicitKey(0x3U, 0x4EU);

            std::unordered_set<uint64_t> explicitKeys;
            for (const auto& j : cgfxJobs) {
                if (j.Stage != Fast::Deko3d::ShaderStage::Fragment || j.PriorityWeight >= 1000000U) {
                    continue;
                }
                if (j.Glsl.find("gl_FragDepth =") != std::string::npos) {
                    explicitKeys.insert(j.Key);
                    Require(j.HotSeeded,
                            "Wave H6B-1: on pure CGFX titles, only extra-seeded buckets may emit explicit gl_FragDepth");
                }
            }
            Require(explicitKeys.count(keyDefaultExplicit) == 1U,
                    "Wave H6B-1: omitted explicit_depth= extra state must emit explicit gl_FragDepth");
            Require(explicitKeys.count(keyOptInExplicit) == 1U,
                    "Wave H6B-1: explicit_depth=1 extra state must emit explicit gl_FragDepth");
            Require(explicitKeys.count(keyCollideExplicit) == 0U,
                    "Wave H6B-1: colliding explicit_depth=0 extra state must NOT spuriously emit explicit gl_FragDepth");
            Require(explicitKeys.count(keyOptOutExplicit) == 0U,
                    "Wave H6B-1: explicit_depth=0 extra state must NOT emit explicit gl_FragDepth");
        }

        // 4. Buffered WriteDeko3dShaderPack + coalesced AppendPartialPrecompileLog:
        //    small (<256 KiB) and multi-MiB (>3 MiB) byte-identical round-trip + yield/cancel callbacks.
        {
            auto makeSizedDksh = [](size_t totalBytes, uint8_t tag) {
                std::vector<uint8_t> dksh(totalBytes, tag);
                const uint32_t codeSz = static_cast<uint32_t>(totalBytes - 64U);
                const uint32_t header[6] = {
                    Fast::Deko3d::kDkshMagic,
                    24U,
                    64U,
                    codeSz,
                    24U,
                    1U,
                };
                std::memcpy(dksh.data(), header, sizeof(header));
                const uint32_t scratch = 256U;
                std::memcpy(dksh.data() + 24U + 20U, &scratch, sizeof(scratch));
                for (size_t i = 64U; i < totalBytes; i += 97U) {
                    dksh[i] = static_cast<uint8_t>((tag + i) & 0xFFU);
                }
                return dksh;
            };

            // (a) Multi-MiB (>3.5 MiB) pack written without yield (2 MiB chunk path)
            //     AND with yield (256 KiB chunk path): both must be byte-identical!
            std::vector<Sm3dlNativeGame::CompiledShaderBlob> bigEntries;
            bigEntries.reserve(60U);
            for (size_t i = 0U; i < 60U; ++i) {
                const size_t blobSz = (i == 59U) ? (300U << 10) : (60U << 10); // includes >=256 KiB single blob
                bigEntries.push_back({
                    (i % 5U == 0U) ? Fast::Deko3d::ShaderStage::Vertex : Fast::Deko3d::ShaderStage::Fragment,
                    0xB1600000ULL + i,
                    makeSizedDksh(blobSz, static_cast<uint8_t>(0x20U + (i & 0x7FU))),
                });
            }
            const std::filesystem::path fastPackPath = tmpDir / "h6b1_big_fast.pack";
            const std::filesystem::path yieldPackPath = tmpDir / "h6b1_big_yield.pack";
            size_t fastWritten = 0U;
            size_t yieldWritten = 0U;
            std::string packErr;
            Require(Sm3dlNativeGame::WriteDeko3dShaderPack(fastPackPath, bigEntries, &fastWritten, &packErr),
                    ("Wave H6B-1 fast multi-MiB WriteDeko3dShaderPack failed: " + packErr).c_str());
            Require(fastWritten == bigEntries.size(), "Wave H6B-1 fast multi-MiB written count mismatch");

            size_t yieldCalls = 0U;
            Require(Sm3dlNativeGame::WriteDeko3dShaderPack(
                        yieldPackPath, bigEntries, &yieldWritten, &packErr,
                        [&]() -> bool {
                            ++yieldCalls;
                            return true;
                        }),
                    ("Wave H6B-1 yielded multi-MiB WriteDeko3dShaderPack failed: " + packErr).c_str());
            Require(yieldWritten == bigEntries.size() && yieldCalls >= 10U,
                    "Wave H6B-1 yielded multi-MiB pack must invoke yield callback across 256 KiB chunks");

            auto readAllBytes = [](const std::filesystem::path& p) {
                std::ifstream f(p, std::ios::binary | std::ios::ate);
                Require(static_cast<bool>(f), "Wave H6B-1 failed to open pack for verification");
                std::vector<uint8_t> out(static_cast<size_t>(f.tellg()));
                f.seekg(0);
                f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
                return out;
            };
            const std::vector<uint8_t> fastBytes = readAllBytes(fastPackPath);
            const std::vector<uint8_t> yieldBytes = readAllBytes(yieldPackPath);
            Require(fastBytes.size() > (3U << 20), "Wave H6B-1 multi-MiB pack fixture must exceed 3 MiB");
            Require(fastBytes == yieldBytes,
                    "Wave H6B-1 2 MiB buffered pack and 256 KiB yielded pack must be byte-identical");

            Fast::Deko3d::ShaderPackIndex bigIdx;
            Require(bigIdx.Parse(fastBytes, &packErr) && bigIdx.Count() == bigEntries.size(),
                    "Wave H6B-1 multi-MiB pack failed ShaderPackIndex::Parse");
            for (const auto& entry : bigEntries) {
                Fast::Deko3d::ShaderStage st = Fast::Deko3d::ShaderStage::Vertex;
                const auto found = bigIdx.Find(entry.Key, &st);
                Require(st == entry.Stage && found.size() == entry.Dksh.size() &&
                            std::memcmp(found.data(), entry.Dksh.data(), entry.Dksh.size()) == 0,
                        "Wave H6B-1 multi-MiB pack entry payload mismatch");
            }

            // (b) Cancel during yield callback must return false, set "cancelled", and delete .tmp.
            const std::filesystem::path cancelPackPath = tmpDir / "h6b1_cancel.pack";
            size_t cancelCalls = 0U;
            std::string cancelErr = "stale_error";
            Require(!Sm3dlNativeGame::WriteDeko3dShaderPack(
                        cancelPackPath, bigEntries, &yieldWritten, &cancelErr,
                        [&]() -> bool {
                            ++cancelCalls;
                            return cancelCalls < 3U;
                        }),
                    "Wave H6B-1 cancelled WriteDeko3dShaderPack must return false");
            Require(cancelErr == "cancelled" &&
                        !std::filesystem::exists(cancelPackPath, ec) &&
                        !std::filesystem::exists(cancelPackPath.string() + ".tmp", ec),
                    "Wave H6B-1 cancelled WriteDeko3dShaderPack must set error='cancelled' and clean up .tmp");

            // (c) Small (<256 KiB) pack with yield callback returning true and returning false.
            std::vector<Sm3dlNativeGame::CompiledShaderBlob> smallEntries = {
                {Fast::Deko3d::ShaderStage::Vertex, 0x51100001ULL, makeSizedDksh(512U, 0x41U)},
                {Fast::Deko3d::ShaderStage::Fragment, 0x51100002ULL, makeSizedDksh(1024U, 0x42U)},
            };
            const std::filesystem::path smallPackPath = tmpDir / "h6b1_small.pack";
            size_t smallYieldCalls = 0U;
            Require(Sm3dlNativeGame::WriteDeko3dShaderPack(
                        smallPackPath, smallEntries, &yieldWritten, &packErr,
                        [&]() -> bool {
                            ++smallYieldCalls;
                            return true;
                        }),
                    "Wave H6B-1 small yielded WriteDeko3dShaderPack failed");
            Require(yieldWritten == 2U && smallYieldCalls == 1U,
                    "Wave H6B-1 small pack must flush once");
            Fast::Deko3d::ShaderPackIndex smallIdx;
            Require(smallIdx.Parse(readAllBytes(smallPackPath), &packErr) && smallIdx.Count() == 2U,
                    "Wave H6B-1 small pack parse mismatch");

            // (d) Coalesced AppendPartialPrecompileLog: small batch + multi-MiB second batch round-trip.
            const std::filesystem::path coalescedPart = tmpDir / "h6b1_coalesced.part";
            Require(Sm3dlNativeGame::AppendPartialPrecompileLog(coalescedPart, smallEntries),
                    "Wave H6B-1 small coalesced AppendPartialPrecompileLog failed");
            Require(Sm3dlNativeGame::AppendPartialPrecompileLog(coalescedPart, bigEntries),
                    "Wave H6B-1 multi-MiB coalesced AppendPartialPrecompileLog failed");
            std::vector<Sm3dlNativeGame::CompiledShaderBlob> loadedPart;
            const size_t partCount = Sm3dlNativeGame::LoadPartialPrecompileLog(coalescedPart, loadedPart);
            Require(partCount == smallEntries.size() + bigEntries.size() && loadedPart.size() == partCount,
                    "Wave H6B-1 coalesced partial log round-trip count mismatch");
            for (size_t i = 0U; i < smallEntries.size(); ++i) {
                Require(loadedPart[i].Key == smallEntries[i].Key &&
                            loadedPart[i].Stage == smallEntries[i].Stage &&
                            loadedPart[i].Dksh == smallEntries[i].Dksh,
                        "Wave H6B-1 coalesced partial log small entry payload mismatch");
            }
            for (size_t i = 0U; i < bigEntries.size(); ++i) {
                const auto& got = loadedPart[smallEntries.size() + i];
                Require(got.Key == bigEntries[i].Key &&
                            got.Stage == bigEntries[i].Stage &&
                            got.Dksh == bigEntries[i].Dksh,
                        "Wave H6B-1 coalesced partial log big entry payload mismatch");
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
