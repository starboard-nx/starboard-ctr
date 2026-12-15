#include "sm3dl_switch_shader_precompile.h"

#include "fast/backends/gfx_deko3d_shader_pack.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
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
