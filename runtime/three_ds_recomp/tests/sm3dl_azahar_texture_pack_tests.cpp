#include "sm3dl/renderer/azahar_texture_pack.h"
#include "fast/backends/gfx_deko3d.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string_view>
#include <vector>

namespace {

class Sm3dlAzaharTexturePackTest : public testing::Test {
  protected:
    void SetUp() override {
        const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
        Root = std::filesystem::temp_directory_path() / ("sm3dl_azahar_texture_pack_" + std::to_string(suffix));
        std::filesystem::create_directories(Root);
    }

    void TearDown() override {
        std::error_code ignored;
        std::filesystem::remove_all(Root, ignored);
    }

    std::filesystem::path Root;
};

TEST(Sm3dlAzaharTexturePack, MatchesAzaharCityHashVectors) {
    using Sm3dl::Renderer::AzaharCityHash64;
    const auto bytes = [](std::string_view text) {
        return std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(text.data()), text.size());
    };
    EXPECT_EQ(AzaharCityHash64(bytes("")), 0x9AE16A3B2F90404FULL);
    EXPECT_EQ(AzaharCityHash64(bytes("a")), 0xB3454265B6DF75E3ULL);
    EXPECT_EQ(AzaharCityHash64(bytes("abc")), 0x24A5B3A074E7F369ULL);
    EXPECT_EQ(AzaharCityHash64(bytes("hello")), 0xB48BE5A931380CE8ULL);

    std::array<uint8_t, 256> sequence{};
    for (size_t index = 0; index < sequence.size(); ++index) {
        sequence[index] = static_cast<uint8_t>(index);
    }
    EXPECT_EQ(AzaharCityHash64(sequence), 0x0C693049D8C2C68DULL);
}

TEST(Sm3dlAzaharTexturePack, UsesExactDumpFilenameContract) {
    EXPECT_EQ(Sm3dl::Renderer::MakeAzaharTextureFilename(128U, 128U, 0x083287DDE382AE8FULL, 13U, 0U),
              "tex1_128x128_083287DDE382AE8F_13_mip0.png");
}

TEST(Sm3dlAzaharTexturePack, RepeatedWorkerStartupAndShutdownIsStable) {
    for (size_t iteration = 0; iteration < 256U; ++iteration) {
        Sm3dl::Renderer::AzaharTexturePackRuntime runtime;
    }
}

TEST(Sm3dlAzaharTexturePack, MatchesLegacyDetiledHash) {
    std::array<uint8_t, 256> native{};
    for (size_t index = 0; index < native.size(); ++index) {
        native[index] = static_cast<uint8_t>(index);
    }
    std::array<uint8_t, 256> rgba{};
    const Sm3dl::Renderer::AzaharTextureRequest request{ 8U, 8U, 0U, 0U, native, rgba };
    std::string error;
    EXPECT_EQ(Sm3dl::Renderer::ComputeAzaharTextureHash(request, false, &error), 0x34487FA49AF68E6BULL) << error;
}

TEST_F(Sm3dlAzaharTexturePackTest, DumpsAndLoadsModernAzaharPngWithoutOrientationLoss) {
    constexpr uint64_t titleId = 0x0004000000000042ULL;
    std::array<uint8_t, 256> native{};
    for (size_t index = 0; index < native.size(); ++index) {
        native[index] = static_cast<uint8_t>((index * 37U) & 0xFFU);
    }
    std::vector<uint8_t> rgba(8U * 8U * 4U);
    for (uint32_t y = 0; y < 8U; ++y) {
        for (uint32_t x = 0; x < 8U; ++x) {
            const size_t offset = (static_cast<size_t>(y) * 8U + x) * 4U;
            rgba[offset] = static_cast<uint8_t>(y * 31U);
            rgba[offset + 1U] = static_cast<uint8_t>(x * 29U);
            rgba[offset + 2U] = static_cast<uint8_t>(x + y);
            rgba[offset + 3U] = 255U;
        }
    }
    const Sm3dl::Renderer::AzaharTextureRequest request{ 8U, 8U, 0U, 0U, native, rgba };
    const uint64_t hash = Sm3dl::Renderer::AzaharCityHash64(native);
    const auto dumpDirectory = Root / "chosen_dump";

    Sm3dl::Renderer::AzaharTexturePackRuntime runtime;
    runtime.Configure({
        .DumpTextures = true,
        .LoadCustomTextures = false,
        .TitleId = titleId,
        .UserDirectory = Root,
        .DumpDirectory = dumpDirectory,
    });
    EXPECT_EQ(runtime.ResolveAndMaybeDump(request), nullptr);
    runtime.WaitForPendingDumps();

    const auto status = runtime.Snapshot();
    const auto filename = Sm3dl::Renderer::MakeAzaharTextureFilename(8U, 8U, hash, 0U, 0U);
    const auto dumped = status.DumpDirectory / filename;
    EXPECT_EQ(status.DumpDirectory, dumpDirectory);
    ASSERT_TRUE(std::filesystem::exists(dumped));
    ASSERT_TRUE(std::filesystem::exists(status.DumpDirectory / "pack.json"));
    EXPECT_EQ(status.DumpedTextures, 1U);

    const auto loadDirectory = Root / "chosen_load";
    std::filesystem::create_directories(loadDirectory);
    std::filesystem::copy_file(dumped, loadDirectory / filename);
    std::filesystem::copy_file(status.DumpDirectory / "pack.json", loadDirectory / "pack.json");

    runtime.Configure({
        .DumpTextures = false,
        .LoadCustomTextures = true,
        .TitleId = titleId,
        .UserDirectory = Root,
        .LoadDirectory = loadDirectory,
    });
    const auto replacement = runtime.ResolveAndMaybeDump(request);
    ASSERT_NE(replacement, nullptr);
    ASSERT_NE(replacement->Rgba8, nullptr);
    EXPECT_EQ(replacement->Width, 8U);
    EXPECT_EQ(replacement->Height, 8U);
    EXPECT_EQ(*replacement->Rgba8, rgba);
    EXPECT_EQ(replacement->SourcePath, loadDirectory / filename);
    EXPECT_EQ(runtime.Snapshot().LoadDirectory, loadDirectory);
    EXPECT_EQ(runtime.Snapshot().LoadedTextures, 1U);
}

TEST_F(Sm3dlAzaharTexturePackTest,
       QueuesReplacementDecodeWithoutBlockingTheCaller) {
    constexpr uint64_t titleId = 0x0004000000000044ULL;
    std::array<uint8_t, 256> native{};
    for (size_t index = 0; index < native.size(); ++index) {
        native[index] =
            static_cast<uint8_t>((index * 19U) & 0xFFU);
    }
    std::vector<uint8_t> rgba(8U * 8U * 4U);
    for (size_t index = 0; index < rgba.size(); index += 4U) {
        rgba[index] = static_cast<uint8_t>(index);
        rgba[index + 1U] = 91U;
        rgba[index + 2U] = 173U;
        rgba[index + 3U] = 255U;
    }
    const Sm3dl::Renderer::AzaharTextureRequest request{
        8U, 8U, 0U, 0U, native, rgba};
    const uint64_t hash =
        Sm3dl::Renderer::AzaharCityHash64(native);

    Sm3dl::Renderer::AzaharTexturePackRuntime runtime;
    runtime.Configure({
        .DumpTextures = true,
        .TitleId = titleId,
        .UserDirectory = Root,
    });
    (void)runtime.ResolveAndMaybeDump(request);
    runtime.WaitForPendingDumps();
    const auto dumped = runtime.Snapshot().DumpDirectory /
                        Sm3dl::Renderer::MakeAzaharTextureFilename(
                            8U, 8U, hash, 0U, 0U);

    const auto loadDirectory = Root / "async_load";
    std::filesystem::create_directories(loadDirectory);
    std::filesystem::copy_file(
        dumped, loadDirectory / dumped.filename());
    std::filesystem::copy_file(
        runtime.Snapshot().DumpDirectory / "pack.json",
        loadDirectory / "pack.json");
    runtime.Configure({
        .LoadCustomTextures = true,
        .TitleId = titleId,
        .UserDirectory = Root,
        .LoadDirectory = loadDirectory,
    });
    runtime.WaitForPendingLoads();

    const auto queued = runtime.ResolveOrQueue(request);
    EXPECT_EQ(
        queued.State,
        Sm3dl::Renderer::AzaharTextureResolveState::Pending);
    EXPECT_EQ(queued.NativeHash, hash);
    EXPECT_TRUE(queued.NativeHashAvailable);
    EXPECT_TRUE(queued.UseNewHash);
    EXPECT_EQ(queued.Replacement, nullptr);
    runtime.WaitForPendingLoads();

    const auto ready = runtime.PollQueued(hash);
    ASSERT_EQ(
        ready.State,
        Sm3dl::Renderer::AzaharTextureResolveState::Ready);
    ASSERT_NE(ready.Replacement, nullptr);
    ASSERT_NE(ready.Replacement->Rgba8, nullptr);
    EXPECT_EQ(*ready.Replacement->Rgba8, rgba);
    EXPECT_EQ(runtime.Snapshot().PendingLoads, 0U);
    EXPECT_EQ(runtime.Snapshot().FailedLoads, 0U);

    // Authoring still needs the native pack identity when replacement loading is off.
    runtime.Configure({
        .LoadCustomTextures = false,
        .TitleId = titleId,
        .UserDirectory = Root,
        .LoadDirectory = loadDirectory,
    });
    runtime.WaitForPendingLoads();
    const auto disabled = runtime.ResolveOrQueue(request);
    EXPECT_EQ(disabled.State, Sm3dl::Renderer::AzaharTextureResolveState::Disabled);
    ASSERT_TRUE(disabled.NativeHashAvailable);
    EXPECT_EQ(disabled.NativeHash, hash);
    EXPECT_TRUE(disabled.UseNewHash);
}

TEST_F(Sm3dlAzaharTexturePackTest, HonorsPackJsonFilenameMappingAndFlipSemantics) {
    constexpr uint64_t titleId = 0x0004000000000043ULL;
    std::array<uint8_t, 256> native{};
    for (size_t index = 0; index < native.size(); ++index) {
        native[index] = static_cast<uint8_t>((index * 13U) & 0xFFU);
    }
    std::vector<uint8_t> rgba(8U * 8U * 4U, 255U);
    for (uint32_t y = 0; y < 8U; ++y) {
        for (uint32_t x = 0; x < 8U; ++x) {
            rgba[(static_cast<size_t>(y) * 8U + x) * 4U] = static_cast<uint8_t>(y * 20U + x);
        }
    }
    const Sm3dl::Renderer::AzaharTextureRequest request{ 8U, 8U, 0U, 0U, native, rgba };
    const uint64_t hash = Sm3dl::Renderer::AzaharCityHash64(native);

    Sm3dl::Renderer::AzaharTexturePackRuntime runtime;
    runtime.Configure({
        .DumpTextures = true,
        .TitleId = titleId,
        .UserDirectory = Root,
    });
    (void)runtime.ResolveAndMaybeDump(request);
    runtime.WaitForPendingDumps();
    const auto dumpStatus = runtime.Snapshot();
    const auto dumped = dumpStatus.DumpDirectory / Sm3dl::Renderer::MakeAzaharTextureFilename(8U, 8U, hash, 0U, 0U);

    const auto loadDirectory = Root / "load" / "textures" / "0004000000000043";
    const auto customPath = loadDirectory / "nested" / "custom.png";
    std::filesystem::create_directories(customPath.parent_path());
    std::filesystem::copy_file(dumped, customPath);
    const nlohmann::json pack{
        { "options",
          {
              { "skip_mipmap", false },
              { "flip_png_files", false },
              { "use_new_hash", true },
          } },
        { "textures",
          { { [hash] {
                 std::ostringstream output;
                 output << std::uppercase << std::hex << std::setw(16) << std::setfill('0') << hash;
                 return output.str();
             }(),
              "nested/custom.png" } } },
    };
    {
        std::ofstream output(loadDirectory / "pack.json");
        output << pack.dump(2);
    }

    runtime.Configure({
        .LoadCustomTextures = true,
        .TitleId = titleId,
        .UserDirectory = Root,
    });
    const auto replacement = runtime.ResolveAndMaybeDump(request);
    ASSERT_NE(replacement, nullptr);
    ASSERT_NE(replacement->Rgba8, nullptr);
    for (uint32_t y = 0; y < 8U; ++y) {
        for (uint32_t x = 0; x < 8U; ++x) {
            const size_t actual = (static_cast<size_t>(y) * 8U + x) * 4U;
            const size_t expected = (static_cast<size_t>(7U - y) * 8U + x) * 4U;
            EXPECT_EQ((*replacement->Rgba8)[actual], rgba[expected]);
        }
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, MaterialReloadIsAtomicAndExplicitNullOverridesSuffixes) {
    using namespace Sm3dl::Renderer;
    AzaharTexturePackRuntime runtime;
    const auto dump = Root / "dump";
    runtime.Configure({.DumpTextures = true, .UserDirectory = Root, .DumpDirectory = dump});
    std::array<uint8_t, 256> native{};
    std::array<uint8_t, 256> pixels{};
    const auto makeImage = [&](uint8_t value) {
        native.fill(value);
        pixels.fill(value);
        (void)runtime.ResolveAndMaybeDump({8, 8, 0, 0, native, pixels});
        runtime.WaitForPendingDumps();
        return dump / MakeAzaharTextureFilename(8, 8, AzaharCityHash64(native), 0, 0);
    };
    const auto normal = makeImage(127U);
    const auto orm = makeImage(63U);
    const auto emission = makeImage(191U);
    const auto height = makeImage(223U);
    native.fill(19U);
    const auto hash = AzaharCityHash64(native);
    std::ostringstream formatted;
    formatted << std::uppercase << std::hex << std::setw(16) << std::setfill('0') << hash;
    const auto name = formatted.str();
    const auto pack = Root / "pack";
    const auto materials = pack / "materials";
    std::filesystem::create_directories(materials);
    std::filesystem::copy_file(dump / "pack.json", pack / "pack.json");
    std::filesystem::copy_file(normal, materials / (name + "_n.png"));
    std::filesystem::copy_file(orm, materials / (name + "_orm.png"));
    std::filesystem::copy_file(emission, materials / (name + "_e.png"));
    std::filesystem::copy_file(height, materials / (name + "_h.png"));
    runtime.Configure({.LoadCustomTextures = true, .UserDirectory = Root, .LoadDirectory = pack});
    runtime.WaitForPendingLoads();
    const auto generation = runtime.Generation();
    EXPECT_EQ(runtime.ResolveOrQueue({8, 8, 0, 0, native, pixels}).State, AzaharTextureResolveState::Missing);
    EXPECT_EQ(runtime.ResolveMaterialOrQueue(hash, generation).State, AzaharTextureResolveState::Pending);
    runtime.WaitForPendingLoads();
    const auto ready = runtime.ResolveMaterialOrQueue(hash, generation);
    ASSERT_EQ(ready.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(ready.Material, nullptr);
    for (const auto& texture : ready.Material->Textures) ASSERT_NE(texture, nullptr);
    EXPECT_EQ((*ready.Material->Textures[0]->Rgba8)[0], 127U);
    EXPECT_EQ((*ready.Material->Textures[1]->Rgba8)[0], 63U);
    EXPECT_EQ((*ready.Material->Textures[2]->Rgba8)[0], 191U);
    EXPECT_EQ((*ready.Material->Textures[3]->Rgba8)[0], 223U);
    EXPECT_EQ(ready.Material->Identity.NativeHash, hash);
    EXPECT_TRUE(ready.Material->Identity.UseNewHash);
    const auto jsonPath = materials / (name + ".material.json");
    nlohmann::json metadata{{"schema", "sm3dl.pbr-material"}, {"version", 1},
        {"orm", {{"texture", "missing.png"}}}};
    { std::ofstream output(jsonPath); output << metadata; }
    runtime.Reload();
    runtime.WaitForPendingLoads();
    const auto failed = runtime.ResolveMaterialOrQueue(hash, runtime.Generation());
    ASSERT_NE(failed.Material, nullptr);
    EXPECT_EQ(failed.Material->Generation, ready.Material->Generation);
    EXPECT_EQ(runtime.Snapshot().FailedMaterials, 1U);
    metadata["normal"] = nullptr;
    metadata["orm"] = {{"texture", nullptr}, {"metallicFactor", 0.75F}};
    metadata["height"] = nullptr;
    { std::ofstream output(jsonPath); output << metadata; }
    const auto colorPath = pack / MakeAzaharTextureFilename(8, 8, hash, 0, 0);
    std::filesystem::copy_file(emission, colorPath);
    runtime.Reload();
    runtime.WaitForPendingLoads();
    (void)runtime.ResolveMaterialOrQueue(hash, runtime.Generation());
    runtime.WaitForPendingLoads();
    const auto changed = runtime.ResolveMaterialOrQueue(hash, runtime.Generation());
    ASSERT_NE(changed.Material, nullptr);
    EXPECT_EQ(changed.Material->Textures[0], nullptr);
    EXPECT_EQ(changed.Material->Textures[1], nullptr);
    ASSERT_NE(changed.Material->Textures[2], nullptr);
    EXPECT_EQ(changed.Material->Textures[3], nullptr);
    ASSERT_NE(changed.Material->ColorReplacement, nullptr);
    EXPECT_EQ((*changed.Material->ColorReplacement->Rgba8)[0], 191U);
    EXPECT_EQ(changed.Material->Parameters.MetallicFactor, 0.75F);
    EXPECT_GT(changed.Material->Generation, ready.Material->Generation);
    EXPECT_EQ(runtime.ResolveMaterialOrQueue(hash, generation).State, AzaharTextureResolveState::Disabled);
    { std::ofstream brokenColor(colorPath, std::ios::binary | std::ios::trunc); brokenColor << "invalid PNG"; }
    runtime.Reload();
    runtime.WaitForPendingLoads();
    (void)runtime.ResolveMaterialOrQueue(hash, runtime.Generation());
    runtime.WaitForPendingLoads();
    const auto broken = runtime.ResolveMaterialOrQueue(hash, runtime.Generation());
    ASSERT_NE(broken.Material, nullptr);
    EXPECT_EQ(broken.Material->Generation, changed.Material->Generation);
    EXPECT_EQ((*broken.Material->ColorReplacement->Rgba8)[0], 191U);
    EXPECT_EQ(runtime.Snapshot().FailedMaterials, 1U);
}

TEST_F(Sm3dlAzaharTexturePackTest, RejectsEscapingMaterialPathsAndNormalAlbedoCollisions) {
    using namespace Sm3dl::Renderer;
    const auto pack = Root / "pack";
    std::filesystem::create_directories(pack);
    std::array<uint8_t, 256> native{};
    const auto hash = ComputeAzaharTextureHash({8, 8, 0, 0, native, {}}, false);
    std::ostringstream formatted;
    formatted << std::hex << hash;
    const auto name = formatted.str();
    { std::ofstream image(pack / ("tex1_8x8_" + name + "_0_n.png")); image << "not albedo"; }
    { std::ofstream outside(Root / "outside.png"); outside << "private"; }
    {
        std::ofstream metadata(pack / (name + ".material.json"));
        metadata << nlohmann::json{{"schema", "sm3dl.pbr-material"}, {"version", 1},
            {"normal", {{"texture", "../outside.png"}}}};
    }
    AzaharTexturePackRuntime runtime;
    runtime.Configure({.LoadCustomTextures = true, .UserDirectory = Root, .LoadDirectory = pack});
    runtime.WaitForPendingLoads();
    EXPECT_EQ(runtime.ResolveOrQueue({8, 8, 0, 0, native, {}}).State, AzaharTextureResolveState::Missing);
    EXPECT_EQ(runtime.ResolveMaterialOrQueue(hash, runtime.Generation()).State, AzaharTextureResolveState::Failed);
    EXPECT_EQ(runtime.Snapshot().LoadedMaterials, 0U);
}

TEST_F(Sm3dlAzaharTexturePackTest, FindsNestedPackJsonSkipsDotfilesAndReleasesCpuCache) {
    using namespace Sm3dl::Renderer;
    const auto dump = Root / "dump";
    const auto packRoot = Root / "textures";
    const auto nested = packRoot / "0004000000012300";
    const auto macosx = packRoot / "__MACOSX";
    std::filesystem::create_directories(nested);
    std::filesystem::create_directories(macosx);

    const std::vector<uint8_t> native(8U * 8U * 4U, 0x33U);
    const uint64_t hash = ComputeAzaharTextureHash({8, 8, 0, 0, native, {}}, true);
    const std::string pngName = MakeAzaharTextureFilename(8, 8, hash, 0, 0);

    // Dump a valid PNG via the runtime, then move it + pack.json into a nested
    // title-ID folder alongside AppleDouble and __MACOSX junk files.
    {
        AzaharTexturePackRuntime dumper;
        dumper.Configure({.DumpTextures = true, .UserDirectory = Root, .DumpDirectory = dump});
        dumper.WaitForPendingLoads();
        (void)dumper.ResolveAndMaybeDump({8, 8, 0, 0, native, native});
        dumper.WaitForPendingDumps();
    }
    std::filesystem::copy_file(dump / "pack.json", nested / "pack.json");
    std::filesystem::copy_file(dump / pngName, nested / pngName);
    { std::ofstream appleDouble(nested / ("._" + pngName)); appleDouble << "not a png"; }
    { std::ofstream macJunk(macosx / pngName); macJunk << "not a png"; }

    AzaharTexturePackRuntime runtime;
    runtime.Configure({.LoadCustomTextures = true, .UserDirectory = Root, .LoadDirectory = packRoot});
    runtime.WaitForPendingLoads();
    EXPECT_TRUE(runtime.IsIndexReady());
    EXPECT_TRUE(runtime.PackUsesNewHash());
    EXPECT_TRUE(runtime.HasIndexedTextures());
    const auto status = runtime.Snapshot();
    EXPECT_TRUE(status.PackConfigurationFound);
    EXPECT_TRUE(status.PackUsesNewHash);
    EXPECT_EQ(status.IndexedTextures, 1U);

    // Modern packs resolve with empty NativeRgba8 (no CPU decode required).
    (void)runtime.ResolveOrQueue({8, 8, 0, 0, native, {}});
    runtime.WaitForPendingLoads();
    const auto polled = runtime.PollQueued(hash);
    EXPECT_EQ(polled.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(polled.Replacement, nullptr);
    EXPECT_EQ(polled.Replacement->MipLevelCount(), 1U);
    EXPECT_EQ(runtime.Snapshot().LoadedTextures, 1U);

    runtime.ReleaseCachedReplacement(hash);
    EXPECT_EQ(runtime.Snapshot().LoadedTextures, 0U);
}

TEST_F(Sm3dlAzaharTexturePackTest, GeneratesReplacementMipmapsForSquareAndRectangularTextures) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "mip_pack";
    std::filesystem::create_directories(packDir);
    const std::vector<uint8_t> native(16U * 8U * 4U, 0x5AU);
    const uint64_t hash = AzaharCityHash64(native);

    // 16x8 image with a 2x2 checkerboard (0, 200, 100, 100) per block so every
    // box-filtered mip pixel should equal (0 + 200 + 100 + 100 + 2) >> 2 = 100.
    std::vector<uint8_t> rgba(16U * 8U * 4U, 0U);
    for (uint32_t y = 0U; y < 8U; ++y) {
        for (uint32_t x = 0U; x < 16U; ++x) {
            const size_t off = (static_cast<size_t>(y) * 16U + x) * 4U;
            const uint8_t v = ((x & 1U) == 0U && (y & 1U) == 0U) ? 0U
                              : ((x & 1U) == 1U && (y & 1U) == 0U) ? 200U
                                                                   : 100U;
            rgba[off + 0U] = v;
            rgba[off + 1U] = 80U;
            rgba[off + 2U] = 160U;
            rgba[off + 3U] = 255U;
        }
    }
    const std::string pngName = MakeAzaharTextureFilename(16U, 8U, hash, 0U, 0U);
    WriteAzaharTexturePng(packDir / pngName, 16U, 8U, rgba);
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }

    AzaharTexturePackRuntime runtime;
    runtime.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    runtime.WaitForPendingLoads();
    ASSERT_TRUE(runtime.IsIndexReady());
    ASSERT_TRUE(runtime.PackUsesNewHash());
    ASSERT_TRUE(runtime.HasIndexedTextures());

    (void)runtime.ResolveOrQueue({16U, 8U, 0U, 0U, native, {}});
    runtime.WaitForPendingLoads();
    const auto polled = runtime.PollQueued(hash);
    ASSERT_EQ(polled.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(polled.Replacement, nullptr);
    // 16x8 -> 8x4 -> 4x2 -> 2x1 -> 1x1 (5 levels total: mip 0 + 4 extra mips).
    ASSERT_EQ(polled.Replacement->MipLevelCount(), 5U);
    ASSERT_NE(polled.Replacement->ExtraMipsRgba8, nullptr);
    const auto& extras = *polled.Replacement->ExtraMipsRgba8;
    ASSERT_EQ(extras.size(), 4U);
    EXPECT_EQ(extras[0].size(), 8U * 4U * 4U);
    EXPECT_EQ(extras[1].size(), 4U * 2U * 4U);
    EXPECT_EQ(extras[2].size(), 2U * 1U * 4U);
    EXPECT_EQ(extras[3].size(), 1U * 1U * 4U);
    for (size_t i = 0U; i < extras[0].size(); i += 4U) {
        EXPECT_EQ(extras[0][i + 0U], 100U);
        EXPECT_EQ(extras[0][i + 1U], 80U);
        EXPECT_EQ(extras[0][i + 2U], 160U);
        EXPECT_EQ(extras[0][i + 3U], 255U);
    }
    EXPECT_EQ(extras[3][0], 100U);
    EXPECT_EQ(extras[3][1], 80U);
    EXPECT_EQ(extras[3][2], 160U);
    EXPECT_EQ(extras[3][3], 255U);
}

TEST_F(Sm3dlAzaharTexturePackTest, DownscalesReplacementsByShiftAveragesPixelsAndBuildsConsistentMipChain) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "scale_pack";
    std::filesystem::create_directories(packDir);

    // Native 16x8 texture replaced by a 4x (64x32) HD texture.
    const std::vector<uint8_t> native(16U * 8U * 4U, 0x42U);
    const uint64_t hash = AzaharCityHash64(native);

    // Every 4x4 block is composed of four 2x2 sub-blocks whose R values average to:
    //   top-left 2x2:     (0 + 40 + 40 + 80 + 2) >> 2 = 40
    //   top-right 2x2:    (80 + 120 + 120 + 160 + 2) >> 2 = 120
    //   bottom-left 2x2:  (120 + 160 + 160 + 200 + 2) >> 2 = 160
    //   bottom-right 2x2: (200 + 240 + 240 + 240 + 2) >> 2 = 230
    // Second halving pass (Quarter) averages those four 2x2 averages:
    //   (40 + 120 + 160 + 230 + 2) >> 2 = 552 >> 2 = 138.
    constexpr uint32_t kFullW = 64U;
    constexpr uint32_t kFullH = 32U;
    std::vector<uint8_t> rgba(kFullW * kFullH * 4U, 0U);
    for (uint32_t y = 0U; y < kFullH; ++y) {
        for (uint32_t x = 0U; x < kFullW; ++x) {
            const uint32_t bx = (x >> 1U) & 1U;
            const uint32_t by = (y >> 1U) & 1U;
            const uint32_t lx = x & 1U;
            const uint32_t ly = y & 1U;
            uint8_t r = 0U;
            if (bx == 0U && by == 0U) {
                r = (lx == 0U && ly == 0U) ? 0U : ((lx == 1U && ly == 1U) ? 80U : 40U);
            } else if (bx == 1U && by == 0U) {
                r = (lx == 0U && ly == 0U) ? 80U : ((lx == 1U && ly == 1U) ? 160U : 120U);
            } else if (bx == 0U && by == 1U) {
                r = (lx == 0U && ly == 0U) ? 120U : ((lx == 1U && ly == 1U) ? 200U : 160U);
            } else {
                r = (lx == 0U && ly == 0U) ? 200U : 240U;
            }
            const size_t off = (static_cast<size_t>(y) * kFullW + x) * 4U;
            rgba[off + 0U] = r;
            rgba[off + 1U] = 64U;
            rgba[off + 2U] = 192U;
            rgba[off + 3U] = 255U;
        }
    }

    const std::string pngName = MakeAzaharTextureFilename(16U, 8U, hash, 0U, 0U);
    WriteAzaharTexturePng(packDir / pngName, kFullW, kFullH, rgba);
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }

    const AzaharTextureRequest request{16U, 8U, 0U, 0U, native, {}};

    // Shift 0 (Full): 64x32 + 6 extra mips (32x16, 16x8, 8x4, 4x2, 2x1, 1x1) = 7 levels.
    {
        AzaharTexturePackRuntime runtime;
        runtime.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .DownscaleShift = 0U,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
        });
        const auto repl = runtime.ResolveAndMaybeDump(request);
        ASSERT_NE(repl, nullptr);
        ASSERT_NE(repl->Rgba8, nullptr);
        EXPECT_EQ(repl->Width, 64U);
        EXPECT_EQ(repl->Height, 32U);
        EXPECT_EQ(*repl->Rgba8, rgba);
        ASSERT_EQ(repl->MipLevelCount(), 7U);
        ASSERT_NE(repl->ExtraMipsRgba8, nullptr);
        ASSERT_EQ(repl->ExtraMipsRgba8->size(), 6U);
        EXPECT_EQ((*repl->ExtraMipsRgba8)[0].size(), 32U * 16U * 4U);
        EXPECT_EQ((*repl->ExtraMipsRgba8)[5].size(), 1U * 1U * 4U);
        EXPECT_EQ((*repl->ExtraMipsRgba8)[5][0], 138U);
    }

    // Shift 1 (Half): 32x16 base + 5 extra mips (16x8, 8x4, 4x2, 2x1, 1x1) = 6 levels.
    {
        AzaharTexturePackRuntime runtime;
        runtime.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .DownscaleShift = 1U,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
        });
        const auto repl = runtime.ResolveAndMaybeDump(request);
        ASSERT_NE(repl, nullptr);
        ASSERT_NE(repl->Rgba8, nullptr);
        EXPECT_EQ(repl->Width, 32U);
        EXPECT_EQ(repl->Height, 16U);
        ASSERT_EQ(repl->Rgba8->size(), 32U * 16U * 4U);
        for (uint32_t y = 0U; y < 16U; ++y) {
            for (uint32_t x = 0U; x < 32U; ++x) {
                const uint8_t expectedR =
                    ((x & 1U) == 0U && (y & 1U) == 0U) ? 40U
                    : ((x & 1U) == 1U && (y & 1U) == 0U) ? 120U
                    : ((x & 1U) == 0U && (y & 1U) == 1U) ? 160U
                                                         : 230U;
                const size_t off = (static_cast<size_t>(y) * 32U + x) * 4U;
                EXPECT_EQ((*repl->Rgba8)[off + 0U], expectedR);
                EXPECT_EQ((*repl->Rgba8)[off + 1U], 64U);
                EXPECT_EQ((*repl->Rgba8)[off + 2U], 192U);
                EXPECT_EQ((*repl->Rgba8)[off + 3U], 255U);
            }
        }
        ASSERT_EQ(repl->MipLevelCount(), 6U);
        ASSERT_NE(repl->ExtraMipsRgba8, nullptr);
        const auto& extras = *repl->ExtraMipsRgba8;
        ASSERT_EQ(extras.size(), 5U);
        EXPECT_EQ(extras[0].size(), 16U * 8U * 4U);
        EXPECT_EQ(extras[1].size(), 8U * 4U * 4U);
        EXPECT_EQ(extras[2].size(), 4U * 2U * 4U);
        EXPECT_EQ(extras[3].size(), 2U * 1U * 4U);
        EXPECT_EQ(extras[4].size(), 1U * 1U * 4U);
        for (size_t i = 0U; i < extras[0].size(); i += 4U) {
            EXPECT_EQ(extras[0][i + 0U], 138U);
            EXPECT_EQ(extras[0][i + 1U], 64U);
            EXPECT_EQ(extras[0][i + 2U], 192U);
            EXPECT_EQ(extras[0][i + 3U], 255U);
        }
        EXPECT_EQ(extras[4][0], 138U);
    }

    // Shift 2 (Quarter): 16x8 base + 4 extra mips (8x4, 4x2, 2x1, 1x1) = 5 levels.
    {
        AzaharTexturePackRuntime runtime;
        runtime.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .DownscaleShift = 2U,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
        });
        const auto repl = runtime.ResolveAndMaybeDump(request);
        ASSERT_NE(repl, nullptr);
        ASSERT_NE(repl->Rgba8, nullptr);
        EXPECT_EQ(repl->Width, 16U);
        EXPECT_EQ(repl->Height, 8U);
        ASSERT_EQ(repl->Rgba8->size(), 16U * 8U * 4U);
        for (size_t i = 0U; i < repl->Rgba8->size(); i += 4U) {
            EXPECT_EQ((*repl->Rgba8)[i + 0U], 138U);
            EXPECT_EQ((*repl->Rgba8)[i + 1U], 64U);
            EXPECT_EQ((*repl->Rgba8)[i + 2U], 192U);
            EXPECT_EQ((*repl->Rgba8)[i + 3U], 255U);
        }
        ASSERT_EQ(repl->MipLevelCount(), 5U);
        ASSERT_NE(repl->ExtraMipsRgba8, nullptr);
        const auto& extras = *repl->ExtraMipsRgba8;
        ASSERT_EQ(extras.size(), 4U);
        EXPECT_EQ(extras[0].size(), 8U * 4U * 4U);
        EXPECT_EQ(extras[1].size(), 4U * 2U * 4U);
        EXPECT_EQ(extras[2].size(), 2U * 1U * 4U);
        EXPECT_EQ(extras[3].size(), 1U * 1U * 4U);
        EXPECT_EQ(extras[3][0], 138U);
        EXPECT_EQ(extras[3][1], 64U);
        EXPECT_EQ(extras[3][2], 192U);
        EXPECT_EQ(extras[3][3], 255U);
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, ClampsDownscaleAtNativeTextureDimensions) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "clamp_pack";
    std::filesystem::create_directories(packDir);
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }

    // 1x replacement (16x16 PNG for 16x16 native): must never shrink below 16x16 even at shift 2.
    const std::vector<uint8_t> native1x(16U * 16U * 4U, 0x11U);
    const uint64_t hash1x = AzaharCityHash64(native1x);
    std::vector<uint8_t> rgba1x(16U * 16U * 4U, 0U);
    for (size_t i = 0U; i < rgba1x.size(); i += 4U) {
        rgba1x[i + 0U] = static_cast<uint8_t>((i / 4U) & 0xFFU);
        rgba1x[i + 1U] = 77U;
        rgba1x[i + 2U] = 144U;
        rgba1x[i + 3U] = 255U;
    }
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hash1x, 0U, 0U), 16U, 16U, rgba1x);

    // 2x replacement (32x32 PNG for 16x16 native): at shift 2 must clamp to 16x16 (1 pass only).
    const std::vector<uint8_t> native2x(16U * 16U * 4U, 0x22U);
    const uint64_t hash2x = AzaharCityHash64(native2x);
    const std::vector<uint8_t> rgba2x(32U * 32U * 4U, 180U);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hash2x, 0U, 0U), 32U, 32U, rgba2x);

    // Asymmetric 4x2 replacement (64x32 PNG for 16x16 native): at shift 2 must stop after 1 pass
    // at 32x16 so height never drops below native 16.
    const std::vector<uint8_t> nativeAsym(16U * 16U * 4U, 0x33U);
    const uint64_t hashAsym = AzaharCityHash64(nativeAsym);
    const std::vector<uint8_t> rgbaAsym(64U * 32U * 4U, 90U);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashAsym, 0U, 0U), 64U, 32U, rgbaAsym);

    AzaharTexturePackRuntime runtime;
    runtime.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .DownscaleShift = 5U, // out-of-range value must clamp to 2
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    EXPECT_EQ(runtime.DownscaleShift(), 2U);

    const auto repl1x = runtime.ResolveAndMaybeDump({16U, 16U, 0U, 0U, native1x, {}});
    ASSERT_NE(repl1x, nullptr);
    ASSERT_NE(repl1x->Rgba8, nullptr);
    EXPECT_EQ(repl1x->Width, 16U);
    EXPECT_EQ(repl1x->Height, 16U);
    EXPECT_EQ(*repl1x->Rgba8, rgba1x);

    const auto repl2x = runtime.ResolveAndMaybeDump({16U, 16U, 0U, 0U, native2x, {}});
    ASSERT_NE(repl2x, nullptr);
    EXPECT_EQ(repl2x->Width, 16U);
    EXPECT_EQ(repl2x->Height, 16U);

    const auto replAsym = runtime.ResolveAndMaybeDump({16U, 16U, 0U, 0U, nativeAsym, {}});
    ASSERT_NE(replAsym, nullptr);
    EXPECT_EQ(replAsym->Width, 32U);
    EXPECT_EQ(replAsym->Height, 16U);
    EXPECT_EQ(replAsym->MipLevelCount(), 6U); // 32x16 -> 16x8 -> 8x4 -> 4x2 -> 2x1 -> 1x1
}

TEST_F(Sm3dlAzaharTexturePackTest, LiveSetDownscaleShiftEvictsCacheAndBumpsGenerationWithoutRebuild) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "live_scale_pack";
    std::filesystem::create_directories(packDir);
    const std::vector<uint8_t> native(8U * 8U * 4U, 0x7CU);
    const uint64_t hash = AzaharCityHash64(native);
    const std::vector<uint8_t> rgba32(32U * 32U * 4U, 210U);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(8U, 8U, hash, 0U, 0U), 32U, 32U, rgba32);
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }

    AzaharTexturePackRuntime runtime;
    runtime.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .DownscaleShift = 0U,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    runtime.WaitForPendingLoads();
    ASSERT_TRUE(runtime.IsIndexReady());
    ASSERT_TRUE(runtime.HasIndexedTextures());
    EXPECT_EQ(runtime.DownscaleShift(), 0U);

    const AzaharTextureRequest request{8U, 8U, 0U, 0U, native, {}};
    (void)runtime.ResolveOrQueue(request);
    runtime.WaitForPendingLoads();
    const auto initial = runtime.PollQueued(hash);
    ASSERT_EQ(initial.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(initial.Replacement, nullptr);
    EXPECT_EQ(initial.Replacement->Width, 32U);
    EXPECT_EQ(initial.Replacement->Height, 32U);
    EXPECT_EQ(initial.Replacement->MipLevelCount(), 6U);
    EXPECT_EQ(runtime.Snapshot().LoadedTextures, 1U);

    // No-op when shift is unchanged.
    const uint64_t genBeforeNoop = runtime.Generation();
    runtime.SetDownscaleShift(0U);
    EXPECT_EQ(runtime.Generation(), genBeforeNoop);
    EXPECT_EQ(runtime.Snapshot().LoadedTextures, 1U);
    EXPECT_EQ(runtime.PollQueued(hash).State, AzaharTextureResolveState::Ready);

    // Switching to Half (1) bumps generation and clears cached decodes WITHOUT
    // triggering a pack directory rebuild.
    runtime.SetDownscaleShift(1U);
    EXPECT_EQ(runtime.DownscaleShift(), 1U);
    EXPECT_EQ(runtime.Generation(), genBeforeNoop + 1U);
    EXPECT_TRUE(runtime.IsIndexReady());
    EXPECT_TRUE(runtime.HasIndexedTextures());
    const auto afterHalfStatus = runtime.Snapshot();
    EXPECT_FALSE(afterHalfStatus.IndexPending);
    EXPECT_EQ(afterHalfStatus.IndexedTextures, 1U);
    EXPECT_EQ(afterHalfStatus.LoadedTextures, 0U);
    EXPECT_EQ(runtime.PollQueued(hash).State, AzaharTextureResolveState::Missing);

    const auto queuedHalf = runtime.ResolveOrQueue(request);
    EXPECT_EQ(queuedHalf.State, AzaharTextureResolveState::Pending);
    runtime.WaitForPendingLoads();
    const auto readyHalf = runtime.PollQueued(hash);
    ASSERT_EQ(readyHalf.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(readyHalf.Replacement, nullptr);
    EXPECT_EQ(readyHalf.Replacement->Width, 16U);
    EXPECT_EQ(readyHalf.Replacement->Height, 16U);
    EXPECT_EQ(readyHalf.Replacement->Generation, genBeforeNoop + 1U);
    EXPECT_EQ(readyHalf.Replacement->MipLevelCount(), 5U);

    // Switching to Quarter (2) bumps generation again and decodes at 8x8.
    runtime.SetDownscaleShift(2U);
    EXPECT_EQ(runtime.DownscaleShift(), 2U);
    EXPECT_EQ(runtime.Generation(), genBeforeNoop + 2U);
    EXPECT_TRUE(runtime.IsIndexReady());
    EXPECT_FALSE(runtime.Snapshot().IndexPending);
    EXPECT_EQ(runtime.Snapshot().LoadedTextures, 0U);

    (void)runtime.ResolveOrQueue(request);
    runtime.WaitForPendingLoads();
    const auto readyQuarter = runtime.PollQueued(hash);
    ASSERT_EQ(readyQuarter.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(readyQuarter.Replacement, nullptr);
    EXPECT_EQ(readyQuarter.Replacement->Width, 8U);
    EXPECT_EQ(readyQuarter.Replacement->Height, 8U);
    EXPECT_EQ(readyQuarter.Replacement->Generation, genBeforeNoop + 2U);
    EXPECT_EQ(readyQuarter.Replacement->MipLevelCount(), 4U);

    // Out-of-range value clamps to 2 and is a no-op when already at 2.
    runtime.SetDownscaleShift(99U);
    EXPECT_EQ(runtime.DownscaleShift(), 2U);
    EXPECT_EQ(runtime.Generation(), genBeforeNoop + 2U);
    EXPECT_EQ(runtime.Snapshot().LoadedTextures, 1U);
}

TEST(Sm3dlAzaharTexturePack, Deko3dTexturePackDownscaleShiftAtomicAndParser) {
    using Fast::Deko3d::ParseTexturePackDownscaleShift;
    using Fast::Deko3d::SetTexturePackDownscaleShift;
    using Fast::Deko3d::TexturePackDownscaleShift;

    EXPECT_EQ(ParseTexturePackDownscaleShift(""), 0U);
    EXPECT_EQ(ParseTexturePackDownscaleShift("0"), 0U);
    EXPECT_EQ(ParseTexturePackDownscaleShift("full"), 0U);
    EXPECT_EQ(ParseTexturePackDownscaleShift("FULL\r\n"), 0U);
    EXPECT_EQ(ParseTexturePackDownscaleShift("invalid"), 0U);
    EXPECT_EQ(ParseTexturePackDownscaleShift("3"), 0U);
    EXPECT_EQ(ParseTexturePackDownscaleShift("1"), 1U);
    EXPECT_EQ(ParseTexturePackDownscaleShift("  half \r\nignored"), 1U);
    EXPECT_EQ(ParseTexturePackDownscaleShift("HALF"), 1U);
    EXPECT_EQ(ParseTexturePackDownscaleShift("2"), 2U);
    EXPECT_EQ(ParseTexturePackDownscaleShift(" Quarter\n"), 2U);
    EXPECT_EQ(ParseTexturePackDownscaleShift("QUARTER"), 2U);

    SetTexturePackDownscaleShift(1U);
    EXPECT_EQ(TexturePackDownscaleShift(), 1U);
    SetTexturePackDownscaleShift(2U);
    EXPECT_EQ(TexturePackDownscaleShift(), 2U);
    SetTexturePackDownscaleShift(7U);
    EXPECT_EQ(TexturePackDownscaleShift(), 2U);
    SetTexturePackDownscaleShift(0U);
    EXPECT_EQ(TexturePackDownscaleShift(), 0U);
}

} // namespace
