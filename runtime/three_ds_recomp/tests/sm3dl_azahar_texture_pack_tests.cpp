#include "sm3dl/renderer/azahar_texture_pack.h"
#include "sm3dl/renderer/texture_color_transform.h"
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

TEST_F(Sm3dlAzaharTexturePackTest, ResolvesTextureHashAliasesWithExactMatchPrecedenceAndUnaliasedDumps) {
    using namespace Sm3dl::Renderer;

    const auto packDir = Root / "alias_pack";
    const auto dumpDir = Root / "alias_dump";
    std::filesystem::create_directories(packDir);
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }

    const std::vector<uint8_t> canonicalNative(8U * 8U * 4U, 0x11U);
    const std::vector<uint8_t> sourceNative(8U * 8U * 4U, 0x22U);
    const std::vector<uint8_t> exactAndAliasedNative(8U * 8U * 4U, 0x33U);
    const std::vector<uint8_t> unmappedNative(8U * 8U * 4U, 0x44U);

    const uint64_t canonicalHash = AzaharCityHash64(canonicalNative);
    const uint64_t sourceHash = AzaharCityHash64(sourceNative);
    const uint64_t exactAndAliasedHash = AzaharCityHash64(exactAndAliasedNative);
    const uint64_t unmappedHash = AzaharCityHash64(unmappedNative);
    ASSERT_NE(canonicalHash, sourceHash);
    ASSERT_NE(canonicalHash, exactAndAliasedHash);
    ASSERT_NE(sourceHash, exactAndAliasedHash);

    std::vector<uint8_t> canonicalRgba(8U * 8U * 4U, 0U);
    std::vector<uint8_t> exactRgba(8U * 8U * 4U, 0U);
    std::vector<uint8_t> sourceDumpRgba(8U * 8U * 4U, 0U);
    for (size_t i = 0U; i < canonicalRgba.size(); i += 4U) {
        canonicalRgba[i + 0U] = 220U;
        canonicalRgba[i + 1U] = 30U;
        canonicalRgba[i + 2U] = 40U;
        canonicalRgba[i + 3U] = 255U;

        exactRgba[i + 0U] = 20U;
        exactRgba[i + 1U] = 90U;
        exactRgba[i + 2U] = 240U;
        exactRgba[i + 3U] = 255U;

        sourceDumpRgba[i + 0U] = 55U;
        sourceDumpRgba[i + 1U] = 165U;
        sourceDumpRgba[i + 2U] = 75U;
        sourceDumpRgba[i + 3U] = 255U;
    }

    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(8U, 8U, canonicalHash, 0U, 0U), 8U, 8U, canonicalRgba);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(8U, 8U, exactAndAliasedHash, 0U, 0U), 8U, 8U, exactRgba);

    AzaharTexturePackRuntime runtime;
    // Register aliases in unsorted order (plus a duplicate source hash) to verify
    // internal sorting and deterministic deduplication.
    const std::array<AzaharTextureHashAlias, 3> aliases{{
        {std::max(sourceHash, exactAndAliasedHash), canonicalHash},
        {std::min(sourceHash, exactAndAliasedHash), canonicalHash},
        {sourceHash, 0xDEADBEEFULL},
    }};
    runtime.SetHashAliases(aliases);
    EXPECT_EQ(runtime.ResolveHashAlias(sourceHash), canonicalHash);
    EXPECT_EQ(runtime.ResolveHashAlias(exactAndAliasedHash), canonicalHash);
    EXPECT_EQ(runtime.ResolveHashAlias(unmappedHash), unmappedHash);

    runtime.Configure({
        .DumpTextures = true,
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
        .DumpDirectory = dumpDir,
    });
    runtime.WaitForPendingLoads();
    ASSERT_TRUE(runtime.IsIndexReady());

    // Source hash misses exact index, falls back to canonicalHash PNG, and dumps
    // under the original unaliased sourceHash filename.
    const AzaharTextureRequest sourceReq{8U, 8U, 0U, 0U, sourceNative, sourceDumpRgba};
    const auto aliasedQueued = runtime.ResolveOrQueue(sourceReq);
    EXPECT_EQ(aliasedQueued.State, AzaharTextureResolveState::Pending);
    EXPECT_EQ(aliasedQueued.NativeHash, canonicalHash);
    EXPECT_TRUE(aliasedQueued.NativeHashAvailable);
    runtime.WaitForPendingLoads();
    runtime.WaitForPendingDumps();

    const auto aliasedReady = runtime.PollQueued(aliasedQueued.NativeHash);
    ASSERT_EQ(aliasedReady.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(aliasedReady.Replacement, nullptr);
    ASSERT_NE(aliasedReady.Replacement->Rgba8, nullptr);
    EXPECT_EQ(aliasedReady.Replacement->NativeHash, canonicalHash);
    EXPECT_EQ(*aliasedReady.Replacement->Rgba8, canonicalRgba);

    const auto expectedDumpPath = dumpDir / MakeAzaharTextureFilename(8U, 8U, sourceHash, 0U, 0U);
    const auto unexpectedCanonicalDumpPath = dumpDir / MakeAzaharTextureFilename(8U, 8U, canonicalHash, 0U, 0U);
    EXPECT_TRUE(std::filesystem::exists(expectedDumpPath));
    EXPECT_FALSE(std::filesystem::exists(unexpectedCanonicalDumpPath));

    // Exact match in the pack must win over an alias pointing elsewhere.
    const AzaharTextureRequest exactReq{8U, 8U, 0U, 0U, exactAndAliasedNative, sourceDumpRgba};
    const auto exactQueued = runtime.ResolveOrQueue(exactReq);
    EXPECT_EQ(exactQueued.State, AzaharTextureResolveState::Pending);
    EXPECT_EQ(exactQueued.NativeHash, exactAndAliasedHash);
    runtime.WaitForPendingLoads();

    const auto exactReady = runtime.PollQueued(exactAndAliasedHash);
    ASSERT_EQ(exactReady.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(exactReady.Replacement, nullptr);
    ASSERT_NE(exactReady.Replacement->Rgba8, nullptr);
    EXPECT_EQ(*exactReady.Replacement->Rgba8, exactRgba);

    // Clearing aliases restores unaliased lookup behavior.
    runtime.SetHashAliases({});
    EXPECT_EQ(runtime.ResolveHashAlias(sourceHash), sourceHash);
    const auto unaliasedMiss = runtime.ResolveOrQueue(sourceReq);
    EXPECT_EQ(unaliasedMiss.State, AzaharTextureResolveState::Missing);
    EXPECT_EQ(unaliasedMiss.NativeHash, sourceHash);
}

TEST_F(Sm3dlAzaharTexturePackTest, ResolvesPbrMaterialViaHashAlias) {
    using namespace Sm3dl::Renderer;

    const auto packDir = Root / "material_alias_pack";
    const auto materialsDir = packDir / "materials";
    std::filesystem::create_directories(materialsDir);
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }

    const std::vector<uint8_t> canonicalNative(8U * 8U * 4U, 0x51U);
    const std::vector<uint8_t> sourceNative(8U * 8U * 4U, 0x62U);
    const uint64_t canonicalHash = AzaharCityHash64(canonicalNative);
    const uint64_t sourceHash = AzaharCityHash64(sourceNative);
    ASSERT_NE(canonicalHash, sourceHash);

    std::ostringstream canonicalHex;
    canonicalHex << std::uppercase << std::hex << std::setw(16) << std::setfill('0') << canonicalHash;
    const std::string canonicalStem = canonicalHex.str();

    const std::vector<uint8_t> normalRgba(8U * 8U * 4U, 128U);
    const std::vector<uint8_t> ormRgba(8U * 8U * 4U, 96U);
    WriteAzaharTexturePng(materialsDir / (canonicalStem + "_n.png"), 8U, 8U, normalRgba);
    WriteAzaharTexturePng(materialsDir / (canonicalStem + "_orm.png"), 8U, 8U, ormRgba);

    AzaharTexturePackRuntime runtime;
    const std::array<AzaharTextureHashAlias, 1> aliases{{{sourceHash, canonicalHash}}};
    runtime.SetHashAliases(aliases);
    runtime.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    runtime.WaitForPendingLoads();

    const uint64_t generation = runtime.Generation();
    const auto queued = runtime.ResolveMaterialOrQueue(sourceHash, generation);
    EXPECT_EQ(queued.State, AzaharTextureResolveState::Pending);
    runtime.WaitForPendingLoads();

    const auto ready = runtime.ResolveMaterialOrQueue(sourceHash, generation);
    ASSERT_EQ(ready.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(ready.Material, nullptr);
    EXPECT_EQ(ready.Material->Identity.NativeHash, canonicalHash);
    ASSERT_NE(ready.Material->Textures[0], nullptr);
    ASSERT_NE(ready.Material->Textures[1], nullptr);
    EXPECT_EQ((*ready.Material->Textures[0]->Rgba8)[0], 128U);
    EXPECT_EQ((*ready.Material->Textures[1]->Rgba8)[0], 96U);
}

TEST(Sm3dlAzaharTexturePack, DownscaleRgba8HalfAverages2x2AndHandlesThinEdgeCases) {
    using Sm3dl::Renderer::DownscaleRgba8Half;

    // 16x4 image (exercises NEON 4-wide loop on AArch64 and scalar path elsewhere)
    // with varied per-channel rounding remainders (sum % 4 == 0, 1, 2, 3).
    constexpr uint32_t kWideW = 16U;
    constexpr uint32_t kWideH = 4U;
    std::vector<uint8_t> src(kWideW * kWideH * 4U, 0U);
    for (uint32_t y = 0U; y < kWideH; ++y) {
        for (uint32_t x = 0U; x < kWideW; ++x) {
            const size_t off = (static_cast<size_t>(y) * kWideW + x) * 4U;
            src[off + 0U] = static_cast<uint8_t>((x * 13U + y * 29U) & 0xFFU);
            src[off + 1U] = static_cast<uint8_t>((x * 7U + y * 53U + 1U) & 0xFFU);
            src[off + 2U] = static_cast<uint8_t>((x * 19U + y * 11U + 2U) & 0xFFU);
            src[off + 3U] = static_cast<uint8_t>((x * 5U + y * 41U + 3U) & 0xFFU);
        }
    }
    std::vector<uint8_t> dst((kWideW / 2U) * (kWideH / 2U) * 4U, 0U);
    DownscaleRgba8Half(src.data(), kWideW, kWideH, dst.data());
    for (uint32_t y = 0U; y < kWideH / 2U; ++y) {
        for (uint32_t x = 0U; x < kWideW / 2U; ++x) {
            const size_t p00 = (static_cast<size_t>(y * 2U) * kWideW + x * 2U) * 4U;
            const size_t p10 = (static_cast<size_t>(y * 2U) * kWideW + x * 2U + 1U) * 4U;
            const size_t p01 = (static_cast<size_t>(y * 2U + 1U) * kWideW + x * 2U) * 4U;
            const size_t p11 = (static_cast<size_t>(y * 2U + 1U) * kWideW + x * 2U + 1U) * 4U;
            const size_t out = (static_cast<size_t>(y) * (kWideW / 2U) + x) * 4U;
            for (uint32_t c = 0U; c < 4U; ++c) {
                const uint8_t expected = static_cast<uint8_t>(
                    (static_cast<uint32_t>(src[p00 + c]) + src[p10 + c] + src[p01 + c] + src[p11 + c] + 2U) >> 2U);
                EXPECT_EQ(dst[out + c], expected);
            }
        }
    }

    // 1x4 -> 1x2 (1xN vertical strip).
    const std::array<uint8_t, 16> strip1x4{
        10U, 20U, 30U, 40U,
        30U, 60U, 90U, 120U,
        100U, 101U, 102U, 103U,
        101U, 102U, 103U, 104U,
    };
    std::array<uint8_t, 8> out1x2{};
    DownscaleRgba8Half(strip1x4.data(), 1U, 4U, out1x2.data());
    EXPECT_EQ(out1x2[0], 20U);
    EXPECT_EQ(out1x2[1], 40U);
    EXPECT_EQ(out1x2[2], 60U);
    EXPECT_EQ(out1x2[3], 80U);
    EXPECT_EQ(out1x2[4], 101U);
    EXPECT_EQ(out1x2[5], 102U);
    EXPECT_EQ(out1x2[6], 103U);
    EXPECT_EQ(out1x2[7], 104U);

    // 8x1 -> 4x1 (Nx1 horizontal strip; exercises NEON row0 == row1 path on AArch64).
    const std::array<uint8_t, 32> strip8x1{
        0U, 10U, 20U, 30U,    100U, 110U, 120U, 130U,
        2U, 4U, 6U, 8U,       5U, 7U, 9U, 11U,
        255U, 255U, 0U, 1U,   255U, 254U, 1U, 2U,
        40U, 80U, 120U, 160U, 60U, 100U, 140U, 180U,
    };
    std::array<uint8_t, 16> out4x1{};
    DownscaleRgba8Half(strip8x1.data(), 8U, 1U, out4x1.data());
    EXPECT_EQ(out4x1[0], 50U);
    EXPECT_EQ(out4x1[1], 60U);
    EXPECT_EQ(out4x1[2], 70U);
    EXPECT_EQ(out4x1[3], 80U);
    EXPECT_EQ(out4x1[4], 4U);
    EXPECT_EQ(out4x1[5], 6U);
    EXPECT_EQ(out4x1[6], 8U);
    EXPECT_EQ(out4x1[7], 10U);
    EXPECT_EQ(out4x1[8], 255U);
    EXPECT_EQ(out4x1[9], 255U);
    EXPECT_EQ(out4x1[10], 1U);
    EXPECT_EQ(out4x1[11], 2U);
    EXPECT_EQ(out4x1[12], 50U);
    EXPECT_EQ(out4x1[13], 90U);
    EXPECT_EQ(out4x1[14], 130U);
    EXPECT_EQ(out4x1[15], 170U);

    // 1x1 -> 1x1 identity and null/zero safety.
    const std::array<uint8_t, 4> pixel{12U, 34U, 56U, 78U};
    std::array<uint8_t, 4> out1x1{};
    DownscaleRgba8Half(pixel.data(), 1U, 1U, out1x1.data());
    EXPECT_EQ(out1x1, pixel);
    DownscaleRgba8Half(nullptr, 4U, 4U, out1x1.data());
    DownscaleRgba8Half(pixel.data(), 0U, 4U, out1x1.data());
    EXPECT_EQ(out1x1, pixel);
}

TEST(Sm3dlAzaharTexturePack, TextureColorTransformHooksDefaultInactiveAndRoundTrip) {
    using Sm3dl::Renderer::GetTextureColorTransformHooks;
    using Sm3dl::Renderer::SetTextureColorTransformHooks;
    using Sm3dl::Renderer::TextureColorTransformHooks;

    struct RestoreGuard {
        ~RestoreGuard() { SetTextureColorTransformHooks({}); }
    } restore;

    const auto& initial = GetTextureColorTransformHooks();
    EXPECT_FALSE(initial.Active());
    EXPECT_EQ(initial.Revision, nullptr);
    EXPECT_EQ(initial.MatchesTexture, nullptr);
    EXPECT_EQ(initial.TransformRgba8, nullptr);
    EXPECT_FALSE(initial.NeedsLegacyHash);

    static constexpr uint64_t kTargetHash = 0x123456789ABCDEF0ULL;
    const auto dummyRev = +[]() noexcept -> uint64_t { return 7U; };
    const auto dummyMatch = +[](uint64_t nativeHash, uint64_t legacyHash) noexcept -> bool {
        return nativeHash == kTargetHash || legacyHash == kTargetHash;
    };
    const auto dummyTransform = +[](uint64_t, uint64_t, uint32_t w, uint32_t h, uint8_t* rgba8) noexcept {
        for (size_t i = 0U; i < static_cast<size_t>(w) * h * 4U; i += 4U) {
            rgba8[i + 0U] = static_cast<uint8_t>(255U - rgba8[i + 0U]);
        }
    };

    // Partial hook tables remain inactive until all three callbacks are supplied.
    TextureColorTransformHooks partial{};
    partial.Revision = dummyRev;
    partial.MatchesTexture = dummyMatch;
    EXPECT_FALSE(partial.Active());

    SetTextureColorTransformHooks({
        .Revision = dummyRev,
        .MatchesTexture = dummyMatch,
        .TransformRgba8 = dummyTransform,
        .NeedsLegacyHash = true,
    });
    const auto& active = GetTextureColorTransformHooks();
    ASSERT_TRUE(active.Active());
    EXPECT_TRUE(active.NeedsLegacyHash);
    EXPECT_EQ(active.Revision(), 7U);
    EXPECT_TRUE(active.MatchesTexture(kTargetHash, 0U));
    EXPECT_TRUE(active.MatchesTexture(0U, kTargetHash));
    EXPECT_FALSE(active.MatchesTexture(0x1U, 0x2U));

    std::array<uint8_t, 4> pixel{10U, 20U, 30U, 255U};
    active.TransformRgba8(kTargetHash, 0U, 1U, 1U, pixel.data());
    EXPECT_EQ(pixel[0], 245U);
    EXPECT_EQ(pixel[1], 20U);
    EXPECT_EQ(pixel[2], 30U);
    EXPECT_EQ(pixel[3], 255U);

    SetTextureColorTransformHooks({});
    EXPECT_FALSE(GetTextureColorTransformHooks().Active());
    EXPECT_FALSE(GetTextureColorTransformHooks().NeedsLegacyHash);
}

TEST(Sm3dlAzaharTexturePack, ParseAndSerializeTexturePackPreferencesRoundTrip) {
    using Sm3dl::Renderer::AzaharTexturePackPreference;
    using Sm3dl::Renderer::ParseTexturePackPreferences;
    using Sm3dl::Renderer::SerializeTexturePackPreferences;

    const std::string_view input =
        "# Priority list (highest first)\r\n"
        "\r\n"
        "   # Indented comment\n"
        "  +  HD UI Pack  \r\n"
        "-0004000000054000\n"
        "  World Pack\t\r\n"
        "+.\n"
        "+\n"
        "  -  \r\n"
        "-HD UI Pack\n"
        "+0004000000054000\n"
        "World Pack";

    const auto parsed = ParseTexturePackPreferences(input);
    ASSERT_EQ(parsed.size(), 4U);
    EXPECT_EQ(parsed[0], (AzaharTexturePackPreference{"HD UI Pack", true}));
    EXPECT_EQ(parsed[1], (AzaharTexturePackPreference{"0004000000054000", false}));
    EXPECT_EQ(parsed[2], (AzaharTexturePackPreference{"World Pack", true}));
    EXPECT_EQ(parsed[3], (AzaharTexturePackPreference{".", true}));

    const std::string serialized = SerializeTexturePackPreferences(parsed);
    EXPECT_EQ(serialized,
              "+HD UI Pack\n"
              "-0004000000054000\n"
              "+World Pack\n"
              "+.\n");
    EXPECT_EQ(ParseTexturePackPreferences(serialized), parsed);
    EXPECT_TRUE(ParseTexturePackPreferences("").empty());
    EXPECT_TRUE(SerializeTexturePackPreferences({}).empty());
}

TEST_F(Sm3dlAzaharTexturePackTest, MultiPackPriorityAndToggleLive) {
    using namespace Sm3dl::Renderer;

    const auto loadDir = Root / "multi_pack";
    const auto hexPackDir = loadDir / "0004000000054000";
    const auto uiPackDir = loadDir / "HD UI Pack";
    std::filesystem::create_directories(hexPackDir);
    std::filesystem::create_directories(uiPackDir);

    {
        std::ofstream packJson(hexPackDir / "pack.json");
        packJson << nlohmann::json{
            {"author", "Sample Creator"},
            {"version", "2.1.0"},
            {"description", "4K HD Texture Pack by Sample Creator"},
            {"options", {{"use_new_hash", true}, {"flip_png_files", true}}},
        };
    }
    {
        std::ofstream packJson(uiPackDir / "pack.json");
        packJson << nlohmann::json{
            {"author", "citra"},
            {"version", "1.0.0"},
            {"description", "A graphics pack"},
            {"options", {{"use_new_hash", true}, {"flip_png_files", true}}},
        };
    }

    std::vector<uint8_t> native(8U * 8U * 4U, 0U);
    for (size_t i = 0U; i < native.size(); ++i) {
        native[i] = static_cast<uint8_t>((i * 23U + 5U) & 0xFFU);
    }
    const uint64_t hash = AzaharCityHash64(native);
    const std::string pngName = MakeAzaharTextureFilename(8U, 8U, hash, 0U, 0U);

    std::vector<uint8_t> redRgba(8U * 8U * 4U, 0U);
    std::vector<uint8_t> blueRgba(8U * 8U * 4U, 0U);
    for (size_t i = 0U; i < redRgba.size(); i += 4U) {
        redRgba[i + 0U] = 220U;
        redRgba[i + 1U] = 40U;
        redRgba[i + 2U] = 40U;
        redRgba[i + 3U] = 255U;

        blueRgba[i + 0U] = 40U;
        blueRgba[i + 1U] = 80U;
        blueRgba[i + 2U] = 230U;
        blueRgba[i + 3U] = 255U;
    }
    WriteAzaharTexturePng(hexPackDir / pngName, 8U, 8U, redRgba);
    WriteAzaharTexturePng(uiPackDir / pngName, 8U, 8U, blueRgba);

    AzaharTexturePackRuntime runtime;
    runtime.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = loadDir,
    });
    runtime.WaitForPendingLoads();
    ASSERT_TRUE(runtime.IsIndexReady());
    EXPECT_TRUE(runtime.PackUsesNewHash());

    // Default order is alphabetical by Id ("0004000000054000" before "HD UI Pack").
    const auto initialPacks = runtime.DiscoveredPacks();
    ASSERT_EQ(initialPacks.size(), 2U);
    EXPECT_EQ(initialPacks[0].Id, "0004000000054000");
    EXPECT_EQ(initialPacks[0].DisplayName, "4K HD Texture Pack");
    EXPECT_EQ(initialPacks[0].Author, "Sample Creator");
    EXPECT_EQ(initialPacks[0].Version, "2.1.0");
    EXPECT_EQ(initialPacks[0].TextureCount, 1U);
    EXPECT_TRUE(initialPacks[0].UseNewHash);
    EXPECT_TRUE(initialPacks[0].Enabled);

    EXPECT_EQ(initialPacks[1].Id, "HD UI Pack");
    EXPECT_EQ(initialPacks[1].DisplayName, "HD UI Pack");
    EXPECT_EQ(initialPacks[1].Author, "");
    EXPECT_EQ(initialPacks[1].Version, "1.0.0");
    EXPECT_EQ(initialPacks[1].TextureCount, 1U);
    EXPECT_TRUE(initialPacks[1].UseNewHash);
    EXPECT_TRUE(initialPacks[1].Enabled);

    const AzaharTextureRequest request{8U, 8U, 0U, 0U, native, {}};
    const auto firstRepl = runtime.ResolveAndMaybeDump(request);
    ASSERT_NE(firstRepl, nullptr);
    ASSERT_NE(firstRepl->Rgba8, nullptr);
    EXPECT_EQ(*firstRepl->Rgba8, redRgba);
    EXPECT_TRUE(firstRepl->UseNewHash);

    // Promote "HD UI Pack" above "0004000000054000" live.
    const uint64_t genBeforeReorder = runtime.PackGeneration();
    runtime.SetPackPreferences({{"HD UI Pack", true}, {"0004000000054000", true}});
    runtime.WaitForPendingLoads();
    EXPECT_GT(runtime.PackGeneration(), genBeforeReorder);

    const auto reorderedPacks = runtime.DiscoveredPacks();
    ASSERT_EQ(reorderedPacks.size(), 2U);
    EXPECT_EQ(reorderedPacks[0].Id, "HD UI Pack");
    EXPECT_EQ(reorderedPacks[1].Id, "0004000000054000");

    const auto secondRepl = runtime.ResolveAndMaybeDump(request);
    ASSERT_NE(secondRepl, nullptr);
    ASSERT_NE(secondRepl->Rgba8, nullptr);
    EXPECT_EQ(*secondRepl->Rgba8, blueRgba);

    // Disable "HD UI Pack" live; "0004000000054000" wins again while disabled pack remains listed.
    const uint64_t genBeforeDisable = runtime.PackGeneration();
    runtime.SetPackPreferences({{"HD UI Pack", false}, {"0004000000054000", true}});
    runtime.WaitForPendingLoads();
    EXPECT_GT(runtime.PackGeneration(), genBeforeDisable);

    const auto toggledPacks = runtime.DiscoveredPacks();
    ASSERT_EQ(toggledPacks.size(), 2U);
    EXPECT_EQ(toggledPacks[0].Id, "HD UI Pack");
    EXPECT_FALSE(toggledPacks[0].Enabled);
    EXPECT_EQ(toggledPacks[0].TextureCount, 1U);
    EXPECT_EQ(toggledPacks[1].Id, "0004000000054000");
    EXPECT_TRUE(toggledPacks[1].Enabled);

    const auto thirdRepl = runtime.ResolveAndMaybeDump(request);
    ASSERT_NE(thirdRepl, nullptr);
    ASSERT_NE(thirdRepl->Rgba8, nullptr);
    EXPECT_EQ(*thirdRepl->Rgba8, redRgba);
}

TEST_F(Sm3dlAzaharTexturePackTest, MixedModernAndLegacyHashPacksCoexistWithPriority) {
    using namespace Sm3dl::Renderer;

    const auto loadDir = Root / "mixed_hash_packs";
    const auto modernPackDir = loadDir / "ModernPack";
    const auto legacyPackDir = loadDir / "LegacyPack";
    std::filesystem::create_directories(modernPackDir);
    std::filesystem::create_directories(legacyPackDir);

    // ModernPack has pack.json with use_new_hash: true; LegacyPack has no pack.json (legacy defaults).
    {
        std::ofstream packJson(modernPackDir / "pack.json");
        packJson << nlohmann::json{
            {"name", "Modern HD Pack"},
            {"options", {{"use_new_hash", true}, {"flip_png_files", true}}},
        };
    }

    // T1 (8x8 RGBA8 format 0): overridden by BOTH ModernPack (modern hash) and LegacyPack (legacy hash).
    std::vector<uint8_t> t1Native(8U * 8U * 4U, 0U);
    std::vector<uint8_t> t1Rgba(8U * 8U * 4U, 0U);
    for (size_t i = 0U; i < t1Native.size(); ++i) {
        t1Native[i] = static_cast<uint8_t>((i * 17U + 3U) & 0xFFU);
        t1Rgba[i] = static_cast<uint8_t>((i * 11U + 9U) & 0xFFU);
    }
    const AzaharTextureRequest t1Req{8U, 8U, 0U, 0U, t1Native, t1Rgba};
    const uint64_t t1ModernHash = ComputeAzaharTextureHash(t1Req, true);
    const uint64_t t1LegacyHash = ComputeAzaharTextureHash(t1Req, false);
    ASSERT_NE(t1ModernHash, t1LegacyHash);

    // T2 (8x8 ETC1 format 12): unique to ModernPack.
    std::vector<uint8_t> t2Native(32U, 0x5AU);
    std::vector<uint8_t> t2Rgba(8U * 8U * 4U, 0x22U);
    const AzaharTextureRequest t2Req{8U, 8U, 12U, 0U, t2Native, t2Rgba};
    const uint64_t t2ModernHash = ComputeAzaharTextureHash(t2Req, true);

    // T3 (8x8 ETC1 format 12): unique to LegacyPack.
    std::vector<uint8_t> t3Native(32U, 0xA5U);
    std::vector<uint8_t> t3Rgba(8U * 8U * 4U, 0U);
    for (size_t i = 0U; i < t3Rgba.size(); ++i) {
        t3Rgba[i] = static_cast<uint8_t>((i * 29U + 7U) & 0xFFU);
    }
    const AzaharTextureRequest t3Req{8U, 8U, 12U, 0U, t3Native, t3Rgba};
    const uint64_t t3LegacyHash = ComputeAzaharTextureHash(t3Req, false);

    const auto makeSolid = [](uint8_t r, uint8_t g, uint8_t b) {
        std::vector<uint8_t> out(8U * 8U * 4U, 0U);
        for (size_t i = 0U; i < out.size(); i += 4U) {
            out[i + 0U] = r;
            out[i + 1U] = g;
            out[i + 2U] = b;
            out[i + 3U] = 255U;
        }
        return out;
    };
    const auto t1ModernColor = makeSolid(30U, 210U, 50U);
    const auto t1LegacyColor = makeSolid(240U, 140U, 20U);
    const auto t2Color = makeSolid(20U, 200U, 220U);
    const auto t3Color = makeSolid(210U, 30U, 190U);

    WriteAzaharTexturePng(modernPackDir / MakeAzaharTextureFilename(8U, 8U, t1ModernHash, 0U, 0U), 8U, 8U,
                          t1ModernColor);
    WriteAzaharTexturePng(modernPackDir / MakeAzaharTextureFilename(8U, 8U, t2ModernHash, 12U, 0U), 8U, 8U, t2Color);
    WriteAzaharTexturePng(legacyPackDir / MakeAzaharTextureFilename(8U, 8U, t1LegacyHash, 0U, 0U), 8U, 8U,
                          t1LegacyColor);
    WriteAzaharTexturePng(legacyPackDir / MakeAzaharTextureFilename(8U, 8U, t3LegacyHash, 12U, 0U), 8U, 8U, t3Color);

    AzaharTexturePackRuntime runtime;
    runtime.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = loadDir,
    });
    runtime.WaitForPendingLoads();
    ASSERT_TRUE(runtime.IsIndexReady());
    // Mixed modern + legacy enabled packs require post-decode RGBA8 bytes.
    EXPECT_FALSE(runtime.PackUsesNewHash());
    EXPECT_TRUE(runtime.HasIndexedTextures());
    EXPECT_EQ(runtime.Snapshot().IndexedTextures, 4U);

    // Default alphabetical order: LegacyPack (priority 0) > ModernPack (priority 1).
    const auto t1Default = runtime.ResolveAndMaybeDump(t1Req);
    ASSERT_NE(t1Default, nullptr);
    EXPECT_EQ(*t1Default->Rgba8, t1LegacyColor);
    EXPECT_FALSE(t1Default->UseNewHash);

    // Unique textures from both packs resolve simultaneously.
    const auto t2Repl = runtime.ResolveAndMaybeDump(t2Req);
    ASSERT_NE(t2Repl, nullptr);
    EXPECT_EQ(*t2Repl->Rgba8, t2Color);
    EXPECT_TRUE(t2Repl->UseNewHash);

    const auto t3Repl = runtime.ResolveAndMaybeDump(t3Req);
    ASSERT_NE(t3Repl, nullptr);
    EXPECT_EQ(*t3Repl->Rgba8, t3Color);
    EXPECT_FALSE(t3Repl->UseNewHash);

    // Pre-decode probe without NativeRgba8 on format >= 5 skips legacy without failing
    // and still resolves modern textures cleanly.
    const AzaharTextureRequest t2PreDecodeProbe{8U, 8U, 12U, 0U, t2Native, {}};
    const auto probeRes = runtime.ResolveOrQueue(t2PreDecodeProbe);
    EXPECT_EQ(probeRes.State, AzaharTextureResolveState::Ready);
    EXPECT_TRUE(probeRes.UseNewHash);

    // Promote ModernPack above LegacyPack: T1 now resolves from ModernPack while T2 and T3 still coexist.
    runtime.SetPackPreferences({{"ModernPack", true}, {"LegacyPack", true}});
    runtime.WaitForPendingLoads();
    EXPECT_FALSE(runtime.PackUsesNewHash());

    const auto t1ModernWin = runtime.ResolveAndMaybeDump(t1Req);
    ASSERT_NE(t1ModernWin, nullptr);
    EXPECT_EQ(*t1ModernWin->Rgba8, t1ModernColor);
    EXPECT_TRUE(t1ModernWin->UseNewHash);

    const auto t2StillThere = runtime.ResolveAndMaybeDump(t2Req);
    ASSERT_NE(t2StillThere, nullptr);
    EXPECT_EQ(*t2StillThere->Rgba8, t2Color);

    const auto t3StillThere = runtime.ResolveAndMaybeDump(t3Req);
    ASSERT_NE(t3StillThere, nullptr);
    EXPECT_EQ(*t3StillThere->Rgba8, t3Color);
    EXPECT_FALSE(t3StillThere->UseNewHash);

    // Disabling LegacyPack restores fast modern-only PackUsesNewHash().
    runtime.SetPackPreferences({{"ModernPack", true}, {"LegacyPack", false}});
    runtime.WaitForPendingLoads();
    EXPECT_TRUE(runtime.PackUsesNewHash());
    EXPECT_EQ(runtime.ResolveAndMaybeDump(t3Req), nullptr);
    ASSERT_NE(runtime.ResolveAndMaybeDump(t1Req), nullptr);
}

TEST_F(Sm3dlAzaharTexturePackTest, RootPackWithCategorySubfoldersIsSinglePack) {
    using namespace Sm3dl::Renderer;

    const auto loadDir = Root / "categorized_pack";
    const auto uiDir = loadDir / "UI";
    const auto worldDir = loadDir / "World";
    std::filesystem::create_directories(uiDir);
    std::filesystem::create_directories(worldDir);

    {
        std::ofstream packJson(loadDir / "pack.json");
        packJson << nlohmann::json{
            {"name", "Unified Pack"},
            {"options", {{"use_new_hash", true}, {"flip_png_files", true}}},
        };
    }

    const std::vector<uint8_t> uiNative(8U * 8U * 4U, 0x31U);
    const std::vector<uint8_t> worldNative(8U * 8U * 4U, 0x62U);
    const uint64_t uiHash = AzaharCityHash64(uiNative);
    const uint64_t worldHash = AzaharCityHash64(worldNative);
    const std::vector<uint8_t> rgba(8U * 8U * 4U, 200U);

    WriteAzaharTexturePng(uiDir / MakeAzaharTextureFilename(8U, 8U, uiHash, 0U, 0U), 8U, 8U, rgba);
    WriteAzaharTexturePng(worldDir / MakeAzaharTextureFilename(8U, 8U, worldHash, 0U, 0U), 8U, 8U, rgba);

    AzaharTexturePackRuntime runtime;
    runtime.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = loadDir,
    });
    runtime.WaitForPendingLoads();

    const auto packs = runtime.DiscoveredPacks();
    ASSERT_EQ(packs.size(), 1U);
    EXPECT_EQ(packs[0].Id, ".");
    EXPECT_EQ(packs[0].DisplayName, "Unified Pack");
    EXPECT_EQ(packs[0].TextureCount, 2U);
    EXPECT_TRUE(packs[0].Enabled);
    EXPECT_NE(runtime.ResolveAndMaybeDump({8U, 8U, 0U, 0U, uiNative, {}}), nullptr);
    EXPECT_NE(runtime.ResolveAndMaybeDump({8U, 8U, 0U, 0U, worldNative, {}}), nullptr);
}

TEST_F(Sm3dlAzaharTexturePackTest, NoPackJsonModernHashPriorityAndReadmeName) {
    using namespace Sm3dl::Renderer;
    const auto loadDir = Root / "no_pack_json_modern_priority";
    const auto uiPackDir = loadDir / "0004000000053F00";
    const auto worldPackDir = loadDir / "WorldPack";
    std::filesystem::create_directories(uiPackDir);
    std::filesystem::create_directories(worldPackDir);

    // No pack.json in UI pack (only README.txt), yet its PNGs use modern format-9 hashes.
    {
        std::ofstream readme(uiPackDir / "README.txt");
        readme << "Thank you for downloading Super Mario 3D Land HD UI Pack v2.0!\n";
    }
    {
        std::ofstream packJson(worldPackDir / "pack.json");
        packJson << nlohmann::json{
            {"name", "World HD Pack"},
            {"options", {{"use_new_hash", true}, {"flip_png_files", true}}},
        };
    }

    const std::vector<uint8_t> rawLa4(8U * 8U, 0x5AU);
    const std::vector<uint8_t> decodedRgba(8U * 8U * 4U, 0x77U);
    const uint64_t modernHash = AzaharCityHash64(rawLa4);

    const std::vector<uint8_t> uiColor(8U * 8U * 4U, 240U);
    const std::vector<uint8_t> worldColor(8U * 8U * 4U, 60U);
    WriteAzaharTexturePng(uiPackDir / MakeAzaharTextureFilename(8U, 8U, modernHash, 9U, 0U), 8U, 8U, uiColor);
    WriteAzaharTexturePng(worldPackDir / MakeAzaharTextureFilename(8U, 8U, modernHash, 9U, 0U), 8U, 8U, worldColor);

    AzaharTexturePackRuntime runtime;
    runtime.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = loadDir,
    });
    runtime.WaitForPendingLoads();

    const auto packs = runtime.DiscoveredPacks();
    ASSERT_EQ(packs.size(), 2U);
    EXPECT_EQ(packs[0].Id, "0004000000053F00");
    EXPECT_EQ(packs[0].DisplayName, "Super Mario 3D Land HD UI Pack v2.0");
    EXPECT_EQ(packs[1].Id, "WorldPack");
    EXPECT_EQ(packs[1].DisplayName, "World HD Pack");

    const AzaharTextureRequest req{8U, 8U, 9U, 0U, rawLa4, decodedRgba};
    // Priority 0 (UI pack, no pack.json) overrides Priority 1 (World pack, pack.json use_new_hash:true).
    const auto uiWins = runtime.ResolveAndMaybeDump(req);
    ASSERT_NE(uiWins, nullptr);
    EXPECT_EQ(*uiWins->Rgba8, uiColor);
    EXPECT_TRUE(uiWins->UseNewHash);

    // Promote WorldPack above UI pack: WorldPack now wins cleanly.
    runtime.SetPackPreferences({{"WorldPack", true}, {"0004000000053F00", true}});
    runtime.WaitForPendingLoads();
    const auto worldWins = runtime.ResolveAndMaybeDump(req);
    ASSERT_NE(worldWins, nullptr);
    EXPECT_EQ(*worldWins->Rgba8, worldColor);

    // Promote UI pack (no pack.json) BACK above WorldPack while WorldPack stays enabled:
    // cached WorldPack entry must be evicted and UI pack must win again.
    runtime.SetPackPreferences({{"0004000000053F00", true}, {"WorldPack", true}});
    runtime.WaitForPendingLoads();
    const auto uiWinsAgain = runtime.ResolveAndMaybeDump(req);
    ASSERT_NE(uiWinsAgain, nullptr);
    EXPECT_EQ(*uiWinsAgain->Rgba8, uiColor);
    EXPECT_TRUE(uiWinsAgain->UseNewHash);

    // Disable WorldPack: UI pack still matches modern hash on its own.
    runtime.SetPackPreferences({{"WorldPack", false}, {"0004000000053F00", true}});
    runtime.WaitForPendingLoads();
    const auto uiSolo = runtime.ResolveAndMaybeDump(req);
    ASSERT_NE(uiSolo, nullptr);
    EXPECT_EQ(*uiSolo->Rgba8, uiColor);
}

TEST_F(Sm3dlAzaharTexturePackTest, PackToggleReusesScanAndKeepsUnchangedSources) {
    using namespace Sm3dl::Renderer;
    const auto loadDir = Root / "toggle_reuses_scan";
    const auto uiPackDir = loadDir / "UiPack";
    const auto worldPackDir = loadDir / "WorldPack";
    std::filesystem::create_directories(uiPackDir);
    std::filesystem::create_directories(worldPackDir);
    for (const auto& dir : {uiPackDir, worldPackDir}) {
        std::ofstream packJson(dir / "pack.json");
        packJson << nlohmann::json{
            {"name", dir.filename().string()},
            {"options", {{"use_new_hash", true}, {"flip_png_files", true}}},
        };
    }
    // world: only in WorldPack. shared: in both (UiPack listed first wins).
    const std::vector<uint8_t> worldNative(8U * 8U, 0x11U);
    const std::vector<uint8_t> sharedNative(8U * 8U, 0x22U);
    const std::vector<uint8_t> worldColor(8U * 8U * 4U, 60U);
    const std::vector<uint8_t> sharedUiColor(8U * 8U * 4U, 240U);
    const std::vector<uint8_t> sharedWorldColor(8U * 8U * 4U, 120U);
    const uint64_t worldHash = AzaharCityHash64(worldNative);
    const uint64_t sharedHash = AzaharCityHash64(sharedNative);
    WriteAzaharTexturePng(worldPackDir / MakeAzaharTextureFilename(8U, 8U, worldHash, 9U, 0U), 8U, 8U, worldColor);
    WriteAzaharTexturePng(uiPackDir / MakeAzaharTextureFilename(8U, 8U, sharedHash, 9U, 0U), 8U, 8U, sharedUiColor);
    WriteAzaharTexturePng(worldPackDir / MakeAzaharTextureFilename(8U, 8U, sharedHash, 9U, 0U), 8U, 8U,
                          sharedWorldColor);

    AzaharTexturePackRuntime runtime;
    runtime.SetPackPreferences({{"UiPack", true}, {"WorldPack", true}});
    runtime.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = loadDir,
    });
    runtime.WaitForPendingLoads();
    EXPECT_EQ(runtime.Snapshot().IndexScanReuses, 0U);

    AzaharTextureRequest worldReq{8U, 8U, 9U, 0U, worldNative, {}};
    AzaharTextureRequest sharedReq{8U, 8U, 9U, 0U, sharedNative, {}};
    const auto world = runtime.ResolveAndMaybeDump(worldReq);
    const auto sharedUi = runtime.ResolveAndMaybeDump(sharedReq);
    ASSERT_NE(world, nullptr);
    ASSERT_NE(sharedUi, nullptr);
    EXPECT_EQ(*world->Rgba8, worldColor);
    EXPECT_EQ(*sharedUi->Rgba8, sharedUiColor);
    EXPECT_NE(world->SourceId, 0U);
    EXPECT_NE(sharedUi->SourceId, 0U);
    EXPECT_NE(world->SourceId, sharedUi->SourceId);

    // A request that names no loaded source is never answered Unchanged.
    EXPECT_NE(runtime.ResolveOrQueue(worldReq).State, AzaharTextureResolveState::Unchanged);

    // Turn UiPack off: the folder is not walked again, the texture that only
    // WorldPack has keeps its source, and the shared one changes source.
    runtime.SetPackPreferences({{"UiPack", false}, {"WorldPack", true}});
    runtime.WaitForPendingLoads();
    EXPECT_EQ(runtime.Snapshot().IndexScanReuses, 1U);
    const size_t pendingBefore = runtime.Snapshot().PendingLoads;
    worldReq.LoadedSourceId = world->SourceId;
    const auto worldKept = runtime.ResolveOrQueue(worldReq);
    EXPECT_EQ(worldKept.State, AzaharTextureResolveState::Unchanged);
    EXPECT_EQ(worldKept.Replacement, nullptr);
    EXPECT_EQ(runtime.Snapshot().PendingLoads, pendingBefore);
    sharedReq.LoadedSourceId = sharedUi->SourceId;
    EXPECT_NE(runtime.ResolveOrQueue(sharedReq).State, AzaharTextureResolveState::Unchanged);
    runtime.WaitForPendingLoads();
    const auto sharedWorld = runtime.ResolveOrQueue(sharedReq);
    ASSERT_EQ(sharedWorld.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(sharedWorld.Replacement, nullptr);
    EXPECT_EQ(*sharedWorld.Replacement->Rgba8, sharedWorldColor);
    EXPECT_NE(sharedWorld.Replacement->SourceId, sharedUi->SourceId);

    // Turn UiPack back on: again no walk, and the shared texture returns to
    // the source it had at first (the same id as before).
    runtime.SetPackPreferences({{"UiPack", true}, {"WorldPack", true}});
    runtime.WaitForPendingLoads();
    EXPECT_EQ(runtime.Snapshot().IndexScanReuses, 2U);
    sharedReq.LoadedSourceId = sharedUi->SourceId;
    EXPECT_EQ(runtime.ResolveOrQueue(sharedReq).State, AzaharTextureResolveState::Unchanged);
    EXPECT_EQ(runtime.ResolveOrQueue(worldReq).State, AzaharTextureResolveState::Unchanged);

    // Another downscale is another decode of the same file.
    runtime.SetDownscaleShift(1U);
    EXPECT_NE(runtime.ResolveOrQueue(worldReq).State, AzaharTextureResolveState::Unchanged);
    runtime.WaitForPendingLoads();
    runtime.SetDownscaleShift(0U);
    EXPECT_EQ(runtime.ResolveOrQueue(worldReq).State, AzaharTextureResolveState::Unchanged);

    // Reload walks the folder again (the files may have changed): a pack
    // added since is found, and nothing passes as unchanged against the scan
    // before it.
    const auto extraPackDir = loadDir / "ExtraPack";
    std::filesystem::create_directories(extraPackDir);
    {
        std::ofstream packJson(extraPackDir / "pack.json");
        packJson << nlohmann::json{
            {"name", "ExtraPack"},
            {"options", {{"use_new_hash", true}, {"flip_png_files", true}}},
        };
    }
    const std::vector<uint8_t> extraNative(8U * 8U, 0x33U);
    WriteAzaharTexturePng(extraPackDir / MakeAzaharTextureFilename(8U, 8U, AzaharCityHash64(extraNative), 9U, 0U),
                          8U, 8U, worldColor);
    runtime.SetPackPreferences({{"WorldPack", true}, {"UiPack", true}});
    runtime.WaitForPendingLoads();
    EXPECT_EQ(runtime.DiscoveredPacks().size(), 2U);
    const size_t reusesBeforeReload = runtime.Snapshot().IndexScanReuses;
    runtime.Reload();
    runtime.WaitForPendingLoads();
    EXPECT_EQ(runtime.Snapshot().IndexScanReuses, reusesBeforeReload);
    EXPECT_EQ(runtime.DiscoveredPacks().size(), 3U);
    EXPECT_NE(runtime.ResolveOrQueue(worldReq).State, AzaharTextureResolveState::Unchanged);
    runtime.WaitForPendingLoads();
    const auto worldReloaded = runtime.ResolveOrQueue(worldReq);
    ASSERT_EQ(worldReloaded.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(worldReloaded.Replacement, nullptr);
    EXPECT_NE(worldReloaded.Replacement->SourceId, world->SourceId);
    EXPECT_EQ(*worldReloaded.Replacement->Rgba8, worldColor);
}

TEST_F(Sm3dlAzaharTexturePackTest, LockFreeProgressAtomicsAndMixedModernPriorityOverLegacy) {
    using namespace Sm3dl::Renderer;

    const auto loadDir = Root / "lockfree_mixed_packs";
    const auto modernPackDir = loadDir / "AlphaModern";
    const auto legacyPackDir = loadDir / "BetaLegacy";
    std::filesystem::create_directories(modernPackDir);
    std::filesystem::create_directories(legacyPackDir);

    // AlphaModern has pack.json with use_new_hash: true (priority #1);
    // BetaLegacy has no pack.json (legacy defaults, priority #2).
    {
        std::ofstream packJson(modernPackDir / "pack.json");
        packJson << nlohmann::json{
            {"name", "Modern Priority Pack"},
            {"options", {{"use_new_hash", true}, {"flip_png_files", true}}},
        };
    }

    // Shared texture (format 0 RGBA8): present in both Modern (#1) and Legacy (#2).
    std::vector<uint8_t> sharedNative(8U * 8U * 4U, 0U);
    std::vector<uint8_t> sharedRgba(8U * 8U * 4U, 0U);
    for (size_t i = 0U; i < sharedNative.size(); ++i) {
        sharedNative[i] = static_cast<uint8_t>((i * 31U + 11U) & 0xFFU);
        sharedRgba[i] = static_cast<uint8_t>((i * 7U + 5U) & 0xFFU);
    }
    const AzaharTextureRequest sharedReq{8U, 8U, 0U, 0U, sharedNative, sharedRgba};
    const uint64_t sharedModernHash = ComputeAzaharTextureHash(sharedReq, true);
    const uint64_t sharedLegacyHash = ComputeAzaharTextureHash(sharedReq, false);
    ASSERT_NE(sharedModernHash, sharedLegacyHash);

    // Legacy-only compressed texture (format 12 ETC1): requires mip-0 NativeRgba8.
    std::vector<uint8_t> legacyOnlyNative(32U, 0x6CU);
    std::vector<uint8_t> legacyOnlyRgba(8U * 8U * 4U, 0U);
    for (size_t i = 0U; i < legacyOnlyRgba.size(); ++i) {
        legacyOnlyRgba[i] = static_cast<uint8_t>((i * 19U + 13U) & 0xFFU);
    }
    const AzaharTextureRequest legacyOnlyReq{8U, 8U, 12U, 0U, legacyOnlyNative, legacyOnlyRgba};
    const uint64_t legacyOnlyHash = ComputeAzaharTextureHash(legacyOnlyReq, false);

    const auto makeSolid = [](uint8_t r, uint8_t g, uint8_t b) {
        std::vector<uint8_t> out(8U * 8U * 4U, 0U);
        for (size_t i = 0U; i < out.size(); i += 4U) {
            out[i + 0U] = r;
            out[i + 1U] = g;
            out[i + 2U] = b;
            out[i + 3U] = 255U;
        }
        return out;
    };
    const auto modernColor = makeSolid(40U, 220U, 90U);
    const auto legacySharedColor = makeSolid(230U, 110U, 30U);
    const auto legacyOnlyColor = makeSolid(180U, 60U, 240U);

    WriteAzaharTexturePng(modernPackDir / MakeAzaharTextureFilename(8U, 8U, sharedModernHash, 0U, 0U),
                          8U, 8U, modernColor);
    WriteAzaharTexturePng(legacyPackDir / MakeAzaharTextureFilename(8U, 8U, sharedLegacyHash, 0U, 0U),
                          8U, 8U, legacySharedColor);
    WriteAzaharTexturePng(legacyPackDir / MakeAzaharTextureFilename(8U, 8U, legacyOnlyHash, 12U, 0U),
                          8U, 8U, legacyOnlyColor);

    AzaharTexturePackRuntime runtime;
    EXPECT_FALSE(runtime.PackHasLegacyTextures());
    EXPECT_EQ(runtime.LoadedTexturesCount(), 0U);
    EXPECT_FALSE(runtime.HasPendingLoads());

    runtime.SetPackPreferences({{"AlphaModern", true}, {"BetaLegacy", true}});
    runtime.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = loadDir,
    });
    runtime.WaitForPendingLoads();

    ASSERT_TRUE(runtime.IsIndexReady());
    EXPECT_TRUE(runtime.HasIndexedTextures());
    EXPECT_TRUE(runtime.PackHasLegacyTextures());
    EXPECT_FALSE(runtime.PackUsesNewHash());
    // Deko3D fast-path guard must stay false while any legacy pack is active.
    EXPECT_FALSE(runtime.PackUsesNewHash() && !runtime.PackHasLegacyTextures());
    EXPECT_EQ(runtime.LoadedTexturesCount(), 0U);
    EXPECT_FALSE(runtime.HasPendingLoads());

    // Priority #1 (AlphaModern) wins on the shared texture.
    const auto sharedRepl = runtime.ResolveAndMaybeDump(sharedReq);
    ASSERT_NE(sharedRepl, nullptr);
    ASSERT_NE(sharedRepl->Rgba8, nullptr);
    EXPECT_EQ(*sharedRepl->Rgba8, modernColor);
    EXPECT_TRUE(sharedRepl->UseNewHash);
    EXPECT_EQ(runtime.LoadedTexturesCount(), 1U);
    EXPECT_EQ(runtime.LoadedTexturesCount(), runtime.Snapshot().LoadedTextures);
    EXPECT_FALSE(runtime.HasPendingLoads());

    // Priority #2 (BetaLegacy) resolves its unique ETC1 texture when NativeRgba8 is provided.
    const auto legacyRepl = runtime.ResolveAndMaybeDump(legacyOnlyReq);
    ASSERT_NE(legacyRepl, nullptr);
    ASSERT_NE(legacyRepl->Rgba8, nullptr);
    EXPECT_EQ(*legacyRepl->Rgba8, legacyOnlyColor);
    EXPECT_FALSE(legacyRepl->UseNewHash);
    EXPECT_EQ(runtime.LoadedTexturesCount(), 2U);
    EXPECT_EQ(runtime.LoadedTexturesCount(), runtime.Snapshot().LoadedTextures);
    EXPECT_FALSE(runtime.HasPendingLoads());

    // Releasing a cached replacement updates LoadedTexturesCount() atomically.
    runtime.ReleaseCachedReplacement(sharedModernHash);
    EXPECT_EQ(runtime.LoadedTexturesCount(), 1U);
    EXPECT_EQ(runtime.LoadedTexturesCount(), runtime.Snapshot().LoadedTextures);

    // Live downscale shift clears replacement cache and zeroes LoadedTexturesCount().
    runtime.SetDownscaleShift(1U);
    EXPECT_EQ(runtime.LoadedTexturesCount(), 0U);
    EXPECT_EQ(runtime.LoadedTexturesCount(), runtime.Snapshot().LoadedTextures);
    EXPECT_FALSE(runtime.HasPendingLoads());

    // Disabling BetaLegacy flips PackHasLegacyTextures() to false and enables
    // the modern-only fast path (PackUsesNewHash() && !PackHasLegacyTextures()).
    runtime.SetPackPreferences({{"AlphaModern", true}, {"BetaLegacy", false}});
    runtime.WaitForPendingLoads();
    EXPECT_FALSE(runtime.PackHasLegacyTextures());
    EXPECT_TRUE(runtime.PackUsesNewHash());
    EXPECT_TRUE(runtime.PackUsesNewHash() && !runtime.PackHasLegacyTextures());
    EXPECT_EQ(runtime.LoadedTexturesCount(), 0U);
    EXPECT_FALSE(runtime.HasPendingLoads());

    const auto modernOnlyRepl = runtime.ResolveAndMaybeDump({8U, 8U, 0U, 0U, sharedNative, {}});
    ASSERT_NE(modernOnlyRepl, nullptr);
    EXPECT_EQ(*modernOnlyRepl->Rgba8, modernColor);
    EXPECT_EQ(runtime.LoadedTexturesCount(), 1U);
    EXPECT_FALSE(runtime.HasPendingLoads());
}

TEST_F(Sm3dlAzaharTexturePackTest, CompactFormatClassificationDownscaleAndAsyncRetire) {
    using namespace Sm3dl::Renderer;
    // 1. Direct classifier & packer coverage for all 5 pixel formats.
    const std::vector<uint8_t> pureAlpha = {
        0, 0, 0, 12,  0, 0, 0, 200,
        0, 0, 0, 80,  0, 0, 0, 255,
    };
    EXPECT_EQ(ClassifyRgba8CompactFormat(pureAlpha), AzaharTexturePixelFormat::R8Alpha);
    std::vector<uint8_t> packed;
    CompactRgba8ToFormat(pureAlpha, AzaharTexturePixelFormat::R8Alpha, packed);
    EXPECT_EQ(packed, (std::vector<uint8_t>{12, 200, 80, 255}));

    const std::vector<uint8_t> whiteAlpha = {
        255, 255, 255, 0,   255, 255, 255, 100,
        255, 255, 255, 200, 255, 255, 255, 255,
    };
    EXPECT_EQ(ClassifyRgba8CompactFormat(whiteAlpha), AzaharTexturePixelFormat::R8WhiteAlpha);
    CompactRgba8ToFormat(whiteAlpha, AzaharTexturePixelFormat::R8WhiteAlpha, packed);
    EXPECT_EQ(packed, (std::vector<uint8_t>{0, 100, 200, 255}));

    const std::vector<uint8_t> luminance = {
        10, 10, 10, 255, 50, 50, 50, 255,
        90, 90, 90, 255, 130, 130, 130, 255,
    };
    EXPECT_EQ(ClassifyRgba8CompactFormat(luminance), AzaharTexturePixelFormat::R8Luminance);
    CompactRgba8ToFormat(luminance, AzaharTexturePixelFormat::R8Luminance, packed);
    EXPECT_EQ(packed, (std::vector<uint8_t>{10, 50, 90, 130}));

    const std::vector<uint8_t> lumAlpha = {
        0, 0, 0, 0,       255, 255, 255, 255,
        128, 128, 128, 64, 64, 64, 64, 192,
    };
    EXPECT_EQ(ClassifyRgba8CompactFormat(lumAlpha), AzaharTexturePixelFormat::Rg8LuminanceAlpha);
    CompactRgba8ToFormat(lumAlpha, AzaharTexturePixelFormat::Rg8LuminanceAlpha, packed);
    EXPECT_EQ(packed, (std::vector<uint8_t>{0, 0, 255, 255, 128, 64, 64, 192}));

    const std::vector<uint8_t> colored = {
        10, 20, 30, 255, 10, 10, 10, 255,
    };
    EXPECT_EQ(ClassifyRgba8CompactFormat(colored), AzaharTexturePixelFormat::Rgba8);

    // Alpha-only native textures (A4/A8) ignore RGB on fully transparent pixels (a==0)
    // so white-glyph font PNGs exported with black transparent background compact to R8WhiteAlpha.
    const std::vector<uint8_t> alphaOnlyWhiteOnBlackBg = {
        0, 0, 0, 0, 255, 255, 255, 128, 255, 255, 255, 255,
    };
    EXPECT_EQ(ClassifyRgba8CompactFormat(alphaOnlyWhiteOnBlackBg, false),
              AzaharTexturePixelFormat::Rg8LuminanceAlpha);
    EXPECT_EQ(ClassifyRgba8CompactFormat(alphaOnlyWhiteOnBlackBg, true),
              AzaharTexturePixelFormat::R8WhiteAlpha);
    const std::vector<uint8_t> alphaOnlyColoredGlyph = {
        0, 0, 0, 0, 255, 200, 0, 255,
    };
    EXPECT_EQ(ClassifyRgba8CompactFormat(alphaOnlyColoredGlyph, true),
              AzaharTexturePixelFormat::Rgba8);

    // 2. R8 and RG8 rounded 2x2 downscale parity with DownscaleRgba8Half.
    std::vector<uint8_t> r8Down(1U);
    DownscaleR8Half(std::vector<uint8_t>{10, 50, 90, 130}.data(), 2U, 2U, r8Down.data());
    EXPECT_EQ(r8Down[0], 70U);

    std::vector<uint8_t> rg8Down(2U);
    DownscaleRg8Half(std::vector<uint8_t>{0, 0, 255, 255, 128, 64, 64, 192}.data(), 2U, 2U, rg8Down.data());
    EXPECT_EQ(rg8Down[0], static_cast<uint8_t>((0 + 255 + 128 + 64 + 2) >> 2));
    EXPECT_EQ(rg8Down[1], static_cast<uint8_t>((0 + 255 + 64 + 192 + 2) >> 2));

    // 3. End-to-end runtime decode with CompactFormats=true + mipmaps + RetireReplacement.
    const auto packDir = Root / "compact_pack";
    std::filesystem::create_directories(packDir);
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << R"({"options":{"use_new_hash":true,"flip_png_files":true}})";
    }

    const std::vector<uint8_t> nativeAlpha(8U * 8U * 4U, 0x11U);
    const std::vector<uint8_t> nativeColor(8U * 8U * 4U, 0x22U);
    const uint64_t alphaHash = ComputeAzaharTextureHash({8U, 8U, 0U, 0U, nativeAlpha, {}}, true);
    const uint64_t colorHash = ComputeAzaharTextureHash({8U, 8U, 0U, 0U, nativeColor, {}}, true);

    std::vector<uint8_t> pngAlpha(16U * 16U * 4U, 0U);
    for (size_t i = 0U; i < 16U * 16U; ++i) {
        pngAlpha[i * 4U + 3U] = static_cast<uint8_t>((i * 7U) & 0xFFU);
    }
    std::vector<uint8_t> pngColor(16U * 16U * 4U, 0U);
    for (size_t i = 0U; i < 16U * 16U; ++i) {
        pngColor[i * 4U + 0U] = 200U;
        pngColor[i * 4U + 1U] = 40U;
        pngColor[i * 4U + 2U] = 10U;
        pngColor[i * 4U + 3U] = 255U;
    }
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(8U, 8U, alphaHash, 0U, 0U), 16U, 16U, pngAlpha);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(8U, 8U, colorHash, 0U, 0U), 16U, 16U, pngColor);

    AzaharTexturePackRuntime runtime;
    runtime.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .CompactFormats = true,
        .LoadDirectory = packDir,
    });
    runtime.WaitForPendingLoads();

    auto alphaRepl = runtime.ResolveAndMaybeDump({8U, 8U, 0U, 0U, nativeAlpha, {}});
    ASSERT_NE(alphaRepl, nullptr);
    EXPECT_EQ(alphaRepl->Format, AzaharTexturePixelFormat::R8Alpha);
    EXPECT_EQ(alphaRepl->BytesPerPixel(), 1U);
    EXPECT_EQ(alphaRepl->Rgba8, nullptr);
    EXPECT_EQ(alphaRepl->BasePixelSpan().size(), 16U * 16U);
    EXPECT_EQ(alphaRepl->MipLevelCount(), 5U);
    ASSERT_NE(alphaRepl->ExtraMipsPtr(), nullptr);
    EXPECT_EQ((*alphaRepl->ExtraMipsPtr())[0].size(), 8U * 8U);

    auto colorRepl = runtime.ResolveAndMaybeDump({8U, 8U, 0U, 0U, nativeColor, {}});
    ASSERT_NE(colorRepl, nullptr);
    EXPECT_EQ(colorRepl->Format, AzaharTexturePixelFormat::Rgba8);
    EXPECT_EQ(colorRepl->BytesPerPixel(), 4U);
    EXPECT_EQ(colorRepl->CompactPixels, nullptr);
    EXPECT_EQ(colorRepl->BasePixelSpan().size(), 16U * 16U * 4U);
    EXPECT_EQ(colorRepl->MipLevelCount(), 5U);

    // RetireReplacement evicts cache entry and drops caller shared_ptr on worker.
    std::weak_ptr<const AzaharTextureReplacement> weakAlpha = alphaRepl;
    runtime.RetireReplacement(alphaHash, std::move(alphaRepl));
    EXPECT_EQ(alphaRepl, nullptr);
    EXPECT_EQ(runtime.LoadedTexturesCount(), 1U);
    runtime.WaitForPendingLoads();
    for (int spin = 0; spin < 50 && !weakAlpha.expired(); ++spin) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_TRUE(weakAlpha.expired());
}

TEST_F(Sm3dlAzaharTexturePackTest, RestoresOmittedGlyphsInCustomAlphaFontAtlasFromNativeBytes) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "alpha_glyph_fallback";
    std::filesystem::create_directories(packDir);

    // Build a 32x32 PICA A4 (format 11, 4bpp Morton 8x8 tiled) native texture
    // containing two 6x6 solid glyphs:
    //   Glyph A at [2..7, 2..7]   (present in HD pack with custom distinct alpha=200)
    //   Glyph B at [18..23, 18..23] (100% blank in HD pack -> must be restored!)
    constexpr uint16_t kW = 32U;
    constexpr uint16_t kH = 32U;
    std::vector<uint8_t> nativeA4((kW * kH) / 2U, 0U);
    const auto morton8 = [](uint32_t x, uint32_t y) noexcept {
        return ((x & 1U) << 0U) | ((y & 1U) << 1U) | ((x & 2U) << 1U) | ((y & 2U) << 2U) | ((x & 4U) << 2U) |
               ((y & 4U) << 3U);
    };
    const auto setNativeA4 = [&](uint32_t x, uint32_t y, uint8_t nib) {
        const uint32_t px = ((y / 8U) * (kW / 8U) + (x / 8U)) * 64U + morton8(x & 7U, y & 7U);
        uint8_t& byte = nativeA4[px >> 1U];
        if ((px & 1U) != 0U) {
            byte = static_cast<uint8_t>((byte & 0x0FU) | ((nib & 0x0FU) << 4U));
        } else {
            byte = static_cast<uint8_t>((byte & 0xF0U) | (nib & 0x0FU));
        }
    };
    for (uint32_t y = 2U; y < 8U; ++y) {
        for (uint32_t x = 2U; x < 8U; ++x) {
            setNativeA4(x, y, 0xFU);
        }
    }
    for (uint32_t y = 18U; y < 24U; ++y) {
        for (uint32_t x = 18U; x < 24U; ++x) {
            setNativeA4(x, y, 0xFU);
        }
    }

    // Build a 2x (64x64) HD R8Alpha-style PNG (RGB=0) containing ONLY Glyph A
    // with alpha=200 and leaving Glyph B completely transparent (alpha=0).
    constexpr uint32_t kHdW = 64U;
    constexpr uint32_t kHdH = 64U;
    std::vector<uint8_t> hdRgba(kHdW * kHdH * 4U, 0U);
    for (uint32_t y = 4U; y < 16U; ++y) {
        for (uint32_t x = 4U; x < 16U; ++x) {
            hdRgba[(y * kHdW + x) * 4U + 3U] = 200U;
        }
    }

    const uint64_t hash = AzaharCityHash64(nativeA4);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(kW, kH, hash, 11U, 0U), kHdW, kHdH, hdRgba);
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }

    AzaharTexturePackRuntime runtime;
    runtime.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = false,
        .CompactFormats = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    runtime.WaitForPendingLoads();

    const auto repl = runtime.ResolveAndMaybeDump({kW, kH, 11U, 0U, nativeA4, {}});
    ASSERT_NE(repl, nullptr);
    // Compact format must stay R8Alpha (1 byte/pixel) after restoring Glyph B.
    EXPECT_EQ(repl->Format, AzaharTexturePixelFormat::R8Alpha);
    EXPECT_EQ(repl->Width, kHdW);
    EXPECT_EQ(repl->Height, kHdH);
    const auto base = repl->BasePixelSpan();
    ASSERT_EQ(base.size(), static_cast<size_t>(kHdW) * kHdH);
    // Glyph A must remain untouched at its exact custom HD alpha=200.
    EXPECT_EQ(base[10U * kHdW + 10U], 200U);
    // Glyph B center (native 20,20 -> HD 40,40) must now be restored opaque!
    EXPECT_GE(base[40U * kHdW + 40U], 240U);
    // Empty background (native 2,28 -> HD 4,56) must stay completely transparent.
    EXPECT_EQ(base[56U * kHdW + 4U], 0U);
}

TEST_F(Sm3dlAzaharTexturePackTest, AlphaOnlyCompactToleratesFringeAndChromaJitterAndSyncWaitResolves) {
    using namespace Sm3dl::Renderer;
    // Low-alpha unpremultiply magenta fringe (255,0,255,a=1) and slight near-black
    // upscaler chroma jitter (12,13,12,a=212) must still compact to R8Alpha for
    // alpha-only native formats (A4/A8), while preserving exact classification for
    // non-alpha-only formats.
    const std::vector<uint8_t> noisyAlphaFont = {
        255U, 0U,   255U, 1U,   // low-alpha fringe garbage
        255U, 255U, 255U, 0U,   // transparent white background
        12U,  13U,  12U,  212U, // slight AI upscaler chroma jitter on dark stroke
        0U,   0U,   0U,   255U, // pure black opaque glyph core
    };
    EXPECT_EQ(ClassifyRgba8CompactFormat(noisyAlphaFont, /*alphaOnlyNative=*/true),
              AzaharTexturePixelFormat::R8Alpha);
    EXPECT_EQ(ClassifyRgba8CompactFormat(noisyAlphaFont, /*alphaOnlyNative=*/false),
              AzaharTexturePixelFormat::Rgba8);

    // Near-white alpha-only strokes with tiny chroma noise compact to R8WhiteAlpha.
    const std::vector<uint8_t> noisyWhiteFont = {
        255U, 0U,   255U, 5U,
        250U, 252U, 248U, 220U,
        255U, 255U, 255U, 255U,
    };
    EXPECT_EQ(ClassifyRgba8CompactFormat(noisyWhiteFont, /*alphaOnlyNative=*/true),
              AzaharTexturePixelFormat::R8WhiteAlpha);

    // PrioritizeFront + SyncWaitMs must resolve an indexed UI replacement on the
    // very first ResolveOrQueue call without returning Pending.
    const auto packDir = Root / "sync_ui_pack";
    std::filesystem::create_directories(packDir);
    std::vector<uint8_t> nativeBytes(16U * 16U * 4U, 0x33U);
    const uint64_t hash = AzaharCityHash64(nativeBytes);
    std::vector<uint8_t> hdRgba(32U * 32U * 4U, 0xCCU);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hash, 0U, 0U), 32U, 32U, hdRgba);
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }
    AzaharTexturePackRuntime runtime;
    runtime.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .CompactFormats = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    runtime.WaitForPendingLoads();
    runtime.SetPreferSyncUiPackDecode(true);
    EXPECT_TRUE(runtime.PreferSyncUiPackDecode());
    const auto resolved = runtime.ResolveOrQueue({
        .Width = 16U,
        .Height = 16U,
        .NativeFormat = 0U,
        .MipLevel = 0U,
        .NativeBytes = nativeBytes,
        .PrioritizeFront = true,
        .SyncWaitMs = 500U,
    });
    EXPECT_EQ(resolved.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(resolved.Replacement, nullptr);
    EXPECT_EQ(resolved.Replacement->Width, 32U);
    EXPECT_GE(resolved.Replacement->MipLevelCount(), 3U);

    // Switch texture-pack workers must stay strictly below Render (0x2D) even
    // during boot prewarm, and at time-sliced 0x3B during live menus/gameplay.
    EXPECT_GT(ResolveSwitchTexturePackWorkerPriority(true), 0x2D);
    EXPECT_EQ(ResolveSwitchTexturePackWorkerPriority(true), 0x2E);
    EXPECT_EQ(ResolveSwitchTexturePackWorkerPriority(false), 0x3B);
}

TEST_F(Sm3dlAzaharTexturePackTest, BootPrewarmSyncWaitGatingAndManifestUnionPersistence) {
    using namespace Sm3dl::Renderer;

    const auto packDir = Root / "prewarm_union_pack";
    const auto manifestPath = Root / "pack_boot_prewarm.txt";
    std::filesystem::create_directories(packDir);
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }

    const std::vector<uint8_t> nativeA(16U * 16U * 4U, 0x41U);
    const std::vector<uint8_t> nativeB(16U * 16U * 4U, 0x42U);
    const std::vector<uint8_t> nativeC(16U * 16U * 4U, 0x43U);
    const uint64_t hashA = AzaharCityHash64(nativeA);
    const uint64_t hashB = AzaharCityHash64(nativeB);
    const uint64_t hashC = AzaharCityHash64(nativeC);
    const std::vector<uint8_t> hdRgba(32U * 32U * 4U, 0xEEU);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashA, 0U, 0U), 32U, 32U, hdRgba);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashB, 0U, 0U), 32U, 32U, hdRgba);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashC, 0U, 0U), 32U, 32U, hdRgba);

    // Session 1: observe hashA (e.g. intro mural) during PreferSyncUiPackDecode,
    // then transition to gameplay to flush the boot-prewarm manifest.
    {
        AzaharTexturePackRuntime rt1;
        rt1.SetBootPrewarmSeeds({{AzaharBootPrewarmSeed{hashC, true, 16U, 16U, 0U}}});
        EXPECT_TRUE(rt1.IsBootPrewarmHash(hashC));
        EXPECT_FALSE(rt1.IsBootPrewarmHash(hashA));
        EXPECT_FALSE(rt1.IsBootPrewarmHash(hashB));
        rt1.Configure({
            .LoadCustomTextures = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .PrewarmCachePath = manifestPath,
        });
        rt1.WaitForPendingLoads();
        rt1.SetPreferSyncUiPackDecode(true);
        // Seeded hashC must resolve Ready under SyncWaitBootPrewarmOnly=true.
        const auto resC = rt1.ResolveOrQueue({
            .Width = 16U,
            .Height = 16U,
            .NativeFormat = 0U,
            .MipLevel = 0U,
            .NativeBytes = nativeC,
            .PrioritizeFront = true,
            .SyncWaitMs = 500U,
            .SyncWaitBootPrewarmOnly = true,
        });
        EXPECT_EQ(resC.State, AzaharTextureResolveState::Ready);
        // Observe hashA (unseeded on boot 1) with normal UI sync wait.
        const auto resA = rt1.ResolveOrQueue({
            .Width = 16U,
            .Height = 16U,
            .NativeFormat = 0U,
            .MipLevel = 0U,
            .NativeBytes = nativeA,
            .PrioritizeFront = true,
            .SyncWaitMs = 500U,
        });
        EXPECT_EQ(resA.State, AzaharTextureResolveState::Ready);
        rt1.SetPreferSyncUiPackDecode(false);
        rt1.WaitForPendingLoads();
    }
    ASSERT_TRUE(std::filesystem::exists(manifestPath));

    // Session 2: skip hashA (simulating skipped intro), observe only hashB.
    // Manifest must still recognize hashA as boot-prewarmed AND persist the union {A, B}.
    {
        AzaharTexturePackRuntime rt2;
        rt2.Configure({
            .LoadCustomTextures = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .PrewarmCachePath = manifestPath,
        });
        rt2.WaitForPendingLoads();
        EXPECT_TRUE(rt2.IsBootPrewarmHash(hashA));
        EXPECT_FALSE(rt2.IsBootPrewarmHash(hashB));
        rt2.SetPreferSyncUiPackDecode(true);
        const auto resB = rt2.ResolveOrQueue({
            .Width = 16U,
            .Height = 16U,
            .NativeFormat = 0U,
            .MipLevel = 0U,
            .NativeBytes = nativeB,
            .PrioritizeFront = true,
            .SyncWaitMs = 500U,
        });
        EXPECT_EQ(resB.State, AzaharTextureResolveState::Ready);
        rt2.SetPreferSyncUiPackDecode(false);
        rt2.WaitForPendingLoads();
    }

    // Session 3: both hashA (from session 1) and hashB (from session 2) are in the manifest.
    {
        AzaharTexturePackRuntime rt3;
        rt3.Configure({
            .LoadCustomTextures = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .PrewarmCachePath = manifestPath,
        });
        rt3.WaitForPendingLoads();
        EXPECT_TRUE(rt3.IsBootPrewarmHash(hashA));
        EXPECT_TRUE(rt3.IsBootPrewarmHash(hashB));
    }
}

} // namespace
