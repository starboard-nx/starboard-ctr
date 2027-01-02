#include "sm3dl/renderer/azahar_texture_pack.h"
#include "sm3dl/renderer/sbt_texture_cache.h"
#include "sm3dl/renderer/texture_color_transform.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_ui_plan.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

void WriteTextFile(const std::filesystem::path& path, std::string_view contents) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
}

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

    // Switch texture-pack workers must stay strictly below StepPrePrepare/PicaPlan (0x2E)
    // even during boot prewarm, and at time-sliced 0x3B during live menus/gameplay.
    EXPECT_GT(ResolveSwitchTexturePackWorkerPriority(true), 0x2E);
    EXPECT_EQ(ResolveSwitchTexturePackWorkerPriority(true), 0x32);
    EXPECT_EQ(ResolveSwitchTexturePackWorkerPriority(false), 0x3B);
    EXPECT_GT(ResolveSwitchTransitionDecodeWorkerPriority(true), ResolveSwitchTexturePackWorkerPriority(true));
    EXPECT_EQ(ResolveSwitchTransitionDecodeWorkerPriority(true), 0x34);
    EXPECT_EQ(ResolveSwitchTransitionDecodeWorkerPriority(false), 0x3B);
    EXPECT_FALSE(ShouldActivateSwitchTransitionDecodeAssist(false, false, false, 0U));
    EXPECT_FALSE(ShouldActivateSwitchTransitionDecodeAssist(false, false, false, 2U));
    EXPECT_TRUE(ShouldActivateSwitchTransitionDecodeAssist(false, false, false, kSwitchDemandAssistBacklogThreshold));
    EXPECT_TRUE(ShouldActivateSwitchTransitionDecodeAssist(true, false, false, 0U));
    EXPECT_TRUE(ShouldActivateSwitchTransitionDecodeAssist(false, true, false, 0U));
    EXPECT_TRUE(ShouldActivateSwitchTransitionDecodeAssist(false, false, true, 0U));
    EXPECT_EQ(runtime.PendingLoadsCount(), 0U);
    EXPECT_EQ(runtime.PendingDemandLoadsCount(), 0U);
    EXPECT_FALSE(runtime.TransitionCurtainDrainActive());
    runtime.SetTransitionCurtainDrainActive(true);
    EXPECT_TRUE(runtime.TransitionCurtainDrainActive());
    runtime.SetTransitionCurtainDrainActive(false);
    EXPECT_FALSE(runtime.TransitionCurtainDrainActive());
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

TEST_F(Sm3dlAzaharTexturePackTest, DownscalesOddDimensionsWithBothFlipModes) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "odd_downscale_pack";
    std::filesystem::create_directories(packDir);

    const std::vector<uint8_t> native(8U * 8U * 4U, 0x61U);
    const uint64_t hash = AzaharCityHash64(native);
    constexpr uint32_t kOddW = 65U;
    constexpr uint32_t kOddH = 35U;
    std::vector<uint8_t> rgba(kOddW * kOddH * 4U, 0U);
    for (size_t i = 0U; i < rgba.size(); i += 4U) {
        rgba[i + 0U] = 120U;
        rgba[i + 1U] = 160U;
        rgba[i + 2U] = 200U;
        rgba[i + 3U] = 255U;
    }
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(8U, 8U, hash, 0U, 0U), kOddW, kOddH, rgba);

    for (const bool flipPng : {true, false}) {
        {
            std::ofstream packJson(packDir / "pack.json");
            packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", flipPng}}}};
        }
        AzaharTexturePackRuntime runtime;
        runtime.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .DownscaleShift = 2U,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
        });
        const auto repl = runtime.ResolveAndMaybeDump({8U, 8U, 0U, 0U, native, {}});
        ASSERT_NE(repl, nullptr);
        ASSERT_NE(repl->Rgba8, nullptr);
        EXPECT_EQ(repl->Width, 16U);
        EXPECT_EQ(repl->Height, 8U);
        ASSERT_EQ(repl->Rgba8->size(), 16U * 8U * 4U);
        for (size_t i = 0U; i < repl->Rgba8->size(); i += 4U) {
            EXPECT_EQ((*repl->Rgba8)[i + 0U], 120U);
            EXPECT_EQ((*repl->Rgba8)[i + 1U], 160U);
            EXPECT_EQ((*repl->Rgba8)[i + 2U], 200U);
            EXPECT_EQ((*repl->Rgba8)[i + 3U], 255U);
        }
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, FindsDeepNestedZipPackJsonAndSkipsReshadeShaders) {
    using namespace Sm3dl::Renderer;
    const auto packRoot = Root / "textures_deep";
    const auto nested = packRoot / "PackZip" / "PackInner" / "user" / "load" / "textures" / "0004000000000045";
    const auto reshade = packRoot / "PackZip" / "PackInner" / "reshade-shaders" / "Textures";
    std::filesystem::create_directories(nested);
    std::filesystem::create_directories(reshade);

    const std::vector<uint8_t> native(8U * 8U * 4U, 0x2DU);
    const uint64_t hash = AzaharCityHash64(native);
    const std::string pngName = MakeAzaharTextureFilename(8U, 8U, hash, 0U, 0U);
    WriteAzaharTexturePng(nested / pngName, 8U, 8U, native);
    {
        std::ofstream packJson(nested / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }
    // Bogus PNG inside reshade-shaders must be ignored completely.
    {
        std::ofstream lut(reshade / pngName);
        lut << "not a png";
    }

    AzaharTexturePackRuntime runtime;
    runtime.Configure({.LoadCustomTextures = true, .UserDirectory = Root, .LoadDirectory = packRoot});
    runtime.WaitForPendingLoads();
    EXPECT_TRUE(runtime.IsIndexReady());
    EXPECT_TRUE(runtime.PackUsesNewHash());
    EXPECT_EQ(runtime.Snapshot().IndexedTextures, 1U);
    const auto repl = runtime.ResolveAndMaybeDump({8U, 8U, 0U, 0U, native, {}});
    ASSERT_NE(repl, nullptr);
    EXPECT_EQ(repl->Width, 8U);
    EXPECT_EQ(repl->Height, 8U);
}

TEST_F(Sm3dlAzaharTexturePackTest, SameHashInVariantSubfolderDoesNotShadowShallowerFile) {
    using namespace Sm3dl::Renderer;
    // Layout of a multi-region HD pack: the default (English) sheet in UI/ and a
    // German variant with the same hash in UI/PAL/GER/. "PAL" sorts before
    // "tex1_", so plain path order picked the German file.
    const auto packRoot = Root / "textures_variants";
    const auto title = packRoot / "Pack" / "user" / "load" / "textures" / "0004000000000046";
    const auto ui = title / "UI";
    const auto german = ui / "PAL" / "GER";
    std::filesystem::create_directories(german);
    {
        std::ofstream packJson(title / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }
    const std::vector<uint8_t> native(8U * 8U * 4U, 0x4BU);
    const uint64_t hash = AzaharCityHash64(native);
    const std::string pngName = MakeAzaharTextureFilename(8U, 8U, hash, 0U, 0U);
    std::vector<uint8_t> uiPx(16U * 16U * 4U, 0x20U);
    std::vector<uint8_t> germanPx(16U * 16U * 4U, 0xC0U);
    WriteAzaharTexturePng(ui / pngName, 16U, 16U, uiPx);
    WriteAzaharTexturePng(german / pngName, 16U, 16U, germanPx);

    AzaharTexturePackRuntime runtime;
    runtime.Configure({.LoadCustomTextures = true, .UserDirectory = Root, .LoadDirectory = packRoot});
    runtime.WaitForPendingLoads();
    EXPECT_EQ(runtime.Snapshot().IndexedTextures, 1U);
    const auto repl = runtime.ResolveAndMaybeDump({8U, 8U, 0U, 0U, native, {}});
    ASSERT_NE(repl, nullptr);
    EXPECT_EQ(repl->Width, 16U);
    EXPECT_EQ(repl->Height, 16U);
    EXPECT_EQ(*repl->Rgba8, uiPx);
    EXPECT_EQ(repl->SourcePath.filename().string(), pngName);
    EXPECT_EQ(repl->SourcePath.parent_path().filename().string(), "UI");
}

TEST_F(Sm3dlAzaharTexturePackTest, LegacyNamedFileInUseNewHashPackResolvesThroughFallbackOnly) {
    using namespace Sm3dl::Renderer;
    // Mixed-hash 4K pack: its pack.json says use_new_hash, yet 14 of the
    // textures the game shows exist in it only under their legacy (decoded
    // RGBA8) hash. The deko3d backend asks again with LegacyHashFallback after
    // a modern miss; a plain request must keep missing them, and a texture
    // with a modern-named file must keep that file.
    const auto packRoot = Root / "textures_legacy_fallback";
    const auto title = packRoot / "0004000000054000";
    std::filesystem::create_directories(title / "UI");
    {
        std::ofstream packJson(title / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }
    const auto pattern = [](size_t bytes, uint32_t mul, uint32_t add) {
        std::vector<uint8_t> out(bytes, 0U);
        for (size_t i = 0U; i < out.size(); ++i) {
            out[i] = static_cast<uint8_t>((i * mul + add) & 0xFFU);
        }
        return out;
    };
    // T1 (8x8 RGBA8 format 0): only a legacy-named file.
    const auto t1Native = pattern(8U * 8U * 4U, 17U, 3U);
    const auto t1Rgba = pattern(8U * 8U * 4U, 11U, 9U);
    AzaharTextureRequest t1Req{8U, 8U, 0U, 0U, t1Native, t1Rgba};
    const uint64_t t1Modern = ComputeAzaharTextureHash(t1Req, true);
    const uint64_t t1Legacy = ComputeAzaharTextureHash(t1Req, false);
    ASSERT_NE(t1Modern, t1Legacy);
    // T2 (8x8 RGBA8 format 0): a modern-named file and a legacy-named one.
    const auto t2Native = pattern(8U * 8U * 4U, 23U, 1U);
    const auto t2Rgba = pattern(8U * 8U * 4U, 5U, 77U);
    AzaharTextureRequest t2Req{8U, 8U, 0U, 0U, t2Native, t2Rgba};
    const uint64_t t2Modern = ComputeAzaharTextureHash(t2Req, true);
    const uint64_t t2Legacy = ComputeAzaharTextureHash(t2Req, false);
    // T3 (8x8 ETC1 format 12): legacy-named; the legacy hash needs the decoded RGBA8.
    const std::vector<uint8_t> t3Native(32U, 0xA5U);
    const auto t3Rgba = pattern(8U * 8U * 4U, 29U, 7U);
    AzaharTextureRequest t3Req{8U, 8U, 12U, 0U, t3Native, t3Rgba};
    const uint64_t t3Legacy = ComputeAzaharTextureHash(t3Req, false);

    WriteAzaharTexturePng(title / "UI" / MakeAzaharTextureFilename(8U, 8U, t1Legacy, 0U, 0U), 16U, 16U,
                          std::vector<uint8_t>(16U * 16U * 4U, 0x31U));
    WriteAzaharTexturePng(title / "UI" / MakeAzaharTextureFilename(8U, 8U, t2Modern, 0U, 0U), 16U, 16U,
                          std::vector<uint8_t>(16U * 16U * 4U, 0x62U));
    WriteAzaharTexturePng(title / "UI" / MakeAzaharTextureFilename(8U, 8U, t2Legacy, 0U, 0U), 32U, 32U,
                          std::vector<uint8_t>(32U * 32U * 4U, 0x93U));
    WriteAzaharTexturePng(title / "UI" / MakeAzaharTextureFilename(8U, 8U, t3Legacy, 12U, 0U), 32U, 32U,
                          std::vector<uint8_t>(32U * 32U * 4U, 0xC4U));

    AzaharTexturePackRuntime runtime;
    runtime.Configure({.LoadCustomTextures = true, .UserDirectory = Root, .LoadDirectory = packRoot});
    runtime.WaitForPendingLoads();
    ASSERT_TRUE(runtime.IsIndexReady());
    EXPECT_TRUE(runtime.PackUsesNewHash());
    EXPECT_EQ(runtime.Snapshot().IndexedTextures, 4U);

    // Without the fallback the legacy-named files stay unmatched (the old behaviour).
    EXPECT_EQ(runtime.ResolveAndMaybeDump(t1Req), nullptr);
    EXPECT_EQ(runtime.ResolveOrQueue(t1Req).State, AzaharTextureResolveState::Missing);

    t1Req.LegacyHashFallback = true;
    const auto t1Repl = runtime.ResolveAndMaybeDump(t1Req);
    ASSERT_NE(t1Repl, nullptr);
    EXPECT_EQ(t1Repl->Width, 16U);
    EXPECT_EQ(t1Repl->Height, 16U);

    // A modern-named file wins over a legacy-named one, fallback or not.
    t2Req.LegacyHashFallback = true;
    const auto t2Repl = runtime.ResolveAndMaybeDump(t2Req);
    ASSERT_NE(t2Repl, nullptr);
    EXPECT_EQ(t2Repl->Width, 16U);

    // ETC1: no decoded RGBA8, no legacy hash (a miss, not a failure); with it, a hit.
    AzaharTextureRequest t3Probe{8U, 8U, 12U, 0U, t3Native, {}};
    t3Probe.LegacyHashFallback = true;
    EXPECT_EQ(runtime.ResolveOrQueue(t3Probe).State, AzaharTextureResolveState::Missing);
    t3Req.LegacyHashFallback = true;
    const auto t3Repl = runtime.ResolveAndMaybeDump(t3Req);
    ASSERT_NE(t3Repl, nullptr);
    EXPECT_EQ(t3Repl->Width, 32U);

    // ResolveByHashOrQueue looks up and queues a pack texture by precomputed
    // hash without hashing raw native bytes (used by sub-tile HD compositing).
    const auto byHashMiss = runtime.ResolveByHashOrQueue(0xDEADBEEFCAFEBABEULL, 32U, 512U, 13U);
    EXPECT_EQ(byHashMiss.State, AzaharTextureResolveState::Missing);
    const auto byHashHit = runtime.ResolveByHashOrQueue(t2Modern, 8U, 8U, 0U, /*prioritizeFront=*/true);
    EXPECT_TRUE(byHashHit.State == AzaharTextureResolveState::Ready ||
                byHashHit.State == AzaharTextureResolveState::Pending);
    runtime.WaitForPendingLoads();
    const auto byHashReady = runtime.ResolveByHashOrQueue(t2Modern, 8U, 8U, 0U);
    ASSERT_EQ(byHashReady.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(byHashReady.Replacement, nullptr);
    EXPECT_EQ(byHashReady.Replacement->Width, 16U);
    EXPECT_EQ(byHashReady.Replacement->Height, 16U);
}

} // namespace

TEST(Sm3dlAzaharTexturePack, AlphaWeightedDownscaleKeepsVisibleColourAndMatchesPlainForUniformAlpha) {
    using namespace Sm3dl::Renderer;
    // Uniform alpha per 2x2 block: identical to the plain box filter.
    constexpr uint32_t kW = 16U;
    constexpr uint32_t kH = 4U;
    std::vector<uint8_t> src(kW * kH * 4U, 0U);
    for (uint32_t y = 0U; y < kH; ++y) {
        for (uint32_t x = 0U; x < kW; ++x) {
            const size_t off = (static_cast<size_t>(y) * kW + x) * 4U;
            src[off + 0U] = static_cast<uint8_t>((x * 13U + y * 29U) & 0xFFU);
            src[off + 1U] = static_cast<uint8_t>((x * 7U + y * 53U + 1U) & 0xFFU);
            src[off + 2U] = static_cast<uint8_t>((x * 19U + y * 11U + 2U) & 0xFFU);
            src[off + 3U] = static_cast<uint8_t>(((x / 2U) * 37U + (y / 2U) * 71U) & 0xFFU);
        }
    }
    std::vector<uint8_t> plain((kW / 2U) * (kH / 2U) * 4U, 0U);
    std::vector<uint8_t> weighted(plain.size(), 0U);
    DownscaleRgba8Half(src.data(), kW, kH, plain.data());
    DownscaleRgba8HalfAlphaWeighted(src.data(), kW, kH, weighted.data());
    EXPECT_EQ(weighted, plain);

    // Black opaque glyph texel next to transparent white texels: the plain
    // filter greys the glyph edge, the weighted filter keeps it black.
    const std::array<uint8_t, 16> glyphEdge{
        255U, 255U, 255U, 0U, 0U,   0U,   0U,   255U,
        255U, 255U, 255U, 0U, 255U, 255U, 255U, 0U,
    };
    std::array<uint8_t, 4> out{};
    DownscaleRgba8Half(glyphEdge.data(), 2U, 2U, out.data());
    EXPECT_EQ(out[0], 191U);
    EXPECT_EQ(out[3], 64U);
    DownscaleRgba8HalfAlphaWeighted(glyphEdge.data(), 2U, 2U, out.data());
    EXPECT_EQ(out[0], 0U);
    EXPECT_EQ(out[1], 0U);
    EXPECT_EQ(out[2], 0U);
    EXPECT_EQ(out[3], 64U);

    // Partial alphas weigh colour by coverage: (200*192 + 40*64) / 256 = 160.
    const std::array<uint8_t, 16> partial{
        200U, 0U, 0U, 192U, 40U, 0U, 0U, 64U,
        9U,   9U, 9U, 0U,   9U,  9U, 9U, 0U,
    };
    DownscaleRgba8HalfAlphaWeighted(partial.data(), 2U, 2U, out.data());
    EXPECT_EQ(out[0], 160U);
    EXPECT_EQ(out[1], 0U);
    EXPECT_EQ(out[3], 64U);

    // Fully transparent blocks fall back to the plain colour average.
    const std::array<uint8_t, 16> clear{
        10U, 20U, 30U, 0U, 30U, 40U, 50U, 0U,
        50U, 60U, 70U, 0U, 70U, 80U, 90U, 0U,
    };
    DownscaleRgba8HalfAlphaWeighted(clear.data(), 2U, 2U, out.data());
    EXPECT_EQ(out[0], 40U);
    EXPECT_EQ(out[1], 50U);
    EXPECT_EQ(out[2], 60U);
    EXPECT_EQ(out[3], 0U);

    // 1x4 strip duplicates the missing column like DownscaleRgba8Half.
    const std::array<uint8_t, 16> strip{
        0U, 0U, 0U, 255U, 255U, 255U, 255U, 0U,
        8U, 8U, 8U, 100U, 16U,  16U,  16U,  100U,
    };
    std::array<uint8_t, 8> stripOut{};
    DownscaleRgba8HalfAlphaWeighted(strip.data(), 1U, 4U, stripOut.data());
    EXPECT_EQ(stripOut[0], 0U);
    EXPECT_EQ(stripOut[3], 128U);
    EXPECT_EQ(stripOut[4], 12U);
    EXPECT_EQ(stripOut[7], 100U);

    // RG8 luminance/alpha: luminance weighs by alpha.
    const std::array<uint8_t, 8> la{0U, 255U, 255U, 0U, 255U, 0U, 255U, 0U};
    std::array<uint8_t, 2> laOut{};
    DownscaleRg8HalfAlphaWeighted(la.data(), 2U, 2U, laOut.data());
    EXPECT_EQ(laOut[0], 0U);
    EXPECT_EQ(laOut[1], 64U);
    DownscaleRg8Half(la.data(), 2U, 2U, laOut.data());
    EXPECT_EQ(laOut[0], 191U);
}

TEST(Sm3dlAzaharTexturePack, BleedTransparentRgba8ExtendsEdgeColourWithoutTouchingAlpha) {
    using Sm3dl::Renderer::BleedTransparentRgba8;
    // 6x1 row: opaque red, then transparent white texels.
    std::vector<uint8_t> row = {
        200U, 10U, 10U, 255U,
        255U, 255U, 255U, 0U,
        255U, 255U, 255U, 0U,
        255U, 255U, 255U, 0U,
        255U, 255U, 255U, 0U,
        255U, 255U, 255U, 0U,
    };
    EXPECT_TRUE(BleedTransparentRgba8(row.data(), 6U, 1U, 2U));
    for (uint32_t x = 1U; x <= 2U; ++x) {
        EXPECT_EQ(row[x * 4U + 0U], 200U) << x;
        EXPECT_EQ(row[x * 4U + 1U], 10U) << x;
        EXPECT_EQ(row[x * 4U + 2U], 10U) << x;
    }
    for (uint32_t x = 3U; x < 6U; ++x) {
        EXPECT_EQ(row[x * 4U + 0U], 255U) << x;
        EXPECT_EQ(row[x * 4U + 1U], 255U) << x;
    }
    for (uint32_t x = 0U; x < 6U; ++x) {
        EXPECT_EQ(row[x * 4U + 3U], x == 0U ? 255U : 0U) << x;
    }

    // Visible neighbours weigh by alpha: R = 100*255/340 = 75, B = 100*85/340 = 25.
    std::vector<uint8_t> mix = {
        100U, 0U, 0U, 255U,
        7U,   7U, 7U, 0U,
        0U,   0U, 100U, 85U,
    };
    EXPECT_TRUE(BleedTransparentRgba8(mix.data(), 3U, 1U, 1U));
    EXPECT_EQ(mix[4], 75U);
    EXPECT_EQ(mix[5], 0U);
    EXPECT_EQ(mix[6], 25U);
    EXPECT_EQ(mix[7], 0U);
    EXPECT_EQ(mix[8], 0U);
    EXPECT_EQ(mix[10], 100U);

    // Nothing to do on fully opaque or fully transparent images.
    std::vector<uint8_t> opaque(4U * 4U * 4U, 255U);
    EXPECT_FALSE(BleedTransparentRgba8(opaque.data(), 4U, 4U));
    std::vector<uint8_t> empty(4U * 4U * 4U, 0U);
    EXPECT_FALSE(BleedTransparentRgba8(empty.data(), 4U, 4U));
}

TEST(Sm3dlAzaharTexturePack, ResolveTexturePackDirSettingAcceptsPackNamesAndPaths) {
    using Sm3dl::Renderer::ResolveTexturePackDirSetting;
    const std::filesystem::path root("sdmc:/switch/game");
    const auto dirs = [&](std::initializer_list<const char*> existing) {
        std::vector<std::filesystem::path> list;
        for (const char* d : existing) {
            list.emplace_back(d);
        }
        return [list](const std::filesystem::path& p) {
            return std::find(list.begin(), list.end(), p) != list.end();
        };
    };
    const auto none = dirs({});
    EXPECT_FALSE(ResolveTexturePackDirSetting("0", "sdmc:/switch/game", none).Enabled);
    EXPECT_FALSE(ResolveTexturePackDirSetting(" 0\n", "sdmc:/switch/game", none).Enabled);

    auto s = ResolveTexturePackDirSetting("", "sdmc:/switch/game/", none);
    EXPECT_TRUE(s.Enabled);
    EXPECT_EQ(s.Directory, root / "textures");
    s = ResolveTexturePackDirSetting("1\r\n", "sdmc:/switch/game", none);
    EXPECT_EQ(s.Directory, root / "textures");

    // A bare pack folder name resolves under <root>/textures (the bug: it
    // used to be taken relative to the process working directory).
    const auto packInTextures = dirs({"sdmc:/switch/game/textures/My_Pack"});
    s = ResolveTexturePackDirSetting("My_Pack\n", "sdmc:/switch/game", packInTextures);
    EXPECT_TRUE(s.Enabled);
    EXPECT_EQ(s.Directory, root / "textures" / "My_Pack");
    s = ResolveTexturePackDirSetting("./textures/My_Pack/", "sdmc:/switch/game", packInTextures);
    EXPECT_EQ(s.Directory, root / "textures" / "My_Pack");

    const auto packInRoot = dirs({"sdmc:/switch/game/packs/HD"});
    s = ResolveTexturePackDirSetting("packs/HD", "sdmc:/switch/game", packInRoot);
    EXPECT_EQ(s.Directory, root / "packs" / "HD");

    // Unknown names fall back to scanning <root>/textures.
    s = ResolveTexturePackDirSetting("Missing", "sdmc:/switch/game", none);
    EXPECT_TRUE(s.Enabled);
    EXPECT_EQ(s.Directory, root / "textures");

    s = ResolveTexturePackDirSetting("sdmc:/elsewhere/pack", "sdmc:/switch/game", none);
    EXPECT_EQ(s.Directory, std::filesystem::path("sdmc:/elsewhere/pack"));
    s = ResolveTexturePackDirSetting("/abs/pack", "sdmc:/switch/game", none);
    EXPECT_EQ(s.Directory, std::filesystem::path("/abs/pack"));
}

TEST_F(Sm3dlAzaharTexturePackTest, UiTextureRequestsDecodeWithBleedAndUpgradeCachedWorldDecodes) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "ui_pack";
    std::filesystem::create_directories(packDir);
    std::vector<uint8_t> nativeBytes(16U * 16U * 4U, 0x5AU);
    const uint64_t hash = AzaharCityHash64(nativeBytes);
    // 32x32 HD: left half opaque red, right half transparent white.
    std::vector<uint8_t> hd(32U * 32U * 4U, 0U);
    for (uint32_t y = 0U; y < 32U; ++y) {
        for (uint32_t x = 0U; x < 32U; ++x) {
            uint8_t* px = hd.data() + (static_cast<size_t>(y) * 32U + x) * 4U;
            if (x < 16U) {
                px[0] = 220U; px[1] = 20U; px[2] = 20U; px[3] = 255U;
            } else {
                px[0] = 255U; px[1] = 255U; px[2] = 255U; px[3] = 0U;
            }
        }
    }
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hash, 0U, 0U), 32U, 32U, hd);
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }
    AzaharTexturePackRuntime runtime;
    runtime.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .CompactFormats = false,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    runtime.WaitForPendingLoads();
    const auto texel = [](const AzaharTextureReplacement& r, uint32_t x, uint32_t y) {
        return r.Rgba8->data() + (static_cast<size_t>(y) * r.Width + x) * 4U;
    };

    // World-class request first: plain decode, transparent texels untouched.
    const auto world = runtime.ResolveOrQueue({
        .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeBytes, .PrioritizeFront = true, .SyncWaitMs = 1000U,
    });
    ASSERT_EQ(world.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(world.Replacement, nullptr);
    EXPECT_FALSE(world.Replacement->UiTexture);
    ASSERT_NE(world.Replacement->ExtraMipsRgba8, nullptr);
    ASSERT_FALSE(world.Replacement->ExtraMipsRgba8->empty());
    EXPECT_EQ(texel(*world.Replacement, 16U, 5U)[0], 255U);
    EXPECT_EQ(texel(*world.Replacement, 16U, 5U)[1], 255U);

    // The UI request for the same file upgrades the cached world decode.
    const auto ui = runtime.ResolveOrQueue({
        .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeBytes, .PrioritizeFront = true, .UiTexture = true, .SyncWaitMs = 1000U,
    });
    ASSERT_EQ(ui.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(ui.Replacement, nullptr);
    EXPECT_TRUE(ui.Replacement->UiTexture);
    EXPECT_NE(ui.Replacement->SourceId, world.Replacement->SourceId);
    for (uint32_t x = 16U; x < 20U; ++x) {
        const uint8_t* px = texel(*ui.Replacement, x, 5U);
        EXPECT_EQ(px[0], 220U) << x;
        EXPECT_EQ(px[1], 20U) << x;
        EXPECT_EQ(px[3], 0U) << x;
    }
    EXPECT_EQ(texel(*ui.Replacement, 24U, 5U)[1], 255U);
    // Opaque texels are unchanged, and RGBA8 UI textures <= 8 MiB generate
    // alpha-weighted Mip0..2 (2 extra mips) for clean 720p minification.
    EXPECT_EQ(texel(*ui.Replacement, 15U, 5U)[0], 220U);
    EXPECT_EQ(texel(*ui.Replacement, 15U, 5U)[3], 255U);
    ASSERT_NE(ui.Replacement->ExtraMipsRgba8, nullptr);
    EXPECT_EQ(ui.Replacement->ExtraMipsRgba8->size(), 2U);
    EXPECT_EQ(ui.Replacement->MipLevelCount(), 3U);
    EXPECT_EQ(ui.Replacement->CompactExtraMips, nullptr);

    // A non-UI world request against a UI-cached replacement (even when the UI
    // decode carries 3 mips) must trigger worldNeedsUpgradeFromUi so the world
    // draw does not inherit UI edge bleed, 3-mip truncation, or skipped repair;
    // while the re-decode runs, ResolveOrQueue stays non-blocking (Ready +
    // UpgradePending=true) and settles to a full-mip UiTexture=false decode.
    const auto again = runtime.ResolveOrQueue({
        .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeBytes, .LoadedSourceId = ui.Replacement->SourceId,
    });
    ASSERT_EQ(again.State, AzaharTextureResolveState::Ready);
    EXPECT_EQ(again.Replacement, ui.Replacement);
    EXPECT_TRUE(again.UpgradePending);
    runtime.WaitForPendingLoads();
    const auto upgradedWorld = runtime.ResolveOrQueue({
        .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeBytes,
    });
    ASSERT_EQ(upgradedWorld.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(upgradedWorld.Replacement, nullptr);
    EXPECT_FALSE(upgradedWorld.Replacement->UiTexture);
    EXPECT_FALSE(upgradedWorld.UpgradePending);
    EXPECT_EQ(upgradedWorld.Replacement->MipLevelCount(), 6U);
    EXPECT_EQ(texel(*upgradedWorld.Replacement, 16U, 5U)[0], 255U);
    EXPECT_EQ(texel(*upgradedWorld.Replacement, 16U, 5U)[1], 255U);
}

TEST_F(Sm3dlAzaharTexturePackTest, ResolveOverlayRgba8SupportsLegacyFallbackUiBleedAndShapeFilter) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "overlay_legacy_and_ui_pack";
    std::filesystem::create_directories(packDir);
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }

    // 1. Legacy-named 128x128 ETC1 texture inside a use_new_hash pack
    // (mirrors mixed-hash 4K pack UI, sky, and font sheets).
    std::vector<uint8_t> etc1Native((128U * 128U) / 2U, 0x3AU);
    std::vector<uint8_t> etc1Decoded(128U * 128U * 4U, 0x77U);
    const AzaharTextureRequest etc1Req{128U, 128U, 12U, 0U, etc1Native, etc1Decoded};
    const uint64_t etc1LegacyHash = ComputeAzaharTextureHash(etc1Req, false);
    const uint64_t etc1ModernHash = ComputeAzaharTextureHash(etc1Req, true);
    ASSERT_NE(etc1LegacyHash, etc1ModernHash);
    std::vector<uint8_t> etc1Hd(16U * 16U * 4U, 0U);
    for (size_t i = 0U; i < etc1Hd.size(); i += 4U) {
        etc1Hd[i + 0U] = 40U;
        etc1Hd[i + 1U] = 190U;
        etc1Hd[i + 2U] = 90U;
        etc1Hd[i + 3U] = 255U;
    }
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(128U, 128U, etc1LegacyHash, 12U, 0U), 16U, 16U,
                          etc1Hd);

    // 2. Modern-hashed 16x16 RGBA8 UI texture with transparent white edge.
    std::vector<uint8_t> uiNative(16U * 16U * 4U, 0x42U);
    const uint64_t uiModernHash = ComputeAzaharTextureHash({16U, 16U, 0U, 0U, uiNative, {}}, true);
    std::vector<uint8_t> uiHd(32U * 32U * 4U, 0U);
    for (uint32_t y = 0U; y < 32U; ++y) {
        for (uint32_t x = 0U; x < 32U; ++x) {
            uint8_t* px = uiHd.data() + (static_cast<size_t>(y) * 32U + x) * 4U;
            if (x < 16U) {
                px[0] = 210U; px[1] = 30U; px[2] = 25U; px[3] = 255U;
            } else {
                px[0] = 255U; px[1] = 255U; px[2] = 255U; px[3] = 0U;
            }
        }
    }
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, uiModernHash, 0U, 0U), 32U, 32U, uiHd);

    AzaharTexturePackRuntime runtime;
    runtime.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    runtime.WaitForPendingLoads();

    EXPECT_TRUE(runtime.MayHaveModernTexture(128U, 128U, 12U));
    EXPECT_TRUE(runtime.MayHaveModernTexture(16U, 16U, 0U));
    EXPECT_FALSE(runtime.MayHaveModernTexture(64U, 64U, 12U));
    EXPECT_FALSE(runtime.MayHaveModernTexture(128U, 128U, 13U));

    // Without LegacyHashFallback, modern-only lookup misses; with it,
    // ResolveOverlayRgba8 resolves the legacy-named ETC1 PNG.
    AzaharTextureRequest overlayEtc1Req{128U, 128U, 12U, 0U, etc1Native, etc1Decoded};
    overlayEtc1Req.UiTexture = true;
    EXPECT_EQ(runtime.ResolveOverlayRgba8(overlayEtc1Req), nullptr);
    overlayEtc1Req.LegacyHashFallback = true;
    const auto etc1Rep = runtime.ResolveOverlayRgba8(overlayEtc1Req);
    ASSERT_NE(etc1Rep, nullptr);
    EXPECT_TRUE(etc1Rep->UiTexture);
    EXPECT_EQ(*etc1Rep->Rgba8, etc1Hd);

    // ResolveOverlayRgba8 must forward UiTexture=true to DecodeReplacement
    // so transparent border texels receive edge-color bleed.
    AzaharTextureRequest overlayUiReq{16U, 16U, 0U, 0U, uiNative, {}};
    overlayUiReq.UiTexture = true;
    const auto uiRep = runtime.ResolveOverlayRgba8(overlayUiReq);
    ASSERT_NE(uiRep, nullptr);
    EXPECT_TRUE(uiRep->UiTexture);
    const uint8_t* bledPx = uiRep->Rgba8->data() + (static_cast<size_t>(5U) * 32U + 16U) * 4U;
    EXPECT_EQ(bledPx[0], 210U);
    EXPECT_EQ(bledPx[1], 30U);
    EXPECT_EQ(bledPx[3], 0U);
}

TEST_F(Sm3dlAzaharTexturePackTest, ResolveOverlayRgba8CacheForRendererWarmsResolveOrQueueWithStrictCaps) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "overlay_cache_for_renderer_pack";
    std::filesystem::create_directories(packDir);
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }

    auto makeSolidRgba = [](uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
        std::vector<uint8_t> px(static_cast<size_t>(w) * h * 4U, 0U);
        for (size_t i = 0U; i < px.size(); i += 4U) {
            px[i + 0U] = r;
            px[i + 1U] = g;
            px[i + 2U] = b;
            px[i + 3U] = a;
        }
        return px;
    };

    // 1. Small 32x32 RGBA8 icon (eligible for CacheForRenderer).
    std::vector<uint8_t> smallNative(32U * 32U * 4U, 0x21U);
    const uint64_t smallHash = ComputeAzaharTextureHash({32U, 32U, 0U, 0U, smallNative, {}}, true);
    const auto smallHd = makeSolidRgba(64U, 64U, 180U, 60U, 45U, 255U);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(32U, 32U, smallHash, 0U, 0U), 64U, 64U, smallHd);

    // 2. Small 32x32 RGBA8 icon tested with CacheForRenderer=false (must NOT cache).
    std::vector<uint8_t> uncachedNative(32U * 32U * 4U, 0x54U);
    const uint64_t uncachedHash = ComputeAzaharTextureHash({32U, 32U, 0U, 0U, uncachedNative, {}}, true);
    const auto uncachedHd = makeSolidRgba(64U, 64U, 40U, 120U, 210U, 255U);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(32U, 32U, uncachedHash, 0U, 0U), 64U, 64U, uncachedHd);

    // 3. Large 256x256 RGBA8 backdrop (> 128x128: must NOT cache even when CacheForRenderer=true).
    std::vector<uint8_t> largeNative(256U * 256U * 4U, 0x67U);
    const uint64_t largeHash = ComputeAzaharTextureHash({256U, 256U, 0U, 0U, largeNative, {}}, true);
    const auto largeHd = makeSolidRgba(64U, 64U, 90U, 170U, 110U, 255U);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(256U, 256U, largeHash, 0U, 0U), 64U, 64U, largeHd);

    // 4. Small 32x32 A4 alpha-atlas format (format 11: must NOT cache).
    std::vector<uint8_t> alphaNative((32U * 32U) / 2U, 0x88U);
    const uint64_t alphaHash = ComputeAzaharTextureHash({32U, 32U, 11U, 0U, alphaNative, {}}, true);
    const auto alphaHd = makeSolidRgba(64U, 64U, 255U, 255U, 255U, 190U);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(32U, 32U, alphaHash, 11U, 0U), 64U, 64U, alphaHd);

    // 5. Legacy-named 64x64 ETC1 icon inside a use_new_hash pack (eligible via LegacyHashFallback).
    std::vector<uint8_t> legacyEtc1Native((64U * 64U) / 2U, 0x4DU);
    std::vector<uint8_t> legacyEtc1Rgba(64U * 64U * 4U, 0x66U);
    const AzaharTextureRequest legacySeedReq{64U, 64U, 12U, 0U, legacyEtc1Native, legacyEtc1Rgba};
    const uint64_t legacyEtc1Hash = ComputeAzaharTextureHash(legacySeedReq, false);
    const auto legacyEtc1Hd = makeSolidRgba(64U, 64U, 220U, 185U, 40U, 255U);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, legacyEtc1Hash, 12U, 0U), 64U, 64U,
                          legacyEtc1Hd);

    AzaharTexturePackRuntime runtime;
    runtime.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .CompactFormats = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    runtime.WaitForPendingLoads();
    ASSERT_EQ(runtime.Snapshot().LoadedTextures, 0U);

    // CacheForRenderer=false leaves mReplacementCache untouched.
    AzaharTextureRequest uncachedReq{32U, 32U, 0U, 0U, uncachedNative, {}};
    uncachedReq.UiTexture = true;
    uncachedReq.CacheForRenderer = false;
    const auto uncachedRep = runtime.ResolveOverlayRgba8(uncachedReq);
    ASSERT_NE(uncachedRep, nullptr);
    EXPECT_EQ(*uncachedRep->Rgba8, uncachedHd);
    EXPECT_EQ(runtime.Snapshot().LoadedTextures, 0U);

    // Textures larger than kAzaharOverlayCacheMaxNativeDim are never cached.
    AzaharTextureRequest largeReq{256U, 256U, 0U, 0U, largeNative, {}};
    largeReq.UiTexture = true;
    largeReq.CacheForRenderer = true;
    const auto largeRep = runtime.ResolveOverlayRgba8(largeReq);
    ASSERT_NE(largeRep, nullptr);
    EXPECT_EQ(*largeRep->Rgba8, largeHd);
    EXPECT_EQ(runtime.Snapshot().LoadedTextures, 0U);

    // Alpha-atlas formats (A4/A8/LA4/LA8) are never cached via overlay path.
    AzaharTextureRequest alphaReq{32U, 32U, 11U, 0U, alphaNative, {}};
    alphaReq.UiTexture = true;
    alphaReq.CacheForRenderer = true;
    const auto alphaRep = runtime.ResolveOverlayRgba8(alphaReq);
    ASSERT_NE(alphaRep, nullptr);
    EXPECT_EQ(runtime.Snapshot().LoadedTextures, 0U);

    // Small non-alpha 2D UI icon with CacheForRenderer=true warms mReplacementCache.
    AzaharTextureRequest smallReq{32U, 32U, 0U, 0U, smallNative, {}};
    smallReq.UiTexture = true;
    smallReq.CacheForRenderer = true;
    const auto smallRep = runtime.ResolveOverlayRgba8(smallReq);
    ASSERT_NE(smallRep, nullptr);
    EXPECT_TRUE(smallRep->UiTexture);
    EXPECT_TRUE(smallRep->UseNewHash);
    EXPECT_NE(smallRep->SourceId, 0U);
    EXPECT_EQ(smallRep->MipLevelCount(), 3U);
    EXPECT_EQ(*smallRep->Rgba8, smallHd);
    EXPECT_EQ(runtime.Snapshot().LoadedTextures, 1U);

    // Subsequent ResolveOrQueue with SyncWaitMs=0 hits Ready synchronously on call #1.
    AzaharTextureRequest drawReq{32U, 32U, 0U, 0U, smallNative, {}};
    drawReq.UiTexture = true;
    drawReq.SyncWaitMs = 0U;
    const auto hit = runtime.ResolveOrQueue(drawReq);
    EXPECT_EQ(hit.State, AzaharTextureResolveState::Ready);
    EXPECT_FALSE(hit.UpgradePending);
    EXPECT_EQ(hit.NativeHash, smallHash);
    EXPECT_EQ(hit.Replacement, smallRep);
    EXPECT_EQ(runtime.Snapshot().PendingLoads, 0U);

    // SourceId matches ResolveOrQueue's Unchanged check on pack reorder/re-check.
    drawReq.LoadedSourceId = smallRep->SourceId;
    const auto unchanged = runtime.ResolveOrQueue(drawReq);
    EXPECT_EQ(unchanged.State, AzaharTextureResolveState::Unchanged);

    // Second ResolveOverlayRgba8 hits the same cached shared_ptr directly.
    const auto smallRepAgain = runtime.ResolveOverlayRgba8(smallReq);
    EXPECT_EQ(smallRepAgain, smallRep);

    // Retiring after GPU upload clears cache entry and overlay resident accounting cleanly.
    runtime.RetireReplacement(hit.NativeHash, hit.Replacement);
    EXPECT_EQ(runtime.Snapshot().LoadedTextures, 0U);

    // Legacy-named small ETC1 icon inside a use_new_hash pack also warms synchronously.
    AzaharTextureRequest legacyReq{64U, 64U, 12U, 0U, legacyEtc1Native, legacyEtc1Rgba};
    legacyReq.UiTexture = true;
    legacyReq.LegacyHashFallback = true;
    legacyReq.CacheForRenderer = true;
    const auto legacyRep = runtime.ResolveOverlayRgba8(legacyReq);
    ASSERT_NE(legacyRep, nullptr);
    EXPECT_TRUE(legacyRep->UiTexture);
    EXPECT_TRUE(legacyRep->UseNewHash);
    EXPECT_EQ(runtime.Snapshot().LoadedTextures, 1U);

    AzaharTextureRequest legacyDrawReq{64U, 64U, 12U, 0U, legacyEtc1Native, legacyEtc1Rgba};
    legacyDrawReq.UiTexture = true;
    legacyDrawReq.LegacyHashFallback = true;
    legacyDrawReq.SyncWaitMs = 0U;
    const auto legacyHit = runtime.ResolveOrQueue(legacyDrawReq);
    EXPECT_EQ(legacyHit.State, AzaharTextureResolveState::Ready);
    EXPECT_FALSE(legacyHit.UpgradePending);
    EXPECT_EQ(legacyHit.NativeHash, legacyEtc1Hash);
    EXPECT_EQ(legacyHit.Replacement, legacyRep);
    EXPECT_EQ(runtime.Snapshot().PendingLoads, 0U);
}

TEST_F(Sm3dlAzaharTexturePackTest, SkipMipmapAndMip0PriorityAndDeepNestedPackJson) {
    using namespace Sm3dl::Renderer;

    // 1. skip_mipmap: true ignores _mip1 files while keeping _mip0.
    const auto skipDir = Root / "skip_mip_pack";
    std::filesystem::create_directories(skipDir);
    {
        std::ofstream packJson(skipDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"skip_mipmap", true}}}};
    }
    const std::vector<uint8_t> solidGreen(8U * 8U * 4U, 0x22U);
    WriteAzaharTexturePng(skipDir / "tex1_256x256_1111222233334444_12_mip0.png", 8U, 8U, solidGreen);
    WriteAzaharTexturePng(skipDir / "tex1_128x128_5555666677778888_12_mip1.png", 8U, 8U, solidGreen);
    {
        AzaharTexturePackRuntime rt;
        rt.Configure({.LoadCustomTextures = true, .UserDirectory = Root, .LoadDirectory = skipDir});
        rt.WaitForPendingLoads();
        EXPECT_EQ(rt.Snapshot().IndexedTextures, 1U);
    }

    // 2. When skip_mipmap is false and _mip0/_mip1 share a hash, _mip0 wins
    // even though tex1_128x128_... sorts lexicographically before tex1_256x256_...
    const auto keepDir = Root / "keep_mip_pack";
    std::filesystem::create_directories(keepDir);
    {
        std::ofstream packJson(keepDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"skip_mipmap", false}}}};
    }
    std::vector<uint8_t> mipNative(8U * 8U * 4U, 0x99U);
    const uint64_t sharedHash = ComputeAzaharTextureHash({8U, 8U, 0U, 0U, mipNative, {}}, true);
    std::vector<uint8_t> redPx(8U * 8U * 4U, 0U);
    std::vector<uint8_t> bluePx(8U * 8U * 4U, 0U);
    for (size_t i = 0U; i < redPx.size(); i += 4U) {
        redPx[i + 0U] = 250U; redPx[i + 3U] = 255U;
        bluePx[i + 2U] = 240U; bluePx[i + 3U] = 255U;
    }
    WriteAzaharTexturePng(keepDir / MakeAzaharTextureFilename(4U, 4U, sharedHash, 0U, 1U), 8U, 8U, redPx);
    WriteAzaharTexturePng(keepDir / MakeAzaharTextureFilename(8U, 8U, sharedHash, 0U, 0U), 8U, 8U, bluePx);
    {
        AzaharTexturePackRuntime rt;
        rt.Configure({.LoadCustomTextures = true, .UserDirectory = Root, .LoadDirectory = keepDir});
        rt.WaitForPendingLoads();
        const auto rep = rt.ResolveAndMaybeDump({8U, 8U, 0U, 0U, mipNative, {}});
        ASSERT_NE(rep, nullptr);
        EXPECT_EQ(*rep->Rgba8, bluePx);
    }

    // 3. Deeply nested pack.json (8 levels below load dir) is still discovered.
    const auto deepRoot = Root / "deep_nested_root";
    const auto deepPack = deepRoot / "wrap1" / "wrap2" / "pack" / "user" / "load" / "textures" / "0004000000000047";
    std::filesystem::create_directories(deepPack);
    {
        std::ofstream packJson(deepPack / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }
    WriteAzaharTexturePng(deepPack / MakeAzaharTextureFilename(8U, 8U, sharedHash, 0U, 0U), 8U, 8U, bluePx);
    {
        AzaharTexturePackRuntime rt;
        rt.Configure({.LoadCustomTextures = true, .UserDirectory = Root, .LoadDirectory = deepRoot});
        rt.WaitForPendingLoads();
        EXPECT_TRUE(rt.PackUsesNewHash());
        EXPECT_EQ(rt.Snapshot().IndexedTextures, 1U);
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, PackIndexDiskCacheHitInvalidationAndReloadBypass) {
    using namespace Sm3dl::Renderer;

    const auto packDir = Root / "disk_cache_pack";
    const auto cacheDir = Root / "shadercache";
    const auto prewarmPath = cacheDir / "pack_boot_prewarm.txt";
    const auto indexCachePath = cacheDir / "pack_index.v1.cache";
    std::filesystem::create_directories(packDir);
    std::filesystem::create_directories(cacheDir);
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{{"name", "CachePack"}, {"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }

    const std::vector<uint8_t> nativeA(8U * 8U * 4U, 0x31U);
    const std::vector<uint8_t> nativeB(8U * 8U * 4U, 0x32U);
    const uint64_t hashA = AzaharCityHash64(nativeA);
    const uint64_t hashB = AzaharCityHash64(nativeB);
    const std::vector<uint8_t> hdA(16U * 16U * 4U, 0xAAU);
    const std::vector<uint8_t> hdB(16U * 16U * 4U, 0xBBU);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(8U, 8U, hashA, 0U, 0U), 16U, 16U, hdA);

    // Boot 1 (cold): full scan + writes pack_index.v1.cache.
    {
        AzaharTexturePackRuntime rt1;
        rt1.Configure({
            .LoadCustomTextures = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .PrewarmCachePath = prewarmPath,
        });
        rt1.WaitForPendingLoads();
        const auto snap = rt1.Snapshot();
        EXPECT_EQ(snap.IndexedTextures, 1U);
        EXPECT_EQ(snap.DiskIndexCacheHits, 0U);
        EXPECT_TRUE(rt1.MayHaveModernTexture(8U, 8U, 0U));
        EXPECT_FALSE(rt1.MayHaveModernTexture(16U, 16U, 0U));
    }
    ASSERT_TRUE(std::filesystem::exists(indexCachePath));

    // Boot 2 (warm): exact same directory tree hits pack_index.v1.cache.
    {
        AzaharTexturePackRuntime rt2;
        rt2.Configure({
            .LoadCustomTextures = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .PrewarmCachePath = prewarmPath,
        });
        rt2.WaitForPendingLoads();
        const auto snap = rt2.Snapshot();
        EXPECT_EQ(snap.IndexedTextures, 1U);
        EXPECT_EQ(snap.DiskIndexCacheHits, 1U);
        EXPECT_TRUE(rt2.MayHaveModernTexture(8U, 8U, 0U));
        const auto rep = rt2.ResolveAndMaybeDump({8U, 8U, 0U, 0U, nativeA, {}});
        ASSERT_NE(rep, nullptr);
        EXPECT_EQ(*rep->Rgba8, hdA);

        // Explicit Reload() bypasses the disk cache even when unchanged.
        rt2.Reload();
        rt2.WaitForPendingLoads();
        EXPECT_EQ(rt2.Snapshot().DiskIndexCacheHits, 1U);
    }

    // Boot 3 (invalidation on new PNG added): fingerprint changes -> full rescan.
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(8U, 8U, hashB, 0U, 0U), 16U, 16U, hdB);
    {
        AzaharTexturePackRuntime rt3;
        rt3.Configure({
            .LoadCustomTextures = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .PrewarmCachePath = prewarmPath,
        });
        rt3.WaitForPendingLoads();
        const auto snap = rt3.Snapshot();
        EXPECT_EQ(snap.IndexedTextures, 2U);
        EXPECT_EQ(snap.DiskIndexCacheHits, 0U);
    }

    // Boot 4 (warm again with 2 textures): hits updated pack_index.v1.cache.
    {
        AzaharTexturePackRuntime rt4;
        rt4.Configure({
            .LoadCustomTextures = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .PrewarmCachePath = prewarmPath,
        });
        rt4.WaitForPendingLoads();
        const auto snap = rt4.Snapshot();
        EXPECT_EQ(snap.IndexedTextures, 2U);
        EXPECT_EQ(snap.DiskIndexCacheHits, 1U);
    }

    // Boot 5 (pack.json modified -> size change invalidates cache).
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{
            {"name", "CachePackRenamedForInvalidation"},
            {"options", {{"use_new_hash", true}, {"flip_png_files", true}}},
        };
    }
    {
        AzaharTexturePackRuntime rt5;
        rt5.Configure({
            .LoadCustomTextures = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .PrewarmCachePath = prewarmPath,
        });
        rt5.WaitForPendingLoads();
        EXPECT_EQ(rt5.Snapshot().DiskIndexCacheHits, 0U);
        const auto packs = rt5.DiscoveredPacks();
        ASSERT_EQ(packs.size(), 1U);
        EXPECT_EQ(packs.front().DisplayName, "CachePackRenamedForInvalidation");
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, BootPrewarmBlocksOnlyCriticalUiAndSeedsNot3dEntries) {
    using namespace Sm3dl::Renderer;

    const auto packDir = Root / "split_prewarm_pack";
    const auto manifestPath = Root / "split_pack_boot_prewarm.txt";
    std::filesystem::create_directories(packDir);
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }

    const std::vector<uint8_t> hdRgba(16U * 16U * 4U, 0xCCU);
    const std::vector<uint8_t> uiNative(8U * 8U * 4U, 0x11U);
    const std::vector<uint8_t> seedNative(8U * 8U * 4U, 0x22U);
    const uint64_t uiHash = AzaharCityHash64(uiNative);
    const uint64_t seedHash = AzaharCityHash64(seedNative);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(8U, 8U, uiHash, 0U, 0U), 16U, 16U, hdRgba);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(8U, 8U, seedHash, 0U, 0U), 16U, 16U, hdRgba);

    // Write manifest with 1 UI texture + 40 3D (ui=0) textures.
    std::vector<uint64_t> worldHashes;
    {
        std::ofstream mf(manifestPath);
        mf << "v1\n";
        mf << std::hex << uiHash << std::dec << " 1 8 8 0 1\n";
        for (int i = 0; i < 40; ++i) {
            std::vector<uint8_t> worldNative(8U * 8U * 4U, static_cast<uint8_t>(0x40 + i));
            const uint64_t wh = AzaharCityHash64(worldNative);
            worldHashes.push_back(wh);
            WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(8U, 8U, wh, 0U, 0U), 16U, 16U, hdRgba);
            mf << std::hex << wh << std::dec << " 1 8 8 0 0\n";
        }
    }

    AzaharTexturePackRuntime rt;
    rt.SetBootPrewarmSeeds({{AzaharBootPrewarmSeed{seedHash, true, 8U, 8U, 0U}}});
    rt.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
        .PrewarmCachePath = manifestPath,
    });
    // Wait until index and blocking prewarm complete.
    rt.WaitForPendingLoads();

    uint32_t done = 0U;
    uint32_t total = 0U;
    EXPECT_FALSE(rt.BootPrewarmProgress(done, total));
    // Only the 1 title seed + 1 UI texture should have counted toward blocking total (2, NOT 42!).
    EXPECT_EQ(total, 2U);
    EXPECT_EQ(done, 2U);
    // All 42 textures (blocking + background 3D) are still decoded and tracked.
    EXPECT_TRUE(rt.IsBootPrewarmHash(seedHash));
    EXPECT_TRUE(rt.IsBootPrewarmHash(uiHash));
    EXPECT_TRUE(rt.IsBootPrewarmHash(worldHashes.front()));
    EXPECT_TRUE(rt.IsBootPrewarmHash(worldHashes.back()));
    EXPECT_EQ(rt.LoadedTexturesCount(), 42U);
}

TEST_F(Sm3dlAzaharTexturePackTest, BootPrewarmSkipsUnmatchedSeedsPrioritizesUiAndPersistsPreferSync) {
    using namespace Sm3dl::Renderer;

    const auto packDir = Root / "zero_native_prewarm_pack";
    const auto manifestPath = Root / "zero_native_prewarm.txt";
    std::filesystem::create_directories(packDir);
    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }

    const std::vector<uint8_t> hdRgba(16U * 16U * 4U, 0xDDU);

    // 1. Register 80 unmatched seeds + 64 matched non-UI seeds + 6 learned
    //    UiTexture=true manifest entries. Unmatched seeds must take ZERO slots,
    //    blocking cap must reach 64, and ALL 6 learned UI textures must never
    //    be crowded out by the 64 non-UI seeds.
    std::vector<AzaharBootPrewarmSeed> seeds;
    for (uint32_t i = 0U; i < 80U; ++i) {
        seeds.push_back(AzaharBootPrewarmSeed{0xDEAD000000000001ULL + i, true, 8U, 8U, 0U});
    }
    std::vector<uint64_t> matchedNonUiSeedHashes;
    for (uint32_t i = 0U; i < 64U; ++i) {
        std::vector<uint8_t> raw(8U * 8U * 4U, static_cast<uint8_t>(0x10U + i));
        raw[0] = 0xA1U;
        const uint64_t h = AzaharCityHash64(raw);
        matchedNonUiSeedHashes.push_back(h);
        WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(8U, 8U, h, 0U, 0U), 16U, 16U, hdRgba);
        seeds.push_back(AzaharBootPrewarmSeed{h, true, 8U, 8U, 0U});
    }

    std::vector<uint64_t> learnedUiHashes;
    {
        std::ofstream mf(manifestPath);
        mf << "v1\n";
        for (uint32_t i = 0U; i < 6U; ++i) {
            std::vector<uint8_t> raw(8U * 8U * 4U, static_cast<uint8_t>(0x80U + i));
            raw[0] = 0xB2U;
            const uint64_t h = AzaharCityHash64(raw);
            learnedUiHashes.push_back(h);
            WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(8U, 8U, h, 0U, 0U), 16U, 16U, hdRgba);
            mf << std::hex << h << std::dec << " 1 8 8 0 1\n";
        }
    }

    // Add a 3D/billboard Title logo texture that will be observed during preferSyncPack.
    std::vector<uint8_t> titleLogoNative(8U * 8U * 4U, 0xF5U);
    const uint64_t titleLogoHash = AzaharCityHash64(titleLogoNative);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(8U, 8U, titleLogoHash, 0U, 0U), 16U, 16U, hdRgba);

    {
        AzaharTexturePackRuntime rt;
        rt.SetBootPrewarmSeeds(seeds);
        rt.Configure({
            .LoadCustomTextures = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .PrewarmCachePath = manifestPath,
        });
        rt.WaitForPendingLoads();

        uint32_t done = 0U;
        uint32_t total = 0U;
        EXPECT_FALSE(rt.BootPrewarmProgress(done, total));
        EXPECT_EQ(total, 64U);
        EXPECT_EQ(done, 64U);
        // Every learned UI entry must be ready in cache (prioritized ahead of non-UI seeds).
        for (const uint64_t h : learnedUiHashes) {
            EXPECT_TRUE(rt.IsBootPrewarmHash(h));
        }

        // Observing a 3D/billboard Title logo (UiTexture=false) while
        // PreferSyncUiPackDecode is active must persist it as UiTexture=true!
        rt.SetPreferSyncUiPackDecode(true);
        const auto resolved = rt.ResolveOrQueue({
            .Width = 8U,
            .Height = 8U,
            .NativeFormat = 0U,
            .MipLevel = 0U,
            .NativeBytes = titleLogoNative,
            .UiTexture = false,
            .SyncWaitMs = 200U,
            .SyncWaitBootPrewarmOnly = false,
        });
        ASSERT_EQ(resolved.State, AzaharTextureResolveState::Ready);
        ASSERT_NE(resolved.Replacement, nullptr);
        rt.SetPreferSyncUiPackDecode(false);
        rt.WaitForPendingLoads();
    }

    // Verify the persisted manifest records the Title logo while preserving its
    // true UiTexture=false flag (0) instead of poisoning world textures with ui=1
    // during PreferSyncUiPackDecode.
    std::ifstream persisted(manifestPath);
    ASSERT_TRUE(persisted.good());
    std::ostringstream expectedToken;
    expectedToken << std::hex << std::nouppercase << std::setw(16) << std::setfill('0')
                  << titleLogoHash << std::dec << " 1 8 8 0 0";
    std::string fileText((std::istreambuf_iterator<char>(persisted)),
                         std::istreambuf_iterator<char>());
    EXPECT_NE(fileText.find(expectedToken.str()), std::string::npos);
}

TEST_F(Sm3dlAzaharTexturePackTest, ShapeFilterSkipsHashingForAbsentShapesInLegacyAndModernPacks) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "legacy_shape_pack";
    std::filesystem::create_directories(packDir);

    std::vector<uint8_t> hdRgba(16U * 16U * 4U, 255U);
    for (size_t i = 0U; i < hdRgba.size(); i += 4U) {
        hdRgba[i + 0U] = 240U;
        hdRgba[i + 1U] = 180U;
        hdRgba[i + 2U] = 40U;
        hdRgba[i + 3U] = 255U;
    }

    // Legacy pack (no pack.json, flat directory layout) with:
    // 1. A 16x16 RGBA8 (format 0) texture that should match via legacy hash.
    // 2. A 1024x1024 ETC1A4 (format 13) texture (large animated tileset dimensions)
    //    dynamic 1024x1024 RGBA8 tileset, but DIFFERENT format!).
    std::vector<uint8_t> native16(16U * 16U * 4U, 0x3AU);
    native16[0] = 0x77U;
    const uint64_t legacyHash16 = ComputeAzaharTextureHash({16U, 16U, 0U, 0U, native16, {}}, false);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, legacyHash16, 0U, 0U), 16U, 16U, hdRgba);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(1024U, 1024U, 0x123456789ABCDEF0ULL, 13U, 0U),
                          16U, 16U, hdRgba);

    AzaharTexturePackRuntime rt;
    rt.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    rt.WaitForPendingLoads();

    ASSERT_TRUE(rt.IsIndexReady());
    EXPECT_TRUE(rt.PackHasLegacyTextures());
    EXPECT_TRUE(rt.MayHaveAnyTexture(16U, 16U, 0U));
    EXPECT_TRUE(rt.MayHaveAnyTexture(1024U, 1024U, 13U));
    // Exact format mismatch: 1024x1024 RGBA8 (format 0) is absent even though
    // 1024x1024 ETC1A4 (format 13) exists.
    EXPECT_FALSE(rt.MayHaveAnyTexture(1024U, 1024U, 0U));
    EXPECT_FALSE(rt.MayHaveAnyTexture(512U, 512U, 0U));

    // Passing empty NativeBytes for an absent shape proves O(1) early return:
    // if MakeLegacyHashBytes() ran, it would throw/fail ("source is truncated")
    // instead of returning Missing with NativeHashAvailable == false!
    const auto skipped = rt.ResolveOrQueue({
        .Width = 1024U,
        .Height = 1024U,
        .NativeFormat = 0U,
        .MipLevel = 0U,
        .NativeBytes = {},
        .NativeRgba8 = {},
    });
    EXPECT_EQ(skipped.State, AzaharTextureResolveState::Missing);
    EXPECT_FALSE(skipped.NativeHashAvailable);
    EXPECT_EQ(skipped.NativeHash, 0U);
    EXPECT_EQ(rt.ResolveOverlayRgba8({
                  .Width = 1024U,
                  .Height = 1024U,
                  .NativeFormat = 0U,
                  .MipLevel = 0U,
                  .NativeBytes = {},
                  .NativeRgba8 = {},
              }),
              nullptr);

    // A matching (16, 16, 0) texture still hashes and resolves to Ready.
    const auto matched = rt.ResolveOrQueue({
        .Width = 16U,
        .Height = 16U,
        .NativeFormat = 0U,
        .MipLevel = 0U,
        .NativeBytes = native16,
        .SyncWaitMs = 500U,
    });
    ASSERT_EQ(matched.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(matched.Replacement, nullptr);
    EXPECT_EQ(matched.NativeHash, legacyHash16);

    // Custom-mapped file without tex1_WxH_hash_fmt name sets unclassified shape
    // so MayHaveAnyTexture stays conservatively true and resolves properly.
    const auto customPackDir = Root / "custom_mapped_shape_pack";
    std::filesystem::create_directories(customPackDir);
    WriteAzaharTexturePng(customPackDir / "hero_logo.png", 16U, 16U, hdRgba);
    {
        std::ofstream packJson(customPackDir / "pack.json");
        std::ostringstream hexHash;
        hexHash << std::uppercase << std::hex << std::setw(16) << std::setfill('0') << legacyHash16;
        packJson << nlohmann::json{
            {"options", {{"use_new_hash", false}, {"flip_png_files", true}}},
            {"textures", {{hexHash.str(), "hero_logo.png"}}},
        };
    }
    AzaharTexturePackRuntime customRt;
    customRt.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = customPackDir,
    });
    customRt.WaitForPendingLoads();
    EXPECT_TRUE(customRt.MayHaveAnyTexture(1024U, 1024U, 0U));
    const auto customMatched = customRt.ResolveOrQueue({
        .Width = 16U,
        .Height = 16U,
        .NativeFormat = 0U,
        .MipLevel = 0U,
        .NativeBytes = native16,
        .SyncWaitMs = 500U,
    });
    ASSERT_EQ(customMatched.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(customMatched.Replacement, nullptr);
}

TEST_F(Sm3dlAzaharTexturePackTest, Switch1080pTextureLimitsAndConfigParsing) {
    using namespace Sm3dl::Renderer;
    EXPECT_EQ(ParseAzaharTextureMaxDimension(""), 0U);
    EXPECT_EQ(ParseAzaharTextureMaxDimension("0"), 0U);
    EXPECT_EQ(ParseAzaharTextureMaxDimension(" auto \n"), 0U);
    EXPECT_EQ(ParseAzaharTextureMaxDimension("1024\r\n"), 1024U);
    EXPECT_EQ(ParseAzaharTextureMaxDimension("2048"), 2048U);
    EXPECT_EQ(ParseAzaharTextureMaxDimension("128"), 256U);
    EXPECT_EQ(ParseAzaharTextureMaxDimension("8192"), 4096U);
    EXPECT_EQ(ParseAzaharTextureMaxDimension("invalid"), 0U);

    // 2D UI artwork keeps full 2048px / 16 MiB budget even if world cap is lowered.
    const auto uiDefault = ResolveSwitchTexturePackLimits(true, 128U, 128U, 0U);
    EXPECT_EQ(uiDefault.MaxDimension, 2048U);
    EXPECT_EQ(uiDefault.MaxBytes, 16ULL << 20);
    EXPECT_EQ(uiDefault.UiKeepMaxBytes, 16ULL << 20);
    EXPECT_EQ(uiDefault.UiKeepScale, 4U);
    EXPECT_EQ(ResolveSwitchTexturePackLimits(true, 128U, 128U, 512U).MaxDimension, 2048U);

    // Large native panoramas/maps (>= 512px) keep full 2048px / 16 MiB budget so
    // square 2048x2048 RGBA8 HD replacements (16 MiB) are not halved to 1024px.
    const auto largeNative = ResolveSwitchTexturePackLimits(false, 512U, 256U, 0U);
    EXPECT_EQ(largeNative.MaxDimension, 2048U);
    EXPECT_EQ(largeNative.MaxBytes, 16ULL << 20);
    EXPECT_FALSE(ShouldDownscaleForSwitchByteCap(2048U, 2048U, 4U, false, 512U, 512U, largeNative));
    EXPECT_EQ(ResolveSwitchTexturePackLimits(false, 256U, 512U, 0U).MaxDimension, 2048U);

    // Unknown native dimensions stay conservative (2048px) unless explicitly capped.
    EXPECT_EQ(ResolveSwitchTexturePackLimits(false, 0U, 0U, 0U).MaxDimension, 2048U);
    EXPECT_EQ(ResolveSwitchTexturePackLimits(false, 0U, 0U, 1024U).MaxDimension, 1024U);

    // 3D world textures (< 512px native) default to 1024px / 4 MiB when
    // TextureCacheEnabled is false or in constrained applet mode, and allow
    // 2048px (4 MiB in BC7, 16 MiB transient RGBA8 decode) when BC7 texcache
    // is active outside constrained applet mode.
    const auto worldDefault = ResolveSwitchTexturePackLimits(false, 256U, 256U, 0U);
    EXPECT_EQ(worldDefault.MaxDimension, 1024U);
    EXPECT_EQ(worldDefault.MaxBytes, 4ULL << 20);
    const auto worldTexCache = ResolveSwitchTexturePackLimits(false, 256U, 256U, 0U, true, false);
    EXPECT_EQ(worldTexCache.MaxDimension, 2048U);
    EXPECT_EQ(worldTexCache.MaxBytes, 16ULL << 20);
    const auto worldAppletTexCache = ResolveSwitchTexturePackLimits(false, 256U, 256U, 0U, true, true);
    EXPECT_EQ(worldAppletTexCache.MaxDimension, 1024U);
    EXPECT_EQ(worldAppletTexCache.MaxBytes, 4ULL << 20);

    // Explicit config overrides scale the 3D world cap cleanly (16 MiB for 2048px
    // so square 2048x2048 RGBA8 world sheets are not halved back down to 1024px).
    const auto world4k = ResolveSwitchTexturePackLimits(false, 256U, 256U, 2048U);
    EXPECT_EQ(world4k.MaxDimension, 2048U);
    EXPECT_EQ(world4k.MaxBytes, 16ULL << 20);
    const auto world1024Override = ResolveSwitchTexturePackLimits(false, 256U, 256U, 1024U, true, false);
    EXPECT_EQ(world1024Override.MaxDimension, 1024U);
    EXPECT_EQ(world1024Override.MaxBytes, 4ULL << 20);
    const auto world512 = ResolveSwitchTexturePackLimits(false, 128U, 128U, 512U);
    EXPECT_EQ(world512.MaxDimension, 512U);
    EXPECT_EQ(world512.MaxBytes, 1ULL << 20);
}

TEST_F(Sm3dlAzaharTexturePackTest, SwitchStreamMaxDimPreserves4096UiR8FontsAnd2048WorldTextures) {
    using namespace Sm3dl::Renderer;

    // 1. Pure streaming-ceiling and byte-cap policy unit assertions.
    const auto fontLimits = ResolveSwitchTexturePackLimits(true, 1024U, 1024U, 0U);
    EXPECT_EQ(ComputeAzaharStreamMaxDim(fontLimits, true, 1024U, 1024U), 4096U);
    EXPECT_FALSE(ShouldDownscaleForSwitchByteCap(4096U, 4096U, 1U, true, 1024U, 1024U, fontLimits));
    EXPECT_TRUE(ShouldDownscaleForSwitchByteCap(4096U, 4096U, 4U, true, 1024U, 1024U, fontLimits));
    EXPECT_FALSE(ShouldDownscaleForSwitchByteCap(2048U, 2048U, 4U, true, 1024U, 1024U, fontLimits));

    const auto ui512Limits = ResolveSwitchTexturePackLimits(true, 512U, 512U, 0U);
    EXPECT_EQ(ComputeAzaharStreamMaxDim(ui512Limits, true, 512U, 512U), 2048U);
    EXPECT_FALSE(ShouldDownscaleForSwitchByteCap(2048U, 2048U, 4U, true, 512U, 512U, ui512Limits));

    const auto world2kLimits = ResolveSwitchTexturePackLimits(false, 256U, 256U, 2048U);
    EXPECT_EQ(ComputeAzaharStreamMaxDim(world2kLimits, false, 256U, 256U), 2048U);
    EXPECT_FALSE(ShouldDownscaleForSwitchByteCap(2048U, 2048U, 4U, false, 256U, 256U, world2kLimits));

    const auto worldAutoLimits = ResolveSwitchTexturePackLimits(false, 256U, 256U, 0U);
    EXPECT_EQ(ComputeAzaharStreamMaxDim(worldAutoLimits, false, 256U, 256U), 1024U);
    EXPECT_TRUE(ShouldDownscaleForSwitchByteCap(2048U, 2048U, 4U, false, 256U, 256U, worldAutoLimits));
    EXPECT_FALSE(ShouldDownscaleForSwitchByteCap(1024U, 1024U, 4U, false, 256U, 256U, worldAutoLimits));

    // 2. End-to-end decode verification with Switch limits enforced on real PNGs:
    //    - 1024x1024 A4 (fmt=11) 8192x8192 UI font -> 4096x4096 R8Alpha (16 MiB)
    //    - 512x512 RGBA8 (fmt=0) 8192x8192 UI -> 2048x2048 Rgba8 (16 MiB)
    //    - 1024x1024 RGBA8 (fmt=0) 8192x8192 UI -> 2048x2048 Rgba8 (16 MiB)
    //    - 256x256 world 2048x2048 RGBA8 with MaxWorldDimension=2048 -> 2048x2048 Rgba8 (16 MiB)
    const auto loadDir = Root / "switch_stream_max_dim_pack";
    std::filesystem::create_directories(loadDir);
    {
        std::ofstream packJson(loadDir / "pack.json");
        packJson << nlohmann::json{
            {"name", "Switch Stream Cap Test Pack"},
            {"options", {{"use_new_hash", true}, {"flip_png_files", true}}},
        };
    }

    const std::vector<uint8_t> fontNative(16U, 0xA1U);
    const std::vector<uint8_t> ui512Native(16U, 0xB2U);
    const std::vector<uint8_t> ui1024Native(16U, 0xC3U);
    const std::vector<uint8_t> worldNative(16U, 0xD4U);
    const uint64_t fontHash = AzaharCityHash64(fontNative);
    const uint64_t ui512Hash = AzaharCityHash64(ui512Native);
    const uint64_t ui1024Hash = AzaharCityHash64(ui1024Native);
    const uint64_t worldHash = AzaharCityHash64(worldNative);

    // Pure-alpha 8192x8192 font PNG (RGB=(0,0,0), alpha=200 -> classifies as R8Alpha on fmt=11).
    {
        std::vector<uint8_t> fontPixels(8192ULL * 8192ULL * 4U, 0U);
        for (size_t i = 3U; i < fontPixels.size(); i += 4U) {
            fontPixels[i] = 200U;
        }
        WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(1024U, 1024U, fontHash, 11U, 0U),
                              8192U, 8192U, fontPixels);
    }
    // Full-color 8192x8192 RGBA8 PNG (distinct R/G/B so it stays Rgba8, 4 B/px).
    const auto ui512Path = loadDir / MakeAzaharTextureFilename(512U, 512U, ui512Hash, 0U, 0U);
    const auto ui1024Path = loadDir / MakeAzaharTextureFilename(1024U, 1024U, ui1024Hash, 0U, 0U);
    {
        std::vector<uint8_t> colorPixels(8192ULL * 8192ULL * 4U, 0U);
        for (size_t i = 0U; i < colorPixels.size(); i += 4U) {
            colorPixels[i + 0U] = 220U;
            colorPixels[i + 1U] = 110U;
            colorPixels[i + 2U] = 40U;
            colorPixels[i + 3U] = 255U;
        }
        WriteAzaharTexturePng(ui512Path, 8192U, 8192U, colorPixels);
        std::filesystem::copy_file(ui512Path, ui1024Path);
    }
    // Full-color 2048x2048 world PNG.
    {
        std::vector<uint8_t> worldPixels(2048ULL * 2048ULL * 4U, 0U);
        for (size_t i = 0U; i < worldPixels.size(); i += 4U) {
            worldPixels[i + 0U] = 80U;
            worldPixels[i + 1U] = 190U;
            worldPixels[i + 2U] = 60U;
            worldPixels[i + 3U] = 255U;
        }
        WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(256U, 256U, worldHash, 0U, 0U),
                              2048U, 2048U, worldPixels);
    }

    AzaharTexturePackRuntime runtime;
    runtime.SetProactivePrewarmBudgetBytesForTest(0U);
    runtime.SetEnforceSwitchTextureLimitsForTest(true);
    runtime.Configure({
        .LoadCustomTextures = true,
        .CompactFormats = true,
        .MaxWorldDimension = 2048U,
        .UserDirectory = Root,
        .LoadDirectory = loadDir,
    });
    runtime.WaitForPendingLoads();

    // 1024x1024 A4 (fmt=11) 8192x8192 UI font -> 4096x4096 R8Alpha (16 MiB).
    const auto fontRepl = runtime.ResolveAndMaybeDump({
        .Width = 1024U,
        .Height = 1024U,
        .NativeFormat = 11U,
        .MipLevel = 0U,
        .NativeBytes = fontNative,
        .UiTexture = true,
    });
    ASSERT_NE(fontRepl, nullptr);
    EXPECT_EQ(fontRepl->Width, 4096U);
    EXPECT_EQ(fontRepl->Height, 4096U);
    EXPECT_EQ(fontRepl->Format, AzaharTexturePixelFormat::R8Alpha);
    EXPECT_EQ(fontRepl->BasePixelSpan().size(), 16ULL << 20);

    // 512x512 RGBA8 8192x8192 UI -> bounded to 2048x2048 Rgba8 (16 MiB).
    const auto ui512Repl = runtime.ResolveAndMaybeDump({
        .Width = 512U,
        .Height = 512U,
        .NativeFormat = 0U,
        .MipLevel = 0U,
        .NativeBytes = ui512Native,
        .UiTexture = true,
    });
    ASSERT_NE(ui512Repl, nullptr);
    EXPECT_EQ(ui512Repl->Width, 2048U);
    EXPECT_EQ(ui512Repl->Height, 2048U);
    EXPECT_EQ(ui512Repl->Format, AzaharTexturePixelFormat::Rgba8);
    EXPECT_EQ(ui512Repl->BasePixelSpan().size(), 16ULL << 20);

    // 1024x1024 RGBA8 8192x8192 UI -> streamed to 4096, then bounded by UiKeepMaxBytes to 2048x2048 (16 MiB).
    const auto ui1024Repl = runtime.ResolveAndMaybeDump({
        .Width = 1024U,
        .Height = 1024U,
        .NativeFormat = 0U,
        .MipLevel = 0U,
        .NativeBytes = ui1024Native,
        .UiTexture = true,
    });
    ASSERT_NE(ui1024Repl, nullptr);
    EXPECT_EQ(ui1024Repl->Width, 2048U);
    EXPECT_EQ(ui1024Repl->Height, 2048U);
    EXPECT_EQ(ui1024Repl->Format, AzaharTexturePixelFormat::Rgba8);
    EXPECT_EQ(ui1024Repl->BasePixelSpan().size(), 16ULL << 20);

    // 256x256 world 2048x2048 with hd_texture_max_dim=2048 -> stays full 2048x2048 (not halved to 1024).
    const auto worldRepl = runtime.ResolveAndMaybeDump({
        .Width = 256U,
        .Height = 256U,
        .NativeFormat = 0U,
        .MipLevel = 0U,
        .NativeBytes = worldNative,
        .UiTexture = false,
    });
    ASSERT_NE(worldRepl, nullptr);
    EXPECT_EQ(worldRepl->Width, 2048U);
    EXPECT_EQ(worldRepl->Height, 2048U);
    EXPECT_EQ(worldRepl->Format, AzaharTexturePixelFormat::Rgba8);
    EXPECT_EQ(worldRepl->BasePixelSpan().size(), 16ULL << 20);
}

TEST_F(Sm3dlAzaharTexturePackTest, ProactiveUiAndSmallTexturePredecodeRespectsBudget) {
    using namespace Sm3dl::Renderer;

    EXPECT_TRUE(IsProactiveUiTexturePath("UI/file_select_card.png"));
    EXPECT_TRUE(IsProactiveUiTexturePath("pack/HUD/coin_icon.png"));
    EXPECT_TRUE(IsProactiveUiTexturePath("fonts/main_font_0.png"));
    EXPECT_TRUE(IsProactiveUiTexturePath("title/logo_badge.png"));
    EXPECT_FALSE(IsProactiveUiTexturePath("World/castle_brick_01.png"));
    EXPECT_FALSE(IsProactiveUiTexturePath("characters/mario_cap.png"));

    const auto loadDir = Root / "proactive_ui_predecode";
    const auto uiDir = loadDir / "UI";
    const auto worldDir = loadDir / "World";
    std::filesystem::create_directories(uiDir);
    std::filesystem::create_directories(worldDir);
    {
        std::ofstream packJson(loadDir / "pack.json");
        packJson << nlohmann::json{
            {"name", "Proactive UI Pack"},
            {"options", {{"use_new_hash", true}, {"flip_png_files", true}}},
        };
    }

    const std::vector<uint8_t> uiNative(32U * 32U * 4U, 0x22U);
    const std::vector<uint8_t> uiNative2(32U * 32U * 4U, 0x33U);
    const std::vector<uint8_t> worldSmallNative(32U * 32U * 4U, 0x44U);
    const uint64_t uiHash = AzaharCityHash64(uiNative);
    const uint64_t uiHash2 = AzaharCityHash64(uiNative2);
    const uint64_t worldSmallHash = AzaharCityHash64(worldSmallNative);
    const std::vector<uint8_t> uiHd(64U * 64U * 4U, 210U);
    const std::vector<uint8_t> uiHd2(64U * 64U * 4U, 180U);
    const std::vector<uint8_t> worldHd(64U * 64U * 4U, 95U);

    WriteAzaharTexturePng(uiDir / MakeAzaharTextureFilename(32U, 32U, uiHash, 0U, 0U), 64U, 64U, uiHd);
    WriteAzaharTexturePng(uiDir / MakeAzaharTextureFilename(32U, 32U, uiHash2, 0U, 0U), 64U, 64U, uiHd2);
    WriteAzaharTexturePng(worldDir / MakeAzaharTextureFilename(32U, 32U, worldSmallHash, 0U, 0U),
                          64U, 64U, worldHd);

    AzaharTexturePackRuntime runtime;
    runtime.SetProactivePrewarmBudgetBytesForTest(256ULL * 1024ULL);
    runtime.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = loadDir,
    });
    runtime.WaitForPendingLoads();
    runtime.WaitForProactivePrewarm();

    // Only Tier-1 explicit UI/HUD paths are proactively predecoded (flat/world
    // <=512x512 textures are NOT flooded into the proactive queue).
    EXPECT_EQ(runtime.ProactivePrewarmLoadedCount(), 2U);
    EXPECT_LE(runtime.ProactivePrewarmResidentBytes(), 256ULL * 1024ULL);

    // Zero-wait live resolve for UI immediately hits RAM (0 ms stall, zero pop-in).
    const auto uiRes = runtime.ResolveOrQueue({
        .Width = 32U,
        .Height = 32U,
        .NativeFormat = 0U,
        .MipLevel = 0U,
        .NativeBytes = uiNative,
        .UiTexture = true,
        .SyncWaitMs = 0U,
    });
    ASSERT_EQ(uiRes.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(uiRes.Replacement, nullptr);
    EXPECT_EQ(uiRes.Replacement->Width, 64U);
    EXPECT_TRUE(uiRes.Replacement->UiTexture);

    // Small world texture was NOT flooded proactively; it decodes on demand.
    const auto worldRes = runtime.ResolveOrQueue({
        .Width = 32U,
        .Height = 32U,
        .NativeFormat = 0U,
        .MipLevel = 0U,
        .NativeBytes = worldSmallNative,
        .UiTexture = false,
        .SyncWaitMs = 0U,
    });
    EXPECT_EQ(worldRes.State, AzaharTextureResolveState::Pending);
    runtime.WaitForPendingLoads();

    // Strict RAM budget cap: with budget = 16 KiB (exact size of one 64x64 RGBA8),
    // only 1 proactive UI texture stays resident.
    AzaharTexturePackRuntime capped;
    capped.SetProactivePrewarmBudgetBytesForTest(64U * 64U * 4U);
    capped.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = loadDir,
    });
    capped.WaitForPendingLoads();
    capped.WaitForProactivePrewarm();
    EXPECT_EQ(capped.ProactivePrewarmLoadedCount(), 1U);
    EXPECT_LE(capped.ProactivePrewarmResidentBytes(), 64U * 64U * 4U);
}

TEST_F(Sm3dlAzaharTexturePackTest, BootPrewarmSeedUiFlagMergeUnionAndUpgradeKeepsCachedHd) {
    using namespace Sm3dl::Renderer;

    const auto loadDir = Root / "flat_title_pack";
    std::filesystem::create_directories(loadDir);
    {
        std::ofstream packJson(loadDir / "pack.json");
        packJson << nlohmann::json{
            {"name", "Flat Title Pack"},
            {"options", {{"use_new_hash", true}, {"flip_png_files", true}}},
        };
    }

    const std::vector<uint8_t> logoNative(32U * 32U * 4U, 0x51U);
    const std::vector<uint8_t> upgradeNative(32U * 32U * 4U, 0x62U);
    const std::vector<uint8_t> worldNative(32U * 32U * 4U, 0x73U);
    const uint64_t logoHash = AzaharCityHash64(logoNative);
    const uint64_t upgradeHash = AzaharCityHash64(upgradeNative);
    const uint64_t worldHash = AzaharCityHash64(worldNative);
    const std::vector<uint8_t> hdPixels(64U * 64U * 4U, 220U);

    // Flat pack directory (no UI/ subfolder): every file sits directly in loadDir.
    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(32U, 32U, logoHash, 0U, 0U), 64U, 64U, hdPixels);
    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(32U, 32U, upgradeHash, 0U, 0U), 64U, 64U, hdPixels);
    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(32U, 32U, worldHash, 0U, 0U), 64U, 64U, hdPixels);

    // 1. SetBootPrewarmSeeds copies UiTexture and ORs duplicate seed hashes
    //    so built-in Title/File Select seeds decode directly with UiTexture=true.
    const auto manifestPath = Root / "boot_prewarm_union.txt";
    {
        // Pre-populate manifest with upgradeHash marked UiTexture=false (old manifest),
        // then observe it as UiTexture=true and verify MergeBootPrewarmUnionLocked ORs UiTexture.
        std::ofstream mf(manifestPath);
        mf << "v1\n"
           << std::hex << std::nouppercase << std::setw(16) << std::setfill('0') << upgradeHash
           << " 1 32 32 0 0\n";
    }

    AzaharTexturePackRuntime rt;
    rt.SetBootPrewarmSeeds({{
        AzaharBootPrewarmSeed{logoHash, true, 32U, 32U, 0U, false, true},
        AzaharBootPrewarmSeed{logoHash, true, 32U, 32U, 0U, true, true},
        AzaharBootPrewarmSeed{worldHash, true, 32U, 32U, 0U, false, false},
    }});
    rt.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = loadDir,
        .PrewarmCachePath = manifestPath,
    });
    rt.WaitForPendingLoads();
    rt.WaitForProactivePrewarm();

    // Non-blocking world seed must NOT be counted in BootPrewarmProgress blocking total
    // (only logoHash was blocking=true, upgradeHash was non-UI manifest), yet still
    // prewarmed asynchronously so it resolves immediately at SyncWaitMs=0.
    uint32_t prewarmDone = 0U;
    uint32_t prewarmTotal = 0U;
    EXPECT_FALSE(rt.BootPrewarmProgress(prewarmDone, prewarmTotal));
    EXPECT_EQ(prewarmTotal, 1U);
    EXPECT_EQ(prewarmDone, 1U);
    const auto worldSeedRes = rt.ResolveOrQueue({
        .Width = 32U,
        .Height = 32U,
        .NativeFormat = 0U,
        .MipLevel = 0U,
        .NativeBytes = worldNative,
        .UiTexture = false,
        .SyncWaitMs = 0U,
    });
    ASSERT_EQ(worldSeedRes.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(worldSeedRes.Replacement, nullptr);

    // Flat pack must NOT flood proactive queue with world textures.
    EXPECT_EQ(rt.ProactivePrewarmLoadedCount(), 0U);

    // Built-in seed with UiTexture=true (OR'd across duplicates) is already
    // decoded at UiTexture=true with zero upgrade and zero wait.
    const auto logoRes = rt.ResolveOrQueue({
        .Width = 32U,
        .Height = 32U,
        .NativeFormat = 0U,
        .MipLevel = 0U,
        .NativeBytes = logoNative,
        .UiTexture = true,
        .SyncWaitMs = 0U,
    });
    ASSERT_EQ(logoRes.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(logoRes.Replacement, nullptr);
    EXPECT_TRUE(logoRes.Replacement->UiTexture);
    EXPECT_FALSE(logoRes.UpgradePending);

    // 2. upgradeHash was prewarmed from the old manifest with UiTexture=false.
    //    Requesting it with UiTexture=true and SyncWaitMs=0 queues an upgrade
    //    into mPendingLoadGenerations, yet MUST still return Ready + cached HD
    //    replacement (NEVER Pending/nullptr -> zero native blurry flash!).
    const auto upgradeRes = rt.ResolveOrQueue({
        .Width = 32U,
        .Height = 32U,
        .NativeFormat = 0U,
        .MipLevel = 0U,
        .NativeBytes = upgradeNative,
        .UiTexture = true,
        .SyncWaitMs = 0U,
    });
    ASSERT_EQ(upgradeRes.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(upgradeRes.Replacement, nullptr);
    rt.WaitForPendingLoads();
    const auto upgradedPoll = rt.PollQueued(upgradeHash, 0U);
    ASSERT_EQ(upgradedPoll.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(upgradedPoll.Replacement, nullptr);
    EXPECT_TRUE(upgradedPoll.Replacement->UiTexture);
    EXPECT_FALSE(upgradedPoll.UpgradePending);

    // 3. Shutdown flushes manifest; MergeBootPrewarmUnionLocked must have OR'd
    //    UiTexture=true for upgradeHash instead of keeping the old UiTexture=0.
    rt.Shutdown();
    {
        std::ifstream mfIn(manifestPath);
        std::string line;
        bool sawUpgradedUi = false;
        std::ostringstream wantHex;
        wantHex << std::hex << std::nouppercase << std::setw(16) << std::setfill('0') << upgradeHash;
        while (std::getline(mfIn, line)) {
            if (line.find(wantHex.str()) != std::string::npos) {
                sawUpgradedUi = line.ends_with(" 1") || line.ends_with(" 1\r");
            }
        }
        EXPECT_TRUE(sawUpgradedUi);
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, StreamingLegacyHashMatchesReferenceFlippedBuffer) {
    using namespace Sm3dl::Renderer;
    // Reference implementation matching the original heap-allocated
    // MakeLegacyHashBytes (Morton8 detile + bottom-up flip for fmt 0..4,
    // bottom-up RGBA8 row flip for fmt 5..13).
    const auto morton8 = [](uint32_t x, uint32_t y) noexcept -> uint32_t {
        return ((x & 1U) << 0U) | ((y & 1U) << 1U) | ((x & 2U) << 1U) |
               ((y & 2U) << 2U) | ((x & 4U) << 2U) | ((y & 4U) << 3U);
    };
    const auto alignedDim = [](uint32_t v) noexcept -> uint32_t {
        return std::max<uint32_t>(8U, (v + 7U) & ~7U);
    };
    const auto referenceLegacyHash = [&](const AzaharTextureRequest& req) -> uint64_t {
        if (req.NativeFormat >= 5U) {
            const size_t rowBytes = static_cast<size_t>(req.Width) * 4U;
            std::vector<uint8_t> flipped(rowBytes * req.Height);
            for (uint32_t y = 0U; y < req.Height; ++y) {
                const uint32_t srcY = req.Height - 1U - y;
                std::memcpy(flipped.data() + static_cast<size_t>(y) * rowBytes,
                            req.NativeRgba8.data() + static_cast<size_t>(srcY) * rowBytes,
                            rowBytes);
            }
            return AzaharCityHash64(flipped);
        }
        constexpr std::array<uint8_t, 5> bppTable{4U, 3U, 2U, 2U, 2U};
        const uint32_t bpp = bppTable[req.NativeFormat];
        const uint32_t alignedW = alignedDim(req.Width);
        std::vector<uint8_t> detiled(static_cast<size_t>(req.Width) * req.Height * bpp);
        for (uint32_t y = 0U; y < req.Height; ++y) {
            for (uint32_t x = 0U; x < req.Width; ++x) {
                const uint32_t tile = (y / 8U) * (alignedW / 8U) + (x / 8U);
                const size_t src = static_cast<size_t>(tile * 64U + morton8(x % 8U, y % 8U)) * bpp;
                const size_t dst =
                    (static_cast<size_t>(req.Height - 1U - y) * req.Width + x) * bpp;
                std::memcpy(detiled.data() + dst, req.NativeBytes.data() + src, bpp);
            }
        }
        return AzaharCityHash64(detiled);
    };

    const auto fillPattern = [](size_t n, uint32_t seed) {
        std::vector<uint8_t> data(n);
        uint32_t x = seed | 1U;
        for (size_t i = 0U; i < n; ++i) {
            x = x * 1664525U + 1013904223U;
            data[i] = static_cast<uint8_t>(x >> 24U);
        }
        return data;
    };

    // Exercise formats 0..4 (Morton detile) and 5, 12, 13 (RGBA8 flip) across
    // <=64B, odd/unaligned row widths, and 64B-aligned sizes up to 1024x1024.
    struct Case {
        uint16_t Width;
        uint16_t Height;
        uint8_t Format;
    };
    const std::vector<Case> cases = {
        {2U, 2U, 0U},     {4U, 4U, 0U},     {7U, 5U, 0U},     {8U, 8U, 0U},
        {13U, 11U, 0U},   {16U, 16U, 0U},   {32U, 24U, 0U},   {64U, 64U, 0U},
        {3U, 3U, 1U},     {8U, 4U, 1U},     {16U, 16U, 1U},   {24U, 17U, 1U},
        {4U, 4U, 2U},     {8U, 8U, 2U},     {12U, 9U, 3U},    {32U, 16U, 4U},
        {2U, 2U, 5U},     {4U, 4U, 12U},    {7U, 5U, 13U},    {8U, 8U, 13U},
        {13U, 11U, 13U},  {16U, 16U, 13U},  {64U, 32U, 12U},  {256U, 128U, 13U},
        {1024U, 1024U, 13U},
    };
    for (size_t idx = 0U; idx < cases.size(); ++idx) {
        const auto& tc = cases[idx];
        std::vector<uint8_t> nativeBytes;
        std::vector<uint8_t> rgba8;
        if (tc.Format >= 5U) {
            nativeBytes = fillPattern(64U, static_cast<uint32_t>(idx + 1U));
            rgba8 = fillPattern(static_cast<size_t>(tc.Width) * tc.Height * 4U,
                                static_cast<uint32_t>(idx * 37U + 9U));
        } else {
            constexpr std::array<uint8_t, 5> bppTable{4U, 3U, 2U, 2U, 2U};
            const size_t tiledBytes =
                static_cast<size_t>(alignedDim(tc.Width)) * alignedDim(tc.Height) * bppTable[tc.Format];
            nativeBytes = fillPattern(tiledBytes, static_cast<uint32_t>(idx * 53U + 5U));
        }
        AzaharTextureRequest req{};
        req.Width = tc.Width;
        req.Height = tc.Height;
        req.NativeFormat = tc.Format;
        req.NativeBytes = nativeBytes;
        req.NativeRgba8 = rgba8;
        std::string err;
        const uint64_t got = ComputeAzaharTextureHash(req, /*useNewHash=*/false, &err);
        EXPECT_TRUE(err.empty()) << "case " << idx << ": " << err;
        EXPECT_EQ(got, referenceLegacyHash(req))
            << "mismatch on " << tc.Width << "x" << tc.Height << " fmt=" << int{tc.Format};
    }

    // Truncated native buffer must still report the exact truncation error.
    const std::vector<uint8_t> truncated(16U, 0x5AU);
    AzaharTextureRequest badReq{};
    badReq.Width = 16U;
    badReq.Height = 16U;
    badReq.NativeFormat = 0U;
    badReq.NativeBytes = truncated;
    std::string badErr;
    EXPECT_EQ(ComputeAzaharTextureHash(badReq, /*useNewHash=*/false, &badErr), 0U);
    EXPECT_NE(badErr.find("truncated"), std::string::npos);
}

TEST_F(Sm3dlAzaharTexturePackTest, SetBootPrewarmSeedsAfterRebuildEnqueuesAndDecodes) {
    using namespace Sm3dl::Renderer;
    const auto loadDir = Root / "late_seeds_pack";
    std::filesystem::create_directories(loadDir);
    {
        std::ofstream packJson(loadDir / "pack.json");
        packJson << nlohmann::json{
            {"name", "Late Seeds Pack"},
            {"options", {{"use_new_hash", true}, {"flip_png_files", true}}},
        };
    }

    const std::vector<uint8_t> slide1Native(32U * 32U * 4U, 0x21U);
    const std::vector<uint8_t> slide2Native(32U * 32U * 4U, 0x42U);
    const std::vector<uint8_t> bgNative(32U * 32U * 4U, 0x63U);
    const std::vector<uint8_t> cachedNative(32U * 32U * 4U, 0x84U);
    const uint64_t slide1Hash = AzaharCityHash64(slide1Native);
    const uint64_t slide2Hash = AzaharCityHash64(slide2Native);
    const uint64_t bgHash = AzaharCityHash64(bgNative);
    const uint64_t cachedHash = AzaharCityHash64(cachedNative);
    const std::vector<uint8_t> hdPixels(64U * 64U * 4U, 210U);

    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(32U, 32U, slide1Hash, 0U, 0U), 64U, 64U, hdPixels);
    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(32U, 32U, slide2Hash, 0U, 0U), 64U, 64U, hdPixels);
    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(32U, 32U, bgHash, 0U, 0U), 64U, 64U, hdPixels);
    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(32U, 32U, cachedHash, 0U, 0U), 64U, 64U, hdPixels);

    // 1. Configure and finish Rebuild() BEFORE SetBootPrewarmSeeds() is called
    //    (mirrors Deko3dBeginEarlyTexturePackInit finishing before title hooks).
    AzaharTexturePackRuntime rt;
    rt.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = loadDir,
    });
    rt.WaitForPendingLoads();
    ASSERT_TRUE(rt.IsIndexReady());

    uint32_t prewarmDone = 99U;
    uint32_t prewarmTotal = 99U;
    EXPECT_FALSE(rt.BootPrewarmProgress(prewarmDone, prewarmTotal));
    EXPECT_EQ(prewarmTotal, 0U);
    EXPECT_EQ(prewarmDone, 0U);

    // Pre-populate cachedHash in mReplacementCache so we verify it is NOT re-queued.
    const auto preRes = rt.ResolveAndMaybeDump({
        .Width = 32U,
        .Height = 32U,
        .NativeFormat = 0U,
        .MipLevel = 0U,
        .NativeBytes = cachedNative,
        .UiTexture = true,
    });
    ASSERT_NE(preRes, nullptr);

    // 2. Register seeds AFTER Rebuild() has already completed and set mBootPrewarmQueued.
    rt.SetBootPrewarmSeeds({{
        AzaharBootPrewarmSeed{slide1Hash, true, 32U, 32U, 0U, true, true},
        AzaharBootPrewarmSeed{slide2Hash, true, 32U, 32U, 0U, true, true},
        AzaharBootPrewarmSeed{bgHash, true, 32U, 32U, 0U, false, false},
        AzaharBootPrewarmSeed{cachedHash, true, 32U, 32U, 0U, true, true},
        AzaharBootPrewarmSeed{0xDEADBEEFCAFEBABEULL, true, 32U, 32U, 0U, true, true},
    }});
    rt.WaitForPendingLoads();

    // Only the 2 newly matched blocking seeds (slide1, slide2) should be counted
    // in blocking total; cachedHash, bgHash (non-blocking), and unmatched are excluded.
    EXPECT_FALSE(rt.BootPrewarmProgress(prewarmDone, prewarmTotal));
    EXPECT_EQ(prewarmTotal, 2U);
    EXPECT_EQ(prewarmDone, 2U);

    // All three newly matched seeds (blocking UI + non-blocking) must resolve
    // immediately from cache at SyncWaitMs=0 with matching UiTexture flags.
    const auto s1 = rt.ResolveOrQueue({
        .Width = 32U, .Height = 32U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = slide1Native, .UiTexture = true, .SyncWaitMs = 0U,
    });
    ASSERT_EQ(s1.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(s1.Replacement, nullptr);
    EXPECT_TRUE(s1.Replacement->UiTexture);

    const auto s2 = rt.ResolveOrQueue({
        .Width = 32U, .Height = 32U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = slide2Native, .UiTexture = true, .SyncWaitMs = 0U,
    });
    ASSERT_EQ(s2.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(s2.Replacement, nullptr);
    EXPECT_TRUE(s2.Replacement->UiTexture);

    const auto bg = rt.ResolveOrQueue({
        .Width = 32U, .Height = 32U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = bgNative, .UiTexture = false, .SyncWaitMs = 0U,
    });
    ASSERT_EQ(bg.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(bg.Replacement, nullptr);

    // 3. Re-registering the same seeds must not re-queue cached entries or bump totals.
    rt.SetBootPrewarmSeeds({{
        AzaharBootPrewarmSeed{slide1Hash, true, 32U, 32U, 0U, true, true},
        AzaharBootPrewarmSeed{slide2Hash, true, 32U, 32U, 0U, true, true},
    }});
    rt.WaitForPendingLoads();
    EXPECT_FALSE(rt.BootPrewarmProgress(prewarmDone, prewarmTotal));
    EXPECT_EQ(prewarmTotal, 2U);
    EXPECT_EQ(prewarmDone, 2U);
}

TEST_F(Sm3dlAzaharTexturePackTest, WorkerPreAppliesColorTransformBeforeMipsAndInvalidatesOnRevisionChange) {
    using namespace Sm3dl::Renderer;

    static uint64_t gRevision = 1U;
    static uint64_t gTargetHash = 0U;
    struct RestoreGuard {
        ~RestoreGuard() { SetTextureColorTransformHooks({}); }
    } restore;

    const auto loadDir = Root / "worker_ct_pack";
    std::filesystem::create_directories(loadDir);
    {
        std::ofstream packJson(loadDir / "pack.json");
        packJson << nlohmann::json{{"options", {{"use_new_hash", true}, {"flip_png_files", true}}}};
    }

    const std::vector<uint8_t> nativeBytes(16U * 16U * 4U, 0x3AU);
    const uint64_t hash = AzaharCityHash64(nativeBytes);
    gTargetHash = hash;
    gRevision = 11U;

    std::vector<uint8_t> srcRgba(32U * 32U * 4U, 0U);
    for (size_t i = 0U; i < srcRgba.size(); i += 4U) {
        srcRgba[i + 0U] = 40U;
        srcRgba[i + 1U] = 80U;
        srcRgba[i + 2U] = 120U;
        srcRgba[i + 3U] = 255U;
    }
    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(16U, 16U, hash, 0U, 0U), 32U, 32U, srcRgba);

    SetTextureColorTransformHooks({
        .Revision = []() noexcept -> uint64_t { return gRevision; },
        .MatchesTexture = [](uint64_t newHash, uint64_t) noexcept -> bool { return newHash == gTargetHash; },
        .TransformRgba8 = [](uint64_t, uint64_t, uint32_t w, uint32_t h, uint8_t* rgba) noexcept {
            const uint8_t add = (gRevision == 11U) ? 100U : 180U;
            for (size_t i = 0U; i < static_cast<size_t>(w) * h * 4U; i += 4U) {
                rgba[i + 0U] = static_cast<uint8_t>(rgba[i + 0U] + add);
            }
        },
        .NeedsLegacyHash = false,
    });

    AzaharTexturePackRuntime rt;
    rt.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .UserDirectory = Root,
        .LoadDirectory = loadDir,
    });
    rt.WaitForPendingLoads();

    // Verify SceneTransitionUploadBoost tracks the explicit allowUploadBoost flag.
    rt.SetSceneTransitionSync(true, false, false);
    EXPECT_TRUE(rt.SceneTransitionSync());
    EXPECT_FALSE(rt.SceneTransitionUploadBoost());
    rt.SetSceneTransitionSync(true, false, true);
    EXPECT_TRUE(rt.SceneTransitionUploadBoost());
    rt.SetSceneTransitionSync(false, false, false);
    EXPECT_FALSE(rt.SceneTransitionUploadBoost());

    // First decode under revision 11: worker pre-applies color transform before mip generation.
    const AzaharTextureRequest req{
        .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeBytes, .SyncWaitMs = 0U,
    };
    const auto queued1 = rt.ResolveOrQueue(req);
    EXPECT_EQ(queued1.State, AzaharTextureResolveState::Pending);
    rt.WaitForPendingLoads();
    const auto ready1 = rt.PollQueued(hash);
    ASSERT_EQ(ready1.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(ready1.Replacement, nullptr);
    EXPECT_TRUE(ready1.Replacement->ColorTransformApplied);
    EXPECT_EQ(ready1.Replacement->ColorTransformRevision, 11U);
    ASSERT_NE(ready1.Replacement->Rgba8, nullptr);
    EXPECT_EQ((*ready1.Replacement->Rgba8)[0], 140U);
    ASSERT_NE(ready1.Replacement->ExtraMipsRgba8, nullptr);
    ASSERT_FALSE(ready1.Replacement->ExtraMipsRgba8->empty());
    EXPECT_EQ((*ready1.Replacement->ExtraMipsRgba8)[0][0], 140U);

    // Bump revision to 12: stale cached entry must not be returned; re-decode applies revision 12.
    gRevision = 12U;
    EXPECT_EQ(rt.PollQueued(hash).State, AzaharTextureResolveState::Missing);
    const auto queued2 = rt.ResolveOrQueue(req);
    EXPECT_EQ(queued2.State, AzaharTextureResolveState::Pending);
    rt.WaitForPendingLoads();
    const auto ready2 = rt.PollQueued(hash);
    ASSERT_EQ(ready2.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(ready2.Replacement, nullptr);
    EXPECT_TRUE(ready2.Replacement->ColorTransformApplied);
    EXPECT_EQ(ready2.Replacement->ColorTransformRevision, 12U);
    EXPECT_EQ((*ready2.Replacement->Rgba8)[0], 220U);
    ASSERT_NE(ready2.Replacement->ExtraMipsRgba8, nullptr);
    EXPECT_EQ((*ready2.Replacement->ExtraMipsRgba8)[0][0], 220U);
}

TEST_F(Sm3dlAzaharTexturePackTest, CollectReadyBootPrewarmReplacementsReturnsPredecodedSeeds) {
    using namespace Sm3dl::Renderer;
    const auto loadDir = Root / "load_boot_preupload";
    std::filesystem::create_directories(loadDir);
    WriteTextFile(loadDir / "pack.json", R"({"name":"PreuploadTest","use_new_hash":true})");

    const std::vector<uint8_t> nativeA(16U * 16U * 4U, 0x11U);
    const std::vector<uint8_t> nativeB(16U * 16U * 4U, 0x22U);
    const uint64_t hashA = AzaharCityHash64(nativeA);
    const uint64_t hashB = AzaharCityHash64(nativeB);
    std::vector<uint8_t> rgbaA(32U * 32U * 4U, 0xAAU);
    std::vector<uint8_t> rgbaB(32U * 32U * 4U, 0xBBU);
    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(16U, 16U, hashA, 0U, 0U), 32U, 32U, rgbaA);
    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(16U, 16U, hashB, 0U, 0U), 32U, 32U, rgbaB);

    AzaharTexturePackRuntime rt;
    const std::array<AzaharBootPrewarmSeed, 2> seeds{{
        {.Hash = hashA, .UseNewHash = true, .Width = 16U, .Height = 16U, .NativeFormat = 0U, .UiTexture = false, .Blocking = true},
        {.Hash = hashB, .UseNewHash = true, .Width = 16U, .Height = 16U, .NativeFormat = 0U, .UiTexture = true, .Blocking = false},
    }};
    rt.SetBootPrewarmSeeds(seeds);
    rt.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .UserDirectory = Root,
        .LoadDirectory = loadDir,
    });
    rt.WaitForPendingLoads();

    std::vector<std::shared_ptr<const AzaharTextureReplacement>> ready;
    const uint64_t gen = rt.PackGeneration();
    ASSERT_GT(gen, 0U);
    rt.CollectReadyBootPrewarmReplacements(gen, ready, 64U);
    ASSERT_EQ(ready.size(), 2U);
    EXPECT_EQ(ready[0]->NativeHash, hashA);
    EXPECT_EQ(ready[1]->NativeHash, hashB);
    EXPECT_NE(ready[0]->SourceId, 0U);
    EXPECT_NE(ready[1]->SourceId, 0U);

    // Wrong generation returns empty cleanly without blocking.
    rt.CollectReadyBootPrewarmReplacements(gen + 99U, ready, 64U);
    EXPECT_TRUE(ready.empty());
}

TEST_F(Sm3dlAzaharTexturePackTest, CollectReadyPrewarmReplacementsPrioritizesActiveSceneAndExcludesStaleEntries) {
    using namespace Sm3dl::Renderer;
    const auto loadDir = Root / "load_scene_preupload";
    std::filesystem::create_directories(loadDir);
    WriteTextFile(loadDir / "pack.json", R"({"name":"ScenePreuploadTest","use_new_hash":true})");

    const std::vector<uint8_t> nativeBoot(16U * 16U * 4U, 0x12U);
    const std::vector<uint8_t> nativeOldScene(16U * 16U * 4U, 0x23U);
    const std::vector<uint8_t> nativeSceneA(16U * 16U * 4U, 0x34U);
    const std::vector<uint8_t> nativeSceneB(16U * 16U * 4U, 0x56U);
    const std::vector<uint8_t> nativeUnrelated(16U * 16U * 4U, 0x78U);
    const uint64_t hashBoot = AzaharCityHash64(nativeBoot);
    const uint64_t hashOldScene = AzaharCityHash64(nativeOldScene);
    const uint64_t hashSceneA = AzaharCityHash64(nativeSceneA);
    const uint64_t hashSceneB = AzaharCityHash64(nativeSceneB);
    const uint64_t hashUnrelated = AzaharCityHash64(nativeUnrelated);
    const std::vector<uint8_t> rgbaBoot(32U * 32U * 4U, 0xA1U);
    const std::vector<uint8_t> rgbaOldScene(32U * 32U * 4U, 0xA9U);
    const std::vector<uint8_t> rgbaSceneA(32U * 32U * 4U, 0xB2U);
    const std::vector<uint8_t> rgbaSceneB(32U * 32U * 4U, 0xC3U);
    const std::vector<uint8_t> rgbaUnrelated(32U * 32U * 4U, 0xD4U);
    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(16U, 16U, hashBoot, 0U, 0U), 32U, 32U, rgbaBoot);
    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(16U, 16U, hashOldScene, 0U, 0U), 32U, 32U, rgbaOldScene);
    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(16U, 16U, hashSceneA, 0U, 0U), 32U, 32U, rgbaSceneA);
    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(16U, 16U, hashSceneB, 0U, 0U), 32U, 32U, rgbaSceneB);
    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(16U, 16U, hashUnrelated, 0U, 0U), 32U, 32U, rgbaUnrelated);

    // Case 1: Active scene epoch hashes come FIRST, followed by boot seeds;
    // expired-epoch and unrelated cached entries are excluded.
    {
        AzaharTexturePackRuntime rt;
        const std::array<AzaharBootPrewarmSeed, 1> seeds{{
            {.Hash = hashBoot, .UseNewHash = true, .Width = 16U, .Height = 16U, .NativeFormat = 0U, .UiTexture = false, .Blocking = true},
        }};
        rt.SetBootPrewarmSeeds(seeds);
        rt.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .UserDirectory = Root,
            .LoadDirectory = loadDir,
        });
        rt.WaitForPendingLoads();

        const uint64_t epoch1 = rt.AdvanceScenePrewarmEpoch();
        ASSERT_GT(epoch1, 0U);
        EXPECT_EQ(rt.CurrentScenePrewarmEpoch(), epoch1);
        const uint64_t revBeforeEpoch1 = rt.CurrentScenePrewarmReadyRevision();
        (void)rt.PrewarmSceneTextureByHash(hashOldScene, 16U, 16U, 0U, epoch1);
        (void)rt.ResolveByHashOrQueue(hashUnrelated, 16U, 16U, 0U, true);
        rt.WaitForPendingLoads();
        EXPECT_GT(rt.CurrentScenePrewarmReadyRevision(), revBeforeEpoch1);
        const uint64_t revAfterUnrelated = rt.CurrentScenePrewarmReadyRevision();
        // Polling an unrelated cached texture via ResolveByHashOrQueue must not bump scene ready revision.
        (void)rt.ResolveByHashOrQueue(hashUnrelated, 16U, 16U, 0U, true);
        EXPECT_EQ(rt.CurrentScenePrewarmReadyRevision(), revAfterUnrelated);

        const uint64_t epoch2 = rt.AdvanceScenePrewarmEpoch();
        ASSERT_GT(epoch2, epoch1);
        EXPECT_EQ(rt.CurrentScenePrewarmEpoch(), epoch2);
        // Stale epoch and epoch=0 are dropped cleanly without polluting the current scene set.
        const auto staleZero = rt.PrewarmSceneTextureByHash(hashOldScene, 16U, 16U, 0U, 0U);
        const auto staleOld = rt.PrewarmSceneTextureByHash(hashOldScene, 16U, 16U, 0U, epoch1);
        EXPECT_EQ(staleZero.State, AzaharTextureResolveState::Missing);
        EXPECT_EQ(staleOld.State, AzaharTextureResolveState::Missing);
        EXPECT_EQ(rt.CurrentScenePrewarmReadyRevision(), revAfterUnrelated);

        (void)rt.PrewarmSceneTextureByHash(hashSceneA, 16U, 16U, 0U, epoch2);
        (void)rt.PrewarmSceneTextureByHash(hashSceneB, 16U, 16U, 0U, epoch2);
        rt.WaitForPendingLoads();
        EXPECT_TRUE(rt.IsCurrentScenePrewarmHash(hashSceneA));
        EXPECT_TRUE(rt.IsCurrentScenePrewarmHash(hashSceneB));
        EXPECT_FALSE(rt.IsCurrentScenePrewarmHash(hashOldScene));
        EXPECT_FALSE(rt.IsCurrentScenePrewarmHash(hashBoot));
        EXPECT_FALSE(rt.IsCurrentScenePrewarmHash(hashUnrelated));
        const uint64_t revAfterEpoch2 = rt.CurrentScenePrewarmReadyRevision();
        EXPECT_GT(revAfterEpoch2, revAfterUnrelated);
        // Duplicate PrewarmSceneTextureByHash in same epoch must not spuriously bump ready revision.
        EXPECT_EQ(rt.PrewarmSceneTextureByHash(hashSceneA, 16U, 16U, 0U, epoch2).State,
                  AzaharTextureResolveState::Ready);
        EXPECT_EQ(rt.CurrentScenePrewarmReadyRevision(), revAfterEpoch2);

        const uint64_t gen = rt.PackGeneration();
        ASSERT_GT(gen, 0U);
        std::vector<std::shared_ptr<const AzaharTextureReplacement>> ready;
        rt.CollectReadyPrewarmReplacements(gen, ready, 128U);
        ASSERT_EQ(ready.size(), 3U);
        EXPECT_EQ(ready[0]->NativeHash, hashSceneA);
        EXPECT_EQ(ready[1]->NativeHash, hashSceneB);
        EXPECT_EQ(ready[2]->NativeHash, hashBoot);

        // Respects maxCount (keeps active scene first) and rejects wrong generation.
        rt.CollectReadyPrewarmReplacements(gen, ready, 2U);
        ASSERT_EQ(ready.size(), 2U);
        EXPECT_EQ(ready[0]->NativeHash, hashSceneA);
        EXPECT_EQ(ready[1]->NativeHash, hashSceneB);
        rt.CollectReadyPrewarmReplacements(gen + 42U, ready, 128U);
        EXPECT_TRUE(ready.empty());

        // Re-requesting an already-cached texture in a new epoch returns Ready immediately,
        // records it into the active epoch list for VRAM pre-upload, and bumps ready revision once.
        const uint64_t epoch3 = rt.AdvanceScenePrewarmEpoch();
        EXPECT_EQ(rt.CurrentScenePrewarmEpoch(), epoch3);
        const auto cachedHit = rt.PrewarmSceneTextureByHash(hashOldScene, 16U, 16U, 0U, epoch3);
        EXPECT_EQ(cachedHit.State, AzaharTextureResolveState::Ready);
        EXPECT_EQ(rt.PendingScenePrewarmLoadsCount(), 0U);
        const uint64_t revAfterEpoch3 = rt.CurrentScenePrewarmReadyRevision();
        EXPECT_GT(revAfterEpoch3, revAfterEpoch2);
        // Second call in epoch3 is idempotent on ready revision.
        EXPECT_EQ(rt.PrewarmSceneTextureByHash(hashOldScene, 16U, 16U, 0U, epoch3).State,
                  AzaharTextureResolveState::Ready);
        EXPECT_EQ(rt.CurrentScenePrewarmReadyRevision(), revAfterEpoch3);
        rt.CollectReadyPrewarmReplacements(gen, ready, 128U);
        ASSERT_EQ(ready.size(), 2U);
        EXPECT_EQ(ready[0]->NativeHash, hashOldScene);
        EXPECT_EQ(ready[1]->NativeHash, hashBoot);
    }

    // Case 2: Zero boot seeds and zero active scene hashes -- falls back to cache scan.
    {
        AzaharTexturePackRuntime rt;
        rt.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .UserDirectory = Root,
            .LoadDirectory = loadDir,
        });
        rt.WaitForPendingLoads();
        (void)rt.ResolveByHashOrQueue(hashSceneA, 16U, 16U, 0U, true);
        rt.WaitForPendingLoads();

        const uint64_t gen = rt.PackGeneration();
        std::vector<std::shared_ptr<const AzaharTextureReplacement>> ready;
        rt.CollectReadyPrewarmReplacements(gen, ready, 128U);
        ASSERT_EQ(ready.size(), 1U);
        EXPECT_EQ(ready[0]->NativeHash, hashSceneA);
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, ScenePrewarmEpochCancellationAndDemandPromotionAccounting) {
    using namespace Sm3dl::Renderer;
    const auto loadDir = Root / "load_scene_epoch_cancel";
    std::filesystem::create_directories(loadDir);
    WriteTextFile(loadDir / "pack.json", R"({"name":"SceneEpochCancelTest","use_new_hash":true})");

    // Create 20 moderately sized PNGs (512x512) so queuing 16 old-scene jobs keeps
    // unstarted jobs in mLoadJobs long enough to verify pruning and live demand promotion.
    std::vector<uint64_t> oldHashes;
    std::vector<uint64_t> newHashes;
    std::vector<uint8_t> rgba(512U * 512U * 4U, 0U);
    for (uint32_t i = 0U; i < 20U; ++i) {
        std::vector<uint8_t> native(16U * 16U * 4U, static_cast<uint8_t>(0x10U + i));
        const uint64_t hash = AzaharCityHash64(native);
        for (size_t b = 0U; b < rgba.size(); b += 4U) {
            const uint8_t v = static_cast<uint8_t>((b * 31U + i * 17U) & 0xFFU);
            rgba[b + 0U] = v;
            rgba[b + 1U] = static_cast<uint8_t>(v ^ 0x5AU);
            rgba[b + 2U] = static_cast<uint8_t>(v + i);
            rgba[b + 3U] = 0xFFU;
        }
        WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(16U, 16U, hash, 0U, 0U), 512U, 512U, rgba);
        if (i < 16U) {
            oldHashes.push_back(hash);
        } else {
            newHashes.push_back(hash);
        }
    }

    AzaharTexturePackRuntime rt;
    rt.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .UserDirectory = Root,
        .LoadDirectory = loadDir,
    });
    rt.WaitForPendingLoads();

    const uint64_t epoch1 = rt.AdvanceScenePrewarmEpoch();
    ASSERT_GT(epoch1, 0U);
    for (const uint64_t h : oldHashes) {
        (void)rt.PrewarmSceneTextureByHash(h, 16U, 16U, 0U, epoch1);
    }
    // Scene prewarm must NOT inflate PendingDemandLoadsCount.
    EXPECT_EQ(rt.PendingDemandLoadsCount(), 0U);
    const uint32_t scenePendingBeforePromote = rt.PendingScenePrewarmLoadsCount();
    EXPECT_GT(scenePendingBeforePromote, 0U);

    // Promote the tail old-scene job to live demand via ResolveByHashOrQueue.
    const uint64_t promotedHash = oldHashes.back();
    (void)rt.ResolveByHashOrQueue(promotedHash, 16U, 16U, 0U, true);
    EXPECT_LE(rt.PendingDemandLoadsCount() + rt.PendingScenePrewarmLoadsCount(), 16U);

    // Advance epoch immediately: unstarted old-scene jobs are pruned and active
    // PendingScenePrewarmLoadsCount drops to 0 without cancelling promotedHash.
    const uint64_t epoch2 = rt.AdvanceScenePrewarmEpoch();
    ASSERT_GT(epoch2, epoch1);
    EXPECT_EQ(rt.PendingScenePrewarmLoadsCount(), 0U);

    // Stale epoch requests after advance are ignored cleanly.
    EXPECT_EQ(rt.PrewarmSceneTextureByHash(oldHashes[0], 16U, 16U, 0U, epoch1).State,
              AzaharTextureResolveState::Missing);
    EXPECT_EQ(rt.PendingScenePrewarmLoadsCount(), 0U);

    // Enqueue destination scene textures under epoch2 and drain to idle.
    for (const uint64_t h : newHashes) {
        (void)rt.PrewarmSceneTextureByHash(h, 16U, 16U, 0U, epoch2);
    }
    rt.WaitForPendingLoads();

    EXPECT_EQ(rt.PendingLoadsCount(), 0U);
    EXPECT_EQ(rt.PendingDemandLoadsCount(), 0U);
    EXPECT_EQ(rt.PendingScenePrewarmLoadsCount(), 0U);
    EXPECT_EQ(rt.PollQueued(promotedHash).State, AzaharTextureResolveState::Ready);

    // All 4 destination scene textures must be ready and collected cleanly.
    std::vector<std::shared_ptr<const AzaharTextureReplacement>> ready;
    rt.CollectReadyPrewarmReplacements(rt.PackGeneration(), ready, 128U);
    ASSERT_EQ(ready.size(), newHashes.size());
    for (size_t i = 0U; i < newHashes.size(); ++i) {
        EXPECT_EQ(ready[i]->NativeHash, newHashes[i]);
    }
    // Verify at least one stale unstarted old-scene job was actually pruned before decoding.
    size_t skippedCount = 0U;
    for (size_t i = 0U; i + 1U < oldHashes.size(); ++i) {
        if (rt.PollQueued(oldHashes[i]).State == AzaharTextureResolveState::Missing) {
            ++skippedCount;
        }
    }
    EXPECT_GT(skippedCount, 0U);
}

TEST_F(Sm3dlAzaharTexturePackTest, BoundedWaitForPendingLoadsDrainsCleanlyAndNeverHangs) {
    using namespace Sm3dl::Renderer;
    const auto loadDir = Root / "load_bounded_wait";
    std::filesystem::create_directories(loadDir);
    WriteTextFile(loadDir / "pack.json", R"({"name":"BoundedWaitTest","use_new_hash":true})");

    const std::vector<uint8_t> nativeA(16U * 16U * 4U, 0x33U);
    const std::vector<uint8_t> nativeB(16U * 16U * 4U, 0x44U);
    const uint64_t hashA = AzaharCityHash64(nativeA);
    const uint64_t hashB = AzaharCityHash64(nativeB);
    const std::vector<uint8_t> rgbaA(32U * 32U * 4U, 0x77U);
    const std::vector<uint8_t> rgbaB(32U * 32U * 4U, 0x88U);
    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(16U, 16U, hashA, 0U, 0U), 32U, 32U, rgbaA);
    WriteAzaharTexturePng(loadDir / MakeAzaharTextureFilename(16U, 16U, hashB, 0U, 0U), 32U, 32U, rgbaB);

    AzaharTexturePackRuntime rt;
    rt.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = loadDir,
    });
    // Bounded wait drains index build cleanly.
    EXPECT_TRUE(rt.WaitForPendingLoads(2000.0));
    EXPECT_FALSE(rt.HasPendingLoads());

    // Zero-ms wait when already idle returns immediately with true.
    EXPECT_TRUE(rt.WaitForPendingLoads(0.0));

    // Queue two async decodes (normal non-blocking ResolveOrQueue with SyncWaitMs == 0)
    // and verify bounded WaitForPendingLoads drains both within the 200 ms safety cap.
    const AzaharTextureRequest reqA{
        .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U, .NativeBytes = nativeA, .SyncWaitMs = 0U};
    const AzaharTextureRequest reqB{
        .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U, .NativeBytes = nativeB, .SyncWaitMs = 0U};
    const auto qA = rt.ResolveOrQueue(reqA);
    const auto qB = rt.ResolveOrQueue(reqB);
    EXPECT_EQ(qA.State, AzaharTextureResolveState::Pending);
    EXPECT_EQ(qB.State, AzaharTextureResolveState::Pending);

    const auto t0 = std::chrono::steady_clock::now();
    const bool drained = rt.WaitForPendingLoads(200.0);
    const double elapsedMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    EXPECT_TRUE(drained);
    EXPECT_LT(elapsedMs, 200.0);
    EXPECT_FALSE(rt.HasPendingLoads());
    EXPECT_EQ(rt.PollQueued(hashA).State, AzaharTextureResolveState::Ready);
    EXPECT_EQ(rt.PollQueued(hashB).State, AzaharTextureResolveState::Ready);
}

TEST_F(Sm3dlAzaharTexturePackTest, NormalizesTwoZoneBorderedFontPlateauAndGeneratesCompactUiMips) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "two_zone_font_plateau";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json", R"({"name":"TwoZoneFont","options":{"use_new_hash":true,"flip_png_files":true}})");

    constexpr uint16_t kW = 32U;
    constexpr uint16_t kH = 32U;
    const auto morton8 = [](uint32_t x, uint32_t y) noexcept {
        return ((x & 1U) << 0U) | ((y & 1U) << 1U) | ((x & 2U) << 1U) | ((y & 2U) << 2U) | ((x & 4U) << 2U) |
               ((y & 4U) << 3U);
    };
    const auto encodeA4 = [&](const std::vector<uint8_t>& plane) {
        std::vector<uint8_t> out((kW * kH) / 2U, 0U);
        const uint32_t tilesX = kW / 8U;
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const uint32_t px = ((y / 8U) * tilesX + (x / 8U)) * 64U + morton8(x & 7U, y & 7U);
                const uint8_t nib = static_cast<uint8_t>((plane[static_cast<size_t>(y) * kW + x] + 8U) / 17U) & 0x0FU;
                uint8_t& byte = out[px >> 1U];
                if ((px & 1U) != 0U) {
                    byte = static_cast<uint8_t>((byte & 0x0FU) | (nib << 4U));
                } else {
                    byte = static_cast<uint8_t>((byte & 0xF0U) | nib);
                }
            }
        }
        return out;
    };

    // 1. Native 2-zone A4 font (P_native = 136, core = 255) with two bordered glyphs:
    //    Glyph A [2..13, 2..13] present in HD pack at mismatched P_hd = 179
    //    Glyph B [18..29, 18..29] omitted in HD pack (restored with 2-zone shaping around P_native=136)
    std::vector<uint8_t> nativePlane(kW * kH, 0U);
    for (uint32_t y = 2U; y < 14U; ++y) {
        for (uint32_t x = 2U; x < 14U; ++x) {
            const bool core = (x >= 5U && x < 11U && y >= 5U && y < 11U);
            nativePlane[static_cast<size_t>(y) * kW + x] = core ? 255U : 136U;
        }
    }
    for (uint32_t y = 18U; y < 30U; ++y) {
        for (uint32_t x = 18U; x < 30U; ++x) {
            const bool core = (x >= 21U && x < 27U && y >= 21U && y < 27U);
            nativePlane[static_cast<size_t>(y) * kW + x] = core ? 255U : 136U;
        }
    }
    const std::vector<uint8_t> nativeA4 = encodeA4(nativePlane);
    const uint64_t hashTwoZone = AzaharCityHash64(nativeA4);

    constexpr uint32_t kHdW = 64U;
    constexpr uint32_t kHdH = 64U;
    std::vector<uint8_t> hdRgba(kHdW * kHdH * 4U, 0U);
    for (uint32_t y = 4U; y < 28U; ++y) {
        for (uint32_t x = 4U; x < 28U; ++x) {
            const bool core = (x >= 10U && x < 22U && y >= 10U && y < 22U);
            hdRgba[(static_cast<size_t>(y) * kHdW + x) * 4U + 3U] = core ? 255U : 179U;
        }
    }
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(kW, kH, hashTwoZone, 11U, 0U), kHdW, kHdH, hdRgba);

    // 2. Second atlas where ALL glyphs are present in HD pack at P_hd=179 (tests
    //    deferred boot-prewarm plateau normalization when zero glyphs are missing).
    std::vector<uint8_t> nativeAllPresentPlane(kW * kH, 0U);
    for (uint32_t y = 4U; y < 24U; ++y) {
        for (uint32_t x = 4U; x < 24U; ++x) {
            const bool core = (x >= 9U && x < 19U && y >= 9U && y < 19U);
            nativeAllPresentPlane[static_cast<size_t>(y) * kW + x] = core ? 255U : 136U;
        }
    }
    const std::vector<uint8_t> nativeAllPresentA4 = encodeA4(nativeAllPresentPlane);
    const uint64_t hashDeferred = AzaharCityHash64(nativeAllPresentA4);
    std::vector<uint8_t> hdDeferredRgba(kHdW * kHdH * 4U, 0U);
    for (uint32_t y = 8U; y < 48U; ++y) {
        for (uint32_t x = 8U; x < 48U; ++x) {
            const bool core = (x >= 18U && x < 38U && y >= 18U && y < 38U);
            hdDeferredRgba[(static_cast<size_t>(y) * kHdW + x) * 4U + 3U] = core ? 255U : 179U;
        }
    }
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(kW, kH, hashDeferred, 11U, 0U),
                          kHdW, kHdH, hdDeferredRgba);

    // 3. Standard 1-zone A4 font (no border plateau) must stay 100% invariant.
    std::vector<uint8_t> nativeOneZonePlane(kW * kH, 0U);
    for (uint32_t y = 4U; y < 24U; ++y) {
        for (uint32_t x = 4U; x < 24U; ++x) {
            nativeOneZonePlane[static_cast<size_t>(y) * kW + x] = 255U;
        }
    }
    const std::vector<uint8_t> nativeOneZoneA4 = encodeA4(nativeOneZonePlane);
    const uint64_t hashOneZone = AzaharCityHash64(nativeOneZoneA4);
    std::vector<uint8_t> hdOneZoneRgba(kHdW * kHdH * 4U, 0U);
    for (uint32_t y = 8U; y < 48U; ++y) {
        for (uint32_t x = 8U; x < 48U; ++x) {
            const bool core = (x >= 18U && x < 38U && y >= 18U && y < 38U);
            hdOneZoneRgba[(static_cast<size_t>(y) * kHdW + x) * 4U + 3U] = core ? 255U : 179U;
        }
    }
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(kW, kH, hashOneZone, 11U, 0U),
                          kHdW, kHdH, hdOneZoneRgba);

    AzaharTexturePackRuntime rt;
    const std::array<AzaharBootPrewarmSeed, 1> seeds{{
        {.Hash = hashDeferred, .UseNewHash = true, .Width = kW, .Height = kH, .NativeFormat = 11U, .UiTexture = true, .Blocking = true},
    }};
    rt.SetBootPrewarmSeeds(seeds);
    rt.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .CompactFormats = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    rt.WaitForPendingLoads();

    // Direct UI decode of 2-zone font: normalizes 179 -> 136, restores missing 2-zone glyph,
    // and generates compact UI mip chain (Mip0..2 -> MipLevelCount == 3).
    const auto repl = rt.ResolveAndMaybeDump({
        .Width = kW, .Height = kH, .NativeFormat = 11U, .MipLevel = 0U,
        .NativeBytes = nativeA4, .UiTexture = true,
    });
    ASSERT_NE(repl, nullptr);
    EXPECT_EQ(repl->Format, AzaharTexturePixelFormat::R8Alpha);
    EXPECT_EQ(repl->MipLevelCount(), 3U);
    const auto base = repl->BasePixelSpan();
    EXPECT_EQ(base[static_cast<size_t>(6U) * kHdW + 6U], 136U);   // Glyph A border remapped 179 -> 136
    EXPECT_EQ(base[static_cast<size_t>(16U) * kHdW + 16U], 255U); // Glyph A core stays 255
    EXPECT_EQ(base[static_cast<size_t>(38U) * kHdW + 38U], 136U); // Restored Glyph B border stays exact 136
    EXPECT_EQ(base[static_cast<size_t>(48U) * kHdW + 48U], 255U); // Restored Glyph B core stays 255
    EXPECT_EQ(base[0U], 0U);

    // Deferred boot-prewarm atlas (zero missing glyphs) queues async patch job
    // on first ResolveOrQueue with nativeBytes; once drained, plateau
    // normalization (179 -> 136) and compact UI mips (Mip0..2) are applied!
    const auto deferredFirst = rt.ResolveOrQueue({
        .Width = kW, .Height = kH, .NativeFormat = 11U, .MipLevel = 0U,
        .NativeBytes = nativeAllPresentA4, .UiTexture = true, .SyncWaitMs = 1000U,
    });
    ASSERT_EQ(deferredFirst.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(deferredFirst.Replacement, nullptr);
    EXPECT_TRUE(deferredFirst.Replacement->PendingAlphaGlyphPatch);
    rt.WaitForPendingLoads();
    const auto deferredRepl = rt.PollQueued(hashDeferred);
    ASSERT_EQ(deferredRepl.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(deferredRepl.Replacement, nullptr);
    EXPECT_FALSE(deferredRepl.Replacement->PendingAlphaGlyphPatch);
    EXPECT_NE(deferredRepl.Replacement->SourceId, deferredFirst.Replacement->SourceId);
    EXPECT_EQ(deferredRepl.Replacement->Format, AzaharTexturePixelFormat::R8Alpha);
    EXPECT_EQ(deferredRepl.Replacement->MipLevelCount(), 3U);
    const auto defBase = deferredRepl.Replacement->BasePixelSpan();
    EXPECT_EQ(defBase[static_cast<size_t>(10U) * kHdW + 10U], 136U);
    EXPECT_EQ(defBase[static_cast<size_t>(28U) * kHdW + 28U], 255U);

    // Standard 1-zone native font: HD mid-gray (179) must remain 100% untouched.
    const auto oneZoneRepl = rt.ResolveAndMaybeDump({
        .Width = kW, .Height = kH, .NativeFormat = 11U, .MipLevel = 0U,
        .NativeBytes = nativeOneZoneA4, .UiTexture = true,
    });
    ASSERT_NE(oneZoneRepl, nullptr);
    EXPECT_EQ(oneZoneRepl->Format, AzaharTexturePixelFormat::R8Alpha);
    EXPECT_EQ(oneZoneRepl->MipLevelCount(), 3U);
    const auto oneBase = oneZoneRepl->BasePixelSpan();
    EXPECT_EQ(oneBase[static_cast<size_t>(10U) * kHdW + 10U], 179U);
    EXPECT_EQ(oneBase[static_cast<size_t>(28U) * kHdW + 28U], 255U);
}

TEST_F(Sm3dlAzaharTexturePackTest, PersistentTextureCacheEncodesWorldTexturesAndRespectsQualityGuards) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "pack";
    const auto cacheDir = Root / "texcache";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json", R"({"use_new_hash":true,"flip_png_files":true})");

    auto makeNativeBytes = [](uint8_t tag) {
        std::vector<uint8_t> bytes(256U);
        for (size_t i = 0U; i < bytes.size(); ++i) {
            bytes[i] = static_cast<uint8_t>((i * 19U + tag * 37U) & 0xFFU);
        }
        return bytes;
    };
    auto makeColoredRgba = [](uint32_t w, uint32_t h, bool translucent) {
        std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4U);
        for (uint32_t y = 0U; y < h; ++y) {
            for (uint32_t x = 0U; x < w; ++x) {
                const size_t off = (static_cast<size_t>(y) * w + x) * 4U;
                rgba[off + 0U] = static_cast<uint8_t>((x * 255U) / std::max<uint32_t>(1U, w - 1U));
                rgba[off + 1U] = static_cast<uint8_t>((y * 255U) / std::max<uint32_t>(1U, h - 1U));
                rgba[off + 2U] = static_cast<uint8_t>(255U - rgba[off + 0U]);
                rgba[off + 3U] = (translucent && ((x + y) & 7U) == 0U) ? 128U : 255U;
            }
        }
        return rgba;
    };

    const auto nativeOpaque = makeNativeBytes(1U);
    const auto nativeAlpha = makeNativeBytes(2U);
    const auto nativeUi = makeNativeBytes(3U);
    const auto nativeSmall = makeNativeBytes(4U);
    const auto nativeNonMult4 = makeNativeBytes(5U);
    const auto nativeSubTile = makeNativeBytes(6U);
    const uint64_t hashOpaque = AzaharCityHash64(nativeOpaque);
    const uint64_t hashAlpha = AzaharCityHash64(nativeAlpha);
    const uint64_t hashUi = AzaharCityHash64(nativeUi);
    const uint64_t hashSmall = AzaharCityHash64(nativeSmall);
    const uint64_t hashNonMult4 = AzaharCityHash64(nativeNonMult4);
    const uint64_t hashSubTile = AzaharCityHash64(nativeSubTile);

    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, hashOpaque, 0U, 0U),
                          256U, 256U, makeColoredRgba(256U, 256U, false));
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, hashAlpha, 0U, 0U),
                          256U, 256U, makeColoredRgba(256U, 256U, true));
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, hashUi, 0U, 0U),
                          256U, 256U, makeColoredRgba(256U, 256U, false));
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, hashSmall, 0U, 0U),
                          128U, 128U, makeColoredRgba(128U, 128U, false));
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, hashNonMult4, 0U, 0U),
                          258U, 256U, makeColoredRgba(258U, 256U, false));
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, hashSubTile, 0U, 0U),
                          256U, 256U, makeColoredRgba(256U, 256U, false));

    // Pass 1: cold miss decodes RGBA8 immediately, encodes eligible world textures silently in background.
    {
        AzaharTexturePackRuntime rt;
        rt.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 64ULL << 20,
        });
        rt.WaitForPendingLoads();

        const auto rOpaque = rt.ResolveAndMaybeDump({64U, 64U, 0U, 0U, nativeOpaque, {}});
        ASSERT_NE(rOpaque, nullptr);
        EXPECT_EQ(rOpaque->Format, AzaharTexturePixelFormat::Rgba8);

        const auto rAlpha = rt.ResolveAndMaybeDump({64U, 64U, 0U, 0U, nativeAlpha, {}});
        ASSERT_NE(rAlpha, nullptr);
        EXPECT_EQ(rAlpha->Format, AzaharTexturePixelFormat::Rgba8);

        // Quality guards: UI caches as lossless RGBA8 .sbt (never BC7); <256px,
        // non-multiple-of-4 world, and allowTexCache=false must NEVER be cached.
        const auto rUi = rt.ResolveAndMaybeDump({.Width = 64U, .Height = 64U, .NativeFormat = 0U,
                                                 .NativeBytes = nativeUi, .UiTexture = true});
        ASSERT_NE(rUi, nullptr);
        EXPECT_EQ(rUi->Format, AzaharTexturePixelFormat::Rgba8);

        const auto rSmall = rt.ResolveAndMaybeDump({64U, 64U, 0U, 0U, nativeSmall, {}});
        ASSERT_NE(rSmall, nullptr);
        EXPECT_EQ(rSmall->Format, AzaharTexturePixelFormat::Rgba8);

        const auto rNonMult4 = rt.ResolveAndMaybeDump({64U, 64U, 0U, 0U, nativeNonMult4, {}});
        ASSERT_NE(rNonMult4, nullptr);
        EXPECT_EQ(rNonMult4->Format, AzaharTexturePixelFormat::Rgba8);

        (void)rt.ResolveByHashOrQueue(hashSubTile, 64U, 64U, 0U, false, /*allowTexCache=*/false);
        rt.WaitForPendingLoads();

        rt.WaitForPendingTexCacheEncodes();
        const auto status = rt.Snapshot();
        EXPECT_EQ(status.TexCacheHits, 0U);
        EXPECT_EQ(status.TexCacheEncoded, 3U);
    }

    // Pass 2: fresh runtime hits .sbt cache (BC7 for world textures, lossless RGBA8 for UI).
    {
        // Confirm on-disk .sbt headers: 2 world BC7 entries + 1 UI lossless RGBA8 entry.
        size_t bc7Count = 0U;
        size_t uiRgbaCount = 0U;
        for (const auto& entry : std::filesystem::directory_iterator(cacheDir)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".sbt") {
                continue;
            }
            std::ifstream in(entry.path(), std::ios::binary);
            std::array<uint8_t, 64> rawHdr{};
            in.read(reinterpret_cast<char*>(rawHdr.data()), static_cast<std::streamsize>(rawHdr.size()));
            const auto hdr = DeserializeSbtHeader(rawHdr);
            EXPECT_EQ(hdr.Magic, kSbtMagic);
            EXPECT_EQ(hdr.EncodeFlags & kSbtFlagCrispWorldMips, 0U);
            if (hdr.Format == kSbtFormatRgba8) {
                EXPECT_NE(hdr.EncodeFlags & kSbtFlagUiProcessed, 0U);
                EXPECT_EQ(hdr.MipCount, 1U);
                ++uiRgbaCount;
            } else {
                EXPECT_EQ(hdr.Format, kSbtFormatBc7Rgba);
                EXPECT_NE(hdr.EncodeFlags & kSbtFlagAutoCodecBc7, 0U);
                ++bc7Count;
            }
        }
        EXPECT_EQ(bc7Count, 2U);
        EXPECT_EQ(uiRgbaCount, 1U);

        AzaharTexturePackRuntime rt;
        rt.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 64ULL << 20,
        });
        rt.WaitForPendingLoads();

        const auto rOpaque = rt.ResolveAndMaybeDump({64U, 64U, 0U, 0U, nativeOpaque, {}});
        ASSERT_NE(rOpaque, nullptr);
        EXPECT_EQ(rOpaque->Format, AzaharTexturePixelFormat::Bc7Rgba);
        EXPECT_TRUE(rOpaque->IsBlockCompressed());
        EXPECT_EQ(rOpaque->BlockBytes(), 16U);
        EXPECT_EQ(rOpaque->MipLevelCount(), 9U);
        EXPECT_EQ(rOpaque->BasePixelSpan().size(), rOpaque->ExpectedLevelBytes(256U, 256U));

        const auto rAlpha = rt.ResolveAndMaybeDump({64U, 64U, 0U, 0U, nativeAlpha, {}});
        ASSERT_NE(rAlpha, nullptr);
        EXPECT_EQ(rAlpha->Format, AzaharTexturePixelFormat::Bc7Rgba);
        EXPECT_TRUE(rAlpha->IsBlockCompressed());
        EXPECT_EQ(rAlpha->BlockBytes(), 16U);
        EXPECT_EQ(rAlpha->MipLevelCount(), 9U);
        EXPECT_EQ(rAlpha->BasePixelSpan().size(), rAlpha->ExpectedLevelBytes(256U, 256U));

        // UI hits lossless RGBA8 .sbt cache; <256px and non-mult-4 world stay uncached.
        const auto rUi = rt.ResolveAndMaybeDump({.Width = 64U, .Height = 64U, .NativeFormat = 0U,
                                                 .NativeBytes = nativeUi, .UiTexture = true});
        ASSERT_NE(rUi, nullptr);
        EXPECT_EQ(rUi->Format, AzaharTexturePixelFormat::Rgba8);
        EXPECT_TRUE(rUi->UiTexture);

        const auto rSmall = rt.ResolveAndMaybeDump({64U, 64U, 0U, 0U, nativeSmall, {}});
        ASSERT_NE(rSmall, nullptr);
        EXPECT_EQ(rSmall->Format, AzaharTexturePixelFormat::Rgba8);

        const auto rNonMult4 = rt.ResolveAndMaybeDump({64U, 64U, 0U, 0U, nativeNonMult4, {}});
        ASSERT_NE(rNonMult4, nullptr);
        EXPECT_EQ(rNonMult4->Format, AzaharTexturePixelFormat::Rgba8);

        const auto status = rt.Snapshot();
        EXPECT_EQ(status.TexCacheHits, 3U);

        // Wave 11B: ResolveByHashOrQueue(allowTexCache=false) after a BC7 .sbt
        // hit on the same hash must evict the BC7 entry and return uncompressed
        // RGBA8 so sub-tile pack compositing is never silently dropped.
        const auto subTilePending =
            rt.ResolveByHashOrQueue(hashOpaque, 64U, 64U, 0U, false, /*allowTexCache=*/false);
        EXPECT_EQ(subTilePending.State, AzaharTextureResolveState::Pending);
        rt.WaitForPendingLoads();
        const auto subTileReady =
            rt.ResolveByHashOrQueue(hashOpaque, 64U, 64U, 0U, false, /*allowTexCache=*/false);
        EXPECT_EQ(subTileReady.State, AzaharTextureResolveState::Ready);
        ASSERT_NE(subTileReady.Replacement, nullptr);
        EXPECT_FALSE(subTileReady.Replacement->IsBlockCompressed());
        EXPECT_EQ(subTileReady.Replacement->Format, AzaharTexturePixelFormat::Rgba8);

        // Live toggle off bypasses cached .sbt and returns RGBA8.
        rt.SetTextureCacheEnabled(false);
        EXPECT_FALSE(rt.TextureCacheEnabled());
        const auto rOpaqueOff = rt.ResolveAndMaybeDump({64U, 64U, 0U, 0U, nativeOpaque, {}});
        ASSERT_NE(rOpaqueOff, nullptr);
        EXPECT_EQ(rOpaqueOff->Format, AzaharTexturePixelFormat::Rgba8);

        // Re-enable and change DownscaleShift -> EncodeFlags mismatch causes miss, then re-encodes at 128x128 (still <256px so stays RGBA8!).
        rt.SetTextureCacheEnabled(true);
        rt.SetDownscaleShift(1U);
        const auto rHalf = rt.ResolveAndMaybeDump({64U, 64U, 0U, 0U, nativeOpaque, {}});
        ASSERT_NE(rHalf, nullptr);
        EXPECT_EQ(rHalf->Width, 128U);
        EXPECT_EQ(rHalf->Height, 128U);
        EXPECT_EQ(rHalf->Format, AzaharTexturePixelFormat::Rgba8);
    }

    // Pass 3: Active TextureColorTransformHooks bypasses .sbt hit and never overwrites cache.
    {
        struct ScopedCtGuard {
            ~ScopedCtGuard() { SetTextureColorTransformHooks({}); }
        } ctGuard;
        static uint64_t gTargetHash = 0U;
        gTargetHash = hashOpaque;
        TextureColorTransformHooks hooks{};
        hooks.HasActiveTransform = []() noexcept { return true; };
        hooks.MatchesTexture = [](uint64_t nativeHash, uint64_t) noexcept { return nativeHash == gTargetHash; };
        hooks.TransformRgba8 = [](uint64_t, uint64_t, uint32_t w, uint32_t h, uint8_t* rgba) noexcept {
            for (size_t i = 0U; i < static_cast<size_t>(w) * h * 4U; i += 4U) {
                rgba[i] = static_cast<uint8_t>(255U - rgba[i]);
            }
        };
        hooks.Revision = []() noexcept { return uint64_t{7U}; };
        SetTextureColorTransformHooks(hooks);

        AzaharTexturePackRuntime rt;
        rt.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 64ULL << 20,
        });
        rt.WaitForPendingLoads();

        const auto rCt = rt.ResolveAndMaybeDump({64U, 64U, 0U, 0U, nativeOpaque, {}});
        ASSERT_NE(rCt, nullptr);
        EXPECT_EQ(rCt->Format, AzaharTexturePixelFormat::Rgba8);
        EXPECT_TRUE(rCt->ColorTransformApplied);
        rt.WaitForPendingTexCacheEncodes();
        EXPECT_EQ(rt.Snapshot().TexCacheHits, 0U);
        EXPECT_EQ(rt.Snapshot().TexCacheEncoded, 0U);
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, TexCacheBurstOverflowSpilloverSaturatesAllFiles) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "pack_burst";
    const auto cacheDir = Root / "texcache_burst";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json", R"({"use_new_hash":true,"flip_png_files":true})");

    auto makeNativeBytes = [](uint32_t tag) {
        std::vector<uint8_t> bytes(256U);
        for (size_t i = 0U; i < bytes.size(); ++i) {
            bytes[i] = static_cast<uint8_t>((i * 23U + tag * 41U + (tag >> 3U)) & 0xFFU);
        }
        return bytes;
    };
    auto makeColoredRgba = [](uint32_t w, uint32_t h, uint32_t tag, bool translucent) {
        std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4U);
        for (uint32_t y = 0U; y < h; ++y) {
            for (uint32_t x = 0U; x < w; ++x) {
                const size_t off = (static_cast<size_t>(y) * w + x) * 4U;
                rgba[off + 0U] = static_cast<uint8_t>((x + tag * 7U) & 0xFFU);
                rgba[off + 1U] = static_cast<uint8_t>((y + tag * 13U) & 0xFFU);
                rgba[off + 2U] = static_cast<uint8_t>(255U - ((x + y) & 0xFFU));
                rgba[off + 3U] = (translucent && ((x + y) & 7U) == 0U) ? 140U : 255U;
            }
        }
        return rgba;
    };

    // 40 textures exceed the 32-job in-RAM queue cap in a single burst.
    constexpr size_t kBurstCount = 40U;
    std::vector<std::vector<uint8_t>> nativePayloads;
    std::vector<bool> translucentFlags;
    nativePayloads.reserve(kBurstCount);
    translucentFlags.reserve(kBurstCount);
    for (size_t i = 0U; i < kBurstCount; ++i) {
        auto native = makeNativeBytes(static_cast<uint32_t>(i + 1U));
        const uint64_t hash = AzaharCityHash64(native);
        const bool translucent = (i % 3U) == 0U;
        WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, hash, 0U, 0U),
                              256U, 256U, makeColoredRgba(256U, 256U, static_cast<uint32_t>(i), translucent));
        nativePayloads.push_back(std::move(native));
        translucentFlags.push_back(translucent);
    }

    // Pass 1: Hold transition sync so the background encoder pauses while the
    // entire 40-texture burst arrives, forcing 32 in RAM + 8 in spillover.
    {
        AzaharTexturePackRuntime rt;
        rt.SetSceneTransitionSync(true);
        rt.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 128ULL << 20,
        });
        rt.WaitForPendingLoads();

        for (size_t i = 0U; i < kBurstCount; ++i) {
            (void)rt.ResolveOrQueue({64U, 64U, 0U, 0U, nativePayloads[i], {}});
        }
        rt.WaitForPendingLoads();

        const auto queuedStats = rt.TexCacheQueueStatsForTest();
        EXPECT_EQ(queuedStats.InRamJobs, 32U);
        EXPECT_EQ(queuedStats.InRamHighPriorityJobs, 32U);
        EXPECT_EQ(queuedStats.SpilloverJobs, kBurstCount - 32U);
        EXPECT_LE(queuedStats.InRamQueuedBytes, 96ULL << 20);

        rt.SetSceneTransitionSync(false);
        rt.WaitForPendingTexCacheEncodes();

        const auto drainedStats = rt.TexCacheQueueStatsForTest();
        EXPECT_EQ(drainedStats.InRamJobs, 0U);
        EXPECT_EQ(drainedStats.SpilloverJobs, 0U);
        EXPECT_EQ(drainedStats.InRamQueuedBytes, 0U);
        EXPECT_EQ(drainedStats.SpilloverRehydrations, kBurstCount - 32U);

        const auto status = rt.Snapshot();
        EXPECT_EQ(status.TexCacheHits, 0U);
        EXPECT_EQ(status.TexCacheEncoded, kBurstCount);
    }

    // Pass 2: Every single one of the 40 textures must now hit .sbt cache (100% saturation).
    {
        AzaharTexturePackRuntime rt;
        rt.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 128ULL << 20,
        });
        rt.WaitForPendingLoads();

        for (size_t i = 0U; i < kBurstCount; ++i) {
            const auto repl = rt.ResolveAndMaybeDump({64U, 64U, 0U, 0U, nativePayloads[i], {}});
            ASSERT_NE(repl, nullptr);
            EXPECT_EQ(repl->Format, AzaharTexturePixelFormat::Bc7Rgba);
            EXPECT_EQ(repl->MipLevelCount(), 9U);
        }
        EXPECT_EQ(rt.Snapshot().TexCacheHits, kBurstCount);
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, TexCacheHighPriorityDemotesLowPriorityToSpilloverWithoutDrops) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "pack_priority";
    const auto cacheDir = Root / "texcache_priority";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json", R"({"use_new_hash":true,"flip_png_files":true})");

    auto makeNativeBytes = [](uint32_t tag) {
        std::vector<uint8_t> bytes(256U);
        for (size_t i = 0U; i < bytes.size(); ++i) {
            bytes[i] = static_cast<uint8_t>((i * 29U + tag * 53U) & 0xFFU);
        }
        return bytes;
    };
    auto makeColoredRgba = [](uint32_t w, uint32_t h, uint32_t tag) {
        std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4U);
        for (uint32_t y = 0U; y < h; ++y) {
            for (uint32_t x = 0U; x < w; ++x) {
                const size_t off = (static_cast<size_t>(y) * w + x) * 4U;
                rgba[off + 0U] = static_cast<uint8_t>((x + tag * 17U) & 0xFFU);
                rgba[off + 1U] = static_cast<uint8_t>((y + tag * 31U) & 0xFFU);
                rgba[off + 2U] = static_cast<uint8_t>((x ^ y ^ (tag * 11U)) & 0xFFU);
                rgba[off + 3U] = 255U;
            }
        }
        return rgba;
    };

    // 5 low-priority non-blocking boot prewarm world textures + 4 high-priority
    // live demand-loaded world textures. Each 256x256 mipmapped RGBA8 texture is
    // ~341 KiB, so a 1100 KiB byte cap fits at most 3 textures in RAM at once.
    constexpr size_t kLowCount = 5U;
    constexpr size_t kHighCount = 4U;
    constexpr uint64_t kTightByteCap = 1100ULL << 10;

    std::vector<std::vector<uint8_t>> lowNatives;
    std::vector<AzaharBootPrewarmSeed> lowSeeds;
    std::vector<std::vector<uint8_t>> highNatives;
    for (size_t i = 0U; i < kLowCount; ++i) {
        auto native = makeNativeBytes(static_cast<uint32_t>(100U + i));
        const uint64_t hash = AzaharCityHash64(native);
        WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, hash, 0U, 0U),
                              256U, 256U, makeColoredRgba(256U, 256U, static_cast<uint32_t>(100U + i)));
        lowSeeds.push_back({hash, true, 64U, 64U, 0U, /*UiTexture=*/false, /*Blocking=*/false});
        lowNatives.push_back(std::move(native));
    }
    for (size_t i = 0U; i < kHighCount; ++i) {
        auto native = makeNativeBytes(static_cast<uint32_t>(200U + i));
        const uint64_t hash = AzaharCityHash64(native);
        WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, hash, 0U, 0U),
                              256U, 256U, makeColoredRgba(256U, 256U, static_cast<uint32_t>(200U + i)));
        highNatives.push_back(std::move(native));
    }

    {
        AzaharTexturePackRuntime rt;
        rt.SetTexCacheQueueLimitsForTest(/*maxJobs=*/8U, kTightByteCap);
        rt.SetSceneTransitionSync(true);
        rt.SetBootPrewarmSeeds(lowSeeds);
        rt.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 128ULL << 20,
        });
        rt.WaitForPendingLoads();

        // Low-priority boot prewarm filled the 1100 KiB cap (3 in RAM, 2 in spillover).
        const auto afterLow = rt.TexCacheQueueStatsForTest();
        EXPECT_EQ(afterLow.InRamJobs, 3U);
        EXPECT_EQ(afterLow.InRamHighPriorityJobs, 0U);
        EXPECT_EQ(afterLow.SpilloverJobs, 2U);
        EXPECT_LE(afterLow.InRamQueuedBytes, kTightByteCap);

        // High-priority demand burst arrives while worker is paused: first 3 demote
        // all 3 low-priority jobs from RAM into spillover; 4th overflows to spillover.
        for (size_t i = 0U; i < kHighCount; ++i) {
            (void)rt.ResolveOrQueue({64U, 64U, 0U, 0U, highNatives[i], {}});
        }
        rt.WaitForPendingLoads();

        const auto afterHigh = rt.TexCacheQueueStatsForTest();
        EXPECT_EQ(afterHigh.InRamJobs, 3U);
        EXPECT_EQ(afterHigh.InRamHighPriorityJobs, 3U);
        EXPECT_EQ(afterHigh.SpilloverJobs, kLowCount + (kHighCount - 3U));
        EXPECT_EQ(afterHigh.SpilloverDemotions, 3U);
        EXPECT_LE(afterHigh.InRamQueuedBytes, kTightByteCap);

        rt.SetSceneTransitionSync(false);
        rt.WaitForPendingTexCacheEncodes();

        const auto drained = rt.TexCacheQueueStatsForTest();
        EXPECT_EQ(drained.InRamJobs, 0U);
        EXPECT_EQ(drained.SpilloverJobs, 0U);
        EXPECT_EQ(drained.InRamQueuedBytes, 0U);
        EXPECT_EQ(drained.SpilloverRehydrations, kLowCount + (kHighCount - 3U));
        EXPECT_EQ(rt.Snapshot().TexCacheEncoded, kLowCount + kHighCount);
    }

    // Verify both demand and demoted prewarm textures are valid .sbt cache hits.
    {
        AzaharTexturePackRuntime rt;
        rt.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 128ULL << 20,
        });
        rt.WaitForPendingLoads();

        for (const auto& native : lowNatives) {
            const auto repl = rt.ResolveAndMaybeDump({64U, 64U, 0U, 0U, native, {}});
            ASSERT_NE(repl, nullptr);
            EXPECT_EQ(repl->Format, AzaharTexturePixelFormat::Bc7Rgba);
        }
        for (const auto& native : highNatives) {
            const auto repl = rt.ResolveAndMaybeDump({64U, 64U, 0U, 0U, native, {}});
            ASSERT_NE(repl, nullptr);
            EXPECT_EQ(repl->Format, AzaharTexturePixelFormat::Bc7Rgba);
        }
        EXPECT_EQ(rt.Snapshot().TexCacheHits, kLowCount + kHighCount);
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, TexCacheSpilloverPromotionDeduplicatesAcrossQueues) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "pack_dedup";
    const auto cacheDir = Root / "texcache_dedup";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json", R"({"use_new_hash":true,"flip_png_files":true})");

    auto makeNativeBytes = [](uint32_t tag) {
        std::vector<uint8_t> bytes(256U);
        for (size_t i = 0U; i < bytes.size(); ++i) {
            bytes[i] = static_cast<uint8_t>((i * 13U + tag * 61U) & 0xFFU);
        }
        return bytes;
    };
    auto makeColoredRgba = [](uint32_t w, uint32_t h, uint32_t tag) {
        std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4U);
        for (uint32_t y = 0U; y < h; ++y) {
            for (uint32_t x = 0U; x < w; ++x) {
                const size_t off = (static_cast<size_t>(y) * w + x) * 4U;
                rgba[off + 0U] = static_cast<uint8_t>((x + tag * 19U) & 0xFFU);
                rgba[off + 1U] = static_cast<uint8_t>((y + tag * 23U) & 0xFFU);
                rgba[off + 2U] = 180U;
                rgba[off + 3U] = 255U;
            }
        }
        return rgba;
    };

    constexpr size_t kCount = 4U;
    std::vector<std::vector<uint8_t>> natives;
    std::vector<uint64_t> hashes;
    std::vector<AzaharBootPrewarmSeed> seeds;
    for (size_t i = 0U; i < kCount; ++i) {
        auto native = makeNativeBytes(static_cast<uint32_t>(300U + i));
        const uint64_t hash = AzaharCityHash64(native);
        WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, hash, 0U, 0U),
                              256U, 256U, makeColoredRgba(256U, 256U, static_cast<uint32_t>(300U + i)));
        seeds.push_back({hash, true, 64U, 64U, 0U, /*UiTexture=*/false, /*Blocking=*/false});
        hashes.push_back(hash);
        natives.push_back(std::move(native));
    }

    AzaharTexturePackRuntime rt;
    rt.SetTexCacheQueueLimitsForTest(/*maxJobs=*/2U, 64ULL << 20);
    rt.SetSceneTransitionSync(true);
    rt.SetBootPrewarmSeeds(seeds);
    rt.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .CompactFormats = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
        .TextureCacheEnabled = true,
        .TextureCacheDirectory = cacheDir,
        .TextureCacheMaxBytes = 128ULL << 20,
    });
    rt.WaitForPendingLoads();

    // 2 in RAM (low priority), 2 in spillover.
    const auto beforePromo = rt.TexCacheQueueStatsForTest();
    EXPECT_EQ(beforePromo.InRamJobs, 2U);
    EXPECT_EQ(beforePromo.InRamHighPriorityJobs, 0U);
    EXPECT_EQ(beforePromo.SpilloverJobs, 2U);

    // Release cached replacement for the last texture (in spillover) and re-request
    // it as a live high-priority demand load; it must promote to RAM without duping.
    rt.ReleaseCachedReplacement(hashes.back());
    (void)rt.ResolveOrQueue({64U, 64U, 0U, 0U, natives.back(), {}});
    rt.WaitForPendingLoads();

    const auto afterPromo = rt.TexCacheQueueStatsForTest();
    EXPECT_EQ(afterPromo.InRamJobs, 2U);
    EXPECT_EQ(afterPromo.InRamHighPriorityJobs, 1U);
    EXPECT_EQ(afterPromo.SpilloverJobs, 2U);

    rt.SetSceneTransitionSync(false);
    rt.WaitForPendingTexCacheEncodes();
    EXPECT_EQ(rt.Snapshot().TexCacheEncoded, kCount);
}

TEST_F(Sm3dlAzaharTexturePackTest, TexCacheClearAndGenerationInvalidationDiscardsSpilloverCleanly) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "pack_clear";
    const auto cacheDir = Root / "texcache_clear";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json", R"({"use_new_hash":true,"flip_png_files":true})");

    auto makeNativeBytes = [](uint32_t tag) {
        std::vector<uint8_t> bytes(256U);
        for (size_t i = 0U; i < bytes.size(); ++i) {
            bytes[i] = static_cast<uint8_t>((i * 17U + tag * 47U) & 0xFFU);
        }
        return bytes;
    };
    auto makeColoredRgba = [](uint32_t w, uint32_t h, uint32_t tag) {
        std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4U);
        for (uint32_t y = 0U; y < h; ++y) {
            for (uint32_t x = 0U; x < w; ++x) {
                const size_t off = (static_cast<size_t>(y) * w + x) * 4U;
                rgba[off + 0U] = static_cast<uint8_t>((x + tag * 21U) & 0xFFU);
                rgba[off + 1U] = static_cast<uint8_t>((y + tag * 11U) & 0xFFU);
                rgba[off + 2U] = 96U;
                rgba[off + 3U] = 255U;
            }
        }
        return rgba;
    };

    constexpr size_t kCount = 6U;
    std::vector<std::vector<uint8_t>> natives;
    for (size_t i = 0U; i < kCount; ++i) {
        auto native = makeNativeBytes(static_cast<uint32_t>(400U + i));
        const uint64_t hash = AzaharCityHash64(native);
        WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, hash, 0U, 0U),
                              256U, 256U, makeColoredRgba(256U, 256U, static_cast<uint32_t>(400U + i)));
        natives.push_back(std::move(native));
    }

    AzaharTexturePackRuntime rt;
    rt.SetTexCacheQueueLimitsForTest(/*maxJobs=*/2U, 64ULL << 20);
    rt.SetSceneTransitionSync(true);
    rt.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .CompactFormats = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
        .TextureCacheEnabled = true,
        .TextureCacheDirectory = cacheDir,
        .TextureCacheMaxBytes = 128ULL << 20,
    });
    rt.WaitForPendingLoads();

    for (size_t i = 0U; i < kCount; ++i) {
        (void)rt.ResolveOrQueue({64U, 64U, 0U, 0U, natives[i], {}});
    }
    rt.WaitForPendingLoads();

    const auto queued = rt.TexCacheQueueStatsForTest();
    EXPECT_EQ(queued.InRamJobs, 2U);
    EXPECT_EQ(queued.SpilloverJobs, kCount - 2U);

    // Generation bump via SetDownscaleShift clears both in-RAM and spillover queues.
    rt.SetDownscaleShift(1U);
    const auto cleared = rt.TexCacheQueueStatsForTest();
    EXPECT_EQ(cleared.InRamJobs, 0U);
    EXPECT_EQ(cleared.SpilloverJobs, 0U);
    EXPECT_EQ(cleared.InRamQueuedBytes, 0U);

    rt.SetSceneTransitionSync(false);
    rt.WaitForPendingTexCacheEncodes();
    EXPECT_EQ(rt.Snapshot().TexCacheEncoded, 0U);

    // Re-queue at full resolution, then disable texcache and shutdown with spillover active.
    rt.SetDownscaleShift(0U);
    rt.SetSceneTransitionSync(true);
    for (size_t i = 0U; i < kCount; ++i) {
        (void)rt.ResolveOrQueue({64U, 64U, 0U, 0U, natives[i], {}});
    }
    rt.WaitForPendingLoads();
    EXPECT_EQ(rt.TexCacheQueueStatsForTest().SpilloverJobs, kCount - 2U);

    rt.SetTextureCacheEnabled(false);
    EXPECT_EQ(rt.TexCacheQueueStatsForTest().InRamJobs, 0U);
    EXPECT_EQ(rt.TexCacheQueueStatsForTest().SpilloverJobs, 0U);
    rt.SetSceneTransitionSync(false);
    rt.WaitForPendingTexCacheEncodes();
    rt.Shutdown();
    EXPECT_EQ(rt.Snapshot().TexCacheEncoded, 0U);
}

TEST_F(Sm3dlAzaharTexturePackTest, ColorRgba8UiTextureGeneratesAlphaWeightedMip0To2AndCapsGiantSheets) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "pack_ui_mips";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json", R"({"use_new_hash":true,"flip_png_files":true})");

    // 1. Color RGBA8 HUD icon (256x256 = 256 KiB <= 8 MiB): opaque green square in
    //    center surrounded by hostile magenta (255, 0, 255, 0) transparent padding.
    //    Must generate Mip0..2 (ExtraMipsRgba8->size() == 2) with alpha-weighted
    //    downscaling so edge texels in Mip1/Mip2 stay pure green (0 magenta bleed!).
    std::vector<uint8_t> nativeIcon(64U * 64U * 4U, 0x33U);
    const uint64_t hashIcon = AzaharCityHash64(nativeIcon);
    std::vector<uint8_t> iconRgba(256U * 256U * 4U);
    for (uint32_t y = 0U; y < 256U; ++y) {
        for (uint32_t x = 0U; x < 256U; ++x) {
            const size_t off = (static_cast<size_t>(y) * 256U + x) * 4U;
            const bool inside = (x >= 64U && x < 192U && y >= 64U && y < 192U);
            if (inside) {
                iconRgba[off + 0U] = 30U;
                iconRgba[off + 1U] = 220U;
                iconRgba[off + 2U] = 40U;
                iconRgba[off + 3U] = 255U;
            } else {
                // Hostile magenta in fully transparent region
                iconRgba[off + 0U] = 255U;
                iconRgba[off + 1U] = 0U;
                iconRgba[off + 2U] = 255U;
                iconRgba[off + 3U] = 0U;
            }
        }
    }
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, hashIcon, 0U, 0U), 256U, 256U, iconRgba);

    // 2. Giant RGBA8 UI sheet (2048x2048 = 16 MiB > 8 MiB): stays capped at Mip0 only.
    std::vector<uint8_t> nativeGiant(64U * 64U * 4U, 0x77U);
    const uint64_t hashGiant = AzaharCityHash64(nativeGiant);
    std::vector<uint8_t> giantRgba(2048U * 2048U * 4U);
    for (size_t i = 0U; i < 2048U * 2048U; ++i) {
        giantRgba[i * 4U + 0U] = 200U;
        giantRgba[i * 4U + 1U] = 100U;
        giantRgba[i * 4U + 2U] = 50U;
        giantRgba[i * 4U + 3U] = 255U;
    }
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, hashGiant, 0U, 0U), 2048U, 2048U, giantRgba);

    AzaharTexturePackRuntime rt;
    rt.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .CompactFormats = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    rt.WaitForPendingLoads();

    const auto rIcon = rt.ResolveAndMaybeDump({
        .Width = 64U, .Height = 64U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeIcon, .UiTexture = true,
    });
    ASSERT_NE(rIcon, nullptr);
    EXPECT_EQ(rIcon->Format, AzaharTexturePixelFormat::Rgba8);
    EXPECT_EQ(rIcon->MipLevelCount(), 3U);
    ASSERT_NE(rIcon->ExtraMipsRgba8, nullptr);
    ASSERT_EQ(rIcon->ExtraMipsRgba8->size(), 2U);
    EXPECT_EQ((*rIcon->ExtraMipsRgba8)[0].size(), 128U * 128U * 4U);
    EXPECT_EQ((*rIcon->ExtraMipsRgba8)[1].size(), 64U * 64U * 4U);
    // Verify boundary texels in Mip1 (32,32) and Mip2 (16,16) keep pure green
    // with zero magenta contamination from adjacent a==0 transparent texels.
    const auto& mip1 = (*rIcon->ExtraMipsRgba8)[0];
    const size_t m1Off = (static_cast<size_t>(32U) * 128U + 32U) * 4U;
    EXPECT_EQ(mip1[m1Off + 0U], 30U);
    EXPECT_EQ(mip1[m1Off + 1U], 220U);
    EXPECT_EQ(mip1[m1Off + 2U], 40U);
    EXPECT_EQ(mip1[m1Off + 3U], 255U);
    // Exterior transparent border adjacent to icon edge inherits green (no magenta halo).
    const size_t m1BorderOff = (static_cast<size_t>(31U) * 128U + 32U) * 4U;
    EXPECT_EQ(mip1[m1BorderOff + 0U], 30U);
    EXPECT_EQ(mip1[m1BorderOff + 1U], 220U);
    EXPECT_EQ(mip1[m1BorderOff + 2U], 40U);
    EXPECT_EQ(mip1[m1BorderOff + 3U], 0U);

    const auto& mip2 = (*rIcon->ExtraMipsRgba8)[1];
    const size_t m2Off = (static_cast<size_t>(16U) * 64U + 16U) * 4U;
    EXPECT_EQ(mip2[m2Off + 0U], 30U);
    EXPECT_EQ(mip2[m2Off + 1U], 220U);
    EXPECT_EQ(mip2[m2Off + 2U], 40U);
    EXPECT_EQ(mip2[m2Off + 3U], 255U);

    const auto rGiant = rt.ResolveAndMaybeDump({
        .Width = 64U, .Height = 64U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeGiant, .UiTexture = true,
    });
    ASSERT_NE(rGiant, nullptr);
    EXPECT_EQ(rGiant->Format, AzaharTexturePixelFormat::Rgba8);
    EXPECT_EQ(rGiant->MipLevelCount(), 1U);
    EXPECT_EQ(rGiant->ExtraMipsRgba8, nullptr);
}

TEST_F(Sm3dlAzaharTexturePackTest, SameDirectoryDuplicateHashPrefersHigherResolutionPng) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "pack_dup_res";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json", R"({"use_new_hash":true,"flip_png_files":true})");

    std::vector<uint8_t> nativeBytes(32U * 32U * 4U, 0x5AU);
    const uint64_t hash = AzaharCityHash64(nativeBytes);
    const std::string baseName = MakeAzaharTextureFilename(32U, 32U, hash, 0U, 0U);
    const std::string stem = baseName.substr(0U, baseName.size() - 4U);

    // 1x file sorts lexicographically BEFORE 4x file ("-1x_clean.png" < "_4x_hd.png").
    std::vector<uint8_t> lowRes(32U * 32U * 4U, 0x40U);
    std::vector<uint8_t> highRes(128U * 128U * 4U, 0xE0U);
    WriteAzaharTexturePng(packDir / (stem + "-1x_clean.png"), 32U, 32U, lowRes);
    WriteAzaharTexturePng(packDir / (stem + "_4x_hd.png"), 128U, 128U, highRes);

    AzaharTexturePackRuntime rt;
    rt.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = false,
        .CompactFormats = false,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    rt.WaitForPendingLoads();

    const auto res = rt.ResolveAndMaybeDump({
        .Width = 32U, .Height = 32U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeBytes, .UiTexture = false,
    });
    ASSERT_NE(res, nullptr);
    EXPECT_EQ(res->Width, 128U);
    EXPECT_EQ(res->Height, 128U);
}

TEST_F(Sm3dlAzaharTexturePackTest, CrossDepthDuplicateHashPrefersHigherResolutionWhileSameResKeepsShallower) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "pack_cross_depth_dup";
    std::filesystem::create_directories(packDir / "levels" / "stage_sub");
    std::filesystem::create_directories(packDir / "UI" / "PAL" / "GER");
    WriteTextFile(packDir / "pack.json", R"({"use_new_hash":true,"flip_png_files":true})");

    // Case 1: Shallower 1x dump vs deeper 4x HD sheet sharing the same hash -> 4x MUST win.
    std::vector<uint8_t> nativeStage(32U * 32U * 4U, 0x3BU);
    const uint64_t hashStage = AzaharCityHash64(nativeStage);
    const std::string stageFile = MakeAzaharTextureFilename(32U, 32U, hashStage, 0U, 0U);
    std::vector<uint8_t> stage1x(32U * 32U * 4U, 0x44U);
    std::vector<uint8_t> stage4x(128U * 128U * 4U, 0xEEU);
    WriteAzaharTexturePng(packDir / "levels" / stageFile, 32U, 32U, stage1x);
    WriteAzaharTexturePng(packDir / "levels" / "stage_sub" / stageFile, 128U, 128U, stage4x);

    // Case 2: Equal-resolution 4x default UI/ sheet vs deeper localized UI/PAL/GER/ sheet -> shallower MUST win.
    std::vector<uint8_t> nativeUi(16U * 16U * 4U, 0x7CU);
    const uint64_t hashUi = AzaharCityHash64(nativeUi);
    const std::string uiFile = MakeAzaharTextureFilename(16U, 16U, hashUi, 0U, 0U);
    std::vector<uint8_t> uiDefault(64U * 64U * 4U, 0U);
    std::vector<uint8_t> uiRegional(64U * 64U * 4U, 0U);
    for (size_t i = 0U; i < 64U * 64U; ++i) {
        uiDefault[i * 4U + 0U] = 220U;
        uiDefault[i * 4U + 3U] = 255U;
        uiRegional[i * 4U + 2U] = 220U;
        uiRegional[i * 4U + 3U] = 255U;
    }
    WriteAzaharTexturePng(packDir / "UI" / uiFile, 64U, 64U, uiDefault);
    WriteAzaharTexturePng(packDir / "UI" / "PAL" / "GER" / uiFile, 64U, 64U, uiRegional);

    AzaharTexturePackRuntime rt;
    rt.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = false,
        .CompactFormats = false,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    rt.WaitForPendingLoads();

    const auto stageRes = rt.ResolveAndMaybeDump({
        .Width = 32U, .Height = 32U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeStage, .UiTexture = false,
    });
    ASSERT_NE(stageRes, nullptr);
    EXPECT_EQ(stageRes->Width, 128U);
    EXPECT_EQ(stageRes->Height, 128U);

    const auto uiRes = rt.ResolveAndMaybeDump({
        .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeUi, .UiTexture = true,
    });
    ASSERT_NE(uiRes, nullptr);
    ASSERT_NE(uiRes->Rgba8, nullptr);
    EXPECT_EQ(uiRes->Width, 64U);
    EXPECT_EQ((*uiRes->Rgba8)[0], 220U);
    EXPECT_EQ((*uiRes->Rgba8)[2], 0U);
}

TEST_F(Sm3dlAzaharTexturePackTest, TexCacheSkips1xWorldReplacementsAndCaches2x) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "pack_texcache_1x";
    const auto cacheDir = Root / "texcache_1x_out";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json", R"({"use_new_hash":true,"flip_png_files":true})");

    const auto makePattern = [](uint32_t w, uint32_t h, uint8_t seed) {
        std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4U);
        for (uint32_t y = 0U; y < h; ++y) {
            for (uint32_t x = 0U; x < w; ++x) {
                const size_t off = (static_cast<size_t>(y) * w + x) * 4U;
                rgba[off + 0U] = static_cast<uint8_t>((x + seed) & 0xFFU);
                rgba[off + 1U] = static_cast<uint8_t>((y + seed * 3U) & 0xFFU);
                rgba[off + 2U] = static_cast<uint8_t>((x ^ y) & 0xFFU);
                rgba[off + 3U] = 255U;
            }
        }
        return rgba;
    };

    const auto native1x = makePattern(256U, 256U, 11U);
    const auto native2x = makePattern(128U, 128U, 22U);
    const uint64_t hash1x = AzaharCityHash64(native1x);
    const uint64_t hash2x = AzaharCityHash64(native2x);

    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(256U, 256U, hash1x, 0U, 0U),
                          256U, 256U, makePattern(256U, 256U, 77U));
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(128U, 128U, hash2x, 0U, 0U),
                          256U, 256U, makePattern(256U, 256U, 88U));

    // Pass 1: 1x world PNG stays lossless RGBA8 (not BC7-cached), while 2x world PNG encodes to TexCache.
    {
        AzaharTexturePackRuntime rt;
        rt.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 64ULL << 20,
        });
        rt.WaitForPendingLoads();

        const auto r1x = rt.ResolveAndMaybeDump({256U, 256U, 0U, 0U, native1x, {}});
        ASSERT_NE(r1x, nullptr);
        EXPECT_EQ(r1x->Format, AzaharTexturePixelFormat::Rgba8);
        EXPECT_EQ(r1x->Width, 256U);

        const auto r2x = rt.ResolveAndMaybeDump({128U, 128U, 0U, 0U, native2x, {}});
        ASSERT_NE(r2x, nullptr);
        EXPECT_EQ(r2x->Format, AzaharTexturePixelFormat::Rgba8);
        EXPECT_EQ(r2x->Width, 256U);

        rt.WaitForPendingTexCacheEncodes();
        const auto snap = rt.Snapshot();
        EXPECT_EQ(snap.TexCacheEncoded, 1U);
    }

    // Pass 2: fresh runtime reloads 1x as lossless RGBA8 (ready for 4x GPU ScaleForce) and hits BC7 for 2x.
    {
        AzaharTexturePackRuntime rt;
        rt.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 64ULL << 20,
        });
        rt.WaitForPendingLoads();

        const auto r1x = rt.ResolveAndMaybeDump({256U, 256U, 0U, 0U, native1x, {}});
        ASSERT_NE(r1x, nullptr);
        EXPECT_EQ(r1x->Format, AzaharTexturePixelFormat::Rgba8);

        const auto r2x = rt.ResolveAndMaybeDump({128U, 128U, 0U, 0U, native2x, {}});
        ASSERT_NE(r2x, nullptr);
        EXPECT_TRUE(r2x->IsBlockCompressed());

        EXPECT_EQ(rt.Snapshot().TexCacheHits, 1U);
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, AlphaAtlasFontRetains4096StreamCapAndClampsTwoZoneSpurs) {
    using namespace Sm3dl::Renderer;

    // 1. Stream ceiling & byte-cap policy for 256x256 -> 4096x4096 R8Alpha font sheets (16 MiB).
    {
        const auto uiLim = ResolveSwitchTexturePackLimits(true, 256U, 256U, 0U);
        EXPECT_TRUE(IsAlphaAtlasNativeFormat(5U));
        EXPECT_TRUE(IsAlphaAtlasNativeFormat(8U));
        EXPECT_TRUE(IsAlphaAtlasNativeFormat(9U));
        EXPECT_TRUE(IsAlphaAtlasNativeFormat(11U));
        EXPECT_FALSE(IsAlphaAtlasNativeFormat(0U));
        EXPECT_FALSE(IsAlphaAtlasNativeFormat(12U));
        EXPECT_EQ(ComputeAzaharStreamMaxDim(uiLim, true, 256U, 256U, 11U), 4096U);
        EXPECT_EQ(ComputeAzaharStreamMaxDim(uiLim, true, 256U, 256U, 8U), 4096U);
        EXPECT_EQ(ComputeAzaharStreamMaxDim(uiLim, false, 256U, 256U, 11U), 4096U);
        EXPECT_EQ(ComputeAzaharStreamMaxDim(uiLim, true, 256U, 256U, 0U), 2048U);
        // 4096x4096 at 1 B/px (R8Alpha) == 16 MiB -> fits without halving.
        EXPECT_FALSE(ShouldDownscaleForSwitchByteCap(4096U, 4096U, 1U, true, 256U, 256U, uiLim));
        // 4096x4096 at 2 B/px (RG8) == 32 MiB > 16 MiB -> halves cleanly to 2048x2048 (8 MiB).
        EXPECT_TRUE(ShouldDownscaleForSwitchByteCap(4096U, 4096U, 2U, true, 256U, 256U, uiLim));
        EXPECT_FALSE(ShouldDownscaleForSwitchByteCap(2048U, 2048U, 2U, true, 256U, 256U, uiLim));
        // Tight custom cap (< 16 MiB) must not allow 4096px.
        AzaharSwitchTextureLimits tinyLim{};
        tinyLim.MaxDimension = 1024U;
        tinyLim.MaxBytes = 4ULL << 20;
        tinyLim.UiKeepMaxBytes = 4ULL << 20;
        EXPECT_EQ(ComputeAzaharStreamMaxDim(tinyLim, true, 256U, 256U, 11U), 1024U);
    }

    // 2. 2-zone bordered A4/A8 font spur cleanup: eliminates protruding AI serif spurs
    //    outside native non-zero support while preserving valid curved AA margins and
    //    operating identically for both flip_png_files=true and flip_png_files=false.
    const auto morton8 = [](uint32_t x, uint32_t y) noexcept {
        return ((x & 1U) << 0U) | ((y & 1U) << 1U) | ((x & 2U) << 1U) | ((y & 2U) << 2U) | ((x & 4U) << 2U) |
               ((y & 4U) << 3U);
    };
    constexpr uint16_t kW = 32U;
    constexpr uint16_t kH = 32U;
    constexpr uint32_t kHdW = 128U; // 4x scale
    constexpr uint32_t kHdH = 128U;
    const auto encodeA4 = [&](const std::vector<uint8_t>& plane) {
        std::vector<uint8_t> out((kW * kH) / 2U, 0U);
        const uint32_t tilesX = kW / 8U;
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const uint32_t px = ((y / 8U) * tilesX + (x / 8U)) * 64U + morton8(x & 7U, y & 7U);
                const uint8_t nib = static_cast<uint8_t>((plane[static_cast<size_t>(y) * kW + x] + 8U) / 17U) & 0x0FU;
                uint8_t& byte = out[px >> 1U];
                if ((px & 1U) != 0U) {
                    byte = static_cast<uint8_t>((byte & 0x0FU) | (nib << 4U));
                } else {
                    byte = static_cast<uint8_t>((byte & 0xF0U) | nib);
                }
            }
        }
        return out;
    };

    // Build a 2-zone bordered stem glyph occupying native [10..21] x [8..23]:
    // border = 136, inner core = 255. Native texel (9, 8) and (8, 8) are empty (alpha == 0).
    std::vector<uint8_t> nativePlane(kW * kH, 0U);
    for (uint32_t y = 8U; y < 24U; ++y) {
        for (uint32_t x = 10U; x < 22U; ++x) {
            const bool core = (x >= 13U && x < 19U && y >= 11U && y < 21U);
            nativePlane[static_cast<size_t>(y) * kW + x] = core ? 255U : 136U;
        }
    }
    const std::vector<uint8_t> nativeA4 = encodeA4(nativePlane);
    const uint64_t hash = AzaharCityHash64(nativeA4);

    for (const bool flipPng : {true, false}) {
        const auto packDir = Root / (flipPng ? "two_zone_spur_flip_t" : "two_zone_spur_flip_f");
        std::filesystem::create_directories(packDir);
        WriteTextFile(packDir / "pack.json",
                      std::string(R"({"name":"TwoZoneSpur","options":{"use_new_hash":true,"flip_png_files":)") +
                          (flipPng ? "true" : "false") + "}}");

        std::vector<uint8_t> hdRgba(kHdW * kHdH * 4U, 0U);
        const auto setHd = [&](uint32_t ny, uint32_t dyFromTopOfNative, uint32_t hx, uint8_t alpha) {
            // Map native (ny, dyFromTopOfNative) into PNG storage coordinates matching flipPng.
            const uint32_t blockY = (flipPng ? ny : (kH - 1U - ny)) * 4U;
            const uint32_t dy = flipPng ? dyFromTopOfNative : (3U - dyFromTopOfNative);
            hdRgba[(static_cast<size_t>(blockY + dy) * kHdW + hx) * 4U + 3U] = alpha;
        };
        // Fill valid glyph body at exact native footprint with native plateau 136 / core 255.
        for (uint32_t ny = 8U; ny < 24U; ++ny) {
            for (uint32_t nx = 10U; nx < 22U; ++nx) {
                const uint8_t a = nativePlane[static_cast<size_t>(ny) * kW + nx];
                for (uint32_t dy = 0U; dy < 4U; ++dy) {
                    for (uint32_t dx = 0U; dx < 4U; ++dx) {
                        setHd(ny, dy, nx * 4U + dx, a);
                    }
                }
            }
        }
        // 1) Valid AA feather at native (9, 12), subpixel dx=3 (dist = 0.125 native px <= 0.25 from stem x=10):
        //    MUST be preserved 100% intact!
        setHd(12U, 2U, 9U * 4U + 3U, 120U);
        // 2) Protruding AI serif spur at native (9, 8), subpixel dx=0 (dist = 0.875 native px >= 0.50 from stem):
        //    MUST be zeroed!
        setHd(8U, 1U, 9U * 4U + 0U, 136U);
        setHd(8U, 1U, 9U * 4U + 1U, 136U); // dist = 0.625 native px >= 0.50 -> zeroed!
        // 3) Isolated AI speck at native (6, 8) (no non-zero native neighbors at all):
        //    MUST be zeroed!
        setHd(8U, 0U, 6U * 4U + 2U, 180U);

        WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(kW, kH, hash, 11U, 0U), kHdW, kHdH, hdRgba);

        AzaharTexturePackRuntime rt;
        rt.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
        });
        rt.WaitForPendingLoads();

        const auto repl = rt.ResolveAndMaybeDump({
            .Width = kW, .Height = kH, .NativeFormat = 11U, .MipLevel = 0U,
            .NativeBytes = nativeA4, .UiTexture = true,
        });
        ASSERT_NE(repl, nullptr);
        EXPECT_EQ(repl->Format, AzaharTexturePixelFormat::R8Alpha);
        const auto base = repl->BasePixelSpan();
        const auto getHd = [&](uint32_t ny, uint32_t dyFromTopOfNative, uint32_t hx) -> uint8_t {
            // Note: DecodeCustomTexture flips rows when !flipPng so final GPU buffer
            // has native row ny at blockY = ny * 4 (or mirrored consistently).
            const uint32_t blockY = ny * 4U;
            return base[static_cast<size_t>(blockY + dyFromTopOfNative) * kHdW + hx];
        };
        EXPECT_EQ(getHd(12U, 2U, 14U * 4U + 2U), 255U); // Stem core preserved
        EXPECT_EQ(getHd(12U, 2U, 10U * 4U + 0U), 136U); // Stem border preserved
        EXPECT_EQ(getHd(12U, 2U, 9U * 4U + 3U), 120U);  // Valid <=0.25px AA curve margin preserved
        EXPECT_EQ(getHd(8U, 1U, 9U * 4U + 0U), 0U);     // Protruding AI serif spur zeroed
        EXPECT_EQ(getHd(8U, 1U, 9U * 4U + 1U), 0U);     // Protruding AI serif spur zeroed
        EXPECT_EQ(getHd(8U, 0U, 6U * 4U + 2U), 0U);     // Isolated AI speck zeroed
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, LoadPackFontsFalseSkipsAlphaAtlasFontsWhileKeepingWorldAndUiPacks) {
    using namespace Sm3dl::Renderer;

    // 1. Parser contract for config/hd_pack_fonts.
    EXPECT_TRUE(ParseAzaharPackFontsEnabled(""));
    EXPECT_TRUE(ParseAzaharPackFontsEnabled("1"));
    EXPECT_TRUE(ParseAzaharPackFontsEnabled("on\n"));
    EXPECT_TRUE(ParseAzaharPackFontsEnabled("true"));
    EXPECT_FALSE(ParseAzaharPackFontsEnabled("0"));
    EXPECT_FALSE(ParseAzaharPackFontsEnabled(" 0 \n"));
    EXPECT_FALSE(ParseAzaharPackFontsEnabled("off"));
    EXPECT_FALSE(ParseAzaharPackFontsEnabled("false"));

    // 2. Pack containing all 4 alpha-atlas font formats (11=A4, 8=A8, 9=LA4, 5=LA8)
    //    plus world/UI RGBA8 (0) and ETC1 (12) replacements.
    const auto packDir = Root / "pack_fonts_toggle";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json", "{\"use_new_hash\": true, \"flip_png_files\": true}\n");

    constexpr uint16_t kW = 16U;
    constexpr uint16_t kH = 16U;
    std::vector<uint8_t> pngRgba(32U * 32U * 4U, 255U);

    struct Entry {
        uint8_t Format;
        std::vector<uint8_t> NativeBytes;
        uint64_t Hash;
        bool IsFontAlpha;
    };
    const std::array<uint8_t, 6> kFormats = {11U, 8U, 9U, 5U, 0U, 12U};
    std::vector<Entry> entries;
    for (size_t i = 0U; i < kFormats.size(); ++i) {
        const uint8_t fmt = kFormats[i];
        const size_t byteLen = (fmt == 11U || fmt == 12U) ? (kW * kH / 2U)
                               : (fmt == 8U || fmt == 9U) ? (kW * kH)
                               : (fmt == 5U)              ? (kW * kH * 2U)
                                                          : (kW * kH * 4U);
        std::vector<uint8_t> nativeBytes(byteLen, static_cast<uint8_t>(0x30U + i * 17U));
        const uint64_t h = AzaharCityHash64(nativeBytes);
        WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(kW, kH, h, fmt, 0U), 32U, 32U, pngRgba);
        entries.push_back({fmt, std::move(nativeBytes), h, IsAlphaAtlasNativeFormat(fmt)});
    }

    AzaharTexturePackRuntime rt;
    rt.Configure({
        .LoadCustomTextures = true,
        .LoadPackFonts = false,
        .GenerateMipmaps = false,
        .CompactFormats = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    rt.WaitForPendingLoads();
    EXPECT_FALSE(rt.LoadPackFonts());

    for (const auto& e : entries) {
        const AzaharTextureRequest req{
            .Width = kW,
            .Height = kH,
            .NativeFormat = e.Format,
            .MipLevel = 0U,
            .NativeBytes = e.NativeBytes,
            .UiTexture = e.IsFontAlpha,
        };
        if (e.IsFontAlpha) {
            EXPECT_FALSE(rt.MayHaveAnyTexture(kW, kH, e.Format));
            EXPECT_FALSE(rt.MayHaveModernTexture(kW, kH, e.Format));
            const auto res = rt.ResolveOrQueue(req);
            EXPECT_EQ(res.State, AzaharTextureResolveState::Missing);
            EXPECT_EQ(res.Replacement, nullptr);
            EXPECT_EQ(rt.ResolveOverlayRgba8(req), nullptr);
        } else {
            EXPECT_TRUE(rt.MayHaveAnyTexture(kW, kH, e.Format));
            const auto repl = rt.ResolveAndMaybeDump(req);
            ASSERT_NE(repl, nullptr);
            EXPECT_EQ(repl->Width, 32U);
            EXPECT_EQ(repl->Height, 32U);
        }
    }

    // 3. Live toggle SetLoadPackFonts(true) bumps generation and immediately enables all 4 font formats.
    const uint64_t genBeforeEnable = rt.Generation();
    rt.SetLoadPackFonts(true);
    EXPECT_TRUE(rt.LoadPackFonts());
    EXPECT_GT(rt.Generation(), genBeforeEnable);
    for (const auto& e : entries) {
        const AzaharTextureRequest req{
            .Width = kW,
            .Height = kH,
            .NativeFormat = e.Format,
            .MipLevel = 0U,
            .NativeBytes = e.NativeBytes,
            .UiTexture = e.IsFontAlpha,
        };
        EXPECT_TRUE(rt.MayHaveAnyTexture(kW, kH, e.Format));
        const auto repl = rt.ResolveAndMaybeDump(req);
        ASSERT_NE(repl, nullptr);
        EXPECT_EQ(repl->Width, 32U);
        EXPECT_EQ(repl->Height, 32U);
    }

    // 4. Live toggle SetLoadPackFonts(false) bumps generation and skips font sheets again while keeping RGBA/ETC1.
    const uint64_t genBeforeDisable = rt.Generation();
    rt.SetLoadPackFonts(false);
    EXPECT_FALSE(rt.LoadPackFonts());
    EXPECT_GT(rt.Generation(), genBeforeDisable);
    for (const auto& e : entries) {
        const AzaharTextureRequest req{
            .Width = kW,
            .Height = kH,
            .NativeFormat = e.Format,
            .MipLevel = 0U,
            .NativeBytes = e.NativeBytes,
            .UiTexture = e.IsFontAlpha,
        };
        if (e.IsFontAlpha) {
            EXPECT_EQ(rt.ResolveOrQueue(req).State, AzaharTextureResolveState::Missing);
        } else {
            EXPECT_NE(rt.ResolveAndMaybeDump(req), nullptr);
        }
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, SingleZoneAlphaAtlasFontClampsHookedTailAndGutterSpeckWhilePreservingCurves) {
    using namespace Sm3dl::Renderer;

    const auto morton8 = [](uint32_t x, uint32_t y) noexcept {
        return ((x & 1U) << 0U) | ((y & 1U) << 1U) | ((x & 2U) << 1U) | ((y & 2U) << 2U) | ((x & 4U) << 2U) |
               ((y & 4U) << 3U);
    };
    constexpr uint16_t kW = 32U;
    constexpr uint16_t kH = 32U;
    constexpr uint32_t kHdW = 128U; // 4x scale
    constexpr uint32_t kHdH = 128U;
    const auto encodeA4 = [&](const std::vector<uint8_t>& plane) {
        std::vector<uint8_t> out((kW * kH) / 2U, 0U);
        const uint32_t tilesX = kW / 8U;
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const uint32_t px = ((y / 8U) * tilesX + (x / 8U)) * 64U + morton8(x & 7U, y & 7U);
                const uint8_t nib = static_cast<uint8_t>((plane[static_cast<size_t>(y) * kW + x] + 8U) / 17U) & 0x0FU;
                uint8_t& byte = out[px >> 1U];
                if ((px & 1U) != 0U) {
                    byte = static_cast<uint8_t>((byte & 0x0FU) | (nib << 4U));
                } else {
                    byte = static_cast<uint8_t>((byte & 0xF0U) | nib);
                }
            }
        }
        return out;
    };

    // Single-zone smooth A4 'S'-like glyph (no mid-range border plateau; nativePlateau == 0):
    // top bar [10..17] at y=8..9, middle curve [10..17] at y=14..15, bottom bar [10..17] at y=20..21.
    // Native texels to the right of the top-right tip (x=18, y=8..10) are completely empty (alpha == 0).
    std::vector<uint8_t> nativePlane(kW * kH, 0U);
    for (uint32_t x = 10U; x <= 17U; ++x) {
        nativePlane[8U * kW + x] = 255U;
        nativePlane[9U * kW + x] = 204U;
        nativePlane[14U * kW + x] = 255U;
        nativePlane[15U * kW + x] = 255U;
        nativePlane[20U * kW + x] = 204U;
        nativePlane[21U * kW + x] = 255U;
    }
    for (uint32_t y = 10U; y <= 13U; ++y) {
        nativePlane[y * kW + 10U] = 255U;
        nativePlane[y * kW + 11U] = 255U;
    }
    for (uint32_t y = 16U; y <= 19U; ++y) {
        nativePlane[y * kW + 16U] = 255U;
        nativePlane[y * kW + 17U] = 255U;
    }
    const std::vector<uint8_t> nativeA4 = encodeA4(nativePlane);
    const uint64_t hash = AzaharCityHash64(nativeA4);

    for (const bool flipPng : {true, false}) {
        const auto packDir = Root / (flipPng ? "single_zone_s_tail_flip_t" : "single_zone_s_tail_flip_f");
        std::filesystem::create_directories(packDir);
        WriteTextFile(packDir / "pack.json",
                      std::string(R"({"name":"SingleZoneS","options":{"use_new_hash":true,"flip_png_files":)") +
                          (flipPng ? "true" : "false") + "}}");

        std::vector<uint8_t> hdRgba(kHdW * kHdH * 4U, 0U);
        const auto setHd = [&](uint32_t ny, uint32_t dyFromTopOfNative, uint32_t hx, uint8_t alpha) {
            const uint32_t blockY = (flipPng ? ny : (kH - 1U - ny)) * 4U;
            const uint32_t dy = flipPng ? dyFromTopOfNative : (3U - dyFromTopOfNative);
            hdRgba[(static_cast<size_t>(blockY + dy) * kHdW + hx) * 4U + 3U] = alpha;
        };
        for (uint32_t ny = 0U; ny < kH; ++ny) {
            for (uint32_t nx = 0U; nx < kW; ++nx) {
                const uint8_t a = nativePlane[static_cast<size_t>(ny) * kW + nx];
                if (a == 0U) {
                    continue;
                }
                for (uint32_t dy = 0U; dy < 4U; ++dy) {
                    for (uint32_t dx = 0U; dx < 4U; ++dx) {
                        setHd(ny, dy, nx * 4U + dx, a);
                    }
                }
            }
        }
        // 1) Smooth curve AA feather right next to the top-right tip of 'S' at native (18, 8),
        //    subpixel dx=0 (distance = 0.125 native px <= 0.25): MUST be preserved 100% intact!
        setHd(8U, 1U, 18U * 4U + 0U, 175U);
        // 2) Hallucinated hooked top-right tail on 'S' extending into empty native texel (18, 8)
        //    at dx=2 (dist = 0.625 native px >= 0.50) and dx=3 (dist = 0.875 native px >= 0.50):
        //    MUST be 100% zeroed!
        setHd(8U, 2U, 18U * 4U + 2U, 240U);
        setHd(8U, 2U, 18U * 4U + 3U, 255U);
        setHd(9U, 2U, 18U * 4U + 3U, 230U);
        // 3) Isolated gutter speck in empty cell margin (21, 8): MUST be 100% zeroed!
        setHd(8U, 1U, 21U * 4U + 1U, 210U);

        WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(kW, kH, hash, 11U, 0U), kHdW, kHdH, hdRgba);

        AzaharTexturePackRuntime rt;
        rt.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
        });
        rt.WaitForPendingLoads();

        const auto repl = rt.ResolveAndMaybeDump({
            .Width = kW, .Height = kH, .NativeFormat = 11U, .MipLevel = 0U,
            .NativeBytes = nativeA4, .UiTexture = true,
        });
        ASSERT_NE(repl, nullptr);
        EXPECT_EQ(repl->Format, AzaharTexturePixelFormat::R8Alpha);
        const auto base = repl->BasePixelSpan();
        const auto getHd = [&](uint32_t ny, uint32_t dyFromTopOfNative, uint32_t hx) -> uint8_t {
            return base[static_cast<size_t>(ny * 4U + dyFromTopOfNative) * kHdW + hx];
        };
        EXPECT_EQ(getHd(8U, 1U, 14U * 4U + 2U), 255U);  // 'S' stroke body preserved
        EXPECT_EQ(getHd(8U, 1U, 18U * 4U + 0U), 175U);  // Smooth <= 0.25px curve AA preserved
        EXPECT_EQ(getHd(8U, 2U, 18U * 4U + 2U), 0U);    // Hooked top-right tail zeroed
        EXPECT_EQ(getHd(8U, 2U, 18U * 4U + 3U), 0U);    // Hooked top-right tail zeroed
        EXPECT_EQ(getHd(9U, 2U, 18U * 4U + 3U), 0U);    // Hooked top-right tail zeroed
        EXPECT_EQ(getHd(8U, 1U, 21U * 4U + 1U), 0U);    // Isolated gutter speck zeroed
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, TwoZoneAlphaAtlasFontRefinesAsymmetricPlateauModeAndClampsZone1ForegroundSpurs) {
    using namespace Sm3dl::Renderer;

    const auto morton8 = [](uint32_t x, uint32_t y) noexcept {
        return ((x & 1U) << 0U) | ((y & 1U) << 1U) | ((x & 2U) << 1U) | ((y & 2U) << 2U) | ((x & 4U) << 2U) |
               ((y & 4U) << 3U);
    };
    constexpr uint16_t kW = 32U;
    constexpr uint16_t kH = 32U;
    constexpr uint32_t kHdW = 128U; // 4x scale
    constexpr uint32_t kHdH = 128U;
    const auto encodeA4 = [&](const std::vector<uint8_t>& plane) {
        std::vector<uint8_t> out((kW * kH) / 2U, 0U);
        const uint32_t tilesX = kW / 8U;
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const uint32_t px = ((y / 8U) * tilesX + (x / 8U)) * 64U + morton8(x & 7U, y & 7U);
                const uint8_t nib = static_cast<uint8_t>((plane[static_cast<size_t>(y) * kW + x] + 8U) / 17U) & 0x0FU;
                uint8_t& byte = out[px >> 1U];
                if ((px & 1U) != 0U) {
                    byte = static_cast<uint8_t>((byte & 0x0FU) | (nib << 4U));
                } else {
                    byte = static_cast<uint8_t>((byte & 0xF0U) | nib);
                }
            }
        }
        return out;
    };

    // 2-zone bordered A4 glyph occupying native [6..25] x [6..25]:
    // outer border ring = 136 (width 4 native texels), inner foreground core [10..21] x [10..21] = 255.
    std::vector<uint8_t> nativePlane(kW * kH, 0U);
    for (uint32_t y = 6U; y < 26U; ++y) {
        for (uint32_t x = 6U; x < 26U; ++x) {
            const bool core = (x >= 10U && x < 22U && y >= 10U && y < 22U);
            nativePlane[static_cast<size_t>(y) * kW + x] = core ? 255U : 136U;
        }
    }
    const std::vector<uint8_t> nativeA4 = encodeA4(nativePlane);
    const uint64_t hash = AzaharCityHash64(nativeA4);

    const auto packDir = Root / "two_zone_asym_plateau_and_fg_spur";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json",
                  R"({"name":"TwoZoneAsym","options":{"use_new_hash":true,"flip_png_files":true}})");

    std::vector<uint8_t> hdRgba(kHdW * kHdH * 4U, 0U);
    const auto setHd = [&](uint32_t ny, uint32_t dy, uint32_t nx, uint32_t dx, uint8_t alpha) {
        hdRgba[(static_cast<size_t>(ny * 4U + dy) * kHdW + (nx * 4U + dx)) * 4U + 3U] = alpha;
    };
    // Fill HD border ring with an asymmetric histogram ramp rising through 175..179 and peaking at 179
    // with a sharp cliff at 180 (mimicking downscaled 2-zone vector/HD border packs).
    // Fill foreground core with 255.
    for (uint32_t ny = 6U; ny < 26U; ++ny) {
        for (uint32_t nx = 6U; nx < 26U; ++nx) {
            const bool core = (nx >= 10U && nx < 22U && ny >= 10U && ny < 22U);
            for (uint32_t dy = 0U; dy < 4U; ++dy) {
                for (uint32_t dx = 0U; dx < 4U; ++dx) {
                    if (core) {
                        setHd(ny, dy, nx, dx, 255U);
                    } else {
                        // Weighted toward 179, with tail on 175..178 and zero at 180+ so band5 centers on 177
                        // while the true mode inside [175..179] is 179!
                        const uint32_t idx = (ny * 16U + nx * 4U + dy * 2U + dx) % 10U;
                        const uint8_t borderA = (idx < 4U) ? 179U : (idx < 6U) ? 178U : (idx < 8U) ? 177U : (idx == 8U ? 176U : 175U);
                        setHd(ny, dy, nx, dx, borderA);
                    }
                }
            }
        }
    }
    // 1) Pure border texel at (7, 14) with HD value 179: after refined mode 179 -> 136 remapping,
    //    MUST land cleanly at <= 136 (NOT 138..139 foreground bleed!).
    setHd(14U, 1U, 7U, 1U, 179U);
    // 2) Valid foreground curve AA feather in border-only native texel (9, 14) at dx=3
    //    (distance = 0.125 native px <= 0.25 from native core x=10): MUST stay > 136!
    setHd(14U, 2U, 9U, 3U, 235U);
    // 3) Foreground overshoot spur (alpha=255) sticking into native border-only texel (9, 10) at dx=0
    //    (distance = 0.875 native px >= 0.50 from core x=10) AND isolated in border-only texel (7, 10):
    //    MUST be clamped cleanly back down to native border plateau 136!
    setHd(10U, 2U, 9U, 0U, 255U);
    setHd(10U, 2U, 7U, 2U, 255U);

    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(kW, kH, hash, 11U, 0U), kHdW, kHdH, hdRgba);

    AzaharTexturePackRuntime rt;
    rt.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .CompactFormats = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    rt.WaitForPendingLoads();

    const auto repl = rt.ResolveAndMaybeDump({
        .Width = kW, .Height = kH, .NativeFormat = 11U, .MipLevel = 0U,
        .NativeBytes = nativeA4, .UiTexture = true,
    });
    ASSERT_NE(repl, nullptr);
    EXPECT_EQ(repl->Format, AzaharTexturePixelFormat::R8Alpha);
    const auto base = repl->BasePixelSpan();
    const auto getHd = [&](uint32_t ny, uint32_t dy, uint32_t nx, uint32_t dx) -> uint8_t {
        return base[static_cast<size_t>(ny * 4U + dy) * kHdW + (nx * 4U + dx)];
    };
    EXPECT_EQ(getHd(14U, 2U, 14U, 2U), 255U); // Foreground core preserved
    EXPECT_EQ(getHd(14U, 1U, 7U, 1U), 136U);  // Asymmetric mode 179 maps cleanly to 136 (no >136 bleed)
    EXPECT_GT(getHd(14U, 2U, 9U, 3U), 180U);  // <= 0.25px foreground curve AA preserved
    EXPECT_EQ(getHd(10U, 2U, 9U, 0U), 136U);  // >= 0.50px Zone-1 foreground spur clamped to border plateau 136
    EXPECT_EQ(getHd(10U, 2U, 7U, 2U), 136U);  // Isolated Zone-1 foreground spur clamped to border plateau 136
}

TEST(Sm3dlAzaharTexturePack, DownscaleRgba8HalfCrispFilterAndPremulAlpha) {
    using namespace Sm3dl::Renderer;

    // 1. Constant opaque image is preserved bit-exactly.
    {
        constexpr uint32_t kW = 16U;
        constexpr uint32_t kH = 16U;
        std::vector<uint8_t> src(kW * kH * 4U);
        for (size_t i = 0U; i < src.size(); i += 4U) {
            src[i + 0U] = 42U;
            src[i + 1U] = 137U;
            src[i + 2U] = 211U;
            src[i + 3U] = 255U;
        }
        std::vector<uint8_t> dst((kW >> 1U) * (kH >> 1U) * 4U, 0U);
        DownscaleRgba8HalfCrisp(src.data(), kW, kH, dst.data());
        for (size_t i = 0U; i < dst.size(); i += 4U) {
            EXPECT_EQ(dst[i + 0U], 42U);
            EXPECT_EQ(dst[i + 1U], 137U);
            EXPECT_EQ(dst[i + 2U], 211U);
            EXPECT_EQ(dst[i + 3U], 255U);
        }
    }

    // 2. Separable [-1, 9, 9, -1] / 16 retains sharper mid-frequency stripe
    //    contrast than plain 2x2 box filtering and clamps safely to [0, 255].
    {
        constexpr uint32_t kW = 16U;
        constexpr uint32_t kH = 16U;
        std::vector<uint8_t> src(kW * kH * 4U, 255U);
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                // 4px-period smooth wave in [40..200] plus saturated [0..255] step in B.
                const uint8_t stripe = ((x % 4U) < 2U) ? 200U : 40U;
                const uint8_t hardStep = (x < 8U) ? 255U : 0U;
                const size_t idx = (static_cast<size_t>(y) * kW + x) * 4U;
                src[idx + 0U] = stripe;
                src[idx + 1U] = stripe;
                src[idx + 2U] = hardStep;
                src[idx + 3U] = 255U;
            }
        }
        std::vector<uint8_t> crisp((kW >> 1U) * (kH >> 1U) * 4U, 0U);
        std::vector<uint8_t> box((kW >> 1U) * (kH >> 1U) * 4U, 0U);
        DownscaleRgba8HalfCrisp(src.data(), kW, kH, crisp.data());
        DownscaleRgba8Half(src.data(), kW, kH, box.data());
        // Interior bright bar x=2 (src x=4,5 = 200, neighbors x=3,6 = 40):
        // box = 200, crisp = (-40 + 9*200 + 9*200 - 40)/16 = 3520/16 = 220 (> box!).
        // Interior dark bar x=3 (src x=6,7 = 40, neighbors x=5,8 = 200):
        // box = 40, crisp = (-200 + 9*40 + 9*40 - 200)/16 = 320/16 = 20 (< box!).
        const size_t brightIdx = (static_cast<size_t>(4U) * (kW >> 1U) + 2U) * 4U;
        const size_t darkIdx = (static_cast<size_t>(4U) * (kW >> 1U) + 3U) * 4U;
        EXPECT_EQ(box[brightIdx], 200U);
        EXPECT_EQ(crisp[brightIdx], 220U);
        EXPECT_EQ(box[darkIdx], 40U);
        EXPECT_EQ(crisp[darkIdx], 20U);
        // Saturated step in B stays safely clamped in [0, 255].
        const size_t stepLeft = (static_cast<size_t>(4U) * (kW >> 1U) + 3U) * 4U;
        const size_t stepRight = (static_cast<size_t>(4U) * (kW >> 1U) + 4U) * 4U;
        EXPECT_EQ(crisp[stepLeft + 2U], 255U);
        EXPECT_EQ(crisp[stepRight + 2U], 0U);
    }

    // 3. Premultiplied alpha prevents dark/magenta fringes along cutout borders.
    {
        constexpr uint32_t kW = 16U;
        constexpr uint32_t kH = 16U;
        std::vector<uint8_t> src(kW * kH * 4U, 0U);
        for (uint32_t y = 0U; y < kH; ++y) {
            for (uint32_t x = 0U; x < kW; ++x) {
                const size_t idx = (static_cast<size_t>(y) * kW + x) * 4U;
                if (x < 8U) {
                    // Opaque green leaf.
                    src[idx + 0U] = 0U;
                    src[idx + 1U] = 200U;
                    src[idx + 2U] = 0U;
                    src[idx + 3U] = 255U;
                } else {
                    // Transparent border with stray magenta RGB.
                    src[idx + 0U] = 255U;
                    src[idx + 1U] = 0U;
                    src[idx + 2U] = 255U;
                    src[idx + 3U] = 0U;
                }
            }
        }
        std::vector<uint8_t> dst((kW >> 1U) * (kH >> 1U) * 4U, 0U);
        DownscaleRgba8HalfCrisp(src.data(), kW, kH, dst.data());
        // Edge pixel inside leaf (x = 3) must remain pure green (0, 200, 0, 255)
        // with zero magenta bleed from adjacent transparent pixels.
        const size_t leafEdge = (static_cast<size_t>(4U) * (kW >> 1U) + 3U) * 4U;
        EXPECT_EQ(dst[leafEdge + 0U], 0U);
        EXPECT_EQ(dst[leafEdge + 1U], 200U);
        EXPECT_EQ(dst[leafEdge + 2U], 0U);
        EXPECT_EQ(dst[leafEdge + 3U], 255U);
    }

    // 4. Thin edge cases (1x4, 8x1, 1x1, null/zero) never crash or read out of bounds.
    {
        const std::vector<uint8_t> strip1x4{
            10U, 20U, 30U, 255U,
            10U, 20U, 30U, 255U,
            90U, 100U, 110U, 255U,
            90U, 100U, 110U, 255U,
        };
        std::vector<uint8_t> out1x2(2U * 4U, 0U);
        DownscaleRgba8HalfCrisp(strip1x4.data(), 1U, 4U, out1x2.data());
        EXPECT_LE(out1x2[0U], 10U);
        EXPECT_GE(out1x2[4U], 90U);

        const std::vector<uint8_t> pixel{77U, 88U, 99U, 128U};
        std::vector<uint8_t> out1x1(4U, 0U);
        DownscaleRgba8HalfCrisp(pixel.data(), 1U, 1U, out1x1.data());
        EXPECT_EQ(out1x1, pixel);
        DownscaleRgba8HalfCrisp(nullptr, 4U, 4U, out1x1.data());
        DownscaleRgba8HalfCrisp(pixel.data(), 0U, 4U, out1x1.data());
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, Wave24bCrispWorldMipsSbtFlagAndTexCache2048Limit) {
    using namespace Sm3dl::Renderer;

    // 1. SBT flag invalidation: older crisp-ringing flags (crispWorldMips=true)
    //    must differ from default clean box-mip flags (kSbtFlagCrispWorldMips clear).
    const uint32_t crispSbtFlags = MakeSbtEncodeFlags(true, 0U, 1024U, false, true, true);
    const uint32_t cleanSbtFlags = MakeSbtEncodeFlags(true, 0U, 1024U);
    EXPECT_NE(crispSbtFlags & kSbtFlagCrispWorldMips, 0U);
    EXPECT_EQ(cleanSbtFlags & kSbtFlagCrispWorldMips, 0U);
    EXPECT_NE(crispSbtFlags, cleanSbtFlags);

    // 2. End-to-end mip chain check: world Mip 1+ all use non-overshooting 2x2
    //    box DownscaleRgba8Half (no negative-lobe ringing on fine foliage/grass),
    //    and UI keeps alpha-weighted mips.
    const auto packDir = Root / "wave24b_crisp_mips_pack";
    const auto cacheDir = Root / "wave24b_texcache";
    std::filesystem::create_directories(packDir);
    std::filesystem::create_directories(cacheDir);
    WriteTextFile(packDir / "pack.json",
                  R"({"name":"Wave24bTest","options":{"use_new_hash":true,"flip_png_files":true}})");

    const std::vector<uint8_t> worldNative(16U, 0x51U);
    const std::vector<uint8_t> world2kNative(16U, 0x62U);
    const uint64_t worldHash = AzaharCityHash64(worldNative);
    const uint64_t world2kHash = AzaharCityHash64(world2kNative);

    // 32x32 striped world PNG (16px native -> 2x replacement -> Mips: 32, 16, 8, 4, 2, 1).
    constexpr uint32_t kW = 32U;
    constexpr uint32_t kH = 32U;
    std::vector<uint8_t> striped(kW * kH * 4U, 255U);
    for (uint32_t y = 0U; y < kH; ++y) {
        for (uint32_t x = 0U; x < kW; ++x) {
            const uint8_t v = ((x % 4U) < 2U) ? 200U : 40U;
            const size_t idx = (static_cast<size_t>(y) * kW + x) * 4U;
            striped[idx + 0U] = v;
            striped[idx + 1U] = 120U;
            striped[idx + 2U] = ((y % 8U) < 4U) ? 210U : 30U;
            striped[idx + 3U] = 255U;
        }
    }
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, worldHash, 0U, 0U), kW, kH, striped);

    // 2048x2048 world PNG for Switch BC7 texcache 2048px vs uncompressed 1024px budget check.
    {
        std::vector<uint8_t> bigWorld(2048ULL * 2048ULL * 4U, 255U);
        for (size_t i = 0U; i < bigWorld.size(); i += 4U) {
            bigWorld[i + 0U] = 90U;
            bigWorld[i + 1U] = 160U;
            bigWorld[i + 2U] = 210U;
            bigWorld[i + 3U] = 255U;
        }
        WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(256U, 256U, world2kHash, 0U, 0U),
                              2048U, 2048U, bigWorld);
    }

    {
        AzaharTexturePackRuntime rt;
        rt.SetProactivePrewarmBudgetBytesForTest(0U);
        rt.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = false,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
        });
        rt.WaitForPendingLoads();

        const auto repl = rt.ResolveAndMaybeDump({
            .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
            .NativeBytes = worldNative, .UiTexture = false,
        });
        ASSERT_NE(repl, nullptr);
        ASSERT_NE(repl->ExtraMipsRgba8, nullptr);
        ASSERT_GE(repl->ExtraMipsRgba8->size(), 3U);

        std::vector<uint8_t> crispMip1(16U * 16U * 4U);
        std::vector<uint8_t> expectedMip1(16U * 16U * 4U);
        std::vector<uint8_t> expectedMip2(8U * 8U * 4U);
        std::vector<uint8_t> expectedMip3(4U * 4U * 4U);
        DownscaleRgba8HalfCrisp(striped.data(), 32U, 32U, crispMip1.data());
        DownscaleRgba8Half(striped.data(), 32U, 32U, expectedMip1.data());
        DownscaleRgba8Half(expectedMip1.data(), 16U, 16U, expectedMip2.data());
        DownscaleRgba8Half(expectedMip2.data(), 8U, 8U, expectedMip3.data());

        EXPECT_EQ((*repl->ExtraMipsRgba8)[0U], expectedMip1);
        EXPECT_NE((*repl->ExtraMipsRgba8)[0U], crispMip1);
        EXPECT_EQ((*repl->ExtraMipsRgba8)[1U], expectedMip2);
        EXPECT_EQ((*repl->ExtraMipsRgba8)[2U], expectedMip3);
    }

    // 3. Switch limits with MaxWorldDimension=0 (auto):
    //    - TextureCacheEnabled=false -> caps 256x256 world 2048px PNG to 1024x1024.
    //    - TextureCacheEnabled=true  -> keeps full 2048x2048 (4 MiB in BC7).
    {
        AzaharTexturePackRuntime rtNoCache;
        rtNoCache.SetProactivePrewarmBudgetBytesForTest(0U);
        rtNoCache.SetEnforceSwitchTextureLimitsForTest(true);
        rtNoCache.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = false,
            .CompactFormats = true,
            .MaxWorldDimension = 0U,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = false,
        });
        rtNoCache.WaitForPendingLoads();

        const auto repl1k = rtNoCache.ResolveAndMaybeDump({
            .Width = 256U, .Height = 256U, .NativeFormat = 0U, .MipLevel = 0U,
            .NativeBytes = world2kNative, .UiTexture = false,
        });
        ASSERT_NE(repl1k, nullptr);
        EXPECT_EQ(repl1k->Width, 1024U);
        EXPECT_EQ(repl1k->Height, 1024U);
    }

    {
        AzaharTexturePackRuntime rtCache;
        rtCache.SetProactivePrewarmBudgetBytesForTest(0U);
        rtCache.SetEnforceSwitchTextureLimitsForTest(true);
        rtCache.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = false,
            .CompactFormats = true,
            .MaxWorldDimension = 0U,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 64ULL << 20,
        });
        rtCache.WaitForPendingLoads();

        const auto repl2k = rtCache.ResolveAndMaybeDump({
            .Width = 256U, .Height = 256U, .NativeFormat = 0U, .MipLevel = 0U,
            .NativeBytes = world2kNative, .UiTexture = false,
        });
        ASSERT_NE(repl2k, nullptr);
        EXPECT_EQ(repl2k->Width, 2048U);
        EXPECT_EQ(repl2k->Height, 2048U);
        rtCache.WaitForPendingTexCacheEncodes();
        EXPECT_EQ(rtCache.Snapshot().TexCacheEncoded, 1U);
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, TwoTierPriorityQueuePreservesFifoAndSupportsPromotion) {
    using namespace Sm3dl::Renderer;
    AzaharTwoTierPriorityQueue<int> queue;
    EXPECT_TRUE(queue.Empty());
    EXPECT_EQ(queue.Size(), 0U);

    // Enqueue normal items first, then multiple priority items, then another normal item.
    // Priority tier must drain ahead of normal tier in strict FIFO order (10, 20, 30),
    // NOT LIFO reversed (30, 20, 10), followed by normal items in FIFO order (1, 2, 3).
    queue.PushNormal(1);
    queue.PushNormal(2);
    queue.PushPriority(10);
    queue.PushPriority(20);
    queue.PushPriority(30);
    queue.PushNormal(3);
    EXPECT_EQ(queue.PrioritySize(), 3U);
    EXPECT_EQ(queue.NormalSize(), 3U);
    EXPECT_EQ(queue.Size(), 6U);

    // Urgent front jumps ahead of priority FIFO without disturbing existing FIFO order.
    queue.PushUrgentFront(99);
    EXPECT_EQ(queue.PrioritySize(), 4U);

    // PromoteToPriority moves a normal item to the FIFO tail of priority.
    EXPECT_TRUE(queue.PromoteToPriority([](int v) noexcept { return v == 2; }));
    EXPECT_EQ(queue.PrioritySize(), 5U);
    EXPECT_EQ(queue.NormalSize(), 2U);

    // PromoteFront pulls a matching item (from normal or priority) to the very front.
    EXPECT_TRUE(queue.PromoteFront([](int v) noexcept { return v == 3; }));
    EXPECT_EQ(queue.PrioritySize(), 6U);
    EXPECT_EQ(queue.NormalSize(), 1U);

    // ForEach iterates priority tier first, then normal tier, stopping early on false.
    std::vector<int> visited;
    queue.ForEach([&](int& v) {
        visited.push_back(v);
        return visited.size() < 3U;
    });
    const std::vector<int> expectedPrefix{3, 99, 10};
    EXPECT_EQ(visited, expectedPrefix);

    std::vector<int> popped;
    int item = 0;
    while (queue.Pop(item)) {
        popped.push_back(item);
    }
    const std::vector<int> expectedOrder{3, 99, 10, 20, 30, 2, 1};
    EXPECT_EQ(popped, expectedOrder);
    EXPECT_TRUE(queue.Empty());
}

TEST_F(Sm3dlAzaharTexturePackTest, PrioritizeFrontDecodeQueueResolvesMixedPriorityRequestsCleanly) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "fifo_priority_pack";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json", R"({"name":"FifoPriorityPack","options":{"use_new_hash":true,"flip_png_files":true}})");

    const std::vector<uint8_t> nativeA(16U * 16U * 4U, 0x11U);
    const std::vector<uint8_t> nativeB(16U * 16U * 4U, 0x22U);
    const std::vector<uint8_t> nativeC(16U * 16U * 4U, 0x33U);
    const std::vector<uint8_t> nativeN(16U * 16U * 4U, 0x44U);
    const uint64_t hashA = AzaharCityHash64(nativeA);
    const uint64_t hashB = AzaharCityHash64(nativeB);
    const uint64_t hashC = AzaharCityHash64(nativeC);
    const uint64_t hashN = AzaharCityHash64(nativeN);
    const std::vector<uint8_t> hdA(32U * 32U * 4U, 0xA1U);
    const std::vector<uint8_t> hdB(32U * 32U * 4U, 0xB2U);
    const std::vector<uint8_t> hdC(32U * 32U * 4U, 0xC3U);
    const std::vector<uint8_t> hdN(32U * 32U * 4U, 0xD4U);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashA, 0U, 0U), 32U, 32U, hdA);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashB, 0U, 0U), 32U, 32U, hdB);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashC, 0U, 0U), 32U, 32U, hdC);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashN, 0U, 0U), 32U, 32U, hdN);

    AzaharTexturePackRuntime rt;
    rt.SetProactivePrewarmBudgetBytesForTest(0U);
    rt.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = false,
        .CompactFormats = false,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    rt.WaitForPendingLoads();

    (void)rt.ResolveOrQueue({
        .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeN, .PrioritizeFront = false, .UiTexture = false, .SyncWaitMs = 0U,
    });
    // Re-requesting a normal-queued hash with PrioritizeFront=true promotes it cleanly.
    (void)rt.ResolveOrQueue({
        .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeN, .PrioritizeFront = true, .UiTexture = true, .SyncWaitMs = 0U,
    });
    (void)rt.ResolveOrQueue({
        .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeA, .PrioritizeFront = true, .UiTexture = false, .SyncWaitMs = 0U,
    });
    (void)rt.ResolveOrQueue({
        .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeB, .PrioritizeFront = true, .UiTexture = false, .SyncWaitMs = 0U,
    });
    (void)rt.ResolveOrQueue({
        .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeC, .PrioritizeFront = true, .UiTexture = false, .SyncWaitMs = 0U,
    });
    rt.WaitForPendingLoads();

    const auto resA = rt.PollQueued(hashA);
    const auto resB = rt.PollQueued(hashB);
    const auto resC = rt.PollQueued(hashC);
    const auto resN = rt.PollQueued(hashN);
    ASSERT_EQ(resA.State, AzaharTextureResolveState::Ready);
    ASSERT_EQ(resB.State, AzaharTextureResolveState::Ready);
    ASSERT_EQ(resC.State, AzaharTextureResolveState::Ready);
    ASSERT_EQ(resN.State, AzaharTextureResolveState::Ready);
    EXPECT_TRUE(resN.Replacement->UiTexture);
    EXPECT_EQ(rt.PendingLoadsCount(), 0U);
}

TEST_F(Sm3dlAzaharTexturePackTest, PremulAlphaRgbRepairFixesMaterialMasksImmediateDeferredCutoutsAndStalePrewarm) {
    using namespace Sm3dl::Renderer;

    // Helper: build a 16x16 PICA ETC1A4 (format 13) texture from 4x4 subblock
    // RGB555 colors and 4-bit alpha nibbles (16 subblocks across 2x2 8x8 tiles).
    const auto makeEtc1A4SolidSubblock = [](uint8_t r5, uint8_t g5, uint8_t b5, uint8_t alphaNib,
                                            uint8_t out16[16]) {
        uint64_t alphaWord = 0ULL;
        const uint64_t nib = static_cast<uint64_t>(alphaNib & 0x0FU);
        for (uint32_t i = 0U; i < 16U; ++i) {
            alphaWord |= nib << (i * 4U);
        }
        // Differential ETC1 block with delta=0, table1=table2=0, pixel indices=0 (+2 modifier).
        const uint64_t colorWord = (static_cast<uint64_t>(r5 & 0x1FU) << 59U) |
                                   (static_cast<uint64_t>(g5 & 0x1FU) << 51U) |
                                   (static_cast<uint64_t>(b5 & 0x1FU) << 43U) |
                                   (1ULL << 33U);
        for (uint32_t i = 0U; i < 8U; ++i) {
            out16[i] = static_cast<uint8_t>((alphaWord >> (i * 8U)) & 0xFFU);
            out16[8U + i] = static_cast<uint8_t>((colorWord >> (i * 8U)) & 0xFFU);
        }
    };
    const auto buildEtc1A4_16x16 = [&](const std::array<uint8_t, 4>& rowAlphaNibs,
                                       uint8_t r5, uint8_t g5, uint8_t b5) {
        // 16x16 ETC1A4 = 2x2 tiles * 4 subblocks * 16 bytes = 256 bytes.
        std::vector<uint8_t> bytes(256U, 0U);
        for (uint32_t ty = 0U; ty < 2U; ++ty) {
            for (uint32_t tx = 0U; tx < 2U; ++tx) {
                const size_t tileBase = (static_cast<size_t>(ty) * 2U + tx) * 64U;
                for (uint32_t sy = 0U; sy < 2U; ++sy) {
                    const uint8_t nib = rowAlphaNibs[ty * 2U + sy];
                    for (uint32_t sx = 0U; sx < 2U; ++sx) {
                        const size_t sbIdx = sy * 2U + sx;
                        makeEtc1A4SolidSubblock(r5, g5, b5, nib, bytes.data() + tileBase + sbIdx * 16U);
                    }
                }
            }
        }
        return bytes;
    };

    // Native stone base color: r5=18 -> Expand5To8(18)=148 +2 = 150,
    // g5=17 -> 140 +2 = 142, b5=15 -> 123 +2 = 125.
    constexpr uint8_t kR5 = 18U;
    constexpr uint8_t kG5 = 17U;
    constexpr uint8_t kB5 = 15U;
    // Material-mask native ETC1A4: 50% A=0 visible stone, 25% A=68 (midA=25% >= 15%), 25% A=255.
    const std::vector<uint8_t> matNative = buildEtc1A4_16x16({0U, 0U, 4U, 15U}, kR5, kG5, kB5);
    // Binary-cutout native ETC1A4: 50% A=0 visible stone, 50% A=255 (midA=0% < 15%).
    const std::vector<uint8_t> cutNative = buildEtc1A4_16x16({0U, 0U, 15U, 15U}, kR5, kG5, kB5);

    // 1. SBT flag invalidation check: kSbtFlagNativeAlphaRgbRepair is set by default.
    const uint32_t oldSbtFlags = MakeSbtEncodeFlags(true, 0U, 1024U, false, true, false, false);
    const uint32_t newSbtFlags = MakeSbtEncodeFlags(true, 0U, 1024U);
    EXPECT_EQ(oldSbtFlags & kSbtFlagNativeAlphaRgbRepair, 0U);
    EXPECT_NE(newSbtFlags & kSbtFlagNativeAlphaRgbRepair, 0U);
    EXPECT_NE(oldSbtFlags, newSbtFlags);

    // 2. Direct unit check of RepairPremultipliedAlphaRgb on a binary cutout (midA < 15%).
    {
        constexpr uint32_t kHd = 64U;
        std::vector<uint8_t> hd(static_cast<size_t>(kHd) * kHd * 4U, 0U);
        for (uint32_t y = 0U; y < kHd; ++y) {
            for (uint32_t x = 0U; x < kHd; ++x) {
                uint8_t* p = hd.data() + (static_cast<size_t>(y) * kHd + x) * 4U;
                if (y < 32U) {
                    p[0] = 0U; p[1] = 0U; p[2] = 0U; p[3] = 0U; // premul-wiped A=0
                } else if (y < 40U) {
                    p[0] = 0U; p[1] = 255U; p[2] = 255U; p[3] = 4U; // extreme A<=8 neon cyan spike
                } else if (y < 48U) {
                    p[0] = 200U; p[1] = 100U; p[2] = 50U; p[3] = 32U; // normal A=32 cutout edge
                } else {
                    p[0] = 215U; p[1] = 55U; p[2] = 35U; p[3] = 220U; // A>=96 4K detail
                }
            }
        }
        EXPECT_TRUE(RepairPremultipliedAlphaRgb(hd.data(), kHd, kHd, 13U, 16U, 16U, cutNative));
        const auto px = [&](uint32_t x, uint32_t y) {
            return hd.data() + (static_cast<size_t>(y) * kHd + x) * 4U;
        };
        // A==0 restored to native RGB, alpha preserved verbatim.
        EXPECT_NEAR(px(8U, 8U)[0], 150, 2);
        EXPECT_NEAR(px(8U, 8U)[1], 142, 2);
        EXPECT_NEAR(px(8U, 8U)[2], 125, 2);
        EXPECT_EQ(px(8U, 8U)[3], 0U);
        // Extreme A<=8 neon spike clamped to native RGB.
        EXPECT_NEAR(px(8U, 34U)[0], 150, 2);
        EXPECT_NEAR(px(8U, 34U)[1], 142, 2);
        EXPECT_NEAR(px(8U, 34U)[2], 125, 2);
        EXPECT_EQ(px(8U, 34U)[3], 4U);
        // Binary cutout A=32 normal edge untouched.
        EXPECT_EQ(px(8U, 44U)[0], 200U);
        EXPECT_EQ(px(8U, 44U)[1], 100U);
        EXPECT_EQ(px(8U, 44U)[2], 50U);
        EXPECT_EQ(px(8U, 44U)[3], 32U);
        // A>=96 4K detail 100% untouched.
        EXPECT_EQ(px(8U, 56U)[0], 215U);
        EXPECT_EQ(px(8U, 56U)[1], 55U);
        EXPECT_EQ(px(8U, 56U)[2], 35U);
        EXPECT_EQ(px(8U, 56U)[3], 220U);
        // Idempotent fast zero-alloc reject on clean/already-repaired buffer.
        EXPECT_FALSE(RepairPremultipliedAlphaRgb(hd.data(), kHd, kHd, 13U, 16U, 16U, cutNative));
    }

    // 3. End-to-end runtime test: immediate material-mask repair, deferred
    //    boot-prewarm repair + .sbt write, and stale pack_boot_prewarm.txt ui=1 cure.
    const auto packDir = Root / "premul_repair_pack";
    const auto cacheDir = Root / "premul_repair_sbt";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json",
                  R"({"name":"PremulRepairPack","options":{"use_new_hash":true,"flip_png_files":true}})");

    const auto makeWipedMaterialPng = []() {
        constexpr uint32_t kDim = 256U;
        std::vector<uint8_t> rgba(static_cast<size_t>(kDim) * kDim * 4U, 0U);
        for (uint32_t y = 0U; y < kDim; ++y) {
            for (uint32_t x = 0U; x < kDim; ++x) {
                uint8_t* p = rgba.data() + (static_cast<size_t>(y) * kDim + x) * 4U;
                if (y < 128U) {
                    p[0] = 0U; p[1] = 0U; p[2] = 0U; p[3] = 0U; // A=0 wiped to black
                } else if (y < 160U) {
                    p[0] = 210U; p[1] = 210U; p[2] = 210U; p[3] = 3U; // A<=4 washed spike
                } else if (y < 192U) {
                    if (x < 128U) {
                        p[0] = 255U; p[1] = 0U; p[2] = 255U; p[3] = 40U; // neon magenta spike
                    } else {
                        p[0] = 138U; p[1] = 132U; p[2] = 118U; p[3] = 40U; // subtle HD detail
                    }
                } else {
                    p[0] = 220U; p[1] = 60U; p[2] = 40U; p[3] = 255U; // A>=96 4K detail
                }
            }
        }
        return rgba;
    };

    const std::vector<uint8_t> wipedPng = makeWipedMaterialPng();
    const std::vector<uint8_t> matNativeB = buildEtc1A4_16x16({0U, 0U, 4U, 15U}, kR5, kG5, static_cast<uint8_t>(kB5 + 1U));
    const std::vector<uint8_t> matNativeC = buildEtc1A4_16x16({0U, 0U, 4U, 15U}, kR5, static_cast<uint8_t>(kG5 + 1U), kB5);
    const uint64_t hashImmediate = AzaharCityHash64(matNative);
    const uint64_t hashDeferred = AzaharCityHash64(matNativeB);
    const uint64_t hashPoisonedUi = AzaharCityHash64(matNativeC);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashImmediate, 13U, 0U), 256U, 256U, wipedPng);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashDeferred, 13U, 0U), 256U, 256U, wipedPng);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashPoisonedUi, 13U, 0U), 256U, 256U, wipedPng);

    // Pre-populate manifest with hashPoisonedUi wrongly marked ui=1, and
    // hashDeferred marked ui=0 (boot-prewarmed without nativeBytes).
    const auto manifestPath = Root / "pack_boot_prewarm_repair.txt";
    {
        std::ofstream mf(manifestPath);
        mf << "v1\n"
           << std::hex << std::nouppercase << std::setw(16) << std::setfill('0') << hashDeferred
           << " 1 16 16 13 0\n"
           << std::hex << std::nouppercase << std::setw(16) << std::setfill('0') << hashPoisonedUi
           << " 1 16 16 13 1\n";
    }

    const auto checkRepairedMaterial = [](const AzaharTextureReplacement& repl, int expG, int expB) {
        ASSERT_EQ(repl.Format, AzaharTexturePixelFormat::Rgba8);
        ASSERT_NE(repl.Rgba8, nullptr);
        ASSERT_EQ(repl.Width, 256U);
        ASSERT_EQ(repl.Height, 256U);
        EXPECT_FALSE(repl.UiTexture);
        EXPECT_FALSE(repl.PendingNativeAlphaRgbRepair);
        EXPECT_EQ(repl.MipLevelCount(), 9U);
        const auto px = [&](uint32_t x, uint32_t y) {
            return repl.Rgba8->data() + (static_cast<size_t>(y) * 256U + x) * 4U;
        };
        EXPECT_NEAR(px(32U, 32U)[0], 150, 2);
        EXPECT_NEAR(px(32U, 32U)[1], expG, 2);
        EXPECT_NEAR(px(32U, 32U)[2], expB, 2);
        EXPECT_EQ(px(32U, 32U)[3], 0U);
        EXPECT_NEAR(px(32U, 144U)[0], 150, 2);
        EXPECT_NEAR(px(32U, 144U)[1], expG, 2);
        EXPECT_NEAR(px(32U, 144U)[2], expB, 2);
        EXPECT_EQ(px(32U, 144U)[3], 3U);
        EXPECT_NEAR(px(32U, 176U)[0], 150, 2);
        EXPECT_NEAR(px(32U, 176U)[1], expG, 2);
        EXPECT_NEAR(px(32U, 176U)[2], expB, 2);
        EXPECT_EQ(px(32U, 176U)[3], 40U);
        EXPECT_EQ(px(200U, 176U)[0], 138U);
        EXPECT_EQ(px(200U, 176U)[1], 132U);
        EXPECT_EQ(px(200U, 176U)[2], 118U);
        EXPECT_EQ(px(200U, 176U)[3], 40U);
        EXPECT_EQ(px(32U, 224U)[0], 220U);
        EXPECT_EQ(px(32U, 224U)[1], 60U);
        EXPECT_EQ(px(32U, 224U)[2], 40U);
        EXPECT_EQ(px(32U, 224U)[3], 255U);
    };

    AzaharTexturePackRuntime rt;
    rt.SetProactivePrewarmBudgetBytesForTest(0U);
    rt.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .CompactFormats = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
        .PrewarmCachePath = manifestPath,
        .TextureCacheEnabled = true,
        .TextureCacheDirectory = cacheDir,
        .TextureCacheMaxBytes = 64ULL << 20,
    });
    rt.WaitForPendingLoads();
    rt.WaitForPendingTexCacheEncodes();

    // Deferred boot-prewarm entry must be flagged PendingNativeAlphaRgbRepair,
    // withheld from pre-upload collection, and NOT yet written to .sbt cache
    // (only the stale ui=1 prewarm entry writes its isolated lossless UI .sbt).
    const auto prewarmDeferred = rt.PollQueued(hashDeferred);
    ASSERT_EQ(prewarmDeferred.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(prewarmDeferred.Replacement, nullptr);
    EXPECT_TRUE(prewarmDeferred.Replacement->PendingNativeAlphaRgbRepair);
    EXPECT_EQ(rt.Snapshot().TexCacheEncoded, 1U);
    {
        std::vector<std::shared_ptr<const AzaharTextureReplacement>> preupload;
        rt.CollectReadyBootPrewarmReplacements(rt.PackGeneration(), preupload, 64U);
        for (const auto& r : preupload) {
            EXPECT_NE(r->NativeHash, hashDeferred);
        }
    }

    // (a) Immediate decode with NativeBytes repairs RGB on first decode and writes .sbt.
    const auto immRepl = rt.ResolveAndMaybeDump({
        .Width = 16U, .Height = 16U, .NativeFormat = 13U, .MipLevel = 0U,
        .NativeBytes = matNative, .UiTexture = false,
    });
    ASSERT_NE(immRepl, nullptr);
    checkRepairedMaterial(*immRepl, 142, 125);
    rt.WaitForPendingTexCacheEncodes();
    EXPECT_EQ(rt.Snapshot().TexCacheEncoded, 2U);

    // (b) First live bind of deferred prewarm entry queues urgent repair and writes .sbt.
    const auto defFirst = rt.ResolveOrQueue({
        .Width = 16U, .Height = 16U, .NativeFormat = 13U, .MipLevel = 0U,
        .NativeBytes = matNativeB, .UiTexture = false, .SyncWaitMs = 0U,
    });
    ASSERT_EQ(defFirst.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(defFirst.Replacement, nullptr);
    EXPECT_TRUE(defFirst.Replacement->PendingNativeAlphaRgbRepair);
    rt.WaitForPendingLoads();
    rt.WaitForPendingTexCacheEncodes();
    const auto defAfter = rt.PollQueued(hashDeferred);
    ASSERT_EQ(defAfter.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(defAfter.Replacement, nullptr);
    EXPECT_NE(defAfter.Replacement->SourceId, defFirst.Replacement->SourceId);
    checkRepairedMaterial(*defAfter.Replacement, 142, 134);
    EXPECT_EQ(rt.Snapshot().TexCacheEncoded, 3U);

    // (c) Stale ui=1 prewarm entry initially has UiTexture=true and 3 UI mips;
    //     world bind triggers worldNeedsUpgradeFromUi, produces 9 world mips +
    //     repaired premul RGB, and cures pack_boot_prewarm.txt back to ui=0!
    const auto poisonedPre = rt.PollQueued(hashPoisonedUi);
    ASSERT_EQ(poisonedPre.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(poisonedPre.Replacement, nullptr);
    EXPECT_TRUE(poisonedPre.Replacement->UiTexture);
    EXPECT_EQ(poisonedPre.Replacement->MipLevelCount(), 3U);

    const auto worldUpgrade = rt.ResolveOrQueue({
        .Width = 16U, .Height = 16U, .NativeFormat = 13U, .MipLevel = 0U,
        .NativeBytes = matNativeC, .UiTexture = false, .SyncWaitMs = 0U,
    });
    ASSERT_EQ(worldUpgrade.State, AzaharTextureResolveState::Ready);
    EXPECT_TRUE(worldUpgrade.UpgradePending);
    rt.WaitForPendingLoads();
    rt.WaitForPendingTexCacheEncodes();
    const auto worldAfter = rt.PollQueued(hashPoisonedUi);
    ASSERT_EQ(worldAfter.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(worldAfter.Replacement, nullptr);
    checkRepairedMaterial(*worldAfter.Replacement, 150, 125);
    EXPECT_EQ(rt.Snapshot().TexCacheEncoded, 4U);

    // Shutdown persists the cured ui=0 entry back to pack_boot_prewarm.txt.
    rt.Shutdown();
    {
        std::ifstream mfIn(manifestPath);
        std::string line;
        bool sawCuredWorld = false;
        std::ostringstream wantHex;
        wantHex << std::hex << std::nouppercase << std::setw(16) << std::setfill('0') << hashPoisonedUi;
        while (std::getline(mfIn, line)) {
            if (line.find(wantHex.str()) != std::string::npos) {
                sawCuredWorld = line.ends_with(" 0") || line.ends_with(" 0\r");
            }
        }
        EXPECT_TRUE(sawCuredWorld);
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, EagerTexCachePrecleanRunsAtStartupWithoutEncodeJob) {
    using namespace Sm3dl::Renderer;

    const auto packDir = Root / "eager_preclean_pack";
    const auto cacheDirA = Root / "eager_preclean_cache_a";
    const auto cacheDirB = Root / "eager_preclean_cache_b";
    std::filesystem::create_directories(packDir);
    std::filesystem::create_directories(cacheDirA);
    std::filesystem::create_directories(cacheDirB);

    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{
            {"name", "Eager Preclean Pack"},
            {"options", {{"use_new_hash", true}, {"flip_png_files", true}}},
        };
    }

    const auto orphanA = cacheDirA / "0123456789abcdef.sbt.tmp";
    const auto keepA = cacheDirA / "0123456789abcdef.sbt";
    {
        std::ofstream f1(orphanA, std::ios::binary);
        f1 << "partial";
        std::ofstream f2(keepA, std::ios::binary);
        f2 << "valid";
    }

    // 1. Configure() with TextureCacheEnabled=true schedules preclean on the background
    //    worker right at startup before any encode job is queued.
    {
        AzaharTexturePackRuntime rt;
        rt.Configure({
            .LoadCustomTextures = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDirA,
            .TextureCacheMaxBytes = 64ULL << 20,
        });
        rt.WaitForPendingLoads();
        rt.WaitForPendingTexCacheEncodes();
        EXPECT_FALSE(std::filesystem::exists(orphanA));
        EXPECT_TRUE(std::filesystem::exists(keepA));
        EXPECT_EQ(rt.Snapshot().TexCacheEncoded, 0U);
        rt.Shutdown();
    }

    // 2. Starting with TextureCacheEnabled=false preserves cacheDirB until
    //    SetTextureCacheEnabled(true) schedules preclean eagerly.
    const auto orphanB = cacheDirB / "fedcba9876543210.sbt.tmp";
    {
        std::ofstream f(orphanB, std::ios::binary);
        f << "stale";
    }
    {
        AzaharTexturePackRuntime rt;
        rt.Configure({
            .LoadCustomTextures = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = false,
            .TextureCacheDirectory = cacheDirB,
            .TextureCacheMaxBytes = 64ULL << 20,
        });
        rt.WaitForPendingLoads();
        rt.WaitForPendingTexCacheEncodes();
        EXPECT_TRUE(std::filesystem::exists(orphanB));

        rt.SetTextureCacheEnabled(true);
        rt.WaitForPendingTexCacheEncodes();
        EXPECT_FALSE(std::filesystem::exists(orphanB));
        EXPECT_EQ(rt.Snapshot().TexCacheEncoded, 0U);
        rt.Shutdown();
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, DeferredTexCachePrecleanWaitsUntilBootPrepDone) {
    using namespace Sm3dl::Renderer;

    const auto packDir = Root / "deferred_preclean_pack";
    const auto cacheDir = Root / "deferred_preclean_cache";
    std::filesystem::create_directories(packDir);
    std::filesystem::create_directories(cacheDir);

    {
        std::ofstream packJson(packDir / "pack.json");
        packJson << nlohmann::json{
            {"name", "Deferred Preclean Pack"},
            {"options", {{"use_new_hash", true}, {"flip_png_files", true}}},
        };
    }

    const auto orphan = cacheDir / "0123456789abcdef.sbt.tmp";
    const auto keep = cacheDir / "0123456789abcdef.sbt";
    {
        std::ofstream f1(orphan, std::ios::binary);
        f1 << "partial";
        std::ofstream f2(keep, std::ios::binary);
        f2 << "valid";
    }

    AzaharTexturePackRuntime rt;
    rt.Configure({
        .LoadCustomTextures = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
        .TextureCacheEnabled = true,
        .TextureCacheDirectory = cacheDir,
        .TextureCacheMaxBytes = 64ULL << 20,
        .DeferTexCachePrecleanUntilBootDone = true,
    });
    rt.WaitForPendingLoads();
    rt.WaitForPendingTexCacheEncodes();
    EXPECT_TRUE(std::filesystem::exists(orphan));
    EXPECT_TRUE(std::filesystem::exists(keep));

    rt.NotifyBootPreparationDone();
    rt.WaitForPendingTexCacheEncodes();
    EXPECT_FALSE(std::filesystem::exists(orphan));
    EXPECT_TRUE(std::filesystem::exists(keep));

    // Safe to call NotifyBootPreparationDone() multiple times.
    rt.NotifyBootPreparationDone();
    rt.WaitForPendingTexCacheEncodes();
    rt.Shutdown();
}

TEST_F(Sm3dlAzaharTexturePackTest, OverlayCacheRaisedTransientBudgetSupportsLargeAndManySmallUiIcons) {
    using namespace Sm3dl::Renderer;

    EXPECT_EQ(kAzaharOverlayCacheMaxSingleBytes, 8ULL << 20);
    EXPECT_EQ(kAzaharOverlayCacheBudgetBytes, 64ULL << 20);

    const auto packDir = Root / "overlay_raised_budget_pack";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json",
                  R"({"name":"OverlayRaisedBudget","options":{"use_new_hash":true,"flip_png_files":true}})");

    const auto makeSolidRgba = [](uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
        std::vector<uint8_t> px(static_cast<size_t>(w) * h * 4U);
        for (size_t i = 0U; i < px.size(); i += 4U) {
            px[i + 0U] = r;
            px[i + 1U] = g;
            px[i + 2U] = b;
            px[i + 3U] = a;
        }
        return px;
    };

    // 1. Single 1024x1024 HD icon for a 64x64 native texture (~5.33 MiB with 3 mips):
    //    previously exceeded the 2 MiB single-entry cap; now caches cleanly under 8 MiB cap.
    std::vector<uint8_t> bigIconNative(64U * 64U * 4U, 0xA5U);
    const uint64_t bigIconHash = ComputeAzaharTextureHash({64U, 64U, 0U, 0U, bigIconNative, {}}, true);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, bigIconHash, 0U, 0U),
                          1024U, 1024U, makeSolidRgba(1024U, 1024U, 210U, 80U, 40U, 255U));

    // 2. 16 distinct 512x512 HD icons (~1.31 MiB each -> ~21 MiB total > old 16 MiB cap):
    //    ALL 16 plus the 1024x1024 icon (~26 MiB total) must stay hot until retired.
    constexpr size_t kIconCount = 16U;
    std::vector<std::vector<uint8_t>> iconNatives(kIconCount);
    std::vector<uint64_t> iconHashes(kIconCount);
    const auto hd512 = makeSolidRgba(512U, 512U, 60U, 170U, 220U, 255U);
    for (size_t i = 0U; i < kIconCount; ++i) {
        iconNatives[i].assign(64U * 64U * 4U, static_cast<uint8_t>(0x10U + i));
        iconHashes[i] = ComputeAzaharTextureHash({64U, 64U, 0U, 0U, iconNatives[i], {}}, true);
        WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, iconHashes[i], 0U, 0U),
                              512U, 512U, hd512);
    }

    AzaharTexturePackRuntime rt;
    rt.SetProactivePrewarmBudgetBytesForTest(0U);
    rt.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .CompactFormats = false,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    rt.WaitForPendingLoads();

    AzaharTextureRequest bigReq{64U, 64U, 0U, 0U, bigIconNative, {}};
    bigReq.UiTexture = true;
    bigReq.CacheForRenderer = true;
    const auto bigOverlay = rt.ResolveOverlayRgba8(bigReq);
    ASSERT_NE(bigOverlay, nullptr);
    EXPECT_EQ(bigOverlay->Width, 1024U);
    EXPECT_EQ(bigOverlay->Height, 1024U);

    for (size_t i = 0U; i < kIconCount; ++i) {
        AzaharTextureRequest req{64U, 64U, 0U, 0U, iconNatives[i], {}};
        req.UiTexture = true;
        req.CacheForRenderer = true;
        const auto rep = rt.ResolveOverlayRgba8(req);
        ASSERT_NE(rep, nullptr);
        EXPECT_EQ(rep->Width, 512U);
    }

    EXPECT_EQ(rt.Snapshot().LoadedTextures, kIconCount + 1U);

    // Every cached icon (including the 1024x1024 entry and the last 512x512 icon)
    // must hit ResolveOrQueue synchronously at SyncWaitMs=0 with zero pending loads.
    AzaharTextureRequest bigDrawReq{64U, 64U, 0U, 0U, bigIconNative, {}};
    bigDrawReq.UiTexture = true;
    bigDrawReq.SyncWaitMs = 0U;
    const auto bigHit = rt.ResolveOrQueue(bigDrawReq);
    EXPECT_EQ(bigHit.State, AzaharTextureResolveState::Ready);
    EXPECT_EQ(bigHit.Replacement, bigOverlay);
    rt.RetireReplacement(bigHit.NativeHash, bigHit.Replacement);

    for (size_t i = 0U; i < kIconCount; ++i) {
        AzaharTextureRequest drawReq{64U, 64U, 0U, 0U, iconNatives[i], {}};
        drawReq.UiTexture = true;
        drawReq.SyncWaitMs = 0U;
        const auto hit = rt.ResolveOrQueue(drawReq);
        EXPECT_EQ(hit.State, AzaharTextureResolveState::Ready);
        ASSERT_NE(hit.Replacement, nullptr);
        EXPECT_EQ(hit.NativeHash, iconHashes[i]);
        rt.RetireReplacement(hit.NativeHash, hit.Replacement);
    }

    EXPECT_EQ(rt.Snapshot().PendingLoads, 0U);
    EXPECT_EQ(rt.Snapshot().LoadedTextures, 0U);
}

TEST_F(Sm3dlAzaharTexturePackTest, SmallUiDemandLoadsJumpToUrgentFrontAndPromoteAheadOfWorldQueue) {
    using namespace Sm3dl::Renderer;

    const auto packDir = Root / "urgent_small_ui_pack";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json",
                  R"({"name":"UrgentSmallUi","options":{"use_new_hash":true,"flip_png_files":true}})");

    const std::vector<uint8_t> hd32(32U * 32U * 4U, 0xCCU);
    constexpr size_t kWorldCount = 8U;
    std::vector<std::vector<uint8_t>> worldNatives(kWorldCount);
    std::vector<uint64_t> worldHashes(kWorldCount);
    for (size_t i = 0U; i < kWorldCount; ++i) {
        worldNatives[i].assign(16U * 16U * 4U, static_cast<uint8_t>(0x30U + i));
        worldHashes[i] = AzaharCityHash64(worldNatives[i]);
        WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, worldHashes[i], 0U, 0U),
                              32U, 32U, hd32);
    }

    const std::vector<uint8_t> uiIconNative(64U * 64U * 4U, 0xE1U);
    const uint64_t uiIconHash = AzaharCityHash64(uiIconNative);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(64U, 64U, uiIconHash, 0U, 0U),
                          128U, 128U, std::vector<uint8_t>(128U * 128U * 4U, 0xEEU));

    AzaharTexturePackRuntime rt;
    rt.SetProactivePrewarmBudgetBytesForTest(0U);
    rt.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .CompactFormats = false,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
    });
    rt.WaitForPendingLoads();

    for (size_t i = 0U; i < kWorldCount; ++i) {
        (void)rt.ResolveOrQueue({
            .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
            .NativeBytes = worldNatives[i], .PrioritizeFront = (i >= 4U), .UiTexture = false, .SyncWaitMs = 0U,
        });
    }
    // Small 64x64 UI icon arrives even with PrioritizeFront=false and must jump to urgent front.
    (void)rt.ResolveOrQueue({
        .Width = 64U, .Height = 64U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = uiIconNative, .PrioritizeFront = false, .UiTexture = true, .SyncWaitMs = 0U,
    });
    // Promoting an already-queued normal entry as a small UI texture upgrades it cleanly.
    (void)rt.ResolveOrQueue({
        .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = worldNatives[0], .PrioritizeFront = false, .UiTexture = true, .SyncWaitMs = 0U,
    });
    rt.WaitForPendingLoads();

    const auto uiRes = rt.PollQueued(uiIconHash);
    ASSERT_EQ(uiRes.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(uiRes.Replacement, nullptr);
    EXPECT_TRUE(uiRes.Replacement->UiTexture);
    EXPECT_EQ(uiRes.Replacement->Format, AzaharTexturePixelFormat::Rgba8);
    EXPECT_EQ(uiRes.Replacement->MipLevelCount(), 3U);

    const auto promotedRes = rt.PollQueued(worldHashes[0]);
    ASSERT_EQ(promotedRes.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(promotedRes.Replacement, nullptr);
    EXPECT_TRUE(promotedRes.Replacement->UiTexture);
    EXPECT_EQ(rt.PendingLoadsCount(), 0U);
}

TEST_F(Sm3dlAzaharTexturePackTest, GameplayLearnedUiPrewarmPersistsImmediatelyAndPrewarmsNonBlockingOnFlatPack) {
    using namespace Sm3dl::Renderer;

    // Flat pack (zero UI/HUD/icon subfolders): proactive path matching sees 0 files.
    const auto packDir = Root / "flat_gameplay_ui_prewarm_pack";
    const auto manifestPath = Root / "flat_gameplay_ui_prewarm.txt";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json",
                  R"({"name":"FlatGameplayUiPack","options":{"use_new_hash":true,"flip_png_files":true}})");

    const auto makeTex = [&](uint8_t fill) {
        std::vector<uint8_t> native(32U * 32U * 4U, fill);
        const uint64_t hash = AzaharCityHash64(native);
        WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(32U, 32U, hash, 0U, 0U),
                              64U, 64U, std::vector<uint8_t>(64U * 64U * 4U, fill));
        return std::pair<std::vector<uint8_t>, uint64_t>{std::move(native), hash};
    };

    const auto [titleUiNative, titleUiHash] = makeTex(0x21U);
    const auto [hudIcon1Native, hudIcon1Hash] = makeTex(0x42U);
    const auto [hudIcon2Native, hudIcon2Hash] = makeTex(0x63U);
    const auto [worldNative, worldHash] = makeTex(0x84U);

    const auto readManifestLineFor = [&](uint64_t hash) -> std::string {
        std::ostringstream wantHex;
        wantHex << std::hex << std::nouppercase << std::setw(16) << std::setfill('0') << hash;
        std::ifstream in(manifestPath);
        std::string line;
        while (std::getline(in, line)) {
            if (line.find(wantHex.str()) != std::string::npos) {
                return line;
            }
        }
        return {};
    };

    // Session 1: observe title UI during boot menu (PreferSyncUiPackDecode=true),
    // then transition into gameplay (PreferSyncUiPackDecode=false) and observe two
    // newly equipped HUD icons + one world texture. Both HUD icons must persist to
    // pack_boot_prewarm.txt immediately as ui=2 WITHOUT requiring Shutdown().
    {
        AzaharTexturePackRuntime rt1;
        rt1.SetProactivePrewarmBudgetBytesForTest(0U);
        rt1.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = false,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .PrewarmCachePath = manifestPath,
        });
        rt1.WaitForPendingLoads();

        rt1.SetPreferSyncUiPackDecode(true);
        ASSERT_NE(rt1.ResolveAndMaybeDump({
                      .Width = 32U, .Height = 32U, .NativeFormat = 0U, .MipLevel = 0U,
                      .NativeBytes = titleUiNative, .UiTexture = true,
                  }),
                  nullptr);

        // Enter gameplay -> flushes titleUiHash as ui=1.
        rt1.SetPreferSyncUiPackDecode(false);
        rt1.WaitForPendingLoads();

        // Mid-gameplay: observe 2 new HUD icons + 1 world texture + re-observe titleUiHash.
        ASSERT_NE(rt1.ResolveAndMaybeDump({
                      .Width = 32U, .Height = 32U, .NativeFormat = 0U, .MipLevel = 0U,
                      .NativeBytes = hudIcon1Native, .UiTexture = true,
                  }),
                  nullptr);
        ASSERT_NE(rt1.ResolveAndMaybeDump({
                      .Width = 32U, .Height = 32U, .NativeFormat = 0U, .MipLevel = 0U,
                      .NativeBytes = hudIcon2Native, .UiTexture = true,
                  }),
                  nullptr);
        ASSERT_NE(rt1.ResolveAndMaybeDump({
                      .Width = 32U, .Height = 32U, .NativeFormat = 0U, .MipLevel = 0U,
                      .NativeBytes = worldNative, .UiTexture = false,
                  }),
                  nullptr);
        // Re-observing titleUiHash during gameplay must NEVER demote it from ui=1 to ui=2.
        ASSERT_NE(rt1.ResolveAndMaybeDump({
                      .Width = 32U, .Height = 32U, .NativeFormat = 0U, .MipLevel = 0U,
                      .NativeBytes = titleUiNative, .UiTexture = true,
                  }),
                  nullptr);
        rt1.WaitForPendingLoads();

        // Wait briefly for the async worker manifest write BEFORE Shutdown() (simulates HOME->Close safety).
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < deadline) {
            if (!readManifestLineFor(hudIcon2Hash).empty()) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }

        const std::string titleLine = readManifestLineFor(titleUiHash);
        const std::string hud1Line = readManifestLineFor(hudIcon1Hash);
        const std::string hud2Line = readManifestLineFor(hudIcon2Hash);
        const std::string worldLine = readManifestLineFor(worldHash);
        EXPECT_TRUE(titleLine.ends_with(" 1") || titleLine.ends_with(" 1\r")) << titleLine;
        EXPECT_TRUE(hud1Line.ends_with(" 2") || hud1Line.ends_with(" 2\r")) << hud1Line;
        EXPECT_TRUE(hud2Line.ends_with(" 2") || hud2Line.ends_with(" 2\r")) << hud2Line;
        EXPECT_TRUE(worldLine.empty());
        rt1.Shutdown();
    }

    // Session 2: fresh runtime on the same flat pack must block ONLY on titleUiHash
    // (total == 1, NOT 3!), while predecoding both learned gameplay HUD icons quietly
    // in Tier-0 proactive background prewarm so first live bind resolves Ready in 0 ms.
    {
        AzaharTexturePackRuntime rt2;
        rt2.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = false,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .PrewarmCachePath = manifestPath,
        });
        rt2.WaitForPendingLoads();
        uint32_t done = 0U;
        uint32_t total = 0U;
        EXPECT_FALSE(rt2.BootPrewarmProgress(done, total));
        EXPECT_EQ(total, 1U);
        EXPECT_EQ(done, 1U);

        rt2.WaitForProactivePrewarm();
        EXPECT_EQ(rt2.ProactivePrewarmLoadedCount(), 2U);
        EXPECT_TRUE(rt2.IsBootPrewarmHash(titleUiHash));
        EXPECT_TRUE(rt2.IsBootPrewarmHash(hudIcon1Hash));
        EXPECT_TRUE(rt2.IsBootPrewarmHash(hudIcon2Hash));

        const auto hit1 = rt2.ResolveOrQueue({
            .Width = 32U, .Height = 32U, .NativeFormat = 0U, .MipLevel = 0U,
            .NativeBytes = hudIcon1Native, .UiTexture = true, .SyncWaitMs = 0U,
        });
        const auto hit2 = rt2.ResolveOrQueue({
            .Width = 32U, .Height = 32U, .NativeFormat = 0U, .MipLevel = 0U,
            .NativeBytes = hudIcon2Native, .UiTexture = true, .SyncWaitMs = 0U,
        });
        ASSERT_EQ(hit1.State, AzaharTextureResolveState::Ready);
        ASSERT_NE(hit1.Replacement, nullptr);
        EXPECT_TRUE(hit1.Replacement->UiTexture);
        EXPECT_EQ(hit1.Replacement->Format, AzaharTexturePixelFormat::Rgba8);
        ASSERT_EQ(hit2.State, AzaharTextureResolveState::Ready);
        ASSERT_NE(hit2.Replacement, nullptr);
        EXPECT_TRUE(hit2.Replacement->UiTexture);
        EXPECT_EQ(hit2.Replacement->Format, AzaharTexturePixelFormat::Rgba8);
        EXPECT_EQ(rt2.PendingLoadsCount(), 0U);

        rt2.Shutdown();
        const std::string titleAfter = readManifestLineFor(titleUiHash);
        const std::string hud1After = readManifestLineFor(hudIcon1Hash);
        EXPECT_TRUE(titleAfter.ends_with(" 1") || titleAfter.ends_with(" 1\r")) << titleAfter;
        EXPECT_TRUE(hud1After.ends_with(" 2") || hud1After.ends_with(" 2\r")) << hud1After;
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, ThreeTierQueueWorldFirstBackgroundPromotionAndClear) {
    using namespace Sm3dl::Renderer;
    AzaharTwoTierPriorityQueue<int> q;
    q.PushBackground(100);
    q.PushBackground(101);
    q.PushBackground(102);
    q.PushPriority(10);
    q.PushPriority(11);
    q.PushNormal(20);
    q.PushNormal(21);

    EXPECT_EQ(q.PrioritySize(), 2U);
    EXPECT_EQ(q.NormalSize(), 2U);
    EXPECT_EQ(q.BackgroundSize(), 3U);
    EXPECT_EQ(q.Size(), 7U);
    EXPECT_FALSE(q.ForegroundEmpty());

    // Promote a background item to normal demand tier.
    EXPECT_TRUE(q.PromoteToNormal([](int v) noexcept { return v == 101; }));
    EXPECT_EQ(q.NormalSize(), 3U);
    EXPECT_EQ(q.BackgroundSize(), 2U);

    // PopWorldFirst drains mNormal (20, 21, 101) ahead of mPriority (10, 11).
    int out = 0;
    EXPECT_TRUE(q.PopWorldFirst(out));
    EXPECT_EQ(out, 20);
    EXPECT_TRUE(q.PopForegroundWorldFirst(out));
    EXPECT_EQ(out, 21);
    EXPECT_TRUE(q.PopForegroundWorldFirst(out));
    EXPECT_EQ(out, 101);
    // Once mNormal is empty, PopForegroundWorldFirst helps drain mPriority.
    EXPECT_TRUE(q.PopForegroundWorldFirst(out));
    EXPECT_EQ(out, 10);
    EXPECT_TRUE(q.PopForegroundWorldFirst(out));
    EXPECT_EQ(out, 11);
    // Foreground is now empty: PopForeground* must NOT pop mBackground.
    EXPECT_TRUE(q.ForegroundEmpty());
    EXPECT_FALSE(q.PopForeground(out));
    EXPECT_FALSE(q.PopForegroundWorldFirst(out));

    // ClearBackground drops remaining background items and invokes callback.
    std::vector<int> dropped;
    q.ClearBackground([&](int& v) { dropped.push_back(v); });
    const std::vector<int> expectedDropped{100, 102};
    EXPECT_EQ(dropped, expectedDropped);
    EXPECT_TRUE(q.Empty());
}

TEST_F(Sm3dlAzaharTexturePackTest, WarmSbtBc7CacheHitRecoversOpaqueAlpha) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "warm_bc7_opaque_pack";
    const auto cacheDir = Root / "warm_bc7_opaque_cache";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json", R"({"options":{"use_new_hash":true,"flip_png_files":true}})");

    const std::vector<uint8_t> nativeOpaque(16U * 16U * 4U, 0x51U);
    const std::vector<uint8_t> nativeCutout(16U * 16U * 4U, 0x52U);
    const uint64_t hashOpaque = AzaharCityHash64(nativeOpaque);
    const uint64_t hashCutout = AzaharCityHash64(nativeCutout);

    // Solid even-channel opaque PNG exercises BC7 Mode 6 constant block (a0=255, a1=254, idx=7).
    std::vector<uint8_t> hdOpaque(256U * 256U * 4U);
    for (size_t i = 0U; i < 256U * 256U; ++i) {
        hdOpaque[i * 4U + 0U] = 132U;
        hdOpaque[i * 4U + 1U] = 200U;
        hdOpaque[i * 4U + 2U] = 44U;
        hdOpaque[i * 4U + 3U] = 255U;
    }
    std::vector<uint8_t> hdCutout = hdOpaque;
    hdCutout[3U] = 0U;

    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashOpaque, 0U, 0U), 256U, 256U, hdOpaque);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashCutout, 0U, 0U), 256U, 256U, hdCutout);

    // Cold session encodes both to .sbt BC7.
    {
        AzaharTexturePackRuntime rt1;
        rt1.SetProactivePrewarmBudgetBytesForTest(0U);
        rt1.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 64ULL << 20,
        });
        rt1.WaitForPendingLoads();
        const auto coldOpaque = rt1.ResolveAndMaybeDump({16U, 16U, 0U, 0U, nativeOpaque, {}});
        const auto coldCutout = rt1.ResolveAndMaybeDump({16U, 16U, 0U, 0U, nativeCutout, {}});
        ASSERT_NE(coldOpaque, nullptr);
        ASSERT_NE(coldCutout, nullptr);
        EXPECT_TRUE(coldOpaque->OpaqueAlpha);
        EXPECT_FALSE(coldCutout->OpaqueAlpha);
        rt1.WaitForPendingTexCacheEncodes();
        EXPECT_EQ(rt1.Snapshot().TexCacheEncoded, 2U);
    }

    // Warm session loads from .sbt BC7 and must recover exact OpaqueAlpha parity.
    {
        AzaharTexturePackRuntime rt2;
        rt2.SetProactivePrewarmBudgetBytesForTest(0U);
        rt2.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 64ULL << 20,
        });
        rt2.WaitForPendingLoads();
        const auto warmOpaque = rt2.ResolveAndMaybeDump({16U, 16U, 0U, 0U, nativeOpaque, {}});
        const auto warmCutout = rt2.ResolveAndMaybeDump({16U, 16U, 0U, 0U, nativeCutout, {}});
        ASSERT_NE(warmOpaque, nullptr);
        ASSERT_NE(warmCutout, nullptr);
        EXPECT_EQ(warmOpaque->Format, AzaharTexturePixelFormat::Bc7Rgba);
        EXPECT_TRUE(warmOpaque->OpaqueAlpha);
        EXPECT_EQ(warmCutout->Format, AzaharTexturePixelFormat::Bc7Rgba);
        EXPECT_FALSE(warmCutout->OpaqueAlpha);
        EXPECT_EQ(rt2.Snapshot().TexCacheHits, 2U);
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, IdleTexCacheConverterEncodesUncachedWorldTexturesAndSkipsUi) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "idle_convert_pack";
    const auto cacheDir = Root / "idle_convert_cache";
    std::filesystem::create_directories(packDir / "ui");
    WriteTextFile(packDir / "pack.json", R"({"options":{"use_new_hash":true,"flip_png_files":true}})");

    const std::vector<uint8_t> nativeWorldA(16U * 16U * 4U, 0x61U);
    const std::vector<uint8_t> nativeWorldB(16U * 16U * 4U, 0x62U);
    const std::vector<uint8_t> nativeUi(16U * 16U * 4U, 0x63U);
    const uint64_t hashWorldA = AzaharCityHash64(nativeWorldA);
    const uint64_t hashWorldB = AzaharCityHash64(nativeWorldB);
    const uint64_t hashUi = AzaharCityHash64(nativeUi);

    std::vector<uint8_t> hdRgba(256U * 256U * 4U, 0xAAU);
    for (size_t i = 0U; i < 256U * 256U; ++i) {
        hdRgba[i * 4U + 0U] = static_cast<uint8_t>((i * 7U) & 0xFFU);
        hdRgba[i * 4U + 3U] = 255U;
    }
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashWorldA, 0U, 0U), 256U, 256U, hdRgba);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashWorldB, 0U, 0U), 256U, 256U, hdRgba);
    WriteAzaharTexturePng(packDir / "ui" / MakeAzaharTextureFilename(16U, 16U, hashUi, 0U, 0U), 256U, 256U, hdRgba);

    // Session 1: idle converter must encode both world textures without live draws, and skip ui/.
    {
        AzaharTexturePackRuntime rt1;
        rt1.SetProactivePrewarmBudgetBytesForTest(0U);
        rt1.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheIdleConvert = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 64ULL << 20,
        });
        rt1.WaitForPendingLoads();
        rt1.WaitForPendingTexCacheEncodes();
        EXPECT_EQ(rt1.Snapshot().TexCacheEncoded, 2U);
    }

    // Session 2: fresh headers on disk must be skipped with 0 re-encodes, and live binds hit BC7.
    {
        AzaharTexturePackRuntime rt2;
        rt2.SetProactivePrewarmBudgetBytesForTest(0U);
        rt2.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheIdleConvert = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 64ULL << 20,
        });
        rt2.WaitForPendingLoads();
        rt2.WaitForPendingTexCacheEncodes();
        EXPECT_EQ(rt2.Snapshot().TexCacheEncoded, 0U);
        const auto hitA = rt2.ResolveAndMaybeDump({16U, 16U, 0U, 0U, nativeWorldA, {}});
        ASSERT_NE(hitA, nullptr);
        EXPECT_EQ(hitA->Format, AzaharTexturePixelFormat::Bc7Rgba);
        EXPECT_TRUE(hitA->OpaqueAlpha);
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, BackgroundPrewarmByteBudgetAndTraceCallback) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "bg_budget_pack";
    const auto manifestPath = Root / "bg_budget_prewarm.txt";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json", R"({"options":{"use_new_hash":true,"flip_png_files":true}})");

    std::vector<uint8_t> hdRgba(128U * 128U * 4U, 0x88U);
    for (size_t i = 0U; i < 128U * 128U; ++i) {
        hdRgba[i * 4U + 0U] = static_cast<uint8_t>(i & 0xFFU);
        hdRgba[i * 4U + 3U] = 255U;
    }
    std::vector<uint64_t> hashes;
    std::ostringstream mf;
    mf << "v1\n";
    for (uint32_t i = 0U; i < 4U; ++i) {
        std::vector<uint8_t> nat(16U * 16U * 4U, static_cast<uint8_t>(0x70U + i));
        const uint64_t h = AzaharCityHash64(nat);
        hashes.push_back(h);
        WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, h, 0U, 0U), 128U, 128U, hdRgba);
        mf << std::hex << std::nouppercase << std::setw(16) << std::setfill('0') << h
           << " 1 16 16 0 0\n";
    }
    WriteTextFile(manifestPath, mf.str());

    static std::mutex traceMutex;
    static std::vector<std::string> traceLines;
    {
        std::scoped_lock lk(traceMutex);
        traceLines.clear();
    }

    AzaharTexturePackRuntime rt;
    rt.SetProactivePrewarmBudgetBytesForTest(0U);
    // Allow at most 1 non-blocking 128x128 RGBA8 texture (~64 KiB) in background prewarm cache.
    rt.SetBackgroundPrewarmBudgetBytesForTest(80ULL * 1024ULL);
    rt.SetTraceCallback([](const char* line) {
        std::scoped_lock lk(traceMutex);
        traceLines.emplace_back(line != nullptr ? line : "");
    });
    rt.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = false,
        .CompactFormats = false,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
        .PrewarmCachePath = manifestPath,
    });
    rt.WaitForPendingLoads();
    EXPECT_LE(rt.BackgroundPrewarmResidentBytes(), 80ULL * 1024ULL);
    EXPECT_LE(rt.LoadedTexturesCount(), 1U);
    EXPECT_EQ(rt.PendingLoadsCount(), 0U);
    EXPECT_EQ(rt.PendingDemandLoadsCount(), 0U);

    rt.Shutdown();
    rt.SetTraceCallback(nullptr);

    bool sawLoadTrace = false;
    bool sawShutdownTrace = false;
    {
        std::scoped_lock lk(traceMutex);
        for (const auto& s : traceLines) {
            if (s.find("texpack-load:") != std::string::npos &&
                s.find("tier=bg") != std::string::npos) {
                sawLoadTrace = true;
            }
            if (s.find("texpack-shutdown:") != std::string::npos &&
                s.find("bg=") != std::string::npos) {
                sawShutdownTrace = true;
            }
        }
    }
    EXPECT_TRUE(sawLoadTrace);
    EXPECT_TRUE(sawShutdownTrace);
}

TEST_F(Sm3dlAzaharTexturePackTest, UiRgba8SbtCacheRoundTripAndWorldIsolation) {
    using namespace Sm3dl::Renderer;
    const auto packDir = Root / "ui_sbt_pack";
    const auto cacheDir = Root / "ui_sbt_cache";
    std::filesystem::create_directories(packDir / "ui");
    WriteTextFile(packDir / "pack.json", R"({"options":{"use_new_hash":true,"flip_png_files":true}})");

    std::vector<uint8_t> natAlpha(128U * 128U * 4U, 0x21U);
    std::vector<uint8_t> natOpaque(128U * 128U * 4U, 0x42U);
    std::vector<uint8_t> natGiant(512U * 512U * 4U, 0x63U);
    const uint64_t hashAlpha = AzaharCityHash64(natAlpha);
    const uint64_t hashOpaque = AzaharCityHash64(natOpaque);
    const uint64_t hashGiant = AzaharCityHash64(natGiant);

    // 512x512 semi-transparent colorful UI atlas (<= 8 MiB -> builds 3 alpha-weighted UI mip levels).
    std::vector<uint8_t> uiAlphaRgba(512U * 512U * 4U, 0U);
    for (uint32_t y = 0U; y < 512U; ++y) {
        for (uint32_t x = 0U; x < 512U; ++x) {
            const size_t o = (static_cast<size_t>(y) * 512U + x) * 4U;
            const bool inside = (x >= 40U && x < 472U && y >= 40U && y < 472U);
            uiAlphaRgba[o + 0U] = static_cast<uint8_t>((x * 3U + y) & 0xFFU);
            uiAlphaRgba[o + 1U] = static_cast<uint8_t>((y * 5U + 17U) & 0xFFU);
            uiAlphaRgba[o + 2U] = static_cast<uint8_t>(((x ^ y) * 7U) & 0xFFU);
            uiAlphaRgba[o + 3U] = inside ? static_cast<uint8_t>((x + y) % 16U == 0U ? 160U : 255U) : 0U;
        }
    }
    // 512x512 fully opaque colorful UI sheet (also bound as a world texture to test UI/world isolation).
    std::vector<uint8_t> uiOpaqueRgba(512U * 512U * 4U, 255U);
    for (uint32_t y = 0U; y < 512U; ++y) {
        for (uint32_t x = 0U; x < 512U; ++x) {
            const size_t o = (static_cast<size_t>(y) * 512U + x) * 4U;
            uiOpaqueRgba[o + 0U] = static_cast<uint8_t>((x * 5U + 11U) & 0xFFU);
            uiOpaqueRgba[o + 1U] = static_cast<uint8_t>((y * 3U + 37U) & 0xFFU);
            uiOpaqueRgba[o + 2U] = static_cast<uint8_t>(((x + y) * 11U) & 0xFFU);
            uiOpaqueRgba[o + 3U] = 255U;
        }
    }
    // 2048x2048 (> 8 MiB base) colorful UI sheet: caches lossless base RGBA8 only, no extra mips.
    std::vector<uint8_t> uiGiantRgba(2048U * 2048U * 4U, 0U);
    for (uint32_t y = 0U; y < 2048U; ++y) {
        for (uint32_t x = 0U; x < 2048U; ++x) {
            const size_t o = (static_cast<size_t>(y) * 2048U + x) * 4U;
            const bool inside = (x >= 128U && x < 1920U && y >= 128U && y < 1920U);
            uiGiantRgba[o + 0U] = static_cast<uint8_t>((x >> 3U) & 0xFFU);
            uiGiantRgba[o + 1U] = static_cast<uint8_t>((y >> 3U) & 0xFFU);
            uiGiantRgba[o + 2U] = static_cast<uint8_t>(((x ^ y) >> 3U) & 0xFFU);
            uiGiantRgba[o + 3U] = inside ? 255U : 0U;
        }
    }

    WriteAzaharTexturePng(packDir / "ui" / MakeAzaharTextureFilename(128U, 128U, hashAlpha, 0U, 0U),
                          512U, 512U, uiAlphaRgba);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(128U, 128U, hashOpaque, 0U, 0U),
                          512U, 512U, uiOpaqueRgba);
    WriteAzaharTexturePng(packDir / "ui" / MakeAzaharTextureFilename(512U, 512U, hashGiant, 0U, 0U),
                          2048U, 2048U, uiGiantRgba);

    std::vector<uint8_t> coldAlphaBase;
    std::vector<std::vector<uint8_t>> coldAlphaMips;
    std::vector<uint8_t> coldOpaqueBase;
    std::vector<std::vector<uint8_t>> coldOpaqueMips;
    std::vector<uint8_t> coldGiantBase;

    // Session 1: cold decode writes lossless RGBA8 .sbt for UI entries and BC7 .sbt for world entry.
    {
        AzaharTexturePackRuntime rt1;
        rt1.SetProactivePrewarmBudgetBytesForTest(0U);
        rt1.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 128ULL << 20,
        });
        const auto a1 = rt1.ResolveAndMaybeDump({
            .Width = 128U, .Height = 128U, .NativeFormat = 0U, .NativeBytes = natAlpha, .UiTexture = true,
        });
        ASSERT_NE(a1, nullptr);
        EXPECT_EQ(a1->Format, AzaharTexturePixelFormat::Rgba8);
        EXPECT_TRUE(a1->UiTexture);
        EXPECT_FALSE(a1->OpaqueAlpha);
        ASSERT_NE(a1->Rgba8, nullptr);
        ASSERT_NE(a1->ExtraMipsRgba8, nullptr);
        EXPECT_EQ(a1->ExtraMipsRgba8->size(), 2U); // Mip0..2 (3 levels total)
        coldAlphaBase = *a1->Rgba8;
        coldAlphaMips = *a1->ExtraMipsRgba8;

        const auto o1 = rt1.ResolveAndMaybeDump({
            .Width = 128U, .Height = 128U, .NativeFormat = 0U, .NativeBytes = natOpaque, .UiTexture = true,
        });
        ASSERT_NE(o1, nullptr);
        EXPECT_EQ(o1->Format, AzaharTexturePixelFormat::Rgba8);
        EXPECT_TRUE(o1->UiTexture);
        EXPECT_TRUE(o1->OpaqueAlpha);
        ASSERT_NE(o1->Rgba8, nullptr);
        ASSERT_NE(o1->ExtraMipsRgba8, nullptr);
        coldOpaqueBase = *o1->Rgba8;
        coldOpaqueMips = *o1->ExtraMipsRgba8;

        const auto g1 = rt1.ResolveAndMaybeDump({
            .Width = 512U, .Height = 512U, .NativeFormat = 0U, .NativeBytes = natGiant, .UiTexture = true,
        });
        ASSERT_NE(g1, nullptr);
        EXPECT_EQ(g1->Format, AzaharTexturePixelFormat::Rgba8);
        EXPECT_TRUE(g1->UiTexture);
        EXPECT_EQ(g1->Width, 2048U);
        EXPECT_EQ(g1->Height, 2048U);
        EXPECT_FALSE(g1->OpaqueAlpha);
        ASSERT_NE(g1->Rgba8, nullptr);
        EXPECT_EQ(g1->ExtraMipsRgba8, nullptr); // 16 MiB > 8 MiB UI mip cap
        coldGiantBase = *g1->Rgba8;

        rt1.WaitForPendingTexCacheEncodes();
        EXPECT_EQ(rt1.Snapshot().TexCacheEncoded, 3U);
    }

    // Bind the SAME opaque PNG as a world texture in a separate runtime: must NOT collide with UI .sbt!
    {
        AzaharTexturePackRuntime rtWorld;
        rtWorld.SetProactivePrewarmBudgetBytesForTest(0U);
        rtWorld.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 128ULL << 20,
        });
        const auto w1 = rtWorld.ResolveAndMaybeDump({
            .Width = 128U, .Height = 128U, .NativeFormat = 0U, .NativeBytes = natOpaque, .UiTexture = false,
        });
        ASSERT_NE(w1, nullptr);
        EXPECT_FALSE(w1->UiTexture);
        EXPECT_EQ(rtWorld.Snapshot().TexCacheHits, 0U);
        rtWorld.WaitForPendingTexCacheEncodes();
        EXPECT_EQ(rtWorld.Snapshot().TexCacheEncoded, 1U);
    }

    // Count .sbt files: must be 4 distinct files (3 UI RGBA8 + 1 World BC7).
    size_t sbtCount = 0U;
    for (const auto& entry : std::filesystem::directory_iterator(cacheDir)) {
        if (entry.path().extension() == ".sbt") {
            ++sbtCount;
        }
    }
    EXPECT_EQ(sbtCount, 4U);

    // Session 2: warm .sbt hits must be 100% bit-identical to cold PNG decode for UI, and BC7 for world!
    {
        AzaharTexturePackRuntime rt2;
        rt2.SetProactivePrewarmBudgetBytesForTest(0U);
        rt2.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 128ULL << 20,
        });
        const auto a2 = rt2.ResolveAndMaybeDump({
            .Width = 128U, .Height = 128U, .NativeFormat = 0U, .NativeBytes = natAlpha, .UiTexture = true,
        });
        ASSERT_NE(a2, nullptr);
        EXPECT_EQ(a2->Format, AzaharTexturePixelFormat::Rgba8);
        EXPECT_TRUE(a2->UiTexture);
        EXPECT_FALSE(a2->OpaqueAlpha);
        ASSERT_NE(a2->Rgba8, nullptr);
        ASSERT_NE(a2->ExtraMipsRgba8, nullptr);
        EXPECT_EQ(*a2->Rgba8, coldAlphaBase);
        EXPECT_EQ(*a2->ExtraMipsRgba8, coldAlphaMips);

        const auto o2 = rt2.ResolveAndMaybeDump({
            .Width = 128U, .Height = 128U, .NativeFormat = 0U, .NativeBytes = natOpaque, .UiTexture = true,
        });
        ASSERT_NE(o2, nullptr);
        EXPECT_EQ(o2->Format, AzaharTexturePixelFormat::Rgba8);
        EXPECT_TRUE(o2->UiTexture);
        EXPECT_TRUE(o2->OpaqueAlpha);
        ASSERT_NE(o2->Rgba8, nullptr);
        ASSERT_NE(o2->ExtraMipsRgba8, nullptr);
        EXPECT_EQ(*o2->Rgba8, coldOpaqueBase);
        EXPECT_EQ(*o2->ExtraMipsRgba8, coldOpaqueMips);

        const auto g2 = rt2.ResolveAndMaybeDump({
            .Width = 512U, .Height = 512U, .NativeFormat = 0U, .NativeBytes = natGiant, .UiTexture = true,
        });
        ASSERT_NE(g2, nullptr);
        EXPECT_EQ(g2->Format, AzaharTexturePixelFormat::Rgba8);
        EXPECT_TRUE(g2->UiTexture);
        EXPECT_FALSE(g2->OpaqueAlpha);
        ASSERT_NE(g2->Rgba8, nullptr);
        EXPECT_EQ(g2->ExtraMipsRgba8, nullptr);
        EXPECT_EQ(*g2->Rgba8, coldGiantBase);

        rt2.WaitForPendingTexCacheEncodes();
        EXPECT_EQ(rt2.Snapshot().TexCacheHits, 3U);
        EXPECT_EQ(rt2.Snapshot().TexCacheEncoded, 0U);
    }
    {
        AzaharTexturePackRuntime rtWorld2;
        rtWorld2.SetProactivePrewarmBudgetBytesForTest(0U);
        rtWorld2.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 128ULL << 20,
        });
        const auto w2 = rtWorld2.ResolveAndMaybeDump({
            .Width = 128U, .Height = 128U, .NativeFormat = 0U, .NativeBytes = natOpaque, .UiTexture = false,
        });
        ASSERT_NE(w2, nullptr);
        EXPECT_EQ(w2->Format, AzaharTexturePixelFormat::Bc7Rgba);
        EXPECT_FALSE(w2->UiTexture);
        EXPECT_TRUE(w2->OpaqueAlpha);
        EXPECT_EQ(rtWorld2.Snapshot().TexCacheHits, 1U);
    }
}

TEST(Sm3dlAzaharTexturePack, BleedTransparentRgba8FrontierMatchesReference) {
    using Sm3dl::Renderer::BleedTransparentRgba8;
    auto referenceBleed = [](std::vector<uint8_t>& rgba8, uint32_t width, uint32_t height, uint32_t passes) {
        if (width == 0U || height == 0U || passes == 0U) return false;
        const size_t nPix = static_cast<size_t>(width) * height;
        bool anyT = false, anyV = false;
        for (size_t i = 0U; i < nPix; ++i) {
            if (rgba8[i * 4U + 3U] == 0U) anyT = true;
            else anyV = true;
        }
        if (!anyT || !anyV) return false;
        std::vector<uint8_t> st(nPix);
        for (size_t i = 0U; i < nPix; ++i) st[i] = rgba8[i * 4U + 3U] != 0U ? 255U : 0U;
        bool changed = false;
        const uint32_t clamped = std::min<uint32_t>(passes, 254U);
        for (uint32_t pass = 1U; pass <= clamped; ++pass) {
            bool passChanged = false;
            for (uint32_t y = 0U; y < height; ++y) {
                const uint32_t y0 = y > 0U ? y - 1U : 0U;
                const uint32_t y1 = std::min(y + 1U, height - 1U);
                for (uint32_t x = 0U; x < width; ++x) {
                    const size_t idx = static_cast<size_t>(y) * width + x;
                    if (st[idx] != 0U) continue;
                    const uint32_t x0 = x > 0U ? x - 1U : 0U;
                    const uint32_t x1 = std::min(x + 1U, width - 1U);
                    uint32_t sw = 0U, sr = 0U, sg = 0U, sb = 0U;
                    for (uint32_t ny = y0; ny <= y1; ++ny) {
                        for (uint32_t nx = x0; nx <= x1; ++nx) {
                            const size_t ni = static_cast<size_t>(ny) * width + nx;
                            const uint8_t s = st[ni];
                            if (s == 0U || s == pass) continue;
                            const uint32_t w = s == 255U ? rgba8[ni * 4U + 3U] : 1U;
                            sw += w;
                            sr += rgba8[ni * 4U + 0U] * w;
                            sg += rgba8[ni * 4U + 1U] * w;
                            sb += rgba8[ni * 4U + 2U] * w;
                        }
                    }
                    if (sw == 0U) continue;
                    rgba8[idx * 4U + 0U] = static_cast<uint8_t>((sr + (sw >> 1U)) / sw);
                    rgba8[idx * 4U + 1U] = static_cast<uint8_t>((sg + (sw >> 1U)) / sw);
                    rgba8[idx * 4U + 2U] = static_cast<uint8_t>((sb + (sw >> 1U)) / sw);
                    st[idx] = static_cast<uint8_t>(pass);
                    passChanged = true;
                }
            }
            if (!passChanged) break;
            changed = true;
        }
        return changed;
    };

    struct Case { uint32_t W, H, Passes, Seed, VisiblePct; };
    const Case cases[] = {
        {64U, 64U, 4U, 0x1111U, 10U},  // sparse UI atlas (visibleCount <= transparentCount)
        {64U, 64U, 8U, 0x2222U, 85U},  // dense mask (transparentCount < visibleCount)
        {37U, 29U, 6U, 0x3333U, 30U},  // non-POT mixed weights
        {1U, 17U, 5U, 0x4444U, 25U},   // vertical strip
        {19U, 1U, 5U, 0x5555U, 60U},   // horizontal strip
        {8U, 8U, 20U, 0x6666U, 5U},    // full flood fill
    };
    for (const auto& c : cases) {
        std::vector<uint8_t> img(static_cast<size_t>(c.W) * c.H * 4U, 0U);
        uint32_t rng = c.Seed;
        auto nextU8 = [&]() -> uint8_t {
            rng = rng * 1664525U + 1013904223U;
            return static_cast<uint8_t>(rng >> 24U);
        };
        for (size_t i = 0U; i < static_cast<size_t>(c.W) * c.H; ++i) {
            img[i * 4U + 0U] = nextU8();
            img[i * 4U + 1U] = nextU8();
            img[i * 4U + 2U] = nextU8();
            const bool vis = (static_cast<uint32_t>(nextU8()) * 100U / 256U) < c.VisiblePct;
            img[i * 4U + 3U] = vis ? static_cast<uint8_t>(1U + (nextU8() % 255U)) : 0U;
        }
        std::vector<uint8_t> ref = img;
        const bool gotChanged = BleedTransparentRgba8(img.data(), c.W, c.H, c.Passes);
        const bool refChanged = referenceBleed(ref, c.W, c.H, c.Passes);
        EXPECT_EQ(gotChanged, refChanged);
        EXPECT_EQ(img, ref);
    }
}

TEST(Sm3dlAzaharTexturePack, DownscaleHalfAlphaWeightedFastPathMatchesReference) {
    using Sm3dl::Renderer::DownscaleRg8HalfAlphaWeighted;
    using Sm3dl::Renderer::DownscaleRgba8HalfAlphaWeighted;
    auto refDownscale = [](const std::vector<uint8_t>& src, uint32_t srcW, uint32_t srcH, uint32_t ch) {
        const uint32_t dstW = std::max<uint32_t>(1U, srcW >> 1U);
        const uint32_t dstH = std::max<uint32_t>(1U, srcH >> 1U);
        std::vector<uint8_t> dst(static_cast<size_t>(dstW) * dstH * ch, 0U);
        const uint32_t ai = ch - 1U;
        for (uint32_t y = 0U; y < dstH; ++y) {
            const uint32_t sy0 = std::min(y * 2U, srcH - 1U);
            const uint32_t sy1 = std::min(y * 2U + 1U, srcH - 1U);
            for (uint32_t x = 0U; x < dstW; ++x) {
                const uint32_t sx0 = std::min(x * 2U, srcW - 1U);
                const uint32_t sx1 = std::min(x * 2U + 1U, srcW - 1U);
                const uint8_t* p00 = src.data() + (static_cast<size_t>(sy0) * srcW + sx0) * ch;
                const uint8_t* p10 = src.data() + (static_cast<size_t>(sy0) * srcW + sx1) * ch;
                const uint8_t* p01 = src.data() + (static_cast<size_t>(sy1) * srcW + sx0) * ch;
                const uint8_t* p11 = src.data() + (static_cast<size_t>(sy1) * srcW + sx1) * ch;
                uint8_t* out = dst.data() + (static_cast<size_t>(y) * dstW + x) * ch;
                const uint32_t a0 = p00[ai], a1 = p10[ai], a2 = p01[ai], a3 = p11[ai];
                const uint32_t sumA = a0 + a1 + a2 + a3;
                const bool uniform = a0 == a1 && a1 == a2 && a2 == a3;
                for (uint32_t c = 0U; c < ai; ++c) {
                    if (uniform || sumA == 0U) {
                        out[c] = static_cast<uint8_t>(
                            (static_cast<uint32_t>(p00[c]) + p10[c] + p01[c] + p11[c] + 2U) >> 2U);
                    } else {
                        const uint32_t w = p00[c] * a0 + p10[c] * a1 + p01[c] * a2 + p11[c] * a3;
                        out[c] = static_cast<uint8_t>((w + (sumA >> 1U)) / sumA);
                    }
                }
                out[ai] = static_cast<uint8_t>((sumA + 2U) >> 2U);
            }
        }
        return dst;
    };

    const std::pair<uint32_t, uint32_t> dims[] = {
        {64U, 32U}, {33U, 19U}, {17U, 1U}, {1U, 9U}, {26U, 22U},
    };
    uint32_t rng = 0xCAFEBABEU;
    auto nextU8 = [&]() -> uint8_t {
        rng = rng * 1664525U + 1013904223U;
        return static_cast<uint8_t>(rng >> 24U);
    };
    for (const auto [w, h] : dims) {
        for (int mode = 0; mode < 4; ++mode) {
            for (const uint32_t ch : {4U, 2U}) {
                std::vector<uint8_t> src(static_cast<size_t>(w) * h * ch);
                for (uint32_t y = 0U; y < h; ++y) {
                    for (uint32_t x = 0U; x < w; ++x) {
                        const size_t o = (static_cast<size_t>(y) * w + x) * ch;
                        for (uint32_t c = 0U; c + 1U < ch; ++c) src[o + c] = nextU8();
                        if (mode == 0) src[o + ch - 1U] = 255U;
                        else if (mode == 1) src[o + ch - 1U] = 0U;
                        else if (mode == 2) src[o + ch - 1U] = 73U;
                        else {
                            // Mix uniform-alpha tiles and edge-straddling random alpha.
                            if (((x / 4U) + (y / 4U)) % 3U == 0U) src[o + ch - 1U] = 255U;
                            else if (((x / 4U) + (y / 4U)) % 3U == 1U) src[o + ch - 1U] = 0U;
                            else src[o + ch - 1U] = nextU8();
                        }
                    }
                }
                const uint32_t dstW = std::max<uint32_t>(1U, w >> 1U);
                const uint32_t dstH = std::max<uint32_t>(1U, h >> 1U);
                std::vector<uint8_t> got(static_cast<size_t>(dstW) * dstH * ch, 0xCCU);
                if (ch == 4U) {
                    DownscaleRgba8HalfAlphaWeighted(src.data(), w, h, got.data());
                } else {
                    DownscaleRg8HalfAlphaWeighted(src.data(), w, h, got.data());
                }
                const std::vector<uint8_t> expected = refDownscale(src, w, h, ch);
                EXPECT_EQ(got, expected);
            }
        }
    }
}

TEST(Sm3dlAzaharTexturePack, RowBandedCustomUiMipGenMatchesFullImageBitExact) {
    using Fast::Deko3d::UiCustomMipStripPlan;
    using Sm3dl::Renderer::DownscaleRgba8HalfAlphaWeighted;

    uint32_t rng = 0x5A17C0DEU;
    const auto nextU8 = [&]() noexcept -> uint8_t {
        rng = rng * 1664525U + 1013904223U;
        return static_cast<uint8_t>(rng >> 24U);
    };

    const std::array<std::pair<uint32_t, uint32_t>, 4> sizes = {{
        {256U, 192U},
        {512U, 256U},
        {64U, 64U},
        {64U, 32U},
    }};
    for (const auto& [w, h] : sizes) {
        std::vector<uint8_t> mip0(static_cast<size_t>(w) * h * 4U);
        for (uint32_t y = 0U; y < h; ++y) {
            for (uint32_t x = 0U; x < w; ++x) {
                const size_t o = (static_cast<size_t>(y) * w + x) * 4U;
                mip0[o + 0U] = nextU8();
                mip0[o + 1U] = nextU8();
                mip0[o + 2U] = nextU8();
                const uint32_t tile = ((x / 4U) + (y / 4U)) % 4U;
                mip0[o + 3U] = (tile == 0U) ? 255U : ((tile == 1U) ? 0U : ((tile == 2U) ? 128U : nextU8()));
            }
        }

        const uint8_t mips = Fast::Deko3d::UiCustomTextureMipLevels(w, h);
        ASSERT_GT(mips, 1U);
        UiCustomMipStripPlan plan{};
        ASSERT_TRUE(plan.Init(w, h, mips));

        // Full-image reference mip chain.
        std::array<std::vector<uint8_t>, 2> refMips;
        for (uint8_t lvl = 1U; lvl < plan.Layout.MipLevels; ++lvl) {
            refMips[lvl - 1U].resize(plan.Layout.Bytes[lvl]);
            const uint8_t* prev = (lvl == 1U) ? mip0.data() : refMips[lvl - 2U].data();
            DownscaleRgba8HalfAlphaWeighted(prev, plan.Layout.Width[lvl - 1U], plan.Layout.Height[lvl - 1U],
                                            refMips[lvl - 1U].data());
        }

        // Row-banded incremental mip chain with small band budget (forces multiple bands per mip).
        std::array<std::vector<uint8_t>, 2> bandedMips;
        uint32_t bands = 0U;
        while (!plan.IsMipGenDone()) {
            uint8_t dstLvl = 1U;
            uint32_t dstY = 0U;
            uint32_t dstRows = 0U;
            uint32_t srcY = 0U;
            uint32_t srcRows = 0U;
            ASSERT_TRUE(plan.PeekNextMipGenBand(/*maxOutputPixels=*/256U, dstLvl, dstY, dstRows, srcY, srcRows));
            auto& dstVec = bandedMips[dstLvl - 1U];
            if (dstVec.size() < plan.Layout.Bytes[dstLvl]) {
                dstVec.resize(plan.Layout.Bytes[dstLvl], 0xAAU);
            }
            const uint8_t* srcBase = (dstLvl == 1U) ? mip0.data() : bandedMips[dstLvl - 2U].data();
            const uint32_t srcW = plan.Layout.Width[dstLvl - 1U];
            const uint32_t dstW = plan.Layout.Width[dstLvl];
            DownscaleRgba8HalfAlphaWeighted(srcBase + static_cast<size_t>(srcY) * srcW * 4U, srcW, srcRows,
                                            dstVec.data() + static_cast<size_t>(dstY) * dstW * 4U);
            plan.AdvanceMipGenBand(dstRows);
            ++bands;
        }
        EXPECT_GT(bands, 1U);
        for (uint8_t lvl = 1U; lvl < plan.Layout.MipLevels; ++lvl) {
            EXPECT_EQ(bandedMips[lvl - 1U], refMips[lvl - 1U]);
        }
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, ExtraLoadDirectoriesDiscoverCodePatchCompanionPacksAndInvalidateDiskCache) {
    using namespace Sm3dl::Renderer;

    const std::filesystem::path primaryRoot = Root / "textures";
    const std::filesystem::path patchTexRoot = Root / "game" / "patches" / "code_patch" / "textures";
    const std::filesystem::path mainPackDir = primaryRoot / "Main Pack";
    const std::filesystem::path hdHudPackDir = patchTexRoot / "HD HUD";
    const std::filesystem::path prewarmCache = Root / "shadercache" / "pack_boot_prewarm.txt";
    std::filesystem::create_directories(mainPackDir);
    std::filesystem::create_directories(hdHudPackDir);

    WriteTextFile(mainPackDir / "pack.json", R"({"name":"Main Pack","use_new_hash":true})");
    WriteTextFile(hdHudPackDir / "pack.json", R"({"name":"HD HUD","use_new_hash":true})");

    const std::array<uint8_t, 16> natMain{
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
        0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x01};
    const std::array<uint8_t, 16> natHud{
        0xA1, 0xB2, 0xC3, 0xD4, 0xE5, 0xF6, 0x07, 0x18,
        0x29, 0x3A, 0x4B, 0x5C, 0x6D, 0x7E, 0x8F, 0x90};
    const uint64_t hashMain = AzaharCityHash64(natMain);
    const uint64_t hashHud = AzaharCityHash64(natHud);

    const std::vector<uint8_t> redPx{255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255};
    const std::vector<uint8_t> bluePx{0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255};
    WriteAzaharTexturePng(mainPackDir / MakeAzaharTextureFilename(2U, 2U, hashMain, 0U, 0U), 2U, 2U, redPx);
    WriteAzaharTexturePng(hdHudPackDir / MakeAzaharTextureFilename(2U, 2U, hashHud, 0U, 0U), 2U, 2U, bluePx);

    // 1. Code patch OFF (no extra roots): only Main Pack is discovered; HD HUD is absent.
    {
        AzaharTexturePackRuntime rt;
        rt.Configure({
            .LoadCustomTextures = true,
            .UserDirectory = Root,
            .LoadDirectory = primaryRoot,
            .PrewarmCachePath = prewarmCache,
        });
        ASSERT_TRUE(rt.WaitForIndexReady(5000U));
        const auto packs = rt.DiscoveredPacks();
        ASSERT_EQ(packs.size(), 1U);
        EXPECT_EQ(packs[0].Id, "Main Pack");
        EXPECT_EQ(packs[0].DisplayName, "Main Pack");

        const auto hudRes = rt.ResolveAndMaybeDump({
            .Width = 2U, .Height = 2U, .NativeFormat = 0U, .NativeBytes = natHud, .UiTexture = true,
        });
        EXPECT_EQ(hudRes, nullptr);
    }

    // 2. Code patch ON (SetAdditionalLoadDirectories): disk cache from step 1 MUST NOT hide HD HUD!
    {
        AzaharTexturePackRuntime rt;
        rt.SetAdditionalLoadDirectories({patchTexRoot});
        rt.Configure({
            .LoadCustomTextures = true,
            .UserDirectory = Root,
            .LoadDirectory = primaryRoot,
            .PrewarmCachePath = prewarmCache,
        });
        ASSERT_TRUE(rt.WaitForIndexReady(5000U));
        const auto packs = rt.DiscoveredPacks();
        ASSERT_EQ(packs.size(), 2U);
        EXPECT_EQ(packs[0].Id, "HD HUD");
        EXPECT_EQ(packs[1].Id, "Main Pack");
        EXPECT_EQ(rt.Snapshot().DiskIndexCacheHits, 0U);

        const auto hudRes = rt.ResolveAndMaybeDump({
            .Width = 2U, .Height = 2U, .NativeFormat = 0U, .NativeBytes = natHud, .UiTexture = true,
        });
        ASSERT_NE(hudRes, nullptr);
        EXPECT_EQ(hudRes->Width, 2U);
    }

    // 3. Re-booting with the same extra root hits pack_index.v1.cache cleanly!
    {
        AzaharTexturePackRuntime rt;
        rt.Configure({
            .LoadCustomTextures = true,
            .UserDirectory = Root,
            .LoadDirectory = primaryRoot,
            .ExtraLoadDirectories = {patchTexRoot},
            .PrewarmCachePath = prewarmCache,
        });
        ASSERT_TRUE(rt.WaitForIndexReady(5000U));
        EXPECT_EQ(rt.DiscoveredPacks().size(), 2U);
        EXPECT_EQ(rt.Snapshot().DiskIndexCacheHits, 1U);
    }

    // 4. Clearing additional roots live removes HD HUD cleanly and invalidates the 2-root cache.
    {
        AzaharTexturePackRuntime rt;
        rt.SetAdditionalLoadDirectories({patchTexRoot});
        rt.Configure({
            .LoadCustomTextures = true,
            .UserDirectory = Root,
            .LoadDirectory = primaryRoot,
            .PrewarmCachePath = prewarmCache,
        });
        ASSERT_TRUE(rt.WaitForIndexReady(5000U));
        ASSERT_EQ(rt.DiscoveredPacks().size(), 2U);

        rt.SetAdditionalLoadDirectories({});
        ASSERT_TRUE(rt.WaitForIndexReady(5000U));
        const auto afterClear = rt.DiscoveredPacks();
        ASSERT_EQ(afterClear.size(), 1U);
        EXPECT_EQ(afterClear[0].Id, "Main Pack");
    }

    // 5. Missing primary textures/ root still discovers packs inside ExtraLoadDirectories!
    {
        const std::filesystem::path missingPrimary = Root / "does_not_exist_textures";
        AzaharTexturePackRuntime rt;
        rt.Configure({
            .LoadCustomTextures = true,
            .UserDirectory = Root,
            .LoadDirectory = missingPrimary,
            .ExtraLoadDirectories = {patchTexRoot},
        });
        ASSERT_TRUE(rt.WaitForIndexReady(5000U));
        const auto packs = rt.DiscoveredPacks();
        ASSERT_EQ(packs.size(), 1U);
        EXPECT_EQ(packs[0].Id, "HD HUD");
        EXPECT_EQ(packs[0].DisplayName, "HD HUD");
    }
}

TEST_F(Sm3dlAzaharTexturePackTest, DeferredNativeAlphaRgbRepairPreservesActiveColorTransform) {
    using namespace Sm3dl::Renderer;

    static uint64_t gRev = 1U;
    static uint64_t gTargetHashA = 0U;
    static uint64_t gTargetHashB = 0U;
    struct RestoreGuard {
        ~RestoreGuard() { SetTextureColorTransformHooks({}); }
    } restore;

    // Build two distinct 16x16 PICA RGBA8 (format 0) native material-mask
    // textures (Morton-tiled 8x8 blocks stored as ABGR little-endian):
    //   y in [0, 4)  : A=0,   RGB=(40, 180, 40) visible green under A=0
    //   y in [4, 14) : A=40,  RGB=(40, 180, 40) continuous material-mask alpha
    //   y in [14, 16): A=255, RGB=(40, 180, 40) opaque highlight band
    auto makePicaRgba8Material = [](uint8_t greenChannel) {
        std::vector<uint8_t> bytes(16U * 16U * 4U, 0U);
        const auto mortonOffset = [](uint32_t x, uint32_t y) -> size_t {
            const uint32_t tx = x >> 3U;
            const uint32_t ty = y >> 3U;
            const uint32_t lx = x & 7U;
            const uint32_t ly = y & 7U;
            const uint32_t morton =
                ((lx & 1U) << 0U) | ((ly & 1U) << 1U) |
                ((lx & 2U) << 1U) | ((ly & 2U) << 2U) |
                ((lx & 4U) << 2U) | ((ly & 4U) << 3U);
            return (static_cast<size_t>(ty * 2U + tx) * 64U + morton) * 4U;
        };
        for (uint32_t y = 0U; y < 16U; ++y) {
            const uint8_t a = (y < 4U) ? 0U : ((y < 14U) ? 40U : 255U);
            for (uint32_t x = 0U; x < 16U; ++x) {
                const size_t off = mortonOffset(x, y);
                // PICA RGBA8 stores bytes in memory as [A, B, G, R].
                bytes[off + 0U] = a;
                bytes[off + 1U] = 40U;
                bytes[off + 2U] = greenChannel;
                bytes[off + 3U] = 40U;
            }
        }
        return bytes;
    };

    const std::vector<uint8_t> nativeA = makePicaRgba8Material(180U);
    const std::vector<uint8_t> nativeB = makePicaRgba8Material(184U);
    const uint64_t hashA = AzaharCityHash64(nativeA);
    const uint64_t hashB = AzaharCityHash64(nativeB);
    gTargetHashA = hashA;
    gTargetHashB = hashB;

    // 64x64 HD PNG with premul-wiped A=0 black pixels + mid-alpha green cloth +
    // opaque highlight green pixels.
    constexpr uint32_t kDim = 64U;
    std::vector<uint8_t> hdGreen(static_cast<size_t>(kDim) * kDim * 4U, 0U);
    for (uint32_t y = 0U; y < kDim; ++y) {
        for (uint32_t x = 0U; x < kDim; ++x) {
            uint8_t* p = hdGreen.data() + (static_cast<size_t>(y) * kDim + x) * 4U;
            if (y < 16U) {
                p[0] = 0U; p[1] = 0U; p[2] = 0U; p[3] = 0U; // wiped A=0 black
            } else if (y < 56U) {
                p[0] = 40U; p[1] = 180U; p[2] = 40U; p[3] = 40U; // mid-alpha cloth
            } else {
                p[0] = 40U; p[1] = 180U; p[2] = 40U; p[3] = 255U; // opaque highlight
            }
        }
    }

    const auto packDir = Root / "ct_deferred_repair_pack";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json",
                  R"({"name":"CtRepairPack","options":{"use_new_hash":true,"flip_png_files":true}})");
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashA, 0U, 0U), kDim, kDim, hdGreen);
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hashB, 0U, 0U), kDim, kDim, hdGreen);

    const auto manifestPath = Root / "ct_deferred_repair_prewarm.txt";
    {
        std::ofstream mf(manifestPath);
        mf << "v1\n"
           << std::hex << std::nouppercase << std::setw(16) << std::setfill('0') << hashA << " 1 16 16 0 0\n"
           << std::hex << std::nouppercase << std::setw(16) << std::setfill('0') << hashB << " 1 16 16 0 0\n";
    }

    // Color transform shifts green cloth (G > R+40 && G > B+40) to vivid blue (rev=3)
    // or vivid red (rev=4), leaving rev=1 untransformed (default preset).
    gRev = 3U;
    SetTextureColorTransformHooks({
        .Revision = []() noexcept -> uint64_t { return gRev; },
        .MatchesTexture = [](uint64_t newHash, uint64_t) noexcept -> bool {
            return newHash == gTargetHashA || newHash == gTargetHashB;
        },
        .TransformRgba8 = [](uint64_t, uint64_t, uint32_t w, uint32_t h, uint8_t* rgba) noexcept {
            if (gRev == 1U) {
                return;
            }
            for (size_t i = 0U; i < static_cast<size_t>(w) * h * 4U; i += 4U) {
                if (rgba[i + 1U] > rgba[i + 0U] + 40U && rgba[i + 1U] > rgba[i + 2U] + 40U) {
                    if (gRev == 3U) {
                        rgba[i + 0U] = 40U;
                        rgba[i + 1U] = 90U;
                        rgba[i + 2U] = 230U;
                    } else {
                        rgba[i + 0U] = 225U;
                        rgba[i + 1U] = 45U;
                        rgba[i + 2U] = 45U;
                    }
                }
            }
        },
        .HasActiveTransform = []() noexcept -> bool { return true; },
        .NeedsLegacyHash = false,
    });

    AzaharTexturePackRuntime rt;
    rt.SetProactivePrewarmBudgetBytesForTest(0U);
    rt.Configure({
        .LoadCustomTextures = true,
        .GenerateMipmaps = true,
        .CompactFormats = true,
        .UserDirectory = Root,
        .LoadDirectory = packDir,
        .PrewarmCachePath = manifestPath,
    });
    rt.WaitForPendingLoads();

    // (a) Boot-prewarmed at rev=3 (no NativeBytes): flagged PendingNativeAlphaRgbRepair
    //     and already color-transformed. Live bind supplies untransformed green NativeBytes;
    //     deferred repair must re-decode cleanly BEFORE recoloring so repaired A=0 pixels AND
    //     mid-alpha (A=40) cloth pixels BOTH stay vivid blue instead of reverting to green.
    const auto preA = rt.PollQueued(hashA);
    ASSERT_EQ(preA.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(preA.Replacement, nullptr);
    EXPECT_TRUE(preA.Replacement->PendingNativeAlphaRgbRepair);
    EXPECT_TRUE(preA.Replacement->ColorTransformApplied);
    EXPECT_EQ(preA.Replacement->ColorTransformRevision, 3U);
    const uint64_t preSourceIdA = preA.Replacement->SourceId;

    const auto firstLiveA = rt.ResolveOrQueue({
        .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeA, .UiTexture = false, .SyncWaitMs = 0U,
    });
    ASSERT_EQ(firstLiveA.State, AzaharTextureResolveState::Ready);
    rt.WaitForPendingLoads();

    const auto afterA = rt.PollQueued(hashA);
    ASSERT_EQ(afterA.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(afterA.Replacement, nullptr);
    EXPECT_FALSE(afterA.Replacement->PendingNativeAlphaRgbRepair);
    EXPECT_TRUE(afterA.Replacement->ColorTransformApplied);
    EXPECT_EQ(afterA.Replacement->ColorTransformRevision, 3U);
    EXPECT_NE(afterA.Replacement->SourceId, preSourceIdA);
    ASSERT_NE(afterA.Replacement->Rgba8, nullptr);
    const auto pxA = [&](uint32_t x, uint32_t y) {
        return afterA.Replacement->Rgba8->data() + (static_cast<size_t>(y) * kDim + x) * 4U;
    };
    // A=0 wiped region: repaired from native green, then recolored to vivid blue!
    EXPECT_EQ(pxA(16U, 8U)[0], 40U);
    EXPECT_EQ(pxA(16U, 8U)[1], 90U);
    EXPECT_EQ(pxA(16U, 8U)[2], 230U);
    EXPECT_EQ(pxA(16U, 8U)[3], 0U);
    // Mid-alpha (A=40) cloth region: stays vivid blue (never reverted to green!).
    EXPECT_EQ(pxA(16U, 32U)[0], 40U);
    EXPECT_EQ(pxA(16U, 32U)[1], 90U);
    EXPECT_EQ(pxA(16U, 32U)[2], 230U);
    EXPECT_EQ(pxA(16U, 32U)[3], 40U);
    // Opaque highlight region: stays vivid blue!
    EXPECT_EQ(pxA(16U, 60U)[0], 40U);
    EXPECT_EQ(pxA(16U, 60U)[1], 90U);
    EXPECT_EQ(pxA(16U, 60U)[2], 230U);
    EXPECT_EQ(pxA(16U, 60U)[3], 255U);

    // (b) Stale boot-prewarmed entry (rev changed 3 -> 4 before first live draw):
    //     ResolveOrQueue must invalidate and queue a clean full decode with NativeBytes
    //     rather than queueing a stale DeferredPatchBase job, yielding repaired red at rev=4.
    gRev = 4U;
    const auto liveB = rt.ResolveOrQueue({
        .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
        .NativeBytes = nativeB, .UiTexture = false, .SyncWaitMs = 0U,
    });
    EXPECT_EQ(liveB.State, AzaharTextureResolveState::Pending);
    rt.WaitForPendingLoads();

    const auto afterB = rt.PollQueued(hashB);
    ASSERT_EQ(afterB.State, AzaharTextureResolveState::Ready);
    ASSERT_NE(afterB.Replacement, nullptr);
    EXPECT_FALSE(afterB.Replacement->PendingNativeAlphaRgbRepair);
    EXPECT_TRUE(afterB.Replacement->ColorTransformApplied);
    EXPECT_EQ(afterB.Replacement->ColorTransformRevision, 4U);
    ASSERT_NE(afterB.Replacement->Rgba8, nullptr);
    const auto pxB = [&](uint32_t x, uint32_t y) {
        return afterB.Replacement->Rgba8->data() + (static_cast<size_t>(y) * kDim + x) * 4U;
    };
    EXPECT_EQ(pxB(16U, 8U)[0], 225U);
    EXPECT_EQ(pxB(16U, 8U)[1], 45U);
    EXPECT_EQ(pxB(16U, 8U)[2], 45U);
    EXPECT_EQ(pxB(16U, 32U)[0], 225U);
    EXPECT_EQ(pxB(16U, 32U)[1], 45U);
    EXPECT_EQ(pxB(16U, 32U)[2], 45U);
}

TEST_F(Sm3dlAzaharTexturePackTest, InactiveToActiveColorTransformInvalidatesUntransformedAndSbtCachedReplacements) {
    using namespace Sm3dl::Renderer;

    static bool gTransformActive = false;
    static uint64_t gRev = 1U;
    static uint64_t gTargetHash = 0U;
    struct RestoreGuard {
        ~RestoreGuard() { SetTextureColorTransformHooks({}); }
    } restore;

    const auto packDir = Root / "ct_toggle_sbt_pack";
    const auto cacheDir = Root / "ct_toggle_sbt_cache";
    std::filesystem::create_directories(packDir);
    WriteTextFile(packDir / "pack.json",
                  R"({"name":"CtTogglePack","options":{"use_new_hash":true,"flip_png_files":true}})");

    const std::vector<uint8_t> nativeBytes(16U * 16U * 4U, 0x5CU);
    const uint64_t hash = AzaharCityHash64(nativeBytes);
    gTargetHash = hash;

    constexpr uint32_t kDim = 256U;
    std::vector<uint8_t> srcRgba(static_cast<size_t>(kDim) * kDim * 4U, 0U);
    for (size_t i = 0U; i < srcRgba.size(); i += 4U) {
        srcRgba[i + 0U] = 30U;
        srcRgba[i + 1U] = 170U;
        srcRgba[i + 2U] = 50U;
        srcRgba[i + 3U] = 255U;
    }
    WriteAzaharTexturePng(packDir / MakeAzaharTextureFilename(16U, 16U, hash, 0U, 0U), kDim, kDim, srcRgba);

    const auto manifestPath = Root / "ct_toggle_prewarm.txt";
    {
        std::ofstream mf(manifestPath);
        mf << "v1\n"
           << std::hex << std::nouppercase << std::setw(16) << std::setfill('0') << hash << " 1 16 16 0 0\n";
    }

    gTransformActive = false;
    gRev = 1U;
    SetTextureColorTransformHooks({
        .Revision = []() noexcept -> uint64_t { return gRev; },
        .MatchesTexture = [](uint64_t newHash, uint64_t) noexcept -> bool { return newHash == gTargetHash; },
        .TransformRgba8 = [](uint64_t, uint64_t, uint32_t w, uint32_t h, uint8_t* rgba) noexcept {
            for (size_t i = 0U; i < static_cast<size_t>(w) * h * 4U; i += 4U) {
                rgba[i + 0U] = 40U;
                rgba[i + 1U] = 80U;
                rgba[i + 2U] = 240U;
            }
        },
        .HasActiveTransform = []() noexcept -> bool { return gTransformActive; },
        .NeedsLegacyHash = false,
    });

    // Pass 1: boot with HasActiveTransform()==false so texture decodes untransformed and populates .sbt.
    {
        AzaharTexturePackRuntime rt;
        rt.SetProactivePrewarmBudgetBytesForTest(0U);
        rt.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .PrewarmCachePath = manifestPath,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 64ULL << 20,
        });
        rt.WaitForPendingLoads();
        rt.WaitForPendingTexCacheEncodes();
        EXPECT_EQ(rt.Snapshot().TexCacheEncoded, 1U);
    }

    // Pass 2: boot again with HasActiveTransform()==false (loads untransformed BCn from .sbt),
    // then flip HasActiveTransform() to true live and verify full cache/prewarm invalidation
    // and clean off-thread RGBA8 re-decode with TransformRgba8 applied.
    {
        AzaharTexturePackRuntime rt;
        rt.SetProactivePrewarmBudgetBytesForTest(0U);
        rt.Configure({
            .LoadCustomTextures = true,
            .GenerateMipmaps = true,
            .CompactFormats = true,
            .UserDirectory = Root,
            .LoadDirectory = packDir,
            .PrewarmCachePath = manifestPath,
            .TextureCacheEnabled = true,
            .TextureCacheDirectory = cacheDir,
            .TextureCacheMaxBytes = 64ULL << 20,
        });
        rt.WaitForPendingLoads();

        const auto initial = rt.PollQueued(hash);
        ASSERT_EQ(initial.State, AzaharTextureResolveState::Ready);
        ASSERT_NE(initial.Replacement, nullptr);
        EXPECT_FALSE(initial.Replacement->ColorTransformApplied);
        EXPECT_TRUE(initial.Replacement->IsBlockCompressed());

        // Enable color transform: untransformed/.sbt entry must immediately be reported stale!
        gTransformActive = true;
        gRev = 2U;
        EXPECT_EQ(rt.PollQueued(hash).State, AzaharTextureResolveState::Missing);
        {
            std::vector<std::shared_ptr<const AzaharTextureReplacement>> preupload;
            rt.CollectReadyBootPrewarmReplacements(rt.PackGeneration(), preupload, 16U);
            EXPECT_TRUE(preupload.empty());
            rt.CollectReadyPrewarmReplacements(rt.PackGeneration(), preupload, 16U);
            EXPECT_TRUE(preupload.empty());
        }

        const AzaharTextureRequest req{
            .Width = 16U, .Height = 16U, .NativeFormat = 0U, .MipLevel = 0U,
            .NativeBytes = nativeBytes, .UiTexture = false, .SyncWaitMs = 0U,
        };
        const auto queued = rt.ResolveOrQueue(req);
        EXPECT_EQ(queued.State, AzaharTextureResolveState::Pending);
        rt.WaitForPendingLoads();

        const auto recolored = rt.PollQueued(hash);
        ASSERT_EQ(recolored.State, AzaharTextureResolveState::Ready);
        ASSERT_NE(recolored.Replacement, nullptr);
        EXPECT_TRUE(recolored.Replacement->ColorTransformApplied);
        EXPECT_EQ(recolored.Replacement->ColorTransformRevision, 2U);
        EXPECT_EQ(recolored.Replacement->Format, AzaharTexturePixelFormat::Rgba8);
        ASSERT_NE(recolored.Replacement->Rgba8, nullptr);
        EXPECT_EQ((*recolored.Replacement->Rgba8)[0], 40U);
        EXPECT_EQ((*recolored.Replacement->Rgba8)[1], 80U);
        EXPECT_EQ((*recolored.Replacement->Rgba8)[2], 240U);

        // Disable color transform again: transformed entry must be invalidated and reloaded untransformed.
        gTransformActive = false;
        gRev = 3U;
        EXPECT_EQ(rt.PollQueued(hash).State, AzaharTextureResolveState::Missing);
        EXPECT_EQ(rt.ResolveOrQueue(req).State, AzaharTextureResolveState::Pending);
        rt.WaitForPendingLoads();
        const auto restored = rt.PollQueued(hash);
        ASSERT_EQ(restored.State, AzaharTextureResolveState::Ready);
        ASSERT_NE(restored.Replacement, nullptr);
        EXPECT_FALSE(restored.Replacement->ColorTransformApplied);
    }
}
