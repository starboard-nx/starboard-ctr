#include "fast/sm3dl/pica_texture_decode.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace {

struct TextureCase {
    uint8_t Format;
    uint32_t EncodedSize;
    std::vector<uint8_t> FirstBytes;
    std::array<uint8_t, 4> Expected;
};

class Sm3dlPicaTextureDecodeTest
    : public testing::TestWithParam<TextureCase> {};

TEST_P(Sm3dlPicaTextureDecodeTest, DecodesNativeFirstTexel) {
    const auto& test = GetParam();
    std::vector<uint8_t> encoded(test.EncodedSize);
    std::copy(test.FirstBytes.begin(), test.FirstBytes.end(),
              encoded.begin());
    std::vector<uint8_t> rgba8;
    std::string error;

    ASSERT_TRUE(Fast::Sm3dl::DecodePicaTextureRgba8(
        test.Format, 1U, 1U, encoded, rgba8, &error))
        << error;
    ASSERT_EQ(rgba8.size(), 4U);
    EXPECT_EQ(
        (std::array<uint8_t, 4>{
            rgba8[0], rgba8[1], rgba8[2], rgba8[3]}),
        test.Expected);
}

INSTANTIATE_TEST_SUITE_P(
    NativeFormats, Sm3dlPicaTextureDecodeTest,
    testing::Values(
        TextureCase{0U, 256U, {40U, 30U, 20U, 10U},
                    {10U, 20U, 30U, 40U}},
        TextureCase{1U, 192U, {30U, 20U, 10U},
                    {10U, 20U, 30U, 255U}},
        TextureCase{2U, 128U, {0x01U, 0xF8U},
                    {255U, 0U, 0U, 255U}},
        TextureCase{3U, 128U, {0x00U, 0xF8U},
                    {255U, 0U, 0U, 255U}},
        TextureCase{4U, 128U, {0x0FU, 0xF0U},
                    {255U, 0U, 0U, 255U}},
        TextureCase{5U, 128U, {64U, 96U},
                    {96U, 96U, 96U, 64U}},
        TextureCase{6U, 128U, {77U, 33U},
                    {33U, 77U, 0U, 255U}},
        TextureCase{7U, 64U, {55U}, {55U, 55U, 55U, 255U}},
        TextureCase{8U, 64U, {64U}, {0U, 0U, 0U, 64U}},
        TextureCase{9U, 64U, {0xA5U}, {170U, 170U, 170U, 85U}},
        TextureCase{10U, 32U, {0x0AU},
                    {170U, 170U, 170U, 255U}},
        TextureCase{11U, 32U, {0x0AU}, {0U, 0U, 0U, 170U}},
        TextureCase{12U, 32U, {}, {2U, 2U, 2U, 255U}},
        TextureCase{13U, 64U, {}, {2U, 2U, 2U, 0U}}));

TEST(Sm3dlPicaTextureDecode, RejectsTruncatedAndUnknownFormats) {
    std::vector<uint8_t> rgba8;
    std::string error;
    EXPECT_FALSE(Fast::Sm3dl::DecodePicaTextureRgba8(
        0U, 1U, 1U, {}, rgba8, &error));
    EXPECT_FALSE(error.empty());
    EXPECT_FALSE(Fast::Sm3dl::DecodePicaTextureRgba8(
        14U, 1U, 1U, {}, rgba8, &error));
    EXPECT_FALSE(error.empty());
}

TEST(Sm3dlPicaTextureDecode, SubRectDecodeMatchesFullDecodeBitForBitAcrossDynamicFormats) {
    constexpr uint16_t kFullW = 64U;
    constexpr uint16_t kFullH = 48U;
    constexpr uint32_t kRectX = 16U;
    constexpr uint32_t kRectY = 8U;
    constexpr uint32_t kRectW = 24U;
    constexpr uint32_t kRectH = 24U;
    const std::array<std::pair<uint8_t, uint32_t>, 6U> formats{{
        {0U, 256U},  // RGBA8
        {2U, 128U},  // RGB5A1
        {3U, 128U},  // RGB565
        {4U, 128U},  // RGBA4
        {12U, 32U},  // ETC1
        {13U, 64U},  // ETC1A4
    }};
    for (const auto& [fmt, tileBytes] : formats) {
        const size_t totalBytes = static_cast<size_t>(kFullW / 8U) * (kFullH / 8U) * tileBytes;
        std::vector<uint8_t> encoded(totalBytes);
        for (size_t i = 0U; i < encoded.size(); ++i) {
            encoded[i] = static_cast<uint8_t>((i * 73U + fmt * 19U + 11U) & 0xFFU);
        }
        std::vector<uint8_t> fullRgba;
        std::string error;
        ASSERT_TRUE(Sm3dl::Renderer::DecodePicaTextureRgba8(
            fmt, kFullW, kFullH, encoded, fullRgba, &error))
            << "format=" << static_cast<unsigned>(fmt) << " err=" << error;
        std::vector<uint8_t> subRgba(static_cast<size_t>(kRectW) * kRectH * 4U, 0xA5U);
        ASSERT_TRUE(Sm3dl::Renderer::DecodePicaTextureSubRectRgba8(
            fmt, kFullW, kFullH, encoded, kRectX, kRectY, kRectW, kRectH,
            subRgba.data(), subRgba.size()))
            << "format=" << static_cast<unsigned>(fmt);
        for (uint32_t y = 0U; y < kRectH; ++y) {
            const size_t fullOff = (static_cast<size_t>(kRectY + y) * kFullW + kRectX) * 4U;
            const size_t subOff = static_cast<size_t>(y) * kRectW * 4U;
            for (uint32_t x = 0U; x < kRectW * 4U; ++x) {
                ASSERT_EQ(subRgba[subOff + x], fullRgba[fullOff + x])
                    << "mismatch format=" << static_cast<unsigned>(fmt)
                    << " row=" << y << " byte=" << x;
            }
        }
    }
    std::array<uint8_t, 64> smallBuf{};
    EXPECT_FALSE(Sm3dl::Renderer::DecodePicaTextureSubRectRgba8(
        13U, kFullW, kFullH, {}, 0U, 0U, 8U, 8U, smallBuf.data(), smallBuf.size()));
    EXPECT_FALSE(Sm3dl::Renderer::DecodePicaTextureSubRectRgba8(
        13U, kFullW, kFullH, std::vector<uint8_t>(4096U, 0U), 4U, 0U, 8U, 8U,
        smallBuf.data(), smallBuf.size()));
}

} // namespace
