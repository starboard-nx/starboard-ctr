#include "ctr_layout_image.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

void Require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "ctr_layout_image_tests: FAIL: " << msg << '\n';
        std::exit(1);
    }
}

constexpr uint32_t MortonX(uint32_t i) { return (i & 1U) | ((i >> 1U) & 2U) | ((i >> 2U) & 4U); }
constexpr uint32_t MortonY(uint32_t i) { return ((i >> 1U) & 1U) | ((i >> 2U) & 2U) | ((i >> 3U) & 4U); }

void AppendFooter(std::vector<uint8_t>& d, uint16_t width, uint16_t height, uint8_t format, uint8_t orientation) {
    const uint32_t pixelBytes = static_cast<uint32_t>(d.size());
    const auto le16 = [&d](uint16_t v) {
        d.push_back(static_cast<uint8_t>(v & 0xFFU));
        d.push_back(static_cast<uint8_t>(v >> 8U));
    };
    const auto le32 = [&d](uint32_t v) {
        for (int i = 0; i < 4; ++i) d.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFU));
    };
    d.insert(d.end(), {'F', 'L', 'I', 'M'});
    le16(0xFEFFU);
    le16(0x14U);
    le32(0x02020000U);
    le32(pixelBytes + 0x28U);
    le32(1U);
    d.insert(d.end(), {'i', 'm', 'a', 'g'});
    le32(0x10U);
    le16(width);
    le16(height);
    le16(0x80U);
    d.push_back(format);
    d.push_back(orientation);
    le32(pixelBytes);
}

// A stored 16 x 8 RGBA8 picture whose stored pixel (x, y) is
// {x, y, x + y, 255 - x}.
std::vector<uint8_t> StoredRgba8(uint32_t storedWidth, uint32_t storedHeight) {
    std::vector<uint8_t> d(static_cast<size_t>(storedWidth) * storedHeight * 4U);
    size_t at = 0U;
    for (uint32_t ty = 0U; ty < storedHeight; ty += 8U) {
        for (uint32_t tx = 0U; tx < storedWidth; tx += 8U) {
            for (uint32_t i = 0U; i < 64U; ++i) {
                const uint32_t x = tx + MortonX(i);
                const uint32_t y = ty + MortonY(i);
                d[at++] = static_cast<uint8_t>(255U - x); // A
                d[at++] = static_cast<uint8_t>(x + y);    // B
                d[at++] = static_cast<uint8_t>(y);        // G
                d[at++] = static_cast<uint8_t>(x);        // R
            }
        }
    }
    return d;
}

void TestRgba8Upright() {
    auto d = StoredRgba8(16U, 8U);
    AppendFooter(d, 12U, 6U, 9U, 0U);
    const auto image = Sm3dlNativeGame::DecodeCtrLayoutImage(d);
    Require(image.has_value(), "rgba8 decodes");
    Require(image->Width == 12U && image->Height == 6U, "rgba8 size");
    Require(image->Rgba8.size() == 12U * 6U * 4U, "rgba8 byte count");
    for (uint32_t y = 0U; y < 6U; ++y) {
        for (uint32_t x = 0U; x < 12U; ++x) {
            const uint8_t* p = image->Rgba8.data() + (y * 12U + x) * 4U;
            Require(p[0] == x && p[1] == y && p[2] == x + y && p[3] == 255U - x, "rgba8 pixel");
        }
    }
}

void TestOrientations() {
    // Transposed: a 6 x 12 picture stored as 12 (-> 16) x 6 (-> 8).
    auto transposed = StoredRgba8(16U, 8U);
    AppendFooter(transposed, 6U, 12U, 9U, 8U);
    const auto a = Sm3dlNativeGame::DecodeCtrLayoutImage(transposed);
    Require(a.has_value() && a->Width == 6U && a->Height == 12U, "transposed size");
    for (uint32_t y = 0U; y < 12U; ++y) {
        for (uint32_t x = 0U; x < 6U; ++x) {
            const uint8_t* p = a->Rgba8.data() + (y * 6U + x) * 4U;
            Require(p[0] == y && p[1] == x, "transposed pixel");
        }
    }
    // Quarter turn: output (x, y) comes from stored (height - 1 - y, x).
    auto turned = StoredRgba8(16U, 8U);
    AppendFooter(turned, 6U, 12U, 9U, 4U);
    const auto b = Sm3dlNativeGame::DecodeCtrLayoutImage(turned);
    Require(b.has_value() && b->Width == 6U && b->Height == 12U, "quarter turn size");
    for (uint32_t y = 0U; y < 12U; ++y) {
        for (uint32_t x = 0U; x < 6U; ++x) {
            const uint8_t* p = b->Rgba8.data() + (y * 6U + x) * 4U;
            Require(p[0] == 11U - y && p[1] == x, "quarter turn pixel");
        }
    }
}

void TestEtc1A4() {
    // One 8 x 8 tile of four blocks. Individual mode, both halves grey 8
    // (-> 136), table 0, every selector 0 -> +2 = 138. Alpha nibbles 0xF
    // except pixel (x 1, y 0) of the first block = 0x3.
    std::vector<uint8_t> d;
    const auto le64 = [&d](uint64_t v) {
        for (int i = 0; i < 8; ++i) d.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFU));
    };
    const uint64_t colour = (uint64_t{0x88} << 56U) | (uint64_t{0x88} << 48U) | (uint64_t{0x88} << 40U);
    for (int block = 0; block < 4; ++block) {
        uint64_t alpha = ~uint64_t{0};
        if (block == 0) {
            alpha &= ~(uint64_t{0xF} << 16U); // (x * 4 + y) * 4 with x = 1, y = 0
            alpha |= uint64_t{0x3} << 16U;
        }
        le64(alpha);
        le64(colour);
    }
    AppendFooter(d, 8U, 8U, 11U, 0U);
    const auto image = Sm3dlNativeGame::DecodeCtrLayoutImage(d);
    Require(image.has_value() && image->Width == 8U && image->Height == 8U, "etc1a4 decodes");
    for (uint32_t i = 0U; i < 64U; ++i) {
        const uint8_t* p = image->Rgba8.data() + i * 4U;
        Require(p[0] == 138U && p[1] == 138U && p[2] == 138U, "etc1a4 colour");
        Require(p[3] == (i == 1U ? 0x33U : 0xFFU), "etc1a4 alpha");
    }
}

void TestFourBit() {
    // A4: nibble n of the tile is Morton pixel n; value n & 15.
    std::vector<uint8_t> d;
    for (uint32_t i = 0U; i < 64U; i += 2U) {
        d.push_back(static_cast<uint8_t>((i & 0xFU) | (((i + 1U) & 0xFU) << 4U)));
    }
    AppendFooter(d, 8U, 8U, 13U, 0U);
    const auto image = Sm3dlNativeGame::DecodeCtrLayoutImage(d);
    Require(image.has_value(), "a4 decodes");
    for (uint32_t i = 0U; i < 64U; ++i) {
        const uint8_t* p = image->Rgba8.data() + (MortonY(i) * 8U + MortonX(i)) * 4U;
        Require(p[0] == 255U && p[3] == (i & 0xFU) * 17U, "a4 pixel");
    }
}

void TestRejects() {
    Require(!Sm3dlNativeGame::DecodeCtrLayoutImage({}).has_value(), "empty refused");
    auto d = StoredRgba8(16U, 8U);
    AppendFooter(d, 12U, 6U, 9U, 0U);
    std::vector<uint8_t> truncated(d.begin() + 64, d.end());
    Require(!Sm3dlNativeGame::DecodeCtrLayoutImage(truncated).has_value(), "truncated refused");
    auto unknown = StoredRgba8(16U, 8U);
    AppendFooter(unknown, 12U, 6U, 77U, 0U);
    Require(!Sm3dlNativeGame::DecodeCtrLayoutImage(unknown).has_value(), "unknown format refused");
    auto huge = StoredRgba8(16U, 8U);
    AppendFooter(huge, 4000U, 6U, 9U, 0U);
    Require(!Sm3dlNativeGame::DecodeCtrLayoutImage(huge).has_value(), "oversized refused");
    auto bad = d;
    bad[bad.size() - 0x28U] = 'X';
    Require(!Sm3dlNativeGame::DecodeCtrLayoutImage(bad).has_value(), "bad magic refused");
}

void TestScaledStoredExtraction() {
    // Header parses PICA format and stored dimensions without decoding.
    auto flim = StoredRgba8(16U, 8U);
    AppendFooter(flim, 6U, 12U, 9U, 4U);
    const auto header = Sm3dlNativeGame::ParseCtrLayoutImageHeader(flim);
    Require(header.has_value() && header->Width == 6U && header->Height == 12U &&
                header->StoredWidth == 16U && header->StoredHeight == 8U &&
                header->PicaFormat == 0U && header->Orientation == 4U,
            "header parsed");
    // 2x HD stored replacement (32x16) un-rotates to 12x24.
    std::vector<uint8_t> hd(32U * 16U * 4U, 0U);
    for (uint32_t sy = 0U; sy < 16U; ++sy) {
        for (uint32_t sx = 0U; sx < 32U; ++sx) {
            uint8_t* p = hd.data() + (sy * 32U + sx) * 4U;
            p[0] = static_cast<uint8_t>(sx);
            p[1] = static_cast<uint8_t>(sy);
            p[2] = 200U;
            p[3] = 255U;
        }
    }
    const auto extracted = Sm3dlNativeGame::ExtractCtrLayoutImageFromStoredRgba8(*header, hd, 32U, 16U);
    Require(extracted.has_value() && extracted->Width == 12U && extracted->Height == 24U, "2x quarter turn size");
    for (uint32_t y = 0U; y < 24U; ++y) {
        for (uint32_t x = 0U; x < 12U; ++x) {
            const uint8_t* p = extracted->Rgba8.data() + (y * 12U + x) * 4U;
            Require(p[0] == 23U - y && p[1] == x, "2x quarter turn pixel");
        }
    }
    // maxExtent downscales repeatedly until both axes fit.
    const auto capped = Sm3dlNativeGame::ExtractCtrLayoutImageFromStoredRgba8(*header, hd, 32U, 16U, 12U);
    Require(capped.has_value() && capped->Width == 6U && capped->Height == 12U, "maxExtent downscale");
}

} // namespace

int main() {
    TestRgba8Upright();
    TestOrientations();
    TestEtc1A4();
    TestFourBit();
    TestRejects();
    TestScaledStoredExtraction();
    std::cout << "ctr_layout_image_tests: all passed\n";
    return 0;
}
