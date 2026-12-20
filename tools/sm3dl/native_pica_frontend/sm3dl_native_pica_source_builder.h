#pragma once

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>

namespace Sm3dlNativeGame {

// Single-allocation string builder replacing std::ostringstream in hot PICA
// shader generators (eliminates repeated heap reallocations, std::locale locks,
// and final source.str() copies while producing byte-identical decimal output).
class PicaShaderSourceBuilder {
  public:
    explicit PicaShaderSourceBuilder(size_t reserveBytes = 8192U) {
        mBuf.reserve(reserveBytes);
    }

    [[nodiscard]] size_t Offset() const noexcept { return mBuf.size(); }

    [[nodiscard]] std::string Take() noexcept { return std::move(mBuf); }

    PicaShaderSourceBuilder& operator<<(const char* s) {
        if (s != nullptr) {
            mBuf.append(s);
        }
        return *this;
    }

    PicaShaderSourceBuilder& operator<<(std::string_view sv) {
        mBuf.append(sv.data(), sv.size());
        return *this;
    }

    PicaShaderSourceBuilder& operator<<(const std::string& s) {
        mBuf.append(s);
        return *this;
    }

    PicaShaderSourceBuilder& operator<<(char c) {
        mBuf.push_back(c);
        return *this;
    }

    template <typename IntT>
        requires(std::is_integral_v<IntT> && !std::is_same_v<IntT, bool> &&
                 !std::is_same_v<IntT, char>)
    PicaShaderSourceBuilder& operator<<(IntT value) {
        char tmp[32];
        const auto [ptr, ec] = std::to_chars(tmp, tmp + sizeof(tmp), value);
        if (ec == std::errc{}) {
            mBuf.append(tmp, static_cast<size_t>(ptr - tmp));
        }
        return *this;
    }

  private:
    std::string mBuf;
};

} // namespace Sm3dlNativeGame
