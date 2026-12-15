// Host-native Switch deko3d shader pack tool (starboard-shader-pack).
//
// Shares the exact static PICA shader extractor (sm3dl_switch_shader_precompile.cpp)
// and pinned devkitPro UAM compiler identity as the Nintendo Switch runtime so
// PC setup can precompile shadercache/deko3d-fast.pack across all host CPU cores
// in a few seconds instead of several minutes on the console.
//
// Modes:
//   --info
//       Prints compiler identity and recipe version.
//   --extract --romfs <path> --code <path> [--fast 1|0] --out <path|->
//       Extracts all static GLSL 4.3 vertex/fragment jobs into an SPJB v1 stream.
//   --uam-worker
//       Persistent binary stdin/stdout worker process (one process per core,
//       required because UAM/Mesa holds process-global compiler state).
//   --build --romfs <path> --code <path> --out-pack <path> [--out-stamp <path>] [--fast 1|0]
//       Single-process convenience build for CLI usage and automated tests.

#include "fast/backends/gfx_deko3d_shader_pack.h"
#include "sm3dl_switch_shader_precompile.h"
#include "uam_api.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#ifndef SM3DL_UAM_IDENTITY
#define SM3DL_UAM_IDENTITY "unknown"
#endif

namespace {

constexpr uint32_t kJobBundleMagic = 0x424A5053U; // "SPJB"
constexpr uint32_t kJobBundleVersion = 1U;
constexpr uint32_t kMaxGlslBytes = 4U << 20;

void SetFastMathEnv(bool fastMath) {
#if defined(_WIN32)
    _putenv_s("SM3DL_SHADER_FAST", fastMath ? "1" : "0");
#else
    setenv("SM3DL_SHADER_FAST", fastMath ? "1" : "0", 1);
#endif
}

bool WriteAllFd(int fd, const void* buf, size_t n) {
    const auto* p = static_cast<const uint8_t*>(buf);
    while (n > 0U) {
#if defined(_WIN32)
        const unsigned int chunk = n > 0x40000000U ? 0x40000000U : static_cast<unsigned int>(n);
        const int w = _write(fd, p, chunk);
#else
        const ssize_t w = write(fd, p, n);
#endif
        if (w <= 0) {
            return false;
        }
        p += static_cast<size_t>(w);
        n -= static_cast<size_t>(w);
    }
    return true;
}

bool ReadAllFd(int fd, void* buf, size_t n) {
    auto* p = static_cast<uint8_t*>(buf);
    while (n > 0U) {
#if defined(_WIN32)
        const unsigned int chunk = n > 0x40000000U ? 0x40000000U : static_cast<unsigned int>(n);
        const int r = _read(fd, p, chunk);
#else
        const ssize_t r = read(fd, p, n);
#endif
        if (r <= 0) {
            return false;
        }
        p += static_cast<size_t>(r);
        n -= static_cast<size_t>(r);
    }
    return true;
}

void AppendU8(std::vector<uint8_t>& out, uint8_t v) {
    out.push_back(v);
}

void AppendLe32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 16U) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 24U) & 0xFFU));
}

void AppendLe64(std::vector<uint8_t>& out, uint64_t v) {
    for (unsigned shift = 0U; shift < 64U; shift += 8U) {
        out.push_back(static_cast<uint8_t>((v >> shift) & 0xFFU));
    }
}

uint32_t DecodeLe32(const uint8_t b[4]) noexcept {
    return static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8U) |
           (static_cast<uint32_t>(b[2]) << 16U) | (static_cast<uint32_t>(b[3]) << 24U);
}

void EncodeLe32(uint32_t v, uint8_t out[4]) noexcept {
    out[0] = static_cast<uint8_t>(v & 0xFFU);
    out[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
    out[2] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
    out[3] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
}

// Duplicates stdout to a private binary protocol FD and redirects stdout/stderr
// to the OS null device so Mesa/UAM diagnostic prints never corrupt pipes.
int DetachBinaryProtocolStdout() {
#if defined(_WIN32)
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    const int protoOut = _dup(1);
    const int nulFd = _open("NUL", _O_WRONLY);
    if (nulFd >= 0) {
        _dup2(nulFd, 1);
        _dup2(nulFd, 2);
        _close(nulFd);
    }
    return protoOut;
#else
    const int protoOut = dup(STDOUT_FILENO);
    const int nulFd = open("/dev/null", O_WRONLY);
    if (nulFd >= 0) {
        dup2(nulFd, STDOUT_FILENO);
        dup2(nulFd, STDERR_FILENO);
        close(nulFd);
    }
    return protoOut;
#endif
}

void CloseFd(int fd) {
    if (fd < 0) return;
#if defined(_WIN32)
    _close(fd);
#else
    close(fd);
#endif
}

bool CompileOneStage(Fast::Deko3d::ShaderStage stage, const std::string& glsl, std::vector<uint8_t>& outDksh) {
    outDksh.clear();
    if (glsl.empty() || glsl.size() > kMaxGlslBytes) {
        return false;
    }
    void* dksh = nullptr;
    size_t sz = 0U;
    const int uamStage = (stage == Fast::Deko3d::ShaderStage::Vertex) ? 0 : 4;
    const int ok = uam_compile_dksh(uamStage, glsl.c_str(), &dksh, &sz);
    if (ok == 0 || dksh == nullptr || sz == 0U) {
        if (dksh != nullptr) uam_free(dksh);
        return false;
    }
    const auto* bytes = static_cast<const uint8_t*>(dksh);
    const auto scratch = Fast::Deko3d::DkshPerWarpScratchBytes({bytes, sz});
    const bool valid = scratch.has_value() && *scratch <= Fast::Deko3d::kPerWarpScratchBytes;
    if (valid) {
        outDksh.assign(bytes, bytes + sz);
    }
    uam_free(dksh);
    return valid;
}

int RunUamWorker() {
    const int protoOut = DetachBinaryProtocolStdout();
    if (protoOut < 0) {
        return 1;
    }

    uint8_t reqHdr[5]{};
    std::string glsl;
    std::vector<uint8_t> dksh;
    while (ReadAllFd(0, reqHdr, sizeof(reqHdr))) {
        const uint8_t stageByte = reqHdr[0];
        const uint32_t glslLen = DecodeLe32(reqHdr + 1);
        if (glslLen > kMaxGlslBytes) {
            CloseFd(protoOut);
            return 2;
        }
        glsl.resize(glslLen);
        if (glslLen > 0U && !ReadAllFd(0, glsl.data(), glslLen)) {
            break;
        }

        uint8_t respHdr[5]{};
        if (stageByte <= 1U &&
            CompileOneStage(static_cast<Fast::Deko3d::ShaderStage>(stageByte), glsl, dksh)) {
            respHdr[0] = 1U;
            EncodeLe32(static_cast<uint32_t>(dksh.size()), respHdr + 1);
            if (!WriteAllFd(protoOut, respHdr, sizeof(respHdr)) ||
                !WriteAllFd(protoOut, dksh.data(), dksh.size())) {
                break;
            }
        } else {
            respHdr[0] = 0U;
            EncodeLe32(0U, respHdr + 1);
            if (!WriteAllFd(protoOut, respHdr, sizeof(respHdr))) {
                break;
            }
        }
    }

    CloseFd(protoOut);
    return 0;
}

int RunExtract(const std::filesystem::path& romfsPath,
               const std::filesystem::path& codePath,
               const std::string& outArg,
               bool fastMath) {
    SetFastMathEnv(fastMath);

    std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> jobs;
    Sm3dlNativeGame::StaticPrecompileExtractionStats stats;
    std::string err;
    if (!Sm3dlNativeGame::ExtractStaticSm3dlShaders(romfsPath, codePath, jobs, &stats, &err)) {
        std::fprintf(stderr, "starboard-shader-pack: extract failed: %s\n", err.c_str());
        return 1;
    }

    std::error_code ec;
    const uint64_t romfsSize = std::filesystem::is_regular_file(romfsPath, ec)
                                   ? std::filesystem::file_size(romfsPath, ec)
                                   : 0U;
    const uint64_t codeSize = std::filesystem::is_regular_file(codePath, ec)
                                  ? std::filesystem::file_size(codePath, ec)
                                  : 0U;
    const std::string_view uamId(SM3DL_UAM_IDENTITY);

    size_t reserveBytes = 64U + jobs.size() * 2048U;
    std::vector<uint8_t> payload;
    payload.reserve(reserveBytes);
    AppendLe32(payload, kJobBundleMagic);
    AppendLe32(payload, kJobBundleVersion);
    AppendLe32(payload, Sm3dlNativeGame::kSwitchShaderPrecompileRecipeVersion);
    AppendU8(payload, fastMath ? 1U : 0U);
    AppendU8(payload, static_cast<uint8_t>(uamId.size()));
    payload.insert(payload.end(), uamId.begin(), uamId.end());
    AppendLe64(payload, romfsSize);
    AppendLe64(payload, codeSize);
    AppendLe32(payload, static_cast<uint32_t>(jobs.size()));

    for (const auto& job : jobs) {
        AppendU8(payload, static_cast<uint8_t>(job.Stage));
        AppendLe64(payload, job.Key);
        AppendLe32(payload, static_cast<uint32_t>(job.Glsl.size()));
        payload.insert(payload.end(), job.Glsl.begin(), job.Glsl.end());
    }

    if (outArg == "-") {
#if defined(_WIN32)
        _setmode(_fileno(stdout), _O_BINARY);
#endif
        if (!WriteAllFd(1, payload.data(), payload.size())) {
            std::fprintf(stderr, "starboard-shader-pack: failed writing SPJB stream to stdout\n");
            return 1;
        }
    } else {
        std::ofstream out(outArg, std::ios::binary | std::ios::trunc);
        if (!out || !out.write(reinterpret_cast<const char*>(payload.data()),
                               static_cast<std::streamsize>(payload.size()))) {
            std::fprintf(stderr, "starboard-shader-pack: failed writing %s\n", outArg.c_str());
            return 1;
        }
    }
    return 0;
}

int RunBuildSingleProcess(const std::filesystem::path& romfsPath,
                          const std::filesystem::path& codePath,
                          const std::filesystem::path& outPackPath,
                          const std::filesystem::path& outStampPath,
                          bool fastMath) {
    SetFastMathEnv(fastMath);

    std::vector<Sm3dlNativeGame::StaticPrecompileShaderJob> jobs;
    Sm3dlNativeGame::StaticPrecompileExtractionStats stats;
    std::string err;
    if (!Sm3dlNativeGame::ExtractStaticSm3dlShaders(romfsPath, codePath, jobs, &stats, &err)) {
        std::fprintf(stderr, "starboard-shader-pack: extract failed: %s\n", err.c_str());
        return 1;
    }

    // Silence UAM stdout/stderr during compilation, then restore stderr for summary.
    const int savedStdout =
#if defined(_WIN32)
        _dup(1);
#else
        dup(STDOUT_FILENO);
#endif
    const int savedStderr =
#if defined(_WIN32)
        _dup(2);
#else
        dup(STDERR_FILENO);
#endif
    {
#if defined(_WIN32)
        const int nulFd = _open("NUL", _O_WRONLY);
        if (nulFd >= 0) {
            _dup2(nulFd, 1);
            _dup2(nulFd, 2);
            _close(nulFd);
        }
#else
        const int nulFd = open("/dev/null", O_WRONLY);
        if (nulFd >= 0) {
            dup2(nulFd, STDOUT_FILENO);
            dup2(nulFd, STDERR_FILENO);
            close(nulFd);
        }
#endif
    }

    std::vector<Sm3dlNativeGame::CompiledShaderBlob> compiled;
    compiled.reserve(jobs.size());
    size_t failed = 0U;
    std::vector<uint8_t> dksh;
    for (const auto& job : jobs) {
        if (CompileOneStage(job.Stage, job.Glsl, dksh)) {
            compiled.push_back({job.Stage, job.Key, dksh});
        } else {
            ++failed;
        }
    }

    if (savedStdout >= 0) {
#if defined(_WIN32)
        _dup2(savedStdout, 1);
        _close(savedStdout);
#else
        dup2(savedStdout, STDOUT_FILENO);
        close(savedStdout);
#endif
    }
    if (savedStderr >= 0) {
#if defined(_WIN32)
        _dup2(savedStderr, 2);
        _close(savedStderr);
#else
        dup2(savedStderr, STDERR_FILENO);
        close(savedStderr);
#endif
    }

    size_t written = 0U;
    if (!Sm3dlNativeGame::WriteDeko3dShaderPack(outPackPath, std::move(compiled), &written, &err)) {
        std::fprintf(stderr, "starboard-shader-pack: write pack failed: %s\n", err.c_str());
        return 1;
    }

    if (!outStampPath.empty()) {
        std::error_code ec;
        const uint64_t romfsSize = std::filesystem::is_regular_file(romfsPath, ec)
                                       ? std::filesystem::file_size(romfsPath, ec)
                                       : 0U;
        const uint64_t codeSize = std::filesystem::is_regular_file(codePath, ec)
                                      ? std::filesystem::file_size(codePath, ec)
                                      : 0U;
        const std::string stamp = Sm3dlNativeGame::BuildShaderPrecompileStamp(
            SM3DL_UAM_IDENTITY, fastMath, romfsSize, codeSize);
        std::filesystem::create_directories(outStampPath.parent_path(), ec);
        std::ofstream sf(outStampPath, std::ios::binary | std::ios::trunc);
        if (!sf || !(sf << stamp)) {
            std::fprintf(stderr, "starboard-shader-pack: failed writing stamp %s\n",
                         outStampPath.string().c_str());
            return 1;
        }
    }

    std::printf("written=%zu failed=%zu uam=%s recipe=%u\n",
                written, failed, SM3DL_UAM_IDENTITY,
                Sm3dlNativeGame::kSwitchShaderPrecompileRecipeVersion);
    return 0;
}

void PrintUsage() {
    std::fprintf(stderr,
                 "usage:\n"
                 "  starboard-shader-pack --info\n"
                 "  starboard-shader-pack --extract --romfs <path> --code <path> [--fast 1|0] --out <path|->\n"
                 "  starboard-shader-pack --uam-worker\n"
                 "  starboard-shader-pack --build --romfs <path> --code <path> --out-pack <path> [--out-stamp <path>] [--fast 1|0]\n");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        PrintUsage();
        return 2;
    }

    const std::string_view mode(argv[1]);
    if (mode == "--help" || mode == "-h") {
        PrintUsage();
        return 0;
    }
    if (mode == "--info") {
        std::printf("uam_identity=%s\nrecipe_version=%u\nper_warp_scratch=%u\n",
                    SM3DL_UAM_IDENTITY,
                    Sm3dlNativeGame::kSwitchShaderPrecompileRecipeVersion,
                    Fast::Deko3d::kPerWarpScratchBytes);
        return 0;
    }
    if (mode == "--uam-worker") {
        return RunUamWorker();
    }

    std::filesystem::path romfsPath;
    std::filesystem::path codePath;
    std::filesystem::path outPackPath;
    std::filesystem::path outStampPath;
    std::string outArg;
    bool fastMath = true;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto needValue = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--romfs") {
            const char* v = needValue("--romfs");
            if (!v) return 2;
            romfsPath = v;
        } else if (arg == "--code") {
            const char* v = needValue("--code");
            if (!v) return 2;
            codePath = v;
        } else if (arg == "--out") {
            const char* v = needValue("--out");
            if (!v) return 2;
            outArg = v;
        } else if (arg == "--out-pack") {
            const char* v = needValue("--out-pack");
            if (!v) return 2;
            outPackPath = v;
        } else if (arg == "--out-stamp") {
            const char* v = needValue("--out-stamp");
            if (!v) return 2;
            outStampPath = v;
        } else if (arg == "--fast") {
            const char* v = needValue("--fast");
            if (!v) return 2;
            fastMath = (std::string_view(v) != "0");
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            PrintUsage();
            return 2;
        }
    }

    if (mode == "--extract") {
        if (romfsPath.empty() || codePath.empty() || outArg.empty()) {
            PrintUsage();
            return 2;
        }
        return RunExtract(romfsPath, codePath, outArg, fastMath);
    }
    if (mode == "--build") {
        if (romfsPath.empty() || codePath.empty() || outPackPath.empty()) {
            PrintUsage();
            return 2;
        }
        return RunBuildSingleProcess(romfsPath, codePath, outPackPath, outStampPath, fastMath);
    }

    PrintUsage();
    return 2;
}
